//! The render queue: exports and proxy generation, one job at a time.

use crate::export::{self, ExportJob, ExportRequest};
use facet_gpu::GpuContext;
use facet_project::ClipId;
use std::path::PathBuf;
use std::sync::Arc;

pub enum Work {
    Export(Box<ExportRequest>),
    /// Several exports in one job with one GPU engine.
    Batch(Vec<ExportRequest>),
    Proxy {
        clip: ClipId,
        source: PathBuf,
        output: PathBuf,
        divisor: u32,
        frames: u64,
    },
}

pub enum State {
    Waiting(Work),
    Running(ExportJob, Option<ClipId>),
    Done(Result<Vec<String>, String>),
    /// Placeholder while a job changes state.
    Moving,
}

pub struct Item {
    pub id: u64,
    pub label: String,
    pub output: PathBuf,
    pub state: State,
}

/// A finished proxy for the app to attach to its clip.
pub struct ProxyDone {
    pub clip: ClipId,
    pub path: PathBuf,
}

#[derive(Default)]
pub struct RenderQueue {
    pub items: Vec<Item>,
    pub paused: bool,
    next_id: u64,
}

impl RenderQueue {
    pub fn push(&mut self, label: String, work: Work) -> u64 {
        self.next_id += 1;
        let output = match &work {
            Work::Export(r) => r.output.clone(),
            Work::Batch(r) => r.first().and_then(|r| r.output.parent()).map(|p| p.to_path_buf()).unwrap_or_default(),
            Work::Proxy { output, .. } => output.clone(),
        };
        self.items.push(Item { id: self.next_id, label, output, state: State::Waiting(work) });
        self.next_id
    }

    /// Whether some job writes `path` (waiting or running).
    pub fn writes(&self, path: &std::path::Path) -> bool {
        self.items.iter().any(|i| i.output == path && matches!(i.state, State::Waiting(_) | State::Running(..)))
    }

    pub fn running(&self) -> Option<&Item> {
        self.items.iter().find(|i| matches!(i.state, State::Running(..)))
    }

    pub fn waiting(&self) -> usize {
        self.items.iter().filter(|i| matches!(i.state, State::Waiting(_))).count()
    }

    /// Stop a running job, or drop a waiting one.
    pub fn cancel(&mut self, id: u64) {
        if let Some(i) = self.items.iter_mut().find(|i| i.id == id) {
            match &i.state {
                State::Running(job, _) => job.cancel.store(true, std::sync::atomic::Ordering::Relaxed),
                State::Waiting(_) => i.state = State::Done(Err("cancelled".into())),
                _ => {}
            }
        }
    }

    pub fn clear_finished(&mut self) {
        self.items.retain(|i| !matches!(i.state, State::Done(_)));
    }

    /// Advance: collect a finished job, then start the next waiting one.
    /// Returns finished items (for status messages) and finished proxies.
    pub fn tick(&mut self, gpu: &Arc<GpuContext>) -> (Vec<(String, Result<Vec<String>, String>)>, Vec<ProxyDone>) {
        let mut finished = Vec::new();
        let mut proxies = Vec::new();
        for item in &mut self.items {
            if let State::Running(job, clip) = &item.state {
                if let Some(res) = job.finished() {
                    if let (Ok(_), Some(clip)) = (&res, clip) {
                        proxies.push(ProxyDone { clip: *clip, path: item.output.clone() });
                    }
                    finished.push((item.label.clone(), res.clone()));
                    item.state = State::Done(res);
                }
            }
        }
        if !self.paused && self.running().is_none() {
            if let Some(item) = self.items.iter_mut().find(|i| matches!(i.state, State::Waiting(_))) {
                let State::Waiting(work) = std::mem::replace(&mut item.state, State::Moving) else { unreachable!() };
                item.state = match work {
                    Work::Export(req) => State::Running(export::start(gpu.clone(), *req), None),
                    Work::Batch(reqs) => State::Running(export::start_batch(gpu.clone(), reqs), None),
                    Work::Proxy { clip, source, output, divisor, frames } => {
                        if let Some(dir) = output.parent() {
                            let _ = std::fs::create_dir_all(dir);
                        }
                        let job = export::spawn(frames, move |done, cancel| facet_io::proxy::make_proxy(&source, &output, divisor, done, cancel).map(|_| Vec::new()).map_err(|e| e.to_string()));
                        State::Running(job, Some(clip))
                    }
                };
            }
        }
        (finished, proxies)
    }

    pub fn progress(&self) -> Option<(String, f32)> {
        self.running().map(|i| match &i.state {
            State::Running(job, _) => (i.label.clone(), job.progress()),
            _ => unreachable!(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64};

    #[test]
    fn queue_runs_proxies_in_order_and_reports_them() {
        let Ok(gpu) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let gpu = Arc::new(gpu);
        let dir = std::env::temp_dir().join(format!("facet_queue_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A small source clip.
        let src = dir.join("src.mov");
        let (w, h) = (128u32, 72u32);
        let mut enc = facet_io::encode::VideoEncoder::create(
            &src,
            facet_io::encode::ExportSettings { codec: facet_io::encode::ExportCodec::ProRes422Hq, width: w, height: h, fps_num: 24, fps_den: 1, tag: facet_io::encode::OutputTag::Rec709 },
        )
        .unwrap();
        for _ in 0..5 {
            enc.write(&vec![0.5; (w * h * 4) as usize]).unwrap();
        }
        enc.finish().unwrap();
        let mut q = RenderQueue::default();
        let a = dir.join("proxies/a.mov");
        let b = dir.join("proxies/b.mov");
        q.push("a".into(), Work::Proxy { clip: 1, source: src.clone(), output: a.clone(), divisor: 2, frames: 5 });
        let second = q.push("b".into(), Work::Proxy { clip: 2, source: src.clone(), output: b.clone(), divisor: 4, frames: 5 });
        assert!(q.writes(&a) && q.writes(&b));
        let mut done = Vec::new();
        for _ in 0..2000 {
            let (_, p) = q.tick(&gpu);
            done.extend(p.into_iter().map(|p| (p.clip, p.path)));
            // One at a time.
            assert!(q.items.iter().filter(|i| matches!(i.state, State::Running(..))).count() <= 1);
            if q.running().is_none() && q.waiting() == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(done, vec![(1, a.clone()), (2, b.clone())]);
        assert!(a.exists() && b.exists());
        // A cancelled waiting job never runs.
        let c = dir.join("proxies/c.mov");
        let id = q.push("c".into(), Work::Proxy { clip: 3, source: src, output: c.clone(), divisor: 2, frames: 5 });
        q.cancel(id);
        q.tick(&gpu);
        assert!(q.running().is_none() && !c.exists());
        q.clear_finished();
        assert!(q.items.is_empty());
        let _ = (second, AtomicU64::new(0), AtomicBool::new(false));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
