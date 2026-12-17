//! Window tracking jobs: decode frames on a thread, follow a window from the
//! playhead forward or backward, and report each frame's shape.

use facet_core::geometry::{Geometry, LensCorrection};
use facet_core::grade::Shape;
use facet_core::tracker::{gray_for_tracking, warp_gray, Gray, Mode, ShapeTracker};
use facet_io::decode::VideoDecoder;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

/// Tracking images are at most this size (windows are normalised, so the
/// result maps to any resolution).
const MAX_EDGE: u32 = 1920;
/// Frames decoded at a time when tracking backward.
const CHUNK: u64 = 24;

#[derive(Clone, Debug)]
pub struct TrackRequest {
    /// The file to decode (a proxy works: it keeps frame numbering).
    pub path: PathBuf,
    pub start: u64,
    pub forward: bool,
    pub shape: Shape,
    pub mode: Mode,
    pub geometry: Option<(Geometry, Option<LensCorrection>)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Update {
    Frame(u64, Shape),
    /// Lost the region before this frame.
    Lost(u64),
    Failed(String),
    Done,
}

pub struct TrackJob {
    pub forward: bool,
    rx: Receiver<Update>,
    cancel: Arc<AtomicBool>,
}

impl TrackJob {
    pub fn start(req: TrackRequest) -> TrackJob {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let (stop, forward) = (cancel.clone(), req.forward);
        std::thread::Builder::new()
            .name("facet-track".into())
            .spawn(move || {
                let end = run(&req, &stop, &mut |u| tx.send(u).is_ok());
                let _ = tx.send(end);
            })
            .expect("tracking thread");
        TrackJob { forward, rx, cancel }
    }

    /// Updates since the last poll.
    pub fn poll(&self) -> Vec<Update> {
        self.rx.try_iter().collect()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for TrackJob {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn gray(req: &TrackRequest, f: &facet_core::frame::Frame) -> Gray {
    let g = gray_for_tracking(f, MAX_EDGE).0;
    match &req.geometry {
        Some((geo, lens)) => warp_gray(&g, geo, lens.as_ref()),
        None => g,
    }
}

/// Track and send updates; returns the final update.
fn run(req: &TrackRequest, cancel: &AtomicBool, send: &mut dyn FnMut(Update) -> bool) -> Update {
    let fail = |e: facet_io::IoError| Update::Failed(e.to_string());
    let mut dec = match VideoDecoder::open(&req.path) {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let first = match dec.frame_at(req.start) {
        Ok(f) => gray(req, &f),
        Err(e) => return fail(e),
    };
    let mut tracker = ShapeTracker::new(first, req.shape.clone(), req.mode);
    if !tracker.usable() {
        return Update::Failed("not enough detail inside the window to track".into());
    }
    let mut step = |index: u64, g: Gray| -> Option<Update> {
        if cancel.load(Ordering::Relaxed) {
            return Some(Update::Done);
        }
        match tracker.advance(g) {
            Some(shape) => (!send(Update::Frame(index, shape))).then_some(Update::Done),
            None => Some(Update::Lost(index)),
        }
    };
    if req.forward {
        // frame_at left the decoder just after the start frame.
        loop {
            match dec.next_frame() {
                Ok(Some((i, f))) if i > req.start => {
                    if let Some(end) = step(i, gray(req, &f)) {
                        return end;
                    }
                }
                Ok(Some(_)) => {}
                Ok(None) => return Update::Done,
                Err(e) => return fail(e),
            }
        }
    }
    let mut hi = req.start; // frames below this are still to track
    while hi > 0 {
        let lo = hi.saturating_sub(CHUNK);
        let mut chunk = Vec::with_capacity((hi - lo) as usize);
        let f = match dec.frame_at(lo) {
            Ok(f) => f,
            Err(e) => return fail(e),
        };
        chunk.push((lo, gray(req, &f)));
        while chunk.len() < (hi - lo) as usize {
            if cancel.load(Ordering::Relaxed) {
                return Update::Done;
            }
            match dec.next_frame() {
                Ok(Some((i, f))) if i > lo && i < hi => chunk.push((i, gray(req, &f))),
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(e) => return fail(e),
            }
        }
        for (i, g) in chunk.into_iter().rev() {
            if let Some(end) = step(i, g) {
                return end;
            }
        }
        hi = lo;
    }
    Update::Done
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};

    /// A texture sliding 2 px right per frame, with a 90 degree rotation in the
    /// clip's geometry: the window (in the rotated picture) moves down.
    #[test]
    fn tracks_both_ways_through_geometry() {
        let dir = std::env::temp_dir().join(format!("facet_trackjob_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("slide.mov");
        let (w, h, n) = (320u32, 240u32, 40u64);
        let mut enc = VideoEncoder::create(&path, ExportSettings { codec: ExportCodec::ProRes422Hq, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
        for f in 0..n {
            let mut d = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let (u, v) = (x as f32 - 2.0 * f as f32, y as f32);
                    let l = 0.5 + 0.2 * (u * 0.21).sin() * (v * 0.17 + (u * 0.05).cos()).cos() + 0.1 * (v * 0.33 - u * 0.12).sin();
                    d.extend_from_slice(&[l, l, l, 1.0]);
                }
            }
            enc.write(&d).unwrap();
        }
        enc.finish().unwrap();
        let geometry = Geometry { rotate: 1, ..Default::default() };
        // Rotated 90 degrees clockwise: the picture is 240 x 320, motion is +y.
        let shape = Shape::Circle { center: [0.5, 0.4], size: [0.12, 0.12], rotation: 0.0 };
        let mk = |start, forward| TrackRequest { path: path.clone(), start, forward, shape: shape.clone(), mode: Mode::Point, geometry: Some((geometry, None)) };
        for (start, forward) in [(5u64, true), (30, false)] {
            let job = TrackJob::start(mk(start, forward));
            let mut got = Vec::new();
            loop {
                let u = job.rx.recv().unwrap();
                match u {
                    Update::Frame(i, s) => got.push((i, s)),
                    Update::Done => break,
                    other => panic!("{other:?}"),
                }
            }
            let want: Vec<u64> = if forward { (start + 1..n).collect() } else { (0..start).rev().collect() };
            assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), want);
            for (i, s) in got {
                let Shape::Circle { center, .. } = s else { panic!() };
                let dy = 2.0 * (i as f32 - start as f32) / 320.0;
                assert!((center[1] - (0.4 + dy)).abs() * 320.0 < 0.5 && (center[0] - 0.5).abs() * 240.0 < 0.5, "frame {i}: {center:?}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
