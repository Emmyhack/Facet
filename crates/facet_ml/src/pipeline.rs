//! Mattes for a stream of frames, computed ahead on two worker threads:
//! one prepares a frame's model input while the other runs the models on
//! the previous frame. Throughput is then set by the models alone, and the
//! caller (playback, export) keeps decoding and rendering meanwhile.

use crate::{model_input, FrameGeometry, SmartModels};
use facet_colour::InputStage;
use facet_core::frame::Frame;
use facet_core::matte::{Mattes, LAYERS};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};

pub struct Job {
    /// The caller's id for the frame (results come back with it, in order).
    pub id: u64,
    pub frame: Arc<Frame>,
    pub input: InputStage,
    pub geometry: Option<FrameGeometry>,
    pub needs: [bool; LAYERS],
    /// Layers that may be taken from the previous job's mattes instead of
    /// running their models (see [`PLAYBACK_REUSE`]). The caller makes sure
    /// the previous job was a neighbouring frame of the same picture.
    pub reuse: [bool; LAYERS],
}

/// The layers playback refreshes on every other frame: sky, whose model is
/// the slowest and whose matte changes least from frame to frame. Exports
/// and still frames always compute every layer.
pub const PLAYBACK_REUSE: [bool; LAYERS] = [false, false, true];

pub struct MattePipeline {
    jobs: Option<Sender<Job>>,
    done: Receiver<(u64, Result<Mattes, String>)>,
    /// Submitted and not yet received.
    pub pending: usize,
}

impl MattePipeline {
    pub fn new(models: Arc<Mutex<SmartModels>>) -> MattePipeline {
        let (jobs, job_rx) = channel::<Job>();
        // Prepared inputs: a small buffer so preparation runs one frame ahead.
        let (prep_tx, prep_rx) = sync_channel::<(u64, u32, u32, Vec<f32>, [bool; LAYERS], [bool; LAYERS])>(1);
        let (done_tx, done) = channel();
        std::thread::spawn(move || {
            let trace = std::env::var_os("FACET_ML_TRACE").is_some();
            for j in job_rx {
                let t = std::time::Instant::now();
                let (w, h, rgb) = model_input(&j.frame, &j.input, j.geometry.as_ref());
                if trace {
                    eprintln!("prep {} {:?}", j.id, t.elapsed());
                }
                if prep_tx.send((j.id, w, h, rgb, j.needs, j.reuse)).is_err() {
                    break;
                }
            }
        });
        std::thread::spawn(move || {
            let trace = std::env::var_os("FACET_ML_TRACE").is_some();
            // The previous job's mattes, for layers a job may reuse.
            let mut last: Option<Mattes> = None;
            for (id, w, h, rgb, needs, reuse) in prep_rx {
                let t = std::time::Instant::now();
                let prev = last.as_ref().filter(|_| reuse.iter().any(|r| *r)).map(|m| (m, reuse));
                let r = models.lock().map_err(|e| e.to_string()).and_then(|mut m| m.mattes_reusing(&rgb, w, h, needs, prev).map_err(|e| e.to_string()));
                last = r.as_ref().ok().cloned();
                if trace {
                    eprintln!("models {id} {:?}", t.elapsed());
                }
                if done_tx.send((id, r)).is_err() {
                    break;
                }
            }
        });
        MattePipeline { jobs: Some(jobs), done, pending: 0 }
    }

    pub fn submit(&mut self, job: Job) {
        if let Some(tx) = &self.jobs {
            if tx.send(job).is_ok() {
                self.pending += 1;
            }
        }
    }

    /// The next result, waiting for it. None when nothing is pending.
    pub fn recv(&mut self) -> Option<(u64, Result<Mattes, String>)> {
        if self.pending == 0 {
            return None;
        }
        let r = self.done.recv().ok()?;
        self.pending -= 1;
        Some(r)
    }

    /// The next result if it is ready.
    pub fn try_recv(&mut self) -> Option<(u64, Result<Mattes, String>)> {
        match self.done.try_recv() {
            Ok(r) => {
                self.pending -= 1;
                Some(r)
            }
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
        }
    }
}

impl Drop for MattePipeline {
    fn drop(&mut self) {
        // Closing the job channel ends both workers once they finish.
        self.jobs.take();
    }
}
