//! Smart masks in the app: the models load in the background at start; a
//! frame whose grade uses a smart mask gets its mattes from them. Without the
//! runtime or any model, smart masks are not offered and the app works as
//! before.
//!
//! The viewer never waits for the models (tens of ms each): a frame's
//! mattes are computed on worker threads ([`facet_ml::pipeline`]) while the
//! viewer shows the newest mattes it has. During playback the masks can
//! lag the picture by a frame or two. Frames requested while the models are
//! busy are skipped; the frame the viewer stops on always gets its own
//! mattes. During playback the sky matte (the slowest model) is refreshed
//! on every other frame and reused between ([`PLAYBACK_REUSE`]). Export
//! computes each frame's mattes in full before rendering it, so exports are
//! exact.

use crate::clip_strip::ClipGeometry;
use facet_colour::InputStage;
use facet_core::frame::Frame;
use facet_core::matte::{Mattes, SmartKind};
use facet_ml::pipeline::{Job, MattePipeline, PLAYBACK_REUSE};
use facet_ml::SmartModels;
use std::sync::{Arc, Mutex};

pub type Models = Arc<Mutex<SmartModels>>;

/// The loaded models, and why there are none when the runtime is missing.
type Loaded = (Models, Option<String>);

type Key = (u64, u64, Option<ClipGeometry>, InputStage, [bool; facet_core::matte::LAYERS]);

#[derive(Default)]
pub struct SmartState {
    /// Set once the background load finishes.
    loaded: Arc<Mutex<Option<Loaded>>>,
    /// (clip, frame, geometry, input, needs) of the newest mattes, and
    /// whether they reused layers of an earlier frame.
    cache: Option<(Key, Arc<Mattes>, bool)>,
    pipeline: Option<MattePipeline>,
    /// The job being computed (and whether it reuses layers).
    in_flight: Option<(u64, Key, bool)>,
    /// The newest request made while busy, sent when the models are free
    /// (and whether playback made it).
    queued: Option<(Key, Arc<Frame>, bool)>,
    /// The last job sent, and whether it reused layers of the one before.
    last_sent: Option<(Key, bool)>,
    next_id: u64,
}

impl SmartState {
    /// Start loading the runtime and models on a worker thread.
    pub fn start() -> SmartState {
        let s = SmartState::default();
        let slot = s.loaded.clone();
        std::thread::spawn(move || {
            let (models, note) = SmartModels::discover();
            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((Arc::new(Mutex::new(models)), note));
        });
        s
    }

    pub fn models(&self) -> Option<Models> {
        self.loaded.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|(m, _)| m.clone())
    }

    /// Why there are no smart masks, or which models are loaded.
    pub fn describe(&self) -> String {
        match self.loaded.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            None => "Loading models…".into(),
            Some((_, Some(note))) => format!("Smart masks need ONNX Runtime: {note}"),
            Some((m, None)) => {
                let m = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut lines = m.describe();
                if lines.is_empty() {
                    lines.push(format!("No smart mask models installed (looked in {})", facet_ml::model_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")));
                }
                lines.extend(m.errors.iter().cloned());
                lines.join("\n")
            }
        }
    }

    /// The kinds the installed models can make (none while loading).
    pub fn kinds(&self) -> Vec<SmartKind> {
        let Some(m) = self.models() else { return Vec::new() };
        let m = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        SmartKind::ALL.into_iter().filter(|k| m.available(*k)).collect()
    }

    /// The mattes to show for a clip's frame: its own when they are ready,
    /// otherwise the newest there are (None before any), while the frame's
    /// own are computed. Call every update; see [`SmartState::busy`].
    /// `playing`: the frame is part of playback, so slow layers may be
    /// reused from the previous frame.
    #[allow(clippy::too_many_arguments)]
    pub fn mattes(
        &mut self,
        clip: u64,
        index: u64,
        frame: &Arc<Frame>,
        input: &InputStage,
        geometry: Option<&ClipGeometry>,
        needs: [bool; facet_core::matte::LAYERS],
        playing: bool,
    ) -> Option<Arc<Mattes>> {
        self.poll();
        let key = (clip, index, geometry.copied(), input.clone(), needs);
        // A stopped frame needs exact mattes; playback takes reused layers.
        let ready = matches!(&self.cache, Some((k, _, reused)) if *k == key && (playing || !reused));
        let pending = matches!(&self.in_flight, Some((_, k, reused)) if *k == key && (playing || !reused));
        if !ready && !pending {
            if self.in_flight.is_some() {
                self.queued = Some((key, frame.clone(), playing));
            } else {
                self.submit(key, frame.clone(), playing);
            }
        }
        self.cache.as_ref().map(|(_, m, _)| m.clone())
    }

    /// Whether mattes are being computed (the viewer should keep updating).
    pub fn busy(&self) -> bool {
        self.in_flight.is_some()
    }

    fn submit(&mut self, key: Key, frame: Arc<Frame>, playing: bool) {
        let Some(models) = self.models() else { return };
        let pipe = self.pipeline.get_or_insert_with(|| MattePipeline::new(models));
        self.next_id += 1;
        // Reuse from the previous job only when it was another frame of the
        // same clip and picture, and computed the layers itself.
        let reuse = playing && matches!(&self.last_sent, Some((k, reused)) if !reused && same_picture(k, &key));
        let layers = if reuse { PLAYBACK_REUSE } else { [false; facet_core::matte::LAYERS] };
        pipe.submit(Job { id: self.next_id, frame, input: key.3.clone(), geometry: key.2, needs: key.4, reuse: layers });
        self.last_sent = Some((key.clone(), reuse));
        self.in_flight = Some((self.next_id, key, reuse));
    }

    /// Take a finished job; start the queued one.
    fn poll(&mut self) {
        let Some(pipe) = &mut self.pipeline else { return };
        while let Some((id, r)) = pipe.try_recv() {
            if let Some((_, key, reused)) = self.in_flight.take_if(|(want, _, _)| *want == id) {
                match r {
                    Ok(m) => self.cache = Some((key, Arc::new(m), reused)),
                    Err(e) => eprintln!("smart masks: {e}"),
                }
            }
        }
        if self.in_flight.is_none() {
            if let Some((key, frame, playing)) = self.queued.take() {
                if !matches!(&self.cache, Some((k, _, reused)) if *k == key && (playing || !reused)) {
                    self.submit(key, frame, playing);
                }
            }
        }
    }
}

/// Whether two requests are frames of the same clip with the same input,
/// geometry and layers.
fn same_picture(a: &Key, b: &Key) -> bool {
    a.0 == b.0 && a.2 == b.2 && a.3 == b.3 && a.4 == b.4
}

pub fn compute(models: &Models, frame: &Frame, input: &InputStage, geometry: Option<&ClipGeometry>, needs: [bool; facet_core::matte::LAYERS]) -> Result<Mattes, String> {
    models.lock().unwrap_or_else(std::sync::PoisonError::into_inner).frame_mattes_for(frame, input, geometry, needs).map_err(|e| e.to_string())
}
