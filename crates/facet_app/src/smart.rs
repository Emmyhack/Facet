//! Smart masks in the app: the models load in the background at start; a
//! frame whose grade uses a smart mask gets its mattes from them (cached
//! per clip and frame). Without the runtime or any model, smart masks are
//! not offered and the app works as before.
//!
//! TODO: the viewer runs the models on the UI thread when a frame changes;
//! with heavy models, playback would be smoother computing mattes ahead on
//! the decode thread. Kept synchronous (simpler) until a real model is chosen
//! and its cost is known.

use crate::clip_strip::ClipGeometry;
use facet_colour::InputStage;
use facet_core::frame::Frame;
use facet_core::matte::{Mattes, SmartKind};
use facet_ml::SmartModels;
use std::sync::{Arc, Mutex};

pub type Models = Arc<Mutex<SmartModels>>;

type Key = (u64, u64, Option<ClipGeometry>, InputStage);

#[derive(Default)]
pub struct SmartState {
    /// Set once the background load finishes.
    loaded: Arc<Mutex<Option<(Models, Option<String>)>>>,
    /// (clip, frame, geometry, input) of the cached mattes.
    cache: Option<(Key, Arc<Mattes>)>,
}

impl SmartState {
    /// Start loading the runtime and models on a worker thread.
    pub fn start() -> SmartState {
        let s = SmartState::default();
        let slot = s.loaded.clone();
        std::thread::spawn(move || {
            let (models, note) = SmartModels::discover();
            *slot.lock().unwrap() = Some((Arc::new(Mutex::new(models)), note));
        });
        s
    }

    pub fn models(&self) -> Option<Models> {
        self.loaded.lock().unwrap().as_ref().map(|(m, _)| m.clone())
    }

    /// Why there are no smart masks, or which models are loaded.
    pub fn describe(&self) -> String {
        match self.loaded.lock().unwrap().as_ref() {
            None => "Loading models…".into(),
            Some((_, Some(note))) => format!("Smart masks need ONNX Runtime: {note}"),
            Some((m, None)) => {
                let m = m.lock().unwrap();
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
        let m = m.lock().unwrap();
        SmartKind::ALL.into_iter().filter(|k| m.available(*k)).collect()
    }

    /// Mattes for a clip's frame, from cache or the models.
    pub fn mattes(&mut self, clip: u64, index: u64, frame: &Frame, input: &InputStage, geometry: Option<&ClipGeometry>) -> Option<Arc<Mattes>> {
        let key = (clip, index, geometry.copied(), input.clone());
        if let Some((k, m)) = &self.cache {
            if *k == key {
                return Some(m.clone());
            }
        }
        let models = self.models()?;
        let m = Arc::new(compute(&models, frame, input, geometry).ok()?);
        self.cache = Some((key, m.clone()));
        Some(m)
    }
}

pub fn compute(models: &Models, frame: &Frame, input: &InputStage, geometry: Option<&ClipGeometry>) -> Result<Mattes, String> {
    models.lock().unwrap().frame_mattes(frame, input, geometry).map_err(|e| e.to_string())
}
