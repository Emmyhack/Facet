//! On-device models for Facet, run through ONNX Runtime. The runtime
//! library is loaded at run time and each model is a file next to a small
//! JSON manifest, so a machine without them still runs Facet: the features
//! that need them hide. Nothing is downloaded and nothing leaves the
//! machine; ONNX Runtime's own telemetry is switched off.
//!
//! Smart masks: `subject.json`, `face.json` and `sky.json` in a model folder
//! (see [`model_dirs`]) each describe a segmentation model:
//!
//! ```json
//! { "model": "u2netp.onnx", "name": "U2-Net (small)", "license": "Apache-2.0",
//!   "width": 320, "height": 320, "layout": "nchw",
//!   "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
//!   "output_channel": 0, "activation": "none", "normalize": true }
//! ```
//!
//! Inputs are display encoded sRGB (0..1), resized to the model's size;
//! the output channel becomes a matte (0..1) over the frame.

use facet_core::matte::{Mattes, SmartKind, LAYERS};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use std::path::{Path, PathBuf};

pub mod testutil;

#[derive(Debug, thiserror::Error)]
pub enum MlError {
    #[error("ONNX Runtime is not installed (looked in {0})")]
    NoRuntime(String),
    #[error("ONNX Runtime: {0}")]
    Ort(String),
    #[error("{path}: {msg}")]
    Model { path: PathBuf, msg: String },
}

fn ort_err(e: impl std::fmt::Display) -> MlError {
    MlError::Ort(e.to_string())
}

/// Long side of the mattes handed to the grade (they are upsampled
/// bilinearly when sampled; a model's own output is usually smaller).
pub const MATTE_LONG_SIDE: u32 = 512;

/// Where the ONNX Runtime library may be: `FACET_ORT_DYLIB`, beside the
/// executable (an app bundle's Frameworks), then the usual system places.
pub fn runtime_candidates() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("FACET_ORT_DYLIB") {
        v.push(PathBuf::from(p));
    }
    let name = if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    };
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        v.push(dir.join(name));
        v.push(dir.join("../Frameworks").join(name));
        v.push(dir.join("../lib").join(name));
    }
    for d in ["/opt/homebrew/lib", "/usr/local/lib", "/usr/lib", "/usr/lib/x86_64-linux-gnu"] {
        v.push(Path::new(d).join(name));
    }
    v
}

/// Folders searched for model manifests: `FACET_MODELS`, the user's Facet
/// folder, then models shipped beside the executable.
pub fn model_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("FACET_MODELS") {
        v.push(PathBuf::from(p));
    }
    if let Some(home) = std::env::var_os("HOME") {
        v.push(Path::new(&home).join("Library/Application Support/Facet/models"));
        v.push(Path::new(&home).join(".local/share/facet/models"));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        v.push(dir.join("../Resources/models"));
        v.push(dir.join("models"));
    }
    v
}

/// A loaded ONNX Runtime.
pub struct Runtime {
    env: ort::environment::Environment,
}

impl Runtime {
    /// The process's runtime, loaded on first use. ONNX Runtime has one
    /// environment per process, so every caller shares it.
    pub fn shared() -> Result<&'static Runtime, MlError> {
        static RT: std::sync::OnceLock<Result<Runtime, String>> = std::sync::OnceLock::new();
        match RT.get_or_init(|| Runtime::load().map_err(|e| e.to_string())) {
            Ok(r) => Ok(r),
            Err(e) => Err(MlError::Ort(e.clone())),
        }
    }

    fn load() -> Result<Runtime, MlError> {
        let candidates = runtime_candidates();
        let Some(path) = candidates.iter().find(|p| p.exists()) else {
            return Err(MlError::NoRuntime(candidates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")));
        };
        let env = ort::init_from(path).map_err(ort_err)?.with_name("facet").with_telemetry(false).build().map_err(ort_err)?;
        Ok(Runtime { env })
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    /// Model file, relative to the manifest.
    pub model: PathBuf,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub license: String,
    pub width: u32,
    pub height: u32,
    /// "nchw" (default) or "nhwc".
    #[serde(default)]
    pub layout: String,
    #[serde(default = "zero3")]
    pub mean: [f32; 3],
    #[serde(default = "one3")]
    pub std: [f32; 3],
    /// Input scale before mean/std: 1 for 0..1, 255 for 0..255.
    #[serde(default = "one")]
    pub scale: f32,
    #[serde(default)]
    pub output_channel: usize,
    /// "none" (default), "sigmoid" or "softmax" (over the output channels).
    #[serde(default)]
    pub activation: String,
    /// Stretch the output to 0..1 by its own minimum and maximum.
    #[serde(default)]
    pub normalize: bool,
}

fn zero3() -> [f32; 3] {
    [0.0; 3]
}
fn one3() -> [f32; 3] {
    [1.0; 3]
}
fn one() -> f32 {
    1.0
}

/// Bilinear resize of a single plane (pixel centres aligned).
pub fn resize_plane(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity((dw * dh) as usize);
    let at = |x: i32, y: i32| src[(y.clamp(0, sh as i32 - 1) as u32 * sw + x.clamp(0, sw as i32 - 1) as u32) as usize];
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
        let (y0, ty) = (fy.floor(), fy - fy.floor());
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
            let (x0, tx) = (fx.floor(), fx - fx.floor());
            let (x0, y0) = (x0 as i32, y0 as i32);
            let top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
            let bottom = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
            out.push(top + (bottom - top) * ty);
        }
    }
    out
}

/// A segmentation model: image in, one matte out.
pub struct Segmenter {
    pub manifest: Manifest,
    session: Session,
}

impl Segmenter {
    pub fn load(rt: &Runtime, manifest_path: &Path) -> Result<Segmenter, MlError> {
        let bad = |msg: String| MlError::Model { path: manifest_path.to_path_buf(), msg };
        let text = std::fs::read_to_string(manifest_path).map_err(|e| bad(e.to_string()))?;
        let manifest: Manifest = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        if manifest.width == 0 || manifest.height == 0 {
            return Err(bad("width and height must be set".into()));
        }
        let model = manifest_path.parent().unwrap_or(Path::new(".")).join(&manifest.model);
        let session = Session::builder(&rt.env).map_err(ort_err)?.commit_from_file(&model).map_err(|e| bad(format!("{}: {e}", model.display())))?;
        if session.inputs().len() != 1 {
            return Err(bad(format!("expected one input, the model has {}", session.inputs().len())));
        }
        Ok(Segmenter { manifest, session })
    }

    /// The matte (0..1) for an sRGB image (`rgb`: width * height * 3), at
    /// the model's output size: (width, height, values).
    pub fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<(u32, u32, Vec<f32>), MlError> {
        let m = &self.manifest;
        let (mw, mh) = (m.width, m.height);
        let planes: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                let plane: Vec<f32> = rgb.chunks_exact(3).map(|p| p[c]).collect();
                resize_plane(&plane, width, height, mw, mh).into_iter().map(|v| (v * m.scale - m.mean[c] * m.scale) / (m.std[c] * m.scale)).collect()
            })
            .collect();
        let n = (mw * mh) as usize;
        let (shape, data) = if m.layout.eq_ignore_ascii_case("nhwc") {
            let mut d = Vec::with_capacity(n * 3);
            for i in 0..n {
                d.extend_from_slice(&[planes[0][i], planes[1][i], planes[2][i]]);
            }
            (vec![1i64, mh as i64, mw as i64, 3], d)
        } else {
            (vec![1i64, 3, mh as i64, mw as i64], planes.concat())
        };
        let input = Tensor::from_array((shape, data)).map_err(ort_err)?;
        let outputs = self.session.run(ort::inputs![input]).map_err(ort_err)?;
        let (shape, values) = outputs[0].try_extract_tensor::<f32>().map_err(ort_err)?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        // [1, C, H, W] (or [1, H, W, C] for "nhwc"), [1, H, W] or [H, W].
        let nhwc = m.layout.eq_ignore_ascii_case("nhwc");
        let (c, oh, ow, channels_last) = match dims.as_slice() {
            [1, a, b, d] if nhwc => (*d as usize, *a as u32, *b as u32, true),
            [1, a, b, d] => (*a as usize, *b as u32, *d as u32, false),
            [1, h, w] | [h, w] => (1, *h as u32, *w as u32, false),
            other => return Err(MlError::Model { path: m.model.clone(), msg: format!("unexpected output shape {other:?}") }),
        };
        let k = m.output_channel.min(c.saturating_sub(1));
        let np = (oh * ow) as usize;
        let channel = |ch: usize, i: usize| if channels_last { values[i * c + ch] } else { values[ch * np + i] };
        let mut out: Vec<f32> = (0..np)
            .map(|i| match m.activation.as_str() {
                "sigmoid" => 1.0 / (1.0 + (-channel(k, i)).exp()),
                "softmax" => {
                    let max = (0..c).map(|ch| channel(ch, i)).fold(f32::MIN, f32::max);
                    let sum: f32 = (0..c).map(|ch| (channel(ch, i) - max).exp()).sum();
                    (channel(k, i) - max).exp() / sum
                }
                _ => channel(k, i),
            })
            .collect();
        if m.normalize {
            let (lo, hi) = out.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            if hi > lo {
                out.iter_mut().for_each(|v| *v = (*v - lo) / (hi - lo));
            }
        }
        out.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        Ok((ow, oh, out))
    }
}

/// Long side of the image the models are given (they resize to their own
/// input size).
pub const MODEL_INPUT_LONG_SIDE: u32 = 640;

/// A frame's geometry: crop/rotation and lens correction.
pub type FrameGeometry = (facet_core::geometry::Geometry, Option<facet_core::geometry::LensCorrection>);

/// The ungraded frame (after geometry) as display sRGB, at most
/// `MODEL_INPUT_LONG_SIDE` on its long side: what the models look at.
pub fn model_input(frame: &facet_core::frame::Frame, input: &facet_colour::InputStage, geometry: Option<&FrameGeometry>) -> (u32, u32, Vec<f32>) {
    use facet_colour::{InputTransform, OutputTransform, Pipeline};
    use facet_core::frame::Frame;
    use facet_core::geometry::{resample, GeometryMap};
    let k = frame.width.max(frame.height).div_ceil(MODEL_INPUT_LONG_SIDE).max(1);
    let small;
    let frame = if k > 1 {
        small = frame.downscale(k);
        &small
    } else {
        frame
    };
    let resampled;
    let (frame, input) = match geometry {
        Some((g, l)) => {
            let map = GeometryMap::new(g, l.as_ref(), frame.width, frame.height);
            let lin = resample(&map, frame.width, frame.height, |x, y| frame.signal_at(x, y), |s| input.linear(s));
            resampled = Frame::from_rgba_f32(map.out_w, map.out_h, lin.iter().flat_map(|p| [p[0], p[1], p[2], 1.0]).collect());
            (&resampled, InputTransform::AcesCg.prepare())
        }
        None => (frame, input.clone()),
    };
    let p = Pipeline::with_input(input, &facet_core::Grade::default(), OutputTransform::Srgb);
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut rgb = vec![0.0f32; w * h * 3];
    // Rows in parallel: this runs for every frame of playback and export.
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let rows_per = h.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk, out) in rgb.chunks_mut(rows_per * w * 3).enumerate() {
            let p = &p;
            scope.spawn(move || {
                for (i, px) in out.chunks_exact_mut(3).enumerate() {
                    let (x, y) = ((i % w) as u32, (chunk * rows_per + i / w) as u32);
                    let o = p.output.apply(p.grade_pixel(frame, x, y, 0, None));
                    px.copy_from_slice(&o.map(|v| v.clamp(0.0, 1.0)));
                }
            });
        }
    });
    (frame.width, frame.height, rgb)
}

/// The smart mask models found on this machine.
pub struct SmartModels {
    models: [Option<Segmenter>; LAYERS],
    /// Manifests that failed to load, with the reason.
    pub errors: Vec<String>,
}

fn file_for(layer: usize) -> &'static str {
    ["subject.json", "face.json", "sky.json"][layer]
}

impl SmartModels {
    pub fn none() -> SmartModels {
        SmartModels { models: [None, None, None], errors: Vec::new() }
    }

    /// Load whatever models the folders hold (first folder wins per kind).
    pub fn load(rt: &Runtime, dirs: &[PathBuf]) -> SmartModels {
        let mut s = SmartModels::none();
        for layer in 0..LAYERS {
            for d in dirs {
                let p = d.join(file_for(layer));
                if !p.exists() {
                    continue;
                }
                match Segmenter::load(rt, &p) {
                    Ok(m) => {
                        s.models[layer] = Some(m);
                        break;
                    }
                    Err(e) => s.errors.push(e.to_string()),
                }
            }
        }
        s
    }

    /// Runtime and models from the standard places. Without the runtime,
    /// no models (and the reason).
    pub fn discover() -> (SmartModels, Option<String>) {
        match Runtime::shared() {
            Ok(rt) => (SmartModels::load(rt, &model_dirs()), None),
            Err(e) => (SmartModels::none(), Some(e.to_string())),
        }
    }

    pub fn available(&self, kind: SmartKind) -> bool {
        self.models[kind.layer() as usize].is_some()
    }

    pub fn any(&self) -> bool {
        self.models.iter().any(Option::is_some)
    }

    /// Names (and licences) of the loaded models, for the UI.
    pub fn describe(&self) -> Vec<String> {
        self.models
            .iter()
            .zip(["Subject", "Face", "Sky"])
            .filter_map(|(m, k)| m.as_ref().map(|m| format!("{k}: {} ({})", m.manifest.name, m.manifest.license)))
            .collect()
    }

    /// Mattes for a decoded frame: its ungraded image after geometry, run
    /// through every available model.
    pub fn frame_mattes(&mut self, frame: &facet_core::frame::Frame, input: &facet_colour::InputStage, geometry: Option<&FrameGeometry>) -> Result<Mattes, MlError> {
        let (w, h, rgb) = model_input(frame, input, geometry);
        self.mattes(&rgb, w, h)
    }

    /// Run every available model on an sRGB frame (`rgb`: width * height * 3,
    /// display encoded 0..1) and return its mattes.
    pub fn mattes(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Mattes, MlError> {
        let k = MATTE_LONG_SIDE as f32 / width.max(height) as f32;
        let (w, h) = (((width as f32 * k).round() as u32).max(1), ((height as f32 * k).round() as u32).max(1));
        let mut out = Mattes::new(w, h);
        for (layer, m) in self.models.iter_mut().enumerate() {
            if let Some(m) = m {
                let (ow, oh, plane) = m.run(rgb, width, height)?;
                out.set(layer as u32, &resize_plane(&plane, ow, oh, w, h));
            }
        }
        Ok(out)
    }
}
