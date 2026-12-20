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

pub mod onnx_patch;
pub mod pipeline;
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

/// How a model runs, from its manifest. Measured per model: some run
/// fastest on the Neural Engine, some on the CPU.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Accel {
    /// macOS CoreML compute units: "all", "ane" (CPU + Neural Engine),
    /// "gpu" (CPU + GPU). Absent: the CPU.
    #[serde(default)]
    pub coreml: Option<String>,
    /// "mlprogram" (default) or "neuralnetwork".
    #[serde(default)]
    pub coreml_format: Option<String>,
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

    /// Open a model file as an ONNX Runtime session on the CPU (full graph
    /// optimisation).
    pub fn session(&self, model: &Path) -> Result<Session, MlError> {
        self.session_on(model, &Accel::default())
    }

    /// Open a model file with the acceleration its manifest asks for: on
    /// macOS, CoreML (compiled models cached) with the CPU for anything
    /// CoreML cannot run. `FACET_ML_CPU` forces the CPU.
    pub fn session_on(&self, model: &Path, accel: &Accel) -> Result<Session, MlError> {
        self.session_with(model, None, accel)
    }

    /// As [`Runtime::session_on`], from `bytes` (the model, modified) when given.
    pub fn session_with(&self, model: &Path, bytes: Option<&[u8]>, accel: &Accel) -> Result<Session, MlError> {
        let bad = |e: String| MlError::Model { path: model.to_path_buf(), msg: e };
        let mut b = Session::builder(&self.env).map_err(ort_err)?;
        b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3).map_err(|e| bad(e.to_string()))?;
        #[cfg(target_os = "macos")]
        if accel.coreml.is_some() && std::env::var_os("FACET_ML_CPU").is_none() {
            use ort::ep::coreml::{ComputeUnits, CoreML, ModelFormat};
            let units = match accel.coreml.as_deref() {
                Some("ane") => ComputeUnits::CPUAndNeuralEngine,
                Some("gpu") => ComputeUnits::CPUAndGPU,
                _ => ComputeUnits::All,
            };
            let format = if accel.coreml_format.as_deref() == Some("neuralnetwork") { ModelFormat::NeuralNetwork } else { ModelFormat::MLProgram };
            let mut ep = CoreML::default().with_model_format(format).with_compute_units(units);
            if let Some(cache) = std::env::var_os("HOME").map(|h| Path::new(&h).join("Library/Caches/Facet/coreml")) {
                if std::fs::create_dir_all(&cache).is_ok() {
                    ep = ep.with_model_cache_dir(cache.display());
                }
            }
            b = b.with_execution_providers([ep.build()]).map_err(|e| bad(e.to_string()))?;
        }
        #[cfg(not(target_os = "macos"))]
        let _ = accel;
        match bytes {
            Some(bytes) => b.commit_from_memory(bytes),
            None => b.commit_from_file(model),
        }
        .map_err(|e| bad(e.to_string()))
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
    /// "segmentation" (default): the output is the matte. "yunet": a YuNet
    /// face detector; each face becomes a soft ellipse.
    #[serde(default, rename = "type")]
    pub kind: String,
    /// Feed channels as B, G, R.
    #[serde(default)]
    pub bgr: bool,
    /// Run the model at `width` x `height` though it was exported with
    /// another fixed size (fully convolutional models only).
    #[serde(default)]
    pub set_input_size: bool,
    /// Detector: minimum face score (0..1).
    #[serde(default = "face_score")]
    pub score_threshold: f32,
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
    /// Input scale before mean/std (which are in scaled units): 1 for 0..1,
    /// 255 for 0..255.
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
    #[serde(flatten)]
    pub accel: Accel,
}

fn face_score() -> f32 {
    0.6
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

/// A detected face, in image pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
}

/// Decode one stride of YuNet (2023mar) outputs, as OpenCV's FaceDetectorYN:
/// per grid cell a score sqrt(cls * obj), a centre offset and log size.
pub fn yunet_decode(cls: &[f32], obj: &[f32], bbox: &[f32], stride: u32, input_w: u32, threshold: f32) -> Vec<Face> {
    let cols = (input_w / stride) as usize;
    let mut out = Vec::new();
    for i in 0..cls.len().min(obj.len()) {
        let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
        if score < threshold || bbox.len() < (i + 1) * 4 {
            continue;
        }
        let (r, c) = ((i / cols) as f32, (i % cols) as f32);
        let s = stride as f32;
        let b = &bbox[i * 4..i * 4 + 4];
        out.push(Face { cx: (c + b[0]) * s, cy: (r + b[1]) * s, w: b[2].exp() * s, h: b[3].exp() * s, score });
    }
    out
}

fn iou(a: &Face, b: &Face) -> f32 {
    let (ax0, ay0, ax1, ay1) = (a.cx - a.w / 2.0, a.cy - a.h / 2.0, a.cx + a.w / 2.0, a.cy + a.h / 2.0);
    let (bx0, by0, bx1, by1) = (b.cx - b.w / 2.0, b.cy - b.h / 2.0, b.cx + b.w / 2.0, b.cy + b.h / 2.0);
    let iw = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let ih = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    let inter = iw * ih;
    inter / (a.w * a.h + b.w * b.h - inter).max(1e-6)
}

/// Non-maximum suppression: keep the best of overlapping detections.
pub fn nms(mut faces: Vec<Face>, max_iou: f32) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Face> = Vec::new();
    for f in faces {
        if keep.iter().all(|k| iou(k, &f) <= max_iou) {
            keep.push(f);
        }
    }
    keep
}

/// A soft ellipse per face over a (width x height) image, drawn at
/// (ow x oh). The detector's box runs from the brows to the chin, so the
/// ellipse reaches up for the forehead and out to the ears.
pub fn face_matte(faces: &[Face], width: u32, height: u32, ow: u32, oh: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; (ow * oh) as usize];
    for y in 0..oh {
        for x in 0..ow {
            let (px, py) = ((x as f32 + 0.5) / ow as f32 * width as f32, (y as f32 + 0.5) / oh as f32 * height as f32);
            let mut v = 0.0f32;
            for f in faces {
                let (cx, cy, rx, ry) = (f.cx, f.cy - 0.08 * f.h, 0.6 * f.w, 0.72 * f.h);
                let d = (((px - cx) / rx).powi(2) + ((py - cy) / ry).powi(2)).sqrt();
                let t = ((1.0 - d) / 0.25).clamp(0.0, 1.0);
                v = v.max(t * t * (3.0 - 2.0 * t));
            }
            out[(y * ow + x) as usize] = v;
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
        let session = if manifest.set_input_size {
            let bytes = std::fs::read(&model).map_err(|e| bad(format!("{}: {e}", model.display())))?;
            let patched = onnx_patch::set_input_size(&bytes, manifest.height, manifest.width).ok_or_else(|| bad(format!("{}: no 4-D image input to resize", model.display())))?;
            rt.session_with(&model, Some(&patched), &manifest.accel)?
        } else {
            rt.session_on(&model, &manifest.accel)?
        };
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
                let src = if m.bgr { 2 - c } else { c };
                let plane: Vec<f32> = rgb.chunks_exact(3).map(|p| p[src]).collect();
                resize_plane(&plane, width, height, mw, mh).into_iter().map(|v| (v * m.scale - m.mean[c]) / m.std[c]).collect()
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
        let t = std::time::Instant::now();
        let outputs = self.session.run(ort::inputs![input]).map_err(ort_err)?;
        if std::env::var_os("FACET_ML_TRACE").is_some() {
            eprintln!("    session {:?}", t.elapsed());
        }
        if m.kind == "yunet" {
            let get = |name: &str| -> Result<Vec<f32>, MlError> {
                let v = outputs.get(name).ok_or_else(|| MlError::Model { path: m.model.clone(), msg: format!("no output {name}") })?;
                Ok(v.try_extract_tensor::<f32>().map_err(ort_err)?.1.to_vec())
            };
            let mut faces = Vec::new();
            for stride in [8u32, 16, 32] {
                let (cls, obj, bbox) = (get(&format!("cls_{stride}"))?, get(&format!("obj_{stride}"))?, get(&format!("bbox_{stride}"))?);
                faces.extend(yunet_decode(&cls, &obj, &bbox, stride, mw, m.score_threshold));
            }
            let faces = nms(faces, 0.3);
            // Back to the image's own proportions (the input was stretched).
            let (sx, sy) = (width as f32 / mw as f32, height as f32 / mh as f32);
            let faces: Vec<Face> = faces.into_iter().map(|f| Face { cx: f.cx * sx, cy: f.cy * sy, w: f.w * sx, h: f.h * sy, score: f.score }).collect();
            let k = 256.0 / width.max(height) as f32;
            let (ow, oh) = (((width as f32 * k).round() as u32).max(1), ((height as f32 * k).round() as u32).max(1));
            return Ok((ow, oh, face_matte(&faces, width, height, ow, oh)));
        }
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
    // A few threads: the models run alongside (their CPU parts need the cores).
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4);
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
        self.models.iter().zip(["Subject", "Face", "Sky"]).filter_map(|(m, k)| m.as_ref().map(|m| format!("{k}: {} ({})", m.manifest.name, m.manifest.license))).collect()
    }

    /// Mattes for a decoded frame: its ungraded image after geometry, run
    /// through every available model.
    pub fn frame_mattes(&mut self, frame: &facet_core::frame::Frame, input: &facet_colour::InputStage, geometry: Option<&FrameGeometry>) -> Result<Mattes, MlError> {
        self.frame_mattes_for(frame, input, geometry, [true; LAYERS])
    }

    /// [`SmartModels::frame_mattes`] for only the layers a grade reads
    /// (`facet_core::Grade::smart_needs`): models cost tens of ms each.
    pub fn frame_mattes_for(&mut self, frame: &facet_core::frame::Frame, input: &facet_colour::InputStage, geometry: Option<&FrameGeometry>, needs: [bool; LAYERS]) -> Result<Mattes, MlError> {
        let (w, h, rgb) = model_input(frame, input, geometry);
        self.mattes_for(&rgb, w, h, needs)
    }

    /// Run every available model on an sRGB frame (`rgb`: width * height * 3,
    /// display encoded 0..1) and return its mattes.
    pub fn mattes(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Mattes, MlError> {
        self.mattes_for(rgb, width, height, [true; LAYERS])
    }

    pub fn mattes_for(&mut self, rgb: &[f32], width: u32, height: u32, needs: [bool; LAYERS]) -> Result<Mattes, MlError> {
        self.mattes_reusing(rgb, width, height, needs, None)
    }

    /// [`SmartModels::mattes_for`], taking the layers marked in `reuse` from
    /// `prev` (an earlier frame's mattes of the same size) instead of running
    /// their models. Playback uses it to run slow models on fewer frames.
    pub fn mattes_reusing(&mut self, rgb: &[f32], width: u32, height: u32, needs: [bool; LAYERS], reuse: Option<(&Mattes, [bool; LAYERS])>) -> Result<Mattes, MlError> {
        let k = MATTE_LONG_SIDE as f32 / width.max(height) as f32;
        let (w, h) = (((width as f32 * k).round() as u32).max(1), ((height as f32 * k).round() as u32).max(1));
        let mut out = Mattes::new(w, h);
        let mut needs = needs;
        if let Some((prev, layers)) = reuse.filter(|(p, _)| p.width == w && p.height == h) {
            for layer in 0..LAYERS {
                if needs[layer] && layers[layer] && prev.present[layer] {
                    out.set(layer as u32, prev.plane(layer as u32));
                    needs[layer] = false;
                }
            }
        }
        // The models are independent sessions: run them at once (the
        // Neural Engine, GPU and CPU work side by side).
        let trace = std::env::var_os("FACET_ML_TRACE").is_some();
        type Run = Result<(u32, u32, Vec<f32>), MlError>;
        let results: Vec<(usize, Run)> = std::thread::scope(|scope| {
            let jobs: Vec<_> = self
                .models
                .iter_mut()
                .enumerate()
                .filter(|(layer, m)| needs[*layer] && m.is_some())
                .map(|(layer, m)| {
                    let m = m.as_mut().unwrap();
                    let path = m.manifest.model.clone();
                    let job = scope.spawn(move || {
                        let t = std::time::Instant::now();
                        let r = m.run(rgb, width, height);
                        if trace {
                            eprintln!("  {} {:?}", m.manifest.name, t.elapsed());
                        }
                        r
                    });
                    (layer, path, job)
                })
                .collect();
            // A model that panics (inside ONNX Runtime, say) fails this
            // frame's mattes with an error instead of taking the caller down.
            jobs.into_iter().map(|(layer, path, j)| (layer, j.join().unwrap_or_else(|_| Err(MlError::Model { path, msg: "the model crashed".into() })))).collect()
        });
        for (layer, r) in results {
            let (ow, oh, plane) = r?;
            out.set(layer as u32, &resize_plane(&plane, ow, oh, w, h));
        }
        Ok(out)
    }
}
