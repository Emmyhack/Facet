//! Background export of a graded clip or still, and LUT baking.

use facet_colour::{InputStage, OutputTransform, Pipeline};
use facet_core::lut::Lut;
use facet_core::matte::SmartKind;
use facet_core::Grade;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use facet_io::decode::VideoDecoder;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// What an export or batch ends with: the files written, or why it failed.
pub type Outcome = Result<Vec<String>, String>;

pub struct ExportJob {
    pub total: u64,
    pub done: Arc<AtomicU64>,
    pub cancel: Arc<AtomicBool>,
    pub result: Arc<Mutex<Option<Outcome>>>,
    handle: Option<JoinHandle<()>>,
}

impl ExportJob {
    pub fn progress(&self) -> f32 {
        self.done.load(Ordering::Relaxed) as f32 / self.total.max(1) as f32
    }

    /// Ok holds warnings (metadata a format could not carry).
    pub fn finished(&self) -> Option<Outcome> {
        self.result.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

impl Drop for ExportJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct ExportRequest {
    pub source: PathBuf,
    pub output: PathBuf,
    pub input: InputStage,
    /// The clip's layers then its group's, keyframes unresolved.
    pub grade: Grade,
    pub transform: OutputTransform,
    pub target: ExportTarget,
    pub frame_count: u64,
    /// Crop, orientation and lens correction.
    pub geometry: Option<(facet_core::geometry::Geometry, Option<facet_core::geometry::LensCorrection>)>,
    /// How a camera RAW source is developed.
    pub raw: facet_image::RawOptions,
    pub resize: facet_image::Resize,
    /// Smart mask models, for grades that use smart masks (mattes are made
    /// per frame, as in the viewer). None: smart masks select nothing.
    pub smart: Option<crate::smart::Models>,
    /// The clip's OpenFX effects, run on each frame before the grade or
    /// on its graded output (`after`).
    pub effects: Vec<facet_project::EffectSpec>,
    /// A crop to an aspect ratio (Resize::Fill) centres on the faces or the
    /// subject the smart mask models find, instead of the picture's centre.
    pub follow_subject: bool,
}

pub enum ExportTarget {
    Video(ExportCodec),
    Still(facet_image::ExportOptions),
}

/// Start rendering on a worker thread. Uses the GPU pipeline, exactly as the viewer does.
pub fn start(ctx: Arc<GpuContext>, req: ExportRequest) -> ExportJob {
    let total = req.frame_count.max(1);
    spawn(total, move |done, cancel| run(ctx, req, done, cancel))
}

/// Run `work` on a worker thread as a job with progress (`done` out of
/// `total`) and cancellation.
pub fn spawn(total: u64, work: impl FnOnce(&AtomicU64, &AtomicBool) -> Result<Vec<String>, String> + Send + 'static) -> ExportJob {
    let done = Arc::new(AtomicU64::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let result = Arc::new(Mutex::new(None));
    let (d, c, r) = (done.clone(), cancel.clone(), result.clone());
    let spawned = std::thread::Builder::new().name("facet-job".into()).spawn(move || {
        // A panic fails the job with its message; it never leaves the job
        // running forever in the UI.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&d, &c))).unwrap_or_else(|e| {
            let why = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            Err(format!("Export stopped by an internal error: {why}"))
        });
        *r.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
    });
    let handle = match spawned {
        Ok(h) => Some(h),
        Err(e) => {
            *result.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Err(format!("Could not start the export: {e}")));
            None
        }
    };
    ExportJob { total: total.max(1), done, cancel, result, handle }
}

/// Export several clips in one job, with one GPU engine. A failed item does
/// not stop the batch; its error is reported with the warnings.
pub fn start_batch(ctx: Arc<GpuContext>, reqs: Vec<ExportRequest>) -> ExportJob {
    let total = reqs.iter().map(|r| r.frame_count.max(1)).sum();
    spawn(total, move |done, cancel| {
        let mut engine = GradeEngine::new(ctx);
        let mut notes = Vec::new();
        let (mut base, mut failed) = (0u64, 0usize);
        let n = reqs.len();
        for req in reqs {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let frames = req.frame_count.max(1);
            let name = req.output.file_name().unwrap_or_default().to_string_lossy().into_owned();
            match run_on(&mut engine, req, done, base, cancel) {
                Ok(w) => notes.extend(w.into_iter().map(|w| format!("{name}: {w}"))),
                Err(e) if e == "cancelled" => return Err(e),
                Err(e) => {
                    failed += 1;
                    notes.push(format!("{name} failed: {e}"));
                }
            }
            base += frames;
            done.store(base, Ordering::Relaxed);
        }
        if failed == n {
            return Err(notes.join("; "));
        }
        Ok(notes)
    })
}

pub(crate) fn run(ctx: Arc<GpuContext>, req: ExportRequest, done: &AtomicU64, cancel: &AtomicBool) -> Result<Vec<String>, String> {
    run_on(&mut GradeEngine::new(ctx), req, done, 0, cancel)
}

/// Export one clip with `engine`; `done` counts frames from `base`.
fn run_on(engine: &mut GradeEngine, req: ExportRequest, done: &AtomicU64, base: u64, cancel: &AtomicBool) -> Result<Vec<String>, String> {
    let e = |x: facet_io::IoError| x.to_string();
    // Keyframes resolve per frame; a static grade is uploaded once.
    let animated = req.grade.is_animated();
    let cpu = Pipeline::with_input(req.input.clone(), &req.grade.at(0), req.transform);
    engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    engine.set_geometry(req.geometry);
    let codec = match &req.target {
        ExportTarget::Still(opts) => {
            // Full resolution, rgba32float, the same GPU program as the viewer.
            let still = facet_image::load_with(&req.source, &req.raw).map_err(|x| x.to_string())?;
            let (w, h) = engine.output_size(still.frame.width, still.frame.height);
            let focus = bind_mattes(engine, &req, &still.frame, wants_focus(&req, w, h)).unwrap_or([0.5, 0.5]);
            let mut effects = crate::effects::Effects::default();
            let fx = with_effects(&mut effects, &req, &still.frame, 0)?;
            let src = engine.upload(fx.as_ref().unwrap_or(&still.frame), None);
            drop(fx);
            let info = still.info;
            drop(still.frame); // batches of large photos: hold one copy at a time
            engine.render(&src, &ViewOptions::default());
            drop(src);
            let mut rgba = engine.read_output().map_err(|x| x.to_string())?;
            if let Some(after) = effects.apply_after(0, &req.effects, &rgba, w, h, 0.0) {
                rgba = after?;
            }
            let (rgba, nw, nh) = req.resize.apply_at(rgba, w, h, focus);
            let warnings = facet_image::save(&req.output, &rgba, nw, nh, req.transform, &info.metadata, opts).map_err(|x| x.to_string())?;
            done.store(base + 1, Ordering::Relaxed);
            return Ok(warnings);
        }
        ExportTarget::Video(c) => *c,
    };
    let tag = match req.transform {
        OutputTransform::Rec709 => OutputTag::Rec709,
        OutputTransform::Srgb => OutputTag::Srgb,
        OutputTransform::DisplayP3 => OutputTag::DisplayP3,
        OutputTransform::Rec2020Pq => OutputTag::Pq,
        OutputTransform::Rec2020Hlg => OutputTag::Hlg,
    };
    // Decoding, the GPU and encoding run side by side: the decoder and the
    // encoder each on their own thread (FFmpeg contexts stay on the thread
    // that made them), two frames in flight between stages.
    let still = facet_io::is_still(&req.source);
    let (frames_tx, frames_rx) = std::sync::mpsc::sync_channel::<Result<facet_core::frame::Frame, String>>(2);
    let (info_tx, info_rx) = std::sync::mpsc::channel::<Result<facet_io::MediaInfo, String>>();
    std::thread::scope(|scope| {
        let source_path = req.source.clone();
        let raw = req.raw;
        scope.spawn(move || {
            if still {
                // A still exported as video becomes a one frame clip.
                match facet_image::load_with(&source_path, &raw) {
                    Ok(s) => {
                        let _ = info_tx.send(Ok(facet_io::still_media_info(&s.info)));
                        let _ = frames_tx.send(Ok(s.frame));
                    }
                    Err(x) => {
                        let _ = info_tx.send(Err(x.to_string()));
                    }
                }
                return;
            }
            let mut d = match VideoDecoder::open(&source_path) {
                Ok(d) => d,
                Err(x) => {
                    let _ = info_tx.send(Err(x.to_string()));
                    return;
                }
            };
            let _ = info_tx.send(Ok(d.info().clone()));
            loop {
                let next = match d.next_frame() {
                    Ok(Some((_, f))) => Ok(f),
                    Ok(None) => return,
                    Err(x) => Err(x.to_string()),
                };
                let failed = next.is_err();
                // A closed channel: the export stopped.
                if frames_tx.send(next).is_err() || failed {
                    return;
                }
            }
        });
        let info = info_rx.recv().map_err(|_| "the decoder stopped".to_string())??;
        // Even dimensions for 4:2:x codecs.
        let (full_w, full_h) = engine.output_size(info.width, info.height);
        let (out_w, out_h) = req.resize.size(full_w, full_h);
        let settings = ExportSettings { codec, width: out_w & !1, height: out_h & !1, fps_num: info.fps_num, fps_den: info.fps_den, tag };
        // The GPU converts to the codec's Y'CbCr when the graded output goes
        // straight to the encoder: not when effects or resizing need RGBA on
        // the CPU, or PQ light levels are measured from it.
        let (bits, sub_x, sub_y) = codec.yuv_layout();
        let gpu_yuv =
            (tag != OutputTag::Pq && !facet_ofx::effects::Effects::any_after(&req.effects) && req.resize.crop(full_w, full_h) == (0, 0, full_w, full_h) && (out_w, out_h) == (full_w, full_h))
                .then_some(facet_gpu::YuvLayout { bits, sub_x, sub_y, matrix: tag.matrix() });
        let (rgba_tx, rgba_rx) = std::sync::mpsc::sync_channel::<Picture>(2);
        let (output, encode_settings) = (req.output.clone(), settings.clone());
        let encoder = scope.spawn(move || -> Result<(), String> {
            let mut encoder = VideoEncoder::create(&output, encode_settings).map_err(e)?;
            for picture in rgba_rx {
                match picture {
                    Picture::Rgba(rgba) => encoder.write(&rgba),
                    Picture::Yuv(planes) => encoder.write_planes(&planes),
                }
                .map_err(e)?;
            }
            encoder.finish().map_err(e)
        });
        let mut source = None;
        let mut index = 0u64;
        let mut focus = [0.5f32, 0.5];
        let mut effects = crate::effects::Effects::default();
        let rendered = (|| -> Result<(), String> {
            for frame in frames_rx.iter() {
                let frame = frame?;
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                if animated && index > 0 {
                    let cpu = Pipeline::with_input(req.input.clone(), &req.grade.at(index), req.transform);
                    engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
                }
                // A video's crop is placed once, from its first frame.
                if let Some(f) = bind_mattes(engine, &req, &frame, index == 0 && wants_focus(&req, full_w, full_h)) {
                    focus = f;
                }
                let fx = with_effects(&mut effects, &req, &frame, index)?;
                let src = engine.upload(fx.as_ref().unwrap_or(&frame), source.take());
                engine.render(&src, &ViewOptions { frame: index as u32, ..Default::default() });
                if let Some(layout) = gpu_yuv {
                    source = Some(src);
                    let p = engine.read_output_yuv(settings.width, settings.height, layout).map_err(|x| x.to_string())?;
                    let planes = facet_io::convert::YuvPlanes { y: p.y, u: p.u, v: p.v, chroma_width: p.chroma_width, chroma_height: p.chroma_height };
                    if rgba_tx.send(Picture::Yuv(planes)).is_err() {
                        break; // the encoder failed; its error is below
                    }
                    index += 1;
                    done.store(base + index, Ordering::Relaxed);
                    continue;
                }
                let mut rgba = engine.read_output().map_err(|x| x.to_string())?;
                source = Some(src);
                if let Some(after) = effects.apply_after(0, &req.effects, &rgba, full_w, full_h, index as f64) {
                    rgba = after?;
                }
                if req.resize != facet_image::Resize::None {
                    rgba = req.resize.apply_at(rgba, full_w, full_h, focus).0;
                }
                if settings.width != out_w || settings.height != out_h {
                    rgba = crop(&rgba, out_w as usize, settings.width as usize, settings.height as usize);
                }
                if rgba_tx.send(Picture::Rgba(rgba)).is_err() {
                    break; // the encoder failed; its error is below
                }
                index += 1;
                done.store(base + index, Ordering::Relaxed);
            }
            Ok(())
        })();
        // Unblock the decoder and let the encoder finish (or report).
        drop(frames_rx);
        drop(rgba_tx);
        let encoded = encoder.join().unwrap_or_else(|_| Err("the encoder crashed".into()));
        rendered?;
        encoded
    })?;
    Ok(Vec::new())
}

/// The frame through the clip's OpenFX effects before the grade; None without any.
fn with_effects(fx: &mut crate::effects::Effects, req: &ExportRequest, frame: &facet_core::frame::Frame, index: u64) -> Result<Option<facet_core::frame::Frame>, String> {
    fx.apply(0, &req.effects, frame, index as f64).transpose()
}

/// The frame's smart mask mattes, when the grade uses them.
/// Bind the frame's smart mask mattes when the grade uses them, and with
/// `focus`, find where its faces or subject are (None: not found, or no models).
fn bind_mattes(engine: &mut GradeEngine, req: &ExportRequest, frame: &facet_core::frame::Frame, focus: bool) -> Option<[f32; 2]> {
    let grade = req.grade.uses_smart();
    let mut needs = if grade { req.grade.smart_needs() } else { [false; facet_core::matte::LAYERS] };
    if focus {
        needs[SmartKind::Subject.layer() as usize] = true;
        needs[SmartKind::Face.layer() as usize] = true;
    }
    let mattes = match &req.smart {
        Some(models) if needs.iter().any(|n| *n) => crate::smart::compute(models, frame, &req.input, req.geometry.as_ref(), needs).ok(),
        _ => None,
    };
    engine.set_mattes(mattes.as_ref().filter(|_| grade));
    mattes.as_ref().filter(|_| focus).and_then(subject_focus)
}

/// Whether the export crops to an aspect ratio that could follow the subject.
fn wants_focus(req: &ExportRequest, w: u32, h: u32) -> bool {
    req.follow_subject && req.smart.is_some() && req.resize.crop(w, h) != (0, 0, w, h)
}

/// Where the picture's faces are, else its subject: the matte's centre of
/// mass (0..1 of width and height). None when neither covers enough of it.
pub(crate) fn subject_focus(m: &facet_core::matte::Mattes) -> Option<[f32; 2]> {
    let (w, h) = (m.width as usize, m.height as usize);
    let plane = w * h;
    for kind in [SmartKind::Face, SmartKind::Subject] {
        let layer = kind.layer() as usize;
        if !m.present[layer] || plane == 0 {
            continue;
        }
        let data = &m.data[layer * plane..(layer + 1) * plane];
        let (mut mass, mut sx, mut sy) = (0f64, 0f64, 0f64);
        for (i, v) in data.iter().enumerate() {
            let v = v.clamp(0.0, 1.0) as f64;
            mass += v;
            sx += v * ((i % w) as f64 + 0.5);
            sy += v * ((i / w) as f64 + 0.5);
        }
        // Ignore stray specks: at least 0.2% of the picture.
        if mass > 0.002 * plane as f64 {
            return Some([(sx / mass / w as f64) as f32, (sy / mass / h as f64) as f32]);
        }
    }
    None
}

/// A graded frame on its way to the encoder.
enum Picture {
    Rgba(Vec<f32>),
    Yuv(facet_io::convert::YuvPlanes),
}

fn crop(rgba: &[f32], src_w: usize, w: usize, h: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        out.extend_from_slice(&rgba[y * src_w * 4..y * src_w * 4 + w * 4]);
    }
    out
}

/// Bake the whole pipeline (input transform, grade, output transform) into a
/// 3D LUT. Input: the clip's signal (0 = video black, 1 = video white, the
/// convention Resolve uses for video level clips). Output: display values.
pub fn bake_lut(input: &InputStage, grade: &Grade, output: OutputTransform, size: u32, title: &str) -> Lut {
    let p = Pipeline::with_input(input.clone(), grade, output);
    let n = size as usize;
    let s = (n - 1) as f32;
    let data: Vec<f32> = (0..n * n * n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let (r, g, b) = (i % n, (i / n) % n, i / (n * n));
            let o = p.process([r as f32 / s, g as f32 / s, b as f32 / s]);
            o.map(|v| v.clamp(0.0, 1.0))
        })
        .collect();
    Lut { kind: facet_core::lut::LutKind::ThreeD, size, domain_min: [0.0; 3], domain_max: [1.0; 3], title: title.to_string(), data }
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_colour::InputTransform;

    #[test]
    fn baked_lut_reproduces_the_pipeline() {
        let mut g = Grade::default();
        g.layers.push(facet_core::Layer { operations: vec![facet_core::Operation::Primaries(facet_core::Primaries { exposure: 0.3, saturation: 1.2, ..Default::default() })], ..Default::default() });
        let lut = bake_lut(&InputTransform::LogC3Awg3.prepare(), &g, OutputTransform::Rec709, 65, "t");
        let back = Lut::parse_cube(&lut.to_cube()).unwrap();
        let p = Pipeline::new(InputTransform::LogC3Awg3, &g, OutputTransform::Rec709);
        // Lattice points hold the pipeline exactly (clamped): no ordering or indexing errors.
        let n = back.size as usize;
        for &(r, g, b) in &[(0usize, 0usize, 0usize), (10, 40, 63), (64, 3, 17), (32, 32, 32)] {
            let s = [r as f32 / 64.0, g as f32 / 64.0, b as f32 / 64.0];
            let idx = (r + g * n + b * n * n) * 3;
            let want = p.process(s).map(|v| v.clamp(0.0, 1.0));
            for c in 0..3 {
                assert!((back.data[idx + c] - want[c]).abs() < 2e-6);
            }
        }
        // Between lattice points: near neutral colours (the bulk of real images)
        // interpolate tightly. Saturated colours near the gamut boundary are where
        // any 3D LUT is least accurate, which is a property of LUTs, not of Facet.
        let mut worst = 0.0f32;
        for i in 0..2000 {
            let t = i as f32 / 2000.0;
            let grey = 0.15 + 0.6 * t;
            let s = [grey + 0.03 * (t * 91.0).sin(), grey + 0.03 * (t * 53.0).cos(), grey + 0.03 * (t * 37.0).sin()];
            let (a, b) = (back.apply(s), p.process(s));
            // Skip cells touching the output clip at 0 or 1: the kink is inside the cell.
            let i0 = s.map(|v| ((v * (n - 1) as f32).floor() as usize).min(n - 2));
            let clipped = (0..8).any(|k| {
                let idx = (i0[0] + (k & 1)) + (i0[1] + ((k >> 1) & 1)) * n + (i0[2] + (k >> 2)) * n * n;
                back.data[idx * 3..idx * 3 + 3].iter().any(|v| *v <= 0.0 || *v >= 1.0)
            });
            if clipped {
                continue;
            }
            for c in 0..3 {
                worst = worst.max((a[c] - b[c]).abs());
            }
        }
        println!("worst near-neutral LUT error {worst}");
        // Under one 8 bit code value (1/255 = 0.0039).
        assert!(worst < 3e-3, "{worst}");
    }

    /// The app's still export path end to end on the GPU: a JPEG opened with
    /// no grade and exported again matches within deltaE 2000 0.5, with the
    /// output ICC profile and the source metadata.
    #[test]
    fn gpu_still_export_round_trip() {
        let Ok(ctx) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("facet_app_still_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Source: an 8 bit sRGB photo like image with EXIF and XMP, written by facet_image.
        let (w, h) = (300u32, 200u32);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let v = [x as f32 / w as f32, y as f32 / h as f32, ((x ^ y) % 64) as f32 / 63.0];
                rgba.extend(v.map(|c| (c * 255.0).round() / 255.0));
                rgba.push(1.0);
            }
        }
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="5"/></rdf:RDF></x:xmpmeta>"#.to_vec();
        let exif = facet_image::metadata::exif_block(&[exif_field()]).unwrap();
        let meta = facet_image::Metadata { exif: Some(exif.clone()), iptc: None, xmp: Some(xmp.clone()) };
        let src = dir.join("in.png");
        let png = facet_image::ExportOptions { format: facet_image::StillFormat::Png { sixteen_bit: false }, ..Default::default() };
        facet_image::save(&src, &rgba, w, h, OutputTransform::Srgb, &meta, &png).unwrap();
        let jpg = dir.join("in.jpg");
        facet_image::save(&jpg, &rgba, w, h, OutputTransform::Srgb, &meta, &facet_image::ExportOptions::default()).unwrap();

        let info = facet_image::probe(&jpg).unwrap();
        let input = facet_colour::InputTransform::IccProfile.prepare_with(info.icc_input.as_ref());
        let out = dir.join("out.jpg");
        let req = ExportRequest {
            source: jpg.clone(),
            output: out.clone(),
            input,
            grade: Grade::default(),
            transform: OutputTransform::Srgb,
            target: ExportTarget::Still(facet_image::ExportOptions::default()),
            frame_count: 1,
            geometry: None,
            raw: Default::default(),
            resize: Default::default(),
            smart: None,
            effects: Vec::new(),
            follow_subject: false,
        };
        let warnings = run(ctx.clone(), req, &AtomicU64::new(0), &AtomicBool::new(false)).unwrap();
        assert!(warnings.is_empty());
        // With geometry: a clockwise quarter turn and a crop of the left half.
        let turned = dir.join("turned.png");
        let geo = facet_core::geometry::Geometry { rotate: 1, crop: [0.0, 0.0, 0.5, 1.0], ..Default::default() };
        let req = ExportRequest {
            source: src.clone(),
            output: turned.clone(),
            input: facet_colour::InputTransform::Srgb.prepare(),
            grade: Grade::default(),
            transform: OutputTransform::Srgb,
            target: ExportTarget::Still(png.clone()),
            frame_count: 1,
            geometry: Some((geo, None)),
            raw: Default::default(),
            resize: Default::default(),
            smart: None,
            effects: Vec::new(),
            follow_subject: false,
        };
        run(ctx.clone(), req, &AtomicU64::new(0), &AtomicBool::new(false)).unwrap();
        let t = image::open(&turned).unwrap().into_rgb8();
        let s = image::open(&src).unwrap().into_rgb8();
        assert_eq!(t.dimensions(), (h / 2, w));
        // Output (x, y) comes from source (y, h - 1 - x) after a clockwise turn.
        for (x, y) in [(0u32, 0u32), (37, 120), (99, 299)] {
            let a = t.get_pixel(x, y).0;
            let b = s.get_pixel(y, h - 1 - x).0;
            assert!(a.iter().zip(b.iter()).all(|(p, q)| (*p as i32 - *q as i32).abs() <= 1), "({x},{y}) {a:?} vs {b:?}");
        }
        let a = image::open(&jpg).unwrap().into_rgb8();
        let b = image::open(&out).unwrap().into_rgb8();
        let lab = |p: &image::Rgb<u8>| facet_colour::metrics::srgb_display_to_lab(p.0.map(|v| v as f32 / 255.0));
        let mean = a.pixels().zip(b.pixels()).map(|(p, q)| facet_colour::metrics::delta_e_2000(lab(p), lab(q))).sum::<f64>() / (w * h) as f64;
        println!("GPU still export round trip: mean deltaE2000 {mean:.3}");
        assert!(mean < 0.5, "{mean}");
        let back = facet_image::probe(&out).unwrap();
        assert_eq!(back.icc, info.icc);
        assert_eq!(back.metadata.exif, Some(exif));
        assert_eq!(back.metadata.xmp, Some(xmp));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn exif_field() -> exif::Field {
        exif::Field { tag: exif::Tag::Make, ifd_num: exif::In::PRIMARY, value: exif::Value::Ascii(vec![b"FacetCam".to_vec()]) }
    }

    #[test]
    fn gpu_yuv_matches_the_cpu_conversion() {
        let Ok(ctx) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let (w, h) = (67u32, 41u32);
        // Out of range values too: both clamp.
        let px: Vec<f32> = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % 1400).map(|v| v as f32 / 1000.0 - 0.2).collect();
        let frame = facet_core::frame::Frame { width: w, height: h, data: facet_core::frame::PixelData::F32(px), decode: facet_core::frame::SignalDecode::FLOAT_RGB };
        let mut engine = GradeEngine::new(ctx);
        let cpu = Pipeline::with_input(facet_colour::InputTransform::Rec709.prepare(), &Grade::default(), OutputTransform::Rec709);
        engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
        let src = engine.upload(&frame, None);
        engine.render(&src, &ViewOptions::default());
        let rgba = engine.read_output().unwrap();
        for codec in ExportCodec::ALL {
            for matrix in [facet_core::frame::YuvMatrix::Bt709, facet_core::frame::YuvMatrix::Bt2020] {
                // The full frame (odd: chroma edges), and an even crop as export takes.
                for (cw, ch) in [(w, h), (w & !1, h & !1)] {
                    let (bits, sx, sy) = codec.yuv_layout();
                    let rgba = crop(&rgba, w as usize, cw as usize, ch as usize);
                    let want = facet_io::convert::rgb_to_yuv_planes(cw as usize, ch as usize, &rgba, bits, sx, sy, matrix);
                    let got = engine.read_output_yuv(cw, ch, facet_gpu::YuvLayout { bits, sub_x: sx, sub_y: sy, matrix }).unwrap();
                    assert_eq!((got.chroma_width, got.chroma_height), (want.chroma_width, want.chroma_height));
                    for (name, a, b) in [("Y", &got.y, &want.y), ("Cb", &got.u, &want.u), ("Cr", &got.v, &want.v)] {
                        assert_eq!(a.len(), b.len());
                        let worst = a.iter().zip(b.iter()).map(|(p, q)| (*p as i32 - *q as i32).abs()).max().unwrap();
                        assert!(worst <= 1, "{} {matrix:?} {cw}x{ch} {name}: off by {worst}", codec.label());
                    }
                }
            }
        }
    }

    #[test]
    fn fill_crops_follow_the_subject() {
        let Ok(ctx) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let rt = match facet_ml::Runtime::shared() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("no ONNX Runtime ({e}): skipped");
                return;
            }
        };
        let dir = std::env::temp_dir().join(format!("facet_follow_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // The test model's subject is anything red: a red square at x = 15%.
        facet_ml::testutil::install_test_model(&dir, "subject", 64, [10.0, 0.0, -10.0], 0.0).unwrap();
        let models: crate::smart::Models = Arc::new(Mutex::new(facet_ml::SmartModels::load(rt, std::slice::from_ref(&dir))));
        let src = dir.join("wide.png");
        let (w, h) = (640u32, 360u32);
        image::RgbImage::from_fn(w, h, |x, y| if (60..130).contains(&x) && (150..220).contains(&y) { image::Rgb([230, 40, 30]) } else { image::Rgb([30, 60, 200]) }).save(&src).unwrap();
        let export = |name: &str, follow: bool| {
            let out = dir.join(name);
            let req = ExportRequest {
                source: src.clone(),
                output: out.clone(),
                input: facet_colour::InputTransform::Srgb.prepare(),
                grade: Grade::default(),
                transform: OutputTransform::Srgb,
                target: ExportTarget::Still(facet_image::ExportOptions { format: facet_image::StillFormat::Png { sixteen_bit: false }, ..Default::default() }),
                frame_count: 1,
                geometry: None,
                raw: Default::default(),
                resize: facet_image::Resize::Fill { width: 180, height: 320 },
                smart: Some(models.clone()),
                effects: Vec::new(),
                follow_subject: follow,
            };
            run(ctx.clone(), req, &AtomicU64::new(0), &AtomicBool::new(false)).unwrap();
            image::open(&out).unwrap().into_rgb8()
        };
        // The 202 px wide crop centres on the square (x 95): it starts at 0.
        let followed = export("followed.png", true);
        assert_eq!(followed.dimensions(), (180, 320));
        let red = |img: &image::RgbImage| img.pixels().filter(|p| p.0[0] > 150 && p.0[2] < 100).count();
        assert!(red(&followed) > 3000, "the subject is in the crop: {}", red(&followed));
        // Centred, the crop (x 219..421) misses it.
        let centred = export("centred.png", false);
        assert_eq!(red(&centred), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn subject_focus_prefers_faces() {
        let (w, h) = (100u32, 50u32);
        let mut m = facet_core::matte::Mattes::new(w, h);
        let plane = (w * h) as usize;
        // A subject on the right, a face on the left.
        for y in 10..40 {
            for x in 60..90 {
                m.data[(y * w + x) as usize] = 1.0;
            }
            for x in 10..20 {
                m.data[plane + (y * w + x) as usize] = 1.0;
            }
        }
        m.present = [true, false, false];
        let f = subject_focus(&m).unwrap();
        assert!((f[0] - 0.75).abs() < 1e-3 && (f[1] - 0.5).abs() < 1e-3, "{f:?}");
        m.present = [true, true, false];
        let f = subject_focus(&m).unwrap();
        assert!((f[0] - 0.15).abs() < 1e-3, "{f:?}");
        // Specks are not a subject.
        let mut speck = facet_core::matte::Mattes::new(w, h);
        speck.data[0] = 1.0;
        speck.present = [true, true, false];
        assert_eq!(subject_focus(&speck), None);
    }

    #[test]
    fn video_fills_a_vertical_frame() {
        let Ok(ctx) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("facet_fill_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("wide.mov");
        let (w, h) = (640u32, 360u32);
        let settings = ExportSettings { codec: ExportCodec::ProRes422Hq, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 };
        let mut enc = VideoEncoder::create(&src, settings).unwrap();
        // A horizontal ramp: the centre column of a 9:16 crop is mid grey.
        let frame: Vec<f32> = (0..w * h).flat_map(|i| [(i % w) as f32 / (w - 1) as f32; 3].into_iter().chain([1.0])).collect();
        for _ in 0..3 {
            enc.write(&frame).unwrap();
        }
        enc.finish().unwrap();
        let out = dir.join("reel.mov");
        let req = ExportRequest {
            source: src.clone(),
            output: out.clone(),
            input: facet_colour::InputTransform::Rec709.prepare(),
            grade: Grade::default(),
            transform: OutputTransform::Rec709,
            target: ExportTarget::Video(ExportCodec::ProRes422Hq),
            frame_count: 3,
            geometry: None,
            raw: Default::default(),
            resize: facet_image::Resize::Fill { width: 180, height: 320 },
            smart: None,
            effects: Vec::new(),
            follow_subject: false,
        };
        run(ctx, req, &AtomicU64::new(0), &AtomicBool::new(false)).unwrap();
        let mut dec = VideoDecoder::open(&out).unwrap();
        assert_eq!((dec.info().width, dec.info().height), (180, 320));
        let (_, f) = dec.next_frame().unwrap().unwrap();
        // Left edge of the output is the source's x = 218 (of 640).
        let px = |x: usize| {
            let i = (160 * 180 + x) * 4;
            let code = match &f.data {
                facet_core::frame::PixelData::F32(d) => [d[i], d[i + 1], d[i + 2]],
                facet_core::frame::PixelData::U16(d) => [d[i] as f32, d[i + 1] as f32, d[i + 2] as f32],
            };
            f.decode.apply(code)[1]
        };
        assert!((px(0) - 218.0 / 639.0).abs() < 0.03 && (px(179) - 421.0 / 639.0).abs() < 0.03, "{} {}", px(0), px(179));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batch_resizes_and_survives_a_bad_file() {
        let Ok(ctx) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let dir = std::env::temp_dir().join(format!("facet_batch_small_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("in.png");
        image::RgbImage::from_fn(400, 300, |x, y| image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])).save(&src).unwrap();
        let req = |source: PathBuf, name: &str, resize| ExportRequest {
            source,
            output: dir.join(name),
            input: facet_colour::InputTransform::Srgb.prepare(),
            grade: Grade::default(),
            transform: OutputTransform::Srgb,
            target: ExportTarget::Still(facet_image::ExportOptions::default()),
            frame_count: 1,
            geometry: None,
            raw: Default::default(),
            resize,
            smart: None,
            effects: Vec::new(),
            follow_subject: false,
        };
        let reqs = vec![
            req(src.clone(), "a.jpg", facet_image::Resize::LongEdge(100)),
            req(dir.join("missing.png"), "b.jpg", facet_image::Resize::None),
            req(src.clone(), "c.jpg", facet_image::Resize::Height(60)),
            req(src.clone(), "d.jpg", facet_image::Resize::Fill { width: 80, height: 100 }),
        ];
        let job = start_batch(ctx, reqs);
        let r = loop {
            if let Some(r) = job.finished() {
                break r;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        let notes = r.unwrap();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].starts_with("b.jpg failed"), "{notes:?}");
        assert_eq!(image::image_dimensions(dir.join("a.jpg")).unwrap(), (100, 75));
        assert_eq!(image::image_dimensions(dir.join("c.jpg")).unwrap(), (80, 60));
        // 4:5 from 4:3: the centre 240 x 300, scaled down.
        assert_eq!(image::image_dimensions(dir.join("d.jpg")).unwrap(), (80, 100));
        assert_eq!(job.progress(), 1.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Peak physical memory of this process (on macOS including GPU memory).
    fn peak_memory() -> u64 {
        memory().1
    }

    /// (current, peak) physical memory; current is 0 where unknown.
    fn memory() -> (u64, u64) {
        #[cfg(target_os = "macos")]
        // SAFETY: rusage_info_v4 is plain integers (zero is valid), and
        // proc_pid_rusage fills that struct for this process when asked for V4.
        unsafe {
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            let p = &mut info as *mut libc::rusage_info_v4 as *mut libc::rusage_info_t;
            if libc::proc_pid_rusage(std::process::id() as i32, libc::RUSAGE_INFO_V4, p) == 0 {
                return (info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint);
            }
        }
        (0, linux_peak())
    }

    fn linux_peak() -> u64 {
        // Linux: VmHWM (resident high water mark).
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
            .map(|kb| kb * 1024)
            .unwrap_or(0)
    }

    /// v0.2 acceptance: batch export of 500 x 24 MP RAW to JPEG stays under
    /// 4 GB. FACET_BATCH_N sets the count (default 20).
    #[test]
    #[ignore]
    fn batch_export_memory() {
        let Ok(ctx) = GpuContext::headless() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let n: usize = std::env::var("FACET_BATCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
        let dir = std::env::temp_dir().join(format!("facet_batch_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dng = dir.join("src.dng");
        facet_image::testutil::gradient_dng(&dng, 6000, 4000);
        let info = facet_image::probe(&dng).unwrap();
        let input = info.raw.as_ref().unwrap().colour.input_stage(&facet_colour::raw::WhiteBalance::AsShot, Default::default());
        // A realistic photo grade: tone, colour and spatial controls (pyramid).
        let grade = Grade {
            layers: vec![facet_core::Layer {
                operations: vec![
                    facet_core::Operation::Primaries(facet_core::Primaries { exposure: 0.3, saturation: 1.1, ..Default::default() }),
                    facet_core::Operation::Photo(facet_core::grade::PhotoControls { clarity: 0.3, shadows: 0.2, vignette: -0.2, ..Default::default() }),
                ],
                ..Default::default()
            }],
        };
        let reqs: Vec<ExportRequest> = (0..n)
            .map(|i| ExportRequest {
                source: dng.clone(),
                output: dir.join(format!("out_{i:04}.jpg")),
                input: input.clone(),
                grade: grade.clone(),
                transform: OutputTransform::Srgb,
                target: ExportTarget::Still(facet_image::ExportOptions::default()),
                frame_count: 1,
                geometry: None,
                raw: Default::default(),
                resize: Default::default(),
                smart: None,
                effects: Vec::new(),
                follow_subject: false,
            })
            .collect();
        let start = std::time::Instant::now();
        let job = start_batch(ctx, reqs);
        let mut removed = 0usize;
        let mut samples: Vec<(usize, u64)> = Vec::new();
        let result = loop {
            if let Some(r) = job.finished() {
                break r;
            }
            // Keep the disk small: finished outputs can go.
            let done = job.done.load(Ordering::Relaxed) as usize;
            if done > 0 && done.is_multiple_of(25) && samples.last().map(|s| s.0) != Some(done) {
                samples.push((done, memory().0));
            }
            while removed + 1 < done {
                let _ = std::fs::remove_file(dir.join(format!("out_{removed:04}.jpg")));
                removed += 1;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        };
        let secs = start.elapsed().as_secs_f64();
        let warnings = result.unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let last = image::open(dir.join(format!("out_{:04}.jpg", n - 1))).unwrap();
        assert_eq!((last.width(), last.height()), (6000, 4000));
        let peak = peak_memory();
        println!("batch of {n} x 24 MP RAW to JPEG: {:.2} s each, peak memory {:.2} GB", secs / n as f64, peak as f64 / (1u64 << 30) as f64);
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        println!("current memory by images done: {}", samples.iter().map(|(n, b)| format!("{n}: {:.2}", gb(*b))).collect::<Vec<_>>().join(", "));
        assert!(peak < 4 << 30, "peak {peak}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod job_tests {
    use super::*;

    #[test]
    fn a_panicking_job_fails_instead_of_running_forever() {
        let job = spawn(1, |_, _| panic!("boom"));
        let t = std::time::Instant::now();
        while job.finished().is_none() && t.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let err = job.finished().expect("finished").unwrap_err();
        assert!(err.contains("internal error") && err.contains("boom"), "{err}");
        let ok = spawn(1, |done, _| {
            done.store(1, Ordering::Relaxed);
            Ok(vec!["warning".into()])
        });
        drop(ok);
    }
}
