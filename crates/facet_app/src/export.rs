//! Background export of a graded clip or still, and LUT baking.

use facet_colour::{InputStage, OutputTransform, Pipeline};
use facet_core::lut::Lut;
use facet_core::Grade;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use facet_io::decode::VideoDecoder;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub struct ExportJob {
    pub total: u64,
    pub done: Arc<AtomicU64>,
    pub cancel: Arc<AtomicBool>,
    pub result: Arc<Mutex<Option<Result<Vec<String>, String>>>>,
    handle: Option<JoinHandle<()>>,
}

impl ExportJob {
    pub fn progress(&self) -> f32 {
        self.done.load(Ordering::Relaxed) as f32 / self.total.max(1) as f32
    }

    /// Ok holds warnings (metadata a format could not carry).
    pub fn finished(&self) -> Option<Result<Vec<String>, String>> {
        self.result.lock().unwrap().clone()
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
    let handle = std::thread::Builder::new()
        .name("facet-job".into())
        .spawn(move || {
            let res = work(&d, &c);
            *r.lock().unwrap() = Some(res);
        })
        .ok();
    ExportJob { total: total.max(1), done, cancel, result, handle }
}

fn run(ctx: Arc<GpuContext>, req: ExportRequest, done: &AtomicU64, cancel: &AtomicBool) -> Result<Vec<String>, String> {
    let e = |x: facet_io::IoError| x.to_string();
    // Keyframes resolve per frame; a static grade is uploaded once.
    let animated = req.grade.is_animated();
    let cpu = Pipeline::with_input(req.input.clone(), &req.grade.at(0), req.transform);
    let mut engine = GradeEngine::new(ctx);
    engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    engine.set_geometry(req.geometry);
    let codec = match &req.target {
        ExportTarget::Still(opts) => {
            // Full resolution, rgba32float, the same GPU program as the viewer.
            let still = facet_image::load_with(&req.source, &req.raw).map_err(|x| x.to_string())?;
            let src = engine.upload(&still.frame, None);
            engine.render(&src, &ViewOptions::default());
            let rgba = engine.read_output().map_err(|x| x.to_string())?;
            let (w, h) = engine.output_size(still.frame.width, still.frame.height);
            let warnings = facet_image::save(&req.output, &rgba, w, h, req.transform, &still.info.metadata, opts).map_err(|x| x.to_string())?;
            done.store(1, Ordering::Relaxed);
            return Ok(warnings);
        }
        ExportTarget::Video(c) => *c,
    };
    let tag = match req.transform {
        OutputTransform::Rec709 => OutputTag::Rec709,
        OutputTransform::Srgb => OutputTag::Srgb,
    };
    // A still exported as video becomes a one frame clip.
    let (mut decoder, still_frame, info) = if facet_io::is_still(&req.source) {
        let s = facet_image::load_with(&req.source, &req.raw).map_err(|x| x.to_string())?;
        let info = facet_io::still_media_info(&s.info);
        (None, Some(s.frame), info)
    } else {
        let d = VideoDecoder::open(&req.source).map_err(e)?;
        let info = d.info().clone();
        (Some(d), None, info)
    };
    // Even dimensions for 4:2:x codecs.
    let (out_w, out_h) = engine.output_size(info.width, info.height);
    let settings = ExportSettings { codec, width: out_w & !1, height: out_h & !1, fps_num: info.fps_num, fps_den: info.fps_den, tag };
    let mut encoder = VideoEncoder::create(&req.output, settings.clone()).map_err(e)?;
    let mut source = None;
    let mut index = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let frame = match (&mut decoder, &still_frame) {
            (Some(d), _) => match d.next_frame().map_err(e)? {
                Some((_, f)) => f,
                None => break,
            },
            (None, Some(f)) if index == 0 => f.clone(),
            _ => break,
        };
        if animated && index > 0 {
            let cpu = Pipeline::with_input(req.input.clone(), &req.grade.at(index), req.transform);
            engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
        }
        let src = engine.upload(&frame, source.take());
        engine.render(&src, &ViewOptions { frame: index as u32, ..Default::default() });
        let mut rgba = engine.read_output().map_err(|x| x.to_string())?;
        source = Some(src);
        if settings.width != out_w || settings.height != out_h {
            rgba = crop(&rgba, out_w as usize, settings.width as usize, settings.height as usize);
        }
        encoder.write(&rgba).map_err(e)?;
        index += 1;
        done.store(index, Ordering::Relaxed);
    }
    encoder.finish().map_err(e)?;
    Ok(Vec::new())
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
        g.layers.push(facet_core::Layer {
            operations: vec![facet_core::Operation::Primaries(facet_core::Primaries { exposure: 0.3, saturation: 1.2, ..Default::default() })],
            ..Default::default()
        });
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
}
