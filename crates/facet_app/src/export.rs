//! Background export of a graded clip, and LUT baking.

use facet_colour::{InputTransform, OutputTransform, Pipeline};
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
    pub output: PathBuf,
    pub total: u64,
    pub done: Arc<AtomicU64>,
    pub cancel: Arc<AtomicBool>,
    pub result: Arc<Mutex<Option<Result<(), String>>>>,
    handle: Option<JoinHandle<()>>,
}

impl ExportJob {
    pub fn progress(&self) -> f32 {
        self.done.load(Ordering::Relaxed) as f32 / self.total.max(1) as f32
    }

    pub fn finished(&self) -> Option<Result<(), String>> {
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
    pub input: InputTransform,
    pub grade: Grade,
    pub transform: OutputTransform,
    pub codec: ExportCodec,
    pub frame_count: u64,
}

/// Start rendering on a worker thread. Uses the GPU pipeline, exactly as the viewer does.
pub fn start(ctx: Arc<GpuContext>, req: ExportRequest) -> ExportJob {
    let done = Arc::new(AtomicU64::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let result = Arc::new(Mutex::new(None));
    let (d, c, r) = (done.clone(), cancel.clone(), result.clone());
    let output = req.output.clone();
    let total = req.frame_count.max(1);
    let handle = std::thread::Builder::new()
        .name("facet-export".into())
        .spawn(move || {
            let res = run(ctx, req, &d, &c);
            *r.lock().unwrap() = Some(res);
        })
        .ok();
    ExportJob { output, total, done, cancel, result, handle }
}

fn run(ctx: Arc<GpuContext>, req: ExportRequest, done: &AtomicU64, cancel: &AtomicBool) -> Result<(), String> {
    let e = |x: facet_io::IoError| x.to_string();
    let cpu = Pipeline::new(req.input, &req.grade, req.transform);
    let mut engine = GradeEngine::new(ctx);
    engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    let tag = match req.transform {
        OutputTransform::Rec709 => OutputTag::Rec709,
        OutputTransform::Srgb => OutputTag::Srgb,
    };
    let still = facet_io::is_still(&req.source);
    let (mut decoder, still_frame, info) = if still {
        let f = facet_io::still::load(&req.source).map_err(e)?;
        let info = facet_io::MediaInfo { width: f.width, height: f.height, fps_num: 24, fps_den: 1, frame_count: 1, ..Default::default() };
        (None, Some(f), info)
    } else {
        let d = VideoDecoder::open(&req.source).map_err(e)?;
        let info = d.info().clone();
        (Some(d), None, info)
    };
    // Even dimensions for 4:2:x codecs.
    let settings = ExportSettings { codec: req.codec, width: info.width & !1, height: info.height & !1, fps_num: info.fps_num, fps_den: info.fps_den, tag };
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
        let src = engine.upload(&frame, source.take());
        engine.render(&src, &ViewOptions::default());
        let mut rgba = engine.read_output().map_err(|x| x.to_string())?;
        source = Some(src);
        if settings.width != info.width || settings.height != info.height {
            rgba = crop(&rgba, info.width as usize, settings.width as usize, settings.height as usize);
        }
        encoder.write(&rgba).map_err(e)?;
        index += 1;
        done.store(index, Ordering::Relaxed);
    }
    encoder.finish().map_err(e)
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
pub fn bake_lut(input: InputTransform, grade: &Grade, output: OutputTransform, size: u32, title: &str) -> Lut {
    let p = Pipeline::new(input, grade, output);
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

    #[test]
    fn baked_lut_reproduces_the_pipeline() {
        let mut g = Grade::default();
        g.layers.push(facet_core::Layer {
            operations: vec![facet_core::Operation::Primaries(facet_core::Primaries { exposure: 0.3, saturation: 1.2, ..Default::default() })],
            ..Default::default()
        });
        let lut = bake_lut(InputTransform::LogC3Awg3, &g, OutputTransform::Rec709, 65, "t");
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
}
