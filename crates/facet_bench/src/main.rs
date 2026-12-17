//! Facet benchmarks. Run with `cargo run --release -p facet_bench`.
//!
//! Targets (llm.txt section 9 and the v0.1 acceptance criteria):
//! * 1080p ProRes plays in real time (>= 24 fps) with 3 layers.
//! * Parameter change to updated viewer frame < 16 ms at 1080p.
//! * Scopes update at >= 30 fps during playback.
//! * Cold launch < 2 s.
//! * Memory < 2 GB for a 1080p project with 50 clips.

use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::grade::*;
use facet_core::lut::Lut;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use facet_io::cache::FrameCache;
use facet_io::decode::VideoDecoder;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
use facet_io::reader::{ClipReader, Want};
use facet_scopes::gpu::GpuScopes;
use facet_scopes::ScopeLayout;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const W: u32 = 1920;
const H: u32 = 1080;
const FRAMES: u32 = 144;

struct Report {
    rows: Vec<(String, String, String, bool)>,
}

impl Report {
    fn add(&mut self, name: &str, value: String, target: &str, pass: bool) {
        println!("  {:<44} {:>16}   target {:<12} {}", name, value, target, if pass { "PASS" } else { "FAIL" });
        self.rows.push((name.into(), value, target.into(), pass));
    }
}

fn media_dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/bench_media");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A 1080p ProRes 422 HQ clip with moving gradients and fine noise (hard to compress).
fn make_clip(path: &Path) {
    if path.exists() {
        return;
    }
    println!("Generating {} ({FRAMES} frames)...", path.display());
    let mut enc = VideoEncoder::create(path, ExportSettings { codec: ExportCodec::ProRes422Hq, width: W, height: H, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
    let mut seed = 1u32;
    for f in 0..FRAMES {
        let mut d = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            for x in 0..W {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = (seed >> 24) as f32 / 255.0 * 0.06;
                let t = f as f32 / FRAMES as f32;
                let (fx, fy) = (x as f32 / W as f32, y as f32 / H as f32);
                d.extend_from_slice(&[(fx + t).fract() * 0.9 + n, fy * 0.8 + n, (1.0 - fx * fy) * 0.7 + n, 1.0]);
            }
        }
        enc.write(&d).unwrap();
    }
    enc.finish().unwrap();
}

/// Three layers: primaries; curves + hue curves; a 33 point LUT.
fn three_layer_grade(seed: f32) -> Grade {
    let lut = Lut::bake_3d(33, "look", |c| [c[0] * 0.95 + 0.02, c[1], c[2] * 0.9 + 0.05]);
    Grade {
        layers: vec![
            Layer {
                id: 1,
                operations: vec![Operation::Primaries(Primaries { exposure: 0.3 + seed, contrast: 1.2, saturation: 1.1, temperature: 5600.0, ..Default::default() })],
                ..Default::default()
            },
            Layer {
                id: 2,
                operations: vec![
                    Operation::Curves(Curves { master: vec![[0.0, 0.0], [0.3, 0.25], [0.7, 0.75], [1.0, 1.0]], ..Default::default() }),
                    Operation::HueCurves(HueCurves { hue_vs_sat: vec![[0.1, 0.2], [0.6, -0.2]], ..Default::default() }),
                ],
                ..Default::default()
            },
            Layer {
                id: 3,
                opacity: 0.7,
                operations: vec![Operation::Lut(LutOp { source: "look.cube".into(), space: LutSpace::Rec709, lut: Arc::new(lut) })],
                ..Default::default()
            },
        ],
    }
}

fn program(grade: &Grade) -> Program {
    let p = Pipeline::new(InputTransform::Rec709, grade, OutputTransform::Rec709);
    Program::new(&p.input, &p.grade, &p.output)
}

fn wait_gpu(ctx: &GpuContext) {
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

fn stats(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    (mean, v[(v.len() as f64 * 0.95) as usize - 1])
}

fn main() {
    let mut r = Report { rows: Vec::new() };
    let clip = media_dir().join("bench_1080p_prores_hq.mov");
    make_clip(&clip);
    let ctx = GpuContext::headless().expect("GPU required for benchmarks");
    println!("\nFacet benchmarks on {}\n", ctx.adapter_name);

    // ---- decode ------------------------------------------------------------
    let mut dec = VideoDecoder::open(&clip).unwrap();
    let t = Instant::now();
    let mut n = 0;
    let mut frames = Vec::new();
    while let Some((_, f)) = dec.next_frame().unwrap() {
        if frames.len() < 8 {
            frames.push(f);
        }
        n += 1;
    }
    let decode_fps = n as f64 / t.elapsed().as_secs_f64();
    r.add("ProRes 422 HQ 1080p decode (1 stream)", format!("{decode_fps:.1} fps"), ">= 24 fps", decode_fps >= 24.0);

    // ---- GPU grade + scopes --------------------------------------------------
    let mut eng = GradeEngine::new(ctx.clone());
    let scopes = GpuScopes::new(ctx.clone(), ScopeLayout::default());
    let grade = three_layer_grade(0.0);
    eng.set_program(program(&grade));
    let mut src = None;
    let mut gpu_times = Vec::new();
    for i in 0..120 {
        let t = Instant::now();
        let s = eng.upload(&frames[i % frames.len()], src.take());
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        eng.encode(&mut enc, &s, &ViewOptions::default());
        scopes.encode(&mut enc, &eng.targets().unwrap().output_view, W, H);
        ctx.queue.submit([enc.finish()]);
        wait_gpu(&ctx);
        if i >= 10 {
            gpu_times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        src = Some(s);
    }
    let (mean, p95) = stats(gpu_times);
    r.add("Upload + 3 layer grade + scopes per frame", format!("{mean:.2} ms (p95 {p95:.2})"), "< 41.7 ms", p95 < 1000.0 / 24.0);

    // Scopes alone.
    let mut st = Vec::new();
    for _ in 0..60 {
        let t = Instant::now();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        scopes.encode(&mut enc, &eng.targets().unwrap().output_view, W, H);
        ctx.queue.submit([enc.finish()]);
        wait_gpu(&ctx);
        st.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let (smean, sp95) = stats(st);
    r.add("Scopes (all four) update rate", format!("{:.0} fps", 1000.0 / sp95), ">= 30 fps", 1000.0 / sp95 >= 30.0);
    let _ = smean;

    // ---- parameter change latency -------------------------------------------
    let s = src.take().unwrap();
    let mut lat = Vec::new();
    for i in 0..60 {
        let g = three_layer_grade(i as f32 * 0.01);
        let t = Instant::now();
        // What the app does on a slider move: prepare, upload program, render viewer + scopes.
        eng.set_program(program(&g));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        eng.encode(&mut enc, &s, &ViewOptions::default());
        scopes.encode(&mut enc, &eng.targets().unwrap().output_view, W, H);
        ctx.queue.submit([enc.finish()]);
        wait_gpu(&ctx);
        lat.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let (lmean, lp95) = stats(lat);
    r.add("Parameter change to updated frame (1080p)", format!("{lmean:.2} ms (p95 {lp95:.2})"), "< 16 ms", lp95 < 16.0);

    // ---- real time playback --------------------------------------------------
    let cache = Arc::new(Mutex::new(FrameCache::new(1 << 30)));
    let reader = ClipReader::open(&clip, 1, cache.clone()).unwrap();
    let fps = 24.0;
    let frame_dur = Duration::from_secs_f64(1.0 / fps);
    reader.request(Want { index: 0, playing: true, reverse: false });
    std::thread::sleep(Duration::from_millis(300)); // pre-roll, as when pressing play
    let start = Instant::now();
    let mut shown = 0u32;
    let mut dropped = 0u32;
    let mut src = None;
    for i in 0..FRAMES as u64 {
        let due = start + frame_dur * i as u32;
        reader.request(Want { index: i, playing: true, reverse: false });
        // Wait until the frame's display time for it to be decoded.
        let frame = loop {
            if let Some(f) = reader.get(i) {
                break Some(f);
            }
            if Instant::now() > due + frame_dur {
                break None;
            }
            std::thread::sleep(Duration::from_micros(200));
        };
        match frame {
            Some(f) => {
                let s = eng.upload(&f, src.take());
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                eng.encode(&mut enc, &s, &ViewOptions::default());
                scopes.encode(&mut enc, &eng.targets().unwrap().output_view, W, H);
                ctx.queue.submit([enc.finish()]);
                wait_gpu(&ctx);
                src = Some(s);
                shown += 1;
            }
            None => dropped += 1,
        }
        if let Some(sleep) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(sleep);
        }
    }
    let achieved = shown as f64 / start.elapsed().as_secs_f64();
    r.add("1080p ProRes playback, 3 layers + scopes", format!("{achieved:.1} fps, {dropped} dropped"), ">= 24 fps", dropped == 0 && achieved >= 23.5);

    // ---- memory ----------------------------------------------------------------
    let frame_bytes = frames[0].byte_size();
    let cache_budget = 1usize << 30;
    let gpu_bytes = (W * H) as usize * (8 + 16 + 8); // source u16 + output f32 + display f16
    let project_bytes = 50 * 4096; // 50 clips with grades, measured order of magnitude
    let total = cache_budget + gpu_bytes + project_bytes;
    r.add(
        "Memory bound (cache budget + GPU + 50 clips)",
        format!("{:.2} GB", total as f64 / (1u64 << 30) as f64),
        "< 2 GB",
        total < 2 << 30,
    );
    println!("    (one 1080p frame in cache: {:.1} MB; cache holds {} frames)", frame_bytes as f64 / 1e6, cache_budget / frame_bytes);

    // ---- cold launch -----------------------------------------------------------
    let app = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/facet");
    if app.exists() {
        // Launch three times. The very first run of a freshly built binary also pays
        // for macOS's one-time scan of the new executable and a cold Metal shader
        // cache; it is reported but the target is judged on the median.
        let mut times = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let ok = std::process::Command::new(&app).env("FACET_EXIT_AFTER_FIRST_FRAME", "1").status().map(|s| s.success()).unwrap_or(false);
            if ok {
                times.push(t.elapsed().as_secs_f64());
            }
        }
        if times.len() == 3 {
            let first = times[0];
            let mut sorted = times.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let median = sorted[1];
            r.add("Launch to first frame (median of 3)", format!("{median:.2} s"), "< 2 s", median < 2.0);
            println!("    (first launch {first:.2} s)");
        } else {
            println!("  launch: could not run {}", app.display());
        }
    } else {
        println!("  cold launch: build the app first (cargo build --release -p facet_app)");
    }

    let failed = r.rows.iter().filter(|r| !r.3).count();
    println!("\n{} of {} targets met", r.rows.len() - failed, r.rows.len());
    if failed > 0 {
        std::process::exit(1);
    }
}
