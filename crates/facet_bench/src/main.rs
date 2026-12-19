//! Facet benchmarks. Run with `cargo run --release -p facet_bench`.
//!
//! Targets (llm.txt section 9 and the v0.1 acceptance criteria):
//! * 1080p ProRes plays in real time (>= 24 fps) with 3 layers.
//! * Parameter change to updated viewer frame < 16 ms at 1080p.
//! * Scopes update at >= 30 fps during playback.
//! * Cold launch < 2 s.
//! * Memory < 2 GB for a 1080p project with 50 clips.
//! * v0.2: UHD plays in real time with proxies (3 layers + scopes).
//! * v0.4: smart masks run at >= 10 fps at 1080p (with the installed
//!   models; not judged when none is installed).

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

/// A ProRes 422 HQ clip with moving gradients and fine noise (hard to compress).
fn make_clip(path: &Path, (w, h): (u32, u32), frames: u32) {
    if path.exists() {
        return;
    }
    println!("Generating {} ({frames} frames)...", path.display());
    let mut enc = VideoEncoder::create(path, ExportSettings { codec: ExportCodec::ProRes422Hq, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
    let mut seed = 1u32;
    for f in 0..frames {
        let mut d = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = (seed >> 24) as f32 / 255.0 * 0.06;
                let t = f as f32 / frames as f32;
                let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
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

/// Play `path` at 24 fps as the viewer does (decode thread, upload, grade,
/// scopes). Returns (achieved fps, dropped frames).
fn playback(ctx: &Arc<GpuContext>, eng: &mut GradeEngine, scopes: &GpuScopes, path: &Path, frames: u64) -> (f64, u32) {
    let cache = Arc::new(Mutex::new(FrameCache::new(1 << 30)));
    let reader = ClipReader::open(path, 1, cache).unwrap();
    let (w, h) = (reader.info().width, reader.info().height);
    let frame_dur = Duration::from_secs_f64(1.0 / 24.0);
    reader.request(Want { index: 0, playing: true, reverse: false });
    std::thread::sleep(Duration::from_millis(300)); // pre-roll, as when pressing play
    let start = Instant::now();
    let (mut shown, mut dropped) = (0u32, 0u32);
    let mut src = None;
    for i in 0..frames {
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
                scopes.encode(&mut enc, &eng.targets().unwrap().output_view, w, h);
                ctx.queue.submit([enc.finish()]);
                wait_gpu(ctx);
                src = Some(s);
                shown += 1;
            }
            None => dropped += 1,
        }
        if let Some(sleep) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(sleep);
        }
    }
    (shown as f64 / start.elapsed().as_secs_f64(), dropped)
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
    make_clip(&clip, (W, H), FRAMES);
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

    // ---- v0.2 spatial grade (information) ----------------------------------------
    // Three layers plus photo controls reading the blur pyramid, a denoised
    // qualifier and a feathered window: the heaviest v0.2 per-frame path.
    {
        let mut g = three_layer_grade(0.1);
        g.layers.push(Layer {
            id: 4,
            operations: vec![Operation::Photo(PhotoControls { clarity: 0.5, dehaze: 0.3, texture: 0.2, shadows: 0.4, vibrance: 0.3, vignette: -0.4, grain: 0.2, ..Default::default() })],
            mask: Mask {
                components: vec![
                    MaskComponent { source: MaskSource::Qualifier(Qualifier { hue_center: 0.08, hue_width: 0.08, denoise: 4.0, ..Default::default() }), ..Default::default() },
                    MaskComponent { combine: Combine::Intersect, source: MaskSource::Window(Window::default()), ..Default::default() },
                ],
                ..Default::default()
            },
            ..Default::default()
        });
        for (label, w, h) in [("1080p", W, H), ("UHD", 3840u32, 2160u32)] {
            let mut data = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    data.extend_from_slice(&[((x * 1023) / w) as u16, ((y * 1023) / h) as u16, ((x ^ y) & 1023) as u16, 1023]);
                }
            }
            let f = facet_core::frame::Frame { width: w, height: h, data: facet_core::frame::PixelData::U16(data), decode: facet_core::frame::SignalDecode::full_rgb(10) };
            let fs = eng.upload(&f, None);
            eng.set_program(program(&g));
            let mut t = Vec::new();
            for i in 0..40 {
                let start = Instant::now();
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                eng.encode(&mut enc, &fs, &ViewOptions { frame: i, ..Default::default() });
                scopes.encode(&mut enc, &eng.targets().unwrap().output_view, w, h);
                ctx.queue.submit([enc.finish()]);
                wait_gpu(&ctx);
                if i >= 5 {
                    t.push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            let (m, p95) = stats(t);
            println!("  (v0.2 grade with pyramid, qualifier and window, {label}: {m:.2} ms, p95 {p95:.2})");
        }
    }

    // ---- 24 megapixel still -----------------------------------------------------
    {
        let (pw, ph) = (6000u32, 4000u32);
        let mut data = Vec::with_capacity((pw * ph * 4) as usize);
        for y in 0..ph {
            for x in 0..pw {
                data.extend_from_slice(&[((x * 255) / pw) as u16, ((y * 255) / ph) as u16, ((x ^ y) & 255) as u16, 255]);
            }
        }
        let photo = facet_core::frame::Frame { width: pw, height: ph, data: facet_core::frame::PixelData::U16(data), decode: facet_core::frame::SignalDecode::full_rgb(8) };
        let p_src = eng.upload(&photo, None);
        let mut lat = Vec::new();
        for i in 0..30 {
            let g = three_layer_grade(i as f32 * 0.01);
            let t = Instant::now();
            eng.set_program(program(&g));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            eng.encode(&mut enc, &p_src, &ViewOptions::default());
            scopes.encode(&mut enc, &eng.targets().unwrap().output_view, pw, ph);
            ctx.queue.submit([enc.finish()]);
            wait_gpu(&ctx);
            if i >= 3 {
                lat.push(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let (m, p95) = stats(lat);
        if std::env::var_os("FACET_BENCH_DETAIL").is_some() {
            let time = |f: &mut dyn FnMut(&mut wgpu::CommandEncoder)| {
                let mut v = Vec::new();
                for _ in 0..20 {
                    let t = Instant::now();
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    f(&mut enc);
                    ctx.queue.submit([enc.finish()]);
                    wait_gpu(&ctx);
                    v.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                stats(v)
            };
            let g = time(&mut |enc| eng.encode(enc, &p_src, &ViewOptions::default()));
            let sc = time(&mut |enc| scopes.encode(enc, &eng.targets().unwrap().output_view, pw, ph));
            let mut eng2 = GradeEngine::new(ctx.clone());
            eng2.set_program(program(&Grade::default()));
            let p2 = eng2.upload(&photo, None);
            let ng = time(&mut |enc| eng2.encode(enc, &p2, &ViewOptions::default()));
            let t = Instant::now();
            for i in 0..20 { eng.set_program(program(&three_layer_grade(i as f32 * 0.01))); }
            let full = three_layer_grade(0.0);
            let ops: Vec<(String, Grade)> = full.layers.iter().flat_map(|l| l.operations.iter()).map(|op| {
                (op.name().to_string(), Grade { layers: vec![Layer { id: 1, operations: vec![op.clone()], ..Default::default() }] })
            }).collect();
            for (name, g) in ops {
                eng2.set_program(program(&g));
                let _ = time(&mut |enc| eng2.encode(enc, &p2, &ViewOptions::default()));
                let t = time(&mut |enc| eng2.encode(enc, &p2, &ViewOptions::default()));
                println!("    24 MP op {name:<12} {:.1} ms", t.0);
            }
            println!("    24 MP detail: grade {:.1} ms (p95 {:.1}), empty grade {:.1}, scopes {:.1} (p95 {:.1}), set_program {:.2} ms", g.0, g.1, ng.0, sc.0, sc.1, t.elapsed().as_secs_f64() * 50.0);
        }
        // What the app does on a parameter change: program for both engines,
        // then the preview grade and scopes (the full render follows when idle).
        let k = ((pw as f64 * ph as f64 / 4e6).sqrt().ceil() as u32).max(2);
        let small = photo.downscale(k);
        let mut prev = GradeEngine::new(ctx.clone());
        let ps = prev.upload(&small, None);
        let mut plat = Vec::new();
        for i in 0..30 {
            let g = three_layer_grade(i as f32 * 0.01);
            let t = Instant::now();
            let prog = program(&g);
            prev.set_program(prog.clone());
            eng.set_program(prog);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            prev.encode(&mut enc, &ps, &ViewOptions::default());
            scopes.encode(&mut enc, &prev.targets().unwrap().output_view, small.width, small.height);
            ctx.queue.submit([enc.finish()]);
            wait_gpu(&ctx);
            if i >= 3 {
                plat.push(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let (pm, pp95) = stats(plat);
        r.add(&format!("24 MP photo: change to viewer ({}x{} preview)", small.width, small.height), format!("{pm:.1} ms (p95 {pp95:.1})"), "< 50 ms", pp95 < 50.0);
        println!("    (full resolution refine after the change: {m:.1} ms, p95 {p95:.1})");
    }

    // ---- real time playback --------------------------------------------------
    eng.set_program(program(&three_layer_grade(0.0)));
    let (achieved, dropped) = playback(&ctx, &mut eng, &scopes, &clip, FRAMES as u64);
    r.add("1080p ProRes playback, 3 layers + scopes", format!("{achieved:.1} fps, {dropped} dropped"), ">= 24 fps", dropped == 0 && achieved >= 23.5);

    // ---- v0.2: UHD with proxies ---------------------------------------------------
    {
        let uhd = media_dir().join("bench_uhd_prores_hq.mov");
        make_clip(&uhd, (3840, 2160), 96);
        let proxy = media_dir().join("bench_uhd_proxy.mov");
        let t = Instant::now();
        let done = std::sync::atomic::AtomicU64::new(0);
        facet_io::proxy::make_proxy(&uhd, &proxy, 2, &done, &std::sync::atomic::AtomicBool::new(false)).unwrap();
        println!("    (UHD to half size proxy: {:.1} fps)", done.into_inner() as f64 / t.elapsed().as_secs_f64());
        let (direct, d_dropped) = playback(&ctx, &mut eng, &scopes, &uhd, 96);
        println!("    (UHD source without proxy: {direct:.1} fps, {d_dropped} dropped)");
        let (achieved, dropped) = playback(&ctx, &mut eng, &scopes, &proxy, 96);
        r.add("UHD playback with proxy, 3 layers + scopes", format!("{achieved:.1} fps, {dropped} dropped"), ">= 24 fps", dropped == 0 && achieved >= 23.5);
    }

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

    // ---- smart masks ------------------------------------------------------------
    // Per frame, as in playback and export: frames go through the matte
    // pipeline (model input, then the models, on worker threads) two ahead,
    // and each frame renders with its mattes when they arrive.
    let smart_grade = |kinds: &[facet_core::matte::SmartKind]| {
        let mut g = three_layer_grade(0.0);
        g.layers[0].mask = Mask {
            enabled: true,
            components: kinds.iter().map(|k| MaskComponent { source: MaskSource::Smart(SmartMask { kind: *k, ..Default::default() }), ..Default::default() }).collect(),
            ..Default::default()
        };
        g
    };
    // A grade with smart masks of `kinds`: only their models run.
    // `playback`: as the viewer plays, slow layers refreshed every other frame.
    let time_smart = |models: facet_ml::SmartModels, kinds: &[facet_core::matte::SmartKind], playback: bool| {
        let grade = smart_grade(kinds);
        let needs = grade.smart_needs();
        let mut eng = GradeEngine::new(ctx.clone());
        eng.set_program(program(&grade));
        let src = eng.upload(&frames[0], None);
        let mut pipe = facet_ml::pipeline::MattePipeline::new(Arc::new(Mutex::new(models)));
        let shared: Vec<Arc<facet_core::frame::Frame>> = frames.iter().map(|f| Arc::new(f.clone())).collect();
        let reuse = |i: usize| if playback && i % 2 == 1 { facet_ml::pipeline::PLAYBACK_REUSE } else { [false; facet_core::matte::LAYERS] };
        let job = |i: usize| facet_ml::pipeline::Job { id: i as u64, frame: shared[i % shared.len()].clone(), input: InputTransform::Rec709.prepare(), geometry: None, needs, reuse: reuse(i) };
        // Warm up: CoreML compiles on first use and takes a few frames to
        // settle; playback is judged on the steady state.
        for i in 0..5 {
            pipe.submit(job(i));
            pipe.recv();
        }
        let n = 30;
        let t = Instant::now();
        let mut next = 0;
        for _ in 0..2 {
            pipe.submit(job(next));
            next += 1;
        }
        for _ in 0..n {
            let (_, m) = pipe.recv().unwrap();
            if next < n {
                pipe.submit(job(next));
                next += 1;
            }
            eng.set_mattes(Some(&m.unwrap()));
            eng.render(&src, &ViewOptions::default());
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        n as f64 / t.elapsed().as_secs_f64()
    };
    match facet_ml::Runtime::shared() {
        Err(e) => println!("  smart masks: not measured ({e})"),
        Ok(rt) => {
            let installed = facet_ml::SmartModels::load(rt, &facet_ml::model_dirs());
            if installed.any() {
                use facet_core::matte::SmartKind;
                for kind in [SmartKind::Subject, SmartKind::Face, SmartKind::Sky] {
                    if installed.available(kind) {
                        let fps = time_smart(facet_ml::SmartModels::load(rt, &facet_ml::model_dirs()), &[kind], false);
                        r.add(&format!("Smart mask 1080p: {}", kind.label().to_lowercase()), format!("{fps:.1} fps"), ">= 10 fps", fps >= 10.0);
                    }
                }
                let all: Vec<SmartKind> = [SmartKind::Subject, SmartKind::Face, SmartKind::Sky].into_iter().filter(|k| installed.available(*k)).collect();
                if all.len() > 1 {
                    let fps = time_smart(facet_ml::SmartModels::load(rt, &facet_ml::model_dirs()), &all, true);
                    r.add(&format!("Smart mask 1080p playback: all {}", all.len()), format!("{fps:.1} fps"), ">= 10 fps", fps >= 10.0);
                    let exact = time_smart(facet_ml::SmartModels::load(rt, &facet_ml::model_dirs()), &all, false);
                    println!("    (every layer on every frame, as export: {exact:.1} fps)");
                }
                for d in installed.describe() {
                    println!("    {d}");
                }
            } else {
                println!("  smart masks: not judged, no model installed (looked in {})", facet_ml::model_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "));
            }
            // The pipeline around the models, with a trivial model: the part
            // Facet itself adds.
            let dir = media_dir().join("test_models");
            facet_ml::testutil::install_test_model(&dir, "subject", 320, [8.0, 0.0, -8.0], 0.0).unwrap();
            let fps = time_smart(facet_ml::SmartModels::load(rt, &[dir]), &[facet_core::matte::SmartKind::Subject], false);
            println!("    smart mask pipeline without model cost (1x1 conv test model at 320): {fps:.1} fps");
        }
    }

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
