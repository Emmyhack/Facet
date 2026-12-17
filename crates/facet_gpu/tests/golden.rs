//! Golden image tests: fixed inputs rendered through fixed grades and compared
//! with reference EXRs stored in tests/golden. Both the CPU reference and the
//! GPU must reproduce them, so a change to any colour function is caught even
//! when CPU and GPU change together.
//!
//! Regenerate (after an intended change, and review the diff):
//! `FACET_BLESS=1 cargo test --release -p facet_gpu --test golden`

use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::frame::Frame;
use facet_core::grade::*;
use facet_core::lut::Lut;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use std::path::PathBuf;
use std::sync::Arc;

const W: usize = 96;
const H: usize = 64;
/// CPU output is deterministic f32 code; allow for libm differences across
/// platforms (atan2 in hue curves).
const CPU_TOL: f32 = 2e-5;
const GPU_TOL: f32 = 1e-4;

/// Signal values: grey ramp, hue sweep at three saturations, skin tones,
/// shadows and super whites.
fn input() -> Frame {
    let mut d = Vec::with_capacity(W * H * 4);
    for y in 0..H {
        for x in 0..W {
            let t = x as f32 / (W - 1) as f32;
            let px = match y / 8 {
                0 => [t, t, t],
                1..=3 => {
                    let sat = [0.3, 0.6, 0.95][y / 8 - 1];
                    let h = t * 6.0;
                    let f = |n: f32| {
                        let k = (n + h) % 6.0;
                        0.7 * (1.0 - sat * (k.min(4.0 - k).clamp(0.0, 1.0)))
                    };
                    [f(5.0), f(3.0), f(1.0)]
                }
                4 => {
                    // Skin tones from very deep to very light.
                    let l = 0.12 + 0.75 * t;
                    [l, l * 0.78, l * 0.64]
                }
                5 => [t * 0.1, t * 0.08, t * 0.12],
                6 => [1.0 + t * 0.09, 1.0 + t * 0.05, 1.0],
                _ => [(x % 7) as f32 / 6.0, (x % 5) as f32 / 4.0, (x % 3) as f32 / 2.0],
            };
            d.extend_from_slice(&[px[0], px[1], px[2], 1.0]);
        }
    }
    Frame::from_rgba_f32(W as u32, H as u32, d)
}

fn layer(ops: Vec<Operation>, opacity: f32) -> Layer {
    Layer { operations: ops, opacity, ..Default::default() }
}

fn cases() -> Vec<(&'static str, InputTransform, Grade, OutputTransform)> {
    let prim = Primaries {
        exposure: 0.35,
        lift: Wheel { rgb: [0.01, -0.005, 0.02], master: -0.01 },
        gamma: Wheel { rgb: [0.0, 0.03, -0.02], master: 0.05 },
        gain: Wheel { rgb: [0.05, 0.0, -0.04], master: 0.1 },
        contrast: 1.25,
        saturation: 1.15,
        temperature: 5200.0,
        tint: 8.0,
        ..Default::default()
    };
    let curves = Curves { master: vec![[0.0, 0.0], [0.25, 0.2], [0.75, 0.82], [1.0, 1.0]], red: vec![[0.0, 0.02], [0.5, 0.52], [1.0, 0.98]], ..Default::default() };
    let hue = HueCurves {
        hue_vs_hue: vec![[0.05, 0.03], [0.4, -0.02]],
        hue_vs_sat: vec![[0.1, 0.2], [0.6, -0.3]],
        luma_vs_sat: vec![[0.0, -0.4], [0.3, 0.0], [1.0, -0.2]],
        sat_vs_sat: vec![[0.0, 0.0], [0.5, 0.1], [1.0, -0.1]],
    };
    let lut = Lut::bake_3d(17, "golden", |c| [c[0] * 0.9 + c[1] * 0.1, c[1] * 0.95 + 0.03, c[2] * 0.85 + c[0] * 0.1]);
    let lut_op = Operation::Lut(LutOp { source: "golden.cube".into(), space: LutSpace::Rec709, lut: Arc::new(lut) });
    let one = |op: Operation| Grade { layers: vec![layer(vec![op], 1.0)] };
    vec![
        ("neutral_rec709", InputTransform::Rec709, Grade::default(), OutputTransform::Rec709),
        ("neutral_slog3_srgb", InputTransform::SLog3SGamut3Cine, Grade::default(), OutputTransform::Srgb),
        ("primaries", InputTransform::Rec709, one(Operation::Primaries(prim.clone())), OutputTransform::Rec709),
        ("curves", InputTransform::Rec709, one(Operation::Curves(curves.clone())), OutputTransform::Rec709),
        ("hue_curves", InputTransform::Srgb, one(Operation::HueCurves(hue.clone())), OutputTransform::Srgb),
        ("lut_rec709", InputTransform::Rec709, one(lut_op.clone()), OutputTransform::Rec709),
        (
            "layer_stack",
            InputTransform::LogC3Awg3,
            Grade { layers: vec![layer(vec![Operation::Primaries(prim)], 1.0), layer(vec![Operation::Curves(curves), Operation::HueCurves(hue)], 0.6), layer(vec![lut_op], 0.4)] },
            OutputTransform::Rec709,
        ),
    ]
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn write_exr(path: &PathBuf, rgba: &[f32]) {
    exr::prelude::write_rgba_file(path, W, H, |x, y| {
        let i = (y * W + x) * 4;
        (rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])
    })
    .unwrap();
}

fn read_exr(path: &PathBuf) -> Vec<f32> {
    use exr::prelude::*;
    let img = read_first_rgba_layer_from_file(
        path,
        |res, _| vec![0.0f32; res.width() * res.height() * 4],
        |buf, pos, (r, g, b, a): (f32, f32, f32, f32)| {
            let i = (pos.y() * W + pos.x()) * 4;
            buf[i..i + 4].copy_from_slice(&[r, g, b, a]);
        },
    )
    .unwrap_or_else(|e| panic!("{}: {e} (run with FACET_BLESS=1 to create it)", path.display()));
    img.layer_data.channel_data.pixels
}

fn cpu_render(p: &Pipeline, f: &Frame) -> Vec<f32> {
    let mut out = Vec::with_capacity(W * H * 4);
    for y in 0..H as u32 {
        for x in 0..W as u32 {
            out.extend_from_slice(&p.process(f.signal_at(x, y)));
            out.push(1.0);
        }
    }
    out
}

/// Error per value: display referred, or in linear light when smaller. A pure
/// power display curve has infinite slope at black, where a 1e-7 linear
/// difference becomes 3e-3 in display values; linear light judges those.
fn worst(a: &[f32], b: &[f32], out: OutputTransform) -> (f32, usize) {
    let tf = out.curve();
    let mut w = (0.0f32, 0);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let display = (x - y).abs() / y.abs().max(1.0);
        let linear = (tf.decode(*x) - tf.decode(*y)).abs() / tf.decode(*y).abs().max(1.0);
        let e = display.min(linear);
        if e > w.0 || e.is_nan() {
            w = (e, i);
        }
    }
    w
}

#[test]
fn golden_images() {
    let bless = std::env::var_os("FACET_BLESS").is_some();
    let frame = input();
    let gpu = GpuContext::headless().ok();
    if gpu.is_none() {
        eprintln!("no GPU: checking the CPU reference only");
    }
    for (name, input_t, grade, output) in cases() {
        let path = golden_dir().join(format!("{name}.exr"));
        let p = Pipeline::new(input_t, &grade, output);
        let cpu = cpu_render(&p, &frame);
        if bless {
            write_exr(&path, &cpu);
            println!("blessed {}", path.display());
            continue;
        }
        let want = read_exr(&path);
        let (e, i) = worst(&cpu, &want, output);
        assert!(e <= CPU_TOL, "{name}: CPU differs from golden by {e} at pixel {} channel {}", i / 4, i % 4);
        if let Some(ctx) = &gpu {
            let mut eng = GradeEngine::new(ctx.clone());
            eng.set_program(Program::new(&p.input, &p.grade, &p.output));
            let src = eng.upload(&frame, None);
            eng.render(&src, &ViewOptions::default());
            let out = eng.read_output().unwrap();
            // As in the parity tests: a handful of ill conditioned values (exact
            // ties in LUT cells, near black power curves) may differ by up to 1e-3.
            let tf = output.curve();
            let errs: Vec<f32> = out.iter().zip(&want).map(|(x, y)| ((x - y).abs() / y.abs().max(1.0)).min((tf.decode(*x) - tf.decode(*y)).abs() / tf.decode(*y).abs().max(1.0))).collect();
            let over = errs.iter().filter(|e| **e > GPU_TOL).count();
            let (e, i) = worst(&out, &want, output);
            assert!(e <= 1e-3 && over * 1000 <= errs.len(), "{name}: GPU differs from golden by {e} at pixel {} channel {} ({over} values over {GPU_TOL})", i / 4, i % 4);
            println!("{name:<20} CPU ok, GPU max error {e:.2e}, {over} ill conditioned values");
        }
    }
}
