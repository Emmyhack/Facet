//! CPU vs GPU parity: every operation must match the CPU reference within
//! 1e-4 per channel. Tests skip (with a message) when no GPU is present.

use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::frame::{Frame, PixelData, SignalDecode, YuvMatrix};
use facet_core::grade::*;
use facet_core::lut::{Lut, LutKind};
use facet_core::transfer::TransferFn;
use facet_gpu::program::FLAG_WORKING_OUTPUT;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use std::sync::{Arc, OnceLock};

const TOL: f32 = 1e-4;

fn ctx() -> Option<Arc<GpuContext>> {
    static CTX: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();
    CTX.get_or_init(|| match GpuContext::headless() {
        Ok(c) => {
            eprintln!("GPU: {}", c.adapter_name);
            Some(c)
        }
        Err(e) => {
            eprintln!("SKIPPING GPU parity tests: {e}");
            None
        }
    })
    .clone()
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
    fn rgb(&mut self, lo: f32, hi: f32) -> [f32; 3] {
        [self.range(lo, hi), self.range(lo, hi), self.range(lo, hi)]
    }
}

/// A float frame of signal values: random pixels plus ramps and exact greys.
fn test_frame(seed: u64) -> Frame {
    let (w, h) = (131u32, 67u32); // not a multiple of the 16x16 workgroup
    let mut r = Rng(seed);
    let mut d = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let px = if y < 4 {
                let v = x as f32 / (w - 1) as f32 * 1.2 - 0.1;
                [v, v, v]
            } else {
                r.rgb(-0.05, 1.1)
            };
            d.extend_from_slice(&[px[0], px[1], px[2], 1.0]);
        }
    }
    Frame::from_rgba_f32(w, h, d)
}

struct Result {
    /// Largest |gpu - cpu| / max(1, |cpu|) over all pixels.
    max_err: f32,
    /// Pixels above TOL whose difference is within the CPU's own sensitivity.
    ill_conditioned: usize,
    pixels: usize,
    /// Largest error not explained by conditioning (must be <= TOL).
    max_unexplained: f32,
    worst: String,
}

/// Run `grade` on GPU and CPU. `working` compares ACEScct after the grade,
/// otherwise the display encoded output.
///
/// Acceptance per channel: |gpu - cpu| <= 1e-4 * max(1, |cpu|), or, for
/// ill-conditioned pixels, within twice the spread of the CPU reference itself
/// when its input moves by 4 ULP (2^-21 relative). Ill-conditioned pixels are
/// counted and reported: they are values such as the pure 2.4 power right at
/// black, or bright highlights cancelled by a gamut matrix, where f32 has no
/// more precision to give on any device.
fn run(grade: &Grade, input: InputTransform, output: OutputTransform, frame: &Frame, working: bool) -> Option<Result> {
    run_stage(grade, input.prepare(), output, frame, working)
}

fn run_stage(grade: &Grade, input: facet_colour::InputStage, output: OutputTransform, frame: &Frame, working: bool) -> Option<Result> {
    run_with_mattes(grade, input, output, frame, working, None)
}

fn run_with_mattes(grade: &Grade, input: facet_colour::InputStage, output: OutputTransform, frame: &Frame, working: bool, mattes: Option<&facet_core::matte::Mattes>) -> Option<Result> {
    run_scaled(grade, input, output, frame, working, mattes, 1.0)
}

/// As [`run_with_mattes`], rendered as a proxy at `pixel_scale` of the source size.
fn run_scaled(grade: &Grade, input: facet_colour::InputStage, output: OutputTransform, frame: &Frame, working: bool, mattes: Option<&facet_core::matte::Mattes>, pixel_scale: f32) -> Option<Result> {
    let ctx = ctx()?;
    let mut cpu = Pipeline::with_input(input, grade, output);
    cpu.grade.set_pixel_scale(pixel_scale);
    let mut eng = GradeEngine::new(ctx);
    eng.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    eng.set_mattes(mattes);
    let src = eng.upload(frame, None);
    let flags = if working { FLAG_WORKING_OUTPUT } else { 0 };
    const FRAME_NO: u32 = 17;
    eng.render(&src, &ViewOptions { flags, frame: FRAME_NO, ..Default::default() });
    let gpu = eng.read_output().unwrap();
    let pyramid = cpu.pyramid(frame);
    let eval_at = |s: [f32; 3], x: u32, y: u32| {
        let src = cpu.input.apply(s);
        let env = facet_core::pyramid::PixelEnv { mattes, x, y, width: frame.width, height: frame.height, frame: FRAME_NO, src, pyramid: pyramid.as_ref() };
        let cct = cpu.grade.apply_env(src, &env);
        if working {
            cct
        } else {
            cpu.output.apply(cct)
        }
    };
    let mut res = Result { max_err: 0.0, ill_conditioned: 0, pixels: 0, max_unexplained: 0.0, worst: String::new() };
    for y in 0..frame.height {
        for x in 0..frame.width {
            let s = frame.signal_at(x, y);
            let eval = |s: [f32; 3]| eval_at(s, x, y);
            let want = eval(s);
            let i = ((y * frame.width + x) * 4) as usize;
            let mut sens: Option<[f32; 3]> = None;
            let mut pixel_ill = false;
            for c in 0..3 {
                let got = gpu[i + c];
                let scale = want[c].abs().max(1.0);
                let err = (got - want[c]).abs() / scale;
                let err = if err.is_nan() { f32::INFINITY } else { err };
                res.max_err = res.max_err.max(err);
                if err <= TOL {
                    continue;
                }
                let sv = *sens.get_or_insert_with(|| {
                    let mut spread = [0.0f32; 3];
                    let eps = 1.0 / (1u32 << 21) as f32;
                    for k in 0..4 {
                        for sign in [-1.0f32, 1.0] {
                            let mut p = s;
                            for (j, v) in p.iter_mut().enumerate() {
                                if k == 3 || j == k {
                                    *v += sign * eps * v.abs().max(1e-3);
                                }
                            }
                            let o = eval(p);
                            for j in 0..3 {
                                spread[j] = spread[j].max((o[j] - want[j]).abs());
                            }
                        }
                    }
                    spread
                });
                let unexplained = ((got - want[c]).abs() - 2.0 * sv[c]).max(0.0) / scale;
                if unexplained <= TOL {
                    pixel_ill = true;
                }
                if unexplained > res.max_unexplained {
                    res.max_unexplained = unexplained;
                    res.worst = format!("px ({x},{y}) signal {s:?} ch {c}: cpu {} gpu {got} (sensitivity {})", want[c], sv[c]);
                }
            }
            res.pixels += 1;
            res.ill_conditioned += pixel_ill as usize;
        }
    }
    Some(res)
}

fn assert_parity(name: &str, r: Option<Result>) {
    if let Some(r) = r {
        println!("{name:<34} max error {:.2e}  within 1e-4: {:>6.2}%  ill-conditioned: {}", r.max_err, 100.0 * (r.pixels - r.ill_conditioned) as f64 / r.pixels as f64, r.ill_conditioned);
        assert!(r.max_unexplained <= TOL, "{name}: error {} not explained by conditioning at {}", r.max_unexplained, r.worst);
        // Ill-conditioned pixels must stay rare: a real shader bug shows up everywhere.
        assert!(r.ill_conditioned * 200 < r.pixels, "{name}: {} of {} pixels ill-conditioned", r.ill_conditioned, r.pixels);
    }
}

fn single(op: Operation) -> Grade {
    Grade { layers: vec![Layer { operations: vec![op], ..Default::default() }] }
}

fn wheel(r: &mut Rng, amp: f32) -> Wheel {
    Wheel { rgb: r.rgb(-amp, amp), master: r.range(-amp, amp) }
}

fn random_primaries(r: &mut Rng) -> Primaries {
    Primaries {
        exposure: r.range(-1.5, 1.5),
        temperature: r.range(3000.0, 10000.0),
        tint: r.range(-40.0, 40.0),
        offset: wheel(r, 0.05),
        lift: wheel(r, 0.08),
        gamma: wheel(r, 0.25),
        gain: wheel(r, 0.25),
        contrast: r.range(0.7, 1.4),
        pivot: r.range(0.35, 0.5),
        saturation: r.range(0.0, 2.0),
    }
}

fn random_points(r: &mut Rng, n: usize, ylo: f32, yhi: f32) -> Points {
    (0..n).map(|i| [(i as f32 + r.range(0.1, 0.9)) / n as f32, r.range(ylo, yhi)]).collect()
}

#[test]
fn input_transforms() {
    let frame = test_frame(1);
    for it in InputTransform::ALL {
        assert_parity(&format!("input {:?}", it), run(&Grade::default(), it, OutputTransform::Rec709, &frame, true));
    }
}

#[test]
fn icc_table_input() {
    // A sampled ICC style input: per channel curves of different shapes
    // (sRGB, gamma 1.8, gamma 2.2) and a ProPhoto like D50 matrix.
    use facet_core::transfer::{srgb_decode, SampledCurves};
    let curves = SampledCurves::from_fn(1024, |c, x| match c {
        0 => srgb_decode(x),
        1 => x.max(0.0).powf(1.8),
        _ => x.max(0.0).powf(2.2),
    });
    let icc = facet_colour::IccInput {
        description: "test".into(),
        curves: std::sync::Arc::new(curves),
        to_xyz_d50: facet_core::math::Mat3([[0.7977, 0.1352, 0.0313], [0.2880, 0.7119, 0.0001], [0.0, 0.0, 0.8249]]),
    };
    for seed in [3, 4] {
        assert_parity("icc table input", run_stage(&Grade::default(), icc.prepare(), OutputTransform::Srgb, &test_frame(seed), true));
    }
}

#[test]
fn output_transforms() {
    let frame = test_frame(2);
    for ot in OutputTransform::ALL {
        for it in [InputTransform::Rec709, InputTransform::SLog3SGamut3Cine, InputTransform::LogC4Awg4] {
            assert_parity(&format!("output {:?} from {:?}", ot, it), run(&Grade::default(), it, ot, &frame, false));
        }
    }
}

/// The HDR outputs clip at their peak, and the viewer shows an sRGB preview
/// of them (in the half float display texture).
#[test]
fn hdr_peak_and_preview() {
    let Some(ctx) = ctx() else { return };
    // Bright LogC4 input: highlights far above 1000 nits.
    let frame = test_frame(9);
    for ot in [OutputTransform::Rec2020Pq, OutputTransform::Rec2020Hlg, OutputTransform::Rec709] {
        let cpu = Pipeline::new(InputTransform::LogC4Awg4, &Grade::default(), ot);
        let mut eng = GradeEngine::new(ctx.clone());
        eng.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
        let src = eng.upload(&frame, None);
        eng.render(&src, &ViewOptions::default());
        let out = eng.read_output().unwrap();
        let disp = eng.read_display().unwrap();
        let (mut worst, mut worst_own, mut peak) = (0.0f32, 0.0f32, f32::MIN);
        for y in 0..frame.height {
            for x in 0..frame.width {
                let i = ((y * frame.width + x) * 4) as usize;
                let want_out = cpu.process(frame.signal_at(x, y));
                let want = cpu.output.preview(want_out);
                let from_gpu = cpu.output.preview([out[i], out[i + 1], out[i + 2]]);
                for c in 0..3 {
                    worst_own = worst_own.max((disp[i + c] - from_gpu[c].clamp(0.0, 1.0)).abs());
                    peak = peak.max(out[i + c]);
                    worst = worst.max((disp[i + c] - want[c].clamp(0.0, 1.0)).abs());
                }
            }
        }
        println!("{ot:?}: brightest output {peak}, preview worst {worst:.2e}, from the GPU output {worst_own:.2e}");
        // The preview function itself matches to half float precision. Against
        // the CPU end to end, the output's 1e-4 parity is amplified by the
        // steep PQ decode and the sRGB toe: viewer only, never output pixels.
        assert!(worst_own < 1e-3, "{ot:?} preview function {worst_own}");
        assert!(worst < 5e-3, "{ot:?} preview {worst}");
        if ot.is_hdr() {
            // Clipped at the mastering peak: PQ 1000 nits is 0.7518; HLG tops out at 1.0.
            let limit = if ot == OutputTransform::Rec2020Pq { 0.7519 } else { 1.0 + 1e-4 };
            assert!(peak <= limit, "{ot:?} peak {peak}");
            assert!(peak > limit - 0.01, "{ot:?} highlights should reach the peak, got {peak}");
        }
    }
}

#[test]
fn primaries() {
    let frame = test_frame(3);
    let mut r = Rng(0xabcdef);
    for i in 0..8 {
        let g = single(Operation::Primaries(random_primaries(&mut r)));
        assert_parity(&format!("primaries #{i}"), run(&g, InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, true));
    }
}

#[test]
fn curves() {
    let frame = test_frame(4);
    let mut r = Rng(42);
    for i in 0..6 {
        let n = 2 + i * 2;
        let c = Curves { master: random_points(&mut r, n, 0.0, 1.0), red: random_points(&mut r, n, 0.0, 1.0), green: random_points(&mut r, 3, 0.0, 1.0), blue: identity_points() };
        assert_parity(&format!("curves #{i} ({n} points)"), run(&single(Operation::Curves(c)), InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
    }
}

#[test]
fn hue_curves() {
    let frame = test_frame(5);
    let mut r = Rng(7);
    for i in 0..6 {
        let h = HueCurves {
            hue_vs_hue: random_points(&mut r, 1 + i, -0.15, 0.15),
            hue_vs_sat: random_points(&mut r, 2 + i, -0.8, 0.8),
            luma_vs_sat: if i % 2 == 0 { random_points(&mut r, 3, -0.5, 0.5) } else { vec![] },
            sat_vs_sat: if i % 3 == 0 { random_points(&mut r, 4, -0.5, 0.5) } else { vec![] },
        };
        assert_parity(&format!("hue curves #{i}"), run(&single(Operation::HueCurves(h)), InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
    }
}

/// A smooth random LUT, shaped like real creative LUTs (bounded slope).
/// Fully random lattice values would have slopes of ~500 and turn any 1e-7
/// rounding difference into a large error, which says nothing about parity.
fn random_lut(r: &mut Rng, kind: LutKind, size: u32) -> Lut {
    let freq: Vec<[f32; 3]> = (0..3).map(|_| r.rgb(-3.0, 3.0)).collect();
    let phase = r.rgb(0.0, 6.0);
    let f = |c: [f32; 3]| -> [f32; 3] {
        let mut o = [0.0; 3];
        for k in 0..3 {
            let a = freq[k][0] * c[0] + freq[k][1] * c[1] + freq[k][2] * c[2] + phase[k];
            o[k] = 0.15 * a.sin() + 0.85 * c[k] + 0.05;
        }
        o
    };
    let mut lut = Lut::bake_3d(if kind == LutKind::ThreeD { size } else { 2 }, "", f);
    if kind == LutKind::OneD {
        let s = (size - 1) as f32;
        lut.data = (0..size).flat_map(|i| f([i as f32 / s; 3])).collect();
        lut.kind = LutKind::OneD;
        lut.size = size;
    }
    lut.domain_min = [-0.05, 0.0, 0.0];
    lut.domain_max = [1.0, 1.1, 1.0];
    lut
}

#[test]
fn luts() {
    let frame = test_frame(6);
    let mut r = Rng(99);
    for (kind, size) in [(LutKind::OneD, 1024), (LutKind::ThreeD, 17), (LutKind::ThreeD, 33), (LutKind::ThreeD, 65)] {
        for space in [LutSpace::Working, LutSpace::Rec709] {
            let op = Operation::Lut(LutOp { source: String::new(), space, lut: Arc::new(random_lut(&mut r, kind, size)) });
            assert_parity(&format!("lut {kind:?} {size} {space:?}"), run(&single(op), InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
        }
    }
}

#[test]
fn layer_stack_with_opacity() {
    let frame = test_frame(7);
    let mut r = Rng(1234);
    // Three active layers (the v0.1 playback target) plus one disabled layer.
    let layers = (0..4)
        .map(|i| Layer {
            id: i,
            opacity: r.range(0.2, 1.0),
            enabled: i != 2,
            operations: vec![Operation::Primaries(random_primaries(&mut r)), Operation::Curves(Curves { master: random_points(&mut r, 4, 0.0, 1.0), ..Default::default() })],
            ..Default::default()
        })
        .collect();
    let g = Grade { layers };
    assert_parity("3+1 layers, working", run(&g, InputTransform::LogC3Awg3, OutputTransform::Rec709, &frame, true));
    assert_parity("3+1 layers, display", run(&g, InputTransform::LogC3Awg3, OutputTransform::Rec709, &frame, false));
}

/// Every blend mode, with opacity and a mask (so the layer end parameters
/// are read at the right offsets), stacked over a normal layer.
#[test]
fn blend_modes() {
    let frame = test_frame(19);
    let mut r = Rng(4321);
    for mode in BlendMode::ALL {
        let mask = Mask { components: vec![window(Shape::Circle { center: [0.5, 0.5], size: [0.35, 0.3], rotation: 10.0 }, 0.05, 0.1, Combine::Add, false)], ..Default::default() };
        let layers = vec![
            Layer { id: 1, operations: vec![Operation::Primaries(random_primaries(&mut r))], ..Default::default() },
            Layer { id: 2, blend: mode, opacity: 0.8, mask, operations: vec![Operation::Primaries(random_primaries(&mut r))], ..Default::default() },
        ];
        let g = Grade { layers };
        assert_parity(&format!("blend {}", mode.label()), run(&g, InputTransform::LogC3Awg3, OutputTransform::Rec709, &frame, true));
    }
}

/// 10 bit YUV code values decode identically (including super whites).
#[test]
fn yuv_decode() {
    let (w, h) = (64u32, 32u32);
    let mut r = Rng(5);
    let mut d = Vec::new();
    for _ in 0..w * h {
        d.extend_from_slice(&[(r.range(4.0, 1019.0)) as u16, r.range(64.0, 960.0) as u16, r.range(64.0, 960.0) as u16, 1023]);
    }
    let frame = Frame { width: w, height: h, data: PixelData::U16(d), decode: SignalDecode::yuv(10, YuvMatrix::Bt709, true) };
    assert_parity("yuv 10 bit legal", run(&Grade::default(), InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, true));
}

#[test]
fn display_texture_wipe_and_before() {
    let Some(ctx) = ctx() else { return };
    let frame = test_frame(8);
    let g = single(Operation::Primaries(Primaries { exposure: 1.0, ..Default::default() }));
    let cpu = Pipeline::new(InputTransform::Rec709, &g, OutputTransform::Rec709);
    let mut eng = GradeEngine::new(ctx.clone());
    eng.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    let src = eng.upload(&frame, None);
    eng.render(&src, &ViewOptions { wipe_x: Some(50), ..Default::default() });
    let t = eng.targets().unwrap();
    let bytes = facet_gpu::context::read_texture(&ctx, &t.display, 8).unwrap();
    let halves: Vec<u16> = bytemuck::pod_collect_to_vec(&bytes);
    let at = |x: u32, y: u32, c: usize| f16_to_f32(halves[((y * frame.width + x) * 4) as usize + c]);
    for (x, graded) in [(10u32, false), (49, false), (50, true), (120, true)] {
        let s = frame.signal_at(x, 10);
        let want = if graded { cpu.process(s) } else { cpu.process_ungraded(s) };
        for c in 0..3 {
            assert!((at(x, 10, c) - want[c].clamp(0.0, 1.0)).abs() < 2e-3, "x {x} c {c}");
        }
    }
    let _ = TransferFn::Linear;
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn window(shape: Shape, fi: f32, fo: f32, combine: Combine, invert: bool) -> MaskComponent {
    MaskComponent { enabled: true, combine, invert, source: MaskSource::Window(Window { shape, feather_inside: fi, feather_outside: fo }) }
}

/// Power windows of every shape, feathers inside and out, every combine
/// mode and inversion, plus qualifiers keyed on the layer input.
#[test]
fn masks() {
    let frame = test_frame(11);
    let mut r = Rng(77);
    let shapes = [
        Shape::Circle { center: [0.4, 0.55], size: [0.3, 0.15], rotation: 30.0 },
        Shape::Linear { center: [0.6, 0.4], size: [0.25, 0.2], rotation: -15.0, roundness: 0.4 },
        Shape::Polygon { points: vec![[0.1, 0.1], [0.8, 0.2], [0.6, 0.9], [0.3, 0.6], [0.15, 0.8]] },
        Shape::Gradient { center: [0.5, 0.5], rotation: 135.0 },
    ];
    for (i, shape) in shapes.iter().enumerate() {
        let mask = Mask { components: vec![window(shape.clone(), 0.05, 0.1, Combine::Add, false)], ..Default::default() };
        let g = Grade { layers: vec![Layer { mask, operations: vec![Operation::Primaries(random_primaries(&mut r))], ..Default::default() }] };
        assert_parity(&format!("window {i}"), run(&g, InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
    }
    // Combination: circle, minus a rectangle, intersected with an inverted gradient, all inverted.
    let mask = Mask {
        invert: true,
        components: vec![
            window(shapes[0].clone(), 0.0, 0.2, Combine::Add, false),
            window(shapes[1].clone(), 0.1, 0.0, Combine::Subtract, false),
            window(shapes[3].clone(), 0.05, 0.05, Combine::Intersect, true),
        ],
        ..Default::default()
    };
    let q = Qualifier {
        hue_center: 0.1,
        hue_width: 0.15,
        hue_softness: 0.1,
        sat_low: 0.02,
        sat_high: 0.6,
        sat_softness: 0.05,
        luma_low: 0.2,
        luma_high: 0.8,
        luma_softness: 0.1,
        clean_black: 0.05,
        clean_white: 0.1,
        ..Default::default()
    };
    let qual = Mask { components: vec![MaskComponent { source: MaskSource::Qualifier(q), ..Default::default() }], ..Default::default() };
    let layers = vec![
        Layer { id: 1, mask, operations: vec![Operation::Primaries(random_primaries(&mut r))], ..Default::default() },
        Layer { id: 2, opacity: 0.8, mask: qual, operations: vec![Operation::Primaries(random_primaries(&mut r))], ..Default::default() },
    ];
    let g = Grade { layers };
    assert_parity("combined windows + qualifier, working", run(&g, InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, true));
    assert_parity("combined windows + qualifier, display", run(&g, InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, false));
}

/// The matte view shows the selected layer's mask in grey.
#[test]
fn matte_view() {
    let Some(ctx) = ctx() else { return };
    let frame = test_frame(3);
    let q = Qualifier { hue_center: 0.3, hue_width: 0.2, hue_softness: 0.1, luma_enabled: false, ..Default::default() };
    let layers = vec![
        Layer { id: 1, operations: vec![Operation::Primaries(Primaries { exposure: 0.7, ..Default::default() })], ..Default::default() },
        Layer {
            id: 2,
            mask: Mask {
                components: vec![MaskComponent { source: MaskSource::Qualifier(q), ..Default::default() }, window(Shape::default(), 0.0, 0.1, Combine::Intersect, false)],
                ..Default::default()
            },
            ..Default::default()
        },
    ];
    let g = Grade { layers };
    let cpu = Pipeline::new(InputTransform::Rec709, &g, OutputTransform::Rec709);
    let mut eng = GradeEngine::new(ctx.clone());
    eng.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    let src = eng.upload(&frame, None);
    eng.render(&src, &ViewOptions { matte: Some(1), ..Default::default() });
    let t = eng.targets().unwrap();
    let bytes = facet_gpu::context::read_texture(&ctx, &t.display, 8).unwrap();
    let disp: Vec<u16> = bytemuck::pod_collect_to_vec(&bytes);
    let mut worst = 0.0f32;
    for y in 0..frame.height {
        for x in 0..frame.width {
            let src = cpu.input.apply(frame.signal_at(x, y));
            let env = facet_core::pyramid::PixelEnv { mattes: None, x, y, width: frame.width, height: frame.height, frame: 0, src, pyramid: None };
            let want = cpu.grade.matte_env(src, &env, 1);
            let i = ((y * frame.width + x) * 4) as usize;
            worst = worst.max((f16_to_f32(disp[i]) - want).abs());
        }
    }
    // The display texture is half float.
    assert!(worst < 1e-3, "matte differs by {worst}");
}

/// Photo controls, including the spatial ones that read the blur pyramid,
/// and a qualifier with denoise.
#[test]
fn photo_controls_and_pyramid() {
    let frame = test_frame(21);
    let tone = PhotoControls {
        highlights: -0.8,
        shadows: 0.6,
        whites: 0.3,
        blacks: -0.4,
        vibrance: 0.7,
        vignette: -0.6,
        vignette_midpoint: 0.3,
        vignette_feather: 0.6,
        grain: 0.5,
        grain_size: 1.7,
        ..Default::default()
    };
    assert_parity("photo tone/vibrance/vignette/grain", run(&single(Operation::Photo(tone)), InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
    for scale in [0.5, 0.25] {
        assert_parity(&format!("photo grain on a {scale} proxy"), run_scaled(&single(Operation::Photo(tone)), InputTransform::Rec709.prepare(), OutputTransform::Rec709, &frame, true, None, scale));
    }
    for (name, c) in [
        ("photo clarity", PhotoControls { clarity: 0.9, ..Default::default() }),
        ("photo texture", PhotoControls { texture: -0.7, ..Default::default() }),
        ("photo dehaze", PhotoControls { dehaze: 0.8, ..Default::default() }),
        ("photo dehaze negative", PhotoControls { dehaze: -0.6, clarity: -0.4, ..Default::default() }),
    ] {
        assert_parity(name, run(&single(Operation::Photo(c)), InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, true));
    }
    let q = Qualifier { hue_center: 0.2, hue_width: 0.15, hue_softness: 0.1, luma_enabled: false, denoise: 6.0, ..Default::default() };
    let g = Grade {
        layers: vec![Layer {
            mask: Mask { components: vec![MaskComponent { source: MaskSource::Qualifier(q), ..Default::default() }], ..Default::default() },
            operations: vec![Operation::Primaries(Primaries { exposure: 1.0, saturation: 1.4, ..Default::default() })],
            ..Default::default()
        }],
    };
    assert_parity("qualifier with denoise", run(&g, InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
}

/// Geometry and lens correction: the resample pass against the CPU reference,
/// then the grade on the resampled image.
#[test]
fn geometry_and_lens() {
    use facet_core::geometry::*;
    use facet_core::transfer::acescct_encode;
    let Some(ctx) = ctx() else { return };
    let mut r = Rng(31);
    // A smooth source: bilinear sampling of noise would make every sub-pixel
    // position difference look like an error.
    let (w, h) = (157u32, 101u32);
    let mut d = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            d.extend_from_slice(&[0.1 + 0.8 * fx, 0.2 + 0.6 * fy, 0.5 + 0.4 * (fx * 6.0).sin() * (fy * 4.0).cos(), 1.0]);
        }
    }
    let smooth = Frame::from_rgba_f32(w, h, d);
    let mut yuv = Vec::new();
    for y in 0..h {
        for x in 0..w {
            yuv.extend_from_slice(&[(100 + (x * 800) / w) as u16, (300 + (y * 400) / h) as u16, 512, 1023]);
        }
    }
    let yuv = Frame { width: w, height: h, data: PixelData::U16(yuv), decode: SignalDecode::yuv(10, YuvMatrix::Bt709, true) };
    let lens_a = LensCorrection {
        distortion: Distortion::Ptlens { a: 0.01, b: -0.03, c: 0.005 },
        tca: Some(Tca { red: [1.0004, 0.0, 0.0], blue: [0.9995, 0.0002, 0.0001] }),
        vignetting: Some([-0.4, 0.1, -0.02]),
        calib_crop: 1.5,
        calib_aspect: 1.5,
        image_crop: 1.5,
        amount: 1.0,
    };
    let lens_b = LensCorrection { distortion: Distortion::Poly5 { k1: -0.04, k2: 0.01 }, calib_crop: 1.0, calib_aspect: 1.5, image_crop: 1.6, amount: 0.7, ..Default::default() };
    let cases: Vec<(&str, Geometry, Option<LensCorrection>, &Frame, InputTransform)> = vec![
        ("crop + straighten", Geometry { crop: [0.1, 0.15, 0.7, 0.6], straighten: 7.5, ..Default::default() }, None, &smooth, InputTransform::Srgb),
        ("turn + flip", Geometry { rotate: 1, flip_h: true, ..Default::default() }, None, &smooth, InputTransform::LinearRec709),
        ("turn 3 + flip v + crop", Geometry { rotate: 3, flip_v: true, crop: [0.2, 0.0, 0.5, 0.9], ..Default::default() }, None, &yuv, InputTransform::SLog3SGamut3Cine),
        ("lens ptlens + tca + vignetting", Geometry::default(), Some(lens_a), &smooth, InputTransform::Srgb),
        ("lens poly5 + straighten", Geometry { straighten: -3.0, ..Default::default() }, Some(lens_b), &yuv, InputTransform::Rec709),
    ];
    for (name, geo, lens, frame, input) in cases {
        let grade = single(Operation::Primaries(random_primaries(&mut r)));
        let cpu = Pipeline::new(input, &grade, OutputTransform::Rec709);
        let mut eng = GradeEngine::new(ctx.clone());
        eng.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
        eng.set_geometry(Some((geo, lens)));
        let src = eng.upload(frame, None);
        eng.render(&src, &ViewOptions { flags: FLAG_WORKING_OUTPUT, ..Default::default() });
        let gpu = eng.read_output().unwrap();
        let map = GeometryMap::new(&geo, lens.as_ref(), frame.width, frame.height);
        assert_eq!(eng.output_size(frame.width, frame.height), (map.out_w, map.out_h));
        let lin = resample(&map, frame.width, frame.height, |x, y| frame.signal_at(x, y), |s| cpu.input.linear(s));
        let mut worst = 0.0f32;
        for y in 0..map.out_h {
            for x in 0..map.out_w {
                let l = lin[(y * map.out_w + x) as usize];
                let cct = [acescct_encode(l[0]), acescct_encode(l[1]), acescct_encode(l[2])];
                let env = facet_core::pyramid::PixelEnv { mattes: None, x, y, width: map.out_w, height: map.out_h, frame: 0, src: cct, pyramid: None };
                let want = cpu.grade.apply_env(cct, &env);
                let i = ((y * map.out_w + x) * 4) as usize;
                for c in 0..3 {
                    worst = worst.max((gpu[i + c] - want[c]).abs() / want[c].abs().max(1.0));
                }
            }
        }
        println!("{name:<34} {}x{} -> {}x{}  max error {worst:.2e}", frame.width, frame.height, map.out_w, map.out_h);
        assert!(worst < 1e-4, "{name}: {worst}");
    }
}

/// A display transform (an OCIO view baked to a LUT) as the grade's last
/// layer becomes the output stage, also for the ungraded side of a wipe.
#[test]
fn display_lut_output_stage() {
    let frame = test_frame(41);
    let mut r = Rng(7);
    let look = Layer { operations: vec![Operation::Primaries(random_primaries(&mut r))], ..Default::default() };
    let mut lut = random_lut(&mut r, LutKind::ThreeD, 33);
    lut.domain_min = [0.0; 3];
    lut.domain_max = [1.0; 3];
    let display = Layer { operations: vec![Operation::Lut(LutOp { source: String::new(), space: LutSpace::Display, lut: Arc::new(lut) })], ..Default::default() };
    let g = Grade { layers: vec![look, display] };
    for out in [OutputTransform::Srgb, OutputTransform::Rec709] {
        assert!(Pipeline::new(InputTransform::Rec709, &g, out).output.lut.is_some());
        assert_parity(&format!("display LUT output {out:?}"), run(&g, InputTransform::Rec709, out, &frame, false));
    }
    let Some(ctx) = ctx() else { return };
    let cpu = Pipeline::new(InputTransform::Rec709, &g, OutputTransform::Srgb);
    let mut eng = GradeEngine::new(ctx.clone());
    eng.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
    let src = eng.upload(&frame, None);
    eng.render(&src, &ViewOptions { wipe_x: Some(50), ..Default::default() });
    let bytes = facet_gpu::context::read_texture(&ctx, &eng.targets().unwrap().display, 8).unwrap();
    let halves: Vec<u16> = bytemuck::pod_collect_to_vec(&bytes);
    for x in [10u32, 30] {
        let want = cpu.process_ungraded(frame.signal_at(x, 10));
        for c in 0..3 {
            let got = f16_to_f32(halves[((10 * frame.width + x) * 4) as usize + c]);
            assert!((got - want[c].clamp(0.0, 1.0)).abs() < 2e-3, "before view x {x} c {c}: {got} vs {}", want[c]);
        }
    }
}

/// Skin Fidelity and Skin Protect (OKLab, skin matte) against the CPU.
#[test]
fn skin_fidelity_and_protect() {
    use facet_core::grade::SkinFidelity;
    let frame = test_frame(31);
    for (name, k) in
        [("skin all controls", SkinFidelity { richness: 0.7, warmth: -0.6, lift: 0.5, anti_ash: 0.8 }), ("skin negative", SkinFidelity { richness: -0.9, warmth: 1.0, lift: -0.7, anti_ash: 0.0 })]
    {
        assert_parity(name, run(&single(Operation::Skin(k)), InputTransform::Rec709, OutputTransform::Rec709, &frame, true));
    }
    let g = Grade {
        layers: vec![
            Layer {
                operations: vec![Operation::Primaries(Primaries {
                    saturation: 1.5,
                    contrast: 1.2,
                    gain: facet_core::grade::Wheel { rgb: [-0.1, 0.05, 0.15], ..Default::default() },
                    ..Default::default()
                })],
                skin_protect: 0.8,
                ..Default::default()
            },
            Layer { operations: vec![Operation::Skin(SkinFidelity { richness: 0.3, ..Default::default() })], opacity: 0.7, ..Default::default() },
        ],
    };
    assert_parity("skin protect + fidelity layers", run(&g, InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, true));
    assert_parity("skin protect display", run(&g, InputTransform::SLog3SGamut3Cine, OutputTransform::Rec709, &frame, false));
}

#[test]
fn smart_masks() {
    use facet_core::grade::SmartMask;
    use facet_core::matte::{Mattes, SmartKind};
    let mut r = Rng(77);
    let frame = test_frame(5);
    // Mattes at a different size from the frame (models run small), with
    // smooth content so bilinear sampling is well conditioned; no sky.
    let (mw, mh) = (37u32, 23u32);
    let mut mattes = Mattes::new(mw, mh);
    let plane = |fx: f32, fy: f32| {
        (0..mw * mh)
            .map(|i| {
                let (x, y) = ((i % mw) as f32 / mw as f32, (i / mw) as f32 / mh as f32);
                (0.5 + 0.5 * ((x * fx).sin() * (y * fy).cos())).clamp(0.0, 1.0)
            })
            .collect::<Vec<f32>>()
    };
    mattes.set(SmartKind::Subject.layer(), &plane(5.0, 3.0));
    mattes.set(SmartKind::Face.layer(), &plane(2.0, 7.0));
    let smart = |kind, low, high| MaskComponent { source: MaskSource::Smart(SmartMask { kind, low, high }), ..Default::default() };
    let masked = |components: Vec<MaskComponent>, r: &mut Rng| Layer {
        operations: vec![Operation::Primaries(random_primaries(r))],
        mask: Mask { enabled: true, components, ..Default::default() },
        ..Default::default()
    };
    let grade = Grade {
        layers: vec![
            masked(vec![smart(SmartKind::Subject, 0.1, 0.9)], &mut r),
            masked(vec![smart(SmartKind::Background, 0.2, 0.6)], &mut r),
            masked(vec![smart(SmartKind::Face, 0.0, 1.0), window(Shape::Circle { center: [0.5, 0.5], size: [0.3, 0.2], rotation: 10.0 }, 0.02, 0.05, Combine::Intersect, false)], &mut r),
            // No sky matte: selects nothing, so this layer must change nothing.
            masked(vec![smart(SmartKind::Sky, 0.1, 0.9)], &mut r),
        ],
    };
    assert_parity("smart masks", run_with_mattes(&grade, InputTransform::Srgb.prepare(), OutputTransform::Rec709, &frame, true, Some(&mattes)));
    // Without mattes every smart mask selects nothing.
    assert_parity("smart masks, no mattes", run_with_mattes(&grade, InputTransform::Srgb.prepare(), OutputTransform::Rec709, &frame, true, None));
}
