//! GPU scopes match the CPU reference on test patterns: ramps, colour bars,
//! a zone plate and random noise (v0.1 acceptance).

use facet_core::frame::Frame;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use facet_scopes::gpu::GpuScopes;
use facet_scopes::{cpu, ScopeData, ScopeLayout};

fn pattern(name: &str, w: u32, h: u32) -> Vec<f32> {
    let mut d = Vec::with_capacity((w * h * 4) as usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / (w - 1) as f32, y as f32 / (h - 1) as f32);
            let c = match name {
                "ramp" => [fx * 1.2 - 0.1, fx, 1.0 - fx],
                "bars" => {
                    let bars = [[0.75, 0.75, 0.75], [0.75, 0.75, 0.0], [0.0, 0.75, 0.75], [0.0, 0.75, 0.0], [0.75, 0.0, 0.75], [0.75, 0.0, 0.0], [0.0, 0.0, 0.75]];
                    bars[(x * 7 / w) as usize]
                }
                "zoneplate" => {
                    let (dx, dy) = (fx - 0.5, fy - 0.5);
                    let v = 0.5 + 0.5 * (300.0 * (dx * dx + dy * dy)).cos();
                    [v, 0.5 + 0.4 * (40.0 * dx).sin(), v * fy]
                }
                _ => {
                    let mut f = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed >> 40) as f32 / (1u64 << 24) as f32 * 1.3 - 0.15
                    };
                    [f(), f(), f()]
                }
            };
            d.extend_from_slice(&[c[0], c[1], c[2], 1.0]);
        }
    }
    d
}

/// Compare 2D bin grids (`w` columns). Returns the fraction of samples in a
/// different bin, and fails if any sample moved further than one bin: every
/// bin with a surplus must have a neighbouring bin with a matching deficit.
fn moved(name: &str, gpu: &[u32], cpu: &[u32], w: usize) -> f64 {
    let h = gpu.len() / w;
    let total: u64 = cpu.iter().map(|v| *v as u64).sum::<u64>().max(1);
    let mut diff = 0u64;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let d = gpu[i] as i64 - cpu[i] as i64;
            diff += d.unsigned_abs();
            if d > 0 {
                let mut deficit = 0i64;
                for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let j = ny as usize * w + nx as usize;
                        deficit += (cpu[j] as i64 - gpu[j] as i64).max(0);
                    }
                }
                assert!(deficit >= d, "{name}: bin ({x},{y}) has {d} extra samples with no neighbour to come from");
            }
        }
    }
    diff as f64 / 2.0 / total as f64
}

#[test]
fn gpu_scopes_match_cpu_reference() {
    let ctx = match GpuContext::headless() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIPPING GPU scope tests: {e}");
            return;
        }
    };
    let layout = ScopeLayout::default();
    let mut scopes = GpuScopes::new(ctx.clone(), layout);
    // Upload through the grade engine with an empty grade and linear in/out, so
    // the scopes read a real rgba32float output texture.
    let mut eng = GradeEngine::new(ctx.clone());
    let input = facet_colour::InputTransform::AcesCg.prepare();
    let mut output = facet_colour::OutputTransform::Rec709.prepare();
    output.curve = facet_core::transfer::TransferFn::Linear;
    output.from_ap1 = facet_core::M3::IDENTITY;
    eng.set_program(Program::new(&input, &facet_core::PreparedGrade::new(&Default::default()), &output));
    let cases = ["ramp", "bars", "zoneplate", "noise"].into_iter().map(|n| (n, facet_core::frame::YuvMatrix::Bt709));
    // HDR scopes use BT.2020 Y'CbCr.
    let cases = cases.chain([("bars", facet_core::frame::YuvMatrix::Bt2020), ("noise", facet_core::frame::YuvMatrix::Bt2020)]);
    for (name, matrix) in cases {
        scopes.matrix = matrix;
        let (w, h) = (1000u32, 300u32);
        let img = pattern(name, w, h);
        let src = eng.upload(&Frame::from_rgba_f32(w, h, img), None);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        eng.encode(&mut enc, &src, &ViewOptions::default());
        let t = eng.targets().unwrap();
        scopes.encode(&mut enc, &t.output_view, w, h);
        ctx.queue.submit([enc.finish()]);
        let gpu = scopes.read_counts().unwrap();
        // The CPU reference reads the same texture the GPU read.
        let out = eng.read_output().unwrap();
        let cpu: ScopeData = cpu::accumulate_with(layout, w, h, &out, matrix);
        // Raw channel scopes are bit exact. Luma and chroma involve a dot product
        // the GPU compiler may fuse, so a sample on a bin edge may move one bin.
        assert_eq!(gpu.parade, cpu.parade, "{name}: parade");
        assert_eq!(gpu.hist[..3 * layout.hist_n as usize], cpu.hist[..3 * layout.hist_n as usize], "{name}: RGB histogram");
        let n = layout.hist_n as usize;
        let lk = moved(&format!("{name} luma hist"), &gpu.hist[3 * n..], &cpu.hist[3 * n..], n);
        let wk = moved(&format!("{name} waveform"), &gpu.wave, &cpu.wave, layout.wave_w as usize);
        let vk = moved(&format!("{name} vectorscope"), &gpu.vec, &cpu.vec, layout.vec_n as usize);
        println!(
            "{name:<10} {matrix:?} parade + RGB histogram exact; samples moved one bin: luma hist {:.3}%, waveform {:.3}%, vectorscope {:.3}%",
            lk * 100.0,
            wk * 100.0,
            vk * 100.0
        );
        assert!(lk < 5e-3 && wk < 5e-3 && vk < 5e-3, "{name}: too many samples on bin edges");
        assert_eq!(gpu.wave.iter().map(|v| *v as u64).sum::<u64>(), (w * h) as u64);
    }
}
