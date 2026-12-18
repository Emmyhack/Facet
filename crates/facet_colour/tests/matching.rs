//! v0.3 acceptance: shot match brings the average delta E 2000 between
//! matched shots below 3 on test pairs.
//!
//! Each pair is one scene (ColorChecker, skin, sky, foliage, a grey ramp)
//! shot twice: the reference, and a target with a different exposure, white
//! balance, contrast, saturation and framing. The target's differences are
//! made in linear light and display gamma, not with Facet's own operations,
//! so the match has to approximate them. Delta E is measured per pixel on
//! the Rec.709 display output where the two framings overlap.

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::{OutputTransform, OutputStage};
use facet_core::gamut::{self, AP1, REC709};
use facet_core::matching::{match_layer, stats};
use facet_core::transfer::{acescct_encode, srgb_decode};
use facet_core::{Grade, PreparedGrade, Rgb};

const W: u32 = 360;
const H: u32 = 240;

/// Scene radiance (linear Rec.709) at scene coordinates (0..1.2 wide, 0..1 high).
fn scene(u: f32, v: f32) -> Rgb {
    let srgb = |c: [u8; 3]| c.map(|x| srgb_decode(x as f32 / 255.0));
    if v < 0.25 {
        // Sky gradient.
        let t = u / 1.2;
        return [0.25 + 0.1 * t, 0.45 + 0.1 * t, 0.9];
    }
    if v > 0.9 {
        // Grey ramp.
        let g = (u / 1.2).clamp(0.0, 1.0);
        return [g; 3];
    }
    if u < 0.8 {
        // ColorChecker, 6 x 4.
        let (col, row) = ((u / 0.8 * 6.0) as usize, ((v - 0.25) / 0.65 * 4.0) as usize);
        return srgb(COLORCHECKER_SRGB8[row.min(3) * 6 + col.min(5)]);
    }
    if v < 0.55 {
        // Two skin tones (MST 5 and 7).
        return if u < 1.0 { srgb([0xd7, 0xbd, 0x96]) } else { srgb([0x82, 0x5c, 0x43]) };
    }
    // Foliage.
    srgb([0x4a, 0x6b, 0x2a])
}

#[derive(Clone, Copy)]
struct Shot {
    stops: f32,
    cast: Rgb,
    /// Display gamma applied to the normalised image (contrast change).
    gamma: f32,
    /// Black lift in linear light (flare).
    flare: f32,
    /// Linear saturation.
    sat: f32,
    /// Framing: scene u at the left edge.
    pan: f32,
}

const REFERENCE: Shot = Shot { stops: 0.0, cast: [1.0, 1.0, 1.0], gamma: 1.0, flare: 0.0, sat: 1.0, pan: 0.0 };

/// The shot as ACEScct pixels.
fn shoot(s: Shot) -> Vec<Rgb> {
    let to_ap1 = gamut::conversion(&REC709, &AP1).to_f32();
    let mut px = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            let (u, v) = (s.pan + x as f32 / W as f32, y as f32 / H as f32);
            let mut c = scene(u, v);
            let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            for i in 0..3 {
                c[i] = l + (c[i] - l) * s.sat;
                c[i] = (c[i] * s.cast[i] * s.stops.exp2()).max(0.0).powf(s.gamma) + s.flare;
            }
            px.push(to_ap1.apply(c).map(acescct_encode));
        }
    }
    px
}

/// Average and 95th percentile delta E between reference and graded target
/// where the framings overlap.
fn delta_e(reference: &[Rgb], target: &[Rgb], pan: f32, out: &OutputStage) -> (f64, f64) {
    let shift = (pan * W as f32).round() as i64;
    let mut d = Vec::new();
    for y in (0..H as i64).step_by(2) {
        for x in (0..W as i64).step_by(2) {
            // Target pixel x shows scene column x + shift in reference pixels.
            let xr = x + shift;
            if xr < 0 || xr >= W as i64 {
                continue;
            }
            let a = out.apply(reference[(y * W as i64 + xr) as usize]);
            let b = out.apply(target[(y * W as i64 + x) as usize]);
            d.push(delta_e_2000(rec709_display_to_lab(a), rec709_display_to_lab(b)));
        }
    }
    d.sort_by(|a, b| a.total_cmp(b));
    (d.iter().sum::<f64>() / d.len() as f64, d[(d.len() as f64 * 0.95) as usize])
}

#[test]
fn shot_match_below_delta_e_3() {
    let out = OutputTransform::Rec709.prepare();
    let reference = shoot(REFERENCE);
    let ref_stats = stats(&reference);
    let pairs = [
        ("brighter, tungsten", Shot { stops: 1.0, cast: [1.25, 1.0, 0.7], ..REFERENCE }),
        ("darker, cool, flat", Shot { stops: -0.8, cast: [0.85, 1.0, 1.2], gamma: 0.8, flare: 0.01, ..REFERENCE }),
        ("desaturated, green tint, contrasty", Shot { sat: 0.65, cast: [0.95, 1.08, 0.95], gamma: 1.25, ..REFERENCE }),
        ("reframed, warm, punchy", Shot { pan: 0.12, cast: [1.1, 1.0, 0.85], sat: 1.3, stops: 0.4, ..REFERENCE }),
        ("reframed other way, magenta, dark", Shot { pan: -0.1, cast: [1.08, 0.92, 1.05], stops: -0.6, ..REFERENCE }),
    ];
    let mut all = Vec::new();
    for (name, shot) in pairs {
        let target = shoot(shot);
        let before = delta_e(&reference, &target, shot.pan, &out);
        let layer = match_layer(&target, &ref_stats);
        // A normal editable layer: it serialises like any other.
        assert!(serde_json::to_string(&layer).is_ok());
        let g = PreparedGrade::new(&Grade { layers: vec![layer.clone()] });
        let matched: Vec<Rgb> = target.iter().map(|p| g.apply(*p)).collect();
        let after = delta_e(&reference, &matched, shot.pan, &out);
        if std::env::var("MATCH_STAGES").is_ok() {
            for k in 1..=layer.operations.len() {
                let part = facet_core::Layer { operations: layer.operations[..k].to_vec(), ..Default::default() };
                let g = PreparedGrade::new(&Grade { layers: vec![part] });
                let m: Vec<Rgb> = target.iter().map(|p| g.apply(*p)).collect();
                println!("    after {} op(s): {:.2}", k, delta_e(&reference, &m, shot.pan, &out).0);
            }
            println!("    {:?}", layer.operations);
        }
        println!("{name:<36} dE2000 before {:.2} (p95 {:.2}), after {:.2} (p95 {:.2}); {} operations", before.0, before.1, after.0, after.1, layer.operations.len());
        assert!(before.0 > 3.0, "{name}: the pair should start apart");
        all.push((name, after.0));
    }
    for (name, avg) in &all {
        assert!(*avg < 3.0, "{name}: average dE2000 {avg}");
    }
}
