//! v0.3 skin acceptance on the benchmark set (all 10 Monk tones under
//! daylight, tungsten, LED, mixed and low light):
//! - the automatic matte covers skin and leaves the grey surround alone;
//! - Skin Protect keeps skin hue within 3 degrees while global grades change;
//! - skin never turns grey, green or orange under default settings.

use facet_core::grade::*;
use facet_core::pyramid::{PixelEnv, Pyramid};
use facet_core::skin::{cct_to_lab, denoised, matte, ok_matrices};
use facet_core::skin_bench::{library, Patch};
use facet_core::{Grade, PreparedGrade, Rgb};

// A close-up: the matte's denoise radius scales with the frame height.
const W: u32 = 320;
const H: u32 = 320;

/// Mean OKLab of the diffuse skin pixels: lightness, chroma, hue (degrees).
fn skin_lch(p: &Patch, pixels: &[Rgb]) -> [f32; 3] {
    let (to, _) = ok_matrices();
    let (mut s, mut n) = ([0.0f64; 3], 0usize);
    for (px, skin) in pixels.iter().zip(&p.skin) {
        if *skin {
            let lab = cct_to_lab(*px, &to);
            for c in 0..3 {
                s[c] += lab[c] as f64;
            }
            n += 1;
        }
    }
    let m = s.map(|v| (v / n as f64) as f32);
    let h = m[2].atan2(m[1]).to_degrees();
    [m[0], (m[1] * m[1] + m[2] * m[2]).sqrt(), if h < 0.0 { h + 360.0 } else { h }]
}

fn hue_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    if d > 180.0 {
        360.0 - d
    } else {
        d
    }
}

fn render(p: &Patch, grade: &Grade) -> Vec<Rgb> {
    let g = PreparedGrade::new(grade);
    let pyr = g.needs_pyramid().then(|| Pyramid::build(p.width, p.height, |x, y| p.pixels[(y * p.width + x) as usize]));
    p.pixels
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let env = PixelEnv { mattes: None, x: i as u32 % p.width, y: i as u32 / p.width, width: p.width, height: p.height, frame: 0, src: *x, pyramid: pyr.as_ref() };
            g.apply_env(*x, &env)
        })
        .collect()
}

/// The skin matte the engine uses (denoised), per pixel.
fn mattes(p: &Patch) -> Vec<f32> {
    let (to, _) = ok_matrices();
    let pyr = Pyramid::build(p.width, p.height, |x, y| p.pixels[(y * p.width + x) as usize]);
    p.pixels
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let env = PixelEnv { mattes: None, x: i as u32 % p.width, y: i as u32 / p.width, width: p.width, height: p.height, frame: 0, src: *x, pyramid: Some(&pyr) };
            matte(cct_to_lab(denoised(*x, &env), &to))
        })
        .collect()
}

/// Global looks a colourist might apply over a whole shot.
fn global_grades() -> Vec<(&'static str, Vec<Operation>)> {
    let w = |r: f32, g: f32, b: f32| Wheel { rgb: [r, g, b], master: 0.0 };
    vec![
        ("teal and orange", vec![Operation::Primaries(Primaries { lift: w(0.0, 0.02, 0.04), gain: w(0.12, 0.0, -0.1), saturation: 1.3, ..Default::default() })]),
        ("cool look", vec![Operation::Primaries(Primaries { temperature: 4800.0, tint: 10.0, gain: w(-0.08, 0.0, 0.1), ..Default::default() })]),
        ("punchy", vec![Operation::Primaries(Primaries { saturation: 1.6, contrast: 1.3, exposure: 0.3, ..Default::default() })]),
        ("hue rotation", vec![Operation::HueCurves(HueCurves { hue_vs_hue: vec![[0.0, 0.04], [0.25, 0.04], [0.5, 0.04], [0.75, 0.04]], ..Default::default() })]),
        ("green cast", vec![Operation::Primaries(Primaries { offset: w(-0.02, 0.02, -0.01), ..Default::default() })]),
    ]
}

#[test]
fn matte_covers_skin_and_not_the_surround() {
    let mut worst_skin = (1.0f32, String::new());
    let mut worst_bg = (0.0f32, String::new());
    for p in library(W, H) {
        let (mut ms, mut ns, mut mb, mut nb) = (0.0f32, 0, 0.0f32, 0);
        for (i, m) in mattes(&p).into_iter().enumerate() {
            let (u, v) = (((i as u32 % W) as f32 + 0.5 - W as f32 / 2.0) / (W as f32 * 0.38), ((i as u32 / W) as f32 + 0.5 - H as f32 / 2.0) / (H as f32 * 0.45));
            if p.skin[i] {
                ms += m;
                ns += 1;
            } else if u * u + v * v > 1.2 {
                mb += m;
                nb += 1;
            }
        }
        let (ms, mb) = (ms / ns as f32, mb / nb as f32);
        let name = format!("MST {} {:?}", p.tone + 1, p.light);
        if ms < worst_skin.0 {
            worst_skin = (ms, name.clone());
        }
        if mb > worst_bg.0 {
            worst_bg = (mb, name);
        }
    }
    println!("lowest mean skin matte {:.3} ({}), highest mean surround matte {:.3} ({})", worst_skin.0, worst_skin.1, worst_bg.0, worst_bg.1);
    assert!(worst_skin.0 > 0.9, "skin matte too weak: {worst_skin:?}");
    assert!(worst_bg.0 < 0.1, "grey surround keyed: {worst_bg:?}");
}

#[test]
fn skin_protect_holds_hue_within_3_degrees() {
    let mut worst = (0.0f32, String::new());
    let mut unprotected_max = 0.0f32;
    for p in library(W, H) {
        let before = skin_lch(&p, &p.pixels);
        for (name, ops) in global_grades() {
            let protected = Grade { layers: vec![Layer { operations: ops.clone(), skin_protect: 1.0, ..Default::default() }] };
            let plain = Grade { layers: vec![Layer { operations: ops, ..Default::default() }] };
            let after = skin_lch(&p, &render(&p, &protected));
            let free = skin_lch(&p, &render(&p, &plain));
            let d = hue_diff(before[2], after[2]);
            if d > 2.0 {
                println!("  over 2 degrees: MST {} {:?}, {name}: {d:.2} (chroma {:.4}, lightness {:.3})", p.tone + 1, p.light, before[1], before[0]);
            }
            unprotected_max = unprotected_max.max(hue_diff(before[2], free[2]));
            if d > worst.0 {
                worst = (d, format!("MST {} {:?}, {name}: {:.1} -> {:.1} (unprotected {:.1})", p.tone + 1, p.light, before[2], after[2], free[2]));
            }
        }
    }
    println!("worst protected hue change {:.2} degrees: {}", worst.0, worst.1);
    println!("largest unprotected hue change {unprotected_max:.1} degrees");
    assert!(unprotected_max > 10.0, "the global grades should move skin hue when unprotected");
    assert!(worst.0 < 3.0, "{worst:?}");
}

/// Grey: lost over 40% of its chroma. Green: hue past 100 degrees having
/// moved toward green. Orange: chroma past 0.16, or hue pushed 12 degrees
/// toward orange-yellow with chroma up by half.
fn spoiled(before: [f32; 3], after: [f32; 3]) -> Option<&'static str> {
    if before[1] > 0.02 && after[1] < 0.6 * before[1] {
        return Some("grey");
    }
    if after[2] > 100.0 && after[2] > before[2] + 3.0 {
        return Some("green");
    }
    if after[1] > 0.16 || (after[2] > before[2] + 12.0 && after[1] > 1.5 * before[1]) {
        return Some("orange");
    }
    None
}

#[test]
fn skin_never_turns_grey_green_or_orange_by_default() {
    // Default settings: a Skin fidelity op as added (all zero), Skin Protect
    // as switched on (strength 1) under each global look, and the skin
    // controls at typical settings.
    let mut cases: Vec<(String, Grade)> = vec![("skin op defaults".into(), Grade { layers: vec![Layer { operations: vec![Operation::Skin(SkinFidelity::default())], ..Default::default() }] })];
    for (name, ops) in global_grades() {
        cases.push((format!("{name}, protected"), Grade { layers: vec![Layer { operations: ops, skin_protect: 1.0, ..Default::default() }] }));
    }
    for (name, k) in [
        ("richness +0.5", SkinFidelity { richness: 0.5, ..Default::default() }),
        ("warmth +0.5", SkinFidelity { warmth: 0.5, ..Default::default() }),
        ("warmth -0.5", SkinFidelity { warmth: -0.5, ..Default::default() }),
        ("lift +0.5", SkinFidelity { lift: 0.5, ..Default::default() }),
        ("anti ash 1", SkinFidelity { anti_ash: 1.0, ..Default::default() }),
    ] {
        cases.push((name.into(), Grade { layers: vec![Layer { operations: vec![Operation::Skin(k)], ..Default::default() }] }));
    }
    let mut failures = Vec::new();
    for p in library(W, H) {
        let before = skin_lch(&p, &p.pixels);
        for (name, g) in &cases {
            let after = skin_lch(&p, &render(&p, g));
            if let Some(what) = spoiled(before, after) {
                failures.push(format!("MST {} {:?}, {name}: {what} ({before:?} -> {after:?})", p.tone + 1, p.light));
            }
        }
    }
    for f in &failures {
        println!("{f}");
    }
    assert!(failures.is_empty(), "{} spoiled cases", failures.len());
}
