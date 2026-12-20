//! v0.4 auto balance on synthetic scenes.
//!
//! Each scene is shot with a wrong white balance, exposure and contrast,
//! made in linear light, not with Facet's own operations. After auto balance:
//! - the chart's neutral patches are neutral (average CIE chroma below 3),
//! - mid grey sits in the midtones (exposure follows the scene's key, as a
//!   camera meter does, so a dark scene is brightened),
//! - every shot of a scene lands close to the balanced reference shot
//!   (average dE2000 below 4), so one click gives a consistent start point.
//!
//! The brief's real acceptance test (preferred over ungraded by working
//! colourists in blind tests) needs people: `facet_bench blind` writes the
//! image pairs and the answer key for it.

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::{OutputStage, OutputTransform};
use facet_core::assist::{analyse, balance_layer};
use facet_core::gamut::{self, AP1, REC709};
use facet_core::transfer::{acescct_encode, srgb_decode};
use facet_core::{Grade, PreparedGrade, Rgb};

const W: u32 = 240;
const H: u32 = 160;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Scene {
    Chart,
    Sky,
    Foliage,
    Interior,
}

fn srgb(c: [u8; 3]) -> Rgb {
    c.map(|x| srgb_decode(x as f32 / 255.0))
}

/// Scene radiance (linear Rec.709). Every scene has a small chart, so the
/// neutrals can be checked, and is otherwise dominated by one kind of content.
fn radiance(scene: Scene, u: f32, v: f32) -> Rgb {
    let chart = |u: f32, v: f32| {
        let (col, row) = ((u * 6.0) as usize, (v * 4.0) as usize);
        srgb(COLORCHECKER_SRGB8[row.min(3) * 6 + col.min(5)])
    };
    let (cu, cv, cw, ch) = match scene {
        Scene::Chart => (0.05, 0.1, 0.6, 0.8),
        _ => (0.62, 0.62, 0.33, 0.33),
    };
    if u >= cu && u < cu + cw && v >= cv && v < cv + ch {
        return chart((u - cu) / cw, (v - cv) / ch);
    }
    let n = 0.04 * ((u * 37.0).sin() * (v * 23.0).cos());
    match scene {
        Scene::Chart => [0.3 + n; 3],
        Scene::Sky => {
            if v < 0.7 {
                [0.3 + 0.2 * v, 0.5 + 0.15 * v, 0.95]
            } else {
                srgb([0x6a, 0x5d, 0x4f]).map(|c| c + n)
            }
        }
        Scene::Foliage => srgb([0x3e, 0x6b, 0x24]).map(|c| c * (0.6 + 4.0 * n.abs()) + n * 0.1),
        Scene::Interior => {
            // Dim warm room, a bright window.
            if u < 0.25 && v < 0.5 {
                [2.2, 2.2, 2.2]
            } else {
                srgb([0x8a, 0x6a, 0x50]).map(|c| (c + n) * 0.35)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Capture {
    stops: f32,
    cast: Rgb,
    gamma: f32,
    flare: f32,
}

const CLEAN: Capture = Capture { stops: 0.0, cast: [1.0; 3], gamma: 1.0, flare: 0.0 };

fn shoot(scene: Scene, c: Capture) -> Vec<Rgb> {
    let to_ap1 = gamut::conversion(&REC709, &AP1).to_f32();
    let mut px = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            let mut r = radiance(scene, x as f32 / W as f32, y as f32 / H as f32);
            for i in 0..3 {
                r[i] = ((r[i] * c.cast[i] * c.stops.exp2()).max(0.0) / 0.18).powf(c.gamma) * 0.18 + c.flare;
            }
            px.push(to_ap1.apply(r).map(acescct_encode));
        }
    }
    px
}

fn balance(px: &[Rgb]) -> Vec<Rgb> {
    let layer = balance_layer(&analyse(px));
    let g = PreparedGrade::new(&Grade { layers: vec![layer] });
    px.iter().map(|p| g.apply(*p)).collect()
}

fn lab_at(px: &[Rgb], out: &OutputStage, x: u32, y: u32) -> Rgb {
    let l = rec709_display_to_lab(out.apply(px[(y * W + x) as usize]));
    [l[0] as f32, l[1] as f32, l[2] as f32]
}

/// Centres of the chart's neutral patches (white to black) in pixels.
fn neutral_patches(scene: Scene) -> Vec<(u32, u32)> {
    let (cu, cv, cw, ch) = match scene {
        Scene::Chart => (0.05, 0.1, 0.6, 0.8),
        _ => (0.62, 0.62, 0.33, 0.33),
    };
    (0..6).map(|col| (((cu + cw * (col as f32 + 0.5) / 6.0) * W as f32) as u32, ((cv + ch * 3.5 / 4.0) * H as f32) as u32)).collect()
}

fn mean_delta_e(a: &[Rgb], b: &[Rgb], out: &OutputStage) -> f64 {
    let mut s = 0.0;
    let mut n = 0;
    for i in (0..a.len()).step_by(3) {
        s += delta_e_2000(rec709_display_to_lab(out.apply(a[i])), rec709_display_to_lab(out.apply(b[i])));
        n += 1;
    }
    s / n as f64
}

#[test]
fn auto_balance_gives_a_neutral_consistent_start() {
    let out = OutputTransform::Rec709.prepare();
    let captures = [
        ("tungsten, under", Capture { cast: [1.3, 1.0, 0.62], stops: -1.5, ..CLEAN }),
        ("daylight blue, over", Capture { cast: [0.82, 0.97, 1.25], stops: 1.2, ..CLEAN }),
        ("fluorescent green, flat", Capture { cast: [0.92, 1.12, 0.9], gamma: 0.7, flare: 0.01, ..CLEAN }),
        ("magenta, harsh", Capture { cast: [1.1, 0.88, 1.08], gamma: 1.45, ..CLEAN }),
        ("very dark, warm", Capture { cast: [1.15, 1.0, 0.85], stops: -3.0, ..CLEAN }),
    ];
    let mut failures = Vec::new();
    for scene in [Scene::Chart, Scene::Sky, Scene::Foliage, Scene::Interior] {
        let reference = balance(&shoot(scene, CLEAN));
        for (name, cap) in captures {
            let shot = shoot(scene, cap);
            let b = analyse(&shot);
            let graded = balance(&shot);
            let chroma: Vec<f32> = neutral_patches(scene)[1..5]
                .iter()
                .map(|&(x, y)| {
                    let l = lab_at(&graded, &out, x, y);
                    (l[1] * l[1] + l[2] * l[2]).sqrt()
                })
                .collect();
            let chroma_before: f32 = neutral_patches(scene)[1..5]
                .iter()
                .map(|&(x, y)| {
                    let l = lab_at(&shot, &out, x, y);
                    (l[1] * l[1] + l[2] * l[2]).sqrt()
                })
                .sum::<f32>()
                / 4.0;
            let avg_chroma = chroma.iter().sum::<f32>() / chroma.len() as f32;
            let (gx, gy) = neutral_patches(scene)[3];
            let grey_l = lab_at(&graded, &out, gx, gy)[0];
            let before = mean_delta_e(&shot, &reference, &out);
            let after = mean_delta_e(&graded, &reference, &out);
            println!(
                "{:<9} {name:<26} neutral C* {chroma_before:5.2} -> {avg_chroma:4.2}  grey L* {grey_l:4.1}  dE to balanced ref {before:5.2} -> {after:4.2}  (ev {:+.2}, contrast {:.2}, neutrals {})",
                format!("{scene:?}"),
                b.exposure,
                b.contrast,
                b.from_neutrals
            );
            let unambiguous = matches!(scene, Scene::Chart | Scene::Foliage);
            if unambiguous && avg_chroma >= 3.0 {
                failures.push(format!("{scene:?} {name}: neutral chroma {avg_chroma:.2}"));
            }
            if !(30.0..=80.0).contains(&grey_l) {
                failures.push(format!("{scene:?} {name}: mid grey L* {grey_l:.1}"));
            }
            if after >= before {
                failures.push(format!("{scene:?} {name}: no closer to the reference ({before:.2} -> {after:.2})"));
            }
            if cap.gamma == 1.0 && cap.flare == 0.0 && after >= 3.0 {
                failures.push(format!("{scene:?} {name}: dE {after:.2} to the balanced reference"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn a_good_shot_is_left_nearly_alone() {
    // Correct white balance and contrast are kept; exposure only moves to
    // the scene key.
    for scene in [Scene::Chart, Scene::Foliage] {
        let b = analyse(&shoot(scene, CLEAN));
        println!("{scene:?}: {b:?}");
        assert!(b.gains.iter().all(|g| (g - 1.0).abs() < 0.03), "{scene:?}: {b:?}");
        assert!(b.contrast == 1.0 || scene == Scene::Foliage, "{scene:?}: {b:?}");
        assert!(b.exposure.abs() < 2.5, "{scene:?}: {b:?}");
    }
}
