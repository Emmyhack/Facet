//! v0.4 scene match across a sequence: nine shots from three locations, in
//! edit order, each with its own exposure, white balance, contrast and
//! framing. Scene detection must find the three scenes; after matching every
//! shot to its scene's hero, each shot must be closer to its hero and the
//! average dE2000 over the matched shots (where the framings overlap) must
//! be below 3, the same bar as v0.3 shot match.
//!
//! Known weak spot: the darkest, most reframed night shot ends near dE 3.7.
//! The grey world it balances on moves with what the framing shows (a neon
//! sign cut in half). The auto balance illuminant estimate was tried there
//! and made the v0.3 pairs worse, so matching keeps the grey world.

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::{OutputStage, OutputTransform};
use facet_core::gamut::{self, AP1, REC709};
use facet_core::matching::{match_layer, stats};
use facet_core::scenes::{detect_scenes, features, hero, SCENE_THRESHOLD};
use facet_core::transfer::{acescct_encode, srgb_decode};
use facet_core::{Grade, PreparedGrade, Rgb};

const W: u32 = 300;
const H: u32 = 200;

fn srgb(c: [u8; 3]) -> Rgb {
    c.map(|x| srgb_decode(x as f32 / 255.0))
}

/// Location radiance (linear Rec.709) at scene coordinates (0..1.3 wide).
fn location(loc: usize, u: f32, v: f32) -> Rgb {
    let n = 0.03 * ((u * 41.0).sin() * (v * 29.0).cos());
    match loc {
        // Studio interview: grey backdrop, two faces, a chart on a stand.
        0 => {
            if (0.15..0.55).contains(&u) && (0.25..0.85).contains(&v) {
                return srgb([0xd7, 0xbd, 0x96]);
            }
            if (0.75..1.1).contains(&u) && (0.3..0.9).contains(&v) {
                return srgb([0x82, 0x5c, 0x43]);
            }
            if (0.58..0.72).contains(&u) && v > 0.6 {
                let (c, r) = (((u - 0.58) / 0.14 * 6.0) as usize, ((v - 0.6) / 0.4 * 4.0) as usize);
                return srgb(COLORCHECKER_SRGB8[r.min(3) * 6 + c.min(5)]);
            }
            [0.22 + n; 3]
        }
        // Park: sky, trees, grass, a path.
        1 => {
            if v < 0.35 {
                [0.3 + 0.2 * v, 0.5 + 0.1 * v, 0.95]
            } else if v < 0.6 {
                srgb([0x2f, 0x55, 0x22]).map(|c| c * (0.7 + 6.0 * n.abs()))
            } else if (0.5..0.8).contains(&u) {
                srgb([0xa8, 0x9a, 0x86]).map(|c| c + n)
            } else {
                srgb([0x5c, 0x8a, 0x2e]).map(|c| c + n * 0.5)
            }
        }
        // Night street: dark, sodium light, a neon sign, a lit window.
        _ => {
            if (0.2..0.45).contains(&u) && (0.15..0.3).contains(&v) {
                [0.9, 0.05, 0.6]
            } else if (0.8..1.0).contains(&u) && (0.2..0.5).contains(&v) {
                [0.7, 0.6, 0.45]
            } else if v > 0.7 {
                [0.05 + n * 0.3, 0.035 + n * 0.3, 0.015]
            } else {
                [0.02 + 0.03 * u, 0.018 + 0.02 * u, 0.025]
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Take {
    loc: usize,
    stops: f32,
    cast: Rgb,
    gamma: f32,
    pan: f32,
}

fn shoot(t: Take) -> Vec<Rgb> {
    let to_ap1 = gamut::conversion(&REC709, &AP1).to_f32();
    let mut px = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            let mut c = location(t.loc, t.pan + x as f32 / W as f32, y as f32 / H as f32);
            for i in 0..3 {
                c[i] = ((c[i] * t.cast[i] * t.stops.exp2()).max(0.0) / 0.18).powf(t.gamma) * 0.18;
            }
            px.push(to_ap1.apply(c).map(acescct_encode));
        }
    }
    px
}

fn delta_e(a: &[Rgb], pan_a: f32, b: &[Rgb], pan_b: f32, out: &OutputStage) -> f64 {
    let shift = ((pan_b - pan_a) * W as f32).round() as i64;
    let (mut s, mut n) = (0.0, 0);
    for y in (0..H as i64).step_by(2) {
        for x in (0..W as i64).step_by(2) {
            // b pixel x shows the same place as a pixel x + shift.
            let xa = x + shift;
            if !(0..W as i64).contains(&xa) {
                continue;
            }
            let pa = out.apply(a[(y * W as i64 + xa) as usize]);
            let pb = out.apply(b[(y * W as i64 + x) as usize]);
            s += delta_e_2000(rec709_display_to_lab(pa), rec709_display_to_lab(pb));
            n += 1;
        }
    }
    s / n as f64
}

#[test]
fn scene_match_a_sequence() {
    let out = OutputTransform::Rec709.prepare();
    let t = |loc, stops, cast, gamma, pan| Take { loc, stops, cast, gamma, pan };
    let edit = [
        t(0, 0.0, [1.0, 1.0, 1.0], 1.0, 0.1),
        t(0, 0.7, [1.2, 1.0, 0.8], 1.0, 0.0),
        t(0, -0.6, [0.9, 1.0, 1.15], 1.15, 0.25),
        t(1, 0.0, [1.0, 1.0, 1.0], 1.0, 0.0),
        t(1, -0.8, [1.1, 1.0, 0.85], 0.9, 0.2),
        t(1, 0.5, [0.92, 1.05, 1.05], 1.0, 0.1),
        t(2, 0.0, [1.0, 1.0, 1.0], 1.0, 0.0),
        t(2, 1.0, [1.1, 1.0, 1.1], 1.1, 0.15),
        t(2, -0.5, [0.95, 1.0, 1.2], 1.0, 0.3),
    ];
    let shots: Vec<Vec<Rgb>> = edit.iter().map(|t| shoot(*t)).collect();
    let feats: Vec<_> = shots.iter().map(|s| features(s)).collect();
    for i in 1..feats.len() {
        println!("distance {}-{}: {:.3}", i - 1, i, facet_core::scenes::distance(&feats[i - 1], &feats[i]));
    }
    let scenes = detect_scenes(&feats, SCENE_THRESHOLD);
    assert_eq!(scenes, vec![0..3, 3..6, 6..9]);
    let mut all = Vec::new();
    for scene in scenes {
        let h = hero(&feats, scene.clone());
        let reference = stats(&shots[h]);
        for i in scene {
            if i == h {
                continue;
            }
            let layer = match_layer(&shots[i], &reference);
            let g = PreparedGrade::new(&Grade { layers: vec![layer] });
            let matched: Vec<Rgb> = shots[i].iter().map(|p| g.apply(*p)).collect();
            let before = delta_e(&shots[h], edit[h].pan, &shots[i], edit[i].pan, &out);
            let after = delta_e(&shots[h], edit[h].pan, &matched, edit[i].pan, &out);
            println!("scene of shot {h}: shot {i} dE2000 {before:.2} -> {after:.2}");
            if std::env::var("MATCH_STAGES").is_ok() {
                let layer = match_layer(&shots[i], &reference);
                for k in 1..=layer.operations.len() {
                    let part = facet_core::Layer { operations: layer.operations[..k].to_vec(), ..Default::default() };
                    let g = PreparedGrade::new(&Grade { layers: vec![part] });
                    let m: Vec<Rgb> = shots[i].iter().map(|p| g.apply(*p)).collect();
                    println!("    after {k} op(s): {:.2}", delta_e(&shots[h], edit[h].pan, &m, edit[i].pan, &out));
                }
                println!("    {:?}", layer.operations);
            }
            assert!(after < before, "shot {i} got further from its hero");
            all.push(after);
        }
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let worst = all.iter().copied().fold(0.0, f64::max);
    println!("average dE2000 over {} matched shots {mean:.2}, worst {worst:.2}", all.len());
    assert!(mean < 3.0, "average dE2000 {mean:.2}");
}
