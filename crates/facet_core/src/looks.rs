//! Look suggestions: from a reference image or a text style label, an
//! editable stack of ordinary, named layers (never a black box).
//!
//! Labels are read against a built-in library of styles and modifiers on
//! the device. TODO: a small on-device text model could map free text to
//! these parameters; the keyword library is the simple option that needs
//! no model and explains itself.

use crate::gamut;
use crate::grade::{Curves, Layer, Operation, Primaries, Wheel};
use crate::matching::{match_layer, stats};
use crate::math::{dot, Rgb};
use crate::skin::{cct_to_lab, ok_matrices};
use crate::PreparedGrade;

/// A style's adjustments, as deltas from neutral (strength scales them).
#[derive(Clone, Copy, Debug, Default)]
struct Params {
    exposure: f32,
    /// Kelvin added to the declared scene white (positive warms).
    warmth: f32,
    contrast: f32,
    saturation: f32,
    /// Shadow (lift) and highlight (gain) colour, ACEScct per channel.
    lift: Rgb,
    gain: Rgb,
    /// Raised blacks and softened whites (0..0.15).
    fade: f32,
}

struct Style {
    name: &'static str,
    phrases: &'static [&'static str],
    params: Params,
}

const P: Params = Params { exposure: 0.0, warmth: 0.0, contrast: 0.0, saturation: 0.0, lift: [0.0; 3], gain: [0.0; 3], fade: 0.0 };

const STYLES: &[Style] = &[
    Style {
        name: "Teal and orange",
        phrases: &["teal and orange", "teal orange", "orange and teal", "blockbuster", "cinematic"],
        params: Params { contrast: 0.1, lift: [-0.03, 0.002, 0.04], gain: [0.045, 0.005, -0.05], ..P },
    },
    Style { name: "Bleach bypass", phrases: &["bleach bypass", "bleach", "silver retention"], params: Params { contrast: 0.3, saturation: -0.45, ..P } },
    Style {
        name: "Black and white",
        phrases: &["black and white", "black white", "b and w", "monochrome", "mono", "greyscale", "grayscale"],
        params: Params { saturation: -1.0, contrast: 0.12, ..P },
    },
    Style { name: "Noir", phrases: &["noir", "film noir"], params: Params { saturation: -1.0, contrast: 0.35, exposure: -0.3, ..P } },
    Style { name: "Golden hour", phrases: &["golden hour", "golden", "sunset", "sunrise"], params: Params { warmth: 1500.0, gain: [0.03, 0.01, -0.035], saturation: 0.1, ..P } },
    Style { name: "Day for night", phrases: &["day for night", "night"], params: Params { exposure: -1.5, warmth: -2300.0, saturation: -0.4, contrast: 0.1, ..P } },
    Style { name: "Vintage", phrases: &["vintage", "retro", "seventies", "70s"], params: Params { warmth: 700.0, saturation: -0.25, fade: 0.08, gain: [0.015, 0.01, -0.03], ..P } },
    Style { name: "Film", phrases: &["film", "filmic", "kodak", "analog", "analogue"], params: Params { warmth: 400.0, saturation: -0.1, fade: 0.05, contrast: 0.05, ..P } },
    Style { name: "Pastel", phrases: &["pastel", "dreamy"], params: Params { saturation: -0.3, contrast: -0.12, fade: 0.07, exposure: 0.2, ..P } },
    Style { name: "Faded", phrases: &["faded", "matte", "washed out"], params: Params { fade: 0.1, contrast: -0.05, ..P } },
    Style { name: "Moody", phrases: &["moody", "dark", "gloomy"], params: Params { exposure: -0.5, contrast: 0.15, saturation: -0.15, lift: [-0.01, 0.0, 0.012], ..P } },
    Style { name: "Bright and airy", phrases: &["bright and airy", "airy", "bright", "light and airy"], params: Params { exposure: 0.5, contrast: -0.1, saturation: -0.05, ..P } },
    Style { name: "Vivid", phrases: &["vivid", "vibrant", "punchy", "saturated", "colourful", "colorful"], params: Params { saturation: 0.3, contrast: 0.12, ..P } },
    Style { name: "Muted", phrases: &["muted", "desaturated", "subdued"], params: Params { saturation: -0.35, ..P } },
    Style { name: "High contrast", phrases: &["high contrast", "contrasty", "hard"], params: Params { contrast: 0.3, ..P } },
    Style { name: "Low contrast", phrases: &["low contrast", "soft", "flat"], params: Params { contrast: -0.2, ..P } },
    Style { name: "Warm", phrases: &["warm", "warmer", "cosy", "cozy"], params: Params { warmth: 900.0, ..P } },
    Style { name: "Cool", phrases: &["cool", "cooler", "cold", "icy", "blue"], params: Params { warmth: -1000.0, ..P } },
];

/// Words that scale every style in the label.
const STRENGTH: &[(&str, f32)] = &[("subtle", 0.5), ("slight", 0.5), ("slightly", 0.5), ("light", 0.6), ("gentle", 0.5), ("strong", 1.5), ("heavy", 1.5), ("very", 1.4), ("extreme", 1.8)];

fn layer_for(style: &Style, k: f32) -> Layer {
    let p = style.params;
    let prim = Primaries {
        exposure: p.exposure * k,
        temperature: 6500.0 + p.warmth * k,
        contrast: (1.0 + p.contrast * k).max(0.3),
        saturation: (1.0 + p.saturation * k).max(0.0),
        lift: Wheel { rgb: p.lift.map(|v| v * k), master: 0.0 },
        gain: Wheel { rgb: p.gain.map(|v| v * k), master: 0.0 },
        ..Default::default()
    };
    let mut ops = vec![Operation::Primaries(prim)];
    if p.fade > 0.0 {
        let f = (p.fade * k).min(0.2);
        ops.push(Operation::Curves(Curves { master: vec![[0.0, f], [0.4, 0.4 + f * 0.3], [1.0, 1.0 - f * 0.4]], ..Default::default() }));
    }
    Layer { name: format!("Look: {}", style.name), operations: ops, ..Default::default() }
}

/// The styles a label asks for, in the order it names them, as layers.
/// None when no style in the library matches.
pub fn from_label(label: &str) -> Option<Vec<Layer>> {
    let text: String = label.to_lowercase().replace('&', " and ").chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    let words: Vec<&str> = text.split_whitespace().collect();
    let padded = format!(" {} ", words.join(" "));
    let k = words.iter().filter_map(|w| STRENGTH.iter().find(|(s, _)| s == w).map(|(_, k)| *k)).fold(1.0f32, |a, b| a * b);
    // Longest phrases first, so "high contrast" is not also read as "contrast"
    // and "bright and airy" not as "bright"; each span of the label is used once.
    let mut found: Vec<(usize, &Style)> = Vec::new();
    let mut used = vec![false; padded.len()];
    let mut phrases: Vec<(&str, &Style)> = STYLES.iter().flat_map(|s| s.phrases.iter().map(move |p| (*p, s))).collect();
    phrases.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
    for (phrase, style) in phrases {
        let needle = format!(" {phrase} ");
        let mut from = 0;
        while let Some(at) = padded[from..].find(&needle).map(|i| i + from) {
            let span = at + 1..at + needle.len() - 1;
            if !used[span.clone()].iter().any(|u| *u) {
                used[span].iter_mut().for_each(|u| *u = true);
                if !found.iter().any(|(_, s)| std::ptr::eq(*s, style)) {
                    found.push((at, style));
                }
            }
            from = at + 1;
        }
    }
    found.sort_by_key(|(at, _)| *at);
    (!found.is_empty()).then(|| found.iter().map(|(_, s)| layer_for(s, k)).collect())
}

/// Every style name, for the UI.
pub fn style_names() -> Vec<&'static str> {
    STYLES.iter().map(|s| s.name).collect()
}

fn apply(layers: &[Layer], px: &[Rgb]) -> Vec<Rgb> {
    let g = PreparedGrade::new(&crate::Grade { layers: layers.to_vec() });
    px.iter().map(|p| g.apply(*p)).collect()
}

/// Mean OKLab (a, b) of the shadows (luma below the 30th percentile) and
/// highlights (above the 70th) of ACEScct pixels.
fn tints(px: &[Rgb]) -> [f32; 4] {
    let (to, _) = ok_matrices();
    let w = gamut::ap1_luma();
    let mut l: Vec<f32> = px.iter().map(|p| dot(*p, w)).collect();
    l.sort_by(|a, b| a.total_cmp(b));
    if l.is_empty() {
        return [0.0; 4];
    }
    let (lo, hi) = (l[(l.len() - 1) * 3 / 10], l[(l.len() - 1) * 7 / 10]);
    let (mut s, mut h, mut ns, mut nh) = ([0.0f64; 2], [0.0f64; 2], 0, 0);
    for p in px {
        let y = dot(*p, w);
        let lab = cct_to_lab(*p, &to);
        if y <= lo {
            s[0] += lab[1] as f64;
            s[1] += lab[2] as f64;
            ns += 1;
        } else if y >= hi {
            h[0] += lab[1] as f64;
            h[1] += lab[2] as f64;
            nh += 1;
        }
    }
    let m = |v: f64, n: usize| (v / n.max(1) as f64) as f32;
    [m(s[0], ns), m(s[1], ns), m(h[0], nh), m(h[1], nh)]
}

/// Luma neutral colour directions (ACEScct) that move OKLab a and b.
fn directions() -> [Rgb; 2] {
    let w = gamut::ap1_luma();
    let neutral = |v: Rgb| {
        let y = dot(v, w);
        v.map(|c| c - y)
    };
    [neutral([1.0, -1.0, 0.0]), neutral([0.5, 0.5, -1.0])]
}

fn split_tone(x: [f32; 4]) -> Layer {
    let [da, db] = directions();
    let wheel = |a: f32, b: f32| Wheel { rgb: [0, 1, 2].map(|c| a * da[c] + b * db[c]), master: 0.0 };
    let prim = Primaries { lift: wheel(x[0], x[1]), gain: wheel(x[2], x[3]), ..Default::default() };
    Layer { name: "Look: split tone".into(), operations: vec![Operation::Primaries(prim)], ..Default::default() }
}

fn solve4(mut a: [[f32; 4]; 4], mut b: [f32; 4]) -> Option<[f32; 4]> {
    for i in 0..4 {
        let p = (i..4).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        a.swap(i, p);
        b.swap(i, p);
        if a[i][i].abs() < 1e-9 {
            return None;
        }
        for r in 0..4 {
            if r != i {
                let f = a[r][i] / a[i][i];
                for c in i..4 {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    Some([0, 1, 2, 3].map(|i| b[i] / a[i][i]))
}

/// A look suggestion from a reference image: the target's pixels (ACEScct,
/// after its grade) and the reference's, both working pixels. Returns, in
/// order: balance and exposure, contrast, colour (saturation, skin), split
/// tone (shadow and highlight tints measured on the reference).
pub fn from_reference(target: &[Rgb], reference: &[Rgb]) -> Vec<Layer> {
    let m = match_layer(target, &stats(reference));
    let named = |name: &str, ops: Vec<Operation>| Layer { name: format!("Look: {name}"), operations: ops, ..Default::default() };
    let mut layers = Vec::new();
    let mut colour = Vec::new();
    for op in m.operations {
        match op {
            Operation::Primaries(p) => {
                layers.push(named("balance", vec![Operation::Primaries(Primaries { saturation: 1.0, ..p })]));
                colour.push(Operation::Primaries(Primaries { saturation: p.saturation, ..Default::default() }));
            }
            Operation::Curves(c) => layers.push(named("contrast", vec![Operation::Curves(c)])),
            other => colour.push(other),
        }
    }
    layers.push(named("colour", colour));

    // Split tone: Gauss-Newton on lift and gain tints so the shadows and
    // highlights carry the reference's tints. Fitted on a subsample.
    let step = (target.len() / 6000).max(1);
    let sample: Vec<Rgb> = target.iter().step_by(step).copied().collect();
    let base = apply(&layers, &sample);
    let want = tints(reference);
    let measure = |x: [f32; 4]| {
        let t = tints(&apply(&[split_tone(x)], &base));
        [0, 1, 2, 3].map(|i| t[i] - want[i])
    };
    let mut x = [0.0f32; 4];
    for _ in 0..4 {
        let r = measure(x);
        if r.iter().all(|v| v.abs() < 1e-3) {
            break;
        }
        let h = 0.01;
        let mut j = [[0.0f32; 4]; 4];
        for c in 0..4 {
            let mut xp = x;
            xp[c] += h;
            let rp = measure(xp);
            for i in 0..4 {
                j[i][c] = (rp[i] - r[i]) / h;
            }
        }
        let Some(dx) = solve4(j, r.map(|v| -v)) else { break };
        for c in 0..4 {
            x[c] = (x[c] + dx[c]).clamp(-0.15, 0.15);
        }
    }
    if x.iter().any(|v| v.abs() > 1e-3) {
        layers.push(split_tone(x));
    }
    layers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::acescct_encode;

    fn ramp() -> Vec<Rgb> {
        (0..200).map(|i| [acescct_encode(0.005 * 1.03f32.powi(i)); 3]).collect()
    }

    fn graded(label: &str) -> Vec<Rgb> {
        apply(&from_label(label).unwrap(), &ramp())
    }

    fn ab(px: &[Rgb]) -> Vec<[f32; 2]> {
        let (to, _) = ok_matrices();
        px.iter()
            .map(|p| {
                let l = cct_to_lab(*p, &to);
                [l[1], l[2]]
            })
            .collect()
    }

    #[test]
    fn labels_pick_styles_in_order() {
        let names = |l: &str| from_label(l).map(|v| v.iter().map(|x| x.name.clone()).collect::<Vec<_>>());
        assert_eq!(names("Teal & Orange"), Some(vec!["Look: Teal and orange".to_string()]));
        assert_eq!(names("warm, faded film"), Some(vec!["Look: Warm".into(), "Look: Faded".into(), "Look: Film".into()]));
        assert_eq!(names("high contrast black and white"), Some(vec!["Look: High contrast".into(), "Look: Black and white".into()]));
        assert_eq!(names("zxqv"), None);
        assert!(style_names().len() >= 15);
    }

    #[test]
    fn teal_and_orange_splits_shadows_and_highlights() {
        let ab = ab(&graded("teal and orange"));
        let (s, h) = (ab[40], ab[185]);
        // Teal: a < 0 (green) and b < 0 (blue); orange: a > 0 and b > 0.
        assert!(s[0] < -0.003 && s[1] < -0.003, "shadows {s:?}");
        assert!(h[0] > 0.003 && h[1] > 0.003, "highlights {h:?}");
    }

    #[test]
    fn styles_do_what_they_say() {
        let mono = ab(&apply(&from_label("black and white").unwrap(), &[[0.5, 0.3, 0.2], [0.2, 0.4, 0.5]]));
        assert!(mono.iter().all(|v| v[0].abs() < 1e-3 && v[1].abs() < 1e-3), "{mono:?}");
        let warm = ab(&graded("warm"))[120];
        let cool = ab(&graded("cool"))[120];
        assert!(warm[1] > 0.005 && cool[1] < -0.005, "warm {warm:?} cool {cool:?}");
        let faded = graded("faded");
        assert!(faded[0][1] > ramp()[0][1] + 0.05, "faded lifts blacks");
        let subtle = graded("subtle warm");
        assert!(ab(&subtle)[120][1] < warm[1] && ab(&subtle)[120][1] > 0.0);
    }
}
