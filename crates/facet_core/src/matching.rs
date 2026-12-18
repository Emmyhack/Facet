//! Shot matching: perceptual statistics of a frame and a grade layer that
//! moves one shot's statistics onto another's. The result is an ordinary,
//! editable layer (primaries, a master curve and, when both shots show skin,
//! hue curves around the skin tone), never a locked transform.
//!
//! Statistics are measured on ACEScct working values (normally a downscaled
//! frame after its grade): the luminance distribution, the white balance
//! (grey world), the mean OKLab chroma of the midtones, and where the skin
//! tone sits.
// TODO(v0.4): neutral detection instead of grey world for shots whose
// content differs a lot (grey world assumes similar subjects).

use crate::cpu::{hue_of, opponent};
use crate::gamut;
use crate::grade::{Curves, HueCurves, Layer, Operation, Primaries, Wheel};
use crate::math::{dot, Rgb};
use crate::skin::{cct_to_lab, matte, ok_matrices};
use crate::transfer::{acescct_decode, acescct_encode};
use crate::PreparedGrade;

/// Luminance percentiles the curve matches.
pub const PERCENTILES: [f32; 9] = [0.005, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 0.995];
/// ACEScct units per stop (the log segment's slope).
const CCT_PER_STOP: f32 = 1.0 / 17.52;

#[derive(Clone, Debug, PartialEq)]
pub struct SkinStats {
    /// Opponent hue of the mean skin colour (turns), as hue curves see it.
    pub hue: f32,
    /// Opponent magnitude of the mean skin colour.
    pub sat: f32,
    /// Share of pixels that are skin.
    pub share: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShotStats {
    /// ACEScct luma at each of [`PERCENTILES`].
    pub luma: [f32; PERCENTILES.len()],
    /// Mean linear AP1 of the frame (grey world).
    pub grey: Rgb,
    /// Mean OKLab chroma of the midtones.
    pub chroma: f32,
    /// Mean linear AP1 of the least chromatic quarter of the midtones: the
    /// shot's neutrals, which content changes (reframing) disturb far less
    /// than the grey world.
    pub neutral: Rgb,
    pub skin: Option<SkinStats>,
}

fn midtone(l: f32) -> bool {
    (0.1..0.95).contains(&l)
}

/// Statistics of ACEScct pixels.
pub fn stats(px: &[Rgb]) -> ShotStats {
    let w = gamut::ap1_luma();
    let (to, _) = ok_matrices();
    let mut luma: Vec<f32> = px.iter().map(|p| dot(*p, w)).filter(|v| v.is_finite()).collect();
    luma.sort_by(|a, b| a.total_cmp(b));
    let pct = PERCENTILES.map(|q| if luma.is_empty() { 0.0 } else { luma[((luma.len() - 1) as f32 * q).round() as usize] });
    let (mut grey, mut n_mid, mut chroma) = ([0.0f64; 3], 0usize, 0.0f64);
    let (mut skin_ab, mut n_skin) = ([0.0f64; 2], 0usize);
    let mut all = [0.0f64; 3];
    let mut mids: Vec<(f32, Rgb)> = Vec::new();
    for p in px {
        let lab = cct_to_lab(*p, &to);
        let lin = p.map(acescct_decode);
        for c in 0..3 {
            all[c] += lin[c] as f64;
        }
        if midtone(lab[0]) {
            for c in 0..3 {
                grey[c] += lin[c] as f64;
            }
            let c = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
            chroma += c as f64;
            n_mid += 1;
            mids.push((c, lin));
        }
        if matte(lab) > 0.5 {
            let (a, b) = opponent(*p);
            skin_ab[0] += a as f64;
            skin_ab[1] += b as f64;
            n_skin += 1;
        }
    }
    let n = px.len().max(1);
    // Grey world over every pixel: a selection by lightness would change
    // with exposure and bias the balance.
    let _ = grey;
    let (grey, n_grey) = (all, n);
    let share = n_skin as f32 / n as f32;
    let skin = (share > 0.005).then(|| {
        let (a, b) = ((skin_ab[0] / n_skin as f64) as f32, (skin_ab[1] / n_skin as f64) as f32);
        SkinStats { hue: hue_of(a, b), sat: (a * a + b * b).sqrt(), share }
    });
    let grey = grey.map(|v| (v / n_grey.max(1) as f64) as f32);
    mids.sort_by(|a, b| a.0.total_cmp(&b.0));
    let q = &mids[..(mids.len() / 4).max(1).min(mids.len())];
    let neutral = if q.is_empty() {
        grey
    } else {
        let mut m = [0.0f64; 3];
        for (_, l) in q {
            for c in 0..3 {
                m[c] += l[c] as f64;
            }
        }
        m.map(|v| (v / q.len() as f64) as f32)
    };
    ShotStats { luma: pct, grey, chroma: (chroma / n_mid.max(1) as f64) as f32, neutral, skin }
}

fn apply(layer: &Layer, px: &[Rgb]) -> Vec<Rgb> {
    let g = PreparedGrade::new(&crate::Grade { layers: vec![layer.clone()] });
    px.iter().map(|p| g.apply(*p)).collect()
}

fn wrap_turns(d: f32) -> f32 {
    d - d.round()
}

/// A layer that matches `target` pixels (ACEScct, after their grade) to the
/// `reference` statistics.
pub fn match_layer(target: &[Rgb], reference: &ShotStats) -> Layer {
    let w = gamut::ap1_luma();
    let t0 = stats(target);
    // 1. White balance: per channel linear gain (an offset in ACEScct)
    // moving the target's grey world onto the reference's, at equal luma.
    let (yr, yt) = (dot(reference.grey, w).max(1e-6), dot(t0.grey, w).max(1e-6));
    let mut offset = [0.0f32; 3];
    for c in 0..3 {
        let ratio = (reference.grey[c] / yr).max(1e-6) / (t0.grey[c] / yt).max(1e-6);
        offset[c] = (ratio.log2() * CCT_PER_STOP).clamp(-0.2, 0.2);
    }
    // Exposure: line up the medians.
    let master = (reference.luma[4] - t0.luma[4] - dot(offset, w)).clamp(-0.5, 0.5);
    let mut prim = Primaries { offset: Wheel { rgb: offset, master }, ..Default::default() };
    let mut layer = Layer { name: "Shot match".into(), operations: vec![Operation::Primaries(prim.clone())], ..Default::default() };

    // 2. Tone: a straight line in ACEScct (contrast about the median)
    // fitted to the 2nd..98th luminance percentiles. A gamma in linear light
    // is a straight line in log, and a low order fit is not fooled by
    // content that differs between the shots the way a full percentile
    // curve is. It lands as a two point master curve, editable as usual.
    let t1 = stats(&apply(&layer, target));
    let pairs: Vec<(f32, f32)> = t1.luma.iter().zip(reference.luma.iter()).skip(1).take(PERCENTILES.len() - 2).map(|(x, y)| (*x, *y)).collect();
    let n = pairs.len() as f32;
    let (mx, my) = (pairs.iter().map(|p| p.0).sum::<f32>() / n, pairs.iter().map(|p| p.1).sum::<f32>() / n);
    let (sxy, sxx) = pairs.iter().fold((0.0, 0.0), |(a, b), p| (a + (p.0 - mx) * (p.1 - my), b + (p.0 - mx) * (p.0 - mx)));
    let slope = if sxx > 1e-6 { (sxy / sxx).clamp(0.5, 2.0) } else { 1.0 };
    let line = |x: f32| my + (x - mx) * slope;
    layer.operations.push(Operation::Curves(Curves { master: vec![[0.0, line(0.0)], [1.0, line(1.0)]], ..Default::default() }));

    // 3. Chroma: saturation, refined once (curves change chroma a little).
    for _ in 0..2 {
        let t = stats(&apply(&layer, target));
        if t.chroma > 1e-4 && reference.chroma > 1e-4 {
            prim.saturation = (prim.saturation * reference.chroma / t.chroma).clamp(0.3, 2.5);
            layer.operations[0] = Operation::Primaries(prim.clone());
        }
    }

    // 4. Skin: turn the skin hue and scale its saturation where both shots show skin.
    let t3 = stats(&apply(&layer, target));
    if let (Some(r), Some(t)) = (&reference.skin, &t3.skin) {
        let dh = wrap_turns(r.hue - t.hue).clamp(-0.05, 0.05);
        let ds = (r.sat / t.sat.max(1e-6) - 1.0).clamp(-0.5, 0.5);
        if dh.abs() > 0.002 || ds.abs() > 0.02 {
            let h = t.hue;
            let bump = |v: f32| vec![[h, v], [h - 0.1, 0.0], [h + 0.1, 0.0], [h + 0.5, 0.0]];
            layer.operations.push(Operation::HueCurves(HueCurves { hue_vs_hue: bump(dh), hue_vs_sat: bump(ds), ..Default::default() }));
        }
    }
    layer
}

/// Linear AP1 to ACEScct for a whole slice (helper for callers with linear data).
pub fn encode_all(lin: &[Rgb]) -> Vec<Rgb> {
    lin.iter().map(|p| p.map(acescct_encode)).collect()
}
