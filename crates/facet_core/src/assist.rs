//! Assisted grading that needs no model: auto balance. The result is always
//! an ordinary layer the user can inspect and change.

use crate::gamut;
use crate::grade::{Layer, Operation, Primaries, Wheel};
use crate::math::{dot, Rgb};
use crate::skin::{cct_to_lab, ok_matrices};
use crate::transfer::{acescct_decode, acescct_encode};

/// ACEScct units per stop in the log segment.
const CCT_PER_STOP: f32 = 1.0 / 17.52;
/// Scene key: the log average luminance lands here (Reinhard's 18%).
const KEY: f32 = 0.18;
/// OKLab chroma (at L 0.6, scaled with lightness) below which a balanced
/// pixel counts as near neutral, per refinement pass.
const NEUTRAL_CHROMA: [f32; 4] = [0.04, 0.025, 0.015, 0.012];
/// Minimum share of usable pixels that must look neutral to trust them.
const NEUTRAL_SHARE: f32 = 0.01;
/// Vote histogram: bins per axis over +-VOTE_RANGE stops of log2 ratio.
const VOTE_BINS: usize = 96;
const VOTE_RANGE: f32 = 2.4;
/// Prior: Gaussian distance (stops) from the Planckian locus, and the locus
/// range in Kelvin.
const LOCUS_SIGMA: f32 = 0.35;
const LOCUS_K: [f64; 2] = [2000.0, 16000.0];
const MAX_WB_STOPS: f32 = 1.5;
const MAX_EV: f32 = 4.0;
/// 2nd..98th percentile spreads in ACEScct in this band (about 4 to 9
/// stops) are left alone: contrast is taste, not a fault.
const SPREAD_BAND: [f32; 2] = [0.23, 0.52];

/// What auto balance found, for display and tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Balance {
    /// Linear gains per channel (AP1) that neutralise the illuminant.
    pub gains: Rgb,
    pub exposure: f32,
    pub contrast: f32,
    /// Whether the white balance came from near neutral pixels (true) or
    /// fell back to the shades of grey estimate.
    pub from_neutrals: bool,
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f32 * q).round() as usize]
}

/// log2(r/g), log2(b/g) in AP1 of a white surface under a Planckian
/// illuminant, relative to D65 (which the working space shows as 1, 1, 1).
fn locus() -> Vec<[f32; 2]> {
    let to_rgb = gamut::rgb_to_xyz(&gamut::AP1).inverse();
    let rgb = |x: f64, y: f64| to_rgb.apply([x / y, 1.0, (1.0 - x - y) / y]);
    let d65 = rgb(0.3127, 0.3290);
    let mut pts = Vec::new();
    let mut t = LOCUS_K[0];
    while t <= LOCUS_K[1] {
        let (x, y) = crate::cpu::planckian_xy(t);
        let c = rgb(x, y);
        let n = [c[0] / d65[0], c[1] / d65[1], c[2] / d65[2]];
        pts.push([(n[0] / n[1]).log2() as f32, (n[2] / n[1]).log2() as f32]);
        t *= 1.03;
    }
    pts
}

/// The illuminant (r, g, b ratios) most pixels agree would make them grey.
fn vote(usable: &[Rgb], w: Rgb) -> Rgb {
    let bin = |v: f32| (((v + VOTE_RANGE) / (2.0 * VOTE_RANGE)) * VOTE_BINS as f32).floor();
    let centre = |i: usize| (i as f32 + 0.5) / VOTE_BINS as f32 * 2.0 * VOTE_RANGE - VOTE_RANGE;
    let mut hist = vec![0.0f32; VOTE_BINS * VOTE_BINS];
    for p in usable {
        let (r, b) = ((p[0] / p[1]).log2(), (p[2] / p[1]).log2());
        let (i, j) = (bin(r), bin(b));
        if (0.0..VOTE_BINS as f32).contains(&i) && (0.0..VOTE_BINS as f32).contains(&j) {
            // Brighter surfaces are likelier to be lit white: weight by sqrt(Y).
            hist[j as usize * VOTE_BINS + i as usize] += dot(*p, w).sqrt();
        }
    }
    // Blur a little (a 5x5 box twice), so near identical chromaticities pool.
    for _ in 0..2 {
        let mut out = vec![0.0f32; hist.len()];
        for j in 0..VOTE_BINS {
            for i in 0..VOTE_BINS {
                let mut s = 0.0;
                for dj in -2i32..=2 {
                    for di in -2i32..=2 {
                        let (x, y) = (i as i32 + di, j as i32 + dj);
                        if x >= 0 && y >= 0 && (x as usize) < VOTE_BINS && (y as usize) < VOTE_BINS {
                            s += hist[y as usize * VOTE_BINS + x as usize];
                        }
                    }
                }
                out[j * VOTE_BINS + i] = s;
            }
        }
        hist = out;
    }
    let locus = locus();
    let (mut best, mut at) = (-1.0f32, [0.0f32; 2]);
    for j in 0..VOTE_BINS {
        for i in 0..VOTE_BINS {
            let (r, b) = (centre(i), centre(j));
            let d2 = locus.iter().map(|q| (q[0] - r).powi(2) + (q[1] - b).powi(2)).fold(f32::INFINITY, f32::min);
            let score = hist[j * VOTE_BINS + i] * (-d2 / (2.0 * LOCUS_SIGMA * LOCUS_SIGMA)).exp();
            if score > best {
                best = score;
                at = [r, b];
            }
        }
    }
    [at[0].exp2(), 1.0, at[1].exp2()]
}

fn gains_of(e: Rgb) -> Rgb {
    let y = dot(e, gamut::ap1_luma()).max(1e-6);
    e.map(|v| (y / v.max(1e-6)).clamp(MAX_WB_STOPS.exp2().recip(), MAX_WB_STOPS.exp2()))
}

/// Linear pixels (all, and those worth measuring: not near black, not clipped).
fn linear_and_usable(px: &[Rgb]) -> (Vec<Rgb>, Vec<Rgb>) {
    let w = gamut::ap1_luma();
    let lin: Vec<Rgb> = px.iter().map(|p| p.map(acescct_decode)).filter(|p| p.iter().all(|v| v.is_finite())).collect();
    let mut luma: Vec<f32> = lin.iter().map(|p| dot(*p, w)).collect();
    luma.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = (percentile(&luma, 0.02).max(1e-4), percentile(&luma, 0.995));
    let usable = lin
        .iter()
        .copied()
        .filter(|p| {
            let y = dot(*p, w);
            y > lo && y < hi && p.iter().all(|v| *v > 0.0)
        })
        .collect();
    (lin, usable)
}

/// The scene illuminant (linear AP1 ratios) and whether neutral surfaces
/// confirmed it. None for too few usable pixels.
pub fn illuminant(px: &[Rgb]) -> Option<(Rgb, bool)> {
    let (_, usable) = linear_and_usable(px);
    (usable.len() >= 16).then(|| estimate(&usable))
}

/// White balance, in two steps.
/// 1. A vote: every usable pixel votes for the illuminant that would make
///    it grey, in a histogram of log2(r/g), log2(b/g). Grey and white
///    surfaces all vote for the same bin, so they form a sharp peak even
///    when they are a few percent of the frame; gradients (sky) and
///    textured colour spread their votes. A prior favours illuminants near
///    the Planckian locus (daylight to tungsten).
/// 2. Refine on the pixels that look neutral once balanced, tightening the
///    neutral threshold each pass.
fn estimate(usable: &[Rgb]) -> (Rgb, bool) {
    let w = gamut::ap1_luma();
    let (to_lms, _) = ok_matrices();
    let mut illum = vote(usable, w);
    let mut from_neutrals = false;
    for limit in NEUTRAL_CHROMA {
        let g = gains_of(illum);
        let (mut sum, mut n) = ([0.0f64; 3], 0usize);
        for p in usable {
            let b = [p[0] * g[0], p[1] * g[1], p[2] * g[2]];
            let lab = cct_to_lab(b.map(acescct_encode), &to_lms);
            if (lab[1] * lab[1] + lab[2] * lab[2]).sqrt() < limit * lab[0].max(0.2) / 0.6 {
                let y = dot(*p, w).max(1e-6);
                for c in 0..3 {
                    sum[c] += (p[c] / y) as f64;
                }
                n += 1;
            }
        }
        if (n as f32) < NEUTRAL_SHARE * usable.len() as f32 {
            break;
        }
        illum = sum.map(|v| (v / n as f64) as f32);
        from_neutrals = true;
    }
    (illum, from_neutrals)
}

/// Estimate a neutral starting point for an image (working ACEScct pixels).
pub fn analyse(px: &[Rgb]) -> Balance {
    let w = gamut::ap1_luma();
    let (lin, usable) = linear_and_usable(px);
    if usable.len() < 16 {
        return Balance { gains: [1.0; 3], exposure: 0.0, contrast: 1.0, from_neutrals: false };
    }
    let (illum, from_neutrals) = estimate(&usable);
    let gains = gains_of(illum);

    // Exposure: the log average of the balanced image onto the key, pulled
    // back (by at most a stop) if that would clip the brightest highlights.
    let balanced: Vec<f32> = usable.iter().map(|p| dot([p[0] * gains[0], p[1] * gains[1], p[2] * gains[2]], w)).collect();
    let log_avg = (balanced.iter().map(|y| (y.max(1e-5) as f64).ln()).sum::<f64>() / balanced.len() as f64).exp() as f32;
    let ev_key = (KEY / log_avg).log2();
    let mut sorted = balanced.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p99 = percentile(&sorted, 0.99);
    let ev_clip = (1.0 / p99.max(1e-6)).log2();
    let exposure = ev_key.min(ev_clip.max(ev_key - 1.0)).clamp(-MAX_EV, MAX_EV);

    // Contrast about the default pivot (18% grey), only for flat or harsh
    // images. Measured on every pixel after exposure, in ACEScct.
    let k = exposure.exp2();
    let mut cct: Vec<f32> = lin.iter().map(|p| acescct_encode(dot([p[0] * gains[0], p[1] * gains[1], p[2] * gains[2]], w) * k)).collect();
    cct.sort_by(|a, b| a.total_cmp(b));
    let spread = percentile(&cct, 0.98) - percentile(&cct, 0.02);
    // Only as far as the edge of the band: the least change that fixes it.
    let contrast = if spread < SPREAD_BAND[0] {
        SPREAD_BAND[0] / spread.max(1e-3)
    } else if spread > SPREAD_BAND[1] {
        SPREAD_BAND[1] / spread
    } else {
        1.0
    }
    .clamp(0.8, 1.35);
    Balance { gains, exposure, contrast, from_neutrals }
}

/// The balance as an editable layer: exposure, white balance as per channel
/// offsets (log gains), contrast about 18% grey.
pub fn balance_layer(b: &Balance) -> Layer {
    let w = gamut::ap1_luma();
    let mut rgb = b.gains.map(|g| g.log2() * CCT_PER_STOP);
    // Keep luminance with the exposure control: remove the mean log gain.
    let mean = dot(rgb, w);
    for v in &mut rgb {
        *v -= mean;
    }
    let prim = Primaries { exposure: b.exposure + mean / CCT_PER_STOP, offset: Wheel { rgb, master: 0.0 }, contrast: b.contrast, ..Default::default() };
    Layer { name: "Auto balance".into(), operations: vec![Operation::Primaries(prim)], ..Default::default() }
}

pub fn auto_balance(px: &[Rgb]) -> Layer {
    balance_layer(&analyse(px))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_grey_card_stays_put() {
        // A mid grey frame with a ramp: already balanced and exposed.
        let px: Vec<Rgb> = (0..400).map(|i| [acescct_encode(0.18 * (0.5 + i as f32 / 400.0)); 3]).collect();
        let b = analyse(&px);
        assert!(b.gains.iter().all(|g| (g - 1.0).abs() < 1e-3), "{b:?}");
        assert!(b.exposure.abs() < 0.2, "{b:?}");
    }

    #[test]
    fn removes_a_cast_and_finds_exposure() {
        let cast = [1.3, 1.0, 0.7];
        let px: Vec<Rgb> = (0..400)
            .map(|i| {
                let g = 0.045 * (0.5 + i as f32 / 400.0);
                [g * cast[0], g * cast[1], g * cast[2]].map(acescct_encode)
            })
            .collect();
        let b = analyse(&px);
        let balanced = [cast[0] * b.gains[0], cast[1] * b.gains[1], cast[2] * b.gains[2]];
        assert!((balanced[0] / balanced[1] - 1.0).abs() < 0.01 && (balanced[2] / balanced[1] - 1.0).abs() < 0.01, "{b:?}");
        assert!((b.exposure - 2.0).abs() < 0.35, "two stops under: {b:?}");
        assert!(b.from_neutrals);
    }
}
