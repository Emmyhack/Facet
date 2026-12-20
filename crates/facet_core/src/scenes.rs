//! Scene match across a sequence: split the shots (in sequence order) into
//! scenes, pick a hero per scene, and match every other shot to it.
//!
//! Shots of one scene differ in exactly what matching corrects (exposure,
//! white balance, contrast), so scene detection compares features that
//! ignore those: the spread of colours around the image's own grey, and the
//! spread of tones around its own median.

use crate::gamut;
use crate::math::{dot, Rgb};
use crate::transfer::acescct_decode;
use std::ops::Range;

const CHROMA_BINS: usize = 8;
/// +- stops of log2(r/g), log2(b/g) around the image's grey.
const CHROMA_RANGE: f32 = 2.0;
const TONE_BINS: usize = 12;
/// Stops around the median luminance covered by the tone histogram.
const TONE_RANGE: [f32; 2] = [-6.0, 4.0];
/// Shots further apart than this (0..1) start a new scene.
pub const SCENE_THRESHOLD: f32 = 0.35;

/// Exposure and white balance invariant description of a shot.
#[derive(Clone, Debug, PartialEq)]
pub struct ShotFeatures {
    chroma: Vec<f32>,
    tone: Vec<f32>,
}

fn normalise(h: &mut [f32]) {
    let s: f32 = h.iter().sum();
    if s > 0.0 {
        for v in h {
            *v /= s;
        }
    }
}

/// Features of a shot from its working (ACEScct) pixels.
pub fn features(px: &[Rgb]) -> ShotFeatures {
    let w = gamut::ap1_luma();
    let lin: Vec<Rgb> = px.iter().map(|p| p.map(acescct_decode)).filter(|p| p.iter().all(|v| v.is_finite() && *v > 1e-5)).collect();
    let mut grey = [0.0f64; 3];
    for p in &lin {
        for c in 0..3 {
            grey[c] += p[c] as f64;
        }
    }
    let grey = grey.map(|v| (v / lin.len().max(1) as f64).max(1e-9) as f32);
    let mut ys: Vec<f32> = lin.iter().map(|p| dot(*p, w)).collect();
    ys.sort_by(|a, b| a.total_cmp(b));
    let median = ys.get(ys.len() / 2).copied().unwrap_or(0.18).max(1e-6);
    let mut chroma = vec![0.0f32; CHROMA_BINS * CHROMA_BINS];
    let mut tone = vec![0.0f32; TONE_BINS];
    let bin = |v: f32, lo: f32, hi: f32, n: usize| (((v - lo) / (hi - lo)) * n as f32).floor().clamp(0.0, n as f32 - 1.0) as usize;
    for p in &lin {
        // Divide out the grey world: a channel gain cancels.
        let (r, g, b) = (p[0] / grey[0], p[1] / grey[1], p[2] / grey[2]);
        let (u, v) = ((r / g).log2(), (b / g).log2());
        chroma[bin(v, -CHROMA_RANGE, CHROMA_RANGE, CHROMA_BINS) * CHROMA_BINS + bin(u, -CHROMA_RANGE, CHROMA_RANGE, CHROMA_BINS)] += 1.0;
        tone[bin((dot(*p, w) / median).log2(), TONE_RANGE[0], TONE_RANGE[1], TONE_BINS)] += 1.0;
    }
    normalise(&mut chroma);
    normalise(&mut tone);
    ShotFeatures { chroma, tone }
}

/// 0 (same) .. 1 (nothing in common): half the L1 distance of each
/// histogram, colour weighted more than tone (tone also moves with contrast).
pub fn distance(a: &ShotFeatures, b: &ShotFeatures) -> f32 {
    let l1 = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).sum::<f32>() * 0.5;
    0.7 * l1(&a.chroma, &b.chroma) + 0.3 * l1(&a.tone, &b.tone)
}

/// Contiguous scenes: a cut between neighbours further apart than the
/// threshold starts a new scene.
pub fn detect_scenes(shots: &[ShotFeatures], threshold: f32) -> Vec<Range<usize>> {
    let mut scenes = Vec::new();
    let mut start = 0;
    for i in 1..shots.len() {
        if distance(&shots[i - 1], &shots[i]) > threshold {
            scenes.push(start..i);
            start = i;
        }
    }
    if !shots.is_empty() {
        scenes.push(start..shots.len());
    }
    scenes
}

/// The scene's most typical shot (least total distance to the others).
pub fn hero(shots: &[ShotFeatures], scene: Range<usize>) -> usize {
    scene
        .clone()
        .min_by(|&a, &b| {
            let cost = |i: usize| scene.clone().map(|j| distance(&shots[i], &shots[j])).sum::<f32>();
            cost(a).total_cmp(&cost(b))
        })
        .unwrap_or(scene.start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::acescct_encode;

    fn shot(colours: &[Rgb], gain: Rgb) -> Vec<Rgb> {
        colours
            .iter()
            .cycle()
            .take(600)
            .enumerate()
            .map(|(i, c)| {
                let k = 0.5 + (i % 37) as f32 / 37.0;
                [c[0] * gain[0] * k, c[1] * gain[1] * k, c[2] * gain[2] * k].map(acescct_encode)
            })
            .collect()
    }

    #[test]
    fn features_ignore_exposure_and_balance() {
        let a = [[0.2, 0.15, 0.1], [0.05, 0.1, 0.3], [0.4, 0.4, 0.4]];
        let f0 = features(&shot(&a, [1.0; 3]));
        let f1 = features(&shot(&a, [2.6, 2.0, 1.1]));
        assert!(distance(&f0, &f1) < 0.05, "{}", distance(&f0, &f1));
        let b = [[0.05, 0.3, 0.05], [0.3, 0.05, 0.25]];
        assert!(distance(&f0, &features(&shot(&b, [1.0; 3]))) > SCENE_THRESHOLD);
    }

    #[test]
    fn scenes_and_heroes() {
        let a = [[0.2, 0.15, 0.1], [0.05, 0.1, 0.3], [0.4, 0.4, 0.4]];
        let b = [[0.05, 0.3, 0.05], [0.3, 0.05, 0.25]];
        let shots: Vec<ShotFeatures> =
            [(&a[..], [1.0, 1.0, 1.0]), (&a[..], [1.3, 1.0, 0.8]), (&b[..], [1.0; 3]), (&b[..], [0.5; 3]), (&a[..], [0.8, 1.0, 1.2])].iter().map(|(c, g)| features(&shot(c, *g))).collect();
        assert_eq!(detect_scenes(&shots, SCENE_THRESHOLD), vec![0..2, 2..4, 4..5]);
        assert_eq!(hero(&shots, 4..5), 4);
    }
}
