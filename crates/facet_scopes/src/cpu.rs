//! CPU reference implementation of scope accumulation.

use crate::{bin, vec_bin, ycbcr_rows, ScopeData, ScopeLayout};
use facet_core::frame::YuvMatrix;

/// Accumulate scopes from an interleaved RGBA f32 image in output space.
pub fn accumulate(layout: ScopeLayout, width: u32, height: u32, rgba: &[f32]) -> ScopeData {
    accumulate_with(layout, width, height, rgba, YuvMatrix::Bt709)
}

/// Like [`accumulate`], with the Y'CbCr matrix of the output.
pub fn accumulate_with(layout: ScopeLayout, width: u32, height: u32, rgba: &[f32], matrix: YuvMatrix) -> ScopeData {
    let l = layout;
    let mut d = ScopeData {
        layout: l,
        wave: vec![0; l.wave_len()],
        parade: vec![0; l.parade_len()],
        vec: vec![0; l.vec_len()],
        hist: vec![0; l.hist_len()],
    };
    let m = matrix.to_ycbcr().0;
    let ws = ScopeLayout::value_scale(l.wave_h);
    let hs = ScopeLayout::value_scale(l.hist_n);
    let vs = l.vec_scale();
    for y in 0..height {
        for x in 0..width {
            let i = ((y * width + x) * 4) as usize;
            let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
            if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                continue;
            }
            let luma = m[0][0] * r + m[0][1] * g + m[0][2] * b;
            let cb = m[1][0] * r + m[1][1] * g + m[1][2] * b;
            let cr = m[2][0] * r + m[2][1] * g + m[2][2] * b;
            let wc = x * l.wave_w / width;
            d.wave[(bin(luma, ws, l.wave_h) * l.wave_w + wc) as usize] += 1;
            let pc = x * l.parade_w / width;
            for (ch, v) in [r, g, b].into_iter().enumerate() {
                let row = bin(v, ws, l.wave_h);
                d.parade[((ch as u32 * l.wave_h + row) * l.parade_w + pc) as usize] += 1;
            }
            d.vec[(vec_bin(cr, vs, l.vec_n) * l.vec_n + vec_bin(cb, vs, l.vec_n)) as usize] += 1;
            for (ch, v) in [r, g, b, luma].into_iter().enumerate() {
                d.hist[ch * l.hist_n as usize + bin(v, hs, l.hist_n) as usize] += 1;
            }
        }
    }
    d
}

/// Vectorscope angle of an output space colour, degrees counter clockwise from +Cb.
pub fn vector_angle(rgb: [f32; 3]) -> f32 {
    let m = ycbcr_rows();
    let cb = m[1][0] * rgb[0] + m[1][1] * rgb[1] + m[1][2] * rgb[2];
    let cr = m[2][0] * rgb[0] + m[2][1] * rgb[1] + m[2][2] * rgb[2];
    let a = cr.atan2(cb).to_degrees();
    if a < 0.0 {
        a + 360.0
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HI, LO, SKIN_LINE_DEGREES};

    fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) -> Vec<f32> {
        let mut d = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let c = f(x, y);
                d.extend_from_slice(&[c[0], c[1], c[2], 1.0]);
            }
        }
        d
    }

    #[test]
    fn horizontal_ramp_draws_a_diagonal_waveform() {
        let l = ScopeLayout::default();
        let w = 1024;
        let img = image(w, 8, |x, _| {
            let v = x as f32 / (w - 1) as f32;
            [v, v, v]
        });
        let d = accumulate(l, w, 8, &img);
        let ws = ScopeLayout::value_scale(l.wave_h);
        for col in 0..l.wave_w {
            // Each column holds the ramp values that fall in it.
            let rows: Vec<u32> = (0..l.wave_h).filter(|r| d.wave[(r * l.wave_w + col) as usize] > 0).collect();
            let v0 = (col * w / l.wave_w) as f32 / (w - 1) as f32;
            let expected = crate::bin(v0, ws, l.wave_h);
            assert!(rows.contains(&expected), "col {col}: rows {rows:?} expected {expected}");
            assert!(rows.len() <= 2);
        }
        assert_eq!(d.wave.iter().sum::<u32>(), w * 8);
    }

    #[test]
    fn black_and_white_land_on_their_graticule_lines() {
        let l = ScopeLayout::default();
        let ws = ScopeLayout::value_scale(l.wave_h);
        let b0 = crate::bin(0.0, ws, l.wave_h) as f32;
        let b1 = crate::bin(1.0, ws, l.wave_h) as f32;
        assert_eq!(b0, ((0.0 - LO) * l.wave_h as f32 / (HI - LO)).floor());
        assert_eq!(b1, ((1.0 - LO) * l.wave_h as f32 / (HI - LO)).floor());
        // Clamping keeps out of range values visible at the edges.
        assert_eq!(crate::bin(-5.0, ws, l.wave_h), 0);
        assert_eq!(crate::bin(5.0, ws, l.wave_h), l.wave_h - 1);
    }

    /// 75% colour bars land on the standard BT.709 vectorscope targets.
    #[test]
    fn colour_bars_hit_vectorscope_targets() {
        let bars = [[0.75, 0.75, 0.0], [0.0, 0.75, 0.75], [0.0, 0.75, 0.0], [0.75, 0.0, 0.75], [0.75, 0.0, 0.0], [0.0, 0.0, 0.75]];
        // BT.709 angles (Kr 0.2126, Kb 0.0722): yellow 174.8, cyan 282.9, green 229.7,
        // magenta 49.7, red 102.9, blue 354.8. (BT.601 scopes put them elsewhere.)
        let expected = [174.8, 282.9, 229.7, 49.7, 102.9, 354.8];
        for (c, e) in bars.iter().zip(expected) {
            let a = vector_angle(*c);
            assert!((a - e).abs() < 0.2, "{c:?}: {a} vs {e}");
        }
    }

    /// The ColorChecker skin patches sit on the skin tone line.
    #[test]
    fn skin_patches_sit_on_skin_line() {
        for p in [[115u8, 82, 68], [194, 150, 130]] {
            let rgb = [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0];
            let a = vector_angle(rgb);
            assert!((a - SKIN_LINE_DEGREES).abs() < 5.0, "{p:?} at {a} degrees");
        }
    }

    #[test]
    fn histogram_counts_every_pixel_per_channel() {
        let l = ScopeLayout::default();
        let img = image(64, 64, |x, y| [x as f32 / 63.0, y as f32 / 63.0, 0.5]);
        let d = accumulate(l, 64, 64, &img);
        for ch in 0..4 {
            let s: u32 = d.hist[ch * l.hist_n as usize..(ch + 1) * l.hist_n as usize].iter().sum();
            assert_eq!(s, 64 * 64);
        }
        let hs = ScopeLayout::value_scale(l.hist_n);
        assert_eq!(d.hist[2 * l.hist_n as usize + crate::bin(0.5, hs, l.hist_n) as usize], 64 * 64);
    }

    #[test]
    fn non_finite_pixels_are_skipped() {
        let l = ScopeLayout::default();
        let img = vec![f32::NAN, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 1.0];
        let d = accumulate(l, 2, 1, &img);
        assert_eq!(d.wave.iter().sum::<u32>(), 1);
    }
}
