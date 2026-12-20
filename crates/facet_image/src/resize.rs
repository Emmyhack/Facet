//! Resizing for exports: separable Lanczos 3, widened when shrinking so
//! downscales are antialiased. Works on RGBA f32 (any encoding).

use rayon::prelude::*;

/// How an export is sized. Never upscales.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Resize {
    #[default]
    None,
    LongEdge(u32),
    ShortEdge(u32),
    Width(u32),
    Height(u32),
}

impl Resize {
    /// Output size for a `w` x `h` image.
    pub fn size(self, w: u32, h: u32) -> (u32, u32) {
        let scale = |target: u32, side: u32| (target as f64 / side.max(1) as f64).min(1.0);
        let s = match self {
            Resize::None => 1.0,
            Resize::LongEdge(t) => scale(t, w.max(h)),
            Resize::ShortEdge(t) => scale(t, w.min(h)),
            Resize::Width(t) => scale(t, w),
            Resize::Height(t) => scale(t, h),
        };
        if s >= 1.0 {
            return (w, h);
        }
        (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1))
    }
}

fn lanczos3(x: f64) -> f64 {
    let x = x.abs();
    if x < 1e-9 {
        1.0
    } else if x >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * x;
        3.0 * px.sin() * (px / 3.0).sin() / (px * px)
    }
}

/// For each output index: first source index and normalised weights.
fn weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    let support = 3.0 * scale.max(1.0);
    let stretch = scale.max(1.0);
    (0..dst)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale - 0.5;
            let lo = ((centre - support).floor() as isize).max(0) as usize;
            let hi = ((centre + support).ceil() as isize).min(src as isize - 1).max(0) as usize;
            let mut w: Vec<f64> = (lo..=hi).map(|j| lanczos3((j as f64 - centre) / stretch)).collect();
            let sum: f64 = w.iter().sum();
            if sum.abs() > 1e-12 {
                w.iter_mut().for_each(|v| *v /= sum);
            }
            (lo, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

/// Resize RGBA f32 `src` (`w` x `h`) to `nw` x `nh`.
pub fn resize_rgba(src: &[f32], w: u32, h: u32, nw: u32, nh: u32) -> Vec<f32> {
    let (w, h, nw, nh) = (w as usize, h as usize, nw as usize, nh as usize);
    assert_eq!(src.len(), w * h * 4);
    if (w, h) == (nw, nh) {
        return src.to_vec();
    }
    // Horizontal pass: h rows of nw.
    let wx = weights(w, nw);
    let mut mid = vec![0f32; nw * h * 4];
    mid.par_chunks_mut(nw * 4).enumerate().for_each(|(y, row)| {
        let line = &src[y * w * 4..(y + 1) * w * 4];
        for (x, (lo, ws)) in wx.iter().enumerate() {
            let mut acc = [0f32; 4];
            for (k, wt) in ws.iter().enumerate() {
                let p = &line[(lo + k) * 4..(lo + k) * 4 + 4];
                for c in 0..4 {
                    acc[c] += p[c] * wt;
                }
            }
            row[x * 4..x * 4 + 4].copy_from_slice(&acc);
        }
    });
    // Vertical pass.
    let wy = weights(h, nh);
    let mut out = vec![0f32; nw * nh * 4];
    out.par_chunks_mut(nw * 4).enumerate().for_each(|(y, row)| {
        let (lo, ws) = &wy[y];
        for (k, wt) in ws.iter().enumerate() {
            let line = &mid[(lo + k) * nw * 4..(lo + k + 1) * nw * 4];
            for (o, v) in row.iter_mut().zip(line) {
                *o += v * wt;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_never_upscale() {
        assert_eq!(Resize::LongEdge(2048).size(6000, 4000), (2048, 1365));
        assert_eq!(Resize::LongEdge(2048).size(4000, 6000), (1365, 2048));
        assert_eq!(Resize::ShortEdge(1080).size(3840, 2160), (1920, 1080));
        assert_eq!(Resize::Width(800).size(400, 300), (400, 300));
        assert_eq!(Resize::Height(100).size(400, 300), (133, 100));
        assert_eq!(Resize::None.size(10, 20), (10, 20));
    }

    #[test]
    fn flat_stays_flat_and_detail_averages() {
        let (w, h) = (120u32, 80u32);
        let flat: Vec<f32> = (0..w * h).flat_map(|_| [0.25, 0.5, 0.75, 1.0]).collect();
        let r = resize_rgba(&flat, w, h, 37, 23);
        assert!(r.chunks(4).all(|p| (p[0] - 0.25).abs() < 1e-5 && (p[2] - 0.75).abs() < 1e-5));
        // A one pixel checkerboard (worst case aliasing) shrinks to its mean grey.
        let check: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let v = ((i % w + i / w) % 2) as f32;
                [v, v, v, 1.0]
            })
            .collect();
        let r = resize_rgba(&check, w, h, 30, 20);
        let worst = r.chunks(4).skip(31).take(18).map(|p| (p[0] - 0.5).abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.02, "{worst}");
        // A ramp keeps its values (to within the filter's ringing at the ends).
        let ramp: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let v = (i % w) as f32 / (w - 1) as f32;
                [v, v, v, 1.0]
            })
            .collect();
        let r = resize_rgba(&ramp, w, h, 60, 40);
        let mid = r[(20 * 60 + 30) * 4];
        assert!((mid - (30.5 * 2.0 - 0.5) / 119.0).abs() < 0.01, "{mid}");
    }
}
