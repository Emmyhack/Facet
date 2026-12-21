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
    /// Exactly `width` x `height` (social formats such as 4:5 or 9:16): the
    /// centre of the picture at that aspect ratio, scaled down to the size.
    /// A source too small for it keeps the crop at its own resolution.
    Fill {
        width: u32,
        height: u32,
    },
}

impl Resize {
    /// The part of a `w` x `h` image that is kept: x, y, width, height.
    pub fn crop(self, w: u32, h: u32) -> (u32, u32, u32, u32) {
        self.crop_at(w, h, [0.5, 0.5])
    }

    /// [`Resize::crop`] centred as near `focus` (0..1 of the width and
    /// height) as the picture allows.
    pub fn crop_at(self, w: u32, h: u32, focus: [f32; 2]) -> (u32, u32, u32, u32) {
        let Resize::Fill { width, height } = self else { return (0, 0, w, h) };
        let (tw, th) = (width.max(1) as u64, height.max(1) as u64);
        // The largest tw:th rectangle inside w x h.
        let (cw, ch) = if w as u64 * th > h as u64 * tw { (((h as u64 * tw) / th).max(1) as u32, h) } else { (w, ((w as u64 * th) / tw).max(1) as u32) };
        let place = |size: u32, crop: u32, f: f32| {
            let f = if f.is_finite() { f.clamp(0.0, 1.0) } else { 0.5 };
            ((f as f64 * size as f64 - crop as f64 / 2.0).floor().max(0.0) as u32).min(size - crop)
        };
        (place(w, cw, focus[0]), place(h, ch, focus[1]), cw, ch)
    }

    /// Output size for a `w` x `h` image.
    pub fn size(self, w: u32, h: u32) -> (u32, u32) {
        let scale = |target: u32, side: u32| (target as f64 / side.max(1) as f64).min(1.0);
        let s = match self {
            Resize::None => 1.0,
            Resize::LongEdge(t) => scale(t, w.max(h)),
            Resize::ShortEdge(t) => scale(t, w.min(h)),
            Resize::Width(t) => scale(t, w),
            Resize::Height(t) => scale(t, h),
            Resize::Fill { width, height } => {
                let (_, _, cw, ch) = self.crop(w, h);
                return if cw >= width && ch >= height { (width.max(1), height.max(1)) } else { (cw, ch) };
            }
        };
        if s >= 1.0 {
            return (w, h);
        }
        (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1))
    }

    /// `rgba` (`w` x `h`) cropped and scaled as this asks: (pixels, width, height).
    pub fn apply(self, rgba: Vec<f32>, w: u32, h: u32) -> (Vec<f32>, u32, u32) {
        self.apply_at(rgba, w, h, [0.5, 0.5])
    }

    /// [`Resize::apply`] with the crop placed by [`Resize::crop_at`].
    pub fn apply_at(self, rgba: Vec<f32>, w: u32, h: u32, focus: [f32; 2]) -> (Vec<f32>, u32, u32) {
        let (x, y, cw, ch) = self.crop_at(w, h, focus);
        let cropped = if (cw, ch) == (w, h) {
            rgba
        } else {
            let mut out = Vec::with_capacity((cw * ch * 4) as usize);
            for row in y..y + ch {
                let start = ((row * w + x) * 4) as usize;
                out.extend_from_slice(&rgba[start..start + (cw * 4) as usize]);
            }
            out
        };
        let (nw, nh) = self.size(w, h);
        if (nw, nh) == (cw, ch) {
            return (cropped, cw, ch);
        }
        (resize_rgba(&cropped, cw, ch, nw, nh), nw, nh)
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
    fn fill_crops_the_centre_to_the_aspect_then_scales() {
        let fill = Resize::Fill { width: 1080, height: 1350 };
        // A 6000 x 4000 photo: a 3200 x 4000 centre strip, scaled to 1080 x 1350.
        assert_eq!(fill.crop(6000, 4000), (1400, 0, 3200, 4000));
        assert_eq!(fill.size(6000, 4000), (1080, 1350));
        // 16:9 video to 9:16.
        let reel = Resize::Fill { width: 1080, height: 1920 };
        assert_eq!(reel.crop(3840, 2160), (1312, 0, 1215, 2160));
        assert_eq!(reel.size(3840, 2160), (1080, 1920));
        // A focus moves the crop, as far as the picture allows.
        assert_eq!(fill.crop_at(6000, 4000, [0.2, 0.5]), (0, 0, 3200, 4000));
        assert_eq!(fill.crop_at(6000, 4000, [0.6, 0.5]), (2000, 0, 3200, 4000));
        assert_eq!(fill.crop_at(6000, 4000, [1.0, 0.0]), (2800, 0, 3200, 4000));
        assert_eq!(fill.crop_at(6000, 4000, [f32::NAN, 0.5]), fill.crop(6000, 4000));
        assert_eq!(Resize::Fill { width: 1000, height: 500 }.crop_at(4000, 4000, [0.5, 0.4]), (0, 600, 4000, 2000));
        // Too small: the crop at its own size, never upscaled.
        assert_eq!(reel.size(1920, 1080), (607, 1080));
        // The pixels: a column ramp keeps the centre's values.
        let (w, h) = (40u32, 10u32);
        let rgba: Vec<f32> = (0..w * h).flat_map(|i| [(i % w) as f32, 0.0, 0.0, 1.0]).collect();
        let (out, ow, oh) = Resize::Fill { width: 10, height: 10 }.apply(rgba, w, h);
        assert_eq!((ow, oh), (10, 10));
        assert_eq!(out[0], 15.0);
        assert_eq!(out[9 * 4], 24.0);
    }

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
