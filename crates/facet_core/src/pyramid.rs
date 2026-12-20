//! Blur pyramid for spatial operations (clarity, texture, dehaze, qualifier
//! denoise), and the per pixel environment ops are evaluated in.
//!
//! Level 1 is the 2x2 box average of the layer-stack input (ACEScct, half
//! size); each level is blurred with the 5 tap binomial kernel, and the next
//! level is the 2x2 box average of the blurred one. A blur of radius r pixels
//! samples levels floor(log2 r) and the next (level 0 is the pixel itself)
//! with bilinear interpolation and mixes them. The GPU builds the same levels
//! in the same order (grade.wgsl `pyr_*`).

use crate::fmath;
use crate::math::Rgb;

pub const MAX_LEVELS: u32 = 8;

/// Level sizes: level k (1 based) of a w x h frame.
pub fn level_size(w: u32, h: u32, k: u32) -> (u32, u32) {
    let (w1, h1) = ((w / 2).max(1), (h / 2).max(1));
    ((w1 >> (k - 1)).max(1), (h1 >> (k - 1)).max(1))
}

pub fn level_count(w: u32, h: u32) -> u32 {
    let m = (w / 2).max(1).min((h / 2).max(1));
    (32 - m.leading_zeros()).min(MAX_LEVELS)
}

#[derive(Clone, Debug)]
pub struct Level {
    pub w: u32,
    pub h: u32,
    pub data: Vec<Rgb>,
}

impl Level {
    fn at(&self, x: i64, y: i64) -> Rgb {
        let x = x.clamp(0, self.w as i64 - 1) as usize;
        let y = y.clamp(0, self.h as i64 - 1) as usize;
        self.data[y * self.w as usize + x]
    }
}

#[derive(Clone, Debug)]
pub struct Pyramid {
    pub width: u32,
    pub height: u32,
    /// levels[k - 1] is level k.
    pub levels: Vec<Level>,
}

fn avg4(a: Rgb, b: Rgb, c: Rgb, d: Rgb) -> Rgb {
    let mut o = [0.0; 3];
    for i in 0..3 {
        o[i] = ((a[i] + b[i]) + (c[i] + d[i])) * 0.25;
    }
    o
}

fn tap5(m2: Rgb, m1: Rgb, c: Rgb, p1: Rgb, p2: Rgb) -> Rgb {
    let mut o = [0.0; 3];
    for i in 0..3 {
        o[i] = (m2[i] + p2[i]) * 0.0625 + (m1[i] + p1[i]) * 0.25 + c[i] * 0.375;
    }
    o
}

fn blur(l: &Level) -> Level {
    let mut tmp = Level { w: l.w, h: l.h, data: vec![[0.0; 3]; l.data.len()] };
    for y in 0..l.h as i64 {
        for x in 0..l.w as i64 {
            tmp.data[(y * l.w as i64 + x) as usize] = tap5(l.at(x - 2, y), l.at(x - 1, y), l.at(x, y), l.at(x + 1, y), l.at(x + 2, y));
        }
    }
    let mut out = Level { w: l.w, h: l.h, data: vec![[0.0; 3]; l.data.len()] };
    for y in 0..l.h as i64 {
        for x in 0..l.w as i64 {
            out.data[(y * l.w as i64 + x) as usize] = tap5(tmp.at(x, y - 2), tmp.at(x, y - 1), tmp.at(x, y), tmp.at(x, y + 1), tmp.at(x, y + 2));
        }
    }
    out
}

impl Pyramid {
    /// Build from the layer-stack input of a w x h frame.
    pub fn build(width: u32, height: u32, src: impl Fn(u32, u32) -> Rgb) -> Pyramid {
        let n = level_count(width, height);
        let mut levels: Vec<Level> = Vec::with_capacity(n as usize);
        for k in 1..=n {
            let (w, h) = level_size(width, height, k);
            let mut a = Level { w, h, data: Vec::with_capacity((w * h) as usize) };
            for y in 0..h {
                for x in 0..w {
                    let v = if k == 1 {
                        let (mx, my) = (width - 1, height - 1);
                        let s = |dx: u32, dy: u32| src((2 * x + dx).min(mx), (2 * y + dy).min(my));
                        avg4(s(0, 0), s(1, 0), s(0, 1), s(1, 1))
                    } else {
                        let p = &levels[(k - 2) as usize];
                        let s = |dx: i64, dy: i64| p.at(2 * x as i64 + dx, 2 * y as i64 + dy);
                        avg4(s(0, 0), s(1, 0), s(0, 1), s(1, 1))
                    };
                    a.data.push(v);
                }
            }
            levels.push(blur(&a));
        }
        Pyramid { width, height, levels }
    }

    /// Bilinear sample of level k (1 based) at full resolution pixel (x, y).
    pub fn sample(&self, k: u32, x: u32, y: u32) -> Rgb {
        let l = &self.levels[(k - 1) as usize];
        let u = (x as f32 + 0.5) * l.w as f32 / self.width as f32 - 0.5;
        let v = (y as f32 + 0.5) * l.h as f32 / self.height as f32 - 0.5;
        let (iu, iv) = (u.floor(), v.floor());
        let (fu, fv) = (u - iu, v - iv);
        let (iu, iv) = (iu as i64, iv as i64);
        let (p00, p10, p01, p11) = (l.at(iu, iv), l.at(iu + 1, iv), l.at(iu, iv + 1), l.at(iu + 1, iv + 1));
        let mut o = [0.0; 3];
        for c in 0..3 {
            let top = p00[c] + (p10[c] - p00[c]) * fu;
            let bot = p01[c] + (p11[c] - p01[c]) * fu;
            o[c] = top + (bot - top) * fv;
        }
        o
    }
}

/// Everything a spatial op knows about the pixel it is evaluating.
#[derive(Clone, Copy, Debug)]
pub struct PixelEnv<'a> {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Frame number within the clip (seeds grain).
    pub frame: u32,
    /// The layer-stack input at this pixel (ACEScct).
    pub src: Rgb,
    pub pyramid: Option<&'a Pyramid>,
    /// Smart mask mattes of this frame (from on-device models).
    pub mattes: Option<&'a crate::matte::Mattes>,
}

impl PixelEnv<'_> {
    /// A pixel at the centre of a 1080p frame with no pyramid (blurs return
    /// the pixel itself).
    pub fn point(src: Rgb) -> PixelEnv<'static> {
        PixelEnv { mattes: None, x: 960, y: 540, width: 1920, height: 1080, frame: 0, src, pyramid: None }
    }

    pub fn pos(&self) -> [f32; 2] {
        [(self.x as f32 + 0.5) / self.width as f32, (self.y as f32 + 0.5) / self.height as f32]
    }

    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height as f32
    }

    /// The layer-stack input blurred with radius `r` pixels.
    pub fn blur(&self, r: f32) -> Rgb {
        let Some(p) = self.pyramid else { return self.src };
        let n = p.levels.len() as u32;
        if r <= 1.0 || n == 0 {
            return self.src;
        }
        let t = fmath::log2(r).min(n as f32);
        let k0 = t.floor();
        let f = t - k0;
        let k0 = k0 as u32;
        let a = if k0 == 0 { self.src } else { p.sample(k0, self.x, self.y) };
        if f == 0.0 || k0 >= n {
            return a;
        }
        let b = p.sample(k0 + 1, self.x, self.y);
        [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_sizes() {
        assert_eq!(level_count(1920, 1080), 8);
        assert_eq!(level_count(64, 32), 5); // 32x16, 16x8, 8x4, 4x2, 2x1
        assert_eq!(level_size(64, 32, 4), (4, 2));
        assert_eq!(level_count(3, 1), 1);
        assert_eq!(level_size(5, 3, 1), (2, 1));
    }

    #[test]
    fn flat_stays_flat_and_blur_is_smooth() {
        let p = Pyramid::build(40, 30, |_, _| [0.3, 0.4, 0.5]);
        for k in 1..=p.levels.len() as u32 {
            let s = p.sample(k, 17, 9);
            assert!((s[0] - 0.3).abs() < 1e-6 && (s[2] - 0.5).abs() < 1e-6);
        }
        // A step edge blurs into a ramp whose width grows with the radius.
        let p = Pyramid::build(256, 64, |x, _| if x < 128 { [0.0; 3] } else { [1.0; 3] });
        let env = |x: u32| PixelEnv { mattes: None, x, y: 32, width: 256, height: 64, frame: 0, src: if x < 128 { [0.0; 3] } else { [1.0; 3] }, pyramid: Some(&p) };
        let width = |r: f32| {
            (0..256)
                .filter(|&x| {
                    let v = env(x).blur(r)[0];
                    v > 0.05 && v < 0.95
                })
                .count()
        };
        assert_eq!(width(1.0), 0);
        let (w4, w16) = (width(4.0), width(16.0));
        assert!(w4 > 2 && w16 > 2 * w4, "{w4} {w16}");
        // Symmetric about the edge.
        let a = env(120).blur(8.0)[0];
        let b = env(135).blur(8.0)[0];
        assert!((a + b - 1.0).abs() < 0.02, "{a} {b}");
    }
}
