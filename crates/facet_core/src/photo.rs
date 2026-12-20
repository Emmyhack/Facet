//! CPU reference for [`PhotoControls`]: tone regions, local contrast, dehaze,
//! vibrance, vignette and grain. Mirrored by `op_photo` in grade.wgsl.

use crate::cpu::opponent;
use crate::gamut;
use crate::grade::PhotoControls;
use crate::mask::soft_step;
use crate::math::{dot, Rgb};
use crate::pyramid::PixelEnv;
use crate::transfer::{acescct_decode, acescct_encode};

/// One stop in ACEScct units.
pub const STOP: f32 = 1.0 / 17.52;
/// Blur radii as fractions of the frame height.
pub const CLARITY_RADIUS: f32 = 0.02;
pub const TEXTURE_RADIUS: f32 = 0.0025;
pub const DEHAZE_RADIUS: f32 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedPhoto {
    /// highlights, shadows, whites, blacks, clarity, texture, dehaze,
    /// vibrance, vignette, vignette midpoint, vignette feather, grain,
    /// 1 / grain cell size.
    pub p: [f32; 13],
    pub luma: Rgb,
}

impl PreparedPhoto {
    pub fn new(c: &PhotoControls) -> Self {
        let k = |v: f32| v.clamp(-1.0, 1.0);
        PreparedPhoto {
            p: [
                k(c.highlights),
                k(c.shadows),
                k(c.whites),
                k(c.blacks),
                k(c.clarity),
                k(c.texture),
                k(c.dehaze),
                k(c.vibrance),
                k(c.vignette),
                c.vignette_midpoint.clamp(0.0, 1.0),
                c.vignette_feather.clamp(0.0, 1.0),
                c.grain.clamp(0.0, 1.0),
                1.0 / c.grain_size.clamp(1.0, 4.0),
            ],
            luma: gamut::ap1_luma(),
        }
    }

    /// Grain for a picture rendered at `scale` of the source's size (a
    /// proxy: rendered width / source width). Cells keep their size in
    /// source pixels; cells smaller than a rendered pixel average out, as
    /// the full size grain does when it is scaled down, so the strength
    /// drops with their area's square root (their width).
    pub fn set_pixel_scale(&mut self, scale: f32) {
        #[allow(clippy::neg_cmp_op_on_partial_ord)] // rejects NaN as well
        if !(scale > 0.0) || scale == 1.0 {
            return;
        }
        // Cell widths in rendered pixels before and after; relative, so
        // scales compose (a proxy's downscaled preview).
        let (before, after) = (1.0 / self.p[12], scale / self.p[12]);
        self.p[12] /= scale;
        self.p[11] *= after.min(1.0) / before.min(1.0);
    }

    pub fn apply(&self, x: Rgb, env: &PixelEnv) -> Rgb {
        let p = &self.p;
        let w = self.luma;
        let add = |x: Rgb, d: f32| [x[0] + d, x[1] + d, x[2] + d];
        let mut x = x;
        // Tone regions: exposure like offsets weighted by luma (monotone for
        // every setting in range).
        let l = dot(x, w);
        let ws = 1.0 - soft_step(0.15, 0.45, l);
        let wh = soft_step(0.38, 0.65, l);
        let ww = soft_step(0.5, 0.8, l);
        let wb = 1.0 - soft_step(0.0, 0.3, l);
        x = add(x, STOP * (1.5 * (p[1] * ws + p[0] * wh) + p[2] * ww + p[3] * wb));
        let h = env.height as f32;
        // Local contrast from the layer-stack input. TODO: measure on the
        // layer input once the pyramid can be rebuilt between layers.
        if p[4] != 0.0 {
            let d = dot(env.src, w) - dot(env.blur(CLARITY_RADIUS * h), w);
            let u = ((dot(x, w) - 0.1) / 0.7).clamp(0.0, 1.0);
            x = add(x, p[4] * 0.8 * d * (4.0 * u * (1.0 - u)));
        }
        if p[5] != 0.0 {
            let d = dot(env.src, w) - dot(env.blur(TEXTURE_RADIUS * h), w);
            x = add(x, p[5] * d);
        }
        // Dehaze: remove (or add) a veil estimated from the local dark channel.
        if p[6] != 0.0 {
            let b = env.blur(DEHAZE_RADIUS * h);
            let dark = acescct_decode(b[0]).min(acescct_decode(b[1])).min(acescct_decode(b[2])).clamp(0.0, 0.95);
            let hz = p[6] * 0.8 * dark;
            for c in 0..3 {
                let lin = acescct_decode(x[c]);
                x[c] = acescct_encode((lin - hz).max(lin * 0.1) / (1.0 - hz));
            }
        }
        if p[7] != 0.0 {
            let (a, b) = opponent(x);
            let sat = (a * a + b * b).sqrt();
            let g = if p[7] > 0.0 { 1.0 + p[7] * (1.0 - soft_step(0.0, 0.3, sat)) } else { 1.0 + p[7] };
            let l = dot(x, w);
            x = [l + (x[0] - l) * g, l + (x[1] - l) * g, l + (x[2] - l) * g];
        }
        if p[8] != 0.0 {
            let pos = env.pos();
            let q = [(pos[0] - 0.5) * 2.0, (pos[1] - 0.5) * 2.0];
            let d = (q[0] * q[0] + q[1] * q[1]).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
            x = add(x, p[8] * 2.0 * STOP * soft_step(p[9], p[9] + p[10], d));
        }
        if p[11] > 0.0 {
            let n = value_noise((env.x as f32 + 0.5) * p[12], (env.y as f32 + 0.5) * p[12], env.frame);
            let t = dot(x, w).clamp(0.0, 1.0);
            x = add(x, p[11] * 0.05 * n * (0.3 + 2.8 * t * (1.0 - t)));
        }
        x
    }
}

/// Integer hash (identical in WGSL).
pub fn hash(x: u32, y: u32, s: u32) -> u32 {
    let mut h = x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841) ^ s.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    h
}

fn rand(x: u32, y: u32, s: u32) -> f32 {
    (hash(x, y, s) >> 8) as f32 * (2.0 / 16_777_216.0) - 1.0
}

/// Smooth value noise in -1..1 with unit cells.
pub fn value_noise(gx: f32, gy: f32, seed: u32) -> f32 {
    let (fx, fy) = (gx.floor(), gy.floor());
    let (ix, iy) = (fx as u32, fy as u32);
    let (tx, ty) = (gx - fx, gy - fy);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let a = rand(ix, iy, seed);
    let b = rand(ix + 1, iy, seed);
    let c = rand(ix, iy + 1, seed);
    let d = rand(ix + 1, iy + 1, seed);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::Pyramid;

    fn run(c: PhotoControls, x: Rgb) -> Rgb {
        PreparedPhoto::new(&c).apply(x, &PixelEnv::point(x))
    }

    #[test]
    fn neutral_is_identity() {
        for x in [[0.1, 0.2, 0.3], [0.41, 0.41, 0.41], [0.9, 0.5, 0.2]] {
            assert_eq!(run(PhotoControls::default(), x), x);
        }
    }

    #[test]
    fn tone_regions_are_targeted_and_monotone() {
        let grey = |v: f32| [v, v, v];
        let hl = PhotoControls { highlights: -1.0, ..Default::default() };
        assert!(run(hl, grey(0.7))[0] < 0.7 - 0.05);
        assert!((run(hl, grey(0.2))[0] - 0.2).abs() < 1e-6);
        let sh = PhotoControls { shadows: 1.0, ..Default::default() };
        assert!(run(sh, grey(0.2))[0] > 0.2 + 0.05);
        assert!((run(sh, grey(0.7))[0] - 0.7).abs() < 1e-6);
        for c in [
            PhotoControls { highlights: -1.0, whites: -1.0, ..Default::default() },
            PhotoControls { shadows: 1.0, blacks: 1.0, ..Default::default() },
            PhotoControls { highlights: 1.0, shadows: -1.0, whites: 1.0, blacks: -1.0, ..Default::default() },
        ] {
            let mut last = f32::MIN;
            for i in 0..=400 {
                let v = run(c, grey(i as f32 / 400.0 * 1.2 - 0.1))[0];
                assert!(v >= last, "{c:?} at {i}");
                last = v;
            }
        }
    }

    #[test]
    fn vibrance_favours_muted_colours() {
        let c = PhotoControls { vibrance: 1.0, ..Default::default() };
        let chroma = |x: Rgb| {
            let (a, b) = opponent(x);
            (a * a + b * b).sqrt()
        };
        let muted = [0.45, 0.4, 0.38];
        let vivid = [0.8, 0.3, 0.2];
        let gm = chroma(run(c, muted)) / chroma(muted);
        let gv = chroma(run(c, vivid)) / chroma(vivid);
        assert!(gm > 1.8 && gv < gm, "{gm} {gv}");
        let off = PhotoControls { vibrance: -1.0, ..Default::default() };
        assert!(chroma(run(off, vivid)) < 1e-6);
    }

    #[test]
    fn vignette_darkens_corners_only() {
        let c = PreparedPhoto::new(&PhotoControls { vignette: -1.0, ..Default::default() });
        let env = |x, y| PixelEnv { mattes: None, x, y, width: 200, height: 100, frame: 0, src: [0.4; 3], pyramid: None };
        assert_eq!(c.apply([0.4; 3], &env(100, 50))[0], 0.4);
        assert!(c.apply([0.4; 3], &env(0, 0))[0] < 0.4 - STOP);
    }

    #[test]
    fn grain_is_zero_mean_and_animates() {
        let mut sum = 0.0;
        let mut differs = 0;
        for y in 0..64 {
            for x in 0..64 {
                let n = value_noise(x as f32 * 0.7, y as f32 * 0.7, 3);
                assert!((-1.0..=1.0).contains(&n));
                sum += n;
                differs += (n != value_noise(x as f32 * 0.7, y as f32 * 0.7, 4)) as u32;
            }
        }
        assert!((sum / 4096.0).abs() < 0.05);
        assert!(differs > 4000);
    }

    #[test]
    fn proxy_grain_keeps_its_size_in_source_pixels() {
        let grain = |size: f32, scale: f32| {
            let mut p = PreparedPhoto::new(&PhotoControls { grain: 0.8, grain_size: size, ..Default::default() });
            p.set_pixel_scale(scale);
            p
        };
        let at = |p: &PreparedPhoto, x: u32, y: u32, w: u32, h: u32| p.apply([0.4; 3], &PixelEnv { mattes: None, x, y, width: w, height: h, frame: 5, src: [0.4; 3], pyramid: None })[0] - 0.4;
        // A half size proxy of 2 pixel grain: each proxy pixel shows the
        // grain at its centre in source pixels (grey 0.4 has luma 0.4).
        let proxy = grain(2.0, 0.5);
        for (x, y) in [(0u32, 0u32), (17, 40), (300, 211), (1000, 500)] {
            let (sx, sy) = ((x as f32 + 0.5) / 0.5, (y as f32 + 0.5) / 0.5);
            let want = 0.8 * 0.05 * value_noise(sx * 0.5, sy * 0.5, 5) * (0.3 + 2.8 * 0.4 * 0.6);
            let got = at(&proxy, x, y, 1024, 512);
            assert!((got - want).abs() < 1e-5, "{x},{y}: {got} vs {want}");
        }
        // Cells smaller than a proxy pixel average out: a quarter size proxy
        // of size 1 grain is a quarter as strong; scale 1 changes nothing.
        assert!((grain(1.0, 0.25).p[11] - 0.8 * 0.25).abs() < 1e-6);
        assert_eq!(grain(3.0, 1.0).p, PreparedPhoto::new(&PhotoControls { grain: 0.8, grain_size: 3.0, ..Default::default() }).p);
        assert_eq!(grain(4.0, 0.5).p[11], 0.8, "2 pixel cells on the proxy keep their strength");
        // Scales compose: half of a half is a quarter.
        let mut twice = grain(1.0, 0.5);
        twice.set_pixel_scale(0.5);
        let once = grain(1.0, 0.25);
        assert!(twice.p.iter().zip(&once.p).all(|(a, b)| (a - b).abs() < 1e-6), "{:?} {:?}", twice.p, once.p);
    }

    #[test]
    fn clarity_and_texture_raise_local_contrast_and_dehaze_lifts_the_veil() {
        // Low contrast stripes on a hazy (bright dark channel) field.
        // Tall enough that the texture radius (0.25% of the height) spans pixels.
        let (w, h) = (256u32, 1024u32);
        let src = |x: u32, _y: u32| if (x / 4).is_multiple_of(2) { [0.50; 3] } else { [0.46; 3] };
        let p = Pyramid::build(w, h, src);
        let contrast = |c: PhotoControls| {
            let pc = PreparedPhoto::new(&c);
            let at = |x| {
                let s = src(x, 64);
                pc.apply(s, &PixelEnv { mattes: None, x, y: 64, width: w, height: h, frame: 0, src: s, pyramid: Some(&p) })[0]
            };
            at(129) - at(133)
        };
        let base = contrast(PhotoControls::default());
        assert!(contrast(PhotoControls { clarity: 1.0, ..Default::default() }) > base * 1.2);
        assert!(contrast(PhotoControls { texture: 1.0, ..Default::default() }) > base * 1.2);
        assert!(contrast(PhotoControls { clarity: -1.0, ..Default::default() }) < base);
        // Dehaze darkens the hazy field and keeps the stripes' order.
        let pc = PreparedPhoto::new(&PhotoControls { dehaze: 1.0, ..Default::default() });
        let s = src(129, 64);
        let y = pc.apply(s, &PixelEnv { mattes: None, x: 129, y: 64, width: w, height: h, frame: 0, src: s, pyramid: Some(&p) });
        assert!(y[0] < s[0]);
        assert!(contrast(PhotoControls { dehaze: 1.0, ..Default::default() }) > base);
    }
}
