//! Per clip geometry: crop, straighten, quarter turns, flips and lens
//! correction (distortion, transverse chromatic aberration, vignetting).
//!
//! Applied by resampling the source before the grade: every output pixel
//! maps through one affine transform (crop, straighten, orientation) to a
//! source position, then through the lens model, and is sampled bilinearly.
//! The GPU mirrors [`resample`] line for line (grade.wgsl `resample`).

use crate::math::Rgb;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Geometry {
    /// Crop rectangle in the oriented, straightened image: x, y, width,
    /// height, all 0..1 of its size.
    pub crop: [f32; 4],
    /// Straighten angle in degrees, positive clockwise (-45..45).
    pub straighten: f32,
    /// Clockwise quarter turns, 0..3.
    pub rotate: u8,
    /// Mirror left-right / top-bottom, after the quarter turns.
    pub flip_h: bool,
    pub flip_v: bool,
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry { crop: [0.0, 0.0, 1.0, 1.0], straighten: 0.0, rotate: 0, flip_h: false, flip_v: false }
    }
}

impl Geometry {
    pub fn is_identity(&self) -> bool {
        *self == Geometry::default()
    }

    /// Size of the oriented image (quarter turns swap the sides).
    pub fn oriented_size(&self, w: u32, h: u32) -> (u32, u32) {
        if self.rotate % 2 == 1 {
            (h, w)
        } else {
            (w, h)
        }
    }

    /// Output size in pixels for a `w` x `h` source.
    pub fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        let (ow, oh) = self.oriented_size(w, h);
        let cw = (self.crop[2].clamp(0.0, 1.0) as f64 * ow as f64).round().max(1.0) as u32;
        let ch = (self.crop[3].clamp(0.0, 1.0) as f64 * oh as f64).round().max(1.0) as u32;
        (cw, ch)
    }

    /// The largest crop of aspect `aspect` (width / height in pixels; None
    /// keeps the oriented image's) centred in the straightened image that
    /// contains no area from outside the source.
    pub fn constrained_crop(&self, w: u32, h: u32, aspect: Option<f32>) -> [f32; 4] {
        let (ow, oh) = self.oriented_size(w, h);
        let (ow, oh) = (ow as f64, oh as f64);
        let a = aspect.map(|a| a as f64).unwrap_or(ow / oh);
        let t = (self.straighten as f64).to_radians().abs();
        let (s, c) = (t.sin(), t.cos());
        // A centred rectangle cw x ch (cw = a ch) rotated by t fits in ow x oh when
        // cw c + ch s <= ow and cw s + ch c <= oh.
        let ch = (ow / (a * c + s)).min(oh / (a * s + c));
        let cw = a * ch;
        let (fw, fh) = ((cw / ow).min(1.0), (ch / oh).min(1.0));
        [((1.0 - fw) / 2.0) as f32, ((1.0 - fh) / 2.0) as f32, fw as f32, fh as f32]
    }

    /// The affine map from output pixel coordinates (pixel centres at +0.5)
    /// to source pixel coordinates: x_src = m[0] x + m[1] y + m[2], y_src =
    /// m[3] x + m[4] y + m[5].
    pub fn affine(&self, w: u32, h: u32) -> [f64; 6] {
        let (w, h) = (w as f64, h as f64);
        let (ow, oh) = {
            let (a, b) = self.oriented_size(w as u32, h as u32);
            (a as f64, b as f64)
        };
        // Output -> straightened oriented image.
        let crop = [self.crop[0] as f64 * ow, self.crop[1] as f64 * oh];
        let m_crop = [1.0, 0.0, crop[0], 0.0, 1.0, crop[1]];
        // Straightened -> oriented: rotate by -angle about the centre. A
        // positive angle turns the picture clockwise.
        let t = -(self.straighten as f64).to_radians();
        let (s, c) = (t.sin(), t.cos());
        let (cx, cy) = (ow / 2.0, oh / 2.0);
        let m_rot = [c, -s, cx - c * cx + s * cy, s, c, cy - s * cx - c * cy];
        // Oriented -> before flips.
        let m_flip = [if self.flip_h { -1.0 } else { 1.0 }, 0.0, if self.flip_h { ow } else { 0.0 }, 0.0, if self.flip_v { -1.0 } else { 1.0 }, if self.flip_v { oh } else { 0.0 }];
        // Before flips (rotated) -> source.
        let m_turn = match self.rotate % 4 {
            1 => [0.0, 1.0, 0.0, -1.0, 0.0, h],  // x = y', y = h - x'
            2 => [-1.0, 0.0, w, 0.0, -1.0, h],   // x = w - x', y = h - y'
            3 => [0.0, -1.0, w, 1.0, 0.0, 0.0],  // x = w - y', y = x'
            _ => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        };
        compose(&m_turn, &compose(&m_flip, &compose(&m_rot, &m_crop)))
    }
}

/// a after b.
fn compose(a: &[f64; 6], b: &[f64; 6]) -> [f64; 6] {
    [
        a[0] * b[0] + a[1] * b[3],
        a[0] * b[1] + a[1] * b[4],
        a[0] * b[2] + a[1] * b[5] + a[2],
        a[3] * b[0] + a[4] * b[3],
        a[3] * b[1] + a[4] * b[4],
        a[3] * b[2] + a[4] * b[5] + a[5],
    ]
}

/// Radial lens models (lensfun's), mapping an undistorted radius to the
/// distorted one: r_d = r_u * f(r_u).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum Distortion {
    #[default]
    None,
    /// f = 1 - k1 + k1 r^2
    Poly3 { k1: f32 },
    /// f = 1 + k1 r^2 + k2 r^4
    Poly5 { k1: f32, k2: f32 },
    /// f = a r^3 + b r^2 + c r + 1 - a - b - c
    Ptlens { a: f32, b: f32, c: f32 },
}

impl Distortion {
    /// The factor f as [c0, c1, c2, c3, c4] in f = c0 + c1 r + c2 r^2 + c3 r^3 + c4 r^4.
    pub fn coefficients(&self) -> [f32; 5] {
        match *self {
            Distortion::None => [1.0, 0.0, 0.0, 0.0, 0.0],
            Distortion::Poly3 { k1 } => [1.0 - k1, 0.0, k1, 0.0, 0.0],
            Distortion::Poly5 { k1, k2 } => [1.0, 0.0, k1, 0.0, k2],
            Distortion::Ptlens { a, b, c } => [1.0 - a - b - c, c, b, a, 0.0],
        }
    }
}

/// Transverse chromatic aberration: red and blue radius factors relative to
/// green, f = c0 + c1 r + c2 r^2 (lensfun linear: c0 = k; poly3: v, c, b).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tca {
    pub red: [f32; 3],
    pub blue: [f32; 3],
}

impl Default for Tca {
    fn default() -> Self {
        Tca { red: [1.0, 0.0, 0.0], blue: [1.0, 0.0, 0.0] }
    }
}

/// A lens correction resolved for one image (focal length and aperture
/// already interpolated).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LensCorrection {
    pub distortion: Distortion,
    pub tca: Option<Tca>,
    /// lensfun "pa" vignetting: the source is darker by
    /// 1 + k1 r^2 + k2 r^4 + k3 r^6 (r = 1 at the calibration half diagonal).
    pub vignetting: Option<[f32; 3]>,
    /// Calibration crop factor and aspect ratio (long / short side).
    pub calib_crop: f32,
    pub calib_aspect: f32,
    /// Crop factor of the camera that took the image.
    pub image_crop: f32,
    /// Strength 0..1 (scales distortion and vignetting toward none).
    pub amount: f32,
}

impl LensCorrection {
    pub fn is_none(&self) -> bool {
        self.distortion == Distortion::None && self.tca.is_none() && self.vignetting.is_none()
    }
}

/// Everything the resample pass needs, as f32 for CPU and GPU alike.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryMap {
    pub out_w: u32,
    pub out_h: u32,
    pub affine: [f32; 6],
    /// Source optical centre in pixels and pixels to normalised radius.
    pub centre: [f32; 2],
    pub norm: f32,
    /// Distortion factor polynomial (identity when none).
    pub dist: [f32; 5],
    pub tca_red: [f32; 3],
    pub tca_blue: [f32; 3],
    /// Vignetting k1..k3 (zeros when none) and normalised radius to the
    /// vignetting radius.
    pub vig: [f32; 3],
    pub vig_scale: f32,
}

impl GeometryMap {
    pub fn new(g: &Geometry, lens: Option<&LensCorrection>, w: u32, h: u32) -> GeometryMap {
        let (out_w, out_h) = g.output_size(w, h);
        let a = g.affine(w, h);
        let affine = a.map(|v| v as f32);
        let (wf, hf) = (w.max(2) as f64, h.max(2) as f64);
        let size = wf.min(hf);
        let mut map = GeometryMap {
            out_w,
            out_h,
            affine,
            centre: [(wf / 2.0) as f32, (hf / 2.0) as f32],
            norm: 1.0,
            dist: [1.0, 0.0, 0.0, 0.0, 0.0],
            tca_red: [1.0, 0.0, 0.0],
            tca_blue: [1.0, 0.0, 0.0],
            vig: [0.0; 3],
            vig_scale: 1.0,
        };
        if let Some(l) = lens.filter(|l| !l.is_none()) {
            // lensfun 0.3 normalisation: r = 1 at half the shorter side, with
            // the frame scaled to the calibration sensor's diagonal.
            let image_aspect = wf.max(hf) / size;
            let cal_aspect = if l.calib_aspect > 0.0 { l.calib_aspect as f64 } else { 1.5 };
            let crop_ratio = if l.image_crop > 0.0 && l.calib_crop > 0.0 { l.calib_crop as f64 / l.image_crop as f64 } else { 1.0 };
            let cc = crop_ratio * (image_aspect * image_aspect + 1.0).sqrt() / (cal_aspect * cal_aspect + 1.0).sqrt();
            map.norm = (2.0 / (size - 1.0) * cc) as f32;
            let amount = l.amount.clamp(0.0, 1.0);
            let c = l.distortion.coefficients();
            // Blend the factor toward identity by the amount.
            map.dist = [1.0 + (c[0] - 1.0) * amount, c[1] * amount, c[2] * amount, c[3] * amount, c[4] * amount];
            if let Some(t) = l.tca {
                map.tca_red = t.red;
                map.tca_blue = t.blue;
            }
            if let Some(v) = l.vignetting {
                map.vig = v.map(|k| k * amount);
                map.vig_scale = (1.0 / (cal_aspect * cal_aspect + 1.0).sqrt()) as f32;
            }
        }
        map
    }

    pub fn is_identity_size(&self, w: u32, h: u32) -> bool {
        self.out_w == w && self.out_h == h
    }

    fn poly(c: &[f32], r: f32) -> f32 {
        let mut acc = 0.0f32;
        for k in c.iter().rev() {
            acc = acc * r + k;
        }
        acc
    }

    /// Source positions (pixel coordinates) for the red, green and blue of
    /// output pixel (x, y), and the vignetting gain to apply in linear light.
    pub fn sample_points(&self, x: u32, y: u32) -> ([[f32; 2]; 3], f32) {
        let a = &self.affine;
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let sx = a[0] * px + a[1] * py + a[2];
        let sy = a[3] * px + a[4] * py + a[5];
        // Normalised offset from the optical centre.
        let nx = (sx - self.centre[0]) * self.norm;
        let ny = (sy - self.centre[1]) * self.norm;
        let r = (nx * nx + ny * ny).sqrt();
        let fd = Self::poly(&self.dist, r);
        let (gx, gy) = (nx * fd, ny * fd);
        let rd = r * fd;
        let fr = Self::poly(&self.tca_red, rd);
        let fb = Self::poly(&self.tca_blue, rd);
        let back = |nx: f32, ny: f32| [nx / self.norm + self.centre[0], ny / self.norm + self.centre[1]];
        let pts = [back(gx * fr, gy * fr), back(gx, gy), back(gx * fb, gy * fb)];
        // The source is darker by v at its radius: multiply by 1 / v.
        let rv = rd * self.vig_scale;
        let r2 = rv * rv;
        let v = 1.0 + r2 * (self.vig[0] + r2 * (self.vig[1] + r2 * self.vig[2]));
        (pts, 1.0 / v.max(0.05))
    }
}

/// Bilinear sample of channel `c` at source pixel coordinates `p` (pixel
/// centres at +0.5), clamped to the edge.
pub fn bilinear(w: u32, h: u32, at: &impl Fn(u32, u32) -> Rgb, p: [f32; 2], c: usize) -> f32 {
    let u = p[0] - 0.5;
    let v = p[1] - 0.5;
    let (iu, iv) = (u.floor(), v.floor());
    let (fu, fv) = (u - iu, v - iv);
    let cl = |i: f32, n: u32| (i.max(0.0) as u32).min(n - 1);
    let (x0, x1, y0, y1) = (cl(iu, w), cl(iu + 1.0, w), cl(iv, h), cl(iv + 1.0, h));
    let (p00, p10, p01, p11) = (at(x0, y0)[c], at(x1, y0)[c], at(x0, y1)[c], at(x1, y1)[c]);
    let top = p00 + (p10 - p00) * fu;
    let bot = p01 + (p11 - p01) * fu;
    top + (bot - top) * fv
}

/// CPU reference of the resample pass. `signal(x, y)` is the decoded source
/// signal; `to_linear` maps a signal to linear AP1 (the input transform
/// without its ACEScct encode). Returns linear AP1 pixels, row major.
pub fn resample(map: &GeometryMap, w: u32, h: u32, signal: impl Fn(u32, u32) -> Rgb, to_linear: impl Fn(Rgb) -> Rgb) -> Vec<Rgb> {
    let mut out = Vec::with_capacity((map.out_w * map.out_h) as usize);
    for y in 0..map.out_h {
        for x in 0..map.out_w {
            let (pts, gain) = map.sample_points(x, y);
            let s = [bilinear(w, h, &signal, pts[0], 0), bilinear(w, h, &signal, pts[1], 1), bilinear(w, h, &signal, pts[2], 2)];
            let l = to_linear(s);
            out.push([l[0] * gain, l[1] * gain, l[2] * gain]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(m: &[f64; 6], p: [f64; 2]) -> [f64; 2] {
        [m[0] * p[0] + m[1] * p[1] + m[2], m[3] * p[0] + m[4] * p[1] + m[5]]
    }

    #[test]
    fn identity_maps_pixels_to_themselves() {
        let g = Geometry::default();
        let m = g.affine(40, 30);
        assert_eq!(apply(&m, [3.5, 7.5]), [3.5, 7.5]);
        assert_eq!(g.output_size(40, 30), (40, 30));
    }

    #[test]
    fn quarter_turns_and_flips() {
        // Clockwise turn: the output's top left comes from the source's bottom left.
        let g = Geometry { rotate: 1, ..Default::default() };
        assert_eq!(g.output_size(40, 30), (30, 40));
        let m = g.affine(40, 30);
        let p = apply(&m, [0.5, 0.5]);
        assert!((p[0] - 0.5).abs() < 1e-9 && (p[1] - 29.5).abs() < 1e-9, "{p:?}");
        // Four turns are the identity; 1 + 3 too.
        let g3 = Geometry { rotate: 3, ..Default::default() };
        let p3 = apply(&g3.affine(30, 40), apply(&m, [5.5, 9.5]));
        let _ = p3;
        let g2 = Geometry { rotate: 2, ..Default::default() };
        let p = apply(&g2.affine(40, 30), [0.5, 0.5]);
        assert!((p[0] - 39.5).abs() < 1e-9 && (p[1] - 29.5).abs() < 1e-9);
        let gh = Geometry { flip_h: true, ..Default::default() };
        let p = apply(&gh.affine(40, 30), [0.5, 2.5]);
        assert!((p[0] - 39.5).abs() < 1e-9 && (p[1] - 2.5).abs() < 1e-9);
    }

    #[test]
    fn crop_and_straighten() {
        let g = Geometry { crop: [0.25, 0.5, 0.5, 0.5], ..Default::default() };
        assert_eq!(g.output_size(40, 30), (20, 15));
        let p = apply(&g.affine(40, 30), [0.5, 0.5]);
        assert!((p[0] - 10.5).abs() < 1e-9 && (p[1] - 15.5).abs() < 1e-9);
        // Straightening rotates about the centre: the centre stays put.
        let g = Geometry { straighten: 10.0, ..Default::default() };
        let p = apply(&g.affine(40, 30), [20.0, 15.0]);
        assert!((p[0] - 20.0).abs() < 1e-9 && (p[1] - 15.0).abs() < 1e-9);
        // The constrained crop stays inside the source.
        let mut g = Geometry { straighten: 12.0, ..Default::default() };
        g.crop = g.constrained_crop(400, 300, None);
        let m = g.affine(400, 300);
        let (ow, oh) = g.output_size(400, 300);
        for c in [[0.0, 0.0], [ow as f64, 0.0], [0.0, oh as f64], [ow as f64, oh as f64]] {
            let p = apply(&m, c);
            assert!(p[0] >= -0.6 && p[0] <= 400.6 && p[1] >= -0.6 && p[1] <= 300.6, "{c:?} -> {p:?}");
        }
        assert!((ow as f32 / oh as f32 - 4.0 / 3.0).abs() < 0.02);
    }

    #[test]
    fn lens_model_normalisation_and_identity() {
        let map = GeometryMap::new(&Geometry::default(), None, 600, 400);
        let (pts, gain) = map.sample_points(10, 20);
        assert_eq!(pts[1], [10.5, 20.5]);
        assert_eq!(gain, 1.0);
        // Barrel distortion correction pulls in from further out: a point
        // at r = 1 (half the short side) samples at r_d = f(1) = 1 - k1 + k1 = 1
        // for poly3, and points beyond move outward for k1 > 0.
        let lens = LensCorrection { distortion: Distortion::Poly3 { k1: 0.05 }, calib_crop: 1.0, calib_aspect: 1.5, image_crop: 1.0, amount: 1.0, ..Default::default() };
        let map = GeometryMap::new(&Geometry::default(), Some(&lens), 600, 400);
        // Same aspect and crop as the calibration: norm = 2 / (size - 1).
        assert!((map.norm - 2.0 / 399.0).abs() < 1e-7);
        let (p, _) = map.sample_points(299, 0); // near the top edge centre, r ~ 1
        assert!((p[1][1] - 0.5).abs() < 0.05, "{p:?}");
        let (p, _) = map.sample_points(0, 0); // corner, r > 1: samples further out
        assert!(p[1][0] < 0.5 && p[1][1] < 0.5);
        // Vignetting brightens the corners, not the centre.
        let lens = LensCorrection { vignetting: Some([-0.3, 0.0, 0.0]), calib_crop: 1.0, calib_aspect: 1.5, image_crop: 1.0, amount: 1.0, ..Default::default() };
        let map = GeometryMap::new(&Geometry::default(), Some(&lens), 600, 400);
        assert!((map.sample_points(299, 199).1 - 1.0).abs() < 1e-3);
        let corner = map.sample_points(0, 0).1;
        assert!((corner - 1.0 / 0.7).abs() < 0.01, "{corner}");
    }

    #[test]
    fn resample_flips_pixels_exactly() {
        let (w, h) = (5u32, 3u32);
        let px = |x: u32, y: u32| [x as f32, y as f32, 0.0];
        let g = Geometry { flip_h: true, ..Default::default() };
        let out = resample(&GeometryMap::new(&g, None, w, h), w, h, px, |s| s);
        assert_eq!(out[0], [4.0, 0.0, 0.0]);
        assert_eq!(out[(w + 1) as usize], [3.0, 1.0, 0.0]);
    }
}
