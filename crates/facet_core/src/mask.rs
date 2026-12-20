//! CPU reference for layer masks: HSL qualifiers and power windows.
//!
//! Every formula here is mirrored line for line by grade.wgsl. Positions are
//! pixel centres normalised to 0..1 ((x + 0.5) / width, (y + 0.5) / height);
//! window lengths are in image height units, so x is scaled by the aspect.

use crate::cpu::{hue_of, opponent};
use crate::gamut;
use crate::grade::*;
use crate::math::{dot, Rgb};
use crate::pyramid::PixelEnv;

/// Smooth step from `lo` to `hi` (0 below, 1 above); a hard step at `lo`
/// when the range is empty. (WGSL's smoothstep is undefined for lo >= hi.)
pub fn soft_step(lo: f32, hi: f32, x: f32) -> f32 {
    if hi <= lo {
        return if x >= lo { 1.0 } else { 0.0 };
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 1 inside [lo, hi], easing to 0 over `soft` on both sides.
pub fn band(v: f32, lo: f32, hi: f32, soft: f32) -> f32 {
    soft_step(lo - soft, lo, v) * (1.0 - soft_step(hi, hi + soft, v))
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedQualifier {
    /// [enabled, center, width, softness] for hue, then sat [enabled, low, high, softness], then luma.
    pub hue: [f32; 4],
    pub sat: [f32; 4],
    pub luma: [f32; 4],
    pub clean_black: f32,
    pub clean_white: f32,
    pub luma_w: Rgb,
    pub denoise: f32,
}

impl PreparedQualifier {
    pub fn new(q: &Qualifier) -> Self {
        let e = |b: bool| if b { 1.0 } else { 0.0 };
        PreparedQualifier {
            hue: [e(q.hue_enabled), q.hue_center, q.hue_width.max(0.0), q.hue_softness.max(0.0)],
            sat: [e(q.sat_enabled), q.sat_low, q.sat_high, q.sat_softness.max(0.0)],
            luma: [e(q.luma_enabled), q.luma_low, q.luma_high, q.luma_softness.max(0.0)],
            clean_black: q.clean_black.clamp(0.0, 1.0),
            clean_white: q.clean_white.clamp(0.0, 1.0),
            luma_w: gamut::ap1_luma(),
            denoise: q.denoise.max(0.0),
        }
    }

    /// The raw key (before clean black/white).
    pub fn key(&self, x: Rgb) -> f32 {
        let (a, b) = opponent(x);
        let mut k = 1.0;
        if self.hue[0] != 0.0 {
            let h = hue_of(a, b) - self.hue[1] + 0.5;
            let d = (h - h.floor() - 0.5).abs();
            k *= 1.0 - soft_step(self.hue[2], self.hue[2] + self.hue[3], d);
        }
        if self.sat[0] != 0.0 {
            k *= band((a * a + b * b).sqrt(), self.sat[1], self.sat[2], self.sat[3]);
        }
        if self.luma[0] != 0.0 {
            k *= band(dot(x, self.luma_w), self.luma[1], self.luma[2], self.luma[3]);
        }
        k
    }

    /// Denoise keys on the layer input minus the source's fine detail
    /// (radius `denoise` pixels at 1080 lines).
    pub fn denoised(&self, x: Rgb, env: &PixelEnv) -> Rgb {
        if self.denoise <= 0.0 {
            return x;
        }
        let b = env.blur(self.denoise * env.height as f32 / 1080.0);
        let s = env.src;
        [x[0] - (s[0] - b[0]), x[1] - (s[1] - b[1]), x[2] - (s[2] - b[2])]
    }

    pub fn clean(&self, k: f32) -> f32 {
        let range = (1.0 - self.clean_white - self.clean_black).max(1e-4);
        ((k - self.clean_black) / range).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PreparedShape {
    /// center, radii, cos, sin of the rotation.
    Ellipse {
        c: [f32; 2],
        r: [f32; 2],
        cs: [f32; 2],
    },
    /// center, half size, cos, sin, corner radius as a fraction of the smaller half size.
    Rect {
        c: [f32; 2],
        b: [f32; 2],
        cs: [f32; 2],
        round: f32,
    },
    Polygon {
        pts: Vec<[f32; 2]>,
    },
    /// center and unit direction of the keyed side.
    HalfPlane {
        c: [f32; 2],
        dir: [f32; 2],
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedWindow {
    pub shape: PreparedShape,
    pub feather_in: f32,
    pub feather_out: f32,
}

fn rot(a: f32) -> [f32; 2] {
    let r = a.to_radians();
    [r.cos(), r.sin()]
}

impl PreparedWindow {
    pub fn new(w: &Window) -> Self {
        let shape = match &w.shape {
            Shape::Circle { center, size, rotation } => PreparedShape::Ellipse { c: *center, r: [size[0].max(1e-5), size[1].max(1e-5)], cs: rot(*rotation) },
            Shape::Linear { center, size, rotation, roundness } => PreparedShape::Rect { c: *center, b: [size[0].max(1e-5), size[1].max(1e-5)], cs: rot(*rotation), round: roundness.clamp(0.0, 1.0) },
            Shape::Polygon { points } => PreparedShape::Polygon { pts: points.iter().take(Shape::MAX_POINTS).copied().collect() },
            Shape::Gradient { center, rotation } => {
                let cs = rot(*rotation);
                // 0 degrees points up the image (towards y = 0).
                PreparedShape::HalfPlane { c: *center, dir: [cs[1], -cs[0]] }
            }
        };
        PreparedWindow { shape, feather_in: w.feather_inside.max(0.0), feather_out: w.feather_outside.max(0.0) }
    }

    /// Signed distance to the edge in height units, negative inside.
    pub fn distance(&self, pos: [f32; 2], aspect: f32) -> f32 {
        let p = [pos[0] * aspect, pos[1]];
        let local = |c: [f32; 2], cs: [f32; 2]| {
            let d = [p[0] - c[0] * aspect, p[1] - c[1]];
            // Rotate by -angle into the shape's frame.
            [d[0] * cs[0] + d[1] * cs[1], -d[0] * cs[1] + d[1] * cs[0]]
        };
        match &self.shape {
            PreparedShape::Ellipse { c, r, cs } => {
                let q = local(*c, *cs);
                let k0 = ((q[0] / r[0]).powi(2) + (q[1] / r[1]).powi(2)).sqrt();
                let k1 = ((q[0] / (r[0] * r[0])).powi(2) + (q[1] / (r[1] * r[1])).powi(2)).sqrt();
                if k1 < 1e-12 {
                    -r[0].min(r[1])
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
            PreparedShape::Rect { c, b, cs, round } => {
                let q = local(*c, *cs);
                let rr = round * b[0].min(b[1]);
                let qa = [q[0].abs() - b[0] + rr, q[1].abs() - b[1] + rr];
                let outside = (qa[0].max(0.0).powi(2) + qa[1].max(0.0).powi(2)).sqrt();
                outside + qa[0].max(qa[1]).min(0.0) - rr
            }
            PreparedShape::Polygon { pts } => {
                let n = pts.len();
                if n < 3 {
                    return 1.0;
                }
                let v = |i: usize| [pts[i][0] * aspect, pts[i][1]];
                let v0 = v(0);
                let mut d = (p[0] - v0[0]).powi(2) + (p[1] - v0[1]).powi(2);
                let mut s = 1.0f32;
                let mut j = n - 1;
                for i in 0..n {
                    let (vi, vj) = (v(i), v(j));
                    let e = [vj[0] - vi[0], vj[1] - vi[1]];
                    let w = [p[0] - vi[0], p[1] - vi[1]];
                    let t = ((w[0] * e[0] + w[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-12)).clamp(0.0, 1.0);
                    let bb = [w[0] - e[0] * t, w[1] - e[1] * t];
                    d = d.min(bb[0] * bb[0] + bb[1] * bb[1]);
                    let c1 = p[1] >= vi[1];
                    let c2 = p[1] < vj[1];
                    let c3 = e[0] * w[1] > e[1] * w[0];
                    if (c1 && c2 && c3) || (!c1 && !c2 && !c3) {
                        s = -s;
                    }
                    j = i;
                }
                s * d.sqrt()
            }
            PreparedShape::HalfPlane { c, dir } => -((p[0] - c[0] * aspect) * dir[0] + (p[1] - c[1]) * dir[1]),
        }
    }

    pub fn value(&self, pos: [f32; 2], aspect: f32) -> f32 {
        1.0 - soft_step(-self.feather_in, self.feather_out, self.distance(pos, aspect))
    }
}

/// A smart mask's value: the matte (inverted for background), remapped.
/// Without mattes (no model, or not computed yet) it selects nothing.
pub fn smart_value(s: &SmartMask, pos: [f32; 2], env: &PixelEnv) -> f32 {
    let Some(m) = env.mattes else { return 0.0 };
    if !m.present[s.kind.layer() as usize] {
        return 0.0;
    }
    let mut v = m.sample(s.kind.layer(), pos);
    if s.kind.inverted() {
        v = 1.0 - v;
    }
    soft_step(s.low, s.high, v)
}

#[derive(Clone, Debug, PartialEq)]
pub enum PreparedSource {
    Qualifier(PreparedQualifier),
    Window(PreparedWindow),
    Smart(SmartMask),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedComponent {
    pub combine: Combine,
    pub invert: bool,
    pub source: PreparedSource,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedMask {
    pub invert: bool,
    pub components: Vec<PreparedComponent>,
}

impl PreparedMask {
    /// None for a mask that covers the whole frame.
    pub fn new(m: &Mask) -> Option<PreparedMask> {
        if !m.is_active() {
            return None;
        }
        let components = m
            .components
            .iter()
            .filter(|c| c.enabled)
            .map(|c| PreparedComponent {
                combine: c.combine,
                invert: c.invert,
                source: match &c.source {
                    MaskSource::Qualifier(q) => PreparedSource::Qualifier(PreparedQualifier::new(q)),
                    MaskSource::Window(w) => PreparedSource::Window(PreparedWindow::new(w)),
                    MaskSource::Smart(s) => PreparedSource::Smart(*s),
                },
            })
            .collect();
        Some(PreparedMask { invert: m.invert, components })
    }

    pub fn needs_pyramid(&self) -> bool {
        self.components.iter().any(|c| matches!(&c.source, PreparedSource::Qualifier(q) if q.denoise > 0.0))
    }

    /// The mask at a pixel. `x` is the layer input (what qualifiers key on);
    /// `env` supplies the neighbourhood for qualifier denoise.
    pub fn value(&self, x: Rgb, pos: [f32; 2], aspect: f32, env: &PixelEnv) -> f32 {
        let mut m: f32 = match self.components.first().map(|c| c.combine) {
            Some(Combine::Add) | None => 0.0,
            _ => 1.0,
        };
        for c in &self.components {
            let mut v = match &c.source {
                PreparedSource::Qualifier(q) => q.clean(q.key(q.denoised(x, env))),
                PreparedSource::Window(w) => w.value(pos, aspect),
                PreparedSource::Smart(s) => smart_value(s, pos, env),
            };
            if c.invert {
                v = 1.0 - v;
            }
            m = match c.combine {
                Combine::Add => m.max(v),
                Combine::Subtract => m * (1.0 - v),
                Combine::Intersect => m.min(v),
            };
        }
        if self.invert {
            1.0 - m
        } else {
            m
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(shape: Shape, fi: f32, fo: f32) -> PreparedWindow {
        PreparedWindow::new(&Window { shape, feather_inside: fi, feather_outside: fo })
    }

    #[test]
    fn soft_step_and_band() {
        assert_eq!(soft_step(0.5, 0.5, 0.49), 0.0);
        assert_eq!(soft_step(0.5, 0.5, 0.5), 1.0);
        assert!((soft_step(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(band(0.5, 0.2, 0.8, 0.1), 1.0);
        assert_eq!(band(0.05, 0.2, 0.8, 0.1), 0.0);
        assert!(band(0.15, 0.2, 0.8, 0.1) > 0.0);
    }

    #[test]
    fn circle_is_round_on_wide_frames_and_feathers() {
        let w = win(Shape::Circle { center: [0.5, 0.5], size: [0.25, 0.25], rotation: 0.0 }, 0.0, 0.1);
        let aspect = 16.0 / 9.0;
        // 0.2 height units right and down are equally inside.
        let right = w.distance([0.5 + 0.2 / aspect, 0.5], aspect);
        let down = w.distance([0.5, 0.7], aspect);
        assert!((right - down).abs() < 1e-5 && (right + 0.05).abs() < 1e-5);
        assert_eq!(w.value([0.5, 0.5], aspect), 1.0);
        assert_eq!(w.value([0.5, 0.86], aspect), 0.0);
        let mid = w.value([0.5, 0.8], aspect); // 0.05 outside: halfway through the feather
        assert!((mid - 0.5).abs() < 1e-5, "{mid}");
    }

    #[test]
    fn ellipse_rotation() {
        let w = win(Shape::Circle { center: [0.5, 0.5], size: [0.3, 0.1], rotation: 90.0 }, 0.0, 0.0);
        // Rotated 90 degrees: the long axis is vertical.
        assert!(w.distance([0.5, 0.75], 1.0) < 0.0);
        assert!(w.distance([0.75, 0.5], 1.0) > 0.0);
    }

    #[test]
    fn rectangle_and_polygon_agree_on_a_square() {
        let r = win(Shape::Linear { center: [0.5, 0.5], size: [0.2, 0.2], rotation: 0.0, roundness: 0.0 }, 0.0, 0.0);
        let p = win(Shape::Polygon { points: vec![[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]] }, 0.0, 0.0);
        for (x, y) in [(0.5, 0.5), (0.35, 0.6), (0.9, 0.5), (0.1, 0.05), (0.69, 0.31), (0.5, 0.71)] {
            let (a, b) = (r.distance([x, y], 1.0), p.distance([x, y], 1.0));
            assert!((a - b).abs() < 1e-5, "({x},{y}): {a} vs {b}");
        }
        // Clockwise order gives the same sign.
        let q = win(Shape::Polygon { points: vec![[0.3, 0.3], [0.3, 0.7], [0.7, 0.7], [0.7, 0.3]] }, 0.0, 0.0);
        assert!(q.distance([0.5, 0.5], 1.0) < 0.0 && q.distance([0.9, 0.5], 1.0) > 0.0);
    }

    #[test]
    fn gradient_keys_the_side_it_points_to() {
        let up = win(Shape::Gradient { center: [0.5, 0.5], rotation: 0.0 }, 0.0, 0.2);
        assert_eq!(up.value([0.5, 0.2], 1.0), 1.0); // sky
        assert_eq!(up.value([0.5, 0.9], 1.0), 0.0);
        let right = win(Shape::Gradient { center: [0.5, 0.5], rotation: 90.0 }, 0.0, 0.0);
        assert_eq!(right.value([0.8, 0.5], 1.0), 1.0);
        assert_eq!(right.value([0.2, 0.5], 1.0), 0.0);
    }

    #[test]
    fn qualifier_keys_hue_with_wrap_and_cleans() {
        // A red pixel (hue 0) and its neighbour across the wrap (hue ~0.98).
        let q = PreparedQualifier::new(&Qualifier { hue_center: 0.0, hue_width: 0.04, hue_softness: 0.02, luma_enabled: false, ..Default::default() });
        let red = [0.6, 0.3, 0.3];
        assert_eq!(q.key(red), 1.0);
        let (a, b) = opponent([0.6, 0.3, 0.33]);
        assert!(hue_of(a, b) > 0.9);
        assert!(q.key([0.6, 0.3, 0.33]) > 0.9);
        assert_eq!(q.key([0.3, 0.6, 0.3]), 0.0); // green
        assert_eq!(q.key([0.4, 0.4, 0.4]), 0.0); // grey fails the saturation floor
        let c = PreparedQualifier::new(&Qualifier { clean_black: 0.2, clean_white: 0.2, ..Default::default() });
        assert_eq!(c.clean(0.1), 0.0);
        assert_eq!(c.clean(0.85), 1.0);
        assert!((c.clean(0.5) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn components_combine() {
        let circle = |x: f32| MaskComponent {
            source: MaskSource::Window(Window { shape: Shape::Circle { center: [x, 0.5], size: [0.2, 0.2], rotation: 0.0 }, feather_inside: 0.0, feather_outside: 0.0 }),
            ..Default::default()
        };
        let mut m = Mask { components: vec![circle(0.3), circle(0.6)], ..Default::default() };
        let pm = |m: &Mask| PreparedMask::new(m).unwrap();
        let v = |m: &Mask, x: f32| pm(m).value([0.0; 3], [x, 0.5], 1.0, &PixelEnv::point([0.0; 3]));
        assert_eq!((v(&m, 0.2), v(&m, 0.7), v(&m, 0.95)), (1.0, 1.0, 0.0)); // union
        m.components[1].combine = Combine::Subtract;
        assert_eq!((v(&m, 0.2), v(&m, 0.45)), (1.0, 0.0));
        m.components[1].combine = Combine::Intersect;
        assert_eq!((v(&m, 0.2), v(&m, 0.45)), (0.0, 1.0));
        m.invert = true;
        assert_eq!(v(&m, 0.45), 0.0);
        assert!(PreparedMask::new(&Mask::default()).is_none());
    }
}
