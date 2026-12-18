//! CPU reference implementation of the grade pipeline.
//!
//! A [`Grade`] is first prepared into f32 parameters ([`PreparedGrade`]); the
//! GPU uploads exactly these parameters, so CPU and GPU evaluate identical
//! numbers with identical formulas. Each `apply` here is the reference the GPU
//! shader is tested against.

use crate::curve::Spline;
use crate::gamut::{self, AP1, REC709};
use crate::grade::*;
use crate::lut::Lut;
use crate::math::{dot, mix, Mat3, Rgb, M3};
use crate::pyramid::PixelEnv;
use crate::transfer::{acescct_decode, acescct_encode, spow};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct PreparedGrade {
    pub layers: Vec<PreparedLayer>,
}

impl PreparedGrade {
    /// Size pixel based effects (grain) for a picture rendered at `scale`
    /// of the source's size, such as a proxy, so it looks as the source does.
    pub fn set_pixel_scale(&mut self, scale: f32) {
        for op in self.layers.iter_mut().flat_map(|l| l.ops.iter_mut()) {
            if let PreparedOp::Photo(p) = op {
                p.set_pixel_scale(scale);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct PreparedLayer {
    pub opacity: f32,
    pub blend: BlendMode,
    pub ops: Vec<PreparedOp>,
    /// None: the whole frame.
    pub mask: Option<crate::mask::PreparedMask>,
    pub protect: Option<crate::skin::PreparedProtect>,
}

#[derive(Clone, Debug)]
pub enum PreparedOp {
    Primaries(PreparedPrimaries),
    Curves(PreparedCurves),
    HueCurves(PreparedHueCurves),
    Lut(PreparedLut),
    Photo(crate::photo::PreparedPhoto),
    Skin(crate::skin::PreparedSkin),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedPrimaries {
    /// White balance and exposure, applied to linear AP1.
    pub linear: M3,
    pub offset: Rgb,
    pub lift: Rgb,
    pub gain: Rgb,
    pub gamma_exp: Rgb,
    /// Slope of the linear toe below [`GAMMA_TOE`]: `GAMMA_TOE^(exp - 1)`.
    pub gamma_toe_slope: Rgb,
    pub contrast: f32,
    pub pivot: f32,
    pub saturation: f32,
    pub luma: Rgb,
}

#[derive(Clone, Debug)]
pub struct PreparedCurves {
    pub master: Spline,
    pub channels: [Spline; 3],
}

#[derive(Clone, Debug)]
pub struct PreparedHueCurves {
    pub hue_vs_hue: Spline,
    pub hue_vs_sat: Spline,
    pub luma_vs_sat: Spline,
    pub sat_vs_sat: Spline,
    pub luma: Rgb,
}

#[derive(Clone, Debug)]
pub struct PreparedLut {
    pub lut: Arc<Lut>,
    pub space: LutSpace,
    /// AP1 linear to Rec.709 linear, and back.
    pub to_display: M3,
    pub from_display: M3,
}

impl PreparedGrade {
    pub fn new(grade: &Grade) -> PreparedGrade {
        let layers = grade
            .layers
            .iter()
            .filter(|l| l.enabled)
            .map(|l| PreparedLayer {
                opacity: l.opacity.clamp(0.0, 1.0),
                blend: l.blend,
                ops: l.operations.iter().map(prepare_op).collect(),
                mask: crate::mask::PreparedMask::new(&l.mask),
                protect: (l.skin_protect > 0.0).then(|| crate::skin::PreparedProtect::new(l.skin_protect)),
            })
            .collect();
        PreparedGrade { layers }
    }

    /// Apply the grade to one ACEScct pixel with no position or
    /// neighbourhood (windows see the frame centre, spatial ops a flat image).
    pub fn apply(&self, cct: Rgb) -> Rgb {
        self.apply_env(cct, &PixelEnv::point(cct))
    }

    /// Apply the grade to the pixel `env` describes (`cct` is normally `env.src`).
    pub fn apply_env(&self, cct: Rgb, env: &PixelEnv) -> Rgb {
        let (pos, aspect) = (env.pos(), env.aspect());
        let mut x = cct;
        for layer in &self.layers {
            let y = blend(layer.blend, x, layer.apply_ops(x, env));
            let amount = match &layer.mask {
                Some(m) => layer.opacity * m.value(x, pos, aspect, env),
                None => layer.opacity,
            };
            x = mix(x, y, amount);
        }
        x
    }

    /// The mask of layer `index` (of the enabled layers) at a pixel: the matte view.
    pub fn matte_env(&self, cct: Rgb, env: &PixelEnv, index: usize) -> f32 {
        let (pos, aspect) = (env.pos(), env.aspect());
        let mut x = cct;
        for (i, layer) in self.layers.iter().enumerate() {
            let m = layer.mask.as_ref().map(|m| m.value(x, pos, aspect, env)).unwrap_or(1.0);
            if i == index {
                return m;
            }
            let y = blend(layer.blend, x, layer.apply_ops(x, env));
            x = mix(x, y, layer.opacity * m);
        }
        1.0
    }

    /// Whether evaluating the grade reads the blur pyramid.
    pub fn needs_pyramid(&self) -> bool {
        self.layers.iter().any(|l| l.ops.iter().any(|o| o.needs_pyramid()) || l.protect.is_some() || l.mask.as_ref().map(|m| m.needs_pyramid()).unwrap_or(false))
    }

    pub fn has_windows(&self) -> bool {
        self.layers.iter().any(|l| l.mask.as_ref().map(|m| m.components.iter().any(|c| matches!(c.source, crate::mask::PreparedSource::Window(_)))).unwrap_or(false))
    }
}

/// Combine a layer's input (`base`) and its result (`top`), both ACEScct,
/// by `mode`. Opacity and the mask then mix the input with this.
pub fn blend(mode: BlendMode, base: Rgb, top: Rgb) -> Rgb {
    let lin = |f: &dyn Fn(f32, f32) -> f32| {
        let c = |i: usize| acescct_encode(f(acescct_decode(base[i]), acescct_decode(top[i])));
        [c(0), c(1), c(2)]
    };
    let shift = |x: Rgb, d: f32| [x[0] + d, x[1] + d, x[2] + d];
    let w = gamut::ap1_luma();
    match mode {
        BlendMode::Normal => top,
        BlendMode::Add => lin(&|b, t| b + t),
        BlendMode::Multiply => lin(&|b, t| b * t),
        BlendMode::Screen => lin(&|b, t| b + t - b.clamp(0.0, 1.0) * t.clamp(0.0, 1.0)),
        BlendMode::Lighten => [base[0].max(top[0]), base[1].max(top[1]), base[2].max(top[2])],
        BlendMode::Darken => [base[0].min(top[0]), base[1].min(top[1]), base[2].min(top[2])],
        BlendMode::Color => shift(top, dot(base, w) - dot(top, w)),
        BlendMode::Luminosity => shift(base, dot(top, w) - dot(base, w)),
    }
}

impl PreparedLayer {
    /// The layer's operations on its input `x`, then Skin Protect (before
    /// the mask and opacity mix).
    pub fn apply_ops(&self, x: Rgb, env: &PixelEnv) -> Rgb {
        let mut y = x;
        for op in &self.ops {
            y = op.apply_env(y, env);
        }
        match &self.protect {
            Some(p) => p.apply(y, x, env),
            None => y,
        }
    }
}

fn prepare_op(op: &Operation) -> PreparedOp {
    match op {
        Operation::Primaries(p) => PreparedOp::Primaries(PreparedPrimaries::new(p)),
        Operation::Curves(c) => PreparedOp::Curves(PreparedCurves {
            master: Spline::new(&c.master),
            channels: [Spline::new(&c.red), Spline::new(&c.green), Spline::new(&c.blue)],
        }),
        Operation::HueCurves(h) => PreparedOp::HueCurves(PreparedHueCurves {
            hue_vs_hue: Spline::periodic(&h.hue_vs_hue, 0.0),
            hue_vs_sat: Spline::periodic(&h.hue_vs_sat, 0.0),
            luma_vs_sat: open_offset_curve(&h.luma_vs_sat),
            sat_vs_sat: open_offset_curve(&h.sat_vs_sat),
            luma: gamut::ap1_luma(),
        }),
        Operation::Lut(l) => {
            let m = gamut::conversion(&AP1, &REC709);
            PreparedOp::Lut(PreparedLut {
                lut: l.lut.clone(),
                space: l.space,
                to_display: m.to_f32(),
                from_display: m.inverse().to_f32(),
            })
        }
        Operation::Photo(p) => PreparedOp::Photo(crate::photo::PreparedPhoto::new(p)),
        Operation::Skin(k) => PreparedOp::Skin(crate::skin::PreparedSkin::new(k)),
    }
}

/// Non periodic curve whose empty default is the constant 0.
fn open_offset_curve(points: &[[f32; 2]]) -> Spline {
    if points.is_empty() {
        Spline::constant(0.0)
    } else {
        Spline::new(points)
    }
}

impl PreparedOp {
    /// Apply at a single pixel with no neighbourhood (spatial ops see a flat image).
    pub fn apply(&self, x: Rgb) -> Rgb {
        self.apply_env(x, &PixelEnv::point(x))
    }

    pub fn apply_env(&self, x: Rgb, env: &PixelEnv) -> Rgb {
        match self {
            PreparedOp::Primaries(p) => p.apply(x),
            PreparedOp::Curves(c) => c.apply(x),
            PreparedOp::HueCurves(h) => h.apply(x),
            PreparedOp::Lut(l) => l.apply(x),
            PreparedOp::Photo(p) => p.apply(x, env),
            PreparedOp::Skin(k) => k.apply(x, env),
        }
    }

    pub fn needs_pyramid(&self) -> bool {
        matches!(self, PreparedOp::Photo(p) if p.p[4] != 0.0 || p.p[5] != 0.0 || p.p[6] != 0.0) || matches!(self, PreparedOp::Skin(_))
    }
}

// ---- Primaries --------------------------------------------------------------

/// Below this ACEScct value the gamma power continues as a straight line.
/// A pure power has infinite slope at 0, which explodes shadow noise and makes
/// results hypersensitive to rounding; the toe keeps the slope finite and
/// extends smoothly through negative values.
pub const GAMMA_TOE: f32 = 0.01;

impl PreparedPrimaries {
    pub fn new(p: &Primaries) -> PreparedPrimaries {
        let wb = white_balance_matrix(p.temperature, p.tint);
        let ev = 2f64.powf(p.exposure as f64);
        let linear = Mat3::from_diag([ev, ev, ev]).mul(&wb).to_f32();
        let mut offset = [0.0; 3];
        let mut lift = [0.0; 3];
        let mut gain = [0.0; 3];
        let mut gamma_exp = [0.0; 3];
        let mut gamma_toe_slope = [0.0; 3];
        for c in 0..3 {
            offset[c] = p.offset.channel(c);
            lift[c] = p.lift.channel(c);
            gain[c] = 1.0 + p.gain.channel(c);
            let e = (-p.gamma.channel(c) as f64).exp2();
            gamma_exp[c] = e as f32;
            gamma_toe_slope[c] = (GAMMA_TOE as f64).powf(e - 1.0) as f32;
        }
        PreparedPrimaries {
            linear,
            offset,
            lift,
            gain,
            gamma_exp,
            gamma_toe_slope,
            contrast: p.contrast,
            pivot: p.pivot,
            saturation: p.saturation,
            luma: gamut::ap1_luma(),
        }
    }

    pub fn apply(&self, x: Rgb) -> Rgb {
        // Scene linear stage: white balance and exposure.
        let lin = [acescct_decode(x[0]), acescct_decode(x[1]), acescct_decode(x[2])];
        let lin = self.linear.apply(lin);
        let mut y = [acescct_encode(lin[0]), acescct_encode(lin[1]), acescct_encode(lin[2])];
        for c in 0..3 {
            let mut v = y[c] + self.offset[c];
            v = self.lift[c] + v * (self.gain[c] - self.lift[c]);
            v = if v > GAMMA_TOE { crate::fmath::pow(v, self.gamma_exp[c]) } else { v * self.gamma_toe_slope[c] };
            v = (v - self.pivot) * self.contrast + self.pivot;
            y[c] = v;
        }
        let l = dot(y, self.luma);
        [l + (y[0] - l) * self.saturation, l + (y[1] - l) * self.saturation, l + (y[2] - l) * self.saturation]
    }
}

/// CIE xy of a Planckian radiator (Kim et al. 2002 cubic fit, 1667K..25000K).
pub fn planckian_xy(t: f64) -> (f64, f64) {
    let t = t.clamp(1667.0, 25000.0);
    let (t2, t3) = (t * t, t * t * t);
    let x = if t <= 4000.0 {
        -0.266_123_9e9 / t3 - 0.234_358_9e6 / t2 + 0.877_695_6e3 / t + 0.179_910
    } else {
        -3.025_846_9e9 / t3 + 2.107_037_9e6 / t2 + 0.222_634_7e3 / t + 0.240_390
    };
    let (x2, x3) = (x * x, x * x * x);
    let y = if t <= 2222.0 {
        -1.106_381_4 * x3 - 1.348_110_20 * x2 + 2.185_558_32 * x - 0.202_196_83
    } else if t <= 4000.0 {
        -0.954_947_6 * x3 - 1.374_185_93 * x2 + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x3 - 5.873_386_70 * x2 + 3.751_129_97 * x - 0.370_014_83
    };
    (x, y)
}

/// Scene white for a temperature and tint: Planckian xy, shifted in CIE 1960 v.
pub fn scene_white(temperature: f64, tint: f64) -> (f64, f64) {
    let (x, y) = planckian_xy(temperature);
    let d = -2.0 * x + 12.0 * y + 3.0;
    let (u, v) = (4.0 * x / d, 6.0 * y / d);
    let v = v + tint.clamp(-100.0, 100.0) * 2e-4;
    let d = 2.0 * u - 8.0 * v + 4.0;
    (3.0 * u / d, 2.0 * v / d)
}

/// AP1 linear matrix that adapts the declared scene white to the neutral white.
pub fn white_balance_matrix(temperature: f32, tint: f32) -> Mat3 {
    if temperature == 6500.0 && tint == 0.0 {
        return Mat3::IDENTITY;
    }
    let src = scene_white(temperature as f64, tint as f64);
    let dst = scene_white(6500.0, 0.0);
    let to_xyz = gamut::rgb_to_xyz(&AP1);
    to_xyz.inverse().mul(&gamut::bradford(src, dst)).mul(&to_xyz)
}

// ---- Curves -----------------------------------------------------------------

impl PreparedCurves {
    pub fn apply(&self, x: Rgb) -> Rgb {
        let mut y = [0.0; 3];
        for c in 0..3 {
            y[c] = self.channels[c].eval(self.master.eval(x[c]));
        }
        y
    }
}

// ---- Hue curves -------------------------------------------------------------

pub const SQRT3_2: f32 = 0.866_025_4;
pub const SQRT3: f32 = 1.732_050_8;
pub const TAU: f32 = std::f32::consts::TAU;

/// Opponent decomposition used by hue curves: (a, b) chroma axes.
/// Red sits at hue 0, yellow 1/6, green 1/3, cyan 1/2, blue 2/3, magenta 5/6.
#[inline]
pub fn opponent(x: Rgb) -> (f32, f32) {
    (x[0] - 0.5 * (x[1] + x[2]), SQRT3_2 * (x[1] - x[2]))
}

/// Hue in turns [0, 1).
#[inline]
pub fn hue_of(a: f32, b: f32) -> f32 {
    let h = b.atan2(a) / TAU;
    if h < 0.0 {
        h + 1.0
    } else {
        h
    }
}

impl PreparedHueCurves {
    pub fn apply(&self, x: Rgb) -> Rgb {
        let (a, b) = opponent(x);
        let hue = hue_of(a, b);
        let sat = (a * a + b * b).sqrt();
        let luma = dot(x, self.luma);
        let angle = self.hue_vs_hue.eval(hue) * TAU;
        let gain = (1.0 + self.hue_vs_sat.eval(hue)).max(0.0)
            * (1.0 + self.luma_vs_sat.eval(luma)).max(0.0)
            * (1.0 + self.sat_vs_sat.eval(sat)).max(0.0);
        let (s, c) = angle.sin_cos();
        let a2 = (a * c - b * s) * gain;
        let b2 = (a * s + b * c) * gain;
        let m = (x[0] + x[1] + x[2]) / 3.0;
        let y = [m + 2.0 * a2 / 3.0, m - a2 / 3.0 + b2 / SQRT3, m - a2 / 3.0 - b2 / SQRT3];
        let d = luma - dot(y, self.luma);
        [y[0] + d, y[1] + d, y[2] + d]
    }
}

// ---- LUT --------------------------------------------------------------------

impl PreparedLut {
    pub fn apply(&self, x: Rgb) -> Rgb {
        match self.space {
            LutSpace::Working | LutSpace::Display => self.lut.apply(x),
            LutSpace::Rec709 => {
                let lin = self.to_display.apply([acescct_decode(x[0]), acescct_decode(x[1]), acescct_decode(x[2])]);
                let d = [spow(lin[0], 1.0 / 2.4), spow(lin[1], 1.0 / 2.4), spow(lin[2], 1.0 / 2.4)];
                let o = self.lut.apply(d);
                let lin = self.from_display.apply([spow(o[0], 2.4), spow(o[1], 2.4), spow(o[2], 2.4)]);
                [acescct_encode(lin[0]), acescct_encode(lin[1]), acescct_encode(lin[2])]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32
    }

    fn samples() -> Vec<Rgb> {
        let mut s = 0xfeed_f00d_dead_beef;
        (0..5000).map(|_| [rng(&mut s) * 1.2 - 0.1, rng(&mut s) * 1.2 - 0.1, rng(&mut s) * 1.2 - 0.1]).collect()
    }

    fn layer(ops: Vec<Operation>) -> Layer {
        Layer { operations: ops, ..Default::default() }
    }

    fn assert_identity(grade: &Grade, tol: f32) {
        let p = PreparedGrade::new(grade);
        for x in samples() {
            let y = p.apply(x);
            for c in 0..3 {
                assert!((y[c] - x[c]).abs() < tol, "{x:?} -> {y:?}");
            }
        }
    }

    #[test]
    fn default_ops_are_identity() {
        let g = Grade {
            layers: vec![layer(vec![
                Operation::Primaries(Primaries::default()),
                Operation::Curves(Curves::default()),
                Operation::HueCurves(HueCurves::default()),
            ])],
        };
        assert!(g.is_neutral());
        assert_identity(&g, 2e-5);
    }

    #[test]
    fn exposure_one_stop_doubles_linear() {
        let p = PreparedPrimaries::new(&Primaries { exposure: 1.0, ..Default::default() });
        let y = p.apply([acescct_encode(0.18); 3]);
        assert!((acescct_decode(y[0]) - 0.36).abs() < 1e-5);
    }

    #[test]
    fn contrast_holds_pivot() {
        let pr = Primaries { contrast: 1.7, ..Default::default() };
        let p = PreparedPrimaries::new(&pr);
        let y = p.apply([pr.pivot; 3]);
        assert!((y[0] - pr.pivot).abs() < 1e-6);
        let y = p.apply([pr.pivot + 0.1; 3]);
        assert!((y[0] - (pr.pivot + 0.17)).abs() < 1e-5);
    }

    #[test]
    fn lift_gain_endpoints() {
        let pr = Primaries {
            lift: Wheel { rgb: [0.1, 0.0, 0.0], master: 0.0 },
            gain: Wheel { rgb: [0.0, 0.0, 0.0], master: 0.5 },
            ..Default::default()
        };
        let p = PreparedPrimaries::new(&pr);
        // At ACEScct 1.0, gain sets the value regardless of lift.
        let y = p.apply([1.0, 1.0, 1.0]);
        assert!((y[0] - 1.5).abs() < 1e-4 && (y[1] - 1.5).abs() < 1e-4);
    }

    #[test]
    fn gamma_toe_is_continuous() {
        let pr = Primaries { gamma: Wheel { rgb: [0.0; 3], master: 1.0 }, ..Default::default() };
        let p = PreparedPrimaries::new(&pr);
        let lo = p.apply([GAMMA_TOE - 1e-6; 3])[0];
        let hi = p.apply([GAMMA_TOE + 1e-6; 3])[0];
        assert!((hi - lo).abs() < 1e-4, "{lo} {hi}");
        // Gamma +1 is a square root above the toe.
        assert!((p.apply([0.25; 3])[0] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn saturation_zero_is_monochrome_and_keeps_luma() {
        let p = PreparedPrimaries::new(&Primaries { saturation: 0.0, ..Default::default() });
        let x = [0.6, 0.3, 0.2];
        let y = p.apply(x);
        assert!((y[0] - y[1]).abs() < 1e-6 && (y[1] - y[2]).abs() < 1e-6);
        assert!((y[0] - dot(x, gamut::ap1_luma())).abs() < 1e-5);
    }

    #[test]
    fn white_balance_direction() {
        // Declaring a cooler scene (lower K) makes the image cooler (more blue),
        // declaring a warmer number makes it warmer.
        let cool = white_balance_matrix(4000.0, 0.0).apply([1.0, 1.0, 1.0]);
        assert!(cool[2] > cool[0], "{cool:?}");
        let warm = white_balance_matrix(9000.0, 0.0).apply([1.0, 1.0, 1.0]);
        assert!(warm[0] > warm[2], "{warm:?}");
        let magenta = white_balance_matrix(6500.0, 50.0).apply([1.0, 1.0, 1.0]);
        assert!(magenta[1] < magenta[0] && magenta[1] < magenta[2], "{magenta:?}");
    }

    #[test]
    fn curves_master_then_channel() {
        let c = Curves { master: vec![[0.0, 0.0], [1.0, 0.5]], red: vec![[0.0, 0.0], [0.5, 1.0]], ..Default::default() };
        let p = PreparedGrade::new(&Grade { layers: vec![layer(vec![Operation::Curves(c)])] });
        let y = p.apply([0.8, 0.8, 0.8]);
        assert!((y[0] - 0.8).abs() < 1e-5 && (y[1] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn hue_rotation_preserves_luma_and_chroma() {
        let h = HueCurves { hue_vs_hue: vec![[0.0, 1.0 / 3.0]], ..Default::default() };
        let p = PreparedGrade::new(&Grade { layers: vec![layer(vec![Operation::HueCurves(h)])] });
        let x = [0.7, 0.3, 0.3];
        let y = p.apply(x);
        let l = gamut::ap1_luma();
        assert!((dot(x, l) - dot(y, l)).abs() < 1e-5);
        let (a0, b0) = opponent(x);
        let (a1, b1) = opponent(y);
        assert!(((a0 * a0 + b0 * b0).sqrt() - (a1 * a1 + b1 * b1).sqrt()).abs() < 1e-5);
        assert!((hue_of(a1, b1) - 1.0 / 3.0).abs() < 1e-4, "red should rotate to green");
    }

    #[test]
    fn hue_vs_sat_minus_one_desaturates_only_that_hue() {
        let h = HueCurves { hue_vs_sat: vec![[0.0, -1.0], [0.25, 0.0], [0.5, 0.0], [0.75, 0.0]], ..Default::default() };
        let p = PreparedHueCurves {
            hue_vs_hue: Spline::periodic(&h.hue_vs_hue, 0.0),
            hue_vs_sat: Spline::periodic(&h.hue_vs_sat, 0.0),
            luma_vs_sat: open_offset_curve(&[]),
            sat_vs_sat: open_offset_curve(&[]),
            luma: gamut::ap1_luma(),
        };
        let red = p.apply([0.8, 0.2, 0.2]);
        assert!((red[0] - red[1]).abs() < 1e-5);
        let cyan = p.apply([0.2, 0.8, 0.8]);
        assert!((cyan[0] - 0.2).abs() < 1e-5);
    }

    #[test]
    fn blend_modes() {
        let e = |v: f32| acescct_encode(v);
        let close = |a: Rgb, b: Rgb| (0..3).all(|c| (a[c] - b[c]).abs() < 1e-5);
        let (base, top) = ([e(0.5), e(0.2), e(2.0)], [e(0.5), e(0.8), e(0.5)]);
        assert_eq!(blend(BlendMode::Normal, base, top), top);
        assert!(close(blend(BlendMode::Add, base, top), [e(1.0), e(1.0), e(2.5)]));
        assert!(close(blend(BlendMode::Multiply, base, top), [e(0.25), e(0.16), e(1.0)]));
        // Screen: 1 - (1-b)(1-t) at or below 1; above 1 it never darkens.
        assert!(close(blend(BlendMode::Screen, base, top), [e(0.75), e(0.84), e(2.0)]));
        assert!(close(blend(BlendMode::Lighten, base, top), [e(0.5), e(0.8), e(2.0)]));
        assert!(close(blend(BlendMode::Darken, base, top), [e(0.5), e(0.2), e(0.5)]));
        let w = gamut::ap1_luma();
        let c = blend(BlendMode::Color, base, top);
        assert!((dot(c, w) - dot(base, w)).abs() < 1e-6, "Color keeps the input's lightness");
        assert!(close([c[0] - c[1], c[1] - c[2], 0.0], [top[0] - top[1], top[1] - top[2], 0.0]), "and takes the result's colour");
        let l = blend(BlendMode::Luminosity, base, top);
        assert!((dot(l, w) - dot(top, w)).abs() < 1e-6, "Luminosity takes the result's lightness");
        assert!(close([l[0] - l[1], l[1] - l[2], 0.0], [base[0] - base[1], base[1] - base[2], 0.0]));
        // In a grade, opacity mixes the input with the blend.
        let mut layer = Layer { blend: BlendMode::Multiply, opacity: 0.5, ..Default::default() };
        layer.operations.push(Operation::Primaries(Primaries { exposure: 1.0, ..Default::default() }));
        let g = PreparedGrade::new(&Grade { layers: vec![layer] });
        let x = [e(0.5); 3];
        let top = PreparedGrade::new(&Grade { layers: vec![Layer { operations: g_ops(), ..Default::default() }] }).apply(x);
        assert!(close(g.apply(x), mix(x, blend(BlendMode::Multiply, x, top), 0.5)));
        fn g_ops() -> Vec<Operation> {
            vec![Operation::Primaries(Primaries { exposure: 1.0, ..Default::default() })]
        }
    }

    #[test]
    fn layer_opacity_mixes() {
        let mut l = layer(vec![Operation::Primaries(Primaries { offset: Wheel { rgb: [0.0; 3], master: 0.2 }, ..Default::default() })]);
        l.opacity = 0.5;
        let p = PreparedGrade::new(&Grade { layers: vec![l.clone()] });
        let y = p.apply([0.4; 3]);
        assert!((y[0] - 0.5).abs() < 1e-5);
        l.enabled = false;
        assert_identity(&Grade { layers: vec![l] }, 1e-7);
    }

    #[test]
    fn identity_lut_in_both_spaces() {
        let lut = Arc::new(Lut::bake_3d(33, "id", |c| c));
        for space in [LutSpace::Working, LutSpace::Rec709] {
            let g = Grade {
                layers: vec![layer(vec![Operation::Lut(LutOp { source: String::new(), space, lut: lut.clone() })])],
            };
            let p = PreparedGrade::new(&g);
            // Within the LUT domain (and, for Rec709, inside the gamut) the identity LUT is transparent.
            for x in [[0.42f32, 0.40, 0.38], [0.45, 0.45, 0.45], [0.35, 0.37, 0.36]] {
                let y = p.apply(x);
                for c in 0..3 {
                    assert!((y[c] - x[c]).abs() < 1e-4, "{space:?} {x:?} -> {y:?}");
                }
            }
        }
    }

    #[test]
    fn grade_serialises_round_trip() {
        let g = Grade {
            layers: vec![layer(vec![
                Operation::Primaries(Primaries { exposure: 0.5, ..Default::default() }),
                Operation::Curves(Curves::default()),
                Operation::Lut(LutOp { source: "a.cube".into(), space: LutSpace::Rec709, lut: Arc::new(Lut::bake_3d(2, "", |c| c)) }),
            ])],
        };
        let json = serde_json::to_string(&g).unwrap();
        let back: Grade = serde_json::from_str(&json).unwrap();
        assert_eq!(g, back);
        // Missing fields fall back to defaults.
        let partial: Grade = serde_json::from_str(r#"{"layers":[{"operations":[{"type":"primaries","exposure":1.0}]}]}"#).unwrap();
        match &partial.layers[0].operations[0] {
            Operation::Primaries(p) => assert_eq!(p.saturation, 1.0),
            _ => panic!(),
        }
        assert!(partial.layers[0].enabled);
    }
}
