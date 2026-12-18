//! Skin tone engine, CPU reference: OKLab conversion from the working space,
//! the automatic skin matte, Skin Fidelity controls and Skin Protect.
//! Mirrored by `op_skin` and `op_skin_protect` in grade.wgsl.
//!
//! The matte comes from vectorscope region analysis: a soft window in OKLCh
//! around the skin tone line, wide enough for the Monk Skin Tone scale under
//! daylight, tungsten, LED, mixed and low light.
// TODO(v0.3): combine with an on device ONNX skin segmentation model (via ort)
// once a model with a suitable licence is chosen; colour alone cannot tell
// skin from a warm wall of the same colour.

use crate::gamut::{self, AP1};
use crate::grade::SkinFidelity;
use crate::mask::soft_step;
use crate::math::{Mat3, Rgb, M3};
use crate::pyramid::PixelEnv;
use crate::transfer::{acescct_decode, acescct_encode, spow};

/// OKLab's LMS to Lab matrix (Ottosson 2020).
pub const LMS_TO_LAB: [[f32; 3]; 3] = [
    [0.210_454_26, 0.793_617_8, -0.004_072_047],
    [1.977_998_5, -2.428_592_2, 0.450_593_7],
    [0.025_904_037, 0.782_771_77, -0.808_675_77],
];
/// Its inverse.
pub const LAB_TO_LMS: [[f32; 3]; 3] = [
    [1.0, 0.396_337_78, 0.215_803_76],
    [1.0, -0.105_561_346, -0.063_854_17],
    [1.0, -0.089_484_18, -1.291_485_5],
];

/// Skin window in OKLCh: hue centre and half width (degrees), hue softness,
/// chroma floor (soft from 0.004 to 0.010) and ceiling, lightness floor.
pub const HUE_CENTRE: f32 = 68.0;
pub const HUE_HALF_WIDTH: f32 = 34.0;
pub const HUE_SOFT: f32 = 16.0;
pub const CHROMA_LO: [f32; 2] = [0.0015, 0.004];
pub const CHROMA_HI: [f32; 2] = [0.17, 0.25];
pub const LIGHT_LO: [f32; 2] = [0.01, 0.04];
/// Raw matte values at or above this count as fully skin.
pub const MATTE_CLEAN: f32 = 0.7;
/// Below this lightness the chroma floor scales down with lightness.
pub const DARK_L: f32 = 0.3;
/// The matte reads the colour without the source's fine detail (noise,
/// pores): radius in pixels at 1080 lines, like the qualifier's denoise.
pub const DENOISE_PX: f32 = 8.0;
/// Warmth pulls the hue toward these (degrees): golden for +, rosy for -.
pub const WARM_TARGET: f32 = 78.0;
pub const ROSY_TARGET: f32 = 38.0;

/// Maximum hue turn of Warmth (degrees), chroma gain of Richness,
/// lightness change of Lift, and the Anti ash shadow chroma gain and floor.
pub const WARMTH_DEGREES: f32 = 12.0;
pub const RICHNESS_GAIN: f32 = 0.5;
pub const LIFT_AMOUNT: f32 = 0.06;
pub const ASH_GAIN: f32 = 0.8;
pub const ASH_FLOOR: f32 = 0.012;

/// Linear AP1 to OKLab's LMS (through XYZ, ACES white adapted to D65) and back.
pub fn ok_matrices() -> (M3, M3) {
    let m1 = Mat3([
        [0.818_933_010_1, 0.361_866_742_4, -0.128_859_713_7],
        [0.032_984_543_6, 0.929_311_871_5, 0.036_145_638_7],
        [0.048_200_301_8, 0.264_366_269_1, 0.633_851_707_0],
    ]);
    let to = m1.mul(&gamut::bradford(gamut::ACES_WHITE, gamut::D65)).mul(&gamut::rgb_to_xyz(&AP1));
    (to.to_f32(), to.inverse().to_f32())
}

fn rows(m: &[[f32; 3]; 3], v: Rgb) -> Rgb {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// ACEScct to OKLab.
pub fn cct_to_lab(x: Rgb, to_lms: &M3) -> Rgb {
    let lin = [acescct_decode(x[0]), acescct_decode(x[1]), acescct_decode(x[2])];
    let lms = to_lms.apply(lin);
    rows(&LMS_TO_LAB, [spow(lms[0], 1.0 / 3.0), spow(lms[1], 1.0 / 3.0), spow(lms[2], 1.0 / 3.0)])
}

/// OKLab to ACEScct.
pub fn lab_to_cct(lab: Rgb, from_lms: &M3) -> Rgb {
    let l = rows(&LAB_TO_LMS, lab);
    let lin = from_lms.apply([l[0] * l[0] * l[0], l[1] * l[1] * l[1], l[2] * l[2] * l[2]]);
    [acescct_encode(lin[0]), acescct_encode(lin[1]), acescct_encode(lin[2])]
}

/// The colour the matte reads: the layer input minus the source's fine detail.
pub fn denoised(x: Rgb, env: &PixelEnv) -> Rgb {
    let b = env.blur(DENOISE_PX * env.height as f32 / 1080.0);
    let s = env.src;
    [x[0] - (s[0] - b[0]), x[1] - (s[1] - b[1]), x[2] - (s[2] - b[2])]
}

/// Signed angle from `from` to `to`, degrees in -180..180.
fn hue_delta(from: f32, to: f32) -> f32 {
    let mut d = to - from;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

/// Skin likelihood (0..1) of an OKLab colour.
pub fn matte(lab: Rgb) -> f32 {
    let c = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
    let h = lab[2].atan2(lab[1]).to_degrees();
    // Angular distance from the centre, 0..180.
    let mut d = (h - HUE_CENTRE).abs();
    if d > 180.0 {
        d = 360.0 - d;
    }
    let mh = 1.0 - soft_step(HUE_HALF_WIDTH, HUE_HALF_WIDTH + HUE_SOFT, d);
    // Chroma shrinks with lightness in the dark, so the floor does too.
    let k = (lab[0] / DARK_L).clamp(0.1, 1.0);
    let mc = soft_step(CHROMA_LO[0] * k, CHROMA_LO[1] * k, c) * (1.0 - soft_step(CHROMA_HI[0], CHROMA_HI[1], c));
    let ml = soft_step(LIGHT_LO[0], LIGHT_LO[1], lab[0]);
    // Clean the key: mostly skin becomes fully skin, faint keys fade out.
    soft_step(0.0, MATTE_CLEAN, mh * mc * ml)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedSkin {
    /// richness, warmth, lift, anti ash (each clamped to its range).
    pub p: [f32; 4],
    pub to_lms: M3,
    pub from_lms: M3,
}

impl PreparedSkin {
    pub fn new(s: &SkinFidelity) -> Self {
        let (to_lms, from_lms) = ok_matrices();
        let k = |v: f32| v.clamp(-1.0, 1.0);
        PreparedSkin { p: [k(s.richness), k(s.warmth), k(s.lift), s.anti_ash.clamp(0.0, 1.0)], to_lms, from_lms }
    }

    pub fn apply(&self, x: Rgb, env: &PixelEnv) -> Rgb {
        let m = matte(cct_to_lab(denoised(x, env), &self.to_lms));
        if m == 0.0 {
            return x;
        }
        let lab = cct_to_lab(x, &self.to_lms);
        let p = &self.p;
        let (mut l, mut a, mut b) = (lab[0], lab[1], lab[2]);
        // Anti ash: chroma lost in the shadows of skin comes back, with a
        // small floor toward the skin hue so grey-blue shadows warm up.
        let shadow = 1.0 - soft_step(0.15, 0.55, l);
        let ash = p[3] * m * shadow;
        let g = 1.0 + ASH_GAIN * ash;
        let (hs, hc) = HUE_CENTRE.to_radians().sin_cos();
        a = a * g + ASH_FLOOR * ash * hc;
        b = b * g + ASH_FLOOR * ash * hs;
        // Richness scales chroma; warmth turns the hue toward golden (+) or
        // rosy (-), never past the target, so skin cannot be pushed green.
        let gain = (1.0 + RICHNESS_GAIN * p[0] * m).max(0.0);
        let target = if p[1] >= 0.0 { WARM_TARGET } else { ROSY_TARGET };
        let d = hue_delta(lab[2].atan2(lab[1]).to_degrees(), target).clamp(-WARMTH_DEGREES, WARMTH_DEGREES);
        let (s, c) = (d * p[1].abs() * m).to_radians().sin_cos();
        let (a2, b2) = ((a * c - b * s) * gain, (a * s + b * c) * gain);
        a = a2;
        b = b2;
        l += LIFT_AMOUNT * p[2] * m;
        lab_to_cct([l, a, b], &self.from_lms)
    }
}

/// Skin Protect for one layer: skin keeps the hue and chroma it had at the
/// layer input while the layer's lightness change still applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedProtect {
    pub strength: f32,
    pub to_lms: M3,
    pub from_lms: M3,
}

impl PreparedProtect {
    pub fn new(strength: f32) -> Self {
        let (to_lms, from_lms) = ok_matrices();
        PreparedProtect { strength: strength.clamp(0.0, 1.0), to_lms, from_lms }
    }

    /// `y` is the layer's result, `x` its input.
    pub fn apply(&self, y: Rgb, x: Rgb, env: &PixelEnv) -> Rgb {
        let t = self.strength * matte(cct_to_lab(denoised(x, env), &self.to_lms));
        if t == 0.0 {
            return y;
        }
        let lx = cct_to_lab(x, &self.to_lms);
        let ly = cct_to_lab(y, &self.to_lms);
        let mixed = [ly[0], ly[1] + (lx[1] - ly[1]) * t, ly[2] + (lx[2] - ly[2]) * t];
        lab_to_cct(mixed, &self.from_lms)
    }
}

/// The skin matte of an ACEScct pixel (for the matte view and analysis).
pub fn matte_cct(x: Rgb) -> f32 {
    let (to, _) = ok_matrices();
    matte(cct_to_lab(x, &to))
}

/// OKLCh lightness, chroma and hue (degrees, 0..360) of an ACEScct pixel.
pub fn lch_cct(x: Rgb) -> [f32; 3] {
    let (to, _) = ok_matrices();
    let lab = cct_to_lab(x, &to);
    let h = lab[2].atan2(lab[1]).to_degrees();
    [lab[0], (lab[1] * lab[1] + lab[2] * lab[2]).sqrt(), if h < 0.0 { h + 360.0 } else { h }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grade::SkinFidelity;

    fn cct(lin: Rgb) -> Rgb {
        lin.map(acescct_encode)
    }

    #[test]
    fn oklab_white_is_neutral_and_round_trips() {
        let (to, from) = ok_matrices();
        let w = cct_to_lab(cct([1.0, 1.0, 1.0]), &to);
        assert!((w[0] - 1.0).abs() < 2e-3 && w[1].abs() < 1e-3 && w[2].abs() < 1e-3, "{w:?}");
        let g = cct_to_lab(cct([0.18, 0.18, 0.18]), &to);
        assert!(g[1].abs() < 1e-3 && g[2].abs() < 1e-3, "{g:?}");
        for x in [[0.3, 0.5, 0.2], [0.05, 0.4, 0.6], [0.6, 0.45, 0.4]] {
            let back = lab_to_cct(cct_to_lab(x, &to), &from);
            for c in 0..3 {
                assert!((back[c] - x[c]).abs() < 2e-5, "{x:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn matte_keys_skin_not_greys_or_greens() {
        let (to, _) = ok_matrices();
        // Linear AP1 colours: a mid skin tone, a deep one, neutral grey, foliage, sky.
        let skin = cct_to_lab(cct([0.35, 0.22, 0.14]), &to);
        let deep = cct_to_lab(cct([0.045, 0.03, 0.022]), &to);
        assert!(matte(skin) > 0.99, "{}", matte(skin));
        assert!(matte(deep) > 0.99, "{}", matte(deep));
        assert_eq!(matte(cct_to_lab(cct([0.18, 0.18, 0.18]), &to)), 0.0);
        assert_eq!(matte(cct_to_lab(cct([0.08, 0.2, 0.05]), &to)), 0.0);
        assert_eq!(matte(cct_to_lab(cct([0.1, 0.2, 0.45]), &to)), 0.0);
    }

    #[test]
    fn fidelity_is_neutral_at_defaults_and_leaves_non_skin_alone() {
        let neutral = PreparedSkin::new(&SkinFidelity::default());
        let strong = PreparedSkin::new(&SkinFidelity { richness: 1.0, warmth: 1.0, lift: 1.0, anti_ash: 1.0 });
        for x in [cct([0.35, 0.22, 0.14]), cct([0.1, 0.2, 0.45]), cct([0.18, 0.18, 0.18])] {
            let y = neutral.apply(x, &PixelEnv::point(x));
            for c in 0..3 {
                assert!((y[c] - x[c]).abs() < 2e-5, "{x:?} -> {y:?}");
            }
        }
        // Sky and grey untouched by strong settings; skin changes.
        assert_eq!(strong.apply(cct([0.1, 0.2, 0.45]), &PixelEnv::point(cct([0.1, 0.2, 0.45]))), cct([0.1, 0.2, 0.45]));
        assert_eq!(strong.apply(cct([0.18, 0.18, 0.18]), &PixelEnv::point(cct([0.18, 0.18, 0.18]))), cct([0.18, 0.18, 0.18]));
        let s = cct([0.35, 0.22, 0.14]);
        let (a, b) = (lch_cct(s), lch_cct(strong.apply(s, &PixelEnv::point(s))));
        assert!(b[0] > a[0] && b[1] > a[1] && b[2] > a[2], "{a:?} -> {b:?}");
    }

    #[test]
    fn protect_keeps_skin_hue_and_chroma() {
        let p = PreparedProtect::new(1.0);
        let x = cct([0.35, 0.22, 0.14]);
        // A teal push and a brightening.
        let y = [x[0] - 0.05, x[1] + 0.02, x[2] + 0.06];
        let out = p.apply(y, x, &PixelEnv::point(x));
        let (a, b, c) = (lch_cct(x), lch_cct(y), lch_cct(out));
        assert!((c[2] - a[2]).abs() < 0.01 && (c[1] - a[1]).abs() < 1e-4, "{a:?} {b:?} -> {c:?}");
        assert!((c[0] - b[0]).abs() < 1e-4, "lightness follows the grade");
        // Strength 0 is a no-op, and non skin is untouched.
        assert_eq!(PreparedProtect::new(0.0).apply(y, x, &PixelEnv::point(x)), y);
        let sky = cct([0.1, 0.2, 0.45]);
        assert_eq!(p.apply([0.2, 0.3, 0.4], sky, &PixelEnv::point(sky)), [0.2, 0.3, 0.4]);
    }
}
