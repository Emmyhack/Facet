//! Camera RAW colour: LibRaw demosaics once with the as shot white balance
//! into linear camera RGB; white balance changes and the camera matrix then
//! form the input stage, so white balance stays nondestructive and runs on
//! the GPU like any other input transform.

use crate::InputStage;
use facet_core::cpu::{planckian_xy, scene_white};
use facet_core::gamut::{self, AP1, REC709};
use facet_core::math::{Mat3, Rgb};
use facet_core::transfer::{SampledCurves, TransferFn};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// How a RAW file is rendered before grading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawLook {
    /// As photo editors open RAW: about a stop brighter, with highlights
    /// rolled off smoothly into white instead of clipping.
    #[default]
    Photographic,
    /// Scene linear as the sensor recorded it (only the DNG baseline
    /// exposure applied): the neutral starting point for grading.
    Neutral,
}

impl RawLook {
    pub const ALL: [RawLook; 2] = [RawLook::Photographic, RawLook::Neutral];

    pub fn label(self) -> &'static str {
        match self {
            RawLook::Photographic => "Photographic",
            RawLook::Neutral => "Neutral (scene linear)",
        }
    }
}

/// Exposure the photographic look adds, in stops. Cameras place mid grey
/// about three stops below sensor white to keep highlight headroom; photo
/// editors lift it back by about this much.
pub const PHOTOGRAPHIC_EV: f64 = 1.0;

/// The photographic tone curve: slope `g` at black (an exposure of log2 g
/// stops for shadows and mid tones), rolling off so that sensor white (1)
/// stays at 1. Monotonic for any g > 0.
pub fn photographic_curve(y: f64, g: f64) -> f64 {
    g * y / (1.0 + (g - 1.0) * y)
}

/// What LibRaw reports about a camera's colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawColour {
    /// As shot white balance multipliers (R, G, B).
    pub cam_mul: [f32; 3],
    /// Daylight multipliers.
    pub pre_mul: [f32; 3],
    /// White balanced camera RGB to linear sRGB (rows sum to 1).
    pub rgb_cam: [[f32; 3]; 3],
    /// Exposure the file asks for (DNG BaselineExposure), in stops.
    pub baseline_ev: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum WhiteBalance {
    #[default]
    AsShot,
    Daylight,
    Cloudy,
    Shade,
    Tungsten,
    Fluorescent,
    Flash,
    /// Kelvin and tint (CIE 1960 v shift, as in Primaries).
    Temperature {
        kelvin: f32,
        tint: f32,
    },
    /// Explicit multipliers (the eyedropper sets these).
    Custom {
        mul: [f32; 3],
    },
}

impl WhiteBalance {
    pub const PRESETS: [(WhiteBalance, &'static str); 7] = [
        (WhiteBalance::AsShot, "As shot"),
        (WhiteBalance::Daylight, "Daylight"),
        (WhiteBalance::Cloudy, "Cloudy"),
        (WhiteBalance::Shade, "Shade"),
        (WhiteBalance::Tungsten, "Tungsten"),
        (WhiteBalance::Fluorescent, "Fluorescent"),
        (WhiteBalance::Flash, "Flash"),
    ];

    pub fn label(&self) -> &'static str {
        match self {
            WhiteBalance::Temperature { .. } => "Temperature",
            WhiteBalance::Custom { .. } => "Custom",
            wb => Self::PRESETS.iter().find(|p| p.0 == *wb).map(|p| p.1).unwrap_or("As shot"),
        }
    }

    /// Kelvin and tint of a preset (None for as shot and custom).
    pub fn kelvin(&self) -> Option<(f32, f32)> {
        Some(match *self {
            WhiteBalance::Daylight => (5500.0, 0.0),
            WhiteBalance::Cloudy => (6500.0, 0.0),
            WhiteBalance::Shade => (7500.0, 0.0),
            WhiteBalance::Tungsten => (2850.0, 0.0),
            WhiteBalance::Fluorescent => (3800.0, 21.0),
            WhiteBalance::Flash => (5500.0, 0.0),
            WhiteBalance::Temperature { kelvin, tint } => (kelvin, tint),
            _ => return None,
        })
    }
}

fn norm_g(m: [f64; 3]) -> [f64; 3] {
    let g = if m[1].abs() > 1e-12 { m[1] } else { 1.0 };
    [m[0] / g, 1.0, m[2] / g]
}

fn f64v(v: [f32; 3]) -> [f64; 3] {
    v.map(|x| x as f64)
}

impl RawColour {
    fn rgb_cam(&self) -> Mat3 {
        Mat3(self.rgb_cam.map(|r| r.map(|x| x as f64)))
    }

    /// Green normalised multipliers that make a neutral under the light of
    /// chromaticity `xy` render neutral.
    fn multipliers_for(&self, xy: (f64, f64)) -> [f64; 3] {
        let xyz = gamut::xy_to_xyz(xy);
        let srgb = gamut::rgb_to_xyz(&REC709).inverse().apply(xyz);
        // rgb_cam expects pre_mul balanced camera RGB.
        let cam = self.rgb_cam().inverse().apply(srgb);
        let pre = norm_g(f64v(self.pre_mul));
        norm_g([pre[0] / cam[0], pre[1] / cam[1], pre[2] / cam[2]])
    }

    pub fn multipliers(&self, wb: &WhiteBalance) -> [f64; 3] {
        match wb {
            WhiteBalance::AsShot => norm_g(f64v(self.cam_mul)),
            WhiteBalance::Custom { mul } => norm_g(f64v(*mul)),
            other => {
                let (k, tint) = other.kelvin().unwrap_or((6500.0, 0.0));
                self.multipliers_for(scene_white(k as f64, tint as f64))
            }
        }
    }

    /// Multipliers that make `decoded` (a pixel of the LibRaw output, white
    /// balanced as shot) neutral: the white balance eyedropper.
    pub fn multipliers_from_sample(&self, decoded: Rgb) -> [f32; 3] {
        let cam = norm_g(f64v(self.cam_mul));
        let d = f64v(decoded).map(|v| v.max(1e-6));
        // raw = decoded / cam_mul; neutral when mul * raw is equal: mul = cam_mul / decoded.
        norm_g([cam[0] / d[0], cam[1] / d[1], cam[2] / d[2]]).map(|v| v as f32)
    }

    /// Approximate Kelvin of the as shot white balance (for display).
    pub fn as_shot_kelvin(&self) -> f32 {
        let target = norm_g(f64v(self.cam_mul));
        let err = |k: f64| {
            let m = self.multipliers_for(planckian_xy(k));
            (m[0] / target[0]).ln().powi(2) + (m[2] / target[2]).ln().powi(2)
        };
        let mut best = (f64::MAX, 5000.0);
        let mut k = 2000.0;
        while k <= 12000.0 {
            let e = err(k);
            if e < best.0 {
                best = (e, k);
            }
            k += 50.0;
        }
        best.1 as f32
    }

    /// The input stage for LibRaw's output (16 bit full range, linear camera
    /// RGB balanced as shot) rendered with white balance `wb`.
    // TODO: highlights clipped as shot take a tint when the white balance moves
    // far from it; desaturate clipped pixels like the highlight modes do.
    pub fn input_stage(&self, wb: &WhiteBalance, look: RawLook) -> InputStage {
        let cam = norm_g(f64v(self.cam_mul));
        let m = self.multipliers(wb);
        let ratio = [m[0] / cam[0], 1.0, m[2] / cam[2]];
        let to_rec709 = gamut::conversion(&REC709, &AP1).mul(&self.rgb_cam());
        match look {
            RawLook::Neutral => {
                let gain = 2f64.powf(self.baseline_ev as f64);
                let to_ap1 = to_rec709.mul(&Mat3::from_diag(ratio.map(|r| r * gain)));
                InputStage { curve: TransferFn::Linear, to_ap1: to_ap1.to_f32(), table: None }
            }
            RawLook::Photographic => {
                // The white balance is in the per channel curves, before the
                // shoulder, so neutrals stay neutral under any white balance.
                let g = 2f64.powf(PHOTOGRAPHIC_EV + self.baseline_ev as f64);
                let table = SampledCurves::from_fn(1024, |c, x| photographic_curve(ratio[c] * x as f64, g) as f32);
                InputStage { curve: TransferFn::Linear, to_ap1: to_rec709.to_f32(), table: Some(Arc::new(table)) }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plausible camera: rgb_cam with rows summing to 1, daylight multipliers.
    fn camera() -> RawColour {
        RawColour { cam_mul: [2.1, 1.0, 1.6], pre_mul: [2.0, 1.0, 1.5], rgb_cam: [[1.70, -0.55, -0.15], [-0.20, 1.45, -0.25], [0.02, -0.52, 1.50]], baseline_ev: 0.0 }
    }

    #[test]
    fn photographic_lifts_mid_grey_a_stop_and_keeps_white() {
        let g = 2f64.powf(PHOTOGRAPHIC_EV);
        assert!((photographic_curve(1.0, g) - 1.0).abs() < 1e-12);
        assert_eq!(photographic_curve(0.0, g), 0.0);
        // A camera's mid grey (about 9 % of sensor white) gains most of a stop.
        let lift = (photographic_curve(0.09, g) / 0.09).log2();
        assert!((0.8..=1.0).contains(&lift), "{lift}");
        // Monotonic, and the shoulder flattens towards white.
        let mut last = 0.0;
        for i in 1..=1000 {
            let v = photographic_curve(i as f64 / 1000.0, g);
            assert!(v > last);
            last = v;
        }
        assert!(photographic_curve(1.0, g) - photographic_curve(0.9, g) < 0.1 * 1.0 / g * 1.5);
    }

    #[test]
    fn photographic_keeps_neutrals_neutral_under_any_white_balance() {
        let c = camera();
        for wb in [WhiteBalance::AsShot, WhiteBalance::Custom { mul: [1.6, 1.0, 2.2] }] {
            let m = c.multipliers(&wb);
            let cam = norm_g(f64v(c.cam_mul));
            let s = c.input_stage(&wb, RawLook::Photographic);
            // A grey under the chosen white balance, in the as-shot balanced
            // camera RGB LibRaw delivers.
            for level in [0.02f32, 0.09, 0.5, 0.95] {
                let px = [level * (cam[0] / m[0]) as f32, level, level * (cam[2] / m[2]) as f32];
                if px.iter().any(|v| *v > 1.0) {
                    continue; // past sensor white: LibRaw clips it
                }
                let ap1 = s.linear(px);
                let spread = ap1.iter().cloned().fold(f32::MIN, f32::max) - ap1.iter().cloned().fold(f32::MAX, f32::min);
                assert!(spread < 2e-3 * ap1[1].max(1e-3) + 1e-5, "{wb:?} {level}: {ap1:?}");
            }
        }
    }

    #[test]
    fn photographic_folds_in_the_dng_baseline() {
        let plain = camera().input_stage(&WhiteBalance::AsShot, RawLook::Photographic);
        let darker = RawColour { baseline_ev: -1.0, ..camera() }.input_stage(&WhiteBalance::AsShot, RawLook::Photographic);
        let (a, b) = (plain.linear([0.05; 3])[1], darker.linear([0.05; 3])[1]);
        assert!(b < a * 0.8, "{a} {b}");
    }

    #[test]
    fn baseline_exposure_scales_the_input() {
        let plain = camera().input_stage(&WhiteBalance::AsShot, RawLook::Neutral);
        let bright = RawColour { baseline_ev: 1.5, ..camera() }.input_stage(&WhiteBalance::AsShot, RawLook::Neutral);
        for i in 0..3 {
            for j in 0..3 {
                assert!((bright.to_ap1.0[i][j] - plain.to_ap1.0[i][j] * 2f32.powf(1.5)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn as_shot_is_identity_ratio_and_daylight_matches_pre_mul() {
        let c = camera();
        let s = c.input_stage(&WhiteBalance::AsShot, RawLook::Neutral);
        let expected = gamut::conversion(&REC709, &AP1).mul(&c.rgb_cam()).to_f32();
        for i in 0..3 {
            for j in 0..3 {
                assert!((s.to_ap1.0[i][j] - expected.0[i][j]).abs() < 1e-6);
            }
        }
        // sRGB's own white (D65) gives the daylight multipliers.
        let m = c.multipliers_for(REC709.w);
        assert!((m[0] - 2.0).abs() < 1e-3 && (m[2] - 1.5).abs() < 1e-3, "{m:?}");
        // Warmer light needs more blue gain.
        let t = c.multipliers(&WhiteBalance::Tungsten);
        let d = c.multipliers(&WhiteBalance::Daylight);
        assert!(t[2] > d[2] && t[0] < d[0]);
    }

    #[test]
    fn eyedropper_neutralises_the_sample() {
        let c = camera();
        // A grey card lit warm: in decoded (as shot) values it is orange.
        let sample = [0.5, 0.4, 0.25];
        let mul = c.multipliers_from_sample(sample);
        let s = c.input_stage(&WhiteBalance::Custom { mul }, RawLook::Neutral);
        // After the input stage the sample is neutral in sRGB (and AP1) terms.
        let lin = s.linear(sample);
        let srgb = gamut::conversion(&AP1, &REC709).to_f32().apply(lin);
        assert!((srgb[0] - srgb[1]).abs() < 1e-4 && (srgb[2] - srgb[1]).abs() < 1e-4, "{srgb:?}");
        // Kelvin estimate is in range.
        let k = c.as_shot_kelvin();
        assert!((2000.0..=12000.0).contains(&k));
    }
}
