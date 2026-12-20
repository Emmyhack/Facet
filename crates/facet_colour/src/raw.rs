//! Camera RAW colour: LibRaw demosaics once with the as shot white balance
//! into linear camera RGB; white balance changes and the camera matrix then
//! form the input stage, so white balance stays nondestructive and runs on
//! the GPU like any other input transform.

use crate::InputStage;
use facet_core::cpu::{planckian_xy, scene_white};
use facet_core::gamut::{self, AP1, REC709};
use facet_core::math::{Mat3, Rgb};
use facet_core::transfer::TransferFn;
use serde::{Deserialize, Serialize};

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
    pub fn input_stage(&self, wb: &WhiteBalance) -> InputStage {
        let cam = norm_g(f64v(self.cam_mul));
        let m = self.multipliers(wb);
        let ratio = Mat3::from_diag([m[0] / cam[0], 1.0, m[2] / cam[2]]);
        let gain = Mat3::from_diag([2f64.powf(self.baseline_ev as f64); 3]);
        let to_ap1 = gamut::conversion(&REC709, &AP1).mul(&self.rgb_cam()).mul(&ratio).mul(&gain);
        InputStage { curve: TransferFn::Linear, to_ap1: to_ap1.to_f32(), table: None }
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
    fn baseline_exposure_scales_the_input() {
        let plain = camera().input_stage(&WhiteBalance::AsShot);
        let bright = RawColour { baseline_ev: 1.5, ..camera() }.input_stage(&WhiteBalance::AsShot);
        for i in 0..3 {
            for j in 0..3 {
                assert!((bright.to_ap1.0[i][j] - plain.to_ap1.0[i][j] * 2f32.powf(1.5)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn as_shot_is_identity_ratio_and_daylight_matches_pre_mul() {
        let c = camera();
        let s = c.input_stage(&WhiteBalance::AsShot);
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
        let s = c.input_stage(&WhiteBalance::Custom { mul });
        // After the input stage the sample is neutral in sRGB (and AP1) terms.
        let lin = s.linear(sample);
        let srgb = gamut::conversion(&AP1, &REC709).to_f32().apply(lin);
        assert!((srgb[0] - srgb[1]).abs() < 1e-4 && (srgb[2] - srgb[1]).abs() < 1e-4, "{srgb:?}");
        // Kelvin estimate is in range.
        let k = c.as_shot_kelvin();
        assert!((2000.0..=12000.0).contains(&k));
    }
}
