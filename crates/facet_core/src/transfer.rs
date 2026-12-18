//! Transfer functions (OETF / EOTF and camera log curves).
//!
//! Every function is written in f32 using only the portable `fmath::log2`,
//! `fmath::exp2`, `fmath::pow` and basic arithmetic, so the WGSL versions in facet_gpu are line-for-line
//! equivalent. `log10` and `ln` are expressed through `log2` on purpose.
//!
//! Signal convention: decoded video arrives "legal normalised", meaning 0.0 is
//! video black (10 bit code 64) and 1.0 is video white (code 940). Curves that
//! their manufacturers define in terms of 10 bit code values (S-Log3, V-Log,
//! LogC3, LogC4) convert the signal to code value / 1023 first; see
//! [`TransferFn::uses_code_values`].

use crate::fmath as fm;
use serde::{Deserialize, Serialize};

const LOG2_10: f32 = std::f32::consts::LOG2_10;
const LOG10_2: f32 = std::f32::consts::LOG10_2;
const LN_2: f32 = std::f32::consts::LN_2;
const LOG2_E: f32 = std::f32::consts::LOG2_E;

#[inline]
fn log10(x: f32) -> f32 {
    fm::log2(x) * LOG10_2
}
#[inline]
fn pow10(x: f32) -> f32 {
    fm::exp2(x * LOG2_10)
}
#[inline]
fn ln(x: f32) -> f32 {
    fm::log2(x) * LN_2
}
#[inline]
fn exp(x: f32) -> f32 {
    fm::exp2(x * LOG2_E)
}
/// Sign-preserving power, so negative values round trip.
#[inline]
pub fn spow(x: f32, p: f32) -> f32 {
    if x < 0.0 {
        -fm::pow(-x, p)
    } else {
        fm::pow(x, p)
    }
}

/// Legal-normalised signal to 10 bit code value / 1023.
#[inline]
pub fn signal_to_cv(s: f32) -> f32 {
    (s * 876.0 + 64.0) / 1023.0
}
/// 10 bit code value / 1023 to legal-normalised signal.
#[inline]
pub fn cv_to_signal(cv: f32) -> f32 {
    (cv * 1023.0 - 64.0) / 876.0
}

/// A transfer function. The numeric ids are shared with the WGSL shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum TransferFn {
    Linear = 0,
    /// BT.1886 display, pure power 2.4 (zero black level).
    Gamma24 = 1,
    /// IEC 61966-2-1 piecewise sRGB.
    Srgb = 2,
    SLog3 = 3,
    VLog = 4,
    CanonLog3 = 5,
    LogC3 = 6,
    LogC4 = 7,
    BmdFilmGen5 = 8,
    AppleLog = 9,
    AcesCct = 10,
    // 11 is the GPU's sampled-table input curve.
    /// SMPTE ST 2084 (PQ). Linear 1.0 is HDR reference white, [`REFERENCE_WHITE_NITS`].
    Pq = 12,
    /// ARIB STD-B67 / BT.2100 HLG. Linear 1.0 is reference white, at 75% signal.
    Hlg = 13,
}

impl TransferFn {
    pub fn id(self) -> u32 {
        self as u32
    }

    /// True when the manufacturer defines the curve on 10 bit code values,
    /// so the legal-normalised signal must be converted to CV/1023 first.
    // TODO(v0.2): per clip "data levels" override for full range sources.
    pub fn uses_code_values(self) -> bool {
        matches!(self, TransferFn::SLog3 | TransferFn::VLog | TransferFn::LogC3 | TransferFn::LogC4)
    }

    /// Encoded value to linear.
    pub fn decode(self, x: f32) -> f32 {
        match self {
            TransferFn::Linear => x,
            TransferFn::Gamma24 => spow(x, 2.4),
            TransferFn::Srgb => srgb_decode(x),
            TransferFn::SLog3 => slog3_decode(x),
            TransferFn::VLog => vlog_decode(x),
            TransferFn::CanonLog3 => clog3_decode(x),
            TransferFn::LogC3 => logc3_decode(x),
            TransferFn::LogC4 => logc4_decode(x),
            TransferFn::BmdFilmGen5 => bmd_gen5_decode(x),
            TransferFn::AppleLog => apple_log_decode(x),
            TransferFn::AcesCct => acescct_decode(x),
            TransferFn::Pq => pq_decode(x),
            TransferFn::Hlg => hlg_decode(x),
        }
    }

    /// Linear to encoded value.
    pub fn encode(self, x: f32) -> f32 {
        match self {
            TransferFn::Linear => x,
            TransferFn::Gamma24 => spow(x, 1.0 / 2.4),
            TransferFn::Srgb => srgb_encode(x),
            TransferFn::SLog3 => slog3_encode(x),
            TransferFn::VLog => vlog_encode(x),
            TransferFn::CanonLog3 => clog3_encode(x),
            TransferFn::LogC3 => logc3_encode(x),
            TransferFn::LogC4 => logc4_encode(x),
            TransferFn::BmdFilmGen5 => bmd_gen5_encode(x),
            TransferFn::AppleLog => apple_log_encode(x),
            TransferFn::AcesCct => acescct_encode(x),
            TransferFn::Pq => pq_encode(x),
            TransferFn::Hlg => hlg_encode(x),
        }
    }

    /// Legal-normalised signal to linear, applying the code value mapping when needed.
    pub fn signal_to_linear(self, s: f32) -> f32 {
        if self.uses_code_values() {
            self.decode(signal_to_cv(s))
        } else {
            self.decode(s)
        }
    }

    /// Linear to legal-normalised signal.
    pub fn linear_to_signal(self, x: f32) -> f32 {
        if self.uses_code_values() {
            cv_to_signal(self.encode(x))
        } else {
            self.encode(x)
        }
    }
}

// ---- sRGB ---------------------------------------------------------------

pub fn srgb_decode(x: f32) -> f32 {
    let a = x.abs();
    let y = if a <= 0.040_45 { a / 12.92 } else { fm::pow((a + 0.055) / 1.055, 2.4) };
    y.copysign(x)
}

pub fn srgb_encode(x: f32) -> f32 {
    let a = x.abs();
    let y = if a <= 0.003_130_8 { a * 12.92 } else { 1.055 * fm::pow(a, 1.0 / 2.4) - 0.055 };
    y.copysign(x)
}

// ---- ACEScct (S-2016-001) -----------------------------------------------

const CCT_A: f32 = 10.540_237_741_654_5;
const CCT_B: f32 = 0.072_905_534_195_835_5;
const CCT_X_BRK: f32 = 0.007_812_5;
const CCT_Y_BRK: f32 = 0.155_251_141_552_511;

pub fn acescct_encode(x: f32) -> f32 {
    if x <= CCT_X_BRK {
        CCT_A * x + CCT_B
    } else {
        (fm::log2(x) + 9.72) / 17.52
    }
}

pub fn acescct_decode(y: f32) -> f32 {
    if y <= CCT_Y_BRK {
        (y - CCT_B) / CCT_A
    } else {
        fm::exp2(y * 17.52 - 9.72).min(65504.0)
    }
}

// ---- Sony S-Log3 (code value / 1023) --------------------------------------

pub fn slog3_decode(x: f32) -> f32 {
    if x >= 171.210_29 / 1023.0 {
        pow10((x * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01
    } else {
        (x * 1023.0 - 95.0) * 0.011_25 / (171.210_29 - 95.0)
    }
}

pub fn slog3_encode(y: f32) -> f32 {
    if y >= 0.011_25 {
        (420.0 + log10((y + 0.01) / 0.19) * 261.5) / 1023.0
    } else {
        (y * (171.210_29 - 95.0) / 0.011_25 + 95.0) / 1023.0
    }
}

// ---- Panasonic V-Log (code value / 1023) ----------------------------------

const VLOG_B: f32 = 0.008_73;
const VLOG_C: f32 = 0.241_514;
const VLOG_D: f32 = 0.598_206;

pub fn vlog_decode(x: f32) -> f32 {
    if x < 0.181 {
        (x - 0.125) / 5.6
    } else {
        pow10((x - VLOG_D) / VLOG_C) - VLOG_B
    }
}

pub fn vlog_encode(y: f32) -> f32 {
    if y < 0.01 {
        5.6 * y + 0.125
    } else {
        VLOG_C * log10(y + VLOG_B) + VLOG_D
    }
}

// ---- Canon Log 3 (v1.2, IRE signal, scene reflection) ---------------------

pub fn clog3_decode(x: f32) -> f32 {
    let y = if x < 0.097_465_473 {
        -(pow10((0.127_839_01 - x) / 0.367_268_45) - 1.0) / 14.983_25
    } else if x <= 0.152_778_91 {
        (x - 0.125_122_19) / 1.975_479_8
    } else {
        (pow10((x - 0.122_405_37) / 0.367_268_45) - 1.0) / 14.983_25
    };
    y * 0.9
}

pub fn clog3_encode(y: f32) -> f32 {
    let x = y / 0.9;
    if x < -0.014 {
        -0.367_268_45 * log10(-x * 14.983_25 + 1.0) + 0.127_839_01
    } else if x <= 0.014 {
        1.975_479_8 * x + 0.125_122_19
    } else {
        0.367_268_45 * log10(x * 14.983_25 + 1.0) + 0.122_405_37
    }
}

// ---- ARRI LogC3 (EI 800, code value / 1023) ------------------------------

const LC3_CUT: f32 = 0.010_591;
const LC3_A: f32 = 5.555_556;
const LC3_B: f32 = 0.052_272;
const LC3_C: f32 = 0.247_190;
const LC3_D: f32 = 0.385_537;
const LC3_E: f32 = 5.367_655;
const LC3_F: f32 = 0.092_809;

pub fn logc3_decode(x: f32) -> f32 {
    if x > LC3_E * LC3_CUT + LC3_F {
        (pow10((x - LC3_D) / LC3_C) - LC3_B) / LC3_A
    } else {
        (x - LC3_F) / LC3_E
    }
}

pub fn logc3_encode(y: f32) -> f32 {
    if y > LC3_CUT {
        LC3_C * log10(LC3_A * y + LC3_B) + LC3_D
    } else {
        LC3_E * y + LC3_F
    }
}

// ---- ARRI LogC4 (code value / 1023) --------------------------------------

// a = (2^18 - 16) / 117.45, b = (1023 - 95) / 1023, c = 95 / 1023
// s = (7 ln2 2^(7 - 14c/b)) / (a b), t = (2^(14(-c/b) + 6) - 64) / a
const LC4_A: f32 = 2_231.826_3;
const LC4_B: f32 = 0.907_135_9;
const LC4_C: f32 = 0.092_864_125;
const LC4_S: f32 = 0.113_597_24;
const LC4_T: f32 = -0.018_056_77;

pub fn logc4_decode(x: f32) -> f32 {
    if x >= 0.0 {
        (fm::exp2(14.0 * (x - LC4_C) / LC4_B + 6.0) - 64.0) / LC4_A
    } else {
        x * LC4_S + LC4_T
    }
}

pub fn logc4_encode(y: f32) -> f32 {
    if y >= LC4_T {
        (fm::log2(LC4_A * y + 64.0) - 6.0) / 14.0 * LC4_B + LC4_C
    } else {
        (y - LC4_T) / LC4_S
    }
}

// ---- Blackmagic Film Gen 5 ------------------------------------------------

const BMD_A: f32 = 0.086_928_76;
const BMD_B: f32 = 0.005_494_072;
const BMD_C: f32 = 0.530_013_34;
const BMD_D: f32 = 8.283_606;
const BMD_E: f32 = 0.092_465_75;
const BMD_LIN_CUT: f32 = 0.005;

// TODO(v0.2): confirm whether BMD Film Gen 5 ProRes is written full or legal range;
// treated as legal-normalised signal (the simpler option) for now.
pub fn bmd_gen5_decode(x: f32) -> f32 {
    if x < BMD_D * BMD_LIN_CUT + BMD_E {
        (x - BMD_E) / BMD_D
    } else {
        exp((x - BMD_C) / BMD_A) - BMD_B
    }
}

pub fn bmd_gen5_encode(y: f32) -> f32 {
    if y < BMD_LIN_CUT {
        BMD_D * y + BMD_E
    } else {
        BMD_A * ln(y + BMD_B) + BMD_C
    }
}

// ---- Apple Log ----------------------------------------------------------

const AL_R0: f32 = -0.056_410_88;
const AL_RT: f32 = 0.01;
const AL_C: f32 = 47.287_113;
const AL_B: f32 = 0.009_640_52;
const AL_G: f32 = 0.085_504_79;
const AL_BETA: f32 = 0.693_369_45;

pub fn apple_log_decode(p: f32) -> f32 {
    let pt = AL_C * (AL_RT - AL_R0) * (AL_RT - AL_R0);
    if p >= pt {
        fm::exp2((p - AL_BETA) / AL_G) - AL_B
    } else if p > 0.0 {
        (p / AL_C).sqrt() + AL_R0
    } else {
        AL_R0
    }
}

pub fn apple_log_encode(x: f32) -> f32 {
    if x >= AL_RT {
        AL_G * fm::log2(x + AL_B) + AL_BETA
    } else if x >= AL_R0 {
        AL_C * (x - AL_R0) * (x - AL_R0)
    } else {
        0.0
    }
}

// ---- HDR: PQ and HLG (BT.2100) ------------------------------------------

/// Nits of linear 1.0 in HDR outputs: BT.2408 HDR reference (graphics) white,
/// so SDR material sits where HDR deliverables expect diffuse white.
// TODO(v0.3): make reference white a project setting (some workflows use 100).
pub const REFERENCE_WHITE_NITS: f32 = 203.0;

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

/// Linear (1.0 = reference white) to PQ signal. Mirrored for negatives.
pub fn pq_encode(x: f32) -> f32 {
    let y = x.abs() * (REFERENCE_WHITE_NITS / 10000.0);
    let ym = fm::pow(y, PQ_M1);
    let v = fm::pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
    v.copysign(x)
}

/// PQ signal to linear (1.0 = reference white). Mirrored for negatives.
pub fn pq_decode(v: f32) -> f32 {
    let vp = fm::pow(v.abs(), 1.0 / PQ_M2);
    let num = (vp - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * vp).max(1e-6);
    let y = fm::pow(num / den, 1.0 / PQ_M1);
    (y * (10000.0 / REFERENCE_WHITE_NITS)).copysign(v)
}

const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_73;
/// Scene light of reference white (signal 0.75, BT.2408).
pub const HLG_REFERENCE: f32 = 0.264_962_56;

/// Linear (1.0 = reference white) to HLG signal: the BT.2100 OETF on scene
/// light scaled so reference white lands at 75%. Mirrored for negatives.
// TODO(v0.3): the inverse OOTF (system gamma 1.2) for display referred sources.
pub fn hlg_encode(x: f32) -> f32 {
    let e = x.abs() * HLG_REFERENCE;
    let v = if e <= 1.0 / 12.0 { (3.0 * e).sqrt() } else { HLG_A * ln(12.0 * e - HLG_B) + HLG_C };
    v.copysign(x)
}

pub fn hlg_decode(v: f32) -> f32 {
    let a = v.abs();
    let e = if a <= 0.5 { a * a / 3.0 } else { (exp((a - HLG_C) / HLG_A) + HLG_B) / 12.0 };
    (e / HLG_REFERENCE).copysign(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [TransferFn; 13] = [
        TransferFn::Linear,
        TransferFn::Gamma24,
        TransferFn::Srgb,
        TransferFn::SLog3,
        TransferFn::VLog,
        TransferFn::CanonLog3,
        TransferFn::LogC3,
        TransferFn::LogC4,
        TransferFn::BmdFilmGen5,
        TransferFn::AppleLog,
        TransferFn::AcesCct,
        TransferFn::Pq,
        TransferFn::Hlg,
    ];

    #[test]
    fn round_trip_all_curves() {
        for tf in ALL {
            for i in 0..=2000 {
                let lin = -0.01 + i as f32 * 0.008; // -0.01 .. 16
                if tf == TransferFn::AppleLog && lin < AL_R0 {
                    continue;
                }
                let enc = tf.encode(lin);
                let back = tf.decode(enc);
                // PQ's exponent 78.8 amplifies f32 rounding to about 1e-4 relative.
                let rel = if tf == TransferFn::Pq { 3e-4 } else { 8e-5 };
                let tol = rel * lin.abs().max(1.0);
                assert!((back - lin).abs() < tol, "{tf:?}: {lin} -> {enc} -> {back}");
            }
        }
    }

    /// 18% grey lands where each manufacturer documents it.
    #[test]
    fn middle_grey_reference_points() {
        let cv = |tf: TransferFn| tf.encode(0.18) * 1023.0;
        assert!((cv(TransferFn::SLog3) - 420.0).abs() < 0.5, "{}", cv(TransferFn::SLog3));
        assert!((cv(TransferFn::VLog) - 433.0).abs() < 0.5, "{}", cv(TransferFn::VLog));
        assert!((cv(TransferFn::LogC3) - 400.0).abs() < 0.5, "{}", cv(TransferFn::LogC3));
        assert!((TransferFn::LogC4.encode(0.18) - 0.278_396).abs() < 1e-4);
        assert!((TransferFn::CanonLog3.encode(0.18) - 0.343_389).abs() < 1e-4);
        assert!((TransferFn::BmdFilmGen5.encode(0.18) - 0.383_562).abs() < 1e-3);
        assert!((TransferFn::AppleLog.encode(0.18) - 0.488_193).abs() < 1e-3);
        assert!((TransferFn::AcesCct.encode(0.18) - 0.413_588_4).abs() < 1e-6);
    }

    /// BT.2408 / ST 2084 reference points.
    #[test]
    fn hdr_reference_points() {
        // Reference white: 203 nits is PQ 0.58 (code 10 bit 0.5806), HLG 0.75.
        assert!((pq_encode(1.0) - 0.580_8).abs() < 2e-4, "{}", pq_encode(1.0));
        assert!((hlg_encode(1.0) - 0.75).abs() < 1e-5, "{}", hlg_encode(1.0));
        // 10000 nits is PQ 1.0; 100 nits is PQ 0.5081.
        assert!((pq_encode(10000.0 / REFERENCE_WHITE_NITS) - 1.0).abs() < 1e-5);
        assert!((pq_encode(100.0 / REFERENCE_WHITE_NITS) - 0.508_1).abs() < 2e-4);
        assert!((pq_decode(1.0) * REFERENCE_WHITE_NITS - 10000.0).abs() < 1.0);
        // HLG: E = 1/12 at signal 0.5, E = 1 at signal 1.
        assert!((hlg_encode(1.0 / 12.0 / HLG_REFERENCE) - 0.5).abs() < 1e-5);
        assert!((hlg_encode(1.0 / HLG_REFERENCE) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn black_reference_points() {
        assert!((TransferFn::SLog3.encode(0.0) * 1023.0 - 95.0).abs() < 1e-3);
        assert!((TransferFn::VLog.encode(0.0) * 1023.0 - 127.875).abs() < 1e-3);
        assert!((TransferFn::LogC3.encode(0.0) * 1023.0 - 94.94).abs() < 0.1);
        assert!((TransferFn::LogC4.encode(0.0) * 1023.0 - 95.0).abs() < 0.05);
        assert!((acescct_encode(0.0) - CCT_B).abs() < 1e-9);
    }

    #[test]
    fn curves_are_continuous_at_breakpoints() {
        for tf in ALL {
            let mut prev = tf.decode(-0.1);
            for i in 1..=12000 {
                let x = -0.1 + i as f32 * 1e-4;
                let y = tf.decode(x);
                assert!((y - prev).abs() < 0.02 * y.abs().max(1.0), "{tf:?} jumps at {x}: {prev} -> {y}");
                prev = y;
            }
        }
    }

    #[test]
    fn code_value_mapping_round_trips() {
        for i in 0..=100 {
            let s = i as f32 / 100.0;
            assert!((cv_to_signal(signal_to_cv(s)) - s).abs() < 1e-6);
        }
        assert!((signal_to_cv(0.0) * 1023.0 - 64.0).abs() < 1e-4);
        assert!((signal_to_cv(1.0) * 1023.0 - 940.0).abs() < 1e-3);
    }

    #[test]
    fn display_curves_are_odd_symmetric() {
        for tf in [TransferFn::Gamma24, TransferFn::Srgb] {
            assert_eq!(tf.encode(-0.25), -tf.encode(0.25));
            assert_eq!(tf.decode(-0.5), -tf.decode(0.5));
        }
    }
}

/// Three sampled tone curves (one per channel) on a uniform grid over [0, 1],
/// evaluated by linear interpolation and extrapolated linearly from the end
/// segments. Used for ICC profile TRCs, which may be sampled tables.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledCurves {
    /// Samples per channel (at least 2).
    pub n: usize,
    /// Channel major: `data[c * n + i]` is channel `c` at `i / (n - 1)`.
    pub data: Vec<f32>,
}

impl SampledCurves {
    pub fn from_fn(n: usize, f: impl Fn(usize, f32) -> f32) -> SampledCurves {
        assert!(n >= 2);
        let mut data = Vec::with_capacity(3 * n);
        for c in 0..3 {
            for i in 0..n {
                data.push(f(c, i as f32 / (n - 1) as f32));
            }
        }
        SampledCurves { n, data }
    }

    /// Mirrored exactly by `table_eval` in grade.wgsl.
    pub fn eval(&self, c: usize, x: f32) -> f32 {
        let t = x * (self.n - 1) as f32;
        let i = (t.floor().max(0.0) as usize).min(self.n - 2);
        let f = t - i as f32;
        let a = self.data[c * self.n + i];
        let b = self.data[c * self.n + i + 1];
        a + (b - a) * f
    }
}

#[cfg(test)]
mod sampled_tests {
    use super::*;

    #[test]
    fn sampled_curve_interpolates_and_extrapolates() {
        let s = SampledCurves::from_fn(4096, |_, x| srgb_decode(x));
        for i in 0..=255 {
            let x = i as f32 / 255.0;
            assert!((s.eval(1, x) - srgb_decode(x)).abs() < 2e-6, "{x}");
        }
        let lin = SampledCurves::from_fn(3, |c, x| x * (c + 1) as f32);
        assert!((lin.eval(2, 1.5) - 4.5).abs() < 1e-6);
        assert!((lin.eval(0, -0.5) + 0.5).abs() < 1e-6);
    }
}
