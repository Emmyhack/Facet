//! Colour management for Facet: input transforms (camera log or display
//! encoded signal to ACEScct), output transforms (ACEScct to display), the
//! full per pixel CPU reference pipeline, and colour difference metrics.
//!
//! Working space: ACEScct (AP1 primaries, ACEScct encoding).

pub mod metrics;
pub mod raw;

use facet_core::frame::Frame;
use facet_core::gamut::{self, Chromaticities};
use facet_core::math::{Mat3, Rgb, M3};
use facet_core::pyramid::{PixelEnv, Pyramid};
use facet_core::transfer::{acescct_decode, acescct_encode, SampledCurves, TransferFn};
use facet_core::{Grade, PreparedGrade};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// How a clip's pixels were encoded. Selected manually per clip in v0.1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputTransform {
    #[default]
    Rec709,
    Srgb,
    LinearRec709,
    AcesCg,
    SLog3SGamut3Cine,
    SLog3SGamut3,
    VLogVGamut,
    CanonLog3CinemaGamut,
    LogC3Awg3,
    LogC4Awg4,
    BmdFilmGen5,
    AppleLog,
    /// HDR video: Rec.2020 with ST 2084 PQ (1.0 linear = 203 nits).
    Rec2020Pq,
    /// HDR video: Rec.2020 with BT.2100 HLG (phones, broadcast).
    Rec2020Hlg,
    /// The ICC profile embedded in a still image. Resolved with
    /// [`InputTransform::prepare_with`]; without a profile it falls back to sRGB.
    IccProfile,
}

impl InputTransform {
    /// The camera and display transforms (everything but [`InputTransform::IccProfile`],
    /// which is only offered for stills that carry a profile).
    pub const ALL: [InputTransform; 14] = [
        InputTransform::Rec709,
        InputTransform::Srgb,
        InputTransform::LinearRec709,
        InputTransform::AcesCg,
        InputTransform::SLog3SGamut3Cine,
        InputTransform::SLog3SGamut3,
        InputTransform::VLogVGamut,
        InputTransform::CanonLog3CinemaGamut,
        InputTransform::LogC3Awg3,
        InputTransform::LogC4Awg4,
        InputTransform::BmdFilmGen5,
        InputTransform::AppleLog,
        InputTransform::Rec2020Pq,
        InputTransform::Rec2020Hlg,
    ];

    pub fn label(self) -> &'static str {
        match self {
            InputTransform::Rec709 => "Rec.709 (gamma 2.4)",
            InputTransform::Srgb => "sRGB",
            InputTransform::LinearRec709 => "Linear Rec.709",
            InputTransform::AcesCg => "ACEScg (linear AP1)",
            InputTransform::SLog3SGamut3Cine => "Sony S-Log3 / S-Gamut3.Cine",
            InputTransform::SLog3SGamut3 => "Sony S-Log3 / S-Gamut3",
            InputTransform::VLogVGamut => "Panasonic V-Log / V-Gamut",
            InputTransform::CanonLog3CinemaGamut => "Canon Log 3 / Cinema Gamut",
            InputTransform::LogC3Awg3 => "ARRI LogC3 / AWG3",
            InputTransform::LogC4Awg4 => "ARRI LogC4 / AWG4",
            InputTransform::BmdFilmGen5 => "Blackmagic Film Gen 5",
            InputTransform::AppleLog => "Apple Log / Rec.2020",
            InputTransform::Rec2020Pq => "Rec.2020 PQ (HDR)",
            InputTransform::Rec2020Hlg => "Rec.2020 HLG (HDR)",
            InputTransform::IccProfile => "Embedded ICC profile",
        }
    }

    pub fn curve(self) -> TransferFn {
        match self {
            InputTransform::Rec709 => TransferFn::Gamma24,
            InputTransform::Srgb | InputTransform::IccProfile => TransferFn::Srgb,
            InputTransform::LinearRec709 | InputTransform::AcesCg => TransferFn::Linear,
            InputTransform::SLog3SGamut3Cine | InputTransform::SLog3SGamut3 => TransferFn::SLog3,
            InputTransform::VLogVGamut => TransferFn::VLog,
            InputTransform::CanonLog3CinemaGamut => TransferFn::CanonLog3,
            InputTransform::LogC3Awg3 => TransferFn::LogC3,
            InputTransform::LogC4Awg4 => TransferFn::LogC4,
            InputTransform::BmdFilmGen5 => TransferFn::BmdFilmGen5,
            InputTransform::AppleLog => TransferFn::AppleLog,
            InputTransform::Rec2020Pq => TransferFn::Pq,
            InputTransform::Rec2020Hlg => TransferFn::Hlg,
        }
    }

    pub fn gamut(self) -> Chromaticities {
        match self {
            InputTransform::Rec709 | InputTransform::Srgb | InputTransform::LinearRec709 | InputTransform::IccProfile => gamut::REC709,
            InputTransform::AcesCg => gamut::AP1,
            InputTransform::SLog3SGamut3Cine => gamut::S_GAMUT3_CINE,
            InputTransform::SLog3SGamut3 => gamut::S_GAMUT3,
            InputTransform::VLogVGamut => gamut::V_GAMUT,
            InputTransform::CanonLog3CinemaGamut => gamut::CINEMA_GAMUT,
            InputTransform::LogC3Awg3 => gamut::AWG3,
            InputTransform::LogC4Awg4 => gamut::AWG4,
            InputTransform::BmdFilmGen5 => gamut::BMD_WIDE_GAMUT_GEN5,
            InputTransform::AppleLog | InputTransform::Rec2020Pq | InputTransform::Rec2020Hlg => gamut::REC2020,
        }
    }

    pub fn prepare(self) -> InputStage {
        InputStage { curve: self.curve(), to_ap1: gamut::conversion(&self.gamut(), &gamut::AP1).to_f32(), table: None }
    }

    /// Like [`InputTransform::prepare`], using `icc` for [`InputTransform::IccProfile`].
    pub fn prepare_with(self, icc: Option<&IccInput>) -> InputStage {
        match (self, icc) {
            (InputTransform::IccProfile, Some(icc)) => icc.prepare(),
            _ => self.prepare(),
        }
    }
}

/// ICC profile white (the PCS illuminant, D50) as xy.
pub const ICC_D50: (f64, f64) = (0.9642 / (0.9642 + 1.0 + 0.8249), 1.0 / (0.9642 + 1.0 + 0.8249));

/// A matrix/TRC ICC input profile reduced to what the pipeline needs: three
/// tone curves (encoded value to linear) and the matrix from linear device RGB
/// to the D50 profile connection space. facet_image builds this from the file.
#[derive(Clone, Debug, PartialEq)]
pub struct IccInput {
    pub description: String,
    pub curves: Arc<SampledCurves>,
    pub to_xyz_d50: Mat3,
}

impl IccInput {
    /// Device RGB -> XYZ (D50) -> Bradford to the ACES white -> AP1. This is the
    /// ICC relative colorimetric intent: the profile white maps to the AP1 white.
    pub fn to_ap1(&self) -> Mat3 {
        let xyz_to_ap1 = gamut::rgb_to_xyz(&gamut::AP1).inverse();
        xyz_to_ap1.mul(&gamut::bradford(ICC_D50, gamut::ACES_WHITE)).mul(&self.to_xyz_d50)
    }

    pub fn prepare(&self) -> InputStage {
        InputStage { curve: TransferFn::Linear, to_ap1: self.to_ap1().to_f32(), table: Some(self.curves.clone()) }
    }
}

/// Display encoding for viewer, scopes and export.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputTransform {
    /// Rec.709 primaries, BT.1886 gamma 2.4.
    #[default]
    Rec709,
    /// sRGB primaries and piecewise sRGB curve.
    Srgb,
    /// Display P3 (P3 primaries, D65, sRGB curve).
    DisplayP3,
    /// Rec.2020 primaries, ST 2084 PQ, mastered to a 1000 nit peak.
    Rec2020Pq,
    /// Rec.2020 primaries, BT.2100 HLG.
    Rec2020Hlg,
}

/// Peak luminance of the PQ output, in nits.
pub const PQ_PEAK_NITS: f32 = 1000.0;

impl OutputTransform {
    pub const ALL: [OutputTransform; 5] = [OutputTransform::Rec709, OutputTransform::Srgb, OutputTransform::DisplayP3, OutputTransform::Rec2020Pq, OutputTransform::Rec2020Hlg];

    pub fn label(self) -> &'static str {
        match self {
            OutputTransform::Rec709 => "Rec.709 (gamma 2.4)",
            OutputTransform::Srgb => "sRGB",
            OutputTransform::DisplayP3 => "Display P3",
            OutputTransform::Rec2020Pq => "Rec.2020 PQ (1000 nit)",
            OutputTransform::Rec2020Hlg => "Rec.2020 HLG",
        }
    }

    pub fn curve(self) -> TransferFn {
        match self {
            OutputTransform::Rec709 => TransferFn::Gamma24,
            OutputTransform::Srgb | OutputTransform::DisplayP3 => TransferFn::Srgb,
            OutputTransform::Rec2020Pq => TransferFn::Pq,
            OutputTransform::Rec2020Hlg => TransferFn::Hlg,
        }
    }

    pub fn gamut(self) -> Chromaticities {
        match self {
            OutputTransform::Rec709 | OutputTransform::Srgb => gamut::REC709,
            OutputTransform::DisplayP3 => gamut::DISPLAY_P3,
            OutputTransform::Rec2020Pq | OutputTransform::Rec2020Hlg => gamut::REC2020,
        }
    }

    /// PQ or HLG: values above 1.0 are highlights brighter than reference white.
    pub fn is_hdr(self) -> bool {
        matches!(self, OutputTransform::Rec2020Pq | OutputTransform::Rec2020Hlg)
    }

    /// The brightest linear value the output carries (1.0 is reference white);
    /// brighter light is clipped. No limit for SDR, which stays unclipped
    /// in float like the rest of the pipeline.
    pub fn peak(self) -> f32 {
        match self {
            OutputTransform::Rec2020Pq => PQ_PEAK_NITS / facet_core::transfer::REFERENCE_WHITE_NITS,
            OutputTransform::Rec2020Hlg => 1.0 / facet_core::transfer::HLG_REFERENCE,
            _ => f32::MAX,
        }
    }

    /// Nits of a linear value (1.0 = reference white for HDR, 100 nits for SDR).
    pub fn nits(self, linear: f32) -> f32 {
        if self.is_hdr() {
            linear * facet_core::transfer::REFERENCE_WHITE_NITS
        } else {
            linear * 100.0
        }
    }

    pub fn prepare(self) -> OutputStage {
        // An SDR viewer cannot show HDR: the display texture gets an sRGB
        // preview with reference white at 1.0 and brighter light clipped.
        // TODO(v0.3): EDR display on macOS, so HDR shows as HDR.
        let preview = self.is_hdr().then(|| gamut::conversion(&self.gamut(), &gamut::REC709).to_f32());
        OutputStage { curve: self.curve(), from_ap1: gamut::conversion(&gamut::AP1, &self.gamut()).to_f32(), lut: None, peak: self.peak(), preview }
    }
}

/// Prepared input transform: signal -> linear -> AP1 -> ACEScct.
#[derive(Clone, Debug, PartialEq)]
pub struct InputStage {
    pub curve: TransferFn,
    pub to_ap1: M3,
    /// Sampled curves (ICC TRCs). When present they replace `curve`.
    pub table: Option<Arc<SampledCurves>>,
}

impl InputStage {
    /// The signal is ACEScct already (an OCIO input LUT converts it next).
    pub fn passthrough() -> InputStage {
        InputStage { curve: TransferFn::AcesCct, to_ap1: M3::IDENTITY, table: None }
    }

    pub fn apply(&self, s: Rgb) -> Rgb {
        let ap1 = self.linear(s);
        [acescct_encode(ap1[0]), acescct_encode(ap1[1]), acescct_encode(ap1[2])]
    }

    /// Signal to linear AP1 (the input transform without the ACEScct encode).
    pub fn linear(&self, s: Rgb) -> Rgb {
        let lin = match &self.table {
            Some(t) => [t.eval(0, s[0]), t.eval(1, s[1]), t.eval(2, s[2])],
            None => [self.curve.signal_to_linear(s[0]), self.curve.signal_to_linear(s[1]), self.curve.signal_to_linear(s[2])],
        };
        self.to_ap1.apply(lin)
    }
}

/// Prepared output transform: ACEScct -> linear AP1 -> display gamut -> display encoding.
///
/// This is a display referred transform (no tone mapping), so a Rec.709 clip
/// with a neutral grade comes out unchanged.
// TODO(v0.3): optional ACES RRT/ODT tone mapping for scene referred workflows.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputStage {
    pub curve: TransferFn,
    pub from_ap1: M3,
    /// A display transform LUT (ACEScct to linear display light) that
    /// replaces the matrix; the curve then encodes it: an OCIO display/view.
    pub lut: Option<Arc<facet_core::lut::Lut>>,
    /// Linear light above this is clipped before encoding (the mastering peak).
    pub peak: f32,
    /// For HDR outputs: output gamut to Rec.709, for the SDR viewer preview.
    pub preview: Option<M3>,
}

impl OutputStage {
    pub fn apply(&self, cct: Rgb) -> Rgb {
        let lin = match &self.lut {
            Some(l) => l.apply(cct),
            None => self.from_ap1.apply([acescct_decode(cct[0]), acescct_decode(cct[1]), acescct_decode(cct[2])]),
        };
        let c = |v: f32| self.curve.encode(v.min(self.peak));
        [c(lin[0]), c(lin[1]), c(lin[2])]
    }

    /// What the viewer shows for an output value: the value itself for SDR;
    /// for HDR, an sRGB preview (reference white at 1.0, clipped to 0..1).
    pub fn preview(&self, out: Rgb) -> Rgb {
        let Some(m) = &self.preview else { return out };
        let lin = m.apply([self.curve.decode(out[0]), self.curve.decode(out[1]), self.curve.decode(out[2])]);
        let c = |v: f32| facet_core::transfer::srgb_encode(v.clamp(0.0, 1.0));
        [c(lin[0]), c(lin[1]), c(lin[2])]
    }
}

/// The trailing display transform of a grade, and the grade without it.
pub fn split_display_lut(grade: &Grade) -> Option<(Arc<facet_core::lut::Lut>, Grade)> {
    use facet_core::grade::{LutSpace, Operation};
    let last = grade.layers.last()?;
    let plain = last.enabled && last.opacity == 1.0 && !last.mask.is_active() && last.operations.len() == 1;
    if !plain {
        return None;
    }
    match &last.operations[0] {
        Operation::Lut(l) if l.space == LutSpace::Display => Some((l.lut.clone(), Grade { layers: grade.layers[..grade.layers.len() - 1].to_vec() })),
        _ => None,
    }
}

/// The complete per pixel CPU reference: input transform, grade, output transform.
#[derive(Clone, Debug)]
pub struct Pipeline {
    pub input: InputStage,
    pub grade: PreparedGrade,
    pub output: OutputStage,
}

impl Pipeline {
    pub fn new(input: InputTransform, grade: &Grade, output: OutputTransform) -> Pipeline {
        Pipeline::with_input(input.prepare(), grade, output)
    }

    /// A grade whose last layer is a plain Display LUT (an OCIO view) hands
    /// that LUT to the output stage: it is the display transform, so it also
    /// applies when the grade is bypassed.
    pub fn with_input(input: InputStage, grade: &Grade, output: OutputTransform) -> Pipeline {
        let mut out = output.prepare();
        if let Some((lut, rest)) = split_display_lut(grade) {
            out.lut = Some(lut);
            return Pipeline { input, grade: PreparedGrade::new(&rest), output: out };
        }
        Pipeline { input, grade: PreparedGrade::new(grade), output: out }
    }

    pub fn process(&self, signal: Rgb) -> Rgb {
        self.output.apply(self.grade.apply(self.input.apply(signal)))
    }

    /// The blur pyramid the grade needs for `frame`, if any.
    pub fn pyramid(&self, frame: &Frame) -> Option<Pyramid> {
        self.grade.needs_pyramid().then(|| Pyramid::build(frame.width, frame.height, |x, y| self.input.apply(frame.signal_at(x, y))))
    }

    /// The graded working value (ACEScct) of pixel (x, y): the CPU reference
    /// for a whole frame, including windows and spatial ops. `pyramid` comes
    /// from [`Pipeline::pyramid`]; `frame_no` seeds grain.
    pub fn grade_pixel(&self, frame: &Frame, x: u32, y: u32, frame_no: u32, pyramid: Option<&Pyramid>) -> Rgb {
        self.grade_pixel_with(frame, x, y, frame_no, pyramid, None)
    }

    /// [`Pipeline::grade_pixel`] with the frame's smart mask mattes.
    pub fn grade_pixel_with(&self, frame: &Frame, x: u32, y: u32, frame_no: u32, pyramid: Option<&Pyramid>, mattes: Option<&facet_core::matte::Mattes>) -> Rgb {
        let src = self.input.apply(frame.signal_at(x, y));
        let env = PixelEnv { mattes, x, y, width: frame.width, height: frame.height, frame: frame_no, src, pyramid };
        self.grade.apply_env(src, &env)
    }

    /// The source pixel without the grade (the "before" view).
    pub fn process_ungraded(&self, signal: Rgb) -> Rgb {
        self.output.apply(self.input.apply(signal))
    }

    /// Process an interleaved RGBA f32 buffer in place (alpha untouched).
    pub fn process_rgba(&self, data: &mut [f32]) {
        for px in data.chunks_exact_mut(4) {
            let o = self.process([px[0], px[1], px[2]]);
            px[..3].copy_from_slice(&o);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_core::lut::Lut;

    #[test]
    fn neutral_rec709_round_trip_is_identity() {
        for out in OutputTransform::ALL {
            let input = match out {
                OutputTransform::Rec709 => InputTransform::Rec709,
                OutputTransform::Srgb => InputTransform::Srgb,
                OutputTransform::Rec2020Pq => InputTransform::Rec2020Pq,
                OutputTransform::Rec2020Hlg => InputTransform::Rec2020Hlg,
                OutputTransform::DisplayP3 => continue,
            };
            // PQ's steep curve costs about 1e-4 relative in f32 (transfer tests).
            let (lin_tol, sig_tol) = if out == OutputTransform::Rec2020Pq { (4e-4, 1e-4) } else { (2e-6, 2e-5) };
            let p = Pipeline::new(input, &Grade::default(), out);
            for i in 0..=20 {
                for j in 0..=20 {
                    let s = [i as f32 / 20.0, j as f32 / 20.0, (i + j) as f32 / 40.0];
                    if s.iter().any(|v| out.curve().decode(*v) > out.peak()) {
                        continue; // clipped at the mastering peak, by design
                    }
                    let o = p.process(s);
                    // Compare in linear light. f32 ACEScct encode/decode carries ~1e-6
                    // relative error, which the pure power curve magnifies near black in
                    // display values, so display values are not the right domain here.
                    let tf = out.curve();
                    let peak = s.iter().map(|v| tf.decode(*v)).fold(1e-3f32, f32::max);
                    for c in 0..3 {
                        let (a, b) = (tf.decode(o[c]), tf.decode(s[c]));
                        assert!((a - b).abs() < lin_tol * peak, "{out:?} {s:?} -> {o:?}");
                        if s[c] >= 0.05 {
                            assert!((o[c] - s[c]).abs() < sig_tol, "{out:?} {s:?} -> {o:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn log_grey_lands_on_display_grey() {
        // 18% grey shot on any camera displays as 18% linear on Rec.709.
        let expected = TransferFn::Gamma24.encode(0.18);
        for it in InputTransform::ALL {
            let tf = it.curve();
            let s = tf.linear_to_signal(0.18);
            let o = Pipeline::new(it, &Grade::default(), OutputTransform::Rec709).process([s; 3]);
            for c in o {
                assert!((c - expected).abs() < 2e-4, "{it:?}: {o:?}");
            }
        }
    }

    #[test]
    fn exported_lut_matches_pipeline() {
        let p = Pipeline::new(InputTransform::SLog3SGamut3Cine, &Grade::default(), OutputTransform::Rec709);
        let lut = Lut::bake_3d(65, "t", |c| p.process(c));
        for s in [[0.4f32, 0.41, 0.39], [0.5, 0.45, 0.42], [0.3, 0.32, 0.35]] {
            let (a, b) = (lut.apply(s), p.process(s));
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 2e-3, "{s:?}: {a:?} vs {b:?}");
            }
        }
    }
}
