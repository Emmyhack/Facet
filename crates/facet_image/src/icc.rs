//! ICC profiles: reading an embedded input profile into the pipeline's
//! [`IccInput`] form, and generating the profile embedded in exports.

use crate::ImageError;
use facet_colour::{IccInput, OutputTransform, ICC_D50};
use facet_core::gamut::{self, Chromaticities};
use facet_core::math::Mat3;
use facet_core::transfer::{SampledCurves, TransferFn};
use lcms2::{CIExyY, CIExyYTRIPLE, ColorSpaceSignature, InfoType, Locale, Profile, Tag, TagSignature, ToneCurve, MLU};
use std::sync::Arc;

/// Samples per channel for profile tone curves. Linear interpolation over
/// 4096 samples is within 2e-6 of the sRGB curve, far below one 16 bit code.
pub const CURVE_SAMPLES: usize = 4096;

/// Read a matrix/TRC RGB or grey profile (sRGB, Display P3, Adobe RGB,
/// ProPhoto and almost every camera or display profile).
pub fn input_from_icc(data: &[u8]) -> Result<IccInput, ImageError> {
    let p = Profile::new_icc(data).map_err(|e| ImageError::Icc(e.to_string()))?;
    let description = p.info(InfoType::Description, Locale::none()).unwrap_or_else(|| "ICC profile".into());
    match p.color_space() {
        ColorSpaceSignature::RgbData => {
            let xyz = |sig| match p.read_tag(sig) {
                Tag::CIEXYZ(v) => Some([v.X, v.Y, v.Z]),
                _ => None,
            };
            let trc = |sig| match p.read_tag(sig) {
                Tag::ToneCurve(c) => Some(c.to_owned()),
                _ => None,
            };
            let (Some(r), Some(g), Some(b), Some(tr), Some(tg), Some(tb)) = (
                xyz(TagSignature::RedColorantTag),
                xyz(TagSignature::GreenColorantTag),
                xyz(TagSignature::BlueColorantTag),
                trc(TagSignature::RedTRCTag),
                trc(TagSignature::GreenTRCTag),
                trc(TagSignature::BlueTRCTag),
            ) else {
                // TODO(v0.2): LUT based (A2B0) RGB profiles via an lcms2 transform.
                return Err(ImageError::Icc(format!("{description}: LUT based RGB profiles are not supported yet")));
            };
            let to_xyz_d50 = Mat3([[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]]);
            let t = [tr, tg, tb];
            let curves = SampledCurves::from_fn(CURVE_SAMPLES, |c, x| t[c].eval(x));
            Ok(IccInput { description, curves: Arc::new(curves), to_xyz_d50 })
        }
        ColorSpaceSignature::GrayData => {
            let Tag::ToneCurve(c) = p.read_tag(TagSignature::GrayTRCTag) else {
                return Err(ImageError::Icc(format!("{description}: grey profile without a tone curve")));
            };
            let c = c.to_owned();
            let curves = SampledCurves::from_fn(CURVE_SAMPLES, |_, x| c.eval(x));
            // Grey is decoded as R = G = B; the three columns sum to the D50 white.
            let w = gamut::xy_to_xyz(ICC_D50);
            let col = [w[0] / 3.0, w[1] / 3.0, w[2] / 3.0];
            let to_xyz_d50 = Mat3([[col[0]; 3], [col[1]; 3], [col[2]; 3]]);
            Ok(IccInput { description, curves: Arc::new(curves), to_xyz_d50 })
        }
        other => Err(ImageError::Icc(format!("{description}: {other:?} profiles are not supported"))),
    }
}

/// An input built from primaries and a transfer function (HEIF nclx boxes and tests).
pub fn input_from_primaries(description: &str, c: &Chromaticities, curve: TransferFn) -> IccInput {
    input_from_curve(description, c, |x| curve.decode(x))
}

/// An input built from primaries and any decoding curve.
pub fn input_from_curve(description: &str, c: &Chromaticities, decode: impl Fn(f32) -> f32) -> IccInput {
    let to_xyz_d50 = gamut::bradford(c.w, ICC_D50).mul(&gamut::rgb_to_xyz(c));
    let curves = SampledCurves::from_fn(CURVE_SAMPLES, |_, x| decode(x));
    IccInput { description: description.into(), curves: Arc::new(curves), to_xyz_d50 }
}

pub const ADOBE_RGB: Chromaticities = Chromaticities { r: (0.64, 0.33), g: (0.21, 0.71), b: (0.15, 0.06), w: gamut::D65 };

/// The DCF/EXIF convention for files without a profile: ColorSpace 0xFFFF
/// ("uncalibrated") with interoperability index "R03" means Adobe RGB.
/// (ColorSpace 1, or nothing, means sRGB, which is the default anyway.)
pub fn input_from_exif(exif: &[u8]) -> Option<IccInput> {
    let x = exif::Reader::new().read_raw(exif.to_vec()).ok()?;
    let cs = x.get_field(exif::Tag::ColorSpace, exif::In::PRIMARY)?.value.get_uint(0)?;
    let interop = x.get_field(exif::Tag::InteroperabilityIndex, exif::In::PRIMARY).map(|f| f.display_value().to_string());
    (cs == 0xffff && interop.as_deref().map(|s| s.contains("R03")).unwrap_or(false))
        .then(|| input_from_curve("Adobe RGB (1998) (from EXIF)", &ADOBE_RGB, |x| x.max(0.0).powf(563.0 / 256.0)))
}

fn xyy(xy: (f64, f64)) -> CIExyY {
    CIExyY { x: xy.0, y: xy.1, Y: 1.0 }
}

/// A matrix/TRC profile for primaries `c` with `curve` on every channel.
pub fn rgb_profile(c: &Chromaticities, curve: &ToneCurve, description: &str) -> Result<Vec<u8>, ImageError> {
    let prim = CIExyYTRIPLE { Red: xyy(c.r), Green: xyy(c.g), Blue: xyy(c.b) };
    let mut p = Profile::new_rgb(&xyy(c.w), &prim, &[curve, curve, curve]).map_err(|e| ImageError::Icc(e.to_string()))?;
    let mut mlu = MLU::new(1);
    mlu.set_text_ascii(description, Locale::none());
    p.write_tag(TagSignature::ProfileDescriptionTag, Tag::MLU(&mlu));
    let mut cprt = MLU::new(1);
    cprt.set_text_ascii("No copyright, use freely", Locale::none());
    p.write_tag(TagSignature::CopyrightTag, Tag::MLU(&cprt));
    let mut icc = p.icc().map_err(|e| ImageError::Icc(e.to_string()))?;
    // lcms2 stamps the creation time; pin it so a profile is byte identical
    // every time (2026-01-01 00:00:00) and clear the optional profile ID.
    if icc.len() >= 100 {
        let date: [u16; 6] = [2026, 1, 1, 0, 0, 0];
        for (i, v) in date.iter().enumerate() {
            icc[24 + 2 * i..26 + 2 * i].copy_from_slice(&v.to_be_bytes());
        }
        icc[84..100].fill(0);
    }
    Ok(icc)
}

/// The profile embedded in exported stills for an output transform.
pub fn output_profile(output: OutputTransform) -> Result<Vec<u8>, ImageError> {
    match output {
        // IEC 61966-2.1 piecewise curve as ICC parametric type 4.
        OutputTransform::Srgb => rgb_profile(&gamut::REC709, &srgb_curve()?, "sRGB IEC61966-2.1"),
        OutputTransform::Rec709 => rgb_profile(&gamut::REC709, &ToneCurve::new(2.4), "Rec.709 gamma 2.4 (BT.1886)"),
        OutputTransform::DisplayP3 => rgb_profile(&gamut::DISPLAY_P3, &srgb_curve()?, "Display P3"),
        OutputTransform::Rec2020Pq | OutputTransform::Rec2020Hlg => {
            // A fallback for readers that ignore cICP: the curve sampled to
            // relative light (PQ: 1.0 = 10000 nits; HLG: scene light 0..1).
            use facet_core::transfer::{HLG_REFERENCE, REFERENCE_WHITE_NITS};
            let pq = output == OutputTransform::Rec2020Pq;
            let curve = output.curve();
            let table: Vec<u16> = (0..4096)
                .map(|i| {
                    let lin = curve.decode(i as f32 / 4095.0);
                    let rel = if pq { lin * REFERENCE_WHITE_NITS / 10000.0 } else { lin * HLG_REFERENCE };
                    (rel.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
                })
                .collect();
            let name = if pq { "Rec.2020 PQ (ST 2084)" } else { "Rec.2020 HLG (BT.2100)" };
            rgb_profile(&gamut::REC2020, &ToneCurve::new_tabulated(&table), name)
        }
    }
}

fn srgb_curve() -> Result<ToneCurve, ImageError> {
    ToneCurve::new_parametric(4, &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045]).map_err(|e| ImageError::Icc(e.to_string()))
}

/// ITU-T H.273 code points (primaries, transfer) for an output transform.
pub fn cicp(output: OutputTransform) -> (u8, u8) {
    match output {
        OutputTransform::Rec709 => (1, 1),
        OutputTransform::Srgb => (1, 13),
        OutputTransform::DisplayP3 => (12, 13),
        OutputTransform::Rec2020Pq => (9, 16),
        OutputTransform::Rec2020Hlg => (9, 18),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_colour::InputTransform;
    use lcms2::{Intent, PixelFormat, Transform};

    fn profiles() -> Vec<(&'static str, Vec<u8>)> {
        let p = |c: &Chromaticities, curve: ToneCurve, name: &'static str| (name, rgb_profile(c, &curve, name).unwrap());
        let srgb = || ToneCurve::new_parametric(4, &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045]).unwrap();
        let adobe = ADOBE_RGB;
        let prophoto = Chromaticities { r: (0.7347, 0.2653), g: (0.1596, 0.8404), b: (0.0366, 0.0001), w: ICC_D50 };
        vec![
            ("lcms2 built-in sRGB", Profile::new_srgb().icc().unwrap()),
            p(&gamut::DISPLAY_P3, srgb(), "Display P3"),
            p(&adobe, ToneCurve::new(563.0 / 256.0), "Adobe RGB (1998)"),
            p(&prophoto, ToneCurve::new(1.8), "ProPhoto RGB"),
        ]
    }

    /// Our matrix + sampled curve reduction agrees with lcms2's own transform
    /// (relative colorimetric, float) into linear AP1.
    #[test]
    fn icc_input_matches_lcms2() {
        let ap1 = rgb_profile(&gamut::AP1, &ToneCurve::new(1.0), "linear AP1").unwrap();
        let dst = Profile::new_icc(&ap1).unwrap();
        for (name, data) in profiles() {
            let input = input_from_icc(&data).unwrap();
            let stage = input.prepare();
            let src = Profile::new_icc(&data).unwrap();
            let t = Transform::<[f32; 3], [f32; 3]>::new(&src, PixelFormat::RGB_FLT, &dst, PixelFormat::RGB_FLT, Intent::RelativeColorimetric).unwrap();
            let mut worst = 0.0f32;
            for i in 0..=16 {
                for j in 0..=16 {
                    let s = [i as f32 / 16.0, j as f32 / 16.0, ((i * 7 + j * 3) % 17) as f32 / 16.0];
                    let mut want = [[0.0f32; 3]];
                    t.transform_pixels(&[s], &mut want);
                    let cct = stage.apply(s);
                    let got = cct.map(facet_core::transfer::acescct_decode);
                    for c in 0..3 {
                        worst = worst.max((got[c] - want[0][c]).abs() / want[0][c].abs().max(0.05));
                    }
                }
            }
            println!("{name}: {} worst relative error vs lcms2 {worst:.2e}", input.description);
            assert!(worst < 2e-3, "{name}: {worst}");
        }
    }

    /// An sRGB ICC profile lands on the built in sRGB input transform.
    #[test]
    fn srgb_profile_matches_builtin_transform() {
        let icc = input_from_icc(&output_profile(OutputTransform::Srgb).unwrap()).unwrap().prepare();
        let builtin = InputTransform::Srgb.prepare();
        for i in 0..=255 {
            let s = [i as f32 / 255.0, (255 - i) as f32 / 255.0, (i * 3 % 256) as f32 / 255.0];
            let (a, b) = (icc.apply(s), builtin.apply(s));
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-4, "{s:?}: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn grey_profile() {
        let p = Profile::new_gray(&xyy(gamut::D65), &ToneCurve::new(2.2)).unwrap().icc().unwrap();
        let stage = input_from_icc(&p).unwrap().prepare();
        // Grey stays neutral: equal ACEScct channels.
        let o = stage.apply([0.5, 0.5, 0.5]);
        assert!((o[0] - o[1]).abs() < 1e-4 && (o[1] - o[2]).abs() < 1e-4, "{o:?}");
        let lin = facet_core::transfer::acescct_decode(o[1]);
        assert!((lin - 0.5f32.powf(2.2)).abs() < 2e-3, "{lin}");
    }
}
