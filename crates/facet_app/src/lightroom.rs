//! Lightroom develop settings as a starting grade: the basic panel, presence
//! and effects map onto Facet's primaries and photo controls in one editable
//! layer, and a RAW photo's white balance onto its RAW settings. The two
//! engines differ, so this is a close starting point, not a pixel match;
//! what has no faithful equivalent is listed rather than guessed.

use facet_colour::raw::WhiteBalance;
use facet_core::grade::{Operation, PhotoControls, Primaries};
use facet_core::Layer;
use facet_image::lightroom::Develop;

/// Name of the layer imported settings go in.
pub const LAYER: &str = "Lightroom";

#[derive(Debug, Default, PartialEq)]
pub struct Imported {
    /// The basic adjustments, when any differ from Lightroom's defaults.
    pub layer: Option<Layer>,
    /// A RAW photo's white balance (None: as shot).
    pub white_balance: Option<WhiteBalance>,
    /// Lightroom settings in use that were not brought over.
    pub skipped: Vec<&'static str>,
}

/// Lightroom's -100..100 sliders as Facet's -1..1.
fn unit(d: &Develop, name: &str) -> f32 {
    (d.number(name).unwrap_or(0.0) / 100.0).clamp(-1.0, 1.0)
}

pub fn translate(d: &Develop, raw: bool) -> Imported {
    let mut out = Imported::default();
    let mut p = Primaries { exposure: d.number("Exposure2012").unwrap_or(0.0).clamp(-5.0, 5.0), ..Default::default() };
    // Contrast: Lightroom's +-100 as Facet's 0.5..1.5.
    p.contrast = 1.0 + 0.5 * unit(d, "Contrast2012");
    p.saturation = if d.text("ConvertToGrayscale") == Some("True") { 0.0 } else { 1.0 + unit(d, "Saturation") };
    if raw {
        // Lightroom's Temperature and Tint describe the light, as Facet's
        // RAW white balance does; its tint spans +-150.
        if let (Some(k), Some(t)) = (d.number("Temperature"), d.number("Tint")) {
            if !matches!(d.text("WhiteBalance"), Some("As Shot") | None) {
                out.white_balance = Some(WhiteBalance::Temperature { kelvin: k.clamp(2000.0, 50000.0), tint: (t * 100.0 / 150.0).clamp(-100.0, 100.0) });
            }
        }
    } else {
        // Rendered photos get relative warmth: Lightroom's +-100 as about
        // +-3000 K around neutral, and its tint as Facet's.
        p.temperature = 6500.0 + 30.0 * d.number("IncrementalTemperature").unwrap_or(0.0).clamp(-100.0, 100.0);
        p.tint = d.number("IncrementalTint").unwrap_or(0.0).clamp(-100.0, 100.0);
    }
    let photo = PhotoControls {
        highlights: unit(d, "Highlights2012"),
        shadows: unit(d, "Shadows2012"),
        whites: unit(d, "Whites2012"),
        blacks: unit(d, "Blacks2012"),
        clarity: unit(d, "Clarity2012"),
        texture: unit(d, "Texture"),
        dehaze: unit(d, "Dehaze"),
        vibrance: unit(d, "Vibrance"),
        vignette: unit(d, "PostCropVignetteAmount"),
        vignette_midpoint: d.number("PostCropVignetteMidpoint").map_or(0.5, |v| (v / 100.0).clamp(0.0, 1.0)),
        vignette_feather: d.number("PostCropVignetteFeather").map_or(0.5, |v| (v / 100.0).clamp(0.0, 1.0)),
        grain: (d.number("GrainAmount").unwrap_or(0.0) / 100.0).clamp(0.0, 1.0),
        grain_size: d.number("GrainSize").map_or(1.5, |v| 1.0 + 3.0 * (v / 100.0).clamp(0.0, 1.0)),
    };
    let mut ops = Vec::new();
    if p != Primaries::default() {
        ops.push(Operation::Primaries(p));
    }
    let neutral_photo = PhotoControls { vignette_midpoint: photo.vignette_midpoint, vignette_feather: photo.vignette_feather, grain_size: photo.grain_size, ..Default::default() };
    if photo != neutral_photo {
        ops.push(Operation::Photo(photo));
    }
    if !ops.is_empty() {
        out.layer = Some(Layer { name: LAYER.into(), operations: ops, ..Default::default() });
    }
    // In use, but with no faithful equivalent here.
    let used = |names: &[&str]| names.iter().any(|n| d.number(n).is_some_and(|v| v != 0.0));
    if d.has_tone_curve() {
        out.skipped.push("tone curve");
    }
    if used(&[
        "HueAdjustmentRed",
        "HueAdjustmentOrange",
        "SaturationAdjustmentRed",
        "SaturationAdjustmentOrange",
        "LuminanceAdjustmentRed",
        "LuminanceAdjustmentOrange",
        "SaturationAdjustmentBlue",
        "LuminanceAdjustmentBlue",
        "HueAdjustmentBlue",
        "SaturationAdjustmentGreen",
    ]) {
        out.skipped.push("HSL");
    }
    if used(&["ColorGradeShadowSat", "ColorGradeMidtoneSat", "ColorGradeHighlightSat", "ColorGradeGlobalSat", "SplitToningShadowSaturation", "SplitToningHighlightSaturation"]) {
        out.skipped.push("colour grading");
    }
    if d.lists
        .iter()
        .any(|l| l.starts_with("MaskGroupBasedCorrections") || l.starts_with("PaintBasedCorrections") || l.starts_with("GradientBasedCorrections") || l.starts_with("CircularGradientBasedCorrections"))
    {
        out.skipped.push("masks");
    }
    if d.text("HasCrop") == Some("True") || used(&["CropAngle"]) {
        out.skipped.push("crop");
    }
    if d.text("LensProfileEnable") == Some("1") || used(&["LensManualDistortionAmount", "PerspectiveVertical", "PerspectiveHorizontal"]) {
        out.skipped.push("lens and perspective corrections");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const XMP: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
        crs:WhiteBalance="Custom" crs:Temperature="5650" crs:Tint="+15" crs:Exposure2012="+0.65" crs:Contrast2012="+20"
        crs:Highlights2012="-62" crs:Shadows2012="+41" crs:Clarity2012="+15" crs:Vibrance="+22" crs:Saturation="-6"
        crs:PostCropVignetteAmount="-18" crs:HasCrop="True" crs:HueAdjustmentOrange="-8" crs:ToneCurveName2012="Medium Contrast"/></rdf:RDF></x:xmpmeta>"#;

    #[test]
    fn maps_the_basic_panel_onto_one_layer() {
        let d = facet_image::lightroom::parse(XMP).unwrap();
        let out = translate(&d, true);
        let layer = out.layer.unwrap();
        assert_eq!(layer.name, LAYER);
        let [Operation::Primaries(p), Operation::Photo(ph)] = &layer.operations[..] else { panic!("{:?}", layer.operations) };
        assert!((p.exposure - 0.65).abs() < 1e-6 && (p.contrast - 1.1).abs() < 1e-6 && (p.saturation - 0.94).abs() < 1e-6);
        // A RAW photo's warmth goes to its RAW white balance, not the grade.
        assert_eq!(p.temperature, 6500.0);
        assert_eq!(out.white_balance, Some(WhiteBalance::Temperature { kelvin: 5650.0, tint: 10.0 }));
        assert!((ph.highlights + 0.62).abs() < 1e-6 && (ph.shadows - 0.41).abs() < 1e-6 && (ph.clarity - 0.15).abs() < 1e-6);
        assert!((ph.vibrance - 0.22).abs() < 1e-6 && (ph.vignette + 0.18).abs() < 1e-6);
        assert_eq!(out.skipped, vec!["tone curve", "HSL", "crop"]);
    }

    #[test]
    fn rendered_photos_get_relative_warmth_and_as_shot_stays_as_shot() {
        let d = facet_image::lightroom::parse(&XMP.replace(r#"crs:WhiteBalance="Custom""#, r#"crs:WhiteBalance="As Shot" crs:IncrementalTemperature="+20""#)).unwrap();
        assert_eq!(translate(&d, true).white_balance, None);
        let out = translate(&d, false);
        let Operation::Primaries(p) = &out.layer.unwrap().operations[0] else { panic!() };
        assert_eq!(p.temperature, 7100.0);
        assert_eq!(out.white_balance, None);
    }

    #[test]
    fn untouched_settings_add_nothing() {
        let d = facet_image::lightroom::parse(r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ProcessVersion="15.4" crs:Exposure2012="0.00" crs:WhiteBalance="As Shot" crs:Temperature="5200" crs:Tint="0" crs:ToneCurveName2012="Linear"/></rdf:RDF></x:xmpmeta>"#).unwrap();
        assert_eq!(translate(&d, true), Imported::default());
    }
}
