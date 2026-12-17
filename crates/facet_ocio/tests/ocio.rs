//! OCIO transforms baked to LUTs reproduce Facet's own transforms where both
//! describe the same thing (a small config built from OCIO's builtins).

use facet_colour::{InputTransform, OutputTransform};
use facet_ocio::Config;
use std::path::Path;

fn config() -> Config {
    Config::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/test_config.ocio")).unwrap()
}

#[test]
fn lists_spaces_displays_views() {
    let c = config();
    assert_eq!(c.reference, "ACES2065-1");
    let names: Vec<String> = c.spaces().into_iter().map(|s| s.0).collect();
    assert!(names.contains(&"sRGB".to_string()) && names.contains(&"ACEScct".to_string()));
    assert_eq!(c.displays(), ["sRGB"]);
    assert_eq!(c.views("sRGB"), ["Raw sRGB", "Log"]);
    assert!(Config::load(Path::new("/nonexistent.ocio")).is_err());
}

#[test]
fn input_lut_matches_facet_srgb_input() {
    let c = config();
    let lut = c.bake_input("sRGB").unwrap();
    let facet = InputTransform::Srgb.prepare();
    let mut worst = 0.0f32;
    for i in 0..500 {
        let t = i as f32 / 499.0;
        let s = [t, (t * 7.3).fract(), (t * 3.1 + 0.2).fract()];
        let (a, b) = (lut.apply(s), facet.apply(s));
        for c in 0..3 {
            worst = worst.max((a[c] - b[c]).abs());
        }
    }
    println!("OCIO sRGB input vs Facet: worst ACEScct difference {worst:.5}");
    // Lattice interpolation of the sRGB curve near black dominates.
    assert!(worst < 4e-3, "{worst}");
    // ACEScct input is the identity on Facet's working space.
    let cct = c.bake_input("ACEScct").unwrap();
    let p = [0.3, 0.45, 0.6];
    let q = cct.apply(p);
    assert!(p.iter().zip(q).all(|(a, b)| (a - b).abs() < 1e-4), "{q:?}");
}

#[test]
fn display_view_becomes_the_output_transform() {
    use facet_core::grade::{Layer, LutOp, LutSpace, Operation, Primaries};
    use facet_core::Grade;
    let c = config();
    let lut = std::sync::Arc::new(c.bake_display("sRGB", "Raw sRGB", OutputTransform::Srgb).unwrap());
    let display = Layer { operations: vec![Operation::Lut(LutOp { source: "OCIO".into(), space: LutSpace::Display, lut })], ..Default::default() };
    let look = Layer { operations: vec![Operation::Primaries(Primaries { exposure: 0.4, ..Default::default() })], ..Default::default() };
    let with_ocio = facet_colour::Pipeline::with_input(InputTransform::Srgb.prepare(), &Grade { layers: vec![look.clone(), display.clone()] }, OutputTransform::Srgb);
    let facet = facet_colour::Pipeline::with_input(InputTransform::Srgb.prepare(), &Grade { layers: vec![look] }, OutputTransform::Srgb);
    // The display layer moved into the output stage.
    assert!(with_ocio.output.lut.is_some());
    // The OCIO "Raw sRGB" view is Facet's own sRGB output, so both render alike.
    let mut worst = 0.0f32;
    for i in 0..600 {
        let t = i as f32 / 599.0;
        let s = [t, (t * 7.3).fract(), (t * 3.1 + 0.2).fract()];
        let (a, b) = (with_ocio.process(s), facet.process(s));
        for c in 0..3 {
            if (0.0..=1.0).contains(&b[c]) && (a[c] - b[c]).abs() > worst {
                worst = (a[c] - b[c]).abs();
            }
        }
    }
    println!("OCIO sRGB view vs Facet sRGB output: worst display difference {worst:.5}");
    // Under 2 code values in 8 bit even at the sRGB gamut's edge.
    assert!(worst < 0.01, "{worst}");
    // Near neutral colours (most of a picture): under one 8 bit code value.
    let mut neutral = 0.0f32;
    for i in 0..600 {
        let t = i as f32 / 599.0;
        let g = 0.05 + 0.9 * t;
        let s = [g + 0.04 * (t * 91.0).sin(), g + 0.04 * (t * 53.0).cos(), g + 0.04 * (t * 37.0).sin()].map(|v| v.clamp(0.0, 1.0));
        let (a, b) = (with_ocio.process(s), facet.process(s));
        for c in 0..3 {
            if (0.0..=1.0).contains(&b[c]) {
                neutral = neutral.max((a[c] - b[c]).abs());
            }
        }
    }
    println!("near neutral: worst {neutral:.5}");
    assert!(neutral < 1.0 / 255.0, "{neutral}");
    // A different view renders differently: "Log" shows ACEScct itself.
    let log = c.bake_display("sRGB", "Log", OutputTransform::Srgb).unwrap();
    let stage = facet_colour::OutputStage { lut: Some(std::sync::Arc::new(log)), ..OutputTransform::Srgb.prepare() };
    let shown = stage.apply([0.4, 0.4, 0.4]);
    assert!((shown[0] - 0.4).abs() < 1e-3, "{shown:?}");
}

