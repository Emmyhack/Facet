//! Smart mask models end to end through ONNX Runtime, with a hand-written
//! test model (red minus blue) installed as the subject model.

use facet_core::matte::SmartKind;
use facet_ml::{testutil::install_test_model, Runtime, SmartModels};

fn runtime() -> Option<&'static Runtime> {
    match Runtime::shared() {
        Ok(r) => Some(r),
        Err(e) => {
            eprintln!("SKIPPING: {e}");
            None
        }
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("facet_ml_{}_{name}", std::process::id()))
}

/// A red disc on a blue background, sRGB, 3 channels.
fn disc(w: u32, h: u32) -> Vec<f32> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f32 / w as f32 - 0.5, (y as f32 / h as f32 - 0.5) * h as f32 / w as f32);
            v.extend_from_slice(if dx * dx + dy * dy < 0.04 { &[0.9, 0.2, 0.1] } else { &[0.1, 0.2, 0.8] });
        }
    }
    v
}

#[test]
fn subject_model_makes_a_matte() {
    let Some(rt) = runtime() else { return };
    let dir = scratch("models");
    install_test_model(&dir, "subject", 64, [10.0, 0.0, -10.0], 0.0).unwrap();
    // A broken manifest for the face model: reported, not fatal.
    std::fs::write(dir.join("face.json"), "{ not json").unwrap();
    let mut models = SmartModels::load(rt, &[dir.clone()]);
    assert!(models.available(SmartKind::Subject) && models.available(SmartKind::Background));
    assert!(!models.available(SmartKind::Face) && !models.available(SmartKind::Sky));
    assert_eq!(models.errors.len(), 1, "{:?}", models.errors);
    println!("{:?}", models.describe());

    let (w, h) = (320, 180);
    let m = models.mattes(&disc(w, h), w, h).unwrap();
    assert_eq!((m.width, m.height), (512, 288), "matte keeps the frame's aspect");
    assert_eq!(m.present, [true, false, false]);
    let centre = m.sample(0, [0.5, 0.5]);
    let corner = m.sample(0, [0.05, 0.05]);
    println!("subject matte: centre {centre:.3}, corner {corner:.3}");
    assert!(centre > 0.99 && corner < 0.01);
}

#[test]
fn no_models_no_feature() {
    let Some(rt) = runtime() else { return };
    let mut models = SmartModels::load(rt, &[scratch("empty")]);
    assert!(!models.any());
    let m = models.mattes(&disc(16, 9), 16, 9).unwrap();
    assert_eq!(m.present, [false; 3]);
}
