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
    let mut models = SmartModels::load(rt, std::slice::from_ref(&dir));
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

#[test]
fn input_size_can_be_changed() {
    let Some(rt) = runtime() else { return };
    // A model exported at a fixed 64 x 64, run at 48 x 80.
    let model = facet_ml::testutil::conv_sigmoid_model(64, [1.0, 0.0, 0.0], 0.0);
    let patched = facet_ml::onnx_patch::set_input_size(&model, 48, 80).expect("patch");
    let mut s = rt.session_with(std::path::Path::new("test.onnx"), Some(&patched), &Default::default()).unwrap();
    let input = ort::value::Tensor::from_array(([1usize, 3, 48, 80], vec![0.5f32; 3 * 48 * 80])).unwrap();
    let out = s.run(ort::inputs![input]).unwrap();
    let (shape, data) = out[0].try_extract_tensor::<f32>().unwrap();
    assert_eq!(shape.iter().copied().collect::<Vec<_>>(), [1, 1, 48, 80]);
    assert!((data[0] - 1.0 / (1.0 + (-0.5f32).exp())).abs() < 1e-6);

    // And through a manifest.
    let dir = scratch("resized");
    install_test_model(&dir, "subject", 64, [10.0, 0.0, -10.0], 0.0).unwrap();
    let m = std::fs::read_to_string(dir.join("subject.json")).unwrap();
    let m = m.replacen('{', "{\"set_input_size\": true,", 1).replace("\"width\": 64", "\"width\": 32").replace("\"height\": 64", "\"height\": 32");
    std::fs::write(dir.join("subject.json"), m).unwrap();
    let mut models = SmartModels::load(rt, std::slice::from_ref(&dir));
    assert!(models.errors.is_empty(), "{:?}", models.errors);
    let mattes = models.mattes(&disc(320, 180), 320, 180).unwrap();
    let (centre, corner) = (mattes.sample(0, [0.5, 0.5]), mattes.sample(0, [0.01, 0.01]));
    assert!(centre > 0.9 && corner < 0.1, "{centre} {corner}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn yunet_outputs_become_face_ellipses() {
    use facet_ml::{face_matte, nms, yunet_decode};
    // Stride 32 on a 640 input: a 20 x 20 grid. One confident face in cell
    // (row 5, col 10), centred half a cell in, 4 x 5 cells in size.
    let cells = 400;
    let (mut cls, mut obj, mut bbox) = (vec![0.0f32; cells], vec![0.0f32; cells], vec![0.0f32; cells * 4]);
    let i = 5 * 20 + 10;
    cls[i] = 0.9;
    obj[i] = 0.9;
    bbox[i * 4..i * 4 + 4].copy_from_slice(&[0.5, 0.5, 4f32.ln(), 5f32.ln()]);
    // A weaker duplicate next door, and a cell below the threshold.
    cls[i + 1] = 0.7;
    obj[i + 1] = 0.7;
    bbox[(i + 1) * 4..(i + 1) * 4 + 4].copy_from_slice(&[-0.4, 0.5, 4f32.ln(), 5f32.ln()]);
    cls[0] = 0.5;
    obj[0] = 0.5;
    let faces = yunet_decode(&cls, &obj, &bbox, 32, 640, 0.6);
    assert_eq!(faces.len(), 2);
    let faces = nms(faces, 0.3);
    assert_eq!(faces.len(), 1);
    let f = faces[0];
    assert!((f.cx - 336.0).abs() < 1e-3 && (f.cy - 176.0).abs() < 1e-3, "{f:?}");
    assert!((f.w - 128.0).abs() < 1e-3 && (f.h - 160.0).abs() < 1e-3 && (f.score - 0.9).abs() < 1e-6);

    let m = face_matte(&faces, 640, 640, 64, 64);
    let at = |x: f32, y: f32| m[((y / 10.0) as usize) * 64 + (x / 10.0) as usize];
    assert!(at(336.0, 170.0) > 0.99, "inside");
    assert!(at(336.0, 30.0) < 0.01 && at(100.0, 176.0) < 0.01, "outside");
    // Soft edge: somewhere between.
    assert!((1..64).any(|k| (0.1..0.9).contains(&at(336.0 + k as f32 * 2.0, 170.0))));
}

#[test]
fn playback_reuses_sky_from_the_previous_frame() {
    use facet_core::frame::Frame;
    use facet_core::matte::LAYERS;
    use facet_ml::pipeline::{Job, MattePipeline, PLAYBACK_REUSE};
    use std::sync::{Arc, Mutex};
    let Some(rt) = runtime() else { return };
    let dir = scratch("reuse");
    // Subject: red minus blue; sky: blue minus red.
    install_test_model(&dir, "subject", 64, [10.0, 0.0, -10.0], 0.0).unwrap();
    install_test_model(&dir, "sky", 64, [-10.0, 0.0, 10.0], 0.0).unwrap();
    let models = SmartModels::load(rt, std::slice::from_ref(&dir));
    assert!(models.available(SmartKind::Subject) && models.available(SmartKind::Sky), "{:?}", models.errors);
    let (w, h) = (96u32, 64u32);
    let rgba = |rgb: Vec<f32>| Arc::new(Frame::from_rgba_f32(w, h, rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 1.0]).collect()));
    let a = rgba(disc(w, h));
    let b = rgba((0..w * h).flat_map(|_| [0.1f32, 0.2, 0.8]).collect());
    let input = facet_colour::InputTransform::Srgb.prepare();
    let needs = [true, false, true];
    let mut pipe = MattePipeline::new(Arc::new(Mutex::new(models)));
    let job = |id, frame: &Arc<Frame>, reuse| Job { id, frame: frame.clone(), input: input.clone(), geometry: None, needs, reuse };
    pipe.submit(job(0, &a, [false; LAYERS]));
    pipe.submit(job(1, &b, PLAYBACK_REUSE));
    pipe.submit(job(2, &b, [false; LAYERS]));
    let first = pipe.recv().unwrap().1.unwrap();
    let reused = pipe.recv().unwrap().1.unwrap();
    let exact = pipe.recv().unwrap().1.unwrap();
    let (subject, sky) = (SmartKind::Subject.layer(), SmartKind::Sky.layer());
    // The reusing frame has its own subject and the previous frame's sky.
    assert_eq!(reused.plane(subject), exact.plane(subject));
    assert_eq!(reused.plane(sky), first.plane(sky));
    assert_ne!(exact.plane(sky), first.plane(sky), "the frames' skies differ");
    std::fs::remove_dir_all(dir).ok();
}
