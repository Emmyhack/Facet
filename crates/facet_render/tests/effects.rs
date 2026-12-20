//! Clip OpenFX effects render in Prism as they do in Facet: the host opens
//! the saved project and its renderer runs the clip's effects before the
//! grade. Without the `ofx` feature a clip with effects is refused rather
//! than rendered differently.

use facet_colour::{InputTransform, OutputTransform};
use facet_core::frame::{Frame, PixelData, SignalDecode};
use facet_core::grade::*;
use facet_project::{ClipMetadata, EffectSpec, Project};
use facet_render::{GradeLibrary, RenderError, Renderer};
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("facet_render_fx_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn source(w: u32, h: u32) -> Frame {
    let codes = (0..w * h).flat_map(|i| [((i * 37) % 1024) as u16, ((i * 11) % 1024) as u16, 700, 1023]).collect();
    Frame { width: w, height: h, data: PixelData::U16(codes), decode: SignalDecode::full_rgb(10) }
}

/// A project whose clip runs `effect` and then an exposure lift.
fn project(media: &Path, effect: EffectSpec) -> Project {
    let mut p = Project { output_transform: OutputTransform::Rec709, ..Default::default() };
    let meta = ClipMetadata { width: 32, height: 16, fps_num: 24, fps_den: 1, frame_count: 10, codec: "prores".into(), pixel_format: "rgb48".into() };
    let id = p.add_clip(media.to_path_buf(), InputTransform::Rec709, meta);
    p.grade_mut(id).layers.push(Layer { id: 1, name: "prim".into(), operations: vec![Operation::Primaries(Primaries { exposure: 0.4, ..Default::default() })], ..Default::default() });
    p.clip_mut(id).unwrap().effects.push(effect);
    p
}

/// facet_ofx's test plugin, built with the system C compiler.
#[cfg(all(feature = "ofx", not(windows)))]
fn test_bundle(dir: &Path) -> Option<PathBuf> {
    let ofx = Path::new(env!("CARGO_MANIFEST_DIR")).join("../facet_ofx");
    let arch = if cfg!(target_os = "macos") {
        "MacOS"
    } else if cfg!(target_arch = "aarch64") {
        "Linux-aarch64"
    } else {
        "Linux-x86-64"
    };
    let bundle = dir.join("TestGain.ofx.bundle");
    let bin = bundle.join("Contents").join(arch);
    std::fs::create_dir_all(&bin).ok()?;
    let status = std::process::Command::new("cc")
        .args(["-shared", "-fPIC", "-O1", "-I"])
        .arg(ofx.join("openfx/include"))
        .arg(ofx.join("tests/plugin/gain.c"))
        .arg("-o")
        .arg(bin.join("TestGain.ofx"))
        .status()
        .ok()?;
    status.success().then_some(bundle)
}

#[cfg(all(feature = "ofx", not(windows)))]
#[test]
fn clip_effects_render_as_in_facet() {
    use facet_render::{apply_effects, render_cpu};
    let dir = scratch("ofx");
    let Some(bundle) = test_bundle(&dir) else {
        eprintln!("SKIPPING: no C compiler");
        return;
    };
    let media = dir.join("shot.mov");
    let mut params = std::collections::BTreeMap::new();
    params.insert("gain".to_string(), facet_project::EffectParam::Numbers(vec![0.5]));
    let effect = EffectSpec { plugin: "org.facet.test.Gain".into(), bundle, label: "Gain".into(), enabled: true, params, after: false, tracks: Vec::new(), holds: Vec::new() };
    let path = dir.join("p.facet");
    project(&media, effect).save(&path).unwrap();

    let lib = GradeLibrary::open(&path).unwrap();
    let settings = lib.clip_render(&media, 3).expect("clip");
    assert!(settings.uses_effects());
    let frame = source(32, 16);

    // Facet's path: the app's effects runner, then the grade.
    let mut app_fx = facet_ofx::effects::Effects::default();
    let effected = app_fx.apply(9, &settings.effects, &frame, 3.0).unwrap().unwrap();
    let mut plain = settings.clone();
    plain.effects.clear();
    let mut gpu = match Renderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIPPING: no GPU ({e})");
            return;
        }
    };
    let (_, _, want) = gpu.render(&effected, &plain, 3).unwrap();
    // The effect did something: half the signal before the grade.
    let (_, _, ungained) = gpu.render(&frame, &plain, 3).unwrap();
    assert!(want.iter().zip(&ungained).any(|(a, b)| (a - b).abs() > 0.05));

    // Prism's path: the saved project through facet_render.
    let mut prism = Renderer::new().unwrap();
    let (_, _, got) = prism.render(&frame, &settings, 3).unwrap();
    let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst < 1e-4, "GPU differs by {worst}");

    // CPU reference with the effects applied first.
    let mut fx = facet_ofx::effects::Effects::default();
    let pre = apply_effects(&mut fx, &settings, &frame, 3).unwrap().unwrap();
    let (_, _, cpu) = render_cpu(&pre, &settings, 3);
    let (_, _, cpu_facet) = render_cpu(&effected, &plain, 3);
    let worst = cpu_facet.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst < 1e-4, "CPU differs by {worst}");
    // And the GPU render is the CPU reference (display encoded, as in round_trip).
    let worst = got.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst <= 1e-3, "GPU vs CPU reference {worst}");

    // After the grade: the rendered output through the effect (gain 0.5).
    let mut after = settings.clone();
    after.effects[0].after = true;
    let (_, _, graded) = prism.render(&frame, &plain, 3).unwrap();
    let (_, _, got) = prism.render(&frame, &after, 3).unwrap();
    let worst = graded.chunks_exact(4).zip(got.chunks_exact(4)).map(|(g, o)| (0..3).map(|c| (o[c] - g[c] * 0.5).abs()).fold(0.0, f32::max)).fold(0.0, f32::max);
    assert!(worst < 1e-6, "after the grade differs by {worst}");
    let (w, h, cpu) = render_cpu(&frame, &after, 3);
    let cpu_after = facet_render::apply_effects_after(&mut fx, &after, &cpu, w, h, 3).unwrap().unwrap();
    assert!(cpu_after.chunks_exact(4).zip(cpu.chunks_exact(4)).all(|(o, g)| (0..3).all(|c| (o[c] - g[c] * 0.5).abs() < 1e-6)));

    // A missing plugin is an error, not a silently different picture.
    let mut gone = settings.clone();
    gone.effects[0].plugin = "org.nowhere".into();
    assert!(matches!(prism.render(&frame, &gone, 3), Err(RenderError::Effect(_))));
    std::fs::remove_dir_all(dir).ok();
}

#[cfg(not(feature = "ofx"))]
#[test]
fn clip_effects_need_the_ofx_feature() {
    let dir = scratch("noofx");
    let media = dir.join("shot.mov");
    let effect = EffectSpec {
        plugin: "org.facet.test.Gain".into(),
        bundle: dir.join("none"),
        label: "Gain".into(),
        enabled: true,
        params: Default::default(),
        after: false,
        tracks: Vec::new(),
        holds: Vec::new(),
    };
    let path = dir.join("p.facet");
    project(&media, effect).save(&path).unwrap();
    let lib = GradeLibrary::open(&path).unwrap();
    let mut settings = lib.clip_render(&media, 0).unwrap();
    let mut r = match Renderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIPPING: no GPU ({e})");
            return;
        }
    };
    assert!(matches!(r.render(&source(32, 16), &settings, 0), Err(RenderError::NeedsOfx)));
    // Turned off, the clip renders.
    settings.effects[0].enabled = false;
    assert!(r.render(&source(32, 16), &settings, 0).is_ok());
    std::fs::remove_dir_all(dir).ok();
}
