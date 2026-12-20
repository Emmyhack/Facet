//! The clip effects runner with facet_ofx's test plugin.
#![cfg(not(windows))]

use facet_core::frame::{Frame, PixelData, SignalDecode};
use facet_ofx::effects::Effects;
use facet_project::{EffectParam, EffectSpec};
use std::path::PathBuf;

/// facet_ofx's test plugin, built with the system C compiler.
fn test_bundle(dir: &std::path::Path) -> Option<PathBuf> {
    let ofx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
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

#[test]
fn frames_run_through_a_clips_effects() {
    let dir = std::env::temp_dir().join(format!("facet_ofx_effects_{}", std::process::id()));
    let Some(bundle) = test_bundle(&dir) else {
        eprintln!("SKIPPING: no C compiler");
        return;
    };
    let mut fx = Effects::default();
    fx.load_bundle(&bundle);
    let plugin = fx.plugins.get("org.facet.test.Gain").cloned().expect("loaded");
    let mut spec = Effects::spec(&plugin);
    // 10 bit full range codes: the effect sees the decoded signal.
    let (w, h) = (4u32, 3u32);
    let codes: Vec<u16> = (0..w * h).flat_map(|i| [(i * 40) as u16, 100, 1023, 1023]).collect();
    let frame = Frame { width: w, height: h, data: PixelData::U16(codes), decode: SignalDecode::full_rgb(10) };
    assert!(fx.apply(1, &[], &frame, 0.0).is_none());

    let out = fx.apply(1, std::slice::from_ref(&spec), &frame, 0.0).unwrap().unwrap();
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (frame.signal_at(x, y), out.signal_at(x, y));
            assert!((0..3).all(|c| (b[c] - a[c] * 2.0).abs() < 1e-5), "default gain 2 at {x},{y}: {a:?} {b:?}");
        }
    }
    // Parameters from the spec; turning the effect off skips it.
    spec.params.insert("gain".into(), EffectParam::Numbers(vec![0.5]));
    spec.params.insert("channel".into(), EffectParam::Ints(vec![3]));
    let out = fx.apply(1, std::slice::from_ref(&spec), &frame, 1.0).unwrap().unwrap();
    let (a, b) = (frame.signal_at(3, 2), out.signal_at(3, 2));
    assert!((b[2] - a[2] * 0.5).abs() < 1e-5 && (b[0] - a[0]).abs() < 1e-6, "{a:?} {b:?}");
    spec.enabled = false;
    assert!(fx.apply(1, std::slice::from_ref(&spec), &frame, 0.0).is_none());
    // A missing plugin is an error that names the effect.
    let missing =
        EffectSpec { plugin: "org.nowhere".into(), bundle: dir.join("none"), label: "Gone".into(), enabled: true, params: Default::default(), after: false, tracks: Vec::new(), holds: Vec::new() };
    assert!(fx.apply(2, &[missing], &frame, 0.0).unwrap().unwrap_err().contains("Gone"));
    // After the grade: skipped by `apply`, run by `apply_after` on RGBA.
    let mut after = Effects::spec(&plugin);
    after.after = true;
    let both = vec![spec.clone(), after];
    assert!(fx.apply(3, &both, &frame, 0.0).is_none(), "the before effect is off, the other runs after");
    let graded: Vec<f32> = (0..w * h).flat_map(|i| [i as f32 / 20.0, 0.25, 0.5, 1.0]).collect();
    let out = fx.apply_after(3, &both, &graded, w, h, 0.0).unwrap().unwrap();
    assert!(out.chunks_exact(4).zip(graded.chunks_exact(4)).all(|(o, g)| (0..3).all(|c| (o[c] - g[c] * 2.0).abs() < 1e-6)));
    assert!(fx.apply_after(3, &both[..1], &graded, w, h, 0.0).is_none());
    // Keyframed gain: 1 at frame 0, 3 at frame 10; time is the clip frame.
    let mut anim = Effects::spec(&plugin);
    anim.set_key("gain", &EffectParam::Numbers(vec![1.0]), 0);
    anim.set_key("gain", &EffectParam::Numbers(vec![3.0]), 10);
    for (t, g) in [(0.0, 1.0f32), (5.0, 2.0), (10.0, 3.0), (40.0, 3.0)] {
        let out = fx.apply(4, std::slice::from_ref(&anim), &frame, t).unwrap().unwrap();
        let (a, b) = (frame.signal_at(1, 1), out.signal_at(1, 1));
        assert!((b[0] - a[0] * g).abs() < 1e-5, "frame {t}: {a:?} {b:?}");
    }
    // Keyframed choice: Red until frame 10, then Blue (gain 2 on that channel only).
    let mut step = Effects::spec(&plugin);
    step.set_key("channel", &EffectParam::Ints(vec![1]), 0);
    step.set_key("channel", &EffectParam::Ints(vec![3]), 10);
    for (t, red, blue) in [(0.0, 2.0f32, 1.0f32), (9.0, 2.0, 1.0), (10.0, 1.0, 2.0), (40.0, 1.0, 2.0)] {
        let out = fx.apply(5, std::slice::from_ref(&step), &frame, t).unwrap().unwrap();
        let (a, b) = (frame.signal_at(3, 2), out.signal_at(3, 2));
        assert!((b[0] - a[0] * red).abs() < 1e-5 && (b[2] - a[2] * blue).abs() < 1e-5 && (b[1] - a[1]).abs() < 1e-6, "frame {t}: {a:?} {b:?}");
    }
    std::fs::remove_dir_all(dir).ok();
}
