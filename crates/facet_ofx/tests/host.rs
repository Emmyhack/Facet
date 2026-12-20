//! The host against a plugin built from the official OpenFX headers: a
//! bundle is compiled with the system C compiler, loaded, described and
//! rendered. Not on Windows: the test plugins build with a Unix C compiler.
#![cfg(not(windows))]

use facet_ofx::{load, Instance, ParamKind, ParamValue};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Build tests/plugin/gain.c into a bundle; None without a C compiler.
fn build_bundle(dir: &Path) -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let arch = if cfg!(target_os = "macos") {
        "MacOS"
    } else if cfg!(target_arch = "aarch64") {
        "Linux-aarch64"
    } else {
        "Linux-x86-64"
    };
    let bundle = dir.join("TestGain.ofx.bundle");
    let bin_dir = bundle.join("Contents").join(arch);
    std::fs::create_dir_all(&bin_dir).ok()?;
    let out = bin_dir.join("TestGain.ofx");
    let mut cmd = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cmd.arg("-shared").arg("-fPIC").arg("-O1").arg("-I").arg(root.join("openfx/include")).arg(root.join("tests/plugin/gain.c")).arg("-o").arg(&out);
    if cfg!(target_os = "macos") {
        cmd.arg("-undefined").arg("error");
    } else {
        cmd.arg("-lpthread");
    }
    match cmd.output() {
        Ok(o) if o.status.success() => Some(bundle),
        Ok(o) => panic!("test plugin did not build: {}", String::from_utf8_lossy(&o.stderr)),
        Err(e) => {
            eprintln!("SKIPPING: no C compiler ({e})");
            None
        }
    }
}

#[test]
fn hosts_a_plugin_built_from_the_official_headers() {
    let dir = std::env::temp_dir().join(format!("facet_ofx_{}", std::process::id()));
    let Some(bundle) = build_bundle(&dir) else { return };
    assert_eq!(facet_ofx::find_bundles(std::slice::from_ref(&dir)), std::slice::from_ref(&bundle));

    let (plugins, skipped) = load(&bundle).unwrap();
    assert_eq!(plugins.len(), 1);
    assert_eq!(skipped.len(), 1, "{skipped:?}");
    assert!(skipped[0].contains("not an image effect"));
    let p = &plugins[0];
    assert_eq!((p.id.as_str(), p.label.as_str(), p.group.as_str(), p.version), ("org.facet.test.Gain", "Test Gain", "Facet Tests", (1, 2)));
    let kinds: Vec<(&str, ParamKind)> = p.params.iter().map(|i| (i.name.as_str(), i.kind)).collect();
    assert_eq!(kinds, [("gain", ParamKind::Double(1)), ("invert", ParamKind::Bool), ("channel", ParamKind::Choice), ("tint", ParamKind::Colour(3))], "the group is not shown");
    let gain = &p.params[0];
    assert_eq!((gain.label.as_str(), &gain.default, gain.range[0]), ("Gain", &ParamValue::Numbers(vec![2.0]), (0.0, 4.0)));
    assert_eq!(p.params[2].options, ["All", "Red", "Green", "Blue"]);

    let mut inst = Instance::new(p.clone()).unwrap();
    assert!(facet_ofx::take_messages().iter().any(|m| m == "Log: created gain with 42"));
    // A 3 x 2 frame, top row first, with distinct rows.
    let (w, h) = (3u32, 2u32);
    let frame: Vec<f32> = (0..w * h).flat_map(|i| [0.1 * (i + 1) as f32, 0.05, 0.2, 1.0]).collect();
    let out = inst.render(&frame, w, h, 0.0).unwrap();
    for (a, b) in frame.chunks(4).zip(out.chunks(4)) {
        assert!((b[0] - a[0] * 2.0).abs() < 1e-6 && (b[1] - a[1] * 2.0).abs() < 1e-6 && b[3] == 1.0, "{a:?} {b:?}");
    }

    inst.set("gain", &ParamValue::Numbers(vec![0.5])).unwrap();
    inst.set("invert", &ParamValue::Ints(vec![1])).unwrap();
    inst.set("channel", &ParamValue::Ints(vec![1])).unwrap();
    assert!(inst.set("gain", &ParamValue::Ints(vec![1])).is_err());
    assert!(inst.set("missing", &ParamValue::Ints(vec![1])).is_err());
    assert_eq!(inst.get("gain"), Some(ParamValue::Numbers(vec![0.5])));
    let out = inst.render(&frame, w, h, 1.0).unwrap();
    for (a, b) in frame.chunks(4).zip(out.chunks(4)) {
        assert!((b[0] - (1.0 - a[0] * 0.5)).abs() < 1e-6 && b[1] == a[1] && b[2] == a[2], "red only: {a:?} {b:?}");
    }

    // A bigger frame across the plugin's threads, and a second instance.
    let mut other = Instance::new(p.clone()).unwrap();
    let big: Vec<f32> = (0..64 * 48 * 4).map(|i| (i % 97) as f32 / 97.0).collect();
    let out = other.render(&big, 64, 48, 0.0).unwrap();
    assert!(big.chunks(4).zip(out.chunks(4)).all(|(a, b)| (b[2] - a[2] * 2.0).abs() < 1e-5));
    assert!(other.render(&big, 64, 47, 0.0).is_err(), "size mismatch");
    drop(inst);
    drop(other);
    std::fs::remove_dir_all(dir).ok();
}

/// Build tests/plugin/metal_gain.m into a bundle (macOS); None without a
/// compiler.
#[cfg(target_os = "macos")]
fn build_metal_bundle(dir: &Path) -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bundle = dir.join("TestMetal.ofx.bundle");
    let bin_dir = bundle.join("Contents").join("MacOS");
    std::fs::create_dir_all(&bin_dir).ok()?;
    let out = bin_dir.join("TestMetal.ofx");
    let mut cmd = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cmd.args(["-shared", "-fPIC", "-O1", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", "-undefined", "error", "-I"])
        .arg(root.join("openfx/include"))
        .arg(root.join("tests/plugin/metal_gain.m"))
        .arg("-o")
        .arg(&out);
    match cmd.output() {
        Ok(o) if o.status.success() => Some(bundle),
        Ok(o) => panic!("Metal test plugin did not build: {}", String::from_utf8_lossy(&o.stderr)),
        Err(e) => {
            eprintln!("SKIPPING: no compiler ({e})");
            None
        }
    }
}

#[test]
#[cfg(target_os = "macos")]
fn hosts_a_metal_only_plugin() {
    let dir = std::env::temp_dir().join(format!("facet_ofx_metal_{}", std::process::id()));
    let Some(bundle) = build_metal_bundle(&dir) else { return };
    let (plugins, skipped) = load(&bundle).unwrap();
    // A plugin that needs OpenGL is skipped, and says why.
    assert!(skipped.iter().any(|s| s.contains("org.facet.test.GLOnly") && s.contains("OpenGL")), "{skipped:?}");
    if !facet_ofx::metal::available() {
        eprintln!("SKIPPING: no Metal device");
        assert!(plugins.is_empty(), "a Metal only plugin needs a Metal device");
        return;
    }
    assert_eq!(plugins.len(), 2, "{skipped:?}");
    let ids: Vec<&str> = plugins.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, ["org.facet.test.MetalGain", "org.facet.test.MetalTexture"]);
    // The same picture through Metal buffers and through Metal textures.
    for p in &plugins {
        assert!(p.metal_only);
        let mut inst = Instance::new(p.clone()).unwrap();
        // 5 x 4, top row first: green comes back as the row's height
        // measured from the bottom (OFX coordinates), so the top row is near 1.
        let (w, h) = (5u32, 4u32);
        let frame: Vec<f32> = (0..w * h).flat_map(|i| [0.01 * i as f32, 0.0, 0.3, 0.75]).collect();
        for (gain, t) in [(2.0f32, 0.0), (0.5, 1.0)] {
            inst.set("gain", &ParamValue::Numbers(vec![f64::from(gain)])).unwrap();
            let out = inst.render(&frame, w, h, t).unwrap_or_else(|e| panic!("{}: {e}", p.id));
            for (i, (a, b)) in frame.chunks(4).zip(out.chunks(4)).enumerate() {
                let row = i as u32 / w;
                let up = ((h - 1 - row) as f32 + 0.5) / h as f32;
                assert!((b[0] - a[0] * gain).abs() < 1e-6 && (b[2] - a[2] * gain).abs() < 1e-6, "{} gain {gain}: {a:?} {b:?}", p.id);
                assert!((b[1] - up).abs() < 1e-6 && b[3] == a[3], "{} row {row}: {b:?}", p.id);
            }
        }
        // Many frames back to back: each waits for its own GPU work.
        let big: Vec<f32> = (0..256 * 128 * 4).map(|i| (i % 89) as f32 / 89.0).collect();
        for _ in 0..8 {
            let out = inst.render(&big, 256, 128, 0.0).unwrap();
            assert!(big.chunks(4).zip(out.chunks(4)).all(|(a, b)| (b[0] - a[0] * 0.5).abs() < 1e-6), "{}", p.id);
        }
    }
    std::fs::remove_dir_all(dir).ok();
}
