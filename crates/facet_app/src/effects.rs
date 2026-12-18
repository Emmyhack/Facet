//! OpenFX effects on clips: plugins are found and loaded on request (they
//! are third-party code), instances are kept per clip and effect, and a
//! frame runs through a clip's enabled effects before the grade.

use facet_core::frame::{Frame, PixelData, SignalDecode};
use facet_ofx::{Instance, ParamValue, Plugin};
use facet_project::{EffectParam, EffectSpec};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub fn to_ofx(v: &EffectParam) -> ParamValue {
    match v {
        EffectParam::Numbers(n) => ParamValue::Numbers(n.clone()),
        EffectParam::Ints(i) => ParamValue::Ints(i.clone()),
        EffectParam::Text(t) => ParamValue::Text(t.clone()),
    }
}

pub fn from_ofx(v: &ParamValue) -> EffectParam {
    match v {
        ParamValue::Numbers(n) => EffectParam::Numbers(n.clone()),
        ParamValue::Ints(i) => EffectParam::Ints(i.clone()),
        ParamValue::Text(t) => EffectParam::Text(t.clone()),
    }
}

#[derive(Default)]
pub struct Effects {
    /// Loaded plugins by identifier.
    pub plugins: HashMap<String, Arc<Plugin>>,
    /// Problems found while scanning or loading, for the UI.
    pub notes: Vec<String>,
    pub scanned: bool,
    loaded_bundles: Vec<PathBuf>,
    /// Instances by (owner, effect index).
    instances: HashMap<(u64, usize), Instance>,
}

impl Effects {
    /// Look through the OFX plugin folders and load every bundle.
    pub fn scan(&mut self) {
        self.scanned = true;
        self.notes.clear();
        for b in facet_ofx::find_bundles(&facet_ofx::plugin_dirs()) {
            self.load_bundle(&b);
        }
        if self.plugins.is_empty() {
            self.notes.push(format!("No OpenFX plugins found in {}", facet_ofx::plugin_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")));
        }
    }

    pub fn load_bundle(&mut self, bundle: &std::path::Path) {
        if self.loaded_bundles.iter().any(|b| b == bundle) {
            return;
        }
        self.loaded_bundles.push(bundle.to_path_buf());
        match facet_ofx::load(bundle) {
            Ok((plugins, skipped)) => {
                for p in plugins {
                    self.plugins.insert(p.id.clone(), p);
                }
                self.notes.extend(skipped);
            }
            Err(e) => self.notes.push(e),
        }
    }

    /// The plugin for a spec, loading its bundle if needed.
    pub fn plugin(&mut self, spec: &EffectSpec) -> Option<Arc<Plugin>> {
        if !self.plugins.contains_key(&spec.plugin) {
            self.load_bundle(&spec.bundle);
        }
        self.plugins.get(&spec.plugin).cloned()
    }

    /// A new spec for a plugin, at its defaults.
    pub fn spec(p: &Plugin) -> EffectSpec {
        EffectSpec { plugin: p.id.clone(), bundle: p.bundle.clone(), label: p.label.clone(), enabled: true, params: Default::default() }
    }

    /// Forget an owner's instances (effects removed or reordered).
    pub fn reset(&mut self, owner: u64) {
        self.instances.retain(|(o, _), _| *o != owner);
    }

    /// Run `frame` through the enabled effects. None when there are none
    /// to run; errors name the effect.
    pub fn apply(&mut self, owner: u64, effects: &[EffectSpec], frame: &Frame, time: f64) -> Option<Result<Frame, String>> {
        if !effects.iter().any(|e| e.enabled) {
            return None;
        }
        let (w, h) = (frame.width, frame.height);
        let mut rgba: Vec<f32> = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let s = frame.signal_at(x, y);
                rgba.extend_from_slice(&[s[0], s[1], s[2], 1.0]);
            }
        }
        for (i, spec) in effects.iter().enumerate().filter(|(_, e)| e.enabled) {
            let r = (|| {
                let plugin = self.plugin(spec).ok_or_else(|| format!("{}: plugin {} not found", spec.label, spec.plugin))?;
                let key = (owner, i);
                if self.instances.get(&key).is_none_or(|inst| inst.plugin().id != spec.plugin) {
                    self.instances.insert(key, Instance::new(plugin.clone())?);
                }
                let inst = self.instances.get_mut(&key).unwrap();
                for info in &plugin.params {
                    let v = spec.params.get(&info.name).map(to_ofx).unwrap_or_else(|| info.default.clone());
                    inst.set(&info.name, &v).map_err(|e| format!("{}: {e}", spec.label))?;
                }
                inst.render(&rgba, w, h, time)
            })();
            match r {
                Ok(out) => rgba = out,
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(Frame { width: w, height: h, data: PixelData::F32(rgba), decode: SignalDecode::FLOAT_RGB }))
    }
}

#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;
    use facet_core::frame::SignalDecode;

    /// facet_ofx's test plugin, built with the system C compiler.
    fn test_bundle(dir: &std::path::Path) -> Option<PathBuf> {
        let ofx = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../facet_ofx");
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
        let dir = std::env::temp_dir().join(format!("facet_app_ofx_{}", std::process::id()));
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
        let missing = EffectSpec { plugin: "org.nowhere".into(), bundle: dir.join("none"), label: "Gone".into(), enabled: true, params: Default::default() };
        assert!(fx.apply(2, &[missing], &frame, 0.0).unwrap().unwrap_err().contains("Gone"));
        std::fs::remove_dir_all(dir).ok();
    }
}
