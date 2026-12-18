//! OpenFX effects on clips (shared by the Facet app, its exports and
//! facet_render): plugins are found and loaded on request (they
//! are third-party code), instances are kept per clip and effect, and a
//! frame runs through a clip's enabled effects before the grade.

use facet_core::frame::{Frame, PixelData, SignalDecode};
use crate::{Instance, ParamValue, Plugin};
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
        for b in crate::find_bundles(&crate::plugin_dirs()) {
            self.load_bundle(&b);
        }
        if self.plugins.is_empty() {
            self.notes.push(format!("No OpenFX plugins found in {}", crate::plugin_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")));
        }
    }

    pub fn load_bundle(&mut self, bundle: &std::path::Path) {
        if self.loaded_bundles.iter().any(|b| b == bundle) {
            return;
        }
        self.loaded_bundles.push(bundle.to_path_buf());
        match crate::load(bundle) {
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
