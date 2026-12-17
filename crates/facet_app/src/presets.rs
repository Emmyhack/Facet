//! Looks saved as presets: layers that apply to video and photos alike
//! (window and qualifier positions are relative to the picture).

use facet_core::grade::Layer;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const EXTENSION: &str = "facetlook";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    pub layers: Vec<Layer>,
}

/// Where presets live: the platform's per user config folder.
pub fn dir() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/Facet/presets")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or(home).join("Facet").join("presets")
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".config")).join("facet").join("presets")
    }
}

impl Preset {
    /// A static look from layers as shown at one frame: keyframes do not
    /// carry over to other clips.
    pub fn from_layers(name: &str, layers: &[Layer], frame: u64) -> Preset {
        let layers = layers
            .iter()
            .map(|l| {
                let mut l = l.at(frame);
                l.tracks.clear();
                l
            })
            .collect();
        Preset { name: name.to_string(), layers }
    }

    pub fn save(&self, dir: &Path) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("{}.{EXTENSION}", crate::naming::sanitize(&self.name)));
        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(&path, json)?;
        Ok(path)
    }

    pub fn load(path: &Path) -> std::io::Result<Preset> {
        let text = std::fs::read_to_string(path)?;
        serde_json::from_str(&text).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

/// Presets in `dir`, by name.
pub fn list(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some(EXTENSION))
        .filter_map(|p| Preset::load(&p).ok().map(|x| (x.name, p)))
        .collect();
    v.sort_by_key(|a| a.0.to_lowercase());
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_core::grade::{Operation, Primaries};

    #[test]
    fn presets_save_list_and_drop_keyframes() {
        let dir = std::env::temp_dir().join(format!("facet_presets_{}", std::process::id()));
        let layer = Layer { operations: vec![Operation::Primaries(Primaries { exposure: 0.0, ..Default::default() })], ..Default::default() };
        // Exposure animated 0 -> 1 over frames 0..10.
        let mut keyed = layer.clone();
        facet_core::anim::key_all(&mut keyed, 0);
        let mut later = keyed.at(10);
        if let Operation::Primaries(p) = &mut later.operations[0] {
            p.exposure = 1.0;
        }
        let shown = keyed.at(10);
        facet_core::anim::record_edit(&mut keyed, &shown, &later, 10, true);
        assert!(!keyed.tracks.is_empty());
        let p = Preset::from_layers("Warm / punchy", &[keyed], 10);
        assert!(p.layers[0].tracks.is_empty());
        let Operation::Primaries(pr) = &p.layers[0].operations[0] else { panic!() };
        assert!((pr.exposure - 1.0).abs() < 1e-6);
        let path = p.save(&dir).unwrap();
        assert_eq!(path.file_name().unwrap().to_string_lossy(), "Warm _ punchy.facetlook");
        assert_eq!(list(&dir), vec![("Warm / punchy".to_string(), path.clone())]);
        assert_eq!(Preset::load(&path).unwrap(), p);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
