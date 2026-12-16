//! The .facet project: clips, their input transforms, and one grade per clip.
//!
//! Serialised as JSON with a schema version. Loading runs the value through
//! [`migrate`] first, so every schema change ships with a migration and old
//! projects keep opening. This is also the format Prism reads (v0.3).

mod history;
pub use history::History;

use facet_colour::{InputTransform, OutputTransform};
use facet_core::Grade;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Current schema version written by this build.
pub const SCHEMA_VERSION: u32 = 1;
pub const EXTENSION: &str = "facet";

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("could not read or write {path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("not a valid Facet project: {0}")]
    Json(#[from] serde_json::Error),
    #[error("project has no schema_version")]
    NoVersion,
    #[error("project was saved by a newer Facet (schema {found}, this build reads up to {SCHEMA_VERSION})")]
    TooNew { found: u64 },
}

pub type ClipId = u64;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClipMetadata {
    pub width: u32,
    pub height: u32,
    /// Frame rate as a rational.
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: u64,
    pub codec: String,
    pub pixel_format: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: ClipId,
    /// Source media. Never modified.
    pub path: PathBuf,
    #[serde(default)]
    pub input_transform: InputTransform,
    #[serde(default)]
    pub metadata: ClipMetadata,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub schema_version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub output_transform: OutputTransform,
    #[serde(default)]
    pub clips: Vec<Clip>,
    /// One grade per clip, keyed by clip id.
    #[serde(default)]
    pub grades: BTreeMap<ClipId, Grade>,
    #[serde(default)]
    pub next_id: u64,
}

impl Default for Project {
    fn default() -> Self {
        Project {
            schema_version: SCHEMA_VERSION,
            name: "Untitled".into(),
            output_transform: OutputTransform::Rec709,
            clips: Vec::new(),
            grades: BTreeMap::new(),
            next_id: 1,
        }
    }
}

impl Project {
    /// A fresh id for clips and layers (unique within the project).
    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        id
    }

    pub fn add_clip(&mut self, path: PathBuf, input_transform: InputTransform, metadata: ClipMetadata) -> ClipId {
        let id = self.alloc_id();
        self.clips.push(Clip { id, path, input_transform, metadata });
        self.grades.insert(id, Grade::default());
        id
    }

    pub fn clip(&self, id: ClipId) -> Option<&Clip> {
        self.clips.iter().find(|c| c.id == id)
    }

    pub fn clip_mut(&mut self, id: ClipId) -> Option<&mut Clip> {
        self.clips.iter_mut().find(|c| c.id == id)
    }

    pub fn grade(&self, id: ClipId) -> Option<&Grade> {
        self.grades.get(&id)
    }

    pub fn grade_mut(&mut self, id: ClipId) -> &mut Grade {
        self.grades.entry(id).or_default()
    }

    pub fn to_json(&self) -> Result<String, ProjectError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(text: &str) -> Result<Project, ProjectError> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        let value = migrate(value)?;
        Ok(serde_json::from_value(value)?)
    }

    /// Save atomically: write a temporary file next to the target, then rename.
    pub fn save(&self, path: &Path) -> Result<(), ProjectError> {
        let io = |source| ProjectError::Io { path: path.to_path_buf(), source };
        let json = self.to_json()?;
        let tmp = path.with_extension("facet.tmp");
        std::fs::write(&tmp, json).map_err(io)?;
        std::fs::rename(&tmp, path).map_err(io)
    }

    pub fn load(path: &Path) -> Result<Project, ProjectError> {
        let text = std::fs::read_to_string(path).map_err(|source| ProjectError::Io { path: path.to_path_buf(), source })?;
        Project::from_json(&text)
    }
}

/// A schema migration: takes a project at version N and returns version N + 1.
type Migration = fn(serde_json::Value) -> serde_json::Value;

/// Migrations indexed by the version they upgrade from. Index 0 upgrades the
/// pre-release format (no layer ids) to schema 1.
const MIGRATIONS: &[Migration] = &[migrate_0_to_1];

/// Upgrade a project JSON value to [`SCHEMA_VERSION`].
pub fn migrate(mut value: serde_json::Value) -> Result<serde_json::Value, ProjectError> {
    let mut version = value.get("schema_version").and_then(|v| v.as_u64()).ok_or(ProjectError::NoVersion)?;
    if version > SCHEMA_VERSION as u64 {
        return Err(ProjectError::TooNew { found: version });
    }
    while version < SCHEMA_VERSION as u64 {
        value = MIGRATIONS[version as usize](value);
        version += 1;
        value["schema_version"] = version.into();
    }
    Ok(value)
}

/// Schema 0 (development builds) stored grades as a bare list of layers and
/// had no layer ids. Schema 1 wraps them in `{ "layers": [...] }` with ids.
fn migrate_0_to_1(mut v: serde_json::Value) -> serde_json::Value {
    let mut next_id = v.get("next_id").and_then(|n| n.as_u64()).unwrap_or(1);
    if let Some(grades) = v.get_mut("grades").and_then(|g| g.as_object_mut()) {
        for grade in grades.values_mut() {
            if grade.is_array() {
                let layers = grade.take();
                *grade = serde_json::json!({ "layers": layers });
            }
            if let Some(layers) = grade.get_mut("layers").and_then(|l| l.as_array_mut()) {
                for layer in layers {
                    if layer.get("id").is_none() {
                        layer["id"] = next_id.into();
                        next_id += 1;
                    }
                }
            }
        }
    }
    v["next_id"] = next_id.into();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_core::grade::{Layer, Operation, Primaries};

    fn sample() -> Project {
        let mut p = Project::default();
        let id = p.add_clip("/media/A001.mov".into(), InputTransform::LogC4Awg4, ClipMetadata { width: 1920, height: 1080, fps_num: 24000, fps_den: 1001, ..Default::default() });
        let lid = p.alloc_id();
        p.grade_mut(id).layers.push(Layer { id: lid, operations: vec![Operation::Primaries(Primaries { exposure: 0.5, ..Default::default() })], ..Default::default() });
        p
    }

    #[test]
    fn save_and_load_round_trip() {
        let p = sample();
        let dir = std::env::temp_dir().join(format!("facet_project_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.facet");
        p.save(&path).unwrap();
        let back = Project::load(&path).unwrap();
        assert_eq!(p, back);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_newer_schema_and_missing_version() {
        let mut v = serde_json::to_value(sample()).unwrap();
        v["schema_version"] = (SCHEMA_VERSION as u64 + 1).into();
        assert!(matches!(Project::from_json(&v.to_string()), Err(ProjectError::TooNew { .. })));
        v.as_object_mut().unwrap().remove("schema_version");
        assert!(matches!(Project::from_json(&v.to_string()), Err(ProjectError::NoVersion)));
    }

    #[test]
    fn migrates_schema_0() {
        let old = r#"{
            "schema_version": 0,
            "name": "Old",
            "clips": [{ "id": 1, "path": "/a.mov", "input_transform": "s_log3_s_gamut3_cine" }],
            "grades": { "1": [ { "name": "Base", "operations": [ { "type": "primaries", "exposure": 1.0 } ] } ] },
            "next_id": 2
        }"#;
        let p = Project::from_json(old).unwrap();
        assert_eq!(p.schema_version, SCHEMA_VERSION);
        let g = p.grade(1).unwrap();
        assert_eq!(g.layers.len(), 1);
        assert_eq!(g.layers[0].id, 2);
        assert_eq!(p.next_id, 3);
        assert_eq!(p.clips[0].input_transform, InputTransform::SLog3SGamut3Cine);
    }

    #[test]
    fn ids_are_unique() {
        let mut p = Project::default();
        let a = p.alloc_id();
        let b = p.alloc_id();
        assert_ne!(a, b);
    }
}
