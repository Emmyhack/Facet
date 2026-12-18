//! The round trip with a host editor (Prism): the timeline a host sends to
//! Facet ("Open in Facet"), and where Facet keeps the grades the host renders.
//!
//! The host writes a `*.facet-timeline.json` file and starts Facet with it.
//! Facet adds one clip per source file, remembers which host clips use it,
//! and keeps its grades in the `.facet` project named in the file. The host
//! watches that project (live link): every save in Facet updates the host.
//! Local files only, no network.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// File name suffix of a timeline sent by a host.
pub const TIMELINE_SUFFIX: &str = ".facet-timeline.json";
pub const TIMELINE_VERSION: u32 = 1;

/// Exact rational time, `value / timescale` seconds (Prism's representation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Time {
    pub value: i64,
    pub timescale: u32,
}

impl Time {
    pub fn seconds(self) -> f64 {
        self.value as f64 / self.timescale.max(1) as f64
    }

    /// The source frame at this time (rounded down), at `fps_num / fps_den`.
    pub fn frame(self, fps_num: u32, fps_den: u32) -> u64 {
        let num = self.value as i128 * fps_num as i128;
        let den = self.timescale.max(1) as i128 * fps_den.max(1) as i128;
        (num.max(0) / den) as u64
    }
}

/// One clip on the host's timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelineClip {
    /// The host's stable clip id.
    pub id: String,
    /// Source media (original, not a proxy).
    pub media: PathBuf,
    pub source_start: Time,
    pub source_duration: Time,
    pub timeline_start: Time,
}

/// What a host sends with "Open in Facet".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelineFile {
    pub version: u32,
    /// The host application ("prism").
    pub source: String,
    pub sequence: String,
    /// The `.facet` project holding the grades; the host watches it.
    pub project: PathBuf,
    pub clips: Vec<TimelineClip>,
}

impl TimelineFile {
    pub fn load(path: &Path) -> Result<TimelineFile, crate::ProjectError> {
        let io = |source| crate::ProjectError::Io { path: path.to_path_buf(), source };
        let t: TimelineFile = serde_json::from_str(&std::fs::read_to_string(path).map_err(io)?)?;
        if t.version > TIMELINE_VERSION {
            return Err(crate::ProjectError::TooNew { found: t.version as u64 });
        }
        Ok(t)
    }

    pub fn save(&self, path: &Path) -> Result<(), crate::ProjectError> {
        std::fs::write(path, serde_json::to_string_pretty(self)?).map_err(|source| crate::ProjectError::Io { path: path.to_path_buf(), source })
    }

    pub fn is_timeline(path: &Path) -> bool {
        path.to_string_lossy().ends_with(TIMELINE_SUFFIX)
    }
}

/// A host clip that uses a Facet clip's source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostClip {
    pub source: String,
    pub id: String,
    pub source_start: Time,
    pub source_duration: Time,
    pub timeline_start: Time,
}
