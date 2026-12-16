//! Media IO for Facet: FFmpeg decode and encode, still images, a frame cache
//! and a background reader for playback. Source media is only ever read.
//!
//! Decoded frames keep their code values (see facet_core::frame); the float
//! YUV to RGB conversion happens in the colour pipeline so nothing clips.

pub mod cache;
pub mod convert;
pub mod decode;
pub mod encode;
pub mod reader;
pub mod still;

use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("FFmpeg: {0}")]
    Ffmpeg(#[from] ffmpeg_next::Error),
    #[error("image: {0}")]
    Image(#[from] image::ImageError),
    #[error("{0}")]
    Other(String),
}

/// Basic facts about a clip or still.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MediaInfo {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: u64,
    pub codec: String,
    pub pixel_format: String,
    pub is_still: bool,
}

impl MediaInfo {
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            0.0
        } else {
            self.fps_num as f64 / self.fps_den as f64
        }
    }
}

pub const STILL_EXTENSIONS: [&str; 5] = ["png", "tif", "tiff", "exr", "jpg"];
pub const VIDEO_EXTENSIONS: [&str; 6] = ["mov", "mp4", "mxf", "mkv", "m4v", "avi"];

pub fn is_still(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).map(|e| STILL_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str())).unwrap_or(false)
}

/// Initialise FFmpeg once and keep it quiet (no network protocols are used).
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = ffmpeg_next::init();
        ffmpeg_next::util::log::set_level(ffmpeg_next::util::log::Level::Error);
    });
}
