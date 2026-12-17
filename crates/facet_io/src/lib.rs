//! Media IO for Facet: FFmpeg decode and encode, a frame cache and a
//! background reader for playback (stills come from facet_image as one frame
//! clips). Source media is only ever read.
//!
//! Decoded frames keep their code values (see facet_core::frame); the float
//! YUV to RGB conversion happens in the colour pipeline so nothing clips.

pub mod cache;
pub mod convert;
pub mod decode;
pub mod encode;
pub mod proxy;
pub mod reader;

use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("FFmpeg: {0}")]
    Ffmpeg(#[from] ffmpeg_next::Error),
    #[error("{0}")]
    Image(#[from] facet_image::ImageError),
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
    /// The stream's transfer characteristic tag, when it is an HDR one.
    pub hdr: Option<HdrTransfer>,
}

/// HDR transfer characteristics a video stream can declare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrTransfer {
    Pq,
    Hlg,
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

pub const STILL_EXTENSIONS: [&str; 37] = facet_image::EXTENSIONS;
pub const VIDEO_EXTENSIONS: [&str; 6] = ["mov", "mp4", "mxf", "mkv", "m4v", "avi"];

pub fn is_still(path: &Path) -> bool {
    facet_image::is_still(path)
}

/// Initialise FFmpeg once and keep it quiet (no network protocols are used).
/// MediaInfo for a still (a one frame clip).
pub fn still_media_info(i: &facet_image::StillInfo) -> MediaInfo {
    let depth = if i.float { "32 bit float".to_string() } else { format!("{} bit", i.bit_depth) };
    MediaInfo { width: i.width, height: i.height, fps_num: 24, fps_den: 1, frame_count: 1, codec: format!("{:?}", i.format).to_uppercase(), pixel_format: depth, is_still: true, hdr: None }
}

pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = ffmpeg_next::init();
        ffmpeg_next::util::log::set_level(ffmpeg_next::util::log::Level::Error);
    });
}
