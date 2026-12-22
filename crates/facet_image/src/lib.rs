//! Still images for Facet: decode and encode JPEG, PNG, WebP, TIFF, EXR and
//! HEIC, with embedded ICC profiles and EXIF/IPTC/XMP metadata.
//!
//! A decoded still is a one frame [`Frame`] holding the file's code values
//! (upright: EXIF orientation is applied). Its colour encoding is described by
//! [`StillInfo::icc_input`], which feeds the pipeline's ICC input transform.
//! Source files are only ever read.

pub mod extended_xmp;
pub mod icc;
pub mod lightroom;
pub mod metadata;
pub mod raw;
pub mod resize;
pub mod sidecar;
#[doc(hidden)]
pub mod testutil;

mod decode;
mod encode;

pub use decode::{load, load_with, probe};
pub use encode::{save, ExportOptions, StillFormat};
pub use metadata::{CameraInfo, Metadata};
pub use raw::{Highlights, RawOptions};
pub use resize::{resize_rgba, Resize};

use facet_colour::IccInput;
use facet_core::frame::Frame;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("image: {0}")]
    Image(#[from] image::ImageError),
    #[error("HEIF: {0}")]
    Heif(String),
    #[error("ICC profile: {0}")]
    Icc(String),
    #[error("metadata: {0}")]
    Metadata(String),
    #[error("encode: {0}")]
    Encode(String),
    #[error("{0}")]
    Unsupported(String),
}

impl From<libheif_rs::HeifError> for ImageError {
    fn from(e: libheif_rs::HeifError) -> Self {
        ImageError::Heif(e.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Jpeg,
    Png,
    Webp,
    Tiff,
    Exr,
    Heic,
    /// Camera RAW (LibRaw).
    Raw,
}

impl Format {
    pub fn from_path(path: &Path) -> Option<Format> {
        let e = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match e.as_str() {
            "jpg" | "jpeg" | "jpe" => Format::Jpeg,
            "png" => Format::Png,
            "webp" => Format::Webp,
            "tif" | "tiff" => Format::Tiff,
            "exr" => Format::Exr,
            "heic" | "heif" | "hif" => Format::Heic,
            e if raw::RAW_EXTENSIONS.contains(&e) => Format::Raw,
            _ => return None,
        })
    }
}

/// File extensions opened as stills (RAW included).
pub const EXTENSIONS: [&str; 38] = [
    "jpg", "jpeg", "png", "webp", "tif", "tiff", "exr", "heic", "heif", "hif", "jpe", "dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "pef", "srw", "3fr", "fff",
    "iiq", "x3f", "erf", "mef", "mos", "mrw", "dcr", "kdc", "rwl", "raw", "gpr",
];

pub fn is_still(path: &Path) -> bool {
    Format::from_path(path).is_some()
}

/// Everything about a still except its pixels.
#[derive(Clone, Debug)]
pub struct StillInfo {
    pub format: Format,
    /// Upright size (after EXIF orientation).
    pub width: u32,
    pub height: u32,
    /// Bits per channel in the file (32 for float).
    pub bit_depth: u8,
    pub float: bool,
    /// The embedded ICC profile, verbatim.
    pub icc: Option<Vec<u8>>,
    /// The colour encoding as the pipeline uses it: from the ICC profile or a
    /// HEIF nclx box. None when the file declares nothing usable.
    pub icc_input: Option<IccInput>,
    /// Why a declared profile could not be used, if it could not.
    pub icc_note: Option<String>,
    /// Orientation applied on decode (EXIF value 1-8).
    pub orientation: u8,
    pub metadata: Metadata,
    /// Camera RAW colour and shooting details.
    pub raw: Option<raw::RawDetails>,
}

pub struct Still {
    pub frame: Frame,
    pub info: StillInfo,
}
