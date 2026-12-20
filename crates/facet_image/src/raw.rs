//! Camera RAW through LibRaw (via src/raw_shim.c).

use crate::metadata::{self, Metadata};
use crate::{Format, ImageError, Still, StillInfo};
use facet_colour::raw::RawColour;
use facet_core::frame::{Frame, PixelData, SignalDecode};
use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::path::Path;

/// File extensions decoded with LibRaw.
pub const RAW_EXTENSIONS: [&str; 27] =
    ["dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "pef", "srw", "3fr", "fff", "iiq", "x3f", "erf", "mef", "mos", "mrw", "dcr", "kdc", "rwl", "raw", "gpr"];

pub fn is_raw(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).map(|e| RAW_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str())).unwrap_or(false)
}

/// How LibRaw rebuilds clipped highlights (its `highlight` parameter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Highlights {
    #[default]
    Clip,
    Unclip,
    Blend,
    /// Reconstruction, 3 (soft) to 9 (strong).
    Rebuild(u8),
}

impl Highlights {
    fn code(self) -> c_int {
        match self {
            Highlights::Clip => 0,
            Highlights::Unclip => 1,
            Highlights::Blend => 2,
            Highlights::Rebuild(n) => n.clamp(3, 9) as c_int,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawOptions {
    /// Half size without demosaicing (fast previews and thumbnails).
    pub half_size: bool,
    pub highlights: Highlights,
    /// LibRaw demosaic: 0 linear, 1 VNG, 2 PPG, 3 AHD, 4 DCB, 11 DHT, 12 AAHD.
    pub demosaic: u8,
}

impl Default for RawOptions {
    fn default() -> Self {
        RawOptions { half_size: false, highlights: Highlights::Clip, demosaic: 3 }
    }
}

#[repr(C)]
struct Info {
    width: c_int,
    height: c_int,
    raw_width: c_int,
    raw_height: c_int,
    colors: c_int,
    cam_mul: [f32; 4],
    pre_mul: [f32; 4],
    rgb_cam: [[f32; 4]; 3],
    flip: c_int,
    make: [c_char; 64],
    model: [c_char; 64],
    lens: [c_char; 128],
    lens_make: [c_char; 64],
    iso: f32,
    shutter: f32,
    aperture: f32,
    focal: f32,
    focal_35: f32,
    timestamp: i64,
    filters: c_uint,
    baseline_exposure: f32,
}

#[repr(C)]
struct Handle {
    _private: [u8; 0],
}

extern "C" {
    fn facet_raw_open(path: *const c_char, err: *mut c_char, errlen: c_int) -> *mut Handle;
    fn facet_raw_info_get(h: *mut Handle, info: *mut Info);
    fn facet_raw_process(h: *mut Handle, half: c_int, highlight: c_int, quality: c_int, err: *mut c_char, errlen: c_int) -> c_int;
    fn facet_raw_pixels(h: *mut Handle, w: *mut c_int, hh: *mut c_int) -> *const u16;
    fn facet_raw_close(h: *mut Handle);
    #[cfg(test)]
    fn facet_raw_info_size() -> usize;
    #[allow(clippy::too_many_arguments)]
    fn facet_raw_thumb(h: *mut Handle, data: *mut *const u8, len: *mut c_int, kind: *mut c_int, w: *mut c_int, hh: *mut c_int, colors: *mut c_int, bits: *mut c_int) -> c_int;
}

/// The camera's embedded preview (rendered by the camera, sRGB), upright.
/// Much faster than developing the RAW: for browsing.
pub fn embedded_preview(path: &Path) -> Option<image::RgbImage> {
    let r = Raw::open(path).ok()?;
    let (mut data, mut len, mut kind, mut w, mut h, mut colors, mut bits) = (std::ptr::null(), 0, 0, 0, 0, 0, 0);
    // SAFETY: `r.0` is an open handle (Raw::open); every out-pointer is a
    // live local of the type the C declaration names.
    if unsafe { facet_raw_thumb(r.0, &mut data, &mut len, &mut kind, &mut w, &mut h, &mut colors, &mut bits) } != 0 || data.is_null() || len <= 0 {
        return None;
    }
    // SAFETY: on success `data` points at the thumbnail LibRaw made, `len`
    // bytes long, owned by the handle until facet_raw_close (when `r` drops,
    // after the last use of `bytes`).
    let bytes = unsafe { std::slice::from_raw_parts(data, len as usize) };
    // The bitmap's size from the file, checked: a crafted file cannot make it wrap.
    let bitmap = usize::try_from(w).ok().zip(usize::try_from(h).ok()).and_then(|(w, h)| w.checked_mul(h)?.checked_mul(3));
    let img = match (kind, bitmap) {
        (1, _) => image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg).ok()?.into_rgb8(),
        (_, Some(n)) if colors == 3 && bits == 8 && bytes.len() >= n => image::RgbImage::from_raw(w as u32, h as u32, bytes[..n].to_vec())?,
        _ => return None,
    };
    // LibRaw's flip: 3 is 180 degrees, 5 is 90 counter clockwise, 6 is 90 clockwise.
    Some(match r.info().flip {
        3 => image::imageops::rotate180(&img),
        5 => image::imageops::rotate270(&img),
        6 => image::imageops::rotate90(&img),
        _ => img,
    })
}

struct Raw(*mut Handle);

impl Drop for Raw {
    fn drop(&mut self) {
        // SAFETY: the handle came from facet_raw_open and is closed once, here.
        unsafe { facet_raw_close(self.0) }
    }
}

/// The text in an error buffer the shim fills. The buffer must end in a
/// NUL: callers zero it, and the shim writes at most its length minus one.
fn err_string(buf: &[c_char]) -> String {
    assert!(buf.last() == Some(&0), "error buffer not terminated");
    // SAFETY: `buf` ends in a NUL (checked), so the string stays inside it.
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

fn text(buf: &[c_char]) -> String {
    err_string(buf).trim().to_string()
}

impl Raw {
    fn open(path: &Path) -> Result<Raw, ImageError> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| ImageError::Unsupported("path contains a NUL".into()))?;
        let mut err = [0 as c_char; 256];
        // SAFETY: `c` is a NUL-terminated path that outlives the call; `err`
        // is writable for the length passed.
        let h = unsafe { facet_raw_open(c.as_ptr(), err.as_mut_ptr(), err.len() as c_int) };
        if h.is_null() {
            return Err(ImageError::Unsupported(format!("{}: {}", path.display(), err_string(&err))));
        }
        Ok(Raw(h))
    }

    fn info(&self) -> Info {
        // SAFETY: Info is plain integers, floats and byte arrays, for which
        // all-zero bytes are a valid value.
        let mut i: Info = unsafe { std::mem::zeroed() };
        // SAFETY: an open handle, and `Info` has the C struct's layout
        // (#[repr(C)], same fields; info_layout_matches_c checks its size).
        unsafe { facet_raw_info_get(self.0, &mut i) };
        i
    }
}

/// Camera RAW details a still carries.
#[derive(Clone, Debug, PartialEq)]
pub struct RawDetails {
    pub colour: RawColour,
    pub make: String,
    pub model: String,
    pub lens: String,
    pub iso: f32,
    pub shutter: f32,
    pub aperture: f32,
    pub focal: f32,
}

fn details(i: &Info) -> RawDetails {
    let rgb_cam = [0, 1, 2].map(|r| [i.rgb_cam[r][0], i.rgb_cam[r][1], i.rgb_cam[r][2]]);
    // Cameras LibRaw has no matrix for report zeros: show camera RGB as is.
    let rgb_cam = if rgb_cam.iter().all(|r| r.iter().all(|v| *v == 0.0)) { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] } else { rgb_cam };
    let fix = |m: [f32; 4]| if m[0] > 0.0 && m[1] > 0.0 && m[2] > 0.0 { [m[0], m[1], m[2]] } else { [1.0, 1.0, 1.0] };
    RawDetails {
        // A DNG's BaselineExposure says how much to brighten (phones and
        // some cameras set it); kept within reason against bad metadata.
        colour: RawColour { cam_mul: fix(i.cam_mul), pre_mul: fix(i.pre_mul), rgb_cam, baseline_ev: if i.baseline_exposure.is_finite() { i.baseline_exposure.clamp(-4.0, 4.0) } else { 0.0 } },
        make: text(&i.make),
        model: text(&i.model),
        lens: text(&i.lens),
        iso: i.iso,
        shutter: i.shutter,
        aperture: i.aperture,
        focal: i.focal,
    }
}

/// EXIF, IPTC and XMP: from the file's TIFF structure when it has one,
/// otherwise rebuilt from what LibRaw reports.
fn raw_metadata(path: &Path, i: &Info) -> Metadata {
    let mut meta = std::fs::read(path).map(|b| metadata::from_tiff(&b)).unwrap_or_default();
    if meta.exif.is_none() {
        meta.exif = metadata::exif_from_camera(&text(&i.make), &text(&i.model), &text(&i.lens_make), &text(&i.lens), i.focal, i.focal_35, i.aperture, i.iso, i.shutter, i.timestamp).ok();
    }
    // LibRaw returns the picture upright.
    if let Some(e) = &mut meta.exif {
        metadata::reset_orientation(e);
    }
    meta
}

fn still_info(path: &Path, i: &Info) -> StillInfo {
    StillInfo {
        format: Format::Raw,
        width: i.width as u32,
        height: i.height as u32,
        bit_depth: 16,
        float: false,
        icc: None,
        icc_input: None,
        icc_note: None,
        orientation: 1,
        metadata: raw_metadata(path, i),
        raw: Some(details(i)),
    }
}

pub fn probe_raw(path: &Path) -> Result<StillInfo, ImageError> {
    let r = Raw::open(path)?;
    Ok(still_info(path, &r.info()))
}

/// Demosaic to 16 bit linear camera RGB, white balanced as shot (see
/// [`RawColour::input_stage`] for the rest of the way to AP1).
pub fn load_raw(path: &Path, opts: &RawOptions) -> Result<Still, ImageError> {
    let r = Raw::open(path)?;
    let mut err = [0 as c_char; 256];
    // SAFETY: an open handle; `err` is writable for the length passed.
    let rc = unsafe { facet_raw_process(r.0, opts.half_size as c_int, opts.highlights.code(), opts.demosaic as c_int, err.as_mut_ptr(), err.len() as c_int) };
    if rc != 0 {
        let why = err_string(&err);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let hint = match ext.as_str() {
            // GoPro's GPR is a DNG compressed with VC-5, which LibRaw decodes
            // only when built with GoPro's SDK.
            "gpr" => "; convert it to DNG in GoPro Quik",
            "nef" if why.contains("compression") => "; Nikon's High Efficiency NEF is not supported yet: shoot lossless compressed NEF, or convert to DNG with Adobe DNG Converter",
            _ => "",
        };
        return Err(ImageError::Unsupported(format!("{}: {why}{hint}", path.display())));
    }
    let (mut w, mut h) = (0, 0);
    // SAFETY: an open handle; `w` and `h` are live locals.
    let p = unsafe { facet_raw_pixels(r.0, &mut w, &mut h) };
    if p.is_null() || w <= 0 || h <= 0 {
        return Err(ImageError::Unsupported(format!("{}: LibRaw returned no image", path.display())));
    }
    let n = (w * h) as usize;
    // SAFETY: facet_raw_process succeeded, which it only does for 16 bit,
    // 3 colour output, so `p` holds w * h * 3 u16s, owned by the handle
    // until `r` drops (after the last use of `src`).
    let src = unsafe { std::slice::from_raw_parts(p, n * 3) };
    let mut data = Vec::with_capacity(n * 4);
    for px in src.chunks_exact(3) {
        data.extend_from_slice(&[px[0], px[1], px[2], u16::MAX]);
    }
    let info = r.info();
    let mut still_info = still_info(path, &info);
    still_info.width = w as u32;
    still_info.height = h as u32;
    let frame = Frame { width: w as u32, height: h as u32, data: PixelData::U16(data), decode: SignalDecode::full_rgb(16) };
    Ok(Still { frame, info: still_info })
}

#[cfg(test)]
mod layout_tests {
    #[test]
    fn info_layout_matches_c() {
        // SAFETY: a pure function of the C struct definition.
        assert_eq!(unsafe { super::facet_raw_info_size() }, std::mem::size_of::<super::Info>());
    }
}
