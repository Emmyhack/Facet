//! EXIF, IPTC and XMP metadata carried from the source still to exports.
//!
//! Stored in container independent form:
//! * `exif`: a TIFF structured EXIF block (starts with `II*\0` or `MM\0*`),
//! * `iptc`: IPTC IIM datasets (no Photoshop resource wrapper),
//! * `xmp`: the XMP packet (UTF-8 XML).
//!
//! The pixels are always stored upright (EXIF orientation is applied when the
//! still is decoded), so the EXIF orientation tag is reset to 1 on load.

use crate::ImageError;
use exif::{Context, Field, In, Tag, Value};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    pub exif: Option<Vec<u8>>,
    pub iptc: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
}

impl Metadata {
    pub fn is_empty(&self) -> bool {
        self.exif.is_none() && self.iptc.is_none() && self.xmp.is_none()
    }

    /// Remove GPS coordinates and place names from all three blocks. If the
    /// EXIF block is malformed it is dropped entirely rather than risk leaking
    /// a location.
    pub fn strip_location(&mut self) {
        if let Some(e) = &mut self.exif {
            if strip_exif_gps(e).is_err() {
                self.exif = None;
            }
        }
        if let Some(i) = &self.iptc {
            self.iptc = Some(strip_iptc_location(i));
        }
        if let Some(x) = &self.xmp {
            self.xmp = Some(strip_xmp_location(&String::from_utf8_lossy(x)).into_bytes());
        }
    }

    /// True when any block still holds location data (used by tests and the UI).
    pub fn has_location(&self) -> bool {
        let exif = self.exif.as_ref().map(|e| exif::Reader::new().read_raw(e.clone()).map(|x| x.fields().any(|f| f.tag.0 == Context::Gps)).unwrap_or(false)).unwrap_or(false);
        let iptc = self.iptc.as_ref().map(|i| iim_datasets(i).iter().any(|d| d.0 == 2 && LOCATION_DATASETS.contains(&d.1))).unwrap_or(false);
        let xmp = self.xmp.as_ref().map(|x| {
            let x = String::from_utf8_lossy(x);
            XMP_LOCATION.iter().any(|n| x.contains(n))
        });
        exif || iptc || xmp.unwrap_or(false)
    }
}

// ---- EXR ----------------------------------------------------------------------

/// EXR header attributes holding the blocks. OpenEXR defines no EXIF, IPTC
/// or XMP attribute: the XMP packet is a string named `xmp` (as darktable
/// writes it), EXIF and IPTC are opaque `blob` attributes.
const EXR_XMP: &[u8] = b"xmp";
const EXR_EXIF: &[u8] = b"exif";
const EXR_IPTC: &[u8] = b"iptc";
const EXR_BLOB: &[u8] = b"blob";

/// Write the blocks to EXR header attributes, and fill the standard OpenEXR
/// attributes that have an EXIF source (capDate, utcOffset, owner,
/// comments, expTime, aperture, isoSpeed), which other EXR readers show.
/// Location attributes are left to the EXIF block, so stripping a location
/// strips it everywhere.
pub fn to_exr(meta: &Metadata, attrs: &mut exr::meta::header::LayerAttributes) {
    use exr::meta::attribute::{AttributeValue, Text};
    let text = |b: &[u8]| Text::from_slice_unchecked(b);
    if let Some(x) = &meta.xmp {
        attrs.other.insert(text(EXR_XMP), AttributeValue::Text(text(x)));
    }
    for (name, block) in [(EXR_EXIF, &meta.exif), (EXR_IPTC, &meta.iptc)] {
        if let Some(b) = block {
            attrs.other.insert(text(name), AttributeValue::Custom { kind: text(EXR_BLOB), bytes: b.as_slice().into() });
        }
    }
    let Some(x) = meta.exif.as_ref().and_then(|e| exif::Reader::new().read_raw(e.clone()).ok()) else { return };
    let field = |t: Tag| x.get_field(t, In::PRIMARY).or_else(|| x.fields().find(|f| f.tag == t)).map(|f| &f.value);
    let ascii = |t: Tag| match field(t)? {
        Value::Ascii(v) => {
            let s: Vec<u8> = v.first()?.iter().copied().take_while(|b| *b != 0).collect();
            let s = s.trim_ascii();
            (!s.is_empty()).then(|| s.to_vec())
        }
        _ => None,
    };
    let number = |t: Tag| match field(t)? {
        Value::Rational(v) => v.first().filter(|r| r.denom != 0).map(|r| r.to_f64() as f32),
        Value::Short(v) => v.first().map(|n| f32::from(*n)),
        Value::Long(v) => v.first().map(|n| *n as f32),
        _ => None,
    };
    // EXIF and OpenEXR share the "YYYY:MM:DD hh:mm:ss" date format.
    if let Some(d) = ascii(Tag::DateTimeOriginal).or_else(|| ascii(Tag::DateTime)).filter(|d| DateTime::parse_exif(&String::from_utf8_lossy(d)).is_some()) {
        attrs.capture_date = Some(text(&d));
        // utcOffset: seconds to add to capDate for UTC, the negated zone offset.
        if let Some(zone) = ascii(Tag::OffsetTimeOriginal).and_then(|z| parse_utc_offset(&String::from_utf8_lossy(&z))) {
            attrs.utc_offset = Some(-zone);
        }
    }
    attrs.owner = ascii(Tag::Copyright).or_else(|| ascii(Tag::Artist)).map(|o| text(&o));
    attrs.comments = ascii(Tag::ImageDescription).map(|c| text(&c));
    attrs.exposure = number(Tag::ExposureTime).filter(|v| *v > 0.0);
    attrs.aperture = number(Tag::FNumber).filter(|v| *v > 0.0);
    attrs.iso_speed = number(Tag::PhotographicSensitivity).filter(|v| *v > 0.0);
}

/// "+01:00" (EXIF OffsetTime) to seconds east of UTC.
fn parse_utc_offset(s: &str) -> Option<f32> {
    let s = s.trim_matches(char::from(0)).trim();
    let (sign, rest) = match s.as_bytes().first()? {
        b'+' => (1.0, &s[1..]),
        b'-' => (-1.0, &s[1..]),
        _ => return None,
    };
    let (h, m) = rest.split_once(':')?;
    let (h, m): (u8, u8) = (h.parse().ok()?, m.parse().ok()?);
    (h <= 14 && m < 60).then(|| sign * (f32::from(h) * 3600.0 + f32::from(m) * 60.0))
}

/// The blocks [`to_exr`] wrote, from an EXR file's first header.
pub fn from_exr(path: &std::path::Path) -> Metadata {
    use exr::meta::attribute::AttributeValue;
    let Ok(m) = exr::meta::MetaData::read_from_file(path, false) else { return Metadata::default() };
    let Some(h) = m.headers.first() else { return Metadata::default() };
    let get = |name: &[u8]| h.own_attributes.other.iter().chain(&h.shared_attributes.other).find(|(k, _)| k.as_slice() == name).map(|(_, v)| v);
    let blob = |name: &[u8]| match get(name)? {
        AttributeValue::Custom { kind, bytes } if kind.as_slice() == EXR_BLOB && !bytes.is_empty() => Some(bytes.to_vec()),
        _ => None,
    };
    let xmp = match get(EXR_XMP) {
        Some(AttributeValue::Text(t)) if !t.as_slice().is_empty() => Some(t.as_slice().to_vec()),
        _ => None,
    };
    Metadata { exif: blob(EXR_EXIF), iptc: blob(EXR_IPTC), xmp }
}

// ---- EXIF ---------------------------------------------------------------------

struct Tiff<'a> {
    b: &'a [u8],
    le: bool,
}

impl Tiff<'_> {
    fn u16(&self, o: usize) -> Option<u16> {
        let s: [u8; 2] = self.b.get(o..o + 2)?.try_into().ok()?;
        Some(if self.le { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
    }
    fn u32(&self, o: usize) -> Option<u32> {
        let s: [u8; 4] = self.b.get(o..o + 4)?.try_into().ok()?;
        Some(if self.le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    }
}

fn type_size(t: u16) -> usize {
    match t {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 => 8,
        _ => 0,
    }
}

const GPS_IFD_POINTER: u16 = 0x8825;

/// Delete the GPS IFD from a TIFF structured EXIF block in place: zero every
/// GPS value and the IFD itself, then remove the pointer entry from IFD0.
/// Everything else (maker notes included) is left byte for byte.
pub fn strip_exif_gps(exif: &mut [u8]) -> Result<(), ImageError> {
    let bad = || ImageError::Metadata("malformed EXIF".into());
    let le = match exif.get(0..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return Err(bad()),
    };
    let (ifd0, n, ptr_index, gps) = {
        let t = Tiff { b: exif, le };
        let ifd0 = t.u32(4).ok_or_else(bad)? as usize;
        let n = t.u16(ifd0).ok_or_else(bad)? as usize;
        let mut found = None;
        for i in 0..n {
            let e = ifd0 + 2 + 12 * i;
            if t.u16(e).ok_or_else(bad)? == GPS_IFD_POINTER {
                found = Some((i, t.u32(e + 8).ok_or_else(bad)? as usize));
            }
        }
        let Some((ptr_index, gps)) = found else { return Ok(()) };
        (ifd0, n, ptr_index, gps)
    };
    // Zero the GPS values stored out of line, then the GPS IFD.
    let mut zero: Vec<(usize, usize)> = Vec::new();
    {
        let t = Tiff { b: exif, le };
        let m = t.u16(gps).ok_or_else(bad)? as usize;
        for i in 0..m {
            let e = gps + 2 + 12 * i;
            let size = type_size(t.u16(e + 2).ok_or_else(bad)?) * t.u32(e + 4).ok_or_else(bad)? as usize;
            if size > 4 {
                let off = t.u32(e + 8).ok_or_else(bad)? as usize;
                zero.push((off, size));
            }
        }
        zero.push((gps, 2 + 12 * m + 4));
    }
    for (off, len) in zero {
        let end = off.checked_add(len).filter(|e| *e <= exif.len()).ok_or_else(bad)?;
        exif[off..end].fill(0);
    }
    // Remove the pointer entry: shift later entries and the next IFD offset up.
    let start = ifd0 + 2 + 12 * ptr_index;
    let end = ifd0 + 2 + 12 * n + 4;
    if end > exif.len() {
        return Err(bad());
    }
    exif.copy_within(start + 12..end, start);
    exif[end - 12..end].fill(0);
    let count = (n - 1) as u16;
    exif[ifd0..ifd0 + 2].copy_from_slice(&if le { count.to_le_bytes() } else { count.to_be_bytes() });
    Ok(())
}

/// Clear the EXIF orientation (set it to 1, upright) in place.
pub fn reset_orientation(exif: &mut [u8]) {
    let _ = image::metadata::Orientation::remove_from_exif_chunk(exif);
}

/// TIFF tags that describe image structure: never copied between files.
fn is_structural(tag: Tag) -> bool {
    tag.0 == Context::Tiff
        && matches!(tag.1, 256 | 257 | 258 | 259 | 262 | 273 | 274 | 277 | 278 | 279 | 284 | 317 | 322 | 323 | 324 | 325 | 338 | 339 | 340 | 341 | 700 | 33723 | 34665 | 34675 | 34853)
}

/// Descriptive fields of an EXIF block, without structure or orientation:
/// what is copied into a TIFF export or rebuilt from a TIFF source.
/// Camera and lens as EXIF records them (for lens correction).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraInfo {
    pub make: String,
    pub model: String,
    pub lens_make: String,
    pub lens_model: String,
    /// Millimetres.
    pub focal_length: Option<f32>,
    pub focal_length_35mm: Option<f32>,
    pub f_number: Option<f32>,
    /// Metres.
    pub subject_distance: Option<f32>,
}

impl CameraInfo {
    /// Crop factor from the 35 mm equivalent focal length, when recorded.
    pub fn crop_factor(&self) -> Option<f32> {
        match (self.focal_length, self.focal_length_35mm) {
            (Some(f), Some(e)) if f > 0.0 && e > 0.0 => Some(e / f),
            _ => None,
        }
    }
}

/// A calendar date and time (no zone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DateTime {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

impl DateTime {
    /// From seconds since 1970 (UTC).
    pub fn from_unix(secs: i64) -> DateTime {
        let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
        let s = secs.rem_euclid(86_400);
        DateTime { year, month, day, hour: (s / 3600) as u32, minute: (s / 60 % 60) as u32, second: (s % 60) as u32 }
    }

    /// EXIF form "YYYY:MM:DD HH:MM:SS".
    pub fn parse_exif(s: &str) -> Option<DateTime> {
        let s = s.trim();
        let n = |r: std::ops::Range<usize>| s.get(r)?.parse::<u32>().ok();
        let d = DateTime { year: n(0..4)? as i64, month: n(5..7)?, day: n(8..10)?, hour: n(11..13).unwrap_or(0), minute: n(14..16).unwrap_or(0), second: n(17..19).unwrap_or(0) };
        ((1..=12).contains(&d.month) && (1..=31).contains(&d.day)).then_some(d)
    }
}

impl Metadata {
    /// When the picture was taken (EXIF DateTimeOriginal, else DateTime).
    pub fn capture_time(&self) -> Option<DateTime> {
        let x = exif::Reader::new().read_raw(self.exif.as_ref()?.clone()).ok()?;
        [Tag::DateTimeOriginal, Tag::DateTime].into_iter().find_map(|t| match &x.get_field(t, In::PRIMARY)?.value {
            Value::Ascii(v) => DateTime::parse_exif(&String::from_utf8_lossy(v.first()?)),
            _ => None,
        })
    }

    pub fn camera(&self) -> Option<CameraInfo> {
        let x = exif::Reader::new().read_raw(self.exif.as_ref()?.clone()).ok()?;
        let text = |t: Tag| {
            x.get_field(t, In::PRIMARY).map(|f| match &f.value {
                Value::Ascii(v) => v.iter().map(|s| String::from_utf8_lossy(s).trim_matches(char::from(0)).trim().to_string()).collect::<Vec<_>>().join(" "),
                _ => f.display_value().to_string(),
            })
        };
        let num = |t: Tag| {
            x.get_field(t, In::PRIMARY).and_then(|f| match &f.value {
                Value::Rational(v) => v.first().map(|r| r.to_f64() as f32),
                Value::Short(v) => v.first().map(|n| *n as f32),
                Value::Long(v) => v.first().map(|n| *n as f32),
                _ => None,
            })
        };
        let info = CameraInfo {
            make: text(Tag::Make).unwrap_or_default(),
            model: text(Tag::Model).unwrap_or_default(),
            lens_make: text(Tag::LensMake).unwrap_or_default(),
            lens_model: text(Tag::LensModel).unwrap_or_default(),
            focal_length: num(Tag::FocalLength).filter(|f| *f > 0.0),
            focal_length_35mm: num(Tag::FocalLengthIn35mmFilm).filter(|f| *f > 0.0),
            f_number: num(Tag::FNumber).filter(|f| *f > 0.0),
            subject_distance: num(Tag::SubjectDistance).filter(|d| d.is_finite() && *d > 0.0),
        };
        (!info.make.is_empty() || !info.lens_model.is_empty()).then_some(info)
    }
}

/// An EXIF block from camera details (RAW formats LibRaw reads but whose
/// EXIF is not in a TIFF structure, such as CR3 and RAF).
#[allow(clippy::too_many_arguments)]
pub fn exif_from_camera(make: &str, model: &str, lens_make: &str, lens: &str, focal: f32, focal_35: f32, aperture: f32, iso: f32, shutter: f32, timestamp: i64) -> Result<Vec<u8>, ImageError> {
    use exif::Rational;
    let f = |tag, value| Field { tag, ifd_num: In::PRIMARY, value };
    let ascii = |s: &str| Value::Ascii(vec![s.as_bytes().to_vec()]);
    let rat = |v: f32, den: u32| Value::Rational(vec![Rational { num: (v * den as f32).round().max(0.0) as u32, denom: den }]);
    let mut fields = Vec::new();
    for (tag, s) in [(Tag::Make, make), (Tag::Model, model), (Tag::LensMake, lens_make), (Tag::LensModel, lens)] {
        if !s.is_empty() {
            fields.push(f(tag, ascii(s)));
        }
    }
    if focal > 0.0 {
        fields.push(f(Tag::FocalLength, rat(focal, 100)));
    }
    if focal_35 > 0.0 {
        fields.push(f(Tag::FocalLengthIn35mmFilm, Value::Short(vec![focal_35.round() as u16])));
    }
    if aperture > 0.0 {
        fields.push(f(Tag::FNumber, rat(aperture, 100)));
    }
    if iso > 0.0 {
        fields.push(f(Tag::PhotographicSensitivity, Value::Short(vec![iso.round().min(65535.0) as u16])));
    }
    if shutter > 0.0 {
        let v = if shutter < 1.0 { Value::Rational(vec![Rational { num: 1, denom: (1.0 / shutter).round() as u32 }]) } else { rat(shutter, 10) };
        fields.push(f(Tag::ExposureTime, v));
    }
    if timestamp > 0 {
        // UTC; EXIF has no zone here and LibRaw already folded it in.
        let days = timestamp.div_euclid(86_400);
        let secs = timestamp.rem_euclid(86_400);
        let (y, m, d) = civil_from_days(days);
        let s = format!("{y:04}:{m:02}:{d:02} {:02}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60);
        fields.push(f(Tag::DateTimeOriginal, ascii(&s)));
    }
    exif_block(&fields)
}

/// Days since 1970-01-01 to (year, month, day) (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn descriptive_fields(exif: &[u8]) -> Vec<Field> {
    match exif::Reader::new().read_raw(exif.to_vec()) {
        Ok(x) => x.fields().filter(|f| f.ifd_num == In::PRIMARY && !is_structural(f.tag)).cloned().collect(),
        Err(_) => Vec::new(),
    }
}

/// Write fields as a standalone TIFF structured EXIF block.
pub fn exif_block(fields: &[Field]) -> Result<Vec<u8>, ImageError> {
    let mut w = exif::experimental::Writer::new();
    for f in fields {
        w.push_field(f);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    w.write(&mut out, false).map_err(|e| ImageError::Metadata(e.to_string()))?;
    Ok(out.into_inner())
}

/// EXIF, IPTC and XMP from the IFD0 of a TIFF file (the image crate only
/// exposes XMP for TIFF).
pub fn from_tiff(data: &[u8]) -> Metadata {
    let Ok(x) = exif::Reader::new().read_raw(data.to_vec()) else { return Metadata::default() };
    let raw = |n: u16| {
        x.get_field(Tag(Context::Tiff, n), In::PRIMARY).and_then(|f| match &f.value {
            Value::Undefined(v, _) | Value::Byte(v) => Some(v.clone()),
            Value::Long(v) => Some(v.iter().flat_map(|l| l.to_be_bytes()).collect()),
            _ => None,
        })
    };
    let fields: Vec<Field> = x.fields().filter(|f| f.ifd_num == In::PRIMARY && !is_structural(f.tag)).cloned().collect();
    let exif = if fields.is_empty() { None } else { exif_block(&fields).ok() };
    Metadata { exif, iptc: raw(33723), xmp: raw(700) }
}

// ---- IPTC ---------------------------------------------------------------------

/// IPTC IIM record 2 datasets naming a place.
const LOCATION_DATASETS: [u8; 7] = [26, 27, 90, 92, 95, 100, 101];

/// (record, dataset, byte range of the whole dataset).
fn iim_datasets(b: &[u8]) -> Vec<(u8, u8, std::ops::Range<usize>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 5 <= b.len() && b[i] == 0x1c {
        let (rec, ds) = (b[i + 1], b[i + 2]);
        let len = u16::from_be_bytes([b[i + 3], b[i + 4]]) as usize;
        let (head, len) = if len & 0x8000 != 0 {
            // Extended dataset: the low bits give the size of the length field.
            let n = len & 0x7fff;
            let l = b.get(i + 5..i + 5 + n).map(|s| s.iter().fold(0usize, |a, v| (a << 8) | *v as usize));
            match l {
                Some(l) => (5 + n, l),
                None => break,
            }
        } else {
            (5, len)
        };
        let end = (i + head + len).min(b.len());
        out.push((rec, ds, i..end));
        i = end;
    }
    out
}

pub fn strip_iptc_location(iim: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(iim.len());
    for (rec, ds, r) in iim_datasets(iim) {
        if !(rec == 2 && LOCATION_DATASETS.contains(&ds)) {
            out.extend_from_slice(&iim[r]);
        }
    }
    out
}

/// Photoshop image resource block -> IPTC IIM (resource 0x0404). Data that is
/// not a resource block is assumed to be IIM already.
pub fn iptc_from_irb(b: &[u8]) -> Option<Vec<u8>> {
    if !b.starts_with(b"8BIM") {
        return (b.first() == Some(&0x1c)).then(|| b.to_vec());
    }
    let mut i = 0;
    while i + 12 <= b.len() && &b[i..i + 4] == b"8BIM" {
        let id = u16::from_be_bytes([b[i + 4], b[i + 5]]);
        let name_len = b[i + 6] as usize;
        let name_total = (1 + name_len + 1) & !1;
        let p = i + 6 + name_total;
        let size = u32::from_be_bytes(b.get(p..p + 4)?.try_into().ok()?) as usize;
        let data = b.get(p + 4..p + 4 + size)?;
        if id == 0x0404 {
            return Some(data.to_vec());
        }
        i = p + 4 + ((size + 1) & !1);
    }
    None
}

/// IPTC IIM -> Photoshop resource block holding only resource 0x0404.
pub fn irb_from_iptc(iim: &[u8]) -> Vec<u8> {
    let mut v = b"8BIM".to_vec();
    v.extend_from_slice(&0x0404u16.to_be_bytes());
    v.extend_from_slice(&[0, 0]); // empty Pascal name, padded to even
    v.extend_from_slice(&(iim.len() as u32).to_be_bytes());
    v.extend_from_slice(iim);
    if iim.len() % 2 == 1 {
        v.push(0);
    }
    v
}

/// ImageMagick / ExifTool "Raw profile type" text, as used for IPTC in PNG.
pub fn decode_raw_profile(text: &[u8]) -> Option<Vec<u8>> {
    let s = std::str::from_utf8(text).ok()?;
    let mut lines = s.split('\n').map(str::trim).filter(|l| !l.is_empty());
    let _name = lines.next()?;
    let len: usize = lines.next()?.parse().ok()?;
    let hex: String = lines.collect::<Vec<_>>().concat();
    // Pairs of hex digits; bytes, not chars, so other text cannot split one.
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let bytes: Vec<u8> = hex.as_bytes().chunks_exact(2).filter_map(|p| Some(digit(p[0])? << 4 | digit(p[1])?)).collect();
    (bytes.len() >= len).then(|| bytes[..len].to_vec())
}

pub fn encode_raw_profile(name: &str, data: &[u8]) -> String {
    let mut s = format!("\n{name}\n{:8}\n", data.len());
    for chunk in data.chunks(36) {
        for b in chunk {
            s.push_str(&format!("{b:02x}"));
        }
        s.push('\n');
    }
    s
}

// ---- XMP ----------------------------------------------------------------------

/// XMP properties that hold a location: GPS coordinates and place names.
const XMP_LOCATION: [&str; 9] = [
    "exif:GPS",
    "photoshop:City",
    "photoshop:State",
    "photoshop:Country",
    "Iptc4xmpCore:Location",
    "Iptc4xmpCore:CountryCode",
    "Iptc4xmpExt:LocationCreated",
    "Iptc4xmpExt:LocationShown",
    "Iptc4xmpCore:Sublocation",
];

fn is_name_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b':' | b'_' | b'-' | b'.')
}

/// Remove location properties from an XMP packet, in both attribute form
/// (`exif:GPSLatitude="..."`) and element form (`<exif:GPSLatitude>..</..>`).
pub fn strip_xmp_location(xmp: &str) -> String {
    let mut s = xmp.to_string();
    'scan: loop {
        let b = s.as_bytes();
        for pat in XMP_LOCATION {
            let mut from = 0;
            while let Some(p) = s[from..].find(pat).map(|p| p + from) {
                // Full property name around the match.
                let mut a = p;
                while a > 0 && is_name_char(b[a - 1]) {
                    a -= 1;
                }
                let mut z = p + pat.len();
                while z < b.len() && is_name_char(b[z]) {
                    z += 1;
                }
                let name = &s[a..z];
                if a > 0 && b[a - 1] == b'<' {
                    // Element: remove through its end tag (or the self closing end).
                    let open_end = match s[z..].find('>') {
                        Some(e) => z + e,
                        None => break,
                    };
                    let end = if b[open_end - 1] == b'/' {
                        open_end + 1
                    } else {
                        let close = format!("</{name}>");
                        match s[open_end..].find(&close) {
                            Some(c) => open_end + c + close.len(),
                            None => break,
                        }
                    };
                    s.replace_range(a - 1..end, "");
                    continue 'scan;
                } else if a > 0 && b[a - 1].is_ascii_whitespace() && b.get(z) == Some(&b'=') {
                    // Attribute: name="value" or name='value' (anything else
                    // is not XMP; leave it).
                    let Some(q @ (b'"' | b'\'')) = b.get(z + 1).copied() else {
                        from = z;
                        continue;
                    };
                    let end = match s[z + 2..].find(q as char) {
                        Some(e) => z + 2 + e + 1,
                        None => break,
                    };
                    let mut start = a;
                    while start > 0 && b[start - 1].is_ascii_whitespace() {
                        start -= 1;
                    }
                    s.replace_range(start..end, "");
                    continue 'scan;
                }
                from = z;
            }
        }
        break;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use exif::Rational;

    pub fn sample_exif(with_gps: bool) -> Vec<u8> {
        let mut fields = vec![
            Field { tag: Tag::Make, ifd_num: In::PRIMARY, value: Value::Ascii(vec![b"FacetCam".to_vec()]) },
            Field { tag: Tag::Orientation, ifd_num: In::PRIMARY, value: Value::Short(vec![1]) },
            Field { tag: Tag::DateTimeOriginal, ifd_num: In::PRIMARY, value: Value::Ascii(vec![b"2026:01:02 03:04:05".to_vec()]) },
            Field { tag: Tag::ExposureTime, ifd_num: In::PRIMARY, value: Value::Rational(vec![Rational { num: 1, denom: 125 }]) },
        ];
        if with_gps {
            fields.push(Field { tag: Tag::GPSLatitudeRef, ifd_num: In::PRIMARY, value: Value::Ascii(vec![b"N".to_vec()]) });
            fields.push(Field {
                tag: Tag::GPSLatitude,
                ifd_num: In::PRIMARY,
                value: Value::Rational(vec![Rational { num: 6, denom: 1 }, Rational { num: 27, denom: 1 }, Rational { num: 1234, denom: 100 }]),
            });
        }
        exif_block(&fields).unwrap()
    }

    #[test]
    fn capture_time_from_exif() {
        let exif = exif_block(&[Field { tag: Tag::DateTimeOriginal, ifd_num: In::PRIMARY, value: Value::Ascii(vec![b"2026:01:02 03:04:05".to_vec()]) }]).unwrap();
        let m = Metadata { exif: Some(exif), iptc: None, xmp: None };
        assert_eq!(m.capture_time(), Some(DateTime { year: 2026, month: 1, day: 2, hour: 3, minute: 4, second: 5 }));
        assert_eq!(DateTime::from_unix(86_400 * 365 + 3661), DateTime { year: 1971, month: 1, day: 1, hour: 1, minute: 1, second: 1 });
    }

    #[test]
    fn camera_info_from_exif() {
        let f = |tag, value| Field { tag, ifd_num: In::PRIMARY, value };
        let fields = vec![
            f(Tag::Make, Value::Ascii(vec![b"Canon".to_vec()])),
            f(Tag::Model, Value::Ascii(vec![b"Canon EOS 5D Mark II".to_vec()])),
            f(Tag::LensModel, Value::Ascii(vec![b"EF24-70mm f/2.8L USM".to_vec()])),
            f(Tag::FocalLength, Value::Rational(vec![Rational { num: 35, denom: 1 }])),
            f(Tag::FocalLengthIn35mmFilm, Value::Short(vec![56])),
            f(Tag::FNumber, Value::Rational(vec![Rational { num: 4, denom: 1 }])),
        ];
        let m = Metadata { exif: Some(exif_block(&fields).unwrap()), ..Default::default() };
        let c = m.camera().unwrap();
        assert_eq!((c.make.as_str(), c.model.as_str(), c.lens_model.as_str()), ("Canon", "Canon EOS 5D Mark II", "EF24-70mm f/2.8L USM"));
        assert_eq!((c.focal_length, c.f_number, c.subject_distance), (Some(35.0), Some(4.0), None));
        assert!((c.crop_factor().unwrap() - 1.6).abs() < 1e-6);
        assert!(Metadata::default().camera().is_none());
    }

    #[test]
    fn exif_gps_is_removed_and_zeroed() {
        let mut e = sample_exif(true);
        let before = exif::Reader::new().read_raw(e.clone()).unwrap();
        assert!(before.fields().any(|f| f.tag == Tag::GPSLatitude));
        strip_exif_gps(&mut e).unwrap();
        let after = exif::Reader::new().read_raw(e.clone()).unwrap();
        assert!(!after.fields().any(|f| f.tag.0 == Context::Gps));
        assert!(after.get_field(Tag::Make, In::PRIMARY).is_some());
        assert!(after.get_field(Tag::ExposureTime, In::PRIMARY).is_some());
        // The coordinates are gone from the bytes, not just unreferenced.
        let lat = 1234u32.to_be_bytes();
        assert!(!e.windows(4).any(|w| w == lat));
        // Stripping a block without GPS changes nothing.
        let clean = sample_exif(false);
        let mut c = clean.clone();
        strip_exif_gps(&mut c).unwrap();
        assert_eq!(c, clean);
    }

    #[test]
    fn iptc_location_and_irb() {
        let ds = |d: u8, v: &[u8]| {
            let mut x = vec![0x1c, 2, d];
            x.extend_from_slice(&(v.len() as u16).to_be_bytes());
            x.extend_from_slice(v);
            x
        };
        let iim = [ds(5, b"Title"), ds(90, b"Lagos"), ds(101, b"Nigeria"), ds(116, b"(c) me")].concat();
        let irb = irb_from_iptc(&iim);
        assert_eq!(iptc_from_irb(&irb).unwrap(), iim);
        let s = strip_iptc_location(&iim);
        assert_eq!(s, [ds(5, b"Title"), ds(116, b"(c) me")].concat());
        let raw = encode_raw_profile("iptc", &iim);
        assert_eq!(decode_raw_profile(raw.as_bytes()).unwrap(), iim);
    }

    #[test]
    fn xmp_location() {
        let x = r#"<x:xmpmeta><rdf:RDF><rdf:Description rdf:about="" exif:GPSLatitude="6,27.2N" xmp:Rating="5"
 photoshop:City='Lagos'><exif:GPSLongitude>3,23.1E</exif:GPSLongitude><dc:title>Hi</dc:title><Iptc4xmpExt:LocationShown><rdf:Bag/></Iptc4xmpExt:LocationShown><exif:GPSVersionID/></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let s = strip_xmp_location(x);
        assert!(!s.contains("GPS") && !s.contains("Lagos") && !s.contains("Location"), "{s}");
        assert!(s.contains(r#"xmp:Rating="5""#) && s.contains("<dc:title>Hi</dc:title>"), "{s}");
    }

    #[test]
    fn exr_standard_attributes() {
        let f = |tag, value| Field { tag, ifd_num: In::PRIMARY, value };
        let exif = exif_block(&[
            f(Tag::DateTimeOriginal, Value::Ascii(vec![b"2026:12:01 18:30:00".to_vec()])),
            f(Tag::OffsetTimeOriginal, Value::Ascii(vec![b"+01:00".to_vec()])),
            f(Tag::Copyright, Value::Ascii(vec![b"(c) Studio".to_vec()])),
            f(Tag::ExposureTime, Value::Rational(vec![Rational { num: 1, denom: 250 }])),
            f(Tag::FNumber, Value::Rational(vec![Rational { num: 56, denom: 10 }])),
            f(Tag::PhotographicSensitivity, Value::Short(vec![400])),
        ])
        .unwrap();
        let mut a = exr::meta::header::LayerAttributes::default();
        to_exr(&Metadata { exif: Some(exif), iptc: None, xmp: None }, &mut a);
        assert_eq!(a.capture_date.unwrap().to_string(), "2026:12:01 18:30:00");
        // Lagos is UTC+1: 18:30 local is 17:30 UTC, so utcOffset is -3600.
        assert_eq!(a.utc_offset, Some(-3600.0));
        assert_eq!(a.owner.unwrap().to_string(), "(c) Studio");
        assert_eq!((a.exposure, a.aperture, a.iso_speed), (Some(0.004), Some(5.6), Some(400.0)));
        assert_eq!(parse_utc_offset("-05:30"), Some(-19800.0));
        assert_eq!(parse_utc_offset("   :  "), None);
        assert_eq!(parse_utc_offset("+25:00"), None);
    }
}
