//! Decoding stills to frames of code values plus profile and metadata.

use crate::icc::{input_from_icc, input_from_primaries};
// EXIF ColorSpace fallback lives in icc::input_from_exif.
use crate::metadata::{self, Metadata};
use crate::{Format, ImageError, Still, StillInfo};
use facet_core::frame::{Frame, PixelData, SignalDecode};
use facet_core::gamut;
use facet_core::transfer::TransferFn;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader};
use libheif_rs::{color_profile_types, ColorPrimaries, ColorProfile, ColorSpace, HeifContext, LibHeif, RgbChroma, TransferCharacteristics};
use std::path::Path;

/// Read size, profile and metadata without decoding pixels.
pub fn probe(path: &Path) -> Result<StillInfo, ImageError> {
    decode(path, false).map(|(info, _)| info)
}

/// Decode a still (upright) with its profile and metadata.
pub fn load(path: &Path) -> Result<Still, ImageError> {
    load_with(path, &crate::RawOptions::default())
}

/// As [`load`], with options for camera RAW files.
pub fn load_with(path: &Path, raw: &crate::RawOptions) -> Result<Still, ImageError> {
    if Format::from_path(path) == Some(Format::Raw) {
        return crate::raw::load_raw(path, raw);
    }
    let (info, frame) = decode(path, true)?;
    Ok(Still { frame: frame.expect("decoded"), info })
}

fn decode(path: &Path, pixels: bool) -> Result<(StillInfo, Option<Frame>), ImageError> {
    let format = Format::from_path(path).ok_or_else(|| ImageError::Unsupported(format!("{} is not a supported image", path.display())))?;
    match format {
        Format::Raw if !pixels => crate::raw::probe_raw(path).map(|i| (i, None)),
        Format::Raw => crate::raw::load_raw(path, &crate::RawOptions::default()).map(|s| (s.info, Some(s.frame))),
        Format::Heic => decode_heif(path, pixels),
        _ => decode_image(path, format, pixels),
    }
}

fn strip_exif_prefix(mut e: Vec<u8>) -> Vec<u8> {
    if e.starts_with(b"Exif\0\0") {
        e.drain(..6);
    }
    e
}

fn finish_profile(icc: Option<Vec<u8>>) -> (Option<Vec<u8>>, Option<facet_colour::IccInput>, Option<String>) {
    match icc {
        Some(data) => match input_from_icc(&data) {
            Ok(i) => (Some(data), Some(i), None),
            Err(e) => (Some(data), None, Some(e.to_string())),
        },
        None => (None, None, None),
    }
}

fn decode_image(path: &Path, format: Format, pixels: bool) -> Result<(StillInfo, Option<Frame>), ImageError> {
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    reader.no_limits(); // a 100 MP 16 bit TIFF is a normal photo
    let mut dec = reader.into_decoder()?;
    let icc = dec.icc_profile()?;
    let mut meta = Metadata {
        exif: dec.exif_metadata().ok().flatten().map(strip_exif_prefix),
        xmp: dec.xmp_metadata().ok().flatten(),
        iptc: dec.iptc_metadata().ok().flatten().and_then(|raw| match format {
            Format::Png => metadata::decode_raw_profile(&raw).and_then(|b| metadata::iptc_from_irb(&b)),
            _ => metadata::iptc_from_irb(&raw),
        }),
    };
    if format == Format::Jpeg && meta.xmp.as_deref().is_some_and(|x| x.windows(14).any(|w| w == b"HasExtendedXMP")) {
        let file = std::fs::read(path)?;
        meta.xmp = meta.xmp.map(|x| crate::extended_xmp::merge(&file, &x).unwrap_or(x));
    }
    if format == Format::Exr {
        let m = metadata::from_exr(path);
        meta.exif = meta.exif.or(m.exif);
        meta.iptc = meta.iptc.or(m.iptc);
        meta.xmp = meta.xmp.or(m.xmp);
    }
    if format == Format::Tiff {
        let t = metadata::from_tiff(&std::fs::read(path)?);
        meta.exif = meta.exif.or(t.exif);
        meta.iptc = meta.iptc.or(t.iptc);
        meta.xmp = meta.xmp.or(t.xmp);
    }
    let orientation = dec.orientation().unwrap_or(Orientation::NoTransforms);
    if let Some(e) = &mut meta.exif {
        metadata::reset_orientation(e);
    }
    let (w, h) = dec.dimensions();
    let swap = matches!(orientation, Orientation::Rotate90 | Orientation::Rotate270 | Orientation::Rotate90FlipH | Orientation::Rotate270FlipH);
    let (width, height) = if swap { (h, w) } else { (w, h) };
    let ct = dec.color_type();
    let float = matches!(ct, image::ColorType::Rgb32F | image::ColorType::Rgba32F);
    let bit_depth = if float { 32 } else { (ct.bits_per_pixel() / ct.channel_count() as u16) as u8 };
    let (icc, mut icc_input, icc_note) = finish_profile(icc);
    if icc.is_none() {
        icc_input = meta.exif.as_deref().and_then(crate::icc::input_from_exif);
    }
    let info = StillInfo { format, width, height, bit_depth, float, icc, icc_input, icc_note, orientation: orientation_code(orientation), metadata: meta, raw: None };
    if !pixels {
        return Ok((info, None));
    }
    let mut img = DynamicImage::from_decoder(dec)?;
    img.apply_orientation(orientation);
    Ok((info, Some(frame_from_image(img))))
}

fn orientation_code(o: Orientation) -> u8 {
    match o {
        Orientation::NoTransforms => 1,
        Orientation::FlipHorizontal => 2,
        Orientation::Rotate180 => 3,
        Orientation::FlipVertical => 4,
        Orientation::Rotate90FlipH => 5,
        Orientation::Rotate90 => 6,
        Orientation::Rotate270FlipH => 7,
        Orientation::Rotate270 => 8,
    }
}

/// Code values into a frame: 8 bit and 16 bit stay integer, float stays float.
pub fn frame_from_image(img: DynamicImage) -> Frame {
    let (w, h) = (img.width(), img.height());
    match img {
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => Frame { width: w, height: h, data: PixelData::F32(img.into_rgba32f().into_raw()), decode: SignalDecode::FLOAT_RGB },
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageLumaA8(_) | DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgba8(_) => {
            let data = img.into_rgba8().into_raw().into_iter().map(u16::from).collect();
            Frame { width: w, height: h, data: PixelData::U16(data), decode: SignalDecode::full_rgb(8) }
        }
        other => Frame { width: w, height: h, data: PixelData::U16(other.into_rgba16().into_raw()), decode: SignalDecode::full_rgb(16) },
    }
}

fn decode_heif(path: &Path, pixels: bool) -> Result<(StillInfo, Option<Frame>), ImageError> {
    let ctx = HeifContext::read_from_file(path.to_str().ok_or_else(|| ImageError::Unsupported("non UTF-8 path".into()))?)?;
    let handle = ctx.primary_image_handle()?;
    // libheif reports and decodes the size after its rotation/mirror boxes.
    let (width, height) = (handle.width(), handle.height());
    let bits = handle.luma_bits_per_pixel().max(8);
    let mut meta = Metadata::default();
    for m in handle.all_metadata() {
        if &m.item_type.0 == b"Exif" && m.raw_data.len() > 4 {
            // Four byte offset to the TIFF header, then the EXIF block.
            let off = 4 + u32::from_be_bytes(m.raw_data[..4].try_into().unwrap()) as usize;
            if off < m.raw_data.len() {
                let mut e = m.raw_data[off..].to_vec();
                // HEIF orientation lives in irot/imir, which libheif applies; the
                // EXIF tag must not rotate the upright pixels a second time.
                metadata::reset_orientation(&mut e);
                meta.exif = Some(e);
            }
        } else if m.content_type == "application/rdf+xml" {
            meta.xmp = Some(m.raw_data);
        }
    }
    let raw = handle.color_profile_raw().filter(|p| {
        let t = p.profile_type();
        t == color_profile_types::PROF || t == color_profile_types::R_ICC
    });
    let (mut icc, mut icc_input, mut icc_note) = finish_profile(raw.map(|p| p.data));
    if icc.is_none() {
        if let Some(n) = handle.color_profile_nclx() {
            let prim = match n.color_primaries() {
                ColorPrimaries::ITU_R_BT_709_5 | ColorPrimaries::Unspecified => Some(("Rec.709", gamut::REC709)),
                ColorPrimaries::SMPTE_EG_432_1 => Some(("Display P3", gamut::DISPLAY_P3)),
                ColorPrimaries::ITU_R_BT_2020_2_and_2100_0 => Some(("Rec.2020", gamut::REC2020)),
                _ => None,
            };
            let tf = match n.transfer_characteristics() {
                TransferCharacteristics::IEC_61966_2_1 | TransferCharacteristics::Unspecified => Some(("sRGB", TransferFn::Srgb)),
                TransferCharacteristics::Linear => Some(("linear", TransferFn::Linear)),
                // Display referred stills with a BT.709 style curve: decode as BT.1886.
                // TODO(v0.3): PQ and HLG HEIF stills arrive with HDR.
                TransferCharacteristics::ITU_R_BT_709_5 | TransferCharacteristics::ITU_R_BT_601_6 | TransferCharacteristics::ITU_R_BT_2020_2_10bit | TransferCharacteristics::ITU_R_BT_2020_2_12bit => {
                    Some(("gamma 2.4", TransferFn::Gamma24))
                }
                _ => None,
            };
            match (prim, tf) {
                (Some((pn, c)), Some((tn, t))) => icc_input = Some(input_from_primaries(&format!("{pn}, {tn} (nclx)"), &c, t)),
                _ => icc_note = Some(format!("unsupported nclx colour ({:?}, {:?})", n.color_primaries(), n.transfer_characteristics())),
            }
            icc = None;
        }
    }
    let info = StillInfo { format: Format::Heic, width, height, bit_depth: bits, float: false, icc, icc_input, icc_note, orientation: 1, metadata: meta, raw: None };
    if !pixels {
        return Ok((info, None));
    }
    let chroma = if bits > 8 { RgbChroma::HdrRgbLe } else { RgbChroma::Rgb };
    let img = LibHeif::new().decode(&handle, ColorSpace::Rgb(chroma), None)?;
    let planes = img.planes();
    let p = planes.interleaved.ok_or_else(|| ImageError::Heif("no interleaved plane".into()))?;
    let (w, h) = (p.width as usize, p.height as usize);
    let mut data = Vec::with_capacity(w * h * 4);
    let max = ((1u32 << bits) - 1) as u16;
    for y in 0..h {
        let row = &p.data[y * p.stride..];
        for x in 0..w {
            if bits > 8 {
                let px = |c: usize| u16::from_le_bytes([row[(x * 3 + c) * 2], row[(x * 3 + c) * 2 + 1]]);
                data.extend_from_slice(&[px(0), px(1), px(2), max]);
            } else {
                data.extend_from_slice(&[row[x * 3] as u16, row[x * 3 + 1] as u16, row[x * 3 + 2] as u16, 255]);
            }
        }
    }
    let frame = Frame { width: w as u32, height: h as u32, data: PixelData::U16(data), decode: SignalDecode::full_rgb(bits as u32) };
    Ok((info, Some(frame)))
}
