//! Writing graded stills with the output ICC profile and the source metadata.

use crate::icc::output_profile;
use crate::metadata::{descriptive_fields, encode_raw_profile, irb_from_iptc, Metadata};
use crate::ImageError;
use exif::{Context, Field, In, Tag, Value};
use facet_colour::OutputTransform;
use std::borrow::Cow;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StillFormat {
    /// Baseline JPEG, 4:4:4, quality 1-100.
    Jpeg {
        quality: u8,
    },
    Png {
        sixteen_bit: bool,
    },
    /// Uncompressed 16 bit RGB TIFF.
    Tiff16,
    /// 32 bit float RGB, linear light in the output primaries.
    Exr,
    /// 8 bit HEVC, quality 1-100.
    Heic {
        quality: u8,
    },
    /// Lossy WebP, quality 1-100.
    Webp {
        quality: u8,
    },
}

impl StillFormat {
    pub const ALL: [StillFormat; 6] =
        [StillFormat::Jpeg { quality: 95 }, StillFormat::Png { sixteen_bit: false }, StillFormat::Tiff16, StillFormat::Exr, StillFormat::Heic { quality: 90 }, StillFormat::Webp { quality: 90 }];

    pub fn label(&self) -> &'static str {
        match self {
            StillFormat::Jpeg { .. } => "JPEG",
            StillFormat::Png { .. } => "PNG",
            StillFormat::Tiff16 => "TIFF 16 bit",
            StillFormat::Exr => "OpenEXR (linear float)",
            StillFormat::Heic { .. } => "HEIC",
            StillFormat::Webp { .. } => "WebP",
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            StillFormat::Jpeg { .. } => "jpg",
            StillFormat::Png { .. } => "png",
            StillFormat::Tiff16 => "tif",
            StillFormat::Exr => "exr",
            StillFormat::Heic { .. } => "heic",
            StillFormat::Webp { .. } => "webp",
        }
    }

    /// Same kind of format (ignoring quality and depth settings).
    pub fn same_kind(&self, o: &StillFormat) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(o)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportOptions {
    pub format: StillFormat,
    /// Copy EXIF, IPTC and XMP from the source (default on).
    pub keep_metadata: bool,
    /// Remove GPS coordinates and place names (default off).
    pub strip_location: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions { format: StillFormat::Jpeg { quality: 95 }, keep_metadata: true, strip_location: false }
    }
}

fn q8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn q16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

fn rgb8(rgba: &[f32]) -> Vec<u8> {
    rgba.chunks_exact(4).flat_map(|p| [q8(p[0]), q8(p[1]), q8(p[2])]).collect()
}

/// Save a graded still.
///
/// `rgba` holds output encoded values (what the GPU output texture holds):
/// interleaved RGBA f32, `width * height * 4`. Returns warnings about
/// metadata a format cannot carry.
pub fn save(path: &Path, rgba: &[f32], width: u32, height: u32, output: OutputTransform, source: &Metadata, opts: &ExportOptions) -> Result<Vec<String>, ImageError> {
    assert_eq!(rgba.len(), (width * height * 4) as usize);
    let mut meta = if opts.keep_metadata { source.clone() } else { Metadata::default() };
    if opts.strip_location {
        meta.strip_location();
    }
    let icc = output_profile(output)?;
    let mut warnings = Vec::new();
    if output.is_hdr() && !matches!(opts.format, StillFormat::Png { .. } | StillFormat::Tiff16 | StillFormat::Exr) {
        // TODO(v0.3): HDR HEIC needs nclx transfer/matrix setters libheif-rs lacks.
        return Err(ImageError::Unsupported(format!("{} stills export as PNG, TIFF or EXR, not {}", output.label(), opts.format.label())));
    }
    let enc = |e: &dyn std::fmt::Display| ImageError::Encode(e.to_string());
    // Write to a temporary file and rename, so a failed export never leaves a
    // truncated file (or replaces a good one).
    let tmp = path.with_extension(format!("{}.facet-tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("")));
    let result = (|| -> Result<(), ImageError> {
        match opts.format {
            StillFormat::Jpeg { quality } => {
                if width > 65535 || height > 65535 {
                    return Err(ImageError::Encode("JPEG is limited to 65535 pixels per side".into()));
                }
                let mut buf = Vec::new();
                let mut e = jpeg_encoder::Encoder::new(&mut buf, quality.clamp(1, 100));
                e.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_4_4);
                e.add_icc_profile(&icc).map_err(|x| enc(&x))?;
                let mut segment = |nr: u8, head: &[u8], body: &[u8], what: &str| -> Result<(), ImageError> {
                    let mut d = head.to_vec();
                    d.extend_from_slice(body);
                    if d.len() > 65533 {
                        warnings.push(format!("{what} is larger than a JPEG segment and was not written"));
                        return Ok(());
                    }
                    e.add_app_segment(nr, d).map_err(|x| enc(&x))
                };
                if let Some(x) = &meta.exif {
                    segment(1, b"Exif\0\0", x, "EXIF")?;
                }
                if let Some(x) = &meta.xmp {
                    // Over one segment: StandardXMP plus ExtendedXMP segments.
                    match (x.len() > crate::extended_xmp::MAX_STANDARD).then(|| crate::extended_xmp::split(x)) {
                        Some(Some(split)) => {
                            segment(1, crate::extended_xmp::STANDARD_SIGNATURE, &split.standard, "XMP")?;
                            for s in &split.segments {
                                segment(1, &[], s, "Extended XMP")?;
                            }
                        }
                        _ => segment(1, crate::extended_xmp::STANDARD_SIGNATURE, x, "XMP")?,
                    }
                }
                if let Some(x) = &meta.iptc {
                    segment(13, b"Photoshop 3.0\0", &irb_from_iptc(x), "IPTC")?;
                }
                e.encode(&rgb8(rgba), width as u16, height as u16, jpeg_encoder::ColorType::Rgb).map_err(|x| enc(&x))?;
                std::fs::write(&tmp, buf)?;
            }
            StillFormat::Png { sixteen_bit } => {
                let mut info = png::Info::with_size(width, height);
                info.color_type = png::ColorType::Rgb;
                // HDR needs the precision: always 16 bit.
                let sixteen_bit = sixteen_bit || output.is_hdr();
                info.bit_depth = if sixteen_bit { png::BitDepth::Sixteen } else { png::BitDepth::Eight };
                info.icc_profile = Some(Cow::Owned(icc.clone()));

                info.exif_metadata = meta.exif.clone().map(Cow::Owned);
                let file = BufWriter::new(std::fs::File::create(&tmp)?);
                let mut e = png::Encoder::with_info(file, info).map_err(|x| enc(&x))?;
                if let Some(x) = &meta.xmp {
                    e.add_itxt_chunk("XML:com.adobe.xmp".into(), String::from_utf8_lossy(x).into_owned()).map_err(|x| enc(&x))?;
                }
                if let Some(x) = &meta.iptc {
                    e.add_ztxt_chunk("Raw profile type iptc".into(), encode_raw_profile("iptc", x)).map_err(|x| enc(&x))?;
                }
                let mut w = e.write_header().map_err(|x| enc(&x))?;
                if output.is_hdr() || output == OutputTransform::DisplayP3 {
                    // cICP (PNG 3rd edition), before IDAT: primaries, transfer,
                    // matrix 0 (RGB), full range. png 0.18 reads it but does not write it.
                    let (primaries, transfer) = crate::icc::cicp(output);
                    w.write_chunk(png::chunk::ChunkType(*b"cICP"), &[primaries, transfer, 0, 1]).map_err(|x| enc(&x))?;
                }
                let data: Vec<u8> = if sixteen_bit { rgba.chunks_exact(4).flat_map(|p| [q16(p[0]), q16(p[1]), q16(p[2])]).flat_map(u16::to_be_bytes).collect() } else { rgb8(rgba) };
                w.write_image_data(&data).map_err(|x| enc(&x))?;
                w.finish().map_err(|x| enc(&x))?;
            }
            StillFormat::Tiff16 => write_tiff16(&tmp, rgba, width, height, &icc, &meta)?,
            StillFormat::Exr => {
                write_exr(&tmp, rgba, width, height, output, &meta)?;
            }
            StillFormat::Heic { quality } => {
                if meta.iptc.is_some() {
                    warnings.push("HEIC has no IPTC block; IPTC fields mirrored in XMP are kept".into());
                }
                write_heic(&tmp, rgba, width, height, quality, &icc, &meta)?;
            }
            StillFormat::Webp { quality } => {
                if meta.iptc.is_some() {
                    warnings.push("WebP has no IPTC block; IPTC fields mirrored in XMP are kept".into());
                }
                write_webp(&tmp, rgba, width, height, quality, &icc, &meta)?;
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => {
            std::fs::rename(&tmp, path)?;
            Ok(warnings)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn write_tiff16(path: &Path, rgba: &[f32], width: u32, height: u32, icc: &[u8], meta: &Metadata) -> Result<(), ImageError> {
    let data: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [q16(p[0]), q16(p[1]), q16(p[2])]).flat_map(u16::to_le_bytes).collect();
    let rows = 32u32;
    let strip_bytes = (rows * width * 6) as usize;
    let strips: Vec<&[u8]> = data.chunks(strip_bytes).collect();
    let f = |tag: Tag, value: Value| Field { tag, ifd_num: In::PRIMARY, value };
    let mut fields = vec![
        f(Tag::ImageWidth, Value::Long(vec![width])),
        f(Tag::ImageLength, Value::Long(vec![height])),
        f(Tag::BitsPerSample, Value::Short(vec![16, 16, 16])),
        f(Tag::Compression, Value::Short(vec![1])),
        f(Tag::PhotometricInterpretation, Value::Short(vec![2])),
        f(Tag::Orientation, Value::Short(vec![1])),
        f(Tag::SamplesPerPixel, Value::Short(vec![3])),
        f(Tag::RowsPerStrip, Value::Long(vec![rows])),
        f(Tag::PlanarConfiguration, Value::Short(vec![1])),
        f(Tag(Context::Tiff, 34675), Value::Undefined(icc.to_vec(), 0)),
    ];
    if let Some(x) = &meta.xmp {
        fields.push(f(Tag(Context::Tiff, 700), Value::Byte(x.clone())));
    }
    if let Some(x) = &meta.iptc {
        fields.push(f(Tag(Context::Tiff, 33723), Value::Undefined(x.clone(), 0)));
    }
    if let Some(x) = &meta.exif {
        let ours: Vec<Tag> = fields.iter().map(|f| f.tag).collect();
        fields.extend(descriptive_fields(x).into_iter().filter(|f| !ours.contains(&f.tag)));
    }
    let mut w = exif::experimental::Writer::new();
    for fld in &fields {
        w.push_field(fld);
    }
    w.set_strips(&strips, In::PRIMARY);
    let mut out = std::io::Cursor::new(Vec::with_capacity(data.len() + 65536));
    w.write(&mut out, true).map_err(|e| ImageError::Encode(e.to_string()))?;
    std::fs::write(path, out.into_inner())?;
    Ok(())
}

fn write_exr(path: &Path, rgba: &[f32], width: u32, height: u32, output: OutputTransform, meta: &Metadata) -> Result<(), ImageError> {
    use exr::prelude::*;
    // EXR is linear by convention: undo the display curve, keep the grade and
    // the output primaries (recorded in the chromaticities attribute).
    let curve = output.curve();
    let w = width as usize;
    let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
        let i = (y * w + x) * 4;
        (curve.decode(rgba[i]), curve.decode(rgba[i + 1]), curve.decode(rgba[i + 2]))
    });
    let mut attributes = LayerAttributes::default();
    crate::metadata::to_exr(meta, &mut attributes);
    let layer = Layer::new((w, height as usize), attributes, Encoding::FAST_LOSSLESS, channels);
    let mut img = Image::from_layer(layer);
    let c = output.gamut();
    let v = |p: (f64, f64)| Vec2(p.0 as f32, p.1 as f32);
    img.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities { red: v(c.r), green: v(c.g), blue: v(c.b), white: v(c.w) });
    img.write().to_file(path).map_err(|e| ImageError::Encode(e.to_string()))
}

fn write_heic(path: &Path, rgba: &[f32], width: u32, height: u32, quality: u8, icc: &[u8], meta: &Metadata) -> Result<(), ImageError> {
    use libheif_rs::*;
    let lib = LibHeif::new();
    let mut ctx = HeifContext::new()?;
    let mut encoder = lib.encoder_for_format(CompressionFormat::Hevc)?;
    encoder.set_quality(EncoderQuality::Lossy(quality.clamp(1, 100)))?;
    // Full chroma when the encoder supports it; 4:2:0 otherwise.
    let _ = encoder.set_parameter_value("chroma", EncoderParameterValue::String("444".into()));
    let mut img = Image::new(width, height, ColorSpace::Rgb(RgbChroma::Rgb))?;
    img.create_plane(Channel::Interleaved, width, height, 8)?;
    {
        let planes = img.planes_mut();
        let p = planes.interleaved.ok_or_else(|| ImageError::Heif("no interleaved plane".into()))?;
        let w = width as usize;
        for y in 0..height as usize {
            let row = &mut p.data[y * p.stride..y * p.stride + w * 3];
            for x in 0..w {
                let i = (y * w + x) * 4;
                row[x * 3..x * 3 + 3].copy_from_slice(&[q8(rgba[i]), q8(rgba[i + 1]), q8(rgba[i + 2])]);
            }
        }
    }
    img.set_color_profile_raw(&ColorProfileRaw::new(color_profile_types::PROF, icc.to_vec()))?;
    let handle = ctx.encode_image(&img, &mut encoder, None)?;
    if let Some(x) = &meta.exif {
        ctx.add_exif_metadata(&handle, x)?;
    }
    if let Some(x) = &meta.xmp {
        ctx.add_xmp_metadata(&handle, x)?;
    }
    ctx.write_to_file(path.to_str().ok_or_else(|| ImageError::Unsupported("non UTF-8 path".into()))?)?;
    Ok(())
}

fn riff_chunk(out: &mut Vec<u8>, id: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(id);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

fn write_webp(path: &Path, rgba: &[f32], width: u32, height: u32, quality: u8, icc: &[u8], meta: &Metadata) -> Result<(), ImageError> {
    if width > 16383 || height > 16383 {
        return Err(ImageError::Encode("WebP is limited to 16383 pixels per side".into()));
    }
    let rgb = rgb8(rgba);
    let mem = webp::Encoder::from_rgb(&rgb, width, height).encode(quality.clamp(1, 100) as f32);
    // Find the image bitstream chunk in libwebp's simple container.
    let simple: &[u8] = &mem;
    let mut i = 12;
    let mut bitstream = None;
    while i + 8 <= simple.len() {
        let id: [u8; 4] = simple[i..i + 4].try_into().unwrap();
        let len = u32::from_le_bytes(simple[i + 4..i + 8].try_into().unwrap()) as usize;
        if &id == b"VP8 " || &id == b"VP8L" {
            bitstream = Some((id, &simple[i + 8..(i + 8 + len).min(simple.len())]));
        }
        i += 8 + len + (len & 1);
    }
    let (id, bits) = bitstream.ok_or_else(|| ImageError::Encode("libwebp produced no bitstream".into()))?;
    // Extended container: VP8X, ICCP, bitstream, EXIF, XMP.
    let mut flags = 0x20u8;
    if meta.exif.is_some() {
        flags |= 0x08;
    }
    if meta.xmp.is_some() {
        flags |= 0x04;
    }
    let mut vp8x = vec![flags, 0, 0, 0];
    vp8x.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
    let mut body = b"WEBP".to_vec();
    riff_chunk(&mut body, b"VP8X", &vp8x);
    riff_chunk(&mut body, b"ICCP", icc);
    riff_chunk(&mut body, &id, bits);
    if let Some(x) = &meta.exif {
        riff_chunk(&mut body, b"EXIF", x);
    }
    if let Some(x) = &meta.xmp {
        riff_chunk(&mut body, b"XMP ", x);
    }
    let mut f = BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(body.len() as u32).to_le_bytes())?;
    f.write_all(&body)?;
    f.flush()?;
    Ok(())
}
