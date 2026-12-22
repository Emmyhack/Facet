//! Still image acceptance tests: the JPEG round trip (deltaE 2000 < 0.5 with
//! ICC profile and metadata intact), location stripping, orientation, and a
//! write/read check of every export format.

use exif::{In, Tag, Value};
use facet_colour::metrics::{delta_e_2000, srgb_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::Grade;
use facet_image::icc::output_profile;
use facet_image::metadata::{exif_block, irb_from_iptc};
use facet_image::{ExportOptions, Format, StillFormat};
use std::path::{Path, PathBuf};

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("facet_stills_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A photo like 8 bit sRGB test image: ColorChecker patches over smooth
/// gradients with mild sensor noise. 384 x 256.
fn photo() -> (u32, u32, Vec<u8>) {
    let (w, h) = (384u32, 256u32);
    let mut seed = 7u32;
    let mut v = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = ((seed >> 24) as i32 - 128) / 64; // -2..1 code values
            let (px, py) = (x / 64, y / 64);
            let base: [u8; 3] =
                if py < 4 && (x % 64) > 6 && (y % 64) > 6 { COLORCHECKER_SRGB8[(py * 6 + px) as usize % 24] } else { [(x * 255 / w) as u8, (y * 255 / h) as u8, ((x + y) * 255 / (w + h)) as u8] };
            for c in base {
                v.push((c as i32 + n).clamp(0, 255) as u8);
            }
        }
    }
    (w, h, v)
}

struct SourceMeta {
    exif: Vec<u8>,
    xmp: Vec<u8>,
    iptc: Vec<u8>,
}

fn source_meta(orientation: u16) -> SourceMeta {
    let f = |tag, value| exif::Field { tag, ifd_num: In::PRIMARY, value };
    let exif = exif_block(&[
        f(Tag::Make, Value::Ascii(vec![b"FacetCam".to_vec()])),
        f(Tag::Model, Value::Ascii(vec![b"One".to_vec()])),
        f(Tag::Orientation, Value::Short(vec![orientation])),
        f(Tag::DateTimeOriginal, Value::Ascii(vec![b"2026:03:04 05:06:07".to_vec()])),
        f(Tag::FNumber, Value::Rational(vec![exif::Rational { num: 28, denom: 10 }])),
        f(Tag::GPSLatitudeRef, Value::Ascii(vec![b"N".to_vec()])),
        f(Tag::GPSLatitude, Value::Rational(vec![exif::Rational { num: 6, denom: 1 }, exif::Rational { num: 27, denom: 1 }, exif::Rational { num: 4321, denom: 100 }])),
    ])
    .unwrap();
    let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" xmp:Rating="4" exif:GPSLatitude="6,27.4321N" photoshop:City="Lagos"/></rdf:RDF></x:xmpmeta>"#.to_vec();
    let ds = |d: u8, v: &[u8]| {
        let mut x = vec![0x1c, 2, d];
        x.extend_from_slice(&(v.len() as u16).to_be_bytes());
        x.extend_from_slice(v);
        x
    };
    let iptc = [ds(0, &[0, 4]), ds(5, b"Market"), ds(90, b"Lagos"), ds(116, b"(c) Photographer")].concat();
    SourceMeta { exif, xmp, iptc }
}

/// A camera style JPEG: 4:2:0, quality 92, sRGB profile, EXIF + XMP + IPTC.
fn write_source_jpeg(path: &Path, w: u32, h: u32, rgb: &[u8], m: &SourceMeta) {
    let mut buf = Vec::new();
    let mut e = jpeg_encoder::Encoder::new(&mut buf, 92);
    e.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_0);
    e.add_icc_profile(&lcms2::Profile::new_srgb().icc().unwrap()).unwrap();
    e.add_app_segment(1, [b"Exif\0\0".as_slice(), &m.exif].concat()).unwrap();
    e.add_app_segment(1, [b"http://ns.adobe.com/xap/1.0/\0".as_slice(), &m.xmp].concat()).unwrap();
    e.add_app_segment(13, [b"Photoshop 3.0\0".as_slice(), &irb_from_iptc(&m.iptc)].concat()).unwrap();
    e.encode(rgb, w as u16, h as u16, jpeg_encoder::ColorType::Rgb).unwrap();
    std::fs::write(path, buf).unwrap();
}

/// Grade a loaded still on the CPU reference (the GPU matches it to 1e-4).
fn render(still: &facet_image::Still, grade: &Grade, output: OutputTransform) -> Vec<f32> {
    let input = InputTransform::IccProfile.prepare_with(still.info.icc_input.as_ref());
    let p = Pipeline::with_input(input, grade, output);
    let f = &still.frame;
    let mut out = Vec::with_capacity((f.width * f.height * 4) as usize);
    for y in 0..f.height {
        for x in 0..f.width {
            out.extend_from_slice(&p.process(f.signal_at(x, y)));
            out.push(1.0);
        }
    }
    out
}

fn decode_rgb8(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().into_rgb8().into_raw()
}

fn mean_delta_e(a: &[u8], b: &[u8]) -> (f64, f64) {
    let lab = |p: &[u8]| srgb_display_to_lab([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]);
    let (mut sum, mut max) = (0.0, 0.0f64);
    for (p, q) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        let d = delta_e_2000(lab(p), lab(q));
        sum += d;
        max = max.max(d);
    }
    (sum / (a.len() / 3) as f64, max)
}

#[test]
fn jpeg_round_trip_acceptance() {
    let d = dir("jpeg");
    let (w, h, rgb) = photo();
    let m = source_meta(1);
    let src = d.join("source.jpg");
    write_source_jpeg(&src, w, h, &rgb, &m);

    let still = facet_image::load(&src).unwrap();
    assert_eq!(still.info.format, Format::Jpeg);
    assert!(still.info.icc_input.is_some(), "{:?}", still.info.icc_note);
    let graded = render(&still, &Grade::default(), OutputTransform::Srgb);
    let out = d.join("export.jpg");
    let warnings = facet_image::save(&out, &graded, w, h, OutputTransform::Srgb, &still.info.metadata, &ExportOptions::default()).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    // Colour: the export against the original, both as decoded by a viewer.
    let (mean, max) = mean_delta_e(&decode_rgb8(&src), &decode_rgb8(&out));
    println!("JPEG round trip: mean deltaE2000 {mean:.3}, max {max:.3}");
    assert!(mean < 0.5, "mean deltaE2000 {mean}");

    // ICC profile and metadata intact.
    let back = facet_image::probe(&out).unwrap();
    assert_eq!(back.icc.as_deref(), Some(output_profile(OutputTransform::Srgb).unwrap().as_slice()));
    assert_eq!(back.metadata.exif.as_deref(), Some(m.exif.as_slice()), "EXIF changed");
    assert_eq!(back.metadata.xmp.as_deref(), Some(m.xmp.as_slice()), "XMP changed");
    assert_eq!(back.metadata.iptc.as_deref(), Some(m.iptc.as_slice()), "IPTC changed");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn strip_location_on_export() {
    let d = dir("strip");
    let (w, h, rgb) = photo();
    let m = source_meta(1);
    let src = d.join("source.jpg");
    write_source_jpeg(&src, w, h, &rgb, &m);
    let still = facet_image::load(&src).unwrap();
    assert!(still.info.metadata.has_location());
    let graded = render(&still, &Grade::default(), OutputTransform::Srgb);
    for format in
        [StillFormat::Jpeg { quality: 90 }, StillFormat::Png { sixteen_bit: false }, StillFormat::Tiff16, StillFormat::Webp { quality: 80 }, StillFormat::Heic { quality: 80 }, StillFormat::Exr]
    {
        let out = d.join(format!("stripped.{}", format.extension()));
        let opts = ExportOptions { format, keep_metadata: true, strip_location: true };
        facet_image::save(&out, &graded, w, h, OutputTransform::Srgb, &still.info.metadata, &opts).unwrap();
        let back = facet_image::probe(&out).unwrap();
        assert!(!back.metadata.has_location(), "{format:?} kept a location");
        let bytes = std::fs::read(&out).unwrap();
        assert!(!bytes.windows(5).any(|w| w == b"Lagos"), "{format:?}: place name in file");
        assert!(!bytes.windows(4).any(|w| w == 4321u32.to_be_bytes() || w == 4321u32.to_le_bytes()), "{format:?}: GPS bytes in file");
        // The rest survives.
        let x = exif::Reader::new().read_raw(back.metadata.exif.clone().unwrap()).unwrap();
        assert!(x.get_field(Tag::Make, In::PRIMARY).is_some(), "{format:?}");
        assert!(String::from_utf8_lossy(back.metadata.xmp.as_ref().unwrap()).contains(r#"xmp:Rating="4""#), "{format:?}");
    }
    // Metadata off writes none.
    let out = d.join("none.jpg");
    facet_image::save(&out, &graded, w, h, OutputTransform::Srgb, &still.info.metadata, &ExportOptions { keep_metadata: false, ..Default::default() }).unwrap();
    assert!(facet_image::probe(&out).unwrap().metadata.is_empty());
    std::fs::remove_dir_all(&d).unwrap();
}

/// A Lightroom style XMP packet with an edit history: `entries` of about 200 bytes.
fn large_xmp(entries: usize) -> Vec<u8> {
    let mut x = String::from(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" xmp:Rating="4" photoshop:City="Lagos"><xmpMM:History><rdf:Seq>"#,
    );
    for i in 0..entries {
        x.push_str(&format!(r#"<rdf:li stEvt:action="saved" stEvt:instanceID="xmp.iid:{i:032}" stEvt:when="2026-12-01T10:00:00" stEvt:softwareAgent="Adobe Photoshop Lightroom Classic 14.0"/>"#));
    }
    x.push_str("</rdf:Seq></xmpMM:History></rdf:Description></rdf:RDF></x:xmpmeta>");
    x.into_bytes()
}

#[test]
fn xmp_over_one_jpeg_segment() {
    let d = dir("extended_xmp");
    let (w, h, rgb) = photo();
    let src = d.join("source.jpg");
    write_source_jpeg(&src, w, h, &rgb, &source_meta(1));
    let mut still = facet_image::load(&src).unwrap();
    still.info.metadata.xmp = Some(large_xmp(1500)); // ~250 KB: five segments
    let graded = render(&still, &Grade::default(), OutputTransform::Srgb);
    let history = |x: &[u8]| String::from_utf8_lossy(x).matches("stEvt:action=").count();
    // Exported twice: the second export starts from the merged packet.
    let mut meta = still.info.metadata.clone();
    for pass in 0..2 {
        let out = d.join(format!("pass{pass}.jpg"));
        let warnings = facet_image::save(&out, &graded, w, h, OutputTransform::Srgb, &meta, &ExportOptions::default()).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let back = facet_image::probe(&out).unwrap();
        let xmp = back.metadata.xmp.clone().unwrap();
        assert_eq!(history(&xmp), 1500, "pass {pass}");
        let text = String::from_utf8_lossy(&xmp);
        assert!(text.contains(r#"xmp:Rating="4""#) && !text.contains("HasExtendedXMP"), "pass {pass}");
        // Pixels decode as before.
        assert_eq!(decode_rgb8(&out).len(), (w * h * 3) as usize);
        meta = back.metadata;
    }
    // Location stripping reaches the extension too.
    let out = d.join("stripped.jpg");
    facet_image::save(&out, &graded, w, h, OutputTransform::Srgb, &still.info.metadata, &ExportOptions { strip_location: true, ..Default::default() }).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    assert!(!bytes.windows(5).any(|w| w == b"Lagos"));
    assert_eq!(history(&facet_image::probe(&out).unwrap().metadata.xmp.unwrap()), 1500);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn exif_orientation_is_applied_once() {
    let d = dir("orient");
    let (w, h, rgb) = photo();
    let src = d.join("rotated.jpg");
    write_source_jpeg(&src, w, h, &rgb, &source_meta(6)); // rotate 90 clockwise
    let still = facet_image::load(&src).unwrap();
    assert_eq!((still.frame.width, still.frame.height), (h, w));
    assert_eq!((still.info.width, still.info.height), (h, w));
    assert_eq!(still.info.orientation, 6);
    // The top left source pixel is now at the top right.
    let a = still.frame.signal_at(h - 1, 0);
    let s = [rgb[0] as f32 / 255.0, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0];
    assert!((0..3).all(|c| (a[c] - s[c]).abs() < 0.05), "{a:?} vs {s:?}");
    // Exported upright with orientation 1, so nothing rotates it again.
    let out = d.join("upright.jpg");
    let graded = render(&still, &Grade::default(), OutputTransform::Srgb);
    facet_image::save(&out, &graded, h, w, OutputTransform::Srgb, &still.info.metadata, &ExportOptions::default()).unwrap();
    let back = facet_image::load(&out).unwrap();
    assert_eq!(back.info.orientation, 1);
    assert_eq!((back.frame.width, back.frame.height), (h, w));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn every_format_writes_and_reads_back() {
    let d = dir("formats");
    let (w, h, rgb) = photo();
    let m = source_meta(1);
    let src = d.join("source.jpg");
    write_source_jpeg(&src, w, h, &rgb, &m);
    let still = facet_image::load(&src).unwrap();
    // A visible grade so the test exercises real values.
    let mut grade = Grade::default();
    grade.layers.push(facet_core::Layer { operations: vec![facet_core::Operation::Primaries(facet_core::Primaries { exposure: 0.4, saturation: 1.2, ..Default::default() })], ..Default::default() });
    let graded = render(&still, &grade, OutputTransform::Srgb);
    let want: Vec<u8> = graded.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    let profile = output_profile(OutputTransform::Srgb).unwrap();
    for (format, tol_mean) in [
        (StillFormat::Png { sixteen_bit: false }, 0.0),
        (StillFormat::Png { sixteen_bit: true }, 0.0),
        (StillFormat::Tiff16, 0.0),
        (StillFormat::Jpeg { quality: 95 }, 0.5),
        (StillFormat::Webp { quality: 90 }, 2.0),
        (StillFormat::Heic { quality: 90 }, 2.0),
    ] {
        let out = d.join(format!("out_{}.{}", format.label().replace(' ', "_"), format.extension()));
        let warnings = facet_image::save(&out, &graded, w, h, OutputTransform::Srgb, &still.info.metadata, &ExportOptions { format, ..Default::default() }).unwrap();
        let back = facet_image::load(&out).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        assert_eq!((back.frame.width, back.frame.height), (w, h), "{format:?}");
        assert_eq!(back.info.icc.as_deref(), Some(profile.as_slice()), "{format:?} ICC");
        assert!(back.info.icc_input.is_some(), "{format:?}");
        assert_eq!(back.info.metadata.exif.as_deref(), (format != StillFormat::Tiff16).then_some(m.exif.as_slice()).or(back.info.metadata.exif.as_deref()), "{format:?} EXIF");
        assert!(back.info.metadata.exif.is_some(), "{format:?} EXIF missing");
        assert_eq!(back.info.metadata.xmp.as_deref(), Some(m.xmp.as_slice()), "{format:?} XMP");
        let iptc_supported = matches!(format, StillFormat::Jpeg { .. } | StillFormat::Png { .. } | StillFormat::Tiff16);
        if iptc_supported {
            assert_eq!(back.info.metadata.iptc.as_deref(), Some(m.iptc.as_slice()), "{format:?} IPTC");
        } else {
            assert_eq!(warnings.len(), 1, "{format:?}: {warnings:?}");
        }
        let got: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| back.frame.signal_at(x, y)).map(|v| (v * 255.0 + 0.5) as u8).collect();
        let (mean, max) = mean_delta_e(&want, &got);
        println!("{:<24} mean deltaE {mean:.3}  max {max:.3}", format.label());
        if tol_mean == 0.0 {
            assert!(max < 1e-9, "{format:?}: lossless format changed pixels ({max})");
        } else {
            assert!(mean < tol_mean, "{format:?}: {mean}");
        }
    }
    // TIFF keeps the EXIF fields (as rebuilt structured fields).
    let t = facet_image::probe(&d.join("out_TIFF_16_bit.tif")).unwrap();
    let x = exif::Reader::new().read_raw(t.metadata.exif.unwrap()).unwrap();
    assert_eq!(x.get_field(Tag::Make, In::PRIMARY).unwrap().display_value().to_string(), "\"FacetCam\"");
    assert!(x.get_field(Tag::FNumber, In::PRIMARY).is_some());
    // EXR: linear light, Rec.709 primaries.
    let exr = d.join("out.exr");
    let warnings = facet_image::save(&exr, &graded, w, h, OutputTransform::Srgb, &still.info.metadata, &ExportOptions { format: StillFormat::Exr, ..Default::default() }).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let back = facet_image::load(&exr).unwrap();
    assert!(back.info.float);
    // EXR carries all three blocks, and the standard attributes other readers show.
    assert_eq!(back.info.metadata.exif.as_deref(), Some(m.exif.as_slice()), "EXR EXIF");
    assert_eq!(back.info.metadata.xmp.as_deref(), Some(m.xmp.as_slice()), "EXR XMP");
    assert_eq!(back.info.metadata.iptc.as_deref(), Some(m.iptc.as_slice()), "EXR IPTC");
    let header = &exr::meta::MetaData::read_from_file(&exr, true).unwrap().headers[0].own_attributes;
    assert_eq!(header.capture_date.as_ref().map(|t| t.to_string()).as_deref(), Some("2026:03:04 05:06:07"));
    assert_eq!(header.aperture, Some(2.8));
    for (x, y) in [(10, 10), (200, 100), (383, 255)] {
        let s = back.frame.signal_at(x, y);
        let i = ((y * w + x) * 4) as usize;
        for c in 0..3 {
            let lin = facet_core::transfer::TransferFn::Srgb.decode(graded[i + c]);
            assert!((s[c] - lin).abs() < 1e-6, "EXR {x},{y}: {s:?}");
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn tiff_float_and_sixteen_bit_sources() {
    let d = dir("tiff");
    let p16 = d.join("a.tif");
    image::ImageBuffer::<image::Rgb<u16>, _>::from_fn(8, 4, |x, _| image::Rgb([x as u16 * 8000, 30000, 65535])).save(&p16).unwrap();
    let s = facet_image::load(&p16).unwrap();
    assert_eq!(s.info.bit_depth, 16);
    assert!((s.frame.signal_at(7, 3)[0] - 56000.0 / 65535.0).abs() < 1e-6);
    let pf = d.join("b.tif");
    image::Rgb32FImage::from_fn(4, 4, |_, _| image::Rgb([2.5f32, 0.18, -0.01])).save(&pf).unwrap();
    let s = facet_image::load(&pf).unwrap();
    assert!(s.info.float);
    assert_eq!(s.frame.signal_at(1, 1), [2.5, 0.18, -0.01]);
    std::fs::remove_dir_all(&d).unwrap();
}

/// The JPEG acceptance on a real photograph:
/// `FACET_TEST_PHOTO=/path/to/photo.jpg cargo test --release -p facet_image -- --ignored`
#[test]
#[ignore]
fn real_photo_round_trip() {
    let Some(src) = std::env::var_os("FACET_TEST_PHOTO").map(PathBuf::from) else { return };
    let t = std::time::Instant::now();
    let still = facet_image::load(&src).unwrap();
    let info = &still.info;
    println!(
        "{}: {}x{} {:?} {} bit, profile {:?} ({} ICC bytes, note {:?}), load {:.2}s",
        src.display(),
        info.width,
        info.height,
        info.format,
        info.bit_depth,
        info.icc_input.as_ref().map(|i| &i.description),
        info.icc.as_ref().map(|i| i.len()).unwrap_or(0),
        info.icc_note,
        t.elapsed().as_secs_f64()
    );
    assert_eq!((still.frame.width, still.frame.height), (info.width, info.height));
    if info.format == Format::Heic {
        // Decode check only: the comparison below decodes with the image crate.
        let mid = still.frame.signal_at(info.width / 2, info.height / 2);
        println!("HEIC centre pixel {mid:?}");
        return;
    }
    let input = InputTransform::IccProfile.prepare_with(info.icc_input.as_ref());
    let p = Pipeline::with_input(input, &Grade::default(), OutputTransform::Srgb);
    let f = &still.frame;
    use rayon::prelude::*;
    let graded: Vec<f32> = (0..f.height)
        .into_par_iter()
        .flat_map_iter(|y| {
            let p = &p;
            (0..f.width).flat_map(move |x| {
                let o = p.process(f.signal_at(x, y));
                [o[0], o[1], o[2], 1.0]
            })
        })
        .collect();
    let out = std::env::temp_dir().join(format!("facet_real_{}.jpg", std::process::id()));
    facet_image::save(&out, &graded, f.width, f.height, OutputTransform::Srgb, &info.metadata, &ExportOptions::default()).unwrap();
    // Colour managed comparison: each file through its own profile to Lab.
    let lab = |path: &Path| -> Vec<[f64; 3]> {
        let icc = facet_image::probe(path).unwrap().icc;
        let srgb = lcms2::Profile::new_srgb();
        let prof = icc.map(|i| lcms2::Profile::new_icc(&i).unwrap()).unwrap_or(srgb);
        let t = lcms2::Transform::<[u8; 3], [f64; 3]>::new(
            &prof,
            lcms2::PixelFormat::RGB_8,
            &lcms2::Profile::new_lab4_context(lcms2::GlobalContext::new(), &lcms2::CIExyY { x: 0.3457, y: 0.3585, Y: 1.0 }).unwrap(),
            lcms2::PixelFormat::Lab_DBL,
            lcms2::Intent::RelativeColorimetric,
        )
        .unwrap();
        let px: Vec<[u8; 3]> = decode_rgb8(path).chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        let mut out = vec![[0.0f64; 3]; px.len()];
        t.transform_pixels(&px, &mut out);
        out
    };
    let (la, lb) = (lab(&src), lab(&out));
    let (mut sum, mut max, mut over) = (0.0, 0.0f64, 0usize);
    for (p, q) in la.iter().zip(&lb) {
        let d = delta_e_2000(*p, *q);
        sum += d;
        max = max.max(d);
        over += (d > 2.0) as usize;
    }
    let mean = sum / la.len() as f64;
    println!("real photo JPEG round trip (colour managed): mean deltaE2000 {mean:.3}, max {max:.3}, {:.2}% of pixels over 2", over as f64 * 100.0 / la.len() as f64);
    let _ = std::fs::remove_file(&out);
    assert!(mean < 0.5, "{mean}");
}

/// HDR and P3 stills: PNG carries cICP (always 16 bit for HDR), EXR records
/// the output primaries, and 8 bit formats refuse HDR.
#[test]
fn hdr_and_p3_stills() {
    let d = dir("hdr");
    let (w, h) = (64u32, 32u32);
    let meta = facet_image::Metadata::default();
    for (output, cicp) in [(OutputTransform::Rec2020Pq, (9u8, 16u8)), (OutputTransform::Rec2020Hlg, (9, 18)), (OutputTransform::DisplayP3, (12, 13))] {
        let p = Pipeline::new(InputTransform::AcesCg, &Grade::default(), output);
        let rgba: Vec<f32> = (0..w * h)
            .flat_map(|i| {
                let v = 4.0 * (i % w) as f32 / (w - 1) as f32;
                let o = p.process([v, v * 0.5, v * 0.25]);
                [o[0], o[1], o[2], 1.0]
            })
            .collect();
        let png = d.join(format!("{output:?}.png"));
        facet_image::save(&png, &rgba, w, h, output, &meta, &ExportOptions { format: StillFormat::Png { sixteen_bit: false }, ..Default::default() }).unwrap();
        let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&png).unwrap()));
        let reader = dec.read_info().unwrap();
        let info = reader.info();
        let c = info.coding_independent_code_points.expect("cICP chunk");
        assert_eq!((c.color_primaries, c.transfer_function, c.matrix_coefficients, c.is_video_full_range_image), (cicp.0, cicp.1, 0, true), "{output:?}");
        assert_eq!(info.bit_depth == png::BitDepth::Sixteen, output.is_hdr(), "{output:?}");
        assert!(info.icc_profile.is_some());

        let exr_path = d.join(format!("{output:?}.exr"));
        facet_image::save(&exr_path, &rgba, w, h, output, &meta, &ExportOptions { format: StillFormat::Exr, ..Default::default() }).unwrap();
        let img = exr::prelude::read_first_rgba_layer_from_file(
            &exr_path,
            |res, _| vec![[0f32; 3]; res.0 * res.1],
            move |px: &mut Vec<[f32; 3]>, pos, (r, g, b, _): (f32, f32, f32, f32)| px[pos.1 * w as usize + pos.0] = [r, g, b],
        )
        .unwrap();
        let red = img.attributes.chromaticities.unwrap().red;
        let want = output.gamut().r;
        assert!((red.0 as f64 - want.0).abs() < 1e-4 && (red.1 as f64 - want.1).abs() < 1e-4, "{output:?} EXR red primary {red:?}");
        // Linear light (reference white 1.0), clipped at the peak for HDR.
        let top = img.layer_data.channel_data.pixels[w as usize - 1][0];
        let want_top = output.curve().decode(rgba[(w as usize - 1) * 4]);
        assert!((top - want_top).abs() < 1e-3 * want_top, "{output:?} EXR top {top} vs {want_top}");
        assert!(top <= output.peak() * 1.001 && top > 1.5, "{output:?} EXR top {top}");

        let jpg = d.join(format!("{output:?}.jpg"));
        let r = facet_image::save(&jpg, &rgba, w, h, output, &meta, &ExportOptions::default());
        assert_eq!(r.is_err(), output.is_hdr(), "{output:?} JPEG");
    }
    std::fs::remove_dir_all(&d).unwrap();
}
