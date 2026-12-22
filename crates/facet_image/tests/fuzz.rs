//! Malformed metadata for facet_image's own parsers and editors: EXIF
//! (location stripping, orientation reset, fields), IPTC, raw profile text,
//! XMP sidecars, JPEG ExtendedXMP and ICC profiles (see facet_core::fuzz).

use exif::{Field, In, Rational, Tag, Value};
use facet_colour::OutputTransform;
use facet_core::fuzz::{run, run_text};
use facet_image::{extended_xmp, icc, metadata, sidecar, Metadata};

fn exif_seed(gps: bool) -> Vec<u8> {
    let f = |tag, value| Field { tag, ifd_num: In::PRIMARY, value };
    let mut fields = vec![
        f(Tag::Make, Value::Ascii(vec![b"FacetCam".to_vec()])),
        f(Tag::Model, Value::Ascii(vec![b"X1".to_vec()])),
        f(Tag::Orientation, Value::Short(vec![6])),
        f(Tag::DateTimeOriginal, Value::Ascii(vec![b"2026:01:02 03:04:05".to_vec()])),
        f(Tag::ExposureTime, Value::Rational(vec![Rational { num: 1, denom: 125 }])),
        f(Tag::FocalLength, Value::Rational(vec![Rational { num: 50, denom: 1 }])),
        f(Tag::ColorSpace, Value::Short(vec![1])),
    ];
    if gps {
        fields.push(f(Tag::GPSLatitudeRef, Value::Ascii(vec![b"N".to_vec()])));
        fields.push(f(Tag::GPSLatitude, Value::Rational(vec![Rational { num: 6, denom: 1 }, Rational { num: 27, denom: 1 }, Rational { num: 1234, denom: 100 }])));
    }
    metadata::exif_block(&fields).unwrap()
}

#[test]
fn exif() {
    let (plain, gps) = (exif_seed(false), exif_seed(true));
    run("exif", &[&plain, &gps], |b| {
        let mut e = b.to_vec();
        let _ = metadata::strip_exif_gps(&mut e);
        let mut e = b.to_vec();
        metadata::reset_orientation(&mut e);
        let _ = metadata::descriptive_fields(b);
        let m = Metadata { exif: Some(b.to_vec()), iptc: None, xmp: None };
        let _ = (m.capture_time(), m.camera().map(|c| c.crop_factor()), m.has_location());
        let mut m = m;
        m.strip_location();
        let _ = icc::input_from_exif(b);
        let _ = metadata::from_tiff(b);
        let m = Metadata { exif: Some(b.to_vec()), iptc: None, xmp: None };
        metadata::to_exr(&m, &mut Default::default());
    });
}

#[test]
fn iptc() {
    let ds = |d: u8, v: &[u8]| [&[0x1c, 2, d][..], &(v.len() as u16).to_be_bytes(), v].concat();
    let iim = [ds(5, b"Title"), ds(90, b"Lagos"), ds(101, b"Nigeria"), ds(116, b"(c) me")].concat();
    let irb = metadata::irb_from_iptc(&iim);
    run("iptc", &[&iim, &irb], |b| {
        let _ = metadata::strip_iptc_location(b);
        let _ = metadata::iptc_from_irb(b);
    });
    let raw = metadata::encode_raw_profile("iptc", &iim);
    run_text("raw_profile", &[&raw], |t| {
        let _ = metadata::decode_raw_profile(t.as_bytes());
    });
}

#[test]
fn xmp() {
    let lightroom = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="2" exif:GPSLatitude="6,27.2N" photoshop:City='Lagos'><xmp:Label>Red</xmp:Label><exif:GPSLongitude>3,23.1E</exif:GPSLongitude><Iptc4xmpExt:LocationShown><rdf:Bag/></Iptc4xmpExt:LocationShown></rdf:Description></rdf:RDF></x:xmpmeta>"#;
    let element = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating>3</xmp:Rating></rdf:Description></rdf:RDF></x:xmpmeta>"#;
    let closed = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>"#;
    run_text("xmp", &[lightroom, element, closed], |t| {
        if let Some(r) = sidecar::parse_rating(t) {
            let _ = sidecar::patch(t, r);
        }
        let _ = sidecar::patch(t, sidecar::Rating { stars: 4, flag: sidecar::Flag::Pick });
        let _ = metadata::strip_xmp_location(t);
    });
    let lightroom = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.65" crs:Temperature="5650" crs:Tint="+12" crs:WhiteBalance="Custom" crs:ToneCurveName2012="Custom"><crs:PostCropVignetteAmount>-18</crs:PostCropVignetteAmount><crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>64, 52</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012></rdf:Description></rdf:RDF></x:xmpmeta>"#;
    run_text("lightroom", &[lightroom], |t| {
        if let Some(d) = facet_image::lightroom::parse(t) {
            let _ = (d.number("Exposure2012"), d.text("WhiteBalance"), d.has_tone_curve());
        }
    });
    run_text("exif_date", &["2026:01:02 03:04:05", "0000:00:00 00:00:00"], |t| {
        let _ = metadata::DateTime::parse_exif(t);
    });
}

#[test]
fn icc_profiles() {
    let seeds: Vec<Vec<u8>> = [OutputTransform::Rec709, OutputTransform::Srgb, OutputTransform::DisplayP3, OutputTransform::Rec2020Pq].into_iter().map(|o| icc::output_profile(o).unwrap()).collect();
    let refs: Vec<&[u8]> = seeds.iter().map(|s| s.as_slice()).collect();
    run("icc", &refs, |b| {
        let _ = icc::input_from_icc(b);
    });
}

/// Inputs the fuzzer found that crashed.
#[test]
fn regressions() {
    // An attribute-like name with no quote after its '='.
    let x = r#"<rdf:Description exif:GPSLatitude=6 a="b"/>"#;
    assert_eq!(metadata::strip_xmp_location(x), x);
    // A multi-byte character between hex digits.
    assert_eq!(metadata::decode_raw_profile("\niptc\n2\n0é01\n".as_bytes()), None);
    assert_eq!(metadata::decode_raw_profile(b"\niptc\n2\n1c02\n"), Some(vec![0x1c, 0x02]));
}

#[test]
fn extended_xmp() {
    // A packet over one segment, split, then laid out as a JPEG header.
    let mut x = String::from(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="2"><xmp:Big>"#,
    );
    x.push_str(&"history ".repeat(9000));
    x.push_str("</xmp:Big></rdf:Description></rdf:RDF></x:xmpmeta>");
    let split = extended_xmp::split(x.as_bytes()).unwrap();
    let mut jpeg = vec![0xFF, 0xD8];
    for payload in std::iter::once([extended_xmp::STANDARD_SIGNATURE, &split.standard].concat()).chain(split.segments.iter().cloned()) {
        jpeg.extend_from_slice(&[0xFF, 0xE1]);
        jpeg.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        jpeg.extend_from_slice(&payload);
    }
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    let standard = split.standard.clone();
    run("extended_xmp_jpeg", &[&jpeg], |b| {
        let _ = extended_xmp::merge(b, &standard);
    });
    let standard = String::from_utf8(split.standard).unwrap();
    run_text("extended_xmp_packet", &[&standard, &x], |t| {
        let _ = extended_xmp::merge(&jpeg, t.as_bytes());
        let _ = extended_xmp::split(t.as_bytes());
    });
}
