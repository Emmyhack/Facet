//! Camera RAW: a synthetic DNG with a known camera matrix and scene, decoded
//! by LibRaw and rendered through the RAW input stage, must reproduce the
//! scene. Real files from the top camera bodies run when FACET_RAW_SAMPLES
//! names a folder of them.

use facet_colour::raw::WhiteBalance;
use facet_core::gamut::{self, AP1, REC709};
use facet_core::math::Mat3;
use std::path::Path;

/// sRGB (linear) -> camera RGB of the synthetic camera.
const K: [[f64; 3]; 3] = [[0.62, 0.30, 0.08], [0.18, 0.72, 0.10], [0.05, 0.25, 0.70]];

/// Minimal uncompressed DNG: one RGGB CFA strip.
fn write_dng(path: &Path, w: u32, h: u32, raw: &[u16], orientation: u16, as_shot_neutral: [f64; 3]) {
    // XYZ (D65) -> camera, as DNG ColorMatrix1.
    let xyz_srgb = gamut::rgb_to_xyz(&REC709);
    let cm = Mat3(K).mul(&xyz_srgb.inverse());
    enum V {
        Short(Vec<u16>),
        Long(Vec<u32>),
        Byte(Vec<u8>),
        Ascii(&'static str),
        Rational(Vec<(u32, u32)>),
        SRational(Vec<(i32, i32)>),
    }
    let mut tags: Vec<(u16, V)> = vec![
        (254, V::Long(vec![0])),
        (256, V::Long(vec![w])),
        (257, V::Long(vec![h])),
        (258, V::Short(vec![16])),
        (259, V::Short(vec![1])),
        (262, V::Short(vec![32803])),
        (271, V::Ascii("Facet")),
        (272, V::Ascii("Synthetic")),
        (273, V::Long(vec![0])), // patched below
        (274, V::Short(vec![orientation])),
        (277, V::Short(vec![1])),
        (278, V::Long(vec![h])),
        (279, V::Long(vec![w * h * 2])),
        (284, V::Short(vec![1])),
        (33421, V::Short(vec![2, 2])),
        (33422, V::Byte(vec![0, 1, 1, 2])),
        (50706, V::Byte(vec![1, 4, 0, 0])),
        (50708, V::Ascii("Facet Synthetic")),
        (50714, V::Long(vec![0])),
        (50717, V::Long(vec![65535])),
        (50721, V::SRational(cm.0.iter().flatten().map(|v| ((v * 1_000_000.0).round() as i32, 1_000_000)).collect())),
        (50728, V::Rational(as_shot_neutral.iter().map(|v| ((v * 1_000_000.0).round() as u32, 1_000_000)).collect())),
        (50778, V::Short(vec![21])),
    ];
    tags.sort_by_key(|t| t.0);
    let n = tags.len();
    let ifd_size = 2 + n * 12 + 4;
    let mut extra: Vec<u8> = Vec::new();
    let extra_base = 8 + ifd_size;
    // Values that do not fit in 4 bytes go after the IFD; pixels after that.
    let mut entries: Vec<[u8; 12]> = Vec::new();
    let mut strip_entry = 0;
    for (i, (tag, v)) in tags.iter().enumerate() {
        let (typ, count, bytes): (u16, u32, Vec<u8>) = match v {
            V::Short(x) => (3, x.len() as u32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
            V::Long(x) => (4, x.len() as u32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
            V::Byte(x) => (1, x.len() as u32, x.clone()),
            V::Ascii(s) => {
                let mut b = s.as_bytes().to_vec();
                b.push(0);
                (2, b.len() as u32, b)
            }
            V::Rational(x) => (5, x.len() as u32, x.iter().flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes())).collect()),
            V::SRational(x) => (10, x.len() as u32, x.iter().flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes())).collect()),
        };
        if *tag == 273 {
            strip_entry = i;
        }
        let mut e = [0u8; 12];
        e[0..2].copy_from_slice(&tag.to_le_bytes());
        e[2..4].copy_from_slice(&typ.to_le_bytes());
        e[4..8].copy_from_slice(&count.to_le_bytes());
        if bytes.len() <= 4 {
            e[8..8 + bytes.len()].copy_from_slice(&bytes);
        } else {
            let off = (extra_base + extra.len()) as u32;
            e[8..12].copy_from_slice(&off.to_le_bytes());
            extra.extend_from_slice(&bytes);
            if extra.len() % 2 == 1 {
                extra.push(0);
            }
        }
        entries.push(e);
    }
    let strip_off = (extra_base + extra.len()) as u32;
    entries[strip_entry][8..12].copy_from_slice(&strip_off.to_le_bytes());
    let mut out = Vec::new();
    out.extend_from_slice(b"II*\0");
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(n as u16).to_le_bytes());
    for e in &entries {
        out.extend_from_slice(e);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&extra);
    for v in raw {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

/// Patches of linear sRGB (well inside the range so nothing clips).
fn patches() -> Vec<[f64; 3]> {
    vec![
        [0.18, 0.18, 0.18],
        [0.45, 0.20, 0.12],
        [0.10, 0.35, 0.15],
        [0.12, 0.16, 0.42],
        [0.50, 0.45, 0.08],
        [0.06, 0.06, 0.06],
        [0.60, 0.60, 0.60],
        [0.30, 0.12, 0.32],
    ]
}

const P: u32 = 32; // patch size

fn scene(x: u32, y: u32) -> [f64; 3] {
    let p = patches();
    p[((x / P) + (y / P) * 4) as usize % p.len()]
}

fn make_dng(path: &Path, orientation: u16) {
    let (w, h) = (4 * P, 2 * P);
    let k = Mat3(K);
    let mut raw = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let cam = k.apply(scene(x, y));
            let c = match (y % 2, x % 2) {
                (0, 0) => 0,
                (1, 1) => 2,
                _ => 1,
            };
            raw.push((cam[c] * 0.8 * 65535.0).round() as u16);
        }
    }
    // Lit by D65: the neutral is the camera's response to sRGB white.
    let white = k.apply([1.0, 1.0, 1.0]);
    let m = white[0].max(white[1]).max(white[2]);
    write_dng(path, w, h, &raw, orientation, white.map(|v| v / m));
}

#[test]
fn synthetic_dng_reproduces_the_scene() {
    let dir = std::env::temp_dir().join(format!("facet_raw_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("synthetic.dng");
    make_dng(&path, 1);
    assert!(facet_image::is_still(&path));
    let info = facet_image::probe(&path).unwrap();
    assert_eq!(info.format, facet_image::Format::Raw);
    assert_eq!((info.width, info.height), (4 * P, 2 * P));
    let raw = info.raw.clone().unwrap();
    assert_eq!((raw.make.as_str(), raw.model.as_str()), ("Facet", "Synthetic"));
    let still = facet_image::load(&path).unwrap();
    assert_eq!((still.frame.width, still.frame.height), (4 * P, 2 * P));
    let stage = raw.colour.input_stage(&WhiteBalance::AsShot);
    let to_srgb = gamut::conversion(&AP1, &REC709).to_f32();
    // Compare patch centres (demosaicing blurs patch edges), up to one exposure factor.
    let mut ratios = Vec::new();
    for py in 0..2 {
        for px in 0..4 {
            let (x, y) = (px * P + P / 2, py * P + P / 2);
            let srgb = to_srgb.apply(stage.linear(still.frame.signal_at(x, y)));
            let want = scene(x, y);
            for c in 0..3 {
                ratios.push((srgb[c] as f64 / want[c], (px, py, c)));
            }
        }
    }
    let k = ratios[1].0; // grey patch, green
    for (r, at) in &ratios {
        assert!((r / k - 1.0).abs() < 0.01, "patch {at:?}: ratio {r} vs {k} (all: {:?})", ratios.iter().map(|r| r.0).collect::<Vec<_>>());
    }
    println!("synthetic DNG: scene reproduced within 1% (exposure factor {k:.3})");
    // Orientation 6 (rotate 90 CW): LibRaw returns the picture upright.
    let turned = dir.join("turned.dng");
    make_dng(&turned, 6);
    let t = facet_image::load(&turned).unwrap();
    assert_eq!((t.frame.width, t.frame.height), (2 * P, 4 * P));
    // Metadata from the DNG's TIFF structure, orientation reset.
    let cam = t.info.metadata.camera().unwrap();
    assert_eq!(cam.make, "Facet");
    // Half size decoding for previews.
    let half = facet_image::load_with(&path, &facet_image::RawOptions { half_size: true, ..Default::default() }).unwrap();
    assert_eq!((half.frame.width, half.frame.height), (2 * P, P));
    // Keep a sample for app smoke tests when asked.
    if let Some(out) = std::env::var_os("FACET_KEEP_DNG") {
        std::fs::copy(&path, out).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Open every RAW file in FACET_RAW_SAMPLES (for example a folder of
/// raw.pixls.us samples of the top camera bodies) and check each decodes
/// to a plausible picture.
#[test]
#[ignore]
fn raw_samples_open() {
    let Some(dir) = std::env::var_os("FACET_RAW_SAMPLES") else { return };
    let mut n = 0;
    let mut failed = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if !facet_image::raw::is_raw(&p) {
            continue;
        }
        n += 1;
        let t = std::time::Instant::now();
        match facet_image::load(&p) {
            Ok(s) => {
                let r = s.info.raw.as_ref().unwrap();
                println!("{:<40} {:>5}x{:<5} {} {} ({:.2} s)", p.file_name().unwrap().to_string_lossy(), s.frame.width, s.frame.height, r.make, r.model, t.elapsed().as_secs_f64());
            }
            Err(e) => failed.push(format!("{}: {e}", p.display())),
        }
    }
    assert!(failed.is_empty(), "{} of {n} failed: {failed:#?}", failed.len());
}
