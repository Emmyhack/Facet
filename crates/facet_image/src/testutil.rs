//! Test helpers (not part of the API).

use facet_core::gamut::{self, REC709};
use facet_core::math::Mat3;
use std::path::Path;

/// Minimal uncompressed DNG: one RGGB CFA strip.
pub fn write_dng(path: &Path, w: u32, h: u32, raw: &[u16], orientation: u16, as_shot_neutral: [f64; 3], camera_from_srgb: [[f64; 3]; 3]) {
    // XYZ (D65) -> camera, as DNG ColorMatrix1.
    let xyz_srgb = gamut::rgb_to_xyz(&REC709);
    let cm = Mat3(camera_from_srgb).mul(&xyz_srgb.inverse());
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


/// A `w` x `h` DNG of smooth colour gradients for tests and benchmarks
/// (camera matrix: a plain desaturating one).
pub fn gradient_dng(path: &Path, w: u32, h: u32) {
    let k = [[0.62, 0.30, 0.08], [0.18, 0.72, 0.10], [0.05, 0.25, 0.70]];
    let m = Mat3(k);
    let mut raw = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let s = [0.05 + 0.6 * x as f64 / w as f64, 0.05 + 0.6 * y as f64 / h as f64, 0.3];
            let cam = m.apply(s);
            let c = match (y % 2, x % 2) {
                (0, 0) => 0,
                (1, 1) => 2,
                _ => 1,
            };
            raw.push((cam[c] * 0.8 * 65535.0).round() as u16);
        }
    }
    let white = m.apply([1.0, 1.0, 1.0]);
    let mx = white[0].max(white[1]).max(white[2]);
    write_dng(path, w, h, &raw, 1, white.map(|v| v / mx), k);
}
