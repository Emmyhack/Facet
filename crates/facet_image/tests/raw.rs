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

/// Patches of linear sRGB (well inside the range so nothing clips).
fn patches() -> Vec<[f64; 3]> {
    vec![[0.18, 0.18, 0.18], [0.45, 0.20, 0.12], [0.10, 0.35, 0.15], [0.12, 0.16, 0.42], [0.50, 0.45, 0.08], [0.06, 0.06, 0.06], [0.60, 0.60, 0.60], [0.30, 0.12, 0.32]]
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
    facet_image::testutil::write_dng(path, w, h, &raw, orientation, white.map(|v| v / m), K);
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
    let stage = raw.colour.input_stage(&WhiteBalance::AsShot, facet_colour::raw::RawLook::Neutral);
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
                // Plausible: finite, not black or blown out, with detail.
                let (w, h) = (s.frame.width, s.frame.height);
                let lum: Vec<f32> = (0..64 * 64)
                    .map(|i| {
                        let c = s.frame.signal_at((i % 64) * (w - 1) / 63, (i / 64) * (h - 1) / 63);
                        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                    })
                    .collect();
                let mean = lum.iter().sum::<f32>() / lum.len() as f32;
                let sd = (lum.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / lum.len() as f32).sqrt();
                if !lum.iter().all(|v| v.is_finite()) || !(0.002..0.95).contains(&mean) || sd < 0.002 {
                    failed.push(format!("{}: implausible picture (mean {mean}, sd {sd})", p.display()));
                }
                print!("mean {mean:.3} sd {sd:.3}  ");
                println!("{:<40} {:>5}x{:<5} {} {} ({:.2} s)", p.file_name().unwrap().to_string_lossy(), s.frame.width, s.frame.height, r.make, r.model, t.elapsed().as_secs_f64());
            }
            Err(e) => failed.push(format!("{}: {e}", p.display())),
        }
    }
    assert!(failed.is_empty(), "{} of {n} failed: {failed:#?}", failed.len());
}
