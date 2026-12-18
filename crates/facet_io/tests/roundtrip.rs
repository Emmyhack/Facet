//! Export accuracy: encode display frames, decode them back through Facet's
//! own decode path, and measure colour difference (v0.1 criterion: exported
//! file matches the viewer within deltaE 2000 of 1.0).

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_io::cache::FrameCache;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
use facet_io::reader::ClipReader;
use std::sync::{Arc, Mutex};

/// A frame with the 24 ColorChecker patches (6 x 4 grid) and a grey ramp.
fn chart(w: u32, h: u32) -> Vec<f32> {
    let mut d = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = if y >= h * 7 / 8 {
                let v = x as f32 / (w - 1) as f32;
                [v, v, v]
            } else {
                let (col, row) = (x * 6 / w, y * 4 / (h * 7 / 8));
                let p = COLORCHECKER_SRGB8[(row * 6 + col) as usize];
                [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]
            };
            d.extend_from_slice(&[c[0], c[1], c[2], 1.0]);
        }
    }
    d
}

#[test]
fn export_matches_viewer_within_delta_e_1() {
    let (w, h) = (384u32, 256u32);
    let src = chart(w, h);
    let dir = std::env::temp_dir().join(format!("facet_export_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for codec in ExportCodec::ALL {
        let path = dir.join(format!("chart.{}", codec.extension()));
        let mut enc = VideoEncoder::create(&path, ExportSettings { codec, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
        for _ in 0..3 {
            enc.write(&src).unwrap();
        }
        enc.finish().unwrap();

        let cache = Arc::new(Mutex::new(FrameCache::new(64 << 20)));
        let reader = ClipReader::open(&path, 1, cache).unwrap();
        assert_eq!(reader.info().frame_count, 3, "{codec:?}");
        let f = reader.wait(1).unwrap();
        // Patch centres only: chroma subsampling legitimately blurs patch edges.
        let mut des = Vec::new();
        for row in 0..4u32 {
            for col in 0..6u32 {
                let (x, y) = (col * w / 6 + w / 12, row * (h * 7 / 8) / 4 + h * 7 / 64);
                let i = ((y * w + x) * 4) as usize;
                let want = [src[i], src[i + 1], src[i + 2]];
                let got = f.signal_at(x, y);
                des.push(delta_e_2000(rec709_display_to_lab(want), rec709_display_to_lab(got)));
            }
        }
        // Ramp: every 16th pixel.
        for x in (0..w).step_by(16) {
            let y = h - 4;
            let i = ((y * w + x) * 4) as usize;
            des.push(delta_e_2000(rec709_display_to_lab([src[i], src[i + 1], src[i + 2]]), rec709_display_to_lab(f.signal_at(x, y))));
        }
        let avg = des.iter().sum::<f64>() / des.len() as f64;
        let max = des.iter().cloned().fold(0.0, f64::max);
        println!("{:<30} average dE2000 {avg:.3}, max {max:.3}", codec.label());
        assert!(avg < 1.0 && max < 2.0, "{codec:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Stills open at once (header only) and decode on their own thread; a
/// reader dropped while decoding leaves nothing in the cache.
#[test]
fn stills_decode_off_the_opening_thread() {
    let dir = std::env::temp_dir().join(format!("facet_io_still_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("big.jpg");
    let (w, h) = (3000u32, 2000u32);
    let rgba: Vec<f32> = (0..w * h).flat_map(|i| [(i % w) as f32 / w as f32, (i / w) as f32 / h as f32, 0.5, 1.0]).collect();
    facet_image::save(&path, &rgba, w, h, facet_colour::OutputTransform::Rec709, &Default::default(), &Default::default()).unwrap();

    let cache = Arc::new(Mutex::new(FrameCache::new(1 << 30)));
    let reader = ClipReader::open(&path, 7, cache.clone()).unwrap();
    assert_eq!((reader.info().width, reader.info().height, reader.info().frame_count), (w, h, 1));
    let f = reader.wait(0).unwrap();
    assert_eq!((f.width, f.height), (w, h));
    assert!(reader.get(5).is_some(), "every index is the still");
    drop(reader);

    // Dropped straight after opening: the late frame is discarded.
    let reader = ClipReader::open(&path, 8, cache.clone()).unwrap();
    drop(reader);
    std::thread::sleep(std::time::Duration::from_millis(1500));
    assert!(!cache.lock().unwrap().contains((8, 0)));

    // An unreadable file still fails at open.
    let bad = dir.join("bad.jpg");
    std::fs::write(&bad, b"not a jpeg").unwrap();
    assert!(ClipReader::open(&bad, 9, cache).is_err());
    std::fs::remove_dir_all(dir).ok();
}
