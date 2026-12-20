//! A proxy decodes to the source's signal, downscaled, frame for frame.

use facet_io::decode::VideoDecoder;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
use facet_io::proxy::{make_proxy, proxy_size};
use std::sync::atomic::{AtomicBool, AtomicU64};

/// Frame `t`: smooth gradients that move, so a wrong frame shows up.
fn frame(w: u32, h: u32, t: u32) -> Vec<f32> {
    let mut d = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let u = (x as f32 + 7.0 * t as f32) / w as f32;
            let v = y as f32 / h as f32;
            d.extend_from_slice(&[(u * 3.0).sin() * 0.4 + 0.5, v * 0.8 + 0.1, ((u + v) * 2.0).cos() * 0.35 + 0.45, 1.0]);
        }
    }
    d
}

#[test]
fn proxy_matches_downscaled_source() {
    let dir = std::env::temp_dir().join(format!("facet_proxy_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (w, h, n) = (512u32, 288u32, 12u32);
    // H.264 (B frames: decode order differs from presentation order) and ProRes.
    for codec in [ExportCodec::H264, ExportCodec::ProRes422Hq] {
        let src = dir.join(format!("src.{}", codec.extension()));
        let mut enc = VideoEncoder::create(&src, ExportSettings { codec, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
        for t in 0..n {
            enc.write(&frame(w, h, t)).unwrap();
        }
        enc.finish().unwrap();
        let proxy = dir.join(format!("proxy_{codec:?}.mov"));
        let done = AtomicU64::new(0);
        // Every frame survives the encode (MP4 edit lists once dropped the last).
        let mut d = VideoDecoder::open(&src).unwrap();
        let mut k = 0;
        while d.next_frame().unwrap().is_some() {
            k += 1;
        }
        assert_eq!(k, n, "{codec:?} source");
        make_proxy(&src, &proxy, 2, &done, &AtomicBool::new(false)).unwrap();
        assert_eq!(done.into_inner(), n as u64);
        let mut a = VideoDecoder::open(&src).unwrap();
        let mut b = VideoDecoder::open(&proxy).unwrap();
        assert_eq!(b.info().frame_count, n as u64, "{codec:?}");
        assert_eq!((b.info().width, b.info().height), proxy_size(w, h, 2));
        assert_eq!(b.info().codec, "prores");
        let mut worst = 0.0f32;
        for i in 0..n as u64 {
            let (ia, fa) = a.next_frame().unwrap().unwrap();
            let (ib, fb) = b.next_frame().unwrap().unwrap();
            assert_eq!((ia, ib), (i, i));
            let small = fa.downscale(2);
            // Interior pixels (the scalers treat edges differently); mean error.
            let mut sum = 0.0;
            let mut count = 0;
            for y in 2..fb.height - 2 {
                for x in 2..fb.width - 2 {
                    let (p, q) = (small.signal_at(x, y), fb.signal_at(x, y));
                    for c in 0..3 {
                        sum += (p[c] - q[c]).abs();
                        count += 1;
                    }
                }
            }
            worst = worst.max(sum / count as f32);
        }
        println!("{codec:?} proxy: worst mean signal error {worst:.5}");
        assert!(worst < 0.004, "{codec:?}: {worst}");
    }
    // Cancelling removes the partial file.
    let src = dir.join("src.mp4");
    let proxy = dir.join("cancelled.mov");
    assert!(make_proxy(&src, &proxy, 2, &AtomicU64::new(0), &AtomicBool::new(true)).is_err());
    assert!(!proxy.exists());
    if std::env::var_os("FACET_KEEP").is_none() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
