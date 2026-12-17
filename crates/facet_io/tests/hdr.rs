//! HDR export: PQ and HLG files carry the right colour tags and HDR10
//! metadata, and decode back to the same light.

use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::Grade;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
use std::path::Path;
use std::process::Command;

/// Linear AP1 ramp across 0 to 8 (beyond the 1000 nit peak) plus colour bars,
/// rendered through the HDR output transform.
fn frame(output: OutputTransform, w: u32, h: u32) -> Vec<f32> {
    let p = Pipeline::new(InputTransform::AcesCg, &Grade::default(), output);
    let mut d = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let t = x as f32 / (w - 1) as f32;
            let lin = if y < h / 2 {
                let v = 8.0 * t * t;
                [v, v, v]
            } else {
                let k = (x * 6 / w) as usize;
                [[1.0, 0.1, 0.1], [0.1, 1.0, 0.1], [0.1, 0.1, 1.0], [1.0, 1.0, 0.1], [0.1, 1.0, 1.0], [1.0, 0.1, 1.0]][k]
            };
            let o = p.process(lin);
            d.extend_from_slice(&[o[0], o[1], o[2], 1.0]);
        }
    }
    d
}

fn ffprobe(path: &Path) -> Option<String> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer,color_primaries,color_space:stream_side_data", "-of", "default=nw=1"])
        .arg(path)
        .output()
        .ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn hdr_exports_are_tagged_and_round_trip() {
    let (w, h) = (256u32, 128u32);
    let dir = std::env::temp_dir().join(format!("facet_hdr_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cases = [
        (OutputTransform::Rec2020Pq, OutputTag::Pq, ExportCodec::H265, "smpte2084"),
        (OutputTransform::Rec2020Pq, OutputTag::Pq, ExportCodec::ProRes422Hq, "smpte2084"),
        (OutputTransform::Rec2020Hlg, OutputTag::Hlg, ExportCodec::H265, "arib-std-b67"),
    ];
    for (output, tag, codec, trc) in cases {
        let src = frame(output, w, h);
        let path = dir.join(format!("hdr_{tag:?}.{}", codec.extension()));
        let mut enc = VideoEncoder::create(&path, ExportSettings { codec, width: w, height: h, fps_num: 24, fps_den: 1, tag }).unwrap();
        for _ in 0..3 {
            enc.write(&src).unwrap();
        }
        let light = enc.light_levels();
        enc.finish().unwrap();

        if tag == OutputTag::Pq {
            // The ramp passes the 1000 nit peak; the bars average far less.
            assert!((light.max_cll - 1000.0).abs() < 5.0, "MaxCLL {}", light.max_cll);
            assert!(light.max_fall > 50.0 && light.max_fall < 1000.0, "MaxFALL {}", light.max_fall);
        }

        let probe = ffprobe(&path);
        if let Some(p) = &probe {
            println!("{codec:?} {tag:?}:\n{p}");
            assert!(p.contains(&format!("color_transfer={trc}")), "{p}");
            assert!(p.contains("color_primaries=bt2020"), "{p}");
            assert!(p.contains("color_space=bt2020nc"), "{p}");
            if tag == OutputTag::Pq {
                assert!(p.contains("Mastering display metadata"), "{p}");
                assert!(p.contains("max_luminance=10000000/10000") || p.contains("max_luminance=1000/1"), "{p}");
                assert!(p.contains("Content light level metadata") && p.contains("max_content=1000"), "{p}");
            }
        } else {
            eprintln!("ffprobe not found: tags not checked");
        }

        // Decode and compare the light: the decoder must pick BT.2020 Y'CbCr.
        let mut dec = facet_io::decode::VideoDecoder::open(&path).unwrap();
        assert_eq!(dec.info().hdr, Some(if tag == OutputTag::Pq { facet_io::HdrTransfer::Pq } else { facet_io::HdrTransfer::Hlg }));
        let f = dec.frame_at(1).unwrap();
        // BT.2124 delta E ITP on patch interiors.
        let curve = output.curve();
        let white = facet_core::transfer::REFERENCE_WHITE_NITS as f64;
        let ictcp = |v: [f32; 3]| facet_colour::metrics::rec2020_nits_to_ictcp(v.map(|c| curve.decode(c) as f64 * white));
        let mut des = Vec::new();
        for y in [h / 4, 3 * h / 4] {
            for x in (8..w - 8).step_by(4) {
                // Skip bar edges (chroma subsampling).
                if y > h / 2 && (x * 6 % w) < 24 {
                    continue;
                }
                let i = ((y * w + x) * 4) as usize;
                let d = facet_colour::metrics::delta_e_itp(ictcp([src[i], src[i + 1], src[i + 2]]), ictcp(f.signal_at(x, y)));
                des.push(d);
            }
        }
        let avg = des.iter().sum::<f64>() / des.len() as f64;
        let max = des.iter().cloned().fold(0.0, f64::max);
        println!("{codec:?} {tag:?}: delta E ITP average {avg:.3}, max {max:.3}");
        // ProRes is near lossless, so it is held to the SDR export limits;
        // that catches matrix and transfer mistakes (decoding these bars with
        // the BT.709 matrix costs about 8 ITP). Lossy 4:2:0 H.265 moves
        // saturated bar chroma by about 5 ten bit codes, so it is only held
        // to its own codec loss.
        let max_limit = if codec == ExportCodec::ProRes422Hq { 2.0 } else { 8.0 };
        assert!(avg < 1.0 && max < max_limit, "{codec:?} {tag:?}: average {avg}, max {max}");
    }
    // HDR in an 8 bit codec is refused.
    let err = VideoEncoder::create(&dir.join("x.mp4"), ExportSettings { codec: ExportCodec::H264, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Pq });
    assert!(err.is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
