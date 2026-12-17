//! v0.2 acceptance: a tracked window stays within 2 px. A textured object
//! moves, grows and turns over a background panning the other way, through a
//! real H.264 encode and decode; the window is tracked forward from the first
//! frame and backward from the last.

use facet_core::grade::Shape;
use facet_core::tracker::{gray_for_tracking, Mode, ShapeTracker, Similarity};
use facet_io::decode::VideoDecoder;
use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};

const W: u32 = 1280;
const H: u32 = 720;
const N: u32 = 100;
const CENTRE: [f32; 2] = [420.0, 330.0];
const OBJECT_R: f32 = 150.0;

/// The object's motion at frame `f`: from the reference pose at frame 0.
fn motion(f: u32) -> Similarity {
    let t = f as f32 / (N - 1) as f32;
    let r = Similarity { scale: 1.0 + 0.2 * t, angle: (15f32 * (t * 2.5).sin()).to_radians(), t: [0.0, 0.0] };
    let c = r.apply(CENTRE);
    let path = [420.0 * t, 90.0 * (t * std::f32::consts::PI).sin()];
    Similarity { t: [CENTRE[0] - c[0] + path[0], CENTRE[1] - c[1] + path[1]], ..r }
}

fn texture(u: f32, v: f32, k: f32) -> f32 {
    0.5 + 0.17 * ((u * 0.11 + k).sin() + (v * 0.13 - u * 0.05).cos()) * (v * 0.071 + u * 0.023).sin()
        + 0.1 * ((u * 0.31).sin() * (v * 0.27 + k).cos())
}

fn frame(f: u32) -> Vec<f32> {
    let inv = motion(f).inverse();
    let pan = -3.0 * f as f32;
    let mut d = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let p = inv.apply([x as f32, y as f32]);
            let r = ((p[0] - CENTRE[0]).powi(2) + (p[1] - CENTRE[1]).powi(2)).sqrt();
            let a = (OBJECT_R - r).clamp(0.0, 1.0);
            let o = texture(p[0], p[1], 0.0);
            let b = texture(x as f32 - pan, y as f32, 2.0) * 0.8;
            let l = a * o + (1.0 - a) * b;
            d.extend_from_slice(&[l * 1.05, l, l * 0.9 + 0.03 * a, 1.0]);
        }
    }
    d
}

#[test]
fn tracked_window_stays_within_two_pixels() {
    let dir = std::env::temp_dir().join(format!("facet_track_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("moving.mp4");
    let mut enc = VideoEncoder::create(&path, ExportSettings { codec: ExportCodec::H264, width: W, height: H, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
    for f in 0..N {
        enc.write(&frame(f)).unwrap();
    }
    enc.finish().unwrap();
    let mut dec = VideoDecoder::open(&path).unwrap();
    let mut grays = Vec::new();
    while let Some((_, fr)) = dec.next_frame().unwrap() {
        grays.push(gray_for_tracking(&fr, 1920).0);
    }
    assert_eq!(grays.len(), N as usize);
    // A window inside the object, in Facet's coordinates (normalised centre,
    // height units for the radii).
    let window = |m: &Similarity| {
        let c = m.apply(CENTRE);
        Shape::Circle { center: [c[0] / W as f32, c[1] / H as f32], size: [100.0 * m.scale / H as f32, 70.0 * m.scale / H as f32], rotation: m.angle.to_degrees() }
    };
    // Pixel positions of the shape's centre and the ends of its axes.
    let marks = |s: &Shape| {
        let Shape::Circle { center, size, rotation } = s else { unreachable!() };
        let (sn, cs) = rotation.to_radians().sin_cos();
        let c = [center[0] * W as f32, center[1] * H as f32];
        let (a, b) = (size[0] * H as f32, size[1] * H as f32);
        [c, [c[0] + a * cs, c[1] + a * sn], [c[0] - b * sn, c[1] + b * cs]]
    };
    for (name, order) in [("forward", (0..N).collect::<Vec<_>>()), ("backward", (0..N).rev().collect())] {
        let first = order[0];
        let mut t = ShapeTracker::new(grays[first as usize].clone(), window(&motion(first)), Mode::Planar);
        assert!(t.usable());
        let mut worst = (0.0f32, 0);
        for &f in &order[1..] {
            let got = t.advance(grays[f as usize].clone()).unwrap_or_else(|| panic!("{name}: lost at frame {f}"));
            for (a, b) in marks(&got).iter().zip(marks(&window(&motion(f)))) {
                let e = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
                if e > worst.0 {
                    worst = (e, f);
                }
            }
        }
        println!("{name}: worst window error {:.2} px (frame {})", worst.0, worst.1);
        assert!(worst.0 < 2.0, "{name}: {} px at frame {}", worst.0, worst.1);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
