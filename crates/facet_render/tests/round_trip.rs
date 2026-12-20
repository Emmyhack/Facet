//! v0.3 acceptance: a Facet grade renders identically in Prism.
//!
//! "Facet" here is the grade as the app holds it in memory, rendered with the
//! engine the app drives. "Prism" is a host that only has the saved `.facet`
//! file and the public facet_render API: it opens the project, resolves its
//! clip by source path and source frame, and renders. The two must agree
//! within 1e-4 on every pixel and channel, on the GPU and on the CPU.

use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::frame::{Frame, PixelData, SignalDecode, YuvMatrix};
use facet_core::geometry::Geometry;
use facet_core::grade::*;
use facet_project::link::{Time, TimelineClip, TimelineFile, TIMELINE_VERSION};
use facet_project::{ClipMetadata, Group, Project};
use facet_render::{render_cpu, render_cpu_with, ClipRender, GradeLibrary, Renderer};
use std::path::{Path, PathBuf};

const TOLERANCE: f32 = 1e-4;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("facet_render_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A 10-bit Rec.709 YUV frame (as decoded from video) with a skin-toned
/// ellipse, so masks, skin and the blur pyramid all have something to do.
fn source(w: u32, h: u32) -> Frame {
    let mut d = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let face = ((fx - 0.5) / 0.22).powi(2) + ((fy - 0.45) / 0.3).powi(2) < 1.0;
            let (yy, cb, cr) = if face { (560.0 + 80.0 * fy, 450.0, 600.0) } else { (120.0 + 760.0 * fx, 300.0 + 400.0 * fy, 512.0 + 90.0 * (fx * 9.0).sin()) };
            d.extend_from_slice(&[yy as u16, cb as u16, cr as u16, 1023]);
        }
    }
    Frame { width: w, height: h, data: PixelData::U16(d), decode: SignalDecode::yuv(10, YuvMatrix::Bt709, true) }
}

fn layer(id: u64, ops: Vec<Operation>) -> Layer {
    Layer { id, name: format!("layer {id}"), operations: ops, ..Default::default() }
}

/// A project using most of what a grade can hold: primaries with a keyframed
/// exposure, curves, hue curves, a qualifier and window mask, Skin Fidelity
/// with Skin Protect, a blended layer, a group layer, and a crop.
fn project(media: &Path) -> Project {
    let mut p = Project::default();
    p.output_transform = OutputTransform::Rec709;
    let meta = ClipMetadata { width: 96, height: 64, fps_num: 24000, fps_den: 1001, frame_count: 240, codec: "prores".into(), pixel_format: "yuv422p10le".into() };
    let id = p.add_clip(media.to_path_buf(), InputTransform::Rec709, meta);
    let mut prim = layer(
        1,
        vec![Operation::Primaries(Primaries {
            exposure: 0.3,
            temperature: 5200.0,
            tint: 4.0,
            lift: Wheel { rgb: [0.01, -0.005, 0.0], master: 0.0 },
            gain: Wheel { rgb: [0.0, 0.02, -0.03], master: 0.05 },
            contrast: 1.15,
            ..Default::default()
        })],
    );
    prim.tracks = vec![Track { path: "/operations/0/exposure".into(), keys: vec![Key { frame: 0, value: -0.4, ..Default::default() }, Key { frame: 48, value: 0.6, ..Default::default() }] }];
    let curves = layer(2, vec![Operation::Curves(Curves { master: vec![[0.0, 0.0], [0.3, 0.25], [0.7, 0.78], [1.0, 1.0]], ..Default::default() })]);
    let mut masked = layer(3, vec![Operation::Primaries(Primaries { exposure: -0.5, ..Default::default() })]);
    masked.mask = Mask {
        enabled: true,
        invert: false,
        components: vec![
            MaskComponent {
                enabled: true,
                combine: Combine::Add,
                invert: false,
                source: MaskSource::Qualifier(Qualifier { luma_enabled: true, luma_low: 0.5, luma_high: 1.0, luma_softness: 0.1, ..Default::default() }),
            },
            MaskComponent {
                enabled: true,
                combine: Combine::Add,
                invert: false,
                source: MaskSource::Window(Window {
                    shape: Shape::Circle { center: [0.2, 0.8], size: [0.15, 0.1], rotation: 20.0 },
                    feather_inside: 0.02,
                    feather_outside: 0.05,
                    ..Default::default()
                }),
            },
        ],
    };
    masked.opacity = 0.8;
    masked.blend = BlendMode::Luminosity;
    let mut skin = layer(4, vec![Operation::Skin(SkinFidelity { richness: 0.4, warmth: 0.3, lift: 0.2, anti_ash: 0.5 })]);
    skin.skin_protect = 0.0;
    let mut look = layer(5, vec![Operation::Primaries(Primaries { temperature: 3800.0, gain: Wheel { rgb: [0.0, 0.05, 0.08], master: 0.0 }, ..Default::default() })]);
    look.skin_protect = 0.85;
    p.grade_mut(id).layers = vec![prim, curves, masked, skin, look];
    p.groups.push(Group { id: 900, name: "scene".into(), grade: Grade { layers: vec![layer(6, vec![Operation::Primaries(Primaries { contrast: 0.95, ..Default::default() })])] } });
    let clip = p.clip_mut(id).unwrap();
    clip.group = Some(900);
    clip.geometry = Geometry { crop: [0.05, 0.1, 0.9, 0.8], ..Default::default() };
    p
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn facet_grade_renders_identically_in_prism() {
    let dir = scratch("identical");
    let media = dir.join("A001_C003.mov");
    let facet = project(&media);
    let path = dir.join("edit.facet");
    facet.save(&path).unwrap();

    // Prism: only the file. A host clip starting 2 s into the source.
    let lib = GradeLibrary::open(&path).unwrap();
    let start = Time { value: 2002, timescale: 1000 };
    let frame_no = start.frame(24000, 1001);
    assert_eq!(frame_no, 48);
    let frame = source(96, 64);
    for f in [0, 24, frame_no] {
        let clip = &facet.clips[0];
        let ours = ClipRender::new(&facet, clip, f);
        let theirs = lib.clip_render(&media, f).expect("Prism finds the clip by its source path");
        assert_eq!(ours.grade, theirs.grade, "frame {f}: resolved grades differ");

        let (w, h, cpu_facet) = render_cpu(&frame, &ours, f as u32);
        let (w2, h2, cpu_prism) = render_cpu(&frame, &theirs, f as u32);
        assert_eq!((w, h), (w2, h2));
        let cpu = worst(&cpu_facet, &cpu_prism);
        eprintln!("frame {f}: CPU Facet vs Prism {cpu:.2e} ({w}x{h})");
        assert!(cpu <= TOLERANCE);

        let Ok(mut gpu_facet) = Renderer::new() else {
            eprintln!("SKIPPING GPU half: no GPU");
            continue;
        };
        let mut gpu_prism = Renderer::new().unwrap();
        let (gw, gh, a) = gpu_facet.render(&frame, &ours, f as u32).unwrap();
        let (_, _, b) = gpu_prism.render(&frame, &theirs, f as u32).unwrap();
        assert_eq!((gw, gh), (w, h));
        let gpu = worst(&a, &b);
        eprintln!("frame {f}: GPU Facet vs Prism {gpu:.2e}");
        assert!(gpu <= TOLERANCE, "frame {f}: GPU renders differ by {gpu}");
        // And the host's GPU render is the grade (the CPU reference), not
        // two copies of the same mistake.
        let reference = worst(&b, &cpu_facet);
        eprintln!("frame {f}: Prism GPU vs CPU reference {reference:.2e}");
        assert!(reference <= 1e-3, "frame {f}: GPU vs CPU reference {reference}");
    }
}

#[test]
fn live_link_follows_saves() {
    let dir = scratch("live");
    let media = dir.join("clip.mov");
    let path = dir.join("live.facet");
    let mut p = project(&media);
    p.save(&path).unwrap();
    let mut lib = GradeLibrary::open(&path).unwrap();
    assert!(!lib.reload_if_changed().unwrap(), "nothing saved yet");
    let frame = source(48, 32);
    let before = render_cpu(&frame, &lib.clip_render(&media, 0).unwrap(), 0).2;

    // A grade change in Facet, saved: the host picks it up on its next poll.
    let id = p.clips[0].id;
    p.grade_mut(id).layers[1].operations[0] = Operation::Curves(Curves { master: vec![[0.0, 0.1], [1.0, 0.9]], ..Default::default() });
    std::thread::sleep(std::time::Duration::from_millis(20));
    p.save(&path).unwrap();
    assert!(lib.reload_if_changed().unwrap());
    assert!(!lib.reload_if_changed().unwrap());
    let after = render_cpu(&frame, &lib.clip_render(&media, 0).unwrap(), 0).2;
    assert!(worst(&before, &after) > 0.01, "the new grade renders");
    let expected = render_cpu(&frame, &ClipRender::new(&p, &p.clips[0], 0), 0).2;
    assert!(worst(&after, &expected) <= TOLERANCE);

    // A broken write keeps the last good grades.
    std::fs::write(&path, "{ not json").unwrap();
    assert!(lib.reload_if_changed().is_err());
    assert!(lib.clip_render(&media, 0).is_some());
}

#[test]
fn open_in_facet_timeline() {
    let dir = scratch("timeline");
    let (a, b) = (dir.join("a.mov"), dir.join("b.mov"));
    let t = |v| Time { value: v, timescale: 24 };
    let tl = TimelineFile {
        version: TIMELINE_VERSION,
        source: "prism".into(),
        sequence: "Interview".into(),
        project: dir.join("Interview.facet"),
        clips: vec![
            TimelineClip { id: "1".into(), media: a.clone(), source_start: t(10), source_duration: t(48), timeline_start: t(0) },
            TimelineClip { id: "2".into(), media: b.clone(), source_start: t(0), source_duration: t(24), timeline_start: t(48) },
        ],
    };
    let tl_path = dir.join("Interview.facet-timeline.json");
    tl.save(&tl_path).unwrap();

    // Facet's side of "Open in Facet".
    let back = TimelineFile::load(&tl_path).unwrap();
    assert_eq!(back, tl);
    let mut p = Project::default();
    p.apply_timeline(&back, |_| Some((InputTransform::Rec709, ClipMetadata { fps_num: 24, fps_den: 1, ..Default::default() })));
    let id = p.clip_for_media(&b).unwrap().id;
    p.grade_mut(id).layers.push(layer(1, vec![Operation::Primaries(Primaries { exposure: 1.0, ..Default::default() })]));
    p.save(&back.project).unwrap();

    // Prism's side: every one of its clips resolves to a grade.
    let lib = GradeLibrary::open(&tl.project).unwrap();
    for c in &tl.clips {
        let r = lib.clip_render(&c.media, c.source_start.frame(24, 1)).unwrap();
        let host = &lib.project().clip(r.clip).unwrap().host_clips;
        assert!(host.iter().any(|h| h.id == c.id && h.source == "prism"));
    }
    assert!(lib.clip_render(&a, 0).unwrap().grade.is_neutral());
    let graded = lib.clip_render(&b, 0).unwrap();
    assert!(!graded.grade.is_neutral());
    let px = Frame::from_rgba_f32(1, 1, vec![0.18, 0.18, 0.18, 1.0]);
    let neutral = Pipeline::new(InputTransform::LinearRec709, &Grade::default(), OutputTransform::Rec709);
    let lin = ClipRender { input: InputTransform::LinearRec709.prepare(), ..graded };
    assert!(render_cpu(&px, &lin, 0).2[1] > neutral.output.apply(neutral.grade_pixel(&px, 0, 0, 0, None))[1] + 0.05, "one stop brighter");
}

#[test]
fn smart_masks_render_identically() {
    use facet_core::grade::SmartMask;
    use facet_core::matte::SmartKind;
    let Ok(rt) = facet_ml::Runtime::shared() else {
        eprintln!("SKIPPING: no ONNX Runtime");
        return;
    };
    let dir = scratch("smart");
    let models = dir.join("models");
    facet_ml::testutil::install_test_model(&models, "subject", 64, [8.0, 0.0, -8.0], 0.0).unwrap();
    let media = dir.join("clip.mov");
    let mut p = project(&media);
    let id = p.clips[0].id;
    let mut l = layer(7, vec![Operation::Primaries(Primaries { exposure: 1.0, saturation: 0.3, ..Default::default() })]);
    l.mask = Mask {
        enabled: true,
        components: vec![MaskComponent { source: MaskSource::Smart(SmartMask { kind: SmartKind::Background, ..Default::default() }), ..Default::default() }],
        ..Default::default()
    };
    p.grade_mut(id).layers.push(l);
    let path = dir.join("smart.facet");
    p.save(&path).unwrap();
    let lib = GradeLibrary::open(&path).unwrap();
    let settings = lib.clip_render(&media, 0).unwrap();
    assert!(settings.uses_smart());

    // Both sides make the mattes from the same frame with the same models.
    let frame = source(96, 64);
    let mut sm = facet_ml::SmartModels::load(rt, &[models]);
    let mattes = sm.frame_mattes(&frame, &settings.input, settings.geometry.as_ref()).unwrap();
    assert_eq!(mattes.present, [true, false, false]);
    let ours = ClipRender::new(&p, &p.clips[0], 0);
    let (_, _, a) = render_cpu_with(&frame, &ours, 0, Some(&mattes));
    let (_, _, b) = render_cpu_with(&frame, &settings, 0, Some(&mattes));
    assert!(worst(&a, &b) <= TOLERANCE);
    let (_, _, none) = render_cpu(&frame, &settings, 0);
    assert!(worst(&b, &none) > 0.01, "the smart mask changes the picture");
    if let Ok(mut r) = Renderer::new() {
        let (_, _, g) = r.render_with(&frame, &settings, 0, Some(&mattes)).unwrap();
        let d = worst(&g, &b);
        eprintln!("smart mask: Prism GPU vs CPU reference {d:.2e}");
        assert!(d <= 1e-3);
    }
}
