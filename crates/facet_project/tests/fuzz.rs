//! Malformed project and timeline files. A project that loads must also
//! resolve its grades and effects and render a pixel without panicking:
//! valid JSON can still carry values no editor would write.

use facet_colour::{InputTransform, Pipeline};
use facet_core::frame::Frame;
use facet_core::fuzz::{run_text, run_with, Rng};
use facet_core::grade::{Curves, HueCurves, Key, Layer, LutOp, MaskComponent, MaskSource, Operation, PhotoControls, Primaries, SkinFidelity, Track};
use facet_project::link::TimelineFile;
use facet_project::{ClipMetadata, EffectParam, EffectSpec, Project};
use serde_json::Value;
use std::sync::Arc;

fn seed() -> String {
    let mut p = Project::default();
    let meta = ClipMetadata { width: 1920, height: 1080, fps_num: 24, fps_den: 1, frame_count: 48, ..Default::default() };
    let id = p.add_clip("/media/A.mov".into(), InputTransform::LogC4Awg4, meta);
    let lut = Arc::new(facet_core::lut::Lut::parse_cube("LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n").unwrap());
    let operations = vec![
        Operation::Primaries(Primaries { exposure: 0.5, ..Default::default() }),
        Operation::Curves(Curves::default()),
        Operation::HueCurves(HueCurves::default()),
        Operation::Lut(LutOp { source: "a.cube".into(), space: Default::default(), lut }),
        Operation::Photo(PhotoControls::default()),
        Operation::Skin(SkinFidelity { richness: 0.2, ..Default::default() }),
    ];
    let mut layer = Layer { id: 1, operations, ..Default::default() };
    for source in [MaskSource::Qualifier(Default::default()), MaskSource::Window(Default::default()), MaskSource::Smart(Default::default())] {
        layer.mask.components.push(MaskComponent { source, ..Default::default() });
    }
    layer.tracks.push(Track { path: "/operations/0/exposure".into(), keys: vec![Key { frame: 0, value: 0.0, ..Default::default() }, Key { frame: 24, value: 1.0, ..Default::default() }] });
    p.grade_mut(id).layers.push(layer);
    let mut fx = EffectSpec { plugin: "p".into(), bundle: "/x".into(), label: "Glow".into(), enabled: true, params: Default::default(), after: true, tracks: Vec::new(), holds: Vec::new() };
    fx.set_key("tint", &EffectParam::Numbers(vec![0.1, 0.2, 0.3]), 0);
    fx.set_key("tint", &EffectParam::Numbers(vec![1.0, 1.0, 1.0]), 10);
    fx.set_key("mode", &EffectParam::Ints(vec![2]), 5);
    fx.set_key("title", &EffectParam::Text("x".into()), 0);
    p.clips[0].effects.push(fx);
    p.to_json().unwrap()
}

/// Load a project and use everything in it: grades at several frames
/// through the CPU pipeline, effects resolved, saved again.
fn exercise(text: &str) {
    let pixels = Frame::from_rgba_f32(2, 2, vec![0.2, 0.4, 0.6, 1.0, 1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.5, 2.0, -0.1, 1.0]);
    {
        let Ok(p) = Project::from_json(text) else { return };
        for clip in &p.clips {
            for frame in [0, 7, 24, u64::MAX] {
                let grade = p.effective_grade(clip.id, frame);
                let pipe = Pipeline::new(clip.input_transform, &grade, p.output_transform);
                for (x, y) in [(0, 0), (1, 1)] {
                    let _ = pipe.output.apply(pipe.grade_pixel(&pixels, x, y, frame as u32, None));
                }
                for fx in &clip.effects {
                    let _ = fx.at(frame);
                }
            }
        }
        let _ = p.to_json();
    }
}

#[test]
fn project_files() {
    let rich = seed();
    let empty = Project::default().to_json().unwrap();
    run_text("project", &[&rich, &empty, r#"{"schema_version":0,"clips":[]}"#], exercise);
}

/// Change one value somewhere in a JSON tree: numbers to extremes, arrays
/// emptied, cut or grown, fields removed, values replaced by other types.
fn mutate_value(rng: &mut Rng, v: &mut Value, depth: usize) {
    let descend = depth < 12 && rng.below(4) != 0;
    match v {
        Value::Object(m) if descend && !m.is_empty() => {
            let k = m.keys().nth(rng.below(m.len())).cloned().unwrap();
            if rng.below(10) == 0 {
                m.remove(&k);
            } else {
                mutate_value(rng, m.get_mut(&k).unwrap(), depth + 1);
            }
        }
        Value::Array(a) if descend && !a.is_empty() => match rng.below(8) {
            0 => a.clear(),
            1 => a.truncate(rng.below(a.len())),
            2 => {
                let item = a[rng.below(a.len())].clone();
                for _ in 0..1 + rng.below(3) {
                    a.push(item.clone());
                }
            }
            3 => a.reverse(),
            _ => {
                let i = rng.below(a.len());
                mutate_value(rng, &mut a[i], depth + 1);
            }
        },
        _ => {
            let scaled = v.as_f64().map(|n| n * (rng.below(2000) as f64 - 1000.0));
            *v = match rng.below(12) {
                0 => Value::from(0),
                1 => Value::from(-1),
                2 => Value::from(u64::MAX),
                3 => Value::from(i64::MIN),
                4 => Value::from(1e38),
                5 => Value::from(-1e38),
                6 => Value::from(1e-40),
                7 => Value::from(4294967296u64),
                8 => Value::Null,
                9 => Value::Array(Vec::new()),
                10 => Value::from(""),
                _ => scaled.map(Value::from).unwrap_or_else(|| v.clone()),
            }
        }
    }
}

#[test]
fn project_values() {
    let rich = seed();
    // A development-era (schema 0) project: grades as bare layer lists.
    let old = r#"{"schema_version":0,"next_id":3,"clips":[],"grades":{"1":[{"name":"A","enabled":true,"opacity":1.0,"operations":[]},{"id":2,"name":"B","mask":{"type":"none"}}]}}"#;
    run_with(
        "project_values",
        &[rich.as_bytes(), old.as_bytes()],
        |rng, input| {
            let Ok(mut v) = serde_json::from_slice::<Value>(input) else { return };
            for _ in 0..1 + rng.below(3) {
                mutate_value(rng, &mut v, 0);
            }
            *input = serde_json::to_vec(&v).unwrap();
        },
        |bytes| exercise(&String::from_utf8_lossy(bytes)),
    );
}

#[test]
fn timeline_files() {
    let seed = r#"{"version":1,"source":"prism","sequence":"Edit","project":"/tmp/e.facet","clips":[{"id":"c1","media":"/m/a.mov","source_start":{"value":0,"timescale":24},"source_duration":{"value":24,"timescale":24},"timeline_start":{"value":0,"timescale":24}}]}"#;
    let dir = std::env::temp_dir().join(format!("facet_fuzz_timeline_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.facet-timeline.json");
    run_text("timeline", &[seed], |text| {
        std::fs::write(&path, text).unwrap();
        let Ok(t) = TimelineFile::load(&path) else { return };
        for c in &t.clips {
            for fps in [(24, 1), (30000, 1001), (0, 0), (u32::MAX, 1)] {
                let _ = (c.source_start.frame(fps.0, fps.1), c.source_duration.frame(fps.0, fps.1), c.timeline_start.seconds());
            }
        }
        let mut p = Project::default();
        let _ = p.apply_timeline(&t, |_| Some((InputTransform::Rec709, ClipMetadata { fps_num: 24, fps_den: 1, ..Default::default() })));
    });
    std::fs::remove_dir_all(dir).ok();
}

/// Inputs the fuzzer found that crashed.
#[test]
fn regressions() {
    // An embedded LUT whose data is shorter than its size.
    let mut v: serde_json::Value = serde_json::from_str(&seed()).unwrap();
    let lut = find_key(&mut v, "data").expect("the seed embeds a LUT");
    *lut = serde_json::json!([0.5, 0.5]);
    assert!(Project::from_json(&v.to_string()).is_err());
    // A schema 0 grade whose layers are not objects.
    let old = r#"{"schema_version":0,"next_id":3,"clips":[],"grades":{"1":[7,{"name":"B"}]}}"#;
    let _ = Project::from_json(old);
    let _ = Project::from_json(r#"[1,2]"#);
}

fn find_key<'a>(v: &'a mut serde_json::Value, key: &str) -> Option<&'a mut serde_json::Value> {
    match v {
        serde_json::Value::Object(m) => {
            if m.contains_key(key) {
                return m.get_mut(key);
            }
            m.values_mut().find_map(|x| find_key(x, key))
        }
        serde_json::Value::Array(a) => a.iter_mut().find_map(|x| find_key(x, key)),
        _ => None,
    }
}
