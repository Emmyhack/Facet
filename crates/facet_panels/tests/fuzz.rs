//! Malformed input from control surfaces: MIDI messages, saved MIDI maps,
//! and Tangent Hub's framed protocol, which arrives over a socket (see
//! facet_core::fuzz).

use facet_core::fuzz::{run, run_text};
use facet_panels::midi::{parse, CcMode, Map, Source, Target, Translator};
use facet_panels::tangent::{read_frame, In, Out};
use facet_panels::{Button, Control};

#[test]
fn midi_messages() {
    let seeds: &[&[u8]] = &[&[0xb0, 7, 100], &[0x90, 60, 127], &[0x80, 60, 0], &[0xe0, 0, 64], &[0xf8], &[0xc0, 5]];
    let mut learner = Translator::default();
    let learner = std::cell::RefCell::new(&mut learner);
    run("midi", seeds, |b| {
        if let Some(m) = parse(b) {
            let _ = learner.borrow_mut().translate(m);
        }
    });
}

#[test]
fn midi_maps() {
    let dir = std::env::temp_dir().join(format!("facet_fuzz_midi_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("map.json");
    let mut map = Map::default();
    for (i, mode) in CcMode::ALL.into_iter().enumerate() {
        map.bindings.push((Source::Cc { channel: 0, cc: i as u8 }, Target::Control { control: Control::all()[i], mode }));
    }
    map.bindings.push((Source::Note { channel: 1, note: 60 }, Target::Button(Button::ALL[0])));
    map.bindings.push((Source::Note { channel: 1, note: 61 }, Target::Reset(Control::all()[0])));
    map.save(&path).unwrap();
    let seed = std::fs::read_to_string(&path).unwrap();
    run_text("midi_map", &[&seed], |text| {
        std::fs::write(&path, text).unwrap();
        let mut t = Translator::new(Map::load(&path));
        for b in [[0xb0u8, 0, 0], [0xb0, 1, 127], [0xb0, 2, 64], [0xb0, 3, 65], [0x91, 60, 64], [0x91, 61, 1]] {
            if let Some(m) = parse(&b) {
                let _ = t.translate(m);
            }
        }
    });
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn tangent_frames() {
    let frames = [Out::new(0x81).u32(1).frame(), Out::new(0x82).u32(0x100).f32(0.5).frame(), Out::new(0x86).u32(7).u32(1).str("panel").frame(), Out::new(0x87).i32(-3).frame()];
    let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
    run("tangent", &refs, |bytes| {
        let mut r = bytes;
        while let Ok(body) = read_frame(&mut r) {
            let mut m = In(&body);
            while m.u32().is_some() {
                let _ = (m.f32(), m.i32(), m.str());
            }
        }
    });
}
