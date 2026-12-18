//! The Tangent Hub conversation against a stand-in hub on a local port.

use facet_core::grade::Primaries;
use facet_panels::tangent::*;
use facet_panels::{Button, Control, Event};
use std::io::Write;
use std::net::TcpListener;
use std::time::{Duration, Instant};

fn wait_for(t: &Tangent, n: usize) -> Vec<Event> {
    let mut got = Vec::new();
    let start = Instant::now();
    while got.len() < n && start.elapsed() < Duration::from_secs(5) {
        got.extend(t.drain());
        std::thread::sleep(Duration::from_millis(5));
    }
    got
}

#[test]
fn talks_to_the_hub() {
    let hub = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = hub.local_addr().unwrap().to_string();
    let dir = std::env::temp_dir().join(format!("facet_tangent_{}", std::process::id()));
    let controls = write_controls(&dir).unwrap();
    let xml = std::fs::read_to_string(&controls).unwrap();
    assert!(xml.contains("<Name>Lift Master</Name>") && xml.contains("<Name>Play / Pause</Name>"));
    assert_eq!(xml.matches("<Parameter ").count(), Control::all().len());

    let t = Tangent::start(&addr, "Facet", &dir, &dir.join("user"));
    let (mut s, _) = hub.accept().unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(&Out::new(INITIATE_COMMS).u32(5).u32(0).frame()).unwrap();
    let def = read_frame(&mut s).unwrap();
    let mut m = In(&def);
    assert_eq!(m.u32(), Some(APPLICATION_DEFINITION));
    assert_eq!(m.str().as_deref(), Some("Facet"));
    assert_eq!(m.str(), Some(dir.display().to_string()));

    // Turning exposure by 0.1 (value units) is 5 steps of 0.02.
    s.write_all(&Out::new(PARAMETER_CHANGE).u32(parameter_id(Control::Exposure)).f32(0.1).frame()).unwrap();
    s.write_all(&Out::new(PARAMETER_RESET).u32(parameter_id(Control::Saturation)).frame()).unwrap();
    s.write_all(&Out::new(ACTION_ON).u32(action_id(Button::NextClip)).frame()).unwrap();
    s.write_all(&Out::new(TRANSPORT).i32(-3).i32(0).frame()).unwrap();
    // Unknown commands and ids are ignored.
    s.write_all(&Out::new(0x77).u32(1).frame()).unwrap();
    s.write_all(&Out::new(ACTION_ON).u32(12345).frame()).unwrap();
    let got = wait_for(&t, 4);
    assert_eq!(got.len(), 4, "{got:?}");
    assert!(matches!(got[0], Event::Turn(Control::Exposure, a) if (a - 5.0).abs() < 1e-4), "{got:?}");
    assert_eq!(got[1..], [Event::Reset(Control::Saturation), Event::Press(Button::NextClip), Event::Jog(-3)]);

    // Values: asked for after a change, answered from the app's primaries.
    let p = Primaries { exposure: 1.25, ..Default::default() };
    t.set_values(&p);
    let mut m_all = read_frame(&mut s).unwrap();
    assert_eq!(In(&m_all).u32(), Some(ALL_CHANGE));
    m_all.clear();
    s.write_all(&Out::new(PARAMETER_VALUE_REQUEST).u32(parameter_id(Control::Exposure)).frame()).unwrap();
    let v = read_frame(&mut s).unwrap();
    let mut m = In(&v);
    assert_eq!((m.u32(), m.u32(), m.f32(), m.u32()), (Some(PARAMETER_VALUE), Some(parameter_id(Control::Exposure)), Some(1.25), Some(0)));
    assert!(t.connected());
    drop(t);
    std::fs::remove_dir_all(dir).ok();
}
