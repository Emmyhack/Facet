//! Tangent panels (Element, Wave, Ripple, Arc) through Tangent Hub, the
//! vendor's local service, which speaks the Tangent Hub API over TCP on
//! 127.0.0.1:64246. Facet writes a controls file naming its parameters
//! and actions (assign them to panel controls in Tangent Mapper), connects,
//! and turns the hub's messages into [`Event`]s. The connection retries
//! quietly while the hub is not running.
//!
//! Framing: each message is a big-endian u32 byte count, then a u32
//! command and its arguments: u32/i32 big-endian, f32 IEEE big-endian,
//! strings as a u32 byte count and the bytes.
//!
//! Parameter increments from the hub are taken as value units (the hub
//! scales panel movement by the controls file's StepSize).
//! TODO: check increments, jog and display behaviour on real panels.

use crate::{Button, Control, Event};
use facet_core::grade::Primaries;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const HUB_ADDR: &str = "127.0.0.1:64246";

// Hub to application.
pub const INITIATE_COMMS: u32 = 0x01;
pub const PARAMETER_CHANGE: u32 = 0x02;
pub const PARAMETER_RESET: u32 = 0x03;
pub const PARAMETER_VALUE_REQUEST: u32 = 0x04;
pub const ACTION_ON: u32 = 0x08;
pub const TRANSPORT: u32 = 0x0a;
pub const PANEL_CONNECTION_STATE: u32 = 0x30;
// Application to hub.
pub const APPLICATION_DEFINITION: u32 = 0x81;
pub const PARAMETER_VALUE: u32 = 0x82;
pub const ALL_CHANGE: u32 = 0x84;

const PARAM_BASE: u32 = 0x0010_0000;
const ACTION_BASE: u32 = 0x0020_0000;

pub fn parameter_id(c: Control) -> u32 {
    PARAM_BASE + Control::all().iter().position(|x| *x == c).unwrap() as u32
}

pub fn control_of(id: u32) -> Option<Control> {
    Control::all().get(id.checked_sub(PARAM_BASE)? as usize).copied()
}

pub fn action_id(b: Button) -> u32 {
    ACTION_BASE + Button::ALL.iter().position(|x| *x == b).unwrap() as u32
}

pub fn button_of(id: u32) -> Option<Button> {
    Button::ALL.get(id.checked_sub(ACTION_BASE)? as usize).copied()
}

/// A message body (command and arguments) being written.
#[derive(Default)]
pub struct Out(pub Vec<u8>);

impl Out {
    pub fn new(command: u32) -> Out {
        Out(command.to_be_bytes().to_vec())
    }
    pub fn u32(mut self, v: u32) -> Out {
        self.0.extend(v.to_be_bytes());
        self
    }
    pub fn i32(mut self, v: i32) -> Out {
        self.0.extend(v.to_be_bytes());
        self
    }
    pub fn f32(mut self, v: f32) -> Out {
        self.0.extend(v.to_be_bytes());
        self
    }
    pub fn str(mut self, s: &str) -> Out {
        self.0.extend((s.len() as u32).to_be_bytes());
        self.0.extend(s.as_bytes());
        self
    }
    /// The framed message.
    pub fn frame(&self) -> Vec<u8> {
        let mut v = (self.0.len() as u32).to_be_bytes().to_vec();
        v.extend(&self.0);
        v
    }
}

/// Reads a message body.
pub struct In<'a>(pub &'a [u8]);

impl In<'_> {
    pub fn u32(&mut self) -> Option<u32> {
        let (h, t) = self.0.split_first_chunk::<4>()?;
        self.0 = t;
        Some(u32::from_be_bytes(*h))
    }
    pub fn i32(&mut self) -> Option<i32> {
        self.u32().map(|v| v as i32)
    }
    pub fn f32(&mut self) -> Option<f32> {
        self.u32().map(f32::from_bits)
    }
    pub fn str(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        let s = self.0.get(..n)?;
        self.0 = &self.0[n..];
        Some(String::from_utf8_lossy(s).into_owned())
    }
}

/// Read one framed message body (at most 1 MB).
pub fn read_frame(r: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut n = [0u8; 4];
    r.read_exact(&mut n)?;
    let n = u32::from_be_bytes(n) as usize;
    if n > 1 << 20 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Tangent message too large"));
    }
    let mut body = vec![0u8; n];
    r.read_exact(&mut body)?;
    Ok(body)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// The controls file Tangent Hub and Mapper read: Facet's parameters
/// (with ranges and step sizes) and actions.
pub fn controls_xml() -> String {
    let mut x = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<TangentWave fileType=\"ControlSystem\" fileVersion=\"3.0\">\n");
    x += "  <Capabilities>\n    <Jog enabled=\"true\"/>\n    <Shuttle enabled=\"false\"/>\n    <StatusDisplay lineCount=\"3\"/>\n  </Capabilities>\n";
    x += "  <Modes>\n    <Mode id=\"0x00000001\">\n      <Name>Grade</Name>\n    </Mode>\n  </Modes>\n";
    x += "  <Group name=\"Primaries\">\n";
    for c in Control::all() {
        let (lo, hi) = c.range();
        x += &format!(
            "    <Parameter id=\"0x{:08x}\">\n      <Name>{}</Name>\n      <MinValue>{lo}</MinValue>\n      <MaxValue>{hi}</MaxValue>\n      <StepSize>{}</StepSize>\n    </Parameter>\n",
            parameter_id(c),
            xml_escape(&c.label()),
            c.step()
        );
    }
    x += "  </Group>\n  <Group name=\"Facet\">\n";
    for b in Button::ALL {
        x += &format!("    <Action id=\"0x{:08x}\">\n      <Name>{}</Name>\n    </Action>\n", action_id(b), xml_escape(b.label()));
    }
    x += "  </Group>\n</TangentWave>\n";
    x
}

/// Write the controls file into `dir` (Tangent's "system" folder for Facet).
pub fn write_controls(dir: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let p = dir.join("controls.xml");
    std::fs::write(&p, controls_xml())?;
    Ok(p)
}

/// The connection to Tangent Hub, on its own thread.
pub struct Tangent {
    rx: Receiver<Event>,
    /// The primaries the panels show (set by the app when they change).
    values: Arc<Mutex<Primaries>>,
    status: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    stream: Arc<Mutex<Option<TcpStream>>>,
}

impl Tangent {
    /// Connect to the hub at `addr`, as `app_name`, with the controls file
    /// in `sys_dir` and Mapper's saved maps in `user_dir`.
    pub fn start(addr: &str, app_name: &str, sys_dir: &Path, user_dir: &Path) -> Tangent {
        let (tx, rx) = channel();
        let t = Tangent {
            rx,
            values: Arc::new(Mutex::new(Primaries::default())),
            status: Arc::new(Mutex::new("Looking for Tangent Hub".into())),
            stop: Arc::new(AtomicBool::new(false)),
            stream: Arc::new(Mutex::new(None)),
        };
        let (values, status, stop, stream) = (t.values.clone(), t.status.clone(), t.stop.clone(), t.stream.clone());
        let def = Out::new(APPLICATION_DEFINITION).str(app_name).str(&sys_dir.display().to_string()).str(&user_dir.display().to_string());
        let addr = addr.to_string();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match TcpStream::connect(&addr) {
                    Ok(s) => {
                        s.set_nodelay(true).ok();
                        *stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = s.try_clone().ok();
                        *status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = "Connected to Tangent Hub".into();
                        let r = serve(s, &def, &tx, &values, &status);
                        *stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        *status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = format!("Tangent Hub disconnected ({})", r.err().map(|e| e.to_string()).unwrap_or_default());
                    }
                    Err(_) => *status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = "Tangent Hub is not running".into(),
                }
                for _ in 0..20 {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        });
        t
    }

    /// Events since the last call.
    pub fn drain(&self) -> Vec<Event> {
        self.rx.try_iter().collect()
    }

    pub fn status(&self) -> String {
        self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    pub fn connected(&self) -> bool {
        self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
    }

    /// The primaries shown changed (another layer, an edit): the hub asks
    /// for the values again.
    pub fn set_values(&self, p: &Primaries) {
        let mut v = self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if *v == *p {
            return;
        }
        *v = *p;
        drop(v);
        if let Some(s) = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
            s.write_all(&Out::new(ALL_CHANGE).frame()).ok();
        }
    }
}

impl Drop for Tangent {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(s) = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            s.shutdown(Shutdown::Both).ok();
        }
    }
}

fn serve(mut s: TcpStream, def: &Out, tx: &Sender<Event>, values: &Mutex<Primaries>, status: &Mutex<String>) -> std::io::Result<()> {
    let mut w = s.try_clone()?;
    loop {
        let body = read_frame(&mut s)?;
        let mut m = In(&body);
        let Some(cmd) = m.u32() else { continue };
        let event = match cmd {
            INITIATE_COMMS => {
                w.write_all(&def.frame())?;
                None
            }
            PARAMETER_CHANGE => {
                let (id, inc) = (m.u32(), m.f32());
                id.and_then(control_of).zip(inc).map(|(c, inc)| Event::Turn(c, inc / c.step()))
            }
            PARAMETER_RESET => m.u32().and_then(control_of).map(Event::Reset),
            PARAMETER_VALUE_REQUEST => {
                if let Some((id, c)) = m.u32().and_then(|id| control_of(id).map(|c| (id, c))) {
                    let p = values.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let v = crate::value(&p, c);
                    let at_default = v == crate::value(&Primaries::default(), c);
                    w.write_all(&Out::new(PARAMETER_VALUE).u32(id).f32(v).u32(at_default as u32).frame())?;
                }
                None
            }
            ACTION_ON => m.u32().and_then(button_of).map(Event::Press),
            TRANSPORT => m.i32().filter(|j| *j != 0).map(Event::Jog),
            PANEL_CONNECTION_STATE => {
                if let (Some(panel), Some(state)) = (m.u32(), m.u32()) {
                    *status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = format!("Tangent panel {panel} {}", if state != 0 { "connected" } else { "disconnected" });
                }
                None
            }
            _ => None,
        };
        if let Some(e) = event {
            if tx.send(e).is_err() {
                return Ok(());
            }
        }
    }
}
