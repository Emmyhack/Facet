//! Generic MIDI controllers: Control Change knobs and faders (absolute, or
//! relative in the three common encodings) and notes as buttons. Mappings
//! are learnt (move a control while a target is armed) and saved as JSON.

use crate::{Button, Control, Event};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A MIDI message Facet reads. Channels are 0..15.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Message {
    ControlChange { channel: u8, cc: u8, value: u8 },
    NoteOn { channel: u8, note: u8, velocity: u8 },
    NoteOff { channel: u8, note: u8 },
}

/// Parse one message (running status is resolved by the MIDI layer).
pub fn parse(bytes: &[u8]) -> Option<Message> {
    let (&status, data) = bytes.split_first()?;
    let channel = status & 0x0f;
    match (status & 0xf0, data) {
        (0xb0, &[cc, value, ..]) => Some(Message::ControlChange { channel, cc: cc & 0x7f, value: value & 0x7f }),
        // Note on with velocity 0 is a note off.
        (0x90, &[note, 0, ..]) | (0x80, &[note, _, ..]) => Some(Message::NoteOff { channel, note: note & 0x7f }),
        (0x90, &[note, velocity, ..]) => Some(Message::NoteOn { channel, note: note & 0x7f, velocity }),
        _ => None,
    }
}

/// A physical control on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Cc { channel: u8, cc: u8 },
    Note { channel: u8, note: u8 },
}

/// How a CC knob reports movement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CcMode {
    /// 0..127 is the control's whole range.
    #[default]
    Absolute,
    /// Endless encoders: 1..63 up, 127..65 down (two's complement).
    TwosComplement,
    /// 64 is still: 65.. up, ..63 down.
    BinaryOffset,
    /// Bit 6 is the sign: 1..63 up, 65..127 down.
    SignedBit,
}

impl CcMode {
    pub const ALL: [CcMode; 4] = [CcMode::Absolute, CcMode::TwosComplement, CcMode::BinaryOffset, CcMode::SignedBit];

    pub fn label(self) -> &'static str {
        match self {
            CcMode::Absolute => "Absolute (knob or fader)",
            CcMode::TwosComplement => "Relative (two's complement)",
            CcMode::BinaryOffset => "Relative (offset 64)",
            CcMode::SignedBit => "Relative (sign bit)",
        }
    }

    /// Ticks moved, for a relative mode.
    fn ticks(self, v: u8) -> f32 {
        let v = i32::from(v);
        (match self {
            CcMode::Absolute => 0,
            CcMode::TwosComplement => {
                if v < 64 {
                    v
                } else {
                    v - 128
                }
            }
            CcMode::BinaryOffset => v - 64,
            CcMode::SignedBit => {
                if v < 64 {
                    v
                } else {
                    -(v - 64)
                }
            }
        }) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Control {
        control: Control,
        mode: CcMode,
    },
    /// A note, or a CC sent as on (>= 64) / off.
    Button(Button),
    /// Reset a control to neutral.
    Reset(Control),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Map {
    pub bindings: Vec<(Source, Target)>,
}

/// Turns MIDI messages into events with a [`Map`]; learns new bindings.
#[derive(Default)]
pub struct Translator {
    pub map: Map,
    /// Armed: the next control moved is bound to this target.
    pub learn: Option<Target>,
    /// Last absolute value of each CC, to turn absolute moves into deltas
    /// (the grade can change elsewhere; panels move it relatively).
    last: HashMap<Source, u8>,
    /// CC buttons that are down (a press fires once).
    down: HashMap<Source, bool>,
}

impl Translator {
    pub fn new(map: Map) -> Translator {
        Translator { map, ..Default::default() }
    }

    /// The event for a message, if it is bound. While learning, the message
    /// binds the armed target instead (and returns None).
    pub fn translate(&mut self, m: Message) -> Option<Event> {
        let (source, value, on) = match m {
            Message::ControlChange { channel, cc, value } => (Source::Cc { channel, cc }, value, value >= 64),
            Message::NoteOn { channel, note, velocity } => (Source::Note { channel, note }, velocity, true),
            Message::NoteOff { channel, note } => (Source::Note { channel, note }, 0, false),
        };
        if let Some(target) = self.learn {
            // Learn on a note press or any CC move.
            if matches!(m, Message::NoteOff { .. }) {
                return None;
            }
            self.learn = None;
            self.map.bindings.retain(|(s, _)| *s != source);
            self.map.bindings.push((source, target));
            self.last.insert(source, value);
            return None;
        }
        let target = self.map.bindings.iter().find(|(s, _)| *s == source)?.1;
        match target {
            Target::Control { control, mode: CcMode::Absolute } => {
                let prev = self.last.insert(source, value)?;
                let (lo, hi) = control.range();
                let delta = (f32::from(value) - f32::from(prev)) / 127.0 * (hi - lo);
                (delta != 0.0).then_some(Event::Turn(control, delta / control.step()))
            }
            Target::Control { control, mode } => {
                let t = mode.ticks(value);
                (t != 0.0).then_some(Event::Turn(control, t))
            }
            Target::Button(_) | Target::Reset(_) => {
                let was = self.down.insert(source, on).unwrap_or(false);
                if !on || was {
                    return None;
                }
                Some(match target {
                    Target::Button(b) => Event::Press(b),
                    Target::Reset(c) => Event::Reset(c),
                    Target::Control { .. } => unreachable!(),
                })
            }
        }
    }

    pub fn unbind(&mut self, source: Source) {
        self.map.bindings.retain(|(s, _)| *s != source);
    }
}

impl Map {
    pub fn load(path: &std::path::Path) -> Map {
        std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self).map_err(std::io::Error::other)?)
    }
}

/// Live MIDI input: every connected input port's messages arrive on a channel.
#[cfg(feature = "midi")]
pub struct Input {
    _connections: Vec<midir::MidiInputConnection<()>>,
    pub ports: Vec<String>,
    rx: std::sync::mpsc::Receiver<Message>,
}

#[cfg(feature = "midi")]
impl Input {
    /// Connect to every MIDI input there is now.
    pub fn connect_all() -> Result<Input, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let probe = midir::MidiInput::new("Facet").map_err(|e| e.to_string())?;
        let mut connections = Vec::new();
        let mut ports = Vec::new();
        for port in probe.ports() {
            let name = probe.port_name(&port).unwrap_or_else(|_| "MIDI input".into());
            let input = midir::MidiInput::new("Facet").map_err(|e| e.to_string())?;
            let tx = tx.clone();
            match input.connect(
                &port,
                "facet-in",
                move |_, bytes, _| {
                    if let Some(m) = parse(bytes) {
                        tx.send(m).ok();
                    }
                },
                (),
            ) {
                Ok(c) => {
                    connections.push(c);
                    ports.push(name);
                }
                Err(e) => eprintln!("MIDI: could not open {name}: {e}"),
            }
        }
        Ok(Input { _connections: connections, ports, rx })
    }

    /// Messages received since the last call.
    pub fn drain(&self) -> Vec<Message> {
        self.rx.try_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Axis, WheelName};

    #[test]
    fn parses_messages() {
        assert_eq!(parse(&[0xb3, 7, 100]), Some(Message::ControlChange { channel: 3, cc: 7, value: 100 }));
        assert_eq!(parse(&[0x90, 60, 90]), Some(Message::NoteOn { channel: 0, note: 60, velocity: 90 }));
        assert_eq!(parse(&[0x90, 60, 0]), Some(Message::NoteOff { channel: 0, note: 60 }));
        assert_eq!(parse(&[0x81, 60, 10]), Some(Message::NoteOff { channel: 1, note: 60 }));
        assert_eq!(parse(&[0xf8]), None);
        assert_eq!(parse(&[0xb0, 1]), None);
    }

    #[test]
    fn learns_and_translates() {
        let mut t = Translator::default();
        let gain = Control::Wheel(WheelName::Gain, Axis::Master);
        // Absolute fader: learnt at its current position, then deltas.
        t.learn = Some(Target::Control { control: gain, mode: CcMode::Absolute });
        assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 20, value: 64 }), None);
        assert!(t.learn.is_none());
        let Some(Event::Turn(c, amount)) = t.translate(Message::ControlChange { channel: 0, cc: 20, value: 77 }) else { panic!() };
        assert_eq!(c, gain);
        // 13/127 of the 1.0 range, in steps of 0.005.
        assert!((amount * c.step() - 13.0 / 127.0).abs() < 1e-5);
        assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 20, value: 77 }), None);
        // Another channel is another control: unbound.
        assert_eq!(t.translate(Message::ControlChange { channel: 1, cc: 20, value: 10 }), None);

        // Relative encoders.
        for (mode, up, down) in [(CcMode::TwosComplement, 3, 125), (CcMode::BinaryOffset, 67, 61), (CcMode::SignedBit, 3, 67)] {
            t.learn = Some(Target::Control { control: Control::Exposure, mode });
            t.translate(Message::ControlChange { channel: 0, cc: 21, value: up });
            assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 21, value: up }), Some(Event::Turn(Control::Exposure, 3.0)), "{mode:?}");
            assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 21, value: down }), Some(Event::Turn(Control::Exposure, -3.0)), "{mode:?}");
        }
        assert_eq!(t.map.bindings.len(), 2, "rebinding replaces");

        // Notes and CC buttons fire once per press.
        t.learn = Some(Target::Button(Button::PlayPause));
        t.translate(Message::NoteOn { channel: 9, note: 36, velocity: 100 });
        assert_eq!(t.translate(Message::NoteOn { channel: 9, note: 36, velocity: 100 }), Some(Event::Press(Button::PlayPause)));
        assert_eq!(t.translate(Message::NoteOff { channel: 9, note: 36 }), None);
        t.learn = Some(Target::Reset(Control::Exposure));
        t.translate(Message::ControlChange { channel: 0, cc: 64, value: 127 });
        assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 64, value: 0 }), None);
        assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 64, value: 127 }), Some(Event::Reset(Control::Exposure)));
        assert_eq!(t.translate(Message::ControlChange { channel: 0, cc: 64, value: 127 }), None, "held");

        // Saved and loaded.
        let path = std::env::temp_dir().join(format!("facet_midi_{}.json", std::process::id()));
        t.map.save(&path).unwrap();
        assert_eq!(Map::load(&path), t.map);
        std::fs::remove_file(path).ok();
    }
}
