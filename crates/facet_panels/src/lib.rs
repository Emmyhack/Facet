//! Control panels: what a panel can do to a grade, independent of the
//! hardware. Tangent panels (through Tangent Hub) and generic MIDI
//! controllers both produce [`Event`]s; the app applies them to the
//! selected layer with [`apply`] and runs the [`Button`]s itself.
//! No UI code here.

pub mod midi;
pub mod tangent;

use facet_core::grade::{Primaries, Wheel};
use serde::{Deserialize, Serialize};

/// A wheel of the primaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WheelName {
    Lift,
    Gamma,
    Gain,
    Offset,
}

/// A wheel's axis: the trackball's two directions (as a colour push) or the
/// ring (master).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    X,
    Y,
    Master,
}

/// A continuous control: a knob, a ring or a trackball axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Control {
    Wheel(WheelName, Axis),
    Exposure,
    Temperature,
    Tint,
    Contrast,
    Pivot,
    Saturation,
}

/// A button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Button {
    PlayPause,
    NextFrame,
    PreviousFrame,
    NextClip,
    PreviousClip,
    NextLayer,
    PreviousLayer,
    /// Show the picture without the grade (the viewer's Before).
    Bypass,
    /// Turn the selected layer on or off.
    ToggleLayer,
    AddLayer,
    Undo,
    Redo,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    /// Turned by `amount` in panel units: one detent / tick is 1.0, a
    /// trackball reports fractions. [`apply`] scales it per control.
    Turn(Control, f32),
    Reset(Control),
    Press(Button),
    /// Jog wheel: frames.
    Jog(i32),
}

impl WheelName {
    pub const ALL: [WheelName; 4] = [WheelName::Lift, WheelName::Gamma, WheelName::Gain, WheelName::Offset];

    pub fn label(self) -> &'static str {
        match self {
            WheelName::Lift => "Lift",
            WheelName::Gamma => "Gamma",
            WheelName::Gain => "Gain",
            WheelName::Offset => "Offset",
        }
    }
}

impl Control {
    /// Every control, in a stable order (Tangent parameter ids follow it).
    pub fn all() -> Vec<Control> {
        let mut v = Vec::new();
        for w in WheelName::ALL {
            for a in [Axis::X, Axis::Y, Axis::Master] {
                v.push(Control::Wheel(w, a));
            }
        }
        v.extend([Control::Exposure, Control::Temperature, Control::Tint, Control::Contrast, Control::Pivot, Control::Saturation]);
        v
    }

    pub fn label(self) -> String {
        match self {
            Control::Wheel(w, a) => format!(
                "{} {}",
                w.label(),
                match a {
                    Axis::X => "X",
                    Axis::Y => "Y",
                    Axis::Master => "Master",
                }
            ),
            Control::Exposure => "Exposure".into(),
            Control::Temperature => "Temperature".into(),
            Control::Tint => "Tint".into(),
            Control::Contrast => "Contrast".into(),
            Control::Pivot => "Pivot".into(),
            Control::Saturation => "Saturation".into(),
        }
    }

    /// Change per unit turned: fine enough that a detent is a small step.
    pub fn step(self) -> f32 {
        match self {
            Control::Wheel(WheelName::Offset, _) => 0.002,
            Control::Wheel(_, _) => 0.005,
            Control::Exposure => 0.02,
            Control::Temperature => 20.0,
            Control::Tint => 0.5,
            Control::Contrast | Control::Saturation => 0.01,
            Control::Pivot => 0.005,
        }
    }

    /// The control's range (min, max), for panel displays and MIDI
    /// absolute knobs.
    pub fn range(self) -> (f32, f32) {
        match self {
            Control::Wheel(WheelName::Offset, _) => (-0.25, 0.25),
            Control::Wheel(_, _) => (-0.5, 0.5),
            Control::Exposure => (-4.0, 4.0),
            Control::Temperature => (2000.0, 15000.0),
            Control::Tint => (-100.0, 100.0),
            Control::Contrast | Control::Saturation => (0.0, 2.0),
            Control::Pivot => (0.0, 1.0),
        }
    }
}

impl Button {
    pub const ALL: [Button; 12] = [
        Button::PlayPause,
        Button::NextFrame,
        Button::PreviousFrame,
        Button::NextClip,
        Button::PreviousClip,
        Button::NextLayer,
        Button::PreviousLayer,
        Button::Bypass,
        Button::ToggleLayer,
        Button::AddLayer,
        Button::Undo,
        Button::Redo,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Button::PlayPause => "Play / Pause",
            Button::NextFrame => "Next frame",
            Button::PreviousFrame => "Previous frame",
            Button::NextClip => "Next clip",
            Button::PreviousClip => "Previous clip",
            Button::NextLayer => "Next layer",
            Button::PreviousLayer => "Previous layer",
            Button::Bypass => "Bypass grade",
            Button::ToggleLayer => "Layer on / off",
            Button::AddLayer => "Add layer",
            Button::Undo => "Undo",
            Button::Redo => "Redo",
        }
    }
}

fn wheel(p: &mut Primaries, w: WheelName) -> &mut Wheel {
    match w {
        WheelName::Lift => &mut p.lift,
        WheelName::Gamma => &mut p.gamma,
        WheelName::Gain => &mut p.gain,
        WheelName::Offset => &mut p.offset,
    }
}

/// A trackball push as an RGB change that keeps luma (Rec.709 weights):
/// X runs from cyan-ish to red, Y from yellow to blue, as on a colour wheel
/// with red to the right and blue up.
fn push(x: f32, y: f32) -> [f32; 3] {
    // Hue direction vectors: red at 0 deg, blue at 90 deg (as a vectorscope
    // turned so blue is up). Each is zero-luma.
    const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
    let red = [1.0, 0.0, 0.0];
    let blue = [0.0, 0.0, 1.0];
    let zero_luma = |v: [f32; 3]| {
        let l = v[0] * LUMA[0] + v[1] * LUMA[1] + v[2] * LUMA[2];
        [v[0] - l, v[1] - l, v[2] - l]
    };
    let (r, b) = (zero_luma(red), zero_luma(blue));
    [x * r[0] + y * b[0], x * r[1] + y * b[1], x * r[2] + y * b[2]]
}

/// The control's current value in `p`. Trackball axes have no value of
/// their own (they push the wheel's colour); they read 0.
pub fn value(p: &Primaries, c: Control) -> f32 {
    match c {
        Control::Wheel(w, Axis::Master) => match w {
            WheelName::Lift => p.lift.master,
            WheelName::Gamma => p.gamma.master,
            WheelName::Gain => p.gain.master,
            WheelName::Offset => p.offset.master,
        },
        Control::Wheel(_, _) => 0.0,
        Control::Exposure => p.exposure,
        Control::Temperature => p.temperature,
        Control::Tint => p.tint,
        Control::Contrast => p.contrast,
        Control::Pivot => p.pivot,
        Control::Saturation => p.saturation,
    }
}

/// Turn `c` by `amount` panel units (scaled by [`Control::step`], clamped
/// to [`Control::range`]).
pub fn turn(p: &mut Primaries, c: Control, amount: f32) {
    let d = amount * c.step();
    let (lo, hi) = c.range();
    let clamp = |v: f32| v.clamp(lo, hi);
    match c {
        Control::Wheel(w, Axis::Master) => {
            let wh = wheel(p, w);
            wh.master = clamp(wh.master + d);
        }
        Control::Wheel(w, axis) => {
            let (x, y) = if axis == Axis::X { (d, 0.0) } else { (0.0, d) };
            let v = push(x, y);
            let wh = wheel(p, w);
            for (k, dv) in v.iter().enumerate() {
                wh.rgb[k] = clamp(wh.rgb[k] + dv);
            }
        }
        Control::Exposure => p.exposure = clamp(p.exposure + d),
        Control::Temperature => p.temperature = clamp(p.temperature + d),
        Control::Tint => p.tint = clamp(p.tint + d),
        Control::Contrast => p.contrast = clamp(p.contrast + d),
        Control::Pivot => p.pivot = clamp(p.pivot + d),
        Control::Saturation => p.saturation = clamp(p.saturation + d),
    }
}

/// Set `c` to `v` (absolute controls; a trackball axis is ignored).
pub fn set(p: &mut Primaries, c: Control, v: f32) {
    let (lo, hi) = c.range();
    let v = v.clamp(lo, hi);
    match c {
        Control::Wheel(w, Axis::Master) => wheel(p, w).master = v,
        Control::Wheel(_, _) => {}
        Control::Exposure => p.exposure = v,
        Control::Temperature => p.temperature = v,
        Control::Tint => p.tint = v,
        Control::Contrast => p.contrast = v,
        Control::Pivot => p.pivot = v,
        Control::Saturation => p.saturation = v,
    }
}

/// Back to the neutral value. A trackball axis resets the wheel's colour.
pub fn reset(p: &mut Primaries, c: Control) {
    let d = Primaries::default();
    match c {
        Control::Wheel(w, Axis::Master) => wheel(p, w).master = wheel(&mut d.clone(), w).master,
        Control::Wheel(w, _) => wheel(p, w).rgb = wheel(&mut d.clone(), w).rgb,
        Control::Exposure => p.exposure = d.exposure,
        Control::Temperature => p.temperature = d.temperature,
        Control::Tint => p.tint = d.tint,
        Control::Contrast => p.contrast = d.contrast,
        Control::Pivot => p.pivot = d.pivot,
        Control::Saturation => p.saturation = d.saturation,
    }
}

/// Apply a Turn or Reset to `p`; true if it was one (buttons and jog are
/// the app's).
pub fn apply(p: &mut Primaries, e: &Event) -> bool {
    match *e {
        Event::Turn(c, amount) => turn(p, c, amount),
        Event::Reset(c) => reset(p, c),
        Event::Press(_) | Event::Jog(_) => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turning_scales_clamps_and_resets() {
        let mut p = Primaries::default();
        turn(&mut p, Control::Exposure, 10.0);
        assert!((p.exposure - 0.2).abs() < 1e-6);
        turn(&mut p, Control::Exposure, 1e6);
        assert_eq!(p.exposure, 4.0);
        reset(&mut p, Control::Exposure);
        assert_eq!(p.exposure, Primaries::default().exposure);

        turn(&mut p, Control::Wheel(WheelName::Gain, Axis::Master), 20.0);
        assert!((p.gain.master - 0.1).abs() < 1e-6);
        assert!((value(&p, Control::Wheel(WheelName::Gain, Axis::Master)) - 0.1).abs() < 1e-6);
        set(&mut p, Control::Temperature, 99999.0);
        assert_eq!(p.temperature, 15000.0);
    }

    #[test]
    fn trackball_pushes_colour_not_brightness() {
        let mut p = Primaries::default();
        turn(&mut p, Control::Wheel(WheelName::Lift, Axis::X), 4.0);
        let rgb = p.lift.rgb;
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        assert!(luma.abs() < 1e-6, "{rgb:?}");
        assert!(rgb[0] > 0.0 && rgb[2] < 0.0, "X pushes toward red: {rgb:?}");
        turn(&mut p, Control::Wheel(WheelName::Lift, Axis::Y), 4.0);
        assert!(p.lift.rgb[2] > rgb[2], "Y pushes toward blue");
        reset(&mut p, Control::Wheel(WheelName::Lift, Axis::Y));
        assert_eq!(p.lift.rgb, Primaries::default().lift.rgb);
        assert!(!apply(&mut p, &Event::Press(Button::Undo)));
    }

    #[test]
    fn controls_are_listed_once() {
        let all = Control::all();
        assert_eq!(all.len(), 18);
        let set: std::collections::HashSet<_> = all.iter().collect();
        assert_eq!(set.len(), all.len());
    }
}
