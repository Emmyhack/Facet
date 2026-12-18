//! Grade data model: a grade is an ordered stack of layers, each holding typed
//! operations. This is the exact structure serialised into .facet files and
//! read by Prism, so every field has a serde default for forward compatibility.

use crate::lut::Lut;
use crate::transfer::acescct_encode;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// ACEScct value of 18% grey: the default contrast pivot.
pub fn default_pivot() -> f32 {
    acescct_encode(0.18)
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Grade {
    pub layers: Vec<Layer>,
}

impl Grade {
    /// Whether any active mask reads a smart mask matte (the frame then
    /// needs its mattes from the models).
    pub fn uses_smart(&self) -> bool {
        self.smart_needs().iter().any(|n| *n)
    }

    /// Which matte layers (subject, face, sky) the active smart masks read.
    pub fn smart_needs(&self) -> [bool; crate::matte::LAYERS] {
        let mut needs = [false; crate::matte::LAYERS];
        for l in self.layers.iter().filter(|l| l.enabled && l.mask.is_active()) {
            for c in l.mask.components.iter().filter(|c| c.enabled) {
                if let MaskSource::Smart(s) = &c.source {
                    needs[s.kind.layer() as usize] = true;
                }
            }
        }
        needs
    }

    pub fn is_neutral(&self) -> bool {
        self.layers.iter().all(|l| !l.enabled || l.opacity == 0.0 || l.operations.iter().all(Operation::is_neutral))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Layer {
    pub id: u64,
    pub name: String,
    pub enabled: bool,
    /// 0..1. The layer result is mixed with its input by this amount.
    pub opacity: f32,
    pub blend: BlendMode,
    pub mask: Mask,
    pub operations: Vec<Operation>,
    /// Keyframed parameters (empty: everything is static).
    pub tracks: Vec<Track>,
    /// Skin Protect strength (0 off, 1 full): skin keeps the hue and chroma
    /// it had before this layer, while the layer's lightness change applies.
    pub skin_protect: f32,
}

impl Default for Layer {
    fn default() -> Self {
        Layer {
            id: 0,
            name: "Layer".into(),
            enabled: true,
            opacity: 1.0,
            blend: BlendMode::Normal,
            mask: Mask::default(),
            operations: Vec::new(),
            tracks: Vec::new(),
            skin_protect: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    /// The layer's result.
    #[default]
    Normal,
    /// Input + result, in linear light.
    Add,
    /// Input × result, in linear light.
    Multiply,
    /// Input + result − input × result, in linear light (the product
    /// term clipped at 1, so highlights above 1 never darken).
    Screen,
    /// The brighter of input and result, per channel.
    Lighten,
    /// The darker of input and result, per channel.
    Darken,
    /// The result's colour at the input's lightness.
    Color,
    /// The input's colour at the result's lightness.
    Luminosity,
}

impl BlendMode {
    pub const ALL: [BlendMode; 8] = [BlendMode::Normal, BlendMode::Add, BlendMode::Multiply, BlendMode::Screen, BlendMode::Lighten, BlendMode::Darken, BlendMode::Color, BlendMode::Luminosity];

    pub fn label(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Add => "Add",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Lighten => "Lighten",
            BlendMode::Darken => "Darken",
            BlendMode::Color => "Color",
            BlendMode::Luminosity => "Luminosity",
        }
    }

    /// The code the GPU program carries.
    pub fn code(self) -> u32 {
        BlendMode::ALL.iter().position(|m| *m == self).unwrap() as u32
    }
}

/// Layer mask: where the layer applies. An empty mask is the whole frame.
/// Components combine in order onto the first one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Mask {
    pub enabled: bool,
    pub invert: bool,
    pub components: Vec<MaskComponent>,
}

impl Default for Mask {
    fn default() -> Self {
        Mask { enabled: true, invert: false, components: Vec::new() }
    }
}

impl Mask {
    pub fn is_active(&self) -> bool {
        self.enabled && self.components.iter().any(|c| c.enabled)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskComponent {
    pub enabled: bool,
    pub combine: Combine,
    pub invert: bool,
    pub source: MaskSource,
}

impl Default for MaskComponent {
    fn default() -> Self {
        MaskComponent { enabled: true, combine: Combine::Add, invert: false, source: MaskSource::Window(Window::default()) }
    }
}

/// How a component joins the mask built so far (m) with its own value (c).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Combine {
    /// max(m, c)
    #[default]
    Add,
    /// m * (1 - c)
    Subtract,
    /// min(m, c)
    Intersect,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MaskSource {
    Qualifier(Qualifier),
    Window(Window),
    /// A matte from an on-device model (subject, face, sky, background).
    Smart(SmartMask),
}

/// A smart mask: the model's matte for `kind`, remapped so `low` becomes
/// 0 and `high` becomes 1 (a soft step), to tighten or loosen its edge.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmartMask {
    pub kind: crate::matte::SmartKind,
    pub low: f32,
    pub high: f32,
}

impl Default for SmartMask {
    fn default() -> Self {
        SmartMask { kind: Default::default(), low: 0.1, high: 0.9 }
    }
}

/// HSL key on the layer input (ACEScct), using the hue curves' axes: hue is
/// the opponent angle (0..1, 0 = red), saturation the opponent chroma and
/// luma the AP1 weighted sum. Ranges are soft edged by `*_softness`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Qualifier {
    pub hue_enabled: bool,
    pub hue_center: f32,
    /// Half width of the fully keyed hue range.
    pub hue_width: f32,
    pub hue_softness: f32,
    pub sat_enabled: bool,
    pub sat_low: f32,
    pub sat_high: f32,
    pub sat_softness: f32,
    pub luma_enabled: bool,
    pub luma_low: f32,
    pub luma_high: f32,
    pub luma_softness: f32,
    /// Matte values at or below this become 0.
    pub clean_black: f32,
    /// Matte values at or above 1 - this become 1.
    pub clean_white: f32,
    /// Blur radius of the matte in pixels (removes chatter and noise).
    pub denoise: f32,
}

impl Default for Qualifier {
    fn default() -> Self {
        Qualifier {
            hue_enabled: true,
            hue_center: 0.0,
            hue_width: 0.05,
            hue_softness: 0.05,
            sat_enabled: true,
            sat_low: 0.02,
            sat_high: 2.0,
            sat_softness: 0.02,
            luma_enabled: true,
            luma_low: 0.0,
            luma_high: 1.5,
            luma_softness: 0.05,
            clean_black: 0.0,
            clean_white: 0.0,
            denoise: 0.0,
        }
    }
}

/// A power window. Coordinates: x across the width and y down the height,
/// both 0..1; lengths in units of the image height (so a circle stays round).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Window {
    pub shape: Shape,
    /// Softness inside the edge (height units).
    pub feather_inside: f32,
    /// Softness outside the edge (height units).
    pub feather_outside: f32,
}

impl Default for Window {
    fn default() -> Self {
        Window { shape: Shape::default(), feather_inside: 0.0, feather_outside: 0.05 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Shape {
    /// Ellipse: `size` holds the two radii, `rotation` is in degrees.
    Circle { center: [f32; 2], size: [f32; 2], rotation: f32 },
    /// Rectangle: `size` holds the half width and half height; `roundness`
    /// (0..1) rounds the corners.
    Linear { center: [f32; 2], size: [f32; 2], rotation: f32, roundness: f32 },
    /// Closed polygon (image x/y coordinates), up to [`Shape::MAX_POINTS`].
    Polygon { points: Vec<[f32; 2]> },
    /// Half plane through `center`: 1 on the side `rotation` (degrees,
    /// 0 = up) points to, softened by the feathers.
    Gradient { center: [f32; 2], rotation: f32 },
}

impl Shape {
    pub const MAX_POINTS: usize = 32;
}

impl Default for Shape {
    fn default() -> Self {
        Shape::Circle { center: [0.5, 0.5], size: [0.25, 0.25], rotation: 0.0 }
    }
}

/// Keyframes for one numeric parameter of a layer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Track {
    /// JSON pointer into the layer, e.g. `/operations/0/exposure`.
    pub path: String,
    /// Sorted by frame.
    pub keys: Vec<Key>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Key {
    /// Frame number within the clip.
    pub frame: u64,
    pub value: f32,
    /// Easing of the segment from this key to the next.
    pub easing: Easing,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Easing {
    #[default]
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    /// Keep this key's value until the next key.
    Hold,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Operation {
    Primaries(Primaries),
    Curves(Curves),
    HueCurves(HueCurves),
    Lut(LutOp),
    Photo(PhotoControls),
    Skin(SkinFidelity),
}

/// Skin Fidelity controls, applied through the automatic skin matte in
/// OKLCh. All 0 is neutral.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkinFidelity {
    /// -1..1: skin chroma.
    pub richness: f32,
    /// -1..1: skin hue, + golden, - rosy.
    pub warmth: f32,
    /// -1..1: skin lightness.
    pub lift: f32,
    /// 0..1: restores chroma lost in the shadows of deeper skin tones.
    pub anti_ash: f32,
}

/// Photo style controls (they work on video too). All amounts are -1..1
/// unless noted; 0 is neutral.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoControls {
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    /// Mid scale local contrast (radius 2% of the height).
    pub clarity: f32,
    /// Fine detail (radius 0.25% of the height).
    pub texture: f32,
    pub dehaze: f32,
    /// Saturation that favours muted colours.
    pub vibrance: f32,
    /// Negative darkens the corners.
    pub vignette: f32,
    /// Distance from the centre (0..1 of the half diagonal) where it starts.
    pub vignette_midpoint: f32,
    /// Width of the vignette ramp (0..1).
    pub vignette_feather: f32,
    /// 0..1
    pub grain: f32,
    /// Grain cell size in source pixels (1..4).
    pub grain_size: f32,
}

impl Default for PhotoControls {
    fn default() -> Self {
        PhotoControls {
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            clarity: 0.0,
            texture: 0.0,
            dehaze: 0.0,
            vibrance: 0.0,
            vignette: 0.0,
            vignette_midpoint: 0.5,
            vignette_feather: 0.5,
            grain: 0.0,
            grain_size: 1.5,
        }
    }
}

impl PhotoControls {
    /// Whether these settings read the blur pyramid.
    pub fn is_spatial(&self) -> bool {
        self.clarity != 0.0 || self.texture != 0.0 || self.dehaze != 0.0
    }
}

impl Operation {
    pub fn name(&self) -> &'static str {
        match self {
            Operation::Primaries(_) => "Primaries",
            Operation::Curves(_) => "Curves",
            Operation::HueCurves(_) => "Hue curves",
            Operation::Lut(_) => "LUT",
            Operation::Photo(_) => "Photo controls",
            Operation::Skin(_) => "Skin fidelity",
        }
    }

    pub fn is_neutral(&self) -> bool {
        match self {
            Operation::Primaries(p) => *p == Primaries::default(),
            Operation::Curves(c) => *c == Curves::default(),
            Operation::HueCurves(h) => *h == HueCurves::default(),
            Operation::Lut(_) => false,
            Operation::Photo(p) => *p == PhotoControls::default(),
            Operation::Skin(k) => *k == SkinFidelity::default(),
        }
    }
}

/// A colour wheel: per channel offsets plus a master value. Defaults to zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Wheel {
    pub rgb: [f32; 3],
    pub master: f32,
}

impl Wheel {
    pub fn channel(&self, c: usize) -> f32 {
        self.rgb[c] + self.master
    }
}

/// Primary corrections. Exposure and white balance act on scene linear light,
/// everything else on ACEScct values.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Primaries {
    /// Stops.
    pub exposure: f32,
    /// Declared scene white in Kelvin. 6500 is neutral; higher warms the image.
    pub temperature: f32,
    /// -100..100. Positive pushes toward magenta.
    pub tint: f32,
    /// Added to the signal.
    pub offset: Wheel,
    /// Moves blacks (ACEScct 0) while holding 1.0.
    pub lift: Wheel,
    /// Power: positive brightens mids. Exponent is 2^-(value).
    pub gamma: Wheel,
    /// Multiplies, holding 0. Effective gain is 1 + value.
    pub gain: Wheel,
    pub contrast: f32,
    pub pivot: f32,
    pub saturation: f32,
}

impl Default for Primaries {
    fn default() -> Self {
        Primaries {
            exposure: 0.0,
            temperature: 6500.0,
            tint: 0.0,
            offset: Wheel::default(),
            lift: Wheel::default(),
            gamma: Wheel::default(),
            gain: Wheel::default(),
            contrast: 1.0,
            pivot: default_pivot(),
            saturation: 1.0,
        }
    }
}

/// A list of (x, y) control points. Empty means the curve's default.
pub type Points = Vec<[f32; 2]>;

/// Custom curves on ACEScct values. Master applies first, then each channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Curves {
    pub master: Points,
    pub red: Points,
    pub green: Points,
    pub blue: Points,
}

pub fn identity_points() -> Points {
    vec![[0.0, 0.0], [1.0, 1.0]]
}

impl Default for Curves {
    fn default() -> Self {
        Curves { master: identity_points(), red: identity_points(), green: identity_points(), blue: identity_points() }
    }
}

/// Hue and saturation curves. Each holds offsets from neutral (0):
/// hue_vs_hue in turns (±0.5), the rest as saturation gain minus one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HueCurves {
    pub hue_vs_hue: Points,
    pub hue_vs_sat: Points,
    pub luma_vs_sat: Points,
    pub sat_vs_sat: Points,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LutSpace {
    /// The LUT expects and returns ACEScct.
    #[default]
    Working,
    /// The LUT expects and returns Rec.709 gamma 2.4 display values.
    Rec709,
    /// The LUT expects ACEScct and returns linear display light: a display
    /// transform (an OCIO view). As the last layer it replaces the output
    /// transform's matrix; the output curve then encodes it (see
    /// facet_colour::Pipeline). Interpolating linear light keeps the LUT
    /// accurate next to the display gamut's edges.
    Display,
}

/// A LUT applied as an operation. The LUT is embedded so a grade is self contained.
// TODO(v0.2): store large LUTs as project sidecar files instead of inline JSON.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LutOp {
    /// Where the LUT was imported from (informational).
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub space: LutSpace,
    pub lut: Arc<Lut>,
}

impl PartialEq for LutOp {
    /// Pointer comparison first: grades are compared every UI frame for undo,
    /// and a 65^3 LUT is 800k floats.
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source && self.space == other.space && (Arc::ptr_eq(&self.lut, &other.lut) || self.lut == other.lut)
    }
}
