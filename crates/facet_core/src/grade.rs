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
}

impl Default for Layer {
    fn default() -> Self {
        Layer {
            id: 0,
            name: "Layer".into(),
            enabled: true,
            opacity: 1.0,
            blend: BlendMode::Normal,
            mask: Mask::None,
            operations: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    // TODO(later): add, multiply, screen. v0.1 asks for opacity only.
    #[default]
    Normal,
}

/// Layer mask. v0.1 has none; qualifiers and windows arrive in v0.2.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Mask {
    #[default]
    None,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Operation {
    Primaries(Primaries),
    Curves(Curves),
    HueCurves(HueCurves),
    Lut(LutOp),
}

impl Operation {
    pub fn name(&self) -> &'static str {
        match self {
            Operation::Primaries(_) => "Primaries",
            Operation::Curves(_) => "Curves",
            Operation::HueCurves(_) => "Hue curves",
            Operation::Lut(_) => "LUT",
        }
    }

    pub fn is_neutral(&self) -> bool {
        match self {
            Operation::Primaries(p) => *p == Primaries::default(),
            Operation::Curves(c) => *c == Curves::default(),
            Operation::HueCurves(h) => *h == HueCurves::default(),
            Operation::Lut(_) => false,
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
