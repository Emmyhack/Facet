//! Per clip geometry: crop, straighten, 90 degree rotation and flips.
//! Applied when sampling the source, before the colour pipeline.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Geometry {
    /// Crop rectangle in the upright, straightened image: x, y, width, height,
    /// all 0..1 of the source size.
    pub crop: [f32; 4],
    /// Straighten angle in degrees (small rotations, -45..45).
    pub straighten: f32,
    /// Clockwise quarter turns, 0..3.
    pub rotate: u8,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry { crop: [0.0, 0.0, 1.0, 1.0], straighten: 0.0, rotate: 0, flip_h: false, flip_v: false }
    }
}

impl Geometry {
    pub fn is_identity(&self) -> bool {
        *self == Geometry::default()
    }
}
