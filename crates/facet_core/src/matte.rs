//! Mattes for smart masks: per frame images (0..1) made by on-device models
//! (facet_ml) over the output image, sampled by the mask code. The GPU
//! samples them with the same bilinear formula from exact texel loads.

use serde::{Deserialize, Serialize};

/// What a smart mask selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartKind {
    #[default]
    Subject,
    Face,
    Sky,
    /// Everything but the subject.
    Background,
}

impl SmartKind {
    pub const ALL: [SmartKind; 4] = [SmartKind::Subject, SmartKind::Face, SmartKind::Sky, SmartKind::Background];

    /// Texture layer of the matte this kind reads (background reads the
    /// subject matte, inverted).
    pub fn layer(self) -> u32 {
        match self {
            SmartKind::Subject | SmartKind::Background => 0,
            SmartKind::Face => 1,
            SmartKind::Sky => 2,
        }
    }

    pub fn inverted(self) -> bool {
        self == SmartKind::Background
    }

    pub fn label(self) -> &'static str {
        match self {
            SmartKind::Subject => "Subject",
            SmartKind::Face => "Face",
            SmartKind::Sky => "Sky",
            SmartKind::Background => "Background",
        }
    }
}

/// Number of matte layers (subject, face, sky).
pub const LAYERS: usize = 3;

/// One frame's mattes, all the same size; a missing layer selects nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Mattes {
    pub width: u32,
    pub height: u32,
    /// `LAYERS` planes of width * height values (0..1), row major.
    pub data: Vec<f32>,
    pub present: [bool; LAYERS],
}

impl Mattes {
    pub fn new(width: u32, height: u32) -> Mattes {
        Mattes { width, height, data: vec![0.0; LAYERS * (width * height) as usize], present: [false; LAYERS] }
    }

    pub fn set(&mut self, layer: u32, plane: &[f32]) {
        let n = (self.width * self.height) as usize;
        assert_eq!(plane.len(), n);
        self.data[layer as usize * n..(layer as usize + 1) * n].copy_from_slice(plane);
        self.present[layer as usize] = true;
    }

    /// One layer's plane (width * height values).
    pub fn plane(&self, layer: u32) -> &[f32] {
        let n = (self.width * self.height) as usize;
        &self.data[layer as usize * n..(layer as usize + 1) * n]
    }

    /// Bilinear sample at a normalised position (pixel centres at
    /// (i + 0.5) / size), clamped at the edges. Mirrored in grade.wgsl.
    pub fn sample(&self, layer: u32, pos: [f32; 2]) -> f32 {
        if !self.present[layer as usize] {
            return 0.0;
        }
        let (w, h) = (self.width as i32, self.height as i32);
        let fx = pos[0] * self.width as f32 - 0.5;
        let fy = pos[1] * self.height as f32 - 0.5;
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let plane = &self.data[(layer as usize) * (w * h) as usize..];
        let at = |x: i32, y: i32| plane[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
        let (x0, y0) = (x0 as i32, y0 as i32);
        let top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
        top + (bottom - top) * ty
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_sampling() {
        let mut m = Mattes::new(2, 1);
        m.set(1, &[0.0, 1.0]);
        assert_eq!(m.sample(1, [0.25, 0.5]), 0.0);
        assert_eq!(m.sample(1, [0.75, 0.5]), 1.0);
        assert!((m.sample(1, [0.5, 0.5]) - 0.5).abs() < 1e-6);
        assert_eq!(m.sample(1, [0.0, 0.5]), 0.0, "clamped at the edge");
        assert_eq!(m.sample(0, [0.5, 0.5]), 0.0, "missing layer selects nothing");
    }
}
