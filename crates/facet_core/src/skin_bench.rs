//! The skin tone benchmark set: all 10 Monk Skin Tone (MST) swatches under
//! daylight, tungsten, LED, mixed and low light, rendered as shaded face-like
//! patches in ACEScct. Every skin feature is evaluated against it.
//!
//! The set is synthetic and deterministic so it lives in the repository as
//! code: an MST swatch is treated as the skin's diffuse colour under D65,
//! lit by a residual illuminant cast (a camera white balanced for daylight),
//! shaded across the patch (-1.6 to +0.6 stops), with a specular highlight,
//! skin texture noise, and sensor noise in low light.
// TODO(v0.3): add real footage and photos of all ten tones under the same
// lights; the synthetic set cannot capture subsurface scattering or makeup.

use crate::math::Rgb;
use crate::transfer::{acescct_encode, srgb_decode};

/// The Monk Skin Tone scale (Google, 2022), sRGB.
pub const MONK: [[u8; 3]; 10] = [
    [0xf6, 0xed, 0xe4],
    [0xf3, 0xe7, 0xdb],
    [0xf7, 0xea, 0xd0],
    [0xea, 0xda, 0xba],
    [0xd7, 0xbd, 0x96],
    [0xa0, 0x7e, 0x56],
    [0x82, 0x5c, 0x43],
    [0x60, 0x41, 0x34],
    [0x3a, 0x31, 0x2a],
    [0x29, 0x24, 0x20],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Light {
    Daylight,
    Tungsten,
    Led,
    /// Tungsten on the left of the patch blending to daylight on the right.
    Mixed,
    /// Daylight three stops under, with sensor noise.
    LowLight,
}

impl Light {
    pub const ALL: [Light; 5] = [Light::Daylight, Light::Tungsten, Light::Led, Light::Mixed, Light::LowLight];

    /// Residual cast in linear Rec.709 left by a daylight white balance.
    fn cast(self) -> Rgb {
        match self {
            Light::Daylight | Light::LowLight | Light::Mixed => [1.0, 1.0, 1.0],
            Light::Tungsten => [1.25, 1.0, 0.65],
            Light::Led => [0.97, 1.03, 0.98],
        }
    }
}

/// Rec.709 linear to AP1 linear.
fn rec709_to_ap1(v: Rgb) -> Rgb {
    let m = crate::gamut::conversion(&crate::gamut::REC709, &crate::gamut::AP1).to_f32();
    m.apply(v)
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Roughly normal, unit variance.
    fn n(&mut self) -> f32 {
        (self.f() + self.f() + self.f() + self.f() - 2.0) * 1.732
    }
}

/// One benchmark patch: `w * h` ACEScct pixels and, per pixel, whether it is
/// diffuse skin (inside the face, away from the highlight): the pixels the
/// criteria measure. Outside the face is mid grey.
pub struct Patch {
    pub tone: usize,
    pub light: Light,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<Rgb>,
    pub skin: Vec<bool>,
}

pub fn patch(tone: usize, light: Light, width: u32, height: u32) -> Patch {
    let s = MONK[tone];
    let albedo = [srgb_decode(s[0] as f32 / 255.0), srgb_decode(s[1] as f32 / 255.0), srgb_decode(s[2] as f32 / 255.0)];
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ ((tone as u64) << 8) ^ light as u64);
    let mut pixels = Vec::with_capacity((width * height) as usize);
    let mut skin = Vec::with_capacity(pixels.capacity());
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let (rx, ry) = (width as f32 * 0.38, height as f32 * 0.45);
    for y in 0..height {
        for x in 0..width {
            let (u, v) = ((x as f32 + 0.5 - cx) / rx, (y as f32 + 0.5 - cy) / ry);
            let r2 = u * u + v * v;
            let t = x as f32 / (width - 1).max(1) as f32;
            let cast = match light {
                Light::Mixed => {
                    let k = Light::Tungsten.cast();
                    [k[0] + (1.0 - k[0]) * t, k[1] + (1.0 - k[1]) * t, k[2] + (1.0 - k[2]) * t]
                }
                _ => light.cast(),
            };
            let under = if light == Light::LowLight { 0.125 } else { 1.0 };
            let (lin, is_skin) = if r2 < 1.0 {
                // Light from the upper left: -1.6 stops on the shadow side to +0.6.
                let shade = (-1.6 + 2.2 * (0.5 - 0.5 * (u * 0.8 + v * 0.6))).exp2();
                let tex = 1.0 + 0.03 * rng.n();
                // Specular highlight: the illuminant colour, added on top.
                let (hu, hv) = (u + 0.35, v + 0.35);
                let spec = 0.6 * (-(hu * hu + hv * hv) / 0.02).exp();
                let c = [0, 1, 2].map(|i| (albedo[i] * shade * tex + spec) * cast[i] * under);
                (c, spec < 0.01 && r2 < 0.85)
            } else {
                ([0.18 * under; 3], false)
            };
            let mut ap1 = rec709_to_ap1(lin);
            if light == Light::LowLight {
                // Sensor noise in linear: a read noise floor (12 stops below
                // white) plus shot noise (30000 electrons at 1.0).
                for c in &mut ap1 {
                    *c += (0.000_25f32 * 0.000_25 + c.max(0.0) / 30000.0).sqrt() * rng.n();
                }
            }
            pixels.push(ap1.map(acescct_encode));
            skin.push(is_skin);
        }
    }
    Patch { tone, light, width, height, pixels, skin }
}

/// Every tone under every light.
pub fn library(width: u32, height: u32) -> Vec<Patch> {
    let mut v = Vec::new();
    for tone in 0..10 {
        for light in Light::ALL {
            v.push(patch(tone, light, width, height));
        }
    }
    v
}
