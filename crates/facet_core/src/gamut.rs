//! RGB colour spaces (primaries + white point) and conversions between them.
//!
//! Conversions between spaces with different white points use a Bradford
//! chromatic adaptation, matching the ACES reference transforms.

use crate::math::Mat3;

/// CIE xy chromaticity.
pub type Xy = (f64, f64);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chromaticities {
    pub r: Xy,
    pub g: Xy,
    pub b: Xy,
    pub w: Xy,
}

pub const D65: Xy = (0.3127, 0.3290);
/// ACES white point ("D60").
pub const ACES_WHITE: Xy = (0.32168, 0.33767);

/// ACES AP0 (ACES2065-1).
pub const AP0: Chromaticities =
    Chromaticities { r: (0.7347, 0.2653), g: (0.0, 1.0), b: (0.0001, -0.0770), w: ACES_WHITE };
/// ACES AP1 (ACEScg / ACEScct). Facet's working gamut.
pub const AP1: Chromaticities =
    Chromaticities { r: (0.713, 0.293), g: (0.165, 0.830), b: (0.128, 0.044), w: ACES_WHITE };
/// ITU-R BT.709, also sRGB.
pub const REC709: Chromaticities =
    Chromaticities { r: (0.64, 0.33), g: (0.30, 0.60), b: (0.15, 0.06), w: D65 };
/// ITU-R BT.2020.
pub const REC2020: Chromaticities =
    Chromaticities { r: (0.708, 0.292), g: (0.170, 0.797), b: (0.131, 0.046), w: D65 };
/// Sony S-Gamut3.
pub const S_GAMUT3: Chromaticities =
    Chromaticities { r: (0.730, 0.280), g: (0.140, 0.855), b: (0.100, -0.050), w: D65 };
/// Sony S-Gamut3.Cine.
pub const S_GAMUT3_CINE: Chromaticities =
    Chromaticities { r: (0.766, 0.275), g: (0.225, 0.800), b: (0.089, -0.087), w: D65 };
/// Panasonic V-Gamut.
pub const V_GAMUT: Chromaticities =
    Chromaticities { r: (0.730, 0.280), g: (0.165, 0.840), b: (0.100, -0.030), w: D65 };
/// Canon Cinema Gamut.
pub const CINEMA_GAMUT: Chromaticities =
    Chromaticities { r: (0.740, 0.270), g: (0.170, 1.140), b: (0.080, -0.100), w: D65 };
/// ARRI Wide Gamut 3.
pub const AWG3: Chromaticities =
    Chromaticities { r: (0.6840, 0.3130), g: (0.2210, 0.8480), b: (0.0861, -0.1020), w: D65 };
/// ARRI Wide Gamut 4.
pub const AWG4: Chromaticities =
    Chromaticities { r: (0.7347, 0.2653), g: (0.1424, 0.8576), b: (0.0991, -0.0308), w: D65 };
/// Blackmagic Wide Gamut (Gen 5).
pub const DISPLAY_P3: Chromaticities =
    Chromaticities { r: (0.680, 0.320), g: (0.265, 0.690), b: (0.150, 0.060), w: D65 };

pub const BMD_WIDE_GAMUT_GEN5: Chromaticities = Chromaticities {
    r: (0.717_722_1, 0.317_118_1),
    g: (0.228_041_0, 0.861_569_0),
    b: (0.100_584_1, -0.082_045_2),
    w: (0.312_717_0, 0.329_043_6),
};

/// XYZ of a chromaticity with Y = 1.
pub fn xy_to_xyz(xy: Xy) -> [f64; 3] {
    let (x, y) = xy;
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Normalised primary matrix: RGB (linear) to CIE XYZ.
pub fn rgb_to_xyz(c: &Chromaticities) -> Mat3 {
    let p = |xy: Xy| xy_to_xyz(xy);
    let (r, g, b) = (p(c.r), p(c.g), p(c.b));
    let prim = Mat3([[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]]);
    let s = prim.inverse().apply(xy_to_xyz(c.w));
    prim.mul(&Mat3::from_diag(s))
}

const BRADFORD: Mat3 = Mat3([
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
]);

/// Bradford chromatic adaptation in XYZ from one white to another.
pub fn bradford(src: Xy, dst: Xy) -> Mat3 {
    let s = BRADFORD.apply(xy_to_xyz(src));
    let d = BRADFORD.apply(xy_to_xyz(dst));
    let scale = Mat3::from_diag([d[0] / s[0], d[1] / s[1], d[2] / s[2]]);
    BRADFORD.inverse().mul(&scale).mul(&BRADFORD)
}

/// Linear RGB in `src` to linear RGB in `dst`, adapting white if needed.
pub fn conversion(src: &Chromaticities, dst: &Chromaticities) -> Mat3 {
    let to_xyz = rgb_to_xyz(src);
    let from_xyz = rgb_to_xyz(dst).inverse();
    if src.w == dst.w {
        from_xyz.mul(&to_xyz)
    } else {
        from_xyz.mul(&bradford(src.w, dst.w)).mul(&to_xyz)
    }
}

/// Luminance weights (the Y row of RGB to XYZ) of a gamut.
pub fn luma_weights(c: &Chromaticities) -> [f64; 3] {
    rgb_to_xyz(c).0[1]
}

/// Luma weights of AP1 in f32, used by saturation and hue curves.
pub fn ap1_luma() -> [f32; 3] {
    let w = luma_weights(&AP1);
    [w[0] as f32, w[1] as f32, w[2] as f32]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Mat3, b: [[f64; 3]; 3], tol: f64) {
        for i in 0..3 {
            for j in 0..3 {
                assert!((a.0[i][j] - b[i][j]).abs() < tol, "{:?} vs {:?}", a.0, b);
            }
        }
    }

    #[test]
    fn rec709_to_xyz_matches_bt709() {
        close(
            &rgb_to_xyz(&REC709),
            [
                [0.4123908, 0.3575843, 0.1804808],
                [0.2126390, 0.7151687, 0.0721923],
                [0.0193308, 0.1191948, 0.9505322],
            ],
            1e-6,
        );
    }

    #[test]
    fn ap0_to_xyz_matches_aces_reference() {
        // Values from the ACES specification (S-2014-004).
        close(
            &rgb_to_xyz(&AP0),
            [
                [0.9525523959, 0.0, 0.0000936786],
                [0.3439664498, 0.7281660966, -0.0721325464],
                [0.0, 0.0, 1.0088251844],
            ],
            1e-6,
        );
    }

    #[test]
    fn ap1_luma_matches_aces() {
        let w = luma_weights(&AP1);
        assert!((w[0] - 0.2722287168).abs() < 1e-6);
        assert!((w[1] - 0.6740817658).abs() < 1e-6);
        assert!((w[2] - 0.0536895174).abs() < 1e-6);
    }

    #[test]
    fn ap1_to_rec709_matches_aces_odt() {
        // AP1 -> XYZ (D60) -> Bradford D60->D65 -> Rec.709, as in the ACES Rec.709 ODT.
        let m = conversion(&AP1, &REC709);
        close(
            &m,
            [
                [1.7050515, -0.6217907, -0.0832587],
                [-0.1302564, 1.1408047, -0.0105483],
                [-0.0240033, -0.1289689, 1.1529723],
            ],
            2e-4,
        );
    }

    #[test]
    fn white_maps_to_white() {
        for src in [S_GAMUT3, S_GAMUT3_CINE, V_GAMUT, CINEMA_GAMUT, AWG3, AWG4, BMD_WIDE_GAMUT_GEN5, REC709, REC2020] {
            let w = conversion(&src, &AP1).apply([1.0, 1.0, 1.0]);
            for c in w {
                assert!((c - 1.0).abs() < 1e-3, "{c}");
            }
        }
    }
}
