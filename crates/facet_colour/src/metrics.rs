//! Colour difference metrics: CIELAB and CIEDE2000.

use facet_core::gamut::{self, D65};
use facet_core::math::Rgb;
use facet_core::transfer::TransferFn;

/// Rec.709 display encoded RGB (gamma 2.4) to CIELAB (D65).
pub fn rec709_display_to_lab(rgb: Rgb) -> [f64; 3] {
    let lin = [
        TransferFn::Gamma24.decode(rgb[0]) as f64,
        TransferFn::Gamma24.decode(rgb[1]) as f64,
        TransferFn::Gamma24.decode(rgb[2]) as f64,
    ];
    xyz_to_lab(gamut::rgb_to_xyz(&gamut::REC709).apply(lin), gamut::xy_to_xyz(D65))
}

/// sRGB display encoded RGB to CIELAB (D65).
pub fn srgb_display_to_lab(rgb: Rgb) -> [f64; 3] {
    let lin = [TransferFn::Srgb.decode(rgb[0]) as f64, TransferFn::Srgb.decode(rgb[1]) as f64, TransferFn::Srgb.decode(rgb[2]) as f64];
    xyz_to_lab(gamut::rgb_to_xyz(&gamut::REC709).apply(lin), gamut::xy_to_xyz(D65))
}

pub fn xyz_to_lab(xyz: [f64; 3], white: [f64; 3]) -> [f64; 3] {
    let f = |t: f64| {
        let d: f64 = 6.0 / 29.0;
        if t > d * d * d {
            t.cbrt()
        } else {
            t / (3.0 * d * d) + 4.0 / 29.0
        }
    };
    let (fx, fy, fz) = (f(xyz[0] / white[0]), f(xyz[1] / white[1]), f(xyz[2] / white[2]));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIEDE2000 colour difference (kL = kC = kH = 1).
pub fn delta_e_2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    use std::f64::consts::PI;
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);
    let c1 = (a1 * a1 + b1 * b1).sqrt();
    let c2 = (a2 * a2 + b2 * b2).sqrt();
    let cbar = (c1 + c2) / 2.0;
    let cbar7 = cbar.powi(7);
    let g = 0.5 * (1.0 - (cbar7 / (cbar7 + 25f64.powi(7))).sqrt());
    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = (a1p * a1p + b1 * b1).sqrt();
    let c2p = (a2p * a2p + b2 * b2).sqrt();
    let hp = |b: f64, a: f64| {
        if a == 0.0 && b == 0.0 {
            0.0
        } else {
            let h = b.atan2(a).to_degrees();
            if h < 0.0 {
                h + 360.0
            } else {
                h
            }
        }
    };
    let h1p = hp(b1, a1p);
    let h2p = hp(b2, a2p);
    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let dhp = if c1p * c2p == 0.0 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        h2p - h1p - 360.0
    } else {
        h2p - h1p + 360.0
    };
    let dhp_big = 2.0 * (c1p * c2p).sqrt() * (dhp.to_radians() / 2.0).sin();
    let lbarp = (l1 + l2) / 2.0;
    let cbarp = (c1p + c2p) / 2.0;
    let hbarp = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        (h1p + h2p) / 2.0
    } else if h1p + h2p < 360.0 {
        (h1p + h2p + 360.0) / 2.0
    } else {
        (h1p + h2p - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * (hbarp - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hbarp).to_radians().cos()
        + 0.32 * (3.0 * hbarp + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hbarp - 63.0).to_radians().cos();
    let dtheta = 30.0 * (-((hbarp - 275.0) / 25.0).powi(2)).exp();
    let cbarp7 = cbarp.powi(7);
    let rc = 2.0 * (cbarp7 / (cbarp7 + 25f64.powi(7))).sqrt();
    let lm = (lbarp - 50.0).powi(2);
    let sl = 1.0 + 0.015 * lm / (20.0 + lm).sqrt();
    let sc = 1.0 + 0.045 * cbarp;
    let sh = 1.0 + 0.015 * cbarp * t;
    let rt = -(2.0 * dtheta.to_radians()).sin() * rc;
    let _ = PI;
    ((dlp / sl).powi(2) + (dcp / sc).powi(2) + (dhp_big / sh).powi(2) + rt * (dcp / sc) * (dhp_big / sh)).sqrt()
}

/// The 24 ColorChecker patches as 8 bit sRGB/Rec.709 display values
/// (X-Rite, post November 2014 formulation).
pub const COLORCHECKER_SRGB8: [[u8; 3]; 24] = [
    [115, 82, 68],
    [194, 150, 130],
    [98, 122, 157],
    [87, 108, 67],
    [133, 128, 177],
    [103, 189, 170],
    [214, 126, 44],
    [80, 91, 166],
    [193, 90, 99],
    [94, 60, 108],
    [157, 188, 64],
    [224, 163, 46],
    [56, 61, 150],
    [70, 148, 73],
    [175, 54, 60],
    [231, 199, 31],
    [187, 86, 149],
    [8, 133, 161],
    [243, 243, 242],
    [200, 200, 200],
    [160, 160, 160],
    [122, 122, 121],
    [85, 85, 85],
    [52, 52, 52],
];

/// ICtCp (BT.2100) of linear Rec.2020 light in nits.
pub fn rec2020_nits_to_ictcp(rgb: [f64; 3]) -> [f64; 3] {
    let m = |r: [f64; 3]| (r[0] * rgb[0] + r[1] * rgb[1] + r[2] * rgb[2]) / 4096.0;
    let lms = [m([1688.0, 2146.0, 262.0]), m([683.0, 2951.0, 462.0]), m([99.0, 309.0, 3688.0])];
    let pq = |v: f64| {
        let (m1, m2, c1, c2, c3) = (2610.0 / 16384.0, 2523.0 / 32.0, 3424.0 / 4096.0, 2413.0 / 128.0, 2392.0 / 128.0);
        let y = (v.max(0.0) / 10000.0).powf(m1);
        ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
    };
    let [l, mm, s] = lms.map(pq);
    [0.5 * l + 0.5 * mm, (6610.0 * l - 13613.0 * mm + 7003.0 * s) / 4096.0, (17933.0 * l - 17390.0 * mm - 543.0 * s) / 4096.0]
}

/// BT.2124 colour difference: 1.0 is about one just noticeable difference.
pub fn delta_e_itp(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (di, dt, dp) = (a[0] - b[0], 0.5 * (a[1] - b[1]), a[2] - b[2]);
    720.0 * (di * di + dt * dt + dp * dp).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference pairs from Sharma, Wu, Dalal (2005), "The CIEDE2000 color difference formula".
    #[test]
    fn ciede2000_matches_sharma_test_data() {
        let cases: [([f64; 3], [f64; 3], f64); 8] = [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485], 2.8615),
            ([50.0, 2.8361, -74.0200], [50.0, 0.0, -82.7485], 3.4412),
            ([50.0, -1.3802, -84.2814], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
            ([22.7233, 20.0904, -46.6940], [23.0331, 14.9730, -42.5619], 2.0373),
        ];
        for (a, b, e) in cases {
            let d = delta_e_2000(a, b);
            assert!((d - e).abs() < 1e-4, "{a:?} {b:?}: {d} vs {e}");
        }
    }

    /// BT.2124 reference: white at 100 nits has I = PQ(100 nits) and no chroma;
    /// one PQ code step in I is about 0.5 to 1.5 ITP near diffuse white.
    #[test]
    fn ictcp_reference() {
        let w = rec2020_nits_to_ictcp([100.0, 100.0, 100.0]);
        assert!((w[0] - 0.508_078).abs() < 1e-4, "{w:?}");
        assert!(w[1].abs() < 1e-3 && w[2].abs() < 1e-3, "{w:?}");
        let d = delta_e_itp(w, rec2020_nits_to_ictcp([101.0, 101.0, 101.0]));
        assert!(d > 0.5 && d < 3.0, "{d}");
    }
}
