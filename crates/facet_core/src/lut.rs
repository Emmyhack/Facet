//! 1D and 3D LUTs: .cube parsing and writing, linear and tetrahedral interpolation.

use crate::math::Rgb;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CubeError {
    #[error("line {line}: {msg}")]
    Parse { line: usize, msg: String },
    #[error("no LUT_1D_SIZE or LUT_3D_SIZE found")]
    NoSize,
    #[error("expected {expected} entries, found {found}")]
    WrongCount { expected: usize, found: usize },
    #[error("files with both a 1D shaper and a 3D LUT are not supported yet")]
    Combined,
}

/// A LUT. `data` is RGB triples, flattened. For 3D, red varies fastest.
/// Loading one (from a .cube file or a saved project) checks its size and
/// value count, so lookups never index outside `data`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawLut")]
pub struct Lut {
    pub kind: LutKind,
    pub size: u32,
    pub domain_min: Rgb,
    pub domain_max: Rgb,
    pub title: String,
    pub data: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LutKind {
    OneD,
    ThreeD,
}

/// A LUT as stored, before [`Lut::check`].
#[derive(Deserialize)]
struct RawLut {
    kind: LutKind,
    size: u32,
    domain_min: Rgb,
    domain_max: Rgb,
    #[serde(default)]
    title: String,
    data: Vec<f32>,
}

impl TryFrom<RawLut> for Lut {
    type Error = CubeError;
    fn try_from(r: RawLut) -> Result<Lut, CubeError> {
        let lut = Lut { kind: r.kind, size: r.size, domain_min: r.domain_min, domain_max: r.domain_max, title: r.title, data: r.data };
        lut.check()?;
        Ok(lut)
    }
}

impl Lut {
    /// Sizes Facet accepts (lattice points per axis).
    pub const SIZES: std::ops::RangeInclusive<u32> = 2..=256;

    /// Whether the size is supported and `data` holds exactly its entries.
    pub fn check(&self) -> Result<(), CubeError> {
        if !Self::SIZES.contains(&self.size) {
            return Err(CubeError::Parse { line: 0, msg: format!("unsupported size {}", self.size) });
        }
        let expected = self.entries();
        if self.data.len() != expected * 3 {
            return Err(CubeError::WrongCount { expected, found: self.data.len() / 3 });
        }
        Ok(())
    }

    pub fn entries(&self) -> usize {
        match self.kind {
            LutKind::OneD => self.size as usize,
            LutKind::ThreeD => (self.size as usize).pow(3),
        }
    }

    /// Build a 3D LUT by sampling `f` on a lattice over [0, 1].
    pub fn bake_3d(size: u32, title: &str, f: impl Fn(Rgb) -> Rgb) -> Lut {
        let n = size as usize;
        let s = (n - 1) as f32;
        let mut data = Vec::with_capacity(n * n * n * 3);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let o = f([r as f32 / s, g as f32 / s, b as f32 / s]);
                    data.extend_from_slice(&o);
                }
            }
        }
        Lut { kind: LutKind::ThreeD, size, domain_min: [0.0; 3], domain_max: [1.0; 3], title: title.to_string(), data }
    }

    /// Parse a .cube file (Adobe / Resolve dialect).
    pub fn parse_cube(text: &str) -> Result<Lut, CubeError> {
        let mut title = String::new();
        let mut size1 = None;
        let mut size3 = None;
        let mut dmin = [0.0f32; 3];
        let mut dmax = [1.0f32; 3];
        let mut data: Vec<f32> = Vec::new();
        for (i, raw) in text.lines().enumerate() {
            let line_no = i + 1;
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let err = |msg: &str| CubeError::Parse { line: line_no, msg: msg.to_string() };
            let mut it = line.split_whitespace();
            let key = it.next().unwrap();
            let rest: Vec<&str> = it.collect();
            let floats = |n: usize| -> Result<Vec<f32>, CubeError> {
                if rest.len() != n {
                    return Err(err(&format!("expected {n} values")));
                }
                rest.iter().map(|v| v.parse::<f32>().map_err(|_| err("bad number"))).collect()
            };
            match key {
                "TITLE" => {
                    title = line[5..].trim().trim_matches('"').to_string();
                }
                "LUT_1D_SIZE" => size1 = Some(rest.first().and_then(|v| v.parse::<u32>().ok()).ok_or_else(|| err("bad size"))?),
                "LUT_3D_SIZE" => size3 = Some(rest.first().and_then(|v| v.parse::<u32>().ok()).ok_or_else(|| err("bad size"))?),
                "DOMAIN_MIN" => {
                    let v = floats(3)?;
                    dmin = [v[0], v[1], v[2]];
                }
                "DOMAIN_MAX" => {
                    let v = floats(3)?;
                    dmax = [v[0], v[1], v[2]];
                }
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    let v = floats(2)?;
                    dmin = [v[0]; 3];
                    dmax = [v[1]; 3];
                }
                k if k.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '+' || c == '.') => {
                    if rest.len() != 2 {
                        return Err(err("expected 3 values"));
                    }
                    for v in std::iter::once(k).chain(rest.iter().copied()) {
                        data.push(v.parse::<f32>().map_err(|_| err("bad number"))?);
                    }
                }
                _ => {} // Unknown keywords are ignored, as the spec allows.
            }
        }
        let (kind, size) = match (size1, size3) {
            (Some(_), Some(_)) => return Err(CubeError::Combined),
            (Some(n), None) => (LutKind::OneD, n),
            (None, Some(n)) => (LutKind::ThreeD, n),
            (None, None) => return Err(CubeError::NoSize),
        };
        let lut = Lut { kind, size, domain_min: dmin, domain_max: dmax, title, data };
        lut.check()?;
        Ok(lut)
    }

    pub fn to_cube(&self) -> String {
        let mut s = String::new();
        if !self.title.is_empty() {
            let _ = writeln!(s, "TITLE \"{}\"", self.title.replace('"', "'"));
        }
        let _ = writeln!(s, "# Created by Facet");
        match self.kind {
            LutKind::OneD => {
                let _ = writeln!(s, "LUT_1D_SIZE {}", self.size);
            }
            LutKind::ThreeD => {
                let _ = writeln!(s, "LUT_3D_SIZE {}", self.size);
            }
        }
        let d = |v: Rgb| format!("{:.6} {:.6} {:.6}", v[0], v[1], v[2]);
        let _ = writeln!(s, "DOMAIN_MIN {}", d(self.domain_min));
        let _ = writeln!(s, "DOMAIN_MAX {}", d(self.domain_max));
        for c in self.data.chunks_exact(3) {
            let _ = writeln!(s, "{:.6} {:.6} {:.6}", c[0], c[1], c[2]);
        }
        s
    }

    #[inline]
    fn at(&self, i: usize) -> Rgb {
        [self.data[i * 3], self.data[i * 3 + 1], self.data[i * 3 + 2]]
    }

    /// Normalise into lattice coordinates [0, size-1].
    #[inline]
    fn coords(&self, rgb: Rgb) -> Rgb {
        let s = (self.size - 1) as f32;
        let mut o = [0.0; 3];
        for c in 0..3 {
            let t = (rgb[c] - self.domain_min[c]) / (self.domain_max[c] - self.domain_min[c]);
            o[c] = t.clamp(0.0, 1.0) * s;
        }
        o
    }

    pub fn apply(&self, rgb: Rgb) -> Rgb {
        match self.kind {
            LutKind::OneD => self.apply_1d(rgb),
            LutKind::ThreeD => self.apply_3d(rgb),
        }
    }

    fn apply_1d(&self, rgb: Rgb) -> Rgb {
        let p = self.coords(rgb);
        let n2 = self.size as f32 - 2.0;
        let mut o = [0.0; 3];
        for c in 0..3 {
            let i = p[c].floor().min(n2);
            let f = p[c] - i;
            let i = i as usize;
            let a = self.data[i * 3 + c];
            let b = self.data[(i + 1) * 3 + c];
            o[c] = a + (b - a) * f;
        }
        o
    }

    /// Tetrahedral interpolation.
    fn apply_3d(&self, rgb: Rgb) -> Rgb {
        let p = self.coords(rgb);
        let n = self.size as usize;
        let n2 = self.size as f32 - 2.0;
        let ir = p[0].floor().min(n2);
        let ig = p[1].floor().min(n2);
        let ib = p[2].floor().min(n2);
        let (fr, fg, fb) = (p[0] - ir, p[1] - ig, p[2] - ib);
        let (ir, ig, ib) = (ir as usize, ig as usize, ib as usize);
        let idx = |r: usize, g: usize, b: usize| (ir + r) + (ig + g) * n + (ib + b) * n * n;
        let c000 = self.at(idx(0, 0, 0));
        let c111 = self.at(idx(1, 1, 1));
        let (w0, w1, w2, w3, c1, c2);
        if fr > fg {
            if fg > fb {
                (w0, w1, w2, w3) = (1.0 - fr, fr - fg, fg - fb, fb);
                (c1, c2) = (self.at(idx(1, 0, 0)), self.at(idx(1, 1, 0)));
            } else if fr > fb {
                (w0, w1, w2, w3) = (1.0 - fr, fr - fb, fb - fg, fg);
                (c1, c2) = (self.at(idx(1, 0, 0)), self.at(idx(1, 0, 1)));
            } else {
                (w0, w1, w2, w3) = (1.0 - fb, fb - fr, fr - fg, fg);
                (c1, c2) = (self.at(idx(0, 0, 1)), self.at(idx(1, 0, 1)));
            }
        } else if fb > fg {
            (w0, w1, w2, w3) = (1.0 - fb, fb - fg, fg - fr, fr);
            (c1, c2) = (self.at(idx(0, 0, 1)), self.at(idx(0, 1, 1)));
        } else if fb > fr {
            (w0, w1, w2, w3) = (1.0 - fg, fg - fb, fb - fr, fr);
            (c1, c2) = (self.at(idx(0, 1, 0)), self.at(idx(0, 1, 1)));
        } else {
            (w0, w1, w2, w3) = (1.0 - fg, fg - fr, fr - fb, fb);
            (c1, c2) = (self.at(idx(0, 1, 0)), self.at(idx(1, 1, 0)));
        }
        let mut o = [0.0; 3];
        for c in 0..3 {
            o[c] = w0 * c000[c] + w1 * c1[c] + w2 * c2[c] + w3 * c111[c];
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32
    }

    #[test]
    fn identity_3d_is_exact_for_any_size() {
        for size in [2, 17, 33] {
            let lut = Lut::bake_3d(size, "id", |c| c);
            let mut s = 0x1234_5678_9abc_def1;
            for _ in 0..2000 {
                let c = [rng(&mut s), rng(&mut s), rng(&mut s)];
                let o = lut.apply(c);
                for k in 0..3 {
                    assert!((o[k] - c[k]).abs() < 1e-5, "{c:?} -> {o:?}");
                }
            }
        }
    }

    #[test]
    fn tetrahedral_is_exact_for_affine_maps() {
        // Tetrahedral interpolation reproduces any affine function exactly.
        let f = |c: Rgb| [0.2 + 0.5 * c[0] + 0.1 * c[2], 0.9 * c[1] - 0.05 * c[0], 0.3 * c[2] + 0.3 * c[1]];
        let lut = Lut::bake_3d(9, "", f);
        let mut s = 99;
        for _ in 0..2000 {
            let c = [rng(&mut s), rng(&mut s), rng(&mut s)];
            let (o, e) = (lut.apply(c), f(c));
            for k in 0..3 {
                assert!((o[k] - e[k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn cube_round_trip() {
        let lut = Lut::bake_3d(5, "Round \"trip\"", |c| [c[0] * c[0], c[1].sqrt(), 1.0 - c[2]]);
        let back = Lut::parse_cube(&lut.to_cube()).unwrap();
        assert_eq!(back.size, 5);
        assert_eq!(back.kind, LutKind::ThreeD);
        for (a, b) in lut.data.iter().zip(&back.data) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn parses_1d_with_domain_and_comments() {
        let text = "# comment\nTITLE \"Ramp\"\nLUT_1D_SIZE 3\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n\n0 0 0\n0.5 0.25 1 # inline\n1 1 1\n";
        let lut = Lut::parse_cube(text).unwrap();
        assert_eq!(lut.title, "Ramp");
        assert_eq!(lut.kind, LutKind::OneD);
        let o = lut.apply([1.0, 1.0, 1.0]);
        assert_eq!(o, [0.5, 0.25, 1.0]);
        let o = lut.apply([0.5, 3.0, -1.0]);
        assert_eq!(o, [0.25, 1.0, 0.0]);
    }

    #[test]
    fn rejects_bad_files() {
        assert_eq!(Lut::parse_cube("0 0 0\n"), Err(CubeError::NoSize));
        assert!(matches!(Lut::parse_cube("LUT_3D_SIZE 2\n0 0 0\n"), Err(CubeError::WrongCount { .. })));
        assert!(matches!(Lut::parse_cube("LUT_3D_SIZE 2\n0 0 x\n"), Err(CubeError::Parse { .. })));
        assert_eq!(Lut::parse_cube("LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n"), Err(CubeError::Combined));
    }
}
