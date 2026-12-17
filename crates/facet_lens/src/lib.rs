//! Lens correction profiles from the bundled lensfun database (offline).
//!
//! Parses lensfun's XML (version 1 format), matches the camera and lens a
//! photo's EXIF names, and resolves distortion, TCA and vignetting for its
//! focal length, aperture and distance as a [`LensCorrection`].

use facet_core::geometry::{Distortion, LensCorrection, Tca};
use std::sync::OnceLock;

mod files {
    include!(concat!(env!("OUT_DIR"), "/db_files.rs"));
}

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub maker: String,
    pub model: String,
    pub mount: String,
    pub crop: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Vignetting {
    pub focal: f32,
    pub aperture: f32,
    pub distance: f32,
    pub k: [f32; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lens {
    pub maker: String,
    pub model: String,
    pub mounts: Vec<String>,
    /// Crop factor and aspect ratio (long / short) of the calibration sensor.
    pub crop: f32,
    pub aspect: f32,
    /// Sorted by focal length.
    pub distortion: Vec<(f32, Distortion)>,
    pub tca: Vec<(f32, Tca)>,
    pub vignetting: Vec<Vignetting>,
}

impl Lens {
    /// "Maker Model": how projects refer to a lens.
    pub fn id(&self) -> String {
        if self.model.to_lowercase().starts_with(&self.maker.to_lowercase()) {
            self.model.clone()
        } else {
            format!("{} {}", self.maker, self.model)
        }
    }

    pub fn focal_range(&self) -> Option<(f32, f32)> {
        let f = self.distortion.iter().map(|d| d.0).chain(self.tca.iter().map(|t| t.0)).chain(self.vignetting.iter().map(|v| v.focal));
        f.fold(None, |acc, x| Some(match acc {
            None => (x, x),
            Some((a, b)) => (a.min(x), b.max(x)),
        }))
    }

    /// The correction for one photo. `image_crop` is the camera's crop factor
    /// (None: assume the calibration sensor).
    pub fn correction(&self, focal: f32, aperture: Option<f32>, distance: Option<f32>, image_crop: Option<f32>) -> LensCorrection {
        LensCorrection {
            distortion: interp_distortion(&self.distortion, focal),
            tca: interp_tca(&self.tca, focal),
            vignetting: interp_vignetting(&self.vignetting, focal, aperture, distance),
            calib_crop: self.crop,
            calib_aspect: self.aspect,
            image_crop: image_crop.unwrap_or(self.crop),
            amount: 1.0,
        }
    }
}

/// lensfun's interpolation between calibrations: a cubic Hermite spline
/// through the two calibrations around `focal`, with tangents from their
/// neighbours (one sided at the ends). Outside the range: the nearest.
fn hermite(y1: Option<f32>, y2: f32, y3: f32, y4: Option<f32>, t: f32) -> f32 {
    let tg2 = match y1 {
        Some(y1) => (y3 - y1) * 0.5,
        None => y3 - y2,
    };
    let tg3 = match y4 {
        Some(y4) => (y4 - y2) * 0.5,
        None => y3 - y2,
    };
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * y2 + (t3 - 2.0 * t2 + t) * tg2 + (-2.0 * t3 + 3.0 * t2) * y3 + (t3 - t2) * tg3
}

/// Interpolate `n` coefficients (read by `coef`) of focal-indexed calibrations.
fn spline<T>(v: &[(f32, T)], focal: f32, n: usize, coef: impl Fn(&T) -> Option<Vec<f32>>) -> Option<Vec<f32>> {
    let first = v.first()?;
    if focal <= first.0 {
        return coef(&first.1);
    }
    let last = v.last()?;
    if focal >= last.0 {
        return coef(&last.1);
    }
    let i = v.windows(2).position(|w| focal >= w[0].0 && focal <= w[1].0)?;
    let t = (focal - v[i].0) / (v[i + 1].0 - v[i].0).max(1e-6);
    let (c2, c3) = (coef(&v[i].1)?, coef(&v[i + 1].1)?);
    // Neighbours of another model do not shape the curve.
    let c1 = if i > 0 { coef(&v[i - 1].1) } else { None };
    let c4 = v.get(i + 2).and_then(|x| coef(&x.1));
    Some((0..n).map(|k| hermite(c1.as_ref().map(|c| c[k]), c2[k], c3[k], c4.as_ref().map(|c| c[k]), t)).collect())
}

fn interp_distortion(v: &[(f32, Distortion)], focal: f32) -> Distortion {
    let Some(model) = v.first().map(|f| std::mem::discriminant(&f.1)) else { return Distortion::None };
    // Mixed models: use the nearest calibration.
    if v.iter().any(|d| std::mem::discriminant(&d.1) != model) {
        return v.iter().min_by(|a, b| (a.0 - focal).abs().total_cmp(&(b.0 - focal).abs())).map(|d| d.1).unwrap_or_default();
    }
    let k = spline(v, focal, 3, |d| {
        Some(match *d {
            Distortion::Poly3 { k1 } => vec![k1, 0.0, 0.0],
            Distortion::Poly5 { k1, k2 } => vec![k1, k2, 0.0],
            Distortion::Ptlens { a, b, c } => vec![a, b, c],
            Distortion::None => return None,
        })
    });
    match (k, v[0].1) {
        (Some(k), Distortion::Poly3 { .. }) => Distortion::Poly3 { k1: k[0] },
        (Some(k), Distortion::Poly5 { .. }) => Distortion::Poly5 { k1: k[0], k2: k[1] },
        (Some(k), Distortion::Ptlens { .. }) => Distortion::Ptlens { a: k[0], b: k[1], c: k[2] },
        _ => Distortion::None,
    }
}

fn interp_tca(v: &[(f32, Tca)], focal: f32) -> Option<Tca> {
    let k = spline(v, focal, 6, |t| Some(vec![t.red[0], t.red[1], t.red[2], t.blue[0], t.blue[1], t.blue[2]]))?;
    Some(Tca { red: [k[0], k[1], k[2]], blue: [k[3], k[4], k[5]] })
}

/// Inverse distance weighting over the nearest calibrations in log focal,
/// aperture and distance. Exact matches return their coefficients.
// TODO: lensfun interpolates aperture with a dedicated scheme; IDW is close
// for the dense grids the database holds.
fn interp_vignetting(v: &[Vignetting], focal: f32, aperture: Option<f32>, distance: Option<f32>) -> Option<[f32; 3]> {
    if v.is_empty() {
        return None;
    }
    let l = |x: f32| x.max(1e-3).ln();
    let metric = |e: &Vignetting| {
        let mut d = (l(e.focal) - l(focal)).abs();
        if let Some(a) = aperture {
            d += 0.5 * (l(e.aperture) - l(a)).abs();
        }
        if let Some(s) = distance {
            d += 0.1 * (l(e.distance) - l(s)).abs();
        }
        d
    };
    let mut scored: Vec<(f32, &Vignetting)> = v.iter().map(|e| (metric(e), e)).collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    if scored[0].0 < 1e-6 {
        return Some(scored[0].1.k);
    }
    let mut sum = [0.0f32; 3];
    let mut wsum = 0.0;
    for (d, e) in scored.iter().take(4) {
        let w = 1.0 / (d * d);
        for c in 0..3 {
            sum[c] += e.k[c] * w;
        }
        wsum += w;
    }
    Some(sum.map(|s| s / wsum))
}

#[derive(Default)]
pub struct LensDb {
    pub cameras: Vec<Camera>,
    pub lenses: Vec<Lens>,
}

/// Lower case words: runs of letters and runs of digits (with '.').
/// "EF24-70mm f/2.8L USM" -> [ef, 24, 70, mm, f, 2.8, l, usm].
pub fn tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut kind = 0u8; // 1 letters, 2 digits
    for ch in s.chars() {
        let k = if ch.is_ascii_alphabetic() {
            1
        } else if ch.is_ascii_digit() || (ch == '.' && kind == 2) {
            2
        } else {
            0
        };
        if k != kind && !cur.is_empty() {
            out.push(std::mem::take(&mut cur).trim_end_matches('.').to_string());
        }
        if k != 0 {
            cur.push(ch.to_ascii_lowercase());
        }
        kind = k;
    }
    if !cur.is_empty() {
        out.push(cur.trim_end_matches('.').to_string());
    }
    out
}

fn attr(n: &roxmltree::Node, name: &str) -> Option<f32> {
    n.attribute(name).and_then(|v| v.trim().parse().ok())
}

fn child_text<'a>(n: &'a roxmltree::Node, tag: &str) -> Option<&'a str> {
    // The untranslated name (no lang attribute) is the canonical one.
    n.children().find(|c| c.has_tag_name(tag) && c.attribute("lang").is_none()).and_then(|c| c.text()).map(str::trim)
}

fn parse_aspect(s: &str) -> Option<f32> {
    match s.split_once(':') {
        Some((a, b)) => {
            let (a, b): (f32, f32) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
            Some(a.max(b) / a.min(b))
        }
        None => s.trim().parse().ok(),
    }
}

impl LensDb {
    pub fn parse(xml: &str, db: &mut LensDb) -> Result<(), String> {
        let doc = roxmltree::Document::parse(xml).map_err(|e| e.to_string())?;
        for n in doc.root_element().children().filter(|n| n.is_element()) {
            match n.tag_name().name() {
                "camera" => {
                    let (Some(maker), Some(model)) = (child_text(&n, "maker"), child_text(&n, "model")) else { continue };
                    db.cameras.push(Camera {
                        maker: maker.into(),
                        model: model.into(),
                        mount: child_text(&n, "mount").unwrap_or_default().into(),
                        crop: child_text(&n, "cropfactor").and_then(|c| c.parse().ok()).unwrap_or(1.0),
                    });
                }
                "lens" => {
                    let (Some(maker), Some(model)) = (child_text(&n, "maker"), child_text(&n, "model")) else { continue };
                    let mut lens = Lens {
                        maker: maker.into(),
                        model: model.into(),
                        mounts: n.children().filter(|c| c.has_tag_name("mount")).filter_map(|c| c.text()).map(|t| t.trim().to_string()).collect(),
                        crop: child_text(&n, "cropfactor").and_then(|c| c.parse().ok()).unwrap_or(1.0),
                        aspect: child_text(&n, "aspect-ratio").and_then(parse_aspect).unwrap_or(1.5),
                        distortion: Vec::new(),
                        tca: Vec::new(),
                        vignetting: Vec::new(),
                    };
                    for cal in n.children().filter(|c| c.has_tag_name("calibration")) {
                        for e in cal.children().filter(|c| c.is_element()) {
                            let Some(focal) = attr(&e, "focal") else { continue };
                            let model = e.attribute("model").unwrap_or("");
                            let z = |k: &str| attr(&e, k).unwrap_or(0.0);
                            match e.tag_name().name() {
                                "distortion" => {
                                    let d = match model {
                                        "poly3" => Distortion::Poly3 { k1: z("k1") },
                                        "poly5" => Distortion::Poly5 { k1: z("k1"), k2: z("k2") },
                                        "ptlens" => Distortion::Ptlens { a: z("a"), b: z("b"), c: z("c") },
                                        _ => continue,
                                    };
                                    lens.distortion.push((focal, d));
                                }
                                "tca" => {
                                    let t = match model {
                                        "linear" => Tca { red: [attr(&e, "kr").unwrap_or(1.0), 0.0, 0.0], blue: [attr(&e, "kb").unwrap_or(1.0), 0.0, 0.0] },
                                        "poly3" => Tca {
                                            red: [attr(&e, "vr").unwrap_or(1.0), z("cr"), z("br")],
                                            blue: [attr(&e, "vb").unwrap_or(1.0), z("cb"), z("bb")],
                                        },
                                        _ => continue,
                                    };
                                    lens.tca.push((focal, t));
                                }
                                "vignetting" if model == "pa" => lens.vignetting.push(Vignetting {
                                    focal,
                                    aperture: attr(&e, "aperture").unwrap_or(8.0),
                                    distance: attr(&e, "distance").unwrap_or(1000.0),
                                    k: [z("k1"), z("k2"), z("k3")],
                                }),
                                _ => {}
                            }
                        }
                    }
                    lens.distortion.sort_by(|a, b| a.0.total_cmp(&b.0));
                    lens.tca.sort_by(|a, b| a.0.total_cmp(&b.0));
                    db.lenses.push(lens);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The database compiled into Facet.
    pub fn bundled() -> &'static LensDb {
        static DB: OnceLock<LensDb> = OnceLock::new();
        DB.get_or_init(|| {
            let mut db = LensDb::default();
            for (name, xml) in files::FILES {
                if let Err(e) = LensDb::parse(xml, &mut db) {
                    // The data ships with Facet; a parse error is a packaging bug.
                    debug_assert!(false, "{name}: {e}");
                }
            }
            db
        })
    }

    pub fn find_camera(&self, maker: &str, model: &str) -> Option<&Camera> {
        let (mk, md) = (tokens(maker), tokens(model));
        // EXIF makers carry suffixes ("NIKON CORPORATION"); models often repeat the maker.
        self.cameras
            .iter()
            .filter(|c| {
                let cm = tokens(&c.maker);
                cm.iter().all(|t| mk.contains(t)) || mk.iter().all(|t| cm.contains(t))
            })
            .find(|c| {
                let strip = |v: Vec<String>, m: &[String]| v.into_iter().filter(|t| !m.contains(t)).collect::<Vec<_>>();
                let cm = tokens(&c.maker);
                strip(tokens(&c.model), &cm) == strip(md.clone(), &cm)
            })
    }

    /// Best lens for an EXIF lens name: every word of the name must appear in
    /// the candidate (ignoring the maker), the camera's mount and focal
    /// length break ties.
    pub fn find_lens(&self, name: &str, camera: Option<&Camera>, focal: Option<f32>) -> Option<&Lens> {
        let q = tokens(name);
        if q.is_empty() {
            return None;
        }
        let mut best: Option<(f32, &Lens)> = None;
        for l in &self.lenses {
            let maker = tokens(&l.maker);
            let cand = tokens(&format!("{} {}", l.maker, l.model));
            let words: Vec<&String> = q.iter().filter(|t| !maker.contains(t)).collect();
            if words.is_empty() || !words.iter().all(|t| cand.contains(t)) {
                continue;
            }
            // Fewer extra words in the candidate is a closer match.
            let extra = cand.iter().filter(|t| !q.contains(t) && !maker.contains(t)).count() as f32;
            let mut score = 10.0 - extra;
            if let Some(c) = camera {
                if l.mounts.iter().any(|m| m == &c.mount) {
                    score += 3.0;
                }
            }
            if let (Some(f), Some((lo, hi))) = (focal, l.focal_range()) {
                if f >= lo * 0.98 && f <= hi * 1.02 {
                    score += 2.0;
                } else {
                    score -= 5.0;
                }
            }
            if best.map(|b| score > b.0).unwrap_or(true) {
                best = Some((score, l));
            }
        }
        best.map(|b| b.1)
    }

    pub fn lens_by_id(&self, id: &str) -> Option<&Lens> {
        self.lenses.iter().find(|l| l.id() == id)
    }

    /// Lenses whose name contains every word of `query`, for a lens picker.
    pub fn search(&self, query: &str, limit: usize) -> Vec<&Lens> {
        let q = tokens(query);
        self.lenses
            .iter()
            .filter(|l| {
                let c = tokens(&format!("{} {}", l.maker, l.model));
                q.iter().all(|t| c.iter().any(|w| w.starts_with(t.as_str())))
            })
            .take(limit)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer() {
        assert_eq!(tokens("EF24-70mm f/2.8L USM"), ["ef", "24", "70", "mm", "f", "2.8", "l", "usm"]);
        assert_eq!(tokens("FE 24-70mm F2.8 GM II"), ["fe", "24", "70", "mm", "f", "2.8", "gm", "ii"]);
    }

    #[test]
    fn bundled_database_loads() {
        let db = LensDb::bundled();
        assert!(db.lenses.len() > 1000, "{} lenses", db.lenses.len());
        assert!(db.cameras.len() > 500, "{} cameras", db.cameras.len());
        let with_dist = db.lenses.iter().filter(|l| !l.distortion.is_empty()).count();
        assert!(with_dist > 800);
    }

    #[test]
    fn finds_cameras_and_lenses_from_exif_names() {
        let db = LensDb::bundled();
        let cam = db.find_camera("Canon", "Canon EOS 5D Mark II").expect("camera");
        assert_eq!(cam.crop, 1.0);
        let nikon = db.find_camera("NIKON CORPORATION", "NIKON D750");
        assert!(nikon.is_some(), "nikon d750");
        let lens = db.find_lens("EF24-70mm f/2.8L USM", Some(cam), Some(35.0)).expect("lens");
        assert!(lens.model.contains("24-70"), "{}", lens.model);
        let c = lens.correction(35.0, Some(4.0), Some(5.0), Some(cam.crop));
        assert!(c.distortion != Distortion::None);
        assert!(c.vignetting.is_some());
    }

    #[test]
    fn interpolation_is_exact_at_calibrations_and_between_them() {
        let v = vec![(24.0, Distortion::Ptlens { a: 0.0, b: -0.02, c: 0.0 }), (70.0, Distortion::Ptlens { a: 0.0, b: 0.02, c: 0.0 })];
        assert_eq!(interp_distortion(&v, 24.0), v[0].1);
        assert_eq!(interp_distortion(&v, 10.0), v[0].1);
        match interp_distortion(&v, 47.0) {
            Distortion::Ptlens { b, .. } => assert!(b.abs() < 1e-6),
            d => panic!("{d:?}"),
        }
        let vig = vec![
            Vignetting { focal: 24.0, aperture: 2.8, distance: 10.0, k: [-0.5, 0.1, 0.0] },
            Vignetting { focal: 24.0, aperture: 8.0, distance: 10.0, k: [-0.1, 0.0, 0.0] },
        ];
        assert_eq!(interp_vignetting(&vig, 24.0, Some(2.8), Some(10.0)), Some([-0.5, 0.1, 0.0]));
        let mid = interp_vignetting(&vig, 24.0, Some(4.7), Some(10.0)).unwrap();
        assert!(mid[0] > -0.5 && mid[0] < -0.1);
    }
}
