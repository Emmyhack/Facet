//! Clip strip thumbnails: decoded and downscaled off the UI thread, graded on
//! the CPU at thumbnail size so they follow each clip's grade.

use eframe::egui;
use facet_colour::{InputStage, InputTransform, OutputTransform, Pipeline};
use facet_core::geometry::{resample, Geometry, GeometryMap, LensCorrection};

pub type ClipGeometry = (Geometry, Option<LensCorrection>);
use facet_core::frame::Frame;
use facet_core::Grade;
use facet_project::ClipId;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

/// Thumbnails decoded at once (a folder of RAW files must not decode all together).
const WORKERS: usize = 3;

/// How a thumbnail is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decode {
    /// The media itself (RAW developed at half size): graded thumbnails.
    Media,
    /// A RAW file's embedded camera preview where it has one (sRGB): browsing.
    Preview,
}

type Job = (ClipId, PathBuf, u64, Decode);

#[derive(Default)]
struct Pool {
    jobs: Mutex<VecDeque<Job>>,
    ready: Condvar,
}

pub const THUMB_WIDTH: u32 = 160;

struct Entry {
    frame: Option<Arc<Frame>>,
    failed: bool,
    preview: bool,
    graded: Option<(Grade, InputStage, OutputTransform, Option<ClipGeometry>)>,
    tex: Option<egui::TextureHandle>,
}

pub struct Thumbnails {
    entries: HashMap<ClipId, Entry>,
    tx: Sender<(ClipId, Option<(Frame, bool)>)>,
    rx: Receiver<(ClipId, Option<(Frame, bool)>)>,
    pool: Arc<Pool>,
    workers: usize,
}

impl Default for Thumbnails {
    fn default() -> Self {
        let (tx, rx) = channel();
        Thumbnails { entries: HashMap::new(), tx, rx, pool: Arc::default(), workers: 0 }
    }
}

/// A thumbnail frame, and whether it is a camera rendered sRGB preview.
pub fn decode_with(path: &std::path::Path, frame_count: u64, how: Decode) -> Option<(Frame, bool)> {
    if how == Decode::Preview && facet_image::raw::is_raw(path) {
        if let Some(img) = facet_image::raw::embedded_preview(path) {
            let k = img.width().div_ceil(THUMB_WIDTH * 2).max(1);
            let small = image::imageops::thumbnail(&img, img.width() / k, img.height() / k);
            let data = small.pixels().flat_map(|p| [p[0] as u16, p[1] as u16, p[2] as u16, 255]).collect();
            let f = Frame { width: small.width(), height: small.height(), data: facet_core::frame::PixelData::U16(data), decode: facet_core::frame::SignalDecode::full_rgb(8) };
            let k = f.width.div_ceil(THUMB_WIDTH).max(1);
            return Some((if k > 1 { f.downscale(k) } else { f }, true));
        }
    }
    decode_thumbnail(path, frame_count).map(|f| (f, false))
}

/// Decode a representative frame (the middle of a clip, a still's image) at thumbnail size.
pub fn decode_thumbnail(path: &std::path::Path, frame_count: u64) -> Option<Frame> {
    let frame = if facet_io::is_still(path) {
        // RAW: half size development is plenty and four times faster.
        let raw = facet_image::RawOptions { half_size: true, ..Default::default() };
        facet_image::load_with(path, &raw).ok()?.frame
    } else {
        let mut d = facet_io::decode::VideoDecoder::open(path).ok()?;
        d.frame_at(frame_count / 2).or_else(|_| d.frame_at(0)).ok()?
    };
    let k = frame.width.div_ceil(THUMB_WIDTH).max(1);
    Some(if k > 1 { frame.downscale(k) } else { frame })
}

/// Grade a small frame on the CPU into working values (ACEScct, after the
/// grade, before any display transform): what shot matching measures.
pub fn working_pixels(frame: &Frame, input: &InputStage, grade: &Grade, geometry: Option<&ClipGeometry>) -> Vec<facet_core::Rgb> {
    let resampled;
    let (frame, input) = match geometry {
        Some((g, l)) => {
            let map = GeometryMap::new(g, l.as_ref(), frame.width, frame.height);
            let lin = resample(&map, frame.width, frame.height, |x, y| frame.signal_at(x, y), |s| input.linear(s));
            resampled = Frame::from_rgba_f32(map.out_w, map.out_h, lin.iter().flat_map(|p| [p[0], p[1], p[2], 1.0]).collect());
            (&resampled, InputTransform::AcesCg.prepare())
        }
        None => (frame, input.clone()),
    };
    let p = Pipeline::with_input(input, grade, OutputTransform::Rec709);
    let pyramid = p.pyramid(frame);
    let mut px = Vec::with_capacity((frame.width * frame.height) as usize);
    for y in 0..frame.height {
        for x in 0..frame.width {
            px.push(p.grade_pixel(frame, x, y, 0, pyramid.as_ref()));
        }
    }
    px
}

/// Grade a small frame on the CPU into an egui image.
pub fn grade_image(frame: &Frame, input: &InputStage, grade: &Grade, output: OutputTransform, geometry: Option<&ClipGeometry>) -> egui::ColorImage {
    // Geometry first (on the CPU, like the GPU resample pass), as linear AP1.
    let resampled;
    let (frame, input) = match geometry {
        Some((g, l)) => {
            let map = GeometryMap::new(g, l.as_ref(), frame.width, frame.height);
            let lin = resample(&map, frame.width, frame.height, |x, y| frame.signal_at(x, y), |s| input.linear(s));
            resampled = Frame::from_rgba_f32(map.out_w, map.out_h, lin.iter().flat_map(|p| [p[0], p[1], p[2], 1.0]).collect());
            (&resampled, InputTransform::AcesCg.prepare())
        }
        None => (frame, input.clone()),
    };
    let p = Pipeline::with_input(input, grade, output);
    let pyramid = p.pyramid(frame);
    let mut px = Vec::with_capacity((frame.width * frame.height) as usize);
    for y in 0..frame.height {
        for x in 0..frame.width {
            let v = p.output.preview(p.output.apply(p.grade_pixel(frame, x, y, 0, pyramid.as_ref())));
            let b = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            px.push(egui::Color32::from_rgb(b(v[0]), b(v[1]), b(v[2])));
        }
    }
    egui::ColorImage::new([frame.width as usize, frame.height as usize], px)
}

impl Thumbnails {
    /// Start decoding a clip's thumbnail if it has not been.
    pub fn request(&mut self, id: ClipId, path: PathBuf, frame_count: u64) {
        self.request_with(id, path, frame_count, Decode::Media);
    }

    pub fn request_with(&mut self, id: ClipId, path: PathBuf, frame_count: u64, how: Decode) {
        if self.entries.contains_key(&id) {
            return;
        }
        self.entries.insert(id, Entry { frame: None, failed: false, preview: false, graded: None, tex: None });
        self.pool.jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push_back((id, path, frame_count, how));
        self.pool.ready.notify_one();
        while self.workers < WORKERS {
            self.workers += 1;
            let (pool, tx) = (self.pool.clone(), self.tx.clone());
            std::thread::Builder::new()
                .name("thumbnail".into())
                .spawn(move || loop {
                    let job = {
                        let mut q = pool.jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        loop {
                            if let Some(j) = q.pop_front() {
                                break j;
                            }
                            q = pool.ready.wait(q).unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                    };
                    let (id, path, frames, how) = job;
                    // A decoder panic on one file costs its thumbnail, not the worker.
                    let thumb = std::panic::catch_unwind(|| decode_with(&path, frames, how)).ok().flatten();
                    if tx.send((id, thumb)).is_err() {
                        return; // the Thumbnails is gone
                    }
                })
                .ok();
        }
    }

    pub fn forget(&mut self, id: ClipId) {
        self.entries.remove(&id);
        self.pool.jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|j| j.0 != id);
    }

    /// Drop every thumbnail and queued decode.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.pool.jobs.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    /// The thumbnail texture, regraded when `grade` changed (unless `defer`,
    /// used while a control is being dragged).
    #[allow(clippy::too_many_arguments)]
    pub fn texture(&mut self, ctx: &egui::Context, id: ClipId, input: &InputStage, grade: &Grade, output: OutputTransform, geometry: Option<ClipGeometry>, defer: bool) -> Option<egui::TextureId> {
        while let Ok((cid, f)) = self.rx.try_recv() {
            if let Some(e) = self.entries.get_mut(&cid) {
                e.failed = f.is_none();
                e.preview = f.as_ref().map(|f| f.1).unwrap_or(false);
                e.frame = f.map(|f| Arc::new(f.0));
                e.graded = None;
            }
        }
        let e = self.entries.get_mut(&id)?;
        let frame = e.frame.clone()?;
        // A camera's embedded preview is already rendered to sRGB.
        let srgb;
        let input = if e.preview {
            srgb = InputTransform::Srgb.prepare();
            &srgb
        } else {
            input
        };
        let stale = e.graded.as_ref().map(|(g, i, o, geo)| g != grade || i != input || *o != output || *geo != geometry).unwrap_or(true);
        if stale && (!defer || e.tex.is_none()) {
            let img = grade_image(&frame, input, grade, output, geometry.as_ref());
            match &mut e.tex {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => e.tex = Some(ctx.load_texture(format!("thumb {id}"), img, egui::TextureOptions::LINEAR)),
            }
            e.graded = Some((grade.clone(), input.clone(), output, geometry));
        }
        e.tex.as_ref().map(|t| t.id())
    }

    pub fn failed(&self, id: ClipId) -> bool {
        self.entries.get(&id).map(|e| e.failed).unwrap_or(false)
    }

    pub fn pending(&self) -> bool {
        self.entries.values().any(|e| e.frame.is_none() && !e.failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_colour::InputTransform;
    use facet_core::grade::{Layer, Operation, Primaries};

    #[test]
    fn thumbnails_are_small_and_follow_the_grade() {
        let dir = std::env::temp_dir().join(format!("facet_thumb_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.png");
        let img = image::RgbImage::from_fn(1000, 500, |x, y| image::Rgb([(x % 256) as u8, (y % 256) as u8, 90]));
        img.save(&path).unwrap();
        let f = decode_thumbnail(&path, 1).unwrap();
        assert!(f.width <= THUMB_WIDTH && f.width >= THUMB_WIDTH / 2 && f.height == f.width / 2);
        let input = InputTransform::Srgb.prepare();
        let plain = grade_image(&f, &input, &Grade::default(), OutputTransform::Srgb, None);
        assert_eq!(plain.resolution(), [f.width as usize, f.height as usize]);
        let bright = Grade { layers: vec![Layer { operations: vec![Operation::Primaries(Primaries { exposure: 1.0, ..Default::default() })], ..Default::default() }] };
        let graded = grade_image(&f, &input, &bright, OutputTransform::Srgb, None);
        let sum = |i: &egui::ColorImage| i.pixels().iter().map(|p| p.r() as u64 + p.g() as u64).sum::<u64>();
        assert!(sum(&graded) > sum(&plain));
        // A quarter turn swaps the thumbnail's sides.
        let turned = grade_image(&f, &input, &Grade::default(), OutputTransform::Srgb, Some(&(Geometry { rotate: 1, ..Default::default() }, None)));
        assert_eq!(turned.resolution(), [f.height as usize, f.width as usize]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod match_tests {
    use super::*;
    use facet_colour::metrics::{delta_e_2000, srgb_display_to_lab, COLORCHECKER_SRGB8};

    /// Reference image match: a graded look saved as a PNG (with its ICC
    /// profile) is loaded like any dropped-in still, and a differently shot
    /// frame of the same chart is matched to it within delta E 3.
    #[test]
    fn match_to_an_image_file() {
        let (w, h) = (240u32, 160u32);
        let chart = |stops: f32, cast: [f32; 3]| {
            let mut d = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let c = if y > h * 7 / 8 {
                        [x as f32 / w as f32; 3]
                    } else {
                        let p = COLORCHECKER_SRGB8[((y * 4 / (h * 7 / 8)).min(3) * 6 + x * 6 / w) as usize];
                        p.map(|v| facet_core::transfer::srgb_decode(v as f32 / 255.0))
                    };
                    let o = [0, 1, 2].map(|i| c[i] * cast[i] * stops.exp2());
                    d.extend_from_slice(&[o[0], o[1], o[2], 1.0]);
                }
            }
            Frame::from_rgba_f32(w, h, d)
        };
        let lin = InputTransform::LinearRec709.prepare();
        // The reference look: a warm, contrasty grade, saved as an sRGB PNG.
        let look = Grade {
            layers: vec![facet_core::Layer {
                operations: vec![facet_core::Operation::Primaries(facet_core::Primaries {
                    contrast: 1.2,
                    saturation: 1.2,
                    offset: facet_core::grade::Wheel { rgb: [0.02, 0.0, -0.03], master: 0.0 },
                    ..Default::default()
                })],
                ..Default::default()
            }],
        };
        let p = Pipeline::with_input(lin.clone(), &look, OutputTransform::Srgb);
        let src = chart(0.0, [1.0; 3]);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let o = p.process(src.signal_at(x, y));
                rgba.extend_from_slice(&[o[0], o[1], o[2], 1.0]);
            }
        }
        let dir = std::env::temp_dir().join(format!("facet_match_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("look.png");
        facet_image::save(
            &png,
            &rgba,
            w,
            h,
            OutputTransform::Srgb,
            &Default::default(),
            &facet_image::ExportOptions { format: facet_image::StillFormat::Png { sixteen_bit: true }, ..Default::default() },
        )
        .unwrap();

        // Drop the PNG in as the reference, the way the app does.
        let still = facet_image::load(&png).unwrap();
        let input = InputTransform::IccProfile.prepare_with(still.info.icc_input.as_ref());
        let reference = working_pixels(&still.frame, &input, &Grade::default(), None);
        // The target: the same chart shot darker and cooler, ungraded.
        let target_frame = chart(-0.7, [0.85, 1.0, 1.15]);
        let target = working_pixels(&target_frame, &lin, &Grade::default(), None);
        let layer = facet_core::matching::match_layer(&target, &facet_core::matching::stats(&reference));
        let g = facet_core::PreparedGrade::new(&Grade { layers: vec![layer] });
        let out = OutputTransform::Srgb.prepare();
        let de = |t: &[facet_core::Rgb]| {
            let n = t.len();
            // As a display shows them: clipped to 0..1 (the reference PNG is).
            let show = |v: facet_core::Rgb| srgb_display_to_lab(out.apply(v).map(|c| c.clamp(0.0, 1.0)));
            t.iter().zip(&reference).map(|(a, b)| delta_e_2000(show(*a), show(*b))).sum::<f64>() / n as f64
        };
        let before = de(&target);
        let after = de(&target.iter().map(|p| g.apply(*p)).collect::<Vec<_>>());
        println!("image match: dE2000 {before:.2} -> {after:.2}");
        assert!(before > 3.0 && after < 3.0, "{before} -> {after}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
