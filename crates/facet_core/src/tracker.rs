//! KLT tracking for power windows: pyramidal Lucas–Kanade on luma, Shi–Tomasi
//! features, a forward–backward check per feature, and a robust fit of the
//! features' motion: translation (point tracking) or similarity (planar:
//! move, scale, rotate). Positions are pixels of the frame given.

use crate::frame::Frame;
use crate::grade::{Easing, Layer, Shape, Track};

/// A single channel image.
#[derive(Clone, Debug)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Gray {
    /// Luma (Rec.709 weights) of a frame's signal.
    pub fn from_frame(f: &Frame) -> Gray {
        let (w, h) = (f.width as usize, f.height as usize);
        let mut data = Vec::with_capacity(w * h);
        for y in 0..f.height {
            for x in 0..f.width {
                let s = f.signal_at(x, y);
                data.push(0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]);
            }
        }
        Gray { w, h, data }
    }

    #[inline]
    fn px(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.data[y * self.w + x]
    }

    /// Bilinear sample (edges clamped).
    #[inline]
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let (fx, fy) = (x.floor(), y.floor());
        let (ix, iy) = (fx as isize, fy as isize);
        let (tx, ty) = (x - fx, y - fy);
        let a = self.px(ix, iy) + (self.px(ix + 1, iy) - self.px(ix, iy)) * tx;
        let b = self.px(ix, iy + 1) + (self.px(ix + 1, iy + 1) - self.px(ix, iy + 1)) * tx;
        a + (b - a) * ty
    }

    /// Half size with a [1 2 1] blur (one pyramid level).
    fn down(&self) -> Gray {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let mut data = Vec::with_capacity(w * h);
        for y in 0..h as isize {
            for x in 0..w as isize {
                let (cx, cy) = (2 * x, 2 * y);
                let mut acc = 0.0;
                for (dy, wy) in [(-1, 1.0), (0, 2.0), (1, 1.0)] {
                    for (dx, wx) in [(-1, 1.0), (0, 2.0), (1, 1.0)] {
                        acc += wy * wx * self.px(cx + dx, cy + dy);
                    }
                }
                data.push(acc / 16.0);
            }
        }
        Gray { w, h, data }
    }
}

/// Image pyramid, level 0 full size.
pub struct Pyramid {
    pub levels: Vec<Gray>,
}

impl Pyramid {
    pub fn new(g: Gray, levels: usize) -> Pyramid {
        let mut v = vec![g];
        while v.len() < levels && v.last().unwrap().w >= 32 && v.last().unwrap().h >= 32 {
            let next = v.last().unwrap().down();
            v.push(next);
        }
        Pyramid { levels: v }
    }
}

/// Half size of the Lucas–Kanade window (a 15x15 window).
const HALF: isize = 7;

/// Track `p` from `a` to `b` (pyramidal Lucas–Kanade, translation). None when
/// the patch has no texture or the solve does not settle.
pub fn track_point(a: &Pyramid, b: &Pyramid, p: [f32; 2]) -> Option<[f32; 2]> {
    let n = a.levels.len().min(b.levels.len());
    let mut d = [0.0f32; 2]; // displacement at the current level
    for l in (0..n).rev() {
        let (ia, ib) = (&a.levels[l], &b.levels[l]);
        let k = (1u32 << l) as f32;
        let c = [p[0] / k, p[1] / k];
        // Spatial gradient matrix of the patch in `a`.
        let (mut gxx, mut gxy, mut gyy) = (0.0f32, 0.0f32, 0.0f32);
        let mut grads = Vec::with_capacity(((2 * HALF + 1) * (2 * HALF + 1)) as usize);
        for dy in -HALF..=HALF {
            for dx in -HALF..=HALF {
                let (x, y) = (c[0] + dx as f32, c[1] + dy as f32);
                let gx = (ia.sample(x + 1.0, y) - ia.sample(x - 1.0, y)) * 0.5;
                let gy = (ia.sample(x, y + 1.0) - ia.sample(x, y - 1.0)) * 0.5;
                gxx += gx * gx;
                gxy += gx * gy;
                gyy += gy * gy;
                grads.push((ia.sample(x, y), gx, gy));
            }
        }
        let det = gxx * gyy - gxy * gxy;
        let min_eig = 0.5 * (gxx + gyy - ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).sqrt());
        if det.abs() < 1e-12 || min_eig < 1e-6 {
            return None;
        }
        for _ in 0..30 {
            let (mut bx, mut by) = (0.0f32, 0.0f32);
            let mut i = 0;
            for dy in -HALF..=HALF {
                for dx in -HALF..=HALF {
                    let (va, gx, gy) = grads[i];
                    i += 1;
                    let vb = ib.sample(c[0] + dx as f32 + d[0], c[1] + dy as f32 + d[1]);
                    let e = va - vb;
                    bx += e * gx;
                    by += e * gy;
                }
            }
            let step = [(gyy * bx - gxy * by) / det, (gxx * by - gxy * bx) / det];
            d[0] += step[0];
            d[1] += step[1];
            if step[0].abs() < 0.01 && step[1].abs() < 0.01 {
                break;
            }
        }
        if l > 0 {
            d = [d[0] * 2.0, d[1] * 2.0];
        }
    }
    let q = [p[0] + d[0], p[1] + d[1]];
    let inside = |v: [f32; 2]| v[0] >= 0.0 && v[1] >= 0.0 && v[0] < a.levels[0].w as f32 && v[1] < a.levels[0].h as f32;
    (inside(q) && d[0].is_finite() && d[1].is_finite()).then_some(q)
}

/// Shi–Tomasi corners inside the box `[x0, y0, x1, y1]`, strongest first,
/// at least `spacing` pixels apart.
pub fn good_features(g: &Gray, bounds: [f32; 4], max: usize, spacing: f32) -> Vec<[f32; 2]> {
    let x0 = (bounds[0].max(0.0) as usize).max(HALF as usize + 1);
    let y0 = (bounds[1].max(0.0) as usize).max(HALF as usize + 1);
    let x1 = (bounds[2] as usize).min(g.w.saturating_sub(HALF as usize + 2));
    let y1 = (bounds[3] as usize).min(g.h.saturating_sub(HALF as usize + 2));
    if x1 <= x0 || y1 <= y0 {
        return Vec::new();
    }
    let step = (((x1 - x0) * (y1 - y0)) as f32 / 6000.0).sqrt().max(1.0) as usize;
    let mut scored = Vec::new();
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            let (mut gxx, mut gxy, mut gyy) = (0.0f32, 0.0f32, 0.0f32);
            for dy in -3..=3isize {
                for dx in -3..=3isize {
                    let (xi, yi) = (x as isize + dx, y as isize + dy);
                    let gx = (g.px(xi + 1, yi) - g.px(xi - 1, yi)) * 0.5;
                    let gy = (g.px(xi, yi + 1) - g.px(xi, yi - 1)) * 0.5;
                    gxx += gx * gx;
                    gxy += gx * gy;
                    gyy += gy * gy;
                }
            }
            let min_eig = 0.5 * (gxx + gyy - ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).sqrt());
            if min_eig > 1e-4 {
                scored.push((min_eig, [x as f32, y as f32]));
            }
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let best = scored.first().map(|s| s.0).unwrap_or(0.0);
    let mut out: Vec<[f32; 2]> = Vec::new();
    for (score, p) in scored {
        if score < best * 0.02 || out.len() >= max {
            break;
        }
        if out.iter().all(|q| (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) >= spacing * spacing) {
            out.push(p);
        }
    }
    out
}

/// A similarity about the origin: p' = scale * R(angle) * p + t (y down,
/// so a positive angle turns clockwise on screen).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    pub scale: f32,
    pub angle: f32,
    pub t: [f32; 2],
}

impl Similarity {
    pub const IDENTITY: Similarity = Similarity { scale: 1.0, angle: 0.0, t: [0.0, 0.0] };

    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let (s, c) = self.angle.sin_cos();
        [self.scale * (c * p[0] - s * p[1]) + self.t[0], self.scale * (s * p[0] + c * p[1]) + self.t[1]]
    }

    pub fn inverse(&self) -> Similarity {
        let inv = Similarity { scale: 1.0 / self.scale, angle: -self.angle, t: [0.0, 0.0] };
        let t = inv.apply(self.t);
        Similarity { t: [-t[0], -t[1]], ..inv }
    }
}

/// Least squares fit of `dst ≈ f(src)`: similarity, or translation only.
fn fit(src: &[[f32; 2]], dst: &[[f32; 2]], similarity: bool) -> Option<Similarity> {
    let n = src.len();
    if n == 0 || (similarity && n < 2) {
        return None;
    }
    let mean = |v: &[[f32; 2]]| {
        let s = v.iter().fold([0.0f64; 2], |a, p| [a[0] + p[0] as f64, a[1] + p[1] as f64]);
        [s[0] / n as f64, s[1] / n as f64]
    };
    let (ms, md) = (mean(src), mean(dst));
    if !similarity {
        return Some(Similarity { scale: 1.0, angle: 0.0, t: [(md[0] - ms[0]) as f32, (md[1] - ms[1]) as f32] });
    }
    let (mut a, mut b, mut ss) = (0.0f64, 0.0f64, 0.0f64);
    for (p, q) in src.iter().zip(dst) {
        let (px, py) = (p[0] as f64 - ms[0], p[1] as f64 - ms[1]);
        let (qx, qy) = (q[0] as f64 - md[0], q[1] as f64 - md[1]);
        a += px * qx + py * qy;
        b += px * qy - py * qx;
        ss += px * px + py * py;
    }
    if ss < 1e-9 {
        return None;
    }
    let angle = b.atan2(a);
    let scale = (a * a + b * b).sqrt() / ss;
    let r = Similarity { scale: scale as f32, angle: angle as f32, t: [0.0, 0.0] };
    let m = r.apply([ms[0] as f32, ms[1] as f32]);
    Some(Similarity { t: [md[0] as f32 - m[0], md[1] as f32 - m[1]], ..r })
}

/// Robust fit: RANSAC over minimal samples, then least squares on inliers.
pub fn robust_fit(src: &[[f32; 2]], dst: &[[f32; 2]], similarity: bool, tol: f32) -> Option<(Similarity, Vec<bool>)> {
    let n = src.len();
    let k = if similarity { 2 } else { 1 };
    if n < k {
        return None;
    }
    let inliers_of = |m: &Similarity| -> Vec<bool> {
        src.iter()
            .zip(dst)
            .map(|(p, q)| {
                let r = m.apply(*p);
                (r[0] - q[0]).powi(2) + (r[1] - q[1]).powi(2) <= tol * tol
            })
            .collect()
    };
    let mut best: Option<(usize, Similarity)> = None;
    // Deterministic sampling (a fixed LCG): tracks are reproducible.
    let mut seed = 0x9e37_79b9u32;
    let mut next = |m: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % m
    };
    for _ in 0..(if n <= k { 1 } else { 64 }) {
        let (i, j) = (next(n), next(n));
        if similarity && i == j && n > 1 {
            continue;
        }
        let idx: Vec<usize> = if similarity { vec![i, j] } else { vec![i] };
        let s: Vec<[f32; 2]> = idx.iter().map(|&i| src[i]).collect();
        let d: Vec<[f32; 2]> = idx.iter().map(|&i| dst[i]).collect();
        let Some(m) = fit(&s, &d, similarity) else { continue };
        let count = inliers_of(&m).iter().filter(|b| **b).count();
        if best.as_ref().map(|b| count > b.0).unwrap_or(true) {
            best = Some((count, m));
        }
    }
    let (_, m) = best?;
    let mut inl = inliers_of(&m);
    let mut model = m;
    for _ in 0..2 {
        let (s, d): (Vec<[f32; 2]>, Vec<[f32; 2]>) = src.iter().zip(dst).zip(&inl).filter(|x| *x.1).map(|((p, q), _)| (*p, *q)).unzip();
        model = fit(&s, &d, similarity)?;
        inl = inliers_of(&model);
    }
    Some((model, inl))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Translation only.
    Point,
    /// Move, scale and rotate.
    Planar,
}

/// Follows a region from a reference frame. Features keep their reference
/// positions, so each frame's motion is fitted against the reference (no
/// frame to frame accumulation of fitting error).
pub struct RegionTracker {
    mode: Mode,
    prev: Pyramid,
    /// (reference position, current position)
    points: Vec<([f32; 2], [f32; 2])>,
    bounds: [f32; 4],
    motion: Similarity,
}

const LEVELS: usize = 4;
const MAX_POINTS: usize = 120;

impl RegionTracker {
    /// Start at `first`, tracking the region inside `bounds` (pixels).
    pub fn new(first: Gray, bounds: [f32; 4], mode: Mode) -> RegionTracker {
        let spacing = ((bounds[2] - bounds[0]).min(bounds[3] - bounds[1]) / 12.0).clamp(4.0, 24.0);
        let pts = good_features(&first, bounds, MAX_POINTS, spacing);
        RegionTracker { mode, prev: Pyramid::new(first, LEVELS), points: pts.into_iter().map(|p| (p, p)).collect(), bounds, motion: Similarity::IDENTITY }
    }

    pub fn feature_count(&self) -> usize {
        self.points.len()
    }

    /// Motion from the reference frame to `next`. None when the region is
    /// lost (too few reliable features).
    pub fn advance(&mut self, next: Gray) -> Option<Similarity> {
        let next = Pyramid::new(next, LEVELS);
        let mut kept = Vec::new();
        for &(r, p) in &self.points {
            let Some(q) = track_point(&self.prev, &next, p) else { continue };
            // Forward–backward: tracking back must land where we started.
            let Some(back) = track_point(&next, &self.prev, q) else { continue };
            if (back[0] - p[0]).powi(2) + (back[1] - p[1]).powi(2) < 0.25 {
                kept.push((r, q));
            }
        }
        let need = if self.mode == Mode::Planar { 3 } else { 1 };
        if kept.len() < need {
            return None;
        }
        let (src, dst): (Vec<[f32; 2]>, Vec<[f32; 2]>) = kept.iter().copied().unzip();
        let (m, inl) = robust_fit(&src, &dst, self.mode == Mode::Planar, 1.5)?;
        self.points = kept.into_iter().zip(inl).filter(|x| x.1).map(|x| x.0).collect();
        self.motion = m;
        // Replenish when features run low: new ones get reference positions
        // through the inverse motion.
        if self.points.len() < MAX_POINTS / 3 {
            let b = self.bounds;
            let corners = [[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]].map(|c| m.apply(c));
            let cur = [
                corners.iter().map(|c| c[0]).fold(f32::MAX, f32::min),
                corners.iter().map(|c| c[1]).fold(f32::MAX, f32::min),
                corners.iter().map(|c| c[0]).fold(f32::MIN, f32::max),
                corners.iter().map(|c| c[1]).fold(f32::MIN, f32::max),
            ];
            let spacing = ((cur[2] - cur[0]).min(cur[3] - cur[1]) / 12.0).clamp(4.0, 24.0);
            let inv = m.inverse();
            for p in good_features(&next.levels[0], cur, MAX_POINTS, spacing) {
                if self.points.len() >= MAX_POINTS {
                    break;
                }
                if self.points.iter().all(|(_, q)| (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) >= spacing * spacing) {
                    self.points.push((inv.apply(p), p));
                }
            }
        }
        self.prev = next;
        Some(m)
    }
}

// ---- windows ------------------------------------------------------------------

/// Luma of a frame no larger than `max_edge` (integer box downscale), and the
/// factor used. Window coordinates are normalised, so tracking at a reduced
/// size only costs precision in proportion.
pub fn gray_for_tracking(f: &Frame, max_edge: u32) -> (Gray, u32) {
    let k = f.width.max(f.height).div_ceil(max_edge.max(1)).max(1);
    if k == 1 {
        (Gray::from_frame(f), 1)
    } else {
        (Gray::from_frame(&f.downscale(k)), k)
    }
}

/// A tracking image seen through a clip's geometry and lens correction:
/// windows live in the corrected picture.
pub fn warp_gray(g: &Gray, geometry: &crate::geometry::Geometry, lens: Option<&crate::geometry::LensCorrection>) -> Gray {
    let map = crate::geometry::GeometryMap::new(geometry, lens, g.w as u32, g.h as u32);
    let (w, h) = (map.out_w as usize, map.out_h as usize);
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h as u32 {
        for x in 0..w as u32 {
            let p = map.sample_points(x, y).0[1];
            data.push(g.sample(p[0] - 0.5, p[1] - 0.5));
        }
    }
    Gray { w, h, data }
}

/// A window shape moved by `m`, a motion in pixels of a `w` x `h` image.
/// Window lengths are in height units, centres and points normalised.
pub fn move_shape(shape: &Shape, m: &Similarity, w: f32, h: f32) -> Shape {
    let map = |c: [f32; 2]| {
        let p = m.apply([c[0] * w, c[1] * h]);
        [p[0] / w, p[1] / h]
    };
    let deg = m.angle.to_degrees();
    match shape {
        Shape::Circle { center, size, rotation } => Shape::Circle { center: map(*center), size: size.map(|v| v * m.scale), rotation: rotation + deg },
        Shape::Linear { center, size, rotation, roundness } => Shape::Linear { center: map(*center), size: size.map(|v| v * m.scale), rotation: rotation + deg, roundness: *roundness },
        Shape::Polygon { points } => Shape::Polygon { points: points.iter().map(|p| map(*p)).collect() },
        Shape::Gradient { center, rotation } => Shape::Gradient { center: map(*center), rotation: rotation + deg },
    }
}

/// The pixel box a shape covers (where its features are found). Gradients
/// are unbounded: a box around their centre a quarter of the height across.
pub fn shape_bounds(shape: &Shape, w: f32, h: f32) -> [f32; 4] {
    let around = |c: [f32; 2], r: f32| [c[0] * w - r, c[1] * h - r, c[0] * w + r, c[1] * h + r];
    match shape {
        Shape::Circle { center, size, .. } | Shape::Linear { center, size, .. } => around(*center, size[0].max(size[1]) * h),
        Shape::Gradient { center, .. } => around(*center, 0.125 * h),
        Shape::Polygon { points } => {
            let (mut b0, mut b1) = ([f32::MAX; 2], [f32::MIN; 2]);
            for p in points {
                b0 = [b0[0].min(p[0] * w), b0[1].min(p[1] * h)];
                b1 = [b1[0].max(p[0] * w), b1[1].max(p[1] * h)];
            }
            [b0[0], b0[1], b1[0], b1[1]]
        }
    }
}

/// The animatable numbers of a shape: (JSON pointer below the shape, value).
pub fn shape_values(shape: &Shape) -> Vec<(String, f32)> {
    let mut v = Vec::new();
    let mut xy = |name: &str, p: [f32; 2]| {
        v.push((format!("{name}/0"), p[0]));
        v.push((format!("{name}/1"), p[1]));
    };
    match shape {
        Shape::Circle { center, size, rotation } | Shape::Linear { center, size, rotation, .. } => {
            xy("center", *center);
            xy("size", *size);
            v.push(("rotation".into(), *rotation));
        }
        Shape::Polygon { points } => {
            for (i, p) in points.iter().enumerate() {
                xy(&format!("points/{i}"), *p);
            }
        }
        Shape::Gradient { center, rotation } => {
            xy("center", *center);
            v.push(("rotation".into(), *rotation));
        }
    }
    v
}

/// Tracks a window shape through frames (all the same size).
pub struct ShapeTracker {
    tracker: RegionTracker,
    shape: Shape,
    size: (f32, f32),
}

impl ShapeTracker {
    pub fn new(first: Gray, shape: Shape, mode: Mode) -> ShapeTracker {
        let size = (first.w as f32, first.h as f32);
        let b = shape_bounds(&shape, size.0, size.1);
        ShapeTracker { tracker: RegionTracker::new(first, b, mode), shape, size }
    }

    /// Enough texture to track?
    pub fn usable(&self) -> bool {
        self.tracker.feature_count() >= 3
    }

    /// The shape on the next frame, or None when the region is lost.
    pub fn advance(&mut self, next: Gray) -> Option<Shape> {
        let m = self.tracker.advance(next)?;
        Some(move_shape(&self.shape, &m, self.size.0, self.size.1))
    }
}

/// JSON pointer of a mask component's window shape within its layer.
pub fn shape_path(component: usize) -> String {
    format!("/mask/components/{component}/source/shape")
}

/// Key a window's shape at `frame` (linear segments: tracked motion is
/// dense, one key per frame).
pub fn key_shape(layer: &mut Layer, component: usize, frame: u64, shape: &Shape) {
    let base = shape_path(component);
    for (sub, value) in shape_values(shape) {
        let path = format!("{base}/{sub}");
        let i = match layer.tracks.iter().position(|t| t.path == path) {
            Some(i) => i,
            None => {
                layer.tracks.push(Track { path, keys: Vec::new() });
                layer.tracks.len() - 1
            }
        };
        crate::anim::set_key(&mut layer.tracks[i].keys, frame, value, Easing::Linear);
    }
}

/// Remove a window's keys strictly after (`forward`) or before `frame`: a
/// track rerun from a corrected frame replaces what it tracked before.
pub fn clear_shape_keys(layer: &mut Layer, component: usize, frame: u64, forward: bool) {
    let base = format!("{}/", shape_path(component));
    for t in layer.tracks.iter_mut().filter(|t| t.path.starts_with(&base)) {
        t.keys.retain(|k| if forward { k.frame <= frame } else { k.frame >= frame });
    }
    layer.tracks.retain(|t| !t.keys.is_empty() || !t.path.starts_with(&base));
}

/// Is a window animated (tracked or keyed)?
pub fn shape_is_keyed(layer: &Layer, component: usize) -> bool {
    let base = format!("{}/", shape_path(component));
    layer.tracks.iter().any(|t| t.path.starts_with(&base) && !t.keys.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth random texture (sum of sinusoids and blobs), sampled through
    /// the inverse of `m` so the picture moves by `m`.
    fn scene(w: usize, h: usize, m: &Similarity) -> Gray {
        let inv = m.inverse();
        let mut data = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let p = inv.apply([x as f32, y as f32]);
                let (u, v) = (p[0] / 9.0, p[1] / 9.0);
                let val = 0.5 + 0.18 * (u * 1.3 + (v * 0.7).sin()).sin() + 0.15 * (v * 1.7 - u * 0.4).cos() * (u * 0.31).sin() + 0.1 * ((u * 2.9).sin() * (v * 3.3).cos());
                data.push(val);
            }
        }
        Gray { w, h, data }
    }

    #[test]
    fn moved_window_keys_render_at_their_frames() {
        use crate::grade::{Mask, MaskComponent, MaskSource, Window};
        let shape = Shape::Circle { center: [0.25, 0.5], size: [0.1, 0.2], rotation: 10.0 };
        // 1920x1080: move 192 px right (0.1 of the width), double, turn 90 degrees about the origin
        let m = Similarity { scale: 2.0, angle: std::f32::consts::FRAC_PI_2, t: [0.0, 0.0] };
        let moved = move_shape(&shape, &m, 1920.0, 1080.0);
        let Shape::Circle { center, size, rotation } = moved.clone() else { panic!() };
        // (480, 540) -> 2 * R90 -> (-1080, 960)
        assert!((center[0] + 1080.0 / 1920.0).abs() < 1e-5 && (center[1] - 960.0 / 1080.0).abs() < 1e-5, "{center:?}");
        assert_eq!(size, [0.2, 0.4]);
        assert!((rotation - 100.0).abs() < 1e-4);
        let mut layer = Layer {
            mask: Mask { components: vec![MaskComponent { source: MaskSource::Window(Window { shape: shape.clone(), ..Default::default() }), ..Default::default() }], ..Default::default() },
            ..Default::default()
        };
        key_shape(&mut layer, 0, 0, &shape);
        key_shape(&mut layer, 0, 10, &moved);
        assert!(shape_is_keyed(&layer, 0));
        let at = |l: &Layer, f| match &l.at(f).mask.components[0].source {
            MaskSource::Window(w) => w.shape.clone(),
            _ => unreachable!(),
        };
        assert_eq!(at(&layer, 10), moved);
        assert_eq!(at(&layer, 0), shape);
        clear_shape_keys(&mut layer, 0, 5, true);
        assert_eq!(at(&layer, 10), shape);
        let b = shape_bounds(&shape, 1920.0, 1080.0);
        assert_eq!(b, [480.0 - 216.0, 540.0 - 216.0, 480.0 + 216.0, 540.0 + 216.0]);
    }

    #[test]
    fn similarity_inverse_and_fit() {
        let m = Similarity { scale: 1.2, angle: 0.3, t: [5.0, -3.0] };
        let p = [12.0, 7.0];
        let q = m.inverse().apply(m.apply(p));
        assert!((q[0] - p[0]).abs() < 1e-4 && (q[1] - p[1]).abs() < 1e-4);
        let src: Vec<[f32; 2]> = (0..20).map(|i| [(i * 7 % 13) as f32 * 10.0, (i * 5 % 11) as f32 * 9.0]).collect();
        let mut dst: Vec<[f32; 2]> = src.iter().map(|p| m.apply(*p)).collect();
        dst[3] = [500.0, 500.0]; // an outlier
        let (f, inl) = robust_fit(&src, &dst, true, 1.0).unwrap();
        assert!((f.scale - 1.2).abs() < 1e-4 && (f.angle - 0.3).abs() < 1e-4, "{f:?}");
        assert!(!inl[3] && inl.iter().filter(|b| **b).count() == 19);
    }

    #[test]
    fn lucas_kanade_finds_a_shift() {
        let a = Pyramid::new(scene(160, 120, &Similarity::IDENTITY), 4);
        let b = Pyramid::new(scene(160, 120, &Similarity { t: [6.3, -4.2], ..Similarity::IDENTITY }), 4);
        let q = track_point(&a, &b, [80.0, 60.0]).unwrap();
        assert!((q[0] - 86.3).abs() < 0.05 && (q[1] - 55.8).abs() < 0.05, "{q:?}");
    }

    #[test]
    fn planar_tracking_follows_move_scale_and_rotation() {
        let (w, h) = (320usize, 240usize);
        let centre = [160.0f32, 120.0];
        // Over 60 frames: drift right and down, grow 15%, turn 12 degrees,
        // all about the region's centre.
        let truth = |f: usize| {
            let t = f as f32 / 60.0;
            let about = |s: f32, a: f32, tr: [f32; 2]| {
                let r = Similarity { scale: s, angle: a, t: [0.0, 0.0] };
                let c = r.apply(centre);
                Similarity { t: [centre[0] - c[0] + tr[0], centre[1] - c[1] + tr[1]], ..r }
            };
            about(1.0 + 0.15 * t, 12f32.to_radians() * t, [30.0 * t, 14.0 * t])
        };
        let bounds = [110.0, 80.0, 210.0, 160.0];
        let mut tr = RegionTracker::new(scene(w, h, &truth(0)), bounds, Mode::Planar);
        assert!(tr.feature_count() > 20);
        let mut worst = 0.0f32;
        for f in 1..=60 {
            let m = tr.advance(scene(w, h, &truth(f))).expect("lost");
            for p in [centre, [bounds[0], bounds[1]], [bounds[2], bounds[3]]] {
                let (a, b) = (m.apply(p), truth(f).apply(p));
                worst = worst.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt());
            }
        }
        println!("planar track: worst error {worst:.3} px over 60 frames");
        assert!(worst < 1.0, "{worst}");
    }

    #[test]
    fn point_tracking_is_translation_only() {
        let (w, h) = (240usize, 180usize);
        let mut tr = RegionTracker::new(scene(w, h, &Similarity::IDENTITY), [90.0, 60.0, 150.0, 120.0], Mode::Point);
        let mut m = Similarity::IDENTITY;
        for f in 1..=20 {
            m = tr.advance(scene(w, h, &Similarity { t: [1.5 * f as f32, -0.8 * f as f32], ..Similarity::IDENTITY })).unwrap();
        }
        assert_eq!((m.scale, m.angle), (1.0, 0.0));
        assert!((m.t[0] - 30.0).abs() < 0.3 && (m.t[1] + 16.0).abs() < 0.3, "{m:?}");
        // A flat region has nothing to track.
        let flat = Gray { w, h, data: vec![0.5; w * h] };
        assert_eq!(RegionTracker::new(flat.clone(), [90.0, 60.0, 150.0, 120.0], Mode::Planar).feature_count(), 0);
    }
}
