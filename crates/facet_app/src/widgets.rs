//! Grading widgets: colour wheels and curve editors.

use eframe::egui::{self, Color32, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2};
use facet_core::curve::Spline;
use facet_core::frame::YuvMatrix;
use facet_core::grade::Wheel;

/// Hue colour for a vectorscope angle (radians, counter clockwise from +Cb).
fn wheel_colour(cb: f32, cr: f32) -> Color32 {
    let rgb = YuvMatrix::Bt709.to_rgb().apply([0.5, cb, cr]);
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
    Color32::from_rgb(c(rgb[0]), c(rgb[1]), c(rgb[2]))
}

/// A colour wheel. The puck direction matches the vectorscope: pushing toward
/// the red target adds red. The wheel offsets carry no luma (they sum to zero
/// luma in Rec.709), the master value is separate.
pub fn colour_wheel(ui: &mut Ui, label: &str, wheel: &mut Wheel, range: f32, master_range: std::ops::RangeInclusive<f32>) -> bool {
    let mut changed = false;
    ui.vertical(|ui| {
        ui.label(egui::RichText::new(label).strong());
        let size = 108.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click_and_drag());
        let c = rect.center();
        let r = size * 0.5 - 4.0;
        let p = ui.painter_at(rect.expand(2.0));
        // Hue ring.
        let n = 72;
        for i in 0..n {
            let a0 = i as f32 / n as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / n as f32 * std::f32::consts::TAU;
            let col = wheel_colour(0.35 * a0.cos(), 0.35 * a0.sin());
            let pt = |a: f32, rr: f32| c + Vec2::new(a.cos(), -a.sin()) * rr;
            p.add(Shape::convex_polygon(vec![pt(a0, r), pt(a1, r), pt(a1, r - 6.0), pt(a0, r - 6.0)], col, Stroke::NONE));
        }
        p.circle_filled(c, r - 6.0, Color32::from_gray(28));
        p.line_segment([c - Vec2::X * (r - 6.0), c + Vec2::X * (r - 6.0)], Stroke::new(1.0, Color32::from_gray(45)));
        p.line_segment([c - Vec2::Y * (r - 6.0), c + Vec2::Y * (r - 6.0)], Stroke::new(1.0, Color32::from_gray(45)));
        // Puck from the current rgb offsets.
        let to_ycc = YuvMatrix::Bt709.to_ycbcr().0;
        let rgb = wheel.rgb;
        let cb = to_ycc[1][0] * rgb[0] + to_ycc[1][1] * rgb[1] + to_ycc[1][2] * rgb[2];
        let cr = to_ycc[2][0] * rgb[0] + to_ycc[2][1] * rgb[1] + to_ycc[2][2] * rgb[2];
        let inner = r - 8.0;
        let puck = c + Vec2::new(cb, -cr) / range * inner;
        if resp.dragged() || resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                // Fine adjustment with shift.
                let mut v = pos - c;
                if ui.input(|i| i.modifiers.shift) && resp.dragged() {
                    v = (puck - c) + resp.drag_delta() * 0.2;
                }
                let v = if v.length() > inner { v * (inner / v.length()) } else { v };
                let (ncb, ncr) = (v.x / inner * range, -v.y / inner * range);
                let m = YuvMatrix::Bt709.to_rgb().apply([0.0, ncb, ncr]);
                wheel.rgb = m;
                changed = true;
            }
        }
        if resp.double_clicked() {
            wheel.rgb = [0.0; 3];
            changed = true;
        }
        let puck = c + Vec2::new(cb, -cr) / range * inner;
        p.circle_stroke(puck, 5.0, Stroke::new(2.0, Color32::WHITE));
        resp.on_hover_text("Drag to tint (shift for fine). Double click to reset.");
        let mut m = wheel.master;
        let r = ui.add(egui::DragValue::new(&mut m).speed(0.002).range(master_range).prefix("M ").max_decimals(3));
        if r.changed() {
            wheel.master = m;
            changed = true;
        }
        if r.double_clicked() {
            wheel.master = 0.0;
            changed = true;
        }
        ui.label(egui::RichText::new(format!("{:+.3} {:+.3} {:+.3}", wheel.rgb[0], wheel.rgb[1], wheel.rgb[2])).small().weak());
    });
    changed
}

/// Interactive curve editor.
pub struct CurveStyle {
    pub colour: Color32,
    pub y_range: (f32, f32),
    pub periodic: bool,
    /// Background gradient along x (e.g. hues), if any.
    pub background: Option<fn(f32) -> Color32>,
    /// Value with no points (identity for open curves: y = x).
    pub empty_identity: bool,
}

/// Edit a list of control points. Click to add, drag to move, double click to delete.
pub fn curve_editor(ui: &mut Ui, id: egui::Id, points: &mut Vec<[f32; 2]>, size: Vec2, style: &CurveStyle) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let p = ui.painter_at(rect);
    let (y0, y1) = style.y_range;
    let to_screen = |x: f32, y: f32| Pos2::new(rect.left() + x * rect.width(), rect.bottom() - (y - y0) / (y1 - y0) * rect.height());
    let from_screen = |pos: Pos2| [((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0), y0 + (rect.bottom() - pos.y) / rect.height() * (y1 - y0)];
    // Background.
    p.rect_filled(rect, 2.0, Color32::from_gray(24));
    if let Some(bg) = style.background {
        let n = 48;
        for i in 0..n {
            let x0 = rect.left() + rect.width() * i as f32 / n as f32;
            let x1 = rect.left() + rect.width() * (i + 1) as f32 / n as f32;
            let col = bg((i as f32 + 0.5) / n as f32).gamma_multiply(0.35);
            p.rect_filled(Rect::from_x_y_ranges(x0..=x1, rect.y_range()), 0.0, col);
        }
    }
    for k in 1..4 {
        let f = k as f32 / 4.0;
        let g = Stroke::new(1.0, Color32::from_gray(48));
        p.line_segment([Pos2::new(rect.left() + f * rect.width(), rect.top()), Pos2::new(rect.left() + f * rect.width(), rect.bottom())], g);
        p.line_segment([Pos2::new(rect.left(), rect.top() + f * rect.height()), Pos2::new(rect.right(), rect.top() + f * rect.height())], g);
    }
    if !style.empty_identity {
        p.line_segment([to_screen(0.0, 0.0), to_screen(1.0, 0.0)], Stroke::new(1.0, Color32::from_gray(90)));
    } else {
        p.line_segment([to_screen(0.0, 0.0), to_screen(1.0, 1.0)], Stroke::new(1.0, Color32::from_gray(60)));
    }
    p.rect_stroke(rect, 2.0, Stroke::new(1.0, Color32::from_gray(70)), StrokeKind::Inside);

    let mut changed = false;
    let drag_id = id.with("drag");
    let mut dragging: Option<usize> = ui.data(|d| d.get_temp(drag_id));
    let nearest = |pos: Pos2, pts: &Vec<[f32; 2]>| -> Option<usize> {
        pts.iter().enumerate().map(|(i, q)| (i, to_screen(q[0], q[1]).distance(pos))).filter(|(_, d)| *d < 9.0).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
    };
    if resp.double_clicked() {
        if let Some(i) = resp.interact_pointer_pos().and_then(|pos| nearest(pos, points)) {
            let keep = if style.empty_identity { 2 } else { 0 };
            if points.len() > keep {
                points.remove(i);
                changed = true;
            }
        }
        dragging = None;
    } else if resp.drag_started() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            dragging = nearest(pos, points);
            if dragging.is_none() && points.len() < facet_core::curve::MAX_POINTS {
                let mut q = from_screen(pos);
                q[1] = q[1].clamp(y0, y1);
                points.push(q);
                points.sort_by(|a, b| a[0].total_cmp(&b[0]));
                dragging = points.iter().position(|v| *v == q);
                changed = true;
            }
        }
    }
    if resp.dragged() {
        if let (Some(i), Some(pos)) = (dragging, resp.interact_pointer_pos()) {
            if i < points.len() {
                let mut q = from_screen(pos);
                q[1] = q[1].clamp(y0, y1);
                // Keep x order: stay between neighbours.
                let lo = if i > 0 { points[i - 1][0] + 0.005 } else { 0.0 };
                let hi = if i + 1 < points.len() { points[i + 1][0] - 0.005 } else { 1.0 };
                q[0] = q[0].clamp(lo, hi.max(lo));
                if points[i] != q {
                    points[i] = q;
                    changed = true;
                }
            }
        }
    }
    if resp.drag_stopped() {
        dragging = None;
    }
    ui.data_mut(|d| d.insert_temp(drag_id, dragging));

    // Curve.
    let spline = if style.periodic {
        Spline::periodic(points, 0.0)
    } else if points.is_empty() && !style.empty_identity {
        Spline::constant(0.0)
    } else {
        Spline::new(points)
    };
    let pts: Vec<Pos2> = (0..=160).map(|i| i as f32 / 160.0).map(|x| to_screen(x, spline.eval(x).clamp(y0 - 1.0, y1 + 1.0))).collect();
    p.add(Shape::line(pts, Stroke::new(1.6, style.colour)));
    for q in points.iter() {
        p.circle_filled(to_screen(q[0], q[1]), 4.0, style.colour);
    }
    resp.on_hover_text("Click to add a point, drag to move, double click a point to delete");
    changed
}

pub fn hue_colour(x: f32) -> Color32 {
    // Hue in turns, red at 0 (matches the hue curve definition).
    let a = x * std::f32::consts::TAU;
    let (a_, b_) = (a.cos(), a.sin());
    // Opponent (a, b) back to rgb around mid grey.
    let m = 0.55;
    let r = m + 2.0 * a_ / 3.0 * 0.6;
    let g = m - a_ / 3.0 * 0.6 + b_ / 1.732 * 0.6;
    let b = m - a_ / 3.0 * 0.6 - b_ / 1.732 * 0.6;
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
    Color32::from_rgb(c(r), c(g), c(b))
}

pub fn grey_ramp(x: f32) -> Color32 {
    Color32::from_gray((x * 200.0) as u8 + 20)
}

/// Placeholder response helper for consistent spacing.
pub fn section(ui: &mut Ui, title: &str) -> Response {
    ui.label(egui::RichText::new(title).heading().size(14.0))
}
