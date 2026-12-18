//! Controls for v0.2 operations and masks: photo controls, the mask editor,
//! the qualifier eyedropper and on-viewer window handles.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use facet_core::cpu::{hue_of, opponent};
use facet_core::gamut;
use facet_core::grade::*;
use facet_core::math::{dot, Rgb};

fn slider(ui: &mut egui::Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, name: &str, default: f32) {
    let resp = ui.add(egui::Slider::new(v, r).text(name));
    if resp.double_clicked() {
        *v = default;
    }
}

pub fn photo_ui(ui: &mut egui::Ui, p: &mut PhotoControls) {
    let d = PhotoControls::default();
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.label(egui::RichText::new("Tone").small().weak());
            slider(ui, &mut p.highlights, -1.0..=1.0, "highlights", 0.0);
            slider(ui, &mut p.shadows, -1.0..=1.0, "shadows", 0.0);
            slider(ui, &mut p.whites, -1.0..=1.0, "whites", 0.0);
            slider(ui, &mut p.blacks, -1.0..=1.0, "blacks", 0.0);
        });
        ui.vertical(|ui| {
            ui.label(egui::RichText::new("Presence").small().weak());
            slider(ui, &mut p.texture, -1.0..=1.0, "texture", 0.0);
            slider(ui, &mut p.clarity, -1.0..=1.0, "clarity", 0.0);
            slider(ui, &mut p.dehaze, -1.0..=1.0, "dehaze", 0.0);
            slider(ui, &mut p.vibrance, -1.0..=1.0, "vibrance", 0.0);
        });
        ui.vertical(|ui| {
            ui.label(egui::RichText::new("Effects").small().weak());
            slider(ui, &mut p.vignette, -1.0..=1.0, "vignette", 0.0);
            slider(ui, &mut p.vignette_midpoint, 0.0..=1.0, "midpoint", d.vignette_midpoint);
            slider(ui, &mut p.vignette_feather, 0.0..=1.0, "feather", d.vignette_feather);
            slider(ui, &mut p.grain, 0.0..=1.0, "grain", 0.0);
            slider(ui, &mut p.grain_size, 1.0..=4.0, "grain size", d.grain_size);
        });
    });
}

/// Skin Fidelity controls (OKLCh, through the automatic skin matte).
pub fn skin_ui(ui: &mut egui::Ui, k: &mut facet_core::grade::SkinFidelity) {
    ui.vertical(|ui| {
        ui.label(egui::RichText::new("Works on skin only, found automatically").small().weak());
        slider(ui, &mut k.richness, -1.0..=1.0, "richness", 0.0);
        slider(ui, &mut k.warmth, -1.0..=1.0, "warmth (- rosy, + golden)", 0.0);
        slider(ui, &mut k.lift, -1.0..=1.0, "luminance lift", 0.0);
        slider(ui, &mut k.anti_ash, 0.0..=1.0, "anti ash", 0.0);
    });
}

/// What the viewer's pointer does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Pick {
    #[default]
    None,
    /// The next click samples a colour into this mask component's qualifier.
    Qualifier(usize),
    /// The RAW white balance eyedropper.
    WhiteBalance,
}

fn shape_label(s: &Shape) -> &'static str {
    match s {
        Shape::Circle { .. } => "Circle",
        Shape::Linear { .. } => "Linear",
        Shape::Polygon { .. } => "Polygon",
        Shape::Gradient { .. } => "Gradient",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackAction {
    Backward,
    Forward,
    Stop,
    Clear,
}

/// Window tracking state shown in the mask editor, and what was clicked.
pub struct TrackPanel {
    pub mode: facet_core::tracker::Mode,
    /// Tracking can run here (a video clip's own layer).
    pub available: bool,
    /// The component being tracked, and whether forward.
    pub running: Option<(usize, bool)>,
    /// Components whose shape is keyed (tracked).
    pub keyed: Vec<bool>,
    pub action: Option<(usize, TrackAction)>,
}

fn track_ui(ui: &mut egui::Ui, i: usize, t: &mut TrackPanel) {
    ui.horizontal(|ui| {
        if !t.available {
            ui.label(egui::RichText::new("Tracking needs a video clip's own layer").small().weak());
            return;
        }
        match t.running {
            Some((c, forward)) if c == i => {
                ui.spinner();
                ui.label(if forward { "Tracking forward" } else { "Tracking backward" });
                if ui.small_button("Stop").clicked() {
                    t.action = Some((i, TrackAction::Stop));
                }
            }
            running => {
                ui.add_enabled_ui(running.is_none(), |ui| {
                    ui.label("Track");
                    if ui.small_button("◀").on_hover_text("Track backward from this frame").clicked() {
                        t.action = Some((i, TrackAction::Backward));
                    }
                    if ui.small_button("▶").on_hover_text("Track forward from this frame").clicked() {
                        t.action = Some((i, TrackAction::Forward));
                    }
                    if t.keyed.get(i).copied().unwrap_or(false) && ui.small_button("Clear").on_hover_text("Remove the window's track and keys").clicked() {
                        t.action = Some((i, TrackAction::Clear));
                    }
                });
            }
        }
    });
}

/// The mask editor for one layer. Returns the component the eyedropper should fill, if armed.
pub fn mask_ui(ui: &mut egui::Ui, mask: &mut Mask, pick: &mut Pick, matte: &mut bool, track: &mut TrackPanel, smart: &[facet_core::matte::SmartKind], smart_note: &str) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut mask.enabled, "Mask");
        ui.checkbox(&mut mask.invert, "Invert");
        ui.toggle_value(matte, "Matte view").on_hover_text("Show this layer's mask in grey");
        ui.label("Add:");
        if ui.button("Qualifier").clicked() {
            let combine = if mask.components.is_empty() { Combine::Add } else { Combine::Intersect };
            mask.components.push(MaskComponent { combine, source: MaskSource::Qualifier(Qualifier::default()), ..Default::default() });
            *pick = Pick::Qualifier(mask.components.len() - 1);
        }
        ui.menu_button("Window", |ui| {
            let shapes = [
                Shape::default(),
                Shape::Linear { center: [0.5, 0.5], size: [0.3, 0.2], rotation: 0.0, roundness: 0.0 },
                Shape::Polygon { points: vec![[0.35, 0.3], [0.65, 0.3], [0.7, 0.7], [0.3, 0.7]] },
                Shape::Gradient { center: [0.5, 0.5], rotation: 0.0 },
            ];
            for s in shapes {
                if ui.button(shape_label(&s)).clicked() {
                    let combine = if mask.components.is_empty() { Combine::Add } else { Combine::Intersect };
                    mask.components.push(MaskComponent { combine, source: MaskSource::Window(Window { shape: s, ..Default::default() }), ..Default::default() });
                    ui.close();
                }
            }
        });
        // Smart masks only when a model can make them.
        if !smart.is_empty() {
            ui.menu_button("Smart", |ui| {
                for kind in smart {
                    if ui.button(kind.label()).clicked() {
                        let combine = if mask.components.is_empty() { Combine::Add } else { Combine::Intersect };
                        mask.components.push(MaskComponent { combine, source: MaskSource::Smart(facet_core::grade::SmartMask { kind: *kind, ..Default::default() }), ..Default::default() });
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text(smart_note);
        }
        if mask.components.iter().any(|c| matches!(c.source, MaskSource::Window(_))) {
            use facet_core::tracker::Mode;
            ui.separator();
            egui::ComboBox::from_id_salt("track mode")
                .width(70.0)
                .selected_text(match track.mode {
                    Mode::Point => "Point",
                    Mode::Planar => "Planar",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut track.mode, Mode::Point, "Point").on_hover_text("Follow position only");
                    ui.selectable_value(&mut track.mode, Mode::Planar, "Planar").on_hover_text("Follow position, scale and rotation");
                })
                .response
                .on_hover_text("How tracking follows windows");
        }
    });
    let mut remove = None;
    egui::ScrollArea::horizontal().id_salt("mask components").show(ui, |ui| {
        ui.horizontal_top(|ui| {
            for (i, c) in mask.components.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                let name = match &c.source {
                                    MaskSource::Qualifier(_) => "Qualifier",
                                    MaskSource::Window(w) => shape_label(&w.shape),
                                    MaskSource::Smart(_) => "Smart",
                                };
                                ui.checkbox(&mut c.enabled, egui::RichText::new(name).strong());
                                if i > 0 {
                                    egui::ComboBox::from_id_salt("combine")
                                        .width(80.0)
                                        .selected_text(match c.combine {
                                            Combine::Add => "Add",
                                            Combine::Subtract => "Subtract",
                                            Combine::Intersect => "Intersect",
                                        })
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut c.combine, Combine::Add, "Add");
                                            ui.selectable_value(&mut c.combine, Combine::Subtract, "Subtract");
                                            ui.selectable_value(&mut c.combine, Combine::Intersect, "Intersect");
                                        });
                                }
                                ui.checkbox(&mut c.invert, "Invert");
                                if ui.small_button("✕").clicked() {
                                    remove = Some(i);
                                }
                            });
                            match &mut c.source {
                                MaskSource::Qualifier(q) => qualifier_ui(ui, q, pick, i),
                                MaskSource::Window(w) => {
                                    window_ui(ui, w);
                                    track_ui(ui, i, track);
                                }
                                MaskSource::Smart(sm) => smart_ui(ui, sm, smart),
                            }
                        });
                    });
                });
            }
        });
    });
    if let Some(i) = remove {
        mask.components.remove(i);
        *pick = Pick::None;
    }
}

fn smart_ui(ui: &mut egui::Ui, sm: &mut facet_core::grade::SmartMask, available: &[facet_core::matte::SmartKind]) {
    use facet_core::matte::SmartKind;
    egui::ComboBox::from_id_salt("smart kind").width(110.0).selected_text(sm.kind.label()).show_ui(ui, |ui| {
        for k in SmartKind::ALL {
            ui.add_enabled_ui(available.contains(&k), |ui| {
                ui.selectable_value(&mut sm.kind, k, k.label());
            });
        }
    });
    if !available.contains(&sm.kind) {
        ui.label(egui::RichText::new("No model for this on this machine: selects nothing").small().weak());
    }
    ui.add(egui::Slider::new(&mut sm.low, 0.0..=1.0).text("Low")).on_hover_text("Matte values below this select nothing");
    ui.add(egui::Slider::new(&mut sm.high, 0.0..=1.0).text("High")).on_hover_text("Matte values above this select fully");
    if sm.high < sm.low {
        sm.high = sm.low;
    }
}

fn qualifier_ui(ui: &mut egui::Ui, q: &mut Qualifier, pick: &mut Pick, index: usize) {
    let armed = *pick == Pick::Qualifier(index);
    if ui.selectable_label(armed, "🖊 Eyedropper").on_hover_text("Click the viewer to key that colour; shift-click to widen").clicked() {
        *pick = if armed { Pick::None } else { Pick::Qualifier(index) };
    }
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.checkbox(&mut q.hue_enabled, "Hue");
            slider(ui, &mut q.hue_center, 0.0..=1.0, "centre", 0.0);
            slider(ui, &mut q.hue_width, 0.0..=0.5, "width", 0.05);
            slider(ui, &mut q.hue_softness, 0.0..=0.3, "soft", 0.05);
        });
        ui.vertical(|ui| {
            ui.checkbox(&mut q.sat_enabled, "Saturation");
            slider(ui, &mut q.sat_low, 0.0..=1.0, "low", 0.02);
            slider(ui, &mut q.sat_high, 0.0..=2.0, "high", 2.0);
            slider(ui, &mut q.sat_softness, 0.0..=0.3, "soft", 0.02);
        });
        ui.vertical(|ui| {
            ui.checkbox(&mut q.luma_enabled, "Luma");
            slider(ui, &mut q.luma_low, -0.1..=1.5, "low", 0.0);
            slider(ui, &mut q.luma_high, -0.1..=1.5, "high", 1.5);
            slider(ui, &mut q.luma_softness, 0.0..=0.3, "soft", 0.05);
        });
        ui.vertical(|ui| {
            ui.label("Matte");
            slider(ui, &mut q.clean_black, 0.0..=0.5, "clean black", 0.0);
            slider(ui, &mut q.clean_white, 0.0..=0.5, "clean white", 0.0);
            slider(ui, &mut q.denoise, 0.0..=20.0, "denoise", 0.0);
        });
    });
}

fn window_ui(ui: &mut egui::Ui, w: &mut Window) {
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            match &mut w.shape {
                Shape::Circle { center, size, rotation } => {
                    slider(ui, &mut center[0], 0.0..=1.0, "x", 0.5);
                    slider(ui, &mut center[1], 0.0..=1.0, "y", 0.5);
                    slider(ui, &mut size[0], 0.01..=1.0, "width", 0.25);
                    slider(ui, &mut size[1], 0.01..=1.0, "height", 0.25);
                    slider(ui, rotation, -180.0..=180.0, "rotation", 0.0);
                }
                Shape::Linear { center, size, rotation, roundness } => {
                    slider(ui, &mut center[0], 0.0..=1.0, "x", 0.5);
                    slider(ui, &mut center[1], 0.0..=1.0, "y", 0.5);
                    slider(ui, &mut size[0], 0.01..=1.0, "width", 0.3);
                    slider(ui, &mut size[1], 0.01..=1.0, "height", 0.2);
                    slider(ui, rotation, -180.0..=180.0, "rotation", 0.0);
                    slider(ui, roundness, 0.0..=1.0, "roundness", 0.0);
                }
                Shape::Polygon { points } => {
                    ui.label(format!("{} points: drag them in the viewer", points.len()));
                    ui.horizontal(|ui| {
                        if points.len() < Shape::MAX_POINTS && ui.small_button("+ point").clicked() {
                            let (a, b) = (points[points.len() - 1], points[0]);
                            points.push([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]);
                        }
                        if points.len() > 3 && ui.small_button("− point").clicked() {
                            points.pop();
                        }
                    });
                }
                Shape::Gradient { center, rotation } => {
                    slider(ui, &mut center[0], 0.0..=1.0, "x", 0.5);
                    slider(ui, &mut center[1], 0.0..=1.0, "y", 0.5);
                    slider(ui, rotation, -180.0..=180.0, "rotation", 0.0);
                }
            }
        });
        ui.vertical(|ui| {
            slider(ui, &mut w.feather_inside, 0.0..=0.5, "feather in", 0.0);
            slider(ui, &mut w.feather_outside, 0.0..=0.5, "feather out", 0.05);
        });
    });
}

/// Set a qualifier from colours sampled at the layer input. `widen` extends
/// the current ranges instead of replacing them.
pub fn key_from_samples(q: &mut Qualifier, samples: &[Rgb], widen: bool) {
    if samples.is_empty() {
        return;
    }
    let w = gamut::ap1_luma();
    let mut hues = Vec::new();
    let (mut smin, mut smax, mut lmin, mut lmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for x in samples {
        let (a, b) = opponent(*x);
        hues.push(hue_of(a, b));
        let s = (a * a + b * b).sqrt();
        let l = dot(*x, w);
        smin = smin.min(s);
        smax = smax.max(s);
        lmin = lmin.min(l);
        lmax = lmax.max(l);
    }
    // Circular mean of the hues and the widest deviation from it.
    let (sx, sy) = hues.iter().fold((0.0f32, 0.0f32), |(x, y), h| (x + (h * std::f32::consts::TAU).cos(), y + (h * std::f32::consts::TAU).sin()));
    let mut centre = sy.atan2(sx) / std::f32::consts::TAU;
    if centre < 0.0 {
        centre += 1.0;
    }
    let dist = |h: f32, c: f32| {
        let d = (h - c + 0.5).rem_euclid(1.0) - 0.5;
        d.abs()
    };
    let mut width = hues.iter().map(|h| dist(*h, centre)).fold(0.0f32, f32::max) + 0.01;
    if widen && q.hue_enabled {
        // Merge the old range [c - w, c + w] with the new one.
        let lo_old = q.hue_center - q.hue_width;
        let hi_old = q.hue_center + q.hue_width;
        let d = (centre - q.hue_center + 0.5).rem_euclid(1.0) - 0.5;
        let (lo_new, hi_new) = (q.hue_center + d - width, q.hue_center + d + width);
        let (lo, hi) = (lo_old.min(lo_new), hi_old.max(hi_new));
        centre = ((lo + hi) / 2.0).rem_euclid(1.0);
        width = (hi - lo) / 2.0;
        smin = smin.min(q.sat_low);
        smax = smax.max(q.sat_high);
        lmin = lmin.min(q.luma_low);
        lmax = lmax.max(q.luma_high);
    } else {
        smin -= 0.02;
        smax += 0.02;
        lmin -= 0.03;
        lmax += 0.03;
    }
    q.hue_center = centre;
    q.hue_width = width.min(0.5);
    q.sat_low = smin.max(0.0);
    q.sat_high = smax;
    q.luma_low = lmin;
    q.luma_high = lmax;
    q.hue_enabled = true;
    q.sat_enabled = true;
    q.luma_enabled = true;
}

/// Draw the selected layer's windows on the viewer and let the pointer move
/// them. `rect` is the image on screen; `aspect` its width / height. Returns
/// true while a handle is being dragged (so the viewer does not pan).
pub fn window_overlay(ui: &mut egui::Ui, resp: &egui::Response, rect: Rect, mask: &mut Mask) -> bool {
    let painter = ui.painter_at(rect.expand(400.0));
    let to_screen = |p: [f32; 2]| Pos2::new(rect.left() + p[0] * rect.width(), rect.top() + p[1] * rect.height());
    let to_image = |p: Pos2| [(p.x - rect.left()) / rect.width(), (p.y - rect.top()) / rect.height()];
    // Lengths are in height units: one unit is rect.height() on screen.
    let hpx = rect.height();
    let stroke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 220, 120, 220));
    let soft = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 220, 120, 110));
    let drag_id = resp.id.with("window handle");
    let mut active: Option<(usize, usize)> = ui.data(|d| d.get_temp(drag_id));
    let pointer = resp.interact_pointer_pos().or(resp.hover_pos());
    let mut handles: Vec<(usize, usize, Pos2)> = Vec::new();
    for (ci, c) in mask.components.iter().enumerate() {
        let MaskSource::Window(w) = &c.source else { continue };
        if !c.enabled {
            continue;
        }
        let ellipse = |center: [f32; 2], r: [f32; 2], rot: f32, grow: f32| -> Vec<Pos2> {
            let (s, co) = rot.to_radians().sin_cos();
            let cpx = to_screen(center);
            (0..=64)
                .map(|i| {
                    let t = i as f32 / 64.0 * std::f32::consts::TAU;
                    let (x, y) = ((r[0] + grow) * t.cos() * hpx, (r[1] + grow) * t.sin() * hpx);
                    Pos2::new(cpx.x + x * co - y * s, cpx.y + x * s + y * co)
                })
                .collect()
        };
        match &w.shape {
            Shape::Circle { center, size, rotation } => {
                painter.add(egui::Shape::line(ellipse(*center, *size, *rotation, 0.0), stroke));
                if w.feather_outside > 0.0 {
                    painter.add(egui::Shape::dashed_line(&ellipse(*center, *size, *rotation, w.feather_outside), soft, 4.0, 4.0));
                }
                if w.feather_inside > 0.0 {
                    painter.add(egui::Shape::dashed_line(&ellipse(*center, *size, *rotation, -w.feather_inside.min(size[0].min(size[1]))), soft, 4.0, 4.0));
                }
                handles.push((ci, 0, to_screen(*center)));
            }
            Shape::Linear { center, size, rotation, .. } => {
                let (s, co) = rotation.to_radians().sin_cos();
                let cpx = to_screen(*center);
                let corner = |gx: f32, gy: f32, grow: f32| {
                    let (x, y) = (gx * (size[0] + grow) * hpx, gy * (size[1] + grow) * hpx);
                    Pos2::new(cpx.x + x * co - y * s, cpx.y + x * s + y * co)
                };
                let quad = |grow: f32| vec![corner(-1.0, -1.0, grow), corner(1.0, -1.0, grow), corner(1.0, 1.0, grow), corner(-1.0, 1.0, grow), corner(-1.0, -1.0, grow)];
                painter.add(egui::Shape::line(quad(0.0), stroke));
                if w.feather_outside > 0.0 {
                    painter.add(egui::Shape::dashed_line(&quad(w.feather_outside), soft, 4.0, 4.0));
                }
                handles.push((ci, 0, cpx));
            }
            Shape::Polygon { points } => {
                let mut pts: Vec<Pos2> = points.iter().map(|p| to_screen(*p)).collect();
                if let Some(f) = pts.first().copied() {
                    pts.push(f);
                }
                painter.add(egui::Shape::line(pts, stroke));
                for (pi, p) in points.iter().enumerate() {
                    handles.push((ci, pi + 1, to_screen(*p)));
                }
            }
            Shape::Gradient { center, rotation } => {
                let cpx = to_screen(*center);
                let (s, co) = rotation.to_radians().sin_cos();
                let dir = Vec2::new(s, -co);
                let along = Vec2::new(-dir.y, dir.x) * rect.width().max(rect.height());
                painter.line_segment([cpx - along, cpx + along], stroke);
                painter.arrow(cpx, dir * 40.0, stroke);
                let f = w.feather_outside * hpx;
                if f > 0.0 {
                    painter.line_segment([cpx - dir * f - along, cpx - dir * f + along], soft);
                }
                handles.push((ci, 0, cpx));
            }
        }
    }
    for (_, _, p) in &handles {
        painter.circle(*p, 4.0, Color32::from_rgba_unmultiplied(255, 220, 120, 200), Stroke::new(1.0, Color32::BLACK));
    }
    if resp.drag_started() {
        active = pointer.and_then(|p| handles.iter().filter(|h| h.2.distance(p) < 10.0).min_by(|a, b| a.2.distance(p).total_cmp(&b.2.distance(p))).map(|h| (h.0, h.1)));
        ui.data_mut(|d| d.insert_temp(drag_id, active));
    }
    let dragging = resp.dragged() && active.is_some();
    if let (true, Some((ci, hi)), Some(p)) = (dragging, active, pointer) {
        let ip = to_image(p);
        if let Some(MaskSource::Window(w)) = mask.components.get_mut(ci).map(|c| &mut c.source) {
            match (&mut w.shape, hi) {
                (Shape::Polygon { points }, i) if i > 0 => {
                    if let Some(pt) = points.get_mut(i - 1) {
                        *pt = ip;
                    }
                }
                (Shape::Circle { center, .. } | Shape::Linear { center, .. } | Shape::Gradient { center, .. }, 0) => *center = ip,
                _ => {}
            }
        }
    }
    if resp.drag_stopped() {
        ui.data_mut(|d| d.insert_temp::<Option<(usize, usize)>>(drag_id, None));
    }
    dragging
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_core::mask::PreparedQualifier;

    #[test]
    fn eyedropper_keys_the_samples_and_not_far_colours() {
        let skin = [[0.55, 0.42, 0.36], [0.57, 0.44, 0.37], [0.53, 0.41, 0.35]];
        let mut q = Qualifier::default();
        key_from_samples(&mut q, &skin, false);
        let p = PreparedQualifier::new(&q);
        for s in skin {
            assert!(p.clean(p.key(s)) > 0.99, "{s:?}");
        }
        assert_eq!(p.key([0.3, 0.45, 0.55]), 0.0); // sky
        // Widening keeps the old samples and adds the new.
        key_from_samples(&mut q, &[[0.6, 0.38, 0.3]], true);
        let p = PreparedQualifier::new(&q);
        assert!(p.key(skin[0]) > 0.99 && p.key([0.6, 0.38, 0.3]) > 0.99);
    }

    /// v0.2 acceptance: the qualifier keys skin with no chatter over 100
    /// frames. A still subject (shaded skin, a red object near skin in hue, a
    /// cool grey wall) under fresh sensor noise every frame,
    /// through H.264. The key comes from eyedropper clicks on frame 0, plus
    /// denoise and a little clean black/white, as a colourist would set them.
    #[test]
    fn qualifier_keys_skin_without_chatter() {
        use facet_colour::{InputTransform, OutputTransform, Pipeline};
        use facet_core::mask::PreparedMask;
        use facet_core::pyramid::PixelEnv;
        use facet_io::decode::VideoDecoder;
        use facet_io::encode::{ExportCodec, ExportSettings, OutputTag, VideoEncoder};
        let (w, h, n) = (640u32, 360u32, 100u32);
        let face = |x: f32, y: f32| ((x - 300.0) / 110.0).powi(2) + ((y - 180.0) / 140.0).powi(2);
        // Clean picture (Rec.709 signal).
        let clean: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let wall = [0.36 + 0.08 * y / h as f32, 0.40 + 0.08 * y / h as f32, 0.45];
                let red = ((x - 520.0) / 50.0).powi(2) + ((y - 120.0) / 50.0).powi(2) < 1.0;
                if face(x, y) < 1.0 {
                    // Lit from the left: light to darker skin across the face.
                    let t = ((x - 190.0) / 220.0).clamp(0.0, 1.0);
                    let lit = [0.82, 0.62, 0.52];
                    let shade = [0.50, 0.34, 0.27];
                    std::array::from_fn(|c| lit[c] + (shade[c] - lit[c]) * t + 0.01 * ((x * 0.3).sin() * (y * 0.27).cos()))
                } else if red {
                    [0.72, 0.16, 0.13]
                } else {
                    wall
                }
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("facet_skin_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("skin.mp4");
        let mut enc = VideoEncoder::create(&path, ExportSettings { codec: ExportCodec::H264, width: w, height: h, fps_num: 24, fps_den: 1, tag: OutputTag::Rec709 }).unwrap();
        let mut seed = 12345u64;
        let mut gauss = move || {
            let mut u = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
            };
            let (a, b) = (u(), u());
            ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
        };
        for _ in 0..n {
            // Sensor noise, sigma 1.5% of full scale per channel.
            let d: Vec<f32> = clean.iter().flat_map(|p| [p[0] + 0.015 * gauss(), p[1] + 0.015 * gauss(), p[2] + 0.015 * gauss(), 1.0]).collect();
            enc.write(&d).unwrap();
        }
        enc.finish().unwrap();
        let mut dec = VideoDecoder::open(&path).unwrap();
        let frames: Vec<_> = std::iter::from_fn(|| dec.next_frame().unwrap().map(|f| f.1)).collect();
        assert_eq!(frames.len(), n as usize);
        let input = InputTransform::Rec709.prepare();
        // Eyedropper: a click on the lit cheek, shift-clicks on the shaded side and the middle.
        let mut q = Qualifier::default();
        for (i, (cx, cy)) in [(230u32, 170u32), (380, 200), (300, 120), (300, 260)].into_iter().enumerate() {
            let samples: Vec<Rgb> = (0..9).map(|k| input.apply(frames[0].signal_at(cx + k % 3 - 1, cy + k / 3 - 1))).collect();
            key_from_samples(&mut q, &samples, i > 0);
        }
        q.denoise = 12.0;
        q.clean_black = 0.05;
        q.clean_white = 0.05;
        let mask = Mask { components: vec![MaskComponent { source: MaskSource::Qualifier(q), ..Default::default() }], ..Default::default() };
        // A typical skin correction: a little brighter and warmer.
        let layer_ops = || vec![Operation::Primaries(Primaries { exposure: 0.5, saturation: 1.1, ..Default::default() })];
        let layer = Layer { mask: mask.clone(), operations: layer_ops(), ..Default::default() };
        let pipe = Pipeline::with_input(input.clone(), &Grade { layers: vec![layer] }, OutputTransform::Rec709);
        let prepared = PreparedMask::new(&mask).unwrap();
        let mattes: Vec<Vec<f32>> = frames
            .iter()
            .map(|f| {
                let pyr = pipe.pyramid(f);
                (0..w * h)
                    .map(|i| {
                        let (x, y) = (i % w, i / w);
                        let src = pipe.input.apply(f.signal_at(x, y));
                        let env = PixelEnv { mattes: None, x, y, width: w, height: h, frame: 0, src, pyramid: pyr.as_ref() };
                        prepared.value(src, [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32], w as f32 / h as f32, &env)
                    })
                    .collect()
            })
            .collect();
        // The grade fully on and fully off, per pixel and frame (ACEScct).
        let on = Pipeline::with_input(input.clone(), &Grade { layers: vec![Layer { operations: layer_ops(), ..Default::default() }] }, OutputTransform::Rec709);
        let out = |f: &facet_core::frame::Frame, i: u32, m: f32| {
            let src = pipe.input.apply(f.signal_at(i % w, i / w));
            let g = on.grade.apply(src);
            pipe.output.apply(std::array::from_fn(|c| src[c] + (g[c] - src[c]) * m))
        };
        let fringe = |x: f32, y: f32| (40.0..60.0).contains(&(x - 520.0).hypot(y - 120.0));
        let (mut interior_min, mut outside_max) = (1.0f32, 0.0f32);
        let (mut edge_sd, mut flicker) = (Vec::new(), Vec::new());
        for i in 0..w * h {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let v: Vec<f32> = mattes.iter().map(|m| m[i as usize]).collect();
            let (lo, hi) = v.iter().fold((1.0f32, 0.0f32), |a, &m| (a.0.min(m), a.1.max(m)));
            let f = face(x, y);
            if f < 0.8 {
                interior_min = interior_min.min(lo);
            } else if f > 1.3 && !fringe(x, y) {
                // (Where the red object blends into the wall the mix is skin
                // coloured: any HSL key takes it, in every frame.)
                outside_max = outside_max.max(hi);
            }
            if hi - lo < 1e-6 {
                continue;
            }
            let mean = v.iter().sum::<f32>() / n as f32;
            edge_sd.push((v.iter().map(|m| (m - mean).powi(2)).sum::<f32>() / n as f32).sqrt());
            // What the matte's movement does to the picture: the output with
            // each frame's matte against the output with this pixel's mean matte.
            let d: Vec<f32> = frames.iter().zip(&v).map(|(fr, &m)| {
                let (a, b) = (out(fr, i, m), out(fr, i, mean));
                (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
            }).collect();
            flicker.push((d.iter().map(|e| e * e).sum::<f32>() / n as f32).sqrt());
        }
        edge_sd.sort_by(f32::total_cmp);
        flicker.sort_by(f32::total_cmp);
        let pct = |v: &[f32], p: usize| v[(v.len() * p / 1000).min(v.len() - 1)];
        println!(
            "skin key over {n} frames: interior min {interior_min:.3}, outside max {outside_max:.3}; {} pixels move: matte sd 99% {:.3} max {:.3}; output flicker from the matte 99.9% {:.4} max {:.4} (source noise 0.015)",
            edge_sd.len(),
            pct(&edge_sd, 990),
            edge_sd.last().unwrap(),
            pct(&flicker, 999),
            flicker.last().unwrap()
        );
        // No holes in the skin, no speckle outside: everything away from the
        // edges is still.
        assert!(interior_min > 0.95, "holes in the skin: {interior_min}");
        assert!(outside_max < 0.05, "keyed outside the skin: {outside_max}");
        // Only edge pixels move, and too little to see: noise adds in
        // quadrature, and the matte's flicker raises no pixel's temporal noise
        // by more than 15% over the source's own.
        assert!(edge_sd.len() < (w * h / 10) as usize);
        assert!(pct(&edge_sd, 990) < 0.1, "edge matte sd {}", pct(&edge_sd, 990));
        let worst = *flicker.last().unwrap();
        let raise = (1.0 + (worst / 0.015).powi(2)).sqrt() - 1.0;
        println!("worst pixel's temporal noise raised by {:.1}%", raise * 100.0);
        assert!(raise < 0.15, "output flicker {worst}: noise raised by {raise}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}