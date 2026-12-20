//! A node view of the grade. It is the same data model as the layer list,
//! not a second one: the stack of layers reads as a chain of nodes from the
//! source to the output. Each layer's mask feeds its node as a key input.
//! Selecting, reordering, enabling, adding and deleting nodes edit the
//! layers themselves, so the two views always agree.

use eframe::egui;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use facet_core::grade::{Grade, Layer, MaskSource};

pub const NODE_W: f32 = 150.0;
const GAP: f32 = 46.0;
const IO_W: f32 = 64.0;
const MARGIN: f32 = 16.0;

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Select(u64),
    Toggle(u64),
    /// Move the layer at `from` to index `to`.
    Move {
        from: usize,
        to: usize,
    },
    Delete(u64),
    /// Add a layer after this one (None: at the end).
    AddAfter(Option<u64>),
}

#[derive(Default)]
pub struct NodeView {
    /// The node being dragged (layer index) and its horizontal offset.
    drag: Option<(usize, f32)>,
}

/// The left edge of layer node `i`, after the input node.
pub fn node_x(i: usize) -> f32 {
    MARGIN + IO_W + GAP + i as f32 * (NODE_W + GAP)
}

/// Where a node dragged from `from` and dropped with its left edge at `x`
/// lands among `n` nodes: the index after every other node whose centre
/// it passed.
pub fn drop_index(n: usize, from: usize, x: f32) -> usize {
    let centre = x + NODE_W / 2.0;
    (0..n).filter(|&j| j != from).filter(|&j| node_x(j) + NODE_W / 2.0 < centre).count()
}

/// What a layer's mask is made of, for its key node ("" without a mask).
pub fn mask_label(l: &Layer) -> String {
    if !l.mask.is_active() {
        return String::new();
    }
    let parts: Vec<String> = l
        .mask
        .components
        .iter()
        .filter(|c| c.enabled)
        .map(|c| match &c.source {
            MaskSource::Qualifier(_) => "Qualifier".to_string(),
            MaskSource::Window(w) => match w.shape {
                facet_core::grade::Shape::Circle { .. } => "Circle".into(),
                facet_core::grade::Shape::Linear { .. } => "Rectangle".into(),
                facet_core::grade::Shape::Polygon { .. } => "Polygon".into(),
                facet_core::grade::Shape::Gradient { .. } => "Gradient".into(),
            },
            MaskSource::Smart(s) => s.kind.label().to_string(),
        })
        .collect();
    parts.join(" + ")
}

impl NodeView {
    /// Draw the grade's nodes; returns what the user did.
    pub fn ui(&mut self, ui: &mut egui::Ui, grade: &Grade, selected: Option<u64>) -> Option<Action> {
        let mut action = None;
        let n = grade.layers.len();
        let height = ui.available_height().max(150.0);
        egui::ScrollArea::horizontal().id_salt("node_view").show(ui, |ui| {
            let width = node_x(n) + IO_W + MARGIN;
            let (rect, bg) = ui.allocate_exact_size(Vec2::new(width.max(ui.available_width()), height), Sense::click());
            let p = ui.painter_at(rect);
            let o = rect.min.to_vec2();
            let mid = rect.top() + 18.0 + 40.0;
            let text = ui.visuals().text_color();
            let weak = ui.visuals().weak_text_color();
            let wire = Stroke::new(2.0, Color32::from_gray(150));

            // Node rectangles (the dragged one follows the pointer).
            let node_rect = |i: usize, dx: f32, ops: usize| Rect::from_min_size(Pos2::new(node_x(i) + dx, 18.0) + o, Vec2::new(NODE_W, 44.0 + 14.0 * ops.max(1) as f32));
            let rects: Vec<Rect> = grade.layers.iter().enumerate().map(|(i, l)| node_rect(i, self.drag.filter(|d| d.0 == i).map_or(0.0, |d| d.1), l.operations.len())).collect();
            let input = Rect::from_center_size(Pos2::new(rect.left() + MARGIN + IO_W / 2.0, mid), Vec2::new(IO_W, 30.0));
            let output = Rect::from_center_size(Pos2::new(rect.left() + node_x(n) + IO_W / 2.0, mid), Vec2::new(IO_W, 30.0));

            // Wires along the chain, in data order.
            let mut ports: Vec<(Pos2, Pos2)> = vec![(input.right_center(), input.right_center())];
            ports.extend(rects.iter().map(|r| (Pos2::new(r.left(), mid), Pos2::new(r.right(), mid))));
            ports.push((output.left_center(), output.left_center()));
            for w in ports.windows(2) {
                bezier(&p, w[0].1, w[1].0, wire);
            }
            for (r, label) in [(input, "Source"), (output, "Output")] {
                p.rect(r, 15.0, ui.visuals().widgets.inactive.bg_fill, Stroke::new(1.0, Color32::from_gray(90)), egui::StrokeKind::Inside);
                p.text(r.center(), egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(12.0), text);
            }

            for (i, (layer, r)) in grade.layers.iter().zip(&rects).enumerate() {
                let id = ui.scope_id().with(("node", layer.id));
                let resp = ui.interact(*r, id, Sense::click_and_drag());
                let is_sel = selected == Some(layer.id);
                let fill = if layer.enabled { ui.visuals().widgets.inactive.bg_fill } else { ui.visuals().extreme_bg_color };
                let border = if is_sel { Stroke::new(2.0, ui.visuals().selection.stroke.color) } else { Stroke::new(1.0, Color32::from_gray(90)) };
                p.rect(*r, 6.0, fill, border, egui::StrokeKind::Inside);
                // Header: index, name, and the on/off dot.
                let dot = Rect::from_center_size(r.right_top() + Vec2::new(-14.0, 13.0), Vec2::splat(12.0));
                p.circle(dot.center(), 5.0, if layer.enabled { Color32::from_rgb(90, 200, 120) } else { Color32::from_gray(70) }, Stroke::NONE);
                p.text(r.left_top() + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, format!("{:02} {}", i + 1, layer.name), egui::FontId::proportional(12.5), if layer.enabled { text } else { weak });
                let mut y = r.top() + 26.0;
                if layer.operations.is_empty() {
                    p.text(Pos2::new(r.left() + 10.0, y), egui::Align2::LEFT_TOP, "empty", egui::FontId::proportional(11.0), weak);
                }
                for op in &layer.operations {
                    p.text(Pos2::new(r.left() + 10.0, y), egui::Align2::LEFT_TOP, op.name(), egui::FontId::proportional(11.0), weak);
                    y += 14.0;
                }
                // Opacity and a blend other than Normal, bottom right.
                let mix = match (layer.opacity < 1.0, layer.blend != facet_core::grade::BlendMode::Normal) {
                    (true, true) => format!("{} {:.0}%", layer.blend.label(), layer.opacity * 100.0),
                    (true, false) => format!("{:.0}%", layer.opacity * 100.0),
                    (false, true) => layer.blend.label().to_string(),
                    (false, false) => String::new(),
                };
                if !mix.is_empty() {
                    p.text(r.right_bottom() + Vec2::new(-8.0, -6.0), egui::Align2::RIGHT_BOTTOM, mix, egui::FontId::proportional(10.5), weak);
                }
                // The mask, as a key input from below.
                let mask = mask_label(layer);
                if !mask.is_empty() {
                    let k = Rect::from_center_size(Pos2::new(r.center().x, r.bottom() + 40.0), Vec2::new(NODE_W - 30.0, 22.0));
                    p.add(egui::Shape::dashed_line(&[k.center_top(), r.center_bottom()], Stroke::new(1.5, Color32::from_rgb(200, 170, 90)), 4.0, 3.0));
                    p.rect(k, 11.0, ui.visuals().extreme_bg_color, Stroke::new(1.0, Color32::from_rgb(200, 170, 90)), egui::StrokeKind::Inside);
                    p.text(k.center(), egui::Align2::CENTER_CENTER, format!("{}{mask}", if layer.mask.invert { "not " } else { "" }), egui::FontId::proportional(10.5), text);
                }

                if resp.clicked() {
                    let on_dot = resp.interact_pointer_pos().is_some_and(|q| dot.expand(4.0).contains(q));
                    action = Some(if on_dot { Action::Toggle(layer.id) } else { Action::Select(layer.id) });
                }
                if resp.double_clicked() {
                    action = Some(Action::Toggle(layer.id));
                }
                if resp.drag_started() {
                    self.drag = Some((i, 0.0));
                    action = Some(Action::Select(layer.id));
                }
                if resp.dragged() {
                    if let Some(d) = &mut self.drag {
                        d.1 += resp.drag_delta().x;
                    }
                }
                if resp.drag_stopped() {
                    if let Some((from, dx)) = self.drag.take() {
                        let to = drop_index(n, from, node_x(from) + dx);
                        if to != from {
                            action = Some(Action::Move { from, to });
                        }
                    }
                }
                resp.on_hover_text("Click to select, drag to reorder, double-click or the dot to turn on and off").context_menu(|ui| {
                    if ui.button(if layer.enabled { "Turn off" } else { "Turn on" }).clicked() {
                        action = Some(Action::Toggle(layer.id));
                        ui.close();
                    }
                    if ui.button("Add node after").clicked() {
                        action = Some(Action::AddAfter(Some(layer.id)));
                        ui.close();
                    }
                    if ui.button("Delete node").clicked() {
                        action = Some(Action::Delete(layer.id));
                        ui.close();
                    }
                });
            }
            // Where a dragged node would land.
            if let Some((from, dx)) = self.drag {
                let to = drop_index(n, from, node_x(from) + dx);
                if to != from {
                    let x = if to > from { node_x(to) + NODE_W + GAP / 2.0 } else { node_x(to) - GAP / 2.0 };
                    p.line_segment([Pos2::new(rect.left() + x, rect.top() + 10.0), Pos2::new(rect.left() + x, mid + 40.0)], Stroke::new(2.0, ui.visuals().selection.stroke.color));
                }
            }
            bg.context_menu(|ui| {
                if ui.button("Add node").clicked() {
                    action = Some(Action::AddAfter(None));
                    ui.close();
                }
            });
        });
        action
    }
}

fn bezier(p: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke) {
    let k = ((b.x - a.x) / 2.0).max(20.0);
    let shape = egui::epaint::CubicBezierShape::from_points_stroke([a, a + Vec2::new(k, 0.0), b - Vec2::new(k, 0.0), b], false, Color32::TRANSPARENT, stroke);
    p.add(shape);
}

/// Apply a node view action to the grade (`new_id` for an added layer).
/// Returns the layer to select afterwards, if it changes.
pub fn apply(grade: &mut Grade, action: &Action, new_id: impl FnOnce() -> u64) -> Option<u64> {
    let index = |id: u64| grade.layers.iter().position(|l| l.id == id);
    match *action {
        Action::Select(id) => Some(id),
        Action::Toggle(id) => {
            let i = index(id)?;
            grade.layers[i].enabled = !grade.layers[i].enabled;
            None
        }
        Action::Move { from, to } => {
            if from < grade.layers.len() && to < grade.layers.len() {
                let l = grade.layers.remove(from);
                grade.layers.insert(to, l);
            }
            None
        }
        Action::Delete(id) => {
            let i = index(id)?;
            grade.layers.remove(i);
            grade.layers.get(i.min(grade.layers.len().saturating_sub(1))).map(|l| l.id)
        }
        Action::AddAfter(after) => {
            let at = after.and_then(index).map_or(grade.layers.len(), |i| i + 1);
            let id = new_id();
            let layer = Layer { id, name: format!("Node {}", grade.layers.len() + 1), operations: vec![facet_core::grade::Operation::Primaries(Default::default())], ..Default::default() };
            grade.layers.insert(at, layer);
            Some(id)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grade(n: u64) -> Grade {
        Grade { layers: (1..=n).map(|id| Layer { id, name: format!("L{id}"), ..Default::default() }).collect() }
    }

    fn ids(g: &Grade) -> Vec<u64> {
        g.layers.iter().map(|l| l.id).collect()
    }

    #[test]
    fn dragging_reorders_by_centres_passed() {
        // Not moved far enough: stays.
        assert_eq!(drop_index(4, 1, node_x(1) + 20.0), 1);
        assert_eq!(drop_index(4, 1, node_x(1) - 20.0), 1);
        // Past the next node's centre, then to the end, then to the start.
        assert_eq!(drop_index(4, 1, node_x(2) + 1.0), 2);
        assert_eq!(drop_index(4, 1, node_x(3) + 500.0), 3);
        assert_eq!(drop_index(4, 2, -500.0), 0);
    }

    #[test]
    fn actions_edit_the_layers() {
        let mut g = grade(4);
        assert_eq!(apply(&mut g, &Action::Move { from: 0, to: 2 }, || 0), None);
        assert_eq!(ids(&g), [2, 3, 1, 4]);
        apply(&mut g, &Action::Move { from: 3, to: 0 }, || 0);
        assert_eq!(ids(&g), [4, 2, 3, 1]);
        apply(&mut g, &Action::Toggle(3), || 0);
        assert!(!g.layers[2].enabled);
        assert_eq!(apply(&mut g, &Action::AddAfter(Some(2)), || 9), Some(9));
        assert_eq!(ids(&g), [4, 2, 9, 3, 1]);
        assert_eq!(apply(&mut g, &Action::AddAfter(None), || 10), Some(10));
        assert_eq!(ids(&g), [4, 2, 9, 3, 1, 10]);
        // Deleting selects the node that took its place (or the new last).
        assert_eq!(apply(&mut g, &Action::Delete(9), || 0), Some(3));
        assert_eq!(apply(&mut g, &Action::Delete(10), || 0), Some(1));
        assert_eq!(apply(&mut g, &Action::Delete(77), || 0), None);
        assert_eq!(ids(&g), [4, 2, 3, 1]);
    }

    #[test]
    fn masks_are_labelled() {
        use facet_core::grade::{Mask, MaskComponent, SmartMask, Window};
        let mut l = Layer::default();
        assert_eq!(mask_label(&l), "");
        l.mask = Mask {
            enabled: true,
            components: vec![
                MaskComponent { source: MaskSource::Window(Window::default()), ..Default::default() },
                MaskComponent { source: MaskSource::Smart(SmartMask { kind: facet_core::matte::SmartKind::Sky, ..Default::default() }), ..Default::default() },
            ],
            ..Default::default()
        };
        assert_eq!(mask_label(&l), "Circle + Sky");
    }
}
