//! Folder browser: thumbnails of a folder's photos and clips, with star
//! ratings and pick/reject flags kept in XMP sidecars (no catalog).

use crate::clip_strip::{Decode, Thumbnails, THUMB_WIDTH};
use eframe::egui::{self, Color32, Rect, Sense, Vec2};
use facet_colour::{InputTransform, OutputTransform};
use facet_core::Grade;
use facet_image::sidecar::{self, Flag, Rating};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlagFilter {
    #[default]
    All,
    Picks,
    NotRejected,
    Rejects,
}

pub struct Entry {
    pub path: PathBuf,
    pub rating: Rating,
    pub video: bool,
    id: u64,
}

pub enum Action {
    Import(Vec<PathBuf>),
}

#[derive(Default)]
pub struct Browser {
    pub open: bool,
    pub folder: Option<PathBuf>,
    pub entries: Vec<Entry>,
    selected: BTreeSet<usize>,
    anchor: Option<usize>,
    pub min_stars: u8,
    pub flags: FlagFilter,
    thumbs: Thumbnails,
    pub message: Option<String>,
}

fn path_id(p: &Path) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    p.hash(&mut h);
    h.finish() | 1 << 63
}

/// Media files in `dir` (not recursive), by name.
pub fn scan(dir: &Path) -> Vec<Entry> {
    let mut v: Vec<Entry> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && !p.file_name().map(|n| n.to_string_lossy().starts_with('.')).unwrap_or(true))
        .filter_map(|p| {
            let ext = p.extension()?.to_str()?.to_ascii_lowercase();
            let video = facet_io::VIDEO_EXTENSIONS.contains(&ext.as_str());
            (video || facet_io::is_still(&p)).then(|| Entry { rating: sidecar::read_rating(&p).unwrap_or_default(), video, id: path_id(&p), path: p })
        })
        .collect();
    v.sort_by_key(|a| a.path.file_name().map(|n| n.to_string_lossy().to_lowercase()));
    v
}

impl Browser {
    pub fn set_folder(&mut self, dir: PathBuf) {
        self.thumbs.clear();
        self.entries = scan(&dir);
        self.folder = Some(dir);
        self.selected.clear();
        self.anchor = None;
    }

    fn visible(&self, e: &Entry) -> bool {
        let flag_ok = match self.flags {
            FlagFilter::All => true,
            FlagFilter::Picks => e.rating.flag == Flag::Pick,
            FlagFilter::NotRejected => e.rating.flag != Flag::Reject,
            FlagFilter::Rejects => e.rating.flag == Flag::Reject,
        };
        flag_ok && e.rating.stars >= self.min_stars
    }

    pub fn selected_paths(&self) -> Vec<PathBuf> {
        self.selected.iter().filter_map(|i| self.entries.get(*i)).filter(|e| self.visible(e)).map(|e| e.path.clone()).collect()
    }

    /// Apply `f` to the selection's ratings and write their sidecars.
    fn rate(&mut self, f: impl Fn(&mut Rating)) {
        let mut failed = Vec::new();
        for i in self.selected.clone() {
            let Some(e) = self.entries.get_mut(i) else { continue };
            let mut r = e.rating;
            f(&mut r);
            if r == e.rating {
                continue;
            }
            match sidecar::write_rating(&e.path, r) {
                Ok(()) => e.rating = r,
                Err(err) => failed.push(format!("{}: {err}", e.path.display())),
            }
        }
        self.message = (!failed.is_empty()).then(|| format!("Could not write sidecars: {}", failed.join("; ")));
    }

    fn keys(&mut self, ctx: &egui::Context, columns: usize, order: &[usize]) {
        if ctx.memory(|m| m.focused().is_some()) || self.selected.is_empty() {
            return;
        }
        let pressed = |k| ctx.input(|i| i.key_pressed(k));
        let stars = [egui::Key::Num0, egui::Key::Num1, egui::Key::Num2, egui::Key::Num3, egui::Key::Num4, egui::Key::Num5];
        for (n, k) in stars.iter().enumerate() {
            if pressed(*k) {
                self.rate(|r| {
                    r.stars = n as u8;
                    if r.flag == Flag::Reject && n > 0 {
                        r.flag = Flag::None;
                    }
                });
            }
        }
        if pressed(egui::Key::P) {
            self.rate(|r| r.flag = Flag::Pick);
        }
        if pressed(egui::Key::X) {
            self.rate(|r| *r = Rating { stars: 0, flag: Flag::Reject });
        }
        if pressed(egui::Key::U) {
            self.rate(|r| r.flag = Flag::None);
        }
        // Arrows move the selection through the visible grid.
        let step: isize = if pressed(egui::Key::ArrowRight) {
            1
        } else if pressed(egui::Key::ArrowLeft) {
            -1
        } else if pressed(egui::Key::ArrowDown) {
            columns as isize
        } else if pressed(egui::Key::ArrowUp) {
            -(columns as isize)
        } else {
            0
        };
        if step != 0 && !order.is_empty() {
            let at = self.anchor.and_then(|a| order.iter().position(|i| *i == a)).unwrap_or(0) as isize;
            let next = order[(at + step).clamp(0, order.len() as isize - 1) as usize];
            self.selected = [next].into();
            self.anchor = Some(next);
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<Action> {
        let mut action = None;
        ui.horizontal(|ui| {
            if ui.button("Choose folder…").clicked() {
                if let Some(d) = rfd::FileDialog::new().pick_folder() {
                    self.set_folder(d);
                }
            }
            if let Some(f) = &self.folder {
                ui.label(egui::RichText::new(f.display().to_string()).weak());
                if ui.small_button("⟳").on_hover_text("Rescan").clicked() {
                    let f = f.clone();
                    self.set_folder(f);
                }
            }
            ui.separator();
            egui::ComboBox::from_id_salt("stars").selected_text(if self.min_stars == 0 { "Any rating".to_string() } else { format!("{}+ stars", self.min_stars) }).show_ui(ui, |ui| {
                for n in 0..=5u8 {
                    ui.selectable_value(&mut self.min_stars, n, if n == 0 { "Any rating".to_string() } else { format!("{n}+ stars") });
                }
            });
            egui::ComboBox::from_id_salt("flags").selected_text(format!("{:?}", self.flags)).show_ui(ui, |ui| {
                for (f, name) in [(FlagFilter::All, "All"), (FlagFilter::Picks, "Picks"), (FlagFilter::NotRejected, "Not rejected"), (FlagFilter::Rejects, "Rejects")] {
                    ui.selectable_value(&mut self.flags, f, name);
                }
            });
            ui.separator();
            let n = self.selected_paths().len();
            if ui.add_enabled(n > 0, egui::Button::new(format!("Add {n} to project"))).clicked() {
                action = Some(Action::Import(self.selected_paths()));
            }
            ui.label(egui::RichText::new("0-5 stars  P pick  X reject  U unflag").small().weak());
        });
        if let Some(m) = &self.message {
            ui.colored_label(Color32::from_rgb(230, 150, 90), m);
        }
        ui.separator();
        let Some(_) = &self.folder else {
            ui.label("Choose a folder to browse its photos and clips. Ratings are saved in XMP sidecars next to each file.");
            return action;
        };
        let order: Vec<usize> = (0..self.entries.len()).filter(|i| self.visible(&self.entries[*i])).collect();
        if order.is_empty() {
            ui.label("Nothing here matches the filters.");
            return action;
        }
        let cell = Vec2::new(THUMB_WIDTH as f32 + 12.0, THUMB_WIDTH as f32 * 0.75 + 34.0);
        let columns = ((ui.available_width() / cell.x).floor() as usize).max(1);
        self.keys(ui.ctx(), columns, &order);
        let ctx = ui.ctx().clone();
        let mut clicked: Option<(usize, egui::Modifiers, bool)> = None;
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, cell.y, order.len().div_ceil(columns), |ui, rows| {
            for row in rows {
                ui.horizontal(|ui| {
                    for &i in order.iter().skip(row * columns).take(columns) {
                        let e = &self.entries[i];
                        // Thumbnails are requested only for rows on screen.
                        self.thumbs.request_with(e.id, e.path.clone(), 1, Decode::Preview);
                        let input = if e.video { InputTransform::Rec709 } else { InputTransform::Srgb }.prepare();
                        let tex = self.thumbs.texture(&ctx, e.id, &input, &Grade::default(), OutputTransform::Srgb, None, false);
                        let (rect, resp) = ui.allocate_exact_size(cell, Sense::click());
                        let selected = self.selected.contains(&i);
                        let p = ui.painter();
                        if selected {
                            p.rect_filled(rect, 4.0, Color32::from_rgb(45, 70, 105));
                        } else if resp.hovered() {
                            p.rect_filled(rect, 4.0, Color32::from_gray(38));
                        }
                        let img_area = Rect::from_min_size(rect.min + Vec2::splat(6.0), Vec2::new(THUMB_WIDTH as f32, THUMB_WIDTH as f32 * 0.75));
                        match tex.and_then(|t| ctx.tex_manager().read().meta(t).map(|m| (t, m.resolution))) {
                            Some((t, [w, h])) => {
                                let s = (img_area.width() / w as f32).min(img_area.height() / h as f32);
                                let r = Rect::from_center_size(img_area.center(), Vec2::new(w as f32 * s, h as f32 * s));
                                p.image(t, r, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                            }
                            None => {
                                p.rect_filled(img_area, 2.0, Color32::from_gray(22));
                                let text = if self.thumbs.failed(e.id) { "no preview" } else { "…" };
                                p.text(img_area.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(11.0), Color32::GRAY);
                            }
                        }
                        let name = e.path.file_name().unwrap_or_default().to_string_lossy();
                        let y = img_area.bottom() + 9.0;
                        p.text(egui::pos2(rect.left() + 6.0, y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(11.0), Color32::from_gray(210));
                        let stars: String = (0..5).map(|k| if k < e.rating.stars { '★' } else { '☆' }).collect();
                        let (flag, colour) = match e.rating.flag {
                            Flag::Pick => ("⚑", Color32::from_rgb(120, 200, 120)),
                            Flag::Reject => ("✖", Color32::from_rgb(230, 110, 90)),
                            Flag::None => ("", Color32::GRAY),
                        };
                        p.text(egui::pos2(rect.left() + 6.0, y + 14.0), egui::Align2::LEFT_CENTER, stars, egui::FontId::proportional(11.0), Color32::from_rgb(230, 190, 80));
                        p.text(egui::pos2(rect.right() - 8.0, y + 14.0), egui::Align2::RIGHT_CENTER, flag, egui::FontId::proportional(12.0), colour);
                        if e.video {
                            p.text(egui::pos2(img_area.right() - 4.0, img_area.top() + 4.0), egui::Align2::RIGHT_TOP, "▶", egui::FontId::proportional(11.0), Color32::WHITE);
                        }
                        if resp.clicked() || resp.double_clicked() {
                            clicked = Some((i, ui.input(|i| i.modifiers), resp.double_clicked()));
                        }
                    }
                });
            }
        });
        if let Some((i, m, double)) = clicked {
            if double {
                action = Some(Action::Import(vec![self.entries[i].path.clone()]));
            } else if m.shift {
                if let Some(a) = self.anchor.and_then(|a| order.iter().position(|x| *x == a)) {
                    let b = order.iter().position(|x| *x == i).unwrap_or(a);
                    let (lo, hi) = (a.min(b), a.max(b));
                    self.selected.extend(order[lo..=hi].iter().copied());
                }
            } else if m.command {
                if !self.selected.remove(&i) {
                    self.selected.insert(i);
                }
                self.anchor = Some(i);
            } else {
                self.selected = [i].into();
                self.anchor = Some(i);
            }
        }
        if self.thumbs.pending() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        action
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_finds_media_with_ratings() {
        let dir = std::env::temp_dir().join(format!("facet_browser_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["b.jpg", "a.CR3", "c.mov", "notes.txt", ".hidden.jpg", "a.xmp"] {
            std::fs::write(dir.join(f), b"").unwrap();
        }
        sidecar::write_rating(&dir.join("a.CR3"), Rating { stars: 3, flag: Flag::Pick }).unwrap();
        let e = scan(&dir);
        let names: Vec<String> = e.iter().map(|e| e.path.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["a.CR3", "b.jpg", "c.mov"]);
        assert_eq!(e[0].rating, Rating { stars: 3, flag: Flag::Pick });
        assert!(e[2].video && !e[1].video);
        let mut b = Browser { entries: e, ..Default::default() };
        b.min_stars = 2;
        assert_eq!(b.entries.iter().filter(|e| b.visible(e)).count(), 1);
        b.min_stars = 0;
        b.flags = FlagFilter::NotRejected;
        b.selected = [1].into();
        b.rate(|r| *r = Rating { stars: 0, flag: Flag::Reject });
        assert_eq!(sidecar::read_rating(&dir.join("b.jpg")).unwrap().flag, Flag::Reject);
        assert_eq!(b.entries.iter().filter(|e| b.visible(e)).count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
