//! Control panels in the app: generic MIDI controllers (bindings learnt
//! here) and Tangent panels through Tangent Hub. Their events go to the
//! selected layer's primaries and to the transport; see facet_panels.

use facet_panels::midi::{CcMode, Map, Source, Target, Translator};
use facet_panels::tangent::Tangent;
use facet_panels::{Button, Control, Event};
use std::path::PathBuf;

fn config_dir() -> PathBuf {
    crate::presets::dir().parent().map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

pub fn midi_map_path() -> PathBuf {
    config_dir().join("midi.json")
}

#[derive(Default)]
pub struct Panels {
    pub open: bool,
    #[cfg(feature = "midi")]
    midi: Option<facet_panels::midi::Input>,
    translator: Translator,
    loaded: bool,
    tangent: Option<Tangent>,
    pub status: String,
    /// The target being learnt in the window.
    learn_control: Option<Control>,
    learn_mode: CcMode,
}

impl Panels {
    fn load(&mut self) {
        if !self.loaded {
            self.translator = Translator::new(Map::load(&midi_map_path()));
            self.loaded = true;
        }
    }

    pub fn active(&self) -> bool {
        #[cfg(feature = "midi")]
        if self.midi.is_some() {
            return true;
        }
        self.tangent.is_some()
    }

    /// Events from every connected panel since the last call.
    pub fn poll(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        #[cfg(feature = "midi")]
        if let Some(m) = &self.midi {
            let learning = self.translator.learn.is_some();
            for msg in m.drain() {
                events.extend(self.translator.translate(msg));
            }
            if learning && self.translator.learn.is_none() {
                self.save_map();
                self.status = "Learnt".into();
            }
        }
        if let Some(t) = &self.tangent {
            events.extend(t.drain());
        }
        events
    }

    /// What the panels show: the selected layer's primaries.
    pub fn show(&self, p: &facet_core::grade::Primaries) {
        if let Some(t) = &self.tangent {
            t.set_values(p);
        }
    }

    fn save_map(&mut self) {
        if let Err(e) = self.translator.map.save(&midi_map_path()) {
            self.status = format!("Could not save MIDI bindings: {e}");
        }
    }

    pub fn window(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        if !self.open {
            return;
        }
        self.load();
        let mut open = true;
        egui::Window::new("Control panels").open(&mut open).default_width(420.0).show(ctx, |ui| {
            ui.heading("Tangent");
            ui.horizontal(|ui| {
                let mut on = self.tangent.is_some();
                if ui.checkbox(&mut on, "Use Tangent panels").changed() {
                    self.tangent = None;
                    if on {
                        let sys = config_dir().join("tangent");
                        match facet_panels::tangent::write_controls(&sys) {
                            Ok(_) => self.tangent = Some(Tangent::start(facet_panels::tangent::HUB_ADDR, "Facet", &sys, &sys.join("user"))),
                            Err(e) => self.status = format!("Could not write the Tangent controls file: {e}"),
                        }
                    }
                }
                if let Some(t) = &self.tangent {
                    ui.label(egui::RichText::new(t.status()).small());
                }
            });
            ui.label(egui::RichText::new("Needs Tangent Hub running. Assign Facet's controls to your panel in Tangent Mapper.").small().weak());
            ui.separator();
            ui.heading("MIDI");
            #[cfg(feature = "midi")]
            {
                ui.horizontal(|ui| {
                    let mut on = self.midi.is_some();
                    if ui.checkbox(&mut on, "Use MIDI controllers").changed() {
                        self.midi = None;
                        if on {
                            match facet_panels::midi::Input::connect_all() {
                                Ok(m) => {
                                    self.status = if m.ports.is_empty() { "No MIDI inputs found".into() } else { format!("Listening to {}", m.ports.join(", ")) };
                                    self.midi = Some(m);
                                }
                                Err(e) => self.status = format!("MIDI: {e}"),
                            }
                        }
                    }
                    if ui.small_button("Rescan").on_hover_text("Connect to controllers plugged in since").clicked() && self.midi.is_some() {
                        self.midi = facet_panels::midi::Input::connect_all().ok();
                    }
                });
            }
            #[cfg(not(feature = "midi"))]
            ui.label("This build has no MIDI input.");
            ui.label(egui::RichText::new("To bind: pick what to control, press Learn, then move a knob or press a pad.").small().weak());
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("learn_control").selected_text(self.learn_control.map(|c| c.label()).unwrap_or_else(|| "Control…".into())).show_ui(ui, |ui| {
                    for c in Control::all() {
                        ui.selectable_value(&mut self.learn_control, Some(c), c.label());
                    }
                });
                egui::ComboBox::from_id_salt("learn_mode").selected_text(self.learn_mode.label()).show_ui(ui, |ui| {
                    for m in CcMode::ALL {
                        ui.selectable_value(&mut self.learn_mode, m, m.label());
                    }
                });
                if let Some(c) = self.learn_control {
                    if ui.button("Learn").clicked() {
                        self.translator.learn = Some(Target::Control { control: c, mode: self.learn_mode });
                        self.status = format!("Move the control for {}", c.label());
                    }
                    if ui.button("Learn reset").on_hover_text("A button that resets this control").clicked() {
                        self.translator.learn = Some(Target::Reset(c));
                        self.status = format!("Press the button that resets {}", c.label());
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                for b in Button::ALL {
                    if ui.small_button(b.label()).on_hover_text("Learn a pad or button for this").clicked() {
                        self.translator.learn = Some(Target::Button(b));
                        self.status = format!("Press the button for {}", b.label());
                    }
                }
            });
            if self.translator.learn.is_some() && ui.button("Cancel learning").clicked() {
                self.translator.learn = None;
                self.status.clear();
            }
            let mut remove: Option<Source> = None;
            egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                for (source, target) in &self.translator.map.bindings {
                    ui.horizontal(|ui| {
                        let s = match source {
                            Source::Cc { channel, cc } => format!("Ch {} CC {cc}", channel + 1),
                            Source::Note { channel, note } => format!("Ch {} Note {note}", channel + 1),
                        };
                        let t = match target {
                            Target::Control { control, mode } => format!("{} ({})", control.label(), mode.label()),
                            Target::Button(b) => b.label().to_string(),
                            Target::Reset(c) => format!("Reset {}", c.label()),
                        };
                        ui.label(format!("{s}  →  {t}"));
                        if ui.small_button("✕").clicked() {
                            remove = Some(*source);
                        }
                    });
                }
            });
            if let Some(s) = remove {
                self.translator.unbind(s);
                self.save_map();
            }
            if !self.status.is_empty() {
                ui.label(egui::RichText::new(&self.status).small());
            }
        });
        self.open = open;
    }
}
