//! The Facet application: viewer, scopes, layer stack, grading controls,
//! transport, undo/redo, projects and export.

use crate::export::{self, ExportRequest, ExportTarget};
use crate::grade_ui::{self, Pick};
use crate::widgets::{self, CurveStyle};
use eframe::egui::{self, Color32, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use facet_colour::{InputStage, InputTransform, OutputTransform, Pipeline};
use facet_core::grade::*;
use facet_core::lut::Lut;
use facet_gpu::{GpuContext, GpuSource, GradeEngine, Program, ViewOptions};
use facet_image::{ExportOptions, StillFormat, StillInfo};
use facet_io::cache::FrameCache;
use facet_io::encode::ExportCodec;
use facet_io::reader::{ClipReader, Want};
use facet_project::{ClipId, ClipMetadata, History, Project};
use facet_scopes::gpu::{GpuScopes, ScopeKind};
use facet_scopes::{ScopeLayout, HI, LO, SKIN_LINE_DEGREES};
use std::collections::HashMap;

/// A change to the looks library, run once the panel has been drawn.
type LibraryAction = Box<dyn FnOnce(&mut crate::library::Library) -> Result<(), String>>;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Frame cache budget shared by all clips.
const CACHE_BYTES: usize = 1 << 30;

/// Stills larger than this get an interactive preview: while parameters
/// change, the viewer and scopes render from a box filtered copy of about this
/// many pixels (more than a typical viewer shows), and the full resolution
/// render follows once changes pause.
const PREVIEW_PIXELS: u64 = 4_000_000;
/// Quiet time after the last change before the full resolution render.
const REFINE_AFTER: std::time::Duration = std::time::Duration::from_millis(150);

struct Preview {
    engine: GradeEngine,
    source: GpuSource,
    tex: Option<(egui::TextureId, wgpu::Texture)>,
    /// Preview width / full width: grain is scaled to match the full render.
    scale: f32,
}

/// Point an egui texture slot at a wgpu texture, (re)registering when needed.
fn bind_texture(rs: &egui_wgpu::RenderState, slot: &mut Option<(egui::TextureId, wgpu::Texture)>, texture: &wgpu::Texture, view: &wgpu::TextureView) {
    if slot.as_ref().map(|(_, t)| t == texture).unwrap_or(false) {
        return;
    }
    let mut r = rs.renderer.write();
    let id = match slot {
        Some((id, _)) => {
            r.update_egui_texture_from_wgpu_texture(&rs.device, view, wgpu::FilterMode::Linear, *id);
            *id
        }
        None => r.register_native_texture(&rs.device, view, wgpu::FilterMode::Linear),
    };
    *slot = Some((id, texture.clone()));
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CurveTab {
    Master,
    Red,
    Green,
    Blue,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HueTab {
    HueHue,
    HueSat,
    LumaSat,
    SatSat,
}

struct Viewer {
    /// None = fit to window; otherwise image pixels per screen pixel.
    zoom: Option<f32>,
    pan: Vec2,
    before: bool,
    /// Split wipe position as a fraction of the width.
    wipe: Option<f32>,
    /// Show the selected layer's mask in grey.
    matte: bool,
}

struct Transport {
    position: f64,
    /// Playback speed in multiples of real time; 0 = stopped, negative = reverse.
    speed: i32,
    looping: bool,
}

enum StripAction {
    Copy(ClipId),
    Paste,
    ApplyFrom(ClipId),
    NewGroup,
    JoinGroup(u64),
    LeaveGroup,
    Remove,
}

struct ExportDialog {
    codec: ExportCodec,
    still: ExportOptions,
    open: bool,
}

pub struct FacetApp {
    rs: egui_wgpu::RenderState,
    gpu: Arc<GpuContext>,
    engine: GradeEngine,
    scopes: GpuScopes,
    scope_tex: [egui::TextureId; 4],
    display_tex: Option<(egui::TextureId, wgpu::Texture)>,
    cache: Arc<Mutex<FrameCache>>,
    project: Project,
    project_path: Option<PathBuf>,
    history: History<Project>,
    clip: Option<ClipId>,
    reader: Option<ClipReader>,
    source: Option<GpuSource>,
    uploaded: Option<(ClipId, u64)>,
    last_program: Option<(ClipId, Grade, InputTransform, OutputTransform, facet_project::RawSettings)>,
    /// Profile, metadata and format of the current clip when it is a still.
    still: Option<StillInfo>,
    preview: Option<Preview>,
    /// The viewer shows the preview (a full resolution render is pending).
    show_preview: bool,
    full_dirty: bool,
    last_change: std::time::Instant,
    last_view: Option<ViewOptions>,
    needs_render: bool,
    viewer: Viewer,
    transport: Transport,
    selected_layer: Option<u64>,
    curve_tab: CurveTab,
    hue_tab: HueTab,
    show_scopes: [bool; 4],
    status: String,
    export_dialog: ExportDialog,
    queue: crate::render_queue::RenderQueue,
    show_queue: bool,
    /// Play proxies where a clip has one (exports always use the source).
    use_proxies: bool,
    /// Rendered width / source width of the clip in the viewer (below 1 on
    /// a proxy): pixel sized effects such as grain are scaled by it.
    pixel_scale: f32,
    /// What a click in the viewer does (the qualifier eyedropper).
    pick: Pick,
    /// Edits to unkeyed parameters start keyframe tracks.
    auto_key: bool,
    /// The controls panel shows the layer's mask instead of its operations.
    mask_tab: bool,
    /// The layer list edits the clip's group instead of the clip.
    edit_group: bool,
    /// Clips selected in the strip (the current clip is always one of them).
    selected_clips: std::collections::BTreeSet<ClipId>,
    /// Copied grade (Grade > Copy).
    clipboard: Option<Grade>,
    thumbs: crate::clip_strip::Thumbnails,
    /// Gallery still textures by still id.
    gallery_tex: std::collections::HashMap<u64, egui::TextureHandle>,
    /// The viewer wipes against this gallery still instead of the source.
    wipe_still: Option<u64>,
    /// Geometry the engines were last given.
    last_geometry: Option<Option<crate::clip_strip::ClipGeometry>>,
    /// Aspect preset for the crop (None: free).
    crop_aspect: Option<f32>,
    lens_query: String,
    still_infos: HashMap<PathBuf, Option<StillInfo>>,
    browser: crate::browser::Browser,
    batch: BatchDialog,
    sync: SyncDialog,
    looks: LooksPanel,
    library: LibraryPanel,
    /// The node view panel: shown, and its drag state.
    show_nodes: bool,
    panels: crate::panels::Panels,
    /// OpenFX plugins and instances; the effects the viewer's frame went through.
    effects: crate::effects::Effects,
    effects_shown: Option<(ClipId, Vec<facet_project::EffectSpec>)>,
    /// Panel buttons for the keyboard's actions, and jog frames, this update.
    panel_presses: Vec<facet_panels::Button>,
    panel_jog: i32,
    nodes: crate::node_view::NodeView,
    ocio: OcioState,
    tracking: Option<Tracking>,
    track_mode: facet_core::tracker::Mode,
    /// Text typed into the Look menu's style box.
    look_label: String,
    /// Smart mask models and the current frame's mattes.
    smart: crate::smart::SmartState,
    /// Whether the engines hold mattes (so they are cleared once when not needed).
    mattes_bound: Option<Arc<facet_core::matte::Mattes>>,
    /// Smart masks are being computed: update again soon to pick them up.
    wake_for_mattes: bool,
}

/// A window being tracked.
struct Tracking {
    job: crate::tracking::TrackJob,
    clip: ClipId,
    layer: u64,
    component: usize,
}

/// The loaded OCIO config and what its LUTs were last baked for.
#[derive(Default)]
struct OcioState {
    config: Option<(PathBuf, facet_ocio::Config)>,
    spaces: Vec<(String, String)>,
    displays: Vec<(String, Vec<String>)>,
    baked: Option<(Option<facet_project::OcioSettings>, OutputTransform, Vec<String>)>,
}

struct BatchDialog {
    open: bool,
    folder: Option<PathBuf>,
    template: String,
    start: usize,
    still: ExportOptions,
    codec: ExportCodec,
    resize: facet_image::Resize,
    /// The delivery preset last chosen (its name), if any.
    delivery: Option<&'static str>,
    /// Output transforms for photos and video (None: the project's).
    still_transform: Option<OutputTransform>,
    video_transform: Option<OutputTransform>,
    /// Aspect ratio crops centre on faces or the subject.
    follow_subject: bool,
}

impl Default for BatchDialog {
    fn default() -> Self {
        BatchDialog {
            open: false,
            folder: None,
            template: "{name}".into(),
            start: 1,
            still: ExportOptions::default(),
            codec: ExportCodec::ProRes422Hq,
            resize: facet_image::Resize::None,
            delivery: None,
            still_transform: None,
            video_transform: None,
            follow_subject: true,
        }
    }
}

impl BatchDialog {
    fn use_delivery(&mut self, d: crate::delivery::Delivery) {
        self.delivery = Some(d.name);
        self.still = d.still;
        self.codec = d.codec;
        self.resize = d.resize;
        self.still_transform = d.still_transform;
        self.video_transform = d.video_transform;
        if !self.template.contains("{width}") && d.resize != facet_image::Resize::None {
            self.template = "{name}_{width}x{height}".into();
        }
    }
}

struct SyncDialog {
    open: bool,
    grade: bool,
    geometry: bool,
    lens: bool,
    white_balance: bool,
    highlights: bool,
}

impl Default for SyncDialog {
    fn default() -> Self {
        SyncDialog { open: false, grade: true, geometry: false, lens: false, white_balance: true, highlights: true }
    }
}

#[derive(Default)]
struct LooksPanel {
    list: Option<Vec<(String, PathBuf)>>,
    name: String,
}

/// The look and LUT library panel.
#[derive(Default)]
struct LibraryPanel {
    lib: Option<crate::library::Library>,
    query: String,
    pack: Option<String>,
    favourites: bool,
    rename: String,
    confirm_delete: Option<String>,
    /// The item under the pointer, shown in the viewer on top of the grade.
    hover: Option<(String, Arc<Vec<facet_core::grade::Layer>>)>,
}

impl FacetApp {
    pub fn new(cc: &eframe::CreationContext<'_>, open: Option<PathBuf>) -> Result<FacetApp, Box<dyn std::error::Error + Send + Sync>> {
        let rs = cc.wgpu_render_state.clone().ok_or("Facet needs the wgpu renderer")?;
        let info = rs.adapter.get_info();
        let gpu = GpuContext::from_device(rs.device.clone(), rs.queue.clone(), format!("{} ({:?})", info.name, info.backend));
        let engine = GradeEngine::new(gpu.clone());
        let scopes = GpuScopes::new(gpu.clone(), ScopeLayout::default());
        let scope_tex = {
            let mut r = rs.renderer.write();
            [ScopeKind::Waveform, ScopeKind::Parade, ScopeKind::Vectorscope, ScopeKind::Histogram].map(|k| r.register_native_texture(&rs.device, &scopes.image(k).view, wgpu::FilterMode::Linear))
        };
        let mut style = (*cc.egui_ctx.global_style()).clone();
        style.visuals = egui::Visuals::dark();
        style.spacing.item_spacing = Vec2::new(6.0, 4.0);
        cc.egui_ctx.set_global_style(style);
        let mut app = FacetApp {
            status: format!("GPU: {}", gpu.adapter_name),
            rs,
            gpu,
            engine,
            scopes,
            scope_tex,
            display_tex: None,
            cache: Arc::new(Mutex::new(FrameCache::new(CACHE_BYTES))),
            project: Project::default(),
            project_path: None,
            history: History::new(500),
            clip: None,
            reader: None,
            source: None,
            uploaded: None,
            last_program: None,
            pixel_scale: 1.0,
            still: None,
            preview: None,
            show_preview: false,
            full_dirty: false,
            last_change: std::time::Instant::now(),
            last_view: None,
            needs_render: true,
            viewer: Viewer { zoom: None, pan: Vec2::ZERO, before: false, wipe: None, matte: false },
            transport: Transport { position: 0.0, speed: 0, looping: true },
            selected_layer: None,
            curve_tab: CurveTab::Master,
            hue_tab: HueTab::HueHue,
            show_scopes: [true, true, true, false],
            export_dialog: ExportDialog { codec: ExportCodec::ProRes422Hq, still: ExportOptions::default(), open: false },
            queue: Default::default(),
            show_queue: false,
            use_proxies: true,
            pick: Pick::None,
            auto_key: false,
            mask_tab: false,
            edit_group: false,
            selected_clips: Default::default(),
            clipboard: None,
            thumbs: Default::default(),
            gallery_tex: Default::default(),
            wipe_still: None,
            last_geometry: None,
            crop_aspect: None,
            lens_query: String::new(),
            still_infos: HashMap::new(),
            browser: Default::default(),
            batch: Default::default(),
            sync: Default::default(),
            looks: Default::default(),
            library: Default::default(),
            show_nodes: false,
            panels: Default::default(),
            effects: Default::default(),
            effects_shown: None,
            panel_presses: Vec::new(),
            panel_jog: 0,
            nodes: Default::default(),
            ocio: Default::default(),
            tracking: None,
            track_mode: facet_core::tracker::Mode::Planar,
            look_label: String::new(),
            smart: crate::smart::SmartState::start(),
            mattes_bound: None,
            wake_for_mattes: false,
        };
        if let Some(p) = open {
            if facet_project::link::TimelineFile::is_timeline(&p) {
                app.open_timeline(&p);
            } else if p.extension().and_then(|e| e.to_str()) == Some(facet_project::EXTENSION) {
                app.open_project(&p);
            } else {
                app.import_clip(&p);
            }
        }
        Ok(app)
    }

    // ---- project and clips ------------------------------------------------

    fn current_clip(&self) -> Option<&facet_project::Clip> {
        self.clip.and_then(|id| self.project.clip(id))
    }

    fn import_clip(&mut self, path: &Path) {
        if let Some(id) = self.add_clip(path) {
            self.select_clip(id);
        }
    }

    /// Add a clip or still to the project (or find it there) without opening it.
    fn add_clip(&mut self, path: &Path) -> Option<ClipId> {
        let (guess, meta, still) = match probe_media(path) {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Could not open {}: {e}", path.display());
                return None;
            }
        };
        let before = self.project.clone();
        if let Some(existing) = self.project.clips.iter().find(|c| c.path == path).map(|c| c.id) {
            return Some(existing);
        }
        // The first clip decides the output: photos are viewed and shared in
        // sRGB, video in Rec.709.
        if self.project.clips.is_empty() {
            self.project.output_transform = if still.is_some() { OutputTransform::Srgb } else { OutputTransform::Rec709 };
        }
        let id = self.project.add_clip(path.to_path_buf(), guess, meta);
        // A photo whose lens the database knows gets a (disabled) profile ready.
        if let Some(cam) = still.as_ref().and_then(|s| s.metadata.camera()) {
            let db = facet_lens::LensDb::bundled();
            let camera = db.find_camera(&cam.make, &cam.model);
            let name = if cam.lens_model.is_empty() { String::new() } else { format!("{} {}", cam.lens_make, cam.lens_model) };
            if let Some(lens) = db.find_lens(&name, camera, cam.focal_length) {
                let settings = facet_project::LensSettings {
                    enabled: false,
                    lens_id: lens.id(),
                    focal_length: cam.focal_length.unwrap_or(50.0),
                    aperture: cam.f_number,
                    distance: cam.subject_distance,
                    crop_factor: camera.map(|c| c.crop).or(cam.crop_factor()),
                    ..Default::default()
                };
                if let Some(c) = self.project.clip_mut(id) {
                    c.lens = Some(settings);
                }
            }
        }
        // Settings a photo was developed with in Lightroom (its sidecar or
        // embedded XMP) become an editable starting layer.
        if let Some(s) = &still {
            if let Some(dev) = facet_image::lightroom::read(path, s.metadata.xmp.as_deref()) {
                let imported = crate::lightroom::translate(&dev, s.raw.is_some());
                let mut brought = Vec::new();
                if let Some(mut layer) = imported.layer {
                    layer.id = self.project.alloc_id();
                    self.project.grade_mut(id).layers.insert(0, layer);
                    brought.push("basic adjustments");
                }
                if let (Some(wb), Some(c)) = (imported.white_balance, self.project.clip_mut(id)) {
                    c.raw.white_balance = wb;
                    brought.push("white balance");
                }
                if !brought.is_empty() || !imported.skipped.is_empty() {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    self.status = match (brought.is_empty(), imported.skipped.is_empty()) {
                        (false, true) => format!("{name}: Lightroom {} imported", brought.join(" and ")),
                        (false, false) => format!("{name}: Lightroom {} imported; not imported: {}", brought.join(" and "), imported.skipped.join(", ")),
                        _ => format!("{name}: Lightroom settings not imported: {}", imported.skipped.join(", ")),
                    };
                }
            }
        }
        self.history.record("Open clip", &before, &self.project);
        Some(id)
    }

    // ---- OpenColorIO ---------------------------------------------------------------

    /// Load the project's OCIO config and bake its transforms when the
    /// settings changed since the last bake.
    fn sync_ocio(&mut self) {
        let spaces: Vec<String> = self.project.clips.iter().filter_map(|c| c.ocio_space.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let key = (self.project.ocio.clone(), self.project.output_transform, spaces.clone());
        if self.ocio.baked.as_ref() == Some(&key) {
            return;
        }
        self.ocio.baked = Some(key);
        let Some(settings) = self.project.ocio.clone() else {
            self.ocio = OcioState { baked: self.ocio.baked.take(), ..Default::default() };
            self.project.ocio_luts = Default::default();
            return;
        };
        if self.ocio.config.as_ref().map(|c| &c.0) != Some(&settings.config) {
            match facet_ocio::Config::load(&settings.config) {
                Ok(c) => {
                    self.ocio.spaces = c.spaces();
                    self.ocio.displays = c.displays().into_iter().map(|d| (d.clone(), c.views(&d))).collect();
                    self.ocio.config = Some((settings.config.clone(), c));
                }
                Err(e) => {
                    self.status = format!("Could not load the OCIO config {}: {e}", settings.config.display());
                    self.ocio.config = None;
                    self.ocio.spaces.clear();
                    self.ocio.displays.clear();
                    self.project.ocio_luts = Default::default();
                    return;
                }
            }
        }
        let Some((_, config)) = &self.ocio.config else { return };
        let mut luts = facet_project::OcioLuts::default();
        let mut errors = Vec::new();
        if !settings.display.is_empty() {
            match config.bake_display(&settings.display, &settings.view, self.project.output_transform) {
                Ok(l) => luts.display = Some(Arc::new(l)),
                Err(e) => errors.push(format!("{} / {}: {e}", settings.display, settings.view)),
            }
        }
        for s in spaces {
            match config.bake_input(&s) {
                Ok(l) => {
                    luts.inputs.insert(s, Arc::new(l));
                }
                Err(e) => errors.push(format!("{s}: {e}")),
            }
        }
        self.project.ocio_luts = luts;
        if !errors.is_empty() {
            self.status = format!("OCIO: {}", errors.join("; "));
        }
    }

    fn ocio_ui(&mut self, ui: &mut egui::Ui) {
        let title = if self.project.ocio.is_some() { "Colour management ●" } else { "Colour management" };
        egui::CollapsingHeader::new(title).id_salt("ocio").show(ui, |ui| {
            let mut load = false;
            match &mut self.project.ocio {
                None => {
                    ui.label(egui::RichText::new("Facet's own transforms. Load an OpenColorIO config to use its colourspaces and views.").small().weak());
                    load = ui.button("Load OCIO config…").clicked();
                }
                Some(o) => {
                    ui.label(egui::RichText::new(o.config.display().to_string()).small());
                    let displays = &self.ocio.displays;
                    let current = if o.display.is_empty() { "Facet output transform".to_string() } else { format!("{} / {}", o.display, o.view) };
                    egui::ComboBox::from_label("View").width(190.0).selected_text(current).show_ui(ui, |ui| {
                        if ui.selectable_label(o.display.is_empty(), "Facet output transform").clicked() {
                            o.display.clear();
                            o.view.clear();
                        }
                        for (d, views) in displays {
                            for v in views {
                                if ui.selectable_label(o.display == *d && o.view == *v, format!("{d} / {v}")).clicked() {
                                    o.display = d.clone();
                                    o.view = v.clone();
                                }
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        load = ui.small_button("Change config…").clicked();
                        if ui.small_button("Remove").clicked() {
                            self.project.ocio = None;
                            for c in &mut self.project.clips {
                                c.ocio_space = None;
                            }
                        }
                    });
                    ui.label(egui::RichText::new("Clips pick OCIO colourspaces in their Input menu.").small().weak());
                }
            }
            if load {
                if let Some(p) = rfd::FileDialog::new().add_filter("OCIO config", &["ocio"]).pick_file() {
                    let keep = self.project.ocio.clone().unwrap_or_default();
                    self.project.ocio = Some(facet_project::OcioSettings { config: p, display: keep.display, view: keep.view });
                }
            }
        });
    }

    // ---- batch export, sync and looks ------------------------------------------------

    fn batch_window(&mut self, ctx: &egui::Context) {
        if !self.batch.open {
            return;
        }
        let mut open = true;
        let mut go = false;
        let clips: Vec<facet_project::Clip> = self.project.clips.iter().filter(|c| self.selected_clips.contains(&c.id)).cloned().collect();
        let stills = clips.iter().filter(|c| facet_io::is_still(&c.path)).count();
        let videos = clips.len() - stills;
        let preview = clips.first().map(|c| self.batch_name(c, 0));
        let project_output = self.project.output_transform;
        let ocio = self.project.ocio.is_some();
        let smart_ready = self.smart.models().is_some_and(|m| {
            let m = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            m.available(facet_core::matte::SmartKind::Subject) || m.available(facet_core::matte::SmartKind::Face)
        });
        egui::Window::new("Batch export").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            let b = &mut self.batch;
            ui.label(format!("{} photo(s), {} video clip(s), each with its own grade.", stills, videos));
            let deliveries = crate::delivery::all();
            egui::ComboBox::from_label("Delivery").width(240.0).selected_text(b.delivery.unwrap_or("Custom")).show_ui(ui, |ui| {
                for d in deliveries.iter() {
                    if ui.selectable_label(b.delivery == Some(d.name), d.name).on_hover_text(d.note).clicked() {
                        b.use_delivery(d.clone());
                    }
                }
            });
            if let Some(d) = deliveries.iter().find(|d| Some(d.name) == b.delivery) {
                ui.label(egui::RichText::new(d.note).small().weak());
            }
            let output = |t: Option<OutputTransform>| if ocio { project_output } else { t.unwrap_or(project_output) };
            ui.label(match (stills > 0, videos > 0) {
                (true, true) => format!("Output: photos {}, video {}", output(b.still_transform).label(), output(b.video_transform).label()),
                (true, false) => format!("Output: {}", output(b.still_transform).label()),
                _ => format!("Output: {}", output(b.video_transform).label()),
            });
            if ocio && (b.still_transform.is_some() || b.video_transform.is_some()) {
                ui.label(egui::RichText::new("The project's OpenColorIO display is used for every export.").small().weak());
            }
            ui.horizontal(|ui| {
                if ui.button("Folder…").clicked() {
                    if let Some(d) = rfd::FileDialog::new().pick_folder() {
                        b.folder = Some(d);
                    }
                }
                ui.label(b.folder.as_ref().map(|f| f.display().to_string()).unwrap_or_else(|| "no folder chosen".into()));
            });
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.add(egui::TextEdit::singleline(&mut b.template).desired_width(220.0));
                ui.add(egui::DragValue::new(&mut b.start).range(0..=999_999).prefix("from "));
            });
            ui.label(egui::RichText::new(crate::naming::TOKENS).small().weak());
            if let Some(p) = &preview {
                ui.label(egui::RichText::new(format!("First: {p}")).small());
            }
            ui.separator();
            if stills > 0 {
                let o = &mut b.still;
                egui::ComboBox::from_label("Photo format").selected_text(o.format.label()).show_ui(ui, |ui| {
                    for f in StillFormat::ALL {
                        if ui.selectable_label(o.format.same_kind(&f), f.label()).clicked() && !o.format.same_kind(&f) {
                            o.format = f;
                        }
                    }
                });
                if let StillFormat::Jpeg { quality } | StillFormat::Heic { quality } | StillFormat::Webp { quality } = &mut o.format {
                    ui.add(egui::Slider::new(quality, 1..=100).text("quality"));
                }
                ui.checkbox(&mut o.keep_metadata, "Keep metadata");
                ui.add_enabled_ui(o.keep_metadata, |ui| ui.checkbox(&mut o.strip_location, "Remove location"));
            }
            if videos > 0 {
                egui::ComboBox::from_label("Video codec").selected_text(b.codec.label()).show_ui(ui, |ui| {
                    for c in ExportCodec::ALL {
                        ui.selectable_value(&mut b.codec, c, c.label());
                    }
                });
            }
            use facet_image::Resize;
            let (mut kind, mut value, mut height) = match b.resize {
                Resize::None => (0, 2048, 0),
                Resize::LongEdge(v) => (1, v, 0),
                Resize::ShortEdge(v) => (2, v, 0),
                Resize::Width(v) => (3, v, 0),
                Resize::Height(v) => (4, v, 0),
                Resize::Fill { width, height } => (5, width, height),
            };
            const KINDS: [&str; 6] = ["Full size", "Long edge", "Short edge", "Width", "Height", "Exact size (centre crop)"];
            ui.horizontal(|ui| {
                egui::ComboBox::from_label("Resize").selected_text(KINDS[kind]).show_ui(ui, |ui| {
                    for (k, name) in KINDS.iter().enumerate() {
                        ui.selectable_value(&mut kind, k, *name);
                    }
                });
                if kind > 0 {
                    ui.add(egui::DragValue::new(&mut value).range(16..=16384).suffix(" px"));
                }
                if kind == 5 {
                    if height == 0 {
                        height = value;
                    }
                    ui.label("x");
                    ui.add(egui::DragValue::new(&mut height).range(16..=16384).suffix(" px"));
                }
            });
            let resize = match kind {
                1 => Resize::LongEdge(value),
                2 => Resize::ShortEdge(value),
                3 => Resize::Width(value),
                4 => Resize::Height(value),
                5 => Resize::Fill { width: value, height },
                _ => Resize::None,
            };
            if resize != b.resize {
                b.resize = resize;
                b.delivery = None;
            }
            if let Resize::Fill { .. } = b.resize {
                let models = smart_ready;
                ui.add_enabled_ui(models, |ui| ui.checkbox(&mut b.follow_subject, "Crop around faces or the subject"));
                let note = if !models {
                    "Crops are centred: subject following needs the smart mask models."
                } else if b.follow_subject {
                    "Each photo's crop centres on its faces, else its subject; a clip's, on its first frame's. Centred when neither is found."
                } else {
                    "Crops are centred."
                };
                ui.label(egui::RichText::new(note).small().weak());
            }
            ui.label(egui::RichText::new("Never upscales.").small().weak());
            ui.separator();
            go = ui.add_enabled(b.folder.is_some() && !clips.is_empty(), egui::Button::new("Add to render queue")).clicked();
        });
        self.batch.open = open;
        if go {
            self.start_batch_export(clips);
        }
    }

    /// Output name (without extension) of the `index`th clip of a batch.
    fn batch_name(&mut self, clip: &facet_project::Clip, index: usize) -> String {
        let info = self.still_info(clip);
        let meta = info.as_ref().map(|i| &i.metadata);
        let time = meta.and_then(|m| m.capture_time()).or_else(|| {
            let t = std::fs::metadata(&clip.path).and_then(|m| m.modified()).ok()?;
            let secs = t.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs() as i64;
            Some(facet_image::metadata::DateTime::from_unix(secs))
        });
        let camera = meta.and_then(|m| m.camera()).map(|c| c.model).unwrap_or_default();
        let rating = facet_image::sidecar::read_rating(&clip.path).map(|r| r.stars).unwrap_or(0);
        let (w, h) = clip.geometry.output_size(clip.metadata.width, clip.metadata.height);
        let (w, h) = self.batch.resize.size(w, h);
        let stem = clip.path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        crate::naming::render(&self.batch.template, &crate::naming::NameInfo { name: &stem, seq: self.batch.start + index, time, camera: &camera, rating, width: w, height: h })
    }

    fn start_batch_export(&mut self, clips: Vec<facet_project::Clip>) {
        let Some(dir) = self.batch.folder.clone() else { return };
        let mut taken = std::collections::HashSet::new();
        let mut reqs = Vec::new();
        for (i, clip) in clips.iter().enumerate() {
            let still = facet_io::is_still(&clip.path);
            let target = if still { ExportTarget::Still(self.batch.still.clone()) } else { ExportTarget::Video(self.batch.codec) };
            let ext = match &target {
                ExportTarget::Still(o) => o.format.extension(),
                ExportTarget::Video(c) => c.extension(),
            };
            let base = self.batch_name(clip, i);
            let output = crate::naming::unique_path(&dir, &base, ext, &mut taken);
            if output == clip.path || self.queue.writes(&output) {
                continue;
            }
            let info = self.still_info(clip);
            // A delivery's output, unless an OCIO display is baked into the grade.
            let chosen = if still { self.batch.still_transform } else { self.batch.video_transform };
            let transform = if self.project.ocio.is_some() { self.project.output_transform } else { chosen.unwrap_or(self.project.output_transform) };
            reqs.push(ExportRequest {
                source: clip.path.clone(),
                output,
                input: input_stage_for(&self.project, clip, info.as_ref()),
                grade: self.project.combined_grade(clip.id),
                transform,
                target,
                frame_count: clip.metadata.frame_count.max(1),
                geometry: self.clip_geometry(clip),
                raw: raw_options(&clip.raw, false),
                resize: self.batch.resize,
                smart: self.smart.models(),
                effects: clip.effects.clone(),
                follow_subject: self.batch.follow_subject,
            });
        }
        let n = reqs.len();
        self.queue.push(format!("Batch export of {n}"), crate::render_queue::Work::Batch(reqs));
        self.batch.open = false;
        self.show_queue = true;
        self.status = format!("Queued {n} exports to {}", dir.display());
    }

    fn sync_window(&mut self, ctx: &egui::Context) {
        if !self.sync.open {
            return;
        }
        let Some(src) = self.clip else { return };
        let targets: Vec<ClipId> = self.selected_clips.iter().copied().filter(|t| *t != src).collect();
        let mut open = true;
        let mut go = false;
        let name = self.current_clip().map(|c| c.path.file_name().unwrap_or_default().to_string_lossy().into_owned()).unwrap_or_default();
        egui::Window::new("Sync settings").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            ui.label(format!("From {name} to {} other selected clip(s):", targets.len()));
            let s = &mut self.sync;
            ui.checkbox(&mut s.grade, "Grade (layers, masks, looks)");
            ui.checkbox(&mut s.geometry, "Crop, straighten, rotate and flip");
            ui.checkbox(&mut s.lens, "Lens correction");
            ui.checkbox(&mut s.white_balance, "RAW white balance");
            ui.checkbox(&mut s.highlights, "RAW highlight recovery");
            go = ui.add_enabled(!targets.is_empty(), egui::Button::new("Sync")).clicked();
        });
        self.sync.open = open && !go;
        if go {
            self.sync_settings(src, &targets);
        }
    }

    fn sync_settings(&mut self, src: ClipId, targets: &[ClipId]) {
        let Some(from) = self.project.clip(src).cloned() else { return };
        let grade = self.project.grade(src).cloned().unwrap_or_default();
        let s = &self.sync;
        let (do_grade, geo, lens, wb, hl) = (s.grade, s.geometry, s.lens, s.white_balance, s.highlights);
        for t in targets {
            if do_grade {
                let copy = self.fresh_copy(&grade);
                *self.project.grade_mut(*t) = copy;
            }
            let Some(c) = self.project.clip_mut(*t) else { continue };
            if geo {
                c.geometry = from.geometry;
            }
            if lens {
                c.lens = from.lens.clone();
            }
            if wb {
                c.raw.white_balance = from.raw.white_balance;
            }
            if hl {
                c.raw.highlights = from.raw.highlights;
            }
        }
        self.status = format!("Synced {} clip(s)", targets.len());
    }

    fn looks_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Looks").id_salt("looks").show(ui, |ui| {
            let dir = crate::presets::dir();
            let list = self.looks.list.get_or_insert_with(|| crate::presets::list(&dir)).clone();
            if list.is_empty() {
                ui.label(egui::RichText::new("Save a grade as a look to use it on any clip or photo.").small().weak());
            }
            let mut apply = None;
            for (name, path) in &list {
                ui.horizontal(|ui| {
                    ui.label(name);
                    if ui.small_button("Apply").on_hover_text("Add its layers to the selected clips").clicked() {
                        apply = Some(path.clone());
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.looks.name).hint_text("Look name").desired_width(140.0));
                if ui.add_enabled(!self.looks.name.trim().is_empty(), egui::Button::new("Save grade")).clicked() {
                    self.save_look();
                }
            });
            if let Some(p) = apply {
                self.apply_look(&p);
            }
        });
    }

    fn library_ui(&mut self, ui: &mut egui::Ui) {
        let mut hovered: Option<String> = None;
        egui::CollapsingHeader::new("Look and LUT packs").id_salt("library").show(ui, |ui| {
            let lp = &mut self.library;
            let lib = lp.lib.get_or_insert_with(|| crate::library::Library::open(&crate::library::dir()));
            let mut status = None;
            ui.horizontal(|ui| {
                let mut import = None;
                if ui.button("Import folder…").on_hover_text("Copy a folder of .cube LUTs and looks into the library as a pack").clicked() {
                    import = rfd::FileDialog::new().pick_folder();
                }
                if ui.button("Import file…").on_hover_text("A .zip pack, or single .cube or .facetlook files").clicked() {
                    import = rfd::FileDialog::new().add_filter("Packs, LUTs and looks", &["zip", "cube", crate::presets::EXTENSION]).pick_file();
                }
                if let Some(src) = import {
                    status = Some(match lib.import(&src) {
                        Ok((pack, n)) => {
                            lp.pack = Some(pack.clone());
                            format!("Imported {n} item(s) into {pack}")
                        }
                        Err(e) => e,
                    });
                }
            });
            if lib.items.is_empty() {
                ui.label(egui::RichText::new("Import a folder or .zip of .cube LUTs and looks. Hover an item to preview it on the picture.").small().weak());
            }
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut lp.query).hint_text("Search").desired_width(110.0));
                ui.toggle_value(&mut lp.favourites, "★").on_hover_text("Favourites only");
                egui::ComboBox::from_id_salt("library_pack").selected_text(lp.pack.clone().unwrap_or_else(|| "All packs".into())).show_ui(ui, |ui| {
                    ui.selectable_value(&mut lp.pack, None, "All packs");
                    for p in &lib.packs {
                        ui.selectable_value(&mut lp.pack, Some(p.clone()), p);
                    }
                });
            });
            if let Some(pack) = lp.pack.clone().filter(|p| lib.packs.contains(p)) {
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut lp.rename).hint_text("New pack name").desired_width(110.0));
                    if ui.add_enabled(!lp.rename.trim().is_empty(), egui::Button::new("Rename")).clicked() {
                        match lib.rename_pack(&pack, &lp.rename) {
                            Ok(()) => {
                                lp.pack = Some(crate::naming::sanitize(lp.rename.trim()));
                                lp.rename.clear();
                            }
                            Err(e) => status = Some(e),
                        }
                    }
                    let confirming = lp.confirm_delete.as_deref() == Some(pack.as_str());
                    if ui.button(if confirming { "Really delete?" } else { "Delete pack" }).clicked() {
                        if confirming {
                            status = Some(lib.delete_pack(&pack).map(|_| format!("Deleted {pack}")).unwrap_or_else(|e| e));
                            lp.pack = None;
                            lp.confirm_delete = None;
                        } else {
                            lp.confirm_delete = Some(pack.clone());
                        }
                    }
                });
            }
            let items: Vec<crate::library::Item> = lib.search(&lp.query, lp.pack.as_deref(), lp.favourites).into_iter().cloned().collect();
            let mut apply = None;
            let mut action: Option<LibraryAction> = None;
            egui::ScrollArea::vertical().id_salt("library_items").max_height(240.0).show(ui, |ui| {
                for item in &items {
                    ui.horizontal(|ui| {
                        let fav = lib.is_favourite(&item.id);
                        if ui.small_button(if fav { "★" } else { "☆" }).on_hover_text("Favourite").clicked() {
                            let id = item.id.clone();
                            action = Some(Box::new(move |l| l.set_favourite(&id, !fav).map_err(|e| e.to_string())));
                        }
                        let tag = match item.kind {
                            crate::library::ItemKind::Lut => "LUT",
                            crate::library::ItemKind::Look => "Look",
                        };
                        let label = if lp.pack.is_some() { item.name.clone() } else { format!("{} · {}", item.name, item.pack) };
                        let r = ui.add(egui::Label::new(format!("{label}  ")).sense(egui::Sense::click())).on_hover_text(format!("{tag}: {}\nClick to add to the selected clips", item.id));
                        ui.label(egui::RichText::new(tag).small().weak());
                        if r.hovered() {
                            hovered = Some(item.id.clone());
                        }
                        if r.clicked() {
                            apply = Some(item.id.clone());
                        }
                        r.context_menu(|ui| {
                            if item.kind == crate::library::ItemKind::Lut {
                                let now = lib.lut_space(&item.id);
                                for (space, name) in [(LutSpace::Rec709, "Expects Rec.709 gamma 2.4"), (LutSpace::Working, "Expects ACEScct")] {
                                    if ui.radio(now == space, name).clicked() {
                                        let id = item.id.clone();
                                        action = Some(Box::new(move |l| l.set_lut_space(&id, space).map_err(|e| e.to_string())));
                                        ui.close();
                                    }
                                }
                                ui.separator();
                            }
                            if ui.button("Remove from library").clicked() {
                                let id = item.id.clone();
                                action = Some(Box::new(move |l| l.delete_item(&id)));
                                ui.close();
                            }
                        });
                    });
                }
            });
            if let Some(a) = action {
                if let Err(e) = a(lib) {
                    status = Some(e);
                }
                lp.hover = None;
            }
            // Preview: the hovered item's layers (read once, then cached).
            match &hovered {
                Some(id) if lp.hover.as_ref().map(|(h, _)| h) != Some(id) => match lib.layers(id) {
                    Ok(layers) => lp.hover = Some((id.clone(), layers)),
                    Err(e) => status = Some(e),
                },
                Some(_) => {}
                None => lp.hover = None,
            }
            if let Some(id) = apply {
                match lib.layers(&id) {
                    Ok(layers) => {
                        let name = items.iter().find(|i| i.id == id).map(|i| i.name.clone()).unwrap_or_default();
                        status = Some(self.apply_layers(&layers, &name));
                    }
                    Err(e) => status = Some(e),
                }
            }
            if let Some(s) = status {
                self.status = s;
            }
        });
        if hovered.is_none() {
            self.library.hover = None;
        }
    }

    fn effects_ui(&mut self, ui: &mut egui::Ui, clip_id: ClipId) {
        let (frame, auto_key) = (self.current_frame(), self.auto_key);
        use facet_ofx::{ParamKind, ParamValue};
        egui::CollapsingHeader::new("Effects (OpenFX)").id_salt("ofx").show(ui, |ui| {
            ui.label(egui::RichText::new("Plugins run on the source picture before the grade, or on the graded picture after it.").small().weak());
            let mut add = None;
            ui.horizontal(|ui| {
                if !self.effects.scanned {
                    if ui.button("Find plugins").on_hover_text("Load the OpenFX plugins installed on this computer").clicked() {
                        self.effects.scan();
                    }
                } else {
                    let mut plugins: Vec<_> = self.effects.plugins.values().cloned().collect();
                    plugins.sort_by(|a, b| (&a.group, &a.label).cmp(&(&b.group, &b.label)));
                    ui.add_enabled_ui(!plugins.is_empty(), |ui| {
                        ui.menu_button("+ Effect", |ui| {
                            for p in &plugins {
                                let name = if p.group.is_empty() { p.label.clone() } else { format!("{} / {}", p.group, p.label) };
                                if ui.button(name).clicked() {
                                    add = Some(crate::effects::Effects::spec(p));
                                    ui.close();
                                }
                            }
                        });
                    });
                }
                if ui.button("Load bundle…").on_hover_text("An .ofx.bundle folder outside the standard plugin folders").clicked() {
                    if let Some(b) = rfd::FileDialog::new().pick_folder() {
                        self.effects.scanned = true;
                        self.effects.load_bundle(&b);
                    }
                }
            });
            for n in &self.effects.notes {
                ui.label(egui::RichText::new(n).small().weak());
            }
            let Some(clip) = self.project.clip(clip_id) else { return };
            let mut specs = clip.effects.clone();
            if let Some(s) = add {
                specs.push(s);
            }
            let mut action: Option<(usize, i32)> = None;
            for (i, spec) in specs.iter_mut().enumerate() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.checkbox(&mut spec.enabled, egui::RichText::new(&spec.label).strong());
                    if ui.small_button("↑").clicked() && i > 0 {
                        action = Some((i, -1));
                    }
                    if ui.small_button("↓").clicked() {
                        action = Some((i, 1));
                    }
                    if ui.small_button("✕").on_hover_text("Remove").clicked() {
                        action = Some((i, 0));
                    }
                });
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut spec.after, false, "Before grade").on_hover_text("On the source picture");
                    ui.selectable_value(&mut spec.after, true, "After grade").on_hover_text("On the graded, display encoded picture");
                });
                let Some(plugin) = self.effects.plugin(spec) else {
                    ui.label(egui::RichText::new(format!("Plugin {} is not installed", spec.plugin)).small().weak());
                    continue;
                };
                let shown = spec.at(frame);
                for info in &plugin.params {
                    // The value shown is the one at this frame (keyframes resolved).
                    let current = shown.params.get(&info.name).map(crate::effects::to_ofx).unwrap_or_else(|| info.default.clone());
                    let mut next = current.clone();
                    let mut key: Option<bool> = None;
                    ui.horizontal(|ui| {
                        ui.label(&info.label).on_hover_text(&info.hint);
                        match (info.kind, &mut next) {
                            (ParamKind::Colour(n), ParamValue::Numbers(v)) if n >= 3 => {
                                let mut c = [v[0] as f32, v[1] as f32, v[2] as f32];
                                if ui.color_edit_button_rgb(&mut c).changed() {
                                    for k in 0..3 {
                                        v[k] = f64::from(c[k]);
                                    }
                                }
                            }
                            (ParamKind::Double(_) | ParamKind::Colour(_), ParamValue::Numbers(v)) => {
                                for (k, x) in v.iter_mut().enumerate() {
                                    let (lo, hi) = info.range.get(k).copied().unwrap_or((0.0, 1.0));
                                    ui.add(egui::Slider::new(x, lo..=hi));
                                }
                            }
                            (ParamKind::Bool, ParamValue::Ints(v)) => {
                                let mut b = v[0] != 0;
                                if ui.checkbox(&mut b, "").changed() {
                                    v[0] = b as i32;
                                }
                            }
                            (ParamKind::Choice, ParamValue::Ints(v)) => {
                                let sel = info.options.get(v[0] as usize).cloned().unwrap_or_default();
                                egui::ComboBox::from_id_salt(("ofx_choice", i, &info.name)).selected_text(sel).show_ui(ui, |ui| {
                                    for (k, o) in info.options.iter().enumerate() {
                                        ui.selectable_value(&mut v[0], k as i32, o);
                                    }
                                });
                            }
                            (ParamKind::Int(_), ParamValue::Ints(v)) => {
                                for (k, x) in v.iter_mut().enumerate() {
                                    let (lo, hi) = info.range.get(k).copied().unwrap_or((-100.0, 100.0));
                                    ui.add(egui::DragValue::new(x).range(lo as i32..=hi as i32));
                                }
                            }
                            (ParamKind::Text, ParamValue::Text(t)) => {
                                ui.text_edit_singleline(t);
                            }
                            _ => {}
                        }
                        if ui.small_button("↺").on_hover_text("Default").clicked() {
                            next = info.default.clone();
                        }
                        {
                            let keyed = spec.is_keyed(&info.name);
                            let here = spec.has_key(&info.name, frame);
                            let glyph = egui::RichText::new(if here { "◆" } else { "◇" }).color(if keyed { ui.visuals().selection.bg_fill } else { ui.visuals().weak_text_color() });
                            let r = ui.add(egui::Button::new(glyph).small().frame(false)).on_hover_text(if here {
                                "Remove the key at this frame (right click: clear keyframes)"
                            } else {
                                "Key this frame (right click: clear keyframes)"
                            });
                            if r.clicked() {
                                key = Some(!here);
                            }
                            if r.secondary_clicked() && keyed {
                                spec.clear_keys(&info.name, frame);
                            }
                        }
                    });
                    match (key, &next) {
                        (Some(true), v) => spec.set_key(&info.name, &crate::effects::from_ofx(v), frame),
                        (Some(false), _) => spec.remove_key(&info.name, frame),
                        _ if next == current => {}
                        // An animated parameter (or any, with Auto key) keys its edits.
                        (_, v) if spec.is_keyed(&info.name) || auto_key => spec.set_key(&info.name, &crate::effects::from_ofx(v), frame),
                        _ => {
                            spec.params.insert(info.name.clone(), crate::effects::from_ofx(&next));
                        }
                    }
                }
            }
            if let Some((i, a)) = action {
                match a {
                    0 => {
                        specs.remove(i);
                    }
                    -1 => specs.swap(i, i - 1),
                    _ if i + 1 < specs.len() => specs.swap(i, i + 1),
                    _ => {}
                }
                self.effects.reset(clip_id);
            }
            if let Some(c) = self.project.clip_mut(clip_id) {
                if c.effects != specs {
                    c.effects = specs;
                }
            }
        });
    }

    /// Control panel events: turns and resets go to the selected layer's
    /// primaries (added if it has none), buttons to the app.
    fn panel_events(&mut self, ctx: &egui::Context) {
        use facet_panels::{Button as PB, Event};
        if !self.panels.active() {
            return;
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(16));
        for e in self.panels.poll() {
            match e {
                Event::Turn(..) | Event::Reset(..) => {
                    if let Some(p) = self.panel_primaries() {
                        facet_panels::apply(p, &e);
                    }
                }
                Event::Jog(n) => self.panel_jog += n,
                Event::Press(b) => match b {
                    PB::NextClip | PB::PreviousClip => {
                        let ids: Vec<ClipId> = self.project.clips.iter().map(|c| c.id).collect();
                        if let Some(i) = self.clip.and_then(|c| ids.iter().position(|x| *x == c)) {
                            let j = if b == PB::NextClip { (i + 1).min(ids.len() - 1) } else { i.saturating_sub(1) };
                            if j != i {
                                self.select_clip(ids[j]);
                            }
                        }
                    }
                    PB::NextLayer | PB::PreviousLayer => {
                        let ids: Vec<u64> = self.clip.and_then(|c| self.project.grade(c)).map(|g| g.layers.iter().map(|l| l.id).collect()).unwrap_or_default();
                        let i = self.selected_layer.and_then(|s| ids.iter().position(|x| *x == s));
                        let j = match (i, b == PB::NextLayer) {
                            (None, _) => 0,
                            (Some(i), true) => (i + 1).min(ids.len().saturating_sub(1)),
                            (Some(i), false) => i.saturating_sub(1),
                        };
                        if let Some(id) = ids.get(j) {
                            self.selected_layer = Some(*id);
                        }
                    }
                    PB::ToggleLayer => {
                        if let Some(id) = self.selected_layer {
                            self.node_action(crate::node_view::Action::Toggle(id));
                        }
                    }
                    PB::AddLayer => self.add_layer(vec![Operation::Primaries(Primaries::default())]),
                    _ => self.panel_presses.push(b),
                },
            }
        }
        let shown = self.panel_primaries_ref().unwrap_or_default();
        self.panels.show(&shown);
    }

    /// The selected layer's primaries, for panels to turn (a primaries
    /// operation is added to the layer, or a layer to the grade, if needed).
    fn panel_primaries(&mut self) -> Option<&mut Primaries> {
        let clip = self.clip?;
        let has_layer = self.selected_layer.is_some_and(|s| self.project.grade(clip).is_some_and(|g| g.layers.iter().any(|l| l.id == s)));
        if !has_layer {
            self.add_layer(vec![Operation::Primaries(Primaries::default())]);
        }
        let sel = self.selected_layer?;
        let layer = self.project.grade_mut(clip).layers.iter_mut().find(|l| l.id == sel)?;
        if !layer.operations.iter().any(|o| matches!(o, Operation::Primaries(_))) {
            layer.operations.insert(0, Operation::Primaries(Primaries::default()));
        }
        layer.operations.iter_mut().find_map(|o| match o {
            Operation::Primaries(p) => Some(p),
            _ => None,
        })
    }

    fn panel_primaries_ref(&self) -> Option<Primaries> {
        let g = self.project.grade(self.clip?)?;
        let l = g.layers.iter().find(|l| Some(l.id) == self.selected_layer)?;
        l.operations.iter().find_map(|o| match o {
            Operation::Primaries(p) => Some(*p),
            _ => None,
        })
    }

    fn nodes_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            widgets::section(ui, "Nodes");
            ui.label(egui::RichText::new("The grade's layers as a chain from source to output. Masks feed in from below.").small().weak());
            if ui.small_button("+ Node").on_hover_text("Add a node after the selected one").clicked() {
                let after = self.selected_layer;
                self.node_action(crate::node_view::Action::AddAfter(after));
            }
        });
        let Some(id) = self.clip else {
            ui.label("Open a clip to see its grade as nodes.");
            return;
        };
        let grade = self.project.grade(id).cloned().unwrap_or_default();
        if let Some(a) = self.nodes.ui(ui, &grade, self.selected_layer) {
            self.node_action(a);
        }
    }

    fn node_action(&mut self, a: crate::node_view::Action) {
        let Some(id) = self.clip else { return };
        let new_id = self.project.alloc_id();
        let select = crate::node_view::apply(self.project.grade_mut(id), &a, || new_id);
        if select.is_some() {
            self.selected_layer = select;
        }
    }

    /// Add copies of `layers` (fresh ids) to the selected clips, or the current one.
    fn apply_layers(&mut self, layers: &[facet_core::grade::Layer], name: &str) -> String {
        let targets: Vec<ClipId> = if self.selected_clips.is_empty() { self.clip.into_iter().collect() } else { self.selected_clips.iter().copied().collect() };
        for t in &targets {
            let copy = self.fresh_copy(&Grade { layers: layers.to_vec() });
            self.project.grade_mut(*t).layers.extend(copy.layers);
        }
        format!("Applied {name} to {} clip(s)", targets.len())
    }

    fn save_look(&mut self) {
        let Some(id) = self.clip else { return };
        let frame = self.current_frame();
        let layers = self.project.grade(id).map(|g| g.layers.clone()).unwrap_or_default();
        let preset = crate::presets::Preset::from_layers(self.looks.name.trim(), &layers, frame);
        match preset.save(&crate::presets::dir()) {
            Ok(_) => {
                self.status = format!("Saved look {}", preset.name);
                self.looks.name.clear();
                self.looks.list = None;
            }
            Err(e) => self.status = format!("Could not save the look: {e}"),
        }
    }

    fn apply_look(&mut self, path: &Path) {
        let preset = match crate::presets::Preset::load(path) {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Could not read the look: {e}");
                return;
            }
        };
        self.status = self.apply_layers(&preset.layers, &preset.name);
    }

    /// Open the current clip again (proxies toggled, RAW developed again),
    /// keeping the playhead.
    fn reopen_clip(&mut self) {
        let Some(id) = self.clip else { return };
        let position = self.transport.position;
        self.select_clip(id);
        self.transport.position = position;
    }

    fn proxy_dir(&self) -> PathBuf {
        match &self.project_path {
            Some(p) => p.with_extension("proxies"),
            None => std::env::temp_dir().join(format!("facet_proxies_{}", std::process::id())),
        }
    }

    /// Queue proxies (ProRes 422 Proxy at 1/divisor size) for the selected video clips.
    fn queue_proxies(&mut self, divisor: u32) {
        let dir = self.proxy_dir();
        let mut n = 0;
        let ids: Vec<ClipId> = self.selected_clips.iter().copied().chain(self.clip).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        for id in ids {
            let Some(clip) = self.project.clip(id) else { continue };
            if facet_io::is_still(&clip.path) {
                continue;
            }
            let stem = clip.path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let output = dir.join(format!("{stem}_{id}_{divisor}.mov"));
            if self.queue.writes(&output) {
                continue;
            }
            let work = crate::render_queue::Work::Proxy { clip: id, source: clip.path.clone(), output, divisor, frames: clip.metadata.frame_count.max(1) };
            self.queue.push(format!("Proxy {stem} (1/{divisor})"), work);
            n += 1;
        }
        self.status = if n == 0 { "No video clips selected for proxies".into() } else { format!("Queued {n} prox{}", if n == 1 { "y" } else { "ies" }) };
    }

    fn tick_queue(&mut self) {
        let (finished, proxies) = self.queue.tick(&self.gpu);
        for (label, r) in finished {
            self.status = match r {
                Ok(w) if w.is_empty() => format!("{label}: done"),
                Ok(w) => format!("{label}: done ({})", w.join("; ")),
                Err(e) => format!("{label}: {e}"),
            };
        }
        for p in proxies {
            if let Some(c) = self.project.clip_mut(p.clip) {
                c.proxy = Some(p.path);
            }
            if self.clip == Some(p.clip) && self.use_proxies {
                self.reopen_clip();
            }
        }
    }

    fn queue_window(&mut self, ctx: &egui::Context) {
        if !self.show_queue {
            return;
        }
        let mut open = true;
        let mut cancel = None;
        egui::Window::new("Render queue").open(&mut open).default_width(420.0).show(ctx, |ui| {
            use crate::render_queue::State;
            if self.queue.items.is_empty() {
                ui.label(egui::RichText::new("Nothing queued. Exports and proxies wait here and run one at a time.").weak());
            }
            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                for item in &self.queue.items {
                    ui.horizontal(|ui| {
                        match &item.state {
                            State::Waiting(_) => {
                                ui.label("⏳");
                            }
                            State::Running(job, _) => {
                                ui.add(egui::ProgressBar::new(job.progress()).desired_width(90.0).show_percentage());
                            }
                            State::Done(Ok(_)) => {
                                ui.label(egui::RichText::new("✔").color(Color32::from_rgb(120, 200, 120)));
                            }
                            State::Done(Err(_)) => {
                                ui.label(egui::RichText::new("✖").color(Color32::from_rgb(230, 110, 90)));
                            }
                            State::Moving => {}
                        }
                        let r = ui.label(&item.label);
                        let tip = match &item.state {
                            State::Done(Err(e)) => format!("{}\n{e}", item.output.display()),
                            _ => item.output.display().to_string(),
                        };
                        r.on_hover_text(tip);
                        if matches!(item.state, State::Waiting(_) | State::Running(..)) && ui.small_button("Cancel").clicked() {
                            cancel = Some(item.id);
                        }
                    });
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                let label = if self.queue.paused { "Resume" } else { "Pause" };
                if ui.button(label).on_hover_text("Pausing lets the running job finish").clicked() {
                    self.queue.paused = !self.queue.paused;
                }
                if ui.button("Clear finished").clicked() {
                    self.queue.clear_finished();
                }
            });
        });
        if let Some(id) = cancel {
            self.queue.cancel(id);
        }
        self.show_queue = open;
    }

    fn select_clip(&mut self, id: ClipId) {
        self.reader = None;
        self.source = None;
        self.preview = None;
        self.show_preview = false;
        self.full_dirty = false;
        self.uploaded = None;
        self.clip = Some(id);
        if !self.selected_clips.contains(&id) {
            self.selected_clips = [id].into();
        }
        if self.editing_group().is_none() {
            self.edit_group = false;
        }
        self.transport = Transport { position: 0.0, speed: 0, looping: self.transport.looping };
        self.selected_layer = self.project.grade(id).and_then(|g| g.layers.first()).map(|l| l.id);
        let Some(clip) = self.project.clip(id) else { return };
        self.still = facet_io::is_still(&clip.path).then(|| facet_image::probe(&clip.path).ok()).flatten();
        if let Some(note) = self.still.as_ref().and_then(|s| s.icc_note.clone()) {
            self.status = format!("Embedded profile not used ({note}); choose the input transform manually");
        }
        // A proxy keeps its source's frame numbering and signal, at a smaller
        // size: grain is scaled to keep its size in source pixels.
        let proxy = clip.proxy.as_ref().filter(|p| self.use_proxies && p.exists());
        let path = proxy.unwrap_or(&clip.path);
        // The cache keys frames by source: proxy frames must not pass for the source's.
        let source = if proxy.is_some() { id | 1 << 63 } else { id };
        match ClipReader::open_with(path, source, self.cache.clone(), &raw_options(&clip.raw, false)) {
            Ok(r) => {
                let i = r.info();
                let keep = self.status.starts_with("Embedded profile not used");
                if !keep {
                    self.status = format!("{}  {}x{}  {:.3} fps  {} frames  {}", clip.path.file_name().unwrap_or_default().to_string_lossy(), i.width, i.height, i.fps(), i.frame_count, i.codec);
                }
                let scale = if proxy.is_some() && clip.metadata.width > 0 { (i.width as f32 / clip.metadata.width as f32).min(1.0) } else { 1.0 };
                if scale != self.pixel_scale {
                    self.pixel_scale = scale;
                    self.last_program = None;
                }
                self.reader = Some(r);
            }
            Err(e) => self.status = format!("Could not read {}: {e}", clip.path.display()),
        }
        self.needs_render = true;
    }

    /// "Open in Facet" from a host editor (Prism): take in its timeline and
    /// keep the grades in the project it names, which it watches (live link).
    fn open_timeline(&mut self, path: &Path) {
        let t = match facet_project::link::TimelineFile::load(path) {
            Ok(t) => t,
            Err(e) => {
                self.status = format!("Could not read the timeline {}: {e}", path.display());
                return;
            }
        };
        if t.project.exists() {
            self.open_project(&t.project);
        } else {
            self.project = Project::default();
            self.history.clear();
        }
        let before = self.project.clone();
        let first = self.project.clips.is_empty();
        let added = self.project.apply_timeline(&t, |p| probe_media(p).ok().map(|(input, meta, _)| (input, meta)));
        if first && !self.project.clips.is_empty() {
            self.project.output_transform = OutputTransform::Rec709;
        }
        let missing = t.clips.iter().filter(|c| self.project.clip_for_media(&c.media).is_none()).count();
        self.history.record("Open timeline", &before, &self.project);
        match self.project.save(&t.project) {
            Ok(()) => self.project_path = Some(t.project.clone()),
            Err(e) => self.status = format!("Could not save {}: {e}", t.project.display()),
        }
        if let Some(id) = self.project.clips.first().map(|c| c.id) {
            self.select_clip(id);
        }
        self.status = format!(
            "Opened {} from {}: {} clip(s), {} new{}. Saves update {}.",
            t.sequence,
            t.source,
            self.project.clips.len(),
            added.len(),
            if missing > 0 { format!(", {missing} source(s) could not be read") } else { String::new() },
            t.source
        );
    }

    fn open_project(&mut self, path: &Path) {
        match Project::load(path) {
            Ok(p) => {
                self.project = p;
                self.project_path = Some(path.to_path_buf());
                self.history.clear();
                if let Some(id) = self.project.clips.first().map(|c| c.id) {
                    self.select_clip(id);
                }
                self.status = format!("Opened {}", path.display());
            }
            Err(e) => self.status = format!("Could not open project: {e}"),
        }
    }

    fn save_project(&mut self, save_as: bool) {
        let path = match (&self.project_path, save_as) {
            (Some(p), false) => Some(p.clone()),
            _ => rfd::FileDialog::new().add_filter("Facet project", &[facet_project::EXTENSION]).set_file_name("Untitled.facet").save_file(),
        };
        if let Some(path) = path {
            if self.project.name == "Untitled" {
                self.project.name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            }
            match self.project.save(&path) {
                Ok(()) => {
                    self.status = format!("Saved {}", path.display());
                    self.project_path = Some(path);
                }
                Err(e) => self.status = format!("Save failed: {e}"),
            }
        }
    }

    /// The prepared input transform for a clip, resolving an embedded profile.
    /// A clip's geometry and resolved lens correction (None: the source as is).
    fn clip_geometry(&self, clip: &facet_project::Clip) -> Option<crate::clip_strip::ClipGeometry> {
        facet_render::clip_geometry(clip)
    }

    /// Profile and RAW details of any clip's still (probed once per path).
    fn still_info(&mut self, clip: &facet_project::Clip) -> Option<StillInfo> {
        if self.clip == Some(clip.id) {
            return self.still.clone();
        }
        if !facet_io::is_still(&clip.path) {
            return None;
        }
        self.still_infos.entry(clip.path.clone()).or_insert_with(|| facet_image::probe(&clip.path).ok()).clone()
    }

    fn input_stage(&self, clip: &facet_project::Clip) -> InputStage {
        input_stage_for(&self.project, clip, self.still.as_ref())
    }

    /// The group the current clip belongs to, when the layer list edits it.
    fn editing_group(&self) -> Option<facet_project::GroupId> {
        if !self.edit_group {
            return None;
        }
        self.current_clip().and_then(|c| c.group).filter(|g| self.project.group(*g).is_some())
    }

    /// The grade the layer list edits: the clip's own, or its group's.
    fn grade_mut(&mut self) -> Option<&mut Grade> {
        let id = self.clip?;
        match self.editing_group() {
            Some(g) => self.project.group_mut(g).map(|g| &mut g.grade),
            None => Some(self.project.grade_mut(id)),
        }
    }

    /// A layer of the current clip or of its group (layer ids are unique).
    fn layer(&self, id: u64) -> Option<&Layer> {
        let clip = self.current_clip()?;
        let own = self.project.grade(clip.id).and_then(|g| g.layers.iter().find(|l| l.id == id));
        own.or_else(|| clip.group.and_then(|g| self.project.group(g)).and_then(|g| g.grade.layers.iter().find(|l| l.id == id)))
    }

    fn layer_mut(&mut self, id: u64) -> Option<&mut Layer> {
        let clip = self.clip?;
        let group = self.project.clip(clip).and_then(|c| c.group);
        if self.project.grade(clip).map(|g| g.layers.iter().any(|l| l.id == id)).unwrap_or(false) {
            return self.project.grade_mut(clip).layers.iter_mut().find(|l| l.id == id);
        }
        self.project.group_mut(group?)?.grade.layers.iter_mut().find(|l| l.id == id)
    }

    fn add_layer(&mut self, ops: Vec<Operation>) {
        let id = self.project.alloc_id();
        let Some(g) = self.grade_mut() else { return };
        let n = g.layers.len() + 1;
        g.layers.push(Layer { id, name: format!("Layer {n}"), operations: ops, ..Default::default() });
        self.selected_layer = Some(id);
    }

    /// Match the current clip's look to another clip (its graded middle frame)
    /// or to any image, as a new editable layer on the clip.
    // TODO(v0.3): group layers apply after the clip's own; the match layer is
    // measured after them but sits before them.
    fn match_to(&mut self, reference: MatchSource) {
        let (Some(clip_id), Some(reader)) = (self.clip, &self.reader) else { return };
        let index = self.current_frame();
        let Some(frame) = reader.get(index) else {
            self.status = "The current frame is not decoded yet".into();
            return;
        };
        let small = |f: facet_core::frame::Frame| {
            let k = f.width.div_ceil(320).max(1);
            if k > 1 {
                f.downscale(k)
            } else {
                f
            }
        };
        let (ref_px, name) = match &reference {
            MatchSource::Clip(id) => {
                let Some(clip) = self.project.clip(*id).cloned() else { return };
                let Some(f) = crate::clip_strip::decode_thumbnail(&clip.path, clip.metadata.frame_count) else {
                    self.status = format!("Could not decode {}", clip.path.display());
                    return;
                };
                let info = self.still_info(&clip);
                let input = input_stage_for(&self.project, &clip, info.as_ref());
                let grade = self.project.effective_grade(*id, clip.metadata.frame_count / 2);
                let px = crate::clip_strip::working_pixels(&small(f), &input, &grade, self.clip_geometry(&clip).as_ref());
                (px, clip.path.file_stem().unwrap_or_default().to_string_lossy().into_owned())
            }
            MatchSource::Image(path) => match facet_image::load(path) {
                Ok(still) => {
                    let input = if still.info.float { InputTransform::LinearRec709.prepare() } else { InputTransform::IccProfile.prepare_with(still.info.icc_input.as_ref()) };
                    let px = crate::clip_strip::working_pixels(&small(still.frame), &input, &Grade::default(), None);
                    (px, path.file_stem().unwrap_or_default().to_string_lossy().into_owned())
                }
                Err(e) => {
                    self.status = format!("Could not open {}: {e}", path.display());
                    return;
                }
            },
        };
        let Some(clip) = self.project.clip(clip_id).cloned() else { return };
        let input = self.input_stage(&clip);
        let grade = self.project.effective_grade(clip_id, index);
        let target = crate::clip_strip::working_pixels(&small((*frame).clone()), &input, &grade, self.clip_geometry(&clip).as_ref());
        let mut layer = facet_core::matching::match_layer(&target, &facet_core::matching::stats(&ref_px));
        layer.id = self.project.alloc_id();
        layer.name = format!("Match: {name}");
        let id = layer.id;
        self.project.grade_mut(clip_id).layers.push(layer);
        self.edit_group = false;
        self.selected_layer = Some(id);
        self.status = format!("Matched to {name}: the new layer is editable like any other");
    }

    /// One click neutral starting point: exposure, white balance and
    /// contrast measured on the ungraded current frame, added as the first
    /// layer so the rest of the grade builds on it.
    fn auto_balance(&mut self) {
        let (Some(clip_id), Some(reader)) = (self.clip, &self.reader) else { return };
        let Some(frame) = reader.get(self.current_frame()) else {
            self.status = "The current frame is not decoded yet".into();
            return;
        };
        let k = frame.width.div_ceil(480).max(1);
        let small = if k > 1 { frame.downscale(k) } else { (*frame).clone() };
        let Some(clip) = self.project.clip(clip_id).cloned() else { return };
        let input = self.input_stage(&clip);
        let px = crate::clip_strip::working_pixels(&small, &input, &Grade::default(), self.clip_geometry(&clip).as_ref());
        let b = facet_core::assist::analyse(&px);
        let mut layer = facet_core::assist::balance_layer(&b);
        layer.id = self.project.alloc_id();
        let id = layer.id;
        self.project.grade_mut(clip_id).layers.insert(0, layer);
        self.edit_group = false;
        self.selected_layer = Some(id);
        self.status = format!(
            "Auto balance: {:+.2} stops, contrast {:.2}, white balance from {}. The first layer is editable like any other.",
            b.exposure,
            b.contrast,
            if b.from_neutrals { "neutral surfaces" } else { "the whole frame" }
        );
    }

    /// Scene match across the whole sequence: split the clips (in order)
    /// into scenes, then match every shot to its scene's hero. The current
    /// clip is the hero of its scene; other scenes use their most typical
    /// shot. Each match is an editable layer; running it again replaces them.
    fn scene_match(&mut self) {
        const PREFIX: &str = "Scene match: ";
        let clips: Vec<facet_project::Clip> = self.project.clips.clone();
        if clips.len() < 2 {
            self.status = "Scene match needs at least two clips".into();
            return;
        }
        let mut px = Vec::new();
        for clip in &clips {
            let Some(f) = crate::clip_strip::decode_thumbnail(&clip.path, clip.metadata.frame_count) else {
                self.status = format!("Scene match: could not decode {}", clip.path.display());
                return;
            };
            let k = f.width.div_ceil(320).max(1);
            let f = if k > 1 { f.downscale(k) } else { f };
            let info = self.still_info(clip);
            let input = input_stage_for(&self.project, clip, info.as_ref());
            let mut grade = self.project.effective_grade(clip.id, clip.metadata.frame_count / 2);
            grade.layers.retain(|l| !l.name.starts_with(PREFIX));
            px.push(crate::clip_strip::working_pixels(&f, &input, &grade, self.clip_geometry(clip).as_ref()));
        }
        let feats: Vec<_> = px.iter().map(|p| facet_core::scenes::features(p)).collect();
        let scenes = facet_core::scenes::detect_scenes(&feats, facet_core::scenes::SCENE_THRESHOLD);
        let current = self.clip.and_then(|id| clips.iter().position(|c| c.id == id));
        let mut matched = 0;
        for scene in &scenes {
            let hero = match current {
                Some(c) if scene.contains(&c) => c,
                _ => facet_core::scenes::hero(&feats, scene.clone()),
            };
            let reference = facet_core::matching::stats(&px[hero]);
            let hero_name = clips[hero].path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            for i in scene.clone() {
                let layers = &mut self.project.grade_mut(clips[i].id).layers;
                layers.retain(|l| !l.name.starts_with(PREFIX));
                if i == hero {
                    continue;
                }
                let mut layer = facet_core::matching::match_layer(&px[i], &reference);
                layer.name = format!("{PREFIX}{hero_name}");
                layer.id = self.project.alloc_id();
                self.project.grade_mut(clips[i].id).layers.push(layer);
                matched += 1;
            }
        }
        self.edit_group = false;
        self.needs_render = true;
        self.status = format!("Scene match: {} scene(s), {matched} shot(s) matched to their scene's hero. Each match is an editable layer.", scenes.len());
    }

    /// Match shoot: one look for every photo and clip in the project. The
    /// current clip's look moves into a shared group; each other shot gets
    /// a layer, before the look, that brings its own picture (ungraded but
    /// for its own layers) to the hero's, so the look lands the same on a
    /// RAW photo and on log footage. Editing the look changes every shot;
    /// running it again re-measures.
    fn match_shoot(&mut self) {
        use facet_project::SHOOT_MATCH;
        let Some(hero) = self.clip else { return };
        let Some((group, members)) = self.project.share_look(hero) else { return };
        // A shot's picture before the shared look: its input, then its own layers.
        let picture = |app: &mut Self, id| -> Result<Vec<[f32; 3]>, String> {
            let clip = app.project.clip(id).cloned().ok_or("no clip")?;
            let f = crate::clip_strip::decode_thumbnail(&clip.path, clip.metadata.frame_count).ok_or_else(|| format!("could not decode {}", clip.path.display()))?;
            let k = f.width.div_ceil(320).max(1);
            let f = if k > 1 { f.downscale(k) } else { f };
            let info = app.still_info(&clip);
            let input = input_stage_for(&app.project, &clip, info.as_ref());
            let own = app.project.grade(id).cloned().unwrap_or_default().at(clip.metadata.frame_count / 2);
            Ok(crate::clip_strip::working_pixels(&f, &input, &own, app.clip_geometry(&clip).as_ref()))
        };
        let reference = match picture(self, hero) {
            Ok(px) => facet_core::matching::stats(&px),
            Err(e) => {
                self.status = format!("Match shoot: {e}");
                return;
            }
        };
        let hero_name = self.project.clip(hero).map(|c| c.path.file_stem().unwrap_or_default().to_string_lossy().into_owned()).unwrap_or_default();
        let mut failed = Vec::new();
        for &id in &members {
            match picture(self, id) {
                Ok(px) => {
                    let mut layer = facet_core::matching::match_layer(&px, &reference);
                    layer.name = format!("{SHOOT_MATCH}{hero_name}");
                    layer.id = self.project.alloc_id();
                    self.project.grade_mut(id).layers.push(layer);
                }
                Err(e) => failed.push(e),
            }
        }
        let others = self.project.clips.iter().filter(|c| c.id != hero && c.group != Some(group)).count();
        self.edit_group = true;
        self.needs_render = true;
        self.status = format!(
            "Match shoot: {} shot(s) share {hero_name}'s look (edit it under Group){}{}",
            members.len() - failed.len(),
            if others > 0 { format!("; {others} clip(s) in other groups left as they are") } else { String::new() },
            if failed.is_empty() { String::new() } else { format!("; {}", failed.join("; ")) }
        );
    }

    /// Append suggested look layers to the current clip's grade.
    fn add_look(&mut self, mut layers: Vec<facet_core::Layer>, from: &str) {
        let Some(clip_id) = self.clip else { return };
        let n = layers.len();
        let mut last = None;
        for l in &mut layers {
            l.id = self.project.alloc_id();
            last = Some(l.id);
        }
        self.project.grade_mut(clip_id).layers.extend(layers);
        self.edit_group = false;
        self.selected_layer = last;
        self.status = format!("Look from {from}: {n} layer(s) added, each editable like any other");
    }

    fn look_from_image(&mut self, path: &Path) {
        let (Some(clip_id), Some(reader)) = (self.clip, &self.reader) else { return };
        let index = self.current_frame();
        let Some(frame) = reader.get(index) else {
            self.status = "The current frame is not decoded yet".into();
            return;
        };
        let small = |f: facet_core::frame::Frame| {
            let k = f.width.div_ceil(320).max(1);
            if k > 1 {
                f.downscale(k)
            } else {
                f
            }
        };
        let reference = match facet_image::load(path) {
            Ok(still) => {
                let input = if still.info.float { InputTransform::LinearRec709.prepare() } else { InputTransform::IccProfile.prepare_with(still.info.icc_input.as_ref()) };
                crate::clip_strip::working_pixels(&small(still.frame), &input, &Grade::default(), None)
            }
            Err(e) => {
                self.status = format!("Could not open {}: {e}", path.display());
                return;
            }
        };
        let Some(clip) = self.project.clip(clip_id).cloned() else { return };
        let input = self.input_stage(&clip);
        let grade = self.project.effective_grade(clip_id, index);
        let target = crate::clip_strip::working_pixels(&small((*frame).clone()), &input, &grade, self.clip_geometry(&clip).as_ref());
        let layers = facet_core::looks::from_reference(&target, &reference);
        self.add_look(layers, &path.file_name().unwrap_or_default().to_string_lossy());
    }

    fn import_lut(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Cube LUT", &["cube"]).pick_file() else { return };
        let lut = match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| Lut::parse_cube(&t).map_err(|e| e.to_string())) {
            Ok(l) => l,
            Err(e) => {
                self.status = format!("Could not read LUT: {e}");
                return;
            }
        };
        let op = Operation::Lut(LutOp { source: path.display().to_string(), space: LutSpace::Rec709, lut: Arc::new(lut) });
        let sel = self.selected_layer;
        let added = self.grade_mut().and_then(|g| g.layers.iter_mut().find(|l| Some(l.id) == sel)).map(|l| l.operations.push(op.clone())).is_some();
        if !added {
            self.add_layer(vec![op]);
        }
        self.status = format!("Imported {}", path.display());
    }

    fn export_lut(&mut self, size: u32) {
        let Some(clip) = self.current_clip().cloned() else { return };
        let grade = self.project.grade(clip.id).cloned().unwrap_or_default();
        let stem = clip.path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let Some(path) = rfd::FileDialog::new().add_filter("Cube LUT", &["cube"]).set_file_name(format!("{stem}_{size}.cube")).save_file() else { return };
        let title = format!("Facet {stem}: {} to {}", clip.input_transform.label(), self.project.output_transform.label());
        let lut = export::bake_lut(&self.input_stage(&clip), &grade, self.project.output_transform, size, &title);
        self.status = match std::fs::write(&path, lut.to_cube()) {
            Ok(()) => format!("Wrote {size} point LUT to {}", path.display()),
            Err(e) => format!("Could not write LUT: {e}"),
        };
    }

    fn start_export(&mut self) {
        let Some(clip) = self.current_clip().cloned() else { return };
        let target = if self.still.is_some() { ExportTarget::Still(self.export_dialog.still.clone()) } else { ExportTarget::Video(self.export_dialog.codec) };
        let (label, ext) = match &target {
            ExportTarget::Still(o) => (o.format.label(), o.format.extension()),
            ExportTarget::Video(c) => (c.label(), c.extension()),
        };
        let stem = clip.path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let Some(output) = rfd::FileDialog::new().add_filter(label, &[ext]).set_file_name(format!("{stem}_graded.{ext}")).save_file() else { return };
        if output == clip.path {
            self.status = "Refusing to overwrite the source clip".into();
            return;
        }
        let req = ExportRequest {
            source: clip.path.clone(),
            output,
            input: self.input_stage(&clip),
            grade: self.project.combined_grade(clip.id),
            transform: self.project.output_transform,
            target,
            frame_count: clip.metadata.frame_count.max(1),
            geometry: self.clip_geometry(&clip),
            raw: raw_options(&clip.raw, false),
            resize: Default::default(),
            smart: self.smart.models(),
            effects: clip.effects.clone(),
            follow_subject: false,
        };
        if self.queue.writes(&req.output) {
            self.status = format!("{} is already in the render queue", req.output.display());
            return;
        }
        self.queue.push(format!("Export {stem}"), crate::render_queue::Work::Export(Box::new(req)));
        self.status = format!("Added {stem} to the render queue");
        self.export_dialog.open = false;
    }

    // ---- geometry and lens ------------------------------------------------------------

    fn geometry_ui(&mut self, ui: &mut egui::Ui, clip_id: ClipId) {
        let (sw, sh) = self.source.as_ref().map(|s| (s.width(), s.height())).or_else(|| self.project.clip(clip_id).map(|c| (c.metadata.width, c.metadata.height))).unwrap_or((1920, 1080));
        let crop_aspect = &mut self.crop_aspect;
        let lens_query = &mut self.lens_query;
        let Some(clip) = self.project.clip_mut(clip_id) else { return };
        egui::CollapsingHeader::new(if clip.geometry.is_identity() { "Crop and rotate" } else { "Crop and rotate ●" }).id_salt("geometry").show(ui, |ui| {
            let g = &mut clip.geometry;
            let before = *g;
            ui.horizontal(|ui| {
                if ui.button("↺").on_hover_text("Rotate left").clicked() {
                    g.rotate = (g.rotate + 3) % 4;
                    g.crop = [0.0, 0.0, 1.0, 1.0];
                }
                if ui.button("↻").on_hover_text("Rotate right").clicked() {
                    g.rotate = (g.rotate + 1) % 4;
                    g.crop = [0.0, 0.0, 1.0, 1.0];
                }
                ui.toggle_value(&mut g.flip_h, "Flip ↔");
                ui.toggle_value(&mut g.flip_v, "Flip ↕");
                if ui.small_button("Reset").clicked() {
                    *g = Default::default();
                    *crop_aspect = None;
                }
            });
            let presets: [(&str, Option<f32>); 8] =
                [("Free", None), ("Original", Some(0.0)), ("1:1", Some(1.0)), ("4:5", Some(0.8)), ("3:2", Some(1.5)), ("16:9", Some(16.0 / 9.0)), ("1.85", Some(1.85)), ("2.39", Some(2.39))];
            let label = presets.iter().find(|p| p.1 == *crop_aspect).map(|p| p.0).unwrap_or("Free");
            let mut changed_aspect = false;
            egui::ComboBox::from_label("Aspect").selected_text(label).show_ui(ui, |ui| {
                for (name, a) in presets {
                    changed_aspect |= ui.selectable_value(crop_aspect, a, name).changed();
                }
            });
            let straighten = ui.add(egui::Slider::new(&mut g.straighten, -45.0..=45.0).text("straighten °"));
            if straighten.double_clicked() {
                g.straighten = 0.0;
            }
            // A fixed aspect, or straightening, keeps the crop inside the picture.
            let (ow, oh) = g.oriented_size(sw, sh);
            // "Original" is the picture's own shape after any quarter turns.
            let aspect = crop_aspect.map(|a| if a == 0.0 { ow as f32 / oh as f32 } else { a });
            if (changed_aspect || straighten.changed() || g.rotate != before.rotate) && (aspect.is_some() || g.straighten != 0.0) {
                g.crop = g.constrained_crop(sw, sh, aspect);
            }
            ui.label(egui::RichText::new("Crop (fraction of the picture)").small().weak());
            let c = &mut g.crop;
            ui.add(egui::Slider::new(&mut c[2], 0.05..=1.0).text("width"));
            if let Some(a) = aspect {
                c[3] = (c[2] * ow as f32 / a / oh as f32).min(1.0);
                c[2] = c[3] * oh as f32 * a / ow as f32;
            } else {
                ui.add(egui::Slider::new(&mut c[3], 0.05..=1.0).text("height"));
            }
            let (max_x, max_y) = ((1.0 - c[2]).max(0.0), (1.0 - c[3]).max(0.0));
            ui.add(egui::Slider::new(&mut c[0], 0.0..=max_x).text("left"));
            ui.add(egui::Slider::new(&mut c[1], 0.0..=max_y).text("top"));
            c[0] = c[0].clamp(0.0, max_x);
            c[1] = c[1].clamp(0.0, max_y);
            let (w, h) = g.output_size(sw, sh);
            ui.label(egui::RichText::new(format!("Output {w} x {h}")).small().weak());
        });
        egui::CollapsingHeader::new(match &clip.lens {
            Some(l) if l.enabled => "Lens correction ●",
            _ => "Lens correction",
        })
        .id_salt("lens")
        .show(ui, |ui| {
            let db = facet_lens::LensDb::bundled();
            match &mut clip.lens {
                None => {
                    ui.label(egui::RichText::new("No profile. Search the lens database:").small());
                }
                Some(l) => {
                    ui.checkbox(&mut l.enabled, egui::RichText::new(&l.lens_id).strong());
                    ui.add_enabled_ui(l.enabled, |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut l.distortion, "Distortion");
                            ui.checkbox(&mut l.tca, "Chromatic aberration");
                            ui.checkbox(&mut l.vignetting, "Vignetting");
                        });
                        let range = db.lens_by_id(&l.lens_id).and_then(|p| p.focal_range()).unwrap_or((1.0, 1000.0));
                        ui.add(egui::Slider::new(&mut l.focal_length, range.0..=range.1.max(range.0 + 0.1)).text("focal length mm"));
                        let mut ap = l.aperture.unwrap_or(8.0);
                        if ui.add(egui::Slider::new(&mut ap, 0.95..=32.0).logarithmic(true).text("aperture f/")).changed() {
                            l.aperture = Some(ap);
                        }
                        ui.add(egui::Slider::new(&mut l.amount, 0.0..=1.0).text("amount"));
                    });
                }
            }
            ui.horizontal(|ui| {
                ui.label("Lens");
                ui.add(egui::TextEdit::singleline(lens_query).hint_text("e.g. 24-70 2.8").desired_width(150.0));
            });
            if lens_query.trim().len() >= 2 {
                for lens in db.search(lens_query, 8) {
                    if ui.small_button(lens.id()).clicked() {
                        let focal = lens.focal_range().map(|r| r.0).unwrap_or(50.0);
                        let keep = clip.lens.clone().unwrap_or_default();
                        clip.lens = Some(facet_project::LensSettings { enabled: true, lens_id: lens.id(), focal_length: if keep.lens_id.is_empty() { focal } else { keep.focal_length }, ..keep });
                        lens_query.clear();
                    }
                }
            }
        });
    }

    // ---- clip strip and grade management ------------------------------------------

    fn clip_strip(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let defer = ctx.input(|i| i.pointer.any_down());
        let clips: Vec<facet_project::Clip> = self.project.clips.clone();
        let mut clicked: Option<(ClipId, egui::Modifiers)> = None;
        let mut menu_action: Option<StripAction> = None;
        egui::ScrollArea::horizontal().id_salt("strip").show(ui, |ui| {
            ui.horizontal(|ui| {
                for clip in &clips {
                    self.thumbs.request(clip.id, clip.path.clone(), clip.metadata.frame_count);
                    let info = self.still_info(clip);
                    let input = input_stage_for(&self.project, clip, info.as_ref());
                    let grade = self.project.effective_grade(clip.id, 0);
                    let geometry = self.clip_geometry(clip);
                    let tex = self.thumbs.texture(&ctx, clip.id, &input, &grade, self.project.output_transform, geometry, defer);
                    let selected = self.selected_clips.contains(&clip.id);
                    let current = self.clip == Some(clip.id);
                    let size = Vec2::new(crate::clip_strip::THUMB_WIDTH as f32, 90.0);
                    let (rect, resp) = ui.allocate_exact_size(size + Vec2::new(0.0, 16.0), Sense::click());
                    let img = Rect::from_min_size(rect.min, size);
                    ui.painter().rect_filled(img, 2.0, Color32::from_gray(20));
                    match tex {
                        Some(t) => {
                            let aspect = clip.metadata.width.max(1) as f32 / clip.metadata.height.max(1) as f32;
                            let fit = Vec2::new(size.x.min(size.y * aspect), size.y.min(size.x / aspect));
                            ui.painter().image(t, Rect::from_center_size(img.center(), fit), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                        }
                        None => {
                            let msg = if self.thumbs.failed(clip.id) { "unreadable" } else { "…" };
                            ui.painter().text(img.center(), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(12.0), Color32::GRAY);
                        }
                    }
                    let border = if current {
                        Color32::from_rgb(255, 200, 90)
                    } else if selected {
                        Color32::from_rgb(120, 160, 230)
                    } else {
                        Color32::from_gray(50)
                    };
                    ui.painter().rect_stroke(img, 2.0, Stroke::new(if current || selected { 2.0 } else { 1.0 }, border), StrokeKind::Inside);
                    let mut name = clip.path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                    if let Some(g) = clip.group.and_then(|g| self.project.group(g)) {
                        name = format!("[{}] {name}", g.name);
                    }
                    ui.painter().text(Pos2::new(rect.left() + 2.0, img.bottom() + 2.0), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(11.0), Color32::from_gray(200));
                    if resp.clicked() {
                        clicked = Some((clip.id, ui.input(|i| i.modifiers)));
                    }
                    resp.context_menu(|ui| {
                        if !self.selected_clips.contains(&clip.id) {
                            clicked = Some((clip.id, egui::Modifiers::NONE));
                        }
                        let n = self.selected_clips.len().max(1);
                        if ui.button("Copy grade").clicked() {
                            menu_action = Some(StripAction::Copy(clip.id));
                            ui.close();
                        }
                        if ui.add_enabled(self.clipboard.is_some(), egui::Button::new(format!("Paste grade to {n} clip(s)"))).clicked() {
                            menu_action = Some(StripAction::Paste);
                            ui.close();
                        }
                        if n > 1 && ui.button(format!("Apply this grade to {} selected", n - 1)).clicked() {
                            menu_action = Some(StripAction::ApplyFrom(clip.id));
                            ui.close();
                        }
                        ui.separator();
                        if ui.button(format!("New group from {n} clip(s)")).clicked() {
                            menu_action = Some(StripAction::NewGroup);
                            ui.close();
                        }
                        let groups: Vec<(u64, String)> = self.project.groups.iter().map(|g| (g.id, g.name.clone())).collect();
                        if !groups.is_empty() {
                            ui.menu_button("Add to group", |ui| {
                                for (id, name) in groups {
                                    if ui.button(name).clicked() {
                                        menu_action = Some(StripAction::JoinGroup(id));
                                        ui.close();
                                    }
                                }
                            });
                        }
                        if clip.group.is_some() && ui.button("Remove from group").clicked() {
                            menu_action = Some(StripAction::LeaveGroup);
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Remove from project").clicked() {
                            menu_action = Some(StripAction::Remove);
                            ui.close();
                        }
                    });
                }
            });
        });
        if self.thumbs.pending() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if let Some((id, m)) = clicked {
            if m.command || m.ctrl {
                if !self.selected_clips.remove(&id) {
                    self.selected_clips.insert(id);
                }
                if self.selected_clips.is_empty() {
                    self.selected_clips.insert(id);
                }
            } else if m.shift {
                let pos = |x: ClipId| clips.iter().position(|c| c.id == x);
                if let (Some(a), Some(b)) = (self.clip.and_then(pos), pos(id)) {
                    let (lo, hi) = (a.min(b), a.max(b));
                    self.selected_clips.extend(clips[lo..=hi].iter().map(|c| c.id));
                }
            } else {
                self.selected_clips = [id].into();
            }
            if self.clip != Some(id) && !(m.command || m.ctrl || m.shift) {
                self.select_clip(id);
            }
        }
        if let Some(a) = menu_action {
            self.strip_action(a);
        }
    }

    /// A grade copy with fresh layer ids.
    fn fresh_copy(&mut self, g: &Grade) -> Grade {
        let mut g = g.clone();
        for l in &mut g.layers {
            l.id = self.project.alloc_id();
        }
        g
    }

    fn strip_action(&mut self, a: StripAction) {
        let targets: Vec<ClipId> = self.selected_clips.iter().copied().collect();
        match a {
            StripAction::Copy(id) => {
                self.clipboard = self.project.grade(id).cloned();
                self.status = "Grade copied".into();
            }
            StripAction::Paste => {
                let Some(g) = self.clipboard.clone() else { return };
                for t in &targets {
                    let copy = self.fresh_copy(&g);
                    *self.project.grade_mut(*t) = copy;
                }
                self.status = format!("Pasted the grade to {} clip(s)", targets.len());
            }
            StripAction::ApplyFrom(src) => {
                let Some(g) = self.project.grade(src).cloned() else { return };
                let n = targets.iter().filter(|t| **t != src).count();
                for t in targets.iter().filter(|t| **t != src) {
                    let copy = self.fresh_copy(&g);
                    *self.project.grade_mut(*t) = copy;
                }
                self.status = format!("Applied the grade to {n} clip(s)");
            }
            StripAction::NewGroup => {
                let id = self.project.alloc_id();
                let name = format!("Group {}", self.project.groups.len() + 1);
                self.project.groups.push(facet_project::Group { id, name, grade: Grade::default() });
                for t in &targets {
                    if let Some(c) = self.project.clip_mut(*t) {
                        c.group = Some(id);
                    }
                }
            }
            StripAction::JoinGroup(g) => {
                for t in &targets {
                    if let Some(c) = self.project.clip_mut(*t) {
                        c.group = Some(g);
                    }
                }
            }
            StripAction::LeaveGroup => {
                for t in &targets {
                    if let Some(c) = self.project.clip_mut(*t) {
                        c.group = None;
                    }
                }
                // Groups nobody uses go away.
                let used: std::collections::HashSet<u64> = self.project.clips.iter().filter_map(|c| c.group).collect();
                self.project.groups.retain(|g| used.contains(&g.id));
                self.edit_group = false;
            }
            StripAction::Remove => {
                for t in &targets {
                    self.project.clips.retain(|c| c.id != *t);
                    self.project.grades.remove(t);
                    self.thumbs.forget(*t);
                }
                self.selected_clips.clear();
                match self.project.clips.first().map(|c| c.id) {
                    Some(first) => self.select_clip(first),
                    None => {
                        self.clip = None;
                        self.reader = None;
                        self.source = None;
                        self.preview = None;
                        self.display_tex = None;
                    }
                }
            }
        }
    }

    // ---- stills gallery ------------------------------------------------------------

    /// Where gallery images live: next to the saved project, else in the temp folder.
    fn stills_dir(&self) -> PathBuf {
        match &self.project_path {
            Some(p) => p.with_extension("stills"),
            None => std::env::temp_dir().join(format!("facet_stills_{}", std::process::id())),
        }
    }

    /// Save the viewer's current image with the clip's grade.
    fn grab_still(&mut self) {
        let (Some(clip_id), Some(src)) = (self.clip, &self.source) else { return };
        let Some(t) = self.engine.targets() else { return };
        let (w, h) = self.engine.output_size(src.width(), src.height());
        let bytes = match facet_gpu::context::read_texture(&self.gpu, &t.display, 8) {
            Ok(b) => b,
            Err(e) => {
                self.status = format!("Could not grab still: {e}");
                return;
            }
        };
        let halves: Vec<u16> = bytemuck::pod_collect_to_vec(&bytes);
        // Gallery images are display references: keep them to 1920 wide.
        let k = w.div_ceil(1920).max(1);
        let (gw, gh) = (w / k, h / k);
        let mut rgb = Vec::with_capacity((gw * gh * 3) as usize);
        for y in 0..gh {
            for x in 0..gw {
                let i = (((y * k) * w + x * k) * 4) as usize;
                for c in 0..3 {
                    rgb.push((f16_to_f32(halves[i + c]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                }
            }
        }
        let id = self.project.alloc_id();
        let dir = self.stills_dir();
        let file = dir.join(format!("still_{id}.png"));
        let saved = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|_| image::save_buffer(&file, &rgb, gw, gh, image::ColorType::Rgb8).map_err(|e| e.to_string()));
        if let Err(e) = saved {
            self.status = format!("Could not save still: {e}");
            return;
        }
        let frame = self.current_frame();
        let name = format!("{} {}", self.current_clip().and_then(|c| c.path.file_stem()).unwrap_or_default().to_string_lossy(), frame + 1);
        let grade = self.project.grade(clip_id).cloned().unwrap_or_default();
        self.project.stills.push(facet_project::GalleryStill { id, name, clip: clip_id, frame, grade, image: file.display().to_string() });
        self.status = "Still grabbed".into();
    }

    fn gallery_texture(&mut self, ctx: &egui::Context, still: &facet_project::GalleryStill) -> Option<egui::TextureId> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.gallery_tex.entry(still.id) {
            let img = image::open(&still.image).ok()?.to_rgb8();
            let (w, h) = img.dimensions();
            let ci = egui::ColorImage::from_rgb([w as usize, h as usize], img.as_raw());
            slot.insert(ctx.load_texture(format!("still {}", still.id), ci, egui::TextureOptions::LINEAR));
        }
        self.gallery_tex.get(&still.id).map(|t| t.id())
    }

    fn gallery(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            widgets::section(ui, "Stills");
            if ui.add_enabled(self.source.is_some(), egui::Button::new("Grab")).on_hover_text("Save this frame and its grade to the gallery (G)").clicked() {
                self.grab_still();
            }
        });
        let ctx = ui.ctx().clone();
        let stills = self.project.stills.clone();
        let mut apply = None;
        let mut delete = None;
        for s in &stills {
            ui.push_id(s.id, |ui| {
                ui.horizontal(|ui| {
                    match self.gallery_texture(&ctx, s) {
                        Some(t) => {
                            ui.image((t, Vec2::new(64.0, 36.0)));
                        }
                        None => {
                            ui.label("missing");
                        }
                    }
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(&s.name).small());
                        ui.horizontal(|ui| {
                            let wiping = self.wipe_still == Some(s.id);
                            if ui.selectable_label(wiping, "Wipe").on_hover_text("Compare the viewer against this still").clicked() {
                                self.wipe_still = if wiping { None } else { Some(s.id) };
                                if self.wipe_still.is_some() && self.viewer.wipe.is_none() {
                                    self.viewer.wipe = Some(0.5);
                                }
                            }
                            if ui.small_button("Apply").on_hover_text("Replace the selected clips' grades with this still's").clicked() {
                                apply = Some(s.grade.clone());
                            }
                            if ui.small_button("✕").clicked() {
                                delete = Some(s.id);
                            }
                        });
                    });
                });
            });
        }
        if let Some(g) = apply {
            let targets: Vec<ClipId> = self.selected_clips.iter().copied().collect();
            for t in targets {
                let copy = self.fresh_copy(&g);
                *self.project.grade_mut(t) = copy;
            }
        }
        if let Some(id) = delete {
            if let Some(s) = self.project.stills.iter().find(|s| s.id == id) {
                // Only files Facet made in its own stills folder.
                if Path::new(&s.image).parent() == Some(self.stills_dir().as_path()) {
                    let _ = std::fs::remove_file(&s.image);
                }
            }
            self.project.stills.retain(|s| s.id != id);
            self.gallery_tex.remove(&id);
            if self.wipe_still == Some(id) {
                self.wipe_still = None;
            }
        }
    }

    // ---- rendering ----------------------------------------------------------

    fn frame_count(&self) -> u64 {
        self.reader.as_ref().map(|r| r.info().frame_count.max(1)).unwrap_or(1)
    }

    fn fps(&self) -> f64 {
        self.reader.as_ref().map(|r| r.info().fps()).filter(|f| *f > 0.0).unwrap_or(24.0)
    }

    fn current_frame(&self) -> u64 {
        (self.transport.position.max(0.0) as u64).min(self.frame_count() - 1)
    }

    /// Upload the wanted frame, rebuild the program if the grade changed, and
    /// render the viewer and scopes when anything changed.
    fn update_render(&mut self, pointer_down: bool) {
        let (Some(clip_id), Some(reader)) = (self.clip, &self.reader) else { return };
        let index = self.current_frame();
        let playing = self.transport.speed != 0;
        reader.request(Want { index, playing, reverse: self.transport.speed < 0 });
        // OpenFX effects changed: the frame goes through them again.
        let effects = self.project.clip(clip_id).map(|c| c.effects.clone()).unwrap_or_default();
        if self.effects_shown.as_ref().is_some_and(|(c, e)| *c == clip_id && *e != effects) {
            self.uploaded = None;
        }
        if self.uploaded != Some((clip_id, index)) {
            if let Some(frame) = reader.get(index) {
                let frame = match self.effects.apply(clip_id, &effects, &frame, index as f64) {
                    Some(Ok(f)) => Arc::new(f),
                    Some(Err(e)) => {
                        self.status = e;
                        frame
                    }
                    None => frame,
                };
                self.effects_shown = Some((clip_id, effects));
                self.source = Some(self.engine.upload(&frame, self.source.take()));
                let pixels = frame.width as u64 * frame.height as u64;
                self.preview = (self.still.is_some() && pixels > PREVIEW_PIXELS).then(|| {
                    let k = ((pixels as f64 / PREVIEW_PIXELS as f64).sqrt().ceil() as u32).max(2);
                    let engine = GradeEngine::new(self.gpu.clone());
                    let small = frame.downscale(k);
                    let scale = small.width as f32 / frame.width as f32;
                    let source = engine.upload(&small, None);
                    Preview { engine, source, tex: None, scale }
                });
                // Rebuild the program so a new preview engine gets it too.
                if self.preview.is_some() {
                    self.last_program = None;
                    self.last_geometry = None;
                }
                self.uploaded = Some((clip_id, index));
                self.needs_render = true;
            }
        }
        if let Some(e) = reader.last_error() {
            self.status = e;
        }
        let Some(clip) = self.project.clip(clip_id) else { return };
        let mut shown = self.project.effective_grade(clip_id, index);
        // Library hover preview: the item's layers on top, nothing stored.
        if let Some((_, layers)) = &self.library.hover {
            shown.layers.extend(layers.iter().enumerate().map(|(i, l)| facet_core::grade::Layer { id: u64::MAX - i as u64, ..l.clone() }));
        }
        let key = (clip_id, shown, clip.input_transform, self.project.output_transform, clip.raw);
        if self.last_program.as_ref() != Some(&key) {
            let mut cpu = Pipeline::with_input(self.input_stage(clip), &key.1, key.3);
            cpu.grade.set_pixel_scale(self.pixel_scale);
            let program = Program::new(&cpu.input, &cpu.grade, &cpu.output);
            if let Some(p) = &mut self.preview {
                let mut small = cpu.grade.clone();
                small.set_pixel_scale(p.scale);
                p.engine.set_program(Program::new(&cpu.input, &small, &cpu.output));
            }
            self.engine.set_program(program);
            self.last_program = Some(key);
            self.needs_render = true;
        }
        let geometry = self.clip_geometry(clip);
        if self.last_geometry.as_ref() != Some(&geometry) {
            self.engine.set_geometry(geometry);
            if let Some(p) = &mut self.preview {
                p.engine.set_geometry(geometry);
            }
            self.last_geometry = Some(geometry);
            self.needs_render = true;
        }
        // Smart masks: the frame's mattes from the models.
        let wanted = if key_uses_smart(&self.last_program) {
            let frame = reader.get(index);
            match frame {
                Some(f) => {
                    let input = self.input_stage(clip);
                    let needs = self.last_program.as_ref().map(|k| k.1.smart_needs()).unwrap_or_default();
                    self.smart.mattes(clip_id, index, &f, &input, geometry.as_ref(), needs, self.transport.speed != 0)
                }
                None => self.mattes_bound.clone(),
            }
        } else {
            None
        };
        if self.smart.busy() {
            self.wake_for_mattes = true;
        }
        if wanted.as_ref().map(Arc::as_ptr) != self.mattes_bound.as_ref().map(Arc::as_ptr) {
            self.engine.set_mattes(wanted.as_deref());
            if let Some(p) = &mut self.preview {
                p.engine.set_mattes(wanted.as_deref());
            }
            self.mattes_bound = wanted;
            self.needs_render = true;
        }
        // Matte view: the selected layer's mask, as an index among enabled layers.
        let matte = if self.viewer.matte {
            let layers = &self.last_program.as_ref().map(|k| k.1.layers.clone()).unwrap_or_default();
            layers.iter().filter(|l| l.enabled).position(|l| Some(l.id) == self.selected_layer).map(|i| i as u32)
        } else {
            None
        };
        let frame_no = index as u32;
        // Wiping against a gallery still: the GPU renders the graded frame
        // everywhere and the viewer paints the still over the left part.
        let wipe = if self.wipe_still.is_some() { None } else { self.viewer.wipe };
        let view_for = |width: u32| ViewOptions { before: self.viewer.before, wipe_x: wipe.map(|f| (f * width as f32) as u32), flags: 0, matte, frame: frame_no };
        let Some(src) = &self.source else { return };
        let (ow, oh) = self.engine.output_size(src.width(), src.height());
        let view = view_for(ow);
        if self.last_view != Some(view) {
            self.last_view = Some(view);
            self.needs_render = true;
        }
        self.scopes.matrix = facet_scopes::matrix_for(self.project.output_transform.is_hdr());
        // OpenFX effects after the grade run on the CPU between render and display.
        let effects = self.project.clip(clip_id).map(|c| c.effects.clone()).unwrap_or_default();
        let after_fx = crate::effects::Effects::any_after(&effects);
        let out_stage = self.project.output_transform.prepare();
        // A change: render the preview now if there is one, the full frame otherwise.
        let full = if self.needs_render {
            self.needs_render = false;
            match &mut self.preview {
                Some(p) => {
                    let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                    let (pw, ph) = p.engine.output_size(p.source.width(), p.source.height());
                    let pview = view_for(pw);
                    p.engine.encode(&mut enc, &p.source, &pview);
                    if after_fx {
                        self.gpu.queue.submit([enc.finish()]);
                        if let Err(e) = Self::effects_after(&p.engine, &mut self.effects, clip_id, &effects, index, &pview, &out_stage) {
                            self.status = e;
                        }
                        enc = self.gpu.device.create_command_encoder(&Default::default());
                    }
                    let t = p.engine.targets().unwrap();
                    self.scopes.encode(&mut enc, &t.output_view, pw, ph);
                    self.gpu.queue.submit([enc.finish()]);
                    bind_texture(&self.rs, &mut p.tex, &t.display, &t.display_view);
                    self.show_preview = true;
                    self.full_dirty = true;
                    self.last_change = std::time::Instant::now();
                    false
                }
                None => true,
            }
        } else {
            // Refine to full resolution once changes have paused.
            self.full_dirty && !pointer_down && self.last_change.elapsed() >= REFINE_AFTER
        };
        if full {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.engine.encode(&mut enc, src, &view);
            if after_fx {
                self.gpu.queue.submit([enc.finish()]);
                if let Err(e) = Self::effects_after(&self.engine, &mut self.effects, clip_id, &effects, index, &view, &out_stage) {
                    self.status = e;
                }
                enc = self.gpu.device.create_command_encoder(&Default::default());
            }
            let t = self.engine.targets().unwrap();
            self.scopes.encode(&mut enc, &t.output_view, ow, oh);
            self.gpu.queue.submit([enc.finish()]);
            bind_texture(&self.rs, &mut self.display_tex, &t.display, &t.display_view);
            self.show_preview = false;
            self.full_dirty = false;
        }
    }

    /// Run an engine's rendered output through the effects that come after the
    /// grade and put the result in its output and display textures, as the
    /// shader would have shown it: the before view and matte view are left
    /// alone, and wiped columns keep the ungraded source.
    fn effects_after(
        engine: &GradeEngine,
        fx: &mut crate::effects::Effects,
        owner: ClipId,
        specs: &[facet_project::EffectSpec],
        index: u64,
        view: &ViewOptions,
        out: &facet_colour::OutputStage,
    ) -> Result<(), String> {
        if view.before || view.matte.is_some() {
            return Ok(());
        }
        let Some(t) = engine.targets() else { return Ok(()) };
        let (w, h) = (t.output.width(), t.output.height());
        let graded = engine.read_output().map_err(|e| e.to_string())?;
        let Some(after) = fx.apply_after(owner, specs, &graded, w, h, index as f64) else { return Ok(()) };
        let after = after?;
        let wipe = view.wipe_x.unwrap_or(0) as usize;
        let mut display = if wipe > 0 { engine.read_display().map_err(|e| e.to_string())? } else { vec![0.0; after.len()] };
        for (i, (d, a)) in display.chunks_exact_mut(4).zip(after.chunks_exact(4)).enumerate() {
            if i % w as usize >= wipe {
                let p = out.preview([a[0], a[1], a[2]]);
                d.copy_from_slice(&[p[0], p[1], p[2], 1.0]);
            }
        }
        engine.write_targets(&after, &display).map_err(|e| e.to_string())
    }

    /// The texture the viewer shows.
    fn viewer_texture(&self) -> Option<egui::TextureId> {
        match (&self.preview, self.show_preview) {
            (Some(p), true) => p.tex.as_ref().map(|t| t.0),
            _ => self.display_tex.as_ref().map(|t| t.0),
        }
    }

    // ---- input --------------------------------------------------------------

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if ctx.input(|i| i.modifiers.command && i.key_pressed(Key::L)) {
            self.browser.open = !self.browser.open;
            if self.browser.open && self.browser.folder.is_none() {
                if let Some(d) = self.current_clip().and_then(|c| c.path.parent().map(Path::to_path_buf)) {
                    self.browser.set_folder(d);
                }
            }
        }
        // The browser uses arrows and digits for selection and ratings.
        if self.browser.open {
            return;
        }
        let presses = std::mem::take(&mut self.panel_presses);
        let jog = std::mem::take(&mut self.panel_jog);
        let (mut undo, mut redo, mut space, j, k, l, mut left, mut right, home, end, mut b, w, f, one, s) = ctx.input(|i| {
            let cmd = i.modifiers.command;
            (
                cmd && !i.modifiers.shift && i.key_pressed(Key::Z),
                cmd && (i.modifiers.shift && i.key_pressed(Key::Z) || i.key_pressed(Key::Y)),
                i.key_pressed(Key::Space),
                i.key_pressed(Key::J),
                i.key_pressed(Key::K),
                i.key_pressed(Key::L),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
                !cmd && i.key_pressed(Key::B),
                !cmd && i.key_pressed(Key::W),
                !cmd && i.key_pressed(Key::F),
                !cmd && i.key_pressed(Key::Num1),
                cmd && i.key_pressed(Key::S),
            )
        });
        if ctx.input(|i| !i.modifiers.command && i.key_pressed(Key::G)) {
            self.grab_still();
        }
        use facet_panels::Button as PB;
        for p in presses {
            match p {
                PB::Undo => undo = true,
                PB::Redo => redo = true,
                PB::PlayPause => space = true,
                PB::NextFrame => right = true,
                PB::PreviousFrame => left = true,
                PB::Bypass => b = true,
                _ => {}
            }
        }
        if jog != 0 {
            self.transport.speed = 0;
            self.transport.position = (self.transport.position.floor() + jog as f64).clamp(0.0, (self.frame_count() - 1) as f64);
        }
        if undo {
            if let Some(p) = self.history.undo(&self.project) {
                self.restore(p);
            }
        }
        if redo {
            if let Some(p) = self.history.redo(&self.project) {
                self.restore(p);
            }
        }
        let last = (self.frame_count() - 1) as f64;
        let t = &mut self.transport;
        if space {
            t.speed = if t.speed == 0 { 1 } else { 0 };
        }
        if k {
            t.speed = 0;
        }
        if l {
            t.speed = if t.speed <= 0 { 1 } else { (t.speed * 2).min(8) };
        }
        if j {
            t.speed = if t.speed >= 0 { -1 } else { (t.speed * 2).max(-8) };
        }
        if left || right {
            t.speed = 0;
            t.position = (t.position.floor() + if right { 1.0 } else { -1.0 }).max(0.0);
        }
        if home {
            t.position = 0.0;
        }
        if end {
            t.position = last;
        }
        if b {
            self.viewer.before = !self.viewer.before;
        }
        if w {
            self.viewer.wipe = if self.viewer.wipe.is_some() { None } else { Some(0.5) };
        }
        if f {
            self.viewer.zoom = None;
            self.viewer.pan = Vec2::ZERO;
        }
        if one {
            self.viewer.zoom = Some(1.0);
            self.viewer.pan = Vec2::ZERO;
        }
        if s {
            self.save_project(false);
        }
    }

    fn restore(&mut self, p: Project) {
        let clip_changed = self.clip.map(|id| p.clip(id).map(|c| &c.path) != self.project.clip(id).map(|c| &c.path)).unwrap_or(true);
        self.project = p;
        if clip_changed {
            match self.project.clips.first().map(|c| c.id) {
                Some(id) => self.select_clip(id),
                None => {
                    self.clip = None;
                    self.reader = None;
                    self.source = None;
                }
            }
        }
    }

    fn advance_playback(&mut self, ctx: &egui::Context) {
        if self.transport.speed == 0 {
            return;
        }
        let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
        let n = self.frame_count() as f64;
        let fps = self.fps();
        let t = &mut self.transport;
        t.position += dt * fps * t.speed as f64;
        if t.position >= n {
            if t.looping {
                t.position %= n;
            } else {
                t.position = n - 1.0;
                t.speed = 0;
            }
        } else if t.position < 0.0 {
            if t.looping {
                t.position += n;
            } else {
                t.position = 0.0;
                t.speed = 0;
            }
        }
        ctx.request_repaint();
    }
}

// ---- UI ------------------------------------------------------------------------

impl eframe::App for FacetApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // Before the undo snapshot: baking is not an edit.
        self.sync_ocio();
        let before = self.project.clone();
        self.panel_events(&ctx);
        self.handle_keys(&ctx);
        self.advance_playback(&ctx);
        // Dropped files: clips, stills, projects or LUTs.
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        for p in dropped {
            match p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()) {
                Some(e) if e == facet_project::EXTENSION => self.open_project(&p),
                _ => self.import_clip(&p),
            }
        }

        egui::Panel::top("menu").show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&self.status).small());
                if let Some((label, p)) = self.queue.progress() {
                    ui.add(egui::ProgressBar::new(p).desired_width(200.0).text(label));
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
                let waiting = self.queue.waiting();
                if !self.queue.items.is_empty() && ui.small_button(if waiting > 0 { format!("Queue ({waiting} waiting)") } else { "Queue".to_string() }).clicked() {
                    self.show_queue = !self.show_queue;
                }
            });
        });
        egui::Panel::bottom("controls").default_size(330.0).resizable(true).show(ui, |ui| self.controls(ui));
        if !self.project.clips.is_empty() {
            egui::Panel::bottom("clip strip").resizable(false).show(ui, |ui| self.clip_strip(ui));
        }
        if self.show_nodes {
            egui::Panel::bottom("nodes").default_size(190.0).resizable(true).show(ui, |ui| self.nodes_panel(ui));
        }
        egui::Panel::right("scopes").default_size(440.0).resizable(true).show(ui, |ui| self.scopes_panel(ui));
        egui::Panel::left("layers").default_size(270.0).resizable(true).show(ui, |ui| self.layers_panel(ui));
        if self.browser.open {
            let action = egui::CentralPanel::default().show(ui, |ui| self.browser.ui(ui)).inner;
            if let Some(crate::browser::Action::Import(paths)) = action {
                let ids: Vec<ClipId> = paths.iter().filter_map(|p| self.add_clip(p)).collect();
                if let Some(first) = ids.first() {
                    self.selected_clips = ids.iter().copied().collect();
                    self.browser.open = false;
                    self.select_clip(*first);
                    self.selected_clips = ids.iter().copied().collect();
                    self.status = format!("Added {} to the project", ids.len());
                }
            }
        } else {
            egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::from_gray(14))).show(ui, |ui| self.viewer_panel(ui));
        }
        self.export_window(&ctx);
        self.queue_window(&ctx);
        self.panels.window(&ctx);
        self.batch_window(&ctx);
        self.sync_window(&ctx);
        self.tick_queue();
        self.tick_tracking(&ctx);

        // Undo bookkeeping: one step per discrete change, one per drag gesture
        // (a whole track is one step too).
        let dragging = ctx.input(|i| i.pointer.any_down()) || self.tracking.is_some();
        if self.project != before {
            if dragging {
                self.history.begin_gesture("Adjust", &before);
            } else if self.history.in_gesture() {
                self.history.end_gesture(&self.project);
            } else {
                self.history.record("Edit", &before, &self.project);
            }
        } else if !dragging && self.history.in_gesture() {
            self.history.end_gesture(&self.project);
        }
        if self.transport.speed != 0 || self.uploaded.map(|u| u.1) != Some(self.current_frame()) {
            ctx.request_repaint();
        }
        // Used by facet_bench to measure cold launch to first painted frame.
        if std::env::var_os("FACET_EXIT_AFTER_FIRST_FRAME").is_some() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl FacetApp {
    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open clip or still…").clicked() {
                    let mut exts: Vec<&str> = facet_io::VIDEO_EXTENSIONS.to_vec();
                    exts.extend(facet_io::STILL_EXTENSIONS);
                    if let Some(p) = rfd::FileDialog::new().add_filter("Media", &exts).pick_file() {
                        self.import_clip(&p);
                    }
                }
                if ui.button("Open project…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("Facet project", &[facet_project::EXTENSION]).pick_file() {
                        self.open_project(&p);
                    }
                }
                ui.separator();
                if ui.button("Save project   ⌘S").clicked() {
                    self.save_project(false);
                }
                if ui.button("Save project as…").clicked() {
                    self.save_project(true);
                }
                ui.separator();
                let has_clip = self.clip.is_some();
                if ui.add_enabled(has_clip, egui::Button::new("Import LUT as layer…")).clicked() {
                    self.import_lut();
                }
                if ui.add_enabled(has_clip, egui::Button::new("Export grade as 33 point .cube…")).clicked() {
                    self.export_lut(33);
                }
                if ui.add_enabled(has_clip, egui::Button::new("Export grade as 65 point .cube…")).clicked() {
                    self.export_lut(65);
                }
                ui.separator();
                let what = if self.still.is_some() { "Export image…" } else { "Export video…" };
                if ui.add_enabled(has_clip, egui::Button::new(what)).clicked() {
                    self.export_dialog.open = true;
                }
                if ui.add_enabled(!self.selected_clips.is_empty(), egui::Button::new(format!("Batch export {} selected…", self.selected_clips.len()))).clicked() {
                    self.batch.open = true;
                }
                if ui.button("Control panels…").clicked() {
                    self.panels.open = true;
                }
                if ui.button("Render queue…").clicked() {
                    self.show_queue = true;
                }
                ui.menu_button("Proxies for selected clips", |ui| {
                    if ui.button("Half size").clicked() {
                        self.queue_proxies(2);
                    }
                    if ui.button("Quarter size").clicked() {
                        self.queue_proxies(4);
                    }
                    if ui.button("Remove proxies").clicked() {
                        for id in self.selected_clips.clone() {
                            if let Some(c) = self.project.clip_mut(id) {
                                c.proxy = None;
                            }
                        }
                        self.reopen_clip();
                    }
                });
            });
            ui.menu_button("Edit", |ui| {
                if ui.add_enabled(self.clip.is_some() && self.selected_clips.len() > 1, egui::Button::new("Sync settings to selected clips…")).clicked() {
                    self.sync.open = true;
                }
                ui.separator();
                let undo = self.history.undo_label().map(|l| format!("Undo {l}   ⌘Z")).unwrap_or("Undo".into());
                if ui.add_enabled(self.history.undo_label().is_some(), egui::Button::new(undo)).clicked() {
                    if let Some(p) = self.history.undo(&self.project) {
                        self.restore(p);
                    }
                }
                let redo = self.history.redo_label().map(|l| format!("Redo {l}   ⇧⌘Z")).unwrap_or("Redo".into());
                if ui.add_enabled(self.history.redo_label().is_some(), egui::Button::new(redo)).clicked() {
                    if let Some(p) = self.history.redo(&self.project) {
                        self.restore(p);
                    }
                }
            });
            ui.menu_button("View", |ui| {
                if ui.checkbox(&mut self.browser.open, "Folder browser (⌘L)").changed() && self.browser.open && self.browser.folder.is_none() {
                    if let Some(d) = self.current_clip().and_then(|c| c.path.parent().map(Path::to_path_buf)) {
                        self.browser.set_folder(d);
                    }
                }
                ui.checkbox(&mut self.show_nodes, "Node view");
                ui.separator();
                ui.checkbox(&mut self.viewer.before, "Before (B)");
                let mut wipe = self.viewer.wipe.is_some();
                if ui.checkbox(&mut wipe, "Split wipe (W)").changed() {
                    self.viewer.wipe = wipe.then_some(0.5);
                }
                if ui.button("Fit (F)").clicked() {
                    self.viewer.zoom = None;
                    self.viewer.pan = Vec2::ZERO;
                }
                if ui.button("100% (1)").clicked() {
                    self.viewer.zoom = Some(1.0);
                    self.viewer.pan = Vec2::ZERO;
                }
                ui.separator();
                if ui.checkbox(&mut self.use_proxies, "Play proxies").on_hover_text("Exports always use the source media").changed() {
                    self.reopen_clip();
                }
                ui.separator();
                for (i, name) in ["Waveform", "RGB parade", "Vectorscope", "Histogram"].iter().enumerate() {
                    ui.checkbox(&mut self.show_scopes[i], *name);
                }
            });
        });
    }

    fn export_window(&mut self, ctx: &egui::Context) {
        if !self.export_dialog.open {
            return;
        }
        let mut open = true;
        let mut go = false;
        let still = self.still.as_ref();
        let title = if still.is_some() { "Export image" } else { "Export video" };
        let hdr = self.project.output_transform.is_hdr();
        egui::Window::new(title).open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            ui.label(format!("Output transform baked in: {}", self.project.output_transform.label()));
            let warn = |ui: &mut egui::Ui, s: &str| ui.label(egui::RichText::new(s).small().color(Color32::from_rgb(230, 180, 90)));
            match still {
                None => {
                    egui::ComboBox::from_label("Codec").selected_text(self.export_dialog.codec.label()).show_ui(ui, |ui| {
                        for c in ExportCodec::ALL {
                            ui.selectable_value(&mut self.export_dialog.codec, c, c.label());
                        }
                    });
                    if hdr && self.export_dialog.codec == ExportCodec::H264 {
                        warn(ui, "HDR needs 10 bit: choose ProRes or H.265.");
                    } else if self.project.output_transform == OutputTransform::Rec2020Pq {
                        ui.label(egui::RichText::new("HDR10: mastering display (P3 D65, 1000 nits) and measured MaxCLL/MaxFALL are written.").small().weak());
                    }
                }
                Some(info) => {
                    let o = &mut self.export_dialog.still;
                    egui::ComboBox::from_label("Format").selected_text(o.format.label()).show_ui(ui, |ui| {
                        for f in StillFormat::ALL {
                            if ui.selectable_label(o.format.same_kind(&f), f.label()).clicked() && !o.format.same_kind(&f) {
                                o.format = f;
                            }
                        }
                    });
                    match &mut o.format {
                        StillFormat::Jpeg { quality } | StillFormat::Heic { quality } | StillFormat::Webp { quality } => {
                            ui.add(egui::Slider::new(quality, 1..=100).text("quality"));
                        }
                        StillFormat::Png { sixteen_bit } => {
                            ui.checkbox(sixteen_bit, "16 bit");
                        }
                        StillFormat::Tiff16 | StillFormat::Exr => {}
                    }
                    if hdr && !matches!(o.format, StillFormat::Png { .. } | StillFormat::Tiff16 | StillFormat::Exr) {
                        warn(ui, "HDR stills export as PNG (16 bit, cICP), TIFF or EXR.");
                    }
                    ui.label(egui::RichText::new(format!("The {} ICC profile is embedded.", self.project.output_transform.label())).small().weak());
                    ui.separator();
                    let m = &info.metadata;
                    let present: Vec<&str> = [("EXIF", m.exif.is_some()), ("IPTC", m.iptc.is_some()), ("XMP", m.xmp.is_some())].iter().filter(|x| x.1).map(|x| x.0).collect();
                    ui.add_enabled_ui(!present.is_empty(), |ui| {
                        ui.checkbox(&mut o.keep_metadata, format!("Keep metadata ({})", if present.is_empty() { "none in source".to_string() } else { present.join(", ") }));
                        ui.add_enabled_ui(o.keep_metadata, |ui| {
                            ui.checkbox(&mut o.strip_location, "Remove location (GPS and place names)");
                        });
                    });
                    if m.has_location() && o.keep_metadata && !o.strip_location {
                        ui.label(egui::RichText::new("This photo contains its location.").small().color(Color32::from_rgb(230, 180, 90)));
                    }
                }
            }
            go = ui.button("Choose file and export…").clicked();
        });
        self.export_dialog.open = open;
        if go {
            self.start_export();
        }
    }

    fn layers_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            widgets::section(ui, "Clip");
            let Some(clip_id) = self.clip else {
                ui.label("Open a clip with File > Open, or drop one on the window.");
                return;
            };
            let Some(clip) = self.project.clip_mut(clip_id) else { return };
            ui.label(egui::RichText::new(clip.path.file_name().unwrap_or_default().to_string_lossy()).strong());
            let m = &clip.metadata;
            ui.label(egui::RichText::new(format!("{}x{}  {}  {}", m.width, m.height, m.codec, m.pixel_format)).small().weak());
            let profile = self.still.as_ref().and_then(|s| s.icc_input.as_ref()).map(|i| i.description.clone());
            let label = |t: InputTransform| match (t, &profile) {
                (InputTransform::IccProfile, Some(d)) => format!("Embedded profile: {d}"),
                _ => t.label().to_string(),
            };
            let mut reload = false;
            if let Some(raw) = self.still.as_ref().and_then(|s| s.raw.as_ref()) {
                reload = raw_ui(ui, raw, &mut clip.raw, &mut self.pick);
            } else {
                let spaces = &self.ocio.spaces;
                let shown = match (&clip.ocio_space, spaces.is_empty()) {
                    (Some(s), false) => format!("OCIO: {s}"),
                    _ => label(clip.input_transform),
                };
                egui::ComboBox::from_label("Input").width(190.0).selected_text(shown).show_ui(ui, |ui| {
                    if profile.is_some() && ui.selectable_label(clip.ocio_space.is_none() && clip.input_transform == InputTransform::IccProfile, label(InputTransform::IccProfile)).clicked() {
                        clip.input_transform = InputTransform::IccProfile;
                        clip.ocio_space = None;
                    }
                    for t in InputTransform::ALL {
                        if ui.selectable_label(clip.ocio_space.is_none() && clip.input_transform == t, t.label()).clicked() {
                            clip.input_transform = t;
                            clip.ocio_space = None;
                        }
                    }
                    if !spaces.is_empty() {
                        ui.separator();
                        ui.label(egui::RichText::new("OCIO config").small().weak());
                        for (name, family) in spaces {
                            let text = if family.is_empty() { name.clone() } else { format!("{name}  ({family})") };
                            if ui.selectable_label(clip.ocio_space.as_ref() == Some(name), text).clicked() {
                                clip.ocio_space = Some(name.clone());
                            }
                        }
                    }
                });
            }
            if reload {
                // Highlight recovery happens in LibRaw: develop the file again.
                self.reopen_clip();
                return;
            }
            if let Some(s) = &self.still {
                let m = &s.metadata;
                let mut parts = Vec::new();
                if m.exif.is_some() {
                    parts.push("EXIF");
                }
                if m.iptc.is_some() {
                    parts.push("IPTC");
                }
                if m.xmp.is_some() {
                    parts.push("XMP");
                }
                let loc = if m.has_location() { "  · has location" } else { "" };
                ui.label(egui::RichText::new(format!("Metadata: {}{loc}", if parts.is_empty() { "none".to_string() } else { parts.join(", ") })).small().weak());
                if let Some(n) = &s.icc_note {
                    ui.label(egui::RichText::new(format!("Profile not used: {n}")).small().color(Color32::from_rgb(230, 180, 90)));
                }
            }
            let out = &mut self.project.output_transform;
            let ocio_view = self.project.ocio.as_ref().is_some_and(|o| !o.display.is_empty());
            egui::ComboBox::from_label(if ocio_view { "Encoding" } else { "Output" })
                .width(190.0)
                .selected_text(out.label())
                .show_ui(ui, |ui| {
                    for t in OutputTransform::ALL {
                        ui.selectable_value(out, t, t.label());
                    }
                })
                .response
                .on_hover_text(if ocio_view { "The OCIO view sets the look; this is the display's encoding (and the profile written to exports)" } else { "Facet's display transform" });
            self.ocio_ui(ui);
            self.geometry_ui(ui, clip_id);
            self.effects_ui(ui, clip_id);
            self.looks_ui(ui);
            self.library_ui(ui);
            ui.separator();
            ui.horizontal(|ui| {
                widgets::section(ui, "Layers");
                if ui.button("+ Layer").on_hover_text("Add a layer with primaries").clicked() {
                    self.add_layer(vec![Operation::Primaries(Primaries::default())]);
                }
                let others: Vec<(ClipId, String)> =
                    self.project.clips.iter().filter(|c| c.id != clip_id).map(|c| (c.id, c.path.file_name().unwrap_or_default().to_string_lossy().into_owned())).collect();
                if ui.button("Auto balance").on_hover_text("Adds a first layer with a neutral starting point: exposure, white balance and contrast from the current frame").clicked() {
                    self.auto_balance();
                }
                let mut chosen = None;
                let mut scene_all = false;
                let mut shoot = false;
                ui.menu_button("Match", |ui| {
                    ui.label(egui::RichText::new("Adds an editable layer matching exposure, balance, contrast, saturation and skin").small().weak());
                    ui.menu_button("To clip", |ui| {
                        if others.is_empty() {
                            ui.label("No other clips");
                        }
                        for (id, name) in &others {
                            if ui.button(name).clicked() {
                                chosen = Some(MatchSource::Clip(*id));
                                ui.close();
                            }
                        }
                    });
                    if ui.button("Scene match (all clips)").on_hover_text("Finds the scenes in the clip order and matches every shot to its scene's hero (this clip for its own scene)").clicked() {
                        ui.close();
                        scene_all = true;
                    }
                    if ui
                        .button("Match shoot (one look)")
                        .on_hover_text("Shares this clip's look with every photo and clip in the project, through one group, and evens out each shot's exposure and balance before the look. Edit the look once and every shot follows.")
                        .clicked()
                    {
                        ui.close();
                        shoot = true;
                    }
                    if ui.button("To image…").clicked() {
                        ui.close();
                        if let Some(p) = rfd::FileDialog::new().add_filter("Image", &["jpg", "jpeg", "png", "tif", "tiff", "heic", "webp", "exr", "dng", "cr3", "nef", "arw", "raf"]).pick_file() {
                            chosen = Some(MatchSource::Image(p));
                        }
                    }
                });
                let mut look_image = None;
                let mut look_label = None;
                ui.menu_button("Look", |ui| {
                    ui.label(egui::RichText::new("Suggests a stack of editable layers").small().weak());
                    if ui.button("From image…").clicked() {
                        ui.close();
                        look_image = rfd::FileDialog::new().add_filter("Image", &["jpg", "jpeg", "png", "tif", "tiff", "heic", "webp", "exr"]).pick_file();
                    }
                    ui.separator();
                    ui.label("From a style:");
                    let r = ui.add(egui::TextEdit::singleline(&mut self.look_label).hint_text("e.g. warm faded film").desired_width(180.0));
                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !self.look_label.trim().is_empty() {
                        look_label = Some(self.look_label.clone());
                        ui.close();
                    }
                    egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                        for name in facet_core::looks::style_names() {
                            if ui.button(name).clicked() {
                                look_label = Some(name.to_string());
                                ui.close();
                            }
                        }
                    });
                });
                if let Some(p) = look_image {
                    self.look_from_image(&p);
                }
                if let Some(label) = look_label {
                    match facet_core::looks::from_label(&label) {
                        Some(layers) => self.add_look(layers, &format!("\"{label}\"")),
                        None => self.status = format!("No style in \"{label}\". Known styles: {}", facet_core::looks::style_names().join(", ")),
                    }
                }
                if let Some(c) = chosen {
                    self.match_to(c);
                }
                if scene_all {
                    self.scene_match();
                }
                if shoot {
                    self.match_shoot();
                }
            });
            if let Some(g) = self.current_clip().and_then(|c| c.group).and_then(|g| self.project.group(g)).map(|g| g.name.clone()) {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.edit_group, false, "Clip");
                    ui.selectable_value(&mut self.edit_group, true, format!("Group: {g}")).on_hover_text("Group layers apply after the clip's own, to every clip in the group");
                });
            }
            let selected = self.selected_layer;
            let mut select = None;
            let mut action: Option<(usize, i32)> = None; // (index, -1 up / +1 down / 0 delete)
            let Some(grade) = self.grade_mut() else { return };
            let n = grade.layers.len();
            // Top of the list is the last layer applied.
            for i in (0..n).rev() {
                let layer = &mut grade.layers[i];
                ui.push_id(layer.id, |ui| {
                    egui::Frame::group(ui.style()).fill(if selected == Some(layer.id) { Color32::from_gray(45) } else { Color32::from_gray(30) }).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut layer.enabled, "");
                            if ui.selectable_label(selected == Some(layer.id), &layer.name).clicked() {
                                select = Some(layer.id);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("✕").on_hover_text("Remove layer").clicked() {
                                    action = Some((i, 0));
                                }
                                if ui.add_enabled(i > 0, egui::Button::new("↓").small()).on_hover_text("Apply earlier").clicked() {
                                    action = Some((i, -1));
                                }
                                if ui.add_enabled(i + 1 < n, egui::Button::new("↑").small()).on_hover_text("Apply later").clicked() {
                                    action = Some((i, 1));
                                }
                            });
                        });
                        ui.horizontal(|ui| {
                            ui.add(egui::Slider::new(&mut layer.opacity, 0.0..=1.0).text("opacity"));
                            egui::ComboBox::from_id_salt(("blend", layer.id)).width(96.0).selected_text(layer.blend.label()).show_ui(ui, |ui| {
                                for m in facet_core::grade::BlendMode::ALL {
                                    ui.selectable_value(&mut layer.blend, m, m.label());
                                }
                            });
                        });
                        let ops: Vec<&str> = layer.operations.iter().map(|o| o.name()).collect();
                        ui.label(egui::RichText::new(if ops.is_empty() { "empty".to_string() } else { ops.join(" · ") }).small().weak());
                    });
                });
            }
            if let Some((i, a)) = action {
                match a {
                    0 => {
                        grade.layers.remove(i);
                    }
                    -1 => grade.layers.swap(i, i - 1),
                    _ => grade.layers.swap(i, i + 1),
                }
            }
            if let Some(s) = select {
                self.selected_layer = Some(s);
            }
            ui.separator();
            self.gallery(ui);
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        self.transport_bar(ui);
        ui.separator();
        let Some(_) = self.clip else { return };
        let Some(layer_id) = self.selected_layer else {
            ui.label("Select or add a layer to grade.");
            return;
        };
        let frame = self.current_frame();
        let Some(shown) = self.layer(layer_id).map(|l| l.at(frame)) else { return };
        // The controls edit the layer as it is at this frame; the edit is
        // folded back into static values or keys.
        let mut layer = shown.clone();
        let mut import_lut = false;
        let mut track_action = None;
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut layer.name).desired_width(140.0));
            ui.selectable_value(&mut self.mask_tab, false, "Operations");
            let mask_label = if layer.mask.is_active() { "Mask ●" } else { "Mask" };
            ui.selectable_value(&mut self.mask_tab, true, mask_label);
            ui.separator();
            if !self.mask_tab {
                ui.label("Add:");
                if ui.button("Primaries").clicked() {
                    layer.operations.push(Operation::Primaries(Primaries::default()));
                }
                if ui.button("Curves").clicked() {
                    layer.operations.push(Operation::Curves(Curves::default()));
                }
                if ui.button("Hue curves").clicked() {
                    layer.operations.push(Operation::HueCurves(HueCurves::default()));
                }
                if ui.button("Photo").on_hover_text("Highlights, shadows, clarity, dehaze, vibrance, vignette, grain").clicked() {
                    layer.operations.push(Operation::Photo(PhotoControls::default()));
                }
                if ui.button("Skin").on_hover_text("Skin fidelity: richness, warmth, lift and anti ash, on skin only").clicked() {
                    layer.operations.push(Operation::Skin(Default::default()));
                }
                if ui.button("LUT…").clicked() {
                    import_lut = true;
                }
                ui.separator();
                let mut on = layer.skin_protect > 0.0;
                if ui.checkbox(&mut on, "Skin Protect").on_hover_text("Skin keeps its hue and saturation through this layer; brightness changes still apply").changed() {
                    layer.skin_protect = if on { 1.0 } else { 0.0 };
                }
                if on {
                    ui.add(egui::Slider::new(&mut layer.skin_protect, 0.01..=1.0).text("strength").max_decimals(2));
                }
            }
        });
        if self.mask_tab {
            let own = self.project.grade(self.clip.unwrap_or_default()).is_some_and(|g| g.layers.iter().any(|l| l.id == layer_id));
            let mut panel = grade_ui::TrackPanel {
                mode: self.track_mode,
                available: own && self.frame_count() > 1,
                running: self.tracking.as_ref().filter(|t| t.layer == layer_id).map(|t| (t.component, t.job.forward)),
                keyed: self.layer(layer_id).map(|l| (0..l.mask.components.len()).map(|i| facet_core::tracker::shape_is_keyed(l, i)).collect()).unwrap_or_default(),
                action: None,
            };
            let (smart_kinds, smart_note) = (self.smart.kinds(), self.smart.describe());
            grade_ui::mask_ui(ui, &mut layer.mask, &mut self.pick, &mut self.viewer.matte, &mut panel, &smart_kinds, &smart_note);
            self.track_mode = panel.mode;
            track_action = panel.action;
        } else {
            let (curve_tab, hue_tab) = (&mut self.curve_tab, &mut self.hue_tab);
            let mut remove = None;
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    for (k, op) in layer.operations.iter_mut().enumerate() {
                        ui.push_id(k, |ui| {
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new(op.name()).strong());
                                        if ui.small_button("Reset").clicked() {
                                            reset_op(op);
                                        }
                                        if ui.small_button("✕").clicked() {
                                            remove = Some(k);
                                        }
                                    });
                                    match op {
                                        Operation::Primaries(p) => primaries_ui(ui, p),
                                        Operation::Curves(c) => curves_ui(ui, c, curve_tab),
                                        Operation::HueCurves(h) => hue_curves_ui(ui, h, hue_tab),
                                        Operation::Photo(p) => grade_ui::photo_ui(ui, p),
                                        Operation::Skin(k) => grade_ui::skin_ui(ui, k),
                                        Operation::Lut(l) => {
                                            ui.label(format!("{} ({} {:?})", Path::new(&l.source).file_name().unwrap_or_default().to_string_lossy(), l.lut.size, l.lut.kind));
                                            egui::ComboBox::from_label("LUT space")
                                                .selected_text(match l.space {
                                                    LutSpace::Working => "ACEScct",
                                                    LutSpace::Rec709 => "Rec.709 gamma 2.4",
                                                    LutSpace::Display => "Display transform (ACEScct in, display out)",
                                                })
                                                .show_ui(ui, |ui| {
                                                    ui.selectable_value(&mut l.space, LutSpace::Rec709, "Rec.709 gamma 2.4");
                                                    ui.selectable_value(&mut l.space, LutSpace::Working, "ACEScct");
                                                });
                                        }
                                    }
                                });
                            });
                        });
                    }
                });
            });
            if let Some(k) = remove {
                layer.operations.remove(k);
            }
        }
        if layer != shown {
            let auto_key = self.auto_key;
            if let Some(stored) = self.layer_mut(layer_id) {
                facet_core::anim::record_edit(stored, &shown, &layer, frame, auto_key);
            }
        }
        if import_lut {
            self.import_lut();
        }
        if let Some((component, action)) = track_action {
            self.track_action(layer_id, component, action);
        }
    }

    // ---- window tracking -------------------------------------------------------------

    fn track_action(&mut self, layer_id: u64, component: usize, action: grade_ui::TrackAction) {
        use grade_ui::TrackAction;
        let frame = self.current_frame();
        match action {
            TrackAction::Stop => self.tracking = None,
            TrackAction::Clear => {
                if let Some(l) = self.layer_mut(layer_id) {
                    let shown = l.at(frame);
                    // Keep the window where it is on this frame.
                    let tracked = |l: &Layer| match l.mask.components.get(component).map(|c| &c.source) {
                        Some(MaskSource::Window(w)) => Some(w.shape.clone()),
                        _ => None,
                    };
                    let base = facet_core::tracker::shape_path(component);
                    l.tracks.retain(|t| !t.path.starts_with(&format!("{base}/")));
                    if let (Some(s), Some(MaskSource::Window(w))) = (tracked(&shown), l.mask.components.get_mut(component).map(|c| &mut c.source)) {
                        w.shape = s;
                    }
                }
            }
            TrackAction::Forward | TrackAction::Backward => {
                let forward = action == TrackAction::Forward;
                let Some(clip) = self.clip.and_then(|c| self.project.clip(c)).cloned() else { return };
                let Some(shape) = self.layer(layer_id).and_then(|l| match l.at(frame).mask.components.get(component).map(|c| c.source.clone()) {
                    Some(MaskSource::Window(w)) => Some(w.shape),
                    _ => None,
                }) else {
                    return;
                };
                let proxy = clip.proxy.as_ref().filter(|p| self.use_proxies && p.exists());
                let req = crate::tracking::TrackRequest {
                    path: proxy.unwrap_or(&clip.path).clone(),
                    start: frame,
                    forward,
                    shape: shape.clone(),
                    mode: self.track_mode,
                    geometry: self.clip_geometry(&clip),
                };
                // Rerunning from a corrected frame replaces the track beyond it.
                if let Some(l) = self.layer_mut(layer_id) {
                    facet_core::tracker::clear_shape_keys(l, component, frame, forward);
                    facet_core::tracker::key_shape(l, component, frame, &shape);
                }
                self.transport.speed = 0;
                self.tracking = Some(Tracking { job: crate::tracking::TrackJob::start(req), clip: clip.id, layer: layer_id, component });
                self.status = format!("Tracking {} from frame {frame}…", if forward { "forward" } else { "backward" });
            }
        }
    }

    /// Key the frames the tracking job finished; follow it with the playhead.
    fn tick_tracking(&mut self, ctx: &egui::Context) {
        use crate::tracking::Update;
        let Some(t) = &self.tracking else { return };
        if self.clip != Some(t.clip) {
            self.tracking = None;
            return;
        }
        let (clip, layer, component) = (t.clip, t.layer, t.component);
        let mut finished = None;
        let mut last = None;
        for u in t.job.poll() {
            match u {
                Update::Frame(i, shape) => {
                    if let Some(l) = self.project.grade_mut(clip).layers.iter_mut().find(|l| l.id == layer) {
                        facet_core::tracker::key_shape(l, component, i, &shape);
                    }
                    last = Some(i);
                }
                Update::Lost(i) => finished = Some(format!("Track lost at frame {i}: adjust the window there and track again")),
                Update::Failed(e) => finished = Some(format!("Could not track: {e}")),
                Update::Done => finished = Some(format!("Tracked to frame {}", last.unwrap_or(self.current_frame()))),
            }
        }
        if let Some(f) = last {
            self.transport.position = f as f64;
        }
        match finished {
            Some(s) => {
                self.status = s;
                self.tracking = None;
            }
            None => ctx.request_repaint(),
        }
    }

    /// Keyframe controls for the selected layer: key, delete, jump, auto key.
    fn key_bar(&mut self, ui: &mut egui::Ui) {
        let frame = self.current_frame();
        let (Some(_), Some(layer_id)) = (self.clip, self.selected_layer) else { return };
        if self.frame_count() <= 1 {
            return;
        }
        let keys = self.layer(layer_id).map(facet_core::anim::key_frames).unwrap_or_default();
        let on_key = keys.contains(&frame);
        if ui.button(if on_key { "◆" } else { "◇" }).on_hover_text("Keyframe every parameter of the layer here").clicked() {
            if let Some(l) = self.layer_mut(layer_id) {
                facet_core::anim::key_all(l, frame);
            }
        }
        if on_key && ui.small_button("Delete key").clicked() {
            if let Some(l) = self.layer_mut(layer_id) {
                facet_core::anim::remove_keys_at(l, frame);
            }
        }
        if let Some(prev) = keys.iter().rev().find(|&&k| k < frame) {
            if ui.small_button("◀◆").on_hover_text("Previous key").clicked() {
                self.transport.position = *prev as f64;
            }
        }
        if let Some(next) = keys.iter().find(|&&k| k > frame) {
            if ui.small_button("◆▶").on_hover_text("Next key").clicked() {
                self.transport.position = *next as f64;
            }
        }
        ui.toggle_value(&mut self.auto_key, "Auto key").on_hover_text("Changing a parameter keys it at this frame");
    }

    fn transport_bar(&mut self, ui: &mut egui::Ui) {
        let n = self.frame_count();
        let fps = self.fps();
        let cur = self.current_frame();
        let keys = match (self.clip, self.selected_layer) {
            (Some(_), Some(l)) => self.layer(l).map(facet_core::anim::key_frames).unwrap_or_default(),
            _ => Vec::new(),
        };
        ui.horizontal(|ui| {
            self.key_bar(ui);
            let t = &mut self.transport;
            if ui.button("⏮").clicked() {
                t.position = 0.0;
            }
            if ui.button("◀").on_hover_text("Play reverse (J)").clicked() {
                t.speed = -1;
            }
            if ui.button(if t.speed == 0 { "▶" } else { "⏸" }).on_hover_text("Play / pause (Space, L / K)").clicked() {
                t.speed = if t.speed == 0 { 1 } else { 0 };
            }
            if ui.button("⏭").clicked() {
                t.position = (n - 1) as f64;
            }
            ui.checkbox(&mut t.looping, "Loop");
            let mut f = cur as f64;
            let width = (ui.available_width() - 480.0).max(100.0);
            ui.spacing_mut().slider_width = width;
            let slider = ui.add(egui::Slider::new(&mut f, 0.0..=(n.saturating_sub(1)) as f64).step_by(1.0).show_value(false));
            if slider.changed() {
                t.position = f;
                t.speed = 0;
            }
            // Key markers of the selected layer under the scrubber.
            if n > 1 {
                for k in &keys {
                    let x = slider.rect.left() + 6.0 + (*k as f32 / (n - 1) as f32) * (slider.rect.width() - 12.0);
                    let y = slider.rect.bottom() - 2.0;
                    ui.painter().add(egui::Shape::convex_polygon(
                        vec![Pos2::new(x, y - 4.0), Pos2::new(x + 4.0, y), Pos2::new(x, y + 4.0), Pos2::new(x - 4.0, y)],
                        Color32::from_rgb(255, 200, 90),
                        Stroke::NONE,
                    ));
                }
            }
            let secs = cur as f64 / fps;
            let fr = (fps.round() as u64).max(1);
            ui.monospace(format!("{:02}:{:02}:{:02}:{:02}  {}/{}", (secs / 3600.0) as u64, (secs / 60.0) as u64 % 60, secs as u64 % 60, cur % fr, cur + 1, n));
            if t.speed != 0 && t.speed.abs() != 1 {
                ui.label(format!("{}x", t.speed));
            }
        });
    }

    fn viewer_panel(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_rect_before_wrap();
        let (dw, dh) = self.source.as_ref().map(|s| self.engine.output_size(s.width(), s.height())).unwrap_or((1920, 1080));
        let pointer_down = ui.input(|i| i.pointer.any_down());
        self.update_render(pointer_down);
        if self.full_dirty {
            ui.ctx().request_repaint_after(REFINE_AFTER);
        }
        if std::mem::take(&mut self.wake_for_mattes) {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(15));
        }
        let resp = ui.allocate_rect(avail, Sense::click_and_drag());
        let Some(tex) = self.viewer_texture() else {
            ui.painter().text(avail.center(), egui::Align2::CENTER_CENTER, "Drop a clip here", egui::FontId::proportional(18.0), Color32::GRAY);
            return;
        };
        let ppp = ui.ctx().pixels_per_point();
        let img = Vec2::new(dw as f32, dh as f32);
        let fit = (avail.width() / img.x).min(avail.height() / img.y);
        let scale = self.viewer.zoom.map(|z| z / ppp).unwrap_or(fit);
        // Zoom about the cursor with the scroll wheel (or pinch).
        let zoom_delta = ui.input(|i| i.zoom_delta() * (1.0 + i.smooth_scroll_delta.y * 0.002));
        if resp.hovered() && (zoom_delta - 1.0).abs() > 1e-4 {
            let new = (scale * zoom_delta).clamp(0.02, 32.0);
            if let Some(p) = resp.hover_pos() {
                let rel = p - (avail.center() + self.viewer.pan);
                self.viewer.pan += rel - rel * (new / scale);
            }
            self.viewer.zoom = Some(new * ppp);
        }
        let scale = self.viewer.zoom.map(|z| z / ppp).unwrap_or(fit);
        let rect = Rect::from_center_size(avail.center() + self.viewer.pan, img * scale);
        let p = ui.painter_at(avail);
        p.image(tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        if let (Some(sid), Some(w)) = (self.wipe_still, self.viewer.wipe) {
            let still = self.project.stills.iter().find(|s| s.id == sid).cloned();
            match still.and_then(|s| self.gallery_texture(ui.ctx(), &s)) {
                Some(t) => {
                    let left = Rect::from_min_max(rect.min, Pos2::new(rect.left() + w * rect.width(), rect.bottom()));
                    p.image(t, left, Rect::from_min_max(Pos2::ZERO, Pos2::new(w, 1.0)), Color32::WHITE);
                }
                None => self.wipe_still = None,
            }
        }
        let handled = self.viewer_mask_tools(ui, &resp, rect, (dw, dh));
        // Split wipe handle; otherwise dragging pans.
        let wipe_id = resp.id.with("wipe_drag");
        if handled {
        } else if let Some(w) = self.viewer.wipe {
            let x = rect.left() + w * rect.width();
            let near = resp.hover_pos().map(|h| (h.x - x).abs() < 8.0).unwrap_or(false);
            if resp.dragged() && (near || ui.data(|d| d.get_temp::<bool>(wipe_id).unwrap_or(false))) {
                ui.data_mut(|d| d.insert_temp(wipe_id, true));
                if let Some(pos) = resp.interact_pointer_pos() {
                    self.viewer.wipe = Some(((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0));
                }
            } else if resp.dragged() {
                self.viewer.pan += resp.drag_delta();
            }
            if resp.drag_stopped() {
                ui.data_mut(|d| d.insert_temp(wipe_id, false));
            }
            p.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.5, Color32::from_white_alpha(200)));
            let left_label = if self.wipe_still.is_some() { "still" } else { "before" };
            p.text(Pos2::new(x - 6.0, rect.top() + 6.0), egui::Align2::RIGHT_TOP, left_label, egui::FontId::proportional(12.0), Color32::from_white_alpha(180));
            p.text(Pos2::new(x + 6.0, rect.top() + 6.0), egui::Align2::LEFT_TOP, "after", egui::FontId::proportional(12.0), Color32::from_white_alpha(180));
        } else if resp.dragged() {
            self.viewer.pan += resp.drag_delta();
        }
        if resp.double_clicked() {
            self.viewer.zoom = None;
            self.viewer.pan = Vec2::ZERO;
        }
        let label = match (self.viewer.before, self.viewer.zoom) {
            (true, _) => "BEFORE".to_string(),
            (false, Some(z)) => format!("{:.0}%", z * 100.0),
            (false, None) => "Fit".to_string(),
        };
        p.text(avail.left_top() + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, label, egui::FontId::proportional(12.0), Color32::from_white_alpha(160));
    }

    /// Window handles and the qualifier eyedropper for the selected layer.
    /// Returns true when the pointer was used (the viewer must not pan).
    /// Viewer pixel to source pixel (through crop, rotation and lens correction).
    fn viewer_to_source(&self, pos: egui::Pos2, rect: Rect, (dw, dh): (u32, u32)) -> (i64, i64) {
        let ix = ((pos.x - rect.left()) / rect.width() * dw as f32).floor() as i64;
        let iy = ((pos.y - rect.top()) / rect.height() * dh as f32).floor() as i64;
        match (self.current_clip().and_then(|c| self.clip_geometry(c)), &self.source) {
            (Some((g, l)), Some(src)) if ix >= 0 && iy >= 0 => {
                let map = facet_core::geometry::GeometryMap::new(&g, l.as_ref(), src.width(), src.height());
                let (pts, _) = map.sample_points(ix as u32, iy as u32);
                (pts[1][0].floor() as i64, pts[1][1].floor() as i64)
            }
            _ => (ix, iy),
        }
    }

    /// The RAW white balance eyedropper: neutralise a 5x5 area of the source.
    fn viewer_wb_pick(&mut self, ui: &mut egui::Ui, resp: &egui::Response, rect: Rect, size: (u32, u32)) -> bool {
        if self.pick != Pick::WhiteBalance {
            return false;
        }
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        let (true, Some(pos)) = (resp.clicked(), resp.interact_pointer_pos()) else { return false };
        self.pick = Pick::None;
        let (x, y) = self.viewer_to_source(pos, rect, size);
        let (Some(reader), Some(clip_id), Some(raw)) = (&self.reader, self.clip, self.still.as_ref().and_then(|s| s.raw.as_ref())) else { return true };
        let Some(f) = reader.get(0) else { return true };
        let mut sum = [0.0f64; 3];
        let mut n = 0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let (px, py) = (x + dx, y + dy);
                if px >= 0 && py >= 0 && px < f.width as i64 && py < f.height as i64 {
                    let s = f.signal_at(px as u32, py as u32);
                    for c in 0..3 {
                        sum[c] += s[c] as f64;
                    }
                    n += 1;
                }
            }
        }
        if n == 0 {
            return true;
        }
        let mean = sum.map(|v| (v / n as f64) as f32);
        if mean.iter().any(|v| *v >= 0.999) {
            self.status = "White balance: that area is clipped, pick a brighter neutral that is not".into();
            return true;
        }
        let mul = raw.colour.multipliers_from_sample(mean);
        if let Some(c) = self.project.clip_mut(clip_id) {
            c.raw.white_balance = facet_colour::raw::WhiteBalance::Custom { mul };
        }
        true
    }

    fn viewer_mask_tools(&mut self, ui: &mut egui::Ui, resp: &egui::Response, rect: Rect, (dw, dh): (u32, u32)) -> bool {
        if self.viewer_wb_pick(ui, resp, rect, (dw, dh)) {
            return true;
        }
        let (Some(clip_id), Some(layer_id)) = (self.clip, self.selected_layer) else { return false };
        let frame = self.current_frame();
        let Some(shown) = self.layer(layer_id).map(|l| l.at(frame)) else { return false };
        // Position in the rendered stack (clip layers, then the group's).
        let Some(index) = self.project.combined_grade(clip_id).layers.iter().position(|l| l.id == layer_id) else { return false };
        let mut edited = shown.clone();
        let mut used = false;
        if self.mask_tab {
            used = grade_ui::window_overlay(ui, resp, rect, &mut edited.mask);
        }
        if let Pick::Qualifier(ci) = self.pick {
            if resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            if let (true, Some(pos)) = (resp.clicked(), resp.interact_pointer_pos()) {
                used = true;
                let widen = ui.input(|i| i.modifiers.shift);
                // Viewer pixels are output pixels: map them back to the source.
                let (ix, iy) = self.viewer_to_source(pos, rect, (dw, dh));
                let samples = self.layer_input_samples(clip_id, index, frame, ix, iy);
                if let Some(MaskSource::Qualifier(q)) = edited.mask.components.get_mut(ci).map(|c| &mut c.source) {
                    grade_ui::key_from_samples(q, &samples, widen);
                }
                if !widen {
                    self.pick = Pick::None;
                }
            }
        }
        if edited != shown {
            let auto_key = self.auto_key;
            if let Some(stored) = self.layer_mut(layer_id) {
                facet_core::anim::record_edit(stored, &shown, &edited, frame, auto_key);
            }
        }
        used
    }

    /// The input of layer `index` (what its qualifier keys on) in a 3x3 area
    /// around source pixel (x, y).
    fn layer_input_samples(&self, clip_id: ClipId, index: usize, frame: u64, x: i64, y: i64) -> Vec<facet_core::math::Rgb> {
        let (Some(reader), Some(clip)) = (&self.reader, self.project.clip(clip_id)) else { return Vec::new() };
        let Some(f) = reader.get(frame) else { return Vec::new() };
        let input = self.input_stage(clip);
        let before = Grade { layers: self.project.effective_grade(clip_id, frame).layers.into_iter().take(index).collect() };
        let prepared = facet_core::PreparedGrade::new(&before);
        let mut out = Vec::new();
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (px, py) = (x + dx, y + dy);
                if px < 0 || py < 0 || px >= f.width as i64 || py >= f.height as i64 {
                    continue;
                }
                let src = input.apply(f.signal_at(px as u32, py as u32));
                let env = facet_core::pyramid::PixelEnv { mattes: None, x: px as u32, y: py as u32, width: f.width, height: f.height, frame: frame as u32, src, pyramid: None };
                out.push(prepared.apply_env(src, &env));
            }
        }
        out
    }

    fn scopes_panel(&mut self, ui: &mut egui::Ui) {
        let layout = self.scopes.layout();
        let width = ui.available_width();
        egui::ScrollArea::vertical().show(ui, |ui| {
            let kinds = [ScopeKind::Waveform, ScopeKind::Parade, ScopeKind::Vectorscope, ScopeKind::Histogram];
            for (i, kind) in kinds.iter().enumerate() {
                if !self.show_scopes[i] {
                    continue;
                }
                let (w, h) = match kind {
                    ScopeKind::Waveform | ScopeKind::Parade => (width, width * 0.5),
                    ScopeKind::Vectorscope => (width.min(360.0), width.min(360.0)),
                    ScopeKind::Histogram => (width, width * 0.35),
                };
                let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, 0.0, Color32::BLACK);
                p.image(self.scope_tex[i], rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                let g = Stroke::new(1.0, Color32::from_rgba_unmultiplied(200, 170, 90, 70));
                let txt = |pos: Pos2, s: &str| p.text(pos, egui::Align2::LEFT_CENTER, s, egui::FontId::proportional(10.0), Color32::from_rgba_unmultiplied(220, 190, 110, 150));
                match kind {
                    ScopeKind::Waveform | ScopeKind::Parade => {
                        for (v, label) in waveform_graticule(self.project.output_transform) {
                            let y = rect.bottom() - (v - LO) / (HI - LO) * rect.height();
                            p.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], g);
                            txt(Pos2::new(rect.left() + 3.0, y - 6.0), &label);
                        }
                        if *kind == ScopeKind::Parade {
                            for k in 1..3 {
                                let x = rect.left() + rect.width() * k as f32 / 3.0;
                                p.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], g);
                            }
                        }
                    }
                    ScopeKind::Vectorscope => {
                        let c = rect.center();
                        let r = rect.width() / (layout.vec_n as f32 / layout.vec_scale()); // radius of chroma 0.5
                        let to = |cb: f32, cr: f32| c + Vec2::new(cb, -cr) * (rect.width());
                        p.circle_stroke(c, r * 0.5 * 0.75 * 2.0 * 0.5, g);
                        p.line_segment([Pos2::new(rect.left(), c.y), Pos2::new(rect.right(), c.y)], g);
                        p.line_segment([Pos2::new(c.x, rect.top()), Pos2::new(c.x, rect.bottom())], g);
                        // 75% bar targets.
                        let m = facet_scopes::matrix_for(self.project.output_transform.is_hdr()).to_ycbcr().0;
                        for (name, rgb) in [("R", [0.75, 0.0, 0.0]), ("Yl", [0.75, 0.75, 0.0]), ("G", [0.0, 0.75, 0.0]), ("Cy", [0.0, 0.75, 0.75]), ("B", [0.0, 0.0, 0.75]), ("Mg", [0.75, 0.0, 0.75])]
                        {
                            let cb = m[1][0] * rgb[0] + m[1][1] * rgb[1] + m[1][2] * rgb[2];
                            let cr = m[2][0] * rgb[0] + m[2][1] * rgb[1] + m[2][2] * rgb[2];
                            let pt = to(cb, cr);
                            p.rect_stroke(Rect::from_center_size(pt, Vec2::splat(8.0)), 0.0, g, StrokeKind::Middle);
                            txt(pt + Vec2::new(6.0, -8.0), name);
                        }
                        // Skin tone line.
                        let a = SKIN_LINE_DEGREES.to_radians();
                        let end = c + Vec2::new(a.cos(), -a.sin()) * rect.width() * 0.5;
                        p.line_segment([c, end], Stroke::new(1.0, Color32::from_rgba_unmultiplied(230, 170, 120, 140)));
                        txt(end + Vec2::new(4.0, 6.0), "skin");
                    }
                    ScopeKind::Histogram => {}
                }
                ui.add_space(6.0);
            }
        });
    }
}

/// IEEE half to f32 (the display texture is rgba16float).
fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn reset_op(op: &mut Operation) {
    match op {
        Operation::Primaries(p) => *p = Primaries::default(),
        Operation::Curves(c) => *c = Curves::default(),
        Operation::HueCurves(h) => *h = HueCurves::default(),
        Operation::Lut(_) => {}
        Operation::Photo(p) => *p = PhotoControls::default(),
        Operation::Skin(k) => *k = Default::default(),
    }
}

fn primaries_ui(ui: &mut egui::Ui, p: &mut Primaries) {
    ui.horizontal_top(|ui| {
        widgets::colour_wheel(ui, "Lift", &mut p.lift, 0.15, -0.3..=0.3);
        widgets::colour_wheel(ui, "Gamma", &mut p.gamma, 0.3, -1.5..=1.5);
        widgets::colour_wheel(ui, "Gain", &mut p.gain, 0.4, -1.0..=2.0);
        widgets::colour_wheel(ui, "Offset", &mut p.offset, 0.1, -0.3..=0.3);
        ui.vertical(|ui| {
            let slider = |ui: &mut egui::Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, name: &str, default: f32| {
                let resp = ui.add(egui::Slider::new(v, r).text(name));
                if resp.double_clicked() {
                    *v = default;
                }
            };
            slider(ui, &mut p.exposure, -4.0..=4.0, "exposure (stops)", 0.0);
            slider(ui, &mut p.temperature, 2000.0..=15000.0, "temperature (K)", 6500.0);
            slider(ui, &mut p.tint, -100.0..=100.0, "tint", 0.0);
            slider(ui, &mut p.contrast, 0.0..=3.0, "contrast", 1.0);
            slider(ui, &mut p.pivot, 0.1..=0.8, "pivot", default_pivot());
            slider(ui, &mut p.saturation, 0.0..=3.0, "saturation", 1.0);
            ui.label(egui::RichText::new("Double click a control to reset it").small().weak());
        });
    });
}

fn curves_ui(ui: &mut egui::Ui, c: &mut Curves, tab: &mut CurveTab) {
    ui.horizontal(|ui| {
        ui.selectable_value(tab, CurveTab::Master, "Master");
        ui.selectable_value(tab, CurveTab::Red, "R");
        ui.selectable_value(tab, CurveTab::Green, "G");
        ui.selectable_value(tab, CurveTab::Blue, "B");
    });
    let (points, colour) = match tab {
        CurveTab::Master => (&mut c.master, Color32::from_gray(230)),
        CurveTab::Red => (&mut c.red, Color32::from_rgb(240, 90, 80)),
        CurveTab::Green => (&mut c.green, Color32::from_rgb(90, 220, 110)),
        CurveTab::Blue => (&mut c.blue, Color32::from_rgb(100, 140, 255)),
    };
    let style = CurveStyle { colour, y_range: (0.0, 1.0), periodic: false, background: None, empty_identity: true };
    let id = ui.scope_id().with(("curve", *tab as u8));
    widgets::curve_editor(ui, id, points, Vec2::splat(220.0), &style);
}

fn hue_curves_ui(ui: &mut egui::Ui, h: &mut HueCurves, tab: &mut HueTab) {
    ui.horizontal(|ui| {
        ui.selectable_value(tab, HueTab::HueHue, "Hue vs Hue");
        ui.selectable_value(tab, HueTab::HueSat, "Hue vs Sat");
        ui.selectable_value(tab, HueTab::LumaSat, "Luma vs Sat");
        ui.selectable_value(tab, HueTab::SatSat, "Sat vs Sat");
    });
    let (points, style) = match tab {
        HueTab::HueHue => (&mut h.hue_vs_hue, CurveStyle { colour: Color32::WHITE, y_range: (-0.25, 0.25), periodic: true, background: Some(widgets::hue_colour), empty_identity: false }),
        HueTab::HueSat => (&mut h.hue_vs_sat, CurveStyle { colour: Color32::WHITE, y_range: (-1.0, 1.0), periodic: true, background: Some(widgets::hue_colour), empty_identity: false }),
        HueTab::LumaSat => (&mut h.luma_vs_sat, CurveStyle { colour: Color32::WHITE, y_range: (-1.0, 1.0), periodic: false, background: Some(widgets::grey_ramp), empty_identity: false }),
        HueTab::SatSat => (&mut h.sat_vs_sat, CurveStyle { colour: Color32::WHITE, y_range: (-1.0, 1.0), periodic: false, background: Some(widgets::grey_ramp), empty_identity: false }),
    };
    let id = ui.scope_id().with(("hue", *tab as u8));
    widgets::curve_editor(ui, id, points, Vec2::new(320.0, 200.0), &style);
}

/// The input stage of a clip: a RAW photo's camera matrix and white balance,
/// otherwise its input transform (with the still's embedded profile).
/// Probe a source: the input transform Facet guesses for it, its metadata,
/// and a still's profile and RAW details.
pub fn probe_media(path: &Path) -> Result<(InputTransform, ClipMetadata, Option<StillInfo>), String> {
    let info = facet_io::decode::probe(path).map_err(|e| e.to_string())?;
    let still = info.is_still.then(|| facet_image::probe(path).ok()).flatten();
    let guess = match &still {
        // A declared profile (ICC, HEIF nclx or the EXIF Adobe RGB tag) wins.
        Some(s) if s.icc_input.is_some() => InputTransform::IccProfile,
        Some(s) if s.float => InputTransform::LinearRec709,
        Some(_) => InputTransform::Srgb,
        None => match info.hdr {
            Some(facet_io::HdrTransfer::Pq) => InputTransform::Rec2020Pq,
            Some(facet_io::HdrTransfer::Hlg) => InputTransform::Rec2020Hlg,
            None => InputTransform::Rec709,
        },
    };
    let meta = ClipMetadata {
        width: info.width,
        height: info.height,
        fps_num: info.fps_num,
        fps_den: info.fps_den,
        frame_count: info.frame_count,
        codec: info.codec.clone(),
        pixel_format: info.pixel_format.clone(),
    };
    Ok((guess, meta, still))
}

/// Whether the program's grade reads smart mask mattes.
fn key_uses_smart<A, B, C, D>(key: &Option<(A, Grade, B, C, D)>) -> bool {
    key.as_ref().is_some_and(|k| k.1.uses_smart())
}

pub fn input_stage_for(project: &Project, clip: &facet_project::Clip, still: Option<&StillInfo>) -> InputStage {
    // Shared with facet_render, so hosts (Prism) resolve clips the same way.
    match still.and_then(|s| s.raw.as_ref()) {
        Some(raw) if project.ocio_input(clip).is_none() => raw.colour.input_stage(&clip.raw.white_balance, clip.raw.look),
        _ => facet_render::input_stage(project, clip, still.and_then(|s| s.icc_input.as_ref())),
    }
}

pub fn raw_options(raw: &facet_project::RawSettings, half_size: bool) -> facet_image::RawOptions {
    let highlights = match raw.highlights {
        0 => facet_image::Highlights::Clip,
        1 => facet_image::Highlights::Unclip,
        2 => facet_image::Highlights::Blend,
        n => facet_image::Highlights::Rebuild(n),
    };
    facet_image::RawOptions { half_size, highlights, ..Default::default() }
}

/// RAW development controls. Returns true when the file must be developed again.
fn raw_ui(ui: &mut egui::Ui, raw: &facet_image::raw::RawDetails, s: &mut facet_project::RawSettings, pick: &mut Pick) -> bool {
    use facet_colour::raw::WhiteBalance;
    ui.label(egui::RichText::new(format!("RAW  {} {}  ISO {:.0}  f/{:.1}  {:.0} mm", raw.make, raw.model, raw.iso, raw.aperture, raw.focal)).small().weak());
    let wb = &mut s.white_balance;
    ui.horizontal(|ui| {
        egui::ComboBox::from_label("White balance").width(120.0).selected_text(wb.label()).show_ui(ui, |ui| {
            for (p, name) in WhiteBalance::PRESETS {
                ui.selectable_value(wb, p, name);
            }
            let k = wb.kelvin().unwrap_or((raw.colour.as_shot_kelvin(), 0.0));
            ui.selectable_value(wb, WhiteBalance::Temperature { kelvin: k.0, tint: k.1 }, "Temperature");
        });
        let armed = *pick == Pick::WhiteBalance;
        if ui.selectable_label(armed, "Pick").on_hover_text("Click a neutral in the viewer").clicked() {
            *pick = if armed { Pick::None } else { Pick::WhiteBalance };
        }
    });
    if let WhiteBalance::Temperature { kelvin, tint } = wb {
        ui.add(egui::Slider::new(kelvin, 2000.0..=12000.0).logarithmic(true).text("K"));
        ui.add(egui::Slider::new(tint, -100.0..=100.0).text("tint"));
    } else if *wb == WhiteBalance::AsShot {
        ui.label(egui::RichText::new(format!("As shot: about {:.0} K", raw.colour.as_shot_kelvin())).small().weak());
    }
    egui::ComboBox::from_label("Look")
        .width(120.0)
        .selected_text(s.look.label())
        .show_ui(ui, |ui| {
            for l in facet_colour::raw::RawLook::ALL {
                ui.selectable_value(&mut s.look, l, l.label());
            }
        })
        .response
        .on_hover_text("Photographic opens RAW as photo editors do: brighter, with highlights rolled off. Neutral keeps the sensor's scene linear values.");
    let before = s.highlights;
    let name = |h: u8| match h {
        0 => "Clip".to_string(),
        1 => "Unclip".to_string(),
        2 => "Blend".to_string(),
        n => format!("Rebuild {}", n - 2),
    };
    egui::ComboBox::from_label("Highlights").width(120.0).selected_text(name(s.highlights)).show_ui(ui, |ui| {
        for h in 0..=9u8 {
            ui.selectable_value(&mut s.highlights, h, name(h));
        }
    });
    s.highlights != before
}

/// Waveform graticule lines (signal value, label) for an output: percent for
/// SDR, nits for HDR (PQ and HLG signals at 0 to 1000 nits).
pub fn waveform_graticule(output: OutputTransform) -> Vec<(f32, String)> {
    if !output.is_hdr() {
        return [0.0f32, 0.25, 0.5, 0.75, 1.0].iter().map(|v| (*v, format!("{}", (v * 100.0) as i32))).collect();
    }
    let curve = output.curve();
    let white = facet_core::transfer::REFERENCE_WHITE_NITS;
    let mut lines = vec![(0.0, "0 nits".to_string())];
    for nits in [1.0f32, 10.0, 100.0, 203.0, 400.0, 1000.0, 4000.0, 10000.0] {
        let v = curve.encode(nits / white);
        if v <= 1.0001 {
            lines.push((v, format!("{nits}")));
        }
    }
    lines
}

/// What a shot match measures its target look from.
pub enum MatchSource {
    Clip(ClipId),
    Image(std::path::PathBuf),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_graticule_in_nits() {
        let pq = waveform_graticule(OutputTransform::Rec2020Pq);
        let at = |g: &[(f32, String)], l: &str| g.iter().find(|(_, s)| s == l).map(|(v, _)| *v);
        // ST 2084: 100 nits 0.508, 203 nits 0.581, 1000 nits 0.752, 10000 nits 1.0.
        assert!((at(&pq, "100").unwrap() - 0.508).abs() < 1e-3);
        assert!((at(&pq, "203").unwrap() - 0.581).abs() < 1e-3);
        assert!((at(&pq, "1000").unwrap() - 0.752).abs() < 1e-3);
        assert!((at(&pq, "10000").unwrap() - 1.0).abs() < 1e-3);
        let hlg = waveform_graticule(OutputTransform::Rec2020Hlg);
        assert!((at(&hlg, "203").unwrap() - 0.75).abs() < 1e-4);
        assert!(at(&hlg, "1000").is_none(), "beyond HLG's 1.0 signal");
        assert_eq!(waveform_graticule(OutputTransform::Rec709).len(), 5);
    }

    /// The viewer's after-grade path: output and display become the graded
    /// frame through the effect; wiped columns and the before view keep
    /// what the shader drew.
    #[cfg(not(windows))]
    #[test]
    fn effects_after_the_grade_reach_the_viewer() {
        let dir = std::env::temp_dir().join(format!("facet_app_after_{}", std::process::id()));
        let ofx = Path::new(env!("CARGO_MANIFEST_DIR")).join("../facet_ofx");
        let bin = dir.join("TestGain.ofx.bundle/Contents").join(if cfg!(target_os = "macos") {
            "MacOS"
        } else if cfg!(target_arch = "aarch64") {
            "Linux-aarch64"
        } else {
            "Linux-x86-64"
        });
        std::fs::create_dir_all(&bin).unwrap();
        let built = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-O1", "-I"])
            .arg(ofx.join("openfx/include"))
            .arg(ofx.join("tests/plugin/gain.c"))
            .arg("-o")
            .arg(bin.join("TestGain.ofx"))
            .status();
        if !built.is_ok_and(|s| s.success()) {
            eprintln!("SKIPPING: no C compiler");
            return;
        }
        let Ok(ctx) = facet_gpu::GpuContext::headless() else {
            eprintln!("SKIPPING: no GPU");
            return;
        };
        let mut fx = crate::effects::Effects::default();
        fx.load_bundle(&dir.join("TestGain.ofx.bundle"));
        let mut spec = crate::effects::Effects::spec(fx.plugins.get("org.facet.test.Gain").expect("loaded"));
        spec.after = true;
        spec.params.insert("gain".into(), facet_project::EffectParam::Numbers(vec![0.5]));
        let specs = vec![spec];

        let (w, h) = (16u32, 8u32);
        let frame = facet_core::frame::Frame::from_rgba_f32(w, h, (0..w * h).flat_map(|i| [(i % w) as f32 / w as f32, 0.6, 0.3, 1.0]).collect());
        let out_stage = OutputTransform::Rec709.prepare();
        let cpu = Pipeline::with_input(InputTransform::Rec709.prepare(), &Grade::default(), OutputTransform::Rec709);
        let mut engine = GradeEngine::new(ctx);
        engine.set_program(Program::new(&cpu.input, &cpu.grade, &cpu.output));
        let src = engine.upload(&frame, None);
        let render = |engine: &mut GradeEngine, view: &ViewOptions| {
            engine.render(&src, view);
            (engine.read_output().unwrap(), engine.read_display().unwrap())
        };

        let view = ViewOptions { wipe_x: Some(4), ..Default::default() };
        let (graded, shown) = render(&mut engine, &view);
        FacetApp::effects_after(&engine, &mut fx, 1, &specs, 0, &view, &out_stage).unwrap();
        let (out, disp) = (engine.read_output().unwrap(), engine.read_display().unwrap());
        for (i, ((o, g), (d, s))) in out.chunks_exact(4).zip(graded.chunks_exact(4)).zip(disp.chunks_exact(4).zip(shown.chunks_exact(4))).enumerate() {
            for c in 0..3 {
                assert!((o[c] - g[c] * 0.5).abs() < 1e-6, "output at {i}");
                let want = if i % w as usize >= 4 { g[c] * 0.5 } else { s[c] };
                assert!((d[c] - want).abs() < 2e-3, "display at {i}: {} vs {want}", d[c]);
            }
        }
        // The before view is left as the shader drew it.
        let before = ViewOptions { before: true, ..Default::default() };
        let (graded, shown) = render(&mut engine, &before);
        FacetApp::effects_after(&engine, &mut fx, 1, &specs, 0, &before, &out_stage).unwrap();
        assert_eq!(engine.read_output().unwrap(), graded);
        assert_eq!(engine.read_display().unwrap(), shown);
        std::fs::remove_dir_all(dir).ok();
    }
}
