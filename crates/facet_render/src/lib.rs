//! Facet's colour engine for embedding in a host application (Prism).
//!
//! A host opens the `.facet` project Facet keeps its grades in
//! ([`GradeLibrary`]), asks for the render settings of a source file at a
//! source frame ([`ClipRender`]), and renders frames with [`Renderer`] (GPU)
//! or [`render_cpu`] (the CPU reference). [`GradeLibrary::reload_if_changed`]
//! is the live link: poll it, and every save in Facet shows up in the host.
//! The settings are resolved by the same functions the Facet app uses, so a
//! grade renders identically in both. No UI, no network.

use facet_colour::{InputStage, OutputTransform, Pipeline};
use facet_core::frame::Frame;
use facet_core::geometry::{resample, Distortion, Geometry, GeometryMap, LensCorrection};
use facet_core::Grade;
use facet_gpu::{GpuContext, GradeEngine, Program, ViewOptions};
use facet_project::{Clip, ClipId, EffectSpec, Project};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

pub use facet_core::matte::Mattes;
#[cfg(feature = "smart")]
pub use facet_ml;
#[cfg(feature = "ofx")]
pub use facet_ofx;
pub use facet_project::link;

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("{0}")]
    Project(#[from] facet_project::ProjectError),
    #[error("{0}")]
    Gpu(#[from] facet_gpu::GpuError),
    #[error("the project uses the OpenColorIO config {0}; build facet_render with the `ocio` feature")]
    NeedsOcio(PathBuf),
    #[error("OpenColorIO: {0}")]
    Ocio(String),
    #[error("the clip uses OpenFX effects; build facet_render with the `ofx` feature")]
    NeedsOfx,
    #[error("OpenFX: {0}")]
    Effect(String),
}

/// Geometry and resolved lens correction of a clip (None: the source as is).
pub type ClipGeometry = (Geometry, Option<LensCorrection>);

/// A clip's geometry with its lens profile looked up in the bundled database.
pub fn clip_geometry(clip: &Clip) -> Option<ClipGeometry> {
    let lens = clip.lens.as_ref().filter(|l| l.enabled).and_then(|l| {
        let profile = facet_lens::LensDb::bundled().lens_by_id(&l.lens_id)?;
        let mut c = profile.correction(l.focal_length, l.aperture, l.distance, l.crop_factor);
        if !l.distortion {
            c.distortion = Distortion::None;
        }
        if !l.tca {
            c.tca = None;
        }
        if !l.vignetting {
            c.vignetting = None;
        }
        c.amount = l.amount;
        (!c.is_none()).then_some(c)
    });
    (!clip.geometry.is_identity() || lens.is_some()).then_some((clip.geometry, lens))
}

/// A clip's input stage: the OCIO input LUT carries the conversion when the
/// clip has an OCIO colourspace, otherwise its input transform (with an
/// embedded ICC profile for stills). Camera RAW stills are developed by the
/// app; hosts render video.
pub fn input_stage(project: &Project, clip: &Clip, icc: Option<&facet_colour::IccInput>) -> InputStage {
    if project.ocio_input(clip).is_some() {
        return InputStage::passthrough();
    }
    clip.input_transform.prepare_with(icc)
}

/// Everything needed to render one clip at one frame.
#[derive(Clone, Debug)]
pub struct ClipRender {
    pub clip: ClipId,
    pub input: InputStage,
    /// The clip's layers, then its group's, with keyframes resolved (and the
    /// OCIO input and display LUTs when the project uses a config).
    pub grade: Grade,
    pub output: OutputTransform,
    pub geometry: Option<ClipGeometry>,
    /// The clip's OpenFX effects (feature `ofx`): on the decoded source
    /// before everything else, or on the rendered output (`after`).
    pub effects: Vec<EffectSpec>,
}

impl ClipRender {
    pub fn new(project: &Project, clip: &Clip, frame: u64) -> ClipRender {
        ClipRender {
            clip: clip.id,
            input: input_stage(project, clip, None),
            grade: project.effective_grade(clip.id, frame),
            output: project.output_transform,
            geometry: clip_geometry(clip),
            effects: clip.effects.clone(),
        }
    }

    /// Whether rendering needs the frame's smart mask mattes (made with
    /// `facet_ml::SmartModels::frame_mattes`, feature `smart`). Without
    /// them, smart masks select nothing.
    pub fn uses_smart(&self) -> bool {
        self.grade.uses_smart()
    }

    /// Whether the clip has enabled OpenFX effects. [`Renderer`] runs them
    /// with the `ofx` feature (and refuses the clip without it); around
    /// [`render_cpu`], run them with [`apply_effects`] and [`apply_effects_after`].
    pub fn uses_effects(&self) -> bool {
        self.effects.iter().any(|e| e.enabled)
    }

    pub fn pipeline(&self) -> Pipeline {
        Pipeline::with_input(self.input.clone(), &self.grade, self.output)
    }
}

/// Bake the project's OCIO transforms into its LUTs, as the Facet app does.
#[cfg(feature = "ocio")]
pub fn bake_ocio(project: &mut Project) -> Result<(), RenderError> {
    let Some(settings) = project.ocio.clone() else {
        project.ocio_luts = Default::default();
        return Ok(());
    };
    let config = facet_ocio::Config::load(&settings.config).map_err(|e| RenderError::Ocio(e.to_string()))?;
    let mut luts = facet_project::OcioLuts::default();
    if !settings.display.is_empty() {
        let l = config.bake_display(&settings.display, &settings.view, project.output_transform).map_err(|e| RenderError::Ocio(e.to_string()))?;
        luts.display = Some(Arc::new(l));
    }
    let spaces: std::collections::BTreeSet<String> = project.clips.iter().filter_map(|c| c.ocio_space.clone()).collect();
    for s in spaces {
        let l = config.bake_input(&s).map_err(|e| RenderError::Ocio(e.to_string()))?;
        luts.inputs.insert(s, Arc::new(l));
    }
    project.ocio_luts = luts;
    Ok(())
}

#[cfg(feature = "ocio")]
fn prepare(mut project: Project) -> Result<Project, RenderError> {
    bake_ocio(&mut project)?;
    Ok(project)
}

#[cfg(not(feature = "ocio"))]
fn prepare(project: Project) -> Result<Project, RenderError> {
    match &project.ocio {
        Some(o) => Err(RenderError::NeedsOcio(o.config.clone())),
        None => Ok(project),
    }
}

/// The grades of one `.facet` project, followed live.
pub struct GradeLibrary {
    path: PathBuf,
    project: Project,
    stamp: Option<(SystemTime, u64)>,
}

fn stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

impl GradeLibrary {
    pub fn open(path: &Path) -> Result<GradeLibrary, RenderError> {
        let stamp = stamp(path);
        let project = prepare(Project::load(path)?)?;
        Ok(GradeLibrary { path: path.to_path_buf(), project, stamp })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    /// The live link: reload when Facet has saved the project since the last
    /// look. Returns whether the grades changed. Facet saves atomically, so a
    /// reload never sees half a file; a file that fails to load keeps the
    /// grades as they were and reports the error.
    pub fn reload_if_changed(&mut self) -> Result<bool, RenderError> {
        let now = stamp(&self.path);
        if now == self.stamp {
            return Ok(false);
        }
        let project = prepare(Project::load(&self.path)?)?;
        self.stamp = now;
        let changed = project != self.project;
        self.project = project;
        Ok(changed)
    }

    /// Render settings for a source file at a source frame, if Facet grades it.
    pub fn clip_render(&self, media: &Path, frame: u64) -> Option<ClipRender> {
        let clip = self.project.clip_for_media(media)?;
        Some(ClipRender::new(&self.project, clip, frame))
    }
}

/// Run `frame` through the clip's OpenFX effects at source frame
/// `frame_no`, as the Facet app does: None when it has none enabled.
/// `fx` keeps loaded plugins and instances between frames.
#[cfg(feature = "ofx")]
pub fn apply_effects(fx: &mut facet_ofx::effects::Effects, settings: &ClipRender, frame: &Frame, frame_no: u32) -> Result<Option<Frame>, RenderError> {
    fx.apply(settings.clip, &settings.effects, frame, frame_no as f64).transpose().map_err(RenderError::Effect)
}

/// Run a rendered output (display encoded RGBA) through the clip's effects
/// that come after the grade: None when it has none enabled.
#[cfg(feature = "ofx")]
pub fn apply_effects_after(fx: &mut facet_ofx::effects::Effects, settings: &ClipRender, rgba: &[f32], width: u32, height: u32, frame_no: u32) -> Result<Option<Vec<f32>>, RenderError> {
    fx.apply_after(settings.clip, &settings.effects, rgba, width, height, frame_no as f64).transpose().map_err(RenderError::Effect)
}

/// Renders frames on the GPU with Facet's engine.
pub struct Renderer {
    engine: GradeEngine,
    source: Option<facet_gpu::GpuSource>,
    #[cfg(feature = "ofx")]
    effects: facet_ofx::effects::Effects,
}

impl Renderer {
    /// A renderer on its own headless GPU device.
    pub fn new() -> Result<Renderer, RenderError> {
        Ok(Renderer::with_context(GpuContext::headless()?))
    }

    /// A renderer sharing the host's GPU device.
    pub fn with_context(ctx: Arc<GpuContext>) -> Renderer {
        Renderer {
            engine: GradeEngine::new(ctx),
            source: None,
            #[cfg(feature = "ofx")]
            effects: Default::default(),
        }
    }

    /// Render `frame` (decoded source) through `settings`: output size and
    /// display encoded RGBA f32 in the project's output transform.
    pub fn render(&mut self, frame: &Frame, settings: &ClipRender, frame_no: u32) -> Result<(u32, u32, Vec<f32>), RenderError> {
        self.render_with(frame, settings, frame_no, None)
    }

    /// [`Renderer::render`] with the frame's smart mask mattes.
    pub fn render_with(&mut self, frame: &Frame, settings: &ClipRender, frame_no: u32, mattes: Option<&Mattes>) -> Result<(u32, u32, Vec<f32>), RenderError> {
        #[cfg(feature = "ofx")]
        let effected = apply_effects(&mut self.effects, settings, frame, frame_no)?;
        #[cfg(feature = "ofx")]
        let frame = effected.as_ref().unwrap_or(frame);
        #[cfg(not(feature = "ofx"))]
        if settings.uses_effects() {
            return Err(RenderError::NeedsOfx);
        }
        let p = settings.pipeline();
        self.engine.set_program(Program::new(&p.input, &p.grade, &p.output));
        self.engine.set_mattes(mattes);
        self.engine.set_geometry(settings.geometry);
        let src = self.engine.upload(frame, self.source.take());
        self.engine.render(&src, &ViewOptions { frame: frame_no, ..Default::default() });
        let (w, h) = self.engine.output_size(frame.width, frame.height);
        let out = self.engine.read_output()?;
        self.source = Some(src);
        #[cfg(feature = "ofx")]
        if let Some(after) = apply_effects_after(&mut self.effects, settings, &out, w, h, frame_no)? {
            return Ok((w, h, after));
        }
        Ok((w, h, out))
    }
}

/// The CPU reference of [`Renderer::render`], for the grade: run the clip's
/// effects first with [`apply_effects`] (feature `ofx`).
pub fn render_cpu(frame: &Frame, settings: &ClipRender, frame_no: u32) -> (u32, u32, Vec<f32>) {
    render_cpu_with(frame, settings, frame_no, None)
}

/// [`render_cpu`] with the frame's smart mask mattes.
pub fn render_cpu_with(frame: &Frame, settings: &ClipRender, frame_no: u32, mattes: Option<&Mattes>) -> (u32, u32, Vec<f32>) {
    let resampled;
    let (frame, input) = match &settings.geometry {
        Some((g, l)) => {
            let map = GeometryMap::new(g, l.as_ref(), frame.width, frame.height);
            let lin = resample(&map, frame.width, frame.height, |x, y| frame.signal_at(x, y), |s| settings.input.linear(s));
            resampled = Frame::from_rgba_f32(map.out_w, map.out_h, lin.iter().flat_map(|p| [p[0], p[1], p[2], 1.0]).collect());
            (&resampled, facet_colour::InputTransform::AcesCg.prepare())
        }
        None => (frame, settings.input.clone()),
    };
    let p = Pipeline::with_input(input, &settings.grade, settings.output);
    let pyramid = p.pyramid(frame);
    let mut out = Vec::with_capacity((frame.width * frame.height * 4) as usize);
    for y in 0..frame.height {
        for x in 0..frame.width {
            let o = p.output.apply(p.grade_pixel_with(frame, x, y, frame_no, pyramid.as_ref(), mattes));
            out.extend_from_slice(&[o[0], o[1], o[2], 1.0]);
        }
    }
    (frame.width, frame.height, out)
}
