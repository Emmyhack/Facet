//! The grade engine: uploads a frame, runs the WGSL pipeline, and exposes the
//! graded output (rgba32float, output space) and a display texture (rgba16float).

use crate::context::{read_texture, GpuContext, GpuError};
use crate::program::{Header, Program, FLAG_BEFORE};
use facet_core::frame::{Frame, PixelData, SignalDecode};
use facet_core::geometry::{Geometry, GeometryMap, LensCorrection};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("shaders/grade.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceFormat {
    F32,
    U16,
}

/// A frame uploaded to the GPU.
pub struct GpuSource {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub format: SourceFormat,
    pub decode: SignalDecode,
}

impl GpuSource {
    pub fn width(&self) -> u32 {
        self.texture.width()
    }
    pub fn height(&self) -> u32 {
        self.texture.height()
    }
}

/// Viewer options that affect the display texture only. Scopes and exports
/// always read the graded output texture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewOptions {
    /// Show the ungraded source everywhere in the display texture.
    pub before: bool,
    /// Split wipe: columns left of this x show the ungraded source.
    pub wipe_x: Option<u32>,
    /// Extra program flags (see `program::FLAG_*`).
    pub flags: u32,
    /// Show this layer's mask (index among enabled layers) as grey: the matte view.
    pub matte: Option<u32>,
    /// Frame number within the clip (seeds grain). Not a view setting, but
    /// it travels with each render.
    pub frame: u32,
}

pub struct Targets {
    pub output: wgpu::Texture,
    pub output_view: wgpu::TextureView,
    pub display: wgpu::Texture,
    pub display_view: wgpu::TextureView,
}

/// The blur pyramid's two mip chains: `levels` holds the finished levels,
/// `scratch` the horizontal blur.
struct PyramidTextures {
    levels: wgpu::Texture,
    scratch: wgpu::Texture,
    full_view: wgpu::TextureView,
    source_size: (u32, u32),
}

struct PyramidPipelines {
    layout0: [wgpu::BindGroupLayout; 2],
    layout1: wgpu::BindGroupLayout,
    empty_bind: wgpu::BindGroup,
    first: [wgpu::ComputePipeline; 2],
    down: wgpu::ComputePipeline,
    blur_h: wgpu::ComputePipeline,
    blur_v: wgpu::ComputePipeline,
}

pub struct GradeEngine {
    ctx: Arc<GpuContext>,
    layout: [wgpu::BindGroupLayout; 2],
    pipelines: [wgpu::ComputePipeline; 2],
    pyr: PyramidPipelines,
    pyramid: Option<PyramidTextures>,
    /// Bound as the pyramid when the grade does not need one.
    dummy_pyramid: wgpu::TextureView,
    /// Smart mask mattes of the current frame (a 1x1 blank when none), and
    /// which layers are present.
    smart: (wgpu::Texture, wgpu::TextureView),
    smart_present: u32,
    /// Clip geometry and lens correction (None: the source as is).
    geometry: Option<(Geometry, Option<LensCorrection>)>,
    resample_pipelines: [wgpu::ComputePipeline; 2],
    resample_header: wgpu::Buffer,
    resample_params: wgpu::Buffer,
    /// The resampled source: texture and view.
    resampled: Option<(wgpu::Texture, wgpu::TextureView)>,
    header: wgpu::Buffer,
    ops: wgpu::Buffer,
    params: wgpu::Buffer,
    program: Option<Program>,
    targets: Option<Targets>,
    /// Built on first use (video export only).
    yuv: Option<crate::yuv::YuvPacker>,
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn float_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }
}

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 },
        count: None,
    }
}

fn smart_texture(d: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let t = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("smart mattes"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: facet_core::matte::LAYERS as u32 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let v = t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    (t, v)
}

impl GradeEngine {
    /// The smart mask mattes for the frames rendered next (None: no mattes,
    /// smart masks select nothing).
    pub fn set_mattes(&mut self, mattes: Option<&facet_core::matte::Mattes>) {
        let Some(m) = mattes.filter(|m| m.present.iter().any(|p| *p)) else {
            self.smart_present = 0;
            return;
        };
        let size = self.smart.0.size();
        if (size.width, size.height) != (m.width, m.height) {
            self.smart = smart_texture(&self.ctx.device, m.width, m.height);
        }
        self.ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.smart.0, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&m.data),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * m.width), rows_per_image: Some(m.height) },
            wgpu::Extent3d { width: m.width, height: m.height, depth_or_array_layers: facet_core::matte::LAYERS as u32 },
        );
        self.smart_present = m.present.iter().enumerate().map(|(i, p)| (*p as u32) << i).sum();
    }

    pub fn new(ctx: Arc<GpuContext>) -> GradeEngine {
        let d = &ctx.device;
        let make = |fmt: SourceFormat| {
            let (decl, sample) = match fmt {
                SourceFormat::F32 => ("texture_2d<f32>", wgpu::TextureSampleType::Float { filterable: false }),
                SourceFormat::U16 => ("texture_2d<u32>", wgpu::TextureSampleType::Uint),
            };
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("grade"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                        count: None,
                    },
                    storage_entry(1),
                    storage_entry(2),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture { sample_type: sample, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                    storage_texture_entry(4, wgpu::TextureFormat::Rgba32Float),
                    storage_texture_entry(5, wgpu::TextureFormat::Rgba16Float),
                    float_texture_entry(6),
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                        count: None,
                    },
                ],
            });
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("grade.wgsl"), source: wgpu::ShaderSource::Wgsl(SHADER.replace("{{INPUT_TEXTURE}}", decl).into()) });
            let layout0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pyramid source"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                        count: None,
                    },
                    storage_entry(1),
                    storage_entry(2),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture { sample_type: sample, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                ],
            });
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("grade"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grade"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (layout, pipeline, module, layout0)
        };
        let (lf, pf, module, l0f) = make(SourceFormat::F32);
        let (lu, pu, module_u, l0u) = make(SourceFormat::U16);
        let layout1 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyramid level"),
            entries: &[float_texture_entry(0), storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float)],
        });
        let empty_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("empty"), entries: &[] });
        let empty_bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("empty"), layout: &empty_layout, entries: &[] });
        let pyr_pipeline = |module: &wgpu::ShaderModule, l0: &wgpu::BindGroupLayout, entry: &str| {
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(entry), bind_group_layouts: &[Some(l0), Some(&layout1)], immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let resample_header = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resample header"),
            size: std::mem::size_of::<Header>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let resample_params =
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("resample params"), contents: &[0u8; 16], usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        let resample_pipelines = [pyr_pipeline(&module, &l0f, "resample"), pyr_pipeline(&module_u, &l0u, "resample")];
        let pyr = PyramidPipelines {
            first: [pyr_pipeline(&module, &l0f, "pyr_first"), pyr_pipeline(&module_u, &l0u, "pyr_first")],
            down: pyr_pipeline(&module, &empty_layout, "pyr_down"),
            blur_h: pyr_pipeline(&module, &empty_layout, "pyr_blur_h"),
            blur_v: pyr_pipeline(&module, &empty_layout, "pyr_blur_v"),
            layout0: [l0f, l0u],
            layout1,
            empty_bind,
        };
        let dummy_pyramid = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("no pyramid"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let smart = smart_texture(d, 1, 1);
        let header = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade header"),
            size: std::mem::size_of::<Header>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let empty = |label| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &[0u8; 16], usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        GradeEngine {
            ops: empty("grade ops"),
            params: empty("grade params"),
            ctx,
            layout: [lf, lu],
            pipelines: [pf, pu],
            resample_pipelines,
            pyr,
            pyramid: None,
            dummy_pyramid,
            smart,
            smart_present: 0,
            geometry: None,
            resample_header,
            resample_params,
            resampled: None,
            header,
            program: None,
            targets: None,
            yuv: None,
        }
    }

    pub fn context(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    /// Upload the program (call when the grade or transforms change).
    pub fn set_program(&mut self, program: Program) {
        let d = &self.ctx.device;
        let ops: &[u8] = if program.ops.is_empty() { &[0u8; 16] } else { bytemuck::cast_slice(&program.ops) };
        let params: &[u8] = if program.params.is_empty() { &[0u8; 16] } else { bytemuck::cast_slice(&program.params) };
        // Reuse buffers when they are large enough: parameter tweaks then cost one small write.
        if self.ops.size() >= ops.len() as u64 {
            self.ctx.queue.write_buffer(&self.ops, 0, ops);
        } else {
            self.ops = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("grade ops"), contents: ops, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        }
        if self.params.size() >= params.len() as u64 {
            self.ctx.queue.write_buffer(&self.params, 0, params);
        } else {
            let size = (params.len() as u64).next_power_of_two().max(1024);
            self.params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("grade params"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.ctx.queue.write_buffer(&self.params, 0, params);
        }
        self.program = Some(program);
    }

    pub fn program(&self) -> Option<&Program> {
        self.program.as_ref()
    }

    /// Upload a frame, reusing `existing` when its size and format match.
    pub fn upload(&self, frame: &Frame, existing: Option<GpuSource>) -> GpuSource {
        let (format, tex_format, bpp, bytes): (_, _, u32, &[u8]) = match &frame.data {
            PixelData::F32(d) => (SourceFormat::F32, wgpu::TextureFormat::Rgba32Float, 16, bytemuck::cast_slice(d)),
            PixelData::U16(d) => (SourceFormat::U16, wgpu::TextureFormat::Rgba16Uint, 8, bytemuck::cast_slice(d)),
        };
        let size = wgpu::Extent3d { width: frame.width, height: frame.height, depth_or_array_layers: 1 };
        let reuse = existing.filter(|s| s.format == format && s.width() == frame.width && s.height() == frame.height);
        let (texture, view) = match reuse {
            Some(s) => (s.texture, s.view),
            None => {
                let t = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("source"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: tex_format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let v = t.create_view(&Default::default());
                (t, v)
            }
        };
        self.ctx.queue.write_texture(texture.as_image_copy(), bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(frame.width * bpp), rows_per_image: Some(frame.height) }, size);
        GpuSource { texture, view, format, decode: frame.decode }
    }

    fn ensure_targets(&mut self, w: u32, h: u32) {
        if let Some(t) = &self.targets {
            if t.output.width() == w && t.output.height() == h {
                return;
            }
        }
        let make = |label, format, extra| {
            let t = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            });
            let v = t.create_view(&Default::default());
            (t, v)
        };
        let (output, output_view) = make("graded output", wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::empty());
        let (display, display_view) = make("display", wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::empty());
        self.targets = Some(Targets { output, output_view, display, display_view });
    }

    /// Encode the grade dispatch into `enc`. Call `set_program` first.
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, src: &GpuSource, view: &ViewOptions) {
        let mut flags = view.flags;
        if view.before {
            flags |= FLAG_BEFORE;
        }
        let wipe = view.wipe_x.map(|x| x as i32).unwrap_or(-1);
        // Geometry: resample into linear AP1 first; the grade then reads that
        // through an identity input stage.
        let map = self.geometry_map(src.width(), src.height());
        if let Some(map) = &map {
            self.encode_resample(enc, src, map);
        }
        let program = self.program.as_ref().expect("set_program before render");
        let (w, h, decode) = match &map {
            Some(m) => (m.out_w, m.out_h, SignalDecode::FLOAT_RGB),
            None => (src.width(), src.height(), src.decode),
        };
        let mut header = program.header(w, h, &decode, wipe, flags);
        if map.is_some() {
            header.in_curve = facet_core::transfer::TransferFn::Linear.id();
            header.in_m = facet_core::math::M3::IDENTITY.to_padded_rows();
            header.in_uses_cv = 0;
        }
        header.matte_layer = view.matte.unwrap_or(crate::program::NO_MATTE);
        header.frame = view.frame;
        header.smart = self.smart_present;
        let levels = header.pyr_levels;
        self.ctx.queue.write_buffer(&self.header, 0, bytemuck::bytes_of(&header));
        self.ensure_targets(w, h);
        let (idx, src_view) = match (&map, &self.resampled) {
            (Some(_), Some(r)) => (0, r.1.clone()),
            _ => (
                match src.format {
                    SourceFormat::F32 => 0,
                    SourceFormat::U16 => 1,
                },
                src.view.clone(),
            ),
        };
        if levels > 0 {
            self.encode_pyramid(enc, &src_view, (w, h), idx, levels);
        }
        let t = self.targets.as_ref().unwrap();
        let pyr_view = match (&self.pyramid, levels) {
            (Some(p), 1..) => &p.full_view,
            _ => &self.dummy_pyramid,
        };
        let bind = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grade"),
            layout: &self.layout[idx],
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.header.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.ops.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&src_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.output_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&t.display_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(pyr_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.smart.1) },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grade"), timestamp_writes: None });
        pass.set_pipeline(&self.pipelines[idx]);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    /// Crop, straighten, orient and lens correct the source (None or an
    /// identity geometry and no lens: render the source as is).
    pub fn set_geometry(&mut self, geometry: Option<(Geometry, Option<LensCorrection>)>) {
        self.geometry = geometry.filter(|(g, l)| !g.is_identity() || l.map(|l| !l.is_none()).unwrap_or(false));
    }

    fn geometry_map(&self, w: u32, h: u32) -> Option<GeometryMap> {
        self.geometry.as_ref().map(|(g, l)| GeometryMap::new(g, l.as_ref(), w, h))
    }

    /// The size the grade renders at for a source of `w` x `h`.
    pub fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        self.geometry_map(w, h).map(|m| (m.out_w, m.out_h)).unwrap_or((w, h))
    }

    fn encode_resample(&mut self, enc: &mut wgpu::CommandEncoder, src: &GpuSource, map: &GeometryMap) {
        let program = self.program.as_ref().expect("set_program before render");
        let d = &self.ctx.device;
        // Params: the geometry block, then the input table if any.
        let mut params: Vec<f32> = Vec::with_capacity(24);
        params.extend_from_slice(&map.affine);
        params.extend_from_slice(&map.centre);
        params.push(map.norm);
        params.extend_from_slice(&map.dist);
        params.extend_from_slice(&map.tca_red);
        params.extend_from_slice(&map.tca_blue);
        params.extend_from_slice(&map.vig);
        params.push(map.vig_scale);
        let mut header = program.header(src.width(), src.height(), &src.decode, -1, 0);
        if let Some(t) = &program.input.table {
            header.in_table = params.len() as u32;
            params.push(t.n as f32);
            params.extend_from_slice(&t.data);
        }
        self.ctx.queue.write_buffer(&self.resample_header, 0, bytemuck::bytes_of(&header));
        let bytes: &[u8] = bytemuck::cast_slice(&params);
        if self.resample_params.size() < bytes.len() as u64 {
            self.resample_params = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resample params"),
                size: (bytes.len() as u64).next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        self.ctx.queue.write_buffer(&self.resample_params, 0, bytes);
        let stale = self.resampled.as_ref().map(|r| r.0.width() != map.out_w || r.0.height() != map.out_h).unwrap_or(true);
        if stale {
            let t = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("resampled source"),
                size: wgpu::Extent3d { width: map.out_w, height: map.out_h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let v = t.create_view(&Default::default());
            self.resampled = Some((t, v));
        }
        let idx = match src.format {
            SourceFormat::F32 => 0,
            SourceFormat::U16 => 1,
        };
        let g0 = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resample source"),
            layout: &self.pyr.layout0[idx],
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.resample_header.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.ops.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.resample_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&src.view) },
            ],
        });
        let g1 = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resample target"),
            layout: &self.pyr.layout1,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.dummy_pyramid) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.resampled.as_ref().unwrap().1) },
            ],
        });
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("resample"), timestamp_writes: None });
        cp.set_pipeline(&self.resample_pipelines[idx]);
        cp.set_bind_group(0, &g0, &[]);
        cp.set_bind_group(1, &g1, &[]);
        cp.dispatch_workgroups(map.out_w.div_ceil(16), map.out_h.div_ceil(16), 1);
    }

    /// Build the blur pyramid of the layer-stack input (see facet_core::pyramid).
    fn encode_pyramid(&mut self, enc: &mut wgpu::CommandEncoder, src_view: &wgpu::TextureView, (w, h): (u32, u32), idx: usize, levels: u32) {
        let d = &self.ctx.device;
        let stale = self.pyramid.as_ref().map(|p| p.source_size != (w, h) || p.levels.mip_level_count() != levels).unwrap_or(true);
        if stale {
            let (w1, h1) = facet_core::pyramid::level_size(w, h, 1);
            let make = |label| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w1, height: h1, depth_or_array_layers: 1 },
                    mip_level_count: levels,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            let levels_tex = make("pyramid");
            let scratch = make("pyramid scratch");
            let full_view = levels_tex.create_view(&Default::default());
            self.pyramid = Some(PyramidTextures { levels: levels_tex, scratch, full_view, source_size: (w, h) });
        }
        let p = self.pyramid.as_ref().unwrap();
        let mip = |t: &wgpu::Texture, i: u32| t.create_view(&wgpu::TextureViewDescriptor { base_mip_level: i, mip_level_count: Some(1), ..Default::default() });
        let group0 = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pyramid source"),
            layout: &self.pyr.layout0[idx],
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.header.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.ops.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(src_view) },
            ],
        });
        let pass = |enc: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, g0: &wgpu::BindGroup, input: &wgpu::TextureView, output: &wgpu::TextureView, size: (u32, u32)| {
            let g1 = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pyramid level"),
                layout: &self.pyr.layout1,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(input) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(output) },
                ],
            });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pyramid"), timestamp_writes: None });
            cp.set_pipeline(pipeline);
            cp.set_bind_group(0, g0, &[]);
            cp.set_bind_group(1, &g1, &[]);
            cp.dispatch_workgroups(size.0.div_ceil(16), size.1.div_ceil(16), 1);
        };
        for k in 1..=levels {
            let i = k - 1;
            let size = facet_core::pyramid::level_size(w, h, k);
            let (lv, sc) = (mip(&p.levels, i), mip(&p.scratch, i));
            if k == 1 {
                pass(enc, &self.pyr.first[idx], &group0, &sc, &lv, size);
            } else {
                pass(enc, &self.pyr.down, &self.pyr.empty_bind, &mip(&p.levels, i - 1), &lv, size);
            }
            pass(enc, &self.pyr.blur_h, &self.pyr.empty_bind, &lv, &sc, size);
            pass(enc, &self.pyr.blur_v, &self.pyr.empty_bind, &sc, &lv, size);
        }
    }

    /// Encode and submit.
    pub fn render(&mut self, src: &GpuSource, view: &ViewOptions) {
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, src, view);
        self.ctx.queue.submit([enc.finish()]);
    }

    pub fn targets(&self) -> Option<&Targets> {
        self.targets.as_ref()
    }

    /// Read the graded output (RGBA f32) back to the CPU. Blocking.
    pub fn read_output(&self) -> Result<Vec<f32>, GpuError> {
        let t = self.targets.as_ref().ok_or_else(|| GpuError::Readback("nothing rendered".into()))?;
        let bytes = read_texture(&self.ctx, &t.output, 16)?;
        Ok(bytemuck::pod_collect_to_vec(&bytes))
    }

    /// The top left `width` x `height` of the rendered output as limited
    /// range Y'CbCr planes, converted on the GPU (what read_output and
    /// facet_io's rgb_to_yuv_planes give, with a fifth of the readback).
    pub fn read_output_yuv(&mut self, width: u32, height: u32, layout: crate::yuv::YuvLayout) -> Result<crate::yuv::GpuYuv, GpuError> {
        let t = self.targets.as_ref().ok_or_else(|| GpuError::Readback("nothing rendered".into()))?;
        if width > t.output.width() || height > t.output.height() {
            return Err(GpuError::Readback("YUV size exceeds the output".into()));
        }
        let packer = self.yuv.get_or_insert_with(|| crate::yuv::YuvPacker::new(&self.ctx.device));
        packer.pack(&self.ctx, &t.output_view, (width, height), layout)
    }

    /// Replace the rendered output and display (RGBA f32, the targets'
    /// size) with pictures processed on the CPU, such as the graded output
    /// through effects that run after the grade. Display values are
    /// clamped to 0..1 as the shader does.
    pub fn write_targets(&self, output: &[f32], display: &[f32]) -> Result<(), GpuError> {
        let t = self.targets.as_ref().ok_or_else(|| GpuError::Readback("nothing rendered".into()))?;
        let (w, h) = (t.output.width(), t.output.height());
        let n = (w * h * 4) as usize;
        if output.len() != n || display.len() != n {
            return Err(GpuError::Readback(format!("expected {w}x{h} RGBA")));
        }
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        self.ctx.queue.write_texture(t.output.as_image_copy(), bytemuck::cast_slice(output), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 16), rows_per_image: Some(h) }, size);
        let halves: Vec<u16> = display.iter().map(|v| f32_to_f16(v.clamp(0.0, 1.0))).collect();
        self.ctx.queue.write_texture(t.display.as_image_copy(), bytemuck::cast_slice(&halves), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) }, size);
        Ok(())
    }

    /// Read the viewer's display texture (RGBA f16) back as f32. Blocking.
    pub fn read_display(&self) -> Result<Vec<f32>, GpuError> {
        let t = self.targets.as_ref().ok_or_else(|| GpuError::Readback("nothing rendered".into()))?;
        let bytes = read_texture(&self.ctx, &t.display, 8)?;
        Ok(bytes.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
    }
}

/// f32 in 0..1 (or NaN) to f16, rounded to nearest.
fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let v = v.clamp(0.0, 65504.0);
    if v < 6.103_515_6e-5 {
        // Subnormal: units of 2^-24.
        return (v * 16_777_216.0).round() as u16;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    // Round the 23 bit mantissa to 10 bits (ties to even); a carry bumps the exponent.
    let mut h = ((exp as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    h as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    match exp {
        0 => sign * man * (2.0f32).powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => sign * (1.0 + man / 1024.0) * (2.0f32).powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips() {
        for i in 0..=0x3c00u16 {
            // Every f16 in 0..1 converts back to itself.
            assert_eq!(f32_to_f16(f16_to_f32(i)), i, "{i:#x}");
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-0.5), 0);
        // Between two f16s, the nearer wins.
        let (a, b) = (f16_to_f32(0x3800), f16_to_f32(0x3801));
        assert_eq!(f32_to_f16(a + (b - a) * 0.3), 0x3800);
        assert_eq!(f32_to_f16(a + (b - a) * 0.7), 0x3801);
    }
}
