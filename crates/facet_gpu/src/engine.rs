//! The grade engine: uploads a frame, runs the WGSL pipeline, and exposes the
//! graded output (rgba32float, output space) and a display texture (rgba16float).

use crate::context::{read_texture, GpuContext, GpuError};
use crate::program::{Header, Program, FLAG_BEFORE};
use facet_core::frame::{Frame, PixelData, SignalDecode};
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
}

pub struct Targets {
    pub output: wgpu::Texture,
    pub output_view: wgpu::TextureView,
    pub display: wgpu::Texture,
    pub display_view: wgpu::TextureView,
}

pub struct GradeEngine {
    ctx: Arc<GpuContext>,
    layout: [wgpu::BindGroupLayout; 2],
    pipelines: [wgpu::ComputePipeline; 2],
    header: wgpu::Buffer,
    ops: wgpu::Buffer,
    params: wgpu::Buffer,
    program: Option<Program>,
    targets: Option<Targets>,
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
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

impl GradeEngine {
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
                ],
            });
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grade.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER.replace("{{INPUT_TEXTURE}}", decl).into()),
            });
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grade"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grade"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (layout, pipeline)
        };
        let (lf, pf) = make(SourceFormat::F32);
        let (lu, pu) = make(SourceFormat::U16);
        let header = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade header"),
            size: std::mem::size_of::<Header>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let empty = |label| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &[0u8; 16], usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST })
        };
        GradeEngine {
            ops: empty("grade ops"),
            params: empty("grade params"),
            ctx,
            layout: [lf, lu],
            pipelines: [pf, pu],
            header,
            program: None,
            targets: None,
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
            self.ops = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grade ops"),
                contents: ops,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        }
        if self.params.size() >= params.len() as u64 {
            self.ctx.queue.write_buffer(&self.params, 0, params);
        } else {
            let size = (params.len() as u64).next_power_of_two().max(1024);
            self.params = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grade params"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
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
        self.ctx.queue.write_texture(
            texture.as_image_copy(),
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(frame.width * bpp), rows_per_image: Some(frame.height) },
            size,
        );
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
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING | extra,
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
        let program = self.program.as_ref().expect("set_program before render");
        let (w, h) = (src.width(), src.height());
        let mut flags = view.flags;
        if view.before {
            flags |= FLAG_BEFORE;
        }
        let wipe = view.wipe_x.map(|x| x as i32).unwrap_or(-1);
        let mut header = program.header(w, h, &src.decode, wipe, flags);
        header.matte_layer = view.matte.unwrap_or(crate::program::NO_MATTE);
        self.ctx.queue.write_buffer(&self.header, 0, bytemuck::bytes_of(&header));
        self.ensure_targets(w, h);
        let t = self.targets.as_ref().unwrap();
        let idx = match src.format {
            SourceFormat::F32 => 0,
            SourceFormat::U16 => 1,
        };
        let bind = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grade"),
            layout: &self.layout[idx],
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.header.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.ops.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&src.view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.output_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&t.display_view) },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grade"), timestamp_writes: None });
        pass.set_pipeline(&self.pipelines[idx]);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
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
}
