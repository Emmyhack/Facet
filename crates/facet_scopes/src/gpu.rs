//! GPU scopes: one accumulation pass with atomics, then one pass per image.

use crate::{ScopeData, ScopeLayout};
use bytemuck::{Pod, Zeroable};
use facet_gpu::context::{read_buffer, GpuContext, GpuError};
use std::sync::Arc;

const SHADER: &str = include_str!("shaders/scopes.wgsl");
pub const HIST_IMAGE_HEIGHT: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    width: u32,
    height: u32,
    wave_w: u32,
    wave_h: u32,
    parade_w: u32,
    vec_n: u32,
    hist_n: u32,
    pad0: u32,
    wave_scale: f32,
    hist_scale: f32,
    vec_scale: f32,
    gain: f32,
    y_row: [f32; 4],
    cb_row: [f32; 4],
    cr_row: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeKind {
    Waveform,
    Parade,
    Vectorscope,
    Histogram,
}

pub struct ScopeImage {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

pub struct GpuScopes {
    ctx: Arc<GpuContext>,
    layout: ScopeLayout,
    settings: wgpu::Buffer,
    counts: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    accumulate: wgpu::ComputePipeline,
    render: [wgpu::ComputePipeline; 4],
    images: [ScopeImage; 4],
    /// Brightness of the scope traces.
    pub gain: f32,
    /// Y'CbCr matrix of the output (BT.2020 for HDR).
    pub matrix: facet_core::frame::YuvMatrix,
}

impl GpuScopes {
    pub fn new(ctx: Arc<GpuContext>, layout: ScopeLayout) -> GpuScopes {
        let d = &ctx.device;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let img = |binding| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )
        };
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scopes"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(2, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }),
                img(3),
                img(4),
                img(5),
                img(6),
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("scopes.wgsl"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("scopes"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = |entry: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let image = |w: u32, h: u32, label| {
            let texture = d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            ScopeImage { texture, view }
        };
        let l = layout;
        GpuScopes {
            settings: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scope settings"),
                size: std::mem::size_of::<Settings>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            counts: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scope counts"),
                size: (l.total_len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            accumulate: pipe("accumulate"),
            render: [pipe("render_wave"), pipe("render_parade"), pipe("render_vec"), pipe("render_hist")],
            images: [
                image(l.wave_w, l.wave_h, "waveform"),
                image(3 * l.parade_w, l.wave_h, "parade"),
                image(l.vec_n, l.vec_n, "vectorscope"),
                image(l.hist_n, HIST_IMAGE_HEIGHT, "histogram"),
            ],
            bgl,
            layout,
            ctx,
            gain: 40.0,
            matrix: facet_core::frame::YuvMatrix::Bt709,
        }
    }

    pub fn layout(&self) -> ScopeLayout {
        self.layout
    }

    pub fn image(&self, kind: ScopeKind) -> &ScopeImage {
        &self.images[kind as usize]
    }

    /// Encode accumulation and image passes for a graded rgba32float texture.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, src: &wgpu::TextureView, width: u32, height: u32) {
        let l = self.layout;
        let m = self.matrix.to_ycbcr().0;
        let row = |r: [f32; 3]| [r[0], r[1], r[2], 0.0];
        let s = Settings {
            width,
            height,
            wave_w: l.wave_w,
            wave_h: l.wave_h,
            parade_w: l.parade_w,
            vec_n: l.vec_n,
            hist_n: l.hist_n,
            pad0: 0,
            wave_scale: ScopeLayout::value_scale(l.wave_h),
            hist_scale: ScopeLayout::value_scale(l.hist_n),
            vec_scale: l.vec_scale(),
            gain: self.gain,
            y_row: row(m[0]),
            cb_row: row(m[1]),
            cr_row: row(m[2]),
        };
        self.ctx.queue.write_buffer(&self.settings, 0, bytemuck::bytes_of(&s));
        let bind = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scopes"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.settings.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 2, resource: self.counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.images[0].view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.images[1].view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.images[2].view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.images[3].view) },
            ],
        });
        enc.clear_buffer(&self.counts, 0, None);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("scopes"), timestamp_writes: None });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&self.accumulate);
        pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        for (p, img) in self.render.iter().zip(&self.images) {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(img.texture.width().div_ceil(16), img.texture.height().div_ceil(16), 1);
        }
    }

    /// Read the raw counts back (tests). Blocking.
    pub fn read_counts(&self) -> Result<ScopeData, GpuError> {
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scope readback"),
            size: self.counts.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.counts, 0, &staging, 0, self.counts.size());
        self.ctx.queue.submit([enc.finish()]);
        let bytes = read_buffer(&self.ctx, &staging)?;
        Ok(ScopeData::from_flat(self.layout, &bytemuck::pod_collect_to_vec::<u8, u32>(&bytes)))
    }
}
