//! Display RGB to limited range Y'CbCr planes on the GPU, for video export.
//! The readback is then the encoder's planes (2 bytes a sample, 3 to 6 bytes
//! a pixel) instead of RGBA f32 (16 bytes a pixel), and the CPU conversion
//! goes away. Matches facet_io::convert::rgb_to_yuv_planes to the code (see
//! the test in facet_app's export).

use crate::context::{GpuContext, GpuError};
use facet_core::frame::YuvMatrix;
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("shaders/yuv.wgsl");
const WORKGROUP: u32 = 256;

/// Bit depth and chroma subsampling of the planes (as an encoder's pixel format).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YuvLayout {
    pub bits: u32,
    /// 1: half horizontal chroma resolution.
    pub sub_x: u32,
    /// 1: half vertical chroma resolution.
    pub sub_y: u32,
    pub matrix: YuvMatrix,
}

/// Y, Cb and Cr planes, tightly packed, one u16 code per sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuYuv {
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
    pub chroma_width: usize,
    pub chroma_height: usize,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    w: u32,
    h: u32,
    sub_x: u32,
    sub_y: u32,
    cw: u32,
    ch: u32,
    pairs: u32,
    row: u32,
    m: [[f32; 4]; 3],
    k: f32,
    max_code: f32,
    pad: [f32; 2],
}

pub(crate) struct YuvPacker {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Storage and readback buffers, reused while the size holds.
    buffers: Option<(wgpu::Buffer, wgpu::Buffer, u64)>,
}

impl YuvPacker {
    pub(crate) fn new(d: &wgpu::Device) -> YuvPacker {
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("yuv.wgsl"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("yuv"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("yuv"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        YuvPacker { layout, pipeline, buffers: None }
    }

    /// Convert the top left `w` x `h` of `source` (RGBA f32) and read it back.
    pub(crate) fn pack(&mut self, ctx: &GpuContext, source: &wgpu::TextureView, (w, h): (u32, u32), l: YuvLayout) -> Result<GpuYuv, GpuError> {
        if w == 0 || h == 0 || l.sub_x > 1 || l.sub_y > 1 || !(8..=16).contains(&l.bits) {
            return Err(GpuError::Readback(format!("unsupported YUV layout {w}x{h} {l:?}")));
        }
        let (cw, ch) = ((w + l.sub_x) >> l.sub_x, (h + l.sub_y) >> l.sub_y);
        let samples = w as u64 * h as u64 + 2 * cw as u64 * ch as u64;
        let pairs = samples.div_ceil(2);
        let bytes = pairs * 4;
        let limits = ctx.device.limits();
        if bytes > limits.max_storage_buffer_binding_size || bytes > limits.max_buffer_size || pairs > u32::MAX as u64 / 2 {
            return Err(GpuError::Readback(format!("{w}x{h} is too large to convert on the GPU")));
        }
        let d = &ctx.device;
        if self.buffers.as_ref().map(|b| b.2) != Some(bytes) {
            let storage =
                d.create_buffer(&wgpu::BufferDescriptor { label: Some("yuv planes"), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let readback =
                d.create_buffer(&wgpu::BufferDescriptor { label: Some("yuv readback"), size: bytes, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            self.buffers = Some((storage, readback, bytes));
        }
        let Some((storage, readback, _)) = &self.buffers else { unreachable!() };
        let groups = (pairs as u32).div_ceil(WORKGROUP);
        let gx = groups.min(limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let m = l.matrix.to_ycbcr().0;
        let params = Params {
            w,
            h,
            sub_x: l.sub_x,
            sub_y: l.sub_y,
            cw,
            ch,
            pairs: pairs as u32,
            row: gx * WORKGROUP,
            m: [[m[0][0], m[0][1], m[0][2], 0.0], [m[1][0], m[1][1], m[1][2], 0.0], [m[2][0], m[2][1], m[2][2], 0.0]],
            k: (1u32 << (l.bits - 8)) as f32,
            max_code: ((1u32 << l.bits) - 1) as f32,
            pad: [0.0; 2],
        };
        let uniform = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("yuv params"), contents: bytemuck::bytes_of(&params), usage: wgpu::BufferUsages::UNIFORM });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(source) },
                wgpu::BindGroupEntry { binding: 2, resource: storage.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("yuv"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(storage, 0, readback, 0, bytes);
        ctx.queue.submit([enc.finish()]);
        // One copy, straight out of the mapped buffer.
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| GpuError::Readback(e.to_string()))?;
        rx.recv().map_err(|e| GpuError::Readback(e.to_string()))?.map_err(|e| GpuError::Readback(e.to_string()))?;
        let codes: Vec<u16> = {
            let mapped = readback.get_mapped_range(..).map_err(|e| GpuError::Readback(format!("{e:?}")))?;
            if cfg!(target_endian = "little") {
                bytemuck::pod_collect_to_vec(&mapped)
            } else {
                mapped.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
            }
        };
        readback.unmap();
        let (n, c) = ((w * h) as usize, (cw * ch) as usize);
        let mut y = codes;
        let mut v = y.split_off(n + c);
        v.truncate(c);
        let u = y.split_off(n);
        Ok(GpuYuv { y, u, v, chroma_width: cw as usize, chroma_height: ch as usize })
    }
}
