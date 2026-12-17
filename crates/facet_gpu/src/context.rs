//! GPU device creation and small helpers shared by the grade engine and scopes.

use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter: {0}")]
    NoAdapter(String),
    #[error("could not create GPU device: {0}")]
    Device(String),
    #[error("GPU readback failed: {0}")]
    Readback(String),
}

/// A device and queue. wgpu handles are cheap to clone, so the app can hand
/// eframe's device to Facet and Prism can hand in its own.
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
}

impl GpuContext {
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue, adapter_name: String) -> Arc<GpuContext> {
        Arc::new(GpuContext { device, queue, adapter_name })
    }

    /// Create a headless context (tests, benchmarks, command line export).
    pub fn headless() -> Result<Arc<GpuContext>, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("facet"),
            required_features: wgpu::Features::empty(),
            required_limits: required_limits(&adapter),
            ..Default::default()
        }))
        .map_err(|e| GpuError::Device(e.to_string()))?;
        Ok(Arc::new(GpuContext { device, queue, adapter_name: format!("{} ({:?})", info.name, info.backend) }))
    }
}

/// Limits Facet needs: default limits plus large storage buffers for 65^3
/// LUTs, large textures for high resolution photos (a 100 MP frame is 12k
/// wide) and read back buffers for full resolution float exports.
pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let a = adapter.limits();
    wgpu::Limits {
        max_storage_buffer_binding_size: a.max_storage_buffer_binding_size.min(256 << 20),
        max_buffer_size: a.max_buffer_size.min(4 << 30),
        max_texture_dimension_2d: a.max_texture_dimension_2d.max(wgpu::Limits::default().max_texture_dimension_2d),
        ..wgpu::Limits::default()
    }
}

/// Round bytes per row up to wgpu's copy alignment.
pub fn padded_bytes_per_row(unpadded: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align) * align
}

/// Copy a texture to the CPU, blocking. Returns tightly packed rows.
pub fn read_texture(ctx: &GpuContext, texture: &wgpu::Texture, bytes_per_pixel: u32) -> Result<Vec<u8>, GpuError> {
    let (w, h) = (texture.width(), texture.height());
    let unpadded = w * bytes_per_pixel;
    let padded = padded_bytes_per_row(unpadded);
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    read_buffer(ctx, &buf).map(|bytes| {
        if padded == unpadded {
            bytes
        } else {
            let mut out = Vec::with_capacity((unpadded * h) as usize);
            for row in bytes.chunks_exact(padded as usize) {
                out.extend_from_slice(&row[..unpadded as usize]);
            }
            out
        }
    })
}

/// Map a MAP_READ buffer and copy its contents out, blocking.
pub fn read_buffer(ctx: &GpuContext, buf: &wgpu::Buffer) -> Result<Vec<u8>, GpuError> {
    let (tx, rx) = std::sync::mpsc::channel();
    buf.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| GpuError::Readback(e.to_string()))?;
    rx.recv().map_err(|e| GpuError::Readback(e.to_string()))?.map_err(|e| GpuError::Readback(e.to_string()))?;
    let data = buf.get_mapped_range(..).map_err(|e| GpuError::Readback(format!("{e:?}")))?.to_vec();
    buf.unmap();
    Ok(data)
}
