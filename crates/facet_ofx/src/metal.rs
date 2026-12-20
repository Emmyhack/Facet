//! Metal rendering (OpenFX 1.5) for plugins that cannot render on the CPU.
//! Facet's frames are on the CPU around the effects, so a render copies the
//! source into a Metal buffer (or texture, for plugins that take textures),
//! hands the plugin that, an output and Facet's command queue, waits for
//! the queue, and reads the output back. The Objective-C side is
//! src/metal.m.
//!
//! Elsewhere than macOS there is no Metal: [`available`] is false and Metal
//! only plugins are skipped when their bundle loads.

pub use imp::{finish, queue, Buffer, Texture};

/// Whether Metal plugins can render here.
pub fn available() -> bool {
    queue().is_some()
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_int, c_ulong, c_void};

    extern "C" {
        fn facet_metal_queue() -> *mut c_void;
        fn facet_metal_buffer(bytes: *const c_void, length: c_ulong) -> *mut c_void;
        fn facet_metal_contents(buffer: *mut c_void) -> *const c_void;
        fn facet_metal_release(object: *mut c_void);
        fn facet_metal_finish() -> c_int;
        fn facet_metal_texture(pixels: *const f32, width: c_ulong, height: c_ulong) -> *mut c_void;
        fn facet_metal_texture_read(texture: *mut c_void, out: *mut f32) -> c_int;
    }

    /// Facet's Metal command queue (id<MTLCommandQueue>), created on first
    /// use; None without a Metal device.
    pub fn queue() -> Option<usize> {
        // SAFETY: no arguments; the queue is created once and kept for the
        // life of the process.
        let q = unsafe { facet_metal_queue() };
        (!q.is_null()).then_some(q as usize)
    }

    /// Wait until everything queued on Facet's command queue has run.
    pub fn finish() -> Result<(), String> {
        // SAFETY: no arguments; waits on Facet's own queue.
        match unsafe { facet_metal_finish() } {
            0 => Ok(()),
            _ => Err("the command queue reported an error".into()),
        }
    }

    /// A shared-storage MTLBuffer of f32 values, released when dropped.
    pub struct Buffer {
        ptr: *mut c_void,
        /// Its size in f32 values.
        len: usize,
    }

    // SAFETY: Metal objects are thread safe to retain, release and read from
    // any thread; the buffer is owned and not shared (not Sync).
    unsafe impl Send for Buffer {}

    impl Buffer {
        /// A buffer holding a copy of `values`.
        pub fn with(values: &[f32]) -> Result<Buffer, String> {
            Self::make(values.as_ptr().cast(), std::mem::size_of_val(values))
        }

        /// A buffer of `len` zeros.
        pub fn zeroed(len: usize) -> Result<Buffer, String> {
            Self::make(std::ptr::null(), len.checked_mul(4).ok_or("Metal buffer too large")?)
        }

        fn make(bytes: *const c_void, length: usize) -> Result<Buffer, String> {
            // SAFETY: `bytes` is null (zero fill) or points at `length`
            // readable bytes (a slice in `with`), copied before returning.
            let ptr = unsafe { facet_metal_buffer(bytes, length as c_ulong) };
            if ptr.is_null() {
                Err(format!("could not allocate a {length} byte Metal buffer"))
            } else {
                Ok(Buffer { ptr, len: length / 4 })
            }
        }

        /// The id<MTLBuffer>, as OpenFX passes it in kOfxImagePropData.
        pub fn ptr(&self) -> usize {
            self.ptr as usize
        }

        /// The first `len` values. Call once the GPU work writing them is done.
        /// At most the buffer's size.
        pub fn read(&self, len: usize) -> Vec<f32> {
            let len = len.min(self.len);
            // SAFETY: a live buffer we own.
            let p = unsafe { facet_metal_contents(self.ptr) } as *const f32;
            // SAFETY: shared storage, so the contents are CPU-visible and
            // `self.len` f32s long (len is clamped to it); the buffer outlives
            // the copy. Callers read only once the GPU is done writing.
            unsafe { std::slice::from_raw_parts(p, len) }.to_vec()
        }
    }

    impl Drop for Buffer {
        fn drop(&mut self) {
            // SAFETY: we hold the one reference facet_metal_buffer returned.
            unsafe { facet_metal_release(self.ptr) }
        }
    }

    /// An RGBA32Float MTLTexture, released when dropped.
    pub struct Texture {
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: as for Buffer.
    unsafe impl Send for Texture {}

    impl Texture {
        /// A width x height texture holding `pixels` (RGBA, rows in memory
        /// order), or zeros when None.
        pub fn new(pixels: Option<&[f32]>, width: u32, height: u32) -> Result<Texture, String> {
            let len = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4)).ok_or("Metal texture too large")?;
            if pixels.is_some_and(|p| p.len() != len) {
                return Err("texture size does not match its pixels".into());
            }
            // SAFETY: `pixels` is null (zeros) or width * height RGBA f32s
            // (checked above), copied before returning.
            let ptr = unsafe { facet_metal_texture(pixels.map_or(std::ptr::null(), |p| p.as_ptr()), c_ulong::from(width), c_ulong::from(height)) };
            if ptr.is_null() {
                Err(format!("could not allocate a {width} x {height} Metal texture"))
            } else {
                Ok(Texture { ptr, len })
            }
        }

        /// The id<MTLTexture>, as OpenFX passes it in kOfxImagePropData.
        pub fn ptr(&self) -> usize {
            self.ptr as usize
        }

        /// The pixels, after all work queued so far has run.
        pub fn read(&self) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; self.len];
            // SAFETY: a live texture we own; `out` holds width * height * 4
            // f32s, exactly what the read writes.
            match unsafe { facet_metal_texture_read(self.ptr, out.as_mut_ptr()) } {
                0 => Ok(out),
                _ => Err("the command queue reported an error".into()),
            }
        }
    }

    impl Drop for Texture {
        fn drop(&mut self) {
            // SAFETY: we hold the one reference facet_metal_texture returned.
            unsafe { facet_metal_release(self.ptr) }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    const NO_METAL: &str = "Metal is not available on this platform";

    pub fn queue() -> Option<usize> {
        None
    }

    pub fn finish() -> Result<(), String> {
        Err("Metal is not available on this platform".into())
    }

    /// No Metal: never made.
    pub struct Buffer(());

    impl Buffer {
        pub fn with(_values: &[f32]) -> Result<Buffer, String> {
            Err(NO_METAL.into())
        }
        pub fn zeroed(_len: usize) -> Result<Buffer, String> {
            Err(NO_METAL.into())
        }
        pub fn ptr(&self) -> usize {
            0
        }
        pub fn read(&self, len: usize) -> Vec<f32> {
            vec![0.0; len]
        }
    }

    /// No Metal: never made.
    pub struct Texture(());

    impl Texture {
        pub fn new(_pixels: Option<&[f32]>, _width: u32, _height: u32) -> Result<Texture, String> {
            Err(NO_METAL.into())
        }
        pub fn ptr(&self) -> usize {
            0
        }
        pub fn read(&self) -> Result<Vec<f32>, String> {
            Err(NO_METAL.into())
        }
    }
}
