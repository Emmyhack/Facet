//! Metal buffer rendering (OpenFX 1.5) for plugins that cannot render on
//! the CPU. Facet's frames are on the CPU around the effects, so a render
//! copies the source into a shared-storage MTLBuffer, hands the plugin that
//! buffer, an output buffer and Facet's command queue, waits for the queue,
//! and reads the output back. The Objective-C side is src/metal.m.
//!
//! Elsewhere than macOS there is no Metal: [`available`] is false and Metal
//! only plugins are skipped when their bundle loads.

pub use imp::{finish, queue, Buffer};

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
    }

    /// Facet's Metal command queue (id<MTLCommandQueue>), created on first
    /// use; None without a Metal device.
    pub fn queue() -> Option<usize> {
        let q = unsafe { facet_metal_queue() };
        (!q.is_null()).then_some(q as usize)
    }

    /// Wait until everything queued on Facet's command queue has run.
    pub fn finish() -> Result<(), String> {
        match unsafe { facet_metal_finish() } {
            0 => Ok(()),
            _ => Err("the command queue reported an error".into()),
        }
    }

    /// A shared-storage MTLBuffer of f32 values, released when dropped.
    pub struct Buffer {
        ptr: *mut c_void,
    }

    unsafe impl Send for Buffer {}

    impl Buffer {
        /// A buffer holding a copy of `values`.
        pub fn with(values: &[f32]) -> Result<Buffer, ()> {
            Self::make(values.as_ptr().cast(), std::mem::size_of_val(values))
        }

        /// A buffer of `len` zeros.
        pub fn zeroed(len: usize) -> Result<Buffer, ()> {
            Self::make(std::ptr::null(), len * 4)
        }

        fn make(bytes: *const c_void, length: usize) -> Result<Buffer, ()> {
            let ptr = unsafe { facet_metal_buffer(bytes, length as c_ulong) };
            if ptr.is_null() {
                Err(())
            } else {
                Ok(Buffer { ptr })
            }
        }

        /// The id<MTLBuffer>, as OpenFX passes it in kOfxImagePropData.
        pub fn ptr(&self) -> usize {
            self.ptr as usize
        }

        /// The first `len` values. Call once the GPU work writing them is done.
        pub fn read(&self, len: usize) -> Vec<f32> {
            let p = unsafe { facet_metal_contents(self.ptr) } as *const f32;
            unsafe { std::slice::from_raw_parts(p, len) }.to_vec()
        }
    }

    impl Drop for Buffer {
        fn drop(&mut self) {
            unsafe { facet_metal_release(self.ptr) }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    pub fn queue() -> Option<usize> {
        None
    }

    pub fn finish() -> Result<(), String> {
        Err("Metal is not available on this platform".into())
    }

    /// No Metal: never made.
    pub struct Buffer(());

    impl Buffer {
        pub fn with(_values: &[f32]) -> Result<Buffer, ()> {
            Err(())
        }
        pub fn zeroed(_len: usize) -> Result<Buffer, ()> {
            Err(())
        }
        pub fn ptr(&self) -> usize {
            0
        }
        pub fn read(&self, len: usize) -> Vec<f32> {
            vec![0.0; len]
        }
    }
}
