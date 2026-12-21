//! Facet GPU pipeline (wgpu + WGSL). Every operation here has a CPU reference
//! in facet_core / facet_colour and is tested against it (max error 1e-4).
//! No UI code: Prism embeds this crate to render .facet grades.

pub mod context;
pub mod engine;
pub mod program;
pub mod yuv;

pub use context::{required_limits, GpuContext, GpuError};
pub use engine::{GpuSource, GradeEngine, SourceFormat, ViewOptions};
pub use program::Program;
pub use yuv::{GpuYuv, YuvLayout};
