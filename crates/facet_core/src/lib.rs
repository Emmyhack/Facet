//! Facet colour engine core: colour maths, the grade data model and the CPU
//! reference implementation of every operation. No UI, no GPU, no IO.

pub mod anim;
pub mod assist;
pub mod cpu;
pub mod curve;
pub mod fmath;
pub mod frame;
pub mod fuzz;
pub mod gamut;
pub mod geometry;
pub mod grade;
pub mod looks;
pub mod lut;
pub mod mask;
pub mod matching;
pub mod math;
pub mod matte;
pub mod photo;
pub mod pyramid;
pub mod scenes;
pub mod skin;
pub mod skin_bench;
pub mod tracker;
pub mod transfer;

pub use cpu::PreparedGrade;
pub use grade::*;
pub use math::{Rgb, M3};
