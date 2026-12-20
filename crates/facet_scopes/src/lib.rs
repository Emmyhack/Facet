//! Scopes for judging a grade. All scopes read the graded frame in output
//! (display) space. Accumulation runs as a GPU compute pass; [`cpu`] holds the
//! reference implementation the GPU is tested against.
//!
//! Binning is defined once here and mirrored exactly in scopes.wgsl:
//! `bin = clamp(floor((v - LO) * scale), 0, n - 1)` with `scale` computed on
//! the CPU, so CPU and GPU land every sample in the same bin.

pub mod cpu;
pub mod gpu;

use facet_core::frame::YuvMatrix;

/// Lowest value the waveform and histogram show (sub black).
pub const LO: f32 = -0.0625;
/// Highest value shown (super white).
pub const HI: f32 = 1.0625;

/// Skin tone indicator ("I line") angle on the vectorscope, degrees counter
/// clockwise from +Cb.
pub const SKIN_LINE_DEGREES: f32 = 123.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeLayout {
    /// Waveform columns and rows.
    pub wave_w: u32,
    pub wave_h: u32,
    /// Columns per channel in the parade (rows = wave_h).
    pub parade_w: u32,
    /// Vectorscope is vec_n x vec_n.
    pub vec_n: u32,
    /// Histogram bins per channel.
    pub hist_n: u32,
}

impl Default for ScopeLayout {
    fn default() -> Self {
        ScopeLayout { wave_w: 512, wave_h: 256, parade_w: 256, vec_n: 256, hist_n: 256 }
    }
}

impl ScopeLayout {
    pub fn wave_len(&self) -> usize {
        (self.wave_w * self.wave_h) as usize
    }
    pub fn parade_len(&self) -> usize {
        (3 * self.parade_w * self.wave_h) as usize
    }
    pub fn vec_len(&self) -> usize {
        (self.vec_n * self.vec_n) as usize
    }
    pub fn hist_len(&self) -> usize {
        (4 * self.hist_n) as usize
    }
    pub fn total_len(&self) -> usize {
        self.wave_len() + self.parade_len() + self.vec_len() + self.hist_len()
    }

    pub fn value_scale(n: u32) -> f32 {
        n as f32 / (HI - LO)
    }

    /// Vectorscope spans Cb and Cr in [-0.5, 0.5] (100% saturation at the edge).
    pub fn vec_scale(&self) -> f32 {
        self.vec_n as f32 / 1.0
    }
}

/// Bin a value (shared definition; see crate docs).
#[inline]
pub fn bin(v: f32, scale: f32, n: u32) -> u32 {
    let b = ((v - LO) * scale).floor();
    if b < 0.0 {
        0
    } else if b >= n as f32 {
        n - 1
    } else {
        b as u32
    }
}

/// Bin a chroma value in [-0.5, 0.5].
#[inline]
pub fn vec_bin(c: f32, scale: f32, n: u32) -> u32 {
    let b = ((c + 0.5) * scale).floor();
    if b < 0.0 {
        0
    } else if b >= n as f32 {
        n - 1
    } else {
        b as u32
    }
}

/// Rec.709 luma and chroma weights used by the scopes for SDR output.
pub fn ycbcr_rows() -> [[f32; 3]; 3] {
    YuvMatrix::Bt709.to_ycbcr().0
}

/// The Y'CbCr matrix for an output: BT.2020 for HDR (BT.2100), Rec.709 otherwise.
pub fn matrix_for(hdr: bool) -> YuvMatrix {
    if hdr {
        YuvMatrix::Bt2020
    } else {
        YuvMatrix::Bt709
    }
}

/// Accumulated scope counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeData {
    pub layout: ScopeLayout,
    /// wave[row * wave_w + col], row 0 = lowest value.
    pub wave: Vec<u32>,
    /// parade[(ch * wave_h + row) * parade_w + col].
    pub parade: Vec<u32>,
    /// vec[cr_bin * vec_n + cb_bin].
    pub vec: Vec<u32>,
    /// hist[ch * hist_n + bin], ch 0..3 = R, G, B, luma.
    pub hist: Vec<u32>,
}

impl ScopeData {
    pub fn from_flat(layout: ScopeLayout, flat: &[u32]) -> ScopeData {
        let (a, rest) = flat.split_at(layout.wave_len());
        let (b, rest) = rest.split_at(layout.parade_len());
        let (c, d) = rest.split_at(layout.vec_len());
        ScopeData { layout, wave: a.to_vec(), parade: b.to_vec(), vec: c.to_vec(), hist: d[..layout.hist_len()].to_vec() }
    }
}
