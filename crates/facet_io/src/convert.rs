//! Pixel layout conversion between FFmpeg planes and Facet frames.
//!
//! Decode: planar YUV of any bit depth and chroma subsampling becomes
//! interleaved 16 bit [Y, Cb, Cr, A] with codes left aligned to 16 bits.
//! Chroma is upsampled with linear interpolation (co-sited horizontally,
//! centred vertically for 4:2:0, as in BT.709 / MPEG-2 practice).
//!
//! Encode: display RGB in [0, 1] becomes Y'CbCr codes with rounding.

use facet_core::frame::YuvMatrix;
use rayon::prelude::*;

/// One plane of an FFmpeg frame.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    pub data: &'a [u8],
    pub stride: usize,
}

impl Plane<'_> {
    #[inline]
    fn sample(&self, x: usize, y: usize, wide: bool) -> u32 {
        if wide {
            let i = y * self.stride + x * 2;
            u16::from_le_bytes([self.data[i], self.data[i + 1]]) as u32
        } else {
            self.data[y * self.stride + x] as u32
        }
    }
}

/// Pack planar YUV into interleaved left aligned 16 bit [Y, Cb, Cr, A].
/// `sub_x` / `sub_y` are log2 chroma subsampling (1 for 4:2:x).
#[allow(clippy::too_many_arguments)]
pub fn pack_yuv(width: usize, height: usize, bits: u32, sub_x: u32, sub_y: u32, y: Plane, u: Plane, v: Plane) -> Vec<u16> {
    let wide = bits > 8;
    let shift = 16 - bits;
    let cw = (width + (1 << sub_x) - 1) >> sub_x;
    let ch = (height + (1 << sub_y) - 1) >> sub_y;
    let mut out = vec![0u16; width * height * 4];
    out.par_chunks_mut(width * 4).enumerate().for_each(|(row, line)| {
        // Vertical chroma position: centred between luma rows for 4:2:0.
        let (c0, c1, w1) = if sub_y == 0 {
            (row, row, 0u32)
        } else {
            let k = row >> 1;
            if row & 1 == 0 {
                (k, k.saturating_sub(1), 1) // 3/4 * c[k] + 1/4 * c[k-1]
            } else {
                (k, (k + 1).min(ch - 1), 1)
            }
        };
        let chroma = |p: &Plane, cx: usize| -> u32 {
            let a = p.sample(cx, c0, wide) << shift;
            if w1 == 0 {
                a << 2
            } else {
                let b = p.sample(cx, c1, wide) << shift;
                3 * a + b
            }
        }; // result scaled by 4
        for x in 0..width {
            let yv = (y.sample(x, row, wide) << shift) as u16;
            let (cb, cr) = if sub_x == 0 {
                (chroma(&u, x), chroma(&v, x))
            } else {
                let cx = x >> 1;
                if x & 1 == 0 {
                    (chroma(&u, cx), chroma(&v, cx))
                } else {
                    let nx = (cx + 1).min(cw - 1);
                    ((chroma(&u, cx) + chroma(&u, nx)).div_ceil(2), (chroma(&v, cx) + chroma(&v, nx)).div_ceil(2))
                }
            };
            let o = &mut line[x * 4..x * 4 + 4];
            o[0] = yv;
            o[1] = ((cb + 2) / 4).min(65535) as u16;
            o[2] = ((cr + 2) / 4).min(65535) as u16;
            o[3] = 65535;
        }
    });
    out
}

/// Planar Y'CbCr codes ready for an encoder.
pub struct YuvPlanes {
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
    pub chroma_width: usize,
    pub chroma_height: usize,
}

/// Convert interleaved display RGBA f32 to limited range Y'CbCr planes.
/// RGB is clamped to [0, 1] first so the file matches the viewer.
pub fn rgb_to_yuv_planes(width: usize, height: usize, rgba: &[f32], bits: u32, sub_x: u32, sub_y: u32, matrix: YuvMatrix) -> YuvPlanes {
    let m = matrix.to_ycbcr().0;
    let k = (1u32 << (bits - 8)) as f32;
    let max = ((1u32 << bits) - 1) as f32;
    // Full resolution Y, Cb, Cr in float.
    let mut yf = vec![0f32; width * height];
    let mut cbf = vec![0f32; width * height];
    let mut crf = vec![0f32; width * height];
    yf.par_chunks_mut(width).zip(cbf.par_chunks_mut(width)).zip(crf.par_chunks_mut(width)).enumerate().for_each(|(row, ((yl, cbl), crl))| {
        for x in 0..width {
            let i = (row * width + x) * 4;
            let r = rgba[i].clamp(0.0, 1.0);
            let g = rgba[i + 1].clamp(0.0, 1.0);
            let b = rgba[i + 2].clamp(0.0, 1.0);
            yl[x] = m[0][0] * r + m[0][1] * g + m[0][2] * b;
            cbl[x] = m[1][0] * r + m[1][1] * g + m[1][2] * b;
            crl[x] = m[2][0] * r + m[2][1] * g + m[2][2] * b;
        }
    });
    let q = |v: f32, off: f32, range: f32| (off * k + range * k * v).round().clamp(0.0, max) as u16;
    let y: Vec<u16> = yf.iter().map(|v| q(*v, 16.0, 219.0)).collect();
    let cw = (width + (1 << sub_x) - 1) >> sub_x;
    let chh = (height + (1 << sub_y) - 1) >> sub_y;
    // Chroma: [1 2 1] / 4 co-sited horizontally, pair average vertically.
    let sub = |c: &[f32]| -> Vec<u16> {
        let mut out = vec![0u16; cw * chh];
        out.par_chunks_mut(cw).enumerate().for_each(|(cy, line)| {
            for (cx, o) in line.iter_mut().enumerate() {
                let mut acc = 0.0;
                let rows: &[usize] = if sub_y == 0 { &[cy] } else { &[cy * 2, (cy * 2 + 1).min(height - 1)] };
                for &ry in rows {
                    let at = |x: isize| c[ry * width + x.clamp(0, width as isize - 1) as usize];
                    acc += if sub_x == 0 {
                        at(cx as isize)
                    } else {
                        let x = (cx * 2) as isize;
                        0.25 * at(x - 1) + 0.5 * at(x) + 0.25 * at(x + 1)
                    };
                }
                *o = q(acc / rows.len() as f32, 128.0, 224.0);
            }
        });
        out
    };
    YuvPlanes { u: sub(&cbf), v: sub(&crf), y, chroma_width: cw, chroma_height: chh }
}

#[cfg(test)]
mod tests {
    use super::*;
    use facet_core::frame::{Frame, PixelData, SignalDecode};

    fn planes_from(p: &YuvPlanes, width: usize, bits: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize, usize) {
        let to_bytes = |v: &[u16]| -> Vec<u8> {
            if bits > 8 {
                v.iter().flat_map(|s| s.to_le_bytes()).collect()
            } else {
                v.iter().map(|s| *s as u8).collect()
            }
        };
        let bpp = if bits > 8 { 2 } else { 1 };
        (to_bytes(&p.y), to_bytes(&p.u), to_bytes(&p.v), width * bpp, p.chroma_width * bpp)
    }

    /// RGB -> YUV planes -> packed frame -> signal recovers the RGB within quantisation.
    #[test]
    fn yuv_round_trip_all_layouts() {
        let (w, h) = (64usize, 32usize);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                // Smooth content so chroma subsampling is near lossless.
                let r = 0.2 + 0.6 * x as f32 / w as f32;
                let g = 0.3 + 0.4 * y as f32 / h as f32;
                rgba.extend_from_slice(&[r, g, 0.5, 1.0]);
            }
        }
        for (bits, sx, sy) in [(8, 1, 1), (10, 1, 0), (10, 0, 0), (12, 1, 0), (10, 1, 1)] {
            let p = rgb_to_yuv_planes(w, h, &rgba, bits, sx, sy, YuvMatrix::Bt709);
            let (yb, ub, vb, ys, cs) = planes_from(&p, w, bits);
            let packed = pack_yuv(w, h, bits, sx, sy, Plane { data: &yb, stride: ys }, Plane { data: &ub, stride: cs }, Plane { data: &vb, stride: cs });
            let f = Frame { width: w as u32, height: h as u32, data: PixelData::U16(packed), decode: SignalDecode::yuv16(bits, YuvMatrix::Bt709, true) };
            let tol = 2.5 / ((1u32 << bits) as f32 * 0.85);
            // Skip a 2 px border: the chroma filters clamp at the image edge.
            for y in 2..h - 2 {
                for x in 2..w - 2 {
                    let s = f.signal_at(x as u32, y as u32);
                    let i = (y * w + x) * 4;
                    for c in 0..3 {
                        assert!((s[c] - rgba[i + c]).abs() < tol, "bits {bits} sub {sx}{sy} ({x},{y}) c{c}: {} vs {}", s[c], rgba[i + c]);
                    }
                }
            }
        }
    }
}
