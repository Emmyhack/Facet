//! Decoded frames and the signal decode stage.
//!
//! Frames keep the decoder's code values (YUV or RGB) untouched. Converting
//! code values to the legal-normalised RGB signal happens in the pipeline, in
//! float, without clipping, so super whites and sub blacks in log footage
//! survive. The formula is shared by CPU and GPU:
//!
//! `signal = matrix * (code * scale + offset)`

use crate::math::{Rgb, M3};

#[derive(Clone, Debug, PartialEq)]
pub enum PixelData {
    /// Interleaved 4 channel float (RGBA).
    F32(Vec<f32>),
    /// Interleaved 4 channel 16 bit codes: RGBA, or Y Cb Cr A for YUV sources.
    U16(Vec<u16>),
}

/// YUV to RGB matrix coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YuvMatrix {
    Bt601,
    Bt709,
    Bt2020,
}

impl YuvMatrix {
    fn kr_kb(self) -> (f64, f64) {
        match self {
            YuvMatrix::Bt601 => (0.299, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.0722),
            YuvMatrix::Bt2020 => (0.2627, 0.0593),
        }
    }

    /// Matrix taking (Y, Cb, Cr) with Y in 0..1 and chroma in -0.5..0.5 to R'G'B'.
    pub fn to_rgb(self) -> M3 {
        let (kr, kb) = self.kr_kb();
        let kg = 1.0 - kr - kb;
        let r_cr = 2.0 * (1.0 - kr);
        let b_cb = 2.0 * (1.0 - kb);
        let g_cb = -kb * b_cb / kg;
        let g_cr = -kr * r_cr / kg;
        crate::math::Mat3([[1.0, 0.0, r_cr], [1.0, g_cb, g_cr], [1.0, b_cb, 0.0]]).to_f32()
    }

    pub fn to_ycbcr(self) -> M3 {
        let (kr, kb) = self.kr_kb();
        let kg = 1.0 - kr - kb;
        crate::math::Mat3([[kr, kg, kb], [-0.5 * kr / (1.0 - kb), -0.5 * kg / (1.0 - kb), 0.5], [0.5, -0.5 * kg / (1.0 - kr), -0.5 * kb / (1.0 - kr)]]).to_f32()
    }
}

/// How code values become the legal-normalised RGB signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalDecode {
    pub scale: Rgb,
    pub offset: Rgb,
    pub matrix: M3,
}

impl SignalDecode {
    /// Float RGB that is already the signal (EXR, float TIFF).
    pub const FLOAT_RGB: SignalDecode = SignalDecode { scale: [1.0; 3], offset: [0.0; 3], matrix: M3::IDENTITY };

    /// Full range integer RGB with the given bit depth (PNG, TIFF).
    pub fn full_rgb(bits: u32) -> SignalDecode {
        let s = 1.0 / ((1u32 << bits) - 1) as f32;
        SignalDecode { scale: [s; 3], offset: [0.0; 3], matrix: M3::IDENTITY }
    }

    /// YUV codes of `bits` depth, legal (video) or full range.
    pub fn yuv(bits: u32, matrix: YuvMatrix, limited: bool) -> SignalDecode {
        let (ys, yo, cs, co);
        if limited {
            let k = (1u32 << (bits - 8)) as f64;
            ys = 1.0 / (219.0 * k);
            yo = -16.0 * k * ys;
            cs = 1.0 / (224.0 * k);
            co = -128.0 * k * cs;
        } else {
            let max = ((1u32 << bits) - 1) as f64;
            ys = 1.0 / max;
            yo = 0.0;
            cs = 1.0 / max;
            co = -((1u32 << (bits - 1)) as f64) / max;
        }
        SignalDecode { scale: [ys as f32, cs as f32, cs as f32], offset: [yo as f32, co as f32, co as f32], matrix: matrix.to_rgb() }
    }

    /// YUV codes of `bits` depth stored left aligned in 16 bits (`code << (16 - bits)`).
    pub fn yuv16(bits: u32, matrix: YuvMatrix, limited: bool) -> SignalDecode {
        let mut d = SignalDecode::yuv(bits, matrix, limited);
        let k = 1.0 / (1u32 << (16 - bits)) as f32;
        for s in &mut d.scale {
            *s *= k;
        }
        d
    }

    #[inline]
    pub fn apply(&self, code: Rgb) -> Rgb {
        self.matrix.apply([code[0] * self.scale[0] + self.offset[0], code[1] * self.scale[1] + self.offset[1], code[2] * self.scale[2] + self.offset[2]])
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub data: PixelData,
    pub decode: SignalDecode,
}

impl Frame {
    /// Box filter by an integer factor, for interactive previews of large
    /// stills. Averages code values (exact for the linear decode stage) into
    /// float storage that keeps the source's decode; edge pixels that do not
    /// fill a whole box are dropped.
    pub fn downscale(&self, factor: u32) -> Frame {
        assert!(factor >= 1);
        let (w, h) = ((self.width / factor).max(1), (self.height / factor).max(1));
        let k = factor.min(self.width).min(self.height) as usize;
        let mut data = vec![0.0f32; (w * h * 4) as usize];
        let n = (k * k) as f32;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut acc = [0.0f32; 4];
                for dy in 0..k {
                    for dx in 0..k {
                        let i = ((y * k + dy) * self.width as usize + x * k + dx) * 4;
                        for (c, a) in acc.iter_mut().enumerate() {
                            *a += match &self.data {
                                PixelData::F32(d) => d[i + c],
                                PixelData::U16(d) => d[i + c] as f32,
                            };
                        }
                    }
                }
                let o = (y * w as usize + x) * 4;
                for c in 0..4 {
                    data[o + c] = acc[c] / n;
                }
            }
        }
        Frame { width: w, height: h, data: PixelData::F32(data), decode: self.decode }
    }

    /// The frame turned clockwise by `turns` quarter turns.
    pub fn rotated(self, turns: u8) -> Frame {
        fn turn<T: Copy>(src: &[T], w: usize, h: usize, turns: u8) -> Vec<T> {
            let mut out = Vec::with_capacity(src.len());
            let (ow, oh) = if turns % 2 == 1 { (h, w) } else { (w, h) };
            for y in 0..oh {
                for x in 0..ow {
                    // Source pixel shown at (x, y) of the turned picture.
                    let (sx, sy) = match turns % 4 {
                        1 => (y, h - 1 - x),
                        2 => (w - 1 - x, h - 1 - y),
                        3 => (w - 1 - y, x),
                        _ => (x, y),
                    };
                    let i = (sy * w + sx) * 4;
                    out.extend_from_slice(&src[i..i + 4]);
                }
            }
            out
        }
        if turns.is_multiple_of(4) {
            return self;
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let data = match &self.data {
            PixelData::F32(d) => PixelData::F32(turn(d, w, h, turns)),
            PixelData::U16(d) => PixelData::U16(turn(d, w, h, turns)),
        };
        let (width, height) = if turns % 2 == 1 { (self.height, self.width) } else { (self.width, self.height) };
        Frame { width, height, data, decode: self.decode }
    }

    pub fn from_rgba_f32(width: u32, height: u32, data: Vec<f32>) -> Frame {
        assert_eq!(data.len(), (width * height * 4) as usize);
        Frame { width, height, data: PixelData::F32(data), decode: SignalDecode::FLOAT_RGB }
    }

    /// Raw code values at a pixel, as float.
    #[inline]
    pub fn code_at(&self, x: u32, y: u32) -> Rgb {
        let i = ((y * self.width + x) * 4) as usize;
        match &self.data {
            PixelData::F32(d) => [d[i], d[i + 1], d[i + 2]],
            PixelData::U16(d) => [d[i] as f32, d[i + 1] as f32, d[i + 2] as f32],
        }
    }

    /// Legal-normalised RGB signal at a pixel (CPU reference of the GPU load stage).
    #[inline]
    pub fn signal_at(&self, x: u32, y: u32) -> Rgb {
        self.decode.apply(self.code_at(x, y))
    }

    pub fn byte_size(&self) -> usize {
        match &self.data {
            PixelData::F32(d) => d.len() * 4,
            PixelData::U16(d) => d.len() * 2,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn quarter_turns_match_a_player() {
        // 3 x 2, each pixel's red holding its index.
        let f = Frame::from_rgba_f32(3, 2, (0..6).flat_map(|i| [i as f32, 0.0, 0.0, 1.0]).collect());
        let red = |f: &Frame| (0..f.height).map(|y| (0..f.width).map(|x| f.code_at(x, y)[0] as u8).collect::<Vec<_>>()).collect::<Vec<_>>();
        // 0 1 2      clockwise:  3 0
        // 3 4 5                  4 1
        //                        5 2
        assert_eq!(red(&f.clone().rotated(1)), vec![vec![3, 0], vec![4, 1], vec![5, 2]]);
        assert_eq!(red(&f.clone().rotated(2)), vec![vec![5, 4, 3], vec![2, 1, 0]]);
        assert_eq!(red(&f.clone().rotated(3)), vec![vec![2, 5], vec![1, 4], vec![0, 3]]);
        assert_eq!(red(&f.clone().rotated(4)), red(&f));
    }

    use super::*;

    #[test]
    fn limited_10bit_yuv_black_and_white() {
        let d = SignalDecode::yuv(10, YuvMatrix::Bt709, true);
        let black = d.apply([64.0, 512.0, 512.0]);
        let white = d.apply([940.0, 512.0, 512.0]);
        for c in 0..3 {
            assert!(black[c].abs() < 1e-6);
            assert!((white[c] - 1.0).abs() < 1e-6);
        }
        // Super white survives (no clipping).
        assert!(d.apply([1019.0, 512.0, 512.0])[0] > 1.08);
    }

    #[test]
    fn yuv_matrices_invert() {
        for m in [YuvMatrix::Bt601, YuvMatrix::Bt709, YuvMatrix::Bt2020] {
            let rgb = [0.8, 0.3, 0.1];
            let back = m.to_rgb().apply(m.to_ycbcr().apply(rgb));
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn full_range_8bit() {
        let d = SignalDecode::yuv(8, YuvMatrix::Bt709, false);
        let w = d.apply([255.0, 128.0, 128.0]);
        assert!((w[0] - 1.0).abs() < 1e-6 && (w[1] - 1.0).abs() < 0.005);
        let rgb = SignalDecode::full_rgb(16).apply([65535.0, 0.0, 32767.5]);
        assert!((rgb[0] - 1.0).abs() < 1e-6 && (rgb[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn downscale_averages_code_values_and_keeps_decode() {
        let (w, h) = (6u32, 4u32);
        let data: Vec<u16> = (0..w * h).flat_map(|i| [(i * 10) as u16, 100, 255, 255]).collect();
        let f = Frame { width: w, height: h, data: PixelData::U16(data), decode: SignalDecode::full_rgb(8) };
        let d = f.downscale(2);
        assert_eq!((d.width, d.height), (3, 2));
        assert_eq!(d.decode, f.decode);
        // Box (1,1) covers source pixels (2,2),(3,2),(2,3),(3,3): codes 140,150,200,210.
        let s = d.signal_at(1, 1);
        assert!((s[0] - 175.0 / 255.0).abs() < 1e-6, "{s:?}");
        assert!((s[1] - 100.0 / 255.0).abs() < 1e-6);
        assert_eq!(f.downscale(1).signal_at(5, 3), f.signal_at(5, 3));
    }
}
