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
        crate::math::Mat3([
            [kr, kg, kb],
            [-0.5 * kr / (1.0 - kb), -0.5 * kg / (1.0 - kb), 0.5],
            [0.5, -0.5 * kg / (1.0 - kr), -0.5 * kb / (1.0 - kr)],
        ])
        .to_f32()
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
        SignalDecode {
            scale: [ys as f32, cs as f32, cs as f32],
            offset: [yo as f32, co as f32, co as f32],
            matrix: matrix.to_rgb(),
        }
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
        self.matrix.apply([
            code[0] * self.scale[0] + self.offset[0],
            code[1] * self.scale[1] + self.offset[1],
            code[2] * self.scale[2] + self.offset[2],
        ])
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
}
