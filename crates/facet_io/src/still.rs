//! Still images: PNG, TIFF, EXR (and JPEG for references).

use crate::IoError;
use facet_core::frame::{Frame, PixelData, SignalDecode};
use image::DynamicImage;
use std::path::Path;

pub fn load(path: &Path) -> Result<Frame, IoError> {
    let img = image::ImageReader::open(path).map_err(image::ImageError::IoError)?.with_guessed_format().map_err(image::ImageError::IoError)?.decode()?;
    let (w, h) = (img.width(), img.height());
    Ok(match img {
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => {
            let data = img.into_rgba32f().into_raw();
            Frame { width: w, height: h, data: PixelData::F32(data), decode: SignalDecode::FLOAT_RGB }
        }
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageLumaA8(_) | DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgba8(_) => {
            let data = img.into_rgba8().into_raw().into_iter().map(|v| v as u16).collect();
            Frame { width: w, height: h, data: PixelData::U16(data), decode: SignalDecode::full_rgb(8) }
        }
        other => {
            let data = other.into_rgba16().into_raw();
            Frame { width: w, height: h, data: PixelData::U16(data), decode: SignalDecode::full_rgb(16) }
        }
    })
}

/// True when the still holds float (scene linear) data.
pub fn is_float(frame: &Frame) -> bool {
    matches!(frame.data, PixelData::F32(_))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_8_and_16_bit_and_exr() {
        let dir = std::env::temp_dir().join(format!("facet_still_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p8 = dir.join("a.png");
        image::RgbImage::from_fn(4, 2, |x, _| image::Rgb([x as u8 * 60, 255, 0])).save(&p8).unwrap();
        let f = load(&p8).unwrap();
        assert_eq!((f.width, f.height), (4, 2));
        let s = f.signal_at(3, 1);
        assert!((s[0] - 180.0 / 255.0).abs() < 1e-6 && (s[1] - 1.0).abs() < 1e-6);

        let p16 = dir.join("b.png");
        image::ImageBuffer::<image::Rgb<u16>, _>::from_fn(2, 2, |_, _| image::Rgb([65535u16, 32768, 0])).save(&p16).unwrap();
        let s = load(&p16).unwrap().signal_at(0, 0);
        assert!((s[1] - 32768.0 / 65535.0).abs() < 1e-6);

        let pe = dir.join("c.exr");
        image::Rgb32FImage::from_fn(2, 2, |_, _| image::Rgb([4.5f32, 0.18, -0.01])).save(&pe).unwrap();
        let f = load(&pe).unwrap();
        assert!(is_float(&f));
        let s = f.signal_at(1, 1);
        assert_eq!(s, [4.5, 0.18, -0.01]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
