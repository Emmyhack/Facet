//! Encoding the graded output with FFmpeg. The output transform is already
//! baked into the pixels; this only converts display RGB to Y'CbCr and tags
//! the stream so players interpret it correctly.

use crate::convert::rgb_to_yuv_planes;
use crate::{init, IoError};
use facet_core::frame::YuvMatrix;
use ffmpeg_next as ff;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportCodec {
    ProRes422Hq,
    H264,
    H265,
}

impl ExportCodec {
    pub const ALL: [ExportCodec; 3] = [ExportCodec::ProRes422Hq, ExportCodec::H264, ExportCodec::H265];

    pub fn label(self) -> &'static str {
        match self {
            ExportCodec::ProRes422Hq => "ProRes 422 HQ (10 bit 4:2:2)",
            ExportCodec::H264 => "H.264 (8 bit 4:2:0)",
            ExportCodec::H265 => "H.265 (10 bit 4:2:0)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportCodec::ProRes422Hq => "mov",
            ExportCodec::H264 | ExportCodec::H265 => "mp4",
        }
    }

    /// (bits, log2 chroma w, log2 chroma h, pixel format)
    fn layout(self) -> (u32, u32, u32, ff::format::Pixel) {
        match self {
            ExportCodec::ProRes422Hq => (10, 1, 0, ff::format::Pixel::YUV422P10LE),
            ExportCodec::H264 => (8, 1, 1, ff::format::Pixel::YUV420P),
            ExportCodec::H265 => (10, 1, 1, ff::format::Pixel::YUV420P10LE),
        }
    }
}

/// Transfer characteristic written into the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputTag {
    Rec709,
    Srgb,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportSettings {
    pub codec: ExportCodec,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub tag: OutputTag,
}

pub struct VideoEncoder {
    output: ff::format::context::Output,
    encoder: ff::encoder::Video,
    stream_index: usize,
    encoder_tb: ff::Rational,
    settings: ExportSettings,
    frames: i64,
}

impl VideoEncoder {
    pub fn create(path: &Path, settings: ExportSettings) -> Result<VideoEncoder, IoError> {
        init();
        let (_, _, _, pix) = settings.codec.layout();
        let mut output = ff::format::output(path)?;
        let global_header = output.format().flags().contains(ff::format::Flags::GLOBAL_HEADER);
        let (name, opts): (&str, &[(&str, &str)]) = match settings.codec {
            ExportCodec::ProRes422Hq => ("prores_ks", &[("profile", "3"), ("vendor", "apl0")]),
            ExportCodec::H264 => ("libx264", &[("crf", "14"), ("preset", "medium")]),
            ExportCodec::H265 => ("libx265", &[("crf", "16"), ("preset", "medium"), ("x265-params", "log-level=error")]),
        };
        let codec = ff::encoder::find_by_name(name).ok_or_else(|| IoError::Other(format!("encoder {name} not available in this FFmpeg build")))?;
        let mut stream = output.add_stream(codec)?;
        let stream_index = stream.index();
        let mut enc = ff::codec::context::Context::new_with_codec(codec).encoder().video()?;
        let tb = ff::Rational(settings.fps_den as i32, settings.fps_num as i32);
        enc.set_width(settings.width);
        enc.set_height(settings.height);
        enc.set_format(pix);
        enc.set_time_base(tb);
        enc.set_frame_rate(Some(ff::Rational(settings.fps_num as i32, settings.fps_den as i32)));
        enc.set_colorspace(ff::color::Space::BT709);
        enc.set_color_range(ff::color::Range::MPEG);
        enc.set_color_primaries(ff::color::Primaries::BT709);
        enc.set_color_transfer_characteristic(match settings.tag {
            OutputTag::Rec709 => ff::color::TransferCharacteristic::BT709,
            OutputTag::Srgb => ff::color::TransferCharacteristic::IEC61966_2_1,
        });
        if global_header {
            enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
        }
        if settings.codec == ExportCodec::H265 {
            // 'hvc1' so Apple players accept the file.
            unsafe { (*enc.as_mut_ptr()).codec_tag = u32::from_le_bytes(*b"hvc1") };
        }
        let mut dict = ff::Dictionary::new();
        for (k, v) in opts {
            dict.set(k, v);
        }
        let encoder = enc.open_with(dict)?;
        stream.set_parameters(&encoder);
        output.write_header()?;
        Ok(VideoEncoder { output, encoder, stream_index, encoder_tb: tb, settings, frames: 0 })
    }

    /// Encode one frame of display RGB(A) f32, `width * height * 4` values.
    pub fn write(&mut self, rgba: &[f32]) -> Result<(), IoError> {
        let s = &self.settings;
        let (bits, sx, sy, pix) = s.codec.layout();
        let (w, h) = (s.width as usize, s.height as usize);
        if rgba.len() != w * h * 4 {
            return Err(IoError::Other("frame size does not match export settings".into()));
        }
        let planes = rgb_to_yuv_planes(w, h, rgba, bits, sx, sy, YuvMatrix::Bt709);
        let mut frame = ff::frame::Video::new(pix, s.width, s.height);
        frame.set_color_space(ff::color::Space::BT709);
        frame.set_color_range(ff::color::Range::MPEG);
        let wide = bits > 8;
        for (i, (src, pw, ph)) in [(&planes.y, w, h), (&planes.u, planes.chroma_width, planes.chroma_height), (&planes.v, planes.chroma_width, planes.chroma_height)]
            .into_iter()
            .enumerate()
        {
            let stride = frame.stride(i);
            let dst = frame.data_mut(i);
            for row in 0..ph {
                let line = &src[row * pw..(row + 1) * pw];
                let out = &mut dst[row * stride..];
                if wide {
                    for (x, v) in line.iter().enumerate() {
                        out[x * 2..x * 2 + 2].copy_from_slice(&v.to_le_bytes());
                    }
                } else {
                    for (x, v) in line.iter().enumerate() {
                        out[x] = *v as u8;
                    }
                }
            }
        }
        frame.set_pts(Some(self.frames));
        self.frames += 1;
        self.encoder.send_frame(&frame)?;
        self.drain()
    }

    fn drain(&mut self) -> Result<(), IoError> {
        let mut packet = ff::Packet::empty();
        let ost_tb = self.output.stream(self.stream_index).map(|s| s.time_base()).unwrap_or(self.encoder_tb);
        while self.encoder.receive_packet(&mut packet).is_ok() {
            packet.set_stream(self.stream_index);
            // One frame each: without a duration MP4's edit list drops the last frame.
            packet.set_duration(1);
            packet.rescale_ts(self.encoder_tb, ost_tb);
            packet.write_interleaved(&mut self.output)?;
        }
        Ok(())
    }

    /// Flush the encoder and close the file.
    pub fn finish(mut self) -> Result<(), IoError> {
        self.encoder.send_eof()?;
        self.drain()?;
        self.output.write_trailer()?;
        Ok(())
    }
}
