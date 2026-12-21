//! Encoding the graded output with FFmpeg. The output transform is already
//! baked into the pixels; this only converts display RGB to Y'CbCr and tags
//! the stream so players interpret it correctly.

use crate::convert::{rgb_to_yuv_planes, YuvPlanes};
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
    /// Bit depth, horizontal and vertical chroma subsampling (1: halved).
    pub fn yuv_layout(self) -> (u32, u32, u32) {
        let (bits, sx, sy, _) = self.layout();
        (bits, sx, sy)
    }

    fn layout(self) -> (u32, u32, u32, ff::format::Pixel) {
        match self {
            ExportCodec::ProRes422Hq => (10, 1, 0, ff::format::Pixel::YUV422P10LE),
            ExportCodec::H264 => (8, 1, 1, ff::format::Pixel::YUV420P),
            ExportCodec::H265 => (10, 1, 1, ff::format::Pixel::YUV420P10LE),
        }
    }
}

/// The colour encoding of the pixels, written into the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputTag {
    Rec709,
    Srgb,
    /// P3 D65 primaries, sRGB curve.
    DisplayP3,
    /// Rec.2020, ST 2084 PQ: HDR10.
    Pq,
    /// Rec.2020, BT.2100 HLG.
    Hlg,
}

impl OutputTag {
    pub fn is_hdr(self) -> bool {
        matches!(self, OutputTag::Pq | OutputTag::Hlg)
    }

    pub fn matrix(self) -> YuvMatrix {
        if self.is_hdr() {
            YuvMatrix::Bt2020
        } else {
            YuvMatrix::Bt709
        }
    }

    fn space(self) -> ff::color::Space {
        if self.is_hdr() {
            ff::color::Space::BT2020NCL
        } else {
            ff::color::Space::BT709
        }
    }

    fn primaries(self) -> ff::color::Primaries {
        match self {
            OutputTag::Rec709 | OutputTag::Srgb => ff::color::Primaries::BT709,
            OutputTag::DisplayP3 => ff::color::Primaries::SMPTE432,
            OutputTag::Pq | OutputTag::Hlg => ff::color::Primaries::BT2020,
        }
    }

    fn transfer(self) -> ff::color::TransferCharacteristic {
        match self {
            OutputTag::Rec709 => ff::color::TransferCharacteristic::BT709,
            OutputTag::Srgb | OutputTag::DisplayP3 => ff::color::TransferCharacteristic::IEC61966_2_1,
            OutputTag::Pq => ff::color::TransferCharacteristic::SMPTE2084,
            OutputTag::Hlg => ff::color::TransferCharacteristic::ARIB_STD_B67,
        }
    }
}

/// The mastering display declared in HDR10 files (SMPTE ST 2086): P3 D65
/// primaries, 1000 nit peak, 0.0001 nit black.
// TODO(v0.3): a project setting for the grading monitor actually used.
pub const MASTERING_PEAK_NITS: f64 = 1000.0;
const MASTERING_PRIMARIES: [(f64, f64); 3] = [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)];
const MASTERING_WHITE: (f64, f64) = (0.3127, 0.3290);
const MASTERING_MIN_NITS: f64 = 0.0001;

/// libavutil's AVMasteringDisplayMetadata.
#[repr(C)]
struct MasteringDisplay {
    primaries: [[ff::ffi::AVRational; 2]; 3],
    white: [ff::ffi::AVRational; 2],
    min_luminance: ff::ffi::AVRational,
    max_luminance: ff::ffi::AVRational,
    has_primaries: i32,
    has_luminance: i32,
}

/// libavutil's AVContentLightMetadata.
#[repr(C)]
struct ContentLight {
    max_cll: u32,
    max_fall: u32,
}

fn chroma(v: f64) -> ff::ffi::AVRational {
    ff::ffi::AVRational { num: (v * 50000.0).round() as i32, den: 50000 }
}

/// Add (or replace) one coded side data entry on stream parameters.
/// Sets (or replaces) one side data entry on a stream's parameters.
///
/// # Safety
/// `par` must be a valid AVCodecParameters, and `T` the C struct FFmpeg
/// stores for `kind` (#[repr(C)], plain data).
unsafe fn set_side_data<T>(par: *mut ff::ffi::AVCodecParameters, kind: ff::ffi::AVPacketSideDataType, value: T) {
    let par = &mut *par;
    let size = std::mem::size_of::<T>();
    for i in 0..par.nb_coded_side_data.max(0) as usize {
        let sd = &mut *par.coded_side_data.add(i);
        if sd.type_ == kind && sd.size == size {
            std::ptr::write_unaligned(sd.data as *mut T, value);
            return;
        }
    }
    let sd = ff::ffi::av_packet_side_data_new(&mut par.coded_side_data, &mut par.nb_coded_side_data, kind, size, 0);
    if !sd.is_null() {
        std::ptr::write_unaligned((*sd).data as *mut T, value);
    }
}

/// Brightest pixel and brightest frame average so far, in nits (CTA-861.3).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightLevels {
    pub max_cll: f32,
    pub max_fall: f32,
}

impl LightLevels {
    /// Fold in one frame of PQ encoded RGB(A).
    pub fn add_pq_frame(&mut self, rgba: &[f32]) {
        use facet_core::transfer::{pq_decode, REFERENCE_WHITE_NITS};
        let (mut sum, mut max) = (0.0f64, 0.0f32);
        for p in rgba.chunks_exact(4) {
            let m = p[0].max(p[1]).max(p[2]).clamp(0.0, 1.0);
            let nits = pq_decode(m) * REFERENCE_WHITE_NITS;
            sum += nits as f64;
            max = max.max(nits);
        }
        let n = (rgba.len() / 4).max(1) as f64;
        self.max_cll = self.max_cll.max(max);
        self.max_fall = self.max_fall.max((sum / n) as f32);
    }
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
    light: LightLevels,
}

impl VideoEncoder {
    pub fn create(path: &Path, settings: ExportSettings) -> Result<VideoEncoder, IoError> {
        init();
        let (bits, _, _, pix) = settings.codec.layout();
        if settings.tag.is_hdr() && bits < 10 {
            return Err(IoError::Other(format!("HDR needs a 10 bit codec; {} is 8 bit. Use ProRes or H.265.", settings.codec.label())));
        }
        let mut output = ff::format::output(path)?;
        let global_header = output.format().flags().contains(ff::format::Flags::GLOBAL_HEADER);
        let (name, opts): (&str, &[(&str, &str)]) = match settings.codec {
            ExportCodec::ProRes422Hq => ("prores_ks", &[("profile", "3"), ("vendor", "apl0")]),
            ExportCodec::H264 => ("libx264", &[("crf", "14"), ("preset", "medium")]),
            ExportCodec::H265 => ("libx265", &[("crf", "16"), ("preset", "medium")]),
        };
        let mut x265 = "log-level=error".to_string();
        if settings.tag == OutputTag::Pq {
            // HDR10 SEI: mastering display in 0.00002 units (G, B, R order) and
            // luminance in 0.0001 nit units. Content light level is measured
            // during the render and lands in the container at the end.
            let c = |v: f64| (v * 50000.0).round() as i64;
            let [r, g, b] = MASTERING_PRIMARIES;
            x265 += &format!(
                ":hdr10=1:repeat-headers=1:master-display=G({},{})B({},{})R({},{})WP({},{})L({},{})",
                c(g.0),
                c(g.1),
                c(b.0),
                c(b.1),
                c(r.0),
                c(r.1),
                c(MASTERING_WHITE.0),
                c(MASTERING_WHITE.1),
                (MASTERING_PEAK_NITS * 10000.0) as i64,
                (MASTERING_MIN_NITS * 10000.0) as i64
            );
        } else if settings.tag == OutputTag::Hlg {
            x265 += ":atc-sei=18:pic-struct=0";
        }
        let codec = ff::encoder::find_by_name(name).ok_or_else(|| IoError::Other(format!("encoder {name} not available in this FFmpeg build")))?;
        let mut stream = output.add_stream(codec)?;
        let stream_index = stream.index();
        let mut ctx = ff::codec::context::Context::new_with_codec(codec);
        // Every core, as the ffmpeg command line does: prores_ks is single
        // threaded by default and was most of an export's time.
        ctx.set_threading(ff::codec::threading::Config { kind: ff::codec::threading::Type::Frame, count: 0 });
        let mut enc = ctx.encoder().video()?;
        let tb = ff::Rational(settings.fps_den as i32, settings.fps_num as i32);
        enc.set_width(settings.width);
        enc.set_height(settings.height);
        enc.set_format(pix);
        enc.set_time_base(tb);
        enc.set_frame_rate(Some(ff::Rational(settings.fps_num as i32, settings.fps_den as i32)));
        enc.set_colorspace(settings.tag.space());
        enc.set_color_range(ff::color::Range::MPEG);
        enc.set_color_primaries(settings.tag.primaries());
        enc.set_color_transfer_characteristic(settings.tag.transfer());
        if global_header {
            enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
        }
        if settings.codec == ExportCodec::H265 {
            // 'hvc1' so Apple players accept the file.
            // SAFETY: `enc` owns a live AVCodecContext, not yet opened; setting
            // the tag before avcodec_open2 is what FFmpeg expects.
            unsafe { (*enc.as_mut_ptr()).codec_tag = u32::from_le_bytes(*b"hvc1") };
        }
        let mut dict = ff::Dictionary::new();
        for (k, v) in opts {
            dict.set(k, v);
        }
        if settings.codec == ExportCodec::H265 {
            dict.set("x265-params", &x265);
        }
        let encoder = enc.open_with(dict)?;
        stream.set_parameters(&encoder);
        if settings.tag == OutputTag::Pq {
            let md = MasteringDisplay {
                primaries: MASTERING_PRIMARIES.map(|(x, y)| [chroma(x), chroma(y)]),
                white: [chroma(MASTERING_WHITE.0), chroma(MASTERING_WHITE.1)],
                min_luminance: ff::ffi::AVRational { num: (MASTERING_MIN_NITS * 10000.0) as i32, den: 10000 },
                max_luminance: ff::ffi::AVRational { num: MASTERING_PEAK_NITS as i32, den: 1 },
                has_primaries: 1,
                has_luminance: 1,
            };
            // SAFETY: the stream belongs to `output`, which is alive; its codecpar
            // is valid; `md` is the C AVMasteringDisplayMetadata layout.
            unsafe { set_side_data((*stream.as_mut_ptr()).codecpar, ff::ffi::AVPacketSideDataType::AV_PKT_DATA_MASTERING_DISPLAY_METADATA, md) };
        }
        output.write_header()?;
        Ok(VideoEncoder { output, encoder, stream_index, encoder_tb: tb, settings, frames: 0, light: LightLevels::default() })
    }

    /// Encode one frame of display RGB(A) f32, `width * height * 4` values.
    pub fn write(&mut self, rgba: &[f32]) -> Result<(), IoError> {
        let s = &self.settings;
        let (bits, sx, sy, _) = s.codec.layout();
        let (w, h) = (s.width as usize, s.height as usize);
        if rgba.len() != w * h * 4 {
            return Err(IoError::Other("frame size does not match export settings".into()));
        }
        if s.tag == OutputTag::Pq {
            self.light.add_pq_frame(rgba);
        }
        let planes = rgb_to_yuv_planes(w, h, rgba, bits, sx, sy, s.tag.matrix());
        self.write_planes(&planes)
    }

    /// Encode one frame already converted to the codec's Y'CbCr planes
    /// (limited range, `codec.yuv_layout()`, the tag's matrix). PQ light
    /// levels are measured only by `write`.
    pub fn write_planes(&mut self, planes: &YuvPlanes) -> Result<(), IoError> {
        let s = &self.settings;
        let (bits, sx, sy, pix) = s.codec.layout();
        let (w, h) = (s.width as usize, s.height as usize);
        let (cw, ch) = ((w + sx as usize) >> sx, (h + sy as usize) >> sy);
        if planes.y.len() != w * h || planes.u.len() != cw * ch || planes.v.len() != cw * ch || (planes.chroma_width, planes.chroma_height) != (cw, ch) {
            return Err(IoError::Other("planes do not match export settings".into()));
        }
        let mut frame = ff::frame::Video::new(pix, s.width, s.height);
        frame.set_color_space(s.tag.space());
        frame.set_color_primaries(s.tag.primaries());
        frame.set_color_transfer_characteristic(s.tag.transfer());
        frame.set_color_range(ff::color::Range::MPEG);
        let wide = bits > 8;
        for (i, (src, pw, ph)) in [(&planes.y, w, h), (&planes.u, planes.chroma_width, planes.chroma_height), (&planes.v, planes.chroma_width, planes.chroma_height)].into_iter().enumerate() {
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

    /// Content light levels measured so far (PQ exports only).
    pub fn light_levels(&self) -> LightLevels {
        self.light
    }

    /// Flush the encoder and close the file.
    pub fn finish(mut self) -> Result<(), IoError> {
        self.encoder.send_eof()?;
        self.drain()?;
        if self.settings.tag == OutputTag::Pq {
            // MOV and MP4 write their header boxes (clli) with the trailer.
            let cl = ContentLight { max_cll: self.light.max_cll.round() as u32, max_fall: self.light.max_fall.round() as u32 };
            if let Some(mut st) = self.output.stream_mut(self.stream_index) {
                // SAFETY: a live stream of `output`; `cl` is the C
                // AVContentLightMetadata layout.
                unsafe { set_side_data((*st.as_mut_ptr()).codecpar, ff::ffi::AVPacketSideDataType::AV_PKT_DATA_CONTENT_LIGHT_LEVEL, cl) };
            }
        }
        self.output.write_trailer()?;
        Ok(())
    }
}
