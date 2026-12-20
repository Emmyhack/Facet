//! Video decoding with FFmpeg.

use crate::convert::{pack_yuv, Plane};
use crate::{init, IoError, MediaInfo};
use facet_core::frame::{Frame, PixelData, SignalDecode, YuvMatrix};
use ff::format::Pixel;
use ffmpeg_next as ff;
use std::path::Path;

/// Planar YUV layouts decoded natively: (bits, log2 chroma w, log2 chroma h, full range by format).
fn yuv_layout(p: Pixel) -> Option<(u32, u32, u32, bool)> {
    use Pixel::*;
    Some(match p {
        YUV420P => (8, 1, 1, false),
        YUVJ420P => (8, 1, 1, true),
        YUV422P => (8, 1, 0, false),
        YUVJ422P => (8, 1, 0, true),
        YUV444P => (8, 0, 0, false),
        YUVJ444P => (8, 0, 0, true),
        YUV420P10LE => (10, 1, 1, false),
        YUV422P10LE => (10, 1, 0, false),
        YUV444P10LE | YUVA444P10LE => (10, 0, 0, false),
        YUVA422P10LE => (10, 1, 0, false),
        YUV420P12LE => (12, 1, 1, false),
        YUV422P12LE => (12, 1, 0, false),
        YUV444P12LE | YUVA444P12LE => (12, 0, 0, false),
        YUV420P16LE => (16, 1, 1, false),
        YUV422P16LE => (16, 1, 0, false),
        YUV444P16LE => (16, 0, 0, false),
        _ => return Option::None,
    })
}

pub struct VideoDecoder {
    input: ff::format::context::Input,
    decoder: ff::decoder::Video,
    stream_index: usize,
    time_base: f64,
    start_pts: i64,
    info: MediaInfo,
    scaler: Option<ff::software::scaling::Context>,
    /// Clockwise quarter turns that make frames upright (phones record
    /// portrait video as landscape frames plus a display matrix).
    turns: u8,
    /// Index of the next frame `next_frame` will return, if known.
    position: Option<u64>,
    eof_sent: bool,
}

impl VideoDecoder {
    pub fn open(path: &Path) -> Result<VideoDecoder, IoError> {
        init();
        let input = ff::format::input(path)?;
        let stream = input.streams().best(ff::media::Type::Video).ok_or_else(|| IoError::Other("no video stream".into()))?;
        let stream_index = stream.index();
        let turns = display_turns(&stream.parameters());
        let mut ctx = ff::codec::context::Context::from_parameters(stream.parameters())?;
        ctx.set_threading(ff::codec::threading::Config { kind: ff::codec::threading::Type::Frame, count: 0 });
        let decoder = ctx.decoder().video()?;
        let tb = stream.time_base();
        let rate = if stream.avg_frame_rate().numerator() > 0 { stream.avg_frame_rate() } else { stream.rate() };
        let (fps_num, fps_den) = (rate.numerator().max(1) as u32, rate.denominator().max(1) as u32);
        let time_base = tb.numerator() as f64 / tb.denominator().max(1) as f64;
        let mut frame_count = stream.frames().max(0) as u64;
        if frame_count == 0 {
            let dur = if stream.duration() > 0 { stream.duration() as f64 * time_base } else { input.duration() as f64 / 1e6 };
            frame_count = (dur * fps_num as f64 / fps_den as f64).round().max(0.0) as u64;
        }
        let start_pts = if stream.start_time() == i64::MIN { 0 } else { stream.start_time() };
        let (width, height) = if turns % 2 == 1 { (decoder.height(), decoder.width()) } else { (decoder.width(), decoder.height()) };
        let info = MediaInfo {
            width,
            height,
            fps_num,
            fps_den,
            frame_count,
            codec: decoder.codec().map(|c| c.name().to_string()).unwrap_or_default(),
            pixel_format: format!("{:?}", decoder.format()),
            is_still: false,
            hdr: match decoder.color_transfer_characteristic() {
                ff::color::TransferCharacteristic::SMPTE2084 => Some(crate::HdrTransfer::Pq),
                ff::color::TransferCharacteristic::ARIB_STD_B67 => Some(crate::HdrTransfer::Hlg),
                _ => None,
            },
        };
        Ok(VideoDecoder { input, decoder, stream_index, time_base, start_pts, info, scaler: None, turns, position: Some(0), eof_sent: false })
    }

    pub fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn pts_to_index(&self, pts: i64) -> u64 {
        let secs = (pts - self.start_pts) as f64 * self.time_base;
        (secs * self.info.fps_num as f64 / self.info.fps_den as f64).round().max(0.0) as u64
    }

    /// Decode the next frame in presentation order. Returns (index, frame).
    pub fn next_frame(&mut self) -> Result<Option<(u64, Frame)>, IoError> {
        let mut decoded = ff::frame::Video::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    let index = match decoded.timestamp().or(decoded.pts()) {
                        Some(pts) => self.pts_to_index(pts),
                        None => self.position.unwrap_or(0),
                    };
                    self.position = Some(index + 1);
                    let frame = self.convert(&decoded)?.rotated(self.turns);
                    return Ok(Some((index, frame)));
                }
                Err(ff::Error::Eof) => return Ok(None),
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => {}
                Err(e) => return Err(e.into()),
            }
            if self.eof_sent {
                return Ok(None);
            }
            let mut packet = ff::Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) => {
                    if packet.stream() == self.stream_index {
                        self.decoder.send_packet(&packet)?;
                    }
                }
                Err(ff::Error::Eof) => {
                    self.decoder.send_eof()?;
                    self.eof_sent = true;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Position the decoder so the next frames decoded lead to `index`.
    pub fn seek(&mut self, index: u64) -> Result<(), IoError> {
        let secs = index as f64 * self.info.fps_den as f64 / self.info.fps_num as f64;
        let start_us = (self.start_pts as f64 * self.time_base * 1e6) as i64;
        let ts = start_us + (secs * 1e6) as i64;
        self.input.seek(ts, ..ts + 1)?;
        self.decoder.flush();
        self.eof_sent = false;
        self.position = None;
        Ok(())
    }

    /// Decode exactly frame `index` (seeking when it is not the next frame).
    pub fn frame_at(&mut self, index: u64) -> Result<Frame, IoError> {
        if self.position != Some(index) {
            self.seek(index)?;
        }
        let mut last = None;
        while let Some((i, f)) = self.next_frame()? {
            if i >= index {
                // TODO(v0.2): streams with broken timestamps may land past the target.
                return Ok(f);
            }
            last = Some(f);
        }
        last.ok_or_else(|| IoError::Other(format!("frame {index} not found")))
    }

    fn convert(&mut self, f: &ff::frame::Video) -> Result<Frame, IoError> {
        let (w, h) = (f.width(), f.height());
        if let Some((bits, sx, sy, full_fmt)) = yuv_layout(f.format()) {
            let matrix = match f.color_space() {
                ff::color::Space::BT709 => YuvMatrix::Bt709,
                ff::color::Space::BT470BG | ff::color::Space::SMPTE170M => YuvMatrix::Bt601,
                ff::color::Space::BT2020NCL | ff::color::Space::BT2020CL => YuvMatrix::Bt2020,
                _ if h >= 720 => YuvMatrix::Bt709,
                _ => YuvMatrix::Bt601,
            };
            let full = full_fmt || f.color_range() == ff::color::Range::JPEG;
            let plane = |i| Plane { data: f.data(i), stride: f.stride(i) };
            let data = pack_yuv(w as usize, h as usize, bits, sx, sy, plane(0), plane(1), plane(2));
            return Ok(Frame { width: w, height: h, data: PixelData::U16(data), decode: SignalDecode::yuv16(bits, matrix, !full) });
        }
        // TODO(v0.2): native paths for RGB/packed formats; swscale clips to [0, 1].
        let scaler = match &mut self.scaler {
            Some(s) => s,
            None => self.scaler.insert(ff::software::scaling::Context::get(f.format(), w, h, Pixel::RGBA64LE, w, h, ff::software::scaling::Flags::BICUBIC)?),
        };
        let mut rgb = ff::frame::Video::empty();
        scaler.run(f, &mut rgb)?;
        let stride = rgb.stride(0);
        let src = rgb.data(0);
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h as usize {
            let line = &src[row * stride..row * stride + w as usize * 8];
            data.extend(line.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
        }
        Ok(Frame { width: w, height: h, data: PixelData::U16(data), decode: SignalDecode::full_rgb(16) })
    }
}

/// Clockwise quarter turns a stream's display matrix asks for (0 without
/// one). Players honour it, so Facet shows the picture as they do.
fn display_turns(par: &ff::codec::Parameters) -> u8 {
    // SAFETY: `par` wraps the stream's live AVCodecParameters; its coded side
    // data array has nb_coded_side_data entries, and a display matrix entry
    // holds nine i32s when its size says so (checked).
    let degrees = unsafe {
        let p = &*par.as_ptr();
        let sd = ff::ffi::av_packet_side_data_get(p.coded_side_data, p.nb_coded_side_data, ff::ffi::AVPacketSideDataType::AV_PKT_DATA_DISPLAYMATRIX);
        if sd.is_null() || (*sd).size < 9 * std::mem::size_of::<i32>() {
            return 0;
        }
        ff::ffi::av_display_rotation_get((*sd).data as *const i32)
    };
    if !degrees.is_finite() {
        return 0;
    }
    // FFmpeg's angle is counterclockwise.
    ((-degrees / 90.0).round() as i64).rem_euclid(4) as u8
}

/// Probe a media file (video or still) without decoding frames.
pub fn probe(path: &Path) -> Result<MediaInfo, IoError> {
    if crate::is_still(path) {
        return Ok(crate::still_media_info(&facet_image::probe(path)?));
    }
    Ok(VideoDecoder::open(path)?.info().clone())
}
