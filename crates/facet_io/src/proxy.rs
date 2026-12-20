//! Proxies: smaller stand ins for playback. The transcode stays in Y'CbCr
//! (FFmpeg's scaler, never through RGB), keeps the source's matrix and range
//! tags and its frame numbering, so a proxy frame decodes to the same signal
//! as the source frame, downscaled. Grading never reads proxies at export.

use crate::{init, IoError};
use ff::format::Pixel;
use ffmpeg_next as ff;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Proxy size for a source: 1/divisor, even dimensions.
pub fn proxy_size(width: u32, height: u32, divisor: u32) -> (u32, u32) {
    let d = divisor.max(1);
    (((width / d) & !1).max(2), ((height / d) & !1).max(2))
}

fn is_rgb(p: Pixel) -> bool {
    use Pixel::*;
    matches!(
        p,
        RGB24
            | BGR24
            | RGBA
            | BGRA
            | ARGB
            | ABGR
            | RGB48LE
            | RGB48BE
            | RGBA64LE
            | RGBA64BE
            | GBRP
            | GBRP10LE
            | GBRP12LE
            | GBRP16LE
            | GBRAP
            | GBRAP10LE
            | GBRAP12LE
            | GBRAP16LE
            | GBRPF32LE
            | GBRAPF32LE
    )
}

/// Write a ProRes 422 Proxy of `source` at 1/`divisor` size. `done` counts
/// frames; `cancel` stops early (the partial file is removed).
pub fn make_proxy(source: &Path, output: &Path, divisor: u32, done: &AtomicU64, cancel: &AtomicBool) -> Result<(), IoError> {
    let r = transcode(source, output, divisor, done, cancel);
    if r.is_err() {
        let _ = std::fs::remove_file(output);
    }
    r
}

fn transcode(source: &Path, output: &Path, divisor: u32, done: &AtomicU64, cancel: &AtomicBool) -> Result<(), IoError> {
    init();
    let mut input = ff::format::input(source)?;
    let stream = input.streams().best(ff::media::Type::Video).ok_or_else(|| IoError::Other("no video stream".into()))?;
    let stream_index = stream.index();
    let in_tb = stream.time_base();
    let start_pts = if stream.start_time() == i64::MIN { 0 } else { stream.start_time() };
    let rate = if stream.avg_frame_rate().numerator() > 0 { stream.avg_frame_rate() } else { stream.rate() };
    let (fps_num, fps_den) = (rate.numerator().max(1), rate.denominator().max(1));
    let mut ctx = ff::codec::context::Context::from_parameters(stream.parameters())?;
    ctx.set_threading(ff::codec::threading::Config { kind: ff::codec::threading::Type::Frame, count: 0, ..Default::default() });
    let mut decoder = ctx.decoder().video()?;
    let (w, h) = proxy_size(decoder.width(), decoder.height(), divisor);

    let mut out = ff::format::output(output)?;
    let global_header = out.format().flags().contains(ff::format::Flags::GLOBAL_HEADER);
    let codec = ff::encoder::find_by_name("prores_ks").ok_or_else(|| IoError::Other("encoder prores_ks not available in this FFmpeg build".into()))?;
    let ost_index = out.add_stream(codec)?.index();
    let enc_tb = ff::Rational(fps_den, fps_num);
    let mut encoder: Option<ff::encoder::Video> = None;
    let mut scaler: Option<ff::software::scaling::Context> = None;
    let mut tags = (ff::color::Space::BT709, ff::color::Range::MPEG);

    let write = |frame: Option<&ff::frame::Video>, encoder: &mut ff::encoder::Video, out: &mut ff::format::context::Output| -> Result<(), IoError> {
        match frame {
            Some(f) => encoder.send_frame(f)?,
            None => encoder.send_eof()?,
        }
        let ost_tb = out.stream(ost_index).map(|s| s.time_base()).unwrap_or(enc_tb);
        let mut packet = ff::Packet::empty();
        while encoder.receive_packet(&mut packet).is_ok() {
            packet.set_stream(ost_index);
            // One frame each: without a duration MP4's edit list drops the last frame.
            packet.set_duration(1);
            packet.rescale_ts(enc_tb, ost_tb);
            packet.write_interleaved(out)?;
        }
        Ok(())
    };

    let mut decoded = ff::frame::Video::empty();
    let mut eof = false;
    let mut last_index: Option<i64> = None;
    let mut count = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(IoError::Other("cancelled".into()));
        }
        match decoder.receive_frame(&mut decoded) {
            Ok(()) => {
                if encoder.is_none() {
                    // The first frame fixes the tags: the source's own, or what
                    // Facet's decoder would assume for the source size.
                    let space = match decoded.color_space() {
                        ff::color::Space::Unspecified if is_rgb(decoded.format()) => ff::color::Space::SMPTE170M, // swscale's default coefficients
                        ff::color::Space::Unspecified if decoded.height() >= 720 => ff::color::Space::BT709,
                        ff::color::Space::Unspecified => ff::color::Space::SMPTE170M,
                        s => s,
                    };
                    let full = decoded.color_range() == ff::color::Range::JPEG && !matches!(decoded.format(), Pixel::YUVJ420P | Pixel::YUVJ422P | Pixel::YUVJ444P);
                    let range = if full { ff::color::Range::JPEG } else { ff::color::Range::MPEG };
                    tags = (space, range);
                    let mut enc = ff::codec::context::Context::new_with_codec(codec).encoder().video()?;
                    enc.set_width(w);
                    enc.set_height(h);
                    enc.set_format(Pixel::YUV422P10LE);
                    enc.set_time_base(enc_tb);
                    enc.set_frame_rate(Some(ff::Rational(fps_num, fps_den)));
                    enc.set_colorspace(space);
                    enc.set_color_range(range);
                    enc.set_color_primaries(decoded.color_primaries());
                    enc.set_color_transfer_characteristic(decoded.color_transfer_characteristic());
                    if global_header {
                        enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
                    }
                    let mut dict = ff::Dictionary::new();
                    dict.set("profile", "0");
                    dict.set("vendor", "apl0");
                    let e = enc.open_with(dict)?;
                    out.stream_mut(ost_index).expect("stream").set_parameters(&e);
                    out.write_header()?;
                    encoder = Some(e);
                    scaler = Some(ff::software::scaling::Context::get(decoded.format(), decoded.width(), decoded.height(), Pixel::YUV422P10LE, w, h, ff::software::scaling::Flags::AREA)?);
                }
                let mut small = ff::frame::Video::empty();
                scaler.as_mut().unwrap().run(&decoded, &mut small)?;
                small.set_color_space(tags.0);
                small.set_color_range(tags.1);
                // Frame numbers as Facet's decoder counts them (gaps kept).
                let pts = decoded.timestamp().or(decoded.pts()).map(|p| {
                    let secs = (p - start_pts) as f64 * in_tb.numerator() as f64 / in_tb.denominator().max(1) as f64;
                    (secs * fps_num as f64 / fps_den as f64).round().max(0.0) as i64
                });
                let index = match (pts, last_index) {
                    (Some(p), Some(l)) if p <= l => l + 1,
                    (Some(p), _) => p,
                    (None, l) => l.map(|l| l + 1).unwrap_or(0),
                };
                last_index = Some(index);
                small.set_pts(Some(index));
                write(Some(&small), encoder.as_mut().unwrap(), &mut out)?;
                count += 1;
                done.store(count, Ordering::Relaxed);
                continue;
            }
            Err(ff::Error::Eof) => break,
            Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => {}
            Err(e) => return Err(e.into()),
        }
        if eof {
            break;
        }
        let mut packet = ff::Packet::empty();
        match packet.read(&mut input) {
            Ok(()) => {
                if packet.stream() == stream_index {
                    decoder.send_packet(&packet)?;
                }
            }
            Err(ff::Error::Eof) => {
                decoder.send_eof()?;
                eof = true;
            }
            Err(e) => return Err(e.into()),
        }
    }
    let Some(mut enc) = encoder else { return Err(IoError::Other("no frames decoded".into())) };
    write(None, &mut enc, &mut out)?;
    out.write_trailer()?;
    Ok(())
}
