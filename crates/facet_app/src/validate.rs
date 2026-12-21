//! Real-world validation: every file in a folder goes through what the app
//! does with it (probe, the input transform guessed on import, a GPU
//! export), and the result is checked against an independent decoder.
//!
//! ```sh
//! FACET_VALIDATE=/path/to/media cargo test --release -p facet_app validate -- --ignored --nocapture
//! ```
//!
//! For each file the report has the guessed input transform, the export time
//! and a colour difference (mean deltaE 2000) against a reference decode of
//! the source:
//! - video: ffmpeg decodes the source and the export, at the first and last
//!   exported frame (a wrong frame shows up as a large difference);
//! - stills: macOS `sips` converts the source and the export to sRGB with
//!   their embedded profiles;
//! - camera RAW: the reference is macOS's own RAW engine. Its rendering
//!   differs from Facet's on purpose (tone curve, sharpening), so the number
//!   is a sanity check for casts and wrong matrices, not a pass mark.
//!
//! Videos export to ProRes 422 HQ (SDR) or H.265 with the source's HDR
//! transfer, ungraded, so the difference measures the round trip alone. A
//! second graded export (to H.264 or JPEG) gives the speed with a real grade.
//! `FACET_VALIDATE_REPORT` names a Markdown file to write the table to, and
//! `FACET_VALIDATE_FRAMES` the frames exported per clip (default 24).
//! `FACET_VALIDATE_KEEP=1` keeps the exports for a closer look, and
//! `FACET_VALIDATE_RAW_LOOK=neutral` develops RAW with the neutral look.

use crate::export::{self, ExportRequest, ExportTarget};
use facet_colour::metrics::{delta_e_2000, srgb_display_to_lab};
use facet_colour::{InputTransform, OutputTransform};
use facet_core::grade::{Curves, PhotoControls, Primaries};
use facet_core::{Grade, Layer, Operation};
use facet_gpu::GpuContext;
use facet_io::encode::ExportCodec;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;
use std::time::Instant;

/// Frames exported per clip.
const FRAMES: u64 = 24;
/// Comparison width (both images are scaled to it).
const CMP_WIDTH: u32 = 480;

struct Row {
    file: String,
    kind: String,
    guess: String,
    size: String,
    probe_ms: f64,
    export: String,
    graded: String,
    delta: String,
    note: String,
    ok: bool,
}

fn real_grade() -> Grade {
    Grade {
        layers: vec![Layer {
            operations: vec![
                Operation::Primaries(Primaries { exposure: 0.3, saturation: 1.15, contrast: 1.1, ..Default::default() }),
                Operation::Curves(Curves::default()),
                Operation::Photo(PhotoControls { clarity: 0.25, shadows: 0.2, highlights: -0.2, vignette: -0.15, ..Default::default() }),
            ],
            ..Default::default()
        }],
    }
}

fn request(source: &Path, output: PathBuf, input: facet_colour::InputStage, grade: Grade, transform: OutputTransform, target: ExportTarget, frames: u64) -> ExportRequest {
    ExportRequest {
        source: source.to_path_buf(),
        output,
        input,
        grade,
        transform,
        target,
        frame_count: frames,
        geometry: None,
        raw: Default::default(),
        resize: Default::default(),
        smart: None,
        effects: Vec::new(),
        follow_subject: false,
    }
}

fn timed(ctx: &Arc<GpuContext>, req: ExportRequest) -> Result<(f64, Vec<String>), String> {
    let t = Instant::now();
    let warnings = export::run(ctx.clone(), req, &AtomicU64::new(0), &AtomicBool::new(false))?;
    Ok((t.elapsed().as_secs_f64(), warnings))
}

/// Frame `n` of a video as 8 bit RGB at CMP_WIDTH (aspect kept), through
/// ffmpeg, with `matrix` as the YCbCr matrix of an untagged source.
fn ffmpeg_frame(path: &Path, n: u64, matrix: &str) -> Result<(u32, u32, Vec<u8>), String> {
    let (w, h) = ffprobe_size(path)?;
    // The file's own matrix when tagged; `matrix` (what Facet assumes) when not.
    let tagged = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space", "-of", "csv=p=0"]).arg(path).output().map_err(|e| e.to_string())?;
    let tag = String::from_utf8_lossy(&tagged.stdout).trim().to_string();
    let matrix = if tag.is_empty() || tag == "unknown" { matrix } else { "auto" };
    let ch = ((h as f64 * CMP_WIDTH as f64 / w as f64).round() as u32) & !1;
    let vf = format!("select=eq(n\\,{n}),scale={CMP_WIDTH}:{ch}:in_color_matrix={matrix}:flags=area,format=rgb24");
    let out = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(path).args(["-vf", &vf, "-frames:v", "1", "-f", "rawvideo", "-"]).output().map_err(|e| e.to_string())?;
    if out.stdout.len() != (CMP_WIDTH * ch * 3) as usize {
        return Err(format!("ffmpeg gave no frame {n}: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok((CMP_WIDTH, ch, out.stdout))
}

/// Displayed size (after rotation metadata), as players show it.
fn ffprobe_size(path: &Path) -> Result<(u32, u32), String> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "default=nw=1"])
        .arg(path)
        .output()
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.trim().parse::<i64>().ok());
    let (w, h) = (get("width=").ok_or("no width")? as u32, get("height=").ok_or("no height")? as u32);
    Ok(if get("rotation=").is_some_and(|r| r.rem_euclid(180) == 90) { (h, w) } else { (w, h) })
}

/// A still converted to sRGB by macOS (colour managed), at CMP_WIDTH.
fn sips_srgb(path: &Path, tmp: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let out = tmp.join(format!("{}.png", path.file_name().unwrap().to_string_lossy()));
    let st = Command::new("sips")
        .args(["-m", "/System/Library/ColorSync/Profiles/sRGB Profile.icc", "-s", "format", "png", "--resampleWidth", &CMP_WIDTH.to_string()])
        .arg(path)
        .arg("--out")
        .arg(&out)
        .output()
        .map_err(|e| e.to_string())?;
    if !st.status.success() {
        return Err(format!("sips: {}", String::from_utf8_lossy(&st.stderr).trim()));
    }
    let img = image::open(&out).map_err(|e| e.to_string())?.into_rgb8();
    Ok((img.width(), img.height(), img.into_raw()))
}

/// Mean deltaE 2000, and the mean L*, a*, b* of each (an exposure
/// difference or a colour cast shows there). Sizes may differ by a rounding
/// pixel or two (the overlap is compared).
fn compare(a: &(u32, u32, Vec<u8>), b: &(u32, u32, Vec<u8>)) -> Result<(f64, [f64; 3], [f64; 3]), String> {
    if a.0.abs_diff(b.0) > 2 || a.1.abs_diff(b.1) > 2 {
        return Err(format!("picture shape differs: {}x{} vs {}x{}", a.0, a.1, b.0, b.1));
    }
    let lab = |img: &(u32, u32, Vec<u8>), x: u32, y: u32| {
        let i = ((y * img.0 + x) * 3) as usize;
        srgb_display_to_lab([img.2[i], img.2[i + 1], img.2[i + 2]].map(|v| v as f32 / 255.0))
    };
    let (mut sum, mut ma, mut mb, mut n) = (0.0, [0.0; 3], [0.0; 3], 0.0);
    for y in 0..a.1.min(b.1) {
        for x in 0..a.0.min(b.0) {
            let (p, q) = (lab(a, x, y), lab(b, x, y));
            sum += delta_e_2000(p, q);
            for c in 0..3 {
                ma[c] += p[c];
                mb[c] += q[c];
            }
            n += 1.0;
        }
    }
    Ok((sum / n, ma.map(|v| v / n), mb.map(|v| v / n)))
}

fn output_for(guess: InputTransform) -> (OutputTransform, &'static str) {
    match guess {
        InputTransform::Rec2020Pq => (OutputTransform::Rec2020Pq, "bt2020"),
        InputTransform::Rec2020Hlg => (OutputTransform::Rec2020Hlg, "bt2020"),
        _ => (OutputTransform::Rec709, "bt709"),
    }
}

fn validate_file(ctx: &Arc<GpuContext>, path: &Path, tmp: &Path) -> Row {
    let file = path.file_name().unwrap().to_string_lossy().into_owned();
    let mut row = Row {
        file: file.clone(),
        kind: String::new(),
        guess: String::new(),
        size: String::new(),
        probe_ms: 0.0,
        export: "-".into(),
        graded: "-".into(),
        delta: "-".into(),
        note: String::new(),
        ok: false,
    };
    let t = Instant::now();
    let probed = crate::app::probe_media(path);
    row.probe_ms = t.elapsed().as_secs_f64() * 1000.0;
    let (guess, meta, still) = match probed {
        Ok(p) => p,
        Err(e) => {
            row.note = format!("import failed: {e}");
            return row;
        }
    };
    row.guess = format!("{guess:?}");
    row.size = format!("{}x{}", meta.width, meta.height);
    let result = match &still {
        Some(s) => {
            row.kind = if s.raw.is_some() {
                s.raw.as_ref().map_or(String::new(), |r| {
                    format!("RAW {} {}{}", r.make, r.model, if r.colour.baseline_ev != 0.0 { format!(" (baseline {:+.2} EV)", r.colour.baseline_ev) } else { String::new() })
                })
            } else {
                format!("{:?} {}bit", s.format, s.bit_depth)
            };
            validate_still(ctx, path, tmp, guess, s, &mut row)
        }
        None => {
            row.kind = format!("{} {} {:.3}fps", meta.codec, meta.pixel_format, meta.fps_num as f64 / meta.fps_den.max(1) as f64);
            validate_video(ctx, path, tmp, guess, meta.frame_count, &mut row)
        }
    };
    match result {
        Ok(()) => row.ok = true,
        Err(e) => row.note = if row.note.is_empty() { e } else { format!("{}; {e}", row.note) },
    }
    row
}

/// The RAW look new clips get, or FACET_VALIDATE_RAW_LOOK=neutral.
fn raw_look() -> facet_colour::raw::RawLook {
    match std::env::var("FACET_VALIDATE_RAW_LOOK").as_deref() {
        Ok("neutral") => facet_colour::raw::RawLook::Neutral,
        _ => facet_project::RawSettings::default().look,
    }
}

fn validate_still(ctx: &Arc<GpuContext>, path: &Path, tmp: &Path, guess: InputTransform, s: &facet_image::StillInfo, row: &mut Row) -> Result<(), String> {
    let input = match &s.raw {
        Some(raw) => raw.colour.input_stage(&facet_colour::raw::WhiteBalance::AsShot, raw_look()),
        None => guess.prepare_with(s.icc_input.as_ref()),
    };
    let png = facet_image::ExportOptions { format: facet_image::StillFormat::Png { sixteen_bit: true }, ..Default::default() };
    let out = tmp.join(format!("{}.out.png", row.file));
    let (secs, warnings) = timed(ctx, request(path, out.clone(), input.clone(), Grade::default(), OutputTransform::Srgb, ExportTarget::Still(png), 1))?;
    row.export = format!("{:.2} s", secs);
    if !warnings.is_empty() {
        row.note = warnings.join("; ");
    }
    let (secs, _) = timed(ctx, request(path, tmp.join(format!("{}.graded.jpg", row.file)), input, real_grade(), OutputTransform::Srgb, ExportTarget::Still(Default::default()), 1))?;
    row.graded = format!("{:.2} s", secs);
    let (ow, oh) = image::image_dimensions(&out).map_err(|e| e.to_string())?;
    if (ow, oh) != (s.width, s.height) {
        return Err(format!("exported {ow}x{oh}, expected {}x{}", s.width, s.height));
    }
    let reference = sips_srgb(path, tmp)?;
    let exported = sips_srgb(&out, tmp)?;
    if s.raw.is_some() && (reference.0 > reference.1) != (exported.0 > exported.1) {
        // sips ignores a RAW file's orientation tag; Facet applies it.
        row.delta = "- (macOS ignores the orientation)".into();
        return Ok(());
    }
    let (de, ca, cb) = compare(&reference, &exported)?;
    row.delta = if s.raw.is_some() { format!("{de:.1} vs macOS (L*a*b* {:.0},{:+.0},{:+.0} vs {:.0},{:+.0},{:+.0})", cb[0], cb[1], cb[2], ca[0], ca[1], ca[2]) } else { format!("{de:.2}") };
    if s.raw.is_none() && de > 2.0 {
        return Err(format!("round trip deltaE {de:.2} (over 2)"));
    }
    Ok(())
}

fn validate_video(ctx: &Arc<GpuContext>, path: &Path, tmp: &Path, guess: InputTransform, frame_count: u64, row: &mut Row) -> Result<(), String> {
    let most = std::env::var("FACET_VALIDATE_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(FRAMES);
    let frames = frame_count.clamp(1, most);
    let (transform, matrix) = output_for(guess);
    let input = guess.prepare();
    let (codec, ext) = if transform.is_hdr() { (ExportCodec::H265, "mp4") } else { (ExportCodec::ProRes422Hq, "mov") };
    let out = tmp.join(format!("{}.out.{ext}", row.file));
    let (secs, warnings) = timed(ctx, request(path, out.clone(), input.clone(), Grade::default(), transform, ExportTarget::Video(codec), frames))?;
    row.export = format!("{:.0} fps", frames as f64 / secs);
    if !warnings.is_empty() {
        row.note = warnings.join("; ");
    }
    let graded_codec = if transform.is_hdr() { ExportCodec::H265 } else { ExportCodec::H264 };
    let (secs, _) = timed(ctx, request(path, tmp.join(format!("{}.graded.mp4", row.file)), input, real_grade(), transform, ExportTarget::Video(graded_codec), frames))?;
    row.graded = format!("{:.0} fps", frames as f64 / secs);
    let (sw, sh) = ffprobe_size(path)?;
    let (ow, oh) = ffprobe_size(&out)?;
    if (sw, sh) != (ow, oh) {
        return Err(format!("exported {ow}x{oh}, players show the source as {sw}x{sh}"));
    }
    // The same round trip by ffmpeg alone, with Facet's codec settings:
    // what the codec costs, which Facet's result is measured against.
    let base = tmp.join(format!("{}.ffmpeg.{ext}", row.file));
    let codec_args: &[&str] = if transform.is_hdr() {
        &["-c:v", "libx265", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error"]
    } else {
        &["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
    };
    let st = Command::new("ffmpeg").args(["-v", "error", "-y", "-i"]).arg(path).args(["-frames:v", &frames.to_string(), "-an"]).args(codec_args).arg(&base).output().map_err(|e| e.to_string())?;
    if !st.status.success() {
        return Err(format!("ffmpeg baseline: {}", String::from_utf8_lossy(&st.stderr).trim()));
    }
    let mut excess: f64 = 0.0;
    let mut parts = Vec::new();
    for n in [0, frames - 1] {
        let reference = ffmpeg_frame(path, n, matrix)?;
        let (de, _, _) = compare(&reference, &ffmpeg_frame(&out, n, matrix)?)?;
        let (b, _, _) = compare(&reference, &ffmpeg_frame(&base, n, matrix)?)?;
        parts.push(format!("{de:.2} (ffmpeg {b:.2})"));
        excess = excess.max(de - b);
    }
    row.delta = parts.join(" / ");
    if excess > 0.5 {
        return Err(format!("round trip deltaE {excess:.2} worse than ffmpeg's"));
    }
    Ok(())
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
#[ignore]
fn validate() {
    let Some(dir) = std::env::var_os("FACET_VALIDATE").map(PathBuf::from) else {
        eprintln!("set FACET_VALIDATE to a folder of media");
        return;
    };
    let ctx = GpuContext::headless().expect("a GPU");
    facet_io::init();
    let tmp = std::env::temp_dir().join(format!("facet_validate_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut rows = Vec::new();
    for path in files(&dir) {
        if facet_io::decode::probe(&path).is_err() && !facet_io::is_still(&path) {
            continue; // not media
        }
        let row = validate_file(&ctx, &path, &tmp);
        eprintln!("{} {}: {} {} {}", if row.ok { "ok  " } else { "FAIL" }, row.file, row.export, row.delta, row.note);
        rows.push(row);
    }
    let mut md = String::from("| | File | Kind | Size | Input (guessed) | Probe | Export (ungraded) | Export (graded) | Round trip ΔE2000 | Notes |\n|---|---|---|---|---|---|---|---|---|---|\n");
    for r in &rows {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.0} ms | {} | {} | {} | {} |\n",
            if r.ok { "✓" } else { "✗" },
            r.file,
            r.kind,
            r.size,
            r.guess,
            r.probe_ms,
            r.export,
            r.graded,
            r.delta,
            r.note.replace('|', "/")
        ));
    }
    let failed = rows.iter().filter(|r| !r.ok).count();
    md.push_str(&format!("\n{} files, {} failed.\n", rows.len(), failed));
    println!("{md}");
    if let Some(p) = std::env::var_os("FACET_VALIDATE_REPORT") {
        std::fs::write(p, &md).unwrap();
    }
    if std::env::var_os("FACET_VALIDATE_KEEP").is_some() {
        println!("exports kept in {}", tmp.display());
    } else {
        std::fs::remove_dir_all(&tmp).ok();
    }
}
