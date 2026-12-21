//! Blind preference test for auto balance (v0.4 acceptance: the auto
//! balanced result is preferred over the ungraded clip by working
//! colourists).
//!
//!   facet_blind make OUT_DIR SOURCE...
//!       For each still, RAW or video (its middle frame), writes
//!       OUT_DIR/pair_NN.png: two versions side by side, ungraded and auto
//!       balanced, in a random order. Also writes answers.csv for the
//!       colourist (fill in L or R per pair) and key.csv (keep it away from
//!       them).
//!   facet_blind score KEY_CSV ANSWERS_CSV...
//!       Preference for auto balance over all answers, with a two sided sign
//!       test p value.
//!
//! Nothing leaves the machine.

use facet_colour::raw::WhiteBalance;
use facet_colour::{InputStage, InputTransform, OutputTransform, Pipeline};
use facet_core::assist::auto_balance;
use facet_core::frame::Frame;
use facet_core::{Grade, Rgb};
use facet_image::{ExportOptions, StillFormat};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Longest side of each half of a pair.
const SIZE: u32 = 1200;
const GAP: u32 = 16;

fn load(path: &Path) -> Result<(Frame, InputStage), String> {
    if facet_image::is_still(path) {
        let s = facet_image::load(path).map_err(|e| e.to_string())?;
        let stage = match (&s.info.raw, &s.info.icc_input) {
            (Some(raw), _) => raw.colour.input_stage(&WhiteBalance::AsShot, Default::default()),
            (None, Some(icc)) => InputTransform::IccProfile.prepare_with(Some(icc)),
            (None, None) if s.info.float => InputTransform::LinearRec709.prepare(),
            _ => InputTransform::Srgb.prepare(),
        };
        return Ok((s.frame, stage));
    }
    let mut dec = facet_io::decode::VideoDecoder::open(path).map_err(|e| e.to_string())?;
    let info = dec.info().clone();
    let input = match info.hdr {
        Some(facet_io::HdrTransfer::Pq) => InputTransform::Rec2020Pq,
        Some(facet_io::HdrTransfer::Hlg) => InputTransform::Rec2020Hlg,
        None => InputTransform::Rec709,
    };
    dec.seek(info.frame_count / 2).map_err(|e| e.to_string())?;
    let (_, f) = dec.next_frame().map_err(|e| e.to_string())?.ok_or("no frames")?;
    Ok((f, input.prepare()))
}

/// Display encoded sRGB of the frame through a grade, at most SIZE wide or high.
fn render(frame: &Frame, stage: &InputStage, grade: &Grade) -> (u32, u32, Vec<f32>) {
    let p = Pipeline::with_input(stage.clone(), grade, OutputTransform::Srgb);
    let step = (frame.width.max(frame.height) as f32 / SIZE as f32).ceil().max(1.0) as u32;
    let (w, h) = (frame.width / step, frame.height / step);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let o = p.output.apply(p.grade_pixel(frame, x * step, y * step, 0, None));
            out.extend_from_slice(&[o[0], o[1], o[2], 1.0]);
        }
    }
    (w, h, out)
}

fn working(frame: &Frame, stage: &InputStage) -> Vec<Rgb> {
    let p = Pipeline::with_input(stage.clone(), &Grade::default(), OutputTransform::Srgb);
    let step = ((frame.width as f32 * frame.height as f32 / 250_000.0).sqrt().ceil() as u32).max(1);
    let mut px = Vec::new();
    for y in (0..frame.height).step_by(step as usize) {
        for x in (0..frame.width).step_by(step as usize) {
            px.push(p.grade_pixel(frame, x, y, 0, None));
        }
    }
    px
}

/// xorshift seeded from the clock: the order only has to be unpredictable
/// to the colourist, and it is recorded in key.csv.
struct Coin(u64);
impl Coin {
    fn flip(&mut self) -> bool {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 & 1 == 1
    }
}

fn make(out: &Path, sources: &[PathBuf]) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) | 1;
    let mut coin = Coin(seed);
    let mut key = String::from("pair,source,auto_balance_side\n");
    let mut answers = String::from("pair,preferred (L or R)\n");
    let mut n = 0;
    for src in sources {
        let (frame, stage) = match load(src) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping {}: {e}", src.display());
                continue;
            }
        };
        let balanced = Grade { layers: vec![auto_balance(&working(&frame, &stage))] };
        let (w, h, plain) = render(&frame, &stage, &Grade::default());
        let (_, _, auto) = render(&frame, &stage, &balanced);
        let auto_right = coin.flip();
        let (l, r) = if auto_right { (&plain, &auto) } else { (&auto, &plain) };
        let pw = w * 2 + GAP;
        let mut pair = vec![0.0f32; (pw * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let s = ((y * w + x) * 4) as usize;
                let dl = ((y * pw + x) * 4) as usize;
                let dr = ((y * pw + x + w + GAP) * 4) as usize;
                pair[dl..dl + 4].copy_from_slice(&l[s..s + 4]);
                pair[dr..dr + 4].copy_from_slice(&r[s..s + 4]);
            }
        }
        n += 1;
        let name = format!("pair_{n:02}.png");
        let opts = ExportOptions { format: StillFormat::Png { sixteen_bit: false }, keep_metadata: false, strip_location: true };
        facet_image::save(&out.join(&name), &pair, pw, h, OutputTransform::Srgb, &Default::default(), &opts).map_err(|e| e.to_string())?;
        key.push_str(&format!("{n},{},{}\n", src.display(), if auto_right { "R" } else { "L" }));
        answers.push_str(&format!("{n},\n"));
        println!("{name}: {}", src.display());
    }
    if n == 0 {
        return Err("no source could be read".into());
    }
    std::fs::write(out.join("key.csv"), key).map_err(|e| e.to_string())?;
    std::fs::write(out.join("answers.csv"), answers).map_err(|e| e.to_string())?;
    println!("\n{n} pairs in {}. Give the colourist the pair images and answers.csv; keep key.csv.", out.display());
    Ok(())
}

fn rows(path: &Path) -> Result<Vec<(u32, String)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(text
        .lines()
        .skip(1)
        .filter_map(|l| {
            let mut f = l.split(',');
            let pair = f.next()?.trim().parse().ok()?;
            let side = f.next_back()?.trim().to_uppercase();
            Some((pair, side))
        })
        .collect())
}

/// Two sided sign test: P(at least as extreme as k of n) under p = 0.5.
fn sign_test(k: u32, n: u32) -> f64 {
    let ln_choose = |n: u32, k: u32| (1..=k).map(|i| ((n - k + i) as f64 / i as f64).ln()).sum::<f64>();
    let tail: f64 = (k.max(n - k)..=n).map(|i| (ln_choose(n, i) - n as f64 * std::f64::consts::LN_2).exp()).sum();
    (2.0 * tail).min(1.0)
}

fn score(key: &Path, answers: &[PathBuf]) -> Result<(), String> {
    let key: std::collections::HashMap<u32, String> = rows(key)?.into_iter().collect();
    let (mut auto, mut total) = (0u32, 0u32);
    for a in answers {
        let (mut ka, mut kt) = (0, 0);
        for (pair, side) in rows(a)? {
            let (Some(k), true) = (key.get(&pair), side == "L" || side == "R") else { continue };
            kt += 1;
            if *k == side {
                ka += 1;
            }
        }
        println!("{}: auto balance preferred in {ka} of {kt}", a.display());
        auto += ka;
        total += kt;
    }
    if total == 0 {
        return Err("no answers".into());
    }
    let p = sign_test(auto, total);
    println!("\nAll: auto balance preferred in {auto} of {total} ({:.0}%), sign test p = {p:.4}", 100.0 * auto as f64 / total as f64);
    println!("{}", if auto * 2 > total && p < 0.05 { "PASS: preferred over ungraded." } else { "Not shown to be preferred (needs a majority with p < 0.05)." });
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("make") if args.len() >= 3 => make(Path::new(&args[1]), &args[2..].iter().map(PathBuf::from).collect::<Vec<_>>()),
        Some("score") if args.len() >= 3 => score(Path::new(&args[1]), &args[2..].iter().map(PathBuf::from).collect::<Vec<_>>()),
        _ => Err("usage: facet_blind make OUT_DIR SOURCE... | facet_blind score KEY_CSV ANSWERS_CSV...".into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sign_test_values() {
        assert!((super::sign_test(5, 10) - 1.0).abs() < 1e-9);
        // 9 of 10: 2 * (10 + 1) / 1024.
        assert!((super::sign_test(9, 10) - 22.0 / 1024.0).abs() < 1e-9);
        assert!((super::sign_test(1, 10) - 22.0 / 1024.0).abs() < 1e-9);
    }
}
