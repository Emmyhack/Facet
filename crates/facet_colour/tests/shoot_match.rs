//! Match shoot: one look shared by a RAW photo and log video of the same
//! scene. Each shot is first matched to the hero (a "Shoot match" layer on
//! its own grade), then the shared look applies; the graded shots should
//! then agree (average deltaE 2000 under 3, as for shot match), where the
//! look alone leaves them far apart.

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::raw::{RawColour, RawLook, WhiteBalance};
use facet_colour::{InputTransform, OutputTransform};
use facet_core::gamut::{self, REC709, S_GAMUT3_CINE};
use facet_core::grade::{Operation, Primaries};
use facet_core::matching::{match_layer, stats};
use facet_core::transfer::{srgb_decode, TransferFn};
use facet_core::{Grade, Layer, PreparedGrade, Rgb};

const W: u32 = 240;
const H: u32 = 160;

/// Scene radiance (linear Rec.709): a ColorChecker over a grey ramp.
fn scene(x: u32, y: u32) -> Rgb {
    let (u, v) = (x as f32 / W as f32, y as f32 / H as f32);
    if v > 0.85 {
        return [u * 0.9; 3];
    }
    let (col, row) = ((u * 6.0) as usize, (v / 0.85 * 4.0) as usize);
    COLORCHECKER_SRGB8[row.min(3) * 6 + col.min(5)].map(|c| srgb_decode(c as f32 / 255.0))
}

/// The hero: a RAW photo. Camera RGB is taken as Rec.709 balanced as shot,
/// exposed as cameras do (mid grey about three stops under sensor white),
/// developed with the Photographic look.
fn raw_photo() -> Vec<Rgb> {
    let camera = RawColour { cam_mul: [1.0; 3], pre_mul: [1.0; 3], rgb_cam: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], baseline_ev: 0.0 };
    let stage = camera.input_stage(&WhiteBalance::AsShot, RawLook::Photographic);
    (0..W * H).map(|i| stage.apply(scene(i % W, i / W).map(|v| (v * 0.5).min(1.0)))).collect()
}

/// The same scene on S-Log3 / S-Gamut3.Cine video, a stop under and warm.
fn log_video() -> Vec<Rgb> {
    let to_cine = gamut::conversion(&REC709, &S_GAMUT3_CINE).to_f32();
    let stage = InputTransform::SLog3SGamut3Cine.prepare();
    (0..W * H)
        .map(|i| {
            let c = scene(i % W, i / W);
            let shot = [c[0] * 1.15, c[1], c[2] * 0.8].map(|v| v * 0.5);
            let signal = to_cine.apply(shot).map(|v| TransferFn::SLog3.linear_to_signal(v));
            stage.apply(signal)
        })
        .collect()
}

fn mean_delta_e(a: &[Rgb], b: &[Rgb]) -> f64 {
    let out = OutputTransform::Rec709.prepare();
    let d: Vec<f64> = a.iter().zip(b).step_by(3).map(|(p, q)| delta_e_2000(rec709_display_to_lab(out.apply(*p)), rec709_display_to_lab(out.apply(*q)))).collect();
    d.iter().sum::<f64>() / d.len() as f64
}

#[test]
fn a_shared_look_agrees_across_raw_and_log_after_shoot_match() {
    let look = PreparedGrade::new(&Grade {
        layers: vec![Layer { operations: vec![Operation::Primaries(Primaries { contrast: 1.2, saturation: 1.25, temperature: 0.15, ..Default::default() })], ..Default::default() }],
    });
    let (hero, video) = (raw_photo(), log_video());
    let graded = |px: &[Rgb], before: Option<&PreparedGrade>| -> Vec<Rgb> { px.iter().map(|p| look.apply(before.map_or(*p, |g| g.apply(*p)))).collect() };
    let hero_graded = graded(&hero, None);

    let unmatched = mean_delta_e(&hero_graded, &graded(&video, None));
    let matched_layer = PreparedGrade::new(&Grade { layers: vec![match_layer(&video, &stats(&hero))] });
    let matched = mean_delta_e(&hero_graded, &graded(&video, Some(&matched_layer)));
    println!("RAW photo vs S-Log3 video under one look: dE2000 {unmatched:.2} without shoot match, {matched:.2} with");
    assert!(unmatched > 6.0, "the shots should start far apart: {unmatched}");
    assert!(matched < 3.0, "{matched}");
}
