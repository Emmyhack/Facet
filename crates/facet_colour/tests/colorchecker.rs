//! Acceptance: the ColorChecker round trips through a neutral grade with
//! average deltaE 2000 below 0.5 (v0.1 criterion).

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::{InputTransform, OutputTransform, Pipeline};
use facet_core::gamut;
use facet_core::Grade;

fn chart() -> Vec<[f32; 3]> {
    COLORCHECKER_SRGB8.iter().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect()
}

fn average_de(pairs: impl Iterator<Item = ([f32; 3], [f32; 3])>) -> (f64, f64) {
    let des: Vec<f64> = pairs.map(|(a, b)| delta_e_2000(rec709_display_to_lab(a), rec709_display_to_lab(b))).collect();
    (des.iter().sum::<f64>() / des.len() as f64, des.iter().cloned().fold(0.0, f64::max))
}

#[test]
fn colorchecker_rec709_neutral_round_trip() {
    let p = Pipeline::new(InputTransform::Rec709, &Grade::default(), OutputTransform::Rec709);
    let (avg, max) = average_de(chart().into_iter().map(|s| (s, p.process(s))));
    println!("Rec.709 round trip: average dE2000 {avg:.6}, max {max:.6}");
    assert!(avg < 0.5);
}

/// Encode the chart as each camera would record it, then decode through Facet.
#[test]
fn colorchecker_through_every_camera_log() {
    for it in InputTransform::ALL {
        let to_cam = gamut::conversion(&gamut::REC709, &it.gamut()).to_f32();
        let tf = it.curve();
        let p = Pipeline::new(it, &Grade::default(), OutputTransform::Rec709);
        let pairs = chart().into_iter().map(|s| {
            let lin = [
                facet_core::transfer::TransferFn::Gamma24.decode(s[0]),
                facet_core::transfer::TransferFn::Gamma24.decode(s[1]),
                facet_core::transfer::TransferFn::Gamma24.decode(s[2]),
            ];
            let cam = to_cam.apply(lin);
            let sig = [tf.linear_to_signal(cam[0]), tf.linear_to_signal(cam[1]), tf.linear_to_signal(cam[2])];
            (s, p.process(sig))
        });
        let (avg, max) = average_de(pairs);
        println!("{:<32} average dE2000 {avg:.6}, max {max:.6}", it.label());
        assert!(avg < 0.5, "{it:?}");
    }
}
