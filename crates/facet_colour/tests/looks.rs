//! v0.4 look suggestions from a reference image. The reference is the same
//! scene with a look made outside Facet's operations (in linear light):
//! teal shadows, orange highlights, more contrast, less saturation. The
//! suggested stack must be ordinary named layers and must bring the
//! neutral shot within an average dE2000 of 3 of the reference, closer
//! than a plain shot match (which has no split tone).

use facet_colour::metrics::{delta_e_2000, rec709_display_to_lab, COLORCHECKER_SRGB8};
use facet_colour::OutputTransform;
use facet_core::gamut::{self, AP1, REC709};
use facet_core::looks::from_reference;
use facet_core::matching::{match_layer, stats};
use facet_core::transfer::{acescct_encode, srgb_decode};
use facet_core::{Grade, Layer, PreparedGrade, Rgb};

const W: u32 = 300;
const H: u32 = 200;

fn srgb(c: [u8; 3]) -> Rgb {
    c.map(|x| srgb_decode(x as f32 / 255.0))
}

fn scene(u: f32, v: f32) -> Rgb {
    if v < 0.25 {
        return [0.25 + 0.1 * u, 0.45 + 0.1 * u, 0.9];
    }
    if v > 0.9 {
        return [u.clamp(0.0, 1.0); 3];
    }
    if u < 0.65 {
        let (c, r) = ((u / 0.65 * 6.0) as usize, ((v - 0.25) / 0.65 * 4.0) as usize);
        return srgb(COLORCHECKER_SRGB8[r.min(3) * 6 + c.min(5)]);
    }
    if v < 0.55 {
        return if u < 0.82 { srgb([0xd7, 0xbd, 0x96]) } else { srgb([0x82, 0x5c, 0x43]) };
    }
    srgb([0x4a, 0x6b, 0x2a])
}

/// The look, in linear Rec.709: contrast about 18%, desaturate, then tint by
/// luminance (teal below mid grey, orange above).
fn look(c: Rgb) -> Rgb {
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let mut c = c.map(|v| v.max(0.0));
    for v in &mut c {
        *v = l + (*v - l) * 0.75;
        *v = 0.18 * (v.max(0.0) / 0.18).powf(1.2);
    }
    let t = ((l.max(1e-4) / 0.18).log2() / 3.0).clamp(-1.0, 1.0);
    let tint = if t < 0.0 { [1.0 + 0.25 * t, 1.0 - 0.03 * t, 1.0 - 0.3 * t] } else { [1.0 + 0.18 * t, 1.0 + 0.02 * t, 1.0 - 0.22 * t] };
    [c[0] * tint[0], c[1] * tint[1], c[2] * tint[2]]
}

fn shoot(f: impl Fn(Rgb) -> Rgb) -> Vec<Rgb> {
    let m = gamut::conversion(&REC709, &AP1).to_f32();
    (0..W * H).map(|i| m.apply(f(scene((i % W) as f32 / W as f32, (i / W) as f32 / H as f32))).map(acescct_encode)).collect()
}

fn avg_delta_e(a: &[Rgb], b: &[Rgb]) -> f64 {
    let out = OutputTransform::Rec709.prepare();
    let n = a.len() / 3;
    (0..n).map(|i| delta_e_2000(rec709_display_to_lab(out.apply(a[i * 3])), rec709_display_to_lab(out.apply(b[i * 3])))).sum::<f64>() / n as f64
}

fn apply(layers: Vec<Layer>, px: &[Rgb]) -> Vec<Rgb> {
    let g = PreparedGrade::new(&Grade { layers });
    px.iter().map(|p| g.apply(*p)).collect()
}

#[test]
fn look_from_a_reference_image() {
    let target = shoot(|c| c);
    let reference = shoot(look);
    let stack = from_reference(&target, &reference);
    for l in &stack {
        assert!(l.name.starts_with("Look: "));
        println!("{}: {:?}", l.name, l.operations);
    }
    assert!(stack.iter().any(|l| l.name == "Look: split tone"), "the reference's tints become a split tone layer");
    let json = serde_json::to_string(&stack).unwrap();
    let back: Vec<Layer> = serde_json::from_str(&json).unwrap();
    assert_eq!(back, stack);

    let before = avg_delta_e(&target, &reference);
    let matched = avg_delta_e(&apply(vec![match_layer(&target, &stats(&reference))], &target), &reference);
    let suggested = avg_delta_e(&apply(stack, &target), &reference);
    println!("dE2000 to the reference: ungraded {before:.2}, shot match {matched:.2}, look stack {suggested:.2}");
    assert!(suggested < 3.0 && suggested < matched, "look {suggested:.2}, match {matched:.2}");
}
