//! Malformed lensfun XML, and corrections computed from whatever parses
//! (see facet_core::fuzz).

use facet_core::fuzz::run_text;
use facet_lens::LensDb;

#[test]
fn lensfun_xml() {
    let ricoh = include_str!("../data/slr-ricoh.xml");
    let leica = include_str!("../data/mil-leica.xml");
    run_text("lensfun", &[ricoh, leica], |xml| {
        let mut db = LensDb::default();
        if LensDb::parse(xml, &mut db).is_err() {
            return;
        }
        for lens in &db.lenses {
            let _ = (lens.id(), lens.focal_range());
            for focal in [0.0, 1.0, 24.0, 50.0, 1e9, -5.0, f32::NAN] {
                for (aperture, distance) in [(None, None), (Some(2.8), Some(1.0)), (Some(0.0), Some(f32::INFINITY)), (Some(f32::NAN), Some(-1.0))] {
                    let _ = lens.correction(focal, aperture, distance, Some(1.5));
                    let _ = lens.correction(focal, aperture, distance, Some(0.0));
                }
            }
        }
        for c in &db.cameras {
            let _ = db.find_lens("50mm", Some(c), Some(50.0));
        }
        let _ = db.search("ricoh 50", 5);
    });
}
