//! Malformed input for facet_core's parsers (see facet_core::fuzz).

use facet_core::fuzz::run_text;
use facet_core::lut::Lut;

const CUBE_3D: &str = "TITLE \"seed\"\n# comment\nLUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
const CUBE_1D: &str = "LUT_1D_SIZE 3\nDOMAIN_MIN -0.1 0 0\nDOMAIN_MAX 1 1 2\n0 0 0\n0.5 0.4 0.6\n1 1 1\n";

#[test]
fn cube_luts() {
    run_text("cube", &[CUBE_3D, CUBE_1D], |text| {
        if let Ok(lut) = Lut::parse_cube(text) {
            // A parsed LUT must also apply to any colour, odd ones included.
            for rgb in [[0.0, 0.0, 0.0], [0.5, 0.25, 1.0], [-3.0, 7.0, 1e30], [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]] {
                let _ = lut.apply(rgb);
            }
        }
    });
}
