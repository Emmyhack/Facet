//! Malformed ONNX models for the protobuf patcher that resizes a model's
//! input (see facet_core::fuzz).

use facet_core::fuzz::run;
use facet_ml::onnx_patch::set_input_size;
use facet_ml::testutil::conv_sigmoid_model;

#[test]
fn onnx_patch() {
    let (a, b) = (conv_sigmoid_model(320, [1.0, 0.0, -1.0], 0.0), conv_sigmoid_model(64, [8.0, 2.0, -8.0], 0.5));
    // The seeds patch, and a patched model patches again.
    let patched = set_input_size(&a, 256, 192).expect("seed patches");
    assert!(set_input_size(&patched, 320, 320).is_some());
    run("onnx_patch", &[&a, &b, &patched], |bytes| {
        for (h, w) in [(256, 256), (1, 1), (0, 0), (u32::MAX, u32::MAX)] {
            if let Some(out) = set_input_size(bytes, h, w) {
                let _ = set_input_size(&out, 64, 64);
            }
        }
    });
}
