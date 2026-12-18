//! Run the installed smart mask models on a photo and write the mattes as
//! PNGs next to OUT: smart_preview PHOTO OUT_PREFIX
use facet_colour::{InputTransform, OutputTransform};
use facet_ml::{model_dirs, Runtime, SmartModels};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let still = facet_image::load(std::path::Path::new(&a[0])).unwrap();
    let input = InputTransform::IccProfile.prepare_with(still.info.icc_input.as_ref());
    let input = if still.info.icc_input.is_some() { input } else { InputTransform::Srgb.prepare() };
    let mut models = SmartModels::load(Runtime::shared().unwrap(), &model_dirs());
    println!("{:?} {:?}", models.describe(), models.errors);
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let m = models.frame_mattes(&still.frame, &input, None).unwrap();
        println!("all models: {:?}", t.elapsed());
        for (layer, name) in ["subject", "face", "sky"].iter().enumerate() {
            if !m.present[layer] {
                continue;
            }
            let n = (m.width * m.height) as usize;
            let plane = &m.data[layer * n..(layer + 1) * n];
            let rgba: Vec<f32> = plane.iter().flat_map(|v| [*v, *v, *v, 1.0]).collect();
            let opts = facet_image::ExportOptions { format: facet_image::StillFormat::Png { sixteen_bit: false }, keep_metadata: false, strip_location: true };
            facet_image::save(std::path::Path::new(&format!("{}_{name}.png", a[1])), &rgba, m.width, m.height, OutputTransform::Srgb, &Default::default(), &opts).unwrap();
        }
    }
}
