//! Print a model's inputs and outputs, and time it on a grey image.
//!
//!     inspect MODEL.onnx [WIDTH HEIGHT]
//!
//! Environment: RUNS (default 12; the first two are warm-up), UNITS (CoreML
//! compute units: all, ane, gpu; unset for the CPU), FORMAT (mlprogram or
//! neuralnetwork), EACH (print every run's time).
use ort::value::Tensor;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = a.first() else {
        eprintln!("usage: inspect MODEL.onnx [WIDTH HEIGHT]");
        std::process::exit(2);
    };
    let rt = facet_ml::Runtime::shared().unwrap();
    let accel = facet_ml::Accel { coreml: std::env::var("UNITS").ok(), coreml_format: std::env::var("FORMAT").ok() };
    let mut s = rt.session_on(std::path::Path::new(path), &accel).unwrap();
    for i in s.inputs() {
        println!("in  {} {:?}", i.name(), i.dtype());
    }
    for o in s.outputs() {
        println!("out {} {:?}", o.name(), o.dtype());
    }
    if a.len() < 3 {
        return;
    }
    let (w, h): (i64, i64) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let runs: usize = std::env::var("RUNS").ok().and_then(|r| r.parse().ok()).unwrap_or(12).max(3);
    let mut times = Vec::new();
    for k in 0..runs {
        let t = std::time::Instant::now();
        let x = Tensor::from_array((vec![1i64, 3, h, w], vec![0.5f32; (3 * w * h) as usize])).unwrap();
        drop(s.run(ort::inputs![x]).unwrap());
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if std::env::var_os("EACH").is_some() {
            eprint!("{ms:.0} ");
        }
        if k >= 2 {
            times.push(ms);
        }
    }
    let best = times.iter().copied().fold(f64::MAX, f64::min);
    println!("best: {best:.1} ms, mean {:.1} ms over {} runs", times.iter().sum::<f64>() / times.len() as f64, times.len());
}
