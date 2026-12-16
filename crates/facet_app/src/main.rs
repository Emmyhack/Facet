//! Facet: colour grading. Offline, no accounts, no telemetry.

mod app;
mod export;
mod widgets;

fn main() -> eframe::Result {
    let path = std::env::args().nth(1).map(std::path::PathBuf::from);
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: eframe::egui::ViewportBuilder::default().with_title("Facet").with_inner_size([1600.0, 980.0]).with_min_inner_size([1100.0, 700.0]),
        ..Default::default()
    };
    eframe::run_native("Facet", options, Box::new(move |cc| Ok(Box::new(app::FacetApp::new(cc, path)?))))
}
