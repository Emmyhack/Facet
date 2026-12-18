//! Facet: colour grading. Offline, no accounts, no telemetry.

mod app;
mod browser;
mod clip_strip;
mod effects;
mod export;
mod grade_ui;
mod library;
mod node_view;
mod panels;
mod naming;
mod presets;
mod render_queue;
mod smart;
mod tracking;
mod widgets;

fn main() -> eframe::Result {
    let path = std::env::args().nth(1).map(std::path::PathBuf::from);
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
                // Facet's limits: large textures for high resolution photos and
                // large buffers for full resolution float read back.
                device_descriptor: std::sync::Arc::new(|adapter| wgpu::DeviceDescriptor {
                    label: Some("facet device"),
                    required_limits: facet_gpu::required_limits(adapter),
                    ..Default::default()
                }),
                ..egui_wgpu::WgpuSetupCreateNew::without_display_handle()
            }),
            ..Default::default()
        },
        viewport: eframe::egui::ViewportBuilder::default().with_title("Facet").with_inner_size([1600.0, 980.0]).with_min_inner_size([1100.0, 700.0]),
        ..Default::default()
    };
    eframe::run_native("Facet", options, Box::new(move |cc| Ok(Box::new(app::FacetApp::new(cc, path)?))))
}
