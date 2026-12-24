//! TSPICE Laboratory Workbench — нативный GUI на egui/eframe.
//! Заменяет PyQt6-интерфейс old_python_project/src/main.py (FR-UI-01..06, FR-EXT-*).
//! Все вычисления выполняются в нативном ядре `tspice_solver` (engine).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tspice_ui::TspiceWorkbenchApp;

/// С фичей `gpu-volume` объёмные поля рендерятся wgpu-пайплайном
/// (volume ray marching), поэтому выбирается wgpu-рендерер eframe.
#[cfg(feature = "gpu-volume")]
const RENDERER: eframe::Renderer = eframe::Renderer::Wgpu;
#[cfg(not(feature = "gpu-volume"))]
const RENDERER: eframe::Renderer = eframe::Renderer::Glow;

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(egui::vec2(1280.0, 800.0))
            .with_title("TSPICE Laboratory — 3D TCAD / PDK"),
        renderer: RENDERER,
        ..Default::default()
    };
    eframe::run_native(
        "TSPICE Laboratory",
        options,
        Box::new(|cc| Box::new(TspiceWorkbenchApp::new(cc)) as Box<dyn eframe::App>),
    )
}
