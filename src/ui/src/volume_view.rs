//! Мост между egui (eframe/wgpu) и объёмным GPU-рендерером полей.
//!
//! Поле выбранного расчёта загружается в 3D-текстуру и рендерится
//! ray marching'ом (см. `tspice_physics::volume_render` и
//! `shaders/volume_field.wgsl`) прямо в render pass egui через paint
//! callback (`egui_wgpu::CallbackTrait`). Полупрозрачные грани/каркасы
//! слоёв прибора продолжают рисоваться egui-painter'ом поверх объёма,
//! поэтому объёмное поле всегда остаётся внутри геометрии прибора.

use std::sync::{Arc, Mutex};

use eframe::egui;
use tspice_solver::volume_render::{
    orbit_camera, VolumeFieldRenderer, VolumeMode, VolumeUniforms,
};

use crate::{Lab3dView, LabFieldVolume, LabGeometryDisplay};

/// Параметры объёмного отображения (слайдеры UI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeViewParams {
    /// 0 — объём, 1 — изоповерхности, 2 — комбинированный.
    pub mode: usize,
    /// Коэффициент плотности (opacity scale).
    pub opacity: f32,
    /// Порог отсечения по градиенту (0..1).
    pub threshold: f32,
    /// Шаги ray marching (128–256).
    pub steps: usize,
}

impl Default for VolumeViewParams {
    fn default() -> Self {
        Self {
            mode: 2,
            opacity: 1.0,
            threshold: 0.35,
            steps: 192,
        }
    }
}

/// Кэшированное GPU-состояние: рендерер и ключ последнего загруженного поля.
/// Публичные методы принимают `&self` — вызовы безопасны из UI-потока.
pub struct VolumeGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: Arc<VolumeFieldRenderer>,
    loaded_key: Mutex<Option<FieldCacheKey>>,
}

struct FieldCacheKey {
    label: String,
    shape: [usize; 3],
    hash: u64,
}

impl PartialEq for FieldCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.label == other.label && self.shape == other.shape && self.hash == other.hash
    }
}

impl VolumeGpu {
    /// Инициализация из контекста создания eframe (только wgpu-рендерер).
    pub fn from_creation(cc: &eframe::CreationContext<'_>) -> Option<Arc<Self>> {
        let render_state = cc.wgpu_render_state.as_ref()?;
        let renderer = VolumeFieldRenderer::new(
            &render_state.device,
            &render_state.queue,
            render_state.target_format,
            // У render pass egui нет depth attachment.
            None,
        );
        Some(Arc::new(Self {
            device: render_state.device.clone(),
            queue: render_state.queue.clone(),
            renderer: Arc::new(renderer),
            loaded_key: Mutex::new(None),
        }))
    }

    /// Загрузка поля в GPU, если оно изменилось с прошлого кадра.
    fn ensure_field(&self, key: &FieldCacheKey, dims: [u32; 3], values: &[f32]) {
        let mut loaded = self.loaded_key.lock().unwrap();
        if loaded.as_ref() == Some(key) {
            return;
        }
        self.renderer.upload_field(&self.device, &self.queue, dims, values);
        *loaded = Some(FieldCacheKey {
            label: key.label.clone(),
            shape: key.shape,
            hash: key.hash,
        });
    }
}

/// Paint callback: держит Arc-дескрипторы ресурсов, живущих дольше pass'а.
struct VolumePaintCallback {
    renderer: Arc<VolumeFieldRenderer>,
    bind_group: Arc<wgpu::BindGroup>,
}

impl egui_wgpu::CallbackTrait for VolumePaintCallback {
    fn paint<'rp>(
        &'rp self,
        _info: egui::epaint::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'rp>,
        _callback_resources: &'rp egui_wgpu::CallbackResources,
    ) {
        self.renderer.paint(render_pass, &self.bind_group);
    }
}

/// Отрисовка объёмного поля в 3D-вид лаборатории (paint callback egui).
pub(crate) fn lab_volume_gpu_ui(
    painter: &egui::Painter,
    gpu: &Arc<VolumeGpu>,
    view: &Lab3dView,
    field: &LabFieldVolume,
    display: &LabGeometryDisplay,
    rect: egui::Rect,
) {
    let params = &view.volume;
    let ppp = painter.ctx().pixels_per_point();
    let width_px = (rect.width() * ppp).max(1.0);
    let height_px = (rect.height() * ppp).max(1.0);

    // Орбитальная камера вокруг реальных границ прибора.
    let center = [0.0, 0.0, 0.5 * (display.z_min + display.z_max)];
    let radius = 0.5 * (2.0 * display.x_half)
        .max(2.0 * display.y_half)
        .max(display.z_max - display.z_min)
        + 0.05;
    let (eye, view_proj, inv_view_proj) = orbit_camera(
        center,
        radius,
        view.yaw_deg,
        view.pitch_deg,
        width_px / height_px,
        45.0,
        view.zoom,
    );

    let dims = [field.shape[0] as u32, field.shape[1] as u32, field.shape[2] as u32];
    let mode = match params.mode {
        0 => VolumeMode::Volume,
        1 => VolumeMode::Isosurfaces,
        _ => VolumeMode::Combined,
    };

    let mut uniforms = VolumeUniforms {
        view_proj,
        inv_view_proj,
        cam_pos: [eye[0], eye[1], eye[2], 0.0],
        aabb_min: [-display.x_half, -display.y_half, display.z_min, 0.0],
        aabb_max: [display.x_half, display.y_half, display.z_max, 0.0],
        value_range: [
            field.min_display as f32,
            field.max_display as f32,
            params.opacity,
            params.threshold,
        ],
        params: [mode.as_u32() as f32, params.steps as f32, 0.0, 0.137],
        grid_grad: [4.0, dims[0] as f32, dims[1] as f32, dims[2] as f32],
        viewport: [width_px, height_px, 0.0, 0.0],
        iso_levels_a: [0.0; 4],
        iso_levels_b: [0.0; 4],
    };
    // 6 уровней изоповерхностей по нормированному диапазону поля.
    uniforms.set_iso_levels(&[0.15, 0.31, 0.47, 0.63, 0.79, 0.95]);

    let values: Vec<f32> = field
        .values
        .iter()
        .map(|&v| field.display_value(v) as f32)
        .collect();
    let field_key = FieldCacheKey {
        label: field.label.clone(),
        shape: field.shape,
        hash: sampled_fnv_hash(&field.values),
    };

    // Загрузка поля (при смене) и обновление uniform'ов — на UI-потоке,
    // до построения paint callback'а.
    gpu.ensure_field(&field_key, dims, &values);
    gpu.renderer
        .update_uniforms(&gpu.queue, &uniforms);
    let Some(bind_group) = gpu.renderer.bind_group() else {
        return;
    };

    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        VolumePaintCallback {
            renderer: gpu.renderer.clone(),
            bind_group,
        },
    ));
}

/// FNV-1a по выборке значений (для быстрого детекта смены поля).
fn sampled_fnv_hash(values: &[f64]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let stride = (values.len() / 4096).max(1);
    for value in values.iter().step_by(stride) {
        let bits = value.to_bits();
        for byte in bits.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}
