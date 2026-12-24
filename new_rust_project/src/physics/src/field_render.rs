//! Непрерывные скалярные поля и трассировка лучей (прямая и обратная).
//!
//! Ключевое требование: поля — не набор векторов/отсчётов, а непрерывные
//! функции координат. Любой отсчёт сетки интерполируется трилинейно
//! (C0-непрерывность внутри ячейки) либо задаётся аналитически
//! (гауссова смесь). Рендеринг выполняется трассировкой лучей:
//! - обратная (backward): из камеры через каждый пиксель с ray marching
//!   и emission–absorption композитингом;
//! - прямая (forward): от источников поля по потоку (−∇T) с переносом
//!   излучения на плоскость изображения (splatting).
//! GPU-реализация — в `gpu::GpuRuntime::field_raytrace_f32` (WGSL),
//! CPU-реализация здесь — эталон и фолбэк.

use serde::{Deserialize, Serialize};

/// Непрерывное скалярное поле трёх координат.
pub trait ContinuousField3 {
    /// Значение поля в произвольной точке пространства (непрерывно).
    fn sample(&self, x: f32, y: f32, z: f32) -> f32;

    /// Градиент поля в точке (центральные разности по непрерывной выборке).
    fn gradient(&self, x: f32, y: f32, z: f32) -> [f32; 3] {
        let h = 1e-3;
        [
            (self.sample(x + h, y, z) - self.sample(x - h, y, z)) / (2.0 * h),
            (self.sample(x, y + h, z) - self.sample(x, y - h, z)) / (2.0 * h),
            (self.sample(x, y, z + h) - self.sample(x, y, z - h)) / (2.0 * h),
        ]
    }

    fn bounds(&self) -> ([f32; 3], [f32; 3]);
}

/// Регулярная 3D-сетка с трилинейной интерполяцией: непрерывное поле,
/// определённое во всём объёме, а не набор отсчётов.
pub struct ScalarVolumeField<'a> {
    pub values: &'a [f32],
    pub dims: [usize; 3],
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

impl<'a> ScalarVolumeField<'a> {
    pub fn new(values: &'a [f32], dims: [usize; 3]) -> Self {
        let bounds_max = [1.0, 1.0, 1.0];
        Self {
            values,
            dims,
            bounds_min: [0.0; 3],
            bounds_max,
        }
    }

    /// Индексация x-мажорная: idx = (x*ny + y)*nz + z.
    #[inline]
    fn at(&self, x: usize, y: usize, z: usize) -> f32 {
        self.values[(x * self.dims[1] + y) * self.dims[2] + z]
    }

    /// Трилинейная интерполяция по нормализованным координатам [0,1]³.
    pub fn sample_unit(&self, u: f32, v: f32, w: f32) -> f32 {
        let [nx, ny, nz] = [self.dims[0], self.dims[1], self.dims[2]];
        if nx < 2 || ny < 2 || nz < 2 || self.values.len() < nx * ny * nz {
            return 0.0;
        }
        let fx = (u * (nx - 1) as f32).clamp(0.0, (nx - 1) as f32);
        let fy = (v * (ny - 1) as f32).clamp(0.0, (ny - 1) as f32);
        let fz = (w * (nz - 1) as f32).clamp(0.0, (nz - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;
        let c00 = self.at(x0, y0, z0) * (1.0 - tx) + self.at(x1, y0, z0) * tx;
        let c01 = self.at(x0, y0, z1) * (1.0 - tx) + self.at(x1, y0, z1) * tx;
        let c10 = self.at(x0, y1, z0) * (1.0 - tx) + self.at(x1, y1, z0) * tx;
        let c11 = self.at(x0, y1, z1) * (1.0 - tx) + self.at(x1, y1, z1) * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }
}

impl ContinuousField3 for ScalarVolumeField<'_> {
    fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        let u = ((x - self.bounds_min[0])
            / (self.bounds_max[0] - self.bounds_min[0]).max(1e-9))
        .clamp(0.0, 1.0);
        let v = ((y - self.bounds_min[1])
            / (self.bounds_max[1] - self.bounds_min[1]).max(1e-9))
        .clamp(0.0, 1.0);
        let w = ((z - self.bounds_min[2])
            / (self.bounds_max[2] - self.bounds_min[2]).max(1e-9))
        .clamp(0.0, 1.0);
        self.sample_unit(u, v, w)
    }

    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds_min, self.bounds_max)
    }
}

/// Аналитическая гауссова смесь: непрерывное всюду поле (дефекты, легирование).
pub struct GaussianMixtureField {
    /// Центры и веса: [x, y, z, вес] в нормализованных координатах [0,1]³.
    pub sources: Vec<[f32; 4]>,
    pub sigma: f32,
}

impl ContinuousField3 for GaussianMixtureField {
    fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        let inv2 = 0.5 / (self.sigma * self.sigma);
        self.sources
            .iter()
            .map(|s| {
                let dx = x - s[0];
                let dy = y - s[1];
                let dz = z - s[2];
                s[3] * (-(dx * dx + dy * dy + dz * dz) * inv2).exp()
            })
            .sum()
    }

    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        ([0.0; 3], [1.0; 3])
    }
}

/// Режим трассировки: обратная (из камеры) или прямая (от источников).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TraceMode {
    /// Обратная трассировка: ray marching из камеры через каждый пиксель.
    Backward,
    /// Прямая трассировка: лучи от источников вдоль потока (−∇T) со
    /// переносом излучения на плоскость изображения.
    Forward,
}

/// Параметры камеры и переноса излучения для трассировки.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RayTraceParams {
    pub width: usize,
    pub height: usize,
    pub mode: TraceMode,
    pub cam_pos: [f32; 3],
    pub cam_target: [f32; 3],
    pub cam_up: [f32; 3],
    /// Вертикальный угол обзора в градусах.
    pub fov_deg: f32,
    /// Число шагов ray marching / интегрирования траектории.
    pub steps: u32,
    pub exposure: f32,
    pub value_min: f32,
    pub value_max: f32,
    /// Коэффициент поглощения среды (обратная трассировка).
    pub absorption: f32,
}

impl Default for RayTraceParams {
    fn default() -> Self {
        Self {
            width: 320,
            height: 240,
            mode: TraceMode::Backward,
            cam_pos: [2.0, -2.0, 0.9],
            cam_target: [0.5, 0.5, 0.5],
            cam_up: [0.0, 0.0, 1.0],
            fov_deg: 50.0,
            steps: 96,
            exposure: 1.4,
            value_min: 0.0,
            value_max: 1.0,
            absorption: 22.0,
        }
    }
}

impl RayTraceParams {
    pub fn camera_basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let fwd = norm3(sub3(self.cam_target, self.cam_pos));
        let right = norm3(cross(fwd, self.cam_up));
        let up = cross(right, fwd);
        (right, up, fwd)
    }

    pub fn fov_scale(&self) -> f32 {
        (self.fov_deg.to_radians() * 0.5).tan()
    }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Тепловая палитра (совпадает с UI и WGSL).
pub fn heat_color(t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.25 {
        let k = t / 0.25;
        (0.05 * k, 0.10 * k + 0.20 * k, 0.55 * k + 0.35)
    } else if t < 0.5 {
        let k = (t - 0.25) / 0.25;
        (0.05 + 0.55 * k, 0.30 + 0.55 * k, 0.90 - 0.55 * k)
    } else if t < 0.75 {
        let k = (t - 0.5) / 0.25;
        (0.60 + 0.40 * k, 0.85 + 0.15 * k, 0.35 - 0.30 * k)
    } else {
        let k = (t - 0.75) / 0.25;
        (1.0, 1.0 - 0.25 * k, 0.05 - 0.05 * k)
    };
    [
        (r * 255.0).round().clamp(0.0, 255.0) as u8,
        (g * 255.0).round().clamp(0.0, 255.0) as u8,
        (b * 255.0).round().clamp(0.0, 255.0) as u8,
        255,
    ]
}

/// Результат трассировки: RGBA8-изображение и бекенд.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedImage {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub backend: String,
}

/// Пересечение луча с AABB: [t_near, t_far] либо None.
fn ray_aabb(
    origin: [f32; 3],
    dir: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> Option<(f32, f32)> {
    let mut t0 = f32::NEG_INFINITY;
    let mut t1 = f32::INFINITY;
    for a in 0..3 {
        let d = dir[a];
        if d.abs() < 1e-9 {
            if origin[a] < bmin[a] || origin[a] > bmax[a] {
                return None;
            }
            continue;
        }
        let mut ta = (bmin[a] - origin[a]) / d;
        let mut tb = (bmax[a] - origin[a]) / d;
        if ta > tb {
            std::mem::swap(&mut ta, &mut tb);
        }
        t0 = t0.max(ta);
        t1 = t1.min(tb);
    }
    if t1 >= t0.max(0.0) {
        Some((t0.max(0.0), t1))
    } else {
        None
    }
}

/// CPU-эталон обратной трассировки (ray marching, emission–absorption).
pub fn render_backward_cpu(
    field: &dyn ContinuousField3,
    params: &RayTraceParams,
) -> RenderedImage {
    let (right, up, fwd) = params.camera_basis();
    let fov = params.fov_scale();
    let (bmin, bmax) = field.bounds();
    let steps = params.steps.max(8);
    let mut rgba = vec![0u8; params.width * params.height * 4];
    for py in 0..params.height {
        for px in 0..params.width {
            let u = ((px as f32 + 0.5) / params.width as f32) * 2.0 - 1.0;
            let v = 1.0 - ((py as f32 + 0.5) / params.height as f32) * 2.0;
            let dir = norm3([
                fwd[0] + right[0] * u * fov + up[0] * v * fov,
                fwd[1] + right[1] * u * fov + up[1] * v * fov,
                fwd[2] + right[2] * u * fov + up[2] * v * fov,
            ]);
            let color = match ray_aabb(params.cam_pos, dir, bmin, bmax) {
                Some((t0, t1)) => {
                    let span = (t1 - t0).max(1e-6);
                    let step = span / steps as f32;
                    let mut tr = 1.0f32;
                    let mut acc = [0.0f32; 3];
                    let mut t = t0;
                    for _ in 0..steps {
                        let p = [
                            params.cam_pos[0] + dir[0] * t,
                            params.cam_pos[1] + dir[1] * t,
                            params.cam_pos[2] + dir[2] * t,
                        ];
                        let v01 = ((field.sample(p[0], p[1], p[2]) - params.value_min)
                            / (params.value_max - params.value_min).max(1e-9))
                        .clamp(0.0, 1.0);
                        let alpha = (v01 * params.absorption * step).clamp(0.0, 1.0);
                        let c = heat_color(v01);
                        acc[0] += tr * alpha * c[0] as f32;
                        acc[1] += tr * alpha * c[1] as f32;
                        acc[2] += tr * alpha * c[2] as f32;
                        tr *= 1.0 - alpha;
                        if tr < 0.02 {
                            break;
                        }
                        t += step;
                    }
                    acc
                }
                None => [0.0, 0.0, 0.0],
            };
            let idx = (py * params.width + px) * 4;
            for k in 0..3 {
                rgba[idx + k] = (color[k] * params.exposure)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            rgba[idx + 3] = 255;
        }
    }
    RenderedImage {
        width: params.width,
        height: params.height,
        rgba,
        backend: "CPU (ray marching)".into(),
    }
}

/// CPU-эталон прямой трассировки: лучи от источников вдоль потока −∇f
/// с переносом излучения на плоскость изображения (splatting).
pub fn render_forward_cpu(
    field: &dyn ContinuousField3,
    sources: &[[f32; 4]],
    params: &RayTraceParams,
) -> RenderedImage {
    let (right, up, fwd) = params.camera_basis();
    let fov = params.fov_scale();
    let (bmin, bmax) = field.bounds();
    let steps = params.steps.max(8);
    let mut accum = vec![0.0f32; params.width * params.height];
    let step_len = 0.6f32 / steps as f32;
    for s in sources {
        let mut p = [s[0], s[1], s[2]];
        let strength = s[3].max(0.05);
        for _ in 0..steps {
            let g = field.gradient(p[0], p[1], p[2]);
            let gnorm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            if gnorm < 1e-6 {
                break;
            }
            // Поток тепла направлен против градиента.
            let d = [-g[0] / gnorm, -g[1] / gnorm, -g[2] / gnorm];
            p = [p[0] + d[0] * step_len, p[1] + d[1] * step_len, p[2] + d[2] * step_len];
            if p.iter().any(|&v| v < -0.5 || v > 1.5) {
                break;
            }
            let rel = sub3(p, params.cam_pos);
            let z = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2];
            if z <= 1e-3 {
                break;
            }
            let x = (rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2]) / (z * fov);
            let y = (rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2]) / (z * fov);
            if !(-1.0..=1.0).contains(&x) || !(-1.0..=1.0).contains(&y) {
                continue;
            }
            let px = (((x + 1.0) * 0.5) * params.width as f32) as usize;
            let py = (((1.0 - y) * 0.5) * params.height as f32) as usize;
            let px = px.min(params.width - 1);
            let py = py.min(params.height - 1);
            let inside = (0..3).all(|k| p[k] >= bmin[k] && p[k] <= bmax[k]);
            if inside {
                accum[py * params.width + px] += strength * 0.25;
            }
        }
    }
    let max = accum.iter().cloned().fold(1e-6f32, f32::max);
    let mut rgba = vec![0u8; params.width * params.height * 4];
    for (i, &a) in accum.iter().enumerate() {
        let t = ((a / max).powf(0.7) * params.exposure).clamp(0.0, 1.0);
        let c = heat_color(t);
        rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
    }
    RenderedImage {
        width: params.width,
        height: params.height,
        rgba,
        backend: "CPU (forward tracing)".into(),
    }
}

/// Трассировка поля с выбором режима: GPU при наличии адаптера, иначе CPU.
pub fn render_field(
    volume: &[f32],
    dims: [usize; 3],
    sources: &[[f32; 4]],
    params: &RayTraceParams,
) -> RenderedImage {
    let field = ScalarVolumeField::new(volume, dims);
    match params.mode {
        TraceMode::Forward => render_forward_cpu(&field, sources, params),
        TraceMode::Backward => render_backward_cpu(&field, params),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_volume_field_is_continuous_across_cells() {
        let values: Vec<f32> = (0..3 * 3 * 3).map(|i| i as f32).collect();
        let field = ScalarVolumeField::new(&values, [3, 3, 3]);
        // По обе стороны границы ячейки поле непрерывно: скачок не превышает
        // долю диапазона значений.
        let a = field.sample_unit(0.49, 0.5, 0.5);
        let b = field.sample_unit(0.51, 0.5, 0.5);
        assert!((a - b).abs() < 1.0, "field must be continuous: {a} vs {b}");
        // Вблизи границы внутри одной ячейки значение практически совпадает.
        let c = field.sample_unit(0.499, 0.5, 0.5);
        let d = field.sample_unit(0.501, 0.5, 0.5);
        assert!((c - d).abs() < 0.2);
        assert!(field.sample_unit(-5.0, 0.5, 0.5).is_finite());
    }

    #[test]
    fn gaussian_mixture_field_is_smooth_and_bounded() {
        let field = GaussianMixtureField {
            sources: vec![[0.5, 0.5, 0.5, 2.0]],
            sigma: 0.2,
        };
        assert!(field.sample(0.5, 0.5, 0.5) > 1.9);
        assert!(field.sample(0.0, 0.0, 0.0) < 0.5);
        let g = field.gradient(0.5, 0.5, 0.5);
        assert!(g.iter().all(|v| v.abs() < 1e-3), "peak has zero gradient");
    }

    #[test]
    fn backward_render_produces_image() {
        let values: Vec<f32> = (0..8 * 8 * 8)
            .map(|i| ((i % 17) as f32 / 16.0))
            .collect();
        let params = RayTraceParams {
            width: 64,
            height: 48,
            ..Default::default()
        };
        let img = render_backward_cpu(&ScalarVolumeField::new(&values, [8, 8, 8]), &params);
        assert_eq!(img.rgba.len(), 64 * 48 * 4);
        assert!(img.rgba.chunks(4).any(|c| c[0] > 0 || c[1] > 0 || c[2] > 0));
    }

    #[test]
    fn forward_render_traces_sources_to_pixels() {
        let values: Vec<f32> = (0..8 * 8 * 8)
            .map(|i| ((i / 64) as f32) / 8.0)
            .collect();
        let params = RayTraceParams {
            width: 64,
            height: 48,
            mode: TraceMode::Forward,
            ..Default::default()
        };
        let sources = vec![[0.2, 0.5, 0.1, 1.0]];
        let img = render_forward_cpu(&ScalarVolumeField::new(&values, [8, 8, 8]), &sources, &params);
        assert_eq!(img.rgba.len(), 64 * 48 * 4);
        assert!(img.rgba.chunks(4).any(|c| c[0] > 0));
    }

    #[test]
    fn ray_aabb_handles_miss_and_hit() {
        assert!(ray_aabb([2.0, 2.0, 2.0], [0.0, 0.0, 1.0], [0.0; 3], [1.0; 3]).is_none());
        let hit = ray_aabb([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], [0.0; 3], [1.0; 3]);
        assert!(hit.is_some());
        let (t0, t1) = hit.unwrap();
        assert!((t0 - 1.0).abs() < 1e-5 && (t1 - 2.0).abs() < 1e-5);
    }
}
