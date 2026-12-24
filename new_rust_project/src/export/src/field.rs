//! Экспорт карт физических полей: двумерные сечения, цветовая шкала,
//! векторные «ячейки» и растровые изображения высокого разрешения.
//!
//! Сечение задаётся значениями `values[row * width + column]`, где строка 0
//! соответствует нижней границе `y_range`, столбец 0 — левой границе
//! `x_range`. Такая ориентация совпадает с физическими осями приборов
//! (y и z растут вверх) и не переворачивает карту при экспорте.

use std::sync::Arc;

use crate::color::{Color, Colormap, Rect};
use crate::error::{ExportError, Result};
use crate::figure::{format_number, format_sci};
use crate::font::FontEngine;
use crate::image::RgbaImage;
use crate::scene::{HAlign, Point, Scene, TextItem, VAlign};

const MM_PER_PT: f32 = 25.4 / 72.0;

/// Двумерное сечение поля.
#[derive(Debug, Clone)]
pub struct FieldMap {
    pub title: String,
    pub subtitle: String,
    pub x_label: String,
    pub y_label: String,
    /// Подпись цветовой шкалы, например «T [K]».
    pub z_label: String,
    pub width: usize,
    pub height: usize,
    /// Значения в порядке `[row * width + column]`, строка 0 — низ.
    pub values: Vec<f64>,
    pub log_scale: bool,
    pub colormap: Colormap,
    pub value_min: Option<f64>,
    pub value_max: Option<f64>,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub show_axes: bool,
    pub show_colorbar: bool,
}

impl FieldMap {
    pub fn new(
        title: impl Into<String>,
        x_label: impl Into<String>,
        y_label: impl Into<String>,
        z_label: impl Into<String>,
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self> {
        if width == 0 || height == 0 || values.len() != width * height {
            return Err(ExportError::Data(format!(
                "карта поля: {}×{}, значений {}",
                width,
                height,
                values.len()
            )));
        }
        Ok(Self {
            title: title.into(),
            subtitle: String::new(),
            x_label: x_label.into(),
            y_label: y_label.into(),
            z_label: z_label.into(),
            width,
            height,
            values,
            log_scale: false,
            colormap: Colormap::Viridis,
            value_min: None,
            value_max: None,
            x_range: (0.0, (width.saturating_sub(1)).max(1) as f64),
            y_range: (0.0, (height.saturating_sub(1)).max(1) as f64),
            show_axes: true,
            show_colorbar: true,
        })
    }

    /// Развернуть строки (если исходный массив хранился сверху вниз).
    pub fn flipped_rows(mut self) -> Self {
        let mut out = vec![0.0; self.values.len()];
        for row in 0..self.height {
            let src = (self.height - 1 - row) * self.width;
            let dst = row * self.width;
            out[dst..dst + self.width].copy_from_slice(&self.values[src..src + self.width]);
        }
        self.values = out;
        self
    }

    pub fn display_value(&self, value: f64) -> f64 {
        if self.log_scale {
            value.max(1e-300).log10()
        } else {
            value
        }
    }

    /// Диапазон отображаемых значений и нормировка.
    pub fn display_range(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &self.values {
            if v.is_finite() {
                let d = self.display_value(v);
                if d.is_finite() {
                    lo = lo.min(d);
                    hi = hi.max(d);
                }
            }
        }
        if let Some(v) = self.value_min {
            lo = self.display_value(v);
        }
        if let Some(v) = self.value_max {
            hi = self.display_value(v);
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else if (hi - lo).abs() < 1e-300 {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    }

    fn normalized(&self, value: f64, lo: f64, hi: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        if self.log_scale && value <= 0.0 {
            return None;
        }
        let d = self.display_value(value);
        if !d.is_finite() {
            return None;
        }
        Some(((d - lo) / (hi - lo).max(1e-300)).clamp(0.0, 1.0))
    }
}

/// Способ отрисовки карты в векторных форматах.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldRenderMode {
    /// Истинно векторные прямоугольники (квантование по 256 уровням,
    /// горизонтальное объединение одинаковых цветов).
    VectorCells,
    /// Растровая карта, встроенная в SVG/PDF/EPS (меньше размер файла,
    /// плавные градиенты).
    EmbeddedRaster,
}

impl FieldRenderMode {
    pub fn label_ru(&self) -> &'static str {
        match self {
            Self::VectorCells => "Векторные ячейки",
            Self::EmbeddedRaster => "Встроенный растр",
        }
    }
}

/// Параметры оформления карты поля.
#[derive(Debug, Clone)]
pub struct FieldOptions {
    pub width_mm: f32,
    pub height_mm: f32,
    pub dpi: u32,
    pub title_pt: f32,
    pub label_pt: f32,
    pub tick_pt: f32,
    pub show_grid: bool,
    pub mode: FieldRenderMode,
    /// Максимальное число векторных прямоугольников (защита от гигантских SVG).
    pub max_vector_cells: usize,
}

impl Default for FieldOptions {
    fn default() -> Self {
        Self {
            width_mm: 120.0,
            height_mm: 100.0,
            dpi: 600,
            title_pt: 9.0,
            label_pt: 8.0,
            tick_pt: 7.0,
            show_grid: false,
            mode: FieldRenderMode::VectorCells,
            max_vector_cells: 250_000,
        }
    }
}

/// Построить сцену карты поля.
pub fn build_field_scene(
    field: &FieldMap,
    opts: &FieldOptions,
    font: &FontEngine,
) -> Result<Scene> {
    let (lo, hi) = field.display_range();
    let width = opts.width_mm.max(40.0);
    let height = opts.height_mm.max(30.0);
    let tick_h = opts.tick_pt * MM_PER_PT;
    let label_h = opts.label_pt * MM_PER_PT;
    let title_h = if field.title.trim().is_empty() {
        0.0
    } else {
        opts.title_pt * MM_PER_PT
    };
    let colorbar = field.show_colorbar;
    let left = if field.show_axes { 18.0 } else { 2.0 };
    let right = if colorbar { 24.0 } else { 2.0 };
    let top = (title_h + 7.0).max(5.0);
    let bottom = if field.show_axes {
        (tick_h + label_h + 7.0).max(12.0)
    } else {
        2.0
    };
    let plot = Rect::new(
        left,
        top,
        (width - left - right).max(10.0),
        (height - top - bottom).max(10.0),
    );
    let mut scene = Scene::new(width, height, Color::WHITE);

    // Фон области (для прозрачных/нефинитных значений).
    scene.rect_filled(plot, Color::rgb(250, 250, 250));

    match opts.mode {
        FieldRenderMode::VectorCells => {
            // Слишком подробную карту честнее отдать встроенным растром,
            // чем получить SVG/PDF на сотни мегабайт или обрезанную карту.
            if count_vector_runs(field, lo, hi, opts.max_vector_cells) > opts.max_vector_cells {
                let image = render_field_image(field, plot, lo, hi, opts.dpi.min(1200));
                scene.image(plot, Arc::new(image));
            } else {
                draw_vector_cells(&mut scene, field, plot, lo, hi, opts);
            }
        }
        FieldRenderMode::EmbeddedRaster => {
            let image = render_field_image(field, plot, lo, hi, opts.dpi.min(1200));
            scene.image(plot, Arc::new(image));
        }
    }

    // Рамка области.
    scene.rect_stroked(plot, Color::BLACK, 0.25);

    if field.show_axes {
        draw_axes(&mut scene, field, plot, font, tick_h, label_h);
    }
    if colorbar {
        draw_colorbar(&mut scene, field, plot, lo, hi, font, tick_h, label_h);
    }

    if !field.title.trim().is_empty() {
        let mut title = TextItem::new(
            Point::new(width * 0.5, 1.5),
            field.title.clone(),
            title_h,
            Color::BLACK,
        );
        title.h_align = HAlign::Center;
        title.v_align = VAlign::Top;
        scene.text(title);
    }
    if !field.subtitle.trim().is_empty() {
        let mut sub = TextItem::new(
            Point::new(width * 0.5, title_h + 4.0),
            field.subtitle.clone(),
            (opts.label_pt * 0.9) * MM_PER_PT,
            Color::rgb(70, 70, 70),
        );
        sub.h_align = HAlign::Center;
        sub.v_align = VAlign::Top;
        scene.text(sub);
    }

    Ok(scene)
}

fn count_vector_runs(field: &FieldMap, lo: f64, hi: f64, limit: usize) -> usize {
    let quantize = |value: f64| -> Option<u8> {
        field
            .normalized(value, lo, hi)
            .map(|t| (t * 255.0).round().clamp(0.0, 255.0) as u8)
    };
    let mut count = 0usize;
    for row in 0..field.height {
        let mut col = 0usize;
        while col < field.width {
            let Some(level) = quantize(field.values[row * field.width + col]) else {
                col += 1;
                continue;
            };
            let mut end = col + 1;
            while end < field.width {
                match quantize(field.values[row * field.width + end]) {
                    Some(next) if next == level => end += 1,
                    _ => break,
                }
            }
            count += 1;
            if count > limit {
                return count;
            }
            col = end;
        }
    }
    count
}

fn draw_vector_cells(
    scene: &mut Scene,
    field: &FieldMap,
    plot: Rect,
    lo: f64,
    hi: f64,
    opts: &FieldOptions,
) {
    // Квантуем цвет в 256 уровней, чтобы объединять горизонтальные пробеги.
    let quantize = |value: f64| -> Option<u8> {
        field
            .normalized(value, lo, hi)
            .map(|t| (t * 255.0).round().clamp(0.0, 255.0) as u8)
    };
    let mut total_cells = 0usize;
    let cell_w = plot.w / field.width.max(1) as f32;
    let cell_h = plot.h / field.height.max(1) as f32;
    // Строка 0 — низ, поэтому рисуем снизу вверх.
    for row in 0..field.height {
        let y_top = plot.bottom() - (row + 1) as f32 * cell_h;
        let mut col = 0usize;
        while col < field.width {
            let value = field.values[row * field.width + col];
            let Some(level) = quantize(value) else {
                col += 1;
                continue;
            };
            let mut end = col + 1;
            while end < field.width {
                match quantize(field.values[row * field.width + end]) {
                    Some(next) if next == level => end += 1,
                    _ => break,
                }
            }
            let color = field.colormap.sample(level as f32 / 255.0);
            let rect = Rect::new(
                plot.x + col as f32 * cell_w,
                y_top,
                (end - col) as f32 * cell_w,
                cell_h.max(0.01),
            );
            scene.rect_filled(rect, color);
            total_cells += 1;
            col = end;
            if total_cells > opts.max_vector_cells {
                // Слишком подробная карта: прекращаем векторную заливку,
                // чтобы не получить файл в сотни мегабайт.
                return;
            }
        }
    }
}

fn render_field_image(field: &FieldMap, plot: Rect, lo: f64, hi: f64, dpi: u32) -> RgbaImage {
    let px_per_mm = dpi as f32 / 25.4;
    let w = (plot.w * px_per_mm).round().clamp(1.0, 12_000.0) as usize;
    let h = (plot.h * px_per_mm).round().clamp(1.0, 12_000.0) as usize;
    let mut img = RgbaImage::new(w, h, Color::rgb(250, 250, 250));
    for py in 0..h {
        // py=0 — верх изображения; row=height-1 — верх карты.
        let v = 1.0 - (py as f32 + 0.5) / h as f32;
        let fy = v * (field.height.saturating_sub(1)) as f32;
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(field.height.saturating_sub(1));
        let ty = fy - y0 as f32;
        for px in 0..w {
            let u = (px as f32 + 0.5) / w as f32;
            let fx = u * (field.width.saturating_sub(1)) as f32;
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(field.width.saturating_sub(1));
            let tx = fx - x0 as f32;
            let idx = |x: usize, y: usize| y * field.width + x;
            let sample = |x: usize, y: usize| field.values[idx(x, y)];
            let v00 = field.normalized(sample(x0, y0), lo, hi);
            let v10 = field.normalized(sample(x1, y0), lo, hi);
            let v01 = field.normalized(sample(x0, y1), lo, hi);
            let v11 = field.normalized(sample(x1, y1), lo, hi);
            let color = match (v00, v10, v01, v11) {
                (Some(a), Some(b), Some(c), Some(d)) => {
                    let top = a + (b - a) * tx as f64;
                    let bottom = c + (d - c) * tx as f64;
                    let t = (top + (bottom - top) * ty as f64) as f32;
                    field.colormap.sample(t)
                }
                _ => {
                    // Любой из углов нефинитен/неположителен на лог-шкале:
                    // берём ближайший корректный.
                    [v00, v10, v01, v11]
                        .into_iter()
                        .flatten()
                        .next()
                        .map(|t| field.colormap.sample(t as f32))
                        .unwrap_or(Color::rgb(250, 250, 250))
                }
            };
            img.set_pixel(px, py, color);
        }
    }
    img
}

fn draw_axes(
    scene: &mut Scene,
    field: &FieldMap,
    plot: Rect,
    font: &FontEngine,
    tick_h: f32,
    label_h: f32,
) {
    let (x0, x1) = field.x_range;
    let (y0, y1) = field.y_range;
    let x_ticks = nice_ticks(x0, x1, 6);
    let y_ticks = nice_ticks(y0, y1, 6);
    let tick_len = 1.5;
    for (value, label) in &x_ticks {
        let t = ((value - x0) / (x1 - x0).max(1e-300)).clamp(0.0, 1.0) as f32;
        let x = plot.x + t * plot.w;
        scene.line(
            Point::new(x, plot.bottom()),
            Point::new(x, plot.bottom() + tick_len),
            Color::BLACK,
            0.23,
        );
        let mut text = TextItem::new(
            Point::new(x, plot.bottom() + tick_len + 1.0),
            label.clone(),
            tick_h,
            Color::BLACK,
        );
        text.h_align = HAlign::Center;
        text.v_align = VAlign::Top;
        scene.text(text);
    }
    for (value, label) in &y_ticks {
        let t = ((value - y0) / (y1 - y0).max(1e-300)).clamp(0.0, 1.0) as f32;
        let y = plot.bottom() - t * plot.h;
        scene.line(
            Point::new(plot.x - tick_len, y),
            Point::new(plot.x, y),
            Color::BLACK,
            0.23,
        );
        let mut text = TextItem::new(
            Point::new(plot.x - tick_len - 1.0, y),
            label.clone(),
            tick_h,
            Color::BLACK,
        );
        text.h_align = HAlign::Right;
        text.v_align = VAlign::Middle;
        scene.text(text);
    }
    let mut x_label = TextItem::new(
        Point::new(plot.center().0, plot.bottom() + tick_h + 6.0),
        field.x_label.clone(),
        label_h,
        Color::BLACK,
    );
    x_label.h_align = HAlign::Center;
    x_label.v_align = VAlign::Top;
    scene.text(x_label);
    let mut y_label = TextItem::new(
        Point::new(1.5, plot.center().1),
        field.y_label.clone(),
        label_h,
        Color::BLACK,
    );
    y_label.h_align = HAlign::Center;
    y_label.v_align = VAlign::Middle;
    y_label.rotation_deg = -90.0;
    scene.text(y_label);
    let _ = font;
}

fn draw_colorbar(
    scene: &mut Scene,
    field: &FieldMap,
    plot: Rect,
    lo: f64,
    hi: f64,
    font: &FontEngine,
    tick_h: f32,
    label_h: f32,
) {
    let bar_w = 5.0;
    let bar_x = plot.right() + 11.0;
    let bar = Rect::new(bar_x, plot.y, bar_w, plot.h);
    let bands = 128usize;
    for i in 0..bands {
        let t0 = i as f32 / bands as f32;
        let t1 = (i + 1) as f32 / bands as f32;
        let color = field.colormap.sample((t0 + t1) * 0.5);
        let y = bar.bottom() - t1 * bar.h;
        scene.rect_filled(
            Rect::new(bar.x, y, bar.w, bar.h / bands as f32 + 0.02),
            color,
        );
    }
    scene.rect_stroked(bar, Color::BLACK, 0.2);
    // Подписи шкалы.
    let ticks = if field.log_scale {
        log_ticks_for(lo, hi)
    } else {
        nice_ticks(lo, hi, 5)
    };
    for (value, label) in ticks {
        let t = ((value - lo) / (hi - lo).max(1e-300)).clamp(0.0, 1.0) as f32;
        let y = bar.bottom() - t * bar.h;
        scene.line(
            Point::new(bar.right(), y),
            Point::new(bar.right() + 1.2, y),
            Color::BLACK,
            0.2,
        );
        let mut text = TextItem::new(
            Point::new(bar.right() + 2.0, y),
            label,
            tick_h,
            Color::BLACK,
        );
        text.h_align = HAlign::Left;
        text.v_align = VAlign::Middle;
        scene.text(text);
    }
    let mut label = TextItem::new(
        Point::new(bar.center().0, plot.y - 2.0),
        field.z_label.clone(),
        label_h,
        Color::BLACK,
    );
    label.h_align = HAlign::Center;
    label.v_align = VAlign::Bottom;
    scene.text(label);
    let _ = font;
}

fn nice_ticks(min: f64, max: f64, target: usize) -> Vec<(f64, String)> {
    let span = (max - min).abs();
    if !span.is_finite() || span <= 0.0 {
        return vec![(min, format_number(min, 1.0))];
    }
    let raw = span / target.max(2) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = if norm < 1.5 {
        mag
    } else if norm < 3.0 {
        2.0 * mag
    } else if norm < 7.0 {
        5.0 * mag
    } else {
        10.0 * mag
    };
    let start = (min / step).ceil() * step;
    let end = (max / step).floor() * step;
    let mut out = Vec::new();
    let mut v = start;
    let mut guard = 0;
    while v <= end + step * 1e-6 && guard < 100 {
        out.push((v, format_number(v, step)));
        v += step;
        guard += 1;
    }
    if out.is_empty() {
        out.push(((min + max) * 0.5, format_number((min + max) * 0.5, step)));
    }
    out
}

fn log_ticks_for(lo: f64, hi: f64) -> Vec<(f64, String)> {
    let e0 = lo.floor() as i32;
    let e1 = hi.ceil() as i32;
    let mut out = Vec::new();
    for e in e0..=e1 {
        let t = e as f64;
        if t >= lo && t <= hi {
            out.push((t, format!("10{}", superscript(e))));
        }
    }
    if out.is_empty() {
        out.push(((lo + hi) * 0.5, format_sci(10f64.powf((lo + hi) * 0.5))));
    }
    out
}

fn superscript(n: i32) -> String {
    let mut out = String::new();
    if n < 0 {
        out.push('⁻');
    }
    for ch in n.abs().to_string().chars() {
        out.push(match ch {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            other => other,
        });
    }
    out
}

/// Извлечь XY-сечение (фиксированный z) из 3D-объёма с индексацией
/// `(ix * ny + iy) * nz + iz`.
pub fn slice_xy(volume: &[f64], shape: [usize; 3], iz: usize) -> Result<FieldMap> {
    let [nx, ny, nz] = shape;
    if nx == 0 || ny == 0 || nz == 0 || volume.len() < nx * ny * nz {
        return Err(ExportError::Data("некорректный объём поля".into()));
    }
    let iz = iz.min(nz - 1);
    let mut values = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            values.push(volume[(ix * ny + iy) * nz + iz]);
        }
    }
    FieldMap::new("", "x", "y", "", nx, ny, values)
}

/// Извлечь XZ-сечение (фиксированный y).
pub fn slice_xz(volume: &[f64], shape: [usize; 3], iy: usize) -> Result<FieldMap> {
    let [nx, ny, nz] = shape;
    if nx == 0 || ny == 0 || nz == 0 || volume.len() < nx * ny * nz {
        return Err(ExportError::Data("некорректный объём поля".into()));
    }
    let iy = iy.min(ny - 1);
    let mut values = Vec::with_capacity(nx * nz);
    for iz in 0..nz {
        for ix in 0..nx {
            values.push(volume[(ix * ny + iy) * nz + iz]);
        }
    }
    FieldMap::new("", "x", "z", "", nx, nz, values)
}

/// Извлечь YZ-сечение (фиксированный x).
pub fn slice_yz(volume: &[f64], shape: [usize; 3], ix: usize) -> Result<FieldMap> {
    let [nx, ny, nz] = shape;
    if nx == 0 || ny == 0 || nz == 0 || volume.len() < nx * ny * nz {
        return Err(ExportError::Data("некорректный объём поля".into()));
    }
    let ix = ix.min(nx - 1);
    let mut values = Vec::with_capacity(ny * nz);
    for iz in 0..nz {
        for iy in 0..ny {
            values.push(volume[(ix * ny + iy) * nz + iz]);
        }
    }
    FieldMap::new("", "y", "z", "", ny, nz, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Item;

    fn demo_map() -> FieldMap {
        let w = 24;
        let h = 16;
        let mut values = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / (w - 1) as f64;
                let fy = y as f64 / (h - 1) as f64;
                values.push((fx - 0.5).powi(2) + (fy - 0.5).powi(2));
            }
        }
        FieldMap::new("T(x,y)", "x [мкм]", "y [мкм]", "T [K]", w, h, values).unwrap()
    }

    #[test]
    fn builds_vector_and_raster_scenes() {
        let font = FontEngine::bundled().unwrap();
        let map = demo_map();
        let mut opts = FieldOptions::default();
        opts.width_mm = 120.0;
        opts.height_mm = 90.0;
        let vector = build_field_scene(&map, &opts, &font).unwrap();
        assert!(vector.items.iter().any(|i| matches!(i, Item::Rect { .. })));
        opts.mode = FieldRenderMode::EmbeddedRaster;
        let raster = build_field_scene(&map, &opts, &font).unwrap();
        assert!(raster.items.iter().any(|i| matches!(i, Item::Image { .. })));
    }

    #[test]
    fn oversized_vector_map_falls_back_to_embedded_raster() {
        let font = FontEngine::bundled().unwrap();
        let mut map = demo_map();
        // Разнообразные значения, чтобы пробеги не схлопнулись.
        for (i, v) in map.values.iter_mut().enumerate() {
            *v = ((i * 37) % 97) as f64;
        }
        let mut opts = FieldOptions {
            max_vector_cells: 4,
            ..Default::default()
        };
        opts.mode = FieldRenderMode::VectorCells;
        let scene = build_field_scene(&map, &opts, &font).unwrap();
        assert!(scene.items.iter().any(|i| matches!(i, Item::Image { .. })));
    }

    #[test]
    fn slices_preserve_dimensions() {
        let shape = [4, 3, 2];
        let volume: Vec<f64> = (0..4 * 3 * 2).map(|i| i as f64).collect();
        let xy = slice_xy(&volume, shape, 0).unwrap();
        assert_eq!((xy.width, xy.height), (4, 3));
        let xz = slice_xz(&volume, shape, 0).unwrap();
        assert_eq!((xz.width, xz.height), (4, 2));
        let yz = slice_yz(&volume, shape, 0).unwrap();
        assert_eq!((yz.width, yz.height), (3, 2));
    }
}
