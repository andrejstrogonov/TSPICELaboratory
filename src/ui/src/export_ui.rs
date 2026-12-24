//! Экспорт публикационного качества: кривые, карты полей и трассировка лучей
//! во все векторные (SVG/PDF/EPS) и растровые (PNG/TIFF/BMP/PPM/JPEG) форматы.
//!
//! Модуль — часть UI: он знает о рассчитанных кривых, полях и геометрии
//! прибора, но всё построение рисунка делегирует в `tspice_export`.

use std::path::PathBuf;

use egui::RichText;
use tspice_export::{
    encode_image, export_field, export_figure, export_image_figure, safe_file_stem, slice_xy,
    slice_xz, slice_yz, Colormap, DashStyle, ExportFormat, FieldMap, FieldOptions, FieldRenderMode,
    Figure, FigureOptions, FontEngine, ImageFigureOptions, MarkerStyle, RgbaImage, Series,
};

use crate::{curve_group_meta, geometry_for_kind, LabFieldVolume, TspiceWorkbenchApp};

/// Состояние панели экспорта.
#[derive(Debug, Clone)]
pub struct ExportState {
    pub dir: String,
    pub format_index: usize,
    pub dpi: u32,
    pub width_mm: f32,
    pub height_mm: f32,
    pub log_y: bool,
    pub colormap_index: usize,
    pub field_mode_index: usize,
    pub plane_index: usize,
    pub slice_position: f32,
    pub caption: String,
    pub log: Vec<String>,
    pub last_dir: String,
}

impl Default for ExportState {
    fn default() -> Self {
        Self {
            dir: "exports".into(),
            format_index: 0,
            dpi: 600,
            width_mm: 180.0,
            height_mm: 110.0,
            log_y: true,
            colormap_index: 0,
            field_mode_index: 0,
            plane_index: 0,
            slice_position: 0.5,
            caption: "Трассировка лучей: непрерывное распределение поля".into(),
            log: Vec::new(),
            last_dir: String::new(),
        }
    }
}

impl ExportState {
    fn format(&self) -> ExportFormat {
        *ExportFormat::ALL
            .get(self.format_index)
            .unwrap_or(&ExportFormat::Svg)
    }

    fn colormap(&self) -> Colormap {
        *Colormap::ALL
            .get(self.colormap_index)
            .unwrap_or(&Colormap::Viridis)
    }

    fn field_mode(&self) -> FieldRenderMode {
        match self.field_mode_index {
            1 => FieldRenderMode::EmbeddedRaster,
            _ => FieldRenderMode::VectorCells,
        }
    }

    fn push(&mut self, message: impl Into<String>) {
        self.log.push(message.into());
        if self.log.len() > 80 {
            let excess = self.log.len() - 80;
            self.log.drain(0..excess);
        }
    }
}

impl TspiceWorkbenchApp {
    /// Панель экспорта в лабораторной вкладке.
    pub(crate) fn export_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Экспорт публикационного качества (ВАК)")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Каталог:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.export_state.dir)
                            .desired_width(260.0)
                            .hint_text("exports"),
                    );
                    if ui.button("Создать каталог").clicked() {
                        match tspice_export::ensure_dir(&self.export_dir()) {
                            Ok(()) => {
                                let dir = self.export_state.dir.clone();
                                self.export_state.push(format!("Каталог создан: {dir}"));
                            }
                            Err(e) => {
                                self.error = Some(format!("Каталог экспорта: {e}"));
                            }
                        }
                    }
                });
                egui::Grid::new("export_options_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Формат");
                        egui::ComboBox::from_id_source("export_format_combo")
                            .selected_text(self.export_state.format().label_ru())
                            .show_ui(ui, |ui| {
                                for (i, f) in ExportFormat::ALL.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut self.export_state.format_index,
                                        i,
                                        f.label_ru(),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Разрешение (dpi)");
                        egui::ComboBox::from_id_source("export_dpi_combo")
                            .selected_text(format!("{} dpi", self.export_state.dpi))
                            .show_ui(ui, |ui| {
                                for dpi in [150u32, 300, 600, 900, 1200] {
                                    ui.selectable_value(
                                        &mut self.export_state.dpi,
                                        dpi,
                                        format!("{dpi} dpi"),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Размер, мм");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.export_state.width_mm)
                                    .speed(0.5)
                                    .clamp_range(40.0..=420.0)
                                    .suffix(" мм"),
                            );
                            ui.label("×");
                            ui.add(
                                egui::DragValue::new(&mut self.export_state.height_mm)
                                    .speed(0.5)
                                    .clamp_range(30.0..=300.0)
                                    .suffix(" мм"),
                            );
                        });
                        ui.end_row();
                        ui.label("Шаблон");
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("88 мм (1 колонка)").clicked() {
                                self.export_state.width_mm = 88.0;
                                self.export_state.height_mm = 70.0;
                            }
                            if ui.button("120 мм").clicked() {
                                self.export_state.width_mm = 120.0;
                                self.export_state.height_mm = 90.0;
                            }
                            if ui.button("180 мм (2 колонки)").clicked() {
                                self.export_state.width_mm = 180.0;
                                self.export_state.height_mm = 110.0;
                            }
                            if ui.button("240 мм (слайд)").clicked() {
                                self.export_state.width_mm = 240.0;
                                self.export_state.height_mm = 150.0;
                            }
                        });
                        ui.end_row();
                        ui.label("Кривые");
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut self.export_state.log_y, "лог. шкала Id для Id–Vg");
                            if ui.button("Экспортировать все кривые").clicked()
                            {
                                match self.export_curves_action() {
                                    Ok(count) => {
                                        let dir = self.export_state.last_dir.clone();
                                        self.export_state
                                            .push(format!("Кривые: {count} файлов → {dir}"));
                                        self.status = "Экспорт кривых завершён".into();
                                        self.error = None;
                                    }
                                    Err(e) => {
                                        self.export_state.push(format!("Ошибка кривых: {e}"));
                                        self.error = Some(e);
                                    }
                                }
                            }
                        });
                        ui.end_row();
                    });

                ui.separator();
                ui.label(RichText::new("Карты полей").strong());
                if self.lab_fields.is_empty() {
                    ui.small(
                        "Выполните расчёт поля — после этого станут доступны сечения XY/XZ/YZ.",
                    );
                } else {
                    let field_label = self
                        .lab_fields
                        .get(self.lab_field_index)
                        .map(|f| format!("{} [{}]", f.label, f.unit))
                        .unwrap_or_else(|| "—".into());
                    egui::Grid::new("export_field_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(8.0, 4.0))
                        .show(ui, |ui| {
                            ui.label("Поле");
                            ui.label(RichText::new(field_label).monospace());
                            ui.end_row();
                            ui.label("Плоскость");
                            egui::ComboBox::from_id_source("export_plane_combo")
                                .selected_text(
                                    ["XY (z = const)", "XZ (y = const)", "YZ (x = const)"]
                                        [self.export_state.plane_index.min(2)],
                                )
                                .show_ui(ui, |ui| {
                                    for (i, name) in
                                        ["XY (z = const)", "XZ (y = const)", "YZ (x = const)"]
                                            .iter()
                                            .enumerate()
                                    {
                                        ui.selectable_value(
                                            &mut self.export_state.plane_index,
                                            i,
                                            *name,
                                        );
                                    }
                                });
                            ui.end_row();
                            ui.label("Положение сечения");
                            ui.add(
                                egui::Slider::new(&mut self.export_state.slice_position, 0.0..=1.0)
                                    .fixed_decimals(2),
                            );
                            ui.end_row();
                            ui.label("Колормап");
                            egui::ComboBox::from_id_source("export_colormap_combo")
                                .selected_text(self.export_state.colormap().label_ru())
                                .show_ui(ui, |ui| {
                                    for (i, c) in Colormap::ALL.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut self.export_state.colormap_index,
                                            i,
                                            c.label_ru(),
                                        );
                                    }
                                });
                            ui.end_row();
                            ui.label("Векторные поля");
                            egui::ComboBox::from_id_source("export_field_mode_combo")
                                .selected_text(self.export_state.field_mode().label_ru())
                                .show_ui(ui, |ui| {
                                    for (i, m) in [
                                        FieldRenderMode::VectorCells,
                                        FieldRenderMode::EmbeddedRaster,
                                    ]
                                    .iter()
                                    .enumerate()
                                    {
                                        ui.selectable_value(
                                            &mut self.export_state.field_mode_index,
                                            i,
                                            m.label_ru(),
                                        );
                                    }
                                });
                            ui.end_row();
                            ui.label("Экспорт");
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Текущее сечение").clicked() {
                                    match self.export_fields_action(false) {
                                        Ok(count) => {
                                            let dir = self.export_state.last_dir.clone();
                                            self.export_state
                                                .push(format!("Поле: {count} файлов → {dir}"));
                                            self.status = "Экспорт поля завершён".into();
                                            self.error = None;
                                        }
                                        Err(e) => {
                                            self.export_state.push(format!("Ошибка поля: {e}"));
                                            self.error = Some(e);
                                        }
                                    }
                                }
                                if ui.button("Все три сечения").clicked() {
                                    match self.export_fields_action(true) {
                                        Ok(count) => {
                                            let dir = self.export_state.last_dir.clone();
                                            self.export_state
                                                .push(format!("Поле: {count} файлов → {dir}"));
                                            self.status = "Экспорт сечений завершён".into();
                                            self.error = None;
                                        }
                                        Err(e) => {
                                            self.export_state.push(format!("Ошибка поля: {e}"));
                                            self.error = Some(e);
                                        }
                                    }
                                }
                            });
                            ui.end_row();
                        });
                }

                ui.separator();
                ui.label(RichText::new("Трассировка лучей").strong());
                ui.horizontal_wrapped(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.export_state.caption)
                            .desired_width(360.0)
                            .hint_text("подпись рисунка"),
                    );
                    if ui.button("Экспортировать изображение").clicked() {
                        match self.export_raytrace_action() {
                            Ok(path) => {
                                self.export_state
                                    .push(format!("Трассировка: {}", path.display()));
                                self.status = "Экспорт трассировки завершён".into();
                                self.error = None;
                            }
                            Err(e) => {
                                self.export_state.push(format!("Ошибка трассировки: {e}"));
                                self.error = Some(e);
                            }
                        }
                    }
                });
                if !self.export_state.log.is_empty() {
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_source("export_log_scroll")
                        .max_height(120.0)
                        .show(ui, |ui| {
                            for line in &self.export_state.log {
                                ui.label(RichText::new(line).small().monospace());
                            }
                        });
                }
            });
    }

    fn export_dir(&self) -> PathBuf {
        let dir = self.export_state.dir.trim();
        if dir.is_empty() {
            PathBuf::from("exports")
        } else {
            PathBuf::from(dir)
        }
    }

    fn export_font(&self) -> Result<FontEngine, String> {
        FontEngine::bundled().map_err(|e| e.to_string())
    }

    /// Экспорт всех групп кривых; для Id–Vg дополнительно логарифмическая
    /// версия. Возвращает число созданных файлов.
    fn export_curves_action(&mut self) -> Result<usize, String> {
        if self.plots.is_empty() {
            return Err("Нет рассчитанных кривых — выполните расчёт характеристик".into());
        }
        let font = self.export_font()?;
        let format = self.export_state.format();
        let dir = self.export_dir();
        tspice_export::ensure_dir(&dir).map_err(|e| e.to_string())?;
        self.export_state.last_dir = dir.display().to_string();

        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (idx, curve) in self.plots.iter().enumerate() {
            if let Some(group) = groups.iter_mut().find(|(kind, _)| *kind == curve.kind) {
                group.1.push(idx);
            } else {
                groups.push((curve.kind.clone(), vec![idx]));
            }
        }

        let mut written = 0usize;
        for (kind, indices) in &groups {
            let first = &self.plots[indices[0]];
            let (title, x_label, y_label) = curve_group_meta(kind, first);
            let mut figure = Figure::new(title, x_label, y_label);
            let mut log_figure = Figure::new(
                format!("{} (логарифмическая шкала)", self.plots[indices[0]].label),
                first.x_name.clone(),
                format!("log₁₀({})", first.y_name),
            );
            let mut all_positive = true;
            for (series_idx, &plot_idx) in indices.iter().enumerate() {
                let curve = &self.plots[plot_idx];
                let points: Vec<[f64; 2]> = curve
                    .x
                    .iter()
                    .zip(curve.y.iter())
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                    .map(|(&x, &y)| [x, y])
                    .collect();
                if points.is_empty() {
                    continue;
                }
                if points.iter().any(|p| p[1] <= 0.0) {
                    all_positive = false;
                }
                let mut series = Series::new(curve.label.clone(), points.clone());
                series.color = tspice_export::color::SERIES_PALETTE
                    [series_idx % tspice_export::color::SERIES_PALETTE.len()];
                series.dash = [
                    DashStyle::Solid,
                    DashStyle::Dashed,
                    DashStyle::DashDot,
                    DashStyle::Dotted,
                    DashStyle::LongDash,
                ][series_idx % 5]
                    .pattern_mm(series.width_mm);
                series.marker = MarkerStyle::None;
                figure.add_series(series.clone());
                let log_points: Vec<[f64; 2]> = points
                    .iter()
                    .filter(|p| p[1] > 0.0)
                    .map(|p| [p[0], p[1].log10()])
                    .collect();
                if !log_points.is_empty() {
                    let mut log_series = Series::new(curve.label.clone(), log_points);
                    log_series.color = series.color;
                    log_series.dash = series.dash.clone();
                    log_figure.add_series(log_series);
                }
            }
            if figure.series.is_empty() {
                continue;
            }
            let options = self.figure_options(figure.series.len());
            let linear_name = dir.join(format!(
                "curves_{}.{}",
                safe_file_stem(kind),
                format.extension()
            ));
            let data =
                export_figure(&figure, &options, format, &font).map_err(|e| e.to_string())?;
            tspice_export::write_file(&linear_name, &data).map_err(|e| e.to_string())?;
            written += 1;

            if kind == "idvg"
                && self.export_state.log_y
                && all_positive
                && !log_figure.series.is_empty()
            {
                let mut options = options.clone();
                options.show_legend = log_figure.series.len() > 1;
                let log_name = dir.join(format!(
                    "curves_{}_log.{}",
                    safe_file_stem(kind),
                    format.extension()
                ));
                let data = export_figure(&log_figure, &options, format, &font)
                    .map_err(|e| e.to_string())?;
                tspice_export::write_file(&log_name, &data).map_err(|e| e.to_string())?;
                written += 1;
            }
        }
        if written == 0 {
            return Err("Не удалось построить ни одной группы кривых".into());
        }
        Ok(written)
    }

    fn figure_options(&self, series_count: usize) -> FigureOptions {
        let mut options = if self.export_state.width_mm <= 95.0 {
            FigureOptions::single_column()
        } else if self.export_state.width_mm >= 220.0 {
            FigureOptions::presentation()
        } else {
            FigureOptions::double_column()
        };
        options.width_mm = self.export_state.width_mm;
        options.height_mm = self.export_state.height_mm;
        options.dpi = self.export_state.dpi;
        options.show_legend = series_count > 1;
        options
    }

    /// Экспорт сечений выбранного поля. `all_planes` — XY, XZ и YZ сразу.
    fn export_fields_action(&mut self, all_planes: bool) -> Result<usize, String> {
        let Some(volume) = self.lab_fields.get(self.lab_field_index) else {
            return Err("Нет полей — выполните расчёт".into());
        };
        if volume.values.len() < volume.total_nodes() {
            return Err("Объём поля неполон".into());
        }
        let font = self.export_font()?;
        let format = self.export_state.format();
        let dir = self.export_dir();
        tspice_export::ensure_dir(&dir).map_err(|e| e.to_string())?;
        self.export_state.last_dir = dir.display().to_string();
        let geometry = geometry_for_kind(self.device.kind);
        let bbox = geometry.bounding_box_nm;
        let positions: Vec<usize> = if all_planes {
            vec![0, 1, 2]
        } else {
            vec![self.export_state.plane_index.min(2)]
        };
        let mut written = 0usize;
        for plane in positions {
            let (plane_name, map) = self.field_map_for_plane(volume, plane, bbox)?;
            let mut options = FieldOptions::default();
            options.width_mm = self.export_state.width_mm;
            options.height_mm = self.export_state.height_mm;
            options.dpi = self.export_state.dpi;
            options.mode = if format.is_vector() {
                self.export_state.field_mode()
            } else {
                FieldRenderMode::EmbeddedRaster
            };
            let data = export_field(&map, &options, format, &font).map_err(|e| e.to_string())?;
            let path = dir.join(format!(
                "field_{}_{}.{}",
                safe_file_stem(&volume.kind),
                plane_name,
                format.extension()
            ));
            tspice_export::write_file(&path, &data).map_err(|e| e.to_string())?;
            written += 1;
        }
        Ok(written)
    }

    fn field_map_for_plane(
        &self,
        volume: &LabFieldVolume,
        plane: usize,
        bbox: [f64; 3],
    ) -> Result<(&'static str, FieldMap), String> {
        let pos = self.export_state.slice_position.clamp(0.0, 1.0) as f64;
        let [nx, ny, nz] = volume.shape;
        let (plane_name, mut map, x_range, y_range, x_label, y_label) = match plane {
            1 => {
                let iy = ((ny.saturating_sub(1)) as f64 * pos).round() as usize;
                let map = slice_xz(&volume.values, volume.shape, iy).map_err(|e| e.to_string())?;
                (
                    "xz",
                    map,
                    (0.0, bbox[0]),
                    (0.0, bbox[2]),
                    "x [нм]",
                    "z [нм]",
                )
            }
            2 => {
                let ix = ((nx.saturating_sub(1)) as f64 * pos).round() as usize;
                let map = slice_yz(&volume.values, volume.shape, ix).map_err(|e| e.to_string())?;
                (
                    "yz",
                    map,
                    (0.0, bbox[1]),
                    (0.0, bbox[2]),
                    "y [нм]",
                    "z [нм]",
                )
            }
            _ => {
                let iz = ((nz.saturating_sub(1)) as f64 * pos).round() as usize;
                let map = slice_xy(&volume.values, volume.shape, iz).map_err(|e| e.to_string())?;
                (
                    "xy",
                    map,
                    (0.0, bbox[0]),
                    (0.0, bbox[1]),
                    "x [нм]",
                    "y [нм]",
                )
            }
        };
        map.title = format!("{} — сечение {}", volume.label, plane_name.to_uppercase());
        map.subtitle = format!("{} · {}", volume.kind, volume.backend);
        map.x_label = x_label.into();
        map.y_label = y_label.into();
        map.z_label = format!("{} [{}]", volume.label, volume.unit);
        map.x_range = x_range;
        map.y_range = y_range;
        map.log_scale = volume.log_scale;
        map.colormap = self.export_state.colormap();
        map.show_axes = true;
        map.show_colorbar = true;
        Ok((plane_name, map))
    }

    fn export_raytrace_action(&mut self) -> Result<PathBuf, String> {
        let Some(image) = self.raytrace_image.as_ref() else {
            return Err("Сначала выполните трассировку лучей".into());
        };
        let rgba = RgbaImage::from_rgba(image.width, image.height, image.rgba.clone())
            .map_err(|e| e.to_string())?;
        let format = self.export_state.format();
        let dir = self.export_dir();
        tspice_export::ensure_dir(&dir).map_err(|e| e.to_string())?;
        self.export_state.last_dir = dir.display().to_string();
        let kind = self
            .lab_fields
            .get(self.lab_field_index)
            .map(|f| f.kind.clone())
            .unwrap_or_else(|| "field".into());
        let path = dir.join(format!(
            "raytrace_{}.{}",
            safe_file_stem(&kind),
            format.extension()
        ));
        let data = if format.is_vector() {
            let font = self.export_font()?;
            let options = ImageFigureOptions {
                width_mm: self.export_state.width_mm,
                height_mm: self.export_state.height_mm,
                dpi: self.export_state.dpi,
                caption: self.export_state.caption.clone(),
                caption_pt: 8.0,
            };
            export_image_figure(&rgba, &options, format, &font).map_err(|e| e.to_string())?
        } else {
            let raster = format
                .raster_format()
                .ok_or_else(|| "не растровый формат".to_string())?;
            encode_image(&rgba, raster, self.export_state.dpi).map_err(|e| e.to_string())?
        };
        tspice_export::write_file(&path, &data).map_err(|e| e.to_string())?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use crate::{LabFieldVolume, TspiceWorkbenchApp};
    use tspice_solver::CurveResult;

    #[test]
    fn exports_curves_and_all_field_planes() {
        let mut app = TspiceWorkbenchApp::default();
        let dir = std::env::temp_dir().join(format!(
            "tspice_export_ui_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        app.export_state.dir = dir.to_string_lossy().into_owned();
        app.export_state.format_index = 0; // SVG
        app.export_state.width_mm = 88.0;
        app.export_state.height_mm = 70.0;
        app.export_state.dpi = 300;

        let x: Vec<f64> = (0..21).map(|i| -0.2 + i as f64 * 0.02).collect();
        let y: Vec<f64> = x.iter().map(|v| 1e-10 * 10f64.powf(v / 0.06)).collect();
        app.plots = vec![CurveResult {
            kind: "idvg".into(),
            label: "Vd = 0.05 В".into(),
            x_name: "Vg".into(),
            y_name: "Id".into(),
            x,
            y,
        }];
        let curves = app.export_curves_action().expect("curves export");
        assert!(curves >= 2, "linear + log");
        assert!(dir.join("curves_idvg.svg").exists());
        assert!(dir.join("curves_idvg_log.svg").exists());

        let shape = [5usize, 4, 3];
        let values: Vec<f64> = (0..shape[0] * shape[1] * shape[2])
            .map(|i| 300.0 + i as f64)
            .collect();
        app.lab_fields = vec![LabFieldVolume {
            kind: "test_field".into(),
            label: "T".into(),
            unit: "K".into(),
            description: "demo".into(),
            backend: "CPU".into(),
            values,
            shape,
            log_scale: false,
            min_display: 300.0,
            max_display: 400.0,
        }];
        let files = app.export_fields_action(true).expect("field export");
        assert_eq!(files, 3);
        for plane in ["xy", "xz", "yz"] {
            let path = dir.join(format!("field_test_field_{plane}.svg"));
            assert!(path.exists(), "{}", path.display());
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains("<svg"));
            assert!(!text.contains("NaN"));
        }

        app.export_state.format_index = 3; // PNG
        let png_files = app.export_fields_action(false).expect("png field export");
        assert_eq!(png_files, 1);
        let png_path = dir.join("field_test_field_xy.png");
        let bytes = std::fs::read(&png_path).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
