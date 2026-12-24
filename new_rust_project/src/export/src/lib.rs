//! Публикационный экспорт TSPICE Laboratory.
//!
//! Один и тот же рисунок экспортируется в:
//! - **векторные** форматы: SVG, PDF, EPS (текст — контуры глифов, кириллица
//!   не зависит от шрифтов читателя);
//! - **растровые** форматы: PNG, TIFF, BMP, PPM, JPEG (с реальной плотностью
//!   dpi в метаданных, а не «картинка без разрешения»).
//!
//! Поддерживаются графики кривых (линейные/логарифмические оси, легенда,
//! сетка, «красивые» деления) и карты полей (сечения, цветовая шкала,
//! векторные ячейки или встроенный растр).

pub mod base64;
pub mod color;
pub mod eps;
pub mod error;
pub mod field;
pub mod figure;
pub mod font;
pub mod image;
pub mod jpeg;
pub mod pdf;
pub mod raster;
pub mod scene;
pub mod svg;

use std::path::Path;

pub use color::{Color, Colormap, Rect};
pub use error::{ExportError, Result};
pub use field::{
    build_field_scene, slice_xy, slice_xz, slice_yz, FieldMap, FieldOptions, FieldRenderMode,
};
pub use figure::{
    build_figure_scene, format_number, format_power_of_ten, format_sci, figures_from_groups,
    AxisScale, DashStyle, Figure, FigureOptions, LegendPosition, MarkerStyle, Series,
};
pub use font::FontEngine;
pub use image::{encode_image, RasterFormat, RgbaImage};
pub use scene::{HAlign, Item, PathCmd, Point, Scene, TextItem, VAlign};

/// Формат экспортируемого файла.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Svg,
    Pdf,
    Eps,
    Png,
    Tiff,
    Bmp,
    Ppm,
    Jpeg,
}

impl ExportFormat {
    pub const ALL: [Self; 8] = [
        Self::Svg,
        Self::Pdf,
        Self::Eps,
        Self::Png,
        Self::Tiff,
        Self::Bmp,
        Self::Ppm,
        Self::Jpeg,
    ];

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Pdf => "pdf",
            Self::Eps => "eps",
            Self::Png => "png",
            Self::Tiff => "tif",
            Self::Bmp => "bmp",
            Self::Ppm => "ppm",
            Self::Jpeg => "jpg",
        }
    }

    pub fn mime(&self) -> &'static str {
        match self {
            Self::Svg => "image/svg+xml",
            Self::Pdf => "application/pdf",
            Self::Eps => "application/postscript",
            Self::Png => "image/png",
            Self::Tiff => "image/tiff",
            Self::Bmp => "image/bmp",
            Self::Ppm => "image/x-portable-pixmap",
            Self::Jpeg => "image/jpeg",
        }
    }

    pub fn label_ru(&self) -> &'static str {
        match self {
            Self::Svg => "SVG (вектор)",
            Self::Pdf => "PDF (вектор)",
            Self::Eps => "EPS (вектор)",
            Self::Png => "PNG (растр)",
            Self::Tiff => "TIFF (растр)",
            Self::Bmp => "BMP (растр)",
            Self::Ppm => "PPM (растр)",
            Self::Jpeg => "JPEG (растр)",
        }
    }

    pub fn is_vector(&self) -> bool {
        matches!(self, Self::Svg | Self::Pdf | Self::Eps)
    }

    pub fn raster_format(&self) -> Option<RasterFormat> {
        match self {
            Self::Png => Some(RasterFormat::Png),
            Self::Tiff => Some(RasterFormat::Tiff),
            Self::Bmp => Some(RasterFormat::Bmp),
            Self::Ppm => Some(RasterFormat::Ppm),
            Self::Jpeg => Some(RasterFormat::Jpeg),
            _ => None,
        }
    }
}

/// Экспорт графика кривых.
pub fn export_figure(
    figure: &Figure,
    options: &FigureOptions,
    format: ExportFormat,
    font: &FontEngine,
) -> Result<Vec<u8>> {
    let scene = build_figure_scene(figure, options, font)?;
    export_scene(&scene, format, options.dpi, font)
}

/// Экспорт карты поля.
pub fn export_field(
    field: &FieldMap,
    options: &FieldOptions,
    format: ExportFormat,
    font: &FontEngine,
) -> Result<Vec<u8>> {
    let mut options = options.clone();
    if !format.is_vector() {
        // Для растровых форматов всегда рисуем плавную карту, а не ячейки.
        options.mode = FieldRenderMode::EmbeddedRaster;
    }
    let scene = build_field_scene(field, &options, font)?;
    export_scene(&scene, format, options.dpi, font)
}

/// Экспорт произвольной сцены.
pub fn export_scene(
    scene: &Scene,
    format: ExportFormat,
    dpi: u32,
    font: &FontEngine,
) -> Result<Vec<u8>> {
    match format {
        ExportFormat::Svg => Ok(svg::render(scene, font)?.into_bytes()),
        ExportFormat::Pdf => pdf::render(scene, font),
        ExportFormat::Eps => eps::render(scene, font),
        _ => {
            let image = raster::render_scene(scene, dpi, font)?;
            let raster_format = format
                .raster_format()
                .ok_or_else(|| ExportError::Format("не растровый формат".into()))?;
            encode_image(&image, raster_format, dpi)
        }
    }
}

/// Экспорт готового RGBA-изображения (например, трассировки лучей).
pub fn export_rgba_image(
    image: &RgbaImage,
    format: ExportFormat,
    dpi: u32,
) -> Result<Vec<u8>> {
    match format {
        ExportFormat::Svg | ExportFormat::Pdf | ExportFormat::Eps => {
            let options = ImageFigureOptions {
                width_mm: 160.0,
                height_mm: 120.0,
                dpi,
                caption: String::new(),
                caption_pt: 8.0,
            };
            export_image_figure(image, &options, format, &FontEngine::default())
        }
        _ => {
            let raster_format = format
                .raster_format()
                .ok_or_else(|| ExportError::Format("не растровый формат".into()))?;
            encode_image(image, raster_format, dpi)
        }
    }
}

/// Параметры оформления растровой иллюстрации (трассировка, снимок поля).
#[derive(Debug, Clone)]
pub struct ImageFigureOptions {
    pub width_mm: f32,
    pub height_mm: f32,
    pub dpi: u32,
    pub caption: String,
    pub caption_pt: f32,
}

impl Default for ImageFigureOptions {
    fn default() -> Self {
        Self {
            width_mm: 160.0,
            height_mm: 120.0,
            dpi: 600,
            caption: String::new(),
            caption_pt: 8.0,
        }
    }
}

/// Экспорт изображения с подписью и рамкой (векторный контейнер с растром
/// внутри либо чистый растр).
pub fn export_image_figure(
    image: &RgbaImage,
    options: &ImageFigureOptions,
    format: ExportFormat,
    font: &FontEngine,
) -> Result<Vec<u8>> {
    let width = options.width_mm.max(30.0);
    let height = options.height_mm.max(30.0);
    let caption_h = if options.caption.trim().is_empty() {
        0.0
    } else {
        options.caption_pt * 25.4 / 72.0 + 4.0
    };
    let mut scene = Scene::new(width, height, Color::WHITE);
    let rect = Rect::new(3.0, 3.0, width - 6.0, height - 6.0 - caption_h);
    scene.rect_filled(rect, Color::rgb(250, 250, 250));
    scene.image(rect, std::sync::Arc::new(image.clone()));
    scene.rect_stroked(rect, Color::BLACK, 0.25);
    if !options.caption.trim().is_empty() {
        let mut text = TextItem::new(
            Point::new(width * 0.5, height - 2.0),
            options.caption.clone(),
            options.caption_pt * 25.4 / 72.0,
            Color::BLACK,
        );
        text.h_align = HAlign::Center;
        text.v_align = VAlign::Bottom;
        scene.text(text);
    }
    export_scene(&scene, format, options.dpi, font)
}

/// Создать каталог (рекурсивно), если его ещё нет.
pub fn ensure_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path)?;
    Ok(())
}

/// Записать файл, создав родительский каталог.
pub fn write_file(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, data)?;
    Ok(())
}

/// Безопасное имя файла: кириллица транслитерируется, пробелы и символы
/// заменяются на `_`; расширение добавляется отдельно.
pub fn safe_file_stem(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        let mapped = match ch {
            'а' => "a",
            'б' => "b",
            'в' => "v",
            'г' => "g",
            'д' => "d",
            'е' | 'ё' => "e",
            'ж' => "zh",
            'з' => "z",
            'и' => "i",
            'й' => "y",
            'к' => "k",
            'л' => "l",
            'м' => "m",
            'н' => "n",
            'о' => "o",
            'п' => "p",
            'р' => "r",
            'с' => "s",
            'т' => "t",
            'у' => "u",
            'ф' => "f",
            'х' => "kh",
            'ц' => "ts",
            'ч' => "ch",
            'ш' => "sh",
            'щ' => "shch",
            'ъ' | 'ь' => "",
            'ы' => "y",
            'э' => "e",
            'ю' => "yu",
            'я' => "ya",
            'А' => "A",
            'Б' => "B",
            'В' => "V",
            'Г' => "G",
            'Д' => "D",
            'Е' | 'Ё' => "E",
            'Ж' => "Zh",
            'З' => "Z",
            'И' => "I",
            'Й' => "Y",
            'К' => "K",
            'Л' => "L",
            'М' => "M",
            'Н' => "N",
            'О' => "O",
            'П' => "P",
            'Р' => "R",
            'С' => "S",
            'Т' => "T",
            'У' => "U",
            'Ф' => "F",
            'Х' => "Kh",
            'Ц' => "Ts",
            'Ч' => "Ch",
            'Ш' => "Sh",
            'Щ' => "Shch",
            'Ъ' | 'Ь' => "",
            'Ы' => "Y",
            'Э' => "E",
            'Ю' => "Yu",
            'Я' => "Ya",
            _ => "",
        };
        if !mapped.is_empty() {
            out.push_str(mapped);
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "figure".into()
    } else {
        trimmed.chars().take(80).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_has_extension_and_mime() {
        for f in ExportFormat::ALL {
            assert!(!f.extension().is_empty());
            assert!(!f.mime().is_empty());
            assert!(!f.label_ru().is_empty());
        }
        assert!(ExportFormat::Svg.is_vector());
        assert!(!ExportFormat::Png.is_vector());
    }

    #[test]
    fn file_stems_are_safe_and_transliterated() {
        assert_eq!(safe_file_stem("Id–Vg (Vd = 0.05 В)"), "Id_Vg_Vd_0_05_V");
        assert_eq!(safe_file_stem("ВАХ мемристора"), "VAKh_memristora");
        assert_eq!(safe_file_stem("///"), "figure");
    }
}
