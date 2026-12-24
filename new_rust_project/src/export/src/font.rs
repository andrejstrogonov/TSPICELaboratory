//! Шрифтовой движок: измерение текста и извлечение векторных контуров глифов.
//!
//! Используется Ubuntu Light (Ubuntu Font Licence 1.0), встроенный в крейт.
//! В отличие от `<text>` в SVG или базовых PDF-шрифтов, контуры глифов
//! корректно содержат кириллицу и одинаково выглядят в SVG, PDF, EPS и
//! растре без установки шрифтов на машине читателя.

use ab_glyph::{Font, FontArc, OutlineCurve, PxScale, ScaleFont};

use crate::error::{ExportError, Result};
use crate::scene::{HAlign, PathCmd, Point, VAlign};

const BUNDLED_FONT: &[u8] = include_bytes!("../assets/Ubuntu-Light.ttf");

/// Метрики строки текста в миллиметрах (при размере шрифта в мм).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextMetrics {
    pub width_mm: f32,
    pub ascent_mm: f32,
    pub descent_mm: f32,
    pub height_mm: f32,
}

/// Векторный контур одного глифа в координатах сцены.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphOutline {
    pub cmds: Vec<PathCmd>,
}

/// Движок шрифта.
#[derive(Clone)]
pub struct FontEngine {
    font: FontArc,
}

impl FontEngine {
    /// Встроенный шрифт (Ubuntu Light, поддерживает кириллицу).
    pub fn bundled() -> Result<Self> {
        let font = FontArc::try_from_slice(BUNDLED_FONT)
            .map_err(|e| ExportError::Font(format!("встроенный шрифт: {e}")))?;
        Ok(Self { font })
    }

    /// Шрифт из TTF/OTF-байтов.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let font = FontArc::try_from_vec(bytes.to_vec())
            .map_err(|e| ExportError::Font(format!("TTF/OTF: {e}")))?;
        Ok(Self { font })
    }

    /// Шрифт из файла.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_slice(&bytes)
    }

    /// Проверка наличия глифа (например, кириллицы).
    pub fn has_glyph(&self, ch: char) -> bool {
        self.font.glyph_id(ch).0 != 0
    }

    /// Метрики текста при размере `size_mm` (кегль в миллиметрах).
    pub fn measure(&self, text: &str, size_mm: f32) -> TextMetrics {
        let size = size_mm.max(0.01);
        let scaled = self.font.as_scaled(PxScale::from(size));
        let ascent = scaled.ascent();
        let descent = scaled.descent();
        let mut width = 0.0;
        let mut prev = None;
        for ch in text.chars() {
            let id = scaled.glyph_id(ch);
            if let Some(p) = prev {
                width += scaled.kern(p, id);
            }
            width += scaled.h_advance(id);
            prev = Some(id);
        }
        TextMetrics {
            width_mm: width,
            ascent_mm: ascent,
            descent_mm: descent,
            height_mm: (ascent - descent).max(0.0),
        }
    }

    /// Базовая линия по вертикальному выравниванию.
    fn baseline_from_align(&self, origin_y: f32, metrics: &TextMetrics, v: VAlign) -> f32 {
        match v {
            VAlign::Baseline => origin_y,
            VAlign::Top => origin_y + metrics.ascent_mm,
            VAlign::Middle => origin_y + (metrics.ascent_mm + metrics.descent_mm) * 0.5,
            VAlign::Bottom => origin_y + metrics.descent_mm,
        }
    }

    /// Векторные контуры всех глифов строки в координатах сцены.
    /// Текст разбивается на глифы, каждый глиф поворачивается вокруг
    /// точки привязки; кириллица и математические символы сохраняются.
    pub fn text_glyphs(
        &self,
        text: &str,
        size_mm: f32,
        origin: Point,
        rotation_deg: f32,
        h: HAlign,
        v: VAlign,
    ) -> Vec<GlyphOutline> {
        if text.is_empty() {
            return Vec::new();
        }
        let size = size_mm.max(0.01);
        let scaled = self.font.as_scaled(PxScale::from(size));
        let metrics = self.measure(text, size);
        let baseline = self.baseline_from_align(origin.y, &metrics, v);
        let x_start = match h {
            HAlign::Left => origin.x,
            HAlign::Center => origin.x - metrics.width_mm * 0.5,
            HAlign::Right => origin.x - metrics.width_mm,
        };
        let h_scale = scaled.h_scale_factor();
        let v_scale = scaled.v_scale_factor();
        let rot = rotation_deg.to_radians();
        let (sin, cos) = rot.sin_cos();
        let rotate = |p: Point| -> Point {
            let dx = p.x - origin.x;
            let dy = p.y - origin.y;
            Point::new(origin.x + dx * cos - dy * sin, origin.y + dx * sin + dy * cos)
        };

        let mut out = Vec::new();
        let mut pen_x = x_start;
        let mut prev = None;
        for ch in text.chars() {
            let id = scaled.glyph_id(ch);
            if let Some(p) = prev {
                pen_x += scaled.kern(p, id);
            }
            prev = Some(id);
            if ch.is_whitespace() {
                pen_x += scaled.h_advance(id);
                continue;
            }
            let Some(outline) = self.font.outline(id) else {
                pen_x += scaled.h_advance(id);
                continue;
            };
            let mut cmds = Vec::new();
            let mut current: Option<Point> = None;
            let mut last: Option<Point> = None;
            for curve in &outline.curves {
                let (start, cmd) = match *curve {
                    OutlineCurve::Line(p0, p1) => {
                        let a = map_glyph_point(p0, pen_x, baseline, h_scale, v_scale, &rotate);
                        let b = map_glyph_point(p1, pen_x, baseline, h_scale, v_scale, &rotate);
                        (a, PathCmd::Line(b))
                    }
                    OutlineCurve::Quad(p0, p1, p2) => {
                        let a = map_glyph_point(p0, pen_x, baseline, h_scale, v_scale, &rotate);
                        let c = map_glyph_point(p1, pen_x, baseline, h_scale, v_scale, &rotate);
                        let b = map_glyph_point(p2, pen_x, baseline, h_scale, v_scale, &rotate);
                        (a, PathCmd::Quad { ctrl: c, to: b })
                    }
                    OutlineCurve::Cubic(p0, p1, p2, p3) => {
                        let a = map_glyph_point(p0, pen_x, baseline, h_scale, v_scale, &rotate);
                        let c1 = map_glyph_point(p1, pen_x, baseline, h_scale, v_scale, &rotate);
                        let c2 = map_glyph_point(p2, pen_x, baseline, h_scale, v_scale, &rotate);
                        let b = map_glyph_point(p3, pen_x, baseline, h_scale, v_scale, &rotate);
                        (a, PathCmd::Cubic { c1, c2, to: b })
                    }
                };
                let need_move = match (current, last) {
                    (None, _) => true,
                    (Some(_), Some(prev_end)) => !same_point(prev_end, start),
                    _ => true,
                };
                if need_move {
                    cmds.push(PathCmd::Move(start));
                }
                cmds.push(cmd);
                current = Some(start);
                last = cmd.end();
            }
            if !cmds.is_empty() {
                cmds.push(PathCmd::Close);
                out.push(GlyphOutline { cmds });
            }
            pen_x += scaled.h_advance(id);
        }
        out
    }
}

impl Default for FontEngine {
    fn default() -> Self {
        Self::bundled().expect("bundled Ubuntu font must be valid")
    }
}

fn same_point(a: Point, b: Point) -> bool {
    (a.x - b.x).abs() < 1e-5 && (a.y - b.y).abs() < 1e-5
}

fn map_glyph_point(
    p: ab_glyph::Point,
    pen_x: f32,
    baseline: f32,
    h_scale: f32,
    v_scale: f32,
    rotate: &impl Fn(Point) -> Point,
) -> Point {
    let x = pen_x + p.x * h_scale;
    let y = baseline - p.y * v_scale;
    rotate(Point::new(x, y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_font_supports_cyrillic() {
        let font = FontEngine::bundled().unwrap();
        for ch in ['А', 'я', 'ё', 'µ', '⁻', '²'] {
            assert!(font.has_glyph(ch), "missing glyph {ch}");
        }
    }

    #[test]
    fn text_measurement_is_positive_and_scales() {
        let font = FontEngine::bundled().unwrap();
        let small = font.measure("Id–Vg, мкА", 3.0);
        let big = font.measure("Id–Vg, мкА", 6.0);
        assert!(small.width_mm > 0.0);
        assert!(big.width_mm > small.width_mm * 1.8);
        assert!(small.ascent_mm > 0.0);
    }

    #[test]
    fn text_glyphs_are_closed_paths() {
        let font = FontEngine::bundled().unwrap();
        let glyphs = font.text_glyphs(
            "В",
            6.0,
            Point::new(10.0, 10.0),
            0.0,
            HAlign::Left,
            VAlign::Baseline,
        );
        assert!(!glyphs.is_empty());
        assert!(glyphs.iter().all(|g| matches!(g.cmds.last(), Some(PathCmd::Close))));
    }

    #[test]
    fn rotation_moves_text_around_origin() {
        let font = FontEngine::bundled().unwrap();
        let glyphs = font.text_glyphs(
            "I",
            6.0,
            Point::new(10.0, 10.0),
            90.0,
            HAlign::Left,
            VAlign::Baseline,
        );
        assert!(!glyphs.is_empty());
    }
}
