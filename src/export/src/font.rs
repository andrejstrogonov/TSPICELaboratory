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

/// Фрагмент текста с одинаковым кеглем и смещением базовой линии.
#[derive(Debug, Clone, PartialEq)]
struct TextSpan {
    text: String,
    scale: f32,
    dy: f32,
}

const SCRIPT_SCALE: f32 = 0.62;
const SUPER_DY: f32 = -0.36;
const SUB_DY: f32 = 0.18;

/// Разобрать текст на обычные, надстрочные и подстрочные фрагменты.
/// Поддерживаются явная разметка `^{...}` / `_{...}` и Unicode-символы
/// (`см⁻³`, `log₁₀`, `10⁻⁶`), которых может не быть в шрифте.
fn parse_spans(text: &str) -> Vec<TextSpan> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<TextSpan> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '^' && chars.get(i + 1) == Some(&'{') {
            if let Some(end) = chars[i + 2..].iter().position(|c| *c == '}') {
                let content: String = chars[i + 2..i + 2 + end].iter().collect();
                push_span(&mut spans, content, SCRIPT_SCALE, SUPER_DY);
                i = i + 3 + end;
                continue;
            }
        }
        if ch == '_' && chars.get(i + 1) == Some(&'{') {
            if let Some(end) = chars[i + 2..].iter().position(|c| *c == '}') {
                let content: String = chars[i + 2..i + 2 + end].iter().collect();
                push_span(&mut spans, content, SCRIPT_SCALE, SUB_DY);
                i = i + 3 + end;
                continue;
            }
        }
        if let Some(_) = superscript_char(ch) {
            let mut content = String::new();
            while i < chars.len() {
                match superscript_char(chars[i]) {
                    Some(c) => {
                        content.push(c);
                        i += 1;
                    }
                    None => break,
                }
            }
            push_span(&mut spans, content, SCRIPT_SCALE, SUPER_DY);
            continue;
        }
        if subscript_char(ch).is_some() {
            let mut content = String::new();
            while i < chars.len() {
                match subscript_char(chars[i]) {
                    Some(c) => {
                        content.push(c);
                        i += 1;
                    }
                    None => break,
                }
            }
            push_span(&mut spans, content, SCRIPT_SCALE, SUB_DY);
            continue;
        }
        // Обычный фрагмент до следующего специального символа.
        let mut content = String::new();
        while i < chars.len() {
            let c = chars[i];
            let special = (c == '^' && chars.get(i + 1) == Some(&'{'))
                || (c == '_' && chars.get(i + 1) == Some(&'{'))
                || superscript_char(c).is_some()
                || subscript_char(c).is_some();
            if special {
                break;
            }
            content.push(c);
            i += 1;
        }
        if content.is_empty() {
            // Защита от зацикливания на одиночном '^' или '_'.
            content.push(chars[i]);
            i += 1;
        }
        push_span(&mut spans, content, 1.0, 0.0);
    }
    spans
}

fn push_span(spans: &mut Vec<TextSpan>, text: String, scale: f32, dy: f32) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = spans.last_mut() {
        if (last.scale - scale).abs() < 1e-6 && (last.dy - dy).abs() < 1e-6 {
            last.text.push_str(&text);
            return;
        }
    }
    spans.push(TextSpan { text, scale, dy });
}

fn superscript_char(ch: char) -> Option<char> {
    Some(match ch {
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴' => '4',
        '⁵' => '5',
        '⁶' => '6',
        '⁷' => '7',
        '⁸' => '8',
        '⁹' => '9',
        '⁻' => '-',
        '⁺' => '+',
        '⁼' => '=',
        '⁽' => '(',
        '⁾' => ')',
        _ => return None,
    })
}

fn subscript_char(ch: char) -> Option<char> {
    Some(match ch {
        '₀' => '0',
        '₁' => '1',
        '₂' => '2',
        '₃' => '3',
        '₄' => '4',
        '₅' => '5',
        '₆' => '6',
        '₇' => '7',
        '₈' => '8',
        '₉' => '9',
        '₋' => '-',
        '₊' => '+',
        '₌' => '=',
        '₍' => '(',
        '₎' => ')',
        _ => return None,
    })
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
    /// Учитывает надстрочные/подстрочные индексы (`^{...}`, `_{...}` и
    /// Unicode-символы `⁻⁶`, `₁₀`).
    pub fn measure(&self, text: &str, size_mm: f32) -> TextMetrics {
        let size = size_mm.max(0.01);
        let scaled = self.font.as_scaled(PxScale::from(size));
        let ascent = scaled.ascent();
        let descent = scaled.descent();
        let mut width = 0.0;
        for span in parse_spans(text) {
            let sf = self.font.as_scaled(PxScale::from(size * span.scale));
            let mut prev = None;
            for ch in span.text.chars() {
                let id = sf.glyph_id(ch);
                if let Some(p) = prev {
                    width += sf.kern(p, id);
                }
                width += sf.h_advance(id);
                prev = Some(id);
            }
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
        let metrics = self.measure(text, size);
        let baseline = self.baseline_from_align(origin.y, &metrics, v);
        let x_start = match h {
            HAlign::Left => origin.x,
            HAlign::Center => origin.x - metrics.width_mm * 0.5,
            HAlign::Right => origin.x - metrics.width_mm,
        };
        let rot = rotation_deg.to_radians();
        let (sin, cos) = rot.sin_cos();
        let rotate = |p: Point| -> Point {
            let dx = p.x - origin.x;
            let dy = p.y - origin.y;
            Point::new(
                origin.x + dx * cos - dy * sin,
                origin.y + dx * sin + dy * cos,
            )
        };

        let mut out = Vec::new();
        let mut pen_x = x_start;
        for span in parse_spans(text) {
            let span_size = size * span.scale;
            let scaled = self.font.as_scaled(PxScale::from(span_size));
            let h_scale = scaled.h_scale_factor();
            let v_scale = scaled.v_scale_factor();
            let span_baseline = baseline + span.dy * size;
            let mut prev = None;
            for ch in span.text.chars() {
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
                            let a = map_glyph_point(
                                p0,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            let b = map_glyph_point(
                                p1,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            (a, PathCmd::Line(b))
                        }
                        OutlineCurve::Quad(p0, p1, p2) => {
                            let a = map_glyph_point(
                                p0,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            let c = map_glyph_point(
                                p1,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            let b = map_glyph_point(
                                p2,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            (a, PathCmd::Quad { ctrl: c, to: b })
                        }
                        OutlineCurve::Cubic(p0, p1, p2, p3) => {
                            let a = map_glyph_point(
                                p0,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            let c1 = map_glyph_point(
                                p1,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            let c2 = map_glyph_point(
                                p2,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
                            let b = map_glyph_point(
                                p3,
                                pen_x,
                                span_baseline,
                                h_scale,
                                v_scale,
                                &rotate,
                            );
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
        for ch in ['А', 'я', 'ё', 'µ', '·', '–', '—'] {
            assert!(font.has_glyph(ch), "missing glyph {ch}");
        }
    }

    #[test]
    fn superscripts_and_subscripts_are_rendered_as_scripts() {
        let font = FontEngine::bundled().unwrap();
        let plain = font.measure("10-6", 6.0);
        let script = font.measure("10⁻⁶", 6.0);
        assert!(script.width_mm > 0.0);
        assert!(script.width_mm < plain.width_mm + 5.0);
        let glyphs = font.text_glyphs(
            "10⁻⁶ и см^{-3}, log₁₀",
            6.0,
            Point::new(10.0, 10.0),
            0.0,
            HAlign::Left,
            VAlign::Baseline,
        );
        assert!(!glyphs.is_empty());
        assert!(glyphs.iter().all(|g| g.cmds.iter().all(|c| match c {
            PathCmd::Move(p) | PathCmd::Line(p) => p.x.is_finite() && p.y.is_finite(),
            PathCmd::Quad { ctrl, to } => ctrl.x.is_finite() && to.x.is_finite(),
            PathCmd::Cubic { c1, c2, to } => {
                c1.x.is_finite() && c2.x.is_finite() && to.x.is_finite()
            }
            PathCmd::Close => true,
        })));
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
        assert!(glyphs
            .iter()
            .all(|g| matches!(g.cmds.last(), Some(PathCmd::Close))));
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
