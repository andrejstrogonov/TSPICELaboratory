//! PDF 1.4: векторный формат, принимаемый всеми издательствами и ВАК-журналами.
//!
//! Текст преобразуется в контуры глифов (без встраивания шрифтов), поэтому
//! PDF одинаково отображает кириллицу в Windows/Linux/macOS и не требует
//! подмножеств шрифтов. Потоки контента и изображения сжимаются zlib.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::Write as _;

use flate2::write::ZlibEncoder;
use flate2::Compression;

use crate::color::Color;
use crate::error::{ExportError, Result};
use crate::font::FontEngine;
use crate::scene::{FillRule, Item, PathCmd, Scene};

const MM_TO_PT: f32 = 72.0 / 25.4;

struct PdfImage {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

pub fn render(scene: &Scene, font: &FontEngine) -> Result<Vec<u8>> {
    let page_w = scene.width_mm * MM_TO_PT;
    let page_h = scene.height_mm * MM_TO_PT;
    let mut images: Vec<PdfImage> = Vec::new();
    let mut alphas: BTreeSet<u8> = BTreeSet::new();
    let mut content = String::new();

    content.push_str("q\n");
    // Фон.
    if scene.background.a > 0 {
        let c = scene.background;
        let _ = writeln!(
            content,
            "{:.4} {:.4} {:.4} rg 0 0 {:.3} {:.3} re f",
            c.r as f32 / 255.0,
            c.g as f32 / 255.0,
            c.b as f32 / 255.0,
            page_w,
            page_h
        );
    }

    for item in &scene.items {
        match item {
            Item::Polyline {
                points,
                color,
                width_mm,
                dash,
                closed,
                fill,
            } => {
                if points.len() < 2 {
                    continue;
                }
                set_alpha(&mut content, &mut alphas, color.a);
                if let Some(fill) = fill {
                    let _ = writeln!(
                        content,
                        "{:.4} {:.4} {:.4} rg",
                        fill.r as f32 / 255.0,
                        fill.g as f32 / 255.0,
                        fill.b as f32 / 255.0
                    );
                }
                stroke_state(&mut content, *color, *width_mm, dash);
                write_path(&mut content, points, *closed, page_h, false);
                match (fill.is_some(), *closed) {
                    (true, true) => content.push_str("B\n"),
                    (true, false) => content.push_str("S\n"),
                    (false, _) => content.push_str("S\n"),
                }
            }
            Item::Rect { rect, fill, stroke } => {
                if let Some(fill) = fill {
                    set_alpha(&mut content, &mut alphas, fill.a);
                    let _ = writeln!(
                        content,
                        "{:.4} {:.4} {:.4} rg {:.3} {:.3} {:.3} {:.3} re f",
                        fill.r as f32 / 255.0,
                        fill.g as f32 / 255.0,
                        fill.b as f32 / 255.0,
                        rect.x * MM_TO_PT,
                        page_h - rect.bottom() * MM_TO_PT,
                        rect.w * MM_TO_PT,
                        rect.h * MM_TO_PT
                    );
                }
                if let Some((color, width)) = stroke {
                    set_alpha(&mut content, &mut alphas, color.a);
                    let _ = writeln!(
                        content,
                        "{:.4} {:.4} {:.4} RG {:.3} w {:.3} {:.3} {:.3} {:.3} re S",
                        color.r as f32 / 255.0,
                        color.g as f32 / 255.0,
                        color.b as f32 / 255.0,
                        width * MM_TO_PT,
                        rect.x * MM_TO_PT,
                        page_h - rect.bottom() * MM_TO_PT,
                        rect.w * MM_TO_PT,
                        rect.h * MM_TO_PT
                    );
                }
            }
            Item::Path {
                cmds,
                fill,
                stroke,
                fill_rule,
            } => {
                if cmds.is_empty() {
                    continue;
                }
                if let Some(fill) = fill {
                    set_alpha(&mut content, &mut alphas, fill.a);
                    let _ = writeln!(
                        content,
                        "{:.4} {:.4} {:.4} rg",
                        fill.r as f32 / 255.0,
                        fill.g as f32 / 255.0,
                        fill.b as f32 / 255.0
                    );
                }
                let mut has_stroke = false;
                if let Some((color, width)) = stroke {
                    has_stroke = true;
                    set_alpha(&mut content, &mut alphas, color.a);
                    let _ = writeln!(
                        content,
                        "{:.4} {:.4} {:.4} RG {:.3} w 1 J 1 j",
                        color.r as f32 / 255.0,
                        color.g as f32 / 255.0,
                        color.b as f32 / 255.0,
                        width * MM_TO_PT
                    );
                }
                write_cmds(&mut content, cmds, page_h);
                match (fill.is_some(), has_stroke, fill_rule) {
                    (true, true, FillRule::EvenOdd) => content.push_str("B*\n"),
                    (true, true, FillRule::NonZero) => content.push_str("B\n"),
                    (true, false, FillRule::EvenOdd) => content.push_str("f*\n"),
                    (true, false, FillRule::NonZero) => content.push_str("f\n"),
                    (false, _, _) => content.push_str("S\n"),
                }
            }
            Item::Text(text) => {
                let glyphs = font.text_glyphs(
                    &text.text,
                    text.size_mm,
                    text.pos,
                    text.rotation_deg,
                    text.h_align,
                    text.v_align,
                );
                for glyph in glyphs {
                    if glyph.cmds.is_empty() {
                        continue;
                    }
                    set_alpha(&mut content, &mut alphas, text.color.a);
                    let _ = writeln!(
                        content,
                        "{:.4} {:.4} {:.4} rg",
                        text.color.r as f32 / 255.0,
                        text.color.g as f32 / 255.0,
                        text.color.b as f32 / 255.0
                    );
                    let mut has_stroke = false;
                    if text.bold {
                        has_stroke = true;
                        let _ = writeln!(
                            content,
                            "{:.4} {:.4} {:.4} RG {:.3} w 1 J 1 j",
                            text.color.r as f32 / 255.0,
                            text.color.g as f32 / 255.0,
                            text.color.b as f32 / 255.0,
                            text.size_mm * 0.055 * MM_TO_PT
                        );
                    }
                    write_cmds(&mut content, &glyph.cmds, page_h);
                    content.push_str(if has_stroke { "B\n" } else { "f\n" });
                }
            }
            Item::Image { rect, image } => {
                let idx = images.len() + 1;
                images.push(PdfImage {
                    width: image.width,
                    height: image.height,
                    rgb: image.to_rgb(Color::WHITE),
                });
                let _ = writeln!(
                    content,
                    "q {:.3} 0 0 {:.3} {:.3} {:.3} cm /Im{} Do Q",
                    rect.w * MM_TO_PT,
                    rect.h * MM_TO_PT,
                    rect.x * MM_TO_PT,
                    page_h - rect.bottom() * MM_TO_PT,
                    idx
                );
            }
        }
    }
    content.push_str("Q\n");

    // Ресурсы.
    let mut ext = String::new();
    if alphas.is_empty() {
        ext.push_str("<< >>");
    } else {
        ext.push_str("<<");
        for a in &alphas {
            let alpha = *a as f32 / 255.0;
            let _ = write!(
                ext,
                " /GS{} << /Type /ExtGState /ca {:.4} /CA {:.4} >>",
                a, alpha, alpha
            );
        }
        ext.push_str(" >>");
    }
    let mut xobjects = String::new();
    if images.is_empty() {
        xobjects.push_str("<< >>");
    } else {
        xobjects.push_str("<<");
        for i in 0..images.len() {
            let _ = write!(xobjects, " /Im{} {} 0 R", i + 1, 5 + i);
        }
        xobjects.push_str(" >>");
    }

    let (content_data, content_filter) = compress(content.as_bytes())?;
    let mut objects: Vec<Vec<u8>> = Vec::new();
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    objects.push(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec());
    objects.push(
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.3} {:.3}] /Resources << /ProcSet [/PDF /Text /ImageC] /ExtGState {} /XObject {} >> /Contents 4 0 R >>",
            page_w, page_h, ext, xobjects
        )
        .into_bytes(),
    );
    let mut content_obj = Vec::new();
    if let Some(filter) = content_filter {
        let _ = write!(
            content_obj,
            "<< /Length {} /Filter /{} >>\nstream\n",
            content_data.len(),
            filter
        );
    } else {
        let _ = write!(
            content_obj,
            "<< /Length {} >>\nstream\n",
            content_data.len()
        );
    }
    content_obj.extend_from_slice(&content_data);
    content_obj.extend_from_slice(b"\nendstream");
    objects.push(content_obj);

    for image in &images {
        let (data, filter) = compress(&image.rgb)?;
        let mut obj = Vec::new();
        let filter_part = filter.map(|f| format!(" /Filter /{f}")).unwrap_or_default();
        let _ = write!(
            obj,
            "<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {}{} >>\nstream\n",
            image.width,
            image.height,
            data.len(),
            filter_part
        );
        obj.extend_from_slice(&data);
        obj.extend_from_slice(b"\nendstream");
        objects.push(obj);
    }

    // Сборка PDF с таблицей xref.
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(out.len());
        let _ = write!(out, "{} 0 obj\n", i + 1);
        out.extend_from_slice(obj);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    let _ = write!(out, "xref\n0 {}\n", objects.len() + 1);
    out.extend_from_slice(b"0000000000 65535 f \n");
    for offset in &offsets {
        let _ = write!(out, "{:010} 00000 n \n", offset);
    }
    let _ = write!(
        out,
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        objects.len() + 1,
        xref_pos
    );
    if out.len() > 512 * 1024 * 1024 {
        return Err(ExportError::Format("PDF превысил 512 МБ".into()));
    }
    Ok(out)
}

fn compress(data: &[u8]) -> Result<(Vec<u8>, Option<&'static str>)> {
    if data.len() < 32 {
        return Ok((data.to_vec(), None));
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(data)
        .map_err(|e| ExportError::Format(format!("zlib: {e}")))?;
    let compressed = encoder
        .finish()
        .map_err(|e| ExportError::Format(format!("zlib: {e}")))?;
    Ok((compressed, Some("FlateDecode")))
}

fn set_alpha(content: &mut String, alphas: &mut BTreeSet<u8>, alpha: u8) {
    alphas.insert(alpha);
    let _ = writeln!(content, "/GS{} gs", alpha);
}

fn stroke_state(content: &mut String, color: Color, width_mm: f32, dash: &[f32]) {
    let _ = writeln!(
        content,
        "{:.4} {:.4} {:.4} RG {:.3} w 1 J 1 j",
        color.r as f32 / 255.0,
        color.g as f32 / 255.0,
        color.b as f32 / 255.0,
        width_mm * MM_TO_PT
    );
    if dash.is_empty() {
        content.push_str("[] 0 d\n");
    } else {
        let pattern = dash
            .iter()
            .map(|v| format!("{:.3}", v * MM_TO_PT))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(content, "[{pattern}] 0 d");
    }
}

fn write_path(content: &mut String, points: &[Point], closed: bool, page_h: f32, _fill: bool) {
    if points.is_empty() {
        return;
    }
    let _ = write!(
        content,
        "{:.3} {:.3} m\n",
        points[0].x * MM_TO_PT,
        page_h - points[0].y * MM_TO_PT
    );
    for p in &points[1..] {
        let _ = write!(
            content,
            "{:.3} {:.3} l\n",
            p.x * MM_TO_PT,
            page_h - p.y * MM_TO_PT
        );
    }
    if closed {
        content.push_str("h\n");
    }
}

fn write_cmds(content: &mut String, cmds: &[PathCmd], page_h: f32) {
    let mut current: Option<Point> = None;
    for cmd in cmds {
        match *cmd {
            PathCmd::Move(p) => {
                let _ = write!(
                    content,
                    "{:.3} {:.3} m\n",
                    p.x * MM_TO_PT,
                    page_h - p.y * MM_TO_PT
                );
                current = Some(p);
            }
            PathCmd::Line(p) => {
                let _ = write!(
                    content,
                    "{:.3} {:.3} l\n",
                    p.x * MM_TO_PT,
                    page_h - p.y * MM_TO_PT
                );
                current = Some(p);
            }
            PathCmd::Quad { ctrl, to } => {
                // PDF не поддерживает квадратичные Безье: переводим в кубические.
                let p0 = current.unwrap_or(Point::new(ctrl.x, ctrl.y));
                let (x0, y0) = (p0.x, p0.y);
                let c1x = x0 + 2.0 / 3.0 * (ctrl.x - x0);
                let c1y = y0 + 2.0 / 3.0 * (ctrl.y - y0);
                let c2x = to.x + 2.0 / 3.0 * (ctrl.x - to.x);
                let c2y = to.y + 2.0 / 3.0 * (ctrl.y - to.y);
                let _ = write!(
                    content,
                    "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c\n",
                    c1x * MM_TO_PT,
                    page_h - c1y * MM_TO_PT,
                    c2x * MM_TO_PT,
                    page_h - c2y * MM_TO_PT,
                    to.x * MM_TO_PT,
                    page_h - to.y * MM_TO_PT
                );
                current = Some(to);
            }
            PathCmd::Cubic { c1, c2, to } => {
                let _ = write!(
                    content,
                    "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c\n",
                    c1.x * MM_TO_PT,
                    page_h - c1.y * MM_TO_PT,
                    c2.x * MM_TO_PT,
                    page_h - c2.y * MM_TO_PT,
                    to.x * MM_TO_PT,
                    page_h - to.y * MM_TO_PT
                );
                current = Some(to);
            }
            PathCmd::Close => {
                content.push_str("h\n");
                current = None;
            }
        }
    }
}

use crate::scene::Point;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::TextItem;

    #[test]
    fn pdf_has_header_xref_and_text_paths() {
        let font = FontEngine::bundled().unwrap();
        let mut scene = Scene::new(80.0, 60.0, Color::WHITE);
        scene.line(
            Point::new(0.0, 0.0),
            Point::new(10.0, 10.0),
            Color::BLACK,
            0.3,
        );
        scene.text(TextItem::new(
            Point::new(10.0, 20.0),
            "ВАХ, мкА",
            4.0,
            Color::BLACK,
        ));
        let pdf = render(&scene, &font).unwrap();
        assert!(pdf.starts_with(b"%PDF-1.4"));
        assert!(pdf.ends_with(b"%%EOF\n"));
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("xref"));
        assert!(text.contains("FlateDecode"));
        assert!(text.contains("/DeviceRGB") || text.contains("/ExtGState"));
    }
}
