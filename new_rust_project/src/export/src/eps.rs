//! Encapsulated PostScript (EPS 3.0) — формат, который до сих пор требуют
//! многие журналы по микроэлектронике (включая ряд изданий ВАК).
//!
//! Текст — векторные контуры глифов; изображения встраиваются как
//! `colorimage` с ASCIIHex-кодированием. Прозрачность в EPS не поддерживается,
//! поэтому полупрозрачные элементы «сплющиваются» на белый фон.

use std::fmt::Write as _;

use crate::color::{Color, Rect};
use crate::error::{ExportError, Result};
use crate::font::FontEngine;
use crate::scene::{FillRule, Item, PathCmd, Point, Scene};

const MM_TO_PT: f32 = 72.0 / 25.4;

pub fn render(scene: &Scene, font: &FontEngine) -> Result<Vec<u8>> {
    let page_w = scene.width_mm * MM_TO_PT;
    let page_h = scene.height_mm * MM_TO_PT;
    let mut out = String::new();
    writeln!(out, "%!PS-Adobe-3.0 EPSF-3.0").ok();
    writeln!(out, "%%Creator: TSPICE Laboratory").ok();
    writeln!(out, "%%Title: publication figure").ok();
    writeln!(
        out,
        "%%BoundingBox: 0 0 {} {}",
        page_w.ceil() as i32,
        page_h.ceil() as i32
    )
    .ok();
    writeln!(out, "%%HiResBoundingBox: 0 0 {page_w:.4} {page_h:.4}").ok();
    writeln!(out, "%%Pages: 1").ok();
    writeln!(out, "%%LanguageLevel: 3").ok();
    writeln!(out, "%%EndComments").ok();
    writeln!(out, "%%Page: 1 1").ok();
    writeln!(out, "1 setlinecap 1 setlinejoin").ok();

    if scene.background.a > 0 {
        let c = eps_color(scene.background);
        writeln!(
            out,
            "{:.4} {:.4} {:.4} setrgbcolor newpath 0 0 {page_w:.4} {page_h:.4} rectfill",
            c.r as f32 / 255.0,
            c.g as f32 / 255.0,
            c.b as f32 / 255.0
        )
        .ok();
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
                if let Some(fill) = fill {
                    let c = eps_color(*fill);
                    writeln!(
                        out,
                        "{:.4} {:.4} {:.4} setrgbcolor",
                        c.r as f32 / 255.0,
                        c.g as f32 / 255.0,
                        c.b as f32 / 255.0
                    )
                    .ok();
                    write_points_path(&mut out, points, *closed, page_h);
                    out.push_str("fill\n");
                }
                let c = eps_color(*color);
                writeln!(
                    out,
                    "{:.4} {:.4} {:.4} setrgbcolor {:.4} setlinewidth",
                    c.r as f32 / 255.0,
                    c.g as f32 / 255.0,
                    c.b as f32 / 255.0,
                    width_mm * MM_TO_PT
                )
                .ok();
                write_dash(&mut out, dash);
                write_points_path(&mut out, points, *closed, page_h);
                out.push_str("stroke\n");
            }
            Item::Rect { rect, fill, stroke } => {
                if let Some(fill) = fill {
                    let c = eps_color(*fill);
                    writeln!(
                        out,
                        "{:.4} {:.4} {:.4} setrgbcolor",
                        c.r as f32 / 255.0,
                        c.g as f32 / 255.0,
                        c.b as f32 / 255.0
                    )
                    .ok();
                    write_rect(&mut out, *rect, page_h);
                    out.push_str("fill\n");
                }
                if let Some((color, width)) = stroke {
                    let c = eps_color(*color);
                    writeln!(
                        out,
                        "{:.4} {:.4} {:.4} setrgbcolor {:.4} setlinewidth",
                        c.r as f32 / 255.0,
                        c.g as f32 / 255.0,
                        c.b as f32 / 255.0,
                        width * MM_TO_PT
                    )
                    .ok();
                    write_rect(&mut out, *rect, page_h);
                    out.push_str("stroke\n");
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
                    let c = eps_color(*fill);
                    writeln!(
                        out,
                        "{:.4} {:.4} {:.4} setrgbcolor",
                        c.r as f32 / 255.0,
                        c.g as f32 / 255.0,
                        c.b as f32 / 255.0
                    )
                    .ok();
                    let mut current = None;
                    write_cmds(&mut out, cmds, page_h, &mut current);
                    out.push_str(if *fill_rule == FillRule::EvenOdd {
                        "eofill\n"
                    } else {
                        "fill\n"
                    });
                }
                if let Some((color, width)) = stroke {
                    let c = eps_color(*color);
                    writeln!(
                        out,
                        "{:.4} {:.4} {:.4} setrgbcolor {:.4} setlinewidth",
                        c.r as f32 / 255.0,
                        c.g as f32 / 255.0,
                        c.b as f32 / 255.0,
                        width * MM_TO_PT
                    )
                    .ok();
                    let mut current = None;
                    write_cmds(&mut out, cmds, page_h, &mut current);
                    out.push_str("stroke\n");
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
                let c = eps_color(text.color);
                for glyph in glyphs {
                    if glyph.cmds.is_empty() {
                        continue;
                    }
                    writeln!(
                        out,
                        "{:.4} {:.4} {:.4} setrgbcolor",
                        c.r as f32 / 255.0,
                        c.g as f32 / 255.0,
                        c.b as f32 / 255.0
                    )
                    .ok();
                    let mut current = None;
                    write_cmds(&mut out, &glyph.cmds, page_h, &mut current);
                    out.push_str("fill\n");
                    if text.bold {
                        writeln!(out, "{:.4} setlinewidth", text.size_mm * 0.055 * MM_TO_PT).ok();
                        let mut current = None;
                        write_cmds(&mut out, &glyph.cmds, page_h, &mut current);
                        out.push_str("stroke\n");
                    }
                }
            }
            Item::Image { rect, image } => {
                write_image(&mut out, *rect, page_h, image);
            }
        }
    }
    out.push_str("showpage\n");
    out.push_str("%%EOF\n");
    if out.len() > 512 * 1024 * 1024 {
        return Err(ExportError::Format("EPS превысил 512 МБ".into()));
    }
    Ok(out.into_bytes())
}

fn eps_color(c: Color) -> Color {
    c.flattened_on(Color::WHITE)
}

fn write_dash(out: &mut String, dash: &[f32]) {
    if dash.is_empty() {
        out.push_str("[] 0 setdash\n");
    } else {
        let pattern = dash
            .iter()
            .map(|v| format!("{:.4}", v * MM_TO_PT))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(out, "[{pattern}] 0 setdash");
    }
}

fn map_y(y: f32, page_h: f32) -> f32 {
    page_h - y * MM_TO_PT
}

fn write_rect(out: &mut String, rect: Rect, page_h: f32) {
    let _ = writeln!(
        out,
        "newpath {:.4} {:.4} moveto {:.4} 0 rlineto 0 {:.4} rlineto {:.4} 0 rlineto closepath",
        rect.x * MM_TO_PT,
        map_y(rect.bottom(), page_h),
        rect.w * MM_TO_PT,
        rect.h * MM_TO_PT,
        -rect.w * MM_TO_PT
    );
}

fn write_points_path(out: &mut String, points: &[Point], closed: bool, page_h: f32) {
    if points.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "newpath {:.4} {:.4} moveto",
        points[0].x * MM_TO_PT,
        map_y(points[0].y, page_h)
    );
    for p in &points[1..] {
        let _ = writeln!(
            out,
            "{:.4} {:.4} lineto",
            p.x * MM_TO_PT,
            map_y(p.y, page_h)
        );
    }
    if closed {
        out.push_str("closepath\n");
    }
}

fn write_cmds(
    out: &mut String,
    cmds: &[PathCmd],
    page_h: f32,
    current: &mut Option<Point>,
) {
    out.push_str("newpath\n");
    for cmd in cmds {
        match *cmd {
            PathCmd::Move(p) => {
                let _ = writeln!(
                    out,
                    "{:.4} {:.4} moveto",
                    p.x * MM_TO_PT,
                    map_y(p.y, page_h)
                );
                *current = Some(p);
            }
            PathCmd::Line(p) => {
                let _ = writeln!(
                    out,
                    "{:.4} {:.4} lineto",
                    p.x * MM_TO_PT,
                    map_y(p.y, page_h)
                );
                *current = Some(p);
            }
            PathCmd::Quad { ctrl, to } => {
                let p0 = current.unwrap_or(Point::new(ctrl.x, ctrl.y));
                let (x0, y0) = (p0.x, p0.y);
                let c1x = x0 + 2.0 / 3.0 * (ctrl.x - x0);
                let c1y = y0 + 2.0 / 3.0 * (ctrl.y - y0);
                let c2x = to.x + 2.0 / 3.0 * (ctrl.x - to.x);
                let c2y = to.y + 2.0 / 3.0 * (ctrl.y - to.y);
                let _ = writeln!(
                    out,
                    "{:.4} {:.4} {:.4} {:.4} {:.4} {:.4} curveto",
                    c1x * MM_TO_PT,
                    map_y(c1y, page_h),
                    c2x * MM_TO_PT,
                    map_y(c2y, page_h),
                    to.x * MM_TO_PT,
                    map_y(to.y, page_h)
                );
                *current = Some(to);
            }
            PathCmd::Cubic { c1, c2, to } => {
                let _ = writeln!(
                    out,
                    "{:.4} {:.4} {:.4} {:.4} {:.4} {:.4} curveto",
                    c1.x * MM_TO_PT,
                    map_y(c1.y, page_h),
                    c2.x * MM_TO_PT,
                    map_y(c2.y, page_h),
                    to.x * MM_TO_PT,
                    map_y(to.y, page_h)
                );
                *current = Some(to);
            }
            PathCmd::Close => {
                out.push_str("closepath\n");
                *current = None;
            }
        }
    }
}

fn write_image(out: &mut String, rect: Rect, page_h: f32, image: &crate::image::RgbaImage) {
    let w = image.width;
    let h = image.height;
    let rgb = image.to_rgb(Color::WHITE);
    let hex = ascii_hex(&rgb);
    let bottom = map_y(rect.bottom(), page_h);
    let _ = writeln!(out, "gsave");
    let _ = writeln!(
        out,
        "{:.4} {:.4} translate {:.4} {:.4} scale",
        rect.x * MM_TO_PT,
        bottom,
        rect.w * MM_TO_PT,
        rect.h * MM_TO_PT
    );
    let _ = writeln!(
        out,
        "{} {} 8 [{} 0 0 -{} 0 {}] {{currentfile /ASCIIHexDecode filter}} false 3 colorimage",
        w, h, w, h, h
    );
    out.push_str(&hex);
    out.push_str(">\ngrestore\n");
}

fn ascii_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(data.len() * 2 + data.len() / 32 + 1);
    for (i, byte) in data.iter().enumerate() {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0F) as usize] as char);
        if i % 32 == 31 {
            out.push('\n');
        }
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::TextItem;

    #[test]
    fn eps_has_bounding_box_and_vector_paths() {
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
        let eps = String::from_utf8(render(&scene, &font).unwrap()).unwrap();
        assert!(eps.starts_with("%!PS-Adobe-3.0 EPSF-3.0"));
        assert!(eps.contains("%%BoundingBox:"));
        assert!(eps.contains("moveto"));
        assert!(eps.contains("curveto"));
        assert!(eps.ends_with("%%EOF\n"));
        assert!(!eps.contains("NaN"));
    }
}
