//! SVG 1.1: истинно векторный формат для статей и вёрстки.
//!
//! Текст экспортируется контурами глифов, поэтому кириллица и символы
//! (µ, ⁻, ²) не зависят от шрифтов, установленных у читателя. Растровые
//! карты полей встраиваются как PNG data-URI.

use std::fmt::Write as _;

use crate::base64;
use crate::color::Color;
use crate::error::{ExportError, Result};
use crate::font::FontEngine;
use crate::image::{encode_image, RasterFormat};
use crate::scene::{FillRule, Item, PathCmd, Scene};

pub fn render(scene: &Scene, font: &FontEngine) -> Result<String> {
    let mut out = String::new();
    writeln!(out, r#"<?xml version="1.0" encoding="UTF-8"?>"#).ok();
    writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" width="{w:.3}mm" height="{h:.3}mm" viewBox="0 0 {w:.3} {h:.3}" shape-rendering="geometricPrecision">"#,
        w = scene.width_mm,
        h = scene.height_mm
    )
    .ok();
    writeln!(out, "  <desc>TSPICE Laboratory — publication figure</desc>").ok();
    let bg = scene.background;
    if bg.a > 0 {
        writeln!(
            out,
            r#"  <rect x="0" y="0" width="{:.3}" height="{:.3}" {}/>"#,
            scene.width_mm,
            scene.height_mm,
            fill_attrs(bg)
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
                let tag = if *closed { "polygon" } else { "polyline" };
                let pts = points
                    .iter()
                    .map(|p| format!("{:.3},{:.3}", p.x, p.y))
                    .collect::<Vec<_>>()
                    .join(" ");
                let fill_attr = match fill {
                    Some(c) => format!("fill=\"{}\"", hex(*c)),
                    None => "fill=\"none\"".to_string(),
                };
                let dash_attr = if dash.is_empty() {
                    String::new()
                } else {
                    format!(
                        " stroke-dasharray=\"{}\"",
                        dash.iter()
                            .map(|v| format!("{v:.3}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                };
                writeln!(
                    out,
                    r#"  <{tag} points="{pts}" stroke="{}" stroke-width="{:.3}" stroke-opacity="{:.3}" stroke-linecap="round" stroke-linejoin="round"{dash_attr} {fill_attr}/>"#,
                    hex(*color),
                    width_mm,
                    color.a as f32 / 255.0
                )
                .ok();
            }
            Item::Rect { rect, fill, stroke } => {
                let fill_attr = fill
                    .map(|c| fill_attrs(c))
                    .unwrap_or_else(|| "fill=\"none\"".into());
                let stroke_attr = stroke
                    .map(|(c, w)| {
                        format!(
                            " stroke=\"{}\" stroke-width=\"{:.3}\" stroke-opacity=\"{:.3}\"",
                            hex(c),
                            w,
                            c.a as f32 / 255.0
                        )
                    })
                    .unwrap_or_default();
                writeln!(
                    out,
                    r#"  <rect x="{:.3}" y="{:.3}" width="{:.3}" height="{:.3}" {fill_attr}{stroke_attr}/>"#,
                    rect.x, rect.y, rect.w, rect.h
                )
                .ok();
            }
            Item::Path {
                cmds,
                fill,
                stroke,
                fill_rule,
            } => {
                let d = path_d(cmds);
                if d.is_empty() {
                    continue;
                }
                let fill_attr = fill
                    .map(|c| fill_attrs(c))
                    .unwrap_or_else(|| "fill=\"none\"".into());
                let stroke_attr = stroke
                    .map(|(c, w)| {
                        format!(
                            " stroke=\"{}\" stroke-width=\"{:.3}\" stroke-opacity=\"{:.3}\" stroke-linejoin=\"round\"",
                            hex(c),
                            w,
                            c.a as f32 / 255.0
                        )
                    })
                    .unwrap_or_default();
                let rule = match fill_rule {
                    FillRule::NonZero => "nonzero",
                    FillRule::EvenOdd => "evenodd",
                };
                writeln!(
                    out,
                    r#"  <path d="{d}" {fill_attr} fill-rule="{rule}"{stroke_attr}/>"#
                )
                .ok();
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
                    let d = path_d(&glyph.cmds);
                    if d.is_empty() {
                        continue;
                    }
                    let stroke = if text.bold {
                        format!(
                            r#" stroke="{}" stroke-width="{:.3}" stroke-linejoin="round""#,
                            hex(text.color),
                            text.size_mm * 0.055
                        )
                    } else {
                        String::new()
                    };
                    writeln!(
                        out,
                        r#"  <path d="{d}" {} {stroke}/>"#,
                        fill_attrs(text.color)
                    )
                    .ok();
                }
            }
            Item::Image { rect, image } => {
                let png = encode_image(image, RasterFormat::Png, 600)?;
                let b64 = base64::encode(&png);
                writeln!(
                    out,
                    r#"  <image x="{:.3}" y="{:.3}" width="{:.3}" height="{:.3}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64}"/>"#,
                    rect.x, rect.y, rect.w, rect.h
                )
                .ok();
            }
        }
    }
    writeln!(out, "</svg>").ok();
    if out.len() > 512 * 1024 * 1024 {
        return Err(ExportError::Format("SVG превысил 512 МБ".into()));
    }
    Ok(out)
}

fn hex(c: Color) -> String {
    format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b)
}

fn fill_attrs(c: Color) -> String {
    format!(
        "fill=\"{}\" fill-opacity=\"{:.3}\"",
        hex(c),
        c.a as f32 / 255.0
    )
}

fn path_d(cmds: &[PathCmd]) -> String {
    let mut d = String::new();
    for cmd in cmds {
        match *cmd {
            PathCmd::Move(p) => {
                let _ = write!(d, "M{p:.3},{q:.3} ", p = p.x, q = p.y);
            }
            PathCmd::Line(p) => {
                let _ = write!(d, "L{p:.3},{q:.3} ", p = p.x, q = p.y);
            }
            PathCmd::Quad { ctrl, to } => {
                let _ = write!(
                    d,
                    "Q{cx:.3},{cy:.3} {x:.3},{y:.3} ",
                    cx = ctrl.x,
                    cy = ctrl.y,
                    x = to.x,
                    y = to.y
                );
            }
            PathCmd::Cubic { c1, c2, to } => {
                let _ = write!(
                    d,
                    "C{a:.3},{b:.3} {c:.3},{e:.3} {x:.3},{y:.3} ",
                    a = c1.x,
                    b = c1.y,
                    c = c2.x,
                    e = c2.y,
                    x = to.x,
                    y = to.y
                );
            }
            PathCmd::Close => {
                d.push_str("Z ");
            }
        }
    }
    d.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Rect;
    use crate::scene::{Point, TextItem};

    #[test]
    fn svg_contains_vector_text_and_shapes() {
        let font = FontEngine::bundled().unwrap();
        let mut scene = Scene::new(80.0, 60.0, Color::WHITE);
        scene.line(
            Point::new(0.0, 0.0),
            Point::new(10.0, 10.0),
            Color::BLACK,
            0.3,
        );
        scene.rect_filled(Rect::new(5.0, 5.0, 20.0, 10.0), Color::rgb(255, 0, 0));
        scene.text(TextItem::new(
            Point::new(10.0, 20.0),
            "Id–Vg, мкА",
            4.0,
            Color::BLACK,
        ));
        let svg = render(&scene, &font).unwrap();
        assert!(svg.starts_with("<?xml"));
        assert!(svg.contains("<svg"));
        assert!(svg.contains("<path"));
        assert!(svg.contains("<polyline"));
        assert!(!svg.contains("NaN"));
    }
}
