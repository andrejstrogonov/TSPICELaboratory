//! Растеризация сцены в высоком разрешении (PNG/TIFF/BMP/PPM/JPEG).
//!
//! Линии рисуются с аналитическим сглаживанием (distance-to-segment),
//! текст — через `ab_glyph_rasterizer` по тем же контурам, что и в PDF/EPS/SVG.
//! Поэтому растровый экспорт геометрически совпадает с векторным.

use ab_glyph_rasterizer::{point as rpoint, Rasterizer};

use crate::color::{Color, Rect};
use crate::error::{ExportError, Result};
use crate::font::FontEngine;
use crate::image::RgbaImage;
use crate::scene::{path_bounds, FillRule, Item, PathCmd, Point, Scene};

pub fn render_scene(scene: &Scene, dpi: u32, font: &FontEngine) -> Result<RgbaImage> {
    let dpi = dpi.clamp(36, 2400);
    let px_per_mm = dpi as f32 / 25.4;
    let width = (scene.width_mm * px_per_mm).ceil().max(1.0) as usize;
    let height = (scene.height_mm * px_per_mm).ceil().max(1.0) as usize;
    if width > 20_000 || height > 20_000 || width.saturating_mul(height) > 200_000_000 {
        return Err(ExportError::Image(format!(
            "растр {}×{} слишком большой (dpi={dpi}); уменьшите размер или разрешение",
            width, height
        )));
    }
    let mut canvas = Canvas {
        image: RgbaImage::new(width, height, scene.background.flattened_on(Color::WHITE)),
        ppm: px_per_mm,
    };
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
                let pts: Vec<Point> = points
                    .iter()
                    .map(|p| Point::new(p.x * px_per_mm, p.y * px_per_mm))
                    .collect();
                if let Some(fill) = fill {
                    canvas.fill_polygon(&pts, *fill);
                }
                let half = (*width_mm * px_per_mm * 0.5).max(0.35);
                if dash.is_empty() {
                    for pair in pts.windows(2) {
                        canvas.draw_capsule(pair[0], pair[1], half, *color);
                    }
                } else {
                    let pattern: Vec<f32> = dash.iter().map(|v| v * px_per_mm).collect();
                    for (a, b) in dashed_segments(&pts, &pattern) {
                        canvas.draw_capsule(a, b, half, *color);
                    }
                }
                let _ = closed;
            }
            Item::Rect { rect, fill, stroke } => {
                if let Some(fill) = fill {
                    canvas.fill_rect(*rect, *fill);
                }
                if let Some((color, width_mm)) = stroke {
                    let half = (width_mm * px_per_mm * 0.5).max(0.35);
                    let pts = [
                        Point::new(rect.x * px_per_mm, rect.y * px_per_mm),
                        Point::new(rect.right() * px_per_mm, rect.y * px_per_mm),
                        Point::new(rect.right() * px_per_mm, rect.bottom() * px_per_mm),
                        Point::new(rect.x * px_per_mm, rect.bottom() * px_per_mm),
                        Point::new(rect.x * px_per_mm, rect.y * px_per_mm),
                    ];
                    for pair in pts.windows(2) {
                        canvas.draw_capsule(pair[0], pair[1], half, *color);
                    }
                }
            }
            Item::Path {
                cmds,
                fill,
                stroke,
                fill_rule,
            } => {
                let subpaths = flatten_path(cmds, px_per_mm);
                if let Some(fill) = fill {
                    for sub in &subpaths {
                        canvas.fill_polygon_rule(sub, *fill, *fill_rule);
                    }
                }
                if let Some((color, width_mm)) = stroke {
                    let half = (width_mm * px_per_mm * 0.5).max(0.35);
                    for sub in &subpaths {
                        for pair in sub.windows(2) {
                            canvas.draw_capsule(pair[0], pair[1], half, *color);
                        }
                    }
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
                    let cmds_px: Vec<PathCmd> = glyph
                        .cmds
                        .iter()
                        .map(|cmd| scale_cmd(cmd, px_per_mm))
                        .collect();
                    canvas.draw_glyph(&cmds_px, text.color);
                    if text.bold {
                        let shifted: Vec<PathCmd> = cmds_px
                            .iter()
                            .map(|cmd| shift_cmd(cmd, text.size_mm * px_per_mm * 0.035, 0.0))
                            .collect();
                        canvas.draw_glyph(&shifted, text.color);
                    }
                }
            }
            Item::Image { rect, image } => {
                canvas.blit_image(*rect, image);
            }
        }
    }
    Ok(canvas.image)
}

struct Canvas {
    image: RgbaImage,
    ppm: f32,
}

impl Canvas {
    fn fill_rect(&mut self, rect: Rect, color: Color) {
        let x0 = rect.x * self.ppm;
        let x1 = rect.right() * self.ppm;
        let y0 = rect.y * self.ppm;
        let y1 = rect.bottom() * self.ppm;
        let ix0 = x0.floor().max(0.0) as usize;
        let ix1 = x1.ceil().min(self.image.width as f32) as usize;
        let iy0 = y0.floor().max(0.0) as usize;
        let iy1 = y1.ceil().min(self.image.height as f32) as usize;
        if ix0 >= ix1 || iy0 >= iy1 {
            return;
        }
        for py in iy0..iy1 {
            let oy = ((py as f32 + 1.0).min(y1) - (py as f32).max(y0)).clamp(0.0, 1.0);
            if oy <= 0.0 {
                continue;
            }
            for px in ix0..ix1 {
                let ox = ((px as f32 + 1.0).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                let cov = ox * oy;
                if cov > 0.0 {
                    self.image.blend_pixel(px, py, color, cov);
                }
            }
        }
    }

    fn fill_polygon(&mut self, points: &[Point], color: Color) {
        self.fill_polygon_rule(points, color, FillRule::EvenOdd);
    }

    fn fill_polygon_rule(&mut self, points: &[Point], color: Color, _rule: FillRule) {
        if points.len() < 3 {
            return;
        }
        let min_y = points.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let max_y = points.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
        if !min_y.is_finite() || !max_y.is_finite() {
            return;
        }
        let y0 = min_y.floor().max(0.0) as usize;
        let y1 = max_y.ceil().min(self.image.height as f32) as usize;
        if y0 >= y1 {
            return;
        }
        let x_min = points.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let x_max = points.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
        let bx0 = x_min.floor().max(0.0) as usize;
        let bx1 = x_max.ceil().min(self.image.width as f32) as usize;
        if bx0 >= bx1 {
            return;
        }
        let mut coverage = vec![0.0f32; bx1 - bx0];
        for py in y0..y1 {
            coverage.fill(0.0);
            for sub in 0..4 {
                let y = py as f32 + (sub as f32 + 0.5) / 4.0;
                let mut xs: Vec<f32> = Vec::new();
                let mut prev = points[points.len() - 1];
                for &p in points {
                    if (prev.y > y) != (p.y > y) {
                        let t = (y - prev.y) / (p.y - prev.y);
                        xs.push(prev.x + t * (p.x - prev.x));
                    }
                    prev = p;
                }
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                for pair in xs.chunks_exact(2) {
                    let a = pair[0].max(bx0 as f32);
                    let b = pair[1].min(bx1 as f32);
                    if b <= a {
                        continue;
                    }
                    let ia = a.floor() as usize;
                    let ib = b.ceil() as usize;
                    for px in ia..ib.min(bx1) {
                        let left = (px as f32).max(a);
                        let right = ((px + 1) as f32).min(b);
                        if right > left {
                            coverage[px - bx0] += (right - left) * 0.25;
                        }
                    }
                }
            }
            for (i, cov) in coverage.iter().enumerate() {
                if *cov > 0.0 {
                    self.image
                        .blend_pixel(bx0 + i, py, color, cov.min(1.0));
                }
            }
        }
    }

    fn draw_capsule(&mut self, a: Point, b: Point, half_w: f32, color: Color) {
        if !a.x.is_finite()
            || !a.y.is_finite()
            || !b.x.is_finite()
            || !b.y.is_finite()
            || half_w <= 0.0
        {
            return;
        }
        let min_x = (a.x.min(b.x) - half_w - 1.0).floor().max(0.0) as usize;
        let max_x = (a.x.max(b.x) + half_w + 1.0)
            .ceil()
            .min(self.image.width as f32) as usize;
        let min_y = (a.y.min(b.y) - half_w - 1.0).floor().max(0.0) as usize;
        let max_y = (a.y.max(b.y) + half_w + 1.0)
            .ceil()
            .min(self.image.height as f32) as usize;
        if min_x >= max_x || min_y >= max_y {
            return;
        }
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len2 = dx * dx + dy * dy;
        for py in min_y..max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..max_x {
                let cx = px as f32 + 0.5;
                let t = if len2 < 1e-12 {
                    0.0
                } else {
                    (((cx - a.x) * dx + (cy - a.y) * dy) / len2).clamp(0.0, 1.0)
                };
                let qx = a.x + t * dx;
                let qy = a.y + t * dy;
                let dist = ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt();
                let cov = (half_w + 0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.image.blend_pixel(px, py, color, cov);
                }
            }
        }
    }

    fn draw_glyph(&mut self, cmds: &[PathCmd], color: Color) {
        let Some(bounds) = path_bounds(cmds) else {
            return;
        };
        let margin = 2.0;
        let x0 = (bounds.x - margin).floor().max(0.0);
        let y0 = (bounds.y - margin).floor().max(0.0);
        let x1 = (bounds.right() + margin).ceil().min(self.image.width as f32);
        let y1 = (bounds.bottom() + margin).ceil().min(self.image.height as f32);
        let w = (x1 - x0).max(0.0) as usize;
        let h = (y1 - y0).max(0.0) as usize;
        if w == 0 || h == 0 {
            return;
        }
        let mut rast = Rasterizer::new(w, h);
        let mut current = None;
        for cmd in cmds {
            match *cmd {
                PathCmd::Move(p) => current = Some(p),
                PathCmd::Line(p) => {
                    if let Some(q) = current {
                        rast.draw_line(
                            rpoint(q.x - x0, q.y - y0),
                            rpoint(p.x - x0, p.y - y0),
                        );
                    }
                    current = Some(p);
                }
                PathCmd::Quad { ctrl, to } => {
                    if let Some(q) = current {
                        rast.draw_quad(
                            rpoint(q.x - x0, q.y - y0),
                            rpoint(ctrl.x - x0, ctrl.y - y0),
                            rpoint(to.x - x0, to.y - y0),
                        );
                    }
                    current = Some(to);
                }
                PathCmd::Cubic { c1, c2, to } => {
                    if let Some(q) = current {
                        rast.draw_cubic(
                            rpoint(q.x - x0, q.y - y0),
                            rpoint(c1.x - x0, c1.y - y0),
                            rpoint(c2.x - x0, c2.y - y0),
                            rpoint(to.x - x0, to.y - y0),
                        );
                    }
                    current = Some(to);
                }
                PathCmd::Close => current = None,
            }
        }
        let origin_x = x0 as usize;
        let origin_y = y0 as usize;
        rast.for_each_pixel_2d(|x, y, alpha| {
            if alpha > 0.0 {
                let px = origin_x + x as usize;
                let py = origin_y + y as usize;
                self.image.blend_pixel(px, py, color, alpha);
            }
        });
    }

    fn blit_image(&mut self, rect: Rect, image: &RgbaImage) {
        let x0f = rect.x * self.ppm;
        let y0f = rect.y * self.ppm;
        let x1f = rect.right() * self.ppm;
        let y1f = rect.bottom() * self.ppm;
        let x0 = x0f.max(0.0).floor() as usize;
        let y0 = y0f.max(0.0).floor() as usize;
        let x1 = x1f.min(self.image.width as f32).ceil() as usize;
        let y1 = y1f.min(self.image.height as f32).ceil() as usize;
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let dest_w = x1 - x0;
        let dest_h = y1 - y0;
        // Быстрый путь: размеры совпадают — копируем пиксели без пересэмплинга.
        if dest_w == image.width && dest_h == image.height {
            for y in 0..dest_h {
                for x in 0..dest_w {
                    let c = image.pixel(x, y);
                    let bg = self.image.pixel(x0 + x, y0 + y);
                    self.image.set_pixel(x0 + x, y0 + y, bg.over(c));
                }
            }
            return;
        }
        for y in 0..dest_h {
            let v = (y as f32 + 0.5) / dest_h as f32;
            for x in 0..dest_w {
                let u = (x as f32 + 0.5) / dest_w as f32;
                let c = image.sample_bilinear(u, v);
                let bg = self.image.pixel(x0 + x, y0 + y);
                self.image.set_pixel(x0 + x, y0 + y, bg.over(c));
            }
        }
    }
}

fn dashed_segments(points: &[Point], pattern: &[f32]) -> Vec<(Point, Point)> {
    if pattern.is_empty() || pattern.iter().all(|v| *v <= 0.0) {
        return points.windows(2).map(|p| (p[0], p[1])).collect();
    }
    let mut out = Vec::new();
    let mut pat_idx = 0usize;
    let mut pat_left = pattern[0].max(0.01);
    let mut on = true;
    for pair in points.windows(2) {
        let mut a = pair[0];
        let b = pair[1];
        let seg_len = ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt();
        if seg_len <= 1e-9 {
            continue;
        }
        let dir = ((b.x - a.x) / seg_len, (b.y - a.y) / seg_len);
        let mut traveled = 0.0;
        while traveled < seg_len - 1e-9 {
            let remain = seg_len - traveled;
            let step = pat_left.min(remain);
            let start = Point::new(a.x + dir.0 * traveled, a.y + dir.1 * traveled);
            traveled += step;
            let end = Point::new(a.x + dir.0 * traveled, a.y + dir.1 * traveled);
            if on {
                out.push((start, end));
            }
            pat_left -= step;
            if pat_left <= 1e-6 {
                pat_idx = (pat_idx + 1) % pattern.len();
                pat_left = pattern[pat_idx].max(0.01);
                on = !on;
            }
        }
        a = b;
        let _ = a;
    }
    out
}

fn flatten_path(cmds: &[PathCmd], scale: f32) -> Vec<Vec<Point>> {
    let mut out = Vec::new();
    let mut current: Vec<Point> = Vec::new();
    let mut pos = Point::new(0.0, 0.0);
    let mut start = Point::new(0.0, 0.0);
    for cmd in cmds {
        match *cmd {
            PathCmd::Move(p) => {
                if current.len() >= 2 {
                    out.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
                pos = Point::new(p.x * scale, p.y * scale);
                start = pos;
                current.push(pos);
            }
            PathCmd::Line(p) => {
                pos = Point::new(p.x * scale, p.y * scale);
                current.push(pos);
            }
            PathCmd::Quad { ctrl, to } => {
                let c = Point::new(ctrl.x * scale, ctrl.y * scale);
                let t = Point::new(to.x * scale, to.y * scale);
                flatten_quad(pos, c, t, &mut current);
                pos = t;
            }
            PathCmd::Cubic { c1, c2, to } => {
                let c1 = Point::new(c1.x * scale, c1.y * scale);
                let c2 = Point::new(c2.x * scale, c2.y * scale);
                let t = Point::new(to.x * scale, to.y * scale);
                flatten_cubic(pos, c1, c2, t, &mut current);
                pos = t;
            }
            PathCmd::Close => {
                if current.len() >= 2 {
                    current.push(start);
                    out.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
                pos = start;
            }
        }
    }
    if current.len() >= 2 {
        out.push(current);
    }
    out
}

fn flatten_quad(a: Point, c: Point, b: Point, out: &mut Vec<Point>) {
    let n = 16;
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let mt = 1.0 - t;
        out.push(Point::new(
            mt * mt * a.x + 2.0 * mt * t * c.x + t * t * b.x,
            mt * mt * a.y + 2.0 * mt * t * c.y + t * t * b.y,
        ));
    }
}

fn flatten_cubic(a: Point, c1: Point, c2: Point, b: Point, out: &mut Vec<Point>) {
    let n = 20;
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let mt = 1.0 - t;
        out.push(Point::new(
            mt * mt * mt * a.x
                + 3.0 * mt * mt * t * c1.x
                + 3.0 * mt * t * t * c2.x
                + t * t * t * b.x,
            mt * mt * mt * a.y
                + 3.0 * mt * mt * t * c1.y
                + 3.0 * mt * t * t * c2.y
                + t * t * t * b.y,
        ));
    }
}

fn scale_cmd(cmd: &PathCmd, s: f32) -> PathCmd {
    match *cmd {
        PathCmd::Move(p) => PathCmd::Move(Point::new(p.x * s, p.y * s)),
        PathCmd::Line(p) => PathCmd::Line(Point::new(p.x * s, p.y * s)),
        PathCmd::Quad { ctrl, to } => PathCmd::Quad {
            ctrl: Point::new(ctrl.x * s, ctrl.y * s),
            to: Point::new(to.x * s, to.y * s),
        },
        PathCmd::Cubic { c1, c2, to } => PathCmd::Cubic {
            c1: Point::new(c1.x * s, c1.y * s),
            c2: Point::new(c2.x * s, c2.y * s),
            to: Point::new(to.x * s, to.y * s),
        },
        PathCmd::Close => PathCmd::Close,
    }
}

fn shift_cmd(cmd: &PathCmd, dx: f32, dy: f32) -> PathCmd {
    match *cmd {
        PathCmd::Move(p) => PathCmd::Move(Point::new(p.x + dx, p.y + dy)),
        PathCmd::Line(p) => PathCmd::Line(Point::new(p.x + dx, p.y + dy)),
        PathCmd::Quad { ctrl, to } => PathCmd::Quad {
            ctrl: Point::new(ctrl.x + dx, ctrl.y + dy),
            to: Point::new(to.x + dx, to.y + dy),
        },
        PathCmd::Cubic { c1, c2, to } => PathCmd::Cubic {
            c1: Point::new(c1.x + dx, c1.y + dy),
            c2: Point::new(c2.x + dx, c2.y + dy),
            to: Point::new(to.x + dx, to.y + dy),
        },
        PathCmd::Close => PathCmd::Close,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{TextItem, VAlign, HAlign};

    #[test]
    fn raster_scene_has_non_white_pixels() {
        let font = FontEngine::bundled().unwrap();
        let mut scene = Scene::new(60.0, 40.0, Color::WHITE);
        scene.line(
            Point::new(5.0, 5.0),
            Point::new(55.0, 35.0),
            Color::BLACK,
            0.4,
        );
        let mut text = TextItem::new(Point::new(10.0, 20.0), "Id–Vg", 4.0, Color::BLACK);
        text.h_align = HAlign::Left;
        text.v_align = VAlign::Baseline;
        scene.text(text);
        let img = render_scene(&scene, 300, &font).unwrap();
        let expected = (60.0_f32 * 300.0 / 25.4).ceil() as usize;
        assert_eq!(img.width, expected);
        let non_white = img
            .rgba
            .chunks(4)
            .filter(|p| p[0] < 250 || p[1] < 250 || p[2] < 250)
            .count();
        assert!(non_white > 100, "non_white={non_white}");
    }

    #[test]
    fn dashes_produce_segments() {
        let points = vec![Point::new(0.0, 0.0), Point::new(100.0, 0.0)];
        let segs = dashed_segments(&points, &[10.0, 5.0]);
        assert!(segs.len() >= 5);
        assert!(segs.iter().all(|(a, b)| a.x <= b.x));
    }
}
