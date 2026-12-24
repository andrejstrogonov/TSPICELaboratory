//! Единая векторно-растровая сцена рисунка.
//!
//! Одна и та же сцена рендерится в SVG, PDF, EPS и в растр (PNG/TIFF/...),
//! поэтому геометрия, подписи, легенда и цветовые шкалы выглядят одинаково
//! во всех форматах. Координаты — миллиметры, начало в левом верхнем углу,
//! ось Y направлена вниз (как в экранных и издательских макетах).

use std::sync::Arc;

use crate::color::{Color, Rect};
use crate::image::RgbaImage;

/// Точка в миллиметрах.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl From<(f32, f32)> for Point {
    fn from(value: (f32, f32)) -> Self {
        Self::new(value.0, value.1)
    }
}

/// Команда векторного контура.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathCmd {
    Move(Point),
    Line(Point),
    Quad { ctrl: Point, to: Point },
    Cubic { c1: Point, c2: Point, to: Point },
    Close,
}

impl PathCmd {
    pub fn end(&self) -> Option<Point> {
        match self {
            Self::Move(p) | Self::Line(p) => Some(*p),
            Self::Quad { to, .. } | Self::Cubic { to, .. } => Some(*to),
            Self::Close => None,
        }
    }
}

/// Правило заливки.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    NonZero,
    EvenOdd,
}

/// Горизонтальное выравнивание текста относительно точки привязки.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HAlign {
    Left,
    Center,
    Right,
}

/// Вертикальное выравнивание текста относительно точки привязки.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VAlign {
    /// Базовая линия (как в типографике).
    Baseline,
    /// Верх строки.
    Top,
    /// Середина строки (по типографским метрикам).
    Middle,
    /// Низ строки (с учётом выносных элементов).
    Bottom,
}

/// Текстовая надпись. Текст всегда экспортируется векторными контурами
/// глифов, поэтому кириллица не зависит от наличия шрифта у редактора.
#[derive(Debug, Clone, PartialEq)]
pub struct TextItem {
    pub pos: Point,
    pub text: String,
    pub size_mm: f32,
    pub color: Color,
    /// Поворот вокруг точки привязки, градусы (положительный — по часовой).
    pub rotation_deg: f32,
    pub h_align: HAlign,
    pub v_align: VAlign,
    pub bold: bool,
}

impl TextItem {
    pub fn new(pos: impl Into<Point>, text: impl Into<String>, size_mm: f32, color: Color) -> Self {
        Self {
            pos: pos.into(),
            text: text.into(),
            size_mm,
            color,
            rotation_deg: 0.0,
            h_align: HAlign::Left,
            v_align: VAlign::Baseline,
            bold: false,
        }
    }
}

/// Элемент сцены.
#[derive(Debug, Clone)]
pub enum Item {
    /// Ломаная (или замкнутый многоугольник) с опциональной заливкой.
    Polyline {
        points: Vec<Point>,
        color: Color,
        width_mm: f32,
        dash: Vec<f32>,
        closed: bool,
        fill: Option<Color>,
    },
    /// Прямоугольник.
    Rect {
        rect: Rect,
        fill: Option<Color>,
        stroke: Option<(Color, f32)>,
    },
    /// Произвольный контур (текст, маркеры, изолинии).
    Path {
        cmds: Vec<PathCmd>,
        fill: Option<Color>,
        stroke: Option<(Color, f32)>,
        fill_rule: FillRule,
    },
    /// Текст (векторные контуры глифов).
    Text(TextItem),
    /// Готовое растровое изображение (карта поля, трассировка лучей).
    Image { rect: Rect, image: Arc<RgbaImage> },
}

/// Полная сцена рисунка.
#[derive(Debug, Clone)]
pub struct Scene {
    pub width_mm: f32,
    pub height_mm: f32,
    pub background: Color,
    pub items: Vec<Item>,
}

impl Scene {
    pub fn new(width_mm: f32, height_mm: f32, background: Color) -> Self {
        Self {
            width_mm: width_mm.max(1.0),
            height_mm: height_mm.max(1.0),
            background,
            items: Vec::new(),
        }
    }

    pub fn push(&mut self, item: Item) {
        self.items.push(item);
    }

    pub fn line(&mut self, a: Point, b: Point, color: Color, width_mm: f32) {
        self.push(Item::Polyline {
            points: vec![a, b],
            color,
            width_mm,
            dash: Vec::new(),
            closed: false,
            fill: None,
        });
    }

    pub fn rect_filled(&mut self, rect: Rect, fill: Color) {
        self.push(Item::Rect {
            rect,
            fill: Some(fill),
            stroke: None,
        });
    }

    pub fn rect_stroked(&mut self, rect: Rect, stroke: Color, width_mm: f32) {
        self.push(Item::Rect {
            rect,
            fill: None,
            stroke: Some((stroke, width_mm)),
        });
    }

    pub fn text(&mut self, item: TextItem) {
        self.push(Item::Text(item));
    }

    pub fn path(&mut self, cmds: Vec<PathCmd>, fill: Option<Color>, stroke: Option<(Color, f32)>) {
        self.push(Item::Path {
            cmds,
            fill,
            stroke,
            fill_rule: FillRule::NonZero,
        });
    }

    pub fn image(&mut self, rect: Rect, image: Arc<RgbaImage>) {
        self.push(Item::Image { rect, image });
    }
}

/// Построить контур окружности (для маркеров легенды и точек).
pub fn circle_path(cx: f32, cy: f32, r: f32, segments: usize) -> Vec<PathCmd> {
    let n = segments.max(12);
    let mut cmds = Vec::with_capacity(n + 2);
    for i in 0..=n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU;
        let p = Point::new(cx + r * a.cos(), cy + r * a.sin());
        if i == 0 {
            cmds.push(PathCmd::Move(p));
        } else {
            cmds.push(PathCmd::Line(p));
        }
    }
    cmds.push(PathCmd::Close);
    cmds
}

/// Полилиния из точек.
pub fn polyline_path(points: &[Point], close: bool) -> Vec<PathCmd> {
    let mut cmds = Vec::with_capacity(points.len() + 1);
    for (i, p) in points.iter().enumerate() {
        if i == 0 {
            cmds.push(PathCmd::Move(*p));
        } else {
            cmds.push(PathCmd::Line(*p));
        }
    }
    if close {
        cmds.push(PathCmd::Close);
    }
    cmds
}

/// Преобразовать команды контура: масштаб, поворот вокруг точки, сдвиг.
pub fn transform_path(
    cmds: &[PathCmd],
    scale: f32,
    rotation_rad: f32,
    pivot: Point,
    shift: Point,
) -> Vec<PathCmd> {
    let (sin, cos) = rotation_rad.sin_cos();
    let map = |p: Point| -> Point {
        let x = (p.x * scale) - pivot.x;
        let y = (p.y * scale) - pivot.y;
        Point::new(
            pivot.x + x * cos - y * sin + shift.x,
            pivot.y + x * sin + y * cos + shift.y,
        )
    };
    cmds.iter()
        .map(|cmd| match *cmd {
            PathCmd::Move(p) => PathCmd::Move(map(p)),
            PathCmd::Line(p) => PathCmd::Line(map(p)),
            PathCmd::Quad { ctrl, to } => PathCmd::Quad {
                ctrl: map(ctrl),
                to: map(to),
            },
            PathCmd::Cubic { c1, c2, to } => PathCmd::Cubic {
                c1: map(c1),
                c2: map(c2),
                to: map(to),
            },
            PathCmd::Close => PathCmd::Close,
        })
        .collect()
}

/// Габариты контура (без учёта кривизны Безье — по опорным точкам).
pub fn path_bounds(cmds: &[PathCmd]) -> Option<Rect> {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut visit = |p: Point| {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    };
    for cmd in cmds {
        match *cmd {
            PathCmd::Move(p) | PathCmd::Line(p) => visit(p),
            PathCmd::Quad { ctrl, to } => {
                visit(ctrl);
                visit(to);
            }
            PathCmd::Cubic { c1, c2, to } => {
                visit(c1);
                visit(c2);
                visit(to);
            }
            PathCmd::Close => {}
        }
    }
    if min_x.is_finite() {
        Some(Rect::new(min_x, min_y, max_x - min_x, max_y - min_y))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_rotates_around_pivot() {
        let cmds = vec![PathCmd::Move(Point::new(1.0, 0.0))];
        let out = transform_path(
            &cmds,
            1.0,
            std::f32::consts::FRAC_PI_2,
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
        );
        if let PathCmd::Move(p) = out[0] {
            assert!(p.x.abs() < 1e-5 && (p.y - 1.0).abs() < 1e-5);
        } else {
            panic!("expected move");
        }
    }

    #[test]
    fn circle_is_closed_and_bounded() {
        let cmds = circle_path(0.0, 0.0, 2.0, 24);
        let b = path_bounds(&cmds).unwrap();
        assert!((b.w - 4.0).abs() < 0.5);
        assert!(matches!(cmds.last(), Some(PathCmd::Close)));
    }
}
