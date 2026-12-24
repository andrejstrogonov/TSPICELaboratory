//! Построение публикационного графика кривых (ВАХ/ВФХ и др.).
//!
//! Модуль не зависит от GUI: на вход подаются серии точек, на выходе —
//! [`Scene`], которую можно отрисовать в SVG/PDF/EPS или растр. Поддерживаются
//! линейные и логарифмические оси, «красивые» деления 1–2–5, второстепенные
//! деления логарифмической оси, легенда, сетка, обрезка кривых по области
//! графика и форматирование чисел с SI-приставками/степенями.

use std::collections::BTreeMap;

use crate::color::{Color, Rect, SERIES_PALETTE};
use crate::error::{ExportError, Result};
use crate::font::FontEngine;
use crate::scene::{circle_path, polyline_path, HAlign, Item, Point, Scene, TextItem, VAlign};

const MM_PER_PT: f32 = 25.4 / 72.0;

/// Шкала оси.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisScale {
    Linear,
    Log10,
}

/// Стиль штриха.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DashStyle {
    Solid,
    Dashed,
    Dotted,
    DashDot,
    LongDash,
}

impl DashStyle {
    pub const ALL: [Self; 5] = [
        Self::Solid,
        Self::Dashed,
        Self::Dotted,
        Self::DashDot,
        Self::LongDash,
    ];

    /// Шаблон штриховки в миллиметрах для заданной толщины линии.
    pub fn pattern_mm(&self, width_mm: f32) -> Vec<f32> {
        let w = width_mm.max(0.1);
        match self {
            Self::Solid => Vec::new(),
            Self::Dashed => vec![4.0 * w.max(1.0), 2.0 * w.max(1.0)],
            Self::Dotted => vec![0.7 * w.max(1.0), 1.4 * w.max(1.0)],
            Self::DashDot => vec![
                4.0 * w.max(1.0),
                1.4 * w.max(1.0),
                0.8 * w.max(1.0),
                1.4 * w.max(1.0),
            ],
            Self::LongDash => vec![7.0 * w.max(1.0), 2.5 * w.max(1.0)],
        }
    }
}

/// Маркер точки.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerStyle {
    None,
    Circle,
    Square,
    Triangle,
    Diamond,
    Cross,
}

impl MarkerStyle {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Circle,
        Self::Square,
        Self::Triangle,
        Self::Diamond,
        Self::Cross,
    ];
}

/// Одна серия кривой.
#[derive(Debug, Clone)]
pub struct Series {
    pub label: String,
    pub points: Vec<[f64; 2]>,
    pub color: Color,
    pub width_mm: f32,
    pub dash: Vec<f32>,
    pub marker: MarkerStyle,
}

impl Series {
    pub fn new(label: impl Into<String>, points: Vec<[f64; 2]>) -> Self {
        Self {
            label: label.into(),
            points,
            color: SERIES_PALETTE[0],
            width_mm: 0.35,
            dash: Vec::new(),
            marker: MarkerStyle::None,
        }
    }

    pub fn with_style(mut self, color: Color, dash: DashStyle, marker: MarkerStyle) -> Self {
        self.color = color;
        self.dash = dash.pattern_mm(self.width_mm);
        self.marker = marker;
        self
    }
}

/// Готовый график.
#[derive(Debug, Clone)]
pub struct Figure {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub x_scale: AxisScale,
    pub y_scale: AxisScale,
    pub series: Vec<Series>,
}

impl Figure {
    pub fn new(
        title: impl Into<String>,
        x_label: impl Into<String>,
        y_label: impl Into<String>,
    ) -> Self {
        Self {
            title: title.into(),
            x_label: x_label.into(),
            y_label: y_label.into(),
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            series: Vec::new(),
        }
    }

    pub fn with_scale(mut self, x: AxisScale, y: AxisScale) -> Self {
        self.x_scale = x;
        self.y_scale = y;
        self
    }

    pub fn add_series(&mut self, series: Series) {
        self.series.push(series);
    }
}

/// Положение легенды.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegendPosition {
    Best,
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

/// Параметры оформления графика.
#[derive(Debug, Clone)]
pub struct FigureOptions {
    pub width_mm: f32,
    pub height_mm: f32,
    pub dpi: u32,
    pub title_pt: f32,
    pub label_pt: f32,
    pub tick_pt: f32,
    pub legend_pt: f32,
    pub line_width_mm: f32,
    pub show_grid: bool,
    pub show_minor_grid: bool,
    pub show_legend: bool,
    pub legend_position: LegendPosition,
    pub margin_left_mm: f32,
    pub margin_right_mm: f32,
    pub margin_top_mm: f32,
    pub margin_bottom_mm: f32,
}

impl Default for FigureOptions {
    fn default() -> Self {
        Self {
            width_mm: 180.0,
            height_mm: 110.0,
            dpi: 600,
            title_pt: 10.0,
            label_pt: 9.0,
            tick_pt: 8.0,
            legend_pt: 8.0,
            line_width_mm: 0.35,
            show_grid: true,
            show_minor_grid: false,
            show_legend: true,
            legend_position: LegendPosition::Best,
            margin_left_mm: 20.0,
            margin_right_mm: 6.0,
            margin_top_mm: 10.0,
            margin_bottom_mm: 16.0,
        }
    }
}

impl FigureOptions {
    /// Размеры, рекомендованные для статей: 88 мм (одна колонка),
    /// 120 мм (1.5 колонки) и 180 мм (две колонки).
    pub fn single_column() -> Self {
        Self {
            width_mm: 88.0,
            height_mm: 70.0,
            title_pt: 8.0,
            label_pt: 7.5,
            tick_pt: 7.0,
            legend_pt: 6.5,
            margin_left_mm: 16.0,
            margin_bottom_mm: 13.0,
            ..Default::default()
        }
    }

    pub fn double_column() -> Self {
        Self::default()
    }

    pub fn presentation() -> Self {
        Self {
            width_mm: 240.0,
            height_mm: 150.0,
            title_pt: 14.0,
            label_pt: 12.0,
            tick_pt: 10.0,
            legend_pt: 10.0,
            line_width_mm: 0.55,
            ..Default::default()
        }
    }
}

/// Деление оси.
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct Tick {
    value: f64,
    t: f64,
    label: String,
    major: bool,
}

#[derive(Debug, Clone)]
struct AxisTicks {
    major: Vec<Tick>,
    minor: Vec<Tick>,
}

/// Данные после проверки и преобразования к экранным координатам.
struct Prepared<'a> {
    series: Vec<PreparedSeries<'a>>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
}

struct PreparedSeries<'a> {
    series: &'a Series,
    points: Vec<Point>,
}

/// Построить сцену графика.
pub fn build_figure_scene(fig: &Figure, opts: &FigureOptions, font: &FontEngine) -> Result<Scene> {
    if fig.series.is_empty() {
        return Err(ExportError::Data("нет серий для экспорта".into()));
    }
    let prepared = prepare(fig, opts)?;
    let width = opts.width_mm.max(30.0);
    let height = opts.height_mm.max(25.0);

    let x_ticks = ticks_for(
        prepared.x_min,
        prepared.x_max,
        fig.x_scale,
        opts.show_minor_grid,
    );
    let y_ticks = ticks_for(
        prepared.y_min,
        prepared.y_max,
        fig.y_scale,
        opts.show_minor_grid,
    );

    let tick_h = opts.tick_pt * MM_PER_PT;
    let label_h = opts.label_pt * MM_PER_PT;
    let title_h = if fig.title.trim().is_empty() {
        0.0
    } else {
        opts.title_pt * MM_PER_PT
    };

    let max_y_label_w = y_ticks
        .major
        .iter()
        .map(|t| font.measure(&t.label, tick_h).width_mm)
        .fold(0.0_f32, f32::max);
    let y_label_w = font.measure(&fig.y_label, label_h).width_mm;

    let left = opts
        .margin_left_mm
        .max(max_y_label_w + 6.0)
        .max(y_label_w + 5.0)
        .max(12.0);
    let right = opts.margin_right_mm.max(4.0);
    let top = opts.margin_top_mm.max(title_h + 5.0).max(6.0);
    let bottom = opts.margin_bottom_mm.max(tick_h + label_h + 7.0).max(12.0);
    let plot = Rect::new(
        left,
        top,
        (width - left - right).max(5.0),
        (height - top - bottom).max(5.0),
    );
    if plot.w < 10.0 || plot.h < 10.0 {
        return Err(ExportError::Data(format!(
            "слишком маленькая область графика при размере {}×{} мм",
            width, height
        )));
    }

    let mut scene = Scene::new(width, height, Color::WHITE);

    // Сетка.
    if opts.show_grid {
        for tick in &x_ticks.major {
            let x = map_x(tick.t, prepared.x_min, prepared.x_max, plot);
            scene.line(
                Point::new(x, plot.y),
                Point::new(x, plot.bottom()),
                Color::rgb(224, 224, 224),
                0.12,
            );
        }
        for tick in &y_ticks.major {
            let y = map_y(tick.t, prepared.y_min, prepared.y_max, plot);
            scene.line(
                Point::new(plot.x, y),
                Point::new(plot.right(), y),
                Color::rgb(224, 224, 224),
                0.12,
            );
        }
        if opts.show_minor_grid {
            for tick in &x_ticks.minor {
                let x = map_x(tick.t, prepared.x_min, prepared.x_max, plot);
                scene.line(
                    Point::new(x, plot.y),
                    Point::new(x, plot.bottom()),
                    Color::rgb(242, 242, 242),
                    0.08,
                );
            }
            for tick in &y_ticks.minor {
                let y = map_y(tick.t, prepared.y_min, prepared.y_max, plot);
                scene.line(
                    Point::new(plot.x, y),
                    Point::new(plot.right(), y),
                    Color::rgb(242, 242, 242),
                    0.08,
                );
            }
        }
    }

    // Рамка.
    scene.rect_stroked(plot, Color::BLACK, 0.25);

    // Кривые.
    for prepared_series in &prepared.series {
        let clipped = clip_polyline(&prepared_series.points, plot);
        for segment in clipped {
            if segment.len() < 2 {
                continue;
            }
            scene.push(Item::Polyline {
                points: segment,
                color: prepared_series.series.color,
                width_mm: prepared_series.series.width_mm,
                dash: prepared_series.series.dash.clone(),
                closed: false,
                fill: None,
            });
        }
        if prepared_series.series.marker != MarkerStyle::None {
            add_markers(&mut scene, prepared_series, plot);
        }
    }

    // Деления и подписи осей.
    let tick_len = 1.6;
    for tick in &x_ticks.major {
        let x = map_x(tick.t, prepared.x_min, prepared.x_max, plot);
        scene.line(
            Point::new(x, plot.bottom()),
            Point::new(x, plot.bottom() + tick_len),
            Color::BLACK,
            0.25,
        );
        let mut text = TextItem::new(
            Point::new(x, plot.bottom() + tick_len + 1.0),
            tick.label.clone(),
            tick_h,
            Color::BLACK,
        );
        text.h_align = HAlign::Center;
        text.v_align = VAlign::Top;
        scene.text(text);
    }
    for tick in &x_ticks.minor {
        let x = map_x(tick.t, prepared.x_min, prepared.x_max, plot);
        scene.line(
            Point::new(x, plot.bottom()),
            Point::new(x, plot.bottom() + tick_len * 0.55),
            Color::BLACK,
            0.18,
        );
    }
    for tick in &y_ticks.major {
        let y = map_y(tick.t, prepared.y_min, prepared.y_max, plot);
        scene.line(
            Point::new(plot.x - tick_len, y),
            Point::new(plot.x, y),
            Color::BLACK,
            0.25,
        );
        let mut text = TextItem::new(
            Point::new(plot.x - tick_len - 1.0, y),
            tick.label.clone(),
            tick_h,
            Color::BLACK,
        );
        text.h_align = HAlign::Right;
        text.v_align = VAlign::Middle;
        scene.text(text);
    }
    for tick in &y_ticks.minor {
        let y = map_y(tick.t, prepared.y_min, prepared.y_max, plot);
        scene.line(
            Point::new(plot.x - tick_len * 0.55, y),
            Point::new(plot.x, y),
            Color::BLACK,
            0.18,
        );
    }

    // Подписи осей.
    let mut x_label = TextItem::new(
        Point::new(plot.center().0, height - 1.5),
        fig.x_label.clone(),
        label_h,
        Color::BLACK,
    );
    x_label.h_align = HAlign::Center;
    x_label.v_align = VAlign::Bottom;
    scene.text(x_label);

    let mut y_label = TextItem::new(
        Point::new(1.5, plot.center().1),
        fig.y_label.clone(),
        label_h,
        Color::BLACK,
    );
    y_label.h_align = HAlign::Center;
    y_label.v_align = VAlign::Middle;
    y_label.rotation_deg = -90.0;
    scene.text(y_label);

    // Заголовок.
    if !fig.title.trim().is_empty() {
        let mut title = TextItem::new(
            Point::new(width * 0.5, 1.5),
            fig.title.clone(),
            title_h,
            Color::BLACK,
        );
        title.h_align = HAlign::Center;
        title.v_align = VAlign::Top;
        title.bold = false;
        scene.text(title);
    }

    // Легенда.
    if opts.show_legend && fig.series.len() > 0 {
        add_legend(&mut scene, fig, opts, font, plot, &prepared)?;
    }

    Ok(scene)
}

fn prepare<'a>(fig: &'a Figure, opts: &FigureOptions) -> Result<Prepared<'a>> {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for series in &fig.series {
        for &[x, y] in &series.points {
            if x.is_finite() && axis_accepts(fig.x_scale, x) {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
            }
            if y.is_finite() && axis_accepts(fig.y_scale, y) {
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }
    }
    if !x_min.is_finite() || !x_max.is_finite() || !y_min.is_finite() || !y_max.is_finite() {
        return Err(ExportError::Data(
            "все точки нефинитны или несовместимы с логарифмической шкалой".into(),
        ));
    }
    let (x_min, x_max) = expand_range(x_min, x_max, fig.x_scale);
    let (y_min, y_max) = expand_range(y_min, y_max, fig.y_scale);

    let mut prepared_series = Vec::new();
    for series in &fig.series {
        let mut points = Vec::with_capacity(series.points.len());
        for &[x, y] in &series.points {
            if !x.is_finite() || !y.is_finite() {
                points.push(Point::new(f32::NAN, f32::NAN));
                continue;
            }
            if !axis_accepts(fig.x_scale, x) || !axis_accepts(fig.y_scale, y) {
                points.push(Point::new(f32::NAN, f32::NAN));
                continue;
            }
            let tx = transform_value(fig.x_scale, x);
            let ty = transform_value(fig.y_scale, y);
            let px = map_x(tx, x_min, x_max, Rect::new(0.0, 0.0, 1.0, 1.0));
            let py = map_y(ty, y_min, y_max, Rect::new(0.0, 0.0, 1.0, 1.0));
            points.push(Point::new(px, py));
        }
        prepared_series.push(PreparedSeries { series, points });
    }
    let _ = opts;
    Ok(Prepared {
        series: prepared_series,
        x_min,
        x_max,
        y_min,
        y_max,
    })
}

fn axis_accepts(scale: AxisScale, value: f64) -> bool {
    match scale {
        AxisScale::Linear => value.is_finite(),
        AxisScale::Log10 => value.is_finite() && value > 0.0,
    }
}

fn transform_value(scale: AxisScale, value: f64) -> f64 {
    match scale {
        AxisScale::Linear => value,
        AxisScale::Log10 => value.max(1e-300).log10(),
    }
}

fn expand_range(min: f64, max: f64, scale: AxisScale) -> (f64, f64) {
    match scale {
        AxisScale::Linear => {
            if (max - min).abs() < 1e-300 {
                let delta = (min.abs() * 0.05).max(1e-12);
                (min - delta, max + delta)
            } else {
                let pad = (max - min) * 0.04;
                (min - pad, max + pad)
            }
        }
        AxisScale::Log10 => {
            let lo = min.max(1e-300).log10();
            let hi = max.max(1e-300).log10();
            if (hi - lo).abs() < 1e-12 {
                (lo - 0.5, hi + 0.5)
            } else {
                let pad = ((hi - lo) * 0.05).max(0.08);
                (lo - pad, hi + pad)
            }
        }
    }
}

fn map_x(t: f64, min: f64, max: f64, rect: Rect) -> f32 {
    let span = (max - min).max(1e-300);
    rect.x + ((t - min) / span) as f32 * rect.w
}

fn map_y(t: f64, min: f64, max: f64, rect: Rect) -> f32 {
    let span = (max - min).max(1e-300);
    rect.bottom() - ((t - min) / span) as f32 * rect.h
}

fn ticks_for(min: f64, max: f64, scale: AxisScale, with_minor: bool) -> AxisTicks {
    match scale {
        AxisScale::Linear => linear_ticks(min, max),
        AxisScale::Log10 => log_ticks(min, max, with_minor),
    }
}

fn linear_ticks(min: f64, max: f64) -> AxisTicks {
    let span = (max - min).abs();
    if !span.is_finite() || span <= 0.0 {
        return AxisTicks {
            major: vec![Tick {
                value: min,
                t: min,
                label: format_number(min, 1.0),
                major: true,
            }],
            minor: Vec::new(),
        };
    }
    let target = 6.0;
    let raw = span / target;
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
    let mut major = Vec::new();
    let mut value = start;
    let mut guard = 0;
    while value <= end + step * 1e-6 && guard < 1000 {
        let label = format_number(value, step);
        major.push(Tick {
            value,
            t: value,
            label,
            major: true,
        });
        value += step;
        guard += 1;
    }
    if major.is_empty() {
        let mid = (min + max) * 0.5;
        major.push(Tick {
            value: mid,
            t: mid,
            label: format_number(mid, step),
            major: true,
        });
    }
    // Второстепенные деления (половина шага) для линейной оси.
    let mut minor = Vec::new();
    let mut v = start - step * 0.5;
    let mut guard = 0;
    while v <= end + step * 0.5 && guard < 2000 {
        if v >= min && v <= max {
            minor.push(Tick {
                value: v,
                t: v,
                label: String::new(),
                major: false,
            });
        }
        v += step * 0.5;
        guard += 1;
    }
    AxisTicks { major, minor }
}

fn log_ticks(min: f64, max: f64, with_minor: bool) -> AxisTicks {
    let lo = min.min(max);
    let hi = max.max(min);
    let e0 = lo.floor() as i32 - 1;
    let e1 = hi.ceil() as i32 + 1;
    let mut major = Vec::new();
    let mut minor = Vec::new();
    let mut guard = 0;
    for e in e0..=e1 {
        let base = 10f64.powi(e);
        let t = e as f64;
        if t >= lo && t <= hi {
            major.push(Tick {
                value: base,
                t,
                label: format_power_of_ten(e),
                major: true,
            });
        }
        if with_minor {
            for k in 2..=9 {
                let v = base * k as f64;
                let tv = v.log10();
                if tv >= lo && tv <= hi {
                    minor.push(Tick {
                        value: v,
                        t: tv,
                        label: String::new(),
                        major: false,
                    });
                }
            }
        }
        guard += 1;
        if guard > 400 {
            break;
        }
    }
    if major.is_empty() {
        let mid = (lo + hi) * 0.5;
        major.push(Tick {
            value: 10f64.powf(mid),
            t: mid,
            label: format_power_of_ten(mid.round() as i32),
            major: true,
        });
    }
    AxisTicks { major, minor }
}

/// Форматирование числа для деления линейной оси.
pub fn format_number(value: f64, step: f64) -> String {
    if !value.is_finite() {
        return "—".into();
    }
    if value.abs() < step.abs() * 1e-9 || value == 0.0 {
        return "0".into();
    }
    let abs = value.abs();
    if abs >= 1e5 || abs < 1e-3 {
        return format_sci(value);
    }
    let mut decimals: usize = 0;
    if step > 0.0 {
        decimals = (-step.log10().floor() as i32).max(0).min(8) as usize;
    }
    let mut s = format!("{value:.decimals$}");
    if s.contains('.') {
        s = s.trim_end_matches('0').trim_end_matches('.').into();
    }
    if s == "-0" {
        s = "0".into();
    }
    s
}

/// Научная запись с Unicode-надстрочным показателем: 1.2·10⁻⁶.
pub fn format_sci(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return "0".into();
    }
    let exp = value.abs().log10().floor() as i32;
    let mantissa = value / 10f64.powi(exp);
    let mut m = format!("{mantissa:.3}");
    if m.contains('.') {
        m = m.trim_end_matches('0').trim_end_matches('.').into();
    }
    format!("{m}·10{}", superscript_number(exp))
}

/// 10ⁿ с Unicode-надстрочным показателем.
pub fn format_power_of_ten(exp: i32) -> String {
    format!("10{}", superscript_number(exp))
}

fn superscript_number(n: i32) -> String {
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

fn add_markers(scene: &mut Scene, series: &PreparedSeries<'_>, plot: Rect) {
    let n = series.points.len();
    if n == 0 {
        return;
    }
    let step = (n / 200).max(1);
    let r = 1.0;
    for (i, p) in series.points.iter().enumerate() {
        if i % step != 0 || !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let x = plot.x + p.x * plot.w;
        let y = plot.y + p.y * plot.h;
        if !plot.contains(x, y) {
            continue;
        }
        let color = series.series.color;
        match series.series.marker {
            MarkerStyle::None => {}
            MarkerStyle::Circle => {
                scene.path(circle_path(x, y, r, 20), Some(color), None);
            }
            MarkerStyle::Square => {
                scene.rect_filled(Rect::new(x - r, y - r, 2.0 * r, 2.0 * r), color);
            }
            MarkerStyle::Triangle => {
                let pts = [
                    Point::new(x, y - r * 1.2),
                    Point::new(x + r, y + r * 0.8),
                    Point::new(x - r, y + r * 0.8),
                ];
                scene.path(polyline_path(&pts, true), Some(color), None);
            }
            MarkerStyle::Diamond => {
                let pts = [
                    Point::new(x, y - r * 1.2),
                    Point::new(x + r, y),
                    Point::new(x, y + r * 1.2),
                    Point::new(x - r, y),
                ];
                scene.path(polyline_path(&pts, true), Some(color), None);
            }
            MarkerStyle::Cross => {
                scene.line(Point::new(x - r, y), Point::new(x + r, y), color, 0.35);
                scene.line(Point::new(x, y - r), Point::new(x, y + r), color, 0.35);
            }
        }
    }
}

fn add_legend(
    scene: &mut Scene,
    fig: &Figure,
    opts: &FigureOptions,
    font: &FontEngine,
    plot: Rect,
    prepared: &Prepared<'_>,
) -> Result<()> {
    let size = opts.legend_pt * MM_PER_PT;
    let entries: Vec<&Series> = fig
        .series
        .iter()
        .filter(|s| !s.label.trim().is_empty())
        .collect();
    if entries.is_empty() {
        return Ok(());
    }
    let text_w = entries
        .iter()
        .map(|s| font.measure(&s.label, size).width_mm)
        .fold(0.0_f32, f32::max);
    let row_h = (size * 1.7).max(3.0);
    let box_w = (text_w + 17.0).min(plot.w - 2.0).max(12.0);
    let box_h = (row_h * entries.len() as f32 + 3.0)
        .min(plot.h - 2.0)
        .max(row_h + 2.0);
    let inset = 2.0;
    let candidates = match opts.legend_position {
        LegendPosition::TopRight => vec![(plot.right() - inset - box_w, plot.y + inset, "TR")],
        LegendPosition::TopLeft => vec![(plot.x + inset, plot.y + inset, "TL")],
        LegendPosition::BottomRight => vec![(
            plot.right() - inset - box_w,
            plot.bottom() - inset - box_h,
            "BR",
        )],
        LegendPosition::BottomLeft => vec![(plot.x + inset, plot.bottom() - inset - box_h, "BL")],
        LegendPosition::Best => vec![
            (plot.right() - inset - box_w, plot.y + inset, "TR"),
            (plot.x + inset, plot.y + inset, "TL"),
            (
                plot.right() - inset - box_w,
                plot.bottom() - inset - box_h,
                "BR",
            ),
            (plot.x + inset, plot.bottom() - inset - box_h, "BL"),
        ],
    };
    let mut best = (
        candidates[0].0,
        candidates[0].1,
        usize::MAX,
        candidates[0].2,
    );
    for (x, y, tag) in candidates {
        let rect = Rect::new(x, y, box_w, box_h);
        let mut count = 0usize;
        for series in &prepared.series {
            for p in &series.points {
                if p.x.is_finite() && p.y.is_finite() {
                    let px = plot.x + p.x * plot.w;
                    let py = plot.y + p.y * plot.h;
                    if rect.contains(px, py) {
                        count += 1;
                    }
                }
            }
        }
        if count < best.2 {
            best = (x, y, count, tag);
        }
    }
    let _ = best.3;
    let rect = Rect::new(best.0, best.1, box_w, box_h);
    scene.rect_filled(rect, Color::rgba(255, 255, 255, 238));
    scene.rect_stroked(rect, Color::rgb(120, 120, 120), 0.18);
    let x0 = rect.x + 2.5;
    let mut y = rect.y + 2.0 + row_h * 0.5;
    for series in entries {
        let sample_end = (rect.x + 13.0).min(rect.right() - 2.0);
        scene.push(Item::Polyline {
            points: vec![Point::new(x0, y), Point::new(sample_end, y)],
            color: series.color,
            width_mm: series.width_mm,
            dash: series.dash.clone(),
            closed: false,
            fill: None,
        });
        if series.marker != MarkerStyle::None {
            let mx = (x0 + sample_end) * 0.5;
            match series.marker {
                MarkerStyle::Circle => {
                    scene.path(circle_path(mx, y, 0.8, 16), Some(series.color), None)
                }
                MarkerStyle::Square => {
                    scene.rect_filled(Rect::new(mx - 0.8, y - 0.8, 1.6, 1.6), series.color)
                }
                MarkerStyle::Triangle | MarkerStyle::Diamond => {
                    let pts = [
                        Point::new(mx, y - 0.9),
                        Point::new(mx + 0.8, y + 0.7),
                        Point::new(mx - 0.8, y + 0.7),
                    ];
                    scene.path(polyline_path(&pts, true), Some(series.color), None);
                }
                MarkerStyle::Cross => {
                    scene.line(
                        Point::new(mx - 0.7, y),
                        Point::new(mx + 0.7, y),
                        series.color,
                        0.3,
                    );
                    scene.line(
                        Point::new(mx, y - 0.7),
                        Point::new(mx, y + 0.7),
                        series.color,
                        0.3,
                    );
                }
                MarkerStyle::None => {}
            }
        }
        let mut text = TextItem::new(
            Point::new(rect.x + 14.0, y),
            series.label.clone(),
            size,
            Color::BLACK,
        );
        text.h_align = HAlign::Left;
        text.v_align = VAlign::Middle;
        scene.text(text);
        y += row_h;
    }
    Ok(())
}

/// Обрезать ломаную по прямоугольнику (Лианг–Барски), разбивая её на
/// непрерывные фрагменты на границах области.
fn clip_polyline(points: &[Point], rect: Rect) -> Vec<Vec<Point>> {
    let mut out: Vec<Vec<Point>> = Vec::new();
    let mut current: Vec<Point> = Vec::new();
    let mut prev_valid = false;
    for pair in points.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            if current.len() >= 2 {
                out.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            prev_valid = false;
            continue;
        }
        let ax = rect.x + a.x * rect.w;
        let ay = rect.y + a.y * rect.h;
        let bx = rect.x + b.x * rect.w;
        let by = rect.y + b.y * rect.h;
        if let Some(((x0, y0), (x1, y1))) = clip_segment((ax, ay), (bx, by), rect) {
            let p0 = Point::new(x0, y0);
            let p1 = Point::new(x1, y1);
            if !prev_valid || current.is_empty() {
                if current.len() >= 2 {
                    out.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
                current.push(p0);
            } else if let Some(last) = current.last() {
                if (last.x - p0.x).abs() > 1e-4 || (last.y - p0.y).abs() > 1e-4 {
                    if current.len() >= 2 {
                        out.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    current.push(p0);
                }
            }
            current.push(p1);
            prev_valid = true;
        } else {
            if current.len() >= 2 {
                out.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            prev_valid = false;
        }
    }
    if current.len() >= 2 {
        out.push(current);
    }
    out
}

fn clip_segment(
    (x0, y0): (f32, f32),
    (x1, y1): (f32, f32),
    rect: Rect,
) -> Option<((f32, f32), (f32, f32))> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let p = [-dx, dx, -dy, dy];
    let q = [
        x0 - rect.x,
        rect.right() - x0,
        y0 - rect.y,
        rect.bottom() - y0,
    ];
    for i in 0..4 {
        if p[i].abs() < 1e-9 {
            if q[i] < 0.0 {
                return None;
            }
        } else {
            let r = q[i] / p[i];
            if p[i] < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
            if t0 > t1 {
                return None;
            }
        }
    }
    Some(((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)))
}

/// Собрать Figure из кривых, сгруппированных по kind.
/// `meta` задаёт (title, x_label, y_label) для каждой группы.
pub fn figures_from_groups(
    groups: &[(&str, Vec<Series>)],
    meta: &BTreeMap<String, (String, String, String)>,
) -> Vec<(String, Figure)> {
    groups
        .iter()
        .map(|(kind, series)| {
            let (title, x_label, y_label) = meta
                .get(*kind)
                .cloned()
                .unwrap_or_else(|| (kind.to_string(), "x".into(), "y".into()));
            let mut fig = Figure::new(title, x_label, y_label);
            fig.series = series.clone();
            ((*kind).to_string(), fig)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font::FontEngine;

    fn sample_figure() -> Figure {
        let mut fig = Figure::new("Передаточные характеристики Id–Vg", "Vg [В]", "Id [А]");
        fig.x_scale = AxisScale::Linear;
        fig.y_scale = AxisScale::Log10;
        for (i, label) in ["Vd = 0.05 В", "Vd = 0.8 В"].iter().enumerate() {
            let points = (0..41)
                .map(|k| {
                    let vg = -0.2 + k as f64 * 0.02;
                    let id = 1e-10 * 10f64.powf(vg / 0.06) * (1.0 + i as f64);
                    [vg, id]
                })
                .collect();
            let mut series = Series::new(*label, points);
            series.color = SERIES_PALETTE[i];
            fig.add_series(series);
        }
        fig
    }

    #[test]
    fn builds_scene_with_axes_and_legend() {
        let font = FontEngine::bundled().unwrap();
        let fig = sample_figure();
        let scene = build_figure_scene(&fig, &FigureOptions::default(), &font).unwrap();
        assert!(scene.items.len() > 20);
        assert!(scene.items.iter().any(|i| matches!(i, Item::Text(_))));
        assert!(scene
            .items
            .iter()
            .any(|i| matches!(i, Item::Polyline { .. })));
    }

    #[test]
    fn rejects_empty_series() {
        let font = FontEngine::bundled().unwrap();
        let fig = Figure::new("empty", "x", "y");
        assert!(build_figure_scene(&fig, &FigureOptions::default(), &font).is_err());
    }

    #[test]
    fn number_formatting_handles_powers_and_zero() {
        assert_eq!(format_number(0.0, 0.1), "0");
        assert_eq!(format_power_of_ten(-6), "10⁻⁶");
        assert!(format_sci(1.23e-9).contains("10⁻⁹"));
        assert_eq!(format_number(0.5, 0.1), "0.5");
    }

    #[test]
    fn clipping_keeps_inside_segments() {
        let rect = Rect::new(0.0, 0.0, 10.0, 10.0);
        let points = vec![
            Point::new(-5.0, 5.0),
            Point::new(15.0, 5.0),
            Point::new(15.0, 20.0),
        ];
        let clipped = clip_polyline(&points, rect);
        assert!(clipped.iter().flatten().all(|p| rect.contains(p.x, p.y)));
    }
}
