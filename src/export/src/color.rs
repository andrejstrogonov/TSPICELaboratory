//! Цвета, палитры и колормапы для публикационных рисунков.
//!
//! Все палитры заданы в sRGB и интерполируются линейно между опорными
//! точками. Для карт полей по умолчанию используется Viridis — палитра,
//! рекомендованная для печати и воспринимаемая людьми с нарушениями
//! цветового зрения (в отличие от «радуги»).

use std::fmt;

/// Цвет sRGB с альфа-каналом (0..255).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub const TRANSPARENT: Self = Self::rgba(0, 0, 0, 0);
    pub const WHITE: Self = Self::rgb(255, 255, 255);
    pub const BLACK: Self = Self::rgb(0, 0, 0);
    pub const GRAY: Self = Self::rgb(128, 128, 128);

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub const fn from_array(rgba: [u8; 4]) -> Self {
        Self {
            r: rgba[0],
            g: rgba[1],
            b: rgba[2],
            a: rgba[3],
        }
    }

    pub const fn to_array(self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }

    pub fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    pub fn is_transparent(self) -> bool {
        self.a == 0
    }

    /// Цвет как `(r, g, b)` в диапазоне 0..1 для PDF/SVG.
    pub fn to_f32(self) -> [f32; 3] {
        [
            self.r as f32 / 255.0,
            self.g as f32 / 255.0,
            self.b as f32 / 255.0,
        ]
    }

    /// Наложение цвета `fg` на фон `self` (source-over, без предумножения).
    pub fn over(self, fg: Color) -> Color {
        if fg.a == 255 {
            return fg;
        }
        if fg.a == 0 {
            return self;
        }
        let sa = fg.a as f32 / 255.0;
        let da = self.a as f32 / 255.0;
        let oa = sa + da * (1.0 - sa);
        if oa <= f32::EPSILON {
            return Color::TRANSPARENT;
        }
        let blend = |s: u8, d: u8| -> u8 {
            let s = s as f32;
            let d = d as f32;
            ((s * sa + d * da * (1.0 - sa)) / oa)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        Color::rgba(
            blend(fg.r, self.r),
            blend(fg.g, self.g),
            blend(fg.b, self.b),
            (oa * 255.0).round().clamp(0.0, 255.0) as u8,
        )
    }

    /// Полностью непрозрачный вариант на белом фоне (для JPEG/TIFF/BMP).
    pub fn flattened_on(self, background: Color) -> Color {
        background.over(self).with_alpha(255)
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }
}

/// Прямоугольник в миллиметрах (y направлен вниз, начало — левый верх).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x <= self.right() && y >= self.y && y <= self.bottom()
    }

    pub fn inset(&self, dx: f32, dy: f32) -> Self {
        Self::new(
            self.x + dx,
            self.y + dy,
            (self.w - 2.0 * dx).max(0.0),
            (self.h - 2.0 * dy).max(0.0),
        )
    }
}

/// Научные колормапы для карт полей.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colormap {
    /// Viridis (perceptually uniform, безопасен для дальтоников).
    Viridis,
    /// Inferno (perceptually uniform, тёмный фон).
    Inferno,
    /// Turbo (яркая, хорошо различимые уровни).
    Turbo,
    /// Классическая «тепловая» палитра синий→красный→жёлтый.
    Heat,
    /// Оттенки серого (для чёрно-белой печати).
    Gray,
}

impl Colormap {
    pub const ALL: [Self; 5] = [
        Self::Viridis,
        Self::Inferno,
        Self::Turbo,
        Self::Heat,
        Self::Gray,
    ];

    pub fn label_ru(&self) -> &'static str {
        match self {
            Self::Viridis => "Viridis",
            Self::Inferno => "Inferno",
            Self::Turbo => "Turbo",
            Self::Heat => "Тепловая",
            Self::Gray => "Серая",
        }
    }

    /// Цвет в позиции `t` (0..1).
    pub fn sample(&self, t: f32) -> Color {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match self {
            Self::Viridis => interpolate(&VIRIDIS, t),
            Self::Inferno => interpolate(&INFERNO, t),
            Self::Turbo => interpolate(&TURBO, t),
            Self::Heat => heat_color(t),
            Self::Gray => {
                let v = (t * 255.0).round().clamp(0.0, 255.0) as u8;
                Color::rgb(v, v, v)
            }
        }
    }
}

impl Default for Colormap {
    fn default() -> Self {
        Self::Viridis
    }
}

fn interpolate(stops: &[[u8; 3]], t: f32) -> Color {
    if stops.is_empty() {
        return Color::BLACK;
    }
    if stops.len() == 1 {
        let [r, g, b] = stops[0];
        return Color::rgb(r, g, b);
    }
    let scaled = t * (stops.len() - 1) as f32;
    let i = (scaled.floor() as usize).min(stops.len() - 2);
    let f = scaled - i as f32;
    let a = stops[i];
    let b = stops[i + 1];
    let mix = |a: u8, b: u8| -> u8 {
        (a as f32 + (b as f32 - a as f32) * f)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    Color::rgb(mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2]))
}

/// Классическая тепловая палитра (совпадает с GPU-рендером поля).
pub fn heat_color(t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.25 {
        let k = t / 0.25;
        (0.05 * k, 0.10 * k + 0.20 * k, 0.55 * k + 0.35)
    } else if t < 0.5 {
        let k = (t - 0.25) / 0.25;
        (0.05 + 0.55 * k, 0.30 + 0.55 * k, 0.90 - 0.55 * k)
    } else if t < 0.75 {
        let k = (t - 0.5) / 0.25;
        (0.60 + 0.40 * k, 0.85 + 0.15 * k, 0.35 - 0.30 * k)
    } else {
        let k = (t - 0.75) / 0.25;
        (1.0, 1.0 - 0.25 * k, 0.05 - 0.05 * k)
    };
    Color::rgb(
        (r * 255.0).round().clamp(0.0, 255.0) as u8,
        (g * 255.0).round().clamp(0.0, 255.0) as u8,
        (b * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

const VIRIDIS: [[u8; 3]; 16] = [
    [68, 1, 84],
    [72, 26, 108],
    [71, 47, 125],
    [65, 68, 135],
    [57, 86, 140],
    [49, 104, 142],
    [42, 120, 142],
    [35, 136, 142],
    [30, 152, 139],
    [35, 168, 132],
    [46, 183, 121],
    [70, 197, 104],
    [100, 209, 86],
    [140, 219, 62],
    [184, 225, 40],
    [253, 231, 37],
];

const INFERNO: [[u8; 3]; 16] = [
    [0, 0, 4],
    [12, 8, 38],
    [32, 12, 74],
    [55, 10, 97],
    [80, 12, 106],
    [106, 23, 110],
    [132, 37, 108],
    [158, 47, 99],
    [184, 57, 86],
    [207, 72, 68],
    [227, 93, 51],
    [242, 120, 33],
    [252, 151, 10],
    [252, 186, 27],
    [240, 222, 67],
    [252, 255, 164],
];

const TURBO: [[u8; 3]; 16] = [
    [48, 18, 59],
    [65, 68, 135],
    [57, 120, 189],
    [27, 175, 214],
    [26, 213, 181],
    [62, 238, 124],
    [116, 249, 71],
    [173, 247, 40],
    [219, 213, 38],
    [248, 172, 29],
    [255, 124, 1],
    [239, 78, 0],
    [204, 39, 0],
    [158, 18, 1],
    [107, 8, 3],
    [58, 3, 6],
];

/// Публикационная палитра линий (Okabe–Ito + несколько оттенков).
pub const SERIES_PALETTE: [Color; 10] = [
    Color::rgb(0, 114, 178),
    Color::rgb(213, 94, 0),
    Color::rgb(0, 158, 115),
    Color::rgb(204, 121, 167),
    Color::rgb(230, 159, 0),
    Color::rgb(86, 180, 233),
    Color::rgb(240, 228, 66),
    Color::rgb(0, 0, 0),
    Color::rgb(153, 153, 153),
    Color::rgb(166, 23, 18),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormap_endpoints_are_stable() {
        for cmap in Colormap::ALL {
            let lo = cmap.sample(-1.0);
            let hi = cmap.sample(2.0);
            assert!(!lo.is_transparent(), "{cmap:?}");
            assert!(!hi.is_transparent(), "{cmap:?}");
            if cmap != Colormap::Heat {
                assert_ne!(lo, hi, "{cmap:?}");
            }
        }
    }

    #[test]
    fn alpha_compositing_flattens_to_opaque() {
        let bg = Color::WHITE;
        let fg = Color::rgba(0, 0, 0, 128);
        let out = bg.over(fg).flattened_on(bg);
        assert_eq!(out.a, 255);
        assert!(out.r > 100 && out.r < 150);
    }
}
