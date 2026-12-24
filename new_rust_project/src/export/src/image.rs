//! Растровые изображения и их кодирование в публикационные форматы.
//!
//! PNG кодируется с физическими размерами пикселя (pHYs), TIFF — с
//! XResolution/YResolution в dpi, BMP — с плотностью в пикселях на метр,
//! JPEG — с JFIF-плотностью. Поэтому 600-dpi PNG/TIFF из этого модуля
//! открывается в Word/LaTeX/Photoshop с корректным физическим размером,
//! а не как «картинка 4000×3000 без разрешения».

use std::io::Write as _;

use flate2::write::ZlibEncoder;
use flate2::Compression;

use crate::color::Color;
use crate::error::{ExportError, Result};

/// 8-битное RGBA-изображение (строки сверху вниз, без предумножения alpha).
#[derive(Debug, Clone, PartialEq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: usize, height: usize, fill: Color) -> Self {
        let mut rgba = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            rgba.extend_from_slice(&fill.to_array());
        }
        Self {
            width,
            height,
            rgba,
        }
    }

    pub fn from_rgba(width: usize, height: usize, rgba: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 || rgba.len() != width * height * 4 {
            return Err(ExportError::Image(format!(
                "некорректный RGBA-буфер: {}×{}, {} байт",
                width,
                height,
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    pub fn pixel(&self, x: usize, y: usize) -> Color {
        let idx = (y * self.width + x) * 4;
        Color::from_array([
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        ])
    }

    pub fn set_pixel(&mut self, x: usize, y: usize, color: Color) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) * 4;
        self.rgba[idx..idx + 4].copy_from_slice(&color.to_array());
    }

    /// Наложение пикселя с alpha-композитингом.
    pub fn blend_pixel(&mut self, x: usize, y: usize, color: Color, coverage: f32) {
        if x >= self.width || y >= self.height || coverage <= 0.0 {
            return;
        }
        let a = (coverage.clamp(0.0, 1.0) * color.a as f32 / 255.0 * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        if a == 0 {
            return;
        }
        let fg = color.with_alpha(a);
        let bg = self.pixel(x, y);
        self.set_pixel(x, y, bg.over(fg));
    }

    /// RGB-буфер с альфой, «сплющенной» на заданный фон.
    pub fn to_rgb(&self, background: Color) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.width * self.height * 3);
        for y in 0..self.height {
            for x in 0..self.width {
                let c = self.pixel(x, y).flattened_on(background);
                out.extend_from_slice(&[c.r, c.g, c.b]);
            }
        }
        out
    }

    /// Билинейная выборка в нормализованных координатах [0,1].
    pub fn sample_bilinear(&self, u: f32, v: f32) -> Color {
        if self.width == 0 || self.height == 0 {
            return Color::TRANSPARENT;
        }
        let fx = (u.clamp(0.0, 1.0) * (self.width.saturating_sub(1)) as f32)
            .clamp(0.0, self.width.saturating_sub(1) as f32);
        let fy = (v.clamp(0.0, 1.0) * (self.height.saturating_sub(1)) as f32)
            .clamp(0.0, self.height.saturating_sub(1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let blend = |a: Color, b: Color, t: f32| -> Color {
            let mix = |x: u8, y: u8| -> u8 {
                (x as f32 + (y as f32 - x as f32) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            Color::rgba(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b), mix(a.a, b.a))
        };
        let top = blend(self.pixel(x0, y0), self.pixel(x1, y0), tx);
        let bottom = blend(self.pixel(x0, y1), self.pixel(x1, y1), tx);
        blend(top, bottom, ty)
    }
}

/// Форматы растровых файлов.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasterFormat {
    Png,
    Tiff,
    Bmp,
    Ppm,
    Jpeg,
}

impl RasterFormat {
    pub const ALL: [Self; 5] = [Self::Png, Self::Tiff, Self::Bmp, Self::Ppm, Self::Jpeg];

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Tiff => "tif",
            Self::Bmp => "bmp",
            Self::Ppm => "ppm",
            Self::Jpeg => "jpg",
        }
    }

    pub fn mime(&self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Tiff => "image/tiff",
            Self::Bmp => "image/bmp",
            Self::Ppm => "image/x-portable-pixmap",
            Self::Jpeg => "image/jpeg",
        }
    }
}

/// Кодирование изображения с заданной плотностью (dpi).
pub fn encode_image(image: &RgbaImage, format: RasterFormat, dpi: u32) -> Result<Vec<u8>> {
    let dpi = dpi.clamp(36, 4800);
    match format {
        RasterFormat::Png => encode_png(image, dpi),
        RasterFormat::Tiff => encode_tiff(image, dpi, Color::WHITE),
        RasterFormat::Bmp => Ok(encode_bmp(image, dpi, Color::WHITE)),
        RasterFormat::Ppm => Ok(encode_ppm(image, Color::WHITE)),
        RasterFormat::Jpeg => crate::jpeg::encode_jpeg(image, 92, dpi, Color::WHITE),
    }
}

fn encode_png(image: &RgbaImage, dpi: u32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, image.width as u32, image.height as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let ppu = (dpi as f64 / 0.0254).round().clamp(1.0, u32::MAX as f64) as u32;
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: ppu,
            yppu: ppu,
            unit: png::Unit::Meter,
        }));
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| ExportError::Image(format!("PNG header: {e}")))?;
        writer
            .write_image_data(&image.rgba)
            .map_err(|e| ExportError::Image(format!("PNG data: {e}")))?;
        writer
            .finish()
            .map_err(|e| ExportError::Image(format!("PNG finish: {e}")))?;
    }
    Ok(out)
}

fn encode_ppm(image: &RgbaImage, background: Color) -> Vec<u8> {
    let rgb = image.to_rgb(background);
    let mut out = format!(
        "P6\n# dpi metadata is not defined for PPM\n{} {}\n255\n",
        image.width, image.height
    )
    .into_bytes();
    out.extend_from_slice(&rgb);
    out
}

fn encode_bmp(image: &RgbaImage, dpi: u32, background: Color) -> Vec<u8> {
    let width = image.width as u32;
    let height = image.height as u32;
    let row_raw = width * 3;
    let row_padded = (row_raw + 3) & !3;
    let pixel_bytes = row_padded * height;
    let file_size = 14 + 40 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size as usize);
    // BITMAPFILEHEADER
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    let ppm = ((dpi as f64 / 0.0254).round().clamp(1.0, i32::MAX as f64)) as i32;
    out.extend_from_slice(&ppm.to_le_bytes());
    out.extend_from_slice(&ppm.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    // Пиксели снизу вверх, BGR.
    let mut row = vec![0u8; row_padded as usize];
    for y in (0..height as usize).rev() {
        row.fill(0);
        for x in 0..width as usize {
            let c = image.pixel(x, y).flattened_on(background);
            row[x * 3] = c.b;
            row[x * 3 + 1] = c.g;
            row[x * 3 + 2] = c.r;
        }
        out.extend_from_slice(&row);
    }
    out
}

fn encode_tiff(image: &RgbaImage, dpi: u32, background: Color) -> Result<Vec<u8>> {
    // RGB TIFF (little-endian) с Deflate-сжатием (Compression=8) для
    // разумного размера файла 600-dpi иллюстраций. Теги: width, height,
    // bits/sample, compression, photometric=2, strip offsets, samples/pixel,
    // rows/strip, strip byte counts, x/y resolution, planar config,
    // resolution unit=inch.
    let width = image.width as u32;
    let height = image.height as u32;
    let rgb = image.to_rgb(background);
    let (pixels, compression) = {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(&rgb)
            .map_err(|e| ExportError::Image(format!("TIFF deflate: {e}")))?;
        let compressed = encoder
            .finish()
            .map_err(|e| ExportError::Image(format!("TIFF deflate: {e}")))?;
        if compressed.len() < rgb.len() {
            (compressed, 8u32)
        } else {
            (rgb, 1u32)
        }
    };
    let tags: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, width),               // ImageWidth
        (257, 4, 1, height),              // ImageLength
        (258, 3, 3, 0),                   // BitsPerSample -> offset
        (259, 3, 1, compression),         // Compression: 8=Deflate, 1=none
        (262, 3, 1, 2),                   // Photometric = RGB
        (273, 4, 1, 0),                   // StripOffsets -> patch
        (277, 3, 1, 3),                   // SamplesPerPixel
        (278, 4, 1, height),              // RowsPerStrip
        (279, 4, 1, pixels.len() as u32), // StripByteCounts
        (282, 5, 1, 0),                   // XResolution -> offset
        (283, 5, 1, 0),                   // YResolution -> offset
        (284, 3, 1, 1),                   // PlanarConfiguration
        (296, 3, 1, 2),                   // ResolutionUnit = inch
        (305, 2, 11, 0),                  // Software -> offset
    ];
    let ifd_offset = 8u32;
    let ifd_size = 2 + tags.len() as u32 * 12 + 4;
    let mut extra_offset = ifd_offset + ifd_size;
    let bits_offset = extra_offset;
    extra_offset += 6;
    let xres_offset = extra_offset;
    extra_offset += 8;
    let yres_offset = extra_offset;
    extra_offset += 8;
    let software = b"TSPICE Lab\0";
    let software_offset = extra_offset;
    extra_offset += software.len() as u32;
    let pixel_offset = (extra_offset + 1) & !1;
    let _ = software_offset;

    let mut out = Vec::with_capacity(pixel_offset as usize + pixels.len());
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());
    out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    for (tag, typ, count, value) in tags.iter().copied() {
        let value = match tag {
            258 => bits_offset,
            273 => pixel_offset,
            282 => xres_offset,
            283 => yres_offset,
            305 => software_offset,
            _ => value,
        };
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&typ.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        if typ == 3 && count == 1 {
            out.extend_from_slice(&(value as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
        } else {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD
                                                // BitsPerSample [8,8,8]
    for _ in 0..3 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    let dpi = dpi.max(1);
    out.extend_from_slice(&dpi.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&dpi.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(software);
    if out.len() % 2 == 1 {
        out.push(0);
    }
    debug_assert_eq!(out.len() as u32, pixel_offset);
    out.extend_from_slice(&pixels);
    Ok(out)
}

/// Проверка, что формат является растровым.
pub fn is_raster(format: RasterFormat) -> bool {
    matches!(
        format,
        RasterFormat::Png
            | RasterFormat::Tiff
            | RasterFormat::Bmp
            | RasterFormat::Ppm
            | RasterFormat::Jpeg
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize) -> RgbaImage {
        let mut img = RgbaImage::new(w, h, Color::WHITE);
        for y in 0..h {
            for x in 0..w {
                img.set_pixel(
                    x,
                    y,
                    Color::rgb((x * 255 / w.max(1)) as u8, (y * 255 / h.max(1)) as u8, 128),
                );
            }
        }
        img
    }

    #[test]
    fn png_has_signature_and_phys_chunk() {
        let img = gradient(16, 8);
        let data = encode_image(&img, RasterFormat::Png, 600).unwrap();
        assert_eq!(&data[..8], b"\x89PNG\r\n\x1a\n");
        let phys = b"pHYs";
        assert!(data.windows(4).any(|w| w == phys));
        // 600 dpi = 23622 px/m.
        let needle = 23622u32.to_be_bytes();
        assert!(data.windows(4).any(|w| w == needle));
    }

    #[test]
    fn tiff_bmp_and_ppm_headers() {
        let img = gradient(9, 5);
        let tiff = encode_image(&img, RasterFormat::Tiff, 300).unwrap();
        assert_eq!(&tiff[..4], b"II*\0");
        let bmp = encode_image(&img, RasterFormat::Bmp, 300).unwrap();
        assert_eq!(&bmp[..2], b"BM");
        let ppm = encode_image(&img, RasterFormat::Ppm, 300).unwrap();
        assert!(ppm.starts_with(b"P6\n"));
    }

    #[test]
    fn bilinear_sampling_between_pixels() {
        let mut img = RgbaImage::new(2, 1, Color::BLACK);
        img.set_pixel(0, 0, Color::BLACK);
        img.set_pixel(1, 0, Color::WHITE);
        let c = img.sample_bilinear(0.5, 0.0);
        assert!((c.r as i32 - 128).abs() <= 2, "{c:?}");
    }
}
