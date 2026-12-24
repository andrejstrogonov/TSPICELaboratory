//! Базовый JPEG-кодер (4:4:4, без субдискретизации) с JFIF-плотностью.
//!
//! Реализован без внешних кодеков: стандартные таблицы квантования и
//! Хаффмана из JPEG Annex K, DCT 8×8, зигзаг и RLE. 4:4:4 выбрана
//! намеренно: для графиков и карт полей важна резкость тонких линий и
//! подписей, а не максимальная компрессия.

use crate::color::Color;
use crate::error::{ExportError, Result};
use crate::image::RgbaImage;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const STD_LUMA_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104,
    113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHROMA_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
    99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
    0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52,
    0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3,
    0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8,
    0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
];

const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
    0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33,
    0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18,
    0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63,
    0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA,
    0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7,
    0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
];

#[derive(Clone, Copy)]
struct HuffTable {
    codes: [(u16, u8); 256],
}

impl HuffTable {
    fn from_spec(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut codes = [(0u16, 0u8); 256];
        let mut code = 0u16;
        let mut k = 0usize;
        for (len_idx, &count) in bits.iter().enumerate() {
            let len = (len_idx + 1) as u8;
            for _ in 0..count {
                if k < vals.len() {
                    codes[vals[k] as usize] = (code, len);
                    k += 1;
                }
                code = code.wrapping_add(1);
            }
            code = code.wrapping_shl(1);
        }
        Self { codes }
    }

    fn code(&self, symbol: u8) -> (u16, u8) {
        self.codes[symbol as usize]
    }
}

struct BitWriter {
    out: Vec<u8>,
    buffer: u8,
    bit_count: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buffer: 0,
            bit_count: 0,
        }
    }

    fn write_bits(&mut self, value: u16, count: u8) {
        for i in (0..count).rev() {
            let bit = ((value >> i) & 1) as u8;
            self.buffer = (self.buffer << 1) | bit;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.out.push(self.buffer);
                if self.buffer == 0xFF {
                    self.out.push(0x00);
                }
                self.buffer = 0;
                self.bit_count = 0;
            }
        }
    }

    fn write_huff(&mut self, table: &HuffTable, symbol: u8) {
        let (code, len) = table.code(symbol);
        self.write_bits(code, len);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.buffer <<= pad;
            self.out.push(self.buffer);
            if self.buffer == 0xFF {
                self.out.push(0x00);
            }
        }
        self.out
    }
}

/// Закодировать изображение в baseline JPEG.
pub fn encode_jpeg(
    image: &RgbaImage,
    quality: u8,
    dpi: u32,
    background: Color,
) -> Result<Vec<u8>> {
    let w = image.width;
    let h = image.height;
    if w == 0 || h == 0 {
        return Err(ExportError::Image("пустое изображение для JPEG".into()));
    }
    if w > 65535 || h > 65535 {
        return Err(ExportError::Image("JPEG не поддерживает размеры > 65535".into()));
    }
    let quality = quality.clamp(1, 100);
    let scale = if quality < 50 {
        5000.0 / quality as f32
    } else {
        200.0 - 2.0 * quality as f32
    };
    let make_q = |base: &[u8; 64]| -> [u8; 64] {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = (((base[i] as f32 * scale + 50.0) / 100.0)
                .floor()
                .clamp(1.0, 255.0)) as u8;
        }
        out
    };
    let q_luma = make_q(&STD_LUMA_Q);
    let q_chroma = make_q(&STD_CHROMA_Q);

    // RGB -> YCbCr, полное разрешение (4:4:4).
    let mut y_plane = vec![0u8; w * h];
    let mut cb_plane = vec![0u8; w * h];
    let mut cr_plane = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let c = image.pixel(x, y).flattened_on(background);
            let r = c.r as f32;
            let g = c.g as f32;
            let b = c.b as f32;
            let yy = 0.299 * r + 0.587 * g + 0.114 * b;
            let cb = -0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0;
            let cr = 0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0;
            y_plane[y * w + x] = yy.round().clamp(0.0, 255.0) as u8;
            cb_plane[y * w + x] = cb.round().clamp(0.0, 255.0) as u8;
            cr_plane[y * w + x] = cr.round().clamp(0.0, 255.0) as u8;
        }
    }

    let dc_luma = HuffTable::from_spec(&DC_LUMA_BITS, &DC_LUMA_VALS);
    let ac_luma = HuffTable::from_spec(&AC_LUMA_BITS, &AC_LUMA_VALS);
    let dc_chroma = HuffTable::from_spec(&DC_CHROMA_BITS, &DC_CHROMA_VALS);
    let ac_chroma = HuffTable::from_spec(&AC_CHROMA_BITS, &AC_CHROMA_VALS);

    let mut out = Vec::new();
    out.extend_from_slice(&[0xFF, 0xD8]); // SOI
    // APP0 JFIF
    out.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 1, 1, 1]);
    let dpi16 = dpi.clamp(1, 65535) as u16;
    out.extend_from_slice(&dpi16.to_be_bytes());
    out.extend_from_slice(&dpi16.to_be_bytes());
    out.extend_from_slice(&[0, 0]);
    // DQT
    write_dqt(&mut out, 0x00, &q_luma);
    write_dqt(&mut out, 0x01, &q_chroma);
    // SOF0
    out.extend_from_slice(&[0xFF, 0xC0]);
    let sof_len = 8 + 3 * 3;
    out.extend_from_slice(&(sof_len as u16).to_be_bytes());
    out.push(8);
    out.extend_from_slice(&(h as u16).to_be_bytes());
    out.extend_from_slice(&(w as u16).to_be_bytes());
    out.push(3);
    out.extend_from_slice(&[1, 0x11, 0]);
    out.extend_from_slice(&[2, 0x11, 1]);
    out.extend_from_slice(&[3, 0x11, 1]);
    // DHT
    write_dht(&mut out, 0x00, &DC_LUMA_BITS, &DC_LUMA_VALS);
    write_dht(&mut out, 0x10, &AC_LUMA_BITS, &AC_LUMA_VALS);
    write_dht(&mut out, 0x01, &DC_CHROMA_BITS, &DC_CHROMA_VALS);
    write_dht(&mut out, 0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS);
    // SOS
    out.extend_from_slice(&[0xFF, 0xDA]);
    let sos_len = 6 + 2 * 3;
    out.extend_from_slice(&(sos_len as u16).to_be_bytes());
    out.push(3);
    out.extend_from_slice(&[1, 0x00, 2, 0x11, 3, 0x11]);
    out.extend_from_slice(&[0, 63, 0]);

    let mut writer = BitWriter::new();
    let mut prev_dc = [0i32; 3];
    let cos = cos_table();
    let mcu_cols = (w + 7) / 8;
    let mcu_rows = (h + 7) / 8;
    for mcu_y in 0..mcu_rows {
        for mcu_x in 0..mcu_cols {
            for comp in 0..3 {
                let (plane, q, dct_table, act_table, dc_table) = match comp {
                    0 => (&y_plane, &q_luma, &cos, &ac_luma, &dc_luma),
                    1 => (&cb_plane, &q_chroma, &cos, &ac_chroma, &dc_chroma),
                    _ => (&cr_plane, &q_chroma, &cos, &ac_chroma, &dc_chroma),
                };
                let mut block = [0f32; 64];
                for by in 0..8 {
                    let sy = (mcu_y * 8 + by).min(h - 1);
                    for bx in 0..8 {
                        let sx = (mcu_x * 8 + bx).min(w - 1);
                        block[by * 8 + bx] = plane[sy * w + sx] as f32 - 128.0;
                    }
                }
                let mut coeffs = [0i32; 64];
                fdct(&block, dct_table, &mut coeffs);
                let mut quant = [0i32; 64];
                for i in 0..64 {
                    quant[i] = ((coeffs[i] as f32) / q[i] as f32).round() as i32;
                }
                let mut zz = [0i32; 64];
                for k in 0..64 {
                    zz[k] = quant[ZIGZAG[k]];
                }
                encode_block(
                    &mut writer,
                    &zz,
                    &mut prev_dc[comp],
                    dc_table,
                    act_table,
                );
            }
        }
    }
    out.extend_from_slice(&writer.finish());
    out.extend_from_slice(&[0xFF, 0xD9]); // EOI
    Ok(out)
}

fn write_dqt(out: &mut Vec<u8>, id: u8, table: &[u8; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB]);
    out.extend_from_slice(&(67u16).to_be_bytes());
    out.push(id);
    for k in 0..64 {
        out.push(table[ZIGZAG[k]]);
    }
}

fn write_dht(out: &mut Vec<u8>, class_id: u8, bits: &[u8; 16], vals: &[u8]) {
    out.extend_from_slice(&[0xFF, 0xC4]);
    let len = 2 + 1 + 16 + vals.len();
    out.extend_from_slice(&(len as u16).to_be_bytes());
    out.push(class_id);
    out.extend_from_slice(bits);
    out.extend_from_slice(vals);
}

fn cos_table() -> [[f32; 8]; 8] {
    let mut table = [[0f32; 8]; 8];
    for u in 0..8 {
        for x in 0..8 {
            table[u][x] = (((2 * x + 1) as f32) * u as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }
    table
}

fn fdct(block: &[f32; 64], cos: &[[f32; 8]; 8], out: &mut [i32; 64]) {
    let c = |u: usize| -> f32 {
        if u == 0 {
            std::f32::consts::FRAC_1_SQRT_2
        } else {
            1.0
        }
    };
    let mut tmp = [[0f32; 8]; 8];
    for y in 0..8 {
        for u in 0..8 {
            let mut s = 0.0;
            for x in 0..8 {
                s += block[y * 8 + x] * cos[u][x];
            }
            tmp[y][u] = s * 0.5 * c(u);
        }
    }
    for u in 0..8 {
        for v in 0..8 {
            let mut s = 0.0;
            for y in 0..8 {
                s += tmp[y][u] * cos[v][y];
            }
            out[v * 8 + u] = (s * 0.5 * c(v)).round() as i32;
        }
    }
}

fn encode_block(
    writer: &mut BitWriter,
    zz: &[i32; 64],
    prev_dc: &mut i32,
    dc_table: &HuffTable,
    ac_table: &HuffTable,
) {
    let dc = zz[0];
    let diff = dc - *prev_dc;
    *prev_dc = dc;
    let dc_cat = category(diff);
    writer.write_huff(dc_table, dc_cat);
    if dc_cat > 0 {
        writer.write_bits(amplitude(diff, dc_cat), dc_cat as u8);
    }
    let mut run = 0u8;
    for k in 1..64 {
        let value = zz[k];
        if value == 0 {
            run += 1;
            continue;
        }
        while run >= 16 {
            writer.write_huff(ac_table, 0xF0);
            run -= 16;
        }
        let cat = category(value);
        let symbol = (run << 4) | cat as u8;
        writer.write_huff(ac_table, symbol);
        writer.write_bits(amplitude(value, cat), cat as u8);
        run = 0;
    }
    if run > 0 {
        writer.write_huff(ac_table, 0x00);
    }
}

fn category(value: i32) -> u8 {
    let mut abs = value.unsigned_abs();
    let mut cat = 0u8;
    while abs > 0 {
        abs >>= 1;
        cat += 1;
    }
    cat
}

fn amplitude(value: i32, cat: u8) -> u16 {
    if value >= 0 {
        value as u16
    } else {
        (value - 1 + (1 << cat)) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_has_soi_and_eoi() {
        let mut img = RgbaImage::new(17, 9, Color::WHITE);
        for x in 0..17 {
            img.set_pixel(x, 4, Color::BLACK);
        }
        let data = encode_jpeg(&img, 90, 600, Color::WHITE).unwrap();
        assert_eq!(&data[..2], &[0xFF, 0xD8]);
        assert_eq!(&data[data.len() - 2..], &[0xFF, 0xD9]);
        assert!(data.windows(2).any(|w| w == [0xFF, 0xDB]));
        assert!(data.windows(2).any(|w| w == [0xFF, 0xC0]));
    }

    #[test]
    fn huffman_tables_are_complete() {
        let t = HuffTable::from_spec(&AC_LUMA_BITS, &AC_LUMA_VALS);
        let mut used = 0;
        for code in &t.codes {
            if code.1 > 0 {
                used += 1;
            }
        }
        assert_eq!(used, AC_LUMA_VALS.len());
    }
}
