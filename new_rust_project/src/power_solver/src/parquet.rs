//! Минимальная самодостаточная реализация Apache Parquet для плоских таблиц.
//!
//! Формат: magic `PAR1`, один row group, одна Data Page v1 на колонку,
//! кодирование PLAIN, кодек UNCOMPRESSED, метаданные — Thrift Compact Protocol.
//! Поддерживаются колонки F64/F32/I64/I32 и строковые KeyValue-метаданные.
//! Этого достаточно для хранения кристаллической решётки и полей прибора
//! (NFR-DATA-02) без тяжёлых внешних зависимостей.

use std::collections::BTreeMap;
use std::path::Path;

use crate::domain::DomainError;

pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

const T_STOP: u8 = 0;
const T_BYTE: u8 = 3;
const T_I16: u8 = 4;
const T_I32: u8 = 5;
const T_I64: u8 = 6;
const T_DOUBLE: u8 = 7;
const T_BINARY: u8 = 8;
const T_LIST: u8 = 9;
const T_STRUCT: u8 = 12;

const TYPE_INT32: i32 = 1;
const TYPE_INT64: i32 = 2;
const TYPE_FLOAT: i32 = 4;
const TYPE_DOUBLE: i32 = 5;
const REPETITION_REQUIRED: i32 = 0;
const ENCODING_PLAIN: i32 = 0;
const ENCODING_RLE: i32 = 3;
const CODEC_UNCOMPRESSED: i32 = 0;
const PAGE_DATA: i32 = 0;

#[derive(Debug, Clone, PartialEq)]
pub enum ColumnData {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
}

impl ColumnData {
    pub fn len(&self) -> usize {
        match self {
            ColumnData::F64(v) => v.len(),
            ColumnData::F32(v) => v.len(),
            ColumnData::I64(v) => v.len(),
            ColumnData::I32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn parquet_type(&self) -> i32 {
        match self {
            ColumnData::F64(_) => TYPE_DOUBLE,
            ColumnData::F32(_) => TYPE_FLOAT,
            ColumnData::I64(_) => TYPE_INT64,
            ColumnData::I32(_) => TYPE_INT32,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            ColumnData::F64(_) => "DOUBLE",
            ColumnData::F32(_) => "FLOAT",
            ColumnData::I64(_) => "INT64",
            ColumnData::I32(_) => "INT32",
        }
    }

    fn encode_plain(&self) -> Vec<u8> {
        match self {
            ColumnData::F64(v) => {
                let mut out = Vec::with_capacity(v.len() * 8);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            ColumnData::F32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            ColumnData::I64(v) => {
                let mut out = Vec::with_capacity(v.len() * 8);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            ColumnData::I32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
        }
    }

    fn decode_plain(type_code: i32, bytes: &[u8], count: usize) -> Result<ColumnData, DomainError> {
        match type_code {
            TYPE_DOUBLE => {
                if bytes.len() < count * 8 {
                    return Err(DomainError::Io("parquet: усечённые DOUBLE-данные".into()));
                }
                Ok(ColumnData::F64(
                    bytes[..count * 8]
                        .chunks_exact(8)
                        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ))
            }
            TYPE_FLOAT => {
                if bytes.len() < count * 4 {
                    return Err(DomainError::Io("parquet: усечённые FLOAT-данные".into()));
                }
                Ok(ColumnData::F32(
                    bytes[..count * 4]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ))
            }
            TYPE_INT64 => {
                if bytes.len() < count * 8 {
                    return Err(DomainError::Io("parquet: усечённые INT64-данные".into()));
                }
                Ok(ColumnData::I64(
                    bytes[..count * 8]
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ))
            }
            TYPE_INT32 => {
                if bytes.len() < count * 4 {
                    return Err(DomainError::Io("parquet: усечённые INT32-данные".into()));
                }
                Ok(ColumnData::I32(
                    bytes[..count * 4]
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ))
            }
            other => Err(DomainError::Io(format!(
                "parquet: неподдерживаемый тип колонки {other}"
            ))),
        }
    }

    pub fn as_f64(&self) -> Option<Vec<f64>> {
        match self {
            ColumnData::F64(v) => Some(v.clone()),
            ColumnData::F32(v) => Some(v.iter().map(|&x| x as f64).collect()),
            ColumnData::I64(v) => Some(v.iter().map(|&x| x as f64).collect()),
            ColumnData::I32(v) => Some(v.iter().map(|&x| x as f64).collect()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParquetColumn {
    pub name: String,
    pub data: ColumnData,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParquetTable {
    pub columns: Vec<ParquetColumn>,
    pub num_rows: usize,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnStats {
    pub name: String,
    pub type_name: &'static str,
    pub rows: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
    pub plain_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PageInfo {
    pub column: String,
    pub page_type: i32,
    pub num_values: usize,
    pub uncompressed_bytes: usize,
    pub compressed_bytes: usize,
    pub data_offset: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParquetFileInfo {
    pub path: String,
    pub file_bytes: usize,
    pub footer_bytes: usize,
    pub num_rows: i64,
    pub columns: Vec<String>,
    pub row_groups: usize,
    pub pages: Vec<PageInfo>,
    pub metadata: BTreeMap<String, String>,
    pub created_by: String,
}

impl ParquetTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_f64(&mut self, name: impl Into<String>, values: Vec<f64>) {
        self.columns.push(ParquetColumn {
            name: name.into(),
            data: ColumnData::F64(values),
        });
    }

    pub fn add_f32(&mut self, name: impl Into<String>, values: Vec<f32>) {
        self.columns.push(ParquetColumn {
            name: name.into(),
            data: ColumnData::F32(values),
        });
    }

    pub fn add_i64(&mut self, name: impl Into<String>, values: Vec<i64>) {
        self.columns.push(ParquetColumn {
            name: name.into(),
            data: ColumnData::I64(values),
        });
    }

    pub fn add_i32(&mut self, name: impl Into<String>, values: Vec<i32>) {
        self.columns.push(ParquetColumn {
            name: name.into(),
            data: ColumnData::I32(values),
        });
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    pub fn column(&self, name: &str) -> Option<&ColumnData> {
        self.columns
            .iter()
            .find(|c| c.name == name)
            .map(|c| &c.data)
    }

    pub fn validate(&self) -> Result<(), DomainError> {
        if self.columns.is_empty() {
            return Err(DomainError::Validation("parquet: нет колонок".into()));
        }
        let n = self.columns[0].data.len();
        for c in &self.columns {
            if c.name.trim().is_empty() {
                return Err(DomainError::Validation("parquet: пустое имя колонки".into()));
            }
            if c.data.len() != n {
                return Err(DomainError::Validation(format!(
                    "parquet: колонка {} имеет {} строк, ожидалось {}",
                    c.name,
                    c.data.len(),
                    n
                )));
            }
        }
        if self.num_rows != 0 && self.num_rows != n {
            return Err(DomainError::Validation(
                "parquet: num_rows не совпадает с длиной колонок".into(),
            ));
        }
        Ok(())
    }

    pub fn stats(&self) -> Vec<ColumnStats> {
        self.columns
            .iter()
            .map(|c| {
                let values = c.data.as_f64().unwrap_or_default();
                let rows = values.len();
                let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
                let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mean = if rows > 0 {
                    values.iter().sum::<f64>() / rows as f64
                } else {
                    0.0
                };
                let var = if rows > 0 {
                    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / rows as f64
                } else {
                    0.0
                };
                ColumnStats {
                    name: c.name.clone(),
                    type_name: c.data.type_name(),
                    rows,
                    min: if rows > 0 { min } else { 0.0 },
                    max: if rows > 0 { max } else { 0.0 },
                    mean,
                    std: var.sqrt(),
                    plain_bytes: c.data.encode_plain().len(),
                }
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Thrift Compact Protocol: запись
// ---------------------------------------------------------------------------

struct CompactWriter {
    buf: Vec<u8>,
}

impl CompactWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn write_varint_u64(&mut self, mut v: u64) {
        loop {
            let mut byte = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.buf.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    fn zigzag_i64(v: i64) -> u64 {
        ((v << 1) ^ (v >> 63)) as u64
    }

    fn write_i32_raw(&mut self, v: i32) {
        self.write_varint_u64(Self::zigzag_i64(v as i64));
    }

    fn write_i64_raw(&mut self, v: i64) {
        self.write_varint_u64(Self::zigzag_i64(v));
    }

    fn field_header(&mut self, last: &mut i16, id: i16, ty: u8) {
        let delta = id - *last;
        if delta > 0 && delta <= 15 {
            self.buf.push(((delta as u8) << 4) | ty);
        } else {
            self.buf.push(ty);
            self.write_i32_raw(id as i32);
        }
        *last = id;
    }

    fn i32_field(&mut self, last: &mut i16, id: i16, v: i32) {
        self.field_header(last, id, T_I32);
        self.write_i32_raw(v);
    }

    fn i64_field(&mut self, last: &mut i16, id: i16, v: i64) {
        self.field_header(last, id, T_I64);
        self.write_i64_raw(v);
    }

    fn string_field(&mut self, last: &mut i16, id: i16, v: &str) {
        self.field_header(last, id, T_BINARY);
        self.write_varint_u64(v.len() as u64);
        self.buf.extend_from_slice(v.as_bytes());
    }

    fn list_header(&mut self, elem_type: u8, len: usize) {
        if len < 15 {
            self.buf.push(((len as u8) << 4) | elem_type);
        } else {
            self.buf.push(0xf0 | elem_type);
            self.write_varint_u64(len as u64);
        }
    }
}

fn encode_schema_element(
    name: &str,
    type_code: Option<i32>,
    num_children: Option<i32>,
) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    if let Some(t) = type_code {
        w.i32_field(&mut last, 1, t);
    }
    if type_code.is_some() {
        // repetition_type = REQUIRED (0)
        w.i32_field(&mut last, 3, REPETITION_REQUIRED);
    }
    w.string_field(&mut last, 4, name);
    if let Some(n) = num_children {
        w.i32_field(&mut last, 5, n);
    }
    w.buf.push(T_STOP);
    w.buf
}

fn encode_key_value(key: &str, value: &str) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.string_field(&mut last, 1, key);
    w.string_field(&mut last, 2, value);
    w.buf.push(T_STOP);
    w.buf
}

fn encode_column_metadata(column: &ParquetColumn, num_rows: usize, size: usize, offset: usize) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.i32_field(&mut last, 1, column.data.parquet_type());
    // encodings = [PLAIN, RLE]
    w.field_header(&mut last, 2, T_LIST);
    w.list_header(T_I32, 2);
    w.write_i32_raw(ENCODING_PLAIN);
    w.write_i32_raw(ENCODING_RLE);
    // path_in_schema = [name]
    w.field_header(&mut last, 3, T_LIST);
    w.list_header(T_BINARY, 1);
    w.write_varint_u64(column.name.len() as u64);
    w.buf.extend_from_slice(column.name.as_bytes());
    w.i32_field(&mut last, 4, CODEC_UNCOMPRESSED);
    w.i64_field(&mut last, 5, num_rows as i64);
    w.i64_field(&mut last, 6, size as i64);
    w.i64_field(&mut last, 7, size as i64);
    w.i64_field(&mut last, 9, offset as i64);
    w.buf.push(T_STOP);
    w.buf
}

fn encode_page_header(num_values: usize, data_bytes: usize) -> Vec<u8> {
    // DataPageHeader
    let mut dph = CompactWriter::new();
    let mut last = 0i16;
    dph.i32_field(&mut last, 1, num_values as i32);
    dph.i32_field(&mut last, 2, ENCODING_PLAIN);
    dph.i32_field(&mut last, 3, ENCODING_RLE);
    dph.i32_field(&mut last, 4, ENCODING_RLE);
    dph.buf.push(T_STOP);

    let mut ph = CompactWriter::new();
    let mut last = 0i16;
    ph.i32_field(&mut last, 1, PAGE_DATA);
    ph.i32_field(&mut last, 2, data_bytes as i32);
    ph.i32_field(&mut last, 3, data_bytes as i32);
    ph.field_header(&mut last, 5, T_STRUCT);
    ph.buf.extend_from_slice(&dph.buf);
    ph.buf.push(T_STOP);
    ph.buf
}

/// Записать таблицу в файл Apache Parquet (PLAIN, UNCOMPRESSED, 1 row group).
pub fn write_parquet(path: impl AsRef<Path>, table: &ParquetTable) -> Result<usize, DomainError> {
    table.validate()?;
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let num_rows = if table.num_rows != 0 {
        table.num_rows
    } else {
        table.columns[0].data.len()
    };

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(PARQUET_MAGIC);

    struct ChunkInfo {
        meta_bytes: Vec<u8>,
        total_size: i64,
        offset: i64,
    }
    let mut chunks = Vec::with_capacity(table.columns.len());
    for column in &table.columns {
        let page_offset = out.len();
        let payload = column.data.encode_plain();
        let header = encode_page_header(num_rows, payload.len());
        out.extend_from_slice(&header);
        out.extend_from_slice(&payload);
        let total_size = (header.len() + payload.len()) as i64;
        let meta = encode_column_metadata(column, num_rows, header.len() + payload.len(), page_offset);
        chunks.push(ChunkInfo {
            meta_bytes: meta,
            total_size,
            offset: page_offset as i64,
        });
    }

    let total_byte_size: i64 = chunks.iter().map(|c| c.total_size).sum();

    // FileMetaData
    let mut fm = CompactWriter::new();
    let mut last = 0i16;
    fm.i32_field(&mut last, 1, 1); // version
    // schema: root + columns
    fm.field_header(&mut last, 2, T_LIST);
    fm.list_header(T_STRUCT, table.columns.len() + 1);
    fm.buf.extend_from_slice(&encode_schema_element(
        "schema",
        None,
        Some(table.columns.len() as i32),
    ));
    for column in &table.columns {
        fm.buf.extend_from_slice(&encode_schema_element(
            &column.name,
            Some(column.data.parquet_type()),
            None,
        ));
    }
    fm.i64_field(&mut last, 3, num_rows as i64);
    // row_groups = [one group]
    fm.field_header(&mut last, 4, T_LIST);
    fm.list_header(T_STRUCT, 1);
    {
        let mut rg = CompactWriter::new();
        let mut rlast = 0i16;
        rg.field_header(&mut rlast, 1, T_LIST);
        rg.list_header(T_STRUCT, chunks.len());
        for chunk in &chunks {
            let mut cc = CompactWriter::new();
            let mut clast = 0i16;
            cc.i64_field(&mut clast, 2, chunk.offset);
            cc.field_header(&mut clast, 3, T_STRUCT);
            cc.buf.extend_from_slice(&chunk.meta_bytes);
            cc.buf.push(T_STOP);
            rg.buf.extend_from_slice(&cc.buf);
        }
        rg.i64_field(&mut rlast, 2, total_byte_size);
        rg.i64_field(&mut rlast, 3, num_rows as i64);
        rg.i64_field(&mut rlast, 6, total_byte_size);
        rg.buf.push(T_STOP);
        fm.buf.extend_from_slice(&rg.buf);
    }
    if !table.metadata.is_empty() {
        fm.field_header(&mut last, 5, T_LIST);
        fm.list_header(T_STRUCT, table.metadata.len());
        for (k, v) in &table.metadata {
            fm.buf.extend_from_slice(&encode_key_value(k, v));
        }
    }
    fm.string_field(&mut last, 6, "TSPICE Laboratory native parquet writer");
    fm.buf.push(T_STOP);

    let footer_offset = out.len();
    out.extend_from_slice(&fm.buf);
    let footer_len = fm.buf.len() as u32;
    out.extend_from_slice(&footer_len.to_le_bytes());
    out.extend_from_slice(PARQUET_MAGIC);
    let total = out.len();
    std::fs::write(path.as_ref(), &out)?;
    let _ = footer_offset;
    Ok(total)
}

// ---------------------------------------------------------------------------
// Thrift Compact Protocol: чтение
// ---------------------------------------------------------------------------

struct CompactReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CompactReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, DomainError> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| DomainError::Io("parquet: неожиданный конец метаданных".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_varint(&mut self) -> Result<u64, DomainError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.read_u8()?;
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 70 {
                return Err(DomainError::Io("parquet: переполнение varint".into()));
            }
        }
    }

    fn read_i32_raw(&mut self) -> Result<i32, DomainError> {
        Ok(self.read_zigzag()? as i32)
    }

    fn read_i64_raw(&mut self) -> Result<i64, DomainError> {
        self.read_zigzag()
    }

    fn read_zigzag(&mut self) -> Result<i64, DomainError> {
        let u = self.read_varint()?;
        Ok(((u >> 1) as i64) ^ (-((u & 1) as i64)))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], DomainError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| DomainError::Io("parquet: переполнение длины".into()))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| DomainError::Io("parquet: усечённые данные".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<String, DomainError> {
        let len = self.read_varint()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| DomainError::Io("parquet: некорректный UTF-8 в метаданных".into()))
    }

    fn read_field_header(&mut self, last: &mut i16) -> Result<Option<(i16, u8)>, DomainError> {
        let b = self.read_u8()?;
        if b == T_STOP {
            return Ok(None);
        }
        let ty = b & 0x0f;
        let delta = (b >> 4) & 0x0f;
        let id = if delta == 0 {
            self.read_zigzag()? as i16
        } else {
            *last + delta as i16
        };
        *last = id;
        Ok(Some((id, ty)))
    }

    fn read_list_header(&mut self) -> Result<(u8, usize), DomainError> {
        let b = self.read_u8()?;
        let elem_type = b & 0x0f;
        let size = (b >> 4) as usize;
        let size = if size == 15 {
            self.read_varint()? as usize
        } else {
            size
        };
        Ok((elem_type, size))
    }

    fn skip(&mut self, ty: u8) -> Result<(), DomainError> {
        match ty {
            1 | 2 => {}
            T_BYTE => {
                self.read_bytes(1)?;
            }
            T_I16 | T_I32 | T_I64 => {
                self.read_varint()?;
            }
            T_DOUBLE => {
                self.read_bytes(8)?;
            }
            T_BINARY => {
                let len = self.read_varint()? as usize;
                self.read_bytes(len)?;
            }
            T_LIST => {
                let (elem, size) = self.read_list_header()?;
                for _ in 0..size {
                    self.skip(elem)?;
                }
            }
            T_STRUCT => {
                let mut last = 0i16;
                while let Some((_, field_ty)) = self.read_field_header(&mut last)? {
                    self.skip(field_ty)?;
                }
            }
            11 => {
                let size = self.read_varint()? as usize;
                if size > 0 {
                    let types = self.read_u8()?;
                    let key_ty = types >> 4;
                    let val_ty = types & 0x0f;
                    for _ in 0..size {
                        self.skip(key_ty)?;
                        self.skip(val_ty)?;
                    }
                }
            }
            other => {
                return Err(DomainError::Io(format!(
                    "parquet: неизвестный тип Thrift {other}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct SchemaElementInfo {
    name: String,
    type_code: Option<i32>,
    num_children: Option<i32>,
}

#[derive(Debug, Default)]
struct ColumnChunkInfo {
    file_offset: i64,
    type_code: i32,
    num_values: i64,
    data_page_offset: i64,
    total_compressed_size: i64,
    total_uncompressed_size: i64,
    codec: i32,
}

#[derive(Debug, Default)]
struct RowGroupInfo {
    columns: Vec<ColumnChunkInfo>,
    total_byte_size: i64,
    num_rows: i64,
}

#[derive(Debug, Default)]
struct FileMetaInfo {
    version: i32,
    schema: Vec<SchemaElementInfo>,
    num_rows: i64,
    row_groups: Vec<RowGroupInfo>,
    key_values: Vec<(String, String)>,
    created_by: String,
}

fn parse_schema_element(r: &mut CompactReader<'_>) -> Result<SchemaElementInfo, DomainError> {
    let mut out = SchemaElementInfo::default();
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (1, T_I32) => out.type_code = Some(r.read_i32_raw()?),
            (4, T_BINARY) => out.name = r.read_string()?,
            (5, T_I32) => out.num_children = Some(r.read_i32_raw()?),
            _ => r.skip(ty)?,
        }
    }
    Ok(out)
}

fn parse_column_meta(r: &mut CompactReader<'_>) -> Result<ColumnChunkInfo, DomainError> {
    let mut out = ColumnChunkInfo::default();
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (1, T_I32) => out.type_code = r.read_i32_raw()?,
            (4, T_I32) => out.codec = r.read_i32_raw()?,
            (5, T_I64) => out.num_values = r.read_i64_raw()?,
            (6, T_I64) => out.total_uncompressed_size = r.read_i64_raw()?,
            (7, T_I64) => out.total_compressed_size = r.read_i64_raw()?,
            (9, T_I64) => out.data_page_offset = r.read_i64_raw()?,
            _ => r.skip(ty)?,
        }
    }
    Ok(out)
}

fn parse_column_chunk(r: &mut CompactReader<'_>) -> Result<ColumnChunkInfo, DomainError> {
    let mut out = ColumnChunkInfo::default();
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (2, T_I64) => out.file_offset = r.read_i64_raw()?,
            (3, T_STRUCT) => out = parse_column_meta(r)?,
            _ => r.skip(ty)?,
        }
    }
    Ok(out)
}

fn parse_row_group(r: &mut CompactReader<'_>) -> Result<RowGroupInfo, DomainError> {
    let mut out = RowGroupInfo::default();
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (1, T_LIST) => {
                let (elem_ty, size) = r.read_list_header()?;
                if elem_ty != T_STRUCT {
                    return Err(DomainError::Io("parquet: row_group.columns не STRUCT".into()));
                }
                for _ in 0..size {
                    out.columns.push(parse_column_chunk(r)?);
                }
            }
            (2, T_I64) => out.total_byte_size = r.read_i64_raw()?,
            (3, T_I64) => out.num_rows = r.read_i64_raw()?,
            _ => r.skip(ty)?,
        }
    }
    Ok(out)
}

fn parse_key_value(r: &mut CompactReader<'_>) -> Result<(String, String), DomainError> {
    let mut key = String::new();
    let mut value = String::new();
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (1, T_BINARY) => key = r.read_string()?,
            (2, T_BINARY) => value = r.read_string()?,
            _ => r.skip(ty)?,
        }
    }
    Ok((key, value))
}

fn parse_file_metadata(bytes: &[u8]) -> Result<FileMetaInfo, DomainError> {
    let mut r = CompactReader::new(bytes);
    let mut out = FileMetaInfo::default();
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (1, T_I32) => out.version = r.read_i32_raw()?,
            (2, T_LIST) => {
                let (elem_ty, size) = r.read_list_header()?;
                if elem_ty != T_STRUCT {
                    return Err(DomainError::Io("parquet: schema не список структур".into()));
                }
                for _ in 0..size {
                    out.schema.push(parse_schema_element(&mut r)?);
                }
            }
            (3, T_I64) => out.num_rows = r.read_i64_raw()?,
            (4, T_LIST) => {
                let (elem_ty, size) = r.read_list_header()?;
                if elem_ty != T_STRUCT {
                    return Err(DomainError::Io("parquet: row_groups не список структур".into()));
                }
                for _ in 0..size {
                    out.row_groups.push(parse_row_group(&mut r)?);
                }
            }
            (5, T_LIST) => {
                let (elem_ty, size) = r.read_list_header()?;
                if elem_ty != T_STRUCT {
                    return Err(DomainError::Io("parquet: key_value_metadata не список".into()));
                }
                for _ in 0..size {
                    out.key_values.push(parse_key_value(&mut r)?);
                }
            }
            (6, T_BINARY) => out.created_by = r.read_string()?,
            _ => r.skip(ty)?,
        }
    }
    Ok(out)
}

struct PageHeaderInfo {
    page_type: i32,
    uncompressed_page_size: usize,
    compressed_page_size: usize,
    num_values: usize,
}

fn parse_page_header(bytes: &[u8]) -> Result<(PageHeaderInfo, usize), DomainError> {
    let mut r = CompactReader::new(bytes);
    let mut out = PageHeaderInfo {
        page_type: -1,
        uncompressed_page_size: 0,
        compressed_page_size: 0,
        num_values: 0,
    };
    let mut last = 0i16;
    while let Some((id, ty)) = r.read_field_header(&mut last)? {
        match (id, ty) {
            (1, T_I32) => out.page_type = r.read_i32_raw()?,
            (2, T_I32) => out.uncompressed_page_size = r.read_i32_raw()? as usize,
            (3, T_I32) => out.compressed_page_size = r.read_i32_raw()? as usize,
            (5, T_STRUCT) => {
                let mut dlast = 0i16;
                while let Some((did, dty)) = r.read_field_header(&mut dlast)? {
                    match (did, dty) {
                        (1, T_I32) => out.num_values = r.read_i32_raw()? as usize,
                        _ => r.skip(dty)?,
                    }
                }
            }
            _ => r.skip(ty)?,
        }
    }
    Ok((out, r.pos))
}

/// Прочитать метаданные файла без декодирования всех данных.
pub fn parquet_file_info(path: impl AsRef<Path>) -> Result<ParquetFileInfo, DomainError> {
    let bytes = std::fs::read(path.as_ref())?;
    if bytes.len() < 12 {
        return Err(DomainError::Io("parquet: файл слишком короткий".into()));
    }
    if &bytes[..4] != PARQUET_MAGIC || &bytes[bytes.len() - 4..] != PARQUET_MAGIC {
        return Err(DomainError::Io("parquet: неверная сигнатура PAR1".into()));
    }
    let footer_len = u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap())
        as usize;
    if footer_len > bytes.len() - 8 {
        return Err(DomainError::Io("parquet: некорректная длина footer".into()));
    }
    let footer_start = bytes.len() - 8 - footer_len;
    let meta = parse_file_metadata(&bytes[footer_start..footer_start + footer_len])?;
    let mut columns = Vec::new();
    let mut pages = Vec::new();
    for rg in &meta.row_groups {
        for (idx, chunk) in rg.columns.iter().enumerate() {
            let name = meta
                .schema
                .iter()
                .skip(1)
                .nth(idx)
                .map(|s| s.name.clone())
                .unwrap_or_else(|| format!("col{idx}"));
            columns.push(name.clone());
            let offset = chunk.data_page_offset as usize;
            if offset < bytes.len() {
                let (hdr, consumed) = parse_page_header(&bytes[offset..])?;
                pages.push(PageInfo {
                    column: name,
                    page_type: hdr.page_type,
                    num_values: hdr.num_values,
                    uncompressed_bytes: hdr.uncompressed_page_size,
                    compressed_bytes: hdr.compressed_page_size,
                    data_offset: offset + consumed,
                });
            }
        }
    }
    Ok(ParquetFileInfo {
        path: path.as_ref().display().to_string(),
        file_bytes: bytes.len(),
        footer_bytes: footer_len,
        num_rows: meta.num_rows,
        columns,
        row_groups: meta.row_groups.len(),
        pages,
        metadata: meta.key_values.into_iter().collect(),
        created_by: meta.created_by,
    })
}

/// Прочитать файл Apache Parquet, записанный `write_parquet` (плоские REQUIRED-колонки).
pub fn read_parquet(path: impl AsRef<Path>) -> Result<ParquetTable, DomainError> {
    let bytes = std::fs::read(path.as_ref())?;
    if bytes.len() < 12 {
        return Err(DomainError::Io("parquet: файл слишком короткий".into()));
    }
    if &bytes[..4] != PARQUET_MAGIC || &bytes[bytes.len() - 4..] != PARQUET_MAGIC {
        return Err(DomainError::Io("parquet: неверная сигнатура PAR1".into()));
    }
    let footer_len = u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap())
        as usize;
    if footer_len > bytes.len() - 8 {
        return Err(DomainError::Io("parquet: некорректная длина footer".into()));
    }
    let footer_start = bytes.len() - 8 - footer_len;
    let meta = parse_file_metadata(&bytes[footer_start..footer_start + footer_len])?;

    let leaf_schema: Vec<&SchemaElementInfo> = meta.schema.iter().skip(1).collect();
    if leaf_schema.is_empty() {
        return Err(DomainError::Io("parquet: пустая схема".into()));
    }

    let mut columns_data: Vec<Option<ParquetColumn>> = vec![None; leaf_schema.len()];
    for rg in &meta.row_groups {
        for (idx, chunk) in rg.columns.iter().enumerate() {
            if idx >= leaf_schema.len() {
                return Err(DomainError::Io("parquet: колонок больше, чем в схеме".into()));
            }
            if chunk.codec != CODEC_UNCOMPRESSED {
                return Err(DomainError::Io(format!(
                    "parquet: кодек {} не поддерживается (только UNCOMPRESSED)",
                    chunk.codec
                )));
            }
            let schema = leaf_schema[idx];
            let expected_type = schema.type_code.unwrap_or(chunk.type_code);
            let mut pos = chunk.data_page_offset as usize;
            let mut values_total: Vec<ColumnData> = Vec::new();
            let mut remaining = chunk.num_values.max(0) as usize;
            while remaining > 0 {
                if pos >= bytes.len() {
                    return Err(DomainError::Io("parquet: страница вне файла".into()));
                }
                let (hdr, consumed) = parse_page_header(&bytes[pos..])?;
                if hdr.page_type != PAGE_DATA {
                    return Err(DomainError::Io(format!(
                        "parquet: ожидалась DATA_PAGE, получено {}",
                        hdr.page_type
                    )));
                }
                let data_start = pos + consumed;
                let data_end = data_start + hdr.compressed_page_size;
                if data_end > bytes.len() {
                    return Err(DomainError::Io("parquet: усечённые данные страницы".into()));
                }
                let count = hdr.num_values.min(remaining);
                let decoded = ColumnData::decode_plain(
                    expected_type,
                    &bytes[data_start..data_end],
                    count,
                )?;
                values_total.push(decoded);
                remaining = remaining.saturating_sub(count);
                pos = data_end;
                if count == 0 {
                    break;
                }
            }
            let merged = merge_columns(values_total)?;
            match &mut columns_data[idx] {
                None => {
                    columns_data[idx] = Some(ParquetColumn {
                        name: schema.name.clone(),
                        data: merged,
                    });
                }
                Some(existing) => {
                    existing.data = append_column_data(&existing.data, &merged)?;
                }
            }
        }
    }
    let columns: Vec<ParquetColumn> = columns_data
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            c.ok_or_else(|| {
                DomainError::Io(format!(
                    "parquet: колонка {} отсутствует в row group",
                    leaf_schema.get(i).map(|s| s.name.as_str()).unwrap_or("?")
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(first) = columns.first() {
        let rows = first.data.len();
        if columns.iter().any(|c| c.data.len() != rows) {
            return Err(DomainError::Io("parquet: колонки разной длины".into()));
        }
    }
    let num_rows = meta.num_rows.max(0) as usize;
    if let Some(first) = columns.first() {
        if first.data.len() != num_rows && num_rows != 0 {
            return Err(DomainError::Io(format!(
                "parquet: num_rows={} не совпадает с длиной колонок {}",
                num_rows,
                first.data.len()
            )));
        }
    }
    let detected_rows = columns.first().map(|c| c.data.len()).unwrap_or(0);
    Ok(ParquetTable {
        columns,
        num_rows: if num_rows != 0 { num_rows } else { detected_rows },
        metadata: meta.key_values.into_iter().collect(),
    })
}

fn merge_columns(parts: Vec<ColumnData>) -> Result<ColumnData, DomainError> {
    let mut it = parts.into_iter();
    let mut acc = it.next().ok_or_else(|| DomainError::Io("parquet: нет данных".into()))?;
    for part in it {
        acc = append_column_data(&acc, &part)?;
    }
    Ok(acc)
}

fn append_column_data(a: &ColumnData, b: &ColumnData) -> Result<ColumnData, DomainError> {
    Ok(match (a, b) {
        (ColumnData::F64(x), ColumnData::F64(y)) => {
            let mut v = x.clone();
            v.extend_from_slice(y);
            ColumnData::F64(v)
        }
        (ColumnData::F32(x), ColumnData::F32(y)) => {
            let mut v = x.clone();
            v.extend_from_slice(y);
            ColumnData::F32(v)
        }
        (ColumnData::I64(x), ColumnData::I64(y)) => {
            let mut v = x.clone();
            v.extend_from_slice(y);
            ColumnData::I64(v)
        }
        (ColumnData::I32(x), ColumnData::I32(y)) => {
            let mut v = x.clone();
            v.extend_from_slice(y);
            ColumnData::I32(v)
        }
        _ => {
            return Err(DomainError::Io(
                "parquet: несовместимые типы колонок при склейке страниц".into(),
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "tspice_parquet_{}_{}_{}.parquet",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ))
    }

    #[test]
    fn roundtrip_all_column_types_and_metadata() {
        let path = temp_file("roundtrip");
        let mut table = ParquetTable::new();
        table.add_f64("site_x", vec![0.0, 1.5, -2.25]);
        table.add_f32("strain", vec![0.1, 0.2, -0.3]);
        table.add_i64("id", vec![1, 2, 3]);
        table.add_i32("site_type", vec![0, 1, 2]);
        table.num_rows = 3;
        table.set_metadata("device.kind", "finfet");
        table.set_metadata("backend", "gpu_wgpu_f32");
        let written = write_parquet(&path, &table).expect("write parquet");
        assert!(written > 100);

        let bytes = std::fs::read(&path).expect("read bytes");
        assert_eq!(&bytes[..4], PARQUET_MAGIC);
        assert_eq!(&bytes[bytes.len() - 4..], PARQUET_MAGIC);

        let loaded = read_parquet(&path).expect("read parquet");
        assert_eq!(loaded.num_rows, 3);
        assert_eq!(loaded.columns, table.columns);
        assert_eq!(loaded.metadata.get("device.kind").map(String::as_str), Some("finfet"));
        assert_eq!(loaded.metadata.get("backend").map(String::as_str), Some("gpu_wgpu_f32"));

        let info = parquet_file_info(&path).expect("info");
        assert_eq!(info.num_rows, 3);
        assert_eq!(info.columns.len(), 4);
        assert_eq!(info.row_groups, 1);
        assert_eq!(info.pages.len(), 4);
        assert!(info.footer_bytes > 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn column_stats_are_consistent() {
        let mut table = ParquetTable::new();
        table.add_f64("v", vec![1.0, 2.0, 3.0, 4.0]);
        table.num_rows = 4;
        let stats = table.stats();
        assert_eq!(stats[0].min, 1.0);
        assert_eq!(stats[0].max, 4.0);
        assert!((stats[0].mean - 2.5).abs() < 1e-12);
        assert!((stats[0].std - 1.118_033_988_749_895).abs() < 1e-9);
    }

    #[test]
    fn invalid_magic_rejected() {
        let path = temp_file("bad");
        std::fs::write(&path, b"NOTAPARQUETFILE").unwrap();
        assert!(read_parquet(&path).is_err());
        assert!(parquet_file_info(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mismatched_column_lengths_rejected() {
        let mut table = ParquetTable::new();
        table.add_f64("a", vec![1.0, 2.0]);
        table.add_f64("b", vec![1.0]);
        assert!(table.validate().is_err());
    }
}
