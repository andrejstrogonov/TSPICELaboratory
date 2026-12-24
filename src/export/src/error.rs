//! Ошибки экспорта.

use std::fmt;

pub type Result<T> = std::result::Result<T, ExportError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportError {
    /// Ошибка ввода-вывода (каталог, файл).
    Io(String),
    /// Ошибка разбора или отрисовки шрифта.
    Font(String),
    /// Некорректные или пустые данные для экспорта.
    Data(String),
    /// Ошибка кодирования конкретного формата.
    Format(String),
    /// Ошибка кодирования растрового изображения.
    Image(String),
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(s) => write!(f, "ввод-вывод: {s}"),
            Self::Font(s) => write!(f, "шрифт: {s}"),
            Self::Data(s) => write!(f, "данные: {s}"),
            Self::Format(s) => write!(f, "формат: {s}"),
            Self::Image(s) => write!(f, "изображение: {s}"),
        }
    }
}

impl std::error::Error for ExportError {}

impl From<std::io::Error> for ExportError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}
