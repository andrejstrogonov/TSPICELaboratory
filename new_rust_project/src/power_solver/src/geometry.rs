//! Каталог геометрий всех семейств приборов.
//!
//! JSON-файлы из каталога `geometries/` встраиваются в бинарник через
//! `include_str!`, поэтому нативный .exe остаётся автономным (NFR-PORT-01).
//! Модуль используется UI (отображение слоёв и параметров), генератором
//! кристаллической решётки и тестами полноты каталога.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::domain::{Device, DeviceKind, DomainError};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatticeSpec {
    pub structure: String,
    pub material: String,
    pub a_angstrom: f64,
    #[serde(default)]
    pub c_angstrom: Option<f64>,
    #[serde(default)]
    pub basis: Vec<[f64; 3]>,
}

impl LatticeSpec {
    pub fn a_nm(&self) -> f64 {
        self.a_angstrom * 0.1
    }

    pub fn c_nm(&self) -> f64 {
        self.c_angstrom.map(|c| c * 0.1).unwrap_or_else(|| self.a_nm())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GeometryLayer {
    pub name: String,
    pub material: String,
    pub role: String,
    pub z_from_nm: f64,
    pub z_to_nm: f64,
    pub thickness_nm: f64,
    #[serde(default)]
    pub doping_cm3: f64,
}

impl GeometryLayer {
    pub fn thickness(&self) -> f64 {
        (self.z_to_nm - self.z_from_nm).abs().max(self.thickness_nm)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceGeometry {
    pub kind: String,
    pub title: String,
    pub lattice: LatticeSpec,
    pub bounding_box_nm: [f64; 3],
    #[serde(default)]
    pub parameters: BTreeMap<String, f64>,
    pub layers: Vec<GeometryLayer>,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl DeviceGeometry {
    pub fn device_kind(&self) -> Option<DeviceKind> {
        DeviceKind::from_str_id(&self.kind)
    }

    pub fn total_thickness_nm(&self) -> f64 {
        let min = self
            .layers
            .iter()
            .map(|l| l.z_from_nm.min(l.z_to_nm))
            .fold(f64::INFINITY, f64::min);
        let max = self
            .layers
            .iter()
            .map(|l| l.z_from_nm.max(l.z_to_nm))
            .fold(f64::NEG_INFINITY, f64::max);
        if min.is_finite() && max.is_finite() && max > min {
            max - min
        } else {
            self.bounding_box_nm[2]
        }
    }

    pub fn layer(&self, role: &str) -> Option<&GeometryLayer> {
        self.layers.iter().find(|l| l.role == role)
    }

    pub fn validate(&self) -> Result<(), DomainError> {
        if self.kind.trim().is_empty() || self.title.trim().is_empty() {
            return Err(DomainError::Validation("geometry: пустой kind/title".into()));
        }
        if self.lattice.a_angstrom <= 0.0 || !self.lattice.a_angstrom.is_finite() {
            return Err(DomainError::Validation(format!(
                "geometry {}: неположительная постоянная решётки",
                self.kind
            )));
        }
        if self.bounding_box_nm.iter().any(|&v| !(v.is_finite() && v > 0.0)) {
            return Err(DomainError::Validation(format!(
                "geometry {}: некорректный bounding box",
                self.kind
            )));
        }
        if self.layers.is_empty() {
            return Err(DomainError::Validation(format!(
                "geometry {}: отсутствуют слои",
                self.kind
            )));
        }
        for l in &self.layers {
            if l.name.trim().is_empty() || l.material.trim().is_empty() {
                return Err(DomainError::Validation(format!(
                    "geometry {}: слой без имени/материала",
                    self.kind
                )));
            }
            if l.thickness_nm <= 0.0 || !l.thickness_nm.is_finite() {
                return Err(DomainError::Validation(format!(
                    "geometry {}: слой {} имеет неположительную толщину",
                    self.kind, l.name
                )));
            }
            if l.doping_cm3 < 0.0 || !l.doping_cm3.is_finite() {
                return Err(DomainError::Validation(format!(
                    "geometry {}: слой {} имеет некорректное легирование",
                    self.kind, l.name
                )));
            }
        }
        Ok(())
    }

    /// Адаптация геометрии под фактические размеры прибора из UI.
    pub fn apply_to_device(&self, device: &Device) -> Device {
        let mut out = device.clone();
        out.geometry
            .insert("lattice_a_nm".into(), self.lattice.a_nm());
        out.geometry
            .insert("geometry_layers".into(), self.layers.len() as f64);
        out.geometry
            .insert("geometry_thickness_nm".into(), self.total_thickness_nm());
        if let Some(channel) = self.layer("channel") {
            out.body_thickness_nm = channel.thickness_nm.max(1.0);
        }
        out
    }
}

const GEO_PLANAR: &str = include_str!("../../../geometries/planar_mosfet.json");
const GEO_FD_SOI: &str = include_str!("../../../geometries/fd_soi.json");
const GEO_FINFET: &str = include_str!("../../../geometries/finfet.json");
const GEO_GAA_NS: &str = include_str!("../../../geometries/gaa_nanosheet.json");
const GEO_GAA_NW: &str = include_str!("../../../geometries/gaa_nanowire.json");
const GEO_TFET: &str = include_str!("../../../geometries/tfet.json");
const GEO_HEMT: &str = include_str!("../../../geometries/hemt.json");
const GEO_MEMRISTOR: &str = include_str!("../../../geometries/memristor.json");
const GEO_MEMTRANSISTOR: &str = include_str!("../../../geometries/memtransistor.json");
const GEO_CAD: &str = include_str!("../../../geometries/cad_custom.json");

fn raw_geometry_json(kind: DeviceKind) -> &'static str {
    match kind {
        DeviceKind::PlanarMosfet => GEO_PLANAR,
        DeviceKind::FdSoi => GEO_FD_SOI,
        DeviceKind::Finfet => GEO_FINFET,
        DeviceKind::GaaNanosheet => GEO_GAA_NS,
        DeviceKind::GaaNanowire => GEO_GAA_NW,
        DeviceKind::Tfet => GEO_TFET,
        DeviceKind::Hemt => GEO_HEMT,
        DeviceKind::Memristor => GEO_MEMRISTOR,
        DeviceKind::Memtransistor => GEO_MEMTRANSISTOR,
        DeviceKind::CadCustom => GEO_CAD,
    }
}

/// Геометрия для семейства прибора (встроенный JSON).
pub fn geometry_for_kind(kind: DeviceKind) -> DeviceGeometry {
    serde_json::from_str(raw_geometry_json(kind))
        .unwrap_or_else(|e| panic!("встроенная геометрия {} повреждена: {e}", kind.as_str()))
}

/// Все 10 семейств приборов в порядке `DeviceKind::ALL`.
pub fn all_geometries() -> Vec<DeviceGeometry> {
    DeviceKind::ALL
        .into_iter()
        .map(geometry_for_kind)
        .collect()
}

/// Поиск геометрии по строковому идентификатору семейства.
pub fn geometry_by_id(id: &str) -> Option<DeviceGeometry> {
    DeviceKind::from_str_id(id).map(geometry_for_kind)
}

/// Сырой JSON геометрии (для экспорта/визуализации в UI).
pub fn geometry_json(kind: DeviceKind) -> &'static str {
    raw_geometry_json(kind)
}

/// Записать весь каталог геометрий в указанный каталог (например, `geometries/`).
pub fn write_geometry_catalog(dir: impl AsRef<Path>) -> Result<Vec<std::path::PathBuf>, DomainError> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)?;
    let mut paths = Vec::new();
    for kind in DeviceKind::ALL {
        let path = dir.join(format!("{}.json", kind.as_str()));
        std::fs::write(&path, geometry_json(kind))?;
        paths.push(path);
    }
    Ok(paths)
}

/// Загрузить геометрию из внешнего JSON-файла с валидацией.
pub fn load_geometry(path: impl AsRef<Path>) -> Result<DeviceGeometry, DomainError> {
    let text = std::fs::read_to_string(path.as_ref())?;
    let geometry: DeviceGeometry = serde_json::from_str(&text)?;
    geometry.validate()?;
    Ok(geometry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_device_kind_has_valid_geometry() {
        for kind in DeviceKind::ALL {
            let g = geometry_for_kind(kind);
            assert_eq!(g.kind, kind.as_str());
            g.validate().unwrap_or_else(|e| panic!("{}: {e}", kind.as_str()));
            assert!(g.lattice.a_angstrom > 2.0 && g.lattice.a_angstrom < 10.0);
            assert!(g.layers.len() >= 2);
            assert!(g.total_thickness_nm() > 0.0);
        }
    }

    #[test]
    fn embedded_json_parses_and_roundtrips() {
        for kind in DeviceKind::ALL {
            let parsed: DeviceGeometry = serde_json::from_str(geometry_json(kind)).expect("parse");
            assert_eq!(parsed, geometry_for_kind(kind));
            let serialized = serde_json::to_string(&parsed).expect("serialize");
            let again: DeviceGeometry = serde_json::from_str(&serialized).expect("reparse");
            assert_eq!(again.kind, parsed.kind);
        }
    }

    #[test]
    fn geometry_catalog_files_exist_in_repository() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../geometries");
        for kind in DeviceKind::ALL {
            let path = root.join(format!("{}.json", kind.as_str()));
            let loaded = load_geometry(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!(loaded, geometry_for_kind(kind));
        }
    }

    #[test]
    fn geometry_apply_to_device_sets_body_thickness() {
        let g = geometry_for_kind(DeviceKind::Finfet);
        let device = Device::new("fin", DeviceKind::Finfet);
        let adapted = g.apply_to_device(&device);
        assert!(adapted.geometry.contains_key("lattice_a_nm"));
        assert!((adapted.body_thickness_nm - 40.0).abs() < 1e-9);
    }
}
