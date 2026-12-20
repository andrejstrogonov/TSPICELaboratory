//! Слои PDK (GDS-слои, цвета, толщины, электрические параметры).
//!
//! Справочный набор слоёв хранится в SQLite (`pdk_layers_seed.sql`) и
//! доступен для редактирования через CRUD; генератор PDK берёт слои из БД.

use super::model::TechError;

#[derive(Debug, Clone, PartialEq)]
pub struct PdkLayer {
    pub id: i64,
    pub name: String,
    /// drawing | pin | net | ...
    pub purpose: String,
    pub gds: i64,
    pub datatype: i64,
    pub color: String,
    pub thickness_nm: f64,
    pub eps: f64,
    pub sheet_ohm: f64,
    pub cap_ff_um: f64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdkLayerInput {
    pub name: String,
    pub purpose: String,
    pub gds: i64,
    pub datatype: i64,
    pub color: String,
    pub thickness_nm: f64,
    pub eps: f64,
    pub sheet_ohm: f64,
    pub cap_ff_um: f64,
}

impl PdkLayerInput {
    pub fn validate(&self) -> Result<(), TechError> {
        if self.name.trim().is_empty() {
            return Err(TechError::Validation(
                "Имя слоя PDK не должно быть пустым".into(),
            ));
        }
        if !self
            .name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(TechError::Validation(format!(
                "Имя слоя PDK '{}' допускает только латиницу, цифры и _",
                self.name
            )));
        }
        if self.purpose.trim().is_empty() {
            return Err(TechError::Validation(
                "Назначение (purpose) слоя не должно быть пустым".into(),
            ));
        }
        if self.color.trim().is_empty() {
            return Err(TechError::Validation(
                "Цвет слоя не должен быть пустым".into(),
            ));
        }
        if self.gds < 0 || self.datatype < 0 {
            return Err(TechError::Validation(
                "GDS-номер и datatype слоя должны быть неотрицательными".into(),
            ));
        }
        for (field, value) in [
            ("thickness_nm", self.thickness_nm),
            ("eps", self.eps),
            ("sheet_ohm", self.sheet_ohm),
            ("cap_ff_um", self.cap_ff_um),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(TechError::Validation(format!(
                    "{field} слоя PDK должно быть неотрицательным конечным числом (получено {value})"
                )));
            }
        }
        if self.eps <= 0.0 {
            return Err(TechError::Validation(
                "eps слоя PDK должен быть положительным".into(),
            ));
        }
        Ok(())
    }
}

impl PdkLayer {
    pub fn to_input(&self) -> PdkLayerInput {
        PdkLayerInput {
            name: self.name.clone(),
            purpose: self.purpose.clone(),
            gds: self.gds,
            datatype: self.datatype,
            color: self.color.clone(),
            thickness_nm: self.thickness_nm,
            eps: self.eps,
            sheet_ohm: self.sheet_ohm,
            cap_ff_um: self.cap_ff_um,
        }
    }
}

/// Слои PDK по умолчанию (из SQLite-сида) для генерации без явного хранилища.
pub fn default_pdk_layers() -> Vec<PdkLayer> {
    use std::sync::OnceLock;
    static LAYERS: OnceLock<Vec<PdkLayer>> = OnceLock::new();
    LAYERS
        .get_or_init(|| {
            super::store::TechStore::in_memory()
                .and_then(|store| store.list_pdk_layers())
                .unwrap_or_default()
        })
        .clone()
}
