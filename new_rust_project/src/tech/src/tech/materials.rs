//! Модель материалов и их характеристик (для операций и подложек).
//!
//! Справочный каталог (Si, SiO2, Si3N4, HfO2, Al2O3, Cu, Al, TiN, TaN, W, NiSi,
//! 4H-SiC, GaAs, GaN, AlGaN, InP, Ge, SiGe, алмаз, сапфир, плавленый кварц,
//! фоторезист и др.) хранится в SQLite — см. `materials_seed.sql`.

use super::model::TechError;

#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub id: i64,
    pub slug: String,
    pub name: String,
    /// substrate | semiconductor | dielectric | conductor | resist | active
    pub kind: String,
    pub bandgap_ev: f64,
    pub epsilon_r: f64,
    pub electron_mobility_cm2_vs: f64,
    pub hole_mobility_cm2_vs: f64,
    pub thermal_conductivity_w_mk: f64,
    pub cte_ppm_k: f64,
    pub notes: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MaterialInput {
    pub slug: String,
    pub name: String,
    pub kind: String,
    pub bandgap_ev: f64,
    pub epsilon_r: f64,
    pub electron_mobility_cm2_vs: f64,
    pub hole_mobility_cm2_vs: f64,
    pub thermal_conductivity_w_mk: f64,
    pub cte_ppm_k: f64,
    pub notes: String,
}

pub const MATERIAL_KINDS: [&str; 6] = [
    "substrate",
    "semiconductor",
    "dielectric",
    "conductor",
    "resist",
    "active",
];

impl MaterialInput {
    pub fn validate(&self) -> Result<(), TechError> {
        let slug = self.slug.trim();
        if slug.is_empty() {
            return Err(TechError::Validation(
                "Slug материала не должен быть пустым".into(),
            ));
        }
        if !slug
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            return Err(TechError::Validation(format!(
                "Slug материала '{slug}' допускает только a-z, 0-9 и _"
            )));
        }
        if self.name.trim().is_empty() {
            return Err(TechError::Validation(
                "Имя материала не должно быть пустым".into(),
            ));
        }
        if !MATERIAL_KINDS.contains(&self.kind.as_str()) {
            return Err(TechError::Validation(format!(
                "Неизвестный тип материала: {}",
                self.kind
            )));
        }
        for (field, value) in [
            ("epsilon_r", self.epsilon_r),
            ("thermal_conductivity_w_mk", self.thermal_conductivity_w_mk),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(TechError::Validation(format!(
                    "{field} должно быть положительным конечным числом (получено {value})"
                )));
            }
        }
        for (field, value) in [
            ("bandgap_ev", self.bandgap_ev),
            ("electron_mobility_cm2_vs", self.electron_mobility_cm2_vs),
            ("hole_mobility_cm2_vs", self.hole_mobility_cm2_vs),
            ("cte_ppm_k", self.cte_ppm_k),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(TechError::Validation(format!(
                    "{field} должно быть неотрицательным конечным числом (получено {value})"
                )));
            }
        }
        Ok(())
    }
}
