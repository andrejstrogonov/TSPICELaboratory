//! Каталог материалов и их характеристик (для операций и подложек).
//!
//! Значения — типовые справочные (Si, SiO2, Si3N4, HfO2, Al2O3, Cu, Al, TiN,
//! TaN, W, NiSi, 4H-SiC, GaAs, GaN, AlGaN, InP, Ge, SiGe, алмаз, сапфир,
//! плавленый кварц, фоторезист). Пользователь может менять их через CRUD.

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
            return Err(TechError::Validation("Slug материала не должен быть пустым".into()));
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
            return Err(TechError::Validation("Имя материала не должно быть пустым".into()));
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

/// Справочник известных материалов (значения округлены до типовых).
pub fn default_materials() -> Vec<MaterialInput> {
    let m = |slug: &str,
             name: &str,
             kind: &str,
             eg: f64,
             eps: f64,
             mu_n: f64,
             mu_p: f64,
             k: f64,
             cte: f64,
             notes: &str| MaterialInput {
        slug: slug.into(),
        name: name.into(),
        kind: kind.into(),
        bandgap_ev: eg,
        epsilon_r: eps,
        electron_mobility_cm2_vs: mu_n,
        hole_mobility_cm2_vs: mu_p,
        thermal_conductivity_w_mk: k,
        cte_ppm_k: cte,
        notes: notes.into(),
    };
    vec![
        // Подложки / полупроводники
        m("si", "Кремний Si (100)", "substrate", 1.12, 11.7, 1400.0, 450.0, 148.0, 2.6,
          "Стандартная кремниевая подложка CMOS/BiCMOS"),
        m("sic_4h", "Карбид кремния 4H-SiC", "substrate", 3.26, 9.7, 900.0, 120.0, 490.0, 4.0,
          "Широкозонная подложка силовой электроники (MOSFET/диоды Шоттки)"),
        m("gaas", "Арсенид галлия GaAs", "substrate", 1.42, 12.9, 8500.0, 400.0, 55.0, 5.7,
          "СВЧ-подложка MESFET/pHEMT и оптоэлектроника"),
        m("gan", "Нитрид галлия GaN", "semiconductor", 3.40, 9.0, 1200.0, 30.0, 130.0, 5.6,
          "Широкозонный слой HEMT (AlGaN/GaN) для СВЧ и силовой электроники"),
        m("algan", "AlGaN (Al0.25Ga0.75N)", "semiconductor", 3.70, 9.5, 1000.0, 30.0, 30.0, 5.0,
          "Барьерный слой HEMT: двумерный электронный газ"),
        m("inp", "Фосфид индия InP", "substrate", 1.34, 12.5, 5400.0, 200.0, 68.0, 4.6,
          "Подложка InP для HBT, фотодетекторов и телекоммуникационных СВЧ-приборов"),
        m("inge_as", "InGaAs (In0.53Ga0.47As)", "semiconductor", 0.74, 13.9, 10000.0, 250.0, 5.0, 5.7,
          "Узкозонный канал InP-HBT/HEMT и фотодиодов"),
        m("ge", "Германий Ge", "semiconductor", 0.67, 16.2, 3900.0, 1900.0, 60.0, 6.0,
          "Ge-on-Si фотодетекторы, напряжённые каналы SiGe"),
        m("si_ge", "SiGe (Si0.8Ge0.2)", "semiconductor", 0.96, 14.0, 1500.0, 500.0, 20.0, 3.5,
          "Напряжённый SiGe-канал BiCMOS/HBT"),
        m("diamond", "Алмаз (CVD)", "substrate", 5.47, 5.7, 2000.0, 1800.0, 2000.0, 1.1,
          "Сверхширокозонная подложка для мощных и радиационно-стойких приборов"),
        m("sapphire", "Сапфир Al2O3 (подложка)", "substrate", 8.8, 9.3, 0.0, 0.0, 35.0, 5.3,
          "Подложка для GaN LED и СВЧ-гетероструктур"),
        m("fused_silica", "Плавленый кварц SiO2 (стекло)", "substrate", 8.9, 3.8, 0.0, 0.0, 1.4, 0.55,
          "Стеклянная подложка для MEMS, интерпозеров и оптических структур"),
        // Диэлектрики
        m("sio2", "Диоксид кремния SiO2", "dielectric", 8.9, 3.9, 0.0, 0.0, 1.4, 0.5,
          "Затворный/межслойный оксид"),
        m("si3n4", "Нитрид кремния Si3N4", "dielectric", 5.3, 7.5, 0.0, 0.0, 30.0, 3.3,
          "Пассивация, спейсеры, маска"),
        m("hfo2", "Оксид гафния HfO2 (High-k)", "dielectric", 6.0, 25.0, 0.0, 0.0, 1.1, 6.0,
          "High-k затворный диэлектрик ALD"),
        m("al2o3", "Оксид алюминия Al2O3 (ALD)", "dielectric", 8.8, 9.0, 0.0, 0.0, 35.0, 5.0,
          "High-k диэлектрик и пассивация GaN/SiC"),
        m("ta2o5", "Оксид тантала Ta2O5", "dielectric", 3.8, 25.0, 0.0, 0.0, 8.0, 3.6,
          "Высокореактивный High-k слой ALD"),
        m("tio2", "Оксид титана TiO2", "dielectric", 3.2, 80.0, 0.0, 0.0, 11.0, 9.0,
          "High-k переходный слой в ALD-стеке"),
        m("memristor_oxide", "Активный оксид HfOx/SiOx (золь-гель)", "active", 4.0, 12.0, 0.0, 0.0, 1.2, 5.0,
          "Кислородно-вакансионный переключающий слой мемристора/мемтранзистора"),
        m("photoresist", "Фоторезист (i-line/DUV)", "resist", 3.0, 2.8, 0.0, 0.0, 0.2, 50.0,
          "Полимерная маска литографии"),
        // Проводники
        m("cu", "Медь Cu", "conductor", 0.0, 1.0, 0.0, 0.0, 398.0, 16.5,
          "Межсоединения BEOL (ECD Damascene)"),
        m("al", "Алюминий Al", "conductor", 0.0, 1.0, 0.0, 0.0, 237.0, 23.1,
          "Металлизация контактов/линий"),
        m("w", "Вольфрам W", "conductor", 0.0, 1.0, 0.0, 0.0, 173.0, 4.5,
          "Контактные виайи W-plug"),
        m("tin", "Нитрид титана TiN", "conductor", 0.0, 1.0, 0.0, 0.0, 29.0, 9.4,
          "Барьерный слой / затвор металл"),
        m("tan", "Нитрид тантала TaN", "conductor", 0.0, 1.0, 0.0, 0.0, 8.0, 6.3,
          "Барьерный слой Cu"),
        m("nisi", "Силицид никеля NiSi", "conductor", 0.0, 1.0, 0.0, 0.0, 25.0, 14.0,
          "Salicide контактов Si истока/стока/затвора"),
        m("nige_au", "Омический контакт AuGe/Ni/Au (для GaAs)", "conductor", 0.0, 1.0, 0.0, 0.0, 100.0, 13.0,
          "Сплавной омический контакт GaAs (420 °C)"),
        m("tial_ni_au", "Омический контакт Ti/Al/Ni/Au (для GaN)", "conductor", 0.0, 1.0, 0.0, 0.0, 150.0, 15.0,
          "Омический контакт GaN/AlGaN HEMT (850 °C)"),
        m("ni_sic", "Контакты Ni/Ti/Ni на SiC", "conductor", 0.0, 1.0, 0.0, 0.0, 90.0, 13.0,
          "Омические контакты карбида кремния (950–1000 °C)"),
    ]
}
