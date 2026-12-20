//! Типы технологического контура: операции, маршруты, партии, джобы, логи, артефакты.

use std::fmt;

use super::materials::Material;

/// Ошибки технологического слоя (БД, валидация, генерация артефактов).
#[derive(Debug, Clone, PartialEq)]
pub enum TechError {
    Validation(String),
    Database(String),
    Artifact(String),
}

impl fmt::Display for TechError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(msg) => write!(f, "Ошибка валидации: {msg}"),
            Self::Database(msg) => write!(f, "Ошибка БД: {msg}"),
            Self::Artifact(msg) => write!(f, "Ошибка артефакта: {msg}"),
        }
    }
}

impl std::error::Error for TechError {}

impl From<rusqlite::Error> for TechError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Database(e.to_string())
    }
}

impl From<std::io::Error> for TechError {
    fn from(e: std::io::Error) -> Self {
        Self::Artifact(e.to_string())
    }
}

/// Категории (8 групп + сквозные операции и back-end) стандартного цикла фабрики.
pub const OPERATION_CATEGORIES: [&str; 10] = [
    "wafer_prep",
    "thermal_deposition",
    "photolithography",
    "etch_strip",
    "doping",
    "anneal",
    "metallization",
    "planarization",
    "metrology_inspection",
    "back_end",
];

pub fn operation_category_label(category: &str) -> &str {
    match category {
        "wafer_prep" => "1. Подготовка пластин",
        "thermal_deposition" => "2. Термические процессы и осаждение",
        "photolithography" => "3. Фотолитография",
        "etch_strip" => "4. Травление и снятие масок",
        "doping" => "5. Легирование",
        "anneal" => "6. Термический отжиг",
        "metallization" => "7. Металлизация",
        "planarization" => "8. Планаризация",
        "metrology_inspection" => "Сквозные: метрология и инспекция",
        "back_end" => "Back-end: тестирование и корпусирование",
        other => other,
    }
}

pub const OPERATION_KINDS: [&str; 37] = [
    // 1. Подготовка пластин
    "cleaning",
    "hf_dip",
    // 2. Термические процессы и осаждение
    "oxidation",
    "cvd",
    "ald",
    "epitaxy",
    "deposition",
    // 3. Фотолитография
    "hmds_coat",
    "soft_bake",
    "exposure",
    "peb",
    "development",
    "hard_bake",
    "photolithography",
    // 4. Травление и удаление масок
    "rie",
    "ale",
    "wet_etch",
    "ashing",
    "etch",
    // 5. Легирование
    "implant",
    "plad",
    // 6. Термический отжиг
    "rta",
    "laser_anneal",
    "anneal",
    // 7. Металлизация
    "pvd",
    "ecd",
    "salicide",
    "metallization",
    // 8. Планаризация
    "cmp",
    // Сквозные
    "metrology",
    "inspection",
    "passivation",
    "etest",
    // Back-end
    "wafer_probe",
    "backgrinding",
    "dicing",
    "packaging",
];

pub fn operation_kind_label(kind: &str) -> &str {
    match kind {
        "cleaning" => "Очистка (RCA Clean)",
        "hf_dip" => "Снятие естественного оксида (HF)",
        "oxidation" => "Термическое окисление SiO₂",
        "cvd" => "CVD/PECVD/LPCVD",
        "ald" => "ALD (High-k / барьер)",
        "epitaxy" => "Эпитаксия Si/SiGe",
        "deposition" => "Осаждение (общее)",
        "hmds_coat" => "HMDS + фоторезист (Spin Coating)",
        "soft_bake" => "Предварительная сушка (Soft Bake)",
        "exposure" => "Экспонирование (DUV/EUV)",
        "peb" => "Постэкспозиционная обработка (PEB)",
        "development" => "Проявление",
        "hard_bake" => "Дубление (Hard Bake)",
        "photolithography" => "Фотолитография (общая)",
        "rie" => "Сухое травление (RIE)",
        "ale" => "Атомно-слоевое травление (ALE)",
        "wet_etch" => "Мокрое травление (Wet Etch)",
        "ashing" => "Снятие фоторезиста (Ashing/Stripping)",
        "etch" => "Травление (общее)",
        "implant" => "Ионная имплантация",
        "plad" => "Плазменное легирование (PLAD)",
        "rta" => "Быстрый термический отжиг (RTA/Spike)",
        "laser_anneal" => "Лазерный отжиг (Laser Spike Anneal)",
        "anneal" => "Отжиг / активация (общий)",
        "pvd" => "PVD / магнетронное распыление",
        "ecd" => "ECD / гальваника (Damascene)",
        "salicide" => "Силицидирование (Salicide)",
        "metallization" => "Металлизация (общая)",
        "cmp" => "CMP (планаризация)",
        "metrology" => "Метрология (CD-SEM, эллипсометрия, Overlay)",
        "inspection" => "Инспекция дефектов",
        "passivation" => "Пассивация",
        "etest" => "Электрический контроль (E-test)",
        "wafer_probe" => "Тестирование на пластине (CP / Wafer Probing)",
        "backgrinding" => "Утонение пластины (Backgrinding)",
        "dicing" => "Резка пластины (Dicing)",
        "packaging" => "Корпусирование (CoWoS/InFO/SoIC, FT)",
        other => other,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Operation {
    pub id: i64,
    pub name: String,
    pub category: String,
    pub kind: String,
    pub temperature_c: f64,
    pub duration_min: f64,
    pub dose_cm2: f64,
    pub energy_kev: f64,
    pub notes: String,
    /// Материал операции (если выбран): его свойства применяются в расчёте.
    pub material_id: Option<i64>,
    pub material: Option<Material>,
    pub created_at: i64,
    pub updated_at: i64,
}

impl Operation {
    pub fn material_name(&self) -> &str {
        self.material
            .as_ref()
            .map(|m| m.name.as_str())
            .unwrap_or("—")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OperationInput {
    pub name: String,
    pub category: String,
    pub kind: String,
    pub temperature_c: f64,
    pub duration_min: f64,
    pub dose_cm2: f64,
    pub energy_kev: f64,
    pub notes: String,
    pub material_id: Option<i64>,
}

impl OperationInput {
    pub fn validate(&self) -> Result<(), TechError> {
        if self.name.trim().is_empty() {
            return Err(TechError::Validation(
                "Имя операции не должно быть пустым".into(),
            ));
        }
        if !OPERATION_CATEGORIES.contains(&self.category.as_str()) {
            return Err(TechError::Validation(format!(
                "Неизвестная категория операции: {}",
                self.category
            )));
        }
        if !OPERATION_KINDS.contains(&self.kind.as_str()) {
            return Err(TechError::Validation(format!(
                "Неизвестный тип операции: {}",
                self.kind
            )));
        }
        for (field, value) in [
            ("temperature_c", self.temperature_c),
            ("duration_min", self.duration_min),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(TechError::Validation(format!(
                    "{field} должно быть неотрицательным конечным числом (получено {value})"
                )));
            }
        }
        for (field, value) in [("dose_cm2", self.dose_cm2), ("energy_kev", self.energy_kev)] {
            if !value.is_finite() || value < 0.0 {
                return Err(TechError::Validation(format!(
                    "{field} должно быть неотрицательным конечным числом (получено {value})"
                )));
            }
        }
        if let Some(id) = self.material_id {
            if id <= 0 {
                return Err(TechError::Validation(
                    "material_id должен быть положительным".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Пресет подложки: типоразмер, материал и технологический узел.
#[derive(Debug, Clone, PartialEq)]
pub struct SubstratePreset {
    pub id: String,
    pub label: String,
    pub diameter_mm: f64,
    pub wafer_count: i64,
    pub device_kind: String,
    pub tech_node: String,
    /// Slug материала подложки из каталога материалов.
    pub material_slug: String,
    /// `true` — кремниевая подложка из основной лестницы 25–450 мм.
    pub is_silicon: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubstratePresetInput {
    pub id: String,
    pub label: String,
    pub diameter_mm: f64,
    pub wafer_count: i64,
    pub device_kind: String,
    pub tech_node: String,
    pub material_slug: String,
    pub is_silicon: bool,
}

impl SubstratePresetInput {
    pub fn validate(&self) -> Result<(), TechError> {
        let id = self.id.trim();
        if id.is_empty() {
            return Err(TechError::Validation(
                "ID пресета подложки не должен быть пустым".into(),
            ));
        }
        if !id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            return Err(TechError::Validation(format!(
                "ID пресета '{id}' допускает только a-z, 0-9 и _"
            )));
        }
        if self.label.trim().is_empty() {
            return Err(TechError::Validation(
                "Название пресета не должно быть пустым".into(),
            ));
        }
        if !self.diameter_mm.is_finite() || self.diameter_mm <= 0.0 {
            return Err(TechError::Validation(
                "Диаметр подложки должен быть положительным конечным числом".into(),
            ));
        }
        if self.wafer_count <= 0 {
            return Err(TechError::Validation(
                "Число пластин в партии должно быть > 0".into(),
            ));
        }
        if tspice_domain::domain::DeviceKind::from_str_id(self.device_kind.trim()).is_none() {
            return Err(TechError::Validation(format!(
                "Неизвестное семейство прибора: {}",
                self.device_kind
            )));
        }
        if self.tech_node.trim().is_empty() {
            return Err(TechError::Validation(
                "Технологический узел не должен быть пустым".into(),
            ));
        }
        if self.material_slug.trim().is_empty() {
            return Err(TechError::Validation(
                "Материал подложки не должен быть пустым".into(),
            ));
        }
        Ok(())
    }
}

impl SubstratePreset {
    pub fn to_input(&self) -> SubstratePresetInput {
        SubstratePresetInput {
            id: self.id.clone(),
            label: self.label.clone(),
            diameter_mm: self.diameter_mm,
            wafer_count: self.wafer_count,
            device_kind: self.device_kind.clone(),
            tech_node: self.tech_node.clone(),
            material_slug: self.material_slug.clone(),
            is_silicon: self.is_silicon,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub id: i64,
    pub name: String,
    pub substrate_size_id: String,
    pub diameter_mm: f64,
    pub device_kind: String,
    pub wafer_count: i64,
    pub description: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouteInput {
    pub name: String,
    pub substrate_size_id: String,
    /// Семейство прибора; пустая строка — взять по умолчанию из подложки.
    pub device_kind: String,
    pub wafer_count: i64,
    pub description: String,
    pub operation_ids: Vec<i64>,
}

impl RouteInput {
    pub fn validate(&self) -> Result<(), TechError> {
        if self.name.trim().is_empty() {
            return Err(TechError::Validation(
                "Имя маршрута не должно быть пустым".into(),
            ));
        }
        if self.wafer_count <= 0 {
            return Err(TechError::Validation(
                "Число пластин в партии должно быть > 0".into(),
            ));
        }
        if self.operation_ids.is_empty() {
            return Err(TechError::Validation(
                "Маршрут должен содержать хотя бы одну технологическую операцию".into(),
            ));
        }
        if !self.device_kind.trim().is_empty()
            && tspice_domain::domain::DeviceKind::from_str_id(self.device_kind.trim()).is_none()
        {
            return Err(TechError::Validation(format!(
                "Неизвестное семейство прибора: {}",
                self.device_kind
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouteStep {
    pub position: i64,
    pub operation: Operation,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    pub id: i64,
    pub lot: String,
    pub route_id: i64,
    pub route_name: String,
    pub diameter_mm: f64,
    pub wafer_count: i64,
    pub substrate: String,
    pub status: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchInput {
    pub lot: String,
    pub route_id: i64,
    pub wafer_count: i64,
    pub substrate: String,
}

impl BatchInput {
    pub fn validate(&self) -> Result<(), TechError> {
        if self.lot.trim().is_empty() {
            return Err(TechError::Validation(
                "Номер партии (lot) не должен быть пустым".into(),
            ));
        }
        if self.wafer_count <= 0 {
            return Err(TechError::Validation(
                "Число пластин в партии должно быть > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub id: i64,
    pub name: String,
    pub batch_id: i64,
    pub route_id: i64,
    /// queued | running | success | failed
    pub status: String,
    pub jenkins_url: String,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JobLog {
    pub id: i64,
    pub job_id: i64,
    pub ts: i64,
    pub level: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Artifact {
    pub id: i64,
    pub job_id: i64,
    /// verilog_a | spice
    pub kind: String,
    pub filename: String,
    pub path: String,
    pub content: String,
    pub created_at: i64,
}

pub fn now_ts() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
