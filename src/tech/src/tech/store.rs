//! SQLite-хранилище технологического контура: операции, маршруты, партии,
//! джобы, логи и артефакты.

use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};

use super::layers::{PdkLayer, PdkLayerInput};
use super::materials::{Material, MaterialInput};
use super::model::{
    now_ts, Artifact, Batch, BatchInput, Job, JobLog, Operation, OperationInput, Route, RouteInput,
    RouteStep, SubstratePreset, SubstratePresetInput, TechError,
};
use super::presets::{default_operations, extra_device_routes, process_recipes};

macro_rules! material_fields {
    ($prefix:literal) => {
        concat!(
            $prefix,
            "id, ",
            $prefix,
            "slug, ",
            $prefix,
            "name, ",
            $prefix,
            "kind, ",
            $prefix,
            "bandgap_ev, ",
            $prefix,
            "epsilon_r, ",
            $prefix,
            "electron_mobility_cm2_vs, ",
            $prefix,
            "hole_mobility_cm2_vs, ",
            $prefix,
            "thermal_conductivity_w_mk, ",
            $prefix,
            "cte_ppm_k, ",
            $prefix,
            "notes, ",
            $prefix,
            "created_at, ",
            $prefix,
            "updated_at"
        )
    };
}

const OP_COLUMNS: &str = concat!(
    "o.id, o.name, o.category, o.kind, o.temperature_c, o.duration_min, o.dose_cm2, ",
    "o.energy_kev, o.notes, o.created_at, o.updated_at, o.material_id, ",
    material_fields!("m.")
);
const OP_FROM: &str = "operations o LEFT JOIN materials m ON m.id = o.material_id";

fn material_from_row(row: &rusqlite::Row<'_>, off: usize) -> rusqlite::Result<Material> {
    Ok(Material {
        id: row.get(off)?,
        slug: row.get(off + 1)?,
        name: row.get(off + 2)?,
        kind: row.get(off + 3)?,
        bandgap_ev: row.get(off + 4)?,
        epsilon_r: row.get(off + 5)?,
        electron_mobility_cm2_vs: row.get(off + 6)?,
        hole_mobility_cm2_vs: row.get(off + 7)?,
        thermal_conductivity_w_mk: row.get(off + 8)?,
        cte_ppm_k: row.get(off + 9)?,
        notes: row.get(off + 10)?,
        created_at: row.get(off + 11)?,
        updated_at: row.get(off + 12)?,
    })
}

fn map_preset_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SubstratePreset> {
    Ok(SubstratePreset {
        id: row.get(0)?,
        label: row.get(1)?,
        diameter_mm: row.get(2)?,
        wafer_count: row.get(3)?,
        device_kind: row.get(4)?,
        tech_node: row.get(5)?,
        material_slug: row.get(6)?,
        is_silicon: row.get::<_, i64>(7)? != 0,
        created_at: row.get(8)?,
        updated_at: row.get(9)?,
    })
}

const PRESET_COLUMNS: &str = "id, label, diameter_mm, wafer_count, device_kind, tech_node, material_slug, is_silicon, created_at, updated_at";

fn map_layer_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<PdkLayer> {
    Ok(PdkLayer {
        id: row.get(0)?,
        name: row.get(1)?,
        purpose: row.get(2)?,
        gds: row.get(3)?,
        datatype: row.get(4)?,
        color: row.get(5)?,
        thickness_nm: row.get(6)?,
        eps: row.get(7)?,
        sheet_ohm: row.get(8)?,
        cap_ff_um: row.get(9)?,
        created_at: row.get(10)?,
        updated_at: row.get(11)?,
    })
}

const LAYER_COLUMNS: &str = "id, name, purpose, gds, datatype, color, thickness_nm, eps, sheet_ohm, cap_ff_um, created_at, updated_at";

fn map_operation_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Operation> {
    map_operation_row_offset(row, 0)
}

fn map_operation_row_offset(row: &rusqlite::Row<'_>, off: usize) -> rusqlite::Result<Operation> {
    let material_id: Option<i64> = row.get(off + 11)?;
    let mat_id: Option<i64> = row.get(off + 12)?;
    let material = match mat_id {
        Some(_) => Some(material_from_row(row, off + 12)?),
        None => None,
    };
    Ok(Operation {
        id: row.get(off)?,
        name: row.get(off + 1)?,
        category: row.get(off + 2)?,
        kind: row.get(off + 3)?,
        temperature_c: row.get(off + 4)?,
        duration_min: row.get(off + 5)?,
        dose_cm2: row.get(off + 6)?,
        energy_kev: row.get(off + 7)?,
        notes: row.get(off + 8)?,
        created_at: row.get(off + 9)?,
        updated_at: row.get(off + 10)?,
        material_id,
        material,
    })
}

fn resolve_device_kind(input: &RouteInput, fallback: &str) -> String {
    let kind = input.device_kind.trim();
    if kind.is_empty() {
        fallback.to_string()
    } else {
        kind.to_string()
    }
}

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS operations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL DEFAULT 'wafer_prep',
    kind TEXT NOT NULL,
    temperature_c REAL NOT NULL DEFAULT 25.0,
    duration_min REAL NOT NULL DEFAULT 10.0,
    dose_cm2 REAL NOT NULL DEFAULT 0.0,
    energy_kev REAL NOT NULL DEFAULT 0.0,
    notes TEXT NOT NULL DEFAULT '',
    material_id INTEGER REFERENCES materials(id) ON DELETE SET NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS materials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'semiconductor',
    bandgap_ev REAL NOT NULL DEFAULT 1.12,
    epsilon_r REAL NOT NULL DEFAULT 11.7,
    electron_mobility_cm2_vs REAL NOT NULL DEFAULT 1400.0,
    hole_mobility_cm2_vs REAL NOT NULL DEFAULT 450.0,
    thermal_conductivity_w_mk REAL NOT NULL DEFAULT 148.0,
    cte_ppm_k REAL NOT NULL DEFAULT 2.6,
    notes TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS material_calibrations (
    material_slug TEXT NOT NULL REFERENCES materials(slug) ON DELETE CASCADE,
    property_key TEXT NOT NULL,
    value REAL NOT NULL,
    uncertainty REAL,
    units TEXT NOT NULL,
    method TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (material_slug, property_key)
);
CREATE TABLE IF NOT EXISTS substrate_presets (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    diameter_mm REAL NOT NULL,
    wafer_count INTEGER NOT NULL,
    device_kind TEXT NOT NULL,
    tech_node TEXT NOT NULL,
    material_slug TEXT NOT NULL,
    is_silicon INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS pdk_layers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    purpose TEXT NOT NULL DEFAULT 'drawing',
    gds INTEGER NOT NULL DEFAULT 0,
    datatype INTEGER NOT NULL DEFAULT 0,
    color TEXT NOT NULL DEFAULT 'white',
    thickness_nm REAL NOT NULL DEFAULT 0.0,
    eps REAL NOT NULL DEFAULT 1.0,
    sheet_ohm REAL NOT NULL DEFAULT 0.0,
    cap_ff_um REAL NOT NULL DEFAULT 0.0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE(name, purpose)
);
CREATE TABLE IF NOT EXISTS routes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    substrate_size_id TEXT NOT NULL,
    diameter_mm REAL NOT NULL,
    device_kind TEXT NOT NULL,
    wafer_count INTEGER NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS route_steps (
    route_id INTEGER NOT NULL REFERENCES routes(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    operation_id INTEGER NOT NULL REFERENCES operations(id) ON DELETE RESTRICT,
    PRIMARY KEY (route_id, position)
);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lot TEXT NOT NULL UNIQUE,
    route_id INTEGER NOT NULL REFERENCES routes(id) ON DELETE CASCADE,
    diameter_mm REAL NOT NULL,
    wafer_count INTEGER NOT NULL,
    substrate TEXT NOT NULL DEFAULT 'Si (100)',
    status TEXT NOT NULL DEFAULT 'planned',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    batch_id INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    route_id INTEGER NOT NULL REFERENCES routes(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued',
    jenkins_url TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER
);
CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    ts INTEGER NOT NULL,
    level TEXT NOT NULL DEFAULT 'INFO',
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS defect_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL,
    device_kind TEXT NOT NULL DEFAULT '',
    material TEXT NOT NULL,
    process_temperature_k REAL NOT NULL,
    killer_defect_density_cm2 REAL NOT NULL,
    yield_poisson REAL NOT NULL,
    yield_murphy REAL NOT NULL,
    yield_seeds REAL NOT NULL,
    yield_negative_binomial REAL NOT NULL,
    yield_defect_limited REAL NOT NULL,
    params_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_defect_reports_created ON defect_reports(created_at);
CREATE TABLE IF NOT EXISTS test_cell_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL,
    cell_id TEXT NOT NULL,
    cell_label TEXT NOT NULL,
    passed INTEGER NOT NULL,
    formed INTEGER NOT NULL,
    window_ratio REAL NOT NULL,
    endurance_to_failure INTEGER NOT NULL,
    retention_drift REAL NOT NULL,
    ber_with_bch REAL NOT NULL,
    config_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_test_cell_runs_created ON test_cell_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_job_logs_job ON job_logs(job_id, id);
CREATE INDEX IF NOT EXISTS idx_artifacts_job ON artifacts(job_id, id);
"#;

pub struct TechStore {
    conn: Connection,
    path: PathBuf,
}

/// Строка сохранённого отчёта по дефектам (`defect_reports`).
#[derive(Debug, Clone, PartialEq)]
pub struct DefectReportRow {
    pub id: i64,
    pub created_at: i64,
    pub device_kind: String,
    pub material: String,
    pub process_temperature_k: f64,
    pub killer_defect_density_cm2: f64,
    pub yield_poisson: f64,
    pub yield_murphy: f64,
    pub yield_seeds: f64,
    pub yield_negative_binomial: f64,
    pub yield_defect_limited: f64,
    pub params_json: String,
    pub report_json: String,
}

/// Строка прогона радифизических испытаний (`test_cell_runs`).
#[derive(Debug, Clone, PartialEq)]
pub struct TestCellRunRow {
    pub id: i64,
    pub created_at: i64,
    pub cell_id: String,
    pub cell_label: String,
    pub passed: bool,
    pub formed: bool,
    pub window_ratio: f64,
    pub endurance_to_failure: i64,
    pub retention_drift: f64,
    pub ber_with_bch: f64,
    pub report_json: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MaterialCalibration {
    pub material_slug: String,
    pub property_key: String,
    pub value: f64,
    pub uncertainty: Option<f64>,
    pub units: String,
    pub method: String,
    pub source: String,
    pub updated_at: i64,
}

pub trait MaterialCalibrationProvider {
    fn calculate(
        &self,
        material_slug: &str,
        structure_input: &str,
    ) -> Result<Vec<MaterialCalibration>, TechError>;
}

impl TechStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, TechError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&path)?;
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;")?;
        let store = Self { conn, path };
        store.init_schema()?;
        store.seed_defaults()?;
        Ok(store)
    }

    pub fn in_memory() -> Result<Self, TechError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        let store = Self {
            conn,
            path: PathBuf::from(":memory:"),
        };
        store.init_schema()?;
        store.seed_defaults()?;
        Ok(store)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn init_schema(&self) -> Result<(), TechError> {
        self.conn.execute_batch(SCHEMA)?;
        self.conn
            .execute_batch(include_str!("../../../sql/materials_seed.sql"))?;
        self.conn
            .execute_batch(include_str!("../../../sql/pdk_layers_seed.sql"))?;
        self.conn
            .execute_batch(include_str!("../../../sql/substrate_presets_seed.sql"))?;
        self.ensure_column(
            "operations",
            "category",
            "category TEXT NOT NULL DEFAULT 'wafer_prep'",
        )?;
        self.ensure_column(
            "operations",
            "material_id",
            "material_id INTEGER REFERENCES materials(id) ON DELETE SET NULL",
        )?;
        Ok(())
    }

    fn ensure_column(&self, table: &str, column: &str, ddl: &str) -> Result<(), TechError> {
        let mut stmt = self.conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let mut columns = Vec::new();
        {
            let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
            for row in rows {
                columns.push(row?);
            }
        }
        if !columns.iter().any(|c| c == column) {
            self.conn
                .execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {ddl}"))?;
        }
        Ok(())
    }

    fn seed_defaults(&self) -> Result<(), TechError> {
        let existing: Vec<String> = self
            .list_operations()?
            .into_iter()
            .map(|o| o.name)
            .collect();
        for op in default_operations() {
            if existing.iter().any(|name| name == op.name) {
                continue;
            }
            self.insert_operation_raw(&OperationInput {
                name: op.name.to_string(),
                category: op.category.to_string(),
                kind: op.kind.to_string(),
                temperature_c: op.temperature_c,
                duration_min: op.duration_min,
                dose_cm2: op.dose_cm2,
                energy_kev: op.energy_kev,
                notes: op.notes.to_string(),
                material_id: None,
            })?;
        }

        let route_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM routes", [], |r| r.get(0))?;
        if route_count == 0 {
            let all_ops: Vec<i64> = self.list_operations()?.into_iter().map(|o| o.id).collect();
            for preset in self
                .list_substrate_presets()?
                .into_iter()
                .filter(|p| p.is_silicon)
            {
                self.create_route(&RouteInput {
                    name: format!("Маршрут {}", preset.label),
                    substrate_size_id: preset.id.clone(),
                    device_kind: preset.device_kind.clone(),
                    wafer_count: preset.wafer_count,
                    description: format!(
                        "Кремниевая подложка {} мм: {} ({})",
                        preset.diameter_mm, preset.tech_node, preset.device_kind
                    ),
                    operation_ids: all_ops.clone(),
                })?;
            }
            // Дополнительные семейства приборов, не привязанные к типоразмеру подложки.
            for route in extra_device_routes() {
                self.create_route(&RouteInput {
                    name: route.name.to_string(),
                    substrate_size_id: route.substrate_size_id.to_string(),
                    device_kind: route.device_kind.to_string(),
                    wafer_count: route.wafer_count,
                    description: route.description.to_string(),
                    operation_ids: all_ops.clone(),
                })?;
            }
        }

        // Не кремниевые маршруты (SiC, GaN, GaAs, InP, Ge-on-Si, сапфир, стекло, алмаз)
        // и их операции с привязкой к материалам.
        for recipe in process_recipes() {
            if self.get_route_by_name(recipe.name)?.is_some() {
                continue;
            }
            let mut step_ids = Vec::with_capacity(recipe.steps.len());
            for step in recipe.steps {
                let material_id = if step.material_slug.is_empty() {
                    None
                } else {
                    self.get_material_by_slug(step.material_slug)?.map(|m| m.id)
                };
                let existing_op = self.get_operation_by_name(step.name)?;
                let op_id = match existing_op {
                    Some(op) => {
                        if op.material_id.is_none() && material_id.is_some() {
                            let mut input = OperationInput {
                                name: op.name.clone(),
                                category: op.category.clone(),
                                kind: op.kind.clone(),
                                temperature_c: op.temperature_c,
                                duration_min: op.duration_min,
                                dose_cm2: op.dose_cm2,
                                energy_kev: op.energy_kev,
                                notes: op.notes.clone(),
                                material_id: None,
                            };
                            input.material_id = material_id;
                            self.update_operation(op.id, &input)?;
                        }
                        op.id
                    }
                    None => {
                        self.insert_operation_raw(&OperationInput {
                            name: step.name.to_string(),
                            category: step.category.to_string(),
                            kind: step.kind.to_string(),
                            temperature_c: step.temperature_c,
                            duration_min: step.duration_min,
                            dose_cm2: step.dose_cm2,
                            energy_kev: step.energy_kev,
                            notes: step.notes.to_string(),
                            material_id,
                        })?
                        .id
                    }
                };
                step_ids.push(op_id);
            }
            self.create_route(&RouteInput {
                name: recipe.name.to_string(),
                substrate_size_id: recipe.substrate_size_id.to_string(),
                device_kind: recipe.device_kind.to_string(),
                wafer_count: recipe.wafer_count,
                description: recipe.description.to_string(),
                operation_ids: step_ids,
            })?;
        }
        Ok(())
    }

    /// Графовая модель в памяти, синхронизированная с текущим состоянием БД.
    pub fn graph(&self) -> Result<super::graph::TechGraph, TechError> {
        super::graph::TechGraph::from_store(self)
    }

    // ------------------------------------------------------------------
    // Материалы (CRUD)
    // ------------------------------------------------------------------

    fn map_material(row: &rusqlite::Row<'_>) -> rusqlite::Result<Material> {
        material_from_row(row, 0)
    }

    pub fn list_materials(&self) -> Result<Vec<Material>, TechError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {} FROM materials ORDER BY id",
            material_fields!("")
        ))?;
        let rows = stmt.query_map([], Self::map_material)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn get_material(&self, id: i64) -> Result<Option<Material>, TechError> {
        self.conn
            .query_row(
                &format!(
                    "SELECT {} FROM materials WHERE id = ?1",
                    material_fields!("")
                ),
                params![id],
                Self::map_material,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn get_material_by_slug(&self, slug: &str) -> Result<Option<Material>, TechError> {
        self.conn
            .query_row(
                &format!(
                    "SELECT {} FROM materials WHERE slug = ?1",
                    material_fields!("")
                ),
                params![slug],
                Self::map_material,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn create_material(&self, input: &MaterialInput) -> Result<Material, TechError> {
        input.validate()?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO materials (slug, name, kind, bandgap_ev, epsilon_r, electron_mobility_cm2_vs, hole_mobility_cm2_vs, thermal_conductivity_w_mk, cte_ppm_k, notes, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?11)",
            params![
                input.slug.trim(),
                input.name.trim(),
                input.kind,
                input.bandgap_ev,
                input.epsilon_r,
                input.electron_mobility_cm2_vs,
                input.hole_mobility_cm2_vs,
                input.thermal_conductivity_w_mk,
                input.cte_ppm_k,
                input.notes,
                ts
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.get_material(id)?
            .ok_or_else(|| TechError::Database("материал не найден после вставки".into()))
    }

    pub fn update_material(&self, id: i64, input: &MaterialInput) -> Result<Material, TechError> {
        input.validate()?;
        let changed = self.conn.execute(
            "UPDATE materials SET slug=?1, name=?2, kind=?3, bandgap_ev=?4, epsilon_r=?5, electron_mobility_cm2_vs=?6, hole_mobility_cm2_vs=?7, thermal_conductivity_w_mk=?8, cte_ppm_k=?9, notes=?10, updated_at=?11 WHERE id=?12",
            params![
                input.slug.trim(),
                input.name.trim(),
                input.kind,
                input.bandgap_ev,
                input.epsilon_r,
                input.electron_mobility_cm2_vs,
                input.hole_mobility_cm2_vs,
                input.thermal_conductivity_w_mk,
                input.cte_ppm_k,
                input.notes,
                now_ts(),
                id
            ],
        )?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Материал #{id} не найден")));
        }
        self.get_material(id)?
            .ok_or_else(|| TechError::Database("материал не найден после обновления".into()))
    }

    pub fn delete_material(&self, id: i64) -> Result<(), TechError> {
        let changed = self
            .conn
            .execute("DELETE FROM materials WHERE id = ?1", params![id])?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Материал #{id} не найден")));
        }
        Ok(())
    }

    pub fn save_material_calibration(
        &self,
        calibration: &MaterialCalibration,
    ) -> Result<(), TechError> {
        let fields = [
            calibration.material_slug.trim(),
            calibration.property_key.trim(),
            calibration.units.trim(),
            calibration.method.trim(),
            calibration.source.trim(),
        ];
        if fields.iter().any(|field| field.is_empty())
            || !calibration.value.is_finite()
            || calibration
                .uncertainty
                .is_some_and(|uncertainty| !uncertainty.is_finite() || uncertainty < 0.0)
        {
            return Err(TechError::Validation(
                "Некорректная калибровка материала".into(),
            ));
        }
        self.conn.execute(
            "INSERT INTO material_calibrations
             (material_slug, property_key, value, uncertainty, units, method, source, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(material_slug, property_key) DO UPDATE SET
               value=excluded.value, uncertainty=excluded.uncertainty,
               units=excluded.units, method=excluded.method,
               source=excluded.source, updated_at=excluded.updated_at",
            params![
                fields[0],
                fields[1],
                calibration.value,
                calibration.uncertainty,
                fields[2],
                fields[3],
                fields[4],
                now_ts()
            ],
        )?;
        Ok(())
    }

    pub fn list_material_calibrations(
        &self,
        material_slug: &str,
    ) -> Result<Vec<MaterialCalibration>, TechError> {
        let mut statement = self.conn.prepare(
            "SELECT material_slug, property_key, value, uncertainty, units, method, source, updated_at
             FROM material_calibrations WHERE material_slug = ?1 ORDER BY property_key",
        )?;
        let rows = statement.query_map(params![material_slug], |row| {
            Ok(MaterialCalibration {
                material_slug: row.get(0)?,
                property_key: row.get(1)?,
                value: row.get(2)?,
                uncertainty: row.get(3)?,
                units: row.get(4)?,
                method: row.get(5)?,
                source: row.get(6)?,
                updated_at: row.get(7)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn calibrate_material(
        &self,
        provider: &impl MaterialCalibrationProvider,
        material_slug: &str,
        structure_input: &str,
    ) -> Result<Vec<MaterialCalibration>, TechError> {
        if self.get_material_by_slug(material_slug)?.is_none() {
            return Err(TechError::Validation(format!(
                "Материал '{material_slug}' не найден"
            )));
        }
        let calibrations = provider.calculate(material_slug, structure_input)?;
        for calibration in &calibrations {
            if calibration.material_slug.trim() != material_slug {
                return Err(TechError::Validation(
                    "Провайдер вернул калибровку для другого материала".into(),
                ));
            }
        }
        for calibration in &calibrations {
            self.save_material_calibration(calibration)?;
        }
        Ok(calibrations)
    }

    // ------------------------------------------------------------------
    // Пресеты подложек (CRUD)
    // ------------------------------------------------------------------

    pub fn list_substrate_presets(&self) -> Result<Vec<SubstratePreset>, TechError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {PRESET_COLUMNS} FROM substrate_presets ORDER BY rowid"
        ))?;
        let rows = stmt.query_map([], map_preset_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn get_substrate_preset(&self, id: &str) -> Result<Option<SubstratePreset>, TechError> {
        self.conn
            .query_row(
                &format!("SELECT {PRESET_COLUMNS} FROM substrate_presets WHERE id = ?1"),
                params![id],
                map_preset_row,
            )
            .optional()
            .map_err(TechError::from)
    }

    fn validate_preset_input(&self, input: &SubstratePresetInput) -> Result<(), TechError> {
        input.validate()?;
        if self
            .get_material_by_slug(input.material_slug.trim())?
            .is_none()
        {
            return Err(TechError::Validation(format!(
                "Материал подложки '{}' не найден",
                input.material_slug
            )));
        }
        Ok(())
    }

    pub fn create_substrate_preset(
        &self,
        input: &SubstratePresetInput,
    ) -> Result<SubstratePreset, TechError> {
        self.validate_preset_input(input)?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO substrate_presets (id, label, diameter_mm, wafer_count, device_kind, tech_node, material_slug, is_silicon, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)",
            params![
                input.id.trim(),
                input.label.trim(),
                input.diameter_mm,
                input.wafer_count,
                input.device_kind.trim(),
                input.tech_node.trim(),
                input.material_slug.trim(),
                if input.is_silicon { 1 } else { 0 },
                ts
            ],
        )?;
        self.get_substrate_preset(input.id.trim())?
            .ok_or_else(|| TechError::Database("пресет подложки не найден после вставки".into()))
    }

    pub fn update_substrate_preset(
        &self,
        id: &str,
        input: &SubstratePresetInput,
    ) -> Result<SubstratePreset, TechError> {
        self.validate_preset_input(input)?;
        if input.id.trim() != id && self.get_substrate_preset(input.id.trim())?.is_some() {
            return Err(TechError::Validation(format!(
                "Пресет с ID '{}' уже существует",
                input.id.trim()
            )));
        }
        let changed = self.conn.execute(
            "UPDATE substrate_presets SET id=?1, label=?2, diameter_mm=?3, wafer_count=?4, device_kind=?5, tech_node=?6, material_slug=?7, is_silicon=?8, updated_at=?9 WHERE id=?10",
            params![
                input.id.trim(),
                input.label.trim(),
                input.diameter_mm,
                input.wafer_count,
                input.device_kind.trim(),
                input.tech_node.trim(),
                input.material_slug.trim(),
                if input.is_silicon { 1 } else { 0 },
                now_ts(),
                id
            ],
        )?;
        if changed == 0 {
            return Err(TechError::Validation(format!(
                "Пресет подложки '{id}' не найден"
            )));
        }
        self.get_substrate_preset(input.id.trim())?
            .ok_or_else(|| TechError::Database("пресет подложки не найден после обновления".into()))
    }

    pub fn delete_substrate_preset(&self, id: &str) -> Result<(), TechError> {
        let changed = self
            .conn
            .execute("DELETE FROM substrate_presets WHERE id = ?1", params![id])?;
        if changed == 0 {
            return Err(TechError::Validation(format!(
                "Пресет подложки '{id}' не найден"
            )));
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Слои PDK (CRUD)
    // ------------------------------------------------------------------

    pub fn list_pdk_layers(&self) -> Result<Vec<PdkLayer>, TechError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {LAYER_COLUMNS} FROM pdk_layers ORDER BY id"
        ))?;
        let rows = stmt.query_map([], map_layer_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn get_pdk_layer(&self, id: i64) -> Result<Option<PdkLayer>, TechError> {
        self.conn
            .query_row(
                &format!("SELECT {LAYER_COLUMNS} FROM pdk_layers WHERE id = ?1"),
                params![id],
                map_layer_row,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn create_pdk_layer(&self, input: &PdkLayerInput) -> Result<PdkLayer, TechError> {
        input.validate()?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO pdk_layers (name, purpose, gds, datatype, color, thickness_nm, eps, sheet_ohm, cap_ff_um, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?10)",
            params![
                input.name.trim(),
                input.purpose.trim(),
                input.gds,
                input.datatype,
                input.color.trim(),
                input.thickness_nm,
                input.eps,
                input.sheet_ohm,
                input.cap_ff_um,
                ts
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.get_pdk_layer(id)?
            .ok_or_else(|| TechError::Database("слой PDK не найден после вставки".into()))
    }

    pub fn update_pdk_layer(&self, id: i64, input: &PdkLayerInput) -> Result<PdkLayer, TechError> {
        input.validate()?;
        let changed = self.conn.execute(
            "UPDATE pdk_layers SET name=?1, purpose=?2, gds=?3, datatype=?4, color=?5, thickness_nm=?6, eps=?7, sheet_ohm=?8, cap_ff_um=?9, updated_at=?10 WHERE id=?11",
            params![
                input.name.trim(),
                input.purpose.trim(),
                input.gds,
                input.datatype,
                input.color.trim(),
                input.thickness_nm,
                input.eps,
                input.sheet_ohm,
                input.cap_ff_um,
                now_ts(),
                id
            ],
        )?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Слой PDK #{id} не найден")));
        }
        self.get_pdk_layer(id)?
            .ok_or_else(|| TechError::Database("слой PDK не найден после обновления".into()))
    }

    pub fn delete_pdk_layer(&self, id: i64) -> Result<(), TechError> {
        let changed = self
            .conn
            .execute("DELETE FROM pdk_layers WHERE id = ?1", params![id])?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Слой PDK #{id} не найден")));
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Операции (CRUD)
    // ------------------------------------------------------------------

    pub fn list_operations(&self) -> Result<Vec<Operation>, TechError> {
        let mut stmt = self
            .conn
            .prepare(&format!("SELECT {OP_COLUMNS} FROM {OP_FROM} ORDER BY o.id"))?;
        let rows = stmt.query_map([], map_operation_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn get_operation(&self, id: i64) -> Result<Option<Operation>, TechError> {
        self.conn
            .query_row(
                &format!("SELECT {OP_COLUMNS} FROM {OP_FROM} WHERE o.id = ?1"),
                params![id],
                map_operation_row,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn get_operation_by_name(&self, name: &str) -> Result<Option<Operation>, TechError> {
        self.conn
            .query_row(
                &format!("SELECT {OP_COLUMNS} FROM {OP_FROM} WHERE o.name = ?1"),
                params![name],
                map_operation_row,
            )
            .optional()
            .map_err(TechError::from)
    }

    fn validate_material_ref(&self, input: &OperationInput) -> Result<(), TechError> {
        input.validate()?;
        if let Some(mid) = input.material_id {
            if self.get_material(mid)?.is_none() {
                return Err(TechError::Validation(format!("Материал #{mid} не найден")));
            }
        }
        Ok(())
    }

    fn insert_operation_raw(&self, input: &OperationInput) -> Result<Operation, TechError> {
        self.validate_material_ref(input)?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO operations (name, category, kind, temperature_c, duration_min, dose_cm2, energy_kev, notes, material_id, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?10)",
            params![
                input.name.trim(),
                input.category,
                input.kind,
                input.temperature_c,
                input.duration_min,
                input.dose_cm2,
                input.energy_kev,
                input.notes,
                input.material_id,
                ts
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.get_operation(id)?
            .ok_or_else(|| TechError::Database("операция не найдена после вставки".into()))
    }

    pub fn create_operation(&self, input: &OperationInput) -> Result<Operation, TechError> {
        self.insert_operation_raw(input)
    }

    pub fn update_operation(
        &self,
        id: i64,
        input: &OperationInput,
    ) -> Result<Operation, TechError> {
        self.validate_material_ref(input)?;
        let changed = self.conn.execute(
            "UPDATE operations SET name=?1, category=?2, kind=?3, temperature_c=?4, duration_min=?5, dose_cm2=?6, energy_kev=?7, notes=?8, material_id=?9, updated_at=?10 WHERE id=?11",
            params![
                input.name.trim(),
                input.category,
                input.kind,
                input.temperature_c,
                input.duration_min,
                input.dose_cm2,
                input.energy_kev,
                input.notes,
                input.material_id,
                now_ts(),
                id
            ],
        )?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Операция #{id} не найдена")));
        }
        self.get_operation(id)?
            .ok_or_else(|| TechError::Database("операция не найдена после обновления".into()))
    }

    pub fn delete_operation(&self, id: i64) -> Result<(), TechError> {
        let in_use: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM route_steps WHERE operation_id = ?1",
            params![id],
            |r| r.get(0),
        )?;
        if in_use > 0 {
            return Err(TechError::Validation(format!(
                "Операция #{id} входит в {in_use} шагов маршрутов — сначала удалите её из маршрутов"
            )));
        }
        let changed = self
            .conn
            .execute("DELETE FROM operations WHERE id = ?1", params![id])?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Операция #{id} не найдена")));
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Маршруты (CRUD)
    // ------------------------------------------------------------------

    fn map_route(row: &rusqlite::Row<'_>) -> rusqlite::Result<Route> {
        Ok(Route {
            id: row.get(0)?,
            name: row.get(1)?,
            substrate_size_id: row.get(2)?,
            diameter_mm: row.get(3)?,
            device_kind: row.get(4)?,
            wafer_count: row.get(5)?,
            description: row.get(6)?,
            created_at: row.get(7)?,
            updated_at: row.get(8)?,
        })
    }

    pub fn list_routes(&self) -> Result<Vec<Route>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, substrate_size_id, diameter_mm, device_kind, wafer_count, description, created_at, updated_at FROM routes ORDER BY diameter_mm, id",
        )?;
        let rows = stmt.query_map([], Self::map_route)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn get_route(&self, id: i64) -> Result<Option<Route>, TechError> {
        self.conn
            .query_row(
                "SELECT id, name, substrate_size_id, diameter_mm, device_kind, wafer_count, description, created_at, updated_at FROM routes WHERE id = ?1",
                params![id],
                Self::map_route,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn get_route_by_name(&self, name: &str) -> Result<Option<Route>, TechError> {
        self.conn
            .query_row(
                "SELECT id, name, substrate_size_id, diameter_mm, device_kind, wafer_count, description, created_at, updated_at FROM routes WHERE name = ?1",
                params![name],
                Self::map_route,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn route_steps(&self, route_id: i64) -> Result<Vec<RouteStep>, TechError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT s.position, {OP_COLUMNS}
             FROM route_steps s JOIN operations o ON o.id = s.operation_id
             LEFT JOIN materials m ON m.id = o.material_id
             WHERE s.route_id = ?1 ORDER BY s.position"
        ))?;
        let rows = stmt.query_map(params![route_id], |row| {
            Ok(RouteStep {
                position: row.get(0)?,
                operation: map_operation_row_offset(row, 1)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    fn replace_route_steps(
        tx: &rusqlite::Transaction<'_>,
        route_id: i64,
        operation_ids: &[i64],
    ) -> Result<(), TechError> {
        tx.execute(
            "DELETE FROM route_steps WHERE route_id = ?1",
            params![route_id],
        )?;
        for (pos, op_id) in operation_ids.iter().enumerate() {
            let exists: Option<i64> = tx
                .query_row(
                    "SELECT id FROM operations WHERE id = ?1",
                    params![op_id],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Err(TechError::Validation(format!(
                    "Операция #{op_id} не найдена в БД"
                )));
            }
            tx.execute(
                "INSERT INTO route_steps (route_id, position, operation_id) VALUES (?1, ?2, ?3)",
                params![route_id, pos as i64, op_id],
            )?;
        }
        Ok(())
    }

    fn resolve_route_input(
        &self,
        input: &RouteInput,
    ) -> Result<(SubstratePreset, String), TechError> {
        input.validate()?;
        let preset = self
            .get_substrate_preset(&input.substrate_size_id)?
            .ok_or_else(|| {
                TechError::Validation(format!(
                    "Неизвестный типоразмер подложки: {}",
                    input.substrate_size_id
                ))
            })?;
        let device_kind = resolve_device_kind(input, &preset.device_kind);
        Ok((preset, device_kind))
    }

    pub fn create_route(&self, input: &RouteInput) -> Result<Route, TechError> {
        let (preset, device_kind) = self.resolve_route_input(input)?;
        let ts = now_ts();
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO routes (name, substrate_size_id, diameter_mm, device_kind, wafer_count, description, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
            params![
                input.name.trim(),
                preset.id.clone(),
                preset.diameter_mm,
                device_kind,
                input.wafer_count,
                input.description,
                ts
            ],
        )?;
        let id = tx.last_insert_rowid();
        Self::replace_route_steps(&tx, id, &input.operation_ids)?;
        tx.commit()?;
        self.get_route(id)?
            .ok_or_else(|| TechError::Database("маршрут не найден после вставки".into()))
    }

    pub fn update_route(&self, id: i64, input: &RouteInput) -> Result<Route, TechError> {
        let (preset, device_kind) = self.resolve_route_input(input)?;
        let tx = self.conn.unchecked_transaction()?;
        let changed = tx.execute(
            "UPDATE routes SET name=?1, substrate_size_id=?2, diameter_mm=?3, device_kind=?4, wafer_count=?5, description=?6, updated_at=?7 WHERE id=?8",
            params![
                input.name.trim(),
                preset.id.clone(),
                preset.diameter_mm,
                device_kind,
                input.wafer_count,
                input.description,
                now_ts(),
                id
            ],
        )?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Маршрут #{id} не найден")));
        }
        Self::replace_route_steps(&tx, id, &input.operation_ids)?;
        tx.commit()?;
        self.get_route(id)?
            .ok_or_else(|| TechError::Database("маршрут не найден после обновления".into()))
    }

    pub fn delete_route(&self, id: i64) -> Result<(), TechError> {
        let changed = self
            .conn
            .execute("DELETE FROM routes WHERE id = ?1", params![id])?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Маршрут #{id} не найден")));
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Партии (CRUD)
    // ------------------------------------------------------------------

    fn map_batch(row: &rusqlite::Row<'_>) -> rusqlite::Result<Batch> {
        Ok(Batch {
            id: row.get(0)?,
            lot: row.get(1)?,
            route_id: row.get(2)?,
            route_name: row.get(3)?,
            diameter_mm: row.get(4)?,
            wafer_count: row.get(5)?,
            substrate: row.get(6)?,
            status: row.get(7)?,
            created_at: row.get(8)?,
            updated_at: row.get(9)?,
        })
    }

    pub fn list_batches(&self) -> Result<Vec<Batch>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT b.id, b.lot, b.route_id, r.name, b.diameter_mm, b.wafer_count, b.substrate, b.status, b.created_at, b.updated_at
             FROM batches b JOIN routes r ON r.id = b.route_id ORDER BY b.id",
        )?;
        let rows = stmt.query_map([], Self::map_batch)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn get_batch(&self, id: i64) -> Result<Option<Batch>, TechError> {
        self.conn
            .query_row(
                "SELECT b.id, b.lot, b.route_id, r.name, b.diameter_mm, b.wafer_count, b.substrate, b.status, b.created_at, b.updated_at
                 FROM batches b JOIN routes r ON r.id = b.route_id WHERE b.id = ?1",
                params![id],
                Self::map_batch,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn create_batch(&self, input: &BatchInput) -> Result<Batch, TechError> {
        input.validate()?;
        let route = self.get_route(input.route_id)?.ok_or_else(|| {
            TechError::Validation(format!("Маршрут #{} не найден", input.route_id))
        })?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO batches (lot, route_id, diameter_mm, wafer_count, substrate, status, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 'planned', ?6, ?6)",
            params![
                input.lot.trim(),
                input.route_id,
                route.diameter_mm,
                input.wafer_count,
                input.substrate,
                ts
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.get_batch(id)?
            .ok_or_else(|| TechError::Database("партия не найдена после вставки".into()))
    }

    pub fn update_batch(&self, id: i64, input: &BatchInput) -> Result<Batch, TechError> {
        input.validate()?;
        let route = self.get_route(input.route_id)?.ok_or_else(|| {
            TechError::Validation(format!("Маршрут #{} не найден", input.route_id))
        })?;
        let changed = self.conn.execute(
            "UPDATE batches SET lot=?1, route_id=?2, diameter_mm=?3, wafer_count=?4, substrate=?5, updated_at=?6 WHERE id=?7",
            params![
                input.lot.trim(),
                input.route_id,
                route.diameter_mm,
                input.wafer_count,
                input.substrate,
                now_ts(),
                id
            ],
        )?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Партия #{id} не найдена")));
        }
        self.get_batch(id)?
            .ok_or_else(|| TechError::Database("партия не найдена после обновления".into()))
    }

    pub fn delete_batch(&self, id: i64) -> Result<(), TechError> {
        let changed = self
            .conn
            .execute("DELETE FROM batches WHERE id = ?1", params![id])?;
        if changed == 0 {
            return Err(TechError::Validation(format!("Партия #{id} не найдена")));
        }
        Ok(())
    }

    pub fn update_batch_status(&self, id: i64, status: &str) -> Result<(), TechError> {
        self.conn.execute(
            "UPDATE batches SET status = ?1, updated_at = ?2 WHERE id = ?3",
            params![status, now_ts(), id],
        )?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Джобы, логи, артефакты
    // ------------------------------------------------------------------

    fn map_job(row: &rusqlite::Row<'_>) -> rusqlite::Result<Job> {
        Ok(Job {
            id: row.get(0)?,
            name: row.get(1)?,
            batch_id: row.get(2)?,
            route_id: row.get(3)?,
            status: row.get(4)?,
            jenkins_url: row.get(5)?,
            created_at: row.get(6)?,
            started_at: row.get(7)?,
            finished_at: row.get(8)?,
        })
    }

    pub fn create_job(&self, batch_id: i64, name: &str) -> Result<Job, TechError> {
        let batch = self
            .get_batch(batch_id)?
            .ok_or_else(|| TechError::Validation(format!("Партия #{batch_id} не найдена")))?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO jobs (name, batch_id, route_id, status, jenkins_url, created_at) VALUES (?1, ?2, ?3, 'queued', '', ?4)",
            params![name.trim(), batch.id, batch.route_id, ts],
        )?;
        let id = self.conn.last_insert_rowid();
        self.get_job(id)?
            .ok_or_else(|| TechError::Database("джоба не найдена после вставки".into()))
    }

    pub fn get_job(&self, id: i64) -> Result<Option<Job>, TechError> {
        self.conn
            .query_row(
                "SELECT id, name, batch_id, route_id, status, jenkins_url, created_at, started_at, finished_at FROM jobs WHERE id = ?1",
                params![id],
                Self::map_job,
            )
            .optional()
            .map_err(TechError::from)
    }

    pub fn list_jobs(&self) -> Result<Vec<Job>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, batch_id, route_id, status, jenkins_url, created_at, started_at, finished_at FROM jobs ORDER BY id DESC",
        )?;
        let rows = stmt.query_map([], Self::map_job)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn mark_job_running(&self, id: i64, jenkins_url: &str) -> Result<(), TechError> {
        self.conn.execute(
            "UPDATE jobs SET status = 'running', started_at = ?1, jenkins_url = ?2 WHERE id = ?3",
            params![now_ts(), jenkins_url, id],
        )?;
        Ok(())
    }

    pub fn finish_job(&self, id: i64, status: &str) -> Result<(), TechError> {
        self.conn.execute(
            "UPDATE jobs SET status = ?1, finished_at = ?2 WHERE id = ?3",
            params![status, now_ts(), id],
        )?;
        Ok(())
    }

    pub fn update_job_status(&self, id: i64, status: &str) -> Result<(), TechError> {
        self.conn.execute(
            "UPDATE jobs SET status = ?1 WHERE id = ?2",
            params![status, id],
        )?;
        Ok(())
    }

    pub fn append_log(&self, job_id: i64, level: &str, message: &str) -> Result<(), TechError> {
        self.conn.execute(
            "INSERT INTO job_logs (job_id, ts, level, message) VALUES (?1, ?2, ?3, ?4)",
            params![job_id, now_ts(), level, message],
        )?;
        Ok(())
    }

    pub fn list_logs(&self, job_id: i64) -> Result<Vec<JobLog>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, job_id, ts, level, message FROM job_logs WHERE job_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map(params![job_id], |row| {
            Ok(JobLog {
                id: row.get(0)?,
                job_id: row.get(1)?,
                ts: row.get(2)?,
                level: row.get(3)?,
                message: row.get(4)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    pub fn add_artifact(
        &self,
        job_id: i64,
        kind: &str,
        filename: &str,
        path: &str,
        content: &str,
    ) -> Result<Artifact, TechError> {
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO artifacts (job_id, kind, filename, path, content, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![job_id, kind, filename, path, content, ts],
        )?;
        let id = self.conn.last_insert_rowid();
        Ok(Artifact {
            id,
            job_id,
            kind: kind.to_string(),
            filename: filename.to_string(),
            path: path.to_string(),
            content: content.to_string(),
            created_at: ts,
        })
    }

    pub fn list_artifacts(&self, job_id: i64) -> Result<Vec<Artifact>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, job_id, kind, filename, path, content, created_at FROM artifacts WHERE job_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map(params![job_id], |row| {
            Ok(Artifact {
                id: row.get(0)?,
                job_id: row.get(1)?,
                kind: row.get(2)?,
                filename: row.get(3)?,
                path: row.get(4)?,
                content: row.get(5)?,
                created_at: row.get(6)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(TechError::from)
    }

    /// Сохранить отчёт по дефектам в SQLite. Возвращает id записи.
    pub fn save_defect_report(
        &self,
        device_kind: &str,
        params_json: &serde_json::Value,
        report_json: &serde_json::Value,
    ) -> Result<i64, TechError> {
        let ts = now_ts();
        let report = DefectReportRow {
            id: 0,
            created_at: ts,
            device_kind: device_kind.to_string(),
            material: report_json
                .get("material")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            process_temperature_k: report_json
                .get("process_temperature_k")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            killer_defect_density_cm2: report_json
                .get("killer_defect_density_cm2")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            yield_poisson: report_json
                .get("yield_poisson")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            yield_murphy: report_json
                .get("yield_murphy")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            yield_seeds: report_json
                .get("yield_seeds")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            yield_negative_binomial: report_json
                .get("yield_negative_binomial")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            yield_defect_limited: report_json
                .get("yield_defect_limited")
                .and_then(|v| v.as_f64())
                .unwrap_or_default(),
            params_json: serde_json::to_string(params_json).unwrap_or_else(|_| "{}".into()),
            report_json: serde_json::to_string(report_json).unwrap_or_else(|_| "{}".into()),
        };
        self.conn.execute(
            "INSERT INTO defect_reports (created_at, device_kind, material, process_temperature_k, \
             killer_defect_density_cm2, yield_poisson, yield_murphy, yield_seeds, \
             yield_negative_binomial, yield_defect_limited, params_json, report_json) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                report.created_at,
                report.device_kind,
                report.material,
                report.process_temperature_k,
                report.killer_defect_density_cm2,
                report.yield_poisson,
                report.yield_murphy,
                report.yield_seeds,
                report.yield_negative_binomial,
                report.yield_defect_limited,
                report.params_json,
                report.report_json,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Последние сохранённые отчёты по дефектам.
    pub fn list_defect_reports(&self, limit: usize) -> Result<Vec<DefectReportRow>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, device_kind, material, process_temperature_k, \
             killer_defect_density_cm2, yield_poisson, yield_murphy, yield_seeds, \
             yield_negative_binomial, yield_defect_limited, params_json, report_json \
             FROM defect_reports ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(DefectReportRow {
                id: row.get(0)?,
                created_at: row.get(1)?,
                device_kind: row.get(2)?,
                material: row.get(3)?,
                process_temperature_k: row.get(4)?,
                killer_defect_density_cm2: row.get(5)?,
                yield_poisson: row.get(6)?,
                yield_murphy: row.get(7)?,
                yield_seeds: row.get(8)?,
                yield_negative_binomial: row.get(9)?,
                yield_defect_limited: row.get(10)?,
                params_json: row.get(11)?,
                report_json: row.get(12)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(TechError::from)
    }

    /// Удалить сохранённый отчёт по дефектам.
    pub fn delete_defect_report(&self, id: i64) -> Result<(), TechError> {
        self.conn
            .execute("DELETE FROM defect_reports WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Сохранить отчёт радифизических испытаний тестовой ячейки.
    pub fn save_test_cell_run(
        &self,
        config_json: &serde_json::Value,
        report_json: &serde_json::Value,
    ) -> Result<i64, TechError> {
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO test_cell_runs (created_at, cell_id, cell_label, passed, formed, \
             window_ratio, endurance_to_failure, retention_drift, ber_with_bch, \
             config_json, report_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                ts,
                report_json.get("cell_id").and_then(|v| v.as_str()).unwrap_or(""),
                report_json.get("cell_label").and_then(|v| v.as_str()).unwrap_or(""),
                report_json.get("passed").and_then(|v| v.as_bool()).unwrap_or(false) as i64,
                report_json.get("formed").and_then(|v| v.as_bool()).unwrap_or(false) as i64,
                report_json.get("window_ratio").and_then(|v| v.as_f64()).unwrap_or_default(),
                report_json.get("endurance_to_failure").and_then(|v| v.as_i64()).unwrap_or_default(),
                report_json.get("retention_drift").and_then(|v| v.as_f64()).unwrap_or_default(),
                report_json.get("ber_with_bch").and_then(|v| v.as_f64()).unwrap_or_default(),
                serde_json::to_string(config_json).unwrap_or_else(|_| "{}".into()),
                serde_json::to_string(report_json).unwrap_or_else(|_| "{}".into()),
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Последние прогоны радифизических испытаний.
    pub fn list_test_cell_runs(&self, limit: usize) -> Result<Vec<TestCellRunRow>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, cell_id, cell_label, passed, formed, window_ratio, \
             endurance_to_failure, retention_drift, ber_with_bch, report_json \
             FROM test_cell_runs ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(TestCellRunRow {
                id: row.get(0)?,
                created_at: row.get(1)?,
                cell_id: row.get(2)?,
                cell_label: row.get(3)?,
                passed: row.get::<_, i64>(4)? != 0,
                formed: row.get::<_, i64>(5)? != 0,
                window_ratio: row.get(6)?,
                endurance_to_failure: row.get(7)?,
                retention_drift: row.get(8)?,
                ber_with_bch: row.get(9)?,
                report_json: row.get(10)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(TechError::from)
    }
}

#[cfg(test)]
mod calibration_tests {
    use super::*;

    #[test]
    fn material_calibrations_are_upserted_and_retrievable() {
        let store = TechStore::in_memory().unwrap();
        let material_slug = store.list_materials().unwrap()[0].slug.clone();
        let calibration = MaterialCalibration {
            material_slug: material_slug.clone(),
            property_key: "vacancy_migration_barrier".into(),
            value: 0.82,
            uncertainty: Some(0.03),
            units: "eV".into(),
            method: "MACE".into(),
            source: "relaxed supercell run".into(),
            updated_at: 0,
        };
        store.save_material_calibration(&calibration).unwrap();
        let mut updated = calibration;
        updated.value = 0.79;
        store.save_material_calibration(&updated).unwrap();
        let rows = store.list_material_calibrations(&material_slug).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].value, 0.79);
        assert_eq!(rows[0].method, "MACE");
    }
}
