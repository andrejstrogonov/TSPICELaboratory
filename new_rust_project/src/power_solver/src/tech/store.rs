//! SQLite-хранилище технологического контура: операции, маршруты, партии,
//! джобы, логи и артефакты.

use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};

use super::model::{
    now_ts, Artifact, Batch, BatchInput, Job, JobLog, Operation, OperationInput, Route, RouteInput,
    RouteStep, TechError,
};
use super::presets::{default_operations, substrate_preset, substrate_presets};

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
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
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
CREATE INDEX IF NOT EXISTS idx_job_logs_job ON job_logs(job_id, id);
CREATE INDEX IF NOT EXISTS idx_artifacts_job ON artifacts(job_id, id);
"#;

pub struct TechStore {
    conn: Connection,
    path: PathBuf,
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
        self.ensure_column(
            "operations",
            "category",
            "category TEXT NOT NULL DEFAULT 'wafer_prep'",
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
            self.conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {ddl}"))?;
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
            })?;
        }

        let route_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM routes", [], |r| r.get(0))?;
        if route_count == 0 {
            let all_ops: Vec<i64> = self
                .list_operations()?
                .into_iter()
                .map(|o| o.id)
                .collect();
            for preset in substrate_presets() {
                self.create_route(&RouteInput {
                    name: format!("Маршрут {}", preset.label),
                    substrate_size_id: preset.id.to_string(),
                    wafer_count: preset.wafer_count,
                    description: format!(
                        "Кремниевая подложка {} мм: {} ({})",
                        preset.diameter_mm, preset.tech_node, preset.device_kind
                    ),
                    operation_ids: all_ops.clone(),
                })?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Операции (CRUD)
    // ------------------------------------------------------------------

    fn map_operation(row: &rusqlite::Row<'_>) -> rusqlite::Result<Operation> {
        Ok(Operation {
            id: row.get(0)?,
            name: row.get(1)?,
            category: row.get(2)?,
            kind: row.get(3)?,
            temperature_c: row.get(4)?,
            duration_min: row.get(5)?,
            dose_cm2: row.get(6)?,
            energy_kev: row.get(7)?,
            notes: row.get(8)?,
            created_at: row.get(9)?,
            updated_at: row.get(10)?,
        })
    }

    pub fn list_operations(&self) -> Result<Vec<Operation>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, category, kind, temperature_c, duration_min, dose_cm2, energy_kev, notes, created_at, updated_at FROM operations ORDER BY id",
        )?;
        let rows = stmt.query_map([], Self::map_operation)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_operation(&self, id: i64) -> Result<Option<Operation>, TechError> {
        self.conn
            .query_row(
                "SELECT id, name, category, kind, temperature_c, duration_min, dose_cm2, energy_kev, notes, created_at, updated_at FROM operations WHERE id = ?1",
                params![id],
                Self::map_operation,
            )
            .optional()
            .map_err(TechError::from)
    }

    fn insert_operation_raw(&self, input: &OperationInput) -> Result<Operation, TechError> {
        input.validate()?;
        let ts = now_ts();
        self.conn.execute(
            "INSERT INTO operations (name, category, kind, temperature_c, duration_min, dose_cm2, energy_kev, notes, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)",
            params![
                input.name.trim(),
                input.category,
                input.kind,
                input.temperature_c,
                input.duration_min,
                input.dose_cm2,
                input.energy_kev,
                input.notes,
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

    pub fn update_operation(&self, id: i64, input: &OperationInput) -> Result<Operation, TechError> {
        input.validate()?;
        let changed = self.conn.execute(
            "UPDATE operations SET name=?1, category=?2, kind=?3, temperature_c=?4, duration_min=?5, dose_cm2=?6, energy_kev=?7, notes=?8, updated_at=?9 WHERE id=?10",
            params![
                input.name.trim(),
                input.category,
                input.kind,
                input.temperature_c,
                input.duration_min,
                input.dose_cm2,
                input.energy_kev,
                input.notes,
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
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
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

    pub fn route_steps(&self, route_id: i64) -> Result<Vec<RouteStep>, TechError> {
        let mut stmt = self.conn.prepare(
            "SELECT s.position, o.id, o.name, o.category, o.kind, o.temperature_c, o.duration_min, o.dose_cm2, o.energy_kev, o.notes, o.created_at, o.updated_at
             FROM route_steps s JOIN operations o ON o.id = s.operation_id
             WHERE s.route_id = ?1 ORDER BY s.position",
        )?;
        let rows = stmt.query_map(params![route_id], |row| {
            Ok(RouteStep {
                position: row.get(0)?,
                operation: Operation {
                    id: row.get(1)?,
                    name: row.get(2)?,
                    category: row.get(3)?,
                    kind: row.get(4)?,
                    temperature_c: row.get(5)?,
                    duration_min: row.get(6)?,
                    dose_cm2: row.get(7)?,
                    energy_kev: row.get(8)?,
                    notes: row.get(9)?,
                    created_at: row.get(10)?,
                    updated_at: row.get(11)?,
                },
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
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

    pub fn create_route(&self, input: &RouteInput) -> Result<Route, TechError> {
        input.validate()?;
        let preset = substrate_preset(&input.substrate_size_id).ok_or_else(|| {
            TechError::Validation(format!(
                "Неизвестный типоразмер подложки: {}",
                input.substrate_size_id
            ))
        })?;
        let ts = now_ts();
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO routes (name, substrate_size_id, diameter_mm, device_kind, wafer_count, description, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
            params![
                input.name.trim(),
                preset.id,
                preset.diameter_mm,
                preset.device_kind,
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
        input.validate()?;
        let preset = substrate_preset(&input.substrate_size_id).ok_or_else(|| {
            TechError::Validation(format!(
                "Неизвестный типоразмер подложки: {}",
                input.substrate_size_id
            ))
        })?;
        let tx = self.conn.unchecked_transaction()?;
        let changed = tx.execute(
            "UPDATE routes SET name=?1, substrate_size_id=?2, diameter_mm=?3, device_kind=?4, wafer_count=?5, description=?6, updated_at=?7 WHERE id=?8",
            params![
                input.name.trim(),
                preset.id,
                preset.diameter_mm,
                preset.device_kind,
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
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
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
        let route = self
            .get_route(input.route_id)?
            .ok_or_else(|| TechError::Validation(format!("Маршрут #{} не найден", input.route_id)))?;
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
        let route = self
            .get_route(input.route_id)?
            .ok_or_else(|| TechError::Validation(format!("Маршрут #{} не найден", input.route_id)))?;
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
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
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
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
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
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}
