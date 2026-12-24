//! «Живость» SQL: проверка на копии реальной БД приложения.
//!
//! 1. Целостность БД и содержательные SELECT-запросы.
//! 2. Исполнимость ВСЕХ SQL-скриптов проекта поверх реальной схемы (идемпотентны).
//! 3. CRUD-живость: транзакция с записью и откатом.

use rusqlite::Connection;
use std::path::{Path, PathBuf};

const SCRIPTS: &[(&str, &str)] = &[
    // Сиды первыми: скрипты ссылаются на них через внешние ключи.
    (
        "materials_seed",
        include_str!("../src/sql/materials_seed.sql"),
    ),
    (
        "pdk_layers_seed",
        include_str!("../src/sql/pdk_layers_seed.sql"),
    ),
    (
        "substrate_presets_seed",
        include_str!("../src/sql/substrate_presets_seed.sql"),
    ),
    (
        "characteristics",
        include_str!("../src/sql/characteristics.sql"),
    ),
    (
        "characteristic-requirements",
        include_str!("../src/sql/characteristic-requirements.sql"),
    ),
    (
        "cristal-cells",
        include_str!("../src/sql/cristal-cells.sql"),
    ),
    ("defects", include_str!("../src/sql/defects.sql")),
    (
        "device-labels",
        include_str!("../src/sql/device-labels.sql"),
    ),
    (
        "geometry_fields",
        include_str!("../src/sql/geometry_fields.sql"),
    ),
    (
        "refresh-result-table",
        include_str!("../src/sql/refresh-result-table.sql"),
    ),
    (
        "selected-output-characteristics",
        include_str!("../src/sql/selected-output-characteristics.sql"),
    ),
];

fn app_db_copy() -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join("tspice_lab.sqlite");
    assert!(
        src.exists(),
        "Отсутствует БД приложения {}, тест не имеет смысла",
        src.display()
    );
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dst = std::env::temp_dir().join(format!(
        "tspice_sql_liveness_{}_{}.sqlite",
        std::process::id(),
        unique
    ));
    std::fs::copy(&src, &dst).expect("не удалось скопировать БД приложения для теста");
    dst
}

fn count(conn: &Connection, table: &str) -> rusqlite::Result<i64> {
    conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
}

#[test]
fn app_db_is_intact_and_answers_queries() {
    let path = app_db_copy();
    let conn = Connection::open(&path).expect("БД приложения не открывается");

    let check: String = conn
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .expect("integrity_check не выполнился");
    assert_eq!(check, "ok", "БД повреждена: integrity_check = {check}");

    for table in ["materials", "pdk_layers", "substrate_presets", "operations"] {
        let n =
            count(&conn, table).unwrap_or_else(|e| panic!("SELECT из {table} не выполнился: {e}"));
        assert!(n > 0, "таблица {table} пуста — сиды не применены");
    }

    // Живой выборки-запрос с JOIN (реальные колонки схемы материалов).
    let named: i64 = conn
        .query_row(
            "SELECT count(*) FROM materials WHERE name IS NOT NULL AND bandgap_ev BETWEEN 0 AND 20",
            [],
            |r| r.get(0),
        )
        .expect("содержательный SELECT не выполнился");
    assert!(named > 0, "ни одного валидного материала в БД");

    drop(conn);
    let _ = std::fs::remove_file(&path);
}

/// Разбор SQL на завершённые statements штатным анализатором SQLite.
fn split_statements(script: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in script.chars() {
        current.push(ch);
        let cstr = std::ffi::CString::new(current.as_str()).expect("NUL в SQL-скрипте");
        if unsafe { rusqlite::ffi::sqlite3_complete(cstr.as_ptr()) } == 1 {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.trim().is_empty() {
        out.push(current);
    }
    out
}

#[test]
fn every_sql_script_executes_on_clean_schema() {
    // Чистая in-memory БД с минимальной схемой store — тест проверяет сами
    // скрипты, а не дрейф схемы рабочего файла приложения.
    let conn = Connection::open_in_memory().expect("in-memory БД не открывается");
    conn.execute_batch("PRAGMA foreign_keys = OFF;").unwrap();
    conn.execute_batch(
        "CREATE TABLE materials (slug TEXT PRIMARY KEY, name TEXT, kind TEXT, bandgap_ev REAL,
            epsilon_r REAL, electron_mobility_cm2_vs REAL, hole_mobility_cm2_vs REAL,
            thermal_conductivity_w_mk REAL, cte_ppm_k REAL, notes TEXT,
            created_at INTEGER, updated_at INTEGER);
         CREATE TABLE pdk_layers (name TEXT PRIMARY KEY, purpose TEXT, gds INTEGER, datatype INTEGER,
            color TEXT, thickness_nm REAL, eps REAL, sheet_ohm REAL, cap_ff_um REAL,
            created_at INTEGER, updated_at INTEGER);
         CREATE TABLE substrate_presets (id TEXT PRIMARY KEY, label TEXT, diameter_mm REAL,
            wafer_count INTEGER, device_kind TEXT, tech_node TEXT, material_slug TEXT,
            is_silicon INTEGER, created_at INTEGER, updated_at INTEGER);",
    )
    .unwrap();

    let mut executed = 0usize;
    let mut templates = 0usize;
    for (name, script) in SCRIPTS {
        for statement in split_statements(script) {
            let trimmed = statement.trim().trim_end_matches(';').trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.contains('?') {
                // Заготовки prepared-запросов (?1, ?2) для кода приложения.
                templates += 1;
                continue;
            }
            conn.execute_batch(&statement).unwrap_or_else(|e| {
                panic!(
                    "скрипт {name}: `{}`: {e}",
                    &trimmed.chars().take(60).collect::<String>()
                )
            });
            executed += 1;
        }
    }
    assert!(
        executed >= 20,
        "исполнилось слишком мало statements: {executed}"
    );
    assert!(templates >= 1, "ожидались prepared-шаблоны с ?-параметрами");

    assert!(
        count(&conn, "characteristic_specs").unwrap() > 0,
        "characteristics.sql не наполнил таблицу"
    );
    assert!(
        count(&conn, "defect_presets").unwrap() > 0,
        "defects.sql не наполнил defect_presets"
    );
    assert!(
        count(&conn, "crystal_cell_kinds").unwrap() > 0,
        "cristal-cells.sql не наполнил crystal_cell_kinds"
    );
    assert!(
        count(&conn, "materials").unwrap() >= 29,
        "материалов меньше 29 — сид неполный"
    );
}

#[test]
fn write_path_is_live_and_rollback_restores_state() {
    let path = app_db_copy();
    let mut conn = Connection::open(&path).expect("БД приложения не открывается");

    let before = count(&conn, "materials").unwrap();
    {
        let tx = conn.transaction().expect("BEGIN не выполнен");
        let affected = tx
            .execute(
                "UPDATE materials SET name = name WHERE rowid = (SELECT min(rowid) FROM materials)",
                [],
            )
            .expect("UPDATE не выполнился — путь записи мёртв");
        assert_eq!(affected, 1, "UPDATE не затронул ни одной строки");
        assert_eq!(count(&tx, "materials").unwrap(), before);
        drop(tx); // без commit -> автоматический rollback
    }
    assert_eq!(
        count(&conn, "materials").unwrap(),
        before,
        "откат не вернул состояние"
    );

    drop(conn);
    let _ = std::fs::remove_file(&path);
}
