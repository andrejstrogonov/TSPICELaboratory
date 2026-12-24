-- 1. Пресеты физических и технологических параметров дефектов по типам приборов
-- Заменяет DefectParams::default() и ветвления in DefectParams::for_device_kind()
CREATE TABLE IF NOT EXISTS defect_presets (
    preset_id                  TEXT PRIMARY KEY, -- 'default', 'mosfet', 'hemt', 'memristor', 'memtransistor', 'tfet' и т.д.
    material_slug              TEXT NOT NULL REFERENCES materials(slug),
    process_temperature_k      REAL NOT NULL DEFAULT 1273.15 CHECK (process_temperature_k > 0),
    operating_temperature_k    REAL NOT NULL DEFAULT 300.0   CHECK (operating_temperature_k > 0),
    vacancy_formation_ev       REAL NOT NULL DEFAULT 2.6     CHECK (vacancy_formation_ev > 0),
    interstitial_formation_ev  REAL NOT NULL DEFAULT 3.5     CHECK (interstitial_formation_ev > 0),
    diffusion_d0_cm2_s         REAL NOT NULL DEFAULT 1.0     CHECK (diffusion_d0_cm2_s >= 0),
    diffusion_ea_ev            REAL NOT NULL DEFAULT 3.0     CHECK (diffusion_ea_ev >= 0),
    thermal_budget_min         REAL NOT NULL DEFAULT 60.0    CHECK (thermal_budget_min >= 0),
    lattice_mismatch_pct       REAL NOT NULL DEFAULT 0.2     CHECK (lattice_mismatch_pct >= 0),
    stress_mpa                 REAL NOT NULL DEFAULT 120.0   CHECK (stress_mpa >= 0),
    process_defect_density_cm2 REAL NOT NULL DEFAULT 0.08    CHECK (process_defect_density_cm2 >= 0),
    killer_fraction            REAL NOT NULL DEFAULT 0.35    CHECK (killer_fraction BETWEEN 0.0 AND 1.0),
    clustering_alpha           REAL NOT NULL DEFAULT 2.0     CHECK (clustering_alpha > 0)
);

-- 2. Результаты аналитических расчётов (DefectReport)
CREATE TABLE IF NOT EXISTS defect_reports (
    id                         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at                 TEXT NOT NULL DEFAULT (datetime('now')),
    material_slug              TEXT NOT NULL REFERENCES materials(slug),
    device_kind                TEXT,             -- опциональная привязка к типу прибора
    params_json                TEXT NOT NULL,    -- сериализованный DefectParams для воспроизводимости
    lattice_sites_cm3          REAL NOT NULL,
    vacancy_conc_process_cm3   REAL NOT NULL,
    interstitial_conc_proc_cm3 REAL NOT NULL,
    frenkel_pairs_process_cm3  REAL NOT NULL,
    vacancy_conc_operating_cm3 REAL NOT NULL,
    diffusion_length_nm        REAL NOT NULL,
    dislocation_density_cm2    REAL NOT NULL,
    stacking_fault_probability REAL NOT NULL,
    critical_defect_size_nm    REAL NOT NULL,
    killer_defect_density_cm2  REAL NOT NULL,
    yield_poisson              REAL NOT NULL,
    yield_murphy               REAL NOT NULL,
    yield_seeds                REAL NOT NULL,
    yield_negative_binomial    REAL NOT NULL,
    yield_defect_limited       REAL NOT NULL,
    dominant_mechanism         TEXT NOT NULL,
    backend                    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_defect_reports_material ON defect_reports(material_slug, created_at DESC);

-- 3. Пространственные карты дефектов (DefectMap — синтетические или по снимку решётки)
CREATE TABLE IF NOT EXISTS defect_maps (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id     INTEGER REFERENCES defect_reports(id) ON DELETE CASCADE,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    width         INTEGER NOT NULL CHECK (width > 0),
    height        INTEGER NOT NULL CHECK (height > 0),
    sigma         REAL NOT NULL CHECK (sigma > 0),
    defect_count  INTEGER NOT NULL,
    cluster_count INTEGER NOT NULL DEFAULT 0,
    max_density   REAL NOT NULL,
    mean_density  REAL NOT NULL,
    hot_spots     INTEGER NOT NULL,
    backend       TEXT NOT NULL,
    points_json   TEXT NOT NULL, -- JSON массив [[x, y, strength], ...]
    density_blob  BLOB NOT NULL  -- сырые f32 байты (width * height * 4 байт) для быстрой передачи в GPU/UI
);
INSERT OR REPLACE INTO defect_presets (
    preset_id, material_slug,
    process_temperature_k, operating_temperature_k,
    vacancy_formation_ev, interstitial_formation_ev,
    diffusion_d0_cm2_s, diffusion_ea_ev, thermal_budget_min,
    lattice_mismatch_pct, stress_mpa,
    process_defect_density_cm2, killer_fraction, clustering_alpha
) VALUES
    -- Базовый профиль (Si)
    ('default',       'si',              1273.15, 300.0, 2.6, 3.5, 1.0, 3.0, 60.0, 0.2, 120.0, 0.08, 0.35, 2.0),
    -- HEMT (гетероэпитаксия GaN/SiC — повышенное рассогласование 3.5%)
    ('hemt',          'gan',             1323.15, 300.0, 2.8, 3.8, 0.5, 3.2, 45.0, 3.5, 250.0, 0.12, 0.40, 1.8),
    -- Мемристор и мемтранзистор (пониженная энергия образования кислородных вакансий 1.8 эВ)
    ('memristor',     'memristor_oxide', 873.15,  300.0, 1.8, 2.9, 0.8, 2.1, 30.0, 0.5, 150.0, 0.10, 0.35, 2.0),
    ('memtransistor', 'memristor_oxide', 873.15,  300.0, 1.8, 2.9, 0.8, 2.1, 30.0, 0.5, 150.0, 0.10, 0.35, 2.0),
    -- TFET (гетеропереход с повышенным mismatch 1.2%)
    ('tfet',          'inge_as',         973.15,  300.0, 2.2, 3.1, 1.2, 2.6, 40.0, 1.2, 180.0, 0.09, 0.35, 2.0);
SELECT
    p.preset_id,
    p.material_slug,
    c.a_angstrom * 0.1 AS lattice_constant_nm,
    json_array_length(k.basis_json) AS basis_atoms,
    p.process_temperature_k,
    p.operating_temperature_k,
    p.vacancy_formation_ev,
    p.interstitial_formation_ev,
    p.diffusion_d0_cm2_s,
    p.diffusion_ea_ev,
    p.thermal_budget_min,
    p.lattice_mismatch_pct,
    p.stress_mpa,
    p.process_defect_density_cm2,
    p.killer_fraction,
    p.clustering_alpha
FROM defect_presets p
JOIN material_crystal_cells c ON c.material_slug = p.material_slug
JOIN crystal_cell_kinds k ON k.id = c.cell_kind_id
WHERE p.preset_id = COALESCE(
    (SELECT preset_id FROM defect_presets WHERE preset_id = ?1),
    'default'
);
INSERT INTO defect_reports (
    material_slug, device_kind, params_json,
    lattice_sites_cm3, vacancy_conc_process_cm3, interstitial_conc_proc_cm3,
    frenkel_pairs_process_cm3, vacancy_conc_operating_cm3, diffusion_length_nm,
    dislocation_density_cm2, stacking_fault_probability, critical_defect_size_nm,
    killer_defect_density_cm2, yield_poisson, yield_murphy, yield_seeds,
    yield_negative_binomial, yield_defect_limited, dominant_mechanism, backend
) VALUES (
    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10,
    ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20
)
RETURNING id, created_at;
INSERT INTO defect_maps (
    report_id, width, height, sigma,
    defect_count, cluster_count, max_density, mean_density,
    hot_spots, backend, points_json, density_blob
) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
RETURNING id;
