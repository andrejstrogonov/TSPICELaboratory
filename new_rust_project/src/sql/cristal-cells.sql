-- Справочник типов решёток (соответствует enum CellKind)
CREATE TABLE IF NOT EXISTS crystal_cell_kinds (
    id          TEXT PRIMARY KEY,          -- 'diamond_cubic', 'wurtzite' и т.д.
    label       TEXT NOT NULL,             -- Отображаемое имя для UI
    basis_json  TEXT NOT NULL              -- JSON-массив дробных координат [[x,y,z], ...] (NULL для amorphous)
);

-- Параметры кристаллической ячейки для конкретного материала
CREATE TABLE IF NOT EXISTS material_crystal_cells (
    material_slug TEXT PRIMARY KEY REFERENCES materials(slug) ON DELETE CASCADE,
    cell_kind_id  TEXT NOT NULL REFERENCES crystal_cell_kinds(id),
    a_angstrom    REAL NOT NULL CHECK (a_angstrom > 0),
    b_angstrom    REAL NOT NULL CHECK (b_angstrom > 0),
    c_angstrom    REAL NOT NULL CHECK (c_angstrom > 0),
    gamma_deg     REAL NOT NULL DEFAULT 90.0
);
-- 1. Заполняем типы решёток и их типовые базисы
INSERT OR IGNORE INTO crystal_cell_kinds (id, label, basis_json) VALUES
('simple_cubic', 'Простая кубическая (P)', '[[0.0,0.0,0.0]]'),
('bcc',          'Объёмно-центрированная (I)', '[[0.0,0.0,0.0],[0.5,0.5,0.5]]'),
('fcc',          'Гране-центрированная (F)', '[[0.0,0.0,0.0],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5]]'),
('diamond_cubic','Алмазная (Si, Ge, алмаз)', '[[0.0,0.0,0.0],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5],[0.25,0.25,0.25],[0.75,0.75,0.25],[0.75,0.25,0.75],[0.25,0.75,0.75]]'),
('zincblende',   'Сфалерит (GaAs, InP)', '[[0.0,0.0,0.0],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5],[0.25,0.25,0.25],[0.75,0.75,0.25],[0.75,0.25,0.75],[0.25,0.75,0.75]]'),
('wurtzite',     'Вюрцит (GaN, AlGaN)', '[[0.0,0.0,0.0],[0.3333333333333333,0.6666666666666666,0.5],[0.0,0.0,0.125],[0.3333333333333333,0.6666666666666666,0.625]]'),
('rocksalt',     'Каменная соль NaCl (TiN, TaN)', '[[0.0,0.0,0.0],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5],[0.5,0.0,0.0],[0.0,0.5,0.0],[0.0,0.0,0.5],[0.5,0.5,0.5]]'),
('fluorite',     'Флюорит CaF₂ (HfO₂)', '[[0.0,0.0,0.0],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5],[0.25,0.25,0.25],[0.25,0.25,0.75],[0.25,0.75,0.25],[0.25,0.75,0.75],[0.75,0.25,0.25],[0.75,0.25,0.75],[0.75,0.75,0.25],[0.75,0.75,0.75]]'),
('perovskite',   'Перовскит ABO₃', '[[0.0,0.0,0.0],[0.5,0.5,0.5],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5]]'),
('rutile',       'Рутиль TiO₂', '[[0.0,0.0,0.0],[0.5,0.5,0.5],[0.3,0.3,0.0],[0.7,0.7,0.0],[0.8,0.2,0.5],[0.2,0.8,0.5]]'),
('hexagonal',    'Гексагональная (P)', '[[0.0,0.0,0.0],[0.3333333333333333,0.6666666666666666,0.5]]'),
('orthorhombic', 'Орторомбическая', '[[0.0,0.0,0.0],[0.5,0.5,0.0],[0.5,0.0,0.5],[0.0,0.5,0.5]]'),
('amorphous',    'Аморфная (модельная)', '[]');

-- 2. Заполняем все 29 материалов
INSERT OR REPLACE INTO material_crystal_cells
    (material_slug, cell_kind_id, a_angstrom, b_angstrom, c_angstrom, gamma_deg)
VALUES
    -- Полупроводниковые подложки и каналы
    ('si',              'diamond_cubic', 5.431,  5.431,  5.431,  90.0),
    ('ge',              'diamond_cubic', 5.658,  5.658,  5.658,  90.0),
    ('si_ge',           'diamond_cubic', 5.501,  5.501,  5.501,  90.0),
    ('gaas',            'zincblende',    5.653,  5.653,  5.653,  90.0),
    ('inp',             'zincblende',    5.869,  5.869,  5.869,  90.0),
    ('inge_as',         'zincblende',    5.868,  5.868,  5.868,  90.0),
    ('gan',             'wurtzite',      3.189,  3.189,  5.185,  120.0),
    ('algan',           'wurtzite',      3.190,  3.190,  5.190,  120.0),
    ('sic_4h',          'hexagonal',     3.073,  3.073,  10.053, 120.0),
    ('diamond',         'diamond_cubic', 3.567,  3.567,  3.567,  90.0),
    -- Диэлектрики
    ('sio2',            'hexagonal',     4.913,  4.913,  5.405,  120.0),
    ('si3n4',           'hexagonal',     7.608,  7.608,  2.911,  120.0),
    ('hfo2',            'fluorite',      5.117,  5.117,  5.117,  90.0),
    ('al2o3',           'hexagonal',     4.754,  4.754,  12.99,  120.0),
    ('sapphire',        'hexagonal',     4.754,  4.754,  12.99,  120.0),
    ('ta2o5',           'orthorhombic',  3.83,   3.82,   12.21,  90.0),
    ('tio2',            'rutile',        4.594,  4.594,  4.594,  90.0),
    ('memristor_oxide', 'fluorite',      5.030,  5.030,  5.030,  90.0),
    -- Проводники и контакты
    ('cu',              'fcc',           3.615,  3.615,  3.615,  90.0),
    ('al',              'fcc',           4.0495, 4.0495, 4.0495, 90.0),
    ('w',               'bcc',           3.165,  3.165,  3.165,  90.0),
    ('au',              'fcc',           4.078,  4.078,  4.078,  90.0),
    ('nige_au',         'fcc',           4.078,  4.078,  4.078,  90.0),
    ('tial_ni_au',      'fcc',           4.078,  4.078,  4.078,  90.0),
    ('tin',             'rocksalt',      4.24,   4.24,   4.24,   90.0),
    ('tan',             'rocksalt',      4.42,   4.42,   4.42,   90.0),
    ('nisi',            'orthorhombic',  5.62,   5.18,   3.34,   90.0),
    ('ni_sic',          'orthorhombic',  5.62,   5.18,   3.34,   90.0),
    -- Органика и стёкла
    ('photoresist',     'amorphous',     7.16,   7.16,   7.16,   90.0),
    ('fused_silica',    'amorphous',     7.16,   7.16,   7.16,   90.0),
    ('glass100',        'amorphous',     7.16,   7.16,   7.16,   90.0);
SELECT
    c.material_slug,
    c.cell_kind_id,
    c.a_angstrom,
    c.b_angstrom,
    c.c_angstrom,
    c.gamma_deg,
    k.basis_json
FROM material_crystal_cells c
JOIN crystal_cell_kinds k ON k.id = c.cell_kind_id
WHERE c.material_slug = ?1;
SELECT
    c.material_slug,
    c.cell_kind_id,
    c.a_angstrom,
    c.b_angstrom,
    c.c_angstrom,
    c.gamma_deg,
    k.basis_json
FROM material_crystal_cells c
JOIN crystal_cell_kinds k ON k.id = c.cell_kind_id
ORDER BY c.material_slug;
SELECT id, label FROM crystal_cell_kinds ORDER BY rowid;
INSERT INTO material_crystal_cells
    (material_slug, cell_kind_id, a_angstrom, b_angstrom, c_angstrom, gamma_deg)
VALUES (?1, ?2, ?3, ?4, ?5, ?6)
ON CONFLICT(material_slug) DO UPDATE SET
    cell_kind_id = excluded.cell_kind_id,
    a_angstrom   = excluded.a_angstrom,
    b_angstrom   = excluded.b_angstrom,
    c_angstrom   = excluded.c_angstrom,
    gamma_deg    = excluded.gamma_deg;
