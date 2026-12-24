//! Каталог типов кристаллических ячеек (структур Браве) для всех материалов БД.
//!
//! Каждому материалу из `materials` (SQLite) сопоставлена модельная ячейка:
//! тип решётки, постоянные a/b/c, угол γ базовой плоскости и дробный базис.
//! Ячейка используется генератором решётки (`lattice::generate_lattice_from_cell`)
//! и выбирается в UI на вкладке «Решётка».

use serde::{Deserialize, Serialize};

use crate::crystal::lattice::LatticeSnapshot;
use tspice_domain::domain::DomainError;

/// Типы кристаллических ячеек, поддерживаемые генератором решётки.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellKind {
    SimpleCubic,
    BodyCenteredCubic,
    FaceCenteredCubic,
    DiamondCubic,
    Zincblende,
    Wurtzite,
    Rocksalt,
    Fluorite,
    Perovskite,
    Rutile,
    Hexagonal,
    Orthorhombic,
    Amorphous,
}

impl CellKind {
    pub const ALL: [CellKind; 13] = [
        CellKind::SimpleCubic,
        CellKind::BodyCenteredCubic,
        CellKind::FaceCenteredCubic,
        CellKind::DiamondCubic,
        CellKind::Zincblende,
        CellKind::Wurtzite,
        CellKind::Rocksalt,
        CellKind::Fluorite,
        CellKind::Perovskite,
        CellKind::Rutile,
        CellKind::Hexagonal,
        CellKind::Orthorhombic,
        CellKind::Amorphous,
    ];

    pub fn id(&self) -> &'static str {
        match self {
            CellKind::SimpleCubic => "simple_cubic",
            CellKind::BodyCenteredCubic => "bcc",
            CellKind::FaceCenteredCubic => "fcc",
            CellKind::DiamondCubic => "diamond_cubic",
            CellKind::Zincblende => "zincblende",
            CellKind::Wurtzite => "wurtzite",
            CellKind::Rocksalt => "rocksalt",
            CellKind::Fluorite => "fluorite",
            CellKind::Perovskite => "perovskite",
            CellKind::Rutile => "rutile",
            CellKind::Hexagonal => "hexagonal",
            CellKind::Orthorhombic => "orthorhombic",
            CellKind::Amorphous => "amorphous",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            CellKind::SimpleCubic => "Простая кубическая (P)",
            CellKind::BodyCenteredCubic => "Объёмно-центрированная (I)",
            CellKind::FaceCenteredCubic => "Гране-центрированная (F)",
            CellKind::DiamondCubic => "Алмазная (Si, Ge, алмаз)",
            CellKind::Zincblende => "Сфалерит (GaAs, InP)",
            CellKind::Wurtzite => "Вюрцит (GaN, AlGaN)",
            CellKind::Rocksalt => "Каменная соль NaCl (TiN, TaN)",
            CellKind::Fluorite => "Флюорит CaF₂ (HfO₂)",
            CellKind::Perovskite => "Перовскит ABO₃",
            CellKind::Rutile => "Рутиль TiO₂",
            CellKind::Hexagonal => "Гексагональная (P)",
            CellKind::Orthorhombic => "Орторомбическая",
            CellKind::Amorphous => "Аморфная (модельная)",
        }
    }

    pub fn from_id(id: &str) -> Option<CellKind> {
        CellKind::ALL
            .into_iter()
            .find(|k| k.id().eq_ignore_ascii_case(id))
    }
}

/// Полная спецификация ячейки: векторы Браве и дробный базис.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellSpec {
    pub kind: CellKind,
    pub material: String,
    /// Постоянные решётки в ангстремах.
    pub a_angstrom: f64,
    pub b_angstrom: f64,
    pub c_angstrom: f64,
    /// Угол γ базовой плоскости в градусах (120° для гексагональных).
    pub gamma_deg: f64,
    /// Дробные координаты базиса [0..1].
    pub basis: Vec<[f64; 3]>,
}

impl CellSpec {
    /// Векторы Браве a1, a2, a3 в нанометрах (строки матрицы).
    pub fn lattice_vectors_nm(&self) -> [[f64; 3]; 3] {
        let gamma = self.gamma_deg.to_radians();
        [
            [self.a_angstrom * 0.1, 0.0, 0.0],
            [
                self.b_angstrom * 0.1 * gamma.cos(),
                self.b_angstrom * 0.1 * gamma.sin(),
                0.0,
            ],
            [0.0, 0.0, self.c_angstrom * 0.1],
        ]
    }
}

fn cubic(kind: CellKind, material: &str, a: f64) -> CellSpec {
    let basis = match kind {
        CellKind::SimpleCubic => vec![[0.0, 0.0, 0.0]],
        CellKind::BodyCenteredCubic => vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        CellKind::FaceCenteredCubic => vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        CellKind::DiamondCubic | CellKind::Zincblende => {
            let fcc = [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ];
            let mut b = Vec::new();
            for p in fcc {
                b.push(p);
            }
            for p in fcc {
                b.push([p[0] + 0.25, p[1] + 0.25, p[2] + 0.25]);
            }
            b
        }
        CellKind::Rocksalt => vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.5],
        ],
        CellKind::Fluorite => {
            let mut b: Vec<[f64; 3]> = vec![
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ];
            for dx in [0.25f64, 0.75] {
                for dy in [0.25f64, 0.75] {
                    for dz in [0.25f64, 0.75] {
                        b.push([dx, dy, dz]);
                    }
                }
            }
            b
        }
        CellKind::Perovskite => vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        CellKind::Rutile => vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.0],
            [0.7, 0.7, 0.0],
            [0.8, 0.2, 0.5],
            [0.2, 0.8, 0.5],
        ],
        _ => vec![[0.0, 0.0, 0.0]],
    };
    CellSpec {
        kind,
        material: material.into(),
        a_angstrom: a,
        b_angstrom: a,
        c_angstrom: a,
        gamma_deg: 90.0,
        basis,
    }
}

fn hexagonal(material: &str, a: f64, c: f64, wurtzite: bool) -> CellSpec {
    let basis = if wurtzite {
        vec![
            [0.0, 0.0, 0.0],
            [1.0 / 3.0, 2.0 / 3.0, 0.5],
            [0.0, 0.0, 0.125],
            [1.0 / 3.0, 2.0 / 3.0, 0.625],
        ]
    } else {
        vec![[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.5]]
    };
    CellSpec {
        kind: if wurtzite {
            CellKind::Wurtzite
        } else {
            CellKind::Hexagonal
        },
        material: material.into(),
        a_angstrom: a,
        b_angstrom: a,
        c_angstrom: c,
        gamma_deg: 120.0,
        basis,
    }
}

fn orthorhombic(material: &str, a: f64, b: f64, c: f64) -> CellSpec {
    CellSpec {
        kind: CellKind::Orthorhombic,
        material: material.into(),
        a_angstrom: a,
        b_angstrom: b,
        c_angstrom: c,
        gamma_deg: 90.0,
        basis: vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
    }
}

/// Аморфная модельная ячейка: детерминированный набор псевдослучайных узлов.
pub fn amorphous_cell(material: &str, a: f64) -> CellSpec {
    let mut state = 0x9E37_79B9_7F4A_7C15u64
        ^ material
            .bytes()
            .fold(0x1234_5678u64, |acc, b| (acc ^ b as u64).wrapping_mul(0x100000001b3));
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let basis = (0..8)
        .map(|_| [next(), next(), next()])
        .collect();
    CellSpec {
        kind: CellKind::Amorphous,
        material: material.into(),
        a_angstrom: a,
        b_angstrom: a,
        c_angstrom: a,
        gamma_deg: 90.0,
        basis,
    }
}

/// Сопоставить материалу (slug из таблицы `materials`) модельную ячейку.
pub fn cell_for_material(slug: &str) -> Option<CellSpec> {
    let spec = match slug {
        // Полупроводниковые подложки и каналы
        "si" => cubic(CellKind::DiamondCubic, slug, 5.431),
        "ge" => cubic(CellKind::DiamondCubic, slug, 5.658),
        "si_ge" => cubic(CellKind::DiamondCubic, slug, 5.501),
        "gaas" => cubic(CellKind::Zincblende, slug, 5.653),
        "inp" => cubic(CellKind::Zincblende, slug, 5.869),
        "inge_as" => cubic(CellKind::Zincblende, slug, 5.868),
        "gan" => hexagonal(slug, 3.189, 5.185, true),
        "algan" => hexagonal(slug, 3.190, 5.190, true),
        "sic_4h" => hexagonal(slug, 3.073, 10.053, false),
        "diamond" => cubic(CellKind::DiamondCubic, slug, 3.567),
        // Диэлектрики
        "sio2" => hexagonal(slug, 4.913, 5.405, false),
        "si3n4" => hexagonal(slug, 7.608, 2.911, false),
        "hfo2" => cubic(CellKind::Fluorite, slug, 5.117),
        "al2o3" | "sapphire" => hexagonal(slug, 4.754, 12.99, false),
        "ta2o5" => orthorhombic(slug, 3.83, 3.82, 12.21),
        "tio2" => cubic(CellKind::Rutile, slug, 4.594),
        "memristor_oxide" => cubic(CellKind::Fluorite, slug, 5.030),
        // Проводники и контакты
        "cu" => cubic(CellKind::FaceCenteredCubic, slug, 3.615),
        "al" => cubic(CellKind::FaceCenteredCubic, slug, 4.0495),
        "w" => cubic(CellKind::BodyCenteredCubic, slug, 3.165),
        "au" | "nige_au" | "tial_ni_au" => cubic(CellKind::FaceCenteredCubic, slug, 4.078),
        "tin" => cubic(CellKind::Rocksalt, slug, 4.24),
        "tan" => cubic(CellKind::Rocksalt, slug, 4.42),
        "nisi" | "ni_sic" => orthorhombic(slug, 5.62, 5.18, 3.34),
        // Органика и стёкла — аморфные модельные ячейки
        "photoresist" | "fused_silica" | "glass100" => {
            amorphous_cell(slug, 7.16)
        }
        _ => return None,
    };
    Some(spec)
}

/// Каталог «материал → ячейка» для всех материалов, сеемых в SQLite.
pub fn catalog_for_all_materials() -> Vec<(String, CellSpec)> {
    [
        "si", "sic_4h", "gaas", "inp", "diamond", "sapphire", "fused_silica", "gan", "algan",
        "inge_as", "ge", "si_ge", "sio2", "si3n4", "hfo2", "al2o3", "ta2o5", "tio2",
        "memristor_oxide", "photoresist", "cu", "al", "w", "tin", "tan", "nisi", "nige_au",
        "tial_ni_au", "ni_sic",
    ]
    .into_iter()
    .filter_map(|slug| cell_for_material(slug).map(|spec| (slug.to_string(), spec)))
    .collect()
}

/// Сгенерировать снимок решётки для конкретной ячейки и параметров.
pub fn generate_lattice_for_cell(
    spec: &CellSpec,
    params: &crate::crystal::lattice::LatticeParams,
) -> Result<LatticeSnapshot, DomainError> {
    crate::crystal::lattice::generate_lattice_from_cell(spec, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_material_slug_has_a_cell() {
        let catalog = catalog_for_all_materials();
        assert_eq!(catalog.len(), 29, "покрыты все материалы materials_seed.sql");
        for (slug, spec) in &catalog {
            assert!(
                !spec.basis.is_empty(),
                "пустой базис у материала {slug}"
            );
            assert!(spec.a_angstrom > 0.0 && spec.c_angstrom > 0.0);
        }
    }

    #[test]
    fn cell_kinds_have_unique_ids_and_roundtrip() {
        for kind in CellKind::ALL {
            assert_eq!(CellKind::from_id(kind.id()), Some(kind));
            assert!(!kind.label().is_empty());
        }
    }

    #[test]
    fn hexagonal_vectors_use_gamma_120() {
        let spec = cell_for_material("gan").unwrap();
        let v = spec.lattice_vectors_nm();
        assert!((spec.gamma_deg - 120.0).abs() < 1e-12);
        assert!(v[1][0] < 0.0 && v[1][1] > 0.0);
        assert!((v[0][0] - 0.3189).abs() < 1e-6);
    }

    #[test]
    fn diamond_has_eight_sites_and_fluorite_twelve() {
        assert_eq!(cell_for_material("si").unwrap().basis.len(), 8);
        assert_eq!(cell_for_material("hfo2").unwrap().basis.len(), 12);
        assert_eq!(cell_for_material("cu").unwrap().basis.len(), 4);
        assert_eq!(cell_for_material("w").unwrap().basis.len(), 2);
    }

    #[test]
    fn amorphous_is_deterministic() {
        let a = amorphous_cell("photoresist", 7.16);
        let b = amorphous_cell("photoresist", 7.16);
        assert_eq!(a.basis, b.basis);
        assert_eq!(a.basis.len(), 8);
    }
}
