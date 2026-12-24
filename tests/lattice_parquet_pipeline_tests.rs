//! Интеграционные тесты: решётка → Apache Parquet → решётка для всех семейств.

use std::path::PathBuf;
use tspice_solver::domain::DeviceKind;
use tspice_solver::lattice::{
    generate_lattice_for_kind, load_lattice_parquet, save_lattice_parquet, LatticeParams,
};
use tspice_solver::parquet::{parquet_file_info, read_parquet, write_parquet, ParquetTable};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("tspice_{}_{}.parquet", name, std::process::id()))
}

fn small_params() -> LatticeParams {
    LatticeParams {
        repeats: [3, 2, 2],
        defect_density: 0.08,
        ..LatticeParams::default()
    }
}

#[test]
fn lattice_generates_and_roundtrips_via_parquet_for_all_families() {
    for kind in DeviceKind::ALL {
        let snapshot =
            generate_lattice_for_kind(kind, &small_params()).expect("генерация решётки");
        assert!(!snapshot.is_empty(), "{}: пустой снимок", kind.as_str());
        assert_eq!(snapshot.device_kind, kind.as_str());
        assert_eq!(snapshot.coords_nm.len(), snapshot.strain_y.len());
        assert_eq!(snapshot.coords_nm.len(), snapshot.site_type.len());
        assert_eq!(snapshot.metrics.total_sites, snapshot.len());

        let path = temp_path(kind.as_str());
        let bytes = save_lattice_parquet(&path, &snapshot).expect("запись Parquet");
        assert!(bytes > 12);

        let info = parquet_file_info(&path).expect("метаданные Parquet");
        assert_eq!(info.num_rows as usize, snapshot.len());
        assert_eq!(info.row_groups, 1);
        assert_eq!(info.pages.len(), info.columns.len());
        for required in [
            "site_x",
            "site_y",
            "site_z",
            "strain_x",
            "strain_y",
            "defect_energy",
            "nearest_defect_nm",
            "site_type",
        ] {
            assert!(
                info.columns.iter().any(|c| c == required),
                "{}: нет колонки {required}",
                kind.as_str()
            );
        }
        assert_eq!(
            info.metadata.get("tspice.device_kind").map(String::as_str),
            Some(kind.as_str())
        );

        let loaded = load_lattice_parquet(&path).expect("чтение Parquet");
        assert_eq!(loaded.device_kind, snapshot.device_kind);
        assert_eq!(loaded.material, snapshot.material);
        assert_eq!(loaded.structure, snapshot.structure);
        assert_eq!(loaded.repeats, snapshot.repeats);
        assert_eq!(loaded.coords_nm, snapshot.coords_nm);
        assert_eq!(loaded.strain_x, snapshot.strain_x);
        assert_eq!(loaded.strain_y, snapshot.strain_y);
        assert_eq!(loaded.defect_energy, snapshot.defect_energy);
        assert_eq!(loaded.nearest_defect_nm, snapshot.nearest_defect_nm);
        assert_eq!(loaded.site_type, snapshot.site_type);
        assert_eq!(loaded.metrics, snapshot.metrics);
        assert_eq!(loaded.backend, snapshot.backend);

        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn lattice_is_deterministic_for_same_seed() {
    let params = small_params();
    let a = generate_lattice_for_kind(DeviceKind::Finfet, &params).unwrap();
    let b = generate_lattice_for_kind(DeviceKind::Finfet, &params).unwrap();
    assert_eq!(a.coords_nm, b.coords_nm);
    assert_eq!(a.strain_y, b.strain_y);
    assert_eq!(a.site_type, b.site_type);
    assert_eq!(a.defects.len(), b.defects.len());
}

#[test]
fn parquet_rejects_corrupted_file() {
    let path = temp_path("corrupted");
    let mut table = ParquetTable::new();
    table.add_f64("value", vec![1.0, 2.0, 3.0]);
    write_parquet(&path, &table).expect("запись");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[0] = b'X';
    std::fs::write(&path, &bytes).unwrap();
    assert!(read_parquet(&path).is_err());
    assert!(parquet_file_info(&path).is_err());
    let _ = std::fs::remove_file(&path);
}
