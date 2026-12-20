//! E2E-тесты верхнего уровня пирамиды: полный конвейер
//! «прибор → геометрия → решётка → Apache Parquet → дефекты → электрический расчёт».

use std::path::PathBuf;
use tspice_solver::defects::{
    calculate_defects, defect_map_from_lattice, DefectParams,
};
use tspice_solver::domain::{Device, DeviceKind, SweepConfig};
use tspice_solver::geometry::geometry_for_kind;
use tspice_solver::lattice::{
    generate_lattice_for_kind, load_lattice_parquet, save_lattice_parquet, LatticeParams,
};
use tspice_solver::parquet::parquet_file_info;

fn planar_device() -> Device {
    let mut d = Device::new("e2e_nmos", DeviceKind::PlanarMosfet);
    d.length_um = 0.5;
    d.width_um = 2.0;
    d.tox_nm = 2.0;
    d.doping_cm3 = 1e16;
    d.validate().expect("валидный planar");
    d
}

#[test]
fn e2e_geometry_lattice_parquet_defects_for_planar_mosfet() {
    // 1. Прибор и геометрия семейства.
    let device = planar_device();
    let geometry = geometry_for_kind(device.kind);
    geometry.validate().expect("валидная геометрия");
    let device = geometry.apply_to_device(&device);
    assert!(device.body_thickness_nm > 0.0);

    // 2. Кристаллическая решётка (с ускорением GPU, если доступно).
    let lattice_params = LatticeParams {
        repeats: [4, 3, 3],
        defect_density: 0.06,
        ..LatticeParams::default()
    };
    let snapshot = generate_lattice_for_kind(device.kind, &lattice_params)
        .expect("генерация решётки");
    assert!(!snapshot.is_empty());

    // 3. Сохранение и чтение Apache Parquet.
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tspice_e2e_lattice_{}.parquet",
        std::process::id()
    ));
    save_lattice_parquet(&path, &snapshot).expect("сохранение Parquet");
    let info = parquet_file_info(&path).expect("информация о Parquet");
    assert_eq!(info.num_rows as usize, snapshot.len());
    assert!(info.pages.len() >= 8);
    let restored = load_lattice_parquet(&path).expect("чтение Parquet");
    assert_eq!(restored.coords_nm, snapshot.coords_nm);
    assert_eq!(restored.site_type, snapshot.site_type);
    let _ = std::fs::remove_file(&path);

    // 4. Дефекты: отчёт и пространственная карта по решётке.
    let defect_params = DefectParams::for_device_kind(device.kind);
    let report = calculate_defects(&defect_params).expect("расчёт дефектов");
    assert!((0.0..=1.0).contains(&report.yield_poisson));
    let map = defect_map_from_lattice(&restored, 24, 24, 0.15);
    assert_eq!(map.defect_count, restored.defects.len());
    assert!(!map.backend.is_empty());

    // 5. Электрический расчёт (GPU-флаг включён, допускается CPU fallback).
    let mut cfg = SweepConfig::default();
    cfg.gate_points = 5;
    cfg.drain_points = 3;
    cfg.channel_points = 3;
    cfg.poisson_nodes = 11;
    cfg.use_gpu = true;
    let (curves, backend, _diag) =
        tspice_solver::solve_pde_characteristics(&device, &cfg).expect("PDE");
    assert!(!curves.is_empty());
    assert!(!backend.is_empty());
}

#[test]
fn e2e_memory_family_pipeline_with_gpu_stress() {
    let device = Device::new("e2e_rram", DeviceKind::Memristor);
    device.validate().expect("валидный memristor");
    let geometry = geometry_for_kind(device.kind);
    geometry.validate().expect("геометрия memristor");
    let device = geometry.apply_to_device(&device);

    let snapshot = generate_lattice_for_kind(
        device.kind,
        &LatticeParams {
            repeats: [3, 2, 2],
            defect_density: 0.1,
            ..LatticeParams::default()
        },
    )
    .expect("решётка memristor");
    let report = calculate_defects(&DefectParams::for_device_kind(device.kind))
        .expect("дефекты memristor");
    assert!(report.yield_poisson >= 0.0 && report.yield_poisson <= 1.0);
    assert!(!snapshot.defects.is_empty());

    let (curves, metrics, backend) =
        tspice_solver::solve_memory_characteristics(&device).expect("memory ODE");
    assert!(!curves.is_empty());
    assert!(metrics.iter().any(|(k, _)| k == "MEMRISTOR_HYSTERESIS_AREA_A_V"));
    assert!(!backend.is_empty());
}

#[test]
fn e2e_every_family_has_geometry_and_defect_baseline() {
    for kind in DeviceKind::ALL {
        let geometry = geometry_for_kind(kind);
        geometry.validate().expect("геометрия");
        let params = DefectParams::for_device_kind(kind);
        params.validate().expect("параметры дефектов");
        let report = calculate_defects(&params).expect("расчёт дефектов");
        assert!(report.vacancy_conc_process_cm3.is_finite());
        assert!(report.diffusion_length_nm.is_finite());
        let snapshot = generate_lattice_for_kind(
            kind,
            &LatticeParams {
                repeats: [2, 2, 2],
                ..LatticeParams::default()
            },
        )
        .expect("решётка");
        assert_eq!(snapshot.device_kind, kind.as_str());
    }
}
