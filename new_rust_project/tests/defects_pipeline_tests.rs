//! Интеграционные тесты расчёта дефектов: параметры по семействам,
//! пространственная карта и связка с решёткой.

use tspice_solver::defects::{
    calculate_defects, compute_defect_map, defect_map_from_lattice, DefectParams,
};
use tspice_solver::domain::DeviceKind;
use tspice_solver::lattice::{generate_lattice_for_kind, LatticeParams};

#[test]
fn defects_are_computed_for_every_device_family() {
    for kind in DeviceKind::ALL {
        let params = DefectParams::for_device_kind(kind);
        params
            .validate()
            .unwrap_or_else(|e| panic!("{}: невалидные параметры дефектов: {e}", kind.as_str()));
        let report = calculate_defects(&params)
            .unwrap_or_else(|e| panic!("{}: ошибка расчёта: {e}", kind.as_str()));
        assert!(!report.material.is_empty());
        assert!(!report.dominant_mechanism.is_empty());
        assert!(report.vacancy_conc_process_cm3 > 0.0);
        assert!(report.dislocation_density_cm2 >= 0.0);
        for y in [
            report.yield_poisson,
            report.yield_murphy,
            report.yield_seeds,
            report.yield_negative_binomial,
            report.yield_defect_limited,
        ] {
            assert!((0.0..=1.0).contains(&y), "yield вне [0,1]: {y}");
        }
        let json = report.to_json();
        assert_eq!(json["material"], report.material);
    }
}

#[test]
fn higher_process_temperature_increases_vacancies_and_lowers_yield() {
    let mut cold = DefectParams::default();
    cold.process_temperature_k = 900.0;
    let mut hot = cold.clone();
    hot.process_temperature_k = 1400.0;
    let r_cold = calculate_defects(&cold).unwrap();
    let r_hot = calculate_defects(&hot).unwrap();
    assert!(r_hot.vacancy_conc_process_cm3 > r_cold.vacancy_conc_process_cm3);
    assert!(r_hot.yield_poisson <= r_cold.yield_poisson + 1e-12);
}

#[test]
fn defect_maps_are_bounded_and_gpu_or_cpu_backend_reported() {
    let map = compute_defect_map(120, 4, 0.7, 32, 32, 0.12, 42);
    assert_eq!(map.width, 32);
    assert_eq!(map.height, 32);
    assert_eq!(map.density.len(), 32 * 32);
    assert_eq!(map.defect_count, 120);
    assert_eq!(map.points.len(), 120);
    assert!(map.density.iter().all(|&d| d.is_finite() && d >= 0.0));
    assert!(map.max_density >= map.mean_density);
    assert!(!map.backend.is_empty());
    assert!(map.hot_spots > 0);
}

#[test]
fn defect_map_can_be_built_from_lattice_snapshot() {
    let params = LatticeParams {
        repeats: [4, 3, 3],
        defect_density: 0.12,
        ..LatticeParams::default()
    };
    let snapshot = generate_lattice_for_kind(DeviceKind::GaaNanosheet, &params).unwrap();
    let map = defect_map_from_lattice(&snapshot, 24, 24, 0.15);
    assert_eq!(map.width, 24);
    assert_eq!(map.height, 24);
    assert_eq!(map.density.len(), 24 * 24);
    assert_eq!(map.defect_count, snapshot.defects.len());
    assert!(!map.backend.is_empty());
    assert!(map.max_density >= map.mean_density);
}
