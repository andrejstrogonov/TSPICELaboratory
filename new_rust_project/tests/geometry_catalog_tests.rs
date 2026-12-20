//! Интеграционные тесты каталога геометрий: все 10 семейств приборов.
//! Пирамида: интеграционный слой (public API `tspice_solver`, без GUI).

use std::path::PathBuf;
use tspice_solver::domain::{Device, DeviceKind};
use tspice_solver::geometry::{
    all_geometries, geometry_by_id, geometry_for_kind, load_geometry, write_geometry_catalog,
    DeviceGeometry,
};

#[test]
fn all_device_families_have_valid_embedded_geometry() {
    let geometries = all_geometries();
    assert_eq!(geometries.len(), DeviceKind::ALL.len());
    assert_eq!(geometries.len(), 10, "ожидается 10 семейств приборов");

    for geometry in &geometries {
        geometry.validate().unwrap_or_else(|e| {
            panic!("геометрия {} невалидна: {e}", geometry.kind);
        });
        let kind = DeviceKind::from_str_id(&geometry.kind)
            .unwrap_or_else(|| panic!("неизвестный kind {}", geometry.kind));
        assert_eq!(geometry.kind, kind.as_str());
        assert!(!geometry.title.is_empty());
        assert!(!geometry.layers.is_empty(), "{}: нет слоёв", geometry.kind);
        assert!(
            geometry
                .layers
                .iter()
                .any(|l| l.role == "channel" || l.role == "switching"),
            "{}: отсутствует активный слой (channel/switching)",
            geometry.kind
        );
        assert!(geometry.total_thickness_nm() > 0.0);
        assert!(geometry.bounding_box_nm.iter().all(|&v| v > 0.0));
        assert!(!geometry.lattice.basis.is_empty());
        assert!(geometry.lattice.a_angstrom > 0.0);
    }
}

#[test]
fn geometry_lookup_by_kind_and_id_are_consistent() {
    for kind in DeviceKind::ALL {
        let by_kind = geometry_for_kind(kind);
        let by_id = geometry_by_id(kind.as_str()).expect("поиск по id");
        assert_eq!(by_kind, by_id);
        assert_eq!(by_kind.device_kind(), Some(kind));
        assert!(geometry_by_id("no_such_kind").is_none());
    }
}

#[test]
fn embedded_geometry_is_well_formed_json() {
    for kind in DeviceKind::ALL {
        let raw = tspice_solver::geometry::geometry_json(kind);
        let parsed: DeviceGeometry = serde_json::from_str(raw).expect("валидный JSON");
        assert_eq!(parsed.kind, kind.as_str());
        assert_eq!(parsed, geometry_for_kind(kind));
    }
}

#[test]
fn geometry_applies_to_device_parameters() {
    for kind in DeviceKind::ALL {
        let geometry = geometry_for_kind(kind);
        let device = Device::new("dev", kind);
        let applied = geometry.apply_to_device(&device);
        assert_eq!(applied.kind, kind);
        assert!(applied.body_thickness_nm > 0.0);
        assert!(applied
            .geometry
            .contains_key("lattice_a_nm"));
        assert_eq!(
            applied.geometry.get("geometry_layers").copied(),
            Some(geometry.layers.len() as f64)
        );
        if let Some(channel) = geometry.layer("channel") {
            assert!(
                (applied.body_thickness_nm - channel.thickness_nm.max(1.0)).abs() < 1e-9,
                "{}: не перенесена толщина канала",
                kind.as_str()
            );
        }
    }
}

#[test]
fn geometry_catalog_roundtrips_through_disk() {
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "tspice_geometry_catalog_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let paths = write_geometry_catalog(&dir).expect("запись каталога");
    assert_eq!(paths.len(), DeviceKind::ALL.len());
    for kind in DeviceKind::ALL {
        let path = dir.join(format!("{}.json", kind.as_str()));
        assert!(path.exists(), "нет файла {}", path.display());
        let loaded = load_geometry(&path).expect("чтение геометрии");
        assert_eq!(loaded, geometry_for_kind(kind));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
