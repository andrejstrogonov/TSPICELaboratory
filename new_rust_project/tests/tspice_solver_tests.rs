//! Интеграционные тесты нативного ядра TSPICE Laboratory.
//! Покрывают сквозной конвейер A-0..A-6 без зависимостей от Python.

use tspice_solver::domain::{Device, DeviceKind, SweepConfig};

fn finfet_device() -> Device {
    let mut d = Device::new("fin_01", DeviceKind::Finfet);
    d.doping_cm3 = 1e16;
    d.length_um = 0.03;
    d.width_um = 0.2;
    d.tox_nm = 1.2;
    d.body_thickness_nm = 30.0;
    d.geometry.insert("fin_width_nm".into(), 8.0);
    d.geometry.insert("fin_height_nm".into(), 40.0);
    d.geometry.insert("fin_count".into(), 1.0);
    d.validate().expect("valid finfet");
    d
}

fn planar_device() -> Device {
    let mut d = Device::new("nmos_01", DeviceKind::PlanarMosfet);
    d.length_um = 0.5;
    d.width_um = 2.0;
    d.tox_nm = 2.0;
    d.doping_cm3 = 1e16;
    d.validate().expect("valid planar");
    d
}

#[test]
fn quantum_poisson_finfet_2d() {
    let d = finfet_device();
    let r = tspice_solver::solve_quantum_charge_distribution(
        &d, 1.0, 0.05, "2d", (17, 7, 17), 0.26, false,
    )
    .expect("quantum 2d solve");
    assert_eq!(r.shape[0], 17);
    assert_eq!(r.shape[2], 17);
    assert!(r.metrics.contains_key("QUANTUM_ITERATIONS"));
    assert!(!r.values.is_empty());
    assert!(r.metrics["QUANTUM_ITERATIONS"] > 0.0);
}

#[test]
fn quantum_poisson_supported_families_only() {
    let mut d = Device::new("mem_01", DeviceKind::Memristor);
    d.validate().expect("valid memristor");
    let r = tspice_solver::solve_quantum_charge_distribution(
        &d, 1.0, 0.05, "2d", (17, 7, 17), 0.26, false,
    );
    assert!(r.is_err(), "Quantum-Poisson должен отклонять memory-семейства");
}

#[test]
fn reduced_pde_transfer_curves() {
    let d = planar_device();
    let mut cfg = SweepConfig::default();
    cfg.gate_points = 13;
    cfg.drain_points = 9;
    cfg.channel_points = 5;
    cfg.poisson_nodes = 21;
    let (curves, backend, diagnostics) =
        tspice_solver::solve_pde_characteristics(&d, &cfg).expect("pde solve");
    assert!(!backend.is_empty());
    assert!(!curves.is_empty());
    let transfer: Vec<_> = curves
        .iter()
        .filter(|c| c.kind == "idvg" || c.kind == "idvd")
        .collect();
    assert!(!transfer.is_empty(), "должны быть передаточные кривые");
    for c in transfer {
        assert_eq!(c.x.len(), c.y.len());
        assert!(c.x.len() > 2);
    }
    let _ = diagnostics;
}

#[test]
fn memory_hysteresis_has_loop() {
    let mut d = Device::new("rram_01", DeviceKind::Memristor);
    d.low_resistance_ohm = 100.0;
    d.high_resistance_ohm = 1e5;
    d.set_voltage_v = 0.3;
    d.reset_voltage_v = -0.3;
    d.initial_state = 0.5;
    d.validate().expect("valid memristor");
    let (curves, metrics, backend) =
        tspice_solver::solve_memory_characteristics(&d).expect("memory solve");
    assert!(!backend.is_empty());
    assert!(!curves.is_empty());
    let iv: Vec<_> = curves.iter().filter(|c| c.kind.contains("memristor_iv")).collect();
    assert!(!iv.is_empty());
    assert!(metrics.contains_key("HYSTERESIS_LOOP_AREAS") || metrics.values().any(|&v| v > 0.0));
}

#[test]
fn fem_thermal_4x4x4() {
    let d = planar_device();
    let (field, metrics) = tspice_solver::solve_steady_thermal(&d, 0.5, 1e-4, [5, 5, 5])
        .expect("thermal solve");
    assert_eq!(field.shape, [5, 5, 5]);
    assert!(metrics["TMAX_K"] >= 300.0);
    assert!(metrics["POWER_W"] > 0.0);
}

#[test]
fn fem_electrostatic_returns_potential_b_field_e() {
    let d = planar_device();
    let (potential, efield, bfield) = tspice_solver::solve_quasistatic_electric_field(
        &d, 1.0, 0.05, 1e-4, [5, 5, 5],
    )
    .expect("electric solve");
    assert_eq!(potential.shape, [5, 5, 5]);
    assert_eq!(efield.shape, [5, 5, 5]);
    assert_eq!(bfield.shape, [5, 5, 5]);
    assert!(potential
        .values
        .iter()
        .any(|&v| v > 0.0 || v < 0.0));
}

#[test]
fn stl_ascii_parse() {
    use std::io::Write;
    let dir = std::env::temp_dir();
    let path = dir.join("tspice_test_cube.stl");
    let mut f = std::fs::File::create(&path).expect("create temp");
    f.write_all(
        b"solid cube\n\
          facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n      vertex 1 0 0\n      vertex 0 1 0\n    endloop\n  endfacet\n\
          facet normal 0 0 1\n    outer loop\n      vertex 1 0 0\n      vertex 1 1 1\n      vertex 0 1 0\n    endloop\n  endfacet\n\
          endsolid cube\n",
    )
    .expect("write stl");
    let mesh = tspice_solver::load_stl(&path, 1_000_000.0).expect("parse ascii stl");
    assert_eq!(mesh.faces.len(), 2);
    assert_eq!(mesh.vertices.len(), 6);
    // масштаб в нм: вершина (1,1,1) по z после ×1e6
    assert!(mesh.vertices.iter().any(|v| v[2] > 1e-3));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn csv_measurement_auto_kind() {
    use std::io::Write;
    let dir = std::env::temp_dir();
    let path = dir.join("tspice_test_idvg.csv");
    let mut f = std::fs::File::create(&path).expect("create temp");
    f.write_all(b"vgs,ids\n0.0,1e-12\n0.2,1e-10\n0.4,1e-8\n0.6,1e-6\n0.8,1e-4\n1.0,1e-3\n")
        .expect("write csv");
    let m = tspice_solver::load_measurement(&path).expect("load csv");
    assert_eq!(m.kind, "idvg");
    assert_eq!(m.x.len(), 6);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn extraction_produces_bsim4_card() {
    let d = planar_device();
    let mut vg = Vec::new();
    let mut ids = Vec::new();
    for i in 0..31 {
        let v = -0.5 + i as f64 * (1.7 / 30.0);
        vg.push(v);
        // Простая сигмоидальная модель для синтетической ВАХ
        let vov = (v - 0.4).max(0.0);
        let slope = 0.06;
        let softplus = slope * (1.0 + (vov / slope).exp()).ln();
        ids.push(2e-4 * softplus.powi(2));
    }
    let sweeps = vec![tspice_solver::extraction::IvSweep {
        v: vg,
        i: ids,
        bias_v: 0.05,
        instance_length_um: Some(0.5),
        instance_width_um: Some(2.0),
    }];
    let artifact = tspice_solver::engine::extract_compact_model(
        &d,
        &sweeps,
        tspice_solver::extraction::TargetSimulator::Ngspice,
    )
    .expect("extraction");
    assert!(artifact.model_text.contains(".MODEL"));
    assert!(artifact.model_text.contains("VTH0"));
    assert_eq!(artifact.level, Some(54));
}

#[test]
fn memory_verilog_a_generation() {
    let mut d = Device::new("rram_va", DeviceKind::Memristor);
    d.low_resistance_ohm = 1e3;
    d.high_resistance_ohm = 1e5;
    d.validate().expect("valid memristor");
    let va = tspice_solver::generate_memory_verilog_a(&d).expect("verilog-a");
    assert!(va.contains("module"));
    assert!(va.contains("ddt"));
}

#[test]
fn device_kind_roundtrip() {
    for kind in DeviceKind::ALL {
        assert_eq!(DeviceKind::from_str_id(kind.as_str()), Some(kind));
    }
}

// ---------------------------------------------------------------------------
// Технологический контур: операции, маршруты, партии, джобы, Verilog-A/SPICE
// ---------------------------------------------------------------------------

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tspice_test_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn tech_model_artifacts_valid_for_all_device_kinds() {
    use tspice_solver::tech::{build_model_artifacts, validate_spice, validate_verilog_a};

    for kind in DeviceKind::ALL {
        let device = Device::new(format!("{}_01", kind.as_str()), kind);
        let artifacts = build_model_artifacts(&device)
            .unwrap_or_else(|e| panic!("артефакты для {}: {e}", kind.as_str()));
        validate_verilog_a(&artifacts.verilog_a)
            .unwrap_or_else(|e| panic!("Verilog-A для {}: {e}", kind.as_str()));
        validate_spice(&artifacts.spice)
            .unwrap_or_else(|e| panic!("SPICE для {}: {e}", kind.as_str()));
        assert!(artifacts.verilog_a.contains("endmodule"));
        assert!(artifacts.spice.contains(".ENDS"));
    }
}

#[test]
fn tech_store_substrate_ladder_and_crud() {
    use tspice_solver::tech::{substrate_presets, BatchInput, OperationInput, RouteInput, TechStore};

    let store = TechStore::in_memory().expect("open in-memory store");
    let routes = store.list_routes().expect("seed routes");
    assert!(routes.len() >= substrate_presets().len());
    for kind in DeviceKind::ALL {
        assert!(
            routes.iter().any(|r| r.device_kind == kind.as_str()),
            "нет маршрута для семейства {}",
            kind.as_str()
        );
    }
    let diameters: Vec<f64> = substrate_presets().iter().map(|p| p.diameter_mm).collect();
    assert_eq!(diameters, vec![25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 450.0]);

    // Каталог стандартных микроэлектронных операций (8 групп + сквозные + back-end)
    let ops_all = store.list_operations().expect("ops");
    assert!(ops_all.len() >= 30, "операций: {}", ops_all.len());
    for category in [
        "wafer_prep",
        "thermal_deposition",
        "photolithography",
        "etch_strip",
        "doping",
        "anneal",
        "metallization",
        "planarization",
        "metrology_inspection",
        "back_end",
    ] {
        assert!(
            ops_all.iter().any(|o| o.category == category),
            "нет операций категории {category}"
        );
    }
    for kind in [
        "cleaning", "hf_dip", "oxidation", "cvd", "ald", "epitaxy", "hmds_coat", "soft_bake",
        "exposure", "peb", "development", "hard_bake", "rie", "ale", "wet_etch", "ashing",
        "implant", "plad", "rta", "laser_anneal", "pvd", "ecd", "salicide", "cmp", "metrology",
        "inspection", "wafer_probe", "backgrinding", "dicing", "packaging",
    ] {
        assert!(
            ops_all.iter().any(|o| o.kind == kind),
            "нет стандартной операции вида {kind}"
        );
    }

    // CRUD операций
    let op = store
        .create_operation(&OperationInput {
            name: "Тестовое окисление".into(),
            category: "thermal_deposition".into(),
            kind: "oxidation".into(),
            temperature_c: 1000.0,
            duration_min: 30.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "unit-test".into(),
            material_id: None,
        })
        .expect("create op");
    let mut updated = OperationInput {
        name: "Тестовое окисление (обновлено)".into(),
        category: "thermal_deposition".into(),
        kind: "oxidation".into(),
        temperature_c: 1050.0,
        duration_min: 40.0,
        dose_cm2: 0.0,
        energy_kev: 0.0,
        notes: "unit-test".into(),
        material_id: None,
    };
    store.update_operation(op.id, &updated).expect("update op");
    let fetched = store.get_operation(op.id).expect("get op").expect("op exists");
    assert_eq!(fetched.temperature_c, 1050.0);

    // CRUD маршрута
    let ops: Vec<i64> = store
        .list_operations()
        .expect("ops")
        .into_iter()
        .take(4)
        .map(|o| o.id)
        .collect();
    let route = store
        .create_route(&RouteInput {
            name: "Тестовый маршрут".into(),
            substrate_size_id: "si450".into(),
            device_kind: String::new(),
            wafer_count: 13,
            description: "unit-test".into(),
            operation_ids: ops.clone(),
        })
        .expect("create route");
    assert_eq!(route.diameter_mm, 450.0);
    assert_eq!(route.device_kind, "gaa_nanowire");
    assert_eq!(store.route_steps(route.id).expect("steps").len(), 4);
    updated.name = "Тестовый маршрут 2".into();
    let route = store
        .update_route(
            route.id,
            &RouteInput {
                name: "Тестовый маршрут 2".into(),
                substrate_size_id: "si25".into(),
                device_kind: "hemt".into(),
                wafer_count: 10,
                description: "updated".into(),
                operation_ids: ops[..2].to_vec(),
            },
        )
        .expect("update route");
    assert_eq!(route.diameter_mm, 25.0);
    assert_eq!(route.device_kind, "hemt");
    assert_eq!(store.route_steps(route.id).expect("steps2").len(), 2);

    // CRUD партии
    let batch = store
        .create_batch(&BatchInput {
            lot: "LOT-UT-001".into(),
            route_id: route.id,
            wafer_count: 10,
            substrate: "Si (100)".into(),
        })
        .expect("create batch");
    store
        .update_batch(
            batch.id,
            &BatchInput {
                lot: "LOT-UT-001".into(),
                route_id: route.id,
                wafer_count: 12,
                substrate: "Si (111)".into(),
            },
        )
        .expect("update batch");
    assert_eq!(store.get_batch(batch.id).expect("batch").unwrap().wafer_count, 12);

    // Удаление используемой операции должно вернуть ошибку валидации
    assert!(store.delete_operation(ops[0]).is_err());

    store.delete_batch(batch.id).expect("delete batch");
    store.delete_route(route.id).expect("delete route");
    store.delete_operation(op.id).expect("delete op");
}

#[test]
fn tech_physics_models_match_reference_behaviour() {
    use tspice_solver::tech::{
        anneal_diffusion_nm, deal_grove_oxide_nm, implant_range_nm, thermal_budget_min_1000c,
    };

    // Deal–Grove: 35 мин при 950 °C во влажном/сухом O2 даёт ~15–25 нм.
    let tox = deal_grove_oxide_nm(950.0, 35.0, 1.2);
    assert!(tox > 10.0 && tox < 30.0, "Tox = {tox} нм");
    assert!(deal_grove_oxide_nm(950.0, 70.0, 1.2) > tox);
    assert!(deal_grove_oxide_nm(1050.0, 35.0, 1.2) > tox);

    // LSS: с ростом энергии растут Rp и ΔRp.
    let (rp30, drp30) = implant_range_nm(30.0);
    let (rp60, drp60) = implant_range_nm(60.0);
    assert!(rp30 > 10.0 && rp30 < 200.0);
    assert!(rp60 > rp30);
    assert!(drp60 > drp30);
    assert!(drp30 > 0.0 && drp30 < rp30);

    // Диффузия при RTA 1020 °C / 90 с — единицы–десятки нм, при 700 °C — много меньше.
    let dx_hot = anneal_diffusion_nm(1020.0, 90.0);
    let dx_cold = anneal_diffusion_nm(700.0, 90.0);
    assert!(dx_hot > 1.0 && dx_hot < 200.0, "dx_hot = {dx_hot} нм");
    assert!(dx_cold < dx_hot * 0.01);

    // Thermal budget растёт с температурой.
    let b1000 = thermal_budget_min_1000c(1000.0, 30.0);
    assert!((b1000 - 30.0).abs() < 1e-6);
    assert!(thermal_budget_min_1000c(900.0, 30.0) < b1000);
    assert!(thermal_budget_min_1000c(1100.0, 30.0) > b1000);
    assert_eq!(thermal_budget_min_1000c(200.0, 30.0), 0.0);
}

#[test]
fn tech_wafer_and_element_reports_are_consistent() {
    use tspice_solver::tech::{simulate_element, simulate_wafer, Batch, TechStore, WaferParams};

    let store = TechStore::in_memory().expect("store");
    for (size_id, diameter) in [("si300", 300.0), ("si100", 100.0)] {
        let route = store
            .list_routes()
            .expect("routes")
            .into_iter()
            .find(|r| r.substrate_size_id == size_id)
            .expect("route for size");
        let batch = Batch {
            id: 0,
            lot: format!("CALC-{size_id}"),
            route_id: route.id,
            route_name: route.name.clone(),
            diameter_mm: diameter,
            wafer_count: 25,
            substrate: "Si (100)".into(),
            status: "calc".into(),
            created_at: 0,
            updated_at: 0,
        };
        let steps = store.route_steps(route.id).expect("steps");
        let element = simulate_element(&route, &batch, &steps).expect("element");
        assert_eq!(element.steps.len(), steps.len());
        assert!(element.final_tox_nm > 0.0 && element.final_tox_nm.is_finite());
        assert!(element.final_length_um > 0.0 && element.final_width_um > 0.0);
        assert!(element.total_thermal_budget_min_1000c > 0.0);
        assert!(element.junction_depth_nm > 0.0, "имплантация должна дать xj");
        assert!(element.implant.is_some());
        element.device.validate().expect("финальный прибор валиден");
        // L = количество шагов = позиции по порядку.
        for (idx, s) in element.steps.iter().enumerate() {
            assert_eq!(s.position, steps[idx].position);
        }

        let params = WaferParams {
            die_width_mm: 2.0,
            die_height_mm: 2.0,
            edge_exclusion_mm: 3.0,
            defect_density_cm2: 0.1,
            ..WaferParams::default()
        };
        let wafer = simulate_wafer(&route, &batch, &steps, &params).expect("wafer");
        assert!(wafer.dies_per_wafer > 0);
        assert_eq!(wafer.map_good + wafer.map_failed, wafer.dies_per_wafer);
        assert!(wafer.gross_dies_lot == wafer.dies_per_wafer as i64 * 25);
        assert!(wafer.good_dies_lot <= wafer.gross_dies_lot);
        assert!(wafer.yield_pct >= 0.0 && wafer.yield_pct <= 100.0);
        assert!(wafer.poisson_yield_pct > 0.0 && wafer.poisson_yield_pct <= 100.0);
        assert!(wafer.area_utilization_pct > 0.0 && wafer.area_utilization_pct <= 100.0);
        assert!(wafer.uniformity_pct > 0.0 && wafer.uniformity_pct < 10.0);
        assert_eq!(wafer.zones.len(), 3);
        assert!(wafer.lot_time_hours > 0.0);
        assert!(!wafer.map_lines.is_empty());
        // JSON-отчёты сериализуются.
        assert_eq!(wafer.to_json()["report"], "wafer_process");
        assert_eq!(element.to_json()["report"], "element_process");
        // Большая пластина вмещает больше кристаллов.
        if size_id == "si300" {
            assert!(wafer.dies_per_wafer > 1000, "{} кристаллов", wafer.dies_per_wafer);
        }
    }

    // Граничные ошибки параметров.
    let route = store.list_routes().expect("routes").remove(0);
    let batch = Batch {
        id: 0,
        lot: "BAD".into(),
        route_id: route.id,
        route_name: route.name.clone(),
        diameter_mm: 25.0,
        wafer_count: 1,
        substrate: "Si".into(),
        status: "calc".into(),
        created_at: 0,
        updated_at: 0,
    };
    let steps = store.route_steps(route.id).expect("steps");
    let bad = WaferParams {
        die_width_mm: 0.0,
        ..WaferParams::default()
    };
    assert!(simulate_wafer(&route, &batch, &steps, &bad).is_err());
    let bad_edge = WaferParams {
        edge_exclusion_mm: 20.0,
        ..WaferParams::default()
    };
    assert!(simulate_wafer(&route, &batch, &steps, &bad_edge).is_err());
}

#[test]
fn tech_job_execution_produces_valid_artifacts() {
    use tspice_solver::tech::{execute_job, BatchInput, TechStore};

    let dir = temp_dir("job");
    let db_path = dir.join("lab.sqlite");
    let artifacts_dir = dir.join("artifacts");
    {
        let store = TechStore::open(&db_path).expect("open store");
        let routes = store.list_routes().expect("routes");
        let route = routes
            .iter()
            .find(|r| r.substrate_size_id == "si300")
            .expect("si300 route");
        let batch = store
            .create_batch(&BatchInput {
                lot: "LOT-E2E-300".into(),
                route_id: route.id,
                wafer_count: 25,
                substrate: "Si (100)".into(),
            })
            .expect("batch");
        let job = store.create_job(batch.id, "job-e2e-si300").expect("job");
        execute_job(&db_path, job.id, &artifacts_dir).expect("execute job");
        let job = store.get_job(job.id).expect("job").expect("exists");
        assert_eq!(job.status, "success");
        let logs = store.list_logs(job.id).expect("logs");
        assert!(logs.len() > 5);
        let artifacts = store.list_artifacts(job.id).expect("artifacts");
        assert_eq!(artifacts.len(), 6);
        for a in &artifacts {
            assert!(std::path::Path::new(&a.path).exists(), "artifact file {}", a.path);
            match a.kind.as_str() {
                "verilog_a" => {
                    tspice_solver::tech::validate_verilog_a(&a.content).expect("va valid")
                }
                "spice" => tspice_solver::tech::validate_spice(&a.content).expect("spice valid"),
                "element_process" => {
                    assert!(a.content.contains("\"report\": \"element_process\""));
                    assert!(a.content.contains("\"steps\""));
                    assert!(a.content.contains("\"total_thermal_budget_min_1000c\""));
                }
                "wafer_process" => {
                    assert!(a.content.contains("\"report\": \"wafer_process\""));
                    assert!(a.content.contains("\"map_lines\""));
                    assert!(a.content.contains("\"yield_pct\""));
                }
                "pdk_virtuoso" => {
                    assert!(a.content.contains("techfile.tf"));
                    assert!(a.content.contains("build_oa_pdk.il"));
                    assert!(a.content.contains("corners.scs"));
                }
                "pdk_tanner" => {
                    assert!(a.content.contains("setup_layers.tcl"));
                    assert!(a.content.contains("corners.lib"));
                    assert!(a.content.contains("testbench.sp"));
                }
                other => panic!("неожиданный артефакт {other}"),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tech_all_device_families_stepwise_audit() {
    use tspice_solver::tech::{
        build_model_artifacts, simulate_element, simulate_wafer, validate_spice, validate_verilog_a,
        Batch, TechStore, WaferParams, OPERATION_KINDS,
    };

    let store = TechStore::in_memory().expect("store");
    let ops = store.list_operations().expect("ops");
    let op_kinds: std::collections::BTreeSet<String> =
        ops.iter().map(|o| o.kind.clone()).collect();
    let missing_ops: Vec<&str> = OPERATION_KINDS
        .iter()
        .copied()
        .filter(|k| !op_kinds.contains(*k))
        .collect();
    println!("missing seeded op kinds: {missing_ops:?}");

    let route = store.list_routes().expect("routes").into_iter().next().expect("route");
    let steps = store.route_steps(route.id).expect("steps");
    let batch = Batch {
        id: 0,
        lot: "AUDIT".into(),
        route_id: route.id,
        route_name: route.name.clone(),
        diameter_mm: route.diameter_mm,
        wafer_count: 25,
        substrate: "Si (100)".into(),
        status: "calc".into(),
        created_at: 0,
        updated_at: 0,
    };

    let seeded_kinds: std::collections::BTreeSet<String> = store
        .list_routes()
        .expect("routes")
        .into_iter()
        .map(|r| r.device_kind)
        .collect();

    let mut failures = Vec::new();
    for kind in DeviceKind::ALL {
        let mut r = route.clone();
        r.device_kind = kind.as_str().to_string();
        let res = simulate_element(&r, &batch, &steps).and_then(|element| {
            let a = build_model_artifacts(&element.device)?;
            validate_verilog_a(&a.verilog_a)
                .map_err(|e| tspice_solver::tech::TechError::Artifact(format!("VA {kind:?}: {e}")))?;
            validate_spice(&a.spice)
                .map_err(|e| tspice_solver::tech::TechError::Artifact(format!("SP {kind:?}: {e}")))?;
            let params = WaferParams::for_device(&element.device, batch.diameter_mm);
            simulate_wafer(&r, &batch, &steps, &params).map(|_| ())
        });
        if let Err(e) = res {
            failures.push(format!("{}: {e}", kind.as_str()));
        }
    }
    println!("stepwise failures: {failures:?}");

    let missing_kinds: Vec<&str> = DeviceKind::ALL
        .iter()
        .map(|k| k.as_str())
        .filter(|k| !seeded_kinds.contains(*k))
        .collect();
    println!("seeded route families: {seeded_kinds:?}");
    println!("families without seeded route: {missing_kinds:?}");
    println!("families without seeded route: {missing_kinds:?}");
    assert!(missing_ops.is_empty() && failures.is_empty() && missing_kinds.is_empty());
}

#[test]
fn tech_materials_crud_and_process_effect() {
    use tspice_solver::tech::{
        simulate_element, simulate_element_with_materials, Batch, MaterialInput, TechStore,
    };

    let store = TechStore::in_memory().expect("store");
    let mats = store.list_materials().expect("materials");
    assert!(mats.len() >= 20, "материалов: {}", mats.len());
    for slug in ["si", "sio2", "hfo2", "sic_4h", "gan", "gaas", "inp", "cu", "al", "diamond"] {
        assert!(
            store.get_material_by_slug(slug).expect("lookup").is_some(),
            "нет материала {slug}"
        );
    }

    // CRUD материала.
    let input = MaterialInput {
        slug: "test_oxide".into(),
        name: "Тестовый оксид".into(),
        kind: "dielectric".into(),
        bandgap_ev: 5.0,
        epsilon_r: 18.0,
        electron_mobility_cm2_vs: 0.0,
        hole_mobility_cm2_vs: 0.0,
        thermal_conductivity_w_mk: 2.0,
        cte_ppm_k: 4.0,
        notes: "unit-test".into(),
    };
    let created = store.create_material(&input).expect("create material");
    assert_eq!(created.slug, "test_oxide");
    let mut changed = input.clone();
    changed.epsilon_r = 20.0;
    let updated = store.update_material(created.id, &changed).expect("update material");
    assert_eq!(updated.epsilon_r, 20.0);
    assert!(store
        .create_material(&MaterialInput {
            slug: "BAD SLUG".into(),
            ..input.clone()
        })
        .is_err());
    store.delete_material(created.id).expect("delete material");
    assert!(store.get_material(created.id).expect("get").is_none());

    // Привязка материала к операции и влияние на расчёт.
    let route = store
        .list_routes()
        .expect("routes")
        .into_iter()
        .find(|r| r.name.contains("4H-SiC"))
        .expect("SiC route");
    let steps = store.route_steps(route.id).expect("steps");
    let batch = Batch {
        id: 0,
        lot: "MAT-TEST".into(),
        route_id: route.id,
        route_name: route.name.clone(),
        diameter_mm: route.diameter_mm,
        wafer_count: 25,
        substrate: "4H-SiC".into(),
        status: "calc".into(),
        created_at: 0,
        updated_at: 0,
    };
    let mats = store.list_materials().expect("materials");
    let element = simulate_element_with_materials(&route, &batch, &steps, &mats).expect("element");
    assert!(element.device.bandgap_ev > 2.5, "Eg={}", element.device.bandgap_ev);
    assert!(
        element.steps.iter().any(|s| s.effect_note.contains("материал")),
        "в эффектах шагов должен быть материал"
    );

    // Меняем характеристику материала в БД — результат расчёта должен измениться.
    let route2 = store
        .list_routes()
        .expect("routes")
        .into_iter()
        .find(|r| r.name.contains("GaN-on-SiC"))
        .expect("GaN route");
    let steps2 = store.route_steps(route2.id).expect("steps2");
    let batch2 = Batch {
        lot: "MAT-GAN".into(),
        route_id: route2.id,
        route_name: route2.name.clone(),
        ..batch.clone()
    };
    let mats_now = store.list_materials().expect("materials_now");
    let before = simulate_element_with_materials(&route2, &batch2, &steps2, &mats_now).expect("gan");
    let al2o3 = store.get_material_by_slug("al2o3").expect("lookup").expect("al2o3");
    let mut low_k = MaterialInput {
        slug: al2o3.slug.clone(),
        name: al2o3.name.clone(),
        kind: al2o3.kind.clone(),
        bandgap_ev: al2o3.bandgap_ev,
        epsilon_r: 2.0,
        electron_mobility_cm2_vs: al2o3.electron_mobility_cm2_vs,
        hole_mobility_cm2_vs: al2o3.hole_mobility_cm2_vs,
        thermal_conductivity_w_mk: al2o3.thermal_conductivity_w_mk,
        cte_ppm_k: al2o3.cte_ppm_k,
        notes: al2o3.notes.clone(),
    };
    store.update_material(al2o3.id, &low_k).expect("update al2o3");
    let mats_low = store.list_materials().expect("materials_low");
    let after = simulate_element_with_materials(&route2, &batch2, &steps2, &mats_low).expect("gan2");
    low_k.epsilon_r = al2o3.epsilon_r;
    store.update_material(al2o3.id, &low_k).expect("restore al2o3");
    assert!(
        (before.device.epsilon_r_ox - after.device.epsilon_r_ox).abs() > 1e-6,
        "изменение материала должно влиять на расчёт: {} vs {}",
        before.device.epsilon_r_ox,
        after.device.epsilon_r_ox
    );
    let _ = simulate_element(&route2, &batch2, &steps2).expect("default materials");
}

#[test]
fn tech_non_silicon_recipes_are_producible_and_pdk_generated() {
    use tspice_solver::tech::{
        generate_pdk, non_silicon_substrates, process_recipes, simulate_element_with_materials,
        validate_spice, validate_verilog_a, Batch, PdkTarget, TechStore, WaferParams,
    };

    let store = TechStore::in_memory().expect("store");
    let mats = store.list_materials().expect("materials");
    let recipes = process_recipes();
    assert!(recipes.len() >= 8, "рецептов: {}", recipes.len());
    for preset in non_silicon_substrates() {
        assert!(!preset.is_silicon);
        assert!(
            mats.iter().any(|m| m.slug == preset.material_slug),
            "нет материала подложки {}",
            preset.material_slug
        );
    }

    let mut non_si_slugs = Vec::new();
    for recipe in &recipes {
        let route = store
            .get_route_by_name(recipe.name)
            .expect("lookup")
            .unwrap_or_else(|| panic!("маршрут не засеян: {}", recipe.name));
        let steps = store.route_steps(route.id).expect("steps");
        assert_eq!(steps.len(), recipe.steps.len());
        assert!(steps.iter().any(|s| s.operation.material.is_some()));
        let preset = tspice_solver::tech::substrate_preset(&route.substrate_size_id)
            .unwrap_or_else(|| panic!("нет пресета {}", route.substrate_size_id));
        non_si_slugs.push(preset.material_slug.to_string());
        let batch = Batch {
            id: 0,
            lot: format!("NS-{}", route.id),
            route_id: route.id,
            route_name: route.name.clone(),
            diameter_mm: preset.diameter_mm,
            wafer_count: preset.wafer_count,
            substrate: preset.material_slug.into(),
            status: "calc".into(),
            created_at: 0,
            updated_at: 0,
        };
        let element = simulate_element_with_materials(&route, &batch, &steps, &mats)
            .unwrap_or_else(|e| panic!("{}: {e}", recipe.name));
        element.device.validate().expect("device valid");
        assert!(element.final_tox_nm > 0.0 && element.final_length_um > 0.0);
        // Thermal budget учитывает высокотемпературные шаги (кроме низкотемпературного стекла).
        if !recipe.name.contains("стеклянного") {
            assert!(
                element.total_thermal_budget_min_1000c > 0.0,
                "{}: budget=0",
                recipe.name
            );
        }

        let params = WaferParams::for_device(&element.device, batch.diameter_mm);
        let wafer = tspice_solver::tech::simulate_wafer_with_materials(
            &route, &batch, &steps, &params, &mats,
        )
        .unwrap_or_else(|e| panic!("wafer {}: {e}", recipe.name));
        assert!(wafer.dies_per_wafer > 0);

        for target in PdkTarget::ALL {
            let bundle = generate_pdk(target, &element.device, &route)
                .unwrap_or_else(|e| panic!("PDK {target:?} {}: {e}", recipe.name));
            bundle.validate().expect("PDK valid");
            assert!(!bundle.files.is_empty());
            let dir = temp_dir(&format!("pdk_{}_{}", target.as_str(), route.id));
            let written = bundle.write_to(&dir).expect("write PDK");
            assert!(written.exists());
            if target == PdkTarget::Virtuoso {
                for f in [
                    "techfile.tf",
                    "display.drf",
                    "build_oa_pdk.il",
                    "corners.scs",
                    "cds.lib",
                    ".cdsinit",
                    "device.va",
                    "testbench.sp",
                    "qrcTechFile",
                ] {
                    assert!(written.join(f).exists(), "нет файла {f}");
                }
                let va = std::fs::read_to_string(written.join("device.va")).expect("va");
                validate_verilog_a(&va).expect("VA valid");
                let sp = std::fs::read_to_string(written.join("model.sp")).expect("sp");
                validate_spice(&sp).expect("SPICE valid");
            }
            if target == PdkTarget::Tanner {
                for f in [
                    "model.va",
                    "corners.lib",
                    "setup_layers.tcl",
                    "testbench.sp",
                    "device.sym",
                    "drc_rules.tcl",
                ] {
                    assert!(written.join(f).exists(), "нет файла {f}");
                }
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    assert!(non_si_slugs.iter().any(|s| s == "sic_4h"));
    assert!(non_si_slugs.iter().any(|s| s == "gaas"));
    assert!(non_si_slugs.iter().any(|s| s == "inp"));
    assert!(non_si_slugs.iter().any(|s| s == "sapphire"));
    assert!(non_si_slugs.iter().any(|s| s == "diamond"));
}
