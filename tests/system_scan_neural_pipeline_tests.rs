use tspice_solver::neural::{
    evaluate, generate_test_examples, load_checkpoint, predict_field_warm_start, save_checkpoint,
    train_model, CheckpointMetadata, SurrogateKind, TrainingConfig, WarmStartParams,
};
use tspice_solver::neural_gnn::{
    check_iv_quality_gates, compute_iv_jacobian, prepare_warm_start, GraphMeshEncoder, GraphTargets,
    GnnConfig, OperatingPoint, PhysicsInformedLoss, SemiconductorGnn,
};
use tspice_solver::compute_control::{control_for_system, CalculationKind};
use tspice_solver::system_scan::scan_system;

#[test]
fn compute_control_recommends_backends_for_current_machine() {
    let control = control_for_system();
    assert_eq!(
        control.recommendations.len(),
        CalculationKind::ALL.len()
    );
    assert!(control.summary().contains("Профиль:"));
    assert!(control
        .recommendations
        .iter()
        .all(|r| !r.reason.is_empty() && !r.fallback.is_empty()));
    let json = control.to_json_string();
    assert!(json.contains("\"profile\""));
    assert!(json.contains("\"recommendations\""));
    for kind in CalculationKind::ALL {
        assert!(control.recommendation(kind).is_some());
    }
    // Правило согласованности: FP64-задачи не должны уходить на GPU без shader-f64.
    if !control.assessment.active_gpu_fp64 {
        for kind in [
            CalculationKind::FemThermal,
            CalculationKind::FemElectrostatics,
            CalculationKind::QuantumPoisson,
        ] {
            assert!(!control.should_use_gpu(kind));
        }
    }
}

#[test]
fn system_scan_reports_consistent_resources_and_json() {
    let report = scan_system();
    assert!(report.cpu.logical_cores >= report.cpu.physical_cores.max(1));
    assert!(report.memory.total_bytes > 0);
    assert!(report.memory.used_bytes <= report.memory.total_bytes);
    assert!((0.0..=100.0).contains(&report.memory.utilization_percent));
    let json = report.to_json_string();
    assert!(json.contains("\"cpu\""));
    assert!(json.contains("\"memory\""));
    assert!(json.contains("\"gpus\""));
    assert!(json.contains("\"cuda\""));
    assert!(report.summary().contains("Хост:"));
}

#[test]
fn neural_unet_pipeline_train_eval_checkpoint_and_warm_start() {
    let dataset = generate_test_examples(SurrogateKind::Poisson, 2, 16, 11).expect("dataset");
    assert_eq!(dataset.samples(), 2);
    assert_eq!(dataset.grid_size(), (16, 16));

    let config = TrainingConfig {
        epochs: 1,
        batch_size: 1,
        lr: 1e-3,
        weight_decay: 1e-4,
        grad_clip: 1.0,
        seed: 123,
    };
    let (model, train_report) = train_model(&dataset, &config).expect("train");
    assert_eq!(train_report.epochs, 1);
    assert_eq!(train_report.samples, 2);
    assert!(train_report.initial_loss.is_finite());
    assert!(train_report.final_loss.is_finite());

    let heldout = generate_test_examples(SurrogateKind::Poisson, 1, 16, 999).expect("heldout");
    let metrics = evaluate(&model, &heldout).expect("evaluate");
    assert!(metrics.mse.is_finite() && metrics.mse >= 0.0);
    assert_eq!(metrics.samples, 1);

    let path = std::env::temp_dir().join(format!(
        "tspice_neural_pipeline_{}.tspunet",
        std::process::id()
    ));
    let metadata = CheckpointMetadata::from_report(&model, &train_report);
    save_checkpoint(&model, &metadata, &path).expect("save checkpoint");
    let (loaded, loaded_meta) = load_checkpoint(&path).expect("load checkpoint");
    assert_eq!(loaded_meta.kind, "poisson");
    let before = model.forward_eval(&heldout.inputs).expect("before");
    let after = loaded.forward_eval(&heldout.inputs).expect("after");
    let max_diff = before
        .data
        .iter()
        .zip(after.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-6, "checkpoint mismatch {max_diff}");
    let _ = std::fs::remove_file(&path);

    let x: Vec<f64> = (0..16).map(|i| i as f64 * 1e-9).collect();
    let y: Vec<f64> = (0..4).map(|i| i as f64 * 1e-9).collect();
    let z: Vec<f64> = (0..16).map(|i| i as f64 * 1e-9).collect();
    let warm = predict_field_warm_start(
        &loaded,
        (&x, &y, &z),
        &WarmStartParams::default(),
        0.8,
        0.4,
        None,
    )
    .expect("warm start");
    assert_eq!(warm.shape[0], 1);
    assert_eq!(warm.shape[1..], [16, 4, 16]);
    assert!(warm.values.iter().all(|v| v.is_finite()));
}

#[test]
fn neural_gnn_pipeline_forward_loss_jacobian_and_gate() {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let targets = GraphTargets {
        psi: vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        n: vec![1e16; 8],
        p: vec![1e10; 8],
        temperature_k: None,
        integrals: Some([1e-3, 1e-15, -0.5e-15, -0.5e-15]),
    };
    let encoder = GraphMeshEncoder::new(4);
    let graph = encoder
        .encode(
            &coords,
            &[
                "channel_body",
                "gate_oxide",
                "metal_contact",
                "channel_body",
                "metal_contact",
                "channel_body",
                "channel_body",
                "channel_body",
            ],
            &[11.7, 3.9, 1.0, 11.7, 1.0, 11.7, 11.7, 11.7],
            &[1000.0, 10.0, 1.0, 1000.0, 1.0, 1000.0, 1000.0, 1000.0],
            &[1e18, 0.0, 0.0, 1e18, 0.0, 1e18, 1e18, 1e18],
            &[0.0; 8],
            &[
                "interior",
                "interior",
                "dirichlet",
                "interior",
                "dirichlet",
                "interior",
                "interior",
                "interior",
            ],
            &[0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
            &OperatingPoint {
                vg: 0.7,
                vd: 0.5,
                vb: 0.0,
                temperature_k: 300.0,
                device_family: "finfet".into(),
                vdd_scale: 1.2,
            },
            None,
            None,
            Some(targets),
        )
        .expect("encode graph");
    assert_eq!(graph.num_nodes(), 8);
    assert!(graph.num_edges() > 0);

    let model = SemiconductorGnn::new(GnnConfig::compact());
    let out = model.forward(&graph).expect("forward");
    assert!(out.node_fields.iter().all(|v| v.is_finite()));
    let loss = PhysicsInformedLoss::default()
        .evaluate(&out, &graph)
        .expect("pinn loss");
    assert!(loss.total.is_finite() && loss.total >= 0.0);

    let jac = compute_iv_jacobian(&model, &graph, 0.7, 0.5, 0.0, 300.0, "finfet", 1.2)
        .expect("jacobian");
    for value in [jac.id, jac.qg, jac.gm, jac.gds, jac.gmb, jac.cgg, jac.cgd] {
        assert!(value.is_finite());
    }

    let warm = prepare_warm_start(&model, &graph).expect("warm start");
    assert_eq!(warm.psi_0.len(), 8);
    assert_eq!(warm.n_0.len(), 8);

    let mut vg_grid = Vec::new();
    let mut id_curve = Vec::new();
    for i in 0..17 {
        let vg = i as f64 * 0.05;
        vg_grid.push(vg);
        let g = graph.with_operating_point(&OperatingPoint {
            vg,
            vd: 0.5,
            vb: 0.0,
            temperature_k: 300.0,
            device_family: "finfet".into(),
            vdd_scale: 1.2,
        });
        id_curve.push(model.forward(&g).expect("sweep forward").integrals[0] as f64);
    }
    let gate = check_iv_quality_gates(&vg_grid, &id_curve, 5.0);
    assert_eq!(gate.is_monotonic, id_curve.windows(2).all(|w| w[0] <= w[1]));
    assert!(gate.max_second_derivative_jump.is_finite());
}
