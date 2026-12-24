//! Вычислительное ядро TSPICE Laboratory (Rust).
//!
//! Архитектура соответствует документации new_rust_project/documentation
//! (HOW_TO_RECOMMENDATIONS.md, REQUIREMENTS.md):
//! - доменный слой [`domain`] — единая контентная модель прибора (вместо 5 дублей);
//! - алгоритмы A-1..A-6 в модулях `fem`, `quantum_poisson`, `reduced_pde`,
//!   `memory_state`, `extraction`, `verification`, `gradient_comparison`,
//!   `hybrid_runtime`;
//! - единый фасад [`engine`] — точка входа для GUI и Python-моста;
//! - слой [`io`] — STL/CSV/JSON импорт-экспорт (перенос cad.py, model.py).
//!
//! По умолчанию крейт собирается нативно (rlib) для автономного .exe
//! (NFR-PORT-01). PyO3-мост включается фичей `python`.

pub mod engine;
pub mod tcad_ml;
pub use tcad_ml::{graph_from_tcad, predict_tcad_warm_start};
pub use tspice_domain::{domain, geometry, io, parquet};
pub use tspice_neural_gpu::{neural, neural_gnn};
pub use tspice_physics::{
    cell, compute_control, defects, extraction, fem, field_render, gpu, gradient_comparison,
    hybrid_runtime, lattice, memory_state, memory_transport, negf, quantum_poisson, reduced_pde,
    rlc_load, system_scan, tcad, tcad_linear, tcad_mna, test_cells, verification, volume_render,
    yield_mc,
};
pub use tspice_tech::tech;

#[cfg(feature = "python")]
pub mod python_bridge;

// Рекспорт ключевых типов домена и фасада для удобства потребителей.
pub use compute_control::{
    build_compute_control, classify_nvidia_generation, control_for_system, plan_quantum_execution,
    CalculationKind, CalculationRecommendation, ComputeControlReport, HardwareAssessment,
    NvidiaGeneration, QuantumExecutionPlan, RecommendedBackend,
};
pub use cell::{CellKind, CellSpec};
pub use defects::{calculate_defects, compute_defect_map, DefectMap, DefectParams, DefectReport};
pub use domain::{CurveResult, Device, DeviceKind, DomainError, FieldResult, SweepConfig};
pub use engine::{
    device_extraction_params, extract_compact_model, generate_memory_verilog_a,
    measurement_to_idvg_sweeps, solve_behavioral_characteristics, solve_memory_characteristics,
    solve_memory_transport_fields, solve_pde_characteristics, solve_quantum_charge_distribution,
    solve_quantum_fields, solve_quasistatic_electric_field, solve_steady_thermal, QuantumFieldSet,
};
pub use geometry::{all_geometries, geometry_for_kind, DeviceGeometry, GeometryLayer, LatticeSpec};
pub use io::{load_cad_device_model, load_measurement, load_stl, Measurement, StlMesh};
pub use lattice::{
    generate_lattice, generate_lattice_for_kind, generate_lattice_from_cell, LatticeParams,
    LatticeSnapshot,
};
pub use neural::{
    all_model_specs, create_test_example, evaluate, generate_test_examples, load_checkpoint,
    model_spec, predict_field_warm_start, save_checkpoint, train_model, CheckpointMetadata,
    EvalMetrics, FieldDataset, ModelSpec, SurrogateKind, Tensor4, TrainingConfig, TrainingReport,
    UnetModel, WarmStartFields, WarmStartParams,
};
pub use neural_gnn::{
    check_iv_quality_gates, compute_iv_jacobian, prepare_warm_start, GnnConfig, GnnOutput,
    GnnWarmStart, GraphData, GraphMeshEncoder, IvJacobian, OperatingPoint, PhysicsInformedLoss,
    QualityGateReport, SemiconductorGnn,
};
pub use parquet::{parquet_file_info, read_parquet, write_parquet, ParquetFileInfo, ParquetTable};
pub use system_scan::{
    scan_system, CpuInfo, CudaStatus, GpuScanEntry, MemoryInfo, SystemScanReport,
};
