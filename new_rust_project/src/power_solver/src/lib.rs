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

pub mod domain;
pub mod engine;
pub mod io;
pub mod gpu;
pub mod geometry;
pub mod parquet;
pub mod lattice;
pub mod defects;
pub mod system_scan;
pub mod compute_control;
pub mod neural;
pub mod neural_gnn;

pub mod fem;
pub mod quantum_poisson;
pub mod reduced_pde;
pub mod memory_state;
pub mod extraction;
pub mod verification;
pub mod gradient_comparison;
pub mod hybrid_runtime;
pub mod tech;

#[cfg(feature = "python")]
pub mod python_bridge;

// Рекспорт ключевых типов домена и фасада для удобства потребителей.
pub use domain::{CurveResult, Device, DeviceKind, DomainError, FieldResult, SweepConfig};
pub use engine::{
    extract_compact_model, generate_memory_verilog_a, measurement_to_idvg_sweeps,
    solve_memory_characteristics, solve_pde_characteristics, solve_quantum_charge_distribution,
    solve_quasistatic_electric_field, solve_steady_thermal,
};
pub use io::{load_cad_device_model, load_measurement, load_stl, Measurement, StlMesh};
pub use geometry::{all_geometries, geometry_for_kind, DeviceGeometry, GeometryLayer, LatticeSpec};
pub use lattice::{generate_lattice, generate_lattice_for_kind, LatticeParams, LatticeSnapshot};
pub use defects::{calculate_defects, compute_defect_map, DefectMap, DefectParams, DefectReport};
pub use parquet::{parquet_file_info, read_parquet, write_parquet, ParquetFileInfo, ParquetTable};
pub use system_scan::{scan_system, CpuInfo, CudaStatus, GpuScanEntry, MemoryInfo, SystemScanReport};
pub use compute_control::{
    build_compute_control, classify_nvidia_generation, control_for_system,
    plan_quantum_execution, CalculationKind, CalculationRecommendation, ComputeControlReport,
    HardwareAssessment, NvidiaGeneration, QuantumExecutionPlan, RecommendedBackend,
};
pub use neural::{
    all_model_specs, create_test_example, evaluate, generate_test_examples, load_checkpoint,
    model_spec, predict_field_warm_start, save_checkpoint, train_model, CheckpointMetadata,
    EvalMetrics, FieldDataset, ModelSpec, SurrogateKind, Tensor4, TrainingConfig, TrainingReport,
    UnetModel, WarmStartFields, WarmStartParams,
};
pub use neural_gnn::{
    check_iv_quality_gates, compute_iv_jacobian, prepare_warm_start, GraphData, GraphMeshEncoder,
    GnnConfig, GnnOutput, GnnWarmStart, IvJacobian, OperatingPoint, PhysicsInformedLoss,
    QualityGateReport, SemiconductorGnn,
};
