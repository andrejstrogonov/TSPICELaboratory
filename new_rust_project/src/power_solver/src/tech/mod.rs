//! Технологический контур: операции, маршруты, партии на Si-подложках,
//! Jenkins-подобные джобы с логами и экспортом Verilog-A / SPICE.
//!
//! Слой хранит всё в SQLite (`TechStore`), исполняет маршрут как джобу
//! (`runner`) и синтезирует готовый прибор для генераторов `export`.

pub mod export;
pub mod model;
pub mod presets;
pub mod process;
pub mod runner;
pub mod store;

pub use export::{
    build_model_artifacts, generate_memory_spice_subckt, generate_spice_subckt, generate_verilog_a,
    validate_spice, validate_verilog_a, ModelArtifacts,
};
pub use model::{
    operation_category_label, operation_kind_label, Artifact, Batch, BatchInput, Job, JobLog,
    Operation, OperationInput, Route, RouteInput, RouteStep, SubstratePreset, TechError,
    OPERATION_CATEGORIES, OPERATION_KINDS,
};
pub use presets::{substrate_presets, substrate_preset};
pub use process::{
    anneal_diffusion_nm, deal_grove_oxide_nm, implant_range_nm, simulate_element,
    simulate_wafer, thermal_budget_min_1000c, ElementProcessReport, ElementStepReport,
    ImplantSummary, WaferParams, WaferReport, ZoneMetrics,
};
pub use runner::{
    execute_job, job_files_dir, spawn_job, trigger_jenkins_build, JenkinsTrigger,
};
pub use store::TechStore;
