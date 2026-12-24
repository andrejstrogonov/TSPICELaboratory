//! Основное окно воркбенча TSPICE Laboratory (egui).
//!
//! Вкладки:
//! - «Лаборатория» — расчёты прибора и экспорт модели (A-0..A-6);
//! - «Операции» — CRUD технологических операций (SQLite);
//! - «Маршруты» — CRUD маршрутов по кремниевым подложкам 25–450 мм;
//! - «Партии» — CRUD партий и запуск джобы;
//! - «Джобы» — очередь джоб как в Jenkins: статусы, логи, Verilog-A/SPICE.

use egui::RichText;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tspice_solver::compute_control::{
    build_compute_control, ComputeControlReport, QuantumExecutionPlan,
};
use tspice_solver::defects::{self, DefectMap, DefectParams, DefectReport};
use tspice_solver::domain::{CurveResult, Device, DeviceKind, FieldResult, SweepConfig};
use tspice_solver::engine;
use tspice_solver::field_render::{render_field, RayTraceParams, RenderedImage, TraceMode};
use tspice_solver::geometry::{geometry_for_kind, DeviceGeometry};
use tspice_solver::gpu::GpuRuntime;
use tspice_solver::lattice::{
    generate_lattice_for_kind, generate_lattice_from_cell, load_lattice_parquet,
    save_lattice_parquet, LatticeParams, LatticeSnapshot,
};
use tspice_solver::neural::{
    evaluate as evaluate_neural, generate_test_examples, load_checkpoint, predict_field_warm_start,
    save_checkpoint, train_model as train_unet_model, CheckpointMetadata, EvalMetrics,
    FieldDataset, SurrogateKind, Tensor4, TrainingConfig, TrainingReport, UnetModel,
    WarmStartFields, WarmStartParams,
};
use tspice_solver::neural_gnn::{
    check_iv_quality_gates, compute_iv_jacobian, prepare_warm_start as prepare_gnn_warm_start,
    GnnConfig, GnnWarmStart, GraphMeshEncoder, IvJacobian, OperatingPoint, PhysicsInformedLoss,
    PinnLossReport, QualityGateReport, SemiconductorGnn,
};
use tspice_solver::parquet::{parquet_file_info, ParquetFileInfo};
use tspice_solver::system_scan::{scan_system, SystemScanReport};
use tspice_solver::tech::{
    self, Artifact, Batch, BatchInput, Job, JobLog, Material, MaterialInput, Operation,
    OperationInput, PdkBundle, PdkLayer, PdkLayerInput, PdkTarget, Route, RouteInput,
    SubstratePreset, SubstratePresetInput, TechStore, MATERIAL_KINDS, OPERATION_CATEGORIES,
    OPERATION_KINDS,
};
use tspice_solver::rlc_load::{
    load_spectrum, reactive_sweep_curve, LoadSpectrum, ReactiveSweep, RlcLoad,
};
use tspice_solver::test_cells::{
    run_cell_set, run_load_response, LoadResponse, TestBenchConfig, TestCell, TestCellReport,
};
use tspice_solver::yield_mc::{
    default_substrate_specs, simulate_yield_monte_carlo, YieldMcConfig, YieldMcSummary,
};

/// Объёмный GPU-рендеринг полей (volume ray marching, wgpu).
#[cfg(feature = "gpu-volume")]
pub mod volume_view;

/// Расчёт характеристик прибора по параметрам и рассчитанным кривым
/// (аналог текстового отчёта master-версии: VTH, SS, Ion/Ioff, gm, Ron/gds,
/// Cgg/CGSO/CGDO, R_on/R_off, V_set/V_reset).
pub mod characteristics;

/// Экспорт кривых и карт полей в векторные/растровые форматы для публикаций.
pub mod export_ui;

/// Тип GPU-состояния объёмного рендера; `()` — фолбэк без wgpu-фичи
/// (плоские сечения egui-painter'ом).
#[cfg(feature = "gpu-volume")]
use volume_view::VolumeGpu;
#[cfg(not(feature = "gpu-volume"))]
type VolumeGpu = ();

/// Путь к БД технологического контура по умолчанию: записываемый
/// каталог данных (см. `tech::data_root`), а не каталог установки.
fn default_db_path() -> String {
    tech::data_root()
        .join("tspice_lab.sqlite")
        .to_string_lossy()
        .into_owned()
}

/// Материалы с модельными кристаллическими ячейками (для выпадающего списка).
const CELL_MATERIALS: [&str; 29] = [
    "si", "sic_4h", "gaas", "inp", "diamond", "sapphire", "fused_silica", "gan", "algan",
    "inge_as", "ge", "si_ge", "sio2", "si3n4", "hfo2", "al2o3", "ta2o5", "tio2",
    "memristor_oxide", "photoresist", "cu", "al", "w", "tin", "tan", "nisi", "nige_au",
    "tial_ni_au", "ni_sic",
];

#[derive(Default)]
enum RunAction {
    #[default]
    Idle,
    /// Характеристики с авто-маршрутом A-9 по семейству прибора
    /// (MOS → A-3 PDE, память → A-4 state-ODE, TFET/HEMT → S10 B-source).
    Characteristics,
    Thermal,
    Electric,
    Quantum,
}

/// Результат фонового вычисления, переносимый в UI-поток.
#[derive(Default)]
struct BgOutcome {
    metrics: BTreeMap<String, f64>,
    plots: Vec<CurveResult>,
    lab_fields: Vec<LabFieldVolume>,
    backend: String,
    output: String,
    yield_mc: Option<YieldMcSummary>,
    testcell_reports: Option<Vec<TestCellReport>>,
}

type BgReceiver = Receiver<Result<BgOutcome, String>>;

/// Фоновый расчёт: подпись + канал приёма результата.
struct BgJob {
    label: String,
    rx: BgReceiver,
}

/// Живой предпросмотр реакции прибора на RLC-нагрузку (вкладка «Лаборатория»).
/// Хранит подпись исходной кривой, чтобы перестраивать кривые и при
/// изменении R/L/C, и после нового расчёта характеристик.
#[derive(Default)]
struct DeviceLoadPreview {
    curve_label: String,
    source_sig: [f64; 4],
    sweep: ReactiveSweep,
    spectrum: LoadSpectrum,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Lab,
    Operations,
    Routes,
    Batches,
    Jobs,
    Calc,
    Materials,
    Pdk,
    PdkLayers,
    Presets,
    Lattice,
    Defects,
    SystemScan,
    Neural,
    TestCells,
}

#[derive(Clone)]
struct OperationForm {
    name: String,
    category: String,
    kind: String,
    temperature_c: f64,
    duration_min: f64,
    dose_cm2: f64,
    energy_kev: f64,
    notes: String,
    material_id: Option<i64>,
}

impl Default for OperationForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            category: "thermal_deposition".into(),
            kind: "oxidation".into(),
            temperature_c: 950.0,
            duration_min: 30.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: String::new(),
            material_id: None,
        }
    }
}

impl OperationForm {
    fn from_op(op: &Operation) -> Self {
        Self {
            name: op.name.clone(),
            category: op.category.clone(),
            kind: op.kind.clone(),
            temperature_c: op.temperature_c,
            duration_min: op.duration_min,
            dose_cm2: op.dose_cm2,
            energy_kev: op.energy_kev,
            notes: op.notes.clone(),
            material_id: op.material_id,
        }
    }

    fn to_input(&self) -> OperationInput {
        OperationInput {
            name: self.name.clone(),
            category: self.category.clone(),
            kind: self.kind.clone(),
            temperature_c: self.temperature_c,
            duration_min: self.duration_min,
            dose_cm2: self.dose_cm2,
            energy_kev: self.energy_kev,
            notes: self.notes.clone(),
            material_id: self.material_id,
        }
    }
}

#[derive(Clone)]
struct PresetForm {
    id: String,
    label: String,
    diameter_mm: f64,
    wafer_count: i64,
    device_kind: String,
    tech_node: String,
    material_slug: String,
    is_silicon: bool,
}

impl Default for PresetForm {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            diameter_mm: 100.0,
            wafer_count: 25,
            device_kind: "planar_mosfet".into(),
            tech_node: String::new(),
            material_slug: "si".into(),
            is_silicon: true,
        }
    }
}

impl PresetForm {
    fn from_preset(p: &SubstratePreset) -> Self {
        Self {
            id: p.id.clone(),
            label: p.label.clone(),
            diameter_mm: p.diameter_mm,
            wafer_count: p.wafer_count,
            device_kind: p.device_kind.clone(),
            tech_node: p.tech_node.clone(),
            material_slug: p.material_slug.clone(),
            is_silicon: p.is_silicon,
        }
    }

    fn to_input(&self) -> SubstratePresetInput {
        SubstratePresetInput {
            id: self.id.clone(),
            label: self.label.clone(),
            diameter_mm: self.diameter_mm,
            wafer_count: self.wafer_count,
            device_kind: self.device_kind.clone(),
            tech_node: self.tech_node.clone(),
            material_slug: self.material_slug.clone(),
            is_silicon: self.is_silicon,
        }
    }
}

#[derive(Clone)]
struct PdkLayerForm {
    name: String,
    purpose: String,
    gds: i64,
    datatype: i64,
    color: String,
    thickness_nm: f64,
    eps: f64,
    sheet_ohm: f64,
    cap_ff_um: f64,
}

impl Default for PdkLayerForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            purpose: "drawing".into(),
            gds: 0,
            datatype: 0,
            color: "white".into(),
            thickness_nm: 0.0,
            eps: 1.0,
            sheet_ohm: 0.0,
            cap_ff_um: 0.0,
        }
    }
}

impl PdkLayerForm {
    fn from_layer(l: &PdkLayer) -> Self {
        Self {
            name: l.name.clone(),
            purpose: l.purpose.clone(),
            gds: l.gds,
            datatype: l.datatype,
            color: l.color.clone(),
            thickness_nm: l.thickness_nm,
            eps: l.eps,
            sheet_ohm: l.sheet_ohm,
            cap_ff_um: l.cap_ff_um,
        }
    }

    fn to_input(&self) -> PdkLayerInput {
        PdkLayerInput {
            name: self.name.clone(),
            purpose: self.purpose.clone(),
            gds: self.gds,
            datatype: self.datatype,
            color: self.color.clone(),
            thickness_nm: self.thickness_nm,
            eps: self.eps,
            sheet_ohm: self.sheet_ohm,
            cap_ff_um: self.cap_ff_um,
        }
    }
}

#[derive(Clone)]
struct MaterialForm {
    slug: String,
    name: String,
    kind: String,
    bandgap_ev: f64,
    epsilon_r: f64,
    electron_mobility_cm2_vs: f64,
    hole_mobility_cm2_vs: f64,
    thermal_conductivity_w_mk: f64,
    cte_ppm_k: f64,
    notes: String,
}

impl Default for MaterialForm {
    fn default() -> Self {
        Self {
            slug: String::new(),
            name: String::new(),
            kind: "semiconductor".into(),
            bandgap_ev: 1.12,
            epsilon_r: 11.7,
            electron_mobility_cm2_vs: 1400.0,
            hole_mobility_cm2_vs: 450.0,
            thermal_conductivity_w_mk: 148.0,
            cte_ppm_k: 2.6,
            notes: String::new(),
        }
    }
}

impl MaterialForm {
    fn from_material(m: &Material) -> Self {
        Self {
            slug: m.slug.clone(),
            name: m.name.clone(),
            kind: m.kind.clone(),
            bandgap_ev: m.bandgap_ev,
            epsilon_r: m.epsilon_r,
            electron_mobility_cm2_vs: m.electron_mobility_cm2_vs,
            hole_mobility_cm2_vs: m.hole_mobility_cm2_vs,
            thermal_conductivity_w_mk: m.thermal_conductivity_w_mk,
            cte_ppm_k: m.cte_ppm_k,
            notes: m.notes.clone(),
        }
    }

    fn to_input(&self) -> MaterialInput {
        MaterialInput {
            slug: self.slug.clone(),
            name: self.name.clone(),
            kind: self.kind.clone(),
            bandgap_ev: self.bandgap_ev,
            epsilon_r: self.epsilon_r,
            electron_mobility_cm2_vs: self.electron_mobility_cm2_vs,
            hole_mobility_cm2_vs: self.hole_mobility_cm2_vs,
            thermal_conductivity_w_mk: self.thermal_conductivity_w_mk,
            cte_ppm_k: self.cte_ppm_k,
            notes: self.notes.clone(),
        }
    }
}

#[derive(Clone)]
struct RouteForm {
    name: String,
    substrate_size_id: String,
    device_kind: String,
    wafer_count: i64,
    description: String,
    operation_ids: Vec<i64>,
}

impl Default for RouteForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            substrate_size_id: tech::substrate_presets()
                .first()
                .map(|p| p.id.to_string())
                .unwrap_or_default(),
            device_kind: String::new(),
            wafer_count: 25,
            description: String::new(),
            operation_ids: Vec::new(),
        }
    }
}

impl RouteForm {
    fn from_route(route: &Route, steps: &[tech::RouteStep]) -> Self {
        Self {
            name: route.name.clone(),
            substrate_size_id: route.substrate_size_id.clone(),
            device_kind: route.device_kind.clone(),
            wafer_count: route.wafer_count,
            description: route.description.clone(),
            operation_ids: steps.iter().map(|s| s.operation.id).collect(),
        }
    }
}

#[derive(Clone)]
struct BatchForm {
    lot: String,
    route_id: i64,
    wafer_count: i64,
    substrate: String,
}

impl Default for BatchForm {
    fn default() -> Self {
        Self {
            lot: String::new(),
            route_id: 0,
            wafer_count: 25,
            substrate: "Si (100)".into(),
        }
    }
}

#[derive(Clone)]
struct GnnDemoState {
    node_count: usize,
    edge_count: usize,
    backend: String,
    node_fields: Vec<f32>,
    integrals: [f32; 4],
    loss: PinnLossReport,
    jacobian: IvJacobian,
    warm_start: GnnWarmStart,
    gate: QualityGateReport,
    vg_grid: Vec<f64>,
    id_curve: Vec<f64>,
}

#[derive(Clone)]
struct LabFieldVolume {
    kind: String,
    label: String,
    unit: String,
    description: String,
    backend: String,
    values: Vec<f64>,
    shape: [usize; 3],
    log_scale: bool,
    min_display: f64,
    max_display: f64,
}

impl LabFieldVolume {
    fn from_result(
        kind: &str,
        label: &str,
        unit: &str,
        result: &FieldResult,
        log_scale: bool,
    ) -> Option<Self> {
        let [nx, ny, nz] = result.shape;
        if nx == 0 || ny == 0 || nz == 0 || result.values.len() < nx * ny * nz {
            return None;
        }
        let mut volume = Self {
            kind: kind.to_string(),
            label: label.to_string(),
            unit: unit.to_string(),
            description: result.description.clone(),
            backend: result.backend.clone(),
            values: result.values[..nx * ny * nz].to_vec(),
            shape: result.shape,
            log_scale,
            min_display: f64::INFINITY,
            max_display: f64::NEG_INFINITY,
        };
        for &v in &volume.values {
            let dv = volume.display_value(v);
            if dv.is_finite() {
                volume.min_display = volume.min_display.min(dv);
                volume.max_display = volume.max_display.max(dv);
            }
        }
        if !volume.min_display.is_finite() || !volume.max_display.is_finite() {
            volume.min_display = 0.0;
            volume.max_display = 1.0;
        }
        Some(volume)
    }

    fn display_value(&self, value: f64) -> f64 {
        if self.log_scale {
            value.max(1e-30).log10()
        } else {
            value
        }
    }

    fn total_nodes(&self) -> usize {
        self.shape[0] * self.shape[1] * self.shape[2]
    }
}

#[derive(Clone)]
struct Lab3dView {
    yaw_deg: f32,
    pitch_deg: f32,
    zoom: f32,
    show_layers: bool,
    show_field: bool,
    /// Параметры объёмного GPU-рендера (только с фичей gpu-volume).
    #[cfg(feature = "gpu-volume")]
    volume: volume_view::VolumeViewParams,
}

impl Default for Lab3dView {
    fn default() -> Self {
        Self {
            yaw_deg: -35.0,
            pitch_deg: 28.0,
            zoom: 1.0,
            show_layers: true,
            show_field: true,
            #[cfg(feature = "gpu-volume")]
            volume: Default::default(),
        }
    }
}

pub struct TspiceWorkbenchApp {
    device: Device,
    device_name: String,
    grid: (usize, usize, usize),
    vg: f64,
    vd: f64,
    id_a: f64,
    csv_path: String,
    plots: Vec<CurveResult>,
    metrics: BTreeMap<String, f64>,
    /// Рассчитанные характеристики прибора (таблица «Характеристики прибора»).
    characteristics: Vec<characteristics::CharRow>,
    lab_fields: Vec<LabFieldVolume>,
    lab_field_index: usize,
    lab_view: Lab3dView,
    /// Параметры публикационного экспорта (формат, dpi, размеры, сечения).
    export_state: export_ui::ExportState,
    /// GPU-состояние объёмного рендера (None — fallback или glow-рендерер).
    volume_gpu: Option<Arc<VolumeGpu>>,
    output_text: String,
    status: String,
    error: Option<String>,
    last_backend: String,

    // Технологический контур
    tab: Tab,
    db_path: String,
    store: Option<TechStore>,
    operations: Vec<Operation>,
    routes: Vec<Route>,
    batches: Vec<Batch>,
    jobs: Vec<Job>,
    selected_op: Option<i64>,
    selected_route: Option<i64>,
    selected_batch: Option<i64>,
    selected_job: Option<i64>,
    op_form: OperationForm,
    route_form: RouteForm,
    batch_form: BatchForm,
    route_step_op: i64,
    job_logs: Vec<JobLog>,
    job_artifacts: Vec<Artifact>,
    selected_artifact: Option<i64>,
    last_refresh: Instant,

    // Расчёт пластины / уединённого элемента
    calc_route_id: Option<i64>,
    calc_batch_id: Option<i64>,
    calc_die_w: f64,
    calc_die_h: f64,
    calc_edge: f64,
    calc_defects: f64,
    calc_wafer: Option<tech::WaferReport>,
    calc_element: Option<tech::ElementProcessReport>,

    // Материалы и PDK
    materials: Vec<Material>,
    selected_material: Option<i64>,
    material_form: MaterialForm,
    pdk_route_id: Option<i64>,
    pdk_target: PdkTarget,
    pdk_bundle: Option<PdkBundle>,
    pdk_selected_file: Option<usize>,
    pdk_dir: String,
    graph_summary: String,
    layers: Vec<PdkLayer>,
    selected_layer: Option<i64>,
    layer_form: PdkLayerForm,
    presets: Vec<SubstratePreset>,
    selected_preset: Option<String>,
    preset_form: PresetForm,

    // GPU / кристаллическая решётка / Parquet / дефекты
    gpu_enabled: bool,
    lattice_kind: DeviceKind,
    lattice_params: LatticeParams,
    lattice_snapshot: Option<LatticeSnapshot>,
    lattice_column: String,
    lattice_rotation_deg: f32,
    parquet_path: String,
    parquet_info: Option<ParquetFileInfo>,
    parquet_log: Vec<String>,
    defect_kind: DeviceKind,
    defect_params: DefectParams,
    defect_report: Option<DefectReport>,
    defect_map: Option<DefectMap>,
    defect_map_count: usize,
    defect_cluster_count: usize,
    defect_clustering: f32,
    defect_sigma: f32,
    defect_grid_n: usize,
    defect_seed: u64,

    // Полное сканирование компьютера
    system_report: Option<SystemScanReport>,
    compute_control: Option<ComputeControlReport>,
    quantum_plan: Option<QuantumExecutionPlan>,
    system_scan_auto_attempted: bool,
    system_scan_log: Vec<String>,

    // Нейросетевые суррогаты на Rust (U-Net + GNN)
    neural_kind: SurrogateKind,
    neural_grid_size: usize,
    neural_samples: usize,
    neural_epochs: usize,
    neural_batch_size: usize,
    neural_lr: f32,
    neural_seed: u64,
    neural_dataset: Option<FieldDataset>,
    neural_model: Option<UnetModel>,
    neural_report: Option<TrainingReport>,
    neural_heldout: Option<EvalMetrics>,
    neural_prediction: Option<Tensor4>,
    neural_view_channel: usize,
    neural_warm: Option<WarmStartFields>,
    neural_checkpoint_path: String,
    neural_log: Vec<String>,
    gnn_demo: Option<GnnDemoState>,

    // Фоновые вычисления (не блокируют UI-поток)
    bg_job: Option<BgJob>,

    // Тип кристаллической ячейки (0 — авто из геометрии прибора)
    cell_choice: usize,

    // Трассировка лучей непрерывных полей
    rt_forward: bool,
    rt_steps: f32,
    rt_exposure: f32,
    rt_resolution: usize,
    raytrace_image: Option<RenderedImage>,

    // Монте-Карло выхода годных (1e6 приборов × подложки)
    yield_mc: Option<YieldMcSummary>,
    yield_mc_dies: f64,

    // Радифизические испытания тестовых ячеек
    testcell_cells: Vec<TestCell>,
    testcell_selected: Vec<bool>,
    testcell_config: TestBenchConfig,
    testcell_reports: Option<Vec<TestCellReport>>,
    /// Живой предпросмотр реакции на RLC-нагрузку: (имя ячейки, кривые).
    testcell_preview: Option<(String, LoadResponse)>,

    // Кастомная RLC-нагрузка прибора (вкладка «Лаборатория»)
    device_load: RlcLoad,
    device_load_curve: usize,
    device_load_preview: Option<DeviceLoadPreview>,
}

impl Default for TspiceWorkbenchApp {
    fn default() -> Self {
        Self {
            device: Device::new("nmos01", DeviceKind::PlanarMosfet),
            device_name: "nmos01".into(),
            grid: (17, 7, 17),
            vg: 1.0,
            vd: 0.8,
            id_a: 1e-4,
            csv_path: String::new(),
            plots: Vec::new(),
            metrics: BTreeMap::new(),
            characteristics: Vec::new(),
            lab_fields: Vec::new(),
            lab_field_index: 0,
            lab_view: Lab3dView::default(),
            export_state: export_ui::ExportState::default(),
            output_text: String::new(),
            status: "Готов к работе. Выберите тип прибора и запустите расчёт.".into(),
            error: None,
            last_backend: "—".into(),
            tab: Tab::Lab,
            db_path: default_db_path(),
            store: None,
            operations: Vec::new(),
            routes: Vec::new(),
            batches: Vec::new(),
            jobs: Vec::new(),
            selected_op: None,
            selected_route: None,
            selected_batch: None,
            selected_job: None,
            op_form: OperationForm::default(),
            route_form: RouteForm::default(),
            batch_form: BatchForm::default(),
            route_step_op: 0,
            job_logs: Vec::new(),
            job_artifacts: Vec::new(),
            selected_artifact: None,
            last_refresh: Instant::now() - Duration::from_secs(5),
            calc_route_id: None,
            calc_batch_id: None,
            calc_die_w: 1.0,
            calc_die_h: 1.0,
            calc_edge: 3.0,
            calc_defects: 0.05,
            calc_wafer: None,
            calc_element: None,
            materials: Vec::new(),
            selected_material: None,
            material_form: MaterialForm::default(),
            pdk_route_id: None,
            pdk_target: PdkTarget::Virtuoso,
            pdk_bundle: None,
            pdk_selected_file: None,
            pdk_dir: String::new(),
            graph_summary: String::new(),
            layers: Vec::new(),
            selected_layer: None,
            layer_form: PdkLayerForm::default(),
            presets: Vec::new(),
            selected_preset: None,
            preset_form: PresetForm::default(),
            gpu_enabled: true,
            lattice_kind: DeviceKind::Finfet,
            lattice_params: LatticeParams::default(),
            lattice_snapshot: None,
            lattice_column: "strain_y".into(),
            lattice_rotation_deg: 32.0,
            parquet_path: "data/lattice_finfet.parquet".into(),
            parquet_info: None,
            parquet_log: Vec::new(),
            defect_kind: DeviceKind::PlanarMosfet,
            defect_params: DefectParams::for_device_kind(DeviceKind::PlanarMosfet),
            defect_report: None,
            defect_map: None,
            defect_map_count: 240,
            defect_cluster_count: 6,
            defect_clustering: 0.75,
            defect_sigma: 0.12,
            defect_grid_n: 32,
            defect_seed: 0x5EED_2026,
            system_report: None,
            compute_control: None,
            quantum_plan: None,
            system_scan_auto_attempted: false,
            system_scan_log: Vec::new(),
            neural_kind: SurrogateKind::Poisson,
            neural_grid_size: 16,
            neural_samples: 2,
            neural_epochs: 2,
            neural_batch_size: 2,
            neural_lr: 5e-3,
            neural_seed: 42,
            neural_dataset: None,
            neural_model: None,
            neural_report: None,
            neural_heldout: None,
            neural_prediction: None,
            neural_view_channel: 0,
            neural_warm: None,
            neural_checkpoint_path: "data/neural_poisson.tspunet".into(),
            neural_log: Vec::new(),
            gnn_demo: None,
            bg_job: None,
            cell_choice: 0,
            rt_forward: false,
            rt_steps: 96.0,
            rt_exposure: 1.4,
            rt_resolution: 320,
            raytrace_image: None,
            yield_mc: None,
            yield_mc_dies: 1_000_000.0,
            testcell_cells: TestCell::preset_all(),
            testcell_selected: Vec::new(),
            testcell_config: TestBenchConfig::default(),
            testcell_reports: None,
            testcell_preview: None,
            device_load: RlcLoad::default(),
            device_load_curve: 0,
            device_load_preview: None,
            volume_gpu: None,
        }
    }
}

/// Набор расчётов, которые уже реализованы в ядре для семейства прибора.
///
/// Используется панелью «Запуск расчётов», чтобы показывать только применимые
/// алгоритмы и подписывать кнопки фактическим методом (A-1/A-2/A-3/A-4/S10).
#[derive(Debug, Clone, Copy)]
struct DeviceRunProfile {
    characteristics_label: &'static str,
    characteristics_tag: &'static str,
    extraction_label: Option<&'static str>,
    extraction_tag: &'static str,
    supports_fem: bool,
    supports_quantum: bool,
    supports_memory_fields: bool,
    supports_verilog_a: bool,
}

/// Профиль расчётов по семейству (маршрутизация как в hybrid_runtime A-9).
fn device_run_profile(kind: DeviceKind) -> DeviceRunProfile {
    match kind {
        DeviceKind::PlanarMosfet => DeviceRunProfile {
            characteristics_label: "Характеристики (A-3 PDE)",
            characteristics_tag: "A-3_REDUCED_PDE",
            extraction_label: Some("Экстракция BSIM4 (A-5)"),
            extraction_tag: "S08_BSIM4_LEVEL54",
            supports_fem: true,
            supports_quantum: true,
            supports_memory_fields: false,
            supports_verilog_a: false,
        },
        DeviceKind::FdSoi => DeviceRunProfile {
            characteristics_label: "Характеристики (A-3 PDE)",
            characteristics_tag: "A-3_REDUCED_PDE",
            extraction_label: Some("Экстракция BSIM4 + BOX (A-5)"),
            extraction_tag: "S08_BSIM4_BOX",
            supports_fem: true,
            supports_quantum: true,
            supports_memory_fields: false,
            supports_verilog_a: false,
        },
        DeviceKind::Finfet | DeviceKind::GaaNanosheet | DeviceKind::GaaNanowire => {
            DeviceRunProfile {
                characteristics_label: "Характеристики (A-3 PDE)",
                characteristics_tag: "A-3_REDUCED_PDE",
                extraction_label: Some("Экстракция BSIM-CMG (A-5)"),
                extraction_tag: "S09_BSIM_CMG_LEVEL72",
                supports_fem: true,
                supports_quantum: true,
                supports_memory_fields: false,
                supports_verilog_a: false,
            }
        }
        DeviceKind::Tfet | DeviceKind::Hemt => DeviceRunProfile {
            characteristics_label: "Характеристики (S10 B-source)",
            characteristics_tag: "S10_BEHAVIORAL_SUBCKT",
            extraction_label: Some("Экстракция поведенческой .subckt (A-5)"),
            extraction_tag: "S10_BEHAVIORAL_SUBCKT",
            supports_fem: true,
            supports_quantum: false,
            supports_memory_fields: false,
            supports_verilog_a: false,
        },
        DeviceKind::Memristor | DeviceKind::Memtransistor => DeviceRunProfile {
            characteristics_label: "Характеристики (A-4 state-ODE)",
            characteristics_tag: "A-4_MEMORY_STATE_ODE",
            extraction_label: None,
            extraction_tag: "S11_VERILOG_A",
            supports_fem: false,
            supports_quantum: false,
            supports_memory_fields: true,
            supports_verilog_a: true,
        },
        DeviceKind::CadCustom => DeviceRunProfile {
            characteristics_label: "Характеристики (A-3 PDE)",
            characteristics_tag: "A-3_REDUCED_PDE",
            extraction_label: Some("Экстракция поведенческой .subckt (A-5)"),
            extraction_tag: "S10_BEHAVIORAL_SUBCKT",
            supports_fem: true,
            supports_quantum: true,
            supports_memory_fields: false,
            supports_verilog_a: false,
        },
    }
}

impl TspiceWorkbenchApp {
    /// Создание приложения; при wgpu-рендерере инициализирует объёмный
    /// GPU-рендер полей (volume ray marching).
    #[cfg_attr(not(feature = "gpu-volume"), allow(unused_mut, unused_variables))]
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut app = Self::default();
        // Колесо мыши прокручивает однонаправленные ScrollArea без Shift
        // (в частности горизонтальную полосу вкладок).
        cc.egui_ctx.style_mut(|style| {
            style.always_scroll_the_only_direction = true;
        });
        #[cfg(feature = "gpu-volume")]
        {
            app.volume_gpu = volume_view::VolumeGpu::from_creation(cc);
        }
        app
    }

    fn run(&mut self, action: &RunAction) {
        self.error = None;
        let result = match action {
            RunAction::Characteristics => self.run_characteristics_auto(),
            // Тепловой расчёт уходит в фоновый поток: статус ставит spawn_bg.
            RunAction::Thermal => {
                if let Err(e) = self.run_thermal() {
                    self.error = Some(e.to_string());
                    self.status = format!("Ошибка: {e}");
                }
                return;
            }
            RunAction::Electric => self.run_electric(),
            RunAction::Quantum => self.run_quantum(),
            RunAction::Idle => return,
        };
        match result {
            Ok(()) => self.status = format!("Готово. Бэкенд: {}", self.last_backend),
            Err(e) => {
                self.error = Some(e.to_string());
                self.status = format!("Ошибка: {e}");
            }
        }
    }

    fn validated_device(&mut self) -> Result<Device, String> {
        self.device.name = self.device_name.clone();
        self.device
            .validate()
            .map_err(|e| format!("Валидация прибора: {}", e.to_string()))?;
        Ok(self.device.clone())
    }

    /// Пересчитать таблицу характеристик прибора по текущим кривым и метрикам.
    fn update_characteristics(&mut self) {
        self.characteristics =
            characteristics::compute_characteristics(&self.device, &self.plots, &self.metrics);
    }

    /// A-9 авто-маршрут расчёта характеристик по семейству прибора:
    /// MOS-группа → A-3 reduced-order PDE; память → A-4 state-ODE
    /// (с полями переноса); TFET/HEMT → S10 поведенческая B-source.
    fn run_characteristics_auto(&mut self) -> Result<(), String> {
        if self.device.kind.is_memory() {
            self.run_memory()
        } else if self.device.kind.is_mos() {
            self.run_pde()
        } else {
            self.run_behavioral()
        }
    }

    /// S10 · Поведенческая ВАХ TFET/HEMT (уже реализована в ядре как
    /// symbolic B-source из алгоритма A-10 сравнения стратегий градиентов).
    fn run_behavioral(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        let cfg = SweepConfig::default();
        let (curves, backend, diag) =
            engine::solve_behavioral_characteristics(&device, &cfg).map_err(|e| e.to_string())?;
        self.metrics = diag.into_iter().collect();
        self.plots = curves;
        self.last_backend = backend;
        self.output_text.clear();
        self.update_characteristics();
        Ok(())
    }

    fn run_pde(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if !device.kind.is_mos() {
            return Err("Reduced-order PDE доступен только для MOS-семейств (FR-CORE-03)".into());
        }
        let mut cfg = SweepConfig::default();
        cfg.use_gpu = self.gpu_enabled;
        let (curves, backend, diag) =
            engine::solve_pde_characteristics(&device, &cfg).map_err(|e| e.to_string())?;
        self.metrics = diag.into_iter().collect();
        self.plots = curves;
        self.last_backend = backend;
        self.output_text.clear();
        self.update_characteristics();
        Ok(())
    }

    fn run_memory(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        let (mut curves, metrics, backend) =
            engine::solve_memory_characteristics(&device).map_err(|e| e.to_string())?;
        let field_config = tspice_solver::memory_transport::MemoryTransportConfig {
            grid_shape: [self.grid.0.max(3), self.grid.1.max(3), self.grid.2.max(3)],
            applied_voltage_v: if device.kind == DeviceKind::Memristor {
                device.set_voltage_v
            } else {
                self.vd
            },
            gate_voltage_v: self.vg,
            ..Default::default()
        };
        let transport = engine::solve_memory_transport_fields(&device, &field_config)
            .map_err(|e| e.to_string())?;
        let mut combined_metrics: BTreeMap<String, f64> = metrics.into_iter().collect();
        combined_metrics.extend(
            transport
                .metrics
                .iter()
                .map(|(key, value)| (key.clone(), *value)),
        );
        self.metrics = combined_metrics;
        let path_axis = if device.kind == DeviceKind::Memristor {
            2
        } else {
            0
        };
        let path_len = transport.shape[path_axis];
        let [nx, ny, nz] = transport.shape;
        let sample_idx = |i: usize| match path_axis {
            2 => ((nx / 2) * ny + ny / 2) * nz + i,
            _ => (i * ny + ny / 2) * nz + nz / 2,
        };
        let x_scale_nm = if device.kind == DeviceKind::Memristor {
            device.active_layer_nm
        } else {
            device.length_um * 1e3
        };
        let x: Vec<f64> = (0..path_len)
            .map(|i| i as f64 * x_scale_nm / (path_len - 1) as f64)
            .collect();
        let profiles = [
            (
                "memory_potential_profile",
                "Потенциал φ",
                "В",
                &transport.potential_v,
            ),
            (
                "memory_efield_profile",
                "|E|",
                "В/м",
                &transport.electric_field_v_m,
            ),
            (
                "vacancy_concentration_profile",
                "Концентрация вакансий",
                "см⁻³",
                &transport.vacancy_concentration_cm3,
            ),
            (
                "hopping_current_profile",
                "Плотность hopping-тока",
                "А/м²",
                &transport.hopping_current_density_a_m2,
            ),
            (
                "hopping_conductivity_profile",
                "Hopping-проводимость",
                "См/м",
                &transport.conductivity_s_m,
            ),
            (
                "vacancy_flux_profile",
                "Поток вакансий",
                "м⁻²·с⁻¹",
                &transport.vacancy_flux_m2_s,
            ),
        ];
        for (kind, label, unit, values) in profiles {
            curves.push(CurveResult {
                kind: kind.into(),
                label: label.into(),
                x_name: "Координата пути [нм]".into(),
                y_name: unit.into(),
                x: x.clone(),
                y: (0..path_len).map(|i| values[sample_idx(i)]).collect(),
            });
        }
        let field_specs = [
            (
                "memory_potential",
                "Потенциал",
                "В",
                &transport.potential_v,
                false,
            ),
            (
                "memory_efield",
                "Электрическое поле",
                "В/м",
                &transport.electric_field_v_m,
                true,
            ),
            (
                "vacancy_concentration",
                "Концентрация вакансий",
                "см⁻³",
                &transport.vacancy_concentration_cm3,
                true,
            ),
            (
                "hopping_current_density",
                "Hopping-ток",
                "А/м²",
                &transport.hopping_current_density_a_m2,
                false,
            ),
            (
                "hopping_conductivity",
                "Hopping-проводимость",
                "См/м",
                &transport.conductivity_s_m,
                true,
            ),
            (
                "vacancy_flux",
                "Поток вакансий",
                "м⁻²·с⁻¹",
                &transport.vacancy_flux_m2_s,
                false,
            ),
        ];
        self.lab_fields = field_specs
            .into_iter()
            .flat_map(|(kind, label, unit, values, log_scale)| {
                let result = tspice_solver::FieldResult {
                    values: values.clone(),
                    shape: transport.shape,
                    backend: transport.backend.clone(),
                    metrics: transport.metrics.clone(),
                    description: label.into(),
                };
                LabFieldVolume::from_result(kind, label, unit, &result, log_scale)
            })
            .collect();
        self.lab_field_index = 0;
        self.plots = curves;
        self.last_backend = format!("{backend} · {}", transport.backend);
        self.output_text.clear();
        self.update_characteristics();
        Ok(())
    }

    fn run_thermal(&mut self) -> Result<(), String> {
        // Тепловой расчёт выполняется в фоновом потоке (GPU Jacobi внутри
        // engine::solve_steady_thermal), поэтому UI не замирает на кнопке.
        let device = self.validated_device()?;
        if device.kind.is_memory() {
            return Err(format!(
                "A-1 тепловой FEM не применим к семейству {} (memory-группа; используйте A-4)",
                device.kind
            ));
        }
        let vd = self.vd;
        let id_a = self.id_a;
        let grid = self.grid;
        self.spawn_bg("Тепло (GPU Jacobi)", move || {
            let (field, metrics) = engine::solve_steady_thermal(&device, vd, id_a, [grid.0, grid.1, grid.2])
                .map_err(|e| e.to_string())?;
            let mut metrics_map = BTreeMap::new();
            metrics_map.extend(metrics);
            let z_profile = field.values.clone();
            let plots = vec![CurveResult {
                kind: "temperature_z".into(),
                label: "T(z) по оси толщины".into(),
                x_name: "z [точка]".into(),
                y_name: "T [K]".into(),
                x: (0..z_profile.len()).map(|i| i as f64).collect(),
                y: z_profile,
            }];
            let lab_fields =
                LabFieldVolume::from_result("thermal", "Температура", "K", &field, false)
                    .into_iter()
                    .collect();
            Ok(BgOutcome {
                metrics: metrics_map,
                plots,
                lab_fields,
                backend: field.backend,
                output: String::new(),
                ..BgOutcome::default()
            })
        });
        Ok(())
    }

    /// Запустить вычисление в фоновом потоке (UI продолжает отвечать).
    fn spawn_bg(
        &mut self,
        label: &str,
        job: impl FnOnce() -> Result<BgOutcome, String> + Send + 'static,
    ) {
        if self.bg_job.is_some() {
            self.error = Some(
                "Фоновый расчёт уже выполняется — дождитесь завершения.".into(),
            );
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let thread_label = label.to_string();
        let spawned = std::thread::Builder::new()
            .name(format!("tspice-bg-{thread_label}"))
            .spawn(move || {
                let result = job();
                let _ = tx.send(result);
            });
        match spawned {
            Ok(_) => {
                self.bg_job = Some(BgJob {
                    label: thread_label,
                    rx,
                });
                self.status = format!("⏳ фоновый расчёт «{label}»…");
                self.error = None;
            }
            Err(e) => {
                self.error = Some(format!("Не удалось запустить фоновый поток: {e}"));
            }
        }
    }

    /// Опросить фоновые расчёты и забрать готовые результаты (вызывается из update).
    fn poll_bg(&mut self) {
        let received = match &self.bg_job {
            Some(job) => match job.rx.try_recv() {
                Ok(Ok(outcome)) => Some(Ok((job.label.clone(), outcome))),
                Ok(Err(e)) => Some(Err((job.label.clone(), e))),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(Err((
                    job.label.clone(),
                    "фоновый поток завершился аварийно".into(),
                ))),
            },
            None => None,
        };
        if let Some(result) = received {
            self.bg_job = None;
            match result {
                Ok((label, outcome)) => {
                    if !outcome.metrics.is_empty() {
                        self.metrics = outcome.metrics;
                    }
                    if !outcome.plots.is_empty() {
                        self.plots = outcome.plots;
                    }
                    if !outcome.lab_fields.is_empty() {
                        self.lab_fields = outcome.lab_fields;
                        self.lab_field_index = 0;
                    }
                    self.last_backend = outcome.backend.clone();
                    if !outcome.output.is_empty() {
                        if let Some(stripped) = outcome.output.strip_prefix("[selftest] ") {
                            self.system_scan_log.push(stripped.to_string());
                            if self.system_scan_log.len() > 64 {
                                self.system_scan_log.remove(0);
                            }
                        }
                        self.output_text = outcome.output;
                    }
                    if outcome.yield_mc.is_some() {
                        self.yield_mc = outcome.yield_mc;
                    }
                    if outcome.testcell_reports.is_some() {
                        self.testcell_reports = outcome.testcell_reports;
                    }
                    self.status = format!("«{label}» завершён. Бэкенд: {}", outcome.backend);
                    self.error = None;
                    self.update_characteristics();
                }
                Err((label, e)) => {
                    self.error = Some(e.clone());
                    self.status = format!("Ошибка «{label}»: {e}");
                }
            }
        }
    }

    fn run_electric(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if device.kind.is_memory() {
            return Err(format!(
                "A-1 квазистатическое электрическое поле не применимо к семейству {} (memory-группа; используйте A-4)",
                device.kind
            ));
        }
        let (pot, efield, bfield) = engine::solve_quasistatic_electric_field(
            &device,
            self.vg,
            self.vd,
            self.id_a,
            [self.grid.0, self.grid.1, self.grid.2],
        )
        .map_err(|e| e.to_string())?;
        let mut metrics = pot.metrics.clone();
        metrics.insert(
            "EMAX_V_M".into(),
            efield.values.iter().cloned().fold(0.0, f64::max),
        );
        metrics.insert(
            "BMAX_T".into(),
            bfield.values.iter().cloned().fold(0.0, f64::max),
        );
        self.metrics = metrics.into_iter().collect();
        self.lab_fields = [
            LabFieldVolume::from_result("potential", "Потенциал φ", "В", &pot, false),
            LabFieldVolume::from_result("efield", "Поле |E|", "В/м", &efield, false),
            LabFieldVolume::from_result("bfield", "Индукция |B|", "Тл", &bfield, false),
        ]
        .into_iter()
        .flatten()
        .collect();
        self.lab_field_index = 0;
        self.plots = vec![
            CurveResult {
                kind: "potential".into(),
                label: "Потенциал V(x)".into(),
                x_name: "x".into(),
                y_name: "V [В]".into(),
                x: (0..pot.values.len()).map(|i| i as f64).collect(),
                y: pot.values,
            },
            CurveResult {
                kind: "efield".into(),
                label: "|E(x)|".into(),
                x_name: "x".into(),
                y_name: "|E| [В/м]".into(),
                x: (0..efield.values.len()).map(|i| i as f64).collect(),
                y: efield.values,
            },
        ];
        self.last_backend = pot.backend;
        self.output_text.clear();
        self.update_characteristics();
        Ok(())
    }

    fn run_quantum(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if !device.kind.supports_quantum() {
            return Err(format!(
                "Quantum-Poisson не применим к семейству {} (доступен для MOS-семейств и CAD custom)",
                device.kind
            ));
        }
        if self.compute_control.is_none() {
            self.system_scan_action();
        }
        let control = self.compute_control.clone().ok_or_else(|| {
            "Не удалось определить ресурсы компьютера для выбора схемы расчёта".to_string()
        })?;
        let mut plan = control.plan_quantum(device.kind, self.grid);
        // Автосхема сама выбирает GPU/CPU; ручной переключатель GPU может только запретить GPU.
        if plan.use_gpu && !self.gpu_enabled {
            plan.use_gpu = false;
            plan.backend_label = "CPU Rust Newton-CG";
            plan.reason
                .push_str(" GPU отключена пользователем — принудительно CPU-схема.");
        }
        let fields = engine::solve_quantum_fields(
            &device,
            self.vg,
            self.vd,
            plan.dimension,
            plan.grid_shape,
            0.26,
            plan.use_gpu,
        )
        .map_err(|e| e.to_string())?;
        let field = &fields.electron_density;
        let gpu_used = field.backend.to_ascii_lowercase().contains("gpu");
        if plan.use_gpu && !gpu_used {
            plan.use_gpu = false;
            plan.backend_label = "CPU Rust Newton-CG";
            plan.reason.push_str(
                " GPU-решатель перешёл на CPU; фактический backend указан в результатах.",
            );
        }
        let mut metrics: BTreeMap<String, f64> = field
            .metrics
            .iter()
            .map(|(key, value)| (key.clone(), *value))
            .collect();
        metrics.insert("QUANTUM_NODES".into(), plan.total_nodes as f64);
        metrics.insert(
            "QUANTUM_MODE_3D".into(),
            if plan.is_3d() { 1.0 } else { 0.0 },
        );
        metrics.insert("QUANTUM_AUTO_GPU".into(), if gpu_used { 1.0 } else { 0.0 });
        self.metrics = metrics;
        self.lab_fields = [
            LabFieldVolume::from_result(
            "quantum_electron_density",
            "Плотность электронов n",
            "см⁻³",
                &fields.electron_density,
            true,
            ),
            LabFieldVolume::from_result(
                "quantum_potential",
                "Потенциал φ",
                "В",
                &fields.potential,
                false,
            ),
            LabFieldVolume::from_result(
                "quantum_electric_field",
                "Поле |E|",
                "В/м",
                &fields.electric_field,
                true,
            ),
        ]
        .into_iter()
        .flatten()
        .collect();
        self.lab_field_index = 0;
        let (nx, ny, nz) = (field.shape[0], field.shape[1], field.shape[2]);
        let (midx, midy) = (nx / 2, ny / 2);
        let z_profile: Vec<f64> = (0..nz)
            .map(|k| field.values[(midx * ny + midy) * nz + k])
            .collect();
        self.plots = vec![CurveResult {
            kind: "carrier_density".into(),
            label: "n(z) — плотность электронов".into(),
            x_name: "z [точка]".into(),
            y_name: "n [см⁻³]".into(),
            x: (0..nz).map(|i| i as f64).collect(),
            y: z_profile,
        }];
        self.last_backend = format!("{} · {}", field.backend, plan.scheme_label);
        self.quantum_plan = Some(plan);
        self.output_text.clear();
        self.update_characteristics();
        Ok(())
    }

    fn run_extraction(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if device.kind.is_memory() {
            return Err(
                "Для memory-приборов BSIM-экстракция не применяется — используйте Verilog-A (A-6)"
                    .into(),
            );
        }
        if !self.plots.iter().any(|c| c.kind == "idvg") {
            return Err(
                "Сначала рассчитайте характеристики прибора (кнопка «Характеристики»)".into(),
            );
        }
        let params = engine::device_extraction_params(&device);
        let strategy = tspice_solver::extraction::route_extractor(params.device_type);
        let sweeps: Vec<tspice_solver::extraction::IvSweep> = self
            .plots
            .iter()
            .filter(|c| c.kind == "idvg")
            .map(|c| tspice_solver::extraction::IvSweep {
                v: c.x.clone(),
                i: c.y.clone(),
                bias_v: 0.05,
                instance_length_um: Some(device.length_um),
                instance_width_um: Some(device.width_um),
            })
            .collect();
        let artifact = engine::extract_compact_model(
            &device,
            &sweeps,
            tspice_solver::extraction::TargetSimulator::Ngspice,
        )
        .map_err(|e| e.to_string())?;
        self.output_text = format!(
            "СЕМЕЙСТВО: {} · СТРАТЕГИЯ: {:?}\nПРИГОДНОСТЬ: {:.3}\nRMSE(log10 Id): {:.4}\nMAPE: {:.2}%\n\n{}",
            device.kind,
            strategy,
            artifact.fitness_score,
            artifact.rmse_log10_subthreshold,
            artifact.mape_above_threshold_pct,
            artifact.model_text
        );
        Ok(())
    }

    fn run_verilog_a(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if !device.is_memory() {
            return Err("Verilog-A для памяти доступен только для memristor/memtransistor".into());
        }
        self.output_text = engine::generate_memory_verilog_a(&device).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn import_csv(&mut self) {
        if self.csv_path.trim().is_empty() {
            self.error = Some("Укажите путь к CSV-файлу".into());
            return;
        }
        match tspice_solver::load_measurement(&self.csv_path) {
            Ok(m) => {
                self.status = format!(
                    "Импортировано: {} (kind={}, точек={})",
                    m.label,
                    m.kind,
                    m.x.len()
                );
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn export_json(&mut self) {
        let report = tspice_solver::io::curves_to_json(&self.plots);
        self.output_text = report;
        self.status = "JSON-отчёт кривых сформирован".into();
    }

    // ------------------------------------------------------------------
    // Технологический контур: БД и CRUD
    // ------------------------------------------------------------------

    fn db_path_buf(&self) -> PathBuf {
        PathBuf::from(self.db_path.trim())
    }

    fn open_store(&mut self) {
        match TechStore::open(self.db_path_buf()) {
            Ok(store) => {
                self.store = Some(store);
                self.error = None;
                self.status = format!("БД подключена: {}", self.db_path);
                self.refresh_all();
            }
            Err(e) => {
                self.store = None;
                self.error = Some(format!("Не удалось открыть БД: {e}"));
            }
        }
    }

    fn refresh_all(&mut self) {
        let Some(store) = self.store.as_ref() else {
            return;
        };
        let ops = store.list_operations();
        let routes = store.list_routes();
        let batches = store.list_batches();
        let jobs = store.list_jobs();
        let materials = store.list_materials();
        if let Ok(m) = materials {
            self.materials = m;
        }
        if let Ok(layers) = store.list_pdk_layers() {
            self.layers = layers;
        }
        if let Ok(presets) = store.list_substrate_presets() {
            self.presets = presets;
        }
        match (ops, routes, batches, jobs) {
            (Ok(ops), Ok(routes), Ok(batches), Ok(jobs)) => {
                self.operations = ops;
                self.routes = routes;
                self.batches = batches;
                self.jobs = jobs;
            }
            _ => {}
        }
        self.graph_summary = store.graph().map(|g| g.summary()).unwrap_or_default();
        if self.batch_form.route_id == 0 {
            if let Some(first) = self.routes.first() {
                self.batch_form.route_id = first.id;
                self.batch_form.wafer_count = first.wafer_count;
            }
        }
        if self.route_step_op == 0 {
            if let Some(first) = self.operations.first() {
                self.route_step_op = first.id;
            }
        }
        self.refresh_job_details();
    }

    fn refresh_job_details(&mut self) {
        let Some(job_id) = self.selected_job else {
            self.job_logs.clear();
            self.job_artifacts.clear();
            return;
        };
        let Some(store) = self.store.as_ref() else {
            return;
        };
        let logs = store.list_logs(job_id);
        let artifacts = store.list_artifacts(job_id);
        if let Ok(logs) = logs {
            self.job_logs = logs;
        }
        if let Ok(artifacts) = artifacts {
            self.job_artifacts = artifacts;
        }
    }

    fn select_operation(&mut self, id: i64) {
        self.selected_op = Some(id);
        if let Some(op) = self.operations.iter().find(|o| o.id == id) {
            self.op_form = OperationForm::from_op(op);
        }
    }

    fn select_route(&mut self, id: i64) {
        self.selected_route = Some(id);
        let steps = self
            .store
            .as_ref()
            .and_then(|s| s.route_steps(id).ok())
            .unwrap_or_default();
        if let Some(route) = self.routes.iter().find(|r| r.id == id) {
            self.route_form = RouteForm::from_route(route, &steps);
        }
    }

    fn select_batch(&mut self, id: i64) {
        self.selected_batch = Some(id);
        if let Some(batch) = self.batches.iter().find(|b| b.id == id) {
            self.batch_form = BatchForm {
                lot: batch.lot.clone(),
                route_id: batch.route_id,
                wafer_count: batch.wafer_count,
                substrate: batch.substrate.clone(),
            };
        }
    }

    fn select_job(&mut self, id: i64) {
        self.selected_job = Some(id);
        self.selected_artifact = None;
        self.refresh_job_details();
    }

    fn save_operation(&mut self, update: bool) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let input = self.op_form.to_input();
        let result = if update {
            match self.selected_op {
                Some(id) => store.update_operation(id, &input),
                None => Err(tech::TechError::Validation("Операция не выбрана".into())),
            }
        } else {
            store.create_operation(&input)
        };
        match result {
            Ok(op) => {
                self.status = format!("Операция #{} сохранена: {}", op.id, op.name);
                self.selected_op = Some(op.id);
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn delete_operation(&mut self) {
        let (Some(store), Some(id)) = (self.store.as_ref(), self.selected_op) else {
            return;
        };
        match store.delete_operation(id) {
            Ok(()) => {
                self.status = format!("Операция #{id} удалена");
                self.selected_op = None;
                self.op_form = OperationForm::default();
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn save_route(&mut self, update: bool) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let input = RouteInput {
            name: self.route_form.name.clone(),
            substrate_size_id: self.route_form.substrate_size_id.clone(),
            device_kind: self.route_form.device_kind.clone(),
            wafer_count: self.route_form.wafer_count,
            description: self.route_form.description.clone(),
            operation_ids: self.route_form.operation_ids.clone(),
        };
        let result = if update {
            match self.selected_route {
                Some(id) => store.update_route(id, &input),
                None => Err(tech::TechError::Validation("Маршрут не выбран".into())),
            }
        } else {
            store.create_route(&input)
        };
        match result {
            Ok(route) => {
                self.status = format!("Маршрут #{} сохранён: {}", route.id, route.name);
                self.selected_route = Some(route.id);
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn delete_route(&mut self) {
        let (Some(store), Some(id)) = (self.store.as_ref(), self.selected_route) else {
            return;
        };
        match store.delete_route(id) {
            Ok(()) => {
                self.status = format!("Маршрут #{id} удалён");
                self.selected_route = None;
                self.route_form = RouteForm::default();
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn save_batch(&mut self, update: bool) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let input = BatchInput {
            lot: self.batch_form.lot.clone(),
            route_id: self.batch_form.route_id,
            wafer_count: self.batch_form.wafer_count,
            substrate: self.batch_form.substrate.clone(),
        };
        let result = if update {
            match self.selected_batch {
                Some(id) => store.update_batch(id, &input),
                None => Err(tech::TechError::Validation("Партия не выбрана".into())),
            }
        } else {
            store.create_batch(&input)
        };
        match result {
            Ok(batch) => {
                self.status = format!("Партия #{} сохранена: {}", batch.id, batch.lot);
                self.selected_batch = Some(batch.id);
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn delete_batch(&mut self) {
        let (Some(store), Some(id)) = (self.store.as_ref(), self.selected_batch) else {
            return;
        };
        match store.delete_batch(id) {
            Ok(()) => {
                self.status = format!("Партия #{id} удалена");
                self.selected_batch = None;
                self.batch_form = BatchForm::default();
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn submit_job(&mut self, batch_id: i64) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let name = format!("job-batch-{batch_id}");
        match store.create_job(batch_id, &name) {
            Ok(job) => {
                tech::spawn_job(self.db_path_buf(), job.id, tech::job_files_dir());
                self.selected_job = Some(job.id);
                self.status = format!("Джоба #{} загружена в очередь", job.id);
                self.error = None;
                self.tab = Tab::Jobs;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn rerun_job(&mut self) {
        let batch_id = self
            .selected_job
            .and_then(|id| self.jobs.iter().find(|j| j.id == id))
            .map(|j| j.batch_id);
        if let Some(batch_id) = batch_id {
            self.submit_job(batch_id);
        }
    }

    // ------------------------------------------------------------------
    // UI: лаборатория
    // ------------------------------------------------------------------

    fn device_header_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Параметры прибора");
        let mut kind = self.device.kind;
        egui::ComboBox::from_label("Тип устройства")
            .selected_text(kind.as_str())
            .show_ui(ui, |ui| {
                for k in DeviceKind::ALL {
                    ui.selectable_value(&mut kind, k, k.as_str());
                }
            });
        if kind != self.device.kind {
            self.device = Device::new(self.device_name.clone(), kind);
            self.lab_fields.clear();
            self.lab_field_index = 0;
            self.quantum_plan = None;
            self.update_characteristics();
        }
        ui.text_edit_singleline(&mut self.device_name);
        egui::Grid::new("device_grid")
            .num_columns(2)
            .spacing(egui::vec2(8.0, 4.0))
            .show(ui, |ui| {
                num_field(ui, "epsilon_r", &mut self.device.epsilon_r);
                num_field(ui, "epsilon_r_ox", &mut self.device.epsilon_r_ox);
                num_field(
                    ui,
                    "μn [см²/В·с]",
                    &mut self.device.electron_mobility_cm2_vs,
                );
                num_field(ui, "μp [см²/В·с]", &mut self.device.hole_mobility_cm2_vs);
                num_field(ui, "Eg [эВ]", &mut self.device.bandgap_ev);
                num_field(ui, "N [см⁻³]", &mut self.device.doping_cm3);
                num_field(ui, "Tox [нм]", &mut self.device.tox_nm);
                num_field(ui, "W [мкм]", &mut self.device.width_um);
                num_field(ui, "L [мкм]", &mut self.device.length_um);
                num_field(ui, "Tbody [нм]", &mut self.device.body_thickness_nm);
                num_field(ui, "Tsub [мкм]", &mut self.device.substrate_thickness_um);
                num_field(ui, "T [K]", &mut self.device.temperature_k);
                ui.end_row();
            });
    }

    fn run_buttons_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Запуск расчётов");
        let kind = self.device.kind;
        let profile = device_run_profile(kind);
        // Кнопки подписаны алгоритмом, который уже реализован для семейства
        // (маршрутизатор A-9 выбирает решатель сам).
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(profile.characteristics_label)
                .on_hover_text(profile.characteristics_tag)
                .clicked()
            {
                self.run(&RunAction::Characteristics);
            }
            if profile.supports_fem {
                if ui.button("Тепло (FEM)").clicked() {
                    self.run(&RunAction::Thermal);
                }
                if ui.button("Электрика (FEM)").clicked() {
                    self.run(&RunAction::Electric);
                }
            }
            if profile.supports_quantum && ui.button("Quantum-Poisson (авто-схема)").clicked() {
                self.run(&RunAction::Quantum);
            }
        });
        if !profile.supports_fem {
            ui.label(
                RichText::new(
                    "A-1 FEM (тепло/электрика) не применим к memory-приборам: \
                     используйте A-4 state-ODE и поля переноса hopping/вакансий",
                )
                .small(),
            );
        }
        if profile.supports_memory_fields {
            ui.label(
                RichText::new(
                    "A-4 state-ODE рассчитывает петлю I–V памяти вместе с полями переноса \
                     hopping-тока и миграции вакансий",
                )
                .small(),
            );
        }
        if !profile.supports_quantum && !kind.is_memory() {
            ui.label(
                RichText::new(format!(
                    "Quantum-Poisson недоступен для семейства {kind} (реализован для MOS-группы и CAD custom)"
                ))
                .small(),
            );
        }
        if let Some(plan) = &self.quantum_plan {
            ui.label(
                RichText::new(format!(
                    "Схема Quantum: {} · {}",
                    plan.backend_label, plan.scheme_label
                ))
                .small(),
            );
            ui.label(RichText::new(&plan.reason).small());
        } else if profile.supports_quantum {
            ui.label(
                RichText::new(
                    "Quantum-Poisson: схема (2D/3D, сетка, CPU/GPU) выбирается автоматически по ресурсам ПК",
                )
                .small(),
            );
        }
        egui::Grid::new("op_grid")
            .num_columns(2)
            .spacing(egui::vec2(8.0, 4.0))
            .show(ui, |ui| {
            num_field(ui, "Vg [В]", &mut self.vg);
            num_field(ui, "Vd [В]", &mut self.vd);
            num_field(ui, "Id [А]", &mut self.id_a);
            ui.end_row();
        });
        ui.horizontal_wrapped(|ui| {
            if let Some(label) = profile.extraction_label {
                if ui
                    .button(label)
                    .on_hover_text(profile.extraction_tag)
                    .clicked()
                {
                    if let Err(e) = self.run_extraction() {
                        self.error = Some(e);
                    }
                }
            }
            if profile.supports_verilog_a && ui.button("Verilog-A модель (A-6)").clicked() {
                if let Err(e) = self.run_verilog_a() {
                    self.error = Some(e);
                }
            }
            if ui.button("Экспорт JSON кривых").clicked() {
                self.export_json();
            }
        });
        if profile.extraction_label.is_none() {
            ui.label(
                RichText::new(
                    "Для памяти компактная BSIM-экстракция не применяется — \
                     модель выгружается как Verilog-A (A-6)",
                )
                .small(),
            );
        }

        ui.separator();
        ui.heading("Данные измерений");
        ui.add(egui::TextEdit::singleline(&mut self.csv_path).hint_text("путь к CSV"));
        if ui.button("Импорт CSV").clicked() {
            self.import_csv();
        }
    }

    fn lab_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(330.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.device_header_ui(ui);
                    ui.separator();
                    self.run_buttons_ui(ui);
                    ui.separator();
                    let geometry = geometry_for_kind(self.device.kind);
                    geometry_preview_ui(ui, &geometry);
                    if ui.small_button("Применить геометрию к прибору").clicked()
                    {
                        self.device = geometry.apply_to_device(&self.device);
                        self.status = format!(
                            "Геометрия {} применена: тело {:.1} нм, слоёв {}",
                            geometry.kind,
                            self.device.body_thickness_nm,
                            geometry.layers.len()
                        );
                    }
                    ui.separator();
                    self.device_load_ui(ui);
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading("Результаты");
                let geometry = geometry_for_kind(self.device.kind);
                lab_3d_field_ui(
                    ui,
                    &geometry,
                    &self.lab_fields,
                    &mut self.lab_field_index,
                    &mut self.lab_view,
                    self.volume_gpu.as_ref(),
                );
                ui.separator();
                self.raytrace_ui(ui);
                ui.separator();
                if !self.characteristics.is_empty() {
                    egui::CollapsingHeader::new("Характеристики прибора")
                        .default_open(true)
                        .show(ui, |ui| {
                            egui::Grid::new("characteristics_grid")
                                .striped(true)
                                .num_columns(2)
                                .show(ui, |ui| {
                                    for (name, value) in &self.characteristics {
                                        ui.label(name);
                                        ui.label(RichText::new(value).strong());
                                        ui.end_row();
                                    }
                                });
                        });
                }
                if !self.metrics.is_empty() {
                    egui::CollapsingHeader::new("Метрики расчёта")
                        .default_open(false)
                        .show(ui, |ui| {
                            egui::Grid::new("metrics").striped(true).show(ui, |ui| {
                                for (k, v) in &self.metrics {
                                    ui.label(k);
                                    ui.label(format!("{v:.4e}"));
                                    ui.end_row();
                                }
                            });
                        });
                }
                self.results_plots_ui(ui, &mut Vec::new());
                ui.separator();
                self.export_ui(ui);
                if !self.output_text.is_empty() {
                    ui.separator();
                    ui.label("Экспорт / модель");
                    egui::ScrollArea::vertical()
                        .max_height(200.0_f32)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut self.output_text)
                                    .code_editor()
                                    .desired_rows(10),
                            );
                        });
                }
            });
        });
    }

    /// Кастомная RLC-нагрузка на выводе прибора (любое семейство): АЧХ
    /// импеданса и реактивная I–V по рассчитанной кривой. Кривые
    /// перестраиваются мгновенно при изменении R/C/L или после нового
    /// расчёта характеристик.
    fn device_load_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("RLC-нагрузка прибора");
        ui.small("Нагрузка включена последовательно с прибором; АЧХ и реактивная I–V перестраиваются сразу при изменении R/C/L или после нового расчёта.");
        if self.plots.is_empty() {
            ui.label(
                RichText::new("Сначала рассчитайте характеристики прибора.")
                    .weak()
                    .italics(),
            );
            return;
        }
        if self.device_load_curve >= self.plots.len() {
            self.device_load_curve = 0;
        }
        let labels: Vec<String> = self.plots.iter().map(|c| c.label.clone()).collect();
        let mut changed = false;
        egui::Grid::new("device_load_grid")
            .num_columns(2)
            .spacing(egui::vec2(8.0, 4.0))
            .show(ui, |ui| {
                ui.label("Кривая прибора");
                egui::ComboBox::from_id_source("device_load_curve")
                    .selected_text(labels[self.device_load_curve].clone())
                    .show_ui(ui, |ui| {
                        for (i, label) in labels.iter().enumerate() {
                            if ui
                                .selectable_value(&mut self.device_load_curve, i, label.clone())
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                ui.end_row();
                ui.label("R нагрузки [Ом]");
                if ui
                    .add(
                        egui::DragValue::new(&mut self.device_load.r_ohm)
                            .speed(50.0)
                            .clamp_range(0.0..=1.0e9),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();
                ui.label("C нагрузки [нФ]");
                if ui
                    .add(
                        egui::DragValue::new(&mut self.device_load.cap_nf)
                            .speed(0.5)
                            .clamp_range(0.0..=1.0e3),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();
                ui.label("L нагрузки [мкГн]");
                if ui
                    .add(
                        egui::DragValue::new(&mut self.device_load.ind_uh)
                            .speed(0.5)
                            .clamp_range(0.0..=1.0e6),
                    )
                    .changed()
                {
                    changed = true;
                }
                ui.end_row();
            });
        let curve = &self.plots[self.device_load_curve];
        let label = curve.label.clone();
        let xs = curve.x.clone();
        let ys = curve.y.clone();
        let sig = if xs.len() >= 2 {
            [xs[0], ys[0], *xs.last().unwrap(), *ys.last().unwrap()]
        } else {
            [0.0; 4]
        };
        let stale = self
            .device_load_preview
            .as_ref()
            .map_or(true, |p| p.source_sig != sig || p.curve_label != label);
        if xs.len() >= 2 && (changed || stale) {
            let v_min = xs[0].min(*xs.last().unwrap());
            let v_max = xs[0].max(*xs.last().unwrap());
            let y_lo = ys.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let y_hi = ys.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let r_dyn = if (y_hi - y_lo).abs() > 1e-30 {
                ((v_max - v_min) / (y_hi - y_lo)).abs().min(1e12)
            } else {
                0.0
            };
            let spectrum = load_spectrum(&self.device_load, r_dyn);
            let sweep = reactive_sweep_curve(&xs, &ys, &self.device_load, v_min, v_max);
            self.device_load_preview = Some(DeviceLoadPreview {
                curve_label: label,
                source_sig: sig,
                sweep,
                spectrum,
            });
        }
        if let Some(p) = &self.device_load_preview {
            ui.separator();
            ui.strong(format!("Реакция на нагрузку — {}", p.curve_label));
            if !p.sweep.i_forward_a.is_empty() {
                let iv_f: PlotPoints = p
                    .sweep
                    .v_drive
                    .iter()
                    .zip(p.sweep.i_forward_a.iter())
                    .map(|(&v, &i)| [v, i * 1e6])
                    .collect();
                let iv_b: PlotPoints = p
                    .sweep
                    .v_drive
                    .iter()
                    .rev()
                    .zip(p.sweep.i_backward_a.iter())
                    .map(|(&v, &i)| [v, i * 1e6])
                    .collect();
                Plot::new("device_load_iv")
                    .height(160.0)
                    .legend(Legend::default())
                    .x_axis_label("U драйвера [В]")
                    .y_axis_label("ток I [мкА]")
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(iv_f).name("прямой ход"));
                        plot_ui.line(Line::new(iv_b).name("обратный ход"));
                    });
                let z_pts: PlotPoints = p
                    .spectrum
                    .freq_hz
                    .iter()
                    .zip(p.spectrum.z_mag_ohm.iter())
                    .map(|(&f, &z)| [f.log10(), z.max(1e-3).log10()])
                    .collect();
                Plot::new("device_load_z")
                    .height(120.0)
                    .x_axis_label("lg f [Гц]")
                    .y_axis_label("lg|Z| [Ом]")
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(z_pts).name("|Z| нагрузки"));
                    });
                let ph_pts: PlotPoints = p
                    .spectrum
                    .freq_hz
                    .iter()
                    .zip(p.spectrum.z_phase_deg.iter())
                    .map(|(&f, &ph)| [f.log10(), ph])
                    .collect();
                Plot::new("device_load_phase")
                    .height(120.0)
                    .include_y(-90.0)
                    .include_y(90.0)
                    .x_axis_label("lg f [Гц]")
                    .y_axis_label("фаза [град]")
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(ph_pts).name("arg Z"));
                    });
                ui.small(format!(
                    "резонанс {:.2e} Гц; τ = {:.2e} с",
                    p.spectrum.resonance_hz, p.spectrum.tau_s
                ));
            }
        }
    }

    // ------------------------------------------------------------------
    // UI: графики результатов
    // ------------------------------------------------------------------

    /// Графики результатов: отдельный Plot на каждую группу кривых
    /// (Id–Vg, Id–Vd, Cgg, память, профили) с подписями осей — как в
    /// matplotlib-версии master. Смешение кривых с разными единицами на одной
    /// шкале (старый единый график) делало большинство кривых невидимыми.
    /// Для Id–Vg добавляется логарифмический график подпороговой области.
    /// `rects` — список (id группы, выделенный прямоугольник) для тестов.
    fn results_plots_ui(&self, ui: &mut egui::Ui, rects: &mut Vec<(String, egui::Rect)>) {
        if self.plots.is_empty() {
            ui.label(
                RichText::new("Графики появятся после расчёта характеристик.")
                    .weak()
                    .italics(),
            );
            return;
        }
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (idx, curve) in self.plots.iter().enumerate() {
            if let Some(group) = groups.iter_mut().find(|(kind, _)| *kind == curve.kind) {
                group.1.push(idx);
            } else {
                groups.push((curve.kind.clone(), vec![idx]));
            }
        }
        for (kind, indices) in &groups {
            let first = &self.plots[indices[0]];
            let (title, x_label, y_label) = curve_group_meta(kind, first);
            let plot_title = if indices.len() > 1 {
                title
            } else {
                first.label.clone()
            };
            ui.label(RichText::new(plot_title).strong());
            let plot = Plot::new(format!("plot_{kind}"))
                .height(300.0_f32)
                .legend(Legend::default())
                .x_axis_label(x_label)
                .y_axis_label(y_label);
            let response = plot.show(ui, |plot_ui| {
                for &i in indices {
                    let curve = &self.plots[i];
                    let points: Vec<[f64; 2]> = curve
                        .x
                        .iter()
                        .zip(curve.y.iter())
                        .filter(|(x, y)| x.is_finite() && y.is_finite())
                        .map(|(&x, &y)| [x, y])
                        .collect();
                    if points.is_empty() {
                        continue;
                    }
                    plot_ui.line(Line::new(PlotPoints::from(points)).name(curve.label.clone()));
                }
            });
            rects.push((kind.clone(), response.response.rect));
            if kind == "idvg" {
                let log_lines: Vec<(String, Vec<[f64; 2]>)> = indices
                    .iter()
                    .filter_map(|&i| {
                        let curve = &self.plots[i];
                        let points: Vec<[f64; 2]> = curve
                            .x
                            .iter()
                            .zip(curve.y.iter())
                            .filter(|(x, y)| x.is_finite() && y.is_finite() && **y > 1e-30)
                            .map(|(&x, &y)| [x, y.log10()])
                            .collect();
                        if points.is_empty() {
                            None
                        } else {
                            Some((curve.label.clone(), points))
                        }
                    })
                    .collect();
                if !log_lines.is_empty() {
                    ui.label(RichText::new("Id–Vg (логарифмическая шкала)").strong());
                    let log_response = Plot::new(format!("plot_{kind}_log"))
                        .height(300.0_f32)
                        .legend(Legend::default())
                        .x_axis_label("Vg [В]")
                        .y_axis_label("log₁₀(Id) [А]")
                        .show(ui, |plot_ui| {
                            for (name, points) in log_lines {
                                plot_ui.line(Line::new(PlotPoints::from(points)).name(name));
                            }
                        });
                    rects.push((format!("{kind}_log"), log_response.response.rect));
                }
            }
            ui.add_space(8.0);
        }
    }

    // ------------------------------------------------------------------
    // UI: операции
    // ------------------------------------------------------------------

    fn operations_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<i64> = None;
        let mut create_new = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(280.0);
                ui.heading("Операции");
                if ui.button("Новая операция").clicked() {
                    create_new = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for op in &self.operations {
                        let selected = self.selected_op == Some(op.id);
                        let text = format!(
                            "#{} {} [{} · {} · материал: {}]",
                            op.id,
                            op.name,
                            op.kind,
                            tech::operation_category_label(&op.category),
                            op.material_name()
                        );
                        if ui.selectable_label(selected, text).clicked() {
                            to_select = Some(op.id);
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading(if self.selected_op.is_some() {
                    "Редактирование операции"
                } else {
                    "Новая операция"
                });
                egui::Grid::new("op_form_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Название");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.op_form.name).desired_width(360.0),
                        );
                        ui.end_row();
                        ui.label("Группа");
                        egui::ComboBox::from_id_source("op_category_combo")
                            .selected_text(tech::operation_category_label(&self.op_form.category))
                            .show_ui(ui, |ui| {
                                for c in OPERATION_CATEGORIES {
                                    ui.selectable_value(
                                        &mut self.op_form.category,
                                        c.to_string(),
                                        tech::operation_category_label(c),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Тип");
                        egui::ComboBox::from_id_source("op_kind_combo")
                            .selected_text(tech::operation_kind_label(&self.op_form.kind))
                            .show_ui(ui, |ui| {
                                for k in OPERATION_KINDS {
                                    ui.selectable_value(
                                        &mut self.op_form.kind,
                                        k.to_string(),
                                        format!("{k} — {}", tech::operation_kind_label(k)),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Материал");
                        let mat_label = self
                            .op_form
                            .material_id
                            .and_then(|id| self.materials.iter().find(|m| m.id == id))
                            .map(|m| format!("#{} {} ({})", m.id, m.name, m.slug))
                            .unwrap_or_else(|| "— без материала —".into());
                        egui::ComboBox::from_id_source("op_material_combo")
                            .selected_text(mat_label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.op_form.material_id,
                                    None,
                                    "— без материала —",
                                );
                                for m in &self.materials {
                                    ui.selectable_value(
                                        &mut self.op_form.material_id,
                                        Some(m.id),
                                        format!(
                                            "#{} {} [{}] εr={:.1}, Eg={:.2}, μn={:.0}, k={:.0}",
                                            m.id,
                                            m.name,
                                            m.kind,
                                            m.epsilon_r,
                                            m.bandgap_ev,
                                            m.electron_mobility_cm2_vs,
                                            m.thermal_conductivity_w_mk
                                        ),
                                    );
                                }
                            });
                        ui.end_row();
                        num_field(ui, "T [°C]", &mut self.op_form.temperature_c);
                        num_field(ui, "Время [мин]", &mut self.op_form.duration_min);
                        num_field(ui, "Доза [см⁻²]", &mut self.op_form.dose_cm2);
                        num_field(ui, "Энергия [кэВ]", &mut self.op_form.energy_kev);
                        ui.label("Примечания");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.op_form.notes)
                                .desired_width(360.0),
                        );
                        ui.end_row();
                    });
                ui.horizontal(|ui| {
                    if ui.button("Создать").clicked() {
                        self.save_operation(false);
                    }
                    if ui.button("Обновить").clicked() {
                        self.save_operation(true);
                    }
                    if ui.button("Удалить").clicked() {
                        self.delete_operation();
                    }
                });
            });
        });
        if let Some(id) = to_select {
            self.select_operation(id);
        }
        if create_new {
            self.selected_op = None;
            self.op_form = OperationForm::default();
        }
    }

    // ------------------------------------------------------------------
    // UI: маршруты
    // ------------------------------------------------------------------

    fn routes_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<i64> = None;
        let mut create_new = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(300.0);
                ui.heading("Маршруты (подложки 25–450 мм)");
                if ui.button("Новый маршрут").clicked() {
                    create_new = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for route in &self.routes {
                        let selected = self.selected_route == Some(route.id);
                        let text = format!(
                            "#{} {} · {:.0} мм · {}",
                            route.id, route.name, route.diameter_mm, route.device_kind
                        );
                        if ui.selectable_label(selected, text).clicked() {
                            to_select = Some(route.id);
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading(if self.selected_route.is_some() {
                    "Редактирование маршрута"
                } else {
                    "Новый маршрут"
                });
                egui::Grid::new("route_form_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Название");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.route_form.name)
                                .desired_width(360.0),
                        );
                        ui.end_row();
                        ui.label("Подложка");
                        let current_label = self
                            .presets
                            .iter()
                            .find(|p| p.id == self.route_form.substrate_size_id)
                            .map(|p| p.label.clone())
                            .unwrap_or_else(|| "—".into());
                        egui::ComboBox::from_id_source("route_substrate_combo")
                            .selected_text(current_label)
                            .show_ui(ui, |ui| {
                                for preset in &self.presets {
                                    ui.selectable_value(
                                        &mut self.route_form.substrate_size_id,
                                        preset.id.clone(),
                                        format!("{} · {}", preset.label, preset.tech_node),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Семейство прибора");
                        let selected_kind = if self.route_form.device_kind.trim().is_empty() {
                            format!(
                                "по подложке ({})",
                                self.presets
                                    .iter()
                                    .find(|p| p.id == self.route_form.substrate_size_id)
                                    .map(|p| p.device_kind.as_str())
                                    .unwrap_or("planar_mosfet")
                            )
                        } else {
                            self.route_form.device_kind.clone()
                        };
                        egui::ComboBox::from_id_source("route_device_kind_combo")
                            .selected_text(selected_kind)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.route_form.device_kind,
                                    String::new(),
                                    "по подложке",
                                );
                                for kind in DeviceKind::ALL {
                                    ui.selectable_value(
                                        &mut self.route_form.device_kind,
                                        kind.as_str().to_string(),
                                        kind.as_str(),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Пластин в партии");
                        ui.add(
                            egui::DragValue::new(&mut self.route_form.wafer_count)
                                .speed(1)
                                .clamp_range(1..=1000),
                        );
                        ui.end_row();
                        ui.label("Описание");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.route_form.description)
                                .desired_width(360.0),
                        );
                        ui.end_row();
                    });

                ui.separator();
                ui.label("Шаги маршрута:");
                let mut remove_at: Option<usize> = None;
                let mut move_up: Option<usize> = None;
                let mut move_down: Option<usize> = None;
                egui::ScrollArea::vertical()
                    .max_height(200.0)
                    .show(ui, |ui| {
                    for (idx, op_id) in self.route_form.operation_ids.iter().enumerate() {
                        let label = self
                            .operations
                            .iter()
                            .find(|o| o.id == *op_id)
                            .map(|o| format!("{}. {} [{}]", idx + 1, o.name, o.kind))
                                .unwrap_or_else(|| {
                                    format!("{}. удалённая операция #{op_id}", idx + 1)
                                });
                        ui.horizontal(|ui| {
                            ui.label(label);
                            if ui.small_button("↑").clicked() && idx > 0 {
                                move_up = Some(idx);
                            }
                            if ui.small_button("↓").clicked() {
                                move_down = Some(idx);
                            }
                            if ui.small_button("✖").clicked() {
                                remove_at = Some(idx);
                            }
                        });
                    }
                });
                if let Some(idx) = remove_at {
                    self.route_form.operation_ids.remove(idx);
                }
                if let Some(idx) = move_up {
                    self.route_form.operation_ids.swap(idx, idx - 1);
                }
                if let Some(idx) = move_down {
                    if idx + 1 < self.route_form.operation_ids.len() {
                        self.route_form.operation_ids.swap(idx, idx + 1);
                    }
                }
                ui.horizontal(|ui| {
                    let selected_label = self
                        .operations
                        .iter()
                        .find(|o| o.id == self.route_step_op)
                        .map(|o| format!("{} [{}]", o.name, o.kind))
                        .unwrap_or_else(|| "выберите операцию".into());
                    egui::ComboBox::from_id_source("route_add_op_combo")
                        .selected_text(selected_label)
                        .show_ui(ui, |ui| {
                            for op in &self.operations {
                                ui.selectable_value(
                                    &mut self.route_step_op,
                                    op.id,
                                    format!("{} [{}]", op.name, op.kind),
                                );
                            }
                        });
                    if ui.button("Добавить шаг").clicked() && self.route_step_op != 0 {
                        self.route_form.operation_ids.push(self.route_step_op);
                    }
                });

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Создать").clicked() {
                        self.save_route(false);
                    }
                    if ui.button("Обновить").clicked() {
                        self.save_route(true);
                    }
                    if ui.button("Удалить").clicked() {
                        self.delete_route();
                    }
                });
            });
        });
        if let Some(id) = to_select {
            self.select_route(id);
        }
        if create_new {
            self.selected_route = None;
            self.route_form = RouteForm::default();
        }
    }

    // ------------------------------------------------------------------
    // UI: партии
    // ------------------------------------------------------------------

    fn batches_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<i64> = None;
        let mut create_new = false;
        let mut submit_batch: Option<i64> = None;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(320.0);
                ui.heading("Партии на кремниевых подложках");
                if ui.button("Новая партия").clicked() {
                    create_new = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for batch in &self.batches {
                        let selected = self.selected_batch == Some(batch.id);
                        let text = format!(
                            "#{} {} · {:.0} мм · {} шт. · {}",
                            batch.id, batch.lot, batch.diameter_mm, batch.wafer_count, batch.status
                        );
                        if ui.selectable_label(selected, text).clicked() {
                            to_select = Some(batch.id);
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading(if self.selected_batch.is_some() {
                    "Редактирование партии"
                } else {
                    "Новая партия"
                });
                egui::Grid::new("batch_form_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Lot / номер партии");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.batch_form.lot)
                                .desired_width(300.0),
                        );
                        ui.end_row();
                        ui.label("Маршрут");
                        let route_label = self
                            .routes
                            .iter()
                            .find(|r| r.id == self.batch_form.route_id)
                            .map(|r| format!("#{} {} ({:.0} мм)", r.id, r.name, r.diameter_mm))
                            .unwrap_or_else(|| "выберите маршрут".into());
                        egui::ComboBox::from_id_source("batch_route_combo")
                            .selected_text(route_label)
                            .show_ui(ui, |ui| {
                                for route in &self.routes {
                                    ui.selectable_value(
                                        &mut self.batch_form.route_id,
                                        route.id,
                                        format!(
                                            "#{} {} · {:.0} мм · {}",
                                            route.id,
                                            route.name,
                                            route.diameter_mm,
                                            route.device_kind
                                        ),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Пластин");
                        ui.add(
                            egui::DragValue::new(&mut self.batch_form.wafer_count)
                                .speed(1)
                                .clamp_range(1..=1000),
                        );
                        ui.end_row();
                        ui.label("Подложка");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.batch_form.substrate)
                                .desired_width(300.0),
                        );
                        ui.end_row();
                    });
                ui.horizontal(|ui| {
                    if ui.button("Создать").clicked() {
                        self.save_batch(false);
                    }
                    if ui.button("Обновить").clicked() {
                        self.save_batch(true);
                    }
                    if ui.button("Удалить").clicked() {
                        self.delete_batch();
                    }
                    if ui.button("Загрузить джобу в Jenkins").clicked() {
                        submit_batch = self.selected_batch;
                    }
                });
            });
        });
        if let Some(id) = to_select {
            self.select_batch(id);
        }
        if create_new {
            self.selected_batch = None;
            self.batch_form = BatchForm::default();
            if let Some(first) = self.routes.first() {
                self.batch_form.route_id = first.id;
                self.batch_form.wafer_count = first.wafer_count;
            }
        }
        if let Some(batch_id) = submit_batch {
            self.submit_job(batch_id);
        }
    }

    // ------------------------------------------------------------------
    // UI: джобы
    // ------------------------------------------------------------------

    fn status_color(status: &str) -> egui::Color32 {
        match status {
            "success" => egui::Color32::from_rgb(60, 170, 90),
            "failed" => egui::Color32::RED,
            "running" => egui::Color32::from_rgb(220, 170, 40),
            "queued" => egui::Color32::from_rgb(120, 160, 220),
            _ => egui::Color32::GRAY,
        }
    }

    fn jobs_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<i64> = None;
        let mut rerun = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(300.0);
                ui.heading("Джобы (Jenkins-очередь)");
                if ui.button("Перезапустить выбранную").clicked() {
                    rerun = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for job in &self.jobs {
                        let selected = self.selected_job == Some(job.id);
                        let text =
                            format!("#{} {} · {}", job.id, job.name, job.status.to_uppercase());
                        let label = RichText::new(text).color(Self::status_color(&job.status));
                        if ui.selectable_label(selected, label).clicked() {
                            to_select = Some(job.id);
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                if let Some(job_id) = self.selected_job {
                    if let Some(job) = self.jobs.iter().find(|j| j.id == job_id) {
                        ui.heading(format!("Джоба #{} — {}", job.id, job.name));
                        ui.label(format!(
                            "Партия: #{} · Маршрут: #{}",
                            job.batch_id, job.route_id
                        ));
                        ui.label(
                            RichText::new(format!("Статус: {}", job.status.to_uppercase()))
                                .color(Self::status_color(&job.status)),
                        );
                        if !job.jenkins_url.is_empty() {
                            ui.label(format!("Jenkins: {}", job.jenkins_url));
                        }
                    }
                    ui.separator();
                    ui.label("Лог джобы");
                    egui::ScrollArea::vertical()
                        .max_height(220.0)
                        .show(ui, |ui| {
                        let mut log_text = String::new();
                        for line in &self.job_logs {
                                log_text.push_str(&format!(
                                    "[{}] {:<5} {}\n",
                                    line.ts, line.level, line.message
                                ));
                        }
                        let mut view = log_text;
                        ui.add(
                            egui::TextEdit::multiline(&mut view)
                                .code_editor()
                                .desired_width(f32::INFINITY)
                                .desired_rows(12),
                        );
                    });
                    ui.separator();
                    ui.label("Артефакты (Verilog-A / SPICE)");
                    let mut artifact_click: Option<i64> = None;
                    for art in &self.job_artifacts {
                        let selected = self.selected_artifact == Some(art.id);
                        let text = format!("[{}] {} → {}", art.kind, art.filename, art.path);
                        if ui.selectable_label(selected, text).clicked() {
                            artifact_click = Some(art.id);
                        }
                    }
                    if let Some(id) = artifact_click {
                        self.selected_artifact = Some(id);
                    }
                    let content = self
                        .selected_artifact
                        .and_then(|id| self.job_artifacts.iter().find(|a| a.id == id))
                        .or_else(|| self.job_artifacts.first())
                        .map(|a| a.content.clone())
                        .unwrap_or_default();
                    if !content.is_empty() {
                        let mut view = content;
                        egui::ScrollArea::vertical()
                            .max_height(260.0)
                            .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut view)
                                    .code_editor()
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(16),
                            );
                        });
                    }
                } else {
                    ui.label("Выберите джобу слева.");
                }
            });
        });
        if let Some(id) = to_select {
            self.select_job(id);
        }
        if rerun {
            self.rerun_job();
        }
    }

    // ------------------------------------------------------------------
    // UI: расчёт пластины / уединённого элемента
    // ------------------------------------------------------------------

    fn run_calc(&mut self) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let Some(route_id) = self.calc_route_id else {
            self.error = Some("Выберите маршрут".into());
            return;
        };
        let route = match store.get_route(route_id) {
            Ok(Some(r)) => r,
            Ok(None) => {
                self.error = Some(format!("Маршрут #{route_id} не найден"));
                return;
            }
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let steps = match store.route_steps(route_id) {
            Ok(s) => s,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let batch = match self
            .calc_batch_id
            .and_then(|id| store.get_batch(id).ok().flatten())
            .or_else(|| {
                self.batches
                    .iter()
                    .find(|b| b.route_id == route_id)
                    .cloned()
            }) {
            Some(b) => b,
            None => {
                let diameter = self
                    .presets
                    .iter()
                    .find(|p| p.id == route.substrate_size_id)
                    .map(|p| p.diameter_mm)
                    .unwrap_or(100.0);
                Batch {
                    id: 0,
                    lot: format!("CALC-{}", route_id),
                    route_id: route_id,
                    wafer_count: route.wafer_count.max(1),
                    substrate: "Si (100)".into(),
                    route_name: route.name.clone(),
                    diameter_mm: diameter,
                    status: "calc".into(),
                    created_at: 0,
                    updated_at: 0,
                }
            }
        };
        let die_w = self.calc_die_w.max(0.01);
        let die_h = self.calc_die_h.max(0.01);
        let params = tech::WaferParams {
            die_width_mm: die_w,
            die_height_mm: die_h,
            edge_exclusion_mm: self.calc_edge.max(0.0),
            defect_density_cm2: self.calc_defects.max(0.0),
            ..tech::WaferParams::default()
        };
        let materials = store.list_materials().unwrap_or_default();
        let presets = store.list_substrate_presets().unwrap_or_default();
        match tech::simulate_wafer_with_presets(
            &route, &batch, &steps, &params, &materials, &presets,
        ) {
            Ok(wafer) => {
                let element = wafer.element.clone();
                self.status = format!(
                    "Пластина {} мм: {} кристаллов, годных {} ({:.2}%), партия {:.1} ч; элемент: Tox={:.2} нм, xj={:.1} нм",
                    wafer.diameter_mm,
                    wafer.dies_per_wafer,
                    wafer.good_dies_per_wafer,
                    wafer.yield_pct,
                    wafer.lot_time_hours,
                    element.final_tox_nm,
                    element.junction_depth_nm
                );
                self.error = None;
                self.calc_wafer = Some(wafer);
                self.calc_element = Some(element);
            }
            Err(e) => {
                self.error = Some(e.to_string());
                self.status = format!("Ошибка расчёта: {e}");
            }
        }
    }

    fn calc_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Расчёт всей пластины и уединённого элемента");
        ui.horizontal_wrapped(|ui| {
            ui.label("Маршрут:");
            let selected_route = self
                .calc_route_id
                .and_then(|id| self.routes.iter().find(|r| r.id == id))
                .map(|r| format!("#{} {}", r.id, r.name))
                .unwrap_or_else(|| "—".into());
            egui::ComboBox::from_id_source("calc_route")
                .selected_text(selected_route)
                .show_ui(ui, |ui| {
                    for r in &self.routes {
                        ui.selectable_value(
                            &mut self.calc_route_id,
                            Some(r.id),
                            format!("#{} {} ({} мм)", r.id, r.name, r.device_kind),
                        );
                    }
                });
            ui.label("Партия:");
            let selected_batch = self
                .calc_batch_id
                .and_then(|id| self.batches.iter().find(|b| b.id == id))
                .map(|b| {
                    format!(
                        "#{} {} ({} мм × {})",
                        b.id, b.lot, b.diameter_mm, b.wafer_count
                    )
                })
                .unwrap_or_else(|| "авто".into());
            egui::ComboBox::from_id_source("calc_batch")
                .selected_text(selected_batch)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.calc_batch_id, None, "авто (по маршруту)");
                    for b in &self.batches {
                        ui.selectable_value(
                            &mut self.calc_batch_id,
                            Some(b.id),
                            format!(
                                "#{} {} ({} мм × {})",
                                b.id, b.lot, b.diameter_mm, b.wafer_count
                            ),
                        );
                    }
                });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Кристалл, мм:");
            ui.add(
                egui::DragValue::new(&mut self.calc_die_w)
                    .speed(0.05)
                    .clamp_range(0.05..=100.0),
            );
            ui.label("×");
            ui.add(
                egui::DragValue::new(&mut self.calc_die_h)
                    .speed(0.05)
                    .clamp_range(0.05..=100.0),
            );
            ui.label("Edge exclusion, мм:");
            ui.add(
                egui::DragValue::new(&mut self.calc_edge)
                    .speed(0.1)
                    .clamp_range(0.0..=50.0),
            );
            ui.label("Дефектность, см⁻²:");
            ui.add(
                egui::DragValue::new(&mut self.calc_defects)
                    .speed(0.005)
                    .clamp_range(0.0..=10.0)
                    .max_decimals(4),
            );
            if ui.button("Рассчитать").clicked() {
                self.run_calc();
            }
        });
        ui.separator();
        self.yield_mc_ui(ui);
        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| {
            if let Some(wafer) = &self.calc_wafer {
                ui.heading(format!(
                    "Пластина Ø{:.0} мм (рабочая область Ø{:.1} мм) · {} × {}",
                    wafer.diameter_mm, wafer.usable_diameter_mm, wafer.wafer_count, "кристаллов"
                ));
                egui::Grid::new("calc_wafer_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(12.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Кристалл");
                        ui.label(format!(
                            "{:.2} × {:.2} мм ({:.3} мм²)",
                            wafer.die_width_mm, wafer.die_height_mm, wafer.die_area_mm2
                        ));
                        ui.end_row();
                        ui.label("Кристаллов на пластине");
                        ui.label(format!(
                            "{} (использование площади {:.1}%)",
                            wafer.dies_per_wafer, wafer.area_utilization_pct
                        ));
                        ui.end_row();
                        ui.label("Дефектов на пластину");
                        ui.label(format!("{}", wafer.defect_count));
                        ui.end_row();
                        ui.label("Проверка годных (CP)");
                        ui.label(format!(
                            "годных {} / негодных {} → выход {:.2}% (Пуассон: {:.2}%)",
                            wafer.map_good,
                            wafer.map_failed,
                            wafer.yield_pct,
                            wafer.poisson_yield_pct
                        ));
                        ui.end_row();
                        ui.label("Партия: годных / всего");
                        ui.label(format!(
                            "{} / {} (брак {})",
                            wafer.good_dies_lot, wafer.gross_dies_lot, wafer.failed_dies_lot
                        ));
                        ui.end_row();
                        ui.label("Толщина оксида");
                        ui.label(format!(
                            "средняя {:.3} нм, мин {:.3}, макс {:.3}, неоднородность {:.2}%",
                            wafer.mean_tox_nm,
                            wafer.min_tox_nm,
                            wafer.max_tox_nm,
                            wafer.uniformity_pct
                        ));
                        ui.end_row();
                        for z in &wafer.zones {
                            ui.label(format!(
                                "Зона {} ({:.1}–{:.1} мм)",
                                z.label, z.radius_from_mm, z.radius_to_mm
                            ));
                            ui.label(format!("Tox средняя {:.3} нм", z.mean_tox_nm));
                            ui.end_row();
                        }
                        ui.label("Слоёв литографии");
                        ui.label(format!("{}", wafer.mask_layers));
                        ui.end_row();
                        ui.label("Время обработки");
                        ui.label(format!(
                            "{:.1} мин/пластина, партия {:.1} ч",
                            wafer.per_wafer_time_min, wafer.lot_time_hours
                        ));
                        ui.end_row();
                        ui.label("Thermal budget");
                        ui.label(format!(
                            "{:.3} мин при 1000 °C",
                            wafer.thermal_budget_min_1000c
                        ));
                        ui.end_row();
                    });

                ui.label("Карта годных кристаллов (G — годный, X — брак, . — вне зоны):");
                egui::ScrollArea::both().max_height(240.0).show(ui, |ui| {
                    let mut map_text = wafer.map_lines.join("\n");
                    ui.add(
                        egui::TextEdit::multiline(&mut map_text)
                            .code_editor()
                            .desired_width(f32::INFINITY),
                    );
                });
            } else {
                ui.label("Выберите маршрут и нажмите «Рассчитать».");
            }

            if let Some(element) = &self.calc_element {
                ui.separator();
                ui.heading(format!(
                    "Уединённый элемент: {} ({}) · маршрут '{}'",
                    element.device_name, element.device_kind, element.route_name
                ));
                egui::Grid::new("calc_element_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(12.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Финальная геометрия");
                        ui.label(format!(
                            "L={:.4} мкм, W={:.3} мкм, Tox={:.3} нм, N={:.2e} см⁻³",
                            element.final_length_um,
                            element.final_width_um,
                            element.final_tox_nm,
                            element.final_doping_cm3
                        ));
                        ui.end_row();
                        ui.label("Глубина p-n перехода");
                        ui.label(format!("{:.1} нм", element.junction_depth_nm));
                        ui.end_row();
                        ui.label("Thermal budget");
                        ui.label(format!(
                            "{:.3} мин при 1000 °C",
                            element.total_thermal_budget_min_1000c
                        ));
                        ui.end_row();
                        ui.label("Подложка после backgrinding");
                        ui.label(format!("{:.1} мкм", element.final_substrate_thickness_um));
                        ui.end_row();
                        if let Some(imp) = &element.implant {
                            ui.label("Имплантация (LSS)");
                            ui.label(format!(
                                "E={:.0} кэВ, dose={:.2e} см⁻², Rp={:.1} нм, ΔRp={:.1} нм",
                                imp.energy_kev, imp.dose_cm2, imp.rp_nm, imp.straggle_nm
                            ));
                            ui.end_row();
                        }
                    });
                ui.label("Пошаговая физическая модель:");
                egui::ScrollArea::vertical()
                    .id_source("calc_steps_scroll")
                    .max_height(300.0)
                    .show(ui, |ui| {
                        for step in &element.steps {
                            ui.label(format!(
                                "{}. {} [{}] — {}",
                                step.position + 1,
                                step.name,
                                step.kind,
                                step.effect_note
                            ));
                        }
                    });
            }
        });
    }

    // ------------------------------------------------------------------
    // UI: материалы
    // ------------------------------------------------------------------

    fn save_material(&mut self, update: bool) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let input = self.material_form.to_input();
        let result = if update {
            match self.selected_material {
                Some(id) => store.update_material(id, &input),
                None => Err(tech::TechError::Validation("Материал не выбран".into())),
            }
        } else {
            store.create_material(&input)
        };
        match result {
            Ok(m) => {
                self.status = format!("Материал #{} сохранён: {}", m.id, m.name);
                self.selected_material = Some(m.id);
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn delete_material(&mut self) {
        let (Some(store), Some(id)) = (self.store.as_ref(), self.selected_material) else {
            return;
        };
        match store.delete_material(id) {
            Ok(()) => {
                self.status = format!("Материал #{id} удалён");
                self.selected_material = None;
                self.material_form = MaterialForm::default();
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn materials_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<i64> = None;
        let mut create_new = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(320.0);
                ui.heading("Каталог материалов");
                if ui.button("Новый материал").clicked() {
                    create_new = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for m in &self.materials {
                        let selected = self.selected_material == Some(m.id);
                        let text = format!(
                            "#{} {} [{}] εr={:.1} Eg={:.2} k={:.0}",
                            m.id,
                            m.name,
                            m.slug,
                            m.epsilon_r,
                            m.bandgap_ev,
                            m.thermal_conductivity_w_mk
                        );
                        if ui.selectable_label(selected, text).clicked() {
                            to_select = Some(m.id);
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading(if self.selected_material.is_some() {
                    "Редактирование материала"
                } else {
                    "Новый материал"
                });
                egui::Grid::new("material_form_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Slug");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.material_form.slug)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        ui.label("Название");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.material_form.name)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        ui.label("Тип");
                        egui::ComboBox::from_id_source("material_kind_combo")
                            .selected_text(self.material_form.kind.clone())
                            .show_ui(ui, |ui| {
                                for k in MATERIAL_KINDS {
                                    ui.selectable_value(
                                        &mut self.material_form.kind,
                                        k.to_string(),
                                        k,
                                    );
                                }
                            });
                        ui.end_row();
                        num_field(ui, "Eg [эВ]", &mut self.material_form.bandgap_ev);
                        num_field(ui, "εr", &mut self.material_form.epsilon_r);
                        num_field(
                            ui,
                            "μn [см²/В·с]",
                            &mut self.material_form.electron_mobility_cm2_vs,
                        );
                        num_field(
                            ui,
                            "μp [см²/В·с]",
                            &mut self.material_form.hole_mobility_cm2_vs,
                        );
                        num_field(
                            ui,
                            "k тепл. [Вт/м·К]",
                            &mut self.material_form.thermal_conductivity_w_mk,
                        );
                        num_field(ui, "CTE [ppm/К]", &mut self.material_form.cte_ppm_k);
                        ui.label("Примечания");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.material_form.notes)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                    });
                ui.horizontal(|ui| {
                    if ui.button("Создать").clicked() {
                        self.save_material(false);
                    }
                    if ui.button("Обновить").clicked() {
                        self.save_material(true);
                    }
                    if ui.button("Удалить").clicked() {
                        self.delete_material();
                    }
                });
            });
        });
        if let Some(id) = to_select {
            self.selected_material = Some(id);
            if let Some(m) = self.materials.iter().find(|m| m.id == id) {
                self.material_form = MaterialForm::from_material(m);
            }
        }
        if create_new {
            self.selected_material = None;
            self.material_form = MaterialForm::default();
        }
    }

    // ------------------------------------------------------------------
    // UI: PDK для топологических САПР
    // ------------------------------------------------------------------

    fn generate_pdk_ui(&mut self) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let Some(route_id) = self.pdk_route_id else {
            self.error = Some("Выберите маршрут для PDK".into());
            return;
        };
        let route = match store.get_route(route_id) {
            Ok(Some(r)) => r,
            Ok(None) => {
                self.error = Some(format!("Маршрут #{route_id} не найден"));
                return;
            }
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let steps = match store.route_steps(route_id) {
            Ok(s) => s,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let batch = self
            .batches
            .iter()
            .find(|b| b.route_id == route_id)
            .cloned()
            .or_else(|| {
                let diameter = self
                    .presets
                    .iter()
                    .find(|p| p.id == route.substrate_size_id)
                    .map(|p| p.diameter_mm)
                    .unwrap_or(100.0);
                Some(Batch {
                    id: 0,
                    lot: format!("PDK-{route_id}"),
                    route_id,
                    route_name: route.name.clone(),
                    diameter_mm: diameter,
                    wafer_count: route.wafer_count.max(1),
                    substrate: "material".into(),
                    status: "pdk".into(),
                    created_at: 0,
                    updated_at: 0,
                })
            });
        let Some(batch) = batch else {
            self.error = Some("Не удалось подготовить партию".into());
            return;
        };
        let materials = store.list_materials().unwrap_or_default();
        let presets = store.list_substrate_presets().unwrap_or_default();
        let element =
            match tech::simulate_element_with_presets(&route, &batch, &steps, &materials, &presets)
            {
            Ok(e) => e,
            Err(e) => {
                self.error = Some(e.to_string());
                return;
            }
        };
        let layers = store.list_pdk_layers().unwrap_or_default();
        match tech::generate_pdk_with_layers(self.pdk_target, &element.device, &route, &layers) {
            Ok(bundle) => {
                let dir = match bundle.write_to(format!("data/pdk/route{route_id}")) {
                    Ok(d) => d.display().to_string(),
                    Err(e) => {
                        self.error = Some(e.to_string());
                        return;
                    }
                };
                self.status = format!("{} → {}", tech::pdk_summary(&bundle), dir);
                self.pdk_dir = dir;
                self.pdk_selected_file = Some(0);
                self.pdk_bundle = Some(bundle);
                self.error = None;
            }
            Err(e) => {
                self.error = Some(e.to_string());
                self.status = format!("Ошибка PDK: {e}");
            }
        }
    }

    fn save_layer(&mut self, update: bool) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let input = self.layer_form.to_input();
        let result = if update {
            match self.selected_layer {
                Some(id) => store.update_pdk_layer(id, &input),
                None => Err(tech::TechError::Validation("Слой PDK не выбран".into())),
            }
        } else {
            store.create_pdk_layer(&input)
        };
        match result {
            Ok(l) => {
                self.status = format!("Слой PDK #{} сохранён: {}/{}", l.id, l.name, l.purpose);
                self.selected_layer = Some(l.id);
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn delete_layer(&mut self) {
        let (Some(store), Some(id)) = (self.store.as_ref(), self.selected_layer) else {
            return;
        };
        match store.delete_pdk_layer(id) {
            Ok(()) => {
                self.status = format!("Слой PDK #{id} удалён");
                self.selected_layer = None;
                self.layer_form = PdkLayerForm::default();
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn save_preset(&mut self, update: bool) {
        let Some(store) = self.store.as_ref() else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let input = self.preset_form.to_input();
        let result = if update {
            match self.selected_preset.clone() {
                Some(id) => store.update_substrate_preset(&id, &input),
                None => Err(tech::TechError::Validation(
                    "Пресет подложки не выбран".into(),
                )),
            }
        } else {
            store.create_substrate_preset(&input)
        };
        match result {
            Ok(p) => {
                self.status = format!("Пресет подложки '{}' сохранён: {}", p.id, p.label);
                self.selected_preset = Some(p.id.clone());
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn delete_preset(&mut self) {
        let (Some(store), Some(id)) = (self.store.as_ref(), self.selected_preset.clone()) else {
            return;
        };
        match store.delete_substrate_preset(&id) {
            Ok(()) => {
                self.status = format!("Пресет подложки '{id}' удалён");
                self.selected_preset = None;
                self.preset_form = PresetForm::default();
                self.error = None;
                self.refresh_all();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn presets_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<String> = None;
        let mut create_new = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(360.0);
                ui.heading("Пресеты подложек (SQLite)");
                if ui.button("Новый пресет").clicked() {
                    create_new = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for p in &self.presets {
                        let selected = self.selected_preset.as_deref() == Some(p.id.as_str());
                        let text = format!(
                            "{} · {} мм · {} шт · {} · {} · {}",
                            p.id,
                            p.diameter_mm,
                            p.wafer_count,
                            p.device_kind,
                            p.material_slug,
                            if p.is_silicon { "Si" } else { "non-Si" }
                        );
                        if ui.selectable_label(selected, text).clicked() {
                            to_select = Some(p.id.clone());
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading(if self.selected_preset.is_some() {
                    "Редактирование пресета"
                } else {
                    "Новый пресет подложки"
                });
                egui::Grid::new("preset_form_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("ID");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.preset_form.id)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        ui.label("Название");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.preset_form.label)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        num_field(ui, "Диаметр [мм]", &mut self.preset_form.diameter_mm);
                        ui.label("Пластин в партии");
                        ui.add(
                            egui::DragValue::new(&mut self.preset_form.wafer_count)
                                .clamp_range(1..=1000),
                        );
                        ui.end_row();
                        ui.label("Семейство прибора");
                        egui::ComboBox::from_id_source("preset_device_kind_combo")
                            .selected_text(self.preset_form.device_kind.clone())
                            .show_ui(ui, |ui| {
                                for k in tspice_solver::domain::DeviceKind::ALL {
                                    let id = k.as_str();
                                    ui.selectable_value(
                                        &mut self.preset_form.device_kind,
                                        id.to_string(),
                                        id,
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Технологический узел");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.preset_form.tech_node)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        ui.label("Материал (slug)");
                        egui::ComboBox::from_id_source("preset_material_combo")
                            .selected_text(self.preset_form.material_slug.clone())
                            .show_ui(ui, |ui| {
                                for m in &self.materials {
                                    ui.selectable_value(
                                        &mut self.preset_form.material_slug,
                                        m.slug.clone(),
                                        format!("{} ({})", m.name, m.slug),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Кремниевая лестница");
                        ui.checkbox(&mut self.preset_form.is_silicon, "Si (25–450 мм)");
                        ui.end_row();
                    });
                ui.horizontal(|ui| {
                    if ui.button("Создать").clicked() {
                        self.save_preset(false);
                    }
                    if ui.button("Обновить").clicked() {
                        self.save_preset(true);
                    }
                    if ui.button("Удалить").clicked() {
                        self.delete_preset();
                    }
                });
            });
        });
        if let Some(id) = to_select {
            self.selected_preset = Some(id.clone());
            if let Some(p) = self.presets.iter().find(|p| p.id == id) {
                self.preset_form = PresetForm::from_preset(p);
            }
        }
        if create_new {
            self.selected_preset = None;
            self.preset_form = PresetForm::default();
        }
    }

    fn pdk_layers_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut to_select: Option<i64> = None;
        let mut create_new = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(340.0);
                ui.heading("Слои PDK (SQLite)");
                if ui.button("Новый слой").clicked() {
                    create_new = true;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for l in &self.layers {
                        let selected = self.selected_layer == Some(l.id);
                        let text = format!(
                            "#{} {} {} GDS {}/{} · {} · t={:.0} нм, ε={:.1}, Rs={:.3}",
                            l.id,
                            l.name,
                            l.purpose,
                            l.gds,
                            l.datatype,
                            l.color,
                            l.thickness_nm,
                            l.eps,
                            l.sheet_ohm
                        );
                        if ui.selectable_label(selected, text).clicked() {
                            to_select = Some(l.id);
                        }
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading(if self.selected_layer.is_some() {
                    "Редактирование слоя PDK"
                } else {
                    "Новый слой PDK"
                });
                egui::Grid::new("pdk_layer_form_grid")
                    .num_columns(2)
                    .spacing(egui::vec2(8.0, 4.0))
                    .show(ui, |ui| {
                        ui.label("Имя (GDS layer)");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.layer_form.name)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        ui.label("Purpose");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.layer_form.purpose)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        ui.label("GDS number");
                        ui.add(egui::DragValue::new(&mut self.layer_form.gds));
                        ui.end_row();
                        ui.label("Datatype");
                        ui.add(egui::DragValue::new(&mut self.layer_form.datatype));
                        ui.end_row();
                        ui.label("Цвет (display.drf)");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.layer_form.color)
                                .desired_width(320.0),
                        );
                        ui.end_row();
                        num_field(ui, "Толщина [нм]", &mut self.layer_form.thickness_nm);
                        num_field(ui, "εr", &mut self.layer_form.eps);
                        num_field(ui, "Rsheet [Ом/кв]", &mut self.layer_form.sheet_ohm);
                        num_field(ui, "C [фФ/мкм]", &mut self.layer_form.cap_ff_um);
                    });
                ui.horizontal(|ui| {
                    if ui.button("Создать").clicked() {
                        self.save_layer(false);
                    }
                    if ui.button("Обновить").clicked() {
                        self.save_layer(true);
                    }
                    if ui.button("Удалить").clicked() {
                        self.delete_layer();
                    }
                });
            });
        });
        if let Some(id) = to_select {
            self.selected_layer = Some(id);
            if let Some(l) = self.layers.iter().find(|l| l.id == id) {
                self.layer_form = PdkLayerForm::from_layer(l);
            }
        }
        if create_new {
            self.selected_layer = None;
            self.layer_form = PdkLayerForm::default();
        }
    }

    fn pdk_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Генерация PDK для топологических САПР");
        ui.horizontal_wrapped(|ui| {
            ui.label("Маршрут:");
            let selected_route = self
                .pdk_route_id
                .and_then(|id| self.routes.iter().find(|r| r.id == id))
                .map(|r| format!("#{} {} ({} мм)", r.id, r.name, r.diameter_mm))
                .unwrap_or_else(|| "—".into());
            egui::ComboBox::from_id_source("pdk_route_combo")
                .selected_text(selected_route)
                .show_ui(ui, |ui| {
                    for r in &self.routes {
                        ui.selectable_value(
                            &mut self.pdk_route_id,
                            Some(r.id),
                            format!(
                                "#{} {} ({} мм, {})",
                                r.id, r.name, r.diameter_mm, r.device_kind
                            ),
                        );
                    }
                });
            ui.label("САПР:");
            egui::ComboBox::from_id_source("pdk_target_combo")
                .selected_text(self.pdk_target.label())
                .show_ui(ui, |ui| {
                    for t in PdkTarget::ALL {
                        ui.selectable_value(&mut self.pdk_target, t, t.label());
                    }
                });
            if ui.button("Сгенерировать PDK").clicked() {
                self.generate_pdk_ui();
            }
        });
        if let Some(bundle) = &self.pdk_bundle {
            ui.separator();
            ui.label(format!(
                "{} · {} файлов · записано в: {}",
                tech::pdk_summary(bundle),
                bundle.files.len(),
                self.pdk_dir
            ));
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(260.0);
                    ui.label("Файлы PDK:");
                    for (idx, f) in bundle.files.iter().enumerate() {
                        let selected = self.pdk_selected_file == Some(idx);
                        if ui
                            .selectable_label(
                                selected,
                                format!("{} ({} байт)", f.path, f.content.len()),
                            )
                            .clicked()
                        {
                            self.pdk_selected_file = Some(idx);
                        }
                    }
                });
                ui.separator();
                ui.vertical(|ui| {
                    let idx = self
                        .pdk_selected_file
                        .unwrap_or(0)
                        .min(bundle.files.len() - 1);
                    let f = &bundle.files[idx];
                    ui.label(format!("Файл: {}", f.path));
                    egui::ScrollArea::both().max_height(520.0).show(ui, |ui| {
                        let mut text = f.content.clone();
                        ui.add(
                            egui::TextEdit::multiline(&mut text)
                                .code_editor()
                                .desired_width(f32::INFINITY)
                                .desired_rows(26),
                        );
                    });
                });
            });
        } else {
            ui.label("Выберите маршрут и САПР, затем нажмите «Сгенерировать PDK». Файлы будут записаны в data/pdk/.");
        }
    }

    fn tech_toolbar_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("БД:");
            ui.add(egui::TextEdit::singleline(&mut self.db_path).desired_width(260.0));
            if ui.button("Открыть / обновить").clicked() {
                self.open_store();
            }
            if self.store.is_some() {
                ui.label(
                    RichText::new("● SQLite подключена")
                        .color(egui::Color32::from_rgb(60, 170, 90)),
                );
            } else {
                ui.label(RichText::new("○ БД не открыта").color(egui::Color32::GRAY));
            }
        });
    }

    // ------------------------------------------------------------------
    // UI: кристаллическая решётка, Apache Parquet и дефекты
    // ------------------------------------------------------------------

    fn generate_lattice_action(&mut self) {
        // Выбор «0 — авто» берёт ячейку из геометрии прибора, иначе —
        // модельную ячейку выбранного материала (crystal::cell).
        let result = if self.cell_choice == 0 {
            generate_lattice_for_kind(self.lattice_kind, &self.lattice_params)
        } else {
            let slug = CELL_MATERIALS
                .get(self.cell_choice - 1)
                .copied()
                .unwrap_or("si");
            match tspice_solver::cell::cell_for_material(slug) {
                Some(spec) => generate_lattice_from_cell(&spec, &self.lattice_params),
                None => {
                    self.error = Some(format!("Нет кристаллической ячейки для материала {slug}"));
                    return;
                }
            }
        };
        match result {
            Ok(snap) => {
                let msg = format!(
                    "Решётка {} ({}): {} узлов, {} дефектов, backend: {}",
                    snap.device_kind,
                    snap.structure,
                    snap.metrics.total_sites,
                    snap.metrics.defect_count,
                    snap.backend
                );
                self.lattice_snapshot = Some(snap);
                self.parquet_log.push(msg.clone());
                self.status = msg;
                self.error = None;
            }
            Err(err) => {
                self.error = Some(err.to_string());
                self.status = "Ошибка генерации решётки".into();
            }
        }
    }

    fn save_lattice_parquet_action(&mut self) {
        let Some(snapshot) = &self.lattice_snapshot else {
            self.error = Some("Сначала сгенерируйте решётку".into());
            return;
        };
        let path = self.parquet_path.clone();
        match save_lattice_parquet(&path, snapshot) {
            Ok(bytes) => {
                let info = parquet_file_info(&path).ok();
                let msg = format!(
                    "Parquet записан: {} ({} байт, {} строк, {} колонок)",
                    path,
                    bytes,
                    snapshot.len(),
                    8
                );
                self.parquet_log.push(msg.clone());
                self.parquet_info = info;
                self.status = msg;
                self.error = None;
            }
            Err(err) => {
                self.error = Some(err.to_string());
                self.status = "Ошибка записи Parquet".into();
            }
        }
    }

    fn load_lattice_parquet_action(&mut self) {
        let path = self.parquet_path.clone();
        match load_lattice_parquet(&path) {
            Ok(snap) => {
                let info = parquet_file_info(&path).ok();
                let msg = format!(
                    "Parquet прочитан: {} · {} строк, backend: {}",
                    path,
                    snap.len(),
                    snap.backend
                );
                self.parquet_log.push(msg.clone());
                self.lattice_kind =
                    DeviceKind::from_str_id(&snap.device_kind).unwrap_or(self.lattice_kind);
                self.lattice_snapshot = Some(snap);
                self.parquet_info = info;
                self.status = msg;
                self.error = None;
            }
            Err(err) => {
                self.error = Some(err.to_string());
                self.status = "Ошибка чтения Parquet".into();
            }
        }
    }

    fn calculate_defects_action(&mut self) {
        match defects::calculate_defects(&self.defect_params) {
            Ok(report) => {
                let msg = format!(
                    "Дефекты {}: вакансий {:.2e} см⁻³, дислокаций {:.2e} см⁻², Y_poisson {:.3}",
                    report.material,
                    report.vacancy_conc_process_cm3,
                    report.dislocation_density_cm2,
                    report.yield_poisson
                );
                self.defect_report = Some(report);
                self.status = msg;
                self.error = None;
            }
            Err(err) => {
                self.error = Some(err.to_string());
                self.status = "Ошибка расчёта дефектов".into();
            }
        }
    }

    fn compute_defect_map_action(&mut self) {
        let map = defects::compute_defect_map(
            self.defect_map_count,
            self.defect_cluster_count,
            self.defect_clustering,
            self.defect_grid_n,
            self.defect_grid_n,
            self.defect_sigma,
            self.defect_seed,
        );
        self.status = format!(
            "Карта дефектов: {} точек, {} горячих зон, backend: {}",
            map.defect_count, map.hot_spots, map.backend
        );
        self.defect_map = Some(map);
        self.error = None;
    }

    fn defect_map_from_lattice_action(&mut self) {
        let Some(snapshot) = &self.lattice_snapshot else {
            self.error = Some("Сначала сгенерируйте решётку на вкладке «Решётка / Parquet»".into());
            return;
        };
        let map = defects::defect_map_from_lattice(
            snapshot,
            self.defect_grid_n,
            self.defect_grid_n,
            self.defect_sigma,
        );
        self.status = format!(
            "Карта дефектов по решётке: {} дефектов, backend: {}",
            map.defect_count, map.backend
        );
        self.defect_map = Some(map);
        self.error = None;
    }

    /// Сохранить отчёт по дефектам в SQLite (таблица defect_reports).
    fn save_defect_report_action(&mut self) {
        let Some(report) = &self.defect_report else {
            self.error = Some("Сначала рассчитайте дефекты".into());
            return;
        };
        let Some(store) = &self.store else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let params_json = serde_json::to_value(&self.defect_params).unwrap_or_default();
        let report_json = serde_json::to_value(report).unwrap_or_default();
        match store.save_defect_report(
            &self.defect_kind.as_str().to_string(),
            &params_json,
            &report_json,
        ) {
            Ok(id) => {
                self.status = format!("Отчёт по дефектам сохранён в SQLite (id {id})");
                self.error = None;
            }
            Err(e) => {
                self.error = Some(e.to_string());
                self.status = "Ошибка записи в SQLite".into();
            }
        }
    }

    /// Монте-Карло: dies_per_kind кристаллов для всех семейств на всех подложках.
    fn run_yield_mc_action(&mut self) {
        let dies = self.yield_mc_dies.max(1000.0) as usize;
        let config = YieldMcConfig {
            dies_per_kind: dies,
            ..YieldMcConfig::default()
        };
        let kinds: Vec<DeviceKind> = DeviceKind::ALL.to_vec();
        self.spawn_bg("Монте-Карло выхода годных", move || {
            let summary = simulate_yield_monte_carlo(&kinds, &default_substrate_specs(), &config);
            let status = format!(
                "Монте-Карло: {} приборов × {} подложек за {} мс",
                summary.dies_per_kind,
                summary.kinds.first().map(|k| k.substrates.len()).unwrap_or(0),
                summary.elapsed_ms
            );
            Ok(BgOutcome {
                metrics: BTreeMap::new(),
                plots: Vec::new(),
                lab_fields: Vec::new(),
                backend: summary.backend.clone(),
                output: status,
                // summary переносится через boxing в поле результата
                ..Default::default()
            })
            .map(|mut o| {
                o.yield_mc = Some(summary);
                o
            })
        });
    }

    /// Трассировка лучей выбранного непрерывного поля (прямая/обратная).
    fn run_raytrace_action(&mut self) {
        if self.lab_fields.is_empty() {
            self.error = Some("Нет полей для трассировки — выполните расчёт".into());
            return;
        }
        let index = self.lab_field_index.min(self.lab_fields.len() - 1);
        let volume = &self.lab_fields[index];
        let dims = volume.shape;
        let values = &volume.values;
        if dims.iter().any(|&d| d < 2) || values.len() != dims[0] * dims[1] * dims[2] {
            self.error = Some("Объём поля слишком мал для трассировки".into());
            return;
        }
        let f32_values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let max_v = f32_values.iter().cloned().fold(0.0f32, f32::max);
        // Источники для прямой трассировки — точки максимума поля.
        let mut sources: Vec<[f32; 4]> = Vec::new();
        if self.rt_forward {
            let mut idx: Vec<usize> = (0..f32_values.len()).collect();
            idx.sort_by(|&a, &b| f32_values[b].partial_cmp(&f32_values[a]).unwrap());
            for &i in idx.iter().take(24) {
                let x = i / (dims[1] * dims[2]);
                let y = (i / dims[2]) % dims[1];
                let z = i % dims[2];
                sources.push([
                    x as f32 / (dims[0] - 1) as f32,
                    y as f32 / (dims[1] - 1) as f32,
                    z as f32 / (dims[2] - 1) as f32,
                    1.0,
                ]);
            }
        }
        let params = RayTraceParams {
            width: self.rt_resolution,
            height: self.rt_resolution * 3 / 4,
            mode: if self.rt_forward {
                TraceMode::Forward
            } else {
                TraceMode::Backward
            },
            steps: self.rt_steps as u32,
            exposure: self.rt_exposure,
            value_min: volume.min_display as f32,
            value_max: max_v,
            ..Default::default()
        };
        let shape = [dims[0], dims[1], dims[2]];
        let image = render_field(&f32_values, shape, &sources, &params);
        self.status = format!(
            "Трассировка лучей ({}): {}×{}, бекенд: {}",
            if self.rt_forward { "прямая" } else { "обратная" },
            image.width,
            image.height,
            image.backend
        );
        self.raytrace_image = Some(image);
        self.error = None;
    }

    /// Радифизические испытания набора тестовых ячеек (в фоновом потоке).
    fn run_testcells_action(&mut self) {
        if self.testcell_cells.is_empty() {
            self.testcell_cells = TestCell::preset_all();
        }
        if self.testcell_selected.len() != self.testcell_cells.len() {
            self.testcell_selected = vec![true; self.testcell_cells.len()];
        }
        let picked: Vec<TestCell> = self
            .testcell_cells
            .iter()
            .cloned()
            .zip(self.testcell_selected.iter().copied())
            .filter(|(_, sel)| *sel)
            .map(|(c, _)| c)
            .collect();
        if picked.is_empty() {
            self.error = Some("Выберите хотя бы одну тестовую ячейку".into());
            return;
        }
        let config = self.testcell_config.clone();
        self.spawn_bg("Радифизические испытания", move || {
            let reports = run_cell_set(&picked, &config).map_err(|e| e.to_string())?;
            Ok(BgOutcome {
                backend: "PHY: Forming → ISPP → RZ Soft-Read → Endurance → Retention".into(),
                testcell_reports: Some(reports),
                ..Default::default()
            })
        });
    }

    fn system_scan_action(&mut self) {
        let report = scan_system();
        let control = build_compute_control(&report);
        let summary = report.summary();
        self.system_scan_log.push(format!(
            "Сканирование #{}, ОС {}: {} GPU, CUDA {} (устройств {})",
            self.system_scan_log.len() + 1,
            report.os,
            report.gpus.len(),
            if report.cuda.runtime_present {
                "есть"
            } else {
                "нет"
            },
            report.cuda.device_count
        ));
        if self.system_scan_log.len() > 64 {
            self.system_scan_log.remove(0);
        }
        let status = format!(
            "Сканирование ПК: {} ядер CPU, {:.2} ГБ ОЗУ, {} GPU, CUDA {} · профиль: {}",
            report.cpu.logical_cores,
            report.memory.total_gb(),
            report.gpus.len(),
            if report.cuda.runtime_present {
                "доступна"
            } else {
                "недоступна"
            },
            control.profile_label()
        );
        self.system_report = Some(report);
        self.compute_control = Some(control);
        self.system_scan_auto_attempted = true;
        self.status = status;
        self.error = None;
        let _ = summary;
    }

    /// GPU-самотест нейросетевых ядер: U-Net forward и GNN/PINN forward в Burn/WGPU.
    fn run_neural_gpu_selftest_action(&mut self) {
        let vg = self.vg;
        let vd = self.vd;
        self.spawn_bg("GPU-самотест U-Net + PINN", move || {
            let started = Instant::now();

            // U-Net: build + forward + evaluation в Burn/WGPU (GPU autodiff).
            let dataset = generate_test_examples(SurrogateKind::Poisson, 2, 16, 3)
                .map_err(|e| e.to_string())?;
            let model = UnetModel::new(SurrogateKind::Poisson);
            let build_ms = started.elapsed().as_millis();
            let prediction = model.forward_eval(&dataset.inputs)?;
            let forward_ms = started.elapsed().as_millis() - build_ms;
            let metrics = evaluate_neural(&model, &dataset)?;
            let unet_ms = started.elapsed().as_millis();

            // GNN/PINN: компактный меш 2×2×2 → forward + PINN-лоссы + гейт.
            let coords: Vec<[f64; 3]> = (0..8)
                .map(|i| [
                    (i % 2) as f64,
                    ((i / 2) % 2) as f64,
                    (i / 4) as f64,
                ])
                .collect();
            let materials: Vec<&str> = (0..8)
                .map(|i| if i == 2 || i == 4 { "metal_contact" } else { "channel_body" })
                .collect();
            let eps_r: Vec<f64> = (0..8).map(|i| if i == 2 || i == 4 { 1.0 } else { 11.7 }).collect();
            let mobility: Vec<f64> = (0..8).map(|i| if i == 2 || i == 4 { 1.0 } else { 1000.0 }).collect();
            let nd_plus: Vec<f64> = vec![1e18; 8];
            let na_minus = vec![0.0f64; 8];
            let boundary_types: Vec<&str> = (0..8)
                .map(|i| if i == 2 || i == 4 { "dirichlet" } else { "interior" })
                .collect();
            let contact_potentials: Vec<f64> =
                (0..8).map(|i| if i == 2 || i == 4 { 0.5 } else { 0.0 }).collect();
            let op = OperatingPoint {
                vg,
                vd,
                vb: 0.0,
                temperature_k: 300.0,
                device_family: "finfet".into(),
                vdd_scale: 1.2,
            };
            let encoder = GraphMeshEncoder::new(2);
            let graph = encoder
                .encode(
                    &coords,
                    &materials,
                    &eps_r,
                    &mobility,
                    &nd_plus,
                    &na_minus,
                    &boundary_types,
                    &contact_potentials,
                    &op,
                    None,
                    None,
                    None,
                )
                .map_err(|e| e.to_string())?;
            let gnn = SemiconductorGnn::new(GnnConfig::compact());
            let out = gnn.forward(&graph).map_err(|e| e.to_string())?;
            let loss = PhysicsInformedLoss::default()
                .evaluate(&out, &graph)
                .map_err(|e| e.to_string())?;
            let jacobian = compute_iv_jacobian(
                &gnn, &graph, vg, vd, 0.0, 300.0, "finfet", 1.2,
            )
            .map_err(|e| e.to_string())?;
            let gnn_ms = started.elapsed().as_millis() - unet_ms;

            let (_nn, nh, nw) = (prediction.n, prediction.h, prediction.w);
            let (n_nodes, n_edges) = (graph.num_nodes(), graph.num_edges());
            let report = format!(
                "GPU-самотест (Burn/WGPU): U-Net build {build_ms} мс, forward {forward_ms} мс, высота {nh}×{nw}, MSE {:.3e}; GNN {n_nodes} узлов/{n_edges} рёбер: forward+PINN {gnn_ms} мс, loss {:.4e}, gm {:.3e} См",
                metrics.mse, loss.total, jacobian.gm
            );
            Ok(BgOutcome {
                backend: "Burn/WGPU: U-Net + GNN/PINN на GPU".into(),
                output: format!("[selftest] {report}"),
                ..Default::default()
            })
        });
    }

    fn neural_log(&mut self, message: impl Into<String>) {
        self.neural_log.push(message.into());
        if self.neural_log.len() > 200 {
            self.neural_log.remove(0);
        }
    }

    fn neural_generate_action(&mut self) {
        self.error = None;
        let grid = ((self.neural_grid_size.max(16) + 3) / 4) * 4;
        self.neural_grid_size = grid;
        let samples = self.neural_samples.max(1);
        match generate_test_examples(self.neural_kind, samples, grid, self.neural_seed) {
            Ok(dataset) => {
                let spec = self.neural_kind.spec();
                self.neural_dataset = Some(dataset);
                self.neural_prediction = None;
                self.neural_heldout = None;
                self.neural_warm = None;
                self.neural_log(&format!(
                    "Синтетика '{}': {} примеров {}×{}, вход {}→выход {} каналов",
                    self.neural_kind.as_str(),
                    samples,
                    grid,
                    grid,
                    spec.in_channels,
                    spec.out_channels
                ));
                self.status = format!(
                    "Сгенерирован датасет '{}': {} примеров {}×{}",
                    self.neural_kind.as_str(),
                    samples,
                    grid,
                    grid
                );
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка генерации: {e}");
            }
        }
    }

    fn neural_train_action(&mut self) {
        self.error = None;
        let Some(dataset) = self.neural_dataset.clone() else {
            self.error = Some("Сначала сгенерируйте синтетический датасет".into());
            return;
        };
        if dataset.kind != self.neural_kind {
            self.error = Some(
                "Тип датасета не совпадает с выбранной моделью — сгенерируйте синтетику заново"
                    .into(),
            );
            return;
        }
        let config = TrainingConfig {
            epochs: self.neural_epochs,
            batch_size: self.neural_batch_size.max(1),
            lr: self.neural_lr,
            weight_decay: 1e-4,
            grad_clip: 1.0,
            seed: self.neural_seed,
        };
        match train_unet_model(&dataset, &config) {
            Ok((model, report)) => {
                let heldout = generate_test_examples(
                    dataset.kind,
                    1,
                    dataset.inputs.h,
                    self.neural_seed.wrapping_add(10_000),
                )
                .ok()
                .and_then(|ds| evaluate_neural(&model, &ds).ok());
                self.neural_log(&format!(
                    "U-Net '{}' обучена: {} параметров, {} эпох, loss {:.5e}→{:.5e}, {} мс, backend {}",
                    report.kind,
                    report.parameter_count,
                    report.epochs,
                    report.initial_loss,
                    report.final_loss,
                    report.elapsed_ms,
                    report.backend
                ));
                if let Some(metrics) = &heldout {
                    self.neural_log(&format!(
                        "Контрольная выборка (held-out): MSE {:.5e}, RMSE {:.5e}, MAE {:.5e}",
                        metrics.mse, metrics.rmse, metrics.mae
                    ));
                }
                self.neural_report = Some(report);
                self.neural_heldout = heldout;
                self.neural_model = Some(model);
                self.neural_prediction = None;
                self.neural_warm = None;
                self.status = "U-Net обучена (Burn/WGPU, GPU autodiff + AdamW)".into();
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка обучения: {e}");
            }
        }
    }

    fn neural_predict_action(&mut self) {
        self.error = None;
        let Some(model) = self.neural_model.as_ref() else {
            self.error = Some("Сначала обучите или загрузите U-Net".into());
            return;
        };
        let Some(dataset) = self.neural_dataset.as_ref() else {
            self.error = Some("Нет входного датасета для инференса".into());
            return;
        };
        if model.kind() != dataset.kind {
            self.error = Some("Модель и датасет относятся к разным физическим задачам".into());
            return;
        }
        let result = model.predict(&dataset.inputs);
        match result {
            Ok(pred) => {
                let stats = pred.channel_stats();
                let summary: Vec<String> = stats
                    .iter()
                    .enumerate()
                    .map(|(i, (mean, min, max))| {
                        format!("канал {i}: mean {mean:.4}, [{min:.4}; {max:.4}]")
                    })
                    .collect();
                self.neural_log(format!(
                    "Инференс U-Net: {:?}, {}",
                    pred.shape(),
                    summary.join("; ")
                ));
                self.neural_prediction = Some(pred);
                self.status = "Инференс U-Net выполнен (Burn/WGPU на GPU)".into();
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка инференса: {e}");
            }
        }
    }

    fn neural_save_action(&mut self) {
        self.error = None;
        let Some(model) = self.neural_model.as_ref() else {
            self.error = Some("Нечего сохранять: модель не обучена".into());
            return;
        };
        let metadata = match self.neural_report.as_ref() {
            Some(report) => CheckpointMetadata::from_report(model, report),
            None => CheckpointMetadata {
                kind: model.kind().as_str().to_string(),
                in_channels: model.in_channels(),
                out_channels: model.out_channels(),
                base_channels: model.base_channels(),
                train_loss: None,
                epochs: None,
                training_samples: None,
                grid_size: Some(self.neural_grid_size),
            },
        };
        let path = self.neural_checkpoint_path.clone();
        match save_checkpoint(model, &metadata, &path) {
            Ok(()) => {
                self.neural_log(format!("Чекпоинт сохранён: {path}"));
                self.status = format!("Чекпоинт U-Net сохранён: {path}");
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка сохранения чекпоинта: {e}");
            }
        }
    }

    fn neural_load_action(&mut self) {
        self.error = None;
        let path = self.neural_checkpoint_path.clone();
        match load_checkpoint(&path) {
            Ok((model, metadata)) => {
                if let Some(kind) = SurrogateKind::from_str_id(&metadata.kind) {
                    self.neural_kind = kind;
                }
                if let Some(grid) = metadata.grid_size {
                    if grid >= 16 && grid % 4 == 0 {
                        self.neural_grid_size = grid;
                    }
                }
                let report = TrainingReport {
                    kind: metadata.kind.clone(),
                    epochs: metadata.epochs.unwrap_or(0),
                    batch_size: 0,
                    lr: 0.0,
                    samples: metadata.training_samples.unwrap_or(0),
                    grid_size: metadata.grid_size.unwrap_or(0),
                    parameter_count: model.parameter_count(),
                    initial_loss: metadata.train_loss.unwrap_or(0.0),
                    final_loss: metadata.train_loss.unwrap_or(0.0),
                    epoch_losses: Vec::new(),
                    elapsed_ms: 0,
                    backend: model.backend_label(),
                };
                self.neural_model = Some(model);
                self.neural_report = Some(report);
                self.neural_prediction = None;
                self.neural_warm = None;
                self.neural_log(format!(
                    "Чекпоинт загружен: {path} ({}→{} каналов, base {}, train_loss {:?})",
                    metadata.in_channels,
                    metadata.out_channels,
                    metadata.base_channels,
                    metadata.train_loss
                ));
                self.status = format!("Чекпоинт U-Net загружен: {path}");
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка загрузки чекпоинта: {e}");
            }
        }
    }

    fn neural_warm_start_action(&mut self) {
        self.error = None;
        let Some(model) = self.neural_model.as_ref() else {
            self.error = Some("Сначала обучите или загрузите U-Net".into());
            return;
        };
        let nx = 32usize;
        let ny = 8usize;
        let nz = 32usize;
        let x_axis: Vec<f64> = (0..nx)
            .map(|i| i as f64 / (nx - 1) as f64 * 50e-9)
            .collect();
        let y_axis: Vec<f64> = (0..ny)
            .map(|i| i as f64 / (ny - 1) as f64 * 20e-9)
            .collect();
        let z_axis: Vec<f64> = (0..nz)
            .map(|i| i as f64 / (nz - 1) as f64 * 25e-9)
            .collect();
        let result = predict_field_warm_start(
            model,
            (&x_axis, &y_axis, &z_axis),
            &WarmStartParams::default(),
            self.vg,
            self.vd,
            None,
        );
        match result {
            Ok(fields) => {
                let (min0, max0) = fields.min_max(0);
                self.neural_log(format!(
                    "Warm start '{}': shape {:?}, канал 0 [{:.4e}; {:.4e}], backend {}",
                    fields.kind.as_str(),
                    fields.shape,
                    min0,
                    max0,
                    fields.backend
                ));
                self.neural_warm = Some(fields);
                self.status = "Warm start 3D для физического решателя сформирован".into();
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка warm start: {e}");
            }
        }
    }

    fn neural_gnn_demo_action(&mut self) {
        self.error = None;
        let mut coords = Vec::new();
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    coords.push([ix as f64, iy as f64, iz as f64]);
                }
            }
        }
        let n = coords.len();
        let materials: Vec<&str> = (0..n)
            .map(|i| if i == 0 { "gate_oxide" } else { "channel_body" })
            .collect();
        let eps_r: Vec<f64> = (0..n).map(|i| if i == 0 { 3.9 } else { 11.7 }).collect();
        let mobility: Vec<f64> = (0..n).map(|i| if i == 0 { 10.0 } else { 1000.0 }).collect();
        let nd_plus: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 1e18 }).collect();
        let na_minus = vec![0.0f64; n];
        let boundary_types: Vec<&str> = (0..n)
            .map(|i| if i == 0 { "dirichlet" } else { "interior" })
            .collect();
        let contact_potentials: Vec<f64> = (0..n).map(|i| if i == 0 { 0.8 } else { 0.0 }).collect();
        let op = OperatingPoint {
            vg: self.vg,
            vd: self.vd,
            vb: 0.0,
            temperature_k: 300.0,
            device_family: "finfet".into(),
            vdd_scale: 1.2,
        };
        let encoder = GraphMeshEncoder::new(2);
        let result = encoder
            .encode(
                &coords,
                &materials,
                &eps_r,
                &mobility,
                &nd_plus,
                &na_minus,
                &boundary_types,
                &contact_potentials,
                &op,
                None,
                None,
                None,
            )
            .and_then(|graph| {
                let model = SemiconductorGnn::new(GnnConfig::compact());
                let out = model.forward(&graph)?;
                let loss = PhysicsInformedLoss::default().evaluate(&out, &graph)?;
                let jacobian = compute_iv_jacobian(
                    &model, &graph, self.vg, self.vd, 0.0, 300.0, "finfet", 1.2,
                )?;
                let warm_start = prepare_gnn_warm_start(&model, &graph)?;
                let mut vg_grid = Vec::with_capacity(25);
                let mut id_curve = Vec::with_capacity(25);
                for i in 0..25 {
                    let vg = i as f64 * 0.05;
                    vg_grid.push(vg);
                    let g = graph.with_operating_point(&OperatingPoint {
                        vg,
                        vd: self.vd,
                        vb: 0.0,
                        temperature_k: 300.0,
                        device_family: "finfet".into(),
                        vdd_scale: 1.2,
                    });
                    id_curve.push(model.forward(&g)?.integrals[0] as f64);
                }
                let gate = check_iv_quality_gates(&vg_grid, &id_curve, 5.0);
                Ok(GnnDemoState {
                    node_count: graph.num_nodes(),
                    edge_count: graph.num_edges(),
                    backend: model.backend_label(),
                    node_fields: out.node_fields,
                    integrals: out.integrals,
                    loss,
                    jacobian,
                    warm_start,
                    gate,
                    vg_grid,
                    id_curve,
                })
            });
        match result {
            Ok(state) => {
                self.neural_log(format!(
                    "GNN демо: {} узлов, {} рёбер, Id={:.4e}, PINN total={:.4e}, гейт={}",
                    state.node_count,
                    state.edge_count,
                    state.integrals[0],
                    state.loss.total,
                    if state.gate.passed {
                        "пройден"
                    } else {
                        "не пройден"
                    }
                ));
                self.gnn_demo = Some(state);
                self.status = "GNN-суррогат выполнен на GPU: PINN + якобиан + гейт качества".into();
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = format!("Ошибка GNN: {e}");
            }
        }
    }

    fn system_scan_tab_ui(&mut self, ui: &mut egui::Ui) {
        if (self.system_report.is_none() || self.compute_control.is_none())
            && !self.system_scan_auto_attempted
        {
            self.system_scan_auto_attempted = true;
            self.system_scan_action();
        }
        let report = self.system_report.clone();
        let control = self.compute_control.clone();
        let log = self.system_scan_log.clone();
        let mut do_scan = false;
        let mut apply_policy = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(320.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Сканирование компьютера");
                    ui.label(
                        RichText::new("CPU · память · GPU (wgpu) · CUDA").small(),
                    );
                    ui.label(RichText::new(GpuRuntime::status_summary()).small());
                    if ui.button("Сканировать заново").clicked() {
                        do_scan = true;
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("🚀 Тест U-Net + PINN на GPU").clicked() {
                            self.run_neural_gpu_selftest_action();
                        }
                        if self.bg_job.is_some() {
                            ui.label(
                                RichText::new("⏳ GPU-самотест…")
                                    .color(egui::Color32::YELLOW),
                            );
                        }
                    });
                    if let Some(control) = &control {
                        ui.label(RichText::new(control.profile_label()).small());
                        if ui.small_button("Применить рекомендации").clicked() {
                            apply_policy = true;
                        }
                    }
                    ui.separator();
                    ui.label(RichText::new("Журнал сканирований").strong());
                    if log.is_empty() {
                        ui.label(RichText::new("—").small());
                    }
                    for line in &log {
                        ui.label(RichText::new(line).small().monospace());
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let Some(r) = &report else {
                        ui.label("Нет данных сканирования — нажмите «Сканировать заново».");
                        return;
                    };
                    ui.heading(format!("Отчёт: {} ({}-{})", r.hostname, r.os, r.arch));
                    ui.label(
                        RichText::new(format!(
                            "Unix timestamp: {} · предупреждений: {}",
                            r.timestamp_unix_s,
                            r.warnings.len()
                        ))
                        .small(),
                    );
                    for w in &r.warnings {
                        ui.label(RichText::new(format!("⚠ {w}")).color(egui::Color32::YELLOW));
                    }
                    ui.separator();
                    ui.heading("CPU");
                    egui::Grid::new("scan_cpu_grid")
                        .striped(true)
                        .num_columns(2)
                        .show(ui, |ui| {
                            ui.label("Модель");
                            ui.monospace(&r.cpu.brand);
                            ui.end_row();
                            ui.label("Вендор / архитектура");
                            ui.monospace(format!("{} / {}", r.cpu.vendor, r.cpu.architecture));
                            ui.end_row();
                            ui.label("Ядра (физические / логические)");
                            ui.monospace(format!("{} / {}", r.cpu.physical_cores, r.cpu.logical_cores));
                            ui.end_row();
                            ui.label("Базовая частота [MHz]");
                            ui.monospace(
                                r.cpu
                                    .base_frequency_mhz
                                    .map(|f| f.to_string())
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.end_row();
                            ui.label("Загрузка (снимок) [%]");
                            ui.monospace(
                                r.cpu
                                    .usage_percent
                                    .map(|u| format!("{u:.1}"))
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.end_row();
                        });
                    ui.separator();
                    ui.heading("Память");
                    egui::Grid::new("scan_mem_grid")
                        .striped(true)
                        .num_columns(2)
                        .show(ui, |ui| {
                            ui.label("Всего [ГБ]");
                            ui.monospace(format!("{:.2}", r.memory.total_gb()));
                            ui.end_row();
                            ui.label("Занято [ГБ]");
                            ui.monospace(format!("{:.2}", r.memory.used_gb()));
                            ui.end_row();
                            ui.label("Доступно [ГБ]");
                            ui.monospace(format!("{:.2}", r.memory.available_gb()));
                            ui.end_row();
                            ui.label("Загрузка [%]");
                            ui.monospace(format!("{:.1}", r.memory.utilization_percent));
                            ui.end_row();
                            ui.label("Файл подкачки (всего / доступно) [ГБ]");
                            ui.monospace(format!(
                                "{:.2} / {:.2}",
                                r.memory.pagefile_total_bytes as f64 / 1073741824.0,
                                r.memory.pagefile_available_bytes as f64 / 1073741824.0
                            ));
                            ui.end_row();
                        });
                    ui.add(
                        egui::ProgressBar::new((r.memory.utilization_percent / 100.0).clamp(0.0, 1.0) as f32)
                            .show_percentage(),
                    );
                    ui.separator();
                    ui.heading(format!("GPU / адаптеры wgpu ({})", r.gpus.len()));
                    if r.gpus.is_empty() {
                        ui.label("wgpu-адаптеры не найдены");
                    }
                    for (i, gpu) in r.gpus.iter().enumerate() {
                        let color = if gpu.active {
                            egui::Color32::from_rgb(120, 230, 140)
                        } else {
                            egui::Color32::LIGHT_GRAY
                        };
                        ui.label(
                            RichText::new(format!(
                                "#{} {}{}",
                                i + 1,
                                gpu.info.summary(),
                                if gpu.active { " · активен" } else { "" }
                            ))
                            .color(color),
                        );
                        ui.label(
                            RichText::new(format!(
                                "    тип {} · vendor {:#x} · device {:#x} · RTX 30: {} · RTX 40: {} · CUDA-capable: {}",
                                gpu.info.device_type,
                                gpu.info.vendor,
                                gpu.info.device,
                                if gpu.info.is_rtx30 { "да" } else { "нет" },
                                if gpu.info.is_rtx40 { "да" } else { "нет" },
                                if gpu.cuda_capable { "да" } else { "нет" }
                            ))
                            .small(),
                        );
                    }
                    ui.separator();
                    ui.heading("CUDA");
                    egui::Grid::new("scan_cuda_grid")
                        .striped(true)
                        .num_columns(2)
                        .show(ui, |ui| {
                            ui.label("Runtime / libcuda");
                            ui.monospace(if r.cuda.runtime_present { "обнаружен" } else { "не найден" });
                            ui.end_row();
                            ui.label("Инициализирована (cuInit)");
                            ui.monospace(if r.cuda.initialized { "да" } else { "нет" });
                            ui.end_row();
                            ui.label("CUDA-устройств");
                            ui.monospace(r.cuda.device_count.to_string());
                            ui.end_row();
                            ui.label("Версия драйвера");
                            ui.monospace(r.cuda.driver_version.clone().unwrap_or_else(|| "—".into()));
                            ui.end_row();
                            ui.label("nvidia-smi");
                            ui.monospace(if r.cuda.nvidia_smi_available { "доступен" } else { "недоступен" });
                            ui.end_row();
                            ui.label("CUDA_PATH / toolkit");
                            ui.monospace(r.cuda.toolkit_path.clone().unwrap_or_else(|| "—".into()));
                            ui.end_row();
                        });
                    for dev in &r.cuda.devices {
                        ui.label(RichText::new(format!("CUDA device: {dev}")).monospace());
                    }
                    for gpu in &r.cuda.nvidia_smi_gpus {
                        ui.label(RichText::new(format!("nvidia-smi: {gpu}")).small().monospace());
                    }
                    if let Some(err) = &r.cuda.error {
                        ui.label(RichText::new(format!("CUDA ошибка: {err}")).color(egui::Color32::YELLOW));
                    }
                    ui.separator();
                    ui.heading("Рекомендации по расчётам");
                    if let Some(control) = &control {
                        ui.label(
                            RichText::new(control.profile_label())
                                .strong()
                                .color(egui::Color32::from_rgb(130, 220, 150)),
                        );
                        ui.label(format!(
                            "GPU: {}",
                            control.assessment.gpu_label()
                        ));
                        if let Some(gen) = control.assessment.nvidia_generation {
                            ui.label(RichText::new(format!(
                                "Поколение: {} · серия RTX {} · compute capability: {} · драйвер: {}",
                                gen.label(),
                                control
                                    .assessment
                                    .nvidia_series
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| "—".into()),
                                control
                                    .assessment
                                    .compute_capability
                                    .as_deref()
                                    .unwrap_or("н/д"),
                                control
                                    .assessment
                                    .driver_version
                                    .as_deref()
                                    .unwrap_or("н/д")
                            ))
                            .small());
                        }
                        for warning in &control.warnings {
                            ui.label(RichText::new(format!("⚠ {warning}"))
                                .small()
                                .color(egui::Color32::YELLOW));
                        }
                        for rec in &control.recommendations {
                            let color = if rec.use_gpu {
                                egui::Color32::from_rgb(120, 230, 150)
                            } else {
                                egui::Color32::from_rgb(190, 195, 205)
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} — {}",
                                        rec.title,
                                        rec.backend.label()
                                    ))
                                    .strong()
                                    .color(color),
                                );
                                if let Some(factor) = rec.estimated_speedup_factor {
                                    ui.label(
                                        RichText::new(format!("≈{factor:.1}× к CPU (оценка)"))
                                            .small(),
                                    );
                                }
                            });
                            ui.label(RichText::new(&rec.reason).small());
                            ui.label(
                                RichText::new(format!("    фолбэк: {}", rec.fallback))
                                    .small()
                                    .color(egui::Color32::GRAY),
                            );
                        }
                    } else {
                        ui.label("Нет данных для рекомендаций — выполните сканирование.");
                    }
                    ui.separator();
                    egui::CollapsingHeader::new("JSON отчёта")
                        .default_open(false)
                        .show(ui, |ui| {
                            let mut json_text = r.to_json_string();
                            ui.add(
                                egui::TextEdit::multiline(&mut json_text)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(18)
                                    .font(egui::TextStyle::Monospace),
                            );
                        });
                });
            });
        });
        if apply_policy {
            if let Some(control) = &self.compute_control {
                self.gpu_enabled = !control.gpu_calculations().is_empty();
                self.status = format!(
                    "Применены рекомендации: GPU {} · {}",
                    if self.gpu_enabled {
                        "включён"
                    } else {
                        "выключен"
                    },
                    control.profile_label()
                );
            }
        }
        if do_scan {
            self.system_scan_action();
        }
    }

    fn neural_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut do_generate = false;
        let mut do_train = false;
        let mut do_predict = false;
        let mut do_save = false;
        let mut do_load = false;
        let mut do_warm = false;
        let mut do_gnn = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(380.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Нейросети на Rust");
                    ui.label(RichText::new("U-Net суррогаты полей + графовая GNN/PINN").small());
                    ui.label(
                        RichText::new(
                            self.neural_model
                                .as_ref()
                                .map(|m| m.backend_label())
                                .unwrap_or_else(|| "Burn/WGPU U-Net (GPU autodiff + AdamW)".into()),
                        )
                        .small(),
                    );
                    ui.separator();
                    ui.label(RichText::new("U-Net (синтетическая физика)").strong());
                    egui::ComboBox::from_id_source("neural_kind_combo")
                        .selected_text(self.neural_kind.as_str())
                        .show_ui(ui, |ui| {
                            for kind in SurrogateKind::ALL {
                                ui.selectable_value(&mut self.neural_kind, kind, kind.as_str());
                            }
                        });
                    let spec = self.neural_kind.spec();
                    ui.label(
                        RichText::new(format!(
                            "{} → {} каналов · вход {:?} · выход {:?}",
                            spec.in_channels, spec.out_channels, spec.input_names, spec.output_names
                        ))
                        .small(),
                    );
                    egui::Grid::new("neural_params_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(8.0, 4.0))
                        .show(ui, |ui| {
                            ui.label("Размер сетки (кратно 4)");
                            ui.add(
                                egui::DragValue::new(&mut self.neural_grid_size)
                                    .speed(4)
                                    .clamp_range(16..=64),
                            );
                            ui.end_row();
                            ui.label("Примеров в датасете");
                            ui.add(egui::DragValue::new(&mut self.neural_samples).clamp_range(1..=16));
                            ui.end_row();
                            ui.label("Эпох обучения");
                            ui.add(egui::DragValue::new(&mut self.neural_epochs).clamp_range(0..=50));
                            ui.end_row();
                            ui.label("Batch size");
                            ui.add(egui::DragValue::new(&mut self.neural_batch_size).clamp_range(1..=8));
                            ui.end_row();
                            ui.label("Learning rate");
                            ui.add(
                                egui::DragValue::new(&mut self.neural_lr)
                                    .speed(1e-4)
                                    .clamp_range(1e-5..=0.05),
                            );
                            ui.end_row();
                            ui.label("Seed");
                            ui.add(egui::DragValue::new(&mut self.neural_seed));
                            ui.end_row();
                        });
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Сгенерировать синтетику").clicked() {
                            do_generate = true;
                        }
                        if ui.button("Обучить U-Net").clicked() {
                            do_train = true;
                        }
                        if ui.button("Инференс").clicked() {
                            do_predict = true;
                        }
                        if ui.button("Warm start 3D").clicked() {
                            do_warm = true;
                        }
                    });
                    ui.separator();
                    ui.label("Чекпоинт весов (TSPUNET1)");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.neural_checkpoint_path)
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        if ui.button("Сохранить чекпоинт").clicked() {
                            do_save = true;
                        }
                        if ui.button("Загрузить чекпоинт").clicked() {
                            do_load = true;
                        }
                    });
                    ui.separator();
                    ui.label(RichText::new("GNN / PINN / гейт качества ВАХ").strong());
                    ui.label(
                        RichText::new("Граф сетки: kNN/тетраэдры → message passing → Id/Qg/Qd/Qs").small(),
                    );
                    if ui.button("Демо GNN (2×2×2, compact)").clicked() {
                        do_gnn = true;
                    }
                    ui.separator();
                    ui.label(RichText::new("Журнал").strong());
                    if self.neural_log.is_empty() {
                        ui.label(RichText::new("—").small());
                    }
                    for line in &self.neural_log {
                        ui.label(RichText::new(line).small().monospace());
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Результаты суррогатов (Rust)");
                    if let Some(ds) = &self.neural_dataset {
                        let (h, w) = ds.grid_size();
                        ui.label(format!(
                            "Датасет '{}': {} примеров {}×{} · вход {:?} · цель {:?}",
                            ds.kind.as_str(),
                            ds.samples(),
                            h,
                            w,
                            ds.inputs.shape(),
                            ds.targets.shape()
                        ));
                    } else {
                        ui.label("Сгенерируйте синтетический датасет.");
                    }
                    if let Some(report) = &self.neural_report {
                        ui.separator();
                        ui.label(RichText::new("Обучение U-Net").strong());
                        egui::Grid::new("neural_report_grid")
                            .striped(true)
                            .num_columns(2)
                            .show(ui, |ui| {
                                for (label, value) in [
                                    ("Тип", report.kind.clone()),
                                    ("Параметров", report.parameter_count.to_string()),
                                    ("Эпох / batch", format!("{} / {}", report.epochs, report.batch_size)),
                                    ("Learning rate", format!("{:.2e}", report.lr)),
                                    ("Примеров / сетка", format!("{} / {}", report.samples, report.grid_size)),
                                    ("Начальный loss", format!("{:.5e}", report.initial_loss)),
                                    ("Конечный loss", format!("{:.5e}", report.final_loss)),
                                    ("Время [мс]", report.elapsed_ms.to_string()),
                                    ("Backend", report.backend.clone()),
                                ] {
                                    ui.label(label);
                                    ui.monospace(value);
                                    ui.end_row();
                                }
                            });
                        if !report.epoch_losses.is_empty() {
                            ui.label(RichText::new("Loss по эпохам").small());
                            ui.monospace(
                                report
                                    .epoch_losses
                                    .iter()
                                    .map(|v| format!("{v:.4e}"))
                                    .collect::<Vec<_>>()
                                    .join(" · "),
                            );
                        }
                    }
                    if let Some(m) = &self.neural_heldout {
                        ui.separator();
                        ui.label(
                            RichText::new("Точность на контрольной выборке (held-out, NFR-REL-04)")
                                .strong(),
                        );
                        egui::Grid::new("neural_heldout_grid")
                            .striped(true)
                            .num_columns(2)
                            .show(ui, |ui| {
                                for (label, value) in [
                                    ("MSE", format!("{:.5e}", m.mse)),
                                    ("RMSE", format!("{:.5e}", m.rmse)),
                                    ("MAE", format!("{:.5e}", m.mae)),
                                    ("Max |err|", format!("{:.5e}", m.max_abs)),
                                    ("Примеров", m.samples.to_string()),
                                ] {
                                    ui.label(label);
                                    ui.monospace(value);
                                    ui.end_row();
                                }
                            });
                    }
                    if let Some(pred) = &self.neural_prediction {
                        let out_channels = pred.c;
                        if out_channels > 0 {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Канал визуализации");
                                ui.add(
                                    egui::DragValue::new(&mut self.neural_view_channel)
                                        .clamp_range(0..=out_channels.saturating_sub(1)),
                                );
                            });
                        }
                        let ch = self.neural_view_channel.min(out_channels.saturating_sub(1));
                        ui.horizontal(|ui| {
                            tensor_heatmap_ui(ui, pred, 0, ch, "Предсказание U-Net", 220.0);
                            if let Some(ds) = &self.neural_dataset {
                                tensor_heatmap_ui(ui, &ds.targets, 0, ch, "Целевое поле", 220.0);
                            }
                        });
                    }
                    if let Some(warm) = &self.neural_warm {
                        ui.separator();
                        ui.label(RichText::new("Warm start 3D").strong());
                        ui.monospace(format!(
                            "kind={} shape={:?} backend={}",
                            warm.kind.as_str(),
                            warm.shape,
                            warm.backend
                        ));
                        for ch in 0..warm.shape[0] {
                            let (min_v, max_v) = warm.min_max(ch);
                            ui.monospace(format!("канал {ch}: [{min_v:.4e}; {max_v:.4e}]"));
                        }
                        warm_slice_ui(ui, warm, 0, 260.0);
                    }
                    if let Some(gnn) = &self.gnn_demo {
                        ui.separator();
                        ui.heading("GNN-суррогат (Rust)");
                        ui.monospace(format!(
                            "{} узлов · {} рёбер · backend: {}",
                            gnn.node_count, gnn.edge_count, gnn.backend
                        ));
                        ui.label(RichText::new("Интегралы [Id, Qg, Qd, Qs]").strong());
                        ui.monospace(format!(
                            "Id={:.4e} · Qg={:.4e} · Qd={:.4e} · Qs={:.4e}",
                            gnn.integrals[0], gnn.integrals[1], gnn.integrals[2], gnn.integrals[3]
                        ));
                        ui.label(RichText::new("PINN-лоссы").strong());
                        egui::Grid::new("gnn_pinn_grid")
                            .striped(true)
                            .num_columns(2)
                            .show(ui, |ui| {
                                for (label, value) in [
                                    ("total", gnn.loss.total),
                                    ("data", gnn.loss.l_data),
                                    ("poisson", gnn.loss.l_poisson),
                                    ("continuity", gnn.loss.l_continuity),
                                    ("bc", gnn.loss.l_bc),
                                    ("charge", gnn.loss.l_charge),
                                ] {
                                    ui.label(label);
                                    ui.monospace(format!("{value:.4e}"));
                                    ui.end_row();
                                }
                            });
                        ui.label(RichText::new("Малосигнальный якобиан").strong());
                        ui.monospace(format!(
                            "gm={:.4e} · gds={:.4e} · gmb={:.4e} · Cgg={:.4e} · Cgd={:.4e}",
                            gnn.jacobian.gm,
                            gnn.jacobian.gds,
                            gnn.jacobian.gmb,
                            gnn.jacobian.cgg,
                            gnn.jacobian.cgd
                        ));
                        let gate_color = if gnn.gate.passed {
                            egui::Color32::from_rgb(110, 230, 130)
                        } else {
                            egui::Color32::from_rgb(240, 110, 100)
                        };
                        ui.label(
                            RichText::new(format!(
                                "Гейт качества ВАХ: {} (монотонна: {}, скачок C²: {:.3}, ложных экстремумов: {})",
                                if gnn.gate.passed { "пройден" } else { "не пройден" },
                                if gnn.gate.is_monotonic { "да" } else { "нет" },
                                gnn.gate.max_second_derivative_jump,
                                gnn.gate.spurious_extrema_count
                            ))
                            .color(gate_color),
                        );
                        for d in &gnn.gate.details {
                            ui.label(RichText::new(d).small());
                        }
                        ui.label(RichText::new("Id(Vg) по графу").strong());
                        let points: Vec<[f64; 2]> = gnn
                            .vg_grid
                            .iter()
                            .zip(gnn.id_curve.iter())
                            .map(|(&x, &y)| [x, y])
                            .collect();
                        Plot::new("gnn_iv_plot")
                            .height(220.0)
                            .legend(Legend::default())
                            .show(ui, |plot_ui| {
                                plot_ui.line(
                                    Line::new(PlotPoints::from(points)).name("Id(Vg)"),
                                );
                            });
                        ui.label(RichText::new("Warm start узловых полей").strong());
                        ui.monospace(format!(
                            "psi_0[0]={:.4e} В · n_0[0]={:.4e} см^-3 · p_0[0]={:.4e} см^-3 · T_0[0]={:.1} K",
                            gnn.warm_start.psi_0.first().copied().unwrap_or(0.0),
                            gnn.warm_start.n_0.first().copied().unwrap_or(0.0),
                            gnn.warm_start.p_0.first().copied().unwrap_or(0.0),
                            gnn.warm_start.temperature_0.first().copied().unwrap_or(0.0)
                        ));
                        egui::CollapsingHeader::new("Узловые поля GNN")
                            .default_open(false)
                            .show(ui, |ui| {
                                egui::Grid::new("gnn_node_fields_grid")
                                    .striped(true)
                                    .num_columns(5)
                                    .show(ui, |ui| {
                                        ui.label("#");
                                        ui.label("psi");
                                        ui.label("log10 n");
                                        ui.label("log10 p");
                                        ui.label("T");
                                        ui.end_row();
                                        for (i, chunk) in gnn.node_fields.chunks_exact(4).enumerate() {
                                            ui.monospace(i.to_string());
                                            for &v in chunk {
                                                ui.monospace(format!("{v:.3e}"));
                                            }
                                            ui.end_row();
                                        }
                                    });
                            });
                    }
                });
            });
        });
        if do_generate {
            self.neural_generate_action();
        }
        if do_train {
            self.neural_train_action();
        }
        if do_predict {
            self.neural_predict_action();
        }
        if do_save {
            self.neural_save_action();
        }
        if do_load {
            self.neural_load_action();
        }
        if do_warm {
            self.neural_warm_start_action();
        }
        if do_gnn {
            self.neural_gnn_demo_action();
        }
    }

    fn lattice_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut do_generate = false;
        let mut do_save = false;
        let mut do_load = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(370.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Кристаллическая решётка + Apache Parquet");
                    ui.label(RichText::new(GpuRuntime::status_summary()).small());
                    ui.checkbox(
                        &mut self.gpu_enabled,
                        "Использовать GPU (wgpu · DirectX 12/Vulkan · RTX 40)",
                    );
                    ui.separator();
                    ui.label("Семейство прибора / геометрия");
                    let prev_kind = self.lattice_kind;
                    egui::ComboBox::from_id_source("lattice_kind_combo")
                        .selected_text(self.lattice_kind.as_str())
                        .show_ui(ui, |ui| {
                            for kind in DeviceKind::ALL {
                                ui.selectable_value(&mut self.lattice_kind, kind, kind.as_str());
                            }
                        });
                    if prev_kind != self.lattice_kind {
                        self.parquet_path = format!("data/lattice_{}.parquet", self.lattice_kind.as_str());
                    }
                    let geometry = geometry_for_kind(self.lattice_kind);
                    geometry_preview_ui(ui, &geometry);
                    ui.separator();
                    ui.label("Тип кристаллической ячейки");
                    egui::ComboBox::from_id_source("cell_kind_combo")
                        .selected_text(if self.cell_choice == 0 {
                            "Авто (из геометрии прибора)".to_string()
                        } else {
                            CELL_MATERIALS
                                .get(self.cell_choice - 1)
                                .map(|s| format!("Материал: {s}"))
                                .unwrap_or_else(|| "Авто".into())
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.cell_choice,
                                0,
                                "Авто (из геометрии прибора)",
                            );
                            for (i, slug) in CELL_MATERIALS.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.cell_choice,
                                    i + 1,
                                    format!("Материал: {slug}"),
                                );
                            }
                        });
                    ui.small("Для материала ячейка берётся из каталога структур Браве: алмазная, сфалерит, вюрцит, флюорит, рутил, каменная соль и др.");
                    ui.separator();
                    ui.label("Параметры решётки");
                    egui::Grid::new("lattice_params_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(8.0, 4.0))
                        .show(ui, |ui| {
                            ui.label("Повторы nx × ny × nz");
                            ui.horizontal(|ui| {
                                ui.add(egui::DragValue::new(&mut self.lattice_params.repeats[0]).clamp_range(1..=48));
                                ui.add(egui::DragValue::new(&mut self.lattice_params.repeats[1]).clamp_range(1..=24));
                                ui.add(egui::DragValue::new(&mut self.lattice_params.repeats[2]).clamp_range(1..=24));
                            });
                            ui.end_row();
                            ui.label("Плотность дефектов (доля узлов)");
                            ui.add(egui::DragValue::new(&mut self.lattice_params.defect_density).speed(0.002).clamp_range(0.0..=0.35));
                            ui.end_row();
                            ui.label("Амплитуда деформации");
                            ui.add(egui::DragValue::new(&mut self.lattice_params.amplitude).speed(0.01));
                            ui.end_row();
                            ui.label("Частота поля");
                            ui.add(egui::DragValue::new(&mut self.lattice_params.frequency).speed(0.05));
                            ui.end_row();
                            ui.label("Радиус влияния дефекта σ");
                            ui.add(egui::DragValue::new(&mut self.lattice_params.defect_sigma).speed(0.02));
                            ui.end_row();
                            ui.label("Температура [K]");
                            ui.add(egui::DragValue::new(&mut self.lattice_params.temperature_k).speed(5.0).clamp_range(4.0..=2000.0));
                            ui.end_row();
                        });
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Сгенерировать решётку (GPU)").clicked() {
                            do_generate = true;
                        }
                        if ui.button("Записать Parquet").clicked() {
                            do_save = true;
                        }
                        if ui.button("Прочитать Parquet").clicked() {
                            do_load = true;
                        }
                    });
                    ui.label("Путь к файлу Parquet");
                    ui.add(egui::TextEdit::singleline(&mut self.parquet_path).desired_width(350.0));
                    ui.separator();
                    ui.label("Колонка Parquet для визуализации решётки");
                    egui::ComboBox::from_id_source("lattice_column_combo")
                        .selected_text(self.lattice_column.clone())
                        .show_ui(ui, |ui| {
                            for col in [
                                "strain_x",
                                "strain_y",
                                "defect_energy",
                                "nearest_defect_nm",
                                "site_type",
                            ] {
                                ui.selectable_value(&mut self.lattice_column, col.to_string(), col);
                            }
                        });
                    ui.label("Поворот проекции [°]");
                    ui.add(egui::Slider::new(&mut self.lattice_rotation_deg, 0.0..=90.0));
                    ui.separator();
                    ui.label("Журнал операций (GPU / Parquet)");
                    egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                        for entry in self.parquet_log.iter().rev() {
                            ui.label(RichText::new(entry).small());
                        }
                    });
                    ui.small("Колонки Parquet: site_x, site_y, site_z, strain_x, strain_y, defect_energy, nearest_defect_nm, site_type; PLAIN, UNCOMPRESSED, Data Page v1, один row group.");
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.lattice_results_ui(ui);
                });
            });
        });
        if do_generate {
            self.generate_lattice_action();
        }
        if do_save {
            self.save_lattice_parquet_action();
        }
        if do_load {
            self.load_lattice_parquet_action();
        }
    }

    fn lattice_results_ui(&self, ui: &mut egui::Ui) {
        ui.heading("Визуализация решётки и операций Parquet");
        if let Some(snap) = &self.lattice_snapshot {
            ui.label(format!(
                "{} · {} · {} узлов · backend: {}",
                snap.device_kind, snap.material, snap.metrics.total_sites, snap.backend
            ));
            egui::Grid::new("lattice_metrics_grid")
                .striped(true)
                .show(ui, |ui| {
                    for (label, value) in [
                        (
                            "Средняя деформация",
                            format!("{:.4e}", snap.metrics.mean_strain),
                        ),
                        (
                            "Макс. |деформация|",
                            format!("{:.4e}", snap.metrics.max_abs_strain),
                        ),
                        (
                            "Средняя энергия [эВ]",
                            format!("{:.4e}", snap.metrics.mean_energy),
                        ),
                        (
                            "Макс. энергия [эВ]",
                            format!("{:.4e}", snap.metrics.max_energy),
                        ),
                        ("Вакансии", snap.metrics.vacancy_count.to_string()),
                        ("Междоузельные", snap.metrics.interstitial_count.to_string()),
                        (
                            "Среднее расстояние до дефекта [нм]",
                            format!("{:.3}", snap.metrics.mean_nearest_defect_nm),
                        ),
                    ] {
                        ui.label(label);
                        ui.monospace(value);
                        ui.end_row();
                    }
                });
            lattice_canvas_ui(ui, snap, &self.lattice_column, self.lattice_rotation_deg);
            lattice_histogram_ui(ui, snap, &self.lattice_column);
        } else {
            ui.label("Решётка ещё не сгенерирована. Нажмите «Сгенерировать решётку (GPU)».");
        }
        if let Some(info) = &self.parquet_info {
            ui.separator();
            ui.heading("Apache Parquet: структура файла");
            egui::Grid::new("parquet_info_grid")
                .striped(true)
                .show(ui, |ui| {
                    ui.label("Файл");
                    ui.monospace(&info.path);
                    ui.end_row();
                    ui.label("Размер / footer");
                    ui.monospace(format!("{} Б / {} Б", info.file_bytes, info.footer_bytes));
                    ui.end_row();
                    ui.label("Строк / колонок / row groups");
                    ui.monospace(format!(
                        "{} / {} / {}",
                        info.num_rows,
                        info.columns.len(),
                        info.row_groups
                    ));
                    ui.end_row();
                    ui.label("Создано");
                    ui.monospace(&info.created_by);
                    ui.end_row();
                });
            ui.label("Страницы данных (по одной на колонку):");
            egui::Grid::new("parquet_pages_grid")
                .striped(true)
                .show(ui, |ui| {
                    ui.strong("колонка");
                    ui.strong("значений");
                    ui.strong("сжато / без сжатия");
                    ui.strong("offset");
                    ui.end_row();
                    for page in &info.pages {
                        let label = if page.column == self.lattice_column {
                            RichText::new(&page.column)
                                .color(egui::Color32::YELLOW)
                                .strong()
                        } else {
                            RichText::new(&page.column)
                        };
                        ui.label(label);
                        ui.monospace(page.num_values.to_string());
                        ui.monospace(format!(
                            "{} / {} Б",
                            page.compressed_bytes, page.uncompressed_bytes
                        ));
                        ui.monospace(page.data_offset.to_string());
                        ui.end_row();
                    }
                });
            egui::CollapsingHeader::new("Метаданные Parquet (KeyValue)").show(ui, |ui| {
                for (k, v) in &info.metadata {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(k);
                        let short = if v.len() > 160 {
                            format!("{}…", &v[..160])
                        } else {
                            v.clone()
                        };
                        ui.monospace(short);
                    });
                }
            });
        }
    }

    fn defects_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut do_calc = false;
        let mut do_map = false;
        let mut do_map_from_lattice = false;
        let mut do_save_db = false;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(380.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Расчёт дефектов кристалла");
                    ui.label(RichText::new(GpuRuntime::status_summary()).small());
                    ui.separator();
                    ui.label("Семейство прибора");
                    let prev = self.defect_kind;
                    egui::ComboBox::from_id_source("defect_kind_combo")
                        .selected_text(self.defect_kind.as_str())
                        .show_ui(ui, |ui| {
                            for kind in DeviceKind::ALL {
                                ui.selectable_value(&mut self.defect_kind, kind, kind.as_str());
                            }
                        });
                    if prev != self.defect_kind {
                        self.defect_params = DefectParams::for_device_kind(self.defect_kind);
                        self.defect_report = None;
                    }
                    let geometry = geometry_for_kind(self.defect_kind);
                    geometry_preview_ui(ui, &geometry);
                    ui.separator();
                    egui::Grid::new("defect_params_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(8.0, 4.0))
                        .show(ui, |ui| {
                            num_field(
                                ui,
                                "T процесса [K]",
                                &mut self.defect_params.process_temperature_k,
                            );
                            num_field(
                                ui,
                                "T эксплуатации [K]",
                                &mut self.defect_params.operating_temperature_k,
                            );
                            num_field(
                                ui,
                                "E_f вакансии [эВ]",
                                &mut self.defect_params.vacancy_formation_ev,
                            );
                            num_field(
                                ui,
                                "E_f междоузельной [эВ]",
                                &mut self.defect_params.interstitial_formation_ev,
                            );
                            num_field(
                                ui,
                                "Термобюджет [мин @1000°C]",
                                &mut self.defect_params.thermal_budget_min,
                            );
                            num_field(
                                ui,
                                "Рассогласование решётки [%]",
                                &mut self.defect_params.lattice_mismatch_pct,
                            );
                            num_field(
                                ui,
                                "Механический стресс [МПа]",
                                &mut self.defect_params.stress_mpa,
                            );
                            num_field(
                                ui,
                                "Плотность дефектов [см⁻²]",
                                &mut self.defect_params.process_defect_density_cm2,
                            );
                            num_field(
                                ui,
                                "Доля killer-дефектов",
                                &mut self.defect_params.killer_fraction,
                            );
                            num_field(
                                ui,
                                "Площадь кристалла [см²]",
                                &mut self.defect_params.die_area_cm2,
                            );
                            num_field(
                                ui,
                                "Кластеризация α",
                                &mut self.defect_params.clustering_alpha,
                            );
                            num_field(
                                ui,
                                "Мин. размер [нм]",
                                &mut self.defect_params.min_feature_nm,
                            );
                        });
                    if ui.button("Рассчитать дефекты").clicked() {
                        do_calc = true;
                    }
                    if ui.button("💾 отчёт в SQLite").clicked() {
                        do_save_db = true;
                    }
                    ui.separator();
                    ui.label("Пространственная карта дефектов");
                    egui::Grid::new("defect_map_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(8.0, 4.0))
                        .show(ui, |ui| {
                            ui.label("Количество дефектов");
                            ui.add(
                                egui::DragValue::new(&mut self.defect_map_count)
                                    .clamp_range(1..=5000),
                            );
                            ui.end_row();
                            ui.label("Кластеров");
                            ui.add(
                                egui::DragValue::new(&mut self.defect_cluster_count)
                                    .clamp_range(1..=64),
                            );
                            ui.end_row();
                            ui.label("Доля кластеризованных");
                            ui.add(egui::Slider::new(&mut self.defect_clustering, 0.0..=1.0));
                            ui.end_row();
                            ui.label("Ширина ядра σ");
                            ui.add(
                                egui::DragValue::new(&mut self.defect_sigma)
                                    .speed(0.01)
                                    .clamp_range(0.02..=0.5),
                            );
                            ui.end_row();
                            ui.label("Сетка карты");
                            ui.add(
                                egui::DragValue::new(&mut self.defect_grid_n).clamp_range(8..=128),
                            );
                            ui.end_row();
                            ui.label("Seed");
                            ui.add(egui::DragValue::new(&mut self.defect_seed));
                            ui.end_row();
                        });
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Карта дефектов (GPU)").clicked() {
                            do_map = true;
                        }
                        if ui.button("Карта по решётке").clicked() {
                            do_map_from_lattice = true;
                        }
                    });
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.defect_results_ui(ui);
                });
            });
        });
        if do_calc {
            self.calculate_defects_action();
        }
        if do_save_db {
            self.save_defect_report_action();
        }
        if do_map {
            self.compute_defect_map_action();
        }
        if do_map_from_lattice {
            self.defect_map_from_lattice_action();
        }
    }

    fn defect_results_ui(&self, ui: &mut egui::Ui) {
        ui.heading("Дефекты и выход годных");
        if let Some(report) = &self.defect_report {
            ui.label(format!(
                "{} · механизм: {} · backend: {}",
                report.material, report.dominant_mechanism, report.backend
            ));
            egui::Grid::new("defect_report_grid")
                .striped(true)
                .show(ui, |ui| {
                    for (label, value) in [
                        (
                            "Узлов решётки [см⁻³]",
                            format!("{:.3e}", report.lattice_sites_cm3),
                        ),
                        (
                            "Вакансии (процесс) [см⁻³]",
                            format!("{:.3e}", report.vacancy_conc_process_cm3),
                        ),
                        (
                            "Междоузельные (процесс) [см⁻³]",
                            format!("{:.3e}", report.interstitial_conc_process_cm3),
                        ),
                        (
                            "Пары Френкеля [см⁻³]",
                            format!("{:.3e}", report.frenkel_pairs_process_cm3),
                        ),
                        (
                            "Вакансии (эксплуатация) [см⁻³]",
                            format!("{:.3e}", report.vacancy_conc_operating_cm3),
                        ),
                        (
                            "Диффузионная длина [нм]",
                            format!("{:.3}", report.diffusion_length_nm),
                        ),
                        (
                            "Плотность дислокаций [см⁻²]",
                            format!("{:.3e}", report.dislocation_density_cm2),
                        ),
                        (
                            "Вероятность дефектов упаковки",
                            format!("{:.3e}", report.stacking_fault_probability),
                        ),
                        (
                            "Критический размер дефекта [нм]",
                            format!("{:.2}", report.critical_defect_size_nm),
                        ),
                        (
                            "Killer-дефекты [см⁻²]",
                            format!("{:.3e}", report.killer_defect_density_cm2),
                        ),
                        ("Yield Poisson", format!("{:.4}", report.yield_poisson)),
                        ("Yield Murphy", format!("{:.4}", report.yield_murphy)),
                        ("Yield Seeds", format!("{:.4}", report.yield_seeds)),
                        (
                            "Yield Negative Binomial",
                            format!("{:.4}", report.yield_negative_binomial),
                        ),
                        (
                            "Yield Defect-Limited",
                            format!("{:.4}", report.yield_defect_limited),
                        ),
                    ] {
                        ui.label(label);
                        ui.monospace(value);
                        ui.end_row();
                    }
                });
            yield_bars_ui(ui, report);
        } else {
            ui.label("Нажмите «Рассчитать дефекты» для получения отчёта.");
        }
        if let Some(map) = &self.defect_map {
            ui.separator();
            ui.label(format!(
                "Карта дефектов: {}×{} · точек {} · горячих зон {} · max {:.3} · mean {:.3} · backend: {}",
                map.width, map.height, map.defect_count, map.hot_spots,
                map.max_density, map.mean_density, map.backend
            ));
            defect_map_canvas_ui(ui, map);
        }
    }

    /// Трассировка лучей непрерывного поля: настройки и отрисовка изображения.
    fn raytrace_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Трассировка лучей (непрерывные поля)");
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.rt_forward, "Прямая (от источников)");
            ui.label("Шаги:");
            ui.add(egui::Slider::new(&mut self.rt_steps, 32.0..=256.0));
            ui.label("Экспозиция:");
            ui.add(egui::Slider::new(&mut self.rt_exposure, 0.3..=4.0));
            ui.label("Разрешение:");
            egui::ComboBox::from_id_source("rt_resolution")
                .selected_text(format!("{}", self.rt_resolution))
                .show_ui(ui, |ui| {
                    for r in [160usize, 240, 320, 480] {
                        ui.selectable_value(&mut self.rt_resolution, r, format!("{r}"));
                    }
                });
            if ui.button("🔍 Трассировать").clicked() {
                self.run_raytrace_action();
            }
        });
        if self.lab_fields.is_empty() {
            ui.small("Выполните расчёт поля — изображение строится трассировкой лучей через трилинейно интерполированный объём.");
            return;
        }
        if let Some(img) = &self.raytrace_image {
            let image = egui::ColorImage::from_rgba_unmultiplied(
                [img.width, img.height],
                &img.rgba,
            );
            let handle = ui
                .ctx()
                .load_texture("raytrace_field", image, egui::TextureOptions::LINEAR);
            ui.add(
                egui::Image::new(egui::ImageSource::Texture((&handle).into()))
                .max_width(640.0)
                .max_height(480.0),
            );
            ui.small(format!("Бекенд: {}", img.backend));
        }
    }

    /// Монте-Карло выхода годных: 10⁶ приборов каждого семейства на подложках.
    fn yield_mc_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Монте-Карло: распределение выхода годных");
        ui.horizontal_wrapped(|ui| {
            ui.label("Кристаллов на семейство:");
            ui.add(
                egui::DragValue::new(&mut self.yield_mc_dies)
                    .speed(100_000.0)
                    .clamp_range(1_000.0..=5_000_000.0),
            );
            if ui.button("🎲 Прогон (фоновый поток)").clicked() {
                self.run_yield_mc_action();
            }
            if self.bg_job.is_some() {
                ui.label(RichText::new("⏳ фоновый расчёт…").color(egui::Color32::YELLOW));
            }
        });
        let Some(summary) = &self.yield_mc else {
            ui.small("Прогон моделирует логнормальный межпластинный разброс плотности killer-дефектов и пуассоновское распределение их числа по кристаллам.");
            return;
        };
        ui.label(format!(
            "Симулировано кристаллов: {} · {} · {} мс",
            summary.total_simulated, summary.backend, summary.elapsed_ms
        ));
        for (kind_idx, kind) in summary.kinds.iter().enumerate() {
            egui::CollapsingHeader::new(format!("📞 {}", kind.device_label))
                .default_open(kind_idx == 0)
                .show(ui, |ui| {
                    for substrate in &kind.substrates {
                        ui.add(
                            egui::ProgressBar::new(substrate.yield_frac as f32)
                                .text(format!(
                                    "{}: выход {:.2}% (брак {} из {})",
                                    substrate.substrate_label,
                                    substrate.yield_frac * 100.0,
                                    substrate.failed,
                                    substrate.dies
                                ))
                                .desired_width(560.0),
                        );
                    }
                    // Гистограмма числа killer-дефектов на кристалл (первая подложка).
                    let hist = &kind.substrates[0].killer_histogram;
                    let max_bin = hist.iter().cloned().fold(1u64, u64::max) as f32;
                    ui.label(RichText::new(format!(
                        "Гистограмма killer-дефектов на кристалл ({}):",
                        kind.substrates[0].substrate_label
                    )).small());
                    let height = 80.0;
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width().min(560.0), height),
                        egui::Sense::hover(),
                    );
                    let painter = ui.painter_at(rect);
                    let bins = hist.len();
                    let bw = rect.width() / bins as f32;
                    for (i, &count) in hist.iter().enumerate() {
                        if count == 0 {
                            continue;
                        }
                        let h = (count as f32 / max_bin) * (height - 12.0);
                        let x0 = rect.left() + i as f32 * bw;
                        painter.rect_filled(
                            egui::Rect::from_min_size(
                                egui::pos2(x0 + 1.0, rect.bottom() - h),
                                egui::vec2(bw - 2.0, h),
                            ),
                            2.0,
                            heat_color(count as f32 / max_bin),
                        );
                    }
                    painter.rect_filled(rect, 0.0, egui::Stroke::new(1.0_f32, egui::Color32::GRAY).color);                });
        }
    }

    /// Вкладка радифизических испытаний тестовых ячеек.
    fn testcells_tab_ui(&mut self, ui: &mut egui::Ui) {
        let mut do_run = false;
        let mut do_save = false;
        let mut preview_cell: Option<TestCell> = None;
        if self.testcell_cells.is_empty() {
            self.testcell_cells = TestCell::preset_all();
        }
        if self.testcell_selected.len() != self.testcell_cells.len() {
            self.testcell_selected = vec![true; self.testcell_cells.len()];
        }
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(360.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Тест-ячейки и радифизические испытания");
                    ui.small("Методика по memristor_controller: Forming → ISPP Write-Verify → RZ Soft-Read (LLR) → Endurance → Retention → I–V гистерезис → BCH(31,21).");
                    ui.small("RLC-нагрузка настраивается для каждой ячейки; при изменении R/C/L кривые реакции перестраиваются сразу.");
                    ui.separator();
                    ui.label("Конфигурация испытаний");
                    egui::Grid::new("testcell_cfg_grid")
                        .num_columns(2)
                        .spacing(egui::vec2(8.0, 4.0))
                        .show(ui, |ui| {
                            ui.label("Импульсов ISPP (макс.)");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.ispp_max_pulses)
                                    .clamp_range(1..=64),
                            );
                            ui.end_row();
                            ui.label("Шаг ISPP [В]");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.ispp_step_v)
                                    .speed(0.01),
                            );
                            ui.end_row();
                            ui.label("Напряжение чтения [В]");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.v_read_v)
                                    .speed(0.01),
                            );
                            ui.end_row();
                            ui.label("Циклов endurance");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.endurance_cycles)
                                    .speed(1000.0)
                                    .clamp_range(100..=1_000_000),
                            );
                            ui.end_row();
                            ui.label("Время retention [с]");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.retention_s)
                                    .speed(100.0),
                            );
                            ui.end_row();
                            ui.label("Температура [K]");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.temperature_k)
                                    .speed(5.0),
                            );
                            ui.end_row();
                            ui.label("Ток верификации [мкА]");
                            ui.add(
                                egui::DragValue::new(&mut self.testcell_config.verify_current_ua)
                                    .speed(1.0),
                            );
                            ui.end_row();
                        });
                    ui.separator();
                    ui.label("Набор тестовых ячеек (RLC-нагрузка — для каждой)");
                    for i in 0..self.testcell_cells.len() {
                        let id = self.testcell_cells[i].id.clone();
                        let label = self.testcell_cells[i].label.clone();
                        ui.checkbox(
                            &mut self.testcell_selected[i],
                            format!("{id} — {label}"),
                        );
                        let n = self.testcell_cells[i].access_transistors;
                        let kind = if n == 0 {
                            "0T1R".to_string()
                        } else {
                            format!("{n}T1R")
                        };
                        ui.horizontal(|ui| {
                            ui.add_space(20.0);
                            ui.monospace(kind);
                            ui.label("R");
                            let r_ch = ui
                                .add(
                                    egui::DragValue::new(
                                        &mut self.testcell_cells[i].custom_load_ohm,
                                    )
                                    .speed(50.0)
                                    .clamp_range(0.0..=1.0e9)
                                    .suffix(" Ом"),
                                )
                                .changed();
                            ui.label("C");
                            let c_ch = ui
                                .add(
                                    egui::DragValue::new(
                                        &mut self.testcell_cells[i].custom_load_cap_nf,
                                    )
                                    .speed(0.5)
                                    .clamp_range(0.0..=1.0e3)
                                    .suffix(" нФ"),
                                )
                                .changed();
                            ui.label("L");
                            let l_ch = ui
                                .add(
                                    egui::DragValue::new(
                                        &mut self.testcell_cells[i].custom_load_ind_uh,
                                    )
                                    .speed(0.5)
                                    .clamp_range(0.0..=1.0e6)
                                    .suffix(" мкГн"),
                                )
                                .changed();
                            if r_ch || c_ch || l_ch {
                                preview_cell = Some(self.testcell_cells[i].clone());
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.add_space(20.0);
                            let cell = &self.testcell_cells[i];
                            let (z1m, _) = cell.load_impedance(1.0e6);
                            ui.small(format!(
                                "R_series = {:.0} Ом; |Z| @ 1 МГц = {:.1} кОм",
                                cell.series_load_ohm(),
                                z1m / 1e3
                            ));
                        });
                    }
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("⚡ Провести испытания (фон. поток)").clicked() {
                            do_run = true;
                        }
                        if self.bg_job.is_some() {
                            ui.label(RichText::new("⏳ испытания…").color(egui::Color32::YELLOW));
                        }
                    });
                    if ui.button("💾 сохранить прогоны в SQLite").clicked() {
                        do_save = true;
                    }
                    let preview = self.testcell_preview.clone();
                    if let Some((label, lr)) = &preview {
                        ui.separator();
                        ui.strong(format!("Реакция на нагрузку — {label}"));
                        let iv_f: PlotPoints = lr
                            .iv_v
                            .iter()
                            .zip(lr.i_forward_a.iter())
                            .map(|(&v, &i)| [v, i * 1e6])
                            .collect();
                        let iv_b: PlotPoints = lr
                            .iv_v
                            .iter()
                            .rev()
                            .zip(lr.i_backward_a.iter())
                            .map(|(&v, &i)| [v, i * 1e6])
                            .collect();
                        Plot::new("tc_load_iv_preview")
                            .height(160.0)
                            .legend(Legend::default())
                            .x_axis_label("U драйвера [В]")
                            .y_axis_label("ток I [мкА]")
                            .show(ui, |plot_ui| {
                                plot_ui.line(Line::new(iv_f).name("прямой ход"));
                                plot_ui.line(Line::new(iv_b).name("обратный ход"));
                            });
                        let z_pts: PlotPoints = lr
                            .freq_hz
                            .iter()
                            .zip(lr.z_mag_ohm.iter())
                            .map(|(&f, &z)| [f.log10(), z.max(1e-3).log10()])
                            .collect();
                        Plot::new("tc_load_z_preview")
                            .height(120.0)
                            .x_axis_label("lg f [Гц]")
                            .y_axis_label("lg|Z| [Ом]")
                            .show(ui, |plot_ui| {
                                plot_ui.line(Line::new(z_pts).name("|Z| нагрузки"));
                            });
                        let ph_pts: PlotPoints = lr
                            .freq_hz
                            .iter()
                            .zip(lr.z_phase_deg.iter())
                            .map(|(&f, &p)| [f.log10(), p])
                            .collect();
                        Plot::new("tc_load_phase_preview")
                            .height(120.0)
                            .include_y(-90.0)
                            .include_y(90.0)
                            .x_axis_label("lg f [Гц]")
                            .y_axis_label("фаза [град]")
                            .show(ui, |plot_ui| {
                                plot_ui.line(Line::new(ph_pts).name("arg Z"));
                            });
                        ui.small(format!(
                            "резонанс {:.2e} Гц; τ = {:.2e} с",
                            lr.resonance_hz, lr.tau_s
                        ));
                    }
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Результаты испытаний");
                    match &self.testcell_reports {
                        Some(reports) => {
                            for report in reports {
                                let status = if report.passed { "✔ ПРОЙДЕНЫ" } else { "⛔ ЕСТЬ ОТКАЗЫ" };
                                ui.heading(format!("{} — {}", report.cell_label, status));
                                egui::Grid::new(format!("tc_grid_{}", report.cell_id))
                                    .striped(true)
                                    .show(ui, |ui| {
                                        for (label, value) in [
                                            ("Forming", format!("{} (V={:.2} В)", if report.formed { "да" } else {"нет"}, report.v_form_actual_v)),
                                            ("ISPP импульсов", report.ispp_pulses_used.to_string()),
                                            ("R_LRS [Ом]", format!("{:.0}", report.r_lrs_ohm)),
                                            ("R_HRS [Ом]", format!("{:.0}", report.r_hrs_ohm)),
                                            ("Окно HRS/LRS", format!("{:.0}×", report.window_ratio)),
                                            ("Транзисторов доступа", if report.access_transistors == 0 { "0 (0T1R)".to_string() } else { format!("{} ({}T1R)", report.access_transistors, report.access_transistors) }),
                                            ("R_series [Ом]", format!("{:.0}", report.series_load_ohm)),
                                            ("I_compliance [мА]", format!("{:.2}", report.compliance_ma)),
                                            ("Резонанс нагрузки", report.load_response.as_ref().map_or_else(|| "—".to_string(), |lr| if lr.resonance_hz > 0.0 { format!("{:.2e} Гц", lr.resonance_hz) } else { "нет LC".into() })),
                                            ("Endurance до отказа", report.endurance_to_failure.to_string()),
                                            ("Дрейф retention", format!("{:.3}", report.retention_drift)),
                                            ("BER после BCH", format!("{:.2e}", report.ber_with_bch)),
                                        ] {
                                            ui.label(label);
                                            ui.monospace(value);
                                            ui.end_row();
                                        }
                                    });
                                // I–V гистерезис
                                let points_fwd: PlotPoints = report
                                    .iv
                                    .v_forward
                                    .iter()
                                    .zip(report.iv.i_forward_a.iter())
                                    .map(|(&x, &y)| [x, y * 1e6])
                                    .collect();
                                let points_bwd: PlotPoints = report
                                    .iv
                                    .v_backward
                                    .iter()
                                    .zip(report.iv.i_backward_a.iter())
                                    .map(|(&x, &y)| [x, y * 1e6])
                                    .collect();
                                Plot::new(format!("tc_iv_{}", report.cell_id))
                                    .height(180.0)
                                    .legend(Legend::default())
                                    .x_axis_label("U [В]")
                                    .y_axis_label("I [мкА]")
                                    .show(ui, |plot_ui| {
                                        plot_ui.line(
                                            Line::new(points_fwd).name("I–V прямой ход (мкА)"),
                                        );
                                        plot_ui.line(
                                            Line::new(points_bwd).name("I–V обратный ход (мкА)"),
                                        );
                                    });
                                // Endurance: R после RESET при циклировании
                                let end_pts: PlotPoints = report
                                    .endurance_curve
                                    .iter()
                                    .map(|p| [p[0], p[1]])
                                    .collect();
                                Plot::new(format!("tc_end_{}", report.cell_id))
                                    .height(140.0)
                                    .legend(Legend::default())
                                    .x_axis_label("циклы")
                                    .y_axis_label("R [Ом]")
                                    .show(ui, |plot_ui| {
                                        plot_ui.line(
                                            Line::new(end_pts).name("R после RESET"),
                                        );
                                    });
                                // Retention: дрейф R со временем (Arrhenius)
                                let ret_pts: PlotPoints = report
                                    .retention_curve
                                    .iter()
                                    .map(|p| [p[0], p[1]])
                                    .collect();
                                Plot::new(format!("tc_ret_{}", report.cell_id))
                                    .height(140.0)
                                    .legend(Legend::default())
                                    .x_axis_label("t [с]")
                                    .y_axis_label("R [Ом]")
                                    .show(ui, |plot_ui| {
                                        plot_ui.line(
                                            Line::new(ret_pts).name("R retention"),
                                        );
                                    });
                                // Реакция на кастомную RLC-нагрузку
                                if let Some(lr) = &report.load_response {
                                    let lv_f: PlotPoints = lr
                                        .iv_v
                                        .iter()
                                        .zip(lr.i_forward_a.iter())
                                        .map(|(&v, &i)| [v, i * 1e6])
                                        .collect();
                                    let lv_b: PlotPoints = lr
                                        .iv_v
                                        .iter()
                                        .rev()
                                        .zip(lr.i_backward_a.iter())
                                        .map(|(&v, &i)| [v, i * 1e6])
                                        .collect();
                                    Plot::new(format!("tc_load_iv_{}", report.cell_id))
                                        .height(150.0)
                                        .legend(Legend::default())
                                        .x_axis_label("U драйвера [В]")
                                        .y_axis_label("I [мкА]")
                                        .show(ui, |plot_ui| {
                                            plot_ui.line(
                                                Line::new(lv_f)
                                                    .name("I–V через нагрузку (прямой)"),
                                            );
                                            plot_ui.line(
                                                Line::new(lv_b)
                                                    .name("I–V через нагрузку (обратный)"),
                                            );
                                        });
                                }
                                for stage in &report.stages {
                                    let mark = if stage.passed { "✔" } else { "⛔" };
                                    ui.label(RichText::new(format!(
                                        "{mark} {}: {}",
                                        stage.name,
                                        stage.metrics_json
                                    ))
                                    .small());
                                }
                                ui.separator();
                            }
                        }
                        None => {
                            ui.label("Испытания ещё не проводились. Выберите ячейки и запустите прогон.");
                        }
                    }
                });
            });
        });
        if let Some(cell) = preview_cell {
            // Реактивная перестройка кривой при изменении R/C/L — без
            // полного радифизического прогона (счёт дешёвый, до ~мс).
            let resp = run_load_response(&cell, &self.testcell_config);
            self.testcell_preview = Some((cell.label.clone(), resp));
        }
        if do_run {
            self.run_testcells_action();
        }
        if do_save {
            self.save_testcell_runs_action();
        }
    }

    /// Сохранить прогоны испытаний в SQLite (таблица test_cell_runs).
    fn save_testcell_runs_action(&mut self) {
        let Some(store) = &self.store else {
            self.error = Some("БД не открыта".into());
            return;
        };
        let Some(reports) = &self.testcell_reports else {
            self.error = Some("Сначала проведите испытания".into());
            return;
        };
        let config_json = serde_json::to_value(&self.testcell_config).unwrap_or_default();
        let mut saved = 0usize;
        for report in reports {
            let report_json = serde_json::to_value(report).unwrap_or_default();
            if store.save_test_cell_run(&config_json, &report_json).is_ok() {
                saved += 1;
            }
        }
        self.status = format!("Прогонов сохранено в SQLite: {saved}");
        self.error = None;
    }

    fn tab_bar_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::horizontal().show(ui, |ui| {
            ui.horizontal(|ui| {
            for (tab, label) in [
                (Tab::Lab, "Лаборатория"),
                (Tab::Operations, "Операции"),
                (Tab::Routes, "Маршруты"),
                (Tab::Batches, "Партии"),
                (Tab::Jobs, "Джобы"),
                (Tab::Calc, "Расчёт пластины / элемента"),
                (Tab::Materials, "Материалы"),
                (Tab::Pdk, "PDK"),
                (Tab::PdkLayers, "Слои PDK"),
                (Tab::Presets, "Пресеты подложек"),
                (Tab::Lattice, "Решётка / Parquet"),
                (Tab::Defects, "Дефекты"),
                (Tab::SystemScan, "Сканер ПК"),
                (Tab::Neural, "Нейросети (Rust)"),
                (Tab::TestCells, "Тест-ячейки"),
            ] {
                ui.selectable_value(&mut self.tab, tab, label);
            }
            });
        });
    }
}

fn layer_role_color(role: &str) -> egui::Color32 {
    match role {
        "substrate" => egui::Color32::from_rgb(120, 108, 96),
        "box" | "buffer" => egui::Color32::from_rgb(110, 140, 170),
        "channel" | "switching" => egui::Color32::from_rgb(50, 190, 240),
        "gate" => egui::Color32::from_rgb(255, 150, 50),
        "gate_dielectric" | "barrier" => egui::Color32::from_rgb(250, 220, 80),
        "source_drain" | "source" | "drain" => egui::Color32::from_rgb(80, 210, 120),
        "electrode" | "contact" => egui::Color32::from_rgb(220, 225, 235),
        "spacer" | "passivation" | "reservoir" | "pocket" => egui::Color32::from_rgb(170, 120, 230),
        _ => egui::Color32::from_rgb(160, 170, 185),
    }
}

struct LabDisplayLayer {
    name: String,
    material: String,
    thickness_nm: f64,
    z_lo: f32,
    z_hi: f32,
    color: egui::Color32,
    footprints: Vec<LabFootprint>,
}

#[derive(Clone, Copy)]
struct LabFootprint {
    x_lo: f32,
    x_hi: f32,
    y_lo: f32,
    y_hi: f32,
}

struct LabGeometryDisplay {
    x_half: f32,
    y_half: f32,
    z_min: f32,
    z_max: f32,
    layers: Vec<LabDisplayLayer>,
}

fn lab_geometry_display(geometry: &DeviceGeometry) -> LabGeometryDisplay {
    let lx = geometry.bounding_box_nm[0].abs().max(1.0) as f32;
    let ly = geometry.bounding_box_nm[1].abs().max(1.0) as f32;
    let max_xy = lx.max(ly).max(1e-6);
    let x_half = 0.5 * lx / max_xy;
    let y_half = 0.5 * ly / max_xy;
    let z_half = 0.55;

    // Кусочно-степенное сжатие Z: каждый реальный интервал толщины
    // отображается пропорционально thickness^0.30, поэтому тонкие
    // оксид/канальные слои остаются видимыми рядом с массивной подложкой.
    let mut bounds: Vec<f64> = geometry
        .layers
        .iter()
        .flat_map(|l| [l.z_from_nm, l.z_to_nm])
        .filter(|z| z.is_finite())
        .collect();
    bounds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    bounds.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    if bounds.len() < 2 {
        bounds = vec![0.0, geometry.total_thickness_nm().max(1.0)];
    }
    let mut display_pos = vec![0.0_f32; bounds.len()];
    for i in 0..bounds.len() - 1 {
        let w = (bounds[i + 1] - bounds[i]).abs().max(1e-12);
        display_pos[i + 1] = display_pos[i] + w.powf(0.30) as f32;
    }
    let total_display = display_pos.last().copied().unwrap_or(1.0).max(1e-6);
    let map_z = |z: f64| -> f32 {
        let s = if z <= bounds[0] {
            display_pos[0]
        } else if z >= bounds[bounds.len() - 1] {
            display_pos[bounds.len() - 1]
        } else {
            let mut value = display_pos[0];
            for i in 0..bounds.len() - 1 {
                if z >= bounds[i] && z <= bounds[i + 1] {
                    let span = (bounds[i + 1] - bounds[i]).max(1e-12);
                    let frac = ((z - bounds[i]) / span).clamp(0.0, 1.0) as f32;
                    value = display_pos[i] + frac * (display_pos[i + 1] - display_pos[i]);
                    break;
                }
            }
            value
        };
        ((s / total_display) * 2.0 - 1.0) * z_half
    };

    let mut layers = Vec::with_capacity(geometry.layers.len());
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for layer in &geometry.layers {
        let a = map_z(layer.z_from_nm.min(layer.z_to_nm));
        let b = map_z(layer.z_from_nm.max(layer.z_to_nm));
        let (mut lo, mut hi) = (a.min(b), a.max(b));
        if hi - lo < 0.006 {
            let mid = 0.5 * (lo + hi);
            lo = mid - 0.003;
            hi = mid + 0.003;
        }
        z_min = z_min.min(lo);
        z_max = z_max.max(hi);
        layers.push(LabDisplayLayer {
            name: layer.name.clone(),
            material: layer.material.clone(),
            thickness_nm: layer.thickness_nm,
            z_lo: lo,
            z_hi: hi,
            color: layer_role_color(&layer.role),
            footprints: lab_layer_footprints(geometry, layer, max_xy, x_half, y_half),
        });
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        z_min = -z_half;
        z_max = z_half;
    }
    LabGeometryDisplay {
        x_half,
        y_half,
        z_min,
        z_max,
        layers,
    }
}

fn lab_layer_footprints(
    geometry: &DeviceGeometry,
    layer: &tspice_solver::geometry::GeometryLayer,
    max_xy: f32,
    x_half: f32,
    y_half: f32,
) -> Vec<LabFootprint> {
    let parameter = |key: &str, fallback: f32| {
        geometry
            .parameters
            .get(key)
            .copied()
            .filter(|value| value.is_finite() && *value > 0.0)
            .map(|value| value as f32)
            .unwrap_or(fallback)
    };
    let bounds = |x_center_nm: f32, x_size_nm: f32, y_center_nm: f32, y_size_nm: f32| {
        let half_scale = (2.0 * max_xy).max(1e-6);
        let x_center = x_center_nm / max_xy;
        let y_center = y_center_nm / max_xy;
        let x_radius = x_size_nm / half_scale;
        let y_radius = y_size_nm / half_scale;
        LabFootprint {
            x_lo: (x_center - x_radius).clamp(-x_half, x_half),
            x_hi: (x_center + x_radius).clamp(-x_half, x_half),
            y_lo: (y_center - y_radius).clamp(-y_half, y_half),
            y_hi: (y_center + y_radius).clamp(-y_half, y_half),
        }
    };
    let [device_length_nm, device_width_nm, _] = geometry.bounding_box_nm.map(|v| v as f32);
    let role = layer.role.as_str();
    let kind = geometry.kind.as_str();

    if role == "channel" {
        let (width_nm, count, pitch_nm) = match kind {
            "finfet" => {
                let count = parameter("fin_count", 1.0).round().clamp(1.0, 16.0) as usize;
                (
                    parameter("fin_width_nm", device_width_nm * 0.1),
                    count,
                    parameter("fin_pitch_nm", device_width_nm / count as f32),
                )
            }
            "gaa_nanosheet" => (parameter("sheet_width_nm", device_width_nm * 0.4), 1, 0.0),
            "gaa_nanowire" => (parameter("wire_diameter_nm", device_width_nm * 0.2), 1, 0.0),
            _ => (device_width_nm, 1, 0.0),
        };
        let channel_length = parameter("channel_length_nm", device_length_nm).min(device_length_nm);
        return (0..count)
            .map(|index| {
                let center_y = (index as f32 - (count - 1) as f32 * 0.5) * pitch_nm;
                bounds(0.0, channel_length, center_y, width_nm)
            })
            .collect();
    }

    if matches!(role, "source_drain" | "source" | "drain") {
        let contact_length = (device_length_nm * 0.2).max(1.0);
        let x_offset = (device_length_nm - contact_length) * 0.5;
        let left = bounds(-x_offset, contact_length, 0.0, device_width_nm);
        let right = bounds(x_offset, contact_length, 0.0, device_width_nm);
        return match role {
            "source" => vec![left],
            "drain" => vec![right],
            _ => vec![left, right],
        };
    }

    if matches!(role, "gate" | "gate_dielectric") {
        let channel_width = match kind {
            "finfet" => parameter("fin_width_nm", device_width_nm * 0.1),
            "gaa_nanosheet" => parameter("sheet_width_nm", device_width_nm * 0.4),
            "gaa_nanowire" => parameter("wire_diameter_nm", device_width_nm * 0.2),
            _ => device_width_nm,
        };
        let gate_width = if channel_width < device_width_nm {
            channel_width + 2.0 * parameter("tox_nm", 1.0)
        } else {
            device_width_nm
        };
        let gate_length = parameter(
            "gate_length_nm",
            parameter("channel_length_nm", device_length_nm),
        )
                .min(device_length_nm);
        return vec![bounds(0.0, gate_length, 0.0, gate_width)];
    }

    vec![bounds(0.0, device_length_nm, 0.0, device_width_nm)]
}

#[derive(Clone, Copy)]
struct LabProjector {
    yaw: f32,
    pitch: f32,
    scale: f32,
    center: egui::Pos2,
}

impl LabProjector {
    fn project(&self, p: [f32; 3]) -> (egui::Pos2, f32) {
        let (yaw_sin, yaw_cos) = self.yaw.to_radians().sin_cos();
        let x1 = p[0] * yaw_cos - p[1] * yaw_sin;
        let y1 = p[0] * yaw_sin + p[1] * yaw_cos;
        let (pitch_sin, pitch_cos) = self.pitch.to_radians().sin_cos();
        let screen_x = self.center.x + x1 * self.scale;
        let screen_y = self.center.y - (p[2] * pitch_cos - y1 * pitch_sin) * self.scale;
        let depth = y1 * pitch_cos + p[2] * pitch_sin;
        (egui::pos2(screen_x, screen_y), depth)
    }
}

fn color_with_alpha(color: egui::Color32, alpha: u8) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

#[cfg_attr(feature = "gpu-volume", allow(dead_code))]
fn lab_grid_point(
    display: &LabGeometryDisplay,
    shape: [usize; 3],
    ix: usize,
    iy: usize,
    iz: usize,
) -> [f32; 3] {
    let [nx, ny, nz] = shape;
    let fx = if nx > 1 {
        ix as f32 / (nx - 1) as f32
    } else {
        0.5
    };
    let fy = if ny > 1 {
        iy as f32 / (ny - 1) as f32
    } else {
        0.5
    };
    let fz = if nz > 1 {
        iz as f32 / (nz - 1) as f32
    } else {
        0.5
    };
    [
        (fx - 0.5) * 2.0 * display.x_half,
        (fy - 0.5) * 2.0 * display.y_half,
        display.z_min + fz * (display.z_max - display.z_min),
    ]
}

#[cfg_attr(feature = "gpu-volume", allow(dead_code))]
fn append_lab_field_quad(
    mesh: &mut egui::Mesh,
    projector: LabProjector,
    field: &LabFieldVolume,
    world: [[f32; 3]; 4],
    values: [f64; 4],
    span: f64,
    alpha: u8,
) -> f32 {
    let mut depth = 0.0;
    let base = mesh.vertices.len() as u32;
    for (point, value) in world.into_iter().zip(values) {
        let (pos, point_depth) = projector.project(point);
        depth += point_depth;
        let normalized =
            ((field.display_value(value) - field.min_display) / span).clamp(0.0, 1.0) as f32;
        mesh.vertices.push(egui::epaint::Vertex {
            pos,
            uv: egui::epaint::WHITE_UV,
            color: color_with_alpha(heat_color(normalized), alpha),
        });
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    depth * 0.25
}

#[cfg_attr(not(feature = "gpu-volume"), allow(unused_variables))]
/// Человекочитаемые заголовок и подписи осей для группы кривых (по kind).
/// Для неизвестных групп — собственные имя/оси самой кривой.
fn curve_group_meta(kind: &str, first: &CurveResult) -> (String, String, String) {
    match kind {
        "idvg" => (
            "Передаточные характеристики Id–Vg".into(),
            "Vg [В]".into(),
            "Id [А]".into(),
        ),
        "idvd" => (
            "Выходные характеристики Id–Vd".into(),
            "Vd [В]".into(),
            "Id [А]".into(),
        ),
        "cv_cgg" => (
            "Ёмкость затвора Cgg–Vg".into(),
            "Vg [В]".into(),
            "Cgg [Ф]".into(),
        ),
        "memristor_iv" => (
            "ВАХ памяти (петля гистерезиса I–V)".into(),
            "V [В]".into(),
            "I [А]".into(),
        ),
        "memristor_resistance" => (
            "Эволюция сопротивления R(t)".into(),
            "t [с]".into(),
            "R [Ом]".into(),
        ),
        "memory_idvg" => (
            "Передаточная характеристика памяти Id–Vg".into(),
            "Vg [В]".into(),
            "Id [А]".into(),
        ),
        "temperature_z" => (
            "Профиль температуры T(z)".into(),
            "z [узел]".into(),
            "T [K]".into(),
        ),
        "potential" => ("Потенциал V(x)".into(), "x [узел]".into(), "V [В]".into()),
        "efield" => (
            "Напряжённость поля |E(x)|".into(),
            "x [узел]".into(),
            "|E| [В/м]".into(),
        ),
        "carrier_density" => (
            "Плотность носителей n(z)".into(),
            "z [узел]".into(),
            "n [см⁻³]".into(),
        ),
        _ => (
            first.label.clone(),
            first.x_name.clone(),
            first.y_name.clone(),
        ),
    }
}

fn lab_3d_field_ui(
    ui: &mut egui::Ui,
    geometry: &DeviceGeometry,
    fields: &[LabFieldVolume],
    selected_idx: &mut usize,
    view: &mut Lab3dView,
    volume_gpu: Option<&Arc<VolumeGpu>>,
) {
    ui.heading("3D-модель прибора и распределение поля");
    if fields.is_empty() {
        *selected_idx = 0;
    } else if *selected_idx >= fields.len() {
        *selected_idx = fields.len() - 1;
    }

    ui.horizontal_wrapped(|ui| {
        if fields.is_empty() {
            ui.label(RichText::new("Нет рассчитанного поля").small());
        } else {
            let selected_label = fields
                .get(*selected_idx)
                .map(|f| format!("{} [{}]", f.label, f.unit))
                .unwrap_or_else(|| "—".into());
            egui::ComboBox::from_id_source("lab_3d_field_combo")
                .selected_text(selected_label)
                .show_ui(ui, |ui| {
                    for (i, field) in fields.iter().enumerate() {
                        ui.selectable_value(
                            selected_idx,
                            i,
                            format!("{} [{}] ({})", field.label, field.unit, field.kind),
                        );
                    }
                });
        }
        ui.checkbox(&mut view.show_layers, "Слои");
        ui.checkbox(&mut view.show_field, "Поле");
        ui.add(egui::Slider::new(&mut view.yaw_deg, -180.0..=180.0).text("поворот"));
        ui.add(egui::Slider::new(&mut view.pitch_deg, -80.0..=80.0).text("наклон"));
        ui.add(egui::Slider::new(&mut view.zoom, 0.5..=2.0).text("масштаб"));
        #[cfg(feature = "gpu-volume")]
        {
            ui.separator();
            egui::ComboBox::from_id_source("volume_render_mode")
                .selected_text(match view.volume.mode {
                    0 => "Объём",
                    1 => "Изоповерхности",
                    _ => "Объём + изо",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut view.volume.mode, 0, "Объём");
                    ui.selectable_value(&mut view.volume.mode, 1, "Изоповерхности");
                    ui.selectable_value(&mut view.volume.mode, 2, "Объём + изо");
                });
            ui.add(
                egui::Slider::new(&mut view.volume.opacity, 0.1..=5.0).text("плотность"),
            );
            ui.add(
                egui::Slider::new(&mut view.volume.threshold, 0.0..=1.0).text("порог градиента"),
            );
            ui.add(egui::Slider::new(&mut view.volume.steps, 128..=256).text("шаги луча"));
        }
    });

    let desired = egui::vec2(ui.available_width().max(420.0), 470.0);
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::drag());
    if response.dragged() {
        let delta = response.drag_delta();
        view.yaw_deg = (view.yaw_deg + delta.x * 0.45).clamp(-180.0, 180.0);
        view.pitch_deg = (view.pitch_deg - delta.y * 0.35).clamp(-80.0, 80.0);
    }
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(8, 12, 22));

    let display = lab_geometry_display(geometry);
    let projector = LabProjector {
        yaw: view.yaw_deg,
        pitch: view.pitch_deg,
        scale: (rect.width().min(rect.height()) * 0.44 * view.zoom).max(1.0),
        center: egui::pos2(rect.center().x, rect.center().y - 12.0),
    };

    let selected_field = fields.get(*selected_idx);

    // Объёмный GPU-рендер (volume ray marching): добавляется ДО граней слоёв,
    // поэтому полупрозрачные каркасы прибора композитятся поверх поля.
    #[cfg(feature = "gpu-volume")]
    if view.show_field {
        if let (Some(field), Some(gpu)) = (selected_field, volume_gpu) {
            volume_view::lab_volume_gpu_ui(&painter, gpu, view, field, &display, rect);
        }
    }

    if view.show_layers {
        let mut faces: Vec<(f32, [egui::Pos2; 4], egui::Color32, egui::Stroke)> = Vec::new();
        for layer in &display.layers {
            let lo = layer.z_lo;
            let hi = layer.z_hi;
            for footprint in &layer.footprints {
                let corners = [
                    [footprint.x_lo, footprint.y_lo],
                    [footprint.x_hi, footprint.y_lo],
                    [footprint.x_hi, footprint.y_hi],
                    [footprint.x_lo, footprint.y_hi],
                ];
                let pts = [
                    [corners[0][0], corners[0][1], lo],
                    [corners[1][0], corners[1][1], lo],
                    [corners[2][0], corners[2][1], lo],
                    [corners[3][0], corners[3][1], lo],
                    [corners[0][0], corners[0][1], hi],
                    [corners[1][0], corners[1][1], hi],
                    [corners[2][0], corners[2][1], hi],
                    [corners[3][0], corners[3][1], hi],
                ];
                let faces_idx = [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [0, 1, 5, 4],
                    [1, 2, 6, 5],
                    [2, 3, 7, 6],
                    [3, 0, 4, 7],
                ];
                let fill = color_with_alpha(layer.color, 42);
                let stroke = egui::Stroke::new(1.0_f32, color_with_alpha(layer.color, 210));
                for idxs in faces_idx {
                    let mut poly = [egui::Pos2::ZERO; 4];
                    let mut depth = 0.0_f32;
                    for (k, &idx) in idxs.iter().enumerate() {
                        let (pos, d) = projector.project(pts[idx]);
                        poly[k] = pos;
                        depth += d;
                    }
                    faces.push((depth * 0.25, poly, fill, stroke));
                }
            }
        }
        faces.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, poly, fill, stroke) in faces {
            painter.add(egui::Shape::convex_polygon(poly.to_vec(), fill, stroke));
        }
    }

    let selected_field = fields.get(*selected_idx);
    if view.show_field {
        #[cfg(not(feature = "gpu-volume"))]
        if let Some(field) = selected_field {
            let [nx, ny, nz] = field.shape;
            if nx > 1 && nz > 1 && ny > 0 {
                let span = (field.max_display - field.min_display).max(1e-12);
                let index = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
                let mut meshes: Vec<(f32, egui::Mesh)> = Vec::new();
                if ny == 1 {
                    let cell_count = (nx - 1) * (nz - 1);
                    let stride = ((cell_count as f32 / 6000.0).sqrt().ceil() as usize).max(1);
                    let mut mesh = egui::Mesh::default();
                    let mut depth = 0.0;
                    let mut cells = 0;
                    for ix in (0..nx - 1).step_by(stride) {
                        let ix1 = (ix + stride).min(nx - 1);
                        for iz in (0..nz - 1).step_by(stride) {
                            let iz1 = (iz + stride).min(nz - 1);
                            let world = [
                                lab_grid_point(&display, field.shape, ix, 0, iz),
                                lab_grid_point(&display, field.shape, ix1, 0, iz),
                                lab_grid_point(&display, field.shape, ix1, 0, iz1),
                                lab_grid_point(&display, field.shape, ix, 0, iz1),
                            ];
                            depth += append_lab_field_quad(
                                &mut mesh,
                                projector,
                                field,
                                world,
                                [
                                    field.values[index(ix, 0, iz)],
                                    field.values[index(ix1, 0, iz)],
                                    field.values[index(ix1, 0, iz1)],
                                    field.values[index(ix, 0, iz1)],
                                ],
                                span,
                                220,
                            );
                            cells += 1;
                        }
                    }
                    if cells > 0 {
                        meshes.push((depth / cells as f32, mesh));
                    }
                } else {
                    let xy_stride =
                        ((((nx - 1) * (ny - 1)) as f32 / 1200.0).sqrt().ceil() as usize).max(1);
                    for plane in 1..=3 {
                        let iz = (plane * (nz - 1) / 4).max(1).min(nz - 2);
                        let mut mesh = egui::Mesh::default();
                        let mut depth = 0.0;
                        let mut cells = 0;
                        for ix in (0..nx - 1).step_by(xy_stride) {
                            let ix1 = (ix + xy_stride).min(nx - 1);
                            for iy in (0..ny - 1).step_by(xy_stride) {
                                let iy1 = (iy + xy_stride).min(ny - 1);
                                let world = [
                                    lab_grid_point(&display, field.shape, ix, iy, iz),
                                    lab_grid_point(&display, field.shape, ix1, iy, iz),
                                    lab_grid_point(&display, field.shape, ix1, iy1, iz),
                                    lab_grid_point(&display, field.shape, ix, iy1, iz),
                                ];
                                depth += append_lab_field_quad(
                                    &mut mesh,
                                    projector,
                                    field,
                                    world,
                                    [
                                        field.values[index(ix, iy, iz)],
                                        field.values[index(ix1, iy, iz)],
                                        field.values[index(ix1, iy1, iz)],
                                        field.values[index(ix, iy1, iz)],
                                    ],
                                    span,
                                    145,
                                );
                                cells += 1;
                            }
                        }
                        if cells > 0 {
                            meshes.push((depth / cells as f32, mesh));
                        }
                    }

                    let iy = ny / 2;
                    let xz_stride =
                        ((((nx - 1) * (nz - 1)) as f32 / 2400.0).sqrt().ceil() as usize).max(1);
                    let mut mesh = egui::Mesh::default();
                    let mut depth = 0.0;
                    let mut cells = 0;
                    for ix in (0..nx - 1).step_by(xz_stride) {
                        let ix1 = (ix + xz_stride).min(nx - 1);
                        for iz in (0..nz - 1).step_by(xz_stride) {
                            let iz1 = (iz + xz_stride).min(nz - 1);
                            let world = [
                                lab_grid_point(&display, field.shape, ix, iy, iz),
                                lab_grid_point(&display, field.shape, ix1, iy, iz),
                                lab_grid_point(&display, field.shape, ix1, iy, iz1),
                                lab_grid_point(&display, field.shape, ix, iy, iz1),
                            ];
                            depth += append_lab_field_quad(
                                &mut mesh,
                                projector,
                                field,
                                world,
                                [
                                    field.values[index(ix, iy, iz)],
                                    field.values[index(ix1, iy, iz)],
                                    field.values[index(ix1, iy, iz1)],
                                    field.values[index(ix, iy, iz1)],
                                ],
                                span,
                                185,
                            );
                            cells += 1;
                        }
                    }
                    if cells > 0 {
                        meshes.push((depth / cells as f32, mesh));
                    }
                }

                meshes.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                for (_, mesh) in meshes {
                    painter.add(egui::Shape::mesh(mesh));
                }
            }
        }
    }

    // Заголовок и легенда.
    painter.text(
        egui::pos2(rect.left() + 10.0, rect.top() + 8.0),
        egui::Align2::LEFT_TOP,
        format!(
            "{} · {} слоёв · {:.1}×{:.1}×{:.1} нм",
            geometry.title,
            geometry.layers.len(),
            geometry.bounding_box_nm[0],
            geometry.bounding_box_nm[1],
            geometry.bounding_box_nm[2]
        ),
        egui::FontId::proportional(11.0),
        egui::Color32::LIGHT_GRAY,
    );
    painter.text(
        egui::pos2(rect.right() - 10.0, rect.top() + 8.0),
        egui::Align2::RIGHT_TOP,
        "X — канал · Y — ширина · Z — стек слоёв (сжатая шкала)",
        egui::FontId::proportional(10.0),
        egui::Color32::GRAY,
    );

    if let Some(field) = selected_field {
        let [nx, ny, nz] = field.shape;
        painter.text(
            egui::pos2(rect.right() - 10.0, rect.top() + 24.0),
            egui::Align2::RIGHT_TOP,
            format!(
                "{} [{}]{} · {}×{}×{} · {}",
                field.label,
                field.unit,
                if field.log_scale { " (log10)" } else { "" },
                nx,
                ny,
                nz,
                field.backend
            ),
            egui::FontId::proportional(10.0),
            egui::Color32::LIGHT_GRAY,
        );
        let bar_rect = egui::Rect::from_min_size(
            egui::pos2(rect.left() + 14.0, rect.bottom() - 24.0),
            egui::vec2((rect.width() - 28.0 - 150.0).max(70.0), 10.0),
        );
        let steps = 56;
        for s in 0..steps {
            let t = s as f32 / (steps - 1) as f32;
            let x0 = bar_rect.left() + bar_rect.width() * t;
            let x1 = bar_rect.left() + bar_rect.width() * (s + 1) as f32 / steps as f32;
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(x0, bar_rect.top()),
                    egui::pos2(x1 + 1.0, bar_rect.bottom()),
                ),
                0.0,
                heat_color(t),
            );
        }
        painter.text(
            egui::pos2(rect.left() + 14.0, rect.bottom() - 28.0),
            egui::Align2::LEFT_BOTTOM,
            if field.log_scale {
                format!("log10({}): {:.3}", field.label, field.min_display)
            } else {
                format!("{}: {:.3e} {}", field.label, field.min_display, field.unit)
            },
            egui::FontId::monospace(10.0),
            egui::Color32::LIGHT_GRAY,
        );
        painter.text(
            egui::pos2(bar_rect.right() + 8.0, rect.bottom() - 19.0),
            egui::Align2::LEFT_CENTER,
            format!("{:.3e}", field.max_display),
            egui::FontId::monospace(10.0),
            egui::Color32::LIGHT_GRAY,
        );
    } else {
        let hint = "Запустите «Тепло (FEM)», «Электрика (FEM)» или «Quantum-Poisson» — поле отобразится на реальной 3D-модели прибора";
        painter.text(
            egui::pos2(rect.center().x, rect.bottom() - 20.0),
            egui::Align2::CENTER_CENTER,
            hint,
            egui::FontId::proportional(11.0),
            egui::Color32::GRAY,
        );
    }

    // Легенда слоёв внизу слева (кратко).
    let mut x = rect.left() + 12.0;
    let legend_y = rect.bottom() - 44.0;
    for layer in display.layers.iter().take(8) {
        let label = format!(
            "{} · {} ({:.1} нм)",
            layer.name, layer.material, layer.thickness_nm
        );
        let width = 10.0 + label.len() as f32 * 5.8;
        if x + width > rect.right() - 12.0 {
            break;
        }
        painter.rect_filled(
            egui::Rect::from_min_size(egui::pos2(x, legend_y - 4.0), egui::vec2(8.0, 8.0)),
            1.0,
            layer.color,
        );
        painter.text(
            egui::pos2(x + 11.0, legend_y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(9.0),
            egui::Color32::from_rgb(190, 200, 215),
        );
        x += width + 8.0;
    }

    if let Some(field) = selected_field {
        ui.label(
            RichText::new(format!(
                "{} · {} · узлов {} · {}",
                field.description,
                field.label,
                field.total_nodes(),
                field.backend
            ))
            .small(),
        );
    }
    ui.label(
        RichText::new(
            "Поле рендерится непрерывно: объёмный ray marching по 3D-текстуре (Turbo-палитра, передаточная функция «значение + градиент», изоповерхности с Blinn-Phong и Френелем). Z-ось модели сжата для видимости тонких слоёв.",
        )
        .small(),
    );
}

fn geometry_preview_ui(ui: &mut egui::Ui, geometry: &DeviceGeometry) {
    egui::CollapsingHeader::new(format!("Геометрия: {}", geometry.title))
        .default_open(false)
        .show(ui, |ui| {
            ui.label(format!(
                "Материал {} · структура {} · a = {:.4} Å{}",
                geometry.lattice.material,
                geometry.lattice.structure,
                geometry.lattice.a_angstrom,
                geometry
                    .lattice
                    .c_angstrom
                    .map(|c| format!(" · c = {:.4} Å", c))
                    .unwrap_or_default()
            ));
            ui.label(format!(
                "Габариты: {:.1} × {:.1} × {:.1} нм · слоёв: {} · толщина: {:.1} нм",
                geometry.bounding_box_nm[0],
                geometry.bounding_box_nm[1],
                geometry.bounding_box_nm[2],
                geometry.layers.len(),
                geometry.total_thickness_nm()
            ));
            egui::Grid::new(format!("geometry_layers_{}", geometry.kind))
                .striped(true)
                .show(ui, |ui| {
                    ui.strong("слой");
                    ui.strong("материал");
                    ui.strong("роль");
                    ui.strong("толщина, нм");
                    ui.end_row();
                    for layer in &geometry.layers {
                        ui.label(&layer.name);
                        ui.label(&layer.material);
                        ui.label(&layer.role);
                        ui.monospace(format!("{:.1}", layer.thickness_nm));
                        ui.end_row();
                    }
                });
            if !geometry.parameters.is_empty() {
                let params: Vec<String> = geometry
                    .parameters
                    .iter()
                    .map(|(k, v)| format!("{k}={v:.2}"))
                    .collect();
                ui.small(format!("Параметры: {}", params.join(", ")));
            }
            for note in &geometry.notes {
                ui.small(format!("• {note}"));
            }
        });
}

#[cfg(test)]
mod lab_geometry_tests {
    use super::*;

    #[test]
    fn finfet_model_uses_fin_width_and_separate_source_drain_regions() {
        let geometry = geometry_for_kind(DeviceKind::Finfet);
        let display = lab_geometry_display(&geometry);
        let channel = display
            .layers
            .iter()
            .find(|layer| layer.name == "fin_body")
            .expect("FinFET channel");
        let footprint = channel.footprints.first().expect("channel footprint");
        let channel_width = footprint.y_hi - footprint.y_lo;
        let device_width = display.y_half * 2.0;
        assert!((channel_width / device_width - 0.1).abs() < 1e-4);

        let source_drain = display
            .layers
            .iter()
            .find(|layer| layer.name == "source_drain_epi")
            .expect("source and drain layer");
        assert_eq!(source_drain.footprints.len(), 2);
        assert!(source_drain.footprints[0].x_hi < source_drain.footprints[1].x_lo);
    }

    #[test]
    fn nanosheet_channels_are_narrower_than_the_device_body() {
        let geometry = geometry_for_kind(DeviceKind::GaaNanosheet);
        let display = lab_geometry_display(&geometry);
        let channel = display
            .layers
            .iter()
            .find(|layer| layer.name == "sheet_1")
            .expect("nanosheet channel");
        let footprint = channel.footprints.first().expect("channel footprint");
        assert!((footprint.y_hi - footprint.y_lo) < display.y_half * 2.0);
    }

    #[test]
    fn continuous_field_quad_interpolates_node_colors() {
        let field = LabFieldVolume {
            kind: "test".into(),
            label: "field".into(),
            unit: "V".into(),
            description: String::new(),
            backend: "CPU".into(),
            values: vec![1.0, 2.0, 3.0, 4.0],
            shape: [2, 1, 2],
            log_scale: false,
            min_display: 1.0,
            max_display: 4.0,
        };
        let projector = LabProjector {
            yaw: 0.0,
            pitch: 0.0,
            scale: 100.0,
            center: egui::Pos2::ZERO,
        };
        let mut mesh = egui::Mesh::default();
        let depth = append_lab_field_quad(
            &mut mesh,
            projector,
            &field,
            [
                [-0.5, 0.0, -0.5],
                [0.5, 0.0, -0.5],
                [0.5, 0.0, 0.5],
                [-0.5, 0.0, 0.5],
            ],
            [1.0, 2.0, 4.0, 3.0],
            3.0,
            220,
        );
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices, [0, 1, 2, 0, 2, 3]);
        assert_ne!(mesh.vertices[0].color, mesh.vertices[2].color);
        assert!(depth.is_finite());
    }

    #[test]
    fn every_catalog_device_has_finite_three_dimensional_layer_bounds() {
        for kind in DeviceKind::ALL {
            let display = lab_geometry_display(&geometry_for_kind(kind));
            assert!(!display.layers.is_empty(), "{}", kind.as_str());
            for layer in display.layers {
                assert!(!layer.footprints.is_empty(), "{}", layer.name);
                for footprint in layer.footprints {
                    assert!(
                        footprint.x_lo.is_finite()
                            && footprint.x_hi.is_finite()
                            && footprint.y_lo.is_finite()
                            && footprint.y_hi.is_finite()
                            && footprint.x_lo <= footprint.x_hi
                            && footprint.y_lo <= footprint.y_hi,
                        "{}",
                        layer.name
                    );
                }
            }
        }
    }
}

fn heat_color(t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let lerp = |a: f32, b: f32, k: f32| (a + (b - a) * k).round() as u8;
    if t < 0.25 {
        let k = t / 0.25;
        egui::Color32::from_rgb(
            lerp(24.0, 0.0, k),
            lerp(40.0, 180.0, k),
            lerp(140.0, 255.0, k),
        )
    } else if t < 0.5 {
        let k = (t - 0.25) / 0.25;
        egui::Color32::from_rgb(
            lerp(0.0, 40.0, k),
            lerp(180.0, 230.0, k),
            lerp(255.0, 100.0, k),
        )
    } else if t < 0.75 {
        let k = (t - 0.5) / 0.25;
        egui::Color32::from_rgb(
            lerp(40.0, 255.0, k),
            lerp(230.0, 200.0, k),
            lerp(100.0, 20.0, k),
        )
    } else {
        let k = (t - 0.75) / 0.25;
        egui::Color32::from_rgb(
            lerp(255.0, 255.0, k),
            lerp(200.0, 40.0, k),
            lerp(20.0, 40.0, k),
        )
    }
}

fn lattice_canvas_ui(ui: &mut egui::Ui, snap: &LatticeSnapshot, column: &str, rotation_deg: f32) {
    let Some(values) = snap.selected_column(column) else {
        return;
    };
    if values.is_empty() || snap.coords_nm.is_empty() {
        return;
    }
    let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &values {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span = (max_v - min_v).max(1e-9);
    let (mut min_p, mut max_p) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in &snap.coords_nm {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    let center = [
        0.5 * (min_p[0] + max_p[0]),
        0.5 * (min_p[1] + max_p[1]),
        0.5 * (min_p[2] + max_p[2]),
    ];
    let (sin_a, cos_a) = rotation_deg.to_radians().sin_cos();
    let project = |p: &[f32; 3]| -> [f32; 3] {
        let dx = p[0] - center[0];
        let dy = p[1] - center[1];
        let dz = p[2] - center[2];
        let rx = dx * cos_a - dy * sin_a;
        let ry = dx * sin_a + dy * cos_a;
        [rx, dz * 1.15 - ry * 0.38, ry]
    };
    let (mut pmin, mut pmax) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for p in &snap.coords_nm {
        let q = project(p);
        pmin[0] = pmin[0].min(q[0]);
        pmin[1] = pmin[1].min(q[1]);
        pmax[0] = pmax[0].max(q[0]);
        pmax[1] = pmax[1].max(q[1]);
    }
    let range_x = (pmax[0] - pmin[0]).max(1e-6);
    let range_y = (pmax[1] - pmin[1]).max(1e-6);
    let desired = egui::vec2(ui.available_width().max(360.0), 430.0);
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(8, 12, 22));
    let pad = 18.0;
    let legend_h = 34.0;
    let plot_h = (rect.height() - legend_h).max(40.0);
    let scale = ((rect.width() - 2.0 * pad) / range_x)
        .min((plot_h - 2.0 * pad) / range_y)
        .max(1e-4);
    let origin = egui::pos2(
        rect.center().x - 0.5 * (pmin[0] + pmax[0]) * scale,
        rect.top() + pad + 0.5 * (plot_h - pad) - 0.5 * (pmin[1] + pmax[1]) * scale,
    );
    let stride = (snap.len() / 7000).max(1);
    for i in (0..snap.len()).step_by(stride) {
        let q = project(&snap.coords_nm[i]);
        let pos = egui::pos2(origin.x + q[0] * scale, origin.y + q[1] * scale);
        let t = (values[i] - min_v) / span;
        let site_type = snap.site_type.get(i).copied().unwrap_or(0);
        let radius = if site_type != 0 { 2.7 } else { 1.5 };
        painter.circle_filled(pos, radius, heat_color(t));
    }
    // Дефекты поверх решётки: вакансии — кольцо, междоузельные — крест.
    for i in (0..snap.len()).step_by(stride) {
        let site_type = snap.site_type.get(i).copied().unwrap_or(0);
        if site_type == 0 {
            continue;
        }
        let q = project(&snap.coords_nm[i]);
        let pos = egui::pos2(origin.x + q[0] * scale, origin.y + q[1] * scale);
        if site_type == 1 {
            painter.circle_stroke(
                pos,
                4.0,
                egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 80, 200)),
            );
        } else {
            let s = 4.0;
            let color = if site_type == 2 {
                egui::Color32::from_rgb(255, 255, 255)
            } else {
                egui::Color32::from_rgb(120, 255, 120)
            };
            painter.line_segment(
                [pos - egui::vec2(s, s), pos + egui::vec2(s, s)],
                egui::Stroke::new(1.5_f32, color),
            );
            painter.line_segment(
                [pos - egui::vec2(s, -s), pos + egui::vec2(s, -s)],
                egui::Stroke::new(1.5_f32, color),
            );
        }
    }
    // Легенда-градиент.
    let bar_rect = egui::Rect::from_min_size(
        egui::pos2(rect.left() + pad, rect.bottom() - 24.0),
        egui::vec2((rect.width() - 2.0 * pad - 130.0).max(60.0), 10.0),
    );
    let steps = 48;
    for s in 0..steps {
        let t = s as f32 / (steps - 1) as f32;
        let x0 = bar_rect.left() + bar_rect.width() * t;
        let x1 = bar_rect.left() + bar_rect.width() * (s + 1) as f32 / steps as f32;
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(x0, bar_rect.top()),
                egui::pos2(x1 + 1.0, bar_rect.bottom()),
            ),
            0.0,
            heat_color(t),
        );
    }
    painter.text(
        egui::pos2(rect.left() + pad, rect.bottom() - 28.0),
        egui::Align2::LEFT_BOTTOM,
        format!("{column}: {min_v:.3e}"),
        egui::FontId::monospace(11.0),
        egui::Color32::LIGHT_GRAY,
    );
    painter.text(
        egui::pos2(bar_rect.right() + 8.0, rect.bottom() - 17.0),
        egui::Align2::LEFT_CENTER,
        format!("{max_v:.3e}"),
        egui::FontId::monospace(11.0),
        egui::Color32::LIGHT_GRAY,
    );
    painter.text(
        egui::pos2(rect.right() - 8.0, rect.top() + 6.0),
        egui::Align2::RIGHT_TOP,
        format!(
            "{} узлов · {} дефектов{} · поворот {:.0}°",
            snap.metrics.total_sites,
            snap.metrics.defect_count,
            if stride > 1 {
                format!(" · шаг {stride}")
            } else {
                String::new()
            },
            rotation_deg
        ),
        egui::FontId::proportional(11.0),
        egui::Color32::GRAY,
    );
}

fn lattice_histogram_ui(ui: &mut egui::Ui, snap: &LatticeSnapshot, column: &str) {
    let Some(values) = snap.selected_column(column) else {
        return;
    };
    if values.is_empty() {
        return;
    }
    let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &values {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span = (max_v - min_v).max(1e-9);
    let bins = 32usize;
    let mut counts = vec![0usize; bins];
    for &v in &values {
        let idx = (((v - min_v) / span) * (bins as f32 - 1.0)).round() as usize;
        counts[idx.min(bins - 1)] += 1;
    }
    let max_count = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
    let desired = egui::vec2(ui.available_width().max(360.0), 130.0);
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(12, 16, 26));
    let pad = 10.0;
    let bar_w = (rect.width() - 2.0 * pad) / bins as f32;
    for (i, &count) in counts.iter().enumerate() {
        let h = (count as f32 / max_count) * (rect.height() - 2.0 * pad);
        let x0 = rect.left() + pad + i as f32 * bar_w;
        let bar = egui::Rect::from_min_max(
            egui::pos2(x0 + 1.0, rect.bottom() - pad - h),
            egui::pos2(x0 + bar_w - 1.0, rect.bottom() - pad),
        );
        painter.rect_filled(bar, 0.0, heat_color(i as f32 / (bins - 1) as f32));
    }
    painter.text(
        egui::pos2(rect.left() + pad, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        format!("Гистограмма «{column}»: {min_v:.3e} … {max_v:.3e}"),
        egui::FontId::monospace(11.0),
        egui::Color32::LIGHT_GRAY,
    );
}

fn yield_bars_ui(ui: &mut egui::Ui, report: &DefectReport) {
    let items = [
        ("Poisson", report.yield_poisson),
        ("Murphy", report.yield_murphy),
        ("Seeds", report.yield_seeds),
        ("Neg. binomial", report.yield_negative_binomial),
        ("Defect-limited", report.yield_defect_limited),
    ];
    let row_h = 24.0;
    let desired = egui::vec2(
        ui.available_width().max(320.0),
        row_h * items.len() as f32 + 10.0,
    );
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(12, 16, 26));
    for (i, (name, value)) in items.iter().enumerate() {
        let y = rect.top() + 6.0 + i as f32 * row_h;
        painter.text(
            egui::pos2(rect.left() + 8.0, y + 8.0),
            egui::Align2::LEFT_CENTER,
            *name,
            egui::FontId::proportional(12.0),
            egui::Color32::GRAY,
        );
        let bar_left = rect.left() + 120.0;
        let bar_w = (rect.right() - bar_left - 64.0).max(60.0);
        painter.rect_filled(
            egui::Rect::from_min_size(egui::pos2(bar_left, y), egui::vec2(bar_w, 16.0)),
            2.0,
            egui::Color32::from_rgb(30, 36, 52),
        );
        let frac = value.clamp(0.0, 1.0) as f32;
        let color = if frac > 0.7 {
            egui::Color32::from_rgb(80, 220, 120)
        } else if frac > 0.4 {
            egui::Color32::from_rgb(250, 210, 70)
        } else {
            egui::Color32::from_rgb(240, 90, 90)
        };
        painter.rect_filled(
            egui::Rect::from_min_size(egui::pos2(bar_left, y), egui::vec2(bar_w * frac, 16.0)),
            2.0,
            color,
        );
        painter.text(
            egui::pos2(bar_left + bar_w + 8.0, y + 8.0),
            egui::Align2::LEFT_CENTER,
            format!("{:.3}", value),
            egui::FontId::monospace(12.0),
            egui::Color32::LIGHT_GRAY,
        );
    }
}

fn defect_map_canvas_ui(ui: &mut egui::Ui, map: &DefectMap) {
    if map.width == 0 || map.height == 0 || map.density.len() != map.width * map.height {
        return;
    }
    let side = ui.available_width().min(520.0).max(240.0);
    let desired = egui::vec2(side, side);
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(8, 12, 22));
    let cell_w = rect.width() / map.width as f32;
    let cell_h = rect.height() / map.height as f32;
    let max_d = map.max_density.max(1e-9);
    for gy in 0..map.height {
        for gx in 0..map.width {
            let d = map.density[gy * map.width + gx];
            let x0 = rect.left() + gx as f32 * cell_w;
            let y0 = rect.bottom() - (gy as f32 + 1.0) * cell_h;
            let cell = egui::Rect::from_min_size(
                egui::pos2(x0, y0),
                egui::vec2(cell_w + 0.5, cell_h + 0.5),
            );
            painter.rect_filled(cell, 0.0, heat_color(d / max_d));
        }
    }
    for point in &map.points {
        let pos = egui::pos2(
            rect.left() + point[0].clamp(0.0, 1.0) * rect.width(),
            rect.bottom() - point[1].clamp(0.0, 1.0) * rect.height(),
        );
        let radius = 1.2 + point[2].clamp(0.0, 2.5) * 0.8;
        painter.circle_filled(
            pos,
            radius,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 190),
        );
    }
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(1.0_f32, egui::Color32::DARK_GRAY),
    );
}

fn tensor_heatmap_ui(
    ui: &mut egui::Ui,
    tensor: &Tensor4,
    sample: usize,
    channel: usize,
    title: &str,
    size: f32,
) {
    let [n, c, h, w] = tensor.shape();
    if n == 0 || c == 0 || h == 0 || w == 0 || sample >= n || channel >= c {
        return;
    }
    let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
    for y in 0..h {
        for x in 0..w {
            let v = tensor.get(sample, channel, y, x);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let span = (max_v - min_v).max(1e-9);
    ui.vertical(|ui| {
        ui.label(RichText::new(title).small());
        let (response, painter) = ui.allocate_painter(egui::vec2(size, size), egui::Sense::hover());
        let rect = response.rect;
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(8, 12, 22));
        let cell_w = rect.width() / w as f32;
        let cell_h = rect.height() / h as f32;
        for y in 0..h {
            for x in 0..w {
                let v = tensor.get(sample, channel, y, x);
                let t = (v - min_v) / span;
                let cell = egui::Rect::from_min_size(
                    egui::pos2(
                        rect.left() + x as f32 * cell_w,
                        rect.top() + y as f32 * cell_h,
                    ),
                    egui::vec2(cell_w + 0.5, cell_h + 0.5),
                );
                painter.rect_filled(cell, 0.0, heat_color(t));
            }
        }
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0_f32, egui::Color32::DARK_GRAY),
        );
        painter.text(
            egui::pos2(rect.left() + 4.0, rect.bottom() - 4.0),
            egui::Align2::LEFT_BOTTOM,
            format!("[{min_v:.3e}; {max_v:.3e}]"),
            egui::FontId::monospace(10.0),
            egui::Color32::LIGHT_GRAY,
        );
    });
}

fn warm_slice_ui(ui: &mut egui::Ui, warm: &WarmStartFields, channel: usize, size: f32) {
    let [c, nx, ny, nz] = warm.shape;
    if c == 0 || channel >= c || nx == 0 || ny == 0 || nz == 0 {
        return;
    }
    let iy = ny / 2;
    let is_carriers = warm.kind == SurrogateKind::Carriers;
    let value_at = |ix: usize, iz: usize| -> f64 {
        let v = warm.get(channel, ix, iy, iz);
        if is_carriers && v > 0.0 {
            v.log10()
        } else {
            v
        }
    };
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for ix in 0..nx {
        for iz in 0..nz {
            let v = value_at(ix, iz);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let span = (max_v - min_v).max(1e-9);
    ui.vertical(|ui| {
        ui.label(
            RichText::new(format!(
                "Срез Y={iy} канала {channel}{} · [{min_v:.3e}; {max_v:.3e}]",
                if is_carriers { " (log10)" } else { "" }
            ))
            .small(),
        );
        let (response, painter) = ui.allocate_painter(egui::vec2(size, size), egui::Sense::hover());
        let rect = response.rect;
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(8, 12, 22));
        let cell_w = rect.width() / nx as f32;
        let cell_h = rect.height() / nz as f32;
        for ix in 0..nx {
            for iz in 0..nz {
                let t = ((value_at(ix, iz) - min_v) / span) as f32;
                let cell = egui::Rect::from_min_size(
                    egui::pos2(
                        rect.left() + ix as f32 * cell_w,
                        rect.top() + iz as f32 * cell_h,
                    ),
                    egui::vec2(cell_w + 0.5, cell_h + 0.5),
                );
                painter.rect_filled(cell, 0.0, heat_color(t));
            }
        }
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0_f32, egui::Color32::DARK_GRAY),
        );
    });
}

fn num_field(ui: &mut egui::Ui, label: &str, value: &mut f64) {
    ui.label(label);
    ui.add(egui::DragValue::new(value).speed(0.01).max_decimals(6));
    ui.end_row();
}

impl eframe::App for TspiceWorkbenchApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Фоновые расчёты: забираем готовые результаты до отрисовки.
        self.poll_bg();
        let running = self
            .jobs
            .iter()
            .any(|j| j.status == "queued" || j.status == "running");
        let now = Instant::now();
        if self.store.is_some()
            && (running || now.duration_since(self.last_refresh) > Duration::from_millis(1000))
        {
            self.refresh_all();
            self.last_refresh = now;
        }
        if running || self.bg_job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(120));
        }

        egui::TopBottomPanel::top("tabs").show(ctx, |ui| {
            self.tab_bar_ui(ui);
            if self.tab != Tab::Lab {
                self.tech_toolbar_ui(ui);
            }
        });

        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status).monospace());
                if !self.graph_summary.is_empty() {
                    ui.separator();
                    ui.label(
                        RichText::new(&self.graph_summary)
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                }
                if let Some(err) = &self.error {
                    ui.label(RichText::new(format!("⚠ {err}")).color(egui::Color32::RED));
                }
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            // Весь контент активной вкладки прокручивается одним колесом:
            // без этого внешняя колонка (графики, 3D-вид, таблицы) обрезалась
            // по высоте окна и была недостижима.
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| match self.tab {
                    Tab::Lab => self.lab_tab_ui(ui),
                    Tab::Operations => self.operations_tab_ui(ui),
                    Tab::Routes => self.routes_tab_ui(ui),
                    Tab::Batches => self.batches_tab_ui(ui),
                    Tab::Jobs => self.jobs_tab_ui(ui),
                    Tab::Calc => self.calc_tab_ui(ui),
                    Tab::Materials => self.materials_tab_ui(ui),
                    Tab::Pdk => self.pdk_tab_ui(ui),
                    Tab::PdkLayers => self.pdk_layers_tab_ui(ui),
                    Tab::Presets => self.presets_tab_ui(ui),
                    Tab::Lattice => self.lattice_tab_ui(ui),
                    Tab::Defects => self.defects_tab_ui(ui),
                    Tab::SystemScan => self.system_scan_tab_ui(ui),
                    Tab::Neural => self.neural_tab_ui(ui),
                    Tab::TestCells => self.testcells_tab_ui(ui),
                });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_workbench_has_gpu_and_defect_defaults() {
        let app = TspiceWorkbenchApp::default();
        assert!(app.gpu_enabled);
        assert_eq!(app.lattice_kind, DeviceKind::Finfet);
        assert_eq!(app.lattice_column, "strain_y");
        assert_eq!(app.defect_kind, DeviceKind::PlanarMosfet);
        assert_eq!(app.defect_params.material, "Si");
        assert!(app.defect_grid_n >= 8);
    }

    #[test]
    fn heat_color_is_opaque_and_clamped() {
        for t in [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0] {
            let c = heat_color(t);
            assert_eq!(c.a(), 255);
        }
        let cold = heat_color(0.0);
        let hot = heat_color(1.0);
        assert_ne!(cold, hot);
    }

    #[test]
    fn workbench_lattice_parquet_and_defect_actions_roundtrip() {
        let mut app = TspiceWorkbenchApp::default();
        app.lattice_kind = DeviceKind::Hemt;
        app.lattice_params.repeats = [3, 2, 2];
        app.lattice_params.defect_density = 0.08;
        let path =
            std::env::temp_dir().join(format!("tspice_ui_lattice_{}.parquet", std::process::id()));
        app.parquet_path = path.to_string_lossy().into_owned();

        app.generate_lattice_action();
        assert!(app.error.is_none());
        assert!(app.lattice_snapshot.is_some());
        let original = app.lattice_snapshot.clone().unwrap();

        app.save_lattice_parquet_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.parquet_info.is_some());
        let info = app.parquet_info.clone().unwrap();
        assert_eq!(info.num_rows as usize, original.len());

        app.lattice_snapshot = None;
        app.load_lattice_parquet_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        let restored = app.lattice_snapshot.clone().unwrap();
        assert_eq!(restored.coords_nm, original.coords_nm);
        assert_eq!(restored.site_type, original.site_type);
        assert_eq!(app.lattice_kind, DeviceKind::Hemt);

        app.defect_map_from_lattice_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.defect_map.is_some());

        app.calculate_defects_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        let report = app.defect_report.clone().unwrap();
        assert!((0.0..=1.0).contains(&report.yield_poisson));

        app.compute_defect_map_action();
        assert!(app.error.is_none());
        assert!(app.defect_map.as_ref().unwrap().width == app.defect_grid_n);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn actions_without_prerequisites_report_errors() {
        let mut app = TspiceWorkbenchApp::default();
        app.lattice_snapshot = None;
        app.parquet_path = "no_such_dir/missing.parquet".into();
        app.save_lattice_parquet_action();
        assert!(app.error.is_some());
        app.error = None;
        app.load_lattice_parquet_action();
        assert!(app.error.is_some());
        app.error = None;
        app.defect_map_from_lattice_action();
        assert!(app.error.is_some());
    }

    #[test]
    fn workbench_has_system_scan_and_neural_defaults() {
        let app = TspiceWorkbenchApp::default();
        assert!(app.system_report.is_none());
        assert!(!app.system_scan_auto_attempted);
        assert_eq!(app.neural_kind, SurrogateKind::Poisson);
        assert!(app.neural_grid_size >= 16);
        assert_eq!(app.neural_grid_size % 4, 0);
    }

    #[test]
    fn workbench_system_scan_action_populates_report() {
        let mut app = TspiceWorkbenchApp::default();
        app.system_scan_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.system_scan_auto_attempted);
        let report = app.system_report.clone().expect("scan report");
        assert!(report.cpu.logical_cores >= 1);
        assert!(report.memory.total_bytes > 0);
        let control = app.compute_control.clone().expect("compute control");
        assert_eq!(
            control.recommendations.len(),
            tspice_solver::compute_control::CalculationKind::ALL.len()
        );
        assert!(control.summary().contains("Профиль:"));
        assert!(!app.system_scan_log.is_empty());
        let json = report.to_json_string();
        assert!(json.contains("\"cpu\""));
        assert!(json.contains("\"cuda\""));
    }

    #[test]
    fn workbench_neural_generate_train_and_gnn_demo_actions_work() {
        let mut app = TspiceWorkbenchApp::default();
        app.neural_kind = SurrogateKind::Poisson;
        app.neural_samples = 1;
        app.neural_grid_size = 16;
        app.neural_epochs = 0;
        app.neural_batch_size = 1;
        app.neural_seed = 7;
        app.neural_generate_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.neural_dataset.is_some());

        app.neural_train_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.neural_model.is_some());
        assert!(app.neural_report.is_some());
        assert!(app.neural_heldout.is_some());

        app.neural_predict_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.neural_prediction.is_some());

        app.neural_gnn_demo_action();
        assert!(app.error.is_none(), "{:?}", app.error);
        let demo = app.gnn_demo.clone().expect("gnn demo");
        assert_eq!(demo.node_count, 8);
        assert!(demo.edge_count > 0);
        assert_eq!(demo.id_curve.len(), 25);
        assert!(demo.loss.total.is_finite());
        assert!(demo.jacobian.gm.is_finite());
    }

    #[test]
    fn workbench_quantum_auto_scheme_reports_the_selected_backend() {
        if GpuRuntime::global().is_none() {
            return;
        }
        let mut app = TspiceWorkbenchApp::default();
        app.grid = (8, 1, 8);
        app.run_quantum().expect("quantum auto solve");
        assert!(app.error.is_none(), "{:?}", app.error);
        let plan = app.quantum_plan.clone().expect("quantum plan");
        assert_eq!(plan.dimension, "2d");
        assert!(
            plan.reason.contains("Автосхема") || plan.reason.contains("GPU-first"),
            "{}",
            plan.reason
        );
        assert!(
            app.last_backend.contains("2D") || app.last_backend.contains("GPU"),
            "{}",
            app.last_backend
        );
        assert!(
            app.metrics
                .get("QUANTUM_ITERATIONS")
                .copied()
                .unwrap_or(0.0)
                > 0.0
        );
        assert_eq!(
            app.metrics.get("QUANTUM_AUTO_GPU"),
            Some(&(if plan.use_gpu { 1.0 } else { 0.0 }))
        );
        assert_eq!(app.metrics.get("QUANTUM_MODE_3D"), Some(&0.0));
        assert!(!app.plots.is_empty());
        let density = &app.lab_fields[0].values;
        assert!(density
            .iter()
            .all(|value| value.is_finite() && *value > 0.0));
        if plan.use_gpu {
            assert!(app.lab_fields[0].backend.contains("GPU"));
        }
    }

    #[test]
    fn run_memory_populates_memristor_characteristics_and_plots() {
        if GpuRuntime::global().is_none() {
            return;
        }
        let mut app = TspiceWorkbenchApp::default();
        app.device = Device::new("mrs", DeviceKind::Memristor);
        app.device_name = "mrs".into();
        app.grid = (5, 3, 5);
        app.run_memory().expect("memory characteristics");
        let names: Vec<&str> = app
            .characteristics
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert!(names.contains(&"R_on (LRS)"), "{names:?}");
        assert!(names.contains(&"R_off (HRS)"), "{names:?}");
        assert!(names.contains(&"R_off / R_on"), "{names:?}");
        assert!(names.contains(&"Размах состояния Δx"), "{names:?}");
        let kinds: Vec<&str> = app.plots.iter().map(|c| c.kind.as_str()).collect();
        assert!(kinds.contains(&"memristor_iv"), "{kinds:?}");
        assert!(kinds.contains(&"memristor_resistance"), "{kinds:?}");
    }

    #[test]
    fn run_pde_populates_device_characteristics_panel() {
        let mut app = TspiceWorkbenchApp::default();
        app.run_pde().expect("pde characteristics");
        let names: Vec<&str> = app
            .characteristics
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert!(names.contains(&"Cox (оксид затвора)"), "{names:?}");
        assert!(names.contains(&"Ion (макс. Id)"), "{names:?}");
        assert!(names.contains(&"SS (подпороговый наклон)"), "{names:?}");
        assert!(names.contains(&"gm_max"), "{names:?}");
        assert!(names.contains(&"Cgg (средн.)"), "{names:?}");
        for (_, value) in &app.characteristics {
            assert!(!value.contains("NaN") && !value.contains("—"), "{value}");
        }
    }

    #[test]
    fn device_run_profiles_cover_every_family_with_implemented_algorithms() {
        let planar = device_run_profile(DeviceKind::PlanarMosfet);
        assert_eq!(planar.characteristics_tag, "A-3_REDUCED_PDE");
        assert_eq!(planar.extraction_tag, "S08_BSIM4_LEVEL54");
        assert!(planar.supports_fem && planar.supports_quantum);

        let fdsoi = device_run_profile(DeviceKind::FdSoi);
        assert_eq!(fdsoi.extraction_tag, "S08_BSIM4_BOX");

        for kind in [
            DeviceKind::Finfet,
            DeviceKind::GaaNanosheet,
            DeviceKind::GaaNanowire,
        ] {
            let profile = device_run_profile(kind);
            assert_eq!(profile.extraction_tag, "S09_BSIM_CMG_LEVEL72", "{kind}");
            assert!(profile.supports_quantum, "{kind}");
        }

        for kind in [DeviceKind::Tfet, DeviceKind::Hemt] {
            let profile = device_run_profile(kind);
            assert_eq!(profile.characteristics_tag, "S10_BEHAVIORAL_SUBCKT");
            assert_eq!(profile.extraction_tag, "S10_BEHAVIORAL_SUBCKT");
            assert!(profile.supports_fem, "{kind}: A-1 FEM применим");
            assert!(!profile.supports_quantum, "{kind}: Quantum-Poisson не применим");
        }

        for kind in [DeviceKind::Memristor, DeviceKind::Memtransistor] {
            let profile = device_run_profile(kind);
            assert_eq!(profile.characteristics_tag, "A-4_MEMORY_STATE_ODE");
            assert!(profile.extraction_label.is_none());
            assert!(profile.supports_memory_fields);
            assert!(profile.supports_verilog_a);
            assert!(!profile.supports_fem, "{kind}: FEM не применим");
            assert!(!profile.supports_quantum, "{kind}: Quantum не применим");
        }

        let cad = device_run_profile(DeviceKind::CadCustom);
        assert_eq!(cad.extraction_tag, "S10_BEHAVIORAL_SUBCKT");
        assert!(cad.supports_quantum);

        for kind in DeviceKind::ALL {
            assert!(
                !device_run_profile(kind).characteristics_label.is_empty(),
                "{kind}: нет кнопки характеристик"
            );
        }
    }

    #[test]
    fn characteristics_auto_route_covers_mos_memory_tfet_and_hemt() {
        if GpuRuntime::global().is_none() {
            return;
        }
        let mut app = TspiceWorkbenchApp::default();
        app.run(&RunAction::Characteristics);
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.last_backend.contains("PDE") || !app.plots.is_empty());

        for kind in [DeviceKind::Tfet, DeviceKind::Hemt] {
            let mut app = TspiceWorkbenchApp::default();
            app.device = Device::new("dut", kind);
            app.device_name = "dut".into();
            app.run(&RunAction::Characteristics);
            assert!(app.error.is_none(), "{kind}: {:?}", app.error);
            assert!(
                app.metrics.contains_key("ALGORITHM_TAG_S10"),
                "{kind}: нет маркера S10"
            );
            assert!(
                app.last_backend.contains("S10_BEHAVIORAL_SUBCKT"),
                "{kind}: {}",
                app.last_backend
            );
            assert!(app.plots.iter().any(|c| c.kind == "idvg"), "{kind}");
            assert!(
                app.characteristics
                    .iter()
                    .any(|(name, _)| name.contains("SS")),
                "{kind}: характеристики по кривым не рассчитаны"
            );
        }

        let mut app = TspiceWorkbenchApp::default();
        app.device = Device::new("mem", DeviceKind::Memristor);
        app.device_name = "mem".into();
        app.grid = (5, 3, 5);
        app.run(&RunAction::Characteristics);
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(app.plots.iter().any(|c| c.kind == "memristor_iv"));
    }

    #[test]
    fn extraction_uses_family_strategy_and_rejects_memory() {
        let mut app = TspiceWorkbenchApp::default();
        app.device = Device::new("fin", DeviceKind::Finfet);
        app.device_name = "fin".into();
        app.run(&RunAction::Characteristics);
        assert!(app.error.is_none(), "{:?}", app.error);
        app.run_extraction().expect("finfet extraction");
        assert!(
            app.output_text.contains("MultigateCmgLevel72"),
            "{}",
            app.output_text
        );

        let mut app = TspiceWorkbenchApp::default();
        app.device = Device::new("tfet", DeviceKind::Tfet);
        app.device_name = "tfet".into();
        app.run(&RunAction::Characteristics);
        assert!(app.error.is_none(), "{:?}", app.error);
        app.run_extraction().expect("tfet extraction");
        assert!(
            app.output_text.contains("BehavioralSubckt"),
            "{}",
            app.output_text
        );

        let mut app = TspiceWorkbenchApp::default();
        app.device = Device::new("mem", DeviceKind::Memristor);
        app.device_name = "mem".into();
        let err = app.run_extraction().unwrap_err();
        assert!(err.contains("Verilog-A"), "{err}");
        assert!(app.run_electric().is_err());
        assert!(app.run_thermal().is_err());
    }

    #[test]
    fn results_plots_render_as_separate_finite_plots() {
        let mut app = TspiceWorkbenchApp::default();
        app.run_pde().expect("pde characteristics");
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(1.0);
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        ));
        let app_cell = std::cell::RefCell::new(&mut app);
        let captured: std::cell::RefCell<Vec<(String, egui::Rect)>> =
            std::cell::RefCell::new(Vec::new());
        for _ in 0..2 {
            let captured_ref = &captured;
            ctx.run(raw.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let mut rects = Vec::new();
                            app_cell
                                .borrow_mut()
                                .results_plots_ui(ui, &mut rects);
                            captured_ref.replace(rects);
                        });
                });
            });
        }
        let rects = captured.into_inner();
        let ids: Vec<&str> = rects.iter().map(|(id, _)| id.as_str()).collect();
        // PDE даёт отдельные группы: Id–Vg, log Id–Vg, Cgg, Id–Vd — не один единый график.
        assert!(ids.contains(&"idvg"), "{ids:?}");
        assert!(ids.contains(&"idvg_log"), "{ids:?}");
        assert!(ids.contains(&"cv_cgg"), "{ids:?}");
        assert!(ids.contains(&"idvd"), "{ids:?}");
        for (id, rect) in &rects {
            assert!(rect.is_finite(), "{id}: rect не конечен: {rect:?}");
            assert!(rect.width() > 100.0, "{id}: rect слишком узкий: {rect:?}");
            assert!(rect.height() > 100.0, "{id}: rect слишком низкий: {rect:?}");
        }
    }
}
