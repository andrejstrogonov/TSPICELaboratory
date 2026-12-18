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
use std::time::{Duration, Instant};

use tspice_solver::domain::{CurveResult, Device, DeviceKind, SweepConfig};
use tspice_solver::engine;
use tspice_solver::tech::{
    self, Artifact, Batch, BatchInput, Job, JobLog, Material, MaterialInput, Operation,
    OperationInput, PdkBundle, PdkLayer, PdkLayerInput, PdkTarget, Route, RouteInput,
    SubstratePreset, SubstratePresetInput, TechStore, MATERIAL_KINDS, OPERATION_CATEGORIES,
    OPERATION_KINDS,
};

const DEFAULT_DB_PATH: &str = "data/tspice_lab.sqlite";

#[derive(Default)]
enum RunAction {
    #[default]
    Idle,
    Pde,
    Memory,
    Thermal,
    Electric,
    Quantum,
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
            output_text: String::new(),
            status: "Готов к работе. Выберите тип прибора и запустите расчёт.".into(),
            error: None,
            last_backend: "—".into(),
            tab: Tab::Lab,
            db_path: DEFAULT_DB_PATH.into(),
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
        }
    }
}

impl TspiceWorkbenchApp {
    fn run(&mut self, action: &RunAction) {
        self.error = None;
        let result = match action {
            RunAction::Pde => self.run_pde(),
            RunAction::Memory => self.run_memory(),
            RunAction::Thermal => self.run_thermal(),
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

    fn run_pde(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if !device.kind.is_mos() {
            return Err("Reduced-order PDE доступен только для MOS-семейств (FR-CORE-03)".into());
        }
        let mut cfg = SweepConfig::default();
        cfg.use_gpu = false;
        let (curves, backend, diag) =
            engine::solve_pde_characteristics(&device, &cfg).map_err(|e| e.to_string())?;
        self.metrics = diag.into_iter().collect();
        self.plots = curves;
        self.last_backend = backend;
        self.output_text.clear();
        Ok(())
    }

    fn run_memory(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        let (curves, metrics, backend) =
            engine::solve_memory_characteristics(&device).map_err(|e| e.to_string())?;
        self.metrics = metrics.into_iter().collect();
        self.plots = curves;
        self.last_backend = backend;
        self.output_text.clear();
        Ok(())
    }

    fn run_thermal(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        let (field, metrics) = engine::solve_steady_thermal(&device, self.vd, self.id_a, [
            self.grid.0, self.grid.1, self.grid.2,
        ])
        .map_err(|e| e.to_string())?;
        self.metrics = metrics.into_iter().collect();
        self.plots = vec![CurveResult {
            kind: "temperature_z".into(),
            label: "T(z) по оси толщины".into(),
            x_name: "z [точка]".into(),
            y_name: "T [K]".into(),
            x: (0..field.values.len()).map(|i| i as f64).collect(),
            y: field.values,
        }];
        self.last_backend = field.backend;
        self.output_text.clear();
        Ok(())
    }

    fn run_electric(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        let (pot, efield, bfield) = engine::solve_quasistatic_electric_field(
            &device,
            self.vg,
            self.vd,
            self.id_a,
            [self.grid.0, self.grid.1, self.grid.2],
        )
        .map_err(|e| e.to_string())?;
        let mut metrics = pot.metrics.clone();
        metrics.insert("EMAX_V_M".into(), efield.values.iter().cloned().fold(0.0, f64::max));
        metrics.insert("BMAX_T".into(), bfield.values.iter().cloned().fold(0.0, f64::max));
        self.metrics = metrics.into_iter().collect();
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
        Ok(())
    }

    fn run_quantum(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        let field = engine::solve_quantum_charge_distribution(
            &device,
            self.vg,
            self.vd,
            "3d",
            self.grid,
            0.26,
            false,
        )
        .map_err(|e| e.to_string())?;
        self.metrics = field.metrics.into_iter().collect();
        let (nx, ny, nz) = (field.shape[0], field.shape[1], field.shape[2]);
        let (midx, midy) = (nx / 2, ny / 2);
        let z_profile: Vec<f64> = (0..nz).map(|k| field.values[(midx * ny + midy) * nz + k]).collect();
        self.plots = vec![CurveResult {
            kind: "carrier_density".into(),
            label: "n(z) — плотность электронов".into(),
            x_name: "z [точка]".into(),
            y_name: "n [см⁻³]".into(),
            x: (0..nz).map(|i| i as f64).collect(),
            y: z_profile,
        }];
        self.last_backend = field.backend;
        self.output_text.clear();
        Ok(())
    }

    fn run_extraction(&mut self) -> Result<(), String> {
        let device = self.validated_device()?;
        if self.plots.is_empty() || !device.is_mos() {
            return Err("Сначала рассчитайте характеристики MOS-прибора (кнопка PDE)".into());
        }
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
            "ПРИГОДНОСТЬ: {:.3}\nRMSE(log10 Id): {:.4}\nMAPE: {:.2}%\n\n{}",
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
                    m.label, m.kind, m.x.len()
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
        self.graph_summary = store
            .graph()
            .map(|g| g.summary())
            .unwrap_or_default();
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
        }
        ui.text_edit_singleline(&mut self.device_name);
        egui::Grid::new("device_grid")
            .num_columns(2)
            .spacing(egui::vec2(8.0, 4.0))
            .show(ui, |ui| {
                num_field(ui, "epsilon_r", &mut self.device.epsilon_r);
                num_field(ui, "epsilon_r_ox", &mut self.device.epsilon_r_ox);
                num_field(ui, "μn [см²/В·с]", &mut self.device.electron_mobility_cm2_vs);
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
        ui.horizontal_wrapped(|ui| {
            if ui.button("Характеристики (PDE)").clicked() {
                self.run(&RunAction::Pde);
            }
            if ui.button("Память (state-ODE)").clicked() {
                self.run(&RunAction::Memory);
            }
            if ui.button("Тепло (FEM)").clicked() {
                self.run(&RunAction::Thermal);
            }
            if ui.button("Электрика (FEM)").clicked() {
                self.run(&RunAction::Electric);
            }
            if ui.button("Quantum-Poisson").clicked() {
                self.run(&RunAction::Quantum);
            }
        });
        egui::Grid::new("op_grid").num_columns(2).spacing(egui::vec2(8.0, 4.0)).show(ui, |ui| {
            num_field(ui, "Vg [В]", &mut self.vg);
            num_field(ui, "Vd [В]", &mut self.vd);
            num_field(ui, "Id [А]", &mut self.id_a);
            ui.end_row();
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("Экстракция модели").clicked() {
                if let Err(e) = self.run_extraction() {
                    self.error = Some(e);
                }
            }
            if ui.button("Verilog-A (память)").clicked() {
                if let Err(e) = self.run_verilog_a() {
                    self.error = Some(e);
                }
            }
            if ui.button("Экспорт JSON кривых").clicked() {
                self.export_json();
            }
        });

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
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading("Результаты");
                if !self.metrics.is_empty() {
                    egui::CollapsingHeader::new("Метрики")
                        .default_open(true)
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
                if !self.plots.is_empty() {
                    let plot = Plot::new("results_plot")
                        .height(320.0_f32)
                        .legend(Legend::default());
                    plot.show(ui, |plot_ui| {
                        for curve in &self.plots {
                            let points: Vec<[f64; 2]> = curve
                                .x
                                .iter()
                                .zip(curve.y.iter())
                                .map(|(&x, &y)| [x, y])
                                .collect();
                            plot_ui.line(
                                Line::new(PlotPoints::from(points)).name(curve.label.clone()),
                            );
                        }
                    });
                }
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
                        ui.add(egui::TextEdit::singleline(&mut self.op_form.name).desired_width(360.0));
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
                                ui.selectable_value(&mut self.op_form.material_id, None, "— без материала —");
                                for m in &self.materials {
                                    ui.selectable_value(
                                        &mut self.op_form.material_id,
                                        Some(m.id),
                                        format!(
                                            "#{} {} [{}] εr={:.1}, Eg={:.2}, μn={:.0}, k={:.0}",
                                            m.id, m.name, m.kind, m.epsilon_r, m.bandgap_ev,
                                            m.electron_mobility_cm2_vs, m.thermal_conductivity_w_mk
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
                        ui.add(egui::TextEdit::singleline(&mut self.op_form.notes).desired_width(360.0));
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
                        ui.add(egui::TextEdit::singleline(&mut self.route_form.name).desired_width(360.0));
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
                        ui.add(egui::DragValue::new(&mut self.route_form.wafer_count).speed(1).clamp_range(1..=1000));
                        ui.end_row();
                        ui.label("Описание");
                        ui.add(egui::TextEdit::singleline(&mut self.route_form.description).desired_width(360.0));
                        ui.end_row();
                    });

                ui.separator();
                ui.label("Шаги маршрута:");
                let mut remove_at: Option<usize> = None;
                let mut move_up: Option<usize> = None;
                let mut move_down: Option<usize> = None;
                egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                    for (idx, op_id) in self.route_form.operation_ids.iter().enumerate() {
                        let label = self
                            .operations
                            .iter()
                            .find(|o| o.id == *op_id)
                            .map(|o| format!("{}. {} [{}]", idx + 1, o.name, o.kind))
                            .unwrap_or_else(|| format!("{}. удалённая операция #{op_id}", idx + 1));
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
                        ui.add(egui::TextEdit::singleline(&mut self.batch_form.lot).desired_width(300.0));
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
                                            route.id, route.name, route.diameter_mm, route.device_kind
                                        ),
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Пластин");
                        ui.add(egui::DragValue::new(&mut self.batch_form.wafer_count).speed(1).clamp_range(1..=1000));
                        ui.end_row();
                        ui.label("Подложка");
                        ui.add(egui::TextEdit::singleline(&mut self.batch_form.substrate).desired_width(300.0));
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
                        let text = format!("#{} {} · {}", job.id, job.name, job.status.to_uppercase());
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
                        ui.label(format!("Партия: #{} · Маршрут: #{}", job.batch_id, job.route_id));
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
                    egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                        let mut log_text = String::new();
                        for line in &self.job_logs {
                            log_text.push_str(&format!("[{}] {:<5} {}\n", line.ts, line.level, line.message));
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
                        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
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
        match tech::simulate_wafer_with_presets(&route, &batch, &steps, &params, &materials, &presets) {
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
                .map(|b| format!("#{} {} ({} мм × {})", b.id, b.lot, b.diameter_mm, b.wafer_count))
                .unwrap_or_else(|| "авто".into());
            egui::ComboBox::from_id_source("calc_batch")
                .selected_text(selected_batch)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.calc_batch_id, None, "авто (по маршруту)");
                    for b in &self.batches {
                        ui.selectable_value(
                            &mut self.calc_batch_id,
                            Some(b.id),
                            format!("#{} {} ({} мм × {})", b.id, b.lot, b.diameter_mm, b.wafer_count),
                        );
                    }
                });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Кристалл, мм:");
            ui.add(egui::DragValue::new(&mut self.calc_die_w).speed(0.05).clamp_range(0.05..=100.0));
            ui.label("×");
            ui.add(egui::DragValue::new(&mut self.calc_die_h).speed(0.05).clamp_range(0.05..=100.0));
            ui.label("Edge exclusion, мм:");
            ui.add(egui::DragValue::new(&mut self.calc_edge).speed(0.1).clamp_range(0.0..=50.0));
            ui.label("Дефектность, см⁻²:");
            ui.add(egui::DragValue::new(&mut self.calc_defects).speed(0.005).clamp_range(0.0..=10.0).max_decimals(4));
            if ui.button("Рассчитать").clicked() {
                self.run_calc();
            }
        });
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
                            wafer.map_good, wafer.map_failed, wafer.yield_pct, wafer.poisson_yield_pct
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
                            wafer.mean_tox_nm, wafer.min_tox_nm, wafer.max_tox_nm, wafer.uniformity_pct
                        ));
                        ui.end_row();
                        for z in &wafer.zones {
                            ui.label(format!("Зона {} ({:.1}–{:.1} мм)", z.label, z.radius_from_mm, z.radius_to_mm));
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
                        ui.label(format!("{:.3} мин при 1000 °C", wafer.thermal_budget_min_1000c));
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
                        ui.label(format!("{:.3} мин при 1000 °C", element.total_thermal_budget_min_1000c));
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
                            m.id, m.name, m.slug, m.epsilon_r, m.bandgap_ev, m.thermal_conductivity_w_mk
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
                        ui.add(egui::TextEdit::singleline(&mut self.material_form.slug).desired_width(320.0));
                        ui.end_row();
                        ui.label("Название");
                        ui.add(egui::TextEdit::singleline(&mut self.material_form.name).desired_width(320.0));
                        ui.end_row();
                        ui.label("Тип");
                        egui::ComboBox::from_id_source("material_kind_combo")
                            .selected_text(self.material_form.kind.clone())
                            .show_ui(ui, |ui| {
                                for k in MATERIAL_KINDS {
                                    ui.selectable_value(&mut self.material_form.kind, k.to_string(), k);
                                }
                            });
                        ui.end_row();
                        num_field(ui, "Eg [эВ]", &mut self.material_form.bandgap_ev);
                        num_field(ui, "εr", &mut self.material_form.epsilon_r);
                        num_field(ui, "μn [см²/В·с]", &mut self.material_form.electron_mobility_cm2_vs);
                        num_field(ui, "μp [см²/В·с]", &mut self.material_form.hole_mobility_cm2_vs);
                        num_field(ui, "k тепл. [Вт/м·К]", &mut self.material_form.thermal_conductivity_w_mk);
                        num_field(ui, "CTE [ppm/К]", &mut self.material_form.cte_ppm_k);
                        ui.label("Примечания");
                        ui.add(egui::TextEdit::singleline(&mut self.material_form.notes).desired_width(320.0));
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
        let element = match tech::simulate_element_with_presets(&route, &batch, &steps, &materials, &presets) {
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
                self.status = format!(
                    "{} → {}",
                    tech::pdk_summary(&bundle),
                    dir
                );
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
                None => Err(tech::TechError::Validation("Пресет подложки не выбран".into())),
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
                            p.id, p.diameter_mm, p.wafer_count, p.device_kind, p.material_slug,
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
                        ui.add(egui::TextEdit::singleline(&mut self.preset_form.id).desired_width(320.0));
                        ui.end_row();
                        ui.label("Название");
                        ui.add(egui::TextEdit::singleline(&mut self.preset_form.label).desired_width(320.0));
                        ui.end_row();
                        num_field(ui, "Диаметр [мм]", &mut self.preset_form.diameter_mm);
                        ui.label("Пластин в партии");
                        ui.add(egui::DragValue::new(&mut self.preset_form.wafer_count).clamp_range(1..=1000));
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
                        ui.add(egui::TextEdit::singleline(&mut self.preset_form.tech_node).desired_width(320.0));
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
                            l.id, l.name, l.purpose, l.gds, l.datatype, l.color,
                            l.thickness_nm, l.eps, l.sheet_ohm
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
                        ui.add(egui::TextEdit::singleline(&mut self.layer_form.name).desired_width(320.0));
                        ui.end_row();
                        ui.label("Purpose");
                        ui.add(egui::TextEdit::singleline(&mut self.layer_form.purpose).desired_width(320.0));
                        ui.end_row();
                        ui.label("GDS number");
                        ui.add(egui::DragValue::new(&mut self.layer_form.gds));
                        ui.end_row();
                        ui.label("Datatype");
                        ui.add(egui::DragValue::new(&mut self.layer_form.datatype));
                        ui.end_row();
                        ui.label("Цвет (display.drf)");
                        ui.add(egui::TextEdit::singleline(&mut self.layer_form.color).desired_width(320.0));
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
                            format!("#{} {} ({} мм, {})", r.id, r.name, r.diameter_mm, r.device_kind),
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
                            .selectable_label(selected, format!("{} ({} байт)", f.path, f.content.len()))
                            .clicked()
                        {
                            self.pdk_selected_file = Some(idx);
                        }
                    }
                });
                ui.separator();
                ui.vertical(|ui| {
                    let idx = self.pdk_selected_file.unwrap_or(0).min(bundle.files.len() - 1);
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
                ui.label(RichText::new("● SQLite подключена").color(egui::Color32::from_rgb(60, 170, 90)));
            } else {
                ui.label(RichText::new("○ БД не открыта").color(egui::Color32::GRAY));
            }
        });
    }

    fn tab_bar_ui(&mut self, ui: &mut egui::Ui) {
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
            ] {
                ui.selectable_value(&mut self.tab, tab, label);
            }
        });
    }
}

fn num_field(ui: &mut egui::Ui, label: &str, value: &mut f64) {
    ui.label(label);
    ui.add(egui::DragValue::new(value).speed(0.01).max_decimals(6));
    ui.end_row();
}

impl eframe::App for TspiceWorkbenchApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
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
        if running {
            ctx.request_repaint_after(Duration::from_millis(300));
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

        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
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
        });
    }
}
