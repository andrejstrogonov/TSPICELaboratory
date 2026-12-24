//! Единый слой запуска (facade) поверх вычислительных алгоритмов A-1..A-6.
//! Принимает единый `domain::Device` и маппит его в типы конкретных решателей,
//! возвращая унифицированные результаты. Сокращает дублирование кода GUI/моста.

use crate::domain::{CurveResult, Device, DomainError, FieldResult, SweepConfig};
use std::collections::BTreeMap;
use std::collections::HashMap;

// -----------------------------------------------------------------------------
// Конвертеры `domain::Device` -> параметры конкретных решателей
// -----------------------------------------------------------------------------

trait DeviceParameterConversions {
    fn to_fem(&self) -> crate::fem::DeviceParameters;
    fn to_quantum(&self, effective_mass_ratio: f64) -> crate::quantum_poisson::QuantumDeviceParams;
    fn to_reduced_pde(&self) -> crate::reduced_pde::DeviceParameters;
    fn to_memory(&self) -> crate::memory_state::MemoryDeviceParameters;
    fn to_extraction(&self) -> crate::extraction::DeviceParameters;
}

impl DeviceParameterConversions for Device {
    fn to_fem(&self) -> crate::fem::DeviceParameters {
        crate::fem::DeviceParameters {
            device_type: self.kind.as_str().to_string(),
            width_um: self.width_um,
            length_um: self.length_um,
            tox_nm: self.tox_nm,
            body_thickness_nm: self.body_thickness_nm,
            substrate_thickness_um: self.substrate_thickness_um,
            epsilon_r: self.epsilon_r,
            conductivity_s_m: self.conductivity_s_m,
            thermal_conductivity_w_mk: self.thermal_conductivity_w_mk,
            ambient_temp_k: self.ambient_temp_k,
        }
    }

    fn to_quantum(&self, effective_mass_ratio: f64) -> crate::quantum_poisson::QuantumDeviceParams {
        crate::quantum_poisson::QuantumDeviceParams {
            family: quantum_family(self.kind),
            length_um: self.length_um,
            width_um: self.effective_width_um(),
            body_thickness_nm: self.body_thickness_nm,
            tox_nm: self.tox_nm,
            epsilon_r_body: self.epsilon_r,
            epsilon_r_ox: self.epsilon_r_ox,
            m_eff_conf: effective_mass_ratio,
            m_eff_dos: self.m_eff_dos,
            valley_degeneracy: self.valley_degeneracy,
            nd_cm3: self.nd_cm3,
            na_cm3: self.na_cm3,
            ni_cm3: self.ni_cm3,
            temperature_k: self.temperature_k,
            flatband_voltage_v: self.v_fb,
        }
    }

    fn to_reduced_pde(&self) -> crate::reduced_pde::DeviceParameters {
        crate::reduced_pde::DeviceParameters {
            device_type: reduced_pde_family(self.kind)
                .unwrap_or(crate::reduced_pde::DeviceType::PlanarMosfet),
            epsilon_ox: self.epsilon_r_ox,
            epsilon_semi: self.epsilon_r,
            electron_mobility_cm2_vs: self.electron_mobility_cm2_vs,
            bandgap_ev: self.bandgap_ev,
            doping_cm3: self.doping_cm3,
            tox_nm: self.tox_nm,
            body_thickness_nm: self.body_thickness_nm,
            effective_width_um: self.effective_width_um(),
            length_um: self.length_um,
            temperature_k: self.temperature_k,
            v_fb: self.v_fb,
        }
    }

    fn to_memory(&self) -> crate::memory_state::MemoryDeviceParameters {
        let defaults = crate::memory_state::MemoryDeviceParameters::default();
        crate::memory_state::MemoryDeviceParameters {
            device_type: match self.kind {
                crate::domain::DeviceKind::Memtransistor => {
                    crate::memory_state::MemoryDeviceType::Memtransistor
                }
                _ => crate::memory_state::MemoryDeviceType::Memristor,
            },
            temperature_k: self.temperature_k,
            active_layer_nm: self.active_layer_nm,
            tox_nm: self.tox_nm,
            epsilon_r: self.epsilon_r_ox,
            electron_mobility_cm2_vs: self.electron_mobility_cm2_vs,
            width_um: self.width_um,
            length_um: self.length_um,
            ion_mobility_cm2_vs: self.ion_mobility_cm2_vs,
            low_resistance_ohm: self.low_resistance_ohm,
            high_resistance_ohm: self.high_resistance_ohm,
            set_voltage_v: self.set_voltage_v,
            reset_voltage_v: self.reset_voltage_v,
            activation_energy_ev: self.activation_energy_ev,
            initial_state: self.initial_state,
            state_relaxation_ms: self.state_relaxation_ms,
            gate_coupling: self.gate_coupling,
            vacancy_concentration_cm3: self
                .geometry
                .get("vacancy_concentration_cm3")
                .copied()
                .unwrap_or(defaults.vacancy_concentration_cm3),
            vacancy_site_density_cm3: self
                .geometry
                .get("vacancy_site_density_cm3")
                .copied()
                .unwrap_or(defaults.vacancy_site_density_cm3),
            hopping_activation_ev: self
                .geometry
                .get("hopping_activation_ev")
                .copied()
                .unwrap_or(defaults.hopping_activation_ev),
            hopping_distance_nm: self
                .geometry
                .get("hopping_distance_nm")
                .copied()
                .unwrap_or(defaults.hopping_distance_nm),
            localization_length_nm: self
                .geometry
                .get("localization_length_nm")
                .copied()
                .unwrap_or(defaults.localization_length_nm),
            hopping_attempt_frequency_hz: self
                .geometry
                .get("hopping_attempt_frequency_hz")
                .copied()
                .unwrap_or(defaults.hopping_attempt_frequency_hz),
            vacancy_charge_number: self
                .geometry
                .get("vacancy_charge_number")
                .copied()
                .unwrap_or(defaults.vacancy_charge_number),
        }
    }

    fn to_extraction(&self) -> crate::extraction::DeviceParameters {
        crate::extraction::DeviceParameters {
            name: self.name.clone(),
            device_type: extraction_family(self.kind)
                .unwrap_or(crate::extraction::DeviceType::CadCustom),
            width_um: self.width_um,
            length_um: self.length_um,
            tox_nm: self.tox_nm,
            epsilon_r: self.epsilon_r,
            electron_mobility_cm2_vs: self.electron_mobility_cm2_vs,
            doping_cm3: self.doping_cm3,
            temperature_k: self.temperature_k,
            w_eff_um: Some(self.effective_width_um()),
            buried_oxide_nm: self.buried_oxide_nm,
        }
    }
}

fn quantum_family(kind: crate::domain::DeviceKind) -> crate::quantum_poisson::DeviceFamily {
    use crate::domain::DeviceKind as K;
    use crate::quantum_poisson::DeviceFamily as QF;
    match kind {
        K::PlanarMosfet => QF::PlanarMosfet,
        K::FdSoi => QF::FdSoi,
        K::Finfet => QF::FinFet,
        K::GaaNanosheet => QF::GaaNanosheet,
        K::GaaNanowire => QF::GaaNanowire,
        K::Tfet => QF::Tfet,
        K::Hemt => QF::Hemt,
        K::Memristor => QF::Memristor,
        K::Memtransistor => QF::Memtransistor,
        K::CadCustom => QF::CadCustom,
    }
}

fn reduced_pde_family(kind: crate::domain::DeviceKind) -> Option<crate::reduced_pde::DeviceType> {
    use crate::domain::DeviceKind as K;
    use crate::reduced_pde::DeviceType as RT;
    Some(match kind {
        K::PlanarMosfet => RT::PlanarMosfet,
        K::FdSoi => RT::FdSoi,
        K::Finfet => RT::Finfet,
        K::GaaNanosheet => RT::GaaNanosheet,
        K::GaaNanowire => RT::GaaNanowire,
        K::Tfet => RT::Tfet,
        K::Hemt => RT::Hemt,
        K::CadCustom => RT::CadCustom,
        K::Memristor | K::Memtransistor => return None,
    })
}

fn extraction_family(kind: crate::domain::DeviceKind) -> Option<crate::extraction::DeviceType> {
    use crate::domain::DeviceKind as K;
    use crate::extraction::DeviceType as ET;
    match kind {
        K::PlanarMosfet => Some(ET::PlanarMosfet),
        K::FdSoi => Some(ET::FdSoi),
        K::Finfet => Some(ET::Finfet),
        K::GaaNanosheet => Some(ET::GaaNanosheet),
        K::GaaNanowire => Some(ET::GaaNanowire),
        K::Tfet => Some(ET::Tfet),
        K::Hemt => Some(ET::Hemt),
        K::CadCustom => Some(ET::CadCustom),
        K::Memristor | K::Memtransistor => None,
    }
}

// -----------------------------------------------------------------------------
// Высокоуровневые функции запуска решателей
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct QuantumFieldSet {
    pub electron_density: FieldResult,
    pub potential: FieldResult,
    pub electric_field: FieldResult,
}

fn solve_quantum(
    device: &Device,
    gate_voltage: f64,
    drain_voltage: f64,
    dimension: &str,
    grid_shape: (usize, usize, usize),
    effective_mass_ratio: f64,
    use_gpu: bool,
) -> Result<
    (
        crate::quantum_poisson::QuantumFieldSolution,
        String,
        HashMap<String, f64>,
    ),
    DomainError,
> {
    if !device.kind.supports_quantum() {
        return Err(DomainError::Unsupported(format!(
            "Quantum-Poisson не применим к семейству {}",
            device.kind
        )));
    }
    let (nx, ny, nz) = grid_shape;
    if nx * ny * nz > 300_000 {
        return Err(DomainError::Validation(
            "Слишком крупная сетка Quantum-Poisson (лимит 300k узлов)".into(),
        ));
    }
    let mode = if dimension.eq_ignore_ascii_case("3d") {
        crate::quantum_poisson::QuantumGridMode::Mode3D { nx, ny, nz }
    } else {
        crate::quantum_poisson::QuantumGridMode::Mode2D { nx, nz }
    };
    let params = device.to_quantum(effective_mass_ratio);
    let cfg = crate::quantum_poisson::QuantumPoissonConfig {
        mode,
        v_gate: gate_voltage,
        v_drain: drain_voltage,
        v_source: 0.0,
        use_gpu,
        ..Default::default()
    };

    let accelerator = if use_gpu {
        crate::gpu::WgpuQuantumAccelerator::new()
    } else {
        None
    };
    let accelerator_ref: Option<&dyn crate::quantum_poisson::QuantumGpuAccelerator> = accelerator
        .as_ref()
        .map(|a| a as &dyn crate::quantum_poisson::QuantumGpuAccelerator);
    let solution =
        crate::quantum_poisson::solve_quantum_charge_distribution(&params, &cfg, accelerator_ref)
            .map_err(|e| DomainError::Unsupported(e.to_string()))?;

    let max_den = solution.values.iter().cloned().fold(0.0, f64::max);
    let mut metrics = HashMap::new();
    metrics.insert(
        "QUANTUM_ITERATIONS".into(),
        solution.convergence_history.len() as f64,
    );
    metrics.insert("MAX_ELECTRON_DENSITY_CM3".into(), max_den);
    metrics.insert(
        "CONVERGED".into(),
        if solution.converged { 1.0 } else { 0.0 },
    );

    let backend = match solution.backend {
        crate::quantum_poisson::ComputeBackend::CudaFp64 => match &accelerator {
            Some(acc) => format!(
                "GPU wgpu FP64 ({} · charge + stencil-CG)",
                acc.adapter_name()
            ),
            None => "GPU FP64 (charge + stencil-CG)".into(),
        },
        crate::quantum_poisson::ComputeBackend::CpuFallback => "CPU (Rust Newton-CG)".into(),
    };

    Ok((solution, backend, metrics))
}

/// A-2 · Самосогласованный Quantum-Poisson: карта концентрации электронов.
pub fn solve_quantum_charge_distribution(
    device: &Device,
    gate_voltage: f64,
    drain_voltage: f64,
    dimension: &str,
    grid_shape: (usize, usize, usize),
    effective_mass_ratio: f64,
    use_gpu: bool,
) -> Result<FieldResult, DomainError> {
    let (solution, backend, metrics) = solve_quantum(
        device,
        gate_voltage,
        drain_voltage,
        dimension,
        grid_shape,
        effective_mass_ratio,
        use_gpu,
    )?;
    let (nx, ny, nz) = solution.shape;
    Ok(FieldResult {
        values: solution.values,
        shape: [nx, ny, nz],
        backend,
        metrics,
        description: "Самосогласованная плотность электронов Quantum-Poisson".into(),
    })
}

/// A-2 · Электростатические поля из того же самосогласованного Quantum-Poisson решения.
pub fn solve_quantum_fields(
    device: &Device,
    gate_voltage: f64,
    drain_voltage: f64,
    dimension: &str,
    grid_shape: (usize, usize, usize),
    effective_mass_ratio: f64,
    use_gpu: bool,
) -> Result<QuantumFieldSet, DomainError> {
    let (solution, backend, metrics) = solve_quantum(
        device,
        gate_voltage,
        drain_voltage,
        dimension,
        grid_shape,
        effective_mass_ratio,
        use_gpu,
    )?;
    let (nx, ny, nz) = solution.shape;
    let shape = [nx, ny, nz];
    let dx = device.length_um * 1e-6 / (nx.saturating_sub(1).max(1) as f64);
    let dy = if ny > 1 {
        device.effective_width_um() * 1e-6 / (ny - 1) as f64
    } else {
        1.0
    };
    let dz = device.body_thickness_nm * 1e-9 / (nz.saturating_sub(1).max(1) as f64);
    let gpu = crate::gpu::GpuRuntime::global().ok_or_else(|| {
        DomainError::Unsupported(
            "GPU недоступен: вычисление электрического поля Quantum-Poisson на CPU отключено"
                .into(),
        )
    })?;
    let electric_field = gpu
        .electric_field_magnitude_f32(&solution.potential_v, shape, [dx, dy, dz])
        .ok_or_else(|| {
            DomainError::Unsupported(
                "GPU не смог вычислить модуль градиента Quantum-Poisson".into(),
            )
        })?;
    let max_field = electric_field.iter().copied().fold(0.0, f64::max);
    let mut potential_metrics = metrics.clone();
    potential_metrics.insert("MAX_ELECTRIC_FIELD_V_M".into(), max_field);
    let base_description = "Самосогласованный Quantum-Poisson (подзоны Шрёдингера + Fermi–Dirac)";
    Ok(QuantumFieldSet {
        electron_density: FieldResult {
            values: solution.values,
            shape,
            backend: backend.clone(),
            metrics: metrics.clone(),
            description: "Плотность электронов n(x,y,z) [см⁻³]".into(),
        },
        potential: FieldResult {
            values: solution.potential_v,
            shape,
            backend: backend.clone(),
            metrics: potential_metrics.clone(),
            description: format!("{base_description}: потенциал φ(x,y,z) [В]"),
        },
        electric_field: FieldResult {
            values: electric_field,
            shape,
            backend: format!("GPU wgpu FP32 ({} · ∇φ)", gpu.info().name),
            metrics: potential_metrics,
            description: "Модуль поля |E| = |∇φ| [В/м]".into(),
        },
    })
}

/// A-3 · Reduced-order PDE: характеристики Id–Vg / Id–Vd / Cgg (для MOS-семейств).
pub fn solve_pde_characteristics(
    device: &Device,
    cfg: &SweepConfig,
) -> Result<(Vec<CurveResult>, String, BTreeMap<String, f64>), DomainError> {
    if !device.kind.is_mos() {
        return Err(DomainError::Unsupported(format!(
            "Reduced-order PDE не применим к семейству {}",
            device.kind
        )));
    }
    let params = device.to_reduced_pde();
    let config = crate::reduced_pde::ReducedPdeConfig {
        vg_min_v: cfg.vg_min_v,
        vg_max_v: cfg.vg_max_v,
        vd_linear_v: cfg.vd_linear_v,
        vd_sat_v: cfg.vd_sat_v,
        vd_min_v: cfg.vd_min_v,
        vd_max_v: cfg.vd_max_v,
        gate_points: cfg.gate_points,
        drain_points: cfg.drain_points,
        channel_points: cfg.channel_points,
        poisson_nodes: cfg.poisson_nodes,
        output_curve_count: 4,
        use_gpu: cfg.use_gpu,
    };
    let solver = crate::reduced_pde::CpuBatchPoissonSolver;
    let result = crate::reduced_pde::solve_pde_characteristics(&params, &config, &solver)
        .map_err(|e| DomainError::Unsupported(e.to_string()))?;

    let curves = result
        .curves
        .into_iter()
        .map(|c| CurveResult {
            kind: c.spec_id,
            label: c.label,
            x_name: c.x_name,
            y_name: c.y_name,
            x: c.x,
            y: c.y,
        })
        .collect();

    let mut diagnostics = BTreeMap::new();
    for (k, v) in result.diagnostics {
        diagnostics.insert(k, v);
    }
    Ok((curves, result.backend, diagnostics))
}

/// A-4 · State-ODE характеристики памяти (мемристор / мемтранзистор).
pub fn solve_memory_characteristics(
    device: &Device,
) -> Result<(Vec<CurveResult>, HashMap<String, f64>, String), DomainError> {
    if !device.kind.is_memory() {
        return Err(DomainError::Unsupported(format!(
            "State-ODE модель памяти не применима к семейству {}",
            device.kind
        )));
    }
    let params = device.to_memory();
    let config = crate::memory_state::MemorySweepConfig::default();
    let result = crate::memory_state::solve_memory_characteristics(&params, &config)
        .map_err(|e| DomainError::Unsupported(e.to_string()))?;

    let curves = result
        .curves
        .into_iter()
        .map(|c| CurveResult {
            kind: c.spec_id,
            label: c.label,
            x_name: c.x_field,
            y_name: c.y_field,
            x: c.x,
            y: c.y,
        })
        .collect();

    Ok((curves, result.summary_metrics, result.backend))
}

/// Coupled hopping-current and vacancy-migration fields for a memory device.
pub fn solve_memory_transport_fields(
    device: &Device,
    config: &crate::memory_transport::MemoryTransportConfig,
) -> Result<crate::memory_transport::MemoryTransportSolution, DomainError> {
    if !device.kind.is_memory() {
        return Err(DomainError::Unsupported(format!(
            "Hopping и миграция дефектов применимы только к memristor/memtransistor, а не к {}",
            device.kind
        )));
    }
    let params = device.to_memory();
    crate::memory_transport::solve_memory_transport(&params, config)
        .map_err(|error| DomainError::Validation(error.to_string()))
}

/// A-1 · Стационарный тепловой FEM-расчёт (FR-EXT-08).
pub fn solve_steady_thermal(
    device: &Device,
    drain_voltage_v: f64,
    drain_current_a: f64,
    grid_shape: [usize; 3],
) -> Result<(FieldResult, HashMap<String, f64>), DomainError> {
    let params = device.to_fem();
    let op = crate::fem::OperatingPoint {
        v_source: 0.0,
        v_drain: drain_voltage_v,
        v_gate: 0.0,
        i_drain: drain_current_a,
    };
    let hw = crate::fem::HardwareCapabilities::detect();
    let result = crate::fem::solve_steady_thermal(&params, &op, grid_shape, &hw)
        .map_err(|e| DomainError::Unsupported(e.to_string()))?;

    let mut metrics = HashMap::new();
    metrics.insert("POWER_W".into(), (drain_voltage_v * drain_current_a).abs());
    metrics.insert("TMAX_K".into(), result.t_max_k);
    metrics.insert("DELTA_TMAX_K".into(), result.delta_t_k);
    metrics.insert("RTH_K_W".into(), result.r_th_k_w);

    let backend = match result.temperature.backend {
        crate::fem::ComputeBackend::CudaFp64 => gpu_backend_label("FEM thermal"),
        crate::fem::ComputeBackend::CpuScipy => "CPU (sprs/CG)".into(),
    };
    Ok((
        FieldResult {
            values: result.temperature.values,
            shape: result.temperature.shape,
            backend,
            metrics: metrics.clone(),
            description: "Стационарное 3D уравнение теплопроводности (P = Vds·Id)".into(),
        },
        metrics,
    ))
}

/// A-1 · Квазистатическое электрическое поле (Лаплас + Био–Савар).
pub fn solve_quasistatic_electric_field(
    device: &Device,
    gate_voltage: f64,
    drain_voltage: f64,
    drain_current_a: f64,
    grid_shape: [usize; 3],
) -> Result<(FieldResult, FieldResult, FieldResult), DomainError> {
    let params = device.to_fem();
    let op = crate::fem::OperatingPoint {
        v_source: 0.0,
        v_drain: drain_voltage,
        v_gate: gate_voltage,
        i_drain: drain_current_a,
    };
    let hw = crate::fem::HardwareCapabilities::detect();
    let result = crate::fem::solve_quasistatic_electric_field(&params, &op, grid_shape, &hw)
        .map_err(|e| DomainError::Unsupported(e.to_string()))?;

    let backend: String = match result.potential.backend {
        crate::fem::ComputeBackend::CudaFp64 => gpu_backend_label("FEM electrostatics"),
        crate::fem::ComputeBackend::CpuScipy => "CPU (sprs/CG)".into(),
    };
    let mut metrics = HashMap::new();
    metrics.insert("CGEO_F".into(), result.capacitance_f);
    metrics.insert("ELECTROSTATIC_ENERGY_J".into(), result.stored_energy_j);
    metrics.insert(
        "BMAX_EST_T".into(),
        result
            .magnetic_field_mag
            .values
            .iter()
            .cloned()
            .fold(0.0, f64::max),
    );
    metrics.insert(
        "EMAX_V_M".into(),
        result
            .electric_field_mag
            .values
            .iter()
            .cloned()
            .fold(0.0, f64::max),
    );

    Ok((
        FieldResult {
            values: result.potential.values,
            shape: result.potential.shape,
            backend: backend.clone(),
            metrics: metrics.clone(),
            description: "Квазистатическое 3D уравнение Лапласа (границы Дирихле)".into(),
        },
        FieldResult {
            values: result.electric_field_mag.values,
            shape: result.electric_field_mag.shape,
            backend: backend.clone(),
            metrics: metrics.clone(),
            description: "Модуль напряжённости электрического поля |E(x,y,z)|".into(),
        },
        FieldResult {
            values: result.magnetic_field_mag.values,
            shape: result.magnetic_field_mag.shape,
            backend,
            metrics,
            description: "Аналитическая карта магнитной индукции по Био–Савару–Лапласу".into(),
        },
    ))
}

/// A-9/S10 · Поведенческая ВАХ TFET/HEMT (symbolic B-source `S10_BEHAVIORAL_SUBCKT`).
/// Кривые Id–Vg (linear/saturation), Cgg–Vg и семейство Id–Vd отдаются в том же
/// формате CurveResult, что и A-3, поэтому экстракция и характеристики работают
/// без изменений. Маршрут соответствует диспетчеру hybrid_runtime (A-9).
pub fn solve_behavioral_characteristics(
    device: &Device,
    cfg: &SweepConfig,
) -> Result<(Vec<CurveResult>, String, BTreeMap<String, f64>), DomainError> {
    if !matches!(device.kind, crate::domain::DeviceKind::Tfet | crate::domain::DeviceKind::Hemt) {
        return Err(DomainError::Unsupported(format!(
            "Поведенческая B-source (S10) применима к tfet/hemt, а не к {}",
            device.kind
        )));
    }
    use crate::gradient_comparison::{
        EvaluationPurpose, JacobianProvider, SymbolicAndBytecodeModel, TerminalVoltages,
    };

    let cox = device.oxide_capacitance_per_area();
    let w_m = device.effective_width_um() * 1e-6;
    let l_m = device.length_um * 1e-6;
    let cox_total_f = cox * w_m * l_m;
    let mu_m2 = device.electron_mobility_cm2_vs * 1e-4;
    let aspect = device.effective_width_um() / device.length_um.max(1e-9);
    let i_scale = (mu_m2 * cox * aspect * 0.25).clamp(1e-12, 1.0);
    // Семейственные коэффициенты поведенческой ВАХ:
    // TFET — подпороговый наклон ~33 мВ/дек (softplus k_vg≈70);
    // HEMT — нормально-открытый прибор, Vth ≈ -0.3 В (v_shift = k_vg·Vth).
    let (k_vg, v_shift, k_vd) = match device.kind {
        crate::domain::DeviceKind::Tfet => (70.0_f64, 14.0_f64, 5.0_f64),
        _ => (32.0_f64, -9.6_f64, 3.0_f64),
    };
    let model =
        SymbolicAndBytecodeModel::compile_behavioral_fet(i_scale, k_vg, v_shift, k_vd, cox_total_f);
    let jacobian = |vg: f64, vd: f64| -> Result<crate::gradient_comparison::DeviceJacobian, DomainError> {
        model
            .evaluate(
                TerminalVoltages::new(vg, vd, 0.0, 0.0),
                0.0,
                EvaluationPurpose::DiagnosticMetrics,
            )
            .map_err(|e| DomainError::Unsupported(e.to_string()))
    };

    let linspace = |start: f64, end: f64, n: usize| -> Vec<f64> {
        if n <= 1 {
            return vec![start];
        }
        (0..n)
            .map(|i| start + (end - start) * i as f64 / (n - 1) as f64)
            .collect()
    };
    let gate_points = cfg.gate_points.max(9);
    let drain_points = cfg.drain_points.max(9);
    let vg_grid = linspace(cfg.vg_min_v, cfg.vg_max_v, gate_points);
    let vd_grid = linspace(cfg.vd_min_v, cfg.vd_max_v, drain_points);

    let mut curves = Vec::new();
    for (bias, mode) in [(cfg.vd_linear_v, "linear"), (cfg.vd_sat_v, "saturation")] {
        let mut id = Vec::with_capacity(gate_points);
        for &vg in &vg_grid {
            id.push(jacobian(vg, bias)?.id);
        }
        curves.push(CurveResult {
            kind: "idvg".into(),
            label: format!("Id–Vg ({mode}, Vd = {bias:.2} V)"),
            x_name: "Vg".into(),
            y_name: "Id".into(),
            x: vg_grid.clone(),
            y: id,
        });
    }
    let mut cgg = Vec::with_capacity(gate_points);
    for &vg in &vg_grid {
        cgg.push(jacobian(vg, 0.0)?.cgg.max(0.0));
    }
    curves.push(CurveResult {
        kind: "cv_cgg".into(),
        label: "Cgg–Vg (поведенческая ёмкость, Vd = 0 V)".into(),
        x_name: "Vg".into(),
        y_name: "Cgg".into(),
        x: vg_grid.clone(),
        y: cgg,
    });
    let vg_span = cfg.vg_max_v - cfg.vg_min_v;
    let output_curve_count = 4usize;
    for idx in 0..output_curve_count {
        let frac = 0.65 + (1.0 - 0.65) * idx as f64 / (output_curve_count - 1).max(1) as f64;
        let vg_level = cfg.vg_min_v + frac * vg_span;
        let mut id_out = Vec::with_capacity(drain_points);
        for &vd in &vd_grid {
            id_out.push(jacobian(vg_level, vd)?.id);
        }
        curves.push(CurveResult {
            kind: "idvd".into(),
            label: format!("Id–Vd #{idx} (Vg = {vg_level:.2} V)"),
            x_name: "Vd".into(),
            y_name: "Id".into(),
            x: vd_grid.clone(),
            y: id_out,
        });
    }

    let mut diagnostics = BTreeMap::new();
    diagnostics.insert("ALGORITHM_TAG_S10".into(), 1.0);
    diagnostics.insert("I_SCALE_A".into(), i_scale);
    diagnostics.insert("K_VG_PER_V".into(), k_vg);
    diagnostics.insert("V_SHIFT_V".into(), v_shift);
    diagnostics.insert("K_VD_PER_V".into(), k_vd);
    diagnostics.insert("COX_TOTAL_F".into(), cox_total_f);
    diagnostics.insert("VG_MIN_V".into(), cfg.vg_min_v);
    diagnostics.insert("VG_MAX_V".into(), cfg.vg_max_v);
    Ok((
        curves,
        format!(
            "CPU (behavioral B-source · S10_BEHAVIORAL_SUBCKT · {})",
            device.kind
        ),
        diagnostics,
    ))
}

/// A-5 · Публичный маппинг доменного прибора в параметры экстрактора
/// (нужен UI для расчёта характеристик прибора по рассчитанным кривым).
pub fn device_extraction_params(device: &Device) -> crate::extraction::DeviceParameters {
    device.to_extraction()
}

/// A-5 · Экстракция компактной модели (BSIM4 / BSIM-CMG / поведенческая) + SPICE/JSON.
pub fn extract_compact_model(
    device: &Device,
    sweeps: &[crate::extraction::IvSweep],
    target: crate::extraction::TargetSimulator,
) -> Result<crate::extraction::SpiceModelArtifact, DomainError> {
    let params = device.to_extraction();
    let input = crate::extraction::ExtractionInput {
        id_vg_graphs: sweeps.to_vec(),
        ..Default::default()
    };
    crate::extraction::extract_compact_model(&params, &input, target)
        .map_err(|e| DomainError::Unsupported(e.to_string()))
}

/// A-6 · Генерация Verilog-A для мемристивных моделей (FR-EXT-06).
pub fn generate_memory_verilog_a(device: &Device) -> Result<String, DomainError> {
    crate::verification::generate_memory_verilog_a_for_device(device)
}

/// Конвертация кривой измерения из `io::Measurement` в sweep экстрактора.
fn gpu_backend_label(kind: &str) -> String {
    match crate::gpu::GpuRuntime::global() {
        Some(gpu) => format!("GPU wgpu FP64 ({} · {})", gpu.info().name, kind),
        None => format!("GPU FP64 ({kind})"),
    }
}

pub fn measurement_to_idvg_sweeps(
    measurements: &[crate::io::Measurement],
) -> Vec<crate::extraction::IvSweep> {
    measurements
        .iter()
        .filter(|m| m.kind == "idvg" || m.kind == "idvd")
        .map(|m| crate::extraction::IvSweep {
            v: m.x.clone(),
            i: m.y.clone(),
            bias_v: m
                .columns
                .get("vd")
                .and_then(|c| c.first())
                .copied()
                .unwrap_or(0.05),
            instance_length_um: None,
            instance_width_um: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behavioral_characteristics_cover_tfet_and_reject_mos() {
        let tfet = Device::new("tfet", crate::domain::DeviceKind::Tfet);
        let cfg = SweepConfig::default();
        let (curves, backend, diag) =
            solve_behavioral_characteristics(&tfet, &cfg).expect("tfet behavioral route");
        assert_eq!(curves.iter().filter(|c| c.kind == "idvg").count(), 2);
        assert_eq!(curves.iter().filter(|c| c.kind == "idvd").count(), 4);
        assert!(curves.iter().any(|c| c.kind == "cv_cgg"));
        assert!(backend.contains("S10_BEHAVIORAL_SUBCKT"));
        assert!(diag.contains_key("I_SCALE_A"));
        let idvg = curves.iter().find(|c| c.kind == "idvg").unwrap();
        assert!(idvg
            .y
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v < 100.0));
        for window in idvg.y.windows(2) {
            assert!(window[1] >= window[0] - 1e-18, "Id(Vg) must be monotonic");
        }
        let hemt = Device::new("hemt", crate::domain::DeviceKind::Hemt);
        assert!(solve_behavioral_characteristics(&hemt, &cfg).is_ok());
        let planar = Device::new("m", crate::domain::DeviceKind::PlanarMosfet);
        assert!(solve_behavioral_characteristics(&planar, &cfg).is_err());
    }

    #[test]
    fn quantum_fields_return_density_potential_and_finite_electric_field() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let device = Device::new(
            "quantum field test",
            crate::domain::DeviceKind::PlanarMosfet,
        );
        let fields = solve_quantum_fields(&device, 0.8, 0.05, "2d", (12, 1, 10), 0.916, false)
            .expect("Quantum-Poisson field calculation should succeed");

        assert_eq!(fields.electron_density.shape, [12, 1, 10]);
        assert_eq!(fields.potential.shape, [12, 1, 10]);
        assert_eq!(fields.electric_field.shape, [12, 1, 10]);
        assert!(fields
            .electron_density
            .values
            .iter()
            .all(|value| value.is_finite()));
        assert!(fields
            .potential
            .values
            .iter()
            .all(|value| value.is_finite()));
        assert!(fields
            .electric_field
            .values
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(fields
            .electric_field
            .values
            .iter()
            .any(|value| *value > 0.0));
    }

    #[test]
    fn memory_transport_is_exposed_only_for_memory_devices() {
        let mos = Device::new("MOS field test", crate::domain::DeviceKind::PlanarMosfet);
        let config = crate::memory_transport::MemoryTransportConfig {
            grid_shape: [5, 3, 5],
            duration_s: 0.0,
            ..Default::default()
        };
        assert!(solve_memory_transport_fields(&mos, &config).is_err());
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let device = Device::new("memristor field test", crate::domain::DeviceKind::Memristor);
        let solution = solve_memory_transport_fields(&device, &config)
            .expect("memristor transport field calculation should succeed");
        assert_eq!(solution.shape, [5, 3, 5]);
        assert!(solution
            .hopping_current_density_a_m2
            .iter()
            .all(|value| value.is_finite()));

        let transistor = Device::new(
            "memtransistor field test",
            crate::domain::DeviceKind::Memtransistor,
        );
        let transistor_solution = solve_memory_transport_fields(&transistor, &config)
            .expect("memtransistor transport field calculation should succeed");
        assert_eq!(transistor_solution.shape, [5, 3, 5]);
    }
}
