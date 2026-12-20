//! GPU vacancy drift-diffusion and field-assisted hopping for memory devices.
//! The 1D path and its 3D volume expansion are both computed by wgpu kernels.

use std::collections::HashMap;

use crate::memory_state::{MemoryDeviceParameters, MemoryDeviceType, MemoryStateError};

#[cfg(test)]
use crate::memory_state::KB_EV_PER_K;
#[cfg(test)]
const Q_E: f64 = 1.602_176_634e-19;
#[cfg(test)]
const KB_J_PER_K: f64 = 1.380_649e-23;

#[derive(Debug, Clone)]
pub struct MemoryTransportConfig {
    pub grid_shape: [usize; 3],
    pub applied_voltage_v: f64,
    pub gate_voltage_v: f64,
    pub duration_s: f64,
    pub time_steps: usize,
}

impl Default for MemoryTransportConfig {
    fn default() -> Self {
        Self {
            grid_shape: [13, 5, 13],
            applied_voltage_v: 0.5,
            gate_voltage_v: 0.8,
            duration_s: 1e-3,
            time_steps: 20,
        }
    }
}

impl MemoryTransportConfig {
    fn validate(&self) -> Result<(), MemoryStateError> {
        if self.grid_shape.iter().any(|&n| n < 3)
            || self.grid_shape.iter().product::<usize>() > 300_000
        {
            return Err(MemoryStateError::InvalidSweepConfig(
                "сетка транспортного расчёта должна иметь >= 3 узлов по каждой оси и не более 300000 узлов".into(),
            ));
        }
        if !self.applied_voltage_v.is_finite()
            || !self.gate_voltage_v.is_finite()
            || !self.duration_s.is_finite()
            || self.duration_s < 0.0
            || self.time_steps == 0
        {
            return Err(MemoryStateError::InvalidSweepConfig(
                "напряжения должны быть конечными, duration_s >= 0 и time_steps > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MemoryTransportSolution {
    pub shape: [usize; 3],
    pub potential_v: Vec<f64>,
    pub electric_field_v_m: Vec<f64>,
    pub vacancy_concentration_cm3: Vec<f64>,
    pub hopping_current_density_a_m2: Vec<f64>,
    pub conductivity_s_m: Vec<f64>,
    pub vacancy_flux_m2_s: Vec<f64>,
    pub metrics: HashMap<String, f64>,
    pub backend: String,
}

#[cfg(test)]
struct ProfileFields {
    potential_v: Vec<f64>,
    electric_field_v_m: Vec<f64>,
    current_density_a_m2: Vec<f64>,
    conductivity_s_m: Vec<f64>,
}

#[cfg(test)]
fn hopping_amplitude(
    concentration_m3: f64,
    params: &MemoryDeviceParameters,
    gate_factor: f64,
) -> f64 {
    let distance_m = params.hopping_distance_nm * 1e-9;
    let localization_m = params.localization_length_nm * 1e-9;
    let attenuation = (-2.0 * distance_m / localization_m
        - params.hopping_activation_ev / (KB_EV_PER_K * params.temperature_k))
        .exp();
    (2.0 * Q_E
        * concentration_m3.max(1.0)
        * params.hopping_attempt_frequency_hz
        * distance_m
        * attenuation
        * gate_factor)
        .max(1e-290)
}

#[cfg(test)]
fn voltage_for_current(current_density: f64, amplitudes: &[f64], beta: f64, dx: f64) -> f64 {
    amplitudes
        .iter()
        .map(|&amplitude| (current_density / amplitude).asinh() / beta * dx)
        .sum()
}

#[cfg(test)]
fn solve_hopping_profile(
    concentration: &[f64],
    params: &MemoryDeviceParameters,
    voltage_v: f64,
    length_m: f64,
    gate_voltage_v: f64,
) -> ProfileFields {
    let n = concentration.len();
    let dx = length_m / (n - 1) as f64;
    let gate_factor = if params.device_type == MemoryDeviceType::Memtransistor {
        1.0 + params.gate_coupling.max(0.0) * gate_voltage_v.tanh().max(0.0)
    } else {
        1.0
    };
    let amplitudes: Vec<f64> = concentration
        .windows(2)
        .map(|pair| hopping_amplitude(0.5 * (pair[0] + pair[1]), params, gate_factor))
        .collect();
    let beta = Q_E * params.hopping_distance_nm * 1e-9 / (2.0 * KB_J_PER_K * params.temperature_k);
    let target_voltage = voltage_v.abs();
    let mut current_density = 0.0;
    if target_voltage > 0.0 {
        let min_amplitude = amplitudes.iter().copied().fold(f64::INFINITY, f64::min);
        let mut low = 0.0;
        let mut high = (min_amplitude * (beta * target_voltage / length_m).sinh()).max(1e-280);
        for _ in 0..160 {
            if voltage_for_current(high, &amplitudes, beta, dx) >= target_voltage {
                break;
            }
            high *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (low + high);
            if voltage_for_current(mid, &amplitudes, beta, dx) < target_voltage {
                low = mid;
            } else {
                high = mid;
            }
        }
        current_density = 0.5 * (low + high) * voltage_v.signum();
    }

    let mut potential_v = vec![0.0; n];
    let mut electric_field_v_m = vec![0.0; n];
    let mut conductivity_s_m = vec![0.0; n];
    let mut current_density_a_m2 = vec![current_density; n];
    let direction = -voltage_v.signum();
    for i in 0..n - 1 {
        let field_abs = if target_voltage > 0.0 {
            (current_density.abs() / amplitudes[i]).asinh() / beta
        } else {
            0.0
        };
        let field = direction * field_abs;
        electric_field_v_m[i] = field;
        potential_v[i + 1] = potential_v[i] - field * dx;
        let sigma = if field_abs > 1e-20 {
            current_density.abs() / field_abs
        } else {
            amplitudes[i] * beta
        };
        conductivity_s_m[i] = sigma;
    }
    electric_field_v_m[n - 1] = electric_field_v_m[n - 2];
    conductivity_s_m[n - 1] = conductivity_s_m[n - 2];
    current_density_a_m2[n - 1] = current_density_a_m2[n - 2];
    ProfileFields {
        potential_v,
        electric_field_v_m,
        current_density_a_m2,
        conductivity_s_m,
    }
}

#[cfg(test)]
fn vacancy_flux(
    concentration: &[f64],
    electric_field_v_m: &[f64],
    dx: f64,
    mobility_m2_vs: f64,
    charge_number: f64,
    diffusivity_m2_s: f64,
) -> Vec<f64> {
    let n = concentration.len();
    let mut faces = vec![0.0; n + 1];
    for face in 1..n {
        let e_face = 0.5 * (electric_field_v_m[face - 1] + electric_field_v_m[face]);
        let drift_velocity = charge_number * mobility_m2_vs * e_face;
        let upwind_concentration = if drift_velocity >= 0.0 {
            concentration[face - 1]
        } else {
            concentration[face]
        };
        faces[face] = drift_velocity * upwind_concentration
            - diffusivity_m2_s * (concentration[face] - concentration[face - 1]) / dx;
    }
    faces
}

#[cfg(test)]
fn advance_vacancies(
    concentration: &mut [f64],
    electric_field_v_m: &[f64],
    params: &MemoryDeviceParameters,
    duration_s: f64,
    length_m: f64,
) -> Result<(), MemoryStateError> {
    let n = concentration.len();
    let dx = length_m / (n - 1) as f64;
    let mobility = params.ion_mobility_cm2_vs
        * 1e-4
        * (-params.activation_energy_ev / KB_EV_PER_K * (1.0 / params.temperature_k - 1.0 / 300.0))
            .exp();
    let charge_number = params.vacancy_charge_number;
    let diffusivity = mobility * KB_J_PER_K * params.temperature_k / (charge_number * Q_E);
    let max_field = electric_field_v_m
        .iter()
        .map(|e| e.abs())
        .fold(0.0, f64::max);
    let max_velocity = charge_number.abs() * mobility * max_field;
    let rate = max_velocity / dx + 2.0 * diffusivity / (dx * dx);
    let stable_dt = if rate > 0.0 {
        0.9 / rate
    } else {
        f64::INFINITY
    };
    let substeps = if duration_s > 0.0 && stable_dt.is_finite() {
        (duration_s / stable_dt).ceil().max(1.0) as usize
    } else {
        1
    };
    if substeps > 100_000 {
        return Err(MemoryStateError::InvalidSweepConfig(
            "для устойчивой миграции вакансий требуется более 100000 шагов".into(),
        ));
    }
    let dt = duration_s / substeps as f64;
    let max_concentration = params.vacancy_site_density_cm3 * 1e6;
    for _ in 0..substeps {
        let flux_faces = vacancy_flux(
            concentration,
            electric_field_v_m,
            dx,
            mobility,
            charge_number,
            diffusivity,
        );
        let previous = concentration.to_vec();
        for i in 0..n {
            concentration[i] = (previous[i] - dt / dx * (flux_faces[i + 1] - flux_faces[i]))
                .clamp(0.0, max_concentration);
        }
    }
    Ok(())
}

#[cfg(test)]
fn expand_profile(profile: &[f64], shape: [usize; 3], path_axis: usize) -> Vec<f64> {
    let [nx, ny, nz] = shape;
    let mut expanded = vec![0.0; nx * ny * nz];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let path_index = match path_axis {
                    0 => ix,
                    2 => iz,
                    _ => unreachable!("transport axis must be x or z"),
                };
                expanded[(ix * ny + iy) * nz + iz] = profile[path_index];
            }
        }
    }
    expanded
}

/// GPU solver for field-assisted hopping and charged-vacancy migration.
/// The solved path is expanded into a 3D rectangular volume on the GPU.
pub fn solve_memory_transport(
    params: &MemoryDeviceParameters,
    config: &MemoryTransportConfig,
) -> Result<MemoryTransportSolution, MemoryStateError> {
    params.validate()?;
    config.validate()?;
    let runtime = crate::gpu::GpuRuntime::global().ok_or_else(|| {
        MemoryStateError::InvalidSweepConfig(
            "GPU недоступен: memory transport не запускается на CPU".into(),
        )
    })?;
    let output = runtime
        .memory_transport_f32(params, config)
        .map_err(MemoryStateError::InvalidSweepConfig)?;
    let path_axis = match params.device_type {
        MemoryDeviceType::Memristor => 2,
        MemoryDeviceType::Memtransistor => 0,
    };
    let path_nodes = config.grid_shape[path_axis];
    let profile_a = output.profile_a;
    let profile_b = output.profile_b;
    if profile_a.len() != path_nodes
        || profile_b.len() != path_nodes
        || output.volume_a.len() != config.grid_shape.iter().product::<usize>()
        || output.volume_b.len() != output.volume_a.len()
        || profile_a
            .iter()
            .chain(profile_b.iter())
            .flatten()
            .any(|value| !value.is_finite())
        || output
            .volume_a
            .iter()
            .chain(output.volume_b.iter())
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(MemoryStateError::InvalidSweepConfig(
            "GPU memory transport вернул некорректный результат".into(),
        ));
    }

    let current_area_m2 = match params.device_type {
        MemoryDeviceType::Memristor => params.width_um * params.length_um * 1e-12,
        MemoryDeviceType::Memtransistor => params.width_um * params.active_layer_nm * 1e-15,
    };
    let signed_current_density = profile_a[0][2] as f64;
    let current_a = signed_current_density * current_area_m2;
    let max_field = profile_a
        .iter()
        .map(|value| value[1].abs() as f64)
        .fold(0.0, f64::max);
    let max_flux = profile_b
        .iter()
        .map(|value| value[1].abs() as f64)
        .fold(0.0, f64::max);
    let mean_sigma = profile_a
        .iter()
        .map(|value| value[3] as f64)
        .sum::<f64>()
        / path_nodes as f64;
    let c_high = params.vacancy_concentration_cm3 * 1e6;
    let c_low = (c_high * 1e-3).max(1.0);
    let width = 1.5 / (path_nodes - 1) as f64;
    let concentration_initial_mean = c_low
        + (c_high - c_low)
            * (0..path_nodes)
                .map(|index| {
                    let position = index as f64 / (path_nodes - 1) as f64;
                    1.0 / (1.0 + ((position - params.initial_state) / width).exp())
                })
                .sum::<f64>()
            / path_nodes as f64;
    let concentration_final_mean = profile_b
        .iter()
        .map(|value| value[0] as f64)
        .sum::<f64>()
        / path_nodes as f64;
    let mass_error = if concentration_initial_mean > 0.0 {
        (concentration_final_mean - concentration_initial_mean) / concentration_initial_mean
    } else {
        0.0
    };
    let mut metrics = HashMap::new();
    metrics.insert("HOPPING_CURRENT_A".into(), current_a);
    metrics.insert("HOPPING_CURRENT_DENSITY_A_M2".into(), signed_current_density);
    metrics.insert("HOPPING_CONDUCTIVITY_MEAN_S_M".into(), mean_sigma);
    metrics.insert("MAX_ELECTRIC_FIELD_V_M".into(), max_field);
    metrics.insert("MAX_VACANCY_FLUX_M2_S".into(), max_flux);
    metrics.insert(
        "VACANCY_CONCENTRATION_INITIAL_MEAN_CM3".into(),
        concentration_initial_mean / 1e6,
    );
    metrics.insert(
        "VACANCY_CONCENTRATION_FINAL_MEAN_CM3".into(),
        concentration_final_mean / 1e6,
    );
    metrics.insert("VACANCY_MASS_RELATIVE_CHANGE".into(), mass_error);
    metrics.insert("HOPPING_ACTIVATION_EV".into(), params.hopping_activation_ev);

    let values_a = output.volume_a;
    let values_b = output.volume_b;
    Ok(MemoryTransportSolution {
        shape: config.grid_shape,
        potential_v: values_a.iter().map(|value| value[0] as f64).collect(),
        electric_field_v_m: values_a.iter().map(|value| value[1] as f64).collect(),
        vacancy_concentration_cm3: values_a.iter().map(|value| value[2] as f64).collect(),
        conductivity_s_m: values_a.iter().map(|value| value[3] as f64).collect(),
        hopping_current_density_a_m2: values_b.iter().map(|value| value[0] as f64).collect(),
        vacancy_flux_m2_s: values_b.iter().map(|value| value[1] as f64).collect(),
        metrics,
        backend: format!(
            "GPU wgpu FP32 ({}) · hopping + vacancy drift-diffusion + 3D field expansion",
            runtime.info().name
        ),
    })
}

#[cfg(test)]
fn solve_memory_transport_cpu(
    params: &MemoryDeviceParameters,
    config: &MemoryTransportConfig,
) -> Result<MemoryTransportSolution, MemoryStateError> {
    params.validate()?;
    config.validate()?;

    let shape = config.grid_shape;
    let path_axis = match params.device_type {
        MemoryDeviceType::Memristor => 2,
        MemoryDeviceType::Memtransistor => 0,
    };
    let path_nodes = shape[path_axis];
    let length_m = match params.device_type {
        MemoryDeviceType::Memristor => params.active_layer_nm * 1e-9,
        MemoryDeviceType::Memtransistor => params.length_um * 1e-6,
    };
    let dx = length_m / (path_nodes - 1) as f64;
    let c_high = params.vacancy_concentration_cm3 * 1e6;
    let c_low = (c_high * 1e-3).max(1.0);
    let width = 1.5 / (path_nodes - 1) as f64;
    let mut concentration: Vec<f64> = (0..path_nodes)
        .map(|i| {
            let position = i as f64 / (path_nodes - 1) as f64;
            let profile = 1.0 / (1.0 + ((position - params.initial_state) / width).exp());
            c_low + (c_high - c_low) * profile
        })
        .collect();

    let duration_per_step = config.duration_s / config.time_steps as f64;
    let mut fields = solve_hopping_profile(
        &concentration,
        params,
        config.applied_voltage_v,
        length_m,
        config.gate_voltage_v,
    );
    let mut flux = vec![0.0; path_nodes + 1];
    for _ in 0..config.time_steps {
        advance_vacancies(
            &mut concentration,
            &fields.electric_field_v_m,
            params,
            duration_per_step,
            length_m,
        )?;
        fields = solve_hopping_profile(
            &concentration,
            params,
            config.applied_voltage_v,
            length_m,
            config.gate_voltage_v,
        );
    }
    flux = vacancy_flux(
        &concentration,
        &fields.electric_field_v_m,
        dx,
        params.ion_mobility_cm2_vs
            * 1e-4
            * (-params.activation_energy_ev / KB_EV_PER_K
                * (1.0 / params.temperature_k - 1.0 / 300.0))
                .exp(),
        params.vacancy_charge_number,
        params.ion_mobility_cm2_vs * 1e-4 * KB_J_PER_K * params.temperature_k
            / (params.vacancy_charge_number * Q_E),
    );
    let concentration_initial_mean = c_low
        + (c_high - c_low)
            * (0..path_nodes)
                .map(|i| {
                    let position = i as f64 / (path_nodes - 1) as f64;
                    1.0 / (1.0 + ((position - params.initial_state) / width).exp())
                })
                .sum::<f64>()
            / path_nodes as f64;
    let concentration_final_mean = concentration.iter().sum::<f64>() / path_nodes as f64;

    let current_area_m2 = match params.device_type {
        MemoryDeviceType::Memristor => params.width_um * params.length_um * 1e-12,
        MemoryDeviceType::Memtransistor => params.width_um * params.active_layer_nm * 1e-15,
    };
    let signed_current = fields.current_density_a_m2.first().copied().unwrap_or(0.0);
    let current_a = signed_current * current_area_m2;
    let max_field = fields
        .electric_field_v_m
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    let max_flux = flux.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let mean_sigma =
        fields.conductivity_s_m.iter().sum::<f64>() / fields.conductivity_s_m.len() as f64;
    let mass_error = if concentration_initial_mean > 0.0 {
        (concentration_final_mean - concentration_initial_mean) / concentration_initial_mean
    } else {
        0.0
    };
    let mut metrics = HashMap::new();
    metrics.insert("HOPPING_CURRENT_A".into(), current_a);
    metrics.insert("HOPPING_CURRENT_DENSITY_A_M2".into(), signed_current);
    metrics.insert("HOPPING_CONDUCTIVITY_MEAN_S_M".into(), mean_sigma);
    metrics.insert("MAX_ELECTRIC_FIELD_V_M".into(), max_field);
    metrics.insert("MAX_VACANCY_FLUX_M2_S".into(), max_flux);
    metrics.insert(
        "VACANCY_CONCENTRATION_INITIAL_MEAN_CM3".into(),
        concentration_initial_mean / 1e6,
    );
    metrics.insert(
        "VACANCY_CONCENTRATION_FINAL_MEAN_CM3".into(),
        concentration_final_mean / 1e6,
    );
    metrics.insert("VACANCY_MASS_RELATIVE_CHANGE".into(), mass_error);
    metrics.insert("HOPPING_ACTIVATION_EV".into(), params.hopping_activation_ev);

    Ok(MemoryTransportSolution {
        shape,
        potential_v: expand_profile(&fields.potential_v, shape, path_axis),
        electric_field_v_m: expand_profile(
            &fields
                .electric_field_v_m
                .iter()
                .map(|v| v.abs())
                .collect::<Vec<_>>(),
            shape,
            path_axis,
        ),
        vacancy_concentration_cm3: expand_profile(
            &concentration
                .iter()
                .map(|value| value / 1e6)
                .collect::<Vec<_>>(),
            shape,
            path_axis,
        ),
        hopping_current_density_a_m2: expand_profile(
            &fields.current_density_a_m2,
            shape,
            path_axis,
        ),
        conductivity_s_m: expand_profile(&fields.conductivity_s_m, shape, path_axis),
        vacancy_flux_m2_s: expand_profile(
            &(0..path_nodes)
                .map(|i| 0.5 * (flux[i] + flux[i + 1]))
                .collect::<Vec<_>>(),
            shape,
            path_axis,
        ),
        metrics,
        backend: "CPU finite-volume vacancy drift-diffusion + field-assisted hopping".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hopping_current_increases_with_voltage_and_maps_to_3d_fields() {
        let params = MemoryDeviceParameters::default();
        let low = solve_memory_transport_cpu(
            &params,
            &MemoryTransportConfig {
                applied_voltage_v: 0.1,
                duration_s: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let high = solve_memory_transport_cpu(
            &params,
            &MemoryTransportConfig {
                applied_voltage_v: 0.5,
                duration_s: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(high.shape, [13, 5, 13]);
        assert!(high.metrics["HOPPING_CURRENT_A"].abs() > low.metrics["HOPPING_CURRENT_A"].abs());
        assert!(high
            .electric_field_v_m
            .iter()
            .all(|value| value.is_finite()));
        assert!(high
            .vacancy_concentration_cm3
            .iter()
            .all(|value| *value > 0.0));
    }

    #[test]
    fn vacancy_migration_conserves_mass_and_responds_to_field() {
        let params = MemoryDeviceParameters::default();
        let result = solve_memory_transport_cpu(
            &params,
            &MemoryTransportConfig {
                applied_voltage_v: 0.8,
                duration_s: 1e-3,
                time_steps: 20,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(result.metrics["MAX_VACANCY_FLUX_M2_S"] > 0.0);
        assert!(result.metrics["MAX_ELECTRIC_FIELD_V_M"] > 0.0);
        assert!(
            result.metrics["VACANCY_MASS_RELATIVE_CHANGE"].abs() < 1e-10,
            "relative mass change: {}",
            result.metrics["VACANCY_MASS_RELATIVE_CHANGE"]
        );
    }

    #[test]
    fn memtransistor_migrates_vacancies_along_channel() {
        let mut params = MemoryDeviceParameters::default();
        params.device_type = MemoryDeviceType::Memtransistor;
        let result = solve_memory_transport_cpu(
            &params,
            &MemoryTransportConfig {
                applied_voltage_v: 0.2,
                gate_voltage_v: 1.0,
                duration_s: 1e-2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.shape, [13, 5, 13]);
        assert!(result
            .vacancy_flux_m2_s
            .iter()
            .any(|value| value.abs() > 0.0));
    }

    #[test]
    fn gpu_solver_matches_reference_and_returns_gpu_backend_when_available() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let params = MemoryDeviceParameters::default();
        let config = MemoryTransportConfig {
            grid_shape: [5, 3, 5],
            duration_s: 0.0,
            ..Default::default()
        };
        let gpu = solve_memory_transport(&params, &config).unwrap();
        let reference = solve_memory_transport_cpu(&params, &config).unwrap();
        assert!(gpu.backend.starts_with("GPU wgpu"));
        assert_eq!(gpu.shape, reference.shape);
        for (gpu_value, cpu_value) in gpu
            .hopping_current_density_a_m2
            .iter()
            .zip(&reference.hopping_current_density_a_m2)
        {
            let relative_error = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0);
            assert!(relative_error < 2e-4);
        }

        let migration_config = MemoryTransportConfig {
            grid_shape: [5, 3, 5],
            duration_s: 1e-3,
            time_steps: 4,
            ..Default::default()
        };
        let gpu_migration = solve_memory_transport(&params, &migration_config).unwrap();
        let cpu_migration = solve_memory_transport_cpu(&params, &migration_config).unwrap();
        assert!(gpu_migration.metrics["MAX_VACANCY_FLUX_M2_S"] > 0.0);
        assert!(gpu_migration.metrics["VACANCY_MASS_RELATIVE_CHANGE"].abs() < 2e-6);
        for (gpu_value, cpu_value) in gpu_migration
            .vacancy_concentration_cm3
            .iter()
            .zip(&cpu_migration.vacancy_concentration_cm3)
        {
            let relative_error = (gpu_value - cpu_value).abs() / cpu_value.abs().max(1.0);
            assert!(relative_error < 2e-5);
        }
    }
}
