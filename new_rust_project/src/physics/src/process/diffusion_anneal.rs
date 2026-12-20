const KB_EV_K: f64 = 8.617_333_262_145e-5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalPoint {
    pub time_s: f64,
    pub temperature_k: f64,
}

#[derive(Debug, Clone)]
pub struct AnnealSchedule {
    pub points: Vec<ThermalPoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnnealState {
    pub dopant_cm3: Vec<f64>,
    pub interstitial_cm3: Vec<f64>,
    pub vacancy_cm3: Vec<f64>,
    pub cluster_311_cm3: Vec<f64>,
    pub grain_boundary_dopant_cm3: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct AnnealParameters {
    pub dx_m: f64,
    pub time_steps: usize,
    pub dopant_diffusion_prefactor_m2_s: f64,
    pub dopant_activation_ev: f64,
    pub interstitial_diffusion_prefactor_m2_s: f64,
    pub interstitial_activation_ev: f64,
    pub vacancy_diffusion_prefactor_m2_s: f64,
    pub vacancy_activation_ev: f64,
    pub ted_enhancement: f64,
    pub interstitial_reference_cm3: f64,
    pub recombination_prefactor_cm3_s: f64,
    pub recombination_activation_ev: f64,
    pub cluster_prefactor_cm3_s: f64,
    pub cluster_activation_ev: f64,
    pub cluster_dissociation_rate_s: f64,
    pub segregation_rate_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnnealResult {
    pub final_state: AnnealState,
    pub sampled_temperatures_k: Vec<f64>,
    pub total_dopant_atoms_per_m2: f64,
    pub total_point_defects_per_m2: f64,
}

impl AnnealSchedule {
    pub fn validate(&self) -> Result<(), String> {
        if self.points.len() < 2
            || self.points.iter().any(|point| {
                !point.time_s.is_finite()
                    || point.time_s < 0.0
                    || !point.temperature_k.is_finite()
                    || point.temperature_k <= 0.0
            })
            || self
                .points
                .windows(2)
                .any(|pair| pair[0].time_s >= pair[1].time_s)
            || self.points[0].time_s != 0.0
        {
            return Err("Температурный профиль должен начинаться с t=0 и расти по времени".into());
        }
        Ok(())
    }

    pub fn temperature_at(&self, time_s: f64) -> f64 {
        let last = self.points[self.points.len() - 1];
        if time_s >= last.time_s {
            return last.temperature_k;
        }
        let upper = self.points.partition_point(|point| point.time_s < time_s);
        let left = self.points[upper.saturating_sub(1)];
        let right = self.points[upper];
        let fraction = (time_s - left.time_s) / (right.time_s - left.time_s);
        left.temperature_k + fraction * (right.temperature_k - left.temperature_k)
    }
}

pub fn simulate_anneal(
    initial: &AnnealState,
    grain_boundary_mask: &[bool],
    schedule: &AnnealSchedule,
    parameters: AnnealParameters,
) -> Result<AnnealResult, String> {
    simulate_anneal_with_backend(initial, grain_boundary_mask, schedule, parameters, None)
}

pub fn simulate_anneal_gpu(
    initial: &AnnealState,
    grain_boundary_mask: &[bool],
    schedule: &AnnealSchedule,
    parameters: AnnealParameters,
) -> Result<AnnealResult, String> {
    let gpu = crate::gpu::GpuRuntime::global()
        .ok_or_else(|| "GPU недоступен для уравнений отжига".to_string())?;
    simulate_anneal_with_backend(initial, grain_boundary_mask, schedule, parameters, Some(gpu))
}

fn simulate_anneal_with_backend(
    initial: &AnnealState,
    grain_boundary_mask: &[bool],
    schedule: &AnnealSchedule,
    parameters: AnnealParameters,
    gpu: Option<&crate::gpu::GpuRuntime>,
) -> Result<AnnealResult, String> {
    schedule.validate()?;
    validate_parameters(parameters)?;
    let cells = initial.dopant_cm3.len();
    if cells < 2
        || grain_boundary_mask.len() != cells
        || [
            &initial.interstitial_cm3,
            &initial.vacancy_cm3,
            &initial.cluster_311_cm3,
            &initial.grain_boundary_dopant_cm3,
        ]
        .iter()
        .any(|field| field.len() != cells)
        || initial
            .dopant_cm3
            .iter()
            .chain(&initial.interstitial_cm3)
            .chain(&initial.vacancy_cm3)
            .chain(&initial.cluster_311_cm3)
            .chain(&initial.grain_boundary_dopant_cm3)
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err("Поля отжига должны быть конечными и иметь общую длину >= 2".into());
    }
    let duration = schedule.points.last().unwrap().time_s;
    let dt = duration / parameters.time_steps as f64;
    let mut state = initial.clone();
    let mut sampled_temperatures_k = Vec::with_capacity(parameters.time_steps);
    for step in 0..parameters.time_steps {
        let time = (step as f64 + 0.5) * dt;
        let temperature = schedule.temperature_at(time);
        sampled_temperatures_k.push(temperature);
        let interstitial_ratio = state
            .interstitial_cm3
            .iter()
            .map(|value| value / (parameters.interstitial_reference_cm3 + value))
            .collect::<Vec<_>>();
        let dopant_diffusivity: Vec<f64> = interstitial_ratio
            .iter()
            .map(|ratio| {
                arrhenius(
                    parameters.dopant_diffusion_prefactor_m2_s,
                    parameters.dopant_activation_ev,
                    temperature,
                ) * (1.0 + parameters.ted_enhancement * ratio)
            })
            .collect();
        let interstitial_diffusivity = arrhenius(
            parameters.interstitial_diffusion_prefactor_m2_s,
            parameters.interstitial_activation_ev,
            temperature,
        );
        let vacancy_diffusivity = arrhenius(
            parameters.vacancy_diffusion_prefactor_m2_s,
            parameters.vacancy_activation_ev,
            temperature,
        );
        state.dopant_cm3 = diffuse_with_backend(
            &state.dopant_cm3,
            &dopant_diffusivity,
            parameters.dx_m,
            0.5 * dt,
            gpu,
        )?;
        state.interstitial_cm3 = diffuse_with_backend(
            &state.interstitial_cm3,
            &vec![interstitial_diffusivity; cells],
            parameters.dx_m,
            0.5 * dt,
            gpu,
        )?;
        state.vacancy_cm3 = diffuse_with_backend(
            &state.vacancy_cm3,
            &vec![vacancy_diffusivity; cells],
            parameters.dx_m,
            0.5 * dt,
            gpu,
        )?;
        apply_local_reactions(&mut state, grain_boundary_mask, temperature, dt, parameters);
        state.dopant_cm3 = diffuse_with_backend(
            &state.dopant_cm3,
            &dopant_diffusivity,
            parameters.dx_m,
            0.5 * dt,
            gpu,
        )?;
        state.interstitial_cm3 = diffuse_with_backend(
            &state.interstitial_cm3,
            &vec![interstitial_diffusivity; cells],
            parameters.dx_m,
            0.5 * dt,
            gpu,
        )?;
        state.vacancy_cm3 = diffuse_with_backend(
            &state.vacancy_cm3,
            &vec![vacancy_diffusivity; cells],
            parameters.dx_m,
            0.5 * dt,
            gpu,
        )?;
    }
    let scale = parameters.dx_m * 100.0;
    let total_dopant_atoms_per_m2 = state
        .dopant_cm3
        .iter()
        .zip(&state.grain_boundary_dopant_cm3)
        .map(|(bulk, boundary)| bulk + boundary)
        .sum::<f64>()
        * scale;
    let total_point_defects_per_m2 = state
        .interstitial_cm3
        .iter()
        .zip(&state.vacancy_cm3)
        .zip(&state.cluster_311_cm3)
        .map(|((interstitial, vacancy), cluster)| interstitial + vacancy + 2.0 * cluster)
        .sum::<f64>()
        * scale;
    Ok(AnnealResult {
        final_state: state,
        sampled_temperatures_k,
        total_dopant_atoms_per_m2,
        total_point_defects_per_m2,
    })
}

fn diffuse_with_backend(
    concentration: &[f64],
    diffusivity_m2_s: &[f64],
    dx_m: f64,
    dt_s: f64,
    gpu: Option<&crate::gpu::GpuRuntime>,
) -> Result<Vec<f64>, String> {
    match gpu {
        Some(gpu) => gpu.diffuse_implicit_f32(concentration, diffusivity_m2_s, dx_m, dt_s),
        None => diffuse_implicit(concentration, diffusivity_m2_s, dx_m, dt_s),
    }
}

fn validate_parameters(parameters: AnnealParameters) -> Result<(), String> {
    let nonnegative = [
        parameters.dopant_diffusion_prefactor_m2_s,
        parameters.dopant_activation_ev,
        parameters.interstitial_diffusion_prefactor_m2_s,
        parameters.interstitial_activation_ev,
        parameters.vacancy_diffusion_prefactor_m2_s,
        parameters.vacancy_activation_ev,
        parameters.ted_enhancement,
        parameters.recombination_prefactor_cm3_s,
        parameters.recombination_activation_ev,
        parameters.cluster_prefactor_cm3_s,
        parameters.cluster_activation_ev,
        parameters.cluster_dissociation_rate_s,
        parameters.segregation_rate_s,
    ];
    if !parameters.dx_m.is_finite()
        || parameters.dx_m <= 0.0
        || parameters.time_steps == 0
        || parameters.time_steps > 1_000_000
        || nonnegative
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        || !parameters.interstitial_reference_cm3.is_finite()
        || parameters.interstitial_reference_cm3 <= 0.0
    {
        return Err("Некорректные коэффициенты диффузии и реакций отжига".into());
    }
    Ok(())
}

fn arrhenius(prefactor: f64, activation_ev: f64, temperature_k: f64) -> f64 {
    prefactor * (-activation_ev / (KB_EV_K * temperature_k)).exp()
}

fn diffuse_implicit(
    concentration: &[f64],
    diffusivity_m2_s: &[f64],
    dx_m: f64,
    dt_s: f64,
) -> Result<Vec<f64>, String> {
    if concentration.len() != diffusivity_m2_s.len() || concentration.is_empty() || dt_s == 0.0 {
        return Err("Некорректный FVM-шаг диффузии".into());
    }
    let cells = concentration.len();
    let mut lower = vec![0.0; cells];
    let mut diagonal = vec![1.0; cells];
    let mut upper = vec![0.0; cells];
    for face in 0..cells - 1 {
        let diffusivity = 0.5 * (diffusivity_m2_s[face] + diffusivity_m2_s[face + 1]);
        let rate = diffusivity * dt_s / dx_m.powi(2);
        diagonal[face] += rate;
        diagonal[face + 1] += rate;
        upper[face] -= rate;
        lower[face + 1] -= rate;
    }
    solve_tridiagonal(&lower, &diagonal, &upper, concentration)
}

fn solve_tridiagonal(
    lower: &[f64],
    diagonal: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    let n = rhs.len();
    let c = upper.to_vec();
    let mut d = rhs.to_vec();
    let mut b = diagonal.to_vec();
    for row in 1..n {
        if b[row - 1].abs() <= f64::MIN_POSITIVE {
            return Err("Вырожденная матрица неявной диффузии".into());
        }
        let factor = lower[row] / b[row - 1];
        b[row] -= factor * c[row - 1];
        d[row] -= factor * d[row - 1];
    }
    if b[n - 1].abs() <= f64::MIN_POSITIVE {
        return Err("Вырожденная матрица неявной диффузии".into());
    }
    let mut solution = vec![0.0; n];
    solution[n - 1] = d[n - 1] / b[n - 1];
    for row in (0..n - 1).rev() {
        solution[row] = (d[row] - c[row] * solution[row + 1]) / b[row];
    }
    if solution
        .iter()
        .any(|value| !value.is_finite() || *value < -1e-10)
    {
        return Err("Неявный FVM-решатель вернул отрицательную концентрацию".into());
    }
    Ok(solution.into_iter().map(|value| value.max(0.0)).collect())
}

fn apply_local_reactions(
    state: &mut AnnealState,
    grain_boundary_mask: &[bool],
    temperature_k: f64,
    dt_s: f64,
    parameters: AnnealParameters,
) {
    let recombination = arrhenius(
        parameters.recombination_prefactor_cm3_s,
        parameters.recombination_activation_ev,
        temperature_k,
    );
    let clustering = arrhenius(
        parameters.cluster_prefactor_cm3_s,
        parameters.cluster_activation_ev,
        temperature_k,
    );
    for cell in 0..state.dopant_cm3.len() {
        let i0 = state.interstitial_cm3[cell];
        let v0 = state.vacancy_cm3[cell];
        let max_extent = i0.min(v0);
        let extent = solve_extent(max_extent, |value| {
            value - dt_s * recombination * (i0 - value) * (v0 - value)
        });
        state.interstitial_cm3[cell] = (i0 - extent).max(0.0);
        state.vacancy_cm3[cell] = (v0 - extent).max(0.0);

        let i0 = state.interstitial_cm3[cell];
        let max_cluster_extent = 0.5 * i0;
        let cluster_extent = solve_extent(max_cluster_extent, |value| {
            value - dt_s * clustering * (i0 - 2.0 * value).powi(2)
        });
        state.interstitial_cm3[cell] = (i0 - 2.0 * cluster_extent).max(0.0);
        state.cluster_311_cm3[cell] += cluster_extent;
        let dissolved = state.cluster_311_cm3[cell]
            * (1.0 - (-parameters.cluster_dissociation_rate_s * dt_s).exp());
        state.cluster_311_cm3[cell] -= dissolved;
        state.interstitial_cm3[cell] += 2.0 * dissolved;

        if grain_boundary_mask[cell] {
            let segregated =
                state.dopant_cm3[cell] * (1.0 - (-parameters.segregation_rate_s * dt_s).exp());
            state.dopant_cm3[cell] -= segregated;
            state.grain_boundary_dopant_cm3[cell] += segregated;
        }
    }
}

fn solve_extent<F>(maximum: f64, residual: F) -> f64
where
    F: Fn(f64) -> f64,
{
    if maximum <= 0.0 {
        return 0.0;
    }
    let mut low = 0.0;
    let mut high = maximum;
    for _ in 0..64 {
        let middle = 0.5 * (low + high);
        if residual(middle) > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    0.5 * (low + high)
}

#[derive(Debug, Clone, PartialEq)]
pub struct KineticMonteCarloResult {
    pub vacancy_sites: Vec<bool>,
    pub elapsed_s: f64,
    pub hop_events: usize,
}

pub fn run_lattice_kmc(
    initial_vacancy_sites: &[bool],
    duration_s: f64,
    attempt_frequency_hz: f64,
    migration_energy_ev: f64,
    temperature_k: f64,
    seed: u64,
) -> Result<KineticMonteCarloResult, String> {
    if initial_vacancy_sites.len() < 2
        || initial_vacancy_sites.len() > 1_000_000
        || !duration_s.is_finite()
        || duration_s < 0.0
        || !attempt_frequency_hz.is_finite()
        || attempt_frequency_hz <= 0.0
        || !migration_energy_ev.is_finite()
        || migration_energy_ev < 0.0
        || !temperature_k.is_finite()
        || temperature_k <= 0.0
    {
        return Err("Некорректные параметры lattice kinetic Monte Carlo".into());
    }
    let rate = attempt_frequency_hz * (-migration_energy_ev / (KB_EV_K * temperature_k)).exp();
    if !rate.is_finite() {
        return Err("Частота событий kMC переполнена".into());
    }
    let mut vacancies = initial_vacancy_sites.to_vec();
    let mut rng = KmcRng(seed);
    let mut elapsed = 0.0;
    let mut events = 0usize;
    while elapsed < duration_s {
        let available: Vec<(usize, usize)> = (0..vacancies.len())
            .flat_map(|site| {
                let mut candidates = Vec::with_capacity(2);
                if site > 0 && vacancies[site] && !vacancies[site - 1] {
                    candidates.push((site, site - 1));
                }
                if site + 1 < vacancies.len() && vacancies[site] && !vacancies[site + 1] {
                    candidates.push((site, site + 1));
                }
                candidates
            })
            .collect();
        if available.is_empty() || rate == 0.0 {
            break;
        }
        let total_rate = rate * available.len() as f64;
        if !total_rate.is_finite() {
            return Err("Суммарная частота событий kMC переполнена".into());
        }
        elapsed += -rng.uniform().ln() / total_rate;
        if elapsed > duration_s {
            break;
        }
        let event = (rng.uniform() * available.len() as f64) as usize;
        let (from, to) = available[event.min(available.len() - 1)];
        vacancies[from] = false;
        vacancies[to] = true;
        events += 1;
        if events >= 10_000_000 {
            return Err("Превышен лимит событий lattice kMC".into());
        }
    }
    Ok(KineticMonteCarloResult {
        vacancy_sites: vacancies,
        elapsed_s: elapsed.min(duration_s),
        hop_events: events,
    })
}

struct KmcRng(u64);

impl KmcRng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let mantissa = (value ^ (value >> 31)) >> 11;
        (mantissa as f64 + 0.5) / ((1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn implicit_diffusion_conserves_dopant_and_grain_boundary_segretation() {
        let initial = AnnealState {
            dopant_cm3: vec![1e18, 0.0, 0.0, 0.0],
            interstitial_cm3: vec![0.0; 4],
            vacancy_cm3: vec![0.0; 4],
            cluster_311_cm3: vec![0.0; 4],
            grain_boundary_dopant_cm3: vec![0.0; 4],
        };
        let result = simulate_anneal(
            &initial,
            &[false, true, false, false],
            &AnnealSchedule {
                points: vec![
                    ThermalPoint {
                        time_s: 0.0,
                        temperature_k: 800.0,
                    },
                    ThermalPoint {
                        time_s: 1.0,
                        temperature_k: 1100.0,
                    },
                ],
            },
            AnnealParameters {
                dx_m: 1e-9,
                time_steps: 20,
                dopant_diffusion_prefactor_m2_s: 1e-14,
                dopant_activation_ev: 3.0,
                interstitial_diffusion_prefactor_m2_s: 0.0,
                interstitial_activation_ev: 0.0,
                vacancy_diffusion_prefactor_m2_s: 0.0,
                vacancy_activation_ev: 0.0,
                ted_enhancement: 0.0,
                interstitial_reference_cm3: 1e18,
                recombination_prefactor_cm3_s: 0.0,
                recombination_activation_ev: 0.0,
                cluster_prefactor_cm3_s: 0.0,
                cluster_activation_ev: 0.0,
                cluster_dissociation_rate_s: 0.0,
                segregation_rate_s: 0.2,
            },
        )
        .unwrap();
        assert!((result.total_dopant_atoms_per_m2 - 1e18 * 1e-7).abs() / (1e18 * 1e-7) < 1e-10);
        assert!(result.final_state.grain_boundary_dopant_cm3[1] > 0.0);
    }

    #[test]
    fn gpu_anneal_uses_conservative_implicit_diffusion() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let initial = AnnealState {
            dopant_cm3: vec![1e18, 0.0, 0.0, 0.0],
            interstitial_cm3: vec![0.0; 4],
            vacancy_cm3: vec![0.0; 4],
            cluster_311_cm3: vec![0.0; 4],
            grain_boundary_dopant_cm3: vec![0.0; 4],
        };
        let result = simulate_anneal_gpu(
            &initial,
            &[false; 4],
            &AnnealSchedule {
                points: vec![
                    ThermalPoint {
                        time_s: 0.0,
                        temperature_k: 1000.0,
                    },
                    ThermalPoint {
                        time_s: 0.1,
                        temperature_k: 1000.0,
                    },
                ],
            },
            AnnealParameters {
                dx_m: 1e-9,
                time_steps: 1,
                dopant_diffusion_prefactor_m2_s: 1e-14,
                dopant_activation_ev: 3.0,
                interstitial_diffusion_prefactor_m2_s: 0.0,
                interstitial_activation_ev: 0.0,
                vacancy_diffusion_prefactor_m2_s: 0.0,
                vacancy_activation_ev: 0.0,
                ted_enhancement: 0.0,
                interstitial_reference_cm3: 1e18,
                recombination_prefactor_cm3_s: 0.0,
                recombination_activation_ev: 0.0,
                cluster_prefactor_cm3_s: 0.0,
                cluster_activation_ev: 0.0,
                cluster_dissociation_rate_s: 0.0,
                segregation_rate_s: 0.0,
            },
        )
        .unwrap();
        let initial_total = initial.dopant_cm3.iter().sum::<f64>();
        let final_total = result.final_state.dopant_cm3.iter().sum::<f64>();
        assert!((initial_total - final_total).abs() / initial_total < 1e-6);
        assert!(result.final_state.dopant_cm3[1] > 0.0);
    }

    #[test]
    fn lattice_kmc_conserves_vacancy_count_and_is_reproducible() {
        let initial = [false, true, false, false, true];
        let first = run_lattice_kmc(&initial, 1e-9, 1e12, 0.1, 900.0, 77).unwrap();
        let second = run_lattice_kmc(&initial, 1e-9, 1e12, 0.1, 900.0, 77).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.vacancy_sites.iter().filter(|site| **site).count(), 2);
    }
}
