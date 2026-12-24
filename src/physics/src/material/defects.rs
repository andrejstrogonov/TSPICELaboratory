//! Расчёт дефектов кристаллической структуры и выхода годных.
//!
//! Модель включает:
//! - равновесные точечные дефекты (вакансии, междоузельные атомы, пары Френкеля);
//! - диффузионную длину примеси/дефектов за термический бюджет;
//! - плотность дислокаций от рассогласования решётки и механического стресса;
//! - вероятность дефектов упаковки;
//! - классические модели выхода годных (Пуассон, Мёрфи, Seeds, отрицательный
//!   биномиальный закон) и killer-defect-limited yield;
//! - пространственную карту плотности дефектов (GPU wgpu f32 / CPU).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::gpu::{DieGridParams, GpuRuntime};
use crate::lattice::LatticeSnapshot;
use tspice_domain::domain::{DeviceKind, DomainError};
use tspice_domain::geometry::geometry_for_kind;

pub const KB_EV_PER_K: f64 = 8.617_333_262e-5;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DefectParams {
    pub material: String,
    pub lattice_constant_nm: f64,
    pub basis_atoms: f64,
    pub process_temperature_k: f64,
    pub operating_temperature_k: f64,
    pub vacancy_formation_ev: f64,
    pub interstitial_formation_ev: f64,
    pub diffusion_d0_cm2_s: f64,
    pub diffusion_ea_ev: f64,
    pub thermal_budget_min: f64,
    pub lattice_mismatch_pct: f64,
    pub stress_mpa: f64,
    pub process_defect_density_cm2: f64,
    pub killer_fraction: f64,
    pub die_area_cm2: f64,
    pub clustering_alpha: f64,
    pub min_feature_nm: f64,
}

impl Default for DefectParams {
    fn default() -> Self {
        Self {
            material: "Si".into(),
            lattice_constant_nm: 0.5431,
            basis_atoms: 4.0,
            process_temperature_k: 1273.15,
            operating_temperature_k: 300.0,
            vacancy_formation_ev: 2.6,
            interstitial_formation_ev: 3.5,
            diffusion_d0_cm2_s: 1.0,
            diffusion_ea_ev: 3.0,
            thermal_budget_min: 60.0,
            lattice_mismatch_pct: 0.2,
            stress_mpa: 120.0,
            process_defect_density_cm2: 0.08,
            killer_fraction: 0.35,
            die_area_cm2: 0.25,
            clustering_alpha: 2.0,
            min_feature_nm: 20.0,
        }
    }
}

impl DefectParams {
    pub fn for_device_kind(kind: DeviceKind) -> Self {
        let geometry = geometry_for_kind(kind);
        let mut params = Self::default();
        params.material = geometry.lattice.material.clone();
        params.lattice_constant_nm = geometry.lattice.a_nm();
        params.basis_atoms = geometry.lattice.basis.len().max(1) as f64;
        if let Some(l) = geometry.parameters.get("channel_length_nm") {
            params.min_feature_nm = *l;
            params.die_area_cm2 = (*l / 1e7) * (*l / 1e7) * 4.0;
        }
        if kind == DeviceKind::Hemt {
            // Гетероэпитаксия GaN/SiC — повышенная плотность дислокаций.
            params.lattice_mismatch_pct = 3.5;
        }
        if kind == DeviceKind::Memristor || kind == DeviceKind::Memtransistor {
            params.vacancy_formation_ev = 1.8;
        }
        if kind == DeviceKind::Tfet {
            params.lattice_mismatch_pct = 1.2;
        }
        params
    }

    pub fn validate(&self) -> Result<(), DomainError> {
        if self.process_temperature_k <= 0.0 || self.operating_temperature_k <= 0.0 {
            return Err(DomainError::Validation(
                "defects: температура должна быть > 0 K".into(),
            ));
        }
        if self.lattice_constant_nm <= 0.0 || self.basis_atoms <= 0.0 {
            return Err(DomainError::Validation(
                "defects: некорректная кристаллическая решётка".into(),
            ));
        }
        if self.vacancy_formation_ev <= 0.0 || self.interstitial_formation_ev <= 0.0 {
            return Err(DomainError::Validation(
                "defects: энергии образования дефектов должны быть > 0".into(),
            ));
        }
        if self.die_area_cm2 <= 0.0 || self.thermal_budget_min < 0.0 {
            return Err(DomainError::Validation(
                "defects: некорректная площадь кристалла или термический бюджет".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DefectReport {
    pub material: String,
    pub process_temperature_k: f64,
    pub operating_temperature_k: f64,
    pub lattice_sites_cm3: f64,
    pub vacancy_conc_process_cm3: f64,
    pub interstitial_conc_process_cm3: f64,
    pub frenkel_pairs_process_cm3: f64,
    pub vacancy_conc_operating_cm3: f64,
    pub diffusion_length_nm: f64,
    pub dislocation_density_cm2: f64,
    pub stacking_fault_probability: f64,
    pub critical_defect_size_nm: f64,
    pub killer_defect_density_cm2: f64,
    pub yield_poisson: f64,
    pub yield_murphy: f64,
    pub yield_seeds: f64,
    pub yield_negative_binomial: f64,
    pub yield_defect_limited: f64,
    pub dominant_mechanism: String,
    pub backend: String,
}

impl DefectReport {
    pub fn to_json(&self) -> Value {
        json!({
            "material": self.material,
            "process_temperature_k": self.process_temperature_k,
            "operating_temperature_k": self.operating_temperature_k,
            "lattice_sites_cm3": self.lattice_sites_cm3,
            "vacancy_conc_process_cm3": self.vacancy_conc_process_cm3,
            "interstitial_conc_process_cm3": self.interstitial_conc_process_cm3,
            "frenkel_pairs_process_cm3": self.frenkel_pairs_process_cm3,
            "vacancy_conc_operating_cm3": self.vacancy_conc_operating_cm3,
            "diffusion_length_nm": self.diffusion_length_nm,
            "dislocation_density_cm2": self.dislocation_density_cm2,
            "stacking_fault_probability": self.stacking_fault_probability,
            "critical_defect_size_nm": self.critical_defect_size_nm,
            "killer_defect_density_cm2": self.killer_defect_density_cm2,
            "yield_poisson": self.yield_poisson,
            "yield_murphy": self.yield_murphy,
            "yield_seeds": self.yield_seeds,
            "yield_negative_binomial": self.yield_negative_binomial,
            "yield_defect_limited": self.yield_defect_limited,
            "dominant_mechanism": self.dominant_mechanism,
            "backend": self.backend,
        })
    }
}

fn sites_per_cm3(params: &DefectParams) -> f64 {
    let a_cm = params.lattice_constant_nm * 1e-7;
    params.basis_atoms / a_cm.powi(3)
}

fn arrhenius(prefactor: f64, ea_ev: f64, temperature_k: f64) -> f64 {
    prefactor * (-ea_ev / (KB_EV_PER_K * temperature_k)).exp()
}

/// Модели выхода годных для площади A и плотности дефектов D.
pub fn yield_models(area_cm2: f64, defect_density_cm2: f64, alpha: f64) -> (f64, f64, f64, f64) {
    let ad = (area_cm2 * defect_density_cm2).max(0.0);
    let poisson = (-ad).exp();
    let murphy = if ad < 1e-9 {
        1.0
    } else {
        ((1.0 - (-ad).exp()) / ad).powi(2)
    };
    let seeds = 1.0 / (1.0 + ad);
    let alpha = alpha.max(1e-6);
    let negative_binomial = (1.0 + ad / alpha).powf(-alpha);
    (poisson, murphy, seeds, negative_binomial)
}

/// Рассчитать отчёт по дефектам.
pub fn calculate_defects(params: &DefectParams) -> Result<DefectReport, DomainError> {
    params.validate()?;
    let n_sites = sites_per_cm3(params);
    let t_process = params.process_temperature_k;
    let t_op = params.operating_temperature_k;

    let vacancy_process =
        n_sites * (-params.vacancy_formation_ev / (KB_EV_PER_K * t_process)).exp();
    let interstitial_process =
        n_sites * (-params.interstitial_formation_ev / (KB_EV_PER_K * t_process)).exp();
    let frenkel_process = n_sites
        * (-(params.vacancy_formation_ev + params.interstitial_formation_ev)
            / (2.0 * KB_EV_PER_K * t_process))
            .exp();
    let vacancy_operating = n_sites * (-params.vacancy_formation_ev / (KB_EV_PER_K * t_op)).exp();

    let diffusion_time_s = params.thermal_budget_min * 60.0;
    let diffusivity = arrhenius(params.diffusion_d0_cm2_s, params.diffusion_ea_ev, t_process);
    let diffusion_length_cm = 2.0 * (diffusivity * diffusion_time_s).sqrt();
    let diffusion_length_nm = diffusion_length_cm * 1e7;

    let a_cm = params.lattice_constant_nm * 1e-7;
    let mismatch = (params.lattice_mismatch_pct / 100.0).max(0.0);
    let rho_mismatch = 0.1 * mismatch * mismatch / (a_cm * a_cm);
    let stress_term = 1.0e6 * (params.stress_mpa.max(0.0) / 100.0).powi(2);
    let dislocation_density = rho_mismatch + stress_term;
    let stacking_fault_probability = (1.0 - (-dislocation_density * 1e-11).exp()).clamp(0.0, 1.0);

    let critical_defect_size_nm = (params.min_feature_nm / 3.0).max(1.0);
    let killer_density =
        params.process_defect_density_cm2.max(0.0) * params.killer_fraction.clamp(0.0, 1.0);
    let (yield_poisson, yield_murphy, yield_seeds, yield_negative_binomial) = yield_models(
        params.die_area_cm2,
        params.process_defect_density_cm2.max(0.0),
        params.clustering_alpha,
    );
    let yield_defect_limited = (-(params.die_area_cm2 * killer_density))
        .exp()
        .clamp(0.0, 1.0);

    let dominant = if dislocation_density > 1.0e8 {
        "dislocations (mismatch/stress)"
    } else if frenkel_process > 1.0e16 {
        "point defects (vacancy/interstitial)"
    } else if yield_negative_binomial < 0.5 {
        "random defect density"
    } else {
        "low defect regime"
    };

    Ok(DefectReport {
        material: params.material.clone(),
        process_temperature_k: t_process,
        operating_temperature_k: t_op,
        lattice_sites_cm3: n_sites,
        vacancy_conc_process_cm3: vacancy_process,
        interstitial_conc_process_cm3: interstitial_process,
        frenkel_pairs_process_cm3: frenkel_process,
        vacancy_conc_operating_cm3: vacancy_operating,
        diffusion_length_nm,
        dislocation_density_cm2: dislocation_density,
        stacking_fault_probability,
        critical_defect_size_nm,
        killer_defect_density_cm2: killer_density,
        yield_poisson,
        yield_murphy,
        yield_seeds,
        yield_negative_binomial,
        yield_defect_limited,
        dominant_mechanism: dominant.to_string(),
        backend: "CPU analytic".to_string(),
    })
}

/// CPU-эталон ядра плотности дефектов (совпадает с WGSL-ядром `defect-density-grid`).
pub fn cpu_density_grid(
    defects: &[[f32; 2]],
    strength: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let sigma = sigma.max(1e-4);
    let inv2 = 0.5 / (sigma * sigma);
    let mut out = vec![0.0f32; width * height];
    for gy in 0..height {
        for gx in 0..width {
            let x = (gx as f32 + 0.5) / width as f32;
            let y = (gy as f32 + 0.5) / height as f32;
            let mut sum = 0.0f32;
            for (i, d) in defects.iter().enumerate() {
                let dx = x - d[0];
                let dy = y - d[1];
                let s = strength.get(i).copied().unwrap_or(1.0);
                sum += s * (-(dx * dx + dy * dy) * inv2).exp();
            }
            out[gy * width + gx] = sum;
        }
    }
    out
}

/// Карта плотности дефектов: GPU-ядро при наличии адаптера, иначе CPU.
pub fn defect_density_grid(
    defects: &[[f32; 2]],
    strength: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
) -> (Vec<f32>, String) {
    if let Some(gpu) = GpuRuntime::global() {
        let grid = gpu.defect_density_grid_f32(defects, strength, width, height, sigma);
        (grid, format!("GPU wgpu ({})", gpu.info().name))
    } else {
        (
            cpu_density_grid(defects, strength, width, height, sigma),
            "CPU".to_string(),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DefectMap {
    pub width: usize,
    pub height: usize,
    pub sigma: f32,
    pub defect_count: usize,
    pub cluster_count: usize,
    pub points: Vec<[f32; 3]>,
    pub density: Vec<f32>,
    pub max_density: f32,
    pub mean_density: f32,
    pub hot_spots: usize,
    pub backend: String,
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn lcg_unit(state: &mut u64) -> f32 {
    ((lcg_next(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Синтетическое облако дефектов с кластеризацией (для карты и UI).
pub fn synthesize_defect_points(
    defect_count: usize,
    cluster_count: usize,
    clustering: f32,
    seed: u64,
) -> (Vec<[f32; 2]>, Vec<f32>) {
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let clusters = cluster_count.max(1).min(64);
    let centers: Vec<[f32; 2]> = (0..clusters)
        .map(|_| {
            [
                0.05 + 0.9 * lcg_unit(&mut rng),
                0.05 + 0.9 * lcg_unit(&mut rng),
            ]
        })
        .collect();
    let mut points = Vec::with_capacity(defect_count);
    let mut strengths = Vec::with_capacity(defect_count);
    for _ in 0..defect_count {
        let clustered = lcg_unit(&mut rng) < clustering.clamp(0.0, 1.0);
        let p = if clustered {
            let c = centers[(lcg_next(&mut rng) as usize) % clusters];
            let angle = lcg_unit(&mut rng) * std::f32::consts::TAU;
            let radius = 0.08 * lcg_unit(&mut rng).sqrt();
            [
                (c[0] + radius * angle.cos()).clamp(0.0, 1.0),
                (c[1] + radius * angle.sin()).clamp(0.0, 1.0),
            ]
        } else {
            [lcg_unit(&mut rng), lcg_unit(&mut rng)]
        };
        points.push(p);
        // Логнормальный разброс силы дефекта: единичные killer-дефекты.
        let base = 0.2 + 1.8 * lcg_unit(&mut rng);
        strengths.push(base);
    }
    (points, strengths)
}

pub fn compute_defect_map(
    defect_count: usize,
    cluster_count: usize,
    clustering: f32,
    width: usize,
    height: usize,
    sigma: f32,
    seed: u64,
) -> DefectMap {
    let (points, strengths) =
        synthesize_defect_points(defect_count, cluster_count, clustering, seed);
    let (density, backend) = defect_density_grid(&points, &strengths, width, height, sigma);
    let max_density = density.iter().cloned().fold(0.0f32, f32::max);
    let mean_density = if density.is_empty() {
        0.0
    } else {
        density.iter().sum::<f32>() / density.len() as f32
    };
    let threshold = (mean_density * 1.8).max(1e-6);
    let hot_spots = density.iter().filter(|&&v| v > threshold).count();
    let points3 = points
        .into_iter()
        .zip(strengths.into_iter())
        .map(|(p, s)| [p[0], p[1], s])
        .collect();
    DefectMap {
        width,
        height,
        sigma,
        defect_count,
        cluster_count,
        points: points3,
        density,
        max_density,
        mean_density,
        hot_spots,
        backend,
    }
}

/// Карта дефектов, построенная по дефектам снимка кристаллической решётки.
pub fn defect_map_from_lattice(
    snapshot: &LatticeSnapshot,
    width: usize,
    height: usize,
    sigma: f32,
) -> DefectMap {
    let extent_x = snapshot
        .coords_nm
        .iter()
        .map(|p| p[0])
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let extent_y = snapshot
        .coords_nm
        .iter()
        .map(|p| p[1])
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let mut points = Vec::with_capacity(snapshot.defects.len());
    let mut strengths = Vec::with_capacity(snapshot.defects.len());
    for d in &snapshot.defects {
        points.push([
            (d.x_nm as f32 / extent_x).clamp(0.0, 1.0),
            (d.y_nm as f32 / extent_y).clamp(0.0, 1.0),
        ]);
        strengths.push(d.strength.abs().max(0.05));
    }
    let (density, backend) = defect_density_grid(&points, &strengths, width, height, sigma);
    let max_density = density.iter().cloned().fold(0.0f32, f32::max);
    let mean_density = if density.is_empty() {
        0.0
    } else {
        density.iter().sum::<f32>() / density.len() as f32
    };
    let threshold = (mean_density * 1.8).max(1e-6);
    let hot_spots = density.iter().filter(|&&v| v > threshold).count();
    let points3: Vec<[f32; 3]> = points
        .into_iter()
        .zip(strengths.into_iter())
        .map(|(p, s)| [p[0], p[1], s])
        .collect();
    DefectMap {
        width,
        height,
        sigma,
        defect_count: points3.len(),
        cluster_count: 0,
        points: points3,
        density,
        max_density,
        mean_density,
        hot_spots,
        backend,
    }
}

/// Классифицировать дефекты по кристаллам пластины на GPU (или CPU при его отсутствии).
/// Возвращает флаги поражённых ячеек сетки n_cols × n_rows (row-major).
pub fn classify_defects_for_wafer(
    defects: &[[f32; 2]],
    n_cols: u32,
    n_rows: u32,
    die_w: f32,
    die_h: f32,
    grid_w: f32,
    grid_h: f32,
) -> (Vec<u32>, String) {
    if let Some(gpu) = GpuRuntime::global() {
        let flags = gpu.classify_defects_grid(
            defects,
            DieGridParams {
                n_cols,
                n_rows,
                die_w,
                die_h,
                grid_w,
                grid_h,
            },
        );
        (flags, format!("GPU wgpu ({})", gpu.info().name))
    } else {
        let mut flags = vec![0u32; (n_cols as usize) * (n_rows as usize)];
        for d in defects {
            let col_f = (d[0] + grid_w * 0.5) / die_w.max(1e-6);
            let row_f = (d[1] + grid_h * 0.5) / die_h.max(1e-6);
            if col_f >= 0.0 && row_f >= 0.0 {
                let col = col_f as u32;
                let row = row_f as u32;
                if col < n_cols && row < n_rows {
                    flags[(row * n_cols + col) as usize] = 1;
                }
            }
        }
        (flags, "CPU".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vacancy_concentration_increases_with_temperature() {
        let low = DefectParams {
            process_temperature_k: 900.0,
            ..Default::default()
        };
        let high = DefectParams {
            process_temperature_k: 1400.0,
            ..Default::default()
        };
        let rl = calculate_defects(&low).unwrap();
        let rh = calculate_defects(&high).unwrap();
        assert!(rh.vacancy_conc_process_cm3 > rl.vacancy_conc_process_cm3 * 10.0);
        assert!(rh.frenkel_pairs_process_cm3 > rl.frenkel_pairs_process_cm3 * 10.0);
    }

    #[test]
    fn formation_energy_reduces_defect_concentration() {
        let base = calculate_defects(&DefectParams::default()).unwrap();
        let harder = calculate_defects(&DefectParams {
            vacancy_formation_ev: 3.2,
            ..Default::default()
        })
        .unwrap();
        assert!(harder.vacancy_conc_process_cm3 < base.vacancy_conc_process_cm3);
    }

    #[test]
    fn yield_models_are_bounded_and_monotone() {
        let (p1, m1, s1, nb1) = yield_models(0.25, 0.01, 2.0);
        let (p2, m2, s2, nb2) = yield_models(0.25, 0.5, 2.0);
        for y in [p1, m1, s1, nb1, p2, m2, s2, nb2] {
            assert!((0.0..=1.0).contains(&y), "yield out of range: {y}");
        }
        assert!(p2 < p1 && m2 < m1 && s2 < s1 && nb2 < nb1);
        let (p0, m0, s0, nb0) = yield_models(0.25, 0.0, 2.0);
        assert!((p0 - 1.0).abs() < 1e-12 && (m0 - 1.0).abs() < 1e-12);
        assert!((s0 - 1.0).abs() < 1e-12 && (nb0 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dislocation_density_grows_with_mismatch_and_stress() {
        let base = calculate_defects(&DefectParams::default()).unwrap();
        let more = calculate_defects(&DefectParams {
            lattice_mismatch_pct: 2.0,
            stress_mpa: 600.0,
            ..Default::default()
        })
        .unwrap();
        assert!(more.dislocation_density_cm2 > base.dislocation_density_cm2);
        assert!(more.stacking_fault_probability >= base.stacking_fault_probability);
    }

    #[test]
    fn thermal_budget_increases_diffusion_length() {
        let short = calculate_defects(&DefectParams {
            thermal_budget_min: 10.0,
            ..Default::default()
        })
        .unwrap();
        let long = calculate_defects(&DefectParams {
            thermal_budget_min: 240.0,
            ..Default::default()
        })
        .unwrap();
        assert!(long.diffusion_length_nm > short.diffusion_length_nm);
    }

    #[test]
    fn gpu_density_grid_matches_cpu() {
        let (points, strengths) = synthesize_defect_points(64, 5, 0.7, 42);
        let (gpu_grid, _backend) = defect_density_grid(&points, &strengths, 16, 12, 0.15);
        let cpu_grid = cpu_density_grid(&points, &strengths, 16, 12, 0.15);
        assert_eq!(gpu_grid.len(), 16 * 12);
        for (g, c) in gpu_grid.iter().zip(cpu_grid.iter()) {
            assert!((g - c).abs() < 1e-3, "gpu={g} cpu={c}");
        }
    }

    #[test]
    fn defect_map_produces_hotspots_and_json_report() {
        let map = compute_defect_map(200, 6, 0.8, 24, 24, 0.12, 7);
        assert_eq!(map.points.len(), 200);
        assert_eq!(map.density.len(), 24 * 24);
        assert!(map.max_density > map.mean_density);
        assert!(map.hot_spots > 0);
        let report = calculate_defects(&DefectParams::default()).unwrap();
        let value = report.to_json();
        assert!(value.get("yield_poisson").is_some());
        assert!(value.get("vacancy_conc_process_cm3").is_some());
    }

    #[test]
    fn device_specific_defaults_exist_for_all_kinds() {
        for kind in DeviceKind::ALL {
            let params = DefectParams::for_device_kind(kind);
            let report = calculate_defects(&params).unwrap();
            assert!(report.yield_poisson > 0.0 && report.yield_poisson <= 1.0);
            assert!(report.lattice_sites_cm3 > 1e21);
        }
    }

    #[test]
    fn wafer_classification_matches_reference() {
        let defects = vec![[10.0f32, 10.0], [-5.0, 3.0], [100.0, 100.0]];
        let (flags, _) = classify_defects_for_wafer(&defects, 10, 10, 20.0, 20.0, 200.0, 200.0);
        assert_eq!(flags.len(), 100);
        assert!(flags.iter().sum::<u32>() >= 2);
    }
}
