use std::f64::consts::PI;

const COULOMB_EV_ANGSTROM: f64 = 14.399_645_478_425_5;
const BOHR_RADIUS_M: f64 = 5.291_772_109_03e-11;

#[derive(Debug, Clone, Copy)]
pub struct BcaConfig {
    pub histories: usize,
    pub seed: u64,
    pub dose_cm2: f64,
    pub ion_energy_kev: f64,
    pub tilt_rad: f64,
    pub azimuth_rad: f64,
    pub ion_mass_amu: f64,
    pub ion_atomic_number: u8,
    pub target_mass_amu: f64,
    pub target_atomic_number: u8,
    pub target_atomic_density_m3: f64,
    pub displacement_energy_ev: f64,
    pub electronic_stopping_ev_m: f64,
    pub channeling_strength: f64,
    pub critical_amorphization_dpa: f64,
    pub depth_m: f64,
    pub depth_bins: usize,
    pub max_collisions_per_ion: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImplantationProfile {
    pub depth_centres_m: Vec<f64>,
    pub implanted_dopant_cm3: Vec<f64>,
    pub vacancy_cm3: Vec<f64>,
    pub interstitial_cm3: Vec<f64>,
    pub displacements_per_atom: Vec<f64>,
    pub amorphous_fraction: Vec<f64>,
    pub reflected_ions: usize,
    pub transmitted_ions: usize,
    pub stopped_ions: usize,
    pub truncated_histories: usize,
}

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }
}

impl BcaConfig {
    fn validate(&self) -> Result<(), String> {
        if self.histories == 0
            || self.histories > 10_000_000
            || self.depth_bins < 2
            || self.depth_bins > 1_000_000
            || self.max_collisions_per_ion == 0
            || !self.dose_cm2.is_finite()
            || self.dose_cm2 < 0.0
            || !self.ion_energy_kev.is_finite()
            || self.ion_energy_kev <= 0.0
            || !self.tilt_rad.is_finite()
            || self.tilt_rad.abs() >= PI / 2.0
            || !self.azimuth_rad.is_finite()
            || !self.ion_mass_amu.is_finite()
            || self.ion_mass_amu <= 0.0
            || self.ion_atomic_number == 0
            || !self.target_mass_amu.is_finite()
            || self.target_mass_amu <= 0.0
            || self.target_atomic_number == 0
            || !self.target_atomic_density_m3.is_finite()
            || self.target_atomic_density_m3 <= 0.0
            || !self.displacement_energy_ev.is_finite()
            || self.displacement_energy_ev <= 0.0
            || !self.electronic_stopping_ev_m.is_finite()
            || self.electronic_stopping_ev_m < 0.0
            || !self.channeling_strength.is_finite()
            || !(0.0..=0.95).contains(&self.channeling_strength)
            || !self.critical_amorphization_dpa.is_finite()
            || self.critical_amorphization_dpa <= 0.0
            || !self.depth_m.is_finite()
            || self.depth_m <= 0.0
        {
            return Err("Некорректные параметры BCA-имплантации".into());
        }
        Ok(())
    }
}

pub fn simulate_bca(config: &BcaConfig) -> Result<ImplantationProfile, String> {
    config.validate()?;
    let dz_m = config.depth_m / config.depth_bins as f64;
    let dz_cm = dz_m * 100.0;
    let screening_m = 0.885_34 * BOHR_RADIUS_M
        / (f64::from(config.ion_atomic_number).powf(0.23)
            + f64::from(config.target_atomic_number).powf(0.23));
    let cross_section_m2 = PI * screening_m * screening_m;
    let mut rng = SplitMix64(config.seed);
    let mut implanted = vec![0.0; config.depth_bins];
    let mut displacements = vec![0.0; config.depth_bins];
    let mut reflected_ions = 0;
    let mut transmitted_ions = 0;
    let mut stopped_ions = 0;
    let mut truncated_histories = 0;

    for _ in 0..config.histories {
        let mut position = [0.0, 0.0, 0.0];
        let mut direction = [
            config.tilt_rad.sin() * config.azimuth_rad.cos(),
            config.tilt_rad.sin() * config.azimuth_rad.sin(),
            config.tilt_rad.cos(),
        ];
        let mut energy_ev = config.ion_energy_kev * 1000.0;
        let mut terminated = false;
        for _ in 0..config.max_collisions_per_ion {
            if energy_ev <= config.displacement_energy_ev {
                if position[2] >= 0.0 && position[2] < config.depth_m {
                    let bin = ((position[2] / dz_m).floor() as usize).min(config.depth_bins - 1);
                    implanted[bin] += 1.0;
                    stopped_ions += 1;
                } else if position[2] < 0.0 {
                    reflected_ions += 1;
                } else {
                    transmitted_ions += 1;
                }
                terminated = true;
                break;
            }
            let alignment = direction[2].abs().powi(2);
            let channeling = 1.0 + config.channeling_strength * alignment;
            let mean_free_path = channeling / (config.target_atomic_density_m3 * cross_section_m2);
            let free_path = -mean_free_path * rng.uniform().ln();
            let next_position = [
                position[0] + direction[0] * free_path,
                position[1] + direction[1] * free_path,
                position[2] + direction[2] * free_path,
            ];
            if next_position[2] < 0.0 {
                reflected_ions += 1;
                terminated = true;
                break;
            }
            if next_position[2] >= config.depth_m {
                transmitted_ions += 1;
                terminated = true;
                break;
            }
            energy_ev = (energy_ev - config.electronic_stopping_ev_m * free_path).max(0.0);
            position = next_position;
            if energy_ev <= config.displacement_energy_ev {
                continue;
            }
            let impact_parameter_m = screening_m * rng.uniform().sqrt();
            let impact_angstrom = (impact_parameter_m + screening_m) * 1e10;
            let screened_potential_ev = COULOMB_EV_ANGSTROM
                * f64::from(config.ion_atomic_number)
                * f64::from(config.target_atomic_number)
                / impact_angstrom
                * (-impact_parameter_m / screening_m).exp();
            let scattering_angle =
                2.0 * (screened_potential_ev / (2.0 * energy_ev.max(1e-9))).atan();
            let mass_factor = 4.0 * config.ion_mass_amu * config.target_mass_amu
                / (config.ion_mass_amu + config.target_mass_amu).powi(2);
            let recoil_energy =
                (mass_factor * energy_ev * (0.5 * scattering_angle).sin().powi(2)).min(energy_ev);
            energy_ev = (energy_ev - recoil_energy).max(0.0);
            if recoil_energy >= 2.0 * config.displacement_energy_ev {
                let pairs = (0.8 * recoil_energy / (2.0 * config.displacement_energy_ev))
                    .floor()
                    .max(1.0);
                let bin = ((position[2] / dz_m).floor() as usize).min(config.depth_bins - 1);
                displacements[bin] += pairs;
            }
            direction = scatter_direction(direction, scattering_angle, rng.uniform() * 2.0 * PI);
        }
        if !terminated {
            truncated_histories += 1;
            if position[2] >= 0.0 && position[2] < config.depth_m {
                let bin = ((position[2] / dz_m).floor() as usize).min(config.depth_bins - 1);
                implanted[bin] += 1.0;
            }
        }
    }

    let mut implanted_dopant_cm3 = Vec::with_capacity(config.depth_bins);
    let mut vacancy_cm3 = Vec::with_capacity(config.depth_bins);
    let mut interstitial_cm3 = Vec::with_capacity(config.depth_bins);
    let mut displacements_per_atom = Vec::with_capacity(config.depth_bins);
    let mut amorphous_fraction = Vec::with_capacity(config.depth_bins);
    for bin in 0..config.depth_bins {
        let implanted_dose = implanted[bin] / config.histories as f64 * config.dose_cm2;
        let defect_dose = displacements[bin] / config.histories as f64 * config.dose_cm2;
        let dopant = implanted_dose / dz_cm;
        let defect_concentration = defect_dose / dz_cm;
        let atomic_density_cm3 = config.target_atomic_density_m3 / 1e6;
        let dpa = defect_concentration / atomic_density_cm3;
        implanted_dopant_cm3.push(dopant);
        vacancy_cm3.push(defect_concentration);
        interstitial_cm3.push(defect_concentration);
        displacements_per_atom.push(dpa);
        amorphous_fraction.push((dpa / config.critical_amorphization_dpa).clamp(0.0, 1.0));
    }
    Ok(ImplantationProfile {
        depth_centres_m: (0..config.depth_bins)
            .map(|bin| (bin as f64 + 0.5) * dz_m)
            .collect(),
        implanted_dopant_cm3,
        vacancy_cm3,
        interstitial_cm3,
        displacements_per_atom,
        amorphous_fraction,
        reflected_ions,
        transmitted_ions,
        stopped_ions,
        truncated_histories,
    })
}

pub fn simulate_bca_gpu(config: &BcaConfig) -> Result<ImplantationProfile, String> {
    config.validate()?;
    let gpu = crate::gpu::GpuRuntime::global()
        .ok_or_else(|| "GPU недоступен для BCA-имплантации".to_string())?;
    let dz_m = config.depth_m / config.depth_bins as f64;
    let screening_m = 0.885_34 * BOHR_RADIUS_M
        / (f64::from(config.ion_atomic_number).powf(0.23)
            + f64::from(config.target_atomic_number).powf(0.23));
    let cross_section_m2 = PI * screening_m * screening_m;
    let parameters = [
        config.ion_energy_kev * 1000.0,
        config.tilt_rad.sin(),
        config.tilt_rad.cos(),
        config.azimuth_rad,
        config.ion_mass_amu,
        config.target_mass_amu,
        config.target_atomic_density_m3,
        config.displacement_energy_ev,
        config.electronic_stopping_ev_m,
        config.channeling_strength,
        config.depth_m,
        dz_m,
        screening_m,
        cross_section_m2,
        COULOMB_EV_ANGSTROM
            * f64::from(config.ion_atomic_number)
            * f64::from(config.target_atomic_number),
        config.critical_amorphization_dpa,
    ]
    .map(|value| value as f32);
    if parameters.iter().any(|value| !value.is_finite()) {
        return Err("Параметры BCA не представимы в f32 GPU".into());
    }
    let (implanted, displacements, counts) = gpu.bca_histories_f32(
        parameters,
        config.seed,
        config.histories,
        config.depth_bins,
        config.max_collisions_per_ion,
    )?;
    let dz_cm = dz_m * 100.0;
    let atomic_density_cm3 = config.target_atomic_density_m3 / 1e6;
    let mut implanted_dopant_cm3 = Vec::with_capacity(config.depth_bins);
    let mut vacancy_cm3 = Vec::with_capacity(config.depth_bins);
    let mut displacements_per_atom = Vec::with_capacity(config.depth_bins);
    let mut amorphous_fraction = Vec::with_capacity(config.depth_bins);
    for bin in 0..config.depth_bins {
        let implanted_dose = implanted[bin] as f64 / config.histories as f64 * config.dose_cm2;
        let defect_dose = displacements[bin] as f64 / config.histories as f64 * config.dose_cm2;
        let dopant = implanted_dose / dz_cm;
        let defect_concentration = defect_dose / dz_cm;
        let dpa = defect_concentration / atomic_density_cm3;
        implanted_dopant_cm3.push(dopant);
        vacancy_cm3.push(defect_concentration);
        displacements_per_atom.push(dpa);
        amorphous_fraction.push((dpa / config.critical_amorphization_dpa).clamp(0.0, 1.0));
    }
    Ok(ImplantationProfile {
        depth_centres_m: (0..config.depth_bins)
            .map(|bin| (bin as f64 + 0.5) * dz_m)
            .collect(),
        implanted_dopant_cm3,
        interstitial_cm3: vacancy_cm3.clone(),
        vacancy_cm3,
        displacements_per_atom,
        amorphous_fraction,
        reflected_ions: counts[0] as usize,
        transmitted_ions: counts[1] as usize,
        stopped_ions: counts[2] as usize,
        truncated_histories: counts[3] as usize,
    })
}

fn scatter_direction(direction: [f64; 3], angle: f64, azimuth: f64) -> [f64; 3] {
    let reference = if direction[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let transverse = normalize(cross(direction, reference));
    let binormal = cross(direction, transverse);
    normalize([
        direction[0] * angle.cos()
            + angle.sin() * (transverse[0] * azimuth.cos() + binormal[0] * azimuth.sin()),
        direction[1] * angle.cos()
            + angle.sin() * (transverse[1] * azimuth.cos() + binormal[1] * azimuth.sin()),
        direction[2] * angle.cos()
            + angle.sin() * (transverse[2] * azimuth.cos() + binormal[2] * azimuth.sin()),
    ])
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn normalize(vector: [f64; 3]) -> [f64; 3] {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm <= f64::MIN_POSITIVE {
        [0.0, 0.0, 1.0]
    } else {
        vector.map(|value| value / norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> BcaConfig {
        BcaConfig {
            histories: 500,
            seed: 33,
            dose_cm2: 1e14,
            ion_energy_kev: 0.1,
            tilt_rad: 0.08,
            azimuth_rad: 0.0,
            ion_mass_amu: 11.0,
            ion_atomic_number: 5,
            target_mass_amu: 28.0,
            target_atomic_number: 14,
            target_atomic_density_m3: 5e28,
            displacement_energy_ev: 15.0,
            electronic_stopping_ev_m: 2e8,
            channeling_strength: 0.3,
            critical_amorphization_dpa: 0.2,
            depth_m: 1e-6,
            depth_bins: 100,
            max_collisions_per_ion: 10_000,
        }
    }

    #[test]
    fn bca_is_seed_deterministic_and_dose_conservative() {
        let parameters = config();
        let first = simulate_bca(&parameters).unwrap();
        let second = simulate_bca(&parameters).unwrap();
        assert_eq!(first.implanted_dopant_cm3, second.implanted_dopant_cm3);
        let integrated_dose = first.implanted_dopant_cm3.iter().sum::<f64>()
            * (parameters.depth_m / parameters.depth_bins as f64 * 100.0);
        assert!(integrated_dose <= parameters.dose_cm2 * (1.0 + 1e-12));
        assert!(integrated_dose > 0.0);
    }

    #[test]
    fn rejects_invalid_collision_energy() {
        let mut parameters = config();
        parameters.ion_energy_kev = 0.0;
        assert!(simulate_bca(&parameters).is_err());
    }

    #[test]
    fn gpu_bca_keeps_per_history_counts_and_dose_bounded() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let parameters = config();
        let profile = simulate_bca_gpu(&parameters).unwrap();
        assert_eq!(
            profile.reflected_ions
                + profile.transmitted_ions
                + profile.stopped_ions
                + profile.truncated_histories,
            parameters.histories
        );
        let integrated_dose = profile.implanted_dopant_cm3.iter().sum::<f64>()
            * (parameters.depth_m / parameters.depth_bins as f64 * 100.0);
        assert!(integrated_dose <= parameters.dose_cm2 * (1.0 + 1e-6));
    }
}
