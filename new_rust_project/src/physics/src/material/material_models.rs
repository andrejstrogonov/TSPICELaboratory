const KB_EV_K: f64 = 8.617_333_262_145e-5;
const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IonizedDopantFractions {
    pub donor_fraction: f64,
    pub acceptor_fraction: f64,
    pub net_ionized_dopants_m3: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveMassTensor {
    /// Full symmetric effective-mass tensor in kg.
    pub components_kg: [[f64; 3]; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvramiState {
    pub thermal_clock_s: f64,
    pub crystalline_fraction: f64,
}

pub fn incomplete_ionization(
    donor_density_m3: f64,
    acceptor_density_m3: f64,
    conduction_band_from_intrinsic_ev: f64,
    valence_band_from_intrinsic_ev: f64,
    donor_level_below_conduction_ev: f64,
    acceptor_level_above_valence_ev: f64,
    fermi_level_from_intrinsic_ev: f64,
    temperature_k: f64,
    donor_degeneracy: f64,
    acceptor_degeneracy: f64,
) -> Result<IonizedDopantFractions, String> {
    let values = [
        donor_density_m3,
        acceptor_density_m3,
        conduction_band_from_intrinsic_ev,
        valence_band_from_intrinsic_ev,
        donor_level_below_conduction_ev,
        acceptor_level_above_valence_ev,
        fermi_level_from_intrinsic_ev,
        temperature_k,
        donor_degeneracy,
        acceptor_degeneracy,
    ];
    if values.iter().any(|value| !value.is_finite())
        || donor_density_m3 < 0.0
        || acceptor_density_m3 < 0.0
        || conduction_band_from_intrinsic_ev <= valence_band_from_intrinsic_ev
        || donor_level_below_conduction_ev < 0.0
        || acceptor_level_above_valence_ev < 0.0
        || temperature_k <= 0.0
        || donor_degeneracy <= 0.0
        || acceptor_degeneracy <= 0.0
    {
        return Err("Некорректные параметры неполной ионизации примесей".into());
    }
    let thermal_voltage = KB_EV_K * temperature_k;
    let donor_level = conduction_band_from_intrinsic_ev - donor_level_below_conduction_ev;
    let acceptor_level = valence_band_from_intrinsic_ev + acceptor_level_above_valence_ev;
    let donor_argument = (fermi_level_from_intrinsic_ev - donor_level) / thermal_voltage;
    let acceptor_argument = (acceptor_level - fermi_level_from_intrinsic_ev) / thermal_voltage;
    let donor_fraction = logistic_negative(donor_degeneracy.ln() + donor_argument);
    let acceptor_fraction = logistic_negative(acceptor_degeneracy.ln() + acceptor_argument);
    Ok(IonizedDopantFractions {
        donor_fraction,
        acceptor_fraction,
        net_ionized_dopants_m3: donor_density_m3 * donor_fraction
            - acceptor_density_m3 * acceptor_fraction,
    })
}

fn logistic_negative(log_argument: f64) -> f64 {
    if log_argument > 40.0 {
        (-log_argument).exp()
    } else if log_argument < -40.0 {
        1.0 - log_argument.exp()
    } else {
        1.0 / (1.0 + log_argument.exp())
    }
}

pub fn fermi_dirac_half(eta: f64) -> Result<f64, String> {
    if !eta.is_finite() {
        return Err("Аргумент интеграла Ферми—Дирака должен быть конечным".into());
    }
    if eta < -8.0 {
        return Ok(eta.exp());
    }
    if eta > 8.0 {
        let leading = 4.0 / (3.0 * std::f64::consts::PI.sqrt()) * eta.powf(1.5);
        let correction =
            std::f64::consts::PI.powi(2) / (6.0 * std::f64::consts::PI.sqrt()) / eta.sqrt();
        return Ok(leading + correction);
    }
    let upper = (eta.max(0.0) + 32.0).max(32.0).sqrt();
    let intervals = 1024usize;
    let step = upper / intervals as f64;
    let integrand = |transformed_energy: f64| {
        let energy = transformed_energy * transformed_energy;
        let exponent = energy - eta;
        if exponent > 40.0 {
            0.0
        } else if exponent < -40.0 {
            2.0 * transformed_energy * transformed_energy
        } else {
            2.0 * transformed_energy * transformed_energy / (1.0 + exponent.exp())
        }
    };
    let mut integral = integrand(0.0) + integrand(upper);
    for index in 1..intervals {
        integral += (if index % 2 == 0 { 2.0 } else { 4.0 }) * integrand(index as f64 * step);
    }
    Ok(2.0 / std::f64::consts::PI.sqrt() * integral * step / 3.0)
}

pub fn carrier_density_from_fermi_level(
    density_of_states_conduction_m3: f64,
    density_of_states_valence_m3: f64,
    bandgap_ev: f64,
    fermi_level_from_valence_ev: f64,
    temperature_k: f64,
) -> Result<(f64, f64), String> {
    if [
        density_of_states_conduction_m3,
        density_of_states_valence_m3,
        bandgap_ev,
        fermi_level_from_valence_ev,
        temperature_k,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || density_of_states_conduction_m3 < 0.0
        || density_of_states_valence_m3 < 0.0
        || bandgap_ev <= 0.0
        || temperature_k <= 0.0
    {
        return Err("Некорректные параметры статистики Ферми—Дирака".into());
    }
    let thermal_voltage = KB_EV_K * temperature_k;
    let eta_electron = (fermi_level_from_valence_ev - bandgap_ev) / thermal_voltage;
    let eta_hole = -fermi_level_from_valence_ev / thermal_voltage;
    Ok((
        density_of_states_conduction_m3 * fermi_dirac_half(eta_electron)?,
        density_of_states_valence_m3 * fermi_dirac_half(eta_hole)?,
    ))
}

impl EffectiveMassTensor {
    pub fn validate(self) -> Result<(), String> {
        let mass = self.components_kg;
        if mass.iter().flatten().any(|value| !value.is_finite())
            || (mass[0][1] - mass[1][0]).abs() > 1e-10
            || (mass[0][2] - mass[2][0]).abs() > 1e-10
            || (mass[1][2] - mass[2][1]).abs() > 1e-10
            || mass[0][0] <= 0.0
            || mass[0][0] * mass[1][1] - mass[0][1] * mass[1][0] <= 0.0
            || determinant3(mass) <= 0.0
        {
            return Err("Тензор эффективной массы должен быть SPD".into());
        }
        Ok(())
    }

    pub fn density_of_states_mass_kg(self) -> Result<f64, String> {
        self.validate()?;
        Ok(determinant3(self.components_kg).powf(1.0 / 3.0))
    }

    pub fn mobility_tensor_m2_vs(self, scattering_time_s: f64) -> Result<[[f64; 3]; 3], String> {
        self.validate()?;
        if !scattering_time_s.is_finite() || scattering_time_s <= 0.0 {
            return Err("Время релаксации импульса должно быть положительным".into());
        }
        let determinant = determinant3(self.components_kg);
        let inverse = inverse3(self.components_kg, determinant);
        Ok(std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                ELEMENTARY_CHARGE_C * scattering_time_s * inverse[row][column]
            })
        }))
    }
}

pub fn advance_avrami(
    state: AvramiState,
    duration_s: f64,
    temperature_k: f64,
    rate_prefactor_s: f64,
    activation_energy_ev: f64,
    avrami_exponent: f64,
) -> Result<AvramiState, String> {
    if !state.thermal_clock_s.is_finite()
        || state.thermal_clock_s < 0.0
        || !state.crystalline_fraction.is_finite()
        || !(0.0..=1.0).contains(&state.crystalline_fraction)
        || !duration_s.is_finite()
        || duration_s < 0.0
        || !temperature_k.is_finite()
        || temperature_k <= 0.0
        || !rate_prefactor_s.is_finite()
        || rate_prefactor_s < 0.0
        || !activation_energy_ev.is_finite()
        || activation_energy_ev < 0.0
        || !avrami_exponent.is_finite()
        || avrami_exponent <= 0.0
    {
        return Err("Некорректное состояние кинетики Аврами".into());
    }
    let rate = rate_prefactor_s * (-activation_energy_ev / (KB_EV_K * temperature_k)).exp();
    let thermal_clock_s = state.thermal_clock_s + rate * duration_s;
    let crystalline_fraction = 1.0 - (-(thermal_clock_s.powf(avrami_exponent))).exp();
    Ok(AvramiState {
        thermal_clock_s,
        crystalline_fraction,
    })
}

pub fn phase_mixed_conductivity_s_m(
    insulating_conductivity_s_m: f64,
    metallic_conductivity_s_m: f64,
    metallic_fraction: f64,
) -> Result<f64, String> {
    if !insulating_conductivity_s_m.is_finite()
        || insulating_conductivity_s_m <= 0.0
        || !metallic_conductivity_s_m.is_finite()
        || metallic_conductivity_s_m <= 0.0
        || !metallic_fraction.is_finite()
        || !(0.0..=1.0).contains(&metallic_fraction)
    {
        return Err("Некорректные проводимости или доля фаз".into());
    }
    Ok(
        (insulating_conductivity_s_m.ln() * (1.0 - metallic_fraction)
            + metallic_conductivity_s_m.ln() * metallic_fraction)
            .exp(),
    )
}

fn determinant3(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

fn inverse3(matrix: [[f64; 3]; 3], determinant: f64) -> [[f64; 3]; 3] {
    let inverse_det = 1.0 / determinant;
    [
        [
            (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) * inverse_det,
            (matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2]) * inverse_det,
            (matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]) * inverse_det,
        ],
        [
            (matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2]) * inverse_det,
            (matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]) * inverse_det,
            (matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]) * inverse_det,
        ],
        [
            (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]) * inverse_det,
            (matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1]) * inverse_det,
            (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) * inverse_det,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_ionization_and_fd_statistics_are_finite() {
        let dopants =
            incomplete_ionization(1e24, 0.0, 0.7, -0.7, 0.045, 0.0, 0.1, 200.0, 2.0, 4.0).unwrap();
        assert!(dopants.donor_fraction < 1.0);
        assert!(dopants.net_ionized_dopants_m3 > 0.0);
        assert!((fermi_dirac_half(-30.0).unwrap() / (-30.0f64).exp() - 1.0).abs() < 1e-10);
        assert!(
            (fermi_dirac_half(0.0).unwrap() - 0.765_147).abs() < 1e-5,
            "F_1/2(0) = {}",
            fermi_dirac_half(0.0).unwrap()
        );
        let (electrons, holes) =
            carrier_density_from_fermi_level(1e25, 1e25, 1.4, 0.7, 300.0).unwrap();
        assert!(electrons.is_finite() && holes.is_finite());
    }

    #[test]
    fn anisotropic_mass_tensor_and_avrami_transition_behave_physically() {
        let tensor = EffectiveMassTensor {
            components_kg: [[1e-31, 0.0, 0.0], [0.0, 2e-31, 0.0], [0.0, 0.0, 3e-31]],
        };
        let mobility = tensor.mobility_tensor_m2_vs(1e-13).unwrap();
        assert!(mobility[0][0] > mobility[1][1]);
        let transformed = advance_avrami(
            AvramiState {
                thermal_clock_s: 0.0,
                crystalline_fraction: 0.0,
            },
            1.0,
            1000.0,
            1.0,
            0.5,
            2.0,
        )
        .unwrap();
        assert!(transformed.crystalline_fraction > 0.0);
        assert!(phase_mixed_conductivity_s_m(1e-3, 1e3, 0.5).unwrap() > 1e-3);
    }
}
