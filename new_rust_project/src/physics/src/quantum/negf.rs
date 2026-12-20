const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;
const PLANCK_J_S: f64 = 6.626_070_15e-34;
const BOLTZMANN_EV_K: f64 = 8.617_333_262_145e-5;

#[derive(Debug, Clone, Copy, Default)]
struct Complex {
    real: f64,
    imaginary: f64,
}

impl Complex {
    fn new(real: f64, imaginary: f64) -> Self {
        Self { real, imaginary }
    }

    fn subtract(self, other: Self) -> Self {
        Self::new(self.real - other.real, self.imaginary - other.imaginary)
    }

    fn multiply(self, other: Self) -> Self {
        Self::new(
            self.real * other.real - self.imaginary * other.imaginary,
            self.real * other.imaginary + self.imaginary * other.real,
        )
    }

    fn scale(self, factor: f64) -> Self {
        Self::new(self.real * factor, self.imaginary * factor)
    }

    fn divide(self, other: Self) -> Self {
        let denominator = other.real * other.real + other.imaginary * other.imaginary;
        Self::new(
            (self.real * other.real + self.imaginary * other.imaginary) / denominator,
            (self.imaginary * other.real - self.real * other.imaginary) / denominator,
        )
    }

    fn norm_squared(self) -> f64 {
        self.real * self.real + self.imaginary * self.imaginary
    }
}

#[derive(Debug, Clone)]
pub struct NegfChain {
    onsite_energy_ev: Vec<f64>,
    hopping_energy_ev: Vec<f64>,
    gamma_left_ev: f64,
    gamma_right_ev: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NegfEnergyResult {
    pub energy_ev: f64,
    pub transmission: f64,
    pub local_density_of_states_per_ev: Vec<f64>,
    left_spectral_density_per_ev: Vec<f64>,
    right_spectral_density_per_ev: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NegfSpectrum {
    pub energy_ev: Vec<f64>,
    pub transmission: Vec<f64>,
    pub electron_occupancy_per_site: Vec<f64>,
    pub current_a: f64,
}

impl NegfChain {
    pub fn new(
        onsite_energy_ev: Vec<f64>,
        hopping_energy_ev: Vec<f64>,
        gamma_left_ev: f64,
        gamma_right_ev: f64,
    ) -> Result<Self, String> {
        if onsite_energy_ev.is_empty()
            || hopping_energy_ev.len() + 1 != onsite_energy_ev.len()
            || onsite_energy_ev
                .iter()
                .chain(&hopping_energy_ev)
                .any(|value| !value.is_finite())
            || !gamma_left_ev.is_finite()
            || !gamma_right_ev.is_finite()
            || gamma_left_ev <= 0.0
            || gamma_right_ev <= 0.0
        {
            return Err("Некорректная 1D NEGF-цепочка или контакты".into());
        }
        Ok(Self {
            onsite_energy_ev,
            hopping_energy_ev,
            gamma_left_ev,
            gamma_right_ev,
        })
    }

    pub fn solve_energy(&self, energy_ev: f64) -> Result<NegfEnergyResult, String> {
        if !energy_ev.is_finite() {
            return Err("Энергия NEGF должна быть конечной".into());
        }
        let nodes = self.onsite_energy_ev.len();
        let diagonal = self
            .onsite_energy_ev
            .iter()
            .enumerate()
            .map(|(index, onsite)| {
                let mut broadening = 0.0;
                if index == 0 {
                    broadening += self.gamma_left_ev;
                }
                if index + 1 == nodes {
                    broadening += self.gamma_right_ev;
                }
                Complex::new(energy_ev - onsite, 0.5 * broadening)
            })
            .collect::<Vec<_>>();

        let mut leading = vec![Complex::default(); nodes + 1];
        leading[0] = Complex::new(1.0, 0.0);
        for index in 0..nodes {
            let previous = if index == 0 {
                Complex::default()
            } else {
                leading[index - 1].scale(self.hopping_energy_ev[index - 1].powi(2))
            };
            leading[index + 1] = diagonal[index].multiply(leading[index]).subtract(previous);
        }
        let mut trailing = vec![Complex::default(); nodes + 1];
        trailing[nodes] = Complex::new(1.0, 0.0);
        for index in (0..nodes).rev() {
            let next = if index + 1 == nodes {
                Complex::default()
            } else {
                trailing[index + 2].scale(self.hopping_energy_ev[index].powi(2))
            };
            trailing[index] = diagonal[index].multiply(trailing[index + 1]).subtract(next);
        }
        let determinant = leading[nodes];
        let determinant_norm = determinant.norm_squared();
        if !determinant_norm.is_finite() || determinant_norm <= f64::MIN_POSITIVE {
            return Err("NEGF Green-функция вырождена на заданной энергии".into());
        }

        let mut left_amplitude = vec![1.0; nodes];
        for index in 1..nodes {
            left_amplitude[index] = left_amplitude[index - 1] * self.hopping_energy_ev[index - 1];
        }
        let mut right_amplitude = vec![1.0; nodes];
        for index in (0..nodes.saturating_sub(1)).rev() {
            right_amplitude[index] = right_amplitude[index + 1] * self.hopping_energy_ev[index];
        }

        let mut local_density_of_states_per_ev = Vec::with_capacity(nodes);
        let mut left_spectral_density_per_ev = Vec::with_capacity(nodes);
        let mut right_spectral_density_per_ev = Vec::with_capacity(nodes);
        for index in 0..nodes {
            let diagonal_green = leading[index]
                .multiply(trailing[index + 1])
                .divide(determinant);
            let left_green = Complex::new(
                left_amplitude[index] * trailing[index + 1].real,
                left_amplitude[index] * trailing[index + 1].imaginary,
            )
            .divide(determinant);
            let right_green = Complex::new(
                right_amplitude[index] * leading[index].real,
                right_amplitude[index] * leading[index].imaginary,
            )
            .divide(determinant);
            left_spectral_density_per_ev.push(self.gamma_left_ev * left_green.norm_squared());
            right_spectral_density_per_ev.push(self.gamma_right_ev * right_green.norm_squared());
            local_density_of_states_per_ev.push(
                (left_spectral_density_per_ev[index] + right_spectral_density_per_ev[index])
                    / (2.0 * std::f64::consts::PI),
            );
            if !diagonal_green.real.is_finite()
                || !diagonal_green.imaginary.is_finite()
                || !local_density_of_states_per_ev[index].is_finite()
            {
                return Err("NEGF Green-функция переполнена".into());
            }
        }
        let transmission =
            self.gamma_left_ev * self.gamma_right_ev * left_amplitude[nodes - 1].powi(2)
                / determinant_norm;
        if !transmission.is_finite() || transmission < 0.0 {
            return Err("NEGF transmission получился некорректным".into());
        }
        Ok(NegfEnergyResult {
            energy_ev,
            transmission,
            local_density_of_states_per_ev,
            left_spectral_density_per_ev,
            right_spectral_density_per_ev,
        })
    }

    pub fn integrate(
        &self,
        energy_grid_ev: &[f64],
        chemical_potential_left_ev: f64,
        chemical_potential_right_ev: f64,
        temperature_k: f64,
        spin_degeneracy: f64,
    ) -> Result<NegfSpectrum, String> {
        if energy_grid_ev.len() < 2
            || energy_grid_ev.iter().any(|energy| !energy.is_finite())
            || energy_grid_ev.windows(2).any(|pair| pair[0] >= pair[1])
            || !chemical_potential_left_ev.is_finite()
            || !chemical_potential_right_ev.is_finite()
            || !temperature_k.is_finite()
            || temperature_k <= 0.0
            || !spin_degeneracy.is_finite()
            || spin_degeneracy <= 0.0
        {
            return Err("Некорректная сетка энергий или режим NEGF".into());
        }
        let points = energy_grid_ev
            .iter()
            .map(|energy| self.solve_energy(*energy))
            .collect::<Result<Vec<_>, _>>()?;
        let mut occupancy = vec![0.0; self.onsite_energy_ev.len()];
        let mut current_integral = 0.0;
        for interval in 0..energy_grid_ev.len() - 1 {
            let delta_energy = energy_grid_ev[interval + 1] - energy_grid_ev[interval];
            let left_point = &points[interval];
            let right_point = &points[interval + 1];
            let left_fermi = fermi(
                energy_grid_ev[interval],
                chemical_potential_left_ev,
                temperature_k,
            );
            let right_fermi = fermi(
                energy_grid_ev[interval],
                chemical_potential_right_ev,
                temperature_k,
            );
            let next_left_fermi = fermi(
                energy_grid_ev[interval + 1],
                chemical_potential_left_ev,
                temperature_k,
            );
            let next_right_fermi = fermi(
                energy_grid_ev[interval + 1],
                chemical_potential_right_ev,
                temperature_k,
            );
            for site in 0..occupancy.len() {
                let left_density = left_point.left_spectral_density_per_ev[site] * left_fermi
                    + left_point.right_spectral_density_per_ev[site] * right_fermi;
                let right_density = right_point.left_spectral_density_per_ev[site]
                    * next_left_fermi
                    + right_point.right_spectral_density_per_ev[site] * next_right_fermi;
                occupancy[site] +=
                    0.5 * delta_energy * (left_density + right_density) * spin_degeneracy
                        / (2.0 * std::f64::consts::PI);
            }
            current_integral += 0.5
                * delta_energy
                * (left_point.transmission * (left_fermi - right_fermi)
                    + right_point.transmission * (next_left_fermi - next_right_fermi));
        }
        let current_a =
            current_integral * spin_degeneracy * ELEMENTARY_CHARGE_C.powi(2) / PLANCK_J_S;
        Ok(NegfSpectrum {
            energy_ev: energy_grid_ev.to_vec(),
            transmission: points.iter().map(|point| point.transmission).collect(),
            electron_occupancy_per_site: occupancy,
            current_a,
        })
    }
}

fn fermi(energy_ev: f64, chemical_potential_ev: f64, temperature_k: f64) -> f64 {
    let argument = (energy_ev - chemical_potential_ev) / (BOLTZMANN_EV_K * temperature_k);
    if argument >= 40.0 {
        0.0
    } else if argument <= -40.0 {
        1.0
    } else {
        1.0 / (1.0 + argument.exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_level_resonance_has_unit_transmission() {
        let chain = NegfChain::new(vec![0.0], vec![], 0.1, 0.1).unwrap();
        let point = chain.solve_energy(0.0).unwrap();
        assert!((point.transmission - 1.0).abs() < 1e-12);
        assert_eq!(point.local_density_of_states_per_ev.len(), 1);
        assert!(point.local_density_of_states_per_ev[0] > 0.0);
    }

    #[test]
    fn spectrum_produces_finite_occupancy_and_current() {
        let chain = NegfChain::new(vec![0.0, 0.0, 0.0], vec![-0.2, -0.2], 0.1, 0.1).unwrap();
        let energies = (0..201)
            .map(|index| -1.0 + index as f64 * 0.01)
            .collect::<Vec<_>>();
        let spectrum = chain.integrate(&energies, 0.1, -0.1, 300.0, 2.0).unwrap();
        assert_eq!(spectrum.electron_occupancy_per_site.len(), 3);
        assert!(spectrum
            .electron_occupancy_per_site
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(spectrum.current_a.is_finite());
        assert!(spectrum.current_a > 0.0);
    }
}
