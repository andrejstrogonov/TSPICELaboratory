use crate::tcad::{TcadError, UnstructuredMesh};

const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefectKind {
    OxygenVacancy,
    Pore,
    GrainBoundary,
}

#[derive(Debug, Clone, Copy)]
pub enum DefectSpatialDistribution {
    Uniform,
    Gaussian { centre_m: [f64; 3], sigma_m: f64 },
}

#[derive(Debug, Clone, Copy)]
pub struct DefectPopulation {
    pub kind: DefectKind,
    pub concentration_m3: f64,
    pub charge_number: i32,
    pub distribution: DefectSpatialDistribution,
}

#[derive(Debug, Clone)]
pub struct StochasticDefectField {
    pub kind: DefectKind,
    pub counts_per_cell: Vec<u64>,
    pub concentration_m3: Vec<f64>,
    pub charge_density_c_m3: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct StochasticDefectConfig {
    pub seed: u64,
    pub populations: Vec<DefectPopulation>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        radius * angle.cos()
    }

    fn poisson(&mut self, lambda: f64) -> u64 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 30.0 {
            let threshold = (-lambda).exp();
            let mut product = 1.0;
            let mut count = 0u64;
            loop {
                count += 1;
                product *= self.uniform();
                if product <= threshold {
                    return count - 1;
                }
            }
        }
        (lambda + lambda.sqrt() * self.normal())
            .round()
            .max(0.0)
            .min(u64::MAX as f64) as u64
    }
}

fn spatial_weight(distribution: DefectSpatialDistribution, centre: [f32; 3]) -> f64 {
    match distribution {
        DefectSpatialDistribution::Uniform => 1.0,
        DefectSpatialDistribution::Gaussian { centre_m, sigma_m } => {
            let radius_squared = (0..3)
                .map(|axis| {
                    let delta = centre[axis] as f64 - centre_m[axis];
                    delta * delta
                })
                .sum::<f64>();
            (-0.5 * radius_squared / (sigma_m * sigma_m)).exp()
        }
    }
}

pub fn sample_defect_fields(
    mesh: &UnstructuredMesh,
    config: &StochasticDefectConfig,
) -> Result<Vec<StochasticDefectField>, TcadError> {
    mesh.validate()?;
    let cells = mesh.cell_volumes_m3.len();
    if config.populations.iter().any(|population| {
        !population.concentration_m3.is_finite()
            || population.concentration_m3 < 0.0
            || match population.distribution {
                DefectSpatialDistribution::Uniform => false,
                DefectSpatialDistribution::Gaussian { centre_m, sigma_m } => {
                    centre_m.iter().any(|value| !value.is_finite())
                        || !sigma_m.is_finite()
                        || sigma_m <= 0.0
                }
            }
    }) {
        return Err(TcadError::InvalidModel(
            "Некорректная статистическая модель дефектов".into(),
        ));
    }

    let mut rng = SplitMix64(config.seed);
    let mut fields = Vec::with_capacity(config.populations.len());
    for population in &config.populations {
        let mut counts_per_cell = Vec::with_capacity(cells);
        let mut concentration_m3 = Vec::with_capacity(cells);
        let mut charge_density_c_m3 = Vec::with_capacity(cells);
        for cell in 0..cells {
            let volume = mesh.cell_volumes_m3[cell] as f64;
            let weight = spatial_weight(population.distribution, mesh.cell_centres_m[cell]);
            let expected_count = population.concentration_m3 * volume * weight;
            if !expected_count.is_finite() || expected_count > u64::MAX as f64 {
                return Err(TcadError::InvalidModel(
                    "Ожидаемое число дефектов в ячейке превышает диапазон u64".into(),
                ));
            }
            let count = rng.poisson(expected_count);
            let concentration = count as f64 / volume;
            counts_per_cell.push(count);
            concentration_m3.push(concentration);
            charge_density_c_m3
                .push(ELEMENTARY_CHARGE_C * population.charge_number as f64 * concentration);
        }
        fields.push(StochasticDefectField {
            kind: population.kind,
            counts_per_cell,
            concentration_m3,
            charge_density_c_m3,
        });
    }
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tcad::{MeshDimension, MeshFace};

    fn two_cell_mesh() -> UnstructuredMesh {
        UnstructuredMesh::from_faces(
            MeshDimension::TwoD,
            vec![[0.25, 0.5, 0.0], [0.75, 0.5, 0.0]],
            vec![0.5, 0.5],
            vec![
                MeshFace {
                    area_normal_m2: [-1.0, 0.0, 0.0],
                    centre_m: [0.0, 0.5, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [1.0, 0.0, 0.0],
                    centre_m: [0.5, 0.5, 0.0],
                    owner: 0,
                    neighbour: Some(1),
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.25,
                    boundary_id: None,
                },
                MeshFace {
                    area_normal_m2: [1.0, 0.0, 0.0],
                    centre_m: [1.0, 0.5, 0.0],
                    owner: 1,
                    neighbour: None,
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(2),
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn gaussian_poisson_fields_are_seed_reproducible_and_charged() {
        let config = StochasticDefectConfig {
            seed: 912,
            populations: vec![DefectPopulation {
                kind: DefectKind::OxygenVacancy,
                concentration_m3: 1e5,
                charge_number: 2,
                distribution: DefectSpatialDistribution::Gaussian {
                    centre_m: [0.25, 0.5, 0.0],
                    sigma_m: 0.1,
                },
            }],
        };
        let first = sample_defect_fields(&two_cell_mesh(), &config).unwrap();
        let second = sample_defect_fields(&two_cell_mesh(), &config).unwrap();
        assert_eq!(first[0].counts_per_cell, second[0].counts_per_cell);
        assert!(first[0].concentration_m3[0] > first[0].concentration_m3[1]);
        assert!(first[0]
            .charge_density_c_m3
            .iter()
            .all(|value| *value >= 0.0));
    }

    #[test]
    fn rejects_invalid_gaussian_width() {
        let config = StochasticDefectConfig {
            seed: 1,
            populations: vec![DefectPopulation {
                kind: DefectKind::Pore,
                concentration_m3: 1.0,
                charge_number: 0,
                distribution: DefectSpatialDistribution::Gaussian {
                    centre_m: [0.0; 3],
                    sigma_m: 0.0,
                },
            }],
        };
        assert!(sample_defect_fields(&two_cell_mesh(), &config).is_err());
    }
}
