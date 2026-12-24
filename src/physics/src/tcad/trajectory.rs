use crate::tcad::{SpeciesKind, TcadError, TcadProblem, TcadState, TcadStep};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TcadTrajectoryPoint {
    pub time_s: f64,
    pub bias_v: f64,
    pub terminal_current_a: f64,
    pub terminal_charge_c: f64,
    pub mean_potential_v: f64,
    pub mean_electron_density_m3: f64,
    pub mean_hole_density_m3: f64,
    pub mean_ion_density_m3: f64,
    pub mean_lattice_temperature_k: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TcadTrajectoryDataset {
    pub points: Vec<TcadTrajectoryPoint>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwitchingTimes {
    pub set_time_s: Option<f64>,
    pub reset_time_s: Option<f64>,
}

impl TcadTrajectoryDataset {
    pub fn record(
        &mut self,
        problem: &TcadProblem,
        state: &TcadState,
        time_s: f64,
        bias_v: f64,
        terminal_current_a: f64,
        terminal_charge_c: f64,
    ) -> Result<(), TcadError> {
        problem.validate()?;
        state.validate(problem)?;
        if [time_s, bias_v, terminal_current_a, terminal_charge_c]
            .iter()
            .any(|value| !value.is_finite())
            || time_s < 0.0
            || self
                .points
                .last()
                .is_some_and(|previous| time_s <= previous.time_s)
        {
            return Err(TcadError::InvalidState(
                "Точки TCAD-траектории требуют конечного времени по возрастанию".into(),
            ));
        }
        let volumes = &problem.mesh.cell_volumes_m3;
        let total_volume = volumes.iter().map(|value| *value as f64).sum::<f64>();
        let weighted_mean = |field: &[f32]| {
            field
                .iter()
                .zip(volumes)
                .map(|(value, volume)| *value as f64 * *volume as f64)
                .sum::<f64>()
                / total_volume
        };
        let species_mean = |kind: SpeciesKind| {
            problem
                .species
                .iter()
                .zip(&state.species_density_m3)
                .filter(|(species, _)| species.kind == kind)
                .map(|(_, field)| weighted_mean(field))
                .sum::<f64>()
        };
        self.points.push(TcadTrajectoryPoint {
            time_s,
            bias_v,
            terminal_current_a,
            terminal_charge_c,
            mean_potential_v: weighted_mean(&state.potential_v),
            mean_electron_density_m3: species_mean(SpeciesKind::Electron),
            mean_hole_density_m3: species_mean(SpeciesKind::Hole),
            mean_ion_density_m3: species_mean(SpeciesKind::Ion),
            mean_lattice_temperature_k: weighted_mean(&state.lattice_temperature_k),
        });
        Ok(())
    }

    pub fn record_gpu(
        &mut self,
        problem: &TcadProblem,
        state: &TcadState,
        step: &TcadStep,
        boundary_id: u32,
        time_s: f64,
        bias_v: f64,
        terminal_charge_c: f64,
    ) -> Result<(), TcadError> {
        let residual = problem.evaluate_residual_gpu(state, step)?;
        let current = residual
            .terminal_currents_a
            .get(&boundary_id)
            .copied()
            .ok_or_else(|| {
                TcadError::InvalidState(format!(
                    "В TCAD residual отсутствует ток контакта {boundary_id}"
                ))
            })?;
        self.record(
            problem,
            state,
            time_s,
            bias_v,
            current as f64,
            terminal_charge_c,
        )
    }

    pub fn capacitance_curve(&self) -> Vec<(f64, f64)> {
        let mut curve = Vec::new();
        for pair in self.points.windows(2) {
            let delta_voltage = pair[1].bias_v - pair[0].bias_v;
            if delta_voltage.abs() > f64::EPSILON {
                curve.push((
                    0.5 * (pair[0].bias_v + pair[1].bias_v),
                    (pair[1].terminal_charge_c - pair[0].terminal_charge_c) / delta_voltage,
                ));
            }
        }
        curve
    }

    pub fn switching_times(
        &self,
        set_resistance_ohm: f64,
        reset_resistance_ohm: f64,
    ) -> Result<SwitchingTimes, TcadError> {
        if !set_resistance_ohm.is_finite()
            || !reset_resistance_ohm.is_finite()
            || set_resistance_ohm <= 0.0
            || reset_resistance_ohm <= set_resistance_ohm
        {
            return Err(TcadError::InvalidModel(
                "Пороги SET/RESET должны удовлетворять 0 < Rset < Rreset".into(),
            ));
        }
        let mut set_time_s = None;
        let mut reset_time_s = None;
        for point in &self.points {
            if point.terminal_current_a.abs() <= f64::MIN_POSITIVE {
                continue;
            }
            let resistance = (point.bias_v / point.terminal_current_a).abs();
            if set_time_s.is_none() && resistance <= set_resistance_ohm {
                set_time_s = Some(point.time_s);
            }
            if set_time_s.is_some() && reset_time_s.is_none() && resistance >= reset_resistance_ohm
            {
                reset_time_s = Some(point.time_s);
            }
        }
        Ok(SwitchingTimes {
            set_time_s,
            reset_time_s,
        })
    }

    pub fn to_csv(&self) -> String {
        let mut csv = String::from(
            "time_s,bias_v,current_a,charge_c,mean_potential_v,mean_n_m3,mean_p_m3,mean_ion_m3,mean_temperature_k\n",
        );
        for point in &self.points {
            use std::fmt::Write as _;
            let _ = writeln!(
                csv,
                "{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
                point.time_s,
                point.bias_v,
                point.terminal_current_a,
                point.terminal_charge_c,
                point.mean_potential_v,
                point.mean_electron_density_m3,
                point.mean_hole_density_m3,
                point.mean_ion_density_m3,
                point.mean_lattice_temperature_k,
            );
        }
        csv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tcad::{
        BoundaryCondition, CellMaterial, DielectricTensor, MeshDimension, MeshFace, Species,
        TcadProblem, TransportModel,
    };
    use std::collections::HashMap;

    fn fixture() -> (TcadProblem, TcadState) {
        let mesh = crate::tcad::UnstructuredMesh::from_faces(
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
        .unwrap();
        let problem = TcadProblem {
            mesh,
            cell_materials: vec![
                CellMaterial {
                    dielectric: DielectricTensor::isotropic(10.0),
                    fixed_charge_c_m3: 0.0,
                    thermal_conductivity_w_mk: 1.0,
                    volumetric_heat_capacity_j_m3k: 1e6,
                };
                2
            ],
            species: vec![Species {
                name: "electron".into(),
                kind: SpeciesKind::Electron,
                charge_number: -1,
                diffusion_m2_s: 1e-12,
                quantum_effective_mass_kg: None,
                carrier_energy_relaxation_time_s: None,
                initial_density_m3: vec![1e20; 2],
                model: TransportModel::DriftDiffusion {
                    reference_mobility_m2_vs: 1e-3,
                    field_saturation_v_m: 1e7,
                    doping_degradation_m3: 0.0,
                    surface_scattering: 0.0,
                    defect_scattering: 0.0,
                },
            }],
            traps: vec![],
            boundaries: HashMap::from([
                (
                    1,
                    BoundaryCondition::OhmicContact {
                        potential_v: 0.0,
                        species_density_m3: vec![1e20],
                    },
                ),
                (
                    2,
                    BoundaryCondition::OhmicContact {
                        potential_v: 0.1,
                        species_density_m3: vec![1e20],
                    },
                ),
            ]),
        };
        let state = TcadState {
            potential_v: vec![0.0, 0.1],
            species_density_m3: vec![vec![2e20, 4e20]],
            lattice_temperature_k: vec![300.0, 400.0],
            electron_temperature_k: vec![300.0, 400.0],
            hole_temperature_k: vec![300.0, 400.0],
            trap_occupancy: vec![],
        };
        (problem, state)
    }

    #[test]
    fn exports_weighted_trajectory_and_switching_metrics() {
        let (problem, state) = fixture();
        let mut dataset = TcadTrajectoryDataset::default();
        dataset
            .record(&problem, &state, 1e-9, 0.5, 1e-3, 1e-12)
            .unwrap();
        dataset
            .record(&problem, &state, 2e-9, 1.0, 1e-2, 2e-12)
            .unwrap();
        dataset
            .record(&problem, &state, 3e-9, 1.5, 5e-3, 3e-12)
            .unwrap();
        assert!((dataset.points[0].mean_electron_density_m3 / 3e20 - 1.0).abs() < 1e-7);
        assert_eq!(dataset.points[0].mean_lattice_temperature_k, 350.0);
        let capacitance = dataset.capacitance_curve();
        assert_eq!(capacitance.len(), 2);
        assert!((capacitance[0].0 - 0.75).abs() < f64::EPSILON);
        assert!((capacitance[0].1 / 2e-12 - 1.0).abs() < 1e-12);
        assert!((capacitance[1].0 - 1.25).abs() < f64::EPSILON);
        assert!((capacitance[1].1 / 2e-12 - 1.0).abs() < 1e-12);
        assert_eq!(
            dataset.switching_times(100.0, 200.0).unwrap(),
            SwitchingTimes {
                set_time_s: Some(2e-9),
                reset_time_s: Some(3e-9),
            }
        );
        assert!(dataset.to_csv().starts_with("time_s,bias_v,current_a"));
    }

    #[test]
    fn trajectory_requires_strictly_increasing_time() {
        let (problem, state) = fixture();
        let mut dataset = TcadTrajectoryDataset::default();
        dataset
            .record(&problem, &state, 1.0, 0.0, 0.0, 0.0)
            .unwrap();
        assert!(dataset
            .record(&problem, &state, 1.0, 0.1, 0.0, 0.0)
            .is_err());
    }
}
