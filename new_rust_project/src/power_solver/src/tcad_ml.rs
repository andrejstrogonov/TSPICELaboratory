use std::collections::BTreeSet;

use tspice_neural_gpu::neural_gnn::{
    GraphData, GraphMeshEncoder, GraphTargets, OperatingPoint, SemiconductorGnn, EPS_0, K_B,
    MATERIAL_TYPES, Q_ELECTRON,
};
use tspice_physics::tcad::{
    BoundaryCondition, SpeciesKind, TcadProblem, TcadState, TransportModel,
};

fn mobility_cm2_vs(problem: &TcadProblem, temperature_k: f64) -> f64 {
    let diffusion_m2_s = problem
        .species
        .iter()
        .map(|species| species.diffusion_m2_s as f64)
        .fold(0.0, f64::max);
    let einstein_mobility = diffusion_m2_s * Q_ELECTRON / (K_B * temperature_k.max(1.0)) * 1e4;
    let drift_mobility = problem
        .species
        .iter()
        .filter_map(|species| match species.model {
            TransportModel::DriftDiffusion {
                reference_mobility_m2_vs,
                ..
            } => Some(reference_mobility_m2_vs as f64 * 1e4),
            _ => None,
        })
        .fold(0.0, f64::max);
    drift_mobility.max(einstein_mobility).max(1e-3)
}

fn contact_feature(condition: &BoundaryCondition) -> (&'static str, f64) {
    match condition {
        BoundaryCondition::OhmicContact { potential_v, .. }
        | BoundaryCondition::SchottkyContact { potential_v, .. }
        | BoundaryCondition::TunnelingContact { potential_v, .. } => {
            ("dirichlet", *potential_v as f64)
        }
        BoundaryCondition::ThermalDirichlet { .. } => ("neumann", 0.0),
        BoundaryCondition::BlockingIons | BoundaryCondition::ReactiveIon { .. } => ("neumann", 0.0),
    }
}

pub fn graph_from_tcad(
    problem: &TcadProblem,
    state: &TcadState,
    material_labels: &[&str],
    operating_point: &OperatingPoint,
) -> Result<GraphData, String> {
    problem.validate().map_err(|error| error.to_string())?;
    state.validate(problem).map_err(|error| error.to_string())?;
    let cells = problem.mesh.cell_volumes_m3.len();
    if material_labels.len() != cells {
        return Err(format!(
            "Ожидалось {cells} меток материала, получено {}",
            material_labels.len()
        ));
    }
    if material_labels
        .iter()
        .any(|material| !MATERIAL_TYPES.contains(material))
    {
        return Err("Метка материала отсутствует в справочнике GNN".into());
    }

    let coords: Vec<[f64; 3]> = problem
        .mesh
        .cell_centres_m
        .iter()
        .map(|point| point.map(|value| value as f64))
        .collect();
    let eps_r: Vec<f64> = problem
        .cell_materials
        .iter()
        .map(|material| {
            let tensor = &material.dielectric.relative_permittivity;
            (tensor[0][0] + tensor[1][1] + tensor[2][2]) as f64 / 3.0
        })
        .collect();
    let temperatures = &state.lattice_temperature_k;
    let mobility: Vec<f64> = (0..cells)
        .map(|cell| mobility_cm2_vs(problem, temperatures[cell] as f64))
        .collect();
    let mut donors = Vec::with_capacity(cells);
    let mut acceptors = Vec::with_capacity(cells);
    for material in &problem.cell_materials {
        let net = material.fixed_charge_c_m3 as f64 / Q_ELECTRON * 1e-6;
        donors.push(net.max(0.0));
        acceptors.push((-net).max(0.0));
    }

    let mut boundary_types = vec!["interior"; cells];
    let mut contact_potentials = vec![0.0f64; cells];
    let mut potential_counts = vec![0usize; cells];
    for face in &problem.mesh.faces {
        let Some(boundary_id) = face.boundary_id else {
            continue;
        };
        let condition = problem
            .boundaries
            .get(&boundary_id)
            .ok_or_else(|| format!("Для границы {boundary_id} не задана модель контакта"))?;
        let (kind, potential) = contact_feature(condition);
        let cell = face.owner as usize;
        boundary_types[cell] = kind;
        contact_potentials[cell] += potential;
        potential_counts[cell] += 1;
    }
    for cell in 0..cells {
        if potential_counts[cell] > 0 {
            contact_potentials[cell] /= potential_counts[cell] as f64;
        }
    }

    let n: Vec<f64> = (0..cells)
        .map(|cell| {
            problem
                .species
                .iter()
                .position(|species| species.kind == SpeciesKind::Electron)
                .map(|species| state.species_density_m3[species][cell] as f64)
                .unwrap_or(1.0)
        })
        .collect();
    let p: Vec<f64> = (0..cells)
        .map(|cell| {
            problem
                .species
                .iter()
                .position(|species| species.kind == SpeciesKind::Hole)
                .map(|species| state.species_density_m3[species][cell] as f64)
                .unwrap_or(1.0)
        })
        .collect();
    let targets = GraphTargets {
        psi: state
            .potential_v
            .iter()
            .map(|value| *value as f64)
            .collect(),
        n,
        p,
        temperature_k: Some(
            state
                .lattice_temperature_k
                .iter()
                .map(|value| *value as f64)
                .collect(),
        ),
        integrals: None,
    };
    let volumes: Vec<f64> = problem
        .mesh
        .cell_volumes_m3
        .iter()
        .map(|volume| *volume as f64)
        .collect();
    let mut graph = GraphMeshEncoder::default()
        .encode(
            &coords,
            material_labels,
            &eps_r,
            &mobility,
            &donors,
            &acceptors,
            &boundary_types,
            &contact_potentials,
            operating_point,
            None,
            Some(&volumes),
            Some(targets),
        )
        .map_err(|error| format!("Не удалось закодировать TCAD-сетку: {error}"))?;

    let mut edge_set = BTreeSet::new();
    let mut edge_conductances = std::collections::BTreeMap::new();
    for face in &problem.mesh.faces {
        let Some(neighbour) = face.neighbour else {
            continue;
        };
        let owner = face.owner as usize;
        let neighbour = neighbour as usize;
        let distance = (0..3)
            .map(|axis| {
                let delta = coords[owner][axis] - coords[neighbour][axis];
                delta * delta
            })
            .sum::<f64>()
            .sqrt();
        if distance <= 0.0 || !distance.is_finite() {
            return Err("Смежные ячейки имеют некорректное расстояние".into());
        }
        let area = face
            .area_normal_m2
            .iter()
            .map(|component| (*component as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let conductance = EPS_0 * 0.5 * (eps_r[owner] + eps_r[neighbour]) * area / distance;
        for (src, dst) in [(owner, neighbour), (neighbour, owner)] {
            edge_set.insert((src, dst));
            edge_conductances.insert((src, dst), conductance);
        }
    }
    graph.edge_index = edge_set.into_iter().map(|(src, dst)| [src, dst]).collect();
    graph.edge_dim = 2;
    let max_distance = graph
        .edge_index
        .iter()
        .map(|[src, dst]| {
            (0..3)
                .map(|axis| {
                    let delta = coords[*src][axis] - coords[*dst][axis];
                    delta * delta
                })
                .sum::<f64>()
                .sqrt()
        })
        .fold(1e-12, f64::max);
    graph.edge_attr.clear();
    for [src, dst] in &graph.edge_index {
        let distance = (0..3)
            .map(|axis| {
                let delta = coords[*src][axis] - coords[*dst][axis];
                delta * delta
            })
            .sum::<f64>()
            .sqrt();
        let conductance = edge_conductances[&(*src, *dst)];
        graph.edge_attr.push((distance / max_distance) as f32);
        graph
            .edge_attr
            .push((conductance.max(1e-30).log10() / 20.0) as f32);
    }
    Ok(graph)
}

pub fn predict_tcad_warm_start(
    model: &SemiconductorGnn,
    problem: &TcadProblem,
    state: &TcadState,
    material_labels: &[&str],
    operating_point: &OperatingPoint,
) -> Result<TcadState, String> {
    let graph = graph_from_tcad(problem, state, material_labels, operating_point)?;
    let prediction = model.forward(&graph)?;
    if prediction.num_nodes() != problem.mesh.cell_volumes_m3.len() {
        return Err("Размер GNN-предсказания не совпадает с TCAD-сеткой".into());
    }
    let mut warm = state.clone();
    for (cell, potential) in warm.potential_v.iter_mut().enumerate() {
        *potential = prediction.psi(cell);
        let temperature = prediction.temperature(cell);
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(format!(
                "GNN выдала некорректную температуру в ячейке {cell}"
            ));
        }
        warm.lattice_temperature_k[cell] = temperature;
        warm.electron_temperature_k[cell] = temperature;
        warm.hole_temperature_k[cell] = temperature;
        for (species_index, species) in problem.species.iter().enumerate() {
            let log_density = match species.kind {
                SpeciesKind::Electron => Some(prediction.log_n(cell)),
                SpeciesKind::Hole => Some(prediction.log_p(cell)),
                SpeciesKind::Ion => None,
            };
            if let Some(log_density) = log_density {
                if !log_density.is_finite() {
                    return Err(format!("GNN выдала некорректную плотность в ячейке {cell}"));
                }
                warm.species_density_m3[species_index][cell] =
                    10.0f32.powf(log_density.clamp(0.0, 24.0));
            }
        }
    }
    warm.validate(problem).map_err(|error| error.to_string())?;
    Ok(warm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tspice_physics::tcad::{CellMaterial, DielectricTensor, MeshDimension, MeshFace, Species};

    #[test]
    fn thermal_boundary_is_not_encoded_as_electrical_potential() {
        assert_eq!(
            contact_feature(&BoundaryCondition::ThermalDirichlet {
                temperature_k: 450.0
            }),
            ("neumann", 0.0)
        );
    }

    #[test]
    fn encoder_preserves_unstructured_cell_adjacency() {
        let mesh = tspice_physics::tcad::UnstructuredMesh::from_faces(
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
            boundaries: std::collections::HashMap::from([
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
            potential_v: vec![0.0; 2],
            species_density_m3: vec![vec![1e20; 2]],
            lattice_temperature_k: vec![300.0; 2],
            electron_temperature_k: vec![300.0; 2],
            hole_temperature_k: vec![300.0; 2],
            trap_occupancy: vec![],
        };
        let graph = graph_from_tcad(
            &problem,
            &state,
            &["channel_body", "channel_body"],
            &OperatingPoint::default(),
        )
        .unwrap();
        assert_eq!(graph.num_nodes(), 2);
        assert_eq!(graph.edge_index, [[0, 1], [1, 0]]);
        assert_eq!(graph.edge_attr.len(), 4);
        assert_eq!(graph.target_node.as_ref().unwrap().len(), 8);
    }
}
