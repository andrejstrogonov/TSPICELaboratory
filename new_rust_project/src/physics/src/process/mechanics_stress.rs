use crate::fem::{conjugate_gradient, CsrMatrix, FemError, TetrahedralMesh};

const MAX_MECHANICS_DOFS: usize = 300_000;

#[derive(Debug, Clone, Copy)]
pub struct ElasticMaterial {
    pub young_modulus_pa: f64,
    pub poisson_ratio: f64,
    pub thermal_expansion_per_k: f64,
    pub reference_temperature_k: f64,
    pub chemical_expansion_strain: f64,
    pub relaxation_time_s: Option<f64>,
    pub equilibrium_modulus_fraction: f64,
    pub yield_stress_pa: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct FixedDisplacement {
    pub node: usize,
    pub displacement_m: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct MechanicsResult {
    pub displacement_m: Vec<[f64; 3]>,
    /// [xx, yy, zz, xy, yz, zx] Cauchy stress in Pa.
    pub stress_pa: Vec<[f64; 6]>,
    pub von_mises_pa: Vec<f64>,
    pub accumulated_plastic_strain: Vec<f64>,
    pub cg_iterations: usize,
    pub relative_residual: f64,
}

pub fn solve_thermoelasticity_tet(
    mesh: &TetrahedralMesh,
    element_materials: &[ElasticMaterial],
    nodal_temperature_k: &[f64],
    chemical_state: &[f64],
    fixed_displacements: &[FixedDisplacement],
    time_step_s: f64,
    relative_tolerance: f64,
    max_iterations: usize,
) -> Result<MechanicsResult, FemError> {
    solve_thermoelasticity_tet_with_gpu(
        mesh,
        element_materials,
        nodal_temperature_k,
        chemical_state,
        fixed_displacements,
        time_step_s,
        relative_tolerance,
        max_iterations,
        None,
    )
}

pub fn solve_thermoelasticity_tet_gpu(
    mesh: &TetrahedralMesh,
    element_materials: &[ElasticMaterial],
    nodal_temperature_k: &[f64],
    chemical_state: &[f64],
    fixed_displacements: &[FixedDisplacement],
    time_step_s: f64,
    relative_tolerance: f64,
    max_iterations: usize,
) -> Result<MechanicsResult, FemError> {
    let gpu = crate::gpu::GpuRuntime::global()
        .filter(|runtime| runtime.supports_f64())
        .ok_or_else(|| {
            FemError::InvalidPhysicsInput(
                "GPU FP64 недоступен для thermoelastic FEM".into(),
            )
        })?;
    solve_thermoelasticity_tet_with_gpu(
        mesh,
        element_materials,
        nodal_temperature_k,
        chemical_state,
        fixed_displacements,
        time_step_s,
        relative_tolerance,
        max_iterations,
        Some(gpu),
    )
}

fn solve_thermoelasticity_tet_with_gpu(
    mesh: &TetrahedralMesh,
    element_materials: &[ElasticMaterial],
    nodal_temperature_k: &[f64],
    chemical_state: &[f64],
    fixed_displacements: &[FixedDisplacement],
    time_step_s: f64,
    relative_tolerance: f64,
    max_iterations: usize,
    gpu: Option<&crate::gpu::GpuRuntime>,
) -> Result<MechanicsResult, FemError> {
    let node_count = mesh.nodes.len();
    let element_count = mesh.tetrahedra.len();
    let dofs = node_count.checked_mul(3).ok_or_else(|| {
        FemError::InvalidPhysicsInput("Число механических степеней свободы переполнено".into())
    })?;
    if node_count < 4
        || element_count == 0
        || dofs > MAX_MECHANICS_DOFS
        || element_materials.len() != element_count
        || nodal_temperature_k.len() != node_count
        || chemical_state.len() != node_count
        || fixed_displacements.is_empty()
        || !time_step_s.is_finite()
        || time_step_s < 0.0
        || !relative_tolerance.is_finite()
        || relative_tolerance <= 0.0
        || max_iterations == 0
        || mesh.nodes.iter().flatten().any(|value| !value.is_finite())
        || nodal_temperature_k
            .iter()
            .chain(chemical_state)
            .any(|value| !value.is_finite())
    {
        return Err(FemError::InvalidPhysicsInput(
            "Некорректная 3D thermoelastic FEM-сетка или входные поля".into(),
        ));
    }
    for (element, material) in element_materials.iter().enumerate() {
        if !material.young_modulus_pa.is_finite()
            || material.young_modulus_pa <= 0.0
            || !material.poisson_ratio.is_finite()
            || !(-0.99..0.5).contains(&material.poisson_ratio)
            || !material.thermal_expansion_per_k.is_finite()
            || !material.reference_temperature_k.is_finite()
            || material.reference_temperature_k <= 0.0
            || !material.chemical_expansion_strain.is_finite()
            || !material.equilibrium_modulus_fraction.is_finite()
            || !(0.0..=1.0).contains(&material.equilibrium_modulus_fraction)
            || material
                .relaxation_time_s
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
            || material
                .yield_stress_pa
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(FemError::InvalidPhysicsInput(format!(
                "Некорректные упругие параметры элемента {element}"
            )));
        }
    }

    let mut triplets = Vec::new();
    let mut rhs = vec![0.0; dofs];
    let mut element_operators = Vec::with_capacity(element_count);
    for (element_index, tetrahedron) in mesh.tetrahedra.iter().enumerate() {
        if tetrahedron.iter().any(|node| *node >= node_count) {
            return Err(FemError::InvalidPhysicsInput(format!(
                "Тетраэдр {element_index} ссылается на отсутствующий узел"
            )));
        }
        let gradients = shape_gradients(mesh, *tetrahedron)?;
        let volume_m3 = tetra_volume(mesh, *tetrahedron)?;
        let material = element_materials[element_index];
        let modulus = effective_modulus(material, time_step_s);
        let elasticity = isotropic_matrix(modulus, material.poisson_ratio);
        let b_matrix = strain_displacement(&gradients);
        let average_temperature = tetrahedron
            .iter()
            .map(|node| nodal_temperature_k[*node])
            .sum::<f64>()
            / 4.0;
        let average_chemical_state = tetrahedron
            .iter()
            .map(|node| chemical_state[*node])
            .sum::<f64>()
            / 4.0;
        let thermal_strain = material.thermal_expansion_per_k
            * (average_temperature - material.reference_temperature_k);
        let chemical_strain = material.chemical_expansion_strain * average_chemical_state;
        let eigenstrain = [
            thermal_strain + chemical_strain,
            thermal_strain + chemical_strain,
            thermal_strain + chemical_strain,
            0.0,
            0.0,
            0.0,
        ];
        let mut stiffness = [[0.0; 12]; 12];
        for row in 0..12 {
            for column in 0..12 {
                for a in 0..6 {
                    for b in 0..6 {
                        stiffness[row][column] +=
                            b_matrix[a][row] * elasticity[a][b] * b_matrix[b][column] * volume_m3;
                    }
                }
            }
        }
        let mut local_force = [0.0; 12];
        for row in 0..12 {
            for a in 0..6 {
                for b in 0..6 {
                    local_force[row] +=
                        b_matrix[a][row] * elasticity[a][b] * eigenstrain[b] * volume_m3;
                }
            }
        }
        let local_dofs: [usize; 12] =
            std::array::from_fn(|local| tetrahedron[local / 3] * 3 + local % 3);
        for row in 0..12 {
            rhs[local_dofs[row]] += local_force[row];
            for column in 0..12 {
                if stiffness[row][column] != 0.0 {
                    triplets.push((local_dofs[row], local_dofs[column], stiffness[row][column]));
                }
            }
        }
        element_operators.push((b_matrix, elasticity, eigenstrain));
    }
    let matrix = CsrMatrix::from_triplets(dofs, dofs, &triplets);
    let mut dirichlet = vec![false; dofs];
    let mut prescribed = vec![0.0; dofs];
    for condition in fixed_displacements {
        if condition.node >= node_count
            || condition
                .displacement_m
                .iter()
                .any(|value| !value.is_finite())
        {
            return Err(FemError::InvalidPhysicsInput(
                "Некорректное механическое условие Дирихле".into(),
            ));
        }
        for axis in 0..3 {
            let dof = condition.node * 3 + axis;
            dirichlet[dof] = true;
            prescribed[dof] = condition.displacement_m[axis];
        }
    }
    let mut modified_rhs = rhs.clone();
    for row in 0..dofs {
        if dirichlet[row] {
            modified_rhs[row] = prescribed[row];
        } else {
            for entry in matrix.row_ptr[row]..matrix.row_ptr[row + 1] {
                let column = matrix.col_idx[entry];
                if dirichlet[column] {
                    modified_rhs[row] -= matrix.values[entry] * prescribed[column];
                }
            }
        }
    }
    let mut constrained_triplets = Vec::with_capacity(matrix.values.len());
    for row in 0..dofs {
        if dirichlet[row] {
            constrained_triplets.push((row, row, 1.0));
        } else {
            for entry in matrix.row_ptr[row]..matrix.row_ptr[row + 1] {
                let column = matrix.col_idx[entry];
                if !dirichlet[column] {
                    constrained_triplets.push((row, column, matrix.values[entry]));
                }
            }
        }
    }
    let constrained = CsrMatrix::from_triplets(dofs, dofs, &constrained_triplets);
    let (solution, cg_iterations, relative_residual, _) = match gpu {
        Some(_) => crate::fem::conjugate_gradient_gpu_matvec(
            &constrained,
            &modified_rhs,
            relative_tolerance,
            max_iterations,
        )?,
        None => conjugate_gradient(
            &constrained,
            &modified_rhs,
            relative_tolerance,
            max_iterations,
        )?,
    };
    let displacement_m: Vec<[f64; 3]> = solution
        .chunks_exact(3)
        .map(|values| [values[0], values[1], values[2]])
        .collect();
    let mut stress_pa = Vec::with_capacity(element_count);
    let mut von_mises_pa = Vec::with_capacity(element_count);
    let mut accumulated_plastic_strain = Vec::with_capacity(element_count);
    for (element_index, tetrahedron) in mesh.tetrahedra.iter().enumerate() {
        let (b_matrix, elasticity, eigenstrain) = &element_operators[element_index];
        let mut element_displacement = [0.0; 12];
        for local_node in 0..4 {
            for axis in 0..3 {
                element_displacement[local_node * 3 + axis] =
                    displacement_m[tetrahedron[local_node]][axis];
            }
        }
        let mut strain = [0.0; 6];
        for component in 0..6 {
            strain[component] = (0..12)
                .map(|dof| b_matrix[component][dof] * element_displacement[dof])
                .sum::<f64>()
                - eigenstrain[component];
        }
        let mut stress = [0.0; 6];
        for row in 0..6 {
            stress[row] = (0..6)
                .map(|column| elasticity[row][column] * strain[column])
                .sum();
        }
        let material = element_materials[element_index];
        let equivalent = von_mises(stress);
        let plastic_strain = if let Some(yield_stress) = material.yield_stress_pa {
            if equivalent > yield_stress {
                let mean = (stress[0] + stress[1] + stress[2]) / 3.0;
                let scale = yield_stress / equivalent;
                for normal in &mut stress[..3] {
                    *normal = mean + (*normal - mean) * scale;
                }
                for shear in &mut stress[3..] {
                    *shear *= scale;
                }
                (equivalent - yield_stress)
                    / (3.0
                        * shear_modulus(
                            effective_modulus(material, time_step_s),
                            material.poisson_ratio,
                        ))
            } else {
                0.0
            }
        } else {
            0.0
        };
        von_mises_pa.push(von_mises(stress));
        stress_pa.push(stress);
        accumulated_plastic_strain.push(plastic_strain);
    }
    Ok(MechanicsResult {
        displacement_m,
        stress_pa,
        von_mises_pa,
        accumulated_plastic_strain,
        cg_iterations,
        relative_residual,
    })
}

fn effective_modulus(material: ElasticMaterial, time_step_s: f64) -> f64 {
    let Some(relaxation_time) = material.relaxation_time_s else {
        return material.young_modulus_pa;
    };
    let relaxed_fraction = material.equilibrium_modulus_fraction
        + (1.0 - material.equilibrium_modulus_fraction) * (-time_step_s / relaxation_time).exp();
    material.young_modulus_pa * relaxed_fraction
}

fn shear_modulus(young_modulus: f64, poisson_ratio: f64) -> f64 {
    young_modulus / (2.0 * (1.0 + poisson_ratio))
}

fn isotropic_matrix(young_modulus: f64, poisson_ratio: f64) -> [[f64; 6]; 6] {
    let shear = shear_modulus(young_modulus, poisson_ratio);
    let lambda =
        young_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio));
    let mut matrix = [[0.0; 6]; 6];
    for row in 0..3 {
        for column in 0..3 {
            matrix[row][column] = if row == column {
                lambda + 2.0 * shear
            } else {
                lambda
            };
        }
    }
    for component in 3..6 {
        matrix[component][component] = shear;
    }
    matrix
}

fn shape_gradients(
    mesh: &TetrahedralMesh,
    tetrahedron: [usize; 4],
) -> Result<[[f64; 3]; 4], FemError> {
    let origin = mesh.nodes[tetrahedron[0]];
    let mut jacobian = [[0.0; 3]; 3];
    for column in 0..3 {
        for row in 0..3 {
            jacobian[row][column] = mesh.nodes[tetrahedron[column + 1]][row] - origin[row];
        }
    }
    let determinant = determinant3(jacobian);
    if !determinant.is_finite() || determinant.abs() <= 1e-30 {
        return Err(FemError::InvalidPhysicsInput(
            "Вырожденный тетраэдр в механической сетке".into(),
        ));
    }
    let inverse = inverse3(jacobian, determinant);
    let mut gradients = [[0.0; 3]; 4];
    for node in 1..4 {
        gradients[node] = inverse[node - 1];
    }
    for axis in 0..3 {
        gradients[0][axis] = -(gradients[1][axis] + gradients[2][axis] + gradients[3][axis]);
    }
    Ok(gradients)
}

fn tetra_volume(mesh: &TetrahedralMesh, tetrahedron: [usize; 4]) -> Result<f64, FemError> {
    let origin = mesh.nodes[tetrahedron[0]];
    let mut jacobian = [[0.0; 3]; 3];
    for column in 0..3 {
        for row in 0..3 {
            jacobian[row][column] = mesh.nodes[tetrahedron[column + 1]][row] - origin[row];
        }
    }
    let volume = determinant3(jacobian).abs() / 6.0;
    if !volume.is_finite() || volume <= 0.0 {
        return Err(FemError::InvalidPhysicsInput(
            "Объём тетраэдра должен быть положительным".into(),
        ));
    }
    Ok(volume)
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

fn strain_displacement(gradients: &[[f64; 3]; 4]) -> [[f64; 12]; 6] {
    let mut b = [[0.0; 12]; 6];
    for node in 0..4 {
        let [dx, dy, dz] = gradients[node];
        let x = 3 * node;
        b[0][x] = dx;
        b[1][x + 1] = dy;
        b[2][x + 2] = dz;
        b[3][x] = dy;
        b[3][x + 1] = dx;
        b[4][x + 1] = dz;
        b[4][x + 2] = dy;
        b[5][x] = dz;
        b[5][x + 2] = dx;
    }
    b
}

fn von_mises(stress: [f64; 6]) -> f64 {
    let [xx, yy, zz, xy, yz, zx] = stress;
    (0.5 * ((xx - yy).powi(2) + (yy - zz).powi(2) + (zz - xx).powi(2))
        + 3.0 * (xy * xy + yz * yz + zx * zx))
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_tetrahedron() -> TetrahedralMesh {
        let length = 1e-6;
        TetrahedralMesh {
            shape: [4, 1, 1],
            x_coords: vec![0.0, length],
            y_coords: vec![0.0, length],
            z_coords: vec![0.0, length],
            nodes: vec![
                [0.0, 0.0, 0.0],
                [length, 0.0, 0.0],
                [0.0, length, 0.0],
                [0.0, 0.0, length],
            ],
            tetrahedra: vec![[0, 1, 2, 3]],
        }
    }

    #[test]
    fn clamped_tetrahedron_develops_thermal_chemical_stress() {
        let mesh = one_tetrahedron();
        let result = solve_thermoelasticity_tet(
            &mesh,
            &[ElasticMaterial {
                young_modulus_pa: 130e9,
                poisson_ratio: 0.28,
                thermal_expansion_per_k: 2.6e-6,
                reference_temperature_k: 300.0,
                chemical_expansion_strain: 0.01,
                relaxation_time_s: Some(10.0),
                equilibrium_modulus_fraction: 0.4,
                yield_stress_pa: Some(1e9),
            }],
            &[400.0; 4],
            &[0.2; 4],
            &[
                FixedDisplacement {
                    node: 0,
                    displacement_m: [0.0; 3],
                },
                FixedDisplacement {
                    node: 1,
                    displacement_m: [0.0; 3],
                },
                FixedDisplacement {
                    node: 2,
                    displacement_m: [0.0; 3],
                },
            ],
            1.0,
            1e-9,
            2000,
        )
        .unwrap();
        assert!(result.relative_residual <= 1e-9);
        assert!(result.von_mises_pa[0] > 0.0);
        assert!(result.displacement_m[3][2] > 0.0);
    }

    #[test]
    fn thermoelastic_cg_uses_gpu_csr_matvec_when_fp64_is_available() {
        let Some(_gpu) = crate::gpu::GpuRuntime::global().filter(|gpu| gpu.supports_f64()) else {
            return;
        };
        let mesh = one_tetrahedron();
        let result = solve_thermoelasticity_tet_gpu(
            &mesh,
            &[ElasticMaterial {
                young_modulus_pa: 130e9,
                poisson_ratio: 0.28,
                thermal_expansion_per_k: 2.6e-6,
                reference_temperature_k: 300.0,
                chemical_expansion_strain: 0.01,
                relaxation_time_s: None,
                equilibrium_modulus_fraction: 1.0,
                yield_stress_pa: None,
            }],
            &[400.0; 4],
            &[0.2; 4],
            &[
                FixedDisplacement {
                    node: 0,
                    displacement_m: [0.0; 3],
                },
                FixedDisplacement {
                    node: 1,
                    displacement_m: [0.0; 3],
                },
                FixedDisplacement {
                    node: 2,
                    displacement_m: [0.0; 3],
                },
            ],
            1.0,
            1e-8,
            2000,
        )
        .unwrap();
        assert!(result.relative_residual <= 1e-8);
        assert!(result.von_mises_pa[0].is_finite());
    }
}
