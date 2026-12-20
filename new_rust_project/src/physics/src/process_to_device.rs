use crate::tcad::UnstructuredMesh;

#[derive(Debug, Clone, PartialEq)]
pub struct ProcessMeshFields {
    pub vacancy_density_m3: Vec<f64>,
    pub donor_density_m3: Vec<f64>,
    pub acceptor_density_m3: Vec<f64>,
    /// Symmetric stress tensor components [xx, yy, zz, xy, yz, zx] in Pa.
    pub stress_pa: Vec<[f64; 6]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Microstructure {
    pub grain_id: Vec<u32>,
    pub grain_boundary: Vec<bool>,
    pub pore: Vec<bool>,
    pub measured_porosity: f64,
}

#[derive(Debug, Clone)]
struct KdNode {
    point: usize,
    axis: usize,
    left: Option<usize>,
    right: Option<usize>,
}

#[derive(Debug, Clone)]
struct KdTree {
    points: Vec<[f64; 3]>,
    nodes: Vec<KdNode>,
    root: Option<usize>,
}

impl KdTree {
    fn new(points: Vec<[f64; 3]>) -> Self {
        let mut tree = Self {
            points,
            nodes: Vec::new(),
            root: None,
        };
        let mut indices: Vec<usize> = (0..tree.points.len()).collect();
        tree.root = tree.build(&mut indices, 0);
        tree
    }

    fn build(&mut self, indices: &mut [usize], depth: usize) -> Option<usize> {
        if indices.is_empty() {
            return None;
        }
        let axis = depth % 3;
        indices.sort_unstable_by(|left, right| {
            self.points[*left][axis].total_cmp(&self.points[*right][axis])
        });
        let middle = indices.len() / 2;
        let point = indices[middle];
        let left = self.build(&mut indices[..middle], depth + 1);
        let right = self.build(&mut indices[middle + 1..], depth + 1);
        let node = self.nodes.len();
        self.nodes.push(KdNode {
            point,
            axis,
            left,
            right,
        });
        Some(node)
    }

    fn nearest_two(&self, query: [f64; 3]) -> Option<[(usize, f64); 2]> {
        if self.points.len() < 2 {
            return None;
        }
        let mut best = [(usize::MAX, f64::INFINITY); 2];
        self.nearest_recursive(self.root?, query, &mut best);
        Some(best)
    }

    fn nearest_recursive(&self, node_index: usize, query: [f64; 3], best: &mut [(usize, f64); 2]) {
        let node = &self.nodes[node_index];
        let point = self.points[node.point];
        let distance = squared_distance(point, query);
        if distance < best[0].1 {
            best[1] = best[0];
            best[0] = (node.point, distance);
        } else if distance < best[1].1 {
            best[1] = (node.point, distance);
        }
        let delta = query[node.axis] - point[node.axis];
        let (near, far) = if delta <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        if let Some(near) = near {
            self.nearest_recursive(near, query, best);
        }
        if delta * delta < best[1].1 {
            if let Some(far) = far {
                self.nearest_recursive(far, query, best);
            }
        }
    }

    fn within_radius(&self, query: [f64; 3], radius: f64, output: &mut Vec<usize>) {
        if let Some(root) = self.root {
            self.radius_recursive(root, query, radius * radius, output);
        }
    }

    fn radius_recursive(
        &self,
        node_index: usize,
        query: [f64; 3],
        radius_squared: f64,
        output: &mut Vec<usize>,
    ) {
        let node = &self.nodes[node_index];
        let point = self.points[node.point];
        if squared_distance(point, query) <= radius_squared {
            output.push(node.point);
        }
        let delta = query[node.axis] - point[node.axis];
        let (near, far) = if delta <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        if let Some(near) = near {
            self.radius_recursive(near, query, radius_squared, output);
        }
        if delta * delta <= radius_squared {
            if let Some(far) = far {
                self.radius_recursive(far, query, radius_squared, output);
            }
        }
    }
}

pub fn remap_conservative(
    source_mesh: &UnstructuredMesh,
    target_mesh: &UnstructuredMesh,
    field: &[f64],
) -> Result<Vec<f64>, String> {
    validate_mesh_field(source_mesh, field)?;
    target_mesh
        .validate()
        .map_err(|error| format!("Некорректная целевая сетка: {error}"))?;
    let source_volume = source_mesh
        .cell_volumes_m3
        .iter()
        .map(|value| *value as f64)
        .sum::<f64>();
    let target_volume = target_mesh
        .cell_volumes_m3
        .iter()
        .map(|value| *value as f64)
        .sum::<f64>();
    if (source_volume - target_volume).abs() > 1e-5 * source_volume.max(target_volume) {
        return Err("Исходная и целевая сетки имеют разные полные объёмы".into());
    }
    let source_points = source_mesh
        .cell_centres_m
        .iter()
        .map(|point| point.map(|value| value as f64))
        .collect();
    let tree = KdTree::new(source_points);
    let mut mapped = Vec::with_capacity(target_mesh.cell_volumes_m3.len());
    for point in &target_mesh.cell_centres_m {
        let nearest = tree
            .nearest_two(point.map(|value| value as f64))
            .ok_or_else(|| "Для remapping нужны минимум две исходные ячейки".to_string())?;
        let first = field[nearest[0].0];
        let second = field[nearest[1].0];
        let weight = if nearest[0].1 <= f64::MIN_POSITIVE {
            1.0
        } else {
            let first_weight = 1.0 / nearest[0].1;
            let second_weight = 1.0 / nearest[1].1.max(f64::MIN_POSITIVE);
            first_weight / (first_weight + second_weight)
        };
        mapped.push(weight * first + (1.0 - weight) * second);
    }
    let source_integral = field
        .iter()
        .zip(&source_mesh.cell_volumes_m3)
        .map(|(value, volume)| value * *volume as f64)
        .sum::<f64>();
    let target_integral = mapped
        .iter()
        .zip(&target_mesh.cell_volumes_m3)
        .map(|(value, volume)| value * *volume as f64)
        .sum::<f64>();
    if field.iter().all(|value| *value >= 0.0) && target_integral > f64::MIN_POSITIVE {
        let correction = source_integral / target_integral;
        for value in &mut mapped {
            *value *= correction;
        }
    } else {
        let uniform_correction = (source_integral - target_integral) / target_volume;
        for value in &mut mapped {
            *value += uniform_correction;
        }
    }
    if mapped.iter().any(|value| !value.is_finite()) {
        return Err("Remapping породил неконечные значения".into());
    }
    Ok(mapped)
}

pub fn remap_process_fields(
    source_mesh: &UnstructuredMesh,
    target_mesh: &UnstructuredMesh,
    fields: &ProcessMeshFields,
) -> Result<ProcessMeshFields, String> {
    let mut stress_pa = Vec::with_capacity(target_mesh.cell_volumes_m3.len());
    for component in 0..6 {
        let scalar = fields
            .stress_pa
            .iter()
            .map(|stress| stress[component])
            .collect::<Vec<_>>();
        let mapped = remap_conservative(source_mesh, target_mesh, &scalar)?;
        if stress_pa.is_empty() {
            stress_pa.resize(mapped.len(), [0.0; 6]);
        }
        for (cell, value) in mapped.into_iter().enumerate() {
            stress_pa[cell][component] = value;
        }
    }
    Ok(ProcessMeshFields {
        vacancy_density_m3: remap_conservative(
            source_mesh,
            target_mesh,
            &fields.vacancy_density_m3,
        )?,
        donor_density_m3: remap_conservative(source_mesh, target_mesh, &fields.donor_density_m3)?,
        acceptor_density_m3: remap_conservative(
            source_mesh,
            target_mesh,
            &fields.acceptor_density_m3,
        )?,
        stress_pa,
    })
}

fn validate_mesh_field(mesh: &UnstructuredMesh, field: &[f64]) -> Result<(), String> {
    mesh.validate()
        .map_err(|error| format!("Некорректная исходная сетка: {error}"))?;
    if field.len() != mesh.cell_volumes_m3.len()
        || field.iter().any(|value| !value.is_finite())
    {
        return Err("Поле должно иметь одно конечное значение на ячейку".into());
    }
    Ok(())
}

pub fn generate_polycrystal(
    mesh: &UnstructuredMesh,
    grain_count: usize,
    grain_boundary_width_m: f64,
    porosity: f64,
    mean_pore_radius_m: f64,
    seed: u64,
) -> Result<Microstructure, String> {
    mesh.validate()
        .map_err(|error| format!("Некорректная сетка микроструктуры: {error}"))?;
    let cells = mesh.cell_volumes_m3.len();
    if grain_count < 2
        || grain_count > cells
        || !grain_boundary_width_m.is_finite()
        || grain_boundary_width_m < 0.0
        || !porosity.is_finite()
        || !(0.0..0.8).contains(&porosity)
        || !mean_pore_radius_m.is_finite()
        || mean_pore_radius_m <= 0.0
    {
        return Err("Некорректные параметры генератора зёрен/пористости".into());
    }
    let points = mesh
        .cell_centres_m
        .iter()
        .map(|point| point.map(|value| value as f64))
        .collect::<Vec<_>>();
    let mut rng = GrainRng(seed);
    let mut order: Vec<usize> = (0..cells).collect();
    for index in (1..cells).rev() {
        let swap = (rng.uniform() * (index + 1) as f64) as usize;
        order.swap(index, swap);
    }
    let seed_indices = &order[..grain_count];
    let grain_tree = KdTree::new(
        seed_indices
            .iter()
            .map(|index| points[*index])
            .collect::<Vec<_>>(),
    );
    let cell_tree = KdTree::new(points.clone());
    let mut grain_id = Vec::with_capacity(cells);
    let mut grain_boundary = Vec::with_capacity(cells);
    for point in &points {
        let nearest = grain_tree
            .nearest_two(*point)
            .ok_or_else(|| "Недостаточно центров зёрен".to_string())?;
        grain_id.push(nearest[0].0 as u32);
        let boundary = nearest[1].1.sqrt() - nearest[0].1.sqrt() <= grain_boundary_width_m;
        grain_boundary.push(boundary);
    }

    let total_volume = mesh
        .cell_volumes_m3
        .iter()
        .map(|volume| *volume as f64)
        .sum::<f64>();
    let target_pore_volume = porosity * total_volume;
    let mut pore = vec![false; cells];
    let mut pore_volume = 0.0;
    if target_pore_volume > 0.0 {
        let mut attempts = 0usize;
        while pore_volume < target_pore_volume && attempts < cells.saturating_mul(20).max(100) {
            attempts += 1;
            let centre = points[(rng.uniform() * cells as f64) as usize % cells];
            let radius = mean_pore_radius_m * (0.5 + rng.uniform());
            let mut candidates = Vec::new();
            cell_tree.within_radius(centre, radius, &mut candidates);
            for candidate in candidates {
                if !pore[candidate] {
                    pore[candidate] = true;
                    pore_volume += mesh.cell_volumes_m3[candidate] as f64;
                }
            }
        }
    }
    let measured_porosity = pore_volume / total_volume;
    Ok(Microstructure {
        grain_id,
        grain_boundary,
        pore,
        measured_porosity,
    })
}

fn squared_distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    (0..3)
        .map(|axis| (left[axis] - right[axis]).powi(2))
        .sum()
}

struct GrainRng(u64);

impl GrainRng {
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
    use crate::tcad::{MeshDimension, MeshFace};

    fn mesh() -> UnstructuredMesh {
        let mut centres = Vec::new();
        let mut volumes = Vec::new();
        for x in 0..4 {
            for y in 0..4 {
                centres.push([x as f32 + 0.5, y as f32 + 0.5, 0.5]);
                volumes.push(1.0);
            }
        }
        let mut faces = Vec::new();
        for cell in 0..centres.len() {
            faces.push(MeshFace {
                area_normal_m2: [0.0, 0.0, 1.0],
                centre_m: centres[cell],
                owner: cell as u32,
                neighbour: None,
                owner_distance_m: 0.5,
                neighbour_distance_m: 0.0,
                boundary_id: Some(1),
            });
        }
        UnstructuredMesh::from_faces(MeshDimension::TwoD, centres, volumes, faces).unwrap()
    }

    #[test]
    fn remap_preserves_integrated_charge_on_different_cell_counts() {
        let source = mesh();
        let target_centres: Vec<[f32; 3]> = (0..32)
            .map(|index| {
                [
                    (index % 8) as f32 * 0.5 + 0.25,
                    (index / 8) as f32 + 0.5,
                    0.5,
                ]
            })
            .collect();
        let target = UnstructuredMesh::from_faces(
            MeshDimension::TwoD,
            target_centres.clone(),
            vec![0.5; 32],
            (0..32)
                .map(|cell| MeshFace {
                    area_normal_m2: [0.0, 0.0, 1.0],
                    centre_m: target_centres[cell],
                    owner: cell as u32,
                    neighbour: None,
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                })
                .collect(),
        )
        .unwrap();
        let source_field: Vec<f64> = (1..=16).map(|value| value as f64).collect();
        let mapped = remap_conservative(&source, &target, &source_field).unwrap();
        let before = source_field.iter().sum::<f64>();
        let after = mapped.iter().map(|value| value * 0.5).sum::<f64>();
        assert!((before - after).abs() < 1e-10);
    }

    #[test]
    fn voronoi_microstructure_is_reproducible() {
        let mesh = mesh();
        let first = generate_polycrystal(&mesh, 4, 0.2, 0.05, 0.8, 41).unwrap();
        let second = generate_polycrystal(&mesh, 4, 0.2, 0.05, 0.8, 41).unwrap();
        assert_eq!(first, second);
        assert!(first.grain_id.iter().any(|grain| *grain > 0));
        assert!(first.pore.iter().any(|value| *value));
    }
}
