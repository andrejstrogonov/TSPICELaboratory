use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid3D {
    pub shape: [usize; 3],
    pub origin_m: [f64; 3],
    pub spacing_m: [f64; 3],
}

impl Grid3D {
    pub fn new(shape: [usize; 3], origin_m: [f64; 3], spacing_m: [f64; 3]) -> Result<Self, String> {
        if shape.iter().any(|size| *size < 2)
            || origin_m.iter().any(|value| !value.is_finite())
            || spacing_m
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || shape
                .iter()
                .try_fold(1usize, |count, size| count.checked_mul(*size))
                .is_none()
        {
            return Err("Некорректная равномерная 3D-сетка".into());
        }
        Ok(Self {
            shape,
            origin_m,
            spacing_m,
        })
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.shape[1] + y) * self.shape[2] + z
    }

    fn coordinates(&self, index: usize) -> [usize; 3] {
        let yz = self.shape[1] * self.shape[2];
        [
            index / yz,
            (index % yz) / self.shape[2],
            index % self.shape[2],
        ]
    }

    fn neighbors(&self, index: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let [x, y, z] = self.coordinates(index);
        let mut neighbors = Vec::with_capacity(6);
        for (axis, coordinate) in [x, y, z].into_iter().enumerate() {
            if coordinate > 0 {
                let mut adjacent = [x, y, z];
                adjacent[axis] -= 1;
                neighbors.push((axis, self.index(adjacent[0], adjacent[1], adjacent[2])));
            }
            if coordinate + 1 < self.shape[axis] {
                let mut adjacent = [x, y, z];
                adjacent[axis] += 1;
                neighbors.push((axis, self.index(adjacent[0], adjacent[1], adjacent[2])));
            }
        }
        neighbors.into_iter()
    }
}

#[derive(Debug, Clone)]
pub struct SparseFieldLevelSet {
    pub grid: Grid3D,
    signed_distance_m: Vec<f64>,
    active_indices: Vec<usize>,
    band_width_cells: usize,
}

impl SparseFieldLevelSet {
    pub fn new(
        grid: Grid3D,
        signed_distance_m: Vec<f64>,
        band_width_cells: usize,
    ) -> Result<Self, String> {
        if signed_distance_m.len() != grid.len()
            || signed_distance_m.iter().any(|value| !value.is_finite())
            || band_width_cells < 2
        {
            return Err("Поле уровня должно покрывать сетку и иметь конечные значения".into());
        }
        let mut level_set = Self {
            grid,
            signed_distance_m,
            active_indices: Vec::new(),
            band_width_cells,
        };
        level_set.reinitialize_fast_marching()?;
        Ok(level_set)
    }

    pub fn signed_distance_m(&self) -> &[f64] {
        &self.signed_distance_m
    }

    pub fn active_indices(&self) -> &[usize] {
        &self.active_indices
    }

    pub fn reinitialize_fast_marching(&mut self) -> Result<(), String> {
        let count = self.grid.len();
        let original = self.signed_distance_m.clone();
        let sign: Vec<f64> = original
            .iter()
            .map(|value| if *value < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let mut distance = vec![f64::INFINITY; count];
        let mut accepted = vec![false; count];
        let mut queue = BinaryHeap::new();

        for index in 0..count {
            if original[index] == 0.0 {
                distance[index] = 0.0;
                accepted[index] = true;
            }
        }
        for index in 0..count {
            for (axis, neighbor) in self.grid.neighbors(index) {
                if sign[index] == sign[neighbor] || original[index] == 0.0 {
                    continue;
                }
                let denominator = original[index].abs() + original[neighbor].abs();
                let fraction = if denominator > 0.0 {
                    original[index].abs() / denominator
                } else {
                    0.5
                };
                let seed_distance = self.grid.spacing_m[axis] * fraction;
                if seed_distance < distance[index] {
                    distance[index] = seed_distance;
                    accepted[index] = true;
                }
                let neighbor_distance = self.grid.spacing_m[axis] * (1.0 - fraction);
                if neighbor_distance < distance[neighbor] {
                    distance[neighbor] = neighbor_distance;
                    accepted[neighbor] = true;
                }
            }
        }
        if !accepted.iter().any(|value| *value) {
            return Err("Level set не содержит пересечения с нулевым уровнем".into());
        }

        for index in 0..count {
            if accepted[index] {
                for (_, neighbor) in self.grid.neighbors(index) {
                    if !accepted[neighbor] {
                        if let Some(candidate) =
                            update_distance(&self.grid, neighbor, &distance, &accepted)
                        {
                            if candidate < distance[neighbor] {
                                distance[neighbor] = candidate;
                                queue.push(QueueEntry {
                                    distance: candidate,
                                    index: neighbor,
                                });
                            }
                        }
                    }
                }
            }
        }
        while let Some(QueueEntry {
            distance: value,
            index,
        }) = queue.pop()
        {
            if accepted[index] || value > distance[index] {
                continue;
            }
            accepted[index] = true;
            for (_, neighbor) in self.grid.neighbors(index) {
                if !accepted[neighbor] {
                    if let Some(candidate) =
                        update_distance(&self.grid, neighbor, &distance, &accepted)
                    {
                        if candidate < distance[neighbor] {
                            distance[neighbor] = candidate;
                            queue.push(QueueEntry {
                                distance: candidate,
                                index: neighbor,
                            });
                        }
                    }
                }
            }
        }
        if distance.iter().any(|value| !value.is_finite()) {
            return Err("Fast Marching не достиг всей связной сетки".into());
        }
        self.signed_distance_m = distance
            .iter()
            .zip(sign)
            .map(|(distance, sign)| distance * sign)
            .collect();
        let band_width_m = self.band_width_cells as f64
            * self
                .grid
                .spacing_m
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
        self.active_indices = self
            .signed_distance_m
            .iter()
            .enumerate()
            .filter_map(|(index, value)| (value.abs() <= band_width_m).then_some(index))
            .collect();
        Ok(())
    }

    pub fn advance_sparse_field(
        &mut self,
        normal_velocity_m_s: &[f64],
        time_step_s: f64,
    ) -> Result<(), String> {
        if normal_velocity_m_s.len() != self.grid.len()
            || normal_velocity_m_s.iter().any(|value| !value.is_finite())
            || !time_step_s.is_finite()
            || time_step_s <= 0.0
        {
            return Err("Некорректные скорость фронта или временной шаг".into());
        }
        let max_velocity = normal_velocity_m_s
            .iter()
            .fold(0.0f64, |maximum, value| maximum.max(value.abs()));
        let min_spacing = self
            .grid
            .spacing_m
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if max_velocity * time_step_s > 0.45 * min_spacing {
            return Err("Нарушено CFL-ограничение sparse-field level set".into());
        }

        let previous = self.signed_distance_m.clone();
        for &index in &self.active_indices {
            let gradient =
                godunov_gradient(&self.grid, &previous, index, normal_velocity_m_s[index]);
            self.signed_distance_m[index] =
                previous[index] - time_step_s * normal_velocity_m_s[index] * gradient;
        }
        self.reinitialize_fast_marching()
    }

    pub fn advance_sparse_field_gpu(
        &mut self,
        normal_velocity_m_s: &[f64],
        time_step_s: f64,
    ) -> Result<(), String> {
        let gpu = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| "GPU недоступен для WENO5 level set".to_string())?;
        self.signed_distance_m = gpu.level_set_weno5_f32(
            self.grid.shape,
            self.grid.spacing_m,
            time_step_s,
            &self.signed_distance_m,
            normal_velocity_m_s,
        )?;
        self.signed_distance_m = gpu.reinitialize_level_set_eikonal_f32(
            self.grid.shape,
            self.grid.spacing_m,
            &self.signed_distance_m,
        )?;
        let band_width_m = self.band_width_cells as f64
            * self
                .grid
                .spacing_m
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
        self.active_indices = self
            .signed_distance_m
            .iter()
            .enumerate()
            .filter_map(|(index, value)| (value.abs() <= band_width_m).then_some(index))
            .collect();
        Ok(())
    }

    pub fn volume_m3(&self) -> f64 {
        self.signed_distance_m
            .iter()
            .filter(|value| **value < 0.0)
            .count() as f64
            * self.grid.spacing_m.iter().product::<f64>()
    }
}

#[derive(Clone, Copy)]
struct QueueEntry {
    distance: f64,
    index: usize,
}

impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits() && self.index == other.index
    }
}

impl Eq for QueueEntry {}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| self.index.cmp(&other.index))
    }
}

fn update_distance(
    grid: &Grid3D,
    index: usize,
    distances: &[f64],
    accepted: &[bool],
) -> Option<f64> {
    let coordinates = grid.coordinates(index);
    let mut axis_values = Vec::with_capacity(3);
    for axis in 0..3 {
        let mut minimum = f64::INFINITY;
        for direction in [-1isize, 1] {
            let coordinate = coordinates[axis] as isize + direction;
            if coordinate >= 0 && coordinate < grid.shape[axis] as isize {
                let mut neighbor = coordinates;
                neighbor[axis] = coordinate as usize;
                let neighbor_index = grid.index(neighbor[0], neighbor[1], neighbor[2]);
                if accepted[neighbor_index] {
                    minimum = minimum.min(distances[neighbor_index]);
                }
            }
        }
        if minimum.is_finite() {
            axis_values.push((minimum, grid.spacing_m[axis]));
        }
    }
    if axis_values.is_empty() {
        return None;
    }
    axis_values.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut candidate = axis_values[0].0 + axis_values[0].1;
    for used in 2..=axis_values.len() {
        let a = &axis_values[..used];
        let sum_inverse_h2 = a.iter().map(|(_, h)| 1.0 / (h * h)).sum::<f64>();
        let weighted_sum = a.iter().map(|(value, h)| value / (h * h)).sum::<f64>();
        let squared_sum = a
            .iter()
            .map(|(value, h)| value * value / (h * h))
            .sum::<f64>();
        let b = -2.0 * weighted_sum;
        let c = squared_sum - 1.0;
        let discriminant = (b * b - 4.0 * sum_inverse_h2 * c).max(0.0);
        candidate = (-b + discriminant.sqrt()) / (2.0 * sum_inverse_h2);
        if used == axis_values.len() || candidate <= axis_values[used].0 {
            break;
        }
    }
    Some(candidate)
}

fn godunov_gradient(grid: &Grid3D, field: &[f64], index: usize, velocity: f64) -> f64 {
    let [x, y, z] = grid.coordinates(index);
    let coordinates = [x, y, z];
    let mut sum = 0.0;
    for axis in 0..3 {
        let spacing = grid.spacing_m[axis];
        let mut lower = field[index];
        let mut upper = field[index];
        if coordinates[axis] > 0 {
            let mut adjacent = coordinates;
            adjacent[axis] -= 1;
            lower = field[grid.index(adjacent[0], adjacent[1], adjacent[2])];
        }
        if coordinates[axis] + 1 < grid.shape[axis] {
            let mut adjacent = coordinates;
            adjacent[axis] += 1;
            upper = field[grid.index(adjacent[0], adjacent[1], adjacent[2])];
        }
        let backward = (field[index] - lower) / spacing;
        let forward = (upper - field[index]) / spacing;
        let derivative = if velocity >= 0.0 {
            backward.max(0.0).powi(2).max((-forward).max(0.0).powi(2))
        } else {
            (-backward).max(0.0).powi(2).max(forward.max(0.0).powi(2))
        };
        sum += derivative;
    }
    sum.sqrt()
}

#[derive(Debug, Clone, Copy)]
pub struct LangmuirReaction {
    pub adsorption_rate_pa_s: f64,
    pub desorption_rate_s: f64,
    pub surface_reaction_rate_s: f64,
    pub desorption_activation_ev: f64,
    pub reaction_activation_ev: f64,
}

#[derive(Debug, Clone)]
pub struct SurfaceKinetics {
    pub reactions: Vec<LangmuirReaction>,
}

impl SurfaceKinetics {
    pub fn advance(
        &self,
        coverage: &[f64],
        partial_pressures_pa: &[f64],
        temperature_k: f64,
        time_step_s: f64,
    ) -> Result<Vec<f64>, String> {
        if coverage.len() != self.reactions.len()
            || partial_pressures_pa.len() != self.reactions.len()
            || coverage
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            || partial_pressures_pa
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            || !temperature_k.is_finite()
            || temperature_k <= 0.0
            || !time_step_s.is_finite()
            || time_step_s <= 0.0
            || self.reactions.iter().any(|reaction| {
                [
                    reaction.adsorption_rate_pa_s,
                    reaction.desorption_rate_s,
                    reaction.surface_reaction_rate_s,
                    reaction.desorption_activation_ev,
                    reaction.reaction_activation_ev,
                ]
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            })
        {
            return Err("Некорректное состояние или кинетические параметры поверхности".into());
        }
        const KB_EV_K: f64 = 8.617_333_262_145e-5;
        let mut next = coverage.to_vec();
        let mut derivative = vec![0.0; coverage.len()];
        let substeps = ((time_step_s
            * self
                .reactions
                .iter()
                .map(|reaction| {
                    reaction.desorption_rate_s
                        + reaction.surface_reaction_rate_s
                            * (-reaction.reaction_activation_ev / (KB_EV_K * temperature_k)).exp()
                })
                .fold(0.0f64, f64::max)
            / 0.2)
            .ceil() as usize)
            .clamp(1, 10_000);
        let dt = time_step_s / substeps as f64;
        for _ in 0..substeps {
            let vacant = (1.0 - next.iter().sum::<f64>()).max(0.0);
            for index in 0..next.len() {
                let reaction = self.reactions[index];
                let adsorption =
                    reaction.adsorption_rate_pa_s * partial_pressures_pa[index] * vacant;
                let desorption = reaction.desorption_rate_s
                    * (-reaction.desorption_activation_ev / (KB_EV_K * temperature_k)).exp()
                    * next[index];
                let surface_reaction = reaction.surface_reaction_rate_s
                    * (-reaction.reaction_activation_ev / (KB_EV_K * temperature_k)).exp()
                    * next[index];
                derivative[index] = adsorption - desorption - surface_reaction;
            }
            for index in 0..next.len() {
                next[index] = (next[index] + dt * derivative[index]).clamp(0.0, 1.0);
            }
            let total = next.iter().sum::<f64>();
            if total > 1.0 {
                for value in &mut next {
                    *value /= total;
                }
            }
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_marching_reinitializes_a_sphere_and_sparse_update_moves_front() {
        let grid = Grid3D::new([17, 17, 17], [-8e-9; 3], [1e-9; 3]).unwrap();
        let center = [0.0; 3];
        let phi = (0..grid.len())
            .map(|index| {
                let coordinates = grid.coordinates(index);
                let position = [
                    grid.origin_m[0] + coordinates[0] as f64 * grid.spacing_m[0],
                    grid.origin_m[1] + coordinates[1] as f64 * grid.spacing_m[1],
                    grid.origin_m[2] + coordinates[2] as f64 * grid.spacing_m[2],
                ];
                (0..3)
                    .map(|axis| (position[axis] - center[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    - 4e-9
            })
            .collect::<Vec<_>>();
        let mut level_set = SparseFieldLevelSet::new(grid, phi, 4).unwrap();
        let volume_before = level_set.volume_m3();
        assert!(!level_set.active_indices().is_empty());
        assert!(level_set
            .signed_distance_m()
            .iter()
            .all(|value| value.is_finite()));
        level_set
            .advance_sparse_field(&vec![-1e-9; grid.len()], 0.4)
            .unwrap();
        assert!(level_set.volume_m3() < volume_before);
    }

    #[test]
    fn langmuir_adsorption_increases_coverage_and_caps_total_sites() {
        let kinetics = SurfaceKinetics {
            reactions: vec![
                LangmuirReaction {
                    adsorption_rate_pa_s: 2.0,
                    desorption_rate_s: 0.0,
                    surface_reaction_rate_s: 0.0,
                    desorption_activation_ev: 0.0,
                    reaction_activation_ev: 0.0,
                };
                2
            ],
        };
        let next = kinetics
            .advance(&[0.1, 0.1], &[1.0, 1.0], 300.0, 0.1)
            .unwrap();
        assert!(next.iter().sum::<f64>() > 0.2);
        assert!(next.iter().sum::<f64>() <= 1.0);
    }

    #[test]
    fn gpu_weno5_level_set_path_advances_and_reinitializes_the_front() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let grid = Grid3D::new([7, 5, 5], [-3e-9, -2e-9, -2e-9], [1e-9; 3]).unwrap();
        let phi = (0..grid.len())
            .map(|index| {
                let [x, _, _] = grid.coordinates(index);
                (x as f64 - 3.0) * grid.spacing_m[0]
            })
            .collect::<Vec<_>>();
        let mut level_set = SparseFieldLevelSet::new(grid, phi, 3).unwrap();
        level_set
            .advance_sparse_field_gpu(&vec![-1e-9; grid.len()], 0.4)
            .unwrap();
        let front = grid.index(3, 2, 2);
        assert!(level_set.signed_distance_m()[front] > 0.0);
    }
}
