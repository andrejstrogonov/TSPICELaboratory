//! Device-independent finite-volume TCAD problem description.

pub mod linear;
pub mod mna;
pub mod trajectory;

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshDimension {
    TwoD,
    ThreeD,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeshFace {
    /// Face normal-area vector, oriented from owner toward neighbour (or outward).
    pub area_normal_m2: [f32; 3],
    /// Geometric face centroid used by conservative mesh adaptation.
    pub centre_m: [f32; 3],
    pub owner: u32,
    pub neighbour: Option<u32>,
    pub owner_distance_m: f32,
    pub neighbour_distance_m: f32,
    pub boundary_id: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnstructuredMesh {
    pub dimension: MeshDimension,
    pub cell_centres_m: Vec<[f32; 3]>,
    pub cell_volumes_m3: Vec<f32>,
    pub faces: Vec<MeshFace>,
    /// CSR incidence. A negative face reference means the cell is the neighbour.
    pub cell_face_offsets: Vec<u32>,
    pub cell_face_refs: Vec<i32>,
    parent_mesh: Option<Box<UnstructuredMesh>>,
    parent_cell_map: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct DielectricTensor {
    pub relative_permittivity: [[f32; 3]; 3],
}

impl DielectricTensor {
    pub fn isotropic(epsilon_r: f32) -> Self {
        Self {
            relative_permittivity: [
                [epsilon_r, 0.0, 0.0],
                [0.0, epsilon_r, 0.0],
                [0.0, 0.0, epsilon_r],
            ],
        }
    }

    fn validate(&self) -> Result<(), TcadError> {
        let e = &self.relative_permittivity;
        if e.iter().flatten().any(|value| !value.is_finite())
            || (e[0][1] - e[1][0]).abs() > 1e-5
            || (e[0][2] - e[2][0]).abs() > 1e-5
            || (e[1][2] - e[2][1]).abs() > 1e-5
        {
            return Err(TcadError::InvalidModel(
                "Диэлектрический тензор должен быть конечным и симметричным".into(),
            ));
        }
        let minor2 = e[0][0] * e[1][1] - e[0][1] * e[1][0];
        let determinant = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
            - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
            + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
        if e[0][0] <= 0.0 || minor2 <= 0.0 || determinant <= 0.0 {
            return Err(TcadError::InvalidModel(
                "Диэлектрический тензор должен быть положительно определён".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct CellMaterial {
    pub dielectric: DielectricTensor,
    pub fixed_charge_c_m3: f32,
    pub thermal_conductivity_w_mk: f32,
    pub volumetric_heat_capacity_j_m3k: f32,
}

#[derive(Debug, Clone, Copy)]
pub enum TransportModel {
    DriftDiffusion {
        reference_mobility_m2_vs: f32,
        field_saturation_v_m: f32,
        doping_degradation_m3: f32,
        surface_scattering: f32,
        defect_scattering: f32,
    },
    MottVariableRangeHopping {
        localization_length_m: f32,
        characteristic_temperature_k: f32,
        prefactor_s_m: f32,
    },
    PooleFrenkel {
        zero_field_conductivity_s_m: f32,
        field_coefficient_sqrt_m_v: f32,
    },
    MottGurneyIonic {
        attempt_mobility_m2_vs: f32,
        activation_energy_ev: f32,
        field_coefficient_m_v: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeciesKind {
    Electron,
    Hole,
    Ion,
}

#[derive(Debug, Clone)]
pub struct Species {
    pub name: String,
    pub kind: SpeciesKind,
    pub charge_number: i32,
    pub diffusion_m2_s: f32,
    /// Effective mass enables the GPU density-gradient correction for carriers.
    pub quantum_effective_mass_kg: Option<f32>,
    /// Enables the carrier-energy equation and carrier-to-lattice relaxation.
    pub carrier_energy_relaxation_time_s: Option<f32>,
    pub initial_density_m3: Vec<f32>,
    pub model: TransportModel,
}

#[derive(Debug, Clone)]
pub enum BoundaryCondition {
    OhmicContact {
        potential_v: f32,
        species_density_m3: Vec<f32>,
    },
    SchottkyContact {
        potential_v: f32,
        barrier_height_ev: f32,
        image_force_lowering: bool,
        vacancy_barrier_coefficient_ev: f32,
        species_density_m3: Vec<f32>,
    },
    TunnelingContact {
        potential_v: f32,
        species_density_m3: Vec<f32>,
        model: TunnelingModel,
    },
    BlockingIons,
    ReactiveIon {
        species_index: usize,
        surface_rate_m_s: f32,
        equilibrium_density_m3: f32,
    },
    ThermalDirichlet {
        temperature_k: f32,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum TunnelingModel {
    Direct {
        barrier_height_ev: f32,
        thickness_m: f32,
        effective_mass_kg: f32,
    },
    FowlerNordheim {
        barrier_height_ev: f32,
        effective_mass_kg: f32,
    },
    TrapAssisted {
        trap_index: usize,
        attempt_velocity_m_s: f32,
        characteristic_field_v_m: f32,
    },
}

#[derive(Debug, Clone)]
pub struct TrapModel {
    pub name: String,
    pub electron_species: usize,
    pub hole_species: usize,
    pub density_m3: Vec<f32>,
    pub energy_level_ev: f32,
    pub electron_capture_m3_s: f32,
    pub hole_capture_m3_s: f32,
    pub electron_emission_s: f32,
    pub hole_emission_s: f32,
    pub empty_charge_number: i32,
    pub occupied_charge_number: i32,
}

#[derive(Debug, Clone)]
pub struct TcadProblem {
    pub mesh: UnstructuredMesh,
    pub cell_materials: Vec<CellMaterial>,
    pub species: Vec<Species>,
    pub traps: Vec<TrapModel>,
    pub boundaries: HashMap<u32, BoundaryCondition>,
}

#[derive(Debug, Clone)]
pub struct TcadState {
    pub potential_v: Vec<f32>,
    /// One density field per species, each with one value per cell.
    pub species_density_m3: Vec<Vec<f32>>,
    pub lattice_temperature_k: Vec<f32>,
    pub electron_temperature_k: Vec<f32>,
    pub hole_temperature_k: Vec<f32>,
    /// One fractional occupancy field per trap model.
    pub trap_occupancy: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct TcadStep {
    pub duration_s: f32,
    pub previous_species_density_m3: Vec<Vec<f32>>,
    pub species_sources_m3_s: Vec<Vec<f32>>,
    pub previous_lattice_temperature_k: Vec<f32>,
    pub previous_electron_temperature_k: Vec<f32>,
    pub previous_hole_temperature_k: Vec<f32>,
    pub previous_trap_occupancy: Vec<Vec<f32>>,
    pub heat_sources_w_m3: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TcadResidual {
    pub poisson_c: Vec<f32>,
    /// One conservative continuity residual [particles/s] per species and cell.
    pub continuity_particles_s: Vec<Vec<f32>>,
    /// Lattice heat-balance residual [W] per cell.
    pub lattice_heat_w: Vec<f32>,
    /// Electron and hole energy-balance residuals [W] per cell.
    pub electron_energy_w: Vec<f32>,
    pub hole_energy_w: Vec<f32>,
    /// One conservative occupancy residual [traps/s] per trap model and cell.
    pub trap_occupancy_particles_s: Vec<Vec<f32>>,
    /// Net conventional current flowing out through each electrical contact [A].
    pub terminal_currents_a: std::collections::HashMap<u32, f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TcadRefinementPlan {
    pub indicators: Vec<f32>,
    pub marked_cell_indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct CoupledNewtonConfig {
    pub max_iterations: u32,
    pub residual_tolerance: f32,
    pub linear_tolerance: f32,
    pub krylov_restart: usize,
    pub krylov_max_iterations: usize,
    pub damping: f32,
    pub temperature_floor_k: f32,
}

impl Default for CoupledNewtonConfig {
    fn default() -> Self {
        Self {
            max_iterations: 40,
            residual_tolerance: 1e-5,
            linear_tolerance: 1e-3,
            krylov_restart: 24,
            krylov_max_iterations: 120,
            damping: 0.7,
            temperature_floor_k: 50.0,
        }
    }
}

pub trait TcadPreconditioner {
    fn apply(&self, residual: &[f32], iteration: usize) -> Result<Vec<f32>, TcadError>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityTcadPreconditioner;

impl TcadPreconditioner for IdentityTcadPreconditioner {
    fn apply(&self, residual: &[f32], _iteration: usize) -> Result<Vec<f32>, TcadError> {
        Ok(residual.to_vec())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledNewtonReport {
    pub iterations: u32,
    pub initial_residual_norm: f32,
    pub final_residual_norm: f32,
    pub final_update_norm: f32,
    pub converged: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum CircuitVoltageSource {
    Dc {
        voltage_v: f32,
    },
    Pulse {
        low_v: f32,
        high_v: f32,
        delay_s: f32,
        rise_s: f32,
        fall_s: f32,
        width_s: f32,
        period_s: f32,
    },
}

impl CircuitVoltageSource {
    pub(crate) fn voltage_at(self, time_s: f32) -> f32 {
        match self {
            Self::Dc { voltage_v } => voltage_v,
            Self::Pulse {
                low_v,
                high_v,
                delay_s,
                rise_s,
                fall_s,
                width_s,
                period_s,
            } => {
                if time_s < delay_s {
                    return low_v;
                }
                let phase = (time_s - delay_s) % period_s;
                if phase < rise_s {
                    low_v + (high_v - low_v) * phase / rise_s
                } else if phase < rise_s + width_s {
                    high_v
                } else if phase < rise_s + width_s + fall_s {
                    high_v - (high_v - low_v) * (phase - rise_s - width_s) / fall_s
                } else {
                    low_v
                }
            }
        }
    }

    pub(crate) fn validate(self) -> Result<(), TcadError> {
        match self {
            Self::Dc { voltage_v } if voltage_v.is_finite() => Ok(()),
            Self::Pulse {
                low_v,
                high_v,
                delay_s,
                rise_s,
                fall_s,
                width_s,
                period_s,
            } if [low_v, high_v, delay_s, rise_s, fall_s, width_s, period_s]
                .iter()
                .all(|value| value.is_finite())
                && delay_s >= 0.0
                && rise_s > 0.0
                && fall_s > 0.0
                && width_s >= 0.0
                && period_s > rise_s + width_s + fall_s =>
            {
                Ok(())
            }
            _ => Err(TcadError::InvalidModel(
                "Некорректный источник напряжения Mixed-Mode".into(),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
/// Thevenin source, series compliance resistor, and shunt capacitor on one TCAD contact.
pub struct MixedModeConfig {
    pub boundary_id: u32,
    pub source: CircuitVoltageSource,
    pub series_resistance_ohm: f32,
    pub shunt_capacitance_f: f32,
    pub previous_terminal_voltage_v: f32,
    pub current_limit_a: Option<f32>,
    pub time_s: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedModeReport {
    pub newton: CoupledNewtonReport,
    pub terminal_voltage_v: f32,
    pub terminal_current_a: f32,
    pub source_current_a: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TcadError {
    InvalidMesh(String),
    InvalidModel(String),
    InvalidState(String),
    Gpu(String),
}

impl std::fmt::Display for TcadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMesh(message)
            | Self::InvalidModel(message)
            | Self::InvalidState(message)
            | Self::Gpu(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TcadError {}

fn vector_dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

pub(crate) fn vector_norm(vector: &[f32]) -> f32 {
    vector_dot(vector, vector).sqrt()
}

pub(crate) fn fgmres<F>(
    rhs: &[f32],
    restart: usize,
    max_iterations: usize,
    relative_tolerance: f32,
    preconditioner: &dyn TcadPreconditioner,
    mut apply_operator: F,
) -> Result<Vec<f32>, TcadError>
where
    F: FnMut(&[f32]) -> Result<Vec<f32>, TcadError>,
{
    if rhs.is_empty()
        || restart == 0
        || max_iterations == 0
        || !relative_tolerance.is_finite()
        || relative_tolerance <= 0.0
        || rhs.iter().any(|value| !value.is_finite())
    {
        return Err(TcadError::InvalidState(
            "Некорректные параметры FGMRES".into(),
        ));
    }
    let n = rhs.len();
    let restart = restart.min(n);
    let rhs_norm = vector_norm(rhs);
    if rhs_norm <= f32::MIN_POSITIVE {
        return Ok(vec![0.0; n]);
    }

    let mut solution = vec![0.0; n];
    let mut residual = rhs.to_vec();
    let mut total_iterations = 0usize;
    while total_iterations < max_iterations {
        let beta = vector_norm(&residual);
        if beta <= relative_tolerance * rhs_norm {
            return Ok(solution);
        }
        let cycle_size = restart.min(max_iterations - total_iterations);
        let mut basis = Vec::with_capacity(cycle_size + 1);
        let mut preconditioned = Vec::with_capacity(cycle_size);
        basis.push(
            residual
                .iter()
                .map(|value| value / beta)
                .collect::<Vec<_>>(),
        );
        let mut hessenberg = vec![0.0f32; (cycle_size + 1) * cycle_size];
        let mut cosine = vec![0.0f32; cycle_size];
        let mut sine = vec![0.0f32; cycle_size];
        let mut projected_rhs = vec![0.0f32; cycle_size + 1];
        projected_rhs[0] = beta;
        let mut used = 0usize;

        for column in 0..cycle_size {
            let z = preconditioner.apply(&basis[column], total_iterations)?;
            if z.len() != n || z.iter().any(|value| !value.is_finite()) {
                return Err(TcadError::InvalidState(
                    "FGMRES предобуславливатель вернул неверный вектор".into(),
                ));
            }
            let mut work = apply_operator(&z)?;
            if work.len() != n || work.iter().any(|value| !value.is_finite()) {
                return Err(TcadError::Gpu(
                    "JFNK произведение Jv вернуло неверный вектор".into(),
                ));
            }
            preconditioned.push(z);

            for row in 0..=column {
                let projection = vector_dot(&work, &basis[row]);
                hessenberg[row * cycle_size + column] = projection;
                for (value, basis_value) in work.iter_mut().zip(&basis[row]) {
                    *value -= projection * basis_value;
                }
            }
            let next_norm = vector_norm(&work);
            hessenberg[(column + 1) * cycle_size + column] = next_norm;
            if next_norm > f32::MIN_POSITIVE {
                basis.push(work.iter().map(|value| value / next_norm).collect());
            } else {
                basis.push(vec![0.0; n]);
            }

            for rotation in 0..column {
                let upper = hessenberg[rotation * cycle_size + column];
                let lower = hessenberg[(rotation + 1) * cycle_size + column];
                hessenberg[rotation * cycle_size + column] =
                    cosine[rotation] * upper + sine[rotation] * lower;
                hessenberg[(rotation + 1) * cycle_size + column] =
                    -sine[rotation] * upper + cosine[rotation] * lower;
            }
            let diagonal = hessenberg[column * cycle_size + column];
            let subdiagonal = hessenberg[(column + 1) * cycle_size + column];
            let magnitude = diagonal.hypot(subdiagonal);
            if magnitude <= f32::MIN_POSITIVE {
                cosine[column] = 1.0;
                sine[column] = 0.0;
            } else {
                cosine[column] = diagonal / magnitude;
                sine[column] = subdiagonal / magnitude;
            }
            hessenberg[column * cycle_size + column] =
                cosine[column] * diagonal + sine[column] * subdiagonal;
            hessenberg[(column + 1) * cycle_size + column] = 0.0;
            let projected = projected_rhs[column];
            projected_rhs[column] = cosine[column] * projected;
            projected_rhs[column + 1] = -sine[column] * projected;
            used = column + 1;
            total_iterations += 1;
            if projected_rhs[column + 1].abs() <= relative_tolerance * rhs_norm
                || next_norm <= f32::MIN_POSITIVE
                || total_iterations >= max_iterations
            {
                break;
            }
        }

        let mut coefficients = projected_rhs[..used].to_vec();
        for reverse in 0..used {
            let row = used - reverse - 1;
            let mut value = coefficients[row];
            for column in row + 1..used {
                value -= hessenberg[row * cycle_size + column] * coefficients[column];
            }
            let diagonal = hessenberg[row * cycle_size + row];
            if diagonal.abs() <= f32::MIN_POSITIVE {
                return Err(TcadError::Gpu(format!(
                    "FGMRES Hessenberg-матрица вырождена: row={row}, rhs={value}, h={hessenberg:?}"
                )));
            }
            coefficients[row] = value / diagonal;
        }
        for column in 0..used {
            for (value, direction) in solution.iter_mut().zip(&preconditioned[column]) {
                *value += coefficients[column] * direction;
            }
        }

        let applied = apply_operator(&solution)?;
        residual = rhs
            .iter()
            .zip(applied)
            .map(|(right, left)| right - left)
            .collect();
        if vector_norm(&residual) <= relative_tolerance * rhs_norm {
            return Ok(solution);
        }
    }
    Err(TcadError::Gpu(format!(
        "FGMRES не достиг допуска {relative_tolerance} за {max_iterations} итераций"
    )))
}

impl UnstructuredMesh {
    pub fn from_faces(
        dimension: MeshDimension,
        cell_centres_m: Vec<[f32; 3]>,
        cell_volumes_m3: Vec<f32>,
        faces: Vec<MeshFace>,
    ) -> Result<Self, TcadError> {
        if faces.len() > i32::MAX as usize {
            return Err(TcadError::InvalidMesh(
                "Слишком много граней для CSR-индексов".into(),
            ));
        }
        let mut incidence = vec![Vec::<i32>::new(); cell_volumes_m3.len()];
        for (face_index, face) in faces.iter().enumerate() {
            let owner = face.owner as usize;
            if owner >= incidence.len() {
                return Err(TcadError::InvalidMesh(format!(
                    "Грань {face_index} ссылается на отсутствующую owner-ячейку"
                )));
            }
            incidence[owner].push(face_index as i32);
            if let Some(neighbour) = face.neighbour {
                let neighbour = neighbour as usize;
                if neighbour >= incidence.len() {
                    return Err(TcadError::InvalidMesh(format!(
                        "Грань {face_index} ссылается на отсутствующую neighbour-ячейку"
                    )));
                }
                incidence[neighbour].push(-((face_index as i32) + 1));
            }
        }
        let mut cell_face_offsets = Vec::with_capacity(incidence.len() + 1);
        let mut cell_face_refs = Vec::new();
        cell_face_offsets.push(0);
        for cell_faces in incidence {
            cell_face_refs.extend(cell_faces);
            cell_face_offsets.push(cell_face_refs.len() as u32);
        }
        let mesh = Self {
            dimension,
            cell_centres_m,
            cell_volumes_m3,
            faces,
            cell_face_offsets,
            cell_face_refs,
            parent_mesh: None,
            parent_cell_map: None,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    pub fn validate(&self) -> Result<(), TcadError> {
        let cells = self.cell_volumes_m3.len();
        if cells == 0
            || self.cell_centres_m.len() != cells
            || self
                .cell_volumes_m3
                .iter()
                .any(|volume| !volume.is_finite() || *volume <= 0.0)
            || self
                .cell_centres_m
                .iter()
                .flatten()
                .any(|value| !value.is_finite())
        {
            return Err(TcadError::InvalidMesh(
                "Сетка должна содержать конечные координаты центров и положительные объёмы".into(),
            ));
        }
        if self.cell_face_offsets.len() != cells + 1
            || self.cell_face_offsets.first() != Some(&0)
            || self.cell_face_offsets.last().copied() != Some(self.cell_face_refs.len() as u32)
            || self
                .cell_face_offsets
                .windows(2)
                .any(|range| range[0] > range[1])
        {
            return Err(TcadError::InvalidMesh(
                "Некорректный CSR списка граней ячеек".into(),
            ));
        }
        for (face_index, face) in self.faces.iter().enumerate() {
            let normal_area = face
                .area_normal_m2
                .iter()
                .map(|value| value * value)
                .sum::<f32>();
            if face.owner as usize >= cells
                || face
                    .neighbour
                    .map(|cell| cell as usize >= cells)
                    .unwrap_or(false)
                || face.neighbour == Some(face.owner)
                || !normal_area.is_finite()
                || normal_area <= 0.0
                || face.centre_m.iter().any(|value| !value.is_finite())
                || !face.owner_distance_m.is_finite()
                || face.owner_distance_m <= 0.0
                || (face.neighbour.is_some()
                    && (!face.neighbour_distance_m.is_finite() || face.neighbour_distance_m <= 0.0))
            {
                return Err(TcadError::InvalidMesh(format!(
                    "Некорректная геометрия грани {face_index}"
                )));
            }
            if face.neighbour.is_none() != face.boundary_id.is_some() {
                return Err(TcadError::InvalidMesh(format!(
                    "Граница грани {face_index} должна иметь boundary_id, а внутренняя грань — нет"
                )));
            }
        }
        let mut incidence_count = vec![0u8; self.faces.len()];
        for cell in 0..cells {
            for &face_ref in &self.cell_face_refs
                [self.cell_face_offsets[cell] as usize..self.cell_face_offsets[cell + 1] as usize]
            {
                let face_index = if face_ref < 0 {
                    face_ref.unsigned_abs().saturating_sub(1) as usize
                } else {
                    face_ref as usize
                };
                let Some(face) = self.faces.get(face_index) else {
                    return Err(TcadError::InvalidMesh(
                        "CSR содержит ссылку на отсутствующую грань".into(),
                    ));
                };
                let is_owner = face_ref >= 0;
                if (is_owner && face.owner as usize != cell)
                    || (!is_owner && face.neighbour.map(|n| n as usize) != Some(cell))
                {
                    return Err(TcadError::InvalidMesh(
                        "Ориентация CSR-грани не соответствует owner/neighbour".into(),
                    ));
                }
                incidence_count[face_index] = incidence_count[face_index].saturating_add(1);
            }
        }
        for (face_index, face) in self.faces.iter().enumerate() {
            let expected = if face.neighbour.is_some() { 2 } else { 1 };
            if incidence_count[face_index] != expected {
                return Err(TcadError::InvalidMesh(format!(
                    "Грань {face_index} должна встречаться в CSR {expected} раз(а)"
                )));
            }
        }
        Ok(())
    }

    pub fn refine_marked_2d(&self, marked_cells: &[bool]) -> Result<(Self, Vec<usize>), TcadError> {
        self.validate()?;
        if marked_cells.len() != self.cell_volumes_m3.len() {
            return Err(TcadError::InvalidMesh(
                "AMR-маска должна содержать флаг для каждой ячейки".into(),
            ));
        }
        if !marked_cells.iter().any(|marked| *marked) {
            return Ok((self.clone(), (0..marked_cells.len()).collect()));
        }
        if self.dimension != MeshDimension::TwoD {
            return Err(TcadError::InvalidMesh(
                "Геометрическое AMR пока поддерживает только 2D-сетки".into(),
            ));
        }

        #[derive(Clone, Copy)]
        struct Edge {
            face: usize,
            endpoints: [[f32; 3]; 2],
            angle: f32,
            length: f32,
        }

        let distance = |a: [f32; 3], b: [f32; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let mut cell_centres_m = Vec::new();
        let mut cell_volumes_m3 = Vec::new();
        let mut parent_cells = Vec::new();
        let mut unrefined_cell = vec![None; marked_cells.len()];
        let mut refined_face_cell = vec![HashMap::<usize, u32>::new(); marked_cells.len()];
        let mut faces = Vec::new();

        for cell in 0..marked_cells.len() {
            let centre = self.cell_centres_m[cell];
            if !marked_cells[cell] {
                let new_cell = cell_centres_m.len() as u32;
                unrefined_cell[cell] = Some(new_cell);
                cell_centres_m.push(centre);
                cell_volumes_m3.push(self.cell_volumes_m3[cell]);
                parent_cells.push(cell);
                continue;
            }

            let mut edges = Vec::new();
            let first = self.cell_face_offsets[cell] as usize;
            let last = self.cell_face_offsets[cell + 1] as usize;
            for &face_ref in &self.cell_face_refs[first..last] {
                let face_index = if face_ref < 0 {
                    face_ref.unsigned_abs().saturating_sub(1) as usize
                } else {
                    face_ref as usize
                };
                let face = &self.faces[face_index];
                let area = face.area_normal_m2;
                if area[2].abs() > 1e-5 {
                    return Err(TcadError::InvalidMesh(
                        "2D AMR требует граней в плоскости XY".into(),
                    ));
                }
                let sign = if face_ref >= 0 { 1.0 } else { -1.0 };
                let outward_x = sign * area[0];
                let outward_y = sign * area[1];
                let length = (area[0] * area[0] + area[1] * area[1]).sqrt();
                let midpoint = face.centre_m;
                let tangent = [-outward_y / length, outward_x / length];
                let half_length = length * 0.5;
                let endpoints = [
                    [
                        midpoint[0] - tangent[0] * half_length,
                        midpoint[1] - tangent[1] * half_length,
                        midpoint[2],
                    ],
                    [
                        midpoint[0] + tangent[0] * half_length,
                        midpoint[1] + tangent[1] * half_length,
                        midpoint[2],
                    ],
                ];
                edges.push(Edge {
                    face: face_index,
                    endpoints,
                    angle: (midpoint[1] - centre[1]).atan2(midpoint[0] - centre[0]),
                    length,
                });
            }
            if edges.len() < 3 {
                return Err(TcadError::InvalidMesh(format!(
                    "Нельзя геометрически разделить ячейку {cell}: нужно не менее трёх рёбер"
                )));
            }
            edges.sort_by(|left, right| left.angle.total_cmp(&right.angle));
            let max_edge = edges.iter().map(|edge| edge.length).fold(0.0, f32::max);
            let tolerance = max_edge * 1e-3;
            let mut vertices = Vec::with_capacity(edges.len());
            for index in 0..edges.len() {
                let current = edges[index].endpoints;
                let next = edges[(index + 1) % edges.len()].endpoints;
                let mut closest = (f32::INFINITY, current[0], next[0]);
                for a in current {
                    for b in next {
                        let separation = distance(a, b);
                        if separation < closest.0 {
                            closest = (separation, a, b);
                        }
                    }
                }
                if closest.0 > tolerance {
                    return Err(TcadError::InvalidMesh(format!(
                        "Грани ячейки {cell} не образуют замкнутый выпуклый контур"
                    )));
                }
                vertices.push([
                    0.5 * (closest.1[0] + closest.2[0]),
                    0.5 * (closest.1[1] + closest.2[1]),
                    0.5 * (closest.1[2] + closest.2[2]),
                ]);
            }

            let first_child = cell_centres_m.len() as u32;
            let mut child_areas = Vec::with_capacity(edges.len());
            for edge in &edges {
                let a = edge.endpoints[0];
                let b = edge.endpoints[1];
                let cross = (a[0] - centre[0]) * (b[1] - centre[1])
                    - (a[1] - centre[1]) * (b[0] - centre[0]);
                let area = 0.5 * cross.abs();
                if !area.is_finite() || area <= 0.0 {
                    return Err(TcadError::InvalidMesh(format!(
                        "Вырожденный AMR-треугольник ячейки {cell}"
                    )));
                }
                child_areas.push(area);
                let child = cell_centres_m.len() as u32;
                refined_face_cell[cell].insert(edge.face, child);
                cell_centres_m.push([
                    (centre[0] + a[0] + b[0]) / 3.0,
                    (centre[1] + a[1] + b[1]) / 3.0,
                    (centre[2] + a[2] + b[2]) / 3.0,
                ]);
                cell_volumes_m3.push(0.0);
                parent_cells.push(cell);
            }
            let total_area: f32 = child_areas.iter().sum();
            for (index, area) in child_areas.into_iter().enumerate() {
                cell_volumes_m3[first_child as usize + index] =
                    self.cell_volumes_m3[cell] * area / total_area;
            }

            for index in 0..edges.len() {
                let next = (index + 1) % edges.len();
                let vertex = vertices[index];
                let radial = [
                    vertex[0] - centre[0],
                    vertex[1] - centre[1],
                    vertex[2] - centre[2],
                ];
                let radial_length = (radial[0] * radial[0] + radial[1] * radial[1]).sqrt();
                let midpoint = [
                    0.5 * (centre[0] + vertex[0]),
                    0.5 * (centre[1] + vertex[1]),
                    centre[2],
                ];
                let owner = first_child + index as u32;
                let neighbour = first_child + next as u32;
                let owner_centre = cell_centres_m[owner as usize];
                let neighbour_centre = cell_centres_m[neighbour as usize];
                let mut normal = [-radial[1] / radial_length, radial[0] / radial_length];
                if normal[0] * (neighbour_centre[0] - owner_centre[0])
                    + normal[1] * (neighbour_centre[1] - owner_centre[1])
                    < 0.0
                {
                    normal[0] = -normal[0];
                    normal[1] = -normal[1];
                }
                faces.push(MeshFace {
                    area_normal_m2: [normal[0] * radial_length, normal[1] * radial_length, 0.0],
                    centre_m: midpoint,
                    owner,
                    neighbour: Some(neighbour),
                    owner_distance_m: distance(owner_centre, midpoint),
                    neighbour_distance_m: distance(neighbour_centre, midpoint),
                    boundary_id: None,
                });
            }
        }

        for (face_index, face) in self.faces.iter().enumerate() {
            let map_cell = |old_cell: usize| {
                if marked_cells[old_cell] {
                    refined_face_cell[old_cell][&face_index]
                } else {
                    unrefined_cell[old_cell].expect("unrefined cell mapping exists")
                }
            };
            let owner = map_cell(face.owner as usize);
            let neighbour = face.neighbour.map(|cell| map_cell(cell as usize));
            let face_centre = face.centre_m;
            let owner_distance = distance(cell_centres_m[owner as usize], face_centre);
            let neighbour_distance = neighbour
                .map(|cell| distance(cell_centres_m[cell as usize], face_centre))
                .unwrap_or(0.0);
            if owner_distance <= 0.0 || (neighbour.is_some() && neighbour_distance <= 0.0) {
                return Err(TcadError::InvalidMesh(format!(
                    "AMR создал некорректное расстояние у грани {face_index}"
                )));
            }
            faces.push(MeshFace {
                area_normal_m2: face.area_normal_m2,
                centre_m: face.centre_m,
                owner,
                neighbour,
                owner_distance_m: owner_distance,
                neighbour_distance_m: neighbour_distance,
                boundary_id: face.boundary_id,
            });
        }

        let mut refined =
            Self::from_faces(MeshDimension::TwoD, cell_centres_m, cell_volumes_m3, faces)?;
        refined.parent_mesh = Some(Box::new(self.clone()));
        refined.parent_cell_map = Some(parent_cells.clone());
        Ok((refined, parent_cells))
    }

    pub fn refine_marked_3d(&self, marked_cells: &[bool]) -> Result<(Self, Vec<usize>), TcadError> {
        self.validate()?;
        if marked_cells.len() != self.cell_volumes_m3.len() {
            return Err(TcadError::InvalidMesh(
                "AMR-маска должна содержать флаг для каждой ячейки".into(),
            ));
        }
        if !marked_cells.iter().any(|marked| *marked) {
            return Ok((self.clone(), (0..marked_cells.len()).collect()));
        }
        if self.dimension != MeshDimension::ThreeD {
            return Err(TcadError::InvalidMesh(
                "Тетраэдральное AMR требует 3D-сетку".into(),
            ));
        }

        let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let scale = |a: [f32; 3], factor: f32| [a[0] * factor, a[1] * factor, a[2] * factor];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let norm = |a: [f32; 3]| dot(a, a).sqrt();
        let distance = |a: [f32; 3], b: [f32; 3]| norm(sub(a, b));
        let mut cell_centres_m = Vec::new();
        let mut cell_volumes_m3 = Vec::new();
        let mut parent_cells = Vec::new();
        let mut unrefined_cell = vec![None; marked_cells.len()];
        let mut refined_face_cell = vec![HashMap::<usize, u32>::new(); marked_cells.len()];
        let mut faces = Vec::new();

        for cell in 0..marked_cells.len() {
            let centre = self.cell_centres_m[cell];
            if !marked_cells[cell] {
                let new_cell = cell_centres_m.len() as u32;
                unrefined_cell[cell] = Some(new_cell);
                cell_centres_m.push(centre);
                cell_volumes_m3.push(self.cell_volumes_m3[cell]);
                parent_cells.push(cell);
                continue;
            }

            let first = self.cell_face_offsets[cell] as usize;
            let last = self.cell_face_offsets[cell + 1] as usize;
            let refs = &self.cell_face_refs[first..last];
            if refs.len() != 4 {
                return Err(TcadError::InvalidMesh(format!(
                    "3D AMR поддерживает тетраэдры; ячейка {cell} имеет {} граней",
                    refs.len()
                )));
            }
            let mut face_indices = Vec::with_capacity(4);
            let mut face_centres = Vec::with_capacity(4);
            for &face_ref in refs {
                let face_index = if face_ref < 0 {
                    face_ref.unsigned_abs().saturating_sub(1) as usize
                } else {
                    face_ref as usize
                };
                let face = &self.faces[face_index];
                face_centres.push(face.centre_m);
                face_indices.push(face_index);
            }
            let sum_face_centres = face_centres.iter().copied().fold([0.0; 3], add);
            let vertices: Vec<[f32; 3]> = face_centres
                .iter()
                .map(|face_centre| sub(sum_face_centres, scale(*face_centre, 3.0)))
                .collect();
            let tetra_centre = scale(vertices.iter().copied().fold([0.0; 3], add), 0.25);
            let extent = vertices
                .iter()
                .map(|vertex| distance(*vertex, tetra_centre))
                .fold(0.0, f32::max);
            if extent <= 0.0 || distance(tetra_centre, centre) > extent * 0.05 {
                return Err(TcadError::InvalidMesh(format!(
                    "Геометрия граней ячейки {cell} не задаёт согласованный тетраэдр"
                )));
            }

            let first_child = cell_centres_m.len() as u32;
            let mut geometric_volumes = Vec::with_capacity(4);
            for opposite in 0..4 {
                let face_vertices: Vec<[f32; 3]> = vertices
                    .iter()
                    .enumerate()
                    .filter_map(|(index, vertex)| (index != opposite).then_some(*vertex))
                    .collect();
                let a = sub(face_vertices[0], tetra_centre);
                let b = sub(face_vertices[1], tetra_centre);
                let c = sub(face_vertices[2], tetra_centre);
                let volume = dot(a, cross(b, c)).abs() / 6.0;
                if !volume.is_finite() || volume <= 0.0 {
                    return Err(TcadError::InvalidMesh(format!(
                        "Вырожденный AMR-тетраэдр ячейки {cell}"
                    )));
                }
                geometric_volumes.push(volume);
                refined_face_cell[cell]
                    .insert(face_indices[opposite], first_child + opposite as u32);
                let child_centre = scale(
                    add(
                        tetra_centre,
                        face_vertices.iter().copied().fold([0.0; 3], add),
                    ),
                    0.25,
                );
                cell_centres_m.push(child_centre);
                cell_volumes_m3.push(0.0);
                parent_cells.push(cell);
            }
            let total_volume: f32 = geometric_volumes.iter().sum();
            for (index, volume) in geometric_volumes.into_iter().enumerate() {
                cell_volumes_m3[first_child as usize + index] =
                    self.cell_volumes_m3[cell] * volume / total_volume;
            }

            for first_face in 0..4 {
                for second_face in (first_face + 1)..4 {
                    let shared: Vec<[f32; 3]> = vertices
                        .iter()
                        .enumerate()
                        .filter_map(|(index, vertex)| {
                            (index != first_face && index != second_face).then_some(*vertex)
                        })
                        .collect();
                    let face_vertices = [tetra_centre, shared[0], shared[1]];
                    let face_centre =
                        scale(face_vertices.iter().copied().fold([0.0; 3], add), 1.0 / 3.0);
                    let mut area_normal = scale(
                        cross(
                            sub(face_vertices[1], face_vertices[0]),
                            sub(face_vertices[2], face_vertices[0]),
                        ),
                        0.5,
                    );
                    let owner = first_child + first_face as u32;
                    let neighbour = first_child + second_face as u32;
                    if dot(
                        area_normal,
                        sub(
                            cell_centres_m[neighbour as usize],
                            cell_centres_m[owner as usize],
                        ),
                    ) < 0.0
                    {
                        area_normal = scale(area_normal, -1.0);
                    }
                    faces.push(MeshFace {
                        area_normal_m2: area_normal,
                        centre_m: face_centre,
                        owner,
                        neighbour: Some(neighbour),
                        owner_distance_m: distance(cell_centres_m[owner as usize], face_centre),
                        neighbour_distance_m: distance(
                            cell_centres_m[neighbour as usize],
                            face_centre,
                        ),
                        boundary_id: None,
                    });
                }
            }
        }

        for (face_index, face) in self.faces.iter().enumerate() {
            let map_cell = |old_cell: usize| {
                if marked_cells[old_cell] {
                    refined_face_cell[old_cell][&face_index]
                } else {
                    unrefined_cell[old_cell].expect("unrefined cell mapping exists")
                }
            };
            let owner = map_cell(face.owner as usize);
            let neighbour = face.neighbour.map(|cell| map_cell(cell as usize));
            let face_centre = face.centre_m;
            let owner_distance = distance(cell_centres_m[owner as usize], face_centre);
            let neighbour_distance = neighbour
                .map(|cell| distance(cell_centres_m[cell as usize], face_centre))
                .unwrap_or(0.0);
            if owner_distance <= 0.0 || (neighbour.is_some() && neighbour_distance <= 0.0) {
                return Err(TcadError::InvalidMesh(format!(
                    "AMR создал некорректное расстояние у грани {face_index}"
                )));
            }
            faces.push(MeshFace {
                area_normal_m2: face.area_normal_m2,
                centre_m: face.centre_m,
                owner,
                neighbour,
                owner_distance_m: owner_distance,
                neighbour_distance_m: neighbour_distance,
                boundary_id: face.boundary_id,
            });
        }

        let mut refined = Self::from_faces(
            MeshDimension::ThreeD,
            cell_centres_m,
            cell_volumes_m3,
            faces,
        )?;
        refined.parent_mesh = Some(Box::new(self.clone()));
        refined.parent_cell_map = Some(parent_cells.clone());
        Ok((refined, parent_cells))
    }

    pub fn refine_marked(&self, marked_cells: &[bool]) -> Result<(Self, Vec<usize>), TcadError> {
        match self.dimension {
            MeshDimension::TwoD => self.refine_marked_2d(marked_cells),
            MeshDimension::ThreeD => self.refine_marked_3d(marked_cells),
        }
    }
}

impl TcadProblem {
    pub fn validate(&self) -> Result<(), TcadError> {
        self.mesh.validate()?;
        let cells = self.mesh.cell_volumes_m3.len();
        if self.cell_materials.len() != cells || self.species.is_empty() {
            return Err(TcadError::InvalidModel(
                "Для каждой ячейки нужен материал и хотя бы один сорт частиц".into(),
            ));
        }
        for material in &self.cell_materials {
            material.dielectric.validate()?;
            if !material.fixed_charge_c_m3.is_finite()
                || !material.thermal_conductivity_w_mk.is_finite()
                || material.thermal_conductivity_w_mk <= 0.0
                || !material.volumetric_heat_capacity_j_m3k.is_finite()
                || material.volumetric_heat_capacity_j_m3k <= 0.0
            {
                return Err(TcadError::InvalidModel(
                    "Некорректные параметры материала".into(),
                ));
            }
        }
        for species in &self.species {
            if species.name.trim().is_empty()
                || species.charge_number == 0
                || !species.diffusion_m2_s.is_finite()
                || species.diffusion_m2_s < 0.0
                || species.quantum_effective_mass_kg.is_some_and(|mass| {
                    species.kind == SpeciesKind::Ion || !mass.is_finite() || mass <= 0.0
                })
                || species
                    .carrier_energy_relaxation_time_s
                    .is_some_and(|time| {
                        species.kind == SpeciesKind::Ion || !time.is_finite() || time <= 0.0
                    })
                || species.initial_density_m3.len() != cells
                || species
                    .initial_density_m3
                    .iter()
                    .any(|density| !density.is_finite() || *density < 0.0)
            {
                return Err(TcadError::InvalidModel(format!(
                    "Некорректное описание сорта частиц '{}'",
                    species.name
                )));
            }
            let model_is_valid = match species.model {
                TransportModel::DriftDiffusion {
                    reference_mobility_m2_vs,
                    field_saturation_v_m,
                    doping_degradation_m3,
                    surface_scattering,
                    defect_scattering,
                } => {
                    reference_mobility_m2_vs.is_finite()
                        && reference_mobility_m2_vs > 0.0
                        && field_saturation_v_m.is_finite()
                        && field_saturation_v_m > 0.0
                        && doping_degradation_m3.is_finite()
                        && doping_degradation_m3 >= 0.0
                        && surface_scattering.is_finite()
                        && surface_scattering >= 0.0
                        && defect_scattering.is_finite()
                        && defect_scattering >= 0.0
                }
                TransportModel::MottVariableRangeHopping {
                    localization_length_m,
                    characteristic_temperature_k,
                    prefactor_s_m,
                } => {
                    localization_length_m.is_finite()
                        && localization_length_m > 0.0
                        && characteristic_temperature_k.is_finite()
                        && characteristic_temperature_k > 0.0
                        && prefactor_s_m.is_finite()
                        && prefactor_s_m > 0.0
                }
                TransportModel::PooleFrenkel {
                    zero_field_conductivity_s_m,
                    field_coefficient_sqrt_m_v,
                } => {
                    zero_field_conductivity_s_m.is_finite()
                        && zero_field_conductivity_s_m > 0.0
                        && field_coefficient_sqrt_m_v.is_finite()
                        && field_coefficient_sqrt_m_v >= 0.0
                }
                TransportModel::MottGurneyIonic {
                    attempt_mobility_m2_vs,
                    activation_energy_ev,
                    field_coefficient_m_v,
                } => {
                    attempt_mobility_m2_vs.is_finite()
                        && attempt_mobility_m2_vs > 0.0
                        && activation_energy_ev.is_finite()
                        && activation_energy_ev >= 0.0
                        && field_coefficient_m_v.is_finite()
                        && field_coefficient_m_v > 0.0
                }
            };
            if !model_is_valid {
                return Err(TcadError::InvalidModel(format!(
                    "Некорректные параметры модели переноса для '{}'",
                    species.name
                )));
            }
        }
        for trap in &self.traps {
            let electron_valid = self
                .species
                .get(trap.electron_species)
                .is_some_and(|species| species.kind == SpeciesKind::Electron);
            let hole_valid = self
                .species
                .get(trap.hole_species)
                .is_some_and(|species| species.kind == SpeciesKind::Hole);
            if trap.name.trim().is_empty()
                || !electron_valid
                || !hole_valid
                || trap.density_m3.len() != cells
                || trap
                    .density_m3
                    .iter()
                    .any(|density| !density.is_finite() || *density < 0.0)
                || !trap.energy_level_ev.is_finite()
                || [
                    trap.electron_capture_m3_s,
                    trap.hole_capture_m3_s,
                    trap.electron_emission_s,
                    trap.hole_emission_s,
                ]
                .iter()
                .any(|rate| !rate.is_finite() || *rate < 0.0)
            {
                return Err(TcadError::InvalidModel(format!(
                    "Некорректная модель ловушки '{}'",
                    trap.name
                )));
            }
        }
        for boundary in self.boundaries.values() {
            let valid = match boundary {
                BoundaryCondition::OhmicContact {
                    potential_v,
                    species_density_m3,
                } => {
                    potential_v.is_finite()
                        && species_density_m3.len() == self.species.len()
                        && species_density_m3
                            .iter()
                            .all(|density| density.is_finite() && *density >= 0.0)
                }
                BoundaryCondition::SchottkyContact {
                    potential_v,
                    barrier_height_ev,
                    vacancy_barrier_coefficient_ev,
                    species_density_m3,
                    ..
                } => {
                    potential_v.is_finite()
                        && barrier_height_ev.is_finite()
                        && *barrier_height_ev >= 0.0
                        && vacancy_barrier_coefficient_ev.is_finite()
                        && species_density_m3.len() == self.species.len()
                        && species_density_m3
                            .iter()
                            .all(|density| density.is_finite() && *density >= 0.0)
                }
                BoundaryCondition::TunnelingContact {
                    potential_v,
                    species_density_m3,
                    model,
                } => {
                    let model_valid = match model {
                        TunnelingModel::Direct {
                            barrier_height_ev,
                            thickness_m,
                            effective_mass_kg,
                        } => {
                            barrier_height_ev.is_finite()
                                && *barrier_height_ev > 0.0
                                && thickness_m.is_finite()
                                && *thickness_m > 0.0
                                && effective_mass_kg.is_finite()
                                && *effective_mass_kg > 0.0
                        }
                        TunnelingModel::FowlerNordheim {
                            barrier_height_ev,
                            effective_mass_kg,
                        } => {
                            barrier_height_ev.is_finite()
                                && *barrier_height_ev > 0.0
                                && effective_mass_kg.is_finite()
                                && *effective_mass_kg > 0.0
                        }
                        TunnelingModel::TrapAssisted {
                            trap_index,
                            attempt_velocity_m_s,
                            characteristic_field_v_m,
                        } => {
                            *trap_index < self.traps.len()
                                && attempt_velocity_m_s.is_finite()
                                && *attempt_velocity_m_s > 0.0
                                && characteristic_field_v_m.is_finite()
                                && *characteristic_field_v_m > 0.0
                        }
                    };
                    potential_v.is_finite()
                        && species_density_m3.len() == self.species.len()
                        && species_density_m3
                            .iter()
                            .all(|density| density.is_finite() && *density >= 0.0)
                        && model_valid
                }
                BoundaryCondition::BlockingIons => true,
                BoundaryCondition::ReactiveIon {
                    species_index,
                    surface_rate_m_s,
                    equilibrium_density_m3,
                } => {
                    *species_index < self.species.len()
                        && surface_rate_m_s.is_finite()
                        && *surface_rate_m_s >= 0.0
                        && equilibrium_density_m3.is_finite()
                        && *equilibrium_density_m3 >= 0.0
                }
                BoundaryCondition::ThermalDirichlet { temperature_k } => {
                    temperature_k.is_finite() && *temperature_k > 0.0
                }
            };
            if !valid {
                return Err(TcadError::InvalidModel(
                    "Некорректное граничное условие TCAD".into(),
                ));
            }
        }
        if self.mesh.faces.iter().any(|face| {
            face.boundary_id
                .is_some_and(|boundary_id| !self.boundaries.contains_key(&boundary_id))
        }) {
            return Err(TcadError::InvalidModel(
                "Для каждой граничной грани должна быть задана физическая модель контакта".into(),
            ));
        }
        Ok(())
    }

    pub fn evaluate_residual_gpu(
        &self,
        state: &TcadState,
        step: &TcadStep,
    ) -> Result<TcadResidual, TcadError> {
        self.validate()?;
        state.validate(self)?;
        step.validate(self)?;
        let runtime = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| TcadError::Gpu("GPU TCAD solver недоступен".into()))?;
        runtime.tcad_fvm_residual_f32(self, state, step)
    }

    pub fn solve_coupled_gpu(
        &self,
        initial_state: &TcadState,
        step: &TcadStep,
        config: CoupledNewtonConfig,
    ) -> Result<(TcadState, CoupledNewtonReport), TcadError> {
        self.solve_coupled_gpu_with_preconditioner(
            initial_state,
            step,
            config,
            &IdentityTcadPreconditioner,
        )
    }

    pub fn solve_coupled_gpu_with_preconditioner(
        &self,
        initial_state: &TcadState,
        step: &TcadStep,
        config: CoupledNewtonConfig,
        preconditioner: &dyn TcadPreconditioner,
    ) -> Result<(TcadState, CoupledNewtonReport), TcadError> {
        self.validate()?;
        initial_state.validate(self)?;
        step.validate(self)?;
        if config.max_iterations == 0
            || !config.residual_tolerance.is_finite()
            || config.residual_tolerance <= 0.0
            || !config.linear_tolerance.is_finite()
            || config.linear_tolerance <= 0.0
            || config.krylov_restart == 0
            || config.krylov_max_iterations == 0
            || !config.damping.is_finite()
            || !(0.0..=1.0).contains(&config.damping)
            || config.damping == 0.0
            || !config.temperature_floor_k.is_finite()
            || config.temperature_floor_k <= 0.0
        {
            return Err(TcadError::InvalidState(
                "Некорректная конфигурация coupled Newton".into(),
            ));
        }
        let runtime = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| TcadError::Gpu("GPU coupled Newton недоступен".into()))?;
        let cells = self.mesh.cell_volumes_m3.len();
        let species_count = self.species.len();
        let trap_count = self.traps.len();
        let stride = species_count + 4 + trap_count;
        let unknowns = cells.checked_mul(stride).ok_or_else(|| {
            TcadError::InvalidState("Размер coupled Newton системы переполнен".into())
        })?;

        let mut state = initial_state.clone();
        let scales = state.newton_scales(self);
        let mut state_vector = state.flatten_newton(self);
        let initial_residual = self.evaluate_residual_gpu(&state, step)?;
        let residual_scales = initial_residual.newton_scales(self, &state, step)?;
        let mut residual = initial_residual.flatten_newton(self)?;
        for (value, scale) in residual.iter_mut().zip(&residual_scales) {
            *value /= scale;
        }
        let initial_norm = runtime.tcad_norm_inf_gpu_f32(&residual)?;
        let mut current_norm = initial_norm;
        let mut update_norm = 0.0;
        let mut anderson = crate::tcad_linear::AndersonAccelerator::new(4)?;
        if initial_norm <= f32::MIN_POSITIVE {
            return Ok((
                state,
                CoupledNewtonReport {
                    iterations: 0,
                    initial_residual_norm: initial_norm,
                    final_residual_norm: initial_norm,
                    final_update_norm: 0.0,
                    converged: true,
                },
            ));
        }
        let convergence_target = config.residual_tolerance * initial_norm;

        for iteration in 1..=config.max_iterations {
            if current_norm <= convergence_target {
                return Ok((
                    state,
                    CoupledNewtonReport {
                        iterations: iteration - 1,
                        initial_residual_norm: initial_norm,
                        final_residual_norm: current_norm,
                        final_update_norm: update_norm,
                        converged: true,
                    },
                ));
            }
            let rhs: Vec<f32> = residual.iter().map(|value| -*value).collect();
            let mut apply_jacobian = |direction: &[f32]| {
                let direction_norm = vector_norm(direction);
                if direction_norm <= f32::MIN_POSITIVE {
                    return Ok(vec![0.0; unknowns]);
                }
                let epsilon = (1e-3 / direction_norm).clamp(1e-6, 1e-2);
                let perturbed_vector = runtime.tcad_apply_newton_update_gpu_f32(
                    &state_vector,
                    &scales,
                    direction,
                    stride,
                    species_count,
                    unknowns,
                    epsilon,
                    config.temperature_floor_k,
                )?;
                let perturbed_state = TcadState::from_newton_vector(self, &perturbed_vector)?;
                let perturbed_residual = self.evaluate_residual_gpu(&perturbed_state, step)?;
                let mut product = perturbed_residual.flatten_newton(self)?;
                for ((value, base), scale) in
                    product.iter_mut().zip(&residual).zip(&residual_scales)
                {
                    *value = (*value / scale - base) / epsilon;
                }
                Ok(product)
            };
            let update = fgmres(
                &rhs,
                config.krylov_restart,
                config.krylov_max_iterations,
                config.linear_tolerance,
                preconditioner,
                &mut apply_jacobian,
            )?;
            let mut damping = config.damping;
            let mut accepted = None;
            for _ in 0..10 {
                let candidate_vector = runtime.tcad_apply_newton_update_gpu_f32(
                    &state_vector,
                    &scales,
                    &update,
                    stride,
                    species_count,
                    unknowns,
                    damping,
                    config.temperature_floor_k,
                )?;
                let candidate_state = TcadState::from_newton_vector(self, &candidate_vector)?;
                let candidate_residual = self.evaluate_residual_gpu(&candidate_state, step)?;
                let mut candidate_flat = candidate_residual.flatten_newton(self)?;
                for (value, scale) in candidate_flat.iter_mut().zip(&residual_scales) {
                    *value /= scale;
                }
                let candidate_norm = runtime.tcad_norm_inf_gpu_f32(&candidate_flat)?;
                if candidate_norm < current_norm || candidate_norm <= convergence_target {
                    accepted = Some((
                        candidate_state,
                        candidate_vector,
                        candidate_flat,
                        candidate_norm,
                    ));
                    break;
                }
                damping *= 0.5;
            }
            let Some((
                mut candidate_state,
                mut candidate_vector,
                mut candidate_residual,
                mut candidate_norm,
            )) = accepted
            else {
                return Err(TcadError::Gpu(format!(
                    "GPU Newton line search не уменьшил невязку после итерации {iteration}: {current_norm} (цель {convergence_target})"
                )));
            };
            let current_scaled: Vec<f32> = state_vector
                .iter()
                .zip(&scales)
                .map(|(value, scale)| value / scale)
                .collect();
            let fixed_point_scaled: Vec<f32> = candidate_vector
                .iter()
                .zip(&scales)
                .map(|(value, scale)| value / scale)
                .collect();
            if let Some(accelerated_scaled) =
                anderson.accelerate(&current_scaled, &fixed_point_scaled)
            {
                let accelerated_vector: Vec<f32> = accelerated_scaled
                    .iter()
                    .zip(&scales)
                    .map(|(value, scale)| value * scale)
                    .collect();
                if let Ok(accelerated_state) =
                    TcadState::from_newton_vector(self, &accelerated_vector)
                {
                    let accelerated_raw = self.evaluate_residual_gpu(&accelerated_state, step)?;
                    let mut accelerated_residual = accelerated_raw.flatten_newton(self)?;
                    for (value, scale) in accelerated_residual.iter_mut().zip(&residual_scales) {
                        *value /= scale;
                    }
                    let accelerated_norm = runtime.tcad_norm_inf_gpu_f32(&accelerated_residual)?;
                    if accelerated_norm < candidate_norm {
                        candidate_state = accelerated_state;
                        candidate_vector = accelerated_vector;
                        candidate_residual = accelerated_residual;
                        candidate_norm = accelerated_norm;
                    }
                }
            }
            update_norm = runtime.tcad_norm_inf_gpu_f32(&update)? * damping;
            state = candidate_state;
            state_vector = candidate_vector;
            residual = candidate_residual;
            current_norm = candidate_norm;
            if current_norm <= convergence_target {
                return Ok((
                    state,
                    CoupledNewtonReport {
                        iterations: iteration,
                        initial_residual_norm: initial_norm,
                        final_residual_norm: current_norm,
                        final_update_norm: update_norm,
                        converged: true,
                    },
                ));
            }
        }
        Ok((
            state,
            CoupledNewtonReport {
                iterations: config.max_iterations,
                initial_residual_norm: initial_norm,
                final_residual_norm: current_norm,
                final_update_norm: update_norm,
                converged: false,
            },
        ))
    }

    fn with_terminal_voltage(&self, boundary_id: u32, voltage_v: f32) -> Result<Self, TcadError> {
        let mut problem = self.clone();
        let boundary = problem
            .boundaries
            .get_mut(&boundary_id)
            .ok_or_else(|| TcadError::InvalidModel(format!("Не задан контакт {boundary_id}")))?;
        match boundary {
            BoundaryCondition::OhmicContact { potential_v, .. }
            | BoundaryCondition::SchottkyContact { potential_v, .. }
            | BoundaryCondition::TunnelingContact { potential_v, .. } => {
                *potential_v = voltage_v;
            }
            _ => {
                return Err(TcadError::InvalidModel(format!(
                    "Граница {boundary_id} не является электрическим контактом"
                )));
            }
        }
        Ok(problem)
    }

    fn mixed_mode_residual(
        &self,
        state: &TcadState,
        step: &TcadStep,
        config: MixedModeConfig,
        source_voltage_v: f32,
        terminal_voltage_v: f32,
    ) -> Result<(Vec<f32>, f32, f32), TcadError> {
        let problem = self.with_terminal_voltage(config.boundary_id, terminal_voltage_v)?;
        let residual = problem.evaluate_residual_gpu(state, step)?;
        let terminal_current = residual
            .terminal_currents_a
            .get(&config.boundary_id)
            .copied()
            .ok_or_else(|| {
                TcadError::Gpu(format!(
                    "GPU FVM не вернул ток контакта {}",
                    config.boundary_id
                ))
            })?;
        let runtime = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| TcadError::Gpu("GPU Mixed-Mode KCL недоступен".into()))?;
        let (circuit_kcl, source_current) = runtime.tcad_mixed_mode_kcl_gpu_f32(
            terminal_current,
            source_voltage_v,
            terminal_voltage_v,
            config.series_resistance_ohm,
            config.shunt_capacitance_f,
            config.previous_terminal_voltage_v,
            step.duration_s,
            config.current_limit_a,
        )?;
        let mut flat = residual.flatten_newton(self)?;
        flat.push(circuit_kcl);
        Ok((flat, terminal_current, source_current))
    }

    /// Solves one contact and its Thevenin R/C network in the same GPU Newton system.
    pub fn solve_mixed_mode_gpu(
        &self,
        initial_state: &TcadState,
        step: &TcadStep,
        newton: CoupledNewtonConfig,
        circuit: MixedModeConfig,
    ) -> Result<(TcadState, MixedModeReport), TcadError> {
        self.validate()?;
        initial_state.validate(self)?;
        step.validate(self)?;
        circuit.source.validate()?;
        if newton.max_iterations == 0
            || !newton.residual_tolerance.is_finite()
            || newton.residual_tolerance <= 0.0
            || !newton.linear_tolerance.is_finite()
            || newton.linear_tolerance <= 0.0
            || newton.krylov_restart == 0
            || newton.krylov_max_iterations == 0
            || !newton.damping.is_finite()
            || !(0.0..=1.0).contains(&newton.damping)
            || newton.damping == 0.0
            || !newton.temperature_floor_k.is_finite()
            || newton.temperature_floor_k <= 0.0
            || !circuit.series_resistance_ohm.is_finite()
            || circuit.series_resistance_ohm <= 0.0
            || !circuit.shunt_capacitance_f.is_finite()
            || circuit.shunt_capacitance_f < 0.0
            || !circuit.previous_terminal_voltage_v.is_finite()
            || !circuit.time_s.is_finite()
            || circuit.time_s < 0.0
            || circuit
                .current_limit_a
                .is_some_and(|limit| !limit.is_finite() || limit <= 0.0)
            || (circuit.shunt_capacitance_f > 0.0 && step.duration_s <= 0.0)
        {
            return Err(TcadError::InvalidModel(
                "Некорректные параметры одноконтактной Mixed-Mode цепи".into(),
            ));
        }
        let source_voltage = circuit.source.voltage_at(circuit.time_s);
        let runtime = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| TcadError::Gpu("GPU Mixed-Mode solver недоступен".into()))?;
        let cells = self.mesh.cell_volumes_m3.len();
        let species_count = self.species.len();
        let field_stride = species_count + 4 + self.traps.len();
        let field_unknowns = cells.checked_mul(field_stride).ok_or_else(|| {
            TcadError::InvalidState("Размер Mixed-Mode системы переполнен".into())
        })?;
        let unknowns = field_unknowns + 1;
        let mut state = initial_state.clone();
        let mut terminal_voltage = circuit.previous_terminal_voltage_v;
        let mut state_vector = state.flatten_newton(self);
        state_vector.push(terminal_voltage);
        let mut scales = state.newton_scales(self);
        scales.push(terminal_voltage.abs().max(source_voltage.abs()).max(1.0));
        let (initial_raw, mut terminal_current, mut source_current) =
            self.mixed_mode_residual(&state, step, circuit, source_voltage, terminal_voltage)?;
        let field_residual_scales = self
            .with_terminal_voltage(circuit.boundary_id, terminal_voltage)?
            .evaluate_residual_gpu(&state, step)?
            .newton_scales(self, &state, step)?;
        let circuit_scale = initial_raw[field_unknowns]
            .abs()
            .max((source_voltage / circuit.series_resistance_ohm).abs())
            .max(circuit.current_limit_a.unwrap_or(0.0))
            .max(1e-12);
        let mut residual_scales = field_residual_scales;
        residual_scales.push(circuit_scale);
        let mut residual = initial_raw;
        for (value, scale) in residual.iter_mut().zip(&residual_scales) {
            *value /= scale;
        }
        let initial_norm = runtime.tcad_norm_inf_gpu_f32(&residual)?;
        let convergence_target = newton.residual_tolerance * initial_norm;
        let mut current_norm = initial_norm;
        let mut update_norm = 0.0;
        for iteration in 1..=newton.max_iterations {
            if current_norm <= convergence_target {
                return Ok((
                    state,
                    MixedModeReport {
                        newton: CoupledNewtonReport {
                            iterations: iteration - 1,
                            initial_residual_norm: initial_norm,
                            final_residual_norm: current_norm,
                            final_update_norm: update_norm,
                            converged: true,
                        },
                        terminal_voltage_v: terminal_voltage,
                        terminal_current_a: terminal_current,
                        source_current_a: source_current,
                    },
                ));
            }
            let rhs: Vec<f32> = residual.iter().map(|value| -*value).collect();
            let update = if unknowns <= 256 {
                let mut perturbed_columns = Vec::with_capacity(unknowns * unknowns);
                let mut epsilons = Vec::with_capacity(unknowns);
                for variable in 0..unknowns {
                    let epsilon = 1e-3;
                    let (perturbed_state, perturbed_voltage) = if variable < field_unknowns {
                        let equation = variable % field_stride;
                        let signed_epsilon = if equation >= species_count + 4
                            && state_vector[variable] + epsilon > 1.0
                        {
                            -epsilon
                        } else {
                            epsilon
                        };
                        (
                            state.perturb_newton_value(
                                self,
                                variable,
                                signed_epsilon * scales[variable],
                            )?,
                            terminal_voltage,
                        )
                    } else {
                        (state.clone(), terminal_voltage + epsilon * scales[variable])
                    };
                    let (mut column, _, _) = self.mixed_mode_residual(
                        &perturbed_state,
                        step,
                        circuit,
                        source_voltage,
                        perturbed_voltage,
                    )?;
                    for (value, scale) in column.iter_mut().zip(&residual_scales) {
                        *value /= scale;
                    }
                    perturbed_columns.extend(column);
                    epsilons.push(epsilon);
                }
                let jacobian = runtime.tcad_jacobian_fd_gpu_f32(
                    unknowns,
                    &residual,
                    &perturbed_columns,
                    &epsilons,
                )?;
                runtime.tcad_dense_solve_gpu_f32(unknowns, &jacobian, &rhs)?
            } else {
                let mut apply_jacobian = |direction: &[f32]| {
                    let direction_norm = vector_norm(direction);
                    if direction_norm <= f32::MIN_POSITIVE {
                        return Ok(vec![0.0; unknowns]);
                    }
                    let epsilon = (1e-3 / direction_norm).clamp(1e-6, 1e-2);
                    let perturbed_vector = runtime.tcad_apply_newton_update_gpu_f32(
                        &state_vector,
                        &scales,
                        direction,
                        field_stride,
                        species_count,
                        field_unknowns,
                        epsilon,
                        newton.temperature_floor_k,
                    )?;
                    let perturbed_state =
                        TcadState::from_newton_vector(self, &perturbed_vector[..field_unknowns])?;
                    let (mut perturbed_residual, _, _) = self.mixed_mode_residual(
                        &perturbed_state,
                        step,
                        circuit,
                        source_voltage,
                        perturbed_vector[field_unknowns],
                    )?;
                    for ((value, base), scale) in perturbed_residual
                        .iter_mut()
                        .zip(&residual)
                        .zip(&residual_scales)
                    {
                        *value = (*value / scale - base) / epsilon;
                    }
                    Ok(perturbed_residual)
                };
                fgmres(
                    &rhs,
                    newton.krylov_restart,
                    newton.krylov_max_iterations,
                    newton.linear_tolerance,
                    &IdentityTcadPreconditioner,
                    &mut apply_jacobian,
                )?
            };
            let mut damping = newton.damping;
            let mut accepted = None;
            for _ in 0..10 {
                let candidate_vector = runtime.tcad_apply_newton_update_gpu_f32(
                    &state_vector,
                    &scales,
                    &update,
                    field_stride,
                    species_count,
                    field_unknowns,
                    damping,
                    newton.temperature_floor_k,
                )?;
                let candidate_state =
                    TcadState::from_newton_vector(self, &candidate_vector[..field_unknowns])?;
                let candidate_voltage = candidate_vector[field_unknowns];
                let (mut candidate_residual, candidate_current, candidate_source) = self
                    .mixed_mode_residual(
                        &candidate_state,
                        step,
                        circuit,
                        source_voltage,
                        candidate_voltage,
                    )?;
                for (value, scale) in candidate_residual.iter_mut().zip(&residual_scales) {
                    *value /= scale;
                }
                let candidate_norm = runtime.tcad_norm_inf_gpu_f32(&candidate_residual)?;
                if candidate_norm < current_norm || candidate_norm <= convergence_target {
                    accepted = Some((
                        candidate_vector,
                        candidate_state,
                        candidate_voltage,
                        candidate_residual,
                        candidate_norm,
                        candidate_current,
                        candidate_source,
                    ));
                    break;
                }
                damping *= 0.5;
            }
            let Some((
                candidate_vector,
                candidate_state,
                candidate_voltage,
                candidate_residual,
                candidate_norm,
                candidate_current,
                candidate_source,
            )) = accepted
            else {
                return Err(TcadError::Gpu(format!(
                    "GPU Mixed-Mode line search не уменьшил невязку после итерации {iteration}"
                )));
            };
            update_norm = runtime.tcad_norm_inf_gpu_f32(&update)? * damping;
            state = candidate_state;
            terminal_voltage = candidate_voltage;
            terminal_current = candidate_current;
            source_current = candidate_source;
            state_vector = candidate_vector;
            residual = candidate_residual;
            current_norm = candidate_norm;
        }
        Ok((
            state,
            MixedModeReport {
                newton: CoupledNewtonReport {
                    iterations: newton.max_iterations,
                    initial_residual_norm: initial_norm,
                    final_residual_norm: current_norm,
                    final_update_norm: update_norm,
                    converged: current_norm <= convergence_target,
                },
                terminal_voltage_v: terminal_voltage,
                terminal_current_a: terminal_current,
                source_current_a: source_current,
            },
        ))
    }

    pub fn refinement_plan_gpu(
        &self,
        state: &TcadState,
        threshold: f32,
    ) -> Result<TcadRefinementPlan, TcadError> {
        self.validate()?;
        state.validate(self)?;
        if !threshold.is_finite() || threshold <= 0.0 {
            return Err(TcadError::InvalidState(
                "Порог AMR должен быть конечным и положительным".into(),
            ));
        }
        let runtime = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| TcadError::Gpu("GPU AMR estimator недоступен".into()))?;
        runtime.tcad_amr_indicator_f32(self, state, threshold)
    }

    pub fn refine_from_gpu_plan(
        &self,
        state: &TcadState,
        threshold: f32,
    ) -> Result<(Self, TcadState), TcadError> {
        let plan = self.refinement_plan_gpu(state, threshold)?;
        let mut marked = vec![false; self.mesh.cell_volumes_m3.len()];
        for cell in plan.marked_cell_indices {
            marked[cell as usize] = true;
        }
        self.refine_marked(state, &marked)
    }

    pub fn refine_marked_2d(
        &self,
        state: &TcadState,
        marked_cells: &[bool],
    ) -> Result<(Self, TcadState), TcadError> {
        self.validate()?;
        state.validate(self)?;
        let (mesh, parent_cells) = self.mesh.refine_marked_2d(marked_cells)?;
        self.transfer_refined_state(state, mesh, parent_cells)
    }

    pub fn refine_marked(
        &self,
        state: &TcadState,
        marked_cells: &[bool],
    ) -> Result<(Self, TcadState), TcadError> {
        self.validate()?;
        state.validate(self)?;
        let (mesh, parent_cells) = self.mesh.refine_marked(marked_cells)?;
        self.transfer_refined_state(state, mesh, parent_cells)
    }

    fn transfer_refined_state(
        &self,
        state: &TcadState,
        mesh: UnstructuredMesh,
        parent_cells: Vec<usize>,
    ) -> Result<(Self, TcadState), TcadError> {
        let map_field = |field: &[f32]| {
            parent_cells
                .iter()
                .map(|&parent| field[parent])
                .collect::<Vec<_>>()
        };
        let mut adapted_problem = self.clone();
        adapted_problem.mesh = mesh;
        adapted_problem.cell_materials = parent_cells
            .iter()
            .map(|&parent| self.cell_materials[parent].clone())
            .collect();
        for (index, species) in adapted_problem.species.iter_mut().enumerate() {
            species.initial_density_m3 = map_field(&self.species[index].initial_density_m3);
        }
        for (index, trap) in adapted_problem.traps.iter_mut().enumerate() {
            trap.density_m3 = map_field(&self.traps[index].density_m3);
        }
        let adapted_state = TcadState {
            potential_v: map_field(&state.potential_v),
            species_density_m3: state
                .species_density_m3
                .iter()
                .map(|field| map_field(field))
                .collect(),
            lattice_temperature_k: map_field(&state.lattice_temperature_k),
            electron_temperature_k: map_field(&state.electron_temperature_k),
            hole_temperature_k: map_field(&state.hole_temperature_k),
            trap_occupancy: state
                .trap_occupancy
                .iter()
                .map(|field| map_field(field))
                .collect(),
        };
        adapted_problem.validate()?;
        adapted_state.validate(&adapted_problem)?;
        Ok((adapted_problem, adapted_state))
    }

    pub fn coarsen_to_parent(
        &self,
        state: &TcadState,
        parent_problem: &TcadProblem,
    ) -> Result<(TcadProblem, TcadState), TcadError> {
        self.validate()?;
        state.validate(self)?;
        parent_problem.validate()?;
        if self.mesh.parent_mesh.as_deref() != Some(&parent_problem.mesh) {
            return Err(TcadError::InvalidMesh(
                "Сетка не является непосредственным AMR-потомком указанной родительской сетки"
                    .into(),
            ));
        }
        let parent_map = self.mesh.parent_cell_map.as_ref().ok_or_else(|| {
            TcadError::InvalidMesh("Для coarsening отсутствует AMR-карта родителей".into())
        })?;
        let parent_count = parent_problem.mesh.cell_volumes_m3.len();
        if parent_map.len() != self.mesh.cell_volumes_m3.len()
            || self.species.len() != parent_problem.species.len()
            || self.traps.len() != parent_problem.traps.len()
        {
            return Err(TcadError::InvalidState(
                "Состояние и сетки не соответствуют истории AMR".into(),
            ));
        }

        let mut child_volume_sum = vec![0.0; parent_count];
        for (child, &parent) in parent_map.iter().enumerate() {
            if parent >= parent_count {
                return Err(TcadError::InvalidMesh(
                    "AMR-карта ссылается на отсутствующую родительскую ячейку".into(),
                ));
            }
            child_volume_sum[parent] += self.mesh.cell_volumes_m3[child];
        }
        if child_volume_sum
            .iter()
            .zip(&parent_problem.mesh.cell_volumes_m3)
            .any(|(child_volume, parent_volume)| {
                (child_volume - parent_volume).abs() > parent_volume.abs().max(1e-30) * 1e-4
            })
        {
            return Err(TcadError::InvalidMesh(
                "Объём дочерних ячеек не сохраняет объём родительской сетки".into(),
            ));
        }

        let map_field = |field: &[f32]| {
            if field.len() != parent_map.len() {
                return Err(TcadError::InvalidState(
                    "AMR-поле не покрывает дочерние ячейки".into(),
                ));
            }
            let mut average = vec![0.0; parent_count];
            for (child, &parent) in parent_map.iter().enumerate() {
                average[parent] +=
                    field[child] * self.mesh.cell_volumes_m3[child] / child_volume_sum[parent];
            }
            Ok(average)
        };
        let coarsened_state = TcadState {
            potential_v: map_field(&state.potential_v)?,
            species_density_m3: state
                .species_density_m3
                .iter()
                .map(|field| map_field(field))
                .collect::<Result<_, _>>()?,
            lattice_temperature_k: map_field(&state.lattice_temperature_k)?,
            electron_temperature_k: map_field(&state.electron_temperature_k)?,
            hole_temperature_k: map_field(&state.hole_temperature_k)?,
            trap_occupancy: state
                .trap_occupancy
                .iter()
                .map(|field| map_field(field))
                .collect::<Result<_, _>>()?,
        };
        coarsened_state.validate(parent_problem)?;
        Ok((parent_problem.clone(), coarsened_state))
    }
}

impl TcadState {
    pub(crate) fn flatten_newton(&self, problem: &TcadProblem) -> Vec<f32> {
        let cells = problem.mesh.cell_volumes_m3.len();
        let species_count = problem.species.len();
        let trap_count = problem.traps.len();
        let mut values = Vec::with_capacity(cells * (species_count + 4 + trap_count));
        for cell in 0..cells {
            values.push(self.potential_v[cell]);
            for species in 0..species_count {
                values.push(self.species_density_m3[species][cell]);
            }
            values.push(self.lattice_temperature_k[cell]);
            values.push(self.electron_temperature_k[cell]);
            values.push(self.hole_temperature_k[cell]);
            for trap in 0..trap_count {
                values.push(self.trap_occupancy[trap][cell]);
            }
        }
        values
    }

    pub(crate) fn newton_scales(&self, problem: &TcadProblem) -> Vec<f32> {
        let cells = problem.mesh.cell_volumes_m3.len();
        let species_count = problem.species.len();
        let trap_count = problem.traps.len();
        let mut scales = Vec::with_capacity(cells * (species_count + 4 + trap_count));
        for cell in 0..cells {
            scales.push(self.potential_v[cell].abs().max(1.0));
            for species in 0..species_count {
                scales.push(
                    self.species_density_m3[species][cell]
                        .max(problem.species[species].initial_density_m3[cell])
                        .max(1.0),
                );
            }
            scales.push(self.lattice_temperature_k[cell].max(1.0));
            scales.push(self.electron_temperature_k[cell].max(1.0));
            scales.push(self.hole_temperature_k[cell].max(1.0));
            scales.extend(std::iter::repeat_n(1.0, trap_count));
        }
        scales
    }

    fn perturb_newton_value(
        &self,
        problem: &TcadProblem,
        variable: usize,
        delta: f32,
    ) -> Result<Self, TcadError> {
        let species_count = problem.species.len();
        let stride = species_count + 4 + problem.traps.len();
        let cell = variable / stride;
        let equation = variable % stride;
        let mut perturbed = self.clone();
        if equation == 0 {
            perturbed.potential_v[cell] += delta;
        } else if equation <= species_count {
            perturbed.species_density_m3[equation - 1][cell] += delta;
        } else if equation == species_count + 1 {
            perturbed.lattice_temperature_k[cell] += delta;
        } else if equation == species_count + 2 {
            perturbed.electron_temperature_k[cell] += delta;
        } else if equation == species_count + 3 {
            perturbed.hole_temperature_k[cell] += delta;
        } else {
            perturbed.trap_occupancy[equation - species_count - 4][cell] += delta;
        }
        perturbed.validate(problem)?;
        Ok(perturbed)
    }

    pub(crate) fn from_newton_vector(
        problem: &TcadProblem,
        values: &[f32],
    ) -> Result<Self, TcadError> {
        let cells = problem.mesh.cell_volumes_m3.len();
        let species_count = problem.species.len();
        let trap_count = problem.traps.len();
        let stride = species_count + 4 + trap_count;
        if values.len() != cells * stride {
            return Err(TcadError::InvalidState(
                "GPU Newton update имеет неверный размер".into(),
            ));
        }
        let mut state = Self {
            potential_v: Vec::with_capacity(cells),
            species_density_m3: vec![Vec::with_capacity(cells); species_count],
            lattice_temperature_k: Vec::with_capacity(cells),
            electron_temperature_k: Vec::with_capacity(cells),
            hole_temperature_k: Vec::with_capacity(cells),
            trap_occupancy: vec![Vec::with_capacity(cells); trap_count],
        };
        for cell in 0..cells {
            let offset = cell * stride;
            state.potential_v.push(values[offset]);
            for species in 0..species_count {
                state.species_density_m3[species].push(values[offset + species + 1]);
            }
            state
                .lattice_temperature_k
                .push(values[offset + species_count + 1]);
            state
                .electron_temperature_k
                .push(values[offset + species_count + 2]);
            state
                .hole_temperature_k
                .push(values[offset + species_count + 3]);
            for trap in 0..trap_count {
                state.trap_occupancy[trap].push(values[offset + species_count + 4 + trap]);
            }
        }
        state.validate(problem)?;
        Ok(state)
    }

    pub fn validate(&self, problem: &TcadProblem) -> Result<(), TcadError> {
        let cells = problem.mesh.cell_volumes_m3.len();
        let scalar_fields = [
            &self.potential_v,
            &self.lattice_temperature_k,
            &self.electron_temperature_k,
            &self.hole_temperature_k,
        ];
        if scalar_fields.iter().any(|field| field.len() != cells)
            || self.species_density_m3.len() != problem.species.len()
            || self.trap_occupancy.len() != problem.traps.len()
            || self.species_density_m3.iter().any(|field| {
                field.len() != cells || field.iter().any(|value| !value.is_finite() || *value < 0.0)
            })
            || self.trap_occupancy.iter().any(|field| {
                field.len() != cells
                    || field
                        .iter()
                        .any(|occupancy| !occupancy.is_finite() || !(0.0..=1.0).contains(occupancy))
            })
            || scalar_fields
                .iter()
                .any(|field| field.iter().any(|value| !value.is_finite()))
            || [
                &self.lattice_temperature_k,
                &self.electron_temperature_k,
                &self.hole_temperature_k,
            ]
            .iter()
            .any(|field| field.iter().any(|value| *value <= 0.0))
        {
            return Err(TcadError::InvalidState(
                "Состояние должно содержать конечные поля на всех ячейках и частицах".into(),
            ));
        }
        Ok(())
    }
}

impl TcadStep {
    pub(crate) fn validate(&self, problem: &TcadProblem) -> Result<(), TcadError> {
        let cells = problem.mesh.cell_volumes_m3.len();
        if !self.duration_s.is_finite() || self.duration_s < 0.0 {
            return Err(TcadError::InvalidState(
                "Шаг TCAD должен иметь конечную duration_s >= 0".into(),
            ));
        }
        for fields in [
            &self.previous_species_density_m3,
            &self.species_sources_m3_s,
        ] {
            if fields.len() != problem.species.len()
                || fields.iter().any(|field| {
                    field.len() != cells || field.iter().any(|value| !value.is_finite())
                })
            {
                return Err(TcadError::InvalidState(
                    "Предыдущее состояние и источники должны покрывать все частицы и ячейки".into(),
                ));
            }
            if [
                &self.previous_lattice_temperature_k,
                &self.previous_electron_temperature_k,
                &self.previous_hole_temperature_k,
            ]
            .iter()
            .any(|field| {
                field.len() != cells
                    || field
                        .iter()
                        .any(|temperature| !temperature.is_finite() || *temperature <= 0.0)
            }) || self.heat_sources_w_m3.len() != cells
                || self
                    .heat_sources_w_m3
                    .iter()
                    .any(|source| !source.is_finite())
            {
                return Err(TcadError::InvalidState(
                    "Температурное состояние и источники тепла должны покрывать все ячейки".into(),
                ));
            }
        }
        if self.previous_trap_occupancy.len() != problem.traps.len()
            || self.previous_trap_occupancy.iter().any(|field| {
                field.len() != cells
                    || field
                        .iter()
                        .any(|occupancy| !occupancy.is_finite() || !(0.0..=1.0).contains(occupancy))
            })
        {
            return Err(TcadError::InvalidState(
                "Предыдущая заселённость ловушек должна покрывать все ловушки и ячейки".into(),
            ));
        }
        if self
            .previous_species_density_m3
            .iter()
            .any(|field| field.iter().any(|v| *v < 0.0))
        {
            return Err(TcadError::InvalidState(
                "Плотности предыдущего состояния не могут быть отрицательными".into(),
            ));
        }
        Ok(())
    }
}

impl TcadResidual {
    pub(crate) fn newton_scales(
        &self,
        problem: &TcadProblem,
        state: &TcadState,
        step: &TcadStep,
    ) -> Result<Vec<f32>, TcadError> {
        let cells = problem.mesh.cell_volumes_m3.len();
        let mut group_scales = Vec::with_capacity(problem.species.len() + problem.traps.len() + 4);
        let mut add_scale = |field: &[f32], characteristic: f64| {
            let observed = field
                .iter()
                .fold(0.0f64, |scale, value| scale.max(value.abs() as f64));
            let maximum = observed.max(characteristic);
            group_scales.push(
                if maximum.is_finite() && maximum > f32::MIN_POSITIVE as f64 {
                    maximum.min(f32::MAX as f64) as f32
                } else {
                    1.0
                },
            );
        };
        if self.poisson_c.len() != cells
            || self.lattice_heat_w.len() != cells
            || self.electron_energy_w.len() != cells
            || self.hole_energy_w.len() != cells
            || self.continuity_particles_s.len() != problem.species.len()
            || self.trap_occupancy_particles_s.len() != problem.traps.len()
        {
            return Err(TcadError::InvalidState(
                "GPU Newton residual имеет неверную форму".into(),
            ));
        }
        let transient_factor = if step.duration_s > 0.0 {
            1.0 / step.duration_s as f64
        } else {
            1.0
        };
        let mut poisson_characteristic = 0.0f64;
        let mut heat_characteristic = 0.0f64;
        for cell in 0..cells {
            let volume = problem.mesh.cell_volumes_m3[cell] as f64;
            let mut charge = problem.cell_materials[cell].fixed_charge_c_m3.abs() as f64;
            for (species, field) in problem.species.iter().zip(&state.species_density_m3) {
                charge +=
                    (species.charge_number as f64 * 1.602_176_634e-19 * field[cell] as f64).abs();
            }
            for (trap, occupancy) in problem.traps.iter().zip(&state.trap_occupancy) {
                let charge_number = trap.empty_charge_number as f64
                    + occupancy[cell] as f64
                        * (trap.occupied_charge_number - trap.empty_charge_number) as f64;
                charge += 1.602_176_634e-19 * trap.density_m3[cell] as f64 * charge_number.abs();
            }
            poisson_characteristic = poisson_characteristic.max(charge * volume);
            let material = &problem.cell_materials[cell];
            heat_characteristic = heat_characteristic.max(
                material.volumetric_heat_capacity_j_m3k as f64
                    * volume
                    * state.lattice_temperature_k[cell] as f64
                    * transient_factor,
            );
        }
        add_scale(&self.poisson_c, poisson_characteristic);
        for (species_index, field) in self.continuity_particles_s.iter().enumerate() {
            if field.len() != cells {
                return Err(TcadError::InvalidState(
                    "GPU Newton residual имеет неверную форму".into(),
                ));
            }
            let characteristic = (0..cells)
                .map(|cell| {
                    (problem.species[species_index].initial_density_m3[cell] as f64)
                        .max(state.species_density_m3[species_index][cell] as f64)
                        * problem.mesh.cell_volumes_m3[cell] as f64
                        * transient_factor
                })
                .fold(0.0f64, f64::max);
            add_scale(field, characteristic);
        }
        add_scale(&self.lattice_heat_w, heat_characteristic);
        let carrier_energy_scale = |kind: SpeciesKind, temperature: &[f32]| {
            let mut characteristic = 0.0f64;
            let mut enabled = false;
            for (species, density) in problem.species.iter().zip(&state.species_density_m3) {
                if species.kind != kind {
                    continue;
                }
                if let Some(relaxation_time) = species.carrier_energy_relaxation_time_s {
                    enabled = true;
                    for cell in 0..cells {
                        let temporal =
                            transient_factor + 1.0 / relaxation_time.max(f32::MIN_POSITIVE) as f64;
                        characteristic = characteristic.max(
                            1.5 * 1.380_649e-23
                                * density[cell] as f64
                                * problem.mesh.cell_volumes_m3[cell] as f64
                                * temperature[cell] as f64
                                * temporal,
                        );
                    }
                }
            }
            if enabled {
                characteristic
            } else {
                temperature
                    .iter()
                    .fold(1.0f64, |scale, value| scale.max(value.abs() as f64))
            }
        };
        add_scale(
            &self.electron_energy_w,
            carrier_energy_scale(SpeciesKind::Electron, &state.electron_temperature_k),
        );
        add_scale(
            &self.hole_energy_w,
            carrier_energy_scale(SpeciesKind::Hole, &state.hole_temperature_k),
        );
        for (trap_index, field) in self.trap_occupancy_particles_s.iter().enumerate() {
            if field.len() != cells {
                return Err(TcadError::InvalidState(
                    "GPU Newton residual имеет неверную форму".into(),
                ));
            }
            let trap = &problem.traps[trap_index];
            let characteristic = (0..cells)
                .map(|cell| {
                    trap.density_m3[cell] as f64
                        * problem.mesh.cell_volumes_m3[cell] as f64
                        * transient_factor
                })
                .fold(0.0f64, f64::max);
            add_scale(field, characteristic);
        }

        let mut scales = Vec::with_capacity(cells * group_scales.len());
        for _ in 0..cells {
            scales.extend_from_slice(&group_scales);
        }
        Ok(scales)
    }

    pub(crate) fn flatten_newton(&self, problem: &TcadProblem) -> Result<Vec<f32>, TcadError> {
        let cells = problem.mesh.cell_volumes_m3.len();
        let species_count = problem.species.len();
        let trap_count = problem.traps.len();
        if self.poisson_c.len() != cells
            || self.continuity_particles_s.len() != species_count
            || self
                .continuity_particles_s
                .iter()
                .any(|field| field.len() != cells)
            || self.lattice_heat_w.len() != cells
            || self.electron_energy_w.len() != cells
            || self.hole_energy_w.len() != cells
            || self.trap_occupancy_particles_s.len() != trap_count
            || self
                .trap_occupancy_particles_s
                .iter()
                .any(|field| field.len() != cells)
        {
            return Err(TcadError::InvalidState(
                "GPU Newton residual имеет неверную форму".into(),
            ));
        }
        let mut values = Vec::with_capacity(cells * (species_count + 4 + trap_count));
        for cell in 0..cells {
            values.push(self.poisson_c[cell]);
            for species in 0..species_count {
                values.push(self.continuity_particles_s[species][cell]);
            }
            values.push(self.lattice_heat_w[cell]);
            values.push(self.electron_energy_w[cell]);
            values.push(self.hole_energy_w[cell]);
            for trap in 0..trap_count {
                values.push(self.trap_occupancy_particles_s[trap][cell]);
            }
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::Gpu(
                "GPU Newton residual содержит не конечные значения".into(),
            ));
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fgmres_solves_nonsymmetric_system_without_matrix_storage() {
        let matrix = [[4.0f32, 1.0, 0.0], [2.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let expected = [1.0f32, -2.0, 3.0];
        let rhs: Vec<f32> = matrix
            .iter()
            .map(|row| row.iter().zip(expected).map(|(a, x)| a * x).sum())
            .collect();
        let solution = fgmres(&rhs, 3, 3, 1e-5, &IdentityTcadPreconditioner, |vector| {
            Ok(matrix
                .iter()
                .map(|row| row.iter().zip(vector).map(|(a, x)| a * x).sum())
                .collect())
        })
        .unwrap();
        for (actual, expected) in solution.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4);
        }
    }

    fn square_cell_mesh() -> UnstructuredMesh {
        UnstructuredMesh::from_faces(
            MeshDimension::TwoD,
            vec![[0.5, 0.5, 0.0]],
            vec![1.0],
            vec![
                MeshFace {
                    area_normal_m2: [0.0, -1.0, 0.0],
                    centre_m: [0.5, 0.0, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.5,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [1.0, 0.0, 0.0],
                    centre_m: [1.0, 0.5, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.5,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [0.0, 1.0, 0.0],
                    centre_m: [0.5, 1.0, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.5,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [-1.0, 0.0, 0.0],
                    centre_m: [0.0, 0.5, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.5,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
            ],
        )
        .unwrap()
    }

    fn tetrahedron_mesh() -> UnstructuredMesh {
        UnstructuredMesh::from_faces(
            MeshDimension::ThreeD,
            vec![[0.25, 0.25, 0.25]],
            vec![1.0 / 6.0],
            vec![
                MeshFace {
                    area_normal_m2: [0.5, 0.5, 0.5],
                    centre_m: [1.0 / 3.0; 3],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.144_337_56,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [-0.5, 0.0, 0.0],
                    centre_m: [0.0, 1.0 / 3.0, 1.0 / 3.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [0.0, -0.5, 0.0],
                    centre_m: [1.0 / 3.0, 0.0, 1.0 / 3.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [0.0, 0.0, -0.5],
                    centre_m: [1.0 / 3.0, 1.0 / 3.0, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.25,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
            ],
        )
        .unwrap()
    }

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
    fn constructs_oriented_csr_for_unstructured_faces() {
        let mesh = two_cell_mesh();
        assert_eq!(mesh.cell_face_offsets, [0, 2, 4]);
        assert_eq!(mesh.cell_face_refs, [0, 1, -2, 2]);
        mesh.validate().unwrap();
    }

    #[test]
    fn validates_anisotropic_material_and_arbitrary_species() {
        let problem = TcadProblem {
            mesh: two_cell_mesh(),
            cell_materials: vec![
                CellMaterial {
                    dielectric: DielectricTensor {
                        relative_permittivity: [[10.0, 1.0, 0.0], [1.0, 8.0, 0.0], [0.0, 0.0, 5.0],],
                    },
                    fixed_charge_c_m3: 0.0,
                    thermal_conductivity_w_mk: 1.0,
                    volumetric_heat_capacity_j_m3k: 1.0e6,
                };
                2
            ],
            species: vec![Species {
                name: "oxygen vacancy".into(),
                kind: SpeciesKind::Ion,
                charge_number: 2,
                diffusion_m2_s: 1e-12,
                quantum_effective_mass_kg: None,
                carrier_energy_relaxation_time_s: None,
                initial_density_m3: vec![1e23, 1e23],
                model: TransportModel::MottGurneyIonic {
                    attempt_mobility_m2_vs: 1e-12,
                    activation_energy_ev: 0.6,
                    field_coefficient_m_v: 1e-8,
                },
            }],
            traps: vec![],
            boundaries: HashMap::from([
                (
                    1,
                    BoundaryCondition::OhmicContact {
                        potential_v: 0.0,
                        species_density_m3: vec![1e23],
                    },
                ),
                (2, BoundaryCondition::BlockingIons),
            ]),
        };
        problem.validate().unwrap();
    }

    #[test]
    fn rejects_non_positive_dielectric_tensor() {
        assert!(DielectricTensor::isotropic(-1.0).validate().is_err());
    }

    #[test]
    fn refines_2d_cell_and_conserves_cell_extensives() {
        let problem = TcadProblem {
            mesh: square_cell_mesh(),
            cell_materials: vec![CellMaterial {
                dielectric: DielectricTensor::isotropic(10.0),
                fixed_charge_c_m3: 0.0,
                thermal_conductivity_w_mk: 1.0,
                volumetric_heat_capacity_j_m3k: 1e6,
            }],
            species: vec![Species {
                name: "electron".into(),
                kind: SpeciesKind::Electron,
                charge_number: -1,
                diffusion_m2_s: 1e-12,
                quantum_effective_mass_kg: None,
                carrier_energy_relaxation_time_s: None,
                initial_density_m3: vec![2e20],
                model: TransportModel::DriftDiffusion {
                    reference_mobility_m2_vs: 1e-3,
                    field_saturation_v_m: 1e7,
                    doping_degradation_m3: 0.0,
                    surface_scattering: 0.0,
                    defect_scattering: 0.0,
                },
            }],
            traps: vec![],
            boundaries: HashMap::from([(
                1,
                BoundaryCondition::OhmicContact {
                    potential_v: 0.0,
                    species_density_m3: vec![2e20],
                },
            )]),
        };
        let state = TcadState {
            potential_v: vec![0.1],
            species_density_m3: vec![vec![2e20]],
            lattice_temperature_k: vec![330.0],
            electron_temperature_k: vec![350.0],
            hole_temperature_k: vec![330.0],
            trap_occupancy: vec![],
        };

        let (refined_problem, refined_state) = problem.refine_marked_2d(&state, &[true]).unwrap();
        assert_eq!(refined_problem.mesh.cell_volumes_m3.len(), 4);
        assert_eq!(refined_problem.mesh.faces.len(), 8);
        assert!((refined_problem.mesh.cell_volumes_m3.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let refined_electron_mass: f32 = refined_problem
            .mesh
            .cell_volumes_m3
            .iter()
            .zip(&refined_state.species_density_m3[0])
            .map(|(volume, density)| volume * density)
            .sum();
        assert!((refined_electron_mass - 2e20).abs() < 2e14);
        assert!(refined_state.potential_v.iter().all(|value| *value == 0.1));
        refined_problem.validate().unwrap();
        let mut nonuniform_refined_state = refined_state.clone();
        nonuniform_refined_state.species_density_m3[0] = vec![1e20, 2e20, 3e20, 2e20];
        let (coarsened_problem, coarsened_state) = refined_problem
            .coarsen_to_parent(&nonuniform_refined_state, &problem)
            .unwrap();
        assert_eq!(coarsened_problem.mesh.cell_volumes_m3.len(), 1);
        assert!((coarsened_state.species_density_m3[0][0] - 2e20).abs() < 2e14);
        assert!((coarsened_state.lattice_temperature_k[0] - 330.0).abs() < 1e-5);
    }

    #[test]
    fn refines_tetrahedron_and_conserves_cell_extensives() {
        let problem = TcadProblem {
            mesh: tetrahedron_mesh(),
            cell_materials: vec![CellMaterial {
                dielectric: DielectricTensor::isotropic(10.0),
                fixed_charge_c_m3: 0.0,
                thermal_conductivity_w_mk: 1.0,
                volumetric_heat_capacity_j_m3k: 1e6,
            }],
            species: vec![Species {
                name: "electron".into(),
                kind: SpeciesKind::Electron,
                charge_number: -1,
                diffusion_m2_s: 1e-12,
                quantum_effective_mass_kg: None,
                carrier_energy_relaxation_time_s: None,
                initial_density_m3: vec![2e20],
                model: TransportModel::DriftDiffusion {
                    reference_mobility_m2_vs: 1e-3,
                    field_saturation_v_m: 1e7,
                    doping_degradation_m3: 0.0,
                    surface_scattering: 0.0,
                    defect_scattering: 0.0,
                },
            }],
            traps: vec![],
            boundaries: HashMap::from([(
                1,
                BoundaryCondition::OhmicContact {
                    potential_v: 0.0,
                    species_density_m3: vec![2e20],
                },
            )]),
        };
        let state = TcadState {
            potential_v: vec![0.1],
            species_density_m3: vec![vec![2e20]],
            lattice_temperature_k: vec![330.0],
            electron_temperature_k: vec![350.0],
            hole_temperature_k: vec![330.0],
            trap_occupancy: vec![],
        };

        let (refined_problem, refined_state) = problem.refine_marked(&state, &[true]).unwrap();
        assert_eq!(refined_problem.mesh.cell_volumes_m3.len(), 4);
        assert_eq!(refined_problem.mesh.faces.len(), 10);
        assert!(
            (refined_problem.mesh.cell_volumes_m3.iter().sum::<f32>() - 1.0 / 6.0).abs() < 1e-6
        );
        let refined_electron_mass: f32 = refined_problem
            .mesh
            .cell_volumes_m3
            .iter()
            .zip(&refined_state.species_density_m3[0])
            .map(|(volume, density)| volume * density)
            .sum();
        assert!((refined_electron_mass - 2e20 / 6.0).abs() < 2e13);
        refined_problem.validate().unwrap();
        let (_, coarsened_state) = refined_problem
            .coarsen_to_parent(&refined_state, &problem)
            .unwrap();
        assert!((coarsened_state.species_density_m3[0][0] - 2e20).abs() < 2e14);
    }

    #[test]
    fn unstructured_poisson_and_sg_residuals_are_evaluated_on_gpu() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }

        let problem = TcadProblem {
            mesh: two_cell_mesh(),
            cell_materials: vec![
                CellMaterial {
                    dielectric: DielectricTensor::isotropic(10.0),
                    fixed_charge_c_m3: 0.0,
                    thermal_conductivity_w_mk: 1.0,
                    volumetric_heat_capacity_j_m3k: 1.0e6,
                };
                2
            ],
            species: vec![
                Species {
                    name: "electron".into(),
                    kind: SpeciesKind::Electron,
                    charge_number: -1,
                    diffusion_m2_s: 1e-12,
                    quantum_effective_mass_kg: None,
                    carrier_energy_relaxation_time_s: None,
                    initial_density_m3: vec![1e20, 1e20],
                    model: TransportModel::DriftDiffusion {
                        reference_mobility_m2_vs: 1e-3,
                        field_saturation_v_m: 1e7,
                        doping_degradation_m3: 0.0,
                        surface_scattering: 0.0,
                        defect_scattering: 0.0,
                    },
                },
                Species {
                    name: "oxygen vacancy".into(),
                    kind: SpeciesKind::Ion,
                    charge_number: 2,
                    diffusion_m2_s: 1e-15,
                    quantum_effective_mass_kg: None,
                    carrier_energy_relaxation_time_s: None,
                    initial_density_m3: vec![1e23, 1e23],
                    model: TransportModel::MottVariableRangeHopping {
                        localization_length_m: 0.2e-9,
                        characteristic_temperature_k: 1000.0,
                        prefactor_s_m: 1e-8,
                    },
                },
            ],
            traps: vec![],
            boundaries: HashMap::from([
                (
                    1,
                    BoundaryCondition::OhmicContact {
                        potential_v: 0.0,
                        species_density_m3: vec![1e20, 1e23],
                    },
                ),
                (2, BoundaryCondition::BlockingIons),
            ]),
        };
        let state = TcadState {
            potential_v: vec![0.0, 0.1],
            species_density_m3: vec![vec![1e20, 1e20], vec![1e23, 1e23]],
            lattice_temperature_k: vec![300.0; 2],
            electron_temperature_k: vec![300.0; 2],
            hole_temperature_k: vec![300.0; 2],
            trap_occupancy: vec![],
        };
        let step = TcadStep {
            duration_s: 0.0,
            previous_species_density_m3: state.species_density_m3.clone(),
            species_sources_m3_s: vec![vec![0.0; 2]; 2],
            previous_lattice_temperature_k: state.lattice_temperature_k.clone(),
            previous_electron_temperature_k: state.electron_temperature_k.clone(),
            previous_hole_temperature_k: state.hole_temperature_k.clone(),
            previous_trap_occupancy: vec![],
            heat_sources_w_m3: vec![0.0; 2],
        };

        let residual = problem.evaluate_residual_gpu(&state, &step).unwrap();
        assert!(residual.terminal_currents_a.contains_key(&1));
        assert!(residual.terminal_currents_a[&1].is_finite());
        let refinement = problem.refinement_plan_gpu(&state, 0.25).unwrap();
        assert_eq!(residual.poisson_c.len(), 2);
        assert_eq!(refinement.marked_cell_indices, [0, 1]);
        assert!(refinement
            .indicators
            .iter()
            .all(|indicator| *indicator >= 0.25));
        assert_eq!(residual.continuity_particles_s.len(), 2);
        assert_eq!(residual.continuity_particles_s[0].len(), 2);
        assert!(residual.poisson_c.iter().all(|value| value.is_finite()));
        for species_residual in &residual.continuity_particles_s {
            assert!(species_residual.iter().all(|value| value.is_finite()));
            let scale = species_residual[0].abs().max(species_residual[1].abs());
            assert!(scale > 0.0);
            assert!((species_residual[0] + species_residual[1]).abs() < scale * 1e-5);
        }
        assert!(residual
            .lattice_heat_w
            .iter()
            .all(|value| value.is_finite()));
        assert!(residual.lattice_heat_w.iter().sum::<f32>() < 0.0);
        let thermal_state = TcadState {
            potential_v: vec![0.0; 2],
            lattice_temperature_k: vec![310.0, 290.0],
            ..state.clone()
        };
        let thermal_step = TcadStep {
            duration_s: 0.0,
            previous_species_density_m3: thermal_state.species_density_m3.clone(),
            species_sources_m3_s: vec![vec![0.0; 2]; 2],
            previous_lattice_temperature_k: thermal_state.lattice_temperature_k.clone(),
            previous_electron_temperature_k: thermal_state.electron_temperature_k.clone(),
            previous_hole_temperature_k: thermal_state.hole_temperature_k.clone(),
            previous_trap_occupancy: vec![],
            heat_sources_w_m3: vec![0.0; 2],
        };
        let thermal = problem
            .evaluate_residual_gpu(&thermal_state, &thermal_step)
            .unwrap();
        assert!((thermal.lattice_heat_w[0] - 40.0).abs() < 1e-4);
        assert!((thermal.lattice_heat_w[1] + 40.0).abs() < 1e-4);

        let uniform_hot_state = TcadState {
            lattice_temperature_k: vec![310.0; 2],
            ..thermal_state
        };
        let transient_heat_step = TcadStep {
            duration_s: 2.0,
            previous_species_density_m3: uniform_hot_state.species_density_m3.clone(),
            species_sources_m3_s: vec![vec![0.0; 2]; 2],
            previous_lattice_temperature_k: vec![300.0; 2],
            previous_electron_temperature_k: vec![300.0; 2],
            previous_hole_temperature_k: vec![300.0; 2],
            previous_trap_occupancy: vec![],
            heat_sources_w_m3: vec![1.0e6; 2],
        };
        let transient_heat = problem
            .evaluate_residual_gpu(&uniform_hot_state, &transient_heat_step)
            .unwrap();
        for value in transient_heat.lattice_heat_w {
            assert!((value - 2.0e6).abs() < 1.0);
        }

        let mut carrier_problem = problem.clone();
        carrier_problem.species[0].carrier_energy_relaxation_time_s = Some(1e-12);
        let carrier_state = TcadState {
            potential_v: vec![0.0; 2],
            electron_temperature_k: vec![400.0; 2],
            ..state.clone()
        };
        let carrier_step = TcadStep {
            duration_s: 0.0,
            previous_species_density_m3: carrier_state.species_density_m3.clone(),
            species_sources_m3_s: vec![vec![0.0; 2]; 2],
            previous_lattice_temperature_k: carrier_state.lattice_temperature_k.clone(),
            previous_electron_temperature_k: carrier_state.electron_temperature_k.clone(),
            previous_hole_temperature_k: carrier_state.hole_temperature_k.clone(),
            previous_trap_occupancy: vec![],
            heat_sources_w_m3: vec![0.0; 2],
        };
        let carrier_energy = carrier_problem
            .evaluate_residual_gpu(&carrier_state, &carrier_step)
            .unwrap();
        let expected_relaxation_w = 1.5 * 1.380649e-23 * 1e20 * 0.5 * 100.0 / 1e-12;
        for cell in 0..2 {
            assert!(
                (carrier_energy.electron_energy_w[cell] - expected_relaxation_w).abs()
                    < expected_relaxation_w * 1e-5
            );
            assert!(
                (carrier_energy.lattice_heat_w[cell] + expected_relaxation_w).abs()
                    < expected_relaxation_w * 1e-5
            );
        }

        let nano_mesh = UnstructuredMesh::from_faces(
            MeshDimension::TwoD,
            vec![[0.25e-9, 0.5e-9, 0.0], [0.75e-9, 0.5e-9, 0.0]],
            vec![0.5e-27; 2],
            vec![
                MeshFace {
                    area_normal_m2: [-1e-18, 0.0, 0.0],
                    centre_m: [0.0, 0.5e-9, 0.0],
                    owner: 0,
                    neighbour: None,
                    owner_distance_m: 0.25e-9,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(1),
                },
                MeshFace {
                    area_normal_m2: [1e-18, 0.0, 0.0],
                    centre_m: [0.5e-9, 0.5e-9, 0.0],
                    owner: 0,
                    neighbour: Some(1),
                    owner_distance_m: 0.25e-9,
                    neighbour_distance_m: 0.25e-9,
                    boundary_id: None,
                },
                MeshFace {
                    area_normal_m2: [1e-18, 0.0, 0.0],
                    centre_m: [1.0e-9, 0.5e-9, 0.0],
                    owner: 1,
                    neighbour: None,
                    owner_distance_m: 0.25e-9,
                    neighbour_distance_m: 0.0,
                    boundary_id: Some(2),
                },
            ],
        )
        .unwrap();
        let mut classical_problem = problem.clone();
        classical_problem.mesh = nano_mesh;
        let mut quantum_problem = classical_problem.clone();
        quantum_problem.species[0].quantum_effective_mass_kg = Some(0.26 * 9.109_383_7e-31);
        let dg_state = TcadState {
            potential_v: vec![0.0; 2],
            species_density_m3: vec![vec![1e20, 1e22], vec![1e23; 2]],
            lattice_temperature_k: vec![300.0; 2],
            electron_temperature_k: vec![300.0; 2],
            hole_temperature_k: vec![300.0; 2],
            trap_occupancy: vec![],
        };
        let dg_step = TcadStep {
            duration_s: 0.0,
            previous_species_density_m3: dg_state.species_density_m3.clone(),
            species_sources_m3_s: vec![vec![0.0; 2]; 2],
            previous_lattice_temperature_k: dg_state.lattice_temperature_k.clone(),
            previous_electron_temperature_k: dg_state.electron_temperature_k.clone(),
            previous_hole_temperature_k: dg_state.hole_temperature_k.clone(),
            previous_trap_occupancy: vec![],
            heat_sources_w_m3: vec![0.0; 2],
        };
        let classical_flux = classical_problem
            .evaluate_residual_gpu(&dg_state, &dg_step)
            .unwrap();
        let quantum_flux = quantum_problem
            .evaluate_residual_gpu(&dg_state, &dg_step)
            .unwrap();
        assert!(quantum_flux.continuity_particles_s[0]
            .iter()
            .zip(&classical_flux.continuity_particles_s[0])
            .any(|(quantum, classical)| (quantum - classical).abs() > 0.0));

        for tunnel_model in [
            TunnelingModel::Direct {
                barrier_height_ev: 1.0,
                thickness_m: 0.5e-9,
                effective_mass_kg: 0.26 * 9.109_383_7e-31,
            },
            TunnelingModel::FowlerNordheim {
                barrier_height_ev: 1.0,
                effective_mass_kg: 0.26 * 9.109_383_7e-31,
            },
        ] {
            let mut tunneling_problem = classical_problem.clone();
            tunneling_problem.boundaries.insert(
                1,
                BoundaryCondition::TunnelingContact {
                    potential_v: 0.2,
                    species_density_m3: vec![0.5e20, 1e23],
                    model: tunnel_model,
                },
            );
            let tunnel_residual = tunneling_problem
                .evaluate_residual_gpu(&dg_state, &dg_step)
                .unwrap();
            assert!(tunnel_residual.continuity_particles_s[0][0].is_finite());
            assert!(
                (tunnel_residual.continuity_particles_s[0][0]
                    - classical_flux.continuity_particles_s[0][0])
                    .abs()
                    > 0.0
            );
        }

        let mut trap_problem = problem.clone();
        trap_problem.species.push(Species {
            name: "hole".into(),
            kind: SpeciesKind::Hole,
            charge_number: 1,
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
        });
        if let Some(BoundaryCondition::OhmicContact {
            species_density_m3, ..
        }) = trap_problem.boundaries.get_mut(&1)
        {
            species_density_m3.push(1e20);
        }
        trap_problem.traps.push(TrapModel {
            name: "acceptor level".into(),
            electron_species: 0,
            hole_species: 2,
            density_m3: vec![1e27; 2],
            energy_level_ev: 0.05,
            electron_capture_m3_s: 1e-14,
            hole_capture_m3_s: 2e-14,
            electron_emission_s: 1e4,
            hole_emission_s: 2e4,
            empty_charge_number: -1,
            occupied_charge_number: 0,
        });
        let trap_state = TcadState {
            potential_v: vec![0.0; 2],
            species_density_m3: vec![vec![1e20; 2], vec![1e23; 2], vec![1e20; 2]],
            trap_occupancy: vec![vec![0.4; 2]],
            ..state.clone()
        };
        let trap_step = TcadStep {
            duration_s: 1e-6,
            previous_species_density_m3: trap_state.species_density_m3.clone(),
            species_sources_m3_s: vec![vec![0.0; 2]; 3],
            previous_lattice_temperature_k: trap_state.lattice_temperature_k.clone(),
            previous_electron_temperature_k: trap_state.electron_temperature_k.clone(),
            previous_hole_temperature_k: trap_state.hole_temperature_k.clone(),
            previous_trap_occupancy: vec![vec![0.3; 2]],
            heat_sources_w_m3: vec![0.0; 2],
        };
        let trapped = trap_problem
            .evaluate_residual_gpu(&trap_state, &trap_step)
            .unwrap();
        let mut trap_tunnel_problem = trap_problem.clone();
        trap_tunnel_problem.traps[0].electron_capture_m3_s = 0.0;
        trap_tunnel_problem.traps[0].hole_capture_m3_s = 0.0;
        trap_tunnel_problem.traps[0].electron_emission_s = 0.0;
        trap_tunnel_problem.traps[0].hole_emission_s = 0.0;
        let mut trap_tunnel_baseline_problem = trap_tunnel_problem.clone();
        trap_tunnel_baseline_problem.boundaries.insert(
            1,
            BoundaryCondition::OhmicContact {
                potential_v: 0.0,
                species_density_m3: vec![1e20, 1e23, 1e20],
            },
        );
        let trap_tunnel_baseline = trap_tunnel_baseline_problem
            .evaluate_residual_gpu(&trap_state, &trap_step)
            .unwrap();
        trap_tunnel_problem.boundaries.insert(
            1,
            BoundaryCondition::TunnelingContact {
                potential_v: 0.2,
                species_density_m3: vec![0.5e20, 1e23, 0.5e20],
                model: TunnelingModel::TrapAssisted {
                    trap_index: 0,
                    attempt_velocity_m_s: 1e9,
                    characteristic_field_v_m: 1e8,
                },
            },
        );
        let trap_tunnel = trap_tunnel_problem
            .evaluate_residual_gpu(&trap_state, &trap_step)
            .unwrap();
        assert!(
            (trap_tunnel.continuity_particles_s[0][0]
                - trap_tunnel_baseline.continuity_particles_s[0][0])
                .abs()
                > 0.0
        );
        let mut baseline_problem = trap_problem.clone();
        baseline_problem.traps.clear();
        let baseline_state = TcadState {
            trap_occupancy: vec![],
            ..trap_state.clone()
        };
        let baseline_step = TcadStep {
            previous_trap_occupancy: vec![],
            ..trap_step.clone()
        };
        let baseline = baseline_problem
            .evaluate_residual_gpu(&baseline_state, &baseline_step)
            .unwrap();
        let electron_capture_w = (1e27 * (1e-14 * 1e20 * 0.6 - 1e4 * 0.4)) * 0.5;
        let hole_capture_w = (1e27 * (2e-14 * 1e20 * 0.4 - 2e4 * 0.6)) * 0.5;
        let trap_rate_s = 1e-14 * 1e20 * 0.6 - 1e4 * 0.4 - 2e-14 * 1e20 * 0.4 + 2e4 * 0.6;
        let expected_trap_residual = 1e27 * 0.5 * (0.1 / 1e-6 - trap_rate_s);
        let expected_poisson_shift = 1.602176634e-19 * 1e27 * 0.6 * 0.5;
        for cell in 0..2 {
            assert!(
                (trapped.poisson_c[cell] - baseline.poisson_c[cell] - expected_poisson_shift).abs()
                    < expected_poisson_shift * 1e-3
            );
            assert!(
                (trapped.continuity_particles_s[0][cell]
                    - baseline.continuity_particles_s[0][cell]
                    - electron_capture_w)
                    .abs()
                    < electron_capture_w * 1e-5
            );
            assert!(
                (trapped.continuity_particles_s[2][cell]
                    - baseline.continuity_particles_s[2][cell]
                    - hole_capture_w)
                    .abs()
                    < hole_capture_w * 1e-5
            );
            assert!(
                (trapped.trap_occupancy_particles_s[0][cell] - expected_trap_residual).abs()
                    < expected_trap_residual * 1e-5
            );
        }
    }

    #[test]
    fn coupled_newton_solves_anchored_gpu_system() {
        if crate::gpu::GpuRuntime::global().is_none() {
            return;
        }
        let problem = TcadProblem {
            mesh: square_cell_mesh(),
            cell_materials: vec![CellMaterial {
                dielectric: DielectricTensor::isotropic(10.0),
                fixed_charge_c_m3: 0.0,
                thermal_conductivity_w_mk: 1.0,
                volumetric_heat_capacity_j_m3k: 1.0e6,
            }],
            species: vec![Species {
                name: "electron".into(),
                kind: SpeciesKind::Electron,
                charge_number: -1,
                diffusion_m2_s: 1e-12,
                quantum_effective_mass_kg: None,
                carrier_energy_relaxation_time_s: None,
                initial_density_m3: vec![1e6],
                model: TransportModel::DriftDiffusion {
                    reference_mobility_m2_vs: 1e-3,
                    field_saturation_v_m: 1e7,
                    doping_degradation_m3: 0.0,
                    surface_scattering: 0.0,
                    defect_scattering: 0.0,
                },
            }],
            traps: vec![],
            boundaries: HashMap::from([(
                1,
                BoundaryCondition::OhmicContact {
                    potential_v: 0.0,
                    species_density_m3: vec![1e6],
                },
            )]),
        };
        let state = TcadState {
            potential_v: vec![0.1],
            species_density_m3: vec![vec![1e6]],
            lattice_temperature_k: vec![300.0],
            electron_temperature_k: vec![350.0],
            hole_temperature_k: vec![280.0],
            trap_occupancy: vec![],
        };
        let step = TcadStep {
            duration_s: 1.0,
            previous_species_density_m3: vec![vec![1e6]],
            species_sources_m3_s: vec![vec![0.0]],
            previous_lattice_temperature_k: vec![320.0],
            previous_electron_temperature_k: vec![350.0],
            previous_hole_temperature_k: vec![280.0],
            previous_trap_occupancy: vec![],
            heat_sources_w_m3: vec![0.0],
        };
        let (solved, report) = problem
            .solve_coupled_gpu(
                &state,
                &step,
                CoupledNewtonConfig {
                    max_iterations: 8,
                    residual_tolerance: 5e-3,
                    linear_tolerance: 1e-3,
                    krylov_restart: 8,
                    krylov_max_iterations: 40,
                    damping: 1.0,
                    temperature_floor_k: 50.0,
                },
            )
            .unwrap();
        assert!(report.converged, "{report:?}");
        assert!(report.final_residual_norm <= 5e-3);
        assert!(solved.potential_v[0].abs() < 1e-3);
        assert!((solved.lattice_temperature_k[0] - 320.0).abs() < 0.1);
        assert!((solved.electron_temperature_k[0] - 320.0).abs() < 0.1);
        assert!((solved.hole_temperature_k[0] - 320.0).abs() < 0.1);

        let (mixed_state, mixed_report) = problem
            .solve_mixed_mode_gpu(
                &state,
                &step,
                CoupledNewtonConfig {
                    max_iterations: 8,
                    residual_tolerance: 5e-3,
                    linear_tolerance: 1e-3,
                    krylov_restart: 8,
                    krylov_max_iterations: 40,
                    damping: 1.0,
                    temperature_floor_k: 50.0,
                },
                MixedModeConfig {
                    boundary_id: 1,
                    source: CircuitVoltageSource::Pulse {
                        low_v: 0.0,
                        high_v: 0.2,
                        delay_s: 0.1,
                        rise_s: 0.01,
                        fall_s: 0.01,
                        width_s: 0.1,
                        period_s: 1.0,
                    },
                    series_resistance_ohm: 1e3,
                    shunt_capacitance_f: 1e-3,
                    previous_terminal_voltage_v: 0.1,
                    current_limit_a: Some(5e-5),
                    time_s: 0.15,
                },
            )
            .unwrap();
        assert!(mixed_report.newton.converged, "{mixed_report:?}");
        assert!(mixed_report.terminal_voltage_v.is_finite());
        assert!(mixed_report.terminal_current_a.is_finite());
        assert!(mixed_report.source_current_a.is_finite());
        assert!(mixed_state.potential_v[0].is_finite());

        let mut multi_problem = problem.clone();
        let mut faces = square_cell_mesh().faces;
        faces[2].boundary_id = Some(2);
        faces[3].boundary_id = Some(2);
        multi_problem.mesh = UnstructuredMesh::from_faces(
            MeshDimension::TwoD,
            vec![[0.5, 0.5, 0.0]],
            vec![1.0],
            faces,
        )
        .unwrap();
        multi_problem.boundaries.insert(
            2,
            BoundaryCondition::OhmicContact {
                potential_v: 0.0,
                species_density_m3: vec![1e6],
            },
        );
        let mna = crate::tcad_mna::MnaCircuit::new(
            3,
            std::collections::BTreeMap::from([(1, 1), (2, 2)]),
            vec![
                crate::tcad_mna::MnaElement::VoltageSource {
                    from_node: 1,
                    to_node: 0,
                    source: CircuitVoltageSource::Dc { voltage_v: 0.0 },
                },
                crate::tcad_mna::MnaElement::VoltageSource {
                    from_node: 2,
                    to_node: 0,
                    source: CircuitVoltageSource::Dc { voltage_v: 0.0 },
                },
            ],
        )
        .unwrap();
        let previous_mna = crate::tcad_mna::MnaTransientState {
            node_voltages_v: vec![0.0; 3],
            branch_currents_a: vec![0.0; 2],
        };
        let (mna_state, mna_report) = multi_problem
            .solve_mixed_mode_mna_gpu(
                &state,
                &step,
                CoupledNewtonConfig {
                    max_iterations: 12,
                    residual_tolerance: 1e-2,
                    linear_tolerance: 1e-3,
                    krylov_restart: 8,
                    krylov_max_iterations: 50,
                    damping: 1.0,
                    temperature_floor_k: 50.0,
                },
                &mna,
                &previous_mna,
                0.15,
            )
            .unwrap();
        assert!(mna_report.newton.converged, "{:?}", mna_report.newton);
        assert_eq!(mna_report.terminal_voltages_v.len(), 2);
        assert!(mna_state.potential_v[0].is_finite());
    }
}
