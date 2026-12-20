use crate::tcad::{
    BoundaryCondition, CircuitVoltageSource, CoupledNewtonConfig, CoupledNewtonReport, TcadError,
    TcadProblem, TcadState, TcadStep,
};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy)]
/// Circuit branch currents are oriented from `from_node` to `to_node`; node 0 is ground.
pub enum MnaElement {
    Resistor {
        from_node: usize,
        to_node: usize,
        resistance_ohm: f32,
    },
    Capacitor {
        from_node: usize,
        to_node: usize,
        capacitance_f: f32,
    },
    Inductor {
        from_node: usize,
        to_node: usize,
        inductance_h: f32,
    },
    VoltageSource {
        from_node: usize,
        to_node: usize,
        source: CircuitVoltageSource,
    },
    CurrentSource {
        from_node: usize,
        to_node: usize,
        current_a: f32,
    },
}

#[derive(Debug, Clone)]
pub struct MnaCircuit {
    node_count: usize,
    terminal_nodes: BTreeMap<u32, usize>,
    elements: Vec<MnaElement>,
    branch_indices: Vec<Option<usize>>,
    branch_count: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MnaTransientState {
    /// Node zero is ground and must have a voltage of zero.
    pub node_voltages_v: Vec<f32>,
    /// One history current for every inductor/voltage-source branch unknown.
    pub branch_currents_a: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MnaMixedModeReport {
    pub newton: CoupledNewtonReport,
    pub terminal_voltages_v: BTreeMap<u32, f32>,
    pub terminal_currents_a: BTreeMap<u32, f32>,
    pub circuit_state: MnaTransientState,
}

impl MnaCircuit {
    pub fn new(
        node_count: usize,
        terminal_nodes: BTreeMap<u32, usize>,
        elements: Vec<MnaElement>,
    ) -> Result<Self, TcadError> {
        if node_count < 2 || terminal_nodes.is_empty() {
            return Err(TcadError::InvalidModel(
                "MNA требует узлы помимо земли и хотя бы один контакт TCAD".into(),
            ));
        }
        if terminal_nodes
            .values()
            .any(|node| *node == 0 || *node >= node_count)
        {
            return Err(TcadError::InvalidModel(
                "Контакт TCAD должен быть подключён к ненулевому узлу MNA".into(),
            ));
        }
        let mut branch_indices = Vec::with_capacity(elements.len());
        let mut branch_count = 0usize;
        for element in &elements {
            let (from, to) = match element {
                MnaElement::Resistor {
                    from_node,
                    to_node,
                    resistance_ohm,
                } => {
                    if !resistance_ohm.is_finite() || *resistance_ohm <= 0.0 {
                        return Err(TcadError::InvalidModel("MNA resistor требует R > 0".into()));
                    }
                    (*from_node, *to_node)
                }
                MnaElement::Capacitor {
                    from_node,
                    to_node,
                    capacitance_f,
                } => {
                    if !capacitance_f.is_finite() || *capacitance_f < 0.0 {
                        return Err(TcadError::InvalidModel(
                            "MNA capacitor требует C >= 0".into(),
                        ));
                    }
                    (*from_node, *to_node)
                }
                MnaElement::Inductor {
                    from_node,
                    to_node,
                    inductance_h,
                } => {
                    if !inductance_h.is_finite() || *inductance_h <= 0.0 {
                        return Err(TcadError::InvalidModel("MNA inductor требует L > 0".into()));
                    }
                    branch_indices.push(Some(branch_count));
                    branch_count += 1;
                    (*from_node, *to_node)
                }
                MnaElement::VoltageSource {
                    from_node,
                    to_node,
                    source,
                } => {
                    source.validate()?;
                    branch_indices.push(Some(branch_count));
                    branch_count += 1;
                    (*from_node, *to_node)
                }
                MnaElement::CurrentSource {
                    from_node,
                    to_node,
                    current_a,
                } => {
                    if !current_a.is_finite() {
                        return Err(TcadError::InvalidModel(
                            "MNA current source должен быть конечным".into(),
                        ));
                    }
                    (*from_node, *to_node)
                }
            };
            if from >= node_count || to >= node_count || from == to {
                return Err(TcadError::InvalidModel(
                    "MNA element содержит неверные или совпадающие узлы".into(),
                ));
            }
            if !matches!(
                element,
                MnaElement::Inductor { .. } | MnaElement::VoltageSource { .. }
            ) {
                branch_indices.push(None);
            }
        }
        Ok(Self {
            node_count,
            terminal_nodes,
            elements,
            branch_indices,
            branch_count,
        })
    }

    fn validate_step(
        &self,
        history: &MnaTransientState,
        duration_s: f32,
        time_s: f32,
    ) -> Result<(), TcadError> {
        if history.node_voltages_v.len() != self.node_count
            || history.branch_currents_a.len() != self.branch_count
            || history
                .node_voltages_v
                .iter()
                .any(|value| !value.is_finite())
            || history
                .branch_currents_a
                .iter()
                .any(|value| !value.is_finite())
            || history.node_voltages_v[0].abs() > 1e-7
            || !duration_s.is_finite()
            || duration_s <= 0.0
            || !time_s.is_finite()
            || time_s < 0.0
        {
            return Err(TcadError::InvalidState(
                "Некорректное предыдущее состояние или шаг MNA".into(),
            ));
        }
        Ok(())
    }

    fn residual(
        &self,
        node_voltages_v: &[f32],
        branch_currents_a: &[f32],
        terminal_currents_a: &HashMap<u32, f32>,
        history: &MnaTransientState,
        duration_s: f32,
        time_s: f32,
    ) -> Result<Vec<f32>, TcadError> {
        if node_voltages_v.len() != self.node_count || branch_currents_a.len() != self.branch_count
        {
            return Err(TcadError::InvalidState(
                "Вектор неизвестных MNA имеет неверный размер".into(),
            ));
        }
        let mut kcl = vec![0.0f32; self.node_count - 1];
        let add_branch_current = |kcl: &mut [f32], from: usize, to: usize, current: f32| {
            if from != 0 {
                kcl[from - 1] += current;
            }
            if to != 0 {
                kcl[to - 1] -= current;
            }
        };
        let mut branch_equations = vec![0.0f32; self.branch_count];
        for (element_index, element) in self.elements.iter().enumerate() {
            match element {
                MnaElement::Resistor {
                    from_node,
                    to_node,
                    resistance_ohm,
                } => {
                    let current =
                        (node_voltages_v[*from_node] - node_voltages_v[*to_node]) / resistance_ohm;
                    add_branch_current(&mut kcl, *from_node, *to_node, current);
                }
                MnaElement::Capacitor {
                    from_node,
                    to_node,
                    capacitance_f,
                } => {
                    let old_voltage =
                        history.node_voltages_v[*from_node] - history.node_voltages_v[*to_node];
                    let current = capacitance_f
                        * (node_voltages_v[*from_node] - node_voltages_v[*to_node] - old_voltage)
                        / duration_s;
                    add_branch_current(&mut kcl, *from_node, *to_node, current);
                }
                MnaElement::Inductor {
                    from_node,
                    to_node,
                    inductance_h,
                } => {
                    let branch = self.branch_indices[element_index].unwrap();
                    let current = branch_currents_a[branch];
                    add_branch_current(&mut kcl, *from_node, *to_node, current);
                    branch_equations[branch] = node_voltages_v[*from_node]
                        - node_voltages_v[*to_node]
                        - inductance_h / duration_s * (current - history.branch_currents_a[branch]);
                }
                MnaElement::VoltageSource {
                    from_node,
                    to_node,
                    source,
                } => {
                    let branch = self.branch_indices[element_index].unwrap();
                    add_branch_current(&mut kcl, *from_node, *to_node, branch_currents_a[branch]);
                    branch_equations[branch] = node_voltages_v[*from_node]
                        - node_voltages_v[*to_node]
                        - source.voltage_at(time_s);
                }
                MnaElement::CurrentSource {
                    from_node,
                    to_node,
                    current_a,
                } => add_branch_current(&mut kcl, *from_node, *to_node, *current_a),
            }
        }
        for (boundary_id, node) in &self.terminal_nodes {
            let current = terminal_currents_a.get(boundary_id).ok_or_else(|| {
                TcadError::InvalidState(format!(
                    "TCAD не вычислил ток контакта {boundary_id} для MNA"
                ))
            })?;
            if !current.is_finite() {
                return Err(TcadError::InvalidState(
                    "MNA получил неконечный ток TCAD".into(),
                ));
            }
            // FVM terminal current is positive from the device into the circuit node.
            kcl[node - 1] -= current;
        }
        kcl.extend(branch_equations);
        Ok(kcl)
    }

    fn residual_scales(
        &self,
        history: &MnaTransientState,
        duration_s: f32,
        time_s: f32,
    ) -> Vec<f32> {
        let mut current_scale = 1e-12f32;
        let mut voltage_scale = history
            .node_voltages_v
            .iter()
            .fold(1.0f32, |scale, voltage| scale.max(voltage.abs()));
        for element in &self.elements {
            match element {
                MnaElement::Resistor {
                    from_node,
                    to_node,
                    resistance_ohm,
                } => {
                    current_scale = current_scale.max(
                        (history.node_voltages_v[*from_node] - history.node_voltages_v[*to_node])
                            .abs()
                            / resistance_ohm,
                    );
                }
                MnaElement::Capacitor { capacitance_f, .. } => {
                    current_scale = current_scale
                        .max(capacitance_f * voltage_scale / duration_s.max(f32::MIN_POSITIVE));
                }
                MnaElement::Inductor { .. } => {}
                MnaElement::VoltageSource { source, .. } => {
                    voltage_scale = voltage_scale.max(source.voltage_at(time_s).abs());
                }
                MnaElement::CurrentSource { current_a, .. } => {
                    current_scale = current_scale.max(current_a.abs());
                }
            }
        }
        current_scale = current_scale.max(
            history
                .branch_currents_a
                .iter()
                .fold(0.0f32, |scale, current| scale.max(current.abs())),
        );
        let mut scales = vec![current_scale; self.node_count - 1];
        scales.extend(std::iter::repeat_n(voltage_scale, self.branch_count));
        scales
    }

    fn unknown_scales(&self, history: &MnaTransientState, time_s: f32) -> Vec<f32> {
        let voltage_scale = self
            .elements
            .iter()
            .filter_map(|element| match element {
                MnaElement::VoltageSource { source, .. } => Some(source.voltage_at(time_s).abs()),
                _ => None,
            })
            .fold(
                history
                    .node_voltages_v
                    .iter()
                    .fold(1.0f32, |scale, value| scale.max(value.abs())),
                f32::max,
            );
        let current_scale = history
            .branch_currents_a
            .iter()
            .fold(1e-3f32, |scale, value| scale.max(value.abs()));
        let mut scales = vec![voltage_scale; self.node_count - 1];
        scales.extend(std::iter::repeat_n(current_scale, self.branch_count));
        scales
    }
}

impl TcadProblem {
    pub fn solve_mixed_mode_mna_gpu(
        &self,
        initial_state: &TcadState,
        step: &TcadStep,
        config: CoupledNewtonConfig,
        circuit: &MnaCircuit,
        previous_circuit_state: &MnaTransientState,
        time_s: f32,
    ) -> Result<(TcadState, MnaMixedModeReport), TcadError> {
        self.validate()?;
        initial_state.validate(self)?;
        step.validate(self)?;
        circuit.validate_step(previous_circuit_state, step.duration_s, time_s)?;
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
                "Некорректная конфигурация coupled Newton для MNA".into(),
            ));
        }
        for boundary_id in circuit.terminal_nodes.keys() {
            let condition = self.boundaries.get(boundary_id).ok_or_else(|| {
                TcadError::InvalidModel(format!("Не задан контакт {boundary_id}"))
            })?;
            if !matches!(
                condition,
                BoundaryCondition::OhmicContact { .. }
                    | BoundaryCondition::SchottkyContact { .. }
                    | BoundaryCondition::TunnelingContact { .. }
            ) {
                return Err(TcadError::InvalidModel(format!(
                    "Граница {boundary_id} не является электрическим контактом"
                )));
            }
        }

        let runtime = crate::gpu::GpuRuntime::global()
            .ok_or_else(|| TcadError::Gpu("GPU Mixed-Mode MNA недоступен".into()))?;
        let cells = self.mesh.cell_volumes_m3.len();
        let species_count = self.species.len();
        let field_stride = species_count + 4 + self.traps.len();
        let field_unknowns = cells
            .checked_mul(field_stride)
            .ok_or_else(|| TcadError::InvalidState("Размер TCAD/MNA системы переполнен".into()))?;
        let circuit_unknowns = circuit.node_count - 1 + circuit.branch_count;
        let unknowns = field_unknowns + circuit_unknowns;
        let mut state = initial_state.clone();
        let mut field_vector = state.flatten_newton(self);
        let initial_tcad_residual = self.evaluate_residual_gpu(&state, step)?;
        let field_residual_scales = initial_tcad_residual.newton_scales(self, &state, step)?;
        let field_scales = state.newton_scales(self);
        let circuit_scales = circuit.unknown_scales(previous_circuit_state, time_s);
        let mut unknown_vector = field_vector.clone();
        unknown_vector.extend(
            previous_circuit_state
                .node_voltages_v
                .iter()
                .skip(1)
                .copied(),
        );
        unknown_vector.extend(previous_circuit_state.branch_currents_a.iter().copied());
        let mut unknown_scales = field_scales;
        unknown_scales.extend(circuit_scales);

        let voltage_map = |values: &[f32]| {
            let mut node_voltages = vec![0.0; circuit.node_count];
            node_voltages[1..].copy_from_slice(&values[..circuit.node_count - 1]);
            node_voltages
        };
        let evaluate = |field_values: &[f32],
                        circuit_values: &[f32]|
         -> Result<(Vec<f32>, HashMap<u32, f32>), TcadError> {
            let candidate_state = TcadState::from_newton_vector(self, field_values)?;
            let nodes = voltage_map(&circuit_values[..circuit.node_count - 1]);
            let mut problem = self.clone();
            for (boundary_id, node) in &circuit.terminal_nodes {
                let boundary = problem.boundaries.get_mut(boundary_id).unwrap();
                match boundary {
                    BoundaryCondition::OhmicContact { potential_v, .. }
                    | BoundaryCondition::SchottkyContact { potential_v, .. }
                    | BoundaryCondition::TunnelingContact { potential_v, .. } => {
                        *potential_v = nodes[*node];
                    }
                    _ => unreachable!("contact condition validated before Newton"),
                }
            }
            let tcad_residual = problem.evaluate_residual_gpu(&candidate_state, step)?;
            let terminal_currents = tcad_residual.terminal_currents_a.clone();
            let mut normalized = tcad_residual.flatten_newton(self)?;
            for (value, scale) in normalized.iter_mut().zip(&field_residual_scales) {
                *value /= scale;
            }
            let branch_start = circuit.node_count - 1;
            let branch_currents = &circuit_values[branch_start..];
            let circuit_residual = circuit.residual(
                &nodes,
                branch_currents,
                &terminal_currents,
                previous_circuit_state,
                step.duration_s,
                time_s,
            )?;
            let residual_scales =
                circuit.residual_scales(previous_circuit_state, step.duration_s, time_s);
            normalized.extend(
                circuit_residual
                    .iter()
                    .zip(residual_scales)
                    .map(|(value, scale)| value / scale),
            );
            Ok((normalized, terminal_currents))
        };

        let (mut residual, mut terminal_currents) =
            evaluate(&field_vector, &unknown_vector[field_unknowns..])?;
        let initial_norm = residual
            .iter()
            .fold(0.0f32, |norm, value| norm.max(value.abs()));
        if !initial_norm.is_finite() {
            return Err(TcadError::InvalidState(
                "Начальная MNA невязка не является конечной".into(),
            ));
        }
        let convergence_target = config.residual_tolerance * initial_norm;
        let mut current_norm = initial_norm;
        let mut update_norm = 0.0;
        for iteration in 0..config.max_iterations {
            if current_norm <= convergence_target || current_norm <= f32::MIN_POSITIVE {
                return Ok((
                    state,
                    build_report(
                        circuit,
                        unknown_vector,
                        terminal_currents,
                        CoupledNewtonReport {
                            iterations: iteration,
                            initial_residual_norm: initial_norm,
                            final_residual_norm: current_norm,
                            final_update_norm: update_norm,
                            converged: true,
                        },
                    ),
                ));
            }
            let rhs = residual.iter().map(|value| -*value).collect::<Vec<_>>();
            let mut apply_jacobian = |direction: &[f32]| {
                let norm = crate::tcad::vector_norm(direction);
                if norm <= f32::MIN_POSITIVE {
                    return Ok(vec![0.0; unknowns]);
                }
                let epsilon = (1e-3 / norm).clamp(1e-6, 1e-2);
                let perturbed_field = runtime.tcad_apply_newton_update_gpu_f32(
                    &unknown_vector[..field_unknowns],
                    &unknown_scales[..field_unknowns],
                    &direction[..field_unknowns],
                    field_stride,
                    species_count,
                    field_unknowns,
                    epsilon,
                    config.temperature_floor_k,
                )?;
                let perturbed_circuit: Vec<f32> = unknown_vector[field_unknowns..]
                    .iter()
                    .zip(&unknown_scales[field_unknowns..])
                    .zip(&direction[field_unknowns..])
                    .map(|((value, scale), direction)| value + epsilon * scale * direction)
                    .collect();
                let (mut product, _) = evaluate(&perturbed_field, &perturbed_circuit)?;
                for (value, base) in product.iter_mut().zip(&residual) {
                    *value = (*value - base) / epsilon;
                }
                Ok(product)
            };
            let update = crate::tcad::fgmres(
                &rhs,
                config.krylov_restart,
                config.krylov_max_iterations,
                config.linear_tolerance,
                &crate::tcad::IdentityTcadPreconditioner,
                &mut apply_jacobian,
            )?;
            let mut damping = config.damping;
            let mut accepted = None;
            for _ in 0..10 {
                let candidate_field = runtime.tcad_apply_newton_update_gpu_f32(
                    &unknown_vector[..field_unknowns],
                    &unknown_scales[..field_unknowns],
                    &update[..field_unknowns],
                    field_stride,
                    species_count,
                    field_unknowns,
                    damping,
                    config.temperature_floor_k,
                )?;
                let candidate_circuit: Vec<f32> = unknown_vector[field_unknowns..]
                    .iter()
                    .zip(&unknown_scales[field_unknowns..])
                    .zip(&update[field_unknowns..])
                    .map(|((value, scale), delta)| value + damping * scale * delta)
                    .collect();
                let (candidate_residual, currents) =
                    evaluate(&candidate_field, &candidate_circuit)?;
                let candidate_norm = candidate_residual
                    .iter()
                    .fold(0.0f32, |norm, value| norm.max(value.abs()));
                if candidate_norm < current_norm || candidate_norm <= convergence_target {
                    accepted = Some((
                        candidate_field,
                        candidate_circuit,
                        candidate_residual,
                        currents,
                        candidate_norm,
                    ));
                    break;
                }
                damping *= 0.5;
            }
            let Some((next_field, next_circuit, next_residual, currents, next_norm)) = accepted
            else {
                return Err(TcadError::Gpu(format!(
                    "MNA Newton line search не уменьшил невязку на итерации {}",
                    iteration + 1
                )));
            };
            update_norm = crate::tcad::vector_norm(&update) * damping;
            state = TcadState::from_newton_vector(self, &next_field)?;
            field_vector = next_field;
            unknown_vector = field_vector;
            unknown_vector.extend(next_circuit);
            residual = next_residual;
            terminal_currents = currents;
            current_norm = next_norm;
        }
        let converged = current_norm <= convergence_target;
        Ok((
            state,
            build_report(
                circuit,
                unknown_vector,
                terminal_currents,
                CoupledNewtonReport {
                    iterations: config.max_iterations,
                    initial_residual_norm: initial_norm,
                    final_residual_norm: current_norm,
                    final_update_norm: update_norm,
                    converged,
                },
            ),
        ))
    }
}

fn build_report(
    circuit: &MnaCircuit,
    unknowns: Vec<f32>,
    terminal_currents: HashMap<u32, f32>,
    newton: CoupledNewtonReport,
) -> MnaMixedModeReport {
    let circuit_unknowns =
        &unknowns[unknowns.len() - (circuit.node_count - 1 + circuit.branch_count)..];
    let mut node_voltages = vec![0.0; circuit.node_count];
    node_voltages[1..].copy_from_slice(&circuit_unknowns[..circuit.node_count - 1]);
    let branch_currents = circuit_unknowns[circuit.node_count - 1..].to_vec();
    let terminal_voltages_v = circuit
        .terminal_nodes
        .iter()
        .map(|(boundary, node)| (*boundary, node_voltages[*node]))
        .collect();
    MnaMixedModeReport {
        newton,
        terminal_voltages_v,
        terminal_currents_a: terminal_currents.into_iter().collect(),
        circuit_state: MnaTransientState {
            node_voltages_v: node_voltages,
            branch_currents_a: branch_currents,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mna_resolves_resistive_node_and_voltage_source_branch() {
        let circuit = MnaCircuit::new(
            2,
            BTreeMap::from([(7, 1)]),
            vec![
                MnaElement::Resistor {
                    from_node: 1,
                    to_node: 0,
                    resistance_ohm: 1000.0,
                },
                MnaElement::VoltageSource {
                    from_node: 1,
                    to_node: 0,
                    source: CircuitVoltageSource::Dc { voltage_v: 1.0 },
                },
            ],
        )
        .unwrap();
        let history = MnaTransientState {
            node_voltages_v: vec![0.0, 0.0],
            branch_currents_a: vec![0.0],
        };
        let residual = circuit
            .residual(
                &[0.0, 1.0],
                &[0.0],
                &HashMap::from([(7, 0.001)]),
                &history,
                1e-9,
                0.0,
            )
            .unwrap();
        assert!(residual.iter().all(|value| value.abs() < 1e-7));
    }

    #[test]
    fn mna_uses_backward_euler_for_capacitor_and_inductor() {
        let circuit = MnaCircuit::new(
            2,
            BTreeMap::from([(1, 1)]),
            vec![
                MnaElement::Capacitor {
                    from_node: 1,
                    to_node: 0,
                    capacitance_f: 0.5,
                },
                MnaElement::Inductor {
                    from_node: 1,
                    to_node: 0,
                    inductance_h: 2.0,
                },
            ],
        )
        .unwrap();
        let history = MnaTransientState {
            node_voltages_v: vec![0.0, 1.0],
            branch_currents_a: vec![0.25],
        };
        let residual = circuit
            .residual(
                &[0.0, 2.0],
                &[0.5],
                &HashMap::from([(1, 1.5)]),
                &history,
                0.5,
                0.0,
            )
            .unwrap();
        assert!(residual[0].abs() < 1e-7);
        assert!((residual[1] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn mna_rejects_nonpositive_resistance() {
        assert!(MnaCircuit::new(
            2,
            BTreeMap::from([(1, 1)]),
            vec![MnaElement::Resistor {
                from_node: 1,
                to_node: 0,
                resistance_ohm: 0.0,
            }],
        )
        .is_err());
    }
}
