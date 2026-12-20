@group(0) @binding(0) var<storage, read> params_u: array<u32>;
@group(0) @binding(1) var<storage, read> mesh_u: array<u32>;
@group(0) @binding(2) var<storage, read> data_f: array<f32>;
@group(0) @binding(3) var<storage, read_write> residual: array<f32>;

const Q_E: f32 = 1.602176634e-19;
const EPS0: f32 = 8.8541878128e-12;
const KB: f32 = 1.380649e-23;
const KB_EV: f32 = 8.617333262145e-5;
const HBAR: f32 = 1.054571817e-34;
const PI: f32 = 3.141592653589793;
const NO_CELL: u32 = 0xffffffffu;

fn bernoulli(x: f32) -> f32 {
    if (abs(x) < 1e-3) {
        return 1.0 - 0.5 * x + x * x / 12.0;
    }
    if (x > 50.0) {
        return x * exp(-x);
    }
    if (x < -50.0) {
        return -x;
    }
    return x / (exp(x) - 1.0);
}

fn density_at(species: u32, cell: u32) -> f32 {
    return data_f[params_u[18] + species * params_u[0] + cell];
}

fn epsilon_projection(cell: u32, normal: vec3<f32>) -> f32 {
    let base = params_u[12] + cell * 12u;
    let row0 = vec3<f32>(data_f[base], data_f[base + 1u], data_f[base + 2u]);
    let row1 = vec3<f32>(data_f[base + 4u], data_f[base + 5u], data_f[base + 6u]);
    let row2 = vec3<f32>(data_f[base + 8u], data_f[base + 9u], data_f[base + 10u]);
    let tensor_normal = vec3<f32>(dot(row0, normal), dot(row1, normal), dot(row2, normal));
    return dot(normal, tensor_normal);
}

fn species_parameter(species: u32, parameter: u32) -> f32 {
    return data_f[params_u[17] + species * 5u + parameter];
}

fn density_gradient_potential(species: u32, cell: u32) -> f32 {
    let effective_mass = species_parameter(species, 3u);
    if (effective_mass <= 0.0) {
        return 0.0;
    }
    let root_density = sqrt(max(density_at(species, cell), 1.0));
    let first_face = mesh_u[params_u[4] + cell];
    let last_face = mesh_u[params_u[4] + cell + 1u];
    var laplacian_sum = 0.0;
    for (var incidence = first_face; incidence < last_face; incidence = incidence + 1u) {
        let face_ref = bitcast<i32>(mesh_u[params_u[5] + incidence]);
        var face = u32(face_ref);
        if (face_ref < 0) {
            face = u32(-face_ref - 1);
        }
        let pair_offset = params_u[6] + face * 2u;
        let owner = mesh_u[pair_offset];
        let neighbour = mesh_u[pair_offset + 1u];
        var other = owner;
        if (face_ref >= 0) {
            other = neighbour;
        }
        if (other != NO_CELL) {
            let geometry_offset = params_u[8] + face * 4u;
            let area_vector = vec3<f32>(
                data_f[geometry_offset],
                data_f[geometry_offset + 1u],
                data_f[geometry_offset + 2u]
            );
            let distance = data_f[geometry_offset + 3u]
                + data_f[params_u[9] + face];
            let other_root_density = sqrt(max(density_at(species, other), 1.0));
            laplacian_sum += length(area_vector) / distance
                * (other_root_density - root_density);
        }
    }
    let volume = data_f[params_u[14] + cell];
    let laplacian = laplacian_sum / volume;
    let quantum_length = HBAR / sqrt(effective_mass) / sqrt(2.0 * Q_E);
    return -quantum_length * quantum_length * laplacian / root_density;
}

fn temperature_for_species(cell: u32, kind: u32) -> f32 {
    let base = params_u[16] + cell * 4u;
    if (kind == 0u) {
        return data_f[base + 1u];
    }
    if (kind == 1u) {
        return data_f[base + 2u];
    }
    return data_f[base];
}

fn effective_diffusion(
    species: u32,
    cell: u32,
    other: u32,
    density: f32,
    field: f32,
    temperature: f32
) -> f32 {
    let charge = abs(species_parameter(species, 0u));
    let base_diffusion = species_parameter(species, 1u);
    let model_offset = params_u[21] + species * 8u;
    let model = u32(data_f[model_offset]);
    let p1 = data_f[model_offset + 1u];
    let p2 = data_f[model_offset + 2u];
    let p3 = data_f[model_offset + 3u];
    if (model == 0u) {
        var fixed = abs(data_f[params_u[13] + cell]);
        if (other != NO_CELL) {
            fixed = 0.5 * (fixed + abs(data_f[params_u[13] + other]));
        }
        let doping = fixed / Q_E;
        let field_factor = 1.0 + field / max(p2, 1e-30);
        let scattering = 1.0 + p3 * doping
            + data_f[model_offset + 4u]
            + data_f[model_offset + 5u];
        return base_diffusion / max(field_factor * scattering, 1e-30);
    }
    if (model == 1u) {
        let conductivity = p3 * exp(-pow(p2 / temperature, 0.25));
        return conductivity * KB * temperature
            / (Q_E * Q_E * charge * charge * max(density, 1.0));
    }
    if (model == 2u) {
        let conductivity = p1 * exp(clamp(p2 * sqrt(max(field, 0.0)), -80.0, 80.0));
        return conductivity * KB * temperature
            / (Q_E * Q_E * charge * charge * max(density, 1.0));
    }
    let activation = p2 / (KB_EV * temperature);
    let argument = min(abs(p3 * field), 80.0);
    var sinh_ratio = 1.0;
    if (argument < 1e-3) {
        sinh_ratio += argument * argument / 6.0;
    } else {
        sinh_ratio = 0.5 * (exp(argument) - exp(-argument)) / argument;
    }
    let mobility = p1 * exp(-activation) * sinh_ratio;
    return mobility * KB * temperature / (Q_E * charge);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell = gid.x;
    let cells = params_u[0];
    let faces = params_u[1];
    let species_count = params_u[2];
    let time_step = bitcast<f32>(params_u[3]);
    if (cell >= cells) {
        return;
    }

    let trap_count = params_u[28];
    let equation_stride = species_count + 4u + trap_count;
    var charge_density = data_f[params_u[13] + cell];
    for (var species = 0u; species < species_count; species = species + 1u) {
        charge_density += species_parameter(species, 0u) * Q_E * density_at(species, cell);
    }
    for (var trap = 0u; trap < trap_count; trap = trap + 1u) {
        let config = params_u[29] + trap * 9u;
        let occupancy = data_f[params_u[30] + trap * cells + cell];
        let trap_density = data_f[params_u[32] + trap * cells + cell];
        let charge_number = data_f[config + 6u]
            + occupancy * (data_f[config + 7u] - data_f[config + 6u]);
        charge_density += Q_E * trap_density * charge_number;
    }
    let volume = data_f[params_u[14] + cell];
    var poisson = -charge_density * volume;
    var thermal_conduction = 0.0;
    var joule_heating = 0.0;
    var electron_energy_conduction = 0.0;
    var hole_energy_conduction = 0.0;
    var electron_joule_heating = 0.0;
    var hole_joule_heating = 0.0;
    var carrier_to_lattice_relaxation = 0.0;
    var electron_energy_enabled = false;
    var hole_energy_enabled = false;
    for (var species = 0u; species < species_count; species = species + 1u) {
        let kind = u32(species_parameter(species, 2u));
        if (species_parameter(species, 4u) > 0.0 && kind < 2u) {
            if (kind == 0u) {
                electron_energy_enabled = true;
            } else {
                hole_energy_enabled = true;
            }
        }
    }
    let cell_potential = data_f[params_u[15] + cell];
    let cell_temperature = data_f[params_u[16] + cell * 4u];
    let first_face = mesh_u[params_u[4] + cell];
    let last_face = mesh_u[params_u[4] + cell + 1u];

    for (var incidence = first_face; incidence < last_face; incidence = incidence + 1u) {
        let face_ref = bitcast<i32>(mesh_u[params_u[5] + incidence]);
        let is_owner = face_ref >= 0;
        var face = u32(face_ref);
        if (!is_owner) {
            face = u32(-face_ref - 1);
        }
        if (face >= faces) {
            return;
        }
        let cell_pair_offset = params_u[6] + face * 2u;
        let owner = mesh_u[cell_pair_offset];
        let neighbour = mesh_u[cell_pair_offset + 1u];
        var other = owner;
        if (is_owner) {
            other = neighbour;
        }
        let geometry_offset = params_u[8] + face * 4u;
        let area_vector = vec3<f32>(
            data_f[geometry_offset],
            data_f[geometry_offset + 1u],
            data_f[geometry_offset + 2u]
        );
        let area = length(area_vector);
        let normal = normalize(area_vector);
        let boundary_kind = mesh_u[params_u[7] + face];
        let boundary_offset = params_u[10] + face * 4u;
        let boundary_potential = data_f[boundary_offset];
        var face_potential = boundary_potential;
        let is_dirichlet = boundary_kind == 1u
            || boundary_kind == 2u
            || boundary_kind == 3u
            || boundary_kind == 7u
            || boundary_kind == 8u
            || boundary_kind == 9u;

        if (other != NO_CELL || is_dirichlet) {
            let eps_owner = epsilon_projection(owner, normal);
            var epsilon_face = eps_owner;
            var distance = data_f[geometry_offset + 3u];
            var other_potential = boundary_potential;
            if (other != NO_CELL) {
                let eps_neighbour = epsilon_projection(neighbour, normal);
                epsilon_face = 0.5 * (eps_owner + eps_neighbour);
                distance += data_f[params_u[9] + face];
                other_potential = data_f[params_u[15] + other];
                face_potential = other_potential;
            }
            let coefficient = EPS0 * epsilon_face * area / distance;
            poisson += coefficient * (cell_potential - other_potential);
        }

        if (other != NO_CELL || boundary_kind == 6u) {
            let conductivity_owner = data_f[params_u[22] + owner];
            var conductivity_face = conductivity_owner;
            var face_temperature = boundary_potential;
            var heat_distance = data_f[geometry_offset + 3u];
            if (other != NO_CELL) {
                let conductivity_neighbour = data_f[params_u[22] + neighbour];
                conductivity_face = 2.0 * conductivity_owner * conductivity_neighbour
                    / (conductivity_owner + conductivity_neighbour);
                heat_distance += data_f[params_u[9] + face];
                face_temperature = data_f[params_u[16] + other * 4u];
            }
            thermal_conduction += conductivity_face * area / heat_distance
                * (cell_temperature - face_temperature);
        }

        for (var species = 0u; species < species_count; species = species + 1u) {
            let z = species_parameter(species, 0u);
            let species_kind = u32(species_parameter(species, 2u));
            let cell_density = density_at(species, cell);
            let temperature = temperature_for_species(cell, species_kind);
            var outward_flux = 0.0;
            if (other != NO_CELL) {
                let other_density = density_at(species, other);
                let other_potential = data_f[params_u[15] + other];
                let quantum_delta = density_gradient_potential(species, other)
                    - density_gradient_potential(species, cell);
                let delta = (z * Q_E * (other_potential - cell_potential)
                    + Q_E * quantum_delta) / (KB * temperature);
                let distance = data_f[geometry_offset + 3u]
                    + data_f[params_u[9] + face];
                let face_density = 0.5 * (cell_density + other_density);
                let face_field = abs(other_potential - cell_potential) / distance;
                let diffusion = effective_diffusion(
                    species,
                    cell,
                    other,
                    face_density,
                    face_field,
                    temperature
                );
                outward_flux = diffusion / distance
                    * (cell_density * bernoulli(delta)
                    - other_density * bernoulli(-delta));
            } else if (is_dirichlet) {
                let distance = data_f[geometry_offset + 3u];
                let boundary_density = data_f[params_u[11] + face * species_count + species];
                var contact_density = boundary_density;
                if (boundary_kind == 2u || boundary_kind == 3u) {
                    let delta_v = abs(cell_potential - boundary_potential) / distance;
                    var vacancy_density = 0.0;
                    for (var vacancy_species = 0u;
                         vacancy_species < species_count;
                         vacancy_species = vacancy_species + 1u) {
                        if (u32(species_parameter(vacancy_species, 2u)) == 2u) {
                            vacancy_density += density_at(vacancy_species, cell);
                        }
                    }
                    var barrier = data_f[boundary_offset + 1u]
                        - data_f[boundary_offset + 2u] * vacancy_density;
                    if (boundary_kind == 3u) {
                        let lowering = sqrt(Q_E * delta_v
                            / (4.0 * 3.141592653589793 * EPS0
                            * max(epsilon_projection(cell, normal), 1e-6)));
                        barrier -= lowering;
                    }
                    contact_density *= exp(-max(barrier, 0.0) / (KB_EV * temperature));
                }
                let field = abs(boundary_potential - cell_potential) / distance;
                if (boundary_kind >= 7u) {
                    if (species_kind < 2u) {
                        let barrier = data_f[boundary_offset + 1u];
                        var transmission = 0.0;
                        var attempt_velocity = 0.0;
                        if (boundary_kind == 7u) {
                            let thickness = data_f[boundary_offset + 2u];
                            let effective_mass = data_f[boundary_offset + 3u];
                            let exponent = -2.0 * thickness * sqrt(2.0)
                                * sqrt(effective_mass) * sqrt(Q_E * barrier) / HBAR;
                            transmission = exp(max(exponent, -80.0));
                            attempt_velocity = sqrt(2.0 * KB * temperature
                                / (PI * effective_mass));
                        } else if (boundary_kind == 8u) {
                            let effective_mass = data_f[boundary_offset + 2u];
                            let exponent = 4.0 * sqrt(2.0) * sqrt(effective_mass)
                                * barrier * sqrt(barrier) * sqrt(Q_E)
                                / (3.0 * HBAR * max(field, 1.0));
                            transmission = exp(-min(exponent, 80.0));
                            attempt_velocity = sqrt(2.0 * KB * temperature
                                / (PI * effective_mass));
                        } else {
                            let trap_index = u32(data_f[boundary_offset + 1u]);
                            let trap_config = params_u[29] + trap_index * 9u;
                            let trap_density = data_f[params_u[32] + trap_index * cells + cell];
                            let trap_occupancy = data_f[params_u[30] + trap_index * cells + cell];
                            let trap_availability = select(
                                1.0 - trap_occupancy,
                                trap_occupancy,
                                species_kind == 1u
                            );
                            let density_factor = clamp(trap_density / 1e27, 0.0, 1.0);
                            attempt_velocity = data_f[boundary_offset + 2u];
                            transmission = clamp(field
                                / data_f[boundary_offset + 3u], 0.0, 1.0)
                                * density_factor * trap_availability
                                * exp(-abs(data_f[trap_config + 8u])
                                    / (KB_EV * temperature));
                        }
                        outward_flux = attempt_velocity * transmission
                            * (cell_density - contact_density);
                    }
                } else {
                    let quantum_delta = -density_gradient_potential(species, cell);
                    let delta = (z * Q_E * (boundary_potential - cell_potential)
                        + Q_E * quantum_delta) / (KB * temperature);
                    let diffusion = effective_diffusion(
                        species,
                        cell,
                        NO_CELL,
                        0.5 * (cell_density + contact_density),
                        field,
                        temperature
                    );
                    outward_flux = diffusion / distance
                        * (cell_density * bernoulli(delta)
                        - contact_density * bernoulli(-delta));
                }
            } else if (boundary_kind == 5u
                && u32(data_f[boundary_offset]) == species) {
                outward_flux = data_f[boundary_offset + 1u]
                    * (cell_density - data_f[boundary_offset + 2u]);
            }
            residual[cell * equation_stride + species + 1u] += outward_flux * area;
            let outward_current = z * Q_E * outward_flux * area;
            if (other == NO_CELL && (
                boundary_kind == 1u
                || boundary_kind == 2u
                || boundary_kind == 3u
                || boundary_kind == 7u
                || boundary_kind == 8u
                || boundary_kind == 9u
            )) {
                residual[params_u[33] + face * species_count + species] = outward_current;
            }
            let face_joule_heating = 0.5 * max(
                outward_current * (cell_potential - face_potential),
                0.0
            );
            let energy_relaxation_time = species_parameter(species, 4u);
            if (energy_relaxation_time > 0.0 && species_kind < 2u) {
                if (species_kind == 0u) {
                    electron_joule_heating += face_joule_heating;
                } else {
                    hole_joule_heating += face_joule_heating;
                }
                if (other != NO_CELL) {
                    let distance = data_f[geometry_offset + 3u]
                        + data_f[params_u[9] + face];
                    let other_density = density_at(species, other);
                    let face_density = 0.5 * (cell_density + other_density);
                    let other_temperature = data_f[params_u[16] + other * 4u
                        + select(1u, 2u, species_kind == 1u)];
                    let face_temperature = 0.5 * (temperature + other_temperature);
                    let field = abs(data_f[params_u[15] + other] - cell_potential) / distance;
                    let diffusion = effective_diffusion(
                        species,
                        cell,
                        other,
                        face_density,
                        field,
                        face_temperature
                    );
                    let thermal_conductivity = 2.5 * KB * diffusion * face_density;
                    let energy_flux = thermal_conductivity * area / distance
                        * (temperature - other_temperature);
                    if (species_kind == 0u) {
                        electron_energy_conduction += energy_flux;
                    } else {
                        hole_energy_conduction += energy_flux;
                    }
                }
            } else {
                joule_heating += face_joule_heating;
            }
        }
    }
    residual[cell * equation_stride] = poisson;
    for (var species = 0u; species < species_count; species = species + 1u) {
        let index = params_u[18] + species * cells + cell;
        var transient = 0.0;
        if (time_step > 0.0) {
            transient = (data_f[ index ] - data_f[params_u[19] + species * cells + cell])
                / time_step * volume;
        }
        var trap_capture = 0.0;
        for (var trap = 0u; trap < trap_count; trap = trap + 1u) {
            let config = params_u[29] + trap * 9u;
            let electron_species = u32(data_f[config]);
            let hole_species = u32(data_f[config + 1u]);
            let occupancy = data_f[params_u[30] + trap * cells + cell];
            let trap_density = data_f[params_u[32] + trap * cells + cell];
            let electron_density = density_at(electron_species, cell);
            let hole_density = density_at(hole_species, cell);
            let electron_capture = trap_density
                * (data_f[config + 2u] * electron_density * (1.0 - occupancy)
                - data_f[config + 4u] * occupancy);
            let hole_capture = trap_density
                * (data_f[config + 3u] * hole_density * occupancy
                - data_f[config + 5u] * (1.0 - occupancy));
            if (species == electron_species) {
                trap_capture += electron_capture;
            }
            if (species == hole_species) {
                trap_capture += hole_capture;
            }
        }
        residual[cell * equation_stride + species + 1u] +=
            transient - data_f[params_u[20] + species * cells + cell] * volume
            + trap_capture * volume;
    }
    var thermal_transient = 0.0;
    if (time_step > 0.0) {
        thermal_transient = data_f[params_u[23] + cell] * volume
            * (cell_temperature - data_f[params_u[24] + cell]) / time_step;
    }
    var electron_energy = electron_energy_conduction - electron_joule_heating;
    var hole_energy = hole_energy_conduction - hole_joule_heating;
    for (var species = 0u; species < species_count; species = species + 1u) {
        let species_kind = u32(species_parameter(species, 2u));
        let relaxation_time = species_parameter(species, 4u);
        if (relaxation_time > 0.0 && species_kind < 2u) {
            let temperature_offset = select(1u, 2u, species_kind == 1u);
            let carrier_temperature = data_f[params_u[16] + cell * 4u + temperature_offset];
            var previous_temperature = data_f[params_u[26] + cell];
            if (species_kind == 1u) {
                previous_temperature = data_f[params_u[27] + cell];
            }
            let density = density_at(species, cell);
            let previous_density = data_f[params_u[19] + species * cells + cell];
            var transient_energy = 0.0;
            if (time_step > 0.0) {
                transient_energy = 1.5 * KB * volume
                    * (density * carrier_temperature - previous_density * previous_temperature)
                    / time_step;
            }
            let relaxation = 1.5 * KB * density * volume
                * (carrier_temperature - cell_temperature) / relaxation_time;
            carrier_to_lattice_relaxation += relaxation;
            if (species_kind == 0u) {
                electron_energy += transient_energy + relaxation;
            } else {
                hole_energy += transient_energy + relaxation;
            }
        }
    }
    if (!electron_energy_enabled) {
        electron_energy = data_f[params_u[16] + cell * 4u + 1u] - cell_temperature;
    }
    if (!hole_energy_enabled) {
        hole_energy = data_f[params_u[16] + cell * 4u + 2u] - cell_temperature;
    }
    residual[cell * equation_stride + species_count + 1u] = thermal_transient
        + thermal_conduction
        - data_f[params_u[25] + cell] * volume
        - joule_heating
        - carrier_to_lattice_relaxation;
    residual[cell * equation_stride + species_count + 2u] = electron_energy;
    residual[cell * equation_stride + species_count + 3u] = hole_energy;
    for (var trap = 0u; trap < trap_count; trap = trap + 1u) {
        let config = params_u[29] + trap * 9u;
        let electron_species = u32(data_f[config]);
        let hole_species = u32(data_f[config + 1u]);
        let occupancy = data_f[params_u[30] + trap * cells + cell];
        let previous_occupancy = data_f[params_u[31] + trap * cells + cell];
        let trap_density = data_f[params_u[32] + trap * cells + cell];
        let electron_density = density_at(electron_species, cell);
        let hole_density = density_at(hole_species, cell);
        let occupancy_rate = data_f[config + 2u] * electron_density * (1.0 - occupancy)
            - data_f[config + 4u] * occupancy
            - data_f[config + 3u] * hole_density * occupancy
            + data_f[config + 5u] * (1.0 - occupancy);
        var occupancy_transient = 0.0;
        if (time_step > 0.0) {
            occupancy_transient = (occupancy - previous_occupancy) / time_step;
        }
        residual[cell * equation_stride + species_count + 4u + trap] =
            trap_density * volume * (occupancy_transient - occupancy_rate);
    }
}
