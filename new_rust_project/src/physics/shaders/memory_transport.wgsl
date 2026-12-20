@group(0) @binding(0) var<storage, read> params_f: array<f32>;
@group(0) @binding(1) var<storage, read> params_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> profile_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> profile_b: array<vec4<f32>>;

fn asinh_positive(value: f32) -> f32 {
    let x = max(value, 0.0);
    return log(x + sqrt(x * x + 1.0));
}

fn hopping_amplitude(face: u32, gate_factor: f32) -> f32 {
    let distance = params_f[11] * 1e-9;
    let localization = params_f[12] * 1e-9;
    let concentration = 0.5 * (profile_b[face].x + profile_b[face + 1u].x);
    let thermal = params_f[10] / (8.617333262145e-5 * params_f[4]);
    let attenuation = exp(-2.0 * distance / localization - thermal);
    return max(
        2.0 * 1.602176634e-19 * max(concentration, 1.0)
            * params_f[13] * distance * attenuation * gate_factor,
        1e-30
    );
}

fn voltage_for_current(current: f32, n: u32, beta: f32, dx: f32, gate_factor: f32) -> f32 {
    var voltage = 0.0;
    for (var face = 0u; face + 1u < n; face = face + 1u) {
        let amplitude = hopping_amplitude(face, gate_factor);
        voltage += asinh_positive(current / amplitude) / beta * dx;
    }
    return voltage;
}

fn solve_current(n: u32, beta: f32, dx: f32, gate_factor: f32) -> f32 {
    let applied = params_f[0];
    let target_voltage = abs(applied);
    if (target_voltage == 0.0) {
        return 0.0;
    }
    var min_amplitude = 3.402823e+38;
    for (var face = 0u; face + 1u < n; face = face + 1u) {
        min_amplitude = min(min_amplitude, hopping_amplitude(face, gate_factor));
    }
    let argument = beta * target_voltage / params_f[2];
    let sinh_argument = 0.5 * (exp(argument) - exp(-argument));
    var low = 0.0;
    var high = max(min_amplitude * sinh_argument, 1e-30);
    for (var expand = 0u; expand < 160u; expand = expand + 1u) {
        if (voltage_for_current(high, n, beta, dx, gate_factor) >= target_voltage) {
            break;
        }
        high *= 2.0;
    }
    for (var iteration = 0u; iteration < 80u; iteration = iteration + 1u) {
        let middle = 0.5 * (low + high);
        if (voltage_for_current(middle, n, beta, dx, gate_factor) < target_voltage) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high) * sign(applied);
}

fn solve_electronic_fields(n: u32, gate_factor: f32) -> f32 {
    let dx = params_f[2] / f32(n - 1u);
    let beta = 1.602176634e-19 * params_f[11] * 1e-9
        / (2.0 * 1.380649e-23 * params_f[4]);
    let current = solve_current(n, beta, dx, gate_factor);
    let direction = select(1.0, -1.0, params_f[0] >= 0.0);
    var potential = 0.0;
    var max_field = 0.0;
    for (var face = 0u; face + 1u < n; face = face + 1u) {
        let amplitude = hopping_amplitude(face, gate_factor);
        let field_abs = asinh_positive(abs(current) / amplitude) / beta;
        let field = direction * field_abs;
        var sigma = amplitude * beta;
        if (field_abs > 1e-20) {
            sigma = abs(current) / field_abs;
        }
        profile_a[face] = vec4<f32>(potential, field, current, sigma);
        potential -= field * dx;
        max_field = max(max_field, abs(field));
    }
    profile_a[n - 1u] = vec4<f32>(
        potential,
        profile_a[n - 2u].y,
        current,
        profile_a[n - 2u].w
    );
    return max_field;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let n = params_u[0];
    let time_steps = params_u[1];
    let is_transistor = params_u[2] != 0u;
    var gate_factor = 1.0;
    if (is_transistor) {
        gate_factor += max(params_f[14], 0.0) * max(tanh(params_f[1]), 0.0);
    }
    let high = params_f[8] * 1e6;
    let low = max(high * 1e-3, 1.0);
    let width = 1.5 / f32(n - 1u);
    for (var i = 0u; i < n; i = i + 1u) {
        let position = f32(i) / f32(n - 1u);
        let profile = 1.0 / (1.0 + exp((position - params_f[15]) / width));
        profile_b[i] = vec4<f32>(low + (high - low) * profile, 0.0, 0.0, 0.0);
    }

    let mobility = params_f[5] * 1e-4
        * exp(-params_f[6] / 8.617333262145e-5
        * (1.0 / params_f[4] - 1.0 / 300.0));
    let charge = params_f[7];
    let diffusivity = mobility * 1.380649e-23 * params_f[4]
        / (charge * 1.602176634e-19);
    let dx = params_f[2] / f32(n - 1u);
    let interval = params_f[3] / f32(time_steps);
    for (var step = 0u; step < time_steps; step = step + 1u) {
        let max_field = solve_electronic_fields(n, gate_factor);
        let velocity = abs(charge) * mobility * max_field;
        let rate = velocity / dx + 2.0 * diffusivity / (dx * dx);
        let raw_substeps = interval * rate / 0.9;
        if (raw_substeps > 100000.0) {
            profile_b[0].w = -1.0;
            return;
        }
        let substeps = max(u32(ceil(raw_substeps)), 1u);
        let dt = interval / f32(substeps);
        for (var substep = 0u; substep < substeps; substep = substep + 1u) {
            profile_b[n - 1u].z = 0.0;
            for (var face = 1u; face < n; face = face + 1u) {
                let e_face = 0.5 * (profile_a[face - 1u].y + profile_a[face].y);
                let drift = charge * mobility * e_face;
                let c_left = profile_b[face - 1u].x;
                let c_right = profile_b[face].x;
                var c_upwind = c_right;
                if (drift >= 0.0) {
                    c_upwind = c_left;
                }
                profile_b[face - 1u].z = drift * c_upwind
                    - diffusivity * (c_right - c_left) / dx;
            }
            for (var i = 0u; i < n; i = i + 1u) {
                var left_flux = 0.0;
                if (i > 0u) {
                    left_flux = profile_b[i - 1u].z;
                }
                let right_flux = profile_b[i].z;
                let updated = profile_b[i].x - dt / dx * (right_flux - left_flux);
                profile_b[i].x = clamp(updated, 0.0, params_f[9] * 1e6);
            }
        }
    }

    solve_electronic_fields(n, gate_factor);
    profile_b[n - 1u].z = 0.0;
    for (var face = 1u; face < n; face = face + 1u) {
        let e_face = 0.5 * (profile_a[face - 1u].y + profile_a[face].y);
        let drift = charge * mobility * e_face;
        let c_left = profile_b[face - 1u].x;
        let c_right = profile_b[face].x;
        var c_upwind = c_right;
        if (drift >= 0.0) {
            c_upwind = c_left;
        }
        profile_b[face - 1u].z = drift * c_upwind
            - diffusivity * (c_right - c_left) / dx;
    }
    for (var i = 0u; i < n; i = i + 1u) {
        var left_flux = 0.0;
        if (i > 0u) {
            left_flux = profile_b[i - 1u].z;
        }
        profile_b[i].y = 0.5 * (left_flux + profile_b[i].z);
    }
}
