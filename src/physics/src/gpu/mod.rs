//! GPU-ускоритель на wgpu (DirectX 12 / Vulkan) для вычислений TSPICE.
//!
//! Задача модуля — максимально задействовать дискретную видеокарту (в первую
//! очередь NVIDIA RTX 40-й серии): кристаллическая решётка, карта дефектов,
//! классификация кристаллов на пластине, разреженные matvec FEM и шаблон
//! Quantum-Poisson. Для численных ядер требуется расширение `shader-f64`;
//! если адаптер его не предоставляет, соответствующий расчёт честно уходит на
//! CPU, а f32-ядра (решётка/дефекты/визуализация) работают на любом GPU.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Wake, Waker};

use serde_json::{json, Value};

const WG_LATTICE: &str = r#"
struct Coords { p: vec4<f32> };
struct Defect { p: vec4<f32> };

@group(0) @binding(0) var<storage, read> coords: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> defects: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> params_f: array<f32>;
@group(0) @binding(3) var<storage, read> params_u: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = arrayLength(&out);
    if (i >= n) { return; }
    let p = coords[i].xyz;
    let amplitude = params_f[0];
    let frequency = params_f[1];
    let sigma = max(params_f[2], 1e-4);
    let temperature = params_f[3];
    let defect_count = params_u[0];

    let base = sin(p.x * frequency + temperature * 0.013) * cos(p.y * frequency)
        * sin(p.z * frequency + 0.35);
    var strain = base * amplitude;
    var dmin = 1000000.0;
    let inv_two_sigma2 = 0.5 / (sigma * sigma);
    for (var d: u32 = 0u; d < defect_count; d = d + 1u) {
        let c = defects[d];
        let delta = p - c.xyz;
        let r2 = dot(delta, delta);
        let r = sqrt(r2);
        dmin = min(dmin, r);
        let strength = c.w;
        strain += strength * exp(-r2 * inv_two_sigma2) * (1.0 + 0.15 * base);
    }
    let energy = 0.5 * strain * strain + 0.08 * abs(base) + temperature * 0.00012;
    out[i] = vec4<f32>(base * amplitude, strain, energy, dmin);
}
"#;

const WG_PROCESS_LEVEL_SET_WENO5: &str = r#"
@group(0) @binding(0) var<storage, read> phi: array<f32>;
@group(0) @binding(1) var<storage, read> velocity: array<f32>;
@group(0) @binding(2) var<storage, read> dimensions: array<u32>;
@group(0) @binding(3) var<storage, read> spacing_dt: array<f32>;
@group(0) @binding(4) var<storage, read_write> next_phi: array<f32>;

fn axis_size(axis: u32) -> u32 {
    return dimensions[axis];
}

fn axis_stride(axis: u32) -> u32 {
    if (axis == 0u) { return dimensions[1] * dimensions[2]; }
    if (axis == 1u) { return dimensions[2]; }
    return 1u;
}

fn axis_coordinate(index: u32, axis: u32) -> u32 {
    if (axis == 0u) { return index / (dimensions[1] * dimensions[2]); }
    if (axis == 1u) { return (index / dimensions[2]) % dimensions[1]; }
    return index % dimensions[2];
}

fn weno_left(fm2: f32, fm1: f32, f0: f32, fp1: f32, fp2: f32) -> f32 {
    let scale = spacing_dt[4];
    let a = fm2 / scale;
    let b = fm1 / scale;
    let c = f0 / scale;
    let d = fp1 / scale;
    let e = fp2 / scale;
    let beta0 = (13.0 / 12.0) * (a - 2.0 * b + c) * (a - 2.0 * b + c)
        + 0.25 * (a - 4.0 * b + 3.0 * c) * (a - 4.0 * b + 3.0 * c);
    let beta1 = (13.0 / 12.0) * (b - 2.0 * c + d) * (b - 2.0 * c + d)
        + 0.25 * (b - d) * (b - d);
    let beta2 = (13.0 / 12.0) * (c - 2.0 * d + e) * (c - 2.0 * d + e)
        + 0.25 * (3.0 * c - 4.0 * d + e) * (3.0 * c - 4.0 * d + e);
    let alpha0 = 0.1 / ((1e-12 + beta0) * (1e-12 + beta0));
    let alpha1 = 0.6 / ((1e-12 + beta1) * (1e-12 + beta1));
    let alpha2 = 0.3 / ((1e-12 + beta2) * (1e-12 + beta2));
    let alpha_sum = alpha0 + alpha1 + alpha2;
    let p0 = (1.0 / 3.0) * a - (7.0 / 6.0) * b + (11.0 / 6.0) * c;
    let p1 = -(1.0 / 6.0) * b + (5.0 / 6.0) * c + (1.0 / 3.0) * d;
    let p2 = (1.0 / 3.0) * c + (5.0 / 6.0) * d - (1.0 / 6.0) * e;
    return (alpha0 * p0 + alpha1 * p1 + alpha2 * p2) / alpha_sum * scale;
}

fn derivative_minus(index: u32, axis: u32) -> f32 {
    let coordinate = axis_coordinate(index, axis);
    let size = axis_size(axis);
    let stride = axis_stride(axis);
    let h = spacing_dt[axis];
    if (coordinate == 0u) { return 0.0; }
    if (coordinate < 3u || coordinate + 2u >= size) {
        return (phi[index] - phi[index - stride]) / h;
    }
    let face_right = weno_left(
        phi[index - 2u * stride],
        phi[index - stride],
        phi[index],
        phi[index + stride],
        phi[index + 2u * stride]
    );
    let face_left = weno_left(
        phi[index - 3u * stride],
        phi[index - 2u * stride],
        phi[index - stride],
        phi[index],
        phi[index + stride]
    );
    return (face_right - face_left) / h;
}

fn derivative_plus(index: u32, axis: u32) -> f32 {
    let coordinate = axis_coordinate(index, axis);
    let size = axis_size(axis);
    let stride = axis_stride(axis);
    let h = spacing_dt[axis];
    if (coordinate + 1u >= size) { return 0.0; }
    if (coordinate < 2u || coordinate + 3u >= size) {
        return (phi[index + stride] - phi[index]) / h;
    }
    let face_right = weno_left(
        phi[index + 3u * stride],
        phi[index + 2u * stride],
        phi[index + stride],
        phi[index],
        phi[index - stride]
    );
    let face_left = weno_left(
        phi[index + 2u * stride],
        phi[index + stride],
        phi[index],
        phi[index - stride],
        phi[index - 2u * stride]
    );
    return (face_right - face_left) / h;
}

fn godunov_component(index: u32, axis: u32, speed: f32) -> f32 {
    let dm = derivative_minus(index, axis);
    let dp = derivative_plus(index, axis);
    if (speed >= 0.0) {
        return max(max(dm, 0.0) * max(dm, 0.0), min(dp, 0.0) * min(dp, 0.0));
    }
    return max(min(dm, 0.0) * min(dm, 0.0), max(dp, 0.0) * max(dp, 0.0));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= arrayLength(&phi)) { return; }
    let speed = velocity[index];
    let gradient = sqrt(
        godunov_component(index, 0u, speed)
        + godunov_component(index, 1u, speed)
        + godunov_component(index, 2u, speed)
    );
    next_phi[index] = phi[index] - spacing_dt[3] * speed * gradient;
}
"#;

const WG_PROCESS_LEVEL_SET_SEEDS: &str = r#"
@group(0) @binding(0) var<storage, read> phi: array<f32>;
@group(0) @binding(1) var<storage, read> dimensions: array<u32>;
@group(0) @binding(2) var<storage, read> spacing: array<f32>;
@group(0) @binding(3) var<storage, read_write> distance: array<f32>;

fn stride(axis: u32) -> u32 {
    if (axis == 0u) { return dimensions[1] * dimensions[2]; }
    if (axis == 1u) { return dimensions[2]; }
    return 1u;
}

fn coordinate(index: u32, axis: u32) -> u32 {
    if (axis == 0u) { return index / (dimensions[1] * dimensions[2]); }
    if (axis == 1u) { return (index / dimensions[2]) % dimensions[1]; }
    return index % dimensions[2];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= arrayLength(&phi)) { return; }
    let value = phi[index];
    if (value == 0.0) {
        distance[index] = 0.0;
        return;
    }
    var closest = 1e30;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let c = coordinate(index, axis);
        let s = stride(axis);
        if (c > 0u) {
            let other = phi[index - s];
            if ((other < 0.0) != (value < 0.0)) {
                let fraction = abs(value) / max(abs(value) + abs(other), 1e-30);
                closest = min(closest, spacing[axis] * fraction);
            }
        }
        if (c + 1u < dimensions[axis]) {
            let other = phi[index + s];
            if ((other < 0.0) != (value < 0.0)) {
                let fraction = abs(value) / max(abs(value) + abs(other), 1e-30);
                closest = min(closest, spacing[axis] * fraction);
            }
        }
    }
    distance[index] = closest;
}
"#;

const WG_PROCESS_LEVEL_SET_EIKONAL: &str = r#"
@group(0) @binding(0) var<storage, read> old_distance: array<f32>;
@group(0) @binding(1) var<storage, read> dimensions: array<u32>;
@group(0) @binding(2) var<storage, read> spacing: array<f32>;
@group(0) @binding(3) var<storage, read_write> new_distance: array<f32>;

fn stride(axis: u32) -> u32 {
    if (axis == 0u) { return dimensions[1] * dimensions[2]; }
    if (axis == 1u) { return dimensions[2]; }
    return 1u;
}

fn coordinate(index: u32, axis: u32) -> u32 {
    if (axis == 0u) { return index / (dimensions[1] * dimensions[2]); }
    if (axis == 1u) { return (index / dimensions[2]) % dimensions[1]; }
    return index % dimensions[2];
}

fn solve_eikonal(values_in: array<f32, 3>, steps_in: array<f32, 3>, count: u32) -> f32 {
    var values = values_in;
    var steps = steps_in;
    for (var i = 0u; i < count; i = i + 1u) {
        for (var j = i + 1u; j < count; j = j + 1u) {
            if (values[j] < values[i]) {
                let old_value = values[i];
                let old_step = steps[i];
                values[i] = values[j];
                steps[i] = steps[j];
                values[j] = old_value;
                steps[j] = old_step;
            }
        }
    }
    var candidate = 1e30;
    for (var used = 1u; used <= count; used = used + 1u) {
        var a = 0.0;
        var b = 0.0;
        var c = -1.0;
        for (var axis = 0u; axis < used; axis = axis + 1u) {
            let inverse_h2 = 1.0 / (steps[axis] * steps[axis]);
            a = a + inverse_h2;
            b = b - 2.0 * values[axis] * inverse_h2;
            c = c + values[axis] * values[axis] * inverse_h2;
        }
        let discriminant = max(b * b - 4.0 * a * c, 0.0);
        candidate = (-b + sqrt(discriminant)) / (2.0 * a);
        if (used == count) { break; }
        if (candidate <= values[used]) { break; }
    }
    return candidate;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= arrayLength(&old_distance)) { return; }
    var axis_values: array<f32, 3>;
    var axis_steps: array<f32, 3>;
    var count = 0u;
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let c = coordinate(index, axis);
        let s = stride(axis);
        var best = 1e30;
        if (c > 0u) { best = min(best, old_distance[index - s]); }
        if (c + 1u < dimensions[axis]) { best = min(best, old_distance[index + s]); }
        if (best < 1e29) {
            axis_values[count] = best;
            axis_steps[count] = spacing[axis];
            count = count + 1u;
        }
    }
    let current = old_distance[index];
    if (current == 0.0 || count == 0u) {
        new_distance[index] = current;
        return;
    }
    let candidate = solve_eikonal(axis_values, axis_steps, count);
    new_distance[index] = min(current, candidate);
}
"#;

const WG_PROCESS_LEVEL_SET_SIGN: &str = r#"
@group(0) @binding(0) var<storage, read> phi: array<f32>;
@group(0) @binding(1) var<storage, read> distance: array<f32>;
@group(0) @binding(2) var<storage, read_write> signed_distance: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= arrayLength(&phi)) { return; }
    let sign = select(1.0, -1.0, phi[index] < 0.0);
    signed_distance[index] = sign * distance[index];
}
"#;

const WG_PROCESS_BCA_HISTORIES: &str = r#"
@group(0) @binding(0) var<storage, read> params_f: array<f32>;
@group(0) @binding(1) var<storage, read> params_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> implanted: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> displacements: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;

fn next_random(state: u32) -> u32 {
    var value = state;
    value = value ^ (value << 13u);
    value = value ^ (value >> 17u);
    value = value ^ (value << 5u);
    return value;
}

fn uniform01(value: u32) -> f32 {
    return (f32(value) + 0.5) / 4294967296.0;
}

fn scatter_direction(direction: vec3<f32>, angle: f32, azimuth: f32) -> vec3<f32> {
    var reference = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(direction.z) >= 0.9) { reference = vec3<f32>(1.0, 0.0, 0.0); }
    let transverse = normalize(cross(direction, reference));
    let binormal = cross(direction, transverse);
    return normalize(direction * cos(angle)
        + sin(angle) * (transverse * cos(azimuth) + binormal * sin(azimuth)));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ion = gid.x;
    let histories = params_u[1];
    if (ion >= histories) { return; }
    let depth_bins = params_u[2];
    let max_collisions = params_u[3];
    var random_state = params_u[0] ^ (ion * 2654435761u) ^ 2246822519u;
    if (random_state == 0u) { random_state = 3266489917u; }
    var position = vec3<f32>(0.0, 0.0, 0.0);
    let tilt_sine = params_f[1];
    var direction = vec3<f32>(
        tilt_sine * cos(params_f[3]),
        tilt_sine * sin(params_f[3]),
        params_f[2]
    );
    var energy = params_f[0];
    var terminated = false;
    for (var collision = 0u; collision < max_collisions; collision = collision + 1u) {
        if (energy <= params_f[7]) {
            if (position.z >= 0.0 && position.z < params_f[10]) {
                let bin = min(u32(position.z / params_f[11]), depth_bins - 1u);
                atomicAdd(&implanted[bin], 1u);
                atomicAdd(&counts[2], 1u);
            } else if (position.z < 0.0) {
                atomicAdd(&counts[0], 1u);
            } else {
                atomicAdd(&counts[1], 1u);
            }
            terminated = true;
            break;
        }
        let alignment = direction.z * direction.z;
        let channeling = 1.0 + params_f[9] * alignment;
        let mean_free_path = channeling / (params_f[6] * params_f[13]);
        random_state = next_random(random_state);
        let free_path = -mean_free_path * log(uniform01(random_state));
        let next_position = position + direction * free_path;
        if (next_position.z < 0.0) {
            atomicAdd(&counts[0], 1u);
            terminated = true;
            break;
        }
        if (next_position.z >= params_f[10]) {
            atomicAdd(&counts[1], 1u);
            terminated = true;
            break;
        }
        energy = max(energy - params_f[8] * free_path, 0.0);
        position = next_position;
        if (energy <= params_f[7]) { continue; }
        random_state = next_random(random_state);
        let impact = params_f[12] * sqrt(uniform01(random_state));
        let impact_angstrom = (impact + params_f[12]) * 1e10;
        let screened_potential = params_f[14] / impact_angstrom * exp(-impact / params_f[12]);
        let angle = 2.0 * atan(screened_potential / (2.0 * max(energy, 1e-9)));
        let mass_sum = params_f[4] + params_f[5];
        let mass_factor = 4.0 * params_f[4] * params_f[5] / (mass_sum * mass_sum);
        let recoil = min(
            mass_factor * energy * pow(sin(0.5 * angle), 2.0),
            energy
        );
        energy = max(energy - recoil, 0.0);
        if (recoil >= 2.0 * params_f[7]) {
            let pairs = max(floor(0.8 * recoil / (2.0 * params_f[7])), 1.0);
            let bin = min(u32(position.z / params_f[11]), depth_bins - 1u);
            atomicAdd(&displacements[bin], u32(pairs));
        }
        random_state = next_random(random_state);
        direction = scatter_direction(
            direction,
            angle,
            uniform01(random_state) * 6.283185307179586
        );
    }
    if (!terminated) {
        atomicAdd(&counts[3], 1u);
        if (position.z >= 0.0 && position.z < params_f[10]) {
            let bin = min(u32(position.z / params_f[11]), depth_bins - 1u);
            atomicAdd(&implanted[bin], 1u);
        }
    }
}
"#;

const WG_PROCESS_ANNEAL_INIT: &str = r#"
@group(0) @binding(0) var<storage, read> concentration: array<f32>;
@group(0) @binding(1) var<storage, read> diffusivity: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> coefficients: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let count = arrayLength(&concentration);
    if (index >= count) { return; }
    let scale = params[1] / (params[0] * params[0]);
    var left = 0.0;
    var right = 0.0;
    if (index > 0u) {
        left = 0.5 * (diffusivity[index - 1u] + diffusivity[index]) * scale;
    }
    if (index + 1u < count) {
        right = 0.5 * (diffusivity[index] + diffusivity[index + 1u]) * scale;
    }
    coefficients[index] = vec4<f32>(-left, 1.0 + left + right, -right, concentration[index]);
}
"#;

const WG_PROCESS_ANNEAL_PCR: &str = r#"
@group(0) @binding(0) var<storage, read> old_coefficients: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(2) var<storage, read_write> new_coefficients: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let count = params[0];
    let stride = params[1];
    if (index >= count) { return; }
    let current = old_coefficients[index];
    var a = current.x;
    var b = current.y;
    var c = current.z;
    var d = current.w;
    if (index >= stride) {
        let left = old_coefficients[index - stride];
        let alpha = -a / left.y;
        a = alpha * left.x;
        b = b + alpha * left.z;
        d = d + alpha * left.w;
    }
    if (index + stride < count) {
        let right = old_coefficients[index + stride];
        let gamma = -c / right.y;
        c = gamma * right.z;
        b = b + gamma * right.x;
        d = d + gamma * right.w;
    }
    new_coefficients[index] = vec4<f32>(a, b, c, d);
}
"#;

const WG_PROCESS_ANNEAL_FINISH: &str = r#"
@group(0) @binding(0) var<storage, read> coefficients: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> solution: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= arrayLength(&coefficients)) { return; }
    solution[index] = coefficients[index].w / coefficients[index].y;
}
"#;

const WG_DENSITY: &str = r#"
@group(0) @binding(0) var<storage, read> defects: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> params_f: array<f32>;
@group(0) @binding(2) var<storage, read> params_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = arrayLength(&out);
    if (idx >= total) { return; }
    let width = params_u[0];
    let height = params_u[1];
    let defect_count = params_u[2];
    let gx = idx % width;
    let gy = idx / width;
    if (gy >= height) { return; }
    let sigma = max(params_f[0], 1e-4);
    let x = (f32(gx) + 0.5) / f32(width);
    let y = (f32(gy) + 0.5) / f32(height);
    let inv2 = 0.5 / (sigma * sigma);
    var sum = 0.0;
    for (var d: u32 = 0u; d < defect_count; d = d + 1u) {
        let c = defects[d];
        let dx = x - c.x;
        let dy = y - c.y;
        sum += c.w * exp(-(dx * dx + dy * dy) * inv2);
    }
    out[idx] = sum;
}
"#;

const WG_CLASSIFY: &str = r#"
@group(0) @binding(0) var<storage, read> defects: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> params_f: array<f32>;
@group(0) @binding(2) var<storage, read> params_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&defects)) { return; }
    let d = defects[i];
    let ncols = f32(params_u[0]);
    let nrows = f32(params_u[1]);
    let die_w = max(params_f[0], 1e-6);
    let die_h = max(params_f[1], 1e-6);
    let grid_w = params_f[2];
    let grid_h = params_f[3];
    let col_f = (d.x + grid_w * 0.5) / die_w;
    let row_f = (d.y + grid_h * 0.5) / die_h;
    if (col_f < 0.0 || row_f < 0.0) { return; }
    let col = u32(col_f);
    let row = u32(row_f);
    if (f32(col) >= ncols || f32(row) >= nrows) { return; }
    atomicAdd(&out[row * params_u[0] + col], 1u);
}
"#;

const WG_CSR_MATVEC_F64: &str = r#"
@group(0) @binding(0) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(1) var<storage, read> col_idx: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<f64>;
@group(0) @binding(3) var<storage, read> x: array<f64>;
@group(0) @binding(4) var<storage, read_write> y: array<f64>;
@group(0) @binding(5) var<storage, read> params_u: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params_u[0]) { return; }
    var sum: f64 = 0.0;
    let start = row_ptr[r];
    let end = row_ptr[r + 1u];
    for (var k: u32 = start; k < end; k = k + 1u) {
        sum += values[k] * x[col_idx[k]];
    }
    y[r] = sum;
}
"#;

const WG_STENCIL_F64: &str = r#"
@group(0) @binding(0) var<storage, read> params_u: array<u32>;
@group(0) @binding(1) var<storage, read> params_f: array<f64>;
@group(0) @binding(2) var<storage, read> eps_r: array<f64>;
@group(0) @binding(3) var<storage, read> dirichlet_mask: array<u32>;
@group(0) @binding(4) var<storage, read> dirichlet_values: array<f64>;
@group(0) @binding(5) var<storage, read> robin_mask: array<u32>;
@group(0) @binding(6) var<storage, read> x: array<f64>;
@group(0) @binding(7) var<storage, read_write> out: array<f64>;

fn idx(ix: u32, iy: u32, iz: u32, ny: u32, nz: u32) -> u32 {
    return (ix * ny + iy) * nz + iz;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    let nx = params_u[0];
    let ny = params_u[1];
    let nz = params_u[2];
    let total = nx * ny * nz;
    if (id >= total) { return; }
    if (dirichlet_mask[id] != 0u) {
        out[id] = x[id];
        return;
    }
    let inv_dx2 = params_f[0];
    let inv_dy2 = params_f[1];
    let inv_dz2 = params_f[2];
    let robin_alpha = params_f[3];
    let dz = params_f[4];
    let ix = id / (ny * nz);
    let rem = id % (ny * nz);
    let iy = rem / nz;
    let iz = rem % nz;
    let eps_c = eps_r[id];
    let xc = x[id];
    var diag: f64 = 0.0;
    var off: f64 = 0.0;

    if (ix > 0u) {
        let id_m = idx(ix - 1u, iy, iz, ny, nz);
        let eps_m = 0.5 * (eps_c + eps_r[id_m]);
        diag += eps_m * inv_dx2;
        if (dirichlet_mask[id_m] == 0u) { off -= eps_m * inv_dx2 * x[id_m]; }
    }
    if (ix + 1u < nx) {
        let id_p = idx(ix + 1u, iy, iz, ny, nz);
        let eps_p = 0.5 * (eps_c + eps_r[id_p]);
        diag += eps_p * inv_dx2;
        if (dirichlet_mask[id_p] == 0u) { off -= eps_p * inv_dx2 * x[id_p]; }
    }
    if (ny > 1u) {
        if (iy > 0u) {
            let id_m = idx(ix, iy - 1u, iz, ny, nz);
            let eps_m = 0.5 * (eps_c + eps_r[id_m]);
            diag += eps_m * inv_dy2;
            if (dirichlet_mask[id_m] == 0u) { off -= eps_m * inv_dy2 * x[id_m]; }
        }
        if (iy + 1u < ny) {
            let id_p = idx(ix, iy + 1u, iz, ny, nz);
            let eps_p = 0.5 * (eps_c + eps_r[id_p]);
            diag += eps_p * inv_dy2;
            if (dirichlet_mask[id_p] == 0u) { off -= eps_p * inv_dy2 * x[id_p]; }
        }
    }
    if (iz > 0u) {
        let id_m = idx(ix, iy, iz - 1u, ny, nz);
        let eps_m = 0.5 * (eps_c + eps_r[id_m]);
        diag += eps_m * inv_dz2;
        if (dirichlet_mask[id_m] == 0u) { off -= eps_m * inv_dz2 * x[id_m]; }
    }
    if (iz + 1u < nz) {
        let id_p = idx(ix, iy, iz + 1u, ny, nz);
        let eps_p = 0.5 * (eps_c + eps_r[id_p]);
        diag += eps_p * inv_dz2;
        if (dirichlet_mask[id_p] == 0u) { off -= eps_p * inv_dz2 * x[id_p]; }
    }
    if (robin_mask[id] != 0u) {
        diag += eps_c * robin_alpha / dz;
    }
    out[id] = diag * xc + off;
}
"#;

const WG_QUANTUM_CARRIERS_F64: &str = r#"
@group(0) @binding(0) var<storage, read> params_u: array<u32>;
@group(0) @binding(1) var<storage, read> params_f: array<f64>;
@group(0) @binding(2) var<storage, read> sheet_densities: array<f64>;
@group(0) @binding(3) var<storage, read> hole_equilibrium: array<f64>;
@group(0) @binding(4) var<storage, read> wavefunctions: array<f64>;
@group(0) @binding(5) var<storage, read_write> out: array<vec2<f64>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    let columns = params_u[0];
    let ny = params_u[1];
    let nz = params_u[2];
    let bands = params_u[3];
    let total = columns * nz;
    if (id >= total) { return; }

    let iz = id % nz;
    let column = id / nz;
    var n_m3: f64 = 0.0;
    for (var band = 0u; band < bands; band = band + 1u) {
        let band_index = column * bands + band;
        let chi = wavefunctions[band_index * nz + iz];
        n_m3 += sheet_densities[band_index] * chi * chi;
    }

    n_m3 = max(n_m3, f64(1.0));
    let ni_m3 = params_f[0] * 1e6;
    let nd_m3 = params_f[1] * 1e6;
    let na_m3 = params_f[2] * 1e6;
    let p_m3 = max(min(ni_m3 * ni_m3 / n_m3, hole_equilibrium[id]), f64(1.0));
    let rho = 1.602176634e-19 * (p_m3 - n_m3 + nd_m3 - na_m3);
    out[id] = vec2<f64>(n_m3 * 1e-6, rho);
}
"#;

const WG_ELECTRIC_FIELD_F32: &str = r#"
@group(0) @binding(0) var<storage, read> potential: array<f32>;
@group(0) @binding(1) var<storage, read> params_f: array<f32>;
@group(0) @binding(2) var<storage, read> params_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn index(ix: u32, iy: u32, iz: u32, ny: u32, nz: u32) -> u32 {
    return (ix * ny + iy) * nz + iz;
}

fn derivative(ix: u32, iy: u32, iz: u32, axis: u32) -> f32 {
    let nx = params_u[0];
    let ny = params_u[1];
    let nz = params_u[2];
    var count = nx;
    var coordinate = ix;
    var spacing = params_f[0];
    if (axis == 1u) {
        count = ny;
        coordinate = iy;
        spacing = params_f[1];
    } else if (axis == 2u) {
        count = nz;
        coordinate = iz;
        spacing = params_f[2];
    }
    if (count <= 1u) { return 0.0; }
    var lo = coordinate;
    var hi = coordinate;
    var distance = spacing;
    if (coordinate == 0u) {
        hi = 1u;
    } else if (coordinate + 1u == count) {
        lo = coordinate - 1u;
    } else {
        lo = coordinate - 1u;
        hi = coordinate + 1u;
        distance = 2.0 * spacing;
    }
    var lo_index = index(lo, iy, iz, ny, nz);
    var hi_index = index(hi, iy, iz, ny, nz);
    if (axis == 1u) {
        lo_index = index(ix, lo, iz, ny, nz);
        hi_index = index(ix, hi, iz, ny, nz);
    } else if (axis == 2u) {
        lo_index = index(ix, iy, lo, ny, nz);
        hi_index = index(ix, iy, hi, ny, nz);
    }
    return (potential[hi_index] - potential[lo_index]) / distance;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    let nx = params_u[0];
    let ny = params_u[1];
    let nz = params_u[2];
    if (id >= nx * ny * nz) { return; }
    let ix = id / (ny * nz);
    let rem = id % (ny * nz);
    let iy = rem / nz;
    let iz = rem % nz;
    let ex = derivative(ix, iy, iz, 0u);
    let ey = derivative(ix, iy, iz, 1u);
    let ez = derivative(ix, iy, iz, 2u);
    out[id] = sqrt(ex * ex + ey * ey + ez * ez);
}
"#;

const WG_MEMORY_PROFILE_F32: &str = include_str!("../../shaders/memory_transport.wgsl");
const WG_MEMORY_EXPAND_F32: &str = include_str!("../../shaders/memory_expand.wgsl");
const WG_TCAD_FVM_RESIDUAL_F32: &str = include_str!("../../shaders/tcad_fvm_residual.wgsl");
const WG_TCAD_AMR_INDICATOR_F32: &str = include_str!("../../shaders/tcad_amr_indicator.wgsl");
const WG_TCAD_DENSE_SOLVE_F32: &str = include_str!("../../shaders/tcad_dense_solve.wgsl");
const WG_TCAD_JACOBIAN_FD_F32: &str = include_str!("../../shaders/tcad_jacobian_fd.wgsl");
const WG_TCAD_NORM_INF_F32: &str = include_str!("../../shaders/tcad_norm_inf.wgsl");
const WG_TCAD_NEWTON_UPDATE_F32: &str = include_str!("../../shaders/tcad_newton_update.wgsl");
const WG_TCAD_MIXED_MODE_KCL_F32: &str = include_str!("../../shaders/tcad_mixed_mode_kcl.wgsl");
const WG_HEAT_JACOBI_F32: &str = include_str!("../../shaders/heat_jacobi.wgsl");
const WG_FIELD_RAYTRACE_F32: &str = include_str!("../../shaders/field_raytrace.wgsl");

#[derive(Debug, Clone, PartialEq)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub vram_bytes: u64,
    pub supports_f64: bool,
    pub is_rtx40: bool,
    pub is_rtx30: bool,
}

/// Наборы wgpu-backend'ов, которые безопасно инициализировать в текущем окружении.
///
/// GL-backend на headless Linux пытается создать EGL display и паникует
/// (`BadDisplay`), если X11/Wayland-дисплей не задан. Поэтому GL отключается
/// до создания `wgpu::Instance`; Vulkan/DX12/Metal не требуют дисплея.
fn safe_backends() -> wgpu::Backends {
    #[cfg(target_os = "linux")]
    {
        let has_display = std::env::var_os("DISPLAY").is_some()
            || std::env::var_os("WAYLAND_DISPLAY").is_some();
        if !has_display {
            return wgpu::Backends::all() & !wgpu::Backends::GL;
        }
    }
    wgpu::Backends::all()
}

fn new_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: safe_backends(),
        ..Default::default()
    })
}

/// Software-растеризаторы (llvmpipe/lavapipe/SwiftShader и т.п.) не считаются GPU:
/// на headless-CI они не гарантируют корректность compute-ядер и тестов.
fn is_software_adapter(info: &wgpu::AdapterInfo) -> bool {
    if info.device_type == wgpu::DeviceType::Cpu {
        return true;
    }
    let name = info.name.to_ascii_lowercase();
    [
        "llvmpipe",
        "lavapipe",
        "softpipe",
        "swiftshader",
        "software rasterizer",
        "mesa offscreen",
        "microsoft basic render",
    ]
    .iter()
    .any(|needle| name.contains(needle))
}

/// Разрешает software-адаптеры для отладки/локальных экспериментов.
fn software_gpu_allowed() -> bool {
    std::env::var("TSPICE_ALLOW_SOFTWARE_GPU")
        .or_else(|_| std::env::var("TSPICE_GPU_ALLOW_SOFTWARE"))
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn is_usable_adapter(adapter: &wgpu::Adapter) -> bool {
    software_gpu_allowed() || !is_software_adapter(&adapter.get_info())
}

impl GpuAdapterInfo {
    /// Определяет серию NVIDIA RTX по имени адаптера (30/40 и т.д.).
    pub fn nvidia_series(&self) -> Option<u32> {
        let lower = self.name.to_ascii_lowercase();
        for series in [50u32, 40, 30, 20, 16] {
            if lower.contains(&format!("rtx {series}")) || lower.contains(&format!("rtx{series}")) {
                return Some(series);
            }
        }
        None
    }

    pub fn is_nvidia(&self) -> bool {
        let lower = self.name.to_ascii_lowercase();
        lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("rtx")
            || lower.contains("quadro")
            || lower.contains("tesla")
    }

    pub fn summary(&self) -> String {
        format!(
            "{} · {} · {} · VRAM {:.1} ГБ{}",
            self.name,
            self.backend,
            self.device_type,
            self.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if self.supports_f64 {
                " · FP64"
            } else {
                " · FP32"
            }
        )
    }

    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "backend": self.backend,
            "device_type": self.device_type,
            "vendor": self.vendor,
            "device": self.device,
            "vram_bytes": self.vram_bytes,
            "supports_f64": self.supports_f64,
            "is_rtx40": self.is_rtx40,
            "is_rtx30": self.is_rtx30,
            "nvidia_series": self.nvidia_series(),
        })
    }

    /// Перечисляет все GPU/адаптеры, видимые wgpu, без создания устройства.
    pub fn scan_adapters() -> Vec<GpuAdapterInfo> {
        let instance = new_instance();
        let mut result = Vec::new();
        for adapter in instance.enumerate_adapters(safe_backends()) {
            if !is_usable_adapter(&adapter) {
                continue;
            }
            let info = adapter.get_info();
            let lower = info.name.to_ascii_lowercase();
            let entry = GpuAdapterInfo {
                vram_bytes: estimate_vram_bytes(&info, &adapter),
                supports_f64: adapter.features().contains(wgpu::Features::SHADER_F64),
                is_rtx40: lower.contains("rtx 40") || lower.contains("rtx40"),
                is_rtx30: lower.contains("rtx 30") || lower.contains("rtx30"),
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
                vendor: info.vendor,
                device: info.device,
            };
            if !result.iter().any(|a: &GpuAdapterInfo| {
                a.name == entry.name && a.backend == entry.backend && a.device == entry.device
            }) {
                result.push(entry);
            }
        }
        result
    }
}

/// Параметры f32-ядра поля кристаллической решётки.
#[derive(Debug, Clone, Copy)]
pub struct LatticeFieldParams {
    pub amplitude: f32,
    pub frequency: f32,
    pub defect_sigma: f32,
    pub temperature_k: f32,
}

/// Размеры пластины для GPU-классификации дефектов по кристаллам.
#[derive(Debug, Clone, Copy)]
pub struct DieGridParams {
    pub n_cols: u32,
    pub n_rows: u32,
    pub die_w: f32,
    pub die_h: f32,
    pub grid_w: f32,
    pub grid_h: f32,
}

/// Параметры 5/7-точечного шаблона Пуассона для GPU-ядра.
pub struct StencilDesc<'a> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub inv_dx2: f64,
    pub inv_dy2: f64,
    pub inv_dz2: f64,
    pub robin_alpha: f64,
    pub dz: f64,
    pub eps_r: &'a [f64],
    pub dirichlet_mask: &'a [bool],
    pub dirichlet_values: &'a [f64],
    pub robin_mask: &'a [bool],
}

pub(crate) struct GpuMemoryTransportResult {
    pub profile_a: Vec<[f32; 4]>,
    pub profile_b: Vec<[f32; 4]>,
    pub volume_a: Vec<[f32; 4]>,
    pub volume_b: Vec<[f32; 4]>,
}

pub struct GpuRuntime {
    info: GpuAdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    // Один wgpu-девайс разделяется потоками; poll/map_async и переиспользование буферов
    // не должны пересекаться между параллельными вызовами.
    lock: std::sync::Mutex<()>,
}

static GLOBAL_GPU: OnceLock<Option<GpuRuntime>> = OnceLock::new();

fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWaker(std::thread::Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = Box::pin(future);
    loop {
        match Pin::new(&mut fut).poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

impl GpuRuntime {
    pub fn global() -> Option<&'static GpuRuntime> {
        GLOBAL_GPU.get_or_init(Self::initialize).as_ref()
    }

    fn initialize() -> Option<GpuRuntime> {
        let instance = new_instance();
        let adapters = instance.enumerate_adapters(safe_backends());
        let mut best: Option<(wgpu::Adapter, u32)> = None;
        for adapter in adapters {
            if !is_usable_adapter(&adapter) {
                continue;
            }
            let info = adapter.get_info();
            let mut score = 0u32;
            match info.device_type {
                wgpu::DeviceType::DiscreteGpu => score += 100,
                wgpu::DeviceType::IntegratedGpu => score += 30,
                wgpu::DeviceType::VirtualGpu => score += 10,
                _ => {}
            }
            if info.name.to_ascii_lowercase().contains("nvidia")
                || info.name.to_ascii_lowercase().contains("geforce")
            {
                score += 50;
            }
            if adapter.features().contains(wgpu::Features::SHADER_F64) {
                score += 20;
            }
            if best.as_ref().map(|(_, s)| score > *s).unwrap_or(true) {
                best = Some((adapter, score));
            }
        }
        let adapter = best.map(|(a, _)| a)?;
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let supports_f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
        let mut features = wgpu::Features::empty();
        if supports_f64 {
            features |= wgpu::Features::SHADER_F64;
        }
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("tspice-gpu-device"),
            required_features: features,
            required_limits: adapter_limits,
        };
        let (device, queue) = block_on(adapter.request_device(&descriptor, None)).ok()?;
        let vram_bytes = estimate_vram_bytes(&info, &adapter);
        let lower = info.name.to_ascii_lowercase();
        let is_rtx40 = lower.contains("rtx 40") || lower.contains("rtx40");
        let is_rtx30 = lower.contains("rtx 30") || lower.contains("rtx30");
        Some(GpuRuntime {
            info: GpuAdapterInfo {
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
                vendor: info.vendor,
                device: info.device,
                vram_bytes,
                supports_f64,
                is_rtx40,
                is_rtx30,
            },
            device,
            queue,
            lock: std::sync::Mutex::new(()),
        })
    }

    pub fn info(&self) -> &GpuAdapterInfo {
        &self.info
    }

    pub fn is_nvidia_30_or_40(&self) -> bool {
        self.info.is_rtx30
            || self.info.is_rtx40
            || matches!(self.info.nvidia_series(), Some(30 | 40))
    }

    pub fn supports_f64(&self) -> bool {
        self.info.supports_f64
    }

    pub fn status_json() -> Value {
        match Self::global() {
            Some(gpu) => json!({ "available": true, "adapter": gpu.info.to_json() }),
            None => json!({ "available": false }),
        }
    }

    pub fn status_summary() -> String {
        match Self::global() {
            Some(gpu) => format!("GPU: {}", gpu.info.summary()),
            None => "GPU недоступен — расчёт на CPU".to_string(),
        }
    }

    fn create_buffer(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = bytes.len().max(4) as wgpu::BufferAddress;
        let padded = if bytes.is_empty() {
            vec![0u8; 4]
        } else {
            bytes.to_vec()
        };
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, &padded);
        buffer
    }

    fn storage_buffer(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.create_buffer(label, bytes, wgpu::BufferUsages::STORAGE)
    }

    fn read_buffer_bytes(&self, source: &wgpu::Buffer, size: usize) -> Vec<u8> {
        let size = size as wgpu::BufferAddress;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tspice-readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tspice-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size.max(4));
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let data = slice.get_mapped_range();
        let out = data[..size as usize].to_vec();
        drop(data);
        staging.unmap();
        out
    }

    fn run_kernel(
        &self,
        label: &str,
        shader: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        writable_binding: u32,
        workgroups: u32,
    ) {
        self.run_kernel_multi(label, shader, bindings, &[writable_binding], workgroups);
    }

    fn run_kernel_multi(
        &self,
        label: &str,
        shader: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        writable_bindings: &[u32],
        workgroups: u32,
    ) {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
        let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
            .iter()
            .map(|(binding, _)| wgpu::BindGroupLayoutEntry {
                binding: *binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: !writable_bindings.contains(binding),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &layout_entries,
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: "main",
            });
        let group_entries: Vec<wgpu::BindGroupEntry> = bindings
            .iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &group_entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tspice-compute-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tspice-compute-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups.max(1), 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
    }

    /// Поле кристаллической решётки (strain, energy, nearest defect) на GPU.
    /// Возвращает `None`, если GPU недоступен.
    pub fn lattice_field_f32(
        &self,
        coords: &[[f32; 3]],
        defects: &[[f32; 4]],
        params: &LatticeFieldParams,
    ) -> Vec<[f32; 4]> {
        if coords.is_empty() {
            return Vec::new();
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut coords_flat = Vec::with_capacity(coords.len() * 4);
        for c in coords {
            coords_flat.extend_from_slice(&[c[0], c[1], c[2], 0.0]);
        }
        let mut defects_flat = Vec::with_capacity(defects.len().max(1) * 4);
        for d in defects {
            defects_flat.extend_from_slice(d);
        }
        if defects_flat.is_empty() {
            defects_flat.extend_from_slice(&[0.0; 4]);
        }
        let params_f: [f32; 4] = [
            params.amplitude,
            params.frequency,
            params.defect_sigma,
            params.temperature_k,
        ];
        let params_u: [u32; 4] = [defects.len() as u32, 0, 0, 0];

        let coords_buf = self.storage_buffer("lattice-coords", bytemuck_slice(&coords_flat));
        let defects_buf = self.storage_buffer("lattice-defects", bytemuck_slice(&defects_flat));
        let params_f_buf = self.storage_buffer("lattice-params-f", bytemuck_slice(&params_f));
        let params_u_buf = self.storage_buffer("lattice-params-u", bytemuck_slice(&params_u));
        let out_size = coords.len() * 16;
        let out_buf = self.create_buffer(
            "lattice-out",
            &vec![0u8; out_size],
            wgpu::BufferUsages::STORAGE,
        );
        let workgroups = ((coords.len() + 63) / 64) as u32;
        self.run_kernel(
            "lattice-field",
            WG_LATTICE,
            &[
                (0, &coords_buf),
                (1, &defects_buf),
                (2, &params_f_buf),
                (3, &params_u_buf),
                (4, &out_buf),
            ],
            4,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&out_buf, out_size);
        bytes
            .chunks_exact(16)
            .map(|c| {
                [
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    f32::from_le_bytes([c[12], c[13], c[14], c[15]]),
                ]
            })
            .collect()
    }

    /// Карта плотности дефектов на сетке (нормированные координаты 0..1).
    pub fn defect_density_grid_f32(
        &self,
        defects: &[[f32; 2]],
        strength: &[f32],
        width: usize,
        height: usize,
        sigma: f32,
    ) -> Vec<f32> {
        if width == 0 || height == 0 {
            return Vec::new();
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut defects_flat = Vec::with_capacity(defects.len().max(1) * 4);
        for (i, d) in defects.iter().enumerate() {
            defects_flat.extend_from_slice(&[
                d[0],
                d[1],
                0.0,
                strength.get(i).copied().unwrap_or(1.0),
            ]);
        }
        if defects_flat.is_empty() {
            defects_flat.extend_from_slice(&[0.0; 4]);
        }
        let params_f: [f32; 4] = [sigma, 0.0, 0.0, 0.0];
        let params_u: [u32; 4] = [width as u32, height as u32, defects.len() as u32, 0];
        let defects_buf = self.storage_buffer("density-defects", bytemuck_slice(&defects_flat));
        let params_f_buf = self.storage_buffer("density-params-f", bytemuck_slice(&params_f));
        let params_u_buf = self.storage_buffer("density-params-u", bytemuck_slice(&params_u));
        let total = width * height;
        let out_buf = self.create_buffer(
            "density-out",
            &vec![0u8; total * 4],
            wgpu::BufferUsages::STORAGE,
        );
        let workgroups = ((total + 63) / 64) as u32;
        self.run_kernel(
            "defect-density-grid",
            WG_DENSITY,
            &[
                (0, &defects_buf),
                (1, &params_f_buf),
                (2, &params_u_buf),
                (3, &out_buf),
            ],
            3,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&out_buf, total * 4);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Отмечает кристаллы пластины, поражённые дефектами (флаги по сетке n_cols × n_rows).
    pub fn classify_defects_grid(&self, defects: &[[f32; 2]], grid: DieGridParams) -> Vec<u32> {
        let total = (grid.n_cols as usize) * (grid.n_rows as usize);
        if defects.is_empty() || total == 0 {
            return vec![0; total];
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut defects_flat = Vec::with_capacity(defects.len() * 4);
        for d in defects {
            defects_flat.extend_from_slice(&[d[0], d[1], 0.0, 1.0]);
        }
        let params_f: [f32; 4] = [grid.die_w, grid.die_h, grid.grid_w, grid.grid_h];
        let params_u: [u32; 4] = [grid.n_cols, grid.n_rows, 0, 0];
        let defects_buf = self.storage_buffer("classify-defects", bytemuck_slice(&defects_flat));
        let params_f_buf = self.storage_buffer("classify-params-f", bytemuck_slice(&params_f));
        let params_u_buf = self.storage_buffer("classify-params-u", bytemuck_slice(&params_u));
        let out_buf = self.create_buffer(
            "classify-out",
            &vec![0u8; total * 4],
            wgpu::BufferUsages::STORAGE,
        );
        let workgroups = ((defects.len() + 63) / 64) as u32;
        self.run_kernel(
            "classify-defects",
            WG_CLASSIFY,
            &[
                (0, &defects_buf),
                (1, &params_f_buf),
                (2, &params_u_buf),
                (3, &out_buf),
            ],
            3,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&out_buf, total * 4);
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// CSR matvec в FP64 на GPU (`None` если адаптер не поддерживает shader-f64).
    pub fn csr_matvec_f64(
        &self,
        row_ptr: &[usize],
        col_idx: &[usize],
        values: &[f64],
        x: &[f64],
    ) -> Option<Vec<f64>> {
        if !self.info.supports_f64 {
            return None;
        }
        let nrows = row_ptr.len().saturating_sub(1);
        if nrows == 0 || x.len() < nrows {
            return None;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let row_ptr_u32: Vec<u32> = row_ptr.iter().map(|&v| v as u32).collect();
        let col_idx_u32: Vec<u32> = col_idx.iter().map(|&v| v as u32).collect();
        let row_buf = self.storage_buffer("csr-rowptr", bytemuck_slice(&row_ptr_u32));
        let col_buf = self.storage_buffer("csr-colidx", bytemuck_slice(&col_idx_u32));
        let val_buf = self.storage_buffer("csr-values", bytemuck_slice(values));
        let x_buf = self.storage_buffer("csr-x", bytemuck_slice(&x[..nrows]));
        let out_buf = self.create_buffer(
            "csr-out",
            &vec![0u8; nrows * 8],
            wgpu::BufferUsages::STORAGE,
        );
        let params_u: [u32; 4] = [nrows as u32, values.len() as u32, 0, 0];
        let params_buf = self.storage_buffer("csr-params", bytemuck_slice(&params_u));
        let workgroups = ((nrows + 63) / 64) as u32;
        self.run_kernel(
            "csr-matvec-f64",
            WG_CSR_MATVEC_F64,
            &[
                (0, &row_buf),
                (1, &col_buf),
                (2, &val_buf),
                (3, &x_buf),
                (4, &out_buf),
                (5, &params_buf),
            ],
            4,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&out_buf, nrows * 8);
        Some(
            bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        )
    }

    /// Применение 5/7-точечного шаблона Пуассона в FP64 на GPU.
    pub fn stencil_apply_f64(&self, desc: &StencilDesc<'_>, x: &[f64]) -> Option<Vec<f64>> {
        if !self.info.supports_f64 {
            return None;
        }
        let total = desc.nx * desc.ny * desc.nz;
        if total == 0 || x.len() < total {
            return None;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let params_u: [u32; 4] = [desc.nx as u32, desc.ny as u32, desc.nz as u32, 0];
        let params_f: [f64; 8] = [
            desc.inv_dx2,
            desc.inv_dy2,
            desc.inv_dz2,
            desc.robin_alpha,
            desc.dz,
            0.0,
            0.0,
            0.0,
        ];
        let dir_mask: Vec<u32> = desc.dirichlet_mask.iter().map(|&b| b as u32).collect();
        let robin_mask: Vec<u32> = desc.robin_mask.iter().map(|&b| b as u32).collect();
        let params_u_buf = self.storage_buffer("stencil-params-u", bytemuck_slice(&params_u));
        let params_f_buf = self.storage_buffer("stencil-params-f", bytemuck_slice(&params_f));
        let eps_buf = self.storage_buffer("stencil-eps", bytemuck_slice(&desc.eps_r[..total]));
        let dir_mask_buf = self.storage_buffer("stencil-dir-mask", bytemuck_slice(&dir_mask));
        let dir_val_buf = self.storage_buffer(
            "stencil-dir-val",
            bytemuck_slice(&desc.dirichlet_values[..total]),
        );
        let robin_buf = self.storage_buffer("stencil-robin", bytemuck_slice(&robin_mask));
        let x_buf = self.storage_buffer("stencil-x", bytemuck_slice(&x[..total]));
        let out_buf = self.create_buffer(
            "stencil-out",
            &vec![0u8; total * 8],
            wgpu::BufferUsages::STORAGE,
        );
        let workgroups = ((total + 63) / 64) as u32;
        self.run_kernel(
            "stencil-apply-f64",
            WG_STENCIL_F64,
            &[
                (0, &params_u_buf),
                (1, &params_f_buf),
                (2, &eps_buf),
                (3, &dir_mask_buf),
                (4, &dir_val_buf),
                (5, &robin_buf),
                (6, &x_buf),
                (7, &out_buf),
            ],
            7,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&out_buf, total * 8);
        Some(
            bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        )
    }

    /// Расчёт модуля градиента потенциала на GPU, с точками второго порядка внутри сетки.
    pub fn electric_field_magnitude_f32(
        &self,
        potential_v: &[f64],
        shape: [usize; 3],
        spacing_m: [f64; 3],
    ) -> Option<Vec<f64>> {
        let [nx, ny, nz] = shape;
        let total = nx.checked_mul(ny)?.checked_mul(nz)?;
        if total == 0
            || potential_v.len() != total
            || shape.iter().any(|&axis| axis > u32::MAX as usize)
            || spacing_m
                .iter()
                .any(|&spacing| !spacing.is_finite() || spacing <= 0.0)
        {
            return None;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let potential: Vec<f32> = potential_v.iter().map(|&value| value as f32).collect();
        if potential.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let params_f: [f32; 4] = [
            spacing_m[0] as f32,
            spacing_m[1] as f32,
            spacing_m[2] as f32,
            0.0,
        ];
        let params_u: [u32; 4] = [nx as u32, ny as u32, nz as u32, 0];
        let potential_buf = self.storage_buffer("electric-potential", bytemuck_slice(&potential));
        let params_f_buf = self.storage_buffer("electric-params-f", bytemuck_slice(&params_f));
        let params_u_buf = self.storage_buffer("electric-params-u", bytemuck_slice(&params_u));
        let out_buf = self.create_buffer(
            "electric-field-out",
            &vec![0u8; total * 4],
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel(
            "electric-field-magnitude-f32",
            WG_ELECTRIC_FIELD_F32,
            &[
                (0, &potential_buf),
                (1, &params_f_buf),
                (2, &params_u_buf),
                (3, &out_buf),
            ],
            3,
            ((total + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&out_buf, total * 4);
        Some(
            bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64)
                .collect(),
        )
    }

    pub(crate) fn memory_transport_f32(
        &self,
        params: &crate::memory_state::MemoryDeviceParameters,
        config: &crate::memory_transport::MemoryTransportConfig,
    ) -> Result<GpuMemoryTransportResult, String> {
        let shape = config.grid_shape;
        let [nx, ny, nz] = shape;
        let path_axis = match params.device_type {
            crate::memory_state::MemoryDeviceType::Memristor => 2,
            crate::memory_state::MemoryDeviceType::Memtransistor => 0,
        };
        let path_nodes = shape[path_axis];
        let total = nx
            .checked_mul(ny)
            .and_then(|nodes| nodes.checked_mul(nz))
            .ok_or_else(|| "Размер GPU-сетки переполнен".to_string())?;
        if path_nodes > u32::MAX as usize
            || config.time_steps > u32::MAX as usize
            || shape.iter().any(|&axis| axis > u32::MAX as usize)
        {
            return Err("Размеры GPU-сетки превышают пределы wgpu".into());
        }
        let params_f: [f32; 16] = [
            config.applied_voltage_v as f32,
            config.gate_voltage_v as f32,
            match params.device_type {
                crate::memory_state::MemoryDeviceType::Memristor => params.active_layer_nm * 1e-9,
                crate::memory_state::MemoryDeviceType::Memtransistor => params.length_um * 1e-6,
            } as f32,
            config.duration_s as f32,
            params.temperature_k as f32,
            params.ion_mobility_cm2_vs as f32,
            params.activation_energy_ev as f32,
            params.vacancy_charge_number as f32,
            params.vacancy_concentration_cm3 as f32,
            params.vacancy_site_density_cm3 as f32,
            params.hopping_activation_ev as f32,
            params.hopping_distance_nm as f32,
            params.localization_length_nm as f32,
            params.hopping_attempt_frequency_hz as f32,
            params.gate_coupling as f32,
            params.initial_state as f32,
        ];
        if params_f.iter().any(|value| !value.is_finite()) {
            return Err("Параметры memory transport не представимы в GPU FP32".into());
        }
        let params_u = [
            path_nodes as u32,
            config.time_steps as u32,
            u32::from(params.device_type == crate::memory_state::MemoryDeviceType::Memtransistor),
            0,
        ];
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let params_f_buf = self.storage_buffer("memory-params-f", bytemuck_slice(&params_f));
        let params_u_buf = self.storage_buffer("memory-params-u", bytemuck_slice(&params_u));
        let profile_size = path_nodes * 16;
        let profile_a_buf = self.create_buffer(
            "memory-profile-a",
            &vec![0u8; profile_size],
            wgpu::BufferUsages::STORAGE,
        );
        let profile_b_buf = self.create_buffer(
            "memory-profile-b",
            &vec![0u8; profile_size],
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel_multi(
            "memory-hopping-vacancy-transport-f32",
            WG_MEMORY_PROFILE_F32,
            &[
                (0, &params_f_buf),
                (1, &params_u_buf),
                (2, &profile_a_buf),
                (3, &profile_b_buf),
            ],
            &[2, 3],
            1,
        );
        let profile_a = read_vec4_f32(&self.read_buffer_bytes(&profile_a_buf, profile_size));
        let profile_b = read_vec4_f32(&self.read_buffer_bytes(&profile_b_buf, profile_size));
        if profile_b
            .first()
            .map(|value| value[3] < 0.0)
            .unwrap_or(true)
        {
            return Err("Для устойчивой миграции GPU-схеме требуется более 100000 шагов".into());
        }

        let expand_params = [nx as u32, ny as u32, nz as u32, path_axis as u32];
        let expand_params_buf =
            self.storage_buffer("memory-expand-params", bytemuck_slice(&expand_params));
        let volume_size = total * 16;
        let volume_a_buf = self.create_buffer(
            "memory-volume-a",
            &vec![0u8; volume_size],
            wgpu::BufferUsages::STORAGE,
        );
        let volume_b_buf = self.create_buffer(
            "memory-volume-b",
            &vec![0u8; volume_size],
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel_multi(
            "memory-profile-to-volume-f32",
            WG_MEMORY_EXPAND_F32,
            &[
                (0, &profile_a_buf),
                (1, &profile_b_buf),
                (2, &expand_params_buf),
                (3, &volume_a_buf),
                (4, &volume_b_buf),
            ],
            &[3, 4],
            ((total + 63) / 64) as u32,
        );
        let volume_a = read_vec4_f32(&self.read_buffer_bytes(&volume_a_buf, volume_size));
        let volume_b = read_vec4_f32(&self.read_buffer_bytes(&volume_b_buf, volume_size));
        Ok(GpuMemoryTransportResult {
            profile_a,
            profile_b,
            volume_a,
            volume_b,
        })
    }

    pub fn tcad_fvm_residual_f32(
        &self,
        problem: &crate::tcad::TcadProblem,
        state: &crate::tcad::TcadState,
        step: &crate::tcad::TcadStep,
    ) -> Result<crate::tcad::TcadResidual, crate::tcad::TcadError> {
        use crate::tcad::{
            BoundaryCondition, SpeciesKind, TcadError, TransportModel, TunnelingModel,
        };

        let cells = problem.mesh.cell_volumes_m3.len();
        let faces = problem.mesh.faces.len();
        let species_count = problem.species.len();
        let trap_count = problem.traps.len();
        let equation_stride = species_count + 4 + trap_count;
        if [cells, faces, species_count]
            .iter()
            .any(|&value| value > u32::MAX as usize)
            || cells
                .checked_mul(equation_stride)
                .and_then(|values| values.checked_mul(4))
                .is_none()
        {
            return Err(TcadError::Gpu(
                "Размер TCAD-системы превышает пределы GPU".into(),
            ));
        }

        let mut face_cells = Vec::with_capacity(faces);
        let mut face_area_distance = Vec::with_capacity(faces);
        let mut face_neighbour_distance = Vec::with_capacity(faces);
        let mut face_bc_kind = Vec::with_capacity(faces);
        let mut face_bc_params = Vec::with_capacity(faces);
        let mut face_bc_density = Vec::with_capacity(faces * species_count);
        for face in &problem.mesh.faces {
            face_cells.push([face.owner, face.neighbour.unwrap_or(u32::MAX)]);
            face_area_distance.push([
                face.area_normal_m2[0],
                face.area_normal_m2[1],
                face.area_normal_m2[2],
                face.owner_distance_m,
            ]);
            face_neighbour_distance.push(face.neighbour_distance_m);
            let mut kind = 0u32;
            let mut params = [0.0f32; 4];
            let mut densities = vec![0.0f32; species_count];
            if let Some(boundary_id) = face.boundary_id {
                match problem.boundaries.get(&boundary_id).ok_or_else(|| {
                    TcadError::InvalidModel(format!("Не задано граничное условие {boundary_id}"))
                })? {
                    BoundaryCondition::OhmicContact {
                        potential_v,
                        species_density_m3,
                    } => {
                        kind = 1;
                        params[0] = *potential_v;
                        densities.copy_from_slice(species_density_m3);
                    }
                    BoundaryCondition::SchottkyContact {
                        potential_v,
                        barrier_height_ev,
                        image_force_lowering,
                        vacancy_barrier_coefficient_ev,
                        species_density_m3,
                    } => {
                        kind = if *image_force_lowering { 3 } else { 2 };
                        params[0] = *potential_v;
                        params[1] = *barrier_height_ev;
                        params[2] = *vacancy_barrier_coefficient_ev;
                        densities.copy_from_slice(species_density_m3);
                    }
                    BoundaryCondition::TunnelingContact {
                        potential_v,
                        species_density_m3,
                        model,
                    } => {
                        params[0] = *potential_v;
                        densities.copy_from_slice(species_density_m3);
                        match model {
                            TunnelingModel::Direct {
                                barrier_height_ev,
                                thickness_m,
                                effective_mass_kg,
                            } => {
                                kind = 7;
                                params[1] = *barrier_height_ev;
                                params[2] = *thickness_m;
                                params[3] = *effective_mass_kg;
                            }
                            TunnelingModel::FowlerNordheim {
                                barrier_height_ev,
                                effective_mass_kg,
                            } => {
                                kind = 8;
                                params[1] = *barrier_height_ev;
                                params[2] = *effective_mass_kg;
                            }
                            TunnelingModel::TrapAssisted {
                                trap_index,
                                attempt_velocity_m_s,
                                characteristic_field_v_m,
                            } => {
                                kind = 9;
                                params[1] = *trap_index as f32;
                                params[2] = *attempt_velocity_m_s;
                                params[3] = *characteristic_field_v_m;
                            }
                        }
                    }
                    BoundaryCondition::BlockingIons => kind = 4,
                    BoundaryCondition::ReactiveIon {
                        species_index,
                        surface_rate_m_s,
                        equilibrium_density_m3,
                    } => {
                        kind = 5;
                        params[0] = *species_index as f32;
                        params[1] = *surface_rate_m_s;
                        params[2] = *equilibrium_density_m3;
                    }
                    BoundaryCondition::ThermalDirichlet { temperature_k } => {
                        kind = 6;
                        params[0] = *temperature_k;
                    }
                }
            }
            face_bc_kind.push(kind);
            face_bc_params.push(params);
            face_bc_density.extend(densities);
        }

        let mut dielectric_rows = Vec::with_capacity(cells * 3);
        let mut fixed_charge = Vec::with_capacity(cells);
        let mut cell_temperature = Vec::with_capacity(cells);
        let mut thermal_conductivity = Vec::with_capacity(cells);
        let mut volumetric_heat_capacity = Vec::with_capacity(cells);
        for (index, material) in problem.cell_materials.iter().enumerate() {
            for row in material.dielectric.relative_permittivity {
                dielectric_rows.push([row[0], row[1], row[2], 0.0]);
            }
            fixed_charge.push(material.fixed_charge_c_m3);
            thermal_conductivity.push(material.thermal_conductivity_w_mk);
            volumetric_heat_capacity.push(material.volumetric_heat_capacity_j_m3k);
            cell_temperature.push([
                state.lattice_temperature_k[index],
                state.electron_temperature_k[index],
                state.hole_temperature_k[index],
                0.0,
            ]);
        }
        let cell_face_offsets = &problem.mesh.cell_face_offsets;
        let cell_face_refs = &problem.mesh.cell_face_refs;
        let cell_volume = &problem.mesh.cell_volumes_m3;
        let potential = &state.potential_v;
        let species_data: Vec<[f32; 5]> = problem
            .species
            .iter()
            .map(|species| {
                let kind = match species.kind {
                    SpeciesKind::Electron => 0.0,
                    SpeciesKind::Hole => 1.0,
                    SpeciesKind::Ion => 2.0,
                };
                [
                    species.charge_number as f32,
                    species.diffusion_m2_s,
                    kind,
                    species.quantum_effective_mass_kg.unwrap_or(0.0),
                    species.carrier_energy_relaxation_time_s.unwrap_or(0.0),
                ]
            })
            .collect();
        let species_model_data: Vec<[f32; 8]> = problem
            .species
            .iter()
            .map(|species| match species.model {
                TransportModel::DriftDiffusion {
                    reference_mobility_m2_vs,
                    field_saturation_v_m,
                    doping_degradation_m3,
                    surface_scattering,
                    defect_scattering,
                } => [
                    0.0,
                    reference_mobility_m2_vs,
                    field_saturation_v_m,
                    doping_degradation_m3,
                    surface_scattering,
                    defect_scattering,
                    0.0,
                    0.0,
                ],
                TransportModel::MottVariableRangeHopping {
                    localization_length_m,
                    characteristic_temperature_k,
                    prefactor_s_m,
                } => [
                    1.0,
                    localization_length_m,
                    characteristic_temperature_k,
                    prefactor_s_m,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                TransportModel::PooleFrenkel {
                    zero_field_conductivity_s_m,
                    field_coefficient_sqrt_m_v,
                } => [
                    2.0,
                    zero_field_conductivity_s_m,
                    field_coefficient_sqrt_m_v,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                TransportModel::MottGurneyIonic {
                    attempt_mobility_m2_vs,
                    activation_energy_ev,
                    field_coefficient_m_v,
                } => [
                    3.0,
                    attempt_mobility_m2_vs,
                    activation_energy_ev,
                    field_coefficient_m_v,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            })
            .collect();
        let flatten_species = |fields: &[Vec<f32>]| -> Vec<f32> {
            fields
                .iter()
                .flat_map(|field| field.iter().copied())
                .collect()
        };
        let density = flatten_species(&state.species_density_m3);
        let previous_density = flatten_species(&step.previous_species_density_m3);
        let source = flatten_species(&step.species_sources_m3_s);
        let trap_occupancy = flatten_species(&state.trap_occupancy);
        let previous_trap_occupancy = flatten_species(&step.previous_trap_occupancy);
        let trap_density: Vec<f32> = problem
            .traps
            .iter()
            .flat_map(|trap| trap.density_m3.iter().copied())
            .collect();
        let mut trap_parameters = Vec::with_capacity(trap_count * 9);
        for trap in &problem.traps {
            trap_parameters.extend_from_slice(&[
                trap.electron_species as f32,
                trap.hole_species as f32,
                trap.electron_capture_m3_s,
                trap.hole_capture_m3_s,
                trap.electron_emission_s,
                trap.hole_emission_s,
                trap.empty_charge_number as f32,
                trap.occupied_charge_number as f32,
                trap.energy_level_ev,
            ]);
        }
        let mut mesh_u = Vec::new();
        let mut params_u = vec![0u32; 34];
        params_u[0] = cells as u32;
        params_u[1] = faces as u32;
        params_u[2] = species_count as u32;
        params_u[28] = trap_count as u32;
        params_u[3] = step.duration_s.to_bits();
        params_u[4] = mesh_u.len() as u32;
        mesh_u.extend_from_slice(cell_face_offsets);
        params_u[5] = mesh_u.len() as u32;
        mesh_u.extend(cell_face_refs.iter().map(|reference| *reference as u32));
        params_u[6] = mesh_u.len() as u32;
        mesh_u.extend(face_cells.iter().flatten().copied());
        params_u[7] = mesh_u.len() as u32;
        mesh_u.extend_from_slice(&face_bc_kind);

        let flatten_vec4 = |fields: &[[f32; 4]]| -> Vec<f32> {
            fields
                .iter()
                .flat_map(|field| field.iter().copied())
                .collect()
        };
        let face_geometry = flatten_vec4(&face_area_distance);
        let face_boundary_params = flatten_vec4(&face_bc_params);
        let dielectric_data = flatten_vec4(&dielectric_rows);
        let cell_temperatures = flatten_vec4(&cell_temperature);
        let species_parameters: Vec<f32> = species_data
            .iter()
            .flat_map(|parameters| parameters.iter().copied())
            .collect();
        let species_models: Vec<f32> = species_model_data
            .iter()
            .flat_map(|model| model.iter().copied())
            .collect();
        let mut data_f = Vec::new();
        macro_rules! append_segment {
            ($offset:expr, $values:expr) => {{
                params_u[$offset] = data_f.len() as u32;
                data_f.extend_from_slice($values);
            }};
        }
        append_segment!(8, &face_geometry);
        append_segment!(9, &face_neighbour_distance);
        append_segment!(10, &face_boundary_params);
        append_segment!(11, &face_bc_density);
        append_segment!(12, &dielectric_data);
        append_segment!(13, &fixed_charge);
        append_segment!(14, cell_volume);
        append_segment!(15, potential);
        append_segment!(16, &cell_temperatures);
        append_segment!(17, &species_parameters);
        append_segment!(18, &density);
        append_segment!(19, &previous_density);
        append_segment!(20, &source);
        append_segment!(21, &species_models);
        append_segment!(22, &thermal_conductivity);
        append_segment!(23, &volumetric_heat_capacity);
        append_segment!(24, &step.previous_lattice_temperature_k);
        append_segment!(25, &step.heat_sources_w_m3);
        append_segment!(26, &step.previous_electron_temperature_k);
        append_segment!(27, &step.previous_hole_temperature_k);
        append_segment!(29, &trap_parameters);
        append_segment!(30, &trap_occupancy);
        append_segment!(31, &previous_trap_occupancy);
        append_segment!(32, &trap_density);

        let residual_count = cells
            .checked_mul(equation_stride)
            .ok_or_else(|| TcadError::InvalidState("Размер TCAD residual переполнен".into()))?;
        let terminal_current_count = faces
            .checked_mul(species_count)
            .ok_or_else(|| TcadError::InvalidState("Размер контактных токов переполнен".into()))?;
        let output_count = residual_count
            .checked_add(terminal_current_count)
            .ok_or_else(|| TcadError::InvalidState("Размер GPU TCAD output переполнен".into()))?;
        params_u[33] = residual_count as u32;
        if residual_count > u32::MAX as usize
            || mesh_u.len() > u32::MAX as usize
            || data_f.len() > u32::MAX as usize
            || [mesh_u.len() * 4, data_f.len() * 4, output_count * 4]
                .iter()
                .any(|&bytes| bytes > self.device.limits().max_storage_buffer_binding_size as usize)
        {
            return Err(TcadError::Gpu(
                "Сетка TCAD превышает лимит GPU storage buffer".into(),
            ));
        }

        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let params_buf = self.storage_buffer("tcad-params", bytemuck_slice(&params_u));
        let mesh_buf = self.storage_buffer("tcad-mesh-index", bytemuck_slice(&mesh_u));
        let data_buf = self.storage_buffer("tcad-fields-and-models", bytemuck_slice(&data_f));
        let residual_buf = self.create_buffer(
            "tcad-fvm-residual",
            &vec![0u8; output_count * 4],
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel(
            "tcad-unstructured-fvm-scharfetter-gummel-f32",
            WG_TCAD_FVM_RESIDUAL_F32,
            &[
                (0, &params_buf),
                (1, &mesh_buf),
                (2, &data_buf),
                (3, &residual_buf),
            ],
            3,
            ((cells + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&residual_buf, output_count * 4);
        let raw: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if raw.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::Gpu(
                "GPU TCAD FVM вернул не конечный невязочный вектор".into(),
            ));
        }
        let mut poisson_c = vec![0.0; cells];
        let mut continuity_particles_s = vec![vec![0.0; cells]; species_count];
        let mut lattice_heat_w = vec![0.0; cells];
        let mut electron_energy_w = vec![0.0; cells];
        let mut hole_energy_w = vec![0.0; cells];
        let mut trap_occupancy_particles_s = vec![vec![0.0; cells]; trap_count];
        let mut terminal_currents_a = std::collections::HashMap::new();
        for cell in 0..cells {
            let offset = cell * equation_stride;
            poisson_c[cell] = raw[offset];
            for species in 0..species_count {
                continuity_particles_s[species][cell] = raw[offset + species + 1];
            }
            lattice_heat_w[cell] = raw[offset + species_count + 1];
            electron_energy_w[cell] = raw[offset + species_count + 2];
            hole_energy_w[cell] = raw[offset + species_count + 3];
            for trap in 0..trap_count {
                trap_occupancy_particles_s[trap][cell] = raw[offset + species_count + 4 + trap];
            }
        }
        for (face_index, face) in problem.mesh.faces.iter().enumerate() {
            if let Some(boundary_id) = face.boundary_id {
                if matches!(
                    problem.boundaries.get(&boundary_id),
                    Some(
                        BoundaryCondition::OhmicContact { .. }
                            | BoundaryCondition::SchottkyContact { .. }
                            | BoundaryCondition::TunnelingContact { .. }
                    )
                ) {
                    let current = (0..species_count)
                        .map(|species| raw[residual_count + face_index * species_count + species])
                        .sum::<f32>();
                    *terminal_currents_a.entry(boundary_id).or_insert(0.0) += current;
                }
            }
        }
        Ok(crate::tcad::TcadResidual {
            poisson_c,
            continuity_particles_s,
            lattice_heat_w,
            electron_energy_w,
            hole_energy_w,
            trap_occupancy_particles_s,
            terminal_currents_a,
        })
    }

    pub fn tcad_amr_indicator_f32(
        &self,
        problem: &crate::tcad::TcadProblem,
        state: &crate::tcad::TcadState,
        threshold: f32,
    ) -> Result<crate::tcad::TcadRefinementPlan, crate::tcad::TcadError> {
        use crate::tcad::TcadError;

        let cells = problem.mesh.cell_volumes_m3.len();
        let species_count = problem.species.len();
        let trap_count = problem.traps.len();
        if [cells, problem.mesh.faces.len(), species_count, trap_count]
            .iter()
            .any(|&value| value > u32::MAX as usize)
            || !threshold.is_finite()
            || threshold <= 0.0
        {
            return Err(TcadError::InvalidState(
                "Некорректный размер сетки или порог AMR".into(),
            ));
        }

        let mut mesh_u = Vec::new();
        let mut params_u = vec![0u32; 13];
        params_u[0] = cells as u32;
        params_u[1] = species_count as u32;
        params_u[2] = trap_count as u32;
        params_u[3] = threshold.to_bits();
        params_u[4] = mesh_u.len() as u32;
        mesh_u.extend_from_slice(&problem.mesh.cell_face_offsets);
        params_u[5] = mesh_u.len() as u32;
        mesh_u.extend(
            problem
                .mesh
                .cell_face_refs
                .iter()
                .map(|reference| *reference as u32),
        );
        params_u[6] = mesh_u.len() as u32;
        for face in &problem.mesh.faces {
            mesh_u.push(face.owner);
            mesh_u.push(face.neighbour.unwrap_or(u32::MAX));
        }

        let mut data_f = Vec::new();
        macro_rules! append_amr_field {
            ($offset:expr, $values:expr) => {{
                params_u[$offset] = data_f.len() as u32;
                data_f.extend_from_slice($values);
            }};
        }
        append_amr_field!(7, &state.potential_v);
        let species_density: Vec<f32> = state
            .species_density_m3
            .iter()
            .flat_map(|field| field.iter().copied())
            .collect();
        append_amr_field!(8, &species_density);
        append_amr_field!(9, &state.lattice_temperature_k);
        append_amr_field!(10, &state.electron_temperature_k);
        append_amr_field!(11, &state.hole_temperature_k);
        let trap_occupancy: Vec<f32> = state
            .trap_occupancy
            .iter()
            .flat_map(|field| field.iter().copied())
            .collect();
        append_amr_field!(12, &trap_occupancy);

        if mesh_u.len() > u32::MAX as usize
            || data_f.len() > u32::MAX as usize
            || [mesh_u.len() * 4, data_f.len() * 4, cells * 8]
                .iter()
                .any(|&bytes| bytes > self.device.limits().max_storage_buffer_binding_size as usize)
        {
            return Err(TcadError::Gpu(
                "Сетка превышает лимит GPU AMR storage buffer".into(),
            ));
        }

        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let params_buf = self.storage_buffer("tcad-amr-params", bytemuck_slice(&params_u));
        let mesh_buf = self.storage_buffer("tcad-amr-mesh", bytemuck_slice(&mesh_u));
        let data_buf = self.storage_buffer("tcad-amr-fields", bytemuck_slice(&data_f));
        let output_size = cells * 8;
        let output_buf = self.create_buffer(
            "tcad-amr-indicators",
            &vec![0u8; output_size],
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel(
            "tcad-amr-relative-jump-indicator",
            WG_TCAD_AMR_INDICATOR_F32,
            &[
                (0, &params_buf),
                (1, &mesh_buf),
                (2, &data_buf),
                (3, &output_buf),
            ],
            3,
            ((cells + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&output_buf, output_size);
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        let mut indicators = Vec::with_capacity(cells);
        let mut marked_cell_indices = Vec::new();
        for cell in 0..cells {
            let indicator = values[cell * 2];
            if !indicator.is_finite() {
                return Err(TcadError::Gpu(
                    "GPU AMR estimator вернул не конечный индикатор".into(),
                ));
            }
            indicators.push(indicator);
            if values[cell * 2 + 1] > 0.5 {
                marked_cell_indices.push(cell as u32);
            }
        }
        Ok(crate::tcad::TcadRefinementPlan {
            indicators,
            marked_cell_indices,
        })
    }

    pub(crate) fn tcad_dense_solve_gpu_f32(
        &self,
        n: usize,
        matrix: &[f32],
        rhs: &[f32],
    ) -> Result<Vec<f32>, crate::tcad::TcadError> {
        use crate::tcad::TcadError;
        if n == 0
            || n > 256
            || matrix.len() != n * n
            || rhs.len() != n
            || matrix.iter().chain(rhs).any(|value| !value.is_finite())
        {
            return Err(TcadError::InvalidState(
                "GPU dense solve требует конечную систему размером 1..=256".into(),
            ));
        }
        let mut work = vec![0.0f32; n * 2 + 1];
        work[..n].copy_from_slice(rhs);
        let params = [n as u32];
        let matrix_bytes = bytemuck_slice(matrix);
        let work_bytes = bytemuck_slice(&work);
        if matrix_bytes.len() > self.device.limits().max_storage_buffer_binding_size as usize
            || work_bytes.len() > self.device.limits().max_storage_buffer_binding_size as usize
        {
            return Err(TcadError::Gpu(
                "Dense Newton matrix превышает лимит GPU storage buffer".into(),
            ));
        }
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let params_buf = self.storage_buffer("tcad-dense-solve-params", bytemuck_slice(&params));
        let matrix_buf = self.storage_buffer("tcad-dense-solve-matrix", matrix_bytes);
        let work_buf = self.storage_buffer("tcad-dense-solve-work", work_bytes);
        self.run_kernel_multi(
            "tcad-dense-pivoted-gaussian-elimination",
            WG_TCAD_DENSE_SOLVE_F32,
            &[(0, &params_buf), (1, &matrix_buf), (2, &work_buf)],
            &[1, 2],
            1,
        );
        let bytes = self.read_buffer_bytes(&work_buf, work_bytes.len());
        let result: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if result[n * 2] > 0.5 {
            return Err(TcadError::Gpu(
                "GPU Newton Jacobian вырождена или плохо обусловлена".into(),
            ));
        }
        let solution = result[n..n * 2].to_vec();
        if solution.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::Gpu(
                "GPU dense solve вернул не конечный update".into(),
            ));
        }
        Ok(solution)
    }

    pub(crate) fn tcad_jacobian_fd_gpu_f32(
        &self,
        n: usize,
        base_residual: &[f32],
        perturbed_columns: &[f32],
        epsilons: &[f32],
    ) -> Result<Vec<f32>, crate::tcad::TcadError> {
        use crate::tcad::TcadError;
        let matrix_len = n
            .checked_mul(n)
            .ok_or_else(|| TcadError::InvalidState("Размер Newton Jacobian переполнен".into()))?;
        if n == 0
            || base_residual.len() != n
            || perturbed_columns.len() != matrix_len
            || epsilons.len() != n
            || epsilons
                .iter()
                .any(|epsilon| !epsilon.is_finite() || *epsilon == 0.0)
            || base_residual
                .iter()
                .chain(perturbed_columns)
                .any(|value| !value.is_finite())
        {
            return Err(TcadError::InvalidState(
                "Некорректные данные для finite-difference Jacobian".into(),
            ));
        }
        let params = [n as u32];
        let mut base_and_epsilon = Vec::with_capacity(n * 2);
        base_and_epsilon.extend_from_slice(base_residual);
        base_and_epsilon.extend_from_slice(epsilons);
        let jacobian = vec![0.0f32; matrix_len];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let params_buf = self.storage_buffer("tcad-jacobian-params", bytemuck_slice(&params));
        let base_buf = self.storage_buffer(
            "tcad-jacobian-base-epsilon",
            bytemuck_slice(&base_and_epsilon),
        );
        let perturbed_buf =
            self.storage_buffer("tcad-jacobian-columns", bytemuck_slice(perturbed_columns));
        let jacobian_buf = self.storage_buffer("tcad-jacobian-output", bytemuck_slice(&jacobian));
        self.run_kernel(
            "tcad-finite-difference-jacobian",
            WG_TCAD_JACOBIAN_FD_F32,
            &[
                (0, &params_buf),
                (1, &base_buf),
                (2, &perturbed_buf),
                (3, &jacobian_buf),
            ],
            3,
            ((matrix_len + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&jacobian_buf, matrix_len * 4);
        let result: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if result.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::Gpu(
                "GPU Jacobian содержит не конечные элементы".into(),
            ));
        }
        Ok(result)
    }

    pub(crate) fn tcad_norm_inf_gpu_f32(
        &self,
        values: &[f32],
    ) -> Result<f32, crate::tcad::TcadError> {
        use crate::tcad::TcadError;
        if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::InvalidState(
                "Норма GPU-вектора требует непустые конечные значения".into(),
            ));
        }
        let params = [values.len() as u32];
        let output = [0.0f32];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let params_buf = self.storage_buffer("tcad-norm-params", bytemuck_slice(&params));
        let values_buf = self.storage_buffer("tcad-norm-input", bytemuck_slice(values));
        let output_buf = self.storage_buffer("tcad-norm-output", bytemuck_slice(&output));
        self.run_kernel(
            "tcad-infinity-norm",
            WG_TCAD_NORM_INF_F32,
            &[(0, &params_buf), (1, &values_buf), (2, &output_buf)],
            2,
            1,
        );
        let bytes = self.read_buffer_bytes(&output_buf, 4);
        let norm = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if !norm.is_finite() {
            return Err(TcadError::Gpu(
                "GPU infinity norm вернул не конечное значение".into(),
            ));
        }
        Ok(norm)
    }

    pub(crate) fn tcad_mixed_mode_kcl_gpu_f32(
        &self,
        device_current_a: f32,
        source_voltage_v: f32,
        terminal_voltage_v: f32,
        resistance_ohm: f32,
        capacitance_f: f32,
        previous_voltage_v: f32,
        time_step_s: f32,
        current_limit_a: Option<f32>,
    ) -> Result<(f32, f32), crate::tcad::TcadError> {
        use crate::tcad::TcadError;
        let limit = current_limit_a.unwrap_or(0.0);
        let input = [
            device_current_a,
            source_voltage_v,
            terminal_voltage_v,
            resistance_ohm,
            capacitance_f,
            previous_voltage_v,
            time_step_s,
            limit,
            if current_limit_a.is_some() { 1.0 } else { 0.0 },
        ];
        if input.iter().any(|value| !value.is_finite())
            || resistance_ohm <= 0.0
            || capacitance_f < 0.0
            || limit < 0.0
        {
            return Err(TcadError::InvalidState(
                "Некорректные данные для GPU Mixed-Mode KCL".into(),
            ));
        }
        let output = [0.0f32; 2];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let input_buf = self.storage_buffer("tcad-mixed-mode-input", bytemuck_slice(&input));
        let output_buf = self.storage_buffer("tcad-mixed-mode-output", bytemuck_slice(&output));
        self.run_kernel(
            "tcad-mixed-mode-kcl",
            WG_TCAD_MIXED_MODE_KCL_F32,
            &[(0, &input_buf), (1, &output_buf)],
            1,
            1,
        );
        let bytes = self.read_buffer_bytes(&output_buf, 8);
        let values = [
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        ];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::Gpu(
                "GPU Mixed-Mode KCL вернул не конечный результат".into(),
            ));
        }
        Ok((values[0], values[1]))
    }

    pub(crate) fn tcad_apply_newton_update_gpu_f32(
        &self,
        state: &[f32],
        scales: &[f32],
        update: &[f32],
        equation_stride: usize,
        species_count: usize,
        physical_unknown_count: usize,
        damping: f32,
        temperature_floor_k: f32,
    ) -> Result<Vec<f32>, crate::tcad::TcadError> {
        use crate::tcad::TcadError;
        if state.is_empty()
            || scales.len() != state.len()
            || update.len() != state.len()
            || equation_stride == 0
            || physical_unknown_count % equation_stride != 0
            || physical_unknown_count > state.len()
            || !damping.is_finite()
            || damping <= 0.0
            || damping > 1.0
            || !temperature_floor_k.is_finite()
            || temperature_floor_k <= 0.0
            || state
                .iter()
                .chain(scales)
                .chain(update)
                .any(|value| !value.is_finite())
        {
            return Err(TcadError::InvalidState(
                "Некорректные параметры GPU Newton update".into(),
            ));
        }
        let n = state.len();
        let mut packed_state = Vec::with_capacity(n * 2);
        packed_state.extend_from_slice(state);
        packed_state.extend_from_slice(scales);
        let params = [
            n as u32,
            equation_stride as u32,
            species_count as u32,
            damping.to_bits(),
            temperature_floor_k.to_bits(),
            physical_unknown_count as u32,
        ];
        let mut output = vec![0.0f32; n];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let params_buf = self.storage_buffer("tcad-update-params", bytemuck_slice(&params));
        let state_buf =
            self.storage_buffer("tcad-update-state-scales", bytemuck_slice(&packed_state));
        let update_buf = self.storage_buffer("tcad-update-delta", bytemuck_slice(update));
        let output_buf = self.storage_buffer("tcad-update-output", bytemuck_slice(&output));
        self.run_kernel(
            "tcad-bounded-newton-state-update",
            WG_TCAD_NEWTON_UPDATE_F32,
            &[
                (0, &params_buf),
                (1, &state_buf),
                (2, &update_buf),
                (3, &output_buf),
            ],
            3,
            ((n + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&output_buf, n * 4);
        output = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if output.iter().any(|value| !value.is_finite()) {
            return Err(TcadError::Gpu(
                "GPU Newton update вернул не конечное состояние".into(),
            ));
        }
        Ok(output)
    }

    pub fn quantum_carrier_density_f64(
        &self,
        grid: &crate::quantum_poisson::PoissonStencilSystem,
        sheet_densities_m2: &[f64],
        wavefunctions: &[f64],
        hole_equilibrium_m3: &[f64],
        num_subbands: usize,
        ni_cm3: f64,
        nd_cm3: f64,
        na_cm3: f64,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let total = grid.total_nodes();
        let expected_bands = grid.nx * grid.ny * num_subbands;
        if !self.info.supports_f64
            || total == 0
            || hole_equilibrium_m3.len() != total
            || sheet_densities_m2.len() != expected_bands
            || wavefunctions.len() != expected_bands * grid.nz
        {
            return None;
        }

        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let params_u = [
            (grid.nx * grid.ny) as u32,
            grid.ny as u32,
            grid.nz as u32,
            num_subbands as u32,
        ];
        let params_f = [ni_cm3, nd_cm3, na_cm3];
        let params_u_buf =
            self.storage_buffer("quantum-carrier-params-u", bytemuck_slice(&params_u));
        let params_f_buf =
            self.storage_buffer("quantum-carrier-params-f", bytemuck_slice(&params_f));
        let sheet_densities_buf = self.storage_buffer(
            "quantum-carrier-sheet-densities",
            bytemuck_slice(if sheet_densities_m2.is_empty() {
                &[0.0]
            } else {
                sheet_densities_m2
            }),
        );
        let hole_equilibrium_buf = self.storage_buffer(
            "quantum-carrier-hole-equilibrium",
            bytemuck_slice(hole_equilibrium_m3),
        );
        let wavefunctions_buf = self.storage_buffer(
            "quantum-carrier-wavefunctions",
            bytemuck_slice(if wavefunctions.is_empty() {
                &[0.0]
            } else {
                wavefunctions
            }),
        );
        let out_buf = self.create_buffer(
            "quantum-carrier-out",
            &vec![0u8; total * 16],
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel(
            "quantum-carrier-density-f64",
            WG_QUANTUM_CARRIERS_F64,
            &[
                (0, &params_u_buf),
                (1, &params_f_buf),
                (2, &sheet_densities_buf),
                (3, &hole_equilibrium_buf),
                (4, &wavefunctions_buf),
                (5, &out_buf),
            ],
            5,
            ((total + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&out_buf, total * 16);
        let mut density = Vec::with_capacity(total);
        let mut charge = Vec::with_capacity(total);
        for pair in bytes.chunks_exact(16) {
            density.push(f64::from_le_bytes([
                pair[0], pair[1], pair[2], pair[3], pair[4], pair[5], pair[6], pair[7],
            ]));
            charge.push(f64::from_le_bytes([
                pair[8], pair[9], pair[10], pair[11], pair[12], pair[13], pair[14], pair[15],
            ]));
        }
        Some((density, charge))
    }

    pub fn level_set_weno5_f32(
        &self,
        dimensions: [usize; 3],
        spacing_m: [f64; 3],
        time_step_s: f64,
        signed_distance_m: &[f64],
        normal_velocity_m_s: &[f64],
    ) -> Result<Vec<f64>, String> {
        let total = dimensions
            .iter()
            .try_fold(1usize, |count, size| count.checked_mul(*size))
            .ok_or_else(|| "Размер level set превышает предел GPU".to_string())?;
        if dimensions.iter().any(|size| *size < 2)
            || dimensions.iter().any(|size| *size > u32::MAX as usize)
            || total > u32::MAX as usize
            || total != signed_distance_m.len()
            || total != normal_velocity_m_s.len()
            || spacing_m
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || !time_step_s.is_finite()
            || time_step_s <= 0.0
            || signed_distance_m
                .iter()
                .chain(normal_velocity_m_s)
                .any(|value| !value.is_finite() || value.abs() > f32::MAX as f64)
        {
            return Err("Некорректные данные GPU WENO5 level set".into());
        }
        let min_spacing = spacing_m.iter().copied().fold(f64::INFINITY, f64::min);
        let max_velocity = normal_velocity_m_s
            .iter()
            .fold(0.0f64, |maximum, value| maximum.max(value.abs()));
        if max_velocity * time_step_s > 0.45 * min_spacing {
            return Err("Нарушено CFL-ограничение GPU WENO5".into());
        }
        let max_buffer_bytes = self.device.limits().max_storage_buffer_binding_size as usize;
        if total
            .checked_mul(std::mem::size_of::<f32>())
            .is_none_or(|bytes| bytes > max_buffer_bytes)
        {
            return Err("Сетка level set превышает лимит GPU storage buffer".into());
        }

        let phi: Vec<f32> = signed_distance_m
            .iter()
            .map(|value| *value as f32)
            .collect();
        let velocity: Vec<f32> = normal_velocity_m_s
            .iter()
            .map(|value| *value as f32)
            .collect();
        let dimensions_u32 = dimensions.map(|size| size as u32);
        let phi_scale = signed_distance_m
            .iter()
            .fold(0.0f64, |scale, value| scale.max(value.abs()))
            .max(f32::MIN_POSITIVE as f64) as f32;
        let spacing_dt = [
            spacing_m[0] as f32,
            spacing_m[1] as f32,
            spacing_m[2] as f32,
            time_step_s as f32,
            phi_scale,
        ];
        if spacing_dt
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("Шаг сетки или времени не представим в f32 GPU".into());
        }
        let mut output = vec![0.0f32; total];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let phi_buffer = self.storage_buffer("process-level-set-phi", bytemuck_slice(&phi));
        let velocity_buffer =
            self.storage_buffer("process-level-set-velocity", bytemuck_slice(&velocity));
        let dimensions_buffer = self.storage_buffer(
            "process-level-set-dimensions",
            bytemuck_slice(&dimensions_u32),
        );
        let spacing_buffer =
            self.storage_buffer("process-level-set-spacing-dt", bytemuck_slice(&spacing_dt));
        let output_buffer =
            self.storage_buffer("process-level-set-output", bytemuck_slice(&output));
        self.run_kernel(
            "process-level-set-weno5-f32",
            WG_PROCESS_LEVEL_SET_WENO5,
            &[
                (0, &phi_buffer),
                (1, &velocity_buffer),
                (2, &dimensions_buffer),
                (3, &spacing_buffer),
                (4, &output_buffer),
            ],
            4,
            ((total + 63) / 64) as u32,
        );
        let bytes = self.read_buffer_bytes(&output_buffer, total * 4);
        output = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if output.iter().any(|value| !value.is_finite()) {
            return Err("GPU WENO5 вернул не конечное поле level set".into());
        }
        Ok(output.into_iter().map(f64::from).collect())
    }

    pub fn reinitialize_level_set_eikonal_f32(
        &self,
        dimensions: [usize; 3],
        spacing_m: [f64; 3],
        signed_distance_m: &[f64],
    ) -> Result<Vec<f64>, String> {
        let total = dimensions
            .iter()
            .try_fold(1usize, |count, size| count.checked_mul(*size))
            .ok_or_else(|| "Размер level set превышает предел GPU".to_string())?;
        if dimensions
            .iter()
            .any(|size| *size < 2 || *size > u32::MAX as usize)
            || total > u32::MAX as usize
            || total != signed_distance_m.len()
            || spacing_m
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || signed_distance_m
                .iter()
                .any(|value| !value.is_finite() || value.abs() > f32::MAX as f64)
        {
            return Err("Некорректные данные GPU Eikonal reinitialization".into());
        }
        let max_buffer_bytes = self.device.limits().max_storage_buffer_binding_size as usize;
        if total
            .checked_mul(std::mem::size_of::<f32>())
            .is_none_or(|bytes| bytes > max_buffer_bytes)
        {
            return Err("Сетка level set превышает лимит GPU storage buffer".into());
        }
        let mut has_interface = signed_distance_m.iter().any(|value| *value == 0.0);
        for x in 0..dimensions[0] {
            for y in 0..dimensions[1] {
                for z in 0..dimensions[2] {
                    let index = (x * dimensions[1] + y) * dimensions[2] + z;
                    let coordinate = [x, y, z];
                    for axis in 0..3 {
                        if coordinate[axis] + 1 >= dimensions[axis] {
                            continue;
                        }
                        let mut neighbour = coordinate;
                        neighbour[axis] += 1;
                        let adjacent = (neighbour[0] * dimensions[1] + neighbour[1])
                            * dimensions[2]
                            + neighbour[2];
                        if signed_distance_m[index].is_sign_negative()
                            != signed_distance_m[adjacent].is_sign_negative()
                        {
                            has_interface = true;
                        }
                    }
                }
            }
        }
        if !has_interface {
            return Err("Level set не содержит пересечения с нулевым уровнем".into());
        }

        let phi: Vec<f32> = signed_distance_m
            .iter()
            .map(|value| *value as f32)
            .collect();
        let dims = dimensions.map(|size| size as u32);
        let spacing = spacing_m.map(|value| value as f32);
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err("Шаг сетки не представим в f32 GPU".into());
        }
        let iterations = dimensions.iter().sum::<usize>() + 2;
        let workgroups = ((total + 63) / 64) as u32;
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let phi_buffer = self.storage_buffer("process-eikonal-phi", bytemuck_slice(&phi));
        let dims_buffer = self.storage_buffer("process-eikonal-dimensions", bytemuck_slice(&dims));
        let spacing_buffer =
            self.storage_buffer("process-eikonal-spacing", bytemuck_slice(&spacing));
        let buffer_bytes = vec![0u8; total * std::mem::size_of::<f32>()];
        let seed_buffer = self.create_buffer(
            "process-eikonal-seeds",
            &buffer_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let scratch_buffer = self.create_buffer(
            "process-eikonal-scratch",
            &buffer_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel(
            "process-level-set-interface-seeds",
            WG_PROCESS_LEVEL_SET_SEEDS,
            &[
                (0, &phi_buffer),
                (1, &dims_buffer),
                (2, &spacing_buffer),
                (3, &seed_buffer),
            ],
            3,
            workgroups,
        );

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("process-level-set-eikonal"),
                source: wgpu::ShaderSource::Wgsl(WG_PROCESS_LEVEL_SET_EIKONAL.into()),
            });
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("process-level-set-eikonal-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("process-level-set-eikonal-pipeline-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("process-level-set-eikonal-pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: "main",
            });
        let make_group = |label: &'static str, source: &wgpu::Buffer, target: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dims_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: spacing_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: target.as_entire_binding(),
                    },
                ],
            })
        };
        let forward_group = make_group("process-eikonal-forward", &seed_buffer, &scratch_buffer);
        let reverse_group = make_group("process-eikonal-reverse", &scratch_buffer, &seed_buffer);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("process-level-set-eikonal-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("process-level-set-eikonal-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            for iteration in 0..iterations {
                pass.set_bind_group(
                    0,
                    if iteration % 2 == 0 {
                        &forward_group
                    } else {
                        &reverse_group
                    },
                    &[],
                );
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let distance_buffer = if iterations % 2 == 0 {
            &seed_buffer
        } else {
            &scratch_buffer
        };
        let signed_buffer = self.create_buffer(
            "process-eikonal-signed-output",
            &buffer_bytes,
            wgpu::BufferUsages::STORAGE,
        );
        self.run_kernel(
            "process-level-set-restore-sign",
            WG_PROCESS_LEVEL_SET_SIGN,
            &[(0, &phi_buffer), (1, distance_buffer), (2, &signed_buffer)],
            2,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&signed_buffer, total * 4);
        let output: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if output.iter().any(|value| !value.is_finite()) {
            return Err("GPU Eikonal solver вернул не конечное поле".into());
        }
        Ok(output.into_iter().map(f64::from).collect())
    }

    pub fn bca_histories_f32(
        &self,
        parameters: [f32; 16],
        seed: u64,
        histories: usize,
        depth_bins: usize,
        max_collisions_per_ion: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, [u32; 4]), String> {
        if histories == 0
            || histories > u32::MAX as usize
            || depth_bins == 0
            || depth_bins > u32::MAX as usize
            || max_collisions_per_ion == 0
            || max_collisions_per_ion > u32::MAX as usize
            || parameters.iter().any(|value| !value.is_finite())
            || [
                parameters[4],
                parameters[5],
                parameters[6],
                parameters[7],
                parameters[10],
                parameters[11],
                parameters[12],
                parameters[13],
            ]
            .iter()
            .any(|value| *value <= 0.0)
        {
            return Err("Некорректные GPU BCA параметры".into());
        }
        let output_size = depth_bins
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "BCA depth bins exceed GPU buffer limits".to_string())?;
        if output_size > self.device.limits().max_storage_buffer_binding_size as usize {
            return Err("BCA histogram exceeds GPU storage buffer limit".into());
        }
        let uniform = [
            seed as u32,
            histories as u32,
            depth_bins as u32,
            max_collisions_per_ion as u32,
        ];
        let mut zero_histogram = vec![0u32; depth_bins];
        let mut zero_counts = [0u32; 4];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let params_f = self.storage_buffer("process-bca-parameters", bytemuck_slice(&parameters));
        let params_u = self.storage_buffer("process-bca-uniform", bytemuck_slice(&uniform));
        let implanted =
            self.storage_buffer("process-bca-implanted", bytemuck_slice(&zero_histogram));
        let displacements =
            self.storage_buffer("process-bca-displacements", bytemuck_slice(&zero_histogram));
        let counts = self.storage_buffer("process-bca-counts", bytemuck_slice(&zero_counts));
        self.run_kernel_multi(
            "process-bca-histories-f32",
            WG_PROCESS_BCA_HISTORIES,
            &[
                (0, &params_f),
                (1, &params_u),
                (2, &implanted),
                (3, &displacements),
                (4, &counts),
            ],
            &[2, 3, 4],
            ((histories + 63) / 64) as u32,
        );
        let decode_u32 = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>()
        };
        zero_histogram = decode_u32(&self.read_buffer_bytes(&implanted, output_size));
        let displacement_counts = decode_u32(&self.read_buffer_bytes(&displacements, output_size));
        zero_counts.copy_from_slice(&decode_u32(&self.read_buffer_bytes(&counts, 16)));
        Ok((zero_histogram, displacement_counts, zero_counts))
    }

    pub fn diffuse_implicit_f32(
        &self,
        concentration: &[f64],
        diffusivity_m2_s: &[f64],
        dx_m: f64,
        time_step_s: f64,
    ) -> Result<Vec<f64>, String> {
        let cells = concentration.len();
        if cells < 2
            || cells != diffusivity_m2_s.len()
            || cells > u32::MAX as usize
            || !dx_m.is_finite()
            || dx_m <= 0.0
            || !time_step_s.is_finite()
            || time_step_s < 0.0
            || concentration
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0 || *value > f32::MAX as f64)
            || diffusivity_m2_s
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0 || *value > f32::MAX as f64)
        {
            return Err("Некорректные данные GPU-диффузии".into());
        }
        if time_step_s == 0.0
            || diffusivity_m2_s.iter().all(|diffusivity| *diffusivity == 0.0)
        {
            return Ok(concentration.to_vec());
        }
        let coefficient_bytes = cells
            .checked_mul(std::mem::size_of::<[f32; 4]>())
            .ok_or_else(|| "Anneal tridiagonal system exceeds GPU limits".to_string())?;
        if coefficient_bytes > self.device.limits().max_storage_buffer_binding_size as usize {
            return Err("Anneal system exceeds GPU storage buffer limit".into());
        }
        let rhs: Vec<f32> = concentration.iter().map(|value| *value as f32).collect();
        let diffusivity: Vec<f32> = diffusivity_m2_s
            .iter()
            .map(|value| *value as f32)
            .collect();
        let params = [dx_m as f32, time_step_s as f32];
        if params.iter().any(|value| !value.is_finite() || *value <= 0.0) {
            return Err("Шаг anneal не представим в f32 GPU".into());
        }
        let zero_coefficients = vec![[0.0f32; 4]; cells];
        let mut output = vec![0.0f32; cells];
        let workgroups = ((cells + 63) / 64) as u32;
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let concentration_buffer = self.storage_buffer("anneal-concentration", bytemuck_slice(&rhs));
        let diffusivity_buffer =
            self.storage_buffer("anneal-diffusivity", bytemuck_slice(&diffusivity));
        let params_f = self.storage_buffer("anneal-parameters", bytemuck_slice(&params));
        let coefficient_a = self.storage_buffer(
            "anneal-pcr-a",
            bytemuck_slice(&zero_coefficients),
        );
        let coefficient_b = self.storage_buffer(
            "anneal-pcr-b",
            bytemuck_slice(&zero_coefficients),
        );
        self.run_kernel(
            "anneal-build-tridiagonal",
            WG_PROCESS_ANNEAL_INIT,
            &[
                (0, &concentration_buffer),
                (1, &diffusivity_buffer),
                (2, &params_f),
                (3, &coefficient_a),
            ],
            3,
            workgroups,
        );

        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("anneal-pcr-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("anneal-pcr"),
            source: wgpu::ShaderSource::Wgsl(WG_PROCESS_ANNEAL_PCR.into()),
        });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("anneal-pcr-pipeline-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("anneal-pcr-pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: "main",
            });
        let mut stage_strides = Vec::new();
        let mut stride = 1usize;
        while stride < cells {
            stage_strides.push(stride as u32);
            stride = stride
                .checked_mul(2)
                .ok_or_else(|| "Anneal PCR stride overflow".to_string())?;
        }
        let stage_parameters: Vec<wgpu::Buffer> = stage_strides
            .iter()
            .map(|stride| {
                self.storage_buffer(
                    "anneal-pcr-stage",
                    bytemuck_slice(&[cells as u32, *stride]),
                )
            })
            .collect();
        let make_group = |label: &'static str,
                          source: &wgpu::Buffer,
                          target: &wgpu::Buffer,
                          stage: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: stage.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: target.as_entire_binding(),
                    },
                ],
            })
        };
        let forward_groups: Vec<wgpu::BindGroup> = stage_parameters
            .iter()
            .map(|stage| make_group("anneal-pcr-forward", &coefficient_a, &coefficient_b, stage))
            .collect();
        let reverse_groups: Vec<wgpu::BindGroup> = stage_parameters
            .iter()
            .map(|stage| make_group("anneal-pcr-reverse", &coefficient_b, &coefficient_a, stage))
            .collect();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("anneal-pcr-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("anneal-pcr-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            for stage in 0..stage_strides.len() {
                pass.set_bind_group(
                    0,
                    if stage % 2 == 0 {
                        &forward_groups[stage]
                    } else {
                        &reverse_groups[stage]
                    },
                    &[],
                );
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let final_coefficients = if stage_strides.len() % 2 == 0 {
            &coefficient_a
        } else {
            &coefficient_b
        };
        let output_buffer =
            self.create_buffer("anneal-solution", bytemuck_slice(&output), wgpu::BufferUsages::STORAGE);
        self.run_kernel(
            "anneal-extract-solution",
            WG_PROCESS_ANNEAL_FINISH,
            &[(0, final_coefficients), (1, &output_buffer)],
            1,
            workgroups,
        );
        let bytes = self.read_buffer_bytes(&output_buffer, cells * 4);
        output = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if output.iter().any(|value| !value.is_finite() || *value < -1e-5) {
            return Err("GPU PCR diffusion returned invalid concentration".into());
        }
        Ok(output
            .into_iter()
            .map(|value| f64::from(value.max(0.0)))
            .collect())
    }

    /// Стационарное уравнение теплопроводности: взвешенный Jacobi на GPU.
    ///
    /// `q` — объёмное тепловыделение [Вт/м³] на узел регулярной сетки
    /// (x-мажорная индексация `(x*ny + y)*nz + z`). Границы: Дирихле
    /// `t_amb` на нижней плоскости подложки (z = nz-1), адиабатические
    /// (Neumann) на остальных. Возвращает температуру [К] и число итераций.
    pub fn heat_jacobi_f32(
        &self,
        q: &[f32],
        dims: [usize; 3],
        alpha: [f32; 3],
        t_ambient_k: f32,
        iterations: usize,
    ) -> Result<Vec<f32>, String> {
        let [nx, ny, nz] = dims;
        if nx < 2 || ny < 2 || nz < 2 {
            return Err("Сетка теплового Jacobi требует >= 2 узлов по каждой оси".into());
        }
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "Переполнение размеров сетки".to_string())?;
        if total != q.len() {
            return Err(format!("Размер q ({}) не совпадает с сеткой ({total})", q.len()));
        }
        let s = 2.0 * (alpha[0] + alpha[1] + alpha[2]);
        if !s.is_finite() || s <= 0.0 {
            return Err("Некорректные коэффициенты теплопроводности".into());
        }
        let prm_u: Vec<u32> = vec![nx as u32, ny as u32, nz as u32];
        let prm_f: Vec<f32> = vec![alpha[0], alpha[1], alpha[2], s, t_ambient_k];
        let workgroups = ((total + 63) / 64) as u32;
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let q_buffer = self.storage_buffer("heat-jacobi-q", bytemuck_slice(q));
        let prm_u_buffer =
            self.storage_buffer("heat-jacobi-prm-u", bytemuck_slice(&prm_u));
        let prm_f_buffer =
            self.storage_buffer("heat-jacobi-prm-f", bytemuck_slice(&prm_f));
        let zero = vec![0u8; total * 4];
        // Начальное приближение: T_amb во всех узлах.
        let init: Vec<u8> = t_ambient_k
            .to_le_bytes()
            .iter()
            .copied()
            .cycle()
            .take(total * 4)
            .collect();
        let buffer_a = self.create_buffer(
            "heat-jacobi-a",
            &init,
            wgpu::BufferUsages::STORAGE,
        );
        let buffer_b = self.create_buffer(
            "heat-jacobi-b",
            &zero,
            wgpu::BufferUsages::STORAGE,
        );

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("heat-jacobi"),
                source: wgpu::ShaderSource::Wgsl(WG_HEAT_JACOBI_F32.into()),
            });
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("heat-jacobi-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("heat-jacobi-pipeline-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("heat-jacobi-pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: "main",
            });
        let make_group = |label: &'static str, source: &wgpu::Buffer, target: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: target.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: q_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: prm_u_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: prm_f_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        let forward_group = make_group("heat-jacobi-forward", &buffer_a, &buffer_b);
        let reverse_group = make_group("heat-jacobi-reverse", &buffer_b, &buffer_a);
        let iterations = iterations.max(1);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("heat-jacobi-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("heat-jacobi-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            for iteration in 0..iterations {
                pass.set_bind_group(
                    0,
                    if iteration % 2 == 0 {
                        &forward_group
                    } else {
                        &reverse_group
                    },
                    &[],
                );
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let final_buffer = if iterations % 2 == 0 {
            &buffer_a
        } else {
            &buffer_b
        };
        let bytes = self.read_buffer_bytes(final_buffer, total * 4);
        let out: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if out.iter().any(|value| !value.is_finite()) {
            return Err("GPU heat Jacobi вернул не конечное поле".into());
        }
        let _ = prm_u_buffer;
        let _ = prm_f_buffer;
        let _ = q_buffer;
        Ok(out)
    }

    /// Трассировка лучей непрерывного скалярного поля (прямая и обратная).
    ///
    /// `volume` — регулярная сетка значениями [value_min, value_max],
    /// `dims` — её размеры (x-мajor), `sources` — точки-источники в
    /// нормализованных координатах [0,1]³ с весом. Возвращает RGBA8.
    pub fn field_raytrace_f32(
        &self,
        volume: &[f32],
        dims: [u32; 3],
        params: &crate::field_render::RayTraceParams,
        sources: &[[f32; 4]],
    ) -> Result<Vec<u8>, String> {
        let total = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|v| v.checked_mul(dims[2] as usize))
            .ok_or_else(|| "Переполнение размеров объёма".to_string())?;
        if total != volume.len() || total == 0 {
            return Err(format!(
                "Размер объёма ({}) не совпадает с dims ({total})",
                volume.len()
            ));
        }
        let (width, height) = (params.width.max(1), params.height.max(1));
        let mode = match params.mode {
            crate::field_render::TraceMode::Backward => 0u32,
            crate::field_render::TraceMode::Forward => 1u32,
        };
        let (right, up, fwd) = params.camera_basis();
        let (bmin, bmax) = (
            [0.0f32; 3],
            [
                (dims[0].max(2) - 1) as f32,
                (dims[1].max(2) - 1) as f32,
                (dims[2].max(2) - 1) as f32,
            ],
        );
        let mut prm_f: Vec<f32> = Vec::with_capacity(24);
        prm_f.extend_from_slice(&params.cam_pos);
        prm_f.extend_from_slice(&right);
        prm_f.extend_from_slice(&up);
        prm_f.extend_from_slice(&fwd);
        prm_f.push(params.fov_scale());
        prm_f.push(params.value_min);
        prm_f.push(params.value_max);
        prm_f.push(params.exposure);
        prm_f.extend_from_slice(&bmin);
        prm_f.extend_from_slice(&bmax);
        prm_f.push(params.absorption);
        prm_f.push(1.0f32 / params.steps.max(8) as f32);
        let prm_u: Vec<u32> = vec![
            dims[0],
            dims[1],
            dims[2],
            width as u32,
            height as u32,
            params.steps.max(8),
            mode,
            sources.len().max(1) as u32,
        ];
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let volume_buffer = self.storage_buffer("raytrace-volume", bytemuck_slice(volume));
        let prm_u_buffer = self.storage_buffer("raytrace-prm-u", bytemuck_slice(&prm_u));
        let prm_f_buffer = self.storage_buffer("raytrace-prm-f", bytemuck_slice(&prm_f));
        let out_bytes = width * height * 4;
        let out_buffer = self.create_buffer(
            "raytrace-out",
            &vec![0u8; out_bytes],
            wgpu::BufferUsages::STORAGE,
        );

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("field-raytrace"),
                source: wgpu::ShaderSource::Wgsl(WG_FIELD_RAYTRACE_F32.into()),
            });
        let make_layout = |label: &str,
                           entries: &[wgpu::BindGroupLayoutEntry]|
         -> wgpu::BindGroupLayout {
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                })
        };
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            binding,
            count: None,
        };
        let layout0 = make_layout(
            "raytrace-layout0",
            &[storage(0, true), storage(1, false), storage(2, true), storage(3, true)],
        );
        let group0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raytrace-group0"),
            layout: &layout0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: volume_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: prm_u_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: prm_f_buffer.as_entire_binding(),
                },
            ],
        });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raytrace-pipeline-layout"),
                bind_group_layouts: &[&layout0],
                push_constant_ranges: &[],
            });
        let is_forward = mode == 1;
        let backward_pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raytrace-backward-pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: "main_backward",
            });
        // Ресурсы прямой трассировки должны жить дольше compute pass.
        let (forward_pipeline, tonemap_pipeline, group1) = if is_forward {
            let layout1 = make_layout(
                "raytrace-layout1",
                &[storage(0, true), storage(1, false)],
            );
            let pipeline_layout_fwd = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raytrace-forward-pipeline-layout"),
                    bind_group_layouts: &[&layout0, &layout1],
                    push_constant_ranges: &[],
                });
            let sources_flat: Vec<f32> = sources
                .iter()
                .flat_map(|s| s.iter().copied())
                .collect::<Vec<f32>>();
            let sources_buffer =
                self.storage_buffer("raytrace-sources", bytemuck_slice(&sources_flat));
            let accum_buffer = self.create_buffer(
                "raytrace-accum",
                &vec![0u8; width * height * 4],
                wgpu::BufferUsages::STORAGE,
            );
            let group1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raytrace-group1"),
                layout: &layout1,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: sources_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: accum_buffer.as_entire_binding(),
                    },
                ],
            });
            let forward_pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raytrace-forward-pipeline"),
                    layout: Some(&pipeline_layout_fwd),
                    module: &module,
                    entry_point: "main_forward",
                });
            let tonemap_pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raytrace-tonemap-pipeline"),
                    layout: Some(&pipeline_layout_fwd),
                    module: &module,
                    entry_point: "main_tonemap",
                });
            (
                Some(forward_pipeline),
                Some(tonemap_pipeline),
                Some(group1),
            )
        } else {
            (None, None, None)
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("raytrace-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raytrace-pass"),
                timestamp_writes: None,
            });
            if let (Some(forward_pipeline), Some(tonemap_pipeline), Some(group1)) =
                (&forward_pipeline, &tonemap_pipeline, &group1)
            {
                // Прямая трассировка: сплэттинг источников, затем тонмаппинг.
                pass.set_pipeline(forward_pipeline);
                pass.set_bind_group(0, &group0, &[]);
                pass.set_bind_group(1, group1, &[]);
                pass.dispatch_workgroups(((sources.len().max(1) as u32) + 63) / 64, 1, 1);
                pass.set_pipeline(tonemap_pipeline);
                pass.set_bind_group(0, &group0, &[]);
                pass.dispatch_workgroups(((width * height) as u32 + 63) / 64, 1, 1);
            } else {
                pass.set_pipeline(&backward_pipeline);
                pass.set_bind_group(0, &group0, &[]);
                pass.dispatch_workgroups((width as u32 + 7) / 8, (height as u32 + 7) / 8, 1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let bytes = self.read_buffer_bytes(&out_buffer, out_bytes);
        Ok(bytes)
    }
}

fn estimate_vram_bytes(info: &wgpu::AdapterInfo, adapter: &wgpu::Adapter) -> u64 {
    // wgpu 0.19 не отдаёт объём VRAM напрямую; используем лимит буфера как оценку.
    let _ = info;
    adapter.limits().max_storage_buffer_binding_size as u64 * 4
}

fn bytemuck_slice<T>(slice: &[T]) -> &[u8] {
    // Безопасное представление POD-срезов без внешней зависимости bytemuck.
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn read_vec4_f32(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .chunks_exact(16)
        .map(|chunk| {
            std::array::from_fn(|index| {
                let offset = index * 4;
                f32::from_le_bytes([
                    chunk[offset],
                    chunk[offset + 1],
                    chunk[offset + 2],
                    chunk[offset + 3],
                ])
            })
        })
        .collect()
}

/// Реализация контракта `QuantumGpuAccelerator` на wgpu FP64-ядрах.
pub struct WgpuQuantumAccelerator {
    runtime: &'static GpuRuntime,
}

impl WgpuQuantumAccelerator {
    pub fn new() -> Option<Self> {
        GpuRuntime::global()
            .filter(|g| g.supports_f64())
            .map(|runtime| Self { runtime })
    }

    pub fn adapter_name(&self) -> &str {
        &self.runtime.info.name
    }
}

impl crate::quantum_poisson::QuantumGpuAccelerator for WgpuQuantumAccelerator {
    fn available_vram_bytes(&self) -> Option<usize> {
        Some(self.runtime.info.vram_bytes as usize)
    }

    fn empty_vram_cache(&self) {}

    fn solve_poisson_stencil_fp64(
        &self,
        grid: &crate::quantum_poisson::PoissonStencilSystem,
        rhs: &[f64],
        initial_psi: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(Vec<f64>, usize, f64), crate::quantum_poisson::QuantumSolverError> {
        let inv_dx2 = 1.0 / (grid.dx * grid.dx);
        let inv_dy2 = if grid.ny > 1 {
            1.0 / (grid.dy * grid.dy)
        } else {
            0.0
        };
        let inv_dz2 = 1.0 / (grid.dz * grid.dz);
        let desc = StencilDesc {
            nx: grid.nx,
            ny: grid.ny,
            nz: grid.nz,
            inv_dx2,
            inv_dy2,
            inv_dz2,
            robin_alpha: grid.robin_alpha,
            dz: grid.dz,
            eps_r: &grid.eps_r,
            dirichlet_mask: &grid.dirichlet_mask,
            dirichlet_values: &grid.dirichlet_values,
            robin_mask: &grid.robin_mask,
        };
        let runtime = self.runtime;
        crate::quantum_poisson::solve_poisson_cg_with_apply(
            grid,
            rhs,
            initial_psi,
            tol,
            max_iters,
            |x, out| {
                if let Some(values) = runtime.stencil_apply_f64(&desc, x) {
                    out.copy_from_slice(&values);
                } else {
                    grid.apply_stencil(x, out);
                }
            },
        )
    }

    fn compute_carrier_density_fp64(
        &self,
        grid: &crate::quantum_poisson::PoissonStencilSystem,
        sheet_densities_m2: &[f64],
        wavefunctions: &[f64],
        hole_equilibrium_m3: &[f64],
        num_subbands: usize,
        ni_cm3: f64,
        nd_cm3: f64,
        na_cm3: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), crate::quantum_poisson::QuantumSolverError> {
        self.runtime
            .quantum_carrier_density_f64(
                grid,
                sheet_densities_m2,
                wavefunctions,
                hole_equilibrium_m3,
                num_subbands,
                ni_cm3,
                nd_cm3,
                na_cm3,
            )
            .ok_or_else(|| {
                crate::quantum_poisson::QuantumSolverError::InvalidGridDimensions(
                    "GPU-ядро плотности Quantum-Poisson не смогло принять сетку".into(),
                )
            })
    }
}

/// Признак доступности GPU-вычислений (любой адаптер).
pub fn gpu_available() -> bool {
    GpuRuntime::global().is_some()
}

/// Признак доступности GPU FP64-ядер (FEM/Quantum-Poisson).
pub fn gpu_f64_available() -> bool {
    GpuRuntime::global()
        .map(|g| g.supports_f64())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_status_never_panics() {
        let status = GpuRuntime::status_json();
        assert!(status.get("available").is_some());
    }

    #[test]
    fn gpu_raytrace_renders_hot_volume() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let dims = [8u32, 8, 8];
        let total = (dims[0] * dims[1] * dims[2]) as usize;
        let volume: Vec<f32> = (0..total)
            .map(|i| {
                let z = (i % 8) as f32 / 7.0;
                z
            })
            .collect();
        let params = crate::field_render::RayTraceParams {
            width: 64,
            height: 48,
            ..Default::default()
        };
        let image = gpu
            .field_raytrace_f32(&volume, dims, &params, &[])
            .expect("backward raytrace");
        assert_eq!(image.len(), 64 * 48 * 4);
        assert!(image.chunks(4).any(|c| c[0] > 0 || c[1] > 0 || c[2] > 0));
    }

    #[test]
    fn gpu_weno5_advects_a_linear_level_set() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let dimensions = [5, 5, 5];
        let spacing = [1e-9, 1.5e-9, 2e-9];
        let phi = (0..dimensions[0])
            .flat_map(|x| {
                (0..dimensions[1]).flat_map(move |y| {
                    (0..dimensions[2]).map(move |z| {
                        x as f64 * spacing[0] + 2.0 * y as f64 * spacing[1]
                            - 3.0 * z as f64 * spacing[2]
                    })
                })
            })
            .collect::<Vec<_>>();
        let speed = 0.1;
        let dt = 1e-10;
        let velocity = vec![speed; phi.len()];
        let output = gpu
            .level_set_weno5_f32(dimensions, spacing, dt, &phi, &velocity)
            .unwrap();
        let center = (2 * dimensions[1] + 2) * dimensions[2] + 2;
        let expected_delta = -speed * dt * 14.0f64.sqrt();
        assert!(((output[center] - phi[center]) - expected_delta).abs() < 1e-15);
    }

    #[test]
    fn gpu_eikonal_reinitialization_recovers_a_planar_distance_field() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let dimensions = [7, 5, 5];
        let spacing = [1e-9; 3];
        let phi = (0..dimensions[0])
            .flat_map(|x| {
                (0..dimensions[1]).flat_map(move |_| {
                    (0..dimensions[2]).map(move |_| (x as f64 - 3.2) * spacing[0])
                })
            })
            .collect::<Vec<_>>();
        let distance = gpu
            .reinitialize_level_set_eikonal_f32(dimensions, spacing, &phi)
            .unwrap();
        let first = (0 * dimensions[1] + 2) * dimensions[2] + 2;
        let last = (6 * dimensions[1] + 2) * dimensions[2] + 2;
        assert!((distance[first] + 3.2e-9).abs() < 2e-15);
        assert!((distance[last] - 2.8e-9).abs() < 2e-15);
    }

    #[test]
    fn gpu_anneal_pcr_matches_two_cell_no_flux_solution() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let result = gpu
            .diffuse_implicit_f32(&[1.0, 0.0], &[1.0, 1.0], 1.0, 0.5)
            .unwrap();
        assert!((result[0] - 0.75).abs() < 1e-6);
        assert!((result[1] - 0.25).abs() < 1e-6);
        assert!((result.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn lattice_kernel_matches_cpu_formula_when_gpu_available() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let coords = vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]];
        let defects = vec![[0.5, 0.5, 0.5, 1.0]];
        let params = LatticeFieldParams {
            amplitude: 0.2,
            frequency: 3.0,
            defect_sigma: 0.4,
            temperature_k: 300.0,
        };
        let gpu_out = gpu.lattice_field_f32(&coords, &defects, &params);
        let cpu_out = crate::lattice::cpu_lattice_field(&coords, &defects, &params);
        assert_eq!(gpu_out.len(), cpu_out.len());
        for (g, c) in gpu_out.iter().zip(cpu_out.iter()) {
            for k in 0..4 {
                assert!((g[k] - c[k]).abs() < 1e-4, "gpu={:?} cpu={:?}", g, c);
            }
        }
    }

    #[test]
    fn applies_fp64_csr_matvec_and_stencil_like_cpu() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let row_ptr = vec![0usize, 2, 4];
        let col_idx = vec![0usize, 1, 0, 1];
        let values = vec![2.0f64, 1.0, 1.0, 3.0];
        let x = vec![1.0f64, 2.0];
        if let Some(y) = gpu.csr_matvec_f64(&row_ptr, &col_idx, &values, &x) {
            assert_eq!(y.len(), 2);
            assert!((y[0] - 4.0).abs() < 1e-12);
            assert!((y[1] - 7.0).abs() < 1e-12);
        }
        if let Some(accel) = WgpuQuantumAccelerator::new() {
            use crate::quantum_poisson::*;
            let params = QuantumDeviceParams::default();
            let cfg = QuantumPoissonConfig {
                mode: GridModeForTest::mode(),
                ..Default::default()
            };
            let grid = PoissonStencilSystem::build(&params, &cfg);
            let mut x = grid.dirichlet_values.clone();
            for (i, v) in x.iter_mut().enumerate() {
                if !grid.dirichlet_mask[i] {
                    *v = 0.01 * (i as f64 % 7.0);
                }
            }
            let mut cpu_out = vec![0.0; grid.total_nodes()];
            grid.apply_stencil(&x, &mut cpu_out);
            let desc = StencilDesc {
                nx: grid.nx,
                ny: grid.ny,
                nz: grid.nz,
                inv_dx2: 1.0 / (grid.dx * grid.dx),
                inv_dy2: if grid.ny > 1 {
                    1.0 / (grid.dy * grid.dy)
                } else {
                    0.0
                },
                inv_dz2: 1.0 / (grid.dz * grid.dz),
                robin_alpha: grid.robin_alpha,
                dz: grid.dz,
                eps_r: &grid.eps_r,
                dirichlet_mask: &grid.dirichlet_mask,
                dirichlet_values: &grid.dirichlet_values,
                robin_mask: &grid.robin_mask,
            };
            if let Some(gpu_out) = gpu.stencil_apply_f64(&desc, &x) {
                // Коэффициенты шаблона ~ eps/h² велики (1e18), поэтому результат получается
                // катастрофическим вычитанием; сверяем с допуском относительно масштаба слагаемых,
                // а не относительно самого результата.
                let x_scale = x.iter().fold(0.0_f64, |m, &v| m.max(v.abs())).max(1.0);
                for (i, (g, c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
                    let inv_scale = grid.eps_r[i]
                        * (1.0 / (grid.dx * grid.dx)
                            + if grid.ny > 1 {
                                1.0 / (grid.dy * grid.dy)
                            } else {
                                0.0
                            }
                            + 1.0 / (grid.dz * grid.dz));
                    let tol = 1e-12 * (inv_scale * x_scale * 4.0).max(1.0);
                    assert!(
                        (g - c).abs() <= tol,
                        "idx={i} gpu={g} cpu={c} tol={tol:.3e}"
                    );
                }
            }
            let rhs = grid.build_rhs(&vec![0.0; grid.total_nodes()]);
            let solution = accel
                .solve_poisson_stencil_fp64(&grid, &rhs, &x, 1e-8, 200)
                .expect("gpu stencil cg");
            // Невязка нормируется на ||rhs||: коэффициенты шаблона ~1e18,
            // поэтому абсолютный порог 1e-5 недостижим в принципе.
            let rhs_scale = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            assert!(
                solution.2 <= 1e-5 * rhs_scale,
                "относительная невязка GPU CG слишком велика: {:.3e}",
                solution.2 / rhs_scale
            );
            let (cpu_solution, _, cpu_res) = crate::quantum_poisson::solve_poisson_cg_with_apply(
                &grid,
                &rhs,
                &x,
                1e-8,
                200,
                |a, b| grid.apply_stencil(a, b),
            )
            .expect("cpu stencil cg");
            assert!(cpu_res <= 1e-5 * rhs_scale);
            let sol_scale = cpu_solution
                .iter()
                .fold(0.0_f64, |m, &v| m.max(v.abs()))
                .max(1.0);
            for (g, c) in solution.0.iter().zip(cpu_solution.iter()) {
                assert!((g - c).abs() <= 1e-6 * sol_scale, "gpu_sol={g} cpu_sol={c}");
            }
        }
    }

    #[test]
    fn quantum_carrier_density_kernel_matches_cpu_formula_when_gpu_available() {
        let Some(gpu) = GpuRuntime::global().filter(|gpu| gpu.supports_f64()) else {
            return;
        };
        use crate::quantum_poisson::PoissonStencilSystem;
        let grid = PoissonStencilSystem {
            nx: 2,
            ny: 1,
            nz: 3,
            dx: 1.0,
            dy: 1.0,
            dz: 1.0,
            eps_r: vec![11.7; 6],
            dirichlet_mask: vec![false; 6],
            dirichlet_values: vec![0.0; 6],
            robin_mask: vec![false; 6],
            robin_alpha: 0.0,
            v_gate_eff: 0.0,
        };
        let sheet_densities = [2.0e16, 2.5e16, 3.0e16, 3.5e16];
        let wavefunctions = [
            1.0e5, 2.0e5, 3.0e5, 1.5e5, 2.5e5, 3.5e5, 1.2e5, 2.2e5, 3.2e5, 1.8e5, 2.8e5, 3.8e5,
        ];
        let hole_equilibrium = [1.0e20; 6];
        let (density, charge) = gpu
            .quantum_carrier_density_f64(
                &grid,
                &sheet_densities,
                &wavefunctions,
                &hole_equilibrium,
                2,
                1.0e10,
                1.0e17,
                1.0e17,
            )
            .expect("GPU carrier density kernel");
        for id in 0..6 {
            let column = id / grid.nz;
            let mut n_m3 = 0.0;
            for band in 0..2 {
                let band_index = (column * 2 + band) * grid.nz + id % grid.nz;
                n_m3 += sheet_densities[column * 2 + band] * wavefunctions[band_index].powi(2);
            }
            n_m3 = n_m3.max(1.0);
            let expected_density = n_m3 * 1e-6;
            let ni_m3 = 1.0e16;
            let p_m3 = ((ni_m3 * ni_m3) / n_m3).min(hole_equilibrium[id]).max(1.0);
            let expected_charge = 1.602_176_634e-19 * (p_m3 - n_m3);
            assert!((density[id] - expected_density).abs() <= expected_density * 1e-12);
            assert!((charge[id] - expected_charge).abs() <= expected_charge.abs() * 1e-12);
        }
    }

    struct GridModeForTest;
    impl GridModeForTest {
        fn mode() -> crate::quantum_poisson::QuantumGridMode {
            crate::quantum_poisson::QuantumGridMode::Mode2D { nx: 8, nz: 6 }
        }
    }

    #[test]
    fn defect_density_grid_matches_cpu_when_gpu_available() {
        let Some(gpu) = GpuRuntime::global() else {
            return;
        };
        let defects = vec![[0.25f32, 0.75], [0.6, 0.4]];
        let strength = vec![1.0f32, 0.5];
        let gpu_grid = gpu.defect_density_grid_f32(&defects, &strength, 8, 6, 0.2);
        let cpu_grid = crate::defects::cpu_density_grid(&defects, &strength, 8, 6, 0.2);
        assert_eq!(gpu_grid.len(), cpu_grid.len());
        for (g, c) in gpu_grid.iter().zip(cpu_grid.iter()) {
            assert!((g - c).abs() < 1e-4);
        }
    }
}
