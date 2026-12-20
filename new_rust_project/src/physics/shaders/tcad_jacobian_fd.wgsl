@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> base_and_epsilon: array<f32>;
@group(0) @binding(2) var<storage, read> perturbed_columns: array<f32>;
@group(0) @binding(3) var<storage, read_write> jacobian: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let entry = gid.x;
    let n = params[0];
    if (entry >= n * n) {
        return;
    }
    let row = entry / n;
    let column = entry % n;
    let perturbed = perturbed_columns[column * n + row];
    let epsilon = base_and_epsilon[n + column];
    jacobian[entry] = (perturbed - base_and_epsilon[row]) / epsilon;
}
