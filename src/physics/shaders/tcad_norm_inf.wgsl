@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    var norm = 0.0;
    for (var index = 0u; index < params[0]; index = index + 1u) {
        norm = max(norm, abs(values[index]));
    }
    output[0] = norm;
}
