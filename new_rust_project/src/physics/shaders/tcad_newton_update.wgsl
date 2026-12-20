@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> state_and_scales: array<f32>;
@group(0) @binding(2) var<storage, read> update: array<f32>;
@group(0) @binding(3) var<storage, read_write> candidate: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let count = params[0];
    if (index >= count) {
        return;
    }
    let stride = params[1];
    let species_count = params[2];
    let damping = bitcast<f32>(params[3]);
    let temperature_floor = bitcast<f32>(params[4]);
    let physical_count = params[5];
    let equation = index % stride;
    let old_value = state_and_scales[index];
    let scale = state_and_scales[count + index];
    var value = old_value + damping * update[index] * scale;
    if (index >= physical_count) {
        candidate[index] = value;
        return;
    } else if (equation > 0u && equation <= species_count) {
        value = max(value, 1e-30);
    } else if (equation >= species_count + 1u && equation <= species_count + 3u) {
        value = max(value, temperature_floor);
    } else if (equation >= species_count + 4u) {
        value = clamp(value, 0.0, 1.0);
    }
    candidate[index] = value;
}
