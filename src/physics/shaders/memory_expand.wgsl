@group(0) @binding(0) var<storage, read> profile_a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> profile_b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> params_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> volume_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> volume_b: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    let nx = params_u[0];
    let ny = params_u[1];
    let nz = params_u[2];
    let axis = params_u[3];
    if (id >= nx * ny * nz) {
        return;
    }
    let ix = id / (ny * nz);
    let iz = id % nz;
    let path_index = select(iz, ix, axis == 0u);
    let a = profile_a[path_index];
    let b = profile_b[path_index];
    volume_a[id] = vec4<f32>(a.x, abs(a.y), b.x * 1e-6, a.w);
    volume_b[id] = vec4<f32>(a.z, b.y, 0.0, 0.0);
}
