@group(0) @binding(0) var<storage, read> params_u: array<u32>;
@group(0) @binding(1) var<storage, read> mesh_u: array<u32>;
@group(0) @binding(2) var<storage, read> data_f: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

const NO_CELL: u32 = 0xffffffffu;

fn relative_jump(a: f32, b: f32, floor: f32) -> f32 {
    return abs(a - b) / max(max(abs(a), abs(b)), floor);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell = gid.x;
    let cells = params_u[0];
    let species_count = params_u[1];
    let trap_count = params_u[2];
    let threshold = bitcast<f32>(params_u[3]);
    if (cell >= cells) {
        return;
    }

    var indicator = 0.0;
    let first_face = mesh_u[params_u[4] + cell];
    let last_face = mesh_u[params_u[4] + cell + 1u];
    for (var incidence = first_face; incidence < last_face; incidence = incidence + 1u) {
        let face_ref = bitcast<i32>(mesh_u[params_u[5] + incidence]);
        var face = u32(face_ref);
        if (face_ref < 0) {
            face = u32(-face_ref - 1);
        }
        let pair_offset = params_u[6] + face * 2u;
        var other = mesh_u[pair_offset + 1u];
        if (face_ref < 0) {
            other = mesh_u[pair_offset];
        }
        if (other != NO_CELL) {
            indicator = max(indicator, relative_jump(
                data_f[params_u[7] + cell],
                data_f[params_u[7] + other],
                1e-3
            ));
            for (var species = 0u; species < species_count; species = species + 1u) {
                let offset = params_u[8] + species * cells;
                indicator = max(indicator, relative_jump(
                    data_f[offset + cell],
                    data_f[offset + other],
                    1e10
                ));
            }
            for (var field = 0u; field < 3u; field = field + 1u) {
                let offset = params_u[9u + field];
                indicator = max(indicator, relative_jump(
                    data_f[offset + cell],
                    data_f[offset + other],
                    1.0
                ));
            }
            for (var trap = 0u; trap < trap_count; trap = trap + 1u) {
                let offset = params_u[12] + trap * cells;
                indicator = max(indicator, relative_jump(
                    data_f[offset + cell],
                    data_f[offset + other],
                    1e-2
                ));
            }
        }
    }

    let output_offset = cell * 2u;
    output[output_offset] = indicator;
    output[output_offset + 1u] = select(0.0, 1.0, indicator >= threshold);
}
