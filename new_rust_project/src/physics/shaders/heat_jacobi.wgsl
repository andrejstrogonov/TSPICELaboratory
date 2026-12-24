// Steady-state heat conduction: weighted Jacobi iteration on a regular grid.
// Indexing is x-major: idx = (x*ny + y)*nz + z (matches tspice FEM mesh).
// Dirichlet T = t_amb on the substrate bottom plane (z == nz-1);
// adiabatic (Neumann) elsewhere via clamped sampling.

@group(0) @binding(0) var<storage, read> t_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> prm_u: array<u32>;
@group(0) @binding(4) var<storage, read> prm_f: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = prm_u[0u];
    let ny = prm_u[1u];
    let nz = prm_u[2u];
    let n = nx * ny * nz;
    let g = gid.x;
    if (g >= n) {
        return;
    }
    let z = g % nz;
    let xy = g / nz;
    let y = xy % ny;
    let x = xy / ny;

    let t_amb = prm_f[4u];
    if (z == nz - 1u) {
        t_out[g] = t_amb;
        return;
    }

    let ax = prm_f[0u];
    let ay = prm_f[1u];
    let az = prm_f[2u];
    let s = prm_f[3u];

    let xp = (min(x + 1u, nx - 1u) * ny + y) * nz + z;
    let xm = ((max(x, 1u) - 1u) * ny + y) * nz + z;
    let yp = (x * ny + min(y + 1u, ny - 1u)) * nz + z;
    let ym = (x * ny + (max(y, 1u) - 1u)) * nz + z;
    let zp = (x * ny + y) * nz + min(z + 1u, nz - 1u);
    let zm = (x * ny + y) * nz + (max(z, 1u) - 1u);

    let sum = ax * (t_in[xp] + t_in[xm])
        + ay * (t_in[yp] + t_in[ym])
        + az * (t_in[zp] + t_in[zm]);
    t_out[g] = (sum + q[g]) / s;
}
