// Volume ray tracing for continuous scalar fields (TSPICE Laboratory).
// Two modes:
//   * backward — per-pixel camera rays, ray marching with
//     emission–absorption compositing (classic backward tracing);
//   * forward  — rays emitted at field sources, integrated along the flux
//     (-grad) and splatted onto the image plane, then tone-mapped.
// The volume is sampled with trilinear interpolation, so the field is a
// continuous function of coordinates, not a set of independent vectors.

@group(0) @binding(0) var<storage, read> volume: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> prm_u: array<u32>;
@group(0) @binding(3) var<storage, read> prm_f: array<f32>;
@group(1) @binding(0) var<storage, read> sources: array<f32>;
@group(1) @binding(1) var<storage, read_write> accum: array<atomic<u32>>;

fn dims_f() -> vec3<f32> {
    return vec3<f32>(f32(prm_u[0u]), f32(prm_u[1u]), f32(prm_u[2u]));
}

fn idx_of(x: u32, y: u32, z: u32) -> u32 {
    return (x * prm_u[1u] + y) * prm_u[2u] + z;
}

fn tap(x: u32, y: u32, z: u32) -> f32 {
    return volume[idx_of(x, y, z)];
}

fn sample_trilinear(u: f32, v: f32, w: f32) -> f32 {
    let df = dims_f();
    let last = df - vec3<f32>(1.0);
    let p = clamp(vec3<f32>(u, v, w) * df - vec3<f32>(0.5), vec3<f32>(0.0), last);
    let i0 = vec3<u32>(floor(p));
    let i1 = min(i0 + vec3<u32>(1u), vec3<u32>(last));
    let t = p - floor(p);
    let tx = t.x;
    let ty = t.y;
    let tz = t.z;
    let c00 = tap(i0.x, i0.y, i0.z) * (1.0 - tx) + tap(i1.x, i0.y, i0.z) * tx;
    let c01 = tap(i0.x, i0.y, i1.z) * (1.0 - tx) + tap(i1.x, i0.y, i1.z) * tx;
    let c10 = tap(i0.x, i1.y, i0.z) * (1.0 - tx) + tap(i1.x, i1.y, i0.z) * tx;
    let c11 = tap(i0.x, i1.y, i1.z) * (1.0 - tx) + tap(i1.x, i1.y, i1.z) * tx;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    return c0 * (1.0 - tz) + c1 * tz;
}

fn grad_at(uvw: vec3<f32>) -> vec3<f32> {
    let e = 0.01;
    let gx = sample_trilinear(uvw.x + e, uvw.y, uvw.z) - sample_trilinear(uvw.x - e, uvw.y, uvw.z);
    let gy = sample_trilinear(uvw.x, uvw.y + e, uvw.z) - sample_trilinear(uvw.x, uvw.y - e, uvw.z);
    let gz = sample_trilinear(uvw.x, uvw.y, uvw.z + e) - sample_trilinear(uvw.x, uvw.y, uvw.z - e);
    return vec3<f32>(gx, gy, gz) / (2.0 * e);
}

fn heat_color(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    var c: vec3<f32>;
    if (x < 0.25) {
        let k = x / 0.25;
        c = vec3<f32>(0.05 * k, 0.10 * k + 0.20 * k, 0.55 * k + 0.35);
    } else if (x < 0.5) {
        let k = (x - 0.25) / 0.25;
        c = vec3<f32>(0.05 + 0.55 * k, 0.30 + 0.55 * k, 0.90 - 0.55 * k);
    } else if (x < 0.75) {
        let k = (x - 0.5) / 0.25;
        c = vec3<f32>(0.60 + 0.40 * k, 0.85 + 0.15 * k, 0.35 - 0.30 * k);
    } else {
        let k = (x - 0.75) / 0.25;
        c = vec3<f32>(1.0, 1.0 - 0.25 * k, 0.05 - 0.05 * k);
    }
    return c;
}

fn pack_rgba(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 255.0));
    let g = u32(clamp(c.g, 0.0, 255.0));
    let b = u32(clamp(c.b, 0.0, 255.0));
    return (255u << 24) | (b << 16) | (g << 8) | r;
}

fn ray_aabb(origin: vec3<f32>, dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec3<f32> {
    var t0 = -1e30;
    var t1 = 1e30;
    var ok = true;
    for (var a = 0u; a < 3u; a = a + 1u) {
        let o = origin[a];
        let d = dir[a];
        if (abs(d) < 1e-9) {
            if (o < bmin[a] || o > bmax[a]) {
                ok = false;
            }
        } else {
            var ta = (bmin[a] - o) / d;
            var tb = (bmax[a] - o) / d;
            if (ta > tb) {
                let tmp = ta;
                ta = tb;
                tb = tmp;
            }
            t0 = max(t0, ta);
            t1 = min(t1, tb);
        }
    }
    let hit = select(0.0, 1.0, ok && (t1 >= t0));
    return vec3<f32>(max(t0, 0.0), t1, hit);
}

@compute @workgroup_size(8, 8)
fn main_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = prm_u[3u];
    let h = prm_u[4u];
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let u = (f32(gid.x) + 0.5) / f32(w) * 2.0 - 1.0;
    let vv = 1.0 - (f32(gid.y) + 0.5) / f32(h) * 2.0;
    let cam_pos = vec3<f32>(prm_f[0u], prm_f[1u], prm_f[2u]);
    let right = vec3<f32>(prm_f[3u], prm_f[4u], prm_f[5u]);
    let up = vec3<f32>(prm_f[6u], prm_f[7u], prm_f[8u]);
    let fwd = vec3<f32>(prm_f[9u], prm_f[10u], prm_f[11u]);
    let fov = prm_f[12u];
    let dir = normalize(fwd + right * (u * fov) + up * (vv * fov));
    let bmin = vec3<f32>(prm_f[16u], prm_f[17u], prm_f[18u]);
    let bmax = vec3<f32>(prm_f[19u], prm_f[20u], prm_f[21u]);
    let hitbox = ray_aabb(cam_pos, dir, bmin, bmax);
    var color = vec3<f32>(2.0, 3.0, 6.0);
    if (hitbox.z > 0.5) {
        let steps = prm_u[5u];
        let step = (hitbox.y - hitbox.x) / f32(steps);
        var tr = 1.0;
        var acc = vec3<f32>(0.0);
        var t = hitbox.x + 0.5 * step;
        let vmin = prm_f[13u];
        let vmax = prm_f[14u];
        let absorption = prm_f[22u];
        let span = bmax - bmin;
        for (var i = 0u; i < steps; i = i + 1u) {
            let p = cam_pos + dir * t;
            let uvw = (p - bmin) / span;
            let raw = sample_trilinear(uvw.x, uvw.y, uvw.z);
            let vn = clamp((raw - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0);
            let alpha = clamp(vn * absorption * step, 0.0, 1.0);
            acc = acc + tr * alpha * heat_color(vn) * 255.0;
            tr = tr * (1.0 - alpha);
            if (tr < 0.02) {
                break;
            }
            t = t + step;
        }
        color = acc * prm_f[15u];
    }
    out_rgba[gid.y * w + gid.x] = pack_rgba(color);
}

@compute @workgroup_size(64)
fn main_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_sources = prm_u[7u];
    if (gid.x >= n_sources) {
        return;
    }
    let s0 = gid.x * 4u;
    var p = vec3<f32>(sources[s0], sources[s0 + 1u], sources[s0 + 2u]);
    let strength = sources[s0 + 3u];
    let steps = prm_u[5u];
    let cam_pos = vec3<f32>(prm_f[0u], prm_f[1u], prm_f[2u]);
    let right = vec3<f32>(prm_f[3u], prm_f[4u], prm_f[5u]);
    let up = vec3<f32>(prm_f[6u], prm_f[7u], prm_f[8u]);
    let fwd = vec3<f32>(prm_f[9u], prm_f[10u], prm_f[11u]);
    let fov = prm_f[12u];
    let bmin = vec3<f32>(prm_f[16u], prm_f[17u], prm_f[18u]);
    let bmax = vec3<f32>(prm_f[19u], prm_f[20u], prm_f[21u]);
    let span = bmax - bmin;
    let h = prm_f[23u];
    let w = prm_u[3u];
    let hh = prm_u[4u];
    for (var i = 0u; i < steps; i = i + 1u) {
        let g = grad_at(p);
        let gn = length(g);
        if (gn < 1e-6) {
            break;
        }
        let d = -g / gn;
        p = p + d * h;
        if (any(p < vec3<f32>(-0.5)) || any(p > vec3<f32>(1.5))) {
            break;
        }
        let p_world = bmin + p * span;
        let rel = p_world - cam_pos;
        let z = dot(rel, fwd);
        if (z <= 1e-3) {
            break;
        }
        let x = dot(rel, right) / (z * fov);
        let y = dot(rel, up) / (z * fov);
        if (abs(x) > 1.0 || abs(y) > 1.0) {
            continue;
        }
        let px = u32(clamp((x + 1.0) * 0.5 * f32(w), 0.0, f32(w - 1u)));
        let py = u32(clamp((1.0 - y) * 0.5 * f32(hh), 0.0, f32(hh - 1u)));
        atomicAdd(&accum[py * w + px], u32(strength * 4096.0));
    }
}

@compute @workgroup_size(64)
fn main_tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = prm_u[3u];
    let h = prm_u[4u];
    let n = w * h;
    let i = gid.x;
    if (i >= n) {
        return;
    }
    let a = f32(atomicLoad(&accum[i])) / 4096.0;
    let t = clamp(sqrt(a) * prm_f[15u], 0.0, 1.0);
    out_rgba[i] = pack_rgba(heat_color(t) * 255.0);
}
