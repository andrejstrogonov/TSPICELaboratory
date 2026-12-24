// Continuous volume rendering (ray marching) of TCAD scalar fields.
// TSPICE Laboratory — replacement for the flat orthogonal-slices view.
//
//   * vs_main — bounding-box (device AABB) corner. The vertex buffer holds a
//     unit cube [0,1]³; world position = mix(aabb_min, aabb_max, corner), so
//     the mesh never needs regeneration when the device geometry changes.
//   * fs_main — camera ray vs AABB (t_near / t_far), optional clip against the
//     depth buffer of opaque geometry (e.g. device layer faces rendered in a
//     preceding pass), then ray marching (uniform 128..256 steps, hash-based
//     start jitter against banding):
//       - trilinear field sampling from a 3D texture (textureSampleLevel);
//       - normalization into [0,1] by uniform min_val/max_val;
//       - analytic Turbo colormap (Mikhailov polynomial fit);
//       - value + gradient-magnitude transfer function (background values are
//         nearly transparent, extrema and high-gradient shells are dense);
//       - front-to-back premultiplied compositing with early exit (alpha > 0.98);
//       - modes 1|2: isosurfaces at up to 8 levels — linear refinement of the
//         level crossing between successive samples, central-difference 3D
//         gradient as the surface normal, Blinn-Phong + Fresnel rim shading.
//
// The shader outputs PREMULTIPLIED alpha:
//   blend = { color: src = One, dst = OneMinusSrcAlpha,
//             alpha: src = One, dst = OneMinusSrcAlpha }.

struct Uniforms {
    // clip = view_proj * world (column-major matrices).
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,        // xyz = camera position (world)
    aabb_min: vec4<f32>,       // xyz = device AABB min (world)
    aabb_max: vec4<f32>,       // xyz = device AABB max (world)
    value_range: vec4<f32>,    // (min_val, max_val, opacity_scale, threshold)
    params: vec4<f32>,         // (mode, max_steps, iso_level_count, jitter_seed)
    grid_grad: vec4<f32>,      // (grad_scale, dims.x, dims.y, dims.z)
    viewport: vec4<f32>,       // (width_px, height_px, 0, 0)
    iso_levels: array<vec4<f32>, 2>, // up to 8 iso levels (row-major)
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var field_tex: texture_3d<f32>;
@group(0) @binding(2) var field_sampler: sampler;
// Depth buffer of opaque geometry (device layers pre-pass). A 1x1 texture
// filled with 1.0 disables the clip when no opaque pre-pass is bound.
@group(0) @binding(3) var scene_depth: texture_depth_2d;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_main(@location(0) corner: vec3<f32>) -> VsOut {
    let world = mix(u.aabb_min.xyz, u.aabb_max.xyz, corner);
    var vout: VsOut;
    vout.clip = u.view_proj * vec4<f32>(world, 1.0);
    vout.world = world;
    return vout;
}

// Ray vs AABB: returns (t_near, t_far); t_near > t_far means "miss".
fn ray_aabb(origin: vec3<f32>, dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    var t0 = -1.0e30;
    var t1 = 1.0e30;
    for (var a = 0u; a < 3u; a = a + 1u) {
        let d = dir[a];
        if (abs(d) < 1.0e-9) {
            if (origin[a] < bmin[a] || origin[a] > bmax[a]) {
                return vec2<f32>(1.0, 0.0);
            }
        } else {
            let ta = (bmin[a] - origin[a]) / d;
            let tb = (bmax[a] - origin[a]) / d;
            t0 = max(t0, min(ta, tb));
            t1 = min(t1, max(ta, tb));
        }
    }
    return vec2<f32>(max(t0, 0.0), t1);
}

// Trilinear field sample in normalized volume space [0,1]³.
fn sample_field(uvw: vec3<f32>) -> f32 {
    return textureSampleLevel(field_tex, field_sampler, clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
}

// Central-difference gradient in raw field units, per axis of grid spacing.
fn field_gradient(uvw: vec3<f32>, texel: vec3<f32>) -> vec3<f32> {
    let gx = sample_field(uvw + vec3<f32>(texel.x, 0.0, 0.0))
           - sample_field(uvw - vec3<f32>(texel.x, 0.0, 0.0));
    let gy = sample_field(uvw + vec3<f32>(0.0, texel.y, 0.0))
           - sample_field(uvw - vec3<f32>(0.0, texel.y, 0.0));
    let gz = sample_field(uvw + vec3<f32>(0.0, 0.0, texel.z))
           - sample_field(uvw - vec3<f32>(0.0, 0.0, texel.z));
    return vec3<f32>(gx, gy, gz) * 0.5;
}

// Analytic Turbo colormap (5th-order polynomial fit of Google's Turbo).
fn turbo(x: f32) -> vec3<f32> {
    let v = clamp(x, 0.0, 1.0);
    let r = 0.13572138 + v * (4.61539260 + v * (-42.66032258
        + v * (132.13108234 + v * (-152.94239396 + v * 59.28637943))));
    let g = 0.09140261 + v * (2.19418839 + v * (4.84296658
        + v * (-14.18503333 + v * (4.27729857 + v * 2.82956604))));
    let b = 0.10667330 + v * (12.64194608 + v * (-60.58204836
        + v * (110.36276771 + v * (-89.90310912 + v * 27.34824973))));
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Emission extinction (per unit world length) of the transfer function:
// background values are almost transparent, extrema and high-gradient
// regions are dense and bright.
fn transfer_extinction(vn: f32, edge: f32) -> f32 {
    let background = 0.04 * smoothstep(0.0, 0.10, vn);
    let body = 0.42 * pow(vn, 2.0);
    return (background + body) * (1.0 + 2.5 * edge);
}

// Blinn-Phong + Fresnel rim lighting for an isosurface point.
fn shade_isosurface(base: vec3<f32>, n_in: vec3<f32>, view: vec3<f32>, light: vec3<f32>) -> vec3<f32> {
    let n = normalize(n_in);
    let v = normalize(view);
    let l = normalize(light);
    let h = normalize(l + v);
    let diff = max(dot(n, l), 0.0);
    let spec = pow(max(dot(n, h), 0.0), 40.0);
    let fres = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    return base * (0.18 + 0.82 * diff) + vec3<f32>(1.0) * spec * 0.55 + base * fres * 0.6;
}

fn hash12(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p = p + dot(p, p.yzx + vec3<f32>(33.33));
    return fract((p.x + p.y) * p.z);
}

// Ray marching (t_far > t_near guaranteed by the caller). Returns
// premultiplied color of the volume along the ray segment.
fn march_volume(t_near: f32, t_far: f32, frag: vec2<f32>, dir: vec3<f32>) -> vec4<f32> {
    if (t_near >= t_far) {
        return vec4<f32>(0.0);
    }

    let cam = u.cam_pos.xyz;
    let bmin = u.aabb_min.xyz;
    let bmax = u.aabb_max.xyz;
    let span = bmax - bmin;

    let mode = u32(u.params.x + 0.5);
    let steps = u32(clamp(u.params.y, 32.0, 512.0));
    let iso_count = u32(clamp(u.params.z, 0.0, 8.0));
    let jitter_seed = u.params.w;
    let vmin = u.value_range.x;
    let inv_range = 1.0 / max(u.value_range.y - vmin, 1.0e-12);
    let opacity_scale = max(u.value_range.z, 1.0e-3);
    let threshold = u.value_range.w;
    let grad_scale = max(u.grid_grad.x, 1.0e-6);
    let dims = vec3<f32>(u.grid_grad.y, u.grid_grad.z, u.grid_grad.w);
    let texel = 1.0 / max(dims, vec3<f32>(1.0));

    let step_len = (t_far - t_near) / f32(steps);
    // Hash jitter of the ray start — removes stepping/banding artifacts.
    var t = t_near + step_len * hash12(vec3<f32>(frag, jitter_seed));

    var acc_rgb = vec3<f32>(0.0); // premultiplied front-to-back accumulation
    var acc_a = 0.0;
    let light = normalize(vec3<f32>(0.45, -0.55, 0.7));
    var prev_vn = -1.0;
    var prev_t = t;

    for (var i = 0u; i < steps; i = i + 1u) {
        let p = cam + dir * t;
        let uvw = (p - bmin) / span;
        let raw = sample_field(uvw);
        let vn = clamp((raw - vmin) * inv_range, 0.0, 1.0);

        // --- Volume emission–absorption contribution (modes 0 and 2).
        if (mode == 0u || mode == 2u) {
            let g_raw = field_gradient(uvw, texel);
            let g_vn = length(g_raw) * inv_range;
            let edge = smoothstep(threshold, 1.0, g_vn * grad_scale);
            let extinction = transfer_extinction(vn, edge) * opacity_scale;
            let a_s = clamp(extinction * step_len, 0.0, 1.0);
            acc_rgb += (1.0 - acc_a) * a_s * turbo(vn);
            acc_a += (1.0 - acc_a) * a_s;
        }

        // --- Isosurface contribution (modes 1 and 2): linear refinement of
        // every level crossing between the previous and current sample.
        if (mode == 1u || mode == 2u) {
            if (prev_vn >= 0.0 && acc_a < 0.98) {
                for (var li = 0u; li < iso_count; li = li + 1u) {
                    let level = clamp(u.iso_levels[li / 4u][li % 4u], 0.0, 1.0);
                    let a0 = prev_vn - level;
                    let a1 = vn - level;
                    if (a0 * a1 < 0.0) {
                        let f = a0 / (a0 - a1);
                        let t_hit = prev_t + f * (t - prev_t);
                        let p_hit = cam + dir * t_hit;
                        let uvw_hit = clamp((p_hit - bmin) / span, vec3<f32>(0.0), vec3<f32>(1.0));
                        let g_vn = field_gradient(uvw_hit, texel) * inv_range;
                        var n = normalize(g_vn + vec3<f32>(1.0e-6));
                        if (dot(n, dir) > 0.0) {
                            n = -n; // face the camera
                        }
                        let level_color = turbo(level);
                        let shaded = shade_isosurface(level_color, n, -dir, light);
                        let iso_alpha = clamp(0.85 * opacity_scale, 0.0, 1.0);
                        acc_rgb += (1.0 - acc_a) * iso_alpha * shaded;
                        acc_a += (1.0 - acc_a) * iso_alpha;
                        if (acc_a > 0.98) {
                            break;
                        }
                    }
                }
            }
        }

        if (acc_a > 0.98) {
            break;
        }
        prev_vn = vn;
        prev_t = t;
        t = t + step_len;
    }

    return vec4<f32>(acc_rgb, acc_a);
}

@fragment
fn fs_main(vin: VsOut) -> @location(0) vec4<f32> {
    // В fragment-стадии @builtin(position) — координаты фрагмента в пикселях.
    let frag = vin.clip;
    let cam = u.cam_pos.xyz;
    let dir = normalize(vin.world - cam);

    let hit = ray_aabb(cam, dir, u.aabb_min.xyz, u.aabb_max.xyz);
    let t_near = hit.x;
    var t_far = hit.y;

    // Clip the ray against opaque geometry depth (scene pre-pass), so the
    // volume never bleeds over opaque elements in front of it.
    let depth_size = textureDimensions(scene_depth);
    if (depth_size.x > 1u) {
        let size_f = vec2<f32>(f32(depth_size.x), f32(depth_size.y));
        let c = clamp(vec2<i32>(frag.xy), vec2<i32>(0), vec2<i32>(size_f) - vec2<i32>(1));
        let d = textureLoad(scene_depth, c, 0);
        if (d < 1.0) {
            let ndc = vec4<f32>(
                frag.x / max(u.viewport.x, 1.0) * 2.0 - 1.0,
                1.0 - frag.y / max(u.viewport.y, 1.0) * 2.0,
                d,
                1.0,
            );
            var scene = u.inv_view_proj * ndc;
            scene = scene / scene.w;
            t_far = min(t_far, dot(scene.xyz - cam, dir));
        }
    }

    // Луч мимо прибора: фрагмент отбрасывается (без кода после discard).
    if (t_near >= t_far) {
        discard;
    }
    return march_volume(t_near, t_far, frag.xy, dir);
}
