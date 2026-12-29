// GPU-driven analytic ray-sphere point cloud splatting (compute culling +
// exact curved-sphere shading + sub-pixel / silhouette soft passes).
// Right-handed, Y-up, camera looking -Z, reverse-Z Depth32Float.

struct PointParams {
    parent_to_view: mat4x4<f32>,
    // xy = scale, zw = shift_ndc
    scale_shift: vec4<f32>,
    // x = near, y = far, z = radius_scale, w = min_px
    clip_params: vec4<f32>,
    // x = sample_w, y = sample_h, z = 1/sample_w, w = 1/sample_h
    sample_size: vec4<f32>,
    // x = count, y = grid_x, z = is_persp, w = enable_fringe
    counts: vec4<u32>,
}

struct Uniforms {
    // xy = scale, zw = shift_ndc
    scale_shift: vec4<f32>,
    // x = near, y = far, z = wire_width (in sample pixels), w = unused
    clip_wire: vec4<f32>,
    // xyz = clay (0..255), w = unused
    clay: vec4<f32>,
    // xyz = ink (0..255), w = unused
    ink: vec4<f32>,
    // x = perspective (0/1), y = preset (0=Workbench, 1=Wireframe),
    // z = shading (0=Clay, 1=Flat, 2=Smooth, 3=Matcap), w = unused
    mode: vec4<u32>,
    // rgba = background (0..255)
    background: vec4<u32>,
    // xy = resolved output dimensions (width, height), zw = unused
    out_size: vec4<u32>,
}

struct GpuPoint {
    pos_radius: vec4<f32>,
    color: vec4<f32>,
}

// Two DrawIndirectArgs: offset 0 = opaque, offset 16 = soft.
struct IndirectPair {
    op_v: u32,
    op_i: atomic<u32>,
    op_fv: u32,
    op_fi: u32,
    sf_v: u32,
    sf_i: atomic<u32>,
    sf_fv: u32,
    sf_fi: u32,
}

@group(0) @binding(0) var<uniform> params: PointParams;
@group(0) @binding(1) var<storage, read> points: array<GpuPoint>;
@group(0) @binding(2) var<storage, read_write> indirect: IndirectPair;
@group(0) @binding(3) var<storage, read_write> opaque_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> soft_ids: array<u32>;
@group(0) @binding(5) var<storage, read> opaque_ids_read: array<u32>;
@group(0) @binding(6) var<storage, read> soft_ids_read: array<u32>;
@group(0) @binding(7) var<uniform> uniforms: Uniforms;

var<workgroup> wg_op_cnt: atomic<u32>;
var<workgroup> wg_sf_cnt: atomic<u32>;
var<workgroup> wg_op_base: u32;
var<workgroup> wg_sf_base: u32;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

// Projected silhouette slope bounds (x / depth) of a view-space sphere centered
// at (c, -d) with radius r, clipped against the plane depth = nr.
fn axis_slopes(c: f32, d: f32, r: f32, nr: f32) -> vec2<f32> {
    var lo = 1e30;
    var hi = -1e30;
    let dn = d - nr;
    if (abs(dn) <= r) {
        let w = sqrt(max(r * r - dn * dn, 0.0));
        lo = min(lo, (c - w) / nr);
        hi = max(hi, (c + w) / nr);
    }
    let d2 = c * c + d * d;
    let r2 = r * r;
    if (d2 > r2) {
        let a = d2 - r2;
        let q = sqrt(a);
        let inv = 1.0 / d2;
        let pd0 = (a * d + r * q * c) * inv;
        let pu0 = (a * c - r * q * d) * inv;
        if (pd0 >= nr) {
            let s = pu0 / pd0;
            lo = min(lo, s);
            hi = max(hi, s);
        }
        let pd1 = (a * d - r * q * c) * inv;
        let pu1 = (a * c + r * q * d) * inv;
        if (pd1 >= nr) {
            let s = pu1 / pd1;
            lo = min(lo, s);
            hi = max(hi, s);
        }
    }
    return vec2<f32>(lo, hi);
}

// Exact NDC AABB (lo.x, lo.y, hi.x, hi.y) of a view-space sphere.
fn point_box(c: vec3<f32>, r: f32, nr: f32, is_persp: bool) -> vec4<f32> {
    let scale = params.scale_shift.xy;
    let shift = params.scale_shift.zw;
    let d = -c.z;
    if (is_persp) {
        let sx = axis_slopes(c.x, d, r, nr);
        let sy = axis_slopes(c.y, d, r, nr);
        let lo = scale * vec2<f32>(sx.x, sy.x) - shift;
        let hi = scale * vec2<f32>(sx.y, sy.y) - shift;
        return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
    }
    let r_slice = select(sqrt(max(r * r - (nr - d) * (nr - d), 0.0)), r, d >= nr);
    let lo = scale * (c.xy - vec2<f32>(r_slice)) - shift;
    let hi = scale * (c.xy + vec2<f32>(r_slice)) - shift;
    return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
}

fn px_per_unit_of(d: f32, near: f32, is_persp: bool) -> f32 {
    let sw = params.sample_size.x;
    let sh = params.sample_size.y;
    let sx = params.scale_shift.x;
    let sy = params.scale_shift.y;
    let unit_px = min(0.5 * sw * sx, 0.5 * sh * sy);
    if (is_persp) {
        return unit_px / max(d, near);
    }
    return unit_px;
}

@compute @workgroup_size(256)
fn cs_cull_points(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let wg_idx = wid.y * params.counts.y + wid.x;
    let idx = wg_idx * 256u + lid.x;
    let in_bounds = idx < params.counts.x;
    var keep_opaque = false;
    var keep_soft = false;
    if (in_bounds) {
        let pt = points[idx];
        let p = pt.pos_radius;
        let finite = is_finite_f32(p.x) && is_finite_f32(p.y)
            && is_finite_f32(p.z) && is_finite_f32(p.w);
        if (finite && p.w > 0.0) {
            let near = params.clip_params.x;
            let far = params.clip_params.y;
            let is_persp = params.counts.z != 0u;
            let enable_fringe = params.counts.w != 0u;
            let min_px = params.clip_params.w;
            let c_view = (params.parent_to_view * vec4<f32>(p.xyz, 1.0)).xyz;
            let d = -c_view.z;
            let r = p.w * params.clip_params.z;
            var visible = r > 0.0 && is_finite_f32(r);
            if (visible) {
                let px_per_unit = px_per_unit_of(d, near, is_persp);
                let r_min = min_px / max(px_per_unit, 1e-12);
                let r_px = r * px_per_unit;
                let is_sub = r < r_min;
                let r_eff = max(r, r_min);
                if (d + r_eff < near || d - r_eff > far) {
                    visible = false;
                }
                if (is_sub) {
                    let ratio = r / r_eff;
                    if (ratio * ratio < (1.0 / 512.0) || d < near || d > far) {
                        visible = false;
                    }
                }
                if (visible) {
                    let bounds = point_box(c_view, r_eff, near, is_persp);
                    let pad = vec2<f32>(2.0 * 1.5) * params.sample_size.zw;
                    let lo = vec2<f32>(bounds.x, bounds.y) - pad;
                    let hi = vec2<f32>(bounds.z, bounds.w) + pad;
                    if (lo.x > hi.x || lo.y > hi.y
                        || hi.x < -1.0 || lo.x > 1.0
                        || hi.y < -1.0 || lo.y > 1.0) {
                        visible = false;
                    }
                }
                if (visible) {
                    keep_opaque = !is_sub;
                    keep_soft = is_sub || (enable_fringe && r_px >= 2.5);
                }
            }
        }
    }

    if (lid.x == 0u) {
        atomicStore(&wg_op_cnt, 0u);
        atomicStore(&wg_sf_cnt, 0u);
    }
    workgroupBarrier();
    var op_slot = 0u;
    var sf_slot = 0u;
    if (keep_opaque) {
        op_slot = atomicAdd(&wg_op_cnt, 1u);
    }
    if (keep_soft) {
        sf_slot = atomicAdd(&wg_sf_cnt, 1u);
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        let n_op = atomicLoad(&wg_op_cnt);
        var op_base = 0u;
        if (n_op > 0u) {
            op_base = atomicAdd(&indirect.op_i, n_op);
        }
        wg_op_base = op_base;
        let n_sf = atomicLoad(&wg_sf_cnt);
        var sf_base = 0u;
        if (n_sf > 0u) {
            sf_base = atomicAdd(&indirect.sf_i, n_sf);
        }
        wg_sf_base = sf_base;
    }
    workgroupBarrier();
    if (keep_opaque) {
        opaque_ids[wg_op_base + op_slot] = idx;
    }
    if (keep_soft) {
        soft_ids[wg_sf_base + sf_slot] = idx;
    }
}

struct PointVertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) center_r: vec4<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) orig_r: f32,
}

fn vs_point(
    vertex_index: u32,
    point_idx: u32,
    pad_px: f32,
) -> PointVertexOutput {
    let pt = points[point_idx];
    let near = params.clip_params.x;
    let is_persp = params.counts.z != 0u;
    let c_view = (params.parent_to_view * vec4<f32>(pt.pos_radius.xyz, 1.0)).xyz;
    let d = -c_view.z;
    let r = pt.pos_radius.w * params.clip_params.z;
    let px_per_unit = px_per_unit_of(d, near, is_persp);
    let r_min = params.clip_params.w / max(px_per_unit, 1e-12);
    let r_eff = max(r, r_min);
    let bounds = point_box(c_view, r_eff, near, is_persp);
    let pad = vec2<f32>(2.0 * pad_px) * params.sample_size.zw;
    var lo = vec2<f32>(bounds.x, bounds.y) - pad;
    var hi = vec2<f32>(bounds.z, bounds.w) + pad;
    lo = max(lo, vec2<f32>(-1.0));
    hi = min(hi, vec2<f32>(1.0));

    var out: PointVertexOutput;
    if (lo.x >= hi.x || lo.y >= hi.y) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    } else {
        let q = vec2<f32>(
            select(0.0, 2.0, vertex_index == 1u),
            select(0.0, 2.0, vertex_index == 2u),
        );
        let ndc = mix(lo, hi, q);
        out.clip_pos = vec4<f32>(ndc, 1.0, 1.0);
    }
    out.center_r = vec4<f32>(c_view, r_eff);
    out.color = pt.color;
    out.orig_r = r;
    return out;
}

@vertex
fn vs_point_opaque(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> PointVertexOutput {
    return vs_point(vertex_index, opaque_ids_read[instance_index], 1.0);
}

@vertex
fn vs_point_soft(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> PointVertexOutput {
    return vs_point(vertex_index, soft_ids_read[instance_index], 1.5);
}

struct FragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

fn ray_for_pixel(pos: vec2<f32>) -> array<vec3<f32>, 2> {
    let inv_sw = params.sample_size.z;
    let inv_sh = params.sample_size.w;
    let ndc = vec2<f32>(pos.x * inv_sw * 2.0 - 1.0, 1.0 - pos.y * inv_sh * 2.0);
    let scale = params.scale_shift.xy;
    let shift = params.scale_shift.zw;
    if (params.counts.z != 0u) {
        let ro = vec3<f32>(0.0);
        let rd = normalize(vec3<f32>((ndc + shift) / scale, -1.0));
        return array<vec3<f32>, 2>(ro, rd);
    }
    let ro = vec3<f32>((ndc + shift) / scale, 0.0);
    let rd = vec3<f32>(0.0, 0.0, -1.0);
    return array<vec3<f32>, 2>(ro, rd);
}

fn shade_point(n_in: vec3<f32>, rd: vec3<f32>, color: vec4<f32>) -> vec4<f32> {
    let len = length(n_in);
    var n = vec3<f32>(0.0);
    if (len > 0.0) {
        n = n_in / len;
    }
    if (dot(n, rd) > 0.0) {
        n = -n;
    }
    let light = max(dot(n, vec3<f32>(-0.39, 0.62, 0.68)), 0.0);
    var value = 0.43 + 0.51 * light + 0.06 * n.y;
    if (uniforms.mode.z == 3u) {
        let gloss = max(dot(n, vec3<f32>(-0.21, 0.32, 0.923)), 0.0);
        let g2 = gloss * gloss;
        let g4 = g2 * g2;
        let g8 = g4 * g4;
        let g16 = g8 * g8;
        let g32 = g16 * g16;
        let rim = 1.0 - max(dot(n, -rd), 0.0);
        value += 0.36 * g32 + 0.25 * rim * rim * rim;
    }
    let base = select(
        uniforms.clay.xyz,
        clamp(color.xyz, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0,
        color.w > 0.0,
    );
    let rgb = clamp(floor(base * value + 0.5), vec3<f32>(0.0), vec3<f32>(255.0));
    return vec4<f32>(rgb / 255.0, 1.0);
}

fn z_ndc_of(zh: f32, near: f32, far: f32, is_persp: bool) -> f32 {
    let span = far - near;
    return select(
        (far - zh) / span,
        near * (far - zh) / (zh * span),
        is_persp,
    );
}

@fragment
fn fs_point_opaque(in: PointVertexOutput) -> FragOut {
    let rays = ray_for_pixel(in.clip_pos.xy);
    let ro = rays[0];
    let rd = rays[1];
    let near = params.clip_params.x;
    let far = params.clip_params.y;
    let is_persp = params.counts.z != 0u;

    let C = in.center_r.xyz;
    let r = in.center_r.w;
    let toC = C - ro;
    let b = dot(toC, rd);
    let perp = toC - b * rd;
    let d2 = dot(perp, perp);
    let r2 = r * r;
    let grad_d2 = length(vec2<f32>(dpdx(d2), dpdy(d2)));

    var out: FragOut;
    out.color = vec4<f32>(0.0);
    out.depth = 0.0;
    if (d2 > r2) {
        discard;
    }
    let h = sqrt(max(r2 - d2, 0.0));
    let t0 = b - h;
    let t1 = b + h;
    let z0 = -(ro.z + t0 * rd.z);
    let z1 = -(ro.z + t1 * rd.z);
    var t = t0;
    if (z0 < near) {
        if (z1 >= near) {
            t = t1;
        } else {
            discard;
        }
    }
    let p = ro + t * rd;
    let zh = -p.z;
    if (zh > far) {
        discard;
    }
    let z_ndc = z_ndc_of(zh, near, far, is_persp);
    var n = normalize(p - C);
    if (dot(n, rd) > 0.0) {
        n = -n;
    }
    out.depth = clamp(z_ndc, 0.0, 1.0);
    if (uniforms.mode.y == 1u && (r2 - d2) < grad_d2 * uniforms.clip_wire.z) {
        out.color = vec4<f32>(uniforms.ink.xyz / 255.0, 1.0);
    } else {
        out.color = shade_point(n, rd, in.color);
    }
    return out;
}

@fragment
fn fs_point_soft(in: PointVertexOutput) -> FragOut {
    let rays = ray_for_pixel(in.clip_pos.xy);
    let ro = rays[0];
    let rd = rays[1];
    let near = params.clip_params.x;
    let far = params.clip_params.y;
    let is_persp = params.counts.z != 0u;

    let C = in.center_r.xyz;
    let r = in.center_r.w;
    let toC = C - ro;
    let b = dot(toC, rd);
    let perp = toC - b * rd;
    let d2 = dot(perp, perp);
    let r2 = r * r;
    let grad_d2 = length(vec2<f32>(dpdx(d2), dpdy(d2)));

    let is_sub = in.orig_r < r;
    var alpha = 0.0;
    var zh = 0.0;
    var n = vec3<f32>(0.0, 0.0, 1.0);
    if (is_sub) {
        let cov_edge = clamp(0.5 + (r2 - d2) / max(grad_d2, 1e-12), 0.0, 1.0);
        let ratio = in.orig_r / max(r, 1e-12);
        alpha = cov_edge * clamp(ratio * ratio, 0.0, 1.0);
        zh = -C.z;
        let h = sqrt(max(r2 - d2, 0.0));
        let p = ro + (b - h) * rd;
        n = normalize(p - C);
    } else {
        if (d2 <= r2) {
            discard;
        }
        let s = (d2 - r2) / max(grad_d2, 1e-12);
        alpha = clamp(0.5 - s, 0.0, 0.5);
        zh = -(ro.z + b * rd.z);
        n = normalize(ro + b * rd - C);
    }
    if (alpha <= (0.5 / 255.0) || zh < near || zh > far) {
        discard;
    }
    if (dot(n, rd) > 0.0) {
        n = -n;
    }
    let z_ndc = z_ndc_of(zh, near, far, is_persp);

    var out: FragOut;
    out.color = vec4<f32>(0.0);
    out.depth = clamp(z_ndc, 0.0, 1.0);
    if (uniforms.mode.y == 1u && !is_sub) {
        out.color = vec4<f32>(uniforms.ink.xyz / 255.0, alpha);
    } else {
        let shaded = shade_point(n, rd, in.color);
        out.color = vec4<f32>(shaded.rgb, alpha);
    }
    return out;
}
