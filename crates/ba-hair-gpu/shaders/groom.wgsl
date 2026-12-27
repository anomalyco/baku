// Variable-length CSR coupled Cosserat GPU hair & fur solver.
// Mirrors `src/cpu.rs` and `src/collider.rs` operation-for-operation for CPU-vs-GPU parity.
// - Exact O(N) Implicit Articulated-Body Algorithm (ABA) per strand (substep/iter independent).
// - Exact inverse-gravity intrinsic Darboux curvature (`omega0.xyz = theta0`).
// - Continuous segment-vs-triangle/edge BVH collision + sphere-plane FTL polish.
// - Deterministic spatial-hash Jacobi capsule-capsule strand-strand contact.
// - 1-workgroup-per-strand shared-memory fast path (`<= 64` pts, 15.0 KB < 16 KB default),
//   plus uncapped 1-thread-per-strand path (`> 64` pts) using `scratch` (binding 8).

const BVH_NONE: u32 = 0xffffffffu;
const TRI_DOUBLE_SIDED: u32 = 1u;
const CLUMP_BINS: u32 = 8u;
const GRID_MASS_SCALE: f32 = 1024.0;
const GRID_POS_SCALE: f32 = 1024.0;
const GRID_VEL_SCALE: f32 = 256.0;
const CONTACT_DELTA_SCALE: f32 = 64000000.0;
const CONTACT_WEIGHT_SCALE: f32 = 1024.0;

struct Params {
    gravity_h: vec4f,    // xyz = gravity, w = h
    wind_t: vec4f,       // xyz = wind, w = sim_time
    turb: vec4f,         // x = turbulence, y = freq, z = speed, w = inv_frame_dt
    cosserat: vec4f,     // x = bend_comp, y = twist_comp, z = root_stiff, w = taper
    drag: vec4f,         // x = lin_damp, y = ang_damp, z = drag_n, w = drag_t
    contact: vec4f,      // x = margin, y = mu_s, z = mu_k, w = max_pen_depth
    interact0: vec4f,    // x = cell_size, y = repulsion, z = target_density, w = fric_blend
    interact1: vec4f,    // x = clump, y = cohesion, z = t0, w = t1
    center_ftl: vec4f,   // xyz = groom_center, w = settle_tol
    counts: vec4u,       // x = strands, y = points, z = iterations, w = flags (1=euler, 2=vel_reset, 4=has_mesh, 8=settle, 16=self_contact)
    prim_counts: vec4u,  // x = spheres, y = capsules, z = fields, w = grid_buckets
    offsets: vec4u,      // x = cap_off, y = field_off, z = tri_off, w = vert_off
    grid_layout: vec4u,  // x = clump_count, y = clump_off_i32, z = diag_off_i32, w = dispatch_x
    dispatch: vec4u,     // x = scatter_dispatch_x, y = substep_idx, z = substeps, w = max_steps
    self_col: vec4f,     // x = contact_cell_size, y = contact_radius, z = 0, w = 0
    self_layout: vec4u,  // x = seg_head_off_i32, y = seg_next_off_i32, z = seg_acc_off_i32, w = 0
}

struct Strand {
    offset: u32,
    len: u32,
    clump_id: u32,
    part_id: u32,
    stiffness_scale: f32,
    population: f32,
    l_ref: f32,
    pad1: f32,
}

struct Rest {
    rest_len: f32,
    radius: f32,
    inv_mass: f32,
    u: f32,
    omega0: vec4f,
    stiff: vec4f, // x=kb_norm, y=kt_norm, z=m_norm, w=i_rot_norm
}

struct Particle {
    pos: vec4f,
    prev_pos: vec4f,
    vel: vec4f,
    quat: vec4f,
    prev_quat: vec4f,
    ang_vel: vec4f,
}

struct Root {
    prev_pos: vec4f,
    curr_pos: vec4f,
    prev_q: vec4f,
    curr_q: vec4f,
}

struct ContactHit {
    gap: f32,
    normal: vec3f,
    velocity: vec3f,
}

struct SegContactHit {
    gap: f32,
    s: f32,
    normal: vec3f,
    velocity: vec3f,
}

struct SegPair {
    s: f32,
    t: f32,
    cp: vec3f,
    cq: vec3f,
}

struct ClosestRes {
    q: vec3f,
    bw: f32,
    bu: f32,
    bv: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> strands: array<Strand>;
@group(0) @binding(2) var<storage, read> rest: array<Rest>;
@group(0) @binding(3) var<storage, read_write> state: array<Particle>;
@group(0) @binding(4) var<storage, read> roots: array<Root>;
@group(0) @binding(5) var<storage, read> prims: array<vec4f>;
@group(0) @binding(6) var<storage, read> mesh_data: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> grid: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> scratch: array<vec4f>;

fn safe_unit(v: vec3f, fallback: vec3f) -> vec3f {
    let d2 = dot(v, v);
    if d2 > 1e-18 {
        return v * inverseSqrt(d2);
    }
    return fallback;
}

fn ortho_tangent(n: vec3f) -> vec3f {
    let alt = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.x) < 0.9);
    return safe_unit(cross(n, alt), vec3f(1.0, 0.0, 0.0));
}

fn qmul(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.xyz * b.w + b.xyz * a.w + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

fn qconj(q: vec4f) -> vec4f {
    return vec4f(-q.xyz, q.w);
}

fn qnorm(q: vec4f) -> vec4f {
    let l2 = dot(q, q);
    if l2 > 1e-20 {
        return q * inverseSqrt(l2);
    }
    return vec4f(0.0, 0.0, 0.0, 1.0);
}

fn qrot_z(q: vec4f) -> vec3f {
    let x = vec3f(0.0, 0.0, 1.0);
    return x + 2.0 * cross(q.xyz, cross(q.xyz, x) + x * q.w);
}

fn qswing_z(q: vec4f, dir: vec3f) -> vec4f {
    let v = qrot_z(q);
    let c = cross(v, dir);
    let sn = length(c);
    let d = dot(v, dir);
    if sn < 1e-7 {
        if d >= 0.0 {
            return q;
        }
        return qnorm(qmul(q, vec4f(1.0, 0.0, 0.0, 0.0)));
    }
    let a = 0.5 * atan2(sn, d);
    let r = vec4f(c * (sin(a) / sn), cos(a));
    return qnorm(qmul(r, q));
}

fn slip_delta(u: vec3f, beta: f32, h: f32) -> vec3f {
    let len = length(u);
    if len <= 1e-12 || beta <= 0.0 {
        return vec3f(0.0);
    }
    return u * (1.0 - 2.0 / (1.0 + sqrt(1.0 + 4.0 * h * beta * len)));
}

fn hash_cell(ix: i32, iy: i32, iz: i32, mask: u32) -> u32 {
    let hx = bitcast<u32>(ix) * 73856093u;
    let hy = bitcast<u32>(iy) * 19349663u;
    let hz = bitcast<u32>(iz) * 83492791u;
    return (hx ^ hy ^ hz) & mask;
}

fn curl_noise_3d(p: vec3f, phase: f32) -> vec3f {
    let x = p.x;
    let y = p.y;
    let z = p.z;
    let dpsi_z_dy = -1.3 * sin(x - phase * 0.8) * sin(y * 1.3 + phase * 0.6);
    let dpsi_y_dz = cos(z + phase * 0.9) * cos(x * 1.3 + phase * 0.5);
    let dpsi_x_dz = -1.3 * sin(y + phase) * sin(z * 1.3 - phase * 0.7);
    let dpsi_z_dx = cos(x - phase * 0.8) * cos(y * 1.3 + phase * 0.6);
    let dpsi_y_dx = -1.3 * sin(z + phase * 0.9) * sin(x * 1.3 + phase * 0.5);
    let dpsi_x_dy = cos(y + phase) * cos(z * 1.3 - phase * 0.7);
    return vec3f(
        dpsi_z_dy - dpsi_y_dz,
        dpsi_x_dz - dpsi_z_dx,
        dpsi_y_dx - dpsi_x_dy,
    ) * 0.5;
}

fn closest_point_triangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> ClosestRes {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ClosestRes(a, 1.0, 0.0, 0.0);
    }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ClosestRes(b, 0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / max(d1 - d3, 1e-20);
        return ClosestRes(a + ab * v, 1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ClosestRes(c, 0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / max(d2 - d6, 1e-20);
        return ClosestRes(a + ac * w, 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20);
        return ClosestRes(b + (c - b) * w, 0.0, 1.0 - w, w);
    }
    let denom = 1.0 / max(va + vb + vc, 1e-30);
    let u = vb * denom;
    let v = vc * denom;
    let w = 1.0 - u - v;
    return ClosestRes(a + ab * u + ac * v, w, u, v);
}

fn query_contact(prev_p: vec3f, p: vec3f, clearance: f32, t0: f32, t1: f32) -> ContactHit {
    var best = ContactHit(1e6, vec3f(0.0), vec3f(0.0));
    let inv_dt = params.turb.w;

    // Spheres
    let ns = params.prim_counts.x;
    for (var i = 0u; i < ns; i++) {
        let s0 = prims[i * 2u];
        let s1 = prims[i * 2u + 1u];
        let c = mix(s0.xyz, s1.xyz, t1);
        let d = p - c;
        let gap = length(d) - (s1.w + clearance);
        if gap < best.gap {
            best = ContactHit(gap, safe_unit(d, vec3f(0.0, 0.0, 1.0)), (s1.xyz - s0.xyz) * inv_dt);
        }
    }

    // Capsules
    let nc = params.prim_counts.y;
    let cap_off = params.offsets.x;
    for (var i = 0u; i < nc; i++) {
        let base = cap_off + i * 4u;
        let a0 = prims[base].xyz;
        let r = prims[base].w;
        let b0 = prims[base + 1u].xyz;
        let a1 = prims[base + 2u].xyz;
        let b1 = prims[base + 3u].xyz;
        let a = mix(a0, a1, t1);
        let b = mix(b0, b1, t1);
        let ab = b - a;
        let u = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-20), 0.0, 1.0);
        let q = a + ab * u;
        let d = p - q;
        let gap = length(d) - (r + clearance);
        if gap < best.gap {
            let va = (a1 - a0) * inv_dt;
            let vb = (b1 - b0) * inv_dt;
            best = ContactHit(gap, safe_unit(d, vec3f(0.0, 0.0, 1.0)), mix(va, vb, u));
        }
    }

    // Stackless BVH triangle mesh
    if (params.counts.w & 4u) != 0u {
        let max_depth = params.contact.w;
        let search = max(clearance, max_depth);
        let sweep_pad = clearance + 1e-4;
        let s_lo = min(p, prev_p) - vec3f(sweep_pad);
        let s_hi = max(p, prev_p) + vec3f(sweep_pad);
        var best_d2 = search * search;
        var mesh_hit = ContactHit(1e6, vec3f(0.0), vec3f(0.0));
        var swept_hit = ContactHit(1e6, vec3f(0.0), vec3f(0.0));
        let tri_off = params.offsets.z;
        let vert_off = params.offsets.w;

        var idx = 0u;
        while idx != BVH_NONE {
            let n0 = mesh_data[idx * 2u];
            let n1 = mesh_data[idx * 2u + 1u];
            let esc = bitcast<u32>(n0.w);
            let tri = bitcast<u32>(n1.w);
            let dv = max(max(n0.xyz - p, p - n1.xyz), vec3f(0.0));
            let near_p = dot(dv, dv) < best_d2;
            let in_sweep = all(n0.xyz <= s_hi) && all(n1.xyz >= s_lo);
            if !near_p && !in_sweep {
                idx = esc;
                continue;
            }
            if tri == BVH_NONE {
                idx = idx + 1u;
                continue;
            }
            idx = esc;

            let tv = mesh_data[tri_off + tri];
            let i0 = bitcast<u32>(tv.x);
            let i1 = bitcast<u32>(tv.y);
            let i2 = bitcast<u32>(tv.z);
            let flags = bitcast<u32>(tv.w);
            let double_sided = (flags & TRI_DOUBLE_SIDED) != 0u;

            let v0b = vert_off + i0 * 3u;
            let v1b = vert_off + i1 * 3u;
            let v2b = vert_off + i2 * 3u;
            let pa0 = mesh_data[v0b].xyz;
            let pa1 = mesh_data[v0b + 1u].xyz;
            let pb0 = mesh_data[v1b].xyz;
            let pb1 = mesh_data[v1b + 1u].xyz;
            let pc0 = mesh_data[v2b].xyz;
            let pc1 = mesh_data[v2b + 1u].xyz;

            let a = mix(pa0, pa1, t1);
            let b = mix(pb0, pb1, t1);
            let c = mix(pc0, pc1, t1);
            let raw_n = cross(b - a, c - a);
            let rn2 = dot(raw_n, raw_n);
            if rn2 < 1e-24 {
                continue;
            }
            let fn_cur = raw_n * inverseSqrt(rn2);

            let a_prev = mix(pa0, pa1, t0);
            let b_prev = mix(pb0, pb1, t0);
            let c_prev = mix(pc0, pc1, t0);
            let fn_prev = safe_unit(cross(b_prev - a_prev, c_prev - a_prev), fn_cur);
            let d0 = dot(prev_p - a_prev, fn_prev);
            let d1 = dot(p - a, fn_cur);
            var crossed = false;
            if double_sided {
                crossed = (d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0);
            } else {
                crossed = d0 >= -1e-5 && d1 < 0.0;
            }
            if crossed {
                let denom = d0 - d1;
                if abs(denom) > 1e-12 {
                    let frac = clamp(d0 / denom, 0.0, 1.0);
                    let pm = mix(prev_p, p, frac);
                    let am = mix(a_prev, a, frac);
                    let bm = mix(b_prev, b, frac);
                    let cm = mix(c_prev, c, frac);
                    let cr = closest_point_triangle(pm, am, bm, cm);
                    let dm = pm - cr.q;
                    let lim = clearance + 1e-4;
                    if dot(dm, dm) <= lim * lim {
                        let side = select(1.0, -1.0, double_sided && d0 < 0.0);
                        let interior = cr.bw > 1e-4 && cr.bu > 1e-4 && cr.bv > 1e-4;
                        var n = fn_cur * side;
                        if !double_sided && !interior {
                            let vn = mesh_data[vert_off + i0 * 3u + 2u].xyz * cr.bw
                                + mesh_data[vert_off + i1 * 3u + 2u].xyz * cr.bu
                                + mesh_data[vert_off + i2 * 3u + 2u].xyz * cr.bv;
                            n = safe_unit(vn, fn_cur);
                        }
                        let q_cur = a * cr.bw + b * cr.bu + c * cr.bv;
                        let gap = dot(p - q_cur, n) - clearance;
                        let vel = ((pa1 - pa0) * cr.bw + (pb1 - pb0) * cr.bu + (pc1 - pc0) * cr.bv) * inv_dt;
                        if gap < swept_hit.gap {
                            swept_hit = ContactHit(gap, n, vel);
                        }
                    }
                }
            }

            let cr = closest_point_triangle(p, a, b, c);
            let diff = p - cr.q;
            let dist2 = dot(diff, diff);
            if dist2 < best_d2 {
                let dist = sqrt(dist2);
                let vel = ((pa1 - pa0) * cr.bw + (pb1 - pb0) * cr.bu + (pc1 - pc0) * cr.bv) * inv_dt;
                if double_sided {
                    if dist < clearance {
                        let side = select(1.0, -1.0, d0 < 0.0);
                        let same = dot(diff, fn_cur) * side >= 0.0;
                        let n = select(fn_cur * side, diff * (select(-1.0, 1.0, same) / dist), dist > 1e-7);
                        let signed = select(-dist, dist, same);
                        best_d2 = dist2;
                        mesh_hit = ContactHit(signed - clearance, n, vel);
                    }
                } else {
                    let interior = cr.bw > 1e-4 && cr.bu > 1e-4 && cr.bv > 1e-4;
                    var ref_n = fn_cur;
                    if !interior {
                        let vn = mesh_data[v0b + 2u].xyz * cr.bw
                               + mesh_data[v1b + 2u].xyz * cr.bu
                               + mesh_data[v2b + 2u].xyz * cr.bv;
                        ref_n = safe_unit(vn, fn_cur);
                    }
                    let inside = dot(diff, ref_n) < 0.0;
                    if !inside || dist <= max_depth {
                        let signed = select(dist, -dist, inside);
                        let n = select(ref_n, select(diff / dist, -diff / dist, inside), dist > 1e-7);
                        best_d2 = dist2;
                        mesh_hit = ContactHit(signed - clearance, n, vel);
                    }
                }
            }
        }

        if swept_hit.gap < best.gap {
            best = swept_hit;
        }
        if mesh_hit.gap < best.gap {
            best = mesh_hit;
        }
    }

    return best;
}

fn apply_coulomb(
    p: vec3f,
    prev_p: vec3f,
    surf_vel: vec3f,
    normal: vec3f,
    pen: f32,
    h: f32,
    mu_s: f32,
    mu_k: f32,
) -> vec3f {
    let disp = p - prev_p - surf_vel * h;
    let rel_t = disp - normal * dot(disp, normal);
    let len = length(rel_t);
    if len <= 1e-12 {
        return p;
    }
    if len <= mu_s * pen {
        return p - rel_t;
    }
    let slide = min(mu_k * pen / len, 1.0);
    return p - rel_t * slide;
}

fn eval_fields(p: vec3f) -> vec3f {
    var acc = vec3f(0.0);
    let nf = params.prim_counts.z;
    let foff = params.offsets.y;
    for (var i = 0u; i < nf; i++) {
        let base = foff + i * 3u;
        let a = prims[base];
        let b = prims[base + 1u];
        let radius = prims[base + 2u].x;
        let pos = a.xyz;
        let strength = a.w;
        let dir = safe_unit(b.xyz, vec3f(0.0, 0.0, 1.0));
        let kind = bitcast<u32>(b.w);
        let d = p - pos;
        let dist = length(d);
        var falloff = 1.0;
        if radius > 0.0 {
            falloff = max(1.0 - dist / radius, 0.0);
        }
        if falloff <= 0.0 {
            continue;
        }
        if kind == 0u {
            acc += dir * (strength * falloff);
        } else if kind == 1u {
            acc += safe_unit(-d, vec3f(0.0)) * (strength * falloff);
        } else {
            acc += safe_unit(cross(dir, d), vec3f(0.0)) * (strength * falloff);
        }
    }
    return acc;
}

@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.y * (params.dispatch.x * 128u) + id.x;
    if idx >= params.counts.y {
        return;
    }
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[params.grid_layout.z + 6u]) != 0i {
        return;
    }
    let r = rest[idx];
    if r.inv_mass == 0.0 {
        return;
    }
    let pt = state[idx];
    let sid = bitcast<u32>(pt.pos.w);
    let st = strands[sid];
    let pop = clamp(st.population, 0.01, 1000.0);
    let pos = pt.pos.xyz;
    let vel = clamp(pt.vel.xyz, vec3f(-64.0), vec3f(64.0));

    let cell_size = params.interact0.x;
    let inv_cell = 1.0 / cell_size;
    let mask = params.prim_counts.w - 1u;
    let ix = i32(floor(pos.x * inv_cell));
    let iy = i32(floor(pos.y * inv_cell));
    let iz = i32(floor(pos.z * inv_cell));
    let cell_center = (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * cell_size;
    let rel = pos - cell_center;
    let base = hash_cell(ix, iy, iz, mask) * 8u;
    let m = i32(round(pop * GRID_MASS_SCALE));
    if m > 0 {
        atomicAdd(&grid[base], m);
        atomicAdd(&grid[base + 1u], i32(round(vel.x * pop * GRID_VEL_SCALE)));
        atomicAdd(&grid[base + 2u], i32(round(vel.y * pop * GRID_VEL_SCALE)));
        atomicAdd(&grid[base + 3u], i32(round(vel.z * pop * GRID_VEL_SCALE)));
        atomicAdd(&grid[base + 4u], i32(round(rel.x * pop * GRID_POS_SCALE)));
        atomicAdd(&grid[base + 5u], i32(round(rel.y * pop * GRID_POS_SCALE)));
        atomicAdd(&grid[base + 6u], i32(round(rel.z * pop * GRID_POS_SCALE)));
    }
    if params.interact1.x > 0.0 && st.clump_id < params.grid_layout.x {
        let bin = min(u32(r.u * f32(CLUMP_BINS)), CLUMP_BINS - 1u);
        let cb = params.grid_layout.y + (st.clump_id * CLUMP_BINS + bin) * 4u;
        let cp = clamp(pos - params.center_ftl.xyz, vec3f(-64.0), vec3f(64.0));
        atomicAdd(&grid[cb], m);
        atomicAdd(&grid[cb + 1u], i32(round(cp.x * pop * GRID_POS_SCALE)));
        atomicAdd(&grid[cb + 2u], i32(round(cp.y * pop * GRID_POS_SCALE)));
        atomicAdd(&grid[cb + 3u], i32(round(cp.z * pop * GRID_POS_SCALE)));
    }
}

fn project_edge(i0: u32) {
    let i1 = i0 + 1u;
    let l = rest[i1].rest_len;
    let w0 = rest[i0].inv_mass;
    let w1 = rest[i1].inv_mass;
    let wsum = w0 + w1;
    if wsum <= 0.0 {
        return;
    }
    let x0 = state[i0].pos.xyz;
    let x1 = state[i1].pos.xyz;
    let d = x1 - x0;
    let dist = length(d);
    if dist <= 1e-12 {
        return;
    }
    let corr = d * ((dist - l) / (dist * wsum));
    state[i0].pos = vec4f(x0 + corr * w0, state[i0].pos.w);
    state[i1].pos = vec4f(x1 - corr * w1, state[i1].pos.w);
}

fn sample_rho(ix: i32, iy: i32, iz: i32, mask: u32) -> f32 {
    return f32(atomicLoad(&grid[hash_cell(ix, iy, iz, mask) * 8u])) / GRID_MASS_SCALE;
}

struct SubDiag {
    metrics: vec4f, // x = strain, y = pen, z = disp, w = speed
    contacts: i32,
    bad: i32,
}


// ---------------------------------------------------------------------------
// Quaternion & 3x3 SPD linear-algebra helpers for Implicit ABA
// ---------------------------------------------------------------------------

fn qrot(q: vec4f, x: vec3f) -> vec3f {
    return x + 2.0 * cross(q.xyz, cross(q.xyz, x) + x * q.w);
}

fn qlog(q_in: vec4f) -> vec3f {
    var q = q_in;
    if q.w < 0.0 {
        q = -q;
    }
    let sn = length(q.xyz);
    if sn < 1e-7 {
        return q.xyz * 2.0;
    }
    return q.xyz * (2.0 * atan2(sn, q.w) / sn);
}

fn qexp(v: vec3f) -> vec4f {
    let ang = length(v);
    if ang < 1e-7 {
        return qnorm(vec4f(0.5 * v, 1.0));
    }
    let half = 0.5 * ang;
    let s = sin(half) / ang;
    return vec4f(v * s, cos(half));
}

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_v3(v: vec3f) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn mat3_zero() -> mat3x3f {
    return mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
}

fn mat3_diag(d: f32) -> mat3x3f {
    return mat3x3f(vec3f(d, 0.0, 0.0), vec3f(0.0, d, 0.0), vec3f(0.0, 0.0, d));
}

fn skew3(r: vec3f) -> mat3x3f {
    return mat3x3f(
        vec3f(0.0, r.z, -r.y),
        vec3f(-r.z, 0.0, r.x),
        vec3f(r.y, -r.x, 0.0),
    );
}

fn outer3(a: vec3f, b: vec3f) -> mat3x3f {
    return mat3x3f(a * b.x, a * b.y, a * b.z);
}

fn sym3(m: mat3x3f) -> mat3x3f {
    return (m + transpose(m)) * 0.5;
}

fn unpack_sym3(d00: f32, d11: f32, d22: f32, d01: f32, d02: f32, d12: f32) -> mat3x3f {
    return mat3x3f(
        vec3f(d00, d01, d02),
        vec3f(d01, d11, d12),
        vec3f(d02, d12, d22),
    );
}

fn inv_spd3(a: mat3x3f) -> mat3x3f {
    let d0 = max(a[0].x, 1e-20);
    let d1 = max(a[1].y, 1e-20);
    let d2 = max(a[2].z, 1e-20);
    let s0 = inverseSqrt(d0);
    let s1 = inverseSqrt(d1);
    let s2 = inverseSqrt(d2);
    let b01 = a[1].x * s0 * s1;
    let b02 = a[2].x * s0 * s2;
    let b12 = a[2].y * s1 * s2;

    let c00 = 1.0 - b12 * b12;
    let c01 = b02 * b12 - b01;
    let c02 = b01 * b12 - b02;
    let c11 = 1.0 - b02 * b02;
    let c12 = b01 * b02 - b12;
    let c22 = 1.0 - b01 * b01;
    let det = c00 + b01 * c01 + b02 * c02;
    if !is_finite_f32(det) || det <= 1e-12 {
        let reg = 1.0 + 1e-4;
        let rc00 = reg * reg - b12 * b12;
        let rc01 = b02 * b12 - b01 * reg;
        let rc02 = b01 * b12 - b02 * reg;
        let rc11 = reg * reg - b02 * b02;
        let rc12 = b01 * b02 - reg * b12;
        let rc22 = reg * reg - b01 * b01;
        let rdet = reg * rc00 + b01 * rc01 + b02 * rc02;
        if !is_finite_f32(rdet) || rdet <= 1e-12 {
            return mat3x3f(
                vec3f(s0 * s0, 0.0, 0.0),
                vec3f(0.0, s1 * s1, 0.0),
                vec3f(0.0, 0.0, s2 * s2),
            );
        }
        let rinv = 1.0 / rdet;
        return mat3x3f(
            vec3f(rc00 * s0 * s0, rc01 * s0 * s1, rc02 * s0 * s2) * rinv,
            vec3f(rc01 * s0 * s1, rc11 * s1 * s1, rc12 * s1 * s2) * rinv,
            vec3f(rc02 * s0 * s2, rc12 * s1 * s2, rc22 * s2 * s2) * rinv,
        );
    }
    let inv = 1.0 / det;
    return mat3x3f(
        vec3f(c00 * s0 * s0, c01 * s0 * s1, c02 * s0 * s2) * inv,
        vec3f(c01 * s0 * s1, c11 * s1 * s1, c12 * s1 * s2) * inv,
        vec3f(c02 * s0 * s2, c12 * s1 * s2, c22 * s2 * s2) * inv,
    );
}

// ---------------------------------------------------------------------------
// Continuous segment-vs-segment & segment-vs-collider queries
// ---------------------------------------------------------------------------

fn closest_points_segments(p0: vec3f, p1: vec3f, q0: vec3f, q1: vec3f) -> SegPair {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    let eps = 1e-18;
    var s = 0.0;
    var t = 0.0;
    if a <= eps && e <= eps {
        return SegPair(0.0, 0.0, p0, q0);
    }
    if a <= eps {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if e <= eps {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if denom > 1e-18 * a * e {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return SegPair(s, t, p0 + d1 * s, q0 + d2 * t);
}

fn seg_intersects_tri(a: vec3f, b: vec3f, v0: vec3f, v1: vec3f, v2: vec3f) -> f32 {
    let dir = b - a;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if abs(det) < 1e-16 {
        return -1.0;
    }
    let inv_det = 1.0 / det;
    let tvec = a - v0;
    let u = dot(tvec, pvec) * inv_det;
    if u < -1e-5 || u > 1.0 + 1e-5 {
        return -1.0;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if v < -1e-5 || u + v > 1.0 + 1e-5 {
        return -1.0;
    }
    let s = dot(e2, qvec) * inv_det;
    if s >= 0.0 && s <= 1.0 {
        return s;
    }
    return -1.0;
}

fn query_segment_contact(
    prev_a: vec3f,
    prev_b: vec3f,
    a: vec3f,
    b: vec3f,
    clear_a: f32,
    clear_b: f32,
    t0: f32,
    t1: f32,
) -> SegContactHit {
    var best = SegContactHit(1e6, 0.5, vec3f(0.0), vec3f(0.0));
    let inv_dt = params.turb.w;
    let ab = b - a;
    let ab_len2 = max(dot(ab, ab), 1e-20);

    let ns = params.prim_counts.x;
    for (var i = 0u; i < ns; i++) {
        let s0 = prims[i * 2u];
        let s1 = prims[i * 2u + 1u];
        let c = mix(s0.xyz, s1.xyz, t1);
        let s = clamp(dot(c - a, ab) / ab_len2, 0.0, 1.0);
        let cp = a + ab * s;
        let clear = mix(clear_a, clear_b, s);
        let d = cp - c;
        let gap = length(d) - (s1.w + clear);
        if gap < best.gap {
            best = SegContactHit(gap, s, safe_unit(d, vec3f(0.0, 0.0, 1.0)), (s1.xyz - s0.xyz) * inv_dt);
        }
    }

    let nc = params.prim_counts.y;
    let cap_off = params.offsets.x;
    for (var i = 0u; i < nc; i++) {
        let base = cap_off + i * 4u;
        let ca0 = prims[base].xyz;
        let cb0 = prims[base + 1u].xyz;
        let ca1 = prims[base + 2u].xyz;
        let cb1 = prims[base + 3u].xyz;
        let rad = prims[base + 2u].w;
        let ca = mix(ca0, ca1, t1);
        let cb = mix(cb0, cb1, t1);
        let sp = closest_points_segments(a, b, ca, cb);
        let clear = mix(clear_a, clear_b, sp.s);
        let d = sp.cp - sp.cq;
        let gap = length(d) - (rad + clear);
        if gap < best.gap {
            let va = (ca1 - ca0) * inv_dt;
            let vb = (cb1 - cb0) * inv_dt;
            best = SegContactHit(gap, sp.s, safe_unit(d, vec3f(0.0, 0.0, 1.0)), mix(va, vb, sp.t));
        }
    }

    if (params.counts.w & 4u) != 0u {
        let max_depth = params.contact.w;
        let max_clear = max(clear_a, clear_b);
        let search = max(max_clear, max_depth);
        let search2 = search * search;
        let pad = max_clear + 1e-4;
        let q_lo = min(min(a, b), min(prev_a, prev_b)) - vec3f(pad);
        let q_hi = max(max(a, b), max(prev_a, prev_b)) + vec3f(pad);
        let tri_off = params.offsets.z;
        let vert_off = params.offsets.w;

        var pierced = false;
        var pierce_min = 1.0;
        var pierce_max = 0.0;
        var best_prox = SegContactHit(1e6, 0.5, vec3f(0.0), vec3f(0.0));
        var best_swept = SegContactHit(1e6, 0.5, vec3f(0.0), vec3f(0.0));
        var best_cut_dist2 = search2;
        var best_cut = SegContactHit(1e6, 0.5, vec3f(0.0), vec3f(0.0));
        var has_cut = false;
        var best_face_s = 0.5;
        var best_face_n = vec3f(0.0, 0.0, 1.0);
        var best_face_v = vec3f(0.0);

        var idx = 0u;
        while idx != BVH_NONE {
            let n_lo = mesh_data[idx * 2u];
            let n_hi = mesh_data[idx * 2u + 1u];
            let esc = bitcast<u32>(n_lo.w);
            let tri = bitcast<u32>(n_hi.w);
            if n_lo.x > q_hi.x || n_lo.y > q_hi.y || n_lo.z > q_hi.z ||
               n_hi.x < q_lo.x || n_hi.y < q_lo.y || n_hi.z < q_lo.z {
                idx = esc;
                continue;
            }
            if tri == BVH_NONE {
                idx += 1u;
                continue;
            }
            idx = esc;

            let td = mesh_data[tri_off + tri];
            let i0 = bitcast<u32>(td.x);
            let i1 = bitcast<u32>(td.y);
            let i2 = bitcast<u32>(td.z);
            let double_sided = (bitcast<u32>(td.w) & TRI_DOUBLE_SIDED) != 0u;

            let pa0 = mesh_data[vert_off + i0 * 3u].xyz;
            let pa1 = mesh_data[vert_off + i0 * 3u + 1u].xyz;
            let n0 = mesh_data[vert_off + i0 * 3u + 2u].xyz;
            let pb0 = mesh_data[vert_off + i1 * 3u].xyz;
            let pb1 = mesh_data[vert_off + i1 * 3u + 1u].xyz;
            let n1 = mesh_data[vert_off + i1 * 3u + 2u].xyz;
            let pc0 = mesh_data[vert_off + i2 * 3u].xyz;
            let pc1 = mesh_data[vert_off + i2 * 3u + 1u].xyz;
            let n2 = mesh_data[vert_off + i2 * 3u + 2u].xyz;

            let v0 = mix(pa0, pa1, t1);
            let v1 = mix(pb0, pb1, t1);
            let v2 = mix(pc0, pc1, t1);
            let raw_n = cross(v1 - v0, v2 - v0);
            if dot(raw_n, raw_n) < 1e-24 {
                continue;
            }
            let fn_cur = normalize(raw_n);
            let v0_p = mix(pa0, pa1, t0);
            let v1_p = mix(pb0, pb1, t0);
            let v2_p = mix(pc0, pc1, t0);

            let sh = seg_intersects_tri(a, b, v0, v1, v2);
            if sh >= 0.0 {
                pierced = true;
                pierce_min = min(pierce_min, sh);
                pierce_max = max(pierce_max, sh);
                best_face_s = sh;
                best_face_n = fn_cur;
                best_face_v = ((pa1 - pa0) + (pb1 - pb0) + (pc1 - pc0)) * (inv_dt / 3.0);
            }

            for (var ei = 0u; ei < 3u; ei++) {
                var e0 = v0; var e1 = v1;
                var e0_p = v0_p; var e1_p = v1_p;
                var ea0 = pa0; var ea1 = pa1;
                var eb0 = pb0; var eb1 = pb1;
                var ne0 = n0; var ne1 = n1;
                if ei == 1u {
                    e0 = v1; e1 = v2; e0_p = v1_p; e1_p = v2_p;
                    ea0 = pb0; ea1 = pb1; eb0 = pc0; eb1 = pc1; ne0 = n1; ne1 = n2;
                } else if ei == 2u {
                    e0 = v2; e1 = v0; e0_p = v2_p; e1_p = v0_p;
                    ea0 = pc0; ea1 = pc1; eb0 = pa0; eb1 = pa1; ne0 = n2; ne1 = n0;
                }
                let sp = closest_points_segments(a, b, e0, e1);
                let diff = sp.cp - sp.cq;
                let dist2 = dot(diff, diff);
                if dist2 >= search2 {
                    continue;
                }
                let dist = sqrt(dist2);
                let clear = mix(clear_a, clear_b, sp.s);
                let en = safe_unit(mix(ne0, ne1, sp.t), fn_cur);
                let vel = ((ea1 - ea0) * (1.0 - sp.t) + (eb1 - eb0) * sp.t) * inv_dt;
                let prev_cp = mix(prev_a, prev_b, sp.s);
                let prev_cq = mix(e0_p, e1_p, sp.t);
                let prev_diff = prev_cp - prev_cq;

                if dist < clear {
                    var signed_d = dist;
                    var nrm = en;
                    if double_sided {
                        let ref_dir = safe_unit(prev_diff, en);
                        let same = dot(diff, ref_dir) >= 0.0;
                        if dist > 1e-7 {
                            nrm = select(-diff / dist, diff / dist, same);
                        } else {
                            nrm = ref_dir;
                        }
                        signed_d = select(-dist, dist, same);
                    } else {
                        let inside = dot(diff, en) < 0.0 && dot(diff, fn_cur) < 0.0;
                        if dist > 1e-7 {
                            nrm = select(diff / dist, -diff / dist, inside);
                        } else {
                            nrm = en;
                        }
                        signed_d = select(dist, -dist, inside);
                    }
                    let gap = signed_d - clear;
                    if gap < best_prox.gap {
                        best_prox = SegContactHit(gap, sp.s, nrm, vel);
                    }
                }

                if sp.s > 1e-3 && sp.s < 1.0 - 1e-3 {
                    let d_prev_en = dot(prev_diff, en);
                    let d_curr_en = dot(diff, en);
                    var crossed = false;
                    if double_sided {
                        crossed = (d_prev_en > 1e-6 && d_curr_en < 0.0) || (d_prev_en < -1e-6 && d_curr_en > 0.0);
                    } else {
                        crossed = d_prev_en >= -1e-5 && d_curr_en < 0.0 && dot(diff, fn_cur) < 0.0;
                    }
                    if crossed {
                        let denom = d_prev_en - d_curr_en;
                        if abs(denom) > 1e-12 {
                            let frac = clamp(d_prev_en / denom, 0.0, 1.0);
                            let mid_diff = mix(prev_diff, diff, frac);
                            let cp_r = clear + 1e-4;
                            if dot(mid_diff, mid_diff) <= cp_r * cp_r {
                                let side = select(1.0, -1.0, double_sided && d_prev_en < 0.0);
                                var nrm = en * side;
                                if dist > 1e-7 && dot(-diff, en * side) > 0.0 {
                                    nrm = -diff / dist;
                                }
                                let gap = -dist - clear;
                                if gap < best_swept.gap {
                                    best_swept = SegContactHit(gap, sp.s, nrm, vel);
                                }
                            }
                        }
                    }

                    if dist2 < best_cut_dist2 && dist <= max_depth &&
                       (double_sided || (dot(diff, en) < 0.0 && dot(diff, fn_cur) < 0.0)) {
                        let nrm = select(en, -diff / dist, dist > 1e-7);
                        best_cut_dist2 = dist2;
                        best_cut = SegContactHit(-dist - clear, sp.s, nrm, vel);
                        has_cut = true;
                    }
                }
            }
        }

        if best_prox.gap < best.gap {
            best = best_prox;
        }
        if best_swept.gap < best.gap {
            best = best_swept;
        }
        if pierced {
            if has_cut && best_cut.s >= pierce_min - 0.05 && best_cut.s <= pierce_max + 0.05 {
                if best_cut.gap < best.gap {
                    best = best_cut;
                }
            } else if pierce_max > pierce_min + 1e-5 {
                let sm = 0.5 * (pierce_min + pierce_max);
                let pm = mix(a, b, sm);
                let prev_pm = mix(prev_a, prev_b, sm);
                let clear = mix(clear_a, clear_b, sm);
                let mh = query_contact(prev_pm, pm, clear, t0, t1);
                if mh.gap < best.gap {
                    best = SegContactHit(mh.gap, sm, mh.normal, mh.velocity);
                }
            } else if best.gap >= 0.0 {
                let clear = mix(clear_a, clear_b, best_face_s);
                let gap = -clear;
                if gap < best.gap {
                    best = SegContactHit(gap, best_face_s, best_face_n, best_face_v);
                }
            }
        }
    }

    return best;
}

fn project_sphere_plane(
    a: vec3f,
    p_ftl: vec3f,
    prev_p: vec3f,
    l: f32,
    n: vec3f,
    pen: f32,
    cv: vec3f,
    h: f32,
    mu_s: f32,
    mu_k: f32,
) -> vec3f {
    let c = p_ftl + n * pen;
    let d_a = dot(a - c, n);
    if abs(d_a) < l {
        let p_on = apply_coulomb(c, prev_p, cv, n, pen, h, mu_s, mu_k);
        let tang = (p_on - a) - n * dot(p_on - a, n);
        let r_t = sqrt(max(l * l - d_a * d_a, 0.0));
        return a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
    } else if d_a <= -l {
        return a + n * l;
    }
    return p_ftl;
}

fn predict_point(
    old_pos: vec3f,
    prev_parent: vec3f,
    old_vel: vec3f,
    radius: f32,
    u: f32,
    clump_id: u32,
    vel_reset: bool,
    eulerian: bool,
) -> vec3f {
    let h = params.gravity_h.w;
    var v = select(old_vel, vec3f(0.0), vel_reset);
    var acc = params.gravity_h.xyz + eval_fields(old_pos);

    if eulerian {
        let cell_size = params.interact0.x;
        let inv_cell = 1.0 / cell_size;
        let mask = params.prim_counts.w - 1u;
        let ix = i32(floor(old_pos.x * inv_cell));
        let iy = i32(floor(old_pos.y * inv_cell));
        let iz = i32(floor(old_pos.z * inv_cell));
        let base = hash_cell(ix, iy, iz, mask) * 8u;
        let rho = f32(atomicLoad(&grid[base])) / GRID_MASS_SCALE;
        if rho > 1e-4 {
            let cell_center = (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * cell_size;
            let com = cell_center + vec3f(
                f32(atomicLoad(&grid[base + 4u])),
                f32(atomicLoad(&grid[base + 5u])),
                f32(atomicLoad(&grid[base + 6u])),
            ) / (rho * GRID_POS_SCALE);
            if params.interact0.w > 0.0 {
                let v_mean = vec3f(
                    f32(atomicLoad(&grid[base + 1u])),
                    f32(atomicLoad(&grid[base + 2u])),
                    f32(atomicLoad(&grid[base + 3u])),
                ) / (rho * GRID_VEL_SCALE);
                v += (v_mean - v) * params.interact0.w;
            }
            if params.interact0.y > 0.0 && rho > params.interact0.z {
                let grad = vec3f(
                    sample_rho(ix + 1, iy, iz, mask) - sample_rho(ix - 1, iy, iz, mask),
                    sample_rho(ix, iy + 1, iz, mask) - sample_rho(ix, iy - 1, iz, mask),
                    sample_rho(ix, iy, iz + 1, mask) - sample_rho(ix, iy, iz - 1, mask),
                ) * 0.5;
                let away = safe_unit(old_pos - com, vec3f(0.0));
                var push = -grad + away * 0.5;
                let plen = length(push);
                if plen > 4.0 {
                    push *= 4.0 / plen;
                }
                acc += push * (params.interact0.y * (rho - params.interact0.z));
            }
            if params.interact1.y > 0.0 && rho > 1.0 {
                acc += (com - old_pos) * params.interact1.y;
            }
        }
        if params.interact1.x > 0.0 && clump_id < params.grid_layout.x {
            let bin = min(u32(u * f32(CLUMP_BINS)), CLUMP_BINS - 1u);
            let cb = params.grid_layout.y + (clump_id * CLUMP_BINS + bin) * 4u;
            let cm = f32(atomicLoad(&grid[cb])) / GRID_MASS_SCALE;
            if cm > 1e-4 {
                let cpos = params.center_ftl.xyz + vec3f(
                    f32(atomicLoad(&grid[cb + 1u])),
                    f32(atomicLoad(&grid[cb + 2u])),
                    f32(atomicLoad(&grid[cb + 3u])),
                ) / (cm * GRID_POS_SCALE);
                acc += (cpos - old_pos) * (params.interact1.x * u);
            }
        }
    }

    var air = params.wind_t.xyz;
    if params.turb.x > 0.0 {
        air += curl_noise_3d(old_pos * params.turb.y, params.wind_t.w * params.turb.z) * params.turb.x;
    }
    let tang = safe_unit(old_pos - prev_parent, vec3f(0.0, 0.0, -1.0));
    let rel = air - v;
    let rel_t = tang * dot(rel, tang);
    let rel_n = rel - rel_t;
    let rad = max(radius, 1e-5);
    let dv = slip_delta(rel_t, params.drag.w / rad, h) + slip_delta(rel_n, params.drag.z / rad, h);
    v = (v + dv) * params.drag.x + acc * h;
    return old_pos + v * h;
}

// ---------------------------------------------------------------------------
// Uncapped 1-thread-per-strand path (used when max_strand_len > 64)
// ---------------------------------------------------------------------------

fn aba_strand_global(start: u32, len: u32, l_ref: f32, pin: vec3f, q_root: vec4f, h2: f32) {
    let n_edges = len - 1u;
    let inv_l = 1.0 / max(l_ref, 1e-9);

    // Store x_cur in state[start + i].vel.xyz during ABA (vel was already consumed).
    state[start].vel = vec4f(pin, 0.0);
    for (var e = 0u; e < n_edges; e++) {
        let q = state[start + e].prev_quat;
        state[start + e].quat = q;
        let l = rest[start + e + 1u].rest_len;
        let xc = state[start + e].vel.xyz + qrot_z(q) * l;
        state[start + e + 1u].vel = vec4f(xc, 0.0);
    }

    for (var nit = 0u; nit < 2u; nit++) {
        var i_plus = mat3_zero();
        var s_plus = mat3_zero();
        var m_plus = mat3_zero();
        var pw_plus = vec3f(0.0);
        var pu_plus = vec3f(0.0);
        var f_cum = vec3f(0.0);

        for (var k = 0u; k < n_edges; k++) {
            let e = n_edges - 1u - k;
            let re = rest[start + e];
            let rn = rest[start + e + 1u];
            let alpha = rn.stiff.z;
            let x_star = state[start + e + 1u].pos.xyz;
            let xc1 = state[start + e + 1u].vel.xyz;
            let xc0 = state[start + e].vel.xyz;
            let d_i = (x_star - xc1) * inv_l;

            m_plus = m_plus + mat3_diag(alpha);
            let fd = d_i * alpha;
            pu_plus += fd;
            f_cum += fd;

            let r = (xc1 - xc0) * inv_l;
            let r_mat = skew3(r);
            let s_e = s_plus + r_mat * m_plus;
            var i_e = sym3(i_plus + r_mat * transpose(s_plus) - s_plus * r_mat - r_mat * m_plus * r_mat);
            let pw_e = pw_plus + cross(r, pu_plus);
            let pu_e = pu_plus;

            i_e = i_e + mat3_diag(max(re.stiff.w, 1e-6));
            let g_stiff = dot(r, f_cum);
            if g_stiff > 0.0 {
                let t_e = safe_unit(r, vec3f(0.0, 0.0, 1.0));
                i_e = i_e + (mat3_diag(1.0) - outer3(t_e, t_e)) * g_stiff;
            }

            let q_prev = select(state[start + max(e, 1u) - 1u].quat, q_root, e == 0u);
            let q_cur = state[start + e].quat;
            let theta = qlog(qmul(qconj(q_prev), q_cur));
            let dth = theta - re.omega0.xyz;
            let kb = re.stiff.x * h2;
            let kt = re.stiff.y * h2;
            let tau = qrot(q_prev, vec3f(kb * dth.x, kb * dth.y, kt * dth.z));
            let axis = qrot_z(q_prev);
            let k_mat = mat3_diag(kb) + outer3(axis, axis) * (kt - kb);

            let d_mat = inv_spd3(i_e + k_mat);
            let b = pw_e - tau;
            let sb = (start + e) * 6u;
            scratch[sb] = vec4f(d_mat[0].x, d_mat[1].y, d_mat[2].z, d_mat[1].x);
            scratch[sb + 1u] = vec4f(d_mat[2].x, d_mat[2].y, i_e[0].x, i_e[1].y);
            scratch[sb + 2u] = vec4f(i_e[2].z, i_e[1].x, i_e[2].x, i_e[2].y);
            scratch[sb + 3u] = vec4f(s_e[0], b.x);
            scratch[sb + 4u] = vec4f(s_e[1], b.y);
            scratch[sb + 5u] = vec4f(s_e[2], b.z);

            let kd = k_mat * d_mat;
            let id = i_e * d_mat;
            i_plus = sym3(kd * i_e);
            s_plus = kd * s_e;
            let st_m = transpose(s_e);
            m_plus = sym3(m_plus - st_m * (d_mat * s_e));
            m_plus[0].x = max(m_plus[0].x, 0.0);
            m_plus[1].y = max(m_plus[1].y, 0.0);
            m_plus[2].z = max(m_plus[2].z, 0.0);
            pw_plus = kd * pw_e + id * tau;
            pu_plus = pu_e - st_m * (d_mat * b);
        }

        var w_prev = vec3f(0.0);
        var u_cur = vec3f(0.0);
        var max_w = 0.0;
        for (var e = 0u; e < n_edges; e++) {
            let sb = (start + e) * 6u;
            let a0 = scratch[sb];
            let a1 = scratch[sb + 1u];
            let a2 = scratch[sb + 2u];
            let a3 = scratch[sb + 3u];
            let a4 = scratch[sb + 4u];
            let a5 = scratch[sb + 5u];
            let d_mat = unpack_sym3(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y);
            let i_e = unpack_sym3(a1.z, a1.w, a2.x, a2.y, a2.z, a2.w);
            let s_e = mat3x3f(a3.xyz, a4.xyz, a5.xyz);
            let b = vec3f(a3.w, a4.w, a5.w);
            let dtheta = d_mat * (b - i_e * w_prev - s_e * u_cur);
            let w = w_prev + dtheta;
            let r = (state[start + e + 1u].vel.xyz - state[start + e].vel.xyz) * inv_l;
            u_cur += cross(w, r);
            w_prev = w;
            scratch[sb] = vec4f(w, 0.0);
            max_w = max(max_w, length(w));
        }

        if !is_finite_f32(max_w) {
            break;
        }
        let step_scale = select(1.0, 0.75 / max_w, max_w > 0.75);
        for (var e = 0u; e < n_edges; e++) {
            let w = scratch[(start + e) * 6u].xyz * step_scale;
            let q = qnorm(qmul(qexp(w), state[start + e].quat));
            state[start + e].quat = q;
            let l = rest[start + e + 1u].rest_len;
            state[start + e + 1u].vel = vec4f(state[start + e].vel.xyz + qrot_z(q) * l, 0.0);
        }
        if max_w < 1e-6 {
            break;
        }
    }

    for (var i = 1u; i < len; i++) {
        let p = state[start + i].vel.xyz;
        state[start + i].pos = vec4f(p, state[start + i].pos.w);
        state[start + i].vel = vec4f(0.0);
    }
    state[start].vel = vec4f(0.0);
}

fn solve_strand_substep(sid: u32, t0: f32, t1: f32, vel_reset: bool, is_last: bool) -> SubDiag {
    let st = strands[sid];
    let start = st.offset;
    let len = st.len;
    let n_edges = len - 1u;
    let rt = roots[sid];
    let h = params.gravity_h.w;
    let h2 = h * h;
    let eulerian = (params.counts.w & 1u) != 0u;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    let margin = params.contact.x;
    let mu_s = params.contact.y;
    let mu_k = params.contact.z;

    let pin = mix(rt.prev_pos.xyz, rt.curr_pos.xyz, t1);
    let q_root = qnorm(mix(rt.prev_q, rt.curr_q, t1));

    state[start].prev_pos = state[start].pos;
    state[start].pos = vec4f(pin, state[start].pos.w);
    state[start].ang_vel = vec4f(0.0);

    for (var i = 1u; i < len; i++) {
        let idx = start + i;
        let r = rest[idx];
        let old_pos = state[idx].pos.xyz;
        let prev_parent = state[idx - 1u].prev_pos.xyz;
        state[idx].prev_pos = vec4f(old_pos, 0.0);
        let pred = predict_point(old_pos, prev_parent, state[idx].vel.xyz, r.radius, r.u, st.clump_id, vel_reset, eulerian);
        state[idx].pos = vec4f(pred, state[idx].pos.w);
        state[idx].vel = vec4f(0.0);
        state[idx].ang_vel = vec4f(0.0);
    }
    for (var e = 0u; e < n_edges; e++) {
        state[start + e].prev_quat = state[start + e].quat;
    }

    aba_strand_global(start, len, st.l_ref, pin, q_root, h2);

    var touched_any = false;
    if has_colliders {
        for (var i = 1u; i < len; i++) {
            let idx = start + i;
            let clear = rest[idx].radius + margin;
            let prev_p = state[idx].prev_pos.xyz;
            let cur_p = state[idx].pos.xyz;
            let hit = query_contact(prev_p, cur_p, clear, t0, t1);
            if hit.gap < 0.025 {
                let pd = dot(cur_p, hit.normal) - hit.gap;
                state[idx].vel = vec4f(hit.normal, pd);
                state[idx].ang_vel = vec4f(hit.velocity, 1.0);
            }
        }

        for (var it = 0u; it < params.counts.z; it++) {
            var iter_hit = false;
            for (var i = 1u; i < len; i++) {
                let idx = start + i;
                if state[idx].ang_vel.w > 0.5 {
                    let cn = state[idx].vel.xyz;
                    let pd = state[idx].vel.w;
                    var p = state[idx].pos.xyz;
                    let gap = dot(p, cn) - pd;
                    if gap < 0.0 {
                        let pen = -gap;
                        state[idx].pos = vec4f(p + cn * pen, state[idx].pos.w);
                        state[idx].prev_pos.w += pen;
                        state[idx].ang_vel.w = 2.0;
                        iter_hit = true;
                    }
                }
            }
            for (var parity = 0u; parity < 2u; parity++) {
                for (var e = parity; e < n_edges; e += 2u) {
                    let i0 = start + e;
                    let i1 = i0 + 1u;
                    let a = state[i0].pos.xyz;
                    let b = state[i1].pos.xyz;
                    let pa = state[i0].prev_pos.xyz;
                    let pb = state[i1].prev_pos.xyz;
                    let sh = query_segment_contact(pa, pb, a, b, rest[i0].radius + margin, rest[i1].radius + margin, t0, t1);
                    if sh.gap < 0.0 {
                        let pen = -sh.gap;
                        let w0 = rest[i0].inv_mass;
                        let w1 = rest[i1].inv_mass;
                        let c1 = select(sh.s, max(sh.s, 0.05), w0 == 0.0);
                        let c0 = 1.0 - c1;
                        let denom = w0 * c0 * c0 + w1 * c1 * c1;
                        if denom > 1e-12 {
                            let delta = sh.normal * (pen / denom);
                            if w0 > 0.0 {
                                let na = a + delta * (w0 * c0);
                                state[i0].pos = vec4f(na, state[i0].pos.w);
                                state[i0].prev_pos.w += pen * c0;
                                if state[i0].ang_vel.w < 0.5 {
                                    state[i0].vel = vec4f(sh.normal, dot(na, sh.normal));
                                    state[i0].ang_vel = vec4f(sh.velocity, 2.0);
                                } else if c0 > 0.1 {
                                    state[i0].ang_vel.w = 2.0;
                                }
                            }
                            if w1 > 0.0 {
                                let nb = b + delta * (w1 * c1);
                                state[i1].pos = vec4f(nb, state[i1].pos.w);
                                state[i1].prev_pos.w += pen * c1;
                                if state[i1].ang_vel.w < 0.5 {
                                    state[i1].vel = vec4f(sh.normal, dot(nb, sh.normal));
                                    state[i1].ang_vel = vec4f(sh.velocity, 2.0);
                                } else if c1 > 0.1 {
                                    state[i1].ang_vel.w = 2.0;
                                }
                            }
                            iter_hit = true;
                        }
                    }
                }
            }
            if !iter_hit {
                break;
            }
            touched_any = true;
            for (var sw = 0u; sw < 2u; sw++) {
                for (var e = 0u; e < n_edges; e += 2u) {
                    project_edge(start + e);
                }
                for (var e = 1u; e < n_edges; e += 2u) {
                    project_edge(start + e);
                }
            }
        }

        if touched_any {
            for (var i = 1u; i < len; i++) {
                let idx = start + i;
                let pen_acc = state[idx].prev_pos.w;
                if pen_acc > 0.0 && state[idx].ang_vel.w > 0.5 {
                    let pf = apply_coulomb(state[idx].pos.xyz, state[idx].prev_pos.xyz, state[idx].ang_vel.xyz, state[idx].vel.xyz, pen_acc, h, mu_s, mu_k);
                    state[idx].pos = vec4f(pf, state[idx].pos.w);
                }
            }
            for (var i = 1u; i < len; i++) {
                let idx = start + i;
                let l = rest[idx].rest_len;
                let a = state[idx - 1u].pos.xyz;
                let pa = state[idx - 1u].prev_pos.xyz;
                let pp = state[idx].prev_pos.xyz;
                var p_ftl = a + safe_unit(state[idx].pos.xyz - a, qrot_z(state[idx - 1u].quat)) * l;
                let ca = rest[idx - 1u].radius + margin;
                let cb = rest[idx].radius + margin;
                let dp_ftl = p_ftl - pp;
                let near = state[idx].ang_vel.w > 0.5 || state[idx - 1u].ang_vel.w > 0.5 || l > 0.02 || dot(dp_ftl, dp_ftl) > 0.0001;
                let n_pol = select(0u, 3u, near);
                for (var pi = 0u; pi < n_pol; pi++) {
                    var moved = false;
                    let hit = query_contact(pp, p_ftl, cb, t0, t1);
                    if hit.gap < 0.0 {
                        p_ftl = project_sphere_plane(a, p_ftl, pp, l, hit.normal, -hit.gap, hit.velocity, h, mu_s, mu_k);
                        state[idx].vel = vec4f(hit.normal, dot(p_ftl, hit.normal));
                        state[idx].ang_vel = vec4f(hit.velocity, 2.0);
                        moved = true;
                    }
                    let sh = query_segment_contact(pa, pp, a, p_ftl, ca, cb, t0, t1);
                    if sh.gap < -1e-6 && sh.s > 0.1 {
                        p_ftl = project_sphere_plane(a, p_ftl, pp, l, sh.normal, min((-sh.gap) / sh.s, l * 0.5), sh.velocity, h, mu_s, mu_k);
                        state[idx].vel = vec4f(sh.normal, dot(p_ftl, sh.normal));
                        state[idx].ang_vel = vec4f(sh.velocity, 2.0);
                        moved = true;
                    }
                    if !moved {
                        break;
                    }
                }
                state[idx].pos = vec4f(p_ftl, state[idx].pos.w);
            }
        }
    }

    state[start].vel = vec4f((pin - state[start].prev_pos.xyz) / h, 0.0);
    var max_strain = 0.0;
    var max_pen = 0.0;
    var max_disp = 0.0;
    var max_speed = 0.0;
    var contacts = 0i;
    var bad = 0i;

    for (var i = 1u; i < len; i++) {
        let idx = start + i;
        let pp = state[idx].prev_pos.xyz;
        let p = state[idx].pos.xyz;
        let parent = state[idx - 1u].pos.xyz;
        let prev_parent = state[idx - 1u].prev_pos.xyz;
        if !is_finite_v3(p) {
            bad = 1i;
        }
        var nv = (p - pp) / h;
        if state[idx].ang_vel.w > 1.5 {
            let cn = state[idx].vel.xyz;
            let cv = state[idx].ang_vel.xyz;
            let un = dot(nv - cv, cn);
            nv -= cn * un;
            contacts += 1i;
        }
        state[idx].vel = vec4f(nv, 0.0);
        let l = rest[idx].rest_len;
        max_strain = max(max_strain, abs(length(p - parent) / l - 1.0));
        max_disp = max(max_disp, length(p - pp));
        max_speed = max(max_speed, length(nv));
        if is_last && has_colliders {
            let ca = rest[idx - 1u].radius + margin;
            let cb = rest[idx].radius + margin;
            let hit = query_contact(pp, p, cb, t0, t1);
            if hit.gap < 0.0 {
                max_pen = max(max_pen, -hit.gap);
            }
            let sh = query_segment_contact(prev_parent, pp, parent, p, ca, cb, t0, t1);
            if sh.gap < 0.0 {
                max_pen = max(max_pen, -sh.gap);
            }
        }
    }

    if touched_any {
        for (var e = 0u; e < n_edges; e++) {
            let idx = start + e;
            let q_raw = state[idx].quat;
            let dir = safe_unit(state[idx + 1u].pos.xyz - state[idx].pos.xyz, qrot_z(q_raw));
            state[idx].quat = qswing_z(q_raw, dir);
        }
    }
    for (var e = 0u; e < n_edges; e++) {
        let idx = start + e;
        let w = qlog(qmul(qconj(state[idx].prev_quat), state[idx].quat)) / h;
        state[idx].ang_vel = vec4f(w, 0.0);
    }

    return SubDiag(vec4f(max_strain, max_pen, max_disp, max_speed), contacts, bad);
}

@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    let sid = id.y * (params.grid_layout.w * 64u) + id.x;
    if sid >= params.counts.x {
        return;
    }
    let doff = params.grid_layout.z;
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[doff + 6u]) != 0i {
        return;
    }
    let t0 = params.interact1.z;
    let t1 = params.interact1.w;
    let vel_reset = (params.counts.w & 2u) != 0u;
    let is_last = params.dispatch.y + 1u == params.dispatch.z;
    let self_col = (params.counts.w & 16u) != 0u;
    let sd = solve_strand_substep(sid, t0, t1, vel_reset, is_last && !self_col);
    atomicMax(&grid[doff], bitcast<i32>(max(sd.metrics.x, 0.0)));
    if !self_col {
        if is_last {
            atomicMax(&grid[doff + 1u], bitcast<i32>(max(sd.metrics.y, 0.0)));
        }
        atomicMax(&grid[doff + 2u], bitcast<i32>(max(sd.metrics.z, 0.0)));
        atomicMax(&grid[doff + 3u], bitcast<i32>(max(sd.metrics.w, 0.0)));
    }
    if sd.contacts > 0i {
        atomicAdd(&grid[doff + 4u], sd.contacts);
    }
    if sd.bad != 0i {
        atomicMax(&grid[doff + 5u], 1i);
    }
}

@compute @workgroup_size(64)
fn settle_fused(@builtin(global_invocation_id) id: vec3u) {
    let sid = id.y * (params.grid_layout.w * 64u) + id.x;
    if sid >= params.counts.x {
        return;
    }
    let max_steps = params.dispatch.w;
    let substeps = params.dispatch.z;
    let tol = params.center_ftl.w;
    let dt = params.gravity_h.w * f32(substeps);
    let do_reset = (params.counts.w & 2u) != 0u;

    var quiet = 0u;
    var done = false;
    var steps_used = 0u;
    var last_strain = 0.0;
    var last_pen = 0.0;
    var last_disp = 0.0;
    var bad = 0i;

    for (var step = 0u; step < max_steps; step++) {
        var step_strain = 0.0;
        var step_pen = 0.0;
        var step_disp = 0.0;
        var step_speed = 0.0;
        for (var k = 0u; k < substeps; k++) {
            let t0 = f32(k) / f32(substeps);
            let t1 = f32(k + 1u) / f32(substeps);
            let is_last = k + 1u == substeps;
            let sd = solve_strand_substep(sid, t0, t1, do_reset && k == 0u, is_last);
            step_strain = max(step_strain, sd.metrics.x);
            if is_last {
                step_pen = sd.metrics.y;
            }
            step_disp += sd.metrics.z;
            step_speed = max(step_speed, sd.metrics.w);
            bad = max(bad, sd.bad);
        }
        steps_used = step + 1u;
        last_strain = step_strain;
        last_pen = step_pen;
        last_disp = step_disp;
        let speed_ok = do_reset || step_speed * dt < tol * 6.0;
        if step_disp < tol && speed_ok {
            quiet += 1u;
            if steps_used >= 8u && quiet >= 3u {
                done = true;
                break;
            }
        } else {
            quiet = 0u;
        }
    }

    let st = strands[sid];
    for (var i = 0u; i < st.len; i++) {
        state[st.offset + i].vel = vec4f(0.0);
        state[st.offset + i].ang_vel = vec4f(0.0);
    }

    let doff = params.grid_layout.z;
    if bad != 0i {
        atomicMax(&grid[doff + 5u], 1i);
    }
    if !done {
        atomicAdd(&grid[doff + 8u], 1i);
    }
    atomicMax(&grid[doff + 7u], i32(steps_used));
    atomicMax(&grid[doff + 9u], bitcast<i32>(max(last_strain, 0.0)));
    atomicMax(&grid[doff + 10u], bitcast<i32>(max(last_pen, 0.0)));
    atomicMax(&grid[doff + 11u], bitcast<i32>(max(last_disp, 0.0)));
}

// ---------------------------------------------------------------------------
// Deterministic spatial-hash Jacobi capsule-capsule strand-strand contact
// ---------------------------------------------------------------------------

@compute @workgroup_size(128)
fn seg_hash_build(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.y * (params.dispatch.x * 128u) + id.x;
    if idx >= params.counts.y {
        return;
    }
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[params.grid_layout.z + 6u]) != 0i {
        return;
    }
    let sid = bitcast<u32>(state[idx].pos.w);
    let st = strands[sid];
    let next_off = params.self_layout.y;
    if idx + 1u >= st.offset + st.len {
        atomicStore(&grid[next_off + idx], 0i);
        return;
    }
    let inv_cell = 1.0 / params.self_col.x;
    let mask = params.prim_counts.w - 1u;
    let mid = (state[idx].pos.xyz + state[idx + 1u].pos.xyz + state[idx].prev_pos.xyz + state[idx + 1u].prev_pos.xyz) * 0.25;
    let ix = i32(floor(mid.x * inv_cell));
    let iy = i32(floor(mid.y * inv_cell));
    let iz = i32(floor(mid.z * inv_cell));
    let bucket = params.self_layout.x + hash_cell(ix, iy, iz, mask);
    let prev = atomicExchange(&grid[bucket], i32(idx + 1u));
    atomicStore(&grid[next_off + idx], prev);
}

fn eff_inv_mass(idx: u32, m_scale: f32, h2: f32) -> f32 {
    let r = rest[idx];
    if r.inv_mass == 0.0 {
        return 0.0;
    }
    let m_eff = max(r.stiff.z * m_scale, 1e-20) * (1.0 + h2 * r.omega0.w);
    return 1.0 / m_eff;
}

fn acc_contact_delta(acc_off: u32, v: u32, dv: vec3f, weight: f32) {
    let wi = i32(max(round(weight * CONTACT_WEIGHT_SCALE), 1.0));
    let wf = f32(wi) / CONTACT_WEIGHT_SCALE;
    let base = acc_off + v * 4u;
    let c = clamp(dv * wf, vec3f(-1.0), vec3f(1.0));
    atomicAdd(&grid[base], i32(round(c.x * CONTACT_DELTA_SCALE)));
    atomicAdd(&grid[base + 1u], i32(round(c.y * CONTACT_DELTA_SCALE)));
    atomicAdd(&grid[base + 2u], i32(round(c.z * CONTACT_DELTA_SCALE)));
    atomicAdd(&grid[base + 3u], wi);
}

@compute @workgroup_size(128)
fn seg_contact_solve(@builtin(global_invocation_id) id: vec3u) {
    let ia = id.y * (params.dispatch.x * 128u) + id.x;
    if ia >= params.counts.y {
        return;
    }
    let doff = params.grid_layout.z;
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[doff + 6u]) != 0i {
        return;
    }
    let sid_a = bitcast<u32>(state[ia].pos.w);
    let st_a = strands[sid_a];
    if ia + 1u >= st_a.offset + st_a.len {
        return;
    }
    let inv_cell = 1.0 / params.self_col.x;
    let cr = params.self_col.y;
    let mask = params.prim_counts.w - 1u;
    let head_off = params.self_layout.x;
    let next_off = params.self_layout.y;
    let acc_off = params.self_layout.z;
    let mu_s = params.contact.y;
    let mu_k = params.contact.z;
    let h = params.gravity_h.w;
    let h2 = h * h;

    let a0 = state[ia].pos.xyz;
    let a1 = state[ia + 1u].pos.xyz;
    let pa0 = state[ia].prev_pos.xyz;
    let pa1 = state[ia + 1u].prev_pos.xyz;
    let ra0 = max(rest[ia].radius, cr);
    let ra1 = max(rest[ia + 1u].radius, cr);
    let max_ra = max(ra0, ra1);
    let a_lo = min(min(a0, a1), min(pa0, pa1)) - vec3f(max_ra + 1e-5);
    let a_hi = max(max(a0, a1), max(pa0, pa1)) + vec3f(max_ra + 1e-5);
    let wa0_raw = eff_inv_mass(ia, st_a.pad1, h2);
    let wa1_raw = eff_inv_mass(ia + 1u, st_a.pad1, h2);

    let mid = (a0 + a1 + pa0 + pa1) * 0.25;
    let ix = i32(floor(mid.x * inv_cell));
    let iy = i32(floor(mid.y * inv_cell));
    let iz = i32(floor(mid.z * inv_cell));
    var hits = 0i;

    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let cx = ix + dx;
                let cy = iy + dy;
                let cz = iz + dz;
                let bucket = head_off + hash_cell(cx, cy, cz, mask);
                var cur = atomicLoad(&grid[bucket]);
                while cur > 0i {
                    let ib = u32(cur - 1i);
                    cur = atomicLoad(&grid[next_off + ib]);
                    if ib <= ia {
                        continue;
                    }
                    let sid_b = bitcast<u32>(state[ib].pos.w);
                    if sid_a == sid_b && ib - ia <= 2u {
                        continue;
                    }
                    let b0 = state[ib].pos.xyz;
                    let b1 = state[ib + 1u].pos.xyz;
                    let pb0 = state[ib].prev_pos.xyz;
                    let pb1 = state[ib + 1u].prev_pos.xyz;
                    let mid_b = (b0 + b1 + pb0 + pb1) * 0.25;
                    if i32(floor(mid_b.x * inv_cell)) != cx ||
                       i32(floor(mid_b.y * inv_cell)) != cy ||
                       i32(floor(mid_b.z * inv_cell)) != cz {
                        continue;
                    }
                    let rb0 = max(rest[ib].radius, cr);
                    let rb1 = max(rest[ib + 1u].radius, cr);
                    let max_rb = max(rb0, rb1);
                    let b_lo = min(min(b0, b1), min(pb0, pb1)) - vec3f(max_rb);
                    let b_hi = max(max(b0, b1), max(pb0, pb1)) + vec3f(max_rb);
                    if a_hi.x < b_lo.x || a_lo.x > b_hi.x ||
                       a_hi.y < b_lo.y || a_lo.y > b_hi.y ||
                       a_hi.z < b_lo.z || a_lo.z > b_hi.z {
                        continue;
                    }

                    let sp = closest_points_segments(a0, a1, b0, b1);
                    let sp0 = closest_points_segments(pa0, pa1, pb0, pb1);
                    let min_d = mix(ra0, ra1, sp.s) + mix(rb0, rb1, sp.t);
                    let d_curr = sp.cp - sp.cq;
                    let d_prev0 = sp0.cp - sp0.cq;

                    var pen = 0.0;
                    var n = vec3f(0.0, 0.0, 1.0);
                    var hit = false;
                    let da0 = pa1 - pa0;
                    let db0 = pb1 - pb0;
                    let da1 = a1 - a0;
                    let db1 = b1 - b0;
                    let m0 = cross(da0, db0);
                    let m1 = cross(da1, db1);
                    let lp0 = dot(da0, da0) * dot(db0, db0);
                    let lp1 = dot(da1, da1) * dot(db1, db1);
                    if dot(m0, m0) > 1e-8 * lp0 && dot(m1, m1) > 1e-8 * lp1 {
                        var u0 = normalize(m0);
                        var u1 = normalize(m1);
                        if dot(u0, u1) < 0.0 {
                            u1 = -u1;
                        }
                        var h0 = dot(d_prev0, u0);
                        if h0 < 0.0 {
                            u0 = -u0;
                            u1 = -u1;
                            h0 = -h0;
                        }
                        let h1 = dot(d_curr, u1);
                        if h0 > 1e-9 && h1 < 0.0 {
                            let tau = clamp(h0 / (h0 - h1), 0.0, 1.0);
                            let spm = closest_points_segments(mix(pa0, a0, tau), mix(pa1, a1, tau), mix(pb0, b0, tau), mix(pb1, b1, tau));
                            let pad_m = mix(ra0, ra1, spm.s) + mix(rb0, rb1, spm.t) + 1e-5;
                            let dm = spm.cp - spm.cq;
                            var crossed = dot(dm, dm) <= pad_m * pad_m;
                            if !crossed {
                                let um = safe_unit(mix(u0, u1, tau), u1);
                                let hm = dot(dm, um);
                                let tau2 = clamp(
                                    select(
                                        tau * h0 / max(h0 - hm, 1e-12),
                                        tau + (1.0 - tau) * hm / max(hm - h1, 1e-12),
                                        hm > 0.0,
                                    ),
                                    0.0,
                                    1.0,
                                );
                                let spm2 = closest_points_segments(mix(pa0, a0, tau2), mix(pa1, a1, tau2), mix(pb0, b0, tau2), mix(pb1, b1, tau2));
                                let pad_m2 = mix(ra0, ra1, spm2.s) + mix(rb0, rb1, spm2.t) + 1e-5;
                                let dm2 = spm2.cp - spm2.cq;
                                crossed = dot(dm2, dm2) <= pad_m2 * pad_m2;
                            }
                            if crossed {
                                n = u1;
                                pen = min_d - h1;
                                hit = pen > 0.0;
                            }
                        }
                    } else if dot(d_prev0, d_curr) < 0.0 {
                        let np_dir = safe_unit(d_prev0, vec3f(0.0, 0.0, 1.0));
                        let h0 = dot(d_prev0, np_dir);
                        let h1 = dot(d_curr, np_dir);
                        if h0 > 1e-9 && h1 < 0.0 {
                            let tau = clamp(h0 / (h0 - h1), 0.0, 1.0);
                            let spm = closest_points_segments(mix(pa0, a0, tau), mix(pa1, a1, tau), mix(pb0, b0, tau), mix(pb1, b1, tau));
                            let pad_m = mix(ra0, ra1, spm.s) + mix(rb0, rb1, spm.t) + 1e-5;
                            let dm = spm.cp - spm.cq;
                            if dot(dm, dm) <= pad_m * pad_m {
                                n = np_dir;
                                pen = min_d - h1;
                                hit = pen > 0.0;
                            }
                        }
                    }
                    if !hit {
                        let dist2 = dot(d_curr, d_curr);
                        if dist2 < min_d * min_d {
                            if dot(d_prev0, d_prev0) > 1e-16 && dot(d_prev0, d_curr) < 0.0 {
                                n = safe_unit(d_prev0, vec3f(0.0, 0.0, 1.0));
                                pen = min_d - dot(d_curr, n);
                            } else {
                                let dist = sqrt(dist2);
                                n = select(safe_unit(d_prev0, vec3f(0.0, 0.0, 1.0)), d_curr / dist, dist > 1e-8);
                                pen = min_d - dist;
                            }
                            hit = pen > 0.0;
                        }
                    }
                    if !hit {
                        continue;
                    }

                    let st_b = strands[sid_b];
                    let wb0_raw = eff_inv_mass(ib, st_b.pad1, h2);
                    let wb1_raw = eff_inv_mass(ib + 1u, st_b.pad1, h2);
                    let w_max = max(max(wa0_raw, wa1_raw), max(wb0_raw, wb1_raw));
                    if w_max <= 0.0 {
                        continue;
                    }
                    let inv_wm = 1.0 / w_max;
                    let wa0 = wa0_raw * inv_wm;
                    let wa1 = wa1_raw * inv_wm;
                    let wb0 = wb0_raw * inv_wm;
                    let wb1 = wb1_raw * inv_wm;
                    let ca0 = 1.0 - sp.s;
                    let ca1 = sp.s;
                    let cb0 = 1.0 - sp.t;
                    let cb1 = sp.t;
                    let denom = wa0 * ca0 * ca0 + wa1 * ca1 * ca1 + wb0 * cb0 * cb0 + wb1 * cb1 * cb1;
                    if denom <= 1e-12 {
                        continue;
                    }
                    let d_prev = mix(pa0, pa1, sp.s) - mix(pb0, pb1, sp.t);
                    let rel = d_curr - d_prev;
                    let rel_t = rel - n * dot(rel, n);
                    let rt_len = length(rel_t);
                    var fric = vec3f(0.0);
                    if rt_len > 1e-12 {
                        if rt_len <= mu_s * pen {
                            fric = -rel_t;
                        } else {
                            fric = -rel_t * min(mu_k * pen / rt_len, 1.0);
                        }
                    }
                    let dp = (n * pen + fric) / denom;
                    if wa0 > 0.0 && ca0 > 1e-5 {
                        acc_contact_delta(acc_off, ia, dp * (wa0 * ca0), ca0);
                    }
                    if wa1 > 0.0 && ca1 > 1e-5 {
                        acc_contact_delta(acc_off, ia + 1u, dp * (wa1 * ca1), ca1);
                    }
                    if wb0 > 0.0 && cb0 > 1e-5 {
                        acc_contact_delta(acc_off, ib, -dp * (wb0 * cb0), cb0);
                    }
                    if wb1 > 0.0 && cb1 > 1e-5 {
                        acc_contact_delta(acc_off, ib + 1u, -dp * (wb1 * cb1), cb1);
                    }
                    hits += 1i;
                }
            }
        }
    }
    if hits > 0i {
        atomicAdd(&grid[doff + 4u], hits);
    }
}

@compute @workgroup_size(128)
fn seg_contact_apply(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.y * (params.dispatch.x * 128u) + id.x;
    if idx >= params.counts.y {
        return;
    }
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[params.grid_layout.z + 6u]) != 0i {
        return;
    }
    let base = params.self_layout.z + idx * 4u;
    let wsum = atomicLoad(&grid[base + 3u]);
    if wsum <= 0i || rest[idx].inv_mass == 0.0 {
        return;
    }
    let inv = CONTACT_WEIGHT_SCALE / (CONTACT_DELTA_SCALE * f32(wsum));
    let delta = vec3f(
        f32(atomicLoad(&grid[base])) * inv,
        f32(atomicLoad(&grid[base + 1u])) * inv,
        f32(atomicLoad(&grid[base + 2u])) * inv,
    );
    var p = state[idx].pos.xyz + delta;
    let prev_p = state[idx].prev_pos.xyz;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    var clamped = false;
    var cn = vec3f(0.0);
    var cv = vec3f(0.0);
    if has_colliders {
        let clear = rest[idx].radius + params.contact.x;
        let hit = query_contact(prev_p, p, clear, params.interact1.z, params.interact1.w);
        if hit.gap < 0.0 {
            p += hit.normal * (-hit.gap);
            clamped = true;
            cn = hit.normal;
            cv = hit.velocity;
        }
    }
    state[idx].pos = vec4f(p, state[idx].pos.w);
    var nv = (p - prev_p) / params.gravity_h.w;
    if clamped {
        nv -= cn * dot(nv - cv, cn);
    }
    state[idx].vel = vec4f(nv, 0.0);
}

@compute @workgroup_size(64)
fn seg_contact_ftl(@builtin(global_invocation_id) id: vec3u) {
    let sid = id.y * (params.self_layout.w * 64u) + id.x;
    if sid >= params.counts.x {
        return;
    }
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[params.grid_layout.z + 6u]) != 0i {
        return;
    }
    let st = strands[sid];
    let start = st.offset;
    let len = st.len;
    let acc_off = params.self_layout.z;
    var touched = false;
    for (var i = 1u; i < len; i++) {
        if atomicLoad(&grid[acc_off + (start + i) * 4u + 3u]) > 0i {
            touched = true;
            break;
        }
    }
    if !touched {
        return;
    }
    let h = params.gravity_h.w;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    let t0 = params.interact1.z;
    let t1 = params.interact1.w;
    for (var i = 1u; i < len; i++) {
        let idx = start + i;
        let l = rest[idx].rest_len;
        let a = state[idx - 1u].pos.xyz;
        let p = state[idx].pos.xyz;
        let fb = qrot_z(state[idx - 1u].quat);
        var pf = a + safe_unit(p - a, fb) * l;
        let prev_p = state[idx].prev_pos.xyz;
        var clamped = false;
        var cn = vec3f(0.0);
        var cv = vec3f(0.0);
        if has_colliders {
            let clear = rest[idx].radius + params.contact.x;
            let hit = query_contact(prev_p, pf, clear, t0, t1);
            if hit.gap < 0.0 {
                pf += hit.normal * (-hit.gap);
                clamped = true;
                cn = hit.normal;
                cv = hit.velocity;
            }
        }
        state[idx].pos = vec4f(pf, state[idx].pos.w);
        var nv = (pf - prev_p) / h;
        if clamped {
            nv -= cn * dot(nv - cv, cn);
        }
        state[idx].vel = vec4f(nv, 0.0);
    }
}

@compute @workgroup_size(128)
fn seg_contact_align(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.y * (params.dispatch.x * 128u) + id.x;
    if idx >= params.counts.y {
        return;
    }
    let doff = params.grid_layout.z;
    if (params.counts.w & 8u) != 0u && atomicLoad(&grid[doff + 6u]) != 0i {
        return;
    }
    let sid = bitcast<u32>(state[idx].pos.w);
    let st = strands[sid];
    if idx + 1u >= st.offset + st.len {
        return;
    }
    let a = state[idx].pos.xyz;
    let b = state[idx + 1u].pos.xyz;
    let q_raw = state[idx].quat;
    state[idx].quat = qswing_z(q_raw, safe_unit(b - a, qrot_z(q_raw)));
    let prev_b = state[idx + 1u].prev_pos.xyz;
    let disp = length(b - prev_b);
    let speed = length(state[idx + 1u].vel.xyz);
    atomicMax(&grid[doff + 2u], bitcast<i32>(max(disp, 0.0)));
    atomicMax(&grid[doff + 3u], bitcast<i32>(max(speed, 0.0)));

    let is_last = params.dispatch.y + 1u == params.dispatch.z;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    if is_last && has_colliders {
        let t0 = params.interact1.z;
        let t1 = params.interact1.w;
        let ca = rest[idx].radius + params.contact.x;
        let cb = rest[idx + 1u].radius + params.contact.x;
        let hit = query_contact(prev_b, b, cb, t0, t1);
        var pen = max(0.0, -hit.gap);
        let sh = query_segment_contact(state[idx].prev_pos.xyz, prev_b, a, b, ca, cb, t0, t1);
        pen = max(pen, -sh.gap);
        if pen > 0.0 {
            atomicMax(&grid[doff + 1u], bitcast<i32>(pen));
        }
    }
}

// GPU-side convergence gate for coupled single-submission settle.
@compute @workgroup_size(1)
fn settle_check() {
    let doff = params.grid_layout.z;
    if atomicLoad(&grid[doff + 6u]) != 0i {
        return;
    }
    let substeps = f32(params.dispatch.z);
    let dt = params.gravity_h.w * substeps;
    let tol = params.center_ftl.w;
    let do_reset = (params.counts.w & 2u) != 0u;

    let strain_bits = atomicLoad(&grid[doff]);
    let pen_bits = atomicLoad(&grid[doff + 1u]);
    let max_sub_disp = bitcast<f32>(atomicLoad(&grid[doff + 2u]));
    let max_speed = bitcast<f32>(atomicLoad(&grid[doff + 3u]));
    let step_disp = max_sub_disp * substeps;

    let steps = atomicAdd(&grid[doff + 7u], 1i) + 1i;
    atomicStore(&grid[doff + 9u], strain_bits);
    atomicStore(&grid[doff + 10u], pen_bits);
    atomicStore(&grid[doff + 11u], bitcast<i32>(max(step_disp, 0.0)));

    let speed_ok = do_reset || max_speed * dt < tol * 6.0;
    if step_disp < tol && speed_ok {
        let q = atomicAdd(&grid[doff + 8u], 1i) + 1i;
        if steps >= 8i && q >= 3i {
            atomicStore(&grid[doff + 6u], 1i);
        }
    } else {
        atomicStore(&grid[doff + 8u], 0i);
    }

    atomicStore(&grid[doff], 0i);
    atomicStore(&grid[doff + 1u], 0i);
    atomicStore(&grid[doff + 2u], 0i);
    atomicStore(&grid[doff + 3u], 0i);
}

@compute @workgroup_size(128)
fn zero_vel(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.y * (params.dispatch.x * 128u) + id.x;
    if idx >= params.counts.y {
        return;
    }
    state[idx].vel = vec4f(0.0);
    state[idx].ang_vel = vec4f(0.0);
}

// ---------------------------------------------------------------------------
// Shared-memory fast path: 1 workgroup (64 lanes) per strand for len <= 64.
// 15 * 64 * 16 + 16 = 15,376 bytes (< 16,384 default wgpu limit).
// ---------------------------------------------------------------------------

var<workgroup> wg_pos: array<vec4f, 64>;
var<workgroup> wg_prev_pos: array<vec4f, 64>;
var<workgroup> wg_vel: array<vec4f, 64>;
var<workgroup> wg_quat: array<vec4f, 64>;
var<workgroup> wg_prev_quat: array<vec4f, 64>;
var<workgroup> wg_ang_vel: array<vec4f, 64>;
var<workgroup> wg_rest: array<vec4f, 64>;   // x=rest_len, y=radius, z=inv_mass, w=u
var<workgroup> wg_omega0: array<vec4f, 64>; // xyz=theta0
var<workgroup> wg_stiff: array<vec4f, 64>;  // x=kb_n, y=kt_n, z=m_n, w=i_rot_n
var<workgroup> wg_red: array<vec4f, 64>;    // also reused as aba5 during ABA
var<workgroup> wg_aba0: array<vec4f, 64>;
var<workgroup> wg_aba1: array<vec4f, 64>;
var<workgroup> wg_aba2: array<vec4f, 64>;
var<workgroup> wg_aba3: array<vec4f, 64>;
var<workgroup> wg_aba4: array<vec4f, 64>;
var<workgroup> wg_ctrl: u32;
var<workgroup> wg_hit: atomic<u32>;
var<workgroup> wg_contacts: atomic<i32>;
var<workgroup> wg_bad: atomic<i32>;

fn wg_aba_strand(len: u32, l_ref: f32, pin: vec3f, q_root: vec4f, h2: f32) {
    let n_edges = len - 1u;
    let inv_l = 1.0 / max(l_ref, 1e-9);

    wg_vel[0] = vec4f(pin, 0.0);
    for (var e = 0u; e < n_edges; e++) {
        let q = wg_prev_quat[e];
        wg_quat[e] = q;
        wg_vel[e + 1u] = vec4f(wg_vel[e].xyz + qrot_z(q) * wg_rest[e + 1u].x, 0.0);
    }

    for (var nit = 0u; nit < 2u; nit++) {
        var i_plus = mat3_zero();
        var s_plus = mat3_zero();
        var m_plus = mat3_zero();
        var pw_plus = vec3f(0.0);
        var pu_plus = vec3f(0.0);
        var f_cum = vec3f(0.0);

        for (var k = 0u; k < n_edges; k++) {
            let e = n_edges - 1u - k;
            let se_st = wg_stiff[e];
            let alpha = wg_stiff[e + 1u].z;
            let x_star = wg_pos[e + 1u].xyz;
            let xc1 = wg_vel[e + 1u].xyz;
            let xc0 = wg_vel[e].xyz;
            let d_i = (x_star - xc1) * inv_l;

            m_plus = m_plus + mat3_diag(alpha);
            let fd = d_i * alpha;
            pu_plus += fd;
            f_cum += fd;

            let r = (xc1 - xc0) * inv_l;
            let r_mat = skew3(r);
            let s_e = s_plus + r_mat * m_plus;
            var i_e = sym3(i_plus + r_mat * transpose(s_plus) - s_plus * r_mat - r_mat * m_plus * r_mat);
            let pw_e = pw_plus + cross(r, pu_plus);
            let pu_e = pu_plus;

            i_e = i_e + mat3_diag(max(se_st.w, 1e-6));
            let g_stiff = dot(r, f_cum);
            if g_stiff > 0.0 {
                let t_e = safe_unit(r, vec3f(0.0, 0.0, 1.0));
                i_e = i_e + (mat3_diag(1.0) - outer3(t_e, t_e)) * g_stiff;
            }

            let q_prev = select(wg_quat[max(e, 1u) - 1u], q_root, e == 0u);
            let q_cur = wg_quat[e];
            let theta = qlog(qmul(qconj(q_prev), q_cur));
            let dth = theta - wg_omega0[e].xyz;
            let kb = se_st.x * h2;
            let kt = se_st.y * h2;
            let tau = qrot(q_prev, vec3f(kb * dth.x, kb * dth.y, kt * dth.z));
            let axis = qrot_z(q_prev);
            let k_mat = mat3_diag(kb) + outer3(axis, axis) * (kt - kb);

            let d_mat = inv_spd3(i_e + k_mat);
            let b = pw_e - tau;
            wg_aba0[e] = vec4f(d_mat[0].x, d_mat[1].y, d_mat[2].z, d_mat[1].x);
            wg_aba1[e] = vec4f(d_mat[2].x, d_mat[2].y, i_e[0].x, i_e[1].y);
            wg_aba2[e] = vec4f(i_e[2].z, i_e[1].x, i_e[2].x, i_e[2].y);
            wg_aba3[e] = vec4f(s_e[0], b.x);
            wg_aba4[e] = vec4f(s_e[1], b.y);
            wg_red[e] = vec4f(s_e[2], b.z);

            let kd = k_mat * d_mat;
            let id = i_e * d_mat;
            i_plus = sym3(kd * i_e);
            s_plus = kd * s_e;
            let st_m = transpose(s_e);
            m_plus = sym3(m_plus - st_m * (d_mat * s_e));
            m_plus[0].x = max(m_plus[0].x, 0.0);
            m_plus[1].y = max(m_plus[1].y, 0.0);
            m_plus[2].z = max(m_plus[2].z, 0.0);
            pw_plus = kd * pw_e + id * tau;
            pu_plus = pu_e - st_m * (d_mat * b);
        }

        var w_prev = vec3f(0.0);
        var u_cur = vec3f(0.0);
        var max_w = 0.0;
        for (var e = 0u; e < n_edges; e++) {
            let a0 = wg_aba0[e];
            let a1 = wg_aba1[e];
            let a2 = wg_aba2[e];
            let a3 = wg_aba3[e];
            let a4 = wg_aba4[e];
            let a5 = wg_red[e];
            let d_mat = unpack_sym3(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y);
            let i_e = unpack_sym3(a1.z, a1.w, a2.x, a2.y, a2.z, a2.w);
            let s_e = mat3x3f(a3.xyz, a4.xyz, a5.xyz);
            let b = vec3f(a3.w, a4.w, a5.w);
            let dtheta = d_mat * (b - i_e * w_prev - s_e * u_cur);
            let w = w_prev + dtheta;
            let r = (wg_vel[e + 1u].xyz - wg_vel[e].xyz) * inv_l;
            u_cur += cross(w, r);
            w_prev = w;
            wg_aba0[e] = vec4f(w, 0.0);
            max_w = max(max_w, length(w));
        }

        if !is_finite_f32(max_w) {
            break;
        }
        let step_scale = select(1.0, 0.75 / max_w, max_w > 0.75);
        for (var e = 0u; e < n_edges; e++) {
            let w = wg_aba0[e].xyz * step_scale;
            let q = qnorm(qmul(qexp(w), wg_quat[e]));
            wg_quat[e] = q;
            wg_vel[e + 1u] = vec4f(wg_vel[e].xyz + qrot_z(q) * wg_rest[e + 1u].x, 0.0);
        }
        if max_w < 1e-6 {
            break;
        }
    }

    for (var j = 1u; j < len; j++) {
        wg_pos[j] = vec4f(wg_vel[j].xyz, wg_pos[j].w);
        wg_vel[j] = vec4f(0.0);
    }
    wg_vel[0] = vec4f(0.0);
}

fn wg_project_edge(e: u32) {
    let l = wg_rest[e + 1u].x;
    let w0 = wg_rest[e].z;
    let w1 = wg_rest[e + 1u].z;
    let wsum = w0 + w1;
    if wsum <= 0.0 {
        return;
    }
    let x0 = wg_pos[e].xyz;
    let x1 = wg_pos[e + 1u].xyz;
    let d = x1 - x0;
    let dist = length(d);
    if dist <= 1e-12 {
        return;
    }
    let corr = d * ((dist - l) / (dist * wsum));
    wg_pos[e] = vec4f(x0 + corr * w0, wg_pos[e].w);
    wg_pos[e + 1u] = vec4f(x1 - corr * w1, wg_pos[e + 1u].w);
}

fn wg_apply_seg_plane(e: u32, a: vec3f, b: vec3f, seg_s: f32, normal: vec3f, velocity: vec3f, pen: f32) -> bool {
    let w0 = wg_rest[e].z;
    let w1 = wg_rest[e + 1u].z;
    let c1 = select(seg_s, max(seg_s, 0.05), w0 == 0.0);
    let c0 = 1.0 - c1;
    let denom = w0 * c0 * c0 + w1 * c1 * c1;
    if denom <= 1e-12 {
        return false;
    }
    let delta = normal * (pen / denom);
    if w0 > 0.0 {
        let na = a + delta * (w0 * c0);
        wg_pos[e] = vec4f(na, wg_pos[e].w);
        wg_prev_pos[e].w += pen * c0;
        if wg_ang_vel[e].w < 0.5 {
            wg_vel[e] = vec4f(normal, dot(na, normal));
            wg_ang_vel[e] = vec4f(velocity, 2.0);
        } else if c0 > 0.1 {
            wg_ang_vel[e].w = 2.0;
        }
    }
    if w1 > 0.0 {
        let nb = b + delta * (w1 * c1);
        wg_pos[e + 1u] = vec4f(nb, wg_pos[e + 1u].w);
        wg_prev_pos[e + 1u].w += pen * c1;
        if wg_ang_vel[e + 1u].w < 0.5 {
            wg_vel[e + 1u] = vec4f(normal, dot(nb, normal));
            wg_ang_vel[e + 1u] = vec4f(velocity, 2.0);
        } else if c1 > 0.1 {
            wg_ang_vel[e + 1u].w = 2.0;
        }
    }
    return true;
}

fn wg_substep(
    i: u32,
    len: u32,
    st: Strand,
    rt: Root,
    t0: f32,
    t1: f32,
    vel_reset: bool,
    exact_pen: bool,
) -> vec4f {
    let n_edges = len - 1u;
    let h = params.gravity_h.w;
    let h2 = h * h;
    let eulerian = (params.counts.w & 1u) != 0u;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    let margin = params.contact.x;
    let mu_s = params.contact.y;
    let mu_k = params.contact.z;

    let pin = mix(rt.prev_pos.xyz, rt.curr_pos.xyz, t1);
    let q_root = qnorm(mix(rt.prev_q, rt.curr_q, t1));

    if i < len {
        wg_prev_pos[i] = vec4f(wg_pos[i].xyz, 0.0);
        wg_prev_quat[i] = wg_quat[i];
    }
    workgroupBarrier();

    // 1. Parallel prediction.
    if i == 0u {
        wg_pos[0] = vec4f(pin, wg_pos[0].w);
        wg_ang_vel[0] = vec4f(0.0);
    } else if i < len {
        let r = wg_rest[i];
        let pred = predict_point(
            wg_prev_pos[i].xyz,
            wg_prev_pos[i - 1u].xyz,
            wg_vel[i].xyz,
            r.y,
            r.w,
            st.clump_id,
            vel_reset,
            eulerian,
        );
        wg_pos[i] = vec4f(pred, wg_pos[i].w);
        wg_vel[i] = vec4f(0.0);
        wg_ang_vel[i] = vec4f(0.0);
    }
    workgroupBarrier();

    // 2. Exact O(N) coupled Implicit ABA solve in shared memory.
    if i == 0u {
        wg_aba_strand(len, st.l_ref, pin, q_root, h2);
    }
    workgroupBarrier();

    // 3. Parallel vertex + red-black segment-vs-triangle/edge collision + FTL polish.
    var touched_any = false;
    if has_colliders {
        if i >= 1u && i < len {
            let clear = wg_rest[i].y + margin;
            let cur_p = wg_pos[i].xyz;
            let hit = query_contact(wg_prev_pos[i].xyz, cur_p, clear, t0, t1);
            if hit.gap < 0.025 {
                wg_vel[i] = vec4f(hit.normal, dot(cur_p, hit.normal) - hit.gap);
                wg_ang_vel[i] = vec4f(hit.velocity, 1.0);
            }
        }
        workgroupBarrier();

        var seg_active = false;
        var seg_n = vec3f(0.0);
        var seg_v = vec3f(0.0);
        var seg_d = 0.0;
        var seg_s = 0.5;
        var seg2_active = false;
        var seg2_n = vec3f(0.0);
        var seg2_v = vec3f(0.0);
        var seg2_d = 0.0;
        var seg2_s = 0.5;
        for (var it = 0u; it < params.counts.z; it++) {
            if i == 0u {
                atomicStore(&wg_hit, 0u);
            }
            workgroupBarrier();

            var local_hit = false;
            if i >= 1u && i < len && wg_ang_vel[i].w > 0.5 {
                let cn = wg_vel[i].xyz;
                let pd = wg_vel[i].w;
                var p = wg_pos[i].xyz;
                let gap = dot(p, cn) - pd;
                if gap < 0.0 {
                    let pen = -gap;
                    wg_pos[i] = vec4f(p + cn * pen, wg_pos[i].w);
                    wg_prev_pos[i].w += pen;
                    wg_ang_vel[i].w = 2.0;
                    local_hit = true;
                }
            }
            workgroupBarrier();

            for (var par = 0u; par < 2u; par++) {
                if i < n_edges && (i & 1u) == par {
                    let a = wg_pos[i].xyz;
                    let b = wg_pos[i + 1u].xyz;
                    if it == 0u {
                        let sh = query_segment_contact(wg_prev_pos[i].xyz, wg_prev_pos[i + 1u].xyz, a, b, wg_rest[i].y + margin, wg_rest[i + 1u].y + margin, t0, t1);
                        if sh.gap < 0.0 {
                            seg_active = true;
                            seg_n = sh.normal;
                            seg_v = sh.velocity;
                            seg_s = sh.s;
                            seg_d = dot(mix(a, b, sh.s), sh.normal) - sh.gap;
                            if wg_apply_seg_plane(i, a, b, sh.s, sh.normal, sh.velocity, -sh.gap) {
                                local_hit = true;
                            }
                        }
                    } else if seg_active {
                        var ca_p = a;
                        var cb_p = b;
                        if it == 1u {
                            let sh2 = query_segment_contact(wg_prev_pos[i].xyz, wg_prev_pos[i + 1u].xyz, ca_p, cb_p, wg_rest[i].y + margin, wg_rest[i + 1u].y + margin, t0, t1);
                            if sh2.gap < 0.0 {
                                seg2_active = true;
                                seg2_n = sh2.normal;
                                seg2_v = sh2.velocity;
                                seg2_s = sh2.s;
                                seg2_d = dot(mix(ca_p, cb_p, sh2.s), sh2.normal) - sh2.gap;
                            }
                        }
                        let gap = dot(mix(ca_p, cb_p, seg_s), seg_n) - seg_d;
                        if gap < 0.0 && wg_apply_seg_plane(i, ca_p, cb_p, seg_s, seg_n, seg_v, -gap) {
                            local_hit = true;
                            ca_p = wg_pos[i].xyz;
                            cb_p = wg_pos[i + 1u].xyz;
                        }
                        if seg2_active {
                            let gap2 = dot(mix(ca_p, cb_p, seg2_s), seg2_n) - seg2_d;
                            if gap2 < 0.0 && wg_apply_seg_plane(i, ca_p, cb_p, seg2_s, seg2_n, seg2_v, -gap2) {
                                local_hit = true;
                            }
                        }
                    }
                }
                if par == 0u {
                    workgroupBarrier();
                }
            }
            if local_hit {
                atomicStore(&wg_hit, 1u);
            }
            workgroupBarrier();
            if i == 0u {
                wg_ctrl = atomicLoad(&wg_hit);
            }
            if workgroupUniformLoad(&wg_ctrl) == 0u {
                break;
            }
            touched_any = true;

            for (var sw = 0u; sw < 2u; sw++) {
                if i < n_edges && (i & 1u) == 0u {
                    wg_project_edge(i);
                }
                workgroupBarrier();
                if i < n_edges && (i & 1u) == 1u {
                    wg_project_edge(i);
                }
                workgroupBarrier();
            }
        }

        if touched_any {
            if i >= 1u && i < len {
                let pen_acc = wg_prev_pos[i].w;
                if pen_acc > 0.0 && wg_ang_vel[i].w > 0.5 {
                    let pf = apply_coulomb(wg_pos[i].xyz, wg_prev_pos[i].xyz, wg_ang_vel[i].xyz, wg_vel[i].xyz, pen_acc, h, mu_s, mu_k);
                    wg_pos[i] = vec4f(pf, wg_pos[i].w);
                }
            }
            workgroupBarrier();
            if i == 0u {
                for (var j = 1u; j < len; j++) {
                    let l = wg_rest[j].x;
                    let a = wg_pos[j - 1u].xyz;
                    let pa = wg_prev_pos[j - 1u].xyz;
                    let pp = wg_prev_pos[j].xyz;
                    var p_ftl = a + safe_unit(wg_pos[j].xyz - a, qrot_z(wg_quat[j - 1u])) * l;
                    let ca = wg_rest[j - 1u].y + margin;
                    let cb = wg_rest[j].y + margin;
                    let dp_ftl = p_ftl - pp;
                    let near = wg_ang_vel[j].w > 0.5 || wg_ang_vel[j - 1u].w > 0.5 || l > 0.02 || dot(dp_ftl, dp_ftl) > 0.0001;
                    let n_pol = select(0u, 3u, near);
                    for (var pi = 0u; pi < n_pol; pi++) {
                        var moved = false;
                        let hit = query_contact(pp, p_ftl, cb, t0, t1);
                        if hit.gap < 0.0 {
                            p_ftl = project_sphere_plane(a, p_ftl, pp, l, hit.normal, -hit.gap, hit.velocity, h, mu_s, mu_k);
                            wg_vel[j] = vec4f(hit.normal, dot(p_ftl, hit.normal));
                            wg_ang_vel[j] = vec4f(hit.velocity, 2.0);
                            moved = true;
                        }
                        let sh = query_segment_contact(pa, pp, a, p_ftl, ca, cb, t0, t1);
                        if sh.gap < -1e-6 && sh.s > 0.1 {
                            p_ftl = project_sphere_plane(a, p_ftl, pp, l, sh.normal, min((-sh.gap) / sh.s, l * 0.5), sh.velocity, h, mu_s, mu_k);
                            wg_vel[j] = vec4f(sh.normal, dot(p_ftl, sh.normal));
                            wg_ang_vel[j] = vec4f(sh.velocity, 2.0);
                            moved = true;
                        }
                        if !moved {
                            break;
                        }
                    }
                    wg_pos[j] = vec4f(p_ftl, wg_pos[j].w);
                }
            }
            workgroupBarrier();
        }
    }

    // 4. Parallel velocity update, swing alignment, & honest diagnostics.
    var m = vec4f(0.0);
    if i == 0u {
        wg_vel[0] = vec4f((pin - wg_prev_pos[0].xyz) / h, 0.0);
    } else if i < len {
        let pp = wg_prev_pos[i].xyz;
        let p = wg_pos[i].xyz;
        let parent = wg_pos[i - 1u].xyz;
        let prev_parent = wg_prev_pos[i - 1u].xyz;
        if !is_finite_v3(p) {
            atomicStore(&wg_bad, 1i);
        }
        var nv = (p - pp) / h;
        if wg_ang_vel[i].w > 1.5 {
            let cn = wg_vel[i].xyz;
            let cv = wg_ang_vel[i].xyz;
            let un = dot(nv - cv, cn);
            nv -= cn * un;
            atomicAdd(&wg_contacts, 1i);
        }
        wg_vel[i] = vec4f(nv, 0.0);
        var pen = 0.0;
        if exact_pen && has_colliders {
            let ca = wg_rest[i - 1u].y + margin;
            let cb = wg_rest[i].y + margin;
            let hit = query_contact(pp, p, cb, t0, t1);
            pen = max(pen, -hit.gap);
            let sh = query_segment_contact(prev_parent, pp, parent, p, ca, cb, t0, t1);
            pen = max(pen, -sh.gap);
        }
        m = vec4f(abs(length(p - parent) / wg_rest[i].x - 1.0), pen, length(p - pp), length(nv));
    }
    if i < n_edges {
        var q = wg_quat[i];
        if touched_any {
            q = qswing_z(q, safe_unit(wg_pos[i + 1u].xyz - wg_pos[i].xyz, qrot_z(q)));
            wg_quat[i] = q;
        }
        let w = qlog(qmul(qconj(wg_prev_quat[i]), q)) / h;
        wg_ang_vel[i] = vec4f(w, 0.0);
    }
    wg_red[i] = m;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if i < s {
            wg_red[i] = max(wg_red[i], wg_red[i + s]);
        }
        workgroupBarrier();
    }
    return wg_red[0];
}

fn wg_load_strand(i: u32, start: u32, len: u32) {
    if i < len {
        let pt = state[start + i];
        let r = rest[start + i];
        wg_pos[i] = pt.pos;
        wg_prev_pos[i] = pt.prev_pos;
        wg_vel[i] = pt.vel;
        wg_quat[i] = pt.quat;
        wg_prev_quat[i] = pt.prev_quat;
        wg_ang_vel[i] = pt.ang_vel;
        wg_rest[i] = vec4f(r.rest_len, r.radius, r.inv_mass, r.u);
        wg_omega0[i] = r.omega0;
        wg_stiff[i] = r.stiff;
    }
    if i == 0u {
        wg_ctrl = 0u;
        atomicStore(&wg_hit, 0u);
        atomicStore(&wg_contacts, 0i);
        atomicStore(&wg_bad, 0i);
    }
    workgroupBarrier();
}

fn wg_store_strand(i: u32, start: u32, len: u32, zero_v: bool) {
    if i < len {
        state[start + i] = Particle(
            wg_pos[i],
            wg_prev_pos[i],
            select(wg_vel[i], vec4f(0.0), zero_v),
            wg_quat[i],
            wg_prev_quat[i],
            select(wg_ang_vel[i], vec4f(0.0), zero_v),
        );
    }
}

@compute @workgroup_size(64)
fn solve_wg(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) i: u32) {
    let sid = wg.y * params.grid_layout.w + wg.x;
    if sid >= params.counts.x {
        return;
    }
    let doff = params.grid_layout.z;
    if (params.counts.w & 8u) != 0u {
        if i == 0u {
            wg_ctrl = select(0u, 1u, atomicLoad(&grid[doff + 6u]) != 0i);
        }
        if workgroupUniformLoad(&wg_ctrl) != 0u {
            return;
        }
    }
    let st = strands[sid];
    let rt = roots[sid];
    wg_load_strand(i, st.offset, st.len);
    let t0 = params.interact1.z;
    let t1 = params.interact1.w;
    let vel_reset = (params.counts.w & 2u) != 0u;
    let is_last = params.dispatch.y + 1u == params.dispatch.z;
    let self_col = (params.counts.w & 16u) != 0u;
    let m = wg_substep(i, st.len, st, rt, t0, t1, vel_reset, is_last && !self_col);
    wg_store_strand(i, st.offset, st.len, false);
    if i == 0u {
        atomicMax(&grid[doff], bitcast<i32>(max(m.x, 0.0)));
        if !self_col {
            if is_last {
                atomicMax(&grid[doff + 1u], bitcast<i32>(max(m.y, 0.0)));
            }
            atomicMax(&grid[doff + 2u], bitcast<i32>(max(m.z, 0.0)));
            atomicMax(&grid[doff + 3u], bitcast<i32>(max(m.w, 0.0)));
        }
        let c = atomicLoad(&wg_contacts);
        if c > 0i {
            atomicAdd(&grid[doff + 4u], c);
        }
        if atomicLoad(&wg_bad) != 0i {
            atomicMax(&grid[doff + 5u], 1i);
        }
    }
}

@compute @workgroup_size(64)
fn settle_wg(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) i: u32) {
    let sid = wg.y * params.grid_layout.w + wg.x;
    if sid >= params.counts.x {
        return;
    }
    let st = strands[sid];
    let rt = roots[sid];
    wg_load_strand(i, st.offset, st.len);

    let max_steps = params.dispatch.w;
    let substeps = params.dispatch.z;
    let tol = params.center_ftl.w;
    let dt = params.gravity_h.w * f32(substeps);
    let do_reset = (params.counts.w & 2u) != 0u;

    var quiet = 0u;
    var done = false;
    var steps_used = 0u;
    var last_strain = 0.0;
    var last_disp = 0.0;

    for (var step = 0u; step < max_steps; step++) {
        let step_start_p = select(vec3f(0.0), wg_pos[i].xyz, i < st.len);
        var step_strain = 0.0;
        var step_speed = 0.0;
        for (var k = 0u; k < substeps; k++) {
            let t0 = f32(k) / f32(substeps);
            let t1 = f32(k + 1u) / f32(substeps);
            let m = wg_substep(i, st.len, st, rt, t0, t1, do_reset && k == 0u, false);
            step_strain = max(step_strain, m.x);
            step_speed = max(step_speed, m.w);
        }
        // Net per-step displacement matching CpuGroomSolver::settle (0 extra workgroup bytes).
        let my_disp = select(0.0, length(wg_pos[i].xyz - step_start_p), i < st.len);
        wg_red[i] = vec4f(my_disp, 0.0, 0.0, 0.0);
        workgroupBarrier();
        for (var s = 32u; s > 0u; s >>= 1u) {
            if i < s {
                wg_red[i].x = max(wg_red[i].x, wg_red[i + s].x);
            }
            workgroupBarrier();
        }
        let step_disp = wg_red[0].x;
        steps_used = step + 1u;
        last_strain = step_strain;
        last_disp = step_disp;
        if i == 0u {
            let speed_ok = do_reset || step_speed * dt < tol * 6.0;
            if step_disp < tol && speed_ok {
                quiet += 1u;
                wg_ctrl = select(0u, 1u, steps_used >= 8u && quiet >= 3u);
            } else {
                quiet = 0u;
                wg_ctrl = 0u;
            }
        }
        if workgroupUniformLoad(&wg_ctrl) != 0u {
            done = true;
            break;
        }
    }

    // Final honest vertex + segment penetration and strain measurement.
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    var final_pen = 0.0;
    var final_strain = 0.0;
    if i >= 1u && i < st.len {
        let pos = wg_pos[i].xyz;
        let parent = wg_pos[i - 1u].xyz;
        final_strain = abs(length(pos - parent) / wg_rest[i].x - 1.0);
        if has_colliders {
            let ca = wg_rest[i - 1u].y + params.contact.x;
            let cb = wg_rest[i].y + params.contact.x;
            let hit = query_contact(pos, pos, cb, 1.0, 1.0);
            final_pen = max(final_pen, -hit.gap);
            let sh = query_segment_contact(parent, pos, parent, pos, ca, cb, 1.0, 1.0);
            final_pen = max(final_pen, -sh.gap);
        }
    }
    wg_red[i] = vec4f(final_strain, final_pen, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if i < s {
            wg_red[i] = max(wg_red[i], wg_red[i + s]);
        }
        workgroupBarrier();
    }

    wg_store_strand(i, st.offset, st.len, true);
    if i == 0u {
        let doff = params.grid_layout.z;
        if atomicLoad(&wg_bad) != 0i {
            atomicMax(&grid[doff + 5u], 1i);
        }
        if !done {
            atomicAdd(&grid[doff + 8u], 1i);
        }
        atomicMax(&grid[doff + 7u], i32(steps_used));
        atomicMax(&grid[doff + 9u], bitcast<i32>(max(max(last_strain, wg_red[0].x), 0.0)));
        atomicMax(&grid[doff + 10u], bitcast<i32>(max(wg_red[0].y, 0.0)));
        atomicMax(&grid[doff + 11u], bitcast<i32>(max(last_disp, 0.0)));
    }
}
