// Variable-length CSR XPBD-Cosserat GPU hair & fur solver.
// One thread per strand (zero strand-length cap, zero guide-count cap via 2D dispatch).
// Mirrors `src/cpu.rs` and `src/collider.rs` for CPU-vs-GPU parity.

const BVH_NONE: u32 = 0xffffffffu;
const TRI_DOUBLE_SIDED: u32 = 1u;
const CLUMP_BINS: u32 = 8u;
const GRID_MASS_SCALE: f32 = 1024.0;
const GRID_POS_SCALE: f32 = 1024.0;
const GRID_VEL_SCALE: f32 = 256.0;

struct Params {
    gravity_h: vec4f,    // xyz = gravity, w = h
    wind_t: vec4f,       // xyz = wind, w = sim_time
    turb: vec4f,         // x = turbulence, y = freq, z = speed, w = inv_frame_dt
    cosserat: vec4f,     // x = bend_comp, y = twist_comp, z = root_stiff, w = taper
    drag: vec4f,         // x = lin_damp, y = ang_damp, z = drag_n, w = drag_t
    contact: vec4f,      // x = margin, y = mu_s, z = mu_k, w = max_pen_depth
    interact0: vec4f,    // x = cell_size, y = repulsion, z = target_density, w = fric_blend
    interact1: vec4f,    // x = clump, y = cohesion, z = t0, w = t1
    center_ftl: vec4f,   // xyz = groom_center, w = unused
    counts: vec4u,       // x = strands, y = points, z = iterations, w = flags (1=interact, 2=vel_reset, 4=has_mesh)
    prim_counts: vec4u,  // x = spheres, y = capsules, z = fields, w = grid_buckets
    offsets: vec4u,      // x = cap_off, y = field_off, z = tri_off, w = vert_off
    grid_layout: vec4u,       // x = clump_count, y = clump_off_i32, z = diag_off_i32, w = dispatch_x
    dispatch: vec4u,     // x = scatter_dispatch_x, y = substep_idx, z = substeps, w = pad
}

struct Strand {
    offset: u32,
    len: u32,
    clump_id: u32,
    part_id: u32,
    stiffness_scale: f32,
    population: f32,
    pad0: f32,
    pad1: f32,
}

struct Rest {
    rest_len: f32,
    radius: f32,
    inv_mass: f32,
    u: f32,
    omega0: vec4f,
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

// Keep struct simple and scalar-only for all WGSL backends.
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
                        let n = fn_cur * side;
                        let gap = dot(p - a, n) - clearance;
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

fn solve_strand_substep(sid: u32, t0: f32, t1: f32, vel_reset: bool, is_last: bool) -> SubDiag {
    let st = strands[sid];
    let start = st.offset;
    let len = st.len;
    let n_edges = len - 1u;

    let h = params.gravity_h.w;
    let h2 = h * h;
    let gravity = params.gravity_h.xyz;
    let wind = params.wind_t.xyz;
    let sim_time = params.wind_t.w;
    let interact = (params.counts.w & 1u) != 0u;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;

    let rt = roots[sid];
    let pin = mix(rt.prev_pos.xyz, rt.curr_pos.xyz, t1);
    let q_root = qnorm(mix(rt.prev_q, rt.curr_q, t1));

    // 1. Save root & predict positions.
    let sid_bits = state[start].pos.w;
    state[start].prev_pos = state[start].pos;
    state[start].pos = vec4f(pin, sid_bits);

    let cell_size = params.interact0.x;
    let inv_cell = 1.0 / cell_size;
    let mask = params.prim_counts.w - 1u;
    let lin_damp = params.drag.x;
    let ang_damp = params.drag.y;
    let drag_n = params.drag.z;
    let drag_t = params.drag.w;

    for (var i = 1u; i < len; i++) {
        let idx = start + i;
        let r = rest[idx];
        let old_pos = state[idx].pos.xyz;
        let prev_parent = state[idx - 1u].prev_pos.xyz;
        state[idx].prev_pos = state[idx].pos;

        var v = select(state[idx].vel.xyz, vec3f(0.0), vel_reset);
        var acc = gravity + eval_fields(old_pos);

        if interact {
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
                    let excess = rho - params.interact0.z;
                    acc += push * (params.interact0.y * excess);
                }
                if params.interact1.y > 0.0 && rho > 1.0 {
                    acc += (com - old_pos) * params.interact1.y;
                }
            }
            if params.interact1.x > 0.0 && st.clump_id < params.grid_layout.x {
                let bin = min(u32(r.u * f32(CLUMP_BINS)), CLUMP_BINS - 1u);
                let cb = params.grid_layout.y + (st.clump_id * CLUMP_BINS + bin) * 4u;
                let cm = f32(atomicLoad(&grid[cb])) / GRID_MASS_SCALE;
                if cm > 1e-4 {
                    let cpos = params.center_ftl.xyz + vec3f(
                        f32(atomicLoad(&grid[cb + 1u])),
                        f32(atomicLoad(&grid[cb + 2u])),
                        f32(atomicLoad(&grid[cb + 3u])),
                    ) / (cm * GRID_POS_SCALE);
                    acc += (cpos - old_pos) * (params.interact1.x * r.u);
                }
            }
        }

        var air = wind;
        if params.turb.x > 0.0 {
            air += curl_noise_3d(old_pos * params.turb.y, sim_time * params.turb.z) * params.turb.x;
        }
        let tang = safe_unit(old_pos - prev_parent, vec3f(0.0, 0.0, -1.0));
        let rel = air - v;
        let rel_t = tang * dot(rel, tang);
        let rel_n = rel - rel_t;
        let rad = max(r.radius, 1e-5);
        let dv = slip_delta(rel_t, drag_t / rad, h) + slip_delta(rel_n, drag_n / rad, h);
        v = (v + dv) * lin_damp + acc * h;

        state[idx].pos = vec4f(old_pos + v * h, sid_bits);
        state[idx].vel = vec4f(0.0);
    }

    for (var e = 0u; e < n_edges; e++) {
        let idx = start + e;
        let q = state[idx].quat;
        state[idx].prev_quat = q;
        let w = select(state[idx].ang_vel.xyz * ang_damp, vec3f(0.0), vel_reset);
        let dq = qmul(q, vec4f(w, 0.0));
        state[idx].quat = qnorm(q + dq * (0.5 * h));
        state[idx].ang_vel = vec4f(0.0);
    }
    state[start + len - 1u].ang_vel = vec4f(0.0);

    let margin = params.contact.x;
    let mu_s = params.contact.y;
    let mu_k = params.contact.z;

    // 1b. Query and cache one linearized contact plane per free point for this substep.
    if has_colliders {
        for (var i = 1u; i < len; i++) {
            let idx = start + i;
            let clearance = rest[idx].radius + margin;
            let prev_p = state[idx].prev_pos.xyz;
            let pred_p = state[idx].pos.xyz;
            let hit = query_contact(prev_p, pred_p, clearance, t0, t1);
            if hit.gap < 0.025 {
                let plane_d = dot(pred_p, hit.normal) - hit.gap;
                state[idx].vel = vec4f(hit.normal, plane_d);
                state[idx].ang_vel = vec4f(hit.velocity, 1.0);
            }
        }
    }

    // 2. XPBD-Cosserat constraint iterations.
    let k_root = clamp(params.cosserat.z * st.stiffness_scale, 0.0, 1.0);
    let bend_comp = params.cosserat.x;
    let twist_comp = params.cosserat.y;
    let stiff_taper = params.cosserat.w;

    for (var it = 0u; it < params.counts.z; it++) {
        if k_root > 0.0 {
            var qt = qnorm(qmul(q_root, rest[start].omega0));
            let q0 = state[start].quat;
            if dot(q0, qt) < 0.0 {
                qt = -qt;
            }
            state[start].quat = qnorm(mix(q0, qt, k_root));
        }

        if st.stiffness_scale > 0.0 {
            for (var e = 1u; e < n_edges; e++) {
                let r = rest[start + e];
                let taper = max(1.0 + (stiff_taper - 1.0) * r.u, 1e-4) * st.stiffness_scale;
                let q0 = state[start + e - 1u].quat;
                let q1 = state[start + e].quat;
                let dq = qmul(qconj(q0), q1);
                let omega = dq.xyz;
                let omega0 = r.omega0.xyz;
                let sp = omega + omega0;
                let sm = omega - omega0;
                let sgn = select(1.0, -1.0, dot(sp, sp) < dot(sm, sm));
                let phi = omega - omega0 * sgn;
                let w0 = select(1.0, 1.0 - k_root, e == 1u);
                let w1 = 1.0;
                let alpha_b = bend_comp / (taper * h2);
                let alpha_t = twist_comp / (taper * h2);
                let kb = 1.0 / (w0 + w1 + alpha_b);
                let kt = 1.0 / (w0 + w1 + alpha_t);
                let domega = vec4f(phi.x * kb, phi.y * kb, phi.z * kt, 0.0);
                state[start + e - 1u].quat = qnorm(q0 + qmul(q1, domega) * w0);
                state[start + e].quat = qnorm(q1 - qmul(q0, domega) * w1);
            }
        }

        for (var e = 0u; e < n_edges; e++) {
            let i0 = start + e;
            let i1 = i0 + 1u;
            let l = rest[i1].rest_len;
            let w0 = rest[i0].inv_mass;
            let w1 = rest[i1].inv_mass;
            let x0 = state[i0].pos.xyz;
            let x1 = state[i1].pos.xyz;
            let q = state[i0].quat;
            let d3 = qrot_z(q);
            let c = (x1 - x0) / l - d3;
            let root_hold = select(1.0, 1.0 - k_root * 0.9, e == 0u);
            let soft = select(1.0 + min(bend_comp / h2, 24.0), 1.0, e == 0u && k_root > 0.0);
            let wq = 0.5 * (w0 + w1) * root_hold * soft;
            let s_lam = 1.0 / max(w0 + w1 + 4.0 * wq, 1e-12);
            state[i0].pos = vec4f(x0 + c * (w0 * l * s_lam), sid_bits);
            state[i1].pos = vec4f(x1 - c * (w1 * l * s_lam), sid_bits);
            let q_e3_bar = qmul(q, vec4f(0.0, 0.0, -1.0, 0.0));
            let dq = qmul(vec4f(c, 0.0), q_e3_bar);
            state[i0].quat = qnorm(q + dq * (2.0 * wq * s_lam));
        }

        for (var e = 0u; e < n_edges; e++) {
            project_edge(start + e);
        }
        var er = n_edges;
        while er > 0u {
            er = er - 1u;
            project_edge(start + er);
        }

        if has_colliders {
            for (var i = 1u; i < len; i++) {
                let idx = start + i;
                if state[idx].ang_vel.w > 0.5 {
                    let cn = state[idx].vel.xyz;
                    let plane_d = state[idx].vel.w;
                    var pos = state[idx].pos.xyz;
                    let gap = dot(pos, cn) - plane_d;
                    if gap < 0.0 {
                        let pen = -gap;
                        let prev_p = state[idx].prev_pos.xyz;
                        let cv = state[idx].ang_vel.xyz;
                        pos += cn * pen;
                        pos = apply_coulomb(pos, prev_p, cv, cn, pen, h, mu_s, mu_k);
                        state[idx].pos = vec4f(pos, sid_bits);
                        state[idx].ang_vel.w = 2.0;
                    }
                }
            }
        }
    }

    // 3. Exact closed-form sphere-plane FTL polish.
    for (var i = 1u; i < len; i++) {
        let idx = start + i;
        let l = rest[idx].rest_len;
        let a = state[idx - 1u].pos.xyz;
        let pos = state[idx].pos.xyz;
        let fallback = qrot_z(state[idx - 1u].quat);
        var p_ftl = a + safe_unit(pos - a, fallback) * l;

        if has_colliders {
            let clearance = rest[idx].radius + margin;
            let prev_p = state[idx].prev_pos.xyz;
            let has_plane = state[idx].ang_vel.w > 0.5;
            if has_plane {
                let n = state[idx].vel.xyz;
                let plane_d = state[idx].vel.w;
                let gap = dot(p_ftl, n) - plane_d;
                if gap < 0.0 {
                    let pen = -gap;
                    let cv = state[idx].ang_vel.xyz;
                    let c = p_ftl + n * pen;
                    let d_a = dot(a - c, n);
                    if abs(d_a) < l {
                        let p_on = apply_coulomb(c, prev_p, cv, n, pen, h, mu_s, mu_k);
                        let tang = (p_on - a) - n * dot(p_on - a, n);
                        let r_t = sqrt(max(l * l - d_a * d_a, 0.0));
                        p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                    } else if d_a <= -l {
                        p_ftl = a + n * l;
                    }
                    state[idx].ang_vel.w = 2.0;
                }
            }
            let dp = p_ftl - prev_p;
            if (is_last && (has_plane || dot(dp, dp) > 0.005 * 0.005)) || dot(dp, dp) > 0.02 * 0.02 {
                for (var pass_i = 0u; pass_i < 2u; pass_i++) {
                    let hit = query_contact(prev_p, p_ftl, clearance, t0, t1);
                    if hit.gap >= 0.0 {
                        break;
                    }
                    let n = hit.normal;
                    let pen = -hit.gap;
                    let c = p_ftl + n * pen;
                    let d_a = dot(a - c, n);
                    if abs(d_a) < l {
                        let p_on = apply_coulomb(c, prev_p, hit.velocity, n, pen, h, mu_s, mu_k);
                        let tang = (p_on - a) - n * dot(p_on - a, n);
                        let r_t = sqrt(max(l * l - d_a * d_a, 0.0));
                        p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                    } else if d_a <= -l {
                        p_ftl = a + n * l;
                    }
                    state[idx].vel = vec4f(n, dot(p_ftl, n));
                    state[idx].ang_vel = vec4f(hit.velocity, 2.0);
                }
            }
        }
        state[idx].pos = vec4f(p_ftl, sid_bits);
    }

    // 4. Velocity & angular velocity update + per-strand diagnostics.
    let rv = (pin - state[start].prev_pos.xyz) / h;
    state[start].vel = vec4f(rv, 0.0);

    var max_strain = 0.0;
    var max_pen = 0.0;
    var max_disp = 0.0;
    var max_speed = 0.0;
    var contacts = 0i;
    var bad = 0i;

    for (var i = 1u; i < len; i++) {
        let idx = start + i;
        let prev_p = state[idx].prev_pos.xyz;
        let pos = state[idx].pos.xyz;
        let parent = state[idx - 1u].pos.xyz;
        var new_v = (pos - prev_p) / h;
        let cflag = state[idx].ang_vel.w;
        if cflag > 1.5 {
            let cn = state[idx].vel.xyz;
            let cv = state[idx].ang_vel.xyz;
            let un = dot(new_v - cv, cn);
            if un < 0.0 {
                new_v -= cn * un;
            }
            contacts += 1i;
        }
        state[idx].vel = vec4f(new_v, 0.0);

        if any(pos != pos) || any(abs(pos) > vec3f(1e12)) {
            bad = 1i;
        }
        let l = rest[idx].rest_len;
        let strain = abs(length(pos - parent) / l - 1.0);
        let disp = length(pos - prev_p);
        max_strain = max(max_strain, strain);
        max_disp = max(max_disp, disp);
        max_speed = max(max_speed, length(new_v));

        if is_last && has_colliders && (cflag > 0.5 || disp > 0.015) {
            let clearance = rest[idx].radius + margin;
            let hit = query_contact(prev_p, pos, clearance, t0, t1);
            if hit.gap < 0.0 {
                max_pen = max(max_pen, -hit.gap);
            }
        }
    }

    for (var e = 0u; e < n_edges; e++) {
        let idx = start + e;
        let a = state[idx].pos.xyz;
        let b = state[idx + 1u].pos.xyz;
        let q_raw = state[idx].quat;
        let q = qswing_z(q_raw, safe_unit(b - a, qrot_z(q_raw)));
        state[idx].quat = q;
        let pq = state[idx].prev_quat;
        var dq = qmul(qconj(pq), q);
        if dq.w < 0.0 {
            dq = -dq;
        }
        state[idx].ang_vel = vec4f(dq.xyz * (2.0 / h), 0.0);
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
    let sd = solve_strand_substep(sid, t0, t1, vel_reset, is_last);
    atomicMax(&grid[doff], bitcast<i32>(max(sd.metrics.x, 0.0)));
    if is_last {
        atomicMax(&grid[doff + 1u], bitcast<i32>(max(sd.metrics.y, 0.0)));
    }
    atomicMax(&grid[doff + 2u], bitcast<i32>(max(sd.metrics.z, 0.0)));
    atomicMax(&grid[doff + 3u], bitcast<i32>(max(sd.metrics.w, 0.0)));
    if sd.contacts > 0i {
        atomicAdd(&grid[doff + 4u], sd.contacts);
    }
    if sd.bad != 0i {
        atomicMax(&grid[doff + 5u], 1i);
    }
}

// Single-dispatch, zero-barrier, zero-round-trip GPU-resident settle for uncoupled grooms.
// Each strand converges independently to equilibrium and exits immediately.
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

    // Zero residual velocities on this strand.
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
        // Count unconverged strands in diag[8].
        atomicAdd(&grid[doff + 8u], 1i);
    }
    atomicMax(&grid[doff + 7u], i32(steps_used));
    atomicMax(&grid[doff + 9u], bitcast<i32>(max(last_strain, 0.0)));
    atomicMax(&grid[doff + 10u], bitcast<i32>(max(last_pen, 0.0)));
    atomicMax(&grid[doff + 11u], bitcast<i32>(max(last_disp, 0.0)));
}

// GPU-side convergence gate for coupled (Eulerian grid) single-submission settle.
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

    // Reset per-step accumulators for the next step.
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
// High-occupancy shared-memory fast path: 1 workgroup (64 lanes) per strand
// for grooms with max_strand_len <= 64 (9.2 KB shared memory, < 16 KB default).
// All BVH queries, predictions, red-black Cosserat constraints, and reductions
// run in parallel across the strand's vertices with ZERO global-memory traffic
// inside the substep or settle loop. Grooms with len > 64 automatically use
// the uncapped `solve` / `settle_fused` kernels above.
// ---------------------------------------------------------------------------

var<workgroup> wg_pos: array<vec4f, 64>;
var<workgroup> wg_prev_pos: array<vec4f, 64>;
var<workgroup> wg_vel: array<vec4f, 64>;
var<workgroup> wg_quat: array<vec4f, 64>;
var<workgroup> wg_prev_quat: array<vec4f, 64>;
var<workgroup> wg_ang_vel: array<vec4f, 64>;
var<workgroup> wg_rest: array<vec4f, 64>;   // x=rest_len, y=radius, z=inv_mass, w=u
var<workgroup> wg_omega0: array<vec4f, 64>;
var<workgroup> wg_red: array<vec4f, 64>;    // x=strain, y=pen, z=disp, w=speed
var<workgroup> wg_ctrl: u32;                // 1 = converged
var<workgroup> wg_contacts: atomic<i32>;
var<workgroup> wg_bad: atomic<i32>;

fn wg_darboux_edge(e: u32, k_root: f32, stiff_scale: f32, h2: f32) {
    let r = wg_rest[e];
    let taper = max(1.0 + (params.cosserat.w - 1.0) * r.w, 1e-4) * stiff_scale;
    let q0 = wg_quat[e - 1u];
    let q1 = wg_quat[e];
    let dq = qmul(qconj(q0), q1);
    let omega = dq.xyz;
    let omega0 = wg_omega0[e].xyz;
    let sp = omega + omega0;
    let sm = omega - omega0;
    let sgn = select(1.0, -1.0, dot(sp, sp) < dot(sm, sm));
    let phi = omega - omega0 * sgn;
    let w0 = select(1.0, 1.0 - k_root, e == 1u);
    let w1 = 1.0;
    let alpha_b = params.cosserat.x / (taper * h2);
    let alpha_t = params.cosserat.y / (taper * h2);
    let kb = 1.0 / (w0 + w1 + alpha_b);
    let kt = 1.0 / (w0 + w1 + alpha_t);
    let domega = vec4f(phi.x * kb, phi.y * kb, phi.z * kt, 0.0);
    wg_quat[e - 1u] = qnorm(q0 + qmul(q1, domega) * w0);
    wg_quat[e] = qnorm(q1 - qmul(q0, domega) * w1);
}

fn wg_stretch_shear_edge(e: u32, k_root: f32, h2: f32) {
    let l = wg_rest[e + 1u].x;
    let w0 = wg_rest[e].z;
    let w1 = wg_rest[e + 1u].z;
    let x0 = wg_pos[e].xyz;
    let x1 = wg_pos[e + 1u].xyz;
    let q = wg_quat[e];
    let d3 = qrot_z(q);
    let c = (x1 - x0) / l - d3;
    let root_hold = select(1.0, 1.0 - k_root * 0.9, e == 0u);
    let soft = select(1.0 + min(params.cosserat.x / h2, 24.0), 1.0, e == 0u && k_root > 0.0);
    let wq = 0.5 * (w0 + w1) * root_hold * soft;
    let s_lam = 1.0 / max(w0 + w1 + 4.0 * wq, 1e-12);
    wg_pos[e] = vec4f(x0 + c * (w0 * l * s_lam), wg_pos[e].w);
    wg_pos[e + 1u] = vec4f(x1 - c * (w1 * l * s_lam), wg_pos[e + 1u].w);
    let q_e3_bar = qmul(q, vec4f(0.0, 0.0, -1.0, 0.0));
    let dq = qmul(vec4f(c, 0.0), q_e3_bar);
    wg_quat[e] = qnorm(q + dq * (2.0 * wq * s_lam));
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

fn wg_substep(
    i: u32,
    len: u32,
    st: Strand,
    rt: Root,
    t0: f32,
    t1: f32,
    vel_reset: bool,
    is_last: bool,
    exact_pen: bool,
) -> vec4f {
    let n_edges = len - 1u;
    let h = params.gravity_h.w;
    let h2 = h * h;
    let interact = (params.counts.w & 1u) != 0u;
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    let margin = params.contact.x;
    let mu_s = params.contact.y;
    let mu_k = params.contact.z;

    let pin = mix(rt.prev_pos.xyz, rt.curr_pos.xyz, t1);
    let q_root = qnorm(mix(rt.prev_q, rt.curr_q, t1));

    // Save prev_pos and prev_quat in parallel.
    if i < len {
        wg_prev_pos[i] = wg_pos[i];
        wg_prev_quat[i] = wg_quat[i];
    }
    workgroupBarrier();

    // 1. Predict positions & orientations in parallel across all 32..64 points.
    if i == 0u {
        wg_pos[0] = vec4f(pin, wg_pos[0].w);
    } else if i < len {
        let r = wg_rest[i];
        let old_pos = wg_prev_pos[i].xyz;
        let prev_parent = wg_prev_pos[i - 1u].xyz;
        var v = select(wg_vel[i].xyz, vec3f(0.0), vel_reset);
        var acc = params.gravity_h.xyz + eval_fields(old_pos);

        if interact {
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
            if params.interact1.x > 0.0 && st.clump_id < params.grid_layout.x {
                let bin = min(u32(r.w * f32(CLUMP_BINS)), CLUMP_BINS - 1u);
                let cb = params.grid_layout.y + (st.clump_id * CLUMP_BINS + bin) * 4u;
                let cm = f32(atomicLoad(&grid[cb])) / GRID_MASS_SCALE;
                if cm > 1e-4 {
                    let cpos = params.center_ftl.xyz + vec3f(
                        f32(atomicLoad(&grid[cb + 1u])),
                        f32(atomicLoad(&grid[cb + 2u])),
                        f32(atomicLoad(&grid[cb + 3u])),
                    ) / (cm * GRID_POS_SCALE);
                    acc += (cpos - old_pos) * (params.interact1.x * r.w);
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
        let rad = max(r.y, 1e-5);
        let dv = slip_delta(rel_t, params.drag.w / rad, h) + slip_delta(rel_n, params.drag.z / rad, h);
        v = (v + dv) * params.drag.x + acc * h;
        wg_pos[i] = vec4f(old_pos + v * h, wg_pos[i].w);
        wg_vel[i] = vec4f(0.0);
    }

    if i < n_edges {
        let q = wg_prev_quat[i];
        let w = select(wg_ang_vel[i].xyz * params.drag.y, vec3f(0.0), vel_reset);
        let dq = qmul(q, vec4f(w, 0.0));
        wg_quat[i] = qnorm(q + dq * (0.5 * h));
    }
    if i < len {
        wg_ang_vel[i] = vec4f(0.0);
    }

    // 1b. Parallel BVH contact-plane query (1 query per lane, 32-64x parallel!).
    if has_colliders && i >= 1u && i < len {
        let clearance = wg_rest[i].y + margin;
        let prev_p = wg_prev_pos[i].xyz;
        let pred_p = wg_pos[i].xyz;
        let hit = query_contact(prev_p, pred_p, clearance, t0, t1);
        if hit.gap < 0.025 {
            wg_vel[i] = vec4f(hit.normal, dot(pred_p, hit.normal) - hit.gap);
            wg_ang_vel[i] = vec4f(hit.velocity, 1.0);
        }
    }
    workgroupBarrier();

    // 2. Parallel red-black XPBD-Cosserat constraint iterations in shared memory.
    let k_root = clamp(params.cosserat.z * st.stiffness_scale, 0.0, 1.0);
    let even_e = (i & 1u) == 0u;
    for (var it = 0u; it < params.counts.z; it++) {
        if i == 0u && k_root > 0.0 {
            var qt = qnorm(qmul(q_root, wg_omega0[0]));
            let q0 = wg_quat[0];
            if dot(q0, qt) < 0.0 {
                qt = -qt;
            }
            wg_quat[0] = qnorm(mix(q0, qt, k_root));
        }
        workgroupBarrier();

        // Darboux bend & twist: odd edges (1,3,5...), then even edges (2,4,6...).
        if st.stiffness_scale > 0.0 && !even_e && i >= 1u && i < n_edges {
            wg_darboux_edge(i, k_root, st.stiffness_scale, h2);
        }
        workgroupBarrier();
        if st.stiffness_scale > 0.0 && even_e && i >= 2u && i < n_edges {
            wg_darboux_edge(i, k_root, st.stiffness_scale, h2);
        }
        workgroupBarrier();

        // Stretch-shear: even edges, then odd edges.
        if even_e && i < n_edges {
            wg_stretch_shear_edge(i, k_root, h2);
        }
        workgroupBarrier();
        if !even_e && i < n_edges {
            wg_stretch_shear_edge(i, k_root, h2);
        }
        workgroupBarrier();

        // Distance (2 red-black sweeps = even, odd, even, odd).
        if even_e && i < n_edges {
            wg_project_edge(i);
        }
        workgroupBarrier();
        if !even_e && i < n_edges {
            wg_project_edge(i);
        }
        workgroupBarrier();
        if even_e && i < n_edges {
            wg_project_edge(i);
        }
        workgroupBarrier();
        if !even_e && i < n_edges {
            wg_project_edge(i);
        }
        workgroupBarrier();

        // Cached-plane collision + Coulomb friction (all points in parallel!).
        if has_colliders && i >= 1u && i < len && wg_ang_vel[i].w > 0.5 {
            let cn = wg_vel[i].xyz;
            let plane_d = wg_vel[i].w;
            var pos = wg_pos[i].xyz;
            let gap = dot(pos, cn) - plane_d;
            if gap < 0.0 {
                let pen = -gap;
                pos += cn * pen;
                pos = apply_coulomb(pos, wg_prev_pos[i].xyz, wg_ang_vel[i].xyz, cn, pen, h, mu_s, mu_k);
                wg_pos[i] = vec4f(pos, wg_pos[i].w);
                wg_ang_vel[i].w = 2.0;
            }
        }
        workgroupBarrier();
    }

    // 3. Exact closed-form sphere-plane FTL polish in shared memory (lane 0).
    if i == 0u {
        for (var j = 1u; j < len; j++) {
            let l = wg_rest[j].x;
            let a = wg_pos[j - 1u].xyz;
            let pos = wg_pos[j].xyz;
            var p_ftl = a + safe_unit(pos - a, qrot_z(wg_quat[j - 1u])) * l;
            if has_colliders && wg_ang_vel[j].w > 0.5 {
                let n = wg_vel[j].xyz;
                let plane_d = wg_vel[j].w;
                let gap = dot(p_ftl, n) - plane_d;
                if gap < 0.0 {
                    let pen = -gap;
                    let c = p_ftl + n * pen;
                    let d_a = dot(a - c, n);
                    if abs(d_a) < l {
                        let p_on = apply_coulomb(c, wg_prev_pos[j].xyz, wg_ang_vel[j].xyz, n, pen, h, mu_s, mu_k);
                        let tang = (p_on - a) - n * dot(p_on - a, n);
                        let r_t = sqrt(max(l * l - d_a * d_a, 0.0));
                        p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                    } else if d_a <= -l {
                        p_ftl = a + n * l;
                    }
                    wg_ang_vel[j].w = 2.0;
                }
            }
            if has_colliders && is_last {
                let prev_p = wg_prev_pos[j].xyz;
                let dp = p_ftl - prev_p;
                if wg_ang_vel[j].w > 0.5 || dot(dp, dp) > 0.005 * 0.005 {
                    let clearance = wg_rest[j].y + margin;
                    for (var pi = 0u; pi < 2u; pi++) {
                        let hit = query_contact(prev_p, p_ftl, clearance, t0, t1);
                        if hit.gap >= 0.0 {
                            break;
                        }
                        let n = hit.normal;
                        let pen = -hit.gap;
                        let c = p_ftl + n * pen;
                        let d_a = dot(a - c, n);
                        if abs(d_a) < l {
                            let p_on = apply_coulomb(c, prev_p, hit.velocity, n, pen, h, mu_s, mu_k);
                            let tang = (p_on - a) - n * dot(p_on - a, n);
                            let r_t = sqrt(max(l * l - d_a * d_a, 0.0));
                            p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                        } else if d_a <= -l {
                            p_ftl = a + n * l;
                        }
                        wg_vel[j] = vec4f(n, dot(p_ftl, n));
                        wg_ang_vel[j] = vec4f(hit.velocity, 2.0);
                    }
                }
            }
            wg_pos[j] = vec4f(p_ftl, wg_pos[j].w);
        }
    }
    workgroupBarrier();

    // 4. Parallel velocity, orientation-swing, and diagnostics update.
    var m = vec4f(0.0);
    if i == 0u {
        wg_vel[0] = vec4f((pin - wg_prev_pos[0].xyz) / h, 0.0);
    } else if i < len {
        let prev_p = wg_prev_pos[i].xyz;
        let pos = wg_pos[i].xyz;
        let parent = wg_pos[i - 1u].xyz;
        var new_v = (pos - prev_p) / h;
        let cflag = wg_ang_vel[i].w;
        if cflag > 1.5 {
            let cn = wg_vel[i].xyz;
            let cv = wg_ang_vel[i].xyz;
            let un = dot(new_v - cv, cn);
            if un < 0.0 {
                new_v -= cn * un;
            }
            atomicAdd(&wg_contacts, 1i);
        }
        wg_vel[i] = vec4f(new_v, 0.0);
        if any(pos != pos) || any(abs(pos) > vec3f(1e12)) {
            atomicMax(&wg_bad, 1i);
        }
        let l = wg_rest[i].x;
        let disp = length(pos - prev_p);
        var pen = 0.0;
        if exact_pen && has_colliders && (cflag > 0.5 || disp > 0.015) {
            let hit = query_contact(prev_p, pos, wg_rest[i].y + margin, t0, t1);
            pen = max(0.0, -hit.gap);
        }
        m = vec4f(abs(length(pos - parent) / l - 1.0), pen, disp, length(new_v));
    }
    wg_red[i] = m;
    workgroupBarrier();

    if i < n_edges {
        let q_raw = wg_quat[i];
        let q = qswing_z(q_raw, safe_unit(wg_pos[i + 1u].xyz - wg_pos[i].xyz, qrot_z(q_raw)));
        wg_quat[i] = q;
        var dq = qmul(qconj(wg_prev_quat[i]), q);
        if dq.w < 0.0 {
            dq = -dq;
        }
        wg_ang_vel[i] = vec4f(dq.xyz * (2.0 / h), 0.0);
    }

    // Parallel max reduction across 64 lanes.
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
    }
    if i == 0u {
        wg_ctrl = 0u;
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
    let m = wg_substep(i, st.len, st, rt, t0, t1, vel_reset, is_last, is_last);
    wg_store_strand(i, st.offset, st.len, false);
    if i == 0u {
        atomicMax(&grid[doff], bitcast<i32>(max(m.x, 0.0)));
        if is_last {
            atomicMax(&grid[doff + 1u], bitcast<i32>(max(m.y, 0.0)));
        }
        atomicMax(&grid[doff + 2u], bitcast<i32>(max(m.z, 0.0)));
        atomicMax(&grid[doff + 3u], bitcast<i32>(max(m.w, 0.0)));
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
        var step_strain = 0.0;
        var step_disp = 0.0;
        var step_speed = 0.0;
        for (var k = 0u; k < substeps; k++) {
            let t0 = f32(k) / f32(substeps);
            let t1 = f32(k + 1u) / f32(substeps);
            let m = wg_substep(i, st.len, st, rt, t0, t1, do_reset && k == 0u, false, false);
            step_strain = max(step_strain, m.x);
            step_disp += m.z;
            step_speed = max(step_speed, m.w);
        }
        steps_used = step + 1u;
        last_strain = step_strain;
        last_disp = step_disp;
        if i == 0u {
            let speed_ok = do_reset || step_speed * dt < tol * 6.0;
            if step_disp < tol && speed_ok {
                quiet += 1u;
                if steps_used >= 8u && quiet >= 3u {
                    wg_ctrl = 1u;
                }
            } else {
                quiet = 0u;
            }
        }
        if workgroupUniformLoad(&wg_ctrl) != 0u {
            done = true;
            break;
        }
    }

    // One final exact-BVH FTL polish + penetration measurement after convergence!
    let has_colliders = params.prim_counts.x > 0u || params.prim_counts.y > 0u || (params.counts.w & 4u) != 0u;
    if i == 0u && has_colliders {
        let margin = params.contact.x;
        for (var j = 1u; j < st.len; j++) {
            let l = wg_rest[j].x;
            let a = wg_pos[j - 1u].xyz;
            var p_ftl = a + safe_unit(wg_pos[j].xyz - a, qrot_z(wg_quat[j - 1u])) * l;
            let clearance = wg_rest[j].y + margin;
            for (var pi = 0u; pi < 2u; pi++) {
                let hit = query_contact(p_ftl, p_ftl, clearance, 1.0, 1.0);
                if hit.gap >= 0.0 {
                    break;
                }
                let n = hit.normal;
                let c = p_ftl + n * (-hit.gap);
                let d_a = dot(a - c, n);
                if abs(d_a) < l {
                    let tang = (c - a) - n * dot(c - a, n);
                    let r_t = sqrt(max(l * l - d_a * d_a, 0.0));
                    p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                } else if d_a <= -l {
                    p_ftl = a + n * l;
                }
            }
            wg_pos[j] = vec4f(p_ftl, wg_pos[j].w);
        }
    }
    workgroupBarrier();

    var final_pen = 0.0;
    var final_strain = 0.0;
    if i >= 1u && i < st.len {
        let pos = wg_pos[i].xyz;
        final_strain = abs(length(pos - wg_pos[i - 1u].xyz) / wg_rest[i].x - 1.0);
        if has_colliders {
            let hit = query_contact(pos, pos, wg_rest[i].y + params.contact.x, 1.0, 1.0);
            final_pen = max(0.0, -hit.gap);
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