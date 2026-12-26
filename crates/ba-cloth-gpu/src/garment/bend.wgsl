// Bending. The first pass measures every fold (`measure`) and adds up the moment
// around every node (`gather`). Later passes compute each fold's angle change once
// (`reangle`) and gather the updated node moments (`follow`). Each pass then
// evaluates every fold's torque once into a compact `f32` buffer (`torque`) and
// accumulates the vertex forces in the present pose (`push`), so corners of a sharp
// fold move along an arc.
//
// Nodes are ordered by spoke degree (`> 4` first, then `<= 4`) so heavier tiles
// launch first and spokes pack into a coalesced 4+4 ELLPACK layout with a CSR
// overflow tail for degree > 8 (no cap). Vertices are grouped into 32-wide padded
// buckets: closed 5..8-fans, closed 4-fans (storing 3 u32s per triangle and
// sharing neighbor positions and spoke torques through bank-conflict-free
// workgroup memory), and a general CSR bucket for open, pinch, or higher-degree
// vertices. `gather`, `follow`, and `push` run 4 coalesced warps per 32 items
// (128 threads/workgroup) for high occupancy and deterministic fixed-order
// reduction with no unordered float atomics.

struct Pass {
    carry: f32,
    step: f32,
    room: f32,
    flags: u32, // 1: first, 2: last, 4: second, 8: spoke overflow, 16: has slip
    part: f32,
    usual: f32,
    folds: u32,
    nodes: u32,
    ends: u32,
    nodes_hi: u32, // nodes with > 4 spokes (0..nodes_hi)
    n8_pad: u32,   // padded count of closed 5..8-fan vertices (multiple of 32)
    n4_pad: u32,   // padded count of closed 4-fan vertices (multiple of 32)
    nc: u32,       // count of general CSR vertices
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
struct Slip { most: f32, give: f32, rate: f32 } // torque that slips, radians per torque, 1/s
struct Node {
    spokes: vec2u, // overflow range in `spokes`: first, end
    vertex: u32,
    hardening: f32,
    damping: f32,
    fastest: f32,
    owner: u32, // 1 on the single node that copies x[vertex] into flight[vertex]
    area_share: f32, // share of total bending cloth area
}
struct End { moment: vec3f, node: u32 }
struct Spoke { moment: vec3f, fold: u32 } // fold == NONE for empty ELLPACK slot
struct Share { ids: array<u32, 2>, folds: array<u32, 3> } // top bit of a fold is its sign

const NONE: u32 = 0xffffffffu;
const CALM: f32 = 25.;
const TAU: f32 = 6.28318530718;
// Squared sine of a corner that is no corner. Below, rounding decides the area.
const NO_CORNER: f32 = 1e-10;
// Floor well above f32 min normal so reciprocals and inverseSqrt stay finite.
const TINY_SQ: f32 = 1e-30;
// Sentinel squeeze for a fold with a degenerate triangle.
const DEGENERATE: f32 = 1e30;
// Largest f32 strictly representable as u32.
const MAX_U32_F32: f32 = 4294967040.;

@group(1) @binding(0) var<uniform> now: Pass;

// --- measure ---
@group(1) @binding(1) var<storage, read> m_fold_ids: array<vec4u>;
@group(1) @binding(2) var<storage, read> m_fold_heights: array<vec2f>;
@group(1) @binding(3) var<storage, read> m_slips: array<Slip>;
@group(1) @binding(4) var<storage, read> m_ends: array<array<End, 2>>;
@group(1) @binding(5) var<storage, read> m_stress: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> m_states: array<vec2f>;
@group(1) @binding(7) var<storage, read_write> m_turns: array<vec4f>;
@group(1) @binding(8) var<storage, read_write> m_base_angle: array<f32>;

struct Turned { angle: f32, squeeze: f32 }

// Same sign as `fold_angle`: positive bends away from the front. A triangle
// without area faces no side; its fold stays as it was. A fold that is pushed past
// half a turn keeps counting, so it opens the way it closed.
fn angle_only(a: vec3f, b: vec3f, c: vec3f, d: vec3f, last: f32) -> f32 {
    let e = b - a;
    let p = c - a;
    let q = d - a;
    let l = cross(e, p);
    let r = cross(q, e);
    let ee = dot(e, e);
    let ll = dot(l, l);
    let rr = dot(r, r);
    let known = last < 1e8;
    let fallback = select(0., last, known);
    if !(ee > TINY_SQ)
        || !(ll > max(NO_CORNER * ee * dot(p, p), TINY_SQ))
        || !(rr > max(NO_CORNER * ee * dot(q, q), TINY_SQ))
    {
        return fallback;
    }
    let sy = dot(e * inverseSqrt(ee), cross(l, r));
    let cx = dot(l, r);
    if sy == 0. && cx == 0. { return fallback; }
    let turned = atan2(sy, cx);
    return select(turned, turned + TAU * round((last - turned) / TAU), known);
}

fn angle(heights: vec2f, a: vec3f, b: vec3f, c: vec3f, d: vec3f, last: f32) -> Turned {
    let e = b - a;
    let p = c - a;
    let q = d - a;
    let l = cross(e, p);
    let r = cross(q, e);
    let ee = dot(e, e);
    let ll = dot(l, l);
    let rr = dot(r, r);
    let known = last < 1e8;
    let fallback = Turned(select(0., last, known), DEGENERATE);
    if !(ee > TINY_SQ)
        || !(ll > max(NO_CORNER * ee * dot(p, p), TINY_SQ))
        || !(rr > max(NO_CORNER * ee * dot(q, q), TINY_SQ))
    {
        return fallback;
    }
    let sy = dot(e * inverseSqrt(ee), cross(l, r));
    let cx = dot(l, r);
    if sy == 0. && cx == 0. { return fallback; }
    let turned = atan2(sy, cx);
    let squeeze = min(ee * max(heights.x / ll, heights.y / rr), DEGENERATE);
    return Turned(select(turned, turned + TAU * round((last - turned) / TAU), known), squeeze);
}

@compute @workgroup_size(128)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.folds { return; }
    let ids = m_fold_ids[j];
    let heights = m_fold_heights[j];
    var state = m_states[j];
    // Threads slip where the torque asks for more than the crease angle. Going by
    // the torque of the last substep and not by the angle of the single fold, a
    // crease only ever takes energy out and never keeps a ripple that nothing
    // presses.
    if (now.flags & 16u) != 0u {
        let slip = m_slips[j];
        if slip.rate > 0. && j < now.ends {
            let e = m_ends[j];
            let t = dot(e[0].moment, m_stress[e[0].node].xyz) + dot(e[1].moment, m_stress[e[1].node].xyz);
            let past = abs(t) - slip.most;
            if past > 0. { state.x += sign(t) * past * slip.give * (1. - exp(-slip.rate * u.gravity.w)); }
        }
    }
    let before = angle_only(origin[ids.x].xyz, origin[ids.y].xyz, origin[ids.z].xyz, origin[ids.w].xyz, state.y);
    let after = angle(heights, x[ids.x].xyz, x[ids.y].xyz, x[ids.z].xyz, x[ids.w].xyz, before);
    m_states[j] = vec2f(state.x, after.angle);
    m_turns[j] = vec4f(after.angle - state.x, after.angle - before, after.squeeze, 0.);
    m_base_angle[j] = after.angle;
}

// --- gather (4 coalesced warps per 32 nodes) ---
@group(1) @binding(1) var<storage, read> g_nodes: array<Node>;
@group(1) @binding(2) var<storage, read> g_ell_lo: array<Spoke>; // 4 * nodes
@group(1) @binding(3) var<storage, read> g_ell_hi: array<Spoke>; // 4 * nodes_hi
@group(1) @binding(4) var<storage, read> g_spokes: array<Spoke>; // overflow > 8
@group(1) @binding(5) var<storage, read> g_turns: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> g_flight: array<vec4f>;
@group(1) @binding(7) var<storage, read_write> g_stress: array<vec4f>;
@group(1) @binding(8) var<storage, read_write> g_first: array<vec4f>;
@group(1) @binding(9) var<storage, read_write> g_moments: array<vec4f>;

var<workgroup> wg_urge: atomic<u32>;
var<workgroup> wg_bent: array<vec4f, 96>;   // xyz = bent, w = squeeze (for sub = 1..3)
var<workgroup> wg_change: array<vec4f, 96>; // xyz = change, w = sharp (for sub = 1..3)

@compute @workgroup_size(128)
fn gather(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    // Workgroup memory is not zero-initialized by the pipeline.
    if lid == 0u { atomicStore(&wg_urge, 0u); }
    let lane = lid & 31u;
    let sub = lid >> 5u;
    let j = (wid.x << 5u) + lane;
    let n = now.nodes;
    let n_hi = now.nodes_hi;
    var bent = vec3f(0.);
    var change = vec3f(0.);
    var squeeze = 1.;
    var sharp = 0.;
    if j < n {
        let s0 = g_ell_lo[sub * n + j];
        if j < n_hi {
            let s1 = g_ell_hi[sub * n_hi + j];
            if s0.fold != NONE {
                let t = g_turns[s0.fold];
                bent += s0.moment * t.x;
                change += s0.moment * t.y;
                squeeze = max(squeeze, t.z);
                if t.z < DEGENERATE { sharp = max(sharp, abs(t.x)); }
            }
            if s1.fold != NONE {
                let t = g_turns[s1.fold];
                bent += s1.moment * t.x;
                change += s1.moment * t.y;
                squeeze = max(squeeze, t.z);
                if t.z < DEGENERATE { sharp = max(sharp, abs(t.x)); }
            }
            if (now.flags & 8u) != 0u {
                let range = g_nodes[j].spokes;
                for (var k = range.x + sub; k < range.y; k += 4u) {
                    let s = g_spokes[k];
                    let t = g_turns[s.fold];
                    bent += s.moment * t.x;
                    change += s.moment * t.y;
                    squeeze = max(squeeze, t.z);
                    if t.z < DEGENERATE { sharp = max(sharp, abs(t.x)); }
                }
            }
        } else if s0.fold != NONE {
            let t = g_turns[s0.fold];
            bent = s0.moment * t.x;
            change = s0.moment * t.y;
            squeeze = max(squeeze, t.z);
            if t.z < DEGENERATE { sharp = abs(t.x); }
        }
    }
    if sub > 0u {
        let slot = (sub - 1u) * 32u + lane;
        wg_bent[slot] = vec4f(bent, squeeze);
        wg_change[slot] = vec4f(change, sharp);
    }
    workgroupBarrier();
    var my_urge = 0u;
    if sub == 0u && j < n {
        let node = g_nodes[j];
        if node.owner != 0u {
            g_flight[node.vertex] = x[node.vertex];
        }
        let b1 = wg_bent[lane];
        let b2 = wg_bent[32u + lane];
        let b3 = wg_bent[64u + lane];
        let c1 = wg_change[lane];
        let c2 = wg_change[32u + lane];
        let c3 = wg_change[64u + lane];
        bent = (bent + b1.xyz) + (b2.xyz + b3.xyz);
        change = (change + c1.xyz) + (c2.xyz + c3.xyz);
        squeeze = max(max(squeeze, b1.w), max(b2.w, b3.w));
        sharp = max(max(sharp, c1.w), max(c2.w, c3.w));

        let harder = node.hardening * dot(bent, bent);
        let rate = node.damping * u.time.z;
        // Triangles that lost their height, sharp folds that hardened and strong torques
        // that turn with their triangles would act faster than the passes can follow.
        // They get what is stable.
        let growth = 1. + 3. * harder + rate;
        var share = 0.;
        if squeeze < DEGENERATE {
            let demand = (growth + sharp) * squeeze * node.fastest;
            if demand > 0. {
                share = min(1., now.room / max(demand, TINY_SQ));
            } else if demand == 0. {
                share = 1.;
            }
            if sharp > 0. && node.fastest > 0. && now.usual > 0. && node.area_share > 0. {
                // `now.usual` is the area-weighted 75th-percentile elastic rate
                // (over CALM), so a single stiff panel or crease cannot inflate
                // the global substep count; nodes stiffer than `now.usual` are
                // already kept stable by `share` above.
                let turn = min(sharp, 0.5 * TAU);
                let ask = ceil(turn * sqrt(min(node.fastest / CALM, now.usual)));
                if ask > 0. {
                    my_urge = u32(min(ask, MAX_U32_F32));
                }
            }
        }
        bent *= 1. + harder;
        if (now.flags & 16u) != 0u {
            g_stress[j] = vec4f(share * bent, 0.);
        }
        let moment = share * (bent + rate * change);
        g_first[j] = vec4f(moment, share * growth);
        g_moments[j] = vec4f(moment, 0.);
    }
    if my_urge > 0u { atomicMax(&wg_urge, my_urge); }
    workgroupBarrier();
    if lid == 0u {
        let best = atomicLoad(&wg_urge);
        if best > 0u { atomicMax(&status[STATUS_BEND_URGE], best); }
    }
}

// --- reangle ---
@group(1) @binding(1) var<storage, read> r_fold_ids: array<vec4u>;
@group(1) @binding(2) var<storage, read> r_base_angle: array<f32>;
@group(1) @binding(3) var<storage, read> r_flight: array<vec4f>;
@group(1) @binding(4) var<storage, read> r_here: array<vec4f>;
@group(1) @binding(5) var<storage, read_write> r_fold_val: array<f32>;

@compute @workgroup_size(128)
fn reangle(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.folds { return; }
    let ids = r_fold_ids[j];
    let base = r_base_angle[j];
    let a = r_flight[ids.x].xyz;
    let own = r_here[ids.x].xyz;
    let e = r_flight[ids.y].xyz - a + (r_here[ids.y].xyz - own);
    let p = r_flight[ids.z].xyz - a + (r_here[ids.z].xyz - own);
    let q = r_flight[ids.w].xyz - a + (r_here[ids.w].xyz - own);
    let l = cross(e, p);
    let r = cross(q, e);
    let ee = dot(e, e);
    let ll = dot(l, l);
    let rr = dot(r, r);
    var delta = 0.;
    if (ee > TINY_SQ)
        && (ll > max(NO_CORNER * ee * dot(p, p), TINY_SQ))
        && (rr > max(NO_CORNER * ee * dot(q, q), TINY_SQ))
    {
        let sy = dot(e * inverseSqrt(ee), cross(l, r));
        let cx = dot(l, r);
        if sy != 0. || cx != 0. {
            let turned = atan2(sy, cx) - base;
            delta = turned - TAU * round(turned / TAU);
        }
    }
    r_fold_val[j] = delta;
}

// --- follow (4 coalesced warps per 32 nodes) ---
@group(1) @binding(1) var<storage, read> f_nodes: array<Node>;
@group(1) @binding(2) var<storage, read> f_ell_lo: array<Spoke>;
@group(1) @binding(3) var<storage, read> f_ell_hi: array<Spoke>;
@group(1) @binding(4) var<storage, read> f_spokes: array<Spoke>;
@group(1) @binding(5) var<storage, read> f_first: array<vec4f>;
@group(1) @binding(6) var<storage, read> f_fold_val: array<f32>;
@group(1) @binding(7) var<storage, read_write> f_moments: array<vec4f>;

var<workgroup> wg_fx: array<f32, 96>;
var<workgroup> wg_fy: array<f32, 96>;
var<workgroup> wg_fz: array<f32, 96>;

@compute @workgroup_size(128)
fn follow(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let lane = lid & 31u;
    let sub = lid >> 5u;
    let j = (wid.x << 5u) + lane;
    let n = now.nodes;
    let n_hi = now.nodes_hi;
    var more = vec3f(0.);
    if j < n {
        let s0 = f_ell_lo[sub * n + j];
        if j < n_hi {
            let s1 = f_ell_hi[sub * n_hi + j];
            if s0.fold != NONE { more += s0.moment * f_fold_val[s0.fold]; }
            if s1.fold != NONE { more += s1.moment * f_fold_val[s1.fold]; }
            if (now.flags & 8u) != 0u {
                let range = f_nodes[j].spokes;
                for (var k = range.x + sub; k < range.y; k += 4u) {
                    let s = f_spokes[k];
                    more += s.moment * f_fold_val[s.fold];
                }
            }
        } else if s0.fold != NONE {
            more = s0.moment * f_fold_val[s0.fold];
        }
    }
    if sub > 0u {
        let slot = (sub - 1u) * 32u + lane;
        wg_fx[slot] = more.x;
        wg_fy[slot] = more.y;
        wg_fz[slot] = more.z;
    }
    workgroupBarrier();
    if sub == 0u && j < n {
        let sum = (more + vec3f(wg_fx[lane], wg_fy[lane], wg_fz[lane]))
            + (vec3f(wg_fx[32u + lane], wg_fy[32u + lane], wg_fz[32u + lane])
            + vec3f(wg_fx[64u + lane], wg_fy[64u + lane], wg_fz[64u + lane]));
        let start = f_first[j];
        f_moments[j] = vec4f(start.xyz + start.w * sum, 0.);
    }
}

// --- torque ---
@group(1) @binding(1) var<storage, read> t_ends: array<array<End, 2>>;
@group(1) @binding(2) var<storage, read> t_moments: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> t_fold_val: array<f32>;

@compute @workgroup_size(256)
fn torque(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.ends || j >= now.folds { return; }
    let e = t_ends[j];
    t_fold_val[j] = dot(e[0].moment, t_moments[e[0].node].xyz) + dot(e[1].moment, t_moments[e[1].node].xyz);
}

// --- push (4 coalesced warps per 32 vertices, closed-fan shared-memory reuse) ---
@group(1) @binding(1) var<storage, read> p_flight: array<vec4f>;
@group(1) @binding(2) var<storage, read> p_fold_val: array<f32>;
@group(1) @binding(3) var<storage, read> p_vperm: array<u32>;    // [n8_pad | n4_pad | nc]
@group(1) @binding(4) var<storage, read> p_fan8_vf: array<vec2u>; // 8 * n8_pad: (v_k, f_k)
@group(1) @binding(5) var<storage, read> p_fan8_g: array<u32>;    // 8 * n8_pad: g_k
@group(1) @binding(6) var<storage, read> p_fan8_deg: array<u32>;  // n8_pad: degree in 5..=8
@group(1) @binding(7) var<storage, read> p_fan4_vf: array<vec2u>; // 4 * n4_pad: (v_k, f_k)
@group(1) @binding(8) var<storage, read> p_fan4_g: array<u32>;    // 4 * n4_pad: g_k
@group(1) @binding(9) var<storage, read> p_starts: array<u32>;    // nc + 1
@group(1) @binding(10) var<storage, read> p_shares: array<Share>; // general CSR
@group(1) @binding(11) var<storage, read> p_here: array<vec4f>;
@group(1) @binding(12) var<storage, read_write> p_other: array<vec4f>;

// Bank-conflict-free SoA shared memory for up to 8 fan spokes of 32 vertices.
var<workgroup> wg_vx: array<f32, 256>;
var<workgroup> wg_vy: array<f32, 256>;
var<workgroup> wg_vz: array<f32, 256>;
var<workgroup> wg_vt: array<f32, 256>;

fn load_tq(fold: u32, last_end: u32) -> f32 {
    if fold == NONE { return 0.; }
    let t = p_fold_val[min(fold & 0x7fffffffu, last_end)];
    return select(t, -t, (fold >> 31u) == 1u);
}

fn load_rel(id: u32, p: vec3f, last: vec3f, begin: bool) -> vec3f {
    var r = p_flight[id].xyz - p;
    if !begin { r += p_here[id].xyz - last; }
    return r;
}

fn tri_force(b: vec3f, d: vec3f, tx: f32, ty: f32, tz: f32) -> vec3f {
    let n = cross(b, d);
    let nn = dot(n, n);
    let pp = dot(b, b);
    let qq = dot(d, d);
    if !(pp > TINY_SQ) || !(qq > TINY_SQ) || !(nn > max(NO_CORNER * pp * qq, TINY_SQ)) {
        return vec3f(0.);
    }
    let both = dot(b, d);
    let e = d - b;
    let w = sqrt(dot(e, e)) * tz
        - (pp - both) * inverseSqrt(pp) * tx
        - (qq - both) * inverseSqrt(qq) * ty;
    return n * (w / nn);
}

@compute @workgroup_size(128)
fn push(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    // Passes add up small ways. Rounded positions would shake a stiff cloth more
    // with every pass.
    let lane = lid & 31u;
    let sub = lid >> 5u;
    let wg8 = now.n8_pad >> 5u;
    let wg4 = now.n4_pad >> 5u;
    let begin = (now.flags & 1u) != 0u;
    let count = min(now.ends, now.folds);
    let last_end = select(0u, count - 1u, count > 0u);

    var v = NONE;
    var p = vec4f(0.);
    var last = vec3f(0.);
    var force = vec3f(0.);

    // Uniform across the entire workgroup because n8_pad and n4_pad are multiples
    // of 32. Heavier 5..8-fan tiles run first to avoid a tail wave.
    if wid.x < wg8 {
        let idx = (wid.x << 5u) + lane;
        v = p_vperm[idx];
        var r0 = vec3f(0.);
        var r1 = vec3f(0.);
        var t0 = 0.;
        var t1 = 0.;
        var tg0 = 0.;
        var tg1 = 0.;
        var deg = 0u;
        var live = false;
        if v != NONE {
            p = p_flight[v];
            if p.w > 0. && count > 0u {
                live = true;
                deg = p_fan8_deg[idx];
                if !begin { last = p_here[v].xyz; }
                let at0 = sub * now.n8_pad + idx;
                let vf0 = p_fan8_vf[at0];
                let g0 = p_fan8_g[at0];
                let has1 = sub + 4u < deg;
                var vf1 = vec2u(NONE, NONE);
                var g1 = NONE;
                if has1 {
                    let at1 = (sub + 4u) * now.n8_pad + idx;
                    vf1 = p_fan8_vf[at1];
                    g1 = p_fan8_g[at1];
                }
                r0 = load_rel(vf0.x, p.xyz, last, begin);
                t0 = load_tq(vf0.y, last_end);
                tg0 = load_tq(g0, last_end);
                if has1 {
                    r1 = load_rel(vf1.x, p.xyz, last, begin);
                    t1 = load_tq(vf1.y, last_end);
                    tg1 = load_tq(g1, last_end);
                }
            }
        }
        wg_vx[lid] = r0.x;
        wg_vy[lid] = r0.y;
        wg_vz[lid] = r0.z;
        wg_vt[lid] = t0;
        let lid1 = lid + 128u;
        wg_vx[lid1] = r1.x;
        wg_vy[lid1] = r1.y;
        wg_vz[lid1] = r1.z;
        wg_vt[lid1] = t1;
        workgroupBarrier();
        if live {
            let k0n = (sub + 1u) << 5u; // sub <= 3, deg >= 5, so sub + 1 < deg always
            let d0 = vec3f(wg_vx[k0n + lane], wg_vy[k0n + lane], wg_vz[k0n + lane]);
            force = tri_force(r0, d0, t0, wg_vt[k0n + lane], tg0);
            let k1 = sub + 4u;
            if k1 < deg {
                let k1n = select(k1 + 1u, 0u, k1 + 1u == deg) << 5u;
                let d1 = vec3f(wg_vx[k1n + lane], wg_vy[k1n + lane], wg_vz[k1n + lane]);
                force += tri_force(r1, d1, t1, wg_vt[k1n + lane], tg1);
            }
        }
    } else if wid.x < wg8 + wg4 {
        let idx = ((wid.x - wg8) << 5u) + lane;
        v = p_vperm[now.n8_pad + idx];
        var r0 = vec3f(0.);
        var t0 = 0.;
        var tg0 = 0.;
        var live = false;
        if v != NONE {
            p = p_flight[v];
            if p.w > 0. && count > 0u {
                live = true;
                if !begin { last = p_here[v].xyz; }
                let at = sub * now.n4_pad + idx;
                let vf = p_fan4_vf[at];
                let g = p_fan4_g[at];
                r0 = load_rel(vf.x, p.xyz, last, begin);
                t0 = load_tq(vf.y, last_end);
                tg0 = load_tq(g, last_end);
            }
        }
        wg_vx[lid] = r0.x;
        wg_vy[lid] = r0.y;
        wg_vz[lid] = r0.z;
        wg_vt[lid] = t0;
        workgroupBarrier();
        if live {
            let nxt = (((sub + 1u) & 3u) << 5u) + lane;
            let d0 = vec3f(wg_vx[nxt], wg_vy[nxt], wg_vz[nxt]);
            force = tri_force(r0, d0, t0, wg_vt[nxt], tg0);
        }
    } else {
        let idx = ((wid.x - wg8 - wg4) << 5u) + lane;
        if idx < now.nc {
            v = p_vperm[now.n8_pad + now.n4_pad + idx];
            p = p_flight[v];
            if p.w > 0. && count > 0u {
                if !begin { last = p_here[v].xyz; }
                let end = p_starts[idx + 1u];
                for (var k = p_starts[idx] + sub; k < end; k += 4u) {
                    let c = p_shares[k];
                    force += tri_force(
                        load_rel(c.ids[0], p.xyz, last, begin),
                        load_rel(c.ids[1], p.xyz, last, begin),
                        load_tq(c.folds[0], last_end),
                        load_tq(c.folds[1], last_end),
                        load_tq(c.folds[2], last_end),
                    );
                }
            }
        }
    }

    if sub > 0u {
        let slot = (sub - 1u) * 32u + lane;
        wg_fx[slot] = force.x;
        wg_fy[slot] = force.y;
        wg_fz[slot] = force.z;
    }
    workgroupBarrier();
    if sub == 0u && v != NONE {
        var next = vec3f(0.);
        if p.w > 0. && count > 0u {
            let sum = (force + vec3f(wg_fx[lane], wg_fy[lane], wg_fz[lane]))
                + (vec3f(wg_fx[32u + lane], wg_fy[32u + lane], wg_fz[32u + lane])
                + vec3f(wg_fx[64u + lane], wg_fy[64u + lane], wg_fz[64u + lane]));
            next = now.step * p.w * sum;
            if !begin {
                // Before the first pass there was no way yet, only that of the last substep.
                let before = select(p_other[v].xyz, vec3f(0.), (now.flags & 4u) != 0u);
                next += last + now.carry * (last - before);
            }
        }
        if (now.flags & 2u) != 0u {
            if p.w > 0. { shift(v, p, now.part * next); }
        } else {
            p_other[v] = vec4f(next, 0.);
        }
    }
}
