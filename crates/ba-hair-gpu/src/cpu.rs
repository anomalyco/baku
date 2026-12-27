//! Deterministic CPU reference implementation of the variable-length CSR
//! coupled Cosserat hair & fur solver and one-shot equilibrium settler.
//! Mirrors `shaders/groom.wgsl` operation-for-operation for CPU-vs-GPU parity.
//!
//! Core mechanics:
//! - Exact O(N) Implicit Articulated-Body Algorithm (ABA) per strand coupling
//!   physical Euler-Bernoulli bending (`EI = E pi r^4 / 4`), torsion
//!   (`GJ = EI / (1 + nu)`), root clamp/hinge, inertia, external forces, and
//!   exact inextensibility in one pass (substep- and iteration-independent).
//! - Exact inverse-gravity intrinsic Darboux curvature (`theta0`) for styled curls.
//! - Continuous segment-vs-triangle/edge BVH collision with barycentric `(1-s, s)`
//!   projection, Coulomb friction, sphere-plane FTL polish, and honest diagnostics.
//! - Deterministic spatial-hash Jacobi capsule-capsule strand-strand contact
//!   with swept crossing prevention and static/kinetic Coulomb friction.

use crate::Error;
use crate::collider::{
    Colliders, apply_coulomb, closest_points_segments, query_contact, query_segment_contact,
    safe_unit,
};
use crate::groom::{
    CLUMP_BINS, CONTACT_DELTA_SCALE, CONTACT_ITERS, CONTACT_WEIGHT_SCALE, ForceField,
    GRID_MASS_SCALE, GRID_POS_SCALE, GRID_VEL_SCALE, GpuParticle, GpuRest, GpuRoot, GpuStrand,
    Groom, GroomDiagnostics, GroomFrame, GroomSettings, RigidFrame, RootBinding, SettleParams,
    SettleReport, SkinMesh, StepInput, compile_groom, curl_noise_3d, eval_roots, hash_cell,
    recompute_rest_stiff,
};
use glam::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::time::Instant;

const PAR_STRAND_THRESHOLD: usize = 16;

#[inline]
fn slip_delta(u: Vec3, beta: f32, h: f32) -> Vec3 {
    let len = u.length();
    if len <= 1e-12 || beta <= 0.0 {
        return Vec3::ZERO;
    }
    u * (1.0 - 2.0 / (1.0 + (1.0 + 4.0 * h * beta * len).sqrt()))
}

#[inline]
fn qmul_raw(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let av = Vec3::new(a[0], a[1], a[2]);
    let bv = Vec3::new(b[0], b[1], b[2]);
    let v = av * b[3] + bv * a[3] + av.cross(bv);
    [v.x, v.y, v.z, a[3] * b[3] - av.dot(bv)]
}

#[inline]
fn qconj_raw(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline]
fn qnorm_raw(q: [f32; 4]) -> [f32; 4] {
    let l2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if l2 > 1e-20 {
        let inv = l2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline]
fn qrot(q: [f32; 4], x: Vec3) -> Vec3 {
    let qv = Vec3::new(q[0], q[1], q[2]);
    x + 2.0 * qv.cross(qv.cross(x) + x * q[3])
}

#[inline]
fn qrot_z(q: [f32; 4]) -> Vec3 {
    qrot(q, Vec3::Z)
}

#[inline]
fn qlog(mut q: [f32; 4]) -> Vec3 {
    if q[3] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    let v = Vec3::new(q[0], q[1], q[2]);
    let sn = v.length();
    if sn < 1e-7 {
        v * 2.0
    } else {
        v * (2.0 * sn.atan2(q[3]) / sn)
    }
}

#[inline]
fn qexp(v: Vec3) -> [f32; 4] {
    let ang = v.length();
    if ang < 1e-7 {
        qnorm_raw([0.5 * v.x, 0.5 * v.y, 0.5 * v.z, 1.0])
    } else {
        let half = 0.5 * ang;
        let (sa, ca) = half.sin_cos();
        let s = sa / ang;
        [v.x * s, v.y * s, v.z * s, ca]
    }
}

#[inline]
fn qswing_z(q: [f32; 4], dir: Vec3) -> [f32; 4] {
    let v = qrot_z(q);
    let c = v.cross(dir);
    let sn = c.length();
    let d = v.dot(dir);
    if sn < 1e-7 {
        if d >= 0.0 {
            return q;
        }
        return qnorm_raw(qmul_raw(q, [1.0, 0.0, 0.0, 0.0]));
    }
    let a = 0.5 * sn.atan2(d);
    let (sa, ca) = a.sin_cos();
    let r = [c.x * (sa / sn), c.y * (sa / sn), c.z * (sa / sn), ca];
    qnorm_raw(qmul_raw(r, q))
}

#[inline]
fn ortho_tangent(n: Vec3) -> Vec3 {
    let alt = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    safe_unit(n.cross(alt), Vec3::X)
}

#[inline]
fn skew(r: Vec3) -> Mat3 {
    // Column-major [r]_x such that skew(r) * v = r x v.
    Mat3::from_cols(
        Vec3::new(0.0, r.z, -r.y),
        Vec3::new(-r.z, 0.0, r.x),
        Vec3::new(r.y, -r.x, 0.0),
    )
}

#[inline]
fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

#[inline]
fn sym3(m: Mat3) -> Mat3 {
    (m + m.transpose()) * 0.5
}

/// Invert a 3x3 symmetric positive-definite matrix using diagonal equilibration
/// so extreme stiffness anisotropy (e.g. `k_b = 1e8, k_t = 0`) stays accurate in `f32`.
#[inline]
fn inv_spd3(a: Mat3) -> Mat3 {
    let d0 = a.x_axis.x.max(1e-20);
    let d1 = a.y_axis.y.max(1e-20);
    let d2 = a.z_axis.z.max(1e-20);
    let s0 = d0.sqrt().recip();
    let s1 = d1.sqrt().recip();
    let s2 = d2.sqrt().recip();
    let b00 = 1.0f32;
    let b11 = 1.0f32;
    let b22 = 1.0f32;
    let b01 = a.y_axis.x * s0 * s1;
    let b02 = a.z_axis.x * s0 * s2;
    let b12 = a.z_axis.y * s1 * s2;

    let c00 = b11 * b22 - b12 * b12;
    let c01 = b02 * b12 - b01 * b22;
    let c02 = b01 * b12 - b02 * b11;
    let c11 = b00 * b22 - b02 * b02;
    let c12 = b01 * b02 - b00 * b12;
    let c22 = b00 * b11 - b01 * b01;
    let det = b00 * c00 + b01 * c01 + b02 * c02;
    if !det.is_finite() || det <= 1e-12 {
        // Fallback: regularize diagonally (still strictly SPD).
        let reg = 1.0 + 1e-4;
        let rc00 = reg * reg - b12 * b12;
        let rc01 = b02 * b12 - b01 * reg;
        let rc02 = b01 * b12 - b02 * reg;
        let rc11 = reg * reg - b02 * b02;
        let rc12 = b01 * b02 - reg * b12;
        let rc22 = reg * reg - b01 * b01;
        let rdet = reg * rc00 + b01 * rc01 + b02 * rc02;
        if !rdet.is_finite() || rdet <= 1e-12 {
            return Mat3::from_diagonal(Vec3::new(s0 * s0, s1 * s1, s2 * s2));
        }
        let inv = 1.0 / rdet;
        return Mat3::from_cols(
            Vec3::new(rc00 * s0 * s0, rc01 * s0 * s1, rc02 * s0 * s2) * inv,
            Vec3::new(rc01 * s0 * s1, rc11 * s1 * s1, rc12 * s1 * s2) * inv,
            Vec3::new(rc02 * s0 * s2, rc12 * s1 * s2, rc22 * s2 * s2) * inv,
        );
    }
    let inv = 1.0 / det;
    Mat3::from_cols(
        Vec3::new(c00 * s0 * s0, c01 * s0 * s1, c02 * s0 * s2) * inv,
        Vec3::new(c01 * s0 * s1, c11 * s1 * s1, c12 * s1 * s2) * inv,
        Vec3::new(c02 * s0 * s2, c12 * s1 * s2, c22 * s2 * s2) * inv,
    )
}

#[derive(Clone, Copy, Default)]
struct AbaJoint {
    d: Mat3,
    i_mat: Mat3,
    s_mat: Mat3,
    b: Vec3,
    w: Vec3,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn project_sphere_plane(
    a: Vec3,
    p_ftl: Vec3,
    prev_p: Vec3,
    l: f32,
    n: Vec3,
    pen: f32,
    cv: Vec3,
    h: f32,
    mu_s: f32,
    mu_k: f32,
) -> Vec3 {
    let c = p_ftl + n * pen;
    let d_a = (a - c).dot(n);
    if d_a.abs() < l {
        let p_on = apply_coulomb(c, prev_p, cv, n, pen, h, mu_s, mu_k);
        let tang = (p_on - a) - n * (p_on - a).dot(n);
        let r_t = (l * l - d_a * d_a).max(0.0).sqrt();
        a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t
    } else if d_a <= -l {
        a + n * l
    } else {
        p_ftl
    }
}

/// CPU reference coupled Cosserat solver for variable-length hair & fur grooms.
pub struct CpuGroomSolver {
    bindings: Vec<RootBinding>,
    strands: Vec<GpuStrand>,
    rest: Vec<GpuRest>,
    state: Vec<GpuParticle>,
    point_masses: Vec<f64>,
    prev_roots: Vec<(Vec3, Quat)>,
    settings: GroomSettings,
    grid_buckets: u32,
    clump_count: u32,
    grid: Vec<i32>,
    seg_head: Vec<i32>,
    seg_next: Vec<i32>,
    seg_acc: Vec<i32>,
    scratch: StrandScratch,
    max_strand_len: usize,
    center: Vec3,
    max_edge_len: f32,
    max_radius: f32,
    time: f32,
}

#[derive(Clone, Copy, Default)]
struct CachedSegPlane {
    active: bool,
    s: f32,
    plane_d: f32,
    normal: Vec3,
    velocity: Vec3,
}

#[derive(Clone, Default)]
struct StrandScratch {
    aba: Vec<AbaJoint>,
    x_cur: Vec<Vec3>,
    cert_gap: Vec<f32>,
    seg_planes: Vec<[CachedSegPlane; 2]>,
    before: Vec<Vec3>,
}

impl StrandScratch {
    fn new(max_len: usize) -> Self {
        Self {
            aba: vec![AbaJoint::default(); max_len],
            x_cur: vec![Vec3::ZERO; max_len],
            cert_gap: vec![0.0; max_len],
            seg_planes: vec![[CachedSegPlane::default(); 2]; max_len],
            before: vec![Vec3::ZERO; max_len],
        }
    }
}

struct SubstepCtx<'a> {
    settings: GroomSettings,
    colliders: &'a Colliders,
    fields: &'a [ForceField],
    grid: &'a [i32],
    wind: Vec3,
    center: Vec3,
    h: f32,
    inv_frame_dt: f32,
    grid_buckets: u32,
    clump_count: u32,
    clump_off: usize,
    mesh_max_depth: f32,
    has_colliders: bool,
}

#[inline]
fn merge_diag(a: &mut GroomDiagnostics, b: GroomDiagnostics) {
    a.peak_strain = a.peak_strain.max(b.peak_strain);
    a.max_penetration = a.max_penetration.max(b.max_penetration);
    a.max_disp = a.max_disp.max(b.max_disp);
    a.max_speed = a.max_speed.max(b.max_speed);
    a.contacts = a.contacts.saturating_add(b.contacts);
}

#[inline]
fn split_strand_slices<'a>(
    state: &'a mut [GpuParticle],
    strands: &[GpuStrand],
) -> Vec<&'a mut [GpuParticle]> {
    let mut out = Vec::with_capacity(strands.len());
    let mut rem = state;
    for st in strands {
        let (head, tail) = rem.split_at_mut(st.len as usize);
        out.push(head);
        rem = tail;
    }
    out
}

#[inline]
fn project_edge_slice(state: &mut [GpuParticle], rest: &[GpuRest], i0: usize) {
    let i1 = i0 + 1;
    let l = rest[i1].rest_len;
    let w0 = rest[i0].inv_mass;
    let w1 = rest[i1].inv_mass;
    let wsum = w0 + w1;
    if wsum <= 0.0 {
        return;
    }
    let x0 = Vec3::from_slice(&state[i0].pos[..3]);
    let x1 = Vec3::from_slice(&state[i1].pos[..3]);
    let d = x1 - x0;
    let dist = d.length();
    if dist <= 1e-12 {
        return;
    }
    let corr = d * ((dist - l) / (dist * wsum));
    let nx0 = x0 + corr * w0;
    let nx1 = x1 - corr * w1;
    state[i0].pos[0] = nx0.x;
    state[i0].pos[1] = nx0.y;
    state[i0].pos[2] = nx0.z;
    state[i1].pos[0] = nx1.x;
    state[i1].pos[1] = nx1.y;
    state[i1].pos[2] = nx1.z;
}

/// Exact O(N) Implicit Articulated-Body Algorithm (ABA) for one strand slice.
fn solve_aba_slice(
    state: &mut [GpuParticle],
    rest: &[GpuRest],
    scratch: &mut StrandScratch,
    l_ref: f32,
    pin: Vec3,
    q_root: [f32; 4],
    h2: f32,
) {
    let len = state.len();
    let n_edges = len - 1;
    let inv_l = 1.0 / l_ref.max(1e-9);

    scratch.x_cur[0] = pin;
    for e in 0..n_edges {
        let q = state[e].prev_quat;
        state[e].quat = q;
        let l = rest[e + 1].rest_len;
        scratch.x_cur[e + 1] = scratch.x_cur[e] + qrot_z(q) * l;
    }

    for _ in 0..2 {
        let mut i_plus = Mat3::ZERO;
        let mut s_plus = Mat3::ZERO;
        let mut m_plus = Mat3::ZERO;
        let mut pw_plus = Vec3::ZERO;
        let mut pu_plus = Vec3::ZERO;
        let mut f_cum = Vec3::ZERO;

        for e in (0..n_edges).rev() {
            let re = rest[e];
            let rn = rest[e + 1];
            let alpha = rn.stiff[2];
            let x_star = Vec3::from_slice(&state[e + 1].pos[..3]);
            let d_i = (x_star - scratch.x_cur[e + 1]) * inv_l;

            m_plus += Mat3::from_diagonal(Vec3::splat(alpha));
            let fd = d_i * alpha;
            pu_plus += fd;
            f_cum += fd;

            let r = (scratch.x_cur[e + 1] - scratch.x_cur[e]) * inv_l;
            let r_mat = skew(r);
            let s_e = s_plus + r_mat * m_plus;
            let mut i_e = sym3(
                i_plus + r_mat * s_plus.transpose() - s_plus * r_mat - r_mat * m_plus * r_mat,
            );
            let pw_e = pw_plus + r.cross(pu_plus);
            let pu_e = pu_plus;

            let i_rot = re.stiff[3].max(1e-6);
            i_e += Mat3::from_diagonal(Vec3::splat(i_rot));

            let g_stiff = r.dot(f_cum);
            if g_stiff > 0.0 {
                let t_e = safe_unit(r, Vec3::Z);
                i_e += (Mat3::IDENTITY - outer(t_e, t_e)) * g_stiff;
            }

            let q_prev = if e == 0 { q_root } else { state[e - 1].quat };
            let q_cur = state[e].quat;
            let theta = qlog(qmul_raw(qconj_raw(q_prev), q_cur));
            let theta0 = Vec3::new(re.omega0[0], re.omega0[1], re.omega0[2]);
            let dth = theta - theta0;
            let kb = re.stiff[0] * h2;
            let kt = re.stiff[1] * h2;
            let tau_loc = Vec3::new(kb * dth.x, kb * dth.y, kt * dth.z);
            let tau = qrot(q_prev, tau_loc);
            let axis = qrot_z(q_prev);
            let k_mat = Mat3::from_diagonal(Vec3::splat(kb)) + outer(axis, axis) * (kt - kb);

            let d_mat = inv_spd3(i_e + k_mat);
            let b = pw_e - tau;
            scratch.aba[e] = AbaJoint {
                d: d_mat,
                i_mat: i_e,
                s_mat: s_e,
                b,
                w: Vec3::ZERO,
            };

            let kd = k_mat * d_mat;
            let id = i_e * d_mat;
            i_plus = sym3(kd * i_e);
            s_plus = kd * s_e;
            let st = s_e.transpose();
            m_plus = sym3(m_plus - st * (d_mat * s_e));
            m_plus.x_axis.x = m_plus.x_axis.x.max(0.0);
            m_plus.y_axis.y = m_plus.y_axis.y.max(0.0);
            m_plus.z_axis.z = m_plus.z_axis.z.max(0.0);
            pw_plus = kd * pw_e + id * tau;
            pu_plus = pu_e - st * (d_mat * b);
        }

        let mut w_prev = Vec3::ZERO;
        let mut u_cur = Vec3::ZERO;
        let mut max_w = 0.0f32;
        for e in 0..n_edges {
            let j = scratch.aba[e];
            let dtheta = j.d * (j.b - j.i_mat * w_prev - j.s_mat * u_cur);
            let w = w_prev + dtheta;
            let r = (scratch.x_cur[e + 1] - scratch.x_cur[e]) * inv_l;
            u_cur += w.cross(r);
            w_prev = w;
            scratch.aba[e].w = w;
            max_w = max_w.max(w.length());
        }

        if !max_w.is_finite() {
            break;
        }
        let step_scale = if max_w > 0.75 { 0.75 / max_w } else { 1.0 };
        for e in 0..n_edges {
            let w = scratch.aba[e].w * step_scale;
            let q = qnorm_raw(qmul_raw(qexp(w), state[e].quat));
            state[e].quat = q;
            let l = rest[e + 1].rest_len;
            scratch.x_cur[e + 1] = scratch.x_cur[e] + qrot_z(q) * l;
        }
        if max_w < 1e-6 {
            break;
        }
    }

    for i in 1..len {
        let p = scratch.x_cur[i];
        state[i].pos[0] = p.x;
        state[i].pos[1] = p.y;
        state[i].pos[2] = p.z;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_seg_plane(
    state: &mut [GpuParticle],
    rest: &[GpuRest],
    e: usize,
    a: Vec3,
    b: Vec3,
    seg_s: f32,
    normal: Vec3,
    velocity: Vec3,
    pen: f32,
) -> bool {
    let i0 = e;
    let i1 = e + 1;
    let w0 = rest[i0].inv_mass;
    let w1 = rest[i1].inv_mass;
    let c1 = if w0 == 0.0 { seg_s.max(0.05) } else { seg_s };
    let c0 = 1.0 - c1;
    let denom = w0 * c0 * c0 + w1 * c1 * c1;
    if denom <= 1e-12 {
        return false;
    }
    let delta = normal * (pen / denom);
    if w0 > 0.0 {
        let na = a + delta * (w0 * c0);
        state[i0].pos[0] = na.x;
        state[i0].pos[1] = na.y;
        state[i0].pos[2] = na.z;
        state[i0].prev_pos[3] += pen * c0;
        if state[i0].ang_vel[3] < 0.5 {
            state[i0].vel = [normal.x, normal.y, normal.z, na.dot(normal)];
            state[i0].ang_vel = [velocity.x, velocity.y, velocity.z, 2.0];
        } else if c0 > 0.1 {
            state[i0].ang_vel[3] = 2.0;
        }
    }
    if w1 > 0.0 {
        let nb = b + delta * (w1 * c1);
        state[i1].pos[0] = nb.x;
        state[i1].pos[1] = nb.y;
        state[i1].pos[2] = nb.z;
        state[i1].prev_pos[3] += pen * c1;
        if state[i1].ang_vel[3] < 0.5 {
            state[i1].vel = [normal.x, normal.y, normal.z, nb.dot(normal)];
            state[i1].ang_vel = [velocity.x, velocity.y, velocity.z, 2.0];
        } else if c1 > 0.1 {
            state[i1].ang_vel[3] = 2.0;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn solve_one_strand_substep(
    st: GpuStrand,
    rt: &GpuRoot,
    rest: &[GpuRest],
    state: &mut [GpuParticle],
    ctx: &SubstepCtx<'_>,
    scratch: &mut StrandScratch,
    sim_time: f32,
    t0: f32,
    t1: f32,
    vel_reset: bool,
    exact_pen: bool,
) -> GroomDiagnostics {
    let s = ctx.settings;
    let h = ctx.h;
    let h2 = h * h;
    let inv_frame_dt = ctx.inv_frame_dt;
    let gravity = Vec3::from(s.gravity);
    let lin_damp = (-h * s.damping).exp();
    let drag_base = s.air_density / (s.density * PI);
    let drag_n = drag_base * s.normal_drag;
    let drag_t = drag_base * s.tangent_drag;
    let eulerian = s.interaction.has_eulerian();
    let cell_size = s.interaction.cell_size;
    let inv_cell = 1.0 / cell_size;
    let mask = ctx.grid_buckets - 1;
    let fric_blend = 1.0 - (-s.interaction.friction * h).exp();
    let has_colliders = ctx.has_colliders;
    let colliders = ctx.colliders;

    let len = state.len();
    let n_edges = len - 1;
    let p0 = Vec3::new(rt.prev_pos[0], rt.prev_pos[1], rt.prev_pos[2]);
    let p1 = Vec3::new(rt.curr_pos[0], rt.curr_pos[1], rt.curr_pos[2]);
    let pin = p0.lerp(p1, t1);
    let q_root = qnorm_raw([
        rt.prev_q[0] + (rt.curr_q[0] - rt.prev_q[0]) * t1,
        rt.prev_q[1] + (rt.curr_q[1] - rt.prev_q[1]) * t1,
        rt.prev_q[2] + (rt.curr_q[2] - rt.prev_q[2]) * t1,
        rt.prev_q[3] + (rt.curr_q[3] - rt.prev_q[3]) * t1,
    ]);

    // 1. Save root & predict unconstrained positions x_star.
    state[0].prev_pos = state[0].pos;
    state[0].pos[0] = pin.x;
    state[0].pos[1] = pin.y;
    state[0].pos[2] = pin.z;

    for i in 1..len {
        let r = rest[i];
        let old_pos = Vec3::from_slice(&state[i].pos[..3]);
        let prev_parent = Vec3::from_slice(&state[i - 1].prev_pos[..3]);
        state[i].prev_pos = [old_pos.x, old_pos.y, old_pos.z, 0.0];

        let mut v = if vel_reset {
            Vec3::ZERO
        } else {
            Vec3::from_slice(&state[i].vel[..3])
        };
        let mut acc = gravity;
        for f in ctx.fields {
            acc += f.eval(old_pos);
        }

        if eulerian {
            let ix = (old_pos.x * inv_cell).floor() as i32;
            let iy = (old_pos.y * inv_cell).floor() as i32;
            let iz = (old_pos.z * inv_cell).floor() as i32;
            let base = hash_cell(ix, iy, iz, mask) * 8;
            let rho = ctx.grid[base] as f32 / GRID_MASS_SCALE;
            if rho > 1e-4 {
                let cell_center = Vec3::new(
                    (ix as f32 + 0.5) * cell_size,
                    (iy as f32 + 0.5) * cell_size,
                    (iz as f32 + 0.5) * cell_size,
                );
                let com = cell_center
                    + Vec3::new(
                        ctx.grid[base + 4] as f32,
                        ctx.grid[base + 5] as f32,
                        ctx.grid[base + 6] as f32,
                    ) / (rho * GRID_POS_SCALE);
                if s.interaction.friction > 0.0 {
                    let v_mean = Vec3::new(
                        ctx.grid[base + 1] as f32,
                        ctx.grid[base + 2] as f32,
                        ctx.grid[base + 3] as f32,
                    ) / (rho * GRID_VEL_SCALE);
                    v += (v_mean - v) * fric_blend;
                }
                if s.interaction.repulsion > 0.0 && rho > s.interaction.target_density {
                    let sample_rho = |dx: i32, dy: i32, dz: i32| -> f32 {
                        ctx.grid[hash_cell(ix + dx, iy + dy, iz + dz, mask) * 8] as f32
                            / GRID_MASS_SCALE
                    };
                    let grad = Vec3::new(
                        sample_rho(1, 0, 0) - sample_rho(-1, 0, 0),
                        sample_rho(0, 1, 0) - sample_rho(0, -1, 0),
                        sample_rho(0, 0, 1) - sample_rho(0, 0, -1),
                    ) * 0.5;
                    let away = safe_unit(old_pos - com, Vec3::ZERO);
                    let mut push = -grad + away * 0.5;
                    let plen = push.length();
                    if plen > 4.0 {
                        push *= 4.0 / plen;
                    }
                    let excess = rho - s.interaction.target_density;
                    acc += push * (s.interaction.repulsion * excess);
                }
                if s.interaction.cohesion > 0.0 && rho > 1.0 {
                    acc += (com - old_pos) * s.interaction.cohesion;
                }
            }
            if s.interaction.clump > 0.0 && st.clump_id < ctx.clump_count {
                let bin = ((r.u * CLUMP_BINS as f32) as usize).min(CLUMP_BINS - 1);
                let cb = ctx.clump_off + (st.clump_id as usize * CLUMP_BINS + bin) * 4;
                let cm = ctx.grid[cb] as f32 / GRID_MASS_SCALE;
                if cm > 1e-4 {
                    let cpos = ctx.center
                        + Vec3::new(
                            ctx.grid[cb + 1] as f32,
                            ctx.grid[cb + 2] as f32,
                            ctx.grid[cb + 3] as f32,
                        ) / (cm * GRID_POS_SCALE);
                    acc += (cpos - old_pos) * (s.interaction.clump * r.u);
                }
            }
        }

        // Anisotropic aerodynamic drag + 3D curl-noise wind.
        if s.air_density > 0.0 {
            let mut air = ctx.wind;
            if s.wind_turbulence > 0.0 {
                air += curl_noise_3d(old_pos * s.wind_frequency, sim_time * s.wind_speed)
                    * s.wind_turbulence;
            }
            let tang = safe_unit(old_pos - prev_parent, Vec3::NEG_Z);
            let rel = air - v;
            let rel_t = tang * rel.dot(tang);
            let rel_n = rel - rel_t;
            let rad = r.radius.max(1e-5);
            let dv = slip_delta(rel_t, drag_t / rad, h) + slip_delta(rel_n, drag_n / rad, h);
            v += dv;
        }
        v = v * lin_damp + acc * h;

        let pred = old_pos + v * h;
        state[i].pos[0] = pred.x;
        state[i].pos[1] = pred.y;
        state[i].pos[2] = pred.z;
        state[i].vel = [0.0; 4];
        state[i].ang_vel = [0.0; 4];
    }
    for p in state.iter_mut().take(n_edges) {
        p.prev_quat = p.quat;
    }
    state[0].ang_vel = [0.0; 4];

    // 2. Exact O(N) coupled Implicit ABA Cosserat-rod solve.
    solve_aba_slice(state, rest, scratch, st.l_ref, pin, q_root, h2);

    // 3. Vertex + continuous segment-vs-triangle/edge collision + inextensible polish.
    let mut touched_any = false;
    if has_colliders {
        let has_mesh = colliders.mesh.as_ref().is_some_and(|m| !m.is_empty());
        scratch.cert_gap[0] = 0.0;
        for i in 1..len {
            let clearance = rest[i].radius + s.margin;
            let prev_p = Vec3::from_slice(&state[i].prev_pos[..3]);
            let cur_p = Vec3::from_slice(&state[i].pos[..3]);
            let hit = query_contact(colliders, prev_p, cur_p, clearance, t0, t1, inv_frame_dt);
            let cap = if has_mesh {
                (clearance.max(ctx.mesh_max_depth) - clearance).max(0.0)
            } else {
                f32::INFINITY
            };
            scratch.cert_gap[i] = hit.gap.min(cap);
            if hit.gap < 0.025 {
                let plane_d = cur_p.dot(hit.normal) - hit.gap;
                state[i].vel = [hit.normal.x, hit.normal.y, hit.normal.z, plane_d];
                state[i].ang_vel = [hit.velocity.x, hit.velocity.y, hit.velocity.z, 1.0];
            }
        }
        for sp in scratch.seg_planes.iter_mut().take(n_edges) {
            sp[0].active = false;
            sp[1].active = false;
        }

        for it in 0..s.iterations {
            let mut iter_hit = false;

            // a) Cached vertex contact planes.
            for p_state in state.iter_mut().take(len).skip(1) {
                if p_state.ang_vel[3] > 0.5 {
                    let cn = Vec3::from_slice(&p_state.vel[..3]);
                    let plane_d = p_state.vel[3];
                    let mut p = Vec3::from_slice(&p_state.pos[..3]);
                    let gap = p.dot(cn) - plane_d;
                    if gap < 0.0 {
                        let pen = -gap;
                        p += cn * pen;
                        p_state.pos[0] = p.x;
                        p_state.pos[1] = p.y;
                        p_state.pos[2] = p.z;
                        p_state.prev_pos[3] += pen;
                        p_state.ang_vel[3] = 2.0;
                        iter_hit = true;
                    }
                }
            }

            // b) Continuous segment-vs-triangle/edge collision (red-black, barycentric (1-s, s)).
            //    Query BVH once on `it == 0` (pruned by triangle inequality from certified
            //    endpoint gaps) and reuse the linearized segment plane on `it > 0`; FTL polish
            //    below performs exact BVH verification after coupling.
            for parity in [0usize, 1usize] {
                for e in (parity..n_edges).step_by(2) {
                    let a = Vec3::from_slice(&state[e].pos[..3]);
                    let b = Vec3::from_slice(&state[e + 1].pos[..3]);
                    if it == 0 {
                        let l = rest[e + 1].rest_len;
                        let prev_a = Vec3::from_slice(&state[e].prev_pos[..3]);
                        let prev_b = Vec3::from_slice(&state[e + 1].prev_pos[..3]);
                        let half_l = 0.5 * l + 1e-3;
                        let moved = a.distance(prev_a).max(b.distance(prev_b));
                        let cert_clear = if e > 0 {
                            scratch.cert_gap[e] > half_l + moved
                                && scratch.cert_gap[e + 1] > half_l + moved
                        } else {
                            scratch.cert_gap[1] > l + 1e-3 + moved
                        };
                        if cert_clear {
                            continue;
                        }
                        let ca = rest[e].radius + s.margin;
                        let cb = rest[e + 1].radius + s.margin;
                        let sh = query_segment_contact(
                            colliders,
                            prev_a,
                            prev_b,
                            a,
                            b,
                            ca,
                            cb,
                            t0,
                            t1,
                            inv_frame_dt,
                        );
                        if sh.gap < 0.0 {
                            let cp = a.lerp(b, sh.s);
                            scratch.seg_planes[e][0] = CachedSegPlane {
                                active: true,
                                s: sh.s,
                                plane_d: cp.dot(sh.normal) - sh.gap,
                                normal: sh.normal,
                                velocity: sh.velocity,
                            };
                            if apply_seg_plane(
                                state,
                                rest,
                                e,
                                a,
                                b,
                                sh.s,
                                sh.normal,
                                sh.velocity,
                                -sh.gap,
                            ) {
                                iter_hit = true;
                            }
                        }
                    } else {
                        let mut ca_p = a;
                        let mut cb_p = b;
                        // On it == 1, capture a second distinct mesh-edge contact on active
                        // segments so a segment spanning two dense-mesh edges settles uniquely
                        // instead of seesawing between them across substeps.
                        if it == 1 && scratch.seg_planes[e][0].active {
                            let prev_a = Vec3::from_slice(&state[e].prev_pos[..3]);
                            let prev_b = Vec3::from_slice(&state[e + 1].prev_pos[..3]);
                            let ca = rest[e].radius + s.margin;
                            let cb = rest[e + 1].radius + s.margin;
                            let sh = query_segment_contact(
                                colliders,
                                prev_a,
                                prev_b,
                                ca_p,
                                cb_p,
                                ca,
                                cb,
                                t0,
                                t1,
                                inv_frame_dt,
                            );
                            if sh.gap < 0.0 {
                                let cp = ca_p.lerp(cb_p, sh.s);
                                scratch.seg_planes[e][1] = CachedSegPlane {
                                    active: true,
                                    s: sh.s,
                                    plane_d: cp.dot(sh.normal) - sh.gap,
                                    normal: sh.normal,
                                    velocity: sh.velocity,
                                };
                            }
                        }
                        for sp in scratch.seg_planes[e] {
                            if sp.active {
                                let cp = ca_p.lerp(cb_p, sp.s);
                                let gap = cp.dot(sp.normal) - sp.plane_d;
                                if gap < 0.0
                                    && apply_seg_plane(
                                        state,
                                        rest,
                                        e,
                                        ca_p,
                                        cb_p,
                                        sp.s,
                                        sp.normal,
                                        sp.velocity,
                                        -gap,
                                    )
                                {
                                    iter_hit = true;
                                    ca_p = Vec3::from_slice(&state[e].pos[..3]);
                                    cb_p = Vec3::from_slice(&state[e + 1].pos[..3]);
                                }
                            }
                        }
                    }
                }
            }

            if !iter_hit {
                break;
            }
            touched_any = true;

            // c) Red-black inextensible distance projection (2 sweeps).
            for _ in 0..2 {
                for e in (0..n_edges).step_by(2) {
                    project_edge_slice(state, rest, e);
                }
                for e in (1..n_edges).step_by(2) {
                    project_edge_slice(state, rest, e);
                }
            }
        }

        // d) Apply Coulomb friction using the accumulated normal impulse,
        //    then exact closed-form sphere-plane FTL polish (vertex + segment).
        if touched_any {
            for p_state in state.iter_mut().take(len).skip(1) {
                let pen_acc = p_state.prev_pos[3];
                if pen_acc > 0.0 && p_state.ang_vel[3] > 0.5 {
                    let cn = Vec3::from_slice(&p_state.vel[..3]);
                    let cv = Vec3::from_slice(&p_state.ang_vel[..3]);
                    let prev_p = Vec3::from_slice(&p_state.prev_pos[..3]);
                    let p = Vec3::from_slice(&p_state.pos[..3]);
                    let pf = apply_coulomb(
                        p,
                        prev_p,
                        cv,
                        cn,
                        pen_acc,
                        h,
                        s.static_friction,
                        s.kinetic_friction,
                    );
                    p_state.pos[0] = pf.x;
                    p_state.pos[1] = pf.y;
                    p_state.pos[2] = pf.z;
                }
            }
            for i in 1..len {
                let l = rest[i].rest_len;
                let a = Vec3::from_slice(&state[i - 1].pos[..3]);
                let prev_a = Vec3::from_slice(&state[i - 1].prev_pos[..3]);
                let p = Vec3::from_slice(&state[i].pos[..3]);
                let prev_p = Vec3::from_slice(&state[i].prev_pos[..3]);
                let fallback = qrot_z(state[i - 1].quat);
                let mut p_ftl = a + safe_unit(p - a, fallback) * l;

                let clear_a = rest[i - 1].radius + s.margin;
                let clear_b = rest[i].radius + s.margin;
                let moved = p_ftl.distance(prev_p).max(a.distance(prev_a));
                let half_l = 0.5 * l + 1e-3;
                let cert_clear = if i > 1 {
                    scratch.cert_gap[i - 1] > half_l + moved
                        && scratch.cert_gap[i] > half_l + moved
                } else {
                    scratch.cert_gap[1] > l + 1e-3 + moved
                };
                let near = !cert_clear
                    || state[i].ang_vel[3] > 0.5
                    || state[i - 1].ang_vel[3] > 0.5;
                let n_pol = if near { 3 } else { 0 };
                for _ in 0..n_pol {
                    let mut moved_pol = false;
                    let hit =
                        query_contact(colliders, prev_p, p_ftl, clear_b, t0, t1, inv_frame_dt);
                    if hit.gap < 0.0 {
                        p_ftl = project_sphere_plane(
                            a,
                            p_ftl,
                            prev_p,
                            l,
                            hit.normal,
                            -hit.gap,
                            hit.velocity,
                            h,
                            s.static_friction,
                            s.kinetic_friction,
                        );
                        state[i].vel = [
                            hit.normal.x,
                            hit.normal.y,
                            hit.normal.z,
                            p_ftl.dot(hit.normal),
                        ];
                        state[i].ang_vel = [hit.velocity.x, hit.velocity.y, hit.velocity.z, 2.0];
                        moved_pol = true;
                    }
                    let sh = query_segment_contact(
                        colliders,
                        prev_a,
                        prev_p,
                        a,
                        p_ftl,
                        clear_a,
                        clear_b,
                        t0,
                        t1,
                        inv_frame_dt,
                    );
                    if sh.gap < -1e-6 && sh.s > 0.1 {
                        let req_pen = ((-sh.gap) / sh.s).min(l * 0.5);
                        p_ftl = project_sphere_plane(
                            a,
                            p_ftl,
                            prev_p,
                            l,
                            sh.normal,
                            req_pen,
                            sh.velocity,
                            h,
                            s.static_friction,
                            s.kinetic_friction,
                        );
                        state[i].vel = [
                            sh.normal.x,
                            sh.normal.y,
                            sh.normal.z,
                            p_ftl.dot(sh.normal),
                        ];
                        state[i].ang_vel = [sh.velocity.x, sh.velocity.y, sh.velocity.z, 2.0];
                        moved_pol = true;
                    }
                    if !moved_pol {
                        break;
                    }
                }
                state[i].pos[0] = p_ftl.x;
                state[i].pos[1] = p_ftl.y;
                state[i].pos[2] = p_ftl.z;
            }
        }
    }

    // 4. Velocity update (strictly inelastic e = 0 normal projection on active contacts),
    //    twist-preserving swing alignment, & honest diagnostics.
    let mut diag = GroomDiagnostics::default();
    let r_prev = Vec3::from_slice(&state[0].prev_pos[..3]);
    let rv = (pin - r_prev) / h;
    state[0].vel = [rv.x, rv.y, rv.z, 0.0];

    for i in 1..len {
        let prev_p = Vec3::from_slice(&state[i].prev_pos[..3]);
        let p = Vec3::from_slice(&state[i].pos[..3]);
        let parent = Vec3::from_slice(&state[i - 1].pos[..3]);
        let prev_parent = Vec3::from_slice(&state[i - 1].prev_pos[..3]);
        let mut new_v = (p - prev_p) / h;
        let cflag = state[i].ang_vel[3];
        if cflag > 1.5 {
            let cn = Vec3::from_slice(&state[i].vel[..3]);
            let cv = Vec3::from_slice(&state[i].ang_vel[..3]);
            let un = (new_v - cv).dot(cn);
            new_v -= cn * un;
            diag.contacts += 1;
        }
        state[i].vel = [new_v.x, new_v.y, new_v.z, 0.0];

        let l = rest[i].rest_len;
        let strain = (p.distance(parent) / l - 1.0).abs();
        let disp = p.distance(prev_p);
        diag.peak_strain = diag.peak_strain.max(strain);
        diag.max_disp = diag.max_disp.max(disp);
        diag.max_speed = diag.max_speed.max(new_v.length());

        if exact_pen && has_colliders {
            let clear_a = rest[i - 1].radius + s.margin;
            let clear_b = rest[i].radius + s.margin;
            let hit = query_contact(colliders, prev_p, p, clear_b, t0, t1, inv_frame_dt);
            if hit.gap < 0.0 {
                diag.max_penetration = diag.max_penetration.max(-hit.gap);
            }
            let sh = query_segment_contact(
                colliders,
                prev_parent,
                prev_p,
                parent,
                p,
                clear_a,
                clear_b,
                t0,
                t1,
                inv_frame_dt,
            );
            if sh.gap < 0.0 {
                diag.max_penetration = diag.max_penetration.max(-sh.gap);
            }
        }
    }

    if touched_any {
        for e in 0..n_edges {
            let a = Vec3::from_slice(&state[e].pos[..3]);
            let b = Vec3::from_slice(&state[e + 1].pos[..3]);
            let q_raw = state[e].quat;
            state[e].quat = qswing_z(q_raw, safe_unit(b - a, qrot_z(q_raw)));
        }
    }
    for p_state in state.iter_mut().take(n_edges) {
        let q = p_state.quat;
        let pq = p_state.prev_quat;
        let w = qlog(qmul_raw(qconj_raw(pq), q)) / h;
        p_state.ang_vel = [w.x, w.y, w.z, 0.0];
    }

    diag
}

impl CpuGroomSolver {
    pub fn new(
        groom: &Groom,
        settings: GroomSettings,
        initial_rigid: RigidFrame,
        initial_skin: Option<&SkinMesh>,
    ) -> Result<Self, Error> {
        let (compiled, roots) = compile_groom(groom, &settings, initial_rigid, initial_skin)?;
        let np = compiled.particles.len();
        let grid_buckets = if settings.interaction.is_active() {
            settings.interaction.resolved_buckets(np)
        } else {
            64
        };
        let clump_words = if settings.interaction.clump > 0.0 {
            compiled.clump_count as usize * CLUMP_BINS * 4
        } else {
            4
        };
        let grid = vec![0i32; grid_buckets as usize * 8 + clump_words];
        let (seg_head, seg_next, seg_acc) = if settings.interaction.self_contact {
            (
                vec![0i32; grid_buckets as usize],
                vec![0i32; np],
                vec![0i32; np * 4],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let max_len = groom.max_strand_len();
        Ok(Self {
            bindings: groom.bindings.clone(),
            strands: compiled.strands,
            rest: compiled.rest,
            state: compiled.particles,
            point_masses: compiled.point_masses,
            prev_roots: roots,
            settings,
            grid_buckets,
            clump_count: compiled.clump_count,
            grid,
            seg_head,
            seg_next,
            seg_acc,
            scratch: StrandScratch::new(max_len),
            max_strand_len: max_len,
            center: compiled.center,
            max_edge_len: compiled.max_edge_len,
            max_radius: compiled.max_radius,
            time: 0.0,
        })
    }

    pub fn settings(&self) -> &GroomSettings {
        &self.settings
    }

    pub fn set_settings(&mut self, settings: GroomSettings) -> Result<(), Error> {
        settings.validate()?;
        let np = self.state.len();
        if settings.interaction.is_active() {
            let buckets = settings.interaction.resolved_buckets(np);
            let clump_words = if settings.interaction.clump > 0.0 {
                self.clump_count as usize * CLUMP_BINS * 4
            } else {
                4
            };
            let need = buckets as usize * 8 + clump_words;
            if self.grid.len() < need || buckets != self.grid_buckets {
                self.grid_buckets = buckets;
                self.grid.resize(need, 0);
            }
            if settings.interaction.self_contact {
                if self.seg_head.len() != self.grid_buckets as usize {
                    self.seg_head.resize(self.grid_buckets as usize, 0);
                }
                if self.seg_next.len() != np {
                    self.seg_next.resize(np, 0);
                    self.seg_acc.resize(np * 4, 0);
                }
            }
        }
        let stiff_changed = settings.young_modulus != self.settings.young_modulus
            || settings.poisson != self.settings.poisson
            || settings.bend_compliance != self.settings.bend_compliance
            || settings.twist_compliance != self.settings.twist_compliance
            || settings.root_stiffness != self.settings.root_stiffness
            || settings.stiffness_taper != self.settings.stiffness_taper
            || settings.density != self.settings.density;
        self.settings = settings;
        if stiff_changed {
            recompute_rest_stiff(&self.strands, &mut self.rest, &self.settings);
        }
        Ok(())
    }

    /// Overwrite current particle positions (e.g. warm-starting from a previous
    /// frame's settled pose or testing curl spring-back) and zero velocities.
    pub fn set_positions(&mut self, points: &[[f32; 3]]) -> Result<(), Error> {
        self.set_state(points, None)
    }

    /// Overwrite current particle positions and optional world-space velocities.
    pub fn set_state(
        &mut self,
        points: &[[f32; 3]],
        velocities: Option<&[[f32; 3]]>,
    ) -> Result<(), Error> {
        self.set_state_with_orientations(points, velocities, None)
    }

    /// Overwrite current particle positions, optional world-space velocities, and
    /// optional per-edge material-frame orientations (`[qx, qy, qz, qw]`, length
    /// `edge_count`) so axial twist is preserved drift-free across restarts and
    /// frame-by-frame raw calls.
    pub fn set_state_with_orientations(
        &mut self,
        points: &[[f32; 3]],
        velocities: Option<&[[f32; 3]]>,
        orientations: Option<&[[f32; 4]]>,
    ) -> Result<(), Error> {
        if points.len() != self.state.len() || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("invalid solver position override"));
        }
        if let Some(vels) = velocities
            && (vels.len() != self.state.len() || vels.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err(Error::Invalid("invalid solver velocity override"));
        }
        let edge_count = self.state.len().saturating_sub(self.strands.len());
        if let Some(qs) = orientations
            && (qs.len() != edge_count
                || qs.iter().any(|&q| {
                    let v = Quat::from_array(q);
                    !v.is_finite() || v.length_squared() <= 1e-12
                }))
        {
            return Err(Error::Invalid("invalid solver orientation override"));
        }
        for (i, (p, &xyz)) in self.state.iter_mut().zip(points).enumerate() {
            p.pos[0] = xyz[0];
            p.pos[1] = xyz[1];
            p.pos[2] = xyz[2];
            p.prev_pos = p.pos;
            p.vel = match velocities {
                Some(vs) => [vs[i][0], vs[i][1], vs[i][2], 0.0],
                None => [0.0; 4],
            };
            p.ang_vel = [0.0; 4];
        }
        let mut e_cursor = 0usize;
        for (s, st) in self.strands.iter().enumerate() {
            let start = st.offset as usize;
            let len = st.len as usize;
            let mut prev_q = self.prev_roots[s].1;
            for e in 0..len - 1 {
                let q = if let Some(qs) = orientations {
                    let raw = Quat::from_array(qs[e_cursor + e]);
                    if (raw.length_squared() - 1.0).abs() > 1e-6 {
                        raw.normalize()
                    } else {
                        raw
                    }
                } else {
                    let a = Vec3::from_slice(&self.state[start + e].pos[..3]);
                    let b = Vec3::from_slice(&self.state[start + e + 1].pos[..3]);
                    let t = safe_unit(b - a, prev_q * Vec3::Z);
                    crate::transport(prev_q, t)
                };
                self.state[start + e].quat = q.to_array();
                self.state[start + e].prev_quat = q.to_array();
                prev_q = q;
            }
            self.state[start + len - 1].quat = prev_q.to_array();
            self.state[start + len - 1].prev_quat = prev_q.to_array();
            e_cursor += len - 1;
        }
        Ok(())
    }

    pub fn points(&self) -> Vec<[f32; 3]> {
        self.state
            .iter()
            .map(|p| [p.pos[0], p.pos[1], p.pos[2]])
            .collect()
    }

    pub fn velocities(&self) -> Vec<[f32; 3]> {
        self.state
            .iter()
            .map(|p| [p.vel[0], p.vel[1], p.vel[2]])
            .collect()
    }

    pub fn orientations(&self) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(self.state.len().saturating_sub(self.strands.len()));
        for st in &self.strands {
            let start = st.offset as usize;
            let len = st.len as usize;
            for e in 0..len - 1 {
                out.push(self.state[start + e].quat);
            }
        }
        out
    }

    /// Gravitational potential energy `sum(-m_i * g · x_i)`.
    pub fn potential_energy(&self) -> f64 {
        let g = self.settings.gravity;
        let (gx, gy, gz) = (f64::from(g[0]), f64::from(g[1]), f64::from(g[2]));
        let mut e = 0.0f64;
        for (p, &m) in self.state.iter().zip(&self.point_masses) {
            e -= m * (gx * f64::from(p.pos[0]) + gy * f64::from(p.pos[1]) + gz * f64::from(p.pos[2]));
        }
        e
    }

    /// Advance the simulation by one frame (`1 / settings.fps`).
    pub fn step(&mut self, input: &StepInput<'_>) -> Result<GroomFrame, Error> {
        let diag = self.step_internal(input, false)?;
        Ok(GroomFrame {
            points: self.points(),
            velocities: self.velocities(),
            orientations: self.orientations(),
            diagnostics: diag,
        })
    }

    fn contact_cell_size(&self) -> f32 {
        let max_r = self.max_radius.max(self.settings.interaction.contact_radius);
        self.settings
            .interaction
            .cell_size
            .max(self.max_edge_len + 2.0 * max_r + 1e-4)
    }

    fn step_internal(
        &mut self,
        input: &StepInput<'_>,
        velocity_reset: bool,
    ) -> Result<GroomDiagnostics, Error> {
        let t_start = Instant::now();
        input.colliders.validate()?;
        for f in input.force_fields {
            f.validate()?;
        }
        if let Some(skin) = input.skin {
            skin.validate()?;
        }
        let wind = input.wind.unwrap_or(self.settings.wind);
        if wind.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite wind"));
        }
        let (roots, next_roots) = eval_roots(
            &self.bindings,
            input.rigid,
            input.skin,
            input.root_frames,
            &self.prev_roots,
        )?;

        let s = self.settings;
        let frame_dt = 1.0 / s.fps;
        let inv_frame_dt = s.fps;
        let h = frame_dt / s.substeps as f32;
        let eulerian = s.interaction.has_eulerian();
        let self_contact = s.interaction.self_contact;
        let clump_off = self.grid_buckets as usize * 8;

        let mut diag = GroomDiagnostics::default();
        for k in 0..s.substeps {
            let t0 = k as f32 / s.substeps as f32;
            let t1 = (k + 1) as f32 / s.substeps as f32;
            let is_last = k + 1 == s.substeps;
            let reset_now = velocity_reset && k == 0;
            if eulerian {
                self.scatter_grid(clump_off);
            }
            let mut sub_diag = self.solve_substep(
                &roots,
                input.colliders,
                input.force_fields,
                Vec3::from(wind),
                h,
                inv_frame_dt,
                t0,
                t1,
                clump_off,
                reset_now,
                is_last,
            );
            if self_contact {
                let sc_contacts =
                    self.solve_self_contact(input.colliders, h, inv_frame_dt, t0, t1, is_last, &mut sub_diag);
                sub_diag.contacts = sub_diag.contacts.saturating_add(sc_contacts);
            }
            diag.peak_strain = diag.peak_strain.max(sub_diag.peak_strain);
            if is_last {
                diag.max_penetration = sub_diag.max_penetration;
            }
            diag.max_disp = diag.max_disp.max(sub_diag.max_disp);
            diag.max_speed = diag.max_speed.max(sub_diag.max_speed);
            diag.contacts = diag.contacts.saturating_add(sub_diag.contacts);
            self.time += h;
        }

        if s.interaction.clump > 0.0 && !self.state.is_empty() {
            let mut sum = Vec3::ZERO;
            for p in &self.state {
                sum += Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
            }
            self.center = sum / self.state.len() as f32;
        }

        self.prev_roots = next_roots;
        diag.elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        Ok(diag)
    }

    fn scatter_grid(&mut self, clump_off: usize) {
        self.grid.fill(0);
        let cell_size = self.settings.interaction.cell_size;
        let inv_cell = 1.0 / cell_size;
        let mask = self.grid_buckets - 1;
        let do_clump = self.settings.interaction.clump > 0.0;

        for (idx, p) in self.state.iter().enumerate() {
            let r = &self.rest[idx];
            if r.inv_mass == 0.0 {
                continue;
            }
            let sid = p.pos[3].to_bits() as usize;
            let st = &self.strands[sid];
            let pop = st.population.clamp(0.01, 1000.0);
            let pos = Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
            let vel = Vec3::new(p.vel[0], p.vel[1], p.vel[2])
                .clamp(Vec3::splat(-64.0), Vec3::splat(64.0));

            let ix = (pos.x * inv_cell).floor() as i32;
            let iy = (pos.y * inv_cell).floor() as i32;
            let iz = (pos.z * inv_cell).floor() as i32;
            let cell_center = Vec3::new(
                (ix as f32 + 0.5) * cell_size,
                (iy as f32 + 0.5) * cell_size,
                (iz as f32 + 0.5) * cell_size,
            );
            let rel = pos - cell_center;
            let base = hash_cell(ix, iy, iz, mask) * 8;
            let m = (pop * GRID_MASS_SCALE).round() as i32;
            if m > 0 {
                self.grid[base] = self.grid[base].saturating_add(m);
                self.grid[base + 1] = self.grid[base + 1]
                    .saturating_add((vel.x * pop * GRID_VEL_SCALE).round() as i32);
                self.grid[base + 2] = self.grid[base + 2]
                    .saturating_add((vel.y * pop * GRID_VEL_SCALE).round() as i32);
                self.grid[base + 3] = self.grid[base + 3]
                    .saturating_add((vel.z * pop * GRID_VEL_SCALE).round() as i32);
                self.grid[base + 4] = self.grid[base + 4]
                    .saturating_add((rel.x * pop * GRID_POS_SCALE).round() as i32);
                self.grid[base + 5] = self.grid[base + 5]
                    .saturating_add((rel.y * pop * GRID_POS_SCALE).round() as i32);
                self.grid[base + 6] = self.grid[base + 6]
                    .saturating_add((rel.z * pop * GRID_POS_SCALE).round() as i32);
            }
            if do_clump && st.clump_id < self.clump_count {
                let bin = ((r.u * CLUMP_BINS as f32) as usize).min(CLUMP_BINS - 1);
                let cb = clump_off + (st.clump_id as usize * CLUMP_BINS + bin) * 4;
                let cp = (pos - self.center).clamp(Vec3::splat(-64.0), Vec3::splat(64.0));
                self.grid[cb] = self.grid[cb].saturating_add(m);
                self.grid[cb + 1] =
                    self.grid[cb + 1].saturating_add((cp.x * pop * GRID_POS_SCALE).round() as i32);
                self.grid[cb + 2] =
                    self.grid[cb + 2].saturating_add((cp.y * pop * GRID_POS_SCALE).round() as i32);
                self.grid[cb + 3] =
                    self.grid[cb + 3].saturating_add((cp.z * pop * GRID_POS_SCALE).round() as i32);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_substep(
        &mut self,
        roots: &[GpuRoot],
        colliders: &Colliders,
        fields: &[ForceField],
        wind: Vec3,
        h: f32,
        inv_frame_dt: f32,
        t0: f32,
        t1: f32,
        clump_off: usize,
        vel_reset: bool,
        exact_pen: bool,
    ) -> GroomDiagnostics {
        let mesh_max_depth = colliders
            .mesh
            .as_ref()
            .map_or(0.025, |m| m.max_penetration_depth);
        let ctx = SubstepCtx {
            settings: self.settings,
            colliders,
            fields,
            grid: &self.grid,
            wind,
            center: self.center,
            h,
            inv_frame_dt,
            grid_buckets: self.grid_buckets,
            clump_count: self.clump_count,
            clump_off,
            mesh_max_depth,
            has_colliders: !colliders.is_empty(),
        };
        let sim_time = self.time;
        let strands = &self.strands;
        let rest = &self.rest;
        let max_len = self.max_strand_len;

        if strands.len() >= PAR_STRAND_THRESHOLD {
            let mut slices = split_strand_slices(&mut self.state, strands);
            slices
                .par_iter_mut()
                .enumerate()
                .fold_with(
                    (StrandScratch::new(max_len), GroomDiagnostics::default()),
                    |(mut sc, mut acc), (sid, st_state)| {
                        let st = strands[sid];
                        let start = st.offset as usize;
                        let end = start + st.len as usize;
                        let d = solve_one_strand_substep(
                            st,
                            &roots[sid],
                            &rest[start..end],
                            st_state,
                            &ctx,
                            &mut sc,
                            sim_time,
                            t0,
                            t1,
                            vel_reset,
                            exact_pen,
                        );
                        merge_diag(&mut acc, d);
                        (sc, acc)
                    },
                )
                .map(|(_, d)| d)
                .reduce(GroomDiagnostics::default, |mut a, b| {
                    merge_diag(&mut a, b);
                    a
                })
        } else {
            let mut diag = GroomDiagnostics::default();
            for (sid, &st) in strands.iter().enumerate() {
                let start = st.offset as usize;
                let end = start + st.len as usize;
                let d = solve_one_strand_substep(
                    st,
                    &roots[sid],
                    &rest[start..end],
                    &mut self.state[start..end],
                    &ctx,
                    &mut self.scratch,
                    sim_time,
                    t0,
                    t1,
                    vel_reset,
                    exact_pen,
                );
                merge_diag(&mut diag, d);
            }
            diag
        }
    }

    /// Deterministic spatial-hash Jacobi capsule-capsule strand-strand contact
    /// with implicit-step effective-mass weighting, swept skew/parallel crossing CCD,
    /// barycentric-weighted Jacobi averaging, Coulomb friction, and collider re-clamping.
    #[allow(clippy::too_many_arguments)]
    fn solve_self_contact(
        &mut self,
        colliders: &Colliders,
        h: f32,
        inv_frame_dt: f32,
        t0: f32,
        t1: f32,
        is_last: bool,
        diag: &mut GroomDiagnostics,
    ) -> u32 {
        let s = self.settings;
        let cell = self.contact_cell_size();
        let inv_cell = 1.0 / cell;
        let mask = self.grid_buckets - 1;
        let cr = s.interaction.contact_radius;
        let mu_s = s.static_friction;
        let mu_k = s.kinetic_friction;
        let has_colliders = !colliders.is_empty();
        let np = self.state.len();
        let h2 = h * h;
        let mut total_contacts = 0u32;

        let eff_inv_mass = |rest: &[GpuRest], idx: usize, m_scale: f32| -> f32 {
            let r = rest[idx];
            if r.inv_mass == 0.0 {
                return 0.0;
            }
            let m_eff = (r.stiff[2] * m_scale).max(1e-20) * (1.0 + h2 * r.omega0[3]);
            1.0 / m_eff
        };

        for ci in 0..CONTACT_ITERS {
            self.seg_head.fill(0);
            self.seg_acc.fill(0);

            // 1. Insert each edge's swept midpoint into the intrusive linked-list spatial hash.
            for idx in 0..np {
                let sid = self.state[idx].pos[3].to_bits() as usize;
                let st = self.strands[sid];
                if idx + 1 >= (st.offset + st.len) as usize {
                    self.seg_next[idx] = 0;
                    continue;
                }
                let a = Vec3::from_slice(&self.state[idx].pos[..3]);
                let b = Vec3::from_slice(&self.state[idx + 1].pos[..3]);
                let pa = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                let pb = Vec3::from_slice(&self.state[idx + 1].prev_pos[..3]);
                let mid = (a + b + pa + pb) * 0.25;
                let ix = (mid.x * inv_cell).floor() as i32;
                let iy = (mid.y * inv_cell).floor() as i32;
                let iz = (mid.z * inv_cell).floor() as i32;
                let bucket = hash_cell(ix, iy, iz, mask);
                self.seg_next[idx] = self.seg_head[bucket];
                self.seg_head[bucket] = (idx + 1) as i32;
            }

            // 2. Accumulate fixed-point barycentric-weighted Jacobi XPBD corrections.
            let mut pass_hits = 0u32;
            for ia in 0..np {
                let sid_a = self.state[ia].pos[3].to_bits() as usize;
                let st_a = self.strands[sid_a];
                if ia + 1 >= (st_a.offset + st_a.len) as usize {
                    continue;
                }
                let a0 = Vec3::from_slice(&self.state[ia].pos[..3]);
                let a1 = Vec3::from_slice(&self.state[ia + 1].pos[..3]);
                let pa0 = Vec3::from_slice(&self.state[ia].prev_pos[..3]);
                let pa1 = Vec3::from_slice(&self.state[ia + 1].prev_pos[..3]);
                let ra0 = self.rest[ia].radius.max(cr);
                let ra1 = self.rest[ia + 1].radius.max(cr);
                let max_ra = ra0.max(ra1);
                let a_lo = a0.min(a1).min(pa0).min(pa1) - Vec3::splat(max_ra + 1e-5);
                let a_hi = a0.max(a1).max(pa0).max(pa1) + Vec3::splat(max_ra + 1e-5);
                let wa0_raw = eff_inv_mass(&self.rest, ia, st_a.pad1);
                let wa1_raw = eff_inv_mass(&self.rest, ia + 1, st_a.pad1);

                let mid = (a0 + a1 + pa0 + pa1) * 0.25;
                let ix = (mid.x * inv_cell).floor() as i32;
                let iy = (mid.y * inv_cell).floor() as i32;
                let iz = (mid.z * inv_cell).floor() as i32;

                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let bucket = hash_cell(ix + dx, iy + dy, iz + dz, mask);
                            let mut cur = self.seg_head[bucket];
                            while cur > 0 {
                                let ib = (cur - 1) as usize;
                                cur = self.seg_next[ib];
                                if ib <= ia {
                                    continue;
                                }
                                let sid_b = self.state[ib].pos[3].to_bits() as usize;
                                if sid_a == sid_b && ib - ia <= 2 {
                                    continue;
                                }
                                let b0 = Vec3::from_slice(&self.state[ib].pos[..3]);
                                let b1 = Vec3::from_slice(&self.state[ib + 1].pos[..3]);
                                let pb0 = Vec3::from_slice(&self.state[ib].prev_pos[..3]);
                                let pb1 = Vec3::from_slice(&self.state[ib + 1].prev_pos[..3]);
                                let mid_b = (b0 + b1 + pb0 + pb1) * 0.25;
                                if (mid_b.x * inv_cell).floor() as i32 != ix + dx
                                    || (mid_b.y * inv_cell).floor() as i32 != iy + dy
                                    || (mid_b.z * inv_cell).floor() as i32 != iz + dz
                                {
                                    continue;
                                }
                                let rb0 = self.rest[ib].radius.max(cr);
                                let rb1 = self.rest[ib + 1].radius.max(cr);
                                let max_rb = rb0.max(rb1);
                                let b_lo = b0.min(b1).min(pb0).min(pb1) - Vec3::splat(max_rb);
                                let b_hi = b0.max(b1).max(pb0).max(pb1) + Vec3::splat(max_rb);
                                if a_hi.x < b_lo.x
                                    || a_lo.x > b_hi.x
                                    || a_hi.y < b_lo.y
                                    || a_lo.y > b_hi.y
                                    || a_hi.z < b_lo.z
                                    || a_lo.z > b_hi.z
                                {
                                    continue;
                                }

                                let (sa, tb, ca, cb) = closest_points_segments(a0, a1, b0, b1);
                                let (_, _, pca0, pcb0) =
                                    closest_points_segments(pa0, pa1, pb0, pb1);
                                let min_d = (ra0 + (ra1 - ra0) * sa) + (rb0 + (rb1 - rb0) * tb);
                                let d_curr = ca - cb;
                                let d_prev0 = pca0 - pcb0;

                                // Swept skew/parallel segment-segment crossing CCD.
                                let mut pen = 0.0f32;
                                let mut n = Vec3::Z;
                                let mut hit = false;
                                let da0 = pa1 - pa0;
                                let db0 = pb1 - pb0;
                                let da1 = a1 - a0;
                                let db1 = b1 - b0;
                                let m0 = da0.cross(db0);
                                let m1 = da1.cross(db1);
                                let lp0 = da0.length_squared() * db0.length_squared();
                                let lp1 = da1.length_squared() * db1.length_squared();
                                if m0.length_squared() > 1e-8 * lp0
                                    && m1.length_squared() > 1e-8 * lp1
                                {
                                    let mut u0 = m0.normalize();
                                    let mut u1 = m1.normalize();
                                    if u0.dot(u1) < 0.0 {
                                        u1 = -u1;
                                    }
                                    let mut h0 = d_prev0.dot(u0);
                                    if h0 < 0.0 {
                                        u0 = -u0;
                                        u1 = -u1;
                                        h0 = -h0;
                                    }
                                    let h1 = d_curr.dot(u1);
                                    if h0 > 1e-9 && h1 < 0.0 {
                                        let tau = (h0 / (h0 - h1)).clamp(0.0, 1.0);
                                        let (sm, tm, cpm, cqm) = closest_points_segments(
                                            pa0.lerp(a0, tau),
                                            pa1.lerp(a1, tau),
                                            pb0.lerp(b0, tau),
                                            pb1.lerp(b1, tau),
                                        );
                                        let pad_m = (ra0 + (ra1 - ra0) * sm)
                                            + (rb0 + (rb1 - rb0) * tm)
                                            + 1e-5;
                                        let mut crossed =
                                            (cpm - cqm).length_squared() <= pad_m * pad_m;
                                        if !crossed {
                                            let um = safe_unit(u0.lerp(u1, tau), u1);
                                            let hm = (cpm - cqm).dot(um);
                                            let tau2 = if hm > 0.0 {
                                                tau + (1.0 - tau) * hm / (hm - h1).max(1e-12)
                                            } else {
                                                tau * h0 / (h0 - hm).max(1e-12)
                                            }
                                            .clamp(0.0, 1.0);
                                            let (sm2, tm2, cpm2, cqm2) = closest_points_segments(
                                                pa0.lerp(a0, tau2),
                                                pa1.lerp(a1, tau2),
                                                pb0.lerp(b0, tau2),
                                                pb1.lerp(b1, tau2),
                                            );
                                            let pad_m2 = (ra0 + (ra1 - ra0) * sm2)
                                                + (rb0 + (rb1 - rb0) * tm2)
                                                + 1e-5;
                                            crossed =
                                                (cpm2 - cqm2).length_squared() <= pad_m2 * pad_m2;
                                        }
                                        if crossed {
                                            n = u1;
                                            pen = min_d - h1;
                                            hit = pen > 0.0;
                                        }
                                    }
                                } else if d_prev0.dot(d_curr) < 0.0 {
                                    let np_dir = safe_unit(d_prev0, Vec3::Z);
                                    let h0 = d_prev0.dot(np_dir);
                                    let h1 = d_curr.dot(np_dir);
                                    if h0 > 1e-9 && h1 < 0.0 {
                                        let tau = (h0 / (h0 - h1)).clamp(0.0, 1.0);
                                        let (sm, tm, cpm, cqm) = closest_points_segments(
                                            pa0.lerp(a0, tau),
                                            pa1.lerp(a1, tau),
                                            pb0.lerp(b0, tau),
                                            pb1.lerp(b1, tau),
                                        );
                                        let pad_m = (ra0 + (ra1 - ra0) * sm)
                                            + (rb0 + (rb1 - rb0) * tm)
                                            + 1e-5;
                                        if (cpm - cqm).length_squared() <= pad_m * pad_m {
                                            n = np_dir;
                                            pen = min_d - h1;
                                            hit = pen > 0.0;
                                        }
                                    }
                                }
                                if !hit {
                                    let dist2 = d_curr.length_squared();
                                    if dist2 < min_d * min_d {
                                        if d_prev0.length_squared() > 1e-16
                                            && d_prev0.dot(d_curr) < 0.0
                                        {
                                            n = safe_unit(d_prev0, Vec3::Z);
                                            pen = min_d - d_curr.dot(n);
                                        } else {
                                            let dist = dist2.sqrt();
                                            n = if dist > 1e-8 {
                                                d_curr / dist
                                            } else {
                                                safe_unit(d_prev0, Vec3::Z)
                                            };
                                            pen = min_d - dist;
                                        }
                                        hit = pen > 0.0;
                                    }
                                }
                                if !hit {
                                    continue;
                                }

                                let st_b = self.strands[sid_b];
                                let wb0_raw = eff_inv_mass(&self.rest, ib, st_b.pad1);
                                let wb1_raw = eff_inv_mass(&self.rest, ib + 1, st_b.pad1);
                                let w_max = wa0_raw.max(wa1_raw).max(wb0_raw).max(wb1_raw);
                                if w_max <= 0.0 {
                                    continue;
                                }
                                let inv_wm = 1.0 / w_max;
                                let wa0 = wa0_raw * inv_wm;
                                let wa1 = wa1_raw * inv_wm;
                                let wb0 = wb0_raw * inv_wm;
                                let wb1 = wb1_raw * inv_wm;
                                let ca0 = 1.0 - sa;
                                let ca1 = sa;
                                let cb0 = 1.0 - tb;
                                let cb1 = tb;
                                let denom = wa0 * ca0 * ca0
                                    + wa1 * ca1 * ca1
                                    + wb0 * cb0 * cb0
                                    + wb1 * cb1 * cb1;
                                if denom <= 1e-12 {
                                    continue;
                                }
                                let d_prev = pa0.lerp(pa1, sa) - pb0.lerp(pb1, tb);
                                let rel = d_curr - d_prev;
                                let rel_t = rel - n * rel.dot(n);
                                let rt_len = rel_t.length();
                                let fric = if rt_len <= 1e-12 {
                                    Vec3::ZERO
                                } else if rt_len <= mu_s * pen {
                                    -rel_t
                                } else {
                                    -rel_t * (mu_k * pen / rt_len).min(1.0)
                                };
                                let dp = (n * pen + fric) / denom;
                                let add = |acc: &mut [i32], v: usize, dv: Vec3, weight: f32| {
                                    let wi = (weight * CONTACT_WEIGHT_SCALE).round().max(1.0) as i32;
                                    let wf = wi as f32 / CONTACT_WEIGHT_SCALE;
                                    let base = v * 4;
                                    let c = (dv * wf).clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
                                    acc[base] = acc[base]
                                        .saturating_add((c.x * CONTACT_DELTA_SCALE).round() as i32);
                                    acc[base + 1] = acc[base + 1]
                                        .saturating_add((c.y * CONTACT_DELTA_SCALE).round() as i32);
                                    acc[base + 2] = acc[base + 2]
                                        .saturating_add((c.z * CONTACT_DELTA_SCALE).round() as i32);
                                    acc[base + 3] = acc[base + 3].saturating_add(wi);
                                };
                                if wa0 > 0.0 && ca0 > 1e-5 {
                                    add(&mut self.seg_acc, ia, dp * (wa0 * ca0), ca0);
                                }
                                if wa1 > 0.0 && ca1 > 1e-5 {
                                    add(&mut self.seg_acc, ia + 1, dp * (wa1 * ca1), ca1);
                                }
                                if wb0 > 0.0 && cb0 > 1e-5 {
                                    add(&mut self.seg_acc, ib, -dp * (wb0 * cb0), cb0);
                                }
                                if wb1 > 0.0 && cb1 > 1e-5 {
                                    add(&mut self.seg_acc, ib + 1, -dp * (wb1 * cb1), cb1);
                                }
                                pass_hits += 1;
                            }
                        }
                    }
                }
            }

            if pass_hits == 0 {
                break;
            }
            total_contacts = total_contacts.saturating_add(pass_hits);

            // 3. Apply barycentric-weighted Jacobi deltas and re-clamp against scene colliders.
            for idx in 0..np {
                let base = idx * 4;
                let wsum = self.seg_acc[base + 3];
                if wsum <= 0 || self.rest[idx].inv_mass == 0.0 {
                    continue;
                }
                let inv = CONTACT_WEIGHT_SCALE / (CONTACT_DELTA_SCALE * wsum as f32);
                let delta = Vec3::new(
                    self.seg_acc[base] as f32 * inv,
                    self.seg_acc[base + 1] as f32 * inv,
                    self.seg_acc[base + 2] as f32 * inv,
                );
                let mut p = Vec3::from_slice(&self.state[idx].pos[..3]) + delta;
                let prev_p = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                let mut clamped_hit = None;
                if has_colliders {
                    let clear = self.rest[idx].radius + s.margin;
                    let hit = query_contact(colliders, prev_p, p, clear, t0, t1, inv_frame_dt);
                    if hit.gap < 0.0 {
                        p += hit.normal * (-hit.gap);
                        clamped_hit = Some((hit.normal, hit.velocity));
                    }
                }
                self.state[idx].pos[0] = p.x;
                self.state[idx].pos[1] = p.y;
                self.state[idx].pos[2] = p.z;
                let mut nv = (p - prev_p) / h;
                if let Some((cn, cv)) = clamped_hit {
                    let un = (nv - cv).dot(cn);
                    nv -= cn * un;
                }
                self.state[idx].vel = [nv.x, nv.y, nv.z, 0.0];
            }

            // 4. Interleave inextensible FTL projection so strand-strand contact
            //    cannot stretch a segment and trigger ABA snap-back on the next substep.
            //    Leave the final pass as pure contact so clearance holds strictly.
            if ci + 1 < CONTACT_ITERS {
                for st in &self.strands {
                    let start = st.offset as usize;
                    let len = st.len as usize;
                    let mut touched = false;
                    for i in 1..len {
                        if self.seg_acc[(start + i) * 4 + 3] > 0 {
                            touched = true;
                            break;
                        }
                    }
                    if !touched {
                        continue;
                    }
                    for i in 1..len {
                        let idx = start + i;
                        let l = self.rest[idx].rest_len;
                        let a = Vec3::from_slice(&self.state[idx - 1].pos[..3]);
                        let p = Vec3::from_slice(&self.state[idx].pos[..3]);
                        let fb = qrot_z(self.state[idx - 1].quat);
                        let mut pf = a + safe_unit(p - a, fb) * l;
                        let prev_p = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                        let mut clamped_hit = None;
                        if has_colliders {
                            let clear = self.rest[idx].radius + s.margin;
                            let hit =
                                query_contact(colliders, prev_p, pf, clear, t0, t1, inv_frame_dt);
                            if hit.gap < 0.0 {
                                pf += hit.normal * (-hit.gap);
                                clamped_hit = Some((hit.normal, hit.velocity));
                            }
                        }
                        self.state[idx].pos[0] = pf.x;
                        self.state[idx].pos[1] = pf.y;
                        self.state[idx].pos[2] = pf.z;
                        let mut nv = (pf - prev_p) / h;
                        if let Some((cn, cv)) = clamped_hit {
                            nv -= cn * (nv - cv).dot(cn);
                        }
                        self.state[idx].vel = [nv.x, nv.y, nv.z, 0.0];
                    }
                }
            }
        }

        if total_contacts > 0 {
            // Re-align edge orientations and refresh diagnostics after contact.
            let mut max_disp = 0.0f32;
            let mut max_speed = 0.0f32;
            let mut max_pen = diag.max_penetration;
            for st in &self.strands {
                let start = st.offset as usize;
                let len = st.len as usize;
                for e in 0..len - 1 {
                    let idx = start + e;
                    let a = Vec3::from_slice(&self.state[idx].pos[..3]);
                    let b = Vec3::from_slice(&self.state[idx + 1].pos[..3]);
                    let q_raw = self.state[idx].quat;
                    self.state[idx].quat = qswing_z(q_raw, safe_unit(b - a, qrot_z(q_raw)));
                    let prev_b = Vec3::from_slice(&self.state[idx + 1].prev_pos[..3]);
                    let disp = b.distance(prev_b);
                    let spd = Vec3::from_slice(&self.state[idx + 1].vel[..3]).length();
                    max_disp = max_disp.max(disp);
                    max_speed = max_speed.max(spd);
                    if is_last && has_colliders {
                        let clear_b = self.rest[idx + 1].radius + s.margin;
                        let hit = query_contact(colliders, prev_b, b, clear_b, t0, t1, inv_frame_dt);
                        if hit.gap < 0.0 {
                            max_pen = max_pen.max(-hit.gap);
                        }
                    }
                }
            }
            diag.max_disp = max_disp;
            diag.max_speed = max_speed;
            diag.max_penetration = max_pen;
        }

        total_contacts
    }

    /// One-shot heavily-damped quasi-static equilibrium settle with convergence detection.
    /// Uncoupled grooms run in parallel across CPU cores with per-strand early exit once
    /// each strand is quiet for 3 consecutive steps (matching `settle_wg` on GPU).
    pub fn settle(
        &mut self,
        input: &StepInput<'_>,
        params: SettleParams,
    ) -> Result<SettleReport, Error> {
        params.validate()?;
        input.colliders.validate()?;
        for f in input.force_fields {
            f.validate()?;
        }
        if let Some(skin) = input.skin {
            skin.validate()?;
        }
        let t_start = Instant::now();
        let saved = self.settings;
        let mut settle_cfg = saved;
        settle_cfg.fps = 1.0 / params.dt;
        settle_cfg.substeps = params.substeps;
        settle_cfg.iterations = params.iterations;
        settle_cfg.damping = params.damping;
        settle_cfg.angular_damping = params.damping.max(200.0);
        settle_cfg.wind_turbulence = 0.0;
        let eff_wind = input.wind.unwrap_or(saved.wind);
        if eff_wind.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite wind"));
        }
        if eff_wind == [0.0; 3] {
            settle_cfg.air_density = 0.0;
        }
        self.set_settings(settle_cfg)?;

        let mut energy_history = Vec::with_capacity((params.max_steps as usize).min(1024) + 1);
        energy_history.push(self.potential_energy());
        let mut steps = 0u32;
        let mut converged = false;
        let mut last_disp = 0.0f32;
        let mut last_strain = 0.0f32;
        let mut last_pen = 0.0f32;

        let res = (|| -> Result<(), Error> {
            if !settle_cfg.interaction.is_active() {
                let (roots_first, next_roots) = eval_roots(
                    &self.bindings,
                    input.rigid,
                    input.skin,
                    input.root_frames,
                    &self.prev_roots,
                )?;
                let roots_static: Vec<GpuRoot> = next_roots
                    .iter()
                    .map(|&(p, q)| GpuRoot {
                        prev_pos: [p.x, p.y, p.z, 0.0],
                        curr_pos: [p.x, p.y, p.z, 0.0],
                        prev_q: q.to_array(),
                        curr_q: q.to_array(),
                    })
                    .collect();

                let ns = self.strands.len();
                let h = params.dt / params.substeps as f32;
                let inv_frame_dt = settle_cfg.fps;
                let mesh_max_depth = input
                    .colliders
                    .mesh
                    .as_ref()
                    .map_or(0.025, |m| m.max_penetration_depth);
                let has_colliders = !input.colliders.is_empty();
                let ctx = SubstepCtx {
                    settings: settle_cfg,
                    colliders: input.colliders,
                    fields: input.force_fields,
                    grid: &self.grid,
                    wind: Vec3::from(eff_wind),
                    center: self.center,
                    h,
                    inv_frame_dt,
                    grid_buckets: self.grid_buckets,
                    clump_count: self.clump_count,
                    clump_off: self.grid_buckets as usize * 8,
                    mesh_max_depth,
                    has_colliders,
                };
                let g = settle_cfg.gravity;
                let (gx, gy, gz) = (f64::from(g[0]), f64::from(g[1]), f64::from(g[2]));
                let strands = &self.strands;
                let rest = &self.rest;
                let masses = &self.point_masses;
                let max_len = self.max_strand_len;
                let tol = params.tolerance;
                let dt = params.dt;
                let substeps = params.substeps;
                let vel_reset = params.velocity_reset;

                let mut quiet = vec![0u32; ns];
                let mut done = vec![false; ns];
                let mut strand_pe: Vec<f64> = strands
                    .iter()
                    .map(|st| {
                        let s0 = st.offset as usize;
                        let s1 = s0 + st.len as usize;
                        let mut e = 0.0f64;
                        for (p, &m) in self.state[s0..s1].iter().zip(&masses[s0..s1]) {
                            e -= m
                                * (gx * f64::from(p.pos[0])
                                    + gy * f64::from(p.pos[1])
                                    + gz * f64::from(p.pos[2]));
                        }
                        e
                    })
                    .collect();

                let mut slices = split_strand_slices(&mut self.state, strands);
                let run_one = |sid: usize,
                               step_idx: u32,
                               sim_t0: f32,
                               rt: &GpuRoot,
                               st_state: &mut [GpuParticle],
                               sc: &mut StrandScratch,
                               q_cnt: &mut u32,
                               is_done: &mut bool,
                               pe: &mut f64|
                 -> (f32, f32, bool) {
                    if *is_done {
                        return (0.0, 0.0, true);
                    }
                    let st = strands[sid];
                    let s0 = st.offset as usize;
                    let len = st.len as usize;
                    for (dst, p) in sc.before[..len].iter_mut().zip(st_state.iter()) {
                        *dst = Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
                    }
                    let mut step_strain = 0.0f32;
                    let mut step_speed = 0.0f32;
                    for k in 0..substeps {
                        let t0 = k as f32 / substeps as f32;
                        let t1 = (k + 1) as f32 / substeps as f32;
                        let d = solve_one_strand_substep(
                            st,
                            rt,
                            &rest[s0..s0 + len],
                            st_state,
                            &ctx,
                            sc,
                            sim_t0 + k as f32 * h,
                            t0,
                            t1,
                            vel_reset && k == 0,
                            false,
                        );
                        step_strain = step_strain.max(d.peak_strain);
                        step_speed = step_speed.max(d.max_speed);
                    }
                    let mut disp = 0.0f32;
                    let mut e = 0.0f64;
                    for ((&b, p), &m) in sc.before[..len]
                        .iter()
                        .zip(st_state.iter())
                        .zip(&masses[s0..s0 + len])
                    {
                        let cur = Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
                        disp = disp.max(b.distance(cur));
                        e -= m
                            * (gx * f64::from(cur.x)
                                + gy * f64::from(cur.y)
                                + gz * f64::from(cur.z));
                    }
                    *pe = e;
                    let speed_ok = vel_reset || step_speed * dt < tol * 6.0;
                    if disp < tol && speed_ok {
                        *q_cnt += 1;
                        if step_idx + 1 >= 8 && *q_cnt >= 3 {
                            *is_done = true;
                        }
                    } else {
                        *q_cnt = 0;
                    }
                    (disp, step_strain, *is_done)
                };

                let mut sim_t = self.time;
                for step_idx in 0..params.max_steps {
                    let rts = if step_idx == 0 {
                        &roots_first
                    } else {
                        &roots_static
                    };
                    let (step_disp, step_strain, all_done) = if ns >= PAR_STRAND_THRESHOLD {
                        slices
                            .par_iter_mut()
                            .zip(quiet.par_iter_mut())
                            .zip(done.par_iter_mut())
                            .zip(strand_pe.par_iter_mut())
                            .enumerate()
                            .fold_with(
                                (StrandScratch::new(max_len), 0.0f32, 0.0f32, true),
                                |(mut sc, md, ms, ad), (sid, (((st_state, q), dn), pe))| {
                                    let (d, sr, ok) = run_one(
                                        sid, step_idx, sim_t, &rts[sid], st_state, &mut sc, q, dn,
                                        pe,
                                    );
                                    (sc, md.max(d), ms.max(sr), ad && ok)
                                },
                            )
                            .map(|(_, md, ms, ad)| (md, ms, ad))
                            .reduce(
                                || (0.0f32, 0.0f32, true),
                                |(d0, s0, a0), (d1, s1, a1)| (d0.max(d1), s0.max(s1), a0 && a1),
                            )
                    } else {
                        let mut md = 0.0f32;
                        let mut ms = 0.0f32;
                        let mut ad = true;
                        for sid in 0..ns {
                            let (d, sr, ok) = run_one(
                                sid,
                                step_idx,
                                sim_t,
                                &rts[sid],
                                slices[sid],
                                &mut self.scratch,
                                &mut quiet[sid],
                                &mut done[sid],
                                &mut strand_pe[sid],
                            );
                            md = md.max(d);
                            ms = ms.max(sr);
                            ad &= ok;
                        }
                        (md, ms, ad)
                    };
                    steps = step_idx + 1;
                    sim_t += dt;
                    last_disp = step_disp;
                    last_strain = step_strain;
                    energy_history.push(strand_pe.iter().sum());
                    if all_done {
                        converged = true;
                        break;
                    }
                }

                // Final honest vertex + segment penetration and strain measurement (once).
                let measure_strand = |sid: usize, st_state: &[GpuParticle]| -> (f32, f32) {
                    let st = strands[sid];
                    let s0 = st.offset as usize;
                    let len = st.len as usize;
                    let mut sr = 0.0f32;
                    let mut pen = 0.0f32;
                    for i in 1..len {
                        let p = Vec3::from_slice(&st_state[i].pos[..3]);
                        let parent = Vec3::from_slice(&st_state[i - 1].pos[..3]);
                        let l = rest[s0 + i].rest_len;
                        sr = sr.max((p.distance(parent) / l - 1.0).abs());
                        if has_colliders {
                            let ca = rest[s0 + i - 1].radius + settle_cfg.margin;
                            let cb = rest[s0 + i].radius + settle_cfg.margin;
                            let hit = query_contact(
                                input.colliders,
                                p,
                                p,
                                cb,
                                1.0,
                                1.0,
                                inv_frame_dt,
                            );
                            if hit.gap < 0.0 {
                                pen = pen.max(-hit.gap);
                            }
                            let sh = query_segment_contact(
                                input.colliders,
                                parent,
                                p,
                                parent,
                                p,
                                ca,
                                cb,
                                1.0,
                                1.0,
                                inv_frame_dt,
                            );
                            if sh.gap < 0.0 {
                                pen = pen.max(-sh.gap);
                            }
                        }
                    }
                    (sr, pen)
                };
                let (final_sr, final_pen) = if ns >= PAR_STRAND_THRESHOLD {
                    slices
                        .par_iter()
                        .enumerate()
                        .map(|(sid, st_state)| measure_strand(sid, st_state))
                        .reduce(|| (0.0, 0.0), |(a0, b0), (a1, b1)| (a0.max(a1), b0.max(b1)))
                } else {
                    slices
                        .iter()
                        .enumerate()
                        .map(|(sid, st_state)| measure_strand(sid, st_state))
                        .fold((0.0f32, 0.0f32), |(a0, b0), (a1, b1)| (a0.max(a1), b0.max(b1)))
                };
                last_strain = last_strain.max(final_sr);
                last_pen = final_pen;
                self.time = sim_t;
                self.prev_roots = next_roots;
            } else {
                let mut quiet = 0u32;
                let mut before = vec![Vec3::ZERO; self.state.len()];
                for _ in 0..params.max_steps {
                    for (dst, p) in before.iter_mut().zip(&self.state) {
                        *dst = Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
                    }
                    let d = self.step_internal(input, params.velocity_reset)?;
                    steps += 1;
                    let mut step_disp = 0.0f32;
                    for (&a, p) in before.iter().zip(&self.state) {
                        let b = Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
                        step_disp = step_disp.max(a.distance(b));
                    }
                    last_disp = step_disp;
                    last_strain = d.peak_strain;
                    last_pen = d.max_penetration;
                    energy_history.push(self.potential_energy());
                    let speed_ok =
                        params.velocity_reset || d.max_speed * params.dt < params.tolerance * 6.0;
                    if step_disp < params.tolerance && speed_ok {
                        quiet += 1;
                        if steps >= 8 && quiet >= 3 {
                            converged = true;
                            break;
                        }
                    } else {
                        quiet = 0;
                    }
                }
            }
            Ok(())
        })();

        for p in &mut self.state {
            p.vel = [0.0; 4];
            p.ang_vel = [0.0; 4];
        }
        self.settings = saved;
        res?;

        Ok(SettleReport {
            points: self.points(),
            orientations: self.orientations(),
            steps,
            converged,
            max_disp: last_disp,
            peak_strain: last_strain,
            max_penetration: last_pen,
            energy_history,
            elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Convenience one-shot CPU equilibrium settler.
pub fn settle_cpu(
    groom: &Groom,
    settings: GroomSettings,
    input: &StepInput<'_>,
    params: SettleParams,
) -> Result<SettleReport, Error> {
    let mut solver = CpuGroomSolver::new(groom, settings, input.rigid, input.skin)?;
    solver.settle(input, params)
}