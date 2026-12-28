//! Layered mesh contact detection, one-sided sheet recovery, border handling,
//! slit bridging, and lagged IPC-style Coulomb friction helpers.

use crate::bvh::{ClosestHit, ColliderBvh, TriFeature};
use crate::LinksCollider;
use glam::{DMat3, DVec3, Vec3A};

/// One linearized unilateral contact plane active during a substep:
/// `(x - point) · normal >= clearance`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Contact {
    /// Reference point at `alpha1` (already offset by `-(bridge - radius) * out` when bridging).
    pub point: DVec3,
    /// Unit normal pointing toward the allowed side of the collider.
    pub normal: DVec3,
    /// Required clearance along `normal` (metres).
    pub clearance: f64,
    /// Surface displacement `q(alpha1) - q(alpha0)` over this substep (metres).
    pub disp: DVec3,
    /// Combined static friction coefficient.
    pub mu_s: f64,
    /// Combined kinetic friction coefficient.
    pub mu_k: f64,
    /// Lagged normal force magnitude (Newtons), held fixed during a Newton solve.
    pub lambda_n: f64,
    /// Collider index.
    pub collider: usize,
    /// Local triangle index within `collider`.
    #[allow(dead_code)]
    pub tri: u32,
    /// Contact stiffness (N/m).
    pub stiffness: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactQuery {
    pub x: DVec3,
    pub x_prev: DVec3,
    pub radius: f64,
    pub bridge: f64,
    pub layer: i32,
    pub collide_mask: u32,
    pub friction: [f32; 2],
    pub stiffness: f64,
    pub alpha0: f32,
    pub alpha1: f32,
    /// Speculative margin so contacts about to close in this substep are included.
    pub margin: f64,
}

#[inline]
fn tri_normal(a: Vec3A, b: Vec3A, c: Vec3A) -> Option<DVec3> {
    let ad = DVec3::new(a.x as f64, a.y as f64, a.z as f64);
    let bd = DVec3::new(b.x as f64, b.y as f64, b.z as f64);
    let cd = DVec3::new(c.x as f64, c.y as f64, c.z as f64);
    let cr = (bd - ad).cross(cd - ad);
    let len = cr.length();
    if len > 1e-24 {
        Some(cr / len)
    } else {
        None
    }
}

#[inline]
fn to_dvec3(v: Vec3A) -> DVec3 {
    DVec3::new(v.x as f64, v.y as f64, v.z as f64)
}

#[inline]
fn to_vec3a(v: DVec3) -> Vec3A {
    Vec3A::new(v.x as f32, v.y as f32, v.z as f32)
}

#[inline]
fn bary_point(a: Vec3A, b: Vec3A, c: Vec3A, bary: [f32; 3]) -> DVec3 {
    to_dvec3(a) * (bary[0] as f64) + to_dvec3(b) * (bary[1] as f64) + to_dvec3(c) * (bary[2] as f64)
}

#[inline]
fn combine_friction(rod_mu: [f32; 2], col_mu: f32) -> (f64, f64) {
    let cm = (col_mu as f64).max(0.0);
    let rs = (rod_mu[0] as f64).max(0.0);
    let rk = if rod_mu[1] > 0.0 {
        rod_mu[1] as f64
    } else {
        rs
    };
    ((rs * cm).sqrt(), (rk * cm).sqrt())
}

/// Angle-weighted / edge-averaged pseudonormal using ONLY triangles matching `mask`,
/// so excluded face groups can never alter a single bit of the result.
fn pseudo_normal(
    bvh: &ColliderBvh,
    hit: &ClosestHit,
    mask: u32,
    alpha: f32,
    verts0: &[[f32; 3]],
    verts1: &[[f32; 3]],
) -> Option<DVec3> {
    let (a, b, c) = bvh.tri_at(hit.tri, verts0, verts1, alpha);
    let n0 = tri_normal(a, b, c)?;
    let ti = hit.tri as usize;
    match hit.feature {
        TriFeature::Face => Some(n0),
        TriFeature::Edge(e) => {
            let nb = bvh.adj[ti][e as usize];
            if nb != u32::MAX && (bvh.groups[nb as usize] & mask) != 0 {
                let (na, nb_v, nc) = bvh.tri_at(nb, verts0, verts1, alpha);
                if let Some(n1) = tri_normal(na, nb_v, nc) {
                    let s = n0 + n1;
                    if let Some(u) = s.try_normalize() {
                        return Some(u);
                    }
                }
            }
            Some(n0)
        }
        TriFeature::Vertex(v) => {
            // Walk the two incident edges around vertex `v` in both directions (bounded).
            let target_v = bvh.tris[ti][v as usize];
            let mut sum = angle_at(a, b, c, v) * n0;
            let e_pair = [v as usize, (v as usize + 2) % 3];
            for &start_e in &e_pair {
                let mut prev = hit.tri;
                let mut cur = bvh.adj[ti][start_e];
                for _ in 0..16 {
                    if cur == u32::MAX || cur == hit.tri {
                        break;
                    }
                    let ci = cur as usize;
                    if (bvh.groups[ci] & mask) == 0 {
                        break;
                    }
                    let ct = bvh.tris[ci];
                    let Some(cv) = ct.iter().position(|&id| id == target_v) else {
                        break;
                    };
                    let (ca, cb, cc) = bvh.tri_at(cur, verts0, verts1, alpha);
                    if let Some(cn) = tri_normal(ca, cb, cc) {
                        sum += angle_at(ca, cb, cc, cv as u8) * cn;
                    }
                    let e0 = cv;
                    let e1 = (cv + 2) % 3;
                    let next = if bvh.adj[ci][e0] == prev {
                        bvh.adj[ci][e1]
                    } else {
                        bvh.adj[ci][e0]
                    };
                    prev = cur;
                    cur = next;
                }
                // If we looped all the way back to hit.tri, don't double-count.
                if cur == hit.tri {
                    break;
                }
            }
            Some(sum.try_normalize().unwrap_or(n0))
        }
    }
}

#[inline]
fn angle_at(a: Vec3A, b: Vec3A, c: Vec3A, v: u8) -> f64 {
    let (p, q, r) = match v {
        0 => (to_dvec3(a), to_dvec3(b), to_dvec3(c)),
        1 => (to_dvec3(b), to_dvec3(c), to_dvec3(a)),
        _ => (to_dvec3(c), to_dvec3(a), to_dvec3(b)),
    };
    let u = (q - p).normalize_or_zero();
    let w = (r - p).normalize_or_zero();
    u.dot(w).clamp(-1.0, 1.0).acos().max(1e-6)
}

#[inline]
fn is_border_hit(bvh: &ColliderBvh, hit: &ClosestHit) -> bool {
    let bits = bvh.border[hit.tri as usize];
    match hit.feature {
        TriFeature::Face => false,
        TriFeature::Edge(e) => (bits & (1 << e)) != 0,
        TriFeature::Vertex(v) => (bits & (1 << (3 + v))) != 0,
    }
}

/// Evaluate all active/speculative contacts for one point across every collider layer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn query_point_contacts(
    q: &ContactQuery,
    colliders: &[LinksCollider],
    bvhs: &[ColliderBvh],
    verts0: &[[f32; 3]],
    verts1: &[[f32; 3]],
    hints: &mut [u32],
    out_dirs: &mut [DVec3],
    safe_dist: &mut [f64],
    prev_lambda: &[f64],
    scratch_hits: &mut Vec<ClosestHit>,
    out: &mut Vec<Contact>,
) {
    if q.collide_mask == 0 {
        return;
    }
    let use_bridge = q.bridge > q.radius + 1e-9;
    let d_alpha = (q.alpha1 - q.alpha0).max(0.0) as f64;
    let node_step = (q.x - q.x_prev).length();

    for (ci, (col, bvh)) in colliders.iter().zip(bvhs).enumerate() {
        if bvh.nodes.is_empty() || (bvh.nodes[0].group_mask & q.collide_mask) == 0 {
            continue;
        }
        let sign = if col.layer <= q.layer { 1.0 } else { -1.0 };
        let thickness = (col.thickness as f64).max(0.0);
        let clearance = q.radius + thickness;
        let eff_depth = if col.depth > 0.0 {
            col.depth as f64
        } else if bvh.closed {
            0.05_f64.max(clearance * 8.0)
        } else {
            (clearance * 4.0).max(0.01)
        };
        let col_step = (bvh.max_disp as f64) * d_alpha;
        let (mu_s, mu_k) = combine_friction(q.friction, col.friction);
        let lagged = prev_lambda[ci];

        if use_bridge {
            let b_rad = q.bridge;
            let offset = b_rad - q.radius;
            let b_clear = b_rad + thickness;

            // Determine outward direction `out_dir` for the bridging ball.
            let mut out_dir = out_dirs[ci];
            if out_dir.length_squared() < 0.5 {
                let probe_r = (2.0 * b_rad + thickness + q.margin) as f32;
                bvh.query_sphere(
                    to_vec3a(q.x),
                    probe_r,
                    q.collide_mask,
                    q.alpha1,
                    verts0,
                    verts1,
                    scratch_hits,
                );
                let mut acc = DVec3::ZERO;
                for h in scratch_hits.iter() {
                    let (a, b, c) = bvh.tri_at(h.tri, verts0, verts1, q.alpha1);
                    if let Some(n) = tri_normal(a, b, c) {
                        let n_eff = n * sign;
                        let w = 1.0 / ((h.dist_sq as f64).sqrt() + 0.1 * b_rad);
                        // Also bias toward faces that `x` sits in front of.
                        let delta = q.x - to_dvec3(h.point);
                        let front = if delta.dot(n_eff) >= -1e-6 { 2.0 } else { 0.5 };
                        acc += n_eff * (w * front);
                    }
                }
                if let Some(u) = acc.try_normalize() {
                    out_dir = u;
                    out_dirs[ci] = u;
                }
            }

            if out_dir.length_squared() >= 0.5 {
                let x_probe = q.x + out_dir * offset;
                let search_b = (b_clear + q.margin) as f32;
                bvh.query_sphere(
                    to_vec3a(x_probe),
                    search_b,
                    q.collide_mask,
                    q.alpha1,
                    verts0,
                    verts1,
                    scratch_hits,
                );
                if !scratch_hits.is_empty() {
                    // Sort by distance then triangle index for deterministic multi-rim picking.
                    scratch_hits.sort_unstable_by(|a, b| {
                        a.dist_sq
                            .total_cmp(&b.dist_sq)
                            .then_with(|| a.tri.cmp(&b.tri))
                    });
                    let mut chosen: [DVec3; 4] = [DVec3::ZERO; 4];
                    let mut chosen_n = 0usize;
                    let mut out_acc = DVec3::ZERO;
                    let mut emitted = 0usize;
                    for h in scratch_hits.iter() {
                        let (a1, b1, c1) = bvh.tri_at(h.tri, verts0, verts1, q.alpha1);
                        let Some(pn) = pseudo_normal(bvh, h, q.collide_mask, q.alpha1, verts0, verts1)
                        else {
                            continue;
                        };
                        let n_eff = pn * sign;
                        let pt1 = bary_point(a1, b1, c1, h.bary);
                        let delta = x_probe - pt1;
                        let dist = delta.length();
                        let border = is_border_hit(bvh, h);
                        let signed = delta.dot(n_eff);
                        let n_c = if signed >= 0.0 || border {
                            if dist > 1e-12 {
                                delta / dist
                            } else {
                                n_eff
                            }
                        } else {
                            n_eff
                        };
                        // Ignore contacts pointing strongly against `out_dir` (e.g. inside slit walls
                        // trying to pull the bridging sphere downward into the slit).
                        if n_c.dot(out_dir) < -0.2 {
                            continue;
                        }
                        if chosen[..chosen_n].iter().any(|&cn| cn.dot(n_c) > 0.85) {
                            continue;
                        }
                        let (a0, b0, c0) = bvh.tri_at(h.tri, verts0, verts1, q.alpha0);
                        let pt0 = bary_point(a0, b0, c0, h.bary);
                        let disp = pt1 - pt0;
                        chosen[chosen_n] = n_c;
                        chosen_n += 1;
                        out_acc += n_c;
                        out.push(Contact {
                            point: pt1 - out_dir * offset,
                            normal: n_c,
                            clearance: b_clear,
                            disp,
                            mu_s,
                            mu_k,
                            lambda_n: lagged,
                            collider: ci,
                            tri: h.tri,
                            stiffness: q.stiffness,
                        });
                        emitted += 1;
                        if chosen_n == 4 {
                            break;
                        }
                    }
                    if emitted > 0 {
                        // Split lagged normal force evenly across simultaneous bridge contacts.
                        if emitted > 1 {
                            let inv = 1.0 / emitted as f64;
                            let start = out.len() - emitted;
                            for c in &mut out[start..] {
                                c.lambda_n *= inv;
                            }
                        }
                        if let Some(u) = (out_dir * 0.5 + out_acc.normalize_or_zero() * 0.5)
                            .try_normalize()
                        {
                            out_dirs[ci] = u;
                        }
                        hints[ci] = scratch_hits[0].tri;
                        continue;
                    }
                }
            }
        }

        // Conservative triangle-inequality skip when known to be far outside.
        let rem = safe_dist[ci] - (col_step + node_step);
        if !use_bridge && rem > clearance + q.margin {
            safe_dist[ci] = rem;
            continue;
        }
        // Standard (fast) closest-point query at `q.x`.
        let max_search = (clearance + q.margin).max(eff_depth + col_step + node_step + clearance);
        let Some(hit) = bvh.closest_point(
            to_vec3a(q.x),
            max_search as f32,
            q.collide_mask,
            q.alpha1,
            verts0,
            verts1,
            hints[ci],
        ) else {
            safe_dist[ci] = max_search;
            continue;
        };
        safe_dist[ci] = 0.0;
        hints[ci] = hit.tri;

        let Some(pn) = pseudo_normal(bvh, &hit, q.collide_mask, q.alpha1, verts0, verts1) else {
            continue;
        };
        let n_eff = pn * sign;
        let (a1, b1, c1) = bvh.tri_at(hit.tri, verts0, verts1, q.alpha1);
        let pt1 = bary_point(a1, b1, c1, hit.bary);
        let (a0, b0, c0) = bvh.tri_at(hit.tri, verts0, verts1, q.alpha0);
        let pt0 = bary_point(a0, b0, c0, hit.bary);
        let disp = pt1 - pt0;

        let delta = q.x - pt1;
        let dist = delta.length();
        let border = is_border_hit(bvh, &hit);

        if border {
            // Past an open sheet's border: never apply deep one-sided pull-through.
            // Only collide with the rounded rim within `clearance + margin`.
            if dist <= clearance + q.margin {
                let n_c = if dist > 1e-12 {
                    delta / dist
                } else {
                    n_eff
                };
                out.push(Contact {
                    point: pt1,
                    normal: n_c,
                    clearance,
                    disp,
                    mu_s,
                    mu_k,
                    lambda_n: lagged,
                    collider: ci,
                    tri: hit.tri,
                    stiffness: q.stiffness,
                });
            }
            continue;
        }

        let signed = delta.dot(n_eff);
        if signed < 0.0 {
            // On the wrong side of the surface.
            let within_depth = dist <= eff_depth;
            let crossed = if !within_depth && (col_step + node_step) > 0.0 {
                // Check if the node crossed from the allowed side during this substep.
                if let Some(n0) = tri_normal(a0, b0, c0) {
                    let prev_signed = (q.x_prev - pt0).dot(n0 * sign);
                    prev_signed >= -clearance && dist <= eff_depth + col_step + node_step + clearance
                } else {
                    false
                }
            } else {
                false
            };
            if within_depth || crossed {
                // Push back along the exact outward normal (for interior face hits,
                // `-delta / dist == n_eff`; for edge/vertex hits `n_eff` avoids snagging).
                let n_c = if hit.feature == TriFeature::Face {
                    tri_normal(a1, b1, c1).map_or(n_eff, |n| n * sign)
                } else {
                    n_eff
                };
                if use_bridge {
                    out_dirs[ci] = n_c;
                }
                out.push(Contact {
                    point: pt1,
                    normal: n_c,
                    clearance,
                    disp,
                    mu_s,
                    mu_k,
                    lambda_n: lagged,
                    collider: ci,
                    tri: hit.tri,
                    stiffness: q.stiffness,
                });
            }
        } else if dist > clearance + q.margin {
            safe_dist[ci] = dist;
        } else {
            let n_c = if hit.feature == TriFeature::Face {
                tri_normal(a1, b1, c1).map_or(n_eff, |n| n * sign)
            } else if dist > 1e-12 {
                delta / dist
            } else {
                n_eff
            };
            if use_bridge && out_dirs[ci].length_squared() < 0.5 {
                out_dirs[ci] = n_c;
            }
            out.push(Contact {
                point: pt1,
                normal: n_c,
                clearance,
                disp,
                mu_s,
                mu_k,
                lambda_n: lagged,
                collider: ci,
                tri: hit.tri,
                stiffness: q.stiffness,
            });
        }
    }
}

/// Evaluate unilateral normal contact energy, gradient, and SPD Hessian for point `x`.
#[inline]
pub(crate) fn normal_energy(c: &Contact, x: DVec3) -> f64 {
    let gap = (x - c.point).dot(c.normal) - c.clearance;
    if gap < 0.0 {
        0.5 * c.stiffness * gap * gap
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn normal_grad_hess(c: &Contact, x: DVec3) -> Option<(DVec3, DMat3, f64)> {
    let gap = (x - c.point).dot(c.normal) - c.clearance;
    if gap < 0.0 {
        let pen = -gap;
        let g = (c.stiffness * gap) * c.normal; // points in -normal (reduces energy along +normal)
        let h = outer3(c.normal, c.normal) * c.stiffness;
        Some((g, h, pen))
    } else {
        None
    }
}

/// IPC-style `C^1` smoothed lagged Coulomb friction potential (Li et al. 2020).
/// `eps_u = eps_v * h` is the static-to-sliding tangential displacement threshold.
#[inline]
pub(crate) fn friction_energy(c: &Contact, x: DVec3, x_prev: DVec3, eps_u: f64) -> f64 {
    if c.lambda_n <= 0.0 || c.mu_s <= 0.0 {
        return 0.0;
    }
    let u_rel = (x - x_prev) - c.disp;
    let u_t = u_rel - c.normal * u_rel.dot(c.normal);
    let s = u_t.length();
    let mu = if s < eps_u { c.mu_s } else { c.mu_k };
    let f0 = if s < eps_u {
        let r = s / eps_u;
        eps_u * (r * r - r * r * r / 3.0)
    } else {
        s - eps_u / 3.0
    };
    // Keep potential continuous when mu_k != mu_s by offsetting the sliding branch.
    if s < eps_u {
        c.mu_s * c.lambda_n * f0
    } else {
        let f0_at_eps = (2.0 / 3.0) * eps_u;
        c.lambda_n * (c.mu_s * f0_at_eps + mu * (s - eps_u))
    }
}

/// Gradient and strictly SPD Hessian of the lagged Coulomb friction potential.
#[inline]
pub(crate) fn friction_grad_hess(
    c: &Contact,
    x: DVec3,
    x_prev: DVec3,
    eps_u: f64,
    f_drive: DVec3,
) -> Option<(DVec3, DMat3)> {
    if c.lambda_n <= 0.0 || c.mu_s <= 0.0 {
        return None;
    }
    let u_rel = (x - x_prev) - c.disp;
    let u_t = u_rel - c.normal * u_rel.dot(c.normal);
    let s = u_t.length();
    let tang = DMat3::IDENTITY - outer3(c.normal, c.normal);
    if s < eps_u {
        let scale = c.mu_s * c.lambda_n;
        let r = s / eps_u;
        let f1_over_s = (2.0 - r) / eps_u;
        let g = u_t * (scale * f1_over_s);
        let h = tang * (scale * f1_over_s);
        Some((g, h))
    } else {
        let scale = c.mu_k * c.lambda_n;
        let inv_s = 1.0 / s;
        let t = u_t * inv_s;
        let g = t * scale;
        // When the non-friction driving force pulls strictly forward past the
        // Coulomb limit, the node will not cross `u_t = 0`: use the exact
        // (zero-along-t) Newton Hessian for fast slip convergence. Otherwise,
        // friction is decelerating/stopping the node: use the IRLS secant
        // majorizer along `t` so Newton never overshoots the `u_t = 0` kink.
        let fd = f_drive.dot(t);
        let h = if fd > scale {
            (tang - outer3(t, t)) * (scale * inv_s)
        } else if fd > 0.0 {
            (tang - outer3(t, t) * 0.85) * (scale * inv_s)
        } else {
            tang * (scale * inv_s)
        };
        Some((g, h))
    }
}

#[inline]
pub(crate) fn outer3(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Deterministic closest points between two line segments (including degenerate point segments).
fn closest_segment_points(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (DVec3, DVec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);
    if a <= 1e-24 && e <= 1e-24 {
        return (p1, p2);
    }
    let (mut s, t);
    if a <= 1e-24 {
        s = 0.0;
        t = if e > 1e-24 { (f / e).clamp(0.0, 1.0) } else { 0.0 };
    } else {
        let c = d1.dot(r);
        if e <= 1e-24 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            s = if denom > 1e-24 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut tt = (b * s + f) / e;
            if tt < 0.0 {
                tt = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if tt > 1.0 {
                tt = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            t = tt;
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// Nearest points between two capsule chains/spheres.
///
/// Each slice holds world-space centerline points: one point is a sphere, and
/// consecutive points form capsule segments. Returns the nearest pair of
/// centerline points and their distance. Ties resolve deterministically by
/// first segment pair in iteration order.
pub(crate) fn nearest_capsule_chain_points(
    a: &[DVec3],
    b: &[DVec3],
) -> Option<(DVec3, DVec3, f64)> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let seg_a = if a.len() == 1 { 1 } else { a.len() - 1 };
    let seg_b = if b.len() == 1 { 1 } else { b.len() - 1 };
    let seg = |pts: &[DVec3], i: usize| -> (DVec3, DVec3) {
        if pts.len() == 1 {
            (pts[0], pts[0])
        } else {
            (pts[i], pts[i + 1])
        }
    };
    let mut best: Option<(DVec3, DVec3, f64)> = None;
    for i in 0..seg_a {
        let (a0, a1) = seg(a, i);
        for j in 0..seg_b {
            let (b0, b1) = seg(b, j);
            let (wa, wb) = closest_segment_points(a0, a1, b0, b1);
            let d2 = (wa - wb).length_squared();
            if best.is_none() || d2 < best.unwrap().2 {
                best = Some((wa, wb, d2));
            }
        }
    }
    best.map(|(wa, wb, d2)| (wa, wb, d2.sqrt()))
}
