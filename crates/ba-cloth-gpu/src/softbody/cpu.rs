//! Deterministic CPU fallback for `SoftSolver`, mirroring `tet.wgsl` and
//! `cloth.wgsl` (Stable Neo-Hookean XPBD, Macklin & Müller 2021).

use super::{Embedding, Tet};
use crate::{Face, Point, Result, Settings, faces as check_faces, points};
use glam::{Mat3A as Mat3, Vec3A as Vec3, Vec4};

#[derive(Clone, Copy)]
struct TriBounds {
    min: Vec3,
    max: Vec3,
    center: Vec3,
    face: u32,
}

#[derive(Clone, Copy)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    /// For internal nodes, index of the right child (left child is `self + 1`).
    /// For leaves (`count > 0`), start index into `bvh_tris`.
    left_or_first: u32,
    count: u32,
}

pub(super) struct CpuSoft {
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    vel: Vec<Vec3>,
    inv_mass: Vec<f32>,
    pins: Vec<f32>,
    goal_a: Vec<Vec3>,
    goal_b: Vec<Vec3>,
    body_a: Vec<Vec3>,
    body_b: Vec<Vec3>,
    body_t1: Vec<Vec3>,
    faces: Vec<Face>,
    bvh_tris: Vec<TriBounds>,
    bvh_nodes: Vec<BvhNode>,
    bvh_stack: Vec<u32>,
    tets: Vec<Tet>,
    reinforced: bool,
    embedding: Vec<Embedding>,
    settings: Settings,
    friction: f32,
    first_frame: bool,
    launch: bool,
    queued: Vec<Vec<Point>>,
    pub bytes: u64,
}

#[inline]
fn cap(v: Vec3, limit: f32) -> Vec3 {
    let len = v.length();
    if len > limit && len > 0.0 {
        v * (limit / len)
    } else {
        v
    }
}

#[inline]
fn cofactor(f: Mat3) -> Mat3 {
    Mat3::from_cols(
        f.y_axis.cross(f.z_axis),
        f.z_axis.cross(f.x_axis),
        f.x_axis.cross(f.y_axis),
    )
}

#[inline]
fn inner(a: Mat3, b: Mat3) -> f32 {
    a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis) + a.z_axis.dot(b.z_axis)
}

#[inline]
fn gradients(g: Mat3) -> [Vec3; 4] {
    [-g.x_axis - g.y_axis - g.z_axis, g.x_axis, g.y_axis, g.z_axis]
}

#[inline]
fn weighted(a: [Vec3; 4], b: [Vec3; 4], w: Vec4) -> f32 {
    w.x * a[0].dot(b[0]) + w.y * a[1].dot(b[1]) + w.z * a[2].dot(b[2]) + w.w * a[3].dot(b[3])
}

#[inline]
fn aabb_dist2(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let q = p.clamp(min, max);
    (p - q).length_squared()
}

fn build_bvh(tris: &mut [TriBounds], nodes: &mut Vec<BvhNode>, start: usize, end: usize) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for t in &tris[start..end] {
        lo = lo.min(t.min);
        hi = hi.max(t.max);
    }
    let count = end - start;
    let idx = nodes.len();
    if count <= 4 {
        nodes.push(BvhNode {
            min: lo,
            max: hi,
            left_or_first: start as u32,
            count: count as u32,
        });
        return;
    }
    let ext = hi - lo;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
        a.center[axis]
            .total_cmp(&b.center[axis])
            .then_with(|| a.face.cmp(&b.face))
    });
    nodes.push(BvhNode {
        min: lo,
        max: hi,
        left_or_first: 0,
        count: 0,
    });
    build_bvh(tris, nodes, start, mid);
    let right = nodes.len() as u32;
    nodes[idx].left_or_first = right;
    build_bvh(tris, nodes, mid, end);
}

#[inline]
fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

impl CpuSoft {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        initial: &[Point],
        inv_mass: Vec<f32>,
        pins: &[f32],
        tets: Vec<Tet>,
        reinforced: bool,
        embedding: Vec<Embedding>,
        friction: f32,
        settings: Settings,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        points(body, body.len())?;
        check_faces(faces, body.len())?;
        if u32::try_from(faces.len()).is_err() {
            return Err("collider too large".into());
        }
        let bytes = (initial.len() as u64)
            .saturating_mul(64)
            .saturating_add((tets.len() as u64).saturating_mul(size_of::<Tet>() as u64))
            .saturating_add((embedding.len() as u64).saturating_mul(32));
        let budget = u64::from(settings.budget_mb.min(2048)) << 20;
        if bytes > budget {
            return Err("XPBD memory budget exceeded".into());
        }
        let pos: Vec<Vec3> = initial.iter().copied().map(Vec3::from).collect();
        let b: Vec<Vec3> = body.iter().copied().map(Vec3::from).collect();
        let body_t1 = vec![Vec3::ZERO; b.len()];
        let bvh_tris = Vec::with_capacity(faces.len());
        let bvh_nodes = Vec::with_capacity(faces.len().saturating_mul(2));
        Ok(Self {
            prev: pos.clone(),
            vel: vec![Vec3::ZERO; pos.len()],
            goal_a: pos.clone(),
            goal_b: pos.clone(),
            pos,
            inv_mass,
            pins: pins.to_vec(),
            body_a: b.clone(),
            body_b: b,
            body_t1,
            faces: faces.to_vec(),
            bvh_tris,
            bvh_nodes,
            bvh_stack: Vec::with_capacity(64),
            tets,
            reinforced,
            embedding,
            settings,
            friction,
            first_frame: true,
            launch: false,
            queued: Vec::new(),
            bytes,
        })
    }

    pub fn launch(&mut self) {
        self.launch = true;
    }

    pub fn enqueue(&mut self, goals: &[Point], body: &[Point]) -> Result<()> {
        let n = self.pos.len();
        points(goals, n)?;
        points(body, self.body_b.len())?;
        for i in 0..n {
            self.goal_a[i] = self.goal_b[i];
            self.goal_b[i] = Vec3::from(goals[i]);
        }
        for (i, &p) in body.iter().enumerate() {
            self.body_a[i] = self.body_b[i];
            self.body_b[i] = Vec3::from(p);
        }

        let s = self.settings;
        let steps = s.substeps as f32;
        let dt = 1.0 / (s.fps * steps);
        let decay = (-dt * s.damping).exp();
        let gravity = Vec3::from(s.gravity);
        let launch = std::mem::take(&mut self.launch);
        let follow_x = if self.first_frame && !launch {
            0.0
        } else {
            s.follow
        };
        let reinforced = self.reinforced;

        for k in 0..s.substeps {
            let t0 = k as f32 / steps;
            let t1 = (k + 1) as f32 / steps;
            let do_launch = k == 0 && launch;
            let rate = (t1 - t0) / dt;

            // Predict (mirrors cloth.wgsl).
            for i in 0..n {
                let p = self.pos[i];
                self.prev[i] = p;
                let goal = self.goal_a[i].lerp(self.goal_b[i], t1);
                let w = self.inv_mass[i];
                if w == 0.0 {
                    self.pos[i] = goal;
                    continue;
                }
                let carried = (self.goal_b[i] - self.goal_a[i]) * rate;
                let mut vel = self.vel[i];
                if do_launch {
                    vel += carried;
                }
                let mut v = vel * decay + dt * gravity;
                if follow_x > 0.0 {
                    v += follow_x * (1.0 - decay) * carried;
                }
                let pin = self.pins[i];
                let weight = w * dt * dt * pin;
                let blend = weight / (weight + s.pin_compliance * (1.0 - pin)).max(1e-20);
                let inertial = p + dt * cap(v, s.speed_limit);
                self.pos[i] = inertial + blend * (goal - inertial);
            }

            // Coupled Stable Neo-Hookean XPBD tet projection (mirrors tet.wgsl).
            for sweep in 0..s.iterations {
                for tet in &mut self.tets {
                    let [i0, i1, i2, i3] = tet.ids.map(|id| id as usize);
                    let w = Vec4::new(
                        self.inv_mass[i0],
                        self.inv_mass[i1],
                        self.inv_mass[i2],
                        self.inv_mass[i3],
                    );
                    if w == Vec4::ZERO {
                        continue;
                    }
                    let mut a = self.pos[i0];
                    let mut b = self.pos[i1];
                    let mut c = self.pos[i2];
                    let mut d = self.pos[i3];
                    let inv = Mat3::from_cols(
                        Vec3::from_slice(&tet.inverse[0]),
                        Vec3::from_slice(&tet.inverse[1]),
                        Vec3::from_slice(&tet.inverse[2]),
                    );
                    let f = Mat3::from_cols(b - a, c - a, d - a) * inv;
                    let cof = cofactor(f);
                    let j = f.x_axis.dot(cof.x_axis);
                    let inv_t = inv.transpose();
                    let h = gradients(cof * inv_t);

                    if inner(cof, cof) < 1e-10 {
                        let rest = cofactor(inv).transpose() * (1.0 / inv.determinant());
                        let origin =
                            (a + b + c + d - rest.x_axis - rest.y_axis - rest.z_axis) * 0.25;
                        for (idx, target) in [
                            (i0, origin),
                            (i1, origin + rest.x_axis),
                            (i2, origin + rest.y_axis),
                            (i3, origin + rest.z_axis),
                        ] {
                            if self.inv_mass[idx] > 0.0 {
                                self.prev[idx] += target - self.pos[idx];
                                self.pos[idx] = target;
                            }
                        }
                        tet.lambda = [0.0; 4];
                        continue;
                    }
                    if j < 0.0 {
                        let scores = [
                            w.x * h[0].length_squared(),
                            w.y * h[1].length_squared(),
                            w.z * h[2].length_squared(),
                            w.w * h[3].length_squared(),
                        ];
                        let (best_k, &best) = scores
                            .iter()
                            .enumerate()
                            .max_by(|x, y| x.1.total_cmp(y.1))
                            .unwrap();
                        if best > 0.0 {
                            let wk = w[best_k];
                            let delta = h[best_k] * (-2.0 * j * wk / best);
                            let shift = if w.x > 0.0 && w.y > 0.0 && w.z > 0.0 && w.w > 0.0 {
                                let sum_m = 1.0 / w.x + 1.0 / w.y + 1.0 / w.z + 1.0 / w.w;
                                delta * ((1.0 / wk) / sum_m)
                            } else {
                                Vec3::ZERO
                            };
                            let pts = [a, b, c, d];
                            for (m_idx, idx) in [i0, i1, i2, i3].into_iter().enumerate() {
                                if self.inv_mass[idx] > 0.0 {
                                    let target = pts[m_idx]
                                        + if m_idx == best_k { delta } else { Vec3::ZERO }
                                        - shift;
                                    self.prev[idx] += target - self.pos[idx];
                                    self.pos[idx] = target;
                                }
                            }
                            tet.lambda = [0.0; 4];
                            continue;
                        }
                    }

                    let norm = inner(f, f).sqrt();
                    let g = gradients((f * inv_t) * (1.0 / norm));
                    let ax = tet.inverse[0][3];
                    let ay = tet.inverse[1][3];
                    let offset = tet.inverse[2][3];
                    let (px, py) = if sweep == 0 {
                        (0.0, 0.0)
                    } else {
                        (tet.lambda[0], tet.lambda[1])
                    };
                    let rhs_x = -(j - 1.0 - offset) - ax * px;
                    let rhs_y = -norm - ay * py;
                    let hh_raw = weighted(h, h, w);
                    let gh = weighted(g, h, w);
                    let hh = hh_raw + ax;
                    let ratio = gh / hh;
                    let r = [
                        g[0] - h[0] * ratio,
                        g[1] - h[1] * ratio,
                        g[2] - h[2] * ratio,
                        g[3] - h[3] * ratio,
                    ];
                    let dl = rhs_x / hh;
                    let dd =
                        (rhs_y - ratio * rhs_x) / (weighted(r, r, w) + ay + ratio * ratio * ax);
                    let gh_over_hh = gh / hh_raw.max(1e-16);
                    let grad = gradients(inv_t);
                    let beta = ay / (ay + 0.25 * weighted(grad, grad, w));
                    let one_minus_beta = 1.0 - beta;
                    tet.lambda[0] = px + dl - ratio * dd;
                    tet.lambda[1] = py + dd;
                    if w.x > 0.0 {
                        let tangent = g[0] - h[0] * gh_over_hh;
                        a += w.x * (h[0] * dl + (r[0] - tangent * one_minus_beta) * dd);
                    }
                    if w.y > 0.0 {
                        let tangent = g[1] - h[1] * gh_over_hh;
                        b += w.y * (h[1] * dl + (r[1] - tangent * one_minus_beta) * dd);
                    }
                    if w.z > 0.0 {
                        let tangent = g[2] - h[2] * gh_over_hh;
                        c += w.z * (h[2] * dl + (r[2] - tangent * one_minus_beta) * dd);
                    }
                    if w.w > 0.0 {
                        let tangent = g[3] - h[3] * gh_over_hh;
                        d += w.w * (h[3] * dl + (r[3] - tangent * one_minus_beta) * dd);
                    }
                    // Tension-only Green strain: E/2 * max(0,(|Fa|²-1)/2)².
                    // Use the updated positions for each family, as in tet.wgsl.
                    if reinforced {
                        for (fi, fibre) in tet.fibres.iter().enumerate() {
                            let alpha = fibre[3];
                            if alpha == 0. {
                                continue;
                            }
                            let v = (b - a) * fibre[0] + (c - a) * fibre[1] + (d - a) * fibre[2];
                            let v2 = v.length_squared();
                            let strain = 0.5 * (v2 - 1.);
                            let last = if sweep == 0 { 0. } else { tet.lambda[fi + 2] };
                            if strain <= 0. && last == 0. {
                                tet.lambda[fi + 2] = 0.;
                                continue;
                            }
                            let coeff = Vec4::new(
                                -(fibre[0] + fibre[1] + fibre[2]),
                                fibre[0],
                                fibre[1],
                                fibre[2],
                            );
                            let denom = v2 * w.dot(coeff * coeff) + alpha;
                            let delta = ((-strain - alpha * last) / denom).min(-last);
                            tet.lambda[fi + 2] = last + delta;
                            if delta != 0. {
                                let step = v * delta;
                                if w.x > 0. {
                                    a += step * (w.x * coeff.x);
                                }
                                if w.y > 0. {
                                    b += step * (w.y * coeff.y);
                                }
                                if w.z > 0. {
                                    c += step * (w.z * coeff.z);
                                }
                                if w.w > 0. {
                                    d += step * (w.w * coeff.w);
                                }
                            }
                        }
                    }
                    if w.x > 0.0 {
                        self.pos[i0] = a;
                    }
                    if w.y > 0.0 {
                        self.pos[i1] = b;
                    }
                    if w.z > 0.0 {
                        self.pos[i2] = c;
                    }
                    if w.w > 0.0 {
                        self.pos[i3] = d;
                    }
                }
            }

            // Deterministic BVH-accelerated collider projection.
            if !self.faces.is_empty() {
                let thick = s.thickness;
                let max_d2 = (thick * 4.0) * (thick * 4.0);
                for (dst, (&ba, &bb)) in self
                    .body_t1
                    .iter_mut()
                    .zip(self.body_a.iter().zip(&self.body_b))
                {
                    *dst = ba.lerp(bb, t1);
                }
                self.bvh_tris.clear();
                for (fi, face) in self.faces.iter().enumerate() {
                    let a1 = self.body_t1[face[0] as usize];
                    let b1 = self.body_t1[face[1] as usize];
                    let c1 = self.body_t1[face[2] as usize];
                    let min = a1.min(b1).min(c1);
                    let max = a1.max(b1).max(c1);
                    self.bvh_tris.push(TriBounds {
                        min,
                        max,
                        center: (min + max) * 0.5,
                        face: fi as u32,
                    });
                }
                self.bvh_nodes.clear();
                let tri_len = self.bvh_tris.len();
                build_bvh(&mut self.bvh_tris, &mut self.bvh_nodes, 0, tri_len);

                for i in 0..n {
                    if self.inv_mass[i] == 0.0 {
                        continue;
                    }
                    let mut p = self.pos[i];
                    let mut best_d2 = max_d2;
                    let mut best_face = u32::MAX;
                    let mut best_hit: Option<(Vec3, Vec3, Vec3)> = None;
                    self.bvh_stack.clear();
                    self.bvh_stack.push(0);
                    while let Some(ni) = self.bvh_stack.pop() {
                        let node = self.bvh_nodes[ni as usize];
                        if aabb_dist2(p, node.min, node.max) > best_d2 {
                            continue;
                        }
                        if node.count > 0 {
                            let start = node.left_or_first as usize;
                            let end = start + node.count as usize;
                            for tb in &self.bvh_tris[start..end] {
                                if aabb_dist2(p, tb.min, tb.max) > best_d2 {
                                    continue;
                                }
                                let face = self.faces[tb.face as usize];
                                let a1 = self.body_t1[face[0] as usize];
                                let b1 = self.body_t1[face[1] as usize];
                                let c1 = self.body_t1[face[2] as usize];
                                let q = closest_on_tri(p, a1, b1, c1);
                                let d2 = (p - q).length_squared();
                                if (d2 < best_d2 || (d2 == best_d2 && tb.face < best_face))
                                    && let Some(nm) = (b1 - a1).cross(c1 - a1).try_normalize()
                                {
                                    let a0 = self.body_a[face[0] as usize]
                                        .lerp(self.body_b[face[0] as usize], t0);
                                    best_d2 = d2;
                                    best_face = tb.face;
                                    best_hit = Some((q, nm, a1 - a0));
                                }
                            }
                        } else {
                            let left = ni + 1;
                            let right = node.left_or_first;
                            let dl = aabb_dist2(
                                p,
                                self.bvh_nodes[left as usize].min,
                                self.bvh_nodes[left as usize].max,
                            );
                            let dr = aabb_dist2(
                                p,
                                self.bvh_nodes[right as usize].min,
                                self.bvh_nodes[right as usize].max,
                            );
                            if dl <= dr {
                                if dr <= best_d2 {
                                    self.bvh_stack.push(right);
                                }
                                if dl <= best_d2 {
                                    self.bvh_stack.push(left);
                                }
                            } else {
                                if dl <= best_d2 {
                                    self.bvh_stack.push(left);
                                }
                                if dr <= best_d2 {
                                    self.bvh_stack.push(right);
                                }
                            }
                        }
                    }
                    if let Some((q, nm, disp)) = best_hit {
                        let signed = (p - q).dot(nm);
                        if signed < thick && signed > -thick * 4.0 {
                            let pen = thick - signed;
                            p += nm * pen;
                            if self.friction > 0.0 {
                                let rel = (p - self.prev[i]) - disp;
                                let tang = rel - nm * rel.dot(nm);
                                let tl = tang.length();
                                let max_f = self.friction * pen;
                                if tl > 1e-12 {
                                    p -= tang * (max_f / tl).min(1.0);
                                }
                            }
                            self.pos[i] = p;
                        }
                    }
                }
            }

            // Velocity update.
            let inv_dt = 1.0 / dt;
            for i in 0..n {
                self.vel[i] = if self.inv_mass[i] == 0.0 {
                    Vec3::ZERO
                } else {
                    cap((self.pos[i] - self.prev[i]) * inv_dt, s.speed_limit)
                };
            }
        }

        self.first_frame = false;

        // Embed surface vertices from cage nodes.
        let mut out = Vec::with_capacity(self.embedding.len());
        for e in &self.embedding {
            let mut p = Vec3::ZERO;
            for k in 0..4 {
                p += self.pos[e.ids[k] as usize] * e.weights[k];
            }
            out.push(p.to_array());
        }
        self.queued.push(out);
        Ok(())
    }

    pub fn drain(&mut self) -> Vec<Vec<Point>> {
        std::mem::take(&mut self.queued)
    }
}