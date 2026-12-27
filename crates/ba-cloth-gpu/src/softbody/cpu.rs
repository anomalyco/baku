//! Deterministic CPU fallback for `SoftSolver`, mirroring `tet.wgsl` and
//! `cloth.wgsl` (Stable Neo-Hookean XPBD, Macklin & Müller 2021).

use super::{Embedding, Tet};
use crate::{Face, Point, Result, Settings, faces as check_faces, points};
use glam::{Mat3, Vec3, Vec4};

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
    faces: Vec<Face>,
    tets: Vec<Tet>,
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
        embedding: Vec<Embedding>,
        friction: f32,
        settings: Settings,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        points(body, body.len())?;
        check_faces(faces, body.len())?;
        let bytes = (initial.len() * 64 + tets.len() * size_of::<Tet>() + embedding.len() * 32)
            as u64;
        let budget = u64::from(settings.budget_mb.min(2048)) << 20;
        if bytes > budget {
            return Err("XPBD memory budget exceeded".into());
        }
        let pos: Vec<Vec3> = initial.iter().copied().map(Vec3::from).collect();
        let b: Vec<Vec3> = body.iter().copied().map(Vec3::from).collect();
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
            faces: faces.to_vec(),
            tets,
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
                    let a = self.pos[i0];
                    let b = self.pos[i1];
                    let c = self.pos[i2];
                    let d = self.pos[i3];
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
                        let origin = (a + b + c + d - rest.x_axis - rest.y_axis - rest.z_axis) * 0.25;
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
                    let hh = weighted(h, h, w) + ax;
                    let ratio = weighted(g, h, w) / hh;
                    let r = std::array::from_fn(|m| g[m] - h[m] * ratio);
                    let dl = rhs_x / hh;
                    let dd = (rhs_y - ratio * rhs_x)
                        / (weighted(r, r, w) + ay + ratio * ratio * ax);
                    let gh_over_hh = weighted(g, h, w) / weighted(h, h, w).max(1e-16);
                    let grad = gradients(inv_t);
                    let beta = ay / (ay + 0.25 * weighted(grad, grad, w));
                    tet.lambda[0] = px + dl - ratio * dd;
                    tet.lambda[1] = py + dd;
                    let ids = [i0, i1, i2, i3];
                    let ws = [w.x, w.y, w.z, w.w];
                    for m in 0..4 {
                        if ws[m] > 0.0 {
                            let tangent = g[m] - h[m] * gh_over_hh;
                            let dx = h[m] * dl + (r[m] - tangent * (1.0 - beta)) * dd;
                            self.pos[ids[m]] += ws[m] * dx;
                        }
                    }
                    // Tension-only Green strain: E/2 * max(0,(|Fa|²-1)/2)².
                    // Use the updated positions for each family, as in tet.wgsl.
                    for (k, fibre) in tet.fibres.iter().enumerate() {
                        let alpha = fibre[3];
                        if alpha == 0. { continue; }
                        let [a,b,c,d] = ids.map(|id| self.pos[id]);
                        let v = (b-a)*fibre[0] + (c-a)*fibre[1] + (d-a)*fibre[2];
                        let strain = 0.5 * (v.length_squared() - 1.);
                        let grad = gradients(Mat3::from_cols(v*fibre[0], v*fibre[1], v*fibre[2]));
                        let last = if sweep == 0 { 0. } else { tet.lambda[k+2] };
                        let delta = ((-strain - alpha * last) / (weighted(grad,grad,w)+alpha)).min(-last);
                        tet.lambda[k+2] = last + delta;
                        for m in 0..4 {
                            if ws[m] > 0. { self.pos[ids[m]] += grad[m] * (ws[m] * delta); }
                        }
                    }
                }
            }

            // Simple deterministic collider projection (when collider faces are supplied).
            if !self.faces.is_empty() {
                let thick = s.thickness;
                for i in 0..n {
                    if self.inv_mass[i] == 0.0 {
                        continue;
                    }
                    let mut p = self.pos[i];
                    let mut best_d2 = (thick * 4.0) * (thick * 4.0);
                    let mut best_hit: Option<(Vec3, Vec3, Vec3)> = None;
                    for face in &self.faces {
                        let a1 = self.body_a[face[0] as usize].lerp(self.body_b[face[0] as usize], t1);
                        let b1 = self.body_a[face[1] as usize].lerp(self.body_b[face[1] as usize], t1);
                        let c1 = self.body_a[face[2] as usize].lerp(self.body_b[face[2] as usize], t1);
                        let q = closest_on_tri(p, a1, b1, c1);
                        let d2 = (p - q).length_squared();
                        if d2 < best_d2
                            && let Some(nm) = (b1 - a1).cross(c1 - a1).try_normalize()
                        {
                            let a0 = self.body_a[face[0] as usize]
                                .lerp(self.body_b[face[0] as usize], t0);
                            best_d2 = d2;
                            best_hit = Some((q, nm, a1 - a0));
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
