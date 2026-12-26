//! Deterministic CPU reference implementation of the variable-length CSR
//! XPBD-Cosserat hair & fur solver and one-shot equilibrium settler.
//! Mirrors `shaders/groom.wgsl` operation-for-operation for CPU-vs-GPU parity.

use crate::Error;
use crate::collider::{Colliders, apply_coulomb, query_contact, safe_unit};
use crate::groom::{
    CLUMP_BINS, ForceField, GRID_MASS_SCALE, GRID_POS_SCALE, GRID_VEL_SCALE, GpuParticle, GpuRest,
    GpuRoot, GpuStrand, Groom, GroomDiagnostics, GroomFrame, GroomSettings, RigidFrame,
    RootBinding, SettleParams, SettleReport, SkinMesh, StepInput, compile_groom, curl_noise_3d,
    eval_roots, hash_cell,
};
use glam::{Quat, Vec3};
use std::f32::consts::PI;
use std::time::Instant;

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
fn qdot_raw(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn qrot_z(q: [f32; 4]) -> Vec3 {
    let qv = Vec3::new(q[0], q[1], q[2]);
    let x = Vec3::Z;
    x + 2.0 * qv.cross(qv.cross(x) + x * q[3])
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

/// CPU reference XPBD-Cosserat solver for variable-length hair & fur grooms.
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
    center: Vec3,
    time: f32,
}

impl CpuGroomSolver {
    pub fn new(
        groom: &Groom,
        settings: GroomSettings,
        initial_rigid: RigidFrame,
        initial_skin: Option<&SkinMesh>,
    ) -> Result<Self, Error> {
        let (compiled, roots) = compile_groom(groom, &settings, initial_rigid, initial_skin)?;
        let grid_buckets = if settings.interaction.is_active() {
            settings.interaction.resolved_buckets(compiled.particles.len())
        } else {
            64
        };
        let clump_words = if settings.interaction.clump > 0.0 {
            compiled.clump_count as usize * CLUMP_BINS * 4
        } else {
            4
        };
        let grid = vec![0i32; grid_buckets as usize * 8 + clump_words];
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
            center: compiled.center,
            time: 0.0,
        })
    }

    pub fn settings(&self) -> &GroomSettings {
        &self.settings
    }

    pub fn set_settings(&mut self, settings: GroomSettings) -> Result<(), Error> {
        settings.validate()?;
        if settings.interaction.is_active() {
            let buckets = settings.interaction.resolved_buckets(self.state.len());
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
        }
        self.settings = settings;
        Ok(())
    }

    /// Overwrite current particle positions (e.g. to test curl spring-back from a
    /// deformed state) and zero velocities.
    pub fn set_positions(&mut self, points: &[[f32; 3]]) -> Result<(), Error> {
        if points.len() != self.state.len() || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("invalid solver position override"));
        }
        for (p, &xyz) in self.state.iter_mut().zip(points) {
            p.pos[0] = xyz[0];
            p.pos[1] = xyz[1];
            p.pos[2] = xyz[2];
            p.prev_pos = p.pos;
            p.vel = [0.0; 4];
            p.ang_vel = [0.0; 4];
        }
        for (s, st) in self.strands.iter().enumerate() {
            let start = st.offset as usize;
            let len = st.len as usize;
            let mut prev_q = self.prev_roots[s].1;
            for e in 0..len - 1 {
                let a = Vec3::from_slice(&self.state[start + e].pos[..3]);
                let b = Vec3::from_slice(&self.state[start + e + 1].pos[..3]);
                let t = safe_unit(b - a, prev_q * Vec3::Z);
                let q = crate::transport(prev_q, t);
                self.state[start + e].quat = q.to_array();
                self.state[start + e].prev_quat = q.to_array();
                prev_q = q;
            }
        }
        Ok(())
    }

    pub fn points(&self) -> Vec<[f32; 3]> {
        self.state
            .iter()
            .map(|p| [p.pos[0], p.pos[1], p.pos[2]])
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
            orientations: self.orientations(),
            diagnostics: diag,
        })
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
        let (roots, next_roots) =
            eval_roots(&self.bindings, input.rigid, input.skin, &self.prev_roots)?;

        let s = self.settings;
        let frame_dt = 1.0 / s.fps;
        let inv_frame_dt = s.fps;
        let h = frame_dt / s.substeps as f32;
        let interact = s.interaction.is_active();
        let clump_off = self.grid_buckets as usize * 8;

        // Track frame-start positions for exact max_disp across the step.
        let mut diag = GroomDiagnostics::default();
        for k in 0..s.substeps {
            let t0 = k as f32 / s.substeps as f32;
            let t1 = (k + 1) as f32 / s.substeps as f32;
            let is_last = k + 1 == s.substeps;
            let reset_now = velocity_reset && k == 0;
            if interact {
                self.scatter_grid(clump_off);
            }
            let sub_diag = self.solve_substep(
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
            diag.peak_strain = diag.peak_strain.max(sub_diag.peak_strain);
            if is_last {
                diag.max_penetration = sub_diag.max_penetration;
            }
            diag.max_disp = diag.max_disp.max(sub_diag.max_disp);
            diag.max_speed = diag.max_speed.max(sub_diag.max_speed);
            diag.contacts = diag.contacts.saturating_add(sub_diag.contacts);
            self.time += h;
        }

        // Update running groom center for bounded fixed-point clump accumulation.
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
            let vel = Vec3::new(p.vel[0], p.vel[1], p.vel[2]).clamp(Vec3::splat(-64.0), Vec3::splat(64.0));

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
        is_last: bool,
    ) -> GroomDiagnostics {
        let s = self.settings;
        let gravity = Vec3::from(s.gravity);
        let lin_damp = (-h * s.damping).exp();
        let ang_damp = (-h * s.angular_damping).exp();
        let drag_base = s.air_density / (s.density * PI);
        let drag_n = drag_base * s.normal_drag;
        let drag_t = drag_base * s.tangent_drag;
        let interact = s.interaction.is_active();
        let cell_size = s.interaction.cell_size;
        let inv_cell = 1.0 / cell_size;
        let mask = self.grid_buckets - 1;
        let fric_blend = 1.0 - (-s.interaction.friction * h).exp();
        let has_colliders = !colliders.is_empty();
        let sim_time = self.time;

        let mut diag = GroomDiagnostics::default();

        for sid in 0..self.strands.len() {
            let st = self.strands[sid];
            let start = st.offset as usize;
            let len = st.len as usize;
            let n_edges = len - 1;
            let rt = &roots[sid];
            let p0 = Vec3::new(rt.prev_pos[0], rt.prev_pos[1], rt.prev_pos[2]);
            let p1 = Vec3::new(rt.curr_pos[0], rt.curr_pos[1], rt.curr_pos[2]);
            let pin = p0.lerp(p1, t1);
            let q_root = qnorm_raw([
                rt.prev_q[0] + (rt.curr_q[0] - rt.prev_q[0]) * t1,
                rt.prev_q[1] + (rt.curr_q[1] - rt.prev_q[1]) * t1,
                rt.prev_q[2] + (rt.curr_q[2] - rt.prev_q[2]) * t1,
                rt.prev_q[3] + (rt.curr_q[3] - rt.prev_q[3]) * t1,
            ]);

            // 1. Save root & predict positions.
            self.state[start].prev_pos = self.state[start].pos;
            self.state[start].pos[0] = pin.x;
            self.state[start].pos[1] = pin.y;
            self.state[start].pos[2] = pin.z;

            for i in 1..len {
                let idx = start + i;
                let r = self.rest[idx];
                let old_pos = Vec3::new(
                    self.state[idx].pos[0],
                    self.state[idx].pos[1],
                    self.state[idx].pos[2],
                );
                let prev_parent = Vec3::new(
                    self.state[idx - 1].prev_pos[0],
                    self.state[idx - 1].prev_pos[1],
                    self.state[idx - 1].prev_pos[2],
                );
                self.state[idx].prev_pos = self.state[idx].pos;

                let mut v = if vel_reset {
                    Vec3::ZERO
                } else {
                    Vec3::new(
                        self.state[idx].vel[0],
                        self.state[idx].vel[1],
                        self.state[idx].vel[2],
                    )
                };
                let mut acc = gravity;
                for f in fields {
                    acc += f.eval(old_pos);
                }

                if interact {
                    let ix = (old_pos.x * inv_cell).floor() as i32;
                    let iy = (old_pos.y * inv_cell).floor() as i32;
                    let iz = (old_pos.z * inv_cell).floor() as i32;
                    let base = hash_cell(ix, iy, iz, mask) * 8;
                    let rho = self.grid[base] as f32 / GRID_MASS_SCALE;
                    if rho > 1e-4 {
                        let cell_center = Vec3::new(
                            (ix as f32 + 0.5) * cell_size,
                            (iy as f32 + 0.5) * cell_size,
                            (iz as f32 + 0.5) * cell_size,
                        );
                        let com = cell_center
                            + Vec3::new(
                                self.grid[base + 4] as f32,
                                self.grid[base + 5] as f32,
                                self.grid[base + 6] as f32,
                            ) / (rho * GRID_POS_SCALE);
                        if s.interaction.friction > 0.0 {
                            let v_mean = Vec3::new(
                                self.grid[base + 1] as f32,
                                self.grid[base + 2] as f32,
                                self.grid[base + 3] as f32,
                            ) / (rho * GRID_VEL_SCALE);
                            v += (v_mean - v) * fric_blend;
                        }
                        if s.interaction.repulsion > 0.0 && rho > s.interaction.target_density {
                            let sample_rho = |dx: i32, dy: i32, dz: i32| -> f32 {
                                self.grid[hash_cell(ix + dx, iy + dy, iz + dz, mask) * 8] as f32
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
                    if s.interaction.clump > 0.0 && st.clump_id < self.clump_count {
                        let bin = ((r.u * CLUMP_BINS as f32) as usize).min(CLUMP_BINS - 1);
                        let cb = clump_off + (st.clump_id as usize * CLUMP_BINS + bin) * 4;
                        let cm = self.grid[cb] as f32 / GRID_MASS_SCALE;
                        if cm > 1e-4 {
                            let cpos = self.center
                                + Vec3::new(
                                    self.grid[cb + 1] as f32,
                                    self.grid[cb + 2] as f32,
                                    self.grid[cb + 3] as f32,
                                ) / (cm * GRID_POS_SCALE);
                            acc += (cpos - old_pos) * (s.interaction.clump * r.u);
                        }
                    }
                }

                // Anisotropic aerodynamic drag + 3D curl-noise wind.
                let mut air = wind;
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
                v = (v + dv) * lin_damp + acc * h;

                let pred = old_pos + v * h;
                self.state[idx].pos[0] = pred.x;
                self.state[idx].pos[1] = pred.y;
                self.state[idx].pos[2] = pred.z;
                // Reuse vel / ang_vel slots during constraint solve to store last contact (n, v).
                self.state[idx].vel = [0.0; 4];
            }

            // Predict edge orientations.
            for e in 0..n_edges {
                let idx = start + e;
                let q = self.state[idx].quat;
                self.state[idx].prev_quat = q;
                let w = if vel_reset {
                    Vec3::ZERO
                } else {
                    Vec3::new(
                        self.state[idx].ang_vel[0],
                        self.state[idx].ang_vel[1],
                        self.state[idx].ang_vel[2],
                    ) * ang_damp
                };
                let dq = qmul_raw(q, [w.x, w.y, w.z, 0.0]);
                let half_h = 0.5 * h;
                self.state[idx].quat = qnorm_raw([
                    q[0] + half_h * dq[0],
                    q[1] + half_h * dq[1],
                    q[2] + half_h * dq[2],
                    q[3] + half_h * dq[3],
                ]);
                self.state[idx].ang_vel = [0.0; 4];
            }
            self.state[start + len - 1].ang_vel = [0.0; 4];

            // 1b. Query and cache one linearized contact plane per free point for this substep.
            // vel = [nx, ny, nz, plane_d], ang_vel = [vx, vy, vz, flag] (0=far, 1=cached, 2=touched).
            if has_colliders {
                for i in 1..len {
                    let idx = start + i;
                    let clearance = self.rest[idx].radius + s.margin;
                    let prev_p = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                    let pred_p = Vec3::from_slice(&self.state[idx].pos[..3]);
                    let hit =
                        query_contact(colliders, prev_p, pred_p, clearance, t0, t1, inv_frame_dt);
                    if hit.gap < 0.025 {
                        let plane_d = pred_p.dot(hit.normal) - hit.gap;
                        self.state[idx].vel = [hit.normal.x, hit.normal.y, hit.normal.z, plane_d];
                        self.state[idx].ang_vel =
                            [hit.velocity.x, hit.velocity.y, hit.velocity.z, 1.0];
                    }
                }
            }

            // 2. XPBD-Cosserat constraint iterations.
            let k_root = (s.root_stiffness * st.stiffness_scale).clamp(0.0, 1.0);
            let h2 = h * h;

            for _ in 0..s.iterations {
                // a) Root-normal angular constraint (groomed growth direction in skin frame).
                if k_root > 0.0 {
                    let mut qt = qnorm_raw(qmul_raw(q_root, self.rest[start].omega0));
                    let q0 = self.state[start].quat;
                    if qdot_raw(q0, qt) < 0.0 {
                        qt = [-qt[0], -qt[1], -qt[2], -qt[3]];
                    }
                    self.state[start].quat = qnorm_raw([
                        q0[0] + (qt[0] - q0[0]) * k_root,
                        q0[1] + (qt[1] - q0[1]) * k_root,
                        q0[2] + (qt[2] - q0[2]) * k_root,
                        q0[3] + (qt[3] - q0[3]) * k_root,
                    ]);
                }

                // b) Cosserat Darboux bend & twist (red-black: odd then even, matching GPU wg).
                if st.stiffness_scale > 0.0 {
                    for parity in [1usize, 2usize] {
                    for e in (parity..n_edges).step_by(2) {
                        let r = self.rest[start + e];
                        let taper = (1.0 + (s.stiffness_taper - 1.0) * r.u).max(1e-4)
                            * st.stiffness_scale;
                        let q0 = self.state[start + e - 1].quat;
                        let q1 = self.state[start + e].quat;
                        let dq = qmul_raw(qconj_raw(q0), q1);
                        let omega = Vec3::new(dq[0], dq[1], dq[2]);
                        let omega0 = Vec3::new(r.omega0[0], r.omega0[1], r.omega0[2]);
                        let sign = if (omega + omega0).length_squared()
                            < (omega - omega0).length_squared()
                        {
                            -1.0
                        } else {
                            1.0
                        };
                        let phi = omega - omega0 * sign;
                        let w0 = if e == 1 { 1.0 - k_root } else { 1.0 };
                        let w1 = 1.0;
                        let alpha_b = s.bend_compliance / (taper * h2);
                        let alpha_t = s.twist_compliance / (taper * h2);
                        let kb = 1.0 / (w0 + w1 + alpha_b);
                        let kt = 1.0 / (w0 + w1 + alpha_t);
                        let domega = [phi.x * kb, phi.y * kb, phi.z * kt, 0.0];
                        let dq0 = qmul_raw(q1, domega);
                        let dq1 = qmul_raw(q0, domega);
                        self.state[start + e - 1].quat = qnorm_raw([
                            q0[0] + w0 * dq0[0],
                            q0[1] + w0 * dq0[1],
                            q0[2] + w0 * dq0[2],
                            q0[3] + w0 * dq0[3],
                        ]);
                        self.state[start + e].quat = qnorm_raw([
                            q1[0] - w1 * dq1[0],
                            q1[1] - w1 * dq1[1],
                            q1[2] - w1 * dq1[2],
                            q1[3] - w1 * dq1[3],
                        ]);
                    }
                    }
                }

                // c) Cosserat stretch-shear coupling (red-black: even then odd).
                for parity in [0usize, 1usize] {
                for e in (parity..n_edges).step_by(2) {
                    let i0 = start + e;
                    let i1 = i0 + 1;
                    let l = self.rest[i1].rest_len;
                    let w0 = self.rest[i0].inv_mass;
                    let w1 = self.rest[i1].inv_mass;
                    let x0 = Vec3::from_slice(&self.state[i0].pos[..3]);
                    let x1 = Vec3::from_slice(&self.state[i1].pos[..3]);
                    let q = self.state[i0].quat;
                    let d3 = qrot_z(q);
                    let c = (x1 - x0) / l - d3;
                    let root_hold = if e == 0 { 1.0 - k_root * 0.9 } else { 1.0 };
                    let soft = if e == 0 && k_root > 0.0 {
                        1.0
                    } else {
                        1.0 + (s.bend_compliance / h2).min(24.0)
                    };
                    let wq = 0.5 * (w0 + w1) * root_hold * soft;
                    let s_lam = 1.0 / (w0 + w1 + 4.0 * wq).max(1e-12);
                    let nx0 = x0 + c * (w0 * l * s_lam);
                    let nx1 = x1 - c * (w1 * l * s_lam);
                    self.state[i0].pos[0] = nx0.x;
                    self.state[i0].pos[1] = nx0.y;
                    self.state[i0].pos[2] = nx0.z;
                    self.state[i1].pos[0] = nx1.x;
                    self.state[i1].pos[1] = nx1.y;
                    self.state[i1].pos[2] = nx1.z;
                    let q_e3_bar = qmul_raw(q, [0.0, 0.0, -1.0, 0.0]);
                    let dq = qmul_raw([c.x, c.y, c.z, 0.0], q_e3_bar);
                    let qs = 2.0 * wq * s_lam;
                    self.state[i0].quat = qnorm_raw([
                        q[0] + qs * dq[0],
                        q[1] + qs * dq[1],
                        q[2] + qs * dq[2],
                        q[3] + qs * dq[3],
                    ]);
                }
                }

                // d) Red-black inextensible distance projection (2 sweeps, matching GPU wg).
                for _ in 0..2 {
                    for e in (0..n_edges).step_by(2) {
                        self.project_edge(start + e);
                    }
                    for e in (1..n_edges).step_by(2) {
                        self.project_edge(start + e);
                    }
                }

                // e) Cached-plane collision projection + static/kinetic Coulomb friction.
                if has_colliders {
                    for i in 1..len {
                        let idx = start + i;
                        if self.state[idx].ang_vel[3] > 0.5 {
                            let cn = Vec3::from_slice(&self.state[idx].vel[..3]);
                            let plane_d = self.state[idx].vel[3];
                            let mut p = Vec3::from_slice(&self.state[idx].pos[..3]);
                            let gap = p.dot(cn) - plane_d;
                            if gap < 0.0 {
                                let pen = -gap;
                                let prev_p = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                                let cv = Vec3::from_slice(&self.state[idx].ang_vel[..3]);
                                p += cn * pen;
                                p = apply_coulomb(
                                    p,
                                    prev_p,
                                    cv,
                                    cn,
                                    pen,
                                    h,
                                    s.static_friction,
                                    s.kinetic_friction,
                                );
                                self.state[idx].pos[0] = p.x;
                                self.state[idx].pos[1] = p.y;
                                self.state[idx].pos[2] = p.z;
                                self.state[idx].ang_vel[3] = 2.0;
                            }
                        }
                    }
                }
            }

            // 3. Exact closed-form sphere-plane FTL polish (zero stretch AND zero penetration).
            for i in 1..len {
                let idx = start + i;
                let l = self.rest[idx].rest_len;
                let a = Vec3::from_slice(&self.state[idx - 1].pos[..3]);
                let p = Vec3::from_slice(&self.state[idx].pos[..3]);
                let fallback = qrot_z(self.state[idx - 1].quat);
                let mut p_ftl = a + safe_unit(p - a, fallback) * l;

                if has_colliders {
                    let clearance = self.rest[idx].radius + s.margin;
                    let prev_p = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                    let has_plane = self.state[idx].ang_vel[3] > 0.5;
                    if has_plane {
                        let n = Vec3::from_slice(&self.state[idx].vel[..3]);
                        let plane_d = self.state[idx].vel[3];
                        let gap = p_ftl.dot(n) - plane_d;
                        if gap < 0.0 {
                            let pen = -gap;
                            let cv = Vec3::from_slice(&self.state[idx].ang_vel[..3]);
                            let c = p_ftl + n * pen;
                            let d_a = (a - c).dot(n);
                            if d_a.abs() < l {
                                let p_on = apply_coulomb(
                                    c,
                                    prev_p,
                                    cv,
                                    n,
                                    pen,
                                    h,
                                    s.static_friction,
                                    s.kinetic_friction,
                                );
                                let tang = (p_on - a) - n * (p_on - a).dot(n);
                                let r_t = (l * l - d_a * d_a).max(0.0).sqrt();
                                p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                            } else if d_a <= -l {
                                p_ftl = a + n * l;
                            }
                            self.state[idx].ang_vel[3] = 2.0;
                        }
                    }
                    if (is_last && (has_plane || p_ftl.distance_squared(prev_p) > 0.005 * 0.005)) || p_ftl.distance_squared(prev_p) > 0.02 * 0.02 {
                        for _ in 0..2 {
                            let hit = query_contact(
                                colliders,
                                prev_p,
                                p_ftl,
                                clearance,
                                t0,
                                t1,
                                inv_frame_dt,
                            );
                            if hit.gap >= 0.0 {
                                break;
                            }
                            let n = hit.normal;
                            let pen = -hit.gap;
                            let c = p_ftl + n * pen;
                            let d_a = (a - c).dot(n);
                            if d_a.abs() < l {
                                let p_on = apply_coulomb(
                                    c,
                                    prev_p,
                                    hit.velocity,
                                    n,
                                    pen,
                                    h,
                                    s.static_friction,
                                    s.kinetic_friction,
                                );
                                let tang = (p_on - a) - n * (p_on - a).dot(n);
                                let r_t = (l * l - d_a * d_a).max(0.0).sqrt();
                                p_ftl = a - n * d_a + safe_unit(tang, ortho_tangent(n)) * r_t;
                            } else if d_a <= -l {
                                p_ftl = a + n * l;
                            }
                            let pd = p_ftl.dot(n);
                            self.state[idx].vel = [n.x, n.y, n.z, pd];
                            self.state[idx].ang_vel =
                                [hit.velocity.x, hit.velocity.y, hit.velocity.z, 2.0];
                        }
                    }
                }

                self.state[idx].pos[0] = p_ftl.x;
                self.state[idx].pos[1] = p_ftl.y;
                self.state[idx].pos[2] = p_ftl.z;
            }

            // 4. Velocity & angular-velocity update + diagnostics.
            let r_prev = Vec3::from_slice(&self.state[start].prev_pos[..3]);
            let rv = (pin - r_prev) / h;
            self.state[start].vel = [rv.x, rv.y, rv.z, 0.0];

            for i in 1..len {
                let idx = start + i;
                let prev_p = Vec3::from_slice(&self.state[idx].prev_pos[..3]);
                let p = Vec3::from_slice(&self.state[idx].pos[..3]);
                let parent = Vec3::from_slice(&self.state[idx - 1].pos[..3]);
                let mut new_v = (p - prev_p) / h;
                let cflag = self.state[idx].ang_vel[3];
                if cflag > 1.5 {
                    let cn = Vec3::from_slice(&self.state[idx].vel[..3]);
                    let cv = Vec3::from_slice(&self.state[idx].ang_vel[..3]);
                    let un = (new_v - cv).dot(cn);
                    if un < 0.0 {
                        new_v -= cn * un;
                    }
                    diag.contacts += 1;
                }
                self.state[idx].vel = [new_v.x, new_v.y, new_v.z, 0.0];

                let l = self.rest[idx].rest_len;
                let strain = (p.distance(parent) / l - 1.0).abs();
                let disp = p.distance(prev_p);
                diag.peak_strain = diag.peak_strain.max(strain);
                diag.max_disp = diag.max_disp.max(disp);
                diag.max_speed = diag.max_speed.max(new_v.length());

                if is_last && has_colliders && (cflag > 0.5 || disp > 0.015) {
                    let clearance = self.rest[idx].radius + s.margin;
                    let hit = query_contact(colliders, prev_p, p, clearance, t0, t1, inv_frame_dt);
                    if hit.gap < 0.0 {
                        diag.max_penetration = diag.max_penetration.max(-hit.gap);
                    }
                }
            }

            for e in 0..n_edges {
                let idx = start + e;
                let a = Vec3::from_slice(&self.state[idx].pos[..3]);
                let b = Vec3::from_slice(&self.state[idx + 1].pos[..3]);
                let q_raw = self.state[idx].quat;
                // Minimal swing keeps d3(q) aligned with the FTL-polished edge (preserving twist,
                // eliminating spurious shear-induced tip flutter).
                let q = qswing_z(q_raw, safe_unit(b - a, qrot_z(q_raw)));
                self.state[idx].quat = q;
                let pq = self.state[idx].prev_quat;
                let mut dq = qmul_raw(qconj_raw(pq), q);
                if dq[3] < 0.0 {
                    dq = [-dq[0], -dq[1], -dq[2], -dq[3]];
                }
                let scale = 2.0 / h;
                self.state[idx].ang_vel = [dq[0] * scale, dq[1] * scale, dq[2] * scale, 0.0];
            }
        }

        diag
    }

    #[inline]
    fn project_edge(&mut self, i0: usize) {
        let i1 = i0 + 1;
        let l = self.rest[i1].rest_len;
        let w0 = self.rest[i0].inv_mass;
        let w1 = self.rest[i1].inv_mass;
        let wsum = w0 + w1;
        if wsum <= 0.0 {
            return;
        }
        let x0 = Vec3::from_slice(&self.state[i0].pos[..3]);
        let x1 = Vec3::from_slice(&self.state[i1].pos[..3]);
        let d = x1 - x0;
        let dist = d.length();
        if dist <= 1e-12 {
            return;
        }
        let corr = d * ((dist - l) / (dist * wsum));
        let nx0 = x0 + corr * w0;
        let nx1 = x1 - corr * w1;
        self.state[i0].pos[0] = nx0.x;
        self.state[i0].pos[1] = nx0.y;
        self.state[i0].pos[2] = nx0.z;
        self.state[i1].pos[0] = nx1.x;
        self.state[i1].pos[1] = nx1.y;
        self.state[i1].pos[2] = nx1.z;
    }

    /// One-shot heavily-damped quasi-static equilibrium settle with convergence detection.
    pub fn settle(
        &mut self,
        input: &StepInput<'_>,
        params: SettleParams,
    ) -> Result<SettleReport, Error> {
        params.validate()?;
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
        if eff_wind == [0.0; 3] {
            settle_cfg.air_density = 0.0;
        }
        self.set_settings(settle_cfg)?;

        let mut energy_history = Vec::with_capacity(params.max_steps as usize + 1);
        energy_history.push(self.potential_energy());
        let mut steps = 0u32;
        let mut quiet = 0u32;
        let mut converged = false;
        let mut last_disp = 0.0f32;
        let mut last_strain = 0.0f32;
        let mut last_pen = 0.0f32;

        let res = (|| -> Result<(), Error> {
            for _ in 0..params.max_steps {
                let before: Vec<[f32; 3]> = self.points();
                let d = self.step_internal(input, params.velocity_reset)?;
                steps += 1;
                let mut step_disp = 0.0f32;
                for (a, p) in before.iter().zip(&self.state) {
                    let b = Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
                    step_disp = step_disp.max(Vec3::from(*a).distance(b));
                }
                last_disp = step_disp;
                last_strain = d.peak_strain;
                last_pen = d.max_penetration;
                energy_history.push(self.potential_energy());
                let speed_ok = params.velocity_reset || d.max_speed * params.dt < params.tolerance * 6.0;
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
            Ok(())
        })();

        // Zero residual velocities and restore caller's dynamic settings.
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