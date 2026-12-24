//! Bending: folds return to their rest angle, creases stay.
//!
//! Over one substep the cloth relaxes along the gradient of its bending energy.
//! That conserves linear and angular momentum, because every fold moves its four
//! vertices with one common torque. Threads bend far too stiffly for a single
//! explicit or damped step: at 3 mm edges a damped step leaves leather a hundred
//! times too soft. A few passes of a stabilized Runge–Kutta–Chebyshev scheme
//! reach s² times as far as one and keep the stiffness of every smooth bend exact.
use super::Frame;
use super::assembly::{Assembly, Hinge};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::sim::{Core, Stage, Tick, V};
use crate::Result;
use bytemuck::{Pod, Zeroable};
use std::any::Any;
use std::collections::HashMap;
use wgpu::{Buffer, BufferUsages as Usage};

/// What a pass may leave of the shortest folds. Below 1/3, where they would
/// start to swing from substep to substep.
const REMAINDER: f64 = 0.25;
/// Room for triangles that get squeezed and for folds that harden.
const ROOM: f64 = 1.3;
/// Share of the cloth whose folds may be too fast for the passes. Such folds,
/// between slivers, stay stable but bend softer.
const FAST: f64 = 0.001;
/// Length of cloth over which `Material::crease_angle` is measured, m.
const CREASE_SPAN: f32 = 0.01;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Fold {
    ids: [u32; 4],
    /// Torque per radian, N·m, that alone would move as fast as the fastest
    /// motion this fold takes part in.
    bound: f32,
    rigidity: f32,
    /// Growth of the torque with the squared angle.
    hardening: f32,
    /// Damping time, s.
    damping: f32,
    /// Angle past which the fold starts to stay, and how fast, 1/s.
    crease: f32,
    rate: f32,
    /// Range of `Link` with the folds that act on this one, itself included.
    links: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Link {
    fold: u32,
    torque: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pass {
    /// How far the last pass is continued, and the new step, s².
    carry: f32,
    step: f32,
    /// Largest stable product of torque and mobility, 1/s².
    room: f32,
    /// Bit 0: which of the two moves is the last one. Bit 1: first pass. Bit 2: last.
    flags: u32,
}

/// Passes over one substep, for a decay rate up to `reach` / substep².
fn chebyshev(count: usize) -> (Vec<[f64; 2]>, f64) {
    let edge = ((1. / REMAINDER).acosh() / count as f64).cosh();
    let (mut t, mut slope) = (vec![1., edge], vec![0., 1.]);
    for k in 2..=count {
        slope.push(2. * t[k - 1] + 2. * edge * slope[k - 1] - slope[k - 2]);
        t.push(2. * edge * t[k - 1] - t[k - 2]);
    }
    let scale = t[count] / slope[count];
    let passes = (1..=count).map(|k| {
        if k == 1 {
            [0., scale / edge]
        } else {
            [t[k - 2] / t[k], 2. * scale * t[k - 1] / t[k]]
        }
    });
    (passes.collect(), (edge + 1.) / scale)
}

/// Fastest decay of each fold: 1/s² elastic, 1/s from damping, and its area.
struct Speed {
    elastic: f64,
    damped: f64,
    area: f64,
}

fn passes(speeds: &[Speed], dt: f64) -> usize {
    let rate = |s: &Speed| ROOM * dt * (dt * s.elastic + s.damped);
    let total: f64 = speeds.iter().map(|s| s.area).sum();
    let mut order: Vec<(f64, f64)> = speeds.iter().map(|s| (rate(s), s.area)).collect();
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut left = FAST * total;
    let need = order.iter().find(|(_, area)| {
        left -= area;
        left < 0.
    });
    let need = need.map_or(0., |n| n.0);
    // The reach grows with the square of the count.
    let mut count = 1;
    while chebyshev(count).1 < need {
        count += 1;
    }
    count
}

pub(crate) struct Bending {
    turn: wgpu::ComputePipeline,
    bend: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// Bindings from 1 on.
    buffers: Vec<Buffer>,
    /// Rest angle and last angle per fold.
    states: Buffer,
    /// The two triangles of every fold.
    triangles: Vec<[u32; 2]>,
    speeds: Vec<Speed>,
    dt: f32,
    count: usize,
    stride: usize,
    bind: Option<wgpu::BindGroup>,
    folds: usize,
}

/// Derivative of the angle by the height of each vertex, flat, and the area
/// that belongs to the fold.
fn slopes(cloth: &Assembly, h: &Hinge) -> ([f64; 4], f64) {
    let side = |i: usize| {
        let t = h.triangles[i] as usize;
        let at = |id: u32| {
            let k = cloth.triangles[t].iter().position(|&v| v == id);
            cloth.corners[t][k.expect("a hinge joins its triangles")].as_dvec2()
        };
        let [a, b, c] = [at(h.ids[0]), at(h.ids[1]), at(h.ids[2 + i])];
        let e = b - a;
        let height = e.perp_dot(c - a).abs() / e.length();
        let foot = e.dot(c - a) / e.length_squared();
        (1. / height, foot, 0.5 * height * e.length())
    };
    let [(p, s, one), (q, r, two)] = [side(0), side(1)];
    let ends = [(s - 1.) * p + (r - 1.) * q, -s * p - r * q];
    ([ends[0], ends[1], p, q], (one + two) / 3.)
}

/// Bound of the fastest elastic motion that each vertex takes part in, 1/s²:
/// the sum over its row of the matrix stiffness / mass of the flat cloth.
fn rates(
    cloth: &Assembly,
    slopes: &[[f64; 4]],
    rows: &[[u32; 2]],
    roles: &[u32],
    starts: &[u32],
) -> Vec<f64> {
    let n = cloth.positions.len();
    let mut slot = vec![u32::MAX; n];
    let mut near: Vec<(u32, f64)> = vec![];
    let row = |i: usize| {
        near.clear();
        for role in &roles[starts[i] as usize..starts[i + 1] as usize] {
            let (fold, role) = (*role as usize >> 2, *role as usize & 3);
            let [first, count] = rows[fold].map(|k| k as usize);
            for c in &cloth.couplings[first..first + count] {
                let other = c.hinges[1] as usize;
                let torque = slopes[fold][role] * f64::from(c.torque);
                for (&k, slope) in cloth.hinges[other].ids.iter().zip(&slopes[other]) {
                    let s = &mut slot[k as usize];
                    if *s == u32::MAX {
                        *s = near.len() as u32;
                        near.push((k, 0.));
                    }
                    near[*s as usize].1 += torque * slope;
                }
            }
        }
        for (k, _) in &near {
            slot[*k as usize] = u32::MAX;
        }
        let sum: f64 = near.iter().map(|(_, k)| k.abs()).sum();
        if cloth.pins[i] == 1. {
            0.
        } else {
            sum * f64::from(cloth.inverse_mass[i])
        }
    };
    (0..n).map(row).collect()
}

impl Bending {
    pub fn new(core: &Core, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let count = cloth.hinges.len();
        let links: Vec<Link> = cloth
            .couplings
            .iter()
            .map(|c| Link {
                fold: c.hinges[1],
                torque: c.torque,
            })
            .collect();
        let mut rows = vec![[0u32; 2]; count];
        for c in &cloth.couplings {
            rows[c.hinges[0] as usize][1] += 1;
        }
        let mut first = 0;
        for row in &mut rows {
            row[0] = first;
            first += row[1];
        }
        let mut starts = vec![0u32; core.vertices + 1];
        for &i in cloth.hinges.iter().flat_map(|h| &h.ids) {
            starts[i as usize + 1] += 1;
        }
        for i in 0..core.vertices {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut roles = vec![0u32; 4 * count];
        for (h, id) in cloth.hinges.iter().zip(0u32..) {
            for (&i, role) in h.ids.iter().zip(0..) {
                roles[next[i as usize] as usize] = id << 2 | role;
                next[i as usize] += 1;
            }
        }
        let (slopes, areas): (Vec<_>, Vec<_>) =
            cloth.hinges.iter().map(|h| slopes(cloth, h)).unzip();
        let rates = rates(cloth, &slopes, &rows, &roles, &starts);

        let mut folds: Vec<Fold> = Vec::with_capacity(count);
        let mut speeds = Vec::with_capacity(count);
        for (id, h) in cloth.hinges.iter().enumerate() {
            let fabric = |pick: &dyn Fn(&super::Material) -> f32| {
                let of =
                    |t: u32| pick(&cloth.materials[cloth.triangle_material[t as usize] as usize]);
                0.5 * (of(h.triangles[0]) + of(h.triangles[1]))
            };
            let limit = fabric(&|m| m.crease_angle) * h.width / CREASE_SPAN;
            let elastic = h.ids.iter().fold(0f64, |r, &i| r.max(rates[i as usize]));
            let mobility: f64 = h
                .ids
                .iter()
                .zip(&slopes[id])
                .filter(|(i, _)| cloth.pins[**i as usize] < 1.)
                .map(|(&i, g)| f64::from(cloth.inverse_mass[i as usize]) * g * g)
                .sum();
            let damping = fabric(&|m| m.damping[1]);
            folds.push(Fold {
                ids: h.ids,
                bound: if mobility > 0. {
                    (elastic / mobility) as f32
                } else {
                    0.
                },
                rigidity: h.rigidity,
                hardening: fabric(&|m| m.bend_hardening) / (h.width * h.width),
                damping,
                crease: if h.pressed {
                    f32::MAX
                } else {
                    limit.min(f32::MAX)
                },
                rate: fabric(&|m| m.crease_rate),
                links: rows[id],
            });
            speeds.push(Speed {
                elastic,
                damped: elastic * f64::from(damping),
                area: areas[id],
            });
        }
        let stiff = speeds.iter().any(|s| s.elastic > 0.);
        let states: Vec<V> = cloth.hinges.iter().map(|h| [h.angle, 0., 0., 0.]).collect();
        let mut access = vec![Access::Read; 8];
        access[0] = Access::Uniform;
        for writes in [1, 2, 3] {
            access[writes] = Access::Write;
        }
        let layout = gpu::layout(ctx, "cloth bending", &access, true);
        let module = gpu::shader(ctx, "cloth bending", include_str!("bend.wgsl"));
        let kernel = |entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout));
        let states = gpu::upload(ctx, "cloth fold angles", &states)?;
        Ok(Self {
            turn: kernel("turn"),
            bend: kernel("bend"),
            buffers: vec![
                states.clone(),
                gpu::storage::<[V; 2]>(ctx, "cloth bending moves", core.vertices, Usage::empty())?,
                gpu::storage::<[V; 4]>(ctx, "cloth fold turns", count, Usage::empty())?,
                gpu::upload(ctx, "cloth folds", &folds)?,
                gpu::upload(ctx, "cloth fold links", &links)?,
                gpu::upload(ctx, "cloth folds of a vertex", &roles)?,
                gpu::upload(ctx, "cloth first folds", &starts)?,
            ],
            layout,
            states,
            triangles: cloth.hinges.iter().map(|h| h.triangles).collect(),
            speeds,
            dt: 0.,
            count: 0,
            stride: size_of::<Pass>()
                .next_multiple_of(ctx.device.limits().min_uniform_buffer_offset_alignment as usize),
            bind: None,
            folds: if stiff { count } else { 0 },
        })
    }

    fn plan(&mut self, core: &Core, dt: f32) {
        let ctx = &core.ctx;
        let step = f64::from(dt);
        self.count = passes(&self.speeds, step);
        let (passes, reach) = chebyshev(self.count);
        let mut bytes = vec![0u8; self.stride * self.count];
        for (k, (slot, [carry, scale])) in
            bytes.chunks_exact_mut(self.stride).zip(passes).enumerate()
        {
            let last = k + 1 == self.count;
            let pass = Pass {
                carry: carry as f32,
                step: (scale * step * step) as f32,
                room: (reach / (step * step)) as f32,
                flags: (k % 2) as u32 | u32::from(k == 0) << 1 | u32::from(last) << 2,
            };
            slot[..size_of::<Pass>()].copy_from_slice(bytemuck::bytes_of(&pass));
        }
        let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth bending passes"),
            size: bytes.len() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&uniform, 0, &bytes);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniform,
                offset: 0,
                size: wgpu::BufferSize::new(size_of::<Pass>() as u64),
            }),
        }];
        entries.extend(
            (1..)
                .zip(&self.buffers)
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding,
                    resource: b.as_entire_binding(),
                }),
        );
        self.bind = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloth bending"),
            layout: &self.layout,
            entries: &entries,
        }));
        self.dt = dt;
    }
}

impl Stage for Bending {
    fn begin_frame(&mut self, core: &Core, _: &Frame, dt: f32, _: f32) -> Result<()> {
        if self.folds > 0 && self.dt != dt {
            self.plan(core, dt);
        }
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        let Some(bind) = &self.bind else { return };
        for k in 0..self.count {
            pass.set_bind_group(1, bind, &[(k * self.stride) as u32]);
            pass.set_pipeline(&self.turn);
            core.dispatch(pass, self.folds, 64);
            pass.set_pipeline(&self.bend);
            core.dispatch(pass, core.vertices, 64);
        }
    }

    fn state(&self) -> Vec<&Buffer> {
        vec![&self.states]
    }

    /// Folds are known by their two triangles. Those across the new seams start at rest.
    fn resume(&mut self, core: &Core, before: &dyn Stage) -> Result<()> {
        let before: &dyn Any = before;
        let before = before.downcast_ref::<Self>().ok_or("the folds were lost")?;
        let known: HashMap<[u32; 2], usize> = (0..)
            .zip(&before.triangles)
            .map(|(i, &pair)| (pair, i))
            .collect();
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        let from: Vec<Option<usize>> = self
            .triangles
            .iter()
            .map(|pair| known.get(pair).copied())
            .collect();
        let mut to = 0;
        for run in from.chunk_by(|a, b| a.map(|a| a + 1) == *b) {
            if let Some(first) = run[0] {
                let bytes = |folds: usize| (folds * size_of::<V>()) as u64;
                let (first, len) = (bytes(first), bytes(run.len()));
                encoder.copy_buffer_to_buffer(&before.states, first, &self.states, bytes(to), len);
            }
            to += run.len();
        }
        core.ctx.queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Config, Garment, Rest, RestFold, Simulation};
    use super::*;
    use glam::{DVec3, Vec3};
    use std::f64::consts::{PI, TAU};

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    fn floating(fps: f32, substeps: u32) -> Config {
        Config {
            fps,
            gravity: [0.; 3],
            substeps: Some(substeps),
            ..Default::default()
        }
    }

    fn bending_only(config: Config, g: &Garment) -> Simulation {
        let mut sim = Simulation::new(config, std::slice::from_ref(g), &[]).unwrap();
        sim.keep::<Bending>();
        sim
    }

    fn random(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    /// Pairs of triangles far from each other, each in its own pose, all with
    /// the same flat pattern.
    fn pairs(
        poses: &[[DVec3; 4]],
        pattern: [[f32; 2]; 4],
        fabric: super::super::Material,
    ) -> Garment {
        let mut points = vec![];
        let mut faces = vec![];
        let mut corners = vec![];
        for pose in poses {
            let i = points.len() as u32;
            points.extend(pose.map(|p| p.as_vec3().to_array()));
            faces.extend([[i, i + 1, i + 2], [i + 1, i, i + 3]]);
            let [a, b, c, d] = pattern;
            corners.extend([[a, b, c], [b, a, d]]);
        }
        let mut g = Garment::new("pairs", points, faces, fabric);
        g.rest = Rest::Pattern { corners };
        g.folds = RestFold::Flat;
        g
    }

    fn angle([a, b, c, d]: [DVec3; 4]) -> f64 {
        let e = b - a;
        let (l, r) = (e.cross(c - a), (d - a).cross(e));
        e.normalize().dot(l.cross(r)).atan2(l.dot(r))
    }

    /// Torque per radian of a fold that has no neighbours.
    fn alone(cloth: &Assembly, k: usize) -> f64 {
        f64::from(cloth.couplings[k].torque)
    }

    const PATTERN: [[f32; 2]; 4] = [[0., 0.], [0.005, 0.], [0.001, 0.004], [0.004, -0.006]];

    /// The pattern, folded by `angle` and away from the axes.
    fn folded(angle: f64) -> [DVec3; 4] {
        let [a, b, c, d] = PATTERN.map(|p| DVec3::new(p[0].into(), p[1].into(), 0.));
        let (s, co) = angle.sin_cos();
        let d = DVec3::new(d.x, d.y * co, d.y * s);
        let turn = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -1.1, 2.);
        [a, b, c, d].map(|p| turn * p)
    }

    #[test]
    fn torques_are_the_slope_of_the_bending_energy() {
        if !gpu() {
            return;
        }
        let wanted: Vec<f64> = (-31..=31)
            .filter(|k| *k != 0)
            .map(|k| f64::from(k) * 0.1)
            .collect();
        let poses: Vec<_> = wanted.iter().map(|a| folded(*a)).collect();
        let mut fabric = cotton();
        fabric.damping[1] = 0.;
        let g = pairs(&poses, PATTERN, fabric);
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let sim = {
            // Short enough that the step is the force.
            let mut sim = bending_only(floating(3e4, 1), &g);
            sim.advance(&Frame::default()).unwrap();
            sim
        };
        let v = sim.velocity().unwrap();
        for (k, pose) in poses.iter().enumerate() {
            let sign = angle(*pose);
            assert!((sign - wanted[k]).abs() < 1e-6, "{sign} {}", wanted[k]);
            let rigidity = alone(&cloth, k);
            let energy = |p: [DVec3; 4]| 0.5 * rigidity * angle(p).powi(2);
            let force = |i: usize| {
                DVec3::from_array([DVec3::X, DVec3::Y, DVec3::Z].map(|axis| {
                    let mut p = *pose;
                    p[i] += axis * 1e-8;
                    let up = energy(p);
                    p[i] -= axis * 2e-8;
                    (energy(p) - up) / 2e-8
                }))
            };
            let forces = [0, 1, 2, 3].map(force);
            let size = forces.iter().map(|f| f.length()).fold(0., f64::max);
            for (i, want) in forces.iter().enumerate() {
                let w = f64::from(cloth.inverse_mass[4 * k + i]);
                let [x, y, z, _] = v[4 * k + i].map(f64::from);
                let got = DVec3::new(x, y, z) * 3e4 / w;
                assert!(
                    (got - *want).length() < 0.01 * size,
                    "{}: {got} {want}",
                    wanted[k]
                );
            }
        }
    }

    #[test]
    fn a_fold_pushed_past_half_a_turn_opens_the_way_it_closed() {
        if !gpu() {
            return;
        }
        let poses = [folded(3.), folded(-3.)];
        let mut fabric = cotton();
        fabric.damping[1] = 0.;
        fabric.bend = [1e-7; 3];
        let g = pairs(&poses, PATTERN, fabric);
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = bending_only(floating(4000., 1), &g);
        // Swing the second triangle through the first.
        let mut v = vec![[0f32; 4]; 8];
        for (k, pose) in poses.iter().enumerate() {
            let [a, b, c, d] = *pose;
            let axis = (b - a).normalize() * [1., -1.][k];
            for (p, spin, i) in [(c, -100., 2), (d, 100., 3)] {
                let u = axis.cross(p - a) * spin;
                v[4 * k + i] = u.extend(0.).as_vec4().to_array();
            }
        }
        sim.set_velocity(&v);
        let mut last = [3., -3.];
        let (mut most, mut least) = (0f64, last);
        let kinetic = |sim: &Simulation| -> f64 {
            let v = sim.velocity().unwrap();
            let each = v.iter().zip(&cloth.inverse_mass);
            each.map(|(v, w)| 0.5 * f64::from(Vec3::new(v[0], v[1], v[2]).length_squared() / w))
                .sum()
        };
        let stored = |last: &[f64; 2]| -> f64 {
            let each = last.iter().zip(0..);
            each.map(|(a, k)| 0.5 * alone(&cloth, k) * a * a).sum()
        };
        let start = kinetic(&sim) + stored(&last);
        for _ in 0..400 {
            let points = sim.advance(&Frame::default()).unwrap();
            for (k, last) in last.iter_mut().enumerate() {
                let p = [0, 1, 2, 3].map(|i| Vec3::from(points[4 * k + i]).as_dvec3());
                let a = angle(p);
                *last = a + TAU * ((*last - a) / TAU).round();
                most = most.max(last.abs());
                if last.abs() < least[k].abs() {
                    least[k] = *last;
                }
            }
            let now = kinetic(&sim) + stored(&last);
            assert!(now < 1.02 * start, "{now} {start}");
        }
        assert!(most > PI, "never crossed: {most}");
        assert!(least[0] < 1. && least[1] > -1., "{least:?}");
    }

    #[test]
    fn triangles_without_area_do_not_fly_apart() {
        if !gpu() {
            return;
        }
        let poses: Vec<_> = [0., 1e-9, 1e-7, 1e-6, 1e-5, 1e-4]
            .iter()
            .flat_map(|height| {
                let mut one = folded(2.);
                // The third corner sinks into the edge.
                let foot = one[0] + (one[1] - one[0]) * 0.3;
                one[2] = foot + (one[2] - foot).normalize() * *height;
                let mut two = folded(-1.);
                two[3] = two[0].lerp(two[1], 0.6) + (two[3] - two[0]).normalize() * *height;
                [one, two]
            })
            .collect();
        let mut fabric = cotton();
        fabric.bend = [1e-3; 3];
        let g = pairs(&poses, PATTERN, fabric);
        let mut sim = bending_only(floating(1000., 1), &g);
        let points = sim.advance(&Frame::default()).unwrap();
        for (i, (p, q)) in points.iter().zip(&g.positions).enumerate() {
            let moved = Vec3::from(*p).distance(Vec3::from(*q));
            assert!(moved < 0.007, "{i}: {moved}");
        }
    }

    /// Flat pattern in a crumpled start.
    fn crumpled(n: usize, size: f32, amount: f32) -> Garment {
        let (flat, faces) = sheet(n, n, [size, size], 0.);
        let mut g = Garment::new("sheet", flat.clone(), faces, cotton());
        g.rest = Rest::Shape {
            positions: flat,
            warp: [0., 1., 0.],
        };
        g.folds = RestFold::Flat;
        let mut seed = 9;
        for v in g.positions.iter_mut().flatten() {
            *v += amount * random(&mut seed);
        }
        g
    }

    #[test]
    fn folds_never_move_or_spin_the_whole() {
        if !gpu() {
            return;
        }
        let g = crumpled(16, 0.2, 0.004);
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = bending_only(floating(24., 40), &g);
        for _ in 0..6 {
            let points = sim.advance(&Frame::default()).unwrap();
            let v = sim.velocity().unwrap();
            let (mut linear, mut angular) = (DVec3::ZERO, DVec3::ZERO);
            let (mut all, mut spin) = (0., 0.);
            for ((p, v), w) in points.iter().zip(v).zip(&cloth.inverse_mass) {
                let p = Vec3::from(*p).as_dvec3();
                let push = Vec3::new(v[0], v[1], v[2]).as_dvec3() / f64::from(*w);
                linear += push;
                angular += p.cross(push);
                all += push.length();
                spin += p.length() * push.length();
            }
            assert!(linear.length() < 1e-3 * all, "{linear} of {all}");
            assert!(angular.length() < 1e-3 * spin, "{angular} of {spin}");
        }
    }

    #[test]
    fn stiff_cloth_on_a_fine_mesh_calms_down() {
        if !gpu() {
            return;
        }
        // Thick leather with 2 mm edges, hundreds of times past what one explicit
        // step could take, and crumpled by half an edge.
        let mut g = crumpled(32, 0.064, 0.001);
        g.materials[0] = super::super::Material::leather();
        let mut sim = Simulation::new(floating(24., 40), std::slice::from_ref(&g), &[]).unwrap();
        for _ in 0..4 {
            sim.advance(&Frame::default()).unwrap();
        }
        let v = sim.velocity().unwrap();
        let speed = v
            .iter()
            .map(|v| Vec3::new(v[0], v[1], v[2]).length_squared());
        let speed = (speed.sum::<f32>() / v.len() as f32).sqrt();
        assert!(speed < 0.005, "{speed}");
    }
    #[test]
    fn passes_follow_every_decay_rate_within_reach() {
        for count in [2, 4, 8, 20] {
            let (passes, reach) = chebyshev(count);
            let decay = |z: f64| {
                let (mut last, mut now) = (1., 1.);
                for [carry, step] in &passes {
                    let next = now + carry * (now - last) - step * z * now;
                    (last, now) = (now, next);
                }
                now
            };
            assert!((decay(1e-6) - (1. - 1e-6)).abs() < 1e-10);
            assert!(reach > 0.9 * (count * count) as f64, "{count}: {reach}");
            for k in 0..=1000 {
                let z = reach * f64::from(k) / 1000.;
                assert!(
                    (-0.2501..=1.).contains(&decay(z)),
                    "{count} {z}: {}",
                    decay(z)
                );
            }
        }
    }

    #[test]
    fn the_bound_on_the_fastest_fold_is_safe_and_close() {
        if !gpu() {
            return;
        }
        for amount in [0., 0.004] {
            let mut g = crumpled(12, 0.12, 0.);
            let mut seed = 5;
            for v in g.positions.iter_mut().flat_map(|p| &mut p[..2]) {
                *v += amount * random(&mut seed);
            }
            g.rest = Rest::Shape {
                positions: g.positions.clone(),
                warp: [0., 1., 0.],
            };
            let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
            let sim = bending_only(floating(24., 40), &g);
            let speeds = Bending::new(sim.core(), &cloth).unwrap().speeds;
            let bound = speeds.iter().map(|s| s.elastic).fold(0., f64::max);
            let slopes: Vec<[f64; 4]> = cloth
                .hinges
                .iter()
                .map(|h| {
                    let p = h
                        .ids
                        .map(|i| Vec3::from(g.positions[i as usize]).as_dvec3());
                    [0, 1, 2, 3].map(|i| {
                        let mut q = p;
                        q[i].z += 1e-7;
                        angle(q) / 1e-7
                    })
                })
                .collect();
            // Power iteration on torque times mobility.
            let mut turns: Vec<f64> = slopes.iter().map(|_| random(&mut seed).into()).collect();
            let mut fastest = 0.;
            for _ in 0..500 {
                let mut torques = vec![0f64; turns.len()];
                for c in &cloth.couplings {
                    torques[c.hinges[0] as usize] +=
                        f64::from(c.torque) * turns[c.hinges[1] as usize];
                }
                let mut z = vec![0f64; g.positions.len()];
                for ((h, slope), torque) in cloth.hinges.iter().zip(&slopes).zip(&torques) {
                    for (&i, s) in h.ids.iter().zip(slope) {
                        z[i as usize] += s * torque * f64::from(cloth.inverse_mass[i as usize]);
                    }
                }
                let each = cloth.hinges.iter().zip(&slopes);
                turns = each
                    .map(|(h, slope)| {
                        h.ids
                            .iter()
                            .zip(slope)
                            .map(|(&i, s)| s * z[i as usize])
                            .sum()
                    })
                    .collect();
                fastest = turns.iter().map(|t| t * t).sum::<f64>().sqrt();
                turns.iter_mut().for_each(|t| *t /= fastest);
            }
            assert!(bound > fastest && bound < 2. * fastest, "{bound} {fastest}");
        }
    }
}
