//! Air: pressure, friction and lift of every triangle against the wind.
use super::assembly::Assembly;
use super::bvh::{self, Bvh, Motion};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::sim::{Core, Stage, Tick, V};
use super::{Body, Config, Frame, Wind};
use crate::{Face, Point, Result};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use std::any::Any;
use wgpu::{Buffer, BufferUsages as Usage};

/// Eddies of half the size each, down to an eighth of the largest.
const OCTAVES: usize = 4;
/// Longest time between gusts, s. The wind spectrum near the ground has most of
/// what cloth can follow between one and four seconds.
const GUST: f64 = 4.;
/// Length of the wake behind a surface, m: a few widths of a torso or a sleeve.
const WAKE: f32 = 1.;
/// Radius of cloth that shares one look upwind, m. Wakes are not finer than that.
const PATCH: f32 = 0.015;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Octave {
    /// Whole and remaining cells that the wind has carried the eddies.
    cell: [i32; 3],
    /// Cells per metre.
    scale: f32,
    part: [f32; 3],
    /// Speed of these eddies, m/s in each direction.
    speed: f32,
    turn: f32,
    turn_rate: f32,
    pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    /// Mean velocity and its length.
    wind: V,
    density: f32,
    damping: f32,
    /// Length of the frame, s.
    seconds: f32,
    seed: u32,
    gust: f32,
    gust_part: f32,
    gust_cell: i32,
    /// Gust cells per second.
    gust_rate: f32,
    octaves: [Octave; OCTAVES],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Surface {
    ids: Face,
    drag: f32,
    skin_drag: f32,
    lift: f32,
    patch: u32,
}

/// How far the wind has come. In double precision, so that hours of wind stay smooth.
#[derive(Clone, Copy)]
struct Travel {
    /// In sizes of the largest eddy.
    way: DVec3,
    gust: f64,
    turn: [f64; OCTAVES],
}

/// Search for what stands upwind. Once per frame is enough: wakes are slow.
struct Lee {
    hide: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    cloth: Bvh,
    body: Bvh,
}

/// What the lee is built from, once there is wind.
struct Scene {
    triangles: Vec<Face>,
    rest: Vec<Point>,
    body_faces: Vec<Face>,
    body: Vec<V>,
    surface: Buffer,
    body_points: Buffer,
    body_speeds: Buffer,
}

pub(crate) struct Air {
    press: wgpu::ComputePipeline,
    push: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    params: Buffer,
    wind: Wind,
    density: f32,
    damping: f32,
    fps: f32,
    travel: Travel,
    scene: Scene,
    lee: Option<Lee>,
    patches: Patches,
    /// Air that each patch finds instead of the wind, at both ends of the frame.
    shelter: Buffer,
    #[cfg(test)]
    panels: Buffer,
}

/// Triangles around every vertex: where its list starts, then the lists.
pub(crate) fn around(faces: &[Face], vertices: usize) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0u32; vertices + 1];
    for &i in faces.iter().flatten() {
        start[i as usize + 1] += 1;
    }
    for i in 0..vertices {
        start[i + 1] += start[i];
    }
    let mut next = start.clone();
    let mut list = vec![0; 3 * faces.len()];
    for (t, face) in (0..).zip(faces) {
        for &i in face {
            list[next[i as usize] as usize] = t;
            next[i as usize] += 1;
        }
    }
    (start, list)
}

/// Compact pieces of the surface.
struct Patches {
    /// Triangle in the middle of each patch.
    middle: Vec<u32>,
    patch_of: Vec<u32>,
}

impl Patches {
    fn new(cloth: &Assembly, start: &[u32], list: &[u32]) -> Self {
        let center = |t: u32| {
            let corners = cloth.triangles[t as usize].map(|i| cloth.positions[i as usize]);
            corners.into_iter().map(Vec3::from).sum::<Vec3>() / 3.
        };
        let mut patch_of = vec![u32::MAX; cloth.triangles.len()];
        let mut middle = vec![];
        let mut open = vec![];
        for first in 0..cloth.triangles.len() as u32 {
            if patch_of[first as usize] != u32::MAX {
                continue;
            }
            let patch = middle.len() as u32;
            let from = center(first);
            middle.push(first);
            patch_of[first as usize] = patch;
            open.push(first);
            while let Some(t) = open.pop() {
                for i in cloth.triangles[t as usize].map(|i| i as usize) {
                    for &next in &list[start[i] as usize..start[i + 1] as usize] {
                        let own = &mut patch_of[next as usize];
                        if *own == u32::MAX && center(next).distance(from) < PATCH {
                            *own = patch;
                            open.push(next);
                        }
                    }
                }
            }
        }
        Self { middle, patch_of }
    }
}

impl Air {
    pub fn new(core: &Core, config: &Config, cloth: &Assembly, bodies: &[Body]) -> Result<Self> {
        let ctx = &core.ctx;
        let layout = gpu::layout(
            ctx,
            "cloth air",
            &[
                Access::Uniform,
                Access::Read,
                Access::Read,
                Access::Read,
                Access::Write,
                Access::Read,
            ],
            false,
        );
        let (start, list) = around(&cloth.triangles, core.vertices);
        let patches = Patches::new(cloth, &start, &list);
        let fabrics = cloth.triangle_material.iter().zip(&patches.patch_of);
        let surface: Vec<Surface> = cloth
            .triangles
            .iter()
            .zip(fabrics)
            .map(|(&ids, (&m, &patch))| {
                let m = &cloth.materials[m as usize];
                Surface {
                    ids,
                    drag: m.drag,
                    skin_drag: m.skin_drag,
                    lift: m.lift,
                    patch,
                }
            })
            .collect();
        let params = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth wind"),
            size: size_of::<Params>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let panels =
            gpu::storage::<[V; 3]>(ctx, "cloth air panels", core.triangles, Usage::empty())?;
        let shelter =
            gpu::storage::<[V; 2]>(ctx, "cloth lee", patches.middle.len(), Usage::empty())?;
        let mut body_faces = vec![];
        let mut body: Vec<V> = vec![];
        for b in bodies {
            let first = body.len() as u32;
            body_faces.extend(b.triangles.iter().map(|f| f.map(|i| first + i)));
            body.extend(b.positions.iter().map(|p| [p[0], p[1], p[2], 0.]));
        }
        let scene = Scene {
            triangles: cloth.triangles.clone(),
            rest: cloth.positions.clone(),
            surface: gpu::upload(ctx, "cloth air surface", &surface)?,
            body_points: gpu::upload(ctx, "cloth lee bodies", &body)?,
            body_speeds: gpu::storage::<V>(ctx, "cloth lee speeds", body.len(), Usage::empty())?,
            body_faces,
            body,
        };
        let buffers = [
            &params,
            &scene.surface,
            &gpu::upload(ctx, "cloth air start", &start)?,
            &gpu::upload(ctx, "cloth air list", &list)?,
            &panels,
            &shelter,
        ];
        let module = gpu::shader(ctx, "cloth air", include_str!("air.wgsl"));
        let kernel = |entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout));
        Ok(Self {
            press: kernel("press"),
            push: kernel("push"),
            bind: gpu::bind(ctx, &layout, &buffers),
            params,
            wind: config.wind,
            density: config.air_density,
            damping: config.damping,
            fps: config.fps,
            travel: Travel {
                way: DVec3::ZERO,
                gust: 0.,
                turn: [0.; OCTAVES],
            },
            scene,
            lee: None,
            patches,
            shelter,
            #[cfg(test)]
            panels,
        })
    }

    fn find_lee(&self, core: &Core) -> Result<Lee> {
        let ctx = &core.ctx;
        let scene = &self.scene;
        let points: Vec<Point> = scene.body.iter().map(|p| [p[0], p[1], p[2]]).collect();
        let still = Motion::Cloth { substeps: 0. };
        let cloth = Bvh::new(core, "cloth lee", &scene.triangles, &scene.rest, still, 0.)?;
        let pose = Motion::Frame {
            start: &scene.body_points,
            end: &scene.body_points,
            substeps: 0.,
        };
        let body = Bvh::new(core, "body lee", &scene.body_faces, &points, pose, 0.)?;
        let access = [
            Access::Uniform,
            Access::Read,
            Access::Write,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Uniform,
        ];
        let layout = gpu::layout(ctx, "cloth lee", &access, false);
        let source = format!(
            "const WAKE: f32 = {WAKE:?};\n{}{}",
            bvh::WGSL,
            include_str!("lee.wgsl")
        );
        let module = gpu::shader(ctx, "cloth lee", &source);
        let counts = gpu::uniform(
            ctx,
            "cloth lee counts",
            &[self.patches.middle.len() as u32, 0, 0, 0],
        );
        let buffers = [
            &self.params,
            &scene.surface,
            &self.shelter,
            &cloth.nodes,
            &body.nodes,
            &gpu::upload(ctx, "cloth lee faces", &scene.body_faces)?,
            &scene.body_points,
            &scene.body_speeds,
            &gpu::upload(ctx, "cloth lee patches", &self.patches.middle)?,
            &counts,
        ];
        let hide = gpu::kernel(ctx, &module, "hide", &core.layout, Some(&layout));
        gpu::flush_pipeline_cache(ctx);
        Ok(Lee {
            hide,
            bind: gpu::bind(ctx, &layout, &buffers),
            cloth,
            body,
        })
    }
}

impl Stage for Air {
    fn begin_frame(&mut self, core: &Core, frame: &Frame, _: f32, _: f32) -> Result<()> {
        if let Some(wind) = frame.wind {
            wind.validate()?;
            self.wind = wind;
        }
        let wind = &self.wind;
        let velocity = Vec3::from(wind.velocity);
        let speed = velocity.length();
        let seconds = 1. / self.fps as f64;
        // Eddies of size l turn with l^(1/3), as in a turbulent wind.
        let share = |k: usize| 2f32.powf(-(k as f32) / 3.);
        let total = (0..OCTAVES).map(|k| share(k).powi(2)).sum::<f32>().sqrt();
        let octaves = std::array::from_fn(|k| {
            let finer = (1u32 << k) as f32;
            let scale = finer / wind.eddy;
            let eddy = wind.turbulence * speed * share(k) / total;
            let way = self.travel.way * finer as f64;
            let cell = way.floor();
            Octave {
                cell: cell.to_array().map(|c| c as i64 as i32),
                scale,
                part: (way - cell).as_vec3().to_array(),
                speed: eddy,
                turn: self.travel.turn[k] as f32,
                turn_rate: eddy * scale,
                pad: [0.; 2],
            }
        });
        let gust = self.travel.gust.floor();
        let params = Params {
            wind: velocity.extend(speed).to_array(),
            density: self.density,
            damping: self.damping,
            seconds: seconds as f32,
            seed: wind.seed,
            gust: wind.gust,
            gust_part: (self.travel.gust - gust) as f32,
            gust_cell: gust as i64 as i32,
            gust_rate: (1. / GUST) as f32,
            octaves,
        };
        let queue = &core.ctx.queue;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let mut speeds = vec![[0f32; 4]; self.scene.body.len()];
        for ((own, p), v) in self
            .scene
            .body
            .iter_mut()
            .zip(frame.bodies)
            .zip(&mut speeds)
        {
            for k in 0..3 {
                v[k] = (p[k] - own[k]) * self.fps;
                own[k] = p[k];
            }
        }
        if speed > 0. {
            if self.lee.is_none() {
                self.lee = Some(self.find_lee(core)?);
            }
            let body = bytemuck::cast_slice(&self.scene.body);
            queue.write_buffer(&self.scene.body_points, 0, body);
            queue.write_buffer(&self.scene.body_speeds, 0, bytemuck::cast_slice(&speeds));
        }
        self.travel.way += velocity.as_dvec3() * (seconds / wind.eddy as f64);
        self.travel.gust += seconds / GUST;
        for (turn, octave) in self.travel.turn.iter_mut().zip(&octaves) {
            *turn = (*turn + octave.turn_rate as f64 * seconds) % std::f64::consts::TAU;
        }
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick) {
        if self.density == 0. && self.damping == 0. {
            return;
        }
        let calm = self.wind.velocity == [0.; 3];
        if let (Some(lee), 0, false) = (&self.lee, tick.index, calm) {
            lee.cloth.encode(core, pass);
            lee.body.encode(core, pass);
            pass.set_bind_group(1, &lee.bind, &[]);
            pass.set_pipeline(&lee.hide);
            core.dispatch(pass, self.patches.middle.len(), 64);
        }
        pass.set_bind_group(1, &self.bind, &[]);
        pass.set_pipeline(&self.press);
        core.dispatch(pass, core.triangles, 64);
        pass.set_pipeline(&self.push);
        core.dispatch(pass, core.vertices, 64);
    }

    fn state(&self) -> Vec<&Buffer> {
        vec![&self.shelter]
    }

    fn resume(&mut self, core: &Core, before: &dyn Stage) -> Result<()> {
        let before: &dyn Any = before;
        let before = before.downcast_ref::<Self>().ok_or("the wind was lost")?;
        (self.wind, self.travel) = (before.wind, before.travel);
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        let size = size_of::<[V; 2]>() as u64;
        for (to, &t) in (0..).zip(&self.patches.middle) {
            let from = u64::from(before.patches.patch_of[t as usize]);
            encoder.copy_buffer_to_buffer(
                &before.shelter,
                from * size,
                &self.shelter,
                to * size,
                size,
            );
        }
        core.ctx.queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Garment, Material, Seam, Simulation};
    use super::*;
    use crate::Point;

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    fn chiffon() -> Material {
        Material {
            name: "chiffon".into(),
            kg_m2: 0.03,
            stretch: [800., 700.],
            shear: 15.,
            ..cotton()
        }
    }

    fn mean(values: &[V]) -> Vec3 {
        let sum = values.iter().fold(glam::DVec3::ZERO, |s, v| {
            s + Vec3::new(v[0], v[1], v[2]).as_dvec3()
        });
        (sum / values.len() as f64).as_vec3()
    }

    #[test]
    fn a_flat_sheet_falls_at_its_terminal_speed() {
        if !gpu() {
            return;
        }
        for (material, substeps) in [(cotton(), 40), (chiffon(), 40), (chiffon(), 5)] {
            let (points, faces) = sheet(6, 6, [0.3, 0.3], 0.);
            let limit = (2. * material.kg_m2 * 9.81 / (1.2 * material.drag)).sqrt();
            let g = Garment::new("sheet", points, faces, material);
            let config = Config {
                substeps: Some(substeps),
                ..Default::default()
            };
            let mut sim = Simulation::new(config, &[g], &[]).unwrap();
            for frame in 1..=48 {
                sim.advance(&Frame::default()).unwrap();
                let v = -mean(&sim.velocity().unwrap()).z;
                let exact = limit * (9.81 * frame as f32 / 24. / limit).tanh();
                let step = 9.81 / 24. / substeps as f32;
                assert!(
                    (v - exact).abs() < 0.01 * exact + step,
                    "{frame}: {v} {exact}"
                );
            }
            let v = -mean(&sim.velocity().unwrap()).z;
            assert!((v / limit - 1.).abs() < 5e-3, "{v} {limit}");
        }
    }

    /// Acceleration of a sheet at rest in a wind along X, tilted by `angle` out of it.
    fn blown(angle: f32, flip: bool, material: &Material, speed: f32) -> Vec3 {
        let (points, mut faces) = sheet(4, 4, [0.2, 0.2], 0.);
        let turn = glam::Quat::from_rotation_y(angle);
        let points: Vec<Point> = points
            .iter()
            .map(|p| (turn * Vec3::from(*p)).to_array())
            .collect();
        if flip {
            for f in &mut faces {
                f.swap(1, 2);
            }
        }
        let config = Config {
            fps: 1000.,
            substeps: Some(10),
            gravity: [0.; 3],
            wind: Wind {
                velocity: [speed, 0., 0.],
                ..Default::default()
            },
            ..Default::default()
        };
        let g = Garment::new("plate", points, faces, material.clone());
        let mut sim = Simulation::new(config, &[g], &[]).unwrap();
        sim.advance(&Frame::default()).unwrap();
        mean(&sim.velocity().unwrap()) * 1000.
    }

    #[test]
    fn a_plate_in_the_wind_feels_drag_friction_and_lift() {
        if !gpu() {
            return;
        }
        let m = cotton();
        let speed = 3.;
        let q = 0.5 * 1.2 * speed * speed / m.kg_m2;
        for degrees in [0f32, 20., 45., 90.] {
            let angle = degrees.to_radians();
            let (s, c) = angle.sin_cos();
            // The upper side turns towards +X with the angle, so it is pushed up there.
            let normal = Vec3::new(s, 0., c);
            let along = Vec3::new(c, 0., -s);
            let lift = Vec3::new(0., 0., 1.);
            let exact =
                q * (m.drag * s * s * normal + m.skin_drag * c * along + m.lift * s * c * lift);
            for flip in [false, true] {
                let a = blown(angle, flip, &m, speed);
                assert!(
                    (a - exact).length() < 0.02 * exact.length(),
                    "{degrees}: {a} {exact}"
                );
            }
        }
    }

    #[test]
    fn light_cloth_in_a_storm_is_never_faster_than_the_wind() {
        if !gpu() {
            return;
        }
        for substeps in [1, 4, 40] {
            let (points, faces) = sheet(12, 12, [0.3, 0.3], 0.);
            let n = points.len();
            // Upright, facing the wind at an angle.
            let turn = glam::Quat::from_rotation_z(0.3) * glam::Quat::from_rotation_y(1.3);
            let points: Vec<Point> = points
                .iter()
                .map(|p| (turn * Vec3::from(*p)).to_array())
                .collect();
            let config = Config {
                substeps: Some(substeps),
                gravity: [0.; 3],
                wind: Wind {
                    velocity: [20., 0., 0.],
                    ..Default::default()
                },
                ..Default::default()
            };
            let g = Garment::new("scarf", points, faces, chiffon());
            let mut sim = Simulation::new(config, &[g], &[]).unwrap();
            let mut last = 20.;
            for _ in 0..24 {
                sim.advance(&Frame::default()).unwrap();
                let v = sim.velocity().unwrap();
                let relative = v
                    .iter()
                    .map(|v| (20. - v[0]).powi(2) + v[1].powi(2) + v[2].powi(2))
                    .sum::<f32>();
                let relative = (relative / n as f32).sqrt();
                assert!(relative <= 20., "{substeps}: {relative}");
                last = relative;
            }
            assert!(last < 3., "{substeps}: {last}");
        }
    }

    /// The wind that small triangles at `points` have felt last.
    fn felt(sim: &Simulation) -> Vec<Vec3> {
        let air: &dyn Any = &*sim.forces()[0];
        let air = air.downcast_ref::<Air>().unwrap();
        let ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let count = air.panels.size() as usize / 48;
        let panels: Vec<[V; 3]> = ctx.read_buffer_typed(&air.panels, count).unwrap();
        panels
            .iter()
            .map(|p| Vec3::new(p[2][0], p[2][1], p[2][2]))
            .collect()
    }

    /// Held triangles too small to matter, centred on `points`.
    fn vanes(points: &[Vec3]) -> Garment {
        let corners = [[1., 0., 0.], [-0.5, 0.75, 0.], [-0.5, -0.75, 0.]];
        let at = |p: &Vec3| corners.map(|c| (*p + Vec3::from(c) * 1e-3).to_array());
        let faces = (0..points.len() as u32).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]);
        let mut g = Garment::new(
            "vanes",
            points.iter().flat_map(at).collect(),
            faces.collect(),
            cotton(),
        );
        g.pins = vec![1.; 3 * points.len()];
        g
    }

    #[test]
    fn gusts_and_eddies_have_their_strength_and_keep_the_air_whole() {
        if !gpu() {
            return;
        }
        let grid = |n: usize, step: f32| -> Vec<Vec3> {
            (0..n * n * n)
                .map(|i| Vec3::new((i % n) as f32, (i / n % n) as f32, (i / n / n) as f32) * step)
                .collect()
        };
        let windy = |gust, turbulence| Config {
            substeps: Some(2),
            wind: Wind {
                velocity: [4., 3., 0.],
                gust,
                turbulence,
                eddy: 0.5,
                seed: 7,
            },
            ..Default::default()
        };
        let base = Vec3::new(4., 3., 0.);

        // Far apart points are independent samples.
        let mut sim = Simulation::new(windy(0., 0.2), &[vanes(&grid(24, 1.37))], &[]).unwrap();
        for _ in 0..3 {
            sim.advance(&Frame::default()).unwrap();
        }
        let w = felt(&sim);
        let off = w.iter().fold(Vec3::ZERO, |s, w| s + *w - base) / w.len() as f32;
        let rms =
            (w.iter().fold(Vec3::ZERO, |s, w| s + (*w - base).powf(2.)) / w.len() as f32).powf(0.5);
        assert!(off.length() < 0.05, "{off}");
        assert!((rms - Vec3::ONE).abs().max_element() < 0.05, "{rms}");

        // Divergence by central differences against the size of the gradient.
        let step = 0.004;
        let around: Vec<Vec3> = grid(8, 0.31)
            .iter()
            .flat_map(|p| [Vec3::X, Vec3::Y, Vec3::Z].map(|a| [*p + a * step, *p - a * step]))
            .flatten()
            .collect();
        let mut sim = Simulation::new(windy(0., 0.2), &[vanes(&around)], &[]).unwrap();
        sim.advance(&Frame::default()).unwrap();
        let (mut leak, mut slope) = (0., 0.);
        for w in felt(&sim).chunks(6) {
            let d = [0, 1, 2].map(|a| (w[2 * a] - w[2 * a + 1]) / (2. * step));
            leak += (d[0].x + d[1].y + d[2].z).powi(2);
            slope += d.iter().map(|d| d.length_squared()).sum::<f32>();
        }
        assert!((leak / slope).sqrt() < 0.02, "{}", (leak / slope).sqrt());

        // A line along the wind sees an hour of gusts at once. What passes a
        // point now reaches the next one, a second away, a second later.
        let line: Vec<Vec3> = (0..4096).map(|k| base * k as f32).collect();
        let mut sim = Simulation::new(windy(0.3, 0.), &[vanes(&line)], &[]).unwrap();
        let mut frames = vec![];
        for _ in 0..=24 {
            sim.advance(&Frame::default()).unwrap();
            frames.push(felt(&sim).iter().map(|w| w.length()).collect::<Vec<_>>());
        }
        let n = line.len() as f32;
        let average = frames[0].iter().sum::<f32>() / n;
        let rms = (frames[0].iter().map(|s| (s - 5.).powi(2)).sum::<f32>() / n).sqrt();
        assert!((average - 5.).abs() < 0.1, "{average}");
        assert!((rms - 1.5).abs() < 0.1, "{rms}");
        for k in 1..line.len() {
            // Single precision at 20 km from the origin.
            let late = (frames[24][k] - frames[0][k - 1]).abs();
            assert!(late < 0.02, "{k}: {late}");
        }
        for pair in frames.windows(2) {
            for (a, b) in pair[0].iter().zip(&pair[1]) {
                assert!((a - b).abs() < 0.6, "{a} {b}");
            }
        }
    }

    #[test]
    fn the_wind_does_not_skip_when_a_seam_closes() {
        if !gpu() {
            return;
        }
        let config = Config {
            wind: Wind {
                velocity: [3., 1., 0.],
                gust: 0.3,
                turbulence: 0.3,
                ..Default::default()
            },
            ..Default::default()
        };
        let run = |sewn: bool| {
            let mut g = vanes(&[Vec3::ZERO, Vec3::new(1e-3, 0.3, 0.), Vec3::X, Vec3::X * 2.]);
            for pin in &mut g.pins[..6] {
                *pin = 0.;
            }
            if sewn {
                g.seams = vec![Seam {
                    pairs: vec![[0, 3]],
                    start_frame: 0,
                    frames: 6,
                }];
            }
            let mut sim = Simulation::new(config.clone(), &[g], &[]).unwrap();
            let mut all = vec![];
            for frame in 1..=12 {
                sim.advance(&Frame::default()).unwrap();
                // The cloth is rebuilt at the end of the frame that closes the seam.
                if frame != 6 {
                    all.push(felt(&sim)[2..].to_vec());
                }
            }
            assert!(sim.open_seams().is_empty());
            all
        };
        assert_eq!(run(true), run(false));
    }

    #[test]
    fn cloth_behind_cloth_or_a_body_is_in_the_lee() {
        if !gpu() {
            return;
        }
        let config = Config {
            gravity: [0.; 3],
            wind: Wind {
                velocity: [0., 5., 0.],
                ..Default::default()
            },
            ..Default::default()
        };
        // Upright plates one behind the other, the last one edge-on.
        let (flat, faces) = sheet(4, 4, [0.4, 0.4], 0.);
        let plate = |y: f32| flat.iter().map(move |p| [p[0], y, p[1]]);
        let edge = flat.iter().map(|p| [1., p[0], p[1]]);
        let points: Vec<Point> = plate(0.).chain(plate(0.1)).chain(edge).collect();
        let n = flat.len() as u32;
        let copies = (0..3).flat_map(|k| faces.iter().map(move |f| f.map(|i| i + k * n)));
        let mut g = Garment::new("plates", points, copies.collect(), cotton());
        g.pins = vec![1.; g.positions.len()];
        let wind = |bodies: &[Body]| {
            let mut sim =
                Simulation::new(config.clone(), std::slice::from_ref(&g), bodies).unwrap();
            for _ in 0..3 {
                sim.advance(&Frame::default()).unwrap();
            }
            let w = felt(&sim);
            [0, 1, 2].map(|k| mean_y(&w[32 * k..32 * (k + 1)]))
        };
        fn mean_y(w: &[Vec3]) -> f32 {
            w.iter().map(|w| w.y).sum::<f32>() / w.len() as f32
        }
        let hidden = |d: f32| 1. - (1. - d / WAKE).powi(2);
        let [front, back, side] = wind(&[]);
        assert!(
            (front - 5.).abs() < 1e-3 && (side - 5.).abs() < 1e-3,
            "{front} {side}"
        );
        assert!((back / 5. - hidden(0.1)).abs() < 1e-3, "{back}");
        let wall = Body {
            name: "wall".into(),
            positions: plate(-0.3).collect(),
            triangles: faces.clone(),
            friction: 1.,
            gap: 0.,
        };
        let [front, back, side] = wind(&[wall]);
        assert!((front / 5. - hidden(0.3)).abs() < 1e-3, "{front}");
        assert!(
            (back / 5. - hidden(0.1) * hidden(0.4)).abs() < 1e-3,
            "{back}"
        );
        assert!((side - 5.).abs() < 1e-3, "{side}");
    }

    #[test]
    fn damping_slows_a_sheet_in_empty_space() {
        if !gpu() {
            return;
        }
        let (points, faces) = sheet(4, 4, [0.2, 0.2], 0.);
        let g = Garment::new("sheet", points, faces, cotton());
        let config = Config {
            gravity: [0.; 3],
            air_density: 0.,
            damping: 2.,
            ..Default::default()
        };
        let mut sim = Simulation::new(config, &[g], &[]).unwrap();
        sim.set_velocity(&[[1., 0., 0., 0.]; 25]);
        for _ in 0..24 {
            sim.advance(&Frame::default()).unwrap();
        }
        let v = mean(&sim.velocity().unwrap());
        assert!((v.x - (-2f32).exp()).abs() < 2e-3, "{v}");
    }
}
