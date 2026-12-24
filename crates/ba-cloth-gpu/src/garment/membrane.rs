//! In-plane tension, compression and shear: the threads of the cloth.
use super::assembly::Assembly;
use super::coarse::{Flat, Tension, corners, gradients};
use super::gpu::{self, Access};
use super::patches::Patches;
use super::sim::{Core, Stage, Tick, V};
use super::{Frame, Material};
use crate::Result;
use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;
use wgpu::{Buffer, BufferUsages as Usage, ComputePass};

/// Triangles and vertices that fit in a patch.
const ROOM: usize = 192;
const ROOM_VERTICES: usize = 160;
/// Threads of a workgroup, and sweeps over a patch each time it is loaded.
const WIDTH: usize = 32;
const SWEEPS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Patch {
    vertices: u32,
    vertex_count: u32,
    rounds: u32,
    round_count: u32,
    triangles: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Triangle {
    /// Corners within the patch, 8 bits each.
    corners: u32,
    material: u32,
    /// Global id.
    id: u32,
    pad: u32,
    /// Shape gradients of the second and third corner, 1/m.
    gradients: V,
    /// `Tension::turns`.
    turns: [f32; 3],
    pad_turns: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Fabric {
    /// Inverse stiffness: warp, weft, coupling, shear, m/N.
    pub compliance: V,
    /// Largest warp and weft strain, damping time.
    limits: V,
}

impl From<&Material> for Fabric {
    fn from(m: &Material) -> Self {
        let [warp, weft] = m.stretch;
        let free = 1. / (1. - m.poisson * m.poisson);
        Self {
            compliance: [
                free / warp,
                free / weft,
                -free * m.poisson / (warp * weft).sqrt(),
                1. / m.shear,
            ],
            limits: [m.max_stretch[0], m.max_stretch[1], m.damping[0], 0.],
        }
    }
}

struct Color {
    patches: u32,
    bind: wgpu::BindGroup,
}

pub(crate) struct Membrane {
    spin: wgpu::ComputePipeline,
    spin_bind: wgpu::BindGroup,
    vertices: usize,
    pipeline: wgpu::ComputePipeline,
    colors: Vec<Color>,
    pub slopes: Vec<Slopes>,
}

/// Every place that keeps the shape gradients of the triangles, for seams that
/// ease one edge into another as they close.
pub(crate) struct Slopes {
    pub buffer: Buffer,
    /// Byte offset by triangle.
    pub at: Vec<u64>,
}

impl Membrane {
    pub fn new(core: &Core, cloth: &Assembly, tension: &Tension) -> Result<Self> {
        let ctx = &core.ctx;
        let source = [
            &format!("const ROOM = {ROOM}u;const ROOM_VERTICES = {ROOM_VERTICES}u;"),
            &format!("const WIDTH = {WIDTH}u;const SWEEPS = {SWEEPS}u;\n"),
            include_str!("strain.wgsl"),
            include_str!("membrane.wgsl"),
        ]
        .concat();
        let module = gpu::shader(ctx, "cloth membrane", &source);
        let layout = gpu::layout(
            ctx,
            "cloth membrane",
            &[
                &[Access::Uniform][..],
                &[Access::Read; 5],
                &[Access::Write],
                &[Access::Read],
                &[Access::Write],
            ]
            .concat(),
            false,
        );
        let flat = corners(cloth);
        let first = Patches::new(
            &cloth.positions,
            &cloth.triangles,
            ROOM,
            ROOM,
            ROOM_VERTICES,
        );
        let second = first.between(&cloth.positions, &cloth.triangles, ROOM, ROOM_VERTICES);
        let fabrics: Vec<Fabric> = cloth.materials.iter().map(Fabric::from).collect();
        let fabrics = gpu::upload(ctx, "cloth fabrics", &fabrics)?;
        let totals = &tension.pulls;
        // Ten vectors per triangle, as in the shader.
        let plans = gpu::storage::<[V; 10]>(ctx, "cloth plans", core.triangles, Usage::empty())?;
        let mut colors = vec![];
        let place = |stride: usize, offset: usize, k: usize| (k * stride + offset) as u64;
        let mut slopes = vec![Slopes {
            buffer: tension.fans[2].clone(),
            at: (0..core.triangles)
                .map(|t| place(size_of::<Flat>(), offset_of!(Flat, gradients), t))
                .collect(),
        }];
        for (again, mesh) in [first, second].iter().enumerate() {
            let patches: Vec<Patch> = mesh
                .patches
                .iter()
                .map(|p| Patch {
                    vertices: p.vertices.start,
                    vertex_count: p.vertices.len() as u32,
                    rounds: p.rounds.start,
                    round_count: p.rounds.len() as u32,
                    triangles: p.triangles.start,
                })
                .collect();
            let triangles: Vec<Triangle> = mesh
                .triangles
                .iter()
                .zip(&mesh.corners)
                .map(|(&t, [i, j, k])| Triangle {
                    corners: i | j << 8 | k << 16,
                    material: cloth.triangle_material[t as usize],
                    id: t,
                    pad: 0,
                    gradients: gradients(&flat[t as usize]),
                    turns: tension.turns[t as usize],
                    pad_turns: 0.,
                })
                .collect();
            let patches = gpu::upload(ctx, "cloth patches", &patches)?;
            let ids = gpu::upload(ctx, "cloth patch vertices", &mesh.vertices)?;
            let rounds = gpu::upload(ctx, "cloth patch rounds", &mesh.rounds)?;
            let mut at = vec![0; core.triangles];
            for (k, t) in triangles.iter().enumerate() {
                at[t.id as usize] =
                    place(size_of::<Triangle>(), offset_of!(Triangle, gradients), k);
            }
            let triangles = gpu::upload(ctx, "cloth triangles", &triangles)?;
            slopes.push(Slopes {
                buffer: triangles.clone(),
                at,
            });
            colors.extend(mesh.colors.iter().map(|range| {
                let first = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cloth color"),
                    size: 16,
                    usage: Usage::UNIFORM | Usage::COPY_DST,
                    mapped_at_creation: false,
                });
                let start = [range.start, again as u32, 0, 0];
                ctx.queue
                    .write_buffer(&first, 0, bytemuck::cast_slice(&start));
                Color {
                    patches: range.len() as u32,
                    bind: gpu::bind(
                        ctx,
                        &layout,
                        &[
                            &first,
                            &patches,
                            &ids,
                            &rounds,
                            &triangles,
                            &fabrics,
                            totals,
                            &tension.loads,
                            &plans,
                        ],
                    ),
                }
            }));
        }
        let spin = gpu::layout(ctx, "cloth spin", &[Access::Read; 4], false);
        let [starts, fans, flats] = &tension.fans;
        Ok(Self {
            spin_bind: gpu::bind(ctx, &spin, &[starts, fans, flats, totals]),
            spin: gpu::kernel(ctx, &module, "spin", &core.layout, Some(&spin)),
            vertices: core.vertices,
            pipeline: gpu::kernel(ctx, &module, "solve", &core.layout, Some(&layout)),
            colors,
            slopes,
        })
    }
}

impl Stage for Membrane {
    fn begin_frame(&mut self, _: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        pass.set_pipeline(&self.pipeline);
        // The error a sweep leaves depends on its order. Another order in the next
        // substep would turn that error into speed, so the order never changes.
        for color in &self.colors {
            pass.set_bind_group(1, &color.bind, &[]);
            pass.dispatch_workgroups(color.patches, 1, 1);
        }
        pass.set_pipeline(&self.spin);
        pass.set_bind_group(1, &self.spin_bind, &[]);
        core.dispatch(pass, self.vertices, 64);
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Config, Frame, Garment, Simulation};
    use super::*;
    use crate::Point;
    use glam::{Mat2, Vec3};

    /// Warp and weft strain of every triangle.
    fn strains(cloth: &Assembly, points: &[Point]) -> Vec<[f32; 2]> {
        cloth
            .triangles
            .iter()
            .zip(&cloth.corners)
            .map(|(face, corners)| {
                let [a, b, c] = face.map(|i| Vec3::from(points[i as usize]));
                let inverse = Mat2::from_cols(corners[1] - corners[0], corners[2] - corners[0])
                    .inverse()
                    .transpose();
                let along = |x: f32, y: f32| ((b - a) * x + (c - a) * y).length() - 1.;
                [
                    along(inverse.x_axis.y, inverse.y_axis.y),
                    along(inverse.x_axis.x, inverse.y_axis.x),
                ]
            })
            .collect()
    }

    fn percentile(mut values: Vec<f32>, share: f32) -> f32 {
        values.sort_by(f32::total_cmp);
        values[((values.len() - 1) as f32 * share) as usize]
    }

    fn standing(n: usize, size: f32) -> Garment {
        let (mut points, faces) = sheet(n, n, [size, size], 0.);
        for p in &mut points {
            *p = [p[0], 0., p[1]];
        }
        Garment::new("sheet", points, faces, cotton())
    }

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    #[test]
    fn a_hanging_sheet_keeps_its_length() {
        if !gpu() {
            return;
        }
        let n = 24;
        let mut g = standing(n, 0.3);
        g.pins = vec![0.; g.positions.len()];
        for pin in &mut g.pins[n * (n + 1)..] {
            *pin = 1.;
        }
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = Simulation::new(Config::default(), &[g], &[]).unwrap();
        let mut points = vec![];
        for _ in 0..24 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        let worst = strains(&cloth, &points)
            .into_iter()
            .flatten()
            .map(f32::abs)
            .collect();
        let p99 = percentile(worst, 0.99);
        assert!(p99 < 0.002, "{p99}");
    }

    #[test]
    fn a_squeezed_sheet_folds_instead_of_shrinking() {
        if !gpu() {
            return;
        }
        let n = 24;
        let mut g = standing(n, 0.3);
        g.pins = vec![0.; g.positions.len()];
        for (i, p) in g.positions.iter_mut().enumerate() {
            let (col, row) = (i % (n + 1), i / (n + 1));
            p[1] = 1e-4 * ((i * 7919) % 101) as f32 / 101.;
            if row == n && (col == 0 || col == n) {
                g.pins[i] = 1.;
            }
        }
        let mut targets = g.positions.clone();
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = Simulation::new(Config::default(), &[g], &[]).unwrap();
        let mut points = vec![];
        for k in 0..48 {
            let half = 0.15 - 0.05 * ((k + 1) as f32 / 24.).min(1.);
            targets[n * (n + 1)][0] = -half;
            targets[n * (n + 1) + n][0] = half;
            points = sim
                .advance(&Frame {
                    targets: &targets,
                    ..Default::default()
                })
                .unwrap();
        }
        let all: Vec<f32> = strains(&cloth, &points).into_iter().flatten().collect();
        let (low, high) = (percentile(all.clone(), 0.01), percentile(all, 0.99));
        assert!(low > -0.02 && high < 0.02, "{low} {high}");
    }

    #[test]
    fn a_free_spinning_sheet_keeps_its_momentum() {
        if !gpu() {
            return;
        }
        let n = 16;
        let mut g = standing(n, 0.3);
        for p in &mut g.positions {
            // A gentle wave, so that the sheet is not a plane that nothing can disturb.
            p[1] = 0.01 * (p[0] * 20.).sin();
        }
        g.rest = super::super::Rest::Shape {
            positions: g.positions.clone(),
            warp: [0., 0., 1.],
        };
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let config = Config {
            gravity: [0.; 3],
            air_density: 0.,
            ..Default::default()
        };
        let spin = Vec3::new(2., 7., 3.);
        let drift = Vec3::new(0.3, 0., 0.1);
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        let start: Vec<V> = g
            .positions
            .iter()
            .map(|p| (spin.cross(Vec3::from(*p)) + drift).extend(0.).to_array())
            .collect();
        sim.set_velocity(&start);
        let momentum = |sim: &Simulation, points: &[Point]| {
            let v = sim.velocity().unwrap();
            let mut linear = Vec3::ZERO;
            let mut angular = Vec3::ZERO;
            for ((p, v), w) in points.iter().zip(v).zip(&cloth.inverse_mass) {
                let v = Vec3::new(v[0], v[1], v[2]) / *w;
                linear += v;
                angular += Vec3::from(*p).cross(v);
            }
            (linear, angular)
        };
        let (linear, angular) = momentum(&sim, &g.positions);
        let mut points = vec![];
        for _ in 0..48 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        let (l, a) = momentum(&sim, &points);
        assert!(
            (l - linear).length() < 1e-3 * linear.length(),
            "{linear} {l}"
        );
        assert!(
            (a - angular).length() < 0.01 * angular.length(),
            "{angular} {a}"
        );
    }

    /// Energy of motion and height of a sheet, J.
    fn energy(sim: &Simulation, points: &[Point], cloth: &Assembly) -> f32 {
        let v = sim.velocity().unwrap();
        let all = points
            .iter()
            .zip(v)
            .zip(&cloth.inverse_mass)
            .zip(&cloth.pins);
        all.filter(|(_, pin)| **pin < 1.)
            .map(|(((p, v), w), _)| {
                (0.5 * Vec3::new(v[0], v[1], v[2]).length_squared() + 9.81 * p[2]) / w
            })
            .sum()
    }

    #[test]
    fn a_swinging_sheet_keeps_its_energy() {
        if !gpu() {
            return;
        }
        let n = 16;
        let mut g = standing(n, 0.3);
        g.materials[0].damping = [0., 0.];
        g.pins = vec![0.; g.positions.len()];
        for pin in &mut g.pins[n * (n + 1)..] {
            *pin = 1.;
        }
        // Swung out by 20 degrees around the held edge.
        let (sin, cos) = 20f32.to_radians().sin_cos();
        for p in &mut g.positions {
            let down = 0.15 - p[2];
            *p = [p[0], down * sin, 0.15 - down * cos];
        }
        g.folds = super::super::RestFold::Flat;
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let config = Config {
            air_density: 0.,
            ..Default::default()
        };
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        let start = energy(&sim, &g.positions, &cloth);
        let still = standing(n, 0.3).positions;
        let lowest = still.iter().zip(&cloth.inverse_mass).zip(&cloth.pins);
        let lowest: f32 = lowest
            .filter(|(_, pin)| **pin < 1.)
            .map(|((p, w), _)| 9.81 * p[2] / w)
            .sum();
        let mut last = start;
        for _ in 0..48 {
            let points = sim.advance(&Frame::default()).unwrap();
            last = energy(&sim, &points, &cloth);
            assert!(
                last - start < 0.01 * (start - lowest),
                "gained {}",
                last - start
            );
        }
        let lost = (start - last) / (start - lowest);
        println!("LOST {lost}");
        assert!(lost < 0.05, "{lost}");
    }
}
