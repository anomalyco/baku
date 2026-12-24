//! In-plane tension, compression and shear: the threads of the cloth.
use super::assembly::Assembly;
use super::gpu::{self, Access};
use super::sim::{Core, Stage, Tick, V};
use super::{Frame, Material};
use crate::{Face, Result};
use bytemuck::{Pod, Zeroable};
use glam::Mat2;
use wgpu::{BufferUsages as Usage, ComputePass};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Triangle {
    ids: Face,
    material: u32,
    /// Shape gradients of the second and third corner, 1/m.
    gradients: V,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Fabric {
    /// Inverse stiffness: warp, weft, coupling, shear, m/N.
    compliance: V,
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

/// Sweeps over the whole cloth per substep.
const SWEEPS: usize = 4;

struct Color {
    items: usize,
    /// For the first sweep of a substep and for the later ones.
    binds: [wgpu::BindGroup; 2],
}

pub(crate) struct Membrane {
    pipeline: wgpu::ComputePipeline,
    colors: Vec<Color>,
}

/// Groups in which no two items share a vertex, in input order.
fn color(faces: &[Face], vertices: usize) -> Vec<Vec<u32>> {
    let mut used: Vec<Vec<u64>> = vec![vec![]; vertices];
    let mut colors: Vec<Vec<u32>> = vec![];
    for (t, face) in faces.iter().enumerate() {
        let taken = |c: usize| {
            face.iter().any(|&i| {
                used[i as usize]
                    .get(c / 64)
                    .is_some_and(|w| w >> (c % 64) & 1 == 1)
            })
        };
        let c = (0..).find(|&c| !taken(c)).unwrap();
        if c == colors.len() {
            colors.push(vec![]);
        }
        colors[c].push(t as u32);
        for &i in face {
            let words = &mut used[i as usize];
            words.resize(words.len().max(c / 64 + 1), 0);
            words[c / 64] |= 1 << (c % 64);
        }
    }
    colors
}

impl Membrane {
    pub fn new(core: &Core, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let layout = gpu::layout(
            ctx,
            "cloth membrane",
            &[Access::Uniform, Access::Read, Access::Read, Access::Write],
            false,
        );
        let module = gpu::shader(ctx, "cloth membrane", include_str!("membrane.wgsl"));
        let fabrics: Vec<Fabric> = cloth.materials.iter().map(Fabric::from).collect();
        let fabrics = gpu::upload(ctx, "cloth fabrics", &fabrics)?;
        let triangle = |t: u32| {
            let t = t as usize;
            let [a, b, c] = cloth.corners[t];
            let inverse = Mat2::from_cols(b - a, c - a).inverse().transpose();
            Triangle {
                ids: cloth.triangles[t],
                material: cloth.triangle_material[t],
                gradients: [
                    inverse.x_axis.x,
                    inverse.x_axis.y,
                    inverse.y_axis.x,
                    inverse.y_axis.y,
                ],
            }
        };
        let groups = color(&cloth.triangles, cloth.positions.len());
        let order: Vec<Triangle> = groups.iter().flatten().map(|&t| triangle(t)).collect();
        let triangles = gpu::upload(ctx, "cloth triangles", &order)?;
        let pushes = gpu::storage::<V>(ctx, "cloth thread pushes", order.len(), Usage::empty())?;
        let mut start = 0;
        let mut colors = vec![];
        for group in &groups {
            let binds = [1, 0].map(|first| {
                let range = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cloth color"),
                    size: 16,
                    usage: Usage::UNIFORM | Usage::COPY_DST,
                    mapped_at_creation: false,
                });
                let slice = [start, group.len() as u32, first, 0];
                ctx.queue
                    .write_buffer(&range, 0, bytemuck::cast_slice(&slice));
                gpu::bind(ctx, &layout, &[&range, &triangles, &fabrics, &pushes])
            });
            start += group.len() as u32;
            colors.push(Color {
                items: group.len(),
                binds,
            });
        }
        Ok(Self {
            pipeline: gpu::kernel(ctx, &module, "solve", &core.layout, Some(&layout)),
            colors,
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
        for sweep in 0..SWEEPS {
            for color in &self.colors {
                pass.set_bind_group(1, &color.binds[sweep.min(1)], &[]);
                core.dispatch(pass, color.items, 64);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Config, Frame, Garment, Simulation};
    use super::*;
    use crate::Point;
    use glam::Vec3;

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
        assert!(p99 < 0.02, "{p99}");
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
        assert!(low > -0.02 && high < 0.05, "{low} {high}");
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
        let spin = Vec3::new(0.5, 1.5, 0.8);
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
}
