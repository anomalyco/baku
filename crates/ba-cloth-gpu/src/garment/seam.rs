//! Sewing. An open seam draws its two edges together; once they meet, the cloth
//! is built anew with one row of vertices there (`Assembly::sewn`), so a closed
//! seam costs nothing, cannot open and bends like the cloth around it.
use super::assembly::{Assembly, SeamPair, join};
use super::gpu::{self, Access};
use super::sim::{Core, Stage, Tick, V};
use super::{Config, Frame};
use crate::Result;
use bytemuck::{Pod, Zeroable};
use wgpu::{Buffer, BufferUsages as Usage, ComputePass};

/// Strain that the thread may put into the edges while the seam is closing.
const PULL: f32 = 0.005;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pair {
    ids: [u32; 2],
    start: f32,
    frames: f32,
    /// Largest pull, N.
    force: f32,
}

pub(crate) struct Seams {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    now: Buffer,
    fps: f32,
    /// Pairs that share vertices are solved in one row, one after the other.
    rows: usize,
}

/// Frames a seam takes; one that is sewn later in the film needs at least one.
fn frames(seam: &SeamPair) -> u32 {
    seam.frames.max(1)
}

/// `closed` with the seams that have met by the end of `frame`, if any has.
pub(crate) fn met(
    seams: &[SeamPair],
    closed: &[bool],
    frame: u32,
    points: &[V],
) -> Option<Vec<bool>> {
    let mut next = closed.to_vec();
    for s in seams {
        next[s.seam as usize] = true;
    }
    for s in seams {
        let [a, b] = s.ids.map(|i| points[i as usize]);
        let gap = glam::Vec4::from(a).truncate() - glam::Vec4::from(b).truncate();
        if frame < s.start_frame + frames(s) || gap.length() > s.reach {
            next[s.seam as usize] = false;
        }
    }
    (next != closed).then_some(next)
}

impl Seams {
    pub fn new(core: &Core, config: &Config, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let layout = gpu::layout(
            ctx,
            "cloth seams",
            &[Access::Uniform, Access::Read, Access::Read],
            false,
        );
        let mut fabric = vec![0; cloth.positions.len()];
        for (face, &material) in cloth.triangles.iter().zip(&cloth.triangle_material) {
            for &i in face {
                fabric[i as usize] = material as usize;
            }
        }
        let force = |i: u32| {
            let i = i as usize;
            let m = &cloth.materials[fabric[i]];
            // A vertex on an edge owns half a square of the mesh.
            let width = (2. / (cloth.inverse_mass[i] * m.kg_m2)).sqrt();
            PULL * m.stretch[0].min(m.stretch[1]) * width
        };
        let (row_of, _) = join(cloth.positions.len(), cloth.seams.iter().map(|s| s.ids));
        let mut order: Vec<&SeamPair> = cloth.seams.iter().collect();
        order.sort_by_key(|s| row_of[s.ids[0] as usize]);
        let mut rows: Vec<[u32; 2]> = vec![];
        let mut last = None;
        for (k, s) in (0..).zip(&order) {
            let row = Some(row_of[s.ids[0] as usize]);
            if row != last {
                rows.push([k, 0]);
                last = row;
            }
            rows.last_mut().unwrap()[1] += 1;
        }
        let pairs: Vec<Pair> = order
            .iter()
            .map(|s| Pair {
                ids: s.ids,
                start: s.start_frame as f32,
                frames: frames(s) as f32,
                force: force(s.ids[0]).min(force(s.ids[1])),
            })
            .collect();
        let now = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth seam time"),
            size: 16,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let buffers = [
            &now,
            &gpu::upload(ctx, "cloth seam rows", &rows)?,
            &gpu::upload(ctx, "cloth seam pairs", &pairs)?,
        ];
        let module = gpu::shader(ctx, "cloth seams", include_str!("seam.wgsl"));
        Ok(Self {
            pipeline: gpu::kernel(ctx, &module, "close", &core.layout, Some(&layout)),
            bind: gpu::bind(ctx, &layout, &buffers),
            now,
            fps: config.fps,
            rows: rows.len(),
        })
    }
}

impl Stage for Seams {
    fn begin_frame(&mut self, core: &Core, _: &Frame, _: f32, seconds: f32) -> Result<()> {
        let now = [(seconds * self.fps).round(), 0., 0., 0.];
        core.ctx
            .queue
            .write_buffer(&self.now, 0, bytemuck::cast_slice(&now));
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        if self.rows > 0 {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(1, &self.bind, &[]);
            core.dispatch(pass, self.rows, 64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Garment, Seam, Simulation, measure};
    use super::*;
    use crate::Point;
    use glam::Vec3;

    fn still() -> Config {
        Config {
            gravity: [0.; 3],
            air_density: 0.,
            ..Default::default()
        }
    }

    /// Two upright panels facing each other along Y, wound alike.
    fn panels(n: usize, size: f32, apart: f32) -> (Garment, usize) {
        let (flat, mut faces) = sheet(n, n, [size, size], 0.);
        let row = flat.len();
        let mut points: Vec<Point> = vec![];
        for y in [-0.5 * apart, 0.5 * apart] {
            points.extend(flat.iter().map(|p| [p[0], y, p[1]]));
        }
        let back: Vec<_> = faces
            .iter()
            .map(|f| [f[0], f[2], f[1]].map(|i| i + row as u32))
            .collect();
        faces.extend(back);
        (Garment::new("panels", points, faces, cotton()), row)
    }

    fn center(points: &[Point], mass: &[f32]) -> Vec3 {
        let sum = points
            .iter()
            .zip(mass)
            .fold(Vec3::ZERO, |s, (p, m)| s + Vec3::from(*p) * *m);
        sum / mass.iter().sum::<f32>()
    }

    #[test]
    fn a_seam_draws_its_edges_together_and_never_lets_go() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let n = 12;
        let (mut g, back) = panels(n, 0.3, 0.1);
        // The back panel is three times as heavy.
        let mut heavy = cotton();
        heavy.kg_m2 *= 3.;
        g.materials.push(heavy);
        g.triangle_material = [vec![0; 2 * n * n], vec![1; 2 * n * n]].concat();
        let side = |i: usize| (0..=n).map(move |j| (j * (n + 1) + i) as u32);
        let pairs = |i| side(i).map(|a| [a, a + back as u32]).collect::<Vec<_>>();
        g.seams = vec![
            Seam {
                pairs: pairs(0),
                start_frame: 2,
                frames: 10,
            },
            Seam {
                pairs: pairs(n),
                start_frame: 4,
                frames: 12,
            },
        ];
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mass: Vec<f32> = cloth.inverse_mass.iter().map(|w| 1. / w).collect();
        let start = center(&g.positions, &mass);
        let mut sim = Simulation::new(still(), std::slice::from_ref(&g), &[]).unwrap();
        let gap = |points: &[Point], [a, b]: [u32; 2]| {
            Vec3::from(points[a as usize]).distance(points[b as usize].into())
        };
        let mut last = 0.1;
        for frame in 1..=24 {
            let points = sim.advance(&Frame::default()).unwrap();
            let middle = gap(&points, g.seams[0].pairs[n / 2]);
            assert!(middle <= last + 1e-5, "frame {frame}: {last} {middle}");
            last = middle;
            assert_eq!(middle == 0., frame >= 12, "frame {frame}: {middle}");
            if frame == 7 {
                assert!((0.03..0.07).contains(&middle), "{middle}");
            }
            for pair in g.seams.iter().flat_map(|s| &s.pairs) {
                if frame >= 16 {
                    assert_eq!(points[pair[0] as usize], points[pair[1] as usize]);
                }
            }
            let moved = center(&points, &mass) - start;
            assert!(moved.length() < 2e-4, "frame {frame}: {moved}");
            let strain = measure::strain(&points, &g.triangles, &cloth.corners);
            let worst = strain.warp.max.max(strain.weft.max);
            assert!(worst < 0.01, "frame {frame}: {worst}");
            assert_eq!(sim.open_seams().is_empty(), frame >= 16);
        }
    }
}
