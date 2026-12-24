//! Sewing. An open seam draws its two edges together; once they meet, the cloth
//! is built anew with one row of vertices there (`Assembly::sewn`), so a closed
//! seam costs nothing, cannot open and bends like the cloth around it.
use super::assembly::{Assembly, SeamPair, join};
use super::coarse::{gradients, upright};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::membrane::Slopes;
use super::sim::{Core, Stage, Tick, V};
use super::{Config, Frame};
use crate::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec4};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use wgpu::{Buffer, BufferUsages as Usage};

/// Strain that the thread may put into the edges while the seam is closing.
const PULL: f32 = 0.005;
/// Width of cloth that goes along with a closing edge, m. The edge alone has no
/// weight to speak of: moved by itself it would tear away from its panel.
const HEM: f32 = 0.1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pair {
    ids: [u32; 2],
    /// 1 / mass that moves with each, 0 where held.
    ease: [f32; 2],
    start: f32,
    frames: f32,
    /// Largest pull, N.
    force: f32,
}

/// A vertex that takes a share of the motion of the closest seam vertex.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Follower {
    id: u32,
    edge: u32,
    share: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    frame: f32,
    rows: u32,
    followers: u32,
    pad: u32,
}

pub(crate) struct Seams {
    close: wgpu::ComputePipeline,
    carry: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    now: Buffer,
    fps: f32,
    /// Pairs that share vertices are solved in one row, one after the other.
    rows: usize,
    followers: usize,
    easings: Vec<Easing>,
}

/// The longer edge of a seam is drawn in as the seam closes, like cloth on a
/// gathering thread. It would crumple into the other edge otherwise.
struct Easing {
    start: f32,
    frames: f32,
    /// Rest shapes before and after.
    corners: [[Vec2; 3]; 2],
    /// Shape gradients to rewrite.
    places: Vec<(Buffer, u64)>,
}

/// Share of the gap that is left, as in the shader.
fn open(s: f32) -> f32 {
    let t = 1. - s.clamp(0., 1.);
    t * t * t * (t * (t * 6. - 15.) + 10.)
}

/// Every free vertex within `HEM` of an open seam, along the cloth.
fn hems(cloth: &Assembly) -> Vec<Follower> {
    let n = cloth.positions.len();
    let mut edges: Vec<(u32, u32, f32)> = vec![];
    for (face, flat) in cloth.triangles.iter().zip(&cloth.corners) {
        for k in 0..3 {
            let m = (k + 1) % 3;
            let length = flat[k].distance(flat[m]);
            edges.extend([(face[k], face[m], length), (face[m], face[k], length)]);
        }
    }
    edges.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
    let mut start = vec![0; n + 1];
    for e in &edges {
        start[e.0 as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut closest = vec![(f32::INFINITY, u32::MAX); n];
    let mut heap = BinaryHeap::new();
    for i in cloth.seams.iter().flat_map(|s| s.ids) {
        closest[i as usize] = (0., i);
        heap.push(Reverse((0u32, i, i)));
    }
    while let Some(Reverse((bits, edge, i))) = heap.pop() {
        let d = f32::from_bits(bits);
        if closest[i as usize] != (d, edge) {
            continue;
        }
        for &(_, j, length) in &edges[start[i as usize]..start[i as usize + 1]] {
            let through = d + length;
            if through < HEM && through < closest[j as usize].0 {
                closest[j as usize] = (through, edge);
                heap.push(Reverse((through.to_bits(), edge, j)));
            }
        }
    }
    (0..)
        .zip(closest)
        .filter(|&(i, (_, edge))| edge != u32::MAX && cloth.pins[i as usize] < 1.)
        .map(|(id, (d, edge))| {
            let t = 1. - d / HEM;
            Follower {
                id,
                edge,
                share: t * t * (3. - 2. * t),
            }
        })
        .collect()
}

/// Frames a seam takes; one that is sewn later in the film needs at least one.
fn frames(seam: &SeamPair) -> u32 {
    seam.frames.max(1)
}

/// `closed` with the pairs that have met by the end of `frame`, if any has. They
/// have to be as good as together: a jump over the thickness of the cloth could
/// take them through some of it.
pub(crate) fn met(
    seams: &[SeamPair],
    closed: &[bool],
    frame: u32,
    points: &[V],
) -> Option<Vec<bool>> {
    let mut next = closed.to_vec();
    for s in seams {
        let [a, b] = s.ids.map(|i| Vec4::from(points[i as usize]).truncate());
        let late = frame >= s.start_frame + frames(s);
        next[s.index as usize] = late && a.distance(b) <= s.reach;
    }
    (next != closed).then_some(next)
}

impl Seams {
    pub fn new(core: &Core, config: &Config, cloth: &Assembly, slopes: &[Slopes]) -> Result<Self> {
        let ctx = &core.ctx;
        let layout = gpu::layout(
            ctx,
            "cloth seams",
            &[
                Access::Uniform,
                Access::Read,
                Access::Read,
                Access::Read,
                Access::Write,
            ],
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
        let followers = hems(cloth);
        let mut carried = vec![0f32; cloth.positions.len()];
        for f in &followers {
            carried[f.edge as usize] += f.share / cloth.inverse_mass[f.id as usize];
        }
        let ease = |i: u32| match cloth.pins[i as usize] == 1. {
            true => 0.,
            false => 1. / carried[i as usize],
        };
        let pairs: Vec<Pair> = order
            .iter()
            .map(|s| Pair {
                ids: s.ids,
                ease: s.ids.map(ease),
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
            &gpu::upload(ctx, "cloth hems", &followers)?,
            &gpu::storage::<[V; 2]>(ctx, "cloth seam moves", core.vertices, Usage::empty())?,
        ];
        let module = gpu::shader(ctx, "cloth seams", include_str!("seam.wgsl"));
        Ok(Self {
            close: gpu::kernel(ctx, &module, "close", &core.layout, Some(&layout)),
            carry: gpu::kernel(ctx, &module, "carry", &core.layout, Some(&layout)),
            bind: gpu::bind(ctx, &layout, &buffers),
            now,
            fps: config.fps,
            rows: rows.len(),
            followers: followers.len(),
            easings: cloth
                .eases
                .iter()
                .map(|e| {
                    let t = e.triangle as usize;
                    Easing {
                        start: e.start_frame as f32,
                        frames: e.frames as f32,
                        corners: [upright(&cloth.corners[t]), upright(&e.corners)],
                        places: slopes.iter().map(|s| (s.buffer.clone(), s.at[t])).collect(),
                    }
                })
                .collect(),
        })
    }
}

impl Stage for Seams {
    fn begin_frame(&mut self, core: &Core, _: &Frame, _: f32, seconds: f32) -> Result<()> {
        let now = Params {
            frame: (seconds * self.fps).round(),
            rows: self.rows as u32,
            followers: self.followers as u32,
            pad: 0,
        };
        core.ctx
            .queue
            .write_buffer(&self.now, 0, bytemuck::bytes_of(&now));
        for e in &self.easings {
            let s = (now.frame + 1. - e.start) / e.frames;
            if s > 0. {
                let [from, to] = e.corners;
                let rest = [0, 1, 2].map(|k| to[k].lerp(from[k], open(s)));
                let slope = gradients(&rest);
                for (buffer, at) in &e.places {
                    core.ctx
                        .queue
                        .write_buffer(buffer, *at, bytemuck::cast_slice(&slope));
                }
            }
        }
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        if self.rows > 0 {
            pass.set_bind_group(1, &self.bind, &[]);
            pass.set_pipeline(&self.close);
            core.dispatch(pass, self.rows, 64);
            pass.set_pipeline(&self.carry);
            core.dispatch(pass, self.followers, 64);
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

    #[test]
    fn panels_that_meet_in_one_point_close_seam_by_seam() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        // Four quarters of a square, pulled apart from its middle.
        let n = 8;
        let (flat, faces) = sheet(n, n, [0.1, 0.1], 0.);
        let row = flat.len() as u32;
        let quarters = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
        let points: Vec<Point> = quarters
            .iter()
            .flat_map(|[x, y]| {
                flat.iter()
                    .map(move |p| [p[0] + 0.06 * x, p[1] + 0.06 * y, 0.])
            })
            .collect();
        let copies = (0..4).flat_map(|k| faces.iter().map(move |f| f.map(|i| i + k * row)));
        let mut g = Garment::new("quarters", points, copies.collect(), cotton());
        g.rest = super::super::Rest::Shape {
            positions: g.positions.clone(),
            warp: [0., 1., 0.],
        };
        let at = |k: u32, i: usize, j: usize| k * row + (j * (n + 1) + i) as u32;
        let seam = |k: usize, pair: &dyn Fn(usize) -> [u32; 2]| Seam {
            pairs: (0..=n).map(pair).collect(),
            start_frame: 2 * k as u32,
            frames: 8,
        };
        g.seams = vec![
            seam(0, &|t| [at(0, n, t), at(1, 0, t)]),
            seam(1, &|t| [at(1, t, n), at(2, t, 0)]),
            seam(2, &|t| [at(2, 0, t), at(3, n, t)]),
            seam(3, &|t| [at(3, t, 0), at(0, t, n)]),
        ];
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = Simulation::new(still(), std::slice::from_ref(&g), &[]).unwrap();
        let mut points = vec![];
        for frame in 1..=20 {
            points = sim.advance(&Frame::default()).unwrap();
            for s in &g.seams {
                let closed = s
                    .pairs
                    .iter()
                    .all(|[a, b]| points[*a as usize] == points[*b as usize]);
                assert_eq!(closed, frame >= s.start_frame + s.frames, "frame {frame}");
            }
        }
        let middle = [at(0, n, n), at(1, 0, n), at(2, 0, 0), at(3, n, 0)];
        assert!(
            middle
                .iter()
                .all(|&i| points[i as usize] == points[middle[0] as usize])
        );
        assert!(Vec3::from(points[middle[0] as usize]).length() < 1e-3);
        let strain = measure::strain(&points, &g.triangles, &cloth.corners);
        assert!(strain.warp.max.max(strain.weft.max) < 0.01, "{strain:?}");
    }

    #[test]
    fn a_longer_edge_is_gathered_into_a_shorter_one() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        // A frill half as wide again as the held band above it.
        let (n, m) = (48, 16);
        let (width, ease) = (0.24, 1.5);
        let place = |z: f32, scale: f32, bump: f32| {
            let (flat, faces) = sheet(n, m, [width, 0.08], 0.);
            let points = flat.into_iter().enumerate().map(move |(i, p)| {
                let wave = bump * (i % (n + 1)) as f32;
                [p[0] * scale, 0.001 * wave.sin(), p[1] + z]
            });
            (points.collect::<Vec<Point>>(), faces)
        };
        let (mut points, mut faces) = place(0.05, 1., 0.);
        let (frill, below) = place(-0.05, ease, 0.9);
        let row = points.len() as u32;
        points.extend(frill);
        faces.extend(below.iter().map(|f| f.map(|i| i + row)));
        let mut g = Garment::new("frill", points, faces, cotton());
        g.folds = super::super::RestFold::Flat;
        g.pins = vec![0.; g.positions.len()];
        g.pins[..row as usize].fill(1.);
        let top = m * (n + 1);
        g.seams = vec![Seam {
            pairs: (0..=n as u32).map(|i| [i, row + top as u32 + i]).collect(),
            start_frame: 0,
            frames: 12,
        }];
        let mut sim = Simulation::new(still(), std::slice::from_ref(&g), &[]).unwrap();
        let mut points = vec![];
        for _ in 0..36 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        assert!(sim.open_seams().is_empty());
        for [a, b] in &g.seams[0].pairs {
            assert_eq!(points[*a as usize], g.positions[*a as usize]);
            assert_eq!(points[*b as usize], points[*a as usize]);
        }
        // Two centimetres below, the cloth that has no room in width stands out.
        let line = row as usize + top - 4 * (n + 1);
        let line = &points[line..line + n + 1];
        let length: f32 = line
            .windows(2)
            .map(|p| Vec3::from(p[0]).distance(p[1].into()))
            .sum();
        let span = Vec3::from(line[0]).distance(line[n].into());
        let out = line.iter().map(|p| p[1].abs()).fold(0., f32::max);
        assert!((length / (width * ease) - 1.).abs() < 0.03, "{length}");
        assert!(out > 0.01 && span < 0.95 * length, "{out} {span}");
    }

    /// A tube along Z with an elastic band around its top.
    fn banded(n: usize, m: usize, radius: f32, rows: usize, scale: f32) -> Garment {
        let (flat, faces) = sheet(n, m, [1., 0.3], 0.);
        let points = flat.iter().map(|p| {
            let a = p[0] * std::f32::consts::TAU;
            [radius * a.cos(), radius * a.sin(), p[1]]
        });
        let mut g = Garment::new("tube", points.collect(), faces, cotton());
        g.folds = super::super::RestFold::Flat;
        g.seams = vec![Seam {
            pairs: (0..=m)
                .map(|j| [(j * (n + 1)) as u32, (j * (n + 1) + n) as u32])
                .collect(),
            start_frame: 0,
            frames: 0,
        }];
        g.elastic = (0..g.positions.len())
            .map(|i| match i / (n + 1) >= m - rows {
                true => [1., scale],
                false => [1.; 2],
            })
            .collect();
        g
    }

    #[test]
    fn an_elastic_band_pulls_in_and_gathers_the_cloth_below() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let (n, m, radius) = (96, 40, 0.1);
        let g = banded(n, m, radius, 6, 0.75);
        let config = Config {
            damping: 4.,
            ..still()
        };
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        let mut points = vec![];
        for _ in 0..48 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        let ring = |j: usize| -> (f32, f32) {
            let ring = &points[j * (n + 1)..(j + 1) * (n + 1)];
            let around = ring
                .windows(2)
                .map(|p| Vec3::from(p[0]).distance(p[1].into()));
            let out = ring.iter().map(|p| p[0].hypot(p[1]));
            (around.sum(), out.sum::<f32>() / (n + 1) as f32)
        };
        let whole = std::f32::consts::TAU * radius;
        let (band, _) = ring(m - 1);
        let (below, out) = ring(m - 12);
        assert!((band / whole - 0.75).abs() < 0.015, "{band} {whole}");
        assert!((below / whole - 1.).abs() < 0.015, "{below} {whole}");
        assert!(out < 0.97 * radius, "{out}");
    }

    #[test]
    fn a_tight_waistband_holds_a_skirt_up_by_friction_alone() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let (n, m, radius) = (72, 30, 0.13);
        let mut g = banded(n, m, radius, 4, 0.75);
        let mut band = cotton();
        band.stretch = [600., 120.];
        band.max_stretch = [0.1, 1.];
        band.body_friction = [0.6, 0.5];
        g.materials.push(band);
        g.triangle_material = (0..g.triangles.len())
            .map(|t| u32::from(t / (2 * n) >= m - 4))
            .collect();
        // A post a little narrower than the skirt, so that the band is stretched
        // by a quarter and everything below hangs free.
        let (wall, faces) = sheet(48, 24, [1., 0.9], 0.);
        let mut post: Vec<Point> = wall
            .iter()
            .map(|p| {
                let a = (p[0] + 0.5) * std::f32::consts::TAU;
                [0.125 * a.cos(), 0.125 * a.sin(), p[1]]
            })
            .collect();
        let row = 49;
        let ring = |j: u32, i: u32| j * row + i % 48;
        let mut shell: Vec<[u32; 3]> = faces
            .iter()
            .map(|f| f.map(|i| ring(i / row, i % row)))
            .collect();
        let end = post.len() as u32;
        post.extend([[0., 0., -0.45], [0., 0., 0.45]]);
        for i in 0..48 {
            shell.push([end, ring(0, i + 1), ring(0, i)]);
            shell.push([end + 1, ring(24, i), ring(24, i + 1)]);
        }
        let waist = |points: &[Point]| {
            let top = &points[m * (n + 1)..(m + 1) * (n + 1)];
            top.iter().map(|p| p[2]).sum::<f32>() / (n + 1) as f32
        };
        let start = waist(&g.positions);
        let worn = |friction: f32| {
            let body = super::super::Body {
                name: "post".into(),
                positions: post.clone(),
                triangles: shell.clone(),
                friction,
                gap: 0.001,
            };
            let mut sim =
                Simulation::new(Config::default(), std::slice::from_ref(&g), &[body]).unwrap();
            let mut heights = vec![];
            for _ in 0..36 {
                heights.push(start - waist(&sim.advance(&Frame::default()).unwrap()));
            }
            heights
        };
        let (held, slick) = (worn(1.), worn(0.));
        // It settles into its grip and then stays, while a slick one is gone.
        assert!(held[35] < 0.02, "{}", held[35]);
        assert!(
            (held[35] - held[17]).abs() < 1e-3,
            "{} {}",
            held[17],
            held[35]
        );
        assert!(slick[35] > 0.2, "{}", slick[35]);
    }
}
