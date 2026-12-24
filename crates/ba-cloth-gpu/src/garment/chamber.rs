//! Air held by closed parts of the cloth: balloons, cushions, quilted pockets.
use super::air::around;
use super::assembly::{Assembly, join};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::sim::{Core, Stage, Tick, V};
use super::{Config, Frame};
use crate::{Face, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::any::Any;
use std::collections::HashMap;
use wgpu::Buffer;

/// Items that one invocation adds up.
const PART: usize = 64;
/// How far the pressure may throw the bare cloth in one substep, in edges of its
/// mesh. The threads then find their tension to about 3 % of strain.
const THROW: f32 = 0.05;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pocket {
    /// Overpressure, or overpressure times volume where the air is sealed in.
    amount: f32,
    sealed: u32,
    /// Vertex that volumes are measured from, for precision.
    anchor: u32,
    first_part: u32,
    parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Wall {
    /// Wound counter-clockwise seen from outside the chamber.
    ids: Face,
    pocket: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Node {
    vertex: u32,
    pocket: u32,
    start: u32,
    end: u32,
}

pub(crate) struct Chambers {
    kernels: [wgpu::ComputePipeline; 5],
    bind: Option<wgpu::BindGroup>,
    pockets: Vec<Pocket>,
    /// Largest acceleration by the pressure alone, in edges of the mesh, 1/s².
    urge: f32,
    pocket_buffer: Buffer,
    #[cfg(test)]
    pressure: Buffer,
    walls: usize,
    nodes: usize,
    parts: usize,
    skins: usize,
}

/// The triangles of chamber `k`, all wound outwards. `row_of` numbers vertices
/// that a seam joins, now or later, alike; `name` is the vertex as given.
fn outward(
    cloth: &Assembly,
    k: usize,
    row_of: &[u32],
    name: impl Fn(u32) -> u32,
) -> Result<Vec<Face>> {
    let mut faces: Vec<Face> = cloth.chambers[k]
        .triangles
        .iter()
        .map(|&t| cloth.triangles[t as usize])
        .collect();
    let mut sides: HashMap<[u32; 2], Vec<(usize, bool)>> = HashMap::new();
    let edges = |f: &Face| [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]];
    let key = |[a, b]: [u32; 2]| {
        let (a, b) = (row_of[a as usize], row_of[b as usize]);
        ([a.min(b), a.max(b)], a < b)
    };
    for (t, face) in faces.iter().enumerate() {
        for edge in edges(face) {
            let (key, up) = key(edge);
            sides.entry(key).or_default().push((t, up));
        }
    }
    let mut turned: Vec<Option<bool>> = vec![None; faces.len()];
    for first in 0..faces.len() {
        if turned[first].is_some() {
            continue;
        }
        turned[first] = Some(false);
        let mut shell = vec![first];
        let mut next = 0;
        while let Some(&t) = shell.get(next) {
            next += 1;
            for edge in edges(&faces[t]) {
                let [a, b] = edge.map(&name);
                let (key, up) = key(edge);
                let &[one, two] = &sides[&key][..] else {
                    return Err(match sides[&key].len() {
                        1 => format!("air chamber {k} is open at edge {a}-{b}"),
                        n => format!("edge {a}-{b} joins {n} triangles of air chamber {k}"),
                    });
                };
                let (other, other_up) = if one == (t, up) { two } else { one };
                let turn = turned[t].unwrap() ^ (up == other_up);
                match turned[other] {
                    None => {
                        turned[other] = Some(turn);
                        shell.push(other);
                    }
                    Some(known) if known != turn => {
                        return Err(format!("air chamber {k} has no inside at edge {a}-{b}"));
                    }
                    Some(_) => {}
                }
            }
        }
        for &t in &shell {
            if turned[t] == Some(true) {
                faces[t].swap(1, 2);
            }
        }
        // An empty pocket has no inside yet; there the first triangle faces out.
        let own: Vec<Face> = shell.iter().map(|&t| faces[t]).collect();
        let (volume, area) = extent(cloth, &own);
        if volume < -1e-4 * area.powf(1.5) {
            for &t in &shell {
                faces[t].swap(1, 2);
            }
        }
    }
    Ok(faces)
}

/// Volume and surface at the start.
fn extent(cloth: &Assembly, faces: &[Face]) -> (f64, f64) {
    let at = |i: u32| Vec3::from(cloth.positions[i as usize]).as_dvec3();
    let anchor = at(faces[0][0]);
    faces.iter().fold((0., 0.), |(volume, area), f| {
        let [a, b, c] = f.map(|i| at(i) - anchor);
        (
            volume + a.dot(b.cross(c)) / 6.,
            area + 0.5 * (b - a).cross(c - a).length(),
        )
    })
}

impl Chambers {
    pub fn new(core: &Core, _: &Config, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let n = core.vertices;
        let (row_of, _) = join(n, cloth.seams.iter().map(|s| s.ids));
        let mut given = vec![0; n];
        for (i, &k) in cloth.vertex_of.iter().enumerate().rev() {
            given[k as usize] = i as u32;
        }
        let mut pockets: Vec<Pocket> = vec![];
        let mut walls: Vec<Wall> = vec![];
        let mut nodes: Vec<Node> = vec![];
        let mut corners: Vec<u32> = vec![];
        let mut parts: Vec<[u32; 4]> = vec![];
        let mut urge = 0f32;
        for (k, chamber) in cloth.chambers.iter().enumerate() {
            if chamber.triangles.is_empty() {
                return Err(format!("air chamber {k} has no triangles"));
            }
            let faces = outward(cloth, k, &row_of, |i| given[i as usize])?;
            let (mut surface, mut weight) = (0., 0.);
            for &t in &chamber.triangles {
                let [a, b, c] = cloth.corners[t as usize];
                let area = 0.5 * (b - a).perp_dot(c - a).abs();
                surface += area;
                weight +=
                    area * cloth.materials[cloth.triangle_material[t as usize] as usize].kg_m2;
            }
            let edge = (2. * surface / chamber.triangles.len() as f32).sqrt();
            urge = urge.max(chamber.pressure.abs() * surface / (weight * edge));
            let mut amount = chamber.pressure;
            if chamber.sealed {
                let used = faces.iter().flatten();
                if let Some(s) = cloth
                    .seams
                    .iter()
                    .find(|s| used.clone().any(|i| s.ids.contains(i)))
                {
                    let [a, b] = s.ids.map(|i| given[i as usize]);
                    return Err(format!("sealed air chamber {k} has an open seam {a}-{b}"));
                }
                let (volume, area) = extent(cloth, &faces);
                if volume < 1e-4 * area.powf(1.5) || !(chamber.pressure > 0.) {
                    return Err(format!("sealed air chamber {k} starts without air"));
                }
                amount = (chamber.pressure as f64 * volume) as f32;
            }
            let mut own: Vec<u32> = faces.iter().flatten().copied().collect();
            own.sort_unstable();
            own.dedup();
            let local = |i: u32| own.binary_search(&i).unwrap() as u32;
            let faces_here: Vec<Face> = faces.iter().map(|f| f.map(local)).collect();
            let (start, list) = around(&faces_here, own.len());
            let (first_wall, first_node) = (walls.len() as u32, nodes.len() as u32);
            let first_corner = corners.len() as u32;
            corners.extend(list.iter().map(|t| first_wall + t));
            nodes.extend(own.iter().zip(start.windows(2)).map(|(&vertex, s)| Node {
                vertex,
                pocket: k as u32,
                start: first_corner + s[0],
                end: first_corner + s[1],
            }));
            walls.extend(faces.iter().map(|&ids| Wall {
                ids,
                pocket: k as u32,
            }));
            let first_part = parts.len() as u32;
            let count = faces.len().max(own.len()).div_ceil(PART);
            parts.extend((0..count).map(|p| {
                let cut = |first: u32, len: usize, p: usize| first + (p * PART).min(len) as u32;
                [
                    cut(first_wall, faces.len(), p),
                    cut(first_wall, faces.len(), p + 1),
                    cut(first_node, own.len(), p),
                    cut(first_node, own.len(), p + 1),
                ]
            }));
            pockets.push(Pocket {
                amount,
                sealed: chamber.sealed as u32,
                anchor: faces[0][0],
                first_part,
                parts: count as u32,
            });
        }
        // Vertices with air behind them, and their nodes. A quilting line borders two pockets.
        let mut by_vertex: Vec<[u32; 2]> = (0..).zip(&nodes).map(|(k, n)| [n.vertex, k]).collect();
        by_vertex.sort_unstable();
        let order: Vec<u32> = by_vertex.iter().map(|n| n[1]).collect();
        let mut skins: Vec<[u32; 3]> = vec![];
        for (k, &[vertex, _]) in (0..).zip(&by_vertex) {
            match skins.last_mut() {
                Some(last) if last[0] == vertex => last[2] = k + 1,
                _ => skins.push([vertex, k, k + 1]),
            }
        }
        if !pockets.iter().any(|p| p.sealed == 1) {
            parts.clear();
        }

        use Access::{Read, Write};
        let layout = gpu::layout(
            ctx,
            "cloth chambers",
            &[
                Read, Read, Read, Read, Read, Read, Read, Write, Write, Write, Write,
            ],
            false,
        );
        let module = gpu::shader(ctx, "cloth chambers", include_str!("chamber.wgsl"));
        let kernels = ["measure", "gather", "add", "balance", "inflate"]
            .map(|entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout)));
        let scratch = |label, len| gpu::storage::<V>(ctx, label, len, wgpu::BufferUsages::empty());
        let pocket_buffer = gpu::upload(ctx, "cloth pockets", &pockets)?;
        let still: Vec<f32> = pockets.iter().map(|p| p.amount).collect();
        let pressure = gpu::upload(ctx, "cloth pressure", &still)?;
        let buffers = [
            &pocket_buffer,
            &gpu::upload(ctx, "cloth walls", &walls)?,
            &gpu::upload(ctx, "cloth wall nodes", &nodes)?,
            &gpu::upload(ctx, "cloth wall corners", &corners)?,
            &gpu::upload(ctx, "cloth pocket parts", &parts)?,
            &gpu::upload(ctx, "cloth skins", &skins)?,
            &gpu::upload(ctx, "cloth skin nodes", &order)?,
            &scratch("cloth wall areas", 2 * walls.len())?,
            &scratch("cloth wall pushes", nodes.len())?,
            &scratch("cloth pocket sums", parts.len())?,
            &pressure,
        ];
        Ok(Self {
            bind: (!pockets.is_empty()).then(|| gpu::bind(ctx, &layout, &buffers)),
            kernels,
            pockets,
            urge,
            pocket_buffer,
            #[cfg(test)]
            pressure,
            walls: walls.len(),
            nodes: nodes.len(),
            parts: parts.len(),
            skins: skins.len(),
        })
    }
}

impl Stage for Chambers {
    fn begin_frame(&mut self, _: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        let Some(bind) = &self.bind else { return };
        pass.set_bind_group(1, bind, &[]);
        let sealed = if self.parts > 0 {
            self.pockets.len()
        } else {
            0
        };
        let items = [self.walls, self.nodes, self.parts, sealed, self.skins];
        for (kernel, items) in self.kernels.iter().zip(items) {
            if items > 0 {
                pass.set_pipeline(kernel);
                core.dispatch(pass, items, 64);
            }
        }
    }

    fn substeps(&self, seconds: f32) -> u32 {
        (seconds * (self.urge / THROW).sqrt()).ceil() as u32
    }

    fn resume(&mut self, core: &Core, before: &dyn Stage) -> Result<()> {
        let before: &dyn Any = before;
        let before = before.downcast_ref::<Self>().ok_or("the air was lost")?;
        for (pocket, old) in self.pockets.iter_mut().zip(&before.pockets) {
            pocket.amount = old.amount;
        }
        core.ctx
            .queue
            .write_buffer(&self.pocket_buffer, 0, bytemuck::cast_slice(&self.pockets));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Chamber, Garment, Material, Rest, Seam, Simulation, Wind};
    use super::*;
    use crate::Point;
    use std::f32::consts::PI;

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    /// Stretches alike in every direction. Heavy, so that a substep resolves the
    /// tension in it; without gravity the weight changes no balance.
    fn rubber() -> Material {
        Material {
            kg_m2: 40.,
            damping: [0.003; 2],
            stretch: [1000.; 2],
            shear: 1000. * (1. - 0.1) / 2.,
            max_stretch: [0.5; 2],
            ..cotton()
        }
    }

    fn weightless() -> Config {
        Config {
            gravity: [0.; 3],
            ..Default::default()
        }
    }

    fn chamber(g: &Garment, pressure: f32, sealed: bool) -> Vec<Chamber> {
        vec![Chamber {
            triangles: (0..g.triangles.len() as u32).collect(),
            pressure,
            sealed,
        }]
    }

    /// A square sheet folded over a sphere like the paper of an octahedron, with
    /// its border sewn up at the south pole.
    fn globe(n: usize, radius: f32) -> Garment {
        let (flat, faces) = sheet(2 * n, 2 * n, [2., 2.], 0.);
        let on_sphere = |p: &Point| {
            let (x, y) = (p[0], p[1]);
            let z = 1. - x.abs() - y.abs();
            let q = if z >= 0. {
                Vec3::new(x, y, z)
            } else {
                Vec3::new((1. - y.abs()).copysign(x), (1. - x.abs()).copysign(y), z)
            };
            (q.normalize() * radius).to_array()
        };
        let mut g = Garment::new(
            "globe",
            flat.iter().map(on_sphere).collect(),
            faces,
            rubber(),
        );
        let at = |i: usize, j: usize| (j * (2 * n + 1) + i) as u32;
        let mut pairs = vec![];
        for (k, m) in (0..=2 * n).zip((0..=2 * n).rev()).take(n) {
            for end in [0, 2 * n] {
                pairs.push([at(k, end), at(m, end)]);
                pairs.push([at(end, k), at(end, m)]);
            }
        }
        pairs.push([at(0, 0), at(2 * n, 2 * n)]);
        g.seams = vec![Seam {
            pairs,
            start_frame: 0,
            frames: 0,
        }];
        g
    }

    fn volume(g: &Garment, points: &[Point]) -> f32 {
        let at = |i: u32| Vec3::from(points[i as usize]).as_dvec3();
        let sum = g.triangles.iter().map(|f| {
            let [a, b, c] = f.map(at);
            a.dot(b.cross(c)) / 6.
        });
        sum.sum::<f64>() as f32
    }

    fn pressure(sim: &Simulation) -> f32 {
        let air: &dyn Any = &*sim.forces()[1];
        let ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let air = air.downcast_ref::<Chambers>().unwrap();
        ctx.read_buffer_typed::<f32>(&air.pressure, 1).unwrap()[0]
    }

    #[test]
    fn a_balloon_grows_until_its_skin_holds_the_pressure() {
        if !gpu() {
            return;
        }
        let radius = 0.2;
        for sealed in [false, true] {
            let mut g = globe(24, radius);
            g.chambers = chamber(&g, 200., sealed);
            let before = volume(&g, &g.positions);
            let mut sim = Simulation::new(weightless(), std::slice::from_ref(&g), &[]).unwrap();
            let mut points = vec![];
            for _ in 0..72 {
                points = sim.advance(&Frame::default()).unwrap();
            }
            let after = volume(&g, &points);
            let p = pressure(&sim);
            if sealed {
                assert!(
                    (p * after / (200. * before) - 1.).abs() < 1e-3,
                    "{p} {after}"
                );
            }
            let grown = (after / before).cbrt();
            // Tension p R / 2 in both directions, per length of the grown skin.
            let exact = 0.5 * p * radius * grown * grown / (1000. * (1. + 0.1));
            let strain = grown - 1.;
            assert!((strain / exact - 1.).abs() < 0.05, "{strain} {exact}");
            assert!(rms(&sim) < 2e-3, "{}", rms(&sim));
        }
    }

    /// Two flat strips on top of each other, sewn all around.
    fn pocket(material: Material, size: [f32; 2], cells: [usize; 2]) -> Garment {
        let [nx, ny] = cells;
        let (top, mut faces) = sheet(nx, ny, size, 0.);
        let n = top.len() as u32;
        let back: Vec<Face> = faces.iter().map(|f| f.map(|i| i + n)).collect();
        faces.extend(back);
        let points = [top.clone(), top].concat();
        let rim = (0..n).filter(|&i| {
            let (x, y) = (i as usize % (nx + 1), i as usize / (nx + 1));
            x == 0 || x == nx || y == 0 || y == ny
        });
        let pairs = rim.map(|i| [i, i + n]).collect();
        let mut g = Garment::new("pocket", points, faces, material);
        g.rest = Rest::Shape {
            positions: g.positions.clone(),
            warp: [0., 1., 0.],
        };
        g.seams = vec![Seam {
            pairs,
            start_frame: 0,
            frames: 0,
        }];
        g
    }

    #[test]
    fn a_long_pocket_blows_up_into_a_tube() {
        if !gpu() {
            return;
        }
        let (width, p) = (0.12, 500.);
        let heavy = Material {
            kg_m2: 40.,
            damping: [0.; 2],
            ..cotton()
        };
        let mut g = pocket(heavy, [width, 0.6], [16, 80]);
        g.chambers = chamber(&g, p, false);
        // Nothing in the cloth damps a tube that turns from oval to oval.
        let config = Config {
            damping: 3.,
            ..weightless()
        };
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        let mut points = vec![];
        for _ in 0..96 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        // The section half way along, all around.
        let row = |sheet: usize| (0..17).map(move |i| sheet * 17 * 81 + 40 * 17 + i);
        let ring: Vec<Vec3> = row(0)
            .chain(row(1).rev().skip(1).take(15))
            .map(|i| Vec3::from(points[i]))
            .collect();
        let around: f32 = (0..32).map(|k| ring[k].distance(ring[(k + 1) % 32])).sum();
        let center = ring.iter().sum::<Vec3>() / 32.;
        let radius = width / PI;
        // Tension p R around the tube, half of it along.
        let exact = p * radius * (1. - 0.5 * 0.1 * (3000f32 / 4000.).sqrt()) / 3000. / (1. - 0.01);
        let strain = around / (2. * width) - 1.;
        for p in &ring {
            let r = p.distance(center);
            assert!((r / radius - 1.).abs() < 0.05, "{r} {radius}");
        }
        assert!((strain / exact - 1.).abs() < 0.1, "{strain} {exact}");
    }

    fn rms(sim: &Simulation) -> f32 {
        let v = sim.velocity().unwrap();
        let sum = v
            .iter()
            .map(|v| Vec3::new(v[0], v[1], v[2]).length_squared());
        (sum.sum::<f32>() / v.len() as f32).sqrt()
    }

    #[test]
    fn a_light_quilted_pocket_fills_like_a_paper_bag() {
        if !gpu() {
            return;
        }
        let shell = Material {
            kg_m2: 0.08,
            ..cotton()
        };
        for sealed in [false, true] {
            let mut g = pocket(shell.clone(), [0.1, 0.1], [20, 20]);
            // Four millimetres of air at the start.
            for (i, p) in g.positions.iter_mut().enumerate() {
                let side = if i < 21 * 21 { 1. } else { -1. };
                let room = (0.05 - p[0].abs()) * (0.05 - p[1].abs()) / 0.0025;
                p[2] = 0.002 * side * room.max(0.).sqrt();
            }
            g.chambers = chamber(&g, 100., sealed);
            let own = |points: &[Point]| {
                let mut g = g.clone();
                g.triangles[800..].iter_mut().for_each(|f| f.swap(1, 2));
                volume(&g, points)
            };
            let config = Config {
                damping: 1.,
                ..weightless()
            };
            let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
            let mut points = vec![];
            for _ in 0..72 {
                points = sim.advance(&Frame::default()).unwrap();
            }
            // Volume of a square paper bag that cannot stretch, after Robin.
            let bag = 1e-3 * (1. / PI - 0.142 * (1. - 0.1));
            let (p, after) = (pressure(&sim), own(&points));
            if sealed {
                let before = own(&g.positions);
                assert!(
                    (p * after / (100. * before) - 1.).abs() < 5e-3,
                    "{p} {after}"
                );
                assert!((after / bag - 1.).abs() < 0.07, "{after} {bag}");
            } else {
                // The threads give a little under this load.
                assert!((1. ..1.15).contains(&(after / bag)), "{after} {bag}");
            }
            // What is left moves without any pressure too and halves with the length
            // of the substep: it is the error of the solver, not of the air.
            let center = points.iter().map(|p| Vec3::from(*p)).sum::<Vec3>() / 882.;
            let v = sim.velocity().unwrap();
            let still = (0..441).map(|i| {
                let v = Vec3::new(v[i][0], v[i][1], v[i][2]);
                v.dot((Vec3::from(points[i]) - center).normalize()).powi(2)
            });
            let flutter = (still.sum::<f32>() / 441.).sqrt();
            assert!(flutter < 0.03, "{flutter}");
        }
    }

    #[test]
    fn an_open_or_empty_chamber_is_an_error() {
        if !gpu() {
            return;
        }
        let refuse = |g: &Garment| {
            let sim = Simulation::new(weightless(), std::slice::from_ref(g), &[]);
            sim.err().unwrap()
        };
        let mut g = pocket(cotton(), [0.1, 0.1], [2, 2]);
        g.chambers = chamber(&g, 100., true);
        assert!(refuse(&g).contains("without air"), "{}", refuse(&g));
        g.chambers = chamber(&g, 100., false);
        g.seams[0].pairs.pop();
        assert!(refuse(&g).contains("open at edge"), "{}", refuse(&g));
        g.chambers[0].triangles.push(0);
        assert!(refuse(&g).contains("joins 3 triangles"), "{}", refuse(&g));
    }

    #[test]
    fn wind_air_and_sewing_repeat_to_the_bit() {
        if !gpu() {
            return;
        }
        let mut g = pocket(cotton(), [0.1, 0.2], [10, 20]);
        g.chambers = chamber(&g, 20., false);
        // A second pocket on a shorter side, sewn to the first while the wind blows.
        let mut far = g.clone();
        let n = g.positions.len() as u32;
        far.positions.iter_mut().for_each(|p| p[1] += 0.22);
        let last = |j: u32| 20 * 11 + j;
        g.positions.extend(&far.positions);
        g.triangles
            .extend(far.triangles.iter().map(|f| f.map(|i| i + n)));
        g.rest = Rest::Shape {
            positions: g.positions.clone(),
            warp: [0., 1., 0.],
        };
        let mut second = g.seams[0].clone();
        second.pairs.iter_mut().flatten().for_each(|i| *i += n);
        let join = Seam {
            pairs: (0..11).map(|j| [last(j), n + j]).collect(),
            start_frame: 1,
            frames: 6,
        };
        g.seams.extend([second, join]);
        let config = Config {
            damping: 0.5,
            wind: Wind {
                velocity: [2., 0.5, 3.],
                gust: 0.3,
                turbulence: 0.3,
                ..Default::default()
            },
            ..Default::default()
        };
        let run = || {
            let mut sim = Simulation::new(config.clone(), std::slice::from_ref(&g), &[]).unwrap();
            let mut bits = vec![];
            for _ in 0..12 {
                let points = sim.advance(&Frame::default()).unwrap();
                bits.extend(points.into_iter().flatten().map(f32::to_bits));
            }
            assert!(sim.open_seams().is_empty());
            bits
        };
        assert!(run() == run());
    }
}
