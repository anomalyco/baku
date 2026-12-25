//! Secondary motion: parts that carry a `SIM1` record are simulated over a
//! frame range and kept as displacements on disk.
//!
//! Cloth and strands share the XPBD cloth solver. A strand guide is a narrow
//! ribbon, which gives it bending, deforming roots and contact with moving
//! meshes. The rods of `ba-hair-gpu` hang from one rigid pose, so they cannot
//! follow a surface that deforms.

use super::bake_cache::{self, CachedPart, Layout, StrandMap, Writer};
use super::*;
use ba_cloth_gpu::{Fabric, Settings, Solver, Topology};
use ba_ext::eval_v3::{EvalAttribute, EvalCurves, EvalDomain, EvalMesh, EvalSim, SimKind};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;

const DEFAULT_GUIDES: u32 = 1024;
const DEFAULT_SUBSTEPS: u32 = 12;
const DEFAULT_THICKNESS: f32 = 0.003;
const PIN_COMPLIANCE: f32 = 1e-4;
/// Between strands of different groups, in squared extents of the set.
const GROUPS_APART: f32 = 100.;
/// Strand attribute whose value splits a set into groups that swing on their own.
const GROUP_ATTRIBUTE: &str = "sim_group";
const GRAVITY: Vec3 = Vec3::new(0., 0., -9.81);
/// Changes whenever equal inputs would give a different bake.
const SOLVER_VERSION: u32 = 2;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bake {
    pub path: String,
    pub key: u64,
    /// Digest of the state and channels over the range.
    pub inputs: u64,
    pub first: i32,
    pub last: i32,
}

/// Options of [`ba_actor_bake`]. Zeroed fields take their defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaActorBake {
    pub struct_size: u32,
    pub first: i32,
    pub last: i32,
    /// Frames simulated in the first pose before anything is recorded.
    pub settle: u32,
    /// Strands simulated per set; the others follow their neighbours. 0 takes
    /// what each part asks for.
    pub guides: u32,
    pub wind: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaActorBakeInfo {
    pub baked: u32,
    /// 1 while the state and channels over the range are the baked ones.
    pub current: u32,
    pub first: i32,
    pub last: i32,
    pub parts: u32,
    pub reserved: u32,
    pub bytes: u64,
}

fn points(values: &[[f32; 3]], world: Mat4) -> Vec<Vec3> {
    values.iter().map(|&p| world.transform_point3(p.into())).collect()
}

fn arrays(values: &[Vec3]) -> Vec<[f32; 3]> {
    values.iter().map(|v| v.to_array()).collect()
}

fn mix_log(a: f32, b: f32, t: f32) -> f32 {
    (a.ln() + (b.ln() - a.ln()) * t).exp()
}

fn triangles(mesh: &EvalMesh) -> Vec<[u32; 3]> {
    let topology = mesh.topology.as_ref().expect("a bake evaluates complete output");
    let mut out = Vec::new();
    let mut at = 0;
    for &size in &topology.face_sizes {
        let face = &topology.corner_verts[at..at + usize::from(size)];
        at += usize::from(size);
        out.extend((1..face.len() - 1).map(|i| [face[0], face[i], face[i + 1]]));
    }
    out
}

fn masses(rest: &[Vec3], faces: &[[u32; 3]], density: f32) -> Vec<f32> {
    let mut out = vec![0.; rest.len()];
    for face in faces {
        let [a, b, c] = face.map(|i| rest[i as usize]);
        let share = 0.5 * (b - a).cross(c - a).length() * density / 3.;
        face.iter().for_each(|&i| out[i as usize] += share);
    }
    out
}

/// The attachment weight that pulls a vertex to its target like a spring of
/// `hertz`, whatever the vertex weighs.
fn follow(hertz: f32, mass: f32, dt: f32) -> f32 {
    let blend = (TAU * hertz * dt).powi(2).min(0.5);
    let free = (1. - blend) * dt * dt / mass;
    blend * PIN_COMPLIANCE / (blend * PIN_COMPLIANCE + free)
}

fn pins<'a>(
    sim: &EvalSim,
    attributes: &'a [EvalAttribute],
    part: &str,
) -> DomResult<Option<&'a [f32]>> {
    if sim.pins.is_empty() {
        return Ok(None);
    }
    let found = attributes
        .iter()
        .find(|a| a.name == sim.pins && a.domain == EvalDomain::Point && a.components == 1)
        .ok_or_else(|| {
            fail(format!(
                "part '{part}' is pinned by '{}', which is not a float point attribute",
                sim.pins
            ))
        })?;
    if found.values.iter().any(|v| !(0. ..=1.).contains(v)) {
        return Err(fail(format!("pins '{}' leave 0..1", sim.pins)));
    }
    Ok(Some(&found.values))
}

struct Clock {
    fps: f32,
    wind: Vec3,
}

impl Clock {
    fn settings(&self, sim: &EvalSim, part: &str) -> DomResult<Settings> {
        let unit = 0. ..=1.;
        if !unit.contains(&sim.stiffness) || !unit.contains(&sim.damping) {
            return Err(fail(format!("part '{part}' needs stiffness and damping in 0..1")));
        }
        let thickness = if sim.thickness > 0. {
            sim.thickness
        } else {
            DEFAULT_THICKNESS
        };
        Ok(Settings {
            fps: self.fps,
            gravity: (GRAVITY * sim.gravity).to_array(),
            wind: self.wind.to_array(),
            damping: 0.2 + 12. * sim.damping * sim.damping,
            substeps: if sim.substeps == 0 {
                DEFAULT_SUBSTEPS
            } else {
                sim.substeps
            },
            thickness,
            self_distance: if sim.self_collide { thickness } else { 0. },
            pin_compliance: PIN_COMPLIANCE,
            speed_limit: 50.,
            budget_mb: 2048,
            ..Settings::default()
        })
    }
}

/// World-space triangles the simulated parts collide with.
#[derive(Default)]
struct Obstacles {
    points: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
}

impl Obstacles {
    fn add(&mut self, points: &[Vec3], faces: &[[u32; 3]]) {
        let start = self.points.len() as u32;
        self.points.extend(points.iter().map(|p| p.to_array()));
        self.faces.extend(faces.iter().map(|f| f.map(|i| i + start)));
    }
}

struct ClothPart {
    name: String,
    collider: bool,
    faces: Vec<[u32; 3]>,
    /// Vertices some face uses; the solver takes no loose ones.
    used: Vec<u32>,
    solver: Solver,
}

impl ClothPart {
    fn new(
        mesh: &EvalMesh,
        sim: &EvalSim,
        world: Mat4,
        clock: &Clock,
        obstacles: &Obstacles,
    ) -> DomResult<Self> {
        let named = |e: String| fail(format!("cannot simulate mesh '{}': {e}", mesh.name));
        let settings = clock.settings(sim, &mesh.name)?;
        let faces = triangles(mesh);
        let mut slot = vec![u32::MAX; mesh.positions.len()];
        let mut used = Vec::new();
        for &v in faces.iter().flatten() {
            if slot[v as usize] == u32::MAX {
                slot[v as usize] = used.len() as u32;
                used.push(v);
            }
        }
        let own: Vec<_> = faces.iter().map(|f| f.map(|v| slot[v as usize])).collect();
        let topology = mesh.topology.as_ref().expect("a bake evaluates complete output");
        let mut sides = Vec::new();
        let mut at = 0;
        for &size in &topology.face_sizes {
            let face = &topology.corner_verts[at..at + usize::from(size)];
            at += usize::from(size);
            sides.extend(face.iter().zip(face.iter().cycle().skip(1)).map(|(&a, &b)| {
                [slot[a as usize], slot[b as usize]]
            }));
        }
        let world_points = points(&mesh.positions, world);
        let rest: Vec<Vec3> = used.iter().map(|&v| world_points[v as usize]).collect();
        let fabric = Fabric {
            name: "extension",
            kg_m2: if sim.mass > 0. { sim.mass } else { 0.2 },
            stretch: 4e-5,
            shear: mix_log(2e-3, 3e-4, sim.stiffness),
            bend: mix_log(2e4, 2e2, sim.stiffness),
            drag: 1.1,
            lift: 0.12,
            friction: sim.friction.max(0.),
        };
        let mass = masses(&rest, &own, fabric.kg_m2);
        let dt = 1. / (settings.fps * settings.substeps as f32);
        let held = pins(sim, &mesh.attributes, &mesh.name)?;
        let weights: Vec<f32> = used
            .iter()
            .zip(&mass)
            .map(|(&v, &mass)| match held.map_or(0., |p| p[v as usize]) {
                0. => 0.,
                pin if pin >= 0.999 => 1.,
                pin => follow(10. * pin, mass, dt),
            })
            .collect();
        let topology =
            Topology::new(&arrays(&rest), &own, &sides, &weights, fabric).map_err(named)?;
        let solver = Solver::new(topology, settings, &obstacles.points, &obstacles.faces)
            .map_err(named)?;
        Ok(Self {
            name: mesh.name.clone(),
            collider: mesh.collider,
            faces,
            used,
            solver,
        })
    }

    /// The whole mesh in world space, simulated.
    fn advance(&mut self, base: &[Vec3], obstacles: &Obstacles) -> DomResult<Vec<Vec3>> {
        let targets: Vec<_> = self.used.iter().map(|&v| base[v as usize].to_array()).collect();
        let moved = self
            .solver
            .advance(&targets, &obstacles.points)
            .map_err(|e| fail(format!("cannot simulate mesh '{}': {e}", self.name)))?;
        let mut out = base.to_vec();
        for (&v, p) in self.used.iter().zip(moved) {
            out[v as usize] = p.into();
        }
        Ok(out)
    }
}

/// Evenly spaced points along a polyline.
fn resample(line: &[Vec3], keys: usize) -> Vec<Vec3> {
    let mut lengths = vec![0.];
    for w in line.windows(2) {
        lengths.push(lengths[lengths.len() - 1] + w[0].distance(w[1]));
    }
    let total = lengths[lengths.len() - 1];
    let mut k = 0;
    (0..keys)
        .map(|i| {
            let at = total * i as f32 / (keys - 1) as f32;
            while k + 2 < line.len() && lengths[k + 1] < at {
                k += 1;
            }
            let span = lengths[k + 1] - lengths[k];
            let t = if span > 0. { (at - lengths[k]) / span } else { 0. };
            line[k].lerp(line[k + 1], t.clamp(0., 1.))
        })
        .collect()
}

/// Spread guides over the strands by root position and direction, and give
/// every strand its three nearest. Strands of different groups move apart, so
/// they share guides only when their own group has too few.
fn choose_guides(
    points: &[Vec3],
    offsets: &[u32],
    groups: Option<&[f32]>,
    wanted: usize,
) -> (Vec<u32>, Vec<[(u32, f32); 3]>) {
    let count = offsets.len() - 1;
    if count <= wanted {
        let own = (0..count as u32).map(|i| [(i, 1.), (i, 0.), (i, 0.)]).collect();
        return ((0..count as u32).collect(), own);
    }
    // Roots that grow apart, as along a parting, should not share guides.
    let features: Vec<[Vec3; 2]> = offsets
        .windows(2)
        .map(|w| {
            let strand = &points[w[0] as usize..w[1] as usize];
            [strand[0], (strand[strand.len() / 2] - strand[0]) * 0.5]
        })
        .collect();
    let extent = |k: usize| {
        let (low, high) = features.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), f| {
            (l.min(f[k]), h.max(f[k]))
        });
        low.distance_squared(high)
    };
    let gap = GROUPS_APART * (extent(0) + extent(1));
    let distance = |a: usize, b: usize| {
        let ([p, d], [q, e]) = (features[a], features[b]);
        let apart = groups.is_some_and(|g| g[a] != g[b]);
        p.distance_squared(q) + d.distance_squared(e) + if apart { gap } else { 0. }
    };
    let mut nearest = vec![[(0u32, f32::INFINITY); 3]; count];
    let mut guides = Vec::with_capacity(wanted);
    let mut next = 0;
    while guides.len() < wanted {
        let id = guides.len() as u32;
        guides.push(next as u32);
        for (strand, best) in nearest.iter_mut().enumerate() {
            let d = distance(strand, next);
            if d < best[2].1 {
                best[2] = (id, d);
                best.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
        }
        let far = nearest.iter().enumerate().max_by(|a, b| a.1[0].1.total_cmp(&b.1[0].1));
        let Some((strand, best)) = far else { break };
        if best[0].1 == 0. {
            break;
        }
        next = strand;
    }
    for best in &mut nearest {
        let mut total = 0.;
        for (guide, d) in best.iter_mut() {
            *d = if d.is_finite() { 1. / (*d + 1e-10) } else { 0. };
            if *d == 0. {
                *guide = 0;
            }
            total += *d;
        }
        best.iter_mut().for_each(|b| b.1 /= total);
    }
    (guides, nearest)
}

struct StrandPart {
    name: String,
    guides: Vec<u32>,
    keys: usize,
    half: f32,
    /// Direction across each guide's root and its root tangent, last frame.
    across: Vec<(Vec3, Vec3)>,
    /// How far each target is raised so the authored shape is at rest.
    lift: Vec<Vec3>,
    offsets: Vec<u32>,
    solver: Solver,
}

impl StrandPart {
    fn centres(
        points: &[Vec3],
        offsets: &[u32],
        guides: &[u32],
        keys: usize,
    ) -> Vec<Vec3> {
        guides
            .iter()
            .flat_map(|&g| {
                let range = offsets[g as usize] as usize..offsets[g as usize + 1] as usize;
                resample(&points[range], keys)
            })
            .collect()
    }

    /// Two vertices per key, carried along the guide without twisting.
    fn ribbon(centres: &[Vec3], keys: usize, half: f32, across: &mut [(Vec3, Vec3)]) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(centres.len() * 2);
        for (line, (side, root)) in centres.chunks_exact(keys).zip(across) {
            let resting = *root;
            let tangent = |k: usize| {
                let k = k.min(keys - 2);
                (line[k + 1] - line[k]).normalize_or(resting)
            };
            let mut previous = tangent(0);
            let mut rung = Quat::from_rotation_arc(resting, previous) * *side;
            rung = rung.reject_from(previous).normalize_or(previous.any_orthonormal_vector());
            (*side, *root) = (rung, previous);
            for (k, &p) in line.iter().enumerate() {
                let direction = tangent(k);
                rung = Quat::from_rotation_arc(previous, direction) * rung;
                previous = direction;
                out.extend([p - rung * half, p + rung * half]);
            }
        }
        out
    }

    fn new(
        curves: &EvalCurves,
        sim: &EvalSim,
        world: Mat4,
        clock: &Clock,
        wanted: usize,
        obstacles: &Obstacles,
    ) -> DomResult<(Self, StrandMap)> {
        let named = |e: String| fail(format!("cannot simulate strands '{}': {e}", curves.name));
        // Hair is damped by the hair around it, which travels with the body.
        let settings = Settings { follow: 1., ..clock.settings(sim, &curves.name)? };
        let topology = curves.topology.as_ref().expect("a bake evaluates complete output");
        let offsets = &topology.offsets;
        if offsets.len() < 2 {
            return Err(named("there are none".into()));
        }
        let base = points(&curves.positions, world);
        let wanted = [wanted as u32, sim.guides, DEFAULT_GUIDES].into_iter().find(|&n| n > 0);
        let groups = curves
            .attributes
            .iter()
            .find(|a| a.name == GROUP_ATTRIBUTE && a.domain == EvalDomain::Strand && a.components == 1);
        let (guides, weights) = choose_guides(
            &base,
            offsets,
            groups.map(|a| &a.values[..]),
            wanted.unwrap_or(DEFAULT_GUIDES) as usize,
        );
        let most = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(2);
        let keys = most.clamp(8, 32) as usize;
        let centres = Self::centres(&base, offsets, &guides, keys);
        let segments = centres.len() - guides.len();
        let segment = centres
            .chunks_exact(keys)
            .flat_map(|line| line.windows(2))
            .map(|w| w[0].distance(w[1]))
            .sum::<f32>()
            / segments as f32;
        let half = 0.25 * segment;
        let mut across: Vec<_> = centres
            .chunks_exact(keys)
            .map(|line| {
                let root = (line[1] - line[0]).normalize_or(Vec3::Z);
                (root.any_orthonormal_vector(), root)
            })
            .collect();
        let rest = Self::ribbon(&centres, keys, half, &mut across);
        let mut faces = Vec::with_capacity(segments * 2);
        let mut sides = Vec::with_capacity(segments * 4);
        for guide in 0..guides.len() {
            for k in 0..keys - 1 {
                let a = 2 * (guide * keys + k) as u32;
                let [b, c, d] = [a + 1, a + 2, a + 3];
                faces.extend([[a, b, d], [a, d, c]]);
                sides.extend([[a, b], [a, c], [b, d], [c, d]]);
            }
        }
        // Only the ratio of rigidity to mass shapes the motion. That of a
        // 70 micron keratin fibre is 7e-4 m4/s2; stiffness spans two decades.
        let density = 0.2 * if sim.mass > 0. { sim.mass / 1300. } else { 1. };
        let ratio = 7e-4 * 10f32.powf(2. * sim.stiffness - 1.);
        let fabric = Fabric {
            name: "extension",
            kg_m2: density,
            stretch: 4e-5,
            shear: 4e-4,
            bend: (segment / (ratio * density * 2. * half)).min(1e9),
            drag: 0.3,
            lift: 0.,
            friction: sim.friction.max(0.),
        };
        let mass = masses(&rest, &faces, density);
        let dt = 1. / (settings.fps * settings.substeps as f32);
        let held = pins(sim, &curves.attributes, &curves.name)?;
        let down = Vec3::from(settings.gravity);
        let mut lift = Vec::with_capacity(centres.len());
        let mut holds = Vec::with_capacity(rest.len());
        for (guide, line) in guides.iter().zip(centres.chunks_exact(keys)) {
            let own = offsets[*guide as usize] as usize..offsets[*guide as usize + 1] as usize;
            let mut reach = 0.;
            for k in 0..keys {
                let t = k as f32 / (keys - 1) as f32;
                if k > 0 {
                    reach += line[k].distance(line[k - 1]);
                }
                let pin = match held {
                    Some(values) => {
                        let values = &values[own.clone()];
                        let x = t * (values.len() - 1) as f32;
                        let i = (x as usize).min(values.len() - 2);
                        values[i] + (values[i + 1] - values[i]) * (x - i as f32)
                    }
                    // Two fixed keys hold where a strand grows and which way.
                    None => f32::from(k < 2),
                };
                if pin >= 0.999 {
                    lift.push(Vec3::ZERO);
                    holds.extend([1.; 2]);
                    continue;
                }
                let shape = 8. * sim.stiffness.powf(1.5) * (1.4 - 0.7 * t);
                let hertz = shape.max(10. * pin);
                if hertz <= 0. {
                    lift.push(Vec3::ZERO);
                    holds.extend([0.; 2]);
                    continue;
                }
                let sag = down.length() / (TAU * hertz).powi(2);
                lift.push(-down.normalize_or_zero() * sag.min(0.5 * reach));
                let at = holds.len();
                holds.extend([follow(hertz, mass[at], dt), follow(hertz, mass[at + 1], dt)]);
            }
        }
        let shape = Topology::new(&arrays(&rest), &faces, &sides, &holds, fabric).map_err(named)?;
        let solver =
            Solver::new(shape, settings, &obstacles.points, &obstacles.faces).map_err(named)?;
        let map = StrandMap {
            offsets: offsets.clone(),
            guides: guides.len() as u32,
            keys: keys as u32,
            weights,
        };
        let part = Self {
            name: curves.name.clone(),
            guides,
            keys,
            half,
            across,
            lift,
            offsets: offsets.clone(),
            solver,
        };
        Ok((part, map))
    }

    /// World displacement of every guide key from the evaluated pose.
    fn advance(&mut self, base: &[Vec3], obstacles: &Obstacles) -> DomResult<Vec<Vec3>> {
        let centres = Self::centres(base, &self.offsets, &self.guides, self.keys);
        let mut targets = Self::ribbon(&centres, self.keys, self.half, &mut self.across);
        for (pair, &lift) in targets.as_chunks_mut::<2>().0.iter_mut().zip(&self.lift) {
            pair[0] += lift;
            pair[1] += lift;
        }
        let moved = self
            .solver
            .advance(&arrays(&targets), &obstacles.points)
            .map_err(|e| fail(format!("cannot simulate strands '{}': {e}", self.name)))?;
        Ok(moved
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&centres)
            .map(|(pair, &base)| (Vec3::from(pair[0]) + Vec3::from(pair[1])) * 0.5 - base)
            .collect())
    }
}

fn obstacles(output: &EvalOutput, world: Mat4) -> Obstacles {
    let mut out = Obstacles::default();
    for mesh in output.meshes.iter().filter(|m| m.collider && m.sim.is_none()) {
        out.add(&points(&mesh.positions, world), &triangles(mesh));
    }
    out
}

fn mesh_named<'a>(output: &'a EvalOutput, name: &str) -> DomResult<&'a EvalMesh> {
    output
        .meshes
        .iter()
        .find(|m| m.name == name)
        .ok_or_else(|| fail(format!("mesh '{name}' disappears during the bake")))
}

struct Take {
    cloth: Vec<ClothPart>,
    strands: Vec<StrandPart>,
    parts: Vec<CachedPart>,
    hits_cloth: bool,
}

impl Take {
    fn new(output: &EvalOutput, world: Mat4, clock: &Clock, wanted: usize) -> DomResult<Self> {
        let mut solid = obstacles(output, world);
        let (mut cloth, mut strands, mut parts) = (Vec::new(), Vec::new(), Vec::new());
        for mesh in &output.meshes {
            let Some(sim) = &mesh.sim else { continue };
            if sim.kind != SimKind::Cloth {
                return Err(fail(format!("mesh '{}' can only be simulated as cloth", mesh.name)));
            }
            cloth.push(ClothPart::new(mesh, sim, world, clock, &solid)?);
            parts.push(CachedPart {
                name: mesh.name.clone(),
                points: mesh.positions.len() as u32,
                topology: mesh.topology_hash,
                samples: mesh.positions.len() as u32,
                strands: None,
            });
        }
        // Strands meet the simulated cloth, not only its evaluated pose.
        let hits_cloth = cloth.iter().any(|c| c.collider);
        for part in cloth.iter().filter(|c| c.collider) {
            solid.add(&points(&mesh_named(output, &part.name)?.positions, world), &part.faces);
        }
        for curves in &output.curves {
            let Some(sim) = &curves.sim else { continue };
            if sim.kind != SimKind::Strands {
                return Err(fail(format!(
                    "curves '{}' can only be simulated as strands",
                    curves.name
                )));
            }
            let (part, map) = StrandPart::new(curves, sim, world, clock, wanted, &solid)?;
            parts.push(CachedPart {
                name: curves.name.clone(),
                points: curves.positions.len() as u32,
                topology: curves.topology_hash,
                samples: map.guides * map.keys,
                strands: Some(map),
            });
            strands.push(part);
        }
        if parts.is_empty() {
            return Err(fail("no part of this actor asks to be simulated (SIM1)"));
        }
        Ok(Self {
            cloth,
            strands,
            parts,
            hits_cloth,
        })
    }

    fn launch(&mut self) {
        self.cloth.iter_mut().for_each(|c| c.solver.launch());
        self.strands.iter_mut().for_each(|s| s.solver.launch());
    }

    /// One frame of displacements in the entity's space.
    fn advance(&mut self, output: &EvalOutput, world: Mat4) -> DomResult<Vec<Vec3>> {
        let mut solid = obstacles(output, world);
        let mut out = Vec::new();
        let mut draped = Obstacles::default();
        for part in &mut self.cloth {
            let base = points(&mesh_named(output, &part.name)?.positions, world);
            let moved = part.advance(&base, &solid)?;
            out.extend(moved.iter().zip(&base).map(|(p, b)| *p - *b));
            if part.collider {
                draped.add(&moved, &part.faces);
            }
        }
        if self.hits_cloth {
            let start = solid.points.len() as u32;
            solid.points.extend(draped.points);
            solid.faces.extend(draped.faces.iter().map(|f| f.map(|i| i + start)));
        }
        for part in &mut self.strands {
            let curves = output
                .curves
                .iter()
                .find(|c| c.name == part.name)
                .filter(|c| c.topology.as_ref().is_some_and(|t| t.offsets == part.offsets))
                .ok_or_else(|| {
                    fail(format!("strands '{}' change their layout during the bake", part.name))
                })?;
            out.extend(part.advance(&points(&curves.positions, world), &solid)?);
        }
        let back = world.inverse();
        if !back.is_finite() {
            return Err(fail("the actor is scaled to nothing"));
        }
        out.iter_mut().for_each(|d| *d = back.transform_vector3(*d));
        Ok(out)
    }
}

/// The evaluator's inputs over a range, without moving the scene.
fn range_digest(
    engine: &NativeEngine,
    object: Handle,
    binding: &Binding,
    range: std::ops::RangeInclusive<i32>,
) -> DomResult<u64> {
    let actor = describe(&binding.eval_id)?;
    let mut hash = blake3::Hasher::new();
    for frame in range {
        let request = request(
            engine.document(),
            engine.value(object)?,
            binding,
            &actor,
            frame as f32,
        )?;
        hash.update(&request.key.to_le_bytes());
    }
    Ok(u64::from_le_bytes(hash.finalize().as_bytes()[..8].try_into().unwrap()))
}

fn simulate(
    ctx: &mut EngineCtx<'_>,
    entity: &str,
    options: &BaActorBake,
    path: Option<String>,
) -> DomResult<Bake> {
    let object = ctx.engine.find(Kind::Object, entity)?;
    let binding = read_binding(ctx.engine, object)?
        .ok_or_else(|| fail(format!("'{entity}' is not a bound actor")))?;
    let actor = describe(&binding.eval_id)?;
    let inputs = range_digest(ctx.engine, object, &binding, options.first..=options.last)?;
    let folder = match &path {
        Some(path) => match std::path::Path::new(path).parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_owned(),
            _ => std::path::PathBuf::from("."),
        },
        None => ba_protocol::platform::runtime_dir().join("motion"),
    };
    let mut hash = blake3::Hasher::new();
    hash.update(&SOLVER_VERSION.to_le_bytes());
    hash.update(&inputs.to_le_bytes());
    for v in [options.first, options.last, options.settle as i32, options.guides as i32] {
        hash.update(&v.to_le_bytes());
    }
    options.wind.iter().for_each(|v| {
        hash.update(&v.to_le_bytes());
    });
    let mut state: Option<(Take, Writer)> = None;
    for frame in options.first..=options.last {
        ctx.engine.frame_set(frame)?;
        let world = ctx.world_matrix(object);
        world.to_cols_array().iter().for_each(|v| {
            hash.update(&v.to_le_bytes());
        });
        let request = request(
            ctx.engine.document(),
            ctx.engine.value(object)?,
            &binding,
            &actor,
            frame as f32,
        )?;
        let output = Round::new(Need::Scene).evaluate(&binding.eval_id, &request, &[])?;
        let displacement;
        let (_, writer) = if let Some(state) = &mut state {
            displacement = state.0.advance(&output, world)?;
            state
        } else {
            let clock = Clock {
                fps: request.fps,
                wind: options.wind.into(),
            };
            let mut take = Take::new(&output, world, &clock, options.guides as usize)?;
            let layout = Layout {
                key: 0,
                first: options.first,
                frames: options.last.abs_diff(options.first) + 1,
                parts: take.parts.clone(),
            };
            let mut still = vec![Vec3::ZERO; take.parts.iter().map(|p| p.samples as usize).sum()];
            for _ in 0..options.settle {
                still = take.advance(&output, world)?;
            }
            // A take may begin in the middle of a stride. Unsettled strands have
            // yet to be raised to their rest, which would count as speed.
            if options.settle > 0 {
                take.launch();
            }
            displacement = still;
            state.insert((take, Writer::new(&folder, layout)?))
        };
        writer.frame(&displacement)?;
    }
    let (_, writer) = state.expect("a range holds at least one frame");
    let key = u64::from_le_bytes(hash.finalize().as_bytes()[..8].try_into().unwrap()).max(1);
    let path = match path {
        Some(path) => std::path::absolute(&path).map_err(|e| fail(format!("'{path}': {e}")))?,
        None => folder.join(format!("{key:016x}.bsc")),
    };
    writer.publish(&path, key)?;
    let path = path
        .into_os_string()
        .into_string()
        .map_err(|p| fail(format!("bake path {p:?} is not UTF-8")))?;
    Ok(Bake {
        path,
        key,
        inputs,
        first: options.first,
        last: options.last,
    })
}

/// Add an actor's bake to an evaluated pose.
pub(super) fn displace(
    binding: &Binding,
    output: Arc<EvalOutput>,
    frame: f32,
) -> DomResult<Arc<EvalOutput>> {
    let Some(bake) = &binding.bake else {
        return Ok(output);
    };
    let cache = bake_cache::open(&bake.path, bake.key)?;
    let mut moved = (*output).clone();
    cache.apply(&mut moved, frame)?;
    Ok(Arc::new(moved))
}

/// Forget a bake whose parts an edit has reshaped; any other edit keeps it.
pub(super) fn drop_misfit(ctx: &mut EngineCtx<'_>, entity: &str) -> Result {
    let (object, mut binding) = bound(ctx, entity)?;
    let Some(bake) = &binding.bake else {
        return Ok(());
    };
    let cache = bake_cache::open(&bake.path, bake.key).map_err(shim_err)?;
    let actor = describe(&binding.eval_id).map_err(shim_err)?;
    let time = ctx.engine.frame() as f32 + ctx.engine.subframe();
    let value = ctx.engine.value(object).map_err(shim_err)?;
    let request =
        request(ctx.engine.document(), value, &binding, &actor, time).map_err(shim_err)?;
    let output = Round::new(Need::Scene)
        .evaluate(&binding.eval_id, &request, &[])
        .map_err(shim_err)?;
    if cache.fits(&output).is_err() {
        binding.bake = None;
        write_binding(ctx.engine, object, &binding).map_err(shim_err)?;
    }
    Ok(())
}

/// Simulate the parts that ask for it over a frame range and play the result
/// back from then on. Runs to completion; the scene keeps its frame.
///
/// # Safety
/// entity is NUL-terminated UTF-8. options points to a readable `BaActorBake`
/// whose struct_size is set. path is null or NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_bake(
    scene: u64,
    entity: *const c_char,
    options: *const BaActorBake,
    path: *const c_char,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        install_actors();
        let entity = unsafe { text(entity)? };
        let options = pointer(options.cast_mut())?;
        if unsafe { (&raw const (*options.as_ptr()).struct_size).read() } as usize
            != size_of::<BaActorBake>()
        {
            return Err(invalid("BaActorBake has an unknown size"));
        }
        let options = unsafe { options.read() };
        if options.last < options.first {
            return Err(invalid("a bake ends before it starts"));
        }
        engine::check_finite3(options.wind, "wind")?;
        let path = if path.is_null() {
            None
        } else {
            Some(unsafe { text(path)? }).filter(|p| !p.is_empty())
        };
        engine::with_engine(scene, |ctx| {
            let (object, mut binding) = bound(ctx, &entity)?;
            let previous = binding.bake.take();
            write_binding(ctx.engine, object, &binding).map_err(shim_err)?;
            let (frame, subframe) = (ctx.engine.frame(), ctx.engine.subframe());
            let outcome = simulate(ctx, &entity, &options, path);
            let failed = outcome.as_ref().err().map(|e| e.message.clone());
            // The parts, channels and frame are as before; only the bake changes.
            let restored = read_binding(ctx.engine, object).and_then(|current| {
                let mut current = current.ok_or_else(|| fail("the actor was unbound"))?;
                current.bake = outcome.ok().or(previous);
                current.applied = 0;
                write_binding(ctx.engine, object, &current)?;
                ctx.engine.frame_set_subframe(frame, subframe)?;
                ctx.engine.refresh_frame_data()
            });
            ctx.mark_edited();
            match (failed, restored) {
                (Some(error), _) => Err(crate::engine(format!("actor '{entity}': {error}"))),
                (None, restored) => restored.map_err(shim_err),
            }
        })
    })
}

/// Return to the evaluator's own motion. The file is left in place for undo.
///
/// # Safety
/// entity is NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_bake_clear(scene: u64, entity: *const c_char) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        install_actors();
        let entity = unsafe { text(entity)? };
        engine::with_engine(scene, |ctx| {
            let (object, mut binding) = bound(ctx, &entity)?;
            if binding.bake.take().is_none() {
                return Ok(());
            }
            write_binding(ctx.engine, object, &binding).map_err(shim_err)?;
            ctx.engine.refresh_frame_data().map_err(shim_err)?;
            ctx.mark_edited();
            Ok(())
        })
    })
}

/// # Safety
/// entity is NUL-terminated UTF-8; out is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_bake_info(
    scene: u64,
    entity: *const c_char,
    out: *mut BaActorBakeInfo,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let out = pointer(out)?;
        let entity = unsafe { text(entity)? };
        let info = engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            let Some(bake) = &binding.bake else {
                return Ok(BaActorBakeInfo::default());
            };
            let cache = bake_cache::open(&bake.path, bake.key).map_err(shim_err)?;
            let inputs = range_digest(ctx.engine, object, &binding, bake.first..=bake.last)
                .map_err(shim_err)?;
            Ok(BaActorBakeInfo {
                baked: 1,
                current: u32::from(inputs == bake.inputs),
                first: bake.first,
                last: bake.last,
                parts: cache.layout.parts.len() as u32,
                reserved: 0,
                bytes: cache.bytes(),
            })
        })?;
        unsafe { out.write(info) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guides_cover_the_strands_and_weights_sum_to_one() {
        let mut points = Vec::new();
        let mut offsets = vec![0];
        for i in 0..100 {
            let root = Vec3::new((i % 10) as f32, (i / 10) as f32, 0.);
            points.extend([root, root + Vec3::Z * 0.5, root + Vec3::Z]);
            offsets.push(points.len() as u32);
        }
        let (guides, weights) = choose_guides(&points, &offsets, None, 12);
        assert_eq!(guides.iter().collect::<HashSet<_>>().len(), 12);
        for (strand, w) in weights.iter().enumerate() {
            assert!((w.iter().map(|w| w.1).sum::<f32>() - 1.).abs() < 1e-5);
            let near = points[guides[w[0].0 as usize] as usize * 3];
            assert!(near.distance(points[strand * 3]) < 4.);
        }
        let (all, own) = choose_guides(&points, &offsets, None, 100);
        assert_eq!((all.len(), own[42][0]), (100, (42, 1.)));
        let groups: Vec<f32> = (0..100).map(|i| (i % 7 == 0) as u32 as f32).collect();
        let (guides, weights) = choose_guides(&points, &offsets, Some(&groups), 12);
        for (strand, w) in weights.iter().enumerate() {
            let foreign = w.iter().filter(|w| groups[guides[w.0 as usize] as usize] != groups[strand]);
            assert!(foreign.map(|w| w.1).sum::<f32>() < 0.02, "strand {strand}: {w:?}");
        }
    }

    #[test]
    fn resampling_keeps_ends_and_spacing() {
        let line = [Vec3::ZERO, Vec3::X, Vec3::X * 4.];
        let even = resample(&line, 5);
        assert_eq!((even[0], even[4]), (line[0], line[2]));
        assert!(even.windows(2).all(|w| (w[0].distance(w[1]) - 1.).abs() < 1e-6));
    }

    #[test]
    fn attachment_strength_does_not_depend_on_mass() {
        let dt = 1. / 288.;
        for mass in [1e-7, 1e-4] {
            let pin = follow(3., mass, dt);
            let pull = pin * dt * dt / mass;
            let blend = pull / (pull + PIN_COMPLIANCE * (1. - pin));
            assert!((blend - (TAU * 3. * dt).powi(2)).abs() < 1e-4, "{blend}");
        }
    }
}
