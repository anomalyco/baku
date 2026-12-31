//! Secondary motion: parts that carry a `SIM1` record are simulated over a
//! frame range and kept as displacements on disk.
//!
//! Cloth uses the XPBD cloth solver (`ba-cloth-gpu`); `SIM1` strands use the
//! exact same coupled Cosserat solver (`ba-hair-gpu`) as `ba_scene_hair_groom`,
//! `ba_scene_hair_settle`, and `ba_hair_settle_raw`, driven by per-guide
//! kinematic root frames and deforming BVH mesh colliders.

use super::bake_cache::{self, CachedPart, Layout, PartKind, StrandMap, Writer, centroid};
use super::*;
use ba_cloth_gpu::softbody::{Cage, Material as SoftMaterial, SoftSolver};
use ba_cloth_gpu::{Fabric, Settings, Solver, Topology};
use ba_data_abi::ext::eval_v3::{
    EvalAttribute, EvalCurves, EvalDomain, EvalLinkJoint, EvalLinkKind, EvalMesh, EvalSim,
    EvalSolid, SimKind,
};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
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
const SOLVER_VERSION: u32 = 5;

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
            budget_mb: u32::MAX,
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
    offsets: Vec<u32>,
    /// Per-guide-key pin weight in `[0, 1]` (length `guides.len() * keys`).
    /// `>= 0.999` hard-pins the key to the evaluated pose (buns, hair ties, ponytails);
    /// `(0, 0.999)` applies a smooth exponential hold toward the evaluated pose.
    pin_weights: Vec<f32>,
    has_pins: bool,
    /// Rest edge lengths per guide (length `guides.len() * (keys - 1)`).
    rest_lens: Vec<f32>,
    /// Optional per-guide scalp/body triangle binding so root roll turns with the skin.
    root_skin: Vec<Option<ba_hair_gpu::SurfaceBinding>>,
    skin_mesh: Option<ba_hair_gpu::SkinMesh>,
    /// Last-frame root orientation per guide strand.
    root_quats: Vec<Quat>,
    prev_centres: Vec<Vec3>,
    last_points: Vec<[f32; 3]>,
    last_vels: Vec<[f32; 3]>,
    last_quats: Vec<[f32; 4]>,
    fps: f32,
    launch: bool,
    colliders: ba_hair_gpu::Colliders,
    solver: crate::dynamics::AnyGroomSolver,
}

impl StrandPart {
    fn centres(points: &[Vec3], offsets: &[u32], guides: &[u32], keys: usize) -> Vec<Vec3> {
        guides
            .iter()
            .flat_map(|&g| {
                let range = offsets[g as usize] as usize..offsets[g as usize + 1] as usize;
                resample(&points[range], keys)
            })
            .collect()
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
        let unit = 0. ..=1.;
        if !unit.contains(&sim.stiffness) || !unit.contains(&sim.damping) {
            return Err(fail(format!(
                "part '{}' needs stiffness and damping in 0..1",
                curves.name
            )));
        }
        let topology = curves.topology.as_ref().expect("a bake evaluates complete output");
        let offsets = &topology.offsets;
        if offsets.len() < 2 {
            return Err(named("there are none".into()));
        }
        let held = pins(sim, &curves.attributes, &curves.name)?;
        let base = points(&curves.positions, world);
        let wanted = [wanted as u32, sim.guides, DEFAULT_GUIDES].into_iter().find(|&n| n > 0);
        let groups = curves.attributes.iter().find(|a| {
            a.name == GROUP_ATTRIBUTE && a.domain == EvalDomain::Strand && a.components == 1
        });
        let (guides, weights) = choose_guides(
            &base,
            offsets,
            groups.map(|a| &a.values[..]),
            wanted.unwrap_or(DEFAULT_GUIDES) as usize,
        );
        let most = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(2);
        let keys = most.max(8) as usize;
        let centres = Self::centres(&base, offsets, &guides, keys);

        let mut g_offsets = Vec::with_capacity(guides.len() + 1);
        let mut g_points = Vec::with_capacity(centres.len());
        let mut g_radii = Vec::with_capacity(centres.len());
        let mut pin_weights = Vec::with_capacity(centres.len());
        let mut rest_lens = Vec::with_capacity(guides.len() * (keys - 1));
        let mut last_quats = Vec::with_capacity(guides.len() * (keys - 1));
        let mut root_quats = Vec::with_capacity(guides.len());
        let mut root_pin_sum = 0.0f32;
        let mut has_pins = false;
        g_offsets.push(0);
        for (&g, line) in guides.iter().zip(centres.chunks_exact(keys)) {
            let own = offsets[g as usize] as usize..offsets[g as usize + 1] as usize;
            let t0 = (line[1] - line[0]).normalize_or(Vec3::NEG_Z);
            let q0 = ba_hair_gpu::transport(Quat::IDENTITY, t0);
            root_quats.push(q0);
            let mut pq = q0;
            for k in 0..keys - 1 {
                rest_lens.push(line[k].distance(line[k + 1]).max(1e-7));
                let tk = (line[k + 1] - line[k]).normalize_or(pq * Vec3::Z);
                pq = ba_hair_gpu::transport(pq, tk);
                last_quats.push(pq.to_array());
            }
            if let Some(vals) = held {
                let s = &vals[own.clone()];
                root_pin_sum += s.get(1).copied().unwrap_or(s[0]);
            } else {
                root_pin_sum += 1.0;
            }
            for (k, &p) in line.iter().enumerate() {
                g_points.push(p.to_array());
                let u = k as f32 / (keys - 1) as f32;
                let pin = match held {
                    Some(vals) => {
                        let s = &vals[own.clone()];
                        let x = u * (s.len() - 1) as f32;
                        let i = (x as usize).min(s.len().saturating_sub(2));
                        let v = if s.len() >= 2 {
                            s[i] + (s[i + 1] - s[i]) * (x - i as f32)
                        } else {
                            s[0]
                        };
                        if k == 0 { 1.0 } else { v.clamp(0.0, 1.0) }
                    }
                    None => f32::from(k == 0),
                };
                if k > 0 && pin > 0.0 {
                    has_pins = true;
                }
                pin_weights.push(pin);
                let r = match &curves.radii {
                    Some(rs) if rs.len() == curves.positions.len() => {
                        let s = &rs[own.clone()];
                        let x = u * (s.len() - 1) as f32;
                        let i = (x as usize).min(s.len().saturating_sub(2));
                        let v = if s.len() >= 2 {
                            s[i] + (s[i + 1] - s[i]) * (x - i as f32)
                        } else {
                            s[0]
                        };
                        if v.is_finite() && v > 0.0 { v } else { 35e-6 }
                    }
                    _ => 35e-6,
                };
                g_radii.push(r);
            }
            g_offsets.push(g_points.len() as u32);
        }

        let mut groom = ba_hair_gpu::Groom::new(g_offsets, g_points, g_radii)
            .map_err(|e| named(e.to_string()))?;
        let thickness = if sim.thickness > 0. {
            sim.thickness
        } else {
            DEFAULT_THICKNESS
        };
        let root_stiffness = (root_pin_sum / guides.len().max(1) as f32).clamp(0.0, 1.0);
        let mu_s = sim.friction.max(0.0);
        // Real human keratin (~3 GPa at stiffness = 0.5); spans two decades across 0..=1.
        let young_modulus = 3.0e9 * 10f32.powf(2.0 * sim.stiffness - 1.0);
        let settings = ba_hair_gpu::GroomSettings {
            fps: clock.fps,
            substeps: if sim.substeps == 0 {
                DEFAULT_SUBSTEPS
            } else {
                sim.substeps
            },
            iterations: 6,
            gravity: (GRAVITY * sim.gravity).to_array(),
            wind: clock.wind.to_array(),
            root_stiffness,
            stiffness_taper: 1.0,
            damping: 0.2 + 12.0 * sim.damping * sim.damping,
            density: if sim.mass > 0.0 { sim.mass } else { 1300.0 },
            margin: thickness,
            static_friction: mu_s,
            kinetic_friction: mu_s * 0.65,
            young_modulus,
            poisson: 0.35,
            gravity_compensation: sim.stiffness > 0.0 && root_stiffness > 0.0,
            interaction: ba_hair_gpu::InteractionParams {
                self_contact: sim.self_collide,
                contact_radius: if sim.self_collide { thickness * 0.5 } else { 0.0 },
                ..Default::default()
            },
            ..Default::default()
        };
        let mesh = if obstacles.faces.is_empty() {
            None
        } else {
            Some(
                ba_hair_gpu::MeshCollider::new(
                    obstacles.points.clone(),
                    obstacles.faces.clone(),
                    false,
                )
                .map_err(|e| named(e.to_string()))?,
            )
        };
        let colliders = ba_hair_gpu::Colliders {
            mesh,
            ..Default::default()
        };
        // Bind each guide root to its closest obstacle/scalp triangle so root roll
        // rotates with the head even when turning about the strand's own tangent axis.
        let (skin_mesh, root_skin) = if !obstacles.faces.is_empty()
            && let Ok(sm) =
                ba_hair_gpu::SkinMesh::new(obstacles.points.clone(), obstacles.faces.clone())
        {
            let mut probe = groom.clone();
            if probe.bind_to_mesh(&sm).is_ok() {
                let mut binds = Vec::with_capacity(guides.len());
                for (gi, b) in probe.bindings.into_iter().enumerate() {
                    if let ba_hair_gpu::RootBinding::Surface(sb) = b {
                        let (_, q_skin_root) = sb.eval_in(&sm, &sm.positions);
                        // Align initial root_quat & groom binding with the skin-derived frame.
                        root_quats[gi] = q_skin_root;
                        if let ba_hair_gpu::RootBinding::Rigid { local_pos, .. } =
                            groom.bindings[gi]
                        {
                            groom.bindings[gi] = ba_hair_gpu::RootBinding::Rigid {
                                local_pos,
                                rest_frame: q_skin_root.to_array(),
                            };
                        }
                        binds.push(Some(sb));
                    } else {
                        binds.push(None);
                    }
                }
                (Some(sm), binds)
            } else {
                (None, vec![None; guides.len()])
            }
        } else {
            (None, vec![None; guides.len()])
        };
        if settings.gravity_compensation && !colliders.is_empty() {
            groom
                .rest_shape_from_styled_supported(
                    &settings,
                    ba_hair_gpu::RigidFrame::default(),
                    None,
                    &colliders,
                )
                .map_err(|e| named(e.to_string()))?;
        }
        let solver = crate::dynamics::AnyGroomSolver::new(
            &groom,
            settings,
            ba_hair_gpu::RigidFrame::default(),
            None,
        )
        .map_err(|e| named(format!("{e:?}")))?;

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
            offsets: offsets.clone(),
            pin_weights,
            has_pins,
            rest_lens,
            root_skin,
            skin_mesh,
            root_quats,
            last_points: arrays(&centres),
            last_vels: vec![[0.0; 3]; centres.len()],
            last_quats,
            prev_centres: centres,
            fps: clock.fps,
            launch: false,
            colliders,
            solver,
        };
        Ok((part, map))
    }

    fn launch(&mut self) {
        self.launch = true;
    }

    /// World displacement of every guide key from the evaluated pose.
    fn advance(&mut self, base: &[Vec3], obstacles: &Obstacles) -> DomResult<Vec<Vec3>> {
        let named = |e: String| fail(format!("cannot simulate strands '{}': {e}", self.name));
        let centres = Self::centres(base, &self.offsets, &self.guides, self.keys);
        if self.launch {
            self.launch = false;
            let vels: Vec<[f32; 3]> = self
                .last_vels
                .iter()
                .zip(centres.iter().zip(&self.prev_centres))
                .map(|(&v, (&c, &pc))| (Vec3::from(v) + (c - pc) * self.fps).to_array())
                .collect();
            self.solver
                .set_state_with_orientations(
                    &self.last_points,
                    Some(&vels),
                    Some(&self.last_quats),
                )
                .map_err(|e| named(format!("{e:?}")))?;
        }
        let skin_ok = self
            .skin_mesh
            .as_ref()
            .filter(|sm| sm.positions.len() == obstacles.points.len());
        let mut root_frames = Vec::with_capacity(self.guides.len());
        for ((line, prev_q), bind) in centres
            .chunks_exact(self.keys)
            .zip(&mut self.root_quats)
            .zip(&self.root_skin)
        {
            let t0 = (line[1] - line[0]).normalize_or(*prev_q * Vec3::Z);
            let ref_q = match (skin_ok, bind) {
                (Some(sm), Some(sb)) => sb.eval_in(sm, &obstacles.points).1,
                _ => *prev_q,
            };
            let q = ba_hair_gpu::transport(ref_q, t0);
            *prev_q = q;
            root_frames.push(ba_hair_gpu::RigidFrame {
                origin: line[0].to_array(),
                rotation: q.to_array(),
            });
        }
        if let Some(mc) = self.colliders.mesh.as_mut()
            && obstacles.points.len() == mc.positions.len()
        {
            mc.advance_positions(&obstacles.points)
                .map_err(|e| named(e.to_string()))?;
        }
        let input = ba_hair_gpu::StepInput {
            root_frames: &root_frames,
            ..ba_hair_gpu::StepInput::new(&self.colliders)
        };
        let frame = self.solver.step(&input).map_err(|e| named(format!("{e:?}")))?;
        let mut pts = frame.points;
        let mut vels = frame.velocities;
        let mut quats = frame.orientations;
        if self.has_pins {
            let dt = 1.0 / self.fps.max(1e-3);
            let keys = self.keys;
            let n_edges = keys - 1;
            for gi in 0..self.guides.len() {
                let p0 = gi * keys;
                let e0 = gi * n_edges;
                let pins = &self.pin_weights[p0..p0 + keys];
                let targets = &centres[p0..p0 + keys];
                let lens = &self.rest_lens[e0..e0 + n_edges];
                let mut last_hard = 0usize;
                let mut touched = false;
                for k in 0..keys {
                    let w = pins[k];
                    if w >= 0.999 {
                        pts[p0 + k] = targets[k].to_array();
                        last_hard = k;
                        if k > 0 {
                            touched = true;
                        }
                    } else if w > 0.0 {
                        let alpha = 1.0 - (-TAU * 10.0 * w * dt).exp();
                        let cur = Vec3::from(pts[p0 + k]);
                        pts[p0 + k] = cur.lerp(targets[k], alpha).to_array();
                        touched = true;
                    }
                }
                if !touched {
                    continue;
                }
                // Keep spans between pinned anchors (e.g. root to hair tie / bun) inextensible.
                for _ in 0..4 {
                    for e in 0..last_hard {
                        let wa = if pins[e] >= 0.999 { 0.0 } else { 1.0 - pins[e] };
                        let wb = if pins[e + 1] >= 0.999 {
                            0.0
                        } else {
                            1.0 - pins[e + 1]
                        };
                        let ws = wa + wb;
                        if ws <= 0.0 {
                            continue;
                        }
                        let a = Vec3::from(pts[p0 + e]);
                        let b = Vec3::from(pts[p0 + e + 1]);
                        let d = b - a;
                        let dist = d.length();
                        if dist > 1e-9 {
                            let corr = d * ((dist - lens[e]) / (dist * ws));
                            pts[p0 + e] = (a + corr * wa).to_array();
                            pts[p0 + e + 1] = (b - corr * wb).to_array();
                        }
                    }
                }
                // Forward FTL from the last hard-pinned key so free ponytail/braid tails stay inextensible.
                for e in last_hard..n_edges {
                    let a = Vec3::from(pts[p0 + e]);
                    let b = Vec3::from(pts[p0 + e + 1]);
                    let fb = Quat::from_array(quats[e0 + e]) * Vec3::Z;
                    let dir = (b - a).try_normalize().unwrap_or(fb);
                    pts[p0 + e + 1] = (a + dir * lens[e]).to_array();
                }
                // Preserve axial twist while aligning edge frames to the pinned geometry.
                for e in 0..n_edges {
                    let a = Vec3::from(pts[p0 + e]);
                    let b = Vec3::from(pts[p0 + e + 1]);
                    let q = Quat::from_array(quats[e0 + e]);
                    let dir = (b - a).try_normalize().unwrap_or(q * Vec3::Z);
                    quats[e0 + e] = ba_hair_gpu::transport(q, dir).to_array();
                }
                for k in 0..keys {
                    let prev = Vec3::from(self.last_points[p0 + k]);
                    let cur = Vec3::from(pts[p0 + k]);
                    vels[p0 + k] = ((cur - prev) * self.fps).to_array();
                }
            }
            self.solver
                .set_state_with_orientations(&pts, Some(&vels), Some(&quats))
                .map_err(|e| named(format!("{e:?}")))?;
        }
        let disp = pts
            .iter()
            .zip(&centres)
            .map(|(&p, &b)| Vec3::from(p) - b)
            .collect();
        self.last_points = pts;
        self.last_vels = vels;
        self.last_quats = quats;
        self.prev_centres = centres;
        Ok(disp)
    }
}

fn pin_attr<'a>(
    name: &str,
    attributes: &'a [EvalAttribute],
    part: &str,
) -> DomResult<Option<&'a [f32]>> {
    if name.is_empty() {
        return Ok(None);
    }
    let found = attributes
        .iter()
        .find(|a| a.name == name && a.domain == EvalDomain::Point && a.components == 1)
        .ok_or_else(|| {
            fail(format!(
                "part '{part}' is pinned by '{name}', which is not a float point attribute"
            ))
        })?;
    if found.values.iter().any(|v| !(0. ..=1.).contains(v)) {
        return Err(fail(format!("pins '{name}' leave 0..1")));
    }
    Ok(Some(&found.values))
}

struct SolidPart {
    name: String,
    collider: bool,
    faces: Vec<[u32; 3]>,
    solver: SoftSolver,
}

impl SolidPart {
    fn new(
        mesh: &EvalMesh,
        sld: &EvalSolid,
        world: Mat4,
        clock: &Clock,
        obstacles: &Obstacles,
    ) -> DomResult<Self> {
        let named = |e: String| fail(format!("cannot simulate soft solid '{}': {e}", mesh.name));
        let faces = triangles(mesh);
        let rest = arrays(&points(&mesh.positions, world));
        let held = pin_attr(&sld.pins, &mesh.attributes, &mesh.name)?;
        let pin_vec: Vec<f32> = match held {
            Some(v) => v.to_vec(),
            None => vec![0.0; rest.len()],
        };
        let material = SoftMaterial {
            name: "extension",
            density: if sld.density > 0.0 { sld.density } else { 1000.0 },
            youngs_modulus: if sld.young > 0.0 { sld.young } else { 18000.0 },
            poisson_ratio: sld.poisson,
            damping: sld.damping.max(0.0),
            friction: sld.friction.max(0.0),
        };
        let settings = Settings {
            fps: clock.fps,
            gravity: (GRAVITY * sld.gravity).to_array(),
            wind: [0.0; 3],
            damping: material.damping,
            follow: 1.0,
            substeps: if sld.substeps == 0 {
                DEFAULT_SUBSTEPS
            } else {
                sld.substeps
            },
            iterations: 2,
            thickness: DEFAULT_THICKNESS,
            self_distance: 0.0,
            pin_compliance: PIN_COMPLIANCE,
            speed_limit: 50.0,
            budget_mb: u32::MAX,
            relax_pins: false,
        };
        let res = if sld.resolution == 0 { 12 } else { sld.resolution };
        let cage = Cage::generate(&rest, &faces, res).map_err(named)?;
        let solver = SoftSolver::with_core_depth(
            cage,
            &rest,
            &pin_vec,
            material,
            settings,
            sld.core_depth.max(0.0),
            &obstacles.points,
            &obstacles.faces,
        )
        .map_err(named)?;
        Ok(Self {
            name: mesh.name.clone(),
            collider: mesh.collider || mesh.collider_info.is_some(),
            faces,
            solver,
        })
    }

    fn advance(&mut self, base: &[Vec3], obstacles: &Obstacles) -> DomResult<Vec<Vec3>> {
        let moved = self
            .solver
            .advance(&arrays(base), &obstacles.points)
            .map_err(|e| fail(format!("cannot simulate soft solid '{}': {e}", self.name)))?;
        Ok(moved.into_iter().map(Vec3::from).collect())
    }
}

struct LinksRodEntry {
    name: String,
    first_node: usize,
    offsets: Vec<u32>,
}

struct LinksBodyEntry {
    name: String,
    body_idx: usize,
}

struct LinksColliderEntry {
    name: String,
    vertex_count: usize,
}

/// All `LNK1` rods, bodies, and joints of one actor, solved together on the CPU
/// with shared time-interpolated collider BVHs (no GPU required).
struct LinksStage {
    sim: ba_links::Links,
    rods: Vec<LinksRodEntry>,
    bodies: Vec<LinksBodyEntry>,
    colliders: Vec<LinksColliderEntry>,
    substeps: u32,
    dt: f32,
    wind: [f32; 3],
    node_buf: Vec<[f32; 3]>,
    quat_buf: Vec<[f32; 4]>,
    pose_buf: Vec<[f32; 7]>,
}

fn mat4_row3x4(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array_2d();
    [
        c[0][0], c[1][0], c[2][0], c[3][0],
        c[0][1], c[1][1], c[2][1], c[3][1],
        c[0][2], c[1][2], c[2][2], c[3][2],
    ]
}

fn triangles_with_groups(mesh: &EvalMesh, face_groups: &[u32]) -> (Vec<[u32; 3]>, Vec<u32>) {
    let topology = mesh.topology.as_ref().expect("a bake evaluates complete output");
    let mut tris = Vec::new();
    let mut groups = Vec::new();
    let mut at = 0;
    for (fi, &size) in topology.face_sizes.iter().enumerate() {
        let face = &topology.corner_verts[at..at + usize::from(size)];
        at += usize::from(size);
        for i in 1..face.len() - 1 {
            tris.push([face[0], face[i], face[i + 1]]);
            if !face_groups.is_empty() {
                groups.push(face_groups[fi]);
            }
        }
    }
    (tris, groups)
}

impl LinksStage {
    fn new(
        output: &EvalOutput,
        world: Mat4,
        clock: &Clock,
        parts: &mut Vec<CachedPart>,
    ) -> DomResult<Option<Self>> {
        let has_any = output.curves.iter().any(|c| c.link.is_some())
            || output.meshes.iter().any(|m| m.link.is_some());
        if !has_any {
            return Ok(None);
        }

        let (_, world_rot, _) = world.to_scale_rotation_translation();
        let mut nodes = Vec::<[f32; 3]>::new();
        let mut rod_descs = Vec::<ba_links::LinksRod>::new();
        let mut rod_entries = Vec::<LinksRodEntry>::new();
        let mut rod_node_base: HashMap<String, (usize, usize)> = HashMap::new();
        let mut rod_part_idx: HashMap<String, (u32, usize)> = HashMap::new();
        let mut substeps = DEFAULT_SUBSTEPS;
        let mut raw_joints: Vec<(String, EvalLinkJoint)> = Vec::new();

        for curves in &output.curves {
            let Some(link) = &curves.link else { continue };
            let EvalLinkKind::Rod {
                closed,
                collide,
                radius,
                half_width,
                bridge,
                kg_m,
                stretch_n,
                bend,
                bend_flat,
                twist,
                friction,
                damping,
                layer,
            } = link.kind
            else {
                return Err(fail(format!("curves '{}' LNK1 must be a rod", curves.name)));
            };
            if link.substeps > 0 {
                substeps = substeps.max(link.substeps);
            }
            let topo = curves
                .topology
                .as_ref()
                .expect("a bake evaluates complete output");
            let base = nodes.len();
            nodes.extend(
                curves
                    .positions
                    .iter()
                    .map(|&p| world.transform_point3(Vec3::from(p)).to_array()),
            );
            for w in topo.offsets.windows(2) {
                rod_descs.push(ba_links::LinksRod {
                    first: (base as u32) + w[0],
                    count: w[1] - w[0],
                    closed: u32::from(closed),
                    collide,
                    radius,
                    half_width,
                    bridge,
                    kg_m,
                    stretch_n,
                    bend,
                    bend_flat,
                    twist,
                    friction,
                    damping,
                    layer,
                });
            }
            rod_node_base.insert(curves.name.clone(), (base, curves.positions.len()));
            rod_part_idx.insert(
                curves.name.clone(),
                (parts.len() as u32, topo.offsets.len().saturating_sub(1)),
            );
            parts.push(CachedPart {
                name: curves.name.clone(),
                points: curves.positions.len() as u32,
                topology: curves.topology_hash,
                kind: PartKind::Rod {
                    closed,
                    offsets: topo.offsets.clone(),
                },
            });
            rod_entries.push(LinksRodEntry {
                name: curves.name.clone(),
                first_node: base,
                offsets: topo.offsets.clone(),
            });
            for j in &link.joints {
                raw_joints.push((curves.name.clone(), j.clone()));
            }
        }

        let mut body_descs = Vec::<ba_links::LinksBody>::new();
        let mut body_points = Vec::<[f32; 3]>::new();
        let mut body_entries = Vec::<LinksBodyEntry>::new();
        let mut body_poses = Vec::<[f32; 7]>::new();
        let mut body_map: HashMap<String, (usize, Vec3)> = HashMap::new();

        for mesh in &output.meshes {
            let Some(link) = &mesh.link else { continue };
            let EvalLinkKind::Body {
                mass,
                com,
                inertia,
                collide,
                layer,
                friction,
                damping,
                radius,
                kinematic,
            } = link.kind
            else {
                return Err(fail(format!("mesh '{}' LNK1 must be a body", mesh.name)));
            };
            if link.substeps > 0 {
                substeps = substeps.max(link.substeps);
            }
            let c_local = centroid(&mesh.positions);
            let fp = body_points.len() as u32;
            let local_verts: Vec<Vec3> = mesh
                .positions
                .iter()
                .map(|&p| Vec3::from(p) - c_local)
                .collect();
            for &v in &local_verts {
                body_points.push(v.to_array());
            }
            let (mut use_com, mut use_inertia) = (com, inertia);
            if !kinematic && mass > 0.0 && inertia == [0.0; 6] {
                let tris = triangles(mesh);
                if let Ok(sp) = ba_links::solid_props(&local_verts, &tris, mass, true) {
                    use_com = sp.com.to_array();
                    use_inertia = sp.inertia;
                }
            }
            let bi = body_descs.len();
            body_descs.push(ba_links::LinksBody {
                mass,
                com: use_com,
                inertia: use_inertia,
                first_point: fp,
                point_count: local_verts.len() as u32,
                collide,
                layer,
                friction,
                damping,
                radius,
                kinematic: u32::from(kinematic),
            });
            let c_world = world.transform_point3(c_local);
            body_poses.push([
                c_world.x,
                c_world.y,
                c_world.z,
                world_rot.x,
                world_rot.y,
                world_rot.z,
                world_rot.w,
            ]);
            body_map.insert(mesh.name.clone(), (bi, c_local));
            parts.push(CachedPart {
                name: mesh.name.clone(),
                points: mesh.positions.len() as u32,
                topology: mesh.topology_hash,
                kind: PartKind::Body,
            });
            body_entries.push(LinksBodyEntry {
                name: mesh.name.clone(),
                body_idx: bi,
            });
            for j in &link.joints {
                raw_joints.push((mesh.name.clone(), j.clone()));
            }
        }

        // Collect `BND1` bound meshes (0 bytes/frame in BSC1 v2).
        for mesh in &output.meshes {
            let Some(bind) = &mesh.bind else { continue };
            let Some(&(rod_part, strand_count)) = rod_part_idx.get(&bind.target) else {
                return Err(fail(format!(
                    "mesh '{}' BND1 targets unknown rod '{}'",
                    mesh.name, bind.target
                )));
            };
            if (bind.strand as usize) >= strand_count {
                return Err(fail(format!(
                    "mesh '{}' BND1 strand {} out of range",
                    mesh.name, bind.strand
                )));
            }
            let attr = mesh
                .attributes
                .iter()
                .find(|a| a.name == bind.attr && a.domain == EvalDomain::Point && a.components == 1)
                .ok_or_else(|| {
                    fail(format!(
                        "mesh '{}' BND1 needs POINT float attribute '{}'",
                        mesh.name, bind.attr
                    ))
                })?;
            parts.push(CachedPart {
                name: mesh.name.clone(),
                points: mesh.positions.len() as u32,
                topology: mesh.topology_hash,
                kind: PartKind::Bound {
                    rod_part,
                    strand: bind.strand,
                    link_s: attr.values.clone(),
                },
            });
        }

        // Collect layered colliders (static, soft-solid, and simulated cloth meshes).
        let mut col_descs = Vec::<ba_links::LinksCollider>::new();
        let mut col_entries = Vec::<LinksColliderEntry>::new();
        let mut col_tri_base: HashMap<String, (u32, u32)> = HashMap::new();
        let mut all_tris = Vec::<[u32; 3]>::new();
        let mut all_fg = Vec::<u32>::new();
        let mut vert_cursor = 0u32;
        for mesh in &output.meshes {
            if mesh.link.is_some() || mesh.bind.is_some() {
                continue;
            }
            if !mesh.collider && mesh.collider_info.is_none() {
                continue;
            }
            let (group, layer, friction, thickness, depth, fg_src) = match &mesh.collider_info {
                Some(ci) => (
                    ci.group,
                    ci.layer,
                    ci.friction,
                    ci.thickness,
                    ci.depth,
                    ci.face_groups.as_slice(),
                ),
                None => (1u32, 0i32, 0.3f32, 0.0f32, 0.0f32, &[][..]),
            };
            let (tris, tri_fg) = triangles_with_groups(mesh, fg_src);
            if tris.is_empty() {
                continue;
            }
            let fv = vert_cursor;
            let vc = mesh.positions.len() as u32;
            let ft = all_tris.len() as u32;
            let tc = tris.len() as u32;
            all_tris.extend(tris.into_iter().map(|t| t.map(|i| i + fv)));
            let fg_off = if tri_fg.is_empty() {
                u32::MAX
            } else {
                let off = all_fg.len() as u32;
                all_fg.extend(tri_fg);
                off
            };
            col_descs.push(ba_links::LinksCollider {
                first_vertex: fv,
                vertex_count: vc,
                first_triangle: ft,
                triangle_count: tc,
                group,
                layer,
                thickness,
                friction,
                depth,
                face_groups: fg_off,
            });
            col_tri_base.insert(mesh.name.clone(), (ft, tc));
            col_entries.push(LinksColliderEntry {
                name: mesh.name.clone(),
                vertex_count: vc as usize,
            });
            vert_cursor += vc;
        }

        // Resolve named joints.
        let mut joints = Vec::with_capacity(raw_joints.len());
        let resolve_ep = |owner: &str,
                          kind: u32,
                          part: &str,
                          idx: u32,
                          at: [f32; 3]|
         -> DomResult<(u32, [f32; 3])> {
            let name = if part.is_empty() { owner } else { part };
            match kind {
                ba_links::LINK_WORLD => Ok((0, at)),
                ba_links::LINK_NODE => {
                    let &(base, len) = rod_node_base
                        .get(name)
                        .ok_or_else(|| fail(format!("joint references unknown rod '{name}'")))?;
                    if (idx as usize) >= len {
                        return Err(fail(format!("joint node {idx} out of range on '{name}'")));
                    }
                    Ok(((base as u32) + idx, at))
                }
                ba_links::LINK_BODY => {
                    let &(bi, c_local) = body_map
                        .get(name)
                        .ok_or_else(|| fail(format!("joint references unknown body '{name}'")))?;
                    // `at` is given in entity space; shift into body-local space centered at c_local.
                    Ok((bi as u32, (Vec3::from(at) - c_local).to_array()))
                }
                ba_links::LINK_SURFACE => {
                    let &(ft, tc) = col_tri_base.get(name).ok_or_else(|| {
                        fail(format!("joint references unknown collider '{name}'"))
                    })?;
                    if idx >= tc {
                        return Err(fail(format!("joint triangle {idx} out of range on '{name}'")));
                    }
                    Ok((ft + idx, at))
                }
                _ => Err(fail(format!("joint has unknown endpoint kind {kind}"))),
            }
        };
        for (owner, j) in &raw_joints {
            let (a, a_at) = resolve_ep(owner, j.a_kind, &j.a_part, j.a_index, j.a_at)?;
            let (b, b_at) = resolve_ep(owner, j.b_kind, &j.b_part, j.b_index, j.b_at)?;
            joints.push(ba_links::LinksJoint {
                kind: j.kind,
                a_kind: j.a_kind,
                a,
                b_kind: j.b_kind,
                b,
                a_at,
                b_at,
                a_axis: j.a_axis,
                b_axis: j.b_axis,
                limit: j.limit,
                compliance: j.compliance,
                damping: j.damping,
            });
        }

        let mut sim = ba_links::Links::new(
            &nodes,
            &rod_descs,
            &body_descs,
            &body_points,
            &joints,
            &col_descs,
            &all_tris,
            &all_fg,
        )
        .map_err(|e| fail(format!("cannot build links solver: {e}")))?;
        if !body_poses.is_empty() {
            sim.pose(&nodes, &body_poses)
                .map_err(|e| fail(format!("cannot pose links solver: {e}")))?;
        }
        let n_nodes = nodes.len();
        let n_bodies = body_descs.len();
        Ok(Some(Self {
            sim,
            rods: rod_entries,
            bodies: body_entries,
            colliders: col_entries,
            substeps,
            dt: 1.0 / clock.fps,
            wind: clock.wind.to_array(),
            node_buf: vec![[0.0; 3]; n_nodes],
            quat_buf: vec![[0.0, 0.0, 0.0, 1.0]; n_nodes],
            pose_buf: vec![[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]; n_bodies],
        }))
    }

    fn advance(
        &mut self,
        output: &EvalOutput,
        world: Mat4,
        back: Mat4,
        moved_meshes: &HashMap<String, Vec<Vec3>>,
        out: &mut Vec<f32>,
    ) -> DomResult<()> {
        let mut verts = Vec::new();
        for col in &self.colliders {
            if let Some(moved) = moved_meshes.get(&col.name) {
                if moved.len() != col.vertex_count {
                    return Err(fail(format!("collider '{}' changed vertex count", col.name)));
                }
                verts.extend(moved.iter().map(|p| p.to_array()));
            } else {
                let mesh = mesh_named(output, &col.name)?;
                if mesh.positions.len() != col.vertex_count {
                    return Err(fail(format!("collider '{}' changed vertex count", col.name)));
                }
                verts.extend(
                    mesh.positions
                        .iter()
                        .map(|&p| world.transform_point3(Vec3::from(p)).to_array()),
                );
            }
        }
        let step = ba_links::LinksStep {
            struct_size: size_of::<ba_links::LinksStep>() as u32,
            substeps: self.substeps,
            settle: 0,
            dt: self.dt,
            gravity: GRAVITY.to_array(),
            wind: self.wind,
        };
        let targets = [mat4_row3x4(world)];
        self.sim
            .step(&step, &verts, &targets)
            .map_err(|e| fail(format!("cannot simulate links: {e}")))?;
        self.sim
            .read(
                Some(&mut self.node_buf),
                Some(&mut self.quat_buf),
                Some(&mut self.pose_buf),
            )
            .map_err(|e| fail(format!("cannot read links: {e}")))?;

        let (_, world_rot, _) = world.to_scale_rotation_translation();
        let inv_rot = world_rot.conjugate();

        for r in &self.rods {
            let curves = output
                .curves
                .iter()
                .find(|c| c.name == r.name)
                .filter(|c| c.topology.as_ref().is_some_and(|t| t.offsets == r.offsets))
                .ok_or_else(|| fail(format!("rod '{}' changed layout during the bake", r.name)))?;
            for (k, &ep) in curves.positions.iter().enumerate() {
                let wp = Vec3::from(self.node_buf[r.first_node + k]);
                let lp = back.transform_point3(wp);
                let d = lp - Vec3::from(ep);
                let wq = self.quat_buf[r.first_node + k];
                let lq = (inv_rot * Quat::from_xyzw(wq[0], wq[1], wq[2], wq[3])).normalize();
                out.extend_from_slice(&[d.x, d.y, d.z, lq.x, lq.y, lq.z, lq.w]);
            }
        }
        for b in &self.bodies {
            let mesh = mesh_named(output, &b.name)?;
            let c_eval = centroid(&mesh.positions);
            let p = self.pose_buf[b.body_idx];
            let t_local = back.transform_point3(Vec3::new(p[0], p[1], p[2]));
            let d = t_local - c_eval;
            let q_local = (inv_rot * Quat::from_xyzw(p[3], p[4], p[5], p[6])).normalize();
            out.extend_from_slice(&[d.x, d.y, d.z, q_local.x, q_local.y, q_local.z, q_local.w]);
        }
        Ok(())
    }
}

fn obstacles(output: &EvalOutput, world: Mat4) -> Obstacles {
    let mut out = Obstacles::default();
    for mesh in output
        .meshes
        .iter()
        .filter(|m| m.collider && m.sim.is_none() && m.solid.is_none() && m.link.is_none())
    {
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
    solids: Vec<SolidPart>,
    cloth: Vec<ClothPart>,
    links: Option<LinksStage>,
    strands: Vec<StrandPart>,
    parts: Vec<CachedPart>,
    hits_solids: bool,
    hits_cloth: bool,
}

impl Take {
    /// Solve order: soft solids -> cloth -> links -> strands.
    /// A links-only bake never touches the GPU.
    fn new(output: &EvalOutput, world: Mat4, clock: &Clock, wanted: usize) -> DomResult<Self> {
        let mut solid_obs = obstacles(output, world);
        let (mut solids, mut cloth, mut strands, mut parts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());

        for mesh in &output.meshes {
            let Some(sld) = &mesh.solid else { continue };
            solids.push(SolidPart::new(mesh, sld, world, clock, &solid_obs)?);
            parts.push(CachedPart {
                name: mesh.name.clone(),
                points: mesh.positions.len() as u32,
                topology: mesh.topology_hash,
                kind: PartKind::Mesh,
            });
        }
        let hits_solids = solids.iter().any(|s| s.collider);
        for part in solids.iter().filter(|s| s.collider) {
            solid_obs.add(
                &points(&mesh_named(output, &part.name)?.positions, world),
                &part.faces,
            );
        }

        for mesh in &output.meshes {
            let Some(sim) = &mesh.sim else { continue };
            if sim.kind != SimKind::Cloth {
                return Err(fail(format!(
                    "mesh '{}' can only be simulated as cloth",
                    mesh.name
                )));
            }
            cloth.push(ClothPart::new(mesh, sim, world, clock, &solid_obs)?);
            parts.push(CachedPart {
                name: mesh.name.clone(),
                points: mesh.positions.len() as u32,
                topology: mesh.topology_hash,
                kind: PartKind::Mesh,
            });
        }
        // Links and strands meet the simulated cloth, not only its evaluated pose.
        let hits_cloth = cloth.iter().any(|c| c.collider);
        for part in cloth.iter().filter(|c| c.collider) {
            solid_obs.add(
                &points(&mesh_named(output, &part.name)?.positions, world),
                &part.faces,
            );
        }

        let links = LinksStage::new(output, world, clock, &mut parts)?;

        for curves in &output.curves {
            let Some(sim) = &curves.sim else { continue };
            if sim.kind != SimKind::Strands {
                return Err(fail(format!(
                    "curves '{}' can only be simulated as strands",
                    curves.name
                )));
            }
            let (part, map) = StrandPart::new(curves, sim, world, clock, wanted, &solid_obs)?;
            parts.push(CachedPart {
                name: curves.name.clone(),
                points: curves.positions.len() as u32,
                topology: curves.topology_hash,
                kind: PartKind::Strands(map),
            });
            strands.push(part);
        }
        if parts.is_empty() {
            return Err(fail(
                "no part of this actor asks to be simulated (SIM1/LNK1/SLD1)",
            ));
        }
        Ok(Self {
            solids,
            cloth,
            links,
            strands,
            parts,
            hits_solids,
            hits_cloth,
        })
    }

    fn launch(&mut self) {
        self.solids.iter_mut().for_each(|s| s.solver.launch());
        self.cloth.iter_mut().for_each(|c| c.solver.launch());
        self.strands.iter_mut().for_each(StrandPart::launch);
    }

    /// One frame of `BSC1` v2 values in the entity's space.
    fn advance(&mut self, output: &EvalOutput, world: Mat4) -> DomResult<Vec<f32>> {
        let back = world.inverse();
        if !back.is_finite() {
            return Err(fail("the actor is scaled to nothing"));
        }
        let mut solid_obs = obstacles(output, world);
        let mut out = Vec::new();
        let mut moved_meshes: HashMap<String, Vec<Vec3>> = HashMap::new();
        let need_moved = self.links.is_some();

        let push_disp = |out: &mut Vec<f32>, moved: &[Vec3], base: &[Vec3]| {
            for (p, b) in moved.iter().zip(base) {
                let d = back.transform_vector3(*p - *b);
                out.extend_from_slice(&[d.x, d.y, d.z]);
            }
        };

        let mut solid_draped = Obstacles::default();
        for part in &mut self.solids {
            let base = points(&mesh_named(output, &part.name)?.positions, world);
            let moved = part.advance(&base, &solid_obs)?;
            push_disp(&mut out, &moved, &base);
            if part.collider {
                solid_draped.add(&moved, &part.faces);
            }
            if need_moved {
                moved_meshes.insert(part.name.clone(), moved);
            }
        }
        if self.hits_solids {
            let start = solid_obs.points.len() as u32;
            solid_obs.points.extend(solid_draped.points);
            solid_obs
                .faces
                .extend(solid_draped.faces.iter().map(|f| f.map(|i| i + start)));
        }

        let mut draped = Obstacles::default();
        for part in &mut self.cloth {
            let base = points(&mesh_named(output, &part.name)?.positions, world);
            let moved = part.advance(&base, &solid_obs)?;
            push_disp(&mut out, &moved, &base);
            if part.collider {
                draped.add(&moved, &part.faces);
            }
            if need_moved {
                moved_meshes.insert(part.name.clone(), moved);
            }
        }
        if self.hits_cloth {
            let start = solid_obs.points.len() as u32;
            solid_obs.points.extend(draped.points);
            solid_obs
                .faces
                .extend(draped.faces.iter().map(|f| f.map(|i| i + start)));
        }

        if let Some(links) = &mut self.links {
            links.advance(output, world, back, &moved_meshes, &mut out)?;
        }

        for part in &mut self.strands {
            let curves = output
                .curves
                .iter()
                .find(|c| c.name == part.name)
                .filter(|c| c.topology.as_ref().is_some_and(|t| t.offsets == part.offsets))
                .ok_or_else(|| {
                    fail(format!(
                        "strands '{}' change their layout during the bake",
                        part.name
                    ))
                })?;
            for d in part.advance(&points(&curves.positions, world), &solid_obs)? {
                let ld = back.transform_vector3(d);
                out.extend_from_slice(&[ld.x, ld.y, ld.z]);
            }
        }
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
        let world = actor_world_engine(engine, object, &actor, frame as f32);
        let request = request(
            engine.document(),
            engine.value(object)?,
            binding,
            &actor,
            frame as f32,
            world,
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
        None => ba_core::engine_abi::platform::runtime_dir().join("motion"),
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
        let world_rows = actor_world_engine(ctx.engine, object, &actor, frame as f32);
        let request = request(
            ctx.engine.document(),
            ctx.engine.value(object)?,
            &binding,
            &actor,
            frame as f32,
            world_rows,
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
            let mut still = layout.identity_frame(&output);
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
    let world = actor_world_engine(ctx.engine, object, &actor, time);
    let value = ctx.engine.value(object).map_err(shim_err)?;
    let request = request(ctx.engine.document(), value, &binding, &actor, time, world)
        .map_err(shim_err)?;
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
