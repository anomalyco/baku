//! Garments: scene meshes that the GPU cloth engine deforms over the film. All
//! garments of one call are solved together. Frames are solved when a render
//! asks for them and kept, in a cache folder when there is one.
use super::*;
use ba_data_abi::blend::writer::Geometry;
use ba_cloth_gpu::garment::{
    self as cloth, Material, Rest, RestFold,
    cache::{Session, Shot, Track},
    measure,
};
use ba_core::dom::{Handle, NativeEngine};
use glam::{Mat4, Vec2, Vec3};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const BA_GARMENT_REST_MESH: u32 = 0;
pub const BA_GARMENT_REST_POSE: u32 = 1;
pub const BA_GARMENT_REST_UV: u32 = 2;

pub const BA_GARMENT_FOLDS_AUTO: u32 = 0;
pub const BA_GARMENT_FOLDS_FLAT: u32 = 1;
pub const BA_GARMENT_FOLDS_SHAPE: u32 = 2;

pub const BA_GARMENT_ZONE_PIN: u32 = 0;
pub const BA_GARMENT_ZONE_ELASTIC: u32 = 1;
pub const BA_GARMENT_ZONE_STIFFEN: u32 = 2;
pub const BA_GARMENT_ZONE_PIN_STIFFNESS: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaGarmentMaterial {
    pub kg_m2: f32,
    pub stretch: [f32; 2],
    pub shear: f32,
    pub poisson: f32,
    pub max_stretch: [f32; 2],
    pub bend: [f32; 3],
    pub bend_hardening: f32,
    pub crease_angle: f32,
    pub crease_rate: f32,
    pub damping: [f32; 2],
    pub thickness: f32,
    pub friction: [f32; 2],
    pub body_friction: [f32; 2],
    pub drag: f32,
    pub skin_drag: f32,
    pub lift: f32,
}

impl From<Material> for BaGarmentMaterial {
    fn from(m: Material) -> Self {
        Self {
            kg_m2: m.kg_m2,
            stretch: m.stretch,
            shear: m.shear,
            poisson: m.poisson,
            max_stretch: m.max_stretch,
            bend: m.bend,
            bend_hardening: m.bend_hardening,
            crease_angle: m.crease_angle,
            crease_rate: m.crease_rate,
            damping: m.damping,
            thickness: m.thickness,
            friction: m.friction,
            body_friction: m.body_friction,
            drag: m.drag,
            skin_drag: m.skin_drag,
            lift: m.lift,
        }
    }
}

impl BaGarmentMaterial {
    fn named(self, name: String) -> Material {
        Material {
            name,
            kg_m2: self.kg_m2,
            stretch: self.stretch,
            shear: self.shear,
            poisson: self.poisson,
            max_stretch: self.max_stretch,
            bend: self.bend,
            bend_hardening: self.bend_hardening,
            crease_angle: self.crease_angle,
            crease_rate: self.crease_rate,
            damping: self.damping,
            thickness: self.thickness,
            friction: self.friction,
            body_friction: self.body_friction,
            drag: self.drag,
            skin_drag: self.skin_drag,
            lift: self.lift,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarmentConfig {
    pub struct_size: u32,
    pub fps: f32,
    pub gravity: [f32; 3],
    pub air_density: f32,
    pub damping: f32,
    /// 0 picks them from the speed and the mesh.
    pub substeps: u32,
    pub self_collision: u32,
    pub settle_frames: u32,
    pub last_frame: u32,
    /// GPU read-back timeout in ms: 0 uses the default (no deadline), `u32::MAX` waits without a deadline.
    pub timeout_ms: u32,
}

impl Default for BaGarmentConfig {
    fn default() -> Self {
        let c = cloth::Config::default();
        Self {
            struct_size: size_of::<Self>() as u32,
            fps: c.fps,
            gravity: c.gravity,
            air_density: c.air_density,
            damping: c.damping,
            substeps: 0,
            self_collision: c.self_collision as u32,
            settle_frames: 0,
            last_frame: 24,
            timeout_ms: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarment {
    pub struct_size: u32,
    pub id: u32,
    pub material: u32,
    pub layer: u32,
    pub rest: u32,
    pub folds: u32,
    /// In the object's own space.
    pub warp: [f32; 3],
    /// Metres per UV unit, both 0 to match the area of the mesh.
    pub uv_scale: [f32; 2],
    pub smooth: u32,
    /// One material per face in the index pool, or none.
    pub first_face_material: u32,
    pub face_material_count: u32,
    /// Optional worn-order layer per face in the index pool, or none.
    pub first_face_layer: u32,
    pub face_layer_count: u32,
    /// Optional generic part ID per face in the index pool, or none.
    pub first_face_part: u32,
    pub face_part_count: u32,
}

impl Default for BaGarment {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            id: 0,
            material: 0,
            layer: 0,
            rest: BA_GARMENT_REST_MESH,
            folds: BA_GARMENT_FOLDS_AUTO,
            warp: [0., 0., 1.],
            uv_scale: [0.; 2],
            smooth: 1,
            first_face_material: 0,
            face_material_count: 0,
            first_face_layer: 0,
            face_layer_count: 0,
            first_face_part: 0,
            face_part_count: 0,
        }
    }
}

/// Anchors a garment vertex to a barycentric point on a body triangle.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarmentAttachment {
    pub struct_size: u32,
    pub garment: u32,
    pub vertex: u32,
    pub body: u32,
    pub triangle: u32,
    pub barycentric: [f32; 3],
    pub offset: f32,
    pub normal_stiffness: f32,
    pub tangent_stiffness: f32,
}

impl Default for BaGarmentAttachment {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            garment: 0,
            vertex: 0,
            body: 0,
            triangle: 0,
            barycentric: [1., 0., 0.],
            offset: 0.,
            normal_stiffness: 0.,
            tangent_stiffness: 0.,
        }
    }
}

/// Ties a vertex of one garment to a vertex or edge point of the same or another garment.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarmentTie {
    pub struct_size: u32,
    pub garment_a: u32,
    pub vertex_a: u32,
    pub garment_b: u32,
    pub vertex_b: [u32; 2],
    pub t: f32,
    pub rest_length: f32,
    pub stiffness: f32,
}

impl Default for BaGarmentTie {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            garment_a: 0,
            vertex_a: 0,
            garment_b: 0,
            vertex_b: [0; 2],
            t: 0.,
            rest_length: 0.,
            stiffness: 0.,
        }
    }
}

/// Unordered pair of face part IDs that do not collide with each other.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarmentCollisionPair {
    pub struct_size: u32,
    pub part_a: u32,
    pub part_b: u32,
}

impl Default for BaGarmentCollisionPair {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            part_a: 0,
            part_b: 0,
        }
    }
}

/// A property painted on one garment. Weights come from a vertex group, else
/// from the weight pool, else are 1 everywhere.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarmentZone {
    pub garment: u32,
    pub kind: u32,
    /// Line of the name list, `u32::MAX` for none.
    pub group: u32,
    pub first: u32,
    pub count: u32,
    pub value: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaGarmentSeam {
    pub garment: u32,
    pub first: u32,
    /// Vertex pairs. 0 sews along the edges of the mesh that have no face.
    pub count: u32,
    pub start_frame: u32,
    pub frames: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaGarmentCrease {
    pub garment: u32,
    pub first: u32,
    /// Edges as vertex pairs. 0 takes every edge folded by `min_angle` or more.
    pub count: u32,
    /// Keeps the modelled fold instead of `angle`. Always so without edges.
    pub keep_angle: u32,
    pub angle: f32,
    pub min_angle: f32,
    pub stiffness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaGarmentChamber {
    pub garment: u32,
    pub first: u32,
    /// Faces. 0 takes the whole garment.
    pub count: u32,
    pub pressure: f32,
    pub sealed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaGarmentBody {
    pub id: u32,
    pub friction: f32,
    pub gap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaGarmentWind {
    pub velocity: [f32; 3],
    pub gust: f32,
    pub turbulence: f32,
    pub eddy: f32,
    pub seed: u32,
}

impl Default for BaGarmentWind {
    fn default() -> Self {
        let w = cloth::Wind::default();
        Self {
            velocity: w.velocity,
            gust: w.gust,
            turbulence: w.turbulence,
            eddy: w.eddy,
            seed: w.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaGarmentStats {
    pub frame: u32,
    pub vertices: u32,
    pub triangles: u32,
    pub solved: u32,
    pub loaded: u32,
    pub damaged: u32,
    pub crossings: u32,
    pub inside: u32,
    /// 1st and 99th percentile of the strain.
    pub warp: [f32; 2],
    pub weft: [f32; 2],
    pub solve_ms: f32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<BaGarmentMaterial>() == 92);
    assert!(size_of::<BaGarmentConfig>() == 48);
    assert!(size_of::<BaGarment>() == 72);
    assert!(size_of::<BaGarmentAttachment>() == 44);
    assert!(size_of::<BaGarmentTie>() == 36);
    assert!(size_of::<BaGarmentCollisionPair>() == 12);
    assert!(size_of::<BaGarmentZone>() == 28);
    assert!(size_of::<BaGarmentSeam>() == 20);
    assert!(size_of::<BaGarmentCrease>() == 28);
    assert!(size_of::<BaGarmentChamber>() == 20);
    assert!(size_of::<BaGarmentBody>() == 12);
    assert!(size_of::<BaGarmentWind>() == 28);
    assert!(size_of::<BaGarmentStats>() == 52);
};

/// The mesh of a garment as it was modelled.
struct Cage {
    name: String,
    points: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    /// Face of every triangle.
    owner: Vec<u32>,
    faces: usize,
    uv: Vec<[Vec2; 3]>,
    /// Edges without a face.
    threads: Vec<[u32; 2]>,
}

fn sorted([a, b]: [u32; 2]) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

impl Cage {
    fn new(name: String, g: &Geometry) -> Result<Self> {
        let faces = g.face_offsets.len().saturating_sub(1);
        let mut out = Self {
            points: g.positions.clone(),
            triangles: vec![],
            owner: vec![],
            faces,
            uv: vec![],
            threads: vec![],
            name,
        };
        // Quads are cut where other cuts meet already, so that the diagonals of
        // a grid alternate and do not make the cloth stiffer along one of them.
        let mut cuts_at = vec![0u32; g.positions.len()];
        let mut sides = std::collections::HashSet::new();
        for (f, w) in g.face_offsets.windows(2).enumerate() {
            let (start, end) = (w[0] as usize, w[1] as usize);
            let v: Vec<u32> = g.corner_verts[start..end]
                .iter()
                .map(|&i| i as u32)
                .collect();
            for k in 0..v.len() {
                sides.insert(sorted([v[k], v[(k + 1) % v.len()]]));
            }
            let cuts: &[[usize; 3]] = match v.len() {
                3 => &[[0, 1, 2]],
                4 => {
                    let cost = |a: usize, b: usize| {
                        let length = Vec3::from(g.positions[v[a] as usize])
                            .distance(g.positions[v[b] as usize].into());
                        (length, cuts_at[v[a] as usize] + cuts_at[v[b] as usize])
                    };
                    let (first, second) = (cost(0, 2), cost(1, 3));
                    let even = (first.0 - second.0).abs() <= 0.01 * first.0.max(second.0);
                    let short = if even {
                        first.1 >= second.1
                    } else {
                        first.0 < second.0
                    };
                    let (cut, ends): (&[[usize; 3]], _) = if short {
                        (&[[0, 1, 2], [0, 2, 3]], [0, 2])
                    } else {
                        (&[[0, 1, 3], [1, 2, 3]], [1, 3])
                    };
                    ends.iter().for_each(|&e| cuts_at[v[e] as usize] += 1);
                    cut
                }
                n => {
                    return Err(invalid(&format!(
                        "garment '{}': face {f} has {n} corners, cloth needs triangles or quads",
                        out.name
                    )));
                }
            };
            for cut in cuts {
                out.triangles.push(cut.map(|k| v[k]));
                out.owner.push(f as u32);
                if !g.uvs.is_empty() {
                    out.uv.push(cut.map(|k| Vec2::from(g.uvs[start + k])));
                }
            }
        }
        out.threads = g
            .edges
            .iter()
            .map(|e| e.map(|i| i as u32))
            .filter(|e| !sides.contains(&sorted(*e)))
            .collect();
        Ok(out)
    }

    /// Turns the faces of a mirrored mesh right side out.
    fn mirror(&mut self) {
        self.triangles.iter_mut().for_each(|t| t.swap(1, 2));
        self.uv.iter_mut().for_each(|t| t.swap(1, 2));
    }

    fn problem(&self, what: impl std::fmt::Display) -> Failure {
        invalid(&format!("garment '{}': {what}", self.name))
    }

    fn area(&self, points: &[[f32; 3]]) -> f32 {
        let at = |i: u32| Vec3::from(points[i as usize]);
        let twice = |t: &[u32; 3]| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).length();
        0.5 * self.triangles.iter().map(twice).sum::<f32>()
    }

    /// The UV map as a sewing pattern in metres.
    fn pattern(&self, scale: [f32; 2], points: &[[f32; 3]]) -> Result<Rest> {
        if self.uv.is_empty() {
            return Err(self.problem("has no UV map to use as its pattern"));
        }
        let scale = match scale {
            [0., 0.] => {
                let twice = |t: &[Vec2; 3]| (t[1] - t[0]).perp_dot(t[2] - t[0]).abs();
                let flat = 0.5 * self.uv.iter().map(twice).sum::<f32>();
                Vec2::splat((self.area(points) / flat).sqrt())
            }
            [u, v] if u > 0. && v > 0. => Vec2::new(u, v),
            _ => return Err(self.problem("a UV scale needs both directions")),
        };
        if !scale.is_finite() {
            return Err(self.problem("its UV map has no area"));
        }
        Ok(Rest::Pattern {
            corners: self
                .uv
                .iter()
                .map(|t| t.map(|c| (c * scale).to_array()))
                .collect(),
        })
    }

    /// Fold angle of every inner edge that is an edge of the modelled mesh.
    fn folds(&self, points: &[[f32; 3]]) -> Vec<([u32; 2], f32)> {
        let at = |i: u32| Vec3::from(points[i as usize]);
        let mut open: HashMap<[u32; 2], (u32, u32)> = HashMap::new();
        let mut out = vec![];
        for (t, face) in self.triangles.iter().enumerate() {
            for k in 0..3 {
                let [a, b, c] = [face[k], face[(k + 1) % 3], face[(k + 2) % 3]];
                let owner = self.owner[t];
                match open.insert(sorted([a, b]), (c, owner)) {
                    Some((other, first)) if first != owner => {
                        // The first triangle runs along the edge the other way.
                        let angle = cloth::fold_angle(at(b), at(a), at(other), at(c));
                        out.push(([a, b], angle));
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

/// A mesh the cloth follows or hits, over the film.
struct Sampled {
    name: String,
    /// As in its own space at frame 0.
    triangles: Vec<[u32; 3]>,
    track: Track,
}

impl Sampled {
    fn new(name: String) -> Self {
        Self {
            name,
            triangles: vec![],
            track: Track::default(),
        }
    }

    fn push(
        &mut self,
        frame: u32,
        matrix: Mat4,
        points: Vec<[f32; 3]>,
        triangles: impl FnOnce() -> Vec<[u32; 3]>,
    ) -> Result<()> {
        let at = |what: &str| invalid(&format!("'{}' at frame {frame}: {what}", self.name));
        let triangles = triangles();
        if frame == 0 {
            self.triangles = triangles;
        } else if self.triangles != triangles {
            return Err(at("its triangles change during the shot"));
        }
        self.track.push(matrix, points).map_err(|e| at(&e))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Writer(u32),
    Engine(Handle),
}

/// Where one garment of a solve goes.
struct Piece {
    target: Target,
    range: std::ops::Range<usize>,
    smooth: bool,
}

pub(super) struct Source {
    session: Session,
    pieces: Vec<Piece>,
    /// Last film frame. One more is sampled for motion blur.
    last_frame: u32,
    quality: Option<(u32, measure::Quality)>,
}

struct Args {
    c: BaGarmentConfig,
    garments: Vec<BaGarment>,
    materials: Vec<Material>,
    zones: Vec<BaGarmentZone>,
    seams: Vec<BaGarmentSeam>,
    creases: Vec<BaGarmentCrease>,
    chambers: Vec<BaGarmentChamber>,
    bodies: Vec<BaGarmentBody>,
    attachments: Vec<BaGarmentAttachment>,
    ties: Vec<BaGarmentTie>,
    disabled_collisions: Vec<BaGarmentCollisionPair>,
    wind: cloth::Wind,
    weights: Vec<f32>,
    indices: Vec<u32>,
    names: Vec<String>,
    cache: Option<PathBuf>,
}

/// Weights of a vertex group of a garment, if it has the group.
type Groups<'a> = dyn Fn(usize, &str) -> Result<Option<Vec<f32>>> + 'a;

fn span<'a, T>(pool: &'a [T], first: u32, count: usize, what: &str) -> Result<&'a [T]> {
    let first = first as usize;
    first
        .checked_add(count)
        .and_then(|end| pool.get(first..end))
        .ok_or_else(|| invalid(&format!("{what} reach past the end of their pool")))
}

impl Args {
    fn check(&self) -> Result<()> {
        if self.garments.is_empty() {
            return Err(invalid("no garment given"));
        }
        let count = self.garments.len() as u32;
        if self.c.struct_size as usize != size_of::<BaGarmentConfig>() {
            return Err(invalid("BaGarmentConfig has an unknown size"));
        }
        if self
            .garments
            .iter()
            .any(|g| g.struct_size as usize != size_of::<BaGarment>())
        {
            return Err(invalid("BaGarment has an unknown size"));
        }
        if self
            .attachments
            .iter()
            .any(|a| a.struct_size as usize != size_of::<BaGarmentAttachment>())
        {
            return Err(invalid("BaGarmentAttachment has an unknown size"));
        }
        if self
            .ties
            .iter()
            .any(|t| t.struct_size as usize != size_of::<BaGarmentTie>())
        {
            return Err(invalid("BaGarmentTie has an unknown size"));
        }
        if self
            .disabled_collisions
            .iter()
            .any(|p| p.struct_size as usize != size_of::<BaGarmentCollisionPair>())
        {
            return Err(invalid("BaGarmentCollisionPair has an unknown size"));
        }
        let owners = (self.zones.iter().map(|z| z.garment))
            .chain(self.seams.iter().map(|s| s.garment))
            .chain(self.creases.iter().map(|c| c.garment))
            .chain(self.chambers.iter().map(|c| c.garment))
            .chain(self.attachments.iter().map(|a| a.garment))
            .chain(self.ties.iter().flat_map(|t| [t.garment_a, t.garment_b]));
        if let Some(wrong) = owners.into_iter().find(|&g| g >= count) {
            return Err(invalid(&format!("there is no garment {wrong}")));
        }
        let mut seen = std::collections::HashSet::new();
        for id in self.garments.iter().map(|g| g.id) {
            if !seen.insert(id) {
                return Err(invalid("a mesh can be only one garment"));
            }
        }
        for id in self.bodies.iter().map(|b| b.id) {
            if !seen.insert(id) {
                return Err(invalid(
                    "a body is given twice or is a garment of the same solve",
                ));
            }
        }
        if self.c.last_frame >= i32::MAX as u32 - 1 {
            return Err(invalid("last_frame is outside the scene limits"));
        }
        Ok(())
    }

    fn pairs(&self, first: u32, count: u32, what: &str) -> Result<Vec<[u32; 2]>> {
        let items = span(&self.indices, first, count as usize * 2, what)?;
        Ok(items.as_chunks::<2>().0.to_vec())
    }

    /// Joins the modelled mesh, its poses and everything said about garment `at`.
    fn garment(
        &self,
        at: usize,
        cage: &Cage,
        track: &Track,
        group: &Groups<'_>,
    ) -> Result<cloth::Garment> {
        let g = &self.garments[at];
        let n = cage.points.len();
        let positions = track.world(0);
        if positions.len() != n {
            return Err(cage.problem("modifiers that move it change its vertices"));
        }
        let matrix = track.matrix(0).unwrap_or(Mat4::IDENTITY);
        let modelled = || -> Vec<[f32; 3]> {
            let world = |p: &[f32; 3]| matrix.transform_point3(Vec3::from(*p)).to_array();
            cage.points.iter().map(world).collect()
        };
        let warp = matrix.transform_vector3(g.warp.into()).to_array();
        let (rest, shape) = match g.rest {
            BA_GARMENT_REST_MESH => {
                let positions = modelled();
                (
                    Rest::Shape {
                        positions: positions.clone(),
                        warp,
                    },
                    positions,
                )
            }
            BA_GARMENT_REST_POSE => {
                let shape = positions.clone();
                (
                    Rest::Shape {
                        positions: shape.clone(),
                        warp,
                    },
                    shape,
                )
            }
            BA_GARMENT_REST_UV => (cage.pattern(g.uv_scale, &modelled())?, positions.clone()),
            _ => return Err(cage.problem("unknown rest shape")),
        };
        let folds = match (g.folds, g.rest) {
            (BA_GARMENT_FOLDS_AUTO, BA_GARMENT_REST_UV) | (BA_GARMENT_FOLDS_FLAT, _) => {
                RestFold::Flat
            }
            (BA_GARMENT_FOLDS_AUTO | BA_GARMENT_FOLDS_SHAPE, _) => RestFold::FromShape,
            _ => return Err(cage.problem("unknown rest folds")),
        };
        let table = |m: u32| {
            let known = self.materials.get(m as usize).cloned();
            known.ok_or_else(|| cage.problem(format!("there is no material {m}")))
        };
        let mut materials = vec![];
        let mut triangle_material = vec![];
        if g.face_material_count == 0 {
            materials.push(table(g.material)?);
        } else {
            let count = g.face_material_count as usize;
            if count != cage.faces {
                return Err(cage.problem("face materials need one entry per face"));
            }
            let given = span(
                &self.indices,
                g.first_face_material,
                count,
                "face materials",
            )?;
            let mut slots = BTreeMap::new();
            for &m in given {
                if let std::collections::btree_map::Entry::Vacant(slot) = slots.entry(m) {
                    slot.insert(materials.len() as u32);
                    materials.push(table(m)?);
                }
            }
            triangle_material = cage
                .owner
                .iter()
                .map(|&f| slots[&given[f as usize]])
                .collect();
        }
        let per_face = |first: u32, count: u32, what: &str| -> Result<Vec<u32>> {
            if count == 0 {
                return Ok(vec![]);
            }
            if count as usize != cage.faces {
                return Err(cage.problem(format!("{what} need one entry per face")));
            }
            let given = span(&self.indices, first, count as usize, what)?;
            Ok(cage.owner.iter().map(|&f| given[f as usize]).collect())
        };
        let triangle_layer = per_face(g.first_face_layer, g.face_layer_count, "face layers")?;
        let triangle_part = per_face(g.first_face_part, g.face_part_count, "face parts")?;
        let mut out = cloth::Garment {
            name: cage.name.clone(),
            positions,
            triangles: cage.triangles.clone(),
            rest,
            folds,
            materials,
            triangle_material,
            layer: g.layer,
            triangle_layer,
            triangle_part,
            pins: vec![],
            pin_stiffness: vec![],
            elastic: vec![],
            stiffness: vec![],
            creases: vec![],
            seams: vec![],
            chambers: vec![],
            attachments: vec![],
        };
        let own = |garment: u32| garment as usize == at;
        for z in self.zones.iter().filter(|z| own(z.garment)) {
            let weights = if z.group != u32::MAX {
                let name = self.names.get(z.group as usize);
                let name = name.ok_or_else(|| cage.problem("a zone names no vertex group"))?;
                group(at, name)?
                    .ok_or_else(|| cage.problem(format!("has no vertex group '{name}'")))?
            } else if z.count > 0 {
                span(&self.weights, z.first, z.count as usize, "zone weights")?.to_vec()
            } else {
                vec![1.; n]
            };
            if weights.len() != n || !weights.iter().all(|w| (0. ..=1.).contains(w)) {
                return Err(cage.problem("a zone needs one weight from 0 to 1 per vertex"));
            }
            let [first, second] = z.value;
            match z.kind {
                BA_GARMENT_ZONE_PIN => {
                    out.pins.resize(n, 0.);
                    for (pin, w) in out.pins.iter_mut().zip(weights) {
                        *pin = pin.max(w * first);
                    }
                }
                BA_GARMENT_ZONE_ELASTIC => {
                    out.elastic.resize(n, [1.; 2]);
                    for ([warp, weft], w) in out.elastic.iter_mut().zip(weights) {
                        *warp *= 1. + (first - 1.) * w;
                        *weft *= 1. + (second - 1.) * w;
                    }
                }
                BA_GARMENT_ZONE_STIFFEN => {
                    out.stiffness.resize(n, 1.);
                    for (stiffness, w) in out.stiffness.iter_mut().zip(weights) {
                        *stiffness *= 1. + (first - 1.) * w;
                    }
                }
                BA_GARMENT_ZONE_PIN_STIFFNESS => {
                    if first.is_nan() || first < 0. {
                        return Err(cage.problem("pin stiffness must be non-negative"));
                    }
                    out.pin_stiffness.resize(n, 0.);
                    for (k, w) in out.pin_stiffness.iter_mut().zip(weights) {
                        if w > 0. {
                            *k += w * first;
                        }
                    }
                }
                _ => return Err(cage.problem("unknown kind of zone")),
            }
        }
        for s in self.seams.iter().filter(|s| own(s.garment)) {
            let pairs = if s.count == 0 {
                cage.threads.clone()
            } else {
                self.pairs(s.first, s.count, "seams")?
            };
            if pairs.is_empty() {
                return Err(cage.problem("a seam without pairs needs edges without faces"));
            }
            out.seams.push(cloth::Seam {
                pairs,
                start_frame: s.start_frame.saturating_add(self.c.settle_frames),
                frames: s.frames,
            });
        }
        let mut modelled_folds = None;
        for c in self.creases.iter().filter(|c| own(c.garment)) {
            let known = modelled_folds.get_or_insert_with(|| cage.folds(&shape));
            let mut press = |edge, angle| {
                out.creases.push(cloth::Crease {
                    edge,
                    angle,
                    stiffness: c.stiffness,
                });
            };
            if c.count == 0 {
                let folded = known.iter().filter(|(_, a)| a.abs() >= c.min_angle);
                folded.for_each(|&(edge, angle)| press(edge, angle));
                continue;
            }
            let angles: HashMap<_, _> = known.iter().map(|&(e, a)| (sorted(e), a)).collect();
            for edge in self.pairs(c.first, c.count, "creases")? {
                let Some(&own) = angles.get(&sorted(edge)) else {
                    return Err(cage.problem(format!(
                        "a crease needs an edge between two faces, {}-{} is none",
                        edge[0], edge[1]
                    )));
                };
                press(edge, if c.keep_angle != 0 { own } else { c.angle });
            }
        }
        for c in self.chambers.iter().filter(|c| own(c.garment)) {
            let mut inside = vec![c.count == 0; cage.faces];
            for &f in span(&self.indices, c.first, c.count as usize, "chamber faces")? {
                *inside
                    .get_mut(f as usize)
                    .ok_or_else(|| cage.problem(format!("there is no face {f}")))? = true;
            }
            let triangles = (0..cage.owner.len() as u32)
                .filter(|&t| inside[cage.owner[t as usize] as usize])
                .collect();
            out.chambers.push(cloth::Chamber {
                triangles,
                pressure: c.pressure,
                sealed: c.sealed != 0,
            });
        }
        for a in self.attachments.iter().filter(|a| own(a.garment)) {
            out.attachments.push(cloth::Attachment {
                vertex: a.vertex,
                body: a.body,
                triangle: a.triangle,
                barycentric: a.barycentric,
                offset: a.offset,
                normal_stiffness: a.normal_stiffness,
                tangent_stiffness: a.tangent_stiffness,
            });
        }
        Ok(out)
    }

    fn shot(
        &self,
        cages: &mut [Cage],
        cloths: Vec<Sampled>,
        mut bodies: Vec<Sampled>,
        group: &Groups<'_>,
    ) -> Result<Shot> {
        for (cage, cloth) in cages.iter_mut().zip(&cloths) {
            if cloth.track.mirrored() {
                cage.mirror();
            }
        }
        for body in bodies.iter_mut().filter(|b| b.track.mirrored()) {
            body.triangles.iter_mut().for_each(|t| t.swap(1, 2));
        }
        let garments = (cages.iter().zip(&cloths).enumerate())
            .map(|(i, (cage, s))| self.garment(i, cage, &s.track, group))
            .collect::<Result<Vec<_>>>()?;
        let c = self.c;
        Ok(Shot {
            config: cloth::Config {
                fps: c.fps,
                gravity: c.gravity,
                air_density: c.air_density,
                wind: self.wind,
                substeps: (c.substeps != 0).then_some(c.substeps),
                damping: c.damping,
                self_collision: c.self_collision != 0,
                ties: self
                    .ties
                    .iter()
                    .map(|t| cloth::Tie {
                        garment_a: t.garment_a,
                        vertex_a: t.vertex_a,
                        garment_b: t.garment_b,
                        vertex_b: t.vertex_b,
                        t: t.t,
                        rest_length: t.rest_length,
                        stiffness: t.stiffness,
                    })
                    .collect(),
                disabled_collisions: self
                    .disabled_collisions
                    .iter()
                    .map(|p| [p.part_a, p.part_b])
                    .collect(),
                timeout: match c.timeout_ms {
                    0 => cloth::Config::default().timeout,
                    u32::MAX => None,
                    ms => Some(std::time::Duration::from_millis(u64::from(ms))),
                },
                cancel: None,
            },
            garments,
            bodies: (bodies.iter().zip(&self.bodies))
                .map(|(s, b)| cloth::Body {
                    name: s.name.clone(),
                    positions: s.track.world(0),
                    triangles: s.triangles.clone(),
                    friction: b.friction,
                    gap: b.gap,
                })
                .collect(),
            cloth: cloths.into_iter().map(|s| s.track).collect(),
            body: bodies.into_iter().map(|s| s.track).collect(),
            settle: c.settle_frames,
        })
    }

    /// Film frames to sample: one after the last, where motion blur ends.
    fn frames(&self) -> std::ops::RangeInclusive<u32> {
        0..=self.c.last_frame + 1
    }

    /// Adds the solve to the film, or the same one from before with what it solved.
    fn finish(
        &self,
        film: &mut film::Timeline,
        shot: Shot,
        targets: Vec<Target>,
        before: &[Arc<Mutex<Source>>],
    ) -> Result<u32> {
        let session = Session::new(shot, self.cache.as_deref()).map_err(|e| invalid(&e))?;
        let mut pieces = Vec::with_capacity(targets.len());
        let mut start = 0;
        for ((target, g), given) in targets
            .into_iter()
            .zip(&session.shot().garments)
            .zip(&self.garments)
        {
            let end = start + g.positions.len();
            pieces.push(Piece {
                target,
                range: start..end,
                smooth: given.smooth != 0,
            });
            start = end;
        }
        let index = u32::try_from(film.garments.len()).map_err(|_| invalid("garment count"))?;
        for source in before {
            let mut old = locked(source)?;
            if old.session.key() == session.key() && old.session.store() == session.store() {
                old.pieces = pieces;
                film.garments.push(source.clone());
                return Ok(index);
            }
        }
        film.garments.push(Arc::new(Mutex::new(Source {
            session,
            pieces,
            last_frame: self.c.last_frame,
            quality: None,
        })));
        Ok(index)
    }
}

/// Solved points of one object of an engine scene in its own space, by frame.
/// The last frame stays.
#[derive(Clone)]
pub(super) struct Baked {
    pub object: Handle,
    pub frames: Arc<Vec<Vec<[f32; 3]>>>,
}

/// Everything that takes the place of a mesh of an engine scene in a frame.
#[derive(Clone, Default)]
pub(super) struct Dressing {
    pub garments: Vec<Arc<Mutex<Source>>>,
    pub cloths: Vec<Baked>,
}

impl Dressing {
    pub fn is_empty(&self) -> bool {
        self.garments.is_empty() && self.cloths.is_empty()
    }
}

/// Whether an object of an engine scene is one of the garments.
pub(super) fn wears(sources: &[Arc<Mutex<Source>>], object: Handle) -> Result<bool> {
    for source in sources {
        if (locked(source)?.pieces.iter()).any(|p| p.target == Target::Engine(object)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Fails when a mesh already belongs to another solve.
fn free(sources: &[Arc<Mutex<Source>>], target: Target, cage: &Cage) -> Result<()> {
    for source in sources {
        if locked(source)?.pieces.iter().any(|p| p.target == target) {
            return Err(cage.problem("is already part of another solve"));
        }
    }
    Ok(())
}

fn locked(source: &Mutex<Source>) -> Result<std::sync::MutexGuard<'_, Source>> {
    source.lock().map_err(|_| engine("garment source poisoned"))
}

impl Source {
    pub fn solved(&self) -> u64 {
        self.session.report().solved.into()
    }

    /// Each garment with its positions in its own space.
    fn each(
        &mut self,
        frame: u32,
        mut put: impl FnMut(&Piece, Vec<[f32; 3]>) -> Result<()>,
    ) -> Result<()> {
        if frame > self.last_frame + 1 {
            return Err(engine(format!(
                "garments are solved up to frame {}, frame {frame} was asked for: raise last_frame",
                self.last_frame
            )));
        }
        let points = self.session.frame(frame).map_err(engine)?;
        for (piece, track) in self.pieces.iter().zip(&self.session.shot().cloth) {
            let matrix = track
                .matrix(frame)
                .ok_or_else(|| engine("missing garment pose"))?;
            let inverse = matrix.inverse();
            let local = points[piece.range.clone()]
                .iter()
                .map(|p| inverse.transform_point3(Vec3::from(*p)).to_array());
            put(piece, local.collect())?;
        }
        Ok(())
    }

    /// Puts the garments of a writer scene in place. Its modifiers come after.
    pub fn dress(&mut self, scene: &mut Scene, frame: u32) -> Result<()> {
        self.each(frame, |piece, points| {
            let Target::Writer(id) = piece.target else {
                return Err(engine("a garment belongs to another kind of scene"));
            };
            let old = &mut scene.meshes[id as usize].geometry.positions;
            if old.len() != points.len() {
                return Err(invalid(
                    "a garment's vertices changed: declare the garments again",
                ));
            }
            *old = points;
            Ok(())
        })
    }

    fn stats(&mut self) -> Result<BaGarmentStats> {
        let r = self.session.report();
        if self
            .quality
            .as_ref()
            .is_none_or(|(frame, _)| *frame != r.frame)
        {
            let points = self.session.frame(r.frame).map_err(engine)?;
            let shot = self.session.shot();
            let cloth = measure::Cloth::new(&shot.garments).map_err(engine)?;
            let bodies: Vec<cloth::Body> = (shot.bodies.iter().zip(&shot.body))
                .map(|(b, track)| cloth::Body {
                    positions: track.world(r.frame),
                    ..b.clone()
                })
                .collect();
            let quality = cloth.quality(&points, &bodies).map_err(engine)?;
            self.quality = Some((r.frame, quality));
        }
        let (_, q) = self.quality.as_ref().unwrap();
        Ok(BaGarmentStats {
            frame: r.frame,
            vertices: r.vertices,
            triangles: r.triangles,
            solved: r.solved,
            loaded: r.loaded,
            damaged: r.damaged,
            crossings: q.crossings.len() as u32,
            inside: q.bodies.iter().map(|b| b.vertices.len() as u32).sum(),
            warp: [q.strain.warp.p01, q.strain.warp.p99],
            weft: [q.strain.weft.p01, q.strain.weft.p99],
            solve_ms: r.solve_ms,
        })
    }
}

fn declare_in_writer(d: &mut Document, args: &Args) -> Result<u32> {
    let mut cages = vec![];
    for g in &args.garments {
        let mesh = film::mesh(d, g.id).map_err(|_| invalid("garment mesh index"))?;
        let cage = Cage::new(mesh.name.clone(), &mesh.geometry)?;
        if d.film.objects.cloth.contains_key(&g.id) || d.film.objects.curves.contains_key(&g.id) {
            return Err(cage.problem("already has cloth or strands"));
        }
        let stack = d.film.modifiers.get(&g.id).into_iter().flatten();
        if stack
            .clone()
            .any(|m| m.kind == model::BA_MOD_MESH_SEQUENCE_CACHE)
        {
            return Err(cage.problem("is replaced by its mesh sequence"));
        }
        free(&d.film.garments, Target::Writer(g.id), &cage)?;
        cages.push(cage);
    }
    let named = |d: &Document, id: u32| {
        let mesh = d.scene.meshes.get(id as usize);
        let mesh = mesh.ok_or_else(|| invalid("garment body mesh index"))?;
        Ok(Sampled::new(mesh.name.clone()))
    };
    let mut cloths = args
        .garments
        .iter()
        .map(|g| named(d, g.id))
        .collect::<Result<Vec<_>>>()?;
    let mut bodies = args
        .bodies
        .iter()
        .map(|b| named(d, b.id))
        .collect::<Result<Vec<_>>>()?;
    // Modifiers of a garment run after the cloth, so its pins must not see them.
    let after: Vec<_> = (args.garments.iter())
        .filter_map(|g| Some((g.id, d.film.modifiers.remove(&g.id)?)))
        .collect();
    let sampled = args.frames().try_for_each(|frame| {
        let s = d.film.geometry(&d.scene, frame)?;
        let ids = args.garments.iter().map(|g| (g.id, false));
        let ids = ids.chain(args.bodies.iter().map(|b| (b.id, true)));
        for ((id, solid), out) in ids.zip(cloths.iter_mut().chain(&mut bodies)) {
            let mesh = &s.meshes[id as usize];
            let matrix = scene::mat4_from_transform(&mesh.transform).map_err(engine)?;
            out.push(frame, matrix, mesh.geometry.positions.clone(), || {
                if solid {
                    model::unpack(&mesh.geometry).indices
                } else {
                    vec![]
                }
            })?;
        }
        Ok(())
    });
    d.film.modifiers.extend(after);
    sampled?;
    let groups = &d.film.objects.vertex_groups;
    let shot = args.shot(&mut cages, cloths, bodies, &|i, name| {
        Ok(groups.get(&(args.garments[i].id, name.to_owned())).cloned())
    })?;
    let targets = args.garments.iter().map(|g| Target::Writer(g.id)).collect();
    let index = args.finish(&mut d.film, shot, targets, &[])?;
    for g in args.garments.iter().filter(|g| g.smooth != 0) {
        // Normals made for the modelled pose are wrong in every other one.
        d.film.custom_normals.remove(&g.id);
        d.film.smooth.insert(g.id, 180.);
    }
    Ok(index)
}

/// Modifiers that carry a mesh along with something else. The cloth takes the
/// place right after the last one: its pins follow what comes before, and
/// everything after, such as thickness and subdivision, sees the solved cloth.
fn carries(kind: &str) -> bool {
    matches!(
        kind,
        "ARMATURE"
            | "LATTICE"
            | "CURVE"
            | "HOOK"
            | "MESH_DEFORM"
            | "SURFACE_DEFORM"
            | "LAPLACIANDEFORM"
            | "MESH_CACHE"
            | "MESH_SEQUENCE_CACHE"
            | "CLOTH"
            | "SOFT_BODY"
    )
}

/// Switches off the modifiers before the place of the cloth, or those after it.
pub(super) fn mute(eng: &mut NativeEngine, object: Handle, before: bool) -> Result<()> {
    let shim = engine::shim_err;
    let stack = eng.modifiers(object).map_err(shim)?;
    let kinds = stack.iter().map(|&m| eng.modifier_kind(m).map(carries));
    let kinds = kinds
        .collect::<ba_core::dom::Result<Vec<_>>>()
        .map_err(shim)?;
    let place = kinds.iter().rposition(|&c| c).map_or(0, |i| i + 1);
    let muted = if before { 0..place } else { place..stack.len() };
    for i in muted {
        // An edit can move the records of the stack.
        let modifier = eng.modifiers(object).map_err(shim)?[i];
        eng.set_bool(modifier, "show_render", false).map_err(shim)?;
    }
    Ok(())
}

/// Puts all garments and cloths in place in the document. For use under a checkpoint
/// only: it replaces the pose, shape keys and driving modifiers of the meshes.
pub(super) fn dress(eng: &mut NativeEngine, dressing: &Dressing, frame: u32) -> Result<()> {
    for source in &dressing.garments {
        locked(source)?.each(frame, |piece, points| {
            let Target::Engine(object) = piece.target else {
                return Err(engine("a garment belongs to another kind of scene"));
            };
            let stale: &[_] = match piece.smooth {
                true => &["custom_normal", "sharp_face", "sharp_edge"],
                false => &[],
            };
            put(eng, object, &points, stale)
        })?;
    }
    for cloth in &dressing.cloths {
        let last = cloth.frames.len().saturating_sub(1);
        if let Some(points) = cloth.frames.get((frame as usize).min(last)) {
            put(eng, cloth.object, points, &["custom_normal"])?;
        }
    }
    Ok(())
}

/// Gives a mesh solved points and removes the attributes that no longer fit them.
fn put(eng: &mut NativeEngine, object: Handle, points: &[[f32; 3]], stale: &[&str]) -> Result<()> {
    let shim = engine::shim_err;
    // The author may have deleted the object since.
    if eng.kind(object).ok() != Some(ba_core::dom::Kind::Object) {
        return Ok(());
    }
    let data = eng.ptr(object, "data").map_err(shim)?;
    let mut mesh = data.ok_or_else(|| invalid("a garment lost its mesh"))?;
    if eng.value(mesh).map_err(shim)?.int("id.us") > 1 {
        mesh = eng.copy_id(mesh).map_err(shim)?;
        eng.set_ptr(object, "data", Some(mesh)).map_err(shim)?;
    }
    if eng.kind(mesh).ok() == Some(ba_core::dom::Kind::Curves) {
        let count = eng.curves_point_count(mesh).map_err(shim)?;
        if count != points.len() {
            return Err(invalid(&format!(
                "'{}' has other points now than its solved curves: declare it again",
                engine::read_id_name(eng, object)
            )));
        }
        return engine::curve_ops::write_points(eng, mesh, points, None);
    }
    let value = eng.value(mesh).map_err(shim)?;
    let count = value.int("verts_num").max(value.int("totvert"));
    if count != points.len() as i64 {
        return Err(invalid(&format!(
            "'{}' has other vertices now than its solved cloth: declare it again",
            engine::read_id_name(eng, object)
        )));
    }
    eng.mesh_detach_shape_keys(mesh).map_err(shim)?;
    eng.foreach_set_floats(mesh, "vertices", "co", points.as_flattened())
        .map_err(shim)?;
    for name in stale {
        remove_attribute(eng, mesh, name)?;
    }
    mute(eng, object, true)
}

fn remove_attribute(eng: &mut NativeEngine, mesh: Handle, name: &str) -> Result<()> {
    let value = eng.value(mesh).map_err(engine::shim_err)?;
    let there = (value.array("attribute_storage.dna_attributes")).any(|a| a.string("name") == name);
    if there {
        eng.mesh_attribute_remove(mesh, name)
            .map_err(engine::shim_err)?;
    }
    Ok(())
}

pub(super) fn affine(a: ba_data_abi::scene_graph::Affine) -> Mat4 {
    Mat4::from_cols_array(&[
        a[0], a[4], a[8], 0., a[1], a[5], a[9], 0., a[2], a[6], a[10], 0., a[3], a[7], a[11], 1.,
    ])
}

type Evaluated = (ba_data_abi::scene_graph::Id, Mat4, Vec<[f32; 3]>);

/// Evaluated points of an object in its own space.
pub(super) fn evaluated(
    eng: &NativeEngine,
    snapshot: &ba_data_abi::scene_graph::Snapshot,
    name: &str,
) -> Result<Option<Evaluated>> {
    let Some(entity) = eng
        .object_entity_id(name)
        .and_then(|id| snapshot.entity(id))
    else {
        return Ok(None);
    };
    let Some(view) = snapshot.mesh_view(entity.geometry) else {
        return Ok(None);
    };
    let points = (0..view.positions.len())
        .map(|i| view.position(i).ok_or_else(|| engine("truncated mesh")))
        .collect::<Result<_>>()?;
    Ok(Some((entity.geometry, affine(entity.transform), points)))
}

/// Triangles of an evaluated mesh.
pub(super) fn mesh_triangles(
    snapshot: &ba_data_abi::scene_graph::Snapshot,
    mesh: ba_data_abi::scene_graph::Id,
) -> impl Iterator<Item = [u32; 3]> + '_ {
    let corner = |c: [u8; 4]| u32::from_le_bytes(c);
    let indices = snapshot.mesh_view(mesh).map(|view| view.indices);
    (indices.into_iter().flatten())
        .map(move |t| [0, 4, 8].map(|k| corner(t[k..k + 4].try_into().unwrap())))
}

fn sample_engine(
    ctx: &mut engine::EngineCtx<'_>,
    args: &Args,
    cloths: &mut [Sampled],
    bodies: &mut [Sampled],
    objects: &[Handle],
) -> Result<()> {
    // Garments of an earlier solve can be bodies of this one.
    let worn = ctx.overlay.dressing();
    let eng = &mut *ctx.engine;
    for &object in &objects[..cloths.len()] {
        mute(eng, object, false)?;
    }
    for frame in args.frames() {
        eng.frame_set(frame as i32).map_err(engine::shim_err)?;
        dress(eng, &worn, frame)?;
        eng.flush_deferred_eval().map_err(engine::shim_err)?;
        eng.flush_deferred().map_err(engine::shim_err)?;
        let snapshot = eng.snapshot();
        let count = cloths.len();
        for (i, out) in cloths.iter_mut().chain(&mut *bodies).enumerate() {
            let Some((mesh, matrix, points)) = evaluated(eng, &snapshot, &out.name)? else {
                return Err(invalid(&format!(
                    "'{}' has no mesh at frame {frame}: is it in the scene?",
                    out.name
                )));
            };
            out.push(frame, matrix, points, || match i >= count {
                true => mesh_triangles(&snapshot, mesh).collect(),
                false => vec![],
            })?;
        }
    }
    Ok(())
}

fn declare_in_engine(ctx: &mut engine::EngineCtx<'_>, args: &Args) -> Result<u32> {
    let mut cages = vec![];
    let mut objects = vec![];
    for g in &args.garments {
        let (object, mesh) = ctx.resolve_mesh_object(g.id)?;
        let geometry = ctx.engine.mesh_geometry(mesh).map_err(engine::shim_err)?;
        let geometry = engine::mesh_ops::dom_to_writer_geo(&geometry);
        let cage = Cage::new(ctx.object_name_str(object), &geometry)?;
        let dressing = ctx.overlay.dressing();
        free(&dressing.garments, Target::Engine(object), &cage)?;
        if dressing.cloths.iter().any(|c| c.object == object) {
            return Err(cage.problem("already has cloth or strands"));
        }
        cages.push(cage);
        objects.push(object);
    }
    for b in &args.bodies {
        objects.push(ctx.resolve_mesh_object(b.id)?.0);
    }
    let mut cloths: Vec<_> = objects
        .iter()
        .map(|&o| Sampled::new(ctx.object_name_str(o)))
        .collect();
    let mut bodies = cloths.split_off(cages.len());
    let checkpoint = ctx.engine.checkpoint();
    let sampled = sample_engine(ctx, args, &mut cloths, &mut bodies, &objects);
    let restored = ctx.engine.restore(&checkpoint).map_err(engine::shim_err);
    sampled.and(restored)?;
    let eng = &*ctx.engine;
    let shot = args.shot(&mut cages, cloths, bodies, &|i, name| {
        let names = eng
            .mesh_vertex_group_names(objects[i])
            .map_err(engine::shim_err)?;
        if !names.iter().any(|n| n == name) {
            return Ok(None);
        }
        let weights = eng.mesh_vertex_group_weights(objects[i], name);
        weights.map(Some).map_err(engine::shim_err)
    })?;
    let targets = objects[..cages.len()]
        .iter()
        .map(|&o| Target::Engine(o))
        .collect();
    let before = ctx.overlay.prev_garments.clone();
    args.finish(&mut ctx.overlay.ensure_doc().film, shot, targets, &before)
}

/// Evaluated garment meshes when the shutter opens, halfway and when it closes.
pub(super) type Exposed = Vec<(ba_data_abi::scene_graph::Id, [Vec<[f32; 3]>; 3])>;

/// Samples the garments and cloths of a dressed scene over the shutter. The caller
/// restores the document, which is left at another frame.
pub(super) fn expose(
    eng: &mut NativeEngine,
    dressing: &Dressing,
    frame: u32,
    snapshot: &ba_data_abi::scene_graph::Snapshot,
) -> Result<Exposed> {
    let [open, close] = snapshot.render_settings().shutter;
    if open == close {
        return Ok(vec![]);
    }
    if !(open <= 0. && close >= 0.) || !(close - open).is_finite() {
        return Err(engine("invalid shutter for garment motion blur"));
    }
    let mut objects: Vec<_> = dressing.cloths.iter().map(|c| c.object).collect();
    for source in &dressing.garments {
        for piece in &locked(source)?.pieces {
            if let Target::Engine(object) = piece.target {
                objects.push(object);
            }
        }
    }
    objects.retain(|&object| eng.kind(object).is_ok());
    let names: Vec<_> = (objects.iter())
        .map(|&object| engine::read_id_name(eng, object))
        .collect();
    let times = [open, open + (close - open) * 0.5, close].map(|t| (frame as f32 + t).max(0.));
    let mut poses: BTreeMap<u32, Vec<Option<Evaluated>>> = BTreeMap::new();
    let mut wanted: Vec<u32> = times
        .iter()
        .flat_map(|t| [t.floor(), t.ceil()])
        .map(|t| t as u32)
        .collect();
    wanted.push(frame);
    wanted.sort_unstable();
    wanted.dedup();
    for at in wanted {
        let other;
        let from = if at == frame {
            snapshot
        } else {
            eng.frame_set(at as i32).map_err(engine::shim_err)?;
            dress(eng, dressing, at)?;
            eng.flush_deferred_eval().map_err(engine::shim_err)?;
            eng.flush_deferred().map_err(engine::shim_err)?;
            other = eng.snapshot();
            &*other
        };
        let row = names
            .iter()
            .map(|n| evaluated(eng, from, n))
            .collect::<Result<_>>()?;
        poses.insert(at, row);
    }
    let mut out = vec![];
    for (i, name) in names.iter().enumerate() {
        let Some((mesh, _, now)) = &poses[&frame][i] else {
            continue;
        };
        let at = |t: f32| -> Result<Vec<[f32; 3]>> {
            let ends = [t.floor(), t.ceil()].map(|t| poses[&(t as u32)][i].as_ref());
            let [Some((_, _, a)), Some((_, _, b))] = ends else {
                return Err(engine(format!(
                    "garment '{name}' vanishes within the exposure"
                )));
            };
            if a.len() != now.len() || b.len() != now.len() {
                return Err(engine(format!(
                    "modifiers of garment '{name}' change its vertices within the exposure"
                )));
            }
            let mix = |(a, b): (&[f32; 3], &[f32; 3])| {
                Vec3::from(*a).lerp(Vec3::from(*b), t.fract()).to_array()
            };
            Ok(a.iter().zip(b).map(mix).collect())
        };
        out.push((*mesh, [at(times[0])?, at(times[1])?, at(times[2])?]));
    }
    Ok(out)
}

/// Gives evaluated garment meshes their motion within the shutter.
pub(super) fn blur(graph: &mut ba_data_abi::scene_graph::Scene, exposed: Exposed) -> anyhow::Result<()> {
    let [open, close] = graph.render.shutter;
    let [num, den] = graph.fps;
    anyhow::ensure!(num != 0 && den != 0, "invalid frame rate for motion blur");
    let seconds = [open, open + (close - open) * 0.5, close].map(|t| t * den as f32 / num as f32);
    for (id, poses) in exposed {
        let bytes = seconds.into_iter().flat_map(scene::color_bytes).collect();
        let times = graph.resources.raw(5, bytes)?;
        let mut hashes = vec![];
        for mut pose in poses {
            for v in pose.iter_mut().flatten() {
                *v = scene::canonical_zero(*v);
            }
            let mut bytes = Vec::with_capacity(size_of_val(&pose[..]));
            scene::append_f32_array_bytes(&mut bytes, &pose);
            hashes.push(graph.resources.raw(7, bytes)?);
        }
        let values = graph.resources.raw(1, hashes.into_flattened())?;
        let deform = graph.resources.motion(&ba_data_abi::scene_graph::Motion {
            mode: 2,
            n: 3,
            open: seconds[0],
            close: seconds[2],
            times,
            values,
        })?;
        let mesh = graph.meshes.get_mut(&id);
        mesh.ok_or_else(|| anyhow::anyhow!("missing garment mesh"))?
            .deform = deform;
    }
    Ok(())
}

/// # Safety
/// All pointers are readable for their counts; names, cache_dir and wind may be null. See baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_garments(
    scene: u64,
    cfg: *const BaGarmentConfig,
    garments: *const BaGarment,
    garment_count: usize,
    materials: *const BaGarmentMaterial,
    material_count: usize,
    zones: *const BaGarmentZone,
    zone_count: usize,
    seams: *const BaGarmentSeam,
    seam_count: usize,
    creases: *const BaGarmentCrease,
    crease_count: usize,
    chambers: *const BaGarmentChamber,
    chamber_count: usize,
    bodies: *const BaGarmentBody,
    body_count: usize,
    wind: *const BaGarmentWind,
    weights: *const f32,
    weight_count: usize,
    indices: *const u32,
    index_count: usize,
    names: *const c_char,
    cache_dir: *const c_char,
    out: *mut u32,
) -> BaStatus {
    unsafe {
        ba_scene_garments_ex(
            scene,
            cfg,
            garments,
            garment_count,
            materials,
            material_count,
            zones,
            zone_count,
            seams,
            seam_count,
            creases,
            crease_count,
            chambers,
            chamber_count,
            bodies,
            body_count,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            wind,
            weights,
            weight_count,
            indices,
            index_count,
            names,
            cache_dir,
            out,
        )
    }
}

/// # Safety
/// All pointers are readable for their counts; names, cache_dir and wind may be null.
/// Sized structs (`BaGarmentConfig`, `BaGarment`, `BaGarmentAttachment`, `BaGarmentTie`,
/// `BaGarmentCollisionPair`) must have `struct_size` set to their `sizeof`. See baku.h.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ba_scene_garments_ex(
    scene: u64,
    cfg: *const BaGarmentConfig,
    garments: *const BaGarment,
    garment_count: usize,
    materials: *const BaGarmentMaterial,
    material_count: usize,
    zones: *const BaGarmentZone,
    zone_count: usize,
    seams: *const BaGarmentSeam,
    seam_count: usize,
    creases: *const BaGarmentCrease,
    crease_count: usize,
    chambers: *const BaGarmentChamber,
    chamber_count: usize,
    bodies: *const BaGarmentBody,
    body_count: usize,
    attachments: *const BaGarmentAttachment,
    attachment_count: usize,
    ties: *const BaGarmentTie,
    tie_count: usize,
    disabled_collisions: *const BaGarmentCollisionPair,
    disabled_collision_count: usize,
    wind: *const BaGarmentWind,
    weights: *const f32,
    weight_count: usize,
    indices: *const u32,
    index_count: usize,
    names: *const c_char,
    cache_dir: *const c_char,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let cfg_ptr = pointer(cfg.cast_mut())?;
        if unsafe { (&raw const (*cfg_ptr.as_ptr()).struct_size).read() } as usize
            != size_of::<BaGarmentConfig>()
        {
            return Err(invalid("BaGarmentConfig has an unknown size"));
        }
        let materials = unsafe { slice(materials, material_count)? };
        let materials = materials.iter().enumerate();
        let wind = if wind.is_null() {
            cloth::Wind::default()
        } else {
            let w = unsafe { pointer(wind.cast_mut())?.read() };
            cloth::Wind {
                velocity: w.velocity,
                gust: w.gust,
                turbulence: w.turbulence,
                eddy: w.eddy,
                seed: w.seed,
            }
        };
        let args = unsafe {
            Args {
                c: cfg_ptr.read(),
                garments: slice(garments, garment_count)?.to_vec(),
                materials: materials
                    .map(|(i, m)| m.named(format!("material {i}")))
                    .collect(),
                zones: slice(zones, zone_count)?.to_vec(),
                seams: slice(seams, seam_count)?.to_vec(),
                creases: slice(creases, crease_count)?.to_vec(),
                chambers: slice(chambers, chamber_count)?.to_vec(),
                bodies: slice(bodies, body_count)?.to_vec(),
                attachments: slice(attachments, attachment_count)?.to_vec(),
                ties: slice(ties, tie_count)?.to_vec(),
                disabled_collisions: slice(disabled_collisions, disabled_collision_count)?.to_vec(),
                wind,
                weights: slice(weights, weight_count)?.to_vec(),
                indices: slice(indices, index_count)?.to_vec(),
                names: match names.is_null() {
                    true => vec![],
                    false => text(names)?.lines().map(str::to_owned).collect(),
                },
                cache: match cache_dir.is_null() {
                    true => None,
                    false => Some(PathBuf::from(path_text(cache_dir)?)),
                },
            }
        };
        args.check()?;
        let index = if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                let first = !ctx.overlay.garment_turn_prepared;
                ctx.overlay.prepare_garment_turn();
                let declared = declare_in_engine(ctx, &args);
                if declared.is_ok() {
                    ctx.overlay.ensure_doc().edited = true;
                    ctx.mark_edited();
                } else if first {
                    ctx.overlay.cancel_garment_turn();
                }
                declared
            })?
        } else {
            with(&SCENES, scene, |d| {
                let index = declare_in_writer(d, &args)?;
                d.edited = true;
                Ok(index)
            })?
        };
        unsafe { out.write(index) };
        Ok(())
    })
}

/// # Safety
/// out points to one writable BaGarmentStats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_garment_stats(
    scene: u64,
    index: u32,
    out: *mut BaGarmentStats,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let find = |film: Option<&film::Timeline>| {
            let source = film.and_then(|f| f.garments.get(index as usize));
            source.cloned().ok_or_else(|| invalid("garment index"))
        };
        let source = if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| find(ctx.overlay.doc.as_ref().map(|d| &d.film)))?
        } else {
            with(&SCENES, scene, |d| find(Some(&d.film)))?
        };
        let stats = locked(&source)?.stats()?;
        unsafe { out.write(stats) };
        Ok(())
    })
}

/// # Safety
/// name is a NUL-terminated UTF-8 fabric; out receives the material.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_garment_material(
    name: *const c_char,
    out: *mut BaGarmentMaterial,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        let out = pointer(out)?;
        let material = Material::named(&name).map_err(|e| invalid(&e))?;
        unsafe { out.write(material.into()) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quads(n: usize) -> Geometry {
        let mut g = Geometry {
            face_offsets: vec![0],
            ..Default::default()
        };
        let step = |i: usize| i as f32 / n as f32;
        for j in 0..=n {
            for i in 0..=n {
                g.positions.push([step(i), 0., step(j)]);
            }
        }
        for j in 0..n {
            for i in 0..n {
                for [a, b] in [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]] {
                    g.corner_verts.push((b * (n + 1) + a) as i32);
                    g.uvs.push([0.5 * step(a), 0.5 * step(b)]);
                }
                g.face_offsets.push(g.corner_verts.len() as i32);
            }
        }
        g
    }

    #[test]
    fn a_grid_gets_alternating_diagonals_and_its_uv_map_becomes_a_pattern() {
        let mut g = quads(6);
        g.edges = vec![[0, 1], [0, 48]];
        let cage = Cage::new("grid".into(), &g).unwrap();
        assert_eq!((cage.triangles.len(), cage.faces), (72, 36));
        assert_eq!(cage.threads, [[0, 48]], "only this edge has no face");
        let mut meet = [0; 49];
        cage.triangles
            .iter()
            .flatten()
            .for_each(|&v| meet[v as usize] += 1);
        let inner = (1..6).flat_map(|j| (1..6).map(move |i| j * 7 + i));
        let spread: Vec<i32> = inner.map(|v| meet[v]).collect();
        assert!(spread.contains(&8) && spread.contains(&4), "{spread:?}");
        assert!((cage.area(&cage.points) - 1.).abs() < 1e-5);

        // Half a unit of UV covers one metre.
        let size = |rest: Rest| {
            let Rest::Pattern { corners } = rest else {
                panic!("not a pattern")
            };
            let all: Vec<_> = corners.into_iter().flatten().collect();
            let max = |k: usize| all.iter().map(|c| c[k]).fold(0., f32::max);
            [max(0), max(1)]
        };
        let auto = size(cage.pattern([0.; 2], &cage.points).unwrap());
        assert!((auto[0] - 1.).abs() < 1e-5 && (auto[1] - 1.).abs() < 1e-5);
        assert_eq!(
            size(cage.pattern([4., 3.], &cage.points).unwrap()),
            [2., 1.5]
        );
        assert!(cage.pattern([1., 0.], &cage.points).is_err());
        g.uvs.clear();
        let bare = Cage::new("bare".into(), &g).unwrap();
        assert!(bare.pattern([0.; 2], &bare.points).is_err());
        g.face_offsets = vec![0, 5];
        assert!(Cage::new("round".into(), &g).is_err());
    }

    #[test]
    fn folds_are_those_of_the_mesh_and_turn_with_its_faces() {
        let mut g = quads(2);
        // Fold the upper half towards +y.
        for p in &mut g.positions {
            if p[2] > 0.5 {
                *p = [p[0], p[2] - 0.5, 0.5];
            }
        }
        let mut cage = Cage::new("fold".into(), &g).unwrap();
        let folds = cage.folds(&cage.points);
        assert_eq!(folds.len(), 4, "cuts through quads are no folds");
        let sharp: Vec<_> = folds.iter().filter(|(_, a)| a.abs() > 1.).collect();
        assert_eq!(sharp.len(), 2);
        let angle = sharp[0].1;
        assert!((angle.abs() - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        cage.mirror();
        let turned = cage.folds(&cage.points);
        let turned = turned.iter().find(|(_, a)| a.abs() > 1.).unwrap().1;
        assert!((turned + angle).abs() < 1e-5);
    }

    /// A curtain of 6 by 6 quads that hangs from its keyed upper edge, over a box.
    fn curtain(s: u64) -> [u32; 2] {
        let g = quads(6);
        let mut ids = [0; 2];
        with(&SCENES, s, |d| {
            ids[0] = film::insert_mesh(d, "Curtain".into(), g.clone(), false)?;
            ids[1] = film::insert_mesh(
                d,
                "Box".into(),
                film::primitive(0, 0.4, 0.4, 0.4, 0)?,
                false,
            )?;
            Ok(())
        })
        .unwrap();
        for (frame, y) in [(0, 0.), (4, 0.4)] {
            assert_eq!(ba_scene_pose(s, ids[0], 3, frame, 0., y, 1.), BaStatus::Ok);
        }
        let top: Vec<f32> = (0..49).map(|i| (i >= 42) as u32 as f32).collect();
        let status =
            unsafe { ba_mesh_set_vertex_group(s, ids[0], c"Rail".as_ptr(), top.as_ptr(), 49) };
        assert_eq!(status, BaStatus::Ok);
        ids
    }

    struct Call {
        config: BaGarmentConfig,
        garment: BaGarment,
        zones: Vec<BaGarmentZone>,
        seams: Vec<BaGarmentSeam>,
        creases: Vec<BaGarmentCrease>,
        chambers: Vec<BaGarmentChamber>,
        weights: Vec<f32>,
        indices: Vec<u32>,
        body: u32,
        materials: Vec<BaGarmentMaterial>,
    }

    fn call([id, body]: [u32; 2]) -> Call {
        let pin = BaGarmentZone {
            garment: 0,
            kind: BA_GARMENT_ZONE_PIN,
            group: 1,
            first: 0,
            count: 0,
            value: [1.; 2],
        };
        Call {
            config: BaGarmentConfig {
                substeps: 8,
                last_frame: 4,
                ..Default::default()
            },
            garment: BaGarment {
                id,
                ..Default::default()
            },
            zones: vec![pin],
            seams: vec![],
            creases: vec![],
            chambers: vec![],
            weights: vec![],
            indices: vec![],
            body,
            materials: vec![Material::named("linen").unwrap().into()],
        }
    }

    impl Call {
        fn run(&self, s: u64) -> BaStatus {
            let body = BaGarmentBody {
                id: self.body,
                friction: 1.,
                gap: 0.001,
            };
            let mut out = 0;
            unsafe {
                ba_scene_garments(
                    s,
                    &self.config,
                    &self.garment,
                    1,
                    self.materials.as_ptr(),
                    self.materials.len(),
                    self.zones.as_ptr(),
                    self.zones.len(),
                    self.seams.as_ptr(),
                    self.seams.len(),
                    self.creases.as_ptr(),
                    self.creases.len(),
                    self.chambers.as_ptr(),
                    self.chambers.len(),
                    &body,
                    1,
                    std::ptr::null(),
                    self.weights.as_ptr(),
                    self.weights.len(),
                    self.indices.as_ptr(),
                    self.indices.len(),
                    c"Hem\nRail".as_ptr(),
                    std::ptr::null(),
                    &mut out,
                )
            }
        }

        /// The garment that the solver gets.
        fn garment(&self, s: u64) -> cloth::Garment {
            assert_eq!(self.run(s), BaStatus::Ok, "{}", last_error_string());
            with(&SCENES, s, |d| {
                let source = d.film.garments.pop().unwrap();
                let garment = locked(&source)?.session.shot().garments[0].clone();
                Ok(garment)
            })
            .unwrap()
        }
    }

    fn scene() -> u64 {
        let mut s = 0;
        assert_eq!(unsafe { ba_scene_new(&mut s) }, BaStatus::Ok);
        s
    }

    #[test]
    fn everything_said_about_a_garment_reaches_the_solver() {
        let s = scene();
        let ids = curtain(s);
        let mut c = call(ids);
        let g = c.garment(s);
        assert_eq!(g.pins.iter().sum::<f32>(), 7.);
        assert_eq!(g.positions[0], [0., 0., 1.], "placed in the world");
        assert!(g.elastic.is_empty() && g.creases.is_empty());
        assert!(matches!(g.folds, RestFold::FromShape));

        c.weights = (0..49).map(|i| (i < 7) as u32 as f32).collect();
        let zone = |kind, value| BaGarmentZone {
            garment: 0,
            kind,
            group: u32::MAX,
            first: 0,
            count: 49,
            value,
        };
        c.zones.push(zone(BA_GARMENT_ZONE_ELASTIC, [0.8, 0.9]));
        c.zones.push(zone(BA_GARMENT_ZONE_STIFFEN, [5., 0.]));
        c.zones.push(BaGarmentZone {
            count: 0,
            ..zone(BA_GARMENT_ZONE_STIFFEN, [2., 0.])
        });
        c.indices = vec![0, 48, 14, 15, 3, 4];
        c.seams.push(BaGarmentSeam {
            count: 1,
            start_frame: 2,
            frames: 10,
            ..Default::default()
        });
        c.creases.push(BaGarmentCrease {
            first: 2,
            count: 1,
            angle: 1.5,
            stiffness: 4.,
            ..Default::default()
        });
        c.creases.push(BaGarmentCrease {
            stiffness: 3.,
            ..Default::default()
        });
        c.chambers.push(BaGarmentChamber {
            first: 4,
            count: 2,
            pressure: 20.,
            sealed: 1,
            ..Default::default()
        });
        c.config.settle_frames = 5;
        c.garment.rest = BA_GARMENT_REST_UV;
        let g = c.garment(s);
        assert_eq!((g.elastic[3], g.elastic[30]), ([0.8, 0.9], [1.; 2]));
        assert_eq!((g.stiffness[3], g.stiffness[30]), (10., 2.));
        let seam = &g.seams[0];
        assert_eq!(
            (&seam.pairs[..], seam.start_frame, seam.frames),
            (&[[0, 48]][..], 7, 10)
        );
        assert_eq!((g.creases[0].edge, g.creases[0].angle), ([14, 15], 1.5));
        assert_eq!(
            g.creases.len(),
            1 + 2 * 6 * 5,
            "every edge between two faces is pressed"
        );
        assert_eq!(g.chambers[0].triangles, [6, 7, 8, 9]);
        assert!(matches!(
            (g.rest, g.folds),
            (Rest::Pattern { .. }, RestFold::Flat)
        ));

        c.materials.push(Material::named("leather").unwrap().into());
        c.indices = (0..36).map(|f| (f < 6) as u32).collect();
        c.garment.face_material_count = 36;
        c.seams.clear();
        c.creases.clear();
        c.chambers.clear();
        let g = c.garment(s);
        assert_eq!(
            g.materials[0].name, "material 1",
            "in the order of their faces"
        );
        let kinds: Vec<u32> = (0..72).map(|t| (t >= 12) as u32).collect();
        assert_eq!(g.triangle_material, kinds);
        c.garment.face_material_count = 35;
        assert_eq!(c.run(s), BaStatus::InvalidArgument);
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }

    #[test]
    fn bad_requests_say_what_is_wrong() {
        let s = scene();
        let ids = curtain(s);
        type Spoil = fn(&mut Call);
        let spoilers: [(Spoil, &str); 11] = [
            (|c| c.garment.id = 77, "mesh index"),
            (|c| c.body = 77, "mesh index"),
            (|c| c.zones[0].group = 0, "'Hem'"),
            (|c| c.zones[0].kind = 9, "zone"),
            (
                |c| c.seams.push(BaGarmentSeam::default()),
                "edges without faces",
            ),
            (
                |c| {
                    c.indices = vec![0, 8];
                    c.creases.push(BaGarmentCrease {
                        count: 1,
                        stiffness: 1.,
                        ..Default::default()
                    });
                },
                "0-8",
            ),
            (
                |c| {
                    c.creases.push(BaGarmentCrease {
                        count: 4,
                        ..Default::default()
                    })
                },
                "pool",
            ),
            (|c| c.garment.warp = [0.; 3], "warp"),
            (|c| c.materials[0].kg_m2 = f32::NAN, "material 0"),
            (|c| c.config.last_frame = u32::MAX, "last_frame"),
            (|c| c.garment.folds = 5, "folds"),
        ];
        for (spoil, word) in spoilers {
            let mut c = call(ids);
            spoil(&mut c);
            assert_eq!(c.run(s), BaStatus::InvalidArgument, "{word}");
            let said = last_error_string();
            assert!(said.contains(word), "'{said}' does not say {word}");
            let left = with(&SCENES, s, |d| Ok(d.film.garments.len())).unwrap();
            assert_eq!(left, 0, "{word}");
        }
        let mut m = std::mem::MaybeUninit::<BaGarmentMaterial>::uninit();
        unsafe {
            assert_eq!(
                ba_garment_material(c"cardboard".as_ptr(), m.as_mut_ptr()),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_garment_material(c"linen".as_ptr(), std::ptr::null_mut()),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_scene_garment_stats(s, 0, &mut BaGarmentStats::default()),
                BaStatus::InvalidArgument
            );
        }
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }

    #[test]
    fn a_solve_that_fails_can_be_declared_again() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let s = scene();
        let ids = curtain(s);
        let mut open = call(ids);
        // Air cannot stay in a flat curtain.
        open.chambers.push(BaGarmentChamber {
            pressure: 50.,
            sealed: 1,
            ..Default::default()
        });
        assert_eq!(open.run(s), BaStatus::Ok);
        let export = |frame| with(&SCENES, s, |d| Ok(d.export(frame, 16, 16, 1).map(|_| ())));
        let (status, said) = export(2).unwrap().unwrap_err();
        assert_eq!(status, BaStatus::Engine, "{said}");
        assert!(
            export(2).unwrap().is_err(),
            "the second try has to fail alike"
        );
        with(&SCENES, s, |d| {
            d.film.garments.clear();
            Ok(())
        })
        .unwrap();
        assert_eq!(call(ids).run(s), BaStatus::Ok);
        assert!(export(2).unwrap().is_ok());
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }

    #[test]
    fn a_writer_scene_dresses_every_frame_before_its_modifiers() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let s = scene();
        let ids = curtain(s);
        let thick = BaModifierSpec {
            kind: model::BA_MOD_SOLIDIFY,
            param0: 0.01,
            param1: 0.,
            param2: 0.,
            param3: 0.,
            count: 0,
            flags: 0,
            target_id: u32::MAX,
            text: std::ptr::null(),
        };
        let status = unsafe { ba_mesh_add_modifier(s, ids[0], c"Thick".as_ptr(), &thick) };
        assert_eq!(status, BaStatus::Ok);
        assert_eq!(call(ids).run(s), BaStatus::Ok, "{}", last_error_string());
        let at = |frame| {
            with(&SCENES, s, |d| {
                assert_eq!(d.film.modifiers.len(), 1, "sampling lost the modifiers");
                let scene = d.film.geometry(&d.scene, frame)?;
                let o = &scene.meshes[ids[0] as usize];
                let world = scene::mat4_from_transform(&o.transform).map_err(engine)?;
                let world = |p: &[f32; 3]| world.transform_point3(Vec3::from(*p));
                Ok(o.geometry.positions.iter().map(world).collect::<Vec<_>>())
            })
            .unwrap()
        };
        let four = at(4);
        assert_eq!(four.len(), 98, "thickness has both sides");
        // The rail moved by 0.4 with its keys, the hem lags behind.
        let high = four
            .iter()
            .filter(|p| p.z > 1.99)
            .map(|p| p.y)
            .fold(f32::MAX, f32::min);
        assert!((high - 0.4).abs() < 0.02, "{high}");
        let low = four
            .iter()
            .filter(|p| p.z < 1.2)
            .map(|p| p.y)
            .fold(f32::MAX, f32::min);
        assert!(low < 0.35, "{low}");
        assert_eq!(at(2).len(), 98);
        assert_eq!(at(4), four);
        with(&SCENES, s, |d| {
            assert!(d.export(4, 32, 32, 1).is_ok());
            assert!(
                d.export_with(4, 32, 32, 1, Some([-0.25, 0.25]), None)
                    .is_ok()
            );
            let said = d.export(6, 32, 32, 1).unwrap_err().1;
            assert!(said.contains("last_frame"), "{said}");
            Ok(())
        })
        .unwrap();
        let mut stats = BaGarmentStats::default();
        assert_eq!(
            unsafe { ba_scene_garment_stats(s, 0, &mut stats) },
            BaStatus::Ok
        );
        assert_eq!((stats.vertices, stats.solved), (49, 5));
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }
}
