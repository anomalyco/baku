//! Geometry Nodes interpreter for mesh graphs that carry attributes.
//!
//! Sockets are evaluated lazily from the group output, descending through
//! nested node groups. Geometry is a `Geo`; fields are expression trees
//! evaluated on a mesh domain with Blender's implicit conversions and
//! attribute domain interpolation. Any node, socket type or option outside
//! the ported set is an error, so the caller keeps its fallback.

use super::charge;
use super::mesh_nodes::{self, Data, Domain, Geo, Kind, Storage, SurfaceTree};
use super::mesh_subdiv;
use anyhow::{Context, Result, bail, ensure};
use ba_blend::{
    Blend,
    material::{Link, Node, NodeTree, Socket, SocketValue},
    mesh::{AttributeValues, Mesh as BlendMesh},
    scene::Object,
};
use glam::{Mat4, Quat};
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    rc::Rc,
};

const NODE_MUTED: i32 = 512;
const SOCK_UNAVAIL: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Scalar {
    Bool(bool),
    Int(i32),
    Float(f32),
    Vector([f32; 3]),
}

#[derive(Debug)]
pub(super) struct PointTreeNode {
    point: [f32; 3],
    index: i32,
    axis: u8,
    left: u32,
    right: u32,
}

pub(super) struct PointTree {
    nodes: Vec<PointTreeNode>,
    root: u32,
}

impl PointTree {
    fn build(points: &[[f32; 3]]) -> Option<Self> {
        let mut items: Vec<(i32, [f32; 3])> = points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.iter().all(|v| v.is_finite()))
            .map(|(i, &p)| (i as i32, p))
            .collect();
        if items.is_empty() {
            return None;
        }
        let mut nodes = Vec::with_capacity(items.len());
        fn rec(items: &mut [(i32, [f32; 3])], nodes: &mut Vec<PointTreeNode>) -> u32 {
            if items.is_empty() {
                return u32::MAX;
            }
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for &(_, p) in items.iter() {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = items.len() / 2;
            items.select_nth_unstable_by(mid, |a, b| {
                a.1[axis].total_cmp(&b.1[axis]).then_with(|| a.0.cmp(&b.0))
            });
            let (index, point) = items[mid];
            let slot = nodes.len() as u32;
            nodes.push(PointTreeNode {
                point,
                index,
                axis: axis as u8,
                left: u32::MAX,
                right: u32::MAX,
            });
            let (left_slice, rest) = items.split_at_mut(mid);
            let right_slice = &mut rest[1..];
            let left = rec(left_slice, nodes);
            let right = rec(right_slice, nodes);
            nodes[slot as usize].left = left;
            nodes[slot as usize].right = right;
            slot
        }
        let root = rec(&mut items, &mut nodes);
        Some(Self { nodes, root })
    }

    fn nearest(&self, query: [f32; 3]) -> i32 {
        fn search(nodes: &[PointTreeNode], u: u32, q: [f32; 3], best: &mut (f32, i32)) {
            if u == u32::MAX {
                return;
            }
            let nd = &nodes[u as usize];
            let dx = q[0] - nd.point[0];
            let dy = q[1] - nd.point[1];
            let dz = q[2] - nd.point[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best.0 || (d2 == best.0 && nd.index < best.1) {
                *best = (d2, nd.index);
            }
            let axis = nd.axis as usize;
            let diff = q[axis] - nd.point[axis];
            let (first, second) = if diff <= 0.0 {
                (nd.left, nd.right)
            } else {
                (nd.right, nd.left)
            };
            search(nodes, first, q, best);
            if diff * diff <= best.0 {
                search(nodes, second, q, best);
            }
        }
        let mut best = (f32::INFINITY, i32::MAX);
        search(&self.nodes, self.root, query, &mut best);
        if best.1 == i32::MAX { 0 } else { best.1 }
    }
}

pub(super) enum Field {
    Const(Scalar),
    Position,
    Normal,
    Index,
    Attribute(String, Kind),
    Convert(Kind, Rc<Field>),
    Math(i32, bool, Vec<Rc<Field>>),
    VectorMath(i32, Vec<Rc<Field>>),
    Separate(usize, Rc<Field>),
    Combine([Rc<Field>; 3]),
    Compare {
        int: bool,
        op: i32,
        args: [Rc<Field>; 3],
    },
    BoolMath(i32, Rc<Field>, Rc<Field>),
    MapRange {
        interpolation: i32,
        clamp: bool,
        args: [Rc<Field>; 6],
    },
    Clamp(bool, [Rc<Field>; 3]),
    /// Sample Index: values of another geometry's domain, read at an index.
    SampleIndex {
        values: Rc<Data>,
        index: Rc<Field>,
        clamp: bool,
    },
    RotateVector(Quat, Rc<Field>),
    MixVector {
        factor: Rc<Field>,
        a: Rc<Field>,
        b: Rc<Field>,
    },
    Proximity {
        tree: Option<Rc<SurfaceTree>>,
        position: Rc<Field>,
        distance: bool,
    },
    SampleNearest {
        tree: Option<Rc<PointTree>>,
        position: Rc<Field>,
    },
    SampleNearestSurface {
        tree: Rc<SurfaceTree>,
        target: Rc<Geo>,
        value: Rc<Field>,
        domain: Domain,
        position: Rc<Field>,
    },
    IdOrIndex,
    RandomValue {
        kind: Kind,
        min: Rc<Field>,
        max: Rc<Field>,
        id: Rc<Field>,
        seed: Rc<Field>,
    },
    Noise {
        dimensions: usize,
        noise_type: i32,
        normalize: bool,
        vector: Rc<Field>,
        w: Rc<Field>,
        scale: Rc<Field>,
        detail: Rc<Field>,
        roughness: Rc<Field>,
        lacunarity: Rc<Field>,
        offset: Rc<Field>,
        gain: Rc<Field>,
        distortion: Rc<Field>,
    },
    Switch {
        kind: Kind,
        condition: Rc<Field>,
        if_false: Rc<Field>,
        if_true: Rc<Field>,
    },
    IndexSwitch {
        kind: Kind,
        index: Rc<Field>,
        items: Vec<Rc<Field>>,
    },
    Blur {
        kind: Kind,
        value: Rc<Field>,
        weight: Rc<Field>,
        iterations: i32,
    },
}

impl Field {
    pub(super) fn kind(&self) -> Kind {
        match self {
            Field::Const(Scalar::Bool(_)) | Field::Compare { .. } | Field::BoolMath(..) => {
                Kind::Bool
            }
            Field::Const(Scalar::Int(_)) | Field::Index => Kind::Int,
            Field::Const(Scalar::Float(_))
            | Field::Math(..)
            | Field::Separate(..)
            | Field::MapRange { .. }
            | Field::Clamp(..) => Kind::Float,
            Field::Const(Scalar::Vector(_))
            | Field::Position
            | Field::Normal
            | Field::Combine(_) => Kind::Vector,
            Field::Attribute(_, kind) | Field::Convert(kind, _) => *kind,
            Field::SampleIndex { values, .. } => values.kind(),
            Field::RotateVector(_, _) | Field::MixVector { .. } => Kind::Vector,
            Field::SampleNearest { .. } => Kind::Int,
            Field::SampleNearestSurface { value, .. } => value.kind(),
            Field::Proximity { distance, .. } => {
                if *distance {
                    Kind::Float
                } else {
                    Kind::Vector
                }
            }
            Field::IdOrIndex => Kind::Int,
            Field::RandomValue { kind, .. } => *kind,
            Field::Noise { .. } => Kind::Float,
            Field::Switch { kind, .. } => *kind,
            Field::IndexSwitch { kind, .. } => *kind,
            Field::Blur { kind, .. } => *kind,
            Field::VectorMath(op, _) => {
                if matches!(op, 7..=9) {
                    Kind::Float
                } else {
                    Kind::Vector
                }
            }
        }
    }

    fn children(&self) -> Vec<&Rc<Field>> {
        match self {
            Field::Const(_)
            | Field::Position
            | Field::Normal
            | Field::Index
            | Field::Attribute(..) => Vec::new(),
            Field::Convert(_, a) | Field::Separate(_, a) => vec![a],
            Field::Math(_, _, args) | Field::VectorMath(_, args) => args.iter().collect(),
            Field::Combine(args) | Field::Compare { args, .. } | Field::Clamp(_, args) => {
                args.iter().collect()
            }
            Field::BoolMath(_, a, b) => vec![a, b],
            Field::MapRange { args, .. } => args.iter().collect(),
            Field::SampleIndex { index, .. } => vec![index],
            Field::RotateVector(_, v) => vec![v],
            Field::MixVector { factor, a, b } => vec![factor, a, b],
            Field::Proximity { position, .. } => vec![position],
            Field::SampleNearest { position, .. } => vec![position],
            Field::SampleNearestSurface { position, .. } => vec![position],
            Field::IdOrIndex => Vec::new(),
            Field::RandomValue {
                min, max, id, seed, ..
            } => vec![min, max, id, seed],
            Field::Noise {
                vector,
                w,
                scale,
                detail,
                roughness,
                lacunarity,
                offset,
                gain,
                distortion,
                ..
            } => vec![
                vector, w, scale, detail, roughness, lacunarity, offset, gain, distortion,
            ],
            Field::Switch {
                condition,
                if_false,
                if_true,
                ..
            } => vec![condition, if_false, if_true],
            Field::IndexSwitch { index, items, .. } => {
                let mut out = vec![index];
                out.extend(items.iter());
                out
            }
            Field::Blur { value, weight, .. } => vec![value, weight],
        }
    }
}

fn rotate_vector(q: Quat, v: [f32; 3]) -> [f32; 3] {
    let s_w = -q.x * v[0] - q.y * v[1] - q.z * v[2];
    let s_x = q.w * v[0] + q.y * v[2] - q.z * v[1];
    let s_y = q.w * v[1] + q.z * v[0] - q.x * v[2];
    let s_z = q.w * v[2] + q.x * v[1] - q.y * v[0];
    [
        s_w * -q.x + s_x * q.w - s_y * q.z + s_z * q.y,
        s_w * -q.y + s_y * q.w - s_z * q.x + s_x * q.z,
        s_w * -q.z + s_z * q.w - s_x * q.y + s_y * q.x,
    ]
}

fn tree_tri(tree: &SurfaceTree, tri: usize) -> [u32; 3] {
    tree.triangle(tri)
}

fn safe_divide(a: f32, b: f32) -> f32 {
    if b != 0.0 { a / b } else { 0.0 }
}

fn clamp(value: f32, min: f32, max: f32) -> f32 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

/// The Clamp node's Min Max mode, `std::min(std::max(value, min), max)`:
/// the upper bound wins when the bounds are crossed.
fn clamp_min_max(value: f32, min: f32, max: f32) -> f32 {
    let value = if value < min { min } else { value };
    if max < value { max } else { value }
}

fn clamp_range(value: f32, min: f32, max: f32) -> f32 {
    if min > max {
        clamp(value, max, min)
    } else {
        clamp(value, min, max)
    }
}

/// `NOD_math_functions.hh`; `None` for operations that are not ported.
fn math(op: i32, a: f32, b: f32, c: f32) -> Option<f32> {
    Some(match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => safe_divide(a, b),
        4 => a.sin(),
        5 => a.cos(),
        10 => {
            if a < 0.0 && b != (b as i32) as f32 {
                0.0
            } else {
                a.powf(b)
            }
        }
        12 => {
            if b < a {
                b
            } else {
                a
            }
        }
        13 => {
            if a < b {
                b
            } else {
                a
            }
        }
        15 => f32::from(u8::from(a < b)),
        16 => f32::from(u8::from(a > b)),
        18 => a.abs(),
        20 => a.floor(),
        21 => a.ceil(),
        23 => {
            if a > 0.0 {
                a.sqrt()
            } else {
                0.0
            }
        }
        35 => f32::from(u8::from(a == b || (a - b).abs() <= c.max(f32::EPSILON))),
        36 => a * b + c,
        _ => return None,
    })
}

fn math_arity(op: i32) -> Option<usize> {
    Some(match op {
        0..=3 | 10 | 12 | 13 | 15 | 16 => 2,
        4 | 5 | 18 | 20 | 21 | 23 => 1,
        35 | 36 => 3,
        _ => return None,
    })
}

fn map_range(interpolation: i32, clamped: bool, v: [f32; 6]) -> f32 {
    let [value, from_min, from_max, to_min, to_max, steps] = v;
    let smooth = |edge0: f32, edge1: f32, smoother: bool| {
        let t = clamp(safe_divide(value - edge0, edge1 - edge0), 0.0, 1.0);
        if smoother {
            t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        } else {
            (3.0 - 2.0 * t) * (t * t)
        }
    };
    match interpolation {
        0 | 1 => {
            let mut factor = safe_divide(value - from_min, from_max - from_min);
            if interpolation == 1 {
                factor = safe_divide((factor * (steps + 1.0)).floor(), steps);
            }
            let result = to_min + factor * (to_max - to_min);
            if clamped {
                clamp_range(result, to_min, to_max)
            } else {
                result
            }
        }
        _ => {
            let smoother = interpolation == 3;
            let factor = if from_min > from_max {
                1.0 - smooth(from_max, from_min, smoother)
            } else {
                smooth(from_min, from_max, smoother)
            };
            to_min + factor * (to_max - to_min)
        }
    }
}

type Held = (Rc<Geo>, Rc<Data>);

/// Normals of the geometries the interpreter holds, computed once for each
/// as Blender caches them on the mesh.
#[derive(Default)]
struct Normals {
    /// By geometry and domain; the geometry is held so its address stays
    /// its own.
    cache: HashMap<(*const Geo, Domain), Held>,
    /// Charged for the normals kept here; returned with them.
    charged: usize,
}

struct FieldEval<'g> {
    geo: &'g Geo,
    domain: Domain,
    cache: HashMap<*const Field, (Rc<Field>, Rc<Data>)>,
    /// How the attribute a field reads directly is stored.
    stored: HashMap<*const Field, Storage>,
    budget: &'g mut usize,
    /// Charged for what this evaluation reads and keeps until it ends.
    charged: usize,
    normals: Option<(&'g Rc<Geo>, &'g mut Normals)>,
}

impl Drop for FieldEval<'_> {
    /// Field buffers are charged to the stack budget while they are alive.
    fn drop(&mut self) {
        *self.budget = self.budget.saturating_add(self.charged);
    }
}

fn floats(data: &Data) -> Result<&[f32]> {
    match data {
        Data::Float(v) => Ok(v),
        _ => bail!("field type mismatch"),
    }
}

fn vectors(data: &Data) -> Result<&[[f32; 3]]> {
    match data {
        Data::Vector(v) => Ok(v),
        _ => bail!("field type mismatch"),
    }
}

fn bools(data: &Data) -> Result<&[bool]> {
    match data {
        Data::Bool(v) => Ok(v),
        _ => bail!("field type mismatch"),
    }
}

impl<'g> FieldEval<'g> {
    fn new(geo: &'g Geo, domain: Domain, budget: &'g mut usize) -> Self {
        Self {
            geo,
            domain,
            cache: HashMap::new(),
            stored: HashMap::new(),
            budget,
            charged: 0,
            normals: None,
        }
    }

    /// An evaluation on a geometry the interpreter holds, whose normals
    /// are kept with it.
    fn shared(
        geo: &'g Rc<Geo>,
        domain: Domain,
        budget: &'g mut usize,
        normals: &'g mut Normals,
    ) -> Self {
        let mut eval = Self::new(geo, domain, budget);
        eval.normals = Some((geo, normals));
        eval
    }

    /// Charge elements this evaluation reads or keeps until it ends.
    fn hold(&mut self, elements: usize) -> Result<()> {
        charge(self.budget, elements)?;
        self.charged += elements;
        Ok(())
    }

    fn eval(&mut self, field: &Rc<Field>) -> Result<Rc<Data>> {
        if let Some(entry) = self.cache.get(&Rc::as_ptr(field)) {
            return Ok(entry.1.clone());
        }
        // Operands first, on an explicit stack: the height of the
        // expression does not grow the native stack.
        let mut stack = vec![(field.clone(), false)];
        while let Some((field, ready)) = stack.pop() {
            let key = Rc::as_ptr(&field);
            if self.cache.contains_key(&key) {
                continue;
            }
            if ready {
                let data = self.compute(&field)?;
                self.cache.insert(key, (field, data));
            } else {
                stack.push((field.clone(), true));
                for child in field.children() {
                    if !self.cache.contains_key(&Rc::as_ptr(child)) {
                        stack.push((child.clone(), false));
                    }
                }
            }
        }
        self.cache
            .get(&Rc::as_ptr(field))
            .map(|entry| entry.1.clone())
            .context("field evaluation")
    }

    fn bools(&mut self, field: &Rc<Field>) -> Result<Vec<bool>> {
        let data = self.eval(field)?;
        let values = bools(&data)?;
        self.hold(values.len())?;
        Ok(values.to_vec())
    }

    /// How the values of an evaluated field are stored. Blender evaluates
    /// a field once, to a single value, when everything it reads is a
    /// constant or stored as one value (`find_varying_fields`); an index,
    /// a normal or an array anywhere below makes it an array.
    fn storage(&self, field: &Rc<Field>) -> Storage {
        self.stored
            .get(&Rc::as_ptr(field))
            .copied()
            .unwrap_or(Storage::Array)
    }

    fn operands_storage(&self, field: &Field) -> Storage {
        let mut storage = Storage::Single;
        for child in field.children() {
            match self.storage(child) {
                Storage::Array => return Storage::Array,
                Storage::Unsure => storage = Storage::Unsure,
                Storage::Single => {}
            }
        }
        storage
    }

    /// The values of a field whose operands are evaluated.
    fn compute(&mut self, field: &Field) -> Result<Rc<Data>> {
        if let (Field::Normal, Some((shared, normals))) = (field, self.normals.as_mut()) {
            let key = (Rc::as_ptr(shared), self.domain);
            if let Some(entry) = normals.cache.get(&key) {
                return Ok(entry.1.clone());
            }
            // Kept with the geometry for as long as the interpreter runs.
            let result = self.geo.domain_size(self.domain);
            for part in normal_work(self.geo, self.domain)
                .into_iter()
                .chain([result])
            {
                charge(self.budget, part)?;
                normals.charged += part;
            }
            let data = Rc::new(Data::Vector(normal_values(self.geo, self.domain)?));
            normals.cache.insert(key, ((*shared).clone(), data.clone()));
            return Ok(data);
        }
        // Each evaluated field keeps one buffer of the domain's size.
        self.hold(self.geo.domain_size(self.domain).max(1))?;
        let data = self.values(field)?;
        let storage = match field {
            Field::Const(_) => Storage::Single,
            Field::Index | Field::Normal | Field::IdOrIndex | Field::Blur { .. } => Storage::Array,
            Field::Position => self.geo.position_storage(),
            // Set while the attribute was read.
            Field::Attribute(..) => self.storage_of(field),
            _ => self.operands_storage(field),
        };
        self.stored.insert(field as *const Field, storage);
        Ok(Rc::new(data))
    }

    fn storage_of(&self, field: &Field) -> Storage {
        self.stored
            .get(&(field as *const Field))
            .copied()
            .unwrap_or(Storage::Array)
    }

    fn values(&mut self, field: &Field) -> Result<Data> {
        let geo = self.geo;
        let count = geo.domain_size(self.domain);
        Ok(match field {
            Field::Const(Scalar::Bool(v)) => Data::Bool(vec![*v; count]),
            Field::Const(Scalar::Int(v)) => Data::Int(vec![*v; count]),
            Field::Const(Scalar::Float(v)) => Data::Float(vec![*v; count]),
            Field::Const(Scalar::Vector(v)) => Data::Vector(vec![*v; count]),
            Field::Index => Data::Int((0..count as i32).collect()),
            Field::Position => {
                for part in geo.adapt_work(Domain::Point, self.domain) {
                    self.hold(part)?;
                }
                geo.positions_on(self.domain)
            }
            Field::Normal => {
                for part in normal_work(geo, self.domain) {
                    self.hold(part)?;
                }
                Data::Vector(normal_values(geo, self.domain)?)
            }
            Field::Attribute(name, kind) => {
                let data = if let Some(attr) = geo.attr(name) {
                    for part in geo.adapt_work(attr.domain, self.domain) {
                        self.hold(part)?;
                    }
                    if attr.domain != self.domain && attr.storage != Storage::Array {
                        // Looking for loose elements walks the mesh.
                        self.hold(geo.size())?;
                    }
                    let (data, storage) = geo.read_attr(attr, self.domain)?;
                    // A lookup that converts the type hands on an array.
                    if data.kind() == *kind {
                        self.stored.insert(field as *const Field, storage);
                    }
                    data
                } else if name == "position" {
                    for part in geo.adapt_work(Domain::Point, self.domain) {
                        self.hold(part)?;
                    }
                    if *kind == Kind::Vector {
                        self.stored
                            .insert(field as *const Field, geo.position_storage());
                    }
                    geo.positions_on(self.domain)
                } else if let Some(g_idx) = geo.groups.iter().position(|g| g == name) {
                    let g_u = g_idx as u32;
                    let vals: Vec<f32> = (0..geo.positions.len())
                        .map(|i| {
                            geo.weights
                                .get(i)
                                .and_then(|l| {
                                    l.iter().find(|&&(idx, _)| idx == g_u).map(|&(_, w)| w)
                                })
                                .unwrap_or(0.0)
                        })
                        .collect();
                    let vg_attr = mesh_nodes::Attr {
                        name: name.clone(),
                        domain: Domain::Point,
                        data: Data::Float(vals),
                        storage: Storage::Array,
                    };
                    for part in geo.adapt_work(Domain::Point, self.domain) {
                        self.hold(part)?;
                    }
                    let (data, storage) = geo.read_attr(&vg_attr, self.domain)?;
                    if data.kind() == *kind {
                        self.stored.insert(field as *const Field, storage);
                    }
                    data
                } else {
                    ensure!(
                        geo.complete || name.starts_with(".anon."),
                        "unsupported attribute source"
                    );
                    // A missing attribute reads as one default value.
                    self.stored.insert(field as *const Field, Storage::Single);
                    Data::zeros(*kind, count)
                };
                if data.kind() == *kind {
                    data
                } else {
                    self.hold(count)?;
                    data.convert(*kind)
                }
            }
            Field::Convert(kind, inner) => self.eval(inner)?.convert(*kind),
            Field::Math(op, clamped, args) => {
                let a = self.eval(&args[0])?;
                let b = args.get(1).map(|f| self.eval(f)).transpose()?;
                let c = args.get(2).map(|f| self.eval(f)).transpose()?;
                let a = floats(&a)?;
                let b = b.as_deref().map(floats).transpose()?;
                let c = c.as_deref().map(floats).transpose()?;
                let mut out = Vec::with_capacity(count);
                for i in 0..count {
                    let value = math(*op, a[i], b.map_or(0.0, |b| b[i]), c.map_or(0.0, |c| c[i]))
                        .context("unsupported math operation")?;
                    out.push(if *clamped {
                        clamp(value, 0.0, 1.0)
                    } else {
                        value
                    });
                }
                Data::Float(out)
            }
            Field::VectorMath(op, args) => {
                let a = self.eval(&args[0])?;
                let b = self.eval(&args[1])?;
                let s = self.eval(&args[2])?;
                let (a, b, s) = (vectors(&a)?, vectors(&b)?, floats(&s)?);
                let zip = |f: fn(f32, f32) -> f32| {
                    Data::Vector(
                        (0..count)
                            .map(|i| [0, 1, 2].map(|k| f(a[i][k], b[i][k])))
                            .collect(),
                    )
                };
                match op {
                    0 => zip(|a, b| a + b),
                    1 => zip(|a, b| a - b),
                    2 => zip(|a, b| a * b),
                    3 => zip(safe_divide),
                    4 => Data::Vector((0..count).map(|i| mesh_nodes::cross(a[i], b[i])).collect()),
                    7 => Data::Float((0..count).map(|i| mesh_nodes::dot(a[i], b[i])).collect()),
                    8 => Data::Float(
                        (0..count)
                            .map(|i| {
                                let d = mesh_nodes::sub(a[i], b[i]);
                                mesh_nodes::dot(d, d).sqrt()
                            })
                            .collect(),
                    ),
                    9 => Data::Float(
                        (0..count)
                            .map(|i| mesh_nodes::dot(a[i], a[i]).sqrt())
                            .collect(),
                    ),
                    10 => Data::Vector((0..count).map(|i| mesh_nodes::scale(a[i], s[i])).collect()),
                    11 => Data::Vector((0..count).map(|i| mesh_nodes::normalize(a[i])).collect()),
                    17 => Data::Vector(a.iter().map(|v| v.map(f32::abs)).collect()),
                    18 => zip(|a, b| if b < a { b } else { a }),
                    19 => zip(|a, b| if a < b { b } else { a }),
                    _ => bail!("unsupported vector math operation"),
                }
            }
            Field::Separate(axis, inner) => {
                let v = self.eval(inner)?;
                Data::Float(vectors(&v)?.iter().map(|v| v[*axis]).collect())
            }
            Field::Combine(args) => {
                let x = self.eval(&args[0])?;
                let y = self.eval(&args[1])?;
                let z = self.eval(&args[2])?;
                let (x, y, z) = (floats(&x)?, floats(&y)?, floats(&z)?);
                Data::Vector((0..count).map(|i| [x[i], y[i], z[i]]).collect())
            }
            Field::Compare { int, op, args } => {
                let a = self.eval(&args[0])?;
                let b = self.eval(&args[1])?;
                if *int {
                    let (Data::Int(a), Data::Int(b)) = (&*a, &*b) else {
                        bail!("field type mismatch");
                    };
                    let f: fn(&i32, &i32) -> bool = match op {
                        0 => |a, b| a < b,
                        1 => |a, b| a <= b,
                        2 => |a, b| a > b,
                        3 => |a, b| a >= b,
                        4 => |a, b| a == b,
                        5 => |a, b| a != b,
                        _ => bail!("unsupported comparison"),
                    };
                    Data::Bool(a.iter().zip(b).map(|(a, b)| f(a, b)).collect())
                } else {
                    let e = self.eval(&args[2])?;
                    let (a, b, e) = (floats(&a)?, floats(&b)?, floats(&e)?);
                    let f: fn(f32, f32, f32) -> bool = match op {
                        0 => |a, b, _| a < b,
                        1 => |a, b, _| a <= b,
                        2 => |a, b, _| a > b,
                        3 => |a, b, _| a >= b,
                        4 => |a, b, e| (a - b).abs() <= e,
                        5 => |a, b, e| (a - b).abs() > e,
                        _ => bail!("unsupported comparison"),
                    };
                    Data::Bool((0..count).map(|i| f(a[i], b[i], e[i])).collect())
                }
            }
            Field::BoolMath(op, a, b) => {
                let a = self.eval(a)?;
                let b = self.eval(b)?;
                let (a, b) = (bools(&a)?, bools(&b)?);
                let f: fn(bool, bool) -> bool = match op {
                    0 => |a, b| a && b,
                    1 => |a, b| a || b,
                    2 => |a, _| !a,
                    3 => |a, b| !(a && b),
                    4 => |a, b| !(a || b),
                    5 => |a, b| a == b,
                    6 => |a, b| a != b,
                    7 => |a, b| !a || b,
                    8 => |a, b| a && !b,
                    _ => bail!("unsupported boolean operation"),
                };
                Data::Bool((0..count).map(|i| f(a[i], b[i])).collect())
            }
            Field::MapRange {
                interpolation,
                clamp,
                args,
            } => {
                let mut columns = Vec::with_capacity(6);
                for arg in args {
                    columns.push(self.eval(arg)?);
                }
                let mut slices = Vec::with_capacity(6);
                for column in &columns {
                    slices.push(floats(column)?);
                }
                Data::Float(
                    (0..count)
                        .map(|i| {
                            map_range(
                                *interpolation,
                                *clamp,
                                [0, 1, 2, 3, 4, 5].map(|k| slices[k][i]),
                            )
                        })
                        .collect(),
                )
            }
            Field::SampleIndex {
                values,
                index,
                clamp,
            } => {
                let index = self.eval(index)?;
                let Data::Int(index) = &*index else {
                    bail!("field type mismatch");
                };
                let last = values.len() as i64 - 1;
                let source: Vec<Option<usize>> = index
                    .iter()
                    .map(|&i| {
                        let i = i64::from(i);
                        if *clamp && last >= 0 {
                            Some(i.clamp(0, last) as usize)
                        } else {
                            (0..=last).contains(&i).then_some(i as usize)
                        }
                    })
                    .collect();
                let mut out = Data::zeros(values.kind(), count);
                out.fill_from(values, &source);
                out
            }
            Field::Clamp(range, args) => {
                let v = self.eval(&args[0])?;
                let lo = self.eval(&args[1])?;
                let hi = self.eval(&args[2])?;
                let (v, lo, hi) = (floats(&v)?, floats(&lo)?, floats(&hi)?);
                Data::Float(
                    (0..count)
                        .map(|i| {
                            if *range {
                                clamp_range(v[i], lo[i], hi[i])
                            } else {
                                clamp_min_max(v[i], lo[i], hi[i])
                            }
                        })
                        .collect(),
                )
            }
            Field::RotateVector(rotation, inner) => {
                let values = self.eval(inner)?;
                let values = vectors(&values)?;
                let q = rotation;
                Data::Vector(values.iter().map(|v| rotate_vector(*q, *v)).collect())
            }
            Field::MixVector { factor, a, b } => {
                let factor = self.eval(factor)?;
                let a = self.eval(a)?;
                let b = self.eval(b)?;
                let f = floats(&factor)?;
                let (a, b) = (vectors(&a)?, vectors(&b)?);
                Data::Vector(
                    (0..count)
                        .map(|i| {
                            let omf = 1.0f32 - f[i];
                            let mix = |k: usize| omf * a[i][k] + f[i] * b[i][k];
                            [mix(0), mix(1), mix(2)]
                        })
                        .collect(),
                )
            }
            Field::Proximity {
                tree,
                position,
                distance,
            } => {
                let values = self.eval(position)?;
                let values = vectors(&values)?;
                if *distance {
                    Data::Float(
                        values
                            .iter()
                            .map(|p| {
                                tree.as_ref()
                                    .and_then(|tree| tree.nearest(*p))
                                    .map_or(0.0, |hit| hit.distance)
                            })
                            .collect(),
                    )
                } else {
                    Data::Vector(
                        values
                            .iter()
                            .map(|p| {
                                tree.as_ref()
                                    .and_then(|tree| tree.nearest(*p))
                                    .map_or([0.0; 3], |hit| hit.position)
                            })
                            .collect(),
                    )
                }
            }
            Field::SampleNearest { tree, position } => {
                let positions = self.eval(position)?;
                let positions = vectors(&positions)?;
                Data::Int(
                    positions
                        .iter()
                        .map(|&p| tree.as_ref().map_or(0, |t| t.nearest(p)))
                        .collect(),
                )
            }
            Field::SampleNearestSurface {
                tree,
                target,
                value,
                domain,
                position,
            } => {
                let positions = self.eval(position)?;
                let positions = vectors(&positions)?;
                let mut source = FieldEval::new(target, *domain, self.budget);
                let data = source.eval(value)?;
                drop(source);
                let hits: Vec<Option<mesh_nodes::ClosestPoint>> =
                    positions.iter().map(|p| tree.nearest(*p)).collect();
                match (&*data, domain) {
                    (Data::Vector(values), Domain::Point) => Data::Vector(
                        hits.iter()
                            .map(|hit| match hit.as_ref() {
                                Some(hit) => {
                                    let tri = tree_tri(tree, hit.tri);
                                    let (a, b, c) = (
                                        values[tri[0] as usize],
                                        values[tri[1] as usize],
                                        values[tri[2] as usize],
                                    );
                                    let bary = hit.bary;
                                    [
                                        bary[0] * a[0] + bary[1] * b[0] + bary[2] * c[0],
                                        bary[0] * a[1] + bary[1] * b[1] + bary[2] * c[1],
                                        bary[0] * a[2] + bary[1] * b[2] + bary[2] * c[2],
                                    ]
                                }
                                None => [0.0; 3],
                            })
                            .collect(),
                    ),
                    (Data::Float(values), Domain::Point) => Data::Float(
                        hits.iter()
                            .map(|hit| match hit.as_ref() {
                                Some(hit) => {
                                    let tri = tree_tri(tree, hit.tri);
                                    hit.bary[0] * values[tri[0] as usize]
                                        + hit.bary[1] * values[tri[1] as usize]
                                        + hit.bary[2] * values[tri[2] as usize]
                                }
                                None => 0.0,
                            })
                            .collect(),
                    ),
                    (Data::Vector(values), Domain::Face) => Data::Vector(
                        hits.iter()
                            .map(|hit| hit.as_ref().map_or([0.0; 3], |hit| values[hit.tri]))
                            .collect(),
                    ),
                    (Data::Float(values), Domain::Face) => Data::Float(
                        hits.iter()
                            .map(|hit| hit.as_ref().map_or(0.0, |hit| values[hit.tri]))
                            .collect(),
                    ),
                    _ => bail!("unsupported surface sample type"),
                }
            }
            Field::IdOrIndex => {
                if self.domain == Domain::Point
                    && let Some(attr) = geo.attr("id")
                {
                    let (data, _) = geo.read_attr(attr, self.domain)?;
                    data.convert(Kind::Int)
                } else {
                    Data::Int((0..count as i32).collect())
                }
            }
            Field::RandomValue {
                kind,
                min,
                max,
                id,
                seed,
            } => {
                let id = self.eval(id)?;
                let seed = self.eval(seed)?;
                let Data::Int(id) = &*id else {
                    bail!("random id type");
                };
                let Data::Int(seed) = &*seed else {
                    bail!("random seed type");
                };
                match kind {
                    Kind::Float => {
                        let min = self.eval(min)?;
                        let max = self.eval(max)?;
                        let (min, max) = (floats(&min)?, floats(&max)?);
                        Data::Float(
                            (0..count)
                                .map(|i| {
                                    let value = super::node_noise::hash_to_float2(
                                        seed[i] as u32,
                                        id[i] as u32,
                                    );
                                    value * (max[i] - min[i]) + min[i]
                                })
                                .collect(),
                        )
                    }
                    Kind::Vector => {
                        let min = self.eval(min)?;
                        let max = self.eval(max)?;
                        let (min, max) = (vectors(&min)?, vectors(&max)?);
                        Data::Vector(
                            (0..count)
                                .map(|i| {
                                    [0, 1, 2].map(|axis| {
                                        let value = super::node_noise::hash_to_float3(
                                            seed[i] as u32,
                                            id[i] as u32,
                                            axis as u32,
                                        );
                                        value * (max[i][axis] - min[i][axis]) + min[i][axis]
                                    })
                                })
                                .collect(),
                        )
                    }
                    Kind::Int => {
                        let min = self.eval(min)?;
                        let max = self.eval(max)?;
                        let (Data::Int(min), Data::Int(max)) = (&*min, &*max) else {
                            bail!("random int bounds");
                        };
                        Data::Int(
                            (0..count)
                                .map(|i| {
                                    let (mut lo, mut hi) = (min[i], max[i]);
                                    if lo > hi {
                                        std::mem::swap(&mut lo, &mut hi);
                                    }
                                    let hash =
                                        super::node_noise::hash2(id[i] as u32, seed[i] as u32);
                                    let range = (hi as u32).wrapping_sub(lo as u32).wrapping_add(1);
                                    let modulo = if range == 0 { hash } else { hash % range };
                                    lo.wrapping_add(modulo as i32)
                                })
                                .collect(),
                        )
                    }
                    Kind::Bool => {
                        let prob = self.eval(min)?;
                        let prob = floats(&prob)?;
                        Data::Bool(
                            (0..count)
                                .map(|i| {
                                    let value = super::node_noise::hash_to_float2(
                                        id[i] as u32,
                                        seed[i] as u32,
                                    );
                                    value <= prob[i]
                                })
                                .collect(),
                        )
                    }
                }
            }
            Field::Noise {
                dimensions,
                noise_type,
                normalize,
                vector,
                w,
                scale,
                detail,
                roughness,
                lacunarity,
                offset,
                gain,
                distortion,
            } => {
                let vector_data = self.eval(vector)?;
                let vector_data = vectors(&vector_data)?;
                let w_data = self.eval(w)?;
                let scale_data = self.eval(scale)?;
                let detail_data = self.eval(detail)?;
                let rough_data = self.eval(roughness)?;
                let lac_data = self.eval(lacunarity)?;
                let offset_data = self.eval(offset)?;
                let gain_data = self.eval(gain)?;
                let dist_data = self.eval(distortion)?;
                let w_data = floats(&w_data)?;
                let scale_data = floats(&scale_data)?;
                let detail_data = floats(&detail_data)?;
                let rough_data = floats(&rough_data)?;
                let lac_data = floats(&lac_data)?;
                let offset_data = floats(&offset_data)?;
                let gain_data = floats(&gain_data)?;
                let dist_data = floats(&dist_data)?;
                Data::Float(
                    (0..count)
                        .map(|i| {
                            let s = scale_data[i];
                            let mut position = [0.0f32; 4];
                            match dimensions {
                                1 => position[0] = w_data[i] * s,
                                2 => {
                                    position[0] = vector_data[i][0] * s;
                                    position[1] = vector_data[i][1] * s;
                                }
                                3 => {
                                    position[0] = vector_data[i][0] * s;
                                    position[1] = vector_data[i][1] * s;
                                    position[2] = vector_data[i][2] * s;
                                }
                                4 => {
                                    position[0] = vector_data[i][0] * s;
                                    position[1] = vector_data[i][1] * s;
                                    position[2] = vector_data[i][2] * s;
                                    position[3] = w_data[i] * s;
                                }
                                _ => {}
                            }
                            super::node_noise::fractal_distorted(
                                *dimensions,
                                position,
                                detail_data[i].clamp(0.0, 15.0),
                                rough_data[i].max(0.0),
                                lac_data[i],
                                offset_data[i],
                                gain_data[i],
                                dist_data[i],
                                *noise_type,
                                *normalize,
                            )
                        })
                        .collect(),
                )
            }
            Field::Switch {
                kind,
                condition,
                if_false,
                if_true,
            } => {
                let cond = self.eval(condition)?;
                let cond = bools(&cond)?;
                let a = self.eval(if_false)?;
                let b = self.eval(if_true)?;
                match kind {
                    Kind::Bool => {
                        let (a, b) = (bools(&a)?, bools(&b)?);
                        Data::Bool(
                            (0..count)
                                .map(|i| if cond[i] { b[i] } else { a[i] })
                                .collect(),
                        )
                    }
                    Kind::Int => {
                        let (Data::Int(a), Data::Int(b)) = (&*a, &*b) else {
                            bail!("switch type");
                        };
                        Data::Int(
                            (0..count)
                                .map(|i| if cond[i] { b[i] } else { a[i] })
                                .collect(),
                        )
                    }
                    Kind::Float => {
                        let (a, b) = (floats(&a)?, floats(&b)?);
                        Data::Float(
                            (0..count)
                                .map(|i| if cond[i] { b[i] } else { a[i] })
                                .collect(),
                        )
                    }
                    Kind::Vector => {
                        let (a, b) = (vectors(&a)?, vectors(&b)?);
                        Data::Vector(
                            (0..count)
                                .map(|i| if cond[i] { b[i] } else { a[i] })
                                .collect(),
                        )
                    }
                }
            }
            Field::IndexSwitch { kind, index, items } => {
                let index_data = self.eval(index)?;
                let Data::Int(indices) = &*index_data else {
                    bail!("index switch index type");
                };
                let mut values = Vec::with_capacity(items.len());
                for item in items {
                    values.push(self.eval(item)?);
                }
                match kind {
                    Kind::Bool => Data::Bool(
                        (0..count)
                            .map(|i| {
                                let idx = indices[i];
                                usize::try_from(idx)
                                    .ok()
                                    .and_then(|idx| values.get(idx))
                                    .and_then(|v| match &**v {
                                        Data::Bool(v) => Some(v[i]),
                                        _ => None,
                                    })
                                    .unwrap_or(false)
                            })
                            .collect(),
                    ),
                    Kind::Int => Data::Int(
                        (0..count)
                            .map(|i| {
                                let idx = indices[i];
                                usize::try_from(idx)
                                    .ok()
                                    .and_then(|idx| values.get(idx))
                                    .and_then(|v| match &**v {
                                        Data::Int(v) => Some(v[i]),
                                        _ => None,
                                    })
                                    .unwrap_or(0)
                            })
                            .collect(),
                    ),
                    Kind::Float => Data::Float(
                        (0..count)
                            .map(|i| {
                                let idx = indices[i];
                                usize::try_from(idx)
                                    .ok()
                                    .and_then(|idx| values.get(idx))
                                    .and_then(|v| match &**v {
                                        Data::Float(v) => Some(v[i]),
                                        _ => None,
                                    })
                                    .unwrap_or(0.0)
                            })
                            .collect(),
                    ),
                    Kind::Vector => Data::Vector(
                        (0..count)
                            .map(|i| {
                                let idx = indices[i];
                                usize::try_from(idx)
                                    .ok()
                                    .and_then(|idx| values.get(idx))
                                    .and_then(|v| match &**v {
                                        Data::Vector(v) => Some(v[i]),
                                        _ => None,
                                    })
                                    .unwrap_or([0.0; 3])
                            })
                            .collect(),
                    ),
                }
            }
            Field::Blur {
                kind,
                value,
                weight,
                iterations,
            } => {
                let values = self.eval(value)?;
                let weight_data = self.eval(weight)?;
                let weight_data = floats(&weight_data)?;
                self.hold(count)?;
                super::gn_blur::blur(geo, self.domain, *kind, &values, weight_data, *iterations)?
            }
        })
    }
}

/// The elements a Normal field reads and builds besides its result: the
/// face normals, and for points the faces around each.
fn normal_work(geo: &Geo, domain: Domain) -> [usize; 3] {
    let corners = geo.corner_verts.len();
    match domain {
        Domain::Point => [geo.positions.len(), geo.face_count(), corners],
        _ => [corners, 0, 0],
    }
}

fn normal_values(geo: &Geo, domain: Domain) -> Result<Vec<[f32; 3]>> {
    // With a custom normal layer Blender mixes corner fan normals
    // (`Mesh::vert_normals`), not the plain vertex normals.
    ensure!(!geo.custom_normals, "unsupported custom-normal field");
    match domain {
        Domain::Point => Ok(geo.vert_normals()),
        Domain::Face => Ok(geo.face_normals()),
        _ => bail!("unsupported normal field domain"),
    }
}

/// Evaluate one field on a domain of `geo`.
pub(super) fn evaluate_field(
    geo: &Geo,
    domain: Domain,
    field: &Rc<Field>,
    budget: &mut usize,
) -> Result<Rc<Data>> {
    FieldEval::new(geo, domain, budget).eval(field)
}

#[derive(Clone)]
enum Value {
    Geo(Option<Rc<Geo>>),
    Field(Rc<Field>),
    Material(u64),
    Object(u64),
    Text(String),
    Rotation(Quat),
}

pub(crate) struct NodesContext<'a> {
    pub objects: &'a [Object],
    pub skins: &'a HashMap<u64, Vec<[f32; 3]>>,
    pub worlds: &'a HashMap<u64, Mat4>,
    pub poses: &'a HashMap<u64, crate::blend_bridge::rigs::Pose>,
    pub cache_meshes:
        Option<&'a HashMap<u64, crate::blend_bridge::eval::cache_geometry::StagedCache>>,
    pub base_dir: Option<&'a std::path::Path>,
    pub active: RefCell<Vec<u64>>,
    pub(super) target_cache: std::cell::RefCell<
        std::collections::HashMap<u64, Option<std::sync::Arc<ba_blend::mesh::Mesh>>>,
    >,
}

impl<'a> NodesContext<'a> {
    pub(in crate::blend_bridge) fn new(
        objects: &'a [Object],
        skins: &'a HashMap<u64, Vec<[f32; 3]>>,
        worlds: &'a HashMap<u64, Mat4>,
        poses: &'a HashMap<u64, crate::blend_bridge::rigs::Pose>,
    ) -> Self {
        Self {
            objects,
            skins,
            worlds,
            poses,
            cache_meshes: None,
            base_dir: None,
            active: Default::default(),
            target_cache: Default::default(),
        }
    }

    pub(in crate::blend_bridge) fn with_cache_meshes(
        mut self,
        cache_meshes: &'a HashMap<u64, crate::blend_bridge::eval::cache_geometry::StagedCache>,
    ) -> Self {
        self.cache_meshes = Some(cache_meshes);
        self
    }

    pub(in crate::blend_bridge) fn with_base_dir(mut self, dir: &'a std::path::Path) -> Self {
        self.base_dir = Some(dir);
        self
    }
}

struct Tree {
    old: u64,
    nodes: Vec<Node>,
    by_old: HashMap<u64, usize>,
    /// The links into each input socket, in the order a multi-input
    /// socket reads them.
    links_to: HashMap<u64, Vec<Link>>,
    output: Option<usize>,
}

struct Frame {
    id: usize,
    /// Group nodes between the modifier's tree and this one.
    depth: usize,
    tree: Rc<Tree>,
    parent: Option<(Rc<Frame>, usize)>,
}

fn socket_kind(socket: &Socket) -> Option<Kind> {
    match socket.type_code {
        0 => Some(Kind::Float),
        1 => Some(Kind::Vector),
        4 => Some(Kind::Bool),
        6 => Some(Kind::Int),
        _ => None,
    }
}

fn is_geometry(socket: &Socket) -> bool {
    socket.type_code == 10 || socket.idname == "NodeSocketGeometry"
}

fn named(socket: &Socket, name: &str) -> bool {
    socket.identifier == name || socket.name == name
}

fn find_input<'n>(node: &'n Node, ids: &[&str]) -> Result<&'n Socket> {
    let find = |available: bool| {
        ids.iter().find_map(|id| {
            node.inputs
                .iter()
                .find(|s| named(s, id) && (!available || s.flag & SOCK_UNAVAIL == 0))
        })
    };
    find(true)
        .or_else(|| find(false))
        .with_context(|| format!("missing {} input {ids:?}", node.idname))
}

fn convert(field: Rc<Field>, kind: Kind) -> Rc<Field> {
    if field.kind() == kind {
        field
    } else {
        Rc::new(Field::Convert(kind, field))
    }
}

/// Node kinds the interpreter evaluates. `bind` uses the list to leave
/// objects with other graphs untouched.
const SUPPORTED: &[&str] = &[
    "NodeGroupInput",
    "NodeGroupOutput",
    "NodeReroute",
    "NodeFrame",
    "GeometryNodeGroup",
    "GeometryNodeInputPosition",
    "GeometryNodeInputNormal",
    "GeometryNodeInputIndex",
    "GeometryNodeInputNamedAttribute",
    "ShaderNodeMath",
    "ShaderNodeVectorMath",
    "ShaderNodeSeparateXYZ",
    "ShaderNodeCombineXYZ",
    "ShaderNodeMapRange",
    "ShaderNodeClamp",
    "FunctionNodeCompare",
    "FunctionNodeBooleanMath",
    "GeometryNodeObjectInfo",
    "GeometryNodeSampleIndex",
    "GeometryNodeSetPosition",
    "GeometryNodeStoreNamedAttribute",
    "GeometryNodeSeparateGeometry",
    "GeometryNodeDeleteGeometry",
    "GeometryNodeSubdivideMesh",
    "GeometryNodeExtrudeMesh",
    "GeometryNodeSetShadeSmooth",
    "GeometryNodeSetMaterial",
    "GeometryNodeJoinGeometry",
    "GeometryNodeProximity",
    "GeometryNodeSampleNearest",
    "GeometryNodeSampleNearestSurface",
    "FunctionNodeRotateVector",
    "ShaderNodeMix",
    "FunctionNodeRandomValue",
    "ShaderNodeTexNoise",
    "GeometryNodeSwitch",
    "GeometryNodeIndexSwitch",
    "GeometryNodeFlipFaces",
    "GeometryNodeMeshUVSphere",
    "GeometryNodeDistributePointsOnFaces",
    "GeometryNodeInstanceOnPoints",
    "GeometryNodeRealizeInstances",
    "GeometryNodeBlurAttribute",
    "GeometryNodeMergeByDistance",
];

struct Interp<'f, 'a> {
    file: &'f Blend<'a>,
    trees: HashMap<u64, Rc<Tree>>,
    frames: HashMap<(usize, usize), Rc<Frame>>,
    frame_count: usize,
    memo: HashMap<(usize, u64), Value>,
    visiting: HashSet<(usize, u64)>,
    input: Option<Rc<Geo>>,
    /// The modifier stack's work budget. Node runs, group frames, links
    /// read by a join, geometry and sampled values are charged for good;
    /// field buffers and normals for as long as they are kept.
    remaining: &'f mut usize,
    normals: Normals,
    /// Height of every field a socket produced, with the field kept alive.
    heights: HashMap<*const Field, (usize, bool, Rc<Field>)>,
    /// Sockets a node asked for before they had a value.
    missing: Vec<Task>,
    synthetic: Option<&'f Synthetic>,
    context: Option<&'f NodesContext<'f>>,
    self_object: u64,
}

/// An output socket to evaluate: its frame, node index and socket address.
type Task = (Rc<Frame>, usize, u64);

/// Node trees and node storage values supplied without a file, for tests.
#[derive(Default)]
pub(super) struct Synthetic {
    pub trees: HashMap<u64, NodeTree>,
    pub storage: HashMap<(u64, &'static str), i64>,
}

impl Drop for Interp<'_, '_> {
    /// Release fields from the tallest down and frames from the innermost
    /// out: each is then the last owner of nothing but leaves, so no release
    /// cascades through a chain of operands or parent frames. The normals
    /// kept for field evaluations go with them, and so does their charge.
    fn drop(&mut self) {
        *self.remaining = self.remaining.saturating_add(self.normals.charged);
        self.memo.clear();
        self.missing.clear();
        let mut fields: Vec<(usize, Rc<Field>)> = self
            .heights
            .drain()
            .map(|(_, (height, _, field))| (height, field))
            .collect();
        fields.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        drop(fields);
        let mut frames: Vec<Rc<Frame>> = self.frames.drain().map(|(_, frame)| frame).collect();
        frames.sort_by_key(|frame| std::cmp::Reverse(frame.id));
        drop(frames);
    }
}

impl<'f, 'a> Interp<'f, 'a> {
    fn surface_tree(&mut self, geo: &Rc<Geo>) -> Result<Rc<SurfaceTree>> {
        ensure!(!geo.positions.is_empty(), "empty surface target");
        let mut tris = Vec::with_capacity(geo.face_count());
        let mut face_tris = Vec::new();
        for face in 0..geo.face_count() {
            let range = geo.face(face);
            let verts = &geo.corner_verts[range];
            if verts.len() == 3 {
                tris.push([verts[0] as u32, verts[1] as u32, verts[2] as u32]);
            } else {
                crate::triangulate::triangles(
                    verts.len(),
                    |i| geo.positions[verts[i] as usize],
                    &mut face_tris,
                )?;
                for &[a, b, c] in &face_tris {
                    tris.push([verts[a] as u32, verts[b] as u32, verts[c] as u32]);
                }
            }
        }
        charge(self.remaining, tris.len())?;
        let tree = SurfaceTree::from_triangles(geo.positions.clone(), tris)
            .context("missing surface target")?;
        Ok(Rc::new(tree))
    }

    fn tree(&mut self, old: u64) -> Result<Rc<Tree>> {
        if let Some(tree) = self.trees.get(&old) {
            return Ok(tree.clone());
        }
        let tree = match self.synthetic.and_then(|s| s.trees.get(&old)) {
            Some(tree) => tree.clone(),
            None => {
                let group = self
                    .file
                    .get(old)
                    .filter(|value| value.ty() == "bNodeTree")
                    .context("missing node group")?;
                let tree = NodeTree::from_value(group);
                if group.ptr("adt") != 0 {
                    super::gn_drivers::validate(self.file, group, &tree)?;
                }
                tree
            }
        };
        ensure!(tree.tree_type == 3, "unsupported node tree");
        // Blender ignores links that touch an unavailable socket.
        let unavailable: HashSet<u64> = tree
            .nodes
            .iter()
            .flat_map(|node| node.inputs.iter().chain(&node.outputs))
            .filter(|socket| socket.flag & SOCK_UNAVAIL != 0)
            .map(|socket| socket.old)
            .collect();
        let by_old: HashMap<u64, usize> = tree
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (node.old, i))
            .collect();
        ensure!(by_old.len() == tree.nodes.len(), "duplicate node");
        // Blender evaluates no tree in which the links between available
        // sockets, muted or not, close a cycle anywhere
        // (`has_available_link_cycle`): nodes are taken off in dependency
        // order, and a cycle leaves some behind.
        let mut pending = vec![0usize; tree.nodes.len()];
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); tree.nodes.len()];
        for link in &tree.links {
            if unavailable.contains(&link.from_socket) || unavailable.contains(&link.to_socket) {
                continue;
            }
            if let (Some(&from), Some(&to)) =
                (by_old.get(&link.from_node), by_old.get(&link.to_node))
            {
                users[from].push(to);
                pending[to] += 1;
            }
        }
        let mut ready: Vec<usize> = (0..pending.len()).filter(|&n| pending[n] == 0).collect();
        let mut sorted = 0;
        while let Some(node) = ready.pop() {
            sorted += 1;
            for &user in &users[node] {
                pending[user] -= 1;
                if pending[user] == 0 {
                    ready.push(user);
                }
            }
        }
        ensure!(sorted == tree.nodes.len(), "cyclic node graph");
        let mut links_to: HashMap<u64, Vec<Link>> = HashMap::new();
        for link in tree.links {
            if !link.muted
                && !unavailable.contains(&link.from_socket)
                && !unavailable.contains(&link.to_socket)
            {
                links_to.entry(link.to_socket).or_default().push(link);
            }
        }
        // A multi-input socket reads its links by descending sort ID; the
        // IDs are looked up once here, not on every evaluation.
        let file = self.file;
        let sort_id = |link: &Link| {
            file.get(link.old).map_or(link.multi_input_index, |value| {
                if value.field("multi_input_sort_id").is_some() {
                    value.int("multi_input_sort_id") as i32
                } else {
                    link.multi_input_index
                }
            })
        };
        for links in links_to.values_mut().filter(|links| links.len() > 1) {
            links.sort_by_cached_key(|link| std::cmp::Reverse(sort_id(link)));
        }
        let outputs: Vec<usize> = tree
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| (node.idname == "NodeGroupOutput").then_some(i))
            .collect();
        ensure!(outputs.len() <= 1, "several group outputs");
        let tree = Rc::new(Tree {
            old,
            nodes: tree.nodes,
            by_old,
            links_to,
            output: outputs.first().copied(),
        });
        self.trees.insert(old, tree.clone());
        Ok(tree)
    }

    /// Whether `field` has one value for the whole domain. Fields that
    /// sockets produced are recorded; others are leaves or wrap such fields.
    fn is_const(&self, field: &Field) -> bool {
        match field {
            Field::Const(_) => true,
            Field::Position
            | Field::Normal
            | Field::Index
            | Field::Attribute(..)
            | Field::IdOrIndex => false,
            _ => field
                .children()
                .iter()
                .all(|child| match self.heights.get(&Rc::as_ptr(child)) {
                    Some(entry) => entry.1,
                    None => matches!(***child, Field::Const(_)),
                }),
        }
    }

    /// Record a field a socket hands on: its height orders the release in
    /// `drop`, its constness answers `is_const` without walking it.
    fn register(&mut self, field: &Rc<Field>) {
        let height = 1 + field
            .children()
            .iter()
            .map(|child| {
                self.heights
                    .get(&Rc::as_ptr(child))
                    .map_or(1, |entry| entry.0)
            })
            .max()
            .unwrap_or(0);
        let constant = self.is_const(field);
        self.heights
            .insert(Rc::as_ptr(field), (height, constant, field.clone()));
    }

    /// The single value of a constant field.
    fn constant(&mut self, field: &Rc<Field>) -> Result<Scalar> {
        ensure!(self.is_const(field), "expected a constant input");
        let geo = Geo {
            positions: vec![[0.0; 3]],
            ..Geo::default()
        };
        let data = evaluate_field(&geo, Domain::Point, field, self.remaining)?;
        Ok(match &*data {
            Data::Bool(v) => Scalar::Bool(v[0]),
            Data::Int(v) => Scalar::Int(v[0]),
            Data::Float(v) => Scalar::Float(v[0]),
            Data::Vector(v) => Scalar::Vector(v[0]),
        })
    }

    /// A copy of `geo` for a node to modify, charged before it is made.
    fn copy(&mut self, geo: &Geo) -> Result<Geo> {
        charge(&mut *self.remaining, geo.size())?;
        Ok(geo.clone())
    }

    /// The `default_input` of a group interface socket: nonzero when an
    /// unlinked Group node input means an implicit field, not its value.
    fn interface_default_input(&self, tree: u64, identifier: &str) -> Result<i64> {
        if self.synthetic.is_some_and(|s| s.trees.contains_key(&tree)) {
            return Ok(0);
        }
        let root = self
            .file
            .get(tree)
            .and_then(|group| group.field("tree_interface"))
            .and_then(|interface| interface.field("root_panel"))
            .context("missing group interface")?;
        let mut pending: Vec<u64> = root.pointers("items_array").collect();
        let mut seen = HashSet::new();
        while let Some(item) = pending.pop() {
            ensure!(seen.insert(item), "cyclic group interface");
            let item = self.file.get(item).context("missing interface item")?;
            match item.ty() {
                "bNodeTreeInterfacePanel" => pending.extend(item.pointers("items_array")),
                "bNodeTreeInterfaceSocket" if item.string("identifier") == identifier => {
                    return Ok(item.int("default_input"));
                }
                "bNodeTreeInterfaceSocket" => {}
                _ => bail!("unsupported interface item"),
            }
        }
        bail!("missing group interface socket")
    }

    /// The value entering an input socket: its link, or its stored default.
    fn input(&mut self, frame: &Rc<Frame>, node: usize, socket: &Socket) -> Result<Value> {
        let tree = frame.tree.clone();
        let links = tree
            .links_to
            .get(&socket.old)
            .map_or(&[][..], Vec::as_slice);
        ensure!(links.len() <= 1, "several links into a single input");
        let Some(link) = links.first() else {
            return Ok(match &socket.default {
                SocketValue::Float(v) => Value::Field(Rc::new(Field::Const(Scalar::Float(*v)))),
                SocketValue::Int(v) if socket.type_code == 6 => {
                    Value::Field(Rc::new(Field::Const(Scalar::Int(*v))))
                }
                SocketValue::Bool(v) => Value::Field(Rc::new(Field::Const(Scalar::Bool(*v)))),
                SocketValue::Vector(v) if socket.type_code == 1 => {
                    Value::Field(Rc::new(Field::Const(Scalar::Vector([v[0], v[1], v[2]]))))
                }
                SocketValue::Material(id) => Value::Material(*id),
                SocketValue::Object(id) => Value::Object(*id),
                SocketValue::String(text) => Value::Text(text.clone()),
                SocketValue::None if is_geometry(socket) => Value::Geo(None),
                SocketValue::None if socket.type_code == 13 => Value::Material(0),
                SocketValue::None if socket.type_code == 14 => Value::Rotation(Quat::IDENTITY),
                _ => bail!("unsupported socket default on {}", tree.nodes[node].idname),
            });
        };
        ensure!(link.to_node == tree.nodes[node].old, "inconsistent link");
        let from = *tree.by_old.get(&link.from_node).context("dangling link")?;
        let value = self.output(frame, from, link.from_socket)?;
        Ok(match (value, socket_kind(socket)) {
            (Value::Field(field), Some(kind)) => {
                let field = convert(field, kind);
                self.register(&field);
                Value::Field(field)
            }
            (value @ Value::Geo(_), None) if is_geometry(socket) => value,
            (value @ Value::Material(_), None) if socket.type_code == 13 => value,
            (value @ Value::Text(_), None) if socket.type_code == 7 => value,
            (value @ Value::Object(_), None) if socket.type_code == 8 => value,
            (value @ Value::Rotation(_), None) if socket.type_code == 14 => value,
            _ => bail!("unsupported link conversion"),
        })
    }

    fn field(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<Rc<Field>> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        match self.input(frame, node, socket)? {
            Value::Field(field) => Ok(field),
            _ => bail!("expected a field input"),
        }
    }

    fn geo(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<Option<Rc<Geo>>> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        ensure!(is_geometry(socket), "expected a geometry input");
        match self.input(frame, node, socket)? {
            Value::Geo(geo) => Ok(geo),
            _ => bail!("expected a geometry input"),
        }
    }

    /// A field input whose unlinked socket means an implicit field.
    fn field_or(
        &mut self,
        frame: &Rc<Frame>,
        node: usize,
        id: &str,
        implicit: Field,
    ) -> Result<Rc<Field>> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], &[id])?;
        if tree.links_to.get(&socket.old).is_none_or(Vec::is_empty) {
            return Ok(Rc::new(implicit));
        }
        self.field(frame, node, &[id])
    }

    fn storage_int(&self, node: &Node, ty: &str, field: &'static str) -> Result<i64> {
        if let Some(synthetic) = self.synthetic {
            return synthetic
                .storage
                .get(&(node.old, field))
                .copied()
                .with_context(|| format!("missing {ty}"));
        }
        let storage = self
            .file
            .get(node.old)
            .and_then(|value| value.follow("storage"))
            .filter(|storage| storage.ty() == ty)
            .with_context(|| format!("missing {ty}"))?;
        Ok(storage.int(field))
    }

    /// The value of an output socket. One that has none yet is recorded as
    /// missing and reported as an error: `drive` evaluates it and runs the
    /// asking node again.
    fn output(&mut self, frame: &Rc<Frame>, node: usize, socket: u64) -> Result<Value> {
        match self.memo.get(&(frame.id, socket)) {
            Some(value) => Ok(value.clone()),
            None => {
                self.missing.push((frame.clone(), node, socket));
                bail!("input not evaluated yet")
            }
        }
    }

    /// Run `request` once every socket it reads has a value. Sockets are
    /// evaluated on an explicit stack, each after the ones it asks for, so
    /// link chains and group nesting do not grow the native stack.
    fn drive<T>(&mut self, mut request: impl FnMut(&mut Self) -> Result<T>) -> Result<T> {
        loop {
            self.missing.clear();
            let error = match request(self) {
                Ok(value) => return Ok(value),
                Err(error) => error,
            };
            if self.missing.is_empty() {
                return Err(error);
            }
            // Entries are a socket and whether its node has run. Those that
            // have wait for a socket above them, so reaching one again is a
            // cycle.
            let mut stack: Vec<(Task, bool)> = self
                .missing
                .drain(..)
                .rev()
                .map(|task| (task, false))
                .collect();
            while let Some(((frame, node, socket), started)) = stack.last().cloned() {
                let key = (frame.id, socket);
                if !started {
                    if self.memo.contains_key(&key) {
                        stack.pop();
                        continue;
                    }
                    ensure!(self.visiting.insert(key), "cyclic node graph");
                    if let Some(entry) = stack.last_mut() {
                        entry.1 = true;
                    }
                }
                // Each run of a node is one unit of the stack budget.
                charge(self.remaining, 1)?;
                self.missing.clear();
                match self.compute(&frame, node, socket) {
                    Ok(value) => {
                        if let Value::Field(field) = &value {
                            self.register(field);
                        }
                        self.memo.insert(key, value);
                        self.visiting.remove(&key);
                        stack.pop();
                    }
                    Err(error) => {
                        if self.missing.is_empty() {
                            return Err(error);
                        }
                        stack.extend(self.missing.drain(..).rev().map(|task| (task, false)));
                    }
                }
            }
        }
    }

    fn compute(&mut self, frame: &Rc<Frame>, index: usize, socket: u64) -> Result<Value> {
        let tree = frame.tree.clone();
        let node = &tree.nodes[index];
        ensure!(node.flag & NODE_MUTED == 0, "muted node");
        let out = node
            .outputs
            .iter()
            .find(|s| s.old == socket)
            .context("missing output socket")?;
        ensure!(out.flag & SOCK_UNAVAIL == 0, "unavailable output socket");
        let field = |f: Field| Ok(Value::Field(Rc::new(f)));
        match node.idname.as_str() {
            "NodeGroupInput" => match &frame.parent {
                Some((parent, group)) => {
                    let outer = parent.tree.clone();
                    let target = outer.nodes[*group]
                        .inputs
                        .iter()
                        .find(|s| s.identifier == out.identifier)
                        .context("missing group input")?;
                    // An unlinked input whose interface names an implicit
                    // field (position, normal, index, ...) does not read
                    // the socket value; that case is not evaluated here.
                    ensure!(
                        outer
                            .links_to
                            .get(&target.old)
                            .is_some_and(|l| !l.is_empty())
                            || self.interface_default_input(tree.old, &out.identifier)? == 0,
                        "unsupported implicit group input"
                    );
                    self.input(parent, *group, target)
                }
                None => {
                    ensure!(
                        is_geometry(out) && node.outputs.first().map(|s| s.old) == Some(socket),
                        "unsupported modifier input"
                    );
                    Ok(Value::Geo(self.input.clone()))
                }
            },
            "NodeReroute" => {
                let input = node.inputs.first().context("reroute input")?;
                // Blender ignores the links leaving a reroute nothing enters.
                ensure!(
                    tree.links_to.get(&input.old).is_some_and(|l| !l.is_empty()),
                    "dangling reroute"
                );
                self.input(frame, index, input)
            }
            "GeometryNodeGroup" => {
                ensure!(node.id != 0, "empty group node");
                let child = match self.frames.get(&(frame.id, index)) {
                    Some(child) => child.clone(),
                    None => {
                        let inner = self.tree(node.id)?;
                        // Blender refuses a group inside itself. The trees
                        // from the modifier's down to this one are all
                        // loaded, so more of them than trees loaded means
                        // one repeats.
                        ensure!(frame.depth + 1 < self.trees.len(), "recursive node group");
                        charge(self.remaining, 1)?;
                        self.frame_count += 1;
                        let child = Rc::new(Frame {
                            id: self.frame_count,
                            depth: frame.depth + 1,
                            tree: inner,
                            parent: Some((frame.clone(), index)),
                        });
                        self.frames.insert((frame.id, index), child.clone());
                        child
                    }
                };
                let inner = child.tree.clone();
                let output = inner.output.context("group without output")?;
                ensure!(
                    inner.nodes[output].flag & NODE_MUTED == 0,
                    "muted group output"
                );
                let target = inner.nodes[output]
                    .inputs
                    .iter()
                    .find(|s| s.identifier == out.identifier)
                    .context("missing group output")?;
                self.input(&child, output, target)
            }
            "GeometryNodeInputPosition" => field(Field::Position),
            "GeometryNodeInputNormal" => {
                ensure!(named(out, "Normal"), "unsupported normal output");
                field(Field::Normal)
            }
            "GeometryNodeInputIndex" => field(Field::Index),
            "GeometryNodeInputNamedAttribute" => {
                ensure!(named(out, "Attribute"), "unsupported attribute output");
                let kind =
                    match self.storage_int(node, "NodeGeometryInputNamedAttribute", "data_type")? {
                        10 => Kind::Float,
                        11 => Kind::Int,
                        48 => Kind::Vector,
                        50 => Kind::Bool,
                        _ => bail!("unsupported attribute type"),
                    };
                let name = self.text(frame, index, "Name")?;
                // Internal names are hidden from nodes, and custom normals
                // are not modelled.
                ensure!(
                    !name.starts_with('.') && name != "custom_normal",
                    "unsupported attribute name"
                );
                field(Field::Attribute(name, kind))
            }
            "ShaderNodeMath" => {
                let op = i32::from(node.custom1);
                let arity = math_arity(op).context("unsupported math operation")?;
                let mut args = Vec::with_capacity(arity);
                for id in &["Value", "Value_001", "Value_002"][..arity] {
                    args.push(self.field(frame, index, &[id])?);
                }
                field(Field::Math(op, node.custom2 != 0, args))
            }
            "ShaderNodeVectorMath" => {
                let op = i32::from(node.custom1);
                ensure!(
                    matches!(op, 0..=4 | 7..=11 | 17..=19)
                        && named(
                            out,
                            if matches!(op, 7..=9) {
                                "Value"
                            } else {
                                "Vector"
                            }
                        ),
                    "unsupported vector math operation"
                );
                let args = vec![
                    self.field(frame, index, &["Vector"])?,
                    self.field(frame, index, &["Vector_001"])?,
                    self.field(frame, index, &["Scale"])?,
                ];
                field(Field::VectorMath(op, args))
            }
            "ShaderNodeSeparateXYZ" => {
                let axis = ["X", "Y", "Z"]
                    .iter()
                    .position(|axis| named(out, axis))
                    .context("unsupported axis")?;
                field(Field::Separate(
                    axis,
                    self.field(frame, index, &["Vector"])?,
                ))
            }
            "ShaderNodeCombineXYZ" => field(Field::Combine([
                self.field(frame, index, &["X"])?,
                self.field(frame, index, &["Y"])?,
                self.field(frame, index, &["Z"])?,
            ])),
            "ShaderNodeMapRange" => {
                ensure!(
                    self.storage_int(node, "NodeMapRange", "data_type")? == 10
                        && named(out, "Result"),
                    "unsupported map range type"
                );
                let interpolation =
                    self.storage_int(node, "NodeMapRange", "interpolation_type")? as i32;
                ensure!((0..=3).contains(&interpolation), "unsupported map range");
                let clamp = self.storage_int(node, "NodeMapRange", "clamp")? != 0;
                let args = [
                    self.field(frame, index, &["Value"])?,
                    self.field(frame, index, &["From Min", "From_Min"])?,
                    self.field(frame, index, &["From Max", "From_Max"])?,
                    self.field(frame, index, &["To Min", "To_Min"])?,
                    self.field(frame, index, &["To Max", "To_Max"])?,
                    self.field(frame, index, &["Steps"])?,
                ];
                field(Field::MapRange {
                    interpolation,
                    clamp,
                    args,
                })
            }
            "ShaderNodeClamp" => {
                ensure!(matches!(node.custom1, 0 | 1), "unsupported clamp");
                field(Field::Clamp(
                    node.custom1 == 1,
                    [
                        self.field(frame, index, &["Value"])?,
                        self.field(frame, index, &["Min"])?,
                        self.field(frame, index, &["Max"])?,
                    ],
                ))
            }
            "FunctionNodeCompare" => {
                let ty = "NodeFunctionCompare";
                let int = match self.storage_int(node, ty, "data_type")? {
                    0 => false,
                    6 => true,
                    _ => bail!("unsupported comparison type"),
                };
                let op = self.storage_int(node, ty, "operation")? as i32;
                ensure!((0..=5).contains(&op), "unsupported comparison");
                let (a, b) = if int { ("A_INT", "B_INT") } else { ("A", "B") };
                // Only float equality tests have an epsilon socket.
                let epsilon = if !int && matches!(op, 4 | 5) {
                    self.field(frame, index, &["Epsilon"])?
                } else {
                    Rc::new(Field::Const(Scalar::Float(0.0)))
                };
                field(Field::Compare {
                    int,
                    op,
                    args: [
                        self.field(frame, index, &[a, "A"])?,
                        self.field(frame, index, &[b, "B"])?,
                        epsilon,
                    ],
                })
            }
            "FunctionNodeBooleanMath" => {
                ensure!(
                    (0..=8).contains(&node.custom1),
                    "unsupported boolean operation"
                );
                // Not has a single operand.
                let second = if node.custom1 == 2 {
                    Rc::new(Field::Const(Scalar::Bool(false)))
                } else {
                    self.field(frame, index, &["Boolean_001"])?
                };
                field(Field::BoolMath(
                    i32::from(node.custom1),
                    self.field(frame, index, &["Boolean"])?,
                    second,
                ))
            }
            "FunctionNodeRotateVector" => {
                let rotation_socket = find_input(node, &["Rotation"])?;
                let rotation = match self.input(frame, index, rotation_socket)? {
                    Value::Rotation(q) => q,
                    _ => bail!("unsupported rotation input"),
                };
                field(Field::RotateVector(
                    rotation,
                    self.field(frame, index, &["Vector"])?,
                ))
            }
            "ShaderNodeMix" => {
                ensure!(
                    self.storage_int(node, "NodeShaderMix", "data_type")? == 1
                        && (named(out, "Result") || named(out, "Result_Vector")),
                    "unsupported mix type"
                );
                let a = self.field(frame, index, &["A_Vector"])?;
                let b = self.field(frame, index, &["B_Vector"])?;
                let factor = self.field(frame, index, &["Factor_Float"])?;
                field(Field::MixVector { factor, a, b })
            }
            "FunctionNodeRandomValue" => {
                let kind = match self.storage_int(node, "NodeRandomValue", "data_type")? {
                    10 => Kind::Float,
                    11 => Kind::Int,
                    48 => Kind::Vector,
                    50 => Kind::Bool,
                    _ => bail!("unsupported random type"),
                };
                let id = self.field_or(frame, index, "ID", Field::IdOrIndex)?;
                let seed = self.field(frame, index, &["Seed"])?;
                let (min, max) = match kind {
                    Kind::Bool => (
                        self.field(frame, index, &["Probability"])?,
                        Rc::new(Field::Const(Scalar::Bool(true))),
                    ),
                    _ => (
                        self.field(frame, index, &["Min"])?,
                        self.field(frame, index, &["Max"])?,
                    ),
                };
                field(Field::RandomValue {
                    kind,
                    min,
                    max,
                    id,
                    seed,
                })
            }
            "ShaderNodeTexNoise" => {
                ensure!(
                    named(out, "Fac") || named(out, "Factor"),
                    "unsupported noise output"
                );
                let dimensions = self.storage_int(node, "NodeTexNoise", "dimensions")?;
                ensure!(
                    (1..=4).contains(&dimensions),
                    "unsupported noise dimensions"
                );
                let dimensions = dimensions as usize;
                let noise_type = self.storage_int(node, "NodeTexNoise", "type")? as i32;
                ensure!((0..=4).contains(&noise_type), "unsupported noise type");
                let normalize = self.storage_int(node, "NodeTexNoise", "normalize")? != 0;
                let input_or = |interp: &mut Self, id: &str, default: f32| -> Result<Rc<Field>> {
                    match find_input(node, &[id]) {
                        Ok(socket) if !tree.links_to.get(&socket.old).is_none_or(Vec::is_empty) => {
                            let value = interp.field(frame, index, &[id])?;
                            Ok(value)
                        }
                        Ok(socket) => match &socket.default {
                            SocketValue::Float(v) => Ok(Rc::new(Field::Const(Scalar::Float(*v)))),
                            _ => Ok(Rc::new(Field::Const(Scalar::Float(default)))),
                        },
                        Err(_) => Ok(Rc::new(Field::Const(Scalar::Float(default)))),
                    }
                };
                let vector = if dimensions == 1 {
                    Rc::new(Field::Const(Scalar::Vector([0.0; 3])))
                } else if find_input(node, &["Vector"])
                    .ok()
                    .is_some_and(|socket| tree.links_to.get(&socket.old).is_none_or(Vec::is_empty))
                {
                    Rc::new(Field::Position)
                } else {
                    self.field(frame, index, &["Vector"])?
                };
                let w = input_or(self, "W", 0.0)?;
                let scale = input_or(self, "Scale", 5.0)?;
                let detail = input_or(self, "Detail", 2.0)?;
                let roughness = input_or(self, "Roughness", 0.5)?;
                let lacunarity = input_or(self, "Lacunarity", 2.0)?;
                let offset = input_or(self, "Offset", 0.0)?;
                let gain = input_or(self, "Gain", 1.0)?;
                let distortion = input_or(self, "Distortion", 0.0)?;
                field(Field::Noise {
                    dimensions,
                    noise_type,
                    normalize,
                    vector,
                    w,
                    scale,
                    detail,
                    roughness,
                    lacunarity,
                    offset,
                    gain,
                    distortion,
                })
            }
            "GeometryNodeSwitch" => {
                let input_type = self.storage_int(node, "NodeSwitch", "input_type")?;
                let condition = self.field(frame, index, &["Switch"])?;
                if is_geometry(out) {
                    ensure!(input_type == 10, "switch type mismatch");
                    let Scalar::Bool(condition) = self.constant(&condition)? else {
                        bail!("expected a boolean switch");
                    };
                    let id = if condition { "True" } else { "False" };
                    let socket = find_input(node, &[id])?;
                    match self.input(frame, index, socket)? {
                        value @ Value::Geo(_) => Ok(value),
                        _ => bail!("expected a geometry switch"),
                    }
                } else {
                    let kind = socket_kind(out).context("unsupported switch output")?;
                    let if_false = self.field(frame, index, &["False"])?;
                    let if_true = self.field(frame, index, &["True"])?;
                    field(Field::Switch {
                        kind,
                        condition,
                        if_false,
                        if_true,
                    })
                }
            }
            "GeometryNodeIndexSwitch" => {
                ensure!(named(out, "Output"), "unsupported index switch output");
                let data_type = self.storage_int(node, "NodeIndexSwitch", "data_type")?;
                let items: Vec<&str> = node
                    .inputs
                    .iter()
                    .filter(|s| s.identifier.starts_with("Item_"))
                    .map(|s| s.identifier.as_str())
                    .collect();
                ensure!(!items.is_empty(), "empty index switch");
                let index_field = self.field(frame, index, &["Index"])?;
                if data_type == 10 {
                    let index_value = self.constant(&index_field)?;
                    let Scalar::Int(switch_index) = index_value else {
                        bail!("expected an integer switch index");
                    };
                    let Some(&item) = usize::try_from(switch_index)
                        .ok()
                        .and_then(|i| items.get(i))
                    else {
                        return Ok(Value::Geo(None));
                    };
                    let socket = find_input(node, &[item])?;
                    match self.input(frame, index, socket)? {
                        value @ Value::Geo(_) => Ok(value),
                        _ => bail!("expected a geometry switch"),
                    }
                } else {
                    let kind = socket_kind(out).context("unsupported index switch type")?;
                    let mut fields = Vec::with_capacity(items.len());
                    for item in &items {
                        fields.push(self.field(frame, index, &[item])?);
                    }
                    field(Field::IndexSwitch {
                        kind,
                        index: index_field,
                        items: fields,
                    })
                }
            }
            "GeometryNodeBlurAttribute" => {
                ensure!(named(out, "Value"), "unsupported blur output");
                let kind = match node.custom1 {
                    10 => Kind::Float,
                    11 => Kind::Int,
                    48 => Kind::Vector,
                    _ => bail!("unsupported blur data type"),
                };
                let iterations_field = self.field(frame, index, &["Iterations"])?;
                let Scalar::Int(iterations) = self.constant(&iterations_field)? else {
                    bail!("unsupported blur iterations");
                };
                let value = convert(self.field(frame, index, &["Value"])?, kind);
                let weight = convert(self.field(frame, index, &["Weight"])?, Kind::Float);
                field(Field::Blur {
                    kind,
                    value,
                    weight,
                    iterations,
                })
            }
            _ => self.geometry_node(frame, index, out),
        }
    }

    fn text(&mut self, frame: &Rc<Frame>, node: usize, id: &str) -> Result<String> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], &[id])?;
        match self.input(frame, node, socket)? {
            Value::Text(text) => Ok(text),
            _ => bail!("expected a string input"),
        }
    }

    fn geometry_node(&mut self, frame: &Rc<Frame>, index: usize, out: &Socket) -> Result<Value> {
        let tree = frame.tree.clone();
        let node = &tree.nodes[index];
        let anonymous = |name: &str| format!(".anon.{}.{:x}.{name}", frame.id, node.old);
        let done = |geo: Geo| -> Result<Value> { Ok(Value::Geo(Some(Rc::new(geo)))) };
        match node.idname.as_str() {
            "GeometryNodeSetPosition" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let selection = self.field(frame, index, &["Selection"])?;
                let position = self.field_or(frame, index, "Position", Field::Position)?;
                let offset = self.field(frame, index, &["Offset"])?;
                let mut eval =
                    FieldEval::shared(&geo, Domain::Point, self.remaining, &mut self.normals);
                let selection = eval.eval(&selection)?;
                let position = eval.eval(&position)?;
                let offset = eval.eval(&offset)?;
                let (selection, position, offset) =
                    (bools(&selection)?, vectors(&position)?, vectors(&offset)?);
                drop(eval);
                let mut geo = self.copy(&geo)?;
                for (i, p) in geo.positions.iter_mut().enumerate() {
                    if selection[i] {
                        *p = mesh_nodes::add(position[i], offset[i]);
                    }
                }
                ensure!(
                    geo.positions.iter().flatten().all(|v| v.is_finite()),
                    "non-finite position"
                );
                done(geo)
            }
            "GeometryNodeStoreNamedAttribute" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let ty = "NodeGeometryStoreNamedAttribute";
                let kind = match self.storage_int(node, ty, "data_type")? {
                    10 => Kind::Float,
                    11 => Kind::Int,
                    48 => Kind::Vector,
                    50 => Kind::Bool,
                    _ => bail!("unsupported attribute type"),
                };
                let domain = match self.storage_int(node, ty, "domain")? {
                    0 => Domain::Point,
                    1 => Domain::Edge,
                    2 => Domain::Face,
                    3 => Domain::Corner,
                    _ => bail!("unsupported attribute domain"),
                };
                let name = self.text(frame, index, "Name")?;
                if name.is_empty() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let builtin = match name.as_str() {
                    "material_index" => Some((Domain::Face, Kind::Int)),
                    "sharp_face" => Some((Domain::Face, Kind::Bool)),
                    "sharp_edge" => Some((Domain::Edge, Kind::Bool)),
                    _ => None,
                };
                ensure!(
                    !name.starts_with('.')
                        && name != "position"
                        && name != "custom_normal"
                        && !geo.groups.contains(&name)
                        && !geo.unmodeled.contains(&name)
                        && builtin.is_none_or(|b| b == (domain, kind)),
                    "unsupported attribute name"
                );
                let selection = self.field(frame, index, &["Selection"])?;
                let value = convert(self.field(frame, index, &["Value"])?, kind);
                let full =
                    self.is_const(&selection) && self.constant(&selection)? == Scalar::Bool(true);
                let constant = self.is_const(&value);
                let mut eval = FieldEval::shared(&geo, domain, self.remaining, &mut self.normals);
                let selection = eval.bools(&selection)?;
                let field = value;
                let value = eval.eval(&field)?;
                let storage = captured(
                    &geo,
                    &name,
                    domain,
                    kind,
                    constant,
                    full,
                    eval.storage(&field),
                );
                let mut data = if selection.iter().all(|&s| s) {
                    (*value).clone()
                } else {
                    // Unselected elements keep the existing attribute, read
                    // on this domain and type.
                    let old = match geo.attr(&name) {
                        Some(attr) => geo.read_attr(attr, domain)?.0.convert(kind),
                        None => {
                            ensure!(geo.complete, "unsupported attribute source");
                            Data::zeros(kind, geo.domain_size(domain))
                        }
                    };
                    select(&selection, &value, &old)
                };
                if let (Data::Int(indices), "material_index") = (&mut data, name.as_str()) {
                    indices
                        .iter_mut()
                        .for_each(|i| *i = (*i).clamp(0, i32::from(i16::MAX)));
                }
                drop(eval);
                let mut geo = self.copy(&geo)?;
                geo.set_attr(&name, domain, data, storage);
                done(geo)
            }
            "GeometryNodeSeparateGeometry" | "GeometryNodeDeleteGeometry" => {
                let delete = node.idname == "GeometryNodeDeleteGeometry";
                let ty = if delete {
                    ensure!(
                        self.storage_int(node, "NodeGeometryDeleteGeometry", "mode")? == 0,
                        "unsupported delete mode"
                    );
                    "NodeGeometryDeleteGeometry"
                } else {
                    "NodeGeometrySeparateGeometry"
                };
                let domain = match self.storage_int(node, ty, "domain")? {
                    0 => Domain::Point,
                    1 => Domain::Edge,
                    2 => Domain::Face,
                    _ => bail!("unsupported selection domain"),
                };
                let invert = if delete {
                    true
                } else if named(out, "Selection") {
                    false
                } else {
                    ensure!(named(out, "Inverted"), "unsupported separate output");
                    true
                };
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let selection = self.field(frame, index, &["Selection"])?;
                // `mesh_copy_selection` leaves the mesh alone on an empty
                // domain or a constant true selection and removes it on a
                // constant false one, loose elements included.
                if geo.domain_size(domain) == 0 {
                    return Ok(Value::Geo(Some(geo)));
                }
                if self.is_const(&selection) {
                    let Scalar::Bool(keep) = self.constant(&selection)? else {
                        bail!("expected a boolean selection");
                    };
                    return Ok(Value::Geo((keep != invert).then_some(geo)));
                }
                let mut eval = FieldEval::shared(&geo, domain, self.remaining, &mut self.normals);
                let values = eval.bools(&selection)?;
                // A selection that evaluates to one value reaches
                // `mesh_copy_selection` as one value, negated or not: the
                // mesh is then kept or dropped whole, loose elements
                // included.
                let stored = eval.storage(&selection);
                drop(eval);
                let mut selection = values;
                if stored == Storage::Single {
                    let keep = selection.first().copied().unwrap_or(false);
                    return Ok(Value::Geo((keep != invert).then_some(geo)));
                }
                if invert {
                    selection.iter_mut().for_each(|s| *s = !*s);
                }
                let whole = stored == Storage::Unsure && !selection.contains(&false);
                match geo.copy_selection(&selection, domain, self.remaining)? {
                    // One value would have kept the loose elements too.
                    mesh_nodes::Kept::Part(_) if whole => bail!("unsupported attribute storage"),
                    mesh_nodes::Kept::Part(part) => done(*part),
                    mesh_nodes::Kept::Everything => Ok(Value::Geo(Some(geo))),
                    mesh_nodes::Kept::Nothing => Ok(Value::Geo(None)),
                }
            }
            "GeometryNodeObjectInfo" => {
                let as_instance = self.field(frame, index, &["As Instance", "As_Instance"])?;
                ensure!(
                    self.constant(&as_instance)? == Scalar::Bool(false),
                    "unsupported object info instance"
                );
                let space = self.storage_int(node, "NodeGeometryObjectInfo", "transform_space")?;
                ensure!(matches!(space, 0 | 1), "unsupported object info space");
                let socket = find_input(node, &["Object"])?;
                let Value::Object(object) = self.input(frame, index, socket)? else {
                    bail!("expected an object input");
                };
                if is_geometry(out) {
                    if object == 0 {
                        return Ok(Value::Geo(None));
                    }
                    let target_object = self
                        .context
                        .and_then(|ctx| ctx.objects.iter().find(|o| o.old == object));
                    let target = self
                        .file
                        .get(object)
                        .filter(|value| value.ty() == "Object" && value.int("type") == 1)
                        .context("unsupported object info target")?;
                    let has_modifiers =
                        target_object.is_some_and(|o| o.modifiers.iter().any(|m| m.show_render));
                    if self.context.is_none()
                        && space == 0
                        && !has_modifiers
                        && target.ptr("modifiers.first") == 0
                    {
                        let mut mesh = self.file.mesh(target.ptr("data"))?;
                        ensure!(
                            target.int("totcol") == 0
                                && self
                                    .file
                                    .get(mesh.old)
                                    .is_some_and(|data| data.int("totcol") == 0)
                                && mesh.uvs.is_empty()
                                && mesh.uv_maps.is_empty()
                                && mesh.float2_attributes.is_empty()
                                && mesh.colors.is_empty(),
                            "unsupported object info target data"
                        );
                        if self
                            .file
                            .get(mesh.old)
                            .is_some_and(|data| data.ptr("key") != 0)
                        {
                            mesh.positions = super::super::shapes::positions(
                                self.file,
                                &mesh,
                                saved_frame(self.file)?,
                            )?;
                        }
                        let geo = Geo::from_mesh(self.file, &mesh, &[], true)?;
                        charge(&mut *self.remaining, geo.size())?;
                        return done(geo);
                    }
                    let context = self.context.context("missing node context")?;
                    let transform = if space == 1 {
                        let worlds = context.worlds;
                        let self_world = worlds
                            .get(&self.self_object)
                            .context("missing modifier object transform")?;
                        let target_world = worlds
                            .get(&object)
                            .context("missing object info transform")?;
                        Some(self_world.inverse() * *target_world)
                    } else {
                        None
                    };
                    let geo = if let Ok(mut cage) =
                        super::target_mesh(self.file, object, self.remaining, context)
                        && super::stack_geometry::edges(&mut cage).is_ok()
                        && let target_mats = target_object
                            .map(|o| {
                                o.material_slots
                                    .iter()
                                    .map(|s| s.material)
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default()
                        && let Ok(mut g) =
                            Geo::from_mesh(self.file, &cage, &target_mats, !has_modifiers)
                    {
                        if let Some(m) = transform {
                            for p in &mut g.positions {
                                let tp = m.transform_point3(glam::Vec3::from_array(*p)).to_array();
                                ensure!(
                                    tp.iter().all(|v| v.is_finite()),
                                    "non-finite object info transformed position"
                                );
                                *p = tp;
                            }
                            if m.determinant() < 0.0 {
                                // Reflection is handled if needed, or custom normals invalidated.
                                g.custom_normals = false;
                            }
                        }
                        g
                    } else {
                        let mesh =
                            super::target_geometry(self.file, object, self.remaining, context)?;
                        geo_from_render(&mesh, transform)?
                    };
                    charge(&mut *self.remaining, geo.size())?;
                    return done(geo);
                }
                let transform = match object {
                    0 => Mat4::IDENTITY,
                    _ => {
                        let target_world = self
                            .context
                            .and_then(|ctx| ctx.worlds.get(&object).copied())
                            .or_else(|| {
                                self.file.get(object).and_then(|_| {
                                    self.file
                                        .object_world(object)
                                        .map(|m| Mat4::from_cols_array_2d(&m))
                                })
                            })
                            .context("missing object info transform")?;
                        if space == 1 {
                            let self_world = self
                                .context
                                .and_then(|ctx| ctx.worlds.get(&self.self_object).copied())
                                .context("missing modifier object transform")?;
                            self_world.inverse() * target_world
                        } else {
                            target_world
                        }
                    }
                };
                let columns = [
                    transform.x_axis.truncate(),
                    transform.y_axis.truncate(),
                    transform.z_axis.truncate(),
                ];
                let mut scale = [
                    columns[0].length(),
                    columns[1].length(),
                    columns[2].length(),
                ];
                let normalized = Mat4::from_cols(
                    columns[0].normalize_or_zero().extend(0.0),
                    columns[1].normalize_or_zero().extend(0.0),
                    columns[2].normalize_or_zero().extend(0.0),
                    glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
                );
                let rotation = if normalized.determinant() < 0.0 {
                    for s in &mut scale {
                        *s = -*s;
                    }
                    Quat::from_mat4(&-normalized)
                } else {
                    Quat::from_mat4(&normalized)
                };
                if named(out, "Rotation") {
                    Ok(Value::Rotation(rotation))
                } else if named(out, "Location") {
                    let l = transform.w_axis.truncate();
                    Ok(Value::Field(Rc::new(Field::Const(Scalar::Vector([
                        l.x, l.y, l.z,
                    ])))))
                } else if named(out, "Scale") {
                    Ok(Value::Field(Rc::new(Field::Const(Scalar::Vector(scale)))))
                } else {
                    bail!("unsupported object info output")
                }
            }
            "GeometryNodeSampleIndex" => {
                let ty = "NodeGeometrySampleIndex";
                let kind = match self.storage_int(node, ty, "data_type")? {
                    10 => Kind::Float,
                    11 => Kind::Int,
                    48 => Kind::Vector,
                    50 => Kind::Bool,
                    _ => bail!("unsupported sample type"),
                };
                let domain = match self.storage_int(node, ty, "domain")? {
                    0 => Domain::Point,
                    1 => Domain::Edge,
                    2 => Domain::Face,
                    3 => Domain::Corner,
                    _ => bail!("unsupported sample domain"),
                };
                let clamp = self.storage_int(node, ty, "clamp")? != 0;
                let source = self.geo(frame, index, &["Geometry"])?;
                let value = self.field(frame, index, &["Value"])?;
                let index_field = self.field(frame, index, &["Index"])?;
                let values = match source {
                    Some(geo) => FieldEval::shared(&geo, domain, self.remaining, &mut self.normals)
                        .eval(&convert(value, kind))?,
                    None => Rc::new(Data::zeros(kind, 0)),
                };
                // The field keeps this buffer for as long as it lives.
                charge(self.remaining, values.len())?;
                Ok(Value::Field(Rc::new(Field::SampleIndex {
                    values,
                    index: index_field,
                    clamp,
                })))
            }
            "GeometryNodeProximity" => {
                ensure!(
                    self.storage_int(node, "NodeGeometryProximity", "target_element")? == 2,
                    "unsupported proximity target type"
                );
                for id in ["Group ID", "Sample Group ID"] {
                    if let Ok(socket) = find_input(node, &[id]) {
                        ensure!(
                            tree.links_to.get(&socket.old).is_none_or(Vec::is_empty),
                            "unsupported proximity group"
                        );
                    }
                }
                let target = self.geo(frame, index, &["Target", "Geometry"])?;
                let tree = match target {
                    Some(geo) => Some(self.surface_tree(&geo)?),
                    None => None,
                };
                if tree.is_some() {
                    charge(self.remaining, 1)?;
                }
                let position = self.field_or(frame, index, "Source Position", Field::Position)?;
                let distance = if named(out, "Distance") {
                    true
                } else if named(out, "Position") {
                    false
                } else {
                    bail!("unsupported proximity output");
                };
                Ok(Value::Field(Rc::new(Field::Proximity {
                    tree,
                    position,
                    distance,
                })))
            }
            "GeometryNodeSampleNearest" => {
                ensure!(named(out, "Index"), "unsupported sample nearest output");
                let domain = match node.custom2 {
                    0 => Domain::Point,
                    1 => Domain::Edge,
                    2 => Domain::Face,
                    3 => Domain::Corner,
                    _ => bail!("unsupported sample nearest domain"),
                };
                for id in ["Group ID", "Sample Group ID"] {
                    if let Ok(socket) = find_input(node, &[id]) {
                        ensure!(
                            tree.links_to.get(&socket.old).is_none_or(Vec::is_empty),
                            "unsupported sample nearest group"
                        );
                    }
                }
                let target = self.geo(frame, index, &["Geometry"])?;
                let tree = match target {
                    Some(geo) => {
                        let Data::Vector(pts) = geo.positions_on(domain) else {
                            bail!("invalid sample nearest domain positions");
                        };
                        charge(self.remaining, pts.len().max(1))?;
                        PointTree::build(&pts).map(Rc::new)
                    }
                    None => None,
                };
                let position = self.field_or(frame, index, "Sample Position", Field::Position)?;
                Ok(Value::Field(Rc::new(Field::SampleNearest {
                    tree,
                    position,
                })))
            }
            "GeometryNodeSampleNearestSurface" => {
                ensure!(named(out, "Value"), "unsupported sample output");
                for id in ["Group ID", "Sample Group ID"] {
                    if let Ok(socket) = find_input(node, &[id]) {
                        ensure!(
                            tree.links_to.get(&socket.old).is_none_or(Vec::is_empty),
                            "unsupported surface sample group"
                        );
                    }
                }
                let target = self
                    .geo(frame, index, &["Mesh"])?
                    .context("missing sample surface")?;
                let value = self.field(frame, index, &["Value"])?;
                ensure!(
                    matches!(&*value, Field::Normal),
                    "unsupported sampled field"
                );
                ensure!(
                    geo_normals_are_point(&target),
                    "unsupported target normals domain"
                );
                let surface = self.surface_tree(&target)?;
                let position = self.field_or(frame, index, "Sample Position", Field::Position)?;
                charge(self.remaining, 1)?;
                Ok(Value::Field(Rc::new(Field::SampleNearestSurface {
                    tree: surface,
                    target,
                    value,
                    domain: Domain::Point,
                    position,
                })))
            }

            "GeometryNodeSubdivideMesh" => {
                let geo = self.geo(frame, index, &["Mesh"])?;
                let level = self.field(frame, index, &["Level"])?;
                let Scalar::Int(level) = self.constant(&level)? else {
                    bail!("unsupported subdivision level");
                };
                match geo {
                    Some(geo) if level > 0 => {
                        ensure!(level <= 15, "unsupported subdivision level");
                        done(mesh_subdiv::subdivide(
                            &geo,
                            level as u32,
                            &mut *self.remaining,
                        )?)
                    }
                    geo => Ok(Value::Geo(geo)),
                }
            }
            "GeometryNodeExtrudeMesh" => {
                ensure!(
                    self.storage_int(node, "NodeGeometryExtrudeMesh", "mode")? == 2,
                    "unsupported extrude mode"
                );
                let individual = self.field(frame, index, &["Individual"])?;
                ensure!(
                    self.constant(&individual)? == Scalar::Bool(false),
                    "unsupported individual extrusion"
                );
                let (top, side) = (anonymous("Top"), anonymous("Side"));
                if !is_geometry(out) {
                    let name = if named(out, "Top") {
                        top
                    } else {
                        ensure!(named(out, "Side"), "unsupported extrude output");
                        side
                    };
                    return Ok(Value::Field(Rc::new(Field::Attribute(name, Kind::Bool))));
                }
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let selection = self.field(frame, index, &["Selection"])?;
                let offset = self.field_or(frame, index, "Offset", Field::Normal)?;
                let scale = self.field(frame, index, &["Offset Scale", "Offset_Scale"])?;
                let single = self.is_const(&offset) && self.is_const(&scale);
                let mut eval =
                    FieldEval::shared(&geo, Domain::Face, self.remaining, &mut self.normals);
                let selection = eval.bools(&selection)?;
                let offset = eval.eval(&offset)?;
                let scale = eval.eval(&scale)?;
                let offsets: Vec<[f32; 3]> = vectors(&offset)?
                    .iter()
                    .zip(floats(&scale)?)
                    .map(|(o, s)| mesh_nodes::scale(*o, *s))
                    .collect();
                drop(eval);
                let mut geo = self.copy(&geo)?;
                geo.extrude_face_regions(
                    &selection,
                    &offsets,
                    single,
                    Some(&top),
                    Some(&side),
                    &mut *self.remaining,
                )?;
                ensure!(
                    geo.positions.iter().flatten().all(|v| v.is_finite()),
                    "non-finite position"
                );
                done(geo)
            }
            "GeometryNodeSetShadeSmooth" => {
                let (domain, name) = match node.custom1 {
                    1 => (Domain::Edge, "sharp_edge"),
                    2 => (Domain::Face, "sharp_face"),
                    _ => bail!("unsupported shade smooth domain"),
                };
                let Some(geo) = self.geo(frame, index, &["Geometry", "Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let selection = self.field(frame, index, &["Selection"])?;
                let smooth = self.field(frame, index, &["Shade Smooth", "Shade_Smooth"])?;
                // `set_sharp`: with constants, a false selection changes
                // nothing and smooth everywhere removes the attribute;
                // everything else is captured like a stored attribute.
                let constant = |interp: &mut Self, field: &Rc<Field>| -> Result<Option<bool>> {
                    if !interp.is_const(field) {
                        return Ok(None);
                    }
                    match interp.constant(field)? {
                        Scalar::Bool(value) => Ok(Some(value)),
                        _ => bail!("expected a boolean input"),
                    }
                };
                if geo.domain_size(domain) == 0 {
                    return Ok(Value::Geo(Some(geo)));
                }
                let chosen = (constant(self, &selection)?, constant(self, &smooth)?);
                match chosen {
                    (Some(false), Some(_)) => return Ok(Value::Geo(Some(geo))),
                    (Some(true), Some(true)) => {
                        if geo.attr(name).is_none() {
                            return Ok(Value::Geo(Some(geo)));
                        }
                        let mut geo = self.copy(&geo)?;
                        geo.attrs.retain(|attr| attr.name != name);
                        return done(geo);
                    }
                    _ => {}
                }
                let mut eval = FieldEval::shared(&geo, domain, self.remaining, &mut self.normals);
                let selection = eval.bools(&selection)?;
                let field = smooth;
                let smooth = eval.bools(&field)?;
                // Negating the field keeps how it is stored.
                let storage = captured(
                    &geo,
                    name,
                    domain,
                    Kind::Bool,
                    chosen.1.is_some(),
                    chosen.0 == Some(true),
                    eval.storage(&field),
                );
                let mut sharp = match geo.attr(name) {
                    Some(attr) => {
                        ensure!(attr.domain == domain, "unsupported sharpness attribute");
                        bools(&attr.data)?.to_vec()
                    }
                    None => vec![false; geo.domain_size(domain)],
                };
                for (i, value) in sharp.iter_mut().enumerate() {
                    if selection[i] {
                        *value = !smooth[i];
                    }
                }
                drop(eval);
                let mut geo = self.copy(&geo)?;
                geo.set_attr(name, domain, Data::Bool(sharp), storage);
                done(geo)
            }
            "GeometryNodeSetMaterial" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let socket = find_input(node, &["Material"])?;
                let Value::Material(material) = self.input(frame, index, socket)? else {
                    bail!("expected a material input");
                };
                let selection = self.field(frame, index, &["Selection"])?;
                let selection =
                    FieldEval::shared(&geo, Domain::Face, self.remaining, &mut self.normals)
                        .eval(&selection)?;
                let selection = bools(&selection)?;
                if geo.face_count() == 0 {
                    return Ok(Value::Geo(Some(geo)));
                }
                let mut geo = self.copy(&geo)?;
                geo.set_material(selection, material);
                done(geo)
            }
            "GeometryNodeJoinGeometry" => {
                let socket = find_input(node, &["Geometry"])?;
                let links = tree
                    .links_to
                    .get(&socket.old)
                    .map_or(&[][..], Vec::as_slice);
                // Reading an input is a unit of work, as running a node is.
                charge(self.remaining, links.len())?;
                let mut parts = Vec::with_capacity(links.len());
                // Ask for every input before giving up on the missing ones,
                // so a join with many inputs runs twice, not once per input.
                let asked = self.missing.len();
                for link in links {
                    let from = *tree.by_old.get(&link.from_node).context("dangling link")?;
                    match self.output(frame, from, link.from_socket) {
                        Ok(Value::Geo(Some(geo))) => parts.push(geo),
                        Ok(Value::Geo(None)) | Err(_) => {}
                        Ok(_) => bail!("expected a geometry input"),
                    }
                }
                ensure!(self.missing.len() == asked, "input not evaluated yet");
                if let [only] = parts.as_slice() {
                    return Ok(Value::Geo(Some(only.clone())));
                }
                // Several meshes are realized, which leaves out those
                // without vertices (`gather_meshes_to_realize`); a single
                // one left is copied as it is.
                let mut realized = parts.iter().filter(|part| !part.positions.is_empty());
                match (realized.next(), realized.next()) {
                    (None, _) => Ok(Value::Geo(None)),
                    (Some(only), None) => Ok(Value::Geo(Some(only.clone()))),
                    _ => {
                        let refs: Vec<&Geo> = parts.iter().map(|p| &**p).collect();
                        done(Geo::join(&refs, &mut *self.remaining)?)
                    }
                }
            }
            "GeometryNodeFlipFaces" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let selection = self.field(frame, index, &["Selection"])?;
                if geo.face_count() == 0 {
                    return Ok(Value::Geo(Some(geo)));
                }
                let selected = if self.is_const(&selection) {
                    match self.constant(&selection)? {
                        Scalar::Bool(value) => vec![value; geo.face_count()],
                        _ => bail!("expected a boolean selection"),
                    }
                } else {
                    let data =
                        FieldEval::shared(&geo, Domain::Face, self.remaining, &mut self.normals)
                            .eval(&selection)?;
                    bools(&data)?.to_vec()
                };
                if !selected.iter().any(|&value| value) {
                    return Ok(Value::Geo(Some(geo)));
                }
                let ranges: Vec<std::ops::Range<usize>> = geo
                    .face_offsets
                    .windows(2)
                    .map(|pair| pair[0] as usize..pair[1] as usize)
                    .collect();
                let mut geo = self.copy(&geo)?;
                for (range, &flip) in ranges.iter().zip(&selected) {
                    if !flip {
                        continue;
                    }
                    let size = range.len();
                    for j in 0..size / 2 {
                        let a = range.start + j + 1;
                        let b = range.end - 1 - j;
                        geo.corner_verts.swap(a, b);
                        geo.corner_edges.swap(a - 1, b);
                    }
                }
                for attr in &mut geo.attrs {
                    if attr.domain != Domain::Corner || attr.storage == Storage::Single {
                        continue;
                    }
                    for (range, &flip) in ranges.iter().zip(&selected) {
                        if !flip {
                            continue;
                        }
                        let start = range.start + 1;
                        let count = range.len().saturating_sub(1);
                        match &mut attr.data {
                            Data::Bool(values) => values[start..start + count].reverse(),
                            Data::Int(values) => values[start..start + count].reverse(),
                            Data::Float(values) => values[start..start + count].reverse(),
                            Data::Vector(values) => values[start..start + count].reverse(),
                        }
                    }
                }
                geo.source = false;
                geo.check()?;
                done(geo)
            }
            "GeometryNodeMeshUVSphere" => {
                ensure!(named(out, "Mesh"), "unsupported sphere output");
                let segments = self.field(frame, index, &["Segments"])?;
                let rings = self.field(frame, index, &["Rings"])?;
                let radius = self.field(frame, index, &["Radius"])?;
                let Scalar::Int(segments) = self.constant(&segments)? else {
                    bail!("expected integer segments");
                };
                let Scalar::Int(rings) = self.constant(&rings)? else {
                    bail!("expected integer rings");
                };
                let Scalar::Float(radius) = self.constant(&radius)? else {
                    bail!("expected float radius");
                };
                ensure!(segments >= 3 && rings >= 2, "invalid sphere resolution");
                let segments = segments as usize;
                let rings = rings as usize;
                let count = segments
                    .checked_mul(rings)
                    .and_then(|v| v.checked_mul(2))
                    .context("sphere size")?;
                charge(self.remaining, count)?;
                done(mesh_nodes::uv_sphere(radius, segments, rings))
            }
            "GeometryNodeDistributePointsOnFaces" => {
                let method = node.custom1;
                ensure!(matches!(method, 0 | 1), "unsupported distribute method");
                if !is_geometry(out) {
                    if named(out, "Normal") {
                        return Ok(Value::Field(Rc::new(Field::Attribute(
                            anonymous("Normal"),
                            Kind::Vector,
                        ))));
                    }
                    bail!("unsupported distribute output");
                }
                let Some(mesh) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                super::gn_distribute::ensure_mesh(&mesh)?;
                let selection = self.field(frame, index, &["Selection"])?;
                let seed_field = self.field(frame, index, &["Seed"])?;
                let Scalar::Int(seed_raw) = self.constant(&seed_field)? else {
                    bail!("expected a constant seed");
                };
                let seed = seed_raw.wrapping_mul(5_383_843);
                let sample = if method == 0 {
                    let density_field = self.field(frame, index, &["Density"])?;
                    if self.is_const(&selection) && self.is_const(&density_field) {
                        let Scalar::Bool(_) = self.constant(&selection)? else {
                            bail!("expected a boolean selection");
                        };
                        let Scalar::Float(d) = self.constant(&density_field)? else {
                            bail!("expected a float density");
                        };
                        super::gn_distribute::sample_points(
                            &mesh,
                            None,
                            Some(d.max(0.0)),
                            seed,
                            None,
                        )?
                    } else {
                        let corners = mesh.domain_size(Domain::Corner);
                        let mut eval = FieldEval::shared(
                            &mesh,
                            Domain::Corner,
                            self.remaining,
                            &mut self.normals,
                        );
                        let sel = eval.bools(&selection)?;
                        let density = eval.eval(&density_field)?;
                        let density = floats(&density)?.to_vec();
                        drop(eval);
                        let mut factors = vec![0.0f32; corners];
                        for i in 0..corners {
                            if sel[i] {
                                factors[i] = density[i].max(0.0);
                            }
                        }
                        super::gn_distribute::sample_points(
                            &mesh,
                            Some(&factors),
                            None,
                            seed,
                            None,
                        )?
                    }
                } else {
                    let min_field = self.field(frame, index, &["Distance Min"])?;
                    let Scalar::Float(min_distance) = self.constant(&min_field)? else {
                        bail!("unsupported poisson distance");
                    };
                    let max_field = self.field(frame, index, &["Density Max"])?;
                    let Scalar::Float(density_max) = self.constant(&max_field)? else {
                        bail!("unsupported poisson density max");
                    };
                    if density_max <= 0.0 {
                        return Ok(Value::Geo(None));
                    }
                    let factor_field = self.field(frame, index, &["Density Factor"])?;
                    let corners = mesh.domain_size(Domain::Corner);
                    let mut eval =
                        FieldEval::shared(&mesh, Domain::Corner, self.remaining, &mut self.normals);
                    let sel = eval.bools(&selection)?;
                    let factors_data = eval.eval(&factor_field)?;
                    let factor_values = floats(&factors_data)?.to_vec();
                    drop(eval);
                    let mut factors = vec![0.0f32; corners];
                    for i in 0..corners {
                        if sel[i] {
                            factors[i] = factor_values[i].max(0.0);
                        }
                    }
                    super::gn_distribute::sample_points(
                        &mesh,
                        None,
                        Some(density_max),
                        seed,
                        Some((min_distance, &factors)),
                    )?
                };
                let Some(sample) = sample else {
                    return Ok(Value::Geo(None));
                };
                let normal_name = anonymous("Normal");
                let output =
                    super::gn_distribute::build_cloud(&mesh, &sample, seed, Some(&normal_name))?;
                done(output.geo)
            }
            "GeometryNodeInstanceOnPoints" => {
                ensure!(named(out, "Instances"), "unsupported instance output");
                let Some(points) = self.geo(frame, index, &["Points"])? else {
                    return Ok(Value::Geo(None));
                };
                ensure!(
                    points.instances.is_none(),
                    "unsupported instance on instances"
                );
                let selection_field = self.field(frame, index, &["Selection"])?;
                let pick_field = self.field(frame, index, &["Pick Instance"])?;
                let index_field =
                    self.field_or(frame, index, "Instance Index", Field::IdOrIndex)?;
                let rotation = match self.input(frame, index, find_input(node, &["Rotation"])?)? {
                    Value::Rotation(q) => q,
                    _ => bail!("unsupported instance rotation field"),
                };
                let scale_field = self.field(frame, index, &["Scale"])?;
                let count = points.domain_size(Domain::Point);
                let selection_const = if self.is_const(&selection_field) {
                    let Scalar::Bool(v) = self.constant(&selection_field)? else {
                        bail!("expected a boolean selection");
                    };
                    Some(vec![v; count])
                } else {
                    None
                };
                let pick_const = if self.is_const(&pick_field) {
                    let Scalar::Bool(v) = self.constant(&pick_field)? else {
                        bail!("expected a boolean pick field");
                    };
                    Some(vec![v; count])
                } else {
                    None
                };
                let mut eval =
                    FieldEval::shared(&points, Domain::Point, self.remaining, &mut self.normals);
                let selection = match selection_const {
                    Some(v) => v,
                    None => eval.bools(&selection_field)?,
                };
                let pick = match pick_const {
                    Some(v) => v,
                    None => eval.bools(&pick_field)?,
                };
                let indices = if pick.iter().any(|&v| v) {
                    let data = eval.eval(&convert(index_field, Kind::Int))?;
                    match &*data {
                        Data::Int(v) => v.clone(),
                        _ => bail!("expected integer instance index"),
                    }
                } else {
                    vec![0; count]
                };
                let scale_data = eval.eval(&convert(scale_field, Kind::Vector))?;
                let scale = vectors(&scale_data)?.to_vec();
                drop(eval);
                let instance = self.geo(frame, index, &["Instance"])?;
                let result = super::gn_instances::instance_on_points(
                    &points,
                    super::gn_instances::InstanceInput {
                        selection: &selection,
                        pick: &pick,
                        indices: &indices,
                        rotation,
                        scale: &scale,
                        instance,
                    },
                )?;
                if result
                    .instances
                    .as_ref()
                    .is_some_and(|instances| instances.handles.is_empty())
                {
                    return Ok(Value::Geo(None));
                }
                done(result)
            }
            "GeometryNodeRealizeInstances" => {
                ensure!(named(out, "Geometry"), "unsupported realize output");
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(instances) = geo.instances.as_ref() else {
                    return Ok(Value::Geo(Some(geo)));
                };
                let selection = self.field(frame, index, &["Selection"])?;
                let Scalar::Bool(selection) = self.constant(&selection)? else {
                    bail!("unsupported realize selection");
                };
                let realize_all = self.field(frame, index, &["Realize All"])?;
                let Scalar::Bool(realize_all) = self.constant(&realize_all)? else {
                    bail!("unsupported realize all field");
                };
                let depth = self.field(frame, index, &["Depth"])?;
                let Scalar::Int(depth) = self.constant(&depth)? else {
                    bail!("unsupported realize depth field");
                };
                let preserve = self.field(frame, index, &["Preserve Normals"])?;
                let Scalar::Bool(preserve) = self.constant(&preserve)? else {
                    bail!("unsupported preserve normals field");
                };
                ensure!(
                    selection && (realize_all || depth > 0),
                    "unsupported partial realization"
                );
                ensure!(!preserve, "unsupported preserve normals");
                let result = super::gn_instances::realize_instances(instances)?;
                if result.positions.is_empty() && result.attrs.is_empty() {
                    return Ok(Value::Geo(None));
                }
                done(result)
            }
            "GeometryNodeMergeByDistance" => {
                ensure!(named(out, "Geometry"), "unsupported merge output");
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                ensure!(geo.instances.is_none(), "unsupported merge input");
                let mode_socket = find_input(node, &["Mode"])?;
                ensure!(
                    tree.links_to
                        .get(&mode_socket.old)
                        .is_none_or(Vec::is_empty),
                    "linked merge mode"
                );
                let mode = match &mode_socket.default {
                    SocketValue::Menu(v) => *v,
                    _ => bail!("missing merge mode"),
                };
                ensure!(mode == 0, "unsupported merge mode");
                let distance_field = self.field(frame, index, &["Distance"])?;
                let Scalar::Float(distance) = self.constant(&distance_field)? else {
                    bail!("unsupported merge distance");
                };
                let selection_field = self.field(frame, index, &["Selection"])?;
                let count = geo.domain_size(Domain::Point);
                let selection = if self.is_const(&selection_field) {
                    let Scalar::Bool(v) = self.constant(&selection_field)? else {
                        bail!("expected a boolean selection");
                    };
                    vec![v; count]
                } else {
                    let mut eval =
                        FieldEval::shared(&geo, Domain::Point, self.remaining, &mut self.normals);
                    let result = eval.bools(&selection_field);
                    drop(eval);
                    result?
                };
                let Some(result) =
                    super::gn_merge::merge_by_distance_all(&geo, &selection, distance)?
                else {
                    return Ok(Value::Geo(Some(geo)));
                };
                done(result)
            }
            other => bail!("unsupported node {other}"),
        }
    }
}

fn geo_normals_are_point(geo: &Geo) -> bool {
    let sharp_faces = geo.attr("sharp_face").is_some_and(|attr| match &attr.data {
        Data::Bool(v) => v.iter().any(|&b| b),
        _ => true,
    });
    let sharp_edges = geo.attr("sharp_edge").is_some_and(|attr| match &attr.data {
        Data::Bool(v) => v.iter().any(|&b| b),
        _ => true,
    });
    !sharp_faces && !sharp_edges
}

fn geo_from_render(mesh: &super::RenderMesh, transform: Option<Mat4>) -> Result<Geo> {
    ensure!(!mesh.corner_normals, "unsupported corner normals target");
    let positions: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|p| match transform {
            Some(m) => m.transform_point3(glam::Vec3::from_array(*p)).to_array(),
            None => *p,
        })
        .collect();
    let mut corner_verts = Vec::with_capacity(mesh.indices.len() * 3);
    let mut corner_edges = Vec::with_capacity(mesh.indices.len() * 3);
    let mut edges: Vec<[i32; 2]> = Vec::new();
    let mut edge_map: HashMap<(i32, i32), i32> = HashMap::new();
    let mut face_offsets = Vec::with_capacity(mesh.indices.len() + 1);
    face_offsets.push(0);
    for tri in &mesh.indices {
        let tri = [tri[0] as i32, tri[1] as i32, tri[2] as i32];
        corner_verts.extend_from_slice(&tri);
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            let edge = match edge_map.get(&key) {
                Some(&edge) => edge,
                None => {
                    let edge = edges.len() as i32;
                    edges.push([key.0, key.1]);
                    edge_map.insert(key, edge);
                    edge
                }
            };
            corner_edges.push(edge);
        }
        face_offsets.push(corner_verts.len() as i32);
    }
    Ok(Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        ..Geo::default()
    })
}

/// How `try_capture_fields_on_geometry` leaves the attribute `name` it
/// writes. `constant` says the value does not depend on the geometry,
/// `full` that the selection is a constant true, `evaluated` how the value
/// field's result is stored.
fn captured(
    geo: &Geo,
    name: &str,
    domain: Domain,
    kind: Kind,
    constant: bool,
    full: bool,
    evaluated: Storage,
) -> Storage {
    if !full {
        // Written through the selection, or added as a filled array.
        return Storage::Array;
    }
    if constant {
        return Storage::Single;
    }
    if evaluated == Storage::Array {
        return Storage::Array;
    }
    // A value that turns out to be single is assigned as one value to an
    // attribute of this domain and type, and added as an array otherwise.
    // Where the attribute may be there or not, so may the single value.
    match geo.attr(name) {
        Some(attr) if attr.domain == domain && attr.data.kind() == kind => {
            if attr.storage == Storage::Unsure {
                Storage::Unsure
            } else {
                evaluated
            }
        }
        Some(_) => Storage::Array,
        None if geo.complete => Storage::Array,
        None => Storage::Unsure,
    }
}

fn select(selection: &[bool], new: &Data, old: &Data) -> Data {
    fn pick<T: Copy>(selection: &[bool], new: &[T], old: &[T]) -> Vec<T> {
        selection
            .iter()
            .enumerate()
            .map(|(i, &s)| if s { new[i] } else { old[i] })
            .collect()
    }
    match (new, old) {
        (Data::Bool(n), Data::Bool(o)) => Data::Bool(pick(selection, n, o)),
        (Data::Int(n), Data::Int(o)) => Data::Int(pick(selection, n, o)),
        (Data::Float(n), Data::Float(o)) => Data::Float(pick(selection, n, o)),
        (Data::Vector(n), Data::Vector(o)) => Data::Vector(pick(selection, n, o)),
        _ => unreachable!("same attribute kind"),
    }
}

pub(super) fn saved_frame(file: &Blend<'_>) -> Result<f32> {
    let scene = file
        .ids("GLOB")
        .next()
        .and_then(|value| value.follow("curscene"))
        .filter(|value| value.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
        .context("missing scene")?;
    Ok(scene.int("r.cfra") as i32 as f32 + scene.float("r.subframe"))
}

fn modifier_group(file: &Blend<'_>, modifier: u64) -> Option<u64> {
    let group = file.get(modifier)?.ptr("node_group");
    (group != 0).then_some(group)
}

/// The materials in a mesh data-block's own slots (`Mesh.mat`).
fn mesh_materials(file: &Blend<'_>, mesh: u64) -> Result<Vec<u64>> {
    let data = file
        .get(mesh)
        .filter(|value| value.ty() == "Mesh")
        .context("missing mesh data")?;
    let count = usize::try_from(data.int("totcol"))
        .ok()
        .context("material slot count")?;
    let mut materials: Vec<u64> = data.pointers("mat").collect();
    ensure!(materials.len() >= count, "truncated material slots");
    materials.truncate(count);
    Ok(materials)
}

/// The material each evaluated slot shows (`BKE_object_material_get_eval`):
/// the object's own when its slot is linked to the object and holds one,
/// the data's otherwise. `object` lists the object's slots as (linked to
/// the object, its material).
pub(super) fn slot_materials(data: &[u64], object: &[(bool, u64)]) -> Vec<u64> {
    (0..data.len().max(object.len()))
        .map(|slot| match object.get(slot) {
            Some(&(true, material)) if material != 0 => material,
            _ => data.get(slot).copied().unwrap_or(0),
        })
        .collect()
}

/// The geometry a Geometry Nodes modifier receives.
pub(super) enum Input<'m> {
    /// A stack mesh, and the object's stored mesh when the stack has
    /// changed its topology.
    Mesh(&'m BlendMesh, Option<&'m BlendMesh>),
    /// The result of the previous Geometry Nodes modifier, attributes included.
    Geo(Box<Geo>),
}

/// Evaluate the modifier's node group on `input`. `None` when the modifier
/// has no node group; an error when the graph is outside the ported set.
pub(super) fn evaluate<'a>(
    file: &Blend<'_>,
    modifier: u64,
    input: Input<'_>,
    remaining: &mut usize,
    context: Option<&NodesContext<'a>>,
    self_object: u64,
) -> Option<Result<Geo>> {
    let group = modifier_group(file, modifier)?;
    let run = || -> Result<Geo> {
        let input = match input {
            Input::Mesh(mesh, stored) => {
                let authored = stored.is_none();
                // The nodes see the mesh's own slots, not the object's.
                let materials = mesh_materials(file, mesh.old)?;
                // The stack mesh has material indices clamped to those
                // slots. The file's own are read for an unchanged mesh;
                // one an earlier modifier rebuilt from clamped indices is
                // declined when clamping changed any.
                if let Some(stored) = stored {
                    let (attrs, _) = file.generic_attributes(stored)?;
                    let last = materials.len().saturating_sub(1);
                    ensure!(
                        attrs.iter().all(|attr| match &attr.values {
                            AttributeValues::Int(values) if attr.name == "material_index" => values
                                .iter()
                                .all(|&index| usize::try_from(index).is_ok_and(|i| i <= last)),
                            _ => true,
                        }),
                        "unsupported input material slots"
                    );
                }
                ensure!(
                    mesh.material_indices
                        .iter()
                        .all(|&index| usize::try_from(index)
                            .is_ok_and(|index| index < materials.len().max(1))),
                    "unsupported input material slots"
                );
                let mut geo = Geo::from_mesh(file, mesh, &materials, authored)?;
                geo.source = true;
                geo
            }
            Input::Geo(geo) => *geo,
        };
        evaluate_group_in(file, None, group, input, remaining, context, self_object)
    };
    Some(run())
}

/// Evaluate node group `group` on `input`, charging the stack budget for
/// every node run, group frame and geometry, and for field buffers and
/// normals while they are kept.
#[allow(dead_code)]
pub(super) fn evaluate_group<'f>(
    file: &'f Blend<'_>,
    synthetic: Option<&'f Synthetic>,
    group: u64,
    input: Geo,
    remaining: &mut usize,
) -> Result<Geo> {
    evaluate_group_in(file, synthetic, group, input, remaining, None, 0)
}

pub(super) fn evaluate_group_in<'f, 'c>(
    file: &'f Blend<'_>,
    synthetic: Option<&'f Synthetic>,
    group: u64,
    input: Geo,
    remaining: &mut usize,
    context: Option<&'f NodesContext<'c>>,
    self_object: u64,
) -> Result<Geo> {
    charge(remaining, input.size())?;
    let mut interp = Interp {
        file,
        trees: HashMap::new(),
        frames: HashMap::new(),
        frame_count: 0,
        memo: HashMap::new(),
        visiting: HashSet::new(),
        input: Some(Rc::new(input)),
        remaining: &mut *remaining,
        normals: Normals::default(),
        heights: HashMap::new(),
        missing: Vec::new(),
        synthetic,
        context,
        self_object,
    };
    let tree = interp.tree(group)?;
    let output = tree.output.context("group without output")?;
    let node = &tree.nodes[output];
    // Further outputs would store attributes on the result.
    ensure!(
        node.flag & NODE_MUTED == 0
            && node
                .inputs
                .iter()
                .skip(1)
                .all(|s| s.idname == "NodeSocketVirtual"),
        "unsupported modifier outputs"
    );
    let socket = node
        .inputs
        .first()
        .filter(|s| is_geometry(s))
        .context("group output without geometry")?
        .clone();
    let root = Rc::new(Frame {
        id: 0,
        depth: 0,
        tree,
        parent: None,
    });
    let Value::Geo(geo) = interp.drive(|interp| interp.input(&root, output, &socket))? else {
        bail!("group output without geometry");
    };
    // Once the interpreter lets go, a result nothing else shares is taken
    // as it is; only a shared one is copied, and charged.
    drop(interp);
    drop(root);
    let mut geo = match geo.map(Rc::try_unwrap) {
        Some(Ok(geo)) => geo,
        Some(Err(shared)) => {
            charge(remaining, shared.size())?;
            (*shared).clone()
        }
        None => Geo::default(),
    };
    geo.attrs.retain(|attr| !attr.name.starts_with(".anon."));
    Ok(geo)
}

/// Lower an evaluated geometry to the stack mesh. Attributes of `source`
/// that the interpreter does not model survive only on its own elements.
pub(super) fn lower(
    file: &Blend<'_>,
    geo: &Geo,
    object: &Object,
    source: &BlendMesh,
) -> Result<BlendMesh> {
    let slots: Vec<u64> = object.material_slots.iter().map(|s| s.material).collect();
    // The object's own slots come first; `bind` appends the rest.
    let own = file
        .get(object.old)
        .and_then(|value| usize::try_from(value.int("totcol")).ok())
        .filter(|&count| count <= object.material_slots.len())
        .context("object material slots")?;
    let own: Vec<(bool, u64)> = object.material_slots[..own]
        .iter()
        .map(|slot| (slot.linked_to_object, slot.material))
        .collect();
    let mut mesh = geo.to_mesh(&slot_materials(&geo.materials, &own), &slots)?;
    mesh.old = source.old;
    mesh.name = source.name.clone();
    let missing_other = source
        .float2_attributes
        .iter()
        .any(|a| a.domain == ba_blend::mesh::MeshDomain::Other)
        || source
            .colors
            .iter()
            .any(|c| c.domain == ba_blend::mesh::MeshDomain::Other);
    if missing_other {
        ensure!(
            geo.source
                && mesh.positions.len() == source.positions.len()
                && mesh.corner_verts == source.corner_verts
                && mesh.face_offsets == source.face_offsets,
            "unsupported attribute propagation"
        );
        mesh.uvs = source.uvs.clone();
        mesh.uv_maps = source.uv_maps.clone();
        mesh.float2_attributes = source.float2_attributes.clone();
        mesh.colors = source.colors.clone();
    }
    Ok(mesh)
}

/// Materials that Set Material nodes of a supported graph can assign, for the
/// object's slot table. `None` when the graph has a node outside the ported
/// set.
pub(super) fn materials(file: &Blend<'_>, modifier: u64) -> Option<Vec<u64>> {
    let mut pending = vec![modifier_group(file, modifier)?];
    let mut seen = HashSet::new();
    let mut seen_objects = HashSet::new();
    let mut out = Vec::new();
    let push_mat = |out: &mut Vec<u64>, id: u64| {
        if !out.contains(&id) {
            out.push(id);
        }
    };
    while let Some(old) = pending.pop() {
        if !seen.insert(old) {
            continue;
        }
        let group = file.get(old).filter(|v| v.ty() == "bNodeTree")?;
        let tree = NodeTree::from_value(group);
        if tree.tree_type != 3 {
            return None;
        }
        for node in &tree.nodes {
            if !SUPPORTED.contains(&node.idname.as_str()) {
                return None;
            }
            match node.idname.as_str() {
                "GeometryNodeGroup" if node.id != 0 => pending.push(node.id),
                "GeometryNodeGroup"
                | "GeometryNodeSetMaterial"
                | "GeometryNodeObjectInfo"
                | "GeometryNodeSwitch"
                | "GeometryNodeIndexSwitch" => {}
                _ => continue,
            }
            for socket in &node.inputs {
                match socket.default {
                    SocketValue::Material(id) if id != 0 => push_mat(&mut out, id),
                    SocketValue::Object(obj_id) if obj_id != 0 && seen_objects.insert(obj_id) => {
                        if let Some(target) = file
                            .get(obj_id)
                            .filter(|v| v.ty() == "Object" && v.int("type") == 1)
                        {
                            push_mat(&mut out, 0);
                            for id in target.pointers("mat") {
                                if id != 0 {
                                    push_mat(&mut out, id);
                                }
                            }
                            if let Some(data) = target.follow("data") {
                                for id in data.pointers("mat") {
                                    if id != 0 {
                                        push_mat(&mut out, id);
                                    }
                                }
                            }
                            for m in target.list("modifiers") {
                                let ng = m.ptr("node_group");
                                if ng != 0 {
                                    pending.push(ng);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Some(out)
}
