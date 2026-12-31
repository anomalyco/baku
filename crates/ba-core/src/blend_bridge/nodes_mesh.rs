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
use super::gn_curves::{self, CurveType, EvalSpline, NormalMode};
use super::gn_mesh_ops::{self, CUSTOM_NORMAL_ATTR};
use super::gn_textures::{self, FloatCurve, VoronoiParams};
use super::gn_volume::{self, FloatGrid, VolumeGeo};
use super::gn_zones::{SceneTiming, SimItem, SimulationCache, zone_interior_nodes};
use crate::blend_bridge::ramp::PreparedRamp;
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use crate::blend_bridge::ramp;
use rayon::prelude::*;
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
    Color([f32; 4]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RaycastOut {
    IsHit,
    HitPosition,
    HitNormal,
    HitDistance,
    Attribute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AccumOut {
    Leading,
    Trailing,
    Total,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VoronoiOutKind {
    Distance,
    Color,
    Position,
    W,
    Radius,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SampleCurveOut {
    Value,
    Position,
    Tangent,
    Normal,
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
    /// Combine Color: `mode` 0 RGB, 1 HSV, 2 HSL; args are the three
    /// channels and alpha.
    CombineColor {
        mode: i64,
        args: [Rc<Field>; 4],
    },
    /// One channel (0..4) of Separate Color in `mode` 0 RGB, 1 HSV, 2 HSL.
    SeparateColor {
        mode: i64,
        channel: usize,
        color: Rc<Field>,
    },
    /// Align Euler to Vector: `axis` 0..3 is the local axis to align,
    /// `pivot` 0 is AUTO and 1..4 a fixed local pivot axis.
    AlignEuler {
        axis: usize,
        pivot: usize,
        rotation: Rc<Field>,
        factor: Rc<Field>,
        vector: Rc<Field>,
    },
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
    AttributeExists(String),
    NoiseColor {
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
    Voronoi {
        dimensions: usize,
        feature: i32,
        metric: i32,
        normalize: bool,
        out: VoronoiOutKind,
        vector: Rc<Field>,
        w: Rc<Field>,
        scale: Rc<Field>,
        detail: Rc<Field>,
        roughness: Rc<Field>,
        lacunarity: Rc<Field>,
        smoothness: Rc<Field>,
        exponent: Rc<Field>,
        randomness: Rc<Field>,
    },
    Wave {
        wave_type: i32,
        bands_dir: i32,
        rings_dir: i32,
        profile: i32,
        as_color: bool,
        vector: Rc<Field>,
        scale: Rc<Field>,
        distortion: Rc<Field>,
        detail: Rc<Field>,
        detail_scale: Rc<Field>,
        detail_roughness: Rc<Field>,
        phase: Rc<Field>,
    },
    FloatCurve {
        curve: Rc<FloatCurve>,
        factor: Rc<Field>,
        value: Rc<Field>,
    },
    ColorRamp {
        ramp: Rc<PreparedRamp>,
        fac: Rc<Field>,
        alpha_only: bool,
    },
    MixFloat {
        clamp_factor: bool,
        factor: Rc<Field>,
        a: Rc<Field>,
        b: Rc<Field>,
    },
    MixVectorNonUniform {
        clamp_factor: bool,
        factor: Rc<Field>,
        a: Rc<Field>,
        b: Rc<Field>,
    },
    MixColor {
        blend_type: i32,
        clamp_factor: bool,
        clamp_result: bool,
        factor: Rc<Field>,
        a: Rc<Field>,
        b: Rc<Field>,
    },
    MapRangeVec {
        interpolation: i32,
        clamp: bool,
        args: [Rc<Field>; 6],
    },
    VectorRotate {
        rot_type: i32,
        invert: bool,
        vector: Rc<Field>,
        center: Rc<Field>,
        axis: Rc<Field>,
        angle: Rc<Field>,
        rotation: Rc<Field>,
    },
    TransformVec {
        mat: Mat4,
        is_direction: bool,
        vector: Rc<Field>,
    },
    Raycast {
        tree: Option<Rc<SurfaceTree>>,
        attr_values: Option<Rc<Data>>,
        attr_kind: Kind,
        nearest: bool,
        out: RaycastOut,
        source: Rc<Field>,
        direction: Rc<Field>,
        length: Rc<Field>,
    },
    Accumulate {
        kind: Kind,
        domain: Domain,
        out: AccumOut,
        value: Rc<Field>,
        group_index: Rc<Field>,
    },
    AtIndex {
        domain: Domain,
        value: Rc<Field>,
        index: Rc<Field>,
    },
    OnDomain {
        domain: Domain,
        value: Rc<Field>,
    },
    // Curve & spline input fields
    SplineFactor,
    SplineLengthParam,
    SplineIndex,
    SplineTotalLength,
    SplinePointCount,
    CurveTangent,
    CurveRadius,
    CurveTilt,
    SplineCyclic,
    SplineResolution,
    EndpointSelection {
        start: Rc<Field>,
        end: Rc<Field>,
    },
    CurveOfPoint {
        point_index: Rc<Field>,
        index_in_curve: bool,
    },
    PointsOfCurve {
        curve_index: Rc<Field>,
        sort_index: Rc<Field>,
        total: bool,
    },
    SampleCurve {
        evals: Rc<Vec<EvalSpline>>,
        values: Option<Rc<Data>>,
        value_kind: Kind,
        by_length: bool,
        out: SampleCurveOut,
        param: Rc<Field>,
        curve_index: Rc<Field>,
    },
    // Mesh input fields
    ShadeSmooth,
    EdgeSmooth,
    EdgeAngle { signed: bool },
    FaceArea,
    MeshIsland { count_only: bool },
    MaterialIndex,
    // Grid sampling fields
    SampleGrid {
        grid: Option<Rc<FloatGrid>>,
        interp: i32,
        position: Rc<Field>,
    },
    SampleGridIndex {
        grid: Option<Rc<FloatGrid>>,
        x: Rc<Field>,
        y: Rc<Field>,
        z: Rc<Field>,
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
            Field::AlignEuler { .. } => Kind::Vector,
            Field::CombineColor { .. } => Kind::Color,
            Field::SeparateColor { .. } => Kind::Float,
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
            Field::Const(Scalar::Color(_))
            | Field::NoiseColor { .. }
            | Field::MixColor { .. } => Kind::Color,
            Field::Blur { kind, .. } => *kind,
            Field::AttributeExists(_)
            | Field::SplineCyclic
            | Field::EndpointSelection { .. }
            | Field::ShadeSmooth
            | Field::EdgeSmooth => Kind::Bool,
            Field::Voronoi { out, .. } => match out {
                VoronoiOutKind::Color => Kind::Color,
                VoronoiOutKind::Position => Kind::Vector,
                _ => Kind::Float,
            },
            Field::Wave { as_color, .. } => {
                if *as_color {
                    Kind::Color
                } else {
                    Kind::Float
                }
            }
            Field::FloatCurve { .. }
            | Field::MixFloat { .. }
            | Field::SplineFactor
            | Field::SplineLengthParam
            | Field::SplineTotalLength
            | Field::CurveRadius
            | Field::CurveTilt
            | Field::EdgeAngle { .. }
            | Field::FaceArea
            | Field::SampleGrid { .. }
            | Field::SampleGridIndex { .. } => Kind::Float,
            Field::ColorRamp { alpha_only, .. } => {
                if *alpha_only {
                    Kind::Float
                } else {
                    Kind::Color
                }
            }
            Field::MixVectorNonUniform { .. }
            | Field::MapRangeVec { .. }
            | Field::VectorRotate { .. }
            | Field::TransformVec { .. }
            | Field::CurveTangent => Kind::Vector,
            Field::Raycast { out, attr_kind, .. } => match out {
                RaycastOut::IsHit => Kind::Bool,
                RaycastOut::HitPosition | RaycastOut::HitNormal => Kind::Vector,
                RaycastOut::HitDistance => Kind::Float,
                RaycastOut::Attribute => *attr_kind,
            },
            Field::Accumulate { kind, .. } => *kind,
            Field::AtIndex { value, .. } | Field::OnDomain { value, .. } => value.kind(),
            Field::SplineIndex
            | Field::SplinePointCount
            | Field::SplineResolution
            | Field::CurveOfPoint { .. }
            | Field::PointsOfCurve { .. }
            | Field::MeshIsland { .. }
            | Field::MaterialIndex => Kind::Int,
            Field::SampleCurve {
                out, value_kind, ..
            } => match out {
                SampleCurveOut::Value => *value_kind,
                _ => Kind::Vector,
            },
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
            Field::CombineColor { args, .. } => args.iter().collect(),
            Field::SeparateColor { color, .. } => vec![color],
            Field::AlignEuler {
                rotation,
                factor,
                vector,
                ..
            } => vec![rotation, factor, vector],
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
            Field::AttributeExists(_)
            | Field::SplineFactor
            | Field::SplineLengthParam
            | Field::SplineIndex
            | Field::SplineTotalLength
            | Field::SplinePointCount
            | Field::CurveTangent
            | Field::CurveRadius
            | Field::CurveTilt
            | Field::SplineCyclic
            | Field::SplineResolution
            | Field::ShadeSmooth
            | Field::EdgeSmooth
            | Field::EdgeAngle { .. }
            | Field::FaceArea
            | Field::MeshIsland { .. }
            | Field::MaterialIndex => Vec::new(),
            Field::NoiseColor {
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
            Field::Voronoi {
                vector,
                w,
                scale,
                detail,
                roughness,
                lacunarity,
                smoothness,
                exponent,
                randomness,
                ..
            } => vec![
                vector, w, scale, detail, roughness, lacunarity, smoothness, exponent, randomness,
            ],
            Field::Wave {
                vector,
                scale,
                distortion,
                detail,
                detail_scale,
                detail_roughness,
                phase,
                ..
            } => vec![
                vector,
                scale,
                distortion,
                detail,
                detail_scale,
                detail_roughness,
                phase,
            ],
            Field::FloatCurve { factor, value, .. } => vec![factor, value],
            Field::ColorRamp { fac, .. } => vec![fac],
            Field::MixFloat { factor, a, b, .. }
            | Field::MixVectorNonUniform { factor, a, b, .. }
            | Field::MixColor { factor, a, b, .. } => vec![factor, a, b],
            Field::MapRangeVec { args, .. } => args.iter().collect(),
            Field::VectorRotate {
                vector,
                center,
                axis,
                angle,
                rotation,
                ..
            } => vec![vector, center, axis, angle, rotation],
            Field::TransformVec { vector, .. } => vec![vector],
            Field::Raycast {
                source,
                direction,
                length,
                ..
            } => vec![source, direction, length],
            Field::Accumulate {
                value, group_index, ..
            } => vec![value, group_index],
            Field::AtIndex { value, index, .. } => vec![value, index],
            Field::OnDomain { value, .. } => vec![value],
            Field::EndpointSelection { start, end } => vec![start, end],
            Field::CurveOfPoint { point_index, .. } => vec![point_index],
            Field::PointsOfCurve {
                curve_index,
                sort_index,
                ..
            } => vec![curve_index, sort_index],
            Field::SampleCurve {
                param, curve_index, ..
            } => vec![param, curve_index],
            Field::SampleGrid { position, .. } => vec![position],
            Field::SampleGridIndex { x, y, z, .. } => vec![x, y, z],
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

fn ints(data: &Data) -> Result<&[i32]> {
    match data {
        Data::Int(v) => Ok(v),
        _ => bail!("field type mismatch"),
    }
}

fn colors(data: &Data) -> Result<&[[f32; 4]]> {
    match data {
        Data::Color(v) => Ok(v),
        _ => bail!("field type mismatch"),
    }
}

fn cd_data_type_to_kind(code: i64) -> Result<Kind> {
    match code {
        10 => Ok(Kind::Float),
        11 | 45 => Ok(Kind::Int),
        48 | 49 => Ok(Kind::Vector),
        50 => Ok(Kind::Bool),
        47 | 17 | 24 => Ok(Kind::Color),
        _ => bail!("unsupported attribute type {code}"),
    }
}

fn attr_domain_from_i64(code: i64) -> Result<Domain> {
    match code {
        0 => Ok(Domain::Point),
        1 => Ok(Domain::Edge),
        2 => Ok(Domain::Face),
        3 => Ok(Domain::Corner),
        4 => Ok(Domain::Curve),
        5 => Ok(Domain::Instance),
        _ => bail!("unsupported attribute domain {code}"),
    }
}

fn set_geo_attr(geo: &mut Geo, name: &str, domain: Domain, data: Data, storage: Storage) {
    if (domain == Domain::Curve
        || (domain == Domain::Point && geo.positions.is_empty() && geo.curves.is_some()))
        && let Some(c) = &mut geo.curves
    {
        c.set_attr(name, domain, data, storage);
        return;
    }
    if domain == Domain::Instance
        && let Some(inst) = &mut geo.instances
    {
        if let Some(a) = inst.attrs.iter_mut().find(|a| a.name == name) {
            a.data = data;
            a.storage = storage;
        } else {
            inst.attrs.push(mesh_nodes::Attr {
                name: name.to_owned(),
                domain: Domain::Point,
                data,
                storage,
            });
        }
        return;
    }
    geo.set_attr(name, domain, data, storage);
}

fn lookup_geo_attr<'g>(geo: &'g Geo, domain: Domain, name: &str) -> Option<&'g mesh_nodes::Attr> {
    if domain == Domain::Instance
        && let Some(inst) = &geo.instances
        && let Some(a) = inst.attrs.iter().find(|a| a.name == name)
    {
        return Some(a);
    }
    if (domain == Domain::Curve || (geo.positions.is_empty() && geo.curves.is_some()))
        && let Some(c) = &geo.curves
        && let Some(a) = c.attr(name)
    {
        return Some(a);
    }
    geo.attr(name)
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
            Field::Const(Scalar::Color(v)) => Data::Color(vec![*v; count]),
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
                let data = if self.domain == Domain::Instance
                    && let Some(inst) = &geo.instances
                    && let Some(attr) = inst.attrs.iter().find(|a| a.name == *name)
                {
                    attr.data.clone()
                } else if let Some(attr) = lookup_geo_attr(geo, self.domain, name) {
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
            Field::CombineColor { mode, args } => {
                let c0 = self.eval(&args[0])?;
                let c1 = self.eval(&args[1])?;
                let c2 = self.eval(&args[2])?;
                let al = self.eval(&args[3])?;
                let (c0, c1, c2, al) = (floats(&c0)?, floats(&c1)?, floats(&c2)?, floats(&al)?);
                Data::Color(
                    (0..count)
                        .map(|i| {
                            let v = [c0[i], c1[i], c2[i]];
                            let [r, g, b] = match mode {
                                1 => ramp::hsv_to_rgb(v),
                                2 => ramp::hsl_to_rgb(v),
                                _ => v,
                            };
                            [r, g, b, al[i]]
                        })
                        .collect(),
                )
            }
            Field::SeparateColor {
                mode,
                channel,
                color,
            } => {
                let c = self.eval(color)?;
                let c = colors(&c)?;
                Data::Float(
                    c.iter()
                        .map(|c| {
                            if *channel == 3 {
                                return c[3];
                            }
                            let v = [c[0], c[1], c[2]];
                            let v = match mode {
                                1 => ramp::rgb_to_hsv(v),
                                2 => ramp::rgb_to_hsl(v),
                                _ => v,
                            };
                            v[*channel]
                        })
                        .collect(),
                )
            }
            Field::AlignEuler {
                axis,
                pivot,
                rotation,
                factor,
                vector,
            } => {
                let r = self.eval(rotation)?;
                let f = self.eval(factor)?;
                let v = self.eval(vector)?;
                let (r, f, v) = (vectors(&r)?, floats(&f)?, vectors(&v)?);
                Data::Vector(
                    (0..count)
                        .map(|i| align_euler_to_vector(r[i], f[i], v[i], *axis, *pivot))
                        .collect(),
                )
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
                    Kind::Color => bail!("unsupported random color"),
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
                    Kind::Color => {
                        let (a, b) = (colors(&a)?, colors(&b)?);
                        Data::Color(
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
                    Kind::Color => Data::Color(
                        (0..count)
                            .map(|i| {
                                let idx = indices[i];
                                usize::try_from(idx)
                                    .ok()
                                    .and_then(|idx| values.get(idx))
                                    .and_then(|v| match &**v {
                                        Data::Color(v) => Some(v[i]),
                                        _ => None,
                                    })
                                    .unwrap_or([0.0; 4])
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
            Field::AttributeExists(name) => {
                let exists = name == "position"
                    || lookup_geo_attr(geo, self.domain, name).is_some()
                    || geo.groups.contains(name);
                Data::Bool(vec![exists; count])
            }
            Field::NoiseColor {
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
                let vd = self.eval(vector)?;
                let wd = self.eval(w)?;
                let sd = self.eval(scale)?;
                let dd = self.eval(detail)?;
                let rd = self.eval(roughness)?;
                let ld = self.eval(lacunarity)?;
                let od = self.eval(offset)?;
                let gd = self.eval(gain)?;
                let td = self.eval(distortion)?;
                let (vs, ws, ss, ds, rs, ls, os, gs, ts) = (
                    vectors(&vd)?,
                    floats(&wd)?,
                    floats(&sd)?,
                    floats(&dd)?,
                    floats(&rd)?,
                    floats(&ld)?,
                    floats(&od)?,
                    floats(&gd)?,
                    floats(&td)?,
                );
                let eval_one = |i: usize| {
                    let s = ss[i];
                    let pos = match dimensions {
                        1 => [ws[i] * s, 0.0, 0.0, 0.0],
                        2 => [vs[i][0] * s, vs[i][1] * s, 0.0, 0.0],
                        3 => [vs[i][0] * s, vs[i][1] * s, vs[i][2] * s, 0.0],
                        _ => [vs[i][0] * s, vs[i][1] * s, vs[i][2] * s, ws[i] * s],
                    };
                    super::node_noise::fractal_distorted_color(
                        *dimensions,
                        pos,
                        ds[i].clamp(0.0, 15.0),
                        rs[i].max(0.0),
                        ls[i],
                        os[i],
                        gs[i],
                        ts[i],
                        *noise_type,
                        *normalize,
                    )
                };
                let out = if count >= 1024 {
                    (0..count).into_par_iter().map(eval_one).collect()
                } else {
                    (0..count).map(eval_one).collect()
                };
                Data::Color(out)
            }
            Field::Voronoi {
                dimensions,
                feature,
                metric,
                normalize,
                out,
                vector,
                w,
                scale,
                detail,
                roughness,
                lacunarity,
                smoothness,
                exponent,
                randomness,
            } => {
                let vd = self.eval(vector)?;
                let wd = self.eval(w)?;
                let sd = self.eval(scale)?;
                let dd = self.eval(detail)?;
                let rd = self.eval(roughness)?;
                let ld = self.eval(lacunarity)?;
                let smd = self.eval(smoothness)?;
                let ed = self.eval(exponent)?;
                let rnd = self.eval(randomness)?;
                let (vs, ws, ss, ds, rs, ls, sms, es, rns) = (
                    vectors(&vd)?,
                    floats(&wd)?,
                    floats(&sd)?,
                    floats(&dd)?,
                    floats(&rd)?,
                    floats(&ld)?,
                    floats(&smd)?,
                    floats(&ed)?,
                    floats(&rnd)?,
                );
                let run = |i: usize| {
                    let coord = if *dimensions == 1 {
                        [ws[i], 0.0, 0.0, 0.0]
                    } else {
                        [vs[i][0], vs[i][1], vs[i][2], ws[i]]
                    };
                    gn_textures::eval_voronoi(
                        coord,
                        ss[i],
                        ds[i],
                        rs[i],
                        ls[i],
                        VoronoiParams {
                            dim: *dimensions,
                            feature: *feature,
                            metric: *metric,
                            normalize: *normalize,
                            exponent: es[i],
                            smoothness: sms[i],
                            randomness: rns[i],
                        },
                    )
                };
                let res: Vec<_> = if count >= 512 {
                    (0..count).into_par_iter().map(run).collect()
                } else {
                    (0..count).map(run).collect()
                };
                match out {
                    VoronoiOutKind::Distance => {
                        Data::Float(res.into_iter().map(|r| r.distance).collect())
                    }
                    VoronoiOutKind::Color => {
                        Data::Color(res.into_iter().map(|r| r.color).collect())
                    }
                    VoronoiOutKind::Position => Data::Vector(
                        res.into_iter()
                            .map(|r| [r.position[0], r.position[1], r.position[2]])
                            .collect(),
                    ),
                    VoronoiOutKind::W => Data::Float(
                        res.into_iter()
                            .map(|r| {
                                if *dimensions == 1 {
                                    r.position[0]
                                } else {
                                    r.position[3]
                                }
                            })
                            .collect(),
                    ),
                    VoronoiOutKind::Radius => {
                        Data::Float(res.into_iter().map(|r| r.radius).collect())
                    }
                }
            }
            Field::Wave {
                wave_type,
                bands_dir,
                rings_dir,
                profile,
                as_color,
                vector,
                scale,
                distortion,
                detail,
                detail_scale,
                detail_roughness,
                phase,
            } => {
                let vd = self.eval(vector)?;
                let sd = self.eval(scale)?;
                let td = self.eval(distortion)?;
                let dd = self.eval(detail)?;
                let dsd = self.eval(detail_scale)?;
                let drd = self.eval(detail_roughness)?;
                let pd = self.eval(phase)?;
                let (vs, ss, ts, ds, dss, drs, ps) = (
                    vectors(&vd)?,
                    floats(&sd)?,
                    floats(&td)?,
                    floats(&dd)?,
                    floats(&dsd)?,
                    floats(&drd)?,
                    floats(&pd)?,
                );
                let run = |i: usize| {
                    gn_textures::eval_wave(
                        vs[i],
                        ss[i],
                        ts[i],
                        ds[i],
                        dss[i],
                        drs[i],
                        ps[i],
                        *wave_type,
                        *bands_dir,
                        *rings_dir,
                        *profile,
                    )
                };
                let vals: Vec<f32> = if count >= 1024 {
                    (0..count).into_par_iter().map(run).collect()
                } else {
                    (0..count).map(run).collect()
                };
                if *as_color {
                    Data::Color(vals.into_iter().map(|v| [v, v, v, 1.0]).collect())
                } else {
                    Data::Float(vals)
                }
            }
            Field::FloatCurve {
                curve,
                factor,
                value,
            } => {
                let fd = self.eval(factor)?;
                let vd = self.eval(value)?;
                let (fs, vs) = (floats(&fd)?, floats(&vd)?);
                Data::Float(
                    (0..count)
                        .map(|i| {
                            let y = curve.eval(vs[i]);
                            let f = fs[i];
                            vs[i] * (1.0 - f) + y * f
                        })
                        .collect(),
                )
            }
            Field::ColorRamp {
                ramp,
                fac,
                alpha_only,
            } => {
                let fd = self.eval(fac)?;
                let fs = floats(&fd)?;
                if *alpha_only {
                    Data::Float(fs.iter().map(|&x| ramp.eval(x)[3]).collect())
                } else {
                    Data::Color(fs.iter().map(|&x| ramp.eval(x)).collect())
                }
            }
            Field::MixFloat {
                clamp_factor,
                factor,
                a,
                b,
            } => {
                let fd = self.eval(factor)?;
                let ad = self.eval(a)?;
                let bd = self.eval(b)?;
                let (fs, as_, bs) = (floats(&fd)?, floats(&ad)?, floats(&bd)?);
                Data::Float(
                    (0..count)
                        .map(|i| {
                            let f = if *clamp_factor {
                                fs[i].clamp(0.0, 1.0)
                            } else {
                                fs[i]
                            };
                            as_[i] * (1.0 - f) + bs[i] * f
                        })
                        .collect(),
                )
            }
            Field::MixVectorNonUniform {
                clamp_factor,
                factor,
                a,
                b,
            } => {
                let fd = self.eval(factor)?;
                let ad = self.eval(a)?;
                let bd = self.eval(b)?;
                let (fs, as_, bs) = (vectors(&fd)?, vectors(&ad)?, vectors(&bd)?);
                Data::Vector(
                    (0..count)
                        .map(|i| {
                            std::array::from_fn(|k| {
                                let f = if *clamp_factor {
                                    fs[i][k].clamp(0.0, 1.0)
                                } else {
                                    fs[i][k]
                                };
                                as_[i][k] * (1.0 - f) + bs[i][k] * f
                            })
                        })
                        .collect(),
                )
            }
            Field::MixColor {
                blend_type,
                clamp_factor,
                clamp_result,
                factor,
                a,
                b,
            } => {
                let fd = self.eval(factor)?;
                let ad = self.eval(a)?;
                let bd = self.eval(b)?;
                let (fs, as_, bs) = (floats(&fd)?, colors(&ad)?, colors(&bd)?);
                Data::Color(
                    (0..count)
                        .map(|i| {
                            gn_textures::mix_color(
                                *blend_type,
                                fs[i],
                                as_[i],
                                bs[i],
                                *clamp_factor,
                                *clamp_result,
                            )
                        })
                        .collect(),
                )
            }
            Field::MapRangeVec {
                interpolation,
                clamp,
                args,
            } => {
                let mut cols = Vec::with_capacity(6);
                for a in args {
                    cols.push(self.eval(a)?);
                }
                let mut sl = Vec::with_capacity(6);
                for c in &cols {
                    sl.push(vectors(c)?);
                }
                Data::Vector(
                    (0..count)
                        .map(|i| {
                            std::array::from_fn(|k| {
                                map_range(
                                    *interpolation,
                                    *clamp,
                                    [0, 1, 2, 3, 4, 5].map(|m| sl[m][i][k]),
                                )
                            })
                        })
                        .collect(),
                )
            }
            Field::VectorRotate {
                rot_type,
                invert,
                vector,
                center,
                axis,
                angle,
                rotation,
            } => {
                let vd = self.eval(vector)?;
                let cd = self.eval(center)?;
                let axd = self.eval(axis)?;
                let and = self.eval(angle)?;
                let rd = self.eval(rotation)?;
                let (vs, cs, axs, ans, rs) = (
                    vectors(&vd)?,
                    vectors(&cd)?,
                    vectors(&axd)?,
                    floats(&and)?,
                    vectors(&rd)?,
                );
                Data::Vector(
                    (0..count)
                        .map(|i| {
                            let v = Vec3::from_array(vs[i]) - Vec3::from_array(cs[i]);
                            let ang = if *invert { -ans[i] } else { ans[i] };
                            let q = match *rot_type {
                                1 => Quat::from_rotation_x(ang),
                                2 => Quat::from_rotation_y(ang),
                                3 => Quat::from_rotation_z(ang),
                                4 => {
                                    let q = Quat::from_euler(
                                        EulerRot::XYZ,
                                        rs[i][0],
                                        rs[i][1],
                                        rs[i][2],
                                    );
                                    if *invert { q.inverse() } else { q }
                                }
                                _ => {
                                    let ax = Vec3::from_array(axs[i]);
                                    if ax.length_squared() > 1e-12 {
                                        Quat::from_axis_angle(ax.normalize(), ang)
                                    } else {
                                        Quat::IDENTITY
                                    }
                                }
                            };
                            (Vec3::from_array(cs[i]) + q * v).to_array()
                        })
                        .collect(),
                )
            }
            Field::TransformVec {
                mat,
                is_direction,
                vector,
            } => {
                let vd = self.eval(vector)?;
                let vs = vectors(&vd)?;
                Data::Vector(
                    vs.iter()
                        .map(|&v| {
                            let p = Vec3::from_array(v);
                            if *is_direction {
                                mat.transform_vector3(p).to_array()
                            } else {
                                mat.transform_point3(p).to_array()
                            }
                        })
                        .collect(),
                )
            }
            Field::Raycast {
                tree,
                attr_values,
                attr_kind,
                nearest,
                out,
                source,
                direction,
                length,
            } => {
                let sd = self.eval(source)?;
                let dd = self.eval(direction)?;
                let ld = self.eval(length)?;
                let (ss, ds, ls) = (vectors(&sd)?, vectors(&dd)?, floats(&ld)?);
                let hits: Vec<Option<mesh_nodes::RayHit>> = match tree {
                    Some(t) => {
                        let t_ref: &SurfaceTree = t;
                        if count >= 512 {
                            (0..count)
                                .into_par_iter()
                                .map(|i| t_ref.raycast(ss[i], ds[i], ls[i]))
                                .collect()
                        } else {
                            (0..count)
                                .map(|i| t_ref.raycast(ss[i], ds[i], ls[i]))
                                .collect()
                        }
                    }
                    None => vec![None; count],
                };
                match out {
                    RaycastOut::IsHit => Data::Bool(hits.iter().map(Option::is_some).collect()),
                    RaycastOut::HitPosition => Data::Vector(
                        hits.iter()
                            .map(|h| h.map_or([0.0; 3], |h| h.position))
                            .collect(),
                    ),
                    RaycastOut::HitNormal => Data::Vector(
                        hits.iter()
                            .map(|h| h.map_or([0.0; 3], |h| h.normal))
                            .collect(),
                    ),
                    RaycastOut::HitDistance => Data::Float(
                        hits.iter()
                            .map(|h| h.map_or(0.0, |h| h.distance))
                            .collect(),
                    ),
                    RaycastOut::Attribute => match (tree, attr_values) {
                        (Some(t), Some(vals)) => {
                            let pick_bary = |b: [f32; 3]| -> [f32; 3] {
                                if !*nearest {
                                    return b;
                                }
                                if b[0] >= b[1] && b[0] >= b[2] {
                                    [1.0, 0.0, 0.0]
                                } else if b[1] >= b[2] {
                                    [0.0, 1.0, 0.0]
                                } else {
                                    [0.0, 0.0, 1.0]
                                }
                            };
                            match &**vals {
                                Data::Float(v) => Data::Float(
                                    hits.iter()
                                        .map(|h| {
                                            h.map_or(0.0, |h| {
                                                let tr = t.triangle(h.tri);
                                                let b = pick_bary(h.bary);
                                                b[0] * v[tr[0] as usize]
                                                    + b[1] * v[tr[1] as usize]
                                                    + b[2] * v[tr[2] as usize]
                                            })
                                        })
                                        .collect(),
                                ),
                                Data::Vector(v) => Data::Vector(
                                    hits.iter()
                                        .map(|h| {
                                            h.map_or([0.0; 3], |h| {
                                                let tr = t.triangle(h.tri);
                                                let b = pick_bary(h.bary);
                                                std::array::from_fn(|k| {
                                                    b[0] * v[tr[0] as usize][k]
                                                        + b[1] * v[tr[1] as usize][k]
                                                        + b[2] * v[tr[2] as usize][k]
                                                })
                                            })
                                        })
                                        .collect(),
                                ),
                                Data::Color(v) => Data::Color(
                                    hits.iter()
                                        .map(|h| {
                                            h.map_or([0.0; 4], |h| {
                                                let tr = t.triangle(h.tri);
                                                let b = pick_bary(h.bary);
                                                std::array::from_fn(|k| {
                                                    b[0] * v[tr[0] as usize][k]
                                                        + b[1] * v[tr[1] as usize][k]
                                                        + b[2] * v[tr[2] as usize][k]
                                                })
                                            })
                                        })
                                        .collect(),
                                ),
                                Data::Int(v) => Data::Int(
                                    hits.iter()
                                        .map(|h| {
                                            h.map_or(0, |h| {
                                                let tr = t.triangle(h.tri);
                                                let b = pick_bary(h.bary);
                                                (b[0] * v[tr[0] as usize] as f32
                                                    + b[1] * v[tr[1] as usize] as f32
                                                    + b[2] * v[tr[2] as usize] as f32)
                                                    .round()
                                                    as i32
                                            })
                                        })
                                        .collect(),
                                ),
                                Data::Bool(v) => Data::Bool(
                                    hits.iter()
                                        .map(|h| {
                                            h.is_some_and(|h| {
                                                let tr = t.triangle(h.tri);
                                                let b = pick_bary(h.bary);
                                                let s = b[0] * f32::from(u8::from(v[tr[0] as usize]))
                                                    + b[1] * f32::from(u8::from(v[tr[1] as usize]))
                                                    + b[2] * f32::from(u8::from(v[tr[2] as usize]));
                                                s >= 0.5
                                            })
                                        })
                                        .collect(),
                                ),
                            }
                        }
                        _ => Data::zeros(*attr_kind, count),
                    },
                }
            }
            Field::Accumulate {
                kind,
                domain,
                out,
                value,
                group_index,
            } => {
                let n = geo.domain_size(*domain);
                let val_data = evaluate_field(geo, *domain, value, self.budget)?;
                let grp_data = evaluate_field(geo, *domain, group_index, self.budget)?;
                let grps = ints(&grp_data)?;
                let res = match kind {
                    Kind::Float => {
                        let vs = floats(&val_data)?;
                        let mut acc: HashMap<i32, f32> = HashMap::new();
                        let mut lead = vec![0.0f32; n];
                        let mut trail = vec![0.0f32; n];
                        for i in 0..n {
                            let e = acc.entry(grps[i]).or_insert(0.0);
                            trail[i] = *e;
                            *e += vs[i];
                            lead[i] = *e;
                        }
                        Data::Float(match out {
                            AccumOut::Leading => lead,
                            AccumOut::Trailing => trail,
                            AccumOut::Total => (0..n).map(|i| acc[&grps[i]]).collect(),
                        })
                    }
                    Kind::Int => {
                        let vs = ints(&val_data)?;
                        let mut acc: HashMap<i32, i32> = HashMap::new();
                        let mut lead = vec![0i32; n];
                        let mut trail = vec![0i32; n];
                        for i in 0..n {
                            let e = acc.entry(grps[i]).or_insert(0);
                            trail[i] = *e;
                            *e = e.wrapping_add(vs[i]);
                            lead[i] = *e;
                        }
                        Data::Int(match out {
                            AccumOut::Leading => lead,
                            AccumOut::Trailing => trail,
                            AccumOut::Total => (0..n).map(|i| acc[&grps[i]]).collect(),
                        })
                    }
                    Kind::Vector => {
                        let vs = vectors(&val_data)?;
                        let mut acc: HashMap<i32, [f32; 3]> = HashMap::new();
                        let mut lead = vec![[0.0f32; 3]; n];
                        let mut trail = vec![[0.0f32; 3]; n];
                        for i in 0..n {
                            let e = acc.entry(grps[i]).or_insert([0.0; 3]);
                            trail[i] = *e;
                            *e = mesh_nodes::add(*e, vs[i]);
                            lead[i] = *e;
                        }
                        Data::Vector(match out {
                            AccumOut::Leading => lead,
                            AccumOut::Trailing => trail,
                            AccumOut::Total => (0..n).map(|i| acc[&grps[i]]).collect(),
                        })
                    }
                    _ => bail!("unsupported accumulate field type"),
                };
                if *domain == self.domain {
                    res
                } else {
                    geo.adapt(&res, *domain, self.domain)?
                }
            }
            Field::AtIndex {
                domain,
                value,
                index,
            } => {
                let vals = evaluate_field(geo, *domain, value, self.budget)?;
                let idx_data = self.eval(index)?;
                let idxs = ints(&idx_data)?;
                let len = vals.len();
                let src: Vec<Option<usize>> = idxs
                    .iter()
                    .map(|&i| usize::try_from(i).ok().filter(|&u| u < len))
                    .collect();
                let mut out = Data::zeros(vals.kind(), count);
                out.fill_from(&vals, &src);
                out
            }
            Field::OnDomain { domain, value } => {
                let vals = evaluate_field(geo, *domain, value, self.budget)?;
                if *domain == self.domain {
                    (*vals).clone()
                } else {
                    geo.adapt(&vals, *domain, self.domain)?
                }
            }
            Field::SplineFactor | Field::SplineLengthParam | Field::SplineIndex => {
                if let Some(c) = &geo.curves {
                    let (fac, len, idx) = c.spline_parameters();
                    let raw = match field {
                        Field::SplineFactor => Data::Float(fac),
                        Field::SplineLengthParam => Data::Float(len),
                        _ => Data::Int(idx),
                    };
                    if self.domain == Domain::Point {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Point, self.domain)?
                    }
                } else {
                    Data::zeros(field.kind(), count)
                }
            }
            Field::SplineTotalLength | Field::SplinePointCount => {
                if let Some(c) = &geo.curves {
                    let (len, cnt) = c.spline_lengths();
                    let raw = if matches!(field, Field::SplineTotalLength) {
                        Data::Float(len)
                    } else {
                        Data::Int(cnt)
                    };
                    if self.domain == Domain::Curve {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Curve, self.domain)?
                    }
                } else {
                    Data::zeros(field.kind(), count)
                }
            }
            Field::CurveTangent => {
                if let Some(c) = &geo.curves {
                    let raw = Data::Vector(c.point_tangents());
                    if self.domain == Domain::Point {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Point, self.domain)?
                    }
                } else {
                    Data::Vector(vec![[0.0, 0.0, 1.0]; count])
                }
            }
            Field::CurveRadius => {
                if let Some(c) = &geo.curves
                    && (geo.positions.is_empty() || self.domain == Domain::Curve)
                {
                    let raw = Data::Float(c.radii.clone());
                    if self.domain == Domain::Point {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Point, self.domain)?
                    }
                } else if let Some(a) = geo.attr("radius") {
                    geo.read_attr(a, self.domain)?.0.convert(Kind::Float)
                } else {
                    Data::Float(vec![0.0; count])
                }
            }
            Field::CurveTilt => {
                if let Some(c) = &geo.curves {
                    let raw = Data::Float(c.tilts.clone());
                    if self.domain == Domain::Point {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Point, self.domain)?
                    }
                } else {
                    Data::Float(vec![0.0; count])
                }
            }
            Field::SplineCyclic => {
                if let Some(c) = &geo.curves {
                    let raw = Data::Bool(c.cyclic.clone());
                    if self.domain == Domain::Curve {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Curve, self.domain)?
                    }
                } else {
                    Data::Bool(vec![false; count])
                }
            }
            Field::SplineResolution => {
                if let Some(c) = &geo.curves {
                    let raw = Data::Int(c.resolution.clone());
                    if self.domain == Domain::Curve {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Curve, self.domain)?
                    }
                } else {
                    Data::Int(vec![12; count])
                }
            }
            Field::EndpointSelection { start, end } => {
                if let Some(c) = &geo.curves {
                    let sd = evaluate_field(geo, Domain::Point, start, self.budget)?;
                    let ed = evaluate_field(geo, Domain::Point, end, self.budget)?;
                    let raw = Data::Bool(c.endpoint_selection(ints(&sd)?, ints(&ed)?));
                    if self.domain == Domain::Point {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Point, self.domain)?
                    }
                } else {
                    Data::Bool(vec![false; count])
                }
            }
            Field::CurveOfPoint {
                point_index,
                index_in_curve,
            } => {
                if let Some(c) = &geo.curves {
                    let map = c.point_to_curve_map();
                    let pd = self.eval(point_index)?;
                    let ps = ints(&pd)?;
                    Data::Int(
                        ps.iter()
                            .map(|&pi| {
                                usize::try_from(pi)
                                    .ok()
                                    .and_then(|u| map.get(u))
                                    .map_or(0, |&(ci, li)| {
                                        if *index_in_curve { li as i32 } else { ci as i32 }
                                    })
                            })
                            .collect(),
                    )
                } else {
                    Data::Int(vec![0; count])
                }
            }
            Field::PointsOfCurve {
                curve_index,
                sort_index,
                total,
            } => {
                if let Some(c) = &geo.curves {
                    let cd = self.eval(curve_index)?;
                    let sd = self.eval(sort_index)?;
                    let (cs, ss) = (ints(&cd)?, ints(&sd)?);
                    let nc = c.curve_count();
                    Data::Int(
                        (0..count)
                            .map(|i| {
                                let Some(ci) = usize::try_from(cs[i]).ok().filter(|&u| u < nc)
                                else {
                                    return 0;
                                };
                                let r = c.range(ci);
                                if *total {
                                    r.len() as i32
                                } else if r.is_empty() {
                                    0
                                } else {
                                    let si = ss[i].rem_euclid(r.len() as i32) as usize;
                                    (r.start + si) as i32
                                }
                            })
                            .collect(),
                    )
                } else {
                    Data::Int(vec![0; count])
                }
            }
            Field::SampleCurve {
                evals,
                values,
                value_kind,
                by_length,
                out,
                param,
                curve_index,
            } => {
                let pd = self.eval(param)?;
                let cd = self.eval(curve_index)?;
                let (ps, cs) = (floats(&pd)?, ints(&cd)?);
                if evals.is_empty() {
                    Data::zeros(field.kind(), count)
                } else {
                    let samples: Vec<_> = (0..count)
                        .map(|i| {
                            let ci = usize::try_from(cs[i]).unwrap_or(0).min(evals.len() - 1);
                            let sp = &evals[ci];
                            let s = if *by_length {
                                ps[i]
                            } else {
                                ps[i].clamp(0.0, 1.0) * sp.total_length
                            };
                            gn_curves::sample_eval_at_length(sp, s)
                        })
                        .collect();
                    match out {
                        SampleCurveOut::Position => {
                            Data::Vector(samples.iter().map(|s| s.0.to_array()).collect())
                        }
                        SampleCurveOut::Tangent => {
                            Data::Vector(samples.iter().map(|s| s.3.to_array()).collect())
                        }
                        SampleCurveOut::Normal => {
                            Data::Vector(samples.iter().map(|s| s.4.to_array()).collect())
                        }
                        SampleCurveOut::Value => {
                            if let Some(vals) = values {
                                let src: Vec<Option<usize>> =
                                    samples.iter().map(|s| Some(s.6.0)).collect();
                                let mut d = Data::zeros(vals.kind(), count);
                                d.fill_from(vals, &src);
                                d
                            } else {
                                Data::zeros(*value_kind, count)
                            }
                        }
                    }
                }
            }
            Field::ShadeSmooth => {
                let raw = match geo.attr("sharp_face") {
                    Some(a) if a.domain == Domain::Face => match &a.data {
                        Data::Bool(v) => Data::Bool(v.iter().map(|&b| !b).collect()),
                        _ => Data::Bool(vec![true; geo.face_count()]),
                    },
                    _ => Data::Bool(vec![true; geo.face_count()]),
                };
                if self.domain == Domain::Face {
                    raw
                } else {
                    geo.adapt(&raw, Domain::Face, self.domain)?
                }
            }
            Field::EdgeSmooth => {
                let raw = match geo.attr("sharp_edge") {
                    Some(a) if a.domain == Domain::Edge => match &a.data {
                        Data::Bool(v) => Data::Bool(v.iter().map(|&b| !b).collect()),
                        _ => Data::Bool(vec![true; geo.edges.len()]),
                    },
                    _ => Data::Bool(vec![true; geo.edges.len()]),
                };
                if self.domain == Domain::Edge {
                    raw
                } else {
                    geo.adapt(&raw, Domain::Edge, self.domain)?
                }
            }
            Field::EdgeAngle { signed } => {
                let (u, s) = gn_mesh_ops::mesh_edge_angles(geo);
                let raw = Data::Float(if *signed { s } else { u });
                if self.domain == Domain::Edge {
                    raw
                } else {
                    geo.adapt(&raw, Domain::Edge, self.domain)?
                }
            }
            Field::FaceArea => {
                let raw = Data::Float(gn_mesh_ops::mesh_face_areas(geo));
                if self.domain == Domain::Face {
                    raw
                } else {
                    geo.adapt(&raw, Domain::Face, self.domain)?
                }
            }
            Field::MeshIsland { count_only } => {
                let (idx, total) = gn_mesh_ops::mesh_islands(geo);
                if *count_only {
                    Data::Int(vec![total; count])
                } else {
                    let raw = Data::Int(idx);
                    if self.domain == Domain::Point {
                        raw
                    } else {
                        geo.adapt(&raw, Domain::Point, self.domain)?
                    }
                }
            }
            Field::MaterialIndex => {
                let raw = match geo.attr("material_index") {
                    Some(a) if a.domain == Domain::Face => a.data.convert(Kind::Int),
                    _ => Data::Int(vec![0; geo.face_count()]),
                };
                if self.domain == Domain::Face {
                    raw
                } else {
                    geo.adapt(&raw, Domain::Face, self.domain)?
                }
            }
            Field::SampleGrid {
                grid,
                interp,
                position,
            } => {
                let pd = self.eval(position)?;
                let ps = vectors(&pd)?;
                match grid {
                    Some(g) => {
                        let inv = g.transform.inverse();
                        let g_ref: &FloatGrid = g;
                        let out = if count >= 1024 {
                            ps.par_iter()
                                .map(|&p| g_ref.sample_world(&inv, p, *interp))
                                .collect()
                        } else {
                            ps.iter()
                                .map(|&p| g_ref.sample_world(&inv, p, *interp))
                                .collect()
                        };
                        Data::Float(out)
                    }
                    None => Data::Float(vec![0.0; count]),
                }
            }
            Field::SampleGridIndex { grid, x, y, z } => {
                let xd = self.eval(x)?;
                let yd = self.eval(y)?;
                let zd = self.eval(z)?;
                let (xs, ys, zs) = (ints(&xd)?, ints(&yd)?, ints(&zd)?);
                match grid {
                    Some(g) => Data::Float(
                        (0..count).map(|i| g.get_ijk(xs[i], ys[i], zs[i])).collect(),
                    ),
                    None => Data::Float(vec![0.0; count]),
                }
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
    Ok(geo.normals_on(domain))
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
    Matrix(Mat4),
    Menu(i32),
    Grid(Option<Rc<FloatGrid>>),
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
    pub(super) sim_cache: RefCell<SimulationCache>,
    pub(super) timing_override: RefCell<Option<SceneTiming>>,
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
            sim_cache: Default::default(),
            timing_override: Default::default(),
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

struct ZoneScope {
    input_node: usize,
    inside: Rc<HashSet<usize>>,
    outer: Rc<Frame>,
    bindings: HashMap<u64, Value>,
}

struct Frame {
    id: usize,
    /// Group nodes between the modifier's tree and this one.
    depth: usize,
    tree: Rc<Tree>,
    parent: Option<(Rc<Frame>, usize)>,
    zone: Option<Rc<ZoneScope>>,
}

fn socket_kind(socket: &Socket) -> Option<Kind> {
    match socket.type_code {
        0 => Some(Kind::Float),
        1 => Some(Kind::Vector),
        2 => Some(Kind::Color),
        4 => Some(Kind::Bool),
        6 => Some(Kind::Int),
        _ => None,
    }
}

fn is_geometry(socket: &Socket) -> bool {
    socket.type_code == 10 || socket.idname == "NodeSocketGeometry"
}

/// Blender `eul_to_mat3` (XYZ order), as columns.
fn eul_to_mat3(e: [f32; 3]) -> Mat3 {
    let (ci, cj, ch) = (f64::from(e[0]).cos(), f64::from(e[1]).cos(), f64::from(e[2]).cos());
    let (si, sj, sh) = (f64::from(e[0]).sin(), f64::from(e[1]).sin(), f64::from(e[2]).sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    Mat3::from_cols_array_2d(&[
        [(cj * ch) as f32, (cj * sh) as f32, (-sj) as f32],
        [(sj * sc - cs) as f32, (sj * ss + cc) as f32, (cj * si) as f32],
        [(sj * cc + ss) as f32, (sj * cs - sc) as f32, (cj * ci) as f32],
    ])
}

/// Blender `mat3_to_eul` (XYZ order): normalise, then keep the smaller of the
/// two Euler solutions.
fn mat3_to_eul(m: Mat3) -> [f32; 3] {
    let m = Mat3::from_cols(
        m.x_axis.normalize_or_zero(),
        m.y_axis.normalize_or_zero(),
        m.z_axis.normalize_or_zero(),
    )
    .to_cols_array_2d();
    let cy = m[0][0].hypot(m[0][1]);
    let (e1, e2) = if cy > 16.0 * f32::EPSILON {
        (
            [m[1][2].atan2(m[2][2]), (-m[0][2]).atan2(cy), m[0][1].atan2(m[0][0])],
            [(-m[1][2]).atan2(-m[2][2]), (-m[0][2]).atan2(-cy), (-m[0][1]).atan2(-m[0][0])],
        )
    } else {
        let e = [(-m[2][1]).atan2(m[1][1]), (-m[0][2]).atan2(cy), 0.0];
        (e, e)
    };
    let sum = |e: [f32; 3]| e[0].abs() + e[1].abs() + e[2].abs();
    if sum(e1) > sum(e2) { e2 } else { e1 }
}

/// Blender `angle_normalized_v3v3`.
fn angle_normalized(a: Vec3, b: Vec3) -> f32 {
    let asin = |x: f32| x.clamp(-1.0, 1.0).asin();
    if a.dot(b) >= 0.0 {
        2.0 * asin((a - b).length() / 2.0)
    } else {
        std::f32::consts::PI - 2.0 * asin((a + b).length() / 2.0)
    }
}

/// `FunctionNodeAlignEulerToVector` for one element (Blender
/// `node_fn_align_euler_to_vector.cc`).
fn align_euler_to_vector(rotation: [f32; 3], factor: f32, vector: [f32; 3], axis: usize, pivot: usize) -> [f32; 3] {
    let vector = Vec3::from_array(vector);
    if vector == Vec3::ZERO {
        return rotation;
    }
    let mut main = Vec3::ZERO;
    main[axis] = 1.0;
    let old = eul_to_mat3(rotation);
    let old_axis = old * main;
    let (rotation_axis, angle) = if pivot == 0 {
        let new_axis = vector.normalize();
        let mut ra = old_axis.as_dvec3().cross(new_axis.as_dvec3()).as_vec3();
        if ra == Vec3::ZERO {
            ra = old_axis.as_dvec3().cross(glam::DVec3::X).as_vec3();
            if ra == Vec3::ZERO {
                ra = old_axis.as_dvec3().cross(glam::DVec3::Y).as_vec3();
            }
        }
        (ra, factor * angle_normalized(old_axis, new_axis))
    } else {
        let mut local_pivot = Vec3::ZERO;
        local_pivot[pivot - 1] = 1.0;
        if local_pivot == main {
            return rotation;
        }
        let pivot_axis = old * local_pivot;
        // Blender `angle_signed_on_axis_v3v3_v3(vector, old_axis, pivot_axis)`.
        let p1 = vector - pivot_axis * vector.dot(pivot_axis);
        let p2 = old_axis - pivot_axis * old_axis.dot(pivot_axis);
        let mut full = angle_normalized(p1.normalize_or_zero(), p2.normalize_or_zero());
        if p2.cross(p1).dot(pivot_axis) < 0.0 {
            full = std::f32::consts::TAU - full;
        }
        if full > std::f32::consts::PI {
            full -= std::f32::consts::TAU;
        }
        (pivot_axis, factor * full)
    };
    let turn = Mat3::from_axis_angle(rotation_axis.normalize_or(Vec3::Z), angle);
    mat3_to_eul(turn * old)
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
    "FunctionNodeCombineColor",
    "FunctionNodeSeparateColor",
    "FunctionNodeAlignEulerToVector",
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
    // Control-flow zones
    "GeometryNodeRepeatInput",
    "GeometryNodeRepeatOutput",
    "GeometryNodeForeachGeometryElementInput",
    "GeometryNodeForeachGeometryElementOutput",
    "GeometryNodeSimulationInput",
    "GeometryNodeSimulationOutput",
    // Curves & hair grooming
    "GeometryNodeCurveToMesh",
    "GeometryNodeMeshToCurve",
    "GeometryNodeResampleCurve",
    "GeometryNodeTrimCurve",
    "GeometryNodeSetCurveRadius",
    "GeometryNodeSetCurveTilt",
    "GeometryNodeCurveSplineType",
    "GeometryNodeSetCurveNormal",
    "GeometryNodeSetSplineCyclic",
    "GeometryNodeSetSplineResolution",
    "GeometryNodeReverseCurve",
    "GeometryNodeSubdivideCurve",
    "GeometryNodeCurveToPoints",
    "GeometryNodeFillCurve",
    "GeometryNodePointsToCurves",
    "GeometryNodeCurvePrimitiveLine",
    "GeometryNodeCurvePrimitiveCircle",
    "GeometryNodeCurveStar",
    "GeometryNodeCurvePrimitiveBezierSegment",
    "GeometryNodeCurveQuadraticBezier",
    "GeometryNodeSplineParameter",
    "GeometryNodeSplineLength",
    "GeometryNodeCurveLength",
    "GeometryNodeInputTangent",
    "GeometryNodeInputRadius",
    "GeometryNodeInputCurveTilt",
    "GeometryNodeInputSplineCyclic",
    "GeometryNodeInputSplineResolution",
    "GeometryNodeCurveEndpointSelection",
    "GeometryNodeCurveOfPoint",
    "GeometryNodePointsOfCurve",
    "GeometryNodeSampleCurve",
    "GeometryNodeInterpolateCurves",
    "GeometryNodeDeformCurvesOnSurface",
    // Volumes, SDF & grids
    "GeometryNodeMeshToVolume",
    "GeometryNodePointsToVolume",
    "GeometryNodeVolumeToMesh",
    "GeometryNodeVolumeCube",
    "GeometryNodeMeshToSDFGrid",
    "GeometryNodeMeshToDensityGrid",
    "GeometryNodePointsToSDFGrid",
    "GeometryNodeGridToMesh",
    "GeometryNodeGridToPoints",
    "GeometryNodeSetGridBackground",
    "GeometryNodeSetGridTransform",
    "GeometryNodeGridInfo",
    "GeometryNodeGetNamedGrid",
    "GeometryNodeStoreNamedGrid",
    "GeometryNodeSampleGrid",
    "GeometryNodeSampleGridIndex",
    "GeometryNodeSDFGridBoolean",
    "GeometryNodeSDFGridOffset",
    "GeometryNodeSDFGridMean",
    "GeometryNodeSDFGridMedian",
    "GeometryNodeSDFGridLaplacian",
    "GeometryNodeSDFGridMeanCurvature",
    "GeometryNodeSDFGridFillet",
    // Mesh, primitives, instances, fields, attributes, textures, switches, math
    "GeometryNodeSplitEdges",
    "GeometryNodeDualMesh",
    "GeometryNodeScaleElements",
    "GeometryNodeMeshBoolean",
    "GeometryNodeTriangulate",
    "GeometryNodeDuplicateElements",
    "GeometryNodeTransform",
    "GeometryNodeBoundBox",
    "GeometryNodeSeparateComponents",
    "GeometryNodeSetMeshNormal",
    "GeometryNodeMeshCube",
    "GeometryNodeMeshGrid",
    "GeometryNodeMeshLine",
    "GeometryNodeMeshCircle",
    "GeometryNodeMeshCylinder",
    "GeometryNodeMeshCone",
    "GeometryNodeMeshIcoSphere",
    "GeometryNodePoints",
    "GeometryNodeMeshToPoints",
    "GeometryNodeTranslateInstances",
    "GeometryNodeRotateInstances",
    "GeometryNodeScaleInstances",
    "GeometryNodeRaycast",
    "GeometryNodeAccumulateField",
    "GeometryNodeFieldAtIndex",
    "GeometryNodeFieldOnDomain",
    "GeometryNodeCaptureAttribute",
    "GeometryNodeRemoveAttribute",
    "GeometryNodeAttributeStatistic",
    "GeometryNodeMenuSwitch",
    "GeometryNodeInputID",
    "GeometryNodeSetID",
    "GeometryNodeInputSceneTime",
    "GeometryNodeInputShadeSmooth",
    "GeometryNodeInputEdgeSmooth",
    "GeometryNodeInputMeshEdgeAngle",
    "GeometryNodeInputMeshFaceArea",
    "GeometryNodeInputMeshIsland",
    "GeometryNodeInputMaterialIndex",
    "GeometryNodeSetMaterialIndex",
    "ShaderNodeFloatCurve",
    "ShaderNodeValToRGB",
    "ShaderNodeTexVoronoi",
    "ShaderNodeTexWave",
    "ShaderNodeVectorRotate",
    "FunctionNodeEulerToRotation",
    "FunctionNodeRotationToEuler",
    "FunctionNodeAxisAngleToRotation",
    "FunctionNodeRotateRotation",
    "FunctionNodeAlignRotationToVector",
    "FunctionNodeInvertRotation",
    "FunctionNodeCombineTransform",
    "FunctionNodeSeparateTransform",
    "FunctionNodeTransformPoint",
    "FunctionNodeTransformDirection",
    "FunctionNodeMatrixMultiply",
    "FunctionNodeInvertMatrix",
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
    timing: SceneTiming,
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
            | Field::AttributeExists(_)
            | Field::IdOrIndex
            | Field::SplineFactor
            | Field::SplineLengthParam
            | Field::SplineIndex
            | Field::SplineTotalLength
            | Field::SplinePointCount
            | Field::CurveTangent
            | Field::CurveRadius
            | Field::CurveTilt
            | Field::SplineCyclic
            | Field::SplineResolution
            | Field::EndpointSelection { .. }
            | Field::CurveOfPoint { .. }
            | Field::PointsOfCurve { .. }
            | Field::ShadeSmooth
            | Field::EdgeSmooth
            | Field::EdgeAngle { .. }
            | Field::FaceArea
            | Field::MeshIsland { .. }
            | Field::MaterialIndex
            | Field::Accumulate { .. }
            | Field::AtIndex { .. }
            | Field::OnDomain { .. } => false,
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
            Data::Color(v) => Scalar::Color(v[0]),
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
                SocketValue::Color(c) => {
                    Value::Field(Rc::new(Field::Const(Scalar::Color(*c))))
                }
                SocketValue::Menu(m) => Value::Menu(*m),
                SocketValue::Material(id) => Value::Material(*id),
                SocketValue::Object(id) => Value::Object(*id),
                SocketValue::String(text) => Value::Text(text.clone()),
                SocketValue::None if is_geometry(socket) => Value::Geo(None),
                SocketValue::None if socket.type_code == 13 => Value::Material(0),
                SocketValue::None if socket.type_code == 14 => {
                    let q = self
                        .file
                        .get(socket.old)
                        .and_then(|s| s.follow("default_value"))
                        .filter(|b| b.ty() == "bNodeSocketValueRotation")
                        .map(|b| {
                            let e = b.floats::<3>("value_euler");
                            Quat::from_euler(EulerRot::XYZ, e[0], e[1], e[2])
                        })
                        .unwrap_or(Quat::IDENTITY);
                    Value::Rotation(q)
                }
                SocketValue::None if socket.type_code == 16 => Value::Matrix(Mat4::IDENTITY),
                SocketValue::None if socket.type_code == 15 => Value::Menu(0),
                SocketValue::None if socket.type_code == 8 => Value::Object(0),
                SocketValue::None if socket.type_code == 7 => Value::Text(String::new()),
                SocketValue::None if socket.type_code == 2 => {
                    Value::Field(Rc::new(Field::Const(Scalar::Color([0.0, 0.0, 0.0, 1.0]))))
                }
                _ => bail!("unsupported socket default on {}", tree.nodes[node].idname),
            });
        };
        ensure!(link.to_node == tree.nodes[node].old, "inconsistent link");
        let from = *tree.by_old.get(&link.from_node).context("dangling link")?;
        let value = self.output(frame, from, link.from_socket)?;
        Ok(match (value, socket_kind(socket)) {
            (value @ Value::Grid(_), _) => value,
            (Value::Field(field), Some(kind)) => {
                let field = convert(field, kind);
                self.register(&field);
                Value::Field(field)
            }
            (Value::Field(field), None) if socket.type_code == 14 => {
                // Implicit Vector (Euler XYZ) -> Rotation conversion when constant.
                let v = convert(field, Kind::Vector);
                if self.is_const(&v)
                    && let Scalar::Vector(e) = self.constant(&v)?
                {
                    Value::Rotation(Quat::from_euler(EulerRot::XYZ, e[0], e[1], e[2]))
                } else {
                    Value::Field(v)
                }
            }
            (Value::Rotation(q), Some(kind)) => {
                let (x, y, z) = q.to_euler(EulerRot::XYZ);
                let field = convert(Rc::new(Field::Const(Scalar::Vector([x, y, z]))), kind);
                self.register(&field);
                Value::Field(field)
            }
            (value @ Value::Geo(_), None) if is_geometry(socket) => value,
            (value @ Value::Material(_), None) if socket.type_code == 13 => value,
            (value @ Value::Text(_), None) if socket.type_code == 7 => value,
            (value @ Value::Object(_), None) if socket.type_code == 8 => value,
            (value @ Value::Rotation(_), None) if socket.type_code == 14 => value,
            (value @ Value::Matrix(_), None) if socket.type_code == 16 => value,
            (value @ Value::Menu(_), None) if socket.type_code == 15 => value,
            (Value::Menu(m), Some(kind)) => {
                let field = convert(Rc::new(Field::Const(Scalar::Int(m))), kind);
                self.register(&field);
                Value::Field(field)
            }
            (Value::Rotation(q), None) if socket.type_code == 16 => Value::Matrix(Mat4::from_quat(q)),
            (Value::Matrix(m), None) if socket.type_code == 14 => {
                let (_, r, _) = m.to_scale_rotation_translation();
                Value::Rotation(r)
            }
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
        let mut cur = frame;
        while let Some(zone) = &cur.zone {
            if node == zone.input_node {
                return zone
                    .bindings
                    .get(&socket)
                    .cloned()
                    .context("missing zone input binding");
            }
            if zone.inside.contains(&node) {
                break;
            }
            cur = &zone.outer;
        }
        match self.memo.get(&(cur.id, socket)) {
            Some(value) => Ok(value.clone()),
            None => {
                self.missing.push((cur.clone(), node, socket));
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
                            zone: None,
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
                let name = self.text(frame, index, "Name")?;
                if named(out, "Exists") {
                    return field(Field::AttributeExists(name));
                }
                ensure!(named(out, "Attribute"), "unsupported attribute output");
                let kind = cd_data_type_to_kind(self.storage_int(
                    node,
                    "NodeGeometryInputNamedAttribute",
                    "data_type",
                )?)?;
                ensure!(!name.starts_with('.'), "unsupported attribute name");
                if name == "custom_normal" {
                    return field(Field::Normal);
                }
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
                let dt = self.storage_int(node, "NodeMapRange", "data_type")?;
                let interpolation =
                    self.storage_int(node, "NodeMapRange", "interpolation_type")? as i32;
                ensure!((0..=3).contains(&interpolation), "unsupported map range");
                let clamp = self.storage_int(node, "NodeMapRange", "clamp")? != 0;
                if dt == 48 {
                    let args = [
                        self.field(frame, index, &["Vector"])?,
                        self.field(frame, index, &["From_Min_FLOAT3", "From Min"])?,
                        self.field(frame, index, &["From_Max_FLOAT3", "From Max"])?,
                        self.field(frame, index, &["To_Min_FLOAT3", "To Min"])?,
                        self.field(frame, index, &["To_Max_FLOAT3", "To Max"])?,
                        self.field(frame, index, &["Steps_FLOAT3", "Steps"])?,
                    ];
                    field(Field::MapRangeVec {
                        interpolation,
                        clamp,
                        args,
                    })
                } else {
                    ensure!(dt == 10 && named(out, "Result"), "unsupported map range type");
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
            "FunctionNodeCombineColor" => {
                let mode = self.storage_int(node, "NodeCombSepColor", "mode").unwrap_or(0);
                let r = convert(self.field(frame, index, &["Red"])?, Kind::Float);
                let g = convert(self.field(frame, index, &["Green"])?, Kind::Float);
                let b = convert(self.field(frame, index, &["Blue"])?, Kind::Float);
                let a = convert(self.field(frame, index, &["Alpha"])?, Kind::Float);
                field(Field::CombineColor {
                    mode,
                    args: [r, g, b, a],
                })
            }
            "FunctionNodeSeparateColor" => {
                let mode = self.storage_int(node, "NodeCombSepColor", "mode").unwrap_or(0);
                let channel = ["Red", "Green", "Blue", "Alpha"]
                    .iter()
                    .position(|c| named(out, c))
                    .context("unsupported separate color output")?;
                let color = convert(self.field(frame, index, &["Color"])?, Kind::Color);
                field(Field::SeparateColor {
                    mode,
                    channel,
                    color,
                })
            }
            "FunctionNodeAlignEulerToVector" => {
                let axis = usize::from(node.custom1.clamp(0, 2) as u8);
                let pivot = usize::from(node.custom2.clamp(0, 3) as u8);
                field(Field::AlignEuler {
                    axis,
                    pivot,
                    rotation: convert(self.field(frame, index, &["Rotation"])?, Kind::Vector),
                    factor: convert(self.field(frame, index, &["Factor"])?, Kind::Float),
                    vector: convert(self.field(frame, index, &["Vector"])?, Kind::Vector),
                })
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
                let dt = self.storage_int(node, "NodeShaderMix", "data_type")?;
                let clamp_factor = self
                    .storage_int(node, "NodeShaderMix", "clamp_factor")
                    .unwrap_or(1)
                    != 0;
                match dt {
                    0 => {
                        let factor = self.field(frame, index, &["Factor_Float"])?;
                        let a = self.field(frame, index, &["A_Float"])?;
                        let b = self.field(frame, index, &["B_Float"])?;
                        field(Field::MixFloat {
                            clamp_factor,
                            factor,
                            a,
                            b,
                        })
                    }
                    1 => {
                        let fm = self
                            .storage_int(node, "NodeShaderMix", "factor_mode")
                            .unwrap_or(0);
                        let a = self.field(frame, index, &["A_Vector"])?;
                        let b = self.field(frame, index, &["B_Vector"])?;
                        if fm == 1 {
                            let factor = self.field(frame, index, &["Factor_Vector"])?;
                            field(Field::MixVectorNonUniform {
                                clamp_factor,
                                factor,
                                a,
                                b,
                            })
                        } else {
                            let factor = self.field(frame, index, &["Factor_Float"])?;
                            field(Field::MixVector { factor, a, b })
                        }
                    }
                    2 => {
                        let blend_type = self
                            .storage_int(node, "NodeShaderMix", "blend_type")
                            .unwrap_or(0) as i32;
                        let clamp_result = self
                            .storage_int(node, "NodeShaderMix", "clamp_result")
                            .unwrap_or(0)
                            != 0;
                        let factor = self.field(frame, index, &["Factor_Float"])?;
                        let a = convert(self.field(frame, index, &["A_Color"])?, Kind::Color);
                        let b = convert(self.field(frame, index, &["B_Color"])?, Kind::Color);
                        field(Field::MixColor {
                            blend_type,
                            clamp_factor,
                            clamp_result,
                            factor,
                            a,
                            b,
                        })
                    }
                    14 => {
                        let mut fac = self.const_f32(frame, index, &["Factor_Float"])?;
                        if clamp_factor {
                            fac = fac.clamp(0.0, 1.0);
                        }
                        let a = self.const_rot(frame, index, &["A_Rotation"])?;
                        let b = self.const_rot(frame, index, &["B_Rotation"])?;
                        Ok(Value::Rotation(a.slerp(b, fac)))
                    }
                    _ => bail!("unsupported mix type {dt}"),
                }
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
                let is_color = named(out, "Color");
                ensure!(
                    is_color || named(out, "Fac") || named(out, "Factor"),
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
                if is_color {
                    field(Field::NoiseColor {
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
                } else {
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
                } else if let Some(kind) = socket_kind(out) {
                    let if_false = self.field(frame, index, &["False"])?;
                    let if_true = self.field(frame, index, &["True"])?;
                    field(Field::Switch {
                        kind,
                        condition,
                        if_false,
                        if_true,
                    })
                } else {
                    let Scalar::Bool(cond) = self.constant(&condition)? else {
                        bail!("expected a boolean switch");
                    };
                    let sock = find_input(node, &[if cond { "True" } else { "False" }])?;
                    self.input(frame, index, sock)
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
                } else if let Some(kind) = socket_kind(out) {
                    let mut fields = Vec::with_capacity(items.len());
                    for item in &items {
                        fields.push(self.field(frame, index, &[item])?);
                    }
                    field(Field::IndexSwitch {
                        kind,
                        index: index_field,
                        items: fields,
                    })
                } else {
                    let Scalar::Int(si) = self.constant(&index_field)? else {
                        bail!("expected integer index switch");
                    };
                    let item = items
                        .get(usize::try_from(si).unwrap_or(0))
                        .copied()
                        .unwrap_or(items[0]);
                    let sock = find_input(node, &[item])?;
                    self.input(frame, index, sock)
                }
            }
            "GeometryNodeBlurAttribute" => {
                ensure!(named(out, "Value"), "unsupported blur output");
                let kind = match node.custom1 {
                    10 => Kind::Float,
                    11 => Kind::Int,
                    48 => Kind::Vector,
                    47 => Kind::Color,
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
                if geo.positions.is_empty()
                    && let Some(curves) = &mut geo.curves
                {
                    let has_h = curves.handle_left.len() == curves.positions.len()
                        && curves.handle_right.len() == curves.positions.len();
                    for (i, p) in curves.positions.iter_mut().enumerate() {
                        if selection[i] {
                            let np = mesh_nodes::add(position[i], offset[i]);
                            if has_h {
                                let d = mesh_nodes::sub(np, *p);
                                curves.handle_left[i] = mesh_nodes::add(curves.handle_left[i], d);
                                curves.handle_right[i] = mesh_nodes::add(curves.handle_right[i], d);
                            }
                            *p = np;
                        }
                    }
                    ensure!(
                        curves.positions.iter().flatten().all(|v| v.is_finite()),
                        "non-finite curve position"
                    );
                } else {
                    for (i, p) in geo.positions.iter_mut().enumerate() {
                        if selection[i] {
                            *p = mesh_nodes::add(position[i], offset[i]);
                        }
                    }
                    ensure!(
                        geo.positions.iter().flatten().all(|v| v.is_finite()),
                        "non-finite position"
                    );
                }
                done(geo)
            }
            "GeometryNodeStoreNamedAttribute" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let ty = "NodeGeometryStoreNamedAttribute";
                let kind = cd_data_type_to_kind(self.storage_int(node, ty, "data_type")?)?;
                let domain = attr_domain_from_i64(self.storage_int(node, ty, "domain")?)?;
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
                set_geo_attr(&mut geo, &name, domain, data, storage);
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
                // Only the mesh path is ported. A curves component used to
                // reach `copy_selection` with the curve point count and panic.
                ensure!(
                    geo.curves.is_none(),
                    "unsupported delete or separate geometry on curves"
                );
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
                            gn_mesh_ops::transform_geo(&mut g, m);
                            ensure!(
                                g.positions.iter().flatten().all(|v| v.is_finite()),
                                "non-finite object info transformed position"
                            );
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
                let mut realized = parts.iter().filter(|part| {
                    !part.positions.is_empty()
                        || part.curves.as_ref().is_some_and(|c| !c.is_empty())
                        || part.volume.as_ref().is_some_and(|v| !v.grids.is_empty())
                        || part.instances.as_ref().is_some_and(|i| !i.handles.is_empty())
                });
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
                            Data::Color(values) => values[start..start + count].reverse(),
                        }
                    }
                }
                if let Some(attr) = geo.attrs.iter_mut().find(|a| a.name == CUSTOM_NORMAL_ATTR)
                    && let Data::Vector(ns) = &mut attr.data
                {
                    match attr.domain {
                        Domain::Corner => {
                            for (range, &flip) in ranges.iter().zip(&selected) {
                                if flip {
                                    for n in &mut ns[range.clone()] {
                                        *n = [-n[0], -n[1], -n[2]];
                                    }
                                }
                            }
                        }
                        Domain::Face => {
                            for (f, &flip) in selected.iter().enumerate() {
                                if flip && f < ns.len() {
                                    ns[f] = [-ns[f][0], -ns[f][1], -ns[f][2]];
                                }
                            }
                        }
                        _ => {}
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
            _ => self.extended_node(frame, index, out),
        }
    }

    fn menu_input(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<i32> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        match self.input(frame, node, socket)? {
            Value::Menu(v) => Ok(v),
            Value::Field(f) => match self.constant(&convert(f, Kind::Int))? {
                Scalar::Int(v) => Ok(v),
                _ => bail!("expected menu integer"),
            },
            _ => bail!("expected menu input"),
        }
    }

    fn grid_input(
        &mut self,
        frame: &Rc<Frame>,
        node: usize,
        ids: &[&str],
    ) -> Result<Option<Rc<FloatGrid>>> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        match self.input(frame, node, socket)? {
            Value::Grid(g) => Ok(g),
            Value::Field(_) => Ok(None),
            _ => bail!("expected grid input"),
        }
    }

    fn const_f32(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<f32> {
        let f = convert(self.field(frame, node, ids)?, Kind::Float);
        match self.constant(&f)? {
            Scalar::Float(v) => Ok(v),
            _ => bail!("expected constant float"),
        }
    }

    fn const_i32(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<i32> {
        let f = convert(self.field(frame, node, ids)?, Kind::Int);
        match self.constant(&f)? {
            Scalar::Int(v) => Ok(v),
            _ => bail!("expected constant int"),
        }
    }

    fn const_bool(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<bool> {
        let f = convert(self.field(frame, node, ids)?, Kind::Bool);
        match self.constant(&f)? {
            Scalar::Bool(v) => Ok(v),
            _ => bail!("expected constant bool"),
        }
    }

    fn const_vec3(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<[f32; 3]> {
        let f = convert(self.field(frame, node, ids)?, Kind::Vector);
        match self.constant(&f)? {
            Scalar::Vector(v) => Ok(v),
            _ => bail!("expected constant vector"),
        }
    }

    fn const_rot(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<Quat> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        match self.input(frame, node, socket)? {
            Value::Rotation(q) => Ok(q),
            Value::Field(f) => {
                let v = convert(f, Kind::Vector);
                match self.constant(&v)? {
                    Scalar::Vector(e) => Ok(Quat::from_euler(EulerRot::XYZ, e[0], e[1], e[2])),
                    _ => bail!("expected rotation"),
                }
            }
            _ => bail!("expected rotation"),
        }
    }

    fn const_mat(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<Mat4> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        match self.input(frame, node, socket)? {
            Value::Matrix(m) => Ok(m),
            Value::Rotation(q) => Ok(Mat4::from_quat(q)),
            _ => bail!("expected matrix"),
        }
    }

    fn multi_inputs(&mut self, frame: &Rc<Frame>, node: usize, ids: &[&str]) -> Result<Vec<Value>> {
        let tree = frame.tree.clone();
        let socket = find_input(&tree.nodes[node], ids)?;
        let links = tree
            .links_to
            .get(&socket.old)
            .map_or(&[][..], Vec::as_slice);
        let asked = self.missing.len();
        let mut out = Vec::with_capacity(links.len());
        for link in links {
            let from = *tree.by_old.get(&link.from_node).context("dangling link")?;
            if let Ok(v) = self.output(frame, from, link.from_socket) {
                out.push(v);
            }
        }
        ensure!(self.missing.len() == asked, "input not evaluated yet");
        Ok(out)
    }

    fn eval_bools(&mut self, geo: &Geo, domain: Domain, field: &Rc<Field>) -> Result<Vec<bool>> {
        let f = convert(field.clone(), Kind::Bool);
        let d = evaluate_field(geo, domain, &f, self.remaining)?;
        Ok(bools(&d)?.to_vec())
    }

    fn eval_floats(&mut self, geo: &Geo, domain: Domain, field: &Rc<Field>) -> Result<Vec<f32>> {
        let f = convert(field.clone(), Kind::Float);
        let d = evaluate_field(geo, domain, &f, self.remaining)?;
        Ok(floats(&d)?.to_vec())
    }

    fn eval_ints(&mut self, geo: &Geo, domain: Domain, field: &Rc<Field>) -> Result<Vec<i32>> {
        let f = convert(field.clone(), Kind::Int);
        let d = evaluate_field(geo, domain, &f, self.remaining)?;
        Ok(ints(&d)?.to_vec())
    }

    fn eval_vecs(
        &mut self,
        geo: &Geo,
        domain: Domain,
        field: &Rc<Field>,
    ) -> Result<Vec<[f32; 3]>> {
        let f = convert(field.clone(), Kind::Vector);
        let d = evaluate_field(geo, domain, &f, self.remaining)?;
        Ok(vectors(&d)?.to_vec())
    }

    fn fold_value(&mut self, v: Value) -> Result<Value> {
        match v {
            Value::Field(f) if self.is_const(&f) => {
                let s = self.constant(&f)?;
                let c = Rc::new(Field::Const(s));
                self.register(&c);
                Ok(Value::Field(c))
            }
            other => Ok(other),
        }
    }

    fn value_to_sim_item(&mut self, v: Value) -> Result<SimItem> {
        Ok(match v {
            Value::Geo(g) => SimItem::Geo(g),
            Value::Field(f) => SimItem::Scalar(self.constant(&f)?),
            Value::Rotation(q) => SimItem::Rotation(q),
            Value::Matrix(m) => SimItem::Matrix(m),
            Value::Material(m) => SimItem::Material(m),
            Value::Object(o) => SimItem::Object(o),
            Value::Text(t) => SimItem::Text(t),
            Value::Menu(m) => SimItem::Menu(m),
            Value::Grid(g) => SimItem::Grid(g),
        })
    }

    fn sim_item_to_value(&mut self, item: SimItem) -> Value {
        match item {
            SimItem::Geo(g) => Value::Geo(g),
            SimItem::Scalar(s) => {
                let f = Rc::new(Field::Const(s));
                self.register(&f);
                Value::Field(f)
            }
            SimItem::Rotation(q) => Value::Rotation(q),
            SimItem::Matrix(m) => Value::Matrix(m),
            SimItem::Material(m) => Value::Material(m),
            SimItem::Object(o) => Value::Object(o),
            SimItem::Text(t) => Value::Text(t),
            SimItem::Menu(m) => Value::Menu(m),
            SimItem::Grid(g) => Value::Grid(g),
        }
    }

    fn find_zone_input(
        &self,
        tree: &Tree,
        out_index: usize,
        input_idname: &str,
        storage_ty: &str,
    ) -> Result<usize> {
        let out_ident = i64::from(tree.nodes[out_index].identifier);
        for (i, n) in tree.nodes.iter().enumerate() {
            if n.idname == input_idname
                && self.storage_int(n, storage_ty, "output_node_id").ok() == Some(out_ident)
            {
                return Ok(i);
            }
        }
        bail!("unpaired {input_idname} for output identifier {out_ident}")
    }

    fn tree_edges(tree: &Tree) -> Vec<(usize, usize)> {
        let mut edges = Vec::new();
        for links in tree.links_to.values() {
            for l in links {
                if let (Some(&u), Some(&v)) =
                    (tree.by_old.get(&l.from_node), tree.by_old.get(&l.to_node))
                {
                    edges.push((u, v));
                }
            }
        }
        edges
    }

    fn make_zone_frame(
        &mut self,
        outer: &Rc<Frame>,
        input_node: usize,
        inside: Rc<HashSet<usize>>,
        bindings: HashMap<u64, Value>,
    ) -> Rc<Frame> {
        self.frame_count += 1;
        Rc::new(Frame {
            id: self.frame_count,
            depth: outer.depth,
            tree: outer.tree.clone(),
            parent: outer.parent.clone(),
            zone: Some(Rc::new(ZoneScope {
                input_node,
                inside,
                outer: outer.clone(),
                bindings,
            })),
        })
    }

    fn purge_frame_memo(&mut self, frame_id: usize) {
        self.memo.retain(|&(fid, _), _| fid != frame_id);
        self.frames.retain(|&(fid, _), _| fid != frame_id);
    }

    fn eval_repeat_zone(
        &mut self,
        frame: &Rc<Frame>,
        out_index: usize,
        requested: &Socket,
    ) -> Result<Value> {
        let tree = frame.tree.clone();
        let in_index = self.find_zone_input(
            &tree,
            out_index,
            "GeometryNodeRepeatInput",
            "NodeGeometryRepeatInput",
        )?;
        let in_node = &tree.nodes[in_index];
        let out_node = &tree.nodes[out_index];

        // Collect all dynamic Item_* identifiers in order.
        let item_ids: Vec<String> = out_node
            .inputs
            .iter()
            .filter(|s| s.identifier.starts_with("Item_") && s.idname != "NodeSocketVirtual")
            .map(|s| s.identifier.clone())
            .collect();

        // Evaluate Iterations and initial state items in the outer frame (using drive so all are ready).
        let iter_sock = find_input(in_node, &["Iterations"])?.clone();
        let in_socks: Vec<Socket> = item_ids
            .iter()
            .map(|id| find_input(in_node, &[id.as_str()]).cloned())
            .collect::<Result<_>>()?;
        let out_in_socks: Vec<Socket> = item_ids
            .iter()
            .map(|id| find_input(out_node, &[id.as_str()]).cloned())
            .collect::<Result<_>>()?;
        let in_out_iter_old = in_node
            .outputs
            .iter()
            .find(|s| named(s, "Iteration"))
            .map(|s| s.old);
        let in_out_item_olds: Vec<u64> = item_ids
            .iter()
            .map(|id| {
                in_node
                    .outputs
                    .iter()
                    .find(|s| s.identifier == *id)
                    .map(|s| s.old)
                    .context("missing repeat input output socket")
            })
            .collect::<Result<_>>()?;
        let out_out_item_olds: Vec<u64> = item_ids
            .iter()
            .map(|id| {
                out_node
                    .outputs
                    .iter()
                    .find(|s| s.identifier == *id)
                    .map(|s| s.old)
                    .context("missing repeat output socket")
            })
            .collect::<Result<_>>()?;

        let iter_val = self.drive(|s| s.input(frame, in_index, &iter_sock))?;
        let iterations = match iter_val {
            Value::Field(f) => match self.constant(&convert(f, Kind::Int))? {
                Scalar::Int(v) => v.max(0) as usize,
                _ => bail!("expected integer repeat iterations"),
            },
            _ => bail!("expected integer repeat iterations"),
        };
        let mut state = Vec::with_capacity(in_socks.len());
        for sock in &in_socks {
            let v = self.drive(|s| s.input(frame, in_index, sock))?;
            state.push(self.fold_value(v)?);
        }

        let edges = Self::tree_edges(&tree);
        let inside = Rc::new(zone_interior_nodes(
            tree.nodes.len(),
            in_index,
            out_index,
            &edges,
            &[],
        ));

        for it in 0..iterations {
            charge(self.remaining, 1)?;
            let mut bindings = HashMap::with_capacity(state.len() + 1);
            if let Some(old) = in_out_iter_old {
                let f = Rc::new(Field::Const(Scalar::Int(it as i32)));
                self.register(&f);
                bindings.insert(old, Value::Field(f));
            }
            for (&old, val) in in_out_item_olds.iter().zip(&state) {
                bindings.insert(old, val.clone());
            }
            let iter_frame = self.make_zone_frame(frame, in_index, inside.clone(), bindings);
            let mut next_state = Vec::with_capacity(out_in_socks.len());
            for sock in &out_in_socks {
                let v = self.drive(|s| s.input(&iter_frame, out_index, sock))?;
                next_state.push(self.fold_value(v)?);
            }
            self.purge_frame_memo(iter_frame.id);
            state = next_state;
        }

        let mut result = None;
        for (&old, val) in out_out_item_olds.iter().zip(state) {
            if let Value::Field(f) = &val {
                self.register(f);
            }
            if old == requested.old {
                result = Some(val.clone());
            }
            self.memo.insert((frame.id, old), val);
        }
        result.context("missing repeat output result")
    }

    fn eval_simulation_zone(
        &mut self,
        frame: &Rc<Frame>,
        out_index: usize,
        requested: &Socket,
    ) -> Result<Value> {
        let tree = frame.tree.clone();
        let in_index = self.find_zone_input(
            &tree,
            out_index,
            "GeometryNodeSimulationInput",
            "NodeGeometrySimulationInput",
        )?;
        let in_node = &tree.nodes[in_index];
        let out_node = &tree.nodes[out_index];
        let out_old = out_node.old;

        let item_ids: Vec<String> = out_node
            .inputs
            .iter()
            .filter(|s| s.identifier.starts_with("Item_") && s.idname != "NodeSocketVirtual")
            .map(|s| s.identifier.clone())
            .collect();
        let in_socks: Vec<Socket> = item_ids
            .iter()
            .map(|id| find_input(in_node, &[id.as_str()]).cloned())
            .collect::<Result<_>>()?;
        let out_in_socks: Vec<Socket> = item_ids
            .iter()
            .map(|id| find_input(out_node, &[id.as_str()]).cloned())
            .collect::<Result<_>>()?;
        let skip_sock = find_input(out_node, &["Skip"]).ok().cloned();
        let dt_old = in_node
            .outputs
            .iter()
            .find(|s| named(s, "Delta Time"))
            .map(|s| s.old);
        let in_out_item_olds: Vec<u64> = item_ids
            .iter()
            .map(|id| {
                in_node
                    .outputs
                    .iter()
                    .find(|s| s.identifier == *id)
                    .map(|s| s.old)
                    .context("missing simulation input output socket")
            })
            .collect::<Result<_>>()?;
        let out_out_item_olds: Vec<u64> = item_ids
            .iter()
            .map(|id| {
                out_node
                    .outputs
                    .iter()
                    .find(|s| s.identifier == *id)
                    .map(|s| s.old)
                    .context("missing simulation output socket")
            })
            .collect::<Result<_>>()?;

        let saved_timing = self.timing;
        let start_frame = saved_timing.start_frame;
        let target_frame = saved_timing.current_frame.floor() as i32;
        let key = (self.self_object, tree.old, out_old);

        let cached = self
            .context
            .and_then(|ctx| ctx.sim_cache.borrow_mut().prepare(key, start_frame, target_frame));

        let edges = Self::tree_edges(&tree);
        let scene_time_seeds: Vec<usize> = tree
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (n.idname == "GeometryNodeInputSceneTime").then_some(i))
            .collect();
        let inside = Rc::new(zone_interior_nodes(
            tree.nodes.len(),
            in_index,
            out_index,
            &edges,
            &scene_time_seeds,
        ));

        let (mut state, first_step) = if let Some((cf, items)) = cached {
            let vals: Vec<Value> = items
                .into_iter()
                .map(|it| self.sim_item_to_value(it))
                .collect();
            (vals, cf + 1)
        } else {
            // Initialize from SimulationInput's outer sockets.
            self.timing.current_frame = start_frame as f32;
            let mut init = Vec::with_capacity(in_socks.len());
            for sock in &in_socks {
                let v = self.drive(|s| s.input(frame, in_index, sock))?;
                init.push(self.fold_value(v)?);
            }
            (init, start_frame)
        };

        // In Blender 5.3, frame `start_frame` executes once with Delta Time = 0.0;
        // each subsequent frame executes with Delta Time = 1.0 / fps.
        let end_step = target_frame.max(start_frame);
        for step_frame in first_step..=end_step {
            charge(self.remaining, 1)?;
            self.timing.current_frame = step_frame as f32;
            let dt = if step_frame <= start_frame {
                0.0
            } else {
                saved_timing.delta_time()
            };
            let mut bindings = HashMap::with_capacity(state.len() + 1);
            if let Some(old) = dt_old {
                let f = Rc::new(Field::Const(Scalar::Float(dt)));
                self.register(&f);
                bindings.insert(old, Value::Field(f));
            }
            for (&old, val) in in_out_item_olds.iter().zip(&state) {
                bindings.insert(old, val.clone());
            }
            let iter_frame = self.make_zone_frame(frame, in_index, inside.clone(), bindings);
            let skip = if let Some(ss) = &skip_sock {
                match self.drive(|s| s.input(&iter_frame, out_index, ss))? {
                    Value::Field(f) => matches!(
                        self.constant(&convert(f, Kind::Bool))?,
                        Scalar::Bool(true)
                    ),
                    _ => false,
                }
            } else {
                false
            };
            if !skip {
                let mut next_state = Vec::with_capacity(out_in_socks.len());
                for sock in &out_in_socks {
                    let v = self.drive(|s| s.input(&iter_frame, out_index, sock))?;
                    next_state.push(self.fold_value(v)?);
                }
                state = next_state;
            }
            self.purge_frame_memo(iter_frame.id);
            if let Some(ctx) = self.context {
                let mut items = Vec::with_capacity(state.len());
                let mut all_ok = true;
                for v in &state {
                    match self.value_to_sim_item(v.clone()) {
                        Ok(it) => items.push(it),
                        Err(_) => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if all_ok {
                    ctx.sim_cache.borrow_mut().store(key, step_frame, items);
                }
            }
        }
        self.timing = saved_timing;

        let mut result = None;
        for (&old, val) in out_out_item_olds.iter().zip(state) {
            if let Value::Field(f) = &val {
                self.register(f);
            }
            if old == requested.old {
                result = Some(val.clone());
            }
            self.memo.insert((frame.id, old), val);
        }
        result.context("missing simulation output result")
    }

    fn eval_foreach_zone(
        &mut self,
        frame: &Rc<Frame>,
        out_index: usize,
        requested: &Socket,
    ) -> Result<Value> {
        let tree = frame.tree.clone();
        let in_index = self.find_zone_input(
            &tree,
            out_index,
            "GeometryNodeForeachGeometryElementInput",
            "NodeGeometryForeachGeometryElementInput",
        )?;
        let in_node = &tree.nodes[in_index];
        let out_node = &tree.nodes[out_index];
        let domain = attr_domain_from_i64(self.storage_int(
            out_node,
            "NodeGeometryForeachGeometryElementOutput",
            "domain",
        )?)?;

        let geo_sock = find_input(in_node, &["Geometry"])?.clone();
        let sel_sock = find_input(in_node, &["Selection"])?.clone();
        let in_items: Vec<Socket> = in_node
            .inputs
            .iter()
            .filter(|s| s.identifier.starts_with("Input_") && s.idname != "NodeSocketVirtual")
            .cloned()
            .collect();
        let in_out_index_old = in_node.outputs.iter().find(|s| named(s, "Index")).map(|s| s.old);
        let in_out_elem_old = in_node.outputs.iter().find(|s| named(s, "Element")).map(|s| s.old);
        let elem_linked = in_out_elem_old.is_some_and(|old| {
            tree.links_to
                .values()
                .flatten()
                .any(|l| l.from_socket == old)
        });
        let in_out_item_olds: Vec<u64> = in_items
            .iter()
            .map(|s| {
                in_node
                    .outputs
                    .iter()
                    .find(|o| o.identifier == s.identifier)
                    .map(|o| o.old)
                    .context("missing foreach input item output")
            })
            .collect::<Result<_>>()?;

        let main_in: Vec<Socket> = out_node
            .inputs
            .iter()
            .filter(|s| s.identifier.starts_with("Main_") && s.idname != "NodeSocketVirtual")
            .cloned()
            .collect();
        let gen_in: Vec<Socket> = out_node
            .inputs
            .iter()
            .filter(|s| s.identifier.starts_with("Generation_") && s.idname != "NodeSocketVirtual")
            .cloned()
            .collect();
        let out_sockets = out_node.outputs.clone();
        let out_node_old = out_node.old;

        let Value::Geo(src_geo_opt) = self.drive(|s| s.input(frame, in_index, &geo_sock))? else {
            bail!("expected foreach geometry");
        };
        let Some(src_geo) = src_geo_opt else {
            let mut res = None;
            for os in &out_sockets {
                if os.idname == "NodeSocketVirtual" {
                    continue;
                }
                let v = if is_geometry(os) {
                    Value::Geo(None)
                } else if let Some(k) = socket_kind(os) {
                    let s = match k {
                        Kind::Bool => Scalar::Bool(false),
                        Kind::Int => Scalar::Int(0),
                        Kind::Float => Scalar::Float(0.0),
                        Kind::Vector => Scalar::Vector([0.0; 3]),
                        Kind::Color => Scalar::Color([0.0; 4]),
                    };
                    Value::Field(Rc::new(Field::Const(s)))
                } else {
                    continue;
                };
                if os.old == requested.old {
                    res = Some(v.clone());
                }
                self.memo.insert((frame.id, os.old), v);
            }
            return res.context("missing foreach output");
        };

        let sel_val = self.drive(|s| s.input(frame, in_index, &sel_sock))?;
        let sel_field = match sel_val {
            Value::Field(f) => f,
            _ => bail!("expected foreach selection field"),
        };
        let count = src_geo.domain_size(domain);
        let selection = self.eval_bools(&src_geo, domain, &sel_field)?;

        // Pre-evaluate Input_* items on (src_geo, domain).
        enum PreIn {
            Data(Rc<Data>),
            Const(Value),
        }
        let mut pre_inputs = Vec::with_capacity(in_items.len());
        for sock in &in_items {
            let v = self.drive(|s| s.input(frame, in_index, sock))?;
            match v {
                Value::Field(f) => {
                    let d = evaluate_field(&src_geo, domain, &f, self.remaining)?;
                    pre_inputs.push(PreIn::Data(d));
                }
                other => pre_inputs.push(PreIn::Const(other)),
            }
        }

        let edges = Self::tree_edges(&tree);
        let inside = Rc::new(zone_interior_nodes(
            tree.nodes.len(),
            in_index,
            out_index,
            &edges,
            &[],
        ));

        let mut main_cols: Vec<(String, Kind, Data)> = main_in
            .iter()
            .filter_map(|s| {
                let k = socket_kind(s)?;
                Some((s.identifier.clone(), k, Data::zeros(k, count)))
            })
            .collect();
        let mut gen_geos: Vec<Vec<Geo>> = vec![Vec::new(); gen_in.len()];
        let mut gen_field_vals: Vec<Vec<(usize, Scalar)>> = vec![Vec::new(); gen_in.len()];

        for elem_i in 0..count {
            if !selection[elem_i] {
                continue;
            }
            charge(self.remaining, 1)?;
            let mut bindings = HashMap::with_capacity(in_items.len() + 2);
            if let Some(old) = in_out_index_old {
                let f = Rc::new(Field::Const(Scalar::Int(elem_i as i32)));
                self.register(&f);
                bindings.insert(old, Value::Field(f));
            }
            if let Some(old) = in_out_elem_old {
                let eg = if elem_linked {
                    Some(Rc::new(gn_mesh_ops::extract_single_element(
                        &src_geo, domain, elem_i,
                    )?))
                } else {
                    None
                };
                bindings.insert(old, Value::Geo(eg));
            }
            for (&old, pi) in in_out_item_olds.iter().zip(&pre_inputs) {
                let val = match pi {
                    PreIn::Const(v) => v.clone(),
                    PreIn::Data(d) => {
                        let sc = match &**d {
                            Data::Bool(v) => Scalar::Bool(v[elem_i]),
                            Data::Int(v) => Scalar::Int(v[elem_i]),
                            Data::Float(v) => Scalar::Float(v[elem_i]),
                            Data::Vector(v) => Scalar::Vector(v[elem_i]),
                            Data::Color(v) => Scalar::Color(v[elem_i]),
                        };
                        let f = Rc::new(Field::Const(sc));
                        self.register(&f);
                        Value::Field(f)
                    }
                };
                bindings.insert(old, val);
            }
            let iter_frame = self.make_zone_frame(frame, in_index, inside.clone(), bindings);

            for (mi, sock) in main_in.iter().enumerate() {
                let v = self.drive(|s| s.input(&iter_frame, out_index, sock))?;
                if let Value::Field(f) = v
                    && let Some((_, k, col)) = main_cols.get_mut(mi)
                {
                    let sc = self.constant(&convert(f, *k))?;
                    match (col, sc) {
                        (Data::Bool(c), Scalar::Bool(x)) => c[elem_i] = x,
                        (Data::Int(c), Scalar::Int(x)) => c[elem_i] = x,
                        (Data::Float(c), Scalar::Float(x)) => c[elem_i] = x,
                        (Data::Vector(c), Scalar::Vector(x)) => c[elem_i] = x,
                        (Data::Color(c), Scalar::Color(x)) => c[elem_i] = x,
                        _ => {}
                    }
                }
            }
            let mut iter_gen_len = 0usize;
            for (gi, sock) in gen_in.iter().enumerate() {
                let v = self.drive(|s| s.input(&iter_frame, out_index, sock))?;
                if is_geometry(sock) {
                    if let Value::Geo(Some(g)) = v {
                        iter_gen_len = g.domain_size(Domain::Point);
                        gen_geos[gi].push((*g).clone());
                    }
                } else if let (Value::Field(f), Some(k)) = (v, socket_kind(sock))
                    && self.is_const(&f)
                {
                    let sc = self.constant(&convert(f, k))?;
                    gen_field_vals[gi].push((iter_gen_len, sc));
                }
            }
            self.purge_frame_memo(iter_frame.id);
        }

        let anon = |id: &str| format!(".anon.{}.{:x}.{id}", frame.id, out_node_old);
        let mut main_geo = self.copy(&src_geo)?;
        for (id, _, col) in &main_cols {
            set_geo_attr(&mut main_geo, &anon(id), domain, col.clone(), Storage::Array);
        }

        let mut joined_gens: Vec<Option<Geo>> = Vec::with_capacity(gen_in.len());
        for (gi, sock) in gen_in.iter().enumerate() {
            if is_geometry(sock) {
                let parts = &gen_geos[gi];
                if parts.is_empty() {
                    joined_gens.push(None);
                } else if parts.len() == 1 {
                    joined_gens.push(Some(parts[0].clone()));
                } else {
                    let refs: Vec<&Geo> = parts.iter().collect();
                    joined_gens.push(Some(Geo::join(&refs, self.remaining)?));
                }
            } else {
                joined_gens.push(None);
            }
        }
        // Attach scalar generation items onto the first generated geometry as point attributes.
        let first_geo_idx = gen_in.iter().position(is_geometry);
        if let Some(fgi) = first_geo_idx
            && let Some(Some(gg)) = joined_gens.get_mut(fgi)
        {
            let np = gg.domain_size(Domain::Point);
            for (gi, sock) in gen_in.iter().enumerate() {
                if is_geometry(sock) {
                    continue;
                }
                let Some(k) = socket_kind(sock) else { continue };
                let mut col = Data::zeros(k, 0);
                for &(n, sc) in &gen_field_vals[gi] {
                    let chunk = match sc {
                        Scalar::Bool(x) => Data::Bool(vec![x; n]),
                        Scalar::Int(x) => Data::Int(vec![x; n]),
                        Scalar::Float(x) => Data::Float(vec![x; n]),
                        Scalar::Vector(x) => Data::Vector(vec![x; n]),
                        Scalar::Color(x) => Data::Color(vec![x; n]),
                    };
                    col.extend_from(&chunk);
                }
                if col.len() == np {
                    set_geo_attr(gg, &anon(&sock.identifier), Domain::Point, col, Storage::Array);
                }
            }
        }

        let mut result = None;
        for os in &out_sockets {
            if os.idname == "NodeSocketVirtual" {
                continue;
            }
            let val = if os.identifier == "Geometry" {
                Value::Geo(Some(Rc::new(main_geo.clone())))
            } else if os.identifier.starts_with("Main_") {
                let k = socket_kind(os).context("unsupported foreach main type")?;
                let f = Rc::new(Field::Attribute(anon(&os.identifier), k));
                self.register(&f);
                Value::Field(f)
            } else if let Some(gi) = gen_in.iter().position(|s| s.identifier == os.identifier) {
                if is_geometry(os) {
                    Value::Geo(joined_gens[gi].clone().map(Rc::new))
                } else {
                    let k = socket_kind(os).context("unsupported foreach gen type")?;
                    let f = Rc::new(Field::Attribute(anon(&os.identifier), k));
                    self.register(&f);
                    Value::Field(f)
                }
            } else {
                continue;
            };
            if os.old == requested.old {
                result = Some(val.clone());
            }
            self.memo.insert((frame.id, os.old), val);
        }
        result.context("missing foreach output result")
    }

    #[allow(clippy::too_many_lines)]
    fn extended_node(&mut self, frame: &Rc<Frame>, index: usize, out: &Socket) -> Result<Value> {
        let tree = frame.tree.clone();
        let node = &tree.nodes[index];
        let anon_prefix = format!(".anon.{}.{:x}.", frame.id, node.old);
        let anonymous = |name: &str| format!("{anon_prefix}{name}");
        let done = |geo: Geo| -> Result<Value> { Ok(Value::Geo(Some(Rc::new(geo)))) };
        let field = |f: Field| -> Result<Value> { Ok(Value::Field(Rc::new(f))) };
        let float_or = |interp: &mut Self, id: &str, default: f32| -> Result<Rc<Field>> {
            match find_input(node, &[id]) {
                Ok(s) if !tree.links_to.get(&s.old).is_none_or(Vec::is_empty) => {
                    interp.field(frame, index, &[id])
                }
                Ok(s) => match &s.default {
                    SocketValue::Float(v) => Ok(Rc::new(Field::Const(Scalar::Float(*v)))),
                    _ => Ok(Rc::new(Field::Const(Scalar::Float(default)))),
                },
                Err(_) => Ok(Rc::new(Field::Const(Scalar::Float(default)))),
            }
        };

        match node.idname.as_str() {
            // === Control-Flow Zones ===
            "GeometryNodeRepeatOutput" => self.eval_repeat_zone(frame, index, out),
            "GeometryNodeSimulationOutput" => self.eval_simulation_zone(frame, index, out),
            "GeometryNodeForeachGeometryElementOutput" => {
                self.eval_foreach_zone(frame, index, out)
            }
            "GeometryNodeRepeatInput"
            | "GeometryNodeSimulationInput"
            | "GeometryNodeForeachGeometryElementInput" => {
                bail!("zone input {} evaluated outside its zone", node.idname)
            }

            // === Menu Switch ===
            "GeometryNodeMenuSwitch" => {
                let menu_val = self.menu_input(frame, index, &["Menu"])?;
                if named(out, "Output") {
                    let target_id = format!("Item_{menu_val}");
                    let sock = node
                        .inputs
                        .iter()
                        .find(|s| s.identifier == target_id)
                        .or_else(|| {
                            node.inputs
                                .iter()
                                .find(|s| s.identifier.starts_with("Item_"))
                        })
                        .context("missing menu switch item")?;
                    self.input(frame, index, sock)
                } else if let Some(rest) = out.identifier.strip_prefix("Item_") {
                    let id: i32 = rest.parse().unwrap_or(-1);
                    field(Field::Const(Scalar::Bool(id == menu_val)))
                } else {
                    bail!("unsupported menu switch output")
                }
            }

            // === Textures, Curves, ColorRamp, VectorRotate ===
            "ShaderNodeTexVoronoi" => {
                let dim = self.storage_int(node, "NodeTexVoronoi", "dimensions")? as usize;
                let feature = self.storage_int(node, "NodeTexVoronoi", "feature")? as i32;
                let metric = self.storage_int(node, "NodeTexVoronoi", "distance")? as i32;
                let normalize = self.storage_int(node, "NodeTexVoronoi", "normalize")? != 0;
                let out_kind = if named(out, "Color") {
                    VoronoiOutKind::Color
                } else if named(out, "Position") {
                    VoronoiOutKind::Position
                } else if named(out, "W") {
                    VoronoiOutKind::W
                } else if named(out, "Radius") {
                    VoronoiOutKind::Radius
                } else {
                    VoronoiOutKind::Distance
                };
                let vector = if dim == 1 {
                    Rc::new(Field::Const(Scalar::Vector([0.0; 3])))
                } else {
                    self.field_or(frame, index, "Vector", Field::Position)?
                };
                field(Field::Voronoi {
                    dimensions: dim.clamp(1, 4),
                    feature,
                    metric,
                    normalize,
                    out: out_kind,
                    vector,
                    w: float_or(self, "W", 0.0)?,
                    scale: float_or(self, "Scale", 5.0)?,
                    detail: float_or(self, "Detail", 0.0)?,
                    roughness: float_or(self, "Roughness", 0.5)?,
                    lacunarity: float_or(self, "Lacunarity", 2.0)?,
                    smoothness: float_or(self, "Smoothness", 1.0)?,
                    exponent: float_or(self, "Exponent", 0.5)?,
                    randomness: float_or(self, "Randomness", 1.0)?,
                })
            }
            "ShaderNodeTexWave" => {
                let wave_type = self.storage_int(node, "NodeTexWave", "wave_type")? as i32;
                let bands_dir = self.storage_int(node, "NodeTexWave", "bands_direction")? as i32;
                let rings_dir = self.storage_int(node, "NodeTexWave", "rings_direction")? as i32;
                let profile = self.storage_int(node, "NodeTexWave", "wave_profile")? as i32;
                field(Field::Wave {
                    wave_type,
                    bands_dir,
                    rings_dir,
                    profile,
                    as_color: named(out, "Color"),
                    vector: self.field_or(frame, index, "Vector", Field::Position)?,
                    scale: float_or(self, "Scale", 5.0)?,
                    distortion: float_or(self, "Distortion", 0.0)?,
                    detail: float_or(self, "Detail", 2.0)?,
                    detail_scale: float_or(self, "Detail Scale", 1.0)?,
                    detail_roughness: float_or(self, "Detail Roughness", 0.5)?,
                    phase: float_or(self, "Phase Offset", 0.0)?,
                })
            }
            "ShaderNodeFloatCurve" => {
                let curve = Rc::new(FloatCurve::from_node(self.file, node.old)?);
                let factor = self.field(frame, index, &["Factor"])?;
                let value = self.field(frame, index, &["Value"])?;
                field(Field::FloatCurve {
                    curve,
                    factor,
                    value,
                })
            }
            "ShaderNodeValToRGB" => {
                let band = node
                    .color_ramp
                    .as_deref()
                    .context("missing ColorRamp storage")?;
                let ramp = Rc::new(PreparedRamp::new(band));
                let fac = self.field(frame, index, &["Fac"])?;
                field(Field::ColorRamp {
                    ramp,
                    fac,
                    alpha_only: named(out, "Alpha"),
                })
            }
            "ShaderNodeVectorRotate" => {
                let vector = self.field(frame, index, &["Vector"])?;
                let center = self.field(frame, index, &["Center"])?;
                let axis = self.field(frame, index, &["Axis"])?;
                let angle = self.field(frame, index, &["Angle"])?;
                let rotation = self.field(frame, index, &["Rotation"])?;
                field(Field::VectorRotate {
                    rot_type: i32::from(node.custom1),
                    invert: node.custom2 != 0,
                    vector,
                    center,
                    axis,
                    angle,
                    rotation,
                })
            }

            // === Rotation & Matrix Function Nodes ===
            "FunctionNodeEulerToRotation" => {
                let e = self.const_vec3(frame, index, &["Euler"])?;
                Ok(Value::Rotation(Quat::from_euler(EulerRot::XYZ, e[0], e[1], e[2])))
            }
            "FunctionNodeRotationToEuler" => {
                let q = self.const_rot(frame, index, &["Rotation"])?;
                let (x, y, z) = q.to_euler(EulerRot::XYZ);
                field(Field::Const(Scalar::Vector([x, y, z])))
            }
            "FunctionNodeAxisAngleToRotation" => {
                let ax = Vec3::from_array(self.const_vec3(frame, index, &["Axis"])?);
                let ang = self.const_f32(frame, index, &["Angle"])?;
                let q = if ax.length_squared() > 1e-12 {
                    Quat::from_axis_angle(ax.normalize(), ang)
                } else {
                    Quat::IDENTITY
                };
                Ok(Value::Rotation(q))
            }
            "FunctionNodeRotateRotation" => {
                let r = self.const_rot(frame, index, &["Rotation"])?;
                let by = self.const_rot(frame, index, &["Rotate By"])?;
                let q = if node.custom1 == 1 { r * by } else { by * r };
                Ok(Value::Rotation(q))
            }
            "FunctionNodeInvertRotation" => {
                Ok(Value::Rotation(self.const_rot(frame, index, &["Rotation"])?.inverse()))
            }
            "FunctionNodeAlignRotationToVector" => {
                let r = self.const_rot(frame, index, &["Rotation"])?;
                let fac = self.const_f32(frame, index, &["Factor"])?.clamp(0.0, 1.0);
                let target = Vec3::from_array(self.const_vec3(frame, index, &["Vector"])?);
                if target.length_squared() < 1e-12 {
                    return Ok(Value::Rotation(r));
                }
                let local_axis = match node.custom1 {
                    0 => Vec3::X,
                    1 => Vec3::Y,
                    _ => Vec3::Z,
                };
                let cur = r * local_axis;
                let delta = Quat::from_rotation_arc(cur, target.normalize());
                Ok(Value::Rotation(r.slerp(delta * r, fac)))
            }
            "FunctionNodeCombineTransform" => {
                let t = Vec3::from_array(self.const_vec3(frame, index, &["Translation"])?);
                let r = self.const_rot(frame, index, &["Rotation"])?;
                let s = Vec3::from_array(self.const_vec3(frame, index, &["Scale"])?);
                Ok(Value::Matrix(Mat4::from_scale_rotation_translation(s, r, t)))
            }
            "FunctionNodeSeparateTransform" => {
                let m = self.const_mat(frame, index, &["Transform"])?;
                let (s, r, t) = m.to_scale_rotation_translation();
                if named(out, "Translation") {
                    field(Field::Const(Scalar::Vector(t.to_array())))
                } else if named(out, "Rotation") {
                    Ok(Value::Rotation(r))
                } else {
                    field(Field::Const(Scalar::Vector(s.to_array())))
                }
            }
            "FunctionNodeTransformPoint" => {
                let mat = self.const_mat(frame, index, &["Transform"])?;
                let vector = self.field(frame, index, &["Vector"])?;
                field(Field::TransformVec {
                    mat,
                    is_direction: false,
                    vector,
                })
            }
            "FunctionNodeTransformDirection" => {
                let mat = self.const_mat(frame, index, &["Transform"])?;
                let vector = self.field(frame, index, &["Direction"])?;
                field(Field::TransformVec {
                    mat,
                    is_direction: true,
                    vector,
                })
            }
            "FunctionNodeMatrixMultiply" => {
                let a = self.const_mat(frame, index, &["Matrix"])?;
                let b = self.const_mat(frame, index, &["Matrix_001"])?;
                Ok(Value::Matrix(a * b))
            }
            "FunctionNodeInvertMatrix" => {
                let m = self.const_mat(frame, index, &["Matrix"])?;
                let inv_ok = m.determinant().abs() > 1e-12;
                if named(out, "Invertible") {
                    field(Field::Const(Scalar::Bool(inv_ok)))
                } else if inv_ok {
                    Ok(Value::Matrix(m.inverse()))
                } else {
                    Ok(Value::Matrix(Mat4::IDENTITY))
                }
            }

            // === Input & Field Evaluation Nodes ===
            "GeometryNodeInputID" => field(Field::IdOrIndex),
            "GeometryNodeInputSceneTime" => {
                let v = if named(out, "Seconds") {
                    self.timing.current_frame / self.timing.fps.max(1e-6)
                } else {
                    self.timing.current_frame
                };
                field(Field::Const(Scalar::Float(v)))
            }
            "GeometryNodeInputShadeSmooth" => field(Field::ShadeSmooth),
            "GeometryNodeInputEdgeSmooth" => field(Field::EdgeSmooth),
            "GeometryNodeInputMeshEdgeAngle" => field(Field::EdgeAngle {
                signed: named(out, "Signed Angle"),
            }),
            "GeometryNodeInputMeshFaceArea" => field(Field::FaceArea),
            "GeometryNodeInputMeshIsland" => field(Field::MeshIsland {
                count_only: named(out, "Island Count"),
            }),
            "GeometryNodeInputMaterialIndex" => field(Field::MaterialIndex),
            "GeometryNodeSplineParameter" => {
                if named(out, "Factor") {
                    field(Field::SplineFactor)
                } else if named(out, "Length") {
                    field(Field::SplineLengthParam)
                } else {
                    field(Field::SplineIndex)
                }
            }
            "GeometryNodeSplineLength" => {
                if named(out, "Point Count") {
                    field(Field::SplinePointCount)
                } else {
                    field(Field::SplineTotalLength)
                }
            }
            "GeometryNodeCurveLength" => {
                let total = match self.geo(frame, index, &["Curve"])? {
                    Some(g) => g
                        .curves
                        .as_ref()
                        .map_or(0.0, |c| c.evaluate_all().iter().map(|s| s.total_length).sum()),
                    None => 0.0,
                };
                field(Field::Const(Scalar::Float(total)))
            }
            "GeometryNodeInputTangent" => field(Field::CurveTangent),
            "GeometryNodeInputRadius" => field(Field::CurveRadius),
            "GeometryNodeInputCurveTilt" => field(Field::CurveTilt),
            "GeometryNodeInputSplineCyclic" => field(Field::SplineCyclic),
            "GeometryNodeInputSplineResolution" => field(Field::SplineResolution),
            "GeometryNodeCurveEndpointSelection" => field(Field::EndpointSelection {
                start: self.field(frame, index, &["Start Size"])?,
                end: self.field(frame, index, &["End Size"])?,
            }),
            "GeometryNodeCurveOfPoint" => field(Field::CurveOfPoint {
                point_index: self.field_or(frame, index, "Point Index", Field::Index)?,
                index_in_curve: named(out, "Index in Curve"),
            }),
            "GeometryNodePointsOfCurve" => field(Field::PointsOfCurve {
                curve_index: self.field_or(frame, index, "Curve Index", Field::Index)?,
                sort_index: self.field(frame, index, &["Sort Index"])?,
                total: named(out, "Total"),
            }),
            "GeometryNodeSampleCurve" => {
                let mode = self.storage_int(node, "NodeGeometryCurveSample", "mode")?;
                let value_kind = cd_data_type_to_kind(self.storage_int(
                    node,
                    "NodeGeometryCurveSample",
                    "data_type",
                )?)
                .unwrap_or(Kind::Float);
                let out_kind = if named(out, "Position") {
                    SampleCurveOut::Position
                } else if named(out, "Tangent") {
                    SampleCurveOut::Tangent
                } else if named(out, "Normal") {
                    SampleCurveOut::Normal
                } else {
                    SampleCurveOut::Value
                };
                let curves_geo = self.geo(frame, index, &["Curves"])?;
                let param = if mode == 1 {
                    self.field(frame, index, &["Length"])?
                } else {
                    self.field(frame, index, &["Factor"])?
                };
                let curve_index = self.field(frame, index, &["Curve Index"])?;
                let (evals, values) = match &curves_geo {
                    Some(g) if g.curves.is_some() => {
                        let c = g.curves.as_ref().unwrap();
                        let ev = Rc::new(c.evaluate_all());
                        let vals = if out_kind == SampleCurveOut::Value {
                            let vf = convert(self.field(frame, index, &["Value"])?, value_kind);
                            Some(evaluate_field(g, Domain::Point, &vf, self.remaining)?)
                        } else {
                            None
                        };
                        (ev, vals)
                    }
                    _ => (Rc::new(Vec::new()), None),
                };
                field(Field::SampleCurve {
                    evals,
                    values,
                    value_kind,
                    by_length: mode == 1,
                    out: out_kind,
                    param,
                    curve_index,
                })
            }
            "GeometryNodeRaycast" => {
                let attr_kind = cd_data_type_to_kind(self.storage_int(
                    node,
                    "NodeGeometryRaycast",
                    "data_type",
                )?)
                .unwrap_or(Kind::Float);
                let nearest = self.menu_input(frame, index, &["Interpolation"]).unwrap_or(0) == 1;
                let out_kind = if named(out, "Is Hit") {
                    RaycastOut::IsHit
                } else if named(out, "Hit Position") {
                    RaycastOut::HitPosition
                } else if named(out, "Hit Normal") {
                    RaycastOut::HitNormal
                } else if named(out, "Hit Distance") {
                    RaycastOut::HitDistance
                } else {
                    RaycastOut::Attribute
                };
                let target = self.geo(frame, index, &["Target Geometry"])?;
                let source = self.field_or(frame, index, "Source Position", Field::Position)?;
                let direction = self.field(frame, index, &["Ray Direction"])?;
                let length = self.field(frame, index, &["Ray Length"])?;
                let (stree, attr_values) = match &target {
                    Some(g) if !g.positions.is_empty() && g.face_count() > 0 => {
                        let t = self.surface_tree(g).ok();
                        let av = if out_kind == RaycastOut::Attribute {
                            let af = convert(self.field(frame, index, &["Attribute"])?, attr_kind);
                            Some(evaluate_field(g, Domain::Point, &af, self.remaining)?)
                        } else {
                            None
                        };
                        (t, av)
                    }
                    _ => (None, None),
                };
                field(Field::Raycast {
                    tree: stree,
                    attr_values,
                    attr_kind,
                    nearest,
                    out: out_kind,
                    source,
                    direction,
                    length,
                })
            }
            "GeometryNodeAccumulateField" => {
                let kind = cd_data_type_to_kind(self.storage_int(
                    node,
                    "NodeAccumulateField",
                    "data_type",
                )?)?;
                let domain = attr_domain_from_i64(self.storage_int(
                    node,
                    "NodeAccumulateField",
                    "domain",
                )?)?;
                let out_kind = if named(out, "Leading") {
                    AccumOut::Leading
                } else if named(out, "Trailing") {
                    AccumOut::Trailing
                } else {
                    AccumOut::Total
                };
                let value = convert(self.field(frame, index, &["Value"])?, kind);
                let group_index = convert(self.field(frame, index, &["Group Index"])?, Kind::Int);
                field(Field::Accumulate {
                    kind,
                    domain,
                    out: out_kind,
                    value,
                    group_index,
                })
            }
            "GeometryNodeFieldAtIndex" => {
                let domain = attr_domain_from_i64(i64::from(node.custom1))?;
                let kind = cd_data_type_to_kind(i64::from(node.custom2))?;
                let value = convert(self.field(frame, index, &["Value"])?, kind);
                let idx = convert(self.field(frame, index, &["Index"])?, Kind::Int);
                field(Field::AtIndex {
                    domain,
                    value,
                    index: idx,
                })
            }
            "GeometryNodeFieldOnDomain" => {
                let domain = attr_domain_from_i64(i64::from(node.custom1))?;
                let kind = cd_data_type_to_kind(i64::from(node.custom2))?;
                let value = convert(self.field(frame, index, &["Value"])?, kind);
                field(Field::OnDomain { domain, value })
            }
            "GeometryNodeCaptureAttribute" => {
                let domain = attr_domain_from_i64(self.storage_int(
                    node,
                    "NodeGeometryAttributeCapture",
                    "domain",
                )?)?;
                let out_val_socks: Vec<&Socket> = node
                    .outputs
                    .iter()
                    .filter(|s| {
                        s.idname != "NodeSocketVirtual"
                            && s.identifier != "Geometry"
                            && s.identifier != "Selection"
                    })
                    .collect();
                let in_val_socks: Vec<&Socket> = node
                    .inputs
                    .iter()
                    .filter(|s| {
                        s.idname != "NodeSocketVirtual"
                            && s.identifier != "Geometry"
                            && s.identifier != "Selection"
                    })
                    .collect();
                if named(out, "Selection") {
                    return field(Field::Attribute(anonymous("Selection"), Kind::Bool));
                }
                if !named(out, "Geometry") {
                    let k = socket_kind(out).context("unsupported capture attribute type")?;
                    return field(Field::Attribute(anonymous(&out.identifier), k));
                }
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let sel_field = find_input(node, &["Selection"])
                    .ok()
                    .map(|_| self.field(frame, index, &["Selection"]))
                    .transpose()?;
                let sel = match &sel_field {
                    Some(sf) => self.eval_bools(&geo, domain, sf)?,
                    None => vec![true; geo.domain_size(domain)],
                };
                let mut captured_cols = Vec::with_capacity(in_val_socks.len());
                for (isock, osock) in in_val_socks.iter().zip(&out_val_socks) {
                    let Some(k) = socket_kind(osock) else { continue };
                    let f = match self.input(frame, index, isock)? {
                        Value::Field(f) => convert(f, k),
                        _ => continue,
                    };
                    let data = evaluate_field(&geo, domain, &f, self.remaining)?;
                    let masked = if sel.iter().all(|&b| b) {
                        (*data).clone()
                    } else {
                        let zeros = Data::zeros(k, data.len());
                        select(&sel, &data, &zeros)
                    };
                    captured_cols.push((anonymous(&osock.identifier), masked));
                }
                let mut out_geo = self.copy(&geo)?;
                set_geo_attr(
                    &mut out_geo,
                    &anonymous("Selection"),
                    domain,
                    Data::Bool(sel),
                    Storage::Array,
                );
                for (name, data) in captured_cols {
                    set_geo_attr(&mut out_geo, &name, domain, data, Storage::Array);
                }
                done(out_geo)
            }
            "GeometryNodeRemoveAttribute" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let mode = self.menu_input(frame, index, &["Pattern Mode"]).unwrap_or(0);
                let pat = self.text(frame, index, "Name")?;
                let mut out_geo = self.copy(&geo)?;
                let keep = |n: &str| {
                    if n.starts_with('.') {
                        return true;
                    }
                    if mode == 1 {
                        !gn_mesh_ops::wildcard_match(&pat, n)
                    } else {
                        n != pat
                    }
                };
                out_geo.attrs.retain(|a| keep(&a.name));
                if let Some(c) = &mut out_geo.curves {
                    c.attrs.retain(|a| keep(&a.name));
                }
                if let Some(inst) = &mut out_geo.instances {
                    inst.attrs.retain(|a| keep(&a.name));
                }
                done(out_geo)
            }
            "GeometryNodeAttributeStatistic" => {
                let kind = cd_data_type_to_kind(i64::from(node.custom1))?;
                let domain = attr_domain_from_i64(i64::from(node.custom2))?;
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return field(Field::Const(if kind == Kind::Vector {
                        Scalar::Vector([0.0; 3])
                    } else {
                        Scalar::Float(0.0)
                    }));
                };
                let sel_f = self.field(frame, index, &["Selection"])?;
                let attr_f = convert(self.field(frame, index, &["Attribute"])?, kind);
                let sel = self.eval_bools(&geo, domain, &sel_f)?;
                let stat_1d = |mut vals: Vec<f32>| -> f32 {
                    if vals.is_empty() {
                        return 0.0;
                    }
                    let n = vals.len() as f32;
                    let sum: f32 = vals.iter().sum();
                    let mean = sum / n;
                    let mn = vals.iter().copied().fold(f32::INFINITY, f32::min);
                    let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
                    if named(out, "Mean") {
                        mean
                    } else if named(out, "Sum") {
                        sum
                    } else if named(out, "Min") {
                        mn
                    } else if named(out, "Max") {
                        mx
                    } else if named(out, "Range") {
                        mx - mn
                    } else if named(out, "Variance") {
                        var
                    } else if named(out, "Standard Deviation") {
                        var.sqrt()
                    } else {
                        vals.sort_by(|a, b| a.total_cmp(b));
                        let m = vals.len() / 2;
                        if vals.len() % 2 == 1 {
                            vals[m]
                        } else {
                            0.5 * (vals[m - 1] + vals[m])
                        }
                    }
                };
                if kind == Kind::Vector {
                    let vs = self.eval_vecs(&geo, domain, &attr_f)?;
                    let res = std::array::from_fn(|k| {
                        let col: Vec<f32> = vs
                            .iter()
                            .enumerate()
                            .filter_map(|(i, v)| sel[i].then_some(v[k]))
                            .collect();
                        stat_1d(col)
                    });
                    field(Field::Const(Scalar::Vector(res)))
                } else {
                    let vs = self.eval_floats(&geo, domain, &attr_f)?;
                    let col: Vec<f32> = vs
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, v)| sel[i].then_some(v))
                        .collect();
                    field(Field::Const(Scalar::Float(stat_1d(col))))
                }
            }
            "GeometryNodeSetID" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let sel_f = self.field(frame, index, &["Selection"])?;
                let id_f = self.field_or(frame, index, "ID", Field::Index)?;
                let sel = self.eval_bools(&geo, Domain::Point, &sel_f)?;
                let ids = self.eval_ints(&geo, Domain::Point, &id_f)?;
                let mut out_geo = self.copy(&geo)?;
                let mut cur = match out_geo.attr("id") {
                    Some(a) if a.domain == Domain::Point => match a.data.convert(Kind::Int) {
                        Data::Int(v) => v,
                        _ => (0..ids.len() as i32).collect(),
                    },
                    _ => (0..ids.len() as i32).collect(),
                };
                for i in 0..cur.len().min(ids.len()) {
                    if sel[i] {
                        cur[i] = ids[i];
                    }
                }
                set_geo_attr(&mut out_geo, "id", Domain::Point, Data::Int(cur), Storage::Array);
                done(out_geo)
            }
            "GeometryNodeSetMaterialIndex" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let sel_f = self.field(frame, index, &["Selection"])?;
                let mi_f = self.field(frame, index, &["Material Index"])?;
                let sel = self.eval_bools(&geo, Domain::Face, &sel_f)?;
                let mis = self.eval_ints(&geo, Domain::Face, &mi_f)?;
                let mut out_geo = self.copy(&geo)?;
                let mut cur = match out_geo.attr("material_index") {
                    Some(a) if a.domain == Domain::Face => match &a.data {
                        Data::Int(v) => v.clone(),
                        _ => vec![0; out_geo.face_count()],
                    },
                    _ => vec![0; out_geo.face_count()],
                };
                for i in 0..cur.len() {
                    if sel[i] {
                        cur[i] = mis[i].max(0);
                    }
                }
                out_geo.set_attr("material_index", Domain::Face, Data::Int(cur), Storage::Array);
                done(out_geo)
            }

            // === Mesh Operations & Primitives ===
            "GeometryNodeTransform" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let mode = self.menu_input(frame, index, &["Mode"]).unwrap_or(0);
                let mat = if mode == 1 {
                    self.const_mat(frame, index, &["Transform"])?
                } else {
                    let t = Vec3::from_array(self.const_vec3(frame, index, &["Translation"])?);
                    let r = self.const_rot(frame, index, &["Rotation"])?;
                    let s = Vec3::from_array(self.const_vec3(frame, index, &["Scale"])?);
                    Mat4::from_scale_rotation_translation(s, r, t)
                };
                let mut out_geo = self.copy(&geo)?;
                gn_mesh_ops::transform_geo(&mut out_geo, mat);
                done(out_geo)
            }
            "GeometryNodeSplitEdges" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let sel_f = self.field(frame, index, &["Selection"])?;
                let sel = self.eval_bools(&geo, Domain::Edge, &sel_f)?;
                done(gn_mesh_ops::split_edges(&geo, &sel)?)
            }
            "GeometryNodeDualMesh" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let keep = self.const_bool(frame, index, &["Keep Boundaries"])?;
                done(gn_mesh_ops::dual_mesh(&geo, keep)?)
            }
            "GeometryNodeScaleElements" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let domain = attr_domain_from_i64(i64::from(node.custom1))?;
                let sel_f = self.field(frame, index, &["Selection"])?;
                let sc_f = self.field(frame, index, &["Scale"])?;
                let ctr_f = self.field_or(frame, index, "Center", Field::Position)?;
                let mode = self.menu_input(frame, index, &["Scale Mode"]).unwrap_or(0);
                let ax_f = self.field(frame, index, &["Axis"])?;
                let sel = self.eval_bools(&geo, domain, &sel_f)?;
                let sc = self.eval_floats(&geo, domain, &sc_f)?;
                let ctr = self.eval_vecs(&geo, domain, &ctr_f)?;
                let ax = self.eval_vecs(&geo, domain, &ax_f)?;
                let mut out_geo = self.copy(&geo)?;
                gn_mesh_ops::scale_elements(&mut out_geo, domain, &sel, &sc, &ctr, mode == 1, &ax)?;
                done(out_geo)
            }
            "GeometryNodeMeshBoolean" => {
                if named(out, "Intersecting Edges") {
                    return field(Field::Const(Scalar::Bool(false)));
                }
                let op = i32::from(node.custom1);
                let m1 = if op == 2 {
                    self.geo(frame, index, &["Mesh 1"])?
                } else {
                    None
                };
                let m2_vals = self.multi_inputs(frame, index, &["Mesh 2"])?;
                let m2_rcs: Vec<Rc<Geo>> = m2_vals
                    .into_iter()
                    .filter_map(|v| match v {
                        Value::Geo(Some(g)) => Some(g),
                        _ => None,
                    })
                    .collect();
                let m2_refs: Vec<&Geo> = m2_rcs.iter().map(|g| &**g).collect();
                let res = gn_mesh_ops::mesh_boolean(op, m1.as_deref(), &m2_refs)?;
                if res.positions.is_empty() {
                    Ok(Value::Geo(None))
                } else {
                    done(res)
                }
            }
            "GeometryNodeTriangulate" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let sel_f = self.field(frame, index, &["Selection"])?;
                let sel = self.eval_bools(&geo, Domain::Face, &sel_f)?;
                done(gn_mesh_ops::triangulate_mesh(&geo, &sel)?)
            }
            "GeometryNodeDuplicateElements" => {
                let dup_name = anonymous("Duplicate Index");
                if named(out, "Duplicate Index") {
                    return field(Field::Attribute(dup_name, Kind::Int));
                }
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                let domain = attr_domain_from_i64(self.storage_int(
                    node,
                    "NodeGeometryDuplicateElements",
                    "domain",
                )?)?;
                let sel_f = self.field(frame, index, &["Selection"])?;
                let amt_f = self.field(frame, index, &["Amount"])?;
                let sel = self.eval_bools(&geo, domain, &sel_f)?;
                let amt = self.eval_ints(&geo, domain, &amt_f)?;
                done(gn_mesh_ops::duplicate_elements(
                    &geo,
                    domain,
                    &sel,
                    &amt,
                    &dup_name,
                    self.remaining,
                )?)
            }
            "GeometryNodeBoundBox" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return if named(out, "Bounding Box") {
                        Ok(Value::Geo(None))
                    } else {
                        field(Field::Const(Scalar::Vector([0.0; 3])))
                    };
                };
                let use_r = self.const_bool(frame, index, &["Use Radius"]).unwrap_or(true);
                let (bgeo, mn, mx) = gn_mesh_ops::bound_box(&geo, use_r)?;
                if named(out, "Min") {
                    field(Field::Const(Scalar::Vector(mn)))
                } else if named(out, "Max") {
                    field(Field::Const(Scalar::Vector(mx)))
                } else {
                    done(bgeo)
                }
            }
            "GeometryNodeSeparateComponents" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                if named(out, "Mesh") {
                    if geo.cloud || geo.positions.is_empty() {
                        Ok(Value::Geo(None))
                    } else {
                        let mut m = (*geo).clone();
                        m.curves = None;
                        m.volume = None;
                        m.instances = None;
                        done(m)
                    }
                } else if named(out, "Curve") {
                    match &geo.curves {
                        Some(c) if !c.is_empty() => done(gn_mesh_ops::geo_from_curves(c.clone())),
                        _ => Ok(Value::Geo(None)),
                    }
                } else if named(out, "Point Cloud") {
                    if geo.cloud && !geo.positions.is_empty() {
                        let mut p = (*geo).clone();
                        p.curves = None;
                        p.volume = None;
                        p.instances = None;
                        done(p)
                    } else {
                        Ok(Value::Geo(None))
                    }
                } else if named(out, "Volume") {
                    match &geo.volume {
                        Some(v) if !v.grids.is_empty() => done(Geo {
                            volume: Some(v.clone()),
                            complete: true,
                            ..Geo::default()
                        }),
                        _ => Ok(Value::Geo(None)),
                    }
                } else if named(out, "Instances") {
                    match &geo.instances {
                        Some(i) if !i.handles.is_empty() => done(Geo {
                            instances: Some(i.clone()),
                            complete: true,
                            ..Geo::default()
                        }),
                        _ => Ok(Value::Geo(None)),
                    }
                } else {
                    Ok(Value::Geo(None))
                }
            }
            "GeometryNodeSetMeshNormal" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let mode = i32::from(node.custom1);
                let mut out_geo = self.copy(&geo)?;
                if mode == 0 {
                    // SHARPNESS
                    let rem = self.const_bool(frame, index, &["Remove Custom"]).unwrap_or(false);
                    if rem {
                        out_geo.custom_normals = false;
                        out_geo.attrs.retain(|a| a.name != CUSTOM_NORMAL_ATTR);
                    }
                    if let Ok(ef) = self.field(frame, index, &["Edge Sharpness"]) {
                        let es = self.eval_bools(&geo, Domain::Edge, &ef)?;
                        out_geo.set_attr("sharp_edge", Domain::Edge, Data::Bool(es), Storage::Array);
                    }
                    if let Ok(ff) = self.field(frame, index, &["Face Sharpness"]) {
                        let fs = self.eval_bools(&geo, Domain::Face, &ff)?;
                        out_geo.set_attr("sharp_face", Domain::Face, Data::Bool(fs), Storage::Array);
                    }
                } else {
                    // FREE (1) or TANGENT_SPACE (2)
                    let domain = attr_domain_from_i64(i64::from(node.custom2))?;
                    let nf = self.field(frame, index, &["Custom Normal"])?;
                    let ns: Vec<[f32; 3]> = self
                        .eval_vecs(&geo, domain, &nf)?
                        .into_iter()
                        .map(mesh_nodes::normalize)
                        .collect();
                    out_geo.custom_normals = true;
                    out_geo.set_attr(CUSTOM_NORMAL_ATTR, domain, Data::Vector(ns), Storage::Array);
                }
                done(out_geo)
            }
            "GeometryNodeMeshCube" => {
                let uv_name = anonymous("UV Map");
                if named(out, "UV Map") {
                    return field(Field::Attribute(uv_name, Kind::Vector));
                }
                let size = self.const_vec3(frame, index, &["Size"])?;
                let vx = self.const_i32(frame, index, &["Vertices X"])?;
                let vy = self.const_i32(frame, index, &["Vertices Y"])?;
                let vz = self.const_i32(frame, index, &["Vertices Z"])?;
                done(gn_mesh_ops::mesh_cube(size, vx, vy, vz, Some(&uv_name))?)
            }
            "GeometryNodeMeshGrid" => {
                let uv_name = anonymous("UV Map");
                if named(out, "UV Map") {
                    return field(Field::Attribute(uv_name, Kind::Vector));
                }
                let sx = self.const_f32(frame, index, &["Size X"])?;
                let sy = self.const_f32(frame, index, &["Size Y"])?;
                let vx = self.const_i32(frame, index, &["Vertices X"])?;
                let vy = self.const_i32(frame, index, &["Vertices Y"])?;
                done(gn_mesh_ops::mesh_grid(sx, sy, vx, vy, Some(&uv_name)))
            }
            "GeometryNodeMeshLine" => {
                let mode = self.storage_int(node, "NodeGeometryMeshLine", "mode")?;
                let cm = self.storage_int(node, "NodeGeometryMeshLine", "count_mode")?;
                let count = self.const_i32(frame, index, &["Count"])?;
                let res = self.const_f32(frame, index, &["Resolution"])?;
                let start = self.const_vec3(frame, index, &["Start Location"])?;
                let offset = self.const_vec3(frame, index, &["Offset"])?;
                done(gn_mesh_ops::mesh_line(mode, cm, count, res, start, offset))
            }
            "GeometryNodeMeshCircle" => {
                let ft = self.storage_int(node, "NodeGeometryMeshCircle", "fill_type")?;
                let v = self.const_i32(frame, index, &["Vertices"])?;
                let r = self.const_f32(frame, index, &["Radius"])?;
                done(gn_mesh_ops::mesh_circle(v, r, ft))
            }
            "GeometryNodeMeshCylinder" => {
                if named(out, "Top") || named(out, "Side") || named(out, "Bottom") {
                    return field(Field::Attribute(anonymous(&out.name), Kind::Bool));
                }
                if named(out, "UV Map") {
                    return field(Field::Const(Scalar::Vector([0.0; 3])));
                }
                let ft = self.storage_int(node, "NodeGeometryMeshCylinder", "fill_type")?;
                let v = self.const_i32(frame, index, &["Vertices"])?;
                let ss = self.const_i32(frame, index, &["Side Segments"])?;
                let r = self.const_f32(frame, index, &["Radius"])?;
                let d = self.const_f32(frame, index, &["Depth"])?;
                done(gn_mesh_ops::mesh_cone(v, ss, r, r, d, ft, Some(&anon_prefix)))
            }
            "GeometryNodeMeshCone" => {
                if named(out, "Top") || named(out, "Side") || named(out, "Bottom") {
                    return field(Field::Attribute(anonymous(&out.name), Kind::Bool));
                }
                if named(out, "UV Map") {
                    return field(Field::Const(Scalar::Vector([0.0; 3])));
                }
                let ft = self.storage_int(node, "NodeGeometryMeshCone", "fill_type")?;
                let v = self.const_i32(frame, index, &["Vertices"])?;
                let ss = self.const_i32(frame, index, &["Side Segments"])?;
                let rt = self.const_f32(frame, index, &["Radius Top"])?;
                let rb = self.const_f32(frame, index, &["Radius Bottom"])?;
                let d = self.const_f32(frame, index, &["Depth"])?;
                done(gn_mesh_ops::mesh_cone(v, ss, rt, rb, d, ft, Some(&anon_prefix)))
            }
            "GeometryNodeMeshIcoSphere" => {
                if named(out, "UV Map") {
                    return field(Field::Const(Scalar::Vector([0.0; 3])));
                }
                let r = self.const_f32(frame, index, &["Radius"])?;
                let s = self.const_i32(frame, index, &["Subdivisions"])?;
                done(gn_mesh_ops::mesh_ico_sphere(r, s))
            }
            "GeometryNodePoints" => {
                let count = self.const_i32(frame, index, &["Count"])?.max(0) as usize;
                if count == 0 {
                    return Ok(Value::Geo(None));
                }
                charge(self.remaining, count)?;
                let dummy = Geo {
                    positions: vec![[0.0; 3]; count],
                    cloud: true,
                    complete: true,
                    ..Geo::default()
                };
                let pf = self.field(frame, index, &["Position"])?;
                let rf = self.field(frame, index, &["Radius"])?;
                let positions = self.eval_vecs(&dummy, Domain::Point, &pf)?;
                let radii = self.eval_floats(&dummy, Domain::Point, &rf)?;
                let mut g = Geo {
                    positions,
                    cloud: true,
                    complete: true,
                    ..Geo::default()
                };
                g.set_attr("radius", Domain::Point, Data::Float(radii), Storage::Array);
                done(g)
            }
            "GeometryNodeMeshToPoints" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let mode = self.storage_int(node, "NodeGeometryMeshToPoints", "mode")?;
                let domain = attr_domain_from_i64(mode)?;
                let sf = self.field(frame, index, &["Selection"])?;
                let pf = self.field_or(frame, index, "Position", Field::Position)?;
                let rf = self.field(frame, index, &["Radius"])?;
                let sel = self.eval_bools(&geo, domain, &sf)?;
                let pos = self.eval_vecs(&geo, domain, &pf)?;
                let rad = self.eval_floats(&geo, domain, &rf)?;
                let mut positions = Vec::new();
                let mut radii = Vec::new();
                for i in 0..sel.len() {
                    if sel[i] {
                        positions.push(pos[i]);
                        radii.push(rad[i]);
                    }
                }
                if positions.is_empty() {
                    return Ok(Value::Geo(None));
                }
                let mut g = Geo {
                    positions,
                    cloud: true,
                    complete: true,
                    ..Geo::default()
                };
                g.set_attr("radius", Domain::Point, Data::Float(radii), Storage::Array);
                done(g)
            }

            // === Instance Transforms ===
            "GeometryNodeTranslateInstances" => {
                let Some(geo) = self.geo(frame, index, &["Instances"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.instances.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let tf = self.field(frame, index, &["Translation"])?;
                let lf = self.field(frame, index, &["Local Space"])?;
                let sel = self.eval_bools(&geo, Domain::Instance, &sf)?;
                let tr = self.eval_vecs(&geo, Domain::Instance, &tf)?;
                let loc = self.eval_bools(&geo, Domain::Instance, &lf)?;
                let mut out_geo = self.copy(&geo)?;
                gn_mesh_ops::translate_instances(
                    out_geo.instances.as_mut().unwrap(),
                    &sel,
                    &tr,
                    &loc,
                );
                done(out_geo)
            }
            "GeometryNodeRotateInstances" => {
                let Some(geo) = self.geo(frame, index, &["Instances"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.instances.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let n = geo.domain_size(Domain::Instance);
                let sf = self.field(frame, index, &["Selection"])?;
                let pf = self.field(frame, index, &["Pivot Point"])?;
                let lf = self.field(frame, index, &["Local Space"])?;
                let rsock = find_input(node, &["Rotation"])?;
                let rots = match self.input(frame, index, rsock)? {
                    Value::Rotation(q) => vec![q; n],
                    Value::Field(f) => self
                        .eval_vecs(&geo, Domain::Instance, &f)?
                        .into_iter()
                        .map(|e| Quat::from_euler(EulerRot::XYZ, e[0], e[1], e[2]))
                        .collect(),
                    _ => bail!("expected rotation input"),
                };
                let sel = self.eval_bools(&geo, Domain::Instance, &sf)?;
                let piv = self.eval_vecs(&geo, Domain::Instance, &pf)?;
                let loc = self.eval_bools(&geo, Domain::Instance, &lf)?;
                let mut out_geo = self.copy(&geo)?;
                gn_mesh_ops::rotate_instances(
                    out_geo.instances.as_mut().unwrap(),
                    &sel,
                    &rots,
                    &piv,
                    &loc,
                );
                done(out_geo)
            }
            "GeometryNodeScaleInstances" => {
                let Some(geo) = self.geo(frame, index, &["Instances"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.instances.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let scf = self.field(frame, index, &["Scale"])?;
                let cf = self.field(frame, index, &["Center"])?;
                let lf = self.field(frame, index, &["Local Space"])?;
                let sel = self.eval_bools(&geo, Domain::Instance, &sf)?;
                let sc = self.eval_vecs(&geo, Domain::Instance, &scf)?;
                let ctr = self.eval_vecs(&geo, Domain::Instance, &cf)?;
                let loc = self.eval_bools(&geo, Domain::Instance, &lf)?;
                let mut out_geo = self.copy(&geo)?;
                gn_mesh_ops::scale_instances(
                    out_geo.instances.as_mut().unwrap(),
                    &sel,
                    &sc,
                    &ctr,
                    &loc,
                );
                done(out_geo)
            }

            // === Curves & Hair Grooming ===
            "GeometryNodeCurvePrimitiveLine" => {
                let mode = self.storage_int(node, "NodeGeometryCurvePrimitiveLine", "mode")?;
                let start = self.const_vec3(frame, index, &["Start"])?;
                let end = self.const_vec3(frame, index, &["End"])?;
                let dir = self.const_vec3(frame, index, &["Direction"])?;
                let len = self.const_f32(frame, index, &["Length"])?;
                done(gn_mesh_ops::geo_from_curves(gn_curves::curve_line(
                    mode, start, end, dir, len,
                )))
            }
            "GeometryNodeCurvePrimitiveCircle" => {
                let mode = self.storage_int(node, "NodeGeometryCurvePrimitiveCircle", "mode")?;
                let res = self.const_i32(frame, index, &["Resolution"])?;
                let rad = self.const_f32(frame, index, &["Radius"])?;
                let p1 = self.const_vec3(frame, index, &["Point 1"])?;
                let p2 = self.const_vec3(frame, index, &["Point 2"])?;
                let p3 = self.const_vec3(frame, index, &["Point 3"])?;
                let (c, center) = gn_curves::curve_circle(mode, res, rad, p1, p2, p3);
                if named(out, "Center") {
                    field(Field::Const(Scalar::Vector(center)))
                } else {
                    done(gn_mesh_ops::geo_from_curves(c))
                }
            }
            "GeometryNodeCurveStar" => {
                if named(out, "Outer Points") {
                    return field(Field::Attribute(anonymous("Outer Points"), Kind::Bool));
                }
                let points = self.const_i32(frame, index, &["Points"])?;
                let inner = self.const_f32(frame, index, &["Inner Radius"])?;
                let outer = self.const_f32(frame, index, &["Outer Radius"])?;
                let twist = self.const_f32(frame, index, &["Twist"])?;
                let name = anonymous("Outer Points");
                done(gn_mesh_ops::geo_from_curves(gn_curves::curve_star(
                    points,
                    inner,
                    outer,
                    twist,
                    Some(&name),
                )))
            }
            "GeometryNodeCurvePrimitiveBezierSegment" => {
                let mode =
                    self.storage_int(node, "NodeGeometryCurvePrimitiveBezierSegment", "mode")?;
                let res = self.const_i32(frame, index, &["Resolution"])?;
                let s = self.const_vec3(frame, index, &["Start"])?;
                let sh = self.const_vec3(frame, index, &["Start Handle"])?;
                let eh = self.const_vec3(frame, index, &["End Handle"])?;
                let e = self.const_vec3(frame, index, &["End"])?;
                done(gn_mesh_ops::geo_from_curves(
                    gn_curves::curve_bezier_segment(mode, res, s, sh, eh, e),
                ))
            }
            "GeometryNodeCurveQuadraticBezier" => {
                let res = self.const_i32(frame, index, &["Resolution"])?;
                let s = self.const_vec3(frame, index, &["Start"])?;
                let m = self.const_vec3(frame, index, &["Middle"])?;
                let e = self.const_vec3(frame, index, &["End"])?;
                done(gn_mesh_ops::geo_from_curves(
                    gn_curves::curve_quadratic_bezier(res, s, m, e),
                ))
            }
            "GeometryNodeCurveToMesh" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(None));
                };
                let prof_geo = self.geo(frame, index, &["Profile Curve"])?;
                let prof = prof_geo.as_ref().and_then(|g| g.curves.as_ref());
                let sc_f = float_or(self, "Scale", 1.0)?;
                let scales = self.eval_floats(&geo, Domain::Point, &sc_f)?;
                let fill_caps = self.const_bool(frame, index, &["Fill Caps"]).unwrap_or(false);
                let miter = self.const_bool(frame, index, &["Miter Scale"]).unwrap_or(false);
                let miter_lim = self
                    .const_f32(frame, index, &["Miter Scale Limit"])
                    .unwrap_or(2.356_194_5);
                let mesh = gn_curves::curve_to_mesh(
                    curves,
                    prof,
                    &scales,
                    fill_caps,
                    miter,
                    miter_lim,
                    self.remaining,
                )?;
                if mesh.positions.is_empty() {
                    Ok(Value::Geo(None))
                } else {
                    done(mesh)
                }
            }
            "GeometryNodeMeshToCurve" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let mode = i32::from(node.custom1);
                let dom = if mode == 1 { Domain::Face } else { Domain::Edge };
                let sf = self.field(frame, index, &["Selection"])?;
                let sel = self.eval_bools(&geo, dom, &sf)?;
                let c = gn_curves::mesh_to_curve(&geo, mode, &sel);
                if c.is_empty() {
                    Ok(Value::Geo(None))
                } else {
                    done(gn_mesh_ops::geo_from_curves(c))
                }
            }
            "GeometryNodeResampleCurve" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(Some(geo)));
                };
                let mode = self.menu_input(frame, index, &["Mode"]).unwrap_or_else(|_| {
                    self.storage_int(node, "NodeGeometryCurveResample", "mode")
                        .unwrap_or(0) as i32
                });
                let keep_last = self
                    .storage_int(node, "NodeGeometryCurveResample", "keep_last_segment")
                    .unwrap_or(1)
                    != 0;
                let sf = self.field(frame, index, &["Selection"])?;
                let cf = self.field(frame, index, &["Count"])?;
                let lf = self.field(frame, index, &["Length"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let counts = self.eval_ints(&geo, Domain::Curve, &cf)?;
                let lengths = self.eval_floats(&geo, Domain::Curve, &lf)?;
                let mut out_geo = self.copy(&geo)?;
                out_geo.curves = Some(gn_curves::resample_curve(
                    curves, &sel, mode, &counts, &lengths, keep_last,
                ));
                done(out_geo)
            }
            "GeometryNodeTrimCurve" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(Some(geo)));
                };
                let mode = self.storage_int(node, "NodeGeometryCurveTrim", "mode")?;
                let sf = self.field(frame, index, &["Selection"])?;
                let (st_id, en_id) = if mode == 1 {
                    ("Start_001", "End_001")
                } else {
                    ("Start", "End")
                };
                let st_f = self.field(frame, index, &[st_id, "Start"])?;
                let en_f = self.field(frame, index, &[en_id, "End"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let starts = self.eval_floats(&geo, Domain::Curve, &st_f)?;
                let ends = self.eval_floats(&geo, Domain::Curve, &en_f)?;
                let mut out_geo = self.copy(&geo)?;
                out_geo.curves = Some(gn_curves::trim_curve(curves, &sel, mode, &starts, &ends));
                done(out_geo)
            }
            "GeometryNodeSetCurveRadius" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let rf = self.field(frame, index, &["Radius"])?;
                let sel = self.eval_bools(&geo, Domain::Point, &sf)?;
                let rad = self.eval_floats(&geo, Domain::Point, &rf)?;
                let mut out_geo = self.copy(&geo)?;
                let c = out_geo.curves.as_mut().unwrap();
                for i in 0..c.radii.len().min(rad.len()) {
                    if sel[i] {
                        c.radii[i] = rad[i].max(0.0);
                    }
                }
                done(out_geo)
            }
            "GeometryNodeSetCurveTilt" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let tf = self.field(frame, index, &["Tilt"])?;
                let sel = self.eval_bools(&geo, Domain::Point, &sf)?;
                let tlt = self.eval_floats(&geo, Domain::Point, &tf)?;
                let mut out_geo = self.copy(&geo)?;
                let c = out_geo.curves.as_mut().unwrap();
                for i in 0..c.tilts.len().min(tlt.len()) {
                    if sel[i] {
                        c.tilts[i] = tlt[i];
                    }
                }
                done(out_geo)
            }
            "GeometryNodeCurveSplineType" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let ty = CurveType::from_i64(self.storage_int(
                    node,
                    "NodeGeometryCurveSplineType",
                    "spline_type",
                )?);
                let sf = self.field(frame, index, &["Selection"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let mut out_geo = self.copy(&geo)?;
                let c = out_geo.curves.as_mut().unwrap();
                if ty == CurveType::Bezier {
                    c.ensure_handles();
                }
                for (i, ct) in c.curve_types.iter_mut().enumerate() {
                    if sel.get(i).copied().unwrap_or(false) {
                        *ct = ty;
                    }
                }
                done(out_geo)
            }
            "GeometryNodeSetCurveNormal" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let mode = NormalMode::from_i32(self.menu_input(frame, index, &["Mode"]).unwrap_or(0));
                let sf = self.field(frame, index, &["Selection"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let custom = if mode == NormalMode::Free {
                    let nf = self.field(frame, index, &["Normal"])?;
                    Some(self.eval_vecs(&geo, Domain::Point, &nf)?)
                } else {
                    None
                };
                let mut out_geo = self.copy(&geo)?;
                let c = out_geo.curves.as_mut().unwrap();
                if let Some(cn) = custom {
                    if c.custom_normals.len() != c.positions.len() {
                        c.custom_normals = vec![[0.0, 0.0, 1.0]; c.positions.len()];
                    }
                    for ci in 0..c.curve_count() {
                        if sel.get(ci).copied().unwrap_or(false) {
                            for p in c.range(ci) {
                                c.custom_normals[p] = mesh_nodes::normalize(cn[p]);
                            }
                        }
                    }
                }
                for (ci, nm) in c.normal_modes.iter_mut().enumerate() {
                    if sel.get(ci).copied().unwrap_or(false) {
                        *nm = mode;
                    }
                }
                done(out_geo)
            }
            "GeometryNodeSetSplineCyclic" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let cf = self.field(frame, index, &["Cyclic"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let cyc = self.eval_bools(&geo, Domain::Curve, &cf)?;
                let mut out_geo = self.copy(&geo)?;
                let c = out_geo.curves.as_mut().unwrap();
                for i in 0..c.cyclic.len() {
                    if sel[i] {
                        c.cyclic[i] = cyc[i];
                    }
                }
                done(out_geo)
            }
            "GeometryNodeSetSplineResolution" => {
                let Some(geo) = self.geo(frame, index, &["Geometry"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let rf = self.field(frame, index, &["Resolution"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let res = self.eval_ints(&geo, Domain::Curve, &rf)?;
                let mut out_geo = self.copy(&geo)?;
                let c = out_geo.curves.as_mut().unwrap();
                for i in 0..c.resolution.len() {
                    if sel[i] {
                        c.resolution[i] = res[i].max(1);
                    }
                }
                done(out_geo)
            }
            "GeometryNodeReverseCurve" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                if geo.curves.is_none() {
                    return Ok(Value::Geo(Some(geo)));
                }
                let sf = self.field(frame, index, &["Selection"])?;
                let sel = self.eval_bools(&geo, Domain::Curve, &sf)?;
                let mut out_geo = self.copy(&geo)?;
                gn_curves::reverse_curve(out_geo.curves.as_mut().unwrap(), &sel);
                done(out_geo)
            }
            "GeometryNodeSubdivideCurve" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(Some(geo)));
                };
                let cf = self.field(frame, index, &["Cuts"])?;
                let cuts = self.eval_ints(&geo, Domain::Point, &cf)?;
                let mut out_geo = self.copy(&geo)?;
                out_geo.curves = Some(gn_curves::subdivide_curve(curves, &cuts));
                done(out_geo)
            }
            "GeometryNodeCurveToPoints" => {
                if named(out, "Tangent") || named(out, "Normal") {
                    return field(Field::Attribute(anonymous(&out.name), Kind::Vector));
                }
                if named(out, "Rotation") {
                    return Ok(Value::Rotation(Quat::IDENTITY));
                }
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(None));
                };
                let mode = self.storage_int(node, "NodeGeometryCurveToPoints", "mode")? as i32;
                let cf = self.field(frame, index, &["Count"])?;
                let lf = self.field(frame, index, &["Length"])?;
                let counts = self.eval_ints(&geo, Domain::Curve, &cf)?;
                let lengths = self.eval_floats(&geo, Domain::Curve, &lf)?;
                done(gn_curves::curve_to_points(
                    curves,
                    mode,
                    &counts,
                    &lengths,
                    &anon_prefix,
                ))
            }
            "GeometryNodeFillCurve" => {
                let Some(geo) = self.geo(frame, index, &["Curve"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(None));
                };
                let mode = self.menu_input(frame, index, &["Mode"]).unwrap_or(0);
                done(gn_curves::fill_curve(curves, mode)?)
            }
            "GeometryNodePointsToCurves" => {
                let Some(geo) = self.geo(frame, index, &["Points"])? else {
                    return Ok(Value::Geo(None));
                };
                let gf = self.field(frame, index, &["Curve Group ID"])?;
                let wf = self.field(frame, index, &["Weight"])?;
                let groups = self.eval_ints(&geo, Domain::Point, &gf)?;
                let weights = self.eval_floats(&geo, Domain::Point, &wf)?;
                done(gn_mesh_ops::geo_from_curves(gn_curves::points_to_curves(
                    &geo.positions,
                    &groups,
                    &weights,
                )))
            }
            "GeometryNodeInterpolateCurves" => {
                let ci_name = anonymous("Closest Index");
                let cw_name = anonymous("Closest Weight");
                if named(out, "Closest Index") {
                    return field(Field::Attribute(ci_name, Kind::Int));
                }
                if named(out, "Closest Weight") {
                    return field(Field::Attribute(cw_name, Kind::Float));
                }
                let Some(ggeo) = self.geo(frame, index, &["Guide Curves"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(guides) = &ggeo.curves else {
                    return Ok(Value::Geo(None));
                };
                let Some(pgeo) = self.geo(frame, index, &["Points"])? else {
                    return Ok(Value::Geo(None));
                };
                let guf = self.field(frame, index, &["Guide Up"])?;
                let ggf = self.field(frame, index, &["Guide Group ID"])?;
                let puf = self.field(frame, index, &["Point Up"])?;
                let pgf = self.field(frame, index, &["Point Group ID"])?;
                let max_n = self.const_i32(frame, index, &["Max Neighbors"])?;
                let gu = self.eval_vecs(&ggeo, Domain::Curve, &guf)?;
                let gg = self.eval_ints(&ggeo, Domain::Curve, &ggf)?;
                let pu = self.eval_vecs(&pgeo, Domain::Point, &puf)?;
                let pg = self.eval_ints(&pgeo, Domain::Point, &pgf)?;
                let res = gn_curves::interpolate_curves(
                    guides,
                    &gu,
                    &gg,
                    &pgeo.positions,
                    &pu,
                    &pg,
                    max_n,
                    &ci_name,
                    &cw_name,
                );
                if res.is_empty() {
                    Ok(Value::Geo(None))
                } else {
                    done(gn_mesh_ops::geo_from_curves(res))
                }
            }
            "GeometryNodeDeformCurvesOnSurface" => {
                let Some(geo) = self.geo(frame, index, &["Curves"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(curves) = &geo.curves else {
                    return Ok(Value::Geo(Some(geo)));
                };
                if curves.surface_object == 0 {
                    return Ok(Value::Geo(Some(geo)));
                }
                let mut out_geo = self.copy(&geo)?;
                if let Some(surf_obj) = self.file.get(curves.surface_object)
                    && let Ok(rest_mesh) = self.file.mesh(surf_obj.ptr("data"))
                {
                    let uv_slice = rest_mesh
                        .uv_maps
                        .iter()
                        .find(|u| u.name == curves.surface_uv_map)
                        .map(|u| u.values.as_ref())
                        .unwrap_or(rest_mesh.uvs.as_ref());
                    let deformed_pos = self
                        .context
                        .and_then(|ctx| ctx.skins.get(&curves.surface_object))
                        .cloned()
                        .unwrap_or_else(|| rest_mesh.positions.clone());
                    gn_curves::deform_curves_on_surface(
                        out_geo.curves.as_mut().unwrap(),
                        &rest_mesh.positions,
                        &deformed_pos,
                        &rest_mesh.corner_verts,
                        &rest_mesh.face_offsets,
                        uv_slice,
                    );
                }
                done(out_geo)
            }

            // === Volumes, SDF & Grids ===
            "GeometryNodeMeshToVolume" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Geo(None));
                };
                let density = self.const_f32(frame, index, &["Density"])?;
                let mode = self.menu_input(frame, index, &["Resolution Mode"]).unwrap_or(0);
                let vs = self.const_f32(frame, index, &["Voxel Size"])?;
                let va = self.const_f32(frame, index, &["Voxel Amount"])?;
                let band = self.const_f32(frame, index, &["Interior Band Width"])?;
                let vol = gn_volume::mesh_to_volume(
                    &geo,
                    density,
                    mode,
                    vs,
                    va,
                    band,
                    self.remaining,
                )?;
                done(Geo {
                    volume: Some(vol),
                    complete: true,
                    ..Geo::default()
                })
            }
            "GeometryNodePointsToVolume" => {
                let Some(geo) = self.geo(frame, index, &["Points"])? else {
                    return Ok(Value::Geo(None));
                };
                let density = self.const_f32(frame, index, &["Density"])?;
                let mode = self.menu_input(frame, index, &["Resolution Mode"]).unwrap_or(0);
                let vs = self.const_f32(frame, index, &["Voxel Size"])?;
                let va = self.const_f32(frame, index, &["Voxel Amount"])?;
                let rf = self.field(frame, index, &["Radius"])?;
                let radii = self.eval_floats(&geo, Domain::Point, &rf)?;
                let vol = gn_volume::points_to_volume(
                    &geo.positions,
                    &radii,
                    density,
                    mode,
                    vs,
                    va,
                    self.remaining,
                )?;
                done(Geo {
                    volume: Some(vol),
                    complete: true,
                    ..Geo::default()
                })
            }
            "GeometryNodeVolumeToMesh" => {
                let Some(geo) = self.geo(frame, index, &["Volume"])? else {
                    return Ok(Value::Geo(None));
                };
                let Some(vol) = &geo.volume else {
                    return Ok(Value::Geo(None));
                };
                let mode = self.menu_input(frame, index, &["Resolution Mode"]).unwrap_or(0);
                let vs = self.const_f32(frame, index, &["Voxel Size"])?;
                let va = self.const_f32(frame, index, &["Voxel Amount"])?;
                let thresh = self.const_f32(frame, index, &["Threshold"])?;
                let adapt = self.const_f32(frame, index, &["Adaptivity"])?;
                let mesh =
                    gn_volume::volume_to_mesh(vol, mode, vs, va, thresh, adapt, self.remaining)?;
                if mesh.positions.is_empty() {
                    Ok(Value::Geo(None))
                } else {
                    done(mesh)
                }
            }
            "GeometryNodeVolumeCube" => {
                let df = self.field(frame, index, &["Density"])?;
                let bg = self.const_f32(frame, index, &["Background"])?;
                let mn = self.const_vec3(frame, index, &["Min"])?;
                let mx = self.const_vec3(frame, index, &["Max"])?;
                let rx = self.const_i32(frame, index, &["Resolution X"])?.max(2) as usize;
                let ry = self.const_i32(frame, index, &["Resolution Y"])?.max(2) as usize;
                let rz = self.const_i32(frame, index, &["Resolution Z"])?.max(2) as usize;
                let (coords, transform) =
                    gn_volume::volume_cube_coords(mn, mx, [rx, ry, rz], self.remaining)?;
                let sample_geo = Geo {
                    positions: coords,
                    cloud: true,
                    complete: true,
                    ..Geo::default()
                };
                let values = self.eval_floats(&sample_geo, Domain::Point, &df)?;
                let active = values.iter().map(|&v| (v - bg).abs() > 1e-7).collect();
                let grid = FloatGrid {
                    dims: [rx, ry, rz],
                    origin_ijk: [0, 0, 0],
                    transform,
                    background: bg,
                    is_sdf: false,
                    values,
                    active,
                };
                done(Geo {
                    volume: Some(VolumeGeo::single("density", grid)),
                    complete: true,
                    ..Geo::default()
                })
            }
            "GeometryNodeMeshToSDFGrid" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Grid(None));
                };
                let vs = self.const_f32(frame, index, &["Voxel Size"])?;
                let bw = self.const_i32(frame, index, &["Band Width"])?;
                let g = gn_volume::mesh_to_sdf_grid(&geo, vs, bw, self.remaining)?;
                Ok(Value::Grid(Some(Rc::new(g))))
            }
            "GeometryNodeMeshToDensityGrid" => {
                let Some(geo) = self.geo(frame, index, &["Mesh"])? else {
                    return Ok(Value::Grid(None));
                };
                let d = self.const_f32(frame, index, &["Density"])?;
                let vs = self.const_f32(frame, index, &["Voxel Size"])?;
                let gw = self.const_f32(frame, index, &["Gradient Width"])?;
                let g = gn_volume::mesh_to_density_grid(&geo, d, vs, gw, self.remaining)?;
                Ok(Value::Grid(Some(Rc::new(g))))
            }
            "GeometryNodePointsToSDFGrid" => {
                let Some(geo) = self.geo(frame, index, &["Points"])? else {
                    return Ok(Value::Grid(None));
                };
                let rf = self.field(frame, index, &["Radius"])?;
                let radii = self.eval_floats(&geo, Domain::Point, &rf)?;
                let vs = self.const_f32(frame, index, &["Voxel Size"])?;
                let g = gn_volume::points_to_sdf_grid(&geo.positions, &radii, vs, self.remaining)?;
                Ok(Value::Grid(Some(Rc::new(g))))
            }
            "GeometryNodeGridToMesh" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Geo(None));
                };
                let thresh = self.const_f32(frame, index, &["Threshold"])?;
                let adapt = self.const_f32(frame, index, &["Adaptivity"])?;
                let mesh = gn_volume::grid_to_mesh(&grid, thresh, adapt, self.remaining)?;
                if mesh.positions.is_empty() {
                    Ok(Value::Geo(None))
                } else {
                    done(mesh)
                }
            }
            "GeometryNodeGridToPoints" => {
                if !named(out, "Points") {
                    let k = socket_kind(out).unwrap_or(Kind::Float);
                    return field(Field::Attribute(anonymous(&out.name), k));
                }
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Geo(None));
                };
                done(gn_volume::grid_to_points(&grid, &anon_prefix, self.remaining)?)
            }
            "GeometryNodeSetGridBackground" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let bg = self.const_f32(frame, index, &["Background"])?;
                let upd = self
                    .const_bool(frame, index, &["Update Inactive"])
                    .unwrap_or(false);
                Ok(Value::Grid(Some(Rc::new(gn_volume::set_grid_background(
                    &grid, bg, upd,
                )))))
            }
            "GeometryNodeSetGridTransform" => {
                let mat = self.const_mat(frame, index, &["Transform"])?;
                let valid = mat.determinant().abs() > 1e-12;
                if named(out, "Is Valid") {
                    return field(Field::Const(Scalar::Bool(valid)));
                }
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let mut g = (*grid).clone();
                if valid {
                    g.transform = mat;
                }
                Ok(Value::Grid(Some(Rc::new(g))))
            }
            "GeometryNodeGridInfo" => {
                let grid = self.grid_input(frame, index, &["Grid"])?;
                if named(out, "Transform") {
                    Ok(Value::Matrix(grid.map_or(Mat4::IDENTITY, |g| g.transform)))
                } else {
                    field(Field::Const(Scalar::Float(
                        grid.map_or(0.0, |g| g.background),
                    )))
                }
            }
            "GeometryNodeGetNamedGrid" => {
                let geo = self.geo(frame, index, &["Volume"])?;
                let name = self.text(frame, index, "Name")?;
                let remove = self.const_bool(frame, index, &["Remove"]).unwrap_or(false);
                if named(out, "Grid") {
                    let g = geo
                        .as_ref()
                        .and_then(|gg| gg.volume.as_ref())
                        .and_then(|v| v.get(&name));
                    Ok(Value::Grid(g))
                } else if let Some(gg) = geo {
                    if remove {
                        let mut copy = self.copy(&gg)?;
                        if let Some(v) = &mut copy.volume {
                            v.remove(&name);
                        }
                        done(copy)
                    } else {
                        Ok(Value::Geo(Some(gg)))
                    }
                } else {
                    Ok(Value::Geo(None))
                }
            }
            "GeometryNodeStoreNamedGrid" => {
                let mut out_geo = match self.geo(frame, index, &["Volume"])? {
                    Some(g) => self.copy(&g)?,
                    None => Geo {
                        complete: true,
                        ..Geo::default()
                    },
                };
                let name = self.text(frame, index, "Name")?;
                if let Some(grid) = self.grid_input(frame, index, &["Grid"])?
                    && !name.is_empty()
                {
                    out_geo.volume.get_or_insert_with(VolumeGeo::default).insert(&name, grid);
                }
                done(out_geo)
            }
            "GeometryNodeSampleGrid" => {
                let grid = self.grid_input(frame, index, &["Grid"])?;
                let position = self.field_or(frame, index, "Position", Field::Position)?;
                let interp = self.menu_input(frame, index, &["Interpolation"]).unwrap_or(1);
                field(Field::SampleGrid {
                    grid,
                    interp,
                    position,
                })
            }
            "GeometryNodeSampleGridIndex" => {
                let grid = self.grid_input(frame, index, &["Grid"])?;
                let x = self.field(frame, index, &["X"])?;
                let y = self.field(frame, index, &["Y"])?;
                let z = self.field(frame, index, &["Z"])?;
                field(Field::SampleGridIndex { grid, x, y, z })
            }
            "GeometryNodeSDFGridBoolean" => {
                let op = i32::from(node.custom1);
                let mut rcs = Vec::new();
                if op == 2
                    && let Some(g1) = self.grid_input(frame, index, &["Grid 1"])?
                {
                    rcs.push(g1);
                }
                for v in self.multi_inputs(frame, index, &["Grid 2"])? {
                    if let Value::Grid(Some(g)) = v {
                        rcs.push(g);
                    }
                }
                if rcs.is_empty() {
                    return Ok(Value::Grid(None));
                }
                let refs: Vec<&FloatGrid> = rcs.iter().map(|g| &**g).collect();
                let res = gn_volume::sdf_grid_boolean(op, &refs, self.remaining)?;
                Ok(Value::Grid(Some(Rc::new(res))))
            }
            "GeometryNodeSDFGridOffset" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let dist = self.const_f32(frame, index, &["Distance"])?;
                Ok(Value::Grid(Some(Rc::new(gn_volume::sdf_grid_offset(
                    &grid, dist,
                )))))
            }
            "GeometryNodeSDFGridMean" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let w = self.const_i32(frame, index, &["Width"])?;
                let it = self.const_i32(frame, index, &["Iterations"])?;
                Ok(Value::Grid(Some(Rc::new(gn_volume::sdf_grid_mean(
                    &grid, w, it,
                )))))
            }
            "GeometryNodeSDFGridMedian" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let w = self.const_i32(frame, index, &["Width"])?;
                let it = self.const_i32(frame, index, &["Iterations"])?;
                Ok(Value::Grid(Some(Rc::new(gn_volume::sdf_grid_median(
                    &grid, w, it,
                )))))
            }
            "GeometryNodeSDFGridLaplacian" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let it = self.const_i32(frame, index, &["Iterations"])?;
                Ok(Value::Grid(Some(Rc::new(gn_volume::sdf_grid_smooth(
                    &grid, it, 0,
                )))))
            }
            "GeometryNodeSDFGridMeanCurvature" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let it = self.const_i32(frame, index, &["Iterations"])?;
                Ok(Value::Grid(Some(Rc::new(gn_volume::sdf_grid_smooth(
                    &grid, it, 1,
                )))))
            }
            "GeometryNodeSDFGridFillet" => {
                let Some(grid) = self.grid_input(frame, index, &["Grid"])? else {
                    return Ok(Value::Grid(None));
                };
                let it = self.const_i32(frame, index, &["Iterations"])?;
                Ok(Value::Grid(Some(Rc::new(gn_volume::sdf_grid_smooth(
                    &grid, it, 2,
                )))))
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
        (Data::Color(n), Data::Color(o)) => Data::Color(pick(selection, n, o)),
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
        timing: context
            .and_then(|c| *c.timing_override.borrow())
            .unwrap_or_else(|| SceneTiming::from_blend(file)),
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
        zone: None,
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
                | "GeometryNodeIndexSwitch"
                | "GeometryNodeMenuSwitch" => {}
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
