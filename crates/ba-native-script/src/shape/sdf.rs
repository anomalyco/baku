use std::collections::HashMap;

use anyhow::{Result, anyhow, bail, ensure};
use glam::{DVec3, Vec3};
use manifold_rust::linalg::Vec3 as MVec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::Box as MBox;
use serde_json::Value;

use crate::Geometry;

const DEFAULT_RES: usize = 48;
const MIN_RES: usize = 4;
const MIN_LEN: f64 = 1e-6;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Union,
    Subtract,
    Intersect,
}

enum Prim {
    Sphere { c: DVec3, r: f64 },
    Capsule { a: DVec3, b: DVec3, r: f64 },
    Box { c: DVec3, half: DVec3 },
    Ellipsoid { c: DVec3, radii: DVec3 },
    Torus { c: DVec3, major: f64, minor: f64 },
}

impl Prim {
    fn bounds(&self) -> (DVec3, DVec3) {
        match self {
            Prim::Sphere { c, r } => (*c - DVec3::splat(*r), *c + DVec3::splat(*r)),
            Prim::Capsule { a, b, r } => {
                let r = DVec3::splat(*r);
                (a.min(*b) - r, a.max(*b) + r)
            }
            Prim::Box { c, half } => (*c - *half, *c + *half),
            Prim::Ellipsoid { c, radii } => (*c - *radii, *c + *radii),
            Prim::Torus { c, major, minor } => {
                let r = DVec3::new(major + minor, major + minor, *minor);
                (*c - r, *c + r)
            }
        }
    }

    fn dist(&self, p: DVec3) -> f64 {
        match self {
            Prim::Sphere { c, r } => (p - *c).length() - *r,
            Prim::Capsule { a, b, r } => {
                let pa = p - *a;
                let ba = *b - *a;
                let den = ba.length_squared();
                let h = if den > 0.0 {
                    (pa.dot(ba) / den).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (pa - ba * h).length() - *r
            }
            Prim::Box { c, half } => {
                let q = (p - *c).abs() - *half;
                q.max(DVec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            Prim::Ellipsoid { c, radii } => {
                let q = (p - *c) / *radii;
                let k0 = q.length();
                if k0 < 1e-12 {
                    return -radii.min_element();
                }
                let k1 = (q / *radii).length();
                if k1 > 1e-300 {
                    k0 * (k0 - 1.0) / k1
                } else {
                    -radii.min_element()
                }
            }
            Prim::Torus { c, major, minor } => {
                let q = p - *c;
                let ring = (q.x * q.x + q.y * q.y).sqrt() - *major;
                (ring * ring + q.z * q.z).sqrt() - *minor
            }
        }
    }
}

struct Item {
    prim: Prim,
    kind: Kind,
    k: f64,
}

fn smin(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn smax(a: f64, b: f64, k: f64) -> f64 {
    -smin(-a, -b, k)
}

fn field(items: &[Item], p: DVec3) -> f64 {
    let mut d = items[0].prim.dist(p);
    for item in &items[1..] {
        let other = item.prim.dist(p);
        d = match item.kind {
            Kind::Union => smin(d, other, item.k),
            Kind::Subtract => smax(d, -other, item.k),
            Kind::Intersect => smax(d, other, item.k),
        };
    }
    d
}

fn within_limit(p: DVec3) -> bool {
    p.is_finite()
}

fn point(v: &Value, label: &str) -> Result<DVec3> {
    let p = super::point(v, label)?;
    let p = DVec3::new(p.x as f64, p.y as f64, p.z as f64);
    ensure!(
        within_limit(p),
        "sdf {label} must be finite"
    );
    Ok(p)
}

fn field_num(op: &Value, key: &str, i: usize) -> Result<f64> {
    let label = format!("ops[{i}].{key}");
    let v = op
        .get(key)
        .ok_or_else(|| anyhow!("sdf {label} is required"))?;
    let x = super::num(v, &label)? as f64;
    ensure!(
        x.is_finite(),
        "sdf {label} must be finite"
    );
    Ok(x)
}

fn field_len(op: &Value, key: &str, i: usize) -> Result<f64> {
    let x = field_num(op, key, i)?;
    ensure!(
        x.is_finite() && x >= MIN_LEN,
        "sdf ops[{i}].{key} must be at least {MIN_LEN:e}"
    );
    Ok(x)
}

fn field_point(op: &Value, key: &str, i: usize) -> Result<DVec3> {
    let label = format!("ops[{i}].{key}");
    let v = op
        .get(key)
        .ok_or_else(|| anyhow!("sdf {label} is required"))?;
    point(v, &label)
}

fn optional_at(op: &Value, i: usize) -> Result<DVec3> {
    match op.get("at") {
        None | Some(Value::Null) => Ok(DVec3::ZERO),
        Some(v) => point(v, &format!("ops[{i}].at")),
    }
}

fn parse_item(v: &Value, i: usize) -> Result<Item> {
    ensure!(v.is_object(), "sdf ops[{i}] must be an object");
    let ty = v
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("sdf ops[{i}].type must be a string"))?;
    let fields: &[&str] = match ty {
        "sphere" | "ellipsoid" => &["r"],
        "capsule" => &["a", "b", "r"],
        "torus" => &["R", "r"],
        "box" => &["size"],
        _ => bail!("sdf ops[{i}].type must be sphere, capsule, box, ellipsoid, or torus"),
    };
    for key in v.as_object().unwrap().keys() {
        ensure!(
            matches!(key.as_str(), "type" | "op" | "at" | "k") || fields.contains(&key.as_str()),
            "sdf ops[{i}]: unknown {key}; use type, op, at, k and {}",
            fields.join(", ")
        );
    }
    let kind = match v.get("op") {
        None | Some(Value::Null) => Kind::Union,
        Some(Value::String(s)) => match s.as_str() {
            "union" => Kind::Union,
            "subtract" => Kind::Subtract,
            "intersect" => Kind::Intersect,
            _ => bail!("sdf ops[{i}].op must be union, subtract, or intersect"),
        },
        Some(_) => bail!("sdf ops[{i}].op must be union, subtract, or intersect"),
    };
    ensure!(
        i > 0 || kind == Kind::Union,
        "sdf ops[0] must be a union (the first primitive is the base)"
    );
    let at = optional_at(v, i)?;
    let prim = match ty {
        "sphere" => Prim::Sphere {
            c: at,
            r: field_len(v, "r", i)?,
        },
        "capsule" => Prim::Capsule {
            a: field_point(v, "a", i)? + at,
            b: field_point(v, "b", i)? + at,
            r: field_len(v, "r", i)?,
        },
        "box" => {
            let size = field_point(v, "size", i)?;
            ensure!(
                size.x >= MIN_LEN && size.y >= MIN_LEN && size.z >= MIN_LEN,
                "sdf ops[{i}].size axes must each be at least {MIN_LEN:e}"
            );
            Prim::Box {
                c: at,
                half: size * 0.5,
            }
        }
        "ellipsoid" => {
            let radii = field_point(v, "r", i)?;
            ensure!(
                radii.x >= MIN_LEN && radii.y >= MIN_LEN && radii.z >= MIN_LEN,
                "sdf ops[{i}].r axes must each be at least {MIN_LEN:e}"
            );
            Prim::Ellipsoid { c: at, radii }
        }
        "torus" => {
            let major = field_len(v, "R", i)?;
            let minor = field_len(v, "r", i)?;
            ensure!(major > minor, "sdf ops[{i}] torus requires R > r");
            Prim::Torus {
                c: at,
                major,
                minor,
            }
        }
        _ => bail!("sdf ops[{i}].type must be sphere, capsule, box, ellipsoid, or torus"),
    };
    let k = match v.get("k") {
        None | Some(Value::Null) => 0.0,
        Some(_) => {
            let k = field_num(v, "k", i)?;
            ensure!(k >= 0.0, "sdf ops[{i}].k must be non-negative");
            k
        }
    };
    Ok(Item { prim, kind, k })
}

pub(super) fn build(a: &[Value], o: &Value) -> Result<Geometry> {
    ensure!(
        o.is_object() || o.is_null(),
        "sdf options must be an object"
    );
    let res = match o.get("res") {
        Some(v) => super::count(v, DEFAULT_RES, MIN_RES, usize::MAX, "res")?,
        None => DEFAULT_RES,
    };
    let explicit = match o.get("bounds") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let pair = v
                .as_array()
                .filter(|b| b.len() == 2)
                .ok_or_else(|| anyhow!("sdf bounds must be [minXYZ, maxXYZ]"))?;
            let lo = point(&pair[0], "bounds[0]")?;
            let hi = point(&pair[1], "bounds[1]")?;
            let span = hi - lo;
            ensure!(
                span.x > 0.0 && span.y > 0.0 && span.z > 0.0,
                "sdf bounds max must be greater than min on every axis"
            );
            Some((lo, hi))
        }
    };
    let raw = a
        .first()
        .ok_or_else(|| anyhow!("sdf expects an ops array as its first argument"))?;
    let arr = raw
        .as_array()
        .ok_or_else(|| anyhow!("sdf ops must be an array of primitives"))?;
    ensure!(!arr.is_empty(), "sdf ops needs at least one primitive");
    let _ = res.checked_mul(res).and_then(|r2| r2.checked_mul(res)).and_then(|v| v.checked_mul(arr.len())).ok_or_else(|| anyhow!("sdf grid size overflow"))?;
    let mut items = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        items.push(parse_item(v, i)?);
    }

    let mut lo = items[0].prim.bounds().0;
    let mut hi = items[0].prim.bounds().1;
    // Subtractions and intersections cannot grow the occupied domain.
    // Huge or distant cutters must not reduce the sampling density.
    for item in items[1..].iter().filter(|item| item.kind == Kind::Union) {
        let (blo, bhi) = item.prim.bounds();
        lo = lo.min(blo);
        hi = hi.max(bhi);
    }
    let blend = items[1..]
        .iter()
        .filter(|item| item.kind == Kind::Union)
        .map(|item| item.k)
        .sum::<f64>()
        * 0.45;
    ensure!(blend.is_finite(), "sdf blend k sum is too large");
    lo -= DVec3::splat(blend);
    hi += DVec3::splat(blend);
    if let Some((elo, ehi)) = explicit {
        lo = elo;
        hi = ehi;
    } else {
        ensure!(
            within_limit(lo) && within_limit(hi),
            "sdf bounds must be finite"
        );
    }
    let span = hi - lo;
    let max_span = span.x.max(span.y).max(span.z);
    let pad = max_span * (0.02 + 2.0 / (res.max(5) as f64 - 4.0));
    if explicit.is_none() {
        lo -= DVec3::splat(pad);
        hi += DVec3::splat(pad);
    }
    let span = hi - lo;
    let edge = span.x.max(span.y).max(span.z) / res as f64;
    ensure!(
        edge.is_finite() && edge > 0.0,
        "sdf bounds are too small for res"
    );

    let bbox = MBox::from_points(MVec3::new(lo.x, lo.y, lo.z), MVec3::new(hi.x, hi.y, hi.z));

    let mesh = Manifold::level_set(
        |p: MVec3| -field(&items, DVec3::new(p.x, p.y, p.z)),
        bbox,
        edge,
    );
    let gl = mesh.get_mesh_glp::<f64, u32>(-1);
    ensure!(
        gl.num_tri() > 0,
        "sdf produced no surface; increase res or widen bounds"
    );
    super::check_size(gl.num_vert(), gl.num_tri())?;

    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(gl.num_vert());
    let mut raw_pos = Vec::with_capacity(gl.num_vert());
    let mut remap = Vec::with_capacity(gl.num_vert());
    for i in 0..gl.num_vert() {
        let p = gl.get_vert_pos(i);
        let p = [p[0] as f32, p[1] as f32, p[2] as f32];
        ensure!(
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite(),
            "sdf produced non-finite vertices; reduce coordinates"
        );
        let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let id = *ids.entry(key).or_insert_with(|| {
            let id = raw_pos.len() as u32;
            raw_pos.push(p);
            id
        });
        remap.push(id);
    }
    let mut tris = Vec::with_capacity(gl.num_tri());
    for i in 0..gl.num_tri() {
        let t = gl.get_tri_verts(i);
        let (Some(&a), Some(&b), Some(&c)) = (
            remap.get(t[0] as usize),
            remap.get(t[1] as usize),
            remap.get(t[2] as usize),
        ) else {
            bail!("sdf produced an invalid triangle index");
        };
        if a == b || b == c || a == c {
            continue;
        }
        let p0 = Vec3::from(raw_pos[a as usize]);
        let p1 = Vec3::from(raw_pos[b as usize]);
        let p2 = Vec3::from(raw_pos[c as usize]);
        if (p1 - p0).cross(p2 - p0).length_squared() == 0.0 {
            continue;
        }
        tris.push([a, b, c]);
    }
    let mut out_id = vec![u32::MAX; raw_pos.len()];
    let mut positions = Vec::new();
    let mut indices = Vec::with_capacity(tris.len());
    for t in tris {
        let mut tri = [0u32; 3];
        for (k, &old) in t.iter().enumerate() {
            let slot = &mut out_id[old as usize];
            if *slot == u32::MAX {
                *slot = positions.len() as u32;
                positions.push(raw_pos[old as usize]);
            }
            tri[k] = *slot;
        }
        indices.push(tri);
    }
    ensure!(
        !indices.is_empty(),
        "sdf produced only degenerate triangles; increase res"
    );
    let mut g = Geometry { positions, indices };
    super::orient(&mut g);
    super::require_solid(g, "adjust SDF bounds or resolution")
}
// ============================================================================
// Declarative Analytical Smooth-Blended SDF CSG DAG (`ba.shape.sdf.*`)
// ============================================================================

use glam::{DMat3, DVec2};
use std::sync::Arc;

const INF_BOUND: f64 = 1.0e6;

#[inline]
fn sd_tapered_capsule(p: DVec3, a: DVec3, b: DVec3, r1: f64, r2: f64) -> f64 {
    let ba = b - a;
    let l2 = ba.length_squared();
    if l2 <= 1e-18 {
        return (p - a).length() - r1.max(r2);
    }
    let l = l2.sqrt();
    if (r1 - r2).abs() >= l {
        return if r1 >= r2 {
            (p - a).length() - r1
        } else {
            (p - b).length() - r2
        };
    }
    let u = ba / l;
    let pa = p - a;
    let y = pa.dot(u);
    let x = (pa.length_squared() - y * y).max(0.0).sqrt();
    let b_s = (r1 - r2) / l;
    let a_c = (1.0 - b_s * b_s).max(0.0).sqrt();
    let k = y * a_c - x * b_s;
    if k < 0.0 {
        (x * x + y * y).sqrt() - r1
    } else if k > l * a_c {
        let dy = y - l;
        (x * x + dy * dy).sqrt() - r2
    } else {
        x * a_c + y * b_s - r1
    }
}

#[inline]
fn sd_polygon_2d(p: DVec2, verts: &[DVec2]) -> f64 {
    if verts.is_empty() {
        return 1e6;
    }
    let mut d2 = (p - verts[0]).length_squared();
    let mut s = 1.0f64;
    let mut j = verts.len() - 1;
    for i in 0..verts.len() {
        let vi = verts[i];
        let vj = verts[j];
        let e = vj - vi;
        let w = p - vi;
        let den = e.length_squared();
        let t = if den > 1e-24 { (w.dot(e) / den).clamp(0.0, 1.0) } else { 0.0 };
        let b = w - e * t;
        d2 = d2.min(b.length_squared());
        let c0 = p.y >= vi.y;
        let c1 = p.y < vj.y;
        let c2 = e.x * w.y > e.y * w.x;
        if (c0 && c1 && c2) || (!c0 && !c1 && !c2) {
            s = -s;
        }
        j = i;
    }
    s * d2.sqrt()
}

#[inline]
fn point_aabb_dist(p: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let clamped = p.clamp(lo, hi);
    (p - clamped).length()
}

#[inline]
fn axis_perm(p: DVec3, axis: u8) -> (DVec2, f64) {
    match axis {
        0 => (DVec2::new(p.y, p.z), p.x),
        1 => (DVec2::new(p.x, p.z), p.y),
        _ => (DVec2::new(p.x, p.y), p.z),
    }
}

struct SplineSeg {
    a: DVec3,
    b: DVec3,
    r0: f64,
    r1: f64,
    lo: DVec3,
    hi: DVec3,
}

enum NodeKind {
    Sphere { r: f64 },
    Ellipsoid { radii: DVec3 },
    TaperedCapsule { a: DVec3, b: DVec3, r0: f64, r1: f64 },
    Spline { segs: Vec<SplineSeg>, k: f64 },
    RBox { half_inner: DVec3, r: f64 },
    Cylinder { r: f64, half_h: f64, round: f64, axis: u8 },
    Cone { r0: f64, r1: f64, half_h: f64, round: f64, axis: u8 },
    Torus { major: f64, minor: f64, axis: u8 },
    Extrude2D { verts: Vec<DVec2>, half_depth: f64, round: f64, plane: u8 },
    Plane { pt: DVec3, normal: DVec3 },
    Mesh(Arc<super::remesh::MeshSdfSampler>),
    Translate { child: Box<SdfNode>, offset: DVec3 },
    Rotate { child: Box<SdfNode>, inv_rot: DMat3 },
    Scale { child: Box<SdfNode>, inv_scale: DVec3, min_s: f64 },
    Offset { child: Box<SdfNode>, delta: f64 },
    Shell { child: Box<SdfNode>, half_t: f64 },
    Mirror { child: Box<SdfNode>, axis: usize, k: f64, one_sided: bool },
    Union { first: Box<SdfNode>, rest: Vec<(SdfNode, f64)> },
    Subtract { base: Box<SdfNode>, cutters: Vec<(SdfNode, f64)> },
    Intersect { a: Box<SdfNode>, b: Box<SdfNode>, k: f64 },
}

struct SdfNode {
    kind: NodeKind,
    lo: DVec3,
    hi: DVec3,
    /// Conservative lower Lipschitz factor: `eval(p) >= lip * point_aabb_dist(p, lo, hi)`.
    lip: f64,
}

impl SdfNode {
    fn eval(&self, p: DVec3) -> f64 {
        match &self.kind {
            NodeKind::Sphere { r } => p.length() - *r,
            NodeKind::Ellipsoid { radii } => {
                let q = p / *radii;
                let k0 = q.length();
                if k0 < 1e-12 {
                    -radii.min_element()
                } else {
                    let k1 = (q / *radii).length();
                    if k1 > 1e-300 {
                        k0 * (k0 - 1.0) / k1
                    } else {
                        -radii.min_element()
                    }
                }
            }
            NodeKind::TaperedCapsule { a, b, r0, r1 } => sd_tapered_capsule(p, *a, *b, *r0, *r1),
            NodeKind::Spline { segs, k } => {
                let mut d = f64::INFINITY;
                for seg in segs {
                    let box_d = point_aabb_dist(p, seg.lo, seg.hi);
                    if box_d >= d + *k {
                        continue;
                    }
                    let sd = sd_tapered_capsule(p, seg.a, seg.b, seg.r0, seg.r1);
                    d = if *k > 0.0 && d.is_finite() { smin(d, sd, *k) } else { d.min(sd) };
                }
                d
            }
            NodeKind::RBox { half_inner, r } => {
                let q = p.abs() - *half_inner;
                q.max(DVec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - *r
            }
            NodeKind::Cylinder { r, half_h, round, axis } => {
                let (rad2, ax) = axis_perm(p, *axis);
                let d_r = rad2.length() - (*r - *round);
                let d_h = ax.abs() - (*half_h - *round);
                let w = DVec2::new(d_r, d_h);
                d_r.max(d_h).min(0.0) + w.max(DVec2::ZERO).length() - *round
            }
            NodeKind::Cone { r0, r1, half_h, round, axis } => {
                let (rad2, ax) = axis_perm(p, *axis);
                let q = DVec2::new(rad2.length(), ax);
                let h = *half_h;
                let ra = (*r0 - *round).max(1e-6);
                let rb = (*r1 - *round).max(1e-6);
                let hh = (h - *round).max(1e-6);
                // Exact capped cone in (r, z) over z in [-hh, +hh] with radii ra at -hh, rb at +hh
                let k1 = DVec2::new(rb, hh);
                let k2 = DVec2::new(rb - ra, 2.0 * hh);
                let ca = DVec2::new(q.x - q.x.min(if q.y < 0.0 { ra } else { rb }), q.y.abs() - hh);
                let cb = q - k1 + k2 * ((k1 - q).dot(k2) / k2.length_squared().max(1e-24)).clamp(0.0, 1.0);
                let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
                s * ca.length_squared().min(cb.length_squared()).sqrt() - *round
            }
            NodeKind::Torus { major, minor, axis } => {
                let (rad2, ax) = axis_perm(p, *axis);
                let ring = rad2.length() - *major;
                (ring * ring + ax * ax).sqrt() - *minor
            }
            NodeKind::Extrude2D { verts, half_depth, round, plane } => {
                let (p2, perp) = match plane {
                    1 => (DVec2::new(p.x, p.z), p.y), // XZ extruded along Y
                    2 => (DVec2::new(p.y, p.z), p.x), // YZ extruded along X
                    _ => (DVec2::new(p.x, p.y), p.z), // XY extruded along Z
                };
                let d2d = sd_polygon_2d(p2, verts) + *round;
                let dz = perp.abs() - (*half_depth - *round);
                let w = DVec2::new(d2d, dz);
                d2d.max(dz).min(0.0) + w.max(DVec2::ZERO).length() - *round
            }
            NodeKind::Plane { pt, normal } => (p - *pt).dot(*normal),
            NodeKind::Mesh(sampler) => sampler.eval(p),
            NodeKind::Translate { child, offset } => child.eval(p - *offset),
            NodeKind::Rotate { child, inv_rot } => child.eval(*inv_rot * p),
            NodeKind::Scale { child, inv_scale, min_s } => child.eval(p * *inv_scale) * *min_s,
            NodeKind::Offset { child, delta } => child.eval(p) - *delta,
            NodeKind::Shell { child, half_t } => child.eval(p).abs() - *half_t,
            NodeKind::Mirror { child, axis, k, one_sided } => {
                if *k <= 0.0 && *one_sided {
                    let mut fp = p;
                    fp[*axis] = fp[*axis].abs();
                    child.eval(fp)
                } else {
                    let mut mp = p;
                    mp[*axis] = -mp[*axis];
                    let d0 = child.eval(p);
                    let d1 = child.eval(mp);
                    if *k > 0.0 { smin(d0, d1, *k) } else { d0.min(d1) }
                }
            }
            NodeKind::Union { first, rest } => {
                let mut d = first.eval(p);
                for (child, k) in rest {
                    let lb = child.lip * point_aabb_dist(p, child.lo, child.hi);
                    if lb < d + *k {
                        d = smin(d, child.eval(p), *k);
                    }
                }
                d
            }
            NodeKind::Subtract { base, cutters } => {
                let mut d = base.eval(p);
                for (cutter, k) in cutters {
                    let lb = cutter.lip * point_aabb_dist(p, cutter.lo, cutter.hi);
                    if lb < *k - d {
                        d = smax(d, -cutter.eval(p), *k);
                    }
                }
                d
            }
            NodeKind::Intersect { a, b, k } => smax(a.eval(p), b.eval(p), *k),
        }
    }
}

fn parse_axis_u8(v: Option<&Value>, def: u8) -> Result<u8> {
    match v.and_then(Value::as_str) {
        None => Ok(def),
        Some("x" | "X") => Ok(0),
        Some("y" | "Y") => Ok(1),
        Some("z" | "Z") => Ok(2),
        Some(other) => bail!("error[BA302]: unknown axis '{other}' (use 'x', 'y', or 'z')"),
    }
}

fn catmull_rom_4d(pts: &[[f64; 4]], per_span: usize) -> Vec<[f64; 4]> {
    if pts.len() < 3 || per_span <= 1 {
        return pts.to_vec();
    }
    let n = pts.len();
    let mut out = Vec::with_capacity((n - 1) * per_span + 1);
    let sub4 = |a: [f64; 4], b: [f64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let add4 = |a: [f64; 4], b: [f64; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let mul4 = |a: [f64; 4], s: f64| [a[0] * s, a[1] * s, a[2] * s, a[3] * s];
    for i in 0..(n - 1) {
        let p0 = if i == 0 { sub4(mul4(pts[0], 2.0), pts[1]) } else { pts[i - 1] };
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = if i + 2 >= n { sub4(mul4(pts[n - 1], 2.0), pts[n - 2]) } else { pts[i + 2] };
        for s in 0..per_span {
            let t = s as f64 / per_span as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut q = [0.0; 4];
            for d in 0..4 {
                q[d] = 0.5
                    * ((2.0 * p1[d])
                        + (-p0[d] + p2[d]) * t
                        + (2.0 * p0[d] - 5.0 * p1[d] + 4.0 * p2[d] - p3[d]) * t2
                        + (-p0[d] + 3.0 * p1[d] - 3.0 * p2[d] + p3[d]) * t3);
            }
            let min_r = p1[3].min(p2[3]) * 0.5;
            q[3] = q[3].max(min_r.max(1e-5));
            let _ = add4(q, q);
            out.push(q);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

fn compile_node(
    arena: &super::Arena,
    v: &Value,
    mesh_cache: &mut HashMap<u64, Arc<super::remesh::MeshSdfSampler>>,
) -> Result<SdfNode> {
    let obj = v.as_object().ok_or_else(|| anyhow!("error[BA301]: expected an SDF node"))?;
    let kind = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("error[BA301]: SDF node missing 'op'"))?;

    match kind {
        "sphere" => {
            let r = super::positive(&v["r"], "sdf.sphere r")? as f64;
            Ok(SdfNode {
                kind: NodeKind::Sphere { r },
                lo: DVec3::splat(-r),
                hi: DVec3::splat(r),
                lip: 1.0,
            })
        }
        "ellipsoid" => {
            let radii = point(&v["r"], "sdf.ellipsoid radii")?;
            ensure!(
                radii.x >= MIN_LEN && radii.y >= MIN_LEN && radii.z >= MIN_LEN,
                "error[BA302]: sdf.ellipsoid radii must be positive"
            );
            let lip = (radii.min_element() / radii.max_element()).clamp(0.05, 1.0) * 0.85;
            Ok(SdfNode {
                kind: NodeKind::Ellipsoid { radii },
                lo: -radii,
                hi: radii,
                lip,
            })
        }
        "capsule" | "tapered_capsule" => {
            let a = point(&v["a"], "sdf.capsule p0")?;
            let b = point(&v["b"], "sdf.capsule p1")?;
            let r0 = super::positive(v.get("r0").or_else(|| v.get("r")).unwrap_or(&Value::Null), "sdf.capsule r0")? as f64;
            let r1 = if kind == "tapered_capsule" {
                super::positive(v.get("r1").unwrap_or(&v["r0"]), "sdf.taperedCapsule r1")? as f64
            } else {
                r0
            };
            let lo = (a - DVec3::splat(r0)).min(b - DVec3::splat(r1));
            let hi = (a + DVec3::splat(r0)).max(b + DVec3::splat(r1));
            Ok(SdfNode {
                kind: NodeKind::TaperedCapsule { a, b, r0, r1 },
                lo,
                hi,
                lip: 1.0,
            })
        }
        "spline" => {
            let pts_arr = v["points"]
                .as_array()
                .filter(|a| a.len() >= 2)
                .ok_or_else(|| anyhow!("error[BA302]: sdf.spline requires at least 2 points"))?;
            let radii_arr = v["radii"]
                .as_array()
                .filter(|a| a.len() == pts_arr.len())
                .ok_or_else(|| anyhow!("error[BA302]: sdf.spline radii must match points length"))?;
            let linear = v.get("linear").and_then(Value::as_bool).unwrap_or(false);
            let k = v.get("k").and_then(Value::as_f64).unwrap_or(0.0).max(0.0);
            let mut pts4 = Vec::with_capacity(pts_arr.len());
            for (pv, rv) in pts_arr.iter().zip(radii_arr.iter()) {
                let p = point(pv, "sdf.spline point")?;
                let r = super::positive(rv, "sdf.spline radius")? as f64;
                pts4.push([p.x, p.y, p.z, r]);
            }
            let dense = if linear || pts4.len() < 3 {
                pts4
            } else {
                catmull_rom_4d(&pts4, 6)
            };
            let mut segs = Vec::with_capacity(dense.len().saturating_sub(1));
            let mut total_lo = DVec3::splat(f64::INFINITY);
            let mut total_hi = DVec3::splat(f64::NEG_INFINITY);
            for w in dense.windows(2) {
                let a = DVec3::new(w[0][0], w[0][1], w[0][2]);
                let b = DVec3::new(w[1][0], w[1][1], w[1][2]);
                let (r0, r1) = (w[0][3], w[1][3]);
                let lo = (a - DVec3::splat(r0)).min(b - DVec3::splat(r1));
                let hi = (a + DVec3::splat(r0)).max(b + DVec3::splat(r1));
                total_lo = total_lo.min(lo);
                total_hi = total_hi.max(hi);
                segs.push(SplineSeg { a, b, r0, r1, lo, hi });
            }
            let pad = DVec3::splat(k * 0.5);
            Ok(SdfNode {
                kind: NodeKind::Spline { segs, k },
                lo: total_lo - pad,
                hi: total_hi + pad,
                lip: 1.0,
            })
        }
        "rbox" | "box" => {
            let sz = point(&v["size"], "sdf.rbox size")?;
            ensure!(
                sz.x >= MIN_LEN && sz.y >= MIN_LEN && sz.z >= MIN_LEN,
                "error[BA302]: sdf.rbox size components must be positive"
            );
            let half = sz * 0.5;
            let raw_r = v.get("r").and_then(Value::as_f64).unwrap_or(0.0);
            ensure!(raw_r.is_finite() && raw_r >= 0.0, "error[BA302]: sdf.rbox radius must be >= 0");
            let r = raw_r.min(half.min_element());
            let half_inner = (half - DVec3::splat(r)).max(DVec3::ZERO);
            Ok(SdfNode {
                kind: NodeKind::RBox { half_inner, r },
                lo: -half,
                hi: half,
                lip: 1.0,
            })
        }
        "cyl" => {
            let r = super::positive(&v["r"], "sdf.cyl r")? as f64;
            let h = super::positive(&v["h"], "sdf.cyl h")? as f64;
            let half_h = h * 0.5;
            let round = v.get("round").and_then(Value::as_f64).unwrap_or(0.0).clamp(0.0, r.min(half_h));
            let axis = parse_axis_u8(v.get("axis"), 2)?;
            let mut ext = DVec3::splat(r);
            ext[axis as usize] = half_h;
            Ok(SdfNode {
                kind: NodeKind::Cylinder { r, half_h, round, axis },
                lo: -ext,
                hi: ext,
                lip: 1.0,
            })
        }
        "cone" => {
            let r0 = v.get("r0").and_then(Value::as_f64).unwrap_or(0.0).max(1e-5);
            let r1 = v.get("r1").and_then(Value::as_f64).unwrap_or(0.0).max(1e-5);
            let h = super::positive(&v["h"], "sdf.cone h")? as f64;
            let half_h = h * 0.5;
            let r_max = r0.max(r1);
            let round = v.get("round").and_then(Value::as_f64).unwrap_or(0.0).clamp(0.0, r_max.min(half_h) * 0.5);
            let axis = parse_axis_u8(v.get("axis"), 2)?;
            let mut ext = DVec3::splat(r_max);
            ext[axis as usize] = half_h;
            Ok(SdfNode {
                kind: NodeKind::Cone { r0, r1, half_h, round, axis },
                lo: -ext,
                hi: ext,
                lip: 1.0,
            })
        }
        "torus" => {
            let major = super::positive(&v["major"], "sdf.torus R")? as f64;
            let minor = super::positive(&v["minor"], "sdf.torus r")? as f64;
            let axis = parse_axis_u8(v.get("axis"), 2)?;
            let mut ext = DVec3::splat(major + minor);
            ext[axis as usize] = minor;
            Ok(SdfNode {
                kind: NodeKind::Torus { major, minor, axis },
                lo: -ext,
                hi: ext,
                lip: 1.0,
            })
        }
        "extrude2d" => {
            let poly_arr = v["poly"]
                .as_array()
                .filter(|a| a.len() >= 3)
                .ok_or_else(|| anyhow!("error[BA302]: sdf.extrude2D requires a 2D polygon with >= 3 [u, v] vertices"))?;
            let depth = super::positive(&v["depth"], "sdf.extrude2D depth")? as f64;
            let half_depth = depth * 0.5;
            let round = v.get("round").and_then(Value::as_f64).unwrap_or(0.0).clamp(0.0, half_depth * 0.95);
            let plane = match v.get("plane").and_then(Value::as_str).unwrap_or("xz").to_ascii_lowercase().as_str() {
                "xy" => 0u8,
                "xz" | "front" => 1u8,
                "yz" | "side" => 2u8,
                other => bail!("error[BA302]: sdf.extrude2D plane must be 'xz', 'yz', or 'xy' (got '{other}')"),
            };
            let mut verts = Vec::with_capacity(poly_arr.len());
            let mut lo2 = DVec2::splat(f64::INFINITY);
            let mut hi2 = DVec2::splat(f64::NEG_INFINITY);
            for (idx, pv) in poly_arr.iter().enumerate() {
                let pair = pv
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| anyhow!("error[BA302]: sdf.extrude2D vertex[{idx}] must be [u, v]"))?;
                let u = super::num(&pair[0], "extrude2D u")? as f64;
                let w = super::num(&pair[1], "extrude2D v")? as f64;
                let pt = DVec2::new(u, w);
                lo2 = lo2.min(pt);
                hi2 = hi2.max(pt);
                verts.push(pt);
            }
            lo2 -= DVec2::splat(round);
            hi2 += DVec2::splat(round);
            let (lo, hi) = match plane {
                1 => (DVec3::new(lo2.x, -half_depth, lo2.y), DVec3::new(hi2.x, half_depth, hi2.y)),
                2 => (DVec3::new(-half_depth, lo2.x, lo2.y), DVec3::new(half_depth, hi2.x, hi2.y)),
                _ => (DVec3::new(lo2.x, lo2.y, -half_depth), DVec3::new(hi2.x, hi2.y, half_depth)),
            };
            Ok(SdfNode {
                kind: NodeKind::Extrude2D { verts, half_depth, round, plane },
                lo,
                hi,
                lip: 1.0,
            })
        }
        "plane" => {
            let pt = point(&v["point"], "sdf.planeCut point")?;
            let n = point(&v["normal"], "sdf.planeCut normal")?.normalize_or_zero();
            ensure!(n.length_squared() > 0.5, "error[BA302]: sdf.planeCut normal must be non-zero");
            Ok(SdfNode {
                kind: NodeKind::Plane { pt, normal: n },
                lo: DVec3::splat(-INF_BOUND),
                hi: DVec3::splat(INF_BOUND),
                lip: 1.0,
            })
        }
        "mesh" => {
            let id = v["id"].as_u64().ok_or_else(|| anyhow!("error[BA301]: sdf.mesh expects a valid Shape"))?;
            let sampler = if let Some(s) = mesh_cache.get(&id) {
                Arc::clone(s)
            } else {
                let g = &arena.get(&serde_json::json!(id))?.geometry;
                let built = Arc::new(super::remesh::MeshSdfSampler::from_geometry(g)?);
                mesh_cache.insert(id, Arc::clone(&built));
                built
            };
            let (lo, hi) = sampler.bounds();
            Ok(SdfNode {
                kind: NodeKind::Mesh(sampler),
                lo,
                hi,
                lip: 0.9,
            })
        }
        "translate" => {
            let child = compile_node(arena, &v["child"], mesh_cache)?;
            let offset = point(&v["offset"], "sdf translate")?;
            let (lo, hi) = if child.lo.x <= -INF_BOUND * 0.5 {
                (child.lo, child.hi)
            } else {
                (child.lo + offset, child.hi + offset)
            };
            let lip = child.lip;
            Ok(SdfNode {
                kind: NodeKind::Translate { child: Box::new(child), offset },
                lo,
                hi,
                lip,
            })
        }
        "rotate" => {
            let child = compile_node(arena, &v["child"], mesh_cache)?;
            let deg = point(&v["deg"], "sdf rotate")?;
            let rx = deg.x.to_radians();
            let ry = deg.y.to_radians();
            let rz = deg.z.to_radians();
            let rot = DMat3::from_euler(glam::EulerRot::ZYX, rz, ry, rx);
            let inv_rot = rot.transpose();
            let (lo, hi) = if child.lo.x <= -INF_BOUND * 0.5 {
                (child.lo, child.hi)
            } else {
                let mut rlo = DVec3::splat(f64::INFINITY);
                let mut rhi = DVec3::splat(f64::NEG_INFINITY);
                for m in 0..8 {
                    let c = DVec3::new(
                        if m & 1 != 0 { child.hi.x } else { child.lo.x },
                        if m & 2 != 0 { child.hi.y } else { child.lo.y },
                        if m & 4 != 0 { child.hi.z } else { child.lo.z },
                    );
                    let rc = rot * c;
                    rlo = rlo.min(rc);
                    rhi = rhi.max(rc);
                }
                (rlo, rhi)
            };
            let lip = child.lip;
            Ok(SdfNode {
                kind: NodeKind::Rotate { child: Box::new(child), inv_rot },
                lo,
                hi,
                lip,
            })
        }
        "scale" => {
            let child = compile_node(arena, &v["child"], mesh_cache)?;
            let sc = point(&v["scale"], "sdf scale")?;
            ensure!(
                sc.x > 1e-6 && sc.y > 1e-6 && sc.z > 1e-6,
                "error[BA302]: sdf.scale factors must be strictly positive"
            );
            let min_s = sc.min_element();
            let max_s = sc.max_element();
            let inv_scale = DVec3::ONE / sc;
            let (lo, hi) = if child.lo.x <= -INF_BOUND * 0.5 {
                (child.lo, child.hi)
            } else {
                (child.lo * sc, child.hi * sc)
            };
            let lip = child.lip * (min_s / max_s);
            Ok(SdfNode {
                kind: NodeKind::Scale { child: Box::new(child), inv_scale, min_s },
                lo,
                hi,
                lip,
            })
        }
        "offset" => {
            let child = compile_node(arena, &v["child"], mesh_cache)?;
            let delta = super::num(&v["d"], "sdf.offset d")? as f64;
            let pad = delta.max(0.0);
            let (lo, hi, lip) = (child.lo - DVec3::splat(pad), child.hi + DVec3::splat(pad), child.lip);
            Ok(SdfNode {
                kind: NodeKind::Offset { child: Box::new(child), delta },
                lo,
                hi,
                lip,
            })
        }
        "shell" => {
            let child = compile_node(arena, &v["child"], mesh_cache)?;
            let t = super::positive(&v["t"], "sdf.shell thickness")? as f64;
            let half_t = t * 0.5;
            let (lo, hi, lip) = (child.lo - DVec3::splat(half_t), child.hi + DVec3::splat(half_t), child.lip);
            Ok(SdfNode {
                kind: NodeKind::Shell { child: Box::new(child), half_t },
                lo,
                hi,
                lip,
            })
        }
        "mirror" => {
            let child = compile_node(arena, &v["child"], mesh_cache)?;
            let axis = parse_axis_u8(v.get("axis"), 0)? as usize;
            let k = v.get("k").and_then(Value::as_f64).unwrap_or(0.0);
            ensure!(k.is_finite() && k >= 0.0, "error[BA302]: sdf.mirrorX k must be >= 0");
            let one_sided = child.lo[axis] >= -1e-6;
            let mut lo = child.lo;
            let mut hi = child.hi;
            let reach = lo[axis].abs().max(hi[axis].abs()) + k * 0.5;
            lo[axis] = -reach;
            hi[axis] = reach;
            let lip = child.lip;
            Ok(SdfNode {
                kind: NodeKind::Mirror { child: Box::new(child), axis, k, one_sided },
                lo,
                hi,
                lip,
            })
        }
        "union" => {
            let items_arr = v["items"]
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| anyhow!("error[BA301]: sdf union requires non-empty items"))?;
            let first = compile_node(arena, &items_arr[0]["node"], mesh_cache)?;
            let mut lo = first.lo;
            let mut hi = first.hi;
            let mut lip = first.lip;
            let mut rest = Vec::with_capacity(items_arr.len() - 1);
            for item in &items_arr[1..] {
                let k = item.get("k").and_then(Value::as_f64).unwrap_or(0.0);
                ensure!(k.is_finite() && k >= 0.0, "error[BA302]: smoothUnion k must be >= 0");
                let node = compile_node(arena, &item["node"], mesh_cache)?;
                let blend_pad = DVec3::splat(k * 0.35);
                lo = lo.min(node.lo) - blend_pad;
                hi = hi.max(node.hi) + blend_pad;
                lip = lip.min(node.lip);
                rest.push((node, k));
            }
            Ok(SdfNode {
                kind: NodeKind::Union { first: Box::new(first), rest },
                lo,
                hi,
                lip,
            })
        }
        "diff" => {
            let base = compile_node(arena, &v["a"], mesh_cache)?;
            let cutters_arr = v["cutters"]
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| anyhow!("error[BA301]: sdf diff requires cutters"))?;
            let (lo, hi) = (base.lo, base.hi);
            let mut lip = base.lip;
            let mut cutters = Vec::with_capacity(cutters_arr.len());
            for item in cutters_arr {
                let k = item.get("k").and_then(Value::as_f64).unwrap_or(0.0);
                ensure!(k.is_finite() && k >= 0.0, "error[BA302]: smoothDiff k must be >= 0");
                let c = compile_node(arena, &item["node"], mesh_cache)?;
                lip = lip.min(c.lip);
                cutters.push((c, k));
            }
            Ok(SdfNode {
                kind: NodeKind::Subtract { base: Box::new(base), cutters },
                lo,
                hi,
                lip,
            })
        }
        "intersect" => {
            let a = compile_node(arena, &v["a"], mesh_cache)?;
            let b = compile_node(arena, &v["b"], mesh_cache)?;
            let k = v.get("k").and_then(Value::as_f64).unwrap_or(0.0);
            ensure!(k.is_finite() && k >= 0.0, "error[BA302]: smoothIntersect k must be >= 0");
            let lo = a.lo.max(b.lo);
            let hi = a.hi.min(b.hi);
            let lip = a.lip.min(b.lip);
            Ok(SdfNode {
                kind: NodeKind::Intersect { a: Box::new(a), b: Box::new(b), k },
                lo,
                hi,
                lip,
            })
        }
        other => bail!("error[BA301]: unknown SDF op '{other}'"),
    }
}

pub(super) fn build_tree(arena: &super::Arena, tree: &Value, o: &Value) -> Result<Geometry> {
    let mut mesh_cache = HashMap::new();
    let root = compile_node(arena, tree, &mut mesh_cache)?;
    let (mut lo, mut hi) = (root.lo, root.hi);
    if let Some(bv) = o.get("bounds").filter(|x| !x.is_null()) {
        let pair = bv
            .as_array()
            .filter(|b| b.len() == 2)
            .ok_or_else(|| anyhow!("error[BA302]: sdf.toMesh bounds must be [minXYZ, maxXYZ]"))?;
        lo = point(&pair[0], "bounds[0]")?;
        hi = point(&pair[1], "bounds[1]")?;
    }
    ensure!(
        within_limit(lo) && within_limit(hi) && lo.x > -INF_BOUND * 0.5 && hi.x < INF_BOUND * 0.5,
        "error[BA302]: unbounded SDF (e.g. standalone planeCut without a finite solid) — intersect it with a finite SDF or pass explicit bounds"
    );
    let span = hi - lo;
    ensure!(
        span.x > 0.0 && span.y > 0.0 && span.z > 0.0,
        "error[BA303]: empty SDF intersection bounds (shapes do not overlap)"
    );
    let max_span = span.x.max(span.y).max(span.z);

    let edge = if let Some(vs) = o.get("voxelSize").or_else(|| o.get("size")).filter(|x| !x.is_null()) {
        super::positive(vs, "voxelSize")? as f64
    } else if let Some(rv) = o.get("res").filter(|x| !x.is_null()) {
        let res = super::count(rv, 96, MIN_RES, usize::MAX, "res")?;
        max_span / (res as f64)
    } else {
        (max_span / 96.0).max(1e-4)
    };
    ensure!(
        edge.is_finite() && edge > 0.0 && edge <= max_span * 0.5,
        "error[BA302]: voxelSize ({edge:.5}) is invalid for SDF span {max_span:.4} | fix: use voxelSize <= {:.4}",
        max_span * 0.1
    );

    let smooth_iters = super::count(o.get("smooth").unwrap_or(&Value::Null), 2, 0, 32, "smooth")?;
    let adaptivity = o
        .get("adaptivity")
        .filter(|v| !v.is_null())
        .map(|v| super::num(v, "adaptivity"))
        .transpose()?
        .unwrap_or(0.0) as f64;
    ensure!(
        (0.0..1.0).contains(&adaptivity),
        "error[BA302]: sdf.toMesh adaptivity must be in [0, 1)"
    );
    let sym_axis = match o.get("symmetry").and_then(Value::as_str) {
        Some("x" | "X") => Some(0usize),
        Some("y" | "Y") => Some(1usize),
        Some("z" | "Z") => Some(2usize),
        _ => None,
    };

    let pad = 2.5 * edge;
    if o.get("bounds").is_none_or(Value::is_null) {
        lo -= DVec3::splat(pad);
        hi += DVec3::splat(pad);
    }
    let nx = ((hi.x - lo.x) / edge).ceil() as usize + 1;
    let ny = ((hi.y - lo.y) / edge).ceil() as usize + 1;
    let nz = ((hi.z - lo.z) / edge).ceil() as usize + 1;
    let _ = nx
        .checked_mul(ny)
        .and_then(|n| n.checked_mul(nz))
        .ok_or_else(|| anyhow!("error[BA302]: sdf.toMesh grid resolution overflow; increase voxelSize"))?;

    let bbox = MBox::from_points(MVec3::new(lo.x, lo.y, lo.z), MVec3::new(hi.x, hi.y, hi.z));
    // Manifold::level_set evaluates `root.eval` in parallel across all cores via Rayon!
    let mesh = Manifold::level_set(
        |p: MVec3| -root.eval(DVec3::new(p.x, p.y, p.z)),
        bbox,
        edge,
    );
    let gl = mesh.get_mesh_glp::<f64, u32>(-1);
    ensure!(
        gl.num_tri() > 0,
        "error[BA303]: sdf.toMesh produced no surface; check primitive overlap or reduce voxelSize"
    );
    super::check_size(gl.num_vert(), gl.num_tri())?;

    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(gl.num_vert());
    let mut raw_pos = Vec::with_capacity(gl.num_vert());
    let mut remap = Vec::with_capacity(gl.num_vert());
    for i in 0..gl.num_vert() {
        let p = gl.get_vert_pos(i);
        let p = [p[0] as f32, p[1] as f32, p[2] as f32];
        ensure!(
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite(),
            "error[BA302]: sdf.toMesh produced non-finite vertices"
        );
        let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let id = *ids.entry(key).or_insert_with(|| {
            let id = raw_pos.len() as u32;
            raw_pos.push(p);
            id
        });
        remap.push(id);
    }
    let mut tris = Vec::with_capacity(gl.num_tri());
    for i in 0..gl.num_tri() {
        let t = gl.get_tri_verts(i);
        let (Some(&a), Some(&b), Some(&c)) = (
            remap.get(t[0] as usize),
            remap.get(t[1] as usize),
            remap.get(t[2] as usize),
        ) else {
            bail!("error[BA305]: sdf.toMesh produced invalid triangle index");
        };
        if a == b || b == c || a == c {
            continue;
        }
        tris.push([a, b, c]);
    }
    let mut out_id = vec![u32::MAX; raw_pos.len()];
    let mut positions = Vec::new();
    let mut indices = Vec::with_capacity(tris.len());
    for t in tris {
        let mut tri = [0u32; 3];
        for (k, &old) in t.iter().enumerate() {
            let slot = &mut out_id[old as usize];
            if *slot == u32::MAX {
                *slot = positions.len() as u32;
                positions.push(raw_pos[old as usize]);
            }
            tri[k] = *slot;
        }
        indices.push(tri);
    }
    ensure!(!indices.is_empty(), "error[BA303]: sdf.toMesh produced only degenerate triangles");
    let g = Geometry { positions, indices };
    super::remesh::postprocess_isosurface(g, edge, smooth_iters, adaptivity, sym_axis)
}