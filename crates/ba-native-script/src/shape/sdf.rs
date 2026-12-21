use std::collections::HashMap;

use anyhow::{Result, anyhow, bail, ensure};
use glam::{DVec3, Vec3};
use manifold_rust::linalg::Vec3 as MVec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::Box as MBox;
use serde_json::Value;

use crate::Geometry;

const MAX_OPS: usize = 256;
const DEFAULT_RES: usize = 48;
const MIN_RES: usize = 8;
// Stay inside a 128-cell power-of-two grid including the halo.
const MAX_RES: usize = 124;
const MIN_LEN: f64 = 1e-5;
const MAX_LEN: f64 = 1e6;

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
    p.x.is_finite()
        && p.y.is_finite()
        && p.z.is_finite()
        && p.x.abs().max(p.y.abs()).max(p.z.abs()) <= MAX_LEN
}

fn point(v: &Value, label: &str) -> Result<DVec3> {
    let p = super::point(v, label)?;
    let p = DVec3::new(p.x as f64, p.y as f64, p.z as f64);
    ensure!(
        within_limit(p),
        "sdf {label} must be finite and within ±{MAX_LEN:e}"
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
        x.is_finite() && x.abs() <= MAX_LEN,
        "sdf {label} must be finite and within ±{MAX_LEN:e}"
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

pub(super) fn build(a: &[Value], o: &Value, evaluations: &mut usize) -> Result<Geometry> {
    ensure!(
        o.is_object() || o.is_null(),
        "sdf options must be an object"
    );
    let res = match o.get("res") {
        Some(v) => super::count(v, DEFAULT_RES, MIN_RES, MAX_RES, "res")?,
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
    ensure!(
        arr.len() <= MAX_OPS,
        "sdf ops supports at most {MAX_OPS} primitives"
    );
    ensure!(
        arr.len() * res.pow(3) <= 100_000_000,
        "reduce res or split the SDF into fewer operations"
    );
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
        * 0.25;
    ensure!(blend.is_finite(), "sdf blend k sum is too large");
    lo -= DVec3::splat(blend);
    hi += DVec3::splat(blend);
    if let Some((elo, ehi)) = explicit {
        lo = elo;
        hi = ehi;
    } else {
        ensure!(
            within_limit(lo) && within_limit(hi),
            "reduce coordinates or blend k, or supply explicit SDF bounds within ±1e6"
        );
    }
    let span = hi - lo;
    let max_span = span.x.max(span.y).max(span.z);
    let pad = max_span * (0.02 + 2.0 / (res as f64 - 4.0));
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
    *evaluations = evaluations.saturating_add(arr.len() * res.pow(3));
    ensure!(
        *evaluations <= 128_000_000,
        "SDF script budget exceeded; reduce res or the number of operations"
    );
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
