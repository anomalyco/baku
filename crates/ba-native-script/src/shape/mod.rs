//! Immutable mesh handles live for one script evaluation. Geometry stays on
//! the Rust side of the VM boundary; only commit changes the draft scene.
mod edges;
mod extrude;
mod modify;
mod placement;
mod round;
mod sdf;
mod solids;
mod sweep;

use crate::{Draft, Geometry, Object};
use anyhow::{Context, Result, bail, ensure};
use glam::{DVec3, Vec3};
use serde_json::{Value, json};

fn num(v: &Value, label: &str) -> Result<f32> {
    v.as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
        .with_context(|| format!("{label}: use a finite number"))
}

fn positive(v: &Value, label: &str) -> Result<f32> {
    let n = num(v, label)?;
    ensure!(n > 0., "{label}: use a positive number");
    Ok(n)
}

fn count(v: &Value, default: usize, min: usize, max: usize, label: &str) -> Result<usize> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_f64()
        .filter(|x| x.fract() == 0. && *x >= min as f64 && *x <= max as f64)
        .map(|x| x as usize)
        .with_context(|| format!("{label}: use an integer in {min}..={max}"))
}

fn point(v: &Value, label: &str) -> Result<Vec3> {
    ensure!(
        v.as_array().is_some_and(|a| a.len() == 3),
        "{label}: use [x,y,z]"
    );
    Ok(Vec3::new(
        num(&v[0], label)?,
        num(&v[1], label)?,
        num(&v[2], label)?,
    ))
}

fn flag(v: &Value, default: bool, label: &str) -> Result<bool> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_bool()
        .with_context(|| format!("{label}: use true or false"))
}

fn bounds(g: &Geometry) -> (Vec3, Vec3) {
    g.positions.iter().map(|&p| Vec3::from_array(p)).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

fn orient(g: &mut Geometry) {
    let Some(&p) = g.positions.first() else {
        return;
    };
    let origin = Vec3::from_array(p).as_dvec3();
    let volume: f64 = g
        .indices
        .iter()
        .map(|t| {
            let [a, b, c] =
                t.map(|i| DVec3::from(Vec3::from_array(g.positions[i as usize])) - origin);
            a.dot(b.cross(c))
        })
        .sum();
    if volume < 0. {
        for face in &mut g.indices {
            face.swap(1, 2);
        }
    }
}

fn check_size(verts: usize, tris: usize) -> Result<()> {
    ensure!(
        verts <= 1_000_000 && tris <= 2_000_000,
        "reduce copies, resolution or segments to ≤1M vertices and 2M triangles"
    );
    Ok(())
}

// Box UV projection per triangle, with independent seams on the dominant
// normal axis. Keep shared vertices intact for CSG and topology inspection.
pub(crate) fn uv(g: &Geometry) -> Vec<[f32; 2]> {
    let (lo, hi) = bounds(g);
    let size = (hi - lo).max(Vec3::splat(f32::MIN_POSITIVE));
    let mut uv = Vec::with_capacity(3 * g.indices.len());
    for face in &g.indices {
        let xyz = face.map(|i| Vec3::from_array(g.positions[i as usize]));
        let [a, b, c] = xyz;
        let n = (b.as_dvec3() - a.as_dvec3()).cross(c.as_dvec3() - a.as_dvec3());
        let axis = n.abs().max_position();
        uv.extend(xyz.map(|v| {
            let p = (v - lo) / size;
            let u = p[(axis + 1) % 3];
            [if n[axis] < 0. { 1. - u } else { u }, p[(axis + 2) % 3]]
        }));
    }
    uv
}

fn signature(kind: &str) -> Result<(usize, usize, &'static [&'static str])> {
    Ok(match kind {
        "box" => (1, 3, &[]),
        "sphere" => (1, 1, &[]),
        "cyl" => (2, 2, &["axis"]),
        "cone" | "pipe" | "polygon" => (3, 3, &[]),
        "icosphere" => (1, 2, &[]),
        "torus" | "plane" => (2, 2, &[]),
        "revolve" => (1, 1, &[]),
        "extrude2d" => (3, 3, &["holes"]),
        "tube" => (1, 2, &["closed", "caps"]),
        "arcTube" => (6, 6, &[]),
        "sweep" => (2, 2, &["closed", "scale", "twistDeg"]),
        "loft" => (1, 1, &["closed", "capStart", "capEnd"]),
        "sdf" => (1, 1, &["res", "bounds"]),
        "spline" => (1, 2, &[]),
        "bevel" | "fillet" => (2, 3, &[]),
        "add" | "cut" | "intersect" => (1, 1, &["at", "rot", "z0"]),
        "join" | "z0" | "solidify" | "subsurf" | "mirror" => (1, 1, &[]),
        "shell" => (1, 1, &["openTop"]),
        "move" | "align" => (3, 3, &[]),
        "rot" => (3, 4, &[]),
        "scale" | "radial" => (1, 3, &[]),
        "array" => (2, 2, &[]),
        "on" => (1, 1, &["gap"]),
        _ => bail!("unknown shape operation; see ba guide shape"),
    })
}

fn require_solid(geometry: Geometry, fix: &str) -> Result<Geometry> {
    check_size(geometry.positions.len(), geometry.indices.len())?;
    let obj = Object {
        geometry,
        ..Default::default()
    };
    let report = crate::topology::inspect(&obj)?;
    ensure!(
        report["watertight"] == true && report["signed_volume"].as_f64().is_some_and(|v| v > 0.),
        "not a closed positive-volume solid at mesh precision; {fix}"
    );
    Ok(obj.geometry)
}

#[derive(Default)]
pub(crate) struct Arena {
    meshes: Vec<Object>,
    elements: usize,
    sdf_evaluations: usize,
}

impl Arena {
    fn get(&self, id: &Value) -> Result<&Object> {
        id.as_u64()
            .and_then(|n| self.meshes.get(n as usize))
            .context("use a shape created in this script")
    }

    fn store(&mut self, g: Geometry) -> Result<Value> {
        check_size(g.positions.len(), g.indices.len())?;
        ensure!(
            !g.indices.is_empty() && !g.positions.is_empty(),
            "empty mesh; check dimensions and overlap"
        );
        ensure!(
            g.positions.iter().flatten().all(|v| v.abs() <= 1e6),
            "use finite coordinates within ±1e6"
        );
        let (lo, hi) = bounds(&g);
        ensure!(
            (hi - lo).max_element() >= 1e-9,
            "increase the overall part size to at least 1e-9"
        );
        // Even finite coordinates can round onto the same point in f32,
        // e.g. a small part moved far from the origin. Reject it before
        // downstream modeling kernels see collapsed triangles.
        for face in &g.indices {
            let [a, b, c] = face.map(|v| Vec3::from_array(g.positions[v as usize]).as_dvec3());
            ensure!(
                (b - a).cross(c - a).length_squared() > 0.,
                "collapsed triangle; increase dimensions or move closer to the origin"
            );
        }
        self.charge(&g)?;
        let id = self.meshes.len();
        self.meshes.push(Object {
            geometry: g,
            ..Default::default()
        });
        Ok(json!(id))
    }

    fn charge(&mut self, g: &Geometry) -> Result<()> {
        let total = self.elements + g.positions.len() + g.indices.len();
        ensure!(
            total <= 32_000_000 && self.meshes.len() < 100_000,
            "shape budget exceeded; reduce copies or resolution"
        );
        self.elements = total;
        Ok(())
    }

    pub(crate) fn call(&mut self, draft: &mut Draft, p: &Value) -> Result<Value> {
        let kind = p["kind"].as_str().context("use ba.shape methods")?;
        self.run(draft, kind, p)
            .map_err(|e| anyhow::anyhow!("ba.shape.{kind}: {e:#}"))
    }

    fn run(&mut self, draft: &mut Draft, kind: &str, p: &Value) -> Result<Value> {
        if kind == "bounds" {
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = -lo;
            for obj in &draft.doc.meshes {
                let rec = crate::studio::named(&draft.doc.studio["objects"], &obj.name);
                if !rec.is_some_and(|r| r["studioRig"] != true && r["linked"] != false) {
                    continue;
                }
                let world = obj.transform.matrix();
                for &pos in &obj.geometry.positions {
                    let v = world.transform_point3(Vec3::from_array(pos));
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            return Ok(if lo.is_finite() {
                json!({"min":lo.to_array(),"max":hi.to_array()})
            } else {
                Value::Null
            });
        }
        let id = &p["id"];
        if kind == "stats" {
            let obj = self.get(id)?;
            let stats = crate::topology::inspect(obj)?;
            let g = &obj.geometry;
            let degenerate = g
                .indices
                .iter()
                .filter(|t| {
                    let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
                    (b - a).cross(c - a).length_squared() == 0.
                })
                .count();
            return Ok(json!({"verts":g.positions.len(),"tris":g.indices.len(),
                "watertight":stats["watertight"],"boundary_edges":stats["boundary_edges"],
                "non_manifold":stats["non_manifold_edges"],"volume":stats["signed_volume"],
                "degenerate":degenerate,"bbox":stats["bbox"]}));
        }
        if kind == "commit" {
            let g = self.get(id)?.geometry.clone();
            self.charge(&g)?;
            let name = p["name"].as_str().context("supply a short name")?;
            let result = draft.add("Shape", &json!({"name":name}), g)?;
            draft.dirty = true;
            return Ok(result);
        }
        let a = p["args"]
            .as_array()
            .context("supply positional arguments")?;
        let o = &p["opts"];
        let (min, max, keys) = signature(kind)?;
        ensure!(
            (min..=max).contains(&a.len()),
            "expected {min}..={max} arguments; see ba guide shape"
        );
        for key in o.as_object().context("use an options object")?.keys() {
            let common = id.is_null()
                && kind != "spline"
                && matches!(key.as_str(), "at" | "rot" | "z0" | "segs" | "rings");
            ensure!(
                common || keys.contains(&key.as_str()),
                "unknown option {key}; see ba guide shape"
            );
        }
        if kind == "spline" {
            return sweep::spline(a);
        }
        let g = match kind {
            "box" | "sphere" | "cyl" | "cone" | "icosphere" | "torus" | "pipe" | "polygon"
            | "plane" | "revolve" => solids::build(kind, a, o)?,
            "extrude2d" => extrude::build(a, o)?,
            "tube" | "arcTube" | "sweep" | "loft" => sweep::build(kind, a, o)?,
            "sdf" => sdf::build(a, o, &mut self.sdf_evaluations)?,
            _ => {
                let base = &self.get(id)?.geometry;
                let target = if p["target"].is_null() {
                    None
                } else {
                    Some(&self.get(&p["target"])?.geometry)
                };
                let result = match kind {
                    "add" | "cut" | "intersect" => {
                        let other =
                            target.context("pass another shape as the cutter or operand")?;
                        let positioned;
                        let b = if o.as_object().is_some_and(|m| m.is_empty()) {
                            other
                        } else {
                            positioned = placement::place(other.clone(), o)?;
                            &positioned
                        };
                        require_solid(
                            crate::boolean::combine(base, b, kind)?,
                            "avoid coincident edges or tiny overlaps",
                        )?
                    }
                    "join" => {
                        let others = a[0]
                            .as_array()
                            .filter(|list| !list.is_empty())
                            .context("pass a nonempty array of shapes")?;
                        let mut parts = vec![base];
                        for other in others {
                            parts.push(&self.get(other)?.geometry);
                        }
                        placement::join(&parts)?
                    }
                    "bevel" | "fillet" => {
                        const MASKS: &[&str] = &[
                            "vertical",
                            "horizontal",
                            "top_rim",
                            "bottom_rim",
                            "outer_rim",
                            "rim",
                            "convex",
                            "all",
                        ];
                        let mask = a[0].as_str().unwrap_or_default();
                        ensure!(
                            MASKS.contains(&mask),
                            "use an edge mask: {}",
                            MASKS.join(", ")
                        );
                        let segs = count(
                            a.get(2).unwrap_or(&Value::Null),
                            if kind == "fillet" { 4 } else { 1 },
                            1,
                            64,
                            "segs",
                        )?;
                        let width = positive(&a[1], "width")?;
                        if matches!(mask, "all" | "convex") && round::is_box(base) {
                            round::rounded(base, width, segs)?
                        } else {
                            edges::apply(base, mask, width, segs)?
                        }
                    }
                    "shell" | "solidify" | "subsurf" => modify::apply(base, kind, a, o)?,
                    _ => placement::apply(base, kind, a, target, o)?,
                };
                return self.store(result);
            }
        };
        self.store(placement::place(g, o)?)
    }
}

#[cfg(test)]
mod tests;
