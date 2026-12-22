//! Unified pure-Rust modeling kernel (`ba.shape`, alias `shape`).
//! Immutable per-script mesh handles live in Rust; only explicit commits mutate `Draft`.
mod diag;
mod edges;
mod extrude;
mod import;
mod modify;
mod physics;
mod placement;
mod poly;
mod qa;
mod remesh;
mod rig;
mod round;
mod rulers;
mod sculpt;
mod sdf;
mod solids;
mod sweep;

use crate::{Draft, Geometry, Object};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde_json::{Value, json};
use std::io::Read;

pub(crate) fn num(v: &Value, label: &str) -> Result<f32> {
    v.as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
        .ok_or_else(|| diag::err("BA302", format!("{label} must be a finite number"), Some(&v.to_string()), "pass a finite number", None))
}

pub(crate) fn positive(v: &Value, label: &str) -> Result<f32> {
    let n = num(v, label)?;
    if n <= 0. {
        return Err(diag::err("BA302", format!("{label} must be a positive number"), Some(&n.to_string()), "pass a number strictly greater than 0", None));
    }
    Ok(n)
}

pub(crate) fn count(v: &Value, default: usize, min: usize, max: usize, label: &str) -> Result<usize> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_f64()
        .filter(|x| x.is_finite() && x.fract() == 0. && *x >= min as f64 && *x <= max as f64)
        .map(|x| x as usize)
        .ok_or_else(|| {
            let range = if max == usize::MAX {
                format!("an integer >= {min}")
            } else {
                format!("an integer in {min}..={max}")
            };
            diag::err("BA302", format!("{label} must be {range}"), Some(&v.to_string()), "", None)
        })
}

pub(crate) fn point(v: &Value, label: &str) -> Result<Vec3> {
    if let Some(obj) = v.as_object()
        && let Some(pos) = obj.get("pos")
    {
        return point(pos, label);
    }
    ensure!(
        v.as_array().is_some_and(|a| a.len() == 3),
        "error[BA302]: {label} must be [x, y, z] | got: {v}"
    );
    Ok(Vec3::new(num(&v[0], label)?, num(&v[1], label)?, num(&v[2], label)?))
}

pub(crate) fn flag(v: &Value, default: bool, label: &str) -> Result<bool> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_bool()
        .ok_or_else(|| diag::err("BA302", format!("{label} must be true or false"), Some(&v.to_string()), "", None))
}

pub(crate) fn bounds(g: &Geometry) -> (Vec3, Vec3) {
    g.positions.iter().map(|&p| Vec3::from_array(p)).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

/// Auto-orient a closed mesh outward: flip all triangles when signed volume is negative.
pub(crate) fn orient(g: &mut Geometry) {
    let Some(&p) = g.positions.first() else {
        return;
    };
    let origin = Vec3::from_array(p).as_dvec3();
    let volume: f64 = g
        .indices
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| DVec3::from(Vec3::from_array(g.positions[i as usize])) - origin);
            a.dot(b.cross(c))
        })
        .sum();
    if volume < 0. {
        for face in &mut g.indices {
            face.swap(1, 2);
        }
    }
}

/// Guard against real `u32` vertex-index and byte-size integer overflow (no arbitrary mesh caps).
pub(crate) fn check_size(verts: usize, tris: usize) -> Result<()> {
    ensure!(
        u32::try_from(verts).is_ok()
            && verts.checked_mul(std::mem::size_of::<[f32; 3]>()).is_some()
            && tris.checked_mul(std::mem::size_of::<[u32; 3]>()).is_some()
            && tris.checked_mul(3).and_then(|c| u32::try_from(c).ok()).is_some(),
        "error[BA302]: mesh buffer index overflow ({verts} verts, {tris} tris)"
    );
    Ok(())
}

/// Box UV projection per triangle with independent seams on the dominant normal axis.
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

pub(crate) fn require_solid(geometry: Geometry, fix: &str) -> Result<Geometry> {
    check_size(geometry.positions.len(), geometry.indices.len())?;
    let obj = Object { geometry, ..Default::default() };
    let report = crate::topology::inspect(&obj)?;
    if report["watertight"] != true || !report["signed_volume"].as_f64().is_some_and(|v| v > 0.) {
        return Err(diag::err("BA305", "not a closed positive-volume solid at mesh precision", None, fix, None));
    }
    Ok(obj.geometry)
}

fn png_size(root: Option<&std::path::Path>, rel: &str) -> Result<Value> {
    let base = root.context("error[BA105]: pass --root DIR when loading decal/image textures")?;
    let path = if std::path::Path::new(rel).is_absolute() {
        std::path::PathBuf::from(rel)
    } else {
        base.join(rel)
    };
    let canon = path.canonicalize().with_context(|| {
        format!("error[BA105]: image file not found: '{rel}' | help: verify the path is inside --root DIR")
    })?;
    let base_canon = base.canonicalize()?;
    ensure!(
        canon.starts_with(&base_canon),
        "error[BA105]: image path '{rel}' escapes --root directory"
    );
    let mut buf = [0u8; 24];
    std::fs::File::open(&canon)?
        .read_exact(&mut buf)
        .with_context(|| format!("error[BA105]: '{rel}' is truncated or not a valid PNG image"))?;
    ensure!(
        &buf[..8] == b"\x89PNG\r\n\x1a\n" && &buf[12..16] == b"IHDR",
        "error[BA105]: '{rel}' must be a standard PNG image with an IHDR header"
    );
    let w = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let h = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
    ensure!(w > 0 && h > 0, "error[BA105]: '{rel}' has zero dimensions");
    Ok(json!({"width": w, "height": h}))
}

fn make_decal_quad(g: &Geometry, opts: &Value) -> Result<Geometry> {
    let side = opts.get("face").and_then(Value::as_str).unwrap_or("front");
    let (origin, u, v, n, fw, fh) = modify::face_frame(g, side)?;
    let (au, av) = match opts.get("at") {
        None | Some(Value::Null) => (0.5, 0.5),
        Some(Value::Array(arr)) if arr.len() == 2 => (num(&arr[0], "at[0]")?, num(&arr[1], "at[1]")?),
        Some(other) => return Err(diag::err("BA104", "decal 'at' must be [u, v] in 0..1", Some(&other.to_string()), "", None)),
    };
    let w = positive(&opts["w"], "decal width")?;
    let h = positive(&opts["h"], "decal height")?;
    let rot_deg = opts.get("rot").filter(|x| !x.is_null()).map(|x| num(x, "rot")).transpose()?.unwrap_or(0.);
    let offset = opts.get("offset").filter(|x| !x.is_null()).map(|x| num(x, "offset")).transpose()?.unwrap_or(0.0005);
    let (s, c) = rot_deg.to_radians().sin_cos();
    let ru = u * c + v * s;
    let rv = -u * s + v * c;
    let center = origin + u * ((au - 0.5) * fw) + v * ((av - 0.5) * fh) + n * offset;
    let hw = w * 0.5;
    let hh = h * 0.5;
    let positions = vec![
        (center - ru * hw - rv * hh).to_array(),
        (center + ru * hw - rv * hh).to_array(),
        (center + ru * hw + rv * hh).to_array(),
        (center - ru * hw + rv * hh).to_array(),
    ];
    let indices = vec![[0, 1, 2], [0, 2, 3]];
    Ok(Geometry { positions, indices })
}

fn user_part_names(draft: &Draft) -> Vec<&str> {
    draft
        .doc
        .meshes
        .iter()
        .filter(|o| {
            crate::studio::named(&draft.doc.studio["objects"], &o.name)
                .is_none_or(|r| r["studioRig"] != true && r["isDecal"] != true && r["linked"] != false)
        })
        .map(|o| o.name.as_str())
        .collect()
}

#[derive(Default)]
pub(crate) struct Arena {
    meshes: Vec<Object>,
    polys: Vec<Option<poly::PolyMesh>>,
    pub(crate) warnings: Vec<Value>,
    pub(crate) used: bool,
}

impl Arena {
    fn get(&self, id: &Value) -> Result<&Object> {
        id.as_u64()
            .and_then(|n| self.meshes.get(n as usize))
            .context("error[BA301]: pass a Shape created in this script")
    }

    fn get_poly(&self, id: &Value) -> Result<poly::PolyMesh> {
        let idx = id
            .as_u64()
            .map(|n| n as usize)
            .filter(|&n| n < self.meshes.len())
            .context("error[BA301]: pass a Shape created in this script")?;
        if let Some(pm) = &self.polys[idx] {
            Ok(pm.clone())
        } else {
            Ok(poly::PolyMesh::from_geometry(&self.meshes[idx].geometry, &std::collections::BTreeMap::new()))
        }
    }

    fn peek_poly(&self, id: &Value) -> Option<&poly::PolyMesh> {
        id.as_u64()
            .and_then(|n| self.polys.get(n as usize))
            .and_then(Option::as_ref)
    }

    fn store(&mut self, g: Geometry) -> Result<Value> {
        self.store_with_poly(g, None)
    }

    fn store_poly(&mut self, mut pm: poly::PolyMesh) -> Result<Value> {
        let mut g = pm.to_geometry()?;
        orient(&mut g);
        // Sync oriented winding if orient() flipped triangles on an inverted closed shell
        pm.positions = g.positions.clone();
        self.store_with_poly(g, Some(pm))
    }

    fn store_with_poly(&mut self, mut g: Geometry, mut pm: Option<poly::PolyMesh>) -> Result<Value> {
        check_size(g.positions.len(), g.indices.len())?;
        let has_degen = |g: &Geometry| {
            g.indices.iter().any(|t| {
                let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
                let ab = b - a;
                let ac = c - a;
                let bc = c - b;
                let scale = ab.length_squared().max(ac.length_squared()).max(bc.length_squared());
                let n = ab.cross(ac);
                !n.is_finite() || n.length() <= 64. * f64::EPSILON * scale
            })
        };
        if has_degen(&g)
            && let Some(repaired) = crate::boolean::repair_degenerates(&g)
            && !repaired.indices.is_empty()
        {
            if repaired.positions.len() != g.positions.len() {
                pm = None;
            }
            g = repaired;
        }
        ensure!(!g.indices.is_empty() && !g.positions.is_empty(), "error[BA303]: empty mesh; check dimensions and overlap");
        // IEEE-754 f32 precision check: ensure coordinates can be squared in f32 without overflow.
        ensure!(
            g.positions.iter().flatten().all(|&v| v.is_finite() && (v * v).is_finite()),
            "error[BA302]: coordinates exceed f32 finite squared precision"
        );
        let (lo, hi) = bounds(&g);
        let max_dim = (hi - lo).max_element();
        ensure!(
            max_dim > 0. && (max_dim * max_dim) >= f32::MIN_POSITIVE,
            "error[BA302]: part size underflows normal f32 area precision"
        );
        if let Some(p) = &mut pm {
            if p.positions.len() == g.positions.len() {
                p.positions = g.positions.clone();
            } else {
                pm = None;
            }
        }
        let id = self.meshes.len();
        self.meshes.push(Object { geometry: g, ..Default::default() });
        self.polys.push(pm);
        Ok(json!(id))
    }

    pub(crate) fn qa(&self, draft: &Draft, opts: &Value) -> Result<Value> {
        let mut rep = qa::inspect_scene(draft, opts)?;
        if !self.warnings.is_empty()
            && let Some(arr) = rep["warnings"].as_array_mut()
        {
            arr.extend(self.warnings.iter().cloned());
        }
        Ok(rep)
    }

    pub(crate) fn call(&mut self, draft: &mut Draft, p: &Value) -> Result<Value> {
        self.used = true;
        let kind = p["kind"].as_str().context("error[BA301]: missing shape op kind")?;
        match kind {
            "bounds" => {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = -lo;
                for obj in &draft.doc.meshes {
                    let rec = crate::studio::named(&draft.doc.studio["objects"], &obj.name);
                    if !rec.is_some_and(|r| r["studioRig"] != true && r["isDecal"] != true && r["linked"] != false) {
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
                    json!({"min": lo.to_array(), "max": hi.to_array(), "size": (hi - lo).to_array(), "center": ((lo + hi) * 0.5).to_array()})
                } else {
                    Value::Null
                });
            }
            "obj_bounds" => {
                let name = p["name"].as_str().context("missing name")?;
                let obj = draft.doc.meshes.iter().find(|o| o.name == name).ok_or_else(|| {
                    let names = user_part_names(draft);
                    diag::unknown("BA202", "part", name, &names, |h| format!("doc.get(\"{h}\")"))
                })?;
                let m = obj.transform.matrix();
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = -lo;
                for &pos in &obj.geometry.positions {
                    let v = m.transform_point3(Vec3::from_array(pos));
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                return Ok(if lo.is_finite() {
                    json!({"min": lo.to_array(), "max": hi.to_array(), "size": (hi - lo).to_array(), "center": ((lo + hi) * 0.5).to_array()})
                } else {
                    Value::Null
                });
            }
            "from_object" => {
                let name = p["name"].as_str().context("missing name")?;
                let obj = draft.doc.meshes.iter().find(|o| o.name == name).ok_or_else(|| {
                    let names = user_part_names(draft);
                    diag::unknown("BA202", "part", name, &names, |h| format!("doc.toShape(\"{h}\")"))
                })?;
                let m = obj.transform.matrix();
                let mut g = obj.geometry.clone();
                for pos in &mut g.positions {
                    *pos = m.transform_point3(Vec3::from_array(*pos)).to_array();
                }
                if m.determinant() < 0. {
                    for t in &mut g.indices {
                        t.swap(1, 2);
                    }
                }
                let mut creases = std::collections::BTreeMap::new();
                if let Some(rec) = crate::studio::named(&draft.doc.studio["objects"], name)
                    && let Some(arr) = rec["shapeCreases"].as_array()
                {
                    for item in arr {
                        if let (Some(u), Some(v), Some(w)) =
                            (item[0].as_u64(), item[1].as_u64(), item[2].as_f64())
                        {
                            let (u, v) = (u as u32, v as u32);
                            if (u as usize) < g.positions.len()
                                && (v as usize) < g.positions.len()
                                && w > 0.0
                            {
                                creases.insert(poly::edge_key(u, v), (w as f32).clamp(0.0, 1.0));
                            }
                        }
                    }
                }
                let pm = (!creases.is_empty()).then(|| poly::PolyMesh::from_geometry(&g, &creases));
                return self.store_with_poly(g, pm);
            }
            "stats" => {
                let obj = self.get(&p["id"])?;
                let creases_cnt = self.peek_poly(&p["id"]).map_or(0, |pm| pm.creases.len());
                let stats = crate::topology::inspect(obj)?;
                let g = &obj.geometry;
                let (lo, hi) = bounds(g);
                let degenerate = g
                    .indices
                    .iter()
                    .filter(|t| {
                        let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
                        let ab = b - a;
                        let ac = c - a;
                        let bc = c - b;
                        let scale = ab.length_squared().max(ac.length_squared()).max(bc.length_squared());
                        let n = ab.cross(ac);
                        !n.is_finite() || n.length() <= 64. * f64::EPSILON * scale
                    })
                    .count();
                return Ok(json!({
                    "verts": g.positions.len(),
                    "tris": g.indices.len(),
                    "creased_edges": creases_cnt,
                    "watertight": stats["watertight"],
                    "boundary_edges": stats["boundary_edges"],
                    "non_manifold": stats["non_manifold_edges"],
                    "degenerate": degenerate,
                    "volume": stats["signed_volume"],
                    "bbox": {"min": lo.to_array(), "max": hi.to_array()},
                    "size": (hi - lo).to_array(),
                    "center": ((lo + hi) * 0.5).to_array(),
                }));
            }
            "faces_inspect" => {
                let pm = self.get_poly(&p["id"])?;
                return poly::inspect_faces(&pm, &p["selector"]);
            }
            "edges_inspect" => {
                let pm = self.get_poly(&p["id"])?;
                return poly::inspect_edges(&pm, &p["selector"]);
            }
            "face_frame" => {
                let g = &self.get(&p["id"])?.geometry;
                let side = p["side"].as_str().unwrap_or("top");
                let (origin, u, v, n, fw, fh) = modify::face_frame(g, side)?;
                return Ok(json!({"origin": origin.to_array(), "u": u.to_array(), "v": v.to_array(), "n": n.to_array(), "w": fw, "h": fh}));
            }
            "png_size" => {
                let rel = p["path"].as_str().context("error[BA105]: decal path must be a string")?;
                return png_size(draft.root.as_deref(), rel);
            }
            "decal_quad" => {
                let g = &self.get(&p["id"])?.geometry.clone();
                let quad = make_decal_quad(g, &p["opts"])?;
                return self.store(quad);
            }
            "commit" => {
                let g = self.get(&p["id"])?.geometry.clone();
                let creases_json: Vec<Value> = self
                    .peek_poly(&p["id"])
                    .into_iter()
                    .flat_map(|pm| pm.creases.iter())
                    .filter(|(_, w)| **w > 1e-6)
                    .map(|(&(u, v), &w)| json!([u, v, w]))
                    .collect();
                let name = p["name"].as_str().context("error[BA201]: supply a part name")?;
                let replace = p["replace"].as_bool().unwrap_or(false);
                if replace
                    && let Some(existing) = draft.doc.meshes.iter_mut().find(|m| m.name == name)
                {
                    existing.geometry = g;
                    existing.transform = crate::Transform::default();
                    draft.dirty = true;
                    return Ok(json!({"object": name, "replaced": true, "creases": creases_json}));
                }
                let mut result = draft.add("Shape", &json!({"name": name}), g)?;
                result["creases"] = json!(creases_json);
                draft.dirty = true;
                return Ok(result);
            }
            "qa" => return self.qa(draft, &p["opts"]),
            "clearance" => {
                let a = p["a"].as_str().context("missing a")?;
                let b = p["b"].as_str().context("missing b")?;
                return qa::pair_clearance(draft, a, b);
            }
            "surfaces" => return qa::surfaces(draft, &p["names"]),
            "nearest" => {
                let needle = p["input"].as_str().unwrap_or_default();
                let cands: Vec<&str> = p["candidates"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                return Ok(json!(diag::nearest(needle, &cands, 3)));
            }
            "warnings" => return Ok(json!(self.warnings)),
            "spline" => {
                let a = p["args"].as_array().context("expected args")?;
                return sweep::spline(a);
            }
            "cloth" => return physics::cloth(draft, &p["opts"]),
            "fluid" => return physics::fluid(draft, &p["opts"]),
            "rigid" => return physics::rigid(draft, &p["opts"]),
            "cloth_presets" => return Ok(physics::cloth_presets()),
            "fluid_presets" => return Ok(physics::fluid_presets()),
            "import" => return import::import_file(draft, &p["opts"]),
            "compare" => return import::compare_meshes(draft, &p["opts"]),
            "rig_validate" => return rig::validate(&p["opts"]),
            "skin" => return rig::compute_skin(draft, &p["opts"]),
            "exact_clearance" => {
                let a = p["a"].as_str().context("missing a")?;
                let b = p["b"].as_str().context("missing b")?;
                return qa::exact_pair_clearance(draft, a, b);
            }
            "exact_overlaps" => {
                let tol = p["tol"].as_f64().unwrap_or(0.0) as f32;
                return Ok(qa::exact_overlaps(draft, tol));
            }
            "sdf_tree" => {
                let g = sdf::build_tree(self, &p["tree"], &p["opts"])?;
                return self.store(g);
            }
            "ortho_rulers" => {
                let (axes, grid) = rulers::build_ortho_rulers(&p["opts"])?;
                let axes_id = self.store(axes)?;
                let grid_id = self.store(grid)?;
                return Ok(json!({ "axes": axes_id, "grid": grid_id }));
            }
            _ => {}
        }

        let a = p["args"].as_array().context("error[BA301]: missing args")?;
        let o = &p["opts"];
        let id = &p["id"];

        if id.is_null() {
            let g = match kind {
                "box" | "rbox" | "wedge" | "dome" | "capsule" | "cushion" | "gear" | "strut"
                | "sheet" | "icosphere" | "sphere" | "torus" | "pipe" | "polygon" | "cyl"
                | "cone" | "plane" | "revolve" | "text3d" => solids::build(kind, a, o)?,
                "extrude2d" => extrude::build(a, o)?,
                "tube" | "arcTube" | "sweep" | "loft" => sweep::build(kind, a, o)?,
                "sdf" => sdf::build(a, o)?,
                other => {
                    return Err(diag::unknown(
                        "BA301",
                        "shape builder",
                        other,
                        &["box","rbox","cyl","cone","sphere","icosphere","capsule","dome","wedge","torus","pipe","polygon","plane","cushion","gear","text3d","strut","revolve","extrude","loft","sweep","tube","arcTube","sheet","sdf"],
                        |h| format!("{h}(...)"),
                    ));
                }
            };
            return self.store(placement::place(g, o)?);
        }

        let base = self.get(id)?.geometry.clone();
        let base_poly = self.peek_poly(id).cloned();
        let target = if p["target"].is_null() {
            None
        } else {
            Some(self.get(&p["target"])?.geometry.clone())
        };
        match kind {
            "extrude_faces" => {
                let mut pm = self.get_poly(id)?;
                let sel = a.first().unwrap_or(&Value::Null);
                let dist = num(a.get(1).unwrap_or(&Value::Null), "dist")?;
                poly::extrude_faces(&mut pm, sel, dist, o)?;
                return self.store_poly(pm);
            }
            "inset_faces" => {
                let mut pm = self.get_poly(id)?;
                let sel = a.first().unwrap_or(&Value::Null);
                let thickness = positive(a.get(1).unwrap_or(&Value::Null), "thickness")?;
                poly::inset_faces(&mut pm, sel, thickness, o)?;
                return self.store_poly(pm);
            }
            "loop_cut" => {
                let mut pm = self.get_poly(id)?;
                let ax = a.first().unwrap_or(&Value::Null);
                let pos = a.get(1).unwrap_or(&Value::Null);
                poly::loop_cut(&mut pm, ax, pos, o)?;
                return self.store_poly(pm);
            }
            "bevel_edges" => {
                let mut pm = self.get_poly(id)?;
                let sel = a.first().unwrap_or(&Value::Null);
                let width = positive(a.get(1).unwrap_or(&Value::Null), "width")?;
                poly::bevel_edges(&mut pm, sel, width, o)?;
                return self.store_poly(pm);
            }
            "edge_crease" => {
                let mut pm = self.get_poly(id)?;
                let sel = a.first().unwrap_or(&Value::Null);
                let weight = num(a.get(1).unwrap_or(&Value::Null), "weight")?;
                poly::set_crease(&mut pm, sel, weight)?;
                return self.store_poly(pm);
            }
            "mirror_x" | "symmetrize" => {
                let mut pm = self.get_poly(id)?;
                let ax_s = a.first().and_then(Value::as_str).unwrap_or("x");
                let ax = match ax_s.trim().to_ascii_lowercase().as_str() {
                    "x" | "+x" | "-x" => 0,
                    "y" | "+y" | "-y" => 1,
                    "z" | "+z" | "-z" => 2,
                    other => return Err(diag::unknown("BA302", "axis", other, &["x", "y", "z"], |h| format!("\"{h}\""))),
                };
                poly::mirror_axis(&mut pm, ax, o)?;
                return self.store_poly(pm);
            }
            "subdiv" | "subsurf" => {
                let levels = count(a.first().unwrap_or(&Value::Null), 1, 0, 8, "levels")? as u32;
                let pm = self.get_poly(id)?;
                let sub = poly::subdiv_catmull_clark(&pm, levels)?;
                return self.store_poly(sub);
            }
            "voxel_remesh" => {
                let remeshed = remesh::voxel_remesh(&base, a, o)?;
                return self.store(remeshed);
            }
            "sculpt" => {
                let sculpted = sculpt::apply_strokes(&base, a, o)?;
                let carried = base_poly.filter(|pm| pm.positions.len() == sculpted.positions.len());
                return self.store_with_poly(sculpted, carried);
            }
            "grab" | "clay" | "sculpt_crease" | "ridge" | "pinch" | "flatten" | "inflate" | "deflate" | "sculpt_smooth" => {
                let bname = match kind {
                    "sculpt_crease" => "crease",
                    "sculpt_smooth" => "smooth",
                    other => other,
                };
                let sculpted = sculpt::apply_single_brush(&base, bname, a, o)?;
                let carried = base_poly.filter(|pm| pm.positions.len() == sculpted.positions.len());
                return self.store_with_poly(sculpted, carried);
            }
            _ => {}
        }
        let result = match kind {
            "add" | "cut" | "intersect" => {
                let other = target.as_ref().context("error[BA301]: pass another Shape as operand")?;
                let b = if o.as_object().is_some_and(|m| m.is_empty()) {
                    other.clone()
                } else {
                    placement::place(other.clone(), o)?
                };
                if kind == "cut" {
                    let (a0, a1) = bounds(&base);
                    let (b0, b1) = bounds(&b);
                    let overlap = a0.x <= b1.x + 1e-5 && b0.x <= a1.x + 1e-5
                        && a0.y <= b1.y + 1e-5 && b0.y <= a1.y + 1e-5
                        && a0.z <= b1.z + 1e-5 && b0.z <= a1.z + 1e-5;
                    if !overlap {
                        self.warnings.push(json!({
                            "code": "BA308",
                            "message": "disjoint cut() left target unchanged",
                            "fix": "move cutter to intersect target bounds"
                        }));
                        return self.store(base);
                    }
                }
                crate::boolean::combine(&base, &b, kind)?
            }
            "join" => {
                let others = a.first().and_then(Value::as_array).filter(|l| !l.is_empty()).context("error[BA301]: pass a nonempty array of shapes")?;
                let mut owned = Vec::with_capacity(others.len());
                for other in others {
                    owned.push(self.get(other)?.geometry.clone());
                }
                let mut parts: Vec<&Geometry> = vec![&base];
                parts.extend(owned.iter());
                placement::join(&parts)?
            }
            "bevel" | "fillet" => {
                const MASKS: &[&str] = &["vertical", "horizontal", "top_rim", "bottom_rim", "outer_rim", "rim", "convex", "all"];
                let first = a.first().unwrap_or(&Value::Null);
                let width_val = a.get(1).unwrap_or(&Value::Null);
                if first.is_object() || first.is_array() {
                    let mut pm = self.get_poly(id)?;
                    let width = positive(width_val, "width")?;
                    let segs = count(a.get(2).unwrap_or(&Value::Null), if kind == "fillet" { 4 } else { 1 }, 1, 32, "segs")?;
                    poly::bevel_edges(&mut pm, first, width, &json!({ "segs": segs }))?;
                    return self.store_poly(pm);
                }
                if first.is_number() && width_val.is_null() {
                    return Err(diag::err(
                        "BA306",
                        format!("{kind}() requires an edge mask before width"),
                        Some(&first.to_string()),
                        format!("valid masks: {}", MASKS.join(", ")),
                        Some(&format!(".{kind}(\"all\", {first})")),
                    ));
                }
                let mask = first.as_str().unwrap_or_default();
                if !MASKS.contains(&mask) {
                    let w_str = if width_val.is_null() { "0.01".to_owned() } else { width_val.to_string() };
                    return Err(diag::unknown("BA306", "edge mask", mask, MASKS, |h| format!(".{kind}(\"{h}\", {w_str})")));
                }
                let segs = count(a.get(2).unwrap_or(&Value::Null), if kind == "fillet" { 4 } else { 1 }, 1, usize::MAX, "segs")?;
                let width = positive(width_val, "width")?;
                if matches!(mask, "all" | "convex") && round::is_box(&base) {
                    round::rounded(&base, width, segs).map_err(|e| {
                        let (lo, hi) = bounds(&base);
                        let sz = hi - lo;
                        let half = sz.min_element() * 0.5;
                        diag::err("BA304", format!("{kind} radius {width} is too large for box {:.4} x {:.4} x {:.4} ({e})", sz.x, sz.y, sz.z), Some(&width.to_string()), format!("must be strictly less than half shortest side ({half:.4})"), Some(&format!(".{kind}(\"{mask}\", {:.4})", half * 0.8)))
                    })?
                } else {
                    edges::apply(&base, mask, width, segs).map_err(|e| {
                        let msg = e.to_string().replace('\n', " ");
                        if msg.contains("no ") || msg.contains("match") {
                            diag::err("BA306", format!("{kind}('{mask}', {width}): {msg}"), Some(mask), "rbox/sphere/cushion edges are already rounded; adjust rbox() corner radii directly instead of calling bevel/fillet", None)
                        } else {
                            anyhow::anyhow!(msg)
                        }
                    })?
                }
            }
            "shell" | "solidify" => modify::apply(&base, kind, a, o)?,
            "deform" => modify::deform(&base, a, o)?,
            "cleave" => modify::cleave(&base, a, o)?,
            "flip" => modify::flip(&base, a, o)?,
            "mirror" => modify::mirror_pair(&base, a, o)?,
            "grid" => modify::grid(&base, a)?,
            "recess" | "hole" | "louver" => modify::detail(&base, kind, a, o)?,
            _ => placement::apply(&base, kind, a, target.as_ref(), o)?,
        };
        let carried = if matches!(kind, "move" | "rot" | "scale" | "z0" | "on" | "align") {
            base_poly.filter(|pm| pm.positions.len() == result.positions.len())
        } else if kind == "flip" {
            base_poly
                .filter(|pm| pm.positions.len() == result.positions.len())
                .map(|mut pm| {
                    for f in &mut pm.faces {
                        f.reverse();
                    }
                    pm
                })
        } else {
            None
        };
        self.store_with_poly(result, carried)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod extended_tests;
#[cfg(test)]
mod sculpt_tests;