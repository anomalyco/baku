//! mesh.compare: distances, region clearances and silhouettes of two evaluated surfaces.

mod raster;
mod solid;

use super::evaluate::{
    frame_number, layers, mesh_object, scene_meshes, sweep, with_viewport_stacks,
};
use super::inspect::triangle_faces;
use crate::native_core_ops::geom::author::Handle;
use crate::native_core_ops::geom::bvh::TriBvh;
use crate::native_core_ops::geom::capture::{self, Surface};
use crate::native_core_ops::geom::math::V3;
use crate::native_core_ops::support::{
    elapsed_ms, f64_param, i64_param, invalid_state, shim, str_param, validation,
};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use rayon::prelude::*;
use serde_json::{Value, json};
use solid::Solid;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The attribute that names each vertex's or face's region.
const REGION_ID: &str = "regionId";
/// `Attribute.data_type`: a 32-bit integer, a float.
const TYPE_INT32: i64 = 3;
const TYPE_FLOAT: i64 = 5;
/// `Attribute.domain`: vertices, faces.
const DOMAIN_POINT: i64 = 0;
const DOMAIN_FACE: i64 = 2;

pub fn register(reg: &mut NativeRegistry) {
    reg.register("mesh.compare", handle);
}

fn heatmap_dimensions(
    frames: usize,
    views: usize,
    resolution: usize,
) -> Result<(u32, u32), CommandError> {
    let width = views
        .checked_mul(resolution)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| validation("heatmap dimensions overflow"))?;
    let height = frames
        .checked_mul(resolution)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| validation("heatmap dimensions overflow"))?;
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| {
            usize::try_from(height)
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .ok_or_else(|| validation("heatmap dimensions overflow"))?;
    pixels
        .checked_mul(3)
        .ok_or_else(|| validation("heatmap dimensions overflow"))?;
    Ok((width, height))
}

type Face = [u32; 3];

#[derive(Default)]
struct Region {
    vertices: Vec<usize>,
    faces: Vec<Face>,
}

/// An evaluated world-space surface without loose vertices.
struct Mesh {
    points: Vec<V3>,
    faces: Vec<Face>,
    regions: BTreeMap<String, Region>,
    bvh: TriBvh,
}

/// What the elements of a region attribute are.
enum Domain {
    Point,
    Face,
}

/// Whether a mesh keeps an attribute named `name` in the per-domain layers of an older file
/// format.
fn layered(mesh: ba_data_abi::blend::Value<'_>, name: &str) -> bool {
    layers(mesh)
        .into_iter()
        .any(|(_, layer)| layer.string("name") == name)
}

/// The mesh's `regionId` attribute: its domain and one number per element of it, or `None`
/// without one. Its record says what it holds; a count of values does not, since a mesh can
/// have as many faces as vertices.
fn region_ids(
    engine: &NativeEngine,
    object: Handle,
) -> Result<Option<(Domain, Vec<f64>)>, CommandError> {
    let Some(mesh) = engine.value(object).map_err(shim)?.follow("data") else {
        return Ok(None);
    };
    let count = usize::try_from(mesh.int("attribute_storage.dna_attributes_num")).unwrap_or(0);
    let record = mesh
        .array("attribute_storage.dna_attributes")
        .take(count)
        .find(|attribute| attribute.string("name") == REGION_ID);
    let Some(record) = record else {
        // Older files keep attributes in per-domain layers, which the engine does not read.
        if layered(mesh, REGION_ID) {
            return Err(invalid_state(
                "regionId is stored in a layer of an older file format, which cannot be read",
            )
            .with_hint("Save the file in the current format, or pass regions \"none\"."));
        }
        return Ok(None);
    };
    let kind = record.int("data_type");
    if kind != TYPE_INT32 && kind != TYPE_FLOAT {
        return Err(validation("regionId must be INT or FLOAT"));
    }
    let domain = match record.int("domain") {
        DOMAIN_POINT => Domain::Point,
        DOMAIN_FACE => Domain::Face,
        _ => return Err(validation("regionId must have POINT or FACE domain")),
    };
    let values = if kind == TYPE_INT32 {
        engine
            .foreach_get_ints(object, "attributes", REGION_ID, 1)
            .map_err(shim)?
            .into_iter()
            .map(f64::from)
            .collect()
    } else {
        engine
            .foreach_get_floats(object, "attributes", REGION_ID, 1)
            .map_err(shim)?
            .into_iter()
            .map(f64::from)
            .collect()
    };
    Ok(Some((domain, values)))
}

/// The surface's regions: by `regionId`, else by each vertex's dominant vertex group, else by
/// material slot. The first two are authored per vertex or face, so they apply only while
/// evaluation keeps the authored vertices and faces; a generated mesh has material regions.
fn regions(
    engine: &NativeEngine,
    object: Handle,
    name: &str,
    surface: &Surface,
    selection: &Value,
) -> Result<BTreeMap<String, Region>, CommandError> {
    let wanted = |key: &str| {
        selection
            .as_array()
            .is_none_or(|names| names.iter().any(|n| n == key))
    };
    let base = engine.mesh_read(object).ok();
    let authored = base
        .as_ref()
        .and_then(|base| Some((base, triangle_faces(surface, base)?)));
    let eval_poly = if authored.is_none() {
        engine
            .evaluated_polygon_mesh(object)
            .ok()
            .flatten()
            .filter(|m| m.positions.len() == surface.positions.len())
    } else {
        None
    };
    let (ids, groups) = match (&authored, &eval_poly) {
        // Group names are on the mesh, or on the object in older files.
        (Some(_), _) => (
            region_ids(engine, object)?,
            engine.mesh_vertex_group_names(object).map_err(shim)?,
        ),
        (None, Some(poly)) if !poly.weights.is_empty() => (
            None,
            engine.mesh_vertex_group_names(object).map_err(shim)?,
        ),
        _ => (None, Vec::new()),
    };
    let mut labels = vec![None; surface.positions.len()];
    let mut by_face = None;
    let mut keys = vec![];
    if let (Some((domain, values)), Some((base, tri_face))) = (ids, &authored) {
        let mut seen = BTreeMap::new();
        let mut mapped = vec![];
        for v in values {
            if !v.is_finite() {
                return Err(validation("non-finite regionId"));
            }
            let id = *seen
                .entry(if v == 0. { 0 } else { v.to_bits() })
                .or_insert_with(|| {
                    let i = keys.len();
                    keys.push(v.to_string());
                    i
                });
            mapped.push(Some(id))
        }
        match domain {
            Domain::Point if mapped.len() == labels.len() => labels = mapped,
            Domain::Face if mapped.len() == base.face_count() => {
                by_face = Some(tri_face.iter().map(|&f| mapped[f as usize]).collect())
            }
            _ => {
                return Err(validation(
                    "regionId does not hold one value per element of its domain",
                ));
            }
        }
    } else if let Some(weights) = authored
        .as_ref()
        .map(|(base, _)| &base.weights)
        .or_else(|| eval_poly.as_ref().map(|poly| &poly.weights))
        .filter(|_| !groups.is_empty())
    {
        keys = groups;
        for (label, groups) in labels.iter_mut().zip(weights) {
            let mut best = 0.;
            for &(group, weight) in groups {
                if weight > best {
                    best = weight;
                    *label = Some(group as usize)
                }
            }
        }
    } else {
        keys = capture::object(engine, name)?
            .materials
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect();
        if !keys.is_empty() {
            by_face = Some(
                surface
                    .tri_material
                    .iter()
                    .map(|&slot| Some(slot as usize))
                    .collect::<Vec<_>>(),
            )
        }
    }
    let mut parts: Vec<_> = keys
        .iter()
        .map(|k| wanted(k).then(Region::default))
        .collect();
    if by_face.is_none() {
        for (i, &label) in labels.iter().enumerate() {
            if let Some(id) = label
                && let Some(Some(r)) = parts.get_mut(id)
            {
                r.vertices.push(i)
            }
        }
    }
    for (i, &f) in surface.triangles.iter().enumerate() {
        let id = if let Some(ids) = &by_face {
            ids.get(i).copied().flatten()
        } else {
            // Triangle ownership by majority, never bridge three unrelated regions.
            let [a, b, c] = f.map(|v| labels[v as usize]);
            if a == b || a == c {
                a
            } else if b == c {
                b
            } else {
                None
            }
        };
        if let Some(id) = id
            && let Some(Some(r)) = parts.get_mut(id)
        {
            r.faces.push(f);
            if by_face.is_some() {
                r.vertices.extend(f.map(|v| v as usize))
            }
        }
    }
    // Slots that share a material, or are empty, name one region between them.
    let mut out: BTreeMap<String, Region> = BTreeMap::new();
    for (key, r) in keys.into_iter().zip(parts) {
        if let Some(r) = r
            && !r.vertices.is_empty()
        {
            let region = out.entry(key).or_default();
            region.vertices.extend(r.vertices);
            region.faces.extend(r.faces);
        }
    }
    for region in out.values_mut() {
        region.vertices.sort_unstable();
        region.vertices.dedup()
    }
    if out.len() > 256 {
        return Err(validation("select at most 256 regions"));
    }
    if let Some(names) = selection.as_array() {
        for k in names {
            if !out.contains_key(k.as_str().unwrap_or("")) {
                return Err(validation(format!("missing region {k} in {name}")).with_hint(
                    "Regions are regionId values, vertex group names or material slot names of the evaluated mesh; pass regions \"auto\" to use those it has.",
                ));
            }
        }
    }
    Ok(out)
}

impl Mesh {
    fn read(engine: &NativeEngine, name: &str, selection: &Value) -> Result<Self, CommandError> {
        let object = mesh_object(engine, name)?;
        let surface = capture::surface(engine, name)?;
        if !surface.positions.iter().flatten().all(|x| x.is_finite()) {
            return Err(validation("non-finite evaluated coordinates"));
        }
        let count = surface.positions.len();
        let no_triangles = || validation(format!("no valid triangles in {name}"));
        if surface.is_empty()
            || surface
                .triangles
                .iter()
                .flatten()
                .any(|&i| i as usize >= count)
        {
            return Err(no_triangles());
        }
        let mut regions = if selection == "none" {
            BTreeMap::new()
        } else {
            regions(engine, object, name, &surface, selection)?
        };
        let (mut points, mut faces) = (surface.positions, surface.triangles);
        // Loose vertices have no corresponding point on the object's own triangle surface.
        // Exclude them from sampling and from the camera fit.
        let mut remap = vec![usize::MAX; count];
        for &i in faces.as_flattened() {
            remap[i as usize] = 0;
        }
        if remap.contains(&usize::MAX) {
            let mut kept = 0;
            for id in &mut remap {
                if *id != usize::MAX {
                    *id = kept;
                    kept += 1
                }
            }
            for (i, &j) in remap.iter().enumerate() {
                if j != usize::MAX {
                    points[j] = points[i]
                }
            }
            points.truncate(kept);
            let update = |faces: &mut [Face]| {
                for id in faces.as_flattened_mut() {
                    *id = remap[*id as usize] as u32
                }
            };
            update(&mut faces);
            regions.retain(|_, r| {
                update(&mut r.faces);
                r.vertices.retain_mut(|i| {
                    *i = remap[*i];
                    *i != usize::MAX
                });
                !r.vertices.is_empty()
            });
        }
        let bvh = TriBvh::build(&points, &faces);
        if bvh.is_empty() {
            return Err(no_triangles());
        }
        Ok(Self {
            points,
            faces,
            regions,
            bvh,
        })
    }

    /// The distance from each point to this surface, times `scale`.
    fn distances(&self, points: &[V3], scale: f64) -> Vec<f64> {
        let nearest = |&p: &V3| {
            self.bvh
                .closest_point(p)
                .map_or(f64::INFINITY, |hit| hit.distance * scale)
        };
        if points.len() < 4096 {
            points.iter().map(nearest).collect()
        } else {
            points.par_iter().map(nearest).collect()
        }
    }

    /// The signed gap, times `scale`, between each two regions with faces, and whether they
    /// intersect. Only a mesh with several regions has region clearances.
    fn clearances(&self, scale: f64) -> BTreeMap<(String, String), (f64, bool)> {
        let mut parts = vec![];
        if self.regions.len() > 1 {
            for (name, r) in &self.regions {
                if let Some(solid) = Solid::new(&self.points, &r.faces) {
                    parts.push((name, solid))
                }
            }
        }
        let mut out = BTreeMap::new();
        for (i, (a, x)) in parts.iter().enumerate() {
            for (b, y) in &parts[i + 1..] {
                let (gap, cross) = solid::measure(x, y);
                if gap.is_finite() {
                    out.insert(((*a).clone(), (*b).clone()), (gap * scale, cross));
                }
            }
        }
        out
    }
}

/// Mean and nearest-rank quantiles; sorts `values`.
fn stats(values: &mut [f64]) -> Value {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    let q = |p: usize| {
        if n == 0 {
            0.
        } else {
            values[(n * p).div_ceil(100) - 1]
        }
    };
    json!({
        "mean": values.iter().sum::<f64>() / n.max(1) as f64,
        "p50": q(50),
        "p95": q(95),
        "p99": q(99),
        "max": q(100),
    })
}

#[derive(Default)]
struct Samples {
    ab: Vec<f64>,
    ba: Vec<f64>,
    regions: BTreeMap<String, Vec<f64>>,
}

impl Samples {
    fn add(&mut self, s: &Self) {
        self.ab.extend_from_slice(&s.ab);
        self.ba.extend_from_slice(&s.ba);
        for (k, v) in &s.regions {
            self.regions
                .entry(k.clone())
                .or_default()
                .extend_from_slice(v)
        }
    }

    fn metrics(mut self) -> Value {
        let ab = stats(&mut self.ab);
        let ba = stats(&mut self.ba);
        self.ab.append(&mut self.ba);
        let mut regions = json!({});
        for (k, mut v) in self.regions {
            let s = stats(&mut v);
            regions[k] = json!({
                "mean_mm": s["mean"],
                "p95_mm": s["p95"],
                "max_mm": s["max"],
                "vertex_count": v.len(),
            })
        }
        json!({
            "a_to_b_mm": ab,
            "b_to_a_mm": ba,
            "symmetric_mm": stats(&mut self.ab),
            "per_region": regions,
        })
    }
}

/// One frame's distances both ways and the region pairs that came apart or began to cross
/// between `a` and `b`. `total` pools the samples of every frame.
fn measure(a: &Mesh, b: &Mesh, scale: f64, threshold: f64, total: &mut Option<Samples>) -> Value {
    let ab = b.distances(&a.points, scale);
    let ba = a.distances(&b.points, scale);
    let (after, before) = (b.clearances(scale), a.clearances(scale));
    let mut regions = BTreeMap::new();
    for (k, r) in &a.regions {
        regions.insert(k.clone(), r.vertices.iter().map(|&i| ab[i]).collect());
    }
    let samples = Samples { ab, ba, regions };
    if let Some(total) = total {
        total.add(&samples);
    }
    let mut result = samples.metrics();
    let mut gaps = vec![];
    let mut crossings = vec![];
    for (pair, (now, crosses)) in after {
        if let Some(&(was, crossed)) = before.get(&pair) {
            let entry = || json!({"regions": pair, "a_mm": was, "b_mm": now});
            if was <= threshold && now > threshold {
                gaps.push(entry())
            }
            if !crossed && crosses {
                crossings.push(entry())
            }
        }
    }
    result["new_gaps"] = Value::Array(gaps);
    result["new_crossings"] = Value::Array(crossings);
    result
}

/// Millimetres per scene unit.
fn unit_scale_mm(engine: &NativeEngine) -> f64 {
    let scale = engine
        .active_scene()
        .and_then(|scene| engine.value(scene))
        .ok()
        .filter(|scene| scene.int("unit.system") != 0)
        .map(|scene| f64::from(scene.float("unit.scale_length")))
        .filter(|scale| scale.is_finite() && *scale > 0.)
        .unwrap_or(1.);
    1000. * scale
}

fn unwritable(message: impl ToString) -> CommandError {
    validation(message.to_string()).with_hint("Pass a writable file path in 'heatmap_out'.")
}

/// The file a write to `path` changes, which must be a regular file under one name when it
/// exists.
fn destination(path: &Path) -> Result<PathBuf, CommandError> {
    let absolute = std::path::absolute(path).map_err(unwritable)?;
    let dest = crate::file_rollback::resolve_link(&absolute).map_err(unwritable)?;
    if dest.exists() && !dest.is_file() {
        return Err(unwritable(format!(
            "{} is not a regular file",
            dest.display()
        )));
    }
    if crate::file_rollback::file_identity(&dest).is_some_and(|(_, _, n)| n > 1) {
        return Err(unwritable("destination has multiple hard links"));
    }
    Ok(dest)
}

/// Replaces `path` with `data` in one step, keeping what it held for a later restore.
fn publish(
    ctx: &mut NativeCommandContext<'_>,
    path: &Path,
    data: &[u8],
) -> Result<(), CommandError> {
    let tracked = ctx
        .state
        .before_file_write(path, ctx.config.file_rollback_max_bytes)?;
    let result = (|| {
        let parent = path
            .parent()
            .ok_or_else(|| unwritable("missing output directory"))?;
        std::fs::create_dir_all(parent).map_err(unwritable)?;
        use std::io::Write;
        let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(unwritable)?;
        tmp.write_all(data).map_err(unwritable)?;
        let staging = tmp.into_temp_path();
        ba_core::engine_abi::platform::replace_file(&staging, path).map_err(unwritable)
    })();
    if let Some(key) = tracked {
        ctx.state.after_file_write(&key)
    }
    result
}

fn handle(ctx: &mut NativeCommandContext<'_>, p: &Value) -> Result<Value, CommandError> {
    let start = Instant::now();
    let n = match p.get("resolution") {
        Some(_) => i64_param(p, "resolution")
            .filter(|n| (8..=4096).contains(n))
            .ok_or_else(|| validation("resolution must be a whole number from 8 to 4096"))?
            as usize,
        None => 512,
    };
    let threshold = match p.get("gap_threshold_mm") {
        Some(_) => f64_param(p, "gap_threshold_mm")
            .filter(|mm| *mm >= 0.)
            .ok_or_else(|| validation("gap_threshold_mm must be a number of at least 0"))?,
        None => 2.,
    };
    let path = str_param(p, "heatmap_out")
        .map(|s| destination(Path::new(s)))
        .transpose()?;
    let names = ["a", "b"].map(|key| str_param(p, key).unwrap_or(""));
    scene_meshes(ctx.engine, &names, None)?;
    let listed = p["frames"].as_array();
    let frames = match listed {
        Some(list) => list
            .iter()
            .map(|x| frame_number(x).ok_or_else(|| validation("expected integer frame")))
            .collect::<Result<Vec<_>, _>>()?,
        None => vec![ctx.engine.frame()],
    };
    let requested = match p["views"].as_array() {
        Some(views) => Some(raster::requested(views)?),
        None => None,
    };
    let views = requested.as_ref().map_or(3, Vec::len);
    if frames.is_empty() || views == 0 {
        return Err(validation("empty frames or views"));
    }
    let mut heat = None;
    if path.is_some() {
        let (width, height) = heatmap_dimensions(frames.len(), views, n)?;
        heat = Some(image::RgbImage::new(width, height));
    }
    let scale = unit_scale_mm(ctx.engine);
    let mut scratch = raster::Scratch::default();
    let mut rows = vec![];
    let mut total = (frames.len() > 1).then(Samples::default);
    let mut gaps = 0;
    let mut crossings = 0;
    let mut changed = 0;
    let mut union = 0;
    // The surfaces compared are the ones viewports show, of objects hidden everywhere too.
    let shown = names.map(str::to_string);
    let asked = listed.map(|_| frames.as_slice());
    let compare = |engine: &mut NativeEngine| {
        sweep(engine, asked, &shown, |engine, frame| {
            let [a, b] = names.map(|name| Mesh::read(engine, name, &p["regions"]));
            let (a, b) = (a?, b?);
            let framing;
            let cameras = match &requested {
                Some(cameras) => cameras,
                None => {
                    framing = raster::framing(&a, &b);
                    &framing
                }
            };
            let mut row = measure(&a, &b, scale, threshold, &mut total);
            row["frame"] = json!(frame);
            gaps += row["new_gaps"].as_array().map_or(0, Vec::len);
            crossings += row["new_crossings"].as_array().map_or(0, Vec::len);
            let mut images = vec![];
            for (j, cam) in cameras.iter().enumerate() {
                let tile = heat.as_mut().map(|h| (h, j * n, rows.len() * n));
                let v = scratch.measure(cam, &a, &b, n, tile);
                changed += v["changed_silhouette_pixels"].as_u64().unwrap_or(0);
                union += v["total_union_pixels"].as_u64().unwrap_or(0);
                images.push(v)
            }
            row["views"] = Value::Array(images);
            rows.push(row);
            Ok(())
        })
    };
    with_viewport_stacks(ctx.engine, &shown, compare)?;
    let mut summary = match total {
        Some(total) => total.metrics(),
        None => {
            let mut s = rows[0].clone();
            if let Some(keys) = s.as_object_mut() {
                keys.retain(|k, _| {
                    matches!(
                        k.as_str(),
                        "symmetric_mm" | "a_to_b_mm" | "b_to_a_mm" | "per_region"
                    )
                });
            }
            s
        }
    };
    summary["new_gaps"] = json!(gaps);
    summary["new_crossings"] = json!(crossings);
    summary["silhouette_iou"] = json!(if union == 0 {
        1.
    } else {
        (union - changed) as f64 / union as f64
    });
    let mut out = json!({"frames": rows, "summary": summary});
    if let (Some(path), Some(img)) = (path, heat) {
        let mut bytes = vec![];
        use image::ImageEncoder;
        image::codecs::png::PngEncoder::new(&mut bytes)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|e| validation(e.to_string()))?;
        publish(ctx, &path, &bytes)?;
        out["heatmap_out"] = json!(path);
    }
    out["elapsed_ms"] = json!(elapsed_ms(start));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;

    fn twin(h: &mut Harness, name: &str, location: V3) {
        author::create_mesh_object(&mut h.engine, name, &author::cube(1.0), Some(location))
            .unwrap();
    }

    fn near(value: &Value, expected: f64) -> bool {
        (value.as_f64().unwrap() - expected).abs() < 1e-6
    }

    /// Two cubes in one object, the second moved by `offset`, each in its own vertex group.
    fn pair(h: &mut Harness, name: &str, offset: [f32; 3]) {
        let one = author::cube(1.0);
        let mut positions = one.positions.clone();
        positions.extend(
            one.positions
                .iter()
                .map(|p| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]),
        );
        let mut faces = author::polygons(&one);
        faces.extend(
            author::polygons(&one)
                .into_iter()
                .map(|face| face.into_iter().map(|v| v + 8).collect()),
        );
        let geometry = author::from_polygons(&positions, &faces);
        author::create_mesh_object(&mut h.engine, name, &geometry, None).unwrap();
        let object = author::object_handle(&h.engine, name).unwrap();
        for (group, first) in [("L", 0), ("R", 8)] {
            let indices: Vec<i32> = (first..first + 8).collect();
            h.engine
                .vertex_group_assign(object, group, &indices, &[1.0; 8], 0)
                .unwrap();
        }
    }

    #[test]
    fn identical_surfaces_do_not_differ() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0; 3]);
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("mesh.compare", json!({"a": "Cube", "b": "Twin"}));
        let frames = out["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0]["frame"], 1);
        for scope in [&frames[0], &out["summary"]] {
            for direction in ["a_to_b_mm", "b_to_a_mm", "symmetric_mm"] {
                for key in ["mean", "p50", "p95", "p99", "max"] {
                    assert_eq!(scope[direction][key], 0.0, "{direction}.{key}");
                }
            }
        }
        let views = frames[0]["views"].as_array().unwrap();
        let names: Vec<&str> = views.iter().map(|v| v["view"].as_str().unwrap()).collect();
        assert_eq!(names, ["front", "side", "quarter"]);
        for view in views {
            assert_eq!(view["silhouette_iou"], 1.0);
            assert_eq!(view["changed_silhouette_pixels"], 0);
            assert!(view["total_union_pixels"].as_u64().unwrap() > 1000);
            assert_eq!(view["contour_displacement_px"]["max"], 0.0);
        }
        assert_eq!(out["summary"]["silhouette_iou"], 1.0);
        assert_eq!(out["summary"]["new_gaps"], 0);
        assert_eq!(out["summary"]["new_crossings"], 0);
        assert!(out.get("heatmap_out").is_none());
        assert!(out["elapsed_ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn a_shift_shows_in_distances_and_silhouettes() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.25, 0.0, 0.0]);
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "resolution": 128}),
        );
        // Four corners of each cube stand 0.25 off the other; four lie on its faces.
        for direction in ["a_to_b_mm", "b_to_a_mm", "symmetric_mm"] {
            let stats = &out["summary"][direction];
            assert!(near(&stats["max"], 250.0), "{stats}");
            assert!(near(&stats["mean"], 125.0), "{stats}");
            assert!(near(&stats["p50"], 0.0), "{stats}");
            assert!(near(&stats["p95"], 250.0), "{stats}");
        }
        let views = out["frames"][0]["views"].as_array().unwrap();
        let iou = |i: usize| views[i]["silhouette_iou"].as_f64().unwrap();
        // The shift is along the side view's axis and across the others.
        assert!(iou(0) < 0.95 && iou(0) > 0.5, "{}", iou(0));
        assert_eq!(iou(1), 1.0);
        assert!(iou(2) < 1.0);
        assert!(views[0]["contour_displacement_px"]["max"].as_f64().unwrap() > 1.0);
        let summary = out["summary"]["silhouette_iou"].as_f64().unwrap();
        assert!(summary < 1.0 && summary > iou(0));
    }

    #[test]
    fn concentric_spheres_are_their_radius_difference_apart() {
        let mut h = Harness::empty();
        for (name, radius) in [("Inner", 1.0), ("Outer", 1.1)] {
            let sphere = author::uv_sphere(radius, 32, 16);
            author::create_mesh_object(&mut h.engine, name, &sphere, None).unwrap();
        }
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Inner", "b": "Outer", "regions": "none", "resolution": 64}),
        );
        let scale = unit_scale_mm(&h.engine);
        // A vertex faces its counterpart on the other sphere; the flat faces between vertices
        // come closer by less than the tessellation's sagitta.
        for direction in ["a_to_b_mm", "b_to_a_mm", "symmetric_mm"] {
            for key in ["mean", "p50", "p95", "max"] {
                let value = out["summary"][direction][key].as_f64().unwrap() / scale;
                assert!(
                    value > 0.085 && value < 0.1 + 1e-6,
                    "{direction}.{key} {value}"
                );
            }
        }
        assert_eq!(out["summary"]["per_region"], json!({}));
        let iou = out["summary"]["silhouette_iou"].as_f64().unwrap();
        assert!(iou > 0.75 && iou < 0.9, "{iou}");
    }

    #[test]
    fn the_heatmap_is_one_tile_per_frame_and_view() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.5, 0.0, 0.0]);
        let path = h.path("maps/heat.png");
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "frames": [1, 2], "resolution": 16, "heatmap_out": path}),
        );
        let written = out["heatmap_out"].as_str().unwrap();
        let image = image::load_from_memory(&std::fs::read(written).unwrap())
            .unwrap()
            .to_rgb8();
        assert_eq!((image.width(), image.height()), (48, 32));
        let mut colours: Vec<[u8; 3]> = image.pixels().map(|p| p.0).collect();
        colours.sort_unstable();
        colours.dedup();
        assert_eq!(
            colours,
            [[0, 224, 255], [12, 15, 22], [22, 151, 80], [255, 78, 24]]
        );
        assert_eq!(out["frames"].as_array().unwrap().len(), 2);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // The file is replaced by the next comparison.
        let again = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Cube", "resolution": 8, "heatmap_out": path}),
        );
        let image = image::load_from_memory(&std::fs::read(written).unwrap()).unwrap();
        assert_eq!((image.width(), image.height()), (24, 8));
        assert_eq!(again["heatmap_out"], out["heatmap_out"]);

        let folder = h.err(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "heatmap_out": h.path("maps")}),
        );
        assert_eq!(folder.code, ErrorCode::ValidationError);
    }

    #[test]
    fn heatmap_dimensions_are_unbounded_but_checked() {
        assert_eq!(heatmap_dimensions(2, 3, 4096).unwrap(), (12288, 8192));
        let overflow = heatmap_dimensions(usize::MAX, 1, 8).unwrap_err();
        assert_eq!(overflow.code, ErrorCode::ValidationError);
        let overflow = heatmap_dimensions(1, usize::MAX / 4, 16).unwrap_err();
        assert_eq!(overflow.code, ErrorCode::ValidationError);
    }

    #[test]
    fn a_restore_puts_the_previous_heatmap_back() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.5, 0.0, 0.0]);
        let path = h.path("heat.png");
        let request = |resolution: u32| json!({"a": "Cube", "b": "Twin", "resolution": resolution, "heatmap_out": path});
        h.ok("mesh.compare", request(8));
        let first = std::fs::read(&path).unwrap();
        h.ok("snapshot.save", json!({"name": "base"}));
        h.ok("mesh.compare", request(16));
        assert_ne!(std::fs::read(&path).unwrap(), first);
        h.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(std::fs::read(&path).unwrap(), first);
    }

    #[test]
    fn frames_are_compared_in_turn_and_pooled() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0; 3]);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "frames": [1, 11], "resolution": 32}),
        );
        let frames = out["frames"].as_array().unwrap();
        assert_eq!(
            (&frames[0]["frame"], &frames[1]["frame"]),
            (&json!(1), &json!(11))
        );
        assert_eq!(frames[0]["symmetric_mm"]["max"], 0.0);
        // At frame 11 the cube's near face is 8 away from its twin's.
        assert!(near(&frames[1]["a_to_b_mm"]["max"], 10000.0));
        assert!(near(&frames[1]["a_to_b_mm"]["p50"], 8000.0));
        assert_eq!(frames[1]["views"][1]["silhouette_iou"], 1.0);
        assert_eq!(frames[1]["views"][0]["silhouette_iou"], 0.0);
        // The summary pools both frames' samples.
        assert!(near(&out["summary"]["symmetric_mm"]["max"], 10000.0));
        assert!(near(&out["summary"]["symmetric_mm"]["p50"], 0.0));
        assert!(near(&out["summary"]["symmetric_mm"]["mean"], 4500.0));
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn vertex_groups_are_regions_with_clearances() {
        let mut h = Harness::empty();
        pair(&mut h, "Close", [2.001, 0.0, 0.0]);
        pair(&mut h, "Apart", [2.5, 0.0, 0.0]);
        pair(&mut h, "Crossed", [1.5, 0.5, 0.5]);
        let scale = unit_scale_mm(&h.engine);
        let out = h.ok("mesh.compare", json!({"a": "Close", "b": "Apart"}));
        let regions = &out["summary"]["per_region"];
        assert_eq!(regions["L"]["vertex_count"], 8);
        assert_eq!(regions["R"]["vertex_count"], 8);
        assert_eq!(regions["L"]["max_mm"], 0.0);
        // The second cube's near corners are a hair from the first cube of the other mesh.
        assert!((regions["R"]["max_mm"].as_f64().unwrap() / scale - 0.001).abs() < 1e-5);
        let gaps = out["frames"][0]["new_gaps"].as_array().unwrap();
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0]["regions"], json!(["L", "R"]));
        assert!((gaps[0]["a_mm"].as_f64().unwrap() / scale - 0.001).abs() < 1e-5);
        assert!((gaps[0]["b_mm"].as_f64().unwrap() / scale - 0.5).abs() < 1e-5);
        assert_eq!(out["summary"]["new_gaps"], 1);
        assert_eq!(out["summary"]["new_crossings"], 0);

        // A pair that is already apart in the first mesh is not a new gap.
        let lenient = h.ok(
            "mesh.compare",
            json!({"a": "Apart", "b": "Close", "gap_threshold_mm": 0.0}),
        );
        assert_eq!(lenient["summary"]["new_gaps"], 0);

        let crossed = h.ok("mesh.compare", json!({"a": "Close", "b": "Crossed"}));
        let crossings = crossed["frames"][0]["new_crossings"].as_array().unwrap();
        assert_eq!(crossings.len(), 1);
        assert_eq!(crossings[0]["regions"], json!(["L", "R"]));
        // The cubes overlap by half a unit.
        assert!((crossings[0]["b_mm"].as_f64().unwrap() / scale + 0.5).abs() < 1e-9);
        assert_eq!(crossed["summary"]["new_crossings"], 1);
        assert_eq!(crossed["summary"]["new_gaps"], 0);

        let one = h.ok(
            "mesh.compare",
            json!({"a": "Close", "b": "Apart", "regions": ["R"]}),
        );
        let listed: Vec<&String> = one["summary"]["per_region"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        assert_eq!(listed, ["R"]);
        assert_eq!(one["summary"]["new_gaps"], 0);
        let none = h.ok(
            "mesh.compare",
            json!({"a": "Close", "b": "Apart", "regions": "none"}),
        );
        assert_eq!(none["summary"]["per_region"], json!({}));
        assert_eq!(none["summary"]["new_gaps"], 0);
        let unknown = h.err(
            "mesh.compare",
            json!({"a": "Close", "b": "Apart", "regions": ["Middle"]}),
        );
        assert_eq!(unknown.code, ErrorCode::ValidationError);
        assert!(unknown.message.contains("Middle"), "{}", unknown.message);

        // A generated mesh (ARRAY) preserves evaluated vertex groups as regions.
        let close = author::object_handle(&h.engine, "Close").unwrap();
        h.engine.create_modifier(close, "ARRAY", "Array").unwrap();
        let generated = h.ok("mesh.compare", json!({"a": "Close", "b": "Apart"}));
        let per_region = generated["summary"]["per_region"].as_object().unwrap();
        assert!(per_region.contains_key("L") && per_region.contains_key("R"), "{per_region:?}");
    }

    #[test]
    fn material_slots_are_regions() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0, 0.0, 1.0]);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Cube").unwrap();
        for name in ["Blue", "Red"] {
            let material = h.engine.create(Kind::Material, name).unwrap();
            h.engine.append_material(cube, material).unwrap();
        }
        let slots = capture::object(&h.engine, "Cube").unwrap().materials;
        assert_eq!(slots.len(), 2);
        let first = slots[0].clone().unwrap();
        // The factory cube's second face is its top.
        h.engine.set_face_material(mesh, 1, 1).unwrap();
        let out = h.ok("mesh.compare", json!({"a": "Cube", "b": "Twin"}));
        let regions = out["summary"]["per_region"].as_object().unwrap();
        assert_eq!(regions.len(), 2);
        assert_eq!(regions["Red"]["vertex_count"], 4);
        assert_eq!(regions[&first]["vertex_count"], 8);
        // The top face lies on the raised twin's middle; the bottom is a unit below it.
        assert!(near(&regions["Red"]["max_mm"], 0.0));
        assert!(near(&regions[&first]["max_mm"], 1000.0));
    }

    #[test]
    fn the_viewport_stack_is_compared() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0; 3]);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let material = h.engine.create(Kind::Material, "Skin").unwrap();
        h.engine.append_material(cube, material).unwrap();
        // One level in viewports, two in renders.
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("mesh.compare", json!({"a": "Cube", "b": "Twin"}));
        assert_eq!(out["summary"]["per_region"]["Skin"]["vertex_count"], 26);
        let shrunk = out["summary"]["a_to_b_mm"]["max"].as_f64().unwrap();
        assert!(shrunk > 100.0 && shrunk < 1000.0, "{shrunk}");
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// Rewrites the saved document and reopens it, for what the engine does not author.
    fn patch(h: &mut Harness, edit: impl FnOnce(&NativeEngine, &mut Vec<u8>)) {
        let mut bytes = h.engine.exact_save().to_vec();
        edit(&h.engine, &mut bytes);
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }

    fn attribute<'a>(engine: &'a NativeEngine, object: &str, name: &str) -> ba_data_abi::blend::Value<'a> {
        let mesh = author::mesh_handle(engine, object).unwrap();
        let mesh = engine.value(mesh).unwrap();
        let found = mesh
            .array("attribute_storage.dna_attributes")
            .find(|attribute| attribute.string("name") == name);
        found.unwrap()
    }

    fn rename_attribute(h: &mut Harness, object: &str, from: &str, to: &str) {
        patch(h, |engine, bytes| {
            let record = attribute(engine, object, from);
            let text = record.block(record.ptr("name")).unwrap();
            assert!(to.len() < text.len);
            bytes[text.start..text.start + to.len()].copy_from_slice(to.as_bytes());
            bytes[text.start + to.len()] = 0;
        });
    }

    fn set_attribute_byte(h: &mut Harness, object: &str, name: &str, field: &str, value: u8) {
        patch(h, |engine, bytes| {
            let record = attribute(engine, object, name);
            let start = record.block(record.old()).unwrap().start;
            bytes[start + record.field(field).unwrap().offset()] = value;
        });
    }

    fn tetrahedron(h: &mut Harness, name: &str) {
        let positions = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let geometry = author::from_triangles(&positions, &faces);
        author::create_mesh_object(&mut h.engine, name, &geometry, None).unwrap();
    }

    fn region_sizes(out: &Value) -> Vec<(String, u64)> {
        out["summary"]["per_region"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, region)| (key.clone(), region["vertex_count"].as_u64().unwrap()))
            .collect()
    }

    #[test]
    fn a_region_id_is_read_by_its_domain_and_type() {
        let mut h = Harness::empty();
        tetrahedron(&mut h, "Solid");
        tetrahedron(&mut h, "Twin");
        let object = author::object_handle(&h.engine, "Solid").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Solid").unwrap();
        for name in ["Blue", "Red"] {
            let material = h.engine.create(Kind::Material, name).unwrap();
            h.engine.append_material(object, material).unwrap();
        }
        h.engine.set_face_material(mesh, 3, 1).unwrap();
        // The engine authors no generic attribute: the per-face material index, an integer
        // on the face domain, stands in for one under the region name.
        let record = attribute(&h.engine, "Solid", "material_index");
        assert_eq!((record.int("data_type"), record.int("domain")), (3, 2));
        rename_attribute(&mut h, "Solid", "material_index", "regionId");
        let request = json!({"a": "Solid", "b": "Twin", "resolution": 8});
        let sizes = |h: &mut Harness| region_sizes(&h.ok("mesh.compare", request.clone()));
        // As many faces as vertices: the domain says which the four values belong to.
        assert_eq!(sizes(&mut h), [("0".to_string(), 4), ("1".to_string(), 3)]);
        set_attribute_byte(&mut h, "Solid", "regionId", "domain", 0);
        assert_eq!(sizes(&mut h), [("0".to_string(), 3), ("1".to_string(), 1)]);

        for domain in [1, 3] {
            set_attribute_byte(&mut h, "Solid", "regionId", "domain", domain);
            let refused = h.err("mesh.compare", request.clone());
            assert_eq!(refused.code, ErrorCode::ValidationError);
            assert_eq!(refused.message, "regionId must have POINT or FACE domain");
        }
        // A region of another type (here 8-bit integers) is refused, not passed over.
        set_attribute_byte(&mut h, "Solid", "regionId", "data_type", 1);
        let refused = h.err("mesh.compare", request.clone());
        assert_eq!(refused.code, ErrorCode::ValidationError);
        assert_eq!(refused.message, "regionId must be INT or FLOAT");
        let unread = h.ok(
            "mesh.compare",
            json!({"a": "Solid", "b": "Twin", "resolution": 8, "regions": "none"}),
        );
        assert_eq!(unread["summary"]["per_region"], json!({}));
        // The same bytes as floats are two values still.
        set_attribute_byte(&mut h, "Solid", "regionId", "data_type", 5);
        set_attribute_byte(&mut h, "Solid", "regionId", "domain", 2);
        let floats = sizes(&mut h);
        assert_eq!(floats.len(), 2);
        assert_eq!(floats[0], ("0".to_string(), 4));
    }

    /// One object of cubes (centre, half size), each in the vertex group named with it.
    fn cubes(h: &mut Harness, name: &str, parts: &[(&str, [f32; 3], f32)]) {
        let (mut positions, mut faces) = (Vec::new(), Vec::new());
        for &(_, centre, half) in parts {
            let cube = author::cube(half);
            let first = positions.len() as u32;
            positions.extend(
                cube.positions
                    .iter()
                    .map(|p| [p[0] + centre[0], p[1] + centre[1], p[2] + centre[2]]),
            );
            faces.extend(
                author::polygons(&cube)
                    .into_iter()
                    .map(|face| face.into_iter().map(|v| v + first).collect::<Vec<u32>>()),
            );
        }
        let geometry = author::from_polygons(&positions, &faces);
        author::create_mesh_object(&mut h.engine, name, &geometry, None).unwrap();
        let object = author::object_handle(&h.engine, name).unwrap();
        for (index, &(group, _, _)) in parts.iter().enumerate() {
            let indices: Vec<i32> = (0..8).map(|v| index as i32 * 8 + v).collect();
            h.engine
                .vertex_group_assign(object, group, &indices, &[1.0; 8], 0)
                .unwrap();
        }
    }

    #[test]
    fn a_part_of_a_region_inside_another_is_a_crossing() {
        let mut h = Harness::empty();
        let scale = unit_scale_mm(&h.engine);
        let torso = ("Torso", [0.0; 3], 2.0);
        let left = ("Gloves", [-5.0, 0.0, 0.0], 0.25);
        cubes(
            &mut h,
            "Apart",
            &[left, ("Gloves", [5.0, 0.0, 0.0], 0.25), torso],
        );
        // The second glove is wholly inside the torso; the first, which the region's faces
        // start with, stays outside.
        cubes(&mut h, "Inside", &[left, ("Gloves", [0.0; 3], 0.25), torso]);
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Apart", "b": "Inside", "resolution": 8}),
        );
        let crossings = out["frames"][0]["new_crossings"].as_array().unwrap();
        assert_eq!(crossings.len(), 1, "{out:#}");
        assert_eq!(crossings[0]["regions"], json!(["Gloves", "Torso"]));
        assert!((crossings[0]["a_mm"].as_f64().unwrap() / scale - 2.75).abs() < 1e-9);
        assert!((crossings[0]["b_mm"].as_f64().unwrap() / scale + 1.75).abs() < 1e-9);
        assert_eq!(out["summary"]["new_crossings"], 1);
        assert_eq!(out["summary"]["new_gaps"], 0);
        // Moving out again is no crossing, and the pair was not within the threshold before.
        let back = h.ok(
            "mesh.compare",
            json!({"a": "Inside", "b": "Apart", "resolution": 8}),
        );
        assert_eq!(back["summary"]["new_crossings"], 0);
        assert_eq!(back["summary"]["new_gaps"], 1);
    }

    #[test]
    fn nested_regions_sharing_a_wall_cross() {
        let mut h = Harness::empty();
        let scale = unit_scale_mm(&h.engine);
        let outer = ("Outer", [1.0; 3], 1.0);
        cubes(&mut h, "Apart", &[("Inner", [5.5, 0.5, 0.5], 0.5), outer]);
        // The inner cube sits in a corner of the outer one: three walls coincide, none cross.
        cubes(&mut h, "Nested", &[("Inner", [0.5; 3], 0.5), outer]);
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Apart", "b": "Nested", "resolution": 8}),
        );
        let crossings = out["frames"][0]["new_crossings"].as_array().unwrap();
        assert_eq!(crossings.len(), 1, "{out:#}");
        assert_eq!(crossings[0]["regions"], json!(["Inner", "Outer"]));
        assert!((crossings[0]["b_mm"].as_f64().unwrap() / scale + 1.0).abs() < 1e-9);
        // Cubes that only touch do not cross.
        cubes(
            &mut h,
            "Touching",
            &[("Inner", [-0.5, 0.5, 0.5], 0.5), outer],
        );
        let touching = h.ok(
            "mesh.compare",
            json!({"a": "Apart", "b": "Touching", "resolution": 8}),
        );
        assert_eq!(touching["summary"]["new_crossings"], 0);
    }

    #[test]
    fn an_orthographic_view_has_a_smallest_scale() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.5, 0.0, 0.0]);
        let view = |scale: f64| {
            json!({"a": "Cube", "b": "Twin", "resolution": 16, "views": [{
                "location": [0, -5, 0], "target": [0, 0, 0], "up": [1, 0, 1], "ortho_scale": scale,
            }]})
        };
        for scale in [1e-200, 1e-7, 0.0, -1.0] {
            let refused = h.err("mesh.compare", view(scale));
            assert_eq!(refused.code, ErrorCode::ValidationError, "{scale}");
        }
        // A frame much smaller than the meshes is inside both silhouettes.
        let inside = h.ok("mesh.compare", view(1e-6));
        let seen = &inside["frames"][0]["views"][0];
        assert_eq!(seen["total_union_pixels"], 256);
        assert_eq!(seen["silhouette_iou"], 1.0);
        // A frame much larger than them sees next to nothing.
        let far = h.ok("mesh.compare", view(1e12));
        assert!(
            far["frames"][0]["views"][0]["total_union_pixels"]
                .as_u64()
                .unwrap()
                <= 4
        );
    }

    #[test]
    fn whole_numbered_floats_are_integers() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.5, 0.0, 0.0]);
        let path = h.path("heat.png");
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "frames": [1.0, 2.0], "resolution": 16.0,
                "heatmap_out": path}),
        );
        assert_eq!(out["frames"][1]["frame"], 2);
        let image = image::load_from_memory(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((image.width(), image.height()), (48, 32));
    }

    #[test]
    fn requests_past_the_limits_are_refused_unadmitted() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.5, 0.0, 0.0]);
        let view = json!({"location": [0, -5, 0], "target": [0, 0, 0]});
        for (key, value) in [
            ("frames", json!([])),
            ("frames", json!([1.5])),
            ("frames", json!([2_000_000])),
            ("views", json!([])),
            ("resolution", json!(4097)),
            ("resolution", json!(7)),
            ("resolution", json!(16.5)),
            ("gap_threshold_mm", json!(-1.0)),
        ] {
            let mut params = json!({"a": "Cube", "b": "Twin", "resolution": 8});
            params[key] = value;
            let refused = h
                .reg
                .run(
                    "mesh.compare",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .unwrap_err();
            assert_eq!(refused.code, ErrorCode::ValidationError, "{key}");
        }
        let many_frames = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "frames": vec![1; 257], "resolution": 8}),
        );
        assert_eq!(many_frames["frames"].as_array().unwrap().len(), 257);
        let many_views = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "resolution": 8, "views": vec![view; 17]}),
        );
        assert_eq!(
            many_views["frames"][0]["views"].as_array().unwrap().len(),
            17
        );
    }

    #[test]
    fn a_disabled_object_is_compared_with_its_modifiers() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0; 3]);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let before = h.engine.exact_save().to_vec();
        let revision = h.engine.snapshot().revision();
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "resolution": 8, "frames": [1, 2]}),
        );
        // The array's second cube ends two units past the twin.
        assert!(near(&out["summary"]["a_to_b_mm"]["max"], 2000.0));
        assert_eq!(h.engine.snapshot().revision(), revision);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn the_scene_is_compared_as_it_stands_between_frames() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0; 3]);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [1.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(3.0))
            .unwrap();
        let shift = |h: &mut Harness| {
            let out = h.ok(
                "mesh.compare",
                json!({"a": "Cube", "b": "Twin", "resolution": 8}),
            );
            out["summary"]["a_to_b_mm"]["max"].as_f64().unwrap()
        };
        h.engine.frame_set(2).unwrap();
        let whole = shift(&mut h);
        h.engine.frame_set_subframe(2, 0.5).unwrap();
        let between = shift(&mut h);
        assert!(whole > 100.0 && between > whole + 50.0, "{whole} {between}");
        // Asking for the frame seeks it.
        let sought = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "resolution": 8, "frames": [2]}),
        );
        assert!(near(&sought["summary"]["a_to_b_mm"]["max"], whole));
        let inspected = h.ok("mesh.inspect", json!({"object": "Cube"}));
        let reach = inspected["bbox"]["max"][0].as_f64().unwrap() - 1.0;
        assert!((reach * 1000.0 - between).abs() < 1e-3, "{reach} {between}");
    }

    /// A file saved by Blender 2.93, whose mesh keeps its attributes in layers.
    fn older_file() -> Vec<u8> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ba-blend/tests/cube293.blend"
        );
        let read = std::fs::read(path).unwrap();
        ba_data_abi::blend::Blend::parse(&read).unwrap().as_bytes().to_vec()
    }

    #[test]
    fn layers_of_an_older_file_are_counted_not_scanned() {
        let bytes = older_file();
        let file = ba_data_abi::blend::Blend::parse(&bytes).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        for name in ["UVMap", "NGon Face-Vertex", "NGon Face"] {
            assert!(layered(mesh, name), "{name}");
        }
        assert!(!layered(mesh, REGION_ID));
        // The second corner layer is past the count: a slot left over, not a layer.
        let count = mesh.field("ldata.totlayer").unwrap().bytes();
        assert_eq!(count, 2i32.to_le_bytes());
        let at = count.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
        let mut fewer = bytes.clone();
        fewer[at..at + 4].copy_from_slice(&1i32.to_le_bytes());
        let file = ba_data_abi::blend::Blend::parse(&fewer).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        assert!(layered(mesh, "UVMap"));
        assert!(!layered(mesh, "NGon Face-Vertex"));
        // A layer of the region's name is found, for the read to refuse.
        let layers = mesh.field("ldata").unwrap();
        let named = layers
            .array("layers")
            .find(|layer| layer.string("name") == "UVMap");
        let text = named.unwrap().field("name").unwrap().bytes();
        let at = text.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
        let mut renamed = bytes.clone();
        renamed[at..at + REGION_ID.len() + 1].copy_from_slice(b"regionId\0");
        let file = ba_data_abi::blend::Blend::parse(&renamed).unwrap();
        assert!(layered(file.ids("ME").next().unwrap(), REGION_ID));
    }

    #[test]
    fn slots_sharing_a_material_are_one_region() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.0; 3]);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let mesh = author::mesh_handle(&h.engine, "Cube").unwrap();
        let blue = h.engine.create(Kind::Material, "Blue").unwrap();
        let red = h.engine.create(Kind::Material, "Red").unwrap();
        for material in [blue, blue, red] {
            h.engine.append_material(cube, material).unwrap();
        }
        let slots = capture::object(&h.engine, "Cube").unwrap().materials;
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[0], slots[1]);
        // One face in the second slot of the shared material, one in the other material.
        h.engine.set_face_material(mesh, 1, 1).unwrap();
        h.engine.set_face_material(mesh, 5, 2).unwrap();
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "resolution": 8}),
        );
        // Four faces in the first slot and one in the second reach every corner.
        assert_eq!(
            region_sizes(&out),
            [("Blue".to_string(), 8), ("Red".to_string(), 4)]
        );
    }

    #[test]
    fn views_can_be_given() {
        let mut h = Harness::factory();
        twin(&mut h, "Twin", [0.5, 0.0, 0.0]);
        let views = json!([
            {"name": "persp", "location": [0, -8, 0], "target": [0, 0, 0], "fov_v": 40},
            {"location": [8, 0, 0], "target": [0, 0, 0], "ortho_scale": 6},
        ]);
        let out = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "views": views, "resolution": 64}),
        );
        let seen = out["frames"][0]["views"].as_array().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(
            (&seen[0]["view"], &seen[1]["view"]),
            (&json!("persp"), &json!("1"))
        );
        let iou = seen[0]["silhouette_iou"].as_f64().unwrap();
        assert!(iou > 0.5 && iou < 0.9, "{iou}");
        // Along the shift, an orthographic view sees one square: a third of the frame wide.
        assert_eq!(seen[1]["silhouette_iou"], 1.0);
        let covered = seen[1]["total_union_pixels"].as_u64().unwrap();
        assert!((400..=484).contains(&covered), "{covered}");

        let before = h.engine.exact_save().to_vec();
        let bad = h.err(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "views": [{"location": [0, 0, 0], "target": [0, 0, 0]}]}),
        );
        assert_eq!(bad.code, ErrorCode::ValidationError);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn objects_without_a_surface_are_refused() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let missing = h.err("mesh.compare", json!({"a": "Cube", "b": "Nope"}));
        assert_eq!(missing.code, ErrorCode::NotFound);
        let missing = h.err(
            "mesh.compare",
            json!({"a": "Nope", "b": "Cube", "heatmap_out": h.path("none.png")}),
        );
        assert_eq!(missing.code, ErrorCode::NotFound);
        assert!(!Path::new(&h.path("none.png")).exists());
        let camera = h.err("mesh.compare", json!({"a": "Cube", "b": "Camera"}));
        assert_eq!(camera.code, ErrorCode::ValidationError);
        assert_eq!(camera.message, "Camera is not a mesh");
        author::create_mesh_object(
            &mut h.engine,
            "Points",
            &author::from_polygons(&[[0.0; 3], [1.0, 0.0, 0.0]], &[]),
            None,
        )
        .unwrap();
        let empty = h.err("mesh.compare", json!({"a": "Cube", "b": "Points"}));
        assert_eq!(empty.code, ErrorCode::ValidationError);
        assert_eq!(empty.message, "no valid triangles in Points");
        assert_ne!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn quantiles_are_nearest_rank() {
        let mut values = [4.0, 1.0, 3.0, 2.0];
        let s = stats(&mut values);
        assert_eq!(
            s,
            json!({"mean": 2.5, "p50": 2.0, "p95": 4.0, "p99": 4.0, "max": 4.0})
        );
        let s = stats(&mut []);
        assert_eq!(
            s,
            json!({"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0})
        );
    }

    #[test]
    fn distances_match_an_exhaustive_search() {
        let mut seed = 987654321u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed) / f64::from(u32::MAX)
        };
        let mut point = || [next(), next(), next()];
        let points: Vec<V3> = (0..900).map(|_| point()).collect();
        let faces: Vec<Face> = (0..300).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let queries: Vec<V3> = (0..5000).map(|_| point()).collect();
        let mesh = Mesh {
            bvh: TriBvh::build(&points, &faces),
            points,
            faces,
            regions: BTreeMap::new(),
        };
        let actual = mesh.distances(&queries, 2.0);
        for (&p, d) in queries.iter().zip(actual).step_by(37) {
            let exhaustive = mesh
                .faces
                .iter()
                .map(|f| {
                    let triangle = f.map(|i| mesh.points[i as usize]);
                    let q =
                        crate::native_core_ops::geom::bvh::closest_point_on_triangle(p, triangle);
                    crate::native_core_ops::geom::math::distance(p, q)
                })
                .fold(f64::INFINITY, f64::min);
            assert!((2.0 * exhaustive - d).abs() < 1e-10, "{exhaustive} vs {d}");
        }
    }
}
