//! Compare the evaluated world-space surfaces. Only owned arrays escape
//! each read: advancing the depsgraph invalidates evaluated RNA handles.
mod raster;
use super::{
    lint::{geometry::Surface, mesh::with_sweep},
    validation,
};
use crate::{
    CommandContext,
    handlers::{
        asset::{rna::R, unit_scale_cm},
        command_files::Files,
    },
};
use ba_protocol::CommandError;
use glam::{DVec3, Vec3};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path, time::Instant};

type Face = [usize; 3];
#[derive(Default)]
struct Region {
    vertices: Vec<usize>,
    faces: Vec<Face>,
}
struct Mesh {
    points: Vec<DVec3>,
    faces: Vec<Face>,
    regions: BTreeMap<String, Region>,
}

impl Mesh {
    fn read(name: &str, graph: R, selection: &Value) -> Result<Self, String> {
        let mut mesh = Self::evaluated(name, graph, selection)?;
        // Loose vertices have no corresponding point on the object's own
        // triangle surface. Exclude them from sampling and from the camera fit.
        let mut remap = vec![usize::MAX; mesh.points.len()];
        for &i in mesh.faces.as_flattened() {
            remap[i] = 0;
        }
        if remap.contains(&usize::MAX) {
            let mut count = 0;
            for id in &mut remap {
                if *id != usize::MAX {
                    *id = count;
                    count += 1
                }
            }
            for (i, &j) in remap.iter().enumerate() {
                if j != usize::MAX {
                    mesh.points[j] = mesh.points[i]
                }
            }
            mesh.points.truncate(count);
            let update = |faces: &mut [Face]| {
                for id in faces.as_flattened_mut() {
                    *id = remap[*id]
                }
            };
            update(&mut mesh.faces);
            mesh.regions.retain(|_, r| {
                update(&mut r.faces);
                r.vertices.retain_mut(|i| {
                    *i = remap[*i];
                    *i != usize::MAX
                });
                !r.vertices.is_empty()
            });
        }
        Ok(mesh)
    }
    fn evaluated(name: &str, graph: R, selection: &Value) -> Result<Self, String> {
        let obj = R::context()?
            .ptr("scene")?
            .ptr("objects")?
            .named(name)?
            .ok_or_else(|| format!("missing object {name}"))?
            .call("evaluated_get", &[graph])?;
        if obj.string("type")? != "MESH" {
            return Err(format!("{name} is not a mesh"));
        }
        let data = obj.ptr("data")?;
        let world = obj.matrix("matrix_world")?.as_dmat4();
        let coords = data.ptr("vertices")?.floats("co", 3)?;
        let points: Vec<_> = coords
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&v| world.transform_point3(Vec3::from_array(v).as_dvec3()))
            .collect();
        if !points.iter().all(|p| p.is_finite()) {
            return Err("non-finite evaluated coordinates".into());
        }
        data.invoke("calc_loop_triangles")?;
        let tris = data.ptr("loop_triangles")?;
        let indices = tris.ints("vertices", 3)?;
        if indices.is_empty() || indices.iter().any(|&i| i as usize >= points.len()) {
            return Err(format!("no valid triangles in {name}"));
        }
        let faces = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|f| f.map(|i| i as usize))
            .collect();
        let mut mesh = Self {
            points,
            faces,
            regions: BTreeMap::new(),
        };
        if selection == "none" {
            return Ok(mesh);
        }
        let wanted = |key: &str| {
            selection
                .as_array()
                .is_none_or(|names| names.iter().any(|n| n == key))
        };
        let mut labels = vec![None; mesh.points.len()];
        let mut by_face = None;
        let mut keys = vec![];
        if let Some(attr) = data.ptr("attributes")?.named("regionId")? {
            let values = attr.ptr("data")?;
            let values = match attr.string("data_type")?.as_str() {
                "INT" => values
                    .ints("value", 1)?
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
                "FLOAT" => values
                    .floats("value", 1)?
                    .into_iter()
                    .map(f64::from)
                    .collect(),
                _ => return Err("regionId must be INT or FLOAT".into()),
            };
            let mut ids = BTreeMap::new();
            let mut mapped = vec![];
            for v in values {
                if !v.is_finite() {
                    return Err("non-finite regionId".into());
                }
                let id = *ids
                    .entry(if v == 0. { 0 } else { v.to_bits() })
                    .or_insert_with(|| {
                        let i = keys.len();
                        keys.push(v.to_string());
                        i
                    });
                mapped.push(Some(id))
            }
            match attr.string("domain")?.as_str() {
                "POINT" if mapped.len() == labels.len() => labels = mapped,
                "FACE" => {
                    by_face = Some(
                        tris.ints("polygon_index", 1)?
                            .iter()
                            .map(|&i| mapped[i as usize])
                            .collect::<Vec<_>>(),
                    )
                }
                _ => return Err("regionId must have POINT or FACE domain".into()),
            }
        } else {
            for g in obj.ptr("vertex_groups")?.items()? {
                keys.push(g.string("name")?)
            }
            if !keys.is_empty() {
                for (i, label) in labels.iter_mut().enumerate() {
                    let groups = data.ptr("vertices")?.at(i)?.ptr("groups")?;
                    let mut best = 0.;
                    for group in groups.items()? {
                        let w = group.num("weight")?;
                        if w > best {
                            best = w;
                            *label = Some(group.int("group")? as usize)
                        }
                    }
                }
            } else {
                for slot in obj.ptr("material_slots")?.items()? {
                    keys.push(slot.string("name")?)
                }
                if !keys.is_empty() {
                    by_face = Some(
                        tris.ints("material_index", 1)?
                            .iter()
                            .map(|&i| Some(i as usize))
                            .collect(),
                    )
                }
            }
        }
        let mut regions: Vec<_> = keys
            .iter()
            .map(|k| wanted(k).then(Region::default))
            .collect();
        if by_face.is_none() {
            for (i, &label) in labels.iter().enumerate() {
                if let Some(id) = label
                    && let Some(Some(r)) = regions.get_mut(id)
                {
                    r.vertices.push(i)
                }
            }
        }
        for (i, &f) in mesh.faces.iter().enumerate() {
            let id = if let Some(ids) = &by_face {
                ids[i]
            } else {
                // Triangle ownership by majority, never bridge three unrelated regions.
                let [a, b, c] = f.map(|i| labels[i]);
                if a == b || a == c {
                    a
                } else if b == c {
                    b
                } else {
                    None
                }
            };
            if let Some(id) = id
                && let Some(Some(r)) = regions.get_mut(id)
            {
                r.faces.push(f);
                if by_face.is_some() {
                    r.vertices.extend(f)
                }
            }
        }
        for (key, r) in keys.into_iter().zip(regions) {
            if let Some(mut r) = r
                && !r.vertices.is_empty()
            {
                if by_face.is_some() {
                    r.vertices.sort_unstable();
                    r.vertices.dedup()
                }
                mesh.regions.insert(key, r);
            }
        }
        if mesh.regions.len() > 256 {
            return Err("select at most 256 regions".into());
        }
        if let Some(names) = selection.as_array() {
            for k in names {
                if !mesh.regions.contains_key(k.as_str().unwrap_or("")) {
                    return Err(format!("missing region {k} in {name}"));
                }
            }
        }
        Ok(mesh)
    }
}
struct Part<'a> {
    name: &'a str,
    faces: &'a [Face],
    surface: Surface,
}
struct Index<'a> {
    mesh: &'a Mesh,
    parts: Vec<Part<'a>>,
    full: Option<Surface>,
    incident: Vec<Option<usize>>,
}
impl<'a> Index<'a> {
    fn new(mesh: &'a Mesh) -> Self {
        let mut parts = vec![];
        if mesh.regions.len() > 1 {
            for (name, r) in &mesh.regions {
                if !r.faces.is_empty() {
                    parts.push(Part {
                        name,
                        faces: &r.faces,
                        surface: Surface::new(&mesh.points, &r.faces),
                    })
                }
            }
        }
        // Faces have at most one owner. Reuse region BVHs exactly when they
        // partition the entire surface; omitted and mixed triangles still count.
        let partition = parts.len() <= 8
            && parts.iter().map(|p| p.faces.len()).sum::<usize>() == mesh.faces.len();
        let full = (!partition).then(|| Surface::build(&mesh.points, &mesh.faces, false));
        let mut incident = vec![None; mesh.points.len()];
        for (i, f) in mesh.faces.iter().enumerate() {
            for &v in f {
                incident[v] = Some(i)
            }
        }
        Self {
            mesh,
            parts,
            full,
            incident,
        }
    }
    fn distances(&self, points: &[DVec3], scale: f64) -> Vec<f64> {
        let mut out = vec![0.; points.len()];
        let fill = |base: usize, points: &[DVec3], out: &mut [f64]| {
            for (i, (&v, d)) in points.iter().zip(out).enumerate() {
                // Corresponding points are hints, not correspondences. Never seed
                // from an isolated target vertex: it is not on the surface.
                let mut bound = if let Some(Some(face)) = self.incident.get(base + i) {
                    let t = self.mesh.faces[*face].map(|i| self.mesh.points[i]);
                    super::lint::geometry::distance_squared(t, v)
                } else {
                    f64::INFINITY
                };
                if let Some(s) = &self.full {
                    bound = s.nearest_below(v, bound)
                } else {
                    for part in &self.parts {
                        bound = part.surface.nearest_below(v, bound)
                    }
                }
                *d = bound.sqrt() * scale;
            }
        };
        if out.len() < 4096 {
            fill(0, points, &mut out)
        } else {
            let chunk = out.len().div_ceil(4);
            std::thread::scope(|s| {
                for (i, (p, d)) in points.chunks(chunk).zip(out.chunks_mut(chunk)).enumerate() {
                    s.spawn(move || fill(i * chunk, p, d));
                }
            });
        }
        out
    }
    fn clearances(&self, scale: f64) -> BTreeMap<(&'a str, &'a str), (f64, bool)> {
        let mut out = BTreeMap::new();
        for (i, a) in self.parts.iter().enumerate() {
            for b in &self.parts[i + 1..] {
                let (gap, _, _, cross) = a.surface.clearance(
                    &b.surface,
                    [(&self.mesh.points, a.faces), (&self.mesh.points, b.faces)],
                );
                out.insert((a.name, b.name), (gap * scale, cross));
            }
        }
        out
    }
}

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
    json!({"mean":values.iter().sum::<f64>()/n.max(1) as f64,"p50":q(50),"p95":q(95),"p99":q(99),"max":q(100)})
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
            regions[k] = json!({"mean_mm":s["mean"],"p95_mm":s["p95"],"max_mm":s["max"],"vertex_count":v.len()})
        }
        json!({"a_to_b_mm":ab,"b_to_a_mm":ba,"symmetric_mm":stats(&mut self.ab),"per_region":regions})
    }
}
fn measure(a: &Mesh, b: &Mesh, scale: f64, threshold: f64, total: &mut Option<Samples>) -> Value {
    let direction = |target: &Mesh, source: &Mesh| {
        let index = Index::new(target);
        (
            index.distances(&source.points, scale),
            index
                .clearances(scale)
                .into_iter()
                .map(|((a, b), v)| ((a.to_owned(), b.to_owned()), v))
                .collect::<BTreeMap<_, _>>(),
        )
    };
    let ((ab, after), (ba, before)) = if a.points.len() + b.points.len() < 8192 {
        (direction(b, a), direction(a, b))
    } else {
        std::thread::scope(|s| {
            let ab = s.spawn(|| direction(b, a));
            let ba = direction(a, b);
            (ab.join().unwrap(), ba)
        })
    };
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
            let entry = || json!({"regions":pair,"a_mm":was,"b_mm":now});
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
pub(super) fn handle(ctx: &mut CommandContext<'_>, p: &Value) -> Result<Value, CommandError> {
    let start = Instant::now();
    let n = p["resolution"].as_u64().unwrap_or(512) as usize;
    let threshold = p["gap_threshold_mm"].as_f64().unwrap_or(2.);
    let files = Files::current();
    let path = p["heatmap_out"]
        .as_str()
        .map(|s| files.destination(Path::new(s)))
        .transpose()?;
    let mut heat = None;
    let mut out = with_sweep(|sweep| {
        let scene = R::context()
            .and_then(|c| c.ptr("scene"))
            .map_err(validation)?;
        let current = scene.int("frame_current").map_err(validation)?;
        let frames = if let Some(v) = p["frames"].as_array() {
            v.iter()
                .map(|x| {
                    x.as_i64()
                        .ok_or_else(|| validation("expected integer frame"))
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            vec![i64::from(current)]
        };
        let views = p["views"].as_array().map_or(3, Vec::len);
        if frames.is_empty() || views == 0 || !(8..=4096).contains(&n) {
            return Err(validation("empty frames, views or invalid resolution"));
        }
        if path.is_some() {
            if frames.len() * views * n * n > 64 * 1024 * 1024 {
                return Err(validation("heatmap exceeds 64 megapixels"));
            }
            heat = Some(image::RgbImage::new(
                (views * n) as u32,
                (frames.len() * n) as u32,
            ))
        }
        let mut scratch = raster::Scratch::default();
        let mut rows = vec![];
        let mut total = (frames.len() > 1).then(Samples::default);
        let mut gaps = 0;
        let mut crossings = 0;
        let mut changed = 0;
        let mut union = 0;
        for (i, frame) in frames.into_iter().enumerate() {
            if p.get("frames").is_some() {
                sweep.seek(frame).map_err(validation)?
            }
            let graph = R::context()
                .and_then(|c| c.call("evaluated_depsgraph_get", &[]))
                .map_err(validation)?;
            let read = |key: &str| {
                Mesh::read(p[key].as_str().unwrap_or(""), graph, &p["regions"]).map_err(validation)
            };
            let a = read("a")?;
            let b = read("b")?;
            let cameras = raster::cameras(p, &a, &b)?;
            let mut row = measure(&a, &b, unit_scale_cm(scene) * 10., threshold, &mut total);
            row["frame"] = json!(frame);
            gaps += row["new_gaps"].as_array().unwrap().len();
            crossings += row["new_crossings"].as_array().unwrap().len();
            let mut images = vec![];
            for (j, cam) in cameras.iter().enumerate() {
                let v = scratch.measure(cam, &a, &b, n, heat.as_mut().map(|h| (h, j * n, i * n)));
                changed += v["changed_silhouette_pixels"].as_u64().unwrap();
                union += v["total_union_pixels"].as_u64().unwrap();
                images.push(v)
            }
            row["views"] = Value::Array(images);
            rows.push(row)
        }
        let mut summary = total.map_or_else(
            || {
                let mut s = rows[0].clone();
                s.as_object_mut().unwrap().retain(|k, _| {
                    matches!(
                        k.as_str(),
                        "symmetric_mm" | "a_to_b_mm" | "b_to_a_mm" | "per_region"
                    )
                });
                s
            },
            Samples::metrics,
        );
        summary["new_gaps"] = json!(gaps);
        summary["new_crossings"] = json!(crossings);
        summary["silhouette_iou"] = json!(if union == 0 {
            1.
        } else {
            (union - changed) as f64 / union as f64
        });
        Ok(json!({"frames":rows,"summary":summary}))
    })?;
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
        out["heatmap_out"] = json!(files.publish(ctx, "mesh.compare", &path, &bytes)?);
    }
    out["elapsed_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bvh_matches_exhaustive_projection_including_loose_vertices() {
        let mut seed = 987654321u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed) / f64::from(u32::MAX)
        };
        let mut point = || DVec3::new(next(), next(), next());
        let mut points: Vec<_> = (0..901).map(|_| point()).collect();
        points[1] = points[0];
        points[2] = points[0];
        let faces: Vec<_> = (0..300).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let mut regions = BTreeMap::new();
        for i in 0..3 {
            regions.insert(
                i.to_string(),
                Region {
                    vertices: vec![],
                    faces: faces[i * 100..i * 100 + 100].to_vec(),
                },
            );
        }
        let m = Mesh {
            points,
            faces,
            regions,
        };
        let mut queries: Vec<_> = (0..925).map(|_| point()).collect();
        queries[900] = m.points[900];
        let actual = Index::new(&m).distances(&queries, 1.);
        for (&p, d) in queries.iter().zip(actual) {
            let mut min = f64::INFINITY;
            for &f in &m.faces {
                let [a, b, c] = f.map(|i| m.points[i]);
                let u = b - a;
                let v = c - a;
                let w = p - a;
                let den = u.dot(u) * v.dot(v) - u.dot(v).powi(2);
                let x = (v.dot(v) * u.dot(w) - u.dot(v) * v.dot(w)) / den;
                let y = (u.dot(u) * v.dot(w) - u.dot(v) * u.dot(w)) / den;
                if x >= 0. && y >= 0. && x + y <= 1. {
                    min = min.min(p.distance(a + x * u + y * v))
                }
                for (s, t) in [(a, b), (b, c), (c, a)] {
                    let line = t - s;
                    let h = if s == t {
                        0.
                    } else {
                        (p - s).dot(line) / line.length_squared()
                    };
                    min = min.min(p.distance(s.lerp(t, h.clamp(0., 1.))));
                }
            }
            assert!((min - d).abs() < 1e-10, "{min} vs {d}")
        }
    }
}
