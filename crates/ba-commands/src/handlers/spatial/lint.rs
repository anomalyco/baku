//! Opt-in scene diagnostics. Renderers never call lint; escalation runs after
//! measurement, policy, baseline comparison and top-N selection.
mod atlas;
mod baseline;
mod fitted;
pub(super) mod geometry;
pub(super) mod mesh;
mod output;
mod rig;
mod uv;
mod visibility;

use super::{
    Frame, Hierarchy, MAX_FRAMES, box_corners, box_edges, exact_pairs, gather_frames, occlusion,
    pixels, project_points, validation,
};
use crate::CommandContext;
use ba_protocol::{CommandError, ErrorCode};
use baseline::{Baseline, Key, Triangle, Writer};
use geometry::Bounds;
use mesh::Mesh;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

#[cfg(feature = "script")]
pub(crate) fn mesh_distances(
    object: crate::handlers::asset::rna::R,
    positions: &[[f32; 3]],
) -> Result<Vec<f32>, String> {
    use crate::handlers::asset::{rna::R, unit_scale_cm};
    let mesh = object.ptr("data")?;
    mesh.invoke("calc_loop_triangles")?;
    let indices = mesh.ptr("loop_triangles")?.ints("vertices", 3)?;
    if indices.is_empty() {
        return Err("No triangles to measure".into());
    }
    let faces: Vec<_> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    let world = object.matrix("matrix_world")?.as_dmat4();
    let points: Vec<_> = mesh
        .ptr("vertices")?
        .floats("co", 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| world.transform_point3(glam::Vec3::from(*v).as_dvec3()))
        .collect();
    if points.iter().any(|p| !p.is_finite()) {
        return Err("Non-finite world coordinates".into());
    }
    let surface = geometry::Surface::new(&points, &faces);
    let metres = unit_scale_cm(R::context()?.ptr("scene")?) / 100.;
    let mut distances = vec![0.; positions.len()];
    parallel_mut(&mut distances, 1024, |i, d| {
        let p = glam::Vec3::from(positions[i]).as_dvec3();
        *d = (surface.signed_distance(p) * metres) as f32;
    });
    if distances.iter().any(|d| !d.is_finite()) {
        return Err("No finite surface distance".into());
    }
    Ok(distances)
}

fn frames(params: &Value) -> Result<Option<Vec<i64>>, CommandError> {
    let bad = || {
        validation(
            "Use --frames START:END [--step N], one frame or a JSON frame array (-1048574..1048574; max 10000 samples)",
        )
    };
    let check = |n: i64| {
        if (-1048574..=1048574).contains(&n) {
            Ok(n)
        } else {
            Err(bad())
        }
    };
    let step = params["step"].as_i64().unwrap_or(1);
    if let Some((a, b)) = params["frames"].as_str().and_then(|s| s.split_once(':')) {
        let a = check(a.parse().map_err(|_| bad())?)?;
        let b = check(b.parse().map_err(|_| bad())?)?;
        if step < 1 || b < a || (b - a) / step >= MAX_FRAMES as i64 {
            return Err(bad());
        }
        return Ok(Some((a..=b).step_by(step as usize).collect()));
    }
    if params.get("step").is_some() {
        return Err(bad());
    }
    let mut list = match &params["frames"] {
        Value::Null => return Ok(None),
        Value::Array(arr) => arr
            .iter()
            .map(|v| check(v.as_i64().ok_or_else(bad)?))
            .collect::<Result<Vec<_>, _>>()?,
        v => vec![check(v.as_i64().ok_or_else(bad)?)?],
    };
    if list.is_empty() || list.len() > MAX_FRAMES {
        return Err(bad());
    }
    list.sort_unstable();
    list.dedup();
    Ok(Some(list))
}

// Fixed output slots preserve input order, including floating-point ties.
// Keep small scans on the caller and never send a Blender handle to a worker.
fn parallel_mut<T: Send>(items: &mut [T], grain: usize, f: impl Fn(usize, &mut T) + Sync) {
    parallel_chunks(items, grain, |start, chunk| {
        for (i, item) in chunk.iter_mut().enumerate() {
            f(start + i, item);
        }
    });
}

fn parallel_chunks<T: Send>(items: &mut [T], grain: usize, run: impl Fn(usize, &mut [T]) + Sync) {
    if items.len() <= grain {
        return run(0, items);
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let size = items.len().div_ceil(workers).max(grain);
    std::thread::scope(|s| {
        let mut chunks = items.chunks_mut(size);
        let first = chunks.next().unwrap();
        for (i, chunk) in chunks.enumerate() {
            let run = &run;
            s.spawn(move || run((i + 1) * size, chunk));
        }
        run(0, first);
    });
}

#[derive(Clone)]
struct Hit {
    samples: usize,
    key: Key,
    value: f64,
    error: bool,
    bounds: Bounds,
    probes: Vec<glam::DVec3>,
    details: Value,
}

#[derive(Default)]
struct Track {
    // Keep the actual contact history separate from the regressed frames.
    contact_frames: usize,
    last_contact: Option<i64>,
    first_contact: Option<i64>,
    frames: Vec<i64>,
    peak: Option<Hit>,
    count: usize,
    visible: bool,
    changed: bool,
    first: Option<f64>,
}

#[derive(Default)]
struct Scan {
    old: Option<Baseline>,
    save: Option<Writer>,
    pending: Vec<Hit>,
    tracks: BTreeMap<(Vec<String>, String), Track>,
    signatures: HashMap<String, blake3::Hash>,
    moving: HashSet<String>,
    allowed: HashMap<String, HashSet<String>>,
    patterns: Vec<(String, String)>,
    contacts: HashMap<(usize, usize), (u64, Option<Hit>)>,
    include_static: bool,
    samples: Vec<i64>,
}

fn unchanged(before: Option<(f64, bool)>, value: f64, error: bool) -> bool {
    before.is_some_and(|(old, was_error)| (was_error || !error) && value <= old + 1e-5)
}

impl Scan {
    fn snapshot(
        &mut self,
        key: &mut Key,
        value: f64,
        error: bool,
        triangle: Option<(&Mesh, usize)>,
    ) -> Result<Option<(f64, bool)>, CommandError> {
        // Severity changes belong to the same physical contact.
        let seam = key.kind == "seam";
        if seam {
            "clipping".clone_into(&mut key.kind);
        }
        if let Some(save) = &mut self.save {
            save.push(key, value, error)?;
        }
        let before = self.old.as_ref().and_then(|old| old.get(key, triangle));
        if seam {
            "seam".clone_into(&mut key.kind);
        }
        Ok(before)
    }

    fn observe<const RIG: bool>(
        &mut self,
        mut hit: Hit,
        before: Option<(f64, bool)>,
        engine: &blender_sys::BlenderEngine,
        frame: &Frame,
        size: [i64; 2],
        visible: &HashSet<&str>,
    ) -> Result<(), CommandError> {
        let before = if hit.key.triangle.is_none() {
            self.snapshot(&mut hit.key, hit.value, hit.error, None)?
        } else {
            before
        };
        // Rig rows are joint/modifier summaries, not local crop targets.
        // Preserve their public kind while tracking each subject separately.
        let key = &hit.key;
        let track_kind = if RIG && let Some(id) = &key.layer {
            format!("{}:{id}", key.kind)
        } else {
            key.kind.clone()
        };
        let track = self
            .tracks
            .entry((key.objects.clone(), track_kind))
            .or_default();
        if track.last_contact != Some(key.frame) {
            track.first_contact.get_or_insert(key.frame);
            track.last_contact = Some(key.frame);
            track.contact_frames += 1;
        }
        if (hit.value - *track.first.get_or_insert(hit.value)).abs() > 1e-5 {
            track.changed = true;
        }
        if self.old.is_some() {
            if unchanged(before, hit.value, hit.error) {
                return Ok(());
            }
            if let Some((before, _)) = before {
                hit.details["previous_value"] = json!(before);
                hit.details["change"] = json!("increased");
            } else {
                hit.details["change"] = json!("new");
            }
        }
        if track.frames.last() != Some(&key.frame) {
            track.frames.push(key.frame);
        }
        track.count += hit.samples;
        if RIG {
            if track.peak.as_ref().is_none_or(|p| hit.value > p.value) {
                track.peak = Some(hit);
            }
            return Ok(());
        }
        // Avoid projecting every affected triangle of a dense UV island.
        if key.triangle.is_some()
            && track.peak.as_ref().is_some_and(|p| {
                p.value > hit.value || (p.value == hit.value && p.details["visible"] != false)
            })
        {
            return Ok(());
        }
        if let Some(cam) = frame
            .camera
            .as_ref()
            .filter(|c| matches!(c.kind.as_str(), "PERSP" | "ORTHO"))
        {
            let Bounds(lo, hi) = hit.bounds;
            let p = project_points(
                cam,
                &box_corners(lo.to_array(), hi.to_array()),
                &box_edges(),
            );
            let shown = p.visible_fraction() > 0.
                && key.objects.iter().any(|n| visible.contains(n.as_str()));
            hit.details["visible"] = json!(shown);
            hit.details["camera"] = json!(frame.camera_name);
            hit.details["resolution"] = json!(size);
            hit.details["bbox_px"] = p
                .bounds
                .map(|b| pixels(b, size[0], size[1]))
                .unwrap_or(Value::Null);
            // Preserve the existing whole-object filter for static kitbashes.
            // Only depth-tested visibility is exposed to callers and crops.
            track.visible |= shown;
            // Such a row cannot pass the static filter in findings(). Its
            // baseline entry has already been emitted above.
            if !shown
                && key.kind != "near_gap"
                && self.samples.len() == 1
                && key.objects.len() == 2
                && !key.objects.iter().any(|n| self.moving.contains(n))
            {
                return Ok(());
            }
        } else {
            track.visible = true;
        }
        // Whole-object visibility above can admit a static pair, but only a
        // stronger or newly visible tied contact can change the reported pose.
        if track.peak.as_ref().is_some_and(|p| {
            p.value > hit.value || (p.value == hit.value && p.details["visible"] == true)
        }) {
            return Ok(());
        }
        self.pending.push(hit);
        if self.pending.len() >= 128 {
            self.flush(engine, frame)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        engine: &blender_sys::BlenderEngine,
        frame: &Frame,
    ) -> Result<(), CommandError> {
        if let Some(cam) = frame
            .camera
            .as_ref()
            .filter(|c| matches!(c.kind.as_str(), "PERSP" | "ORTHO"))
        {
            visibility::check(engine, cam, &mut self.pending)?;
        }
        for hit in self.pending.drain(..) {
            let track = self
                .tracks
                .get_mut(&(hit.key.objects.clone(), hit.key.kind.clone()))
                .unwrap();
            if track.peak.as_ref().is_none_or(|old| {
                hit.value > old.value
                    || (hit.value == old.value
                        && hit.details["visible"] == true
                        && old.details["visible"] != true)
            }) {
                track.peak = Some(hit);
            }
        }
        Ok(())
    }

    fn exempt(&self, a: &Mesh, b: &Mesh) -> bool {
        self.allowed
            .get(&a.name)
            .is_some_and(|names| names.contains(&b.name))
            || self.patterns.iter().any(|(left, right)| {
                use ba_imaging::sequence::wildcard_match as matches;
                (matches(left, &a.name) && matches(right, &b.name))
                    || (matches(left, &b.name) && matches(right, &a.name))
            })
    }

    // Leave the native overlap batch (including its static
    // cache and baseline order) entirely independent of the gap threshold.
    fn gaps(&self, meshes: &[Arc<Mesh>], frame: i64, mm: f64, limit: f64, hits: &mut Vec<Hit>) {
        // The sweep must admit every pair the final millimetre check accepts.
        // Squaring a reported diagonal distance can otherwise round down.
        let inclusive_mm = limit + 1e-9;
        let radius = (inclusive_mm / mm).next_up();
        let mut order: Vec<_> = (0..meshes.len()).collect();
        order.sort_unstable_by(|&i, &j| meshes[i].bounds.0.x.total_cmp(&meshes[j].bounds.0.x));
        for (k, &i) in order.iter().enumerate() {
            for &j in &order[k + 1..] {
                if meshes[j].bounds.0.x - meshes[i].bounds.1.x > radius {
                    break;
                }
                let (a, b) = (&meshes[i.min(j)], &meshes[i.max(j)]);
                let delta = (a.bounds.0 - b.bounds.1)
                    .max(b.bounds.0 - a.bounds.1)
                    .max(glam::DVec3::ZERO);
                if delta.length_squared() > radius * radius || self.exempt(a, b) {
                    continue;
                }
                if !a.surface().closed || !b.surface().closed {
                    continue;
                }
                let Some((d, p, q)) = a.surface().near_gap(
                    b.surface(),
                    [(&a.points, &a.faces), (&b.points, &b.faces)],
                    radius,
                ) else {
                    continue;
                };
                let gap = d * mm;
                if gap <= 0. || gap > inclusive_mm || !gap.is_finite() {
                    continue;
                }
                let message = format!(
                    "Parts {:?} and {:?} almost touch (gap {:.3} mm); join with boolean union or move one.",
                    a.name, b.name, gap
                );
                let fix_hint = format!(
                    "Move {} and {} into contact or more than {:.3} mm apart, or allowlist this pair with a reason.",
                    a.name, b.name, limit
                );
                hits.push(Hit {
                    key: Key {
                        frame,
                        objects: vec![a.name.clone(), b.name.clone()],
                        kind: "near_gap".into(),
                        triangle: None,
                        layer: None,
                    },
                    samples: 1,
                    value: gap,
                    error: false,
                    bounds: Bounds::of(&[p, q]),
                    probes: vec![p, q],
                    details: json!({
                        "a":a.name, "b":b.name, "gap_mm":gap,
                        "closest_a":p.to_array(), "closest_b":q.to_array(),
                        "message":message, "fix_hint":fix_hint
                    }),
                });
            }
        }
    }

    fn contacts(
        &mut self,
        engine: &blender_sys::BlenderEngine,
        hierarchy: &Hierarchy,
        meshes: &[Arc<Mesh>],
        frame: i64,
        mm: f64,
    ) -> Result<Vec<Hit>, CommandError> {
        let skip_fixed = !self.include_static
            && self.old.is_none()
            && self.save.is_none()
            && self.samples.len() == 1;
        let ancestors = (!self.include_static).then(|| {
            meshes
                .iter()
                .map(|m| hierarchy.chain(&m.name))
                .collect::<Vec<_>>()
        });
        let mut order: Vec<_> = (0..meshes.len()).collect();
        order.sort_unstable_by(|&i, &j| meshes[i].bounds.0.x.total_cmp(&meshes[j].bounds.0.x));
        let mut candidates = Vec::new();
        let mut hits = Vec::new();
        for (k, &i) in order.iter().enumerate() {
            for &j in &order[k + 1..] {
                if meshes[j].bounds.0.x > meshes[i].bounds.1.x {
                    break;
                }
                let ids = (i.min(j), i.max(j));
                let (a, b) = (&meshes[ids.0], &meshes[ids.1]);
                if (skip_fixed && !a.animated && !b.animated)
                    || !a.bounds.overlaps(b.bounds)
                    || self.exempt(a, b)
                    || ancestors.as_ref().is_some_and(|chains| {
                        // A direct head attachment needs the same depth check as
                        // a sibling mounted on the head bone.
                        (chains[ids.0].contains(&b.name.as_str())
                            || chains[ids.1].contains(&a.name.as_str()))
                            && !fitted::direct_pair(a, b)
                    })
                {
                    continue;
                }
                let key = a.static_id.zip(b.static_id);
                if let Some((scale, cached)) = key.and_then(|key| self.contacts.get(&key))
                    && *scale == mm.to_bits()
                {
                    if let Some(mut hit) = cached.clone() {
                        hit.key.frame = frame;
                        hits.push((ids, hit));
                    }
                    continue;
                }
                candidates.push((ids, key));
            }
        }
        if !candidates.is_empty() {
            // One native BVH batch, at the pose already selected by the sweep.
            let names = candidates
                .iter()
                .map(|&((i, j), _)| [meshes[i].name.as_str(), meshes[j].name.as_str()])
                .collect();
            // The native overlap call does not use our CPU index. Hide
            // expensive builds behind it, without sending RNA to workers.
            let rows = if candidates
                .iter()
                .any(|&((i, j), _)| meshes[i].faces.len().max(meshes[j].faces.len()) >= 32768)
            {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        for &((i, j), _) in &candidates {
                            for m in [&meshes[i], &meshes[j]] {
                                if m.faces.len() >= 32768 {
                                    m.surface();
                                }
                            }
                        }
                    });
                    exact_pairs(engine, names, None)
                })?
            } else {
                exact_pairs(engine, names, None)?
            };
            let mut results: Vec<_> = (0..rows.len()).map(|_| None).collect();
            let grain = if meshes.iter().any(|m| m.faces.len() > 4096) {
                1
            } else {
                8
            };
            parallel_chunks(&mut results, grain, |start, chunk| {
                let mut scratch = geometry::Scratch::default();
                for (offset, result) in chunk.iter_mut().enumerate() {
                    let n = start + offset;
                    let (i, j) = candidates[n].0;
                    *result = pair(
                        &meshes[i],
                        &meshes[j],
                        frame,
                        mm,
                        &rows[n],
                        &mut scratch,
                        candidates.len() <= 4,
                    );
                }
            });
            for ((ids, key), hit) in candidates.into_iter().zip(results) {
                if let Some(key) = key {
                    self.contacts.insert(key, (mm.to_bits(), hit.clone()));
                }
                if let Some(hit) = hit {
                    hits.push((ids, hit));
                }
            }
        }
        // Match the original name-major baseline order, including cache hits.
        hits.sort_unstable_by_key(|(ids, _)| *ids);
        Ok(hits.into_iter().map(|(_, hit)| hit).collect())
    }

    fn frame(
        &mut self,
        ctx: &CommandContext<'_>,
        params: &Value,
        hierarchy: &Hierarchy,
        frame: &Frame,
        size: [i64; 2],
        (meshes, mm): (Vec<Arc<Mesh>>, f64),
    ) -> Result<(), CommandError> {
        let mut targets = vec![];
        for m in &meshes {
            if m.animated
                || m.signature
                    .is_some_and(|sig| *self.signatures.entry(m.name.clone()).or_insert(sig) != sig)
            {
                self.moving.insert(m.name.clone());
            }
            if m.missing {
                targets.push(vec![m.name.clone()]);
            }
        }
        let mut hits = self.contacts(ctx.engine, hierarchy, &meshes, frame.frame, mm)?;
        if let Some(limit) = near_gap_limit(params) {
            self.gaps(&meshes, frame.frame, mm, limit, &mut hits);
        }
        // The whole-object buffer is needed only for missing maps and
        // admitting static pairs. Local UV and contact visibility uses rays.
        let mut visible = HashSet::new();
        if frame
            .camera
            .as_ref()
            .is_some_and(|c| matches!(c.kind.as_str(), "PERSP" | "ORTHO"))
        {
            let mut names = HashSet::new();
            for h in &hits {
                if h.key.objects.iter().any(|n| self.moving.contains(n))
                    || self
                        .tracks
                        .get(&(h.key.objects.clone(), h.key.kind.clone()))
                        .is_some_and(|t| t.visible || t.changed)
                {
                    continue;
                }
                names.extend(h.key.objects.iter());
            }
            targets.extend(names.into_iter().map(|n| vec![n.clone()]));
            targets.sort_unstable();
            targets.dedup();
            if !targets.is_empty() {
                let occ = occlusion(ctx.engine, params, &targets, &[frame.frame])?;
                let rows = occ.frames.get(&frame.frame).ok_or_else(|| {
                    CommandError::new(ErrorCode::BlenderError, "Missing occlusion frame")
                })?;
                for (name, row) in targets.iter().zip(rows) {
                    if row.whole.visible > 0 || row.whole.pixels == 0 {
                        visible.insert(name[0].as_str());
                    }
                }
            }
        }
        for m in &meshes {
            let key = |kind: &str, triangle| Key {
                frame: frame.frame,
                objects: vec![m.name.clone()],
                kind: kind.into(),
                triangle,
                layer: None,
            };
            if m.missing {
                self.observe::<false>(
                    Hit {
                        samples: 1,
                        key: key("uv_missing", None),
                        value: 1.,
                        error: true,
                        bounds: m.bounds,
                        probes: vec![],
                        details: json!({}),
                    },
                    None,
                    ctx.engine,
                    frame,
                    size,
                    &visible,
                )?;
            }
            for (layer, issues) in &m.issues {
                // Reuse the owned strings across this layer, including
                // baseline comparisons that discard every triangle.
                let mut key = key("", None);
                key.layer = layer.clone();
                for i in issues {
                    let mut face = m.faces[i.triangle];
                    face.sort_unstable();
                    i.kind.clone_into(&mut key.kind);
                    key.triangle = Some(Triangle::Face(face));
                    let before =
                        self.snapshot(&mut key, i.value, i.error, Some((m, i.triangle)))?;
                    // Contact history is only used for pairs.
                    if unchanged(before, i.value, i.error) {
                        continue;
                    }
                    let tri = m.triangle(i.triangle);
                    let center = (tri[0] + tri[1] + tri[2]) / 3.;
                    let mut details = json!({"triangle":i.triangle});
                    if let Some(name) = layer {
                        details["uv_map"] = json!(name);
                    }
                    if matches!(i.kind, "uv_density" | "uv_anisotropy") {
                        details["ratio"] = json!(i.value);
                    }
                    self.observe::<false>(
                        Hit {
                            samples: i.samples,
                            key: key.clone(),
                            value: i.value,
                            error: i.error,
                            bounds: Bounds::of(&tri),
                            probes: vec![
                                center,
                                tri[0].lerp(center, 0.1),
                                tri[1].lerp(center, 0.1),
                                tri[2].lerp(center, 0.1),
                            ],
                            details,
                        },
                        before,
                        ctx.engine,
                        frame,
                        size,
                        &visible,
                    )?;
                }
            }
        }
        for hit in hits {
            self.observe::<false>(hit, None, ctx.engine, frame, size, &visible)?;
        }
        self.flush(ctx.engine, frame)
    }

    fn findings(self) -> Vec<Value> {
        let mut ranked = vec![];
        for ((objects, _), track) in self.tracks {
            let Some(hit) = track.peak else {
                continue;
            };
            let kind = hit.key.kind;
            let pair = objects.len() == 2;
            let moving = objects.iter().any(|n| self.moving.contains(n));
            let constant = track.contact_frames == self.samples.len() && !track.changed;
            if pair
                && kind != "near_gap"
                && !moving
                && constant
                && (!track.visible || (!self.include_static && self.old.is_none()))
            {
                continue;
            }
            let mut row = hit.details;
            row["kind"] = json!(kind);
            row["objects"] = json!(objects);
            row["severity"] = json!(if hit.error {
                "error"
            } else if kind == "fitted_attachment" || (kind == "seam" && hit.value == 0.) {
                "info"
            } else {
                "warning"
            });
            row["frame"] = json!(hit.key.frame);
            row["first_frame"] = json!(track.frames.first());
            row["last_frame"] = json!(track.frames.last());
            row["frames_affected"] = json!(track.frames.len());
            if pair {
                row["motion"] = json!(if track.first_contact.as_ref() != self.samples.first() {
                    "appeared"
                } else if !moving && constant {
                    "static"
                } else if constant && self.samples.len() > 1 {
                    "constant"
                } else {
                    "animated"
                });
            } else if hit.key.triangle.is_some() {
                row["triangle_samples"] = json!(track.count);
            }
            ranked.push((hit.error, hit.value, row));
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
        ranked.into_iter().map(|(_, _, row)| row).collect()
    }
}

const SEAM_MM: f64 = 0.5;
const DEFAULT_NEAR_GAP_MM: f64 = 10.;

fn near_gap_limit(params: &Value) -> Option<f64> {
    let value = params
        .get("near_gap_mm")
        .and_then(Value::as_f64)
        .unwrap_or(DEFAULT_NEAR_GAP_MM);
    (value.is_finite() && value > 0.).then_some(value)
}

fn pair(
    a: &Mesh,
    b: &Mesh,
    frame: i64,
    mm: f64,
    row: &Value,
    scratch: &mut geometry::Scratch,
    parallel: bool,
) -> Option<Hit> {
    let crossings = row["intersecting_tris"].as_u64()?;
    let m = a
        .surface()
        .measure(b.surface(), crossings, mm, scratch, parallel)?;
    let bounds = if let Some((lo, hi)) =
        super::v3_of(row.get("intersection_min")).zip(super::v3_of(row.get("intersection_max")))
    {
        Bounds(lo.into(), hi.into())
    } else {
        Bounds(a.bounds.0.max(b.bounds.0), a.bounds.1.min(b.bounds.1))
    };
    let kind = if crossings == 0 && (m.a_in_b != m.b_in_a) {
        "containment"
    } else if m
        .max
        .is_some_and(|depth| depth <= SEAM_MM + 8. * f32::EPSILON as f64)
    {
        "seam"
    } else {
        "clipping"
    };
    let mut details = json!({"intersecting_tris":crossings,"depth_mm":{"max":m.max,"p95":m.p95},"outline_mm":m.outline_mm,"a_in_b":m.a_in_b,"b_in_a":m.b_in_a});
    // A separate key keeps the fitted pose out of both the actionable
    // sweep peak and the baseline for a later, unseated crossing.
    let fitted = !m.contacts.is_empty() && m.max.is_some_and(|d| fitted::seated(a, b, d / mm));
    let kind = if fitted {
        details["contact_kind"] = json!(kind);
        "fitted_attachment"
    } else {
        kind
    };
    Some(Hit {
        samples: 1,
        key: Key {
            frame,
            objects: vec![a.name.clone(), b.name.clone()],
            kind: kind.into(),
            triangle: None,
            layer: None,
        },
        probes: m.contacts,
        value: m.max.unwrap_or(0.),
        error: !fitted && kind != "seam",
        bounds,
        details,
    })
}

pub(super) fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    crate::eval::flush(ctx.engine, ctx.state)?;
    let mut scan = Scan {
        include_static: params["include_static"] == true,
        save: params["save_baseline"]
            .as_str()
            .map(Writer::new)
            .transpose()?,
        ..Default::default()
    };
    for pair in params["allowlist"].as_array().into_iter().flatten() {
        let a = pair["a"].as_str().unwrap_or_default();
        let b = pair["b"].as_str().unwrap_or_default();
        let pattern = a.contains(['*', '?']) || b.contains(['*', '?']);
        if a.is_empty()
            || b.is_empty()
            || (!pattern && a == b)
            || pair["reason"]
                .as_str()
                .unwrap_or_default()
                .trim()
                .is_empty()
        {
            return Err(validation(
                "Allowlist entries require two distinct names or glob patterns and a reason",
            ));
        }
        if pattern {
            scan.patterns.push((a.into(), b.into()));
            continue;
        }
        scan.allowed
            .entry(a.min(b).into())
            .or_default()
            .insert(a.max(b).into());
    }
    if let Some(path) = params["baseline"].as_str() {
        scan.old = Some(Baseline::load(path)?);
    }
    let mut payload = serde_json::Map::new();
    if params["camera"].is_string() {
        payload.insert("camera_required".into(), json!(true));
    }
    for k in ["objects", "camera"] {
        if let Some(v) = params.get(k) {
            payload.insert(k.into(), v.clone());
        }
    }
    let hierarchy = Hierarchy::gather(ctx.engine)?;
    let requested = frames(params)?;
    // The native gather changes only the integer frame, leaving the original
    // subframe in effect for camera optics. Retain that path for fractional
    // playheads. Normally gather the selection once and sample only the
    // camera after each seek, alongside mesh, overlap and depth queries.
    let streaming = requested.is_some()
        && crate::shots::rna_value(ctx.engine, "scene.frame_subframe").and_then(|v| v.as_f64())
            == Some(0.);
    let gathered = if streaming {
        super::gather(ctx.engine, Value::Object(payload))?
    } else {
        gather_frames(ctx.engine, params, payload, requested.clone())?
    };
    scan.samples = requested.unwrap_or_else(|| gathered.frames.iter().map(|f| f.frame).collect());
    let cameras = if streaming {
        super::marker_cameras(ctx.engine, params, &scan.samples)
            .unwrap_or_default()
            .into_iter()
            .flat_map(|(cam, fs)| fs.into_iter().map(move |f| (f, cam.clone())))
            .collect::<HashMap<_, _>>()
    } else {
        HashMap::new()
    };
    let names = hierarchy.nodes.keys().cloned().collect::<Vec<_>>();
    let rig = params["rig"] == true;
    crate::handlers::scene::with_viewport_enabled(ctx.engine, &names, || {
        mesh::with_sweep(|sweep| {
            let selection = gathered
                .frames
                .first()
                .ok_or_else(|| validation("no frames to evaluate"))?;
            sweep
                .select(selection, scan.samples.len() > 1)
                .map_err(mesh::failed)?;
            for i in 0..scan.samples.len() {
                if crate::handlers::jobs::is_cancelled() {
                    return Err(CommandError::new(
                        ErrorCode::JobCancelled,
                        "Lint was cancelled",
                    ));
                }
                let number = scan.samples[i];
                sweep.seek(number).map_err(mesh::failed)?;
                let current;
                let frame = if streaming {
                    let camera = cameras.get(&number).or(gathered.camera.as_ref());
                    let mut p = json!({"objects":[]});
                    if let Some(name) = camera {
                        p["camera"] = json!(name);
                    }
                    current = super::gather(ctx.engine, p)?;
                    &current.frames[0]
                } else {
                    &gathered.frames[i]
                };
                let geometry = sweep
                    .read(
                        ctx.engine,
                        scan.old.is_some(),
                        scan.old.is_none() && scan.save.is_none(),
                        rig,
                    )
                    .map_err(mesh::failed)?;
                scan.frame(
                    ctx,
                    params,
                    &hierarchy,
                    frame,
                    [gathered.width, gathered.height],
                    geometry,
                )?;
                if rig {
                    let hits = rig::check(ctx.engine, params, &hierarchy, selection, number)
                        .map_err(mesh::failed)?;
                    for hit in hits {
                        scan.observe::<true>(
                            hit,
                            None,
                            ctx.engine,
                            frame,
                            [gathered.width, gathered.height],
                            &HashSet::new(),
                        )?;
                    }
                }
            }
            Ok(())
        })
    })?;
    let mut policy = crate::handlers::scene::Suppression::new(params);
    policy.count_materials(ctx.engine, params)?;
    let snapshot = scan.save.take();
    let frames = scan.samples.clone();
    // Flush joints are useful for review, but never count as defects,
    // consume the findings budget or trip --fail-on warning.
    let (info, mut findings): (Vec<_>, Vec<_>) = scan
        .findings()
        .into_iter()
        .filter(|row| {
            policy.keep(row["kind"].as_str().unwrap_or_default())
                && row["contact_kind"]
                    .as_str()
                    .is_none_or(|kind| policy.keep(kind))
        })
        .partition(|row| row["severity"] == "info");
    let (mut fitted, mut seams): (Vec<_>, Vec<_>) = info
        .into_iter()
        .partition(|row| row["kind"] == "fitted_attachment");
    let errors = findings.iter().filter(|r| r["severity"] == "error").count();
    let warnings = findings.len() - errors;
    let ok = match params["fail_on"].as_str() {
        Some("error") => errors == 0,
        Some("warning") => findings.is_empty(),
        _ => true,
    };
    let top = params["top"].as_u64().unwrap_or(20) as usize;
    findings.truncate(top);
    seams.truncate(top);
    if let Some(dir) = params["crops"].as_str() {
        output::crops(ctx, dir, &mut findings)?;
    }
    if let (Some(entries), Some(path)) = (snapshot, params["save_baseline"].as_str()) {
        output::publish(ctx, path.as_ref(), entries.finish()?)?;
    }
    let mut result =
        json!({"ok":ok,"errors":errors,"warnings":warnings,"frames":frames,"findings":findings});
    policy.receipt(&mut result);
    if !fitted.is_empty() {
        result["fitted_attachment_count"] = json!(fitted.len());
        fitted.truncate(top);
        result["fitted_attachments"] = Value::Array(fitted);
    }
    if !seams.is_empty() {
        result["seams"] = Value::Array(seams);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_gap_limit_defaults_to_10_and_zero_disables() {
        assert_eq!(near_gap_limit(&json!({})), Some(10.));
        assert_eq!(near_gap_limit(&json!({"near_gap_mm":0})), None);
        assert_eq!(near_gap_limit(&json!({"near_gap_mm":0.1})), Some(0.1));
        assert_eq!(near_gap_limit(&json!({"near_gap_mm":5})), Some(5.));
        assert_eq!(near_gap_limit(&json!({"near_gap_mm":-1})), None);
    }
}
