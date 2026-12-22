//! scene.lint: opt-in scene diagnostics over the evaluated meshes. Renders
//! never call lint; escalation runs after measurement, policy, baseline
//! comparison and top-N selection.
mod atlas;
mod baseline;
mod fitted;
mod geometry;
mod mesh;
mod output;
mod policy;
mod pose;
mod rig;
#[cfg(test)]
pub(crate) use rig::{MAX_AREA_RATIO, MAX_EDGE_STRAIN, MAX_INFLUENCES};
mod selection;
mod shader;
mod triangulate;
mod uv;
mod visibility;

use crate::native_core_ops::camera::project::surfaces::{self, Shown};
use crate::native_core_ops::geom::{
    CameraView,
    bvh::intersection_segments,
    capture,
    math::M4,
    select::{Hierarchy, MAX_FRAMES},
};
use crate::native_core_ops::spatial::clearance::at_frames_shown;
use crate::native_core_ops::support::validation;
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_protocol::{CommandError, ErrorCode};
use baseline::{Baseline, Key, Triangle, Writer};
use geometry::Bounds;
use glam::{DMat4, DVec3};
use mesh::Mesh;
use selection::Entry;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

pub fn register(reg: &mut NativeRegistry) {
    reg.register("scene.lint", handle);
}

/// A row-major kernel matrix as glam stores it.
fn matrix(m: &M4) -> DMat4 {
    DMat4::from_cols_array_2d(m).transpose()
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
        Value::String(s) => vec![check(s.parse().map_err(|_| bad())?)?],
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
// Keep small scans on the caller.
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
    probes: Vec<DVec3>,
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

/// One sampled pose as its camera sees it. The camera is one that frames
/// points (perspective or orthographic), or absent.
struct View<'a> {
    frame: i64,
    camera: Option<&'a CameraView>,
    occluders: &'a visibility::Occluders<'a>,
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
        view: &View<'_>,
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
        if let Some(camera) = view.camera {
            let Bounds(lo, hi) = hit.bounds;
            let framing = visibility::frame_box(camera, lo, hi);
            let size = camera.resolution.map(i64::from);
            let shown = framing.visible_fraction > 0.
                && key.objects.iter().any(|n| visible.contains(n.as_str()));
            hit.details["visible"] = json!(shown);
            hit.details["camera"] = json!(camera.name);
            hit.details["resolution"] = json!(size);
            hit.details["bbox_px"] = framing
                .bounds
                .map(|b| visibility::pixels(b, size))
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
            self.flush(view);
        }
        Ok(())
    }

    fn flush(&mut self, view: &View<'_>) {
        if let Some(camera) = view.camera {
            visibility::check(view.occluders, camera, &mut self.pending);
        }
        for hit in self.pending.drain(..) {
            let Some(track) = self
                .tracks
                .get_mut(&(hit.key.objects.clone(), hit.key.kind.clone()))
            else {
                continue;
            };
            if track.peak.as_ref().is_none_or(|old| {
                hit.value > old.value
                    || (hit.value == old.value
                        && hit.details["visible"] == true
                        && old.details["visible"] != true)
            }) {
                track.peak = Some(hit);
            }
        }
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

    // Leave the crossing batch (including its baseline order) entirely
    // independent of the gap threshold.
    fn gaps(&self, meshes: &[Mesh], frame: i64, mm: f64, limit: f64, hits: &mut Vec<Hit>) {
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
                    .max(DVec3::ZERO);
                if delta.length_squared() > radius * radius || self.exempt(a, b) {
                    continue;
                }
                if !a.surface().closed || !b.surface().closed {
                    continue;
                }
                let Some((d, p, q)) = a.surface().near_gap(
                    b.surface(),
                    [a.hierarchy(), b.hierarchy()],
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

    fn contacts(&self, hierarchy: &Hierarchy, meshes: &[Mesh], frame: i64, mm: f64) -> Vec<Hit> {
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
                candidates.push(ids);
            }
        }
        // Match the name-major baseline order.
        candidates.sort_unstable();
        let mut results: Vec<_> = (0..candidates.len()).map(|_| None).collect();
        let grain = if meshes.iter().any(|m| m.faces.len() > 4096) {
            1
        } else {
            8
        };
        let few = candidates.len() <= 4;
        parallel_chunks(&mut results, grain, |start, chunk| {
            let mut scratch = geometry::Scratch::default();
            for (offset, result) in chunk.iter_mut().enumerate() {
                let (i, j) = candidates[start + offset];
                *result = pair(&meshes[i], &meshes[j], frame, mm, &mut scratch, few);
            }
        });
        results.into_iter().flatten().collect()
    }

    fn frame(
        &mut self,
        params: &Value,
        hierarchy: &Hierarchy,
        view: &View<'_>,
        (meshes, mm): (Vec<Mesh>, f64),
        surfaces: &HashMap<&str, &Shown>,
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
                targets.push(m.name.clone());
            }
        }
        let mut hits = self.contacts(hierarchy, &meshes, view.frame, mm);
        if let Some(limit) = near_gap_limit(params) {
            self.gaps(&meshes, view.frame, mm, limit, &mut hits);
        }
        // The whole-object buffer is needed only for missing maps and
        // admitting static pairs. Local UV and contact visibility uses rays.
        let mut visible = HashSet::new();
        if let Some(camera) = view.camera {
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
            targets.extend(names.into_iter().cloned());
            targets.sort_unstable();
            targets.dedup();
            let drawn: Vec<_> = targets
                .iter()
                .filter_map(|name| Some((name.as_str(), *surfaces.get(name.as_str())?)))
                .collect();
            if !drawn.is_empty() {
                visible = visibility::whole(view.occluders, camera, &drawn);
            }
        }
        for m in &meshes {
            let key = |kind: &str, triangle| Key {
                frame: view.frame,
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
                    view,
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
                        view,
                        &visible,
                    )?;
                }
            }
        }
        for hit in hits {
            self.observe::<false>(hit, None, view, &visible)?;
        }
        self.flush(view);
        Ok(())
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

// The exact kernel names the crossing triangles; depth, outline and
// containment are measured on the same surfaces.
fn pair(
    a: &Mesh,
    b: &Mesh,
    frame: i64,
    mm: f64,
    scratch: &mut geometry::Scratch,
    parallel: bool,
) -> Option<Hit> {
    let segments = intersection_segments(a.hierarchy(), b.hierarchy());
    let crossings = segments.len() as u64;
    let m = a
        .surface()
        .measure(b.surface(), crossings, mm, scratch, parallel)?;
    let bounds = if segments.is_empty() {
        Bounds(a.bounds.0.max(b.bounds.0), a.bounds.1.min(b.bounds.1))
    } else {
        let ends: Vec<_> = segments
            .as_flattened()
            .iter()
            .map(|&p| DVec3::from(p))
            .collect();
        Bounds::of(&ends)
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

/// The finding kind of one engine lowering warning.
fn warning_kind(message: &str) -> &'static str {
    if message.contains("unsupported modifier") || message.contains("custom split normals") {
        "unsupported_modifier"
    } else if message.contains("unsupported shader node")
        || message.starts_with("Material '")
        || message.starts_with("World")
        || message.starts_with("Light")
    {
        "unsupported_shader_node"
    } else if message.starts_with("Object '") {
        "unsupported_modifier"
    } else {
        "unsupported_shader_node"
    }
}

/// The object named by an `Object 'NAME': ...` warning.
fn warning_object(message: &str) -> Option<&str> {
    let rest = message.strip_prefix("Object '")?;
    let (name, _) = rest.split_once("':")?;
    (!name.is_empty()).then_some(name)
}

fn handle(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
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
    let objects = selection::canonical(ctx.engine)?;
    let selected = selection::objects(&objects, params)?;
    let infos: Vec<_> = objects.iter().map(|o| o.info.clone()).collect();
    let hierarchy = Hierarchy::from_objects(&infos);
    // Frames asked for are sought; without any the scene is read as it
    // stands, between frames or not.
    let sought: Option<Vec<i32>> =
        frames(params)?.map(|frames| frames.into_iter().map(|frame| frame as i32).collect());
    scan.samples = match &sought {
        Some(frames) => frames.iter().map(|&frame| i64::from(frame)).collect(),
        None => vec![i64::from(capture::scene_frame(ctx.engine))],
    };
    let cameras = selection::Cameras::new(ctx.engine, &objects, params, &scan.samples)?;
    let rig = params["rig"] == true;
    let mut sources: Vec<_> = selected
        .iter()
        .filter(|o| o.info.kind == "MESH")
        .map(|o| mesh::Source {
            name: o.info.name.clone(),
            object: o.old,
        })
        .collect();
    sources.sort_by(|a, b| a.name.cmp(&b.name));
    let mut sweep = mesh::Sweep::new(sources, scan.samples.len() > 1);
    let (comparing, compact) = (
        scan.old.is_some(),
        scan.old.is_none() && scan.save.is_none(),
    );
    // A listed object that is disabled everywhere is still posed, with the
    // armatures a rig check reads.
    let shown: Vec<&Entry> = selected
        .iter()
        .chain(objects.iter().filter(|o| rig && o.info.kind == "ARMATURE"))
        .collect();
    // Showing a disabled object moves the scene to the whole frame.
    let whole = sought.is_some()
        || shown
            .iter()
            .any(|o| o.info.hide_viewport && o.info.hide_render);
    let shown: Vec<String> = shown.iter().map(|o| o.info.name.clone()).collect();
    at_frames_shown(ctx.engine, sought.as_deref(), &shown, |engine, frame| {
        if crate::handlers::jobs::is_cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "Lint was cancelled",
            ));
        }
        let frame = i64::from(frame);
        let posed = selection::canonical(engine)?;
        // Every surface as a render shows it: what the camera sees of it can
        // hide a finding, and haze hides none.
        let shown = surfaces::shown(engine)?;
        let seen: HashMap<_, _> = shown.iter().map(|s| (s.surface.name.as_str(), s)).collect();
        let by_name: HashMap<_, _> = shown
            .iter()
            .map(|s| (s.surface.name.as_str(), &s.surface))
            .collect();
        let worlds: HashMap<_, _> = posed
            .iter()
            .map(|o| (o.info.name.as_str(), matrix(&o.info.matrix_world)))
            .collect();
        let occluders = visibility::Occluders::new(shown.iter().filter(|s| s.camera).collect());
        let camera = cameras.at(engine, frame).filter(visibility::frames_points);
        let view = View {
            frame,
            camera: camera.as_ref(),
            occluders: &occluders,
        };
        let meshes = sweep.read(engine, &by_name, &worlds, comparing, compact);
        let mm = selection::metres(engine) * 1000.;
        scan.frame(params, &hierarchy, &view, (meshes, mm), &seen)?;
        if rig {
            let listed: Vec<_> = selected
                .iter()
                .filter_map(|s| posed.iter().find(|o| o.old == s.old))
                .cloned()
                .collect();
            let hits = rig::check(engine, params, &posed, &listed, &by_name, &mut sweep, frame)?;
            for hit in hits {
                scan.observe::<true>(hit, None, &view, &HashSet::new())?;
            }
        }
        Ok(())
    })?;
    let mut policy = policy::Suppression::new(params);
    {
        let surfaces = capture::surfaces(ctx.engine)?;
        let by_name = surfaces.iter().map(|s| (s.name.as_str(), s)).collect();
        policy.count_materials(ctx.engine, params, &objects, &by_name);
    }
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
    let listed = params["objects"].as_array();
    for message in ctx.engine.warnings() {
        let object = warning_object(message);
        if let (Some(listed), Some(name)) = (listed, object)
            && !listed.iter().any(|value| value.as_str() == Some(name))
        {
            continue;
        }
        let kind = warning_kind(message);
        if !policy.keep(kind) {
            continue;
        }
        let objects = object.map(|name| vec![name.to_owned()]).unwrap_or_default();
        findings.push(json!({
            "kind": kind,
            "severity": "warning",
            "objects": objects,
            "message": message,
        }));
    }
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
        output::crops(ctx, dir, &mut findings, whole)?;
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
mod tests;
