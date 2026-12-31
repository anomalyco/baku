//! scene.overlaps: object pairs whose world bounding boxes overlap or, with `exact`, whose
//! evaluated meshes cross or lie one inside the other.

use crate::native_core_ops::geom::bvh::intersection_segments;
use crate::native_core_ops::geom::select::{
    FRAME_LIMIT, GEOMETRY_TYPES, Hierarchy, expand_members,
};
use crate::native_core_ops::geom::{ObjectInfo, TriBvh, V3, capture};
use crate::native_core_ops::spatial::clearance::at_frames_shown;
use crate::native_core_ops::support::{bool_param, i64_param, not_found, round, str_list};
use crate::native_core_ops::support::{round3, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

/// Below this volume a bounding box is flat and has no fraction to report.
const EPS: f64 = 1e-9;

/// Two objects whose world bounding boxes overlap, with the box they share.
struct Candidate {
    a: usize,
    b: usize,
    lo: V3,
    hi: V3,
    volume: f64,
    fraction: f64,
}

fn box_volume(lo: V3, hi: V3) -> f64 {
    (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
}

fn aabb_row(objs: &[&ObjectInfo], c: &Candidate) -> Map<String, Value> {
    let mut row = Map::new();
    row.insert("a".into(), json!(objs[c.a].name));
    row.insert("b".into(), json!(objs[c.b].name));
    row.insert(
        "aabb_overlap".into(),
        json!({"min": round3(c.lo, 5), "max": round3(c.hi, 5)}),
    );
    row.insert("aabb_overlap_volume".into(), json!(round(c.volume, 5)));
    row.insert("aabb_overlap_fraction".into(), json!(round(c.fraction, 5)));
    row
}

/// The evaluated triangles of one object, for the exact test.
struct Mesh {
    bvh: TriBvh,
    min: V3,
    max: V3,
    /// A vertex that stands for the whole mesh when it crosses nothing.
    first: V3,
}

impl Mesh {
    /// None for an object without evaluated faces.
    fn read(engine: &NativeEngine, name: &str) -> Option<Self> {
        let surface = capture::surface(engine, name).ok()?;
        if surface.is_empty() {
            return None;
        }
        let (min, max) = surface.aabb()?;
        Some(Self {
            bvh: surface.bvh(),
            min,
            max,
            first: *surface.positions.first()?,
        })
    }

    /// Whether this mesh, which crosses nothing of `other`, lies inside it: its box is within
    /// the other's and one of its vertices is enclosed, by ray parity.
    fn inside(&self, other: &Self) -> bool {
        (0..3).all(|k| self.min[k] >= other.min[k] && self.max[k] <= other.max[k])
            && other.bvh.contains(self.first)
    }
}

/// What the exact test adds to a box overlap: how many triangle pairs cross, the bounds of
/// where they do and which mesh contains the other. None when the meshes do not overlap.
fn exact_overlap(a: Option<&Mesh>, b: Option<&Mesh>) -> Option<(usize, Value, Value)> {
    let (a, b) = (a?, b?);
    let segments = intersection_segments(&a.bvh, &b.bvh);
    let Some(first) = segments.first() else {
        let contained = if a.inside(b) {
            "a_in_b"
        } else if b.inside(a) {
            "b_in_a"
        } else {
            return None;
        };
        return Some((0, Value::Null, json!(contained)));
    };
    let (mut min, mut max) = (first[0], first[0]);
    for point in segments.iter().flatten() {
        for k in 0..3 {
            min[k] = min[k].min(point[k]);
            max[k] = max[k].max(point[k]);
        }
    }
    Some((
        segments.len(),
        json!({"min": round3(min, 5), "max": round3(max, 5)}),
        Value::Null,
    ))
}

fn missing_objects(missing: &[&String]) -> CommandError {
    let names: Vec<&str> = missing.iter().map(|name| name.as_str()).collect();
    not_found(format!("Object(s) not found: {}", names.join(", ")))
        .with_hint("Run `scene.inspect` to list object names.")
        .with_details(json!({"missing": missing}))
}

/// Geometry objects that render in the view layer.
fn renders(object: &ObjectInfo) -> bool {
    GEOMETRY_TYPES.contains(&object.kind.as_str()) && object.renders
}

/// The integer at `key`, which a request may leave out but not fill with anything else.
fn int_param(params: &Value, key: &str) -> Result<Option<i64>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => i64_param(params, key)
            // A whole number beyond i64 is still one.
            .or_else(|| value.is_u64().then_some(i64::MAX))
            .map(Some)
            .ok_or_else(|| validation(format!("'{key}' must be an integer"))),
    }
}

/// Which objects a request checks and how it reports them.
struct Request {
    exact: bool,
    gap: bool,
    ignore_same: bool,
    limit: Option<usize>,
    /// The objects to test, expanded to their members with include_children. None: every
    /// geometry object that renders.
    objects: Option<Vec<String>>,
    /// The objects to test them against, expanded likewise.
    against: Option<Vec<String>>,
    /// With include_children the listed objects are the hierarchies; otherwise top-level
    /// roots are.
    listed: Option<Vec<String>>,
    hierarchy: Option<Hierarchy>,
}

impl Request {
    /// Reads a request against the scene's objects; `NotFound` when it names one that is
    /// not there.
    fn read(all: &[ObjectInfo], params: &Value) -> Result<Self, CommandError> {
        let mut objects = str_list(params, "objects");
        let mut against = str_list(params, "against");
        let include_children = bool_param(params, "include_children", false);
        let ignore_same = bool_param(params, "ignore_same_hierarchy", false);
        let limit = int_param(params, "limit")?
            .map(|limit| {
                usize::try_from(limit).map_err(|_| validation("'limit' must not be negative"))
            })
            .transpose()?;
        let shared = shared_in_scene(all);
        // A hierarchy is read by name through every object of the scene.
        if (include_children || ignore_same)
            && let Some(name) = all
                .iter()
                .find_map(|object| shared.get(object.name.as_str()))
        {
            return Err(shared_name(name));
        }
        let hierarchy = (include_children || ignore_same).then(|| {
            let named = by_name(all);
            if named.len() == all.len() {
                return Hierarchy::from_objects(all);
            }
            let held: Vec<ObjectInfo> = all
                .iter()
                .filter(|object| {
                    named
                        .get(object.name.as_str())
                        .is_some_and(|held| std::ptr::eq(*held, *object))
                })
                .cloned()
                .collect();
            Hierarchy::from_objects(&held)
        });
        let mut listed: Option<Vec<String>> = None;
        if let Some(h) = hierarchy.as_ref().filter(|_| include_children) {
            let mut both = objects.clone().unwrap_or_default();
            both.extend(against.iter().flatten().cloned());
            listed = Some(both);
            objects = objects.map(|o| expand_members(h, &o));
            against = against.map(|a| expand_members(h, &a));
        }
        let known: HashSet<&str> = all.iter().map(|o| o.name.as_str()).collect();
        let mut reported = HashSet::new();
        let missing: Vec<&String> = objects
            .iter()
            .flatten()
            .chain(against.iter().flatten())
            .filter(|name| !known.contains(name.as_str()) && reported.insert(name.as_str()))
            .collect();
        if !missing.is_empty() {
            return Err(missing_objects(&missing));
        }
        Ok(Self {
            exact: bool_param(params, "exact", false),
            gap: bool_param(params, "gap", false),
            ignore_same,
            limit,
            objects,
            against,
            listed,
            hierarchy,
        })
    }

    /// The objects the request names, as far as it names any.
    fn named(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        self.objects
            .iter()
            .flatten()
            .chain(self.against.iter().flatten())
            .filter(|name| seen.insert(name.as_str()))
            .cloned()
            .collect()
    }
}

/// The names more than one object of the scene has. Evaluated transforms, bounds and
/// meshes are read by name, so either object could be the one that comes back.
fn shared_in_scene(all: &[ObjectInfo]) -> HashSet<&str> {
    let mut names = HashSet::new();
    all.iter()
        .filter(|object| object.in_scene)
        .map(|object| object.name.as_str())
        .filter(|name| !names.insert(*name))
        .collect()
}

fn shared_name(name: &str) -> CommandError {
    validation(format!(
        "{name}: more than one object of the scene has this name"
    ))
    .with_hint("Rename one of them: evaluated geometry is read by name.")
}

/// The object each name means. A linked object and a local one can share a name: a request
/// means the one the scene holds.
fn by_name(all: &[ObjectInfo]) -> HashMap<&str, &ObjectInfo> {
    let mut by_name: HashMap<&str, &ObjectInfo> = HashMap::with_capacity(all.len());
    for object in all {
        by_name
            .entry(object.name.as_str())
            .and_modify(|held| {
                if !held.in_scene && object.in_scene {
                    *held = object;
                }
            })
            .or_insert(object);
    }
    by_name
}

/// The objects a request checks, and for each whether it is among `objects`, among
/// `against` and which hierarchy it belongs to.
struct Checked<'a> {
    objects: Vec<&'a ObjectInfo>,
    in_objects: Vec<bool>,
    in_against: Vec<bool>,
    /// Filled with ignore_same_hierarchy.
    units: Option<Vec<&'a str>>,
}

/// The union of both sets; without 'objects', every object that renders plus 'against'.
/// Refused when one of them has a name another object of the scene has too.
fn checked<'a>(all: &'a [ObjectInfo], request: &'a Request) -> Result<Checked<'a>, CommandError> {
    let by_name = by_name(all);
    let mut objects: Vec<&ObjectInfo> = match &request.objects {
        Some(_) => Vec::new(),
        None => all.iter().filter(|o| renders(o)).collect(),
    };
    let mut taken: HashSet<&str> = objects.iter().map(|o| o.name.as_str()).collect();
    let named = request.objects.iter().chain(&request.against).flatten();
    for name in named {
        if let Some(object) = by_name.get(name.as_str())
            && taken.insert(object.name.as_str())
        {
            objects.push(object);
        }
    }
    let set = |names: &'a Option<Vec<String>>| -> Option<HashSet<&'a str>> {
        names
            .as_ref()
            .map(|names| names.iter().map(String::as_str).collect())
    };
    let (wanted, versus) = (set(&request.objects), set(&request.against));
    let listed = request.listed.as_deref();
    let shared = shared_in_scene(all);
    if let Some(object) = objects
        .iter()
        .find(|object| shared.contains(object.name.as_str()))
    {
        return Err(shared_name(&object.name));
    }
    Ok(Checked {
        in_objects: objects
            .iter()
            .map(|o| wanted.as_ref().is_none_or(|s| s.contains(o.name.as_str())))
            .collect(),
        in_against: objects
            .iter()
            .map(|o| versus.as_ref().is_some_and(|s| s.contains(o.name.as_str())))
            .collect(),
        units: request
            .hierarchy
            .as_ref()
            .filter(|_| request.ignore_same)
            .map(|h| objects.iter().map(|o| h.unit(&o.name, listed)).collect()),
        objects,
    })
}

/// gap: checked pairs that do not overlap, with the distance between their boxes.
#[derive(Default)]
struct Gaps(Vec<(usize, usize, f64)>);

impl Gaps {
    /// Notes a pair that does not overlap. Only the nearest `limit` are ever reported, so
    /// no more than a few times that many are held.
    fn note(&mut self, a: usize, b: usize, distance: f64, limit: Option<usize>) {
        self.0.push((a, b, distance));
        if let Some(limit) = limit
            && self.0.len() >= limit.saturating_mul(2).saturating_add(1024)
        {
            self.nearest(Some(limit));
        }
    }

    /// Orders the gaps nearest first, earlier pairs first among equals, and keeps `limit`.
    fn nearest(&mut self, limit: Option<usize>) {
        self.0.sort_by(|x, y| x.2.total_cmp(&y.2));
        if let Some(limit) = limit {
            self.0.truncate(limit);
        }
    }
}

/// The pairs of checked objects whose boxes overlap, and what else the report counts.
#[derive(Default)]
struct Pairing {
    candidates: Vec<Candidate>,
    gaps: Gaps,
    skipped_same: u64,
}

/// A world box whose corners are all finite numbers.
fn finite(bounds: (V3, V3)) -> Option<(V3, V3)> {
    let (lo, hi) = bounds;
    lo.iter()
        .chain(&hi)
        .all(|x| x.is_finite())
        .then_some(bounds)
}

fn pair_up(checked: &Checked<'_>, request: &Request) -> Pairing {
    let boxes: Vec<Option<(V3, V3)>> = checked
        .objects
        .iter()
        .map(|o| o.bounds_world().and_then(finite))
        .collect();
    let versus = request.against.is_some();
    let (in_objects, in_against) = (&checked.in_objects, &checked.in_against);
    let mut out = Pairing::default();
    for i in 0..boxes.len() {
        let Some((alo, ahi)) = boxes[i] else {
            continue;
        };
        for j in (i + 1)..boxes.len() {
            let Some((blo, bhi)) = boxes[j] else {
                continue;
            };
            if versus && !((in_objects[i] && in_against[j]) || (in_against[i] && in_objects[j])) {
                continue;
            }
            let lo = [alo[0].max(blo[0]), alo[1].max(blo[1]), alo[2].max(blo[2])];
            let hi = [ahi[0].min(bhi[0]), ahi[1].min(bhi[1]), ahi[2].min(bhi[2])];
            let apart = (0..3).any(|k| hi[k] < lo[k]);
            if apart && !request.gap {
                continue;
            }
            if let Some(units) = &checked.units
                && units[i] == units[j]
            {
                out.skipped_same += u64::from(!apart);
                continue;
            }
            if apart {
                let between: f64 = (0..3).map(|k| (lo[k] - hi[k]).max(0.0).powi(2)).sum();
                out.gaps.note(i, j, between.sqrt(), request.limit);
                continue;
            }
            let volume = box_volume(lo, hi);
            let smaller = box_volume(alo, ahi).min(box_volume(blo, bhi));
            out.candidates.push(Candidate {
                a: i,
                b: j,
                lo,
                hi,
                volume,
                fraction: if smaller > EPS { volume / smaller } else { 1.0 },
            });
        }
    }
    out
}

fn overlaps(engine: &NativeEngine, request: &Request) -> Result<Value, CommandError> {
    let all = capture::objects(engine)?;
    let checked = checked(&all, request)?;
    let objs = &checked.objects;
    let mut pairing = pair_up(&checked, request);
    // Every overlap is counted; only the rows the request asks for are built.
    let keep = request.limit.unwrap_or(usize::MAX);
    let mut rows = Vec::new();
    let mut overlap_count = pairing.candidates.len();
    if !request.exact {
        rows = pairing
            .candidates
            .iter()
            .take(keep)
            .map(|c| Value::Object(aabb_row(objs, c)))
            .collect();
    } else {
        overlap_count = 0;
        let mut meshes: Vec<Option<Option<Mesh>>> = objs.iter().map(|_| None).collect();
        for c in &pairing.candidates {
            for index in [c.a, c.b] {
                if meshes[index].is_none() {
                    meshes[index] = Some(Mesh::read(engine, &objs[index].name));
                }
            }
            let mesh = |index: usize| meshes[index].as_ref().and_then(Option::as_ref);
            let Some((tris, intersection, contained)) = exact_overlap(mesh(c.a), mesh(c.b)) else {
                if request.gap {
                    pairing.gaps.note(c.a, c.b, 0.0, request.limit);
                }
                continue;
            };
            overlap_count += 1;
            if rows.len() < keep {
                let mut row = aabb_row(objs, c);
                row.insert("intersecting_tris".into(), json!(tris));
                row.insert("intersection".into(), intersection);
                row.insert("contained".into(), contained);
                rows.push(Value::Object(row));
            }
        }
    }
    let mut out = json!({
        "mode": if request.exact { "exact" } else { "aabb" },
        "frame": engine.frame(),
        "objects_checked": objs.len(),
        "aabb_candidates": pairing.candidates.len(),
        "overlap_count": overlap_count,
        "pairs": rows,
    });
    if request.ignore_same {
        out["skipped_same_hierarchy"] = json!(pairing.skipped_same);
    }
    if request.gap {
        pairing.gaps.nearest(request.limit);
        out["gaps"] = pairing
            .gaps
            .0
            .iter()
            .map(|(a, b, d)| json!({"a": objs[*a].name, "b": objs[*b].name, "distance": round(*d, 5)}))
            .collect();
    }
    Ok(out)
}

fn handle_overlaps(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let frame = int_param(params, "frame")?
        .map(|frame| {
            if (-FRAME_LIMIT..=FRAME_LIMIT).contains(&frame) {
                Ok(frame as i32)
            } else {
                Err(validation(format!(
                    "'frame' must be a frame from -{FRAME_LIMIT} to {FRAME_LIMIT}"
                )))
            }
        })
        .transpose()?;
    let request = Request::read(&capture::objects(ctx.engine)?, params)?;
    let mut out = None;
    // A named object hidden from viewports and renders is shown for the read: the engine
    // otherwise keeps it without its modifiers.
    at_frames_shown(
        ctx.engine,
        frame.as_ref().map(std::slice::from_ref),
        &request.named(),
        |engine, _| {
            out = Some(overlaps(engine, &request)?);
            Ok(())
        },
    )?;
    out.ok_or_else(|| {
        CommandError::new(
            ErrorCode::InternalError,
            "the session could not be copied for a read",
        )
    })
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("scene.overlaps", handle_overlaps);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::geom::math::identity;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;
    use std::f64::consts::FRAC_PI_4;

    fn place(h: &mut Harness, name: &str, geometry: &author::MeshGeometry, at: V3) {
        let made = author::create_mesh_object(&mut h.engine, name, geometry, Some(at)).unwrap();
        assert_eq!(made, name);
    }

    fn cubes(spots: &[(&str, V3)]) -> Harness {
        let mut h = Harness::empty();
        for &(name, at) in spots {
            place(&mut h, name, &author::cube(0.5), at);
        }
        h
    }

    fn parent(h: &mut Harness, child: &str, to: &str) {
        let (child, to) = (
            author::object_handle(&h.engine, child).unwrap(),
            author::object_handle(&h.engine, to).unwrap(),
        );
        h.engine.set_ptr(child, "parent", Some(to)).unwrap();
    }

    fn names(rows: &Value) -> Vec<(String, String)> {
        rows.as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["a"].as_str().unwrap().to_string(),
                    row["b"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    }

    fn pair(a: &str, b: &str) -> (String, String) {
        (a.to_string(), b.to_string())
    }

    #[test]
    fn boxes_overlap_where_rotated_meshes_do_not() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [0.8, 0.8, 0.0])]);
        for name in ["A", "B"] {
            author::set_transform(&mut h.engine, name, None, Some([0.0, 0.0, FRAC_PI_4]), None)
                .unwrap();
        }
        let before = h.engine.exact_save().to_vec();
        let boxes = h.ok("scene.overlaps", json!({}));
        assert_eq!(boxes["mode"], "aabb");
        assert_eq!(boxes["frame"], json!(h.engine.frame()));
        assert_eq!(boxes["objects_checked"], 2);
        assert_eq!(
            (&boxes["aabb_candidates"], &boxes["overlap_count"]),
            (&json!(1), &json!(1))
        );
        assert_eq!(names(&boxes["pairs"]), [pair("A", "B")]);
        let row = &boxes["pairs"][0];
        // Each diamond's box reaches 0.5 * sqrt(2) from its centre.
        let reach = 0.5 * 2f64.sqrt();
        let side = 2.0 * reach - 0.8;
        assert!((row["aabb_overlap"]["min"][0].as_f64().unwrap() - (0.8 - reach)).abs() < 1e-5);
        assert!((row["aabb_overlap"]["max"][0].as_f64().unwrap() - reach).abs() < 1e-5);
        assert!((row["aabb_overlap_volume"].as_f64().unwrap() - side * side).abs() < 1e-4);
        assert!((row["aabb_overlap_fraction"].as_f64().unwrap() - side * side / 2.0).abs() < 1e-4);
        assert!(row.get("intersecting_tris").is_none() && row.get("contained").is_none());

        let exact = h.ok("scene.overlaps", json!({"exact": true, "gap": true}));
        assert_eq!(exact["mode"], "exact");
        assert_eq!(
            (&exact["aabb_candidates"], &exact["overlap_count"]),
            (&json!(1), &json!(0))
        );
        assert_eq!(exact["pairs"], json!([]));
        assert_eq!(
            exact["gaps"],
            json!([{"a": "A", "b": "B", "distance": 0.0}])
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn crossing_meshes_report_where_they_cross() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [0.75, 0.25, 0.25])]);
        let out = h.ok("scene.overlaps", json!({"exact": true}));
        assert_eq!(out["overlap_count"], 1);
        let row = &out["pairs"][0];
        assert!(row["intersecting_tris"].as_u64().unwrap() > 0, "{row}");
        assert_eq!(row["contained"], Value::Null);
        // The surfaces meet around the shared box, x from 0.25 to 0.5.
        assert_eq!(row["intersection"]["min"], json!([0.25, -0.25, -0.25]));
        assert_eq!(row["intersection"]["max"], json!([0.5, 0.5, 0.5]));
        assert_eq!(row["aabb_overlap"]["min"], json!([0.25, -0.25, -0.25]));
        assert_eq!(row["aabb_overlap"]["max"], json!([0.5, 0.5, 0.5]));
        assert_eq!(row["aabb_overlap_volume"], json!(0.14063));
        assert_eq!(row["aabb_overlap_fraction"], json!(0.14063));
    }

    #[test]
    fn touching_faces_overlap_as_boxes_only() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [1.0, 0.0, 0.0])]);
        let boxes = h.ok("scene.overlaps", json!({}));
        assert_eq!(boxes["overlap_count"], 1);
        assert_eq!(boxes["pairs"][0]["aabb_overlap_volume"], json!(0.0));
        assert_eq!(boxes["pairs"][0]["aabb_overlap_fraction"], json!(0.0));
        let exact = h.ok("scene.overlaps", json!({"exact": true}));
        assert_eq!(
            (&exact["aabb_candidates"], &exact["overlap_count"]),
            (&json!(1), &json!(0))
        );
        assert!(exact.get("gaps").is_none());

        // Pushed in squarely, the faces of one lie in the planes of the other's: an overlap
        // confined to coplanar faces is not a crossing.
        author::set_location(&mut h.engine, "B", [0.75, 0.0, 0.0]).unwrap();
        let exact = h.ok("scene.overlaps", json!({"exact": true}));
        assert_eq!(
            (&exact["aabb_candidates"], &exact["overlap_count"]),
            (&json!(1), &json!(0))
        );
    }

    #[test]
    fn a_mesh_inside_another_is_contained() {
        let mut h = Harness::empty();
        place(&mut h, "Inner", &author::cube(0.25), [0.1, 0.0, 0.0]);
        place(&mut h, "Outer", &author::uv_sphere(1.0, 16, 8), [0.0; 3]);
        let out = h.ok("scene.overlaps", json!({"exact": true}));
        let row = &out["pairs"][0];
        assert_eq!((&row["a"], &row["b"]), (&json!("Inner"), &json!("Outer")));
        assert_eq!(row["contained"], "a_in_b");
        assert_eq!(row["intersecting_tris"], 0);
        assert_eq!(row["intersection"], Value::Null);
        assert_eq!(row["aabb_overlap_fraction"], json!(1.0));

        let out = h.ok(
            "scene.overlaps",
            json!({"objects": ["Outer"], "against": ["Inner"], "exact": true}),
        );
        assert_eq!(names(&out["pairs"]), [pair("Outer", "Inner")]);
        assert_eq!(out["pairs"][0]["contained"], "b_in_a");

        // Inside the other's box but outside its surface.
        author::set_location(&mut h.engine, "Inner", [0.8, 0.8, 0.0]).unwrap();
        author::set_transform(&mut h.engine, "Inner", None, None, Some([0.2; 3])).unwrap();
        let out = h.ok("scene.overlaps", json!({"exact": true}));
        assert_eq!(
            (&out["aabb_candidates"], &out["overlap_count"]),
            (&json!(1), &json!(0))
        );
    }

    /// Three cubes in a row that reach into their neighbours, and one far away. They are
    /// staggered: faces that merely coincide do not cross.
    fn row() -> Harness {
        cubes(&[
            ("A", [0.0; 3]),
            ("B", [0.75, 0.125, 0.125]),
            ("C", [1.5, 0.25, 0.25]),
            ("Far", [9.0, 0.0, 0.0]),
        ])
    }

    #[test]
    fn against_limit_and_gap_shape_the_report() {
        let mut h = row();
        let all = h.ok("scene.overlaps", json!({}));
        assert_eq!(all["objects_checked"], 4);
        assert_eq!(names(&all["pairs"]), [pair("A", "B"), pair("B", "C")]);

        let out = h.ok(
            "scene.overlaps",
            json!({"objects": ["C", "A"], "against": ["B"]}),
        );
        assert_eq!(out["objects_checked"], 3);
        assert_eq!(names(&out["pairs"]), [pair("C", "B"), pair("A", "B")]);

        let out = h.ok("scene.overlaps", json!({"against": ["B"], "exact": true}));
        assert_eq!(out["objects_checked"], 4);
        assert_eq!(names(&out["pairs"]), [pair("A", "B"), pair("B", "C")]);

        let out = h.ok("scene.overlaps", json!({"limit": 1, "gap": true}));
        assert_eq!(out["overlap_count"], 2);
        assert_eq!(names(&out["pairs"]), [pair("A", "B")]);
        assert_eq!(out["gaps"], json!([{"a": "A", "b": "C", "distance": 0.5}]));
        let out = h.ok("scene.overlaps", json!({"gap": true}));
        assert_eq!(
            names(&out["gaps"]),
            [
                pair("A", "C"),
                pair("C", "Far"),
                pair("B", "Far"),
                pair("A", "Far")
            ]
        );
        assert_eq!(out["gaps"][3]["distance"], json!(8.0));
        let out = h.ok("scene.overlaps", json!({"limit": 0}));
        assert_eq!(
            (&out["overlap_count"], &out["pairs"]),
            (&json!(2), &json!([]))
        );
    }

    #[test]
    fn hierarchies_group_and_excuse_their_members() {
        let mut h = row();
        parent(&mut h, "B", "A");
        let out = h.ok("scene.overlaps", json!({"ignore_same_hierarchy": true}));
        assert_eq!(out["skipped_same_hierarchy"], 1);
        assert_eq!(names(&out["pairs"]), [pair("B", "C")]);
        assert!(
            h.ok("scene.overlaps", json!({}))
                .get("skipped_same_hierarchy")
                .is_none()
        );

        // A stands for itself and its child.
        let out = h.ok(
            "scene.overlaps",
            json!({"objects": ["A"], "against": ["C"], "include_children": true}),
        );
        assert_eq!(out["objects_checked"], 3);
        assert_eq!(names(&out["pairs"]), [pair("B", "C")]);
        let out = h.ok(
            "scene.overlaps",
            json!({"objects": ["A", "C"], "include_children": true, "ignore_same_hierarchy": true, "exact": true}),
        );
        assert_eq!(out["skipped_same_hierarchy"], 1);
        assert_eq!(names(&out["pairs"]), [pair("B", "C")]);
        let out = h.ok(
            "scene.overlaps",
            json!({"objects": ["A"], "against": ["C"]}),
        );
        assert_eq!(out["pairs"], json!([]));
    }

    #[test]
    fn only_rendered_geometry_is_checked_by_default() {
        let mut h = Harness::factory();
        place(&mut h, "Shell", &author::cube(1.5), [0.0; 3]);
        let out = h.ok("scene.overlaps", json!({}));
        assert_eq!(out["objects_checked"], 2);
        assert_eq!(names(&out["pairs"]), [pair("Cube", "Shell")]);

        let shell = author::object_handle(&h.engine, "Shell").unwrap();
        h.engine
            .set_json(shell, "hide_render", json!(true))
            .unwrap();
        let out = h.ok("scene.overlaps", json!({}));
        assert_eq!(
            (&out["objects_checked"], &out["overlap_count"]),
            (&json!(1), &json!(0))
        );
        // Named objects are checked whether they render or not; ones without bounds pair
        // with nothing.
        let out = h.ok(
            "scene.overlaps",
            json!({"objects": ["Shell", "Camera", "Cube"], "exact": true}),
        );
        assert_eq!(out["objects_checked"], 3);
        assert_eq!(names(&out["pairs"]), [pair("Shell", "Cube")]);
        assert_eq!(out["pairs"][0]["contained"], "b_in_a");
    }

    #[test]
    fn the_requested_frame_is_evaluated() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [3.0, 0.25, 0.25])]);
        let b = author::object_handle(&h.engine, "B").unwrap();
        h.engine
            .keyframe_insert(b, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "B", [0.75, 0.25, 0.25]).unwrap();
        h.engine
            .keyframe_insert(b, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let before = h.engine.exact_save().to_vec();
        let now = h.ok("scene.overlaps", json!({"exact": true}));
        assert_eq!(
            (&now["frame"], &now["overlap_count"]),
            (&json!(1), &json!(0))
        );
        let later = h.ok("scene.overlaps", json!({"exact": true, "frame": 11}));
        assert_eq!(
            (&later["frame"], &later["overlap_count"]),
            (&json!(11), &json!(1))
        );
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn unknown_objects_are_not_found() {
        let mut h = row();
        let before = h.engine.exact_save().to_vec();
        let err = h.err(
            "scene.overlaps",
            json!({"objects": ["A", "Nope"], "against": ["Gone", "B"], "frame": 5}),
        );
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "Object(s) not found: Nope, Gone");
        assert_eq!(err.details, Some(json!({"missing": ["Nope", "Gone"]})));
        let err = h.err("scene.overlaps", json!({"against": ["Nope"]}));
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }
    #[test]
    fn a_disabled_object_overlaps_by_its_evaluated_mesh() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        // A small cube in a corner of the cage that the rounded surface stays clear of.
        place(&mut h, "Probe", &author::cube(0.25), [0.9, 0.9, 0.9]);
        let request = json!({"objects": ["Cube", "Probe"], "exact": true});
        let shown = h.ok("scene.overlaps", request.clone());
        assert_eq!(
            (&shown["aabb_candidates"], &shown["overlap_count"]),
            (&json!(1), &json!(0))
        );
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let before = h.engine.exact_save().to_vec();
        for params in [
            request.clone(),
            json!({"objects": ["Probe"], "against": ["Cube"], "exact": true, "frame": 4}),
        ] {
            let hidden = h.ok("scene.overlaps", params);
            assert_eq!(hidden["overlap_count"], 0, "{hidden}");
            assert_eq!(hidden["aabb_candidates"], 1);
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// Collection.flag bit of a collection that renders do not show.
    const HIDDEN_FROM_RENDERS: i16 = 1 << 3;

    /// Writes a collection's flags into the saved file.
    fn collection_flag(h: &mut Harness, name: &str, flag: i16) {
        let all = h.engine.document().as_bytes();
        let collection = h.engine.find(Kind::Collection, name).unwrap();
        let field = h.engine.value(collection).unwrap().field("flag").unwrap();
        let at = field.bytes().as_ptr() as usize - all.as_ptr() as usize;
        let mut bytes = all.to_vec();
        bytes[at..at + 2].copy_from_slice(&flag.to_le_bytes());
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }

    #[test]
    fn objects_of_a_collection_that_does_not_render_are_left_out_by_default() {
        let mut h = Harness::factory();
        place(&mut h, "Helper", &author::cube(0.5), [1.0, 0.25, 0.25]);
        let scene = h.engine.active_scene().unwrap();
        let master = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        let aside = h.engine.create(Kind::Collection, "Aside").unwrap();
        h.engine.link_child(master, aside).unwrap();
        let helper = author::object_handle(&h.engine, "Helper").unwrap();
        h.engine.link_object(aside, helper).unwrap();
        h.engine.unlink_object(master, helper).unwrap();
        // A collection the engine creates carries the flag of a scene's own collection, which
        // a collection of a saved file does not.
        collection_flag(&mut h, "Aside", 0);
        let out = h.ok("scene.overlaps", json!({}));
        assert_eq!(out["objects_checked"], 2);
        assert_eq!(names(&out["pairs"]), [pair("Cube", "Helper")]);

        collection_flag(&mut h, "Aside", HIDDEN_FROM_RENDERS);
        let out = h.ok("scene.overlaps", json!({"exact": true}));
        assert_eq!(
            (&out["objects_checked"], &out["overlap_count"]),
            (&json!(1), &json!(0))
        );
        assert_eq!(out["pairs"], json!([]));
        // Named, it is checked all the same.
        let out = h.ok("scene.overlaps", json!({"against": ["Helper"]}));
        assert_eq!(out["objects_checked"], 2);
        assert_eq!(names(&out["pairs"]), [pair("Cube", "Helper")]);
    }
    /// One object as the scene describes it, with a world box.
    fn described(name: &str, min: V3, max: V3) -> ObjectInfo {
        ObjectInfo {
            name: name.to_string(),
            kind: "MESH".to_string(),
            data: None,
            parent: None,
            matrix_world: identity(),
            location: [0.0; 3],
            rotation_euler: [0.0; 3],
            scale: [1.0; 3],
            bounds_local: Some((min, max)),
            world_bounds: None,
            hide_viewport: false,
            hide_render: false,
            renders: true,
            in_scene: true,
            collections: Vec::new(),
            materials: Vec::new(),
        }
    }

    #[test]
    fn many_objects_are_paired_by_index_and_gaps_kept_to_the_limit() {
        // Unit boxes in a row, each reaching into the next one only.
        let all: Vec<ObjectInfo> = (0..3000)
            .map(|i| {
                let x = 0.75 * f64::from(i);
                described(&format!("Box {i}"), [x, 0.0, 0.0], [x + 1.0, 1.0, 1.0])
            })
            .collect();
        let half = |odd: usize| -> Vec<&str> {
            all.iter()
                .skip(odd)
                .step_by(2)
                .map(|o| o.name.as_str())
                .collect()
        };
        let request = Request::read(
            &all,
            &json!({"objects": half(0), "against": half(1), "gap": true, "limit": 5}),
        )
        .unwrap();
        let checked = checked(&all, &request).unwrap();
        assert_eq!(checked.objects.len(), 3000);
        let mut pairing = pair_up(&checked, &request);
        // Every box and its neighbour: one is even, the other odd.
        assert_eq!(pairing.candidates.len(), 2999);
        assert!(pairing.gaps.0.len() < 5 * 2 + 1024);
        pairing.gaps.nearest(request.limit);
        // The nearest pairs of an even and an odd box that do not touch are three apart.
        let gaps: Vec<(&str, &str, f64)> = pairing
            .gaps
            .0
            .iter()
            .map(|&(a, b, d)| {
                (
                    checked.objects[a].name.as_str(),
                    checked.objects[b].name.as_str(),
                    d,
                )
            })
            .collect();
        assert_eq!(
            gaps,
            [
                ("Box 0", "Box 3", 1.25),
                ("Box 2", "Box 5", 1.25),
                ("Box 4", "Box 1", 1.25),
                ("Box 4", "Box 7", 1.25),
                ("Box 6", "Box 3", 1.25),
            ]
        );
    }

    #[test]
    fn boxes_that_are_not_finite_pair_with_nothing() {
        let mut broken = described("Broken", [0.0; 3], [1.0; 3]);
        broken.matrix_world[1][3] = f64::NAN;
        let all = [
            described("Inside", [0.0; 3], [1.0; 3]),
            described("Endless", [f64::NEG_INFINITY; 3], [f64::INFINITY; 3]),
            broken,
            described("Beside", [0.5; 3], [2.0; 3]),
        ];
        let request = Request::read(&all, &json!({"gap": true})).unwrap();
        let checked = checked(&all, &request).unwrap();
        assert_eq!(checked.objects.len(), 4);
        let pairing = pair_up(&checked, &request);
        let pairs: Vec<(usize, usize)> = pairing.candidates.iter().map(|c| (c.a, c.b)).collect();
        assert_eq!(pairs, [(0, 3)]);
        assert!(pairing.gaps.0.is_empty());
        assert_eq!(finite(([0.0; 3], [1.0; 3])), Some(([0.0; 3], [1.0; 3])));
        assert_eq!(finite(([0.0; 3], [1.0, f64::INFINITY, 1.0])), None);
    }

    #[test]
    fn limit_and_frame_are_whole_numbers_in_range() {
        let mut h = row();
        let run = |h: &mut Harness, params: Value| {
            h.reg.run(
                "scene.overlaps",
                &params,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
        };
        let out = run(&mut h, json!({"limit": 1.0, "frame": 3.0})).unwrap();
        assert_eq!(
            (&out["overlap_count"], &out["frame"]),
            (&json!(2), &json!(3))
        );
        assert_eq!(names(&out["pairs"]), [pair("A", "B")]);
        let out = run(&mut h, json!({"limit": u64::MAX})).unwrap();
        assert_eq!(out["pairs"].as_array().unwrap().len(), 2);
        let out = run(&mut h, json!({"limit": 1, "exact": true, "gap": true})).unwrap();
        assert_eq!(out["overlap_count"], 2);
        assert_eq!(names(&out["pairs"]), [pair("A", "B")]);
        assert_eq!(names(&out["gaps"]), [pair("A", "C")]);
        for (params, message) in [
            (json!({"limit": -1}), "'limit' must not be negative"),
            (json!({"limit": 1.5}), "'limit' must be an integer"),
            (json!({"limit": "2"}), "'limit' must be an integer"),
            (json!({"frame": 0.5}), "'frame' must be an integer"),
            (
                json!({"frame": 99_999_999_999i64}),
                "'frame' must be a frame from -1048574 to 1048574",
            ),
            (
                json!({"frame": u64::MAX}),
                "'frame' must be a frame from -1048574 to 1048574",
            ),
            (json!({"frame": -1e300}), "'frame' must be an integer"),
        ] {
            let err = run(&mut h, params.clone()).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(err.message, message, "{params}");
        }
        assert_eq!(h.engine.frame(), 1);
    }
    #[test]
    fn a_name_two_objects_share_is_the_one_of_the_scene() {
        // An object outside the scene comes first in the file under the name of one in it.
        let mut stray = described("Box", [50.0; 3], [51.0; 3]);
        stray.in_scene = false;
        stray.renders = false;
        let all = [
            stray,
            described("Box", [0.0; 3], [1.0; 3]),
            described("Beside", [0.5; 3], [2.0; 3]),
        ];
        for params in [json!({}), json!({"objects": ["Box", "Beside"]})] {
            let request = Request::read(&all, &params).unwrap();
            let checked = checked(&all, &request).unwrap();
            let boxes: Vec<_> = checked
                .objects
                .iter()
                .map(|o| (o.name.as_str(), o.in_scene))
                .collect();
            assert_eq!(boxes.len(), 2, "{params}");
            assert!(boxes.contains(&("Box", true)), "{params}");
            assert_eq!(pair_up(&checked, &request).candidates.len(), 1, "{params}");
        }
    }
    #[test]
    fn a_hierarchy_is_read_from_the_objects_of_the_scene() {
        // A stray outside the scene comes after the child it shares a name with.
        let root = described("Root", [0.0; 3], [1.0; 3]);
        let mut child = described("Child", [0.5; 3], [2.0; 3]);
        child.parent = Some("Root".to_string());
        let mut stray = described("Child", [50.0; 3], [51.0; 3]);
        stray.kind = "EMPTY".to_string();
        stray.in_scene = false;
        stray.renders = false;
        stray.hide_render = true;
        let other = described("Other", [0.25; 3], [3.0; 3]);
        for order in [[0, 1, 2, 3], [2, 0, 1, 3], [0, 2, 3, 1]] {
            let pool = [root.clone(), child.clone(), stray.clone(), other.clone()];
            let all: Vec<ObjectInfo> = order.iter().map(|&i| pool[i].clone()).collect();
            // Root stands for itself and its child.
            let request = Request::read(
                &all,
                &json!({"objects": ["Root"], "against": ["Other"], "include_children": true}),
            )
            .unwrap();
            assert_eq!(
                request.objects.as_deref(),
                Some(&["Root".to_string(), "Child".to_string()][..]),
                "{order:?}"
            );
            // Root and its child are one hierarchy, and Other is another.
            let request = Request::read(&all, &json!({"ignore_same_hierarchy": true})).unwrap();
            let checked = checked(&all, &request).unwrap();
            let pairing = pair_up(&checked, &request);
            assert_eq!(pairing.skipped_same, 1, "{order:?}");
            assert_eq!(pairing.candidates.len(), 2, "{order:?}");
        }
    }
    #[test]
    fn a_name_two_objects_of_the_scene_share_is_refused() {
        // Two walls nine apart under one name, and a box that reaches into the second.
        let all = [
            described("Wall", [8.5, -0.5, -0.5], [9.5, 0.5, 0.5]),
            described("Wall", [-0.5; 3], [0.5; 3]),
            described("Box", [-0.25, -0.5, -0.5], [0.75, 0.5, 0.5]),
            described("Far", [20.0; 3], [21.0; 3]),
        ];
        let refused = |params: Value| {
            let error = match Request::read(&all, &params) {
                Ok(request) => checked(&all, &request).err(),
                Err(error) => Some(error),
            };
            error.map(|error| {
                assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
                assert!(
                    error
                        .fix_hint
                        .is_some_and(|hint| hint.starts_with("Rename"))
                );
                error.message
            })
        };
        let shared = Some("Wall: more than one object of the scene has this name".to_string());
        // Every object that renders, a wall by name, and a hierarchy that holds them.
        for params in [
            json!({}),
            json!({"objects": ["Wall", "Box"]}),
            json!({"objects": ["Box"], "against": ["Far", "Wall"]}),
            json!({"objects": ["Box", "Far"], "ignore_same_hierarchy": true}),
            json!({"objects": ["Box"], "against": ["Far"], "include_children": true}),
        ] {
            assert_eq!(refused(params.clone()), shared, "{params}");
        }
        // Objects with names of their own are checked as ever.
        assert_eq!(
            refused(json!({"objects": ["Box", "Far"], "gap": true})),
            None
        );

        // Through the command, at the scene's frame and at another.
        let mut h = cubes(&[
            ("Wall", [9.0, 0.0, 0.0]),
            ("WalX", [0.0; 3]),
            ("Box", [0.25, 0.125, 0.125]),
        ]);
        let unique = h.ok("scene.overlaps", json!({}));
        assert_eq!(names(&unique["pairs"]), [pair("WalX", "Box")]);
        let b = author::object_handle(&h.engine, "WalX").unwrap();
        let field = h.engine.value(b).unwrap().field("id.name").unwrap();
        let all = h.engine.document().as_bytes();
        let at = field.bytes().as_ptr() as usize - all.as_ptr() as usize;
        let mut bytes = all.to_vec();
        // The name follows the two letters of the datablock's kind.
        bytes[at + 2 + 3] = b'l';
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
        let before = h.engine.exact_save().to_vec();
        for params in [
            json!({}),
            json!({"exact": true, "frame": 4}),
            json!({"objects": ["Wall", "Box"]}),
        ] {
            let err = h.err("scene.overlaps", params.clone());
            assert_eq!(err.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(err.message, shared.clone().unwrap(), "{params}");
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }
}
