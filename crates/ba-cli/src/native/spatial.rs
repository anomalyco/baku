//! scene.overlaps and spatial.clearance on the in-process document, measured with the
//! exact triangle kernel the daemon's command module uses (`ba_core::dom::geom`) over the
//! evaluated world-space triangles the script host hands out.
use super::{fallback, ops::eval_js};
use anyhow::{Context, Result, bail, ensure};
use ba_core::dom::geom::{TriBvh, V3, bvh, math};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

/// Millimetres per scene unit: the in-process document is in metres.
const MM: f64 = 1000.;
/// Below this volume a bounding box is flat and has no fraction to report.
const EPS: f64 = 1e-9;

/// The evaluated triangles of one object.
struct Surface {
    name: String,
    /// A user part, not studio scaffolding or a decal.
    part: bool,
    /// Watertight, so that a point can be inside it.
    closed: bool,
    positions: Vec<V3>,
    bvh: TriBvh,
    /// The world box of its vertices, when they are finite.
    bounds: Option<(V3, V3)>,
}

struct Scene {
    frame: i64,
    surfaces: Vec<Surface>,
    index: HashMap<String, usize>,
}

impl Surface {
    fn decode(row: &Value) -> Result<Self> {
        let bytes = |key: &str| -> Result<Vec<u8>> {
            STANDARD
                .decode(row[key].as_str().context("missing surface buffer")?)
                .context("invalid surface buffer")
        };
        let (raw, corners) = (bytes("positions")?, bytes("triangles")?);
        ensure!(
            raw.len() % 24 == 0 && corners.len() % 12 == 0,
            "truncated surface buffer"
        );
        let positions: Vec<V3> = raw.as_chunks::<8>().0.as_chunks::<3>().0
            .iter()
            .map(|p| p.map(f64::from_le_bytes))
            .collect();
        let triangles: Vec<[u32; 3]> = corners.as_chunks::<4>().0.as_chunks::<3>().0
            .iter()
            .map(|t| t.map(u32::from_le_bytes))
            .collect();
        ensure!(
            triangles
                .iter()
                .flatten()
                .all(|&corner| (corner as usize) < positions.len()),
            "surface triangle names a missing vertex"
        );
        Ok(Self::new(
            row["name"].as_str().context("missing surface name")?,
            row["part"] == true,
            row["closed"] == true,
            positions,
            &triangles,
        ))
    }

    fn new(name: &str, part: bool, closed: bool, positions: Vec<V3>, triangles: &[[u32; 3]]) -> Self {
        Self {
            name: name.to_owned(),
            part,
            closed,
            bvh: TriBvh::build(&positions, triangles),
            bounds: math::aabb_of(&positions)
                .filter(|(lo, hi)| lo.iter().chain(hi).all(|x| x.is_finite())),
            positions,
        }
    }

    /// Whether this surface, which crosses nothing of `other`, lies inside it. Only a closed
    /// surface has an inside, and a point on it is on neither side: the vertex farthest from
    /// `other` decides, or the centre of a triangle when every vertex touches it.
    fn inside(&self, other: &Self) -> bool {
        let (Some((lo, hi)), Some((olo, ohi))) = (self.bounds, other.bounds) else {
            return false;
        };
        if !other.closed || !(0..3).all(|k| lo[k] >= olo[k] && hi[k] <= ohi[k]) {
            return false;
        }
        // The coordinates were single precision: nearer than its rounding is touching.
        let reach = olo.iter().chain(&ohi).fold(0f64, |m, x| m.max(x.abs()));
        let touching = 4. * f64::from(f32::EPSILON) * reach;
        let farthest = |points: &mut dyn Iterator<Item = V3>| {
            points
                .filter_map(|p| Some((other.bvh.closest_point(p)?.distance, p)))
                .filter(|(distance, _)| *distance > touching)
                .max_by(|x, y| x.0.total_cmp(&y.0))
                .map(|(_, p)| p)
        };
        let mut centres = (0..self.bvh.len())
            .filter_map(|i| self.bvh.triangle(u32::try_from(i).ok()?))
            .map(|[a, b, c]| math::scale(math::add(math::add(a, b), c), 1. / 3.));
        farthest(&mut self.positions.iter().copied())
            .or_else(|| farthest(&mut centres))
            .is_some_and(|p| other.bvh.contains(p))
    }

    /// How deep this surface reaches into the closed `solid`: the distance to the solid's
    /// surface from the deepest of its vertices inside. Zero when none is.
    fn depth_in(&self, solid: &Self) -> f64 {
        let Some((lo, hi)) = solid.bounds.filter(|_| solid.closed) else {
            return 0.;
        };
        self.positions
            .iter()
            .filter(|p| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]) && solid.bvh.contains(**p))
            .filter_map(|p| solid.bvh.closest_point(*p))
            .map(|hit| hit.distance)
            .fold(0., f64::max)
    }

    fn extent(&self) -> f64 {
        self.bounds.map_or(0., |(lo, hi)| {
            (0..3).map(|k| hi[k] - lo[k]).fold(0., f64::max)
        })
    }
}

/// Reads the named objects, or every visible mesh, at the scene's current frame.
fn read(dir: &Path, names: Option<&[String]>) -> Result<Scene> {
    let out = eval_js(
        dir,
        "return {frame: C.scene.frame_current, surfaces: ba.shape._surfaces(params.names)};",
        json!({ "names": names }),
        None,
    )?;
    let surfaces = out["surfaces"]
        .as_array()
        .context("missing surfaces")?
        .iter()
        .map(Surface::decode)
        .collect::<Result<Vec<_>>>()?;
    let mut index = HashMap::with_capacity(surfaces.len());
    for (i, surface) in surfaces.iter().enumerate() {
        // Evaluated geometry is read by name: either object could be the one meant.
        ensure!(
            index.insert(surface.name.clone(), i).is_none(),
            "{}: more than one object of the scene has this name | help: rename one of them",
            surface.name
        );
    }
    let mut missing: Vec<&str> = names
        .iter()
        .flat_map(|names| names.iter())
        .map(String::as_str)
        .filter(|name| !index.contains_key(*name))
        .collect();
    missing.dedup();
    ensure!(
        missing.is_empty(),
        "error[BA202]: Object(s) not found: {} | help: run scene.inspect to list object names",
        missing.join(", ")
    );
    Ok(Scene {
        frame: out["frame"].as_i64().unwrap_or(1),
        surfaces,
        index,
    })
}

/// Rounded to `digits` decimals; negative zero becomes zero.
fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    let rounded = (value * scale).round() / scale;
    if !rounded.is_finite() {
        value
    } else if rounded == 0. {
        0.
    } else {
        rounded
    }
}

fn round3(v: V3) -> V3 {
    v.map(|x| round(x, 5))
}

fn names(p: &Value, key: &str) -> Option<Vec<String>> {
    p[key].as_array().map(|list| {
        list.iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    })
}

/// What the exact test adds to a box overlap: how many triangle pairs cross, the bounds of
/// where they do and which mesh contains the other. None when the meshes do not overlap.
fn exact_overlap(a: &Surface, b: &Surface) -> Option<(usize, Value, Value)> {
    if a.bvh.is_empty() || b.bvh.is_empty() {
        return None;
    }
    let segments = bvh::intersection_segments(&a.bvh, &b.bvh);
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
        json!({"min": round3(min), "max": round3(max)}),
        Value::Null,
    ))
}

fn volume(lo: V3, hi: V3) -> f64 {
    (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
}

pub(super) fn overlaps(dir: &Path, p: &Value) -> Result<Value> {
    for key in ["include_children", "ignore_same_hierarchy"] {
        if p[key] == true {
            return Err(fallback(format!(
                "scene.overlaps option {key} requires ba-daemon"
            )));
        }
    }
    let (objects, against) = (names(p, "objects"), names(p, "against"));
    let (exact, gap) = (p["exact"] == true, p["gap"] == true);
    let limit = match p.get("limit").filter(|v| !v.is_null()) {
        None => usize::MAX,
        Some(limit) => usize::try_from(
            limit
                .as_u64()
                .context("'limit' must be a non-negative integer")?,
        )
        .unwrap_or(usize::MAX),
    };
    // Without 'objects' every visible part is checked, so every mesh is read.
    let named: Option<Vec<String>> = objects.as_ref().map(|objects| {
        objects
            .iter()
            .chain(against.iter().flatten())
            .cloned()
            .collect()
    });
    let mut scene = read(dir, named.as_deref())?;
    if objects.is_none()
        && let Some(against) = &against
    {
        // Named objects are read even when hidden.
        let hidden: Vec<String> = against
            .iter()
            .filter(|name| !scene.index.contains_key(*name))
            .cloned()
            .collect();
        if !hidden.is_empty() {
            for surface in read(dir, Some(&hidden))?.surfaces {
                scene.index.insert(surface.name.clone(), scene.surfaces.len());
                scene.surfaces.push(surface);
            }
        }
    }
    if let Some(frame) = p.get("frame").filter(|v| !v.is_null())
        && frame.as_i64() != Some(scene.frame)
    {
        return Err(fallback(
            "scene.overlaps at another frame requires ba-daemon",
        ));
    }
    let all = &scene.surfaces;
    // The union of both sets; without 'objects', every part plus 'against'.
    let mut checked: Vec<usize> = match &objects {
        Some(_) => Vec::new(),
        None => (0..all.len())
            .filter(|&i| all[i].part && !against.iter().flatten().any(|n| *n == all[i].name))
            .collect(),
    };
    let mut taken: HashSet<usize> = checked.iter().copied().collect();
    for name in objects.iter().chain(&against).flatten() {
        let i = scene.index[name];
        if taken.insert(i) {
            checked.push(i);
        }
    }
    let within = |set: &Option<Vec<String>>, i: usize| {
        set.as_ref()
            .map(|set| set.iter().any(|name| *name == all[i].name))
    };
    let in_objects: Vec<bool> = checked
        .iter()
        .map(|&i| within(&objects, i).unwrap_or(true))
        .collect();
    let in_against: Vec<bool> = checked
        .iter()
        .map(|&i| within(&against, i).unwrap_or(false))
        .collect();

    let mut rows = Vec::new();
    let mut gaps: Vec<(usize, usize, f64)> = Vec::new();
    let (mut candidates, mut overlap_count) = (0usize, 0usize);
    for i in 0..checked.len() {
        let a = &all[checked[i]];
        let Some((alo, ahi)) = a.bounds else {
            continue;
        };
        for j in (i + 1)..checked.len() {
            let b = &all[checked[j]];
            let Some((blo, bhi)) = b.bounds else {
                continue;
            };
            if against.is_some()
                && !((in_objects[i] && in_against[j]) || (in_against[i] && in_objects[j]))
            {
                continue;
            }
            let lo = [alo[0].max(blo[0]), alo[1].max(blo[1]), alo[2].max(blo[2])];
            let hi = [ahi[0].min(bhi[0]), ahi[1].min(bhi[1]), ahi[2].min(bhi[2])];
            if (0..3).any(|k| hi[k] < lo[k]) {
                if gap {
                    let between: f64 = (0..3).map(|k| (lo[k] - hi[k]).max(0.).powi(2)).sum();
                    gaps.push((i, j, between.sqrt()));
                }
                continue;
            }
            candidates += 1;
            let shared = volume(lo, hi);
            let smaller = volume(alo, ahi).min(volume(blo, bhi));
            let mut row = Map::new();
            row.insert("a".into(), json!(a.name));
            row.insert("b".into(), json!(b.name));
            row.insert(
                "aabb_overlap".into(),
                json!({"min": round3(lo), "max": round3(hi)}),
            );
            row.insert("aabb_overlap_volume".into(), json!(round(shared, 5)));
            row.insert(
                "aabb_overlap_fraction".into(),
                json!(round(if smaller > EPS { shared / smaller } else { 1. }, 5)),
            );
            if exact {
                let Some((tris, intersection, contained)) = exact_overlap(a, b) else {
                    if gap {
                        gaps.push((i, j, 0.));
                    }
                    continue;
                };
                row.insert("intersecting_tris".into(), json!(tris));
                row.insert("intersection".into(), intersection);
                row.insert("contained".into(), contained);
            }
            overlap_count += 1;
            if rows.len() < limit {
                rows.push(Value::Object(row));
            }
        }
    }
    let mut out = json!({
        "mode": if exact { "exact" } else { "aabb" },
        "frame": scene.frame,
        "objects_checked": checked.len(),
        "aabb_candidates": candidates,
        "overlap_count": overlap_count,
        "pairs": rows,
    });
    if gap {
        // Nearest first, earlier pairs first among equals.
        gaps.sort_by(|x, y| x.2.total_cmp(&y.2));
        gaps.truncate(limit);
        out["gaps"] = gaps
            .iter()
            .map(|&(i, j, d)| {
                json!({"a": all[checked[i]].name, "b": all[checked[j]].name, "distance": round(d, 5)})
            })
            .collect();
    }
    Ok(out)
}

/// The signed distance between two surfaces in scene units, a witness on each and whether
/// they intersect. Apart, it is the exact minimum distance between their triangles.
/// Crossing surfaces and a closed one holding (part of) the other intersect: the distance
/// is then minus the depth of the deepest vertex inside, or zero for sheets that cross
/// without one.
fn measure(a: &Surface, b: &Surface) -> (f64, V3, V3, bool) {
    let Some(pair) = bvh::closest_pair(&a.bvh, &b.bvh) else {
        return (f64::INFINITY, [0.; 3], [0.; 3], false);
    };
    let eps = 64. * f64::EPSILON * a.extent().max(b.extent());
    let gap = if pair.distance <= eps { 0. } else { pair.distance };
    let depth = a.depth_in(b).max(b.depth_in(a));
    if depth > eps {
        return (-depth, pair.point_a, pair.point_b, true);
    }
    if gap == 0.
        && let Some(&(i, j)) = bvh::intersecting_pairs(&a.bvh, &b.bvh, 1).first()
        && let (Some(ta), Some(tb)) = (a.bvh.triangle(i), b.bvh.triangle(j))
        && let Some([lo, hi]) = bvh::tri_tri_crossing(ta, tb)
    {
        let middle = math::lerp(lo, hi, 0.5);
        return (0., middle, middle, true);
    }
    (gap, pair.point_a, pair.point_b, false)
}

fn classify(signed: f64, hit: bool, contact: f64, near: f64) -> Result<&'static str> {
    ensure!(signed.is_finite(), "Non-finite surface distance");
    Ok(if hit {
        "INTERSECTING"
    } else if signed <= contact {
        "CONTACT"
    } else if signed <= near {
        "NEAR_GAP"
    } else {
        "DISJOINT"
    })
}

/// The gap of a signed distance: zero for a penetration, never a negative zero.
fn gap_of(signed: f64) -> f64 {
    signed.max(0.) + 0.
}

pub(super) fn clearance(dir: &Path, p: &Value) -> Result<Value> {
    let contact = p["contact_mm"].as_f64().unwrap_or(0.5);
    let near = p["near_gap_mm"].as_f64().unwrap_or(5.);
    ensure!(near >= contact, "near_gap_mm must be at least contact_mm");
    // The in-process document is measured as it stands; a timeline sweep is the daemon's.
    for key in ["frame", "frames", "frame_start", "frame_end", "frame_step"] {
        if p.get(key).is_some_and(|v| !v.is_null()) {
            return Err(fallback(format!(
                "spatial.clearance option {key} requires ba-daemon"
            )));
        }
    }
    let mut listed: Vec<String> = Vec::new();
    let mut pairs: Vec<[usize; 2]> = Vec::new();
    let mut add = |pair: &Value| -> Result<()> {
        let a = pair["a"].as_str().or_else(|| pair[0].as_str());
        let b = pair["b"].as_str().or_else(|| pair[1].as_str());
        let (Some(a), Some(b)) = (a, b) else {
            bail!("Expected a and b for each pair");
        };
        ensure!(a != b, "Expected distinct objects");
        pairs.push([a, b].map(|name| {
            listed.iter().position(|n| n == name).unwrap_or_else(|| {
                listed.push(name.to_owned());
                listed.len() - 1
            })
        }));
        Ok(())
    };
    let batch = p.get("pairs").is_some_and(|v| !v.is_null());
    if batch {
        let list = p["pairs"].as_array().context("Expected an array of pairs")?;
        ensure!(
            p.get("a").is_none() && p.get("b").is_none() && (1..=64).contains(&list.len()),
            "Pass a,b or 1–64 pairs, not both"
        );
        for pair in list {
            ensure!(
                matches!(pair, Value::Array(v) if v.len() == 2)
                    || matches!(pair, Value::Object(v) if v.len() == 2),
                "Expected {{a,b}} or [a,b] for each pair"
            );
            add(pair)?;
        }
    } else {
        add(p)?;
    }
    let scene = read(dir, Some(&listed))?;
    let surface = |name: &String| -> Result<&Surface> {
        let surface = &scene.surfaces[scene.index[name]];
        ensure!(
            !surface.bvh.is_empty() && surface.bounds.is_some(),
            "{name}: expected a nonempty finite triangle mesh"
        );
        Ok(surface)
    };
    // The surfaces are always measured in name order, so the witnesses of a minimum reached
    // at several places do not depend on which object the request names first.
    let measured = |[a, b]: [usize; 2]| -> Result<(f64, V3, V3, bool)> {
        let (a, b) = (&listed[a], &listed[b]);
        let (x, y) = (surface(a.min(b))?, surface(a.max(b))?);
        let (distance, p, q, hit) = measure(x, y);
        let (p, q) = if a < b { (p, q) } else { (q, p) };
        Ok((distance * MM, p, q, hit))
    };
    if !batch {
        let (signed, on_a, on_b, hit) = measured(pairs[0])?;
        let state = classify(signed, hit, contact, near)?;
        return Ok(json!({
            "a": listed[pairs[0][0]],
            "b": listed[pairs[0][1]],
            "gap_mm": gap_of(signed),
            "signed_distance_mm": signed,
            "state": state,
            "closest_a": on_a,
            "closest_b": on_b,
        }));
    }
    let mut rows = Vec::with_capacity(pairs.len());
    let mut worst: Option<(f64, bool, usize, &str)> = None;
    let mut failing = Vec::new();
    for (pair, &sides) in pairs.iter().enumerate() {
        let (signed, _, _, hit) = measured(sides)?;
        let state = classify(signed, hit, contact, near)?;
        if hit && failing.is_empty() {
            failing.push(scene.frame);
        }
        // The deepest intersection wins, then the smallest gap; ties keep input order.
        if worst.is_none_or(|(d, h, ..)| if hit == h { signed < d } else { hit }) {
            worst = Some((signed, hit, pair, state));
        }
        rows.push(json!({
            "frame": scene.frame,
            "pair": pair,
            "state": state,
            "signed_distance_mm": signed,
            "gap_mm": gap_of(signed),
        }));
    }
    let (signed, _, pair, state) = worst.context("Empty clearance batch")?;
    let named: Vec<[&String; 2]> = pairs
        .iter()
        .map(|&[a, b]| [&listed[a], &listed[b]])
        .collect();
    Ok(json!({
        "pairs": named,
        "gpu": [],
        "worst_frame": scene.frame,
        "worst_pair": pair,
        "worst_state": state,
        "min_distance_mm": gap_of(signed),
        "failing_frames": failing,
        "results": rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An axis-aligned box as twelve triangles.
    fn cube(name: &str, centre: V3, half: f64) -> Surface {
        let positions: Vec<V3> = (0..8)
            .map(|i| {
                [4, 2, 1].map(|bit| if i & bit != 0 { half } else { -half })
            })
            .map(|p| math::add(p, centre))
            .collect();
        // Each face as its two triangles; corner i has x from bit 2, y from bit 1, z from bit 0.
        let faces = [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ];
        let triangles: Vec<[u32; 3]> = faces
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect();
        Surface::new(name, true, true, positions, &triangles)
    }

    #[test]
    fn surfaces_apart_are_measured_between_their_triangles() {
        let a = cube("A", [0.; 3], 1.);
        let b = cube("B", [2.001, 0., 0.], 1.);
        let (distance, on_a, on_b, hit) = measure(&a, &b);
        assert!(!hit);
        assert!((distance - 0.001).abs() < 1e-12, "{distance}");
        assert!((on_a[0] - 1.).abs() < 1e-12 && (on_b[0] - 1.001).abs() < 1e-12);
        assert_eq!(classify(distance * MM, hit, 0.5, 5.).unwrap(), "NEAR_GAP");
        // A cube within the bounding box of a diagonal sheet is not on the sheet.
        let far = cube("Far", [1.6, 1.6, 0.], 0.3);
        let diagonal = Surface::new(
            "Diagonal",
            true,
            false,
            vec![[2., -0.5, -2.], [-0.5, 2., -2.], [-0.5, 2., 2.], [2., -0.5, 2.]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let (distance, _, _, hit) = measure(&diagonal, &far);
        assert!(!hit);
        assert!((distance - 1.1 / 2f64.sqrt()).abs() < 1e-9, "{distance}");
        assert!(exact_overlap(&diagonal, &a).is_some());
        assert!(exact_overlap(&diagonal, &far).is_none());
    }

    #[test]
    fn touching_crossing_and_contained_surfaces() {
        let a = cube("A", [0.; 3], 1.);
        let resting = cube("Resting", [0., 0., 2.], 1.);
        let (distance, _, _, hit) = measure(&a, &resting);
        assert_eq!((distance, hit), (0., false));
        assert_eq!(classify(distance, hit, 0.5, 5.).unwrap(), "CONTACT");
        assert!(exact_overlap(&a, &resting).is_none());

        let crossing = cube("Crossing", [1.5, 0.5, 0.5], 1.);
        let (distance, _, _, hit) = measure(&a, &crossing);
        assert!(hit);
        // The corner of each cube deepest in the other is half a unit from its faces.
        assert!((distance + 0.5).abs() < 1e-12, "{distance}");
        let (tris, intersection, contained) = exact_overlap(&a, &crossing).unwrap();
        assert!(tris > 0);
        assert_eq!(intersection["min"], json!([0.5, -0.5, -0.5]));
        assert_eq!(intersection["max"], json!([1.0, 1.0, 1.0]));
        assert_eq!(contained, Value::Null);

        let inner = cube("Inner", [0.25, 0., 0.], 0.25);
        let (distance, _, _, hit) = measure(&inner, &a);
        assert!(hit);
        assert!((distance + 0.75).abs() < 1e-12, "{distance}");
        assert_eq!(measure(&a, &inner).0, distance);
        assert_eq!(exact_overlap(&inner, &a).unwrap().2, "a_in_b");
        assert_eq!(exact_overlap(&a, &inner).unwrap().2, "b_in_a");

        // An open sheet has no inside: it crosses without a depth.
        let sheet = Surface::new(
            "Sheet",
            true,
            false,
            vec![[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        let open = Surface {
            closed: false,
            ..cube("Open", [0.; 3], 1.)
        };
        let (distance, on_sheet, on_open, hit) = measure(&sheet, &open);
        assert_eq!((distance, hit), (0., true));
        assert_eq!(on_sheet, on_open);
        assert_eq!(classify(distance, hit, 0.5, 5.).unwrap(), "INTERSECTING");
    }
    /// The faces of [`cube`] without its top: an open tray.
    fn tray(name: &str, centre: V3, half: f64) -> Surface {
        let whole = cube(name, centre, half);
        let triangles: Vec<[u32; 3]> = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4]]
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect();
        Surface::new(name, true, false, whole.positions, &triangles)
    }

    /// A closed block with a closed cavity in its middle, as one surface.
    fn hollow(name: &str, outer: f64, cavity: f64) -> Surface {
        let (shell, hole) = (cube(name, [0.; 3], outer), cube(name, [0.; 3], cavity));
        let mut positions = shell.positions;
        positions.extend(hole.positions);
        let triangles: Vec<[u32; 3]> = (0..2u32)
            .flat_map(|part| {
                [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
                    .into_iter()
                    .flat_map(move |[a, b, c, d]| {
                        [[a, b, c], [a, c, d]].map(|t: [u32; 3]| t.map(|v| v + 8 * part))
                    })
            })
            .collect();
        Surface::new(name, true, true, positions, &triangles)
    }

    #[test]
    fn a_part_in_an_open_tray_is_not_contained() {
        let tray = tray("Tray", [0.; 3], 1.);
        // Hovering between the walls, and resting on the tray's floor.
        for z in [0., -0.75] {
            let part = cube("Part", [0.2, 0.1, z], 0.25);
            assert!(!part.inside(&tray), "z {z}");
            assert!(exact_overlap(&part, &tray).is_none(), "z {z}");
            assert!(exact_overlap(&tray, &part).is_none(), "z {z}");
        }
        // The same tray with its lid is closed, and holds both.
        let closed = cube("Box", [0.; 3], 1.);
        for z in [0., -0.75] {
            let part = cube("Part", [0.2, 0.1, z], 0.25);
            assert_eq!(exact_overlap(&part, &closed).unwrap().2, "a_in_b", "z {z}");
            assert_eq!(exact_overlap(&closed, &part).unwrap().2, "b_in_a", "z {z}");
        }
    }

    #[test]
    fn a_part_resting_in_a_cavity_is_not_inside_the_block_around_it() {
        let block = hollow("Block", 2., 1.);
        // Flush on the cavity's floor: its lower corners are on the block's surface.
        let resting = cube("Resting", [0., 0., -0.75], 0.25);
        assert!(bvh::intersection_segments(&resting.bvh, &block.bvh).is_empty());
        assert!(!resting.inside(&block));
        assert!(exact_overlap(&resting, &block).is_none());
        assert!(exact_overlap(&block, &resting).is_none());
        // In the cavity's corner every corner but one touches a wall or the floor.
        let cornered = cube("Cornered", [-0.75, -0.75, -0.75], 0.25);
        assert!(exact_overlap(&cornered, &block).is_none());
        // Within the block's material it is contained, also flush against the cavity.
        let embedded = cube("Embedded", [0., 0., -1.25], 0.25);
        assert_eq!(exact_overlap(&embedded, &block).unwrap().2, "a_in_b");
        assert_eq!(exact_overlap(&block, &embedded).unwrap().2, "b_in_a");
    }

    #[test]
    fn containment_is_decided_off_the_boundary() {
        let solid = cube("Solid", [0.; 3], 1.);
        // Every vertex on a face of the solid: the triangle's centre is inside it.
        let spanning = Surface::new(
            "Spanning",
            true,
            false,
            vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            &[[0, 1, 2]],
        );
        assert!(spanning.inside(&solid));
        // A sheet lying in a face has no point off the boundary: it only touches.
        let lying = Surface::new(
            "Lying",
            true,
            false,
            vec![[-0.5, -0.5, -1.], [0.5, -0.5, -1.], [0.5, 0.5, -1.], [-0.5, 0.5, -1.]],
            &[[0, 1, 2], [0, 2, 3]],
        );
        assert!(!lying.inside(&solid));
        assert!(exact_overlap(&lying, &solid).is_none());
    }
}