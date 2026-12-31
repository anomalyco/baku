//! camera.project: where objects land in a camera's frame, without rendering.

#[cfg(test)]
pub(crate) mod fixtures;
pub(crate) mod gather;
mod occlusion;
pub(crate) mod surfaces;
pub(crate) mod view;

use crate::native_core_ops::geom::math::{V3, aabb_of, add, length, scale, sub};
use crate::native_core_ops::geom::select::{Hierarchy, expand_members, frames_param};
use crate::native_core_ops::support::{bool_param, i64_param, str_list, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::engine_abi::CommandError;
use gather::{Frame, Hold, Plan, current_frame, marker_cameras};
use occlusion::{OCCLUSION_RESOLUTION, OccRow, OccSummary};
use serde_json::{Value, json};
use view::{Camera, Obj, Projection, measure, r5, rounded, union_bounds, widen};

pub fn register(reg: &mut NativeRegistry) {
    reg.register("camera.project", handle_project);
}

struct Row {
    name: String,
    kind: String,
    proj: Projection,
    /// None when no corner of the object is anywhere.
    distance: Option<f64>,
    source: &'static str,
    /// Objects projected as one unit (include_children).
    included: Option<usize>,
}

impl Row {
    fn in_frame(&self) -> bool {
        self.proj.visible_fraction() > 0.0
    }
}

/// The corners that are somewhere: a coordinate that is not a number places nothing.
pub(super) fn somewhere(corners: Vec<V3>) -> Vec<V3> {
    corners
        .into_iter()
        .filter(|p| p.iter().all(|x| x.is_finite()))
        .collect()
}

fn centre(points: &[V3]) -> Option<V3> {
    (!points.is_empty()).then(|| {
        scale(
            points.iter().fold([0.0; 3], |acc, p| add(acc, *p)),
            1.0 / points.len() as f64,
        )
    })
}

/// How far `point` is from the camera, when both are somewhere.
fn distance(cam: &Camera, point: Option<V3>) -> Option<f64> {
    point
        .map(|point| length(sub(point, cam.location())))
        .filter(|d| d.is_finite())
}

fn project_object(cam: &Camera, obj: &Obj) -> Row {
    let (proj, source) = measure(cam, obj, true);
    Row {
        name: obj.name.clone(),
        kind: obj.kind.clone(),
        proj,
        distance: distance(cam, centre(&somewhere(obj.corners()))),
        source,
        included: None,
    }
}

/// A listed object and its members (include_children) projected as one unit.
fn project_group(cam: &Camera, name: &str, kind: &str, members: &[&Obj], exact: bool) -> Row {
    let parts: Vec<Projection> = members.iter().map(|o| measure(cam, o, true).0).collect();
    let corners = somewhere(members.iter().flat_map(|o| o.corners()).collect());
    let middle = aabb_of(&corners).map(|(lo, hi)| scale(add(lo, hi), 0.5));
    Row {
        name: name.to_string(),
        kind: kind.to_string(),
        proj: Projection::union(cam, &parts),
        distance: distance(cam, middle),
        source: if exact {
            "hierarchy_exact"
        } else {
            "hierarchy_bounds"
        },
        included: Some(members.len()),
    }
}

/// The note on a row whose geometry crosses a perspective camera's near plane.
const NEAR_PLANE_NOTE: &str = "Crosses the near plane: part of it is behind the camera, so bounds and pixels extend past the frame; use visible_fraction and frame_coverage.";

/// Pixel rectangle [x0, y0, x1, y1] with the image's top-left origin.
fn pixels(b: [f64; 4], width: i64, height: i64) -> Value {
    let (w, h) = (width as f64, height as f64);
    rounded([b[0] * w, (1.0 - b[3]) * h, b[2] * w, (1.0 - b[1]) * h])
}

fn row_json(row: &Row, width: i64, height: i64) -> Value {
    let p = &row.proj;
    let mut out = json!({
        "name": row.name,
        "type": row.kind,
        "in_frame": row.in_frame(),
        "visible_fraction": r5(p.visible_fraction()),
        "frame_coverage": r5(p.coverage()),
        "bounds": p.bounds.map(rounded),
        "pixels": p.bounds.map(|b| pixels(b, width, height)),
        "cropped": p.cropped(),
        "distance": row.distance.map(r5),
        "depth": p.depth.map(|(a, b)| rounded([a, b])),
        "behind_camera": p.behind,
        "clipped": p.clipped(),
        "source": row.source,
    });
    if let Some(n) = row.included {
        out["included_count"] = json!(n);
    }
    if p.near_bounds_unbounded() {
        out["note"] = json!(NEAR_PLANE_NOTE);
    }
    out
}

/// Min/max summary of one object's rows over a frame range.
#[derive(Default)]
struct Summary {
    kind: String,
    source: &'static str,
    included: Option<usize>,
    frames_in_frame: u64,
    frames_behind: u64,
    visible: Option<(f64, f64)>,
    coverage: Option<(f64, f64)>,
    distance: Option<(f64, f64)>,
    depth: Option<(f64, f64)>,
    bounds: Option<[f64; 4]>,
    cropped: Vec<&'static str>,
    clipped: Vec<&'static str>,
    near_note: bool,
}

fn union(into: &mut Vec<&'static str>, items: Vec<&'static str>) {
    for item in items {
        if !into.contains(&item) {
            into.push(item);
        }
    }
}

impl Summary {
    fn add(&mut self, row: &Row) {
        let p = &row.proj;
        self.kind = row.kind.clone();
        self.source = row.source;
        self.included = row.included;
        self.frames_in_frame += u64::from(row.in_frame());
        self.frames_behind += u64::from(p.behind);
        let visible = p.visible_fraction();
        widen(&mut self.visible, visible, visible);
        widen(&mut self.coverage, p.coverage(), p.coverage());
        if let Some(distance) = row.distance {
            widen(&mut self.distance, distance, distance);
        }
        if let Some((a, b)) = p.depth {
            widen(&mut self.depth, a, b);
        }
        if let Some(b) = p.bounds {
            union_bounds(&mut self.bounds, b);
        }
        union(&mut self.cropped, p.cropped());
        union(&mut self.clipped, p.clipped());
        self.near_note |= p.near_bounds_unbounded();
    }

    fn json(&self, name: &str, width: i64, height: i64) -> Value {
        let range = |r: Option<(f64, f64)>| {
            r.map(|(a, b)| json!({"min": r5(a), "max": r5(b)}))
                .unwrap_or(Value::Null)
        };
        let mut out = json!({
            "name": name,
            "type": self.kind,
            "in_frame": self.frames_in_frame > 0,
            "frames_in_frame": self.frames_in_frame,
            "frames_behind": self.frames_behind,
            "visible_fraction": range(self.visible),
            "frame_coverage": range(self.coverage),
            "bounds": self.bounds.map(rounded),
            "pixels": self.bounds.map(|b| pixels(b, width, height)),
            "cropped": self.cropped,
            "distance": range(self.distance),
            "depth": self.depth.map(|(a, b)| rounded([a, b])),
            "clipped": self.clipped,
            "source": self.source,
        });
        if let Some(n) = self.included {
            out["included_count"] = json!(n);
        }
        if self.near_note {
            out["note"] = json!(NEAR_PLANE_NOTE);
        }
        out
    }
}

fn handle_project(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let listed = str_list(params, "objects");
    // include_children: one (name, type, members) group per listed object.
    let mut groups: Vec<(String, String, Vec<String>)> = Vec::new();
    let mut wanted = listed.clone();
    if bool_param(params, "include_children", false) {
        let listed = listed.as_ref().filter(|l| !l.is_empty()).ok_or_else(|| {
            validation("include_children needs the objects to project in 'objects'")
        })?;
        let h = Hierarchy::gather(ctx.engine)?;
        for n in listed {
            let kind = h.kind(n).unwrap_or("").to_string();
            groups.push((n.clone(), kind, h.members(n)));
        }
        wanted = Some(expand_members(&h, listed));
    }
    let frames = frames_param(ctx.engine, params)?;
    let exact = bool_param(params, "exact", false);
    let per_frame = bool_param(params, "per_frame", false);
    let camera = params.get("camera").and_then(Value::as_str);
    // Without 'camera' each frame is seen through the camera its marker binds.
    let evaluated = frames
        .clone()
        .unwrap_or_else(|| vec![current_frame(ctx.engine)]);
    let plan = match marker_cameras(ctx.engine, params, &evaluated) {
        Some(switches) => Plan::switching(&switches),
        None => Plan::single(ctx.engine, camera, frames.as_deref()),
    };
    let occlusion = bool_param(params, "occlusion", false)
        .then(|| i64_param(params, "occlusion_resolution").unwrap_or(OCCLUSION_RESOLUTION));
    let mut buffer = [0usize; 2];
    let range = plan.len() > 1;
    let mut occ_summaries: Vec<OccSummary> = Vec::new();
    let mut summaries: Vec<(String, Summary)> = Vec::new();
    let mut objects = Vec::new();
    let mut frame_rows = Vec::new();
    // Consecutive frames through the same camera: (camera, first, last).
    let mut cameras: Vec<(String, i64, i64)> = Vec::new();
    // Each frame is projected and summed up while the scene stands at it; nothing of its
    // objects is held after.
    let g = gather::gather(
        ctx.engine,
        &plan,
        wanted.as_deref(),
        exact,
        Hold::Nothing,
        |engine, frame: &Frame| {
            let (name, cam) = (&frame.camera_name, &frame.camera);
            cam.check_flat(name)?;
            match cameras.last_mut() {
                Some((c, _, last)) if c == name => *last = frame.frame,
                _ => cameras.push((name.clone(), frame.frame, frame.frame)),
            }
            let projected: Vec<Row> = if groups.is_empty() {
                frame
                    .objects
                    .iter()
                    .map(|o| project_object(cam, o))
                    .collect()
            } else {
                groups
                    .iter()
                    .map(|(name, kind, members)| {
                        let objs: Vec<&Obj> = frame
                            .objects
                            .iter()
                            .filter(|o| members.contains(&o.name))
                            .collect();
                        project_group(cam, name, kind, &objs, exact)
                    })
                    .collect()
            };
            let occ_rows = match occlusion {
                Some(long_side) => {
                    buffer = occlusion::buffer_size(frame.aspect, long_side);
                    let targets: Vec<Vec<String>> = if groups.is_empty() {
                        frame.objects.iter().map(|o| vec![o.name.clone()]).collect()
                    } else {
                        groups.iter().map(|(_, _, m)| m.clone()).collect()
                    };
                    occlusion::measure(engine, cam, buffer, &targets)?
                }
                None => Vec::new(),
            };
            let [width, height] = frame.size;
            let mut rows = Vec::new();
            for (i, row) in projected.iter().enumerate() {
                let occ_row = occ_rows.get(i);
                if range {
                    if summaries.len() <= i {
                        summaries.push((row.name.clone(), Summary::default()));
                        occ_summaries.push(OccSummary::default());
                    }
                    summaries[i].1.add(row);
                    if let Some(o) = occ_row {
                        occ_summaries[i].add(frame.frame, o);
                    }
                }
                if per_frame || !range {
                    let mut j = row_json(row, width, height);
                    if occlusion.is_some() {
                        j["occlusion"] = occ_row.map(OccRow::json).unwrap_or(Value::Null);
                    }
                    rows.push(j);
                }
            }
            if per_frame {
                frame_rows
                    .push(json!({"frame": frame.frame, "camera": name, "objects": rows.clone()}));
            }
            if !range {
                objects = rows;
            }
            Ok(())
        },
    )?;
    if range {
        objects = summaries
            .iter()
            .zip(&occ_summaries)
            .map(|((name, s), o)| {
                let mut j = s.json(name, g.width, g.height);
                if occlusion.is_some() {
                    j["occlusion"] = o.json();
                }
                j
            })
            .collect();
    }
    // Without objects: what the camera sees, largest first.
    let shot = listed.is_none().then(|| {
        let candidates = objects.len();
        let visible = in_shot(&mut objects, params);
        for frame in &mut frame_rows {
            if let Some(rows) = frame["objects"].as_array_mut() {
                in_shot(rows, params);
            }
        }
        (candidates, visible)
    });
    let mut out = json!({
        "camera": g.camera,
        "resolution": [g.width, g.height],
        "frame_start": g.frames.first().map(|f| f.frame).unwrap_or(0),
        "frame_end": g.frames.last().map(|f| f.frame).unwrap_or(0),
        "frame_count": g.frames.len(),
        "objects": objects,
    });
    if let Some(first) = g.frames.first() {
        out["camera_info"] = first.camera_info.clone();
    }
    if let Some((candidates, visible)) = shot {
        out["candidates"] = json!(candidates);
        out["visible_count"] = json!(visible);
    }
    if cameras.len() > 1 {
        out["cameras"] = cameras
            .iter()
            .map(|(c, a, b)| json!({"camera": c, "frame_start": a, "frame_end": b}))
            .collect();
    }
    if per_frame {
        out["per_frame"] = Value::Array(frame_rows);
    }
    if occlusion.is_some() {
        out["occlusion_buffer"] = json!(buffer);
    }
    if !exact && out["objects"].as_array().is_some_and(|o| !o.is_empty()) {
        out["hint"] = json!(
            "Bounding-box corners: exact=true projects the evaluated mesh vertices for tight bounds (as camera.fit exact=true measures)."
        );
    }
    Ok(out)
}

/// Keep the rows in frame (at any evaluated frame) that cover at least min_coverage of it,
/// largest coverage first (ties: nearest), at most limit; returns how many were in frame.
/// Range rows compare their largest coverage and smallest distance.
fn in_shot(rows: &mut Vec<Value>, params: &Value) -> usize {
    let value = |row: &Value, key: &str, end: &str| {
        let v = &row[key];
        v.as_f64().or_else(|| v[end].as_f64()).unwrap_or(0.0)
    };
    let min_coverage = params
        .get("min_coverage")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    rows.retain(|r| r["in_frame"] == true && value(r, "frame_coverage", "max") >= min_coverage);
    rows.sort_by(|a, b| {
        value(b, "frame_coverage", "max")
            .total_cmp(&value(a, "frame_coverage", "max"))
            .then_with(|| value(a, "distance", "min").total_cmp(&value(b, "distance", "min")))
    });
    let visible = rows.len();
    if let Some(limit) = i64_param(params, "limit") {
        rows.truncate(usize::try_from(limit).unwrap_or(0));
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::{author, capture};
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;

    /// The scene camera at (0, 0, 10) looking down -Z at the 2 m factory cube.
    fn overhead() -> Harness {
        let mut h = Harness::factory();
        author::set_transform(
            &mut h.engine,
            "Camera",
            Some([0.0, 0.0, 10.0]),
            Some([0.0; 3]),
            None,
        )
        .unwrap();
        h
    }

    fn set_camera_data(h: &mut Harness, values: &[(&str, Value)]) {
        let object = author::object_handle(&h.engine, "Camera").unwrap();
        let data = h.engine.ptr(object, "data").unwrap().unwrap();
        for (path, value) in values {
            h.engine.set_json(data, path, value.clone()).unwrap();
        }
    }

    fn floats(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("not an array: {value}"))
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    }

    fn close(actual: &Value, expected: &[f64], tolerance: f64) {
        let actual = floats(actual);
        assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= tolerance, "{actual:?} vs {expected:?}");
        }
    }

    #[test]
    fn factory_cube_is_in_the_frame() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("camera.project", json!({"objects": ["Cube"]}));
        assert_eq!(out["camera"], "Camera");
        assert_eq!(out["resolution"], json!([1920, 1080]));
        assert_eq!(out["frame_count"], 1);
        assert_eq!(out["frame_start"], out["frame_end"]);
        assert_eq!(out["camera_info"]["type"], "PERSP");
        assert_eq!(out["camera_info"]["lens"], 50.0);
        assert_eq!(out["camera_info"]["sensor_fit"], "AUTO");
        assert_eq!(out["camera_info"]["sensor_width"], 36.0);
        assert!(out["hint"].as_str().unwrap().contains("exact=true"));
        assert!(out.get("candidates").is_none() && out.get("occlusion_buffer").is_none());
        let row = &out["objects"][0];
        assert_eq!(row["name"], "Cube");
        assert_eq!(row["type"], "MESH");
        assert_eq!(row["in_frame"], true);
        assert_eq!(row["behind_camera"], false);
        assert_eq!(row["visible_fraction"], 1.0);
        assert_eq!(row["source"], "bounds");
        assert_eq!(row["cropped"], json!([]));
        assert_eq!(row["clipped"], json!([]));
        assert!(row.get("note").is_none() && row.get("occlusion").is_none());
        let b = floats(&row["bounds"]);
        assert!(
            b[0] > 0.0 && b[1] > 0.0 && b[2] < 1.0 && b[3] < 1.0,
            "{b:?}"
        );
        assert!(
            b[0] < 0.4 && b[2] > 0.6 && b[1] < 0.4 && b[3] > 0.6,
            "{b:?}"
        );
        let coverage = row["frame_coverage"].as_f64().unwrap();
        assert!((coverage - (b[2] - b[0]) * (b[3] - b[1])).abs() < 1e-4);
        let cam = capture::camera(&h.engine, None).unwrap();
        let distance = length(cam.location());
        assert!((row["distance"].as_f64().unwrap() - distance).abs() < 1e-4);
        let depth = floats(&row["depth"]);
        assert!(depth[0] < distance && depth[1] > distance && depth[0] > distance - 1.8);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn a_cube_on_the_axis_lands_where_the_view_plane_says() {
        let mut h = overhead();
        // 36 mm sensor at 50 mm: the frame is 0.72 wide and 0.405 high at depth 1; the cube's
        // near face (1 m half size at depth 9) spans the widest view ratios.
        let (du, dv) = (1.0 / 9.0 / 0.72, 1.0 / 9.0 / 0.405);
        let bounds = [0.5 - du, 0.5 - dv, 0.5 + du, 0.5 + dv];
        for exact in [false, true] {
            let out = h.ok(
                "camera.project",
                json!({"objects": ["Cube"], "exact": exact}),
            );
            let row = &out["objects"][0];
            close(&row["bounds"], &bounds, 1e-5);
            close(
                &row["pixels"],
                &[
                    bounds[0] * 1920.0,
                    (1.0 - bounds[3]) * 1080.0,
                    bounds[2] * 1920.0,
                    (1.0 - bounds[1]) * 1080.0,
                ],
                1e-2,
            );
            close(&row["depth"], &[9.0, 11.0], 1e-5);
            assert!((row["distance"].as_f64().unwrap() - 10.0).abs() < 1e-5);
            assert!((row["frame_coverage"].as_f64().unwrap() - 4.0 * du * dv).abs() < 1e-5);
            assert_eq!(row["visible_fraction"], 1.0);
            assert_eq!(row["source"], if exact { "mesh" } else { "bounds" });
            assert_eq!(out.get("hint").is_some(), !exact);
        }
        // A longer lens crops the cube at the top and bottom.
        set_camera_data(&mut h, &[("lens", json!(150.0))]);
        let out = h.ok("camera.project", json!({"objects": ["Cube"]}));
        let row = &out["objects"][0];
        close(
            &row["bounds"],
            &[
                0.5 - 3.0 * du,
                0.5 - 3.0 * dv,
                0.5 + 3.0 * du,
                0.5 + 3.0 * dv,
            ],
            1e-5,
        );
        assert_eq!(row["cropped"], json!(["bottom", "top"]));
        assert!((row["visible_fraction"].as_f64().unwrap() - 1.0 / (6.0 * dv)).abs() < 1e-5);
        assert!((row["frame_coverage"].as_f64().unwrap() - 6.0 * du).abs() < 1e-5);
    }

    #[test]
    fn an_orthographic_camera_projects_in_scene_units() {
        let mut h = overhead();
        set_camera_data(
            &mut h,
            &[("type", json!("ORTHO")), ("ortho_scale", json!(8.0))],
        );
        for exact in [false, true] {
            let out = h.ok(
                "camera.project",
                json!({"objects": ["Cube"], "exact": exact}),
            );
            assert_eq!(out["camera_info"]["type"], "ORTHO");
            assert_eq!(out["camera_info"]["ortho_scale"], 8.0);
            assert!(out["camera_info"].get("lens").is_none());
            let row = &out["objects"][0];
            close(
                &row["bounds"],
                &[0.375, 0.5 - 1.0 / 4.5, 0.625, 0.5 + 1.0 / 4.5],
                1e-5,
            );
            assert!((row["frame_coverage"].as_f64().unwrap() - 0.25 * 2.0 / 4.5).abs() < 1e-5);
            close(&row["depth"], &[9.0, 11.0], 1e-5);
        }
    }

    #[test]
    fn an_object_behind_the_camera_is_not_in_frame() {
        let mut h = overhead();
        author::set_location(&mut h.engine, "Cube", [0.0, 0.0, 20.0]).unwrap();
        for exact in [false, true] {
            let out = h.ok(
                "camera.project",
                json!({"objects": ["Cube"], "exact": exact}),
            );
            let row = &out["objects"][0];
            assert_eq!(row["in_frame"], false);
            assert_eq!(row["behind_camera"], true);
            assert_eq!(row["bounds"], Value::Null);
            assert_eq!(row["pixels"], Value::Null);
            assert_eq!(row["depth"], Value::Null);
            assert_eq!(row["visible_fraction"], 0.0);
            assert_eq!(row["frame_coverage"], 0.0);
            assert_eq!(row["cropped"], json!([]));
            assert!((row["distance"].as_f64().unwrap() - 10.0).abs() < 1e-5);
        }
        // Without objects it is tested but not listed.
        let out = h.ok("camera.project", json!({}));
        assert_eq!(out["candidates"], 1);
        assert_eq!(out["visible_count"], 0);
        assert_eq!(out["objects"], json!([]));
        assert!(out.get("hint").is_none());
    }

    #[test]
    fn an_object_crossing_the_near_plane_keeps_finite_bounds() {
        let mut h = overhead();
        // The camera sits in the middle of the cube: its far half is behind the camera.
        author::set_location(&mut h.engine, "Cube", [0.3, 0.0, 10.0]).unwrap();
        for exact in [false, true] {
            let out = h.ok(
                "camera.project",
                json!({"objects": ["Cube"], "exact": exact}),
            );
            let row = &out["objects"][0];
            assert_eq!(row["note"], NEAR_PLANE_NOTE);
            assert_eq!(row["clipped"], json!(["near"]));
            assert_eq!(row["behind_camera"], false);
            assert_eq!(row["in_frame"], true);
            let b = floats(&row["bounds"]);
            assert!(b.iter().all(|x| x.is_finite()), "{b:?}");
            // The near-plane cut (0.1 m ahead) spans the cube's sides: far past the frame.
            assert!(
                b[0] < -5.0 && b[2] > 5.0 && b[1] < -5.0 && b[3] > 5.0,
                "{b:?}"
            );
            assert!((b[0] + 0.7 / 0.1 / 0.72 - 0.5).abs() < 1e-3, "{b:?}");
            close(&row["depth"], &[0.1, 1.0], 1e-5);
            let visible = row["visible_fraction"].as_f64().unwrap();
            assert!(visible > 0.0 && visible < 0.2, "{visible}");
            assert_eq!(row["frame_coverage"], 1.0);
        }
    }

    #[test]
    fn exact_projects_the_evaluated_vertices() {
        let mut h = Harness::factory();
        let ball = author::create_mesh_object(
            &mut h.engine,
            "Ball",
            &author::uv_sphere(1.2, 24, 12),
            Some([1.0, -2.0, 0.5]),
        )
        .unwrap();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([-1.5, 1.0, 0.0]),
            Some([0.6, 0.4, 0.3]),
            Some([1.0, 0.5, 1.5]),
        )
        .unwrap();
        let cam = capture::camera(&h.engine, None).unwrap();
        let names = json!(["Cube", ball]);
        let boxes = h.ok("camera.project", json!({"objects": names}));
        let exact = h.ok("camera.project", json!({"objects": names, "exact": true}));
        for (i, name) in ["Cube", ball.as_str()].into_iter().enumerate() {
            let (loose, tight) = (&boxes["objects"][i], &exact["objects"][i]);
            assert_eq!(
                (&loose["source"], &tight["source"]),
                (&json!("bounds"), &json!("mesh"))
            );
            // Every vertex of the evaluated mesh projected one by one.
            let surface = capture::surface(&h.engine, name).unwrap();
            let mut brute = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            let mut depth = (f64::INFINITY, f64::NEG_INFINITY);
            for p in &surface.positions {
                let [u, v, d] = cam.project(*p).unwrap();
                brute = [
                    brute[0].min(u),
                    brute[1].min(v),
                    brute[2].max(u),
                    brute[3].max(v),
                ];
                depth = (depth.0.min(d), depth.1.max(d));
            }
            close(&tight["bounds"], &brute, 1e-5);
            close(&tight["depth"], &[depth.0, depth.1], 1e-5);
            let (l, t) = (floats(&loose["bounds"]), floats(&tight["bounds"]));
            assert!(
                t[0] >= l[0] - 1e-5
                    && t[1] >= l[1] - 1e-5
                    && t[2] <= l[2] + 1e-5
                    && t[3] <= l[3] + 1e-5,
                "{name}: {t:?} outside {l:?}"
            );
            let tighter = (l[2] - l[0]) - (t[2] - t[0]);
            if name == "Cube" {
                // A box's corners are its vertices.
                assert!(tighter.abs() < 1e-5, "{tighter}");
            } else {
                assert!(tighter > 0.01, "{tighter}");
            }
            assert_eq!(loose["distance"], tight["distance"]);
        }
    }

    #[test]
    fn occlusion_counts_what_hides_an_object() {
        let mut h = overhead();
        let wall = author::create_mesh_object(
            &mut h.engine,
            "Wall",
            &author::cube(2.0),
            Some([0.0, 0.0, 4.0]),
        )
        .unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube", wall], "occlusion": true}),
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert_eq!(out["occlusion_buffer"], json!([512, 288]));
        let (cube, front) = (
            &out["objects"][0]["occlusion"],
            &out["objects"][1]["occlusion"],
        );
        assert_eq!(cube["unoccluded_fraction"], 0.0);
        assert_eq!(
            cube["occluders"],
            json!([{"name": "Wall", "fraction": 1.0}])
        );
        // The cube's near face spans 2/9 of the 0.72 wide plane: 158 of 512 pixels a side.
        let pixels = cube["pixels"].as_f64().unwrap();
        assert!((pixels - 158.0 * 158.0).abs() < 2.0 * 158.0, "{pixels}");
        assert_eq!(front["unoccluded_fraction"], 1.0);
        assert_eq!(front["occluders"], json!([]));
        assert!(cube.get("parts").is_none());

        // Half the cube shows beside the wall.
        author::set_location(&mut h.engine, &wall, [2.0, 0.0, 4.0]).unwrap();
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "occlusion": true, "occlusion_resolution": 256}),
        );
        assert_eq!(out["occlusion_buffer"], json!([256, 144]));
        let cube = &out["objects"][0]["occlusion"];
        let visible = cube["unoccluded_fraction"].as_f64().unwrap();
        assert!((visible - 0.5).abs() < 0.03, "{visible}");
        assert_eq!(cube["occluders"][0]["name"], "Wall");
        assert!((cube["occluders"][0]["fraction"].as_f64().unwrap() + visible - 1.0).abs() < 1e-5);

        // Moved aside, hidden from renders or from the camera, it hides nothing.
        author::set_location(&mut h.engine, &wall, [30.0, 0.0, 4.0]).unwrap();
        let aside = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "occlusion": true}),
        );
        assert_eq!(aside["objects"][0]["occlusion"]["unoccluded_fraction"], 1.0);
        assert_eq!(aside["objects"][0]["occlusion"]["occluders"], json!([]));
        author::set_location(&mut h.engine, &wall, [0.0, 0.0, 4.0]).unwrap();
        let handle = author::object_handle(&h.engine, &wall).unwrap();
        h.engine
            .set_json(handle, "hide_render", json!(true))
            .unwrap();
        let hidden = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "occlusion": true}),
        );
        assert_eq!(
            hidden["objects"][0]["occlusion"]["unoccluded_fraction"],
            1.0
        );
        let listing = h.ok("camera.project", json!({"occlusion": true}));
        assert_eq!(listing["candidates"], 1);
        assert_eq!(listing["objects"][0]["name"], "Cube");

        // Behind the camera nothing is in the buffer.
        author::set_location(&mut h.engine, "Cube", [0.0, 0.0, 30.0]).unwrap();
        let behind = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "occlusion": true}),
        );
        let row = &behind["objects"][0]["occlusion"];
        assert_eq!(row["unoccluded_fraction"], Value::Null);
        assert_eq!(row["pixels"], 0);
    }

    #[test]
    fn children_are_projected_with_their_parent() {
        let mut h = overhead();
        let child = author::create_mesh_object(
            &mut h.engine,
            "Child",
            &author::cube(0.5),
            Some([2.0, 0.0, 0.0]),
        )
        .unwrap();
        let (child_handle, parent) = (
            author::object_handle(&h.engine, &child).unwrap(),
            author::object_handle(&h.engine, "Cube").unwrap(),
        );
        h.engine
            .set_ptr(child_handle, "parent", Some(parent))
            .unwrap();
        let wall = author::create_mesh_object(
            &mut h.engine,
            "Wall",
            &author::cube(0.55),
            Some([1.4, 0.0, 3.0]),
        )
        .unwrap();
        let alone = h.ok("camera.project", json!({"objects": ["Cube"]}));
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "include_children": true, "occlusion": true}),
        );
        let (single, row) = (&alone["objects"][0], &out["objects"][0]);
        assert_eq!(row["name"], "Cube");
        assert_eq!(row["included_count"], 2);
        assert_eq!(row["source"], "hierarchy_bounds");
        let (a, b) = (floats(&single["bounds"]), floats(&row["bounds"]));
        assert!(
            (a[0] - b[0]).abs() < 1e-9 && b[2] > a[2] + 0.05,
            "{a:?} {b:?}"
        );
        // The wall covers the child and nothing of the parent.
        let occlusion = &row["occlusion"];
        let visible = occlusion["unoccluded_fraction"].as_f64().unwrap();
        assert!(visible > 0.7 && visible < 0.9, "{visible}");
        assert_eq!(occlusion["occluders"][0]["name"], wall.as_str());
        assert_eq!(occlusion["parts"].as_array().unwrap().len(), 1);
        assert_eq!(occlusion["parts"][0]["name"], child.as_str());
        assert_eq!(occlusion["parts"][0]["unoccluded_fraction"], 0.0);
        let exact = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "include_children": true, "exact": true}),
        );
        assert_eq!(exact["objects"][0]["source"], "hierarchy_exact");
        close(&exact["objects"][0]["bounds"], &b, 1e-5);

        let err = h.err("camera.project", json!({"include_children": true}));
        assert_eq!(err.code, ErrorCode::ValidationError);
    }

    #[test]
    fn a_range_summarises_each_object_and_puts_the_scene_back() {
        let mut h = overhead();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [8.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "frame_start": 1, "frame_end": 11, "frame_step": 5, "per_frame": true}),
        );
        assert_eq!(
            (&out["frame_start"], &out["frame_end"], &out["frame_count"]),
            (&json!(1), &json!(11), &json!(3))
        );
        assert!(out.get("cameras").is_none());
        let row = &out["objects"][0];
        assert_eq!(row["in_frame"], true);
        assert_eq!(row["frames_in_frame"], 2);
        assert_eq!(row["frames_behind"], 0);
        assert!(row.get("behind_camera").is_none());
        assert_eq!(row["visible_fraction"], json!({"min": 0.0, "max": 1.0}));
        assert_eq!(row["distance"]["min"], 10.0);
        assert!((row["distance"]["max"].as_f64().unwrap() - 164f64.sqrt()).abs() < 1e-4);
        let frames = out["per_frame"].as_array().unwrap();
        assert_eq!(frames.len(), 3);
        let at = |i: usize| floats(&frames[i]["objects"][0]["bounds"]);
        assert_eq!(frames[1]["frame"], 6);
        assert_eq!(frames[2]["camera"], "Camera");
        assert!(at(0)[0] < at(1)[0] && at(1)[0] < at(2)[0]);
        assert_eq!(frames[2]["objects"][0]["in_frame"], false);
        // The summary's bounds are the union over the frames.
        let union = floats(&row["bounds"]);
        assert!((union[0] - at(0)[0]).abs() < 1e-9 && (union[2] - at(2)[2]).abs() < 1e-9);
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // One frame of the range reads like the current frame at that time.
        let single = h.ok("camera.project", json!({"objects": ["Cube"], "frame": 6}));
        assert_eq!(single["frame_start"], 6);
        close(&single["objects"][0]["bounds"], &at(1), 1e-9);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn without_objects_the_shot_lists_what_renders() {
        let mut h = overhead();
        let small = author::create_mesh_object(
            &mut h.engine,
            "Small",
            &author::cube(0.2),
            Some([2.5, 0.0, 0.0]),
        )
        .unwrap();
        let out = h.ok("camera.project", json!({}));
        assert_eq!(out["candidates"], 2);
        assert_eq!(out["visible_count"], 2);
        let names: Vec<&str> = out["objects"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["Cube", small.as_str()]);
        let out = h.ok(
            "camera.project",
            json!({"min_coverage": 0.05, "exact": true}),
        );
        assert_eq!(
            (&out["candidates"], &out["visible_count"]),
            (&json!(2), &json!(1))
        );
        let out = h.ok("camera.project", json!({"limit": 1}));
        assert_eq!(out["visible_count"], 2);
        assert_eq!(out["objects"].as_array().unwrap().len(), 1);
        let handle = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .set_json(handle, "hide_render", json!(true))
            .unwrap();
        let out = h.ok("camera.project", json!({}));
        assert_eq!(out["candidates"], 1);
        assert_eq!(out["objects"][0]["name"], small.as_str());
        // A hidden object is still projected when named.
        let out = h.ok("camera.project", json!({"objects": ["Cube"]}));
        assert_eq!(out["objects"][0]["in_frame"], true);
    }

    #[test]
    fn another_camera_and_objects_without_bounds() {
        let mut h = overhead();
        let data = h.engine.create(Kind::Camera, "Side").unwrap();
        let side = h.engine.create_object("Side", Some(data)).unwrap();
        h.engine
            .set_json(side, "location", json!([0.0, -8.0, 0.0]))
            .unwrap();
        h.engine
            .set_json(
                side,
                "rotation_euler",
                json!([std::f64::consts::FRAC_PI_2, 0.0, 0.0]),
            )
            .unwrap();
        let out = h.ok(
            "camera.project",
            json!({"camera": "Side", "objects": ["Cube", "Light", "Camera"]}),
        );
        assert_eq!(out["camera"], "Side");
        let rows = out["objects"].as_array().unwrap();
        close(&rows[0]["depth"], &[7.0, 9.0], 1e-5);
        assert_eq!(rows[1]["source"], "origin");
        assert_eq!(rows[1]["type"], "LIGHT");
        assert_eq!(rows[2]["type"], "CAMERA");
        // The scene camera is 10 m above the cube: top centre, past the frame.
        let b = floats(&rows[2]["bounds"]);
        assert!(
            (b[0] - 0.5).abs() < 1e-5 && b[0] == b[2] && b[1] == b[3] && b[1] > 1.0,
            "{b:?}"
        );
        assert_eq!(rows[2]["in_frame"], false);
    }

    #[test]
    fn unknown_names_are_refused() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let err = h.err(
            "camera.project",
            json!({"camera": "Nope", "objects": ["Cube"]}),
        );
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "Camera 'Nope' not found");
        let err = h.err(
            "camera.project",
            json!({"objects": ["Cube", "Nope", "Gone"]}),
        );
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "Object(s) not found: Nope, Gone");
        assert_eq!(
            err.details.as_ref().unwrap()["missing"],
            json!(["Nope", "Gone"])
        );
        let err = h.err("camera.project", json!({"camera": "Cube"}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        let err = h.err("camera.project", json!({"frame": 2, "frame_start": 1}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        let err = h.err("camera.project", json!({"frame_start": 9, "frame_end": 3}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        let err = h.err("camera.project", json!({"occlusion_resolution": 8}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        set_camera_data(&mut h, &[("type", json!("PANO"))]);
        let err = h.err("camera.project", json!({"objects": ["Cube"]}));
        assert_eq!(err.code, ErrorCode::InvalidState);
        let err = Harness::empty().err("camera.project", json!({}));
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "Scene has no active camera");
    }

    #[test]
    fn a_volume_only_material_does_not_occlude() {
        let mut h = overhead();
        let haze = author::create_mesh_object(
            &mut h.engine,
            "Haze",
            &author::cube(2.0),
            Some([0.0, 0.0, 4.0]),
        )
        .unwrap();
        let material = h.engine.create(Kind::Material, "Fog").unwrap();
        h.engine.enable_nodes(material).unwrap();
        let mesh = author::mesh_handle(&h.engine, &haze).unwrap();
        h.engine.append_material(mesh, material).unwrap();
        let hidden = |h: &mut Harness| {
            let out = h.ok(
                "camera.project",
                json!({"objects": ["Cube"], "occlusion": true}),
            );
            out["objects"][0]["occlusion"]["unoccluded_fraction"].clone()
        };
        // A surface shader occludes.
        assert_eq!(hidden(&mut h), 0.0);

        fixtures::volume_only_material(&mut h.engine, material);
        assert_eq!(hidden(&mut h), 1.0);
        // The haze itself has no surface to see.
        let out = h.ok(
            "camera.project",
            json!({"objects": [haze], "occlusion": true}),
        );
        assert_eq!(out["objects"][0]["occlusion"]["pixels"], 0);
    }

    #[test]
    fn the_marker_rule_reads_fields_the_file_has() {
        let h = Harness::factory();
        let dna = h.engine.document().dna();
        let marker = dna.find("TimeMarker").unwrap();
        for field in ["frame", "name", "camera"] {
            assert!(dna.field(marker, field).is_some(), "TimeMarker.{field}");
        }
        let scene = h.engine.value(h.engine.active_scene().unwrap()).unwrap();
        assert!(scene.field("markers").is_some());
        assert!(scene.field("r.framelen").is_some());
        // Without markers every frame is seen through the scene camera.
        assert_eq!(marker_cameras(&h.engine, &json!({}), &[1, 5, 9]), None);
        assert_eq!(
            marker_cameras(&h.engine, &json!({"camera": "Camera"}), &[1]),
            None
        );
    }

    fn side_camera(h: &mut Harness) {
        let data = h.engine.create(Kind::Camera, "Side").unwrap();
        let side = h.engine.create_object("Side", Some(data)).unwrap();
        h.engine
            .set_json(side, "location", json!([0.0, -8.0, 0.0]))
            .unwrap();
        h.engine
            .set_json(
                side,
                "rotation_euler",
                json!([std::f64::consts::FRAC_PI_2, 0.0, 0.0]),
            )
            .unwrap();
    }

    #[test]
    fn markers_switch_the_camera_over_a_range() {
        let mut h = overhead();
        side_camera(&mut h);
        h.engine = fixtures::with_markers(
            &h.engine,
            &[
                (5, "B", Some("Side")),
                (1, "A", Some("Camera")),
                (3, "Loose", None),
                (5, "Late", Some("Camera")),
            ],
        );
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "frame_start": 1, "frame_end": 8, "per_frame": true}),
        );
        assert_eq!(out["camera"], "Camera");
        assert_eq!(
            out["cameras"],
            json!([
                {"camera": "Camera", "frame_start": 1, "frame_end": 4},
                {"camera": "Side", "frame_start": 5, "frame_end": 8},
            ])
        );
        let frames = out["per_frame"].as_array().unwrap();
        assert_eq!(frames.len(), 8);
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame["frame"], i + 1);
            assert_eq!(frame["camera"], if i < 4 { "Camera" } else { "Side" });
        }
        close(&frames[3]["objects"][0]["depth"], &[9.0, 11.0], 1e-5);
        close(&frames[4]["objects"][0]["depth"], &[7.0, 9.0], 1e-5);
        close(&out["objects"][0]["depth"], &[7.0, 11.0], 1e-5);
        assert_eq!(out["camera_info"]["matrix_world"][2][3], 10.0);

        // One frame is seen through its marker's camera, unless a camera is named.
        let out = h.ok("camera.project", json!({"objects": ["Cube"], "frame": 6}));
        assert_eq!(out["camera"], "Side");
        assert!(out.get("cameras").is_none());
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "frame": 6, "camera": "Camera"}),
        );
        assert_eq!(out["camera"], "Camera");
        // Before the first marker its camera is used; occlusion follows the switch too.
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "frame_start": 0, "frame_end": 5, "frame_step": 5, "occlusion": true}),
        );
        assert_eq!(out["cameras"][1]["camera"], "Side");
        assert_eq!(
            out["objects"][0]["occlusion"]["unoccluded_fraction"],
            json!({"min": 1.0, "max": 1.0})
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A camera hidden from renders takes no part.
        let side = author::object_handle(&h.engine, "Side").unwrap();
        h.engine.set_json(side, "hide_render", json!(true)).unwrap();
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "frame_start": 1, "frame_end": 8}),
        );
        assert_eq!(out["camera"], "Camera");
        assert!(out.get("cameras").is_none());
    }

    #[test]
    fn a_collection_instance_occludes_by_its_members_materials() {
        let mut h = overhead();
        let kit = h.engine.create(Kind::Collection, "Kit").unwrap();
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        let fog = h.engine.create(Kind::Material, "Fog").unwrap();
        h.engine.enable_nodes(fog).unwrap();
        fixtures::volume_only_material(&mut h.engine, fog);
        for (name, half, height, material) in
            [("Haze", 2.0, 4.0, Some(fog)), ("Slab", 0.3, 6.0, None)]
        {
            let name = author::create_mesh_object(
                &mut h.engine,
                name,
                &author::cube(half),
                Some([0.0, 0.0, height]),
            )
            .unwrap();
            if let Some(material) = material {
                let mesh = author::mesh_handle(&h.engine, &name).unwrap();
                h.engine.append_material(mesh, material).unwrap();
            }
            let object = author::object_handle(&h.engine, &name).unwrap();
            h.engine.link_object(kit, object).unwrap();
            h.engine.unlink_object(root, object).unwrap();
        }
        let instancer = h.engine.create_object("Inst", None).unwrap();
        h.engine
            .set_ptr(instancer, "instance_collection", Some(kit))
            .unwrap();
        // Instancing a collection is a flag the engine does not write.
        h.engine = fixtures::with_object_int(&h.engine, "Inst", "transflag", 1 << 8);
        let names: Vec<String> = capture::surfaces(&h.engine)
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(names, ["Cube", "Inst"]);

        // The slab hides the middle of the cube; the haze around it hides nothing.
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "occlusion": true}),
        );
        let row = &out["objects"][0]["occlusion"];
        let visible = row["unoccluded_fraction"].as_f64().unwrap();
        // Its near face is 3.7 m from the camera, the cube's 9 m.
        let expected = 1.0 - (0.3 / 3.7 * 9.0f64).powi(2);
        assert!((visible - expected).abs() < 0.03, "{visible} vs {expected}");
        assert_eq!(row["occluders"][0]["name"], "Inst");
        // The instancer shows only its slab.
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Inst"], "occlusion": true}),
        );
        let pixels = out["objects"][0]["occlusion"]["pixels"].as_f64().unwrap();
        let side = 0.6 / 3.7 / 0.72 * 512.0;
        assert!((pixels - side * side).abs() < 4.0 * side, "{pixels}");
    }

    #[test]
    fn faceless_meshes_stay_exact_among_many_objects() {
        let mut h = overhead();
        let corners: [[f32; 3]; 6] = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.25],
            [0.0, 0.0, -0.25],
        ];
        let points = author::create_mesh_object(
            &mut h.engine,
            "Points",
            &author::from_polygons(&corners, &[]),
            Some([0.5, 0.25, 1.0]),
        )
        .unwrap();
        author::set_transform(&mut h.engine, &points, None, Some([0.4, 0.5, 0.6]), None).unwrap();
        let mut names = vec![json!(points)];
        let few = h.ok("camera.project", json!({"objects": names, "exact": true}));
        assert_eq!(few["objects"][0]["source"], "mesh");
        let loose = h.ok("camera.project", json!({"objects": names}));
        assert_eq!(loose["objects"][0]["source"], "bounds");
        assert_ne!(loose["objects"][0]["bounds"], few["objects"][0]["bounds"]);
        for i in 0..9 {
            let name = author::create_mesh_object(
                &mut h.engine,
                &format!("Filler{i}"),
                &author::cube(0.1),
                Some([f64::from(i) * 0.3 - 1.2, 2.0, 0.0]),
            )
            .unwrap();
            names.push(json!(name));
        }
        let many = h.ok("camera.project", json!({"objects": names, "exact": true}));
        assert_eq!(many["objects"][0]["source"], "mesh");
        assert_eq!(many["objects"][0]["bounds"], few["objects"][0]["bounds"]);
        assert_eq!(many["objects"][9]["source"], "mesh");
        let fit = |h: &mut Harness, names: &[Value]| {
            h.ok(
                "camera.fit",
                json!({"objects": names, "exact": true, "fill": 0.5}),
            )["after"]
                .clone()
        };
        let alone = fit(&mut h, &names[..1]);
        for i in 0..9 {
            author::set_location(&mut h.engine, &format!("Filler{i}"), [0.5, 0.25, 1.0]).unwrap();
        }
        assert_eq!(fit(&mut h, &names), alone);
    }

    #[test]
    fn a_disabled_object_is_projected_as_evaluated() {
        let mut h = overhead();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let params = json!({"objects": ["Cube"], "exact": true, "occlusion": true});
        let shown = h.ok("camera.project", params.clone());
        let boxed = h.ok("camera.project", json!({"objects": ["Cube"]}));
        let (tight, loose) = (
            floats(&shown["objects"][0]["bounds"]),
            floats(&boxed["objects"][0]["bounds"]),
        );
        assert!(
            tight[2] - tight[0] < 0.95 * (loose[2] - loose[0]),
            "{tight:?}"
        );
        // Hidden from viewports and renders the engine keeps its base mesh; a request that
        // names it still measures the subdivided one, and the scene stays as it is.
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let before = h.engine.exact_save().to_vec();
        let hidden = h.ok("camera.project", params);
        assert_eq!(
            hidden["objects"][0]["bounds"],
            shown["objects"][0]["bounds"]
        );
        assert_eq!(hidden["objects"][0]["depth"], shown["objects"][0]["depth"]);
        assert_eq!(
            hidden["objects"][0]["occlusion"]["pixels"],
            shown["objects"][0]["occlusion"]["pixels"]
        );
        let fit = h.ok("camera.fit", json!({"objects": ["Cube"], "exact": true}));
        assert_eq!(fit["before"]["bounds"], shown["objects"][0]["bounds"]);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn requests_past_admission_stay_in_bounds() {
        assert_eq!(occlusion::buffer_size(16.0 / 9.0, 8192), [8192, 4608]);
        assert_eq!(
            occlusion::buffer_size(16.0 / 9.0, i64::MAX)[0],
            i64::MAX as usize
        );
        assert_eq!(occlusion::buffer_size(16.0 / 9.0, i64::MIN), [16, 9]);
        assert_eq!(occlusion::buffer_size(1e-12, 512), [1, 512]);
        assert_eq!(occlusion::buffer_size(1e12, 512), [512, 1]);
        assert_eq!(occlusion::buffer_size(0.5, 512), [256, 512]);

        let mut h = overhead();
        let run = |h: &mut Harness, params: Value| {
            h.reg.run(
                "camera.project",
                &params,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
        };
        for (limit, rows) in [
            (json!(-3), 0),
            (json!(0), 0),
            (json!(1.0), 1),
            (json!(9e18), 1),
        ] {
            let out = run(&mut h, json!({"limit": limit})).unwrap();
            assert_eq!(out["objects"].as_array().unwrap().len(), rows, "{limit}");
            assert_eq!(out["visible_count"], 1);
        }
        let out = run(
            &mut h,
            json!({"objects": ["Cube"], "occlusion": true, "occlusion_resolution": 3}),
        )
        .unwrap();
        assert_eq!(out["occlusion_buffer"], json!([16, 9]));
        let out = run(
            &mut h,
            json!({"objects": ["Cube"], "occlusion": true, "occlusion_resolution": 64.0}),
        )
        .unwrap();
        assert_eq!(out["occlusion_buffer"], json!([64, 36]));

        // A camera scaled to nothing has no view to project through.
        author::set_transform(&mut h.engine, "Camera", None, None, Some([1.0, 0.0, 1.0])).unwrap();
        let err = run(&mut h, json!({"objects": ["Cube"]})).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(err.message.contains("singular"), "{}", err.message);
        let err = h.err("camera.fit", json!({"objects": ["Cube"]}));
        assert_eq!(err.code, ErrorCode::InvalidState);
    }

    /// A camera at (0, 0, 10) looking down at the cube, outside the scene's collections: the
    /// engine does not evaluate it, so its optics are the file's as they stand.
    fn stray_camera(h: &mut Harness) {
        let data = h.engine.create(Kind::Camera, "Stray").unwrap();
        let object = h.engine.create_object("Stray", Some(data)).unwrap();
        h.engine
            .set_json(object, "location", json!([0.0, 0.0, 10.0]))
            .unwrap();
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        h.engine.unlink_object(root, object).unwrap();
    }

    #[test]
    fn a_camera_with_optics_no_property_takes_is_refused() {
        let mut h = Harness::factory();
        stray_camera(&mut h);
        let through = json!({"camera": "Stray", "objects": ["Cube"]});
        let out = h.ok("camera.project", through.clone());
        close(&out["objects"][0]["depth"], &[9.0, 11.0], 1e-5);
        assert_eq!(out["camera_info"]["lens"], 50.0);
        let fit = |params: Value| {
            let mut params = params;
            params["camera"] = json!("Stray");
            params["objects"] = json!(["Cube"]);
            params
        };
        let points: Vec<Value> = (0..8)
            .map(|i| {
                let p = [f64::from(i % 2), f64::from(i / 2 % 2), f64::from(i / 4)];
                json!({"world": p, "pixel": [400.0 + 300.0 * p[0] + 40.0 * p[2], 300.0 + 250.0 * p[1] - 30.0 * p[2]]})
            })
            .collect();
        let valid = h.engine.exact_save().to_vec();
        for optics in [
            vec![("lens", 0.0f32)],
            vec![("lens", -50.0)],
            vec![("lens", f32::NAN)],
            vec![("clipsta", 0.0)],
            vec![("clipsta", -5.0)],
            vec![("clipsta", 10.0), ("clipend", 1.0)],
            vec![("clipend", 0.1)],
            vec![("sensor_x", 0.0)],
        ] {
            h.engine = ba_core::dom::NativeEngine::from_bytes(&valid).unwrap();
            for (path, value) in &optics {
                h.engine = fixtures::with_id_floats(&h.engine, "CA", "Stray", path, &[*value]);
            }
            let before = h.engine.exact_save().to_vec();
            for (cmd, params) in [
                ("camera.project", through.clone()),
                (
                    "camera.project",
                    json!({"camera": "Stray", "objects": ["Cube"], "exact": true, "occlusion": true}),
                ),
                ("camera.fit", fit(json!({}))),
                (
                    "camera.fit",
                    fit(json!({"mode": "lens", "fill": 0.5, "apply": true})),
                ),
                (
                    "camera.fit",
                    json!({"camera": "Stray", "points": points, "apply": true}),
                ),
                (
                    "camera.fit",
                    json!({"camera": "Stray", "points": points, "solve": "lens"}),
                ),
            ] {
                let err = h.err(cmd, params.clone());
                assert_eq!(err.code, ErrorCode::InvalidState, "{optics:?} {params}");
                assert!(
                    err.message
                        .contains("Camera 'Stray' has no frame to project to"),
                    "{}",
                    err.message
                );
            }
            assert_eq!(h.engine.exact_save(), before.as_slice());
        }
        // An orthographic one may start behind its own plane.
        h.engine = ba_core::dom::NativeEngine::from_bytes(&valid).unwrap();
        h.engine = fixtures::with_id_floats(&h.engine, "CA", "Stray", "clipsta", &[-5.0]);
        let data = h.engine.find(Kind::Camera, "Stray").unwrap();
        h.engine.set_json(data, "type", json!("ORTHO")).unwrap();
        let out = h.ok("camera.project", through);
        close(&out["objects"][0]["depth"], &[9.0, 11.0], 1e-5);
    }

    #[test]
    fn coordinates_that_are_not_numbers_are_left_out() {
        let mut h = overhead();
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        let half = author::create_mesh_object(
            &mut h.engine,
            "Half",
            &author::from_polygons(&[[0.5, 0.0, 0.0], [7654.321, 0.0, 0.0]], &[]),
            None,
        )
        .unwrap();
        // An empty a metre along the X axis of its parent.
        let wild = h.engine.create_object("Wild", None).unwrap();
        let lost = h.engine.create_object("Lost", None).unwrap();
        h.engine.set_ptr(lost, "parent", Some(wild)).unwrap();
        h.engine
            .set_json(lost, "location", json!([1.0, 0.0, 0.0]))
            .unwrap();
        let scale = if h.engine.value(wild).unwrap().field("scale").is_some() {
            "scale"
        } else {
            "size"
        };
        for name in [half.as_str(), "Lost", "Wild"] {
            let object = author::object_handle(&h.engine, name).unwrap();
            h.engine.unlink_object(root, object).unwrap();
        }
        let names = json!([half, "Lost", "Cube"]);
        let finite = h.ok("camera.project", json!({"objects": names}));
        assert_eq!(finite["objects"][1]["in_frame"], true);
        // Outside the scene the file's own values stand, whatever they are: a vertex at
        // infinity, and a parent that scales its child's place out of all numbers.
        h.engine = fixtures::with_float_replaced(&h.engine, 7654.321, f32::NEG_INFINITY);
        h.engine = fixtures::with_id_floats(&h.engine, "OB", "Wild", scale, &[f32::INFINITY]);
        for exact in [false, true] {
            let out = h.ok(
                "camera.project",
                json!({"objects": names, "exact": exact, "occlusion": true}),
            );
            let rows = out["objects"].as_array().unwrap();
            // The vertex that is somewhere is what there is of the mesh.
            let half = &rows[0];
            close(&half["depth"], &[10.0, 10.0], 1e-5);
            let b = floats(&half["bounds"]);
            assert!(
                (b[0] - b[2]).abs() < 1e-9 && b[0] > 0.5 && b[0] < 0.6,
                "{b:?}"
            );
            assert_eq!(half["in_frame"], true);
            assert_eq!(half["clipped"], json!([]));
            assert!((half["distance"].as_f64().unwrap() - 100.25f64.sqrt()).abs() < 1e-4);
            // Nothing of the empty is anywhere.
            let lost = &rows[1];
            assert_eq!(lost["bounds"], Value::Null);
            assert_eq!(lost["pixels"], Value::Null);
            assert_eq!(lost["depth"], Value::Null);
            assert_eq!(lost["distance"], Value::Null);
            assert_eq!(lost["in_frame"], false);
            assert_eq!(lost["behind_camera"], true);
            assert_eq!(lost["clipped"], json!([]));
            assert_eq!(rows[2], {
                let mut cube = finite["objects"][2].clone();
                if exact {
                    cube["source"] = json!("mesh");
                }
                cube["occlusion"] = rows[2]["occlusion"].clone();
                cube
            });
        }
        // Over a range the summaries leave them out too, and a group keeps what is somewhere.
        let out = h.ok(
            "camera.project",
            json!({"objects": names, "frame_start": 1, "frame_end": 2}),
        );
        let rows = out["objects"].as_array().unwrap();
        assert_eq!(rows[0]["depth"], json!([10.0, 10.0]));
        assert_eq!(rows[1]["distance"], Value::Null);
        assert_eq!(rows[1]["depth"], Value::Null);
        assert_eq!(rows[1]["frames_behind"], 2);
        let err = h.err("camera.fit", json!({"objects": ["Lost"]}));
        assert_eq!(err.code, ErrorCode::InvalidState);
        let err = h.err("camera.fit", json!({"objects": ["Lost"], "mode": "lens"}));
        assert_eq!(err.code, ErrorCode::InvalidState);
    }

    /// The overhead scene with a second `Cube` outside the scene, later in the file: half
    /// the size, halfway up to the camera, hidden from camera rays, its material haze.
    fn with_a_namesake() -> Harness {
        let mut h = overhead();
        let decoy = author::create_mesh_object(
            &mut h.engine,
            "Decoy",
            &author::cube(0.5),
            Some([0.3, 0.0, 5.0]),
        )
        .unwrap();
        let fog = h.engine.create(Kind::Material, "Fog").unwrap();
        h.engine.enable_nodes(fog).unwrap();
        fixtures::volume_only_material(&mut h.engine, fog);
        let mesh = author::mesh_handle(&h.engine, &decoy).unwrap();
        h.engine.append_material(mesh, fog).unwrap();
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        let object = author::object_handle(&h.engine, &decoy).unwrap();
        h.engine.unlink_object(root, object).unwrap();
        let flags = if h
            .engine
            .value(object)
            .unwrap()
            .field("visibility_flag")
            .is_some()
        {
            "visibility_flag"
        } else {
            "restrictflag"
        };
        h.engine = fixtures::with_object_int(&h.engine, "Decoy", flags, 1 << 3);
        assert!(h.engine.document().objects().any(|o| o.hide_camera));
        h.engine = fixtures::with_object_renamed(&h.engine, "Decoy", "Cube");
        h
    }

    #[test]
    fn a_name_stands_for_the_scenes_object() {
        let alone = overhead().ok("camera.project", json!({"objects": ["Cube"]}));
        let mut h = with_a_namesake();
        assert_eq!(
            h.engine
                .document()
                .objects()
                .filter(|o| o.name == "Cube")
                .count(),
            2
        );
        for exact in [false, true] {
            let out = h.ok(
                "camera.project",
                json!({"objects": ["Cube"], "exact": exact}),
            );
            let (row, expected) = (&out["objects"][0], &alone["objects"][0]);
            close(&row["depth"], &[9.0, 11.0], 1e-5);
            assert_eq!(row["bounds"], expected["bounds"]);
            assert_eq!(row["distance"], expected["distance"]);
        }
        // The scene's cube is what camera rays see and what hides the block under it.
        author::create_mesh_object(
            &mut h.engine,
            "Under",
            &author::cube(0.5),
            Some([0.0, 0.0, -3.0]),
        )
        .unwrap();
        let out = h.ok(
            "camera.project",
            json!({"objects": ["Cube", "Under"], "occlusion": true}),
        );
        let rows = out["objects"].as_array().unwrap();
        assert_eq!(rows[0]["occlusion"]["unoccluded_fraction"], 1.0);
        let pixels = rows[0]["occlusion"]["pixels"].as_f64().unwrap();
        assert!((pixels - 158.0 * 158.0).abs() < 2.0 * 158.0, "{pixels}");
        assert_eq!(rows[1]["occlusion"]["unoccluded_fraction"], 0.0);
        assert_eq!(
            rows[1]["occlusion"]["occluders"],
            json!([{"name": "Cube", "fraction": 1.0}])
        );
        let listed = h.ok("camera.project", json!({}));
        assert_eq!(listed["candidates"], 2);
        assert_eq!(listed["objects"][0]["name"], "Cube");
        assert_eq!(
            listed["objects"][0]["bounds"],
            alone["objects"][0]["bounds"]
        );
        let grouped = h.ok(
            "camera.project",
            json!({"objects": ["Cube"], "include_children": true}),
        );
        assert_eq!(
            grouped["objects"][0]["bounds"],
            alone["objects"][0]["bounds"]
        );
    }

    #[test]
    fn a_marker_camera_is_the_scenes_of_that_name() {
        let mut h = overhead();
        // The factory camera leaves the scene, hidden from renders; one made after it takes
        // its place and, in the end, its name.
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        let first = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine
            .set_json(first, "hide_render", json!(true))
            .unwrap();
        h.engine
            .set_json(first, "location", json!([0.0, 0.0, 30.0]))
            .unwrap();
        h.engine.unlink_object(root, first).unwrap();
        let data = h.engine.create(Kind::Camera, "Cam").unwrap();
        let cam = h.engine.create_object("Cam", Some(data)).unwrap();
        h.engine
            .set_json(cam, "location", json!([0.0, 0.0, 10.0]))
            .unwrap();
        h.engine = fixtures::with_markers(&h.engine, &[(1, "Shot", Some("Cam"))]);
        h.engine = fixtures::with_object_renamed(&h.engine, "Camera", "Cam");
        let out = h.ok("camera.project", json!({"objects": ["Cube"], "frame": 3}));
        assert_eq!(out["camera"], "Cam");
        close(&out["objects"][0]["depth"], &[9.0, 11.0], 1e-5);
        let out = h.ok("camera.fit", json!({"objects": ["Cube"], "frame": 3}));
        assert_eq!(out["before"]["location"], json!([0.0, 0.0, 10.0]));
    }
}
