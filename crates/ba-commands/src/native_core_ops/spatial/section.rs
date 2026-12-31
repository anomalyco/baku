//! spatial.section: the contours where a plane cuts an evaluated mesh, with holes, areas
//! and perimeters.
//!
//! Contour points are identified by the mesh edge or vertex they lie on, not by rounded
//! coordinates, so thin walls stay separate however far from the origin the mesh is.

use super::clearance::{Reader, Scene, Welded, at_frames_measured};
use crate::native_core_ops::geom::select::FRAME_LIMIT;
use crate::native_core_ops::support::{i64_param, str_param, validation, vec3_param};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::engine_abi::CommandError;
use glam::{DVec2, DVec3};
use serde_json::{Value, json};
use std::collections::HashMap;

struct Plane {
    origin: DVec3,
    normal: DVec3,
    u: DVec3,
    v: DVec3,
}

impl Plane {
    fn parse(params: &Value) -> Result<Self, CommandError> {
        let (origin, normal) = if let Some(plane) = params.get("plane") {
            if params.get("axis").is_some() || params.get("value").is_some() {
                return Err(validation("Specify plane or axis/value, not both"));
            }
            let vector = |k: &str| {
                vec3_param(plane, k)?
                    .map(DVec3::from_array)
                    .ok_or_else(|| validation(format!("Missing plane.{k}")))
            };
            let n = vector("normal")?;
            let n = (n / n.abs().max_element())
                .try_normalize()
                .ok_or_else(|| validation("Expected a nonzero plane normal"))?;
            (vector("origin")?, n)
        } else {
            let n = match params["axis"].as_str().unwrap_or("z") {
                "x" => DVec3::X,
                "y" => DVec3::Y,
                "z" => DVec3::Z,
                _ => return Err(validation("Invalid axis")),
            };
            (n * params["value"].as_f64().unwrap_or(0.), n)
        };
        let axis = if normal.x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let v = normal.cross(axis).normalize();
        Ok(Self {
            origin,
            normal,
            u: v.cross(normal),
            v,
        })
    }

    fn slice(&self, mesh: &Welded) -> Result<Vec<Contour>, CommandError> {
        let d: Vec<f64> = mesh
            .points
            .iter()
            .map(|p| {
                let t = (*p - self.origin) * self.normal;
                let sum = t.element_sum();
                if sum.abs() <= 4. * f64::EPSILON * t.abs().element_sum() {
                    0.
                } else {
                    sum
                }
            })
            .collect();
        if d.iter().any(|x| !x.is_finite()) {
            return Err(validation("Plane distance overflow"));
        }
        let mut ids = HashMap::new();
        let mut points = Vec::new();
        let mut edges = Vec::new();
        for &face in &mesh.faces {
            let below = face.map(|i| d[i] < 0.);
            if below[0] == below[1] && below[1] == below[2] {
                continue;
            }
            let mut ends = [0; 2];
            let mut count = 0;
            for k in 0..3 {
                let j = (k + 1) % 3;
                if below[j] == below[k] {
                    continue;
                }
                let (a, b) = if below[k] {
                    (face[k], face[j])
                } else {
                    (face[j], face[k])
                };
                // Every crossing that ends exactly at a vertex is that vertex, so an edge
                // lying in the plane is found twice and cancels.
                let key = if d[b] == 0. { (b, b) } else { (a, b) };
                ends[count] = *ids.entry(key).or_insert_with(|| {
                    let p = if a == key.0 {
                        mesh.points[a].lerp(mesh.points[b], d[a] / (d[a] - d[b]))
                    } else {
                        mesh.points[b]
                    };
                    let relative = p - self.origin;
                    points.push(DVec2::new(relative.dot(self.u), relative.dot(self.v)));
                    points.len() - 1
                });
                count += 1;
            }
            if ends[0] != ends[1] {
                ends.sort_unstable();
                edges.push(ends);
            }
        }
        edges.sort_unstable();
        let mut graph = vec![Vec::new(); points.len()];
        for group in edges.chunk_by(|a, b| a == b) {
            if group.len() % 2 == 1 {
                let [a, b] = group[0];
                graph[a].push(b);
                graph[b].push(a);
            }
        }
        split_saddles(&mut points, &mut graph);
        let mut contours = Vec::new();
        let mut position = vec![None; points.len()];
        // Chains from their odd ends first, then cycles. A vertex met again closes a ring of
        // its own, which keeps the rings of a non-manifold open mesh simple.
        for odd in [true, false] {
            for start in 0..graph.len() {
                while !graph[start].is_empty() && (graph[start].len() % 2 == 1) == odd {
                    let mut path = vec![start];
                    position[start] = Some(0);
                    let mut i = start;
                    while let Some(j) = graph[i].pop() {
                        if let Some(reverse) = graph[j].iter().position(|&v| v == i) {
                            graph[j].swap_remove(reverse);
                        }
                        if let Some(k) = position[j] {
                            let vertices = path[k..].iter().map(|&v| points[v]).collect();
                            contours.push(Contour::new(vertices, true));
                            for v in path.drain(k + 1..) {
                                position[v] = None;
                            }
                        } else {
                            position[j] = Some(path.len());
                            path.push(j);
                        }
                        i = j;
                    }
                    if path.len() > 1 {
                        contours.push(Contour::new(
                            path.iter().map(|&v| points[v]).collect(),
                            false,
                        ));
                    }
                    for v in path {
                        position[v] = None;
                    }
                }
            }
        }
        Ok(contours)
    }
}

/// A section can pass exactly through a saddle, where more than two contour edges meet.
/// The vertex is split into copies of degree two, one per filled angular sector, before any
/// path is traced. Whether the sector just above +u is filled is the parity of the edges a
/// ray towards +u crosses, and every incident edge toggles it, so the result depends
/// neither on the face order nor on the orientation of the shell.
fn split_saddles(points: &mut Vec<DVec2>, graph: &mut Vec<Vec<usize>>) {
    for i in 0..graph.len() {
        if graph[i].len() < 4 || !graph[i].len().is_multiple_of(2) {
            continue;
        }
        let p = points[i];
        let mut filled = false;
        // The incident edges are left out by name, so rounding cannot put one across p.
        for (a, neighbours) in graph.iter().enumerate() {
            if a == i {
                continue;
            }
            for &b in neighbours {
                if b > a && b != i && crosses_right(points[a], points[b], p) {
                    filled = !filled;
                }
            }
        }
        let mut rays = std::mem::take(&mut graph[i]);
        let angle = |v: DVec2| {
            let t = v.y.atan2(v.x);
            if t > 0. { t } else { t + std::f64::consts::TAU }
        };
        rays.sort_unstable_by(|&a, &b| {
            let (a, b) = (points[a] - p, points[b] - p);
            angle(a)
                .total_cmp(&angle(b))
                .then_with(|| a.length_squared().total_cmp(&b.length_squared()))
        });
        if filled {
            // The sector across +u joins the last ray and the first.
            rays.rotate_right(1);
        }
        graph[i].extend_from_slice(&rays[..2]);
        for pair in rays[2..].as_chunks::<2>().0 {
            let copy = points.len();
            for &j in pair {
                if let Some(reverse) = graph[j].iter_mut().find(|v| **v == i) {
                    *reverse = copy;
                }
            }
            points.push(p);
            graph.push(pair.to_vec());
        }
    }
}

/// Whether a ray from `p` towards +x crosses the segment `a`-`b`.
fn crosses_right(a: DVec2, b: DVec2, p: DVec2) -> bool {
    (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
}

struct Contour {
    vertices: Vec<DVec2>,
    closed: bool,
    area: f64,
    perimeter: f64,
    min: DVec2,
    max: DVec2,
}

impl Contour {
    fn new(vertices: Vec<DVec2>, closed: bool) -> Self {
        let origin = vertices[0];
        let (mut min, mut max) = (origin, origin);
        let mut area = 0.;
        let mut perimeter = 0.;
        for (i, &p) in vertices.iter().enumerate() {
            min = min.min(p);
            max = max.max(p);
            if i > 0 || closed {
                let q = vertices[if i == 0 { vertices.len() - 1 } else { i - 1 }];
                perimeter += p.distance(q);
                area += (q - origin).perp_dot(p - origin);
            }
        }
        Self {
            vertices,
            closed,
            area: if closed { area * 0.5 } else { 0. },
            perimeter,
            min,
            max,
        }
    }

    fn encloses(&self, other: &Self) -> bool {
        if !self.closed
            || self.area.abs() <= other.area.abs()
            || !self.min.cmple(other.min).all()
            || !self.max.cmpge(other.max).all()
        {
            return false;
        }
        let (&[first, second, ..], Some(&last)) = (&other.vertices[..], self.vertices.last())
        else {
            return false;
        };
        let p = (first + second) * 0.5;
        let mut inside = false;
        let mut a = last;
        for &b in &self.vertices {
            if crosses_right(a, b, p) {
                inside = !inside;
            }
            a = b;
        }
        inside
    }
}

fn bounds(min: DVec2, max: DVec2) -> [f64; 4] {
    [min.x, min.y, max.x, max.y]
}

fn handle_section(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let object = str_param(params, "object").unwrap_or_default();
    let plane = Plane::parse(params)?;
    let frame = match params.get("frame").filter(|frame| !frame.is_null()) {
        None => None,
        Some(_) => Some(
            i64_param(params, "frame")
                .filter(|frame| (-FRAME_LIMIT..=FRAME_LIMIT).contains(frame))
                .map(|frame| frame as i32)
                .ok_or_else(|| validation("Expected a valid integer frame"))?,
        ),
    };
    let scene = Scene::read(ctx.engine)?;
    let names = [object.to_string()];
    let mut mesh = None;
    at_frames_measured(
        ctx.engine,
        &scene,
        frame.as_ref().map(std::slice::from_ref),
        &names,
        |engine, _| {
            mesh = Some(Reader::new(engine, &scene, &names)?.object(object)?);
            Ok(())
        },
    )?;
    let Some(mesh) = mesh else {
        return Err(validation(format!("Unknown object: {object}"))
            .with_hint("Use a mesh object name listed by `scene.inspect`."));
    };
    let mut contours = plane.slice(&mesh)?;
    contours.retain(|c| !c.closed || c.area != 0.);
    contours.sort_by(|a, b| b.area.abs().total_cmp(&a.area.abs()));
    let (mut min, mut max) = (DVec2::MAX, DVec2::MIN);
    let (mut area, mut perimeter, mut open) = (0., 0., 0);
    let mut loops = Vec::new();
    for i in 0..contours.len() {
        let (larger, rest) = contours.split_at_mut(i);
        let c = &mut rest[0];
        if !c.perimeter.is_finite() || !c.area.is_finite() {
            return Err(validation("Section coordinates overflow"));
        }
        let kind = if !c.closed {
            open += 1;
            "open"
        } else {
            let hole = larger.iter().filter(|r| r.encloses(c)).count() % 2 == 1;
            if hole != (c.area < 0.) {
                c.vertices.reverse();
                c.area = -c.area;
            }
            area += c.area;
            if hole { "hole" } else { "outer" }
        };
        min = min.min(c.min);
        max = max.max(c.max);
        perimeter += c.perimeter;
        let vertices: Vec<[f64; 2]> = c.vertices.iter().map(|p| p.to_array()).collect();
        loops.push(json!({
            "kind": kind,
            "closed": c.closed,
            "area": c.area,
            "perimeter": c.perimeter,
            "bounds_2d": bounds(c.min, c.max),
            "vertices": vertices,
        }));
    }
    // Loops that are each a number can still add up to more than one.
    if !area.is_finite() || !perimeter.is_finite() {
        return Err(validation("Section coordinates overflow"));
    }
    Ok(json!({
        "object": object,
        "plane": {
            "origin": plane.origin.to_array(),
            "normal": plane.normal.to_array(),
            "u": plane.u.to_array(),
            "v": plane.v.to_array(),
        },
        "area": area,
        "perimeter": perimeter,
        "loops": loops,
        "open_chains": open,
        "bounds_2d": (!loops.is_empty()).then(|| bounds(min, max)),
    }))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("spatial.section", handle_section);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;
    use std::f64::consts::{PI, SQRT_2};

    fn scene(name: &str, geometry: &author::MeshGeometry) -> Harness {
        let mut h = Harness::empty();
        author::create_mesh_object(&mut h.engine, name, geometry, None).unwrap();
        h
    }

    fn num(value: &Value) -> f64 {
        value.as_f64().unwrap()
    }

    fn close(value: &Value, expected: f64) -> bool {
        (num(value) - expected).abs() < 1e-9
    }

    fn rect(value: &Value) -> [f64; 4] {
        let numbers: Vec<f64> = value.as_array().unwrap().iter().map(num).collect();
        numbers.try_into().unwrap()
    }

    /// The mean of a loop's vertices in plane coordinates.
    fn centre(contour: &Value) -> [f64; 2] {
        let vertices = contour["vertices"].as_array().unwrap();
        let mut sum = [0.0; 2];
        for vertex in vertices {
            sum[0] += num(&vertex[0]);
            sum[1] += num(&vertex[1]);
        }
        sum.map(|x| x / vertices.len() as f64)
    }

    /// A square tube along Z: outer side 2, a square hole of side 1, closed by rims.
    fn tube() -> author::MeshGeometry {
        let mut positions = Vec::new();
        for z in [-1.0, 1.0] {
            for half in [1.0, 0.5] {
                for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    positions.push([x * half, y * half, z]);
                }
            }
        }
        // Corner k of: 0 bottom outer, 4 bottom inner, 8 top outer, 12 top inner.
        let mut faces = Vec::new();
        for k in 0..4u32 {
            let next = (k + 1) % 4;
            faces.push(vec![k, next, 8 + next, 8 + k]);
            faces.push(vec![4 + next, 4 + k, 12 + k, 12 + next]);
            faces.push(vec![8 + k, 8 + next, 12 + next, 12 + k]);
            faces.push(vec![next, k, 4 + k, 4 + next]);
        }
        author::from_polygons(&positions, &faces)
    }

    #[test]
    fn a_cube_cut_across_is_one_square() {
        let mut h = scene("Box", &author::cube(1.0));
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("spatial.section", json!({"object": "Box"}));
        assert_eq!(out["object"], "Box");
        assert_eq!(out["plane"]["origin"], json!([0.0, 0.0, 0.0]));
        assert_eq!(out["plane"]["normal"], json!([0.0, 0.0, 1.0]));
        assert_eq!(out["plane"]["u"], json!([1.0, 0.0, 0.0]));
        assert_eq!(out["plane"]["v"], json!([0.0, 1.0, 0.0]));
        assert!(
            close(&out["area"], 4.0) && close(&out["perimeter"], 8.0),
            "{out}"
        );
        assert_eq!(out["open_chains"], 0);
        assert_eq!(rect(&out["bounds_2d"]), [-1.0, -1.0, 1.0, 1.0]);
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 1);
        assert_eq!(
            (&loops[0]["kind"], &loops[0]["closed"]),
            (&json!("outer"), &json!(true))
        );
        assert!(close(&loops[0]["area"], 4.0) && close(&loops[0]["perimeter"], 8.0));
        let [u, v] = centre(&loops[0]);
        assert!(u.abs() < 1e-9 && v.abs() < 1e-9);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // Another axis and height: plane coordinates are relative to the plane's origin.
        let out = h.ok(
            "spatial.section",
            json!({"object": "Box", "axis": "x", "value": 0.5}),
        );
        assert_eq!(out["plane"]["origin"], json!([0.5, 0.0, 0.0]));
        assert_eq!(out["plane"]["normal"], json!([1.0, 0.0, 0.0]));
        assert!(close(&out["area"], 4.0) && close(&out["perimeter"], 8.0));
        assert_eq!(rect(&out["bounds_2d"]), [-1.0, -1.0, 1.0, 1.0]);
    }

    #[test]
    fn a_plane_through_two_edges_cuts_a_rectangle() {
        let mut h = scene("Box", &author::cube(1.0));
        let out = h.ok(
            "spatial.section",
            json!({"object": "Box", "plane": {"origin": [0, 0, 0], "normal": [3, 3, 0]}}),
        );
        let normal = &out["plane"]["normal"];
        assert!(close(&normal[0], SQRT_2 / 2.0) && close(&normal[1], SQRT_2 / 2.0));
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 1, "{out}");
        assert_eq!(loops[0]["kind"], "outer");
        assert!(close(&out["area"], 4.0 * SQRT_2), "{out}");
        assert!(close(&out["perimeter"], 4.0 + 4.0 * SQRT_2));
        let [u0, v0, u1, v1] = rect(&out["bounds_2d"]);
        let mut sides = [u1 - u0, v1 - v0];
        sides.sort_by(f64::total_cmp);
        assert!((sides[0] - 2.0).abs() < 1e-9 && (sides[1] - 2.0 * SQRT_2).abs() < 1e-9);
    }

    #[test]
    fn a_tube_has_an_outer_loop_and_a_hole() {
        let mut h = scene("Pipe", &tube());
        let out = h.ok("spatial.section", json!({"object": "Pipe", "value": 0.25}));
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 2, "{out}");
        assert_eq!(
            (&loops[0]["kind"], &loops[1]["kind"]),
            (&json!("outer"), &json!("hole"))
        );
        assert!(close(&loops[0]["area"], 4.0) && close(&loops[1]["area"], -1.0));
        assert!(close(&loops[0]["perimeter"], 8.0) && close(&loops[1]["perimeter"], 4.0));
        assert_eq!(rect(&loops[1]["bounds_2d"]), [-0.5, -0.5, 0.5, 0.5]);
        assert!(close(&out["area"], 3.0) && close(&out["perimeter"], 12.0));
        assert_eq!(out["open_chains"], 0);
        assert_eq!(rect(&out["bounds_2d"]), [-1.0, -1.0, 1.0, 1.0]);

        // Along the tube the plane cuts two separate walls.
        let out = h.ok("spatial.section", json!({"object": "Pipe", "axis": "x"}));
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 2, "{out}");
        assert!(
            loops
                .iter()
                .all(|c| c["kind"] == "outer" && close(&c["area"], 1.0))
        );
        assert!(close(&out["area"], 2.0) && close(&out["perimeter"], 10.0));
    }

    #[test]
    fn a_sphere_is_cut_in_a_circle() {
        let mut h = scene("Ball", &author::uv_sphere(1.0, 64, 32));
        let out = h.ok("spatial.section", json!({"object": "Ball", "value": 0.5}));
        let radius = 0.75f64.sqrt();
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0]["kind"], "outer");
        // An inscribed polygon: inside the circle, by less than a facet's sagitta.
        let (area, perimeter) = (num(&out["area"]), num(&out["perimeter"]));
        assert!(
            area < PI * radius * radius && area > 0.985 * PI * radius * radius,
            "{area}"
        );
        assert!(perimeter < 2.0 * PI * radius && perimeter > 0.99 * 2.0 * PI * radius);
        let [u0, v0, u1, v1] = rect(&out["bounds_2d"]);
        for edge in [-u0, -v0, u1, v1] {
            assert!(edge <= radius + 1e-9 && edge > 0.99 * radius, "{edge}");
        }
        let [u, v] = centre(&loops[0]);
        assert!(u.abs() < 1e-6 && v.abs() < 1e-6);
    }

    #[test]
    fn a_plane_that_misses_cuts_nothing() {
        let mut h = scene("Box", &author::cube(1.0));
        let out = h.ok("spatial.section", json!({"object": "Box", "value": 5}));
        assert_eq!(out["loops"], json!([]));
        assert_eq!((num(&out["area"]), num(&out["perimeter"])), (0.0, 0.0));
        assert_eq!(out["open_chains"], 0);
        assert_eq!(out["bounds_2d"], Value::Null);

        // Vertices in the plane are on its positive side: the bottom face has nothing
        // below it to cut, the top face is the rim of the walls that end there.
        let out = h.ok("spatial.section", json!({"object": "Box", "value": -1}));
        assert_eq!(out["loops"], json!([]), "{out}");
        let out = h.ok("spatial.section", json!({"object": "Box", "value": 1}));
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 1, "{out}");
        assert_eq!(loops[0]["vertices"].as_array().unwrap().len(), 4);
        assert!(close(&out["area"], 4.0));
    }

    #[test]
    fn an_open_mesh_is_cut_in_a_chain() {
        let sheet = author::from_polygons(
            &[
                [-1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            &[vec![0, 1, 2, 3]],
        );
        let mut h = scene("Sheet", &sheet);
        let out = h.ok("spatial.section", json!({"object": "Sheet", "value": 0.5}));
        let loops = out["loops"].as_array().unwrap();
        assert_eq!(loops.len(), 1, "{out}");
        assert_eq!(
            (&loops[0]["kind"], &loops[0]["closed"]),
            (&json!("open"), &json!(false))
        );
        assert_eq!(num(&loops[0]["area"]), 0.0);
        assert!(close(&loops[0]["perimeter"], 2.0));
        assert_eq!(out["open_chains"], 1);
        assert_eq!(num(&out["area"]), 0.0);
        assert!(close(&out["perimeter"], 2.0));
        assert_eq!(rect(&out["bounds_2d"]), [-1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn the_cut_follows_the_requested_frame() {
        let mut h = scene("Box", &author::cube(1.0));
        let cube = author::object_handle(&h.engine, "Box").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Box", [4.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let before = h.engine.exact_save().to_vec();
        let at =
            |h: &mut Harness, params: Value| rect(&h.ok("spatial.section", params)["bounds_2d"]);
        assert_eq!(at(&mut h, json!({"object": "Box"})), [-1.0, -1.0, 1.0, 1.0]);
        assert_eq!(
            at(&mut h, json!({"object": "Box", "frame": 11})),
            [3.0, -1.0, 5.0, 1.0]
        );
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn bad_planes_and_objects_are_refused() {
        let mut h = Harness::factory();
        for (params, message) in [
            (json!({"object": "Nope"}), "Unknown object: Nope"),
            (
                json!({"object": "Camera"}),
                "Camera: Expected a mesh or collection instance",
            ),
            (
                json!({"object": "Cube", "axis": "x", "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1]}}),
                "Specify plane or axis/value, not both",
            ),
            (
                json!({"object": "Cube", "plane": {"origin": [0, 0, 0], "normal": [0, 0, 0]}}),
                "Expected a nonzero plane normal",
            ),
        ] {
            let err = h.err("spatial.section", params.clone());
            assert_eq!(err.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(err.message, message, "{params}");
        }
        // The factory cube, split along its UV seams, still cuts in one closed loop.
        let out = h.ok("spatial.section", json!({"object": "Cube"}));
        assert_eq!(out["loops"].as_array().unwrap().len(), 1);
        assert_eq!(out["open_chains"], 0);
        assert!(close(&out["area"], 4.0));
    }
    #[test]
    fn a_frame_is_a_whole_number_on_the_timeline() {
        let mut h = scene("Box", &author::cube(1.0));
        let run = |h: &mut Harness, frame: Value| {
            h.reg.run(
                "spatial.section",
                &json!({"object": "Box", "frame": frame}),
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
        };
        let out = run(&mut h, json!(7.0)).unwrap();
        assert!(close(&out["area"], 4.0));
        for frame in [
            json!(1.5),
            json!(3_000_000),
            json!(-1e300),
            json!("7"),
            json!(u64::MAX),
        ] {
            let err = run(&mut h, frame.clone()).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{frame}");
            assert_eq!(err.message, "Expected a valid integer frame", "{frame}");
        }
        assert_eq!(h.engine.frame(), 1);
    }
    #[test]
    fn a_total_too_large_to_tell_is_refused() {
        // Four cubes in a row, instanced through five nested empties that each scale by
        // about 1e31: every loop's area is a number, their sum is not.
        let mut h = Harness::empty();
        let scene = h.engine.active_scene().unwrap();
        let own = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        let level = |h: &mut Harness, name: &str, members: &[&str]| {
            let collection = h.engine.create(Kind::Collection, name).unwrap();
            for member in members {
                let object = author::object_handle(&h.engine, member).unwrap();
                h.engine.link_object(collection, object).unwrap();
                h.engine.unlink_object(own, object).unwrap();
            }
            collection
        };
        let cubes = ["A", "B", "C", "D"];
        for (index, name) in cubes.iter().enumerate() {
            let at = [2.0 * index as f64, 0.0, 0.0];
            author::create_mesh_object(&mut h.engine, name, &author::cube(0.5), Some(at)).unwrap();
        }
        let mut below = level(&mut h, "Level 5", &cubes);
        let mut empties = Vec::new();
        for depth in (0..5).rev() {
            let name = format!("Empty {depth}");
            // The last of them makes each loop 0.6e308 in area.
            let scale = if depth == 0 { 7.745_966_7e29 } else { 1e31 };
            let object = h.engine.create_object(&name, None).unwrap();
            h.engine
                .set_ptr(object, "instance_collection", Some(below))
                .unwrap();
            h.engine
                .set_json(object, "scale", json!([scale, scale, scale]))
                .unwrap();
            if depth > 0 {
                below = level(&mut h, &format!("Level {depth}"), &[&name]);
            }
            empties.push(name);
        }
        let all = h.engine.document().as_bytes();
        let mut bytes = all.to_vec();
        for name in &empties {
            let object = author::object_handle(&h.engine, name).unwrap();
            let field = h.engine.value(object).unwrap().field("transflag").unwrap();
            let at = field.bytes().as_ptr() as usize - all.as_ptr() as usize;
            bytes[at..at + 2].copy_from_slice(&256i16.to_le_bytes());
        }
        h.engine = ba_core::dom::NativeEngine::from_bytes(&bytes).unwrap();

        // One cube alone, far along x, is cut in a loop that can be told.
        let one = h.ok(
            "spatial.section",
            json!({"object": "Empty 0", "axis": "x", "value": 4.6e154}),
        );
        let area = one["area"].as_f64().unwrap();
        assert!(area > 0.5e308 && area < 0.7e308, "{area}");
        // All four at once cannot.
        for params in [
            json!({"object": "Empty 0"}),
            json!({"object": "Empty 0", "frame": 2}),
        ] {
            let err = h.err("spatial.section", params);
            assert_eq!(err.code, ErrorCode::ValidationError);
            assert_eq!(err.message, "Section coordinates overflow");
        }
    }
}
