//! mesh.inspect: topology, orientation and world-space measurements of an evaluated mesh.
//!
//! Edges are keyed by vertex index in one pass. Closed meshes are additionally checked for
//! vertex-manifold links (pinched vertices) by walking corner cycles, which is linear in the
//! triangle count and allocates no per-vertex adjacency maps.

use super::evaluate::{scene_meshes, sweep};
use crate::native_core_ops::geom::capture::{self, Surface};
use crate::native_core_ops::geom::math::{V3, add, cross, dot, length, scale, sub};
use crate::native_core_ops::support::{str_param, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{HashMap, hash_map::Entry};

pub fn register(reg: &mut NativeRegistry) {
    reg.register("mesh.inspect", handle);
}

#[derive(Clone, Copy)]
struct EdgeUse {
    count: u32,
    corners: [usize; 2],
    forward: [bool; 2],
}

struct DisjointSet {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let (mut ra, mut rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        self.size[ra] += self.size[rb];
    }
}

fn length_squared(v: V3) -> f64 {
    dot(v, v)
}

fn degenerate_triangle(points: &[V3], [a, b, c]: [usize; 3]) -> bool {
    let (a, b, c) = (points[a], points[b], points[c]);
    let (ab, ac, bc) = (sub(b, a), sub(c, a), sub(c, b));
    // Relative area catches collinear faces at any uniform scale and roundoff from rotated or
    // singular transformed coordinates.
    let scale = length_squared(ab)
        .max(length_squared(ac))
        .max(length_squared(bc));
    let normal = cross(ab, ac);
    !normal.iter().all(|x| x.is_finite()) || length(normal) <= 64. * f64::EPSILON * scale
}

/// Topology and world-space measurements of a triangle mesh: the keys of a mesh.inspect result
/// except `object`.
pub(super) fn metrics(points: &[V3], faces: &[[usize; 3]]) -> Value {
    let vertex_count = points.len();
    let mut degenerate = faces.is_empty();
    let mut used = vec![false; vertex_count];
    let mut sets = DisjointSet::new(vertex_count);
    let mut edges: HashMap<(usize, usize), EdgeUse> =
        HashMap::with_capacity(faces.len().saturating_mul(3) / 2 + 1);

    for (face_index, face) in faces.iter().enumerate() {
        if face.iter().any(|&i| i >= vertex_count) {
            degenerate = true;
            continue;
        }
        let repeated = face[0] == face[1] || face[1] == face[2] || face[2] == face[0];
        if repeated || degenerate_triangle(points, *face) {
            degenerate = true;
        }
        for &i in face {
            used[i] = true;
        }
        sets.union(face[0], face[1]);
        sets.union(face[1], face[2]);

        // Count an edge once per face even when a degenerate face traverses it twice. Self
        // edges only occur in repeated-index faces and carry no manifold information.
        let mut local = [(0usize, 0usize); 3];
        let mut local_count = 0usize;
        for k in 0..3 {
            let u = face[k];
            let v = face[(k + 1) % 3];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if local[..local_count].contains(&key) {
                continue;
            }
            local[local_count] = key;
            local_count += 1;
            let corner = face_index * 3 + k;
            let forward = u < v;
            match edges.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(EdgeUse {
                        count: 1,
                        corners: [corner, 0],
                        forward: [forward, false],
                    });
                }
                Entry::Occupied(mut slot) => {
                    let edge = slot.get_mut();
                    if edge.count == 1 {
                        edge.corners[1] = corner;
                        edge.forward[1] = forward;
                    }
                    edge.count = edge.count.saturating_add(1);
                }
            }
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut bad_winding = false;
    for edge in edges.values() {
        if edge.count == 1 {
            boundary_edges += 1;
        } else if edge.count == 2 {
            // Adjacent faces must traverse their shared edge in opposite directions.
            if edge.forward[0] == edge.forward[1] {
                bad_winding = true;
            }
        } else {
            non_manifold_edges += 1;
        }
    }

    let connected_components = (0..vertex_count)
        .filter(|&i| used[i] && sets.find(i) == i)
        .count();
    let all_used = used.iter().all(|&u| u);

    // Once edges form a consistently oriented pseudo-manifold, the corners at each vertex must
    // form one cycle. Multiple cycles are shells or fans that only touch at a pinched vertex.
    let mut pinched = false;
    if !degenerate && boundary_edges == 0 && non_manifold_edges == 0 && !bad_winding {
        let mut opposite = vec![usize::MAX; faces.len() * 3];
        for edge in edges.values() {
            opposite[edge.corners[0]] = edge.corners[1];
            opposite[edge.corners[1]] = edge.corners[0];
        }
        let mut visited = vec![false; faces.len() * 3];
        let mut cycle_at = vec![false; vertex_count];
        for start in 0..visited.len() {
            if visited[start] {
                continue;
            }
            let vertex = faces[start / 3][start % 3];
            if cycle_at[vertex] {
                pinched = true;
                break;
            }
            cycle_at[vertex] = true;
            let mut corner = start;
            loop {
                visited[corner] = true;
                let across = opposite[corner];
                if across == usize::MAX {
                    pinched = true;
                    break;
                }
                // The opposite half-edge starts at the other endpoint; the next corner at our
                // vertex is the following corner of its face.
                let base = across - across % 3;
                corner = base + (across % 3 + 1) % 3;
                if corner == start {
                    break;
                }
                if visited[corner] {
                    pinched = true;
                    break;
                }
            }
            if pinched {
                break;
            }
        }
    }

    let watertight = !degenerate
        && !bad_winding
        && !pinched
        && boundary_edges == 0
        && non_manifold_edges == 0
        && all_used;

    let genus = if watertight {
        // Sum over closed components: sum(2 - chi) / 2 = components - chi / 2.
        let chi = vertex_count as i64 - edges.len() as i64 + faces.len() as i64;
        let numerator = 2 * connected_components as i64 - chi;
        if numerator >= 0 && numerator % 2 == 0 {
            json!(numerator / 2)
        } else {
            Value::Null
        }
    } else {
        Value::Null
    };

    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in points {
        for axis in 0..3 {
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
        }
    }
    if points.is_empty() {
        (min, max) = ([0.0; 3], [0.0; 3]);
    }
    // Subtracting the bounding-box center keeps the volume sum well conditioned for objects
    // far from the world origin. It is invariant for closed meshes.
    let origin = scale(add(min, max), 0.5);
    let mut six_volume = 0.0;
    for face in faces {
        if face.iter().all(|&i| i < vertex_count) {
            let [a, b, c] = face.map(|i| sub(points[i], origin));
            six_volume += dot(a, cross(b, c));
        }
    }

    json!({
        "vertices": vertex_count,
        "triangles": faces.len(),
        "watertight": watertight,
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "connected_components": connected_components,
        "genus": genus,
        "signed_volume": six_volume / 6.,
        "bbox": {
            "min": min,
            "max": max,
        },
    })
}

/// The triangles of a surface as vertex index triples wound outwards in world space: a
/// mirroring world matrix reverses them.
pub(super) fn world_faces(surface: &Surface) -> Vec<[usize; 3]> {
    let mirrored = surface.mirrored();
    surface
        .triangles
        .iter()
        .map(|t| {
            let mut face = t.map(|i| i as usize);
            if mirrored {
                face.swap(1, 2);
            }
            face
        })
        .collect()
}

/// The authored face of each evaluated triangle, when evaluation kept the vertices and faces
/// of the authored mesh (an unmodified or merely deformed one): vertex `i` of the surface is
/// then vertex `i` of `base`, and the triangles of each face follow one another in face order.
pub(super) fn triangle_faces(surface: &Surface, base: &ba_data_abi::blend::mesh::Mesh) -> Option<Vec<u32>> {
    if surface.positions.len() != base.positions.len() {
        return None;
    }
    let mut out = Vec::with_capacity(surface.triangles.len());
    // The face each vertex was last a corner of: one pass over a face's corners serves
    // every triangle of it, however many corners it has.
    let mut corner_of = vec![u32::MAX; base.positions.len()];
    for face in 0..base.face_count() {
        let tag = u32::try_from(face).ok().filter(|&tag| tag != u32::MAX)?;
        let corners = base.face_verts(face)?;
        for &corner in corners {
            *corner_of.get_mut(usize::try_from(corner).ok()?)? = tag;
        }
        for _ in 0..corners.len().checked_sub(2)? {
            let triangle = surface.triangles.get(out.len())?;
            if !triangle
                .iter()
                .all(|&v| corner_of.get(v as usize) == Some(&tag))
            {
                return None;
            }
            out.push(tag);
        }
    }
    (out.len() == surface.triangles.len()).then_some(out)
}

fn handle(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let object = str_param(params, "object")
        .filter(|name| !name.is_empty())
        .ok_or_else(|| validation("mesh.inspect requires 'object'"))?;
    scene_meshes(ctx.engine, &[object], Some("mesh.inspect"))?;
    // The scene is read as it stands; an object hidden everywhere is shown for the read, so
    // that its modifiers are evaluated.
    let mut read = None;
    sweep(ctx.engine, None, &[object.to_string()], |engine, _| {
        read = Some(capture::surface(engine, object)?);
        Ok(())
    })?;
    let surface = read.ok_or_else(|| validation(format!("{object}: no evaluated mesh")))?;
    if surface.is_empty()
        || surface
            .positions
            .iter()
            .any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return Err(validation(format!(
            "{object}: expected a nonempty finite triangle mesh"
        )));
    }
    let mut out = metrics(&surface.positions, &world_faces(&surface));
    out["object"] = json!(object);
    Ok(out)
}

/// The corners of a polygon that a quadratic match would spend minutes on.
#[cfg(test)]
pub(super) const LARGE_POLYGON: u32 = 500_000;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;

    fn cube(offset: V3) -> (Vec<V3>, Vec<[usize; 3]>) {
        let corner = |x: f64, y: f64, z: f64| add(offset, [x, y, z]);
        let points = vec![
            corner(-0.5, -0.5, -0.5),
            corner(0.5, -0.5, -0.5),
            corner(0.5, 0.5, -0.5),
            corner(-0.5, 0.5, -0.5),
            corner(-0.5, -0.5, 0.5),
            corner(0.5, -0.5, 0.5),
            corner(0.5, 0.5, 0.5),
            corner(-0.5, 0.5, 0.5),
        ];
        let faces = vec![
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        (points, faces)
    }

    fn append(
        points: &mut Vec<V3>,
        faces: &mut Vec<[usize; 3]>,
        part: &(Vec<V3>, Vec<[usize; 3]>),
    ) {
        let base = points.len();
        points.extend_from_slice(&part.0);
        faces.extend(part.1.iter().map(|f| f.map(|i| i + base)));
    }

    #[test]
    fn closed_cube_reports_volume_bounds_and_genus_zero() {
        let (points, faces) = cube([10.0, -2.0, 3.0]);
        let m = metrics(&points, &faces);
        assert_eq!(m["vertices"], 8);
        assert_eq!(m["triangles"], 12);
        assert_eq!(m["watertight"], true);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["boundary_edges"], 0);
        assert_eq!(m["connected_components"], 1);
        assert_eq!(m["genus"], 0);
        assert_eq!(m["signed_volume"], 1.0);
        assert_eq!(m["bbox"]["min"], json!([9.5, -2.5, 2.5]));
        assert_eq!(m["bbox"]["max"], json!([10.5, -1.5, 3.5]));
    }

    #[test]
    fn millimetre_scale_solids_keep_their_volume() {
        let (mut points, faces) = cube([0.0; 3]);
        for p in &mut points {
            *p = scale(*p, 0.001);
        }
        let m = metrics(&points, &faces);
        assert!((m["signed_volume"].as_f64().unwrap() - 1e-9).abs() < 1e-20);
    }

    #[test]
    fn open_surface_has_boundaries_and_null_genus() {
        let points = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let m = metrics(&points, &[[0, 1, 2]]);
        assert_eq!(m["watertight"], false);
        assert_eq!(m["boundary_edges"], 3);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["connected_components"], 1);
        assert!(m["genus"].is_null());
        assert_eq!(m["signed_volume"], 0.0);
    }

    #[test]
    fn disconnected_shells_are_counted_as_islands() {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        append(&mut points, &mut faces, &cube([0.0; 3]));
        append(&mut points, &mut faces, &cube([3.0, 0.0, 0.0]));
        let m = metrics(&points, &faces);
        assert_eq!(m["vertices"], 16);
        assert_eq!(m["triangles"], 24);
        assert_eq!(m["connected_components"], 2);
        assert_eq!(m["watertight"], true);
        assert_eq!(m["genus"], 0);
        assert_eq!(m["signed_volume"], 2.0);
    }

    #[test]
    fn torus_has_genus_one() {
        const N: usize = 4;
        let mut points = Vec::with_capacity(N * N);
        for i in 0..N {
            let u = std::f64::consts::TAU * i as f64 / N as f64;
            for j in 0..N {
                let v = std::f64::consts::TAU * j as f64 / N as f64;
                let r = 2.0 + 0.5 * v.cos();
                points.push([r * u.cos(), r * u.sin(), 0.5 * v.sin()]);
            }
        }
        let mut faces = Vec::new();
        for i in 0..N {
            for j in 0..N {
                let a = i * N + j;
                let b = ((i + 1) % N) * N + j;
                let c = ((i + 1) % N) * N + (j + 1) % N;
                let d = i * N + (j + 1) % N;
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }
        let m = metrics(&points, &faces);
        assert_eq!(m["vertices"], 16);
        assert_eq!(m["triangles"], 32);
        assert_eq!(m["watertight"], true);
        assert_eq!(m["connected_components"], 1);
        assert_eq!(m["genus"], 1);
        assert!(m["signed_volume"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn flipped_face_is_bad_winding() {
        let (points, mut faces) = cube([0.0; 3]);
        faces[0].swap(1, 2);
        let m = metrics(&points, &faces);
        assert_eq!(m["boundary_edges"], 0);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["watertight"], false);
        assert!(m["genus"].is_null());
    }

    #[test]
    fn shells_touching_at_one_vertex_are_pinched() {
        let (mut points, mut faces) = cube([0.0; 3]);
        let (second, second_faces) = cube([1.0; 3]);
        // The second cube's vertex 0 coincides with the first cube's vertex 6.
        let mut remap = [6usize; 8];
        for i in 1..8 {
            remap[i] = points.len();
            points.push(second[i]);
        }
        for face in second_faces {
            faces.push(face.map(|i| remap[i]));
        }
        let m = metrics(&points, &faces);
        assert_eq!(m["vertices"], 15);
        assert_eq!(m["triangles"], 24);
        assert_eq!(m["connected_components"], 1);
        assert_eq!(m["boundary_edges"], 0);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["watertight"], false);
        assert!(m["genus"].is_null());
    }

    #[test]
    fn collapsed_face_is_degenerate_even_when_topology_is_closed() {
        let mut points = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        assert_eq!(metrics(&points, &faces)["watertight"], true);
        points[3] = points[0];
        let m = metrics(&points, &faces);
        assert_eq!(m["watertight"], false);
        assert!(m["genus"].is_null());
    }

    #[test]
    fn empty_mesh_is_safe() {
        let m = metrics(&[], &[]);
        assert_eq!(m["vertices"], 0);
        assert_eq!(m["triangles"], 0);
        assert_eq!(m["watertight"], false);
        assert_eq!(m["connected_components"], 0);
        assert!(m["genus"].is_null());
        assert_eq!(m["bbox"]["min"], json!([0.0, 0.0, 0.0]));
    }

    fn near(value: &Value, expected: f64) -> bool {
        (value.as_f64().unwrap() - expected).abs() < 1e-6
    }

    fn near3(value: &Value, expected: V3) -> bool {
        (0..3).all(|axis| near(&value[axis], expected[axis]))
    }

    #[test]
    fn factory_cube_is_a_closed_solid() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert_eq!(m["object"], "Cube");
        assert_eq!(m["vertices"], 8);
        assert_eq!(m["triangles"], 12);
        assert_eq!(m["watertight"], true);
        assert_eq!(m["boundary_edges"], 0);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["connected_components"], 1);
        assert_eq!(m["genus"], 0);
        assert!(near(&m["signed_volume"], 8.0));
        assert!(near3(&m["bbox"]["min"], [-1.0; 3]));
        assert!(near3(&m["bbox"]["max"], [1.0; 3]));
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn a_missing_face_opens_the_cube() {
        let mut h = Harness::empty();
        let closed = author::cube(1.0);
        let mut faces = author::polygons(&closed);
        faces.pop();
        let open = author::from_polygons(&closed.positions, &faces);
        author::create_mesh_object(&mut h.engine, "Open", &open, None).unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Open"}));
        assert_eq!(m["vertices"], 8);
        assert_eq!(m["triangles"], 10);
        assert_eq!(m["watertight"], false);
        assert_eq!(m["boundary_edges"], 4);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["connected_components"], 1);
        assert!(m["genus"].is_null());
    }

    #[test]
    fn disjoint_shells_in_one_object_are_components() {
        let mut h = Harness::empty();
        let one = author::cube(1.0);
        let mut positions = one.positions.clone();
        positions.extend(one.positions.iter().map(|p| [p[0] + 5.0, p[1], p[2]]));
        let mut faces = author::polygons(&one);
        faces.extend(
            author::polygons(&one)
                .into_iter()
                .map(|face| face.into_iter().map(|v| v + 8).collect()),
        );
        let pair = author::from_polygons(&positions, &faces);
        author::create_mesh_object(&mut h.engine, "Pair", &pair, None).unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Pair"}));
        assert_eq!(m["vertices"], 16);
        assert_eq!(m["triangles"], 24);
        assert_eq!(m["connected_components"], 2);
        assert_eq!(m["watertight"], true);
        assert_eq!(m["genus"], 0);
        assert!(near(&m["signed_volume"], 16.0));
        assert!(near3(&m["bbox"]["max"], [6.0, 1.0, 1.0]));
    }

    #[test]
    fn measurements_are_in_world_space() {
        let mut h = Harness::factory();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([10.0, -2.0, 3.0]),
            None,
            Some([2.0, 1.0, 0.5]),
        )
        .unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert!(near(&m["signed_volume"], 8.0));
        assert!(near3(&m["bbox"]["min"], [8.0, -3.0, 2.5]));
        assert!(near3(&m["bbox"]["max"], [12.0, -1.0, 3.5]));
        assert_eq!(m["watertight"], true);

        // A mirrored object still faces outwards.
        author::set_transform(&mut h.engine, "Cube", None, None, Some([-2.0, 1.0, 0.5])).unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert!(near(&m["signed_volume"], 8.0));
        assert_eq!(m["watertight"], true);
        assert_eq!(m["genus"], 0);
    }

    #[test]
    fn modifiers_and_the_current_frame_are_evaluated() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(11).unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert!(near3(&m["bbox"]["max"], [11.0, 1.0, 1.0]));
        h.engine.frame_set(1).unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert!(near3(&m["bbox"]["max"], [1.0, 1.0, 1.0]));

        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert!(m["triangles"].as_u64().unwrap() > 12);
        assert_eq!(m["watertight"], true);
        assert_eq!(m["genus"], 0);
        let volume = m["signed_volume"].as_f64().unwrap();
        assert!(volume > 2.0 && volume < 8.0, "{volume}");
    }

    #[test]
    fn a_disabled_object_is_inspected_with_its_modifiers() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let before = h.engine.exact_save().to_vec();
        let revision = h.engine.snapshot().revision();
        let m = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert_eq!(m["triangles"], 24);
        assert_eq!(m["connected_components"], 2);
        assert!(near3(&m["bbox"]["max"], [3.0, 1.0, 1.0]));
        assert_eq!(h.engine.snapshot().revision(), revision);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// A harness on one of the files the reader's own tests use.
    fn opened(file: &str) -> Harness {
        let path = format!("{}/../../blood/ba-blend/testdata/{file}", env!("CARGO_MANIFEST_DIR"));
        let mut h = Harness::empty();
        h.engine = ba_core::dom::NativeEngine::open(&path).unwrap();
        h
    }

    #[test]
    fn only_mesh_objects_of_the_scene_are_inspected() {
        // An empty that instances a collection, a curve, and a mesh no scene holds.
        let mut h = opened("instances.blend");
        let before = h.engine.exact_save().to_vec();
        assert!(capture::surface(&h.engine, "Instance").is_ok());
        let instance = h.err("mesh.inspect", json!({"object": "Instance"}));
        assert_eq!(
            instance.code,
            ErrorCode::InvalidState,
            "{}",
            instance.message
        );
        assert!(instance.message.contains("collection instance"));
        assert!(capture::surface(&h.engine, "Tube").is_ok());
        let curve = h.err("mesh.inspect", json!({"object": "Tube"}));
        assert_eq!(curve.code, ErrorCode::ValidationError, "{}", curve.message);
        let outside = h.err("mesh.inspect", json!({"object": "Local"}));
        assert_eq!(outside.code, ErrorCode::NotFound, "{}", outside.message);
        for command in ["mesh.evaluate", "mesh.compare"] {
            for name in ["Instance", "Tube"] {
                let params = match command {
                    "mesh.evaluate" => json!({"objects": [name], "solver": "BLENDER"}),
                    _ => json!({"a": name, "b": name, "resolution": 8}),
                };
                let refused = h.err(command, params);
                assert_eq!(refused.code, ErrorCode::ValidationError, "{command} {name}");
            }
            let params = match command {
                "mesh.evaluate" => json!({"objects": ["Local"], "solver": "BLENDER"}),
                _ => json!({"a": "Local", "b": "Local", "resolution": 8}),
            };
            assert_eq!(
                h.err(command, params).code,
                ErrorCode::NotFound,
                "{command}"
            );
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // Metaballs, hair curves and text are tessellated for renders, and are not meshes.
        let mut h = opened("surfaces.blend");
        for name in ["Blob", "Hair", "Text"] {
            assert!(capture::surface(&h.engine, name).is_ok(), "{name}");
            let refused = h.err("mesh.inspect", json!({"object": name}));
            assert_eq!(refused.code, ErrorCode::ValidationError, "{name}");
            assert!(refused.message.contains(name), "{}", refused.message);
        }
        let mesh = h.ok("mesh.inspect", json!({"object": "Emitter"}));
        assert!(mesh["triangles"].as_u64().unwrap() > 0);
        let mixed = h.err(
            "mesh.compare",
            json!({"a": "Emitter", "b": "Text", "resolution": 8}),
        );
        assert_eq!(mixed.code, ErrorCode::ValidationError);
    }

    /// The corners of one polygon of `corners` vertices fanned into triangles, as a surface
    /// and its authored mesh.
    fn fan(corners: u32) -> (Surface, ba_data_abi::blend::mesh::Mesh) {
        let h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let mut surface = capture::surface(&h.engine, "Cube").unwrap();
        let mut base = h.engine.mesh_read(cube).unwrap();
        let turn = std::f64::consts::TAU / f64::from(corners);
        let ring: Vec<V3> = (0..corners)
            .map(|i| {
                let angle = turn * f64::from(i);
                [angle.cos(), angle.sin(), 0.0]
            })
            .collect();
        base.positions = ring.iter().map(|p| p.map(|x| x as f32)).collect();
        base.corner_verts = (0..corners as i32).collect();
        base.face_offsets = vec![0, corners as i32];
        surface.triangles = (1..corners - 1).map(|i| [0, i, i + 1]).collect();
        surface.local_positions = ring.clone();
        surface.positions = ring;
        (surface, base)
    }

    #[test]
    fn a_polygon_of_many_corners_is_matched_in_one_pass() {
        let (surface, base) = fan(LARGE_POLYGON);
        let started = std::time::Instant::now();
        let faces = triangle_faces(&surface, &base).unwrap();
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
        assert_eq!(faces.len() as u32, LARGE_POLYGON - 2);
        assert!(faces.iter().all(|&face| face == 0));
        // A triangle that leaves its polygon is still found out.
        let (mut surface, mut base) = fan(8);
        base.corner_verts = vec![0, 1, 2, 3, 4, 5, 6, 7];
        base.face_offsets = vec![0, 4, 8];
        surface.triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        assert_eq!(triangle_faces(&surface, &base).unwrap(), [0, 0, 1, 1]);
        surface.triangles[3] = [4, 6, 3];
        assert!(triangle_faces(&surface, &base).is_none());
        surface.triangles[3] = [4, 6, 99];
        assert!(triangle_faces(&surface, &base).is_none());
    }

    #[test]
    fn objects_without_a_surface_are_refused() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let missing = h.err("mesh.inspect", json!({"object": "Nope"}));
        assert_eq!(missing.code, ErrorCode::NotFound);
        let camera = h.err("mesh.inspect", json!({"object": "Camera"}));
        assert_eq!(camera.code, ErrorCode::ValidationError);
        let unnamed = h.err("mesh.inspect", json!({}));
        assert_eq!(unnamed.code, ErrorCode::ValidationError);
        author::create_mesh_object(
            &mut h.engine,
            "Points",
            &author::from_polygons(&[[0.0; 3], [1.0, 0.0, 0.0]], &[]),
            None,
        )
        .unwrap();
        let before_empty = h.engine.exact_save().to_vec();
        assert_ne!(before, before_empty);
        let empty = h.err("mesh.inspect", json!({"object": "Points"}));
        assert_eq!(empty.code, ErrorCode::ValidationError);
        assert_eq!(h.engine.exact_save(), before_empty.as_slice());
    }

    #[test]
    fn deformed_meshes_keep_their_authored_faces() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let base = h.engine.mesh_read(cube).unwrap();
        let surface = capture::surface(&h.engine, "Cube").unwrap();
        let faces = triangle_faces(&surface, &base).unwrap();
        assert_eq!(faces, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let surface = capture::surface(&h.engine, "Cube").unwrap();
        assert!(triangle_faces(&surface, &base).is_none());
    }
}
