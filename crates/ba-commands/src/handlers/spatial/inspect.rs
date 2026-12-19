//! Evaluated mesh inspection: topology, orientation and world-space metrics.
//!
//! Edges are keyed by vertex index in one pass. Closed meshes are additionally checked
//! for vertex-manifold links (pinched vertices) by walking corner cycles, which is linear
//! in the triangle count and allocates no per-vertex adjacency maps.
use super::{evaluated, validation};
use crate::CommandContext;
use ba_protocol::CommandError;
use glam::DVec3;
use serde_json::{Value, json};
use std::collections::{HashMap, hash_map::Entry};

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

fn degenerate_triangle(points: &[DVec3], [a, b, c]: [usize; 3]) -> bool {
    let (a, b, c) = (points[a], points[b], points[c]);
    let (ab, ac, bc) = (b - a, c - a, c - b);
    // Relative area catches collinear faces at any uniform scale and roundoff
    // from rotated or singular transformed coordinates.
    let scale = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    let normal = ab.cross(ac);
    !normal.is_finite() || normal.length() <= 64. * f64::EPSILON * scale
}

/// Topology and world-space measurements of a triangle mesh.
///
/// Returns the same keys as the mesh.inspect command except `object`.
pub(super) fn metrics(points: &[DVec3], faces: &[[usize; 3]]) -> Value {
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

        // Count an edge once per face even when a degenerate face traverses it
        // twice. Self edges only occur in repeated-index faces and carry no
        // manifold information.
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

    // Once edges form a consistently oriented pseudo-manifold, the corners at
    // each vertex must form one cycle. Multiple cycles are shells or fans that
    // only touch at a pinched vertex.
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
                // The opposite half-edge starts at the other endpoint; the
                // next corner at our vertex is the following corner of its face.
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

    let (mut min, mut max) = points.iter().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(p), hi.max(p)),
    );
    if points.is_empty() {
        min = DVec3::ZERO;
        max = DVec3::ZERO;
    }
    // Subtracting the bounding-box center keeps the volume sum well conditioned
    // for objects far from the world origin. It is invariant for closed meshes.
    let origin = (min + max) * 0.5;
    let mut six_volume = 0.0;
    for face in faces {
        if face.iter().all(|&i| i < vertex_count) {
            let a = points[face[0]] - origin;
            let b = points[face[1]] - origin;
            let c = points[face[2]] - origin;
            six_volume += a.dot(b.cross(c));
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
            "min": min.to_array(),
            "max": max.to_array(),
        },
    })
}

pub(super) fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    crate::eval::flush(ctx.engine, ctx.state)?;
    let object = params
        .get("object")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| validation("mesh.inspect requires 'object'"))?;
    let ([geometry], _) = evaluated::read(ctx, params, [object])?;
    let mut out = metrics(&geometry.points, &geometry.faces);
    out["object"] = json!(object);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    fn cube(offset: DVec3) -> (Vec<DVec3>, Vec<[usize; 3]>) {
        let corner = |x: f64, y: f64, z: f64| offset + DVec3::new(x, y, z);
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
        points: &mut Vec<DVec3>,
        faces: &mut Vec<[usize; 3]>,
        part: &(Vec<DVec3>, Vec<[usize; 3]>),
    ) {
        let base = points.len();
        points.extend_from_slice(&part.0);
        faces.extend(part.1.iter().map(|f| f.map(|i| i + base)));
    }

    #[test]
    fn closed_cube_reports_volume_bounds_and_genus_zero() {
        let (points, faces) = cube(DVec3::new(10.0, -2.0, 3.0));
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
        let (mut points, faces) = cube(DVec3::ZERO);
        for p in &mut points {
            *p *= 0.001;
        }
        let m = metrics(&points, &faces);
        assert!((m["signed_volume"].as_f64().unwrap() - 1e-9).abs() < 1e-20);
    }

    #[test]
    fn open_surface_has_boundaries_and_null_genus() {
        let points = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
        ];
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
        append(&mut points, &mut faces, &cube(DVec3::ZERO));
        append(&mut points, &mut faces, &cube(DVec3::new(3.0, 0.0, 0.0)));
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
                points.push(DVec3::new(r * u.cos(), r * u.sin(), 0.5 * v.sin()));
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
        let (points, mut faces) = cube(DVec3::ZERO);
        faces[0].swap(1, 2);
        let m = metrics(&points, &faces);
        assert_eq!(m["boundary_edges"], 0);
        assert_eq!(m["non_manifold_edges"], 0);
        assert_eq!(m["watertight"], false);
        assert!(m["genus"].is_null());
    }

    #[test]
    fn shells_touching_at_one_vertex_are_pinched() {
        let (mut points, mut faces) = cube(DVec3::ZERO);
        let (second, second_faces) = cube(DVec3::splat(1.0));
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
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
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
}
