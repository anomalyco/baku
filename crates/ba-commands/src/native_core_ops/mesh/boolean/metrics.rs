//! Topology, orientation and world-space measurements of a triangle mesh.
//!
//! Edges are keyed by vertex index in one pass. Closed meshes are additionally checked
//! for vertex-manifold links (pinched vertices) by walking corner cycles, which is linear
//! in the triangle count and allocates no per-vertex adjacency maps.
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
/// Returns the keys of the mesh.inspect result except `object`.
pub(crate) fn metrics(points: &[DVec3], faces: &[[usize; 3]]) -> Value {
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
