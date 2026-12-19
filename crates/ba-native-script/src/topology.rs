//! Pure-Rust mesh topology inspection and inline buffer decoding.

use crate::{Geometry, Object};
use glam::{DVec3, Vec3};
use serde_json::Value;

#[derive(Clone, Copy)]
struct EdgeRef {
    key: u64,
    corner: usize,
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
    let scale = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    let normal = ab.cross(ac);
    !normal.is_finite() || normal.length() <= 64. * f64::EPSILON * scale
}

/// World-space topology and measurements matching the mesh.inspect schema.
///
/// Edge incidence is sorted in a flat vector instead of a per-edge hash map,
/// keeping memory bounded for meshes with hundreds of thousands of triangles.
pub(crate) fn inspect(obj: &Object) -> anyhow::Result<Value> {
    let matrix = obj.transform.matrix();
    let points: Vec<DVec3> = obj
        .geometry
        .positions
        .iter()
        .map(|&[x, y, z]| {
            let p = matrix.transform_point3(Vec3::new(x, y, z));
            DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z))
        })
        .collect();
    let faces = &obj.geometry.indices;
    let vertex_count = points.len();
    let mut degenerate = faces.is_empty();
    let mut used = vec![false; vertex_count];
    let mut sets = DisjointSet::new(vertex_count);
    let mut edges = Vec::with_capacity(faces.len().saturating_mul(3) / 2 + 1);

    for (face_index, &face) in faces.iter().enumerate() {
        if face.iter().any(|&i| i as usize >= vertex_count) {
            degenerate = true;
            continue;
        }
        let repeated = face[0] == face[1] || face[1] == face[2] || face[2] == face[0];
        if repeated || degenerate_triangle(&points, face.map(|i| i as usize)) {
            degenerate = true;
        }
        for &i in &face {
            used[i as usize] = true;
        }
        sets.union(face[0] as usize, face[1] as usize);
        sets.union(face[1] as usize, face[2] as usize);

        let mut local = [(0u32, 0u32); 3];
        let mut local_count = 0usize;
        for k in 0..3 {
            let u = face[k];
            let v = face[(k + 1) % 3];
            if u == v {
                continue;
            }
            let pair = if u < v { (u, v) } else { (v, u) };
            if local[..local_count].contains(&pair) {
                continue;
            }
            local[local_count] = pair;
            local_count += 1;
            let key = (u64::from(pair.0) << 32) | u64::from(pair.1);
            edges.push(EdgeRef {
                key,
                corner: face_index * 3 + k,
            });
        }
    }

    edges.sort_unstable_by_key(|edge| edge.key);
    let forward = |corner: usize| -> bool {
        let face = faces[corner / 3];
        let k = corner % 3;
        face[k] < face[(k + 1) % 3]
    };
    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut bad_winding = false;
    let mut edge_count = 0usize;
    let mut i = 0;
    while i < edges.len() {
        let key = edges[i].key;
        let mut j = i + 1;
        while j < edges.len() && edges[j].key == key {
            j += 1;
        }
        edge_count += 1;
        match j - i {
            1 => boundary_edges += 1,
            2 => {
                if forward(edges[i].corner) == forward(edges[i + 1].corner) {
                    bad_winding = true;
                }
            }
            _ => non_manifold_edges += 1,
        }
        i = j;
    }

    let mut connected_components = 0usize;
    for (i, &is_used) in used.iter().enumerate() {
        if is_used && sets.find(i) == i {
            connected_components += 1;
        }
    }

    let consistent = !degenerate && boundary_edges == 0 && non_manifold_edges == 0 && !bad_winding;
    let mut pinched = false;
    if consistent {
        let corner_count = faces.len() * 3;
        let mut opposite = vec![usize::MAX; corner_count];
        for pair in edges.as_chunks::<2>().0 {
            let a = pair[0].corner;
            let b = pair[1].corner;
            opposite[a] = b;
            opposite[b] = a;
        }
        let mut visited = vec![false; corner_count];
        let mut cycle_at = vec![false; vertex_count];
        for start in 0..corner_count {
            if visited[start] {
                continue;
            }
            let vertex = faces[start / 3][start % 3] as usize;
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

    let all_used = used.iter().all(|&used| used);
    let watertight = !degenerate
        && !bad_winding
        && !pinched
        && boundary_edges == 0
        && non_manifold_edges == 0
        && all_used;
    let genus = if watertight {
        let chi = vertex_count as i64 - edge_count as i64 + faces.len() as i64;
        let numerator = 2 * connected_components as i64 - chi;
        if numerator >= 0 && numerator % 2 == 0 {
            serde_json::json!(numerator / 2)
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
    let origin = (min + max) * 0.5;
    let mut six_volume = 0.0;
    for &face in faces {
        if face.iter().all(|&i| (i as usize) < vertex_count) {
            let a = points[face[0] as usize] - origin;
            let b = points[face[1] as usize] - origin;
            let c = points[face[2] as usize] - origin;
            six_volume += a.dot(b.cross(c));
        }
    }

    Ok(serde_json::json!({
        "object": obj.name,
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
    }))
}

fn float(value: &Value, key: &str) -> anyhow::Result<f32> {
    let number = value
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("{key} must contain numbers"))? as f32;
    anyhow::ensure!(number.is_finite(), "{key} must contain finite numbers");
    Ok(number)
}

fn parse_positions(value: &Value, key: &str) -> anyhow::Result<Vec<[f32; 3]>> {
    let array = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{key} must be an array"))?;
    if array.is_empty() {
        anyhow::bail!("{key} must not be empty");
    }
    if array[0].is_array() {
        array
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let triple = item
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("{key}[{index}] must be an XYZ triple"))?;
                anyhow::ensure!(triple.len() == 3, "{key}[{index}] must have 3 components");
                Ok([
                    float(&triple[0], key)?,
                    float(&triple[1], key)?,
                    float(&triple[2], key)?,
                ])
            })
            .collect()
    } else if array[0].is_object() {
        array
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let point = item
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("{key}[{index}] must be an XYZ point"))?;
                let component = |axis: &str| -> anyhow::Result<f32> {
                    let value = point
                        .get(axis)
                        .ok_or_else(|| anyhow::anyhow!("{key}[{index}] needs x, y and z"))?;
                    float(value, key)
                };
                Ok([component("x")?, component("y")?, component("z")?])
            })
            .collect()
    } else {
        anyhow::ensure!(
            array.len().is_multiple_of(3),
            "{key} must contain XYZ triples"
        );
        array
            .as_chunks::<3>()
            .0
            .iter()
            .map(|triple| {
                Ok([
                    float(&triple[0], key)?,
                    float(&triple[1], key)?,
                    float(&triple[2], key)?,
                ])
            })
            .collect()
    }
}

fn parse_index(value: &Value) -> anyhow::Result<u32> {
    let number = value
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("indices must be non-negative integers"))?;
    anyhow::ensure!(
        number.is_finite()
            && number.fract() == 0.0
            && (0.0..=f64::from(u32::MAX)).contains(&number),
        "indices must be non-negative integers"
    );
    Ok(number as u32)
}

fn parse_triangles(value: &Value, key: &str) -> anyhow::Result<Vec<[u32; 3]>> {
    let array = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{key} must be an array"))?;
    if array.is_empty() {
        anyhow::bail!("{key} must not be empty");
    }
    let mut out = Vec::new();
    if array[0].is_array() {
        for (index, face) in array.iter().enumerate() {
            let face = face
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("{key}[{index}] must be an array of indices"))?;
            anyhow::ensure!(
                face.len() >= 3,
                "{key}[{index}] must have at least 3 indices"
            );
            let mut polygon = Vec::with_capacity(face.len());
            for item in face {
                polygon.push(parse_index(item)?);
            }
            let mut seen = std::collections::HashSet::with_capacity(polygon.len());
            anyhow::ensure!(
                polygon.iter().all(|&vertex| seen.insert(vertex)),
                "{key}[{index}] repeats a vertex index"
            );
            for j in 1..polygon.len() - 1 {
                out.push([polygon[0], polygon[j], polygon[j + 1]]);
            }
        }
    } else {
        anyhow::ensure!(
            array.len().is_multiple_of(3),
            "{key} must contain triangle triples"
        );
        for triple in array.as_chunks::<3>().0 {
            out.push([
                parse_index(&triple[0])?,
                parse_index(&triple[1])?,
                parse_index(&triple[2])?,
            ]);
        }
    }
    Ok(out)
}

/// Builds triangle geometry from flat or nested inline mesh payloads.
///
/// Accepts positions/vertices, indices/faces/triangles, triangle soup when no
/// indices are given, and polygon faces (fan triangulated). Options that the
/// native Geometry cannot represent report FallbackRequired for the caller.
pub(crate) fn from_buffers(params: &Value) -> anyhow::Result<Geometry> {
    let object = params
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("mesh.from_buffers expects an object"))?;
    for key in object.keys() {
        match key.as_str() {
            "name" | "material" | "up_axis" | "positions" | "vertices" | "indices" | "faces"
            | "triangles" => {}
            other => {
                anyhow::bail!(crate::FallbackRequired {
                    reason: format!("mesh.from_buffers option '{other}' is not supported natively"),
                });
            }
        }
    }

    let source = match (
        params.get("positions").filter(|value| !value.is_null()),
        params.get("vertices").filter(|value| !value.is_null()),
    ) {
        (Some(value), None) => ("positions", value),
        (None, Some(value)) => ("vertices", value),
        (Some(_), Some(_)) => {
            anyhow::bail!("provide either positions or vertices, not both");
        }
        (None, None) => anyhow::bail!("mesh.from_buffers requires positions"),
    };
    let mut positions = parse_positions(source.1, source.0)?;

    let mut sources = [
        ("indices", params.get("indices")),
        ("faces", params.get("faces")),
        ("triangles", params.get("triangles")),
    ]
    .into_iter()
    .filter_map(|(key, value)| {
        value
            .filter(|value| !value.is_null())
            .map(|value| (key, value))
    });
    let first = sources.next();
    if sources.next().is_some() {
        anyhow::bail!("provide only one of indices, faces or triangles");
    }
    let indices = match first {
        Some((key, value)) => parse_triangles(value, key)?,
        None => {
            anyhow::ensure!(
                positions.len().is_multiple_of(3),
                "positions must contain XYZ triples when indices are omitted"
            );
            (0..positions.len() / 3)
                .map(|triangle| {
                    let base = (triangle * 3) as u32;
                    [base, base + 1, base + 2]
                })
                .collect()
        }
    };

    let vertex_count = positions.len();
    for (index, triangle) in indices.iter().enumerate() {
        if triangle
            .iter()
            .any(|&vertex| vertex as usize >= vertex_count)
        {
            anyhow::bail!("triangle {index} has an index outside positions");
        }
        if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[2] == triangle[0] {
            anyhow::bail!("triangle {index} has repeated vertex indices");
        }
    }

    match params.get("up_axis") {
        None | Some(Value::Null) => {}
        Some(Value::String(axis)) if axis == "Z" => {}
        Some(Value::String(axis)) if axis == "Y" => {
            for point in &mut positions {
                let [x, y, z] = *point;
                *point = [x, -z, y];
            }
        }
        Some(_) => anyhow::bail!("up_axis must be \"Z\" or \"Y\""),
    }

    Ok(Geometry { positions, indices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn close(actual: &Value, expected: f64) {
        assert!(
            (actual.as_f64().unwrap() - expected).abs() < 1e-4,
            "{actual} != {expected}"
        );
    }

    fn close3(actual: &Value, expected: [f64; 3]) {
        let values = actual.as_array().unwrap();
        for (value, expected) in values.iter().zip(expected) {
            close(value, expected);
        }
    }

    fn cube() -> Object {
        let positions = vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let indices = vec![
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
        Object {
            name: "Cube".into(),
            geometry: Geometry { positions, indices },
            ..Default::default()
        }
    }

    fn object(positions: Vec<[f32; 3]>, indices: Vec<[u32; 3]>) -> Object {
        Object {
            name: "Test".into(),
            geometry: Geometry { positions, indices },
            ..Default::default()
        }
    }

    #[test]
    fn inspect_cube_in_world_space_matches_schema() {
        let mut obj = cube();
        obj.transform.location = [10.0, -2.0, 3.0];
        obj.transform.scale = [2.0, 2.0, 2.0];
        let value = inspect(&obj).unwrap();
        for key in [
            "object",
            "vertices",
            "triangles",
            "watertight",
            "non_manifold_edges",
            "boundary_edges",
            "connected_components",
            "genus",
            "signed_volume",
            "bbox",
        ] {
            assert!(value.get(key).is_some(), "missing {key}");
        }
        assert_eq!(value["object"], "Cube");
        assert_eq!(value["vertices"], 8);
        assert_eq!(value["triangles"], 12);
        assert_eq!(value["watertight"], true);
        assert_eq!(value["non_manifold_edges"], 0);
        assert_eq!(value["boundary_edges"], 0);
        assert_eq!(value["connected_components"], 1);
        assert_eq!(value["genus"], 0);
        close(&value["signed_volume"], 8.0);
        close3(&value["bbox"]["min"], [9.0, -3.0, 2.0]);
        close3(&value["bbox"]["max"], [11.0, -1.0, 4.0]);
    }

    #[test]
    fn inspect_reports_open_and_non_manifold_edges() {
        let open = object(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        );
        let value = inspect(&open).unwrap();
        assert_eq!(value["watertight"], false);
        assert_eq!(value["boundary_edges"], 3);
        assert_eq!(value["non_manifold_edges"], 0);
        assert_eq!(value["connected_components"], 1);
        assert_eq!(value["genus"], Value::Null);
        close(&value["signed_volume"], 0.0);

        let non_manifold = object(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
        );
        let value = inspect(&non_manifold).unwrap();
        assert_eq!(value["watertight"], false);
        assert_eq!(value["non_manifold_edges"], 1);
        assert_eq!(value["boundary_edges"], 6);
        assert_eq!(value["connected_components"], 1);
    }

    #[test]
    fn inspect_detects_winding_degeneracy_and_pinched_vertices() {
        let flipped = object(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        );
        let value = inspect(&flipped).unwrap();
        assert_eq!(value["boundary_edges"], 0);
        assert_eq!(value["non_manifold_edges"], 0);
        assert_eq!(value["watertight"], false);
        assert_eq!(value["genus"], Value::Null);

        let degenerate = object(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            vec![[0, 1, 2]],
        );
        let value = inspect(&degenerate).unwrap();
        assert_eq!(value["watertight"], false);
        close(&value["signed_volume"], 0.0);

        let pinched = object(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            vec![
                [0, 2, 1],
                [0, 1, 3],
                [0, 3, 2],
                [1, 2, 3],
                [0, 4, 5],
                [0, 6, 4],
                [0, 5, 6],
                [4, 6, 5],
            ],
        );
        let value = inspect(&pinched).unwrap();
        assert_eq!(value["boundary_edges"], 0);
        assert_eq!(value["non_manifold_edges"], 0);
        assert_eq!(value["connected_components"], 1);
        assert_eq!(value["watertight"], false);
        assert_eq!(value["genus"], Value::Null);
    }

    #[test]
    fn inspect_handles_empty_unused_and_invalid_geometry() {
        let empty = inspect(&Object::default()).unwrap();
        assert_eq!(empty["vertices"], 0);
        assert_eq!(empty["triangles"], 0);
        assert_eq!(empty["watertight"], false);
        assert_eq!(empty["connected_components"], 0);
        assert_eq!(empty["genus"], Value::Null);
        close3(&empty["bbox"]["min"], [0.0, 0.0, 0.0]);
        close3(&empty["bbox"]["max"], [0.0, 0.0, 0.0]);

        let mut unused = cube();
        unused.geometry.positions.push([0.0, 0.0, 0.0]);
        let value = inspect(&unused).unwrap();
        assert_eq!(value["vertices"], 9);
        assert_eq!(value["boundary_edges"], 0);
        assert_eq!(value["watertight"], false);

        let invalid = object(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 3]],
        );
        let value = inspect(&invalid).unwrap();
        assert_eq!(value["triangles"], 1);
        assert_eq!(value["connected_components"], 0);
        assert_eq!(value["boundary_edges"], 0);
        assert_eq!(value["watertight"], false);
    }

    #[test]
    fn from_buffers_accepts_flat_and_nested_buffers() {
        let expected_positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let flat = from_buffers(&json!({"positions": [0, 0, 0, 1, 0, 0, 0, 1, 0]})).unwrap();
        assert_eq!(flat.positions, expected_positions);
        assert_eq!(flat.indices, vec![[0, 1, 2]]);

        let mixed = from_buffers(&json!({
            "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "indices": [0, 1, 2]
        }))
        .unwrap();
        assert_eq!(mixed.positions, expected_positions);
        assert_eq!(mixed.indices, vec![[0, 1, 2]]);

        let nested = from_buffers(&json!({
            "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0],
            "indices": [[0, 1, 2]]
        }))
        .unwrap();
        assert_eq!(nested.positions, expected_positions);
        assert_eq!(nested.indices, vec![[0, 1, 2]]);
    }

    #[test]
    fn from_buffers_accepts_vertices_faces_triangles_and_polygons() {
        let quad = |payload: Value| {
            let geometry = from_buffers(&payload).unwrap();
            assert_eq!(geometry.positions.len(), 4);
            assert_eq!(geometry.indices, vec![[0, 1, 2], [0, 2, 3]]);
        };
        quad(json!({
            "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
            "faces": [[0, 1, 2, 3]]
        }));
        quad(json!({
            "vertices": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
            "faces": [0, 1, 2, 0, 2, 3]
        }));
        quad(json!({
            "positions": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
            "triangles": [[0, 1, 2], [0, 2, 3]]
        }));
        let objects = from_buffers(&json!({
            "positions": [[0.5, 1.5, 2.5], [1, 0, 0], [0, 1, 0]],
            "indices": [[0, 1, 2]]
        }))
        .unwrap();
        assert_eq!(objects.positions[0], [0.5, 1.5, 2.5]);
    }

    #[test]
    fn from_buffers_rotates_y_up_and_validates_inputs() {
        let rotated = from_buffers(&json!({
            "positions": [0, 0, 0, 1, 2, 3, 0, 1, 0],
            "indices": [[0, 1, 2]],
            "up_axis": "Y"
        }))
        .unwrap();
        assert_eq!(rotated.positions[0], [0.0, 0.0, 0.0]);
        assert_eq!(rotated.positions[1], [1.0, -3.0, 2.0]);
        assert_eq!(rotated.positions[2], [0.0, 0.0, 1.0]);

        let valid_positions = json!([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        for bad in [
            json!({"positions": []}),
            json!({"positions": [0, 0, 0, 1, 0]}),
            json!({"positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "indices": []}),
            json!({"positions": valid_positions, "indices": [0, 1, 3]}),
            json!({"positions": valid_positions, "indices": [0, 1, 1]}),
            json!({"positions": valid_positions, "indices": [0, 1, 1.5]}),
            json!({"positions": valid_positions, "indices": [0, 1, -1]}),
            json!({"positions": [1e300, 0, 0]}),
            json!({"positions": valid_positions, "up_axis": "X"}),
            json!({"vertices": [[0, 0, 0]], "faces": [[0, 0, 0]]}),
        ] {
            assert!(from_buffers(&bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn from_buffers_reports_fallback_for_unsupported_options() {
        for extra in [
            json!({"uvs": [[0, 0], [1, 0], [0, 1]]}),
            json!({"normals": [0, 0, 1]}),
            json!({"colors": [1, 1, 1]}),
            json!({"attributes": {}}),
            json!({"weights": [1, 1, 1]}),
            json!({"materials": ["skin"]}),
            json!({"future_option": true}),
        ] {
            let mut payload = json!({
                "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "indices": [[0, 1, 2]]
            });
            if let (Some(object), Value::Object(extra)) = (payload.as_object_mut(), extra) {
                object.extend(extra);
            }
            let error = from_buffers(&payload).unwrap_err();
            assert!(
                error.downcast_ref::<crate::FallbackRequired>().is_some(),
                "{error:?}"
            );
        }
    }
}
