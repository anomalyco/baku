//! Native Blender-compatible icosphere, cone and grid primitives.
use crate::{Geometry, fallback, only};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

fn positive(p: &Value, key: &str, default: f32) -> Result<f32> {
    let value = match p.get(key) {
        Some(value) => value.as_f64().context("expected number")? as f32,
        None => default,
    };
    ensure!(value.is_finite() && value > 0.0, "expected positive {key}");
    Ok(value)
}

fn nonnegative(p: &Value, key: &str, default: f32) -> Result<f32> {
    let value = match p.get(key) {
        Some(value) => value.as_f64().context("expected number")? as f32,
        None => default,
    };
    ensure!(
        value.is_finite() && value >= 0.0,
        "expected non-negative {key}"
    );
    Ok(value)
}

fn count(
    p: &Value,
    key: &str,
    default: usize,
    range: std::ops::RangeInclusive<usize>,
) -> Result<usize> {
    let Some(value) = p.get(key) else {
        return Ok(default);
    };
    let n = value.as_u64().context("expected segment count")?;
    usize::try_from(n)
        .ok()
        .filter(|n| range.contains(n))
        .with_context(|| format!("invalid {key}"))
}

fn edge_midpoint(
    a: u32,
    b: u32,
    positions: &mut Vec<[f32; 3]>,
    cache: &mut BTreeMap<(u32, u32), u32>,
    radius: f32,
) -> u32 {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&index) = cache.get(&key) {
        return index;
    }
    let pa = positions[a as usize];
    let pb = positions[b as usize];
    let mut mid = [
        (pa[0] + pb[0]) * 0.5,
        (pa[1] + pb[1]) * 0.5,
        (pa[2] + pb[2]) * 0.5,
    ];
    let length = (mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]).sqrt();
    mid[0] = mid[0] / length * radius;
    mid[1] = mid[1] / length * radius;
    mid[2] = mid[2] / length * radius;
    let index = positions.len() as u32;
    positions.push(mid);
    cache.insert(key, index);
    index
}

fn ico_sphere(p: &Value) -> Result<Geometry> {
    let subdivisions = count(p, "subdivisions", 2, 1..=usize::MAX)?;
    let triangles = u32::try_from(subdivisions)
        .ok()
        .and_then(|subdiv| 4u64.checked_pow(subdiv))
        .and_then(|base| 20u64.checked_mul(base));
    ensure!(
        triangles.is_some_and(|count| count <= u64::from(u32::MAX)),
        "icosphere subdivisions exceed the u32 index range"
    );
    let radius = positive(p, "radius", 1.0)?;
    let z = 1.0_f32 / 5.0_f32.sqrt();
    let ring_radius = 2.0 * z;
    let step = std::f32::consts::TAU / 5.0;
    let mut positions = Vec::with_capacity(12);
    positions.push([0.0, 0.0, -radius]);
    for i in 0..5 {
        let angle = -0.5 * step - step * i as f32;
        let (sin, cos) = angle.sin_cos();
        positions.push([
            ring_radius * cos * radius,
            ring_radius * sin * radius,
            -z * radius,
        ]);
    }
    for i in 0..5 {
        let angle = -step - step * i as f32;
        let (sin, cos) = angle.sin_cos();
        positions.push([
            ring_radius * cos * radius,
            ring_radius * sin * radius,
            z * radius,
        ]);
    }
    positions.push([0.0, 0.0, radius]);
    let mut faces = vec![
        [0, 1, 2],
        [1, 0, 5],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 5],
        [1, 5, 10],
        [2, 1, 6],
        [3, 2, 7],
        [4, 3, 8],
        [5, 4, 9],
        [1, 10, 6],
        [2, 6, 7],
        [3, 7, 8],
        [4, 8, 9],
        [5, 9, 10],
        [6, 10, 11],
        [7, 6, 11],
        [8, 7, 11],
        [9, 8, 11],
        [10, 9, 11],
    ];
    for _ in 1..subdivisions {
        let mut cache = BTreeMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for &[a, b, c] in &faces {
            let ab = edge_midpoint(a, b, &mut positions, &mut cache, radius);
            let bc = edge_midpoint(b, c, &mut positions, &mut cache, radius);
            let ca = edge_midpoint(c, a, &mut positions, &mut cache, radius);
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    Ok(Geometry {
        positions,
        indices: faces,
    })
}

#[derive(Clone, Copy)]
enum Fill {
    Ngon,
    Trifan,
    Nothing,
}

fn fill_type(p: &Value) -> Result<Fill> {
    let Some(value) = p.get("end_fill_type") else {
        return Ok(Fill::Ngon);
    };
    match value.as_str().context("expected end_fill_type string")? {
        "NGON" => Ok(Fill::Ngon),
        "TRIFAN" => Ok(Fill::Trifan),
        "NOTHING" => Ok(Fill::Nothing),
        other => Err(fallback(format!("unsupported end_fill_type: {other}"))),
    }
}

fn push_ring(positions: &mut Vec<[f32; 3]>, n: usize, radius: f32, z: f32) -> u32 {
    let start = positions.len() as u32;
    for i in 0..n {
        let angle = std::f32::consts::TAU * i as f32 / n as f32;
        let (sin, cos) = angle.sin_cos();
        positions.push([radius * cos, radius * sin, z]);
    }
    start
}

fn cone(p: &Value) -> Result<Geometry> {
    let n = if p.get("vertices").is_some() {
        count(p, "vertices", 32, 3..=usize::MAX)?
    } else {
        count(p, "segments", 32, 3..=usize::MAX)?
    };
    let vertex_capacity = n
        .checked_mul(2)
        .and_then(|count| count.checked_add(2))
        .filter(|&count| count <= u32::MAX as usize)
        .context("cone vertex count exceeds the u32 index range")?;
    let index_capacity = n
        .checked_mul(4)
        .filter(|&count| count <= u32::MAX as usize)
        .context("cone index count exceeds the u32 index range")?;
    let radius1 = if p.get("radius1").is_some() {
        nonnegative(p, "radius1", 1.0)?
    } else {
        nonnegative(p, "radius", 1.0)?
    };
    let radius2 = nonnegative(p, "radius2", 0.0)?;
    ensure!(
        radius1 > 0.0 || radius2 > 0.0,
        "cone requires a positive radius"
    );
    let depth = positive(p, "depth", 2.0)?;
    let fill = fill_type(p)?;
    let half = depth * 0.5;
    let bottom_ring = radius1 > 0.0;
    let top_ring = radius2 > 0.0;
    let mut positions = Vec::with_capacity(vertex_capacity);
    let bottom_start = positions.len() as u32;
    if bottom_ring {
        push_ring(&mut positions, n, radius1, -half);
    } else {
        positions.push([0.0, 0.0, -half]);
    }
    let top_start = positions.len() as u32;
    if top_ring {
        push_ring(&mut positions, n, radius2, half);
    } else {
        positions.push([0.0, 0.0, half]);
    }
    let bottom = |i: usize| -> u32 {
        if bottom_ring {
            bottom_start + i as u32
        } else {
            bottom_start
        }
    };
    let top = |i: usize| -> u32 {
        if top_ring {
            top_start + i as u32
        } else {
            top_start
        }
    };
    let mut indices = Vec::with_capacity(index_capacity);
    for i in 0..n {
        let j = (i + 1) % n;
        let bi = bottom(i);
        let bj = bottom(j);
        let ti = top(i);
        let tj = top(j);
        match (bottom_ring, top_ring) {
            (true, true) => {
                indices.push([bi, bj, tj]);
                indices.push([bi, tj, ti]);
            }
            (true, false) => indices.push([bi, bj, ti]),
            (false, true) => indices.push([bi, tj, ti]),
            (false, false) => unreachable!("cone radii checked"),
        }
    }
    match fill {
        Fill::Ngon => {
            if bottom_ring {
                for i in 1..n - 1 {
                    indices.push([bottom(0), bottom(i + 1), bottom(i)]);
                }
            }
            if top_ring {
                for i in 1..n - 1 {
                    indices.push([top(0), top(i), top(i + 1)]);
                }
            }
        }
        Fill::Trifan => {
            if bottom_ring {
                let center = positions.len() as u32;
                positions.push([0.0, 0.0, -half]);
                for i in 0..n {
                    indices.push([center, bottom((i + 1) % n), bottom(i)]);
                }
            }
            if top_ring {
                let center = positions.len() as u32;
                positions.push([0.0, 0.0, half]);
                for i in 0..n {
                    indices.push([center, top(i), top((i + 1) % n)]);
                }
            }
        }
        Fill::Nothing => {}
    }
    Ok(Geometry { positions, indices })
}

fn grid(p: &Value) -> Result<Geometry> {
    let nx = count(p, "x_subdivisions", 10, 1..=usize::MAX)?;
    let ny = count(p, "y_subdivisions", 10, 1..=usize::MAX)?;
    let size = positive(p, "size", 2.0)?;
    let cols = nx.checked_add(1).context("grid row count overflow")?;
    let rows = ny.checked_add(1).context("grid row count overflow")?;
    let vertex_count = cols
        .checked_mul(rows)
        .filter(|&count| count <= u32::MAX as usize)
        .context("grid vertex count exceeds the u32 index range")?;
    let index_count = nx
        .checked_mul(ny)
        .and_then(|count| count.checked_mul(2))
        .filter(|&count| count <= u32::MAX as usize)
        .context("grid index count exceeds the u32 index range")?;
    let half = size * 0.5;
    let nx_u32 = u32::try_from(nx).context("grid subdivision count exceeds u32 range")?;
    let ny_u32 = u32::try_from(ny).context("grid subdivision count exceeds u32 range")?;
    let mut positions = Vec::with_capacity(vertex_count);
    for y in 0..=ny {
        let fy = -half + size * y as f32 / ny as f32;
        for x in 0..=nx {
            let fx = -half + size * x as f32 / nx as f32;
            positions.push([fx, fy, 0.0]);
        }
    }
    let row = u32::try_from(cols).context("grid row count exceeds u32 range")?;
    let mut indices = Vec::with_capacity(index_count);
    for y in 0..ny_u32 {
        for x in 0..nx_u32 {
            let a = y * row + x;
            let b = a + 1;
            let c = a + row + 1;
            let d = a + row;
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }
    Ok(Geometry { positions, indices })
}

fn spherical_uv(point: [f32; 3]) -> [f32; 2] {
    let [x, y, z] = point;
    let length = (x * x + y * y + z * z).sqrt();
    if length <= 1e-12 {
        return [0.5, 0.5];
    }
    let u = (y.atan2(x) / std::f32::consts::TAU + 0.5).clamp(0.0, 1.0);
    let v = (0.5 + (z / length).clamp(-1.0, 1.0).asin() / std::f32::consts::PI).clamp(0.0, 1.0);
    [u, v]
}

fn box_uvs(g: &Geometry) -> Vec<[f32; 2]> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &g.positions {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    let span = [
        (hi[0] - lo[0]).max(1e-12),
        (hi[1] - lo[1]).max(1e-12),
        (hi[2] - lo[2]).max(1e-12),
    ];
    g.indices
        .iter()
        .flatten()
        .map(|&index| {
            let p = g.positions[index as usize];
            [
                ((p[0] - lo[0]) / span[0]).clamp(0.0, 1.0),
                ((p[1] - lo[1]) / span[1]).clamp(0.0, 1.0),
            ]
        })
        .collect()
}

pub fn primitive_uvs(cmd: &str, p: &Value, g: &Geometry) -> Option<Vec<[f32; 2]>> {
    match cmd {
        "mesh.primitive_grid_add" => {
            let nx = p.get("x_subdivisions").and_then(Value::as_u64).unwrap_or(10) as f32;
            let ny = p.get("y_subdivisions").and_then(Value::as_u64).unwrap_or(10) as f32;
            let size = p.get("size").and_then(Value::as_f64).unwrap_or(2.0) as f32;
            let half = size * 0.5;
            Some(
                g.indices
                    .iter()
                    .flatten()
                    .map(|&index| {
                        let point = g.positions[index as usize];
                        [
                            ((point[0] + half) / size * nx / nx.max(1.0)).clamp(0.0, 1.0),
                            ((point[1] + half) / size * ny / ny.max(1.0)).clamp(0.0, 1.0),
                        ]
                    })
                    .collect(),
            )
        }
        "mesh.primitive_ico_sphere_add" => Some(
            g.indices
                .iter()
                .flatten()
                .map(|&index| spherical_uv(g.positions[index as usize]))
                .collect(),
        ),
        "mesh.primitive_cone_add" => Some(
            g.indices
                .iter()
                .flatten()
                .map(|&index| {
                    let point = g.positions[index as usize];
                    let angle = point[1].atan2(point[0]) / std::f32::consts::TAU + 0.5;
                    let z = g
                        .positions
                        .iter()
                        .map(|p| p[2])
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), value| {
                            (lo.min(value), hi.max(value))
                        });
                    let span = (z.1 - z.0).max(1e-12);
                    [angle.clamp(0.0, 1.0), ((point[2] - z.0) / span).clamp(0.0, 1.0)]
                })
                .collect(),
        ),
        _ => Some(box_uvs(g)),
    }
}

pub fn primitive(cmd: &str, p: &Value) -> Result<(&'static str, Geometry)> {
    let keys: &[&str] = match cmd {
        "mesh.primitive_ico_sphere_add" => &[
            "name",
            "location",
            "rotation",
            "rotation_euler",
            "scale",
            "material",
            "calc_uvs",
            "radius",
            "subdivisions",
        ],
        "mesh.primitive_cone_add" => &[
            "name",
            "location",
            "rotation",
            "rotation_euler",
            "scale",
            "material",
            "calc_uvs",
            "radius1",
            "radius2",
            "radius",
            "depth",
            "vertices",
            "segments",
            "end_fill_type",
        ],
        "mesh.primitive_grid_add" => &[
            "name",
            "location",
            "rotation",
            "rotation_euler",
            "scale",
            "material",
            "calc_uvs",
            "size",
            "x_subdivisions",
            "y_subdivisions",
        ],
        _ => return Err(fallback(cmd)),
    };
    only(p, keys)?;
    match cmd {
        "mesh.primitive_ico_sphere_add" => Ok(("Icosphere", ico_sphere(p)?)),
        "mesh.primitive_cone_add" => Ok(("Cone", cone(p)?)),
        "mesh.primitive_grid_add" => Ok(("Grid", grid(p)?)),
        _ => unreachable!("command checked above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }

    fn bounds(g: &Geometry) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &g.positions {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            min[2] = min[2].min(p[2]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
            max[2] = max[2].max(p[2]);
        }
        (min, max)
    }

    fn volume(g: &Geometry) -> f64 {
        g.indices
            .iter()
            .map(|tri| {
                let v = |i: u32| {
                    let p = g.positions[i as usize];
                    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
                };
                let (a, b, c) = (v(tri[0]), v(tri[1]), v(tri[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    fn assert_closed_outward(g: &Geometry) {
        let mut edges = BTreeMap::<(u32, u32), (i32, usize)>::new();
        for tri in &g.indices {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                assert!(a != b);
                assert!((a as usize) < g.positions.len() && (b as usize) < g.positions.len());
                let entry = edges.entry((a.min(b), a.max(b))).or_default();
                entry.0 += if a < b { 1 } else { -1 };
                entry.1 += 1;
            }
        }
        assert!(
            edges
                .values()
                .all(|&(balance, count)| balance == 0 && count == 2),
            "mesh is not closed and consistently wound"
        );
        assert!(volume(g) > 0.0, "mesh is inward or degenerate");
    }

    #[test]
    fn ico_sphere_defaults_match_blender() {
        let (name, g) = primitive("mesh.primitive_ico_sphere_add", &json!({})).unwrap();
        assert_eq!(name, "Icosphere");
        assert_eq!(g.positions.len(), 42);
        assert_eq!(g.indices.len(), 80);
        assert_closed_outward(&g);
        let (min, max) = bounds(&g);
        close(min[2], -1.0);
        close(max[2], 1.0);
        for p in &g.positions {
            let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            close(radius, 1.0);
            for coordinate in p {
                assert!(*coordinate >= -1.0 - 1e-6 && *coordinate <= 1.0 + 1e-6);
            }
        }
        assert!(g.positions.contains(&[0.0, 0.0, 1.0]));
        assert!(g.positions.contains(&[0.0, 0.0, -1.0]));
    }

    #[test]
    fn ico_sphere_options_scale_subdivisions_and_radius() {
        let (_, g) = primitive(
            "mesh.primitive_ico_sphere_add",
            &json!({"subdivisions": 1, "radius": 2.5}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 12);
        assert_eq!(g.indices.len(), 20);
        assert_closed_outward(&g);
        let (min, max) = bounds(&g);
        close(min[2], -2.5);
        close(max[2], 2.5);
        for p in &g.positions {
            let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            close(radius, 2.5);
        }
        let (_, g) =
            primitive("mesh.primitive_ico_sphere_add", &json!({"subdivisions": 3})).unwrap();
        assert_eq!(g.positions.len(), 162);
        assert_eq!(g.indices.len(), 320);
        assert_closed_outward(&g);
    }

    #[test]
    fn cone_defaults_match_blender() {
        let (name, g) = primitive("mesh.primitive_cone_add", &json!({})).unwrap();
        assert_eq!(name, "Cone");
        assert_eq!(g.positions.len(), 33);
        assert_eq!(g.indices.len(), 62);
        assert_closed_outward(&g);
        let (min, max) = bounds(&g);
        assert!(min[0] >= -1.0 - 1e-6 && max[0] <= 1.0 + 1e-6);
        assert!(min[1] >= -1.0 - 1e-6 && max[1] <= 1.0 + 1e-6);
        close(min[2], -1.0);
        close(max[2], 1.0);
        assert!(g.positions.contains(&[1.0, 0.0, -1.0]));
        assert!(g.positions.contains(&[0.0, 0.0, 1.0]));
        let area = 16.0 * (std::f64::consts::PI / 16.0).sin();
        assert!((volume(&g) - area * 2.0 / 3.0).abs() < 1e-3);
    }

    #[test]
    fn cone_options_build_frustum_and_inverted_cone() {
        let (_, g) = primitive(
            "mesh.primitive_cone_add",
            &json!({"vertices": 4, "radius1": 2.0, "radius2": 1.0, "depth": 4.0}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 8);
        assert_eq!(g.indices.len(), 12);
        assert_closed_outward(&g);
        let (min, max) = bounds(&g);
        close(min[2], -2.0);
        close(max[2], 2.0);
        assert!((volume(&g) - 56.0 / 3.0).abs() < 1e-3);

        let (_, g) = primitive(
            "mesh.primitive_cone_add",
            &json!({"vertices": 8, "radius1": 0.0, "radius2": 1.5, "depth": 1.0}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 9);
        assert_eq!(g.indices.len(), 14);
        assert_closed_outward(&g);
        let (min, max) = bounds(&g);
        close(min[2], -0.5);
        close(max[2], 0.5);

        let (_, g) = primitive(
            "mesh.primitive_cone_add",
            &json!({"radius": 2.0, "segments": 6}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 7);
        assert_eq!(g.indices.len(), 10);
        assert_closed_outward(&g);
        let (min, max) = bounds(&g);
        close(min[2], -1.0);
        close(max[2], 1.0);
        assert!(max[0] <= 2.0 + 1e-6 && min[0] >= -2.0 - 1e-6);
    }

    #[test]
    fn cone_cap_fill_modes_match_blender() {
        let (_, g) = primitive(
            "mesh.primitive_cone_add",
            &json!({"vertices": 4, "end_fill_type": "TRIFAN"}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 6);
        assert_eq!(g.indices.len(), 8);
        assert_closed_outward(&g);

        let (_, g) = primitive(
            "mesh.primitive_cone_add",
            &json!({"vertices": 4, "end_fill_type": "NOTHING"}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 5);
        assert_eq!(g.indices.len(), 4);
    }

    fn assert_flat_up(g: &Geometry) {
        for tri in &g.indices {
            let a = g.positions[tri[0] as usize];
            let b = g.positions[tri[1] as usize];
            let c = g.positions[tri[2] as usize];
            let normal_z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(normal_z > 0.0, "grid normal is not +Z");
            assert_eq!(a[2], 0.0);
        }
    }

    #[test]
    fn grid_defaults_match_blender() {
        let (name, g) = primitive("mesh.primitive_grid_add", &json!({})).unwrap();
        assert_eq!(name, "Grid");
        assert_eq!(g.positions.len(), 121);
        assert_eq!(g.indices.len(), 200);
        let (min, max) = bounds(&g);
        close(min[0], -1.0);
        close(min[1], -1.0);
        close(min[2], 0.0);
        close(max[0], 1.0);
        close(max[1], 1.0);
        close(max[2], 0.0);
        assert_eq!(g.positions[0], [-1.0, -1.0, 0.0]);
        assert_eq!(g.positions[120], [1.0, 1.0, 0.0]);
        assert_flat_up(&g);
    }

    #[test]
    fn grid_options_respect_subdivisions_and_size() {
        let (_, g) = primitive(
            "mesh.primitive_grid_add",
            &json!({"x_subdivisions": 2, "y_subdivisions": 3, "size": 4.0}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 12);
        assert_eq!(g.indices.len(), 12);
        let (min, max) = bounds(&g);
        close(min[0], -2.0);
        close(min[1], -2.0);
        close(min[2], 0.0);
        close(max[0], 2.0);
        close(max[1], 2.0);
        close(max[2], 0.0);
        assert_flat_up(&g);

        let (_, g) = primitive(
            "mesh.primitive_grid_add",
            &json!({"x_subdivisions": 1, "y_subdivisions": 1}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 4);
        assert_eq!(g.indices.len(), 2);
        assert_flat_up(&g);
    }

    #[test]
    fn grid_and_cone_accept_resolution_above_previous_caps() {
        let (_, g) = primitive(
            "mesh.primitive_grid_add",
            &json!({"x_subdivisions": 5000, "y_subdivisions": 1}),
        )
        .unwrap();
        assert_eq!(g.positions.len(), 5001 * 2);
        assert_eq!(g.indices.len(), 5000 * 2);

        let (_, cone) = primitive(
            "mesh.primitive_cone_add",
            &json!({
                "vertices": 2050,
                "radius1": 1.0,
                "radius2": 0.5,
                "depth": 1.0,
                "end_fill_type": "NGON",
            }),
        )
        .unwrap();
        assert_eq!(cone.positions.len(), 2 * 2050);
        assert_eq!(cone.indices.len(), 2 * 2050 + 2 * (2050 - 2));

        assert!(primitive(
            "mesh.primitive_grid_add",
            &json!({"x_subdivisions": u64::MAX, "y_subdivisions": 1})
        )
        .is_err());
        assert!(primitive(
            "mesh.primitive_ico_sphere_add",
            &json!({"subdivisions": 20})
        )
        .is_err());
    }

    #[test]
    fn invalid_options_and_shapes_fall_back() {
        for cmd in [
            "mesh.primitive_ico_sphere_add",
            "mesh.primitive_cone_add",
            "mesh.primitive_grid_add",
        ] {
            let err = primitive(cmd, &json!({"bogus": true})).unwrap_err();
            assert!(
                err.downcast_ref::<crate::FallbackRequired>().is_some(),
                "{cmd}: {err}"
            );
        }
        for (cmd, p) in [
            ("mesh.primitive_ico_sphere_add", json!({"subdivisions": 0})),
            ("mesh.primitive_ico_sphere_add", json!({"subdivisions": 20})),
            ("mesh.primitive_ico_sphere_add", json!({"radius": 0.0})),
            ("mesh.primitive_cone_add", json!({"vertices": 2})),
            ("mesh.primitive_cone_add", json!({"radius1": 0.0})),
            ("mesh.primitive_cone_add", json!({"depth": 0.0})),
            ("mesh.primitive_cone_add", json!({"end_fill_type": "BAD"})),
            ("mesh.primitive_grid_add", json!({"x_subdivisions": 0})),
            ("mesh.primitive_grid_add", json!({"y_subdivisions": 0})),
            ("mesh.primitive_grid_add", json!({"size": 0.0})),
        ] {
            assert!(primitive(cmd, &p).is_err(), "{cmd} {p}");
        }
        let err = primitive("mesh.primitive_monkey_add", &json!({})).unwrap_err();
        assert!(err.downcast_ref::<crate::FallbackRequired>().is_some());
    }
}
