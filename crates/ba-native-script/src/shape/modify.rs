//! Thicken a mesh by offsetting each vertex against its incident face
//! planes. Closing only the boundary halfedges leaves a continuous rim.
use super::{bounds, check_size, count, flag, positive};
use crate::Geometry;
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Vec3};
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) fn apply(g: &Geometry, kind: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    if kind == "subsurf" {
        let levels = count(&a[0], 1, 0, 6, "levels")?;
        return crate::modifiers::subdivide(g, levels as u32);
    }
    let thickness = positive(&a[0], "thickness")?;
    let open = kind == "shell" && flag(&o["openTop"], true, "openTop")?;
    let (lo, hi) = bounds(g);
    let extent = hi - lo;
    if kind == "shell" {
        ensure!(
            thickness * 2. < extent.x.min(extent.y)
                && thickness * (if open { 1. } else { 2. }) < extent.z,
            "reduce thickness below half the shell width and depth"
        );
    }
    let tolerance = extent.z * 1e-6;
    let top = |i: u32| g.positions[i as usize][2] >= hi.z - tolerance;
    let planar = open && g.indices.iter().any(|t| t.iter().copied().all(top));
    let mut edges = BTreeMap::new();
    let mut planes = vec![(DMat3::ZERO, DVec3::ZERO); g.positions.len()];
    let mut faces = Vec::new();
    let mut normals = Vec::new();
    for &face in &g.indices {
        let [a, b, c] = face.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
        let Some(n) = (b - a).cross(c - a).try_normalize() else {
            anyhow::bail!("remove degenerate triangles before thickening")
        };
        if open
            && (if planar {
                face.iter().copied().all(top)
            } else {
                n.z > 0. && face.iter().copied().any(top)
            })
        {
            continue;
        }
        faces.push(face);
        normals.push(n);
        for j in 0..3 {
            let (x, y) = (face[j], face[(j + 1) % 3]);
            let entry = edges.entry((x.min(y), x.max(y))).or_insert((x, y, 0));
            entry.2 += 1;
            ensure!(entry.2 <= 2, "use a manifold surface for thickening");
            let (lhs, rhs) = &mut planes[x as usize];
            *lhs += DMat3::from_cols(n * n.x, n * n.y, n * n.z);
            *rhs += n;
        }
    }
    ensure!(!faces.is_empty(), "use solidify(t) for a flat surface");
    let boundary = edges.values().filter(|e| e.2 == 1).count();
    let layer = planes.iter().filter(|(m, _)| *m != DMat3::ZERO).count();
    check_size(layer * 2, faces.len() * 2 + boundary * 2)?;
    let mut remap = vec![0; planes.len()];
    let mut positions = vec![[0.; 3]; 2 * layer];
    let mut i = 0;
    for (idx, (lhs, rhs)) in planes.into_iter().enumerate() {
        if lhs == DMat3::ZERO {
            continue;
        }
        remap[idx] = i as u32;
        // Tikhonov regularization keeps the tangent displacement zero for
        // rank-deficient neighborhoods (flat faces and straight edges).
        let shift = (lhs + DMat3::IDENTITY * 1e-8).inverse() * rhs;
        ensure!(
            shift.is_finite() && shift.length() <= 50.,
            "round sharp folds before thickening"
        );
        let p = Vec3::from_array(g.positions[idx]).as_dvec3();
        positions[i] = g.positions[idx];
        positions[i + layer] = (p - shift * thickness as f64).as_vec3().to_array();
        ensure!(
            positions[i] != positions[i + layer],
            "increase thickness above coordinate precision"
        );
        i += 1;
    }
    let layer = layer as u32;
    let mut indices = Vec::with_capacity(faces.len() * 2 + boundary * 2);
    let mut inner = Geometry {
        positions,
        indices: Vec::with_capacity(faces.len()),
    };
    for face in faces {
        let [a, b, c] = face.map(|v| remap[v as usize]);
        indices.push([a, b, c]);
        inner.indices.push([a + layer, b + layer, c + layer]);
    }
    // Check orientation before reversing the inner surface. A near-tangent
    // planar diagonal can be repaired; a folded radius must be rejected.
    super::edges::retessellate(&mut inner, &normals)
        .context("reduce thickness below the local corner radius to avoid folding an inner wall")?;
    let positions = inner.positions;
    indices.extend(inner.indices.into_iter().map(|[a, b, c]| [c, b, a]));
    for (x, y, count) in edges.into_values() {
        if count == 1 {
            let (a, b) = (remap[x as usize], remap[y as usize]);
            indices.extend([[a, a + layer, b + layer], [a, b + layer, b]]);
        }
    }
    let out = Geometry { positions, indices };
    super::require_solid(out, "reduce thickness or remove self-intersections")
}
