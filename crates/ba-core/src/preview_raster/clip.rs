use super::*;
use draw::Triangle;

#[derive(Clone, Copy, Default)]
struct Vertex {
    p: Vec3,
    normal: Vec3,
    // True only for incoming edges of the authored polygon. Don't draw
    // tessellation diagonals, frustum edges or triangle-fan spokes.
    wire: bool,
}
fn clip(poly: &mut Vec<Vertex>, scratch: &mut Vec<Vertex>, distance: impl Fn(Vec3) -> f32) {
    let Some(mut a) = poly.last().copied() else {
        return;
    };

    let mut da = distance(a.p);
    scratch.clear();
    for &b in poly.iter() {
        let db = distance(b.p);
        if (da >= 0.) != (db >= 0.) {
            let t = da / (da - db);
            scratch.push(Vertex {
                p: a.p.lerp(b.p, t),
                normal: a.normal.lerp(b.normal, t),
                wire: da >= 0. && b.wire,
            });
        }
        if db >= 0. {
            scratch.push(b);
        }
        a = b;
        da = db;
    }
    std::mem::swap(poly, scratch);
}

pub(super) fn prepare(mesh: &Mesh, view: &View, s: &Settings) -> Result<Vec<Triangle>> {
    let positions: Vec<_> = mesh.positions.iter().map(|&p| view.transform(p)).collect();
    ensure!(
        positions.iter().all(|p| p.is_finite()),
        "projection overflow"
    );
    let normals = if s.shading == Shading::Smooth
        || (s.shading != Shading::Flat && mesh.faces.iter().any(|f| f.smooth))
    {
        mesh.normals()
            .into_iter()
            .map(|n| view.world_to_view.transform_vector3(n))
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let mut triangles = vec![];
    let mut indices = vec![];
    let mut poly = Vec::with_capacity(10);
    let mut scratch = Vec::with_capacity(10);
    for f in &mesh.faces {
        let count = f.corners.len();
        let normal = view
            .world_to_view
            .transform_vector3(f.area(&mesh.positions))
            .normalize_or_zero();
        let smooth = s.shading == Shading::Smooth || (s.shading != Shading::Flat && f.smooth);
        crate::triangulate::triangles(
            count,
            |i| mesh.positions[f.corners[i].vertex].to_array(),
            &mut indices,
        )?;
        for &tri in &indices {
            poly.clear();
            for (i, &j) in tri.iter().enumerate() {
                let v = f.corners[j].vertex;
                let prev = tri[(i + 2) % 3];
                let wire = (prev + 1) % count == j || (j + 1) % count == prev;
                poly.push(Vertex {
                    p: positions[v],
                    normal: if smooth { normals[v] } else { normal },
                    wire,
                });
            }
            clip(&mut poly, &mut scratch, |p| p.z - view.near);
            clip(&mut poly, &mut scratch, |p| view.far - p.z);
            for axis in 0..2 {
                clip(&mut poly, &mut scratch, |p| view.w(p) + p[axis]);
                clip(&mut poly, &mut scratch, |p| view.w(p) - p[axis]);
            }
            for j in 2..poly.len() {
                let corners = [poly[0], poly[j - 1], poly[j]];
                let xy = corners.map(|v| view.project(v.p));
                let z = corners.map(|v| if view.perspective { 1. / v.p.z } else { -v.p.z });
                let wire = [
                    corners[2].wire,
                    j + 1 == poly.len() && corners[0].wire,
                    j == 2 && corners[1].wire,
                ];
                let n = corners.map(|v| v.normal / view.w(v.p));
                if let Some(t) = Triangle::new(xy, z, n, wire, smooth, s) {
                    triangles.push(t);
                }
            }
        }
    }
    Ok(triangles)
}
