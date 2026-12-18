//! Immutable contact geometry for the precipitation pass.
use super::SurfaceDrops;
use crate::collider::mesh_bvh;
use glam::Vec3;

/// Binding 8 in surface_contact.wgsl. The analytic case needs only 1/R;
/// all other plane and cylinder parameters are already in the rain uniform.
pub(super) fn geometry(c: &SurfaceDrops) -> Vec<[f32; 4]> {
    let Some(chart) = &c.chart else {
        return vec![[c.curvature / c.width_m, 0., 0., 0.]];
    };

    // Keep the original triangle index as a cell address plus a side bit.
    // Both triangles wind U cross V, split along 00 -> 11 as in chart().
    let [nx, ny] = chart.resolution;
    let mut triangles = Vec::with_capacity((2 * (nx - 1) * (ny - 1)) as usize);
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let i = x + y * nx;
            triangles.push([i, i + 1, i + nx + 1]);
            triangles.push([i, i + nx + 1, i + nx]);
        }
    }

    // Reuse the collider's stackless preorder tree. Absolute row indices
    // (including the one-past-end link) fit exactly in f32: at most 40961.
    let nodes = mesh_bvh(&chart.points, &triangles);
    let end = 1 + 5 * nodes.len();
    let mut rows = Vec::with_capacity(end);
    rows.push([0., end as f32, (nx - 1) as f32, (ny - 1) as f32]);
    for node in nodes {
        rows.push(node.lo.extend((1 + 5 * node.end) as f32).to_array());
        rows.push(node.hi.extend(node.tri as f32).to_array());
        let [a, b, c] = triangles[node.tri as usize].map(|i| Vec3::from(chart.points[i as usize]));
        // Store the plane normal in the three free lanes. Scaling its largest
        // component to one preserves the floor's exact time on a flat chart.
        let n = if node.tri & 1 == 0 {
            (b - a).cross(c - b)
        } else {
            (b - c).cross(c - a)
        };
        let n = n / n.abs().max_element();
        rows.push(a.extend(n.x).to_array());
        rows.push(b.extend(n.y).to_array());
        rows.push(c.extend(n.z).to_array());
    }
    rows
}
