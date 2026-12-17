//! Blender's BLI_space_transform_from_matrices, including the evaluation
//! order. Transposing the reverse rotation and subtracting its translation
//! loses enough precision to select a different sheet at the medial axis.
use glam::{Mat2, Mat4, Vec4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetSpace {
    pub(super) to_target: Mat4,
    pub(super) to_mesh: Mat4,
    // Relative translations alone can be tiny after cancellation.
    pub(super) world_magnitude: f32,
}

impl TargetSpace {
    pub fn from_world(mesh: Mat4, target: Mat4) -> Self {
        let inv = inverse(target);
        let column =
            |c: Vec4| (inv.x_axis * c.x + inv.y_axis * c.y) + (inv.z_axis * c.z + inv.w_axis * c.w);
        let to_target = Mat4::from_cols(
            column(mesh.x_axis),
            column(mesh.y_axis),
            column(mesh.z_axis),
            column(mesh.w_axis),
        );
        Self {
            to_target,
            to_mesh: inverse(to_target),
            world_magnitude: mesh.w_axis.abs().max(target.w_axis.abs()).max_element(),
        }
    }
}

impl From<Mat4> for TargetSpace {
    fn from(to_mesh: Mat4) -> Self {
        Self {
            world_magnitude: 0.,
            to_target: inverse(to_mesh),
            to_mesh,
        }
    }
}

// Eigen's vectorized size-4 inverse uses 2x2 block adjugates. Work on the
// transpose so the block rows follow the column-major input in memory.
fn inverse(m: Mat4) -> Mat4 {
    let block = |x: f32, y: f32, z: f32, w: f32| Mat2::from_cols_array(&[x, z, y, w]);
    let [x, y, z, w] = m.to_cols_array_2d();
    let a = block(x[0], x[1], y[0], y[1]);
    let b = block(x[2], x[3], y[2], y[3]);
    let c = block(z[0], z[1], w[0], w[1]);
    let d = block(z[2], z[3], w[2], w[3]);
    let adj = |v: Mat2| block(v.y_axis.y, -v.y_axis.x, -v.x_axis.y, v.x_axis.x);
    let ab = adj(a) * b;
    let dc = adj(d) * c;
    let [da, db, dc_det, dd] = [a, b, c, d].map(|v| v.determinant());
    let trace = (dc.x_axis.x * ab.x_axis.x + dc.y_axis.x * ab.x_axis.y)
        + (dc.x_axis.y * ab.y_axis.x + dc.y_axis.y * ab.y_axis.y);
    let scale = (da * dd + db * dc_det - trace).recip();
    let ia = adj(a * dd - b * dc) * scale;
    let ib = adj(c * db - d * adj(ab)) * scale;
    let ic = adj(b * dc_det - a * adj(dc)) * scale;
    let id = adj(d * da - c * ab) * scale;
    let row = |l: Mat2, r: Mat2, i| Vec4::new(l.x_axis[i], l.y_axis[i], r.x_axis[i], r.y_axis[i]);
    Mat4::from_cols(
        row(ia, ib, 0),
        row(ia, ib, 1),
        row(ic, id, 0),
        row(ic, id, 1),
    )
}

#[test]
fn bli_space_transform_rounding() {
    // A real medial-axis query. Computing mesh^-1 * target then transposing
    // the rotation changes the nearest surface by 12 mm on this pose.
    let f = f32::from_bits;
    let mut mesh = Mat4::from_scale(glam::Vec3::splat(f(0x3f8a6057)));
    mesh.w_axis = Vec4::new(f(0x37c2977a), f(0x3e06dbd0), f(0x3c31d780), 1.);
    let target = Mat4::from_cols(
        Vec4::new(f(0x3f8321d0), f(0xbeb0be4a), 0., 0.),
        Vec4::new(f(0x3eb0be4a), f(0x3f8321d0), 0., 0.),
        mesh.z_axis,
        Vec4::new(f(0x3d2c5720), f(0x3dff94f8), f(0x3c31d780), 1.),
    );
    let space = TargetSpace::from_world(mesh, target);
    let affine = |m: Mat4| [m.x_axis.x, m.x_axis.y, m.w_axis.x, m.w_axis.y].map(f32::to_bits);
    // Captured BLI_space_transform_from_matrices results, not a tolerance.
    assert_eq!(
        affine(space.to_target),
        [0x3f729911, 0x3ea37d6f, 0xbd1f56a8, 0xbbd0c1c0]
    );
    assert_eq!(
        affine(space.to_mesh),
        [0x3f729913, 0xbea37d70, 0x3d1f544b, 0xbbd13507]
    );
}
