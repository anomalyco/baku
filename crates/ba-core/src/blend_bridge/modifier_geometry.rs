//! Coordinate transforms and fit-length planning for saved modifier stacks.
//! These helpers stay pure so modifier decoding can reject singular or
//! non-finite reference transforms before any geometry work is allocated.
use ba_blend::mesh::Mesh as BlendMesh;
use glam::{Mat4, Vec3, Vec4};

const FIT_LENGTH_EPSILON: f32 = 1e-6;
const MAX_ARRAY_VERTICES: usize = 1 << 26;

fn affine(matrix: Mat4) -> Option<Mat4> {
    if !matrix.is_finite() || !matrix.row(3).abs_diff_eq(Vec4::W, 1e-4) {
        return None;
    }
    Some(matrix)
}

fn invert(matrix: Mat4) -> Option<Mat4> {
    let matrix = affine(matrix)?;
    let determinant = matrix.determinant();
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let inverse = matrix.inverse();
    (inverse.is_finite() && affine(inverse).is_some()).then_some(inverse)
}

/// Array object offset is relative to the modified object's own space.
pub(super) fn object_offset_matrix(target_world: Mat4, offset_world: Mat4) -> Option<Mat4> {
    let relative = invert(target_world)? * affine(offset_world)?;
    affine(relative)
}

/// Blender mirrors in the reference object's space: inverse of the transform
/// from object space to mirror space, axis flip, then back to object space.
pub(super) fn mirror_axis_matrix(
    target_world: Mat4,
    mirror_world: Mat4,
    axis: usize,
) -> Option<Mat4> {
    let tmp = invert(mirror_world)? * affine(target_world)?;
    let itmp = invert(tmp)?;
    let mut flip = Mat4::IDENTITY;
    match axis {
        0 => flip.x_axis.x = -1.0,
        1 => flip.y_axis.y = -1.0,
        2 => flip.z_axis.z = -1.0,
        _ => return None,
    }
    affine(itmp * flip * tmp)
}

/// True when the conjugated transform is just the local-coordinate sign flip
/// already represented by the built-in Mirror modifier.
pub(super) fn is_axis_flip(matrix: Mat4, axes: [bool; 3]) -> bool {
    let mut expected = Mat4::IDENTITY;
    if axes[0] {
        expected.x_axis.x = -1.0;
    }
    if axes[1] {
        expected.y_axis.y = -1.0;
    }
    if axes[2] {
        expected.z_axis.z = -1.0;
    }
    let matrix = match affine(matrix) {
        Some(matrix) => matrix,
        None => return false,
    };
    matrix.abs_diff_eq(expected, 1e-5)
}

pub(super) fn bounds_size(mesh: &BlendMesh) -> Option<Vec3> {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for point in &mesh.positions {
        if !point.iter().all(|value| value.is_finite()) {
            return None;
        }
        let point = Vec3::from(*point);
        lo = lo.min(point);
        hi = hi.max(point);
    }
    if mesh.positions.is_empty() {
        Some(Vec3::ZERO)
    } else {
        Some(hi - lo)
    }
}

/// Number of copies Blender keeps for the length-fit array mode given the step
/// matrix formed by constant, relative and object offsets.
pub(super) fn fit_length_count(
    length: f32,
    base_offset: Vec3,
    object: Mat4,
    vertex_count: usize,
) -> Option<u32> {
    if !length.is_finite() {
        return None;
    }
    let object = affine(object)?;
    let step = Mat4::from_translation(base_offset) * object;
    let distance = step.w_axis.truncate().length();
    if !distance.is_finite() {
        return None;
    }
    let mut count = if distance > FIT_LENGTH_EPSILON {
        let raw = (length + FIT_LENGTH_EPSILON) / distance + 1.0;
        if !raw.is_finite() {
            return None;
        }
        (raw as u32).max(1)
    } else {
        1
    };
    if vertex_count > 0 && (count as usize).saturating_mul(vertex_count) > MAX_ARRAY_VERTICES {
        count = 1;
    }
    Some(count)
}
