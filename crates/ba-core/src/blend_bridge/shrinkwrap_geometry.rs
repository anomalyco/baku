//! Native Shrinkwrap NEAREST_SURFACEPOINT modifier evaluation.
//!
//! Only the nearest-surface-point shrink type with no auxiliary target or
//! modifying target stack is accepted. Unsupported options return `None` so
//! the caller rejects the whole stack rather than applying a partial match.

use super::charge;
use ba_blend::{
    Blend, Value,
    mesh::{CustomNormals, Mesh, MeshDomain},
    scene::{Object, ObjectType},
};
use glam::{Mat4, Vec3};

const NEAREST_SURFACE: i64 = 0;
const ABOVE_SURFACE: i64 = 4;
const INVERT_VGROUP: i64 = 1 << 6;

struct Settings {
    mode: i64,
    keep_dist: f32,
    group: Option<usize>,
    invert: bool,
}

fn decode(v: Value<'_>, source: &Mesh) -> Option<(u64, Settings)> {
    if v.ty() != "ShrinkwrapModifierData" {
        return None;
    }
    if v.int("shrinkType") != NEAREST_SURFACE || v.ptr("auxTarget") != 0 {
        return None;
    }
    let mode = v.int("shrinkMode");
    let keep_dist = v.float("keepDist");
    if !(0..=ABOVE_SURFACE).contains(&mode) || !keep_dist.is_finite() {
        return None;
    }
    let name = v.string("vgroup_name");
    let group = if name.is_empty() {
        None
    } else {
        Some(source.vertex_groups.iter().position(|g| g == name)?)
    };
    Some((
        v.ptr("target"),
        Settings {
            mode,
            keep_dist,
            group,
            invert: v.int("shrinkOpts") & INVERT_VGROUP != 0,
        },
    ))
}

fn relative_transform(local: &[[f32; 4]; 4], target: &[[f32; 4]; 4]) -> Option<(Mat4, Mat4)> {
    let local = Mat4::from_cols_array_2d(local);
    let target = Mat4::from_cols_array_2d(target);
    if !local.is_finite() || !target.is_finite() {
        return None;
    }
    if local.determinant() == 0.0 || target.determinant() == 0.0 {
        return None;
    }
    let to_target = target.inverse() * local;
    let from_target = to_target.inverse();
    if !to_target.is_finite() || !from_target.is_finite() {
        return None;
    }
    Some((to_target, from_target))
}

/// Apply a supported first-modifier Shrinkwrap NEAREST_SURFACEPOINT.
pub(super) fn apply(
    file: &Blend<'_>,
    owner: &Object,
    old: u64,
    mesh: &Mesh,
    remaining: &mut usize,
) -> Option<Mesh> {
    let raw = file.get(old)?;
    let (target_old, settings) = decode(raw, mesh)?;
    if target_old == 0 || target_old == owner.old {
        return None;
    }
    let target = file.object(target_old)?;
    if target.ty != ObjectType::Mesh {
        return None;
    }
    let target_data = file.get(target.data).filter(|v| v.ty() == "Mesh")?;
    if target_data.ptr("key") != 0 {
        return None;
    }
    // Reject a modified target: evaluated target geometry is only the authored
    // mesh when no render modifier is active and no shape keys are present.
    if target.modifiers.iter().any(|m| m.show_render) {
        return None;
    }
    let owner_world = file.object_world(owner.old)?;
    let target_world = file.object_world(target.old)?;
    let (to_target, from_target) = relative_transform(&owner_world, &target_world)?;

    // Bound target extraction and the vertex/triangle search before allocating.
    let points =
        usize::try_from(target_data.int("verts_num").max(target_data.int("totvert"))).ok()?;
    let corners = usize::try_from(
        target_data
            .int("corners_num")
            .max(target_data.int("totloop")),
    )
    .ok()?;
    let work = corners
        .checked_add(points)?
        .checked_add(mesh.positions.len().checked_mul(corners)?)?;
    charge(remaining, work).ok()?;

    let mut target_mesh = file.mesh(target.data).ok()?;
    if target_mesh
        .positions
        .iter()
        .chain(&mesh.positions)
        .any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return None;
    }
    if target_mesh.positions.is_empty() || target_mesh.corner_verts.is_empty() {
        return Some(mesh.clone());
    }
    if settings.mode == ABOVE_SURFACE && settings.keep_dist != 0.0 {
        if matches!(
            &target_mesh.custom_normals,
            Some(CustomNormals::Encoded(..))
        ) || target_mesh.sharp_edge.contains(&true)
        {
            return None;
        }
        let sharp = &target_mesh.sharp_face;
        if sharp.contains(&true) && sharp.iter().any(|&x| !x) {
            return None;
        }
        if target_mesh.normals.is_empty()
            && target_mesh.custom_normals.is_none()
            && !sharp.contains(&true)
        {
            // Mesh files commonly omit the derived vertex-normal stream.
            // Rebuild through the same angle-weighted path as the renderer.
            let lowered = super::geometry::lower(&target_mesh, vec![[1; 16]]).ok()?;
            if lowered.corner_normals {
                return None;
            }
            target_mesh.normals = lowered.normals;
        }
    }
    deform(mesh, &target_mesh, &settings, to_target, from_target)
}

fn weight(mesh: &Mesh, settings: &Settings, vertex: usize) -> f32 {
    let Some(group) = settings.group else {
        return 1.0;
    };
    let w = mesh
        .weights
        .get(vertex)
        .and_then(|ws| ws.iter().find(|(g, _)| *g as usize == group))
        .map_or(0.0, |&(_, w)| w);
    if settings.invert { 1.0 - w } else { w }
}

#[cfg(test)]
pub(super) fn test_closest_on_tri(q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3], f32) {
    closest_on_tri(q, a, b, c)
}

#[derive(Clone, Copy)]
struct Tri {
    corners: [usize; 3],
    verts: [usize; 3],
    face: usize,
}

fn deform(
    source: &Mesh,
    target: &Mesh,
    settings: &Settings,
    to_target: Mat4,
    from_target: Mat4,
) -> Option<Mesh> {
    let mut tris = Vec::new();
    let mut local_tris = Vec::new();
    for face in 0..target.face_count() {
        let start = usize::try_from(*target.face_offsets.get(face)?).ok()?;
        let end = usize::try_from(*target.face_offsets.get(face + 1)?).ok()?;
        let verts = target.corner_verts.get(start..end)?;
        if verts.len() < 3
            || verts
                .iter()
                .any(|&v| v < 0 || v as usize >= target.positions.len())
        {
            return None;
        }
        crate::triangulate::triangles(
            verts.len(),
            |i| target.positions[verts[i] as usize],
            &mut local_tris,
        )
        .ok()?;
        for t in &local_tris {
            tris.push(Tri {
                corners: [
                    start.checked_add(t[0])?,
                    start.checked_add(t[1])?,
                    start.checked_add(t[2])?,
                ],
                verts: [
                    verts[t[0]] as usize,
                    verts[t[1]] as usize,
                    verts[t[2]] as usize,
                ],
                face,
            });
        }
    }
    if tris.is_empty() {
        return Some(source.clone());
    }

    let mut positions = source.positions.clone();
    for (i, p) in positions.iter_mut().enumerate() {
        let w = weight(source, settings, i);
        if w == 0.0 {
            continue;
        }
        let original = Vec3::from(*p);
        let query = to_target.transform_point3(original);
        let mut best_dist = f32::MAX;
        let mut best_tri = 0usize;
        let mut best_hit = Vec3::ZERO;
        let mut best_bary = [0.0f32; 3];
        for (index, tri) in tris.iter().enumerate() {
            let a = Vec3::from(target.positions[tri.verts[0]]);
            let b = Vec3::from(target.positions[tri.verts[1]]);
            let c = Vec3::from(target.positions[tri.verts[2]]);
            let (hit, bary, dist_sq) = closest_on_tri(query, a, b, c);
            if dist_sq < best_dist {
                best_dist = dist_sq;
                best_tri = index;
                best_hit = hit;
                best_bary = bary;
            }
        }
        if best_dist == f32::MAX {
            continue;
        }
        let tri = tris[best_tri];
        let a = Vec3::from(target.positions[tri.verts[0]]);
        let b = Vec3::from(target.positions[tri.verts[1]]);
        let c = Vec3::from(target.positions[tri.verts[2]]);
        let hit_no = tri_normal(a, b, c);
        let smooth = if settings.mode == ABOVE_SURFACE && settings.keep_dist != 0.0 {
            Some(smooth_normal(target, &tri, best_bary)?)
        } else {
            None
        };
        let snapped = snap(
            settings.mode,
            settings.keep_dist,
            query,
            best_hit,
            hit_no,
            smooth,
        );
        let local = from_target.transform_point3(snapped);
        *p = original.lerp(local, w).to_array();
    }
    let mut output = source.clone();
    output.positions = positions;
    if !output.positions.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    output.custom_normals = None;
    output.normals.clear();
    Some(output)
}

fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3], f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0], p.distance_squared(a));
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0], p.distance_squared(b));
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        if denom == 0.0 {
            return (a, [1.0, 0.0, 0.0], p.distance_squared(a));
        }
        let v = d1 / denom;
        let hit = a + ab * v;
        return (hit, [1.0 - v, v, 0.0], p.distance_squared(hit));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0], p.distance_squared(c));
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        if denom == 0.0 {
            return (a, [1.0, 0.0, 0.0], p.distance_squared(a));
        }
        let w = d2 / denom;
        let hit = a + ac * w;
        return (hit, [1.0 - w, 0.0, w], p.distance_squared(hit));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        if denom == 0.0 {
            return (b, [0.0, 1.0, 0.0], p.distance_squared(b));
        }
        let w = (d4 - d3) / denom;
        let hit = b + (c - b) * w;
        return (hit, [0.0, 1.0 - w, w], p.distance_squared(hit));
    }
    let denom = va + vb + vc;
    if denom == 0.0 || !denom.is_finite() {
        return (a, [1.0, 0.0, 0.0], p.distance_squared(a));
    }
    let v = vb / denom;
    let w = vc / denom;
    let hit = a + ab * v + ac * w;
    (hit, [1.0 - v - w, v, w], p.distance_squared(hit))
}

fn tri_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    (b - a).cross(c - a).normalize_or_zero()
}

fn smooth_normal(target: &Mesh, tri: &Tri, bary: [f32; 3]) -> Option<Vec3> {
    if target.sharp_face.get(tri.face) == Some(&true) {
        let start = usize::try_from(*target.face_offsets.get(tri.face)?).ok()?;
        let end = usize::try_from(*target.face_offsets.get(tri.face + 1)?).ok()?;
        let verts = target.corner_verts.get(start..end)?;
        if verts.len() < 3
            || verts
                .iter()
                .any(|&v| v < 0 || v as usize >= target.positions.len())
        {
            return None;
        }
        let point =
            |i: usize| glam::DVec3::from_array(target.positions[verts[i] as usize].map(f64::from));
        let origin = point(0);
        let normal = (1..verts.len() - 1)
            .map(|i| (point(i) - origin).cross(point(i + 1) - origin))
            .sum::<glam::DVec3>()
            .try_normalize()
            .unwrap_or(glam::DVec3::Z);
        return Some(normal.as_vec3());
    }
    let mut normal = Vec3::ZERO;
    for (j, w) in bary.into_iter().enumerate() {
        let n = match &target.custom_normals {
            Some(CustomNormals::Float(MeshDomain::Corner, values)) => values.get(tri.corners[j])?,
            _ => target.normals.get(tri.verts[j])?,
        };
        normal += Vec3::from(*n) * w;
    }
    normal.try_normalize()
}

fn snap(
    mode: i64,
    goal_dist: f32,
    point: Vec3,
    hit_co: Vec3,
    hit_no: Vec3,
    smooth: Option<Vec3>,
) -> Vec3 {
    match mode {
        0 => {
            if goal_dist != 0.0 {
                snap_with_side(point, hit_co, hit_no, goal_dist, 0.0, true)
            } else {
                hit_co
            }
        }
        1 => snap_with_side(point, hit_co, hit_no, goal_dist, -1.0, false),
        2 => snap_with_side(point, hit_co, hit_no, goal_dist, 1.0, false),
        3 => {
            if goal_dist != 0.0 {
                snap_with_side(point, hit_co, hit_no, goal_dist, 1.0, true)
            } else {
                hit_co
            }
        }
        4 => {
            if goal_dist != 0.0 {
                hit_co + smooth.unwrap_or(hit_no) * goal_dist
            } else {
                hit_co
            }
        }
        _ => hit_co,
    }
}

fn snap_with_side(
    point: Vec3,
    hit_co: Vec3,
    hit_no: Vec3,
    goal_dist: f32,
    mut force_sign: f32,
    force_snap: bool,
) -> Vec3 {
    let mut delta = point - hit_co;
    let dist = delta.length();
    if dist < f32::EPSILON {
        if force_snap || goal_dist > 0.0 {
            return hit_co + hit_no * (goal_dist * force_sign);
        }
        return hit_co;
    }
    // BLI signf assigns a coplanar point to the positive side.
    let dsign = if delta.dot(hit_no) < 0. { -1. } else { 1. };
    if force_sign == 0.0 {
        force_sign = dsign;
    }
    if force_snap || dsign * dist * force_sign < goal_dist {
        delta *= dsign / dist;
        let dist_epsilon = (goal_dist.abs() + manhattan(hit_co)) * 1e-4;
        if dist < dist_epsilon {
            delta = hit_no.lerp(delta, dist / dist_epsilon);
        }
        hit_co + delta * (goal_dist * force_sign)
    } else {
        point
    }
}

fn manhattan(v: Vec3) -> f32 {
    v.x.abs() + v.y.abs() + v.z.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> Mesh {
        Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            ..Default::default()
        }
    }

    fn settings(mode: i64, keep_dist: f32) -> Settings {
        Settings {
            mode,
            keep_dist,
            group: None,
            invert: false,
        }
    }

    #[test]
    fn projects_to_nearest_surface_point_and_offset() {
        let target = triangle();
        let source = Mesh {
            positions: vec![[0.25, 0.25, 1.0], [2.0, 0.0, 0.0], [-1.0, 0.5, 2.0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            ..Default::default()
        };
        let out = deform(
            &source,
            &target,
            &settings(0, 0.0),
            Mat4::IDENTITY,
            Mat4::IDENTITY,
        )
        .unwrap();
        let expect = [[0.25, 0.25, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]];
        for (got, want) in out.positions.iter().zip(expect) {
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-5);
            }
        }
        assert_eq!(out.corner_verts, source.corner_verts);

        let offset = deform(
            &source,
            &target,
            &settings(0, 0.1),
            Mat4::IDENTITY,
            Mat4::IDENTITY,
        )
        .unwrap();
        assert!((offset.positions[0][2] - 0.1).abs() < 1e-5);
        assert!((offset.positions[1][0] - 1.1).abs() < 1e-5);
        assert_eq!(
            snap(2, 0.1, 2. * Vec3::X, Vec3::X, Vec3::Z, None),
            2. * Vec3::X
        );
    }

    #[test]
    fn weights_and_transform_interpolate_in_source_space() {
        let target = triangle();
        let source = Mesh {
            positions: vec![[0.25, 0.25, 2.0], [0.25, 0.25, 2.0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            ..Default::default()
        };
        let to_target = Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0));
        let from_target = to_target.inverse();
        let mut weighted = source.clone();
        weighted.vertex_groups = vec!["Half".into()];
        weighted.weights = vec![vec![(0, 0.5)], vec![], vec![]];
        let s = Settings {
            mode: 0,
            keep_dist: 0.0,
            group: Some(0),
            invert: false,
        };
        let out = deform(&weighted, &target, &s, to_target, from_target).unwrap();
        assert!((out.positions[0][2] - 1.5).abs() < 1e-5);
        assert_eq!(out.positions[1], weighted.positions[1]);
    }

    #[test]
    fn apply_rejects_unsupported_modifier() {
        let file = Blend::parse(include_bytes!("../../tests/fixtures/eval/eval.blend")).unwrap();
        let object = file.objects().find(|o| o.name == "Copies").unwrap();
        let mesh = file.mesh(object.data).unwrap();
        let mut remaining = 1000;
        assert!(
            apply(
                &file,
                &object,
                object.modifiers[0].old,
                &mesh,
                &mut remaining
            )
            .is_none()
        );
        assert!(apply(&file, &object, 0, &mesh, &mut remaining).is_none());
        assert_eq!(remaining, 1000);
    }
}
