//! Native Shrinkwrap NEAREST_SURFACEPOINT modifier evaluation.
//!
//! Only the nearest-surface-point shrink type with no auxiliary target or
//! modifying target stack is accepted. Unsupported options return `None` so
//! the caller rejects the whole stack rather than applying a partial match.

use super::charge;
use ba_data_abi::blend::{
    Blend, Value,
    mesh::{CustomNormals, Mesh, MeshDomain},
    scene::{Object, ObjectType},
};
use glam::{Mat4, Vec3};

const NEAREST_SURFACE: i64 = 0;
const NEAREST_VERTEX: i64 = 2;
const TARGET_PROJECT: i64 = 3;
const ABOVE_SURFACE: i64 = 4;
const INVERT_VGROUP: i64 = 1 << 6;

struct Settings {
    shrink_type: i64,
    mode: i64,
    keep_dist: f32,
    group: Option<usize>,
    invert: bool,
}

fn decode(v: Value<'_>, source: &Mesh) -> Option<(u64, Settings)> {
    if v.ty() != "ShrinkwrapModifierData" {
        return None;
    }
    let shrink_type = v.int("shrinkType");
    if !matches!(shrink_type, NEAREST_SURFACE | NEAREST_VERTEX | TARGET_PROJECT)
        || v.ptr("auxTarget") != 0
    {
        return None;
    }
    let mode = v.int("shrinkMode");
    let keep_dist = v.float("keepDist");
    if !(0..=ABOVE_SURFACE).contains(&mode) || !keep_dist.is_finite() {
        return None;
    }
    // MOD_get_vgroup: missing vertex group name or absent dvert disables masking.
    let name = v.string("vgroup_name");
    let group = if name.is_empty() || source.weights.len() != source.positions.len() {
        None
    } else {
        source.vertex_groups.iter().position(|g| g == name)
    };
    Some((
        v.ptr("target"),
        Settings {
            shrink_type,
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
    nodes: &super::nodes_mesh::NodesContext,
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
    let owner_world = nodes
        .worlds
        .get(&owner.old)
        .map(glam::Mat4::to_cols_array_2d)
        .or_else(|| file.object_world(owner.old))?;
    let target_world = nodes
        .worlds
        .get(&target.old)
        .map(glam::Mat4::to_cols_array_2d)
        .or_else(|| file.object_world(target.old))?;
    let (to_target, from_target) = relative_transform(&owner_world, &target_world)?;

    let mut target_mesh = if target.modifiers.iter().any(|m| m.show_render)
        || target_data.ptr("key") != 0
    {
        super::target_mesh(file, target_old, remaining, nodes).ok()?
    } else {
        let points =
            usize::try_from(target_data.int("verts_num").max(target_data.int("totvert"))).ok()?;
        let corners = usize::try_from(
            target_data
                .int("corners_num")
                .max(target_data.int("totloop")),
        )
        .ok()?;
        let work = corners.checked_add(points)?.checked_add(
            points
                .checked_add(corners)?
                .checked_add(mesh.positions.len())?,
        )?;
        charge(remaining, work).ok()?;
        file.mesh(target.data).ok()?
    };
    if target_mesh
        .positions
        .iter()
        .chain(&mesh.positions)
        .any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return None;
    }
    if target_mesh.positions.is_empty()
        || (settings.shrink_type != NEAREST_VERTEX && target_mesh.corner_verts.is_empty())
    {
        return Some(mesh.clone());
    }
    if settings.shrink_type == NEAREST_VERTEX {
        return deform_nearest_vertex(mesh, &target_mesh, &settings, to_target, from_target);
    }
    let need_vert_normals = settings.shrink_type == TARGET_PROJECT
        || (settings.mode == ABOVE_SURFACE && settings.keep_dist != 0.0);
    if need_vert_normals && target_mesh.normals.len() != target_mesh.positions.len() {
        let mut smooth_copy = target_mesh.clone();
        smooth_copy.sharp_face.clear();
        smooth_copy.sharp_edge.clear();
        smooth_copy.custom_normals = None;
        let lowered = super::geometry::lower(&smooth_copy, vec![[1; 16]]).ok()?;
        if lowered.normals.len() != target_mesh.positions.len() {
            return None;
        }
        target_mesh.normals = lowered.normals;
    }
    if settings.mode == ABOVE_SURFACE
        && settings.keep_dist != 0.0
        && settings.shrink_type == NEAREST_SURFACE
    {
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

fn target_project_solve_point_tri(
    vco: [Vec3; 3],
    vno: [Vec3; 3],
    point: Vec3,
    hit_co: Vec3,
    bary: [f32; 3],
    hit_dist_sq: f32,
) -> Option<(Vec3, Vec3, [f32; 3])> {
    let dist = hit_dist_sq.sqrt();
    let manhattan = |v: Vec3| v.x.abs() + v.y.abs() + v.z.abs();
    let eps = (dist + manhattan(vco[0]) + manhattan(vco[1]) + manhattan(vco[2])) * 1.0e-6;
    let eps_sq = eps * eps;
    let init_no = vno[0] * bary[0] + vno[1] * bary[1] + vno[2] * bary[2];
    let mut x = [
        bary[0],
        bary[1],
        if (point - hit_co).dot(init_no) < 0.0 {
            -dist
        } else {
            dist
        },
    ];
    let clamp_bary = |u: &mut [f32; 3]| {
        u[0] = u[0].max(0.0);
        u[1] = u[1].max(0.0);
        if u[0] + u[1] > 1.0 {
            u[0] /= u[0] + u[1];
            u[1] = 1.0 - u[0];
        }
    };
    clamp_bary(&mut x);
    let n0_m_n2 = vno[0] - vno[2];
    let n1_m_n2 = vno[1] - vno[2];
    let c0_m_c2 = vco[0] - vco[2];
    let c1_m_c2 = vco[1] - vco[2];
    let eval = |u: [f32; 3]| -> (Vec3, Vec3, Vec3) {
        let w2 = 1.0 - u[0] - u[1];
        let co = vco[0] * u[0] + vco[1] * u[1] + vco[2] * w2;
        let no = vno[0] * u[0] + vno[1] * u[1] + vno[2] * w2;
        (co, no, co + no * u[2] - point)
    };
    let (mut co_interp, mut no_interp, mut fdelta) = eval(x);
    let mut fdeltav = fdelta.length_squared();
    let correct = |cur: [f32; 3], step: &mut [f32; 3], x_next: &mut [f32; 3]| -> bool {
        const CEPS: f32 = 1e-5;
        const DIR_EPS: f32 = 0.5;
        let mut fixed = false;
        let mut locked = false;
        let sum = cur[0] + cur[1];
        let sstep = -(step[0] + step[1]);
        if sum + sstep > 1.0 {
            let ldist = 1.0 - sum;
            if ldist < CEPS * std::f32::consts::SQRT_2 {
                let step_len = (step[0] * step[0] + step[1] * step[1]).sqrt();
                if step_len > CEPS && sstep > step_len * DIR_EPS * std::f32::consts::SQRT_2 {
                    return false;
                }
                let add = (sum + sstep - 1.0) * 0.5;
                step[0] += add;
                step[1] += add;
                fixed = true;
                locked = true;
            } else {
                let scale = ldist / sstep;
                for s in step.iter_mut() {
                    *s *= scale;
                }
                fixed = true;
            }
        }
        for i in 0..2 {
            if step[i] > cur[i] {
                if cur[i] < CEPS {
                    let step_len = (step[0] * step[0] + step[1] * step[1]).sqrt();
                    if step_len > CEPS && (locked || step[i] > step_len * DIR_EPS) {
                        return false;
                    }
                    step[i] = cur[i];
                    fixed = true;
                } else {
                    let scale = cur[i] / step[i];
                    for s in step.iter_mut() {
                        *s *= scale;
                    }
                    fixed = true;
                }
            }
        }
        if fixed {
            for k in 0..3 {
                x_next[k] = cur[k] - step[k];
            }
            clamp_bary(x_next);
        }
        true
    };

    for iter in 0..20 {
        if iter > 0 && fdeltav <= eps_sq {
            break;
        }
        let j0 = c0_m_c2 + n0_m_n2 * x[2];
        let j1 = c1_m_c2 + n1_m_n2 * x[2];
        let j2 = vno[2] + n0_m_n2 * x[0] + n1_m_n2 * x[1];
        let jac = glam::Mat3::from_cols(j0, j1, j2);
        let det = jac.determinant();
        if !det.is_finite() || det.abs() <= 1e-30 {
            return None;
        }
        let st = jac.inverse() * fdelta;
        if !st.is_finite() {
            return None;
        }
        let mut step = st.to_array();
        let mut x_next = [x[0] - step[0], x[1] - step[1], x[2] - step[2]];
        if !correct(x, &mut step, &mut x_next) {
            return None;
        }
        let (mut next_co, mut next_no, mut next_delta) = eval(x_next);
        let mut next_fdeltav = next_delta.length_squared();
        let mut ls_guard = 0;
        while next_fdeltav > fdeltav && next_fdeltav > eps_sq && ls_guard < 16 {
            ls_guard += 1;
            let step_len = Vec3::from(step).length();
            if step_len <= 1e-30 {
                return None;
            }
            let g0 = fdeltav.sqrt();
            let g1 = next_fdeltav.sqrt();
            let g01 = -g0 / step_len;
            let d = 2.0 * (g1 - g0 - g01);
            let l = (if d == 0.0 { 0.1 } else { -g01 / d }).max(0.1);
            for k in 0..3 {
                step[k] *= l;
                x_next[k] = x[k] - step[k];
            }
            (next_co, next_no, next_delta) = eval(x_next);
            next_fdeltav = next_delta.length_squared();
        }
        x = x_next;
        co_interp = next_co;
        no_interp = next_no;
        fdelta = next_delta;
        fdeltav = next_fdeltav;
    }
    (fdeltav <= eps_sq).then_some((co_interp, no_interp, [x[0], x[1], 1.0 - x[0] - x[1]]))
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

fn collect_tris(target: &Mesh) -> Option<Vec<Tri>> {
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
    Some(tris)
}

const BVH_LEAF_SIZE: usize = 8;

#[derive(Clone, Copy)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct Bvh {
    nodes: Vec<BvhNode>,
    order: Vec<usize>,
}

impl Bvh {
    fn build(tris: &[Tri], positions: &[[f32; 3]]) -> Self {
        let count = tris.len();
        let mut tri_min = Vec::with_capacity(count);
        let mut tri_max = Vec::with_capacity(count);
        let mut centroids = Vec::with_capacity(count);
        for tri in tris {
            let a = Vec3::from(positions[tri.verts[0]]);
            let b = Vec3::from(positions[tri.verts[1]]);
            let c = Vec3::from(positions[tri.verts[2]]);
            tri_min.push(a.min(b).min(c));
            tri_max.push(a.max(b).max(c));
            centroids.push((a + b + c) / 3.0);
        }
        let mut order: Vec<usize> = (0..count).collect();
        let mut nodes = Vec::with_capacity(count);
        if count > 0 {
            build_node(
                &mut order, 0, count, &tri_min, &tri_max, &centroids, &mut nodes,
            );
        }
        Self { nodes, order }
    }

    fn search<F>(&self, query: Vec3, bound: f32, mut visit_tri: F) -> f32
    where
        F: FnMut(usize, f32) -> f32,
    {
        if self.nodes.is_empty() {
            return bound;
        }
        bvh_visit(&self.nodes, &self.order, 0, query, bound, &mut visit_tri)
    }
}

fn build_node(
    order: &mut [usize],
    start: usize,
    end: usize,
    tri_min: &[Vec3],
    tri_max: &[Vec3],
    centroids: &[Vec3],
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    let mut centroids_lo = Vec3::splat(f32::INFINITY);
    let mut centroids_hi = Vec3::splat(f32::NEG_INFINITY);
    for &index in &order[start..end] {
        lo = lo.min(tri_min[index]);
        hi = hi.max(tri_max[index]);
        centroids_lo = centroids_lo.min(centroids[index]);
        centroids_hi = centroids_hi.max(centroids[index]);
    }
    let slot = nodes.len();
    nodes.push(BvhNode {
        min: lo,
        max: hi,
        left: u32::MAX,
        right: u32::MAX,
        start: start as u32,
        count: (end - start) as u32,
    });
    if end - start <= BVH_LEAF_SIZE {
        return slot as u32;
    }
    let extent = centroids_hi - centroids_lo;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    let mid = start + (end - start) / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        centroids[a].to_array()[axis]
            .total_cmp(&centroids[b].to_array()[axis])
            .then_with(|| a.cmp(&b))
    });
    let left = build_node(order, start, mid, tri_min, tri_max, centroids, nodes);
    let right = build_node(order, mid, end, tri_min, tri_max, centroids, nodes);
    nodes[slot].left = left;
    nodes[slot].right = right;
    nodes[slot].start = 0;
    nodes[slot].count = 0;
    slot as u32
}

fn aabb_dist_sq(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    (min - p).max(p - max).max(Vec3::ZERO).length_squared()
}

fn prunes(node_dist: f32, bound: f32) -> bool {
    node_dist as f64 > bound as f64 * (1.0 + 1.0e-5) + 1.0e-12
}

fn bvh_visit<F>(
    nodes: &[BvhNode],
    order: &[usize],
    slot: u32,
    query: Vec3,
    bound: f32,
    visit_tri: &mut F,
) -> f32
where
    F: FnMut(usize, f32) -> f32,
{
    let node = &nodes[slot as usize];
    if prunes(aabb_dist_sq(query, node.min, node.max), bound) {
        return bound;
    }
    if node.left == u32::MAX {
        let mut bound = bound;
        let start = node.start as usize;
        let end = start + node.count as usize;
        for &index in &order[start..end] {
            bound = visit_tri(index, bound);
        }
        return bound;
    }
    let left = &nodes[node.left as usize];
    let right = &nodes[node.right as usize];
    let dl = aabb_dist_sq(query, left.min, left.max);
    let dr = aabb_dist_sq(query, right.min, right.max);
    let ((near, dn), (far, df)) = if dl <= dr {
        ((node.left, dl), (node.right, dr))
    } else {
        ((node.right, dr), (node.left, dl))
    };
    let mut bound = bound;
    if !prunes(dn, bound) {
        bound = bvh_visit(nodes, order, near, query, bound, visit_tri);
    }
    if !prunes(df, bound) {
        bound = bvh_visit(nodes, order, far, query, bound, visit_tri);
    }
    bound
}

#[derive(Clone, Copy)]
struct Hit {
    dist: f32,
    tri: usize,
    point: Vec3,
    bary: [f32; 3],
    tp_no: Option<Vec3>,
}

impl Hit {
    fn initial() -> Self {
        Self {
            dist: f32::MAX,
            tri: 0,
            point: Vec3::ZERO,
            bary: [0.0; 3],
            tp_no: None,
        }
    }
}

fn solve_nearest(query: Vec3, target: &Mesh, tri: &Tri) -> (Vec3, [f32; 3], f32) {
    let a = Vec3::from(target.positions[tri.verts[0]]);
    let b = Vec3::from(target.positions[tri.verts[1]]);
    let c = Vec3::from(target.positions[tri.verts[2]]);
    closest_on_tri(query, a, b, c)
}

fn solve_project(
    query: Vec3,
    target: &Mesh,
    tri: &Tri,
    bound: f32,
) -> Option<(Vec3, [f32; 3], Vec3, f32)> {
    let a = Vec3::from(target.positions[tri.verts[0]]);
    let b = Vec3::from(target.positions[tri.verts[1]]);
    let c = Vec3::from(target.positions[tri.verts[2]]);
    let (raw_hit, bary, raw_dist_sq) = closest_on_tri(query, a, b, c);
    if raw_dist_sq > bound {
        return None;
    }
    let na = Vec3::from(target.normals[tri.verts[0]]);
    let nb = Vec3::from(target.normals[tri.verts[1]]);
    let nc = Vec3::from(target.normals[tri.verts[2]]);
    let (tp_hit, tp_no, tp_bary) =
        target_project_solve_point_tri([a, b, c], [na, nb, nc], query, raw_hit, bary, raw_dist_sq)?;
    let d2 = query.distance_squared(tp_hit);
    Some((tp_hit, tp_bary, tp_no, d2))
}

fn search_bvh(query: Vec3, target: &Mesh, tris: &[Tri], bvh: &Bvh, settings: &Settings) -> Hit {
    let mut hit = Hit::initial();
    if settings.shrink_type == TARGET_PROJECT {
        let bound = bvh.search(query, hit.dist, |index, bound| {
            let Some((tp_hit, tp_bary, tp_no, d2)) =
                solve_project(query, target, &tris[index], bound)
            else {
                return bound;
            };
            if d2 < bound || (d2 == bound && index < hit.tri) {
                hit.tri = index;
                hit.point = tp_hit;
                hit.bary = tp_bary;
                hit.tp_no = Some(tp_no.normalize_or_zero());
                d2
            } else {
                bound
            }
        });
        hit.dist = bound;
    }
    if hit.dist == f32::MAX {
        let bound = bvh.search(query, hit.dist, |index, bound| {
            let (point, bary, dist_sq) = solve_nearest(query, target, &tris[index]);
            if dist_sq < bound || (dist_sq == bound && index < hit.tri) {
                hit.tri = index;
                hit.point = point;
                hit.bary = bary;
                hit.tp_no = None;
                dist_sq
            } else {
                bound
            }
        });
        hit.dist = bound;
    }
    hit
}

#[cfg(test)]
fn search_brute(query: Vec3, target: &Mesh, tris: &[Tri], settings: &Settings) -> Hit {
    let mut hit = Hit::initial();
    if settings.shrink_type == TARGET_PROJECT {
        let mut bound = hit.dist;
        for (index, tri) in tris.iter().enumerate() {
            let Some((tp_hit, tp_bary, tp_no, d2)) = solve_project(query, target, tri, bound)
            else {
                continue;
            };
            if d2 < bound || (d2 == bound && index < hit.tri) {
                bound = d2;
                hit.tri = index;
                hit.point = tp_hit;
                hit.bary = tp_bary;
                hit.tp_no = Some(tp_no.normalize_or_zero());
            }
        }
        hit.dist = bound;
    }
    if hit.dist == f32::MAX {
        let mut bound = hit.dist;
        for (index, tri) in tris.iter().enumerate() {
            let (point, bary, dist_sq) = solve_nearest(query, target, tri);
            if dist_sq < bound || (dist_sq == bound && index < hit.tri) {
                bound = dist_sq;
                hit.tri = index;
                hit.point = point;
                hit.bary = bary;
                hit.tp_no = None;
            }
        }
        hit.dist = bound;
    }
    hit
}

fn target_snap(
    query: Vec3,
    hit: &Hit,
    target: &Mesh,
    tris: &[Tri],
    settings: &Settings,
) -> Option<Vec3> {
    let tri = tris[hit.tri];
    let a = Vec3::from(target.positions[tri.verts[0]]);
    let b = Vec3::from(target.positions[tri.verts[1]]);
    let c = Vec3::from(target.positions[tri.verts[2]]);
    let hit_no = hit.tp_no.unwrap_or_else(|| tri_normal(a, b, c));
    let smooth = if settings.mode == ABOVE_SURFACE && settings.keep_dist != 0.0 {
        Some(smooth_normal(target, &tri, hit.bary)?)
    } else {
        None
    };
    Some(snap(
        settings.mode,
        settings.keep_dist,
        query,
        hit.point,
        hit_no,
        smooth,
    ))
}

/// Blender `shrinkwrap_calc_nearest_vertex`: move each vertex toward the
/// closest target vertex, keeping `keep_dist` along the vector from the
/// nearest vertex to the query point.
fn deform_nearest_vertex(
    source: &Mesh,
    target: &Mesh,
    settings: &Settings,
    to_target: Mat4,
    from_target: Mat4,
) -> Option<Mesh> {
    let eval_one = |i: usize, orig: [f32; 3]| -> [f32; 3] {
        let w = weight(source, settings, i);
        if w == 0.0 {
            return orig;
        }
        let original = Vec3::from(orig);
        let query = to_target.transform_point3(original);
        let mut best_d2 = f32::MAX;
        let mut best_p = query;
        for &tp in &target.positions {
            let tv = Vec3::from(tp);
            let d2 = query.distance_squared(tv);
            if d2 < best_d2 {
                best_d2 = d2;
                best_p = tv;
            }
        }
        if best_d2 == f32::MAX {
            return orig;
        }
        let mut snapped = best_p;
        if settings.keep_dist != 0.0 {
            let dir = (query - best_p).normalize_or_zero();
            snapped = best_p + dir * settings.keep_dist;
        }
        let local = from_target.transform_point3(snapped);
        original.lerp(local, w).to_array()
    };
    let positions: Vec<[f32; 3]> = if source.positions.len() >= 1024 {
        use rayon::prelude::*;
        source
            .positions
            .par_iter()
            .enumerate()
            .map(|(i, &p)| eval_one(i, p))
            .collect()
    } else {
        source
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| eval_one(i, p))
            .collect()
    };
    if !positions.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let mut output = source.clone();
    output.positions = positions;
    output.custom_normals = None;
    output.normals.clear();
    Some(output)
}

fn deform(
    source: &Mesh,
    target: &Mesh,
    settings: &Settings,
    to_target: Mat4,
    from_target: Mat4,
) -> Option<Mesh> {
    let tris = collect_tris(target)?;
    if tris.is_empty() {
        return Some(source.clone());
    }
    let bvh = Bvh::build(&tris, &target.positions);
    let mut positions = source.positions.clone();
    for (i, p) in positions.iter_mut().enumerate() {
        let w = weight(source, settings, i);
        if w == 0.0 {
            continue;
        }
        let original = Vec3::from(*p);
        let query = to_target.transform_point3(original);
        let hit = search_bvh(query, target, &tris, &bvh, settings);
        if hit.dist == f32::MAX {
            continue;
        }
        let snapped = target_snap(query, &hit, target, &tris, settings)?;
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
            shrink_type: NEAREST_SURFACE,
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
            shrink_type: NEAREST_SURFACE,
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
        let skins = std::collections::HashMap::new();
        let worlds = std::collections::HashMap::new();
        let poses = std::collections::HashMap::new();
        let nodes = super::super::nodes_mesh::NodesContext::new(&[], &skins, &worlds, &poses);
        assert!(
            apply(
                &file,
                &object,
                object.modifiers[0].old,
                &mesh,
                &mut remaining,
                &nodes,
            )
            .is_none()
        );
        assert!(apply(&file, &object, 0, &mesh, &mut remaining, &nodes).is_none());
        assert_eq!(remaining, 1000);
    }

    #[test]
    fn bvh_matches_brute_force_bit_exact() {
        fn next_unit(state: &mut u64) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            ((*state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        }

        fn random_point(state: &mut u64, scale: f32) -> [f32; 3] {
            [
                next_unit(state) * scale,
                next_unit(state) * scale,
                next_unit(state) * scale,
            ]
        }

        fn push_tri(target: &mut Mesh, a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
            let base = target.positions.len() as i32;
            target.positions.extend_from_slice(&[a, b, c]);
            let normal = tri_normal(Vec3::from(a), Vec3::from(b), Vec3::from(c)).to_array();
            target.normals.extend_from_slice(&[normal, normal, normal]);
            target
                .corner_verts
                .extend_from_slice(&[base, base + 1, base + 2]);
            target.face_offsets.push(target.corner_verts.len() as i32);
        }

        fn brute_force_deform(
            source: &Mesh,
            target: &Mesh,
            settings: &Settings,
            to_target: Mat4,
            from_target: Mat4,
        ) -> Mesh {
            let tris = collect_tris(target).unwrap();
            let mut positions = source.positions.clone();
            for (i, p) in positions.iter_mut().enumerate() {
                let w = weight(source, settings, i);
                if w == 0.0 {
                    continue;
                }
                let original = Vec3::from(*p);
                let query = to_target.transform_point3(original);
                let hit = search_brute(query, target, &tris, settings);
                if hit.dist == f32::MAX {
                    continue;
                }
                let snapped = target_snap(query, &hit, target, &tris, settings).unwrap();
                let local = from_target.transform_point3(snapped);
                *p = original.lerp(local, w).to_array();
            }
            let mut output = source.clone();
            output.positions = positions;
            output.custom_normals = None;
            output.normals.clear();
            output
        }

        let mut state = 0x9e3779b97f4a7c15u64;
        let mut target = Mesh {
            face_offsets: Vec::with_capacity(301),
            corner_verts: Vec::with_capacity(900),
            positions: Vec::with_capacity(900),
            normals: Vec::with_capacity(900),
            ..Default::default()
        };
        target.face_offsets.push(0);
        for _ in 0..294 {
            let a = random_point(&mut state, 1.0);
            let b = random_point(&mut state, 1.0);
            let c = random_point(&mut state, 1.0);
            push_tri(&mut target, a, b, c);
        }
        for axis in 0..3 {
            for centre in [11.0f32, 9.0] {
                let mut corners = [
                    Vec3::new(-1.0, -1.0, 0.0),
                    Vec3::new(1.0, -1.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                ];
                for corner in &mut corners {
                    let mut array = [0.0f32; 3];
                    let mut k = 0;
                    for (d, slot) in array.iter_mut().enumerate() {
                        if d == axis {
                            *slot = centre;
                        } else {
                            *slot = corner.to_array()[k];
                            k += 1;
                        }
                    }
                    *corner = Vec3::from(array);
                }
                push_tri(
                    &mut target,
                    corners[0].to_array(),
                    corners[1].to_array(),
                    corners[2].to_array(),
                );
            }
        }
        assert_eq!(target.face_count(), 300);

        let mut source_positions = Vec::with_capacity(256);
        for i in 0..256 {
            let p = match i {
                0 => Vec3::new(10.0, 0.0, 0.0).to_array(),
                1 => Vec3::new(0.0, 10.0, 0.0).to_array(),
                2 => Vec3::new(0.0, 0.0, 10.0).to_array(),
                3 => Vec3::new(-10.0, 0.0, 0.0).to_array(),
                4 => Vec3::new(0.0, -10.0, 0.0).to_array(),
                5 => Vec3::new(0.0, 0.0, -10.0).to_array(),
                6 => target.positions[0],
                7 => target.positions[1],
                8 => target.positions[2],
                9 => target.positions[3],
                10 => {
                    let a = Vec3::from(target.positions[0]);
                    let b = Vec3::from(target.positions[1]);
                    ((a + b) * 0.5).to_array()
                }
                _ => random_point(&mut state, 2.0),
            };
            source_positions.push(p);
        }
        let source = Mesh {
            positions: source_positions,
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            ..Default::default()
        };

        for (shrink_type, mode, keep_dist) in
            [(NEAREST_SURFACE, 0, 0.0f32), (TARGET_PROJECT, 0, 0.0f32)]
        {
            let s = Settings {
                shrink_type,
                mode,
                keep_dist,
                group: None,
                invert: false,
            };
            let to_target = Mat4::IDENTITY;
            let from_target = Mat4::IDENTITY;
            let bvh_out = deform(&source, &target, &s, to_target, from_target).unwrap();
            let brute_out = brute_force_deform(&source, &target, &s, to_target, from_target);
            assert_eq!(bvh_out.positions.len(), brute_out.positions.len());
            for (a, b) in bvh_out
                .positions
                .iter()
                .flatten()
                .zip(brute_out.positions.iter().flatten())
            {
                assert_eq!(a.to_bits(), b.to_bits(), "{shrink_type} mismatch");
            }
            if shrink_type == NEAREST_SURFACE {
                assert_eq!(brute_out.positions[0], [11.0, 0.0, 0.0]);
            }
        }
    }
}
