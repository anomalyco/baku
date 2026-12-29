//! Parallel vertex transform, AABB frustum culling, 6-bit outcode clipping,
//! and triangle setup into deterministic [`TriChunk`]s.
use super::draw::{TileGrid, TriChunk};
use super::scene::{
    PreparedMesh, PreparedScene, TRI_SMOOTH, TRI_WIRE_0, TRI_WIRE_1, TRI_WIRE_2, TRI_WIRE_ALL,
    affine_row_major_to_mat4, bmesh_view_smooth_normals_validated, face_area, ngon_tri_wire_flags,
    quad_flip, unit_octahedron_mesh, validate_edges, validate_face,
};
use super::{Preset, Settings, Shading, View};
use crate::bmesh::{Face, Mesh};
use anyhow::{Result, ensure};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use rayon::prelude::*;
use std::collections::HashSet;

const OUT_NEAR: u8 = 1 << 0;
const OUT_FAR: u8 = 1 << 1;
const OUT_LEFT: u8 = 1 << 2;
const OUT_RIGHT: u8 = 1 << 3;
const OUT_BOTTOM: u8 = 1 << 4;
const OUT_TOP: u8 = 1 << 5;

const PAR_VERT_THRESHOLD: usize = 16_384;
const PAR_TRI_THRESHOLD: usize = 12_288;
const PAR_FACE_THRESHOLD: usize = 8_192;
const VERT_CHUNK_SIZE: usize = 4_096;
const TRI_CHUNK_SIZE: usize = 8_192;
const FACE_CHUNK_SIZE: usize = 4_096;

/// Transformed vertex (32 bytes, 2 per cache line).
#[derive(Clone, Copy, Default)]
struct ProjVert {
    p: [f32; 3],
    xy: [f32; 2],
    z: f32,
    inv_w: f32,
    code: u8,
}

#[derive(Clone, Copy, Default)]
struct ClipVert {
    p: Vec3,
    normal: Vec3,
    /// True only for incoming edges of the authored polygon.
    wire: bool,
}

#[inline(always)]
fn outcode(p: Vec3, w: f32, near: f32, far: f32) -> u8 {
    let mut c = 0u8;
    if p.z < near {
        c |= OUT_NEAR;
    }
    if p.z > far {
        c |= OUT_FAR;
    }
    if p.x < -w {
        c |= OUT_LEFT;
    }
    if p.x > w {
        c |= OUT_RIGHT;
    }
    if p.y < -w {
        c |= OUT_BOTTOM;
    }
    if p.y > w {
        c |= OUT_TOP;
    }
    c
}

#[inline(always)]
fn transform_clip(local_to_view: Mat4, view: &View, p: Vec3) -> Vec3 {
    let vp = local_to_view.transform_point3(p);
    let z = -vp.z;
    let w = if view.perspective { z } else { 1.0 };
    Vec3::new(
        vp.x * view.scale.x - view.shift_ndc.x * w,
        vp.y * view.scale.y - view.shift_ndc.y * w,
        z,
    )
}

#[inline(always)]
fn make_proj_vert(p: Vec3, view: &View, all_inside: bool) -> Result<ProjVert> {
    if !p.is_finite() {
        anyhow::bail!("projection overflow");
    }
    let w = if view.perspective { p.z } else { 1.0 };
    let code = if all_inside {
        0
    } else {
        outcode(p, w, view.near, view.far)
    };
    if code == 0 {
        let inv_w = if view.perspective { 1.0 / p.z } else { 1.0 };
        let xy = [
            (1.0 + p.x * inv_w) * view.half.x,
            (1.0 - p.y * inv_w) * view.half.y,
        ];
        let z = if view.perspective { inv_w } else { -p.z };
        Ok(ProjVert {
            p: p.to_array(),
            xy,
            z,
            inv_w,
            code: 0,
        })
    } else {
        Ok(ProjVert {
            p: p.to_array(),
            xy: [0.0; 2],
            z: 0.0,
            inv_w: 0.0,
            code,
        })
    }
}

/// Returns `None` if the AABB is completely outside the frustum, or
/// `Some(all_inside)` where `all_inside` is `true` only when all 8 corners are
/// strictly inside with a small rounding margin.
fn cull_aabb(
    bounds_min: Vec3,
    bounds_max: Vec3,
    local_to_view: Mat4,
    view: &View,
) -> Option<bool> {
    let xs = [bounds_min.x, bounds_max.x];
    let ys = [bounds_min.y, bounds_max.y];
    let zs = [bounds_min.z, bounds_max.z];
    let mut and_code = 0x3fu8;
    let mut strict_inside = true;
    let near_in = view.near * 1.001;
    let far_in = view.far * 0.999;
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let p = transform_clip(local_to_view, view, Vec3::new(x, y, z));
                if !p.is_finite() {
                    return Some(false);
                }
                let w = if view.perspective { p.z } else { 1.0 };
                let c = outcode(p, w, view.near, view.far);
                and_code &= c;
                if c != 0
                    || p.z <= near_in
                    || p.z >= far_in
                    || p.x.abs() >= w * 0.999
                    || p.y.abs() >= w * 0.999
                {
                    strict_inside = false;
                }
            }
        }
    }
    if and_code != 0 {
        None
    } else {
        Some(strict_inside)
    }
}

#[inline]
fn clip_plane(
    poly: &[ClipVert; 10],
    len: usize,
    out: &mut [ClipVert; 10],
    distance: impl Fn(Vec3) -> f32,
) -> usize {
    if len == 0 {
        return 0;
    }
    let mut a = poly[len - 1];
    let mut da = distance(a.p);
    let mut out_len = 0usize;
    for &b in &poly[..len] {
        let db = distance(b.p);
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            out[out_len] = ClipVert {
                p: a.p.lerp(b.p, t),
                normal: a.normal.lerp(b.normal, t),
                wire: da >= 0.0 && b.wire,
            };
            out_len += 1;
        }
        if db >= 0.0 {
            out[out_len] = b;
            out_len += 1;
        }
        a = b;
        da = db;
    }
    out_len
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_triangle(
    v0: ProjVert,
    v1: ProjVert,
    v2: ProjVert,
    wire_flags: u8,
    smooth: bool,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    flat_n: Vec3,
    view: &View,
    grid: TileGrid,
    s: &Settings,
    out: &mut TriChunk,
) {
    let c0 = v0.code;
    let c1 = v1.code;
    let c2 = v2.code;
    if (c0 & c1 & c2) != 0 {
        return;
    }
    let or_code = c0 | c1 | c2;
    if or_code == 0 {
        let xy = [
            Vec2::from_array(v0.xy),
            Vec2::from_array(v1.xy),
            Vec2::from_array(v2.xy),
        ];
        let z = [v0.z, v1.z, v2.z];
        let wire = [
            wire_flags & TRI_WIRE_0 != 0,
            wire_flags & TRI_WIRE_1 != 0,
            wire_flags & TRI_WIRE_2 != 0,
        ];
        let smooth_ns = smooth.then(|| [n0 * v0.inv_w, n1 * v1.inv_w, n2 * v2.inv_w]);
        out.push_tri(xy, z, flat_n, smooth_ns, wire, grid, s);
        return;
    }

    // Stack-only Sutherland-Hodgman clipping against only the crossed planes.
    let mut a = [ClipVert::default(); 10];
    let mut b = [ClipVert::default(); 10];
    a[0] = ClipVert {
        p: Vec3::from_array(v0.p),
        normal: if smooth { n0 } else { flat_n },
        wire: wire_flags & TRI_WIRE_1 != 0, // incoming 2 -> 0
    };
    a[1] = ClipVert {
        p: Vec3::from_array(v1.p),
        normal: if smooth { n1 } else { flat_n },
        wire: wire_flags & TRI_WIRE_2 != 0, // incoming 0 -> 1
    };
    a[2] = ClipVert {
        p: Vec3::from_array(v2.p),
        normal: if smooth { n2 } else { flat_n },
        wire: wire_flags & TRI_WIRE_0 != 0, // incoming 1 -> 2
    };
    let mut len = 3usize;

    if or_code & OUT_NEAR != 0 {
        len = clip_plane(&a, len, &mut b, |p| p.z - view.near);
        std::mem::swap(&mut a, &mut b);
    }
    if len >= 3 && (or_code & OUT_FAR != 0) {
        len = clip_plane(&a, len, &mut b, |p| view.far - p.z);
        std::mem::swap(&mut a, &mut b);
    }
    if len >= 3 && (or_code & OUT_LEFT != 0) {
        len = clip_plane(&a, len, &mut b, |p| view.w(p) + p.x);
        std::mem::swap(&mut a, &mut b);
    }
    if len >= 3 && (or_code & OUT_RIGHT != 0) {
        len = clip_plane(&a, len, &mut b, |p| view.w(p) - p.x);
        std::mem::swap(&mut a, &mut b);
    }
    if len >= 3 && (or_code & OUT_BOTTOM != 0) {
        len = clip_plane(&a, len, &mut b, |p| view.w(p) + p.y);
        std::mem::swap(&mut a, &mut b);
    }
    if len >= 3 && (or_code & OUT_TOP != 0) {
        len = clip_plane(&a, len, &mut b, |p| view.w(p) - p.y);
        std::mem::swap(&mut a, &mut b);
    }
    if len < 3 {
        return;
    }

    for j in 2..len {
        let corners = [a[0], a[j - 1], a[j]];
        let xy = corners.map(|v| view.project(v.p));
        let z = corners.map(|v| if view.perspective { 1.0 / v.p.z } else { -v.p.z });
        let wire = [
            corners[2].wire,
            j + 1 == len && corners[0].wire,
            j == 2 && corners[1].wire,
        ];
        let smooth_ns = smooth.then(|| corners.map(|v| v.normal / view.w(v.p)));
        out.push_tri(xy, z, flat_n, smooth_ns, wire, grid, s);
    }
}

fn normal_matrix(local_to_view: Mat4, flipped: bool) -> (Mat3, bool) {
    let m3 = Mat3::from_mat4(local_to_view);
    let det = m3.determinant();
    let mut nm = if det.is_finite() && det.abs() > 1e-20 {
        m3.inverse().transpose()
    } else {
        m3
    };
    if flipped {
        nm = -nm;
    }
    // Check whether columns are already unit-length (avoids per-vertex sqrt for rigid transforms).
    let is_unit = (nm.x_axis.length_squared() - 1.0).abs() < 1e-4
        && (nm.y_axis.length_squared() - 1.0).abs() < 1e-4
        && (nm.z_axis.length_squared() - 1.0).abs() < 1e-4;
    (nm, is_unit)
}

fn prepare_instance(
    mesh: &PreparedMesh,
    transform: Mat4,
    flipped: bool,
    view: &View,
    s: &Settings,
    grid: TileGrid,
    out_chunks: &mut Vec<TriChunk>,
) -> Result<()> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Ok(());
    }
    let is_identity = transform == Mat4::IDENTITY;
    let local_to_view = if is_identity {
        view.world_to_view
    } else {
        view.world_to_view * transform
    };
    ensure!(local_to_view.is_finite(), "projection overflow");

    let Some(all_inside) = cull_aabb(mesh.bounds_min, mesh.bounds_max, local_to_view, view) else {
        return Ok(());
    };

    let need_smooth =
        s.shading == Shading::Smooth || (s.shading != Shading::Flat && mesh.has_smooth);
    let need_flat = s.shading == Shading::Flat || (s.shading != Shading::Smooth && mesh.has_flat);

    let (nm, nm_unit) = if is_identity && !flipped {
        (Mat3::from_mat4(view.world_to_view), true)
    } else {
        normal_matrix(local_to_view, flipped)
    };

    let n_verts = mesh.positions.len();
    let smooth_src: &[[f32; 3]] = if need_smooth {
        mesh.smooth_normals()
    } else {
        &[]
    };
    let (verts, view_smooth) = if n_verts >= PAR_VERT_THRESHOLD {
        // Write directly into pre-allocated spare capacity in parallel to avoid
        // rayon's `collect::<Result<Vec<_>>>()` intermediate chunk list & copy,
        // and fuse smooth-normal transformation into the same barrier.
        let mut verts: Vec<ProjVert> = Vec::with_capacity(n_verts);
        let mut vsmooth: Vec<Vec3> = if need_smooth {
            Vec::with_capacity(n_verts)
        } else {
            Vec::new()
        };
        let v_spare = verts.spare_capacity_mut();
        if need_smooth {
            let n_spare = vsmooth.spare_capacity_mut();
            mesh.positions
                .par_chunks(VERT_CHUNK_SIZE)
                .zip(smooth_src.par_chunks(VERT_CHUNK_SIZE))
                .zip(v_spare.par_chunks_mut(VERT_CHUNK_SIZE))
                .zip(n_spare.par_chunks_mut(VERT_CHUNK_SIZE))
                .try_for_each(|(((ps, ns), vd), nd)| {
                    for i in 0..ps.len() {
                        let p = transform_clip(local_to_view, view, Vec3::from_array(ps[i]));
                        vd[i].write(make_proj_vert(p, view, all_inside)?);
                        let vn = nm * Vec3::from_array(ns[i]);
                        nd[i].write(if nm_unit { vn } else { vn.normalize_or_zero() });
                    }
                    Ok::<(), anyhow::Error>(())
                })?;
            // SAFETY: Every element in `0..n_verts` was initialized above without error.
            unsafe {
                verts.set_len(n_verts);
                vsmooth.set_len(n_verts);
            }
        } else {
            mesh.positions
                .par_chunks(VERT_CHUNK_SIZE)
                .zip(v_spare.par_chunks_mut(VERT_CHUNK_SIZE))
                .try_for_each(|(ps, vd)| {
                    for i in 0..ps.len() {
                        let p = transform_clip(local_to_view, view, Vec3::from_array(ps[i]));
                        vd[i].write(make_proj_vert(p, view, all_inside)?);
                    }
                    Ok::<(), anyhow::Error>(())
                })?;
            // SAFETY: Every element in `0..n_verts` was initialized above without error.
            unsafe {
                verts.set_len(n_verts);
            }
        }
        (verts, vsmooth)
    } else {
        let mut v = Vec::with_capacity(n_verts);
        for &raw in &mesh.positions {
            let p = transform_clip(local_to_view, view, Vec3::from_array(raw));
            v.push(make_proj_vert(p, view, all_inside)?);
        }
        let vs = if need_smooth {
            smooth_src
                .iter()
                .map(|&raw| {
                    let vn = nm * Vec3::from_array(raw);
                    if nm_unit { vn } else { vn.normalize_or_zero() }
                })
                .collect()
        } else {
            Vec::new()
        };
        (v, vs)
    };

    let face_normals: &[[f32; 3]] = if need_flat { mesh.face_normals() } else { &[] };
    let wire = s.preset == Preset::Wireframe;
    let force_smooth = s.shading == Shading::Smooth;
    let force_flat = s.shading == Shading::Flat;

    let process_range = |start: usize, end: usize| -> TriChunk {
        let mut chunk = TriChunk::new(grid, ((end - start) / 2).max(64), wire, need_smooth);
        for ti in start..end {
            let [i0, i1, i2] = mesh.indices[ti];
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            let v0 = verts[i0];
            let v1 = verts[i1];
            let v2 = verts[i2];
            if !all_inside && (v0.code & v1.code & v2.code) != 0 {
                continue;
            }
            let flags = mesh.tri_flags[ti];
            let smooth = force_smooth || (!force_flat && (flags & TRI_SMOOTH != 0));
            if smooth {
                emit_triangle(
                    v0,
                    v1,
                    v2,
                    flags,
                    true,
                    view_smooth[i0],
                    view_smooth[i1],
                    view_smooth[i2],
                    Vec3::ZERO,
                    view,
                    grid,
                    s,
                    &mut chunk,
                );
            } else {
                let fn_view = nm * Vec3::from_array(face_normals[ti]);
                emit_triangle(
                    v0,
                    v1,
                    v2,
                    flags,
                    false,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    fn_view,
                    view,
                    grid,
                    s,
                    &mut chunk,
                );
            }
        }
        chunk
    };

    let n_tris = mesh.indices.len();
    if n_tris >= PAR_TRI_THRESHOLD {
        let num_chunks = n_tris.div_ceil(TRI_CHUNK_SIZE);
        let built: Vec<TriChunk> = (0..num_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * TRI_CHUNK_SIZE;
                let end = (start + TRI_CHUNK_SIZE).min(n_tris);
                process_range(start, end)
            })
            .collect();
        out_chunks.extend(built);
    } else {
        out_chunks.push(process_range(0, n_tris));
    }
    Ok(())
}

/// Transform, cull, clip, and set up all instances of a [`PreparedScene`].
pub(super) fn prepare_scene(
    scene: &PreparedScene,
    view: &View,
    s: &Settings,
    sample_w: usize,
    sample_h: usize,
) -> Result<(Vec<TriChunk>, TileGrid)> {
    let chunk_count = |mesh: &PreparedMesh| {
        let n = mesh.indices.len();
        if n == 0 {
            0usize
        } else if n >= PAR_TRI_THRESHOLD {
            n.div_ceil(TRI_CHUNK_SIZE)
        } else {
            1
        }
    };
    let est_chunks: usize = scene
        .instances
        .iter()
        .map(|inst| chunk_count(&inst.mesh))
        .sum::<usize>()
        .saturating_add(
            scene
                .instance_clouds
                .iter()
                .map(|cloud| chunk_count(&cloud.mesh).saturating_mul(cloud.transforms.len()))
                .sum::<usize>(),
        )
        .saturating_add(
            scene
                .point_clouds
                .iter()
                .map(|cloud| {
                    chunk_count(&unit_octahedron_mesh()).saturating_mul(cloud.points.len())
                })
                .sum::<usize>(),
        );
    let grid = TileGrid::new(sample_w, sample_h, est_chunks);
    let mut chunks = Vec::with_capacity(est_chunks);
    for inst in &scene.instances {
        prepare_instance(
            &inst.mesh,
            inst.transform,
            inst.flipped,
            view,
            s,
            grid,
            &mut chunks,
        )?;
    }
    for cloud in &scene.instance_clouds {
        if cloud.transforms.is_empty() {
            continue;
        }
        for m in cloud.transforms.iter() {
            let transform = cloud.parent * affine_row_major_to_mat4(m);
            let flipped = Mat3::from_mat4(transform).determinant() < 0.0;
            prepare_instance(&cloud.mesh, transform, flipped, view, s, grid, &mut chunks)?;
        }
    }
    if !scene.point_clouds.is_empty() {
        let octahedron = unit_octahedron_mesh();
        for cloud in &scene.point_clouds {
            let parent = cloud.parent;
            let parent_flipped = Mat3::from_mat4(parent).determinant() < 0.0;
            for &p in cloud.points.iter() {
                if !p.iter().all(|v| v.is_finite()) || p[3] <= 0.0 {
                    continue;
                }
                let transform = parent
                    * Mat4::from_scale_rotation_translation(
                        Vec3::splat(p[3]),
                        Quat::IDENTITY,
                        Vec3::new(p[0], p[1], p[2]),
                    );
                prepare_instance(
                    &octahedron,
                    transform,
                    parent_flipped,
                    view,
                    s,
                    grid,
                    &mut chunks,
                )?;
            }
        }
    }
    Ok((chunks, grid))
}

#[allow(clippy::too_many_arguments)]
fn process_bmesh_face_chunk(
    faces: &[Face],
    positions: &[Vec3],
    verts: &[ProjVert],
    view_smooth: &[Vec3],
    already_validated: bool,
    view: &View,
    grid: TileGrid,
    s: &Settings,
) -> Result<TriChunk> {
    let n = positions.len();
    let wire = s.preset == Preset::Wireframe;
    let force_smooth = s.shading == Shading::Smooth;
    let force_flat = s.shading == Shading::Flat;
    let mut chunk = TriChunk::new(grid, faces.len(), wire, !view_smooth.is_empty());
    let mut scratch_set = HashSet::new();
    let mut scratch_tris = Vec::new();
    let w2v = view.world_to_view;

    for f in faces {
        if !already_validated {
            ensure!(validate_face(f, n, &mut scratch_set), "invalid face");
        }
        let smooth = force_smooth || (!force_flat && f.smooth);
        let corners = f.corners.as_slice();
        let count = corners.len();

        let flat_n = if smooth {
            Vec3::ZERO
        } else {
            w2v.transform_vector3(face_area(f, positions))
        };

        let mut emit = |i0: usize, i1: usize, i2: usize, wf: u8| {
            let (v0, v1, v2) = (verts[i0], verts[i1], verts[i2]);
            if (v0.code & v1.code & v2.code) != 0 {
                return;
            }
            if smooth {
                emit_triangle(
                    v0,
                    v1,
                    v2,
                    wf,
                    true,
                    view_smooth[i0],
                    view_smooth[i1],
                    view_smooth[i2],
                    Vec3::ZERO,
                    view,
                    grid,
                    s,
                    &mut chunk,
                );
            } else {
                emit_triangle(
                    v0,
                    v1,
                    v2,
                    wf,
                    false,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    Vec3::ZERO,
                    flat_n,
                    view,
                    grid,
                    s,
                    &mut chunk,
                );
            }
        };

        match count {
            3 => {
                emit(
                    corners[0].vertex,
                    corners[1].vertex,
                    corners[2].vertex,
                    TRI_WIRE_ALL,
                );
            }
            4 => {
                let i0 = corners[0].vertex;
                let i1 = corners[1].vertex;
                let i2 = corners[2].vertex;
                let i3 = corners[3].vertex;
                if (verts[i0].code & verts[i1].code & verts[i2].code & verts[i3].code) != 0 {
                    continue;
                }
                if quad_flip(
                    positions[i0].to_array(),
                    positions[i1].to_array(),
                    positions[i2].to_array(),
                    positions[i3].to_array(),
                ) {
                    emit(i0, i1, i3, TRI_WIRE_1 | TRI_WIRE_2);
                    emit(i1, i2, i3, TRI_WIRE_0 | TRI_WIRE_2);
                } else {
                    emit(i0, i1, i2, TRI_WIRE_0 | TRI_WIRE_2);
                    emit(i0, i2, i3, TRI_WIRE_0 | TRI_WIRE_1);
                }
            }
            _ => {
                crate::triangulate::triangles(
                    count,
                    |i| positions[corners[i].vertex].to_array(),
                    &mut scratch_tris,
                )?;
                for &tri in &scratch_tris {
                    let wf = ngon_tri_wire_flags(tri, count);
                    emit(
                        corners[tri[0]].vertex,
                        corners[tri[1]].vertex,
                        corners[tri[2]].vertex,
                        wf,
                    );
                }
            }
        }
    }
    Ok(chunk)
}

/// Direct fast path for `render(&Mesh, ...)` (`cpu_raw`): validates, transforms,
/// triangulates, clips, and sets up triangles in parallel with zero intermediate
/// `PreparedMesh` allocation and zero per-face `BTreeSet`.
pub(super) fn prepare_bmesh(
    mesh: &Mesh,
    view: &View,
    s: &Settings,
    sample_w: usize,
    sample_h: usize,
) -> Result<(Vec<TriChunk>, TileGrid)> {
    let n = mesh.positions.len();
    validate_edges(&mesh.edges, n)?;

    let w2v = view.world_to_view;
    let verts: Vec<ProjVert> = if n >= PAR_VERT_THRESHOLD {
        let mut verts: Vec<ProjVert> = Vec::with_capacity(n);
        let spare = verts.spare_capacity_mut();
        mesh.positions
            .par_chunks(VERT_CHUNK_SIZE)
            .zip(spare.par_chunks_mut(VERT_CHUNK_SIZE))
            .try_for_each(|(ps, vd)| {
                for i in 0..ps.len() {
                    let p = ps[i];
                    ensure!(p.is_finite(), "nonfinite position");
                    vd[i].write(make_proj_vert(transform_clip(w2v, view, p), view, false)?);
                }
                Ok::<(), anyhow::Error>(())
            })?;
        // SAFETY: Every element in `0..n` was initialized above without error.
        unsafe {
            verts.set_len(n);
        }
        verts
    } else {
        let mut v = Vec::with_capacity(n);
        for &p in &mesh.positions {
            ensure!(p.is_finite(), "nonfinite position");
            v.push(make_proj_vert(transform_clip(w2v, view, p), view, false)?);
        }
        v
    };

    let n_faces = mesh.faces.len();
    let need_smooth = s.shading == Shading::Smooth
        || (s.shading != Shading::Flat
            && if n_faces >= PAR_FACE_THRESHOLD {
                mesh.faces.par_iter().any(|f| f.smooth)
            } else {
                mesh.faces.iter().any(|f| f.smooth)
            });

    let (view_smooth, already_validated) = if need_smooth {
        (bmesh_view_smooth_normals_validated(mesh, w2v)?, true)
    } else {
        (Vec::new(), false)
    };

    let est_chunks = if n_faces == 0 {
        0
    } else if n_faces >= PAR_FACE_THRESHOLD {
        n_faces.div_ceil(FACE_CHUNK_SIZE)
    } else {
        1
    };
    let grid = TileGrid::new(sample_w, sample_h, est_chunks);
    if n_faces == 0 {
        return Ok((Vec::new(), grid));
    }

    let chunks = if n_faces >= PAR_FACE_THRESHOLD {
        mesh.faces
            .par_chunks(FACE_CHUNK_SIZE)
            .map(|fc| {
                process_bmesh_face_chunk(
                    fc,
                    &mesh.positions,
                    &verts,
                    &view_smooth,
                    already_validated,
                    view,
                    grid,
                    s,
                )
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![process_bmesh_face_chunk(
            &mesh.faces,
            &mesh.positions,
            &verts,
            &view_smooth,
            already_validated,
            view,
            grid,
            s,
        )?]
    };
    Ok((chunks, grid))
}
