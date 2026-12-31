//! Geometry edits are evaluated in local space; operands and measurements
//! use the same resolved world matrices as a rendered frame.
use super::*;
use ba_core::bmesh::{Corner as BmCorner, Face as BmFace, Mesh as BMesh};
use ba_geonodes_gpu::{
    Array as GnArray, Engine as GnEngine, Mesh as GnMesh, Mirror as GnMirror,
    Modifier as GnModifier, Solidify as GnSolidify, Subsurf as GnSubsurf,
    Topology as GnTopology,
};
use ba_shape::{Geometry as Triangles, model};
use ba_remesh_gpu::{Decimate as RemeshDecimate, Mesh as RemeshMesh, Settings as RemeshSettings};
use glam::{Mat4, Vec2, Vec3};
use serde_json::json;

pub(crate) const AUTO: f32 = 60.;

pub const BA_MOD_SUBSURF: u32 = 0;
pub const BA_MOD_BEVEL: u32 = 1;
pub const BA_MOD_SOLIDIFY: u32 = 2;
pub const BA_MOD_DISPLACE: u32 = 3;
pub const BA_MOD_SHRINKWRAP: u32 = 4;
pub const BA_MOD_DATA_TRANSFER: u32 = 5;
pub const BA_MOD_ARMATURE: u32 = 6;
pub const BA_MOD_MASK: u32 = 7;
pub const BA_MOD_MESH_SEQUENCE_CACHE: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaModifierSpec {
    pub kind: u32,
    pub param0: f32,
    pub param1: f32,
    pub param2: f32,
    pub param3: f32,
    pub count: u32,
    pub flags: u32,
    pub target_id: u32,
    pub text: *const c_char,
}

#[derive(Clone)]
pub(crate) struct ModifierEntry {
    pub name: String,
    pub kind: u32,
    pub param0: f32,
    pub param1: f32,
    pub count: u32,
    pub flags: u32,
    pub target_id: u32,
    pub text: String,
}

pub(crate) fn unpack(g: &Geometry) -> Triangles {
    let mut indices = vec![];
    for f in g.face_offsets.windows(2) {
        let face = &g.corner_verts[f[0] as usize..f[1] as usize];
        for bc in face[1..].windows(2) {
            indices.push([face[0] as u32, bc[0] as u32, bc[1] as u32]);
        }
    }
    Triangles {
        positions: g.positions.clone(),
        indices,
    }
}

pub(crate) fn world(d: &mut Document, id: u32) -> Result<(Triangles, Mat4)> {
    let scene = if d.film.objects.bound(id)
        || d.film.objects.rigid.contains_key(&id)
        || d.film.assets.iter().any(|a| a.contains(id))
        || d.film.has_tracks(id)
        || d.film.modifiers.contains_key(&id)
    {
        d.film.geometry(&d.scene, d.film.frame)?
    } else {
        std::borrow::Cow::Borrowed(&d.scene)
    };
    world_in(&scene, id)
}

// Batch queries resolve the animated scene once, then transform each mesh.
pub(crate) fn world_in(scene: &Scene, id: u32) -> Result<(Triangles, Mat4)> {
    let obj = scene
        .meshes
        .get(id as usize)
        .ok_or_else(|| invalid("mesh index"))?;
    let mut g = unpack(&obj.geometry);
    let matrix = scene::mat4_from_transform(&obj.transform).map_err(engine)?;
    for p in &mut g.positions {
        *p = matrix.transform_point3((*p).into()).into();
    }
    if matrix.determinant() < 0. {
        for t in &mut g.indices {
            t.swap(0, 1);
        }
    }
    Ok((g, matrix))
}

fn pack(g: Triangles) -> Result<Geometry> {
    film::triangles(g.positions, g.indices.into_flattened())
}

pub(crate) fn to_bmesh(g: &Geometry) -> Result<BMesh> {
    let positions: Vec<Vec3> = g.positions.iter().map(|&p| Vec3::from(p)).collect();
    let has_uvs = g.uvs.len() == g.corner_verts.len() && !g.uvs.is_empty();
    let mut faces = Vec::with_capacity(g.face_offsets.len().saturating_sub(1));
    for (fi, w) in g.face_offsets.windows(2).enumerate() {
        let start = w[0] as usize;
        let end = w[1] as usize;
        if end < start || end > g.corner_verts.len() || end - start < 3 {
            return Err(invalid("malformed face topology"));
        }
        let mut corners = Vec::with_capacity(end - start);
        for ci in start..end {
            let v = g.corner_verts[ci];
            if v < 0 || v as usize >= positions.len() {
                return Err(invalid("corner vertex out of range"));
            }
            let uv = if has_uvs {
                Vec2::from(g.uvs[ci])
            } else {
                Vec2::ZERO
            };
            corners.push(BmCorner {
                vertex: v as usize,
                uv,
            });
        }
        let mat = g
            .material_indices
            .get(fi)
            .copied()
            .unwrap_or(0)
            .max(0) as u32;
        faces.push(BmFace {
            corners,
            material: mat,
            smooth: true,
        });
    }
    let edges: Vec<[usize; 2]> = g
        .edges
        .iter()
        .filter_map(|&[a, b]| {
            if a >= 0 && b >= 0 && a != b && (a as usize) < positions.len() && (b as usize) < positions.len() {
                Some([a as usize, b as usize])
            } else {
                None
            }
        })
        .collect();
    Ok(BMesh {
        positions,
        edges,
        faces,
        attrs: Default::default(),
    })
}

pub(crate) fn from_bmesh(bm: &BMesh, had_uvs: bool, had_materials: bool) -> Result<Geometry> {
    if bm.positions.is_empty() || bm.faces.is_empty() {
        return Err(invalid("bmesh operation produced empty mesh"));
    }
    let positions: Vec<[f32; 3]> = bm.positions.iter().map(|p| p.to_array()).collect();
    let mut corner_verts = Vec::new();
    let mut face_offsets = Vec::with_capacity(bm.faces.len() + 1);
    let mut uvs = Vec::new();
    let mut material_indices = Vec::new();
    face_offsets.push(0i32);
    for f in &bm.faces {
        for c in &f.corners {
            corner_verts.push(i32::try_from(c.vertex).map_err(|_| invalid("vertex overflow"))?);
            if had_uvs {
                uvs.push(c.uv.to_array());
            }
        }
        face_offsets.push(i32::try_from(corner_verts.len()).map_err(|_| invalid("corner overflow"))?);
        if had_materials {
            material_indices.push(f.material as i32);
        }
    }
    let edges: Vec<[i32; 2]> = bm
        .edges
        .iter()
        .map(|&[a, b]| [a as i32, b as i32])
        .collect();
    Ok(Geometry {
        positions,
        edges,
        corner_verts,
        face_offsets,
        uvs,
        material_indices,
    })
}

pub(crate) fn to_gn_mesh(e: &GnEngine, g: &Geometry) -> Result<(GnMesh, bool)> {
    let positions: Vec<Vec3> = g.positions.iter().map(|&p| Vec3::from(p)).collect();
    let mut topo = GnTopology::default();
    for w in g.face_offsets.windows(2) {
        let start = w[0] as usize;
        let end = w[1] as usize;
        let face: Vec<u32> = g.corner_verts[start..end].iter().map(|&i| i as u32).collect();
        topo.push(&face);
    }
    let has_uvs = g.uvs.len() == g.corner_verts.len() && !g.uvs.is_empty();
    let mut vert_uvs = vec![Vec2::ZERO; positions.len()];
    if has_uvs {
        for (&v, &uv) in g.corner_verts.iter().zip(&g.uvs) {
            if let Some(slot) = vert_uvs.get_mut(v as usize) {
                *slot = Vec2::from(uv);
            }
        }
    }
    let face_count = topo.face_count();
    let materials: Vec<u32> = if g.material_indices.len() == face_count {
        g.material_indices.iter().map(|&m| m.max(0) as u32).collect()
    } else {
        vec![0; face_count]
    };
    let smooth = vec![1u32; face_count];
    let mut mesh = GnMesh::new(e, &positions, topo, &vert_uvs).map_err(engine)?;
    mesh.materials = e.upload(&materials).map_err(engine)?;
    mesh.smooth = e.upload(&smooth).map_err(engine)?;
    Ok((mesh, has_uvs))
}

fn remap_corner_uvs(
    op: &GnModifier,
    before: &GnMesh,
    after: &GnMesh,
    old: &Geometry,
    has_uvs: bool,
) -> Result<Option<Vec<[f32; 2]>>> {
    if !has_uvs {
        return Ok(None);
    }
    let uvs = ba_core::blend_bridge::remap_modifier_uvs(op, before, after, &old.uvs)
        .map_err(engine)?;
    Ok(Some(uvs))
}

pub(crate) fn from_gn_mesh(
    e: &GnEngine,
    m: &GnMesh,
    corner_uvs: Option<&[[f32; 2]]>,
    had_materials: bool,
) -> Result<Geometry> {
    let pos_v4 = e.download(&m.positions).map_err(engine)?;
    let mats = e.download(&m.materials).map_err(engine)?;
    let positions: Vec<[f32; 3]> = pos_v4.into_iter().map(|v| [v.x, v.y, v.z]).collect();
    let corner_verts: Vec<i32> = m.topology.indices.iter().map(|&i| i as i32).collect();
    let face_offsets: Vec<i32> = m.topology.face_offsets.iter().map(|&i| i as i32).collect();
    let uvs: Vec<[f32; 2]> = match corner_uvs {
        Some(values) => {
            if values.len() != corner_verts.len() {
                return Err(invalid("remapped UV count does not match output corners"));
            }
            values.to_vec()
        }
        None => Vec::new(),
    };
    let material_indices = if had_materials && mats.len() == m.topology.face_count() {
        mats.into_iter().map(|x| x as i32).collect()
    } else {
        Vec::new()
    };
    Ok(Geometry {
        positions,
        edges: Vec::new(),
        corner_verts,
        face_offsets,
        uvs,
        material_indices,
    })
}

pub(crate) fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

fn apply_shrinkwrap_geo(
    geo: &mut Geometry,
    src_mat: Mat4,
    target_tris: &Triangles,
    offset: f32,
) -> Result {
    if target_tris.indices.is_empty() {
        return Err(invalid("shrinkwrap target has no triangles"));
    }
    let inv = src_mat.inverse();
    let tri_data: Vec<(Vec3, Vec3, Vec3, Vec3)> = target_tris
        .indices
        .iter()
        .map(|&[i0, i1, i2]| {
            let a = Vec3::from(target_tris.positions[i0 as usize]);
            let b = Vec3::from(target_tris.positions[i1 as usize]);
            let c = Vec3::from(target_tris.positions[i2 as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            (a, b, c, n)
        })
        .collect();
    for pos in &mut geo.positions {
        let wp = src_mat.transform_point3(Vec3::from(*pos));
        let mut best_d2 = f32::INFINITY;
        let mut best_pt = wp;
        let mut best_n = Vec3::Z;
        for &(a, b, c, n) in &tri_data {
            let q = closest_point_on_triangle(wp, a, b, c);
            let d2 = wp.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pt = q;
                best_n = n;
            }
        }
        let snapped = best_pt + best_n * offset;
        *pos = inv.transform_point3(snapped).to_array();
    }
    Ok(())
}

unsafe fn points<'a, const N: usize>(p: *const f32, n: usize) -> Result<&'a [[f32; N]]> {
    if n == 0 || n > isize::MAX as usize / (4 * N) {
        return Err(invalid("point count"));
    }
    let data = unsafe {
        std::slice::from_raw_parts(pointer(p.cast_mut())?.as_ptr().cast::<[f32; N]>(), n)
    };
    if !data.iter().flatten().all(|v| v.is_finite()) {
        return Err(invalid("nonfinite profile or path"));
    }
    Ok(data)
}

/// # Safety
/// name and out are valid for the call. Commit only after bevel succeeds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_rounded_box(
    scene: u64,
    name: *const c_char,
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
    segments: u32,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let name = unsafe { text(name)? };
            let id = crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::rounded_box(ctx, &name, x, y, z, radius, segments)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| {
        let out = pointer(out)?;
        let name = unsafe { text(name)? };
        let base = unpack(&film::primitive(0, x, y, z, 0)?);
        let geometry = pack(
            model::bevel(&base, radius, segments as usize)
                .map_err(|e| engine(anyhow::anyhow!("bevel on object '{name}': {e:#}")))?,
        )?;
        let id = film::insert_mesh(d, name, geometry, true)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// Profile contains np pairs; path contains nt triples (ignored for lathe).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_profile(
    scene: u64,
    name: *const c_char,
    profile: *const f32,
    np: usize,
    path: *const f32,
    nt: usize,
    segments: u32,
    closed: u32,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let (name, out, p) = unsafe { (text(name)?, pointer(out)?, points::<2>(profile, np)?) };
            let id = if segments == 0 {
                let path = unsafe { points::<3>(path, nt)? };
                crate::engine::with_engine(scene, |ctx| {
                    crate::engine::mesh_ops::profile(ctx, &name, p, path, 0, closed != 0)
                })?
            } else {
                crate::engine::with_engine(scene, |ctx| {
                    crate::engine::mesh_ops::profile(ctx, &name, p, &[], segments, closed != 0)
                })?
            };
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| {
        let (name, out, p) = unsafe { (text(name)?, pointer(out)?, points::<2>(profile, np)?) };
        let g = if segments == 0 {
            model::sweep(p, unsafe { points::<3>(path, nt)? })
        } else {
            model::lathe(p, segments as usize, closed != 0)
        }
        .map_err(engine)?;
        let id = film::insert_mesh(d, name, pack(g)?, true)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_shading(scene: u64, id: u32, angle: f32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| crate::engine::mesh_ops::shading(ctx, id, angle))
        });
    }
    film::edit(scene, |d| {
        film::mesh(d, id)?;
        if angle == -1. {
            d.film.smooth.remove(&id);
        } else if (0.0..=180.).contains(&angle) {
            d.film.smooth.insert(id, angle);
        } else {
            return Err(invalid(
                "smooth angle must be 0..180 degrees or -1 for flat",
            ));
        }
        Ok(())
    })
}

fn replace(d: &mut Document, id: u32, g: Triangles) -> Result {
    if d.film.objects.bound(id) {
        return Err(invalid(
            "model before binding attributes, morphs, curves or cloth",
        ));
    }
    let geo = &mut film::mesh(d, id)?.geometry;
    let mut new = pack(g)?;
    if let Some(&mat) = geo.material_indices.first() {
        if geo.material_indices.iter().any(|&m| m != mat) {
            return Err(invalid("model before assigning multiple materials"));
        }
        new.material_indices = vec![mat; new.face_offsets.len() - 1];
    }
    if geo.corner_verts == new.corner_verts && geo.face_offsets == new.face_offsets {
        new.uvs = std::mem::take(&mut geo.uvs);
    }
    *geo = new;
    Ok(())
}

fn replace_geometry(d: &mut Document, id: u32, new: Geometry) -> Result {
    if d.film.objects.bound(id) {
        return Err(invalid(
            "model before binding attributes, morphs, curves or cloth",
        ));
    }
    let geo = &mut film::mesh(d, id)?.geometry;
    let mut out = new;
    if out.material_indices.is_empty()
        && let Some(&mat) = geo.material_indices.first()
    {
        out.material_indices = vec![mat; out.face_offsets.len().saturating_sub(1)];
    }
    *geo = out;
    d.film.custom_normals.remove(&id);
    Ok(())
}

fn run_bmesh_op(geo: &Geometry, op: serde_json::Value) -> Result<Geometry> {
    let had_uvs = geo.uvs.len() == geo.corner_verts.len() && !geo.uvs.is_empty();
    let had_mats = !geo.material_indices.is_empty();
    let bm = to_bmesh(geo)?;
    let out = bm.apply(&[op]).map_err(engine)?;
    from_bmesh(&out, had_uvs, had_mats)
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_bevel(
    scene: u64,
    id: u32,
    width: f32,
    segments: u32,
    profile: f32,
    affect_verts: u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            if !width.is_finite()
                || width <= 0.0
                || segments == 0
                || !profile.is_finite()
                || !(0.0..=1.0).contains(&profile)
                || affect_verts > 1
            {
                return Err(invalid("invalid bevel parameters"));
            }
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::bevel(
                    ctx,
                    id,
                    width,
                    segments,
                    profile,
                    affect_verts == 1,
                )
            })
        });
    }
    film::edit(scene, |d| {
        if !width.is_finite()
            || width <= 0.0
            || segments == 0
            || !profile.is_finite()
            || !(0.0..=1.0).contains(&profile)
            || affect_verts > 1
        {
            return Err(invalid("invalid bevel parameters"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let affect = if affect_verts == 1 {
            "VERTICES"
        } else {
            "EDGES"
        };
        let out = run_bmesh_op(
            &geo,
            json!({
                "op": "bevel",
                "offset": width,
                "segments": segments,
                "profile": profile,
                "affect": affect,
                "clamp_overlap": true,
            }),
        )?;
        replace_geometry(d, id, out)?;
        d.film.smooth.insert(id, AUTO);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_subdivide(
    scene: u64,
    id: u32,
    cuts: u32,
    smoothness: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::subdivide(ctx, id, cuts, smoothness)
            })
        });
    }
    film::edit(scene, |d| {
        if cuts == 0 || !smoothness.is_finite() || smoothness < 0.0 {
            return Err(invalid("invalid subdivide parameters"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let out = run_bmesh_op(
            &geo,
            json!({
                "op": "subdivide",
                "cuts": cuts,
                "smoothness": smoothness,
            }),
        )?;
        replace_geometry(d, id, out)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_extrude(
    scene: u64,
    id: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    scale: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::extrude(ctx, id, ox, oy, oz, scale)
            })
        });
    }
    film::edit(scene, |d| {
        if ![ox, oy, oz, scale].into_iter().all(f32::is_finite) || scale <= 0.0 {
            return Err(invalid("invalid extrude parameters"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let out = run_bmesh_op(
            &geo,
            json!({
                "op": "extrude",
                "offset": [ox, oy, oz],
                "scale": scale,
            }),
        )?;
        replace_geometry(d, id, out)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_solidify(
    scene: u64,
    id: u32,
    thickness: f32,
    offset: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::solidify(ctx, id, thickness, offset)
            })
        });
    }
    film::edit(scene, |d| {
        if !thickness.is_finite() || thickness == 0.0 || !offset.is_finite() {
            return Err(invalid("invalid solidify parameters"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let had_mats = !geo.material_indices.is_empty();
        let eng = GnEngine::cpu();
        let (gn, has_uvs) = to_gn_mesh(&eng, &geo)?;
        let op = GnSolidify {
            thickness,
            offset,
            rim: true,
        };
        let out_gn = op.apply(&eng, &gn).map_err(engine)?;
        let corner_uvs =
            remap_corner_uvs(&GnModifier::Solidify(op), &gn, &out_gn, &geo, has_uvs)?;
        let out = from_gn_mesh(&eng, &out_gn, corner_uvs.as_deref(), had_mats)?;
        replace_geometry(d, id, out)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_smooth_verts(
    scene: u64,
    id: u32,
    factor: f32,
    iterations: u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::smooth_verts(ctx, id, factor, iterations)
            })
        });
    }
    film::edit(scene, |d| {
        if !factor.is_finite() || !(0.0..=1.0).contains(&factor) || iterations == 0 {
            return Err(invalid("invalid smooth_verts parameters"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let out = run_bmesh_op(
            &geo,
            json!({
                "op": "smooth",
                "factor": factor,
                "iterations": iterations,
            }),
        )?;
        replace_geometry(d, id, out)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_recalc_normals(scene: u64, id: u32, inside: u32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            if inside > 1 {
                return Err(invalid("inside must be 0 or 1"));
            }
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::recalc_normals(ctx, id, inside == 1)
            })
        });
    }
    film::edit(scene, |d| {
        if inside > 1 {
            return Err(invalid("inside must be 0 or 1"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let had_uvs = geo.uvs.len() == geo.corner_verts.len() && !geo.uvs.is_empty();
        let had_mats = !geo.material_indices.is_empty();
        let bm = to_bmesh(&geo)?;
        let mut out = bm.apply(&[json!({ "op": "recalc_normals" })]).map_err(engine)?;
        if inside == 1 {
            for f in &mut out.faces {
                f.corners.reverse();
            }
        }
        let next = from_bmesh(&out, had_uvs, had_mats)?;
        replace_geometry(d, id, next)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_merge_by_distance(scene: u64, id: u32, distance: f32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::merge_by_distance(ctx, id, distance)
            })
        });
    }
    film::edit(scene, |d| {
        if !distance.is_finite() || distance <= 0.0 {
            return Err(invalid("invalid merge distance"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let out = run_bmesh_op(
            &geo,
            json!({
                "op": "merge_by_distance",
                "distance": distance,
            }),
        )?;
        replace_geometry(d, id, out)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_remesh(scene: u64, id: u32, voxel_size: f32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::remesh(ctx, id, voxel_size)
            })
        });
    }
    film::edit(scene, |d| {
        if !voxel_size.is_finite() || voxel_size <= 0.0 {
            return Err(invalid("invalid remesh voxel_size"));
        }
        let tri = unpack(&film::mesh(d, id)?.geometry);
        let input = RemeshMesh {
            positions: tri.positions,
            triangles: tri.indices,
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(engine)?;
        let remeshed = ba_remesh_gpu::remesh(
            &gpu.device,
            &gpu.queue,
            &input,
            RemeshSettings {
                voxel_size,
                ..Default::default()
            },
        )
        .map_err(engine)?;
        replace(
            d,
            id,
            Triangles {
                positions: remeshed.positions,
                indices: remeshed.triangles,
            },
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_decimate(scene: u64, id: u32, ratio: f32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::decimate(ctx, id, ratio)
            })
        });
    }
    film::edit(scene, |d| {
        if !ratio.is_finite() || !(0.001..=1.0).contains(&ratio) {
            return Err(invalid("decimate ratio must be in (0, 1]"));
        }
        let tri = unpack(&film::mesh(d, id)?.geometry);
        let target_tris = ((tri.indices.len() as f32) * ratio).round().max(4.0) as usize;
        let input = RemeshMesh {
            positions: tri.positions,
            triangles: tri.indices,
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        let dec = ba_remesh_gpu::decimate_best_effort(
            &input,
            RemeshDecimate {
                target_tris,
                preserve_uv_seams: false,
                preserve_boundaries: true,
                preserve_sharp: true,
            },
        )
        .map_err(engine)?;
        replace(
            d,
            id,
            Triangles {
                positions: dec.positions,
                indices: dec.triangles,
            },
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_shrinkwrap(
    scene: u64,
    id: u32,
    target_id: u32,
    offset: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::shrinkwrap(ctx, id, target_id, offset)
            })
        });
    }
    film::edit(scene, |d| {
        if id == target_id || !offset.is_finite() {
            return Err(invalid("invalid shrinkwrap target or offset"));
        }
        let (_, src_mat) = world(d, id)?;
        let (target_tris, _) = world(d, target_id)?;
        let geo = &mut film::mesh(d, id)?.geometry;
        apply_shrinkwrap_geo(geo, src_mat, &target_tris, offset)?;
        d.film.custom_normals.remove(&id);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_array(
    scene: u64,
    id: u32,
    count: u32,
    ox: f32,
    oy: f32,
    oz: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::array(ctx, id, count, ox, oy, oz)
            })
        });
    }
    film::edit(scene, |d| {
        if count == 0 || ![ox, oy, oz].into_iter().all(f32::is_finite) {
            return Err(invalid("invalid array parameters"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let had_mats = !geo.material_indices.is_empty();
        let eng = GnEngine::cpu();
        let (gn, has_uvs) = to_gn_mesh(&eng, &geo)?;
        let op = GnArray {
            count,
            constant: Vec3::new(ox, oy, oz),
            relative: Vec3::ZERO,
            object: Mat4::IDENTITY,
            merge: None,
        };
        let out_gn = op.apply(&eng, &gn).map_err(engine)?;
        let corner_uvs =
            remap_corner_uvs(&GnModifier::Array(op), &gn, &out_gn, &geo, has_uvs)?;
        let out = from_gn_mesh(&eng, &out_gn, corner_uvs.as_deref(), had_mats)?;
        replace_geometry(d, id, out)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_mirror_axes(scene: u64, id: u32, axis_mask: u32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::mirror_axes(ctx, id, axis_mask)
            })
        });
    }
    film::edit(scene, |d| {
        if axis_mask == 0 || axis_mask > 7 {
            return Err(invalid("axis_mask must be non-zero bitmask of X(1)|Y(2)|Z(4)"));
        }
        let geo = film::mesh(d, id)?.geometry.clone();
        let had_mats = !geo.material_indices.is_empty();
        let eng = GnEngine::cpu();
        let (gn, has_uvs) = to_gn_mesh(&eng, &geo)?;
        let op = GnMirror {
            axes: [
                axis_mask & 1 != 0,
                axis_mask & 2 != 0,
                axis_mask & 4 != 0,
            ],
            bisect: false,
            merge: Some(1e-4),
        };
        let out_gn = op.apply(&eng, &gn).map_err(engine)?;
        let corner_uvs =
            remap_corner_uvs(&GnModifier::Mirror(op), &gn, &out_gn, &geo, has_uvs)?;
        let out = from_gn_mesh(&eng, &out_gn, corner_uvs.as_deref(), had_mats)?;
        replace_geometry(d, id, out)
    })
}

/// # Safety
/// name and spec are readable; spec->text is optional (nullable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_add_modifier(
    scene: u64,
    id: u32,
    name: *const c_char,
    spec: *const BaModifierSpec,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            let spec = unsafe { pointer(spec.cast_mut())?.read() };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::add_modifier(ctx, id, &name, &spec)
            })
        });
    }
    film::edit(scene, |d| {
        film::mesh(d, id)?;
        let name = unsafe { text(name)? };
        let s = unsafe { pointer(spec.cast_mut())?.read() };
        if s.kind > BA_MOD_MESH_SEQUENCE_CACHE
            || ![s.param0, s.param1, s.param2, s.param3]
                .into_iter()
                .all(f32::is_finite)
        {
            return Err(invalid("invalid modifier kind or nonfinite parameters"));
        }
        let label = if !s.text.is_null() && unsafe { *s.text } != 0 {
            unsafe { text(s.text)? }
        } else {
            String::new()
        };
        if matches!(s.kind, BA_MOD_SHRINKWRAP | BA_MOD_DATA_TRANSFER) {
            if s.target_id == id {
                return Err(invalid("modifier cannot target itself"));
            }
            film::mesh(d, s.target_id)?;
        }
        if s.kind == BA_MOD_MASK && label.is_empty() {
            return Err(invalid("MASK modifier requires a vertex group name"));
        }
        if s.kind == BA_MOD_MESH_SEQUENCE_CACHE && label.is_empty() {
            return Err(invalid("MESH_SEQUENCE_CACHE modifier requires a path pattern"));
        }
        d.film
            .modifiers
            .entry(id)
            .or_default()
            .push(ModifierEntry {
                name,
                kind: s.kind,
                param0: s.param0,
                param1: s.param1,
                count: s.count,
                flags: s.flags,
                target_id: s.target_id,
                text: label,
            });
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_mesh_clear_modifiers(scene: u64, id: u32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::clear_modifiers(ctx, id)
            })
        });
    }
    film::edit(scene, |d| {
        film::mesh(d, id)?;
        d.film.modifiers.remove(&id);
        Ok(())
    })
}

fn expand_sequence_path(pattern: &str, frame: u32) -> String {
    if pattern.contains("{frame:04}") {
        return pattern.replace("{frame:04}", &format!("{frame:04}"));
    }
    if pattern.contains("{frame}") {
        return pattern.replace("{frame}", &frame.to_string());
    }
    if pattern.contains("####") {
        return pattern.replace("####", &format!("{frame:04}"));
    }
    pattern.to_owned()
}

pub(crate) fn evaluate_modifiers(
    scene: &mut Scene,
    frame: u32,
    modifiers: &HashMap<u32, Vec<ModifierEntry>>,
    objects: &objects::Objects,
    smooth_map: &mut HashMap<u32, f32>,
) -> Result {
    if modifiers.is_empty() {
        return Ok(());
    }
    let mut ids: Vec<u32> = modifiers.keys().copied().collect();
    ids.sort_unstable();
    let eng = GnEngine::cpu();
    for id in ids {
        let Some(stack) = modifiers.get(&id) else {
            continue;
        };
        if (id as usize) >= scene.meshes.len() {
            continue;
        }
        for entry in stack {
            let _ = &entry.name;
            match entry.kind {
                BA_MOD_SUBSURF => {
                    let levels = entry.count.max(1);
                    let geo = &scene.meshes[id as usize].geometry;
                    let had_mats = !geo.material_indices.is_empty();
                    let (gn, has_uvs) = to_gn_mesh(&eng, geo)?;
                    let op = GnSubsurf {
                        levels,
                        simple: false,
                    };
                    let out = op.apply(&eng, &gn).map_err(engine)?;
                    let corner_uvs =
                        remap_corner_uvs(&GnModifier::Subsurf(op), &gn, &out, geo, has_uvs)?;
                    scene.meshes[id as usize].geometry =
                        from_gn_mesh(&eng, &out, corner_uvs.as_deref(), had_mats)?;
                    smooth_map.entry(id).or_insert(AUTO);
                }
                BA_MOD_BEVEL => {
                    let width = if entry.param0 > 0.0 { entry.param0 } else { 0.05 };
                    let segments = entry.count.max(1);
                    let profile = if entry.param1 > 0.0 {
                        entry.param1.clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let affect = if entry.flags & 1 != 0 {
                        "VERTICES"
                    } else {
                        "EDGES"
                    };
                    let geo = scene.meshes[id as usize].geometry.clone();
                    scene.meshes[id as usize].geometry = run_bmesh_op(
                        &geo,
                        json!({
                            "op": "bevel",
                            "offset": width,
                            "segments": segments,
                            "profile": profile,
                            "affect": affect,
                            "clamp_overlap": true,
                        }),
                    )?;
                    smooth_map.entry(id).or_insert(AUTO);
                }
                BA_MOD_SOLIDIFY => {
                    let thickness = if entry.param0 != 0.0 {
                        entry.param0
                    } else {
                        0.02
                    };
                    let offset = entry.param1;
                    let rim = entry.flags & 1 == 0;
                    let geo = &scene.meshes[id as usize].geometry;
                    let had_mats = !geo.material_indices.is_empty();
                    let (gn, has_uvs) = to_gn_mesh(&eng, geo)?;
                    let op = GnSolidify {
                        thickness,
                        offset,
                        rim,
                    };
                    let out = op.apply(&eng, &gn).map_err(engine)?;
                    let corner_uvs =
                        remap_corner_uvs(&GnModifier::Solidify(op), &gn, &out, geo, has_uvs)?;
                    scene.meshes[id as usize].geometry =
                        from_gn_mesh(&eng, &out, corner_uvs.as_deref(), had_mats)?;
                }
                BA_MOD_DISPLACE => {
                    let strength = entry.param0;
                    let scale = if entry.param1 > 0.0 { entry.param1 } else { 1.0 };
                    let depth = entry.count.max(1);
                    let base = unpack(&scene.meshes[id as usize].geometry);
                    let res = model::displace(base, strength, scale, depth).map_err(engine)?;
                    let mut new = pack(res)?;
                    if let Some(&mat) = scene.meshes[id as usize].geometry.material_indices.first()
                    {
                        new.material_indices = vec![mat; new.face_offsets.len().saturating_sub(1)];
                    }
                    scene.meshes[id as usize].geometry = new;
                }
                BA_MOD_SHRINKWRAP => {
                    let (target_tris, _) = world_in(scene, entry.target_id)?;
                    let src_mat =
                        scene::mat4_from_transform(&scene.meshes[id as usize].transform)
                            .map_err(engine)?;
                    apply_shrinkwrap_geo(
                        &mut scene.meshes[id as usize].geometry,
                        src_mat,
                        &target_tris,
                        entry.param0,
                    )?;
                }
                BA_MOD_DATA_TRANSFER => {
                    // Transfer nearest-vertex UVs from source mesh when UVs are present.
                    let (src_tris, _) = world_in(scene, entry.target_id)?;
                    let src_geo = scene.meshes[entry.target_id as usize].geometry.clone();
                    if !src_geo.uvs.is_empty() && src_geo.uvs.len() == src_geo.corner_verts.len() {
                        let mut src_vert_uv = vec![[0.0f32; 2]; src_geo.positions.len()];
                        for (&v, &uv) in src_geo.corner_verts.iter().zip(&src_geo.uvs) {
                            if let Some(slot) = src_vert_uv.get_mut(v as usize) {
                                *slot = uv;
                            }
                        }
                        let dst_mat =
                            scene::mat4_from_transform(&scene.meshes[id as usize].transform)
                                .map_err(engine)?;
                        let dst_geo = &mut scene.meshes[id as usize].geometry;
                        let mut dst_vert_uv = Vec::with_capacity(dst_geo.positions.len());
                        for &p in &dst_geo.positions {
                            let wp = dst_mat.transform_point3(Vec3::from(p));
                            let mut best_i = 0usize;
                            let mut best_d2 = f32::INFINITY;
                            for (si, &sp) in src_tris.positions.iter().enumerate() {
                                let d2 = wp.distance_squared(Vec3::from(sp));
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_i = si;
                                }
                            }
                            dst_vert_uv.push(src_vert_uv.get(best_i).copied().unwrap_or([0.0; 2]));
                        }
                        dst_geo.uvs = dst_geo
                            .corner_verts
                            .iter()
                            .map(|&v| dst_vert_uv.get(v as usize).copied().unwrap_or([0.0; 2]))
                            .collect();
                    }
                }
                BA_MOD_ARMATURE => {
                    // Armature deformation is evaluated directly by asset rigs / bone poses.
                }
                BA_MOD_MASK => {
                    let threshold = entry.param0;
                    let invert = entry.flags & 1 != 0;
                    if let Some(weights) = objects.vertex_groups.get(&(id, entry.text.clone())) {
                        let geo = &scene.meshes[id as usize].geometry;
                        let mut new_corners = Vec::new();
                        let mut new_offsets = vec![0i32];
                        let mut new_uvs = Vec::new();
                        let mut new_mats = Vec::new();
                        let has_uvs = geo.uvs.len() == geo.corner_verts.len() && !geo.uvs.is_empty();
                        for (fi, w) in geo.face_offsets.windows(2).enumerate() {
                            let face = &geo.corner_verts[w[0] as usize..w[1] as usize];
                            let kept = face.iter().all(|&v| {
                                let wt = weights.get(v as usize).copied().unwrap_or(0.0);
                                if invert { wt <= threshold } else { wt >= threshold }
                            });
                            if kept {
                                for ci in w[0] as usize..w[1] as usize {
                                    new_corners.push(geo.corner_verts[ci]);
                                    if has_uvs {
                                        new_uvs.push(geo.uvs[ci]);
                                    }
                                }
                                new_offsets.push(new_corners.len() as i32);
                                if let Some(&m) = geo.material_indices.get(fi) {
                                    new_mats.push(m);
                                }
                            }
                        }
                        if new_offsets.len() > 1 {
                            let dst = &mut scene.meshes[id as usize].geometry;
                            dst.corner_verts = new_corners;
                            dst.face_offsets = new_offsets;
                            dst.uvs = new_uvs;
                            dst.material_indices = new_mats;
                        }
                    }
                }
                BA_MOD_MESH_SEQUENCE_CACHE => {
                    let resolved = resolve_host_path(expand_sequence_path(&entry.text, frame));
                    let path = std::path::Path::new(&resolved);
                    if path.is_file() {
                        let loaded = asset::load_mesh_geometry_from_file(path).map_err(engine)?;
                        let dst = &mut scene.meshes[id as usize].geometry;
                        let mut next = loaded;
                        if next.material_indices.is_empty()
                            && let Some(&mat) = dst.material_indices.first()
                        {
                            next.material_indices =
                                vec![mat; next.face_offsets.len().saturating_sub(1)];
                        }
                        *dst = next;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// # Safety
/// Operation is a NUL-terminated UTF-8 name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_modify(
    scene: u64,
    id: u32,
    op: *const c_char,
    x: f32,
    y: f32,
    n: u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let op = unsafe { text(op)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::modify(ctx, id, &op, x, y, n)
            })
        });
    }
    film::edit(scene, |d| {
        let op = unsafe { text(op)? };
        if !(x.is_finite() && y.is_finite()) {
            return Err(invalid("nonfinite modifier"));
        }
        let mesh_entry = film::mesh(d, id)?;
        let obj_name = mesh_entry.name.clone();
        let base = unpack(&mesh_entry.geometry);
        let result = match op.as_str() {
            "bevel" => model::bevel(&base, x, n as usize)
                .map_err(|e| anyhow::anyhow!("bevel on object '{obj_name}': {e:#}")),
            "subsurf" => model::subsurf(&base, n),
            "displace" => model::displace(base, x, y, n),
            "x" | "y" | "z" | "X" | "Y" | "Z" => model::mirror(&base, &op, x),
            _ => return Err(invalid("unknown modifier or axis")),
        }
        .map_err(engine)?;
        replace(d, id, result)?;
        if matches!(op.as_str(), "bevel" | "subsurf") {
            d.film.smooth.insert(id, AUTO);
        }
        Ok(())
    })
}

/// # Safety
/// op is a NUL-terminated UTF-8 name. The cutter is consumed for rendering.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_boolean(
    scene: u64,
    id: u32,
    other: u32,
    op: *const c_char,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let op = unsafe { text(op)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::boolean(ctx, id, other, &op)
            })
        });
    }
    film::edit(scene, |d| {
        if id == other {
            return Err(invalid("self boolean"));
        }
        let (a, m) = world(d, id)?;
        let (b, _) = world(d, other)?;
        let mut out = model::boolean(&a, &b, &unsafe { text(op)? }).map_err(engine)?;
        let inverse = m.inverse();
        for p in &mut out.positions {
            *p = inverse.transform_point3((*p).into()).into();
        }
        if m.determinant() < 0. {
            for t in &mut out.indices {
                t.swap(0, 1);
            }
        }
        replace(d, id, out)?;
        d.film.hidden.insert(other);
        Ok(())
    })
}

/// # Safety
/// out points to one writable float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_clearance(scene: u64, a: u32, b: u32, out: *mut f32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let gap = crate::engine::with_engine(scene, |ctx| {
                crate::engine::spatial_render::clearance(ctx, a, b)
            })?;
            unsafe { out.write(gap) };
            Ok(())
        });
    }
    boundary(|| {
        with(&SCENES, scene, |d| {
            let gap = model::clearance(&world(d, a)?.0, &world(d, b)?.0);
            unsafe { pointer(out)?.write(gap) };
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_lint(scene: u64) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, crate::engine::scene_ops::lint)
        });
    }
    boundary(|| {
        with(&SCENES, scene, |d| {
            if d.scene.meshes.is_empty() && d.film.liquids.is_empty() && d.film.smoke.is_empty() {
                return Err(invalid("empty scene"));
            }
            d.export(d.film.frame, 1, 1, 1)?;
            Ok(())
        })
    })
}

/// # Safety
/// path names a readable image; out receives 1 for a blank frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_blank(path: *const c_char, out: *mut u32) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(path)? };
        let stats = ba_imaging::compute_image_stats(std::path::Path::new(&path)).map_err(engine)?;
        unsafe { pointer(out)?.write(u32::from(stats.is_blank)) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_uses_the_beveled_mesh_and_animated_parent() {
        let (mut s, mut base, mut lift, mut part, mut gap) = (0, 0, 0, 0, 0.);
        unsafe {
            assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            for (name, out) in [
                (c"Base", &mut base),
                (c"Lift", &mut lift),
                (c"Part", &mut part),
            ] {
                assert_eq!(
                    ba_scene_primitive(s, name.as_ptr(), 0, 1., 1., 1., 0, out),
                    BaStatus::Ok
                );
            }
            assert_eq!(
                ba_scene_modify(s, part, c"bevel".as_ptr(), 0.08, 0., 3),
                BaStatus::Ok
            );
            assert_eq!(ba_scene_parent(s, part, lift), BaStatus::Ok);
            assert_eq!(ba_scene_pose(s, lift, 3, 0, 0., 0., 2.), BaStatus::Ok);
            assert_eq!(ba_scene_pose(s, lift, 3, 8, 0., 0., 1.), BaStatus::Ok);
            for (frame, expected) in [(0, 1.), (4, 0.5), (8, 0.)] {
                assert_eq!(ba_scene_frame(s, frame), BaStatus::Ok);
                assert_eq!(ba_scene_clearance(s, base, part, &mut gap), BaStatus::Ok);
                assert!((gap - expected).abs() < 1e-5);
            }
            assert_eq!(ba_scene_lint(s), BaStatus::Ok);
            assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }
    }
}