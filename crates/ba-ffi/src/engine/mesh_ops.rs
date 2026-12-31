//! Mesh creation, editing, modifiers, shape keys, UVs and per-corner data on
//! the native DOM engine.

use super::EngineCtx;
use crate::model::{
    BA_MOD_ARMATURE, BA_MOD_BEVEL, BA_MOD_DATA_TRANSFER, BA_MOD_DISPLACE, BA_MOD_MASK,
    BA_MOD_MESH_SEQUENCE_CACHE, BA_MOD_SHRINKWRAP, BA_MOD_SOLIDIFY, BA_MOD_SUBSURF, BaModifierSpec,
};
use crate::{Result, invalid};
use ba_data_abi::blend::writer::Geometry as WriterGeometry;
use ba_core::bmesh::Mesh as Bmesh;
use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{
    Handle, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_geonodes_gpu::{
    Array as GnArray, Engine as GnEngine, Mesh as GnMesh, Mirror as GnMirror,
    Modifier as GnModifier, Solidify as GnSolidify, Topology as GnTopology,
};
use ba_shape::model;
use ba_remesh_gpu::{Decimate as RemeshDecimate, Mesh as RemeshMesh, Settings as RemeshSettings};
use glam::{Mat4, Vec2, Vec3};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Display;

const AUTO_SMOOTH_DEGREES: f32 = 60.0;

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(super::shim_err)
}

fn engine_result<T, E: Display>(result: std::result::Result<T, E>) -> Result<T> {
    result.map_err(crate::engine)
}

fn finite_positions(positions: &[[f32; 3]]) -> bool {
    positions.iter().flatten().all(|value| value.is_finite())
}

pub(crate) fn writer_geo_to_dom(g: &WriterGeometry) -> MeshGeometry {
    MeshGeometry {
        positions: g.positions.clone(),
        edges: g.edges.clone(),
        face_offsets: g.face_offsets.clone(),
        corner_verts: g.corner_verts.clone(),
        uvs: g.uvs.clone(),
        material_indices: g.material_indices.clone(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

pub(crate) fn dom_to_writer_geo(g: &MeshGeometry) -> WriterGeometry {
    WriterGeometry {
        positions: g.positions.clone(),
        edges: g.edges.clone(),
        face_offsets: g.face_offsets.clone(),
        corner_verts: g.corner_verts.clone(),
        uvs: g.uvs.clone(),
        material_indices: g.material_indices.clone(),
    }
}

fn writer_triangles(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Result<WriterGeometry> {
    let end = i32::try_from(indices.len()).map_err(|_| invalid("too many corners"))?;
    if end == 0
        || end % 3 != 0
        || indices
            .iter()
            .any(|&v| v as usize >= positions.len() || v > i32::MAX as u32)
        || !finite_positions(&positions)
    {
        return Err(invalid("the operation produced an empty or non-finite mesh | fix: use dimensions between 0.0001 and 100000 metres"));
    }
    Ok(WriterGeometry {
        positions,
        corner_verts: indices.into_iter().map(|x| x as i32).collect(),
        face_offsets: (0..=end).step_by(3).collect(),
        ..Default::default()
    })
}

fn geometry_from_triangles(triangles: ba_shape::Geometry) -> Result<MeshGeometry> {
    if triangles.positions.is_empty()
        || triangles.indices.is_empty()
        || !finite_positions(&triangles.positions)
    {
        return Err(invalid("the operation left no geometry | fix: check that it does not remove the whole object"));
    }
    let corner_count = triangles
        .indices
        .len()
        .checked_mul(3)
        .ok_or_else(|| invalid("too many corners"))?;
    i32::try_from(corner_count).map_err(|_| invalid("too many corners"))?;
    let mut corner_verts = Vec::with_capacity(corner_count);
    for &[a, b, c] in &triangles.indices {
        for vertex in [a, b, c] {
            if vertex as usize >= triangles.positions.len() || vertex > i32::MAX as u32 {
                return Err(invalid("invalid geometry"));
            }
            corner_verts.push(vertex as i32);
        }
    }
    let face_offsets = (0..=triangles.indices.len())
        .map(|face| (face * 3) as i32)
        .collect();
    Ok(MeshGeometry {
        positions: triangles.positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    })
}

fn dom_to_triangles(geometry: &MeshGeometry) -> Result<ba_shape::Geometry> {
    let mut indices = Vec::new();
    for window in geometry.face_offsets.windows(2) {
        let start = window[0] as usize;
        let end = window[1] as usize;
        if window[0] < 0
            || window[1] < window[0]
            || end > geometry.corner_verts.len()
            || end - start < 3
        {
            return Err(invalid("malformed face topology"));
        }
        let face = &geometry.corner_verts[start..end];
        let first = u32::try_from(face[0]).map_err(|_| invalid("corner vertex out of range"))?;
        for pair in face[1..].windows(2) {
            indices.push([
                first,
                u32::try_from(pair[0]).map_err(|_| invalid("corner vertex out of range"))?,
                u32::try_from(pair[1]).map_err(|_| invalid("corner vertex out of range"))?,
            ]);
        }
    }
    Ok(ba_shape::Geometry {
        positions: geometry.positions.clone(),
        indices,
    })
}

fn geometry_from_mesh_record(mesh: &ba_data_abi::blend::mesh::Mesh) -> MeshGeometry {
    MeshGeometry {
        positions: mesh.positions.clone(),
        edges: mesh.edges.clone(),
        face_offsets: mesh.face_offsets.clone(),
        corner_verts: mesh.corner_verts.clone(),
        uvs: mesh.uvs.as_ref().to_vec(),
        material_indices: mesh.material_indices.clone(),
        sharp_face: mesh.sharp_face.clone(),
        sharp_edge: mesh.sharp_edge.clone(),
    }
}

fn edge_count(geometry: &MeshGeometry) -> usize {
    if !geometry.edges.is_empty() {
        return geometry.edges.len();
    }
    let mut seen = BTreeSet::new();
    for window in geometry.face_offsets.windows(2) {
        let start = window[0] as usize;
        let end = window[1] as usize;
        if window[0] < 0 || end > geometry.corner_verts.len() || end <= start {
            continue;
        }
        let face = &geometry.corner_verts[start..end];
        for (index, &a) in face.iter().enumerate() {
            let b = face[(index + 1) % face.len()];
            if a != b {
                seen.insert((a.min(b), a.max(b)));
            }
        }
    }
    seen.len()
}

fn normals_count(got: usize, vertices: usize, corners: usize) -> crate::Failure {
    invalid(&format!(
        "got {got} normals for a mesh with {vertices} vertices and {corners} face corners | fix: pass one xyz normal per vertex or one per face corner"
    ))
}

fn check_bevel(size: &str, value: f32, segments: u32) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid(&format!(
            "bevel {size} is {value} | fix: pass a {size} above 0 in metres, such as 0.02"
        )));
    }
    if segments == 0 {
        return Err(invalid(
            "bevel segments is 0 | fix: pass 1 for a flat chamfer or 3 or more for a rounded edge",
        ));
    }
    Ok(())
}

fn primitive_geometry(kind: u32, a: f32, b: f32, c: f32, segments: u32) -> Result<WriterGeometry> {
    use manifold_rust::{linalg::Vec3 as Size, manifold::Manifold};

    let sizes: &[(&str, f32)] = match kind {
        0 => &[("x", a), ("y", b), ("z", c)],
        1 => &[("x", a), ("y", b)],
        2 => &[("radius", a)],
        3 | 4 => &[("radius", a), ("height", b)],
        _ => &[("outer radius", a), ("height", b), ("inner radius", c)],
    };
    for &(size, value) in sizes {
        if !value.is_finite() || value <= 0. {
            return Err(invalid(&format!(
                "{size} is {value} | fix: pass a size above 0 in metres; place the object with .at(x, y, z)"
            )));
        }
    }
    if kind == 1 {
        let (x, y) = (a / 2., b / 2.);
        return Ok(WriterGeometry {
            positions: vec![[-x, -y, 0.], [x, -y, 0.], [x, y, 0.], [-x, y, 0.]],
            corner_verts: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
            ..Default::default()
        });
    }
    let n = i32::try_from(segments).map_err(|_| invalid("segment count"))?;
    let count = u64::from(segments);
    let triangles_needed = match kind {
        2 => count.div_ceil(4).pow(2) * 8,
        3 => (count * 4).saturating_sub(4),
        4 => (count * 2).saturating_sub(2),
        5 => count * 8,
        _ => 0,
    };
    let max_triangles = i32::MAX as u64 / 3;
    if kind != 0 && (segments < 3 || triangles_needed > max_triangles) {
        return Err(invalid(&format!(
            "segments is {segments} | fix: pass 3 or more (32 to 96 looks round)"
        )));
    }
    let (x, y, z) = (a as f64, b as f64, c as f64);
    let cylinder = |r, top| Manifold::cylinder_centered(y, r, top, n, true);
    let solid = match kind {
        0 if c > 0. => Manifold::cube(Size::new(x, y, z), true),
        2 => Manifold::sphere(x, n),
        3 => cylinder(x, x),
        4 => cylinder(x, 0.),
        5 if c > 0. && c < a => cylinder(x, x).difference(&cylinder(z, z)),
        5 => {
            return Err(invalid(&format!(
                "inner radius {c} is not smaller than outer radius {a} | fix: pass the outer radius first, then a smaller inner radius"
            )));
        }
        _ => return Err(invalid(&format!("unknown primitive kind {kind}"))),
    };
    let mesh = solid.get_mesh_gl(-1);
    writer_triangles(
        mesh.vert_properties.as_chunks::<3>().0.to_vec(),
        mesh.tri_verts,
    )
}

fn create_mesh(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    geometry: &MeshGeometry,
    smooth: bool,
) -> Result<u32> {
    let id = ctx.make_mesh_object(name, geometry, smooth)?;
    ctx.mark_edited();
    if smooth {
        shading(ctx, id, AUTO_SMOOTH_DEGREES)?;
    }
    Ok(id)
}

pub(crate) fn add_mesh(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    xyz: &[[f32; 3]],
    tris: &[[u32; 3]],
) -> Result<u32> {
    if xyz.len() < 3 || tris.is_empty() || !finite_positions(xyz) {
        return Err(invalid(&format!(
            "mesh '{name}' has {} vertices and {} triangles, or a position that is not finite | fix: pass at least 3 finite xyz positions and 1 triangle",
            xyz.len(),
            tris.len()
        )));
    }
    let corner_count = tris
        .len()
        .checked_mul(3)
        .ok_or_else(|| invalid("too many corners"))?;
    i32::try_from(corner_count).map_err(|_| invalid("too many corners"))?;
    let mut corner_verts = Vec::with_capacity(corner_count);
    for &[a, b, c] in tris {
        if a == b
            || a == c
            || b == c
            || a.max(b).max(c) as usize >= xyz.len()
            || a > i32::MAX as u32
            || b > i32::MAX as u32
            || c > i32::MAX as u32
        {
            return Err(invalid(&format!(
                "mesh '{name}' triangle [{a}, {b}, {c}] repeats a vertex or points past the last vertex index {} | fix: use three different zero-based vertex indices",
                xyz.len() - 1
            )));
        }
        corner_verts.extend([a as i32, b as i32, c as i32]);
    }
    let face_offsets = (0..=tris.len()).map(|face| (face * 3) as i32).collect();
    let geometry = MeshGeometry {
        positions: xyz.to_vec(),
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    };
    create_mesh(ctx, name, &geometry, false)
}

pub(crate) fn primitive(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    kind: u32,
    a: f32,
    b: f32,
    c: f32,
    segments: u32,
) -> Result<u32> {
    let geometry = writer_geo_to_dom(&primitive_geometry(kind, a, b, c, segments)?);
    create_mesh(ctx, name, &geometry, false)
}

pub(crate) fn rounded_box(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
    segments: u32,
) -> Result<u32> {
    check_bevel("radius", radius, segments)?;
    let base = dom_to_triangles(&writer_geo_to_dom(&primitive_geometry(0, x, y, z, 0)?))?;
    let baked = geometry_from_triangles(engine_result(
        model::bevel(&base, radius, segments as usize)
            .map_err(|e| anyhow::anyhow!("bevel on object '{name}': {e:#}")),
    )?)?;
    create_mesh(ctx, name, &baked, true)
}

pub(crate) fn profile(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    ring: &[[f32; 2]],
    path: &[[f32; 3]],
    segments: u32,
    closed: bool,
) -> Result<u32> {
    if ring.is_empty() || !ring.iter().flatten().all(|value| value.is_finite()) {
        return Err(invalid("the profile is empty or has a number that is not finite | fix: pass finite number pairs"));
    }
    let result = if segments == 0 {
        if path.is_empty() || !finite_positions(path) {
            return Err(invalid("the sweep path is empty or has a number that is not finite | fix: pass two or more finite x, y, z points"));
        }
        engine_result(model::sweep(ring, path))?
    } else {
        engine_result(model::lathe(ring, segments as usize, closed))?
    };
    let geometry = geometry_from_triangles(result)?;
    create_mesh(ctx, name, &geometry, true)
}

fn clear_custom_normal(ctx: &mut EngineCtx<'_>, mesh_h: Handle) -> Result<()> {
    let attributes = dom(ctx.engine.mesh_attributes(mesh_h))?;
    if attributes.iter().any(|attr| attr.name == "custom_normal") {
        dom(ctx.engine.mesh_attribute_remove(mesh_h, "custom_normal"))?;
    }
    Ok(())
}

fn set_mesh_normals(
    ctx: &mut EngineCtx<'_>,
    mesh_h: Handle,
    normals: Option<&[[f32; 3]]>,
    vertex_count: usize,
    corner_count: usize,
) -> Result<()> {
    match normals {
        Some(normals) => {
            let domain = if normals.len() == vertex_count {
                MeshAttributeDomain::Point
            } else if normals.len() == corner_count {
                MeshAttributeDomain::Corner
            } else {
                return Err(normals_count(normals.len(), vertex_count, corner_count));
            };
            let flat: Vec<f32> = normals.iter().flatten().copied().collect();
            dom(ctx.engine.mesh_attribute_set(
                mesh_h,
                "custom_normal",
                domain,
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(&flat),
            ))?;
        }
        None => clear_custom_normal(ctx, mesh_h)?,
    }
    Ok(())
}

pub(crate) fn update_mesh(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    tris: Option<&[[u32; 3]]>,
) -> Result {
    if positions.len() < 3 || !finite_positions(positions) {
        return Err(invalid(&format!(
            "got {} positions, or one that is not finite | fix: pass at least 3 finite xyz positions",
            positions.len()
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    if let Some(norms) = normals
        && !norms.iter().flatten().all(|value| value.is_finite())
    {
        return Err(invalid("a normal is not finite | fix: pass finite xyz normals"));
    }
    if let Some(tris) = tris {
        if tris.is_empty() {
            return Err(invalid("the triangle list is empty | fix: pass at least one triangle"));
        }
        for &[a, b, c] in tris {
            if a == b || a == c || b == c || a.max(b).max(c) as usize >= positions.len() {
                return Err(invalid(&format!(
                    "triangle [{a}, {b}, {c}] repeats a vertex or points past the last vertex index {} | fix: use three different zero-based vertex indices",
                    positions.len() - 1
                )));
            }
        }
        let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
        let corner_count = tris.len() * 3;
        if let Some(norms) = normals
            && norms.len() != positions.len()
            && norms.len() != corner_count
        {
            return Err(normals_count(norms.len(), positions.len(), corner_count));
        }
        i32::try_from(corner_count).map_err(|_| invalid("too many corners"))?;
        let mut corner_verts = Vec::with_capacity(corner_count);
        for &[a, b, c] in tris {
            corner_verts.extend([
                i32::try_from(a).map_err(|_| invalid("triangle index out of range"))?,
                i32::try_from(b).map_err(|_| invalid("triangle index out of range"))?,
                i32::try_from(c).map_err(|_| invalid("triangle index out of range"))?,
            ]);
        }
        let face_offsets = (0..=tris.len())
            .map(|face| (face * 3) as i32)
            .collect::<Vec<_>>();
        let mut geometry = MeshGeometry {
            positions: positions.to_vec(),
            edges: Vec::new(),
            face_offsets,
            corner_verts,
            uvs: Vec::new(),
            material_indices: Vec::new(),
            sharp_face: Vec::new(),
            sharp_edge: Vec::new(),
        };
        if old.uvs.len() == corner_count {
            geometry.uvs = old.uvs.clone();
        }
        if old.material_indices.len() == tris.len() {
            geometry.material_indices = old.material_indices.clone();
        } else if let Some(&material) = old.material_indices.first() {
            geometry.material_indices = vec![material; tris.len()];
        }
        if old.sharp_face.len() == tris.len() {
            geometry.sharp_face = old.sharp_face.clone();
        }
        dom(ctx.engine.mesh_replace_dropping_attrs(mesh_h, &geometry))?;
        set_mesh_normals(ctx, mesh_h, normals, positions.len(), corner_count)?;
        ctx.mark_edited();
        return Ok(());
    }
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let corner_count = old.corner_verts.len();
    if let Some(norms) = normals
        && norms.len() != positions.len()
        && norms.len() != corner_count
    {
        return Err(normals_count(norms.len(), positions.len(), corner_count));
    }
    if old.positions.len() == positions.len() {
        let flat: Vec<f32> = positions.iter().flatten().copied().collect();
        dom(ctx
            .engine
            .foreach_set_floats(mesh_h, "vertices", "co", &flat))?;
    } else {
        if old
            .corner_verts
            .iter()
            .any(|&vertex| vertex < 0 || vertex as usize >= positions.len())
        {
            return Err(invalid(&format!(
                "got {} positions but the mesh's faces use {} vertices | fix: pass every vertex, or pass new triangle indices too",
                positions.len(),
                old.positions.len()
            )));
        }
        let mut geometry = old;
        geometry.positions = positions.to_vec();
        dom(ctx.engine.mesh_replace_dropping_attrs(mesh_h, &geometry))?;
    }
    set_mesh_normals(ctx, mesh_h, normals, positions.len(), corner_count)?;
    ctx.mark_edited();
    Ok(())
}

fn face_normal(geometry: &MeshGeometry, face: usize) -> Vec3 {
    let Some(window) = geometry.face_offsets.get(face..=face + 1) else {
        return Vec3::ZERO;
    };
    let start = window[0] as usize;
    let end = window[1] as usize;
    if window[0] < 0 || end > geometry.corner_verts.len() || end <= start {
        return Vec3::ZERO;
    }
    let corners = &geometry.corner_verts[start..end];
    let mut normal = Vec3::ZERO;
    for (index, &a) in corners.iter().enumerate() {
        let b = corners[(index + 1) % corners.len()];
        let Some(pa) = geometry.positions.get(a as usize).map(|p| Vec3::from(*p)) else {
            return Vec3::ZERO;
        };
        let Some(pb) = geometry.positions.get(b as usize).map(|p| Vec3::from(*p)) else {
            return Vec3::ZERO;
        };
        normal.x += (pa.y - pb.y) * (pa.z + pb.z);
        normal.y += (pa.z - pb.z) * (pa.x + pb.x);
        normal.z += (pa.x - pb.x) * (pa.y + pb.y);
    }
    normal.normalize_or_zero()
}

pub(crate) fn shading(ctx: &mut EngineCtx<'_>, id: u32, angle_deg: f32) -> Result {
    if !angle_deg.is_finite() || (angle_deg != -1.0 && !(0.0..=180.0).contains(&angle_deg)) {
        return Err(invalid(&format!(
            "smooth angle is {angle_deg} degrees | fix: pass 0 to 180 degrees, or call .flat() for flat shading"
        )));
    }
    let (obj_h, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let name = ctx.object_name_str(obj_h);
    let smooth = angle_deg != -1.0;
    dom(ctx.engine.mesh_set_smooth(&name, smooth))?;
    let edge_pairs: Vec<[i32; 2]> = if !geometry.edges.is_empty() {
        geometry.edges.clone()
    } else {
        let mut seen = BTreeSet::new();
        for window in geometry.face_offsets.windows(2) {
            let start = window[0] as usize;
            let end = window[1] as usize;
            if window[0] < 0 || end > geometry.corner_verts.len() || end <= start {
                continue;
            }
            let corners = &geometry.corner_verts[start..end];
            for (index, &a) in corners.iter().enumerate() {
                let b = corners[(index + 1) % corners.len()];
                if a != b {
                    seen.insert((a.min(b), a.max(b)));
                }
            }
        }
        seen.into_iter().map(|(a, b)| [a, b]).collect()
    };
    if !smooth {
        let attributes = dom(ctx.engine.mesh_attributes(mesh_h))?;
        if attributes.iter().any(|attr| attr.name == "sharp_edge") {
            dom(ctx.engine.mesh_attribute_remove(mesh_h, "sharp_edge"))?;
        }
    } else {
        let count = edge_pairs.len();
        let mut flags = vec![0i32; count];
        if angle_deg < 180.0 && count > 0 {
            let cos_threshold = angle_deg.to_radians().cos();
            let mut edge_lookup: HashMap<(i32, i32), usize> = HashMap::with_capacity(count);
            for (index, &[a, b]) in edge_pairs.iter().enumerate() {
                edge_lookup.entry((a.min(b), a.max(b))).or_insert(index);
            }
            let mut normals: Vec<Option<Vec3>> = vec![None; count];
            for (face, window) in geometry.face_offsets.windows(2).enumerate() {
                let start = window[0] as usize;
                let end = window[1] as usize;
                if window[0] < 0 || end > geometry.corner_verts.len() || end <= start {
                    continue;
                }
                let normal = face_normal(&geometry, face);
                let corners = &geometry.corner_verts[start..end];
                for (index, &a) in corners.iter().enumerate() {
                    let b = corners[(index + 1) % corners.len()];
                    let Some(&edge) = edge_lookup.get(&(a.min(b), a.max(b))) else {
                        continue;
                    };
                    match normals[edge] {
                        Some(previous) => {
                            if previous.dot(normal) < cos_threshold {
                                flags[edge] = 1;
                            }
                        }
                        None => normals[edge] = Some(normal),
                    }
                }
            }
        }
        dom(ctx.engine.mesh_attribute_set(
            mesh_h,
            "sharp_edge",
            MeshAttributeDomain::Edge,
            MeshAttributeType::Bool,
            MeshAttributeValues::Ints(&flags),
        ))?;
    }
    ctx.mark_edited();
    Ok(())
}

fn run_bmesh_op(ctx: &mut EngineCtx<'_>, id: u32, op: serde_json::Value) -> Result<Bmesh> {
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let output = dom(ctx.engine.bmesh_apply(mesh_h, &[op]))?;
    ctx.mark_edited();
    Ok(output)
}

pub(crate) fn bevel(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    width: f32,
    segments: u32,
    profile: f32,
    affect_verts: bool,
) -> Result {
    check_bevel("width", width, segments)?;
    if !(0.0..=1.0).contains(&profile) {
        return Err(invalid(&format!(
            "bevel profile is {profile} | fix: pass 0 to 1, where 0.5 is round"
        )));
    }
    let affect = if affect_verts { "VERTICES" } else { "EDGES" };
    run_bmesh_op(
        ctx,
        id,
        json!({
            "op": "bevel",
            "offset": width,
            "segments": segments,
            "profile": profile,
            "affect": affect,
            "clamp_overlap": true,
        }),
    )?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn subdivide(ctx: &mut EngineCtx<'_>, id: u32, cuts: u32, smoothness: f32) -> Result {
    if cuts == 0 || !smoothness.is_finite() || smoothness < 0.0 {
        return Err(invalid(&format!(
            "subdivide got {cuts} cuts and smoothness {smoothness} | fix: pass 1 or more cuts and a smoothness of 0 or more"
        )));
    }
    run_bmesh_op(
        ctx,
        id,
        json!({
            "op": "subdivide",
            "cuts": cuts,
            "smoothness": smoothness,
        }),
    )?;
    Ok(())
}

pub(crate) fn extrude(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    scale: f32,
) -> Result {
    if ![ox, oy, oz, scale].into_iter().all(f32::is_finite) || scale <= 0.0 {
        return Err(invalid(&format!(
            "extrude got offset [{ox}, {oy}, {oz}] and scale {scale} | fix: pass finite numbers and a scale above 0"
        )));
    }
    run_bmesh_op(
        ctx,
        id,
        json!({
            "op": "extrude",
            "offset": [ox, oy, oz],
            "scale": scale,
        }),
    )?;
    Ok(())
}

fn to_gn_mesh(engine: &GnEngine, geometry: &MeshGeometry) -> Result<(GnMesh, bool)> {
    let positions: Vec<Vec3> = geometry
        .positions
        .iter()
        .map(|&point| Vec3::from(point))
        .collect();
    let mut topology = GnTopology::default();
    for window in geometry.face_offsets.windows(2) {
        let start = window[0] as usize;
        let end = window[1] as usize;
        if window[0] < 0 || end > geometry.corner_verts.len() || end <= start {
            return Err(invalid("malformed face topology"));
        }
        let face: Vec<u32> = geometry.corner_verts[start..end]
            .iter()
            .map(|&index| index as u32)
            .collect();
        topology.push(&face);
    }
    let has_uvs = geometry.uvs.len() == geometry.corner_verts.len() && !geometry.uvs.is_empty();
    let mut vert_uvs = vec![Vec2::ZERO; positions.len()];
    if has_uvs {
        for (&vertex, &uv) in geometry.corner_verts.iter().zip(&geometry.uvs) {
            if let Some(slot) = vert_uvs.get_mut(vertex as usize) {
                *slot = Vec2::from(uv);
            }
        }
    }
    let face_count = topology.face_count();
    let materials: Vec<u32> = if geometry.material_indices.len() == face_count {
        geometry
            .material_indices
            .iter()
            .map(|&material| material.max(0) as u32)
            .collect()
    } else {
        vec![0; face_count]
    };
    let smooth = vec![1u32; face_count];
    let mut mesh = engine_result(GnMesh::new(engine, &positions, topology, &vert_uvs))?;
    mesh.materials = engine_result(engine.upload(&materials))?;
    mesh.smooth = engine_result(engine.upload(&smooth))?;
    Ok((mesh, has_uvs))
}

fn remap_corner_uvs(
    op: &GnModifier,
    before: &GnMesh,
    after: &GnMesh,
    old: &MeshGeometry,
    has_uvs: bool,
) -> Result<Option<Vec<[f32; 2]>>> {
    if !has_uvs {
        return Ok(None);
    }
    let uvs = engine_result(ba_core::blend_bridge::remap_modifier_uvs(
        op, before, after, &old.uvs,
    ))?;
    Ok(Some(uvs))
}

fn from_gn_mesh(
    engine: &GnEngine,
    mesh: &GnMesh,
    corner_uvs: Option<&[[f32; 2]]>,
    had_materials: bool,
) -> Result<MeshGeometry> {
    let positions_v4 = engine_result(engine.download(&mesh.positions))?;
    let materials = engine_result(engine.download(&mesh.materials))?;
    let positions: Vec<[f32; 3]> = positions_v4
        .into_iter()
        .map(|point| [point.x, point.y, point.z])
        .collect();
    let corner_verts: Vec<i32> = mesh
        .topology
        .indices
        .iter()
        .map(|&index| index as i32)
        .collect();
    let face_offsets: Vec<i32> = mesh
        .topology
        .face_offsets
        .iter()
        .map(|&offset| offset as i32)
        .collect();
    let uvs: Vec<[f32; 2]> = match corner_uvs {
        Some(values) => {
            if values.len() != corner_verts.len() {
                return Err(invalid("remapped UV count does not match output corners"));
            }
            values.to_vec()
        }
        None => Vec::new(),
    };
    let material_indices = if had_materials && materials.len() == mesh.topology.face_count() {
        materials
            .into_iter()
            .map(|material| material as i32)
            .collect()
    } else {
        Vec::new()
    };
    Ok(MeshGeometry {
        positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs,
        material_indices,
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    })
}

fn prepare_gn_geometry(old: &MeshGeometry, mut new: MeshGeometry) -> MeshGeometry {
    let faces = new.face_offsets.len().saturating_sub(1);
    if new.material_indices.is_empty()
        && let Some(&material) = old.material_indices.first()
    {
        new.material_indices = vec![material; faces];
    }
    let old_faces = old.face_offsets.len().saturating_sub(1);
    if !old.sharp_face.is_empty()
        && old.sharp_face.len() == old_faces
        && old.sharp_face.iter().all(|&flag| flag == old.sharp_face[0])
    {
        new.sharp_face = vec![old.sharp_face[0]; faces];
    }
    new
}

fn replace_with_gn(
    ctx: &mut EngineCtx<'_>,
    mesh_h: Handle,
    old: &MeshGeometry,
    new: MeshGeometry,
) -> Result<()> {
    let new = prepare_gn_geometry(old, new);
    dom(ctx.engine.mesh_replace_dropping_attrs(mesh_h, &new))?;
    clear_custom_normal(ctx, mesh_h)?;
    Ok(())
}

pub(crate) fn solidify(ctx: &mut EngineCtx<'_>, id: u32, thickness: f32, offset: f32) -> Result {
    if !thickness.is_finite() || thickness == 0.0 || !offset.is_finite() {
        return Err(invalid(&format!(
            "solidify got thickness {thickness} and offset {offset} | fix: pass a thickness other than 0 in metres and an offset from -1 to 1"
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let had_materials = !old.material_indices.is_empty();
    let engine = GnEngine::cpu();
    let (input, has_uvs) = to_gn_mesh(&engine, &old)?;
    let op = GnSolidify {
        thickness,
        offset,
        rim: true,
    };
    let output = engine_result(op.apply(&engine, &input))?;
    let corner_uvs =
        remap_corner_uvs(&GnModifier::Solidify(op.clone()), &input, &output, &old, has_uvs)?;
    let next = from_gn_mesh(&engine, &output, corner_uvs.as_deref(), had_materials)?;
    if let Some(key_h) = dom(ctx.engine.ptr(mesh_h, "shape_keys"))? {
        let blocks = shape_key_blocks(ctx.engine, mesh_h)?;
        let mut rewritten = Vec::with_capacity(blocks.len());
        for block_h in blocks {
            let pts = dom(ctx.engine.key_block_points(block_h))?;
            if pts.len() != old.positions.len() {
                return Err(invalid(
                    "solidify shape key vertex count does not match the mesh",
                ));
            }
            let mut key_geom = old.clone();
            key_geom.positions = pts;
            let (key_in, _) = to_gn_mesh(&engine, &key_geom)?;
            let key_out = engine_result(op.apply(&engine, &key_in))?;
            let key_pos: Vec<[f32; 3]> = engine_result(engine.download(&key_out.positions))?
                .into_iter()
                .map(|p| [p.x, p.y, p.z])
                .collect();
            if key_pos.len() != next.positions.len() {
                return Err(invalid(
                    "solidified shape key vertex count does not match the output mesh",
                ));
            }
            rewritten.push((block_h, key_pos));
        }
        let next = prepare_gn_geometry(&old, next);
        dom(ctx.engine.transaction(|eng| {
            eng.mesh_detach_shape_keys(mesh_h)?;
            eng.mesh_replace_dropping_attrs(mesh_h, &next)?;
            eng.mesh_attach_shape_keys(mesh_h, key_h)?;
            for (block_h, pts) in &rewritten {
                eng.key_block_rewrite(*block_h, pts, None, None)?;
            }
            Ok(())
        }))?;
        clear_custom_normal(ctx, mesh_h)?;
    } else {
        replace_with_gn(ctx, mesh_h, &old, next)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn smooth_verts(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    factor: f32,
    iterations: u32,
) -> Result {
    if !factor.is_finite() || !(0.0..=1.0).contains(&factor) || iterations == 0 {
        return Err(invalid(&format!(
            "smooth_verts got factor {factor} and {iterations} iterations | fix: pass a factor from 0 to 1 and 1 or more iterations"
        )));
    }
    run_bmesh_op(
        ctx,
        id,
        json!({
            "op": "smooth",
            "factor": factor,
            "iterations": iterations,
        }),
    )?;
    Ok(())
}

pub(crate) fn recalc_normals(ctx: &mut EngineCtx<'_>, id: u32, inside: bool) -> Result {
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let mesh = dom(ctx.engine.bmesh_read(mesh_h))?;
    let mut output = engine_result(mesh.apply(&[json!({ "op": "recalc_normals" })]))?;
    if inside {
        for face in &mut output.faces {
            face.corners.reverse();
        }
    }
    dom(ctx.engine.bmesh_write(mesh_h, &output))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn merge_by_distance(ctx: &mut EngineCtx<'_>, id: u32, distance: f32) -> Result {
    if !distance.is_finite() || distance <= 0.0 {
        return Err(invalid(&format!(
            "merge distance is {distance} | fix: pass a distance above 0 in metres, such as 0.0001"
        )));
    }
    run_bmesh_op(
        ctx,
        id,
        json!({
            "op": "merge_by_distance",
            "distance": distance,
        }),
    )?;
    Ok(())
}

pub(crate) fn remesh(ctx: &mut EngineCtx<'_>, id: u32, voxel_size: f32) -> Result {
    if !voxel_size.is_finite() || voxel_size <= 0.0 {
        return Err(invalid(&format!(
            "remesh voxel_size is {voxel_size} | fix: pass a size above 0 in metres, such as 0.02"
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let triangles = dom_to_triangles(&old)?;
    let input = RemeshMesh {
        positions: triangles.positions,
        triangles: triangles.indices,
        materials: Vec::new(),
        uvs: Vec::new(),
    };
    let gpu = engine_result(GpuContext::acquire())?;
    let remeshed = engine_result(ba_remesh_gpu::remesh(
        &gpu.device,
        &gpu.queue,
        &input,
        RemeshSettings {
            voxel_size,
            ..Default::default()
        },
    ))?;
    let out = ba_shape::Geometry {
        positions: remeshed.positions,
        indices: remeshed.triangles,
    };
    replace_with_triangles(ctx, mesh_h, &old, out)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn decimate(ctx: &mut EngineCtx<'_>, id: u32, ratio: f32) -> Result {
    if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
        return Err(invalid(&format!(
            "decimate ratio is {ratio} | fix: pass the share of triangles to keep, above 0 and up to 1 (0.5 keeps half)"
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let triangles = dom_to_triangles(&old)?;
    let input_tris = triangles.indices.len();
    if input_tris == 0 {
        return Err(invalid("mesh has no triangles to decimate"));
    }
    let target_tris = ((input_tris as f64) * f64::from(ratio))
        .round()
        .clamp(1.0, input_tris as f64) as usize;
    let face_count = old.face_offsets.len().saturating_sub(1);
    let has_materials = old.material_indices.len() == face_count
        && old.material_indices.iter().any(|&material| material >= 0);
    let mut tri_materials = Vec::new();
    if has_materials {
        for (face, window) in old.face_offsets.windows(2).enumerate() {
            let start = window[0] as usize;
            let end = window[1] as usize;
            let count = end.saturating_sub(start).saturating_sub(2);
            let material = u32::try_from(old.material_indices[face].max(0))
                .map_err(|_| invalid("material index out of range"))?;
            for _ in 0..count {
                tri_materials.push(material);
            }
        }
    }
    let has_uv = !old.uvs.is_empty() && old.uvs.len() == old.corner_verts.len();
    let mut tri_uvs = Vec::new();
    if has_uv {
        for window in old.face_offsets.windows(2) {
            let start = window[0] as usize;
            let end = window[1] as usize;
            if end <= start + 2 {
                continue;
            }
            for k in 1..(end - start - 1) {
                tri_uvs.push([
                    old.uvs[start],
                    old.uvs[start + k],
                    old.uvs[start + k + 1],
                ]);
            }
        }
    }
    let input = RemeshMesh {
        positions: triangles.positions,
        triangles: triangles.indices,
        materials: if has_materials { tri_materials } else { Vec::new() },
        uvs: if has_uv { tri_uvs } else { Vec::new() },
    };
    let decimated = engine_result(ba_remesh_gpu::decimate_best_effort(
        &input,
        RemeshDecimate {
            target_tris,
            preserve_uv_seams: has_uv,
            preserve_boundaries: true,
            preserve_sharp: true,
        },
    ))?;
    let out = ba_shape::Geometry {
        positions: decimated.positions,
        indices: decimated.triangles,
    };
    let mut new = geometry_from_triangles(out)?;
    let faces = new.face_offsets.len().saturating_sub(1);
    if faces > 0 && decimated.materials.len() == faces {
        new.material_indices = decimated
            .materials
            .iter()
            .map(|&material| {
                i32::try_from(material).map_err(|_| invalid("material index out of range"))
            })
            .collect::<Result<Vec<_>>>()?;
    } else if let Some(&material) = old.material_indices.first() {
        new.material_indices = vec![material; faces];
    }
    if has_uv && decimated.uvs.len() == faces {
        let mut uvs = Vec::with_capacity(faces * 3);
        for triangle in &decimated.uvs {
            uvs.extend_from_slice(triangle);
        }
        new.uvs = uvs;
    } else if old.corner_verts == new.corner_verts && old.face_offsets == new.face_offsets {
        new.uvs = old.uvs.clone();
    }
    if old.sharp_face.len() == faces && faces > 0 {
        new.sharp_face = old.sharp_face.clone();
    }
    dom(ctx.engine.mesh_replace_dropping_attrs(mesh_h, &new))?;
    clear_custom_normal(ctx, mesh_h)?;
    ctx.mark_edited();
    Ok(())
}

fn closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = point - b;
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
    let cp = point - c;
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

fn apply_shrinkwrap(
    geometry: &mut MeshGeometry,
    source_matrix: Mat4,
    target: &ba_shape::Geometry,
    offset: f32,
) -> Result<()> {
    if target.indices.is_empty() {
        return Err(invalid("shrinkwrap target has no triangles"));
    }
    let inverse = source_matrix.inverse();
    if !inverse.is_finite() {
        return Err(invalid("shrinkwrap source transform is not invertible"));
    }
    let mut triangles = Vec::with_capacity(target.indices.len());
    for &[i0, i1, i2] in &target.indices {
        let a = target
            .positions
            .get(i0 as usize)
            .copied()
            .map(Vec3::from)
            .ok_or_else(|| invalid("shrinkwrap target index out of range"))?;
        let b = target
            .positions
            .get(i1 as usize)
            .copied()
            .map(Vec3::from)
            .ok_or_else(|| invalid("shrinkwrap target index out of range"))?;
        let c = target
            .positions
            .get(i2 as usize)
            .copied()
            .map(Vec3::from)
            .ok_or_else(|| invalid("shrinkwrap target index out of range"))?;
        let normal = (b - a).cross(c - a).normalize_or_zero();
        triangles.push((a, b, c, normal));
    }
    for position in &mut geometry.positions {
        let world = source_matrix.transform_point3(Vec3::from(*position));
        let mut best_distance = f32::INFINITY;
        let mut best_point = world;
        let mut best_normal = Vec3::Z;
        for &(a, b, c, normal) in &triangles {
            let closest = closest_point_on_triangle(world, a, b, c);
            let distance = world.distance_squared(closest);
            if distance < best_distance {
                best_distance = distance;
                best_point = closest;
                best_normal = normal;
            }
        }
        let snapped = best_point + best_normal * offset;
        *position = inverse.transform_point3(snapped).to_array();
    }
    Ok(())
}

fn world_triangles(
    ctx: &mut EngineCtx<'_>,
    obj_h: Handle,
) -> Result<(ba_shape::Geometry, Mat4)> {
    let matrix = ctx.world_matrix(obj_h);
    let name = ctx.object_name_str(obj_h);
    let snapshot = ctx.snapshot_for_render(None)?;
    let evaluated = dom(ba_core::dom::eval::evaluated_mesh_named(&snapshot, &name))?;
    let determinant = matrix.determinant();
    let mut positions = Vec::with_capacity(evaluated.positions.len());
    for point in &evaluated.positions {
        let world = matrix.transform_point3(Vec3::from(*point));
        if !world.is_finite() {
            return Err(invalid("evaluated mesh has non-finite coordinates"));
        }
        positions.push(world.to_array());
    }
    let mut indices = evaluated.triangles;
    if determinant < 0.0 {
        for triangle in &mut indices {
            triangle.swap(0, 1);
        }
    }
    Ok((ba_shape::Geometry { positions, indices }, matrix))
}

pub(crate) fn shrinkwrap(ctx: &mut EngineCtx<'_>, id: u32, target_id: u32, offset: f32) -> Result {
    if id == target_id || !offset.is_finite() {
        return Err(invalid(&format!(
            "shrinkwrap targets the object itself or has offset {offset} | fix: pass another object and a finite offset in metres"
        )));
    }
    let (obj_h, mesh_h) = ctx.resolve_mesh_object(id)?;
    let (target_obj, _) = ctx.resolve_mesh_object(target_id)?;
    let source_matrix = ctx.world_matrix(obj_h);
    let (target, _) = world_triangles(ctx, target_obj)?;
    let mut geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    apply_shrinkwrap(&mut geometry, source_matrix, &target, offset)?;
    dom(ctx.engine.mesh_replace(mesh_h, &geometry))?;
    clear_custom_normal(ctx, mesh_h)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn array(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    count: u32,
    ox: f32,
    oy: f32,
    oz: f32,
) -> Result {
    if count == 0 || ![ox, oy, oz].into_iter().all(f32::is_finite) {
        return Err(invalid(&format!(
            "array got count {count} and offset [{ox}, {oy}, {oz}] | fix: pass a count of 1 or more and finite offsets in metres"
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let had_materials = !old.material_indices.is_empty();
    let engine = GnEngine::cpu();
    let (input, has_uvs) = to_gn_mesh(&engine, &old)?;
    let op = GnArray {
        count,
        constant: Vec3::new(ox, oy, oz),
        relative: Vec3::ZERO,
        object: Mat4::IDENTITY,
        merge: None,
    };
    let output = engine_result(op.apply(&engine, &input))?;
    let corner_uvs = remap_corner_uvs(&GnModifier::Array(op), &input, &output, &old, has_uvs)?;
    let next = from_gn_mesh(&engine, &output, corner_uvs.as_deref(), had_materials)?;
    replace_with_gn(ctx, mesh_h, &old, next)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn mirror_axes(ctx: &mut EngineCtx<'_>, id: u32, axis_mask: u32) -> Result {
    if axis_mask == 0 || axis_mask > 7 {
        return Err(invalid(&format!(
            "axis_mask is {axis_mask} | fix: add up the axes to mirror: X is 1, Y is 2, Z is 4"
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let had_materials = !old.material_indices.is_empty();
    let engine = GnEngine::cpu();
    let (input, has_uvs) = to_gn_mesh(&engine, &old)?;
    let op = GnMirror {
        axes: [axis_mask & 1 != 0, axis_mask & 2 != 0, axis_mask & 4 != 0],
        bisect: false,
        merge: Some(1e-4),
    };
    let output = engine_result(op.apply(&engine, &input))?;
    let corner_uvs = remap_corner_uvs(&GnModifier::Mirror(op), &input, &output, &old, has_uvs)?;
    let next = from_gn_mesh(&engine, &output, corner_uvs.as_deref(), had_materials)?;
    replace_with_gn(ctx, mesh_h, &old, next)?;
    ctx.mark_edited();
    Ok(())
}

fn replace_with_triangles(
    ctx: &mut EngineCtx<'_>,
    mesh_h: Handle,
    old: &MeshGeometry,
    triangles: ba_shape::Geometry,
) -> Result<()> {
    let mut new = geometry_from_triangles(triangles)?;
    let faces = new.face_offsets.len().saturating_sub(1);
    if let Some(&material) = old.material_indices.first() {
        if old.material_indices.iter().any(|&other| other != material) {
            return Err(invalid("the object has more than one material, which this operation cannot keep | fix: run it before assigning the second material"));
        }
        new.material_indices = vec![material; faces];
    }
    if old.corner_verts == new.corner_verts && old.face_offsets == new.face_offsets {
        new.uvs = old.uvs.clone();
    }
    if old.sharp_face.len() == faces && faces > 0 {
        new.sharp_face = old.sharp_face.clone();
    }
    dom(ctx.engine.mesh_replace_dropping_attrs(mesh_h, &new))?;
    clear_custom_normal(ctx, mesh_h)?;
    Ok(())
}

pub(crate) fn boolean(ctx: &mut EngineCtx<'_>, id: u32, other_id: u32, op: &str) -> Result {
    if id == other_id {
        return Err(invalid("the cutter is the object itself | fix: pass another object as the cutter"));
    }
    if !matches!(op, "union" | "difference" | "intersect") {
        return Err(invalid(&format!(
            "boolean operation \"{op}\" does not exist | fix: pass \"union\", \"difference\" or \"intersect\""
        )));
    }
    let (target_obj, target_mesh) = ctx.resolve_mesh_object(id)?;
    let (other_obj, _) = ctx.resolve_mesh_object(other_id)?;
    let (first, matrix) = world_triangles(ctx, target_obj)?;
    let (second, _) = world_triangles(ctx, other_obj)?;
    let mut output = engine_result(model::boolean(&first, &second, op))?;
    let inverse = matrix.inverse();
    if !inverse.is_finite() {
        return Err(invalid("the object's scale is 0 on an axis | fix: give it a scale other than 0 first"));
    }
    for position in &mut output.positions {
        *position = inverse.transform_point3(Vec3::from(*position)).to_array();
    }
    if matrix.determinant() < 0.0 {
        for triangle in &mut output.indices {
            triangle.swap(0, 1);
        }
    }
    let old = dom(ctx.engine.mesh_geometry(target_mesh))?;
    replace_with_triangles(ctx, target_mesh, &old, output)?;
    dom(ctx.engine.set_json(other_obj, "hide_render", json!(true)))?;
    dom(ctx.engine.set_json(other_obj, "hide_viewport", json!(true)))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn modify(ctx: &mut EngineCtx<'_>, id: u32, op: &str, x: f32, y: f32, n: u32) -> Result {
    if !(x.is_finite() && y.is_finite()) {
        return Err(invalid(&format!("{op} got {x} and {y} | fix: pass finite numbers")));
    }
    let (obj_h, mesh_h) = ctx.resolve_mesh_object(id)?;
    let old = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let base = dom_to_triangles(&old)?;
    let result = match op {
        "bevel" => {
            let obj_name = crate::read_id_name(ctx.engine, obj_h);
            engine_result(
                model::bevel(&base, x, n as usize)
                    .map_err(|e| anyhow::anyhow!("bevel on object '{obj_name}': {e:#}")),
            )?
        }
        "subsurf" => engine_result(model::subsurf(&base, n))?,
        "displace" => engine_result(model::displace(base, x, y, n))?,
        "x" | "y" | "z" | "X" | "Y" | "Z" => engine_result(model::mirror(&base, op, x))?,
        _ => {
            return Err(invalid(&format!(
                "mirror axis \"{op}\" does not exist | fix: pass \"x\", \"y\" or \"z\""
            )));
        }
    };
    replace_with_triangles(ctx, mesh_h, &old, result)?;
    ctx.mark_edited();
    Ok(())
}

struct JoinAttribute {
    name: String,
    domain: MeshAttributeDomain,
    ty: MeshAttributeType,
    data: JoinAttributeData,
}

enum JoinAttributeData {
    Floats(Vec<f32>),
    Ints(Vec<i32>),
}

struct JoinShapeKeyBlock {
    name: String,
    points: Vec<[f32; 3]>,
    relative: usize,
    value: f32,
    slider_min: f32,
    slider_max: f32,
    position: f32,
    interpolation: i32,
    muted: bool,
    vertex_group: String,
}

struct JoinShapeKeys {
    relative: bool,
    time: f32,
    blocks: Vec<JoinShapeKeyBlock>,
}

struct JoinSnapshot {
    object: Handle,
    mesh_handle: Handle,
    relative: Mat4,
    mesh: ba_data_abi::blend::mesh::Mesh,
    materials: Vec<Option<Handle>>,
    uv_layers: Vec<(String, Vec<[f32; 2]>)>,
    attributes: Vec<JoinAttribute>,
    shape_keys: Option<JoinShapeKeys>,
}

fn read_join_shape_keys(
    engine: &NativeEngine,
    mesh_h: Handle,
    relative: Mat4,
) -> Result<Option<JoinShapeKeys>> {
    let Some(key_h) = dom(engine.ptr(mesh_h, "shape_keys"))? else {
        return Ok(None);
    };
    let key = dom(engine.value(key_h))?;
    if key.ty() != "Key" {
        return Err(invalid("invalid shape key data"));
    }
    let relative_key = key.int("type") != 0;
    let time = key.float("ctime");
    let mut blocks = Vec::new();
    let mut seen = HashSet::new();
    for block_h in shape_key_blocks(engine, mesh_h)? {
        let v = dom(engine.value(block_h))?;
        if v.ty() != "KeyBlock" {
            return Err(invalid("invalid shape key block"));
        }
        let name = v.string("name").to_owned();
        if !seen.insert(name.clone()) {
            return Err(invalid(&format!(
                "mesh has duplicate shape key name {name:?} | fix: make shape key names unique before joining"
            )));
        }
        let raw_points = dom(engine.key_block_points(block_h))?;
        let mut points = Vec::with_capacity(raw_points.len());
        for p in raw_points {
            let transformed = relative.transform_point3(Vec3::from(p));
            if !transformed.is_finite() {
                return Err(invalid("joined shape key has non-finite coordinates"));
            }
            points.push(transformed.to_array());
        }
        blocks.push(JoinShapeKeyBlock {
            name,
            points,
            relative: usize::try_from(v.int("relative").max(0)).unwrap_or(0),
            value: v.float("curval"),
            slider_min: v.float("slidermin"),
            slider_max: v.float("slidermax"),
            position: v.float("pos"),
            interpolation: i32::try_from(v.int("type")).unwrap_or(0),
            muted: v.int("flag") & 1 != 0,
            vertex_group: v.string("vgroup").to_owned(),
        });
    }
    Ok(Some(JoinShapeKeys {
        relative: relative_key,
        time,
        blocks,
    }))
}

pub(crate) fn join(ctx: &mut EngineCtx<'_>, target_id: u32, other_ids: &[u32]) -> Result {
    let (target_obj, target_mesh) = ctx.resolve_mesh_object(target_id)?;
    let mut seen = HashSet::new();
    seen.insert(target_id);
    for &other_id in other_ids {
        if !seen.insert(other_id) {
            return Err(invalid("join lists the target itself or the same object twice | fix: list every other object once"));
        }
    }
    if other_ids.is_empty() {
        return Ok(());
    }
    let (active_uv, default_uv, active_color, default_color) = {
        let value = dom(ctx.engine.value(target_mesh))?;
        (
            value.string("active_uv_map_attribute").to_owned(),
            value.string("default_uv_map_attribute").to_owned(),
            value.string("active_color_attribute").to_owned(),
            value.string("default_color_attribute").to_owned(),
        )
    };
    let target_world = ctx.world_matrix(target_obj);
    if target_world.determinant().abs() <= 1e-12 {
        return Err(invalid("the target's scale is 0 on an axis | fix: give it a scale other than 0 first"));
    }
    let target_inverse = target_world.inverse();
    if !target_inverse.is_finite() {
        return Err(invalid("the target's scale is 0 on an axis | fix: give it a scale other than 0 first"));
    }
    let mut objects = Vec::with_capacity(other_ids.len() + 1);
    objects.push((target_obj, target_mesh, true));
    for &other_id in other_ids {
        let (other_obj, other_mesh) = ctx.resolve_mesh_object(other_id)?;
        objects.push((other_obj, other_mesh, false));
    }
    let mut snapshots = Vec::with_capacity(objects.len());
    for (obj_h, mesh_h, is_target) in objects {
        let relative = if is_target {
            Mat4::IDENTITY
        } else {
            target_inverse * ctx.world_matrix(obj_h)
        };
        if !relative.is_finite() {
            return Err(invalid("join transform is not finite"));
        }
        let mesh = dom(ctx.engine.mesh_read(mesh_h))?;
        let materials = dom(ctx.engine.material_slots(obj_h))?;
        let mut uv_layers: Vec<(String, Vec<[f32; 2]>)> = mesh
            .uv_maps
            .iter()
            .map(|layer| (layer.name.clone(), layer.values.as_ref().to_vec()))
            .collect();
        if uv_layers.is_empty() && !mesh.uvs.is_empty() {
            uv_layers.push(("UVMap".into(), mesh.uvs.as_ref().to_vec()));
        }
        let uv_names: HashSet<String> = uv_layers.iter().map(|(name, _)| name.clone()).collect();
        let mut attributes = Vec::new();
        for info in dom(ctx.engine.mesh_attributes(obj_h))? {
            let name = info.name.as_str();
            if name.starts_with('.')
                || matches!(
                    name,
                    "position" | "material_index" | "sharp_face" | "sharp_edge"
                )
                || uv_names.contains(name)
            {
                continue;
            }
            let Some(domain) = MeshAttributeDomain::from_name(info.domain) else {
                continue;
            };
            let Some(ty) = MeshAttributeType::from_name(info.data_type) else {
                continue;
            };
            let collection = format!("attributes.{name}");
            let data = match ty {
                MeshAttributeType::Int | MeshAttributeType::Bool => JoinAttributeData::Ints(dom(
                    ctx.engine.foreach_get_ints(obj_h, &collection, "value", 1),
                )?),
                MeshAttributeType::Float => JoinAttributeData::Floats(dom(ctx
                    .engine
                    .foreach_get_floats(obj_h, &collection, "value", 1))?),
                MeshAttributeType::Float2 => JoinAttributeData::Floats(dom(ctx
                    .engine
                    .foreach_get_floats(obj_h, &collection, "vector", 2))?),
                MeshAttributeType::FloatVector => JoinAttributeData::Floats(dom(ctx
                    .engine
                    .foreach_get_floats(obj_h, &collection, "vector", 3))?),
                MeshAttributeType::Quaternion => JoinAttributeData::Floats(dom(ctx
                    .engine
                    .foreach_get_floats(obj_h, &collection, "value", 4))?),
                MeshAttributeType::FloatColor | MeshAttributeType::ByteColor => {
                    JoinAttributeData::Floats(dom(ctx.engine.foreach_get_floats(
                        obj_h,
                        &collection,
                        "color",
                        4,
                    ))?)
                }
            };
            attributes.push(JoinAttribute {
                name: info.name,
                domain,
                ty,
                data,
            });
        }
        let shape_keys = read_join_shape_keys(ctx.engine, mesh_h, relative)?;
        snapshots.push(JoinSnapshot {
            object: obj_h,
            mesh_handle: mesh_h,
            relative,
            mesh,
            materials,
            uv_layers,
            attributes,
            shape_keys,
        });
    }
    let mut merged_materials: Vec<Option<Handle>> = snapshots[0].materials.clone();
    let mut slot_remaps: Vec<Vec<i32>> = Vec::with_capacity(snapshots.len());
    for (index, snapshot) in snapshots.iter().enumerate() {
        if index == 0 {
            slot_remaps.push((0..snapshot.materials.len() as i32).collect());
            continue;
        }
        let mut remap = Vec::with_capacity(snapshot.materials.len());
        for &material in &snapshot.materials {
            if let Some(existing) = merged_materials.iter().position(|&slot| slot == material) {
                remap.push(existing as i32);
            } else {
                remap.push(merged_materials.len() as i32);
                merged_materials.push(material);
            }
        }
        slot_remaps.push(remap);
    }
    let any_materials = !merged_materials.is_empty()
        && snapshots
            .iter()
            .any(|snapshot| !snapshot.mesh.material_indices.is_empty());
    let slot_map: Vec<i32> = (0..merged_materials.len() as i32).collect();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    let mut sharp_edge: Vec<bool> = Vec::new();
    let mut corner_verts: Vec<i32> = Vec::new();
    let mut face_offsets: Vec<i32> = Vec::new();
    let mut material_indices: Vec<i32> = Vec::new();
    let mut sharp_face: Vec<bool> = Vec::new();
    let any_sharp_edge = snapshots
        .iter()
        .any(|snapshot| !snapshot.mesh.sharp_edge.is_empty());
    let any_sharp_face = snapshots
        .iter()
        .any(|snapshot| !snapshot.mesh.sharp_face.is_empty());
    for (snapshot_index, snapshot) in snapshots.iter().enumerate() {
        let vertex_offset =
            i32::try_from(positions.len()).map_err(|_| invalid("too many vertices"))?;
        for &point in &snapshot.mesh.positions {
            let world = snapshot.relative.transform_point3(Vec3::from(point));
            positions.push(world.to_array());
        }
        for &[a, b] in &snapshot.mesh.edges {
            edges.push([a + vertex_offset, b + vertex_offset]);
        }
        if any_sharp_edge {
            if snapshot.mesh.sharp_edge.len() == snapshot.mesh.edges.len() {
                sharp_edge.extend_from_slice(&snapshot.mesh.sharp_edge);
            } else {
                sharp_edge.resize(sharp_edge.len() + snapshot.mesh.edges.len(), false);
            }
        }
        let flip_winding = snapshot.relative.determinant() < 0.0;
        let face_count = snapshot.mesh.face_count();
        for face in 0..face_count {
            if face_offsets.is_empty() {
                face_offsets.push(0);
            }
            let start = snapshot.mesh.face_offsets[face] as usize;
            let end = snapshot.mesh.face_offsets[face + 1] as usize;
            if flip_winding {
                for &vertex in snapshot.mesh.corner_verts[start..end].iter().rev() {
                    corner_verts.push(vertex + vertex_offset);
                }
            } else {
                for &vertex in &snapshot.mesh.corner_verts[start..end] {
                    corner_verts.push(vertex + vertex_offset);
                }
            }
            face_offsets
                .push(i32::try_from(corner_verts.len()).map_err(|_| invalid("too many corners"))?);
            if any_materials {
                let raw = snapshot
                    .mesh
                    .material_indices
                    .get(face)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize;
                let remapped = slot_remaps[snapshot_index]
                    .get(raw)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize;
                let slot = slot_map.get(remapped).copied().unwrap_or(0);
                material_indices.push(slot);
            }
            if any_sharp_face {
                sharp_face.push(snapshot.mesh.sharp_face.get(face).copied().unwrap_or(false));
            }
        }
    }
    let mut uv_order: Vec<String> = Vec::new();
    let mut uv_seen: HashSet<String> = HashSet::new();
    for snapshot in &snapshots {
        for (name, _) in &snapshot.uv_layers {
            if uv_seen.insert(name.clone()) {
                uv_order.push(name.clone());
            }
        }
    }
    let merged_uvs: Vec<(String, Vec<f32>)> = uv_order
        .iter()
        .map(|name| {
            let mut flat = Vec::with_capacity(corner_verts.len() * 2);
            for snapshot in &snapshots {
                let corners = snapshot.mesh.corner_verts.len();
                if let Some((_, values)) =
                    snapshot.uv_layers.iter().find(|(layer, _)| layer == name)
                    && values.len() == corners
                {
                    if snapshot.relative.determinant() < 0.0 {
                        for window in snapshot.mesh.face_offsets.windows(2) {
                            let start = window[0].max(0) as usize;
                            let end = (window[1].max(0) as usize).min(corners);
                            for corner in (start..end).rev() {
                                let [u, v] = values[corner];
                                flat.push(u);
                                flat.push(v);
                            }
                        }
                    } else {
                        for &[u, v] in values {
                            flat.push(u);
                            flat.push(v);
                        }
                    }
                } else {
                    flat.resize(flat.len() + corners * 2, 0.0);
                }
            }
            (name.clone(), flat)
        })
        .collect();
    let mut attribute_order: Vec<(String, MeshAttributeDomain, MeshAttributeType)> = Vec::new();
    let mut attribute_index: HashMap<String, usize> = HashMap::new();
    for snapshot in &snapshots {
        for attribute in &snapshot.attributes {
            if !attribute_index.contains_key(&attribute.name) {
                attribute_index.insert(attribute.name.clone(), attribute_order.len());
                attribute_order.push((attribute.name.clone(), attribute.domain, attribute.ty));
            }
        }
    }
    // Snapshot and merge vertex groups across all joined objects before replacing geometry.
    let mut vg_order: Vec<String> = Vec::new();
    let mut vg_data: HashMap<String, (Vec<i32>, Vec<f32>)> = HashMap::new();
    let mut vg_vert_base = 0i32;
    for snapshot in &snapshots {
        if let Ok(names) = ctx.engine.mesh_vertex_group_names(snapshot.object) {
            for gname in names {
                if !vg_data.contains_key(&gname) {
                    vg_order.push(gname.clone());
                    vg_data.insert(gname.clone(), (Vec::new(), Vec::new()));
                }
                if let Ok(weights) = ctx
                    .engine
                    .mesh_vertex_group_weights(snapshot.object, &gname)
                {
                    let entry = vg_data.get_mut(&gname).unwrap();
                    for (vi, w) in weights.into_iter().enumerate() {
                        if w > 0.0 {
                            entry.0.push(vg_vert_base + vi as i32);
                            entry.1.push(w);
                        }
                    }
                }
            }
        }
        vg_vert_base += snapshot.mesh.positions.len() as i32;
    }
    let geometry = MeshGeometry {
        positions,
        edges,
        corner_verts,
        face_offsets,
        uvs: Vec::new(),
        material_indices,
        sharp_face,
        sharp_edge,
    };
    let target_shape_key = dom(ctx.engine.ptr(target_mesh, "shape_keys"))?;
    let target_shapenr = dom(ctx.engine.value(target_obj))?.int("shapenr");
    let merged_mats_ref = &merged_materials;
    let vg_batch: Vec<(String, Vec<i32>, Vec<f32>)> = vg_order
        .into_iter()
        .map(|name| {
            let (idx, w) = vg_data.remove(&name).unwrap_or_default();
            (name, idx, w)
        })
        .collect();
    dom(ctx.engine.transaction(|eng| {
        if target_shape_key.is_some() {
            eng.mesh_detach_shape_keys(target_mesh)?;
        }
        if !vg_batch.is_empty() {
            eng.mesh_clear_vertex_groups(target_mesh)?;
        }
        // Slots before faces: a face needs its slot, and clearing them moves every face to 0.
        eng.clear_materials(target_mesh)?;
        for material in merged_mats_ref {
            match material {
                Some(handle) => eng.append_material(target_mesh, *handle)?,
                None => eng.append_empty_material_slot(target_mesh)?,
            }
        }
        eng.mesh_replace_dropping_attrs(target_mesh, &geometry)?;
        if let Some(key) = target_shape_key {
            eng.mesh_attach_shape_keys(target_mesh, key)?;
        }
        if !vg_batch.is_empty() {
            eng.vertex_groups_assign_batch(snapshots[0].object, &vg_batch)?;
        }
        Ok(())
    }))?;
    for (name, flat) in &merged_uvs {
        dom(ctx.engine.mesh_attribute_set(
            target_mesh,
            name,
            MeshAttributeDomain::Corner,
            MeshAttributeType::Float2,
            MeshAttributeValues::Floats(flat),
        ))?;
    }
    if !active_uv.is_empty() && uv_seen.contains(&active_uv) {
        dom(ctx
            .engine
            .set_json(target_mesh, "active_uv_map_attribute", json!(active_uv)))?;
    }
    if !default_uv.is_empty() && uv_seen.contains(&default_uv) {
        dom(ctx
            .engine
            .set_json(target_mesh, "default_uv_map_attribute", json!(default_uv)))?;
    }
    for (name, domain, ty) in &attribute_order {
        let count_of = |snapshot: &JoinSnapshot| match *domain {
            MeshAttributeDomain::Point => snapshot.mesh.positions.len(),
            MeshAttributeDomain::Edge => snapshot.mesh.edges.len(),
            MeshAttributeDomain::Face => snapshot.mesh.face_count(),
            MeshAttributeDomain::Corner => snapshot.mesh.corner_verts.len(),
        };
        let width = ty.width();
        match ty {
            MeshAttributeType::Int | MeshAttributeType::Bool => {
                let mut merged = Vec::new();
                for snapshot in &snapshots {
                    let count = count_of(snapshot);
                    if let Some(source) = snapshot
                        .attributes
                        .iter()
                        .find(|attr| &attr.name == name && attr.domain == *domain)
                    {
                        match &source.data {
                            JoinAttributeData::Ints(values) if values.len() == count => {
                                if *domain == MeshAttributeDomain::Corner
                                    && snapshot.relative.determinant() < 0.0
                                {
                                    for window in snapshot.mesh.face_offsets.windows(2) {
                                        let s = window[0].max(0) as usize;
                                        let e = (window[1].max(0) as usize).min(count);
                                        for c in (s..e).rev() {
                                            merged.push(values[c]);
                                        }
                                    }
                                } else {
                                    merged.extend_from_slice(values);
                                }
                            }
                            JoinAttributeData::Floats(values) if values.len() == count => {
                                if *domain == MeshAttributeDomain::Corner
                                    && snapshot.relative.determinant() < 0.0
                                {
                                    for window in snapshot.mesh.face_offsets.windows(2) {
                                        let s = window[0].max(0) as usize;
                                        let e = (window[1].max(0) as usize).min(count);
                                        for c in (s..e).rev() {
                                            merged.push(values[c] as i32);
                                        }
                                    }
                                } else {
                                    merged.extend(values.iter().map(|&value| value as i32));
                                }
                            }
                            _ => merged.resize(merged.len() + count, 0),
                        }
                    } else {
                        merged.resize(merged.len() + count, 0);
                    }
                }
                dom(ctx.engine.mesh_attribute_set(
                    target_mesh,
                    name,
                    *domain,
                    *ty,
                    MeshAttributeValues::Ints(&merged),
                ))?;
            }
            _ => {
                let mut merged = Vec::new();
                for snapshot in &snapshots {
                    let count = count_of(snapshot) * width;
                    if let Some(source) = snapshot
                        .attributes
                        .iter()
                        .find(|attr| &attr.name == name && attr.domain == *domain)
                    {
                        match &source.data {
                            JoinAttributeData::Floats(values) if values.len() == count => {
                                if *domain == MeshAttributeDomain::Corner
                                    && snapshot.relative.determinant() < 0.0
                                {
                                    let corners = count / width.max(1);
                                    for window in snapshot.mesh.face_offsets.windows(2) {
                                        let s = window[0].max(0) as usize;
                                        let e = (window[1].max(0) as usize).min(corners);
                                        for c in (s..e).rev() {
                                            merged.extend_from_slice(
                                                &values[c * width..(c + 1) * width],
                                            );
                                        }
                                    }
                                } else {
                                    merged.extend_from_slice(values);
                                }
                            }
                            JoinAttributeData::Ints(values) if values.len() == count => {
                                if *domain == MeshAttributeDomain::Corner
                                    && snapshot.relative.determinant() < 0.0
                                {
                                    let corners = count / width.max(1);
                                    for window in snapshot.mesh.face_offsets.windows(2) {
                                        let s = window[0].max(0) as usize;
                                        let e = (window[1].max(0) as usize).min(corners);
                                        for c in (s..e).rev() {
                                            merged.extend(
                                                values[c * width..(c + 1) * width]
                                                    .iter()
                                                    .map(|&v| v as f32),
                                            );
                                        }
                                    }
                                } else {
                                    merged.extend(values.iter().map(|&value| value as f32));
                                }
                            }
                            _ => merged.resize(merged.len() + count, 0.0),
                        }
                    } else {
                        merged.resize(merged.len() + count, 0.0);
                    }
                }
                dom(ctx.engine.mesh_attribute_set(
                    target_mesh,
                    name,
                    *domain,
                    *ty,
                    MeshAttributeValues::Floats(&merged),
                ))?;
            }
        }
    }
    if !active_color.is_empty() && attribute_index.contains_key(&active_color) {
        dom(ctx
            .engine
            .set_json(target_mesh, "active_color_attribute", json!(active_color)))?;
    }
    if !default_color.is_empty() && attribute_index.contains_key(&default_color) {
        dom(ctx
            .engine
            .set_json(target_mesh, "default_color_attribute", json!(default_color)))?;
    }
    apply_join_shape_keys(
        ctx,
        &snapshots,
        target_obj,
        target_mesh,
        target_shape_key,
        target_shapenr,
    )?;
    for snapshot in &snapshots[1..] {
        dom(ctx.engine.remove_object_unlinking(snapshot.object))?;
        let users = dom(ctx.engine.get_json(snapshot.mesh_handle, "users"))?
            .as_i64()
            .ok_or_else(|| invalid("invalid mesh user count"))?;
        if users == 0 {
            dom(ctx.engine.remove(snapshot.mesh_handle))?;
        }
    }
    ctx.mark_edited();
    Ok(())
}

fn shape_key_interpolation_name(code: i32) -> Result<&'static str> {
    match code {
        0 => Ok("KEY_LINEAR"),
        1 => Ok("KEY_CARDINAL"),
        2 => Ok("KEY_BSPLINE"),
        3 => Ok("KEY_CATMULL_ROM"),
        _ => Err(invalid(&format!(
            "shape key interpolation {code} is not supported | fix: use 0 linear, 1 cardinal, 2 B-spline or 3 Catmull-Rom"
        ))),
    }
}

fn combined_shape_key_points(
    snapshots: &[JoinSnapshot],
    bases: &[Vec<[f32; 3]>],
    name: Option<&str>,
) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for (index, snapshot) in snapshots.iter().enumerate() {
        let block = snapshot
            .shape_keys
            .as_ref()
            .filter(|keys| !keys.blocks.is_empty())
            .and_then(|keys| match name {
                None => keys.blocks.first(),
                Some(name) => keys
                    .blocks
                    .iter()
                    .find(|block| block.name.as_str() == name),
            });
        match block {
            Some(block) => out.extend_from_slice(&block.points),
            None => out.extend_from_slice(&bases[index]),
        }
    }
    out
}

fn apply_new_join_shape_key_metadata(
    ctx: &mut EngineCtx<'_>,
    block: Handle,
    meta: &JoinShapeKeyBlock,
    interpolation: &str,
) -> Result<()> {
    dom(ctx
        .engine
        .set_json(block, "value", json!(f64::from(meta.value))))?;
    dom(ctx
        .engine
        .set_json(block, "slider_min", json!(f64::from(meta.slider_min))))?;
    dom(ctx
        .engine
        .set_json(block, "slider_max", json!(f64::from(meta.slider_max))))?;
    dom(ctx.engine.set_json(block, "mute", json!(meta.muted)))?;
    if !meta.vertex_group.is_empty() {
        dom(ctx
            .engine
            .set_json(block, "vertex_group", json!(meta.vertex_group.as_str())))?;
    }
    dom(ctx
        .engine
        .set_json(block, "interpolation", json!(interpolation)))?;
    Ok(())
}

fn apply_join_shape_keys(
    ctx: &mut EngineCtx<'_>,
    snapshots: &[JoinSnapshot],
    target_obj: Handle,
    target_mesh: Handle,
    target_key: Option<Handle>,
    target_shapenr: i64,
) -> Result<()> {
    let any_keys = snapshots
        .iter()
        .any(|snapshot| snapshot.shape_keys.as_ref().is_some_and(|keys| !keys.blocks.is_empty()));
    if !any_keys {
        return Ok(());
    }
    let mut basis_name = "Basis".to_owned();
    let mut basis_source: Option<(usize, usize)> = None;
    for (snapshot_index, snapshot) in snapshots.iter().enumerate() {
        let Some(keys) = &snapshot.shape_keys else {
            continue;
        };
        let Some(block) = keys.blocks.first() else {
            continue;
        };
        basis_name.clone_from(&block.name);
        basis_source = Some((snapshot_index, 0));
        break;
    }
    let mut combined_names = vec![basis_name.clone()];
    let mut name_to_index: HashMap<String, usize> = HashMap::new();
    name_to_index.insert(basis_name.clone(), 0);
    for snapshot in snapshots {
        let Some(keys) = &snapshot.shape_keys else {
            continue;
        };
        for block in keys.blocks.iter().skip(1) {
            if !name_to_index.contains_key(&block.name) {
                let index = combined_names.len();
                name_to_index.insert(block.name.clone(), index);
                combined_names.push(block.name.clone());
            }
        }
    }
    let block_maps: Vec<Vec<usize>> = snapshots
        .iter()
        .map(|snapshot| match &snapshot.shape_keys {
            Some(keys) if !keys.blocks.is_empty() => {
                let mut map = Vec::with_capacity(keys.blocks.len());
                map.push(0);
                for block in keys.blocks.iter().skip(1) {
                    map.push(name_to_index.get(&block.name).copied().unwrap_or(0));
                }
                map
            }
            _ => Vec::new(),
        })
        .collect();
    let mut bases: Vec<Vec<[f32; 3]>> = Vec::with_capacity(snapshots.len());
    for snapshot in snapshots {
        let vertex_count = snapshot.mesh.positions.len();
        let points = match &snapshot.shape_keys {
            Some(keys) if !keys.blocks.is_empty() => {
                for block in &keys.blocks {
                    if block.points.len() != vertex_count {
                        return Err(invalid(&format!(
                            "shape key {:?} has {} points but the mesh has {vertex_count} vertices | fix: rebuild the shape key before joining",
                            block.name,
                            block.points.len()
                        )));
                    }
                }
                keys.blocks[0].points.clone()
            }
            _ => {
                let mut points = Vec::with_capacity(vertex_count);
                for &point in &snapshot.mesh.positions {
                    let transformed = snapshot.relative.transform_point3(Vec3::from(point));
                    if !transformed.is_finite() {
                        return Err(invalid("joined shape key has non-finite coordinates"));
                    }
                    points.push(transformed.to_array());
                }
                points
            }
        };
        bases.push(points);
    }
    let (combined_relative, combined_time) = if target_key.is_some() {
        snapshots[0]
            .shape_keys
            .as_ref()
            .map_or((true, 0.0), |keys| (keys.relative, keys.time))
    } else {
        snapshots
            .iter()
            .filter_map(|snapshot| snapshot.shape_keys.as_ref())
            .find(|keys| !keys.blocks.is_empty())
            .map_or((true, 0.0), |keys| (keys.relative, keys.time))
    };
    let target_blocks = shape_key_blocks(ctx.engine, target_mesh)?;
    let mut existing: HashMap<String, Handle> = HashMap::new();
    for block in target_blocks {
        let name = dom(ctx.engine.value(block))?.string("name").to_owned();
        existing.insert(name, block);
    }
    let basis_points = combined_shape_key_points(snapshots, &bases, None);
    if let Some(&handle) = existing.get(&basis_name) {
        dom(ctx.engine.key_block_rewrite(handle, &basis_points, None, None))?;
    } else {
        let basis_meta = basis_source.and_then(|(snapshot_index, block_index)| {
            let block = snapshots[snapshot_index]
                .shape_keys
                .as_ref()?
                .blocks
                .get(block_index)?;
            Some((block, snapshot_index))
        });
        let mapped_relative = match basis_meta {
            Some((meta, snapshot_index)) => block_maps[snapshot_index]
                .get(meta.relative)
                .copied()
                .ok_or_else(|| {
                    invalid(&format!(
                        "shape key {:?} refers to missing shape key {} | fix: repair the shape key relative index before joining",
                        meta.name, meta.relative
                    ))
                })?,
            None => 0,
        };
        let position = basis_meta.map_or(0.0, |(meta, _)| meta.position);
        let interpolation = match basis_meta {
            Some((meta, _)) => shape_key_interpolation_name(meta.interpolation)?,
            None => "KEY_LINEAR",
        };
        let new_block = dom(ctx.engine.shape_key_add(target_obj, &basis_name, false))?;
        dom(ctx.engine.key_block_rewrite(
            new_block,
            &basis_points,
            Some(mapped_relative),
            Some(position),
        ))?;
        if let Some((meta, _)) = basis_meta {
            apply_new_join_shape_key_metadata(ctx, new_block, meta, interpolation)?;
        }
    }
    for name in combined_names.iter().skip(1) {
        let Some((meta, mapped_relative)) = snapshots
            .iter()
            .enumerate()
            .find_map(|(snapshot_index, snapshot)| {
                let keys = snapshot.shape_keys.as_ref()?;
                let block_index = keys
                    .blocks
                    .iter()
                    .position(|block| block.name.as_str() == name.as_str())?;
                let meta = &keys.blocks[block_index];
                let mapped_relative = block_maps[snapshot_index]
                    .get(meta.relative)
                    .copied()
                    .ok_or_else(|| {
                        invalid(&format!(
                            "shape key {:?} refers to missing shape key {} | fix: repair the shape key relative index before joining",
                            meta.name, meta.relative
                        ))
                    });
                Some(mapped_relative.map(|mapped_relative| (meta, mapped_relative)))
            })
            .transpose()?
        else {
            continue;
        };
        let points = combined_shape_key_points(snapshots, &bases, Some(name.as_str()));
        if let Some(&handle) = existing.get(name.as_str()) {
            dom(ctx.engine.key_block_rewrite(handle, &points, None, None))?;
        } else {
            let interpolation = shape_key_interpolation_name(meta.interpolation)?;
            let new_block = dom(ctx.engine.shape_key_add(target_obj, name, false))?;
            dom(ctx.engine.key_block_rewrite(
                new_block,
                &points,
                Some(mapped_relative),
                Some(meta.position),
            ))?;
            apply_new_join_shape_key_metadata(ctx, new_block, meta, interpolation)?;
        }
    }
    if target_key.is_none() {
        let key_h = dom(ctx.engine.ptr(target_mesh, "shape_keys"))?
            .ok_or_else(|| invalid("shape key creation failed"))?;
        dom(ctx
            .engine
            .set_json(key_h, "use_relative", json!(combined_relative)))?;
        dom(ctx
            .engine
            .set_json(key_h, "eval_time", json!(f64::from(combined_time))))?;
        dom(ctx
            .engine
            .set_json(target_obj, "active_shape_key_index", json!(0)))?;
    } else if target_shapenr > 0 {
        dom(ctx
            .engine
            .set_json(target_obj, "active_shape_key_index", json!(target_shapenr - 1)))?;
    }
    Ok(())
}

fn modifier_text(spec: &BaModifierSpec) -> Result<String> {
    if spec.text.is_null() {
        return Ok(String::new());
    }
    // SAFETY: the C ABI caller guarantees spec.text points to a NUL-terminated
    // UTF-8 string that stays alive for this call.
    let text = unsafe { std::ffi::CStr::from_ptr(spec.text) }
        .to_str()
        .map_err(|_| invalid("modifier text is not valid UTF-8"))?;
    Ok(text.to_owned())
}

pub(crate) fn add_modifier(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    spec: &BaModifierSpec,
) -> Result {
    if spec.kind > BA_MOD_MESH_SEQUENCE_CACHE
        || ![spec.param0, spec.param1, spec.param2, spec.param3]
            .into_iter()
            .all(f32::is_finite)
    {
        return Err(invalid("invalid modifier kind or nonfinite parameters"));
    }
    let (obj_h, _) = ctx.resolve_mesh_object(id)?;
    let target = match spec.kind {
        BA_MOD_SHRINKWRAP | BA_MOD_DATA_TRANSFER => {
            if spec.target_id == id {
                return Err(invalid("modifier cannot target itself"));
            }
            let (target_obj, _) = ctx.resolve_mesh_object(spec.target_id)?;
            Some(target_obj)
        }
        BA_MOD_ARMATURE if spec.target_id != u32::MAX => Some(ctx.resolve_object(spec.target_id)?),
        _ => None,
    };
    let label = if matches!(spec.kind, BA_MOD_MASK | BA_MOD_MESH_SEQUENCE_CACHE) {
        let label = modifier_text(spec)?;
        if label.is_empty() {
            return Err(invalid(if spec.kind == BA_MOD_MASK {
                "MASK modifier requires a vertex group name"
            } else {
                "MESH_SEQUENCE_CACHE modifier requires a path pattern"
            }));
        }
        label
    } else {
        String::new()
    };
    let kind_name = match spec.kind {
        BA_MOD_SUBSURF => "SUBSURF",
        BA_MOD_BEVEL => "BEVEL",
        BA_MOD_SOLIDIFY => "SOLIDIFY",
        BA_MOD_DISPLACE => "DISPLACE",
        BA_MOD_SHRINKWRAP => "SHRINKWRAP",
        BA_MOD_DATA_TRANSFER => "DATA_TRANSFER",
        BA_MOD_ARMATURE => "ARMATURE",
        BA_MOD_MASK => "MASK",
        BA_MOD_MESH_SEQUENCE_CACHE => "MESH_SEQUENCE_CACHE",
        _ => return Err(invalid("invalid modifier kind")),
    };
    let modifier = dom(ctx.engine.create_modifier(obj_h, kind_name, name))?;
    let target_name = target.map(|handle| ctx.object_name_str(handle));
    let configured: Result = (|| {
        match spec.kind {
            BA_MOD_SUBSURF => {
                let levels = i64::from(spec.count.max(1));
                dom(ctx.engine.set_json(modifier, "levels", json!(levels)))?;
                dom(ctx
                    .engine
                    .set_json(modifier, "render_levels", json!(levels)))?;
            }
            BA_MOD_BEVEL => {
                let width = if spec.param0 > 0.0 { spec.param0 } else { 0.05 };
                let segments = i64::from(spec.count.max(1));
                let profile = if spec.param1 > 0.0 {
                    spec.param1.clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let affect = if spec.flags & 1 != 0 {
                    "VERTICES"
                } else {
                    "EDGES"
                };
                dom(ctx
                    .engine
                    .set_json(modifier, "width", json!(f64::from(width))))?;
                dom(ctx.engine.set_json(modifier, "segments", json!(segments)))?;
                dom(ctx
                    .engine
                    .set_json(modifier, "profile", json!(f64::from(profile))))?;
                dom(ctx.engine.set_json(modifier, "affect", json!(affect)))?;
            }
            BA_MOD_SOLIDIFY => {
                let thickness = if spec.param0 != 0.0 {
                    spec.param0
                } else {
                    0.02
                };
                let offset = spec.param1;
                let rim = spec.flags & 1 == 0;
                dom(ctx
                    .engine
                    .set_json(modifier, "thickness", json!(f64::from(thickness))))?;
                dom(ctx
                    .engine
                    .set_json(modifier, "offset", json!(f64::from(offset))))?;
                dom(ctx.engine.set_json(modifier, "use_rim", json!(rim)))?;
            }
            BA_MOD_DISPLACE => {
                dom(ctx
                    .engine
                    .set_json(modifier, "strength", json!(f64::from(spec.param0))))?;
                dom(ctx.engine.set_json(modifier, "mid_level", json!(0.5)))?;
                dom(ctx.engine.set_json(modifier, "direction", json!("Z")))?;
                dom(ctx.engine.set_json(modifier, "space", json!("LOCAL")))?;
            }
            BA_MOD_SHRINKWRAP => {
                let target_obj = target.ok_or_else(|| invalid("missing shrinkwrap target"))?;
                dom(ctx.engine.set_ptr(modifier, "target", Some(target_obj)))?;
            }
            BA_MOD_DATA_TRANSFER => {
                let target_name = target_name
                    .as_deref()
                    .ok_or_else(|| invalid("missing data transfer target"))?;
                dom(ctx.engine.set_json(modifier, "object", json!(target_name)))?;
            }
            BA_MOD_ARMATURE => {
                if let Some(target_obj) = target {
                    dom(ctx.engine.set_ptr(modifier, "object", Some(target_obj)))?;
                }
            }
            BA_MOD_MASK => {
                dom(ctx.engine.set_json(modifier, "vertex_group", json!(label)))?;
                dom(ctx
                    .engine
                    .set_json(modifier, "threshold", json!(f64::from(spec.param0))))?;
                if spec.flags & 1 != 0 {
                    dom(ctx
                        .engine
                        .set_json(modifier, "invert_vertex_group", json!(true)))?;
                }
            }
            BA_MOD_MESH_SEQUENCE_CACHE => {
                dom(ctx.engine.set_json(modifier, "object_path", json!(label)))?;
            }
            _ => return Err(invalid("invalid modifier kind")),
        }
        Ok(())
    })();
    if let Err(error) = configured {
        dom(ctx.engine.remove_modifier(obj_h, modifier))?;
        return Err(error);
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_modifier_param(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    mod_name: &str,
    param_name: &str,
    value: f32,
) -> Result {
    if !value.is_finite() {
        return Err(invalid(&format!("{param_name} is {value} | fix: pass a finite number")));
    }
    let (obj_h, _) = ctx.resolve_mesh_object(id)?;
    let modifier = dom(ctx.engine.find_modifier(obj_h, mod_name))?;
    let kind = dom(ctx.engine.modifier_kind(modifier))?;
    let (path, kind_of_value) = match (kind, param_name) {
        ("SUBSURF", "levels" | "level" | "param0") => ("levels", 0),
        ("SUBSURF", "render_levels") => ("render_levels", 0),
        ("BEVEL", "width" | "param0") => ("width", 1),
        ("BEVEL", "segments" | "count") => ("segments", 0),
        ("BEVEL", "profile" | "param1") => ("profile", 1),
        ("BEVEL", "angle_limit" | "angle") => ("angle_limit", 1),
        ("SOLIDIFY", "thickness" | "param0") => ("thickness", 1),
        ("SOLIDIFY", "offset" | "param1") => ("offset", 1),
        ("DISPLACE", "strength" | "param0") => ("strength", 1),
        ("DISPLACE", "mid_level" | "midlevel" | "param1") => ("mid_level", 1),
        ("ARRAY", "count") => ("count", 0),
        ("DATA_TRANSFER", "mix_factor" | "param0") => ("mix_factor", 1),
        ("MASK", "threshold" | "param0") => ("threshold", 1),
        ("MASK", "invert" | "flags") => ("invert_vertex_group", 2),
        _ => {
            let existing = dom(ctx.engine.get_json(modifier, param_name))?;
            if existing.is_boolean() {
                (param_name, 2)
            } else if existing.is_i64() || existing.is_u64() {
                (param_name, 0)
            } else if existing.is_number() {
                (param_name, 1)
            } else {
                return Err(invalid(&format!(
                    "modifier '{mod_name}' parameter {param_name} does not hold a number | fix: remove the modifier and add it again with the wanted option"
                )));
            }
        }
    };
    let encoded = match kind_of_value {
        2 => json!(value != 0.0),
        0 => {
            let rounded = value.round();
            if !(0.0..=i32::MAX as f32).contains(&rounded) {
                return Err(invalid(&format!(
                    "modifier '{mod_name}' parameter {param_name} is {value} | fix: pass 0 to {}",
                    i32::MAX
                )));
            }
            json!(rounded as i64)
        }
        _ => json!(f64::from(value)),
    };
    dom(ctx.engine.set_json(modifier, path, encoded))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn remove_modifier(ctx: &mut EngineCtx<'_>, id: u32, mod_name: &str) -> Result {
    let (obj_h, _) = ctx.resolve_mesh_object(id)?;
    let modifier = dom(ctx.engine.find_modifier(obj_h, mod_name))?;
    dom(ctx.engine.remove_modifier(obj_h, modifier))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn clear_modifiers(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let (obj_h, _) = ctx.resolve_mesh_object(id)?;
    let modifiers = dom(ctx.engine.modifiers(obj_h))?;
    for modifier in modifiers.into_iter().rev() {
        dom(ctx.engine.remove_modifier(obj_h, modifier))?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn apply_modifiers(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let (obj_h, mesh_h) = ctx.resolve_mesh_object(id)?;
    let modifiers = dom(ctx.engine.modifiers(obj_h))?;
    if modifiers.is_empty() {
        return Ok(());
    }
    dom(ctx.engine.flush_deferred_eval())?;
    dom(ctx.engine.flush_deferred())?;
    let evaluated = dom(ctx.engine.evaluated_polygon_mesh(obj_h))?
        .ok_or_else(|| invalid("mesh has no evaluated geometry"))?;
    let geometry = geometry_from_mesh_record(&evaluated);
    dom(ctx.engine.mesh_replace_dropping_attrs(mesh_h, &geometry))?;
    for modifier in modifiers.into_iter().rev() {
        dom(ctx.engine.remove_modifier(obj_h, modifier))?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_attribute(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    domain: u32,
    components: u32,
    data: &[f32],
) -> Result {
    if !matches!(components, 1 | 3 | 4) {
        return Err(invalid(&format!(
            "attribute '{name}' has width {components} | fix: pass 1 for a number, 3 for a vector or 4 for a color"
        )));
    }
    if !data.iter().all(|value| value.is_finite()) {
        return Err(invalid(&format!(
            "attribute '{name}' has a value that is not finite | fix: pass finite numbers"
        )));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let expected = match domain {
        0 => geometry.positions.len(),
        1 => geometry.corner_verts.len(),
        2 => geometry.face_offsets.len().saturating_sub(1),
        3 => edge_count(&geometry),
        _ => return Err(invalid("attribute domain")),
    };
    let expected_len = expected
        .checked_mul(components as usize)
        .ok_or_else(|| invalid("attribute overflow"))?;
    if data.len() != expected_len {
        let place = ["vertex", "face corner", "face", "edge"][domain as usize];
        return Err(invalid(&format!(
            "attribute '{name}' got {} numbers but needs {expected_len} | fix: pass {components} per {place}; the mesh has {expected}",
            data.len()
        )));
    }
    let (domain, ty) = match (domain, components) {
        (0, 1) => (MeshAttributeDomain::Point, MeshAttributeType::Float),
        (0, 3) => (MeshAttributeDomain::Point, MeshAttributeType::FloatVector),
        (0, 4) => (MeshAttributeDomain::Point, MeshAttributeType::FloatColor),
        (1, 1) => (MeshAttributeDomain::Corner, MeshAttributeType::Float),
        (1, 3) => (MeshAttributeDomain::Corner, MeshAttributeType::FloatVector),
        (1, 4) => (MeshAttributeDomain::Corner, MeshAttributeType::FloatColor),
        (2, 1) => (MeshAttributeDomain::Face, MeshAttributeType::Float),
        (2, 3) => (MeshAttributeDomain::Face, MeshAttributeType::FloatVector),
        (2, 4) => (MeshAttributeDomain::Face, MeshAttributeType::FloatColor),
        (3, 1) => (MeshAttributeDomain::Edge, MeshAttributeType::Float),
        (3, 3) => (MeshAttributeDomain::Edge, MeshAttributeType::FloatVector),
        (3, 4) => (MeshAttributeDomain::Edge, MeshAttributeType::FloatColor),
        _ => return Err(invalid("attribute domain")),
    };
    dom(ctx.engine.mesh_attribute_set(
        mesh_h,
        name,
        domain,
        ty,
        MeshAttributeValues::Floats(data),
    ))?;
    ctx.mark_edited();
    Ok(())
}

fn shape_key_blocks(engine: &NativeEngine, mesh_h: Handle) -> Result<Vec<Handle>> {
    match dom(engine.ptr(mesh_h, "shape_keys"))? {
        Some(key_h) => dom(engine.collection_items(key_h, "key_blocks")),
        None => Ok(Vec::new()),
    }
}

fn shape_key_block_by_name(
    engine: &NativeEngine,
    mesh_h: Handle,
    key_name: &str,
) -> Result<Handle> {
    let blocks = shape_key_blocks(engine, mesh_h)?;
    for block in blocks {
        let name = dom(engine.value(block))?.string("name").to_owned();
        if name == key_name {
            return Ok(block);
        }
    }
    Err(invalid(&format!("the object has no shape key {key_name:?} | fix: create it first with .shape_key(name, xyz)")))
}

pub(crate) fn add_shape_key(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    xyz: &[[f32; 3]],
) -> Result<u32> {
    if !finite_positions(xyz) {
        return Err(invalid(&format!(
            "shape key '{name}' has a coordinate that is not finite | fix: pass finite xyz positions"
        )));
    }
    let (obj_h, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    if geometry.positions.len() != xyz.len() {
        return Err(invalid(&format!(
            "shape key '{name}' got {} points but the mesh has {} vertices | fix: pass one xyz position per vertex",
            xyz.len(),
            geometry.positions.len()
        )));
    }
    let blocks = shape_key_blocks(ctx.engine, mesh_h)?;
    for &block in &blocks {
        if dom(ctx.engine.value(block))?.string("name") == name {
            return Err(invalid(&format!(
                "shape key '{name}' already exists on this object | fix: use another name"
            )));
        }
    }
    if blocks.is_empty() {
        // The first key of a mesh is what the others are relative to and has no weight.
        dom(ctx.engine.shape_key_add(obj_h, "Basis", false))?;
    }
    let block = dom(ctx.engine.shape_key_add(obj_h, name, false))?;
    let flat: Vec<f32> = xyz.iter().flatten().copied().collect();
    dom(ctx.engine.key_block_set_points_flat(block, &flat))?;
    ctx.mark_edited();
    let blocks = shape_key_blocks(ctx.engine, mesh_h)?;
    let index = blocks
        .len()
        .checked_sub(1)
        .ok_or_else(|| invalid("shape key missing after add"))?;
    u32::try_from(index).map_err(|_| invalid("shape key id overflow"))
}

pub(crate) fn set_shape_key(ctx: &mut EngineCtx<'_>, id: u32, key_id: u32, value: f32) -> Result {
    if !value.is_finite() {
        return Err(invalid(&format!("shape key weight is {value} | fix: pass a finite number, usually 0 to 1")));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let blocks = shape_key_blocks(ctx.engine, mesh_h)?;
    let block = blocks
        .get(key_id as usize)
        .copied()
        .ok_or_else(|| invalid("the shape key no longer exists on this object | fix: use the handle .shape_key(...) returned"))?;
    dom(ctx.engine.set_json(block, "value", json!(f64::from(value))))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_shape_key_name(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    key_name: &str,
    value: f32,
) -> Result {
    if !value.is_finite() {
        return Err(invalid(&format!("shape key weight is {value} | fix: pass a finite number, usually 0 to 1")));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let block = shape_key_block_by_name(ctx.engine, mesh_h, key_name)?;
    dom(ctx.engine.set_json(block, "value", json!(f64::from(value))))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn key_shape_key(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    key_id: u32,
    frame: u32,
    value: f32,
) -> Result {
    if !value.is_finite() {
        return Err(invalid(&format!("shape key weight is {value} | fix: pass a finite number, usually 0 to 1")));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let blocks = shape_key_blocks(ctx.engine, mesh_h)?;
    let block = blocks
        .get(key_id as usize)
        .copied()
        .ok_or_else(|| invalid("the shape key no longer exists on this object | fix: use the handle .shape_key(...) returned"))?;
    let previous = dom(ctx.engine.get_json(block, "value"))?
        .as_f64()
        .ok_or_else(|| invalid("invalid shape key value"))?;
    dom(ctx.engine.set_json(block, "value", json!(f64::from(value))))?;
    dom(ctx
        .engine
        .keyframe_insert(block, "value", -1, Some(f64::from(frame))))?;
    dom(ctx.engine.set_json(block, "value", json!(previous)))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn key_shape_key_name(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    key_name: &str,
    frame: u32,
    value: f32,
) -> Result {
    if !value.is_finite() {
        return Err(invalid(&format!("shape key weight is {value} | fix: pass a finite number, usually 0 to 1")));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let block = shape_key_block_by_name(ctx.engine, mesh_h, key_name)?;
    let previous = dom(ctx.engine.get_json(block, "value"))?
        .as_f64()
        .ok_or_else(|| invalid("invalid shape key value"))?;
    dom(ctx.engine.set_json(block, "value", json!(f64::from(value))))?;
    dom(ctx
        .engine
        .keyframe_insert(block, "value", -1, Some(f64::from(frame))))?;
    dom(ctx.engine.set_json(block, "value", json!(previous)))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_uv(ctx: &mut EngineCtx<'_>, id: u32, uv: &[[f32; 2]]) -> Result {
    if !uv.iter().flatten().all(|value| value.is_finite()) {
        return Err(invalid("a UV number is not finite | fix: pass finite u, v pairs"));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    if geometry.corner_verts.len() != uv.len() {
        return Err(invalid(&format!(
            "got {} UV pairs but the mesh has {} face corners | fix: pass one u, v pair per face corner",
            uv.len(),
            geometry.corner_verts.len()
        )));
    }
    if uv.is_empty() {
        ctx.mark_edited();
        return Ok(());
    }
    let flat: Vec<f32> = uv.iter().flatten().copied().collect();
    dom(ctx
        .engine
        .foreach_set_floats(mesh_h, "uv_layers", "uv", &flat))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_uv_named(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    uv: &[[f32; 2]],
) -> Result {
    if !uv.iter().flatten().all(|value| value.is_finite()) {
        return Err(invalid("a UV number is not finite | fix: pass finite u, v pairs"));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    if geometry.corner_verts.len() != uv.len() {
        return Err(invalid(&format!(
            "got {} UV pairs but the mesh has {} face corners | fix: pass one u, v pair per face corner",
            uv.len(),
            geometry.corner_verts.len()
        )));
    }
    if uv.is_empty() {
        ctx.mark_edited();
        return Ok(());
    }
    let flat: Vec<f32> = uv.iter().flatten().copied().collect();
    dom(ctx.engine.mesh_attribute_set(
        mesh_h,
        name,
        MeshAttributeDomain::Corner,
        MeshAttributeType::Float2,
        MeshAttributeValues::Floats(&flat),
    ))?;
    ctx.mark_edited();
    Ok(())
}

fn unwrap_uv(geometry: &MeshGeometry, method: &str, margin: f32) -> Result<Vec<[f32; 2]>> {
    if !(0.0..0.5).contains(&margin) || !matches!(method, "smart" | "angle" | "box") {
        return Err(invalid(&format!(
            "UV unwrap got method \"{method}\" and margin {margin} | fix: pass \"smart\", \"angle\" or \"box\" and a margin from 0 to below 0.5"
        )));
    }
    let mut projected = Vec::new();
    let mut bounds = BTreeMap::new();
    for (index, window) in geometry.face_offsets.windows(2).enumerate() {
        let start = window[0] as usize;
        let end = window[1] as usize;
        if window[0] < 0 || end > geometry.corner_verts.len() || end <= start {
            return Err(invalid("malformed face topology"));
        }
        let face = &geometry.corner_verts[start..end];
        let point = |corner: usize| -> Result<Vec3> {
            let vertex = *face
                .get(corner)
                .ok_or_else(|| invalid("malformed face topology"))?;
            geometry
                .positions
                .get(vertex as usize)
                .copied()
                .map(Vec3::from)
                .ok_or_else(|| invalid("corner vertex out of range"))
        };
        let p0 = point(0)?;
        let p1 = point(1)?;
        let normal = (1..face.len() - 1)
            .map(|corner| {
                let pk = point(corner)?;
                let next = point(corner + 1)?;
                Ok((pk - p0).cross(next - p0))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .fold(Vec3::ZERO, |sum, value| sum + value)
            .try_normalize()
            .ok_or_else(|| invalid("a face has zero area, so it cannot be unwrapped | fix: call .merge_by_distance(0.0001) first"))?;
        let axis = normal.abs().max_position();
        let sign = normal[axis].signum();
        let (chart, u, v) = if method == "angle" {
            let u = (p1 - p0).normalize();
            (index, u, normal.cross(u))
        } else {
            let (u, v) = [(Vec3::Y, Vec3::Z), (Vec3::X, Vec3::Z), (Vec3::X, Vec3::Y)][axis];
            (
                2 * axis + usize::from(sign < 0.),
                u * sign * if axis == 1 { -1. } else { 1. },
                v,
            )
        };
        for corner in 0..face.len() {
            let p = Vec2::new(u.dot(point(corner)?), v.dot(point(corner)?));
            let (lo, hi) = bounds.entry(chart).or_insert((p, p));
            *lo = lo.min(p);
            *hi = hi.max(p);
            projected.push((chart, p));
        }
    }
    if projected.is_empty() {
        return Ok(Vec::new());
    }
    let n = if method == "box" { 1 } else { bounds.len() };
    let cols = (n as f32).sqrt().ceil() as usize;
    let grid = Vec2::new(cols as f32, n.div_ceil(cols) as f32);
    let mut charts = HashMap::new();
    for (index, (id, (lo, hi))) in bounds.into_iter().enumerate() {
        let index = if method == "box" { 0 } else { index };
        let center =
            (Vec2::new((index % cols) as f32, (index / cols) as f32) + Vec2::splat(0.5)) / grid;
        let scale = (1. - 2. * margin) / ((hi - lo) * grid).max_element();
        charts.insert(id, (center, (lo + hi) * 0.5, scale));
    }
    Ok(projected
        .into_iter()
        .map(|(id, p)| {
            let (center, mid, scale) = charts[&id];
            (center + (p - mid) * scale).to_array()
        })
        .collect())
}

pub(crate) fn uv_unwrap(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    method: &str,
    margin: f32,
) -> Result {
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let uv = unwrap_uv(&geometry, method, margin)?;
    if name.is_empty() {
        set_uv(ctx, id, &uv)
    } else {
        set_uv_named(ctx, id, name, &uv)
    }
}

pub(crate) fn set_vertex_group(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    weights: &[f32],
) -> Result {
    if !weights
        .iter()
        .all(|weight| weight.is_finite() && (0.0..=1.0).contains(weight))
    {
        return Err(invalid(&format!(
            "vertex group '{name}' has a weight outside 0 to 1 | fix: pass weights from 0 to 1"
        )));
    }
    let (obj_h, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    if weights.len() != geometry.positions.len() {
        return Err(invalid(&format!(
            "vertex group '{name}' got {} weights but the mesh has {} vertices | fix: pass one weight per vertex",
            weights.len(),
            geometry.positions.len()
        )));
    }
    dom(ctx.engine.vertex_group_assign(obj_h, name, &[], weights, 0))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_creases(ctx: &mut EngineCtx<'_>, id: u32, values: &[f32]) -> Result {
    if !values
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
    {
        return Err(invalid("a crease value is outside 0 to 1 | fix: pass values from 0 to 1"));
    }
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    if values.len() != edge_count(&geometry) {
        return Err(invalid(&format!(
            "got {} crease values but the mesh has {} edges | fix: pass one value per edge",
            values.len(),
            edge_count(&geometry)
        )));
    }
    if values.is_empty() {
        ctx.mark_edited();
        return Ok(());
    }
    dom(ctx
        .engine
        .foreach_set_floats(mesh_h, "edges", "crease", values))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_sharp_edges(ctx: &mut EngineCtx<'_>, id: u32, edges: &[[u32; 2]]) -> Result {
    let (_, mesh_h) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh_h))?;
    let vertex_count = geometry.positions.len();
    let mut sharp = BTreeSet::new();
    for &[a, b] in edges {
        if a == b || a as usize >= vertex_count || b as usize >= vertex_count {
            return Err(invalid(&format!(
                "sharp edge [{a}, {b}] repeats a vertex or points past the last vertex index {} | fix: use two different zero-based vertex indices",
                vertex_count.saturating_sub(1)
            )));
        }
        sharp.insert((a.min(b), a.max(b)));
    }
    if geometry.edges.is_empty() {
        ctx.mark_edited();
        return Ok(());
    }
    let flags: Vec<i32> = geometry
        .edges
        .iter()
        .map(|&[a, b]| {
            let key = (a.min(b).max(0) as u32, a.max(b).max(0) as u32);
            i32::from(sharp.contains(&key))
        })
        .collect();
    dom(ctx.engine.mesh_attribute_set(
        mesh_h,
        "sharp_edge",
        MeshAttributeDomain::Edge,
        MeshAttributeType::Bool,
        MeshAttributeValues::Ints(&flags),
    ))?;
    ctx.mark_edited();
    Ok(())
}
