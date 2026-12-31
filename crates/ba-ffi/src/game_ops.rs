//! Game-asset back-and-forth primitives: UV layers and packing, mesh
//! attributes and colours, material slots, image save/pack, save/export
//! options, orphan purge, polygon counts and image lookup.

use crate::engine::EngineCtx;
use crate::texture::Pixels;
use crate::{
    BaStatus, Document, Failure, Result, SCENES, boundary, film, invalid, io, path_text, pointer,
    slice, text, with,
};
use ba_data_abi::blend::mesh::{Mesh as BlendMesh, MeshDomain};
use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use ba_core::glb::{EntityNote, EntityNotes, ExportOptions, MaterialNotes, MeshNote};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as JsonValue, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::c_char;
use std::path::{Path, PathBuf};

fn engine_err(error: impl std::fmt::Display) -> Failure {
    (BaStatus::Engine, format!("{error:#}"))
}

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(crate::engine::shim_err)
}

fn document_edit(scene: u64, edit: impl FnOnce(&mut Document) -> Result) -> Result {
    with(&SCENES, scene, |doc| {
        edit(doc)?;
        doc.edited = true;
        Ok(())
    })
}

fn optional_layer_name(name: *const c_char) -> Result<Option<String>> {
    let value = unsafe { crate::engine::optional_cstr(name) }?;
    Ok(value.map(str::to_owned).filter(|text| !text.is_empty()))
}

fn parse_opts_json(opts: *const c_char, what: &str) -> Result<JsonValue> {
    let Some(raw) = (unsafe { crate::engine::optional_cstr(opts) })? else {
        return Ok(json!({}));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(json!({}));
    }
    let value: JsonValue = serde_json::from_str(trimmed)
        .map_err(|error| invalid(&format!("invalid {what} JSON: {error}")))?;
    if !value.is_object() {
        return Err(invalid(&format!("{what} JSON must be an object")));
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// Mesh UV helpers
// ---------------------------------------------------------------------------

struct FaceInfo {
    start: usize,
    end: usize,
    normal: Vec3,
    area: f32,
}

fn point_at(positions: &[[f32; 3]], corner_verts: &[i32], corner: usize) -> Result<Vec3> {
    let vertex = *corner_verts
        .get(corner)
        .ok_or_else(|| invalid("corner vertex out of range"))?;
    let index = usize::try_from(vertex).map_err(|_| invalid("corner vertex out of range"))?;
    let point = positions
        .get(index)
        .ok_or_else(|| invalid("corner vertex out of range"))?;
    Ok(Vec3::from(*point))
}

fn build_faces(
    positions: &[[f32; 3]],
    face_offsets: &[i32],
    corner_verts: &[i32],
) -> Result<Vec<FaceInfo>> {
    if positions.iter().flatten().any(|value| !value.is_finite()) {
        return Err(invalid("non-finite vertex position"));
    }
    let mut faces = Vec::new();
    for window in face_offsets.windows(2) {
        if window[0] < 0 || window[1] < window[0] {
            return Err(invalid("malformed face topology"));
        }
        let start = usize::try_from(window[0]).map_err(|_| invalid("malformed face topology"))?;
        let end = usize::try_from(window[1]).map_err(|_| invalid("malformed face topology"))?;
        if end > corner_verts.len() || end < start + 3 {
            return Err(invalid("malformed face topology"));
        }
        let p0 = point_at(positions, corner_verts, start)?;
        let mut sum = Vec3::ZERO;
        for k in 1..(end - start - 1) {
            let p1 = point_at(positions, corner_verts, start + k)?;
            let p2 = point_at(positions, corner_verts, start + k + 1)?;
            sum += (p1 - p0).cross(p2 - p0);
        }
        let area = sum.length() * 0.5;
        let normal = sum.try_normalize().unwrap_or(Vec3::Z);
        faces.push(FaceInfo {
            start,
            end,
            normal,
            area,
        });
    }
    Ok(faces)
}

fn fallback_face_coords(
    positions: &[[f32; 3]],
    corner_verts: &[i32],
    start: usize,
    end: usize,
) -> Result<Vec<Vec2>> {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for corner in start..end {
        let point = point_at(positions, corner_verts, corner)?;
        lo = lo.min(point);
        hi = hi.max(point);
    }
    let diagonal = (hi - lo).length();
    let radius = if diagonal.is_finite() && diagonal > 0.0 {
        diagonal * 0.5
    } else {
        1.0
    };
    let count = end - start;
    let mut coords = Vec::with_capacity(count);
    for index in 0..count {
        let angle = std::f32::consts::TAU * index as f32 / count as f32;
        coords.push(Vec2::new(radius * angle.cos(), radius * angle.sin()));
    }
    Ok(coords)
}

fn tangent_basis(normal: Vec3) -> (Vec3, Vec3) {
    let normal = normal.try_normalize().unwrap_or(Vec3::Z);
    let helper = if normal.x.abs() <= normal.y.abs() && normal.x.abs() <= normal.z.abs() {
        Vec3::X
    } else if normal.y.abs() <= normal.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let tangent = helper.cross(normal).normalize_or_zero();
    let bitangent = normal.cross(tangent).normalize_or_zero();
    if tangent.length_squared() > 0.5 && bitangent.length_squared() > 0.5 {
        (tangent, bitangent)
    } else {
        (Vec3::X, Vec3::Y)
    }
}

/// Deterministic shelf packer. Returns final UV-space lower-left corners and
/// the uniform scale applied to the world-unit chart dimensions. Every chart
/// keeps at least `margin` distance from the atlas edges and other charts.
fn pack_rects(sizes: &[(f32, f32)], margin: f32) -> Result<(Vec<(f64, f64)>, f64)> {
    if sizes.is_empty() {
        return Ok((Vec::new(), 1.0));
    }
    if !margin.is_finite() || !(0.0..0.5).contains(&margin) {
        return Err(invalid("UV margin must be finite in [0, 0.5)"));
    }
    let margin = f64::from(margin);
    let side = 1.0 - 2.0 * margin;
    let mut dims = Vec::with_capacity(sizes.len());
    let mut max_dim = 0.0f64;
    for &(width, height) in sizes {
        if !width.is_finite() || !height.is_finite() || width < 0.0 || height < 0.0 {
            return Err(invalid("invalid UV chart dimensions"));
        }
        let width = f64::from(width);
        let height = f64::from(height);
        max_dim = max_dim.max(width).max(height);
        dims.push((width, height));
    }
    let tiny_extent = if max_dim > 0.0 { max_dim * 1e-9 } else { 1.0 };
    let dims: Vec<(f64, f64)> = dims
        .into_iter()
        .map(|(width, height)| {
            (
                if width > 0.0 { width } else { tiny_extent },
                if height > 0.0 { height } else { tiny_extent },
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..dims.len()).collect();
    order.sort_by(|&a, &b| {
        dims[b]
            .1
            .total_cmp(&dims[a].1)
            .then_with(|| dims[b].0.total_cmp(&dims[a].0))
            .then_with(|| a.cmp(&b))
    });
    let pack = |scale: f64| -> Option<Vec<(f64, f64)>> {
        let mut placements = vec![(0.0, 0.0); dims.len()];
        let mut shelves: Vec<(f64, f64, f64)> = Vec::new();
        for &index in &order {
            let width = dims[index].0 * scale;
            let height = dims[index].1 * scale;
            if width > side || height > side {
                return None;
            }
            let mut placed = false;
            for shelf in shelves.iter_mut() {
                let (shelf_y, shelf_height, next_x) = *shelf;
                if height <= shelf_height && next_x + width <= side {
                    placements[index] = (next_x, shelf_y);
                    shelf.2 = next_x + width + margin;
                    placed = true;
                    break;
                }
            }
            if !placed {
                let y = shelves
                    .last()
                    .map_or(0.0, |shelf| shelf.0 + shelf.1 + margin);
                if y + height > side {
                    return None;
                }
                placements[index] = (0.0, y);
                shelves.push((y, height, width + margin));
            }
        }
        Some(placements)
    };
    let max_extent = dims
        .iter()
        .map(|(width, height)| width.max(*height))
        .fold(0.0, f64::max);
    let mut high = side / max_extent;
    let mut best = pack(0.0)
        .ok_or_else(|| invalid("UV margin is too large to pack charts without overlap"))?;
    let mut low = 0.0f64;
    for _ in 0..80 {
        let mid = (low + high) * 0.5;
        if let Some(placements) = pack(mid) {
            low = mid;
            best = placements;
        } else {
            high = mid;
        }
    }
    Ok((
        best.into_iter()
            .map(|(x, y)| (margin + x, margin + y))
            .collect(),
        low,
    ))
}

fn smart_project_uv(
    positions: &[[f32; 3]],
    face_offsets: &[i32],
    corner_verts: &[i32],
    angle_deg: f32,
    margin: f32,
) -> Result<Vec<[f32; 2]>> {
    let faces = build_faces(positions, face_offsets, corner_verts)?;
    let corner_count = corner_verts.len();
    if faces.is_empty() {
        return Ok(vec![[0.0, 0.0]; corner_count]);
    }
    let mut edge_faces: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (index, face) in faces.iter().enumerate() {
        let len = face.end - face.start;
        for k in 0..len {
            let a = corner_verts[face.start + k];
            let b = corner_verts[face.start + (k + 1) % len];
            if a == b {
                continue;
            }
            edge_faces
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(index);
        }
    }
    let cos_threshold = angle_deg.to_radians().cos().clamp(-1.0, 1.0);
    let mut order: Vec<usize> = (0..faces.len()).collect();
    order.sort_by(|&a, &b| {
        faces[b]
            .area
            .total_cmp(&faces[a].area)
            .then_with(|| a.cmp(&b))
    });
    let mut island_of = vec![usize::MAX; faces.len()];
    let mut islands: Vec<Vec<usize>> = Vec::new();
    for &seed in &order {
        if island_of[seed] != usize::MAX {
            continue;
        }
        let island_id = islands.len();
        let seed_weight = if faces[seed].area > 0.0 {
            faces[seed].area
        } else {
            1.0
        };
        let mut normal_sum = faces[seed].normal * seed_weight;
        let mut members = vec![seed];
        island_of[seed] = island_id;
        let mut stack = vec![seed];
        while let Some(current) = stack.pop() {
            let average = normal_sum.try_normalize().unwrap_or(faces[seed].normal);
            let face = &faces[current];
            if face.area <= 1e-20 {
                continue;
            }
            let len = face.end - face.start;
            for k in 0..len {
                let a = corner_verts[face.start + k];
                let b = corner_verts[face.start + (k + 1) % len];
                if a == b {
                    continue;
                }
                let Some(neighbors) = edge_faces.get(&(a.min(b), a.max(b))) else {
                    continue;
                };
                for &neighbor in neighbors {
                    if island_of[neighbor] != usize::MAX {
                        continue;
                    }
                    let candidate = &faces[neighbor];
                    if candidate.area > 1e-20
                        && candidate.normal.dot(average) >= cos_threshold - 1e-6
                    {
                        island_of[neighbor] = island_id;
                        members.push(neighbor);
                        stack.push(neighbor);
                        normal_sum += candidate.normal * candidate.area;
                    }
                }
            }
        }
        islands.push(members);
    }
    let mut local = vec![Vec2::ZERO; corner_count];
    let mut island_corners: Vec<Vec<usize>> = Vec::with_capacity(islands.len());
    let mut island_origin: Vec<Vec2> = Vec::with_capacity(islands.len());
    let mut sizes: Vec<(f32, f32)> = Vec::with_capacity(islands.len());
    for members in &islands {
        let mut normal_sum = Vec3::ZERO;
        for &face_index in members {
            let face = &faces[face_index];
            let weight = if face.area > 0.0 { face.area } else { 1.0 };
            normal_sum += face.normal * weight;
        }
        let normal = normal_sum
            .try_normalize()
            .unwrap_or_else(|| faces[members[0]].normal);
        let (tangent, bitangent) = tangent_basis(normal);
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = Vec2::splat(f32::NEG_INFINITY);
        let mut corners = Vec::new();
        for &face_index in members {
            let face = &faces[face_index];
            if face.area <= 1e-12 {
                let fallback = fallback_face_coords(positions, corner_verts, face.start, face.end)?;
                for (offset, corner) in (face.start..face.end).enumerate() {
                    let projected = fallback[offset];
                    if !projected.is_finite() {
                        return Err(invalid("non-finite UV projection"));
                    }
                    local[corner] = projected;
                    lo = lo.min(projected);
                    hi = hi.max(projected);
                    corners.push(corner);
                }
                continue;
            }
            for (corner, slot) in local.iter_mut().enumerate().take(face.end).skip(face.start) {
                let point = point_at(positions, corner_verts, corner)?;
                let projected = Vec2::new(tangent.dot(point), bitangent.dot(point));
                if !projected.is_finite() {
                    return Err(invalid("non-finite UV projection"));
                }
                *slot = projected;
                lo = lo.min(projected);
                hi = hi.max(projected);
                corners.push(corner);
            }
        }
        sizes.push(((hi.x - lo.x).max(0.0), (hi.y - lo.y).max(0.0)));
        island_origin.push(lo);
        island_corners.push(corners);
    }
    let (placements, scale) = pack_rects(&sizes, margin)?;
    let mut uv = vec![[0.0f32; 2]; corner_count];
    for (index, &(px, py)) in placements.iter().enumerate() {
        let origin = island_origin[index];
        for &corner in &island_corners[index] {
            let offset = local[corner] - origin;
            let u = px + f64::from(offset.x) * scale;
            let v = py + f64::from(offset.y) * scale;
            if !u.is_finite() || !v.is_finite() {
                return Err(invalid("non-finite UV coordinate"));
            }
            uv[corner] = [u as f32, v as f32];
        }
    }
    Ok(uv)
}

fn lightmap_pack_uv(
    positions: &[[f32; 3]],
    face_offsets: &[i32],
    corner_verts: &[i32],
    margin: f32,
) -> Result<Vec<[f32; 2]>> {
    let faces = build_faces(positions, face_offsets, corner_verts)?;
    let corner_count = corner_verts.len();
    if faces.is_empty() {
        return Ok(vec![[0.0, 0.0]; corner_count]);
    }
    let mut local = vec![Vec2::ZERO; corner_count];
    let mut corner_lists: Vec<Vec<usize>> = Vec::with_capacity(faces.len());
    let mut origins: Vec<Vec2> = Vec::with_capacity(faces.len());
    let mut sizes: Vec<(f32, f32)> = Vec::with_capacity(faces.len());
    for face in &faces {
        let (tangent, bitangent) = tangent_basis(face.normal);
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = Vec2::splat(f32::NEG_INFINITY);
        let mut corners = Vec::new();
        let fallback = if face.area <= 1e-12 {
            Some(fallback_face_coords(
                positions,
                corner_verts,
                face.start,
                face.end,
            )?)
        } else {
            None
        };
        for (offset, corner) in (face.start..face.end).enumerate() {
            let projected = match &fallback {
                Some(coords) => coords[offset],
                None => {
                    let point = point_at(positions, corner_verts, corner)?;
                    Vec2::new(tangent.dot(point), bitangent.dot(point))
                }
            };
            if !projected.is_finite() {
                return Err(invalid("non-finite UV projection"));
            }
            local[corner] = projected;
            lo = lo.min(projected);
            hi = hi.max(projected);
            corners.push(corner);
        }
        let width = hi.x - lo.x;
        let height = hi.y - lo.y;
        if height > width {
            let new_lo = Vec2::new(-hi.y, lo.x);
            let new_hi = Vec2::new(-lo.y, hi.x);
            for &corner in &corners {
                let projected = local[corner];
                local[corner] = Vec2::new(-projected.y, projected.x);
            }
            origins.push(new_lo);
            sizes.push((
                (new_hi.x - new_lo.x).max(0.0),
                (new_hi.y - new_lo.y).max(0.0),
            ));
        } else {
            origins.push(lo);
            sizes.push((width.max(0.0), height.max(0.0)));
        }
        corner_lists.push(corners);
    }
    let (placements, scale) = pack_rects(&sizes, margin)?;
    let mut uv = vec![[0.0f32; 2]; corner_count];
    for (index, &(px, py)) in placements.iter().enumerate() {
        let origin = origins[index];
        for &corner in &corner_lists[index] {
            let offset = local[corner] - origin;
            let u = px + f64::from(offset.x) * scale;
            let v = py + f64::from(offset.y) * scale;
            if !u.is_finite() || !v.is_finite() {
                return Err(invalid("non-finite UV coordinate"));
            }
            uv[corner] = [u as f32, v as f32];
        }
    }
    Ok(uv)
}

fn engine_uv_names(ctx: &EngineCtx<'_>, mesh: Handle) -> Result<Vec<String>> {
    let attributes = dom(ctx.engine.mesh_attributes(mesh))?;
    Ok(attributes
        .into_iter()
        .filter(|attribute| {
            attribute.domain == "CORNER"
                && attribute.data_type == "FLOAT2"
                && !attribute.name.starts_with('.')
        })
        .map(|attribute| attribute.name)
        .collect())
}

fn engine_has_uv_layer(ctx: &EngineCtx<'_>, mesh: Handle, name: &str) -> Result<bool> {
    let attributes = dom(ctx.engine.mesh_attributes(mesh))?;
    Ok(attributes.iter().any(|attribute| {
        attribute.name == name && attribute.domain == "CORNER" && attribute.data_type == "FLOAT2"
    }))
}

fn engine_active_uv(ctx: &EngineCtx<'_>, mesh: Handle) -> Result<Option<String>> {
    let value = dom(ctx.engine.value(mesh))?;
    let active = value.string("active_uv_map_attribute").to_owned();
    if !active.is_empty() {
        return Ok(Some(active));
    }
    let default = value.string("default_uv_map_attribute").to_owned();
    if !default.is_empty() {
        return Ok(Some(default));
    }
    let attributes = dom(ctx.engine.mesh_attributes(mesh))?;
    Ok(attributes
        .into_iter()
        .find(|attribute| attribute.domain == "CORNER" && attribute.data_type == "FLOAT2")
        .map(|attribute| attribute.name))
}

fn document_uv_layers(doc: &Document, id: u32) -> Result<Vec<String>> {
    let mesh = doc
        .scene
        .meshes
        .get(id as usize)
        .ok_or_else(|| invalid("unknown mesh id"))?;
    let mut names = Vec::new();
    if !mesh.geometry.uvs.is_empty() {
        names.push("UVMap".to_owned());
    }
    for (mesh_id, key) in doc.film.objects.attrs.keys() {
        if *mesh_id != id {
            continue;
        }
        let Some(name) = key.strip_prefix(".cycles.uv.") else {
            continue;
        };
        if name.is_empty() || names.iter().any(|existing| existing == name) {
            continue;
        }
        names.push(name.to_owned());
    }
    Ok(names)
}

fn document_active_uv(doc: &Document, id: u32) -> Result<Option<String>> {
    let layers = document_uv_layers(doc, id)?;
    for kind in ["active", "default"] {
        if let Some(name) = document_stored_uv(doc, kind, id)
            && layers.iter().any(|layer| layer == &name)
        {
            return Ok(Some(name));
        }
    }
    let mesh = doc
        .scene
        .meshes
        .get(id as usize)
        .ok_or_else(|| invalid("unknown mesh id"))?;
    if !mesh.geometry.uvs.is_empty() {
        return Ok(Some("UVMap".to_owned()));
    }
    Ok(layers.into_iter().next())
}

fn document_triangle_corners(doc: &Document, id: u32) -> Result<usize> {
    let geometry = &document_mesh(doc, id)?.geometry;
    let mut total = 0usize;
    for window in geometry.face_offsets.windows(2) {
        if window[0] < 0 || window[1] < window[0] {
            return Err(invalid("malformed face topology"));
        }
        let count = usize::try_from(window[1] - window[0])
            .map_err(|_| invalid("malformed face topology"))?;
        total = total
            .checked_add(count.saturating_sub(2).saturating_mul(3))
            .ok_or_else(|| invalid("too many corners"))?;
    }
    Ok(total)
}

fn document_geometry_domain_count(
    doc: &Document,
    id: u32,
    domain: MeshAttributeDomain,
) -> Result<usize> {
    let geometry = &document_mesh(doc, id)?.geometry;
    Ok(match domain {
        MeshAttributeDomain::Point => geometry.positions.len(),
        MeshAttributeDomain::Corner => geometry.corner_verts.len(),
        MeshAttributeDomain::Face => geometry.face_offsets.len().saturating_sub(1),
        MeshAttributeDomain::Edge => {
            if !geometry.edges.is_empty() {
                geometry.edges.len()
            } else {
                let mut seen = BTreeSet::new();
                for window in geometry.face_offsets.windows(2) {
                    if window[0] < 0 || window[1] < window[0] {
                        continue;
                    }
                    let start = window[0] as usize;
                    let end = window[1] as usize;
                    if end > geometry.corner_verts.len() || end <= start {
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
                seen.len()
            }
        }
    })
}

fn document_attribute_names(doc: &Document, id: u32) -> Result<Vec<String>> {
    let mut names = document_uv_layers(doc, id)?;
    for attribute in load_document_attributes(doc, id)? {
        if !names.iter().any(|name| name == &attribute.name) {
            names.push(attribute.name);
        }
    }
    for (mesh_id, key) in doc.film.objects.attrs.keys() {
        if *mesh_id != id || key.starts_with('.') || names.iter().any(|name| name == key) {
            continue;
        }
        names.push(key.clone());
    }
    Ok(names)
}

fn document_color_to_linear(byte: u8) -> f32 {
    let value = f32::from(byte) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn mirror_document_color_attribute(
    doc: &mut Document,
    id: u32,
    name: &str,
    domain: u32,
    rgba: &[[f32; 4]],
) -> Result {
    let (is_corner, values) = {
        let geometry = &document_mesh(doc, id)?.geometry;
        match domain {
            0 => (false, rgba.to_vec()),
            1 => {
                let mut values = Vec::new();
                for window in geometry.face_offsets.windows(2) {
                    let start = window[0] as usize;
                    let end = window[1] as usize;
                    for corner in start + 1..end.saturating_sub(1) {
                        for index in [start, corner, corner + 1] {
                            values.push(
                                *rgba
                                    .get(index)
                                    .ok_or_else(|| invalid("corner color out of range"))?,
                            );
                        }
                    }
                }
                (true, values)
            }
            2 => {
                let mut values = Vec::new();
                for (face, window) in geometry.face_offsets.windows(2).enumerate() {
                    let start = window[0] as usize;
                    let end = window[1] as usize;
                    let color = *rgba
                        .get(face)
                        .ok_or_else(|| invalid("face color out of range"))?;
                    for _ in start + 1..end.saturating_sub(1) {
                        values.extend([color, color, color]);
                    }
                }
                (true, values)
            }
            3 => {
                let mut edges = Vec::new();
                if !geometry.edges.is_empty() {
                    for &[a, b] in &geometry.edges {
                        let a =
                            u32::try_from(a).map_err(|_| invalid("edge vertex out of range"))?;
                        let b =
                            u32::try_from(b).map_err(|_| invalid("edge vertex out of range"))?;
                        edges.push([a.min(b), a.max(b)]);
                    }
                } else {
                    let mut seen = BTreeSet::new();
                    for window in geometry.face_offsets.windows(2) {
                        if window[0] < 0 || window[1] < window[0] {
                            continue;
                        }
                        let start = window[0] as usize;
                        let end = window[1] as usize;
                        if end > geometry.corner_verts.len() || end <= start {
                            continue;
                        }
                        let corners = &geometry.corner_verts[start..end];
                        for (index, &a) in corners.iter().enumerate() {
                            let b = corners[(index + 1) % corners.len()];
                            if a == b {
                                continue;
                            }
                            let a = u32::try_from(a)
                                .map_err(|_| invalid("edge vertex out of range"))?;
                            let b = u32::try_from(b)
                                .map_err(|_| invalid("edge vertex out of range"))?;
                            let key = [a.min(b), a.max(b)];
                            if seen.insert(key) {
                                edges.push(key);
                            }
                        }
                    }
                }
                let mut sums = vec![[0.0f32; 4]; geometry.positions.len()];
                let mut counts = vec![0u32; geometry.positions.len()];
                for (edge_index, &[a, b]) in edges.iter().enumerate() {
                    let color = *rgba
                        .get(edge_index)
                        .ok_or_else(|| invalid("edge color out of range"))?;
                    for vertex in [a as usize, b as usize] {
                        if vertex < sums.len() {
                            for channel in 0..4 {
                                sums[vertex][channel] += color[channel];
                            }
                            counts[vertex] += 1;
                        }
                    }
                }
                let mut values = Vec::with_capacity(sums.len());
                for (sum, count) in sums.into_iter().zip(counts) {
                    if count > 0 {
                        let inverse = 1.0 / count as f32;
                        values.push([
                            sum[0] * inverse,
                            sum[1] * inverse,
                            sum[2] * inverse,
                            sum[3] * inverse,
                        ]);
                    } else {
                        values.push([0.0, 0.0, 0.0, 1.0]);
                    }
                }
                (false, values)
            }
            _ => {
                return Err(invalid(
                    "attribute domain must be 0 point, 1 corner, 2 face or 3 edge",
                ));
            }
        }
    };
    doc.film
        .objects
        .attrs
        .insert((id, name.to_owned()), (is_corner, values));
    Ok(())
}

fn document_mesh(doc: &Document, id: u32) -> Result<&ba_data_abi::blend::writer::MeshObject> {
    doc.scene
        .meshes
        .get(id as usize)
        .ok_or_else(|| invalid("unknown mesh id"))
}

fn document_uv_state_key(kind: &str, id: u32) -> (String, String) {
    (String::from("game_ops.uv"), format!("{kind}.{id}"))
}

fn document_stored_uv(doc: &Document, kind: &str, id: u32) -> Option<String> {
    doc.ext_states
        .get(&document_uv_state_key(kind, id))
        .and_then(|bytes| String::from_utf8(bytes.clone()).ok())
        .filter(|name| !name.is_empty())
}

fn set_document_stored_uv(doc: &mut Document, kind: &str, id: u32, name: &str) {
    doc.ext_states
        .insert(document_uv_state_key(kind, id), name.as_bytes().to_vec());
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DocumentAttribute {
    name: String,
    domain: u32,
    kind: u32,
    #[serde(default)]
    floats: Vec<f32>,
    #[serde(default)]
    ints: Vec<i32>,
    #[serde(default)]
    bytes: Vec<u8>,
}

fn document_attribute_key(id: u32) -> (String, String) {
    (
        String::from("game_ops.mesh_attributes"),
        format!("mesh.{id}"),
    )
}

fn load_document_attributes(doc: &Document, id: u32) -> Result<Vec<DocumentAttribute>> {
    let Some(bytes) = doc.ext_states.get(&document_attribute_key(id)) else {
        return Ok(Vec::new());
    };
    let attributes: Vec<DocumentAttribute> = serde_json::from_slice(bytes)
        .map_err(|error| invalid(&format!("corrupt document mesh attributes: {error}")))?;
    for attribute in &attributes {
        let valid = attribute.domain <= 3
            && match attribute.kind {
                0 => attribute.ints.is_empty() && attribute.bytes.is_empty(),
                1 | 2 => attribute.floats.is_empty() && attribute.bytes.is_empty(),
                3..=5 => attribute.ints.is_empty() && attribute.bytes.is_empty(),
                6 => attribute.floats.is_empty() && attribute.ints.is_empty(),
                _ => false,
            };
        if !valid {
            return Err(invalid("corrupt document mesh attribute definition"));
        }
    }
    Ok(attributes)
}

fn save_document_attributes(
    doc: &mut Document,
    id: u32,
    attributes: &[DocumentAttribute],
) -> Result {
    let bytes = serde_json::to_vec(attributes)
        .map_err(|error| invalid(&format!("cannot encode document mesh attributes: {error}")))?;
    doc.ext_states.insert(document_attribute_key(id), bytes);
    Ok(())
}

fn write_document_uv(doc: &mut Document, id: u32, name: &str, uv: Vec<[f32; 2]>) -> Result {
    if !uv.iter().flatten().all(|value| value.is_finite()) {
        return Err(invalid("expected one finite UV per corner"));
    }
    let corners = document_mesh(doc, id)?.geometry.corner_verts.len();
    if corners != uv.len() {
        return Err(invalid("expected one UV per corner"));
    }
    if name == "UVMap" {
        film::mesh(doc, id)?.geometry.uvs = uv;
    } else {
        let values = {
            let geometry = &document_mesh(doc, id)?.geometry;
            let mut values = Vec::new();
            for window in geometry.face_offsets.windows(2) {
                let start = window[0] as usize;
                let end = window[1] as usize;
                for corner in start + 1..end.saturating_sub(1) {
                    for index in [start, corner, corner + 1] {
                        values.push([uv[index][0], uv[index][1], 0.0f32, 1.0f32]);
                    }
                }
            }
            values
        };
        doc.film
            .objects
            .attrs
            .insert((id, format!(".cycles.uv.{name}")), (true, values));
    }
    Ok(())
}

fn document_project_uv(
    scene: u64,
    id: u32,
    layer: String,
    angle_deg: Option<f32>,
    margin: f32,
) -> Result {
    document_edit(scene, |doc| {
        let uv = {
            let geometry = &document_mesh(doc, id)?.geometry;
            if let Some(angle) = angle_deg {
                smart_project_uv(
                    &geometry.positions,
                    &geometry.face_offsets,
                    &geometry.corner_verts,
                    angle,
                    margin,
                )?
            } else {
                lightmap_pack_uv(
                    &geometry.positions,
                    &geometry.face_offsets,
                    &geometry.corner_verts,
                    margin,
                )?
            }
        };
        write_document_uv(doc, id, &layer, uv)
    })
}

fn engine_project_uv(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    layer: String,
    angle_deg: Option<f32>,
    margin: f32,
) -> Result {
    let (_, mesh) = ctx.resolve_mesh_object(id)?;
    let geometry = dom(ctx.engine.mesh_geometry(mesh))?;
    let uv = if let Some(angle) = angle_deg {
        smart_project_uv(
            &geometry.positions,
            &geometry.face_offsets,
            &geometry.corner_verts,
            angle,
            margin,
        )?
    } else {
        lightmap_pack_uv(
            &geometry.positions,
            &geometry.face_offsets,
            &geometry.corner_verts,
            margin,
        )?
    };
    let flat: Vec<f32> = uv.iter().flatten().copied().collect();
    dom(ctx.engine.mesh_attribute_set(
        mesh,
        &layer,
        MeshAttributeDomain::Corner,
        MeshAttributeType::Float2,
        MeshAttributeValues::Floats(&flat),
    ))?;
    ctx.mark_edited();
    Ok(())
}

/// # Safety
/// name may be null or a readable UTF-8 C string; out/out_len follow baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_layers(
    scene: u64,
    id: u32,
    out: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let names = if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                engine_uv_names(ctx, mesh)
            })?
        } else {
            with(&SCENES, scene, |doc| document_uv_layers(doc, id))?
        };
        unsafe { crate::engine::write_nul_list_buf(&names, out.cast(), cap, out_len) }
    })
}

/// # Safety
/// name is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_add(scene: u64, id: u32, name: *const c_char) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let attributes = dom(ctx.engine.mesh_attributes(mesh))?;
                if attributes.iter().any(|attribute| attribute.name == name) {
                    return Err(invalid(&format!("UV layer '{name}' already exists")));
                }
                let geometry = dom(ctx.engine.mesh_geometry(mesh))?;
                let count = geometry
                    .corner_verts
                    .len()
                    .checked_mul(2)
                    .ok_or_else(|| invalid("UV layer size overflow"))?;
                let zeros = vec![0.0f32; count];
                dom(ctx.engine.mesh_attribute_set(
                    mesh,
                    &name,
                    MeshAttributeDomain::Corner,
                    MeshAttributeType::Float2,
                    MeshAttributeValues::Floats(&zeros),
                ))?;
                ctx.mark_edited();
                Ok(())
            })
        } else {
            document_edit(scene, |doc| {
                if document_uv_layers(doc, id)?
                    .iter()
                    .any(|layer| layer == &name)
                {
                    return Err(invalid(&format!("UV layer '{name}' already exists")));
                }
                let corners = document_mesh(doc, id)?.geometry.corner_verts.len();
                if name == "UVMap" {
                    film::mesh(doc, id)?.geometry.uvs = vec![[0.0f32, 0.0f32]; corners];
                } else {
                    let triangle_corners = document_triangle_corners(doc, id)?;
                    doc.film.objects.attrs.insert(
                        (id, format!(".cycles.uv.{name}")),
                        (
                            true,
                            vec![[0.0f32, 0.0f32, 0.0f32, 1.0f32]; triangle_corners],
                        ),
                    );
                }
                Ok(())
            })
        }
    })
}

/// # Safety
/// name is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_remove(scene: u64, id: u32, name: *const c_char) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                if !engine_has_uv_layer(ctx, mesh, &name)? {
                    return Err(invalid(&format!("UV layer '{name}' not found")));
                }
                let value = dom(ctx.engine.value(mesh))?;
                let active = value.string("active_uv_map_attribute").to_owned();
                let default = value.string("default_uv_map_attribute").to_owned();
                if name == active || name == default {
                    return Err(invalid("cannot remove the active or base UV layer"));
                }
                dom(ctx.engine.mesh_attribute_remove(mesh, &name))?;
                ctx.mark_edited();
                Ok(())
            })
        } else {
            document_edit(scene, |doc| {
                if !document_uv_layers(doc, id)?
                    .iter()
                    .any(|layer| layer == &name)
                {
                    return Err(invalid(&format!("UV layer '{name}' not found")));
                }
                if name == "UVMap" {
                    return Err(invalid("cannot remove the active or base UV layer"));
                }
                let active = document_stored_uv(doc, "active", id);
                let default = document_stored_uv(doc, "default", id);
                if active.as_deref() == Some(name.as_str())
                    || default.as_deref() == Some(name.as_str())
                {
                    return Err(invalid("cannot remove the active or base UV layer"));
                }
                if doc
                    .film
                    .objects
                    .attrs
                    .remove(&(id, format!(".cycles.uv.{name}")))
                    .is_none()
                {
                    return Err(invalid(&format!("UV layer '{name}' not found")));
                }
                Ok(())
            })
        }
    })
}

/// # Safety
/// name is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_set_active(
    scene: u64,
    id: u32,
    name: *const c_char,
    set_render: u32,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                if !engine_has_uv_layer(ctx, mesh, &name)? {
                    return Err(invalid(&format!("UV layer '{name}' not found")));
                }
                dom(ctx
                    .engine
                    .set_json(mesh, "active_uv_map_attribute", json!(name.as_str())))?;
                if set_render != 0 {
                    dom(ctx.engine.set_json(
                        mesh,
                        "default_uv_map_attribute",
                        json!(name.as_str()),
                    ))?;
                }
                ctx.mark_edited();
                Ok(())
            })
        } else {
            document_edit(scene, |doc| {
                if !document_uv_layers(doc, id)?
                    .iter()
                    .any(|layer| layer == &name)
                {
                    return Err(invalid(&format!("UV layer '{name}' not found")));
                }
                set_document_stored_uv(doc, "active", id, &name);
                if set_render != 0 {
                    set_document_stored_uv(doc, "default", id, &name);
                }
                Ok(())
            })
        }
    })
}

/// # Safety
/// name may be null or empty; strings follow baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_smart_project(
    scene: u64,
    id: u32,
    name: *const c_char,
    angle_deg: f32,
    island_margin: f32,
) -> BaStatus {
    boundary(|| {
        if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg > 180.0 {
            return Err(invalid("smart project angle must be finite in (0, 180]"));
        }
        if !island_margin.is_finite() || !(0.0..0.5).contains(&island_margin) {
            return Err(invalid("island margin must be finite in [0, 0.5)"));
        }
        let requested = optional_layer_name(name)?;
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let layer = match requested {
                    Some(name) => name,
                    None => engine_active_uv(ctx, mesh)?.unwrap_or_else(|| "UVMap".to_owned()),
                };
                engine_project_uv(ctx, id, layer, Some(angle_deg), island_margin)
            })
        } else {
            let layer = with(&SCENES, scene, |doc| {
                Ok(match requested {
                    Some(name) => name,
                    None => document_active_uv(doc, id)?.unwrap_or_else(|| "UVMap".to_owned()),
                })
            })?;
            document_project_uv(scene, id, layer, Some(angle_deg), island_margin)
        }
    })
}

/// # Safety
/// name may be null or empty; strings follow baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_lightmap_pack(
    scene: u64,
    id: u32,
    name: *const c_char,
    margin: f32,
) -> BaStatus {
    boundary(|| {
        if !margin.is_finite() || !(0.0..0.5).contains(&margin) {
            return Err(invalid("lightmap margin must be finite in [0, 0.5)"));
        }
        let requested = optional_layer_name(name)?;
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let layer = match requested {
                    Some(name) => name,
                    None => engine_active_uv(ctx, mesh)?.unwrap_or_else(|| "Lightmap".to_owned()),
                };
                engine_project_uv(ctx, id, layer, None, margin)
            })
        } else {
            let layer = with(&SCENES, scene, |doc| {
                Ok(match requested {
                    Some(name) => name,
                    None => document_active_uv(doc, id)?.unwrap_or_else(|| "Lightmap".to_owned()),
                })
            })?;
            document_project_uv(scene, id, layer, None, margin)
        }
    })
}

// ---------------------------------------------------------------------------
// Mesh attributes
// ---------------------------------------------------------------------------

fn geometry_edge_count(geometry: &MeshGeometry) -> usize {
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
        let corners = &geometry.corner_verts[start..end];
        for (index, &a) in corners.iter().enumerate() {
            let b = corners[(index + 1) % corners.len()];
            if a != b {
                seen.insert((a.min(b), a.max(b)));
            }
        }
    }
    seen.len()
}

fn domain_element_count(geometry: &MeshGeometry, domain: MeshAttributeDomain) -> usize {
    match domain {
        MeshAttributeDomain::Point => geometry.positions.len(),
        MeshAttributeDomain::Corner => geometry.corner_verts.len(),
        MeshAttributeDomain::Face => geometry.face_offsets.len().saturating_sub(1),
        MeshAttributeDomain::Edge => geometry_edge_count(geometry),
    }
}

fn domain_from_code(code: u32) -> Result<MeshAttributeDomain> {
    match code {
        0 => Ok(MeshAttributeDomain::Point),
        1 => Ok(MeshAttributeDomain::Corner),
        2 => Ok(MeshAttributeDomain::Face),
        3 => Ok(MeshAttributeDomain::Edge),
        _ => Err(invalid(
            "attribute domain must be 0 point, 1 corner, 2 face or 3 edge",
        )),
    }
}

fn kind_from_code(code: u32) -> Result<MeshAttributeType> {
    match code {
        0 => Ok(MeshAttributeType::Float),
        1 => Ok(MeshAttributeType::Int),
        2 => Ok(MeshAttributeType::Bool),
        3 => Ok(MeshAttributeType::Float2),
        4 => Ok(MeshAttributeType::FloatVector),
        5 => Ok(MeshAttributeType::FloatColor),
        6 => Ok(MeshAttributeType::ByteColor),
        _ => Err(invalid(
            "attribute kind must be 0 float, 1 int, 2 bool, 3 float2, 4 float vector, 5 float color or 6 byte color",
        )),
    }
}

/// # Safety
/// out/out_len follow the NUL-separated list buffer protocol in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_attr_names(
    scene: u64,
    id: u32,
    out: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let names = if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let attributes = dom(ctx.engine.mesh_attributes(mesh))?;
                Ok(attributes
                    .into_iter()
                    .filter(|attribute| !attribute.name.starts_with('.'))
                    .map(|attribute| attribute.name)
                    .collect::<Vec<_>>())
            })?
        } else {
            with(&SCENES, scene, |doc| document_attribute_names(doc, id))?
        };
        unsafe { crate::engine::write_nul_list_buf(&names, out.cast(), cap, out_len) }
    })
}

/// # Safety
/// name is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_attr_add(
    scene: u64,
    id: u32,
    name: *const c_char,
    domain: u32,
    kind: u32,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let attributes = dom(ctx.engine.mesh_attributes(mesh))?;
                if attributes.iter().any(|attribute| attribute.name == name) {
                    return Err(invalid(&format!("attribute '{name}' already exists")));
                }
                let domain = domain_from_code(domain)?;
                let kind = kind_from_code(kind)?;
                let geometry = dom(ctx.engine.mesh_geometry(mesh))?;
                let count = domain_element_count(&geometry, domain);
                let total = count
                    .checked_mul(kind.width())
                    .ok_or_else(|| invalid("attribute size overflow"))?;
                match kind {
                    MeshAttributeType::Int | MeshAttributeType::Bool => {
                        let zeros = vec![0i32; count];
                        dom(ctx.engine.mesh_attribute_set(
                            mesh,
                            &name,
                            domain,
                            kind,
                            MeshAttributeValues::Ints(&zeros),
                        ))?;
                    }
                    MeshAttributeType::ByteColor => {
                        let zeros = vec![0u8; total];
                        dom(ctx.engine.mesh_attribute_set(
                            mesh,
                            &name,
                            domain,
                            kind,
                            MeshAttributeValues::Bytes(&zeros),
                        ))?;
                    }
                    MeshAttributeType::Float
                    | MeshAttributeType::Float2
                    | MeshAttributeType::FloatVector
                    | MeshAttributeType::FloatColor => {
                        let zeros = vec![0.0f32; total];
                        dom(ctx.engine.mesh_attribute_set(
                            mesh,
                            &name,
                            domain,
                            kind,
                            MeshAttributeValues::Floats(&zeros),
                        ))?;
                    }
                    other => {
                        return Err(invalid(&format!("unsupported attribute type {other:?}")));
                    }
                }
                ctx.mark_edited();
                Ok(())
            })
        } else {
            let domain_code = domain;
            let kind_code = kind;
            let domain = domain_from_code(domain)?;
            let kind = kind_from_code(kind)?;
            document_edit(scene, |doc| {
                if document_attribute_names(doc, id)?
                    .iter()
                    .any(|existing| existing == &name)
                {
                    return Err(invalid(&format!("attribute '{name}' already exists")));
                }
                let count = document_geometry_domain_count(doc, id, domain)?;
                let total = count
                    .checked_mul(kind.width())
                    .ok_or_else(|| invalid("attribute size overflow"))?;
                let mut attribute = DocumentAttribute {
                    name: name.clone(),
                    domain: domain_code,
                    kind: kind_code,
                    floats: Vec::new(),
                    ints: Vec::new(),
                    bytes: Vec::new(),
                };
                match kind {
                    MeshAttributeType::Int | MeshAttributeType::Bool => {
                        attribute.ints = vec![0i32; count];
                    }
                    MeshAttributeType::ByteColor => {
                        attribute.bytes = vec![0u8; total];
                    }
                    MeshAttributeType::Float
                    | MeshAttributeType::Float2
                    | MeshAttributeType::FloatVector
                    | MeshAttributeType::FloatColor => {
                        attribute.floats = vec![0.0f32; total];
                    }
                    other => {
                        return Err(invalid(&format!("unsupported attribute type {other:?}")));
                    }
                }
                let mut attributes = load_document_attributes(doc, id)?;
                attributes.push(attribute);
                save_document_attributes(doc, id, &attributes)
            })
        }
    })
}

/// # Safety
/// name is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_attr_remove(scene: u64, id: u32, name: *const c_char) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                dom(ctx.engine.mesh_attribute_remove(mesh, &name))?;
                ctx.mark_edited();
                Ok(())
            })
        } else {
            document_edit(scene, |doc| {
                let mut attributes = load_document_attributes(doc, id)?;
                let before = attributes.len();
                attributes.retain(|attribute| attribute.name != name);
                let removed_registry = attributes.len() != before;
                if removed_registry {
                    save_document_attributes(doc, id, &attributes)?;
                }
                let removed_film = doc.film.objects.attrs.remove(&(id, name.clone())).is_some();
                if removed_registry {
                    doc.film.objects.attrs.remove(&(id, name.clone()));
                }
                if !removed_registry && !removed_film {
                    return Err(invalid(&format!("attribute '{name}' not found")));
                }
                Ok(())
            })
        }
    })
}

/// # Safety
/// name is a readable UTF-8 C string; rgba contains count RGBA tuples when count > 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_attr_set_colors(
    scene: u64,
    id: u32,
    name: *const c_char,
    domain: u32,
    rgba: *const f32,
    count: usize,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let domain = domain_from_code(domain)?;
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let geometry = dom(ctx.engine.mesh_geometry(mesh))?;
                let expected = domain_element_count(&geometry, domain);
                if count != expected {
                    return Err(invalid(&format!(
                        "expected {expected} color elements for this domain, got {count}"
                    )));
                }
                let len = count
                    .checked_mul(4)
                    .ok_or_else(|| invalid("color buffer size overflow"))?;
                let data = unsafe { slice(rgba, len)? };
                if data.iter().any(|value| !value.is_finite()) {
                    return Err(invalid("color values must be finite"));
                }
                dom(ctx.engine.mesh_attribute_set(
                    mesh,
                    &name,
                    domain,
                    MeshAttributeType::FloatColor,
                    MeshAttributeValues::Floats(data),
                ))?;
                ctx.mark_edited();
                Ok(())
            })
        } else {
            let domain_code = domain;
            let domain = domain_from_code(domain)?;
            document_edit(scene, |doc| {
                let expected = document_geometry_domain_count(doc, id, domain)?;
                if count != expected {
                    return Err(invalid(&format!(
                        "expected {expected} color elements for this domain, got {count}"
                    )));
                }
                let len = count
                    .checked_mul(4)
                    .ok_or_else(|| invalid("color buffer size overflow"))?;
                let data = unsafe { slice(rgba, len)? };
                if data.iter().any(|value| !value.is_finite()) {
                    return Err(invalid("color values must be finite"));
                }
                let colors: Vec<[f32; 4]> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| [chunk[0], chunk[1], chunk[2], chunk[3]])
                    .collect();
                let mut attributes = load_document_attributes(doc, id)?;
                if let Some(existing) = attributes.iter_mut().find(|item| item.name == name) {
                    existing.domain = domain_code;
                    existing.kind = 5;
                    existing.floats = data.to_vec();
                    existing.ints.clear();
                    existing.bytes.clear();
                } else {
                    attributes.push(DocumentAttribute {
                        name: name.clone(),
                        domain: domain_code,
                        kind: 5,
                        floats: data.to_vec(),
                        ints: Vec::new(),
                        bytes: Vec::new(),
                    });
                }
                save_document_attributes(doc, id, &attributes)?;
                mirror_document_color_attribute(doc, id, &name, domain_code, &colors)
            })
        }
    })
}

/// # Safety
/// name is a readable UTF-8 C string; out_rgba is writable for cap_floats floats when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_attr_read_colors(
    scene: u64,
    id: u32,
    name: *const c_char,
    out_rgba: *mut f32,
    cap_floats: usize,
    out_floats: *mut usize,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        let values = if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let mesh_data = dom(ctx.engine.mesh_read(mesh))?;
                let attribute = mesh_data
                    .colors
                    .iter()
                    .find(|attribute| attribute.name == name)
                    .ok_or_else(|| invalid(&format!("color attribute '{name}' not found")))?;
                let mut flat = Vec::with_capacity(attribute.values.len() * 4);
                for color in &attribute.values {
                    flat.extend_from_slice(color);
                }
                Ok(flat)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                let attributes = load_document_attributes(doc, id)?;
                if let Some(attribute) = attributes.iter().find(|item| item.name == name) {
                    match attribute.kind {
                        5 => Ok(attribute.floats.clone()),
                        6 => {
                            let mut values = Vec::with_capacity(attribute.bytes.len());
                            for chunk in attribute.bytes.as_chunks::<4>().0 {
                                values.push(document_color_to_linear(chunk[0]));
                                values.push(document_color_to_linear(chunk[1]));
                                values.push(document_color_to_linear(chunk[2]));
                                values.push(f32::from(chunk[3]) / 255.0);
                            }
                            Ok(values)
                        }
                        _ => Err(invalid(&format!(
                            "attribute '{name}' is not a color attribute"
                        ))),
                    }
                } else if let Some((_, colors)) = doc.film.objects.attrs.get(&(id, name.clone())) {
                    let mut values = Vec::with_capacity(colors.len() * 4);
                    for color in colors {
                        values.extend_from_slice(color);
                    }
                    Ok(values)
                } else {
                    Err(invalid(&format!("color attribute '{name}' not found")))
                }
            })?
        };
        let needed = values.len();
        let out_len = pointer(out_floats)?;
        unsafe { out_len.write(needed) };
        if needed == 0 {
            return Ok(());
        }
        if out_rgba.is_null() || cap_floats < needed {
            return Err((
                BaStatus::BufferTooSmall,
                format!("output buffer too small: need {needed} floats, have {cap_floats}"),
            ));
        }
        let dst = pointer(out_rgba)?;
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), dst.as_ptr(), needed);
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Material slots
// ---------------------------------------------------------------------------

/// # Safety
/// See baku.h for argument constraints.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_set_material_slot(
    scene: u64,
    id: u32,
    slot: u32,
    mat_id: u32,
) -> BaStatus {
    boundary(|| {
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let object = ctx.resolve_object(id)?;
                let material = if mat_id == u32::MAX {
                    None
                } else {
                    Some(ctx.resolve_material(mat_id)?)
                };
                let slots = dom(ctx.engine.material_slots(object))?;
                let slot_index = usize::try_from(slot)
                    .map_err(|_| invalid("material slot index out of range"))?;
                if slot_index < slots.len() {
                    dom(ctx.engine.set_material_slot(object, slot_index, material))?;
                } else if slot_index == slots.len() {
                    if let Some(material) = material {
                        dom(ctx.engine.append_material(object, material))?;
                    } else {
                        dom(ctx.engine.append_empty_material_slot(object))?;
                    }
                } else {
                    return Err(invalid(&format!(
                        "material slot {slot} is past the end of {} slots",
                        slots.len()
                    )));
                }
                ctx.mark_edited();
                Ok(())
            })
        } else {
            document_edit(scene, |doc| {
                if mat_id != u32::MAX && (mat_id as usize) >= doc.scene.materials.len() {
                    return Err(invalid("unknown material id"));
                }
                let face_count = document_mesh(doc, id)?
                    .geometry
                    .face_offsets
                    .len()
                    .saturating_sub(1);
                let mut unique = Vec::new();
                for &material in &document_mesh(doc, id)?.geometry.material_indices {
                    let material = material.max(0) as u32;
                    if !unique.contains(&material) {
                        unique.push(material);
                    }
                }
                let slot_index = slot as usize;
                if slot_index < unique.len() {
                    let old = unique[slot_index] as i32;
                    let replacement = if mat_id == u32::MAX {
                        unique
                            .iter()
                            .copied()
                            .find(|&candidate| candidate != unique[slot_index])
                            .map(|candidate| candidate as i32)
                    } else {
                        Some(mat_id as i32)
                    };
                    match replacement {
                        Some(replacement) => {
                            let geometry = &mut film::mesh(doc, id)?.geometry;
                            for material in &mut geometry.material_indices {
                                if *material == old {
                                    *material = replacement;
                                }
                            }
                        }
                        None => {
                            film::mesh(doc, id)?.geometry.material_indices.clear();
                        }
                    }
                } else if slot_index == unique.len() {
                    if mat_id == u32::MAX {
                        return Err(invalid(
                            "cannot append an empty material slot on a standalone document scene",
                        ));
                    }
                    let geometry = &mut film::mesh(doc, id)?.geometry;
                    if unique.is_empty() {
                        geometry.material_indices = vec![mat_id as i32; face_count];
                    } else {
                        return Err(invalid(
                            "cannot append an unused material slot on a standalone document scene",
                        ));
                    }
                } else {
                    return Err(invalid(&format!(
                        "material slot {slot} is past the end of {} slots",
                        unique.len()
                    )));
                }
                Ok(())
            })
        }
    })
}

/// # Safety
/// See baku.h for argument constraints.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_clear_materials(scene: u64, id: u32) -> BaStatus {
    boundary(|| {
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let object = ctx.resolve_object(id)?;
                dom(ctx.engine.clear_materials(object))?;
                ctx.mark_edited();
                Ok(())
            })
        } else {
            document_edit(scene, |doc| {
                film::mesh(doc, id)?.geometry.material_indices.clear();
                Ok(())
            })
        }
    })
}

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

fn document_image_format(path: &Path) -> Result<image::ImageFormat> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .ok_or_else(|| invalid("image path has no extension"))?
        .to_ascii_lowercase();
    match extension.as_str() {
        "png" => Ok(image::ImageFormat::Png),
        "jpg" | "jpeg" => Ok(image::ImageFormat::Jpeg),
        "webp" => Ok(image::ImageFormat::WebP),
        "exr" => Ok(image::ImageFormat::OpenExr),
        "tif" | "tiff" => Ok(image::ImageFormat::Tiff),
        other => Err(invalid(&format!("unsupported image extension '.{other}'"))),
    }
}

fn save_document_image(doc: &Document, id: u32, path: &str) -> Result {
    let image = doc
        .textures
        .images
        .get(id as usize)
        .ok_or_else(|| invalid("unknown image"))?;
    let output = Path::new(path);
    let format = document_image_format(output)?;
    match &image.pixels {
        Pixels::Byte(pixels) => {
            if matches!(format, image::ImageFormat::OpenExr) {
                let dynamic = image::DynamicImage::ImageRgba8(pixels.clone()).to_rgba32f();
                let mut cursor = std::io::Cursor::new(Vec::new());
                dynamic.write_to(&mut cursor, format).map_err(engine_err)?;
                std::fs::write(output, cursor.into_inner()).map_err(io)
            } else {
                pixels.save_with_format(output, format).map_err(engine_err)
            }
        }
        Pixels::Float(width, height, data) => {
            let buffer = image::Rgba32FImage::from_raw(*width, *height, data.clone())
                .ok_or_else(|| invalid("invalid floating-point image pixel buffer"))?;
            let dynamic = if matches!(format, image::ImageFormat::OpenExr) {
                image::DynamicImage::ImageRgba32F(buffer)
            } else {
                image::DynamicImage::ImageRgba8(
                    image::DynamicImage::ImageRgba32F(buffer).to_rgba8(),
                )
            };
            let mut cursor = std::io::Cursor::new(Vec::new());
            dynamic.write_to(&mut cursor, format).map_err(engine_err)?;
            std::fs::write(output, cursor.into_inner()).map_err(io)
        }
        Pixels::Tiles(_) => Err(invalid("cannot save a tiled image directly")),
    }
}

pub(crate) fn save_engine_image(ctx: &mut EngineCtx<'_>, id: u32, path: &str) -> Result {
    if path.is_empty() {
        return Err(invalid("image save path must not be empty"));
    }
    let image = ctx.resolve_image(id)?;
    let name = crate::engine::read_id_name(ctx.engine, image);
    if name.is_empty() {
        return Err(invalid("image has no name"));
    }
    ctx.engine
        .image_save(&name, Path::new(path), "")
        .map_err(crate::engine::shim_err)
}

/// # Safety
/// path is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_save_ex(scene: u64, id: u32, path: *const c_char) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(path)? };
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| save_engine_image(ctx, id, &path))
        } else {
            with(&SCENES, scene, |doc| save_document_image(doc, id, &path))
        }
    })
}

fn pack_engine_image(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let image = ctx.resolve_image(id)?;
    if dom(ctx.engine.image_packed_bytes(image))?.is_some() {
        return Ok(());
    }
    let filepath = dom(ctx.engine.image_filepath(image))?;
    let bytes = if filepath.is_empty() {
        let pixels = dom(ctx.engine.image_pixels(image))?;
        let format = if ctx.engine.image_is_float(image) {
            "OPEN_EXR"
        } else {
            "PNG"
        };
        dom(pixels.encoded(format))?
    } else {
        let path = if let Some(relative) = filepath.strip_prefix("//") {
            let scene_path = ctx.engine.file_path();
            match Path::new(&scene_path)
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                Some(base) => base.join(relative),
                None => PathBuf::from(crate::resolve_host_path(relative.to_owned())),
            }
        } else if Path::new(&filepath).is_absolute() {
            PathBuf::from(&filepath)
        } else {
            PathBuf::from(crate::resolve_host_path(filepath.clone()))
        };
        std::fs::read(&path).map_err(crate::io_at(&path))?
    };
    dom(ctx.engine.set_image_packed_bytes(image, &bytes))?;
    ctx.mark_edited();
    Ok(())
}

/// # Safety
/// See baku.h for argument constraints.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_pack(scene: u64, id: u32) -> BaStatus {
    boundary(|| {
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| pack_engine_image(ctx, id))
        } else {
            with(&SCENES, scene, |doc| {
                doc.textures
                    .images
                    .get(id as usize)
                    .ok_or_else(|| invalid("unknown image"))?;
                Ok(())
            })
        }
    })
}

/// # Safety
/// name is a readable UTF-8 C string; out_id is writable for one u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_find_image(
    scene: u64,
    name: *const c_char,
    out_id: *mut u32,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        let out = pointer(out_id)?;
        let found = if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| match ctx.engine.find(Kind::Image, &name) {
                Ok(image) => Ok(Some(ctx.intern_image(image))),
                Err(error) if error.code == ba_core::dom::BA_ERR_NOT_FOUND => Ok(None),
                Err(error) => Err(crate::engine::shim_err(error)),
            })?
        } else {
            with(&SCENES, scene, |doc| {
                doc.textures
                    .images
                    .iter()
                    .position(|image| image.name == name)
                    .map(|index| {
                        u32::try_from(index).map_err(|_| invalid("image index exceeds u32"))
                    })
                    .transpose()
            })?
        };
        match found {
            Some(id) => {
                unsafe { out.write(id) };
                Ok(())
            }
            None => {
                unsafe { out.write(u32::MAX) };
                Err(invalid("unknown image name"))
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Save and export options
// ---------------------------------------------------------------------------

fn save_document_blend(doc: &mut Document, path: &str, compress: bool) -> Result {
    if !doc.edited
        && !compress
        && let Some(bytes) = &doc.source
    {
        return std::fs::write(path, bytes).map_err(io);
    }
    let mut snapshot = doc
        .film
        .sample(&doc.scene, doc.film.frame)?
        .scene
        .into_owned();
    let mut index = 0u32;
    snapshot.meshes.retain(|_| {
        let keep = !doc.film.hidden.contains(&index);
        index += 1;
        keep
    });
    if snapshot.meshes.iter().any(|object| object.name.len() > 63)
        || snapshot
            .materials
            .iter()
            .any(|material| material.name.len() > 63)
    {
        return Err(invalid(
            "snapshot names must fit the writer's 63-byte ID field",
        ));
    }
    let compression = if compress {
        ba_data_abi::blend::Compression::Zstd
    } else {
        ba_data_abi::blend::Compression::Raw
    };
    let mut bytes = snapshot.encode(compression).map_err(engine_err)?;
    if doc
        .film
        .objects
        .curves
        .keys()
        .any(|id| !doc.film.hidden.contains(id))
    {
        bytes = crate::engine::curve_ops::restore_curves(&bytes, doc, &snapshot)?;
    }
    crate::apply_document_render_engine(bytes, doc.render_engine.as_deref(), compress, path)
}

/// # Safety
/// path is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_save_blend_ex(
    scene: u64,
    path: *const c_char,
    relative_remap: u32,
    autopack: u32,
    compress: u32,
    copy: u32,
) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(path)? };
        if path.is_empty() {
            return Err(invalid("save path must not be empty"));
        }
        if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                if ctx.overlay.has_liquids() {
                    let frame = ctx.engine.frame().max(0) as u32;
                    let _ = crate::engine::overlay::materialize_overlay_to_engine(
                        ctx.engine,
                        ctx.overlay,
                        frame,
                    )?;
                }
                let prev_sim_sources = if copy != 0
                    && (ctx.overlay.has_snow() || ctx.overlay.has_liquids())
                {
                    crate::sim_persist::read_persisted_sim_sources(ctx.engine)
                        .map_err(|e| engine_err(format!("{e:#}")))?
                } else {
                    None
                };
                let persisted_for_copy = if ctx.overlay.has_snow() || ctx.overlay.has_liquids() {
                    let _ = crate::sim_persist::engine_persist_sim_sources_for_save(
                        ctx.engine,
                        ctx.overlay,
                        Path::new(&path),
                        copy != 0,
                    )
                    .map_err(engine_err)?;
                    copy != 0
                } else {
                    false
                };
                dom(ctx.engine.flush_deferred_eval())?;
                dom(ctx.engine.flush_deferred())?;
                if autopack != 0 {
                    dom(ctx.engine.pack_all_external())?;
                }
                let old_path = ctx.engine.file_path();
                let from_dir = Path::new(&old_path)
                    .parent()
                    .unwrap_or_else(|| Path::new(""));
                let to_dir = Path::new(&path).parent().unwrap_or_else(|| Path::new(""));
                let needs_remap = relative_remap != 0 && from_dir != to_dir;
                let save_res = if copy != 0 && needs_remap {
                    // Save-Copy remaps // paths only in the copy. Stage it in a
                    // transaction and force rollback so the live document keeps
                    // its paths and filepath (session.save copy parity).
                    let mut copied: Option<ba_core::dom::Result<u64>> = None;
                    let _ = ctx.engine.transaction(|scratch| -> ba_core::dom::Result<()> {
                        let written = scratch
                            .remap_relative_paths(from_dir, to_dir)
                            .and_then(|_| {
                                scratch.file_save(Path::new(&path), true, compress != 0)
                            });
                        copied = Some(written);
                        Err(ba_core::dom::ShimError::invalid("read-only copy"))
                    });
                    copied.unwrap_or_else(|| {
                        Err(ba_core::dom::ShimError::invalid("copy save did not run"))
                    })
                } else if needs_remap {
                    let backup = ctx.engine.checkpoint();
                    let written = ctx
                        .engine
                        .remap_relative_paths(from_dir, to_dir)
                        .and_then(|_| ctx.engine.file_save(Path::new(&path), false, compress != 0));
                    if written.is_err() {
                        let _ = ctx.engine.restore(&backup);
                    }
                    written
                } else {
                    ctx.engine
                        .file_save(Path::new(&path), copy != 0, compress != 0)
                };
                if persisted_for_copy {
                    let restore = prev_sim_sources.unwrap_or_default();
                    let _ = crate::sim_persist::write_persisted_sim_sources(ctx.engine, &restore);
                }
                dom(save_res)?;
                Ok(())
            })
        } else {
            // Standalone documents keep all pixels resident and have no stored
            // relative filepaths, so remap and autopack have nothing to change.
            let _ = (relative_remap, autopack);
            with(&SCENES, scene, |doc| {
                save_document_blend(doc, &path, compress != 0)
            })
        }
    })
}

#[derive(Clone, Debug)]
struct ExportOptionsSpec {
    animations: bool,
    animation_mode: String,
    vertex_colors: String,
    vertex_color_name: String,
    all_vertex_colors: bool,
    draco: bool,
    meshopt: bool,
    selected_only: bool,
    apply_modifiers: bool,
    frame: Option<u32>,
    frame_start: Option<i64>,
    frame_end: Option<i64>,
    max_texture_edge: u32,
    tangents: bool,
    cameras: bool,
    lights: bool,
    y_up: bool,
    objects: Vec<String>,
}

fn option_bool(map: &Map<String, JsonValue>, key: &str, default: bool) -> Result<bool> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(JsonValue::Bool(value)) => Ok(*value),
        Some(_) => Err(invalid(&format!("export option '{key}' must be a boolean"))),
    }
}

fn option_string(map: &Map<String, JsonValue>, key: &str, default: &str) -> Result<String> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(default.to_owned()),
        Some(JsonValue::String(value)) => Ok(value.clone()),
        Some(_) => Err(invalid(&format!("export option '{key}' must be a string"))),
    }
}

fn option_u32(map: &Map<String, JsonValue>, key: &str, default: u32) -> Result<u32> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(value) => {
            let number = value.as_u64().ok_or_else(|| {
                invalid(&format!(
                    "export option '{key}' must be a non-negative integer"
                ))
            })?;
            u32::try_from(number)
                .map_err(|_| invalid(&format!("export option '{key}' is out of range")))
        }
    }
}

fn option_frame(map: &Map<String, JsonValue>, key: &str) -> Result<Option<u32>> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => {
            let number = value.as_u64().ok_or_else(|| {
                invalid(&format!(
                    "export option '{key}' must be a non-negative integer"
                ))
            })?;
            Ok(Some(u32::try_from(number).map_err(|_| {
                invalid(&format!("export option '{key}' is out of range"))
            })?))
        }
    }
}

fn option_i64(map: &Map<String, JsonValue>, key: &str) -> Result<Option<i64>> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| invalid(&format!("export option '{key}' must be an integer"))),
    }
}

fn option_objects(map: &Map<String, JsonValue>) -> Result<Vec<String>> {
    let Some(value) = map.get("objects").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| invalid("export option 'objects' must be an array of strings"))?;
    items
        .iter()
        .map(|item| match item {
            JsonValue::String(name) if !name.trim().is_empty() => Ok(name.clone()),
            _ => Err(invalid(
                "export option 'objects' must contain non-empty strings",
            )),
        })
        .collect()
}

fn parse_export_options(opts: &JsonValue) -> Result<ExportOptionsSpec> {
    let map = opts
        .as_object()
        .ok_or_else(|| invalid("export options must be a JSON object"))?;
    let animation_mode = option_string(map, "animation_mode", "ACTIONS")?.to_ascii_uppercase();
    if !matches!(
        animation_mode.as_str(),
        "ACTIONS" | "NLA_TRACKS" | "ACTIVE_ACTIONS" | "SCENE"
    ) {
        return Err(invalid(
            "export option 'animation_mode' must be ACTIONS, NLA_TRACKS, ACTIVE_ACTIONS or SCENE",
        ));
    }
    let vertex_colors = option_string(map, "vertex_colors", "MATERIAL")?.to_ascii_uppercase();
    if !matches!(
        vertex_colors.as_str(),
        "MATERIAL" | "ACTIVE" | "NAME" | "NONE"
    ) {
        return Err(invalid(
            "export option 'vertex_colors' must be MATERIAL, ACTIVE, NAME or NONE",
        ));
    }
    let draco = option_bool(map, "draco", false)?;
    let meshopt = option_bool(map, "meshopt", false)?;
    if draco && meshopt {
        return Err(invalid(
            "export options 'draco' and 'meshopt' cannot both be enabled",
        ));
    }
    let options = ExportOptionsSpec {
        animations: option_bool(map, "animations", true)?,
        animation_mode,
        vertex_colors,
        vertex_color_name: option_string(map, "vertex_color_name", "")?,
        all_vertex_colors: option_bool(map, "all_vertex_colors", true)?,
        draco,
        meshopt,
        selected_only: option_bool(map, "selected_only", false)?,
        apply_modifiers: option_bool(map, "apply_modifiers", true)?,
        frame: option_frame(map, "frame")?,
        frame_start: option_i64(map, "frame_start")?,
        frame_end: option_i64(map, "frame_end")?,
        max_texture_edge: option_u32(map, "max_texture_edge", 0)?,
        tangents: option_bool(map, "tangents", false)?,
        cameras: option_bool(map, "cameras", true)?,
        lights: option_bool(map, "lights", true)?,
        y_up: option_bool(map, "y_up", true)?,
        objects: option_objects(map)?,
    };
    if !options.objects.is_empty() && options.selected_only {
        return Err(invalid(
            "export options 'objects' and 'selected_only' cannot be combined",
        ));
    }
    if let (Some(start), Some(end)) = (options.frame_start, options.frame_end)
        && start > end
    {
        return Err(invalid("export frame_start must not be after frame_end"));
    }
    Ok(options)
}

fn scene_resource_name(bytes: Option<&[u8]>) -> Option<String> {
    let bytes = bytes?;
    let len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let end = 8usize.checked_add(len)?;
    String::from_utf8(bytes.get(8..end)?.to_vec()).ok()
}

fn authored_corner_map(
    authored: &BlendMesh,
    mesh: &ba_data_abi::scene_graph::Mesh,
) -> Option<Vec<(usize, usize, usize)>> {
    let offsets = &authored.face_offsets;
    if offsets.len() < 2 {
        return mesh.indices.is_empty().then(Vec::new);
    }
    if offsets.iter().any(|&value| value < 0) || offsets[0] != 0 {
        return None;
    }
    let expected: usize = offsets
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as usize)
        .map(|count| count.saturating_sub(2))
        .sum();
    if expected != mesh.indices.len() {
        return None;
    }
    let faces = offsets.len() - 1;
    let mut map = Vec::with_capacity(mesh.indices.len() * 3);
    let mut triangle = 0usize;
    for face in 0..faces {
        let start = offsets[face] as usize;
        let end = offsets[face + 1] as usize;
        let count = end.saturating_sub(start).saturating_sub(2);
        for _ in 0..count {
            let tri = *mesh.indices.get(triangle)?;
            triangle += 1;
            for vertex in tri {
                let corner = (start..end).find(|&corner| {
                    authored.corner_verts.get(corner).copied() == Some(vertex as i32)
                })?;
                map.push((corner, face, vertex as usize));
            }
        }
    }
    (triangle == mesh.indices.len()).then_some(map)
}

fn nearest_corner_map(
    authored: &BlendMesh,
    mesh: &ba_data_abi::scene_graph::Mesh,
) -> Option<Vec<(usize, usize, usize)>> {
    if authored.positions.is_empty() || authored.face_offsets.len() < 2 || mesh.indices.is_empty() {
        return None;
    }
    let mut vert_rep = vec![(0usize, 0usize); authored.positions.len()];
    let mut has_rep = vec![false; authored.positions.len()];
    let face_count = authored.face_offsets.len() - 1;
    for face in 0..face_count {
        let start = authored.face_offsets[face].max(0) as usize;
        let end = authored.face_offsets[face + 1].max(0) as usize;
        for (offset, &corner_vertex) in authored
            .corner_verts
            .iter()
            .enumerate()
            .take(end)
            .skip(start)
        {
            let vertex = corner_vertex as usize;
            if vertex < vert_rep.len() && !has_rep[vertex] {
                vert_rep[vertex] = (offset, face);
                has_rep[vertex] = true;
            }
        }
    }
    let mut vert_cache: HashMap<u32, (usize, usize, usize)> = HashMap::new();
    let mut map = Vec::with_capacity(mesh.indices.len() * 3);
    for tri in &mesh.indices {
        for &vertex_index in tri {
            let mapped = *vert_cache.entry(vertex_index).or_insert_with(|| {
                let point = mesh
                    .positions
                    .get(vertex_index as usize)
                    .copied()
                    .unwrap_or([0.0; 3]);
                let mut best_vertex = 0usize;
                let mut best_distance = f32::INFINITY;
                for (index, authored_point) in authored.positions.iter().enumerate() {
                    let dx = point[0] - authored_point[0];
                    let dy = point[1] - authored_point[1];
                    let dz = point[2] - authored_point[2];
                    let distance = dx * dx + dy * dy + dz * dz;
                    if distance < best_distance {
                        best_distance = distance;
                        best_vertex = index;
                        if distance == 0.0 {
                            break;
                        }
                    }
                }
                let (corner, face) = vert_rep[best_vertex];
                (corner, face, best_vertex)
            });
            map.push(mapped);
        }
    }
    Some(map)
}

fn expand_pairs<T: Copy + Default>(
    data: &[T],
    domain: MeshDomain,
    map: &[(usize, usize, usize)],
) -> Option<Vec<T>> {
    let mut out = Vec::with_capacity(map.len());
    for &(corner, face, vertex) in map {
        let element = match domain {
            MeshDomain::Point => vertex,
            MeshDomain::Face => face,
            MeshDomain::Corner => corner,
            _ => return None,
        };
        out.push(*data.get(element)?);
    }
    Some(out)
}

fn bsg_from_authored(
    authored: &BlendMesh,
    existing_slots: &[ba_data_abi::scene_graph::Id],
) -> Result<ba_data_abi::scene_graph::Mesh> {
    let positions: Vec<[f32; 3]> = authored.positions.clone();
    let mut indices = Vec::new();
    let mut tri_material = Vec::new();
    let mut normals = Vec::new();
    let mut uv = Vec::new();
    let has_uv = !authored.uvs.is_empty() && authored.uvs.len() == authored.corner_verts.len();
    let face_count = authored.face_offsets.len().saturating_sub(1);
    for face in 0..face_count {
        let start = authored.face_offsets[face].max(0) as usize;
        let end = authored.face_offsets[face + 1].max(0) as usize;
        if end < start + 3 || end > authored.corner_verts.len() {
            continue;
        }
        let material = authored
            .material_indices
            .get(face)
            .copied()
            .unwrap_or(0)
            .max(0) as u32;
        for k in 1..(end - start - 1) {
            let c0 = start;
            let c1 = start + k;
            let c2 = start + k + 1;
            let v0 = u32::try_from(authored.corner_verts[c0])
                .map_err(|_| invalid("corner vertex out of range"))?;
            let v1 = u32::try_from(authored.corner_verts[c1])
                .map_err(|_| invalid("corner vertex out of range"))?;
            let v2 = u32::try_from(authored.corner_verts[c2])
                .map_err(|_| invalid("corner vertex out of range"))?;
            if v0 == v1 || v1 == v2 || v0 == v2 {
                continue;
            }
            let (Some(p0), Some(p1), Some(p2)) = (
                positions.get(v0 as usize),
                positions.get(v1 as usize),
                positions.get(v2 as usize),
            ) else {
                return Err(invalid("corner vertex out of range"));
            };
            let p0 = Vec3::from(*p0);
            let p1 = Vec3::from(*p1);
            let p2 = Vec3::from(*p2);
            indices.push([v0, v1, v2]);
            tri_material.push(material);
            let normal = (p1 - p0).cross(p2 - p0).normalize_or_zero().to_array();
            normals.extend([normal, normal, normal]);
            if has_uv {
                uv.push(authored.uvs[c0]);
                uv.push(authored.uvs[c1]);
                uv.push(authored.uvs[c2]);
            }
        }
    }
    let tri_flags = vec![0u8; indices.len()];
    Ok(ba_data_abi::scene_graph::Mesh {
        positions,
        indices,
        normals,
        corner_normals: true,
        uv,
        tri_material,
        tri_flags,
        attrs: Vec::new(),
        slots: existing_slots.to_vec(),
        author_topology: ba_data_abi::scene_graph::NULL,
        deform: ba_data_abi::scene_graph::NULL,
    })
}

fn replace_with_authored_meshes(
    engine: &NativeEngine,
    scene: &mut ba_data_abi::scene_graph::Scene,
) -> Result<()> {
    let mut entities: Vec<(ba_data_abi::scene_graph::Id, String, ba_data_abi::scene_graph::Id)> = Vec::new();
    for (id, entity) in &scene.entities {
        if entity.geometry == [0; 16] {
            continue;
        }
        if let Some(name) = scene_resource_name(scene.resources.bytes(entity.name)) {
            entities.push((*id, name, entity.geometry));
        }
    }
    for (entity_id, name, geometry_id) in entities {
        let Ok(object) = engine.find(Kind::Object, &name) else {
            continue;
        };
        let authored = engine.mesh_read(object).map_err(crate::engine::shim_err)?;
        let slots = scene
            .meshes
            .get(&geometry_id)
            .map(|mesh| mesh.slots.clone())
            .unwrap_or_default();
        let base = bsg_from_authored(&authored, &slots)?;
        let mut base_geometry = entity_id;
        base_geometry[0] ^= 0x5A;
        scene.meshes.insert(base_geometry, base);
        if let Some(entity) = scene.entities.get_mut(&entity_id) {
            entity.geometry = base_geometry;
        }
    }
    Ok(())
}

fn build_mesh_notes(
    engine: &NativeEngine,
    scene: &ba_data_abi::scene_graph::Scene,
    options: &ExportOptionsSpec,
) -> Result<EntityNotes> {
    let mut notes = EntityNotes::new();
    for entity in scene.entities.values() {
        let Some(name) = scene_resource_name(scene.resources.bytes(entity.name)) else {
            continue;
        };
        if entity.geometry == [0; 16] {
            continue;
        }
        let Ok(object) = engine.find(Kind::Object, &name) else {
            continue;
        };
        let Some(bsg_mesh) = scene.meshes.get(&entity.geometry) else {
            continue;
        };
        let authored = engine.mesh_read(object).map_err(crate::engine::shim_err)?;
        let Some(map) = authored_corner_map(&authored, bsg_mesh)
            .or_else(|| nearest_corner_map(&authored, bsg_mesh))
        else {
            continue;
        };
        let mut mesh_note = MeshNote::default();
        if !authored.uv_maps.is_empty() {
            for layer in &authored.uv_maps {
                if layer.domain != MeshDomain::Corner
                    || layer.values.len() != authored.corner_verts.len()
                {
                    continue;
                }
                if let Some(values) = expand_pairs(&layer.values, layer.domain, &map) {
                    mesh_note.uv_layers.push(values);
                }
            }
        } else if !authored.uvs.is_empty()
            && authored.uvs.len() == authored.corner_verts.len()
            && let Some(values) = expand_pairs(authored.uvs.as_ref(), MeshDomain::Corner, &map)
        {
            mesh_note.uv_layers.push(values);
        }
        if options.vertex_colors != "NONE" {
            let active_color_index = || -> Option<usize> {
                if let Ok(Some(data)) = engine.ptr(object, "data")
                    && let Ok(value) = engine.value(data)
                {
                    for candidate in [
                        value.string("active_color_attribute").to_owned(),
                        value.string("default_color_attribute").to_owned(),
                    ] {
                        if !candidate.is_empty()
                            && let Some(index) = authored
                                .colors
                                .iter()
                                .position(|layer| layer.name == candidate)
                        {
                            return Some(index);
                        }
                    }
                }
                (!authored.colors.is_empty()).then_some(0)
            };
            let choose: Vec<usize> = match options.vertex_colors.as_str() {
                "NAME" => {
                    let mut order = Vec::new();
                    if !options.vertex_color_name.is_empty() {
                        let index = authored
                            .colors
                            .iter()
                            .position(|layer| layer.name == options.vertex_color_name)
                            .ok_or_else(|| {
                                invalid(&format!(
                                    "vertex color attribute '{}' not found",
                                    options.vertex_color_name
                                ))
                            })?;
                        order.push(index);
                    }
                    if options.all_vertex_colors {
                        for index in 0..authored.colors.len() {
                            if !order.contains(&index) {
                                order.push(index);
                            }
                        }
                    }
                    order
                }
                "ACTIVE" => {
                    let mut order = Vec::new();
                    if let Some(index) = active_color_index() {
                        order.push(index);
                    }
                    if options.all_vertex_colors {
                        for index in 0..authored.colors.len() {
                            if !order.contains(&index) {
                                order.push(index);
                            }
                        }
                    }
                    order
                }
                _ => {
                    let mut order = Vec::new();
                    if options.all_vertex_colors {
                        if let Some(index) = active_color_index() {
                            order.push(index);
                        }
                        for index in 0..authored.colors.len() {
                            if !order.contains(&index) {
                                order.push(index);
                            }
                        }
                    } else if let Some(index) = active_color_index() {
                        order.push(index);
                    }
                    order
                }
            };
            for index in choose {
                if let Some(layer) = authored.colors.get(index)
                    && matches!(
                        layer.domain,
                        MeshDomain::Point | MeshDomain::Corner | MeshDomain::Face
                    )
                    && let Some(values) = expand_pairs(&layer.values, layer.domain, &map)
                {
                    mesh_note.colors.push(values);
                }
            }
        }
        if mesh_note.uv_layers.is_empty() && mesh_note.colors.is_empty() {
            continue;
        }
        notes.insert(
            entity.id,
            EntityNote {
                mesh: Some(mesh_note),
                ..Default::default()
            },
        );
    }
    Ok(notes)
}

fn export_glb_direct(ctx: &mut EngineCtx<'_>, path: &str, options: &ExportOptionsSpec) -> Result {
    let frame = options.frame.unwrap_or(ctx.engine.frame().max(0) as u32);
    let snapshot = ctx.snapshot_for_render(Some(frame))?;
    let mut scene = ba_core::scene::rebuild(&snapshot).map_err(engine_err)?;
    if !options.apply_modifiers {
        replace_with_authored_meshes(&*ctx.engine, &mut scene)?;
    }
    let wanted: Option<HashSet<String>> = if !options.objects.is_empty() {
        let mut available = HashSet::new();
        for entity in scene.entities.values() {
            if let Some(name) = scene_resource_name(scene.resources.bytes(entity.name)) {
                available.insert(name);
            }
        }
        for name in &options.objects {
            if !available.contains(name) {
                return Err(invalid(&format!("object '{name}' not found for export")));
            }
        }
        Some(options.objects.iter().cloned().collect())
    } else if options.selected_only {
        let mut names = HashSet::new();
        for handle in ctx
            .engine
            .selected_objects()
            .map_err(crate::engine::shim_err)?
        {
            let value = ctx.engine.value(handle).map_err(crate::engine::shim_err)?;
            names.insert(value.id_name().to_owned());
        }
        Some(names)
    } else {
        None
    };
    if let Some(wanted) = wanted {
        let mut keep = HashSet::new();
        for (id, entity) in &scene.entities {
            if scene_resource_name(scene.resources.bytes(entity.name))
                .is_some_and(|name| wanted.contains(&name))
            {
                keep.insert(*id);
            }
        }
        scene.entities.retain(|id, _| keep.contains(id));
        let kept = &scene.entities;
        scene
            .cameras
            .retain(|_, camera| kept.contains_key(&camera.entity));
        scene
            .lights
            .retain(|_, light| kept.contains_key(&light.entity));
    }
    let notes = build_mesh_notes(ctx.engine, &scene, options)?;
    let export_options = ExportOptions {
        y_up: options.y_up,
        cameras: options.cameras,
        lights: options.lights,
        tangents: options.tangents,
        ..ExportOptions::default()
    };
    ba_core::glb::export_with(
        &scene,
        Path::new(path),
        true,
        MaterialNotes::new(),
        notes,
        export_options,
    )
    .map_err(engine_err)?;
    Ok(())
}

/// # Safety
/// path and opts_json are nullable/readable UTF-8 C strings as documented in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_export_asset_ex(
    scene: u64,
    path: *const c_char,
    opts_json: *const c_char,
) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(path)? };
        let raw_opts = parse_opts_json(opts_json, "export")?;
        let options = parse_export_options(&raw_opts)?;
        if !crate::engine::is_engine_scene(scene) {
            let eval_scene = with(&SCENES, scene, |doc| {
                let mut snapshot = doc
                    .film
                    .sample(&doc.scene, doc.film.frame)?
                    .scene
                    .into_owned();
                let mut index = 0u32;
                snapshot.meshes.retain(|_| {
                    let keep = !doc.film.hidden.contains(&index);
                    index += 1;
                    keep
                });
                Ok(snapshot)
            })?;
            return crate::asset::export_writer_scene(&eval_scene, Path::new(&path))
                .map_err(engine_err);
        }
        crate::engine::with_engine(scene, |ctx| {
            if ctx.overlay.has_liquids() || ctx.overlay.has_materialized_objects() {
                let frame = ctx.engine.frame().max(0) as u32;
                let _ = crate::engine::overlay::materialize_overlay_to_engine(
                    ctx.engine,
                    ctx.overlay,
                    frame,
                )?;
            }
            dom(ctx.engine.flush_deferred_eval())?;
            dom(ctx.engine.flush_deferred())?;
            let compression = if options.draco {
                "draco"
            } else if options.meshopt {
                "meshopt"
            } else {
                "none"
            };
            let mut params = json!({
                "path": path.as_str(),
                "export_animations": options.animations,
                "export_animation_mode": options.animation_mode.as_str(),
                "export_vertex_color": options.vertex_colors.as_str(),
                "export_all_vertex_colors": options.all_vertex_colors,
                "gltf_compression": compression,
                "selected_only": options.selected_only,
                "apply_modifiers": options.apply_modifiers,
                "export_tangents": options.tangents,
                "export_cameras": options.cameras,
                "export_lights": options.lights,
                "export_yup": options.y_up,
            });
            if let Some(map) = params.as_object_mut() {
                if !options.vertex_color_name.is_empty() {
                    map.insert(
                        "export_vertex_color_name".to_owned(),
                        json!(options.vertex_color_name),
                    );
                }
                if let Some(start) = options.frame_start {
                    map.insert("frame_start".to_owned(), json!(start));
                }
                if let Some(end) = options.frame_end {
                    map.insert("frame_end".to_owned(), json!(end));
                }
                if options.max_texture_edge > 0 {
                    map.insert(
                        "max_texture_edge".to_owned(),
                        json!(options.max_texture_edge),
                    );
                }
                if !options.objects.is_empty() {
                    map.insert("objects".to_owned(), json!(&options.objects));
                }
            }
            let host_result = crate::host::try_host_export(ctx.engine, &params);
            if let Some(result) = host_result {
                result.map_err(engine_err)?;
                return Ok(());
            }
            if options.draco || options.meshopt {
                return Err(invalid(
                    "glTF compression (draco/meshopt) requires the host export pipeline",
                ));
            }
            let extension = Path::new(&path)
                .extension()
                .and_then(|extension| extension.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            if extension == "glb" {
                if options.max_texture_edge != 0 {
                    return Err(invalid(
                        "max_texture_edge requires the host export pipeline",
                    ));
                }
                export_glb_direct(ctx, &path, &options)
            } else {
                let frame = options.frame.unwrap_or(ctx.engine.frame().max(0) as u32);
                crate::engine::spatial_render::export_asset(ctx, frame, &path)
            }
        })
    })
}

/// # Safety
/// out_removed may be null or writable for one u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_purge_orphans(scene: u64, out_removed: *mut u32) -> BaStatus {
    boundary(|| {
        if !crate::engine::is_engine_scene(scene) {
            return Err(invalid("orphan purge requires a direct engine scene"));
        }
        let out = if out_removed.is_null() {
            None
        } else {
            Some(pointer(out_removed)?)
        };
        let removed = crate::engine::with_engine(scene, |ctx| {
            dom(ctx.engine.flush_deferred_eval())?;
            dom(ctx.engine.flush_deferred())?;
            let removed = dom(ctx.engine.orphans_purge(true, false, true))?;
            if removed > 0 {
                ctx.mark_edited();
            }
            Ok(removed)
        })?;
        let removed = u32::try_from(removed).map_err(|_| invalid("orphan count exceeds u32"))?;
        if let Some(out) = out {
            unsafe { out.write(removed) };
        }
        Ok(())
    })
}

/// # Safety
/// out_verts, out_faces and out_tris may each be null or writable for one u64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_object_poly_count(
    scene: u64,
    id: u32,
    out_verts: *mut u64,
    out_faces: *mut u64,
    out_tris: *mut u64,
) -> BaStatus {
    boundary(|| {
        let verts_out = if out_verts.is_null() {
            None
        } else {
            Some(pointer(out_verts)?)
        };
        let faces_out = if out_faces.is_null() {
            None
        } else {
            Some(pointer(out_faces)?)
        };
        let tris_out = if out_tris.is_null() {
            None
        } else {
            Some(pointer(out_tris)?)
        };
        let (verts, faces, tris) = if crate::engine::is_engine_scene(scene) {
            crate::engine::with_engine(scene, |ctx| {
                let (_, mesh) = ctx.resolve_mesh_object(id)?;
                let geometry = dom(ctx.engine.mesh_geometry(mesh))?;
                count_mesh_geometry(&geometry)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                count_geometry(&document_mesh(doc, id)?.geometry)
            })?
        };
        if let Some(out) = verts_out {
            unsafe { out.write(verts) };
        }
        if let Some(out) = faces_out {
            unsafe { out.write(faces) };
        }
        if let Some(out) = tris_out {
            unsafe { out.write(tris) };
        }
        Ok(())
    })
}

fn count_geometry(geometry: &ba_data_abi::blend::writer::Geometry) -> Result<(u64, u64, u64)> {
    let verts =
        u64::try_from(geometry.positions.len()).map_err(|_| invalid("vertex count exceeds u64"))?;
    let faces = u64::try_from(geometry.face_offsets.len().saturating_sub(1))
        .map_err(|_| invalid("face count exceeds u64"))?;
    let mut tris = 0u64;
    for window in geometry.face_offsets.windows(2) {
        if window[0] < 0 || window[1] < window[0] {
            return Err(invalid("malformed face topology"));
        }
        let corners = u64::try_from(window[1] - window[0])
            .map_err(|_| invalid("corner count exceeds u64"))?;
        tris = tris.saturating_add(corners.saturating_sub(2));
    }
    Ok((verts, faces, tris))
}

fn count_mesh_geometry(geometry: &MeshGeometry) -> Result<(u64, u64, u64)> {
    let verts =
        u64::try_from(geometry.positions.len()).map_err(|_| invalid("vertex count exceeds u64"))?;
    let faces = u64::try_from(geometry.face_offsets.len().saturating_sub(1))
        .map_err(|_| invalid("face count exceeds u64"))?;
    let mut tris = 0u64;
    for window in geometry.face_offsets.windows(2) {
        if window[0] < 0 || window[1] < window[0] {
            return Err(invalid("malformed face topology"));
        }
        let corners = u64::try_from(window[1] - window[0])
            .map_err(|_| invalid("corner count exceeds u64"))?;
        tris = tris.saturating_add(corners.saturating_sub(2));
    }
    Ok((verts, faces, tris))
}

/// See `BaMeshInfo` in baku.h.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaMeshInfo {
    pub struct_size: u32,
    pub reserved: u32,
    pub points: u64,
    pub corners: u64,
    pub faces: u64,
    pub triangles: u64,
    pub sharp_edges: u64,
    pub uvs: u64,
    pub matrix_world: [f32; 16],
}

/// Copy `values` to `out` unless that is null. The caller has checked the room.
unsafe fn put<T>(out: *mut T, values: impl IntoIterator<Item = T>) {
    if !out.is_null() {
        for (i, value) in values.into_iter().enumerate() {
            unsafe { out.add(i).write(value) };
        }
    }
}

/// # Safety
/// See baku.h. info is readable and writable; every array is null or has the room it states.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ba_mesh_read(
    scene: u64,
    id: u32,
    evaluated: u32,
    info: *mut BaMeshInfo,
    positions: *mut f32,
    uvs: *mut f32,
    face_offsets: *mut u32,
    corner_points: *mut u32,
    face_materials: *mut u32,
    face_flat: *mut u8,
    triangles: *mut u32,
    triangle_faces: *mut u32,
    sharp_edges: *mut u32,
) -> BaStatus {
    boundary(|| {
        let info = pointer(info)?.as_ptr();
        // SAFETY: every version of the struct starts with its size.
        if unsafe { (&raw const (*info).struct_size).read() } as usize != size_of::<BaMeshInfo>() {
            return Err(invalid("BaMeshInfo has an unknown size"));
        }
        let room = unsafe { info.read() };
        if evaluated > 1 || room.reserved != 0 {
            return Err(invalid("expected evaluated 0 or 1 and reserved 0"));
        }
        if !crate::engine::is_engine_scene(scene) {
            return Err(invalid(
                "reading a mesh needs an engine-backed scene: use `ba run` or ba_scene_open_native",
            ));
        }
        let (mesh, matrix) = crate::engine::with_engine(scene, |ctx| {
            let (object, data) = ctx.resolve_mesh_object(id)?;
            let mesh = if evaluated == 1 {
                dom(ctx.require_polygon_mesh_cached(object))?
            } else {
                std::sync::Arc::new(dom(ctx.engine.mesh_read(data))?)
            };
            Ok((mesh, ctx.world_matrix(object)))
        })?;
        let split = ba_core::dom::face_triangles(&mesh);
        let sharp: Vec<_> = (mesh.edges.iter().zip(&mesh.sharp_edge))
            .filter_map(|(edge, sharp)| sharp.then_some(edge.map(|v| v as u32)))
            .collect();
        let found = BaMeshInfo {
            struct_size: room.struct_size,
            reserved: 0,
            points: mesh.positions.len() as u64,
            corners: mesh.corner_verts.len() as u64,
            faces: mesh.face_count() as u64,
            triangles: split.len() as u64,
            sharp_edges: sharp.len() as u64,
            uvs: mesh.uvs.len() as u64,
            matrix_world: matrix.to_cols_array(),
        };
        unsafe { info.write(found) };
        for (what, wanted, room, number) in [
            ("points", !positions.is_null(), room.points, found.points),
            ("uvs", !uvs.is_null(), room.uvs, found.uvs),
            ("corners", !corner_points.is_null(), room.corners, found.corners),
            (
                "faces",
                !(face_offsets.is_null() && face_materials.is_null() && face_flat.is_null()),
                room.faces,
                found.faces,
            ),
            (
                "triangles",
                !(triangles.is_null() && triangle_faces.is_null()),
                room.triangles,
                found.triangles,
            ),
            ("sharp_edges", !sharp_edges.is_null(), room.sharp_edges, found.sharp_edges),
        ] {
            if wanted && room < number {
                return Err((
                    BaStatus::BufferTooSmall,
                    format!("the mesh has {number} {what}, there is room for {room}"),
                ));
            }
        }
        let per_face = |values: &[i32]| -> Vec<u32> {
            (0..mesh.face_count()).map(|f| values.get(f).map_or(0, |&v| v as u32)).collect()
        };
        // A mesh without faces may come without its first offset.
        let offsets = std::iter::once(0).chain(mesh.face_offsets.iter().skip(1).map(|&o| o as u32));
        // SAFETY: the room of every array was checked against what is written to it.
        unsafe {
            put(positions, mesh.positions.iter().flatten().copied());
            put(uvs, mesh.uvs.iter().flatten().copied());
            put(face_offsets, offsets);
            put(corner_points, mesh.corner_verts.iter().map(|&v| v as u32));
            put(face_materials, per_face(&mesh.material_indices));
            put(
                face_flat,
                (0..mesh.face_count()).map(|f| mesh.sharp_face.get(f).is_some_and(|&s| s).into()),
            );
            put(triangles, split.iter().flat_map(|(corners, _)| corners.map(|c| c as u32)));
            put(triangle_faces, split.iter().map(|&(_, face)| face as u32));
            put(sharp_edges, sharp.into_iter().flatten());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null_mut;

    fn read_evaluated_positions(scene: u64, id: u32) -> Vec<f32> {
        let mut info = BaMeshInfo {
            struct_size: size_of::<BaMeshInfo>() as u32,
            ..Default::default()
        };
        assert_eq!(
            unsafe {
                ba_mesh_read(
                    scene,
                    id,
                    1,
                    &mut info,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                )
            },
            BaStatus::Ok
        );
        let mut positions = vec![0.0_f32; info.points as usize * 3];
        assert_eq!(
            unsafe {
                ba_mesh_read(
                    scene,
                    id,
                    1,
                    &mut info,
                    positions.as_mut_ptr(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                )
            },
            BaStatus::Ok
        );
        positions
    }

    #[test]
    fn ba_mesh_read_evaluates_once_for_size_and_fill_and_invalidates_on_change() {
        let mut eng = ba_core::dom::NativeEngine::init_default(false).unwrap();
        let mut tri = ba_core::dom::mesh::MeshGeometry {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            uvs: vec![],
            material_indices: vec![0],
            sharp_face: vec![true],
            sharp_edge: vec![false, false, false],
        };
        let ((), _) = crate::engine::with_engine_scene(&mut eng, |scene| {
            let id = crate::engine::with_engine(scene, |ctx| {
                ctx.make_mesh_object("Boot", &tri, false)
            })
            .unwrap();

            let before = crate::engine::eval_polygon_mesh_calls();
            let pos = read_evaluated_positions(scene, id);
            assert_eq!(pos, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
            assert_eq!(
                crate::engine::eval_polygon_mesh_calls() - before,
                1,
                "size query + fill must evaluate polygon mesh only once"
            );

            // Adjacent evaluated bounds call reuses the cached polygon mesh.
            let bounds = crate::engine::with_engine(scene, |ctx| {
                let obj = ctx.resolve_object(id)?;
                assert!(ctx.cached_polygon_mesh(obj).is_some());
                ctx.world_bounds(obj, true)
            })
            .unwrap();
            assert_eq!(bounds.min, [0.0, 0.0, 0.0]);
            assert_eq!(bounds.max, [1.0, 2.0, 0.0]);
            assert_eq!(crate::engine::eval_polygon_mesh_calls() - before, 1);

            // Frame change invalidates the cache (and the new pair evaluates once).
            crate::engine::with_engine(scene, |ctx| {
                ctx.engine.frame_set(5).map_err(crate::engine::shim_err)
            })
            .unwrap();
            let _ = read_evaluated_positions(scene, id);
            assert_eq!(
                crate::engine::eval_polygon_mesh_calls() - before,
                2,
                "frame change must invalidate cached polygon mesh"
            );

            // Mesh edit invalidates the cache even without calling mark_edited.
            tri.positions[1] = [7.0, 0.0, 0.0];
            crate::engine::with_engine(scene, |ctx| {
                let (_, data) = ctx.resolve_mesh_object(id)?;
                ctx.engine
                    .mesh_replace(data, &tri)
                    .map_err(crate::engine::shim_err)
            })
            .unwrap();
            let updated = read_evaluated_positions(scene, id);
            assert_eq!(updated, vec![0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
            assert_eq!(
                crate::engine::eval_polygon_mesh_calls() - before,
                3,
                "mesh edit must invalidate cached polygon mesh"
            );
        });
    }

    #[test]
    fn save_blend_ex_copy_remaps_only_written_file() {
        let dir = tempfile::tempdir().unwrap();
        let orig = dir.path().join("orig.blend");
        let copy = dir.path().join("sub/copy.blend");
        std::fs::create_dir_all(copy.parent().unwrap()).unwrap();
        std::fs::write(dir.path().join("tex.png"), b"png-bytes").unwrap();

        let mut engine = ba_core::dom::NativeEngine::init_default(false).unwrap();
        engine.file_save(&orig, false, false).unwrap();
        let img = engine.create(Kind::Image, "Albedo").unwrap();
        engine.set_image_filepath(img, "//tex.png").unwrap();
        engine.set_json(img, "use_fake_user", json!(true)).unwrap();
        engine.file_save(&orig, false, false).unwrap();
        let orig_path = engine.file_path();

        let copy_text = copy.to_string_lossy().into_owned();
        let copy_c = std::ffi::CString::new(copy_text).unwrap();
        let ((), _) = crate::engine::with_engine_scene(&mut engine, |scene| {
            assert_eq!(
                unsafe { ba_scene_save_blend_ex(scene, copy_c.as_ptr(), 1, 0, 0, 1) },
                BaStatus::Ok
            );
        });
        assert_eq!(engine.file_path(), orig_path);
        assert_eq!(engine.image_filepath(img).unwrap(), "//tex.png");

        let reopened = ba_core::dom::NativeEngine::open(&copy).unwrap();
        let copy_img = reopened.find(Kind::Image, "Albedo").unwrap();
        assert_eq!(reopened.image_filepath(copy_img).unwrap(), "//../tex.png");
    }
}
