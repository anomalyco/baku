//! Bulk-read point and corner attributes, then split only at attribute seams.
//! A primitive owns its vertex table: indices never cross material boundaries.
use super::{Doc, R, Result, material, morph::Morph, skin::Weights};
use glam::Vec3;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

struct Attribute {
    name: String,
    width: usize,
    data: Vec<f32>,
    point: bool,
}

fn xyz(mut values: Vec<f32>, round: bool) -> Vec<f32> {
    for v in values.as_chunks_mut::<3>().0 {
        let mut a = Vec3::new(v[0], v[2], -v[1]);
        if round {
            a = Vec3::from_array(a.to_array().map(|x| (x * 1e4).round_ties_even() / 1e4));
        }
        v.copy_from_slice(&a.to_array());
    }
    values
}

/// A custom attribute as Blender stores it, before spreading onto loops.
struct Layer {
    name: String,
    width: usize,
    data: Vec<f32>,
}

fn layer(attr: R) -> Result<Option<Layer>> {
    let name = attr.string("name")?;
    if !(name.starts_with('_') || name.starts_with("KHR_")) {
        return Ok(None);
    }
    let data_type = attr.string("data_type")?;
    let (width, key) = match data_type.as_str() {
        "FLOAT" | "INT" | "INT8" | "INT16" | "INT32" | "BOOLEAN" => (1, "value"),
        "FLOAT_VECTOR" => (3, "vector"),
        "FLOAT4" => (4, "vector"),
        "FLOAT2" | "INT8_2D" | "INT16_2D" | "INT32_2D" => (2, "vector"),
        "FLOAT_COLOR" | "BYTE_COLOR" => (4, "color"),
        _ => return Ok(None),
    };
    let data = attr.ptr("data")?;
    let data = match data_type.as_str() {
        "INT" | "INT8" | "INT16" | "INT32" | "BOOLEAN" => data
            .ints(key, width)?
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        _ => data.floats(key, width)?,
    };
    Ok(Some(Layer {
        name: name.to_uppercase(),
        width,
        data,
    }))
}

/// Spread a custom attribute onto loops: point data follows vertices, corner data is already
/// per loop, and face data is repeated across every corner of its polygon.
fn custom(mesh: R, attr: R, loops: usize, vertices: usize) -> Result<Option<Attribute>> {
    let Some(layer) = layer(attr)? else {
        return Ok(None);
    };
    let (domain, data) = (attr.string("domain")?, layer.data);
    let data = match domain.as_str() {
        "POINT" => {
            if data.len() != vertices * layer.width {
                return Ok(None);
            }
            return Ok(Some(Attribute {
                name: layer.name,
                width: layer.width,
                data,
                point: true,
            }));
        }
        "CORNER" => {
            if data.len() != loops * layer.width {
                return Ok(None);
            }
            data
        }
        "FACE" => {
            let polygons = mesh.ptr("polygons")?;
            let starts = polygons.ints("loop_start", 1)?;
            let totals = polygons.ints("loop_total", 1)?;
            if data.len() != starts.len() * layer.width {
                return Ok(None);
            }
            let mut out = vec![0.; loops * layer.width];
            for (face, (&start, &total)) in starts.iter().zip(&totals).enumerate() {
                for loop_ in start as usize..(start + total) as usize {
                    out[loop_ * layer.width..(loop_ + 1) * layer.width]
                        .copy_from_slice(&data[face * layer.width..(face + 1) * layer.width]);
                }
            }
            out
        }
        _ => return Ok(None),
    };
    Ok(Some(Attribute {
        name: layer.name,
        width: layer.width,
        data,
        point: false,
    }))
}

/// Names of the vertex colors read by the mesh's materials.
fn used_colors(mesh: R) -> Result<Vec<String>> {
    let mut names = vec![];
    for mat in mesh.ptr("materials")?.items()? {
        let Some(tree) = mat.opt("node_tree").ok().flatten() else {
            continue;
        };
        for node in super::material::color_nodes(tree) {
            if !matches!(node.string("type")?.as_str(), "VERTEX_COLOR" | "ATTRIBUTE")
                || !node
                    .ptr("outputs")?
                    .items()?
                    .iter()
                    .any(|s| s.boolean("is_linked").unwrap_or(false))
            {
                continue;
            }
            let name = match node.string("type")?.as_str() {
                "VERTEX_COLOR" => node.string("layer_name")?,
                "ATTRIBUTE" => node.string("attribute_name")?,
                _ => continue,
            };
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    Ok(names)
}

fn colors(doc: &Doc, mesh: R, slots: usize) -> Result<Vec<Attribute>> {
    let layers = mesh.ptr("color_attributes")?;
    let mode = doc.setting("export_vertex_color", "MATERIAL");
    if mode == "NONE" {
        return Ok(vec![]);
    }
    let mut names = match mode.as_str() {
        "ACTIVE" => {
            let index = layers.int("render_color_index")?;
            if index >= 0 && (index as usize) < layers.len()? {
                vec![layers.at(index as usize)?.string("name")?]
            } else {
                vec![]
            }
        }
        "NAME" => {
            let name = doc.setting("export_vertex_color_name", "Color");
            layers.named(&name)?.map(|_| vec![name]).unwrap_or_default()
        }
        _ if slots == 0 => {
            let index = layers.int("render_color_index")?;
            if doc.opt("export_active_vertex_color_when_no_material", true)
                && index >= 0
                && (index as usize) < layers.len()?
            {
                vec![layers.at(index as usize)?.string("name")?]
            } else {
                vec![]
            }
        }
        _ => used_colors(mesh)?,
    };
    if names.iter().any(String::is_empty)
        && let Some(active) = layers.opt("active_color")?
    {
        let active = active.string("name")?;
        for name in &mut names {
            if name.is_empty() {
                name.clone_from(&active);
            }
        }
    }
    if slots == 0 && !doc.opt("export_active_vertex_color_when_no_material", true) {
        return Ok(vec![]);
    }
    let white = names.is_empty()
        && mode == "MATERIAL"
        && slots > 0
        && layers.len()? > 0
        && doc.opt("export_all_vertex_colors", true);
    if doc.opt("export_all_vertex_colors", true) {
        for layer in layers.items()? {
            let name = layer.string("name")?;
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    let mut chosen = vec![];
    if white {
        chosen.push(Attribute {
            name: String::new(),
            width: 4,
            data: vec![1.; mesh.ptr("vertices")?.len()? * 4],
            point: true,
        });
    }
    for name in names {
        if let Some(layer) = layers.named(&name)? {
            chosen.push(Attribute {
                name: layer.string("name")?,
                width: 4,
                data: layer.ptr("data")?.floats("color", 4)?,
                point: layer.string("domain")? == "POINT",
            });
        }
    }
    for (i, attr) in chosen.iter_mut().enumerate() {
        attr.name = format!("COLOR_{i}");
    }
    Ok(chosen)
}

fn attributes(
    doc: &mut Doc,
    mesh: R,
    vertices: usize,
    loops: usize,
    slots: usize,
) -> Result<Vec<Attribute>> {
    let mut attrs = vec![];
    if doc.opt("export_attributes", false) {
        for attr in mesh.ptr("attributes")?.items()? {
            if attr.string("domain")? == "EDGE" {
                continue;
            }
            if let Some(attr) = custom(mesh, attr, loops, vertices)?
                && !attrs.iter().any(|a: &Attribute| a.name == attr.name)
            {
                attrs.push(attr);
            }
        }
    }
    attrs.push(Attribute {
        name: "POSITION".into(),
        width: 3,
        data: xyz(mesh.ptr("vertices")?.floats("co", 3)?, false),
        point: true,
    });
    let normals = doc.opt("export_normals", true);
    if normals {
        let mut data = xyz(mesh.ptr("corner_normals")?.floats("vector", 3)?, true);
        for v in data.as_chunks_mut::<3>().0 {
            let normal = Vec3::from_slice(v).try_normalize().unwrap_or(Vec3::Y);
            v.copy_from_slice(&normal.to_array());
        }
        attrs.push(Attribute {
            name: "NORMAL".into(),
            width: 3,
            data,
            point: false,
        });
    }
    if doc.opt("export_texcoords", true) {
        for (i, uv) in mesh.ptr("uv_layers")?.items()?.into_iter().enumerate() {
            let mut data = uv.ptr("uv")?.floats("vector", 2)?;
            if data.is_empty()
                && loops != 0
                && let Some(attr) = mesh.ptr("attributes")?.named(&uv.string("name")?)?
            {
                data = attr.ptr("data")?.floats("vector", 2)?;
            }
            if data.is_empty() && loops != 0 {
                continue;
            }
            for v in data.iter_mut().skip(1).step_by(2) {
                *v = 1. - *v;
            }
            attrs.push(Attribute {
                name: format!("TEXCOORD_{i}"),
                width: 2,
                data,
                point: false,
            });
        }
    }
    // A vector attribute explicitly feeding an image's UV input is an
    // additional texture coordinate set even when custom attributes are off.
    if doc.opt("export_texcoords", true) {
        for mat in mesh.ptr("materials")?.items()? {
            let Some(tree) = mat.opt("node_tree").ok().flatten() else {
                continue;
            };
            for node in tree.ptr("nodes")?.items()? {
                if node.string("type")? != "ATTRIBUTE" {
                    continue;
                }
                let name = node.string("attribute_name")?;
                if doc.uv_names.contains(&name) {
                    continue;
                }
                let Some(attr) = mesh.ptr("attributes")?.named(&name)? else {
                    continue;
                };
                if attr.string("data_type")? != "FLOAT_VECTOR" || attr.string("domain")? != "CORNER"
                {
                    continue;
                }
                let data = attr
                    .ptr("data")?
                    .floats("vector", 3)?
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|v| [v[0], 1. - v[1]])
                    .collect();
                attrs.push(Attribute {
                    name: format!("TEXCOORD_{}", doc.uv_names.len()),
                    width: 2,
                    data,
                    point: false,
                });
                doc.uv_names.push(name);
            }
        }
    }
    if normals && doc.opt("export_tangents", false) && mesh.ptr("uv_layers")?.len()? > 0 {
        match mesh.invoke("calc_tangents") {
            Ok(()) => {
                let loops = mesh.ptr("loops")?;
                let tangents = xyz(loops.floats("tangent", 3)?, true);
                let signs = loops.floats("bitangent_sign", 1)?;
                attrs.push(Attribute {
                    name: "TANGENT".into(),
                    width: 4,
                    data: tangents
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(signs)
                        .flat_map(|(v, s)| [v[0], v[1], v[2], s.signum()])
                        .collect(),
                    point: false,
                });
            }
            Err(e) => doc
                .warnings
                .push(format!("{}: omitted tangents: {e}", mesh.string("name")?)),
        }
    }
    attrs.extend(colors(doc, mesh, slots)?);
    Ok(attrs)
}

/// numpy's structured unique sorts by each 4-byte field as a little-endian integer, so the
/// glTF vertex table is ordered by vertex index and then by the other corner attributes.
fn unique(
    rows: &[(usize, usize)],
    attrs: &[Attribute],
    morphs: &[Morph],
    point: bool,
) -> (Vec<(usize, usize)>, Vec<u32>) {
    let mut keys = vec![];
    let mut seen = HashMap::new();
    let mut dots: Vec<(usize, usize)> = vec![];
    let mut inverse = Vec::with_capacity(rows.len());
    for &(v, c) in rows {
        let mut key = vec![v as u32];
        for a in attrs.iter().filter(|a| a.point == point) {
            let start = if a.point { v } else { c } * a.width;
            for &x in &a.data[start..start + a.width] {
                key.push(if x == 0. { 0 } else { x.to_bits() });
            }
        }
        if !point {
            for morph in morphs {
                key.extend(morph.normals[c].map(f32::to_bits));
            }
        }
        let index = if let Some(&index) = seen.get(&key) {
            index
        } else {
            let index = dots.len() as u32;
            dots.push((v, c));
            seen.insert(key.clone(), index);
            keys.push(key);
            index
        };
        inverse.push(index);
    }
    let mut order: Vec<u32> = (0..dots.len() as u32).collect();
    order.sort_by(|&a, &b| keys[a as usize].cmp(&keys[b as usize]));
    let mut remap = vec![0u32; dots.len()];
    let mut sorted = Vec::with_capacity(dots.len());
    for (new, &old) in order.iter().enumerate() {
        remap[old as usize] = new as u32;
        sorted.push(dots[old as usize]);
    }
    for index in &mut inverse {
        *index = remap[*index as usize];
    }
    (sorted, inverse)
}

fn transform(attrs: &mut [Attribute], bind: glam::Mat4, normal: glam::Mat4) {
    for a in attrs {
        for v in a.data.chunks_exact_mut(a.width) {
            let transformed = match a.name.as_str() {
                "POSITION" => bind.transform_point3(Vec3::from_slice(v)),
                "NORMAL" | "TANGENT" => normal
                    .transform_vector3(Vec3::from_slice(v))
                    .normalize_or_zero(),
                _ => continue,
            };
            v[..3].copy_from_slice(&transformed.to_array());
        }
    }
}

fn primitive(
    doc: &mut Doc,
    attrs: &[Attribute],
    vertices: &[(usize, usize)],
    indices: &[u32],
    skin: Option<&Weights>,
    point_only: bool,
    alpha: bool,
) -> Result<Value> {
    let mut primitive = json!({"attributes":{}});
    for a in attrs.iter().filter(|a| !point_only || a.point) {
        let mut data = Vec::with_capacity(vertices.len() * a.width);
        for &(v, c) in vertices {
            let start = if a.point { v } else { c } * a.width;
            data.extend_from_slice(&a.data[start..start + a.width]);
        }
        if let Some(tile) = doc.tile
            && a.name == format!("TEXCOORD_{}", doc.active_uv)
        {
            for uv in data.as_chunks_mut::<2>().0 {
                uv[0] -= ((tile - 1001) % 10) as f32;
                uv[1] += ((tile - 1001) / 10) as f32;
            }
        }
        let mut width = a.width;
        if !alpha
            && a.name == "COLOR_0"
            && width == 4
            && data.as_chunks::<4>().0.iter().all(|v| v[3] == 1.)
        {
            data = data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|v| [v[0], v[1], v[2]])
                .collect();
            width = 3;
        }
        let kind = match width {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            _ => "VEC4",
        };
        let accessor = if width == 4 && a.name.starts_with("COLOR_") {
            let values = data
                .iter()
                .map(|n| (n.clamp(0., 1.) * 65535.).round() as u16)
                .collect::<Vec<_>>();
            let id = doc.joints(&values)?;
            doc.root["accessors"][id]["normalized"] = json!(true);
            id
        } else {
            doc.floats(kind, &data, a.name == "POSITION", true)?
        };
        primitive["attributes"][&a.name] = json!(accessor);
    }
    if let Some(s) = skin {
        for set in 0..s.sets {
            let mut joints = Vec::with_capacity(vertices.len() * 4);
            let mut weights = Vec::with_capacity(vertices.len() * 4);
            for &(v, _) in vertices {
                for i in 0..4 {
                    let (j, w) = s.influences[v]
                        .get(set * 4 + i)
                        .copied()
                        .unwrap_or_default();
                    joints.push(j);
                    weights.push(w);
                }
            }
            primitive["attributes"][format!("JOINTS_{set}")] = json!(doc.joint_indices(&joints)?);
            primitive["attributes"][format!("WEIGHTS_{set}")] =
                json!(doc.floats("VEC4", &weights, false, true)?);
        }
    }
    if !indices.is_empty() {
        primitive["indices"] = json!(doc.indices(indices)?);
    }
    Ok(primitive)
}

pub(super) fn write(
    doc: &mut Doc,
    ob: R,
    mesh: R,
    skin: Option<&Weights>,
    morphs: &[Morph],
) -> Result<Option<usize>> {
    let slots = ob.ptr("material_slots")?;
    doc.uv_names = mesh
        .ptr("uv_layers")?
        .items()?
        .into_iter()
        .map(|r| r.string("name"))
        .collect::<Result<_>>()?;
    doc.active_uv = mesh
        .ptr("uv_layers")?
        .items()?
        .iter()
        .position(|r| r.boolean("active_render").unwrap_or(false))
        .unwrap_or(0);
    let key = if skin.is_none()
        && morphs.is_empty()
        && ob.string("type")? == "MESH"
        && (!doc.opt("export_apply", false) || ob.ptr("modifiers")?.len()? == 0)
    {
        let materials = slots
            .items()?
            .iter()
            .map(|slot| slot.opt("material").map(|m| m.map_or(0, |r| r.0.to_bits())))
            .collect::<Result<Vec<_>>>()?;
        let key = (ob.ptr("data")?.0.to_bits(), materials);
        if let Some(&index) = doc.meshes.get(&key) {
            return Ok(Some(index));
        }
        // Object-level overrides on a shared datablock reuse its attributes.
        if key.1.len() == 1
            && mesh.ptr("color_attributes")?.len()? == 0
            && !doc.opt("export_draco_mesh_compression_enable", false)
            && let Some((_, &index)) = doc
                .meshes
                .iter()
                .find(|(other, _)| other.0 == key.0 && other.1.len() == 1)
        {
            let mut copy = doc.root["meshes"][index].clone();
            if let Some(mat) = slots.at(0)?.opt("material")? {
                let m = material::write(doc, mat)?;
                for p in copy["primitives"].as_array_mut().unwrap() {
                    p["material"] = json!(m);
                }
            } else {
                for p in copy["primitives"].as_array_mut().unwrap() {
                    p.as_object_mut().unwrap().remove("material");
                }
            }
            let index = doc.push("meshes", copy);
            doc.meshes.insert(key, index);
            return Ok(Some(index));
        }
        Some(key)
    } else {
        None
    };
    mesh.invoke("calc_loop_triangles")?;
    let loops = mesh.ptr("loops")?.ints("vertex_index", 1)?;
    let vertices = mesh.ptr("vertices")?.len()?;
    let mut attrs = attributes(doc, mesh, vertices, loops.len(), slots.len()?)?;
    let primary = attrs.iter().position(|a| a.name == "COLOR_0");
    // A skinned mesh node carries no local transform. Put its geometry
    // in world space so skinning starts from the same bind pose as Blender.
    let bind = if skin.is_some() {
        super::yup(ob.matrix("matrix_world")?)
    } else {
        glam::Mat4::IDENTITY
    };
    let normal_matrix = super::skin::inverse(bind).transpose();
    if skin.is_some() {
        transform(&mut attrs, bind, normal_matrix);
    }
    if loops.iter().any(|&v| v as usize >= vertices)
        || attrs
            .iter()
            .any(|a| a.data.len() != a.width * if a.point { vertices } else { loops.len() })
        || morphs
            .iter()
            .any(|m| m.delta.len() != vertices || m.normals.len() != loops.len())
        || skin.is_some_and(|s| s.influences.len() != vertices)
    {
        return Err(format!(
            "{}: {vertices} vertices, {} loops, {:?} attributes",
            ob.string("name")?,
            loops.len(),
            attrs
                .iter()
                .map(|a| (&a.name, a.point, a.width, a.data.len()))
                .collect::<Vec<_>>()
        ));
    }
    let tris = mesh.ptr("loop_triangles")?;
    let corners = tris.ints("loops", 3)?;
    if corners.iter().any(|&c| c as usize >= loops.len()) {
        return Err(format!(
            "{}: {vertices} vertices, {} loops, {:?} attributes",
            ob.string("name")?,
            loops.len(),
            attrs
                .iter()
                .map(|a| (&a.name, a.point, a.width, a.data.len()))
                .collect::<Vec<_>>()
        ));
    }
    let materials = tris.ints("material_index", 1)?;
    let mode = doc.setting("export_materials", "EXPORT");
    let mut tiled = Vec::new();
    for slot in slots.items()? {
        if let Some(mat) = slot.opt("material")?
            && let Some(tree) = mat.opt("node_tree")?
        {
            tiled.push(tree.ptr("nodes")?.items()?.iter().any(|node| {
                node.opt("image")
                    .ok()
                    .flatten()
                    .is_some_and(|image| image.string("source").as_deref() == Ok("TILED"))
            }));
        } else {
            tiled.push(false);
        }
    }
    let uv = attrs
        .iter()
        .find(|a| a.name == format!("TEXCOORD_{}", doc.active_uv));
    let mut groups = BTreeMap::<(i64, Option<i32>), Vec<usize>>::new();
    for (tri, slot) in corners.as_chunks::<3>().0.iter().zip(materials) {
        let slot = if mode == "NONE" { -1 } else { slot as i64 };
        let tile = if tiled.get(slot as usize) == Some(&true)
            && let Some(uv) = uv
        {
            // A corner on a tile boundary belongs to the face's tile.
            let u = tri.iter().map(|&c| uv.data[2 * c as usize]).sum::<f32>() / 3.;
            let v = tri
                .iter()
                .map(|&c| 1. - uv.data[2 * c as usize + 1])
                .sum::<f32>()
                / 3.;
            if !(0.0..10.).contains(&u) || !(0.0..100.).contains(&v) {
                return Err("UV outside UDIM range".into());
            }
            Some(1001 + (u.floor() as i32) + 10 * (v.floor() as i32))
        } else {
            None
        };
        groups
            .entry((slot, tile))
            .or_default()
            .extend(tri.iter().map(|&c| c as usize));
    }
    let mut primitives = vec![];
    for ((slot, tile), corner_ids) in groups {
        doc.tile = tile;
        if corner_ids.is_empty() {
            continue;
        }
        let rows: Vec<_> = corner_ids.iter().map(|&c| (loops[c] as usize, c)).collect();
        let (dots, indices) = unique(&rows, &attrs, morphs, false);
        // A shared color layer must not tint primitives whose material
        // does not read it: glTF always multiplies baseColor by COLOR_0.
        let mut saved = None;
        if let Some(i) = primary
            && doc.setting("export_vertex_color", "MATERIAL") == "MATERIAL"
            && slot >= 0
            && (slot as usize) < slots.len()?
            && let Some(mat) = slots.at(slot as usize)?.opt("material")?
            && let Some(tree) = mat.opt("node_tree")?
            && super::material::color_nodes(tree).is_empty()
        {
            let data = &mut attrs[i].data;
            saved = Some((i, std::mem::replace(data, vec![1.; data.len()])));
        }
        let alpha = primary.is_some()
            && slot >= 0
            && (slot as usize) < slots.len()?
            && slots
                .at(slot as usize)?
                .opt("material")?
                .and_then(|m| m.opt("node_tree").ok().flatten())
                .is_some_and(|t| {
                    super::material::color_nodes(t).into_iter().any(|n| {
                        n.ptr("outputs")
                            .and_then(|c| c.named("Alpha"))
                            .ok()
                            .flatten()
                            .is_some_and(|s| s.boolean("is_linked").unwrap_or(false))
                    })
                });
        let mut prim = primitive(doc, &attrs, &dots, &indices, skin, false, alpha)?;
        if let Some((i, data)) = saved {
            attrs[i].data = data;
        }
        if mode != "NONE" && mode != "PLACEHOLDER" {
            super::variants::export(doc, ob.ptr("data")?, slot as usize, &mut prim)?;
            let mat =
                if slot >= 0 && (slot as usize) < slots.len()? && !doc.opt("export_gn_mesh", false)
                {
                    slots.at(slot as usize)?.opt("material")?
                } else {
                    let mats = mesh.ptr("materials")?;
                    if slot >= 0 && (slot as usize) < mats.len()? {
                        mats.at(slot as usize).ok()
                    } else {
                        None
                    }
                };
            if let Some(mat) = mat {
                prim["material"] = json!(material::write(doc, mat)?);
            }
        }
        if !morphs.is_empty() {
            let mut targets = vec![];
            for m in morphs {
                let delta: Vec<_> = dots
                    .iter()
                    .flat_map(|&(v, _)| {
                        bind.transform_vector3(Vec3::from_array(m.delta[v]))
                            .to_array()
                    })
                    .collect();
                let normals: Vec<_> = dots
                    .iter()
                    .flat_map(|&(_, c)| {
                        normal_matrix
                            .transform_vector3(Vec3::from_array(m.normals[c]))
                            .to_array()
                    })
                    .collect();
                targets.push(json!({"POSITION":doc.deltas(&delta,true)?,"NORMAL":doc.deltas(&normals,false)?}));
            }
            prim["targets"] = Value::Array(targets);
        }
        primitives.push(prim);
    }
    doc.tile = None;
    let edges = mesh.ptr("edges")?;
    let edge_verts = if doc.opt("use_mesh_edges", false) || doc.opt("use_mesh_vertices", false) {
        edges.ints("vertices", 2)?
    } else {
        vec![]
    };
    if doc.opt("use_mesh_edges", false) {
        let loose = edges
            .items()?
            .iter()
            .enumerate()
            .filter(|(_, e)| e.boolean("is_loose").unwrap_or(false))
            .flat_map(|(i, _)| edge_verts[i * 2..i * 2 + 2].iter().map(|&v| v as usize))
            .collect::<Vec<_>>();
        if !loose.is_empty() {
            let rows: Vec<_> = loose.iter().map(|&v| (v, v)).collect();
            let (dots, indices) = unique(&rows, &attrs, &[], true);
            let mut prim = primitive(doc, &attrs, &dots, &indices, skin, true, false)?;
            prim["mode"] = json!(1);
            if slots.len()? > 0
                && let Some(mat) = slots.at(0)?.opt("material")?
            {
                prim["material"] = json!(material::write(doc, mat)?);
            }
            primitives.push(prim);
        }
    }
    if doc.opt("use_mesh_vertices", false) {
        let mut used = vec![false; vertices];
        for &v in &edge_verts {
            used[v as usize] = true;
        }
        let points: Vec<_> = used
            .iter()
            .enumerate()
            .filter(|(_, used)| !**used)
            .map(|(v, _)| (v, v))
            .collect();
        if !points.is_empty() {
            let (dots, _) = unique(&points, &attrs, &[], true);
            let mut prim = primitive(doc, &attrs, &dots, &[], skin, true, false)?;
            prim["mode"] = json!(0);
            if slots.len()? > 0
                && let Some(mat) = slots.at(0)?.opt("material")?
            {
                prim["material"] = json!(material::write(doc, mat)?);
            }
            primitives.push(prim);
        }
    }
    if primitives.is_empty() {
        return Ok(None);
    }
    let mut out = json!({"name":ob.ptr("data")?.string("name")?,"primitives":primitives});
    if !morphs.is_empty() {
        out["weights"] = json!(morphs.iter().map(|m| m.weight).collect::<Vec<_>>());
        out["extras"] = json!({"targetNames":morphs.iter().map(|m|&m.name).collect::<Vec<_>>()});
    }
    if doc.opt("export_extras", false)
        && let Some(extras) = super::extras::extras(doc, ob.ptr("data")?)?
    {
        for (k, v) in extras.as_object().unwrap() {
            out["extras"][k] = v.clone();
        }
    }
    let index = doc.push("meshes", out);
    if let Some(key) = key {
        doc.meshes.insert(key, index);
    }
    Ok(Some(index))
}

pub(super) fn pointcloud(doc: &mut Doc, data: R) -> Result<Option<usize>> {
    let layers = data.ptr("attributes")?;
    let mut attrs = json!({});
    if doc.opt("export_attributes", false) {
        for attr in layers.items()? {
            if let Some(a) = layer(attr)? {
                let kind = match a.width {
                    1 => "SCALAR",
                    2 => "VEC2",
                    3 => "VEC3",
                    _ => "VEC4",
                };
                attrs[attr.string("name")?] = json!(doc.floats(kind, &a.data, false, true)?);
            }
        }
    }
    let Some(positions) = layers.named("position")? else {
        return Ok(None);
    };
    let points = xyz(positions.ptr("data")?.floats("vector", 3)?, false);
    if points.is_empty() {
        return Ok(None);
    }
    attrs["POSITION"] = json!(doc.floats("VEC3", &points, true, true)?);
    if let Some(radius) = layers
        .named("radius")?
        .or(layers.named("baku_point_radius")?)
    {
        attrs["_RADIUS"] = json!(doc.floats(
            "SCALAR",
            &radius.ptr("data")?.floats("value", 1)?,
            false,
            true
        )?);
    }
    Ok(Some(doc.push(
        "meshes",
        json!({"name":data.string("name")?,"primitives":[{"mode":0,"attributes":attrs}]}),
    )))
}
