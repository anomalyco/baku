//! Packed little-endian wire formats for bulk mesh instance clouds
//! (`BAINST01`) and native point clouds (`BAPCLD02`), plus lowering of
//! `PointCloud` datablocks into those assets.

use super::{key, override_geometry_key};
use crate::dom::NativeEngine;
use anyhow::Result;
use ba_blend::scene::Object;
use ba_blend::scene::ObjectType;
use ba_blend::strands::{PointAttrValues, read_pointcloud_data};
use ba_blend::{Blend, Value};
use ba_scene_graph::{Id, MaterialGraph, Scene, wire};
use std::collections::{BTreeMap, HashMap, HashSet};

type MeshBindings = HashMap<u64, BTreeMap<Id, Vec<Id>>>;

pub(crate) struct DecodedAttr<'a> {
    #[allow(dead_code)]
    pub name: &'a str,
    #[allow(dead_code)]
    pub components: u32,
    #[allow(dead_code)]
    pub values_le: &'a [u8],
}

pub(crate) struct DecodedInstanceCloud<'a> {
    #[allow(dead_code)]
    pub entity: Id,
    #[allow(dead_code)]
    pub geometry: Id,
    #[allow(dead_code)]
    pub flags: u32,
    #[allow(dead_code)]
    pub count: usize,
    #[allow(dead_code)]
    pub transforms_le: &'a [u8],
    #[allow(dead_code)]
    pub random_ids_le: Option<&'a [u8]>,
    #[allow(dead_code)]
    pub colors_le: Option<&'a [u8]>,
    #[allow(dead_code)]
    pub velocities_le: Option<&'a [u8]>,
    #[allow(dead_code)]
    pub attrs: Vec<DecodedAttr<'a>>,
}

pub(crate) struct DecodedPointCloud<'a> {
    #[allow(dead_code)]
    pub entity: Id,
    pub material: Id,
    #[allow(dead_code)]
    pub flags: u32,
    pub count: usize,
    pub points_le: &'a [u8],
    #[allow(dead_code)]
    pub random_le: Option<&'a [u8]>,
    #[allow(dead_code)]
    pub attrs: Vec<DecodedAttr<'a>>,
}

fn take<'a>(cursor: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    if cursor.len() < len {
        return None;
    }
    let (head, tail) = cursor.split_at(len);
    *cursor = tail;
    Some(head)
}

fn take_u32(cursor: &mut &[u8]) -> Option<u32> {
    let raw: [u8; 4] = take(cursor, 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn floats_finite(bytes: &[u8]) -> bool {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|chunk| f32::from_le_bytes(*chunk).is_finite())
}

fn points_valid(bytes: &[u8]) -> bool {
    bytes.as_chunks::<16>().0.iter().all(|row| {
        let x = f32::from_le_bytes(row[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(row[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(row[8..12].try_into().unwrap());
        let radius = f32::from_le_bytes(row[12..16].try_into().unwrap());
        x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite() && radius >= 0.0
    })
}

fn decode_attrs<'a>(
    cursor: &mut &'a [u8],
    count: usize,
    attr_count: usize,
) -> Option<Vec<DecodedAttr<'a>>> {
    let mut attrs = Vec::new();
    for _ in 0..attr_count {
        let name_len = take_u32(cursor)? as usize;
        if name_len == 0 {
            return None;
        }
        let name_bytes = take(cursor, name_len)?;
        let name = std::str::from_utf8(name_bytes).ok()?;
        let components = take_u32(cursor)?;
        if !matches!(components, 1 | 3 | 4) {
            return None;
        }
        let values_len = count.checked_mul(components as usize)?.checked_mul(4)?;
        let values_le = take(cursor, values_len)?;
        if !floats_finite(values_le) {
            return None;
        }
        attrs.push(DecodedAttr {
            name,
            components,
            values_le,
        });
    }
    Some(attrs)
}

#[allow(dead_code)]
pub(crate) fn decode_bainst01(data: &[u8]) -> Option<DecodedInstanceCloud<'_>> {
    if !data.starts_with(b"BAINST01") {
        return None;
    }
    let mut rest = data.get(8..)?;
    let entity: Id = take(&mut rest, 16)?.try_into().ok()?;
    let geometry: Id = take(&mut rest, 16)?.try_into().ok()?;
    let flags = take_u32(&mut rest)?;
    if flags & !0xF != 0 {
        return None;
    }
    let count = take_u32(&mut rest)?;
    if count == 0 || count > i32::MAX as u32 {
        return None;
    }
    let count = count as usize;
    let transforms_le = take(&mut rest, count.checked_mul(48)?)?;
    if !floats_finite(transforms_le) {
        return None;
    }
    let random_ids_le = if flags & 1 != 0 {
        Some(take(&mut rest, count.checked_mul(4)?)?)
    } else {
        None
    };
    let colors_le = if flags & 2 != 0 {
        let bytes = take(&mut rest, count.checked_mul(16)?)?;
        if !floats_finite(bytes) {
            return None;
        }
        Some(bytes)
    } else {
        None
    };
    let velocities_le = if flags & 4 != 0 {
        let bytes = take(&mut rest, count.checked_mul(12)?)?;
        if !floats_finite(bytes) {
            return None;
        }
        Some(bytes)
    } else {
        None
    };
    let attrs = if flags & 8 != 0 {
        let attr_count = take_u32(&mut rest)? as usize;
        decode_attrs(&mut rest, count, attr_count)?
    } else {
        Vec::new()
    };
    if !rest.is_empty() {
        return None;
    }
    Some(DecodedInstanceCloud {
        entity,
        geometry,
        flags,
        count,
        transforms_le,
        random_ids_le,
        colors_le,
        velocities_le,
        attrs,
    })
}

pub(crate) fn decode_bapcld02(data: &[u8]) -> Option<DecodedPointCloud<'_>> {
    if !data.starts_with(b"BAPCLD02") {
        return None;
    }
    let mut rest = data.get(8..)?;
    let entity: Id = take(&mut rest, 16)?.try_into().ok()?;
    let material: Id = take(&mut rest, 16)?.try_into().ok()?;
    let flags = take_u32(&mut rest)?;
    if flags & !0x3 != 0 {
        return None;
    }
    let count = take_u32(&mut rest)?;
    if count == 0 || count > i32::MAX as u32 {
        return None;
    }
    let count = count as usize;
    let points_le = take(&mut rest, count.checked_mul(16)?)?;
    if !points_valid(points_le) {
        return None;
    }
    let random_le = if flags & 2 != 0 {
        let bytes = take(&mut rest, count.checked_mul(4)?)?;
        if !floats_finite(bytes) {
            return None;
        }
        Some(bytes)
    } else {
        None
    };
    let attr_count = take_u32(&mut rest)? as usize;
    let attrs = decode_attrs(&mut rest, count, attr_count)?;
    if !rest.is_empty() {
        return None;
    }
    Some(DecodedPointCloud {
        entity,
        material,
        flags,
        count,
        points_le,
        random_le,
        attrs,
    })
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    // BSG1 requires canonical +0.0 (rejects 0x8000_0000 negative zero).
    let canonical = if value == 0.0 { 0.0 } else { value };
    out.extend_from_slice(&canonical.to_le_bytes());
}

fn attrs_validate(attrs: &[(&str, u32, &[f32])], count: usize) -> Option<usize> {
    let mut len = 4usize;
    for &(name, components, values) in attrs {
        if name.is_empty() || name.contains('\0') || !matches!(components, 1 | 3 | 4) {
            return None;
        }
        let name_len = u32::try_from(name.len()).ok()?;
        let expected = count.checked_mul(components as usize)?;
        if values.len() != expected || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        len = len
            .checked_add(4)?
            .checked_add(name_len as usize)?
            .checked_add(4)?
            .checked_add(expected.checked_mul(4)?)?;
    }
    Some(len)
}

fn write_attrs(out: &mut Vec<u8>, attrs: &[(&str, u32, &[f32])]) {
    out.extend_from_slice(&(attrs.len() as u32).to_le_bytes());
    for &(name, components, values) in attrs {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&components.to_le_bytes());
        for &value in values {
            push_f32(out, value);
        }
    }
}

pub(crate) fn encode_bainst01(
    entity: Id,
    geometry: Id,
    transforms: &[[f32; 12]],
    random_ids: Option<&[u32]>,
    colors: Option<&[[f32; 4]]>,
    velocities: Option<&[[f32; 3]]>,
    attrs: &[(&str, u32, &[f32])],
) -> Option<Vec<u8>> {
    let count = transforms.len();
    if count == 0 || count > i32::MAX as usize {
        return None;
    }
    if random_ids.is_some_and(|ids| ids.len() != count)
        || colors.is_some_and(|colors| colors.len() != count)
        || velocities.is_some_and(|velocities| velocities.len() != count)
    {
        return None;
    }
    if transforms
        .iter()
        .any(|transform| transform.iter().any(|value| !value.is_finite()))
    {
        return None;
    }
    if colors.is_some_and(|colors| {
        colors
            .iter()
            .any(|color| color.iter().any(|value| !value.is_finite()))
    }) || velocities.is_some_and(|velocities| {
        velocities
            .iter()
            .any(|velocity| velocity.iter().any(|value| !value.is_finite()))
    }) {
        return None;
    }
    let mut flags = 0u32;
    if random_ids.is_some() {
        flags |= 1;
    }
    if colors.is_some() {
        flags |= 2;
    }
    if velocities.is_some() {
        flags |= 4;
    }
    let attrs_len = if attrs.is_empty() {
        0
    } else {
        flags |= 8;
        attrs_validate(attrs, count)?
    };
    let mut total = 48usize;
    total = total.checked_add(count.checked_mul(48)?)?;
    if flags & 1 != 0 {
        total = total.checked_add(count.checked_mul(4)?)?;
    }
    if flags & 2 != 0 {
        total = total.checked_add(count.checked_mul(16)?)?;
    }
    if flags & 4 != 0 {
        total = total.checked_add(count.checked_mul(12)?)?;
    }
    total = total.checked_add(attrs_len)?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"BAINST01");
    out.extend_from_slice(&entity);
    out.extend_from_slice(&geometry);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for transform in transforms {
        for &value in transform {
            push_f32(&mut out, value);
        }
    }
    if let Some(ids) = random_ids {
        for &id in ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
    if let Some(colors) = colors {
        for color in colors {
            for &value in color {
                push_f32(&mut out, value);
            }
        }
    }
    if let Some(velocities) = velocities {
        for velocity in velocities {
            for &value in velocity {
                push_f32(&mut out, value);
            }
        }
    }
    if !attrs.is_empty() {
        write_attrs(&mut out, attrs);
    }
    Some(out)
}

pub(crate) fn encode_bapcld02(
    entity: Id,
    material: Id,
    world_space: bool,
    points: &[[f32; 4]],
    random: Option<&[f32]>,
    attrs: &[(&str, u32, &[f32])],
) -> Option<Vec<u8>> {
    let count = points.len();
    if count == 0 || count > i32::MAX as usize {
        return None;
    }
    if random.is_some_and(|random| random.len() != count) {
        return None;
    }
    if points
        .iter()
        .any(|point| point.iter().any(|value| !value.is_finite()) || point[3] < 0.0)
    {
        return None;
    }
    if random.is_some_and(|random| random.iter().any(|value| !value.is_finite())) {
        return None;
    }
    let attrs_len = attrs_validate(attrs, count)?;
    let mut flags = 0u32;
    if world_space {
        flags |= 1;
    }
    if random.is_some() {
        flags |= 2;
    }
    let mut total = 48usize;
    total = total.checked_add(count.checked_mul(16)?)?;
    if flags & 2 != 0 {
        total = total.checked_add(count.checked_mul(4)?)?;
    }
    total = total.checked_add(attrs_len)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"BAPCLD02");
    out.extend_from_slice(&entity);
    out.extend_from_slice(&material);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for point in points {
        for &value in point {
            push_f32(&mut out, value);
        }
    }
    if let Some(random) = random {
        for &value in random {
            push_f32(&mut out, value);
        }
    }
    write_attrs(&mut out, attrs);
    Some(out)
}

/// Read an `IDP_STRING` ID property (UTF-8 or byte subtype) directly from
/// SDNA without JSON. Cycles in the property list are bounded by `Value::list`.
pub(crate) fn read_idprop_str(id: Value<'_>, key: &str) -> Option<String> {
    if id.field("id.properties").is_none()
        && id.field("id_properties").is_none()
        && id.field("properties").is_none()
        && id.field("prop").is_none()
    {
        return None;
    }
    let root = ["id.properties", "id_properties", "properties", "prop"]
        .into_iter()
        .find_map(|path| id.follow(path))?;
    if root.ty() != "IDProperty" || root.int("type") != 6 {
        return None;
    }
    for child in root.list("data.group") {
        if child.ty() != "IDProperty" || child.string("name") != key {
            continue;
        }
        if child.int("type") != 0 {
            return None;
        }
        let subtype = child.int("subtype");
        if subtype != 0 && subtype != 1 {
            return None;
        }
        let len = usize::try_from(child.int("len")).ok()?;
        if len == 0 {
            return Some(String::new());
        }
        let bytes = child.data("data.pointer")?;
        let slice = bytes.get(..len)?;
        let end = slice
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(slice.len());
        return std::str::from_utf8(&slice[..end]).ok().map(str::to_owned);
    }
    None
}

fn mesh_material_slots(blend: &Blend<'_>, mesh_old: u64) -> Vec<u64> {
    let Some(mesh) = blend.get(mesh_old).filter(|value| value.ty() == "Mesh") else {
        return Vec::new();
    };
    let header = blend.header();
    let raw = mesh.data("mat").unwrap_or_default();
    let total = mesh.int("totcol").max(0);
    let width = header.pointer_size;
    if !matches!(width, 4 | 8) {
        return Vec::new();
    }
    let count = usize::try_from(total).unwrap_or(0).min(raw.len() / width);
    let mut slots = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(width).take(count) {
        let material = match width {
            4 => {
                let raw: [u8; 4] = chunk.try_into().unwrap();
                u64::from(header.endian.u32(raw))
            }
            8 => {
                let raw: [u8; 8] = chunk.try_into().unwrap();
                header.endian.u64(raw)
            }
            _ => 0,
        };
        let valid = material != 0
            && blend
                .get(material)
                .is_some_and(|value| value.ty() == "Material");
        slots.push(if valid { material } else { 0 });
    }
    slots
}

fn ensure_materials(scene: &mut Scene, slots: &[Id]) {
    for &slot in slots {
        scene
            .materials
            .entry(slot)
            .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
    }
}

/// Resolve and bind the instance-cloud prototype before meshes are lowered.
/// Returns the BSG1 geometry ID the instance cloud entity should reference.
pub(crate) fn prepare_instance_cloud(
    blend: &Blend<'_>,
    namespace: Id,
    scene: &mut Scene,
    objects: &[Object],
    membership: Option<&HashSet<u64>>,
    bindings: &mut MeshBindings,
    object: &Object,
) -> Option<Id> {
    let pt = blend
        .get(object.data)
        .filter(|value| value.ty() == "PointCloud")?;
    let proto_name =
        read_idprop_str(pt, NativeEngine::INSTANCE_PROTO_PROP).filter(|name| !name.is_empty())?;
    let mesh_name = read_idprop_str(pt, NativeEngine::INSTANCE_MESH_PROP);
    let instance_slots: Vec<Id> = object
        .material_slots
        .iter()
        .map(|slot| key(namespace, b"MA", slot.material))
        .collect();

    if let Some(proto) = objects.iter().find(|proto| {
        proto.name == proto_name
            && proto.ty == ObjectType::Mesh
            && proto.data != 0
            && blend
                .get(proto.data)
                .is_some_and(|value| value.ty() == "Mesh")
    }) {
        let mut slots: Vec<Id> = proto
            .material_slots
            .iter()
            .map(|slot| key(namespace, b"MA", slot.material))
            .collect();
        if slots.is_empty() {
            slots.push(key(namespace, b"MA", 0));
        }
        ensure_materials(scene, &slots);
        if membership.is_none_or(|ids| ids.contains(&proto.old)) {
            if !instance_slots.is_empty() {
                ensure_materials(scene, &instance_slots);
                let geometry = override_geometry_key(namespace, proto.data, &instance_slots);
                bindings
                    .entry(proto.data)
                    .or_default()
                    .entry(geometry)
                    .or_insert(instance_slots);
                return Some(geometry);
            }
            return Some(
                if proto.modifiers.iter().any(|modifier| modifier.show_render) {
                    key(namespace, b"evaluated", proto.old)
                } else if proto
                    .material_slots
                    .iter()
                    .any(|slot| slot.linked_to_object)
                {
                    override_geometry_key(namespace, proto.data, &slots)
                } else {
                    key(namespace, b"ME", proto.data)
                },
            );
        }
        let base = if proto
            .material_slots
            .iter()
            .any(|slot| slot.linked_to_object)
        {
            override_geometry_key(namespace, proto.data, &slots)
        } else {
            key(namespace, b"ME", proto.data)
        };
        if !instance_slots.is_empty() {
            ensure_materials(scene, &instance_slots);
            let geometry = override_geometry_key(namespace, proto.data, &instance_slots);
            bindings
                .entry(proto.data)
                .or_default()
                .entry(geometry)
                .or_insert(instance_slots);
            return Some(geometry);
        }
        bindings
            .entry(proto.data)
            .or_default()
            .entry(base)
            .or_insert(slots);
        return Some(base);
    }

    let mesh_name = mesh_name.filter(|name| !name.is_empty())?;
    let mesh = blend.ids("ME").find(|value| value.id_name() == mesh_name)?;
    let mesh_old = mesh.old();
    let mut slots: Vec<Id> = mesh_material_slots(blend, mesh_old)
        .into_iter()
        .map(|material| key(namespace, b"MA", material))
        .collect();
    if slots.is_empty() {
        slots.push(key(namespace, b"MA", 0));
    }
    ensure_materials(scene, &slots);
    if !instance_slots.is_empty() {
        ensure_materials(scene, &instance_slots);
        let geometry = override_geometry_key(namespace, mesh_old, &instance_slots);
        bindings
            .entry(mesh_old)
            .or_default()
            .entry(geometry)
            .or_insert(instance_slots);
        return Some(geometry);
    }
    let geometry = key(namespace, b"ME", mesh_old);
    bindings
        .entry(mesh_old)
        .or_default()
        .entry(geometry)
        .or_insert(slots);
    Some(geometry)
}

fn find_attr<'a>(
    attrs: &'a [(String, PointAttrValues)],
    name: &str,
) -> Option<&'a PointAttrValues> {
    attrs
        .iter()
        .find_map(|(attr_name, values)| (attr_name == name).then_some(values))
}

fn extra_attrs<'a>(
    attrs: &'a [(String, PointAttrValues)],
    excluded: &[&str],
) -> Vec<(&'a str, u32, &'a [f32])> {
    let mut out = Vec::new();
    for (name, values) in attrs {
        if name.starts_with('.') || excluded.contains(&name.as_str()) {
            continue;
        }
        match values {
            PointAttrValues::Float(values) => out.push((name.as_str(), 1, values.as_slice())),
            PointAttrValues::Float3(values) => {
                out.push((name.as_str(), 3, values.as_flattened()));
            }
            PointAttrValues::Float4(values) => {
                out.push((name.as_str(), 4, values.as_flattened()));
            }
            PointAttrValues::Int(_) => {}
        }
    }
    out
}

fn stage_asset(scene: &mut Scene, data: Vec<u8>) {
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene
        .assets
        .0
        .entry(hash[..16].try_into().expect("16-byte hash"))
        .or_insert(data);
}

/// Stage `BAINST01` and `BAPCLD02` assets for every point cloud object.
pub(crate) fn stage(
    blend: &Blend<'_>,
    namespace: Id,
    scene: &mut Scene,
    objects: &[Object],
) -> Result<()> {
    for object in objects {
        if object.ty != ObjectType::PointCloud {
            continue;
        }
        let Some(pt) = blend
            .get(object.data)
            .filter(|value| value.ty() == "PointCloud")
        else {
            continue;
        };
        let entity = key(namespace, b"OB", object.old);
        let Some(geometry) = scene.entities.get(&entity).map(|record| record.geometry) else {
            continue;
        };
        let proto_name =
            read_idprop_str(pt, NativeEngine::INSTANCE_PROTO_PROP).filter(|name| !name.is_empty());
        let Some(data) = read_pointcloud_data(blend, object.data) else {
            continue;
        };
        if data.count == 0 {
            continue;
        }
        if proto_name.is_some() {
            if geometry == [0; 16] {
                continue;
            }
            let Some(PointAttrValues::Float3(x_axis)) = find_attr(&data.attrs, ".baku_inst_x")
            else {
                continue;
            };
            let Some(PointAttrValues::Float3(y_axis)) = find_attr(&data.attrs, ".baku_inst_y")
            else {
                continue;
            };
            let Some(PointAttrValues::Float3(z_axis)) = find_attr(&data.attrs, ".baku_inst_z")
            else {
                continue;
            };
            let transforms: Vec<[f32; 12]> = data
                .positions
                .iter()
                .zip(x_axis)
                .zip(y_axis)
                .zip(z_axis)
                .map(|(((position, x), y), z)| {
                    [
                        x[0],
                        y[0],
                        z[0],
                        position[0],
                        x[1],
                        y[1],
                        z[1],
                        position[1],
                        x[2],
                        y[2],
                        z[2],
                        position[2],
                    ]
                })
                .collect();
            let random_ids = find_attr(&data.attrs, "random_id").and_then(|values| match values {
                PointAttrValues::Int(values) => {
                    Some(values.iter().map(|&value| value as u32).collect::<Vec<_>>())
                }
                _ => None,
            });
            let color_attr = find_attr(&data.attrs, "color");
            let colors_owned: Option<Vec<[f32; 4]>> = match color_attr {
                Some(PointAttrValues::Float3(values)) => Some(
                    values
                        .iter()
                        .map(|value| [value[0], value[1], value[2], 1.0])
                        .collect(),
                ),
                _ => None,
            };
            let colors: Option<&[[f32; 4]]> = match color_attr {
                Some(PointAttrValues::Float4(values)) => Some(values.as_slice()),
                Some(PointAttrValues::Float3(_)) => colors_owned.as_deref(),
                _ => None,
            };
            let velocities: Option<&[[f32; 3]]> = match find_attr(&data.attrs, "velocity") {
                Some(PointAttrValues::Float3(values)) => Some(values.as_slice()),
                _ => None,
            };
            let extras = extra_attrs(&data.attrs, &["position", "color", "velocity", "random_id"]);
            if let Some(bytes) = encode_bainst01(
                entity,
                geometry,
                &transforms,
                random_ids.as_deref(),
                colors,
                velocities,
                &extras,
            ) {
                stage_asset(scene, bytes);
            }
        } else {
            let material = object
                .material_slots
                .first()
                .map(|slot| key(namespace, b"MA", slot.material))
                .unwrap_or_else(|| key(namespace, b"MA", 0));
            ensure_materials(scene, &[material]);
            let points: Vec<[f32; 4]> = data
                .positions
                .iter()
                .zip(&data.radii)
                .map(|(position, &radius)| [position[0], position[1], position[2], radius.max(0.0)])
                .collect();
            let random: Option<&[f32]> = match find_attr(&data.attrs, "random") {
                Some(PointAttrValues::Float(values)) => Some(values.as_slice()),
                _ => None,
            };
            let extras = extra_attrs(&data.attrs, &["position", "radius", "random"]);
            if let Some(bytes) = encode_bapcld02(entity, material, false, &points, random, &extras)
            {
                stage_asset(scene, bytes);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(value: u8) -> Id {
        let mut out = [0u8; 16];
        out[0] = value;
        out
    }

    #[test]
    fn bainst01_roundtrips_exact_bytes() {
        let entity = id(1);
        let geometry = id(2);
        let transforms = [
            [
                1.0f32, 0.0, 0.0, 10.0, 0.0, 2.0, 0.0, 20.0, 0.0, 0.0, 3.0, 30.0,
            ],
            [
                0.0f32, 1.0, 0.0, -5.0, -1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.0, 6.0,
            ],
        ];
        let random_ids = [42u32, 7];
        let colors = [[0.1f32, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]];
        let velocities = [[1.0f32, 2.0, 3.0], [-1.0, -2.0, -3.0]];
        let weight = [0.25f32, 0.75];
        let attrs = [("weight", 1u32, weight.as_slice())];
        let bytes = encode_bainst01(
            entity,
            geometry,
            &transforms,
            Some(&random_ids),
            Some(&colors),
            Some(&velocities),
            &attrs,
        )
        .expect("encode bainst01");
        let decoded = decode_bainst01(&bytes).expect("decode bainst01");
        assert_eq!(decoded.entity, entity);
        assert_eq!(decoded.geometry, geometry);
        assert_eq!(decoded.flags, 15);
        assert_eq!(decoded.count, 2);
        let expected_transforms: Vec<u8> = transforms
            .iter()
            .flat_map(|row| row.iter().flat_map(|value| value.to_le_bytes()))
            .collect();
        assert_eq!(decoded.transforms_le, expected_transforms.as_slice());
        let expected_random: Vec<u8> = random_ids
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(decoded.random_ids_le, Some(expected_random.as_slice()));
        let expected_colors: Vec<u8> = colors
            .iter()
            .flat_map(|row| row.iter().flat_map(|value| value.to_le_bytes()))
            .collect();
        assert_eq!(decoded.colors_le, Some(expected_colors.as_slice()));
        let expected_velocities: Vec<u8> = velocities
            .iter()
            .flat_map(|row| row.iter().flat_map(|value| value.to_le_bytes()))
            .collect();
        assert_eq!(decoded.velocities_le, Some(expected_velocities.as_slice()));
        assert_eq!(decoded.attrs.len(), 1);
        assert_eq!(decoded.attrs[0].name, "weight");
        assert_eq!(decoded.attrs[0].components, 1);
        let expected_weight: Vec<u8> = weight
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(decoded.attrs[0].values_le, expected_weight.as_slice());
        // Minimal asset with no optional blocks has flags 0 and no extra bytes.
        let minimal = encode_bainst01(entity, geometry, &transforms, None, None, None, &[])
            .expect("encode minimal");
        let decoded = decode_bainst01(&minimal).expect("decode minimal");
        assert_eq!(decoded.flags, 0);
        assert!(decoded.random_ids_le.is_none());
        assert!(decoded.colors_le.is_none());
        assert!(decoded.velocities_le.is_none());
        assert!(decoded.attrs.is_empty());
    }

    #[test]
    fn bapcld02_roundtrips_exact_bytes() {
        let entity = id(3);
        let material = id(4);
        let points = [[1.0f32, 2.0, 3.0, 0.1], [-4.0, 5.0, -6.0, 0.0]];
        let random = [0.5f32, 0.25];
        let color = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5]];
        let attrs = [("color", 4u32, color.as_flattened())];
        let bytes = encode_bapcld02(entity, material, false, &points, Some(&random), &attrs)
            .expect("encode bapcld02");
        let decoded = decode_bapcld02(&bytes).expect("decode bapcld02");
        assert_eq!(decoded.entity, entity);
        assert_eq!(decoded.material, material);
        assert_eq!(decoded.flags, 2);
        assert_eq!(decoded.count, 2);
        let expected_points: Vec<u8> = points
            .iter()
            .flat_map(|row| row.iter().flat_map(|value| value.to_le_bytes()))
            .collect();
        assert_eq!(decoded.points_le, expected_points.as_slice());
        let expected_random: Vec<u8> = random
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(decoded.random_le, Some(expected_random.as_slice()));
        assert_eq!(decoded.attrs.len(), 1);
        assert_eq!(decoded.attrs[0].name, "color");
        assert_eq!(decoded.attrs[0].components, 4);
        let world = encode_bapcld02(entity, material, true, &points, None, &[])
            .expect("encode world space");
        let decoded = decode_bapcld02(&world).expect("decode world space");
        assert_eq!(decoded.flags, 1);
        assert!(decoded.random_le.is_none());
        assert!(decoded.attrs.is_empty());
    }

    #[test]
    fn rejects_bad_flags_truncation_trailing_and_invalid_values() {
        let entity = id(5);
        let geometry = id(6);
        let transforms = [[
            1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0,
        ]];
        let bainst = encode_bainst01(entity, geometry, &transforms, None, None, None, &[])
            .expect("encode instance");
        assert!(decode_bainst01(&bainst).is_some());
        let mut trailing = bainst.clone();
        trailing.push(0);
        assert!(decode_bainst01(&trailing).is_none());
        assert!(decode_bainst01(&bainst[..bainst.len() - 1]).is_none());
        let mut unknown = bainst.clone();
        unknown[40..44].copy_from_slice(&16u32.to_le_bytes());
        assert!(decode_bainst01(&unknown).is_none());
        let mut zero = bainst.clone();
        zero[44..48].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_bainst01(&zero).is_none());

        let weight = [1.0f32];
        let attr_bytes = encode_bainst01(
            entity,
            geometry,
            &transforms,
            None,
            None,
            None,
            &[("w", 1, &weight)],
        )
        .expect("encode attr");
        assert!(decode_bainst01(&attr_bytes).is_some());
        let name_start = 48 + 48 + 4 + 4;
        let mut bad_utf8 = attr_bytes.clone();
        bad_utf8[name_start] = 0xff;
        assert!(decode_bainst01(&bad_utf8).is_none());
        let mut bad_components = attr_bytes.clone();
        bad_components[name_start + 1..name_start + 5].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode_bainst01(&bad_components).is_none());
        let mut empty_name = attr_bytes.clone();
        empty_name[name_start - 4..name_start].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_bainst01(&empty_name).is_none());
        let mut bad_value = attr_bytes;
        let value_start = name_start + 1 + 4;
        bad_value[value_start..value_start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_bainst01(&bad_value).is_none());

        let points = [[0.0f32, 0.0, 0.0, 1.0]];
        let bapcld = encode_bapcld02(entity, geometry, false, &points, None, &[])
            .expect("encode pointcloud");
        assert!(decode_bapcld02(&bapcld).is_some());
        let mut trailing = bapcld.clone();
        trailing.push(1);
        assert!(decode_bapcld02(&trailing).is_none());
        let mut truncated = bapcld.clone();
        truncated.pop();
        assert!(decode_bapcld02(&truncated).is_none());
        let mut unknown = bapcld.clone();
        unknown[40..44].copy_from_slice(&4u32.to_le_bytes());
        assert!(decode_bapcld02(&unknown).is_none());
        let mut negative_radius = bapcld.clone();
        negative_radius[60..64].copy_from_slice(&(-1.0f32).to_le_bytes());
        assert!(decode_bapcld02(&negative_radius).is_none());
        let mut nan_point = bapcld;
        nan_point[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_bapcld02(&nan_point).is_none());

        // Negative zero must be canonicalized to +0.0 for BSG1.
        let neg_zero_tfm = [[1.0, -0.0, 0.0, -0.0, 0.0, 1.0, -0.0, 0.0, -0.0, 0.0, 1.0, -0.0]];
        let neg_attr = [-0.0f32];
        let encoded_inst = encode_bainst01(
            entity,
            geometry,
            &neg_zero_tfm,
            None,
            Some(&[[-0.0, 0.0, 0.0, 1.0]]),
            Some(&[[-0.0, 0.0, 0.0]]),
            &[("w", 1, &neg_attr)],
        )
        .expect("encode neg zero inst");
        let dec_inst = decode_bainst01(&encoded_inst).expect("decode neg zero inst");
        for chunk in dec_inst
            .transforms_le
            .as_chunks::<4>()
            .0
            .iter()
            .chain(dec_inst.colors_le.unwrap().as_chunks::<4>().0.iter())
            .chain(dec_inst.velocities_le.unwrap().as_chunks::<4>().0.iter())
            .chain(dec_inst.attrs[0].values_le.as_chunks::<4>().0.iter())
        {
            assert_ne!(u32::from_le_bytes(*chunk), 0x8000_0000);
        }
        let encoded_pc = encode_bapcld02(
            entity,
            geometry,
            false,
            &[[-0.0, 0.0, -0.0, -0.0]],
            Some(&[-0.0]),
            &[("w", 1, &neg_attr)],
        )
        .expect("encode neg zero pc");
        let dec_pc = decode_bapcld02(&encoded_pc).expect("decode neg zero pc");
        for chunk in dec_pc
            .points_le
            .as_chunks::<4>()
            .0
            .iter()
            .chain(dec_pc.random_le.unwrap().as_chunks::<4>().0.iter())
            .chain(dec_pc.attrs[0].values_le.as_chunks::<4>().0.iter())
        {
            assert_ne!(u32::from_le_bytes(*chunk), 0x8000_0000);
        }
    }
}
