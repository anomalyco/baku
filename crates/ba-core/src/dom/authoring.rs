//! Authoring operations on `NativeEngine`: timeline markers, shape keys, hair curves,
//! empty vertex groups, world & compositor default trees, active node selection,
//! object bounds/raycast, dirty image tracking/scaling, datablock copy and orphan purge.

use super::edit::{Edit, Key};
use super::{Handle, Kind, NativeEngine, Result, ShimError, unique_name};
use ba_blend::{Endian, Value as Record};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn write_f32_bytes(endian: Endian, floats: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(floats.len() * 4);
    for &v in floats {
        match endian {
            Endian::Little => out.extend_from_slice(&v.to_le_bytes()),
            Endian::Big => out.extend_from_slice(&v.to_be_bytes()),
        }
    }
    out
}

fn write_i32_bytes(endian: Endian, ints: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ints.len() * 4);
    for &v in ints {
        match endian {
            Endian::Little => out.extend_from_slice(&v.to_le_bytes()),
            Endian::Big => out.extend_from_slice(&v.to_be_bytes()),
        }
    }
    out
}

fn read_f32s(endian: Endian, bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| match endian {
            Endian::Little => f32::from_le_bytes(b),
            Endian::Big => f32::from_be_bytes(b),
        })
        .collect()
}

fn write_uint_slice(endian: Endian, dst: &mut [u8], value: u64) -> Result<()> {
    if dst.is_empty() || dst.len() > 8 || (dst.len() < 8 && value >= (1u64 << (8 * dst.len()))) {
        return Err(ShimError::range("value does not fit SDNA field"));
    }
    match endian {
        Endian::Little => dst.copy_from_slice(&value.to_le_bytes()[..dst.len()]),
        Endian::Big => dst.copy_from_slice(&value.to_be_bytes()[8 - dst.len()..]),
    }
    Ok(())
}

fn read_uint_slice(endian: Endian, src: &[u8]) -> u64 {
    match (endian, src.len()) {
        (Endian::Little, 4) => u64::from(u32::from_le_bytes(src.try_into().unwrap())),
        (Endian::Big, 4) => u64::from(u32::from_be_bytes(src.try_into().unwrap())),
        (Endian::Little, 8) => u64::from_le_bytes(src.try_into().unwrap()),
        (Endian::Big, 8) => u64::from_be_bytes(src.try_into().unwrap()),
        _ => 0,
    }
}

fn write_array_elem_uint(
    e: &mut Edit<'_>,
    key: Key,
    ty: &str,
    index: usize,
    field: &str,
    value: u64,
) -> Result<()> {
    let (endian, stride, offset, size) = {
        let dna = e.file.dna();
        let sdna = dna
            .find(ty)
            .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))?;
        let stride = dna
            .structure(sdna)
            .ok_or_else(|| ShimError::unsupported(format!("missing SDNA struct {ty}")))?
            .size;
        let f = dna
            .field(sdna, field)
            .ok_or_else(|| ShimError::missing(format!("missing {ty}.{field}")))?;
        (e.file.header().endian, stride, f.offset, f.size)
    };
    let start = index
        .checked_mul(stride)
        .and_then(|v| v.checked_add(offset))
        .ok_or_else(|| ShimError::range("struct array offset overflow"))?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| ShimError::range("struct array offset overflow"))?;
    let dst = e.bytes_mut(key)?;
    let slice = dst
        .get_mut(start..end)
        .ok_or_else(|| ShimError::range("struct array field outside block"))?;
    write_uint_slice(endian, slice, value)
}

fn unique_child_name_in(base: &str, max_len: usize, existing: &[String]) -> String {
    let trimmed = if base.len() > max_len {
        let mut end = max_len;
        while !base.is_char_boundary(end) {
            end -= 1;
        }
        &base[..end]
    } else {
        base
    };
    if !existing.iter().any(|s| s == trimmed) {
        return trimmed.to_owned();
    }
    for n in 1..100_000 {
        let suffix = format!(".{n:03}");
        let keep = max_len.saturating_sub(suffix.len());
        let mut end = trimmed.len().min(keep);
        while !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        let cand = format!("{}{suffix}", &trimmed[..end]);
        if !existing.iter().any(|s| s == &cand) {
            return cand;
        }
    }
    trimmed.to_owned()
}

impl NativeEngine {
    /// Update an FCurve's `data_path` (`rna_path` string allocation).
    pub fn set_fcurve_data_path(&mut self, curve: Handle, path: &str) -> Result<()> {
        if self.value(curve)?.ty() != "FCurve" {
            return Err(ShimError::invalid("expected an FCurve"));
        }
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        let owner = curve.owner();
        if let Some(owner_val) = self.document().get(owner)
            && owner_val.ptr("id.lib") != 0
        {
            return Err(ShimError::linked("cannot edit linked data"));
        }
        let mut raw = path.as_bytes().to_vec();
        raw.push(0);
        let curve_old = curve.old();
        self.edit(move |e| {
            let curve_key = Key::data(owner, curve_old);
            let old_path = e.value(curve_key)?.ptr("rna_path");
            let key = e.raw(owner, &raw)?;
            e.ptr(curve_key, "rna_path", key.old)?;
            if old_path != 0 && old_path != key.old {
                let _ = e.delete(Key::data(owner, old_path));
            }
            Ok(())
        })
    }

    // ---- Timeline markers ----

    pub fn timeline_marker_new(&mut self, scene: Handle, name: &str, frame: i32) -> Result<Handle> {
        if self.value(scene)?.ty() != "Scene" {
            return Err(ShimError::invalid("expected a Scene"));
        }
        if name.contains('\0') || name.len() >= 64 {
            return Err(ShimError::value("marker name must be < 64 UTF-8 bytes without NUL"));
        }
        self.writable(scene)?;
        let scene_key = scene.key;
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let item = e.add(scene_key.owner, "TimeMarker", 1)?;
            e.string(item, "name", &name)?;
            e.int(item, "frame", i64::from(frame))?;
            e.int(item, "flag", 1)?;
            e.push(scene_key, "markers", item)?;
            Ok(item)
        })?;
        self.handle(key)
    }

    pub fn timeline_marker_remove(&mut self, scene: Handle, marker: Handle) -> Result<()> {
        if self.value(scene)?.ty() != "Scene" {
            return Err(ShimError::invalid("expected a Scene"));
        }
        if self.value(marker)?.ty() != "TimeMarker" {
            return Err(ShimError::invalid("expected a TimelineMarker"));
        }
        self.writable(scene)?;
        if !self.collection_items(scene, "timeline_markers")?.contains(&marker) {
            return Err(ShimError::missing("marker does not belong to this scene"));
        }
        let scene_key = scene.key;
        let marker_key = marker.key;
        self.edit(move |e| {
            e.unlink(scene_key, "markers", marker_key)?;
            e.delete(marker_key)
        })
    }

    pub fn timeline_markers_clear(&mut self, scene: Handle) -> Result<()> {
        let markers = self.collection_items(scene, "timeline_markers")?;
        for m in markers.into_iter().rev() {
            self.timeline_marker_remove(scene, m)?;
        }
        Ok(())
    }

    // ---- Empty vertex group creation ----

    pub fn vertex_group_new(&mut self, h: Handle, name: &str) -> Result<Handle> {
        let base = if name.is_empty() { "Group" } else { name };
        if base.contains('\0') || base.len() >= 64 {
            return Err(ShimError::value("vertex group name must be 1..63 bytes without NUL"));
        }
        let obj_v = self.value(h)?;
        let (target_owner, target_key, list_field, act_field) = if obj_v.ty() == "Object" {
            self.writable(h)?;
            if obj_v.int("type") != 1 {
                return Err(ShimError::invalid("only mesh objects hold vertex groups"));
            }
            let defbase_nonempty = obj_v.list("defbase").next().is_some();
            if !defbase_nonempty
                && let Some(mesh_v) = obj_v.follow("data").filter(|d| d.ty() == "Mesh")
                && mesh_v.field("vertex_group_names").is_some()
            {
                let mesh_h = self.handle(Key::id(mesh_v.old()))?;
                self.writable(mesh_h)?;
                (
                    mesh_h.owner(),
                    mesh_h.key,
                    "vertex_group_names",
                    Some((mesh_h.key, "vertex_group_active_index")),
                )
            } else {
                (h.owner(), h.key, "defbase", Some((h.key, "actdef")))
            }
        } else if obj_v.ty() == "Mesh" && obj_v.field("vertex_group_names").is_some() {
            self.writable(h)?;
            (
                h.owner(),
                h.key,
                "vertex_group_names",
                Some((h.key, "vertex_group_active_index")),
            )
        } else {
            return Err(ShimError::invalid("expected a mesh Object"));
        };
        let existing: Vec<String> = self
            .value(target_key.value(self.document()).ok().map_or(h, |_| {
                self.handle(target_key).unwrap_or(h)
            }))?
            .list(list_field)
            .map(|g| g.string("name").to_owned())
            .collect();
        let unique = unique_child_name_in(base, 63, &existing);
        let new_count = (existing.len() + 1) as i64;
        let group_key = self.edit(move |e| {
            let item = e.add(target_owner, "bDeformGroup", 1)?;
            e.string(item, "name", &unique)?;
            e.push(target_key, list_field, item)?;
            if let Some((ak, af)) = act_field
                && e.value(ak)?.field(af).is_some()
            {
                e.int(ak, af, new_count)?;
            }
            Ok(item)
        })?;
        self.handle(group_key)
    }

    pub fn vertex_group_active_index(&self, object: Handle) -> Result<i32> {
        let v = self.value(object)?;
        if v.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        let groups = self.collection_items(object, "vertex_groups")?;
        if groups.is_empty() {
            return Ok(-1);
        }
        let raw = if v.list("defbase").next().is_none()
            && let Some(mesh_v) = v.follow("data").filter(|d| d.ty() == "Mesh")
            && mesh_v.field("vertex_group_active_index").is_some()
        {
            mesh_v.int("vertex_group_active_index")
        } else {
            v.int("actdef")
        };
        let idx = (raw - 1).clamp(0, groups.len() as i64 - 1);
        Ok(idx as i32)
    }

    pub fn set_vertex_group_active_index(&mut self, object: Handle, index: i32) -> Result<()> {
        let v = self.value(object)?;
        if v.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        let groups = self.collection_items(object, "vertex_groups")?;
        if groups.is_empty() {
            return Err(ShimError::range("object has no vertex groups"));
        }
        if index < 0 || (index as usize) >= groups.len() {
            return Err(ShimError::range("vertex group active_index out of range"));
        }
        let one_based = i64::from(index) + 1;
        let mesh_key = if v.list("defbase").next().is_none()
            && let Some(mesh_v) = v.follow("data").filter(|d| d.ty() == "Mesh")
            && mesh_v.field("vertex_group_active_index").is_some()
        {
            let mh = self.handle(Key::id(mesh_v.old()))?;
            self.writable(mh)?;
            Some(mh.key)
        } else {
            None
        };
        let ob_key = object.key;
        self.edit(move |e| {
            if let Some(mk) = mesh_key {
                e.int(mk, "vertex_group_active_index", one_based)?;
            }
            if e.value(ob_key)?.field("actdef").is_some() {
                e.int(ob_key, "actdef", one_based)?;
            }
            Ok(())
        })
    }

    // ---- Shape keys (`Key` + `KeyBlock`) ----

    pub fn shape_key_add(
        &mut self,
        object: Handle,
        name: &str,
        from_mix: bool,
    ) -> Result<Handle> {
        let ob = self.value(object)?;
        if ob.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        let mesh_old = ob
            .follow("data")
            .filter(|d| d.ty() == "Mesh")
            .map(Record::old)
            .ok_or_else(|| ShimError::invalid("shape keys require a Mesh object"))?;
        let mesh_h = self.handle(Key::id(mesh_old))?;
        self.writable(mesh_h)?;
        let mesh_geom = self.mesh_read(mesh_h)?;
        let base_positions = mesh_geom.positions;
        let existing_key_old = self.value(mesh_h)?.ptr("key");

        let mut points = base_positions.clone();
        if from_mix
            && existing_key_old != 0
            && let Ok(Some(sk)) = ba_blend::shape::shape_keys(self.value(mesh_h)?)
            && sk.relative
            && !sk.blocks.is_empty()
        {
            let basis_idx = 0usize;
            if sk.blocks[basis_idx].positions.len() == points.len() {
                points.copy_from_slice(&sk.blocks[basis_idx].positions);
                for (bi, blk) in sk.blocks.iter().enumerate() {
                    if bi == basis_idx || blk.muted || blk.value == 0.0 {
                        continue;
                    }
                    let rel_idx = blk.relative.min(sk.blocks.len() - 1);
                    let rel_pts = &sk.blocks[rel_idx].positions;
                    if blk.positions.len() == points.len() && rel_pts.len() == points.len() {
                        for i in 0..points.len() {
                            points[i][0] += blk.value * (blk.positions[i][0] - rel_pts[i][0]);
                            points[i][1] += blk.value * (blk.positions[i][1] - rel_pts[i][1]);
                            points[i][2] += blk.value * (blk.positions[i][2] - rel_pts[i][2]);
                        }
                    }
                }
            }
        }

        let endian = self.document().header().endian;
        let flat: Vec<f32> = points.iter().flatten().copied().collect();
        let raw_bytes = write_f32_bytes(endian, &flat);
        let totelem = points.len() as i64;
        let requested = if name.is_empty() { "Key" } else { name }.to_owned();
        let ob_key = object.key;
        let mesh_key = mesh_h.key;

        let kb_key = self.edit(move |e| {
            let (key_id, existing_names, totkey, uid) = if existing_key_old != 0 {
                let kid = Key::id(existing_key_old);
                let kv = e.value(kid)?;
                let names: Vec<String> = kv
                    .list("block")
                    .map(|b| b.string("name").to_owned())
                    .collect();
                let tot = names.len();
                let uid = kv.int("uidgen").max(1);
                (kid, names, tot, uid)
            } else {
                let kname = unique_name(e.file, Kind::ShapeKey, "Key")?;
                let k = e.add_id(Kind::ShapeKey, &kname)?;
                e.int(k, "elemsize", 12)?;
                e.ptr(k, "from", mesh_old)?;
                e.int(k, "type", 1)?; // KEY_RELATIVE
                e.int(k, "uidgen", 1)?;
                if e.file
                    .dna()
                    .find("Key")
                    .and_then(|s| e.file.dna().field(s, "elemstr"))
                    .is_some()
                {
                    let dst = e.field(k, "elemstr")?;
                    if dst.len() >= 3 {
                        dst[0] = 3;
                        dst[1] = 4;
                        dst[2] = 0;
                    }
                }
                e.ptr(mesh_key, "key", k.old)?;
                (k, Vec::new(), 0, 1)
            };
            let base_name = if totkey == 0 && requested == "Key" {
                "Basis"
            } else {
                requested.as_str()
            };
            let unique_kb = unique_child_name_in(base_name, 63, &existing_names);
            let kb = e.add(key_id.old, "KeyBlock", 1)?;
            e.string(kb, "name", &unique_kb)?;
            e.floats(kb, "pos", &[0.1 * (totkey as f32)])?;
            e.floats(kb, "curval", &[0.0])?;
            e.int(kb, "type", 1)?; // KEY_CARDINAL
            e.int(kb, "relative", 0)?;
            e.int(kb, "totelem", totelem)?;
            e.int(kb, "uid", uid)?;
            e.floats(kb, "slidermin", &[0.0])?;
            e.floats(kb, "slidermax", &[1.0])?;
            if !raw_bytes.is_empty() {
                let data = e.raw(key_id.old, &raw_bytes)?;
                e.ptr(kb, "data", data.old)?;
            }
            e.push(key_id, "block", kb)?;
            if totkey == 0 {
                e.ptr(key_id, "refkey", kb.old)?;
            }
            e.int(key_id, "totkey", (totkey + 1) as i64)?;
            e.int(key_id, "uidgen", uid + 1)?;
            if e.value(ob_key)?.field("shapenr").is_some() {
                e.int(ob_key, "shapenr", (totkey + 1) as i64)?;
            }
            Ok(kb)
        })?;
        self.handle(kb_key)
    }

    pub fn shape_key_remove(&mut self, object: Handle, key_block: Handle) -> Result<()> {
        let ob = self.value(object)?;
        if ob.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        if self.value(key_block)?.ty() != "KeyBlock" {
            return Err(ShimError::invalid("expected a ShapeKey"));
        }
        self.writable(object)?;
        let mesh_old = ob
            .follow("data")
            .filter(|d| d.ty() == "Mesh")
            .map(Record::old)
            .ok_or_else(|| ShimError::invalid("Object has no Mesh"))?;
        let mesh_h = self.handle(Key::id(mesh_old))?;
        self.writable(mesh_h)?;
        let key_old = self.value(mesh_h)?.ptr("key");
        if key_old == 0 || key_block.owner() != key_old {
            return Err(ShimError::missing("ShapeKey does not belong to this object"));
        }
        let key_id = Key::id(key_old);
        let kb_key = key_block.key;
        let mesh_key = mesh_h.key;
        let ob_key = object.key;
        self.edit(move |e| {
            let blocks: Vec<(u64, u64)> = e
                .value(key_id)?
                .list("block")
                .map(|b| (b.old(), b.ptr("data")))
                .collect();
            let Some(pos) = blocks.iter().position(|(old, _)| *old == kb_key.old) else {
                return Err(ShimError::missing("ShapeKey not found"));
            };
            let data_old = blocks[pos].1;
            if blocks.len() <= 1 {
                e.ptr(mesh_key, "key", 0)?;
                e.delete(key_id)?;
                if e.value(ob_key)?.field("shapenr").is_some() {
                    e.int(ob_key, "shapenr", 0)?;
                }
                return Ok(());
            }
            e.unlink(key_id, "block", kb_key)?;
            if data_old != 0 {
                let dk = Key::data(key_old, data_old);
                if e.bytes(dk).is_ok() {
                    e.delete(dk)?;
                }
            }
            e.delete(kb_key)?;
            let remaining: Vec<u64> = blocks
                .iter()
                .filter(|(old, _)| *old != kb_key.old)
                .map(|(old, _)| *old)
                .collect();
            e.ptr(key_id, "refkey", remaining[0])?;
            e.int(key_id, "totkey", remaining.len() as i64)?;
            for &other in &remaining {
                let ok = Key::data(key_old, other);
                let rel = e.value(ok)?.int("relative");
                if rel as usize == pos {
                    e.int(ok, "relative", 0)?;
                } else if (rel as usize) > pos {
                    e.int(ok, "relative", rel - 1)?;
                }
            }
            if e.value(ob_key)?.field("shapenr").is_some() {
                let cur = e.value(ob_key)?.int("shapenr");
                e.int(ob_key, "shapenr", cur.clamp(1, remaining.len() as i64))?;
            }
            Ok(())
        })
    }

    pub fn shape_key_clear(&mut self, object: Handle) -> Result<()> {
        let ob = self.value(object)?;
        if ob.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        let Some(mesh_old) = ob.follow("data").filter(|d| d.ty() == "Mesh").map(Record::old) else {
            return Ok(());
        };
        let mesh_h = self.handle(Key::id(mesh_old))?;
        self.writable(mesh_h)?;
        let key_old = self.value(mesh_h)?.ptr("key");
        if key_old == 0 {
            return Ok(());
        }
        let mesh_key = mesh_h.key;
        let ob_key = object.key;
        self.edit(move |e| {
            e.ptr(mesh_key, "key", 0)?;
            e.delete(Key::id(key_old))?;
            if e.value(ob_key)?.field("shapenr").is_some() {
                e.int(ob_key, "shapenr", 0)?;
            }
            Ok(())
        })
    }

    pub fn key_block_points(&self, kb: Handle) -> Result<Vec<[f32; 3]>> {
        let v = self.value(kb)?;
        if v.ty() != "KeyBlock" {
            return Err(ShimError::invalid("expected a KeyBlock"));
        }
        let count = usize::try_from(v.int("totelem").max(0)).unwrap_or(0);
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = v.data("data").ok_or_else(|| ShimError::missing("KeyBlock data"))?;
        let floats = read_f32s(self.document().header().endian, bytes);
        Ok(floats.as_chunks::<3>().0.iter().take(count).copied().collect())
    }

    pub fn key_block_set_point(&mut self, kb: Handle, index: usize, co: [f32; 3]) -> Result<()> {
        if !co.iter().all(|c| c.is_finite()) {
            return Err(ShimError::value("non-finite shape key coordinate"));
        }
        let mut pts = self.key_block_points(kb)?;
        if index >= pts.len() {
            return Err(ShimError::range("shape key vertex index out of range"));
        }
        pts[index] = co;
        let flat: Vec<f32> = pts.iter().flatten().copied().collect();
        self.key_block_set_points_flat(kb, &flat)
    }

    pub fn key_block_set_points_flat(&mut self, kb: Handle, flat: &[f32]) -> Result<()> {
        if !flat.iter().all(|c| c.is_finite()) {
            return Err(ShimError::value("non-finite shape key coordinate"));
        }
        let v = self.value(kb)?;
        if v.ty() != "KeyBlock" {
            return Err(ShimError::invalid("expected a KeyBlock"));
        }
        let count = usize::try_from(v.int("totelem").max(0)).unwrap_or(0);
        if flat.len() != count * 3 {
            return Err(ShimError::value(format!(
                "expected {} floats for shape key, got {}",
                count * 3,
                flat.len()
            )));
        }
        let owner_h = self.handle(Key::id(kb.owner()))?;
        self.writable(owner_h)?;
        let data_old = v.ptr("data");
        let raw = write_f32_bytes(self.document().header().endian, flat);
        let kb_key = kb.key;
        let key_owner = kb.owner();
        self.edit(move |e| {
            if raw.is_empty() {
                return Ok(());
            }
            if data_old != 0 {
                let dk = Key::data(key_owner, data_old);
                if let Ok(dst) = e.bytes_mut(dk)
                    && dst.len() >= raw.len()
                {
                    dst[..raw.len()].copy_from_slice(&raw);
                    return Ok(());
                }
            }
            let fresh = e.raw(key_owner, &raw)?;
            e.ptr(kb_key, "data", fresh.old)
        })
    }

    // ---- Hair Curves (`CV` / `Curves`) ----

    pub fn curves_add(&mut self, curves: Handle, sizes: &[i32]) -> Result<()> {
        let v = self.value(curves)?;
        if v.ty() != "Curves" {
            return Err(ShimError::invalid("expected Curves"));
        }
        self.writable(curves)?;
        if sizes.iter().any(|&s| s < 1) {
            return Err(ShimError::value("each curve requires at least 1 control point"));
        }
        let mut offsets = Vec::with_capacity(sizes.len() + 1);
        let mut total = 0i32;
        offsets.push(0);
        for &s in sizes {
            total = total
                .checked_add(s)
                .ok_or_else(|| ShimError::range("curve points overflow"))?;
            offsets.push(total);
        }
        let curve_num = sizes.len() as i64;
        let point_num = i64::from(total);
        let endian = self.document().header().endian;
        let off_bytes = write_i32_bytes(endian, &offsets);
        let pos_len = (total as usize).checked_mul(12).ok_or_else(|| ShimError::range("curve positions size overflow"))?;
        let mut pos_bytes = Vec::new();
        pos_bytes.try_reserve_exact(pos_len).map_err(|_| ShimError::range("out of memory allocating curve positions"))?;
        pos_bytes.resize(pos_len, 0);
        let cv_key = curves.key;
        let owner = curves.old();
        self.edit(move |e| {
            let off_k = e.raw(owner, &off_bytes)?;
            let has_point_size = e.value(cv_key)?.field("geometry.point_size").is_some();
            let has_point_num = e.value(cv_key)?.field("geometry.point_num").is_some();
            let has_curve_size = e.value(cv_key)?.field("geometry.curve_size").is_some();
            let has_curve_num = e.value(cv_key)?.field("geometry.curve_num").is_some();
            if has_point_size {
                e.int(cv_key, "geometry.point_size", point_num)?;
            }
            if has_point_num {
                e.int(cv_key, "geometry.point_num", point_num)?;
            }
            if has_curve_size {
                e.int(cv_key, "geometry.curve_size", curve_num)?;
            }
            if has_curve_num {
                e.int(cv_key, "geometry.curve_num", curve_num)?;
            }
            e.ptr(cv_key, "geometry.curve_offsets", off_k.old)?;

            let name_k = e.raw(owner, b"position\0")?;
            let data_k = if pos_bytes.is_empty() {
                None
            } else {
                Some(e.raw(owner, &pos_bytes)?)
            };
            let arr_k = e.add(owner, "AttributeArray", 1)?;
            e.ptr(arr_k, "data", data_k.map_or(0, |k| k.old))?;
            e.int(arr_k, "size", point_num)?;
            e.int(arr_k, "is_single", 0)?;

            let attrs_k = e.add(owner, "Attribute", 1)?;
            write_array_elem_uint(e, attrs_k, "Attribute", 0, "name", name_k.old)?;
            write_array_elem_uint(e, attrs_k, "Attribute", 0, "data_type", 7)?; // DT_FLOAT3
            write_array_elem_uint(e, attrs_k, "Attribute", 0, "domain", 0)?; // DOMAIN_POINT
            write_array_elem_uint(e, attrs_k, "Attribute", 0, "storage_type", 0)?;
            write_array_elem_uint(e, attrs_k, "Attribute", 0, "data", arr_k.old)?;
            e.ptr(cv_key, "geometry.attribute_storage.dna_attributes", attrs_k.old)?;
            e.int(cv_key, "geometry.attribute_storage.dna_attributes_num", 1)?;
            Ok(())
        })
    }

    pub fn curves_point_count(&self, curves: Handle) -> Result<usize> {
        let v = self.value(curves)?;
        if v.ty() != "Curves" {
            return Err(ShimError::invalid("expected Curves"));
        }
        let n = if v.field("geometry.point_size").is_some() {
            v.int("geometry.point_size")
        } else {
            v.int("geometry.point_num")
        };
        Ok(usize::try_from(n.max(0)).unwrap_or(0))
    }

    pub fn curves_curve_count(&self, curves: Handle) -> Result<usize> {
        let v = self.value(curves)?;
        if v.ty() != "Curves" {
            return Err(ShimError::invalid("expected Curves"));
        }
        let n = if v.field("geometry.curve_size").is_some() {
            v.int("geometry.curve_size")
        } else {
            v.int("geometry.curve_num")
        };
        Ok(usize::try_from(n.max(0)).unwrap_or(0))
    }

    pub fn curves_attribute_set_floats(
        &mut self,
        curves: Handle,
        attr_name: &str,
        domain: &str,
        width: usize,
        values: &[f32],
    ) -> Result<()> {
        if !values.iter().all(|x| x.is_finite()) {
            return Err(ShimError::value("non-finite curves attribute float"));
        }
        let elem_count = match domain {
            "POINT" => self.curves_point_count(curves)?,
            "CURVE" => self.curves_curve_count(curves)?,
            _ => return Err(ShimError::value("Curves domain must be POINT or CURVE")),
        };
        let expected = elem_count.checked_mul(width).ok_or_else(|| ShimError::range("curves attribute size overflow"))?;
        if values.len() != expected {
            return Err(ShimError::value(format!(
                "Curves attribute '{attr_name}' expected {expected} floats, got {}",
                values.len()
            )));
        }
        let dtype: u64 = match width {
            1 => 5,  // DT_FLOAT
            2 => 6,  // DT_FLOAT2
            3 => 7,  // DT_FLOAT3
            4 => 10, // DT_COLOR_FLOAT
            _ => return Err(ShimError::unsupported("unsupported Curves float width")),
        };
        let dom_id: u64 = if domain == "CURVE" { 4 } else { 0 };
        self.writable(curves)?;
        let endian = self.document().header().endian;
        let raw_bytes = write_f32_bytes(endian, values);
        let cv_key = curves.key;
        let owner = curves.old();
        let name_owned = attr_name.to_owned();

        self.edit(move |e| {
            let (existing_idx, old_ptr, old_num, existing_arr, existing_layout) = {
                let cv = e.value(cv_key)?;
                let num = usize::try_from(
                    cv.int("geometry.attribute_storage.dna_attributes_num")
                        .max(0),
                )
                .unwrap_or(0);
                let ptr = cv.ptr("geometry.attribute_storage.dna_attributes");
                let mut found = None;
                let mut arr_ptr = 0;
                let mut layout = None;
                for (i, a) in cv
                    .array("geometry.attribute_storage.dna_attributes")
                    .take(num)
                    .enumerate()
                {
                    if a.string("name") == name_owned {
                        found = Some(i);
                        arr_ptr = a.ptr("data");
                        layout = (a.int("storage_type") == 0)
                            .then(|| (a.int("data_type"), a.int("domain")));
                        break;
                    }
                }
                (found, ptr, num, arr_ptr, layout)
            };
            if existing_idx.is_some() && existing_arr != 0 {
                let ak = Key::data(owner, existing_arr);
                let array = e.value(ak)?;
                let same_layout = array.int("size") == elem_count as i64
                    && array.int("is_single") == 0
                    && existing_layout == Some((dtype as i64, dom_id as i64));
                let stored = array.ptr("data");
                if same_layout
                    && stored != 0
                    && let Ok(bytes) = e.bytes_mut(Key::data(owner, stored))
                    && bytes.len() == raw_bytes.len()
                {
                    bytes.copy_from_slice(&raw_bytes);
                    return Ok(());
                }
                if stored != 0 {
                    e.delete(Key::data(owner, stored))?;
                }
            }
            let data_k = if raw_bytes.is_empty() {
                0
            } else {
                e.raw(owner, &raw_bytes)?.old
            };
            if let Some(idx) = existing_idx
                && existing_arr != 0
                && old_ptr != 0
            {
                let ak = Key::data(owner, existing_arr);
                e.ptr(ak, "data", data_k)?;
                e.int(ak, "size", elem_count as i64)?;
                e.int(ak, "is_single", 0)?;
                let attrs_k = Key::data(owner, old_ptr);
                write_array_elem_uint(e, attrs_k, "Attribute", idx, "data_type", dtype)?;
                write_array_elem_uint(e, attrs_k, "Attribute", idx, "domain", dom_id)?;
                return Ok(());
            }

            let arr_k = e.add(owner, "AttributeArray", 1)?;
            e.ptr(arr_k, "data", data_k)?;
            e.int(arr_k, "size", elem_count as i64)?;
            e.int(arr_k, "is_single", 0)?;
            let mut cname = name_owned.into_bytes();
            cname.push(0);
            let name_k = e.raw(owner, &cname)?;

            let stride = {
                let dna = e.file.dna();
                let sdna = dna.find("Attribute").ok_or_else(|| ShimError::missing("Attribute"))?;
                dna.structure(sdna).unwrap().size
            };
            let old_bytes = if old_ptr != 0 && old_num > 0 {
                e.bytes(Key::data(owner, old_ptr))?.to_vec()
            } else {
                Vec::new()
            };
            let new_attrs = e.add(owner, "Attribute", old_num + 1)?;
            if !old_bytes.is_empty() {
                let copy = old_bytes.len().min(old_num * stride);
                e.bytes_mut(new_attrs)?[..copy].copy_from_slice(&old_bytes[..copy]);
            }
            write_array_elem_uint(e, new_attrs, "Attribute", old_num, "name", name_k.old)?;
            write_array_elem_uint(e, new_attrs, "Attribute", old_num, "data_type", dtype)?;
            write_array_elem_uint(e, new_attrs, "Attribute", old_num, "domain", dom_id)?;
            write_array_elem_uint(e, new_attrs, "Attribute", old_num, "storage_type", 0)?;
            write_array_elem_uint(e, new_attrs, "Attribute", old_num, "data", arr_k.old)?;
            e.ptr(
                cv_key,
                "geometry.attribute_storage.dna_attributes",
                new_attrs.old,
            )?;
            e.int(
                cv_key,
                "geometry.attribute_storage.dna_attributes_num",
                (old_num + 1) as i64,
            )?;
            Ok(())
        })
    }

    pub fn curves_attribute_get_floats(
        &self,
        curves: Handle,
        attr_name: &str,
        width: usize,
    ) -> Result<Vec<f32>> {
        let cv = self.value(curves)?;
        if cv.ty() != "Curves" {
            return Err(ShimError::invalid("expected Curves"));
        }
        let num = usize::try_from(
            cv.int("geometry.attribute_storage.dna_attributes_num")
                .max(0),
        )
        .unwrap_or(0);
        for a in cv
            .array("geometry.attribute_storage.dna_attributes")
            .take(num)
        {
            if a.string("name") == attr_name {
                let arr_ptr = a.ptr("data");
                if let Some(arr) = a.get(arr_ptr) {
                    let size = usize::try_from(arr.int("size").max(0)).unwrap_or(0);
                    if size == 0 {
                        return Ok(Vec::new());
                    }
                    let bytes = arr
                        .data("data")
                        .ok_or_else(|| ShimError::missing("Curves attribute data"))?;
                    let mut out = read_f32s(self.document().header().endian, bytes);
                    out.truncate(size * width);
                    return Ok(out);
                }
            }
        }
        Err(ShimError::missing(format!(
            "Curves has no attribute '{attr_name}'"
        )))
    }

    // ---- World & Scene default node trees + active node ----

    pub fn enable_world_nodes(&mut self, world: Handle) -> Result<()> {
        if self.kind(world)? != Kind::World {
            return Err(ShimError::value("expected a World"));
        }
        self.writable(world)?;
        let has_tree = self.value(world)?.ptr("nodetree") != 0;
        if has_tree {
            if self.value(world)?.field("use_nodes").is_some() {
                let key = world.key;
                self.edit(move |e| e.int(key, "use_nodes", 1))?;
            }
            return Ok(());
        }
        let rgb = {
            let v = self.value(world)?;
            [v.float("horr"), v.float("horg"), v.float("horb"), 1.0]
        };
        let tree = self.ensure_node_tree(world, "World Nodetree")?;
        let bg = self.create_node_at(tree, "ShaderNodeBackground", "Background", [10.0, 300.0])?;
        let col = self.create_input_socket(bg, "NodeSocketColor", "Color", "Color")?;
        self.set_socket_color(col, rgb)?;
        let st = self.create_input_socket(bg, "NodeSocketFloat", "Strength", "Strength")?;
        self.set_socket_float(st, 1.0)?;
        let bg_out = self.create_output_socket(bg, "NodeSocketShader", "Background", "Background")?;

        let out = self.create_node_at(tree, "ShaderNodeOutputWorld", "World Output", [300.0, 300.0])?;
        let surf = self.create_input_socket(out, "NodeSocketShader", "Surface", "Surface")?;
        self.create_input_socket(out, "NodeSocketShader", "Volume", "Volume")?;
        self.create_link(tree, bg, bg_out, out, surf)?;
        Ok(())
    }

    pub fn enable_scene_compositor(&mut self, scene: Handle) -> Result<()> {
        if self.kind(scene)? != Kind::Scene {
            return Err(ShimError::value("expected a Scene"));
        }
        self.writable(scene)?;
        let has_tree = self.value(scene)?.ptr("nodetree") != 0;
        if has_tree {
            if self.value(scene)?.field("use_nodes").is_some() {
                let key = scene.key;
                self.edit(move |e| e.int(key, "use_nodes", 1))?;
            }
            return Ok(());
        }
        let tree = self.ensure_node_tree(scene, "Compositing Nodetree")?;
        let rl = self.create_node_at(tree, "CompositorNodeRLayers", "Render Layers", [-200.0, 200.0])?;
        let rl_img = self.create_output_socket(rl, "NodeSocketColor", "Image", "Image")?;
        self.create_output_socket(rl, "NodeSocketFloat", "Alpha", "Alpha")?;
        let comp = self.create_node_at(tree, "CompositorNodeComposite", "Composite", [200.0, 200.0])?;
        let comp_img = self.create_input_socket(comp, "NodeSocketColor", "Image", "Image")?;
        self.create_input_socket(comp, "NodeSocketFloat", "Alpha", "Alpha")?;
        self.create_link(tree, rl, rl_img, comp, comp_img)?;
        Ok(())
    }

    pub fn node_tree_active_get(&self, tree: Handle) -> Result<Option<Handle>> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        let nodes = self.nodes(tree)?;
        for &n in &nodes {
            if self.value(n)?.int("flag") & (1 << 4) != 0 {
                return Ok(Some(n));
            }
        }
        Ok(nodes.last().copied())
    }

    pub fn node_tree_active_set(&mut self, tree: Handle, active: Option<Handle>) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        let owner_h = self.handle(Key::id(tree.owner()))?;
        self.writable(owner_h)?;
        let nodes = self.nodes(tree)?;
        if let Some(target) = active
            && !nodes.contains(&target)
        {
            return Err(ShimError::value("node does not belong to this node tree"));
        }
        let node_keys: Vec<(Key, bool, bool)> = nodes
            .iter()
            .map(|&n| {
                let is_target = active == Some(n);
                let is_tex = self
                    .value(n)
                    .is_ok_and(|v| v.string("idname").contains("Tex"));
                (n.key, is_target, is_tex)
            })
            .collect();
        self.edit(move |e| {
            let target_is_tex = node_keys.iter().any(|&(_, t, tx)| t && tx);
            for (nk, is_target, _) in node_keys {
                let mut f = e.value(nk)?.int("flag");
                if is_target {
                    f |= (1 << 4) | 1;
                    if target_is_tex {
                        f |= 1 << 5;
                    }
                } else {
                    f &= !(1 << 4);
                    if target_is_tex {
                        f &= !(1 << 5);
                    }
                }
                e.int(nk, "flag", f)?;
            }
            Ok(())
        })
    }

    // ---- EditBone use_deform ----

    pub fn edit_bone_use_deform_get(&self, bone: Handle) -> Result<bool> {
        let v = self.value(bone)?;
        if v.ty() != "Bone" {
            return Err(ShimError::invalid("expected a Bone"));
        }
        Ok(v.int("flag") & (1 << 12) == 0)
    }

    pub fn edit_bone_use_deform_set(&mut self, bone: Handle, use_deform: bool) -> Result<()> {
        let v = self.value(bone)?;
        if v.ty() != "Bone" {
            return Err(ShimError::invalid("expected a Bone"));
        }
        let owner_h = self.handle(Key::id(bone.owner()))?;
        self.writable(owner_h)?;
        let bk = bone.key;
        self.edit(move |e| {
            let old = e.value(bk)?.int("flag");
            let next = if use_deform {
                old & !(1 << 12)
            } else {
                old | (1 << 12)
            };
            e.int(bk, "flag", next)
        })
    }

    // ---- Object bounds, dimensions and local ray_cast ----

    fn object_local_positions(&self, object: Handle, evaluated: bool) -> Result<Vec<[f32; 3]>> {
        let ob = self.value(object)?;
        if ob.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        if evaluated
            && let Ok(mesh) = self.evaluated_mesh_named(ob.id_name())
        {
            return Ok(mesh.positions);
        }
        if let Some(data) = ob.follow("data")
            && data.ty() == "Mesh"
        {
            let mh = self.handle(Key::id(data.old()))?;
            return Ok(self.mesh_read(mh)?.positions);
        }
        Ok(Vec::new())
    }

    pub fn object_bound_box(&self, object: Handle, evaluated: bool) -> Result<[[f32; 3]; 8]> {
        let positions = self.object_local_positions(object, evaluated)?;
        let (min, max) = if positions.is_empty() {
            ([0.0_f32; 3], [0.0_f32; 3])
        } else {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for p in &positions {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            (lo, hi)
        };
        Ok([
            [min[0], min[1], min[2]],
            [min[0], min[1], max[2]],
            [min[0], max[1], max[2]],
            [min[0], max[1], min[2]],
            [max[0], min[1], min[2]],
            [max[0], min[1], max[2]],
            [max[0], max[1], max[2]],
            [max[0], max[1], min[2]],
        ])
    }

    pub fn object_dimensions(&self, object: Handle, evaluated: bool) -> Result<[f32; 3]> {
        let bb = self.object_bound_box(object, evaluated)?;
        let local = [
            (bb[4][0] - bb[0][0]).max(0.0),
            (bb[2][1] - bb[0][1]).max(0.0),
            (bb[1][2] - bb[0][2]).max(0.0),
        ];
        let mw = self.get_json(object, "matrix_world")?;
        let mut flat = [0.0_f32; 16];
        if let Some(arr) = mw.as_array() {
            for (i, v) in arr.iter().take(16).enumerate() {
                flat[i] = v.as_f64().unwrap_or(0.0) as f32;
            }
        } else {
            flat = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.];
        }
        // `get_json("matrix_world")` is row-major [r0c0, r0c1, r0c2, r0c3, r1c0, ...].
        let col_len = |c: usize| -> f32 {
            (flat[c] * flat[c] + flat[4 + c] * flat[4 + c] + flat[8 + c] * flat[8 + c]).sqrt()
        };
        Ok([
            local[0] * col_len(0),
            local[1] * col_len(1),
            local[2] * col_len(2),
        ])
    }

    pub fn object_ray_cast(
        &self,
        object: Handle,
        origin: [f32; 3],
        direction: [f32; 3],
        distance: f32,
        evaluated: bool,
    ) -> Result<(bool, [f32; 3], [f32; 3], i32)> {
        let ob = self.value(object)?;
        if ob.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        let orig = Vec3::from(origin);
        let dir_raw = Vec3::from(direction);
        let dir_len = dir_raw.length();
        if !dir_len.is_finite() || dir_len < 1e-12 {
            return Ok((false, [0.0; 3], [0.0; 3], -1));
        }
        let dir = dir_raw / dir_len;
        let max_t = distance * dir_len;

        let mut best_t = f32::INFINITY;
        let mut best_n = Vec3::ZERO;
        let mut best_face = -1i32;

        let test_tri = |a: Vec3, b: Vec3, c: Vec3, face_idx: i32, best_t: &mut f32, best_n: &mut Vec3, best_face: &mut i32| {
            let e1 = b - a;
            let e2 = c - a;
            let h = dir.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-9 {
                return;
            }
            let inv = 1.0 / det;
            let s = orig - a;
            let u = inv * s.dot(h);
            if !(0.0..=1.0).contains(&u) {
                return;
            }
            let q = s.cross(e1);
            let v = inv * dir.dot(q);
            if v < 0.0 || u + v > 1.0 {
                return;
            }
            let t = inv * e2.dot(q);
            if t >= 0.0 && t <= max_t && t < *best_t {
                let n = e1.cross(e2).normalize_or_zero();
                *best_t = t;
                *best_n = n;
                *best_face = face_idx;
            }
        };

        if evaluated
            && let Ok(mesh) = self.evaluated_mesh_named(ob.id_name())
        {
            for (fi, tri) in mesh.triangles.iter().enumerate() {
                let a = Vec3::from(mesh.positions[tri[0] as usize]);
                let b = Vec3::from(mesh.positions[tri[1] as usize]);
                let c = Vec3::from(mesh.positions[tri[2] as usize]);
                test_tri(a, b, c, fi as i32, &mut best_t, &mut best_n, &mut best_face);
            }
        } else if let Some(data) = ob.follow("data").filter(|d| d.ty() == "Mesh") {
            let mh = self.handle(Key::id(data.old()))?;
            let mesh = self.mesh_read(mh)?;
            for fi in 0..mesh.face_count() {
                let start = mesh.face_offsets[fi] as usize;
                let end = mesh.face_offsets[fi + 1] as usize;
                if end - start < 3 {
                    continue;
                }
                let v0 = Vec3::from(mesh.positions[mesh.corner_verts[start] as usize]);
                for k in (start + 1)..(end - 1) {
                    let v1 = Vec3::from(mesh.positions[mesh.corner_verts[k] as usize]);
                    let v2 = Vec3::from(mesh.positions[mesh.corner_verts[k + 1] as usize]);
                    test_tri(v0, v1, v2, fi as i32, &mut best_t, &mut best_n, &mut best_face);
                }
            }
        }
        let _ = Mat4::IDENTITY;
        if best_face >= 0 {
            let hit = orig + dir * best_t;
            Ok((true, hit.to_array(), best_n.to_array(), best_face))
        } else {
            Ok((false, [0.0; 3], [0.0; 3], -1))
        }
    }

    // ---- Image dirty / ephemeral-packed state & scaling ----

    pub fn image_mark_painted(&mut self, image: Handle, was_unpacked: bool) {
        let old = image.old();
        self.doc.authored_rev = super::next_authored_rev();
        self.doc.plan_rev = super::next_authored_rev();
        let mut dirty = (*self.doc.dirty_images).clone();
        dirty.insert(old);
        self.doc.dirty_images = Arc::new(dirty);
        if was_unpacked {
            let mut eph = (*self.doc.ephemeral_packed).clone();
            eph.insert(old);
            self.doc.ephemeral_packed = Arc::new(eph);
        }
    }

    pub fn image_clear_dirty(&mut self, image: Handle, clear_ephemeral: bool) {
        let old = image.old();
        self.doc.authored_rev = super::next_authored_rev();
        self.doc.plan_rev = super::next_authored_rev();
        if self.doc.dirty_images.contains(&old) {
            let mut dirty = (*self.doc.dirty_images).clone();
            dirty.remove(&old);
            self.doc.dirty_images = Arc::new(dirty);
        }
        if clear_ephemeral && self.doc.ephemeral_packed.contains(&old) {
            let mut eph = (*self.doc.ephemeral_packed).clone();
            eph.remove(&old);
            self.doc.ephemeral_packed = Arc::new(eph);
        }
    }

    pub fn image_is_dirty(&self, image: Handle) -> bool {
        self.doc.dirty_images.contains(&image.old())
    }

    pub fn image_is_ephemeral_packed(&self, image: Handle) -> bool {
        self.doc.ephemeral_packed.contains(&image.old())
    }

    pub fn has_dirty_images(&self) -> bool {
        self.items(Kind::Image)
            .into_iter()
            .any(|h| self.doc.dirty_images.contains(&h.old()))
    }

    pub fn image_scale(
        &mut self,
        image: Handle,
        new_w: u32,
        new_h: u32,
        current: &super::media::ImagePixels,
    ) -> Result<()> {
        if new_w == 0 || new_h == 0 {
            return Err(ShimError::range("invalid image.scale dimensions"));
        }
        let out_len = usize::try_from(new_w)
            .ok()
            .and_then(|w| {
                usize::try_from(new_h)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| ShimError::range("image.scale dimensions overflow"))?;
        self.writable(image)?;
        let was_unpacked = self.image_packed_bytes(image)?.is_none()
            || self.image_is_ephemeral_packed(image);
        let mut out = vec![0.0_f32; out_len];
        for y in 0..new_h {
            let sy = ((u64::from(y) * u64::from(current.height)) / u64::from(new_h))
                .min(u64::from(current.height.saturating_sub(1))) as usize;
            for x in 0..new_w {
                let sx = ((u64::from(x) * u64::from(current.width)) / u64::from(new_w))
                    .min(u64::from(current.width.saturating_sub(1))) as usize;
                let src_i = (sy * (current.width as usize) + sx) * 4;
                let dst_i = ((y as usize) * (new_w as usize) + (x as usize)) * 4;
                out[dst_i..dst_i + 4].copy_from_slice(&current.rgba[src_i..src_i + 4]);
            }
        }
        let scaled = super::media::ImagePixels::new(new_w, new_h, out)?;
        let is_float = self.value(image)?.int("gen_flag") & 1 != 0
            || scaled.rgba.iter().any(|&v| !(0.0..=1.0).contains(&v));
        let key = image.key;
        self.edit(move |e| {
            if e.value(key)?.field("gen_x").is_some() {
                e.int(key, "gen_x", i64::from(new_w))?;
            }
            if e.value(key)?.field("gen_y").is_some() {
                e.int(key, "gen_y", i64::from(new_h))?;
            }
            Ok(())
        })?;
        self.set_image_pixels_as(image, &scaled, if is_float { "OPEN_EXR" } else { "PNG" })?;
        self.image_mark_painted(image, was_unpacked);
        Ok(())
    }

    // ---- ID.copy() and D.orphans_purge() ----

    pub fn copy_id(&mut self, source: Handle) -> Result<Handle> {
        let src_val = self.value(source)?;
        if src_val.field("id.name").is_none() || source.key.old != source.key.owner {
            return Err(ShimError::invalid("copy() requires a top-level ID data-block"));
        }
        let kind = self.kind(source)?;
        if kind.code().is_empty() {
            return Err(ShimError::unsupported("cannot copy this ID type"));
        }
        let base_name = src_val.id_name().to_owned();
        let src_old = source.old();

        let new_key = self.edit(move |e| {
            let unique = unique_name(e.file, kind, &base_name)?;
            let code = kind.code();
            let full_name = format!("{code}{unique}");

            // Collect the source ID block and every owned DATA block immediately following it.
            let blocks = e.file.blocks();
            let Some(id_pos) = blocks
                .iter()
                .position(|b| b.code != *b"DATA" && b.old == src_old)
            else {
                return Err(ShimError::removed("source ID block missing"));
            };
            let id_block = blocks[id_pos];
            let mut owned_data = Vec::new();
            for b in &blocks[id_pos + 1..] {
                if b.code != *b"DATA" {
                    break;
                }
                owned_data.push(*b);
            }

            let new_id = e.add_id(kind, &unique)?;
            let src_id_bytes = e.file.payload(&id_block).to_vec();
            e.bytes_mut(new_id)?.copy_from_slice(&src_id_bytes);

            let mut remap: HashMap<u64, u64> = HashMap::with_capacity(owned_data.len() + 1);
            remap.insert(src_old, new_id.old);

            let mut cloned_data: Vec<(Key, ba_blend::Block)> = Vec::with_capacity(owned_data.len());
            for b in &owned_data {
                let payload = e.file.payload(b);
                let dk = if b.sdna == 0 {
                    e.raw(new_id.old, payload)?
                } else {
                    let ty_name = e
                        .file
                        .dna()
                        .structure(b.sdna)
                        .ok_or_else(|| ShimError::invalid("unknown SDNA index"))?
                        .name
                        .to_owned();
                    let k = e.add(new_id.old, &ty_name, b.count)?;
                    let dst = e.bytes_mut(k)?;
                    let n = dst.len().min(payload.len());
                    dst[..n].copy_from_slice(&payload[..n]);
                    k
                };
                remap.insert(b.old, dk.old);
                cloned_data.push((dk, *b));
            }

            let ptr_size = e.file.header().pointer_size;
            let endian = e.file.header().endian;
            let pointer_offsets = |dna: &ba_blend::Dna, sdna: usize, count: usize| -> Vec<usize> {
                let mut offs = Vec::new();
                fn walk(
                    dna: &ba_blend::Dna,
                    sdna: usize,
                    base: usize,
                    ptr_size: usize,
                    out: &mut Vec<usize>,
                ) {
                    let Some(st) = dna.structure(sdna) else {
                        return;
                    };
                    for f in &st.fields {
                        if f.pointer {
                            for k in 0..f.count {
                                out.push(base + f.offset + k * ptr_size);
                            }
                        } else if let Some(sub) = dna.find(dna.type_name(f.ty)) {
                            let sub_size = dna.structure(sub).map_or(0, |s| s.size);
                            if sub_size > 0 {
                                for k in 0..f.count {
                                    walk(dna, sub, base + f.offset + k * sub_size, ptr_size, out);
                                }
                            }
                        }
                    }
                }
                let stride = dna.structure(sdna).map_or(0, |s| s.size);
                for c in 0..count {
                    walk(dna, sdna, c * stride, ptr_size, &mut offs);
                }
                offs
            };

            let id_offs = pointer_offsets(e.file.dna(), id_block.sdna, id_block.count);
            {
                let buf = e.bytes_mut(new_id)?;
                for off in id_offs {
                    if let Some(slice) = buf.get_mut(off..off + ptr_size) {
                        let old_ptr = read_uint_slice(endian, slice);
                        if let Some(&mapped) = remap.get(&old_ptr) {
                            write_uint_slice(endian, slice, mapped)?;
                        }
                    }
                }
            }

            for &(dk, b) in &cloned_data {
                if b.sdna != 0 {
                    let offs = pointer_offsets(e.file.dna(), b.sdna, b.count);
                    let buf = e.bytes_mut(dk)?;
                    for off in offs {
                        if let Some(slice) = buf.get_mut(off..off + ptr_size) {
                            let old_ptr = read_uint_slice(endian, slice);
                            if let Some(&mapped) = remap.get(&old_ptr) {
                                write_uint_slice(endian, slice, mapped)?;
                            }
                        }
                    }
                } else {
                    // Raw pointer tables (e.g. `mat` array of Material*, `curve_offsets`, etc.):
                    // Only remap addresses that match an owned DATA block (`!= src_old`).
                    let buf = e.bytes_mut(dk)?;
                    if buf.len().is_multiple_of(ptr_size) {
                        for chunk in buf.chunks_exact_mut(ptr_size) {
                            let old_ptr = read_uint_slice(endian, chunk);
                            if old_ptr != 0
                                && old_ptr != src_old
                                && let Some(&mapped) = remap.get(&old_ptr)
                            {
                                write_uint_slice(endian, chunk, mapped)?;
                            }
                        }
                    }
                }
            }

            // Reset ID header identity fields on the copy: local, unlinked, fresh name.
            e.string(new_id, "id.name", &full_name)?;
            e.ptr(new_id, "id.next", 0)?;
            e.ptr(new_id, "id.prev", 0)?;
            e.ptr(new_id, "id.lib", 0)?;
            let has_newid = e
                .file
                .dna()
                .find("ID")
                .and_then(|s| e.file.dna().field(s, "newid"))
                .is_some();
            if has_newid {
                e.ptr(new_id, "id.newid", 0)?;
            }
            let has_orig_id = e
                .file
                .dna()
                .find("ID")
                .and_then(|s| e.file.dna().field(s, "orig_id"))
                .is_some();
            if has_orig_id {
                e.ptr(new_id, "id.orig_id", 0)?;
            }
            e.int(new_id, "id.us", 0)?;
            Ok(new_id)
        })?;
        self.handle(new_key)
    }

    pub fn orphans_purge(
        &mut self,
        do_local_ids: bool,
        do_linked_ids: bool,
        do_recursive: bool,
    ) -> Result<usize> {
        let mut total_removed = 0usize;
        loop {
            let to_delete: Vec<u64> = {
                let file = self.document();
                let dna = file.dna();
                let ptr_size = file.header().pointer_size;
                let endian = file.header().endian;

                let mut all_ids: HashMap<u64, ([u8; 4], bool, bool)> = HashMap::new();
                for b in file.blocks() {
                    if b.code != *b"DATA"
                        && b.old != 0
                        && !matches!(
                            &b.code,
                            b"GLOB" | b"REND" | b"TEST" | b"DNA1" | b"ENDB" | b"USER"
                        )
                        && let Some(v) = file.get(b.old)
                        && v.field("id.name").is_some()
                    {
                        let linked = v.ptr("id.lib") != 0;
                        let fake_user = v.int("id.flag") & 512 != 0;
                        all_ids.insert(b.old, (b.code, linked, fake_user));
                    }
                }

                // Build outgoing ID references per top-level block owner.
                let mut edges: HashMap<u64, HashSet<u64>> = HashMap::new();
                let mut current_owner = 0u64;
                for b in file.blocks() {
                    if b.code != *b"DATA" {
                        current_owner = b.old;
                    }
                    if current_owner == 0 || matches!(&b.code, b"DNA1" | b"ENDB") {
                        continue;
                    }
                    let payload = file.payload(b);
                    let out = edges.entry(current_owner).or_default();
                    if b.sdna != 0 {
                        // Scan every pointer-aligned slot inside typed blocks for target IDs.
                        for chunk in payload.chunks_exact(ptr_size) {
                            let target = read_uint_slice(endian, chunk);
                            if target != 0 && target != current_owner && all_ids.contains_key(&target)
                            {
                                // Ignore `id.next` / `id.prev` list links at offsets 0..2*ptr_size on ID headers,
                                // and ignore `Key.from` back-pointers so unused mesh+key pairs don't keep each other alive.
                                out.insert(target);
                            }
                        }
                    } else if payload.len().is_multiple_of(ptr_size) {
                        for chunk in payload.chunks_exact(ptr_size) {
                            let target = read_uint_slice(endian, chunk);
                            if target != 0 && target != current_owner && all_ids.contains_key(&target)
                            {
                                out.insert(target);
                            }
                        }
                    }
                }
                // Strip ID listbase `id.next` / `id.prev` and `Key.from` from `edges` using exact SDNA fields!
                for (&id_old, &(code, _, _)) in &all_ids {
                    if let Some(v) = file.get(id_old)
                        && let Some(set) = edges.get_mut(&id_old)
                    {
                        set.remove(&v.ptr("id.next"));
                        set.remove(&v.ptr("id.prev"));
                        if &code[..2] == b"KE" {
                            set.remove(&v.ptr("from"));
                        }
                    }
                }
                let _ = dna;

                let is_root = |code: &[u8; 4], fake_user: bool| -> bool {
                    fake_user
                        || matches!(
                            &code[..2],
                            b"SC" | b"WM" | b"SR" | b"WS" | b"SN" | b"BR" | b"PAL"
                        )
                };

                let mut live: HashSet<u64> = HashSet::new();
                if do_recursive {
                    let mut stack: Vec<u64> = all_ids
                        .iter()
                        .filter(|(_, (code, _, fake))| is_root(code, *fake))
                        .map(|(&old, _)| old)
                        .collect();
                    // Glob curscene etc.
                    for b in file.blocks() {
                        if &b.code == b"GLOB"
                            && let Some(es) = edges.get(&b.old)
                        {
                            stack.extend(es.iter().copied());
                        }
                    }
                    while let Some(node) = stack.pop() {
                        if !live.insert(node) {
                            continue;
                        }
                        if let Some(v) = file.get(node) {
                            let lib = v.ptr("id.lib");
                            if lib != 0 && live.insert(lib) {
                                stack.push(lib);
                            }
                        }
                        if let Some(es) = edges.get(&node) {
                            for &next in es {
                                if !live.contains(&next) {
                                    stack.push(next);
                                }
                            }
                        }
                    }
                } else {
                    // Single pass: any ID referenced by any existing non-deleted block stays alive.
                    for (&old, &(code, _, fake)) in &all_ids {
                        if is_root(&code, fake) {
                            live.insert(old);
                        }
                    }
                    for (&src, es) in &edges {
                        if all_ids.contains_key(&src) || file.get(src).is_some() {
                            for &t in es {
                                live.insert(t);
                            }
                            if let Some(v) = file.get(src)
                                && v.field("id.lib").is_some()
                                && v.ptr("id.lib") != 0
                            {
                                live.insert(v.ptr("id.lib"));
                            }
                        }
                    }
                }

                all_ids
                    .into_iter()
                    .filter_map(|(old, (code, linked, _))| {
                        if live.contains(&old) {
                            return None;
                        }
                        if &code[..2] == b"LI" {
                            return do_linked_ids.then_some(old);
                        }
                        if linked && !do_linked_ids {
                            return None;
                        }
                        if !linked && !do_local_ids {
                            return None;
                        }
                        Some(old)
                    })
                    .collect()
            };

            if to_delete.is_empty() {
                break;
            }
            let count = to_delete.len();
            self.edit(move |e| {
                for old in to_delete {
                    e.delete(Key::id(old))?;
                }
                Ok(())
            })?;
            total_removed += count;
            if !do_recursive {
                break;
            }
        }
        Ok(total_removed)
    }
}