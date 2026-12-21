//! Real Blender action authoring for the native DOM.
//!
//! Keyframes live in the authored SDNA document as layered Blender 5.3
//! actions (slot, layer, keyframe strip, strip data, channel bag, F-Curve and
//! BezTriple array), with a fallback for legacy `bAction.curves` lists. The
//! evaluated BSG1 snapshot only sees the standard action data through the
//! blend bridge, so every edit here is real `.blend` animation data.

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError, unique_name};
use ba_blend::{Blend, Endian, Value};
use std::collections::HashSet;

const DEFAULT_FRAME_START: f32 = -1_048_574.0;
const DEFAULT_FRAME_END: f32 = 1_048_574.0;

#[derive(Clone, Copy, Debug)]
struct KeyData {
    frame: f32,
    value: f32,
    interpolation: u8,
    handle_left_type: u8,
    handle_right_type: u8,
    f1: u8,
    f2: u8,
    f3: u8,
    easing: u8,
    back: f32,
    amplitude: f32,
    period: f32,
}

impl KeyData {
    fn new(frame: f32, value: f32) -> Self {
        Self {
            frame,
            value,
            interpolation: 2,
            handle_left_type: 4,
            handle_right_type: 4,
            f1: 1,
            f2: 1,
            f3: 1,
            easing: 0,
            back: 0.0,
            amplitude: 0.0,
            period: 0.0,
        }
    }

    fn from_keyframe(key: &ba_blend::rig::Keyframe) -> Self {
        Self {
            frame: key.frame,
            value: key.value,
            interpolation: key.interpolation,
            handle_left_type: key.handle_left_type,
            handle_right_type: key.handle_right_type,
            f1: 1,
            f2: 1,
            f3: 1,
            easing: key.easing,
            back: key.back,
            amplitude: key.amplitude,
            period: key.period,
        }
    }
}

#[derive(Clone, Debug)]
struct CurveSpec {
    addr: u64,
    path_old: u64,
    bezt_old: u64,
    path: String,
    array_index: i32,
    keys: Vec<KeyData>,
}

struct Container {
    namespace_owner: u64,
    owner_key: Key,
    layered: bool,
    curves: Vec<CurveSpec>,
    alias_curves: HashSet<u64>,
}

struct NewCurve {
    key: Key,
    path_old: u64,
    bezt_old: u64,
}

struct AnimOwner {
    namespace_owner: u64,
    target_key: Key,
    code: &'static str,
    idtype: u16,
    owner_name: String,
    adt_old: u64,
    action_old: u64,
    slot_handle: i32,
    action_path: String,
}

#[derive(Clone)]
struct SlotInfo {
    old: u64,
    handle: i32,
}

struct ChosenStripPlan {
    old: u64,
    strip_data_old: u64,
    channelbag_addrs: Vec<u64>,
}

struct LayeredPlan {
    action_is_new: bool,
    action_old: u64,
    idroot: i32,
    last_slot_handle: i32,
    slot_addrs: Vec<u64>,
    chosen_slot: Option<SlotInfo>,
    new_slot_handle: i32,
    layer_addrs: Vec<u64>,
    chosen_layer: Option<(u64, Vec<u64>)>,
    strip_data_addrs: Vec<u64>,
    chosen_strip: Option<ChosenStripPlan>,
    chosen_bag: Option<u64>,
    curves: Vec<CurveSpec>,
    alias_curves: HashSet<u64>,
}

fn has_schema(file: &Blend<'_>, ty: &str, fields: &[&str]) -> bool {
    let dna = file.dna();
    let Some(index) = dna.find(ty) else {
        return false;
    };
    fields.iter().all(|field| dna.field(index, field).is_some())
}

fn has_field(file: &Blend<'_>, ty: &str, field: &str) -> bool {
    has_schema(file, ty, &[field])
}

fn layered_supported(file: &Blend<'_>) -> bool {
    has_schema(
        file,
        "bAction",
        &[
            "slot_array",
            "slot_array_num",
            "layer_array",
            "layer_array_num",
            "strip_keyframe_data_array",
            "strip_keyframe_data_array_num",
        ],
    ) && has_schema(file, "ActionSlot", &["idtype", "handle"])
        && (has_field(file, "ActionSlot", "name") || has_field(file, "ActionSlot", "identifier"))
        && has_schema(file, "ActionLayer", &["strip_array", "strip_array_num"])
        && has_schema(file, "ActionStrip", &["strip_type", "data_index"])
        && has_schema(
            file,
            "ActionStripKeyframeData",
            &["channelbag_array", "channelbag_array_num"],
        )
        && has_schema(
            file,
            "ActionChannelBag",
            &["slot_handle", "fcurve_array", "fcurve_array_num"],
        )
        && has_schema(file, "FCurve", &["bezt", "totvert", "array_index"])
        && has_schema(file, "BezTriple", &["vec", "ipo"])
}

fn decode_ptr(bytes: &[u8], endian: Endian, width: usize) -> Option<u64> {
    match width {
        4 => Some(endian.u32(bytes.get(..4)?.try_into().ok()?) as u64),
        _ => Some(endian.u64(bytes.get(..8)?.try_into().ok()?)),
    }
}

fn encode_ptr(value: u64, endian: Endian, width: usize) -> Vec<u8> {
    match (endian, width) {
        (Endian::Little, 4) => (value as u32).to_le_bytes().to_vec(),
        (Endian::Big, 4) => (value as u32).to_be_bytes().to_vec(),
        (Endian::Little, _) => value.to_le_bytes().to_vec(),
        (Endian::Big, _) => value.to_be_bytes().to_vec(),
    }
}

fn read_addr(e: &mut Edit<'_>, key: Key, field: &str) -> Result<u64> {
    let endian = e.file.header().endian;
    let width = e.file.header().pointer_size;
    let bytes = e.field(key, field)?;
    decode_ptr(bytes, endian, width)
        .ok_or_else(|| ShimError::invalid(format!("invalid pointer field {field}")))
}

/// Read a raw pointer array belonging to a file value (an ID or one of its
/// owned records). The array itself is an untyped DATA block.
fn value_addr_array(file: &Blend<'_>, value: Value<'_>, field: &str, num_field: &str) -> Vec<u64> {
    let count = value.int(num_field);
    if count <= 0 {
        return Vec::new();
    }
    let Some(data) = value.data(field) else {
        return Vec::new();
    };
    let header = file.header();
    let width = header.pointer_size;
    data.chunks_exact(width)
        .take(count as usize)
        .filter_map(|chunk| decode_ptr(chunk, header.endian, width))
        .collect()
}

fn write_ptr_array(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    key: Key,
    ptr_field: &str,
    num_field: &str,
    addrs: &[u64],
) -> Result<()> {
    let header = e.file.header();
    let old_ptr = read_addr(e, key, ptr_field)?;
    let mut bytes = Vec::with_capacity(addrs.len() * header.pointer_size);
    for &addr in addrs {
        bytes.extend_from_slice(&encode_ptr(addr, header.endian, header.pointer_size));
    }
    let new_ptr = if addrs.is_empty() {
        0
    } else {
        e.raw(namespace_owner, &bytes)?.old
    };
    e.ptr(key, ptr_field, new_ptr)?;
    e.int(key, num_field, addrs.len() as i64)?;
    if old_ptr != 0 && old_ptr != new_ptr {
        let _ = e.delete(Key::data(namespace_owner, old_ptr));
    }
    Ok(())
}

/// Write an inline character array or allocate a separate raw C string when
/// the SDNA field is a pointer. Returns the allocated address (or 0 inline).
fn write_text_field(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    key: Key,
    ty: &str,
    field: &str,
    value: &str,
) -> Result<u64> {
    if value.contains('\0') {
        return Err(ShimError::value("NUL in text field"));
    }
    let (pointer, size) = {
        let dna = e.file.dna();
        let index = dna
            .find(ty)
            .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))?;
        let f = dna
            .field(index, field)
            .ok_or_else(|| ShimError::missing(format!("missing {ty}.{field}")))?;
        (f.pointer, f.size)
    };
    if pointer {
        let mut bytes = value.as_bytes().to_vec();
        bytes.push(0);
        let raw = e.raw(namespace_owner, &bytes)?;
        e.ptr(key, field, raw.old)?;
        return Ok(raw.old);
    }
    if size <= 1 {
        return Err(ShimError::range(format!("{ty}.{field} too small")));
    }
    let max = size - 1;
    let mut len = value.len().min(max);
    while len > 0 && !value.is_char_boundary(len) {
        len -= 1;
    }
    e.string(key, field, &value[..len])?;
    Ok(0)
}

fn fcurve_path_field(file: &Blend<'_>) -> Result<&'static str> {
    if has_field(file, "FCurve", "rna_path") {
        Ok("rna_path")
    } else if has_field(file, "FCurve", "rna_path_ptr") {
        Ok("rna_path_ptr")
    } else {
        Err(ShimError::unsupported("FCurve has no RNA path field"))
    }
}

fn slot_name_field(file: &Blend<'_>) -> &'static str {
    if has_field(file, "ActionSlot", "name") {
        "name"
    } else {
        "identifier"
    }
}

#[derive(Clone, Copy)]
struct FieldOffset {
    offset: usize,
    size: usize,
}

struct BezLayout {
    size: usize,
    vec: FieldOffset,
    ipo: Option<FieldOffset>,
    h1: Option<FieldOffset>,
    h2: Option<FieldOffset>,
    f1: Option<FieldOffset>,
    f2: Option<FieldOffset>,
    f3: Option<FieldOffset>,
    easing: Option<FieldOffset>,
    back: Option<FieldOffset>,
    amplitude: Option<FieldOffset>,
    period: Option<FieldOffset>,
}

fn bez_layout(file: &Blend<'_>) -> Result<BezLayout> {
    let dna = file.dna();
    let index = dna
        .find("BezTriple")
        .ok_or_else(|| ShimError::unsupported("missing BezTriple SDNA"))?;
    let structure = dna
        .structure(index)
        .ok_or_else(|| ShimError::unsupported("invalid BezTriple SDNA"))?;
    let get = |name: &str| {
        dna.field(index, name).map(|field| FieldOffset {
            offset: field.offset,
            size: field.size,
        })
    };
    let vec = get("vec").ok_or_else(|| ShimError::unsupported("BezTriple has no vec"))?;
    if vec.size != 36 {
        return Err(ShimError::unsupported("unexpected BezTriple vec layout"));
    }
    Ok(BezLayout {
        size: structure.size,
        vec,
        ipo: get("ipo"),
        h1: get("h1"),
        h2: get("h2"),
        f1: get("f1"),
        f2: get("f2"),
        f3: get("f3"),
        easing: get("easing"),
        back: get("back"),
        amplitude: get("amplitude"),
        period: get("period"),
    })
}

fn put_uint(dst: &mut [u8], offset: usize, size: usize, value: u64, endian: Endian) -> Result<()> {
    let end = offset
        .checked_add(size)
        .ok_or_else(|| ShimError::invalid("field offset overflow"))?;
    let slot = dst
        .get_mut(offset..end)
        .ok_or_else(|| ShimError::invalid("field outside block"))?;
    match endian {
        Endian::Little => slot.copy_from_slice(&value.to_le_bytes()[..size]),
        Endian::Big => slot.copy_from_slice(&value.to_be_bytes()[8 - size..]),
    }
    Ok(())
}

fn put_f32(dst: &mut [u8], offset: usize, value: f32, endian: Endian) -> Result<()> {
    put_uint(dst, offset, 4, u64::from(value.to_bits()), endian)
}

fn put_optional_uint(
    dst: &mut [u8],
    base: usize,
    field: Option<FieldOffset>,
    value: u64,
    endian: Endian,
) -> Result<()> {
    if let Some(field) = field {
        put_uint(dst, base + field.offset, field.size, value, endian)?;
    }
    Ok(())
}

fn create_bezts(e: &mut Edit<'_>, namespace_owner: u64, keys: &[KeyData]) -> Result<Key> {
    if keys.is_empty() || keys.len() > 1_000_000 {
        return Err(ShimError::range("invalid keyframe count"));
    }
    if keys.iter().any(|k| {
        !k.frame.is_finite()
            || !k.value.is_finite()
            || !k.back.is_finite()
            || !k.amplitude.is_finite()
            || !k.period.is_finite()
    }) {
        return Err(ShimError::value("non-finite keyframe"));
    }
    let layout = bez_layout(e.file)?;
    let endian = e.file.header().endian;
    let block = e.add(namespace_owner, "BezTriple", keys.len())?;
    let bytes = e.bytes_mut(block)?;
    for (i, key) in keys.iter().enumerate() {
        let base = i
            .checked_mul(layout.size)
            .ok_or_else(|| ShimError::range("keyframe array overflow"))?;
        let prev = i.checked_sub(1).and_then(|j| keys.get(j));
        let next = keys.get(i + 1);
        let dx0 = prev.map_or_else(
            || next.map_or(1.0, |q| q.frame - key.frame),
            |q| key.frame - q.frame,
        );
        let dx1 = next.map_or(dx0, |q| q.frame - key.frame);
        if dx0 <= 0.0 || dx1 <= 0.0 {
            return Err(ShimError::range("unordered keyframes"));
        }
        let slope = match (prev, next) {
            (Some(a), Some(b)) => {
                let left = (key.value - a.value) / (key.frame - a.frame);
                let right = (b.value - key.value) / (b.frame - key.frame);
                if left * right > 0.0 {
                    (left + right) * 0.5
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        let coords = [
            key.frame - dx0 / 3.0,
            key.value - slope * dx0 / 3.0,
            0.0,
            key.frame,
            key.value,
            0.0,
            key.frame + dx1 / 3.0,
            key.value + slope * dx1 / 3.0,
            0.0,
        ];
        for (j, value) in coords.into_iter().enumerate() {
            put_f32(bytes, base + layout.vec.offset + j * 4, value, endian)?;
        }
        put_optional_uint(
            bytes,
            base,
            layout.ipo,
            u64::from(key.interpolation),
            endian,
        )?;
        put_optional_uint(
            bytes,
            base,
            layout.h1,
            u64::from(key.handle_left_type),
            endian,
        )?;
        put_optional_uint(
            bytes,
            base,
            layout.h2,
            u64::from(key.handle_right_type),
            endian,
        )?;
        put_optional_uint(bytes, base, layout.f1, u64::from(key.f1), endian)?;
        put_optional_uint(bytes, base, layout.f2, u64::from(key.f2), endian)?;
        put_optional_uint(bytes, base, layout.f3, u64::from(key.f3), endian)?;
        put_optional_uint(bytes, base, layout.easing, u64::from(key.easing), endian)?;
        if let Some(field) = layout.back {
            put_f32(bytes, base + field.offset, key.back, endian)?;
        }
        if let Some(field) = layout.amplitude {
            put_f32(bytes, base + field.offset, key.amplitude, endian)?;
        }
        if let Some(field) = layout.period {
            put_f32(bytes, base + field.offset, key.period, endian)?;
        }
    }
    Ok(block)
}

fn create_fcurve(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    path: &str,
    array_index: i32,
    keys: &[KeyData],
) -> Result<NewCurve> {
    let path_field = fcurve_path_field(e.file)?;
    let bezt = create_bezts(e, namespace_owner, keys)?;
    let curve = e.add(namespace_owner, "FCurve", 1)?;
    let path_old = write_text_field(e, namespace_owner, curve, "FCurve", path_field, path)?;
    e.ptr(curve, "bezt", bezt.old)?;
    e.int(curve, "totvert", keys.len() as i64)?;
    e.int(curve, "array_index", i64::from(array_index))?;
    if has_field(e.file, "FCurve", "flag") {
        e.int(curve, "flag", 7)?;
    }
    if has_field(e.file, "FCurve", "auto_smoothing") {
        e.int(curve, "auto_smoothing", 1)?;
    }
    Ok(NewCurve {
        key: curve,
        path_old,
        bezt_old: bezt.old,
    })
}

fn update_fcurve(e: &mut Edit<'_>, namespace_owner: u64, curve: &mut CurveSpec) -> Result<()> {
    let bezt = create_bezts(e, namespace_owner, &curve.keys)?;
    let key = Key::data(namespace_owner, curve.addr);
    e.ptr(key, "bezt", bezt.old)?;
    e.int(key, "totvert", curve.keys.len() as i64)?;
    if curve.bezt_old != 0 {
        let _ = e.delete(Key::data(namespace_owner, curve.bezt_old));
    }
    curve.bezt_old = bezt.old;
    Ok(())
}

fn insert_key(keys: &mut Vec<KeyData>, frame: f32, value: f32) {
    if let Some(existing) = keys.iter_mut().find(|key| key.frame == frame) {
        existing.value = value;
        return;
    }
    keys.push(KeyData::new(frame, value));
    keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
}

fn curve_matches(curve_index: i32, wanted: i32) -> bool {
    wanted == -1 || curve_index == wanted || (wanted == 0 && curve_index == -1)
}

fn upsert_curve(
    e: &mut Edit<'_>,
    container: &mut Container,
    path: &str,
    array_index: i32,
    frame: f32,
    value: f32,
) -> Result<()> {
    if let Some(index) = container
        .curves
        .iter()
        .position(|curve| curve.path == path && curve_matches(curve.array_index, array_index))
    {
        let mut curve = container.curves[index].clone();
        insert_key(&mut curve.keys, frame, value);
        update_fcurve(e, container.namespace_owner, &mut curve)?;
        container.curves[index] = curve;
    } else {
        let keys = vec![KeyData::new(frame, value)];
        let curve = create_fcurve(e, container.namespace_owner, path, array_index, &keys)?;
        if !container.layered {
            e.push(container.owner_key, "curves", curve.key)?;
        }
        container.curves.push(CurveSpec {
            addr: curve.key.old,
            path_old: curve.path_old,
            bezt_old: curve.bezt_old,
            path: path.to_owned(),
            array_index,
            keys,
        });
    }
    Ok(())
}

fn delete_curve_blocks(
    e: &mut Edit<'_>,
    namespace_owner: u64,
    layered: bool,
    aliased: bool,
    addr: u64,
    bezt_old: u64,
    path_old: u64,
) -> Result<()> {
    let key = Key::data(namespace_owner, addr);
    if layered {
        if aliased {
            e.unlink(Key::id(namespace_owner), "curves", key)?;
        }
    } else {
        e.unlink(Key::id(namespace_owner), "curves", key)?;
    }
    if bezt_old != 0 {
        let _ = e.delete(Key::data(namespace_owner, bezt_old));
    }
    if path_old != 0 {
        let _ = e.delete(Key::data(namespace_owner, path_old));
    }
    e.delete(key)?;
    Ok(())
}

fn delete_keys(
    e: &mut Edit<'_>,
    container: &mut Container,
    path: &str,
    array_index: i32,
    frame: f32,
) -> Result<bool> {
    let mut removed = false;
    let mut index = 0;
    while index < container.curves.len() {
        let matches = container.curves[index].path == path
            && curve_matches(container.curves[index].array_index, array_index);
        if !matches {
            index += 1;
            continue;
        }
        let before = container.curves[index].keys.len();
        container.curves[index]
            .keys
            .retain(|key| key.frame != frame);
        if container.curves[index].keys.len() == before {
            index += 1;
            continue;
        }
        removed = true;
        if container.curves[index].keys.is_empty() {
            let curve = container.curves.remove(index);
            delete_curve_blocks(
                e,
                container.namespace_owner,
                container.layered,
                container.alias_curves.contains(&curve.addr),
                curve.addr,
                curve.bezt_old,
                curve.path_old,
            )?;
        } else {
            let mut curve = container.curves[index].clone();
            update_fcurve(e, container.namespace_owner, &mut curve)?;
            container.curves[index] = curve;
            index += 1;
        }
    }
    Ok(removed)
}

fn finalize_container(e: &mut Edit<'_>, container: &Container) -> Result<()> {
    if container.layered {
        let addrs: Vec<u64> = container.curves.iter().map(|curve| curve.addr).collect();
        write_ptr_array(
            e,
            container.namespace_owner,
            container.owner_key,
            "fcurve_array",
            "fcurve_array_num",
            &addrs,
        )?;
    }
    Ok(())
}

fn curve_spec_from_file(
    action_value: Value<'_>,
    curve: &ba_blend::rig::FCurve,
    path_field: &str,
) -> CurveSpec {
    let (path_old, bezt_old) = action_value
        .get(curve.old)
        .map_or((0, 0), |value| (value.ptr(path_field), value.ptr("bezt")));
    CurveSpec {
        addr: curve.old,
        path_old,
        bezt_old,
        path: curve.rna_path.clone(),
        array_index: curve.array_index,
        keys: curve.keyframes.iter().map(KeyData::from_keyframe).collect(),
    }
}

fn plan_layered(
    file: &Blend<'_>,
    action_old: Option<u64>,
    slot_hint: i32,
    code: &str,
    owner_name: &str,
) -> Result<LayeredPlan> {
    let Some(action_old) = action_old else {
        return Ok(LayeredPlan {
            action_is_new: true,
            action_old: 0,
            idroot: 0,
            last_slot_handle: 0,
            slot_addrs: Vec::new(),
            chosen_slot: None,
            new_slot_handle: 1,
            layer_addrs: Vec::new(),
            chosen_layer: None,
            strip_data_addrs: Vec::new(),
            chosen_strip: None,
            chosen_bag: None,
            curves: Vec::new(),
            alias_curves: HashSet::new(),
        });
    };
    let action_value = file
        .get(action_old)
        .filter(|value| value.ty() == "bAction")
        .ok_or_else(|| ShimError::missing(format!("missing action {action_old:#x}")))?;
    let parsed = ba_blend::rig::action(action_value)
        .ok_or_else(|| ShimError::invalid("invalid action block"))?;
    let path_field = fcurve_path_field(file)?;
    let slot_addrs = value_addr_array(file, action_value, "slot_array", "slot_array_num");
    let layer_addrs = value_addr_array(file, action_value, "layer_array", "layer_array_num");
    let strip_data_addrs = value_addr_array(
        file,
        action_value,
        "strip_keyframe_data_array",
        "strip_keyframe_data_array_num",
    );
    let alias_curves: HashSet<u64> = action_value.list("curves").map(|v| v.old()).collect();
    let desired = format!("{code}{owner_name}");
    let chosen_slot = if slot_hint != 0 {
        parsed
            .slots
            .iter()
            .find(|slot| slot.handle == slot_hint)
            .cloned()
    } else {
        None
    }
    .or_else(|| {
        parsed
            .slots
            .iter()
            .find(|slot| slot.name == desired)
            .cloned()
    });
    let last_slot_handle = action_value.int("last_slot_handle") as i32;
    let max_handle = parsed
        .slots
        .iter()
        .map(|slot| slot.handle)
        .max()
        .unwrap_or(0);
    let new_slot_handle = last_slot_handle.max(max_handle).max(0).saturating_add(1);
    let handle_for_bag = chosen_slot
        .as_ref()
        .map_or(new_slot_handle, |slot| slot.handle);

    let chosen_layer_parsed = parsed
        .layers
        .iter()
        .find(|layer| {
            layer.strips.iter().any(|strip| {
                strip.strip_type == 0
                    && strip.data_index >= 0
                    && (strip.data_index as usize) < strip_data_addrs.len()
            })
        })
        .or_else(|| parsed.layers.first());
    let mut chosen_layer = None;
    let mut chosen_strip = None;
    let mut chosen_bag = None;
    let mut curves = Vec::new();
    if let Some(layer) = chosen_layer_parsed {
        let layer_value = action_value
            .get(layer.old)
            .ok_or_else(|| ShimError::invalid("missing action layer"))?;
        let strip_addrs = value_addr_array(file, layer_value, "strip_array", "strip_array_num");
        chosen_layer = Some((layer.old, strip_addrs));
        if let Some(strip) = layer.strips.iter().find(|strip| {
            strip.strip_type == 0
                && strip.data_index >= 0
                && (strip.data_index as usize) < strip_data_addrs.len()
        }) {
            let strip_data_old = strip_data_addrs[strip.data_index as usize];
            let strip_data_value = action_value
                .get(strip_data_old)
                .ok_or_else(|| ShimError::invalid("missing strip keyframe data"))?;
            let channelbag_addrs = value_addr_array(
                file,
                strip_data_value,
                "channelbag_array",
                "channelbag_array_num",
            );
            if let Some(bag) = strip
                .channelbags
                .iter()
                .find(|bag| bag.slot_handle == handle_for_bag)
            {
                chosen_bag = Some(bag.old);
                curves = bag
                    .fcurves
                    .iter()
                    .map(|curve| curve_spec_from_file(action_value, curve, path_field))
                    .collect();
            }
            chosen_strip = Some(ChosenStripPlan {
                old: strip.old,
                strip_data_old,
                channelbag_addrs,
            });
        }
    }
    Ok(LayeredPlan {
        action_is_new: false,
        action_old,
        idroot: action_value.int("idroot") as i32,
        last_slot_handle,
        slot_addrs,
        chosen_slot: chosen_slot.map(|slot| SlotInfo {
            old: slot.old,
            handle: slot.handle,
        }),
        new_slot_handle,
        layer_addrs,
        chosen_layer,
        strip_data_addrs,
        chosen_strip,
        chosen_bag,
        curves,
        alias_curves,
    })
}

fn id_code(ty: &str) -> Result<&'static str> {
    let code = Kind::from_type(ty).code();
    if !code.is_empty() {
        return Ok(code);
    }
    match ty {
        "bNodeTree" => Ok("NT"),
        "Material" => Ok("MA"),
        "Armature" | "bArmature" => Ok("AR"),
        "Collection" => Ok("GR"),
        "World" => Ok("WO"),
        _ => Err(ShimError::unsupported(format!(
            "unsupported animation owner {ty}"
        ))),
    }
}

fn escape_rna_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch == '"' || ch == '\\' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

impl NativeEngine {
    fn animation_owner(&self, h: Handle, path: &str) -> Result<AnimOwner> {
        let value = self.value(h)?;
        let file = self.document();
        let mut target = value;
        let mut namespace_owner = h.key.owner;
        let mut action_path = path.to_owned();
        let ty = value.ty();
        if ty == "Bone" {
            let armature = h.key.owner;
            let object = file
                .ids("OB")
                .find(|object| object.ptr("data") == armature)
                .ok_or_else(|| ShimError::missing("no object using this armature"))?;
            target = object;
            namespace_owner = object.old();
            if !action_path.starts_with("pose.bones") {
                let bone = value.string("name");
                action_path = format!("pose.bones[\"{}\"].{}", escape_rna_name(bone), action_path);
            }
        } else if !matches!(ty, "bNodeTree") && target.field("adt").is_none() {
            // Animating a shader node or socket targets the containing node
            // tree (the embedded tree lives in the material's DATA namespace).
            let owner = file
                .get(h.key.owner)
                .ok_or_else(|| ShimError::removed("missing owning ID"))?;
            let (tree, tree_namespace) = if owner.ty() == "Material" {
                let tree = owner
                    .follow("nodetree")
                    .filter(|tree| tree.ty() == "bNodeTree")
                    .ok_or_else(|| ShimError::missing("material has no node tree"))?;
                (tree, owner.old())
            } else if owner.ty() == "bNodeTree" {
                (owner, owner.old())
            } else {
                return Err(ShimError::unsupported(format!(
                    "{ty} has no animation data"
                )));
            };
            target = tree;
            namespace_owner = tree_namespace;
            if path == "default_value" {
                if let Some(tree) = file.node_trees().find(|tree| {
                    tree.nodes
                        .iter()
                        .any(|node| node.inputs.iter().any(|socket| socket.old == value.old()))
                }) && let Some((node, socket_index)) = tree.nodes.iter().find_map(|node| {
                    node.inputs
                        .iter()
                        .position(|socket| socket.old == value.old())
                        .map(|index| (node, index))
                }) {
                    let socket = &node.inputs[socket_index];
                    let node_name = if node.name.is_empty() {
                        &node.label
                    } else {
                        &node.name
                    };
                    let socket_name = if socket.identifier.is_empty() {
                        &socket.name
                    } else {
                        &socket.identifier
                    };
                    action_path = format!(
                        "nodes[\"{}\"].inputs[\"{}\"].default_value",
                        escape_rna_name(node_name),
                        escape_rna_name(socket_name)
                    );
                }
            } else if !action_path.starts_with("nodes[") {
                action_path = path.to_owned();
            }
        }
        if target.field("adt").is_none() {
            return Err(ShimError::unsupported(format!(
                "{} has no animation data",
                target.ty()
            )));
        }
        let target_old = target.old();
        if file.block(target_old).is_some_and(|b| b.code != *b"DATA") {
            namespace_owner = target_old;
        }
        let code = id_code(target.ty())?;
        let owner_name = target.id_name().to_owned();
        if owner_name.is_empty() {
            return Err(ShimError::value("animation owner has no name"));
        }
        let idtype =
            u16::from_le_bytes(code.as_bytes().try_into().map_err(|_| {
                ShimError::unsupported("animation owner ID code must be two bytes")
            })?);
        let adt_old = target.ptr("adt");
        let (action_old, slot_handle) = if adt_old != 0 {
            let adt = target
                .follow("adt")
                .filter(|adt| adt.ty() == "AnimData")
                .ok_or_else(|| ShimError::invalid("invalid animation data"))?;
            let slot_field = if adt.field("slot_handle").is_some() {
                "slot_handle"
            } else {
                "action_slot_handle"
            };
            (adt.ptr("action"), adt.int(slot_field) as i32)
        } else {
            (0, 0)
        };
        let action_old = if action_old != 0
            && file
                .get(action_old)
                .is_some_and(|action| action.ty() == "bAction")
        {
            action_old
        } else {
            0
        };
        let target_key = if namespace_owner == target_old {
            Key::id(target_old)
        } else {
            Key::data(namespace_owner, target_old)
        };
        Ok(AnimOwner {
            namespace_owner,
            target_key,
            code,
            idtype,
            owner_name,
            adt_old,
            action_old,
            slot_handle,
            action_path,
        })
    }

    fn read_property_components(
        &self,
        h: Handle,
        path: &str,
        index: i32,
    ) -> Result<Vec<(i32, f32)>> {
        let values = self.property_values(h, path)?;
        if values.is_empty() {
            return Err(ShimError::missing(format!("property {path:?}")));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ShimError::value(format!("non-finite property {path:?}")));
        }
        if index < -1 {
            return Err(ShimError::range(format!("invalid array index {index}")));
        }
        if index == -1 {
            return Ok(values
                .into_iter()
                .enumerate()
                .map(|(i, value)| (i as i32, value))
                .collect());
        }
        let i = index as usize;
        values
            .get(i)
            .copied()
            .map(|value| vec![(index, value)])
            .ok_or_else(|| ShimError::range(format!("array index {index} out of range")))
    }

    fn property_values(&self, h: Handle, path: &str) -> Result<Vec<f32>> {
        if let Some(key) = custom_property_key(path) {
            let json = self.idprop_get(h, key)?;
            return json_components(&json);
        }
        match self.get_json(h, path) {
            Ok(json) => json_components(&json),
            Err(error) => {
                let value = self.value(h)?;
                simple_property_values(self.document(), value, path).ok_or(error)
            }
        }
    }

    fn frame_f32(&self, frame: Option<f64>) -> Result<f32> {
        let frame = frame.unwrap_or_else(|| f64::from(self.frame()));
        if !frame.is_finite() {
            return Err(ShimError::value("non-finite keyframe frame"));
        }
        let frame = frame as f32;
        if !frame.is_finite() {
            return Err(ShimError::range("keyframe frame outside range"));
        }
        Ok(frame)
    }

    pub fn keyframe_insert(
        &mut self,
        h: Handle,
        path: &str,
        index: i32,
        frame: Option<f64>,
    ) -> Result<()> {
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        self.writable(h)?;
        self.check_driven(h, path)?;
        let frame = self.frame_f32(frame)?;
        let targets = self.read_property_components(h, path, index)?;
        let owner = self.animation_owner(h, path)?;
        let action_path = owner.action_path.clone();
        self.edit(move |e| {
            let mut container = prepared_container(e, &owner)?;
            for (array_index, value) in targets {
                upsert_curve(e, &mut container, &action_path, array_index, frame, value)?;
            }
            finalize_container(e, &container)?;
            Ok(())
        })
    }

    pub fn keyframe_delete(
        &mut self,
        h: Handle,
        path: &str,
        index: i32,
        frame: Option<f64>,
    ) -> Result<bool> {
        if path.is_empty() || path.contains('\0') || path.len() > 4096 {
            return Err(ShimError::value("invalid animation data path"));
        }
        if index < -1 {
            return Err(ShimError::range(format!("invalid array index {index}")));
        }
        self.writable(h)?;
        self.check_driven(h, path)?;
        let frame = self.frame_f32(frame)?;
        let owner = self.animation_owner(h, path)?;
        let action_path = owner.action_path.clone();
        self.edit(move |e| {
            let Some(mut container) = existing_container(e.file, &owner)? else {
                return Ok(false);
            };
            let removed = delete_keys(e, &mut container, &action_path, index, frame)?;
            if removed {
                finalize_container(e, &container)?;
            }
            Ok(removed)
        })
    }
}

fn json_number(value: &serde_json::Value) -> Option<f32> {
    match value {
        serde_json::Value::Number(number) => number.as_f64().map(|value| value as f32),
        serde_json::Value::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn json_components(value: &serde_json::Value) -> Result<Vec<f32>> {
    match value {
        serde_json::Value::Number(_) | serde_json::Value::Bool(_) => json_number(value)
            .map(|v| vec![v])
            .ok_or_else(|| ShimError::value("invalid scalar property")),
        serde_json::Value::Array(values) => values
            .iter()
            .map(|value| {
                json_number(value).ok_or_else(|| ShimError::value("invalid vector property"))
            })
            .collect(),
        serde_json::Value::Object(map) => {
            if let (Some(w), Some(x), Some(y), Some(z)) =
                (map.get("w"), map.get("x"), map.get("y"), map.get("z"))
            {
                return [w, x, y, z]
                    .into_iter()
                    .map(|value| {
                        json_number(value)
                            .ok_or_else(|| ShimError::value("invalid quaternion property"))
                    })
                    .collect();
            }
            if let (Some(x), Some(y), Some(z)) = (map.get("x"), map.get("y"), map.get("z")) {
                return [x, y, z]
                    .into_iter()
                    .map(|value| {
                        json_number(value)
                            .ok_or_else(|| ShimError::value("invalid vector property"))
                    })
                    .collect();
            }
            Err(ShimError::value("property is not numeric"))
        }
        _ => Err(ShimError::value("property is not numeric")),
    }
}

fn read_field_floats(file: &Blend<'_>, value: Value<'_>, field: &str) -> Option<Vec<f32>> {
    let field_value = value.field(field)?;
    let endian = file.header().endian;
    let bytes = field_value.bytes();
    match field_value.ty() {
        "float" => Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| endian.f32(chunk))
                .collect(),
        ),
        "double" => Some(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&chunk| f64::from_bits(endian.u64(chunk)) as f32)
                .collect(),
        ),
        "int" => {
            let chunk: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
            Some(vec![endian.u32(chunk) as i32 as f32])
        }
        "uint" => {
            let chunk: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
            Some(vec![endian.u32(chunk) as f32])
        }
        "short" => {
            let chunk: [u8; 2] = bytes.get(..2)?.try_into().ok()?;
            Some(vec![endian.u16(chunk) as i16 as f32])
        }
        "ushort" => {
            let chunk: [u8; 2] = bytes.get(..2)?.try_into().ok()?;
            Some(vec![endian.u16(chunk) as f32])
        }
        "char" => Some(vec![*bytes.first()? as i8 as f32]),
        "uchar" | "bool" => Some(vec![f32::from(*bytes.first()?)]),
        _ => None,
    }
}

fn simple_property_values(file: &Blend<'_>, value: Value<'_>, path: &str) -> Option<Vec<f32>> {
    if path.is_empty() || path.contains('.') || path.contains('[') {
        return None;
    }
    let ty = value.ty();
    if ty == "Object" {
        match path {
            "location" => return read_field_floats(file, value, "loc"),
            "rotation_euler" => return read_field_floats(file, value, "rot"),
            "rotation_quaternion" => return read_field_floats(file, value, "quat"),
            "rotation_axis_angle" => {
                let angle = read_field_floats(file, value, "rotAngle")?
                    .first()
                    .copied()?;
                let axis = read_field_floats(file, value, "rotAxis")?;
                if axis.len() < 3 {
                    return None;
                }
                return Some(vec![angle, axis[0], axis[1], axis[2]]);
            }
            "scale" => {
                return read_field_floats(file, value, "scale")
                    .or_else(|| read_field_floats(file, value, "size"));
            }
            "delta_location" => return read_field_floats(file, value, "dloc"),
            "delta_rotation_euler" => return read_field_floats(file, value, "drot"),
            "delta_rotation_quaternion" => return read_field_floats(file, value, "dquat"),
            "delta_scale" => return read_field_floats(file, value, "dscale"),
            "rotation_mode" => return read_field_floats(file, value, "rotmode"),
            _ => {}
        }
    }
    if ty == "bNodeSocket"
        && path == "default_value"
        && let Some(default) = value.follow("default_value")
    {
        return read_field_floats(file, default, "value");
    }
    if ty == "Camera" {
        let field = match path {
            "sensor_width" => Some("sensor_x"),
            "sensor_height" => Some("sensor_y"),
            _ => None,
        };
        if let Some(field) = field {
            return read_field_floats(file, value, field);
        }
    }
    if (ty == "Lamp" || ty == "Light") && path == "energy" {
        return read_field_floats(file, value, "energy_new")
            .or_else(|| read_field_floats(file, value, "energy"));
    }
    read_field_floats(file, value, path)
}

fn attach_adt(
    e: &mut Edit<'_>,
    owner: &AnimOwner,
    action_old: u64,
    slot_handle: i32,
) -> Result<()> {
    let adt_key = if owner.adt_old != 0 {
        Key::data(owner.namespace_owner, owner.adt_old)
    } else {
        let adt = e.add(owner.namespace_owner, "AnimData", 1)?;
        e.ptr(owner.target_key, "adt", adt.old)?;
        adt
    };
    e.ptr(adt_key, "action", action_old)?;
    let slot_field = if has_field(e.file, "AnimData", "slot_handle") {
        "slot_handle"
    } else if has_field(e.file, "AnimData", "action_slot_handle") {
        "action_slot_handle"
    } else {
        return Err(ShimError::unsupported("AnimData has no slot handle"));
    };
    e.int(adt_key, slot_field, i64::from(slot_handle))?;
    if has_field(e.file, "AnimData", "act_influence") {
        e.floats(adt_key, "act_influence", &[1.0])?;
    }
    if has_field(e.file, "AnimData", "slot_name") {
        let slot_name = format!("{}{}", owner.code, owner.owner_name);
        let _ = write_text_field(
            e,
            owner.namespace_owner,
            adt_key,
            "AnimData",
            "slot_name",
            &slot_name,
        );
    }
    Ok(())
}

fn prepared_container(e: &mut Edit<'_>, owner: &AnimOwner) -> Result<Container> {
    let file = e.file;
    let supported = layered_supported(file);
    if owner.action_old != 0 {
        let action_value = file
            .get(owner.action_old)
            .filter(|value| value.ty() == "bAction");
        let Some(action_value) = action_value else {
            return Err(ShimError::missing(format!(
                "missing action {:#x}",
                owner.action_old
            )));
        };
        let parsed = ba_blend::rig::action(action_value)
            .ok_or_else(|| ShimError::invalid("invalid action block"))?;
        let use_layered = !parsed.layers.is_empty() || (parsed.fcurves.is_empty() && supported);
        if !use_layered {
            let path_field = fcurve_path_field(file)?;
            let curves = parsed
                .fcurves
                .iter()
                .map(|curve| curve_spec_from_file(action_value, curve, path_field))
                .collect();
            attach_adt(e, owner, owner.action_old, owner.slot_handle)?;
            return Ok(Container {
                namespace_owner: owner.action_old,
                owner_key: Key::id(owner.action_old),
                layered: false,
                curves,
                alias_curves: HashSet::new(),
            });
        }
        if !supported {
            return Err(ShimError::unsupported(
                "layered actions are not supported by this blend schema",
            ));
        }
        let plan = plan_layered(
            file,
            Some(owner.action_old),
            owner.slot_handle,
            owner.code,
            &owner.owner_name,
        )?;
        return prepare_layered(e, owner, plan);
    }
    if supported {
        let plan = plan_layered(file, None, 0, owner.code, &owner.owner_name)?;
        return prepare_layered(e, owner, plan);
    }
    // Very old files without layered action fields get a legacy curves list.
    let name = unique_name(file, Kind::Action, &format!("{}Action", owner.owner_name))?;
    let action = e.add_id(Kind::Action, &name)?;
    if has_field(file, "bAction", "idroot") {
        e.int(action, "idroot", i64::from(owner.idtype))?;
    }
    attach_adt(e, owner, action.old, 0)?;
    Ok(Container {
        namespace_owner: action.old,
        owner_key: action,
        layered: false,
        curves: Vec::new(),
        alias_curves: HashSet::new(),
    })
}

fn prepare_layered(e: &mut Edit<'_>, owner: &AnimOwner, plan: LayeredPlan) -> Result<Container> {
    let file = e.file;
    let action_key = if plan.action_is_new {
        let name = unique_name(file, Kind::Action, &format!("{}Action", owner.owner_name))?;
        let action = e.add_id(Kind::Action, &name)?;
        if has_field(file, "bAction", "idroot") {
            e.int(action, "idroot", i64::from(owner.idtype))?;
        }
        if has_field(e.file, "bAction", "last_slot_handle") {
            e.int(action, "last_slot_handle", 0)?;
        }
        action
    } else {
        Key::id(plan.action_old)
    };
    let action_old = action_key.old;
    if plan.idroot == 0 && has_field(e.file, "bAction", "idroot") {
        e.int(action_key, "idroot", i64::from(owner.idtype))?;
    }
    let (_slot_old, handle) = if let Some(slot) = &plan.chosen_slot {
        (slot.old, slot.handle)
    } else {
        let handle = plan.new_slot_handle.max(1);
        let slot = e.add(action_old, "ActionSlot", 1)?;
        let name_field = slot_name_field(e.file);
        let slot_name = format!("{}{}", owner.code, owner.owner_name);
        write_text_field(e, action_old, slot, "ActionSlot", name_field, &slot_name)?;
        if has_field(e.file, "ActionSlot", "idtype") {
            e.int(slot, "idtype", i64::from(owner.idtype))?;
        }
        e.int(slot, "handle", i64::from(handle))?;
        if has_field(e.file, "ActionSlot", "slot_flags") {
            e.int(slot, "slot_flags", 1)?;
        } else if has_field(e.file, "ActionSlot", "flag") {
            e.int(slot, "flag", 1)?;
        }
        let mut addrs = plan.slot_addrs.clone();
        addrs.push(slot.old);
        write_ptr_array(
            e,
            action_old,
            action_key,
            "slot_array",
            "slot_array_num",
            &addrs,
        )?;
        (slot.old, handle)
    };
    if has_field(e.file, "bAction", "last_slot_handle") {
        let last = plan.last_slot_handle.max(handle);
        e.int(action_key, "last_slot_handle", i64::from(last))?;
    }
    let (layer_key, layer_strips) = if let Some((old, addrs)) = plan.chosen_layer.clone() {
        (Key::data(action_old, old), addrs)
    } else {
        let layer = e.add(action_old, "ActionLayer", 1)?;
        if has_field(e.file, "ActionLayer", "name") {
            write_text_field(e, action_old, layer, "ActionLayer", "name", "Layer")?;
        }
        if has_field(e.file, "ActionLayer", "influence") {
            e.floats(layer, "influence", &[1.0])?;
        }
        let mut addrs = plan.layer_addrs.clone();
        addrs.push(layer.old);
        write_ptr_array(
            e,
            action_old,
            action_key,
            "layer_array",
            "layer_array_num",
            &addrs,
        )?;
        (layer, Vec::new())
    };
    let (_strip_key, strip_data_key, channelbag_addrs) = if let Some(strip) = &plan.chosen_strip {
        (
            Key::data(action_old, strip.old),
            Key::data(action_old, strip.strip_data_old),
            strip.channelbag_addrs.clone(),
        )
    } else {
        let data_index = plan.strip_data_addrs.len() as i32;
        let strip = e.add(action_old, "ActionStrip", 1)?;
        e.int(strip, "strip_type", 0)?;
        e.int(strip, "data_index", i64::from(data_index))?;
        if has_field(e.file, "ActionStrip", "frame_start") {
            e.floats(strip, "frame_start", &[DEFAULT_FRAME_START])?;
        }
        if has_field(e.file, "ActionStrip", "frame_end") {
            e.floats(strip, "frame_end", &[DEFAULT_FRAME_END])?;
        }
        if has_field(e.file, "ActionStrip", "frame_offset") {
            e.floats(strip, "frame_offset", &[0.0])?;
        }
        let mut strip_addrs = layer_strips;
        strip_addrs.push(strip.old);
        write_ptr_array(
            e,
            action_old,
            layer_key,
            "strip_array",
            "strip_array_num",
            &strip_addrs,
        )?;
        let strip_data = e.add(action_old, "ActionStripKeyframeData", 1)?;
        let mut data_addrs = plan.strip_data_addrs.clone();
        data_addrs.push(strip_data.old);
        write_ptr_array(
            e,
            action_old,
            action_key,
            "strip_keyframe_data_array",
            "strip_keyframe_data_array_num",
            &data_addrs,
        )?;
        (strip, strip_data, Vec::new())
    };
    let (bag_key, curves) = if let Some(bag_old) = plan.chosen_bag {
        (Key::data(action_old, bag_old), plan.curves)
    } else {
        let bag = e.add(action_old, "ActionChannelBag", 1)?;
        e.int(bag, "slot_handle", i64::from(handle))?;
        let mut addrs = channelbag_addrs;
        addrs.push(bag.old);
        write_ptr_array(
            e,
            action_old,
            strip_data_key,
            "channelbag_array",
            "channelbag_array_num",
            &addrs,
        )?;
        (bag, Vec::new())
    };
    attach_adt(e, owner, action_old, handle)?;
    Ok(Container {
        namespace_owner: action_old,
        owner_key: bag_key,
        layered: true,
        curves,
        alias_curves: plan.alias_curves,
    })
}

fn existing_container(file: &Blend<'_>, owner: &AnimOwner) -> Result<Option<Container>> {
    if owner.action_old == 0 {
        return Ok(None);
    }
    let action_value = file
        .get(owner.action_old)
        .filter(|value| value.ty() == "bAction")
        .ok_or_else(|| ShimError::missing(format!("missing action {:#x}", owner.action_old)))?;
    let parsed = ba_blend::rig::action(action_value)
        .ok_or_else(|| ShimError::invalid("invalid action block"))?;
    let path_field = fcurve_path_field(file)?;
    if parsed.layers.is_empty() && !parsed.fcurves.is_empty() {
        let curves = parsed
            .fcurves
            .iter()
            .map(|curve| curve_spec_from_file(action_value, curve, path_field))
            .collect();
        return Ok(Some(Container {
            namespace_owner: owner.action_old,
            owner_key: Key::id(owner.action_old),
            layered: false,
            curves,
            alias_curves: HashSet::new(),
        }));
    }
    if parsed.layers.is_empty() {
        return Ok(None);
    }
    if !layered_supported(file) {
        return Ok(None);
    }
    let plan = plan_layered(
        file,
        Some(owner.action_old),
        owner.slot_handle,
        owner.code,
        &owner.owner_name,
    )?;
    let Some(bag_old) = plan.chosen_bag else {
        return Ok(None);
    };
    Ok(Some(Container {
        namespace_owner: owner.action_old,
        owner_key: Key::data(owner.action_old, bag_old),
        layered: true,
        curves: plan.curves,
        alias_curves: plan.alias_curves,
    }))
}

fn custom_property_key(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("[\"")?;
    let end = rest.find("\"")?;
    let after = &rest[end + 1..];
    (after == "]").then_some(&rest[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn translation(engine: &NativeEngine) -> [f32; 3] {
        let snapshot = engine.snapshot();
        let entities: Vec<_> = crate::scene::entities(&snapshot).collect();
        assert_eq!(entities.len(), 1, "expected one evaluated object");
        let transform = entities[0].transform;
        [transform[3], transform[7], transform[11]]
    }

    fn action_curves(engine: &NativeEngine, slot: i32) -> Vec<ba_blend::rig::FCurve> {
        let action = engine.document().actions().next().expect("action exists");
        action.slot_fcurves(slot).cloned().collect()
    }

    #[test]
    fn layered_keyframes_insert_update_and_evaluate_bsg1() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        engine.set_json(object, "location", json!([0.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", -1, Some(1.0))?;
        engine.set_json(object, "location", json!([10.0, 4.0, -2.0]))?;
        engine.keyframe_insert(object, "location", -1, Some(11.0))?;

        let actions: Vec<_> = engine.document().actions().collect();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].slots.len(), 1);
        assert_eq!(actions[0].slots[0].handle, 1);
        assert_eq!(actions[0].layers.len(), 1);
        let curves = action_curves(&engine, 1);
        assert_eq!(curves.len(), 3);
        for (index, curve) in curves.iter().enumerate() {
            assert_eq!(curve.rna_path, "location");
            assert_eq!(curve.array_index, index as i32);
            assert_eq!(curve.keyframes.len(), 2);
            assert_eq!(curve.keyframes[0].frame, 1.0);
            assert_eq!(curve.keyframes[1].frame, 11.0);
        }

        engine.frame_set(1)?;
        assert_eq!(translation(&engine), [0.0, 0.0, 0.0]);
        engine.frame_set(11)?;
        assert_eq!(translation(&engine), [10.0, 4.0, -2.0]);

        // Re-keying an existing frame updates just that key rather than
        // duplicating it or creating another F-Curve.
        engine.set_json(object, "location", json!([3.0, 4.0, -2.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(1.0))?;
        let curves = action_curves(&engine, 1);
        assert_eq!(curves.len(), 3);
        assert_eq!(curves[0].keyframes.len(), 2);
        assert_eq!(curves[0].keyframes[0].value, 3.0);
        engine.frame_set(1)?;
        assert_eq!(translation(&engine)[0], 3.0);

        // A second property reuses the existing layered action, slot, layer,
        // strip, channel bag and array.
        engine.set_json(object, "scale", json!([1.0, 2.0, 3.0]))?;
        engine.keyframe_insert(object, "scale", -1, Some(1.0))?;
        engine.set_json(object, "scale", json!([2.0, 3.0, 4.0]))?;
        engine.keyframe_insert(object, "scale", -1, Some(5.0))?;
        let actions: Vec<_> = engine.document().actions().collect();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].slots.len(), 1);
        assert_eq!(actions[0].slots[0].name, "OBCube");
        assert_eq!(actions[0].slot_fcurves(1).count(), 6);
        engine.frame_set(5)?;
        let snapshot = engine.snapshot();
        let entity = crate::scene::entities(&snapshot).next().unwrap();
        assert_eq!(
            [
                entity.transform[0],
                entity.transform[5],
                entity.transform[10]
            ],
            [2.0, 3.0, 4.0]
        );
        Ok(())
    }

    #[test]
    fn keyframe_delete_removes_keys_and_empty_curves() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        engine.set_json(object, "location", json!([0.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(2.0))?;
        engine.set_json(object, "location", json!([8.0, 0.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(8.0))?;
        assert_eq!(action_curves(&engine, 1)[0].keyframes.len(), 2);

        assert!(engine.keyframe_delete(object, "location", 0, Some(2.0))?);
        let curves = action_curves(&engine, 1);
        assert_eq!(curves.len(), 1);
        assert_eq!(curves[0].keyframes.len(), 1);
        assert_eq!(curves[0].keyframes[0].frame, 8.0);
        assert!(!engine.keyframe_delete(object, "location", 0, Some(99.0))?);

        // Removing the final key removes the F-Curve from the channel bag.
        assert!(engine.keyframe_delete(object, "location", 0, Some(8.0))?);
        assert!(action_curves(&engine, 1).is_empty());

        // None uses the current scene frame.
        engine.set_json(object, "location", json!([1.0, 0.0, 0.0]))?;
        engine.frame_set(6)?;
        engine.keyframe_insert(object, "location", 0, None)?;
        engine.frame_set(6)?;
        assert!(engine.keyframe_delete(object, "location", 0, None)?);
        assert!(action_curves(&engine, 1).is_empty());
        Ok(())
    }

    #[test]
    fn legacy_action_curves_are_updated_and_evaluated() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        let object_old = object.old();
        engine.edit(move |e| {
            let action = e.add_id(Kind::Action, "Legacy")?;
            let keys = [KeyData::new(1.0, 1.0)];
            let curve = create_fcurve(e, action.old, "location", 0, &keys)?;
            e.push(action, "curves", curve.key)?;
            let adt = e.add(object_old, "AnimData", 1)?;
            e.ptr(Key::id(object_old), "adt", adt.old)?;
            e.ptr(adt, "action", action.old)?;
            e.int(adt, "slot_handle", 0)?;
            e.floats(adt, "act_influence", &[1.0])?;
            Ok(())
        })?;
        let action = engine.document().actions().next().expect("legacy action");
        assert!(action.layers.is_empty());
        assert_eq!(action.fcurves.len(), 1);
        engine.frame_set(1)?;
        assert_eq!(translation(&engine), [1.0, 0.0, 0.0]);

        engine.set_json(object, "location", json!([5.0, 2.0, 0.0]))?;
        engine.keyframe_insert(object, "location", 0, Some(10.0))?;
        engine.keyframe_insert(object, "location", 1, Some(10.0))?;
        let action = engine.document().actions().next().expect("legacy action");
        assert!(action.layers.is_empty());
        assert_eq!(action.fcurves.len(), 2);
        engine.frame_set(10)?;
        assert_eq!(translation(&engine), [5.0, 2.0, 0.0]);
        engine.frame_set(1)?;
        assert_eq!(translation(&engine), [1.0, 2.0, 0.0]);
        Ok(())
    }

    #[test]
    fn keyframe_insert_rejects_bad_paths_indices_and_stale_handles() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("Cube", None)?;
        assert!(
            engine
                .keyframe_insert(object, "location", 9, Some(1.0))
                .is_err()
        );
        assert!(
            engine
                .keyframe_insert(object, "not_a_property", 0, Some(1.0))
                .is_err()
        );
        assert!(
            engine
                .keyframe_insert(object, "location", 0, Some(f64::NAN))
                .is_err()
        );
        engine.remove(object)?;
        let err = engine
            .keyframe_insert(object, "location", 0, Some(1.0))
            .unwrap_err();
        assert_eq!(err.kind, super::super::RNA_REMOVED);
        Ok(())
    }
}
