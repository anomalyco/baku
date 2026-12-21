//! ID property (IDProperty) SDNA CRUD on top of the staged DOM editor.
//!
//! Blender stores per-ID custom properties as a tree of 144-byte (5.3) or
//! 128-byte (2.9) "IDProperty" DATA blocks rooted at "ID.properties". Values
//! live inline for scalars, in a raw DATA block for strings and arrays, and
//! in a ListBase for groups. This module reads that schema directly and
//! allocates, rewrites and frees the corresponding blocks through Edit.

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use ba_blend::{Dna, Endian, Value as BlendValue};
use serde_json::{Map, Number, Value as JsonValue};
use std::collections::HashSet;

const IDP_STRING: u8 = 0;
const IDP_INT: u8 = 1;
const IDP_FLOAT: u8 = 2;
const IDP_ARRAY: u8 = 5;
const IDP_GROUP: u8 = 6;
const IDP_ID: u8 = 7;
const IDP_DOUBLE: u8 = 8;
const IDP_IDPARRAY: u8 = 9;
const IDP_BOOLEAN: u8 = 10;

const IDP_STRING_SUB_UTF8: u8 = 1;

const MAX_IDPROP_NAME_BYTES: usize = 64;
const MAX_ARRAY_ELEMENTS: usize = 1_048_576;
const MAX_GROUP_CHILDREN: usize = 16_384;
const MAX_NESTING: usize = 64;
const MAX_STRING_BYTES: usize = 16 << 20;

#[derive(Clone, Copy)]
struct Layout {
    type_off: usize,
    subtype_off: usize,
    name_off: usize,
    name_size: usize,
    data_off: usize,
    data_size: usize,
    pointer_off: usize,
    group_first_off: usize,
    val_off: usize,
    next_off: usize,
    len_off: usize,
    ui_off: Option<usize>,
}

#[derive(Clone, Copy)]
struct Meta {
    ty: u8,
    subtype: u8,
    ptr: u64,
    first: u64,
    len: i32,
    next: u64,
}

impl Layout {
    fn load(dna: &Dna) -> Result<Self> {
        let span = |path: &str| field_span(dna, "IDProperty", path);
        let (type_off, _) = span("type")?;
        let (subtype_off, _) = span("subtype")?;
        let (name_off, name_size) = span("name")?;
        let (data_off, data_size) = span("data")?;
        let (pointer_off, _) = span("data.pointer")?;
        let (group_first_off, _) = span("data.group.first")?;
        let (val_off, _) = span("data.val")?;
        let (next_off, _) = span("next")?;
        let (len_off, _) = span("len")?;
        let ui_off = span("ui_data").ok().map(|(off, _)| off);
        Ok(Self {
            type_off,
            subtype_off,
            name_off,
            name_size,
            data_off,
            data_size,
            pointer_off,
            group_first_off,
            val_off,
            next_off,
            len_off,
            ui_off,
        })
    }
}

fn field_span(dna: &Dna, root_ty: &str, path: &str) -> Result<(usize, usize)> {
    let mut index = dna
        .find(root_ty)
        .ok_or_else(|| ShimError::unsupported(format!("SDNA has no {root_ty} structure")))?;
    let mut offset = 0usize;
    let parts: Vec<&str> = path.split('.').collect();
    for (position, part) in parts.iter().enumerate() {
        let field = dna
            .field(index, part)
            .ok_or_else(|| ShimError::unsupported(format!("SDNA {root_ty} has no field {path}")))?;
        offset = offset
            .checked_add(field.offset)
            .ok_or_else(|| ShimError::invalid("SDNA field offset overflow"))?;
        if position + 1 == parts.len() {
            return Ok((offset, field.size));
        }
        if field.pointer {
            return Err(ShimError::unsupported(format!(
                "SDNA field path {path} crosses a pointer"
            )));
        }
        index = dna
            .find(dna.type_name(field.ty))
            .ok_or_else(|| ShimError::unsupported(format!("SDNA {path} has no inline struct")))?;
    }
    Err(ShimError::unsupported(format!(
        "SDNA field path {path} is empty"
    )))
}

fn id_properties_path(dna: &Dna, ty: &str) -> Option<&'static str> {
    if field_span(dna, ty, "id.properties").is_ok() {
        Some("id.properties")
    } else if field_span(dna, ty, "properties").is_ok() {
        Some("properties")
    } else {
        None
    }
}

fn validate_key(key: &str) -> Result<()> {
    if key.is_empty() {
        return Err(ShimError::invalid("ID property name must not be empty"));
    }
    if key.len() >= MAX_IDPROP_NAME_BYTES {
        return Err(ShimError::invalid(format!(
            "ID property names are at most {} bytes: '{key}'",
            MAX_IDPROP_NAME_BYTES - 1
        )));
    }
    if key.contains('\0') {
        return Err(ShimError::invalid("ID property name contains a NUL byte"));
    }
    Ok(())
}

fn data_path(key: &str) -> String {
    let mut path = String::from("[\"");
    for ch in key.chars() {
        if ch == '\\' || ch == '"' {
            path.push('\\');
        }
        path.push(ch);
    }
    path.push_str("\"]");
    path
}

fn depth_error() -> ShimError {
    ShimError::invalid("ID property nesting is too deep")
}

fn read_ptr_at(bytes: &[u8], offset: usize, header: ba_blend::Header) -> Result<u64> {
    let width = header.pointer_size;
    let end = offset
        .checked_add(width)
        .ok_or_else(|| ShimError::invalid("IDProperty pointer offset overflow"))?;
    let chunk = bytes
        .get(offset..end)
        .ok_or_else(|| ShimError::invalid("IDProperty pointer outside block"))?;
    match width {
        4 => {
            let raw: [u8; 4] = chunk
                .try_into()
                .map_err(|_| ShimError::invalid("short 32-bit pointer"))?;
            Ok(header.endian.u32(raw) as u64)
        }
        8 => {
            let raw: [u8; 8] = chunk
                .try_into()
                .map_err(|_| ShimError::invalid("short 64-bit pointer"))?;
            Ok(header.endian.u64(raw))
        }
        _ => Err(ShimError::invalid("invalid pointer width")),
    }
}

fn read_i32_at(bytes: &[u8], offset: usize, endian: Endian) -> Result<i32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| ShimError::invalid("IDProperty int offset overflow"))?;
    let chunk = bytes
        .get(offset..end)
        .ok_or_else(|| ShimError::invalid("IDProperty int outside block"))?;
    let raw: [u8; 4] = chunk
        .try_into()
        .map_err(|_| ShimError::invalid("short IDProperty int"))?;
    Ok(endian.u32(raw) as i32)
}

fn endian_i32(value: i32, endian: Endian) -> [u8; 4] {
    match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    }
}

fn endian_f32(value: f32, endian: Endian) -> [u8; 4] {
    let bits = value.to_bits();
    match endian {
        Endian::Little => bits.to_le_bytes(),
        Endian::Big => bits.to_be_bytes(),
    }
}

fn endian_f64(value: f64, endian: Endian) -> [u8; 8] {
    let bits = value.to_bits();
    match endian {
        Endian::Little => bits.to_le_bytes(),
        Endian::Big => bits.to_be_bytes(),
    }
}

fn write_at(e: &mut Edit<'_>, key: Key, offset: usize, bytes: &[u8]) -> Result<()> {
    let payload = e.bytes_mut(key)?;
    let end = offset
        .checked_add(bytes.len())
        .ok_or_else(|| ShimError::invalid("IDProperty write offset overflow"))?;
    let dst = payload
        .get_mut(offset..end)
        .ok_or_else(|| ShimError::invalid("IDProperty write outside block"))?;
    dst.copy_from_slice(bytes);
    Ok(())
}

fn zero_at(e: &mut Edit<'_>, key: Key, offset: usize, len: usize) -> Result<()> {
    let payload = e.bytes_mut(key)?;
    let end = offset
        .checked_add(len)
        .ok_or_else(|| ShimError::invalid("IDProperty zero offset overflow"))?;
    let dst = payload
        .get_mut(offset..end)
        .ok_or_else(|| ShimError::invalid("IDProperty zero outside block"))?;
    dst.fill(0);
    Ok(())
}

fn read_meta(e: &Edit<'_>, layout: &Layout, header: ba_blend::Header, key: Key) -> Result<Meta> {
    let bytes = e.bytes(key)?;
    let ty = *bytes
        .get(layout.type_off)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty"))?;
    let subtype = *bytes
        .get(layout.subtype_off)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty"))?;
    let ptr = read_ptr_at(bytes, layout.pointer_off, header)?;
    let first = read_ptr_at(bytes, layout.group_first_off, header)?;
    let next = read_ptr_at(bytes, layout.next_off, header)?;
    let len = read_i32_at(bytes, layout.len_off, header.endian)?;
    Ok(Meta {
        ty,
        subtype,
        ptr,
        first,
        len,
        next,
    })
}

fn read_name(e: &Edit<'_>, layout: &Layout, key: Key) -> Result<String> {
    let bytes = e.bytes(key)?;
    let end = layout
        .name_off
        .checked_add(layout.name_size)
        .ok_or_else(|| ShimError::invalid("IDProperty name offset overflow"))?;
    let slice = bytes
        .get(layout.name_off..end)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty name"))?;
    let length = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    Ok(String::from_utf8_lossy(&slice[..length]).into_owned())
}

fn list_children(
    e: &Edit<'_>,
    layout: &Layout,
    header: ba_blend::Header,
    owner: u64,
    first: u64,
) -> Result<Vec<Key>> {
    let mut children = Vec::new();
    let mut seen = HashSet::new();
    let mut current = first;
    while current != 0 {
        if !seen.insert(current) || children.len() >= MAX_GROUP_CHILDREN {
            return Err(ShimError::invalid("cyclic or oversized IDProperty group"));
        }
        let key = Key::data(owner, current);
        let meta = read_meta(e, layout, header, key)?;
        children.push(key);
        current = meta.next;
    }
    Ok(children)
}

fn find_child_edit(
    e: &Edit<'_>,
    layout: &Layout,
    header: ba_blend::Header,
    owner: u64,
    group: Key,
    name: &str,
) -> Result<Option<Key>> {
    let meta = read_meta(e, layout, header, group)?;
    if meta.ty != IDP_GROUP {
        return Err(ShimError::invalid("ID properties root is not a group"));
    }
    for child in list_children(e, layout, header, owner, meta.first)? {
        if read_name(e, layout, child)? == name {
            return Ok(Some(child));
        }
    }
    Ok(None)
}

fn clear_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_blend::Header,
    owner: u64,
    key: Key,
) -> Result<()> {
    let meta = read_meta(e, layout, header, key)?;
    match meta.ty {
        IDP_GROUP => {
            let children = list_children(e, layout, header, owner, meta.first)?;
            for child in children {
                delete_property(e, layout, header, owner, child)?;
            }
        }
        IDP_STRING | IDP_ARRAY | IDP_IDPARRAY if meta.ptr != 0 => {
            e.delete(Key::data(owner, meta.ptr))?;
        }
        _ => {}
    }
    zero_at(e, key, layout.data_off, layout.data_size)?;
    if let Some(off) = layout.ui_off {
        zero_at(e, key, off, header.pointer_size)?;
    }
    e.int(key, "flag", 0)?;
    e.int(key, "subtype", 0)?;
    e.int(key, "type", 0)?;
    e.int(key, "len", 0)?;
    e.int(key, "totallen", 0)?;
    Ok(())
}

fn delete_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_blend::Header,
    owner: u64,
    key: Key,
) -> Result<()> {
    clear_property(e, layout, header, owner, key)?;
    e.delete(key)
}

fn number_to_f64(number: &Number) -> Result<f64> {
    let value = number
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| ShimError::invalid("ID property number is not finite"))?;
    Ok(value)
}

fn number_as_i32(number: &Number) -> Option<i32> {
    if let Some(value) = number.as_i64() {
        return i32::try_from(value).ok();
    }
    if let Some(value) = number.as_u64() {
        return i32::try_from(value).ok();
    }
    if let Some(value) = number.as_f64()
        && value.is_finite()
        && value.fract() == 0.0
        && value >= f64::from(i32::MIN)
        && value <= f64::from(i32::MAX)
    {
        return Some(value as i32);
    }
    None
}

fn json_float(value: f64) -> Result<JsonValue> {
    Number::from_f64(value)
        .map(JsonValue::Number)
        .ok_or_else(|| ShimError::invalid("ID property number is not finite"))
}

fn write_array_property(
    e: &mut Edit<'_>,

    header: ba_blend::Header,
    owner: u64,
    key: Key,
    values: &[JsonValue],
    existing_subtype: Option<u8>,
) -> Result<()> {
    if values.len() > MAX_ARRAY_ELEMENTS {
        return Err(ShimError::invalid("ID property array is too large"));
    }
    let mut bytes = Vec::new();
    let subtype;
    if values.is_empty() {
        subtype = existing_subtype
            .filter(|&kind| matches!(kind, IDP_INT | IDP_FLOAT | IDP_DOUBLE | IDP_BOOLEAN))
            .unwrap_or(IDP_DOUBLE);
    } else {
        let mut all_bool = true;
        let mut all_number = true;
        for value in values {
            match value {
                JsonValue::Bool(_) => all_number = false,
                JsonValue::Number(number) => {
                    all_bool = false;
                    number_to_f64(number)?;
                }
                _ => {
                    return Err(ShimError::invalid(
                        "ID property arrays support only numbers or booleans",
                    ));
                }
            }
        }
        if all_bool {
            subtype = IDP_BOOLEAN;
            bytes.reserve(values.len());
            for value in values {
                let flag = matches!(value, JsonValue::Bool(true));
                bytes.push(u8::from(flag));
            }
        } else if all_number {
            let all_json_integer = values.iter().all(|value| {
                value
                    .as_number()
                    .is_some_and(|number| number.is_i64() || number.is_u64())
            });
            let all_fit_i32 = values
                .iter()
                .all(|value| value.as_number().and_then(number_as_i32).is_some());
            subtype = match existing_subtype {
                Some(IDP_FLOAT) => IDP_FLOAT,
                Some(IDP_DOUBLE) => IDP_DOUBLE,
                Some(IDP_INT) if all_fit_i32 => IDP_INT,
                _ if all_json_integer && all_fit_i32 => IDP_INT,
                _ => IDP_DOUBLE,
            };
            match subtype {
                IDP_INT => {
                    bytes.reserve(values.len() * 4);
                    for value in values {
                        let number = value
                            .as_number()
                            .ok_or_else(|| ShimError::invalid("expected an array number"))?;
                        let item = number_as_i32(number)
                            .ok_or_else(|| ShimError::invalid("array integer out of range"))?;
                        bytes.extend_from_slice(&endian_i32(item, header.endian));
                    }
                }
                IDP_FLOAT => {
                    bytes.reserve(values.len() * 4);
                    for value in values {
                        let number = value
                            .as_number()
                            .ok_or_else(|| ShimError::invalid("expected an array number"))?;
                        let item = number_to_f64(number)? as f32;
                        if !item.is_finite() {
                            return Err(ShimError::invalid("array float out of range"));
                        }
                        bytes.extend_from_slice(&endian_f32(item, header.endian));
                    }
                }
                IDP_DOUBLE => {
                    bytes.reserve(values.len() * 8);
                    for value in values {
                        let number = value
                            .as_number()
                            .ok_or_else(|| ShimError::invalid("expected an array number"))?;
                        let item = number_to_f64(number)?;
                        bytes.extend_from_slice(&endian_f64(item, header.endian));
                    }
                }
                _ => unreachable!(),
            }
        } else {
            return Err(ShimError::invalid(
                "ID property array has mixed booleans and numbers",
            ));
        }
    }
    if bytes.is_empty() {
        e.ptr(key, "data.pointer", 0)?;
        e.int(key, "len", 0)?;
    } else {
        let raw = e.raw(owner, &bytes)?;
        e.ptr(key, "data.pointer", raw.old)?;
        let len = i32::try_from(values.len())
            .map_err(|_| ShimError::invalid("ID property array length overflow"))?;
        e.int(key, "len", i64::from(len))?;
    }
    e.int(key, "subtype", i64::from(subtype))?;
    e.int(key, "type", i64::from(IDP_ARRAY))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn populate_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_blend::Header,
    owner: u64,
    key: Key,
    name: &str,
    value: &JsonValue,
    existing: Option<(u8, u8)>,
    depth: usize,
) -> Result<()> {
    validate_key(name)?;
    if depth > MAX_NESTING {
        return Err(depth_error());
    }
    e.string(key, "name", name)?;
    e.int(key, "flag", 0)?;
    e.int(key, "totallen", 0)?;
    let existing_ty = existing.map(|(ty, _)| ty);
    match value {
        JsonValue::Null => {
            e.int(key, "type", i64::from(IDP_ID))?;
            e.int(key, "subtype", 0)?;
            e.int(key, "len", 0)?;
            e.ptr(key, "data.pointer", 0)?;
        }
        JsonValue::Bool(flag) => {
            e.int(key, "type", i64::from(IDP_BOOLEAN))?;
            e.int(key, "subtype", 0)?;
            e.int(key, "len", 0)?;
            e.int(key, "data.val", if *flag { 1 } else { 0 })?;
        }
        JsonValue::Number(number) => {
            let float = number_to_f64(number)?;
            let kind = match existing_ty {
                Some(IDP_FLOAT) => IDP_FLOAT,
                Some(IDP_DOUBLE) => IDP_DOUBLE,
                Some(IDP_INT) if number_as_i32(number).is_some() => IDP_INT,
                _ if (number.is_i64() || number.is_u64()) && number_as_i32(number).is_some() => {
                    IDP_INT
                }
                _ => IDP_DOUBLE,
            };
            e.int(key, "type", i64::from(kind))?;
            e.int(key, "subtype", 0)?;
            e.int(key, "len", 0)?;
            match kind {
                IDP_INT => {
                    let item = number_as_i32(number)
                        .ok_or_else(|| ShimError::invalid("ID property int out of range"))?;
                    e.int(key, "data.val", i64::from(item))?;
                }
                IDP_FLOAT => {
                    let item = float as f32;
                    if !item.is_finite() {
                        return Err(ShimError::invalid("ID property float out of range"));
                    }
                    write_at(e, key, layout.val_off, &endian_f32(item, header.endian))?;
                }
                IDP_DOUBLE => {
                    write_at(e, key, layout.val_off, &endian_f64(float, header.endian))?;
                }
                _ => unreachable!(),
            }
        }
        JsonValue::String(text) => {
            if text.len() + 1 > MAX_STRING_BYTES {
                return Err(ShimError::invalid("ID property string is too long"));
            }
            if text.as_bytes().contains(&0) {
                return Err(ShimError::invalid("ID property string contains a NUL byte"));
            }
            let len = i32::try_from(text.len() + 1)
                .map_err(|_| ShimError::invalid("ID property string length overflow"))?;
            let mut bytes = Vec::with_capacity(text.len() + 1);
            bytes.extend_from_slice(text.as_bytes());
            bytes.push(0);
            let raw = e.raw(owner, &bytes)?;
            e.ptr(key, "data.pointer", raw.old)?;
            e.int(key, "len", i64::from(len))?;
            e.int(key, "subtype", i64::from(IDP_STRING_SUB_UTF8))?;
            e.int(key, "type", i64::from(IDP_STRING))?;
        }
        JsonValue::Array(values) => {
            let existing_subtype =
                existing.and_then(
                    |(ty, subtype)| {
                        if ty == IDP_ARRAY { Some(subtype) } else { None }
                    },
                );
            write_array_property(e, header, owner, key, values, existing_subtype)?;
        }
        JsonValue::Object(map) => {
            if map.len() > MAX_GROUP_CHILDREN {
                return Err(ShimError::invalid(
                    "ID property group has too many children",
                ));
            }
            e.int(key, "type", i64::from(IDP_GROUP))?;
            e.int(key, "subtype", 0)?;
            e.int(key, "len", 0)?;
            let mut count = 0i64;
            for (child_name, child_value) in map {
                validate_key(child_name)?;
                let child = e.add(owner, "IDProperty", 1)?;
                populate_property(
                    e,
                    layout,
                    header,
                    owner,
                    child,
                    child_name,
                    child_value,
                    None,
                    depth + 1,
                )?;
                e.push(key, "data.group", child)?;
                count += 1;
            }
            e.int(key, "len", count)?;
        }
    }
    Ok(())
}

fn read_only_root<'a>(value: BlendValue<'a>) -> Result<Option<BlendValue<'a>>> {
    let root = value
        .follow("id.properties")
        .or_else(|| value.follow("properties"));
    match root {
        Some(root) => {
            if root.ty() != "IDProperty" {
                return Err(ShimError::invalid(
                    "ID properties pointer does not reference an IDProperty",
                ));
            }
            Ok(Some(root))
        }
        None => Ok(None),
    }
}

fn prop_type(prop: BlendValue<'_>) -> Result<u8> {
    if prop.ty() != "IDProperty" {
        return Err(ShimError::invalid("expected an IDProperty block"));
    }
    let raw = prop.int("type");
    u8::try_from(raw).map_err(|_| ShimError::invalid("invalid IDProperty type tag"))
}

fn read_prop_double(prop: BlendValue<'_>) -> Result<f64> {
    let data = prop
        .field("data")
        .ok_or_else(|| ShimError::invalid("IDProperty has no data field"))?;
    let val = data
        .field("val")
        .ok_or_else(|| ShimError::invalid("IDPropertyData has no val field"))?;
    let offset = val
        .offset()
        .checked_sub(data.offset())
        .ok_or_else(|| ShimError::invalid("invalid IDPropertyData val offset"))?;
    let bytes = data
        .bytes()
        .get(offset..offset + 8)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty double"))?;
    let mut raw = [0u8; 8];
    raw.copy_from_slice(bytes);
    Ok(f64::from_bits(prop.header().endian.u64(raw)))
}

fn read_prop_string(prop: BlendValue<'_>) -> Result<String> {
    let raw_len = prop.int("len");
    if raw_len <= 0 {
        return Ok(String::new());
    }
    let len = usize::try_from(raw_len)
        .map_err(|_| ShimError::invalid("negative IDProperty string length"))?;
    if len > MAX_STRING_BYTES {
        return Err(ShimError::invalid("IDProperty string is too long"));
    }
    let Some(bytes) = prop.data("data.pointer") else {
        return Err(ShimError::invalid("IDProperty string has no data block"));
    };
    let take = bytes.len().min(len);
    let slice = &bytes[..take];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    Ok(String::from_utf8_lossy(&slice[..end]).into_owned())
}

fn prop_array_to_json(prop: BlendValue<'_>, subtype: u8) -> Result<JsonValue> {
    let raw_len = prop.int("len");
    let len = usize::try_from(raw_len)
        .map_err(|_| ShimError::invalid("negative IDProperty array length"))?;
    if len > MAX_ARRAY_ELEMENTS {
        return Err(ShimError::invalid("IDProperty array is too large"));
    }
    let element_size = match subtype {
        IDP_INT | IDP_FLOAT => 4usize,
        IDP_DOUBLE => 8usize,
        IDP_BOOLEAN => 1usize,
        _ => {
            return Err(ShimError::unsupported(format!(
                "ID property array subtype {subtype} is not supported"
            )));
        }
    };
    if len == 0 {
        return Ok(JsonValue::Array(Vec::new()));
    }
    let needed = len
        .checked_mul(element_size)
        .ok_or_else(|| ShimError::invalid("IDProperty array size overflow"))?;
    let bytes = prop
        .data("data.pointer")
        .ok_or_else(|| ShimError::invalid("IDProperty array has no data block"))?;
    let slice = bytes
        .get(..needed)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty array"))?;
    let endian = prop.header().endian;
    let mut out = Vec::with_capacity(len);
    match subtype {
        IDP_INT => {
            for &raw in slice.as_chunks::<4>().0.iter() {
                let item = endian.u32(raw) as i32;
                out.push(JsonValue::Number(Number::from(i64::from(item))));
            }
        }
        IDP_FLOAT => {
            for &raw in slice.as_chunks::<4>().0.iter() {
                out.push(json_float(f64::from(endian.f32(raw)))?);
            }
        }
        IDP_DOUBLE => {
            for &raw in slice.as_chunks::<8>().0.iter() {
                out.push(json_float(f64::from_bits(endian.u64(raw)))?);
            }
        }
        IDP_BOOLEAN => {
            for &byte in slice {
                out.push(JsonValue::Bool(byte != 0));
            }
        }
        _ => unreachable!(),
    }
    Ok(JsonValue::Array(out))
}

fn prop_to_json(prop: BlendValue<'_>, depth: usize) -> Result<JsonValue> {
    if depth > MAX_NESTING {
        return Err(depth_error());
    }
    let kind = prop_type(prop)?;
    let subtype = i32::try_from(prop.int("subtype"))
        .ok()
        .and_then(|value| u8::try_from(value).ok())
        .unwrap_or(255);
    match kind {
        IDP_INT => {
            let value = prop.int("data.val") as i32;
            Ok(JsonValue::Number(Number::from(i64::from(value))))
        }
        IDP_FLOAT => json_float(f64::from(prop.float("data.val"))),
        IDP_DOUBLE => json_float(read_prop_double(prop)?),
        IDP_BOOLEAN => Ok(JsonValue::Bool(prop.int("data.val") != 0)),
        IDP_STRING => Ok(JsonValue::String(read_prop_string(prop)?)),
        IDP_ARRAY => prop_array_to_json(prop, subtype),
        IDP_GROUP => {
            let mut map = Map::new();
            let mut count = 0usize;
            for child in prop.list("data.group").take(MAX_GROUP_CHILDREN) {
                if child.ty() != "IDProperty" {
                    return Err(ShimError::invalid(
                        "ID property group member is not an IDProperty",
                    ));
                }
                let name = child.string("name").to_owned();
                let value = prop_to_json(child, depth + 1)?;
                map.insert(name, value);
                count += 1;
            }
            if count >= MAX_GROUP_CHILDREN {
                return Err(ShimError::invalid(
                    "ID property group is too large or cyclic",
                ));
            }
            Ok(JsonValue::Object(map))
        }
        IDP_ID => {
            let old = prop.ptr("data.pointer");
            if old == 0 {
                Ok(JsonValue::Null)
            } else if let Some(target) = prop.file().get(old) {
                Ok(JsonValue::String(target.id_name().to_owned()))
            } else {
                Ok(JsonValue::Null)
            }
        }
        _ => Err(ShimError::unsupported(format!(
            "ID property type {kind} is not supported"
        ))),
    }
}

fn read_only_find_child<'a>(root: BlendValue<'a>, key: &str) -> Result<Option<BlendValue<'a>>> {
    if root.int("type") != i64::from(IDP_GROUP) {
        return Err(ShimError::invalid("ID properties root is not a group"));
    }
    let mut count = 0usize;
    for child in root.list("data.group").take(MAX_GROUP_CHILDREN) {
        count += 1;
        if child.ty() == "IDProperty" && child.string("name") == key {
            return Ok(Some(child));
        }
    }
    if count >= MAX_GROUP_CHILDREN {
        return Err(ShimError::invalid(
            "ID property group is too large or cyclic",
        ));
    }
    Ok(None)
}

fn adapter_entry(prop: BlendValue<'_>) -> Result<Option<JsonValue>> {
    let kind = prop_type(prop)?;
    let subtype = i32::try_from(prop.int("subtype"))
        .ok()
        .and_then(|value| u8::try_from(value).ok())
        .unwrap_or(255);
    let (type_name, value) = match kind {
        IDP_INT => ("INT", prop_to_json(prop, 0)?),
        IDP_FLOAT | IDP_DOUBLE => ("FLOAT", prop_to_json(prop, 0)?),
        IDP_BOOLEAN => ("BOOL", prop_to_json(prop, 0)?),
        IDP_STRING => ("STRING", prop_to_json(prop, 0)?),
        IDP_ID => ("ID", prop_to_json(prop, 0)?),
        IDP_ARRAY => match subtype {
            IDP_INT => ("INT_ARRAY", prop_to_json(prop, 0)?),
            IDP_FLOAT | IDP_DOUBLE => ("FLOAT_ARRAY", prop_to_json(prop, 0)?),
            IDP_BOOLEAN => ("BOOL_ARRAY", prop_to_json(prop, 0)?),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    let mut entry = Map::new();
    entry.insert("value".to_owned(), value);
    entry.insert("type".to_owned(), JsonValue::String(type_name.to_owned()));
    Ok(Some(JsonValue::Object(entry)))
}

impl NativeEngine {
    fn id_value_with_props(&self, h: Handle) -> Result<BlendValue<'_>> {
        let value = self.value(h)?;
        let dna = value.file().dna();
        if id_properties_path(dna, value.ty()).is_none() {
            return Err(ShimError::invalid(format!(
                "{} does not support ID properties",
                value.ty()
            )));
        }
        Ok(value)
    }

    fn read_prop_root(&self, h: Handle) -> Result<Option<BlendValue<'_>>> {
        let value = self.id_value_with_props(h)?;
        read_only_root(value)
    }

    /// Read one ID property as JSON. Groups become nested objects; integer,
    /// float, double, boolean and string scalars and their flat arrays map to
    /// the corresponding JSON values. A missing key is an error.
    pub fn idprop_get(&self, h: Handle, key: &str) -> Result<JsonValue> {
        let Some(root) = self.read_prop_root(h)? else {
            return Err(ShimError::missing(format!("ID property '{key}' not found")));
        };
        let child = read_only_find_child(root, key)?
            .ok_or_else(|| ShimError::missing(format!("ID property '{key}' not found")))?;
        prop_to_json(child, 0)
    }

    /// The names of an ID's custom properties in group order.
    pub fn idprop_keys(&self, h: Handle) -> Result<Vec<String>> {
        let Some(root) = self.read_prop_root(h)? else {
            return Ok(Vec::new());
        };
        if root.int("type") != i64::from(IDP_GROUP) {
            return Err(ShimError::invalid("ID properties root is not a group"));
        }
        let mut keys = Vec::new();
        let mut count = 0usize;
        for child in root.list("data.group").take(MAX_GROUP_CHILDREN) {
            if child.ty() != "IDProperty" {
                return Err(ShimError::invalid(
                    "ID property group member is not an IDProperty",
                ));
            }
            keys.push(child.string("name").to_owned());
            count += 1;
        }
        if count >= MAX_GROUP_CHILDREN {
            return Err(ShimError::invalid(
                "ID property group is too large or cyclic",
            ));
        }
        Ok(keys)
    }

    /// Set an ID property from JSON, reusing the existing property block (and
    /// its position in the group) when the key already exists. Nested JSON
    /// objects become recursive IDProperty groups; scalar arrays become typed
    /// IDProperty arrays; null stores an empty ID data-block pointer.
    pub fn idprop_set(&mut self, h: Handle, key: &str, value: JsonValue) -> Result<()> {
        self.writable(h)?;
        validate_key(key)?;
        let (props_path, root_old) = {
            let info = self.id_value_with_props(h)?;
            let ty = info.ty().to_owned();
            let path = id_properties_path(info.file().dna(), &ty)
                .ok_or_else(|| ShimError::invalid("ID type has no properties field"))?;
            (path, info.ptr(path))
        };
        let id_old = h.old();
        self.check_driven(h, &data_path(key))?;
        let key_owned = key.to_owned();
        self.edit(move |e| {
            let layout = Layout::load(e.file.dna())?;
            let header = e.file.header();
            let id_key = Key::id(id_old);
            let root_key = if root_old == 0 {
                let root = e.add(id_old, "IDProperty", 1)?;
                e.string(root, "name", "__root__")?;
                e.int(root, "type", i64::from(IDP_GROUP))?;
                e.int(root, "subtype", 0)?;
                e.int(root, "len", 0)?;
                e.int(root, "totallen", 0)?;
                e.ptr(id_key, props_path, root.old)?;
                root
            } else {
                Key::data(id_old, root_old)
            };
            let root_meta = read_meta(e, &layout, header, root_key)?;
            if root_meta.ty != IDP_GROUP {
                return Err(ShimError::invalid("ID properties root is not a group"));
            }
            if let Some(child) = find_child_edit(e, &layout, header, id_old, root_key, &key_owned)?
            {
                let old_meta = read_meta(e, &layout, header, child)?;
                clear_property(e, &layout, header, id_old, child)?;
                populate_property(
                    e,
                    &layout,
                    header,
                    id_old,
                    child,
                    &key_owned,
                    &value,
                    Some((old_meta.ty, old_meta.subtype)),
                    0,
                )?;
            } else {
                let child = e.add(id_old, "IDProperty", 1)?;
                populate_property(
                    e, &layout, header, id_old, child, &key_owned, &value, None, 0,
                )?;
                e.push(root_key, "data.group", child)?;
                let len = root_meta.len.saturating_add(1);
                e.int(root_key, "len", i64::from(len))?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Remove one ID property and all of its owned data/group blocks.
    pub fn idprop_remove(&mut self, h: Handle, key: &str) -> Result<()> {
        self.writable(h)?;
        let root_old = {
            let info = self.id_value_with_props(h)?;
            let ty = info.ty().to_owned();
            let path = id_properties_path(info.file().dna(), &ty)
                .ok_or_else(|| ShimError::invalid("ID type has no properties field"))?;
            info.ptr(path)
        };
        let id_old = h.old();
        let root = self
            .read_prop_root(h)?
            .ok_or_else(|| ShimError::missing(format!("ID property '{key}' not found")))?;
        read_only_find_child(root, key)?
            .ok_or_else(|| ShimError::missing(format!("ID property '{key}' not found")))?;
        self.check_driven(h, &data_path(key))?;
        let key_owned = key.to_owned();
        self.edit(move |e| {
            let layout = Layout::load(e.file.dna())?;
            let header = e.file.header();
            if root_old == 0 {
                return Err(ShimError::missing(format!(
                    "ID property '{key_owned}' not found"
                )));
            }
            let root_key = Key::data(id_old, root_old);
            let root_meta = read_meta(e, &layout, header, root_key)?;
            let child = find_child_edit(e, &layout, header, id_old, root_key, &key_owned)?
                .ok_or_else(|| {
                    ShimError::missing(format!("ID property '{key_owned}' not found"))
                })?;
            e.unlink(root_key, "data.group", child)?;
            let len = root_meta.len.saturating_sub(1).max(0);
            e.int(root_key, "len", i64::from(len))?;
            delete_property(e, &layout, header, id_old, child)?;
            Ok(())
        })?;
        Ok(())
    }

    /// Adapter for the legacy custom-properties op-string protocol:
    /// "inspect" returns {key: {value, type}}, "apply" applies a JSON object
    /// (null deletes) and returns {created, updated, deleted} key lists.
    pub fn custom_props_op_json(&mut self, op: &str, obj: &str, payload: &str) -> Result<String> {
        let h = self.find(Kind::Object, obj)?;
        match op {
            "inspect" => {
                let mut out = Map::new();
                if let Some(root) = self.read_prop_root(h)? {
                    if root.int("type") != i64::from(IDP_GROUP) {
                        return Err(ShimError::invalid("ID properties root is not a group"));
                    }
                    let mut count = 0usize;
                    for child in root.list("data.group").take(MAX_GROUP_CHILDREN) {
                        if child.ty() != "IDProperty" {
                            return Err(ShimError::invalid(
                                "ID property group member is not an IDProperty",
                            ));
                        }
                        count += 1;
                        let name = child.string("name").to_owned();
                        if name == "_RNA_UI" {
                            continue;
                        }
                        if let Some(entry) = adapter_entry(child)? {
                            out.insert(name, entry);
                        }
                    }
                    if count >= MAX_GROUP_CHILDREN {
                        return Err(ShimError::invalid(
                            "ID property group is too large or cyclic",
                        ));
                    }
                }
                Ok(serde_json::to_string(&JsonValue::Object(out))?)
            }
            "apply" => {
                let parsed: JsonValue = serde_json::from_str(payload)?;
                let object = parsed
                    .as_object()
                    .ok_or_else(|| ShimError::invalid("payload_json must be a JSON object"))?;
                let mut present: HashSet<String> = self.idprop_keys(h)?.into_iter().collect();
                let mut created = Vec::new();
                let mut updated = Vec::new();
                let mut deleted = Vec::new();
                for (key, spec) in object {
                    let value = if let Some(meta) = spec.as_object() {
                        if let Some(default) = meta.get("default") {
                            default
                        } else if let Some(value) = meta.get("value") {
                            value
                        } else {
                            spec
                        }
                    } else {
                        spec
                    };
                    if value.is_null() {
                        if present.remove(key) {
                            self.idprop_remove(h, key)?;
                            deleted.push(JsonValue::String(key.clone()));
                        }
                        continue;
                    }
                    self.idprop_set(h, key, value.clone())?;
                    if present.insert(key.clone()) {
                        created.push(JsonValue::String(key.clone()));
                    } else {
                        updated.push(JsonValue::String(key.clone()));
                    }
                }
                let mut out = Map::new();
                out.insert("created".to_owned(), JsonValue::Array(created));
                out.insert("updated".to_owned(), JsonValue::Array(updated));
                out.insert("deleted".to_owned(), JsonValue::Array(deleted));
                Ok(serde_json::to_string(&JsonValue::Object(out))?)
            }
            other => Err(ShimError::unsupported(format!(
                "Unknown custom_props op: {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scalars_crud_and_key_order() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();
        assert!(engine.idprop_keys(h).unwrap().is_empty());
        assert!(engine.idprop_get(h, "missing").is_err());

        engine.idprop_set(h, "count", json!(42)).unwrap();
        engine.idprop_set(h, "ratio", json!(0.25)).unwrap();
        engine.idprop_set(h, "enabled", json!(true)).unwrap();
        engine.idprop_set(h, "label", json!("hello")).unwrap();

        assert_eq!(engine.idprop_get(h, "count").unwrap(), json!(42));
        assert_eq!(engine.idprop_get(h, "ratio").unwrap(), json!(0.25));
        assert_eq!(engine.idprop_get(h, "enabled").unwrap(), json!(true));
        assert_eq!(engine.idprop_get(h, "label").unwrap(), json!("hello"));
        assert_eq!(
            engine.idprop_keys(h).unwrap(),
            vec!["count", "ratio", "enabled", "label"]
        );

        // Updating keeps the property slot and order.
        engine.idprop_set(h, "count", json!(-7)).unwrap();
        engine.idprop_set(h, "label", json!("world")).unwrap();
        assert_eq!(engine.idprop_get(h, "count").unwrap(), json!(-7));
        assert_eq!(engine.idprop_get(h, "label").unwrap(), json!("world"));
        assert_eq!(
            engine.idprop_keys(h).unwrap(),
            vec!["count", "ratio", "enabled", "label"]
        );

        engine.idprop_remove(h, "enabled").unwrap();
        assert!(engine.idprop_get(h, "enabled").is_err());
        assert!(engine.idprop_remove(h, "enabled").is_err());
        assert_eq!(
            engine.idprop_keys(h).unwrap(),
            vec!["count", "ratio", "label"]
        );
        assert!(
            engine
                .idprop_set(h, &"x".repeat(MAX_IDPROP_NAME_BYTES), json!(1))
                .is_err()
        );
    }

    #[test]
    fn arrays_roundtrip_and_replace() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();

        engine.idprop_set(h, "ints", json!([1, -2, 3])).unwrap();
        engine.idprop_set(h, "floats", json!([0.5, 1.25])).unwrap();
        engine
            .idprop_set(h, "bools", json!([true, false, true]))
            .unwrap();
        engine.idprop_set(h, "empty", json!([])).unwrap();
        engine.idprop_set(h, "weights", json!([1, 2, 3])).unwrap();

        assert_eq!(engine.idprop_get(h, "ints").unwrap(), json!([1, -2, 3]));
        assert_eq!(engine.idprop_get(h, "floats").unwrap(), json!([0.5, 1.25]));
        assert_eq!(
            engine.idprop_get(h, "bools").unwrap(),
            json!([true, false, true])
        );
        assert_eq!(engine.idprop_get(h, "empty").unwrap(), json!([]));

        engine.idprop_set(h, "ints", json!([9, 8])).unwrap();
        assert_eq!(engine.idprop_get(h, "ints").unwrap(), json!([9, 8]));
        engine
            .idprop_set(h, "weights", json!([0.5, 1.5, 2.5]))
            .unwrap();
        assert_eq!(
            engine.idprop_get(h, "weights").unwrap(),
            json!([0.5, 1.5, 2.5])
        );

        assert!(engine.idprop_set(h, "ints", json!(["a"])).is_err());
        assert!(engine.idprop_set(h, "ints", json!([1, "a"])).is_err());
    }

    #[test]
    fn nested_groups_create_replace_and_remove() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();

        engine
            .idprop_set(
                h,
                "rig",
                json!({
                    "speed": 2,
                    "color": [0.1, 0.2, 0.3],
                    "inner": {"ok": true, "name": "ctrl"}
                }),
            )
            .unwrap();
        assert_eq!(
            engine.idprop_get(h, "rig").unwrap(),
            json!({
                "speed": 2,
                "color": [0.1, 0.2, 0.3],
                "inner": {"ok": true, "name": "ctrl"}
            })
        );
        assert_eq!(engine.idprop_keys(h).unwrap(), vec!["rig"]);

        // Replace the group in place with a scalar and back again.
        engine.idprop_set(h, "rig", json!(3)).unwrap();
        assert_eq!(engine.idprop_get(h, "rig").unwrap(), json!(3));
        engine
            .idprop_set(h, "rig", json!({"only": "kept"}))
            .unwrap();
        assert_eq!(
            engine.idprop_get(h, "rig").unwrap(),
            json!({"only": "kept"})
        );

        engine.idprop_set(h, "other", json!(1)).unwrap();
        engine.idprop_remove(h, "rig").unwrap();
        assert!(engine.idprop_get(h, "rig").is_err());
        assert_eq!(engine.idprop_get(h, "other").unwrap(), json!(1));
        assert_eq!(engine.idprop_keys(h).unwrap(), vec!["other"]);
    }

    #[test]
    fn custom_props_adapter_inspect_and_apply() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();
        engine.idprop_set(h, "existing", json!(1)).unwrap();

        let applied = engine
            .custom_props_op_json(
                "apply",
                "Cube",
                &json!({
                    "existing": 2.5,
                    "fresh": "text",
                    "gone": null
                })
                .to_string(),
            )
            .unwrap();
        let applied: JsonValue = serde_json::from_str(&applied).unwrap();
        assert_eq!(applied["created"], json!(["fresh"]));
        assert_eq!(applied["updated"], json!(["existing"]));
        assert_eq!(applied["deleted"], json!([]));

        let inspected = engine
            .custom_props_op_json("inspect", "Cube", "{}")
            .unwrap();
        let inspected: JsonValue = serde_json::from_str(&inspected).unwrap();
        assert_eq!(inspected["existing"]["value"], json!(2.5));
        assert_eq!(inspected["existing"]["type"], json!("FLOAT"));
        assert_eq!(inspected["fresh"]["value"], json!("text"));
        assert_eq!(inspected["fresh"]["type"], json!("STRING"));

        let deleted = engine
            .custom_props_op_json("apply", "Cube", &json!({"fresh": null}).to_string())
            .unwrap();
        let deleted: JsonValue = serde_json::from_str(&deleted).unwrap();
        assert_eq!(deleted["deleted"], json!(["fresh"]));
        assert!(engine.idprop_get(h, "fresh").is_err());
    }
}
