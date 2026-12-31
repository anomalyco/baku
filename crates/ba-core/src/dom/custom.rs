//! ID property (IDProperty) SDNA CRUD on top of the staged DOM editor.
//!
//! Blender stores per-ID custom properties as a tree of 144-byte (5.3) or
//! 128-byte (2.9) "IDProperty" DATA blocks rooted at "ID.properties". Values
//! live inline for scalars, in a raw DATA block for strings and arrays, and
//! in a ListBase for groups. This module reads that schema directly and
//! allocates, rewrites and frees the corresponding blocks through Edit.

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use ba_data_abi::blend::{Dna, Endian, Value as BlendValue};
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

const IDP_STRING_SUB_UTF8: u8 = 0;
const IDP_STRING_SUB_BYTE: u8 = 1;

const MAX_IDPROP_NAME_BYTES: usize = 64;
const MAX_NESTING: usize = 64;

#[derive(Clone, Copy)]
struct Layout {
    elem_size: usize,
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
        let elem_size = dna
            .find("IDProperty")
            .and_then(|sdna| dna.structure(sdna))
            .map(|structure| structure.size)
            .ok_or_else(|| ShimError::unsupported("SDNA has no IDProperty structure"))?;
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
            elem_size,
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
    ["id.properties", "id_properties", "properties", "prop"]
        .into_iter()
        .find(|path| field_span(dna, ty, path).is_ok())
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

fn read_ptr_at(bytes: &[u8], offset: usize, header: ba_data_abi::blend::Header) -> Result<u64> {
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

fn read_meta_at(
    bytes: &[u8],
    layout: &Layout,
    header: ba_data_abi::blend::Header,
    offset: usize,
) -> Result<Meta> {
    let end = offset
        .checked_add(layout.elem_size)
        .ok_or_else(|| ShimError::invalid("IDProperty element offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty"))?;
    let ty = *slice
        .get(layout.type_off)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty"))?;
    let subtype = *slice
        .get(layout.subtype_off)
        .ok_or_else(|| ShimError::invalid("truncated IDProperty"))?;
    let ptr = read_ptr_at(slice, layout.pointer_off, header)?;
    let first = read_ptr_at(slice, layout.group_first_off, header)?;
    let next = read_ptr_at(slice, layout.next_off, header)?;
    let len = read_i32_at(slice, layout.len_off, header.endian)?;
    Ok(Meta {
        ty,
        subtype,
        ptr,
        first,
        len,
        next,
    })
}

fn read_meta(e: &Edit<'_>, layout: &Layout, header: ba_data_abi::blend::Header, key: Key) -> Result<Meta> {
    let bytes = e.bytes(key)?;
    read_meta_at(bytes, layout, header, 0)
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
    header: ba_data_abi::blend::Header,
    owner: u64,
    first: u64,
) -> Result<Vec<Key>> {
    let mut children = Vec::new();
    let mut seen = HashSet::new();
    let mut current = first;
    while current != 0 {
        if !seen.insert(current) {
            return Err(ShimError::invalid("cyclic IDProperty group"));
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
    header: ba_data_abi::blend::Header,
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

fn delete_block_if_present(e: &mut Edit<'_>, key: Key) {
    if e.bytes(key).is_ok() {
        let _ = e.delete(key);
    }
}

fn read_block_ptr(e: &Edit<'_>, key: Key, ty: &str, path: &str, header: ba_data_abi::blend::Header) -> u64 {
    let Ok((off, _)) = field_span(e.file.dna(), ty, path) else {
        return 0;
    };
    let Ok(bytes) = e.bytes(key) else {
        return 0;
    };
    read_ptr_at(bytes, off, header).unwrap_or(0)
}

fn read_block_i32(e: &Edit<'_>, key: Key, ty: &str, path: &str, header: ba_data_abi::blend::Header) -> i32 {
    let Ok((off, _)) = field_span(e.file.dna(), ty, path) else {
        return 0;
    };
    let Ok(bytes) = e.bytes(key) else {
        return 0;
    };
    read_i32_at(bytes, off, header.endian).unwrap_or(0)
}

fn free_ui_data(e: &mut Edit<'_>, header: ba_data_abi::blend::Header, owner: u64, ui_old: u64) -> Result<()> {
    if ui_old == 0 {
        return Ok(());
    }
    let key = Key::data(owner, ui_old);
    let Ok(value) = e.value(key) else {
        return Ok(());
    };
    let ty = value.ty().to_owned();
    let desc_path = if ty == "IDPropertyUIData" {
        "description"
    } else {
        "base.description"
    };
    let desc = read_block_ptr(e, key, &ty, desc_path, header);
    if desc != 0 {
        delete_block_if_present(e, Key::data(owner, desc));
    }
    match ty.as_str() {
        "IDPropertyUIDataFloat" | "IDPropertyUIDataBool" => {
            let ptr = read_block_ptr(e, key, &ty, "default_array", header);
            if ptr != 0 {
                delete_block_if_present(e, Key::data(owner, ptr));
            }
        }
        "IDPropertyUIDataString" => {
            let ptr = read_block_ptr(e, key, &ty, "default_value", header);
            if ptr != 0 {
                delete_block_if_present(e, Key::data(owner, ptr));
            }
        }
        "IDPropertyUIDataInt" => {
            let ptr = read_block_ptr(e, key, &ty, "default_array", header);
            if ptr != 0 {
                delete_block_if_present(e, Key::data(owner, ptr));
            }
            let enum_ptr = read_block_ptr(e, key, &ty, "enum_items", header);
            if enum_ptr != 0 {
                let enum_key = Key::data(owner, enum_ptr);
                let enum_num =
                    read_block_i32(e, key, &ty, "enum_items_num", header).max(0) as usize;
                let (item_size, offsets) = {
                    let dna = e.file.dna();
                    let size = dna
                        .find("IDPropertyUIDataEnumItem")
                        .and_then(|sdna| dna.structure(sdna))
                        .map_or(0, |structure| structure.size);
                    let offsets: Vec<usize> = ["identifier", "name", "description"]
                        .iter()
                        .filter_map(|path| {
                            field_span(dna, "IDPropertyUIDataEnumItem", path)
                                .ok()
                                .map(|(off, _)| off)
                        })
                        .collect();
                    (size, offsets)
                };
                let mut strings = Vec::new();
                if let Ok(bytes) = e.bytes(enum_key) {
                    let data = bytes.to_vec();
                    for index in 0..enum_num {
                        let base = index.saturating_mul(item_size);
                        for &off in &offsets {
                            let at = base.saturating_add(off);
                            if at + header.pointer_size <= data.len()
                                && let Ok(ptr) = read_ptr_at(&data, at, header)
                                && ptr != 0
                            {
                                strings.push(ptr);
                            }
                        }
                    }
                }
                for ptr in strings {
                    delete_block_if_present(e, Key::data(owner, ptr));
                }
                delete_block_if_present(e, enum_key);
            }
        }
        _ => {}
    }
    delete_block_if_present(e, key);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn free_meta(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_data_abi::blend::Header,
    owner: u64,
    element: &[u8],
    meta: &Meta,
    free_ui: bool,
    depth: usize,
) -> Result<()> {
    if depth > MAX_NESTING {
        return Err(depth_error());
    }
    match meta.ty {
        IDP_GROUP => {
            let children = list_children(e, layout, header, owner, meta.first)?;
            for child in children {
                delete_property(e, layout, header, owner, child)?;
            }
        }
        IDP_STRING | IDP_ARRAY if meta.ptr != 0 => {
            delete_block_if_present(e, Key::data(owner, meta.ptr));
        }
        IDP_IDPARRAY if meta.ptr != 0 => {
            let arr_key = Key::data(owner, meta.ptr);
            let count = if meta.len > 0 { meta.len as usize } else { 0 };
            let data = e.bytes(arr_key)?.to_vec();
            for index in 0..count {
                let off = index
                    .checked_mul(layout.elem_size)
                    .ok_or_else(|| ShimError::invalid("IDProperty array offset overflow"))?;
                let end = off
                    .checked_add(layout.elem_size)
                    .ok_or_else(|| ShimError::invalid("IDProperty array offset overflow"))?;
                let slice = data
                    .get(off..end)
                    .ok_or_else(|| ShimError::invalid("truncated IDProperty array"))?;
                let elem_meta = read_meta_at(&data, layout, header, off)?;
                free_meta(e, layout, header, owner, slice, &elem_meta, true, depth + 1)?;
            }
            delete_block_if_present(e, arr_key);
        }
        _ => {}
    }
    if free_ui
        && let Some(off) = layout.ui_off
        && off + header.pointer_size <= element.len()
    {
        let ui_old = read_ptr_at(element, off, header)?;
        free_ui_data(e, header, owner, ui_old)?;
    }
    Ok(())
}

fn free_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_data_abi::blend::Header,
    owner: u64,
    key: Key,
    free_ui: bool,
) -> Result<()> {
    let bytes = e.bytes(key)?.to_vec();
    let meta = read_meta_at(&bytes, layout, header, 0)?;
    free_meta(e, layout, header, owner, &bytes, &meta, free_ui, 0)
}

fn clear_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_data_abi::blend::Header,
    owner: u64,
    key: Key,
) -> Result<()> {
    free_property(e, layout, header, owner, key, true)?;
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

fn clear_property_payload(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_data_abi::blend::Header,
    owner: u64,
    key: Key,
) -> Result<()> {
    free_property(e, layout, header, owner, key, false)?;
    zero_at(e, key, layout.data_off, layout.data_size)?;
    e.int(key, "subtype", 0)?;
    e.int(key, "type", 0)?;
    e.int(key, "len", 0)?;
    e.int(key, "totallen", 0)?;
    Ok(())
}

fn delete_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_data_abi::blend::Header,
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

fn predicted_array_subtype(values: &[JsonValue], existing_subtype: Option<u8>) -> Result<u8> {
    if values.is_empty() {
        return Ok(existing_subtype
            .filter(|&kind| matches!(kind, IDP_INT | IDP_FLOAT | IDP_DOUBLE | IDP_BOOLEAN))
            .unwrap_or(IDP_DOUBLE));
    }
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
        return Ok(IDP_BOOLEAN);
    }
    if !all_number {
        return Err(ShimError::invalid(
            "ID property array has mixed booleans and numbers",
        ));
    }
    let all_json_integer = values.iter().all(|value| {
        value
            .as_number()
            .is_some_and(|number| number.is_i64() || number.is_u64())
    });
    let all_fit_i32 = values
        .iter()
        .all(|value| value.as_number().and_then(number_as_i32).is_some());
    Ok(match existing_subtype {
        Some(IDP_FLOAT) => IDP_FLOAT,
        Some(IDP_DOUBLE) => IDP_DOUBLE,
        Some(IDP_INT) if all_fit_i32 => IDP_INT,
        _ if all_json_integer && all_fit_i32 => IDP_INT,
        _ => IDP_DOUBLE,
    })
}

fn update_compatible(old_ty: u8, old_subtype: u8, value: &JsonValue) -> Result<bool> {
    let new_ty = match value {
        JsonValue::Null => IDP_ID,
        JsonValue::Bool(_) => IDP_BOOLEAN,
        JsonValue::Number(number) => {
            number_to_f64(number)?;
            match old_ty {
                IDP_FLOAT => IDP_FLOAT,
                IDP_DOUBLE => IDP_DOUBLE,
                IDP_INT if number_as_i32(number).is_some() => IDP_INT,
                _ if (number.is_i64() || number.is_u64()) && number_as_i32(number).is_some() => {
                    IDP_INT
                }
                _ => IDP_DOUBLE,
            }
        }
        JsonValue::String(_) => IDP_STRING,
        JsonValue::Array(_) => IDP_ARRAY,
        JsonValue::Object(_) => IDP_GROUP,
    };
    if new_ty != old_ty {
        return Ok(false);
    }
    if old_ty == IDP_ARRAY {
        let JsonValue::Array(values) = value else {
            return Ok(false);
        };
        let subtype = predicted_array_subtype(values, Some(old_subtype))?;
        if subtype != old_subtype {
            return Ok(false);
        }
    }
    Ok(true)
}

fn write_array_property(
    e: &mut Edit<'_>,

    header: ba_data_abi::blend::Header,
    owner: u64,
    key: Key,
    values: &[JsonValue],
    existing_subtype: Option<u8>,
) -> Result<()> {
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
                    let size = values
                        .len()
                        .checked_mul(4)
                        .ok_or_else(|| ShimError::invalid("ID property array size overflow"))?;
                    bytes.reserve(size);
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
                    let size = values
                        .len()
                        .checked_mul(4)
                        .ok_or_else(|| ShimError::invalid("ID property array size overflow"))?;
                    bytes.reserve(size);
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
                    let size = values
                        .len()
                        .checked_mul(8)
                        .ok_or_else(|| ShimError::invalid("ID property array size overflow"))?;
                    bytes.reserve(size);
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
        e.int(key, "totallen", 0)?;
    } else {
        let raw = e.raw(owner, &bytes)?;
        e.ptr(key, "data.pointer", raw.old)?;
        let len = i32::try_from(values.len())
            .map_err(|_| ShimError::invalid("ID property array length overflow"))?;
        e.int(key, "len", i64::from(len))?;
        e.int(key, "totallen", i64::from(len))?;
    }
    e.int(key, "subtype", i64::from(subtype))?;
    e.int(key, "type", i64::from(IDP_ARRAY))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn populate_property(
    e: &mut Edit<'_>,
    layout: &Layout,
    header: ba_data_abi::blend::Header,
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
            if text.as_bytes().contains(&0) {
                return Err(ShimError::invalid("ID property string contains a NUL byte"));
            }
            let len = text
                .len()
                .checked_add(1)
                .and_then(|len| i32::try_from(len).ok())
                .ok_or_else(|| ShimError::invalid("ID property string length overflow"))?;
            let mut bytes = Vec::with_capacity(text.len() + 1);
            bytes.extend_from_slice(text.as_bytes());
            bytes.push(0);
            let raw = e.raw(owner, &bytes)?;
            e.ptr(key, "data.pointer", raw.old)?;
            e.int(key, "len", i64::from(len))?;
            e.int(key, "totallen", i64::from(len))?;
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
    let Some(path) = id_properties_path(value.file().dna(), value.ty()) else {
        return Ok(None);
    };
    match value.follow(path) {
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
            for child in prop.list("data.group") {
                if child.ty() != "IDProperty" {
                    return Err(ShimError::invalid(
                        "ID property group member is not an IDProperty",
                    ));
                }
                let name = child.string("name").to_owned();
                let value = prop_to_json(child, depth + 1)?;
                map.insert(name, value);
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
        IDP_IDPARRAY => {
            let raw_len = prop.int("len");
            let len = usize::try_from(raw_len)
                .map_err(|_| ShimError::invalid("negative IDProperty array length"))?;
            let mut out = Vec::with_capacity(len);
            for element in prop.array("data.pointer").take(len) {
                if element.ty() != "IDProperty" {
                    return Err(ShimError::invalid(
                        "ID property array element is not an IDProperty",
                    ));
                }
                out.push(prop_to_json(element, depth + 1)?);
            }
            Ok(JsonValue::Array(out))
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
    for child in root.list("data.group") {
        if child.ty() == "IDProperty" && child.string("name") == key {
            return Ok(Some(child));
        }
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
        for child in root.list("data.group") {
            if child.ty() != "IDProperty" {
                return Err(ShimError::invalid(
                    "ID property group member is not an IDProperty",
                ));
            }
            keys.push(child.string("name").to_owned());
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
        let owner_old = h.owner();
        let target_key = h.key;
        self.check_driven(h, &data_path(key))?;
        let key_owned = key.to_owned();
        self.edit(move |e| {
            let layout = Layout::load(e.file.dna())?;
            let header = e.file.header();
            let root_key = if root_old == 0 {
                let root = e.add(owner_old, "IDProperty", 1)?;
                e.string(root, "name", "__root__")?;
                e.int(root, "type", i64::from(IDP_GROUP))?;
                e.int(root, "subtype", 0)?;
                e.int(root, "len", 0)?;
                e.int(root, "totallen", 0)?;
                e.ptr(target_key, props_path, root.old)?;
                root
            } else {
                Key::data(owner_old, root_old)
            };
            let root_meta = read_meta(e, &layout, header, root_key)?;
            if root_meta.ty != IDP_GROUP {
                return Err(ShimError::invalid("ID properties root is not a group"));
            }
            if let Some(child) =
                find_child_edit(e, &layout, header, owner_old, root_key, &key_owned)?
            {
                let old_meta = read_meta(e, &layout, header, child)?;
                let old_flag = e.value(child)?.int("flag");
                let compatible = update_compatible(old_meta.ty, old_meta.subtype, &value)?;
                if compatible {
                    clear_property_payload(e, &layout, header, owner_old, child)?;
                } else {
                    clear_property(e, &layout, header, owner_old, child)?;
                }
                populate_property(
                    e,
                    &layout,
                    header,
                    owner_old,
                    child,
                    &key_owned,
                    &value,
                    Some((old_meta.ty, old_meta.subtype)),
                    0,
                )?;
                if compatible {
                    e.int(child, "flag", old_flag)?;
                }
            } else {
                let child = e.add(owner_old, "IDProperty", 1)?;
                populate_property(
                    e, &layout, header, owner_old, child, &key_owned, &value, None, 0,
                )?;
                e.push(root_key, "data.group", child)?;
                let len = root_meta.len.saturating_add(1);
                e.int(root_key, "len", i64::from(len))?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Read a raw binary byte-string ID property (`IDP_STRING` with `IDP_STRING_SUB_BYTE`).
    /// Survives stock Blender 5.3 `.blend` save/load losslessly with zero JSON or base64 overhead.
    pub fn idprop_get_bytes(&self, h: Handle, key: &str) -> Result<Vec<u8>> {
        let Some(root) = self.read_prop_root(h)? else {
            return Err(ShimError::missing(format!("ID property '{key}' not found")));
        };
        let child = read_only_find_child(root, key)?
            .ok_or_else(|| ShimError::missing(format!("ID property '{key}' not found")))?;
        let ty = child.int("type");
        let subtype = child.int("subtype");
        if ty != i64::from(IDP_STRING) || subtype != i64::from(IDP_STRING_SUB_BYTE) {
            return Err(ShimError::invalid(format!(
                "ID property '{key}' is not a binary byte string (type={ty}, subtype={subtype})"
            )));
        }
        let len = child.int("len").max(0) as usize;
        if len == 0 {
            return Ok(Vec::new());
        }
        let data = child
            .data("data.pointer")
            .ok_or_else(|| ShimError::invalid(format!("ID property '{key}' missing data block")))?;
        if data.len() < len {
            return Err(ShimError::invalid(format!(
                "ID property '{key}' truncated: expected {len} bytes, got {}",
                data.len()
            )));
        }
        Ok(data[..len].to_vec())
    }

    /// Write a raw binary byte-string ID property (`IDP_STRING` with `IDP_STRING_SUB_BYTE`).
    /// Survives stock Blender 5.3 `.blend` save/load losslessly with zero JSON or base64 overhead.
    pub fn idprop_set_bytes(&mut self, h: Handle, key: &str, data: &[u8]) -> Result<()> {
        self.writable(h)?;
        validate_key(key)?;
        let byte_len = i32::try_from(data.len())
            .map_err(|_| ShimError::invalid("binary ID property length overflow"))?;
        let (props_path, root_old) = {
            let info = self.id_value_with_props(h)?;
            let ty = info.ty().to_owned();
            let path = id_properties_path(info.file().dna(), &ty)
                .ok_or_else(|| ShimError::invalid("ID type has no properties field"))?;
            (path, info.ptr(path))
        };
        let owner_old = h.owner();
        let target_key = h.key;
        self.check_driven(h, &data_path(key))?;
        let key_owned = key.to_owned();
        let bytes_owned = data.to_vec();
        self.edit(move |e| {
            let layout = Layout::load(e.file.dna())?;
            let header = e.file.header();
            let root_key = if root_old == 0 {
                let root = e.add(owner_old, "IDProperty", 1)?;
                e.string(root, "name", "__root__")?;
                e.int(root, "type", i64::from(IDP_GROUP))?;
                e.int(root, "subtype", 0)?;
                e.int(root, "len", 0)?;
                e.int(root, "totallen", 0)?;
                e.ptr(target_key, props_path, root.old)?;
                root
            } else {
                Key::data(owner_old, root_old)
            };
            let root_meta = read_meta(e, &layout, header, root_key)?;
            if root_meta.ty != IDP_GROUP {
                return Err(ShimError::invalid("ID properties root is not a group"));
            }
            let child = if let Some(existing) =
                find_child_edit(e, &layout, header, owner_old, root_key, &key_owned)?
            {
                // Same-length bytes keep every block, so the edit stays a patch.
                let current = e.value(existing)?;
                let pointer = current.ptr("data.pointer");
                if !bytes_owned.is_empty()
                    && pointer != 0
                    && current.int("type") == i64::from(IDP_STRING)
                    && current.int("subtype") == i64::from(IDP_STRING_SUB_BYTE)
                    && current.int("len") == i64::from(byte_len)
                    && let Ok(stored) = e.bytes_mut(Key::data(owner_old, pointer))
                    && stored.len() == bytes_owned.len()
                {
                    stored.copy_from_slice(&bytes_owned);
                    return Ok(());
                }
                clear_property(e, &layout, header, owner_old, existing)?;
                existing
            } else {
                let fresh = e.add(owner_old, "IDProperty", 1)?;
                e.push(root_key, "data.group", fresh)?;
                let len = root_meta.len.saturating_add(1);
                e.int(root_key, "len", i64::from(len))?;
                fresh
            };
            e.string(child, "name", &key_owned)?;
            e.int(child, "type", i64::from(IDP_STRING))?;
            e.int(child, "subtype", i64::from(IDP_STRING_SUB_BYTE))?;
            e.int(child, "len", i64::from(byte_len))?;
            e.int(child, "totallen", i64::from(byte_len))?;
            if bytes_owned.is_empty() {
                e.ptr(child, "data.pointer", 0)?;
            } else {
                let raw = e.raw(owner_old, &bytes_owned)?;
                e.ptr(child, "data.pointer", raw.old)?;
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
        let owner_old = h.owner();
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
            let root_key = Key::data(owner_old, root_old);
            let root_meta = read_meta(e, &layout, header, root_key)?;
            let child = find_child_edit(e, &layout, header, owner_old, root_key, &key_owned)?
                .ok_or_else(|| {
                    ShimError::missing(format!("ID property '{key_owned}' not found"))
                })?;
            e.unlink(root_key, "data.group", child)?;
            let len = root_meta.len.saturating_sub(1).max(0);
            e.int(root_key, "len", i64::from(len))?;
            delete_property(e, &layout, header, owner_old, child)?;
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
                    for child in root.list("data.group") {
                        if child.ty() != "IDProperty" {
                            return Err(ShimError::invalid(
                                "ID property group member is not an IDProperty",
                            ));
                        }
                        let name = child.string("name").to_owned();
                        if name == "_RNA_UI" {
                            continue;
                        }
                        if let Some(entry) = adapter_entry(child)? {
                            out.insert(name, entry);
                        }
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

    /// Update UI metadata (`IDPropertyUIData*`) on an existing custom property `key` of `h`
    /// (`ob.id_properties_ui(key).update({...})`).
    pub fn idprop_ui_update(
        &mut self,
        h: Handle,
        key: &str,
        updates: &Map<String, JsonValue>,
    ) -> Result<()> {
        self.writable(h)?;
        validate_key(key)?;
        for k in updates.keys() {
            if !matches!(
                k.as_str(),
                "min"
                    | "max"
                    | "soft_min"
                    | "soft_max"
                    | "step"
                    | "precision"
                    | "default"
                    | "description"
                    | "subtype"
            ) {
                return Err(ShimError::invalid(format!(
                    "id_properties_ui.update: unknown keyword '{k}'"
                )));
            }
        }
        let root = self
            .read_prop_root(h)?
            .ok_or_else(|| ShimError::missing(format!("ID property '{key}' not found")))?;
        let child_val = read_only_find_child(root, key)?
            .ok_or_else(|| ShimError::missing(format!("ID property '{key}' not found")))?;
        let ty = prop_type(child_val)?;
        let subtype = child_val.int("subtype") as u8;
        let current_val = prop_to_json(child_val, 0)?;
        let is_float =
            ty == IDP_FLOAT || ty == IDP_DOUBLE || (ty == IDP_ARRAY && matches!(subtype, IDP_FLOAT | IDP_DOUBLE));
        let is_int = ty == IDP_INT || (ty == IDP_ARRAY && subtype == IDP_INT);
        let is_bool = ty == IDP_BOOLEAN || (ty == IDP_ARRAY && subtype == IDP_BOOLEAN);
        let is_str = ty == IDP_STRING;
        let ui_struct = if is_float {
            "IDPropertyUIDataFloat"
        } else if is_int {
            "IDPropertyUIDataInt"
        } else if is_bool {
            "IDPropertyUIDataBool"
        } else if is_str {
            "IDPropertyUIDataString"
        } else {
            return Err(ShimError::unsupported(format!(
                "ID property '{key}' does not support UI data"
            )));
        };
        let as_f64 = |name: &str| -> Result<Option<f64>> {
            let Some(v) = updates.get(name) else {
                return Ok(None);
            };
            v.as_f64()
                .filter(|n| n.is_finite())
                .map(Some)
                .ok_or_else(|| ShimError::value(format!("'{name}' expects a finite number")))
        };
        let as_i32 = |name: &str| -> Result<Option<i32>> {
            let Some(v) = updates.get(name) else {
                return Ok(None);
            };
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| ShimError::value(format!("'{name}' expects an integer")))
        };
        let description = match updates.get("description") {
            None => None,
            Some(JsonValue::String(s)) if !s.contains('\0') => Some(s.clone()),
            Some(_) => return Err(ShimError::value("'description' expects a string")),
        };
        let f_min = if is_float { as_f64("min")? } else { None };
        let f_max = if is_float { as_f64("max")? } else { None };
        let f_smin = if is_float { as_f64("soft_min")? } else { None };
        let f_smax = if is_float { as_f64("soft_max")? } else { None };
        let f_step = if is_float { as_f64("step")? } else { None };
        let f_prec = if is_float { as_i32("precision")? } else { None };
        let f_def = if is_float && ty != IDP_ARRAY {
            as_f64("default")?
        } else {
            None
        };
        let i_min = if is_int { as_i32("min")? } else { None };
        let i_max = if is_int { as_i32("max")? } else { None };
        let i_smin = if is_int { as_i32("soft_min")? } else { None };
        let i_smax = if is_int { as_i32("soft_max")? } else { None };
        let i_step = if is_int { as_i32("step")? } else { None };
        let i_def = if is_int && ty != IDP_ARRAY {
            as_i32("default")?
        } else {
            None
        };

        let root_old = {
            let info = self.id_value_with_props(h)?;
            let ty_name = info.ty().to_owned();
            let path = id_properties_path(info.file().dna(), &ty_name)
                .ok_or_else(|| ShimError::invalid("ID type has no properties field"))?;
            info.ptr(path)
        };
        let owner_old = h.owner();
        let key_owned = key.to_owned();
        self.edit(move |e| {
            let layout = Layout::load(e.file.dna())?;
            let header = e.file.header();
            let root_key = Key::data(owner_old, root_old);
            let child = find_child_edit(e, &layout, header, owner_old, root_key, &key_owned)?
                .ok_or_else(|| ShimError::missing(format!("ID property '{key_owned}' not found")))?;
            let existing_ui_old = e.value(child)?.ptr("ui_data");
            let (ui_key, fresh) = if existing_ui_old != 0
                && e.value(Key::data(owner_old, existing_ui_old))
                    .is_ok_and(|u| u.ty() == ui_struct)
            {
                (Key::data(owner_old, existing_ui_old), false)
            } else {
                if existing_ui_old != 0 {
                    free_ui_data(e, header, owner_old, existing_ui_old)?;
                }
                let ui = e.add(owner_old, ui_struct, 1)?;
                e.ptr(child, "ui_data", ui.old)?;
                (ui, true)
            };
            let write_f64_field = |e: &mut Edit<'_>, field: &str, val: f64| -> Result<()> {
                let (off, size) = field_span(e.file.dna(), ui_struct, field)?;
                match size {
                    8 => write_at(e, ui_key, off, &endian_f64(val, header.endian)),
                    4 => write_at(e, ui_key, off, &endian_f32(val as f32, header.endian)),
                    _ => Err(ShimError::unsupported("unexpected UI float width")),
                }
            };
            if fresh && is_float {
                let def = current_val.as_f64().unwrap_or(0.0);
                write_f64_field(e, "min", -10_000.0)?;
                write_f64_field(e, "max", 10_000.0)?;
                write_f64_field(e, "soft_min", -10_000.0)?;
                write_f64_field(e, "soft_max", 10_000.0)?;
                e.floats(ui_key, "step", &[1.0])?;
                e.int(ui_key, "precision", 3)?;
                if ty != IDP_ARRAY {
                    write_f64_field(e, "default_value", def)?;
                }
            } else if fresh && is_int {
                let def = current_val.as_i64().unwrap_or(0);
                e.int(ui_key, "min", -10_000)?;
                e.int(ui_key, "max", 10_000)?;
                e.int(ui_key, "soft_min", -10_000)?;
                e.int(ui_key, "soft_max", 10_000)?;
                e.int(ui_key, "step", 1)?;
                if ty != IDP_ARRAY {
                    e.int(ui_key, "default_value", def)?;
                }
            }
            if let Some(desc) = &description {
                let old_desc = if fresh {
                    0
                } else {
                    e.value(ui_key)?.ptr("base.description")
                };
                let new_desc = if desc.is_empty() {
                    0
                } else {
                    let mut bytes = Vec::with_capacity(desc.len() + 1);
                    bytes.extend_from_slice(desc.as_bytes());
                    bytes.push(0);
                    e.raw(owner_old, &bytes)?.old
                };
                e.ptr(ui_key, "base.description", new_desc)?;
                if old_desc != 0 {
                    delete_block_if_present(e, Key::data(owner_old, old_desc));
                }
            }
            if is_float {
                if let Some(v) = f_min {
                    write_f64_field(e, "min", v)?;
                    if f_smin.is_none() && fresh {
                        write_f64_field(e, "soft_min", v)?;
                    }
                }
                if let Some(v) = f_max {
                    write_f64_field(e, "max", v)?;
                    if f_smax.is_none() && fresh {
                        write_f64_field(e, "soft_max", v)?;
                    }
                }
                if let Some(v) = f_smin {
                    write_f64_field(e, "soft_min", v)?;
                }
                if let Some(v) = f_smax {
                    write_f64_field(e, "soft_max", v)?;
                }
                if let Some(v) = f_step {
                    e.floats(ui_key, "step", &[v as f32])?;
                }
                if let Some(v) = f_prec {
                    e.int(ui_key, "precision", i64::from(v))?;
                }
                if let Some(v) = f_def {
                    write_f64_field(e, "default_value", v)?;
                }
            } else if is_int {
                if let Some(v) = i_min {
                    e.int(ui_key, "min", i64::from(v))?;
                    if i_smin.is_none() && fresh {
                        e.int(ui_key, "soft_min", i64::from(v))?;
                    }
                }
                if let Some(v) = i_max {
                    e.int(ui_key, "max", i64::from(v))?;
                    if i_smax.is_none() && fresh {
                        e.int(ui_key, "soft_max", i64::from(v))?;
                    }
                }
                if let Some(v) = i_smin {
                    e.int(ui_key, "soft_min", i64::from(v))?;
                }
                if let Some(v) = i_smax {
                    e.int(ui_key, "soft_max", i64::from(v))?;
                }
                if let Some(v) = i_step {
                    e.int(ui_key, "step", i64::from(v))?;
                }
                if let Some(v) = i_def {
                    e.int(ui_key, "default_value", i64::from(v))?;
                }
            }
            Ok(())
        })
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

    #[test]
    fn embedded_ids_and_prop_roots_roundtrip() {
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.active_scene().unwrap();
        let master = engine.ptr(scene, "master_collection").unwrap().unwrap();
        engine.idprop_set(master, "tag", json!(1)).unwrap();
        assert_eq!(engine.idprop_get(master, "tag").unwrap(), json!(1));
        engine.idprop_set(master, "tag", json!(2)).unwrap();
        assert_eq!(engine.idprop_get(master, "tag").unwrap(), json!(2));

        let arm = engine.create(Kind::Armature, "Arm").unwrap();
        let bone = engine
            .create_bone(arm, "B", [0., 0., 0.], [0., 0., 1.], None)
            .unwrap();
        engine.idprop_set(bone, "ctrl", json!(1.5)).unwrap();
        assert_eq!(engine.idprop_get(bone, "ctrl").unwrap(), json!(1.5));
        engine.idprop_remove(bone, "ctrl").unwrap();
        assert!(engine.idprop_get(bone, "ctrl").is_err());

        let layer = engine.view_layer().unwrap();
        engine.idprop_set(layer, "tag", json!(true)).unwrap();
        assert_eq!(engine.idprop_get(layer, "tag").unwrap(), json!(true));
    }

    #[test]
    fn string_and_array_totallen_match_length() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();
        engine.idprop_set(h, "label", json!("hello")).unwrap();
        engine.idprop_set(h, "ints", json!([1, 2, 3])).unwrap();
        let value = engine.value(h).unwrap();
        let root = value.follow("id.properties").unwrap();
        let child = |name: &str| {
            root.list("data.group")
                .find(|child| child.string("name") == name)
                .unwrap()
        };
        let label = child("label");
        assert_eq!(label.int("len"), 6);
        assert_eq!(label.int("totallen"), 6);
        let ints = child("ints");
        assert_eq!(ints.int("len"), 3);
        assert_eq!(ints.int("totallen"), 3);
    }

    fn find_child_key(e: &Edit<'_>, owner: u64, root_old: u64, name: &str) -> (Key, Meta) {
        let layout = Layout::load(e.file.dna()).unwrap();
        let header = e.file.header();
        let root = Key::data(owner, root_old);
        let child = find_child_edit(e, &layout, header, owner, root, name)
            .unwrap()
            .unwrap();
        let meta = read_meta(e, &layout, header, child).unwrap();
        (child, meta)
    }

    #[test]
    fn compatible_update_preserves_ui_data_and_flag() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();
        let owner = h.owner();
        engine.idprop_set(h, "jaw", json!(0.1)).unwrap();
        let root_old = engine.value(h).unwrap().ptr("id.properties");
        let (ui_old, desc_old, arr_old) = engine
            .edit(|e| {
                let (child, _) = find_child_key(e, owner, root_old, "jaw");
                let ui = e.add(owner, "IDPropertyUIDataFloat", 1)?;
                let desc = e.raw(owner, b"Jaw\0")?;
                let default_array = e.raw(owner, &[0u8; 16])?;
                e.ptr(ui, "base.description", desc.old)?;
                e.ptr(ui, "default_array", default_array.old)?;
                e.int(ui, "default_array_len", 2)?;
                e.ptr(child, "ui_data", ui.old)?;
                e.int(child, "flag", 4096)?;
                Ok((ui.old, desc.old, default_array.old))
            })
            .unwrap();
        let blocks = engine.document().blocks().len();
        engine.idprop_set(h, "jaw", json!(0.5)).unwrap();
        assert_eq!(engine.idprop_get(h, "jaw").unwrap(), json!(0.5));
        assert_eq!(engine.document().blocks().len(), blocks);
        {
            let value = engine.value(h).unwrap();
            let root = value.follow("id.properties").unwrap();
            let jaw = root
                .list("data.group")
                .find(|child| child.string("name") == "jaw")
                .unwrap();
            assert_eq!(jaw.int("flag"), 4096);
            assert_eq!(jaw.ptr("ui_data"), ui_old);
            let ui = value.get(ui_old).unwrap();
            assert_eq!(ui.ptr("base.description"), desc_old);
            assert_eq!(ui.ptr("default_array"), arr_old);
        }
        // An incompatible update frees the old UI metadata tree.
        engine.idprop_set(h, "jaw", json!("text")).unwrap();
        let file = engine.document();
        assert!(file.block(ui_old).is_none());
        assert!(file.block(desc_old).is_none());
        assert!(file.block(arr_old).is_none());
    }

    #[test]
    fn idparray_reads_and_frees_element_children() {
        let mut engine = NativeEngine::new().unwrap();
        let h = engine.create(Kind::Object, "Cube").unwrap();
        let owner = h.owner();
        engine.idprop_set(h, "items", json!([1, 2])).unwrap();
        let root_old = engine.value(h).unwrap().ptr("id.properties");
        let (arr_old, child_old) = engine
            .edit(|e| {
                let (items, _) = find_child_key(e, owner, root_old, "items");
                let header = e.file.header();
                let layout = Layout::load(e.file.dna()).unwrap();
                let sdna = e.file.dna().find("IDProperty").unwrap();
                let elem = e.file.dna().structure(sdna).unwrap().size;
                let arr = e.add(owner, "IDProperty", 2)?;
                let inner = e.add(owner, "IDProperty", 1)?;
                e.string(inner, "name", "inner")?;
                e.int(inner, "type", i64::from(IDP_INT))?;
                e.int(inner, "data.val", 42)?;
                let payload = e.bytes_mut(arr)?;
                let write_i32 = |dst: &mut [u8], off: usize, value: i32| {
                    dst[off..off + 4].copy_from_slice(&endian_i32(value, header.endian));
                };
                let write_ptr = |dst: &mut [u8], off: usize, value: u64| match header.pointer_size {
                    8 => dst[off..off + 8].copy_from_slice(&match header.endian {
                        Endian::Little => value.to_le_bytes(),
                        Endian::Big => value.to_be_bytes(),
                    }),
                    4 => dst[off..off + 4].copy_from_slice(&match header.endian {
                        Endian::Little => (value as u32).to_le_bytes(),
                        Endian::Big => (value as u32).to_be_bytes(),
                    }),
                    _ => unreachable!(),
                };
                write_i32(payload, layout.type_off, i64::from(IDP_GROUP) as i32);
                write_i32(payload, layout.len_off, 1);
                payload[layout.name_off] = b'g';
                write_ptr(payload, layout.group_first_off, inner.old);
                let second = elem;
                write_i32(payload, second + layout.type_off, i64::from(IDP_INT) as i32);
                payload[second + layout.name_off] = b'i';
                write_i32(payload, second + layout.val_off, 7);
                e.ptr(items, "data.pointer", arr.old)?;
                e.int(items, "type", i64::from(IDP_IDPARRAY))?;
                e.int(items, "len", 2)?;
                e.int(items, "totallen", 2)?;
                Ok((arr.old, inner.old))
            })
            .unwrap();
        assert_eq!(
            engine.idprop_get(h, "items").unwrap(),
            json!([{"inner": 42}, 7])
        );
        engine.idprop_remove(h, "items").unwrap();
        let file = engine.document();
        assert!(file.block(arr_old).is_none());
        assert!(file.block(child_old).is_none());
    }
}
