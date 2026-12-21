//! The flat columns of a `mesh.from_buffers` call. A program hands the command its vertex
//! columns as typed arrays; they go to the call beside its JSON, typed as they are, and no
//! number of them is ever a JSON value. The parameter of each holds an empty list.

use crate::native_core_ops::mesh::buffers::{Column, Columns};
use ba_core::dom::ShimError;
use psychoscript::{HostValue, TypedArray, TypedKind};
use serde_json::{Value, json};

/// The elements of a typed array, copied out of the program's buffer once.
fn column(array: &TypedArray) -> Option<Column> {
    fn elements<const N: usize, T>(bytes: &[u8], read: fn([u8; N]) -> T) -> Vec<T> {
        bytes.as_chunks::<N>().0.iter().map(|b| read(*b)).collect()
    }
    array.with_bytes(|bytes| {
        Some(match array.kind() {
            TypedKind::F32 => Column::F32(elements(bytes, f32::from_ne_bytes)),
            TypedKind::I32 => Column::I32(elements(bytes, i32::from_ne_bytes)),
            TypedKind::U32 => Column::U32(elements(bytes, u32::from_ne_bytes)),
            TypedKind::U16 => Column::U16(elements(bytes, u16::from_ne_bytes)),
            TypedKind::U8 | TypedKind::DataView => Column::U8(bytes.to_vec()),
            _ => return None,
        })
    })
}

/// The call's parameters as JSON, and the typed arrays among them by where each was passed
/// (`["positions"]`, `["attributes", name, "data"]`). A typed array of a kind no column has
/// stays the list of its numbers.
pub(super) fn split(value: &HostValue) -> Result<(Value, Columns), ShimError> {
    fn visit(
        value: &HostValue,
        path: &mut Vec<String>,
        columns: &mut Columns,
    ) -> Result<Value, ShimError> {
        let mut hand = |column: Column, path: &[String]| {
            let path: Vec<&str> = path.iter().map(String::as_str).collect();
            columns.insert(&path, column);
            json!([])
        };
        match value {
            HostValue::Object(fields) if path.len() < 3 => {
                let mut out = serde_json::Map::new();
                for (key, value) in fields {
                    if matches!(value, HostValue::Undefined) {
                        continue;
                    }
                    let key = key.to_string_lossy().into_owned();
                    path.push(key.clone());
                    let item = visit(value, path, columns);
                    path.pop();
                    out.insert(key, item?);
                }
                Ok(Value::Object(out))
            }
            HostValue::TypedArray(array) => match column(array) {
                Some(column) => Ok(hand(column, path)),
                None => super::rna::to_json(value),
            },
            // A Uint8Array reaches the host by value.
            HostValue::Bytes(bytes) | HostValue::Buffer(bytes) => {
                Ok(hand(Column::U8(bytes.clone()), path))
            }
            _ => super::rna::to_json(value),
        }
    }
    let mut columns = Columns::default();
    let params = visit(value, &mut Vec::new(), &mut columns)?;
    Ok((params, columns))
}
