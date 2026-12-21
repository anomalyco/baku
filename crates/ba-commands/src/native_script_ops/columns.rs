//! The flat columns of a command call. A program hands `ba.mesh.from_buffers` its vertex
//! columns as typed arrays; a command that reads them here gets their bytes where the program
//! keeps them, with no number of them ever becoming JSON.
//!
//! The columns are lent for the one call, on the thread the program runs on: the program does
//! not run while its command does, so the bytes do not change under the reader.

#[cfg(feature = "script")]
use psychoscript::{HostValue, TypedArray, TypedKind};
#[cfg(feature = "script")]
use serde_json::{Value, json};

/// What the elements of a lent column are, in the machine's byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnKind {
    F32,
    I32,
    U32,
    U16,
    /// A Uint8Array, or the bytes a DataView covers.
    U8,
}

impl ColumnKind {
    /// The bytes of one element.
    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::U16 => 2,
            Self::U8 => 1,
        }
    }
}

/// A column as the VM handed it over: a view of the program's buffer, or the bytes of a
/// Uint8Array, which the VM passes by value.
#[cfg(feature = "script")]
#[derive(Clone)]
enum Lent {
    View(TypedArray),
    Bytes(std::sync::Arc<[u8]>),
}

/// The typed arrays of one call, by the path of the parameter each was passed as.
#[derive(Default)]
pub(super) struct Columns {
    #[cfg(feature = "script")]
    views: std::collections::BTreeMap<Vec<String>, (ColumnKind, Lent)>,
}

#[cfg(feature = "script")]
thread_local! {
    static LENT: std::cell::RefCell<Columns> = std::cell::RefCell::default();
}

/// The column the program passed at `path` (`["positions"]`, `["attributes", name, "data"]`),
/// lent to `f` as its element kind and its bytes. None when the call in progress on this
/// thread passed no typed array there: the parameter's JSON is then the column.
///
/// Two columns may be views of one buffer, which is locked while `f` runs: `f` must not ask
/// for another column.
pub fn with_column<T>(path: &[&str], f: impl FnOnce(ColumnKind, &[u8]) -> T) -> Option<T> {
    #[cfg(feature = "script")]
    {
        let found = LENT.with(|lent| {
            let lent = lent.borrow();
            lent.views
                .iter()
                .find(|(at, _)| at.iter().map(String::as_str).eq(path.iter().copied()))
                .map(|(_, column)| column.clone())
        });
        Some(match found? {
            (kind, Lent::View(array)) => array.with_bytes(|bytes| f(kind, bytes)),
            (kind, Lent::Bytes(bytes)) => f(kind, &bytes),
        })
    }
    #[cfg(not(feature = "script"))]
    {
        let _ = (path, f);
        None
    }
}

#[cfg(feature = "script")]
impl Columns {
    /// Run `f`, a command's dispatch, with these columns lent to it.
    pub(super) fn lend<T>(self, f: impl FnOnce() -> T) -> T {
        if self.views.is_empty() {
            return f();
        }
        struct Restore(Columns);
        impl Drop for Restore {
            fn drop(&mut self) {
                LENT.with(|lent| *lent.borrow_mut() = std::mem::take(&mut self.0));
            }
        }
        let _restore = Restore(LENT.with(|lent| lent.replace(self)));
        f()
    }
}

#[cfg(feature = "script")]
fn kind_of(array: &TypedArray) -> Option<ColumnKind> {
    Some(match array.kind() {
        TypedKind::F32 => ColumnKind::F32,
        TypedKind::I32 => ColumnKind::I32,
        TypedKind::U32 => ColumnKind::U32,
        TypedKind::U16 => ColumnKind::U16,
        TypedKind::U8 | TypedKind::DataView => ColumnKind::U8,
        _ => return None,
    })
}

/// A byte column as the list of its numbers: a colour's channels as 0..1 floats.
#[cfg(feature = "script")]
fn byte_list(path: &[String], bytes: &[u8]) -> Value {
    let colour = path.len() == 1 && path[0] == "colors";
    Value::Array(
        bytes
            .iter()
            .map(|byte| {
                if colour {
                    json!(f64::from(*byte) / 255.)
                } else {
                    json!(byte)
                }
            })
            .collect(),
    )
}

/// The parameters of a call that takes columns, and its typed arrays. With `lend` each typed
/// array is kept for [`with_column`] and its parameter is an empty list; without, the command
/// gets every column as the list of its numbers, a byte colour as the 0..1 float it stands for.
#[cfg(feature = "script")]
pub(super) fn split(
    value: &HostValue,
    lend: bool,
) -> Result<(Value, Columns), ba_core::dom::ShimError> {
    fn visit(
        value: &HostValue,
        path: &mut Vec<String>,
        lend: bool,
        columns: &mut Columns,
    ) -> Result<Value, ba_core::dom::ShimError> {
        match value {
            HostValue::Object(fields) if path.len() < 3 => {
                let mut out = serde_json::Map::new();
                for (key, value) in fields {
                    if matches!(value, HostValue::Undefined) {
                        continue;
                    }
                    let key = key.to_string_lossy().into_owned();
                    path.push(key.clone());
                    let item = visit(value, path, lend, columns);
                    path.pop();
                    out.insert(key, item?);
                }
                Ok(Value::Object(out))
            }
            HostValue::TypedArray(array) => match kind_of(array) {
                Some(kind) if lend => {
                    let view = Lent::View(array.clone());
                    columns.views.insert(path.clone(), (kind, view));
                    Ok(json!([]))
                }
                Some(ColumnKind::U8) => Ok(array.with_bytes(|bytes| byte_list(path, bytes))),
                _ => super::rna::to_json(value),
            },
            HostValue::Bytes(bytes) | HostValue::Buffer(bytes) if lend => {
                let bytes = Lent::Bytes(bytes.as_slice().into());
                columns.views.insert(path.clone(), (ColumnKind::U8, bytes));
                Ok(json!([]))
            }
            HostValue::Bytes(bytes) | HostValue::Buffer(bytes) => Ok(byte_list(path, bytes)),
            _ => super::rna::to_json(value),
        }
    }
    let mut columns = Columns::default();
    let params = visit(value, &mut Vec::new(), lend, &mut columns)?;
    Ok((params, columns))
}
