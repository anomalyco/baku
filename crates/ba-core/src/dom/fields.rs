//! Fixed-width edits of simulation and animation fields without a mapped RNA setter.
//! A batch pins its source SDNA stream. It owns neither a writable document nor an
//! unchecked byte range: every destination must be a supported member of a local ID
//! or one of its DATA blocks.

use super::{Key, NativeEngine, Result, ShimError};
use ba_blend::{Endian, Value};
use std::sync::Arc;

/// Field writes collected from a single authored document, in insertion order.
/// Commit with [`NativeEngine::apply_fields`]. Dropping a batch discards its writes.
pub struct FieldEdits {
    source: Arc<crate::blend_bridge::BlendSidecar>,
    /// Holds the laid-out view of an edited source, which fields come from.
    lazy: Arc<super::LazyDoc>,
    writes: Vec<(Key, usize, Vec<u8>)>,
}

impl NativeEngine {
    /// Start a batch against the current authored (not evaluated) stream.
    pub fn field_edits(&self) -> FieldEdits {
        FieldEdits {
            source: self.doc.file.clone(),
            lazy: self.doc.lazy.clone(),
            writes: Vec::new(),
        }
    }

    /// Validate and publish all field writes as one ordinary edit, retaining file identity,
    /// handles, pending animation writes and resident evaluators. A stale batch or a failed
    /// evaluation leaves the authored and evaluated documents untouched.
    pub fn apply_fields(&mut self, edits: FieldEdits) -> Result<()> {
        if !Arc::ptr_eq(&self.doc.file, &edits.source) {
            return Err(ShimError::removed(
                "field edits belong to another document revision",
            ));
        }
        if edits.writes.is_empty() {
            return Ok(());
        }
        let mut checked = std::collections::HashSet::new();
        for &(key, _, _) in &edits.writes {
            if checked.insert(key) {
                self.writable(self.handle(key)?)?;
            }
        }
        self.edit(|editor| {
            for (key, offset, bytes) in edits.writes {
                editor
                    .bytes_mut(key)?
                    .get_mut(offset..offset + bytes.len())
                    .ok_or_else(|| ShimError::range("field outside its block"))?
                    .copy_from_slice(&bytes);
            }
            Ok(())
        })
    }
}

#[derive(Clone, Copy)]
enum FieldType {
    Integer,
    Float,
    Text,
    Detach,
}

impl FieldEdits {
    fn stage(&mut self, field: Value<'_>, kind: FieldType, bytes: Vec<u8>) -> Result<()> {
        let invalid = || ShimError::value("expected a field of the current authored document");
        let file = match self.source.blend() {
            live if live.is_edited() => self.lazy.laid_out.get().ok_or_else(invalid)?,
            live => live,
        };
        if !std::ptr::eq(field.file(), file) || field.bytes().len() != bytes.len() {
            return Err(invalid());
        }
        // DATA addresses can repeat under different IDs. Resolve by block position, then
        // retain the owner-scoped key and the offset (including any array element index).
        let start = field.block_start();
        let blocks = file.blocks();
        let index = blocks
            .binary_search_by_key(&start, |block| block.start)
            .map_err(|_| invalid())?;
        let block = blocks[index];
        let payload = file.payload(&block);
        let expected_slice = payload
            .get(field.offset()..field.offset().saturating_add(bytes.len()))
            .ok_or_else(invalid)?;
        if !std::ptr::eq(expected_slice.as_ptr(), field.bytes().as_ptr()) {
            return Err(invalid());
        }
        let key = if block.code == *b"DATA" {
            let owner = blocks[..index]
                .iter()
                .rev()
                .find(|b| b.code != *b"DATA")
                .ok_or_else(invalid)?;
            Key::data(owner.old, block.old)
        } else {
            Key::id(block.old)
        };
        let base = key.value(file)?;
        let stride = base.bytes().len();
        if stride == 0 || base.bytes().as_ptr() != file.payload(&block).as_ptr() {
            return Err(invalid());
        }
        let offset = field.offset() % stride;
        let member = |name: &str| {
            base.field(name).is_some_and(|v| {
                v.offset() == offset && v.bytes().len() == bytes.len() && v.ty() == field.ty()
            })
        };
        // Never expose whole records, arbitrary pointers, list links or ID metadata.
        let allowed = match (base.ty(), kind) {
            ("PointCache", FieldType::Integer) => [
                "flag",
                "startframe",
                "endframe",
                "step",
                "simframe",
                "last_exact",
                "last_valid",
                "totpoint",
                "index",
            ]
            .into_iter()
            .any(member),
            ("PointCache", FieldType::Text) => member("name") || member("path"),
            ("PointCache", FieldType::Detach) => member("mem_cache") && field.ty() == "ListBase",
            ("Object", FieldType::Detach) => member("rigidbody_object"),
            ("Object", FieldType::Float) => {
                member("rotAngle")
                    || base.field("rotAxis").is_some_and(|axis| {
                        (0..3).any(|i| {
                            axis.at(i)
                                .is_some_and(|v| v.offset() == offset && v.bytes().len() == 4)
                        })
                    })
            }
            ("MeshCacheModifierData", FieldType::Integer) => {
                ["type", "interp", "forward_axis", "up_axis", "flip_axis"]
                    .into_iter()
                    .any(member)
            }
            ("MeshCacheModifierData", FieldType::Float) => {
                member("factor") || member("frame_start") || member("frame_scale")
            }
            ("MeshCacheModifierData", FieldType::Text) => member("filepath"),
            ("FCurve", FieldType::Integer) => member("flag"),
            ("BezTriple", FieldType::Integer) => member("ipo"),
            ("ClothSimSettings", FieldType::Integer) => member("flags"),
            ("Object", FieldType::Integer) => member("softflag"),
            ("DisplaceModifierData", FieldType::Float) => member("strength"),
            _ => false,
        };
        if !allowed {
            return Err(ShimError::read_only(format!(
                "unsupported field edit on {}",
                base.ty()
            )));
        }
        self.writes.push((key, field.offset(), bytes));
        Ok(())
    }

    /// Set a cache, simulation or interpolation integer, using the stream's byte order.
    pub fn int(&mut self, field: Value<'_>, value: i64) -> Result<()> {
        let width = field.bytes().len();
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(ShimError::value("expected an integer field"));
        }
        let bits = width * 8;
        if bits < 64 && (value < -(1i64 << (bits - 1)) || value >= 1i64 << bits) {
            return Err(ShimError::range("integer outside field range"));
        }
        let bytes = match field.header().endian {
            Endian::Little => value.to_le_bytes()[..width].to_vec(),
            Endian::Big => value.to_be_bytes()[8 - width..].to_vec(),
        };
        self.stage(field, FieldType::Integer, bytes)
    }

    /// Set a finite component of a transform or modifier.
    pub fn float(&mut self, field: Value<'_>, value: f32) -> Result<()> {
        if !value.is_finite() || field.ty() != "float" {
            return Err(ShimError::value("expected a finite float"));
        }
        let bytes = match field.header().endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        };
        self.stage(field, FieldType::Float, bytes.to_vec())
    }

    /// Set a cache name or path in a fixed-size C string.
    pub fn text(&mut self, field: Value<'_>, value: &str) -> Result<()> {
        if field.ty() != "char"
            || field.bytes().len() > 1024
            || value.len() >= field.bytes().len()
            || value.contains('\0')
        {
            return Err(ShimError::value("invalid cache name or path"));
        }
        let mut bytes = vec![0; field.bytes().len()];
        bytes[..value.len()].copy_from_slice(value.as_bytes());
        self.stage(field, FieldType::Text, bytes)
    }

    /// Clear an object's rigid-body reference or a point cache's entire embedded frame
    /// list. A caller cannot write addresses or clear one end of the list in isolation.
    pub fn detach(&mut self, field: Value<'_>) -> Result<()> {
        let width = if field.ty() == "ListBase" { 2 } else { 1 } * field.header().pointer_size;
        self.stage(field, FieldType::Detach, vec![0; width])
    }
}
