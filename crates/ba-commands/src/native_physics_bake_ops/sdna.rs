//! Fixed-size SDNA field writes for values the engine exposes no property for (a point
//! cache's baked flag and folder, a rigid-body pointer).
//!
//! A write never changes a block's size or address: the edited stream differs from the
//! document only in the patched bytes, and the engine reloads it as a copy that keeps the
//! document's path. The engine has no in-place entry point for such an edit, so the reload
//! counts as a new file generation: it issues new handles (callers look objects up by name
//! again) and replays pending animated-write notes against the new handles. A command applies its edits
//! in one reload, after its last engine edit.

use super::{GpuHooks, scene};
use ba_blend::{Endian, Value};
use ba_core::dom::NativeEngine;
use ba_protocol::CommandError;

type Result<T> = std::result::Result<T, CommandError>;

/// Pending byte edits against one document revision.
pub(crate) struct Patches {
    base: usize,
    len: usize,
    edits: Vec<(usize, Vec<u8>)>,
}

impl Patches {
    pub(crate) fn new(engine: &NativeEngine) -> Self {
        let bytes = engine.document().as_bytes();
        Self {
            base: bytes.as_ptr() as usize,
            len: bytes.len(),
            edits: Vec::new(),
        }
    }

    fn slot(&self, field: Value<'_>, width: usize) -> Result<usize> {
        let bytes = field.bytes();
        let at = (bytes.as_ptr() as usize).wrapping_sub(self.base);
        if bytes.len() != width || at >= self.len || self.len - at < width {
            return Err(scene::internal(format!(
                "SDNA field of type {} is not a {width}-byte slot of this document",
                field.ty()
            )));
        }
        Ok(at)
    }

    /// Store an integer in a 1, 2, 4 or 8 byte field. The value may be given as the field's
    /// signed or unsigned reading; either way its low bytes are what is stored.
    pub(crate) fn int(&mut self, field: Value<'_>, value: i64) -> Result<()> {
        let width = field.bytes().len();
        let at = self.slot(field, width)?;
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(scene::internal("Unsupported integer field width"));
        }
        let bits = width as u32 * 8;
        let fits = bits == 64 || (-(1i64 << (bits - 1))..(1i64 << bits)).contains(&value);
        if !fits {
            return Err(scene::internal(format!(
                "{value} does not fit a {width}-byte field"
            )));
        }
        let bytes = match field.header().endian {
            Endian::Little => value.to_le_bytes()[..width].to_vec(),
            Endian::Big => value.to_be_bytes()[8 - width..].to_vec(),
        };
        self.edits.push((at, bytes));
        Ok(())
    }

    /// Store one float.
    pub(crate) fn float(&mut self, field: Value<'_>, value: f32) -> Result<()> {
        let at = self.slot(field, 4)?;
        let bytes = match field.header().endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        };
        self.edits.push((at, bytes.to_vec()));
        Ok(())
    }

    /// Clear a pointer field.
    pub(crate) fn null_pointer(&mut self, field: Value<'_>) -> Result<()> {
        let width = field.header().pointer_size;
        let at = self.slot(field, width)?;
        self.edits.push((at, vec![0; width]));
        Ok(())
    }

    /// Store a NUL-terminated string in a `char[N]` field.
    pub(crate) fn text(&mut self, field: Value<'_>, text: &str) -> Result<()> {
        let width = field.bytes().len();
        let at = self.slot(field, width)?;
        if text.len() >= width || text.contains('\0') {
            return Err(super::invalid(
                format!("'{text}' does not fit a {width}-byte text field"),
                "Use a shorter path.",
            ));
        }
        let mut bytes = vec![0; width];
        bytes[..text.len()].copy_from_slice(text.as_bytes());
        self.edits.push((at, bytes));
        Ok(())
    }

    /// Write the edits and reload the document. Resident GPU stacks are installed again.
    pub(crate) fn apply(self, engine: &mut NativeEngine, hooks: &GpuHooks) -> Result<()> {
        if self.edits.is_empty() {
            return Ok(());
        }
        let source = engine.document().as_bytes();
        if source.as_ptr() as usize != self.base || source.len() != self.len {
            return Err(scene::internal(
                "The document changed between collecting and applying SDNA edits",
            ));
        }
        let mut bytes = source.to_vec();
        for (at, edit) in &self.edits {
            bytes[*at..*at + edit.len()].copy_from_slice(edit);
        }
        let unsaved = engine.file_path().is_empty();
        let writes = engine.animated_writes();
        let io = |error: std::io::Error| scene::internal(format!("Staging an SDNA edit: {error}"));
        let dir = tempfile::tempdir().map_err(io)?;
        let staged = dir.path().join("edit.blend");
        std::fs::write(&staged, &bytes).map_err(io)?;
        if unsaved {
            // A reload without a path adopts the file name the stream recorded, which may be
            // a folder of the machine that authored it. Reload against the empty staging
            // folder instead, and drop the path again below.
            let home = dir.path().join("unsaved.blend");
            engine
                .file_set_filepath(Some(
                    home.to_str()
                        .ok_or_else(|| scene::internal("Non-UTF-8 staging path"))?,
                ))
                .map_err(|error| scene::shim("staging the unsaved document", error))?;
        }
        engine
            .file_open_copy(&staged)
            .map_err(|error| scene::shim("reloading the edited document", error))?;
        if unsaved {
            engine
                .file_set_filepath(None)
                .map_err(|error| scene::shim("keeping the document unsaved", error))?;
        }
        // Restore pending writes against their corresponding IDs in the edited stream.
        for row in writes {
            let Some(label) = row["id"].as_str() else {
                continue;
            };
            let Some((kind, name)) = label.split_once(" '") else {
                continue;
            };
            let Some(name) = name.strip_suffix('\'') else {
                continue;
            };
            let kind = match kind {
                "Light" => ba_core::dom::Kind::Light,
                "Node Tree" => ba_core::dom::Kind::ShaderNodeTree,
                other => ba_core::dom::Kind::from_type(other),
            };
            if let Ok(id) = engine.find(kind, name)
                && let Some(path) = row["data_path"].as_str()
                && let Some(index) = row["index"].as_i64()
            {
                engine.note_animated_write(id, path, index as i32);
            }
        }
        hooks.clone().reinstall(engine)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;
    use ba_core::dom::Kind;

    #[test]
    fn patches_change_only_their_bytes_and_keep_the_document_path() {
        let mut engine = testing::factory();
        let before = engine.document().as_bytes().to_vec();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let modifier = engine.create_modifier(cube, "MESH_CACHE", "Cache").unwrap();
        let grown = engine.document().as_bytes().to_vec();
        assert_ne!(before, grown);
        let mut patches = Patches::new(&engine);
        let value = engine.value(modifier).unwrap();
        patches
            .text(value.field("filepath").unwrap(), "//cache/cube.pc2")
            .unwrap();
        patches.int(value.field("type").unwrap(), 2).unwrap();
        assert!(patches.int(value.field("type").unwrap(), 4096).is_err());
        assert!(patches.int(value.field("type").unwrap(), -129).is_err());
        // A byte field reads back unsigned; both readings of 0xff are accepted.
        patches.int(value.field("flip_axis").unwrap(), 255).unwrap();
        patches.int(value.field("flip_axis").unwrap(), -1).unwrap();
        patches.int(value.field("flip_axis").unwrap(), 0).unwrap();
        assert!(
            patches
                .text(value.field("filepath").unwrap(), &"x".repeat(2048))
                .is_err()
        );
        patches.apply(&mut engine, &GpuHooks::default()).unwrap();
        assert_eq!(engine.file_path(), "");
        let after = engine.document().as_bytes();
        assert_eq!(after.len(), grown.len());
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let modifier = engine.find_modifier(cube, "Cache").unwrap();
        let value = engine.value(modifier).unwrap();
        assert_eq!(value.string("filepath"), "//cache/cube.pc2");
        assert_eq!(value.int("type"), 2);
        let changed = after.iter().zip(&grown).filter(|(a, b)| a != b).count();
        assert!(changed > 0 && changed <= 16 + 1, "{changed}");
    }

    #[test]
    fn a_stale_patch_set_is_refused() {
        let mut engine = testing::factory();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let modifier = engine.create_modifier(cube, "MESH_CACHE", "Cache").unwrap();
        let mut patches = Patches::new(&engine);
        patches
            .int(engine.value(modifier).unwrap().field("type").unwrap(), 2)
            .unwrap();
        engine.set_vec(cube, "location", &[1.0, 2.0, 3.0]).unwrap();
        assert!(patches.apply(&mut engine, &GpuHooks::default()).is_err());
    }
}
