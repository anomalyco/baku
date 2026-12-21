//! Shader node storage and the evaluated frame's id of a material.
use super::{Handle, NativeEngine, Result, ShimError};
use ba_scene_graph::Id;

/// A field of a storage record to set when the document's SDNA has it.
pub enum StorageField<'a> {
    Int(&'a str, i64),
    Floats(&'a str, &'a [f32]),
}

impl NativeEngine {
    /// Give a node the storage record its type keeps (`NodeTexImage`,
    /// `NodeShaderNormalMap`, ...), zeroed except for `fields`. A node that
    /// already has storage is refused.
    pub fn create_node_storage(
        &mut self,
        node: Handle,
        ty: &str,
        fields: &[StorageField<'_>],
    ) -> Result<()> {
        let view = self.value(node)?;
        if view.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        if view.ptr("storage") != 0 {
            return Err(ShimError::invalid("the node already has storage"));
        }
        let dna = self.document().dna();
        let record = dna
            .find(ty)
            .ok_or_else(|| ShimError::unsupported(format!("this document has no {ty}")))?;
        let known: Vec<bool> = fields
            .iter()
            .map(|field| {
                let (StorageField::Int(path, _) | StorageField::Floats(path, _)) = field;
                // A nested path is checked by its first member.
                let head = path.split('.').next().unwrap_or(path);
                dna.field(record, head).is_some()
            })
            .collect();
        self.writable(node)?;
        let (owner, key) = (node.key.owner, node.key);
        self.edit(|e| {
            let storage = e.add(owner, ty, 1)?;
            for (field, known) in fields.iter().zip(known) {
                if !known {
                    continue;
                }
                match field {
                    StorageField::Int(path, value) => e.int(storage, path, *value)?,
                    StorageField::Floats(path, values) => e.floats(storage, path, values)?,
                }
            }
            e.ptr(key, "storage", storage.old)
        })
    }

    /// The material's id in the evaluated frame, where it is drawn.
    pub fn material_frame_id(&self, material: Handle) -> Result<Option<Id>> {
        let name = self.value(material)?.id_name().to_owned();
        Ok(self.doc.evaluated().material_id(&name))
    }
}
