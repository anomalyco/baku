//! Shader node storage and the evaluated frame's id of a material.
use super::edit::Key;
use super::{Handle, NativeEngine, Result, ShimError};
use ba_blend::Endian;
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

    /// Populate or update the `ColorBand` storage of a `ShaderNodeValToRGB` node.
    pub fn set_color_ramp(
        &mut self,
        node: Handle,
        interpolation: &str,
        stops: &[(f32, [f32; 4])],
    ) -> Result<()> {
        let view = self.value(node)?;
        if view.ty() != "bNode" || view.string("idname") != "ShaderNodeValToRGB" {
            return Err(ShimError::invalid("expected a ShaderNodeValToRGB node"));
        }
        if stops.is_empty() || stops.len() > 32 {
            return Err(ShimError::range("ColorBand requires 1..=32 stops"));
        }
        if !stops
            .iter()
            .all(|(pos, rgba)| pos.is_finite() && rgba.iter().all(|c| c.is_finite()))
        {
            return Err(ShimError::value("non-finite color ramp stop"));
        }
        let ipotype = match interpolation {
            "LINEAR" => 0i64,
            "EASE" => 1,
            "B_SPLINE" => 2,
            "CARDINAL" => 3,
            "CONSTANT" => 4,
            _ => {
                return Err(ShimError::value(format!(
                    "invalid color ramp interpolation '{interpolation}'"
                )));
            }
        };
        let storage_old = view.ptr("storage");
        let endian = self.document().header().endian;
        let (elem_size, max_stops, offsets) = {
            let dna = self.document().dna();
            let band = dna
                .find("ColorBand")
                .ok_or_else(|| ShimError::unsupported("this document has no ColorBand"))?;
            let cbdata = dna
                .find("CBData")
                .ok_or_else(|| ShimError::unsupported("this document has no CBData"))?;
            let data_field = dna
                .field(band, "data")
                .ok_or_else(|| ShimError::missing("ColorBand.data"))?;
            let count = data_field.count.max(1);
            let elem_size = data_field.size / count;
            let off = |name: &str| -> Result<usize> {
                let f = dna
                    .field(cbdata, name)
                    .ok_or_else(|| ShimError::missing(format!("CBData.{name}")))?;
                if f.size != 4 || f.offset + 4 > elem_size {
                    return Err(ShimError::invalid(format!("invalid CBData.{name} layout")));
                }
                Ok(f.offset)
            };
            (
                elem_size,
                count,
                [off("pos")?, off("r")?, off("g")?, off("b")?, off("a")?],
            )
        };
        if stops.len() > max_stops {
            return Err(ShimError::range("too many color ramp stops"));
        }
        self.writable(node)?;
        let (owner, key) = (node.key.owner, node.key);
        let stops = stops.to_vec();
        self.edit(move |e| {
            let storage = if storage_old == 0 {
                let created = e.add(owner, "ColorBand", 1)?;
                e.ptr(key, "storage", created.old)?;
                created
            } else {
                Key::data(owner, storage_old)
            };
            e.int(storage, "tot", stops.len() as i64)?;
            e.int(storage, "cur", 0)?;
            e.int(storage, "ipotype", ipotype)?;
            e.int(storage, "ipotype_hue", 0)?;
            e.int(storage, "color_mode", 0)?;
            let buf = e.field(storage, "data")?;
            buf.fill(0);
            for (index, &(pos, [r, g, b, a])) in stops.iter().enumerate() {
                let base = index * elem_size;
                for (&off, val) in offsets.iter().zip([pos, r, g, b, a]) {
                    let bytes = match endian {
                        Endian::Little => val.to_bits().to_le_bytes(),
                        Endian::Big => val.to_bits().to_be_bytes(),
                    };
                    buf[base + off..base + off + 4].copy_from_slice(&bytes);
                }
            }
            Ok(())
        })
    }

    /// The material's id in the evaluated frame, where it is drawn.
    pub fn material_frame_id(&self, material: Handle) -> Result<Option<Id>> {
        let name = self.value(material)?.id_name().to_owned();
        if self.doc.dirty {
            return Ok(self.doc.flush_document()?.evaluated().material_id(&name));
        }
        Ok(self.doc.evaluated().material_id(&name))
    }
}
