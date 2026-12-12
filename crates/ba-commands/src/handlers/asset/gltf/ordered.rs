//! Blender's JSON writer has a fixed section order. Within an attribute map
//! it preserves insertion (accessor) order. Keep that ordering local to glTF
//! rather than changing serde_json map behavior for every Baku command.
use serde::{
    Serialize, Serializer,
    ser::{SerializeMap, SerializeSeq},
};
use serde_json::Value;

pub(super) struct Ordered<'a>(pub &'a Value, pub &'a str);

impl Serialize for Ordered<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Object(map) => {
                let order: &[&str] = match self.1 {
                    "" => &[
                        "asset",
                        "extensionsUsed",
                        "extensionsRequired",
                        "extensions",
                        "extras",
                        "scene",
                        "scenes",
                        "nodes",
                        "cameras",
                        "animations",
                        "materials",
                        "meshes",
                        "textures",
                        "images",
                        "skins",
                        "accessors",
                        "bufferViews",
                        "samplers",
                        "buffers",
                    ],
                    "extensions" => &[
                        "KHR_materials_clearcoat",
                        "KHR_materials_transmission",
                        "KHR_materials_emissive_strength",
                        "KHR_materials_volume",
                        "KHR_materials_specular",
                        "KHR_materials_sheen",
                        "KHR_materials_anisotropy",
                        "KHR_materials_iridescence",
                        "KHR_materials_dispersion",
                        "KHR_materials_ior",
                    ],
                    "KHR_materials_clearcoat" => &[
                        "clearcoatFactor",
                        "clearcoatRoughnessFactor",
                        "clearcoatTexture",
                        "clearcoatRoughnessTexture",
                        "clearcoatNormalTexture",
                    ],
                    "KHR_materials_anisotropy" => &[
                        "anisotropyStrength",
                        "anisotropyRotation",
                        "anisotropyTexture",
                    ],
                    "KHR_materials_specular" => &[
                        "specularFactor",
                        "specularTexture",
                        "specularColorFactor",
                        "specularColorTexture",
                    ],
                    "KHR_materials_iridescence" => &[
                        "iridescenceIor",
                        "iridescenceFactor",
                        "iridescenceTexture",
                        "iridescenceThicknessMaximum",
                        "iridescenceThicknessMinimum",
                        "iridescenceThicknessTexture",
                    ],
                    "lights" => &[
                        "color",
                        "intensity",
                        "spot",
                        "type",
                        "range",
                        "name",
                        "extensions",
                        "extras",
                    ],
                    _ => &[],
                };
                let mut keys: Vec<_> = map.keys().collect();
                if !order.is_empty() {
                    keys.sort_by_key(|k| {
                        order
                            .iter()
                            .position(|v| *v == k.as_str())
                            .unwrap_or(usize::MAX)
                    });
                } else if matches!(self.1, "attributes" | "targets") {
                    keys.sort_by_key(|k| map[*k].as_u64());
                }
                let mut out = serializer.serialize_map(Some(map.len()))?;
                for k in keys {
                    if k == "extras" {
                        out.serialize_entry(k, &map[k])?;
                    } else {
                        out.serialize_entry(k, &Ordered(&map[k], k))?;
                    }
                }
                out.end()
            }
            Value::Array(values) => {
                let mut out = serializer.serialize_seq(Some(values.len()))?;
                for value in values {
                    out.serialize_element(&Ordered(value, self.1))?;
                }
                out.end()
            }
            Value::Number(number)
                if !matches!(self.1, "specularColorFactor" | "sheenColorFactor")
                    && number.is_f64()
                    && number
                        .as_f64()
                        .is_some_and(|x| x.fract() == 0. && x.abs() < i64::MAX as f64) =>
            {
                serializer.serialize_i64(number.as_f64().unwrap() as i64)
            }
            value => value.serialize(serializer),
        }
    }
}
