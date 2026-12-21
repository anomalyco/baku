//! The stock writer reserves a single light and camera. Additional devices
//! need real scene/view-layer bases, not just orphan OB/LA blocks. Ask the
//! writer to allocate those links, then replace the reserved mesh IDs while
//! retaining every address visible to the scene and collection.
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, writer::MeshObject};
use serde_json::Value;
use std::collections::HashMap;

pub(crate) struct Extra<'a> {
    template: &'static str,
    data: &'a Value,
    name: &'a str,
}

pub(crate) fn reserve<'a>(
    studio: &'a Value,
    meshes: &mut Vec<MeshObject>,
) -> Result<Vec<Extra<'a>>> {
    let mut extras = Vec::new();
    let mut first_light = true;
    let mut first_cam = true;
    for o in studio["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| o["linked"] != false)
    {
        let (template, kind) = match o["type"].as_str() {
            Some("CAMERA") => {
                if studio["scene"]["camera"] == o["name"]
                    || (studio["scene"]["camera"].is_null() && first_cam)
                {
                    first_cam = false;
                    continue;
                }
                ("CA", "cameras")
            }
            Some("LIGHT") => {
                if first_light {
                    first_light = false;
                    continue;
                }
                ("LA", "lights")
            }
            Some("EMPTY") => ("", ""),
            Some("ARMATURE") => {
                let oname = o["name"].as_str().unwrap_or("");
                let has_arm = studio["armatures"].as_array().is_some_and(|a| a.iter().any(|x| x["name"].as_str() == Some(oname)));
                if has_arm { ("AR", "") } else { ("", "") }
            }
            _ => continue,
        };
        let data = if kind.is_empty() {
            o
        } else {
            crate::studio::named(
                &studio[kind],
                o["data"].as_str().context("missing device data")?,
            )
            .context("device data not found")?
        };
        let object_name = o["name"].as_str().context("missing device name")?;
        let mut i = meshes.len();
        let mut name = format!("__ba_slot_{i}");
        while meshes.iter().any(|m| m.name == name) {
            i += 1;
            name = format!("__ba_slot_{i}");
        }
        meshes.push(MeshObject {
            name,
            transform: crate::export::blend_transform(&serde_json::from_value(o.clone())?),
            ..Default::default()
        });
        extras.push(Extra {
            template,
            data,
            name: object_name,
        });
    }
    Ok(extras)
}

fn numeric(v: ba_blend::Value<'_>, bytes: &mut [u8], name: &str, n: i64) -> Result<()> {
    let f = v
        .field(name)
        .with_context(|| format!("missing {}.{name}", v.ty()))?;
    let size = f.bytes().len();
    ensure!(matches!(size, 1 | 2 | 4 | 8), "unexpected integer width");
    bytes[f.offset()..f.offset() + size].copy_from_slice(&n.to_le_bytes()[..size]);
    Ok(())
}

pub(crate) fn expand(raw: Vec<u8>, extras: &[Extra<'_>]) -> Result<Vec<u8>> {
    if extras.is_empty() {
        return Ok(raw);
    }
    let file = Blend::parse(&raw)?;
    let h = file.header();
    let start = file
        .ids("OB")
        .count()
        .checked_sub(extras.len())
        .context("missing device objects")?;
    let mut objects = HashMap::new();
    let mut data = HashMap::new();
    for (ob, extra) in file.ids("OB").skip(start).zip(extras) {
        objects.insert(ob.old(), (ob, extra));
        data.insert(ob.ptr("data"), extra);
    }
    let mut out = h.encode()?;
    let mut skip = false;
    for b in file.blocks() {
        if b.code == *b"DATA" {
            if skip {
                continue;
            }
        } else {
            skip = false;
        }
        if let Some((ob, extra)) = objects.get(&b.old) {
            let mut bytes = file.payload(b).to_vec();
            let id = ob.field("id.name").context("object name")?;
            let dst = &mut bytes[id.offset()..id.offset() + id.bytes().len()];
            ensure!(extra.name.len() + 2 < dst.len(), "object name too long");
            dst[2..].fill(0);
            dst[2..extra.name.len() + 2].copy_from_slice(extra.name.as_bytes());
            let kind = match extra.template {
                "CA" => 11,
                "LA" => 10,
                "AR" => 25,
                _ => 0,
            };
            numeric(*ob, &mut bytes, "type", kind)?;
            for key in ["totcol", "actcol", "mat", "matbits"] {
                numeric(*ob, &mut bytes, key, 0)?;
            }
            if kind == 0 || kind == 25 {
                numeric(*ob, &mut bytes, "data", 0)?;
            }
            out.extend(b.encode(h)?);
            out.extend(bytes);
        } else if let Some(extra) = data.get(&b.old) {
            skip = true;
            if extra.template.is_empty() || extra.template == "AR" {
                continue;
            }
            let template = file
                .ids(extra.template)
                .next()
                .context("missing template")?;
            let mut block = *file.block(template.old()).context("missing device block")?;
            block.old = b.old;
            let mut bytes = template.bytes().to_vec();
            let id = template.field("id.name").context("missing id.name")?;
            let dst = &mut bytes[id.offset()..id.offset() + id.bytes().len()];
            let name = extra.data["name"]
                .as_str()
                .context("missing device data name")?;
            ensure!(name.len() + 2 < dst.len(), "device name too long");
            dst[2..].fill(0);
            dst[2..2 + name.len()].copy_from_slice(name.as_bytes());
            let mut float = |key: &str, v: &Value| -> Result<()> {
                let n = v.as_f64().context("missing device parameter")? as f32;
                ensure!(n.is_finite(), "invalid device parameter");
                let f = template
                    .field(key)
                    .with_context(|| format!("missing {key}"))?;
                ensure!(f.bytes().len() == 4, "unexpected field width");
                bytes[f.offset()..f.offset() + 4].copy_from_slice(&n.to_le_bytes());
                Ok(())
            };
            let d = extra.data;
            if extra.template == "CA" {
                float("lens", &d["lens"])?;
            } else {
                for key in ["energy", "energy_new"] {
                    float(key, &d["energy"])?;
                }
                for (i, key) in ["r", "g", "b"].into_iter().enumerate() {
                    float(key, &d["color"][i])?;
                }
                let ty = match d["type"].as_str() {
                    Some("SUN") => {
                        float("sun_angle", &d["angle"])?;
                        1
                    }
                    Some("POINT") => {
                        float("radius", &d["shadow_soft_size"])?;
                        0
                    }
                    Some("AREA") => {
                        for key in ["area_size", "area_sizey", "area_sizez"] {
                            float(key, &d["size"])?;
                        }
                        4
                    }
                    _ => return Err(crate::fallback("light type")),
                };
                numeric(template, &mut bytes, "type", ty)?;
            }
            out.extend(block.encode(h)?);
            out.extend(bytes);
        } else {
            out.extend(b.encode(h)?);
            out.extend(file.payload(b));
        }
    }
    Ok(out)
}
