//! Edit only fixed-width fields on the writer's generated 5.3 records.
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Endian};
use serde_json::{Value, json};
use std::collections::HashMap;

fn field<'a>(file: &'a mut Blend<'_>, old: u64, key: &str) -> Result<&'a mut [u8]> {
    let f = file
        .get(old)
        .and_then(|v| v.field(key))
        .with_context(|| format!("missing device field {key}"))?;
    let range = f.offset()..f.offset() + f.bytes().len();
    file.data_mut(old)?
        .get_mut(range)
        .context("invalid field offset")
}
fn set(file: &mut Blend<'_>, old: u64, key: &str, v: i64) -> Result<()> {
    let dst = field(file, old, key)?;
    let b = v.to_le_bytes();
    ensure!(
        match dst.len() {
            1 => i8::try_from(v).is_ok(),
            2 => i16::try_from(v).is_ok(),
            4 => i32::try_from(v).is_ok(),
            8 => true,
            _ => false,
        },
        "invalid numeric field {key}"
    );
    dst.copy_from_slice(&b[..dst.len()]);
    Ok(())
}
fn float(file: &mut Blend<'_>, old: u64, key: &str, v: &Value) -> Result<()> {
    let x = v.as_f64().context("missing numeric value")? as f32;
    ensure!(x.is_finite(), "nonfinite device setting");
    let dst = field(file, old, key)?;
    ensure!(dst.len() == 4, "invalid device float");
    dst.copy_from_slice(&x.to_le_bytes());
    Ok(())
}
fn pointer(file: &mut Blend<'_>, old: u64, key: &str, value: u64) -> Result<()> {
    let dst = field(file, old, key)?;
    ensure!(dst.len() == 8, "invalid pointer field {key}");
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}
fn rename(file: &mut Blend<'_>, old: u64, name: &str) -> Result<()> {
    let dst = field(file, old, "id.name")?;
    ensure!(
        name.len() + 2 < dst.len() && !name.contains('\0'),
        "bad device name"
    );
    dst[2..].fill(0);
    dst[2..name.len() + 2].copy_from_slice(name.as_bytes());
    Ok(())
}

pub(crate) fn write(file: &mut Blend<'_>, studio: &Value) -> Result<()> {
    if studio.is_null() {
        return Ok(());
    }
    ensure!(
        file.header().endian == Endian::Little,
        "unsupported writer layout"
    );
    let scene = &studio["scene"];
    let id = file.ids("SC").next().context("missing scene")?.old();
    if let Some(view) = scene["view_settings"]["view_transform"].as_str() {
        let dst = field(file, id, "view_settings.view_transform")?;
        ensure!(
            view.len() < dst.len() && !view.contains('\0'),
            "invalid view transform"
        );
        dst.fill(0);
        dst[..view.len()].copy_from_slice(view.as_bytes());
    }
    for (r, src, dst) in [
        (scene, "frame_current", "r.cfra"),
        (scene, "frame_start", "r.sfra"),
        (scene, "frame_end", "r.efra"),
        (&scene["render"], "resolution_x", "r.xsch"),
        (&scene["render"], "resolution_y", "r.ysch"),
        (&scene["render"], "resolution_percentage", "r.size"),
        (&scene["render"], "fps", "r.frs_sec"),
    ] {
        if let Some(n) = r[src].as_i64() {
            set(file, id, dst, n)?;
        }
    }
    if !scene["render"]["fps_base"].is_null() {
        float(file, id, "r.frs_sec_base", &scene["render"]["fps_base"])?;
    }
    let mut object_addresses: HashMap<String, u64> = file
        .ids("OB")
        .map(|object| (object.id_name().to_owned(), object.old()))
        .collect();
    for (ty, kind) in [("CAMERA", "cameras"), ("LIGHT", "lights")] {
        let mut records = studio["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|r| r["type"] == ty && r["linked"] != false)
            .collect::<Vec<_>>();
        if ty == "CAMERA" {
            records.sort_by_key(|r| r["name"] != scene["camera"]);
        }
        let ids = file
            .objects()
            .filter(|o| o.kind == ty)
            .map(|o| (o.old, o.data))
            .collect::<Vec<_>>();
        ensure!(records.len() <= ids.len(), "missing exported devices");
        for (r, (ob, id)) in records.into_iter().zip(ids) {
            let name = r["data"].as_str().context("missing device name")?;
            let data = crate::studio::named(&studio[kind], name).context("missing device data")?;
            let object_name = r["name"].as_str().context("object name")?;
            rename(file, ob, object_name)?;
            rename(file, id, name)?;
            object_addresses.insert(object_name.to_owned(), ob);
            if ty == "CAMERA" {
                let dof = &data["dof"];
                set(file, id, "dof.flag", i64::from(dof["use_dof"] == true))?;
                for (src, key, default) in [
                    ("focus_distance", "dof.focus_distance", 10.0),
                    ("aperture_fstop", "dof.aperture_fstop", 2.8),
                    ("aperture_rotation", "dof.aperture_rotation", 0.0),
                    ("aperture_ratio", "dof.aperture_ratio", 1.0),
                ] {
                    let value = if dof[src].is_null() {
                        json!(default)
                    } else {
                        dof[src].clone()
                    };
                    float(file, id, key, &value)?;
                }
                let blades = if dof["aperture_blades"].is_null() {
                    0
                } else {
                    dof["aperture_blades"]
                        .as_f64()
                        .context("invalid aperture_blades")?
                        .round() as i64
                };
                set(file, id, "dof.aperture_blades", blades)?;
                let focus = dof["focus_object"]
                    .as_str()
                    .filter(|name| !name.is_empty())
                    .and_then(|name| object_addresses.get(name).copied())
                    .unwrap_or(0);
                pointer(file, id, "dof.focus_object", focus)?;
                for (src, key) in [
                    ("clip_start", "clipsta"),
                    ("clip_end", "clipend"),
                    ("sensor_width", "sensor_x"),
                    ("sensor_height", "sensor_y"),
                    ("shift_x", "shiftx"),
                    ("shift_y", "shifty"),
                    ("ortho_scale", "ortho_scale"),
                ] {
                    float(file, id, key, &data[src])?;
                }
                if data["type"] == "ORTHO" {
                    set(file, id, "type", 1)?;
                }
            } else if data["shape"] == "RECTANGLE" {
                set(file, id, "area_shape", 1)?;
                float(file, id, "area_sizey", &data["size_y"])?;
            }
        }
    }
    Ok(())
}
