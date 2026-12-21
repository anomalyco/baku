//! Writable RNA properties map to explicit SDNA fields. Never expose raw
//! pointers, length fields, internal flags or cache state as numeric setters.
use super::{Handle, Key, Kind, NativeEngine, Result, ShimError, unique_name};
use ba_blend::Value as Record;
use serde_json::{Value, json};

#[derive(Clone, Copy)]
enum Field {
    Number(&'static str, f64, f64),
    Int(&'static str, i64, i64),
    Vector(&'static str, usize),
    Color(&'static [&'static str]),
    Bit(&'static str, i64),
    Text(&'static str),
    Enum(&'static str, &'static [(&'static str, i64)]),
}
fn mapping(record: Record<'_>, name: &str) -> Option<Field> {
    use Field::*;
    const MAX: f64 = f32::MAX as f64;
    const RGB: &[&str] = &["r", "g", "b"];
    let flag = if record.field("visibility_flag").is_some() {
        "visibility_flag"
    } else {
        "restrictflag"
    };
    Some(match (record.ty(), name) {
        ("Scene", "frame_current") => Int("r.cfra", -1048574, 1048574),
        ("Scene", "frame_start") => Int("r.sfra", 0, 1048574),
        ("Scene", "frame_end") => Int("r.efra", 0, 1048574),
        ("Scene", "frame_step") => Int("r.frame_step", 1, 1048574),
        ("Scene", "frame_subframe") => Number("r.subframe", 0., 1.),
        ("Scene", "render.resolution_x") => Int("r.xsch", 4, 65536),
        ("Scene", "render.resolution_y") => Int("r.ysch", 4, 65536),
        ("Scene", "render.resolution_percentage") => Int("r.size", 1, 32767),
        ("Scene", "render.fps") => Int("r.frs_sec", 1, 32767),
        ("Scene", "render.fps_base") => Number("r.frs_sec_base", 1e-5, 1e6),
        ("Scene", "render.pixel_aspect_x") => Number("r.xasp", 1., 200.),
        ("Scene", "render.pixel_aspect_y") => Number("r.yasp", 1., 200.),
        ("Scene", "render.engine") => Text("r.engine"),
        ("Scene", "render.filepath") => Text("r.pic"),
        ("Scene", "eevee.taa_render_samples") => Int("eevee.taa_render_samples", 1, 16777216),
        ("Scene", "view_settings.exposure") => Number("view_settings.exposure", -32., 32.),
        ("Scene", "view_settings.gamma") => Number("view_settings.gamma", 0., 5.),
        ("Scene", "view_settings.view_transform") => Text("view_settings.view_transform"),
        ("Object", "location") => Vector("loc", 3),
        ("Object", "scale") => Vector("size", 3),
        ("Object", "rotation_euler") => Vector("rot", 3),
        ("Object", "rotation_quaternion") => Vector("quat", 4),
        ("Object", "delta_location") => Vector("dloc", 3),
        ("Object", "delta_rotation_euler") => Vector("drot", 3),
        ("Object", "delta_scale") => Vector("dscale", 3),
        ("Object", "rotation_mode") => Enum(
            "rotmode",
            &[
                ("AXIS_ANGLE", -1),
                ("QUATERNION", 0),
                ("XYZ", 1),
                ("XZY", 2),
                ("YXZ", 3),
                ("YZX", 4),
                ("ZXY", 5),
                ("ZYX", 6),
            ],
        ),
        ("Object", "matrix_parent_inverse") => Vector("parentinv", 16),
        ("Object", "color") => Vector("col", 4),
        ("Object", "hide_viewport") => Bit(flag, 1),
        ("Object", "hide_select") => Bit(flag, 2),
        ("Object", "hide_render") => Bit(flag, 4),
        ("Object", "empty_display_size") => Number("empty_drawsize", 0.0001, 1000.),
        ("Camera", "lens") => Number("lens", 1., MAX),
        ("Camera", "clip_start") => Number("clipsta", 1e-6, MAX),
        ("Camera", "clip_end") => Number("clipend", 1e-6, MAX),
        ("Camera", "ortho_scale") => Number("ortho_scale", 1e-6, MAX),
        ("Camera", "sensor_width") => Number("sensor_x", 1., MAX),
        ("Camera", "sensor_height") => Number("sensor_y", 1., MAX),
        ("Camera", "shift_x") => Number("shiftx", -MAX, MAX),
        ("Camera", "shift_y") => Number("shifty", -MAX, MAX),
        ("Camera", "type") => Enum("type", &[("PERSP", 0), ("ORTHO", 1), ("PANO", 2)]),
        ("Camera", "sensor_fit") => Enum(
            "sensor_fit",
            &[("AUTO", 0), ("HORIZONTAL", 1), ("VERTICAL", 2)],
        ),
        ("Lamp", "type") => Enum(
            "type",
            &[("POINT", 0), ("SUN", 1), ("SPOT", 2), ("AREA", 4)],
        ),
        ("Lamp", "energy") => Number(
            if record.field("energy_new").is_some() {
                "energy_new"
            } else {
                "energy"
            },
            -MAX,
            MAX,
        ),
        ("Lamp", "color") => Color(RGB),
        ("Lamp", "size") => Number("area_size", 0., MAX),
        ("Lamp", "size_y") => Number("area_sizey", 0., MAX),
        ("Lamp", "angle") => Number("sun_angle", 0., std::f64::consts::PI),
        ("Lamp", "shadow_soft_size") => Number("radius", 0., MAX),
        ("Lamp", "spot_blend") => Number("spotblend", 0., 1.),
        ("Lamp", "spot_size") => Number("spotsize", 0., std::f64::consts::PI),
        ("World", "color") => Color(&["horr", "horg", "horb"]),
        ("Material", "diffuse_color") => Color(&["r", "g", "b", "a"]),
        ("Material", "roughness") => Number("roughness", 0., 1.),
        ("Material", "metallic") => Number("metallic", 0., 1.),
        ("Material", "alpha") => Number("alpha", 0., 1.),
        ("Collection", "hide_viewport") => Bit("flag", 1),
        ("Collection", "hide_render") => Bit("flag", 8),
        ("Collection", "instance_offset") => Vector("instance_offset", 3),
        ("Text", "use_module") => Bit("flags", 16),
        ("Image", "colorspace_settings.name") => Text("colorspace_settings.name"),
        ("bNode", "label") => Text("label"),
        ("bNode", "location") => Vector("location", 2),
        ("bNode", "width") => Number("width", 0., MAX),
        ("bNode", "mute") => Bit("flag", 1 << 9),
        ("bConstraint", "influence") => Number("enforce", 0., 1.),
        ("bConstraint", "mute") => Bit("flag", 1 << 10),
        ("FCurve", "mute") => Bit("flag", 1 << 4),
        ("FCurve", "array_index") => Int("array_index", 0, i32::MAX as i64),
        ("Bone", "head") => Vector("head", 3),
        ("Bone", "tail") => Vector("tail", 3),
        ("Bone", "roll") => Number("roll", -MAX, MAX),
        (ty, "show_render") if ty.ends_with("ModifierData") => Bit(
            if ty == "ModifierData" {
                "mode"
            } else {
                "modifier.mode"
            },
            2,
        ),
        (ty, "show_viewport") if ty.ends_with("ModifierData") => Bit(
            if ty == "ModifierData" {
                "mode"
            } else {
                "modifier.mode"
            },
            1,
        ),
        ("SubsurfModifierData", "levels") => Int("levels", 0, 11),
        ("SubsurfModifierData", "render_levels") => Int("renderLevels", 0, 11),
        ("SolidifyModifierData", "thickness") => Number("offset", -MAX, MAX),
        ("ArrayModifierData", "count") => Int("count", 1, 100000),
        _ => return None,
    })
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ShimError::value("expected a finite number"))
}
fn vector(value: &Value, n: usize) -> Result<Vec<f32>> {
    let values = value
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or_else(|| ShimError::value(format!("expected {n} components")))?;
    values
        .iter()
        .map(|v| {
            let f = number(v)? as f32;
            if !f.is_finite() {
                return Err(ShimError::range("component outside f32 range"));
            }
            Ok(f)
        })
        .collect()
}
fn socket_default(v: Record<'_>) -> Result<Value> {
    let data = v
        .follow("default_value")
        .ok_or_else(|| ShimError::missing("socket default value"))?;
    Ok(match data.ty() {
        "bNodeSocketValueFloat" => json!(data.float("value")),
        "bNodeSocketValueInt" => json!(data.int("value")),
        "bNodeSocketValueBoolean" => json!(data.int("value") != 0),
        "bNodeSocketValueVector" => json!(data.floats::<3>("value")),
        "bNodeSocketValueRGBA" => json!(data.floats::<4>("value")),
        "bNodeSocketValueString" => json!(data.string("value")),
        _ => return Err(ShimError::unsupported("unsupported socket value")),
    })
}
fn name_path(v: Record<'_>) -> &'static str {
    if v.field("id.name").is_some() {
        "id.name"
    } else if v.field("modifier.name").is_some() {
        "modifier.name"
    } else {
        "name"
    }
}
impl NativeEngine {
    pub fn check_driven(&self, h: Handle, path: &str) -> Result<()> {
        self.value(h)?;
        let owner = self.value(self.handle(Key::id(h.owner()))?)?;
        if let Some(adt) = owner.follow("adt") {
            for curve in adt.list("drivers") {
                if curve.int("flag") & ((1 << 4) | (1 << 10)) == 0
                    && curve.string("rna_path") == path
                {
                    return Err(ShimError::driven(format!(
                        "{path} is controlled by a driver"
                    )));
                }
            }
        }
        Ok(())
    }
    pub fn get_json(&self, h: Handle, path: &str) -> Result<Value> {
        use Field::*;
        let v = self.value(h)?;
        let kind = Kind::from_type(v.ty());
        match (kind, path) {
            (Kind::Socket, "default_value") => return socket_default(v),
            (Kind::Socket, "is_linked") => return Ok(json!(v.int("flag") & 4 != 0)),
            (_, "name") if v.field("id.name").is_some() => return Ok(json!(v.id_name())),
            (_, "name") => return Ok(json!(v.string(name_path(v)))),
            (_, "users") => return Ok(json!(v.int("id.us"))),
            (_, "use_fake_user") => return Ok(json!(v.int("id.flag") & 512 != 0)),
            (Kind::Object, "type") => {
                return Ok(json!(
                    ba_blend::scene::ObjectType::from_raw(v.int("type") as i16).as_str()
                ));
            }
            (Kind::Object, "matrix_world") => {
                if let Some(id) = self.doc.evaluated().object_id(v.id_name())
                    && let Some(ob) = self.snapshot().entity(id)
                {
                    let a = ob.transform;
                    return Ok(json!([
                        a[0], a[4], a[8], 0., a[1], a[5], a[9], 0., a[2], a[6], a[10], 0., a[3],
                        a[7], a[11], 1.
                    ]));
                }
                return Ok(json!(
                    self.document()
                        .object_world(h.old())
                        .ok_or_else(|| ShimError::missing("object world"))?
                        .as_flattened()
                ));
            }
            (Kind::Image, "filepath") => return Ok(json!(self.image_filepath(h)?)),
            (Kind::Text, "filepath") => return Ok(json!(self.text_filepath(h)?)),
            (Kind::Material | Kind::World, "use_nodes") => {
                return Ok(json!(v.ptr("nodetree") != 0));
            }
            _ => {}
        }
        if path.starts_with("[\"") && path.ends_with("\"]") {
            return self.idprop_get(h, &serde_json::from_str::<[String; 1]>(path)?[0]);
        }
        let field =
            mapping(v, path).ok_or_else(|| ShimError::missing(format!("{}.{}", v.ty(), path)))?;
        Ok(match field {
            Number(k, ..) => json!(v.float(k)),
            Int(k, ..) => json!(v.int(k)),
            Bit(k, mask) => json!(v.int(k) & mask != 0),
            Text(k) => json!(v.string(k)),
            Vector(k, n) => json!(
                (0..n)
                    .map(|i| v
                        .field(k)
                        .and_then(|f| f.at(i))
                        .map(|f| f.float(""))
                        .ok_or_else(|| ShimError::missing(k)))
                    .collect::<Result<Vec<_>>>()?
            ),
            Color(keys) => json!(keys.iter().map(|k| v.float(k)).collect::<Vec<_>>()),
            Enum(k, items) => json!(
                items
                    .iter()
                    .find(|(_, id)| *id == v.int(k))
                    .ok_or_else(|| ShimError::value("invalid enum"))?
                    .0
            ),
        })
    }
    pub fn set_json(&mut self, h: Handle, path: &str, value: Value) -> Result<()> {
        use Field::*;
        self.writable(h)?;
        self.check_driven(h, path)?;
        let v = self.value(h)?;
        let kind = Kind::from_type(v.ty());
        let key = h.key;
        let string = || {
            value
                .as_str()
                .ok_or_else(|| ShimError::value("expected string"))
        };
        let boolean = || {
            value
                .as_bool()
                .ok_or_else(|| ShimError::value("expected boolean"))
        };
        if path.starts_with("[\"") && path.ends_with("\"]") {
            return self.idprop_set(h, &serde_json::from_str::<[String; 1]>(path)?[0], value);
        }
        match (kind, path) {
            (Kind::Socket, "default_value") => {
                let data = v
                    .follow("default_value")
                    .ok_or_else(|| ShimError::missing("socket default value"))?;
                return match data.ty() {
                    "bNodeSocketValueFloat" => self.set_socket_float(h, number(&value)? as f32),
                    "bNodeSocketValueInt" => self.set_socket_int(
                        h,
                        value
                            .as_i64()
                            .and_then(|i| i32::try_from(i).ok())
                            .ok_or_else(|| ShimError::range("invalid integer"))?,
                    ),
                    "bNodeSocketValueBoolean" => self.set_socket_bool(h, boolean()?),
                    "bNodeSocketValueVector" => {
                        self.set_socket_vector(h, vector(&value, 3)?.try_into().unwrap())
                    }
                    "bNodeSocketValueRGBA" => {
                        self.set_socket_color(h, vector(&value, 4)?.try_into().unwrap())
                    }
                    "bNodeSocketValueString" => self.set_socket_string(h, string()?),
                    _ => Err(ShimError::unsupported("unsupported socket value")),
                };
            }
            (_, "name") => {
                let name = string()?;
                if name.is_empty() {
                    return Err(ShimError::value("empty name"));
                }
                let k = name_path(v);
                let new = if k == "id.name" {
                    if name == v.id_name() {
                        return Ok(());
                    }
                    format!(
                        "{}{}",
                        kind.code(),
                        unique_name(self.document(), kind, name)?
                    )
                } else if v.field(k).is_some()
                    && v.ptr(k) == 0
                    && matches!(
                        kind,
                        Kind::Node | Kind::Bone | Kind::Modifier | Kind::Constraint | Kind::Socket
                    )
                {
                    name.to_owned()
                } else {
                    return Err(ShimError::read_only(path));
                };
                return self.edit(|e| e.string(key, k, &new));
            }
            (Kind::Image, "filepath") => return self.set_image_filepath(h, string()?),
            (Kind::Text, "filepath") => return self.set_text_filepath(h, string()?),
            (Kind::Material, "use_nodes") if boolean()? => return self.enable_nodes(h),
            (Kind::Scene, "frame_current") if h == self.active_scene()? => {
                return self.frame_set(
                    value
                        .as_i64()
                        .and_then(|f| i32::try_from(f).ok())
                        .ok_or_else(|| ShimError::value("invalid frame"))?,
                );
            }
            _ => {}
        }
        let spec = if path == "use_fake_user" && v.field("id.flag").is_some() {
            Bit("id.flag", 512)
        } else {
            mapping(v, path).ok_or_else(|| ShimError::read_only(path))?
        };
        self.edit(|e| match spec {
            Number(k, min, max) => {
                let n = number(&value)?;
                if !(min..=max).contains(&n) {
                    return Err(ShimError::range(path));
                }
                e.floats(key, k, &[n as f32])
            }
            Int(k, min, max) => {
                let n = value
                    .as_i64()
                    .ok_or_else(|| ShimError::value("expected integer"))?;
                if !(min..=max).contains(&n) {
                    return Err(ShimError::range(path));
                }
                e.int(key, k, n)
            }
            Vector(k, n) => e.floats(key, k, &vector(&value, n)?),
            Color(keys) => {
                for (&k, n) in keys.iter().zip(vector(&value, keys.len())?) {
                    if n < 0. || (k == "a" && n > 1.) {
                        return Err(ShimError::range(path));
                    }
                    e.floats(key, k, &[n])?;
                }
                Ok(())
            }
            Bit(k, mask) => {
                let old = e.value(key)?.int(k);
                e.int(key, k, if boolean()? { old | mask } else { old & !mask })
            }
            Text(k) => {
                let text = string()?;
                if k == "r.engine"
                    && !matches!(text, "BLENDER_EEVEE" | "CYCLES" | "BLENDER_WORKBENCH")
                {
                    return Err(ShimError::value(path));
                }
                e.string(key, k, text)
            }
            Enum(k, items) => {
                let s = string()?;
                e.int(
                    key,
                    k,
                    items
                        .iter()
                        .find(|(label, _)| *label == s)
                        .ok_or_else(|| ShimError::value(path))?
                        .1,
                )
            }
        })?;
        self.note_animated_write(h, path, -1);
        Ok(())
    }
    pub fn set_f64(&mut self, h: Handle, key: &str, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(ShimError::value("non-finite number"));
        }
        self.set_json(h, key, json!(value))
    }
    pub fn set_i32(&mut self, h: Handle, key: &str, value: i32) -> Result<()> {
        self.set_json(h, key, json!(value))
    }
    pub fn set_bool(&mut self, h: Handle, key: &str, value: bool) -> Result<()> {
        self.set_json(h, key, json!(value))
    }
    pub fn set_str(&mut self, h: Handle, key: &str, value: &str) -> Result<()> {
        self.set_json(h, key, json!(value))
    }
    pub fn set_vec(&mut self, h: Handle, key: &str, value: &[f32]) -> Result<()> {
        if !value.iter().all(|f| f.is_finite()) {
            return Err(ShimError::value("non-finite vector"));
        }
        self.set_json(h, key, json!(value))
    }
}
