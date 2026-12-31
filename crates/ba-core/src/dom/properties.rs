//! Writable RNA properties map to explicit SDNA fields. Never expose raw
//! pointers, length fields, internal flags or cache state as numeric setters.
use super::{Handle, Key, Kind, NativeEngine, Result, ShimError};
use ba_data_abi::blend::{Blend, Value as Record};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde_json::{Value, json};

const MAX_CHILD_NAME: usize = 63;

const IDP_STRING: i64 = 0;
const IDP_INT: i64 = 1;
const IDP_FLOAT: i64 = 2;
const IDP_GROUP: i64 = 6;
const IDP_DOUBLE: i64 = 8;
const IDP_BOOLEAN: i64 = 10;
/// The subtype of a UTF-8 string property.
const IDP_STRING_UTF8: i64 = 0;

/// The group `name` among the system properties of an ID: where Blender 5 and the renderer
/// read an add-on's settings before they look at the ID's custom properties.
fn system_group<'a>(id: Record<'a>, name: &str) -> Option<Record<'a>> {
    id.follow("id.system_properties")
        .filter(|root| root.ty() == "IDProperty" && root.int("type") == IDP_GROUP)?
        .list("data.group")
        .find(|p| p.ty() == "IDProperty" && p.int("type") == IDP_GROUP && p.string("name") == name)
}

fn group_member<'a>(group: Record<'a>, name: &str) -> Option<Record<'a>> {
    group
        .list("data.group")
        .find(|p| p.ty() == "IDProperty" && p.string("name") == name)
}

/// A number, boolean or string member of a property group as JSON. A double spans the two
/// value words.
fn member_json(item: Record<'_>) -> Option<Value> {
    match item.int("type") {
        IDP_INT | IDP_BOOLEAN => Some(json!(item.int("data.val"))),
        IDP_FLOAT => {
            let value = f64::from(item.float("data.val"));
            value.is_finite().then(|| json!(value))
        }
        IDP_DOUBLE => {
            let low = item.field("data.val")?.bytes();
            let high = item.field("data.val2")?.bytes();
            let bytes: [u8; 8] = [low, high].concat().try_into().ok()?;
            let value = f64::from_bits(item.header().endian.u64(bytes));
            value.is_finite().then(|| json!(value))
        }
        IDP_STRING => {
            let bytes = item.data("data.pointer")?;
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            std::str::from_utf8(&bytes[..end])
                .ok()
                .map(|text| json!(text))
        }
        _ => None,
    }
}

/// What a property group member is set to.
enum Stored<'a> {
    Int(i32),
    Bool(bool),
    Float(f32),
    Double(f64),
    Text(&'a str),
}

impl Stored<'_> {
    fn ty(&self) -> i64 {
        match self {
            Self::Int(_) => IDP_INT,
            Self::Bool(_) => IDP_BOOLEAN,
            Self::Float(_) => IDP_FLOAT,
            Self::Double(_) => IDP_DOUBLE,
            Self::Text(_) => IDP_STRING,
        }
    }
}

/// `value` as a member of type `existing` holds it, when that type can: a boolean stays a
/// boolean and a float a float. Otherwise, and for a new member, the type the value has.
fn stored<'a>(value: &'a Value, existing: Option<i64>, what: &str) -> Result<Stored<'a>> {
    let whole = value
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .or_else(|| value.as_bool().map(i32::from));
    Ok(match (existing, value) {
        (Some(IDP_BOOLEAN), _) if matches!(whole, Some(0 | 1)) => Stored::Bool(whole == Some(1)),
        (Some(IDP_INT), _) if whole.is_some() => Stored::Int(whole.unwrap_or_default()),
        (Some(IDP_FLOAT), Value::Number(n))
            if n.as_f64().is_some_and(|f| (f as f32).is_finite()) =>
        {
            Stored::Float(n.as_f64().unwrap_or_default() as f32)
        }
        (Some(IDP_DOUBLE), Value::Number(n)) if n.as_f64().is_some_and(f64::is_finite) => {
            Stored::Double(n.as_f64().unwrap_or_default())
        }
        (_, Value::Bool(flag)) => Stored::Bool(*flag),
        (_, Value::Number(n)) => match value.as_i64().and_then(|n| i32::try_from(n).ok()) {
            Some(n) => Stored::Int(n),
            None => Stored::Double(
                n.as_f64()
                    .filter(|f| f.is_finite())
                    .ok_or_else(|| ShimError::value(format!("{what} expects a finite number")))?,
            ),
        },
        (_, Value::String(text)) if !text.contains('\0') => Stored::Text(text),
        _ => {
            return Err(ShimError::value(format!(
                "{what} expects a number, a boolean or a string"
            )));
        }
    })
}
fn escape_rna_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch == '"' || ch == '\\' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn join_rna_path(prefix: &str, path: &str) -> String {
    if path.starts_with('[') {
        format!("{prefix}{path}")
    } else {
        format!("{prefix}.{path}")
    }
}

fn curve_rna_path(curve: Record<'_>) -> String {
    if let Some(bytes) = curve.data("rna_path") {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        return String::from_utf8_lossy(&bytes[..end]).into_owned();
    }
    curve.string("rna_path").to_owned()
}

fn unique_child_name(base: &str, existing: &[String]) -> String {
    if !existing.iter().any(|name| name == base) {
        return base.to_owned();
    }
    let stem = base
        .rsplit_once('.')
        .filter(|(_, s)| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
        .map_or(base, |(s, _)| s);
    let mut index = 1usize;
    loop {
        let suffix = format!(".{index:03}");
        let mut end = stem.len().min(MAX_CHILD_NAME.saturating_sub(suffix.len()));
        while end > 0 && !stem.is_char_boundary(end) {
            end -= 1;
        }
        let candidate = format!("{}{suffix}", &stem[..end]);
        if !existing.iter().any(|name| name == &candidate) {
            return candidate;
        }
        index += 1;
    }
}

fn unique_name_for_code(
    file: &Blend<'_>,
    code: &str,
    name: &str,
    exclude_old: u64,
    lib_old: u64,
) -> Result<String> {
    if name.contains('\0') || code.is_empty() {
        return Err(ShimError::value("expected a named ID"));
    }
    let base = if name.is_empty() {
        super::types::default_id_name(code)
    } else {
        name
    };
    let used: std::collections::HashSet<_> = file
        .ids(code)
        .filter(|v| {
            if v.old() == exclude_old {
                return false;
            }
            let vlib = if v.ty() == "ID" {
                v.ptr("lib")
            } else {
                v.ptr("id.lib")
            };
            vlib == lib_old
        })
        .map(|v| v.id_name())
        .collect();
    let max = file
        .dna()
        .find("ID")
        .and_then(|i| file.dna().field(i, "name"))
        .map_or(63, |f| f.size.saturating_sub(3));
    let truncated = &base[..base.floor_char_boundary(max.min(base.len()))];
    if !used.contains(truncated) {
        return Ok(truncated.into());
    }
    let stem = truncated
        .rsplit_once('.')
        .filter(|(_, s)| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
        .map_or(truncated, |(s, _)| s);
    for i in 1..=used.len() + 1 {
        let suffix = format!(".{i:03}");
        let end = stem.floor_char_boundary(max.saturating_sub(suffix.len()).min(stem.len()));
        let candidate = format!("{}{suffix}", &stem[..end]);
        if !used.contains(candidate.as_str()) {
            return Ok(candidate);
        }
    }
    Err(ShimError::range("no free datablock name"))
}

#[derive(Clone, Copy)]
enum Field {
    Number(&'static str, f64, f64),
    Int(&'static str, i64, i64),
    IntVector(&'static [&'static str]),
    Vector(&'static str, usize),
    BoolBits(&'static str, &'static [i64]),
    InvBit(&'static str, i64),
    FlagSet(&'static str, &'static [(&'static str, i64)]),
    NodeLocation,
    Color(&'static [&'static str]),
    Bit(&'static str, i64),
    Text(&'static str),
    Enum(&'static str, &'static [(&'static str, i64)]),
    MaskedEnum(&'static str, i64, &'static [(&'static str, i64)]),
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
        ("Scene", "render.film_transparent") => Bit("r.alphamode", 1),
        ("Scene", "render.use_border") => Bit("r.mode", 1 << 9),
        ("Scene", "render.use_crop_to_border") => Bit("r.mode", 1 << 11),
        ("Scene", "render.use_motion_blur") => Bit("r.mode", 1 << 14),
        ("Scene", "render.use_simplify") => Bit("r.mode", 1 << 24),
        ("Scene", "render.simplify_subdivision") => Int("r.simplify_subsurf", 0, 32767),
        ("Scene", "render.simplify_subdivision_render") => Int("r.simplify_subsurf_render", 0, 32767),
        ("Scene", "render.use_persistent_data") => Bit("r.mode", 1 << 26),
        ("Scene", "render.use_sequencer") => Bit("r.scemode", 1 << 0),
        ("Scene", "render.use_file_extension") => Bit("r.scemode", 1 << 4),
        ("Scene", "render.use_compositing") => Bit("r.scemode", 1 << 6),
        ("Scene", "render.use_multiview") => Bit("r.scemode", 1 << 21),
        ("Scene", "render.use_stamp") => Bit("r.stamp", 1 << 6),
        ("Scene", "render.border_min_x") => Number("r.border.xmin", 0.0, 1.0),
        ("Scene", "render.border_max_x") => Number("r.border.xmax", 0.0, 1.0),
        ("Scene", "render.border_min_y") => Number("r.border.ymin", 0.0, 1.0),
        ("Scene", "render.border_max_y") => Number("r.border.ymax", 0.0, 1.0),
        ("Scene", "render.frame_map_old") => Int("r.framapto", 1, 900),
        ("Scene", "render.frame_map_new") => Int("r.images", 1, 900),
        ("Scene", "render.image_settings.file_format") => Enum(
            "r.im_format.imtype",
            &[
                ("TARGA", 0),
                ("IRIS", 1),
                ("JPEG", 4),
                ("TARGA_RAW", 14),
                ("PNG", 17),
                ("BMP", 20),
                ("HDR", 21),
                ("TIFF", 22),
                ("OPEN_EXR", 23),
                ("FFMPEG", 24),
                ("CINEON", 26),
                ("DPX", 27),
                ("OPEN_EXR_MULTILAYER", 28),
                ("JPEG2000", 30),
                ("WEBP", 35),
            ],
        ),
        ("Scene", "render.image_settings.color_mode") => Enum(
            "r.im_format.planes",
            &[("BW", 8), ("RGB", 24), ("RGBA", 32)],
        ),
        ("Scene", "render.image_settings.color_depth") => Enum(
            "r.im_format.depth",
            &[
                ("8", 1 << 1),
                ("10", 1 << 2),
                ("12", 1 << 3),
                ("16", 1 << 4),
                ("32", 1 << 6),
            ],
        ),
        ("Scene", "render.image_settings.quality") => Int("r.im_format.quality", 0, 100),
        ("Scene", "render.image_settings.compression") => Int("r.im_format.compress", 0, 100),
        ("Scene", "render.image_settings.exr_codec") => Enum(
            "r.im_format.exr_codec",
            &[
                ("NONE", 0),
                ("PXR24", 1),
                ("ZIP", 2),
                ("PIZ", 3),
                ("RLE", 4),
                ("ZIPS", 5),
                ("B44", 6),
                ("B44A", 7),
                ("DWAA", 8),
                ("DWAB", 9),
                ("HTJ2K", 10),
            ],
        ),
        ("Scene", "render.bake.margin") => Int("r.bake.margin", 0, 32767),
        ("Scene", "render.bake.margin_type") => Enum(
            "r.bake.margin_type",
            &[("ADJACENT_FACES", 0), ("EXTEND", 1)],
        ),
        ("Scene", "render.bake.width") => Int("r.bake.width", 4, 10000),
        ("Scene", "render.bake.height") => Int("r.bake.height", 4, 10000),
        ("Scene", "render.bake.filepath") => Text("r.bake.filepath"),
        ("Scene", "render.bake.type") => Enum(
            "r.bake.type",
            &[
                ("NORMALS", 0),
                ("DISPLACEMENT", 1),
                ("VECTOR_DISPLACEMENT", 3),
            ],
        ),
        ("Scene", "render.bake.target") => Enum(
            "r.bake.target",
            &[("IMAGE_TEXTURES", 0), ("VERTEX_COLORS", 1)],
        ),
        ("Scene", "render.bake.save_mode") => Enum(
            "r.bake.save_mode",
            &[("INTERNAL", 0), ("EXTERNAL", 1)],
        ),
        ("Scene", "render.bake.view_from") => Enum(
            "r.bake.view_from",
            &[("ABOVE_SURFACE", 0), ("ACTIVE_CAMERA", 1)],
        ),
        ("Scene", "render.bake.normal_space") => Enum(
            "r.bake.normal_space",
            &[("OBJECT", 2), ("TANGENT", 3)],
        ),
        ("Scene", "render.bake.displacement_space") => Enum(
            "r.bake.displacement_space",
            &[("OBJECT", 2), ("TANGENT", 3)],
        ),
        ("Scene", "render.bake.cage_extrusion") => Number("r.bake.cage_extrusion", 0.0, MAX),
        ("Scene", "render.bake.max_ray_distance") => Number("r.bake.max_ray_distance", 0.0, MAX),
        ("Scene", "render.bake.use_clear") => Bit("r.bake.flag", 1 << 0),
        ("Scene", "render.bake.use_selected_to_active") => Bit("r.bake.flag", 1 << 2),
        ("Scene", "render.bake.use_multires") => Bit("r.bake.flag", 1 << 4),
        ("Scene", "render.bake.use_lores_mesh") => Bit("r.bake.flag", 1 << 5),
        ("Scene", "render.bake.use_cage") => Bit("r.bake.flag", 1 << 8),
        ("Scene", "render.bake.use_split_materials") => Bit("r.bake.flag", 1 << 9),
        ("Scene", "render.bake.use_automatic_name") => Bit("r.bake.flag", 1 << 10),
        ("Scene", "render.bake.use_pass_emit") => Bit("r.bake.pass_filter", 1 << 1),
        ("Scene", "render.bake.use_pass_diffuse") => Bit("r.bake.pass_filter", 1 << 2),
        ("Scene", "render.bake.use_pass_glossy") => Bit("r.bake.pass_filter", 1 << 3),
        ("Scene", "render.bake.use_pass_transmission") => Bit("r.bake.pass_filter", 1 << 4),
        ("Scene", "render.bake.use_pass_direct") => Bit("r.bake.pass_filter", 1 << 6),
        ("Scene", "render.bake.use_pass_indirect") => Bit("r.bake.pass_filter", 1 << 7),
        ("Scene", "render.bake.use_pass_color") => Bit("r.bake.pass_filter", 1 << 8),
        ("Scene", "render.bake.pass_filter") => FlagSet(
            "r.bake.pass_filter",
            &[
                ("EMIT", 1 << 1),
                ("DIFFUSE", 1 << 2),
                ("GLOSSY", 1 << 3),
                ("TRANSMISSION", 1 << 4),
                ("DIRECT", 1 << 6),
                ("INDIRECT", 1 << 7),
                ("COLOR", 1 << 8),
            ],
        ),
        ("Scene", "render.compositor_device") if record.field("r.compositor_device").is_some() => {
            Enum("r.compositor_device", &[("CPU", 0), ("GPU", 1)])
        }
        ("Scene", "render.dither_intensity") if record.field("r.dither_intensity").is_some() => {
            Number("r.dither_intensity", 0.0, f64::from(f32::MAX))
        }
        ("Scene", "eevee.taa_render_samples") => Int("eevee.taa_render_samples", 1, 16777216),
        ("Scene", "view_settings.exposure") => Number("view_settings.exposure", -32., 32.),
        ("Scene", "view_settings.gamma") => Number("view_settings.gamma", 0., 5.),
        ("Scene", "view_settings.view_transform") => Text("view_settings.view_transform"),
        ("Scene", "view_settings.look") => Text("view_settings.look"),
        ("Scene", "view_settings.use_curve_mapping") => Bit("view_settings.flag", 1 << 0),
        ("Scene", "view_settings.use_white_balance") => Bit("view_settings.flag", 1 << 2),
        ("Scene", "view_settings.white_balance_temperature") => {
            Number("view_settings.temperature", 1800., 100_000.)
        }
        ("Scene", "view_settings.white_balance_tint") => {
            Number("view_settings.tint", -500., 500.)
        }
        ("Scene", "display_settings.display_device") => Text("display_settings.display_device"),
        ("Scene", "unit_settings.scale_length") => Number("unit.scale_length", 1e-9, 1e9),
        ("Scene", "unit_settings.system") => Enum(
            "unit.system",
            &[("NONE", 0), ("METRIC", 1), ("IMPERIAL", 2)],
        ),
        ("Scene", "unit_settings.system_rotation") => {
            Enum("unit.system_rotation", &[("DEGREES", 0), ("RADIANS", 1)])
        }
        ("Scene", "unit_settings.use_separate") => Bit("unit.flag", 1),
        ("Scene", "unit_settings.length_unit") => Enum(
            "unit.length_unit",
            &[
                ("ADAPTIVE", -1),
                ("ADAPTIVE", 255),
                ("KILOMETERS", 0),
                ("METERS", 3),
                ("CENTIMETERS", 5),
                ("MILLIMETERS", 6),
                ("MICROMETERS", 7),
                ("MILES", 0),
                ("FEET", 4),
                ("INCHES", 5),
                ("THOU", 6),
                ("DEFAULT", 0),
            ],
        ),
        ("ToolSettings", "snap_elements" | "snap_elements_base") => FlagSet(
            "snap_mode",
            &[
                ("VERTEX", 1 << 0),
                ("EDGE", 1 << 1),
                ("FACE", 1 << 2),
                ("VOLUME", 1 << 3),
                ("EDGE_MIDPOINT", 1 << 4),
                ("EDGE_PERPENDICULAR", 1 << 5),
                ("FACE_NEAREST", 1 << 6),
                ("GRID", 1 << 7),
                ("INCREMENT", 1 << 8),
                ("FACE_PROJECT", 1 << 9),
                ("ORIGIN", 1 << 10),
                ("FACE_MIDPOINT", 1 << 11),
            ],
        ),
        ("ToolSettings", "snap_playhead_element")
            if record.field("snap_playhead_mode").is_some() =>
        {
            FlagSet(
                "snap_playhead_mode",
                &[
                    ("FRAME", 1 << 0),
                    ("SECOND", 1 << 1),
                    ("MARKER", 1 << 2),
                    ("KEY", 1 << 3),
                    ("Strip", 1 << 4),
                ],
            )
        }
        ("ToolSettings", "use_snap") => Bit("snap_flag", 1 << 0),
        ("ToolSettings", "use_snap_align_rotation") => Bit("snap_flag", 1 << 1),
        ("ToolSettings", "use_snap_peel_object") => Bit("snap_flag", 1 << 2),
        ("ToolSettings", "use_snap_self") => InvBit("snap_flag", 1 << 4),
        ("ToolSettings", "use_snap_grid_absolute") => Bit("snap_flag", 1 << 5),
        ("ToolSettings", "use_snap_backface_culling") => Bit("snap_flag", 1 << 6),
        ("ToolSettings", "snap_target") => Enum(
            "snap_target",
            &[("CLOSEST", 0), ("CENTER", 1), ("MEDIAN", 2), ("ACTIVE", 3)],
        ),
        ("ToolSettings", "double_threshold") if record.field("doublimit").is_some() => {
            Number("doublimit", 0.0, 1.0)
        }
        ("ToolSettings", "use_mesh_automerge") if record.field("automerge").is_some() => {
            Bit("automerge", 1)
        }
        ("ToolSettings", "proportional_size") if record.field("proportional_size").is_some() => {
            Number("proportional_size", 1e-5, 1e5)
        }
        ("ToolSettings", "transform_pivot_point")
            if record.field("transform_pivot_point").is_some() =>
        {
            Enum(
                "transform_pivot_point",
                &[
                    ("BOUNDING_BOX_CENTER", 0),
                    ("CURSOR", 1),
                    ("INDIVIDUAL_ORIGINS", 2),
                    ("MEDIAN_POINT", 3),
                    ("ACTIVE_ELEMENT", 4),
                ],
            )
        }
        ("Object", "location") => Vector("loc", 3),
        ("Object", "scale") => Vector(
            if record.field("scale").is_some() {
                "scale"
            } else {
                "size"
            },
            3,
        ),
        ("Object", "rotation_euler") => Vector("rot", 3),
        ("Object", "rotation_quaternion") => Vector("quat", 4),
        ("Object", "delta_location") => Vector("dloc", 3),
        ("Object", "delta_rotation_euler") => Vector("drot", 3),
        ("Object", "delta_rotation_quaternion") => Vector("dquat", 4),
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
        ("Object", "visible_camera") => InvBit(flag, 1 << 3),
        ("Object", "visible_diffuse") => InvBit(flag, 1 << 4),
        ("Object", "visible_glossy") => InvBit(flag, 1 << 5),
        ("Object", "visible_transmission") => InvBit(flag, 1 << 6),
        ("Object", "visible_volume_scatter") => InvBit(flag, 1 << 7),
        ("Object", "visible_shadow") => InvBit(flag, 1 << 8),
        ("Object", "is_holdout") => Bit(flag, 1 << 9),
        ("Object", "is_shadow_catcher") => Bit(flag, 1 << 10),
        ("Object", "parent_type") => MaskedEnum(
            "partype",
            15,
            &[
                ("OBJECT", 0),
                ("ARMATURE", 4),
                ("LATTICE", 4),
                ("VERTEX", 5),
                ("VERTEX_3", 6),
                ("BONE", 7),
            ],
        ),
        ("Object", "parent_bone") => Text("parsubstr"),
        ("Object", "parent_vertices") => IntVector(&["par1", "par2", "par3"]),
        ("Object", "show_only_shape_key") if record.field("shapeflag").is_some() => {
            Bit("shapeflag", 1)
        }
        ("Object", "use_shape_key_edit_mode") if record.field("shapeflag").is_some() => {
            Bit("shapeflag", 2)
        }
        ("Object", "pass_index") if record.field("index").is_some() => Int("index", 0, 32767),
        ("Object", "display_type") => Enum(
            "dt",
            &[
                ("BOUNDS", 1),
                ("WIRE", 2),
                ("SOLID", 3),
                ("TEXTURED", 5),
                ("TEXTURED", 0),
                ("SOLID", 4),
                ("TEXTURED", 6),
            ],
        ),
        ("Object", "empty_display_size") => Number("empty_drawsize", 0.0001, 1000.),
        ("Object", "empty_display_type") => Enum(
            "empty_drawtype",
            &[
                ("PLAIN_AXES", 1),
                ("ARROWS", 2),
                ("SINGLE_ARROW", 3),
                ("CIRCLE", 4),
                ("CUBE", 5),
                ("CONE", 6),
                ("SPHERE", 7),
                ("IMAGE", 8),
            ],
        ),
        ("Object", "empty_image_offset") if record.field("ima_ofs").is_some() => {
            Vector("ima_ofs", 2)
        }
        ("Camera", "lens") => Number("lens", 1., MAX),
        ("Camera", "clip_start") => Number("clipsta", 1e-6, MAX),
        ("Camera", "clip_end") => Number("clipend", 1e-6, MAX),
        ("Camera", "ortho_scale") => Number("ortho_scale", 1e-6, MAX),
        ("Camera", "sensor_width") => Number("sensor_x", 1., MAX),
        ("Camera", "sensor_height") => Number("sensor_y", 1., MAX),
        ("Camera", "shift_x") => Number("shiftx", -MAX, MAX),
        ("Camera", "shift_y") => Number("shifty", -MAX, MAX),
        ("Camera", "type") => Enum(
            "type",
            &[("PERSP", 0), ("ORTHO", 1), ("PANO", 2), ("CUSTOM", 3)],
        ),
        ("Camera", "panorama_type") => Enum(
            "panorama_type",
            &[
                ("EQUIRECTANGULAR", 0),
                ("FISHEYE_EQUIDISTANT", 1),
                ("FISHEYE_EQUISOLID", 2),
                ("MIRRORBALL", 3),
                ("FISHEYE_LENS_POLYNOMIAL", 4),
                ("EQUIANGULAR_CUBEMAP_FACE", 5),
                ("CENTRAL_CYLINDRICAL", 6),
            ],
        ),
        ("Camera", "sensor_fit") => Enum(
            "sensor_fit",
            &[("AUTO", 0), ("HORIZONTAL", 1), ("VERTICAL", 2)],
        ),
        ("Camera", "dof.use_dof") => Bit("dof.flag", 1),
        ("Camera", "dof.focus_distance") => Number("dof.focus_distance", 0., MAX),
        ("Camera", "dof.aperture_fstop") => Number("dof.aperture_fstop", 0., MAX),
        ("Camera", "dof.aperture_blades") => Int("dof.aperture_blades", 0, 16),
        ("Camera", "dof.aperture_rotation") => Number(
            "dof.aperture_rotation",
            -std::f64::consts::PI,
            std::f64::consts::PI,
        ),
        ("Camera", "dof.aperture_ratio") => Number("dof.aperture_ratio", 0.01, MAX),
        ("Lamp" | "Light", "type") => Enum(
            "type",
            &[("POINT", 0), ("SUN", 1), ("SPOT", 2), ("AREA", 4)],
        ),
        ("Lamp" | "Light", "energy") => Number(
            if record.field("energy_new").is_some() {
                "energy_new"
            } else {
                "energy"
            },
            -MAX,
            MAX,
        ),
        ("Lamp" | "Light", "color") => Color(RGB),
        ("Lamp" | "Light", "size") => Number("area_size", 0., MAX),
        ("Lamp" | "Light", "size_y") => Number("area_sizey", 0., MAX),
        ("Lamp" | "Light", "angle") => Number("sun_angle", 0., std::f64::consts::PI),
        ("Lamp" | "Light", "shadow_soft_size") => Number("radius", 0., MAX),
        ("Lamp" | "Light", "spot_blend") => Number("spotblend", 0., 1.),
        ("Lamp" | "Light", "spot_size") => Number("spotsize", 0., std::f64::consts::PI),
        ("Lamp" | "Light", "use_shadow") => Bit("mode", 1),
        ("Lamp" | "Light", "spread") => Number("area_spread", 0., std::f64::consts::PI),
        ("Lamp" | "Light", "temperature") => Number("temperature", 0., MAX),
        ("Lamp" | "Light", "shape") => Enum(
            "area_shape",
            &[("SQUARE", 0), ("RECTANGLE", 1), ("DISK", 4), ("ELLIPSE", 5)],
        ),
        ("Lamp" | "Light", "use_soft_falloff") => Bit("mode", 1 << 21),
        ("Lamp" | "Light", "use_temperature") => Bit("mode", 1 << 24),
        ("Lamp" | "Light", "normalize") => InvBit("mode", 1 << 25),
        ("Lamp" | "Light", "diffuse_factor") => Number("diff_fac", 0., MAX),
        ("Lamp" | "Light", "specular_factor") => Number("spec_fac", 0., MAX),
        ("Lamp" | "Light", "transmission_factor") => Number("transmission_fac", 0., MAX),
        ("Lamp" | "Light", "volume_factor") => Number("volume_fac", 0., MAX),
        ("Lamp" | "Light", "exposure") => Number("exposure", -MAX, MAX),
        ("World", "color") => Color(&["horr", "horg", "horb"]),
        ("Material", "diffuse_color") => Color(&["r", "g", "b", "a"]),
        ("Material", "roughness") => Number("roughness", 0., 1.),
        ("Material", "metallic") => Number("metallic", 0., 1.),
        ("Material", "alpha") => Number("alpha", 0., 1.),
        ("Material", "surface_render_method") => Enum(
            "surface_render_method",
            &[("DITHERED", 0), ("BLENDED", 1)],
        ),
        ("Material", "blend_method") => Enum(
            "blend_method",
            &[("OPAQUE", 0), ("CLIP", 3), ("HASHED", 4), ("BLEND", 5)],
        ),
        ("Material", "displacement_method") => Enum(
            "displacement_method",
            &[("BUMP", 0), ("DISPLACEMENT", 1), ("BOTH", 2)],
        ),
        ("Material", "thickness_mode") => Enum(
            "thickness_mode",
            &[("SPHERE", 0), ("SLAB", 1)],
        ),
        ("Material", "volume_intersection_method") => Enum(
            "volume_intersection_method",
            &[("FAST", 0), ("ACCURATE", 1)],
        ),
        ("Material", "alpha_threshold") => Number("alpha_threshold", 0., 1.),
        ("Material", "refraction_depth") => Number("refract_depth", 0., MAX),
        ("Material", "use_backface_culling") => Bit("blend_flag", 1 << 0),
        ("Material", "use_backface_culling_shadow") => Bit("blend_flag", 1 << 7),
        ("Material", "use_backface_culling_lightprobe_volume") => Bit("blend_flag", 1 << 5),
        ("Material", "specular_intensity") => Number("spec", 0., 1.),
        ("Material", "specular_color") => Color(&["specr", "specg", "specb"]),
        ("Material", "pass_index") => Int("index", 0, 32767),
        ("Collection", "hide_viewport") => Bit("flag", 1),
        ("Collection", "hide_select") => Bit("flag", 2),
        ("Collection", "hide_render") => Bit("flag", 8),
        ("LayerCollection", "exclude") => Bit("flag", 1 << 4),
        ("LayerCollection", "holdout") => Bit("flag", 1 << 5),
        ("LayerCollection", "indirect_only") => Bit("flag", 1 << 6),
        ("LayerCollection", "hide_viewport") => Bit("flag", 1 << 7),
        ("Collection", "instance_offset") => Vector(
            if record.field("instance_offset").is_some() {
                "instance_offset"
            } else {
                "dupli_ofs"
            },
            3,
        ),
        ("Text", "use_module") => Bit("flags", 16),
        ("Volume", "is_sequence") => Bit("is_sequence", 1),
        ("Volume", "frame_start") => Int("frame_start", -1_048_574, 1_048_574),
        ("Volume", "frame_duration") => Int("frame_duration", 0, 1_048_574),
        ("Volume", "frame_offset") => Int("frame_offset", -1_048_574, 1_048_574),
        ("Volume", "sequence_mode") => Enum(
            "sequence_mode",
            &[("CLIP", 0), ("EXTEND", 1), ("REPEAT", 2), ("PING_PONG", 3)],
        ),
        ("Image", "colorspace_settings.name") => Text("colorspace_settings.name"),
        ("Image", "generated_color") => Vector("gen_color", 4),
        ("Image", "source") => Enum(
            "source",
            &[
                ("FILE", 1),
                ("SEQUENCE", 2),
                ("MOVIE", 3),
                ("GENERATED", 4),
                ("VIEWER", 5),
                ("TILED", 6),
            ],
        ),
        ("bNode", "label") => Text("label"),
        ("bNode", "location") => NodeLocation,
        ("bNode", "width") => Number("width", 0., MAX),
        ("bNode", "mute") => Bit("flag", 1 << 9),
        ("bConstraint", "influence") => Number("enforce", 0., 1.),
        ("bConstraint", "head_tail") => Number("headtail", 0., 1.),
        ("bConstraint", "mute") => Bit("flag", 1 << 9),
        ("FCurve", "mute") => Bit("flag", 1 << 4),
        ("FCurve", "array_index") => Int("array_index", 0, i32::MAX as i64),
        ("TimeMarker", "frame") => Int("frame", -1_048_574, 1_048_574),
        ("TimeMarker", "select") => Bit("flag", 1),
        ("bDeformGroup", "lock_weight") => Bit("flag", 1),
        ("Key", "use_relative") => Enum("type", &[("0", 0), ("1", 1)]),
        ("Key", "eval_time") => Number("ctime", -1048574., 1048574.),
        ("KeyBlock", "value") => Number("curval", -MAX, MAX),
        ("KeyBlock", "slider_min") => Number("slidermin", -MAX, MAX),
        ("KeyBlock", "slider_max") => Number("slidermax", -MAX, MAX),
        ("KeyBlock", "mute") => Bit("flag", 1),
        ("KeyBlock", "vertex_group") => Text("vgroup"),
        ("KeyBlock", "interpolation") => Enum(
            "type",
            &[
                ("KEY_LINEAR", 0),
                ("KEY_CARDINAL", 1),
                ("KEY_BSPLINE", 2),
                ("KEY_CATMULL_ROM", 3),
            ],
        ),
        ("SoftBody", "mass") => Number("nodemass", 0., MAX),
        ("SoftBody", "vertex_group_mass") => Text("namedVG_Mass"),
        ("SoftBody", "gravity") => Number("grav", -MAX, MAX),
        ("SoftBody", "friction") => Number("mediafrict", 0., MAX),
        ("SoftBody", "error_threshold") => Number("rklimit", 0.001, 10.),
        ("SoftBody", "speed") => Number("physics_speed", 0.01, 100.),
        ("SoftBody", "goal_spring") => Number("goalspring", 0., 0.999),
        ("SoftBody", "goal_friction") => Number("goalfrict", 0., 50.),
        ("SoftBody", "goal_min") => Number("mingoal", 0., 1.),
        ("SoftBody", "goal_max") => Number("maxgoal", 0., 1.),
        ("SoftBody", "goal_default") => Number("defgoal", 0., 1.),
        ("SoftBody", "pull") => Number("inspring", 0., 0.999),
        ("SoftBody", "push") => Number("inpush", 0., 0.999),
        ("SoftBody", "damping") => Number("infrict", 0., 50.),
        ("SoftBody", "vertex_group_spring") => Text("namedVG_Spring_K"),
        ("SoftBody", "bend") => Number("secondspring", 0., 10.),
        ("SoftBody", "shear") => Number("shearstiff", 0., 1.),
        ("SoftBody", "aero") => Int("aeroedge", 0, 30000),
        ("SoftBody", "plastic") => Int("plastic", 0, 100),
        ("SoftBody", "step_min") => Int("minloops", 0, 30000),
        ("SoftBody", "step_max") => Int("maxloops", 0, 30000),
        ("SoftBody", "choke") => Int("choke", 0, 100),
        ("Bone", "head") => Vector("head", 3),
        ("Bone", "tail") => Vector("tail", 3),
        ("Bone", "roll") => Number("roll", -MAX, MAX),
        ("Bone", "length") => Number("length", 0., MAX),
        ("Bone", "select") => Bit("flag", 1 << 0),
        ("Bone", "use_connect") => Bit("flag", 1 << 4),
        ("Bone", "use_deform") => InvBit("flag", 1 << 12),
        ("bPoseChannel", "select") => Bit("flag", 1 << 6),
        ("bPoseChannel", "location") => Vector("loc", 3),
        ("bPoseChannel", "scale") => Vector(
            if record.field("scale").is_some() {
                "scale"
            } else {
                "size"
            },
            3,
        ),
        ("bPoseChannel", "rotation_euler") => Vector("eul", 3),
        ("bPoseChannel", "rotation_quaternion") => Vector("quat", 4),
        ("bPoseChannel", "rotation_mode") => Enum(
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
        ("MultiresModifierData", "levels") => Int("lvl", 0, 11),
        ("MultiresModifierData", "render_levels") => Int("renderlvl", 0, 11),
        ("SubsurfModifierData", "subdivision_type") => {
            Enum("subdivType", &[("CATMULL_CLARK", 0), ("SIMPLE", 1)])
        }
        ("SolidifyModifierData", "thickness") => Number("offset", -MAX, MAX),
        ("SolidifyModifierData", "offset") => Number("offset_fac", -MAX, MAX),
        ("SolidifyModifierData", "use_rim") => Bit("flag", 1 << 0),
        ("SolidifyModifierData", "use_even_offset") => Bit("flag", 1 << 1),
        ("SolidifyModifierData", "use_quality_normals") => Bit("flag", 1 << 2),
        ("SolidifyModifierData", "invert_vertex_group") => Bit("flag", 1 << 3),
        ("SolidifyModifierData", "use_flat_faces") => Bit("flag", 1 << 4),
        ("SolidifyModifierData", "use_flip_normals") => Bit("flag", 1 << 5),
        ("SolidifyModifierData", "use_rim_only") => Bit("flag", 1 << 6),
        ("SolidifyModifierData", "material_offset") => Int("mat_ofs", -32768, 32767),
        ("SolidifyModifierData", "material_offset_rim") => Int("mat_ofs_rim", -32768, 32767),
        ("ArrayModifierData", "count") => Int("count", 1, i64::from(i32::MAX)),
        ("ArrayModifierData", "fit_type") => Enum(
            "fit_type",
            &[("FIXED_COUNT", 0), ("FIT_LENGTH", 1), ("FIT_CURVE", 2)],
        ),
        ("ArrayModifierData", "fit_length") => Number("length", 0., MAX),
        ("ArrayModifierData", "use_constant_offset") => Bit("offset_type", 1 << 0),
        ("ArrayModifierData", "use_relative_offset") => Bit("offset_type", 1 << 1),
        ("ArrayModifierData", "use_object_offset") => Bit("offset_type", 1 << 2),
        ("ArrayModifierData", "constant_offset_displace") => Vector("offset", 3),
        ("ArrayModifierData", "relative_offset_displace") => Vector("scale", 3),
        ("ArrayModifierData", "use_merge_vertices") => Bit("flags", 1 << 0),
        ("ArrayModifierData", "use_merge_vertices_cap") => Bit("flags", 1 << 1),
        ("ArrayModifierData", "merge_threshold") => Number("merge_dist", 0., MAX),
        ("BevelModifierData", "width" | "width_pct") => Number("value", 0., MAX),
        ("BevelModifierData", "segments") => Int("res", 1, 1000),
        ("BevelModifierData", "profile") => Number("profile", 0., 1.),
        ("BevelModifierData", "angle_limit") => Number("bevel_angle", 0., std::f64::consts::PI),
        ("BevelModifierData", "affect") => Enum("affect_type", &[("VERTICES", 0), ("EDGES", 1)]),
        ("BevelModifierData", "offset_type") => Enum(
            "val_flags",
            &[
                ("OFFSET", 0),
                ("WIDTH", 1),
                ("DEPTH", 2),
                ("PERCENT", 3),
                ("ABSOLUTE", 4),
            ],
        ),
        ("BevelModifierData", "limit_method") => Enum(
            "lim_flags",
            &[("NONE", 0), ("VGROUP", 4), ("ANGLE", 8), ("WEIGHT", 16)],
        ),
        ("BevelModifierData", "invert_vertex_group") => Bit("flags", 1 << 2),
        ("BevelModifierData", "use_clamp_overlap") => InvBit("flags", 1 << 13),
        ("BevelModifierData", "loop_slide") => InvBit("flags", 1 << 14),
        ("BevelModifierData", "harden_normals") => Bit("flags", -32768),
        ("BevelModifierData", "material") => Int("mat", -1, 32767),
        ("MirrorModifierData", "use_clip") => Bit("flag", 1 << 0),
        ("MirrorModifierData", "use_mirror_u") => Bit("flag", 1 << 1),
        ("MirrorModifierData", "use_mirror_v") => Bit("flag", 1 << 2),
        ("MirrorModifierData", "use_axis") => BoolBits("flag", &[1 << 3, 1 << 4, 1 << 5]),
        ("MirrorModifierData", "use_mirror_vertex_groups") => Bit("flag", 1 << 6),
        ("MirrorModifierData", "use_mirror_merge") => InvBit("flag", 1 << 7),
        ("MirrorModifierData", "use_bisect_axis") => BoolBits("flag", &[1 << 8, 1 << 9, 1 << 10]),
        ("MirrorModifierData", "use_bisect_flip_axis") => {
            BoolBits("flag", &[1 << 11, 1 << 12, 1 << 13])
        }
        ("MirrorModifierData", "merge_threshold") => Number("tolerance", 0., MAX),
        ("MirrorModifierData", "bisect_threshold") => Number("bisect_threshold", 0., MAX),
        ("MeshSeqCacheModifierData", "object_path") => Text("object_path"),
        ("MeshSeqCacheModifierData", "use_vertex_interpolation") => Bit("read_flag", 1 << 4),
        ("MeshSeqCacheModifierData", "velocity_scale") => Number("velocity_scale", -MAX, MAX),
        ("CacheFile", "filepath") => Text("filepath"),
        ("CacheFile", "is_sequence") => Bit("is_sequence", 1),
        ("CacheFile", "override_frame") => Bit("override_frame", 1),
        ("CacheFile", "frame") => Number("frame", -MAX, MAX),
        ("CacheFile", "frame_offset") => Number("frame_offset", -MAX, MAX),
        ("CacheFile", "scale") => Number("scale", 0.0, MAX),
        ("CacheFile", "velocity_name") => Text("velocity_name"),
        ("CacheFile", "velocity_unit") => {
            Enum("velocity_unit", &[("FRAME", 0), ("SECOND", 1)])
        }
        ("DisplaceModifierData", "strength") => Number("strength", -MAX, MAX),
        ("DisplaceModifierData", "mid_level") => Number("midlevel", -MAX, MAX),
        ("DisplaceModifierData", "direction") => Enum(
            "direction",
            &[
                ("X", 0),
                ("Y", 1),
                ("Z", 2),
                ("NORMAL", 3),
                ("RGB_TO_XYZ", 4),
                ("CUSTOM_NORMAL", 5),
            ],
        ),
        ("DisplaceModifierData", "space") => Enum("space", &[("LOCAL", 0), ("GLOBAL", 1)]),
        ("DisplaceModifierData", "invert_vertex_group") => Bit("flag", 1),
        ("SimpleDeformModifierData", "deform_method") => Enum(
            "mode",
            &[("TWIST", 1), ("BEND", 2), ("TAPER", 3), ("STRETCH", 4)],
        ),
        ("SimpleDeformModifierData", "deform_axis") => {
            Enum("deform_axis", &[("X", 0), ("Y", 1), ("Z", 2)])
        }
        ("SimpleDeformModifierData", "factor" | "angle") => Number("factor", -MAX, MAX),
        ("SimpleDeformModifierData", "limits") => Vector("limit", 2),
        ("SimpleDeformModifierData", "vertex_group") => Text("vgroup_name"),
        ("SimpleDeformModifierData", "invert_vertex_group") => Bit("flag", 1),
        ("ArmatureModifierData", "use_vertex_groups") => Bit("deformflag", 1 << 0),
        ("ArmatureModifierData", "use_bone_envelopes") => Bit("deformflag", 1 << 1),
        ("ArmatureModifierData", "use_deform_preserve_volume") => Bit("deformflag", 1 << 2),
        ("ArmatureModifierData", "use_multi_modifier") => Bit("deformflag", 1 << 3),
        ("ArmatureModifierData", "invert_vertex_group") => Bit("deformflag", 1 << 4),
        ("OceanModifierData", "geometry_mode") => {
            Enum("geometry_mode", &[("GENERATE", 0), ("DISPLACE", 1)])
        }
        ("OceanModifierData", "resolution") => Int("resolution", 1, 1024),
        ("OceanModifierData", "viewport_resolution") => Int("viewport_resolution", 1, 1024),
        ("OceanModifierData", "spatial_size") => Int("spatial_size", 1, 10000),
        ("OceanModifierData", "wind_velocity") => Number("wind_velocity", -MAX, MAX),
        ("OceanModifierData", "damping") => Number("damp", 0., 1.),
        ("OceanModifierData", "wave_scale_min") => Number("smallest_wave", 0., MAX),
        ("OceanModifierData", "depth") => Number("depth", 0., MAX),
        ("OceanModifierData", "wave_alignment") => Number("wave_alignment", 0., 1.),
        ("OceanModifierData", "wave_direction") => Number("wave_direction", -MAX, MAX),
        ("OceanModifierData", "wave_scale") => Number("wave_scale", 0., MAX),
        ("OceanModifierData", "choppiness") => Number("chop_amount", 0., MAX),
        ("OceanModifierData", "time") => Number("time", -MAX, MAX),
        ("OceanModifierData", "repeat_x") => Int("repeat_x", 1, 1024),
        ("OceanModifierData", "repeat_y") => Int("repeat_y", 1, 1024),
        ("OceanModifierData", "random_seed") => Int("seed", 0, i32::MAX as i64),
        ("OceanModifierData", "size") => Number("size", 0., MAX),
        ("OceanModifierData", "use_foam") => Bit("flag", 1 << 0),
        ("OceanModifierData", "use_normals") => Bit("flag", 1 << 1),
        ("OceanModifierData", "foam_layer_name") => Text("foamlayername"),
        ("DataTransferModifierData", "use_object_transform") => Bit("flags", 1 << 0),
        ("DataTransferModifierData", "use_max_distance") => Bit("flags", 1 << 1),
        ("DataTransferModifierData", "invert_vertex_group") => Bit("flags", 1 << 2),
        ("DataTransferModifierData", "max_distance") => Number("map_max_distance", 0., MAX),
        ("DataTransferModifierData", "ray_radius") => Number("map_ray_radius", 0., MAX),
        ("DataTransferModifierData", "islands_precision") => Number("islands_precision", 0., 1.),
        ("DataTransferModifierData", "mix_factor") => Number("mix_factor", 0., 1.),
        ("DataTransferModifierData", "mix_mode") => Enum(
            "mix_mode",
            &[
                ("REPLACE", 0),
                ("ABOVE_THRESHOLD", 1),
                ("BELOW_THRESHOLD", 2),
                ("MIX", 16),
                ("ADD", 17),
                ("SUB", 18),
                ("MUL", 19),
            ],
        ),
        ("DataTransferModifierData", "vert_mapping") => Enum(
            "vmap_mode",
            &[
                ("TOPOLOGY", 0x0F00_0000),
                ("NEAREST", 0x0100_0110),
                ("EDGE_NEAREST", 0x0100_0120),
                ("EDGEINTERP_NEAREST", 0x0100_0520),
                ("POLY_NEAREST", 0x0100_0180),
                ("POLYINTERP_NEAREST", 0x0100_0580),
                ("POLYINTERP_VNORPROJ", 0x0100_0680),
                ("PROJECTED_FACE_INTERPOLATED", 0x0100_0680),
            ],
        ),
        ("DataTransferModifierData", "edge_mapping") => Enum(
            "emap_mode",
            &[
                ("TOPOLOGY", 0x0F00_0000),
                ("VERT_NEAREST", 0x0200_0110),
                ("NEAREST", 0x0200_0120),
                ("POLY_NEAREST", 0x0200_0180),
                ("EDGEINTERP_VNORPROJ", 0x0200_0610),
            ],
        ),
        ("DataTransferModifierData", "loop_mapping") => Enum(
            "lmap_mode",
            &[
                ("TOPOLOGY", 0x0F00_0000),
                ("NEAREST_NORMAL", 0x0400_0950),
                ("NEAREST_POLYNOR", 0x0400_0990),
                ("NEAREST_POLY", 0x0400_0180),
                ("POLYINTERP_NEAREST", 0x0400_0580),
                ("POLYINTERP_LNORPROJ", 0x0400_0680),
                ("PROJECTED_FACE_INTERPOLATED", 0x0400_0680),
            ],
        ),
        ("DataTransferModifierData", "poly_mapping") => Enum(
            "pmap_mode",
            &[
                ("TOPOLOGY", 0x0F00_0000),
                ("NEAREST", 0x0800_0180),
                ("NORMAL", 0x0800_0880),
                ("POLYINTERP_PNORPROJ", 0x0800_0680),
                ("PROJECTED_FACE_INTERPOLATED", 0x0800_0680),
            ],
        ),
        ("MaskModifierData", "vertex_group" | "vgroup") => Text("vgroup"),
        ("MaskModifierData", "threshold") => Number("threshold", 0., 1.),
        (ty, "vertex_group")
            if ty.ends_with("ModifierData") && record.field("defgrp_name").is_some() =>
        {
            Text("defgrp_name")
        }
        (ty, "invert_vertex_group")
            if ty.ends_with("ModifierData")
                && record.field("flag").is_some()
                && matches!(
                    ty,
                    "MaskModifierData" | "WarpModifierData" | "WaveModifierData"
                ) =>
        {
            Bit("flag", 1)
        }
        _ => return None,
    })
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ShimError::value("expected a finite number"))
}
fn matrix_number(value: &Value) -> Result<f32> {
    let number = value
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| ShimError::value("expected a finite matrix element"))?;
    let float = number as f32;
    if !float.is_finite() {
        return Err(ShimError::range("matrix element outside f32 range"));
    }
    Ok(float)
}

/// Read a 4x4 matrix from a mathutils-style column-major flat array or four
/// row-major rows, returning a standard column-vector transform.
fn object_matrix(value: &Value) -> Result<Mat4> {
    let items = value
        .as_array()
        .ok_or_else(|| ShimError::value("matrix_world expects a 4x4 matrix"))?;
    if items.len() == 16 && items.iter().all(Value::is_number) {
        let mut flat = [0.0f32; 16];
        for (slot, value) in flat.iter_mut().zip(items) {
            *slot = matrix_number(value)?;
        }
        return Ok(Mat4::from_cols_array(&flat));
    }
    if items.len() != 4 {
        return Err(ShimError::value(
            "matrix_world expects four rows or 16 numbers",
        ));
    }
    let mut rows = [[0.0f32; 4]; 4];
    for (row, item) in rows.iter_mut().zip(items) {
        let cells = item
            .as_array()
            .filter(|cells| cells.len() == 4)
            .ok_or_else(|| ShimError::value("matrix_world rows must hold four numbers"))?;
        for (cell, value) in row.iter_mut().zip(cells) {
            *cell = matrix_number(value)?;
        }
    }
    let column = |column: usize| {
        Vec3::new(rows[0][column], rows[1][column], rows[2][column]).extend(rows[3][column])
    };
    Ok(Mat4::from_cols(column(0), column(1), column(2), column(3)))
}

fn parse_flat_matrix(value: &Value) -> Result<Mat4> {
    let items = value
        .as_array()
        .filter(|items| items.len() == 16)
        .ok_or_else(|| ShimError::missing("object world matrix"))?;
    let mut flat = [0.0f32; 16];
    for (slot, value) in flat.iter_mut().zip(items) {
        *slot = matrix_number(value)?;
    }
    Ok(Mat4::from_cols_array(&flat))
}

fn matrix_euler(rotation: &Mat3, mode: i32) -> [f32; 3] {
    let (axes, parity) = match mode {
        2 => ([0usize, 2, 1], true),
        3 => ([1, 0, 2], true),
        4 => ([1, 2, 0], false),
        5 => ([2, 0, 1], false),
        6 => ([2, 1, 0], true),
        _ => ([0, 1, 2], false),
    };
    let (i, j, k) = (axes[0], axes[1], axes[2]);
    let at = |a: usize, b: usize| f64::from(rotation.col(a)[b]);
    let cy = (at(i, i).powi(2) + at(i, j).powi(2)).sqrt();
    let mut e1 = [0.0f64; 3];
    let mut e2 = [0.0f64; 3];
    if cy > 16.0 * 1.192_092_9e-7 {
        e1[i] = at(j, k).atan2(at(k, k));
        e1[j] = (-at(i, k)).atan2(cy);
        e1[k] = at(i, j).atan2(at(i, i));
        e2[i] = (-at(j, k)).atan2(-at(k, k));
        e2[j] = (-at(i, k)).atan2(-cy);
        e2[k] = (-at(i, j)).atan2(-at(i, i));
    } else {
        e1[i] = (-at(k, j)).atan2(at(j, j));
        e1[j] = (-at(i, k)).atan2(cy);
        e1[k] = 0.0;
        e2 = e1;
    }
    if parity {
        for value in e1.iter_mut().chain(e2.iter_mut()) {
            *value = -*value;
        }
    }
    let d1 = e1.iter().map(|value| value.abs()).sum::<f64>();
    let d2 = e2.iter().map(|value| value.abs()).sum::<f64>();
    let chosen = if d1 > d2 { e2 } else { e1 };
    chosen.map(|value| value as f32)
}

type DecomposedTransform = ([f32; 3], [f32; 3], [f32; 3], Quat, ([f32; 3], f32));

fn euler_to_mat3_mode(e: [f32; 3], mode: i32) -> Mat3 {
    let rx = Mat3::from_rotation_x(e[0]);
    let ry = Mat3::from_rotation_y(e[1]);
    let rz = Mat3::from_rotation_z(e[2]);
    // Blender extrinsic Euler rotation orders (ROT_MODE_XYZ = 1 .. ROT_MODE_ZYX = 6).
    match mode {
        2 => ry * rz * rx, // XZY
        3 => rz * rx * ry, // YXZ
        4 => rx * rz * ry, // YZX
        5 => ry * rx * rz, // ZXY
        6 => rx * ry * rz, // ZYX
        _ => rz * ry * rx, // XYZ
    }
}

fn quat_wxyz_to_mat3(q: [f32; 4]) -> Mat3 {
    let quat = Quat::from_xyzw(q[1], q[2], q[3], q[0]);
    if quat.length_squared() > 0.0 && quat.is_finite() {
        Mat3::from_quat(quat.normalize())
    } else {
        Mat3::from_quat(Quat::from_xyzw(1.0, 0.0, 0.0, 0.0))
    }
}

fn axis_angle_to_mat3(axis: [f32; 3], angle: f32) -> Mat3 {
    let v = Vec3::from_array(axis);
    if v.length_squared() > 1e-20 && v.is_finite() && angle.is_finite() {
        Mat3::from_axis_angle(v.normalize(), angle)
    } else {
        Mat3::IDENTITY
    }
}

fn object_basis_matrix(v: Record<'_>, with_deltas: bool) -> Mat4 {
    let mut loc = v.floats::<3>("loc");
    let mut scale = if v.field("scale").is_some() {
        v.floats::<3>("scale")
    } else {
        v.floats::<3>("size")
    };
    let mode = if v.field("rotmode").is_some() {
        v.int("rotmode") as i32
    } else {
        1
    };
    let mut rot = match mode {
        0 => quat_wxyz_to_mat3(v.floats::<4>("quat")),
        -1 => axis_angle_to_mat3(v.floats::<3>("rotAxis"), v.float("rotAngle")),
        _ => euler_to_mat3_mode(v.floats::<3>("rot"), mode),
    };
    if with_deltas {
        if v.field("dloc").is_some() {
            let d = v.floats::<3>("dloc");
            for i in 0..3 {
                loc[i] += d[i];
            }
        }
        if v.field("dscale").is_some() {
            let d = v.floats::<3>("dscale");
            for i in 0..3 {
                scale[i] *= d[i];
            }
        }
        let drot = match mode {
            0 if v.field("dquat").is_some() => quat_wxyz_to_mat3(v.floats::<4>("dquat")),
            -1 if v.field("drotAxis").is_some() && v.field("drotAngle").is_some() => {
                axis_angle_to_mat3(v.floats::<3>("drotAxis"), v.float("drotAngle"))
            }
            _ if v.field("drot").is_some() => euler_to_mat3_mode(v.floats::<3>("drot"), mode),
            _ => Mat3::IDENTITY,
        };
        rot = drot * rot;
    }
    let scaled = Mat3::from_cols(
        rot.x_axis * scale[0],
        rot.y_axis * scale[1],
        rot.z_axis * scale[2],
    );
    Mat4::from_mat3_translation(scaled, Vec3::from_array(loc))
}

fn object_parent_inverse(v: Record<'_>) -> Mat4 {
    if v.ptr("parent") != 0 && v.field("parentinv").is_some() {
        let values = v.floats::<16>("parentinv");
        if values == [0.0; 16] {
            Mat4::IDENTITY
        } else {
            Mat4::from_cols_array(&values)
        }
    } else {
        Mat4::IDENTITY
    }
}

fn object_parent_world(v: Record<'_>) -> Option<Mat4> {
    let mut chain = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut node = v;
    let mut world = loop {
        if !seen.insert(node.old()) {
            return None;
        }
        let local = object_basis_matrix(node, true);
        let parent = node.ptr("parent");
        if parent == 0 || parent == node.old() {
            break local;
        }
        let Some(parent_value) = node.follow("parent").filter(|p| p.ty() == "Object") else {
            break local;
        };
        chain.push((local, object_parent_inverse(node)));
        node = parent_value;
    };
    for (local, parent_inverse) in chain.into_iter().rev() {
        world = world * parent_inverse * local;
    }
    world.is_finite().then_some(world)
}

fn decompose_object_matrix(
    object: Record<'_>,
    local: &Mat4,
    mode: i32,
    strip_deltas: bool,
) -> Result<DecomposedTransform> {
    if !strip_deltas {
        return decompose_matrix(local, mode);
    }
    let (mut loc, mut scale, _, quat, _) = decompose_matrix(local, mode)?;
    if object.field("dloc").is_some() {
        let dloc = object.floats::<3>("dloc");
        for i in 0..3 {
            loc[i] -= dloc[i];
        }
    }
    if object.field("dscale").is_some() {
        let dscale = object.floats::<3>("dscale");
        for i in 0..3 {
            if dscale[i].abs() > 1e-20 && dscale[i].is_finite() {
                scale[i] /= dscale[i];
            }
        }
    }
    let drot = match mode {
        0 if object.field("dquat").is_some() => quat_wxyz_to_mat3(object.floats::<4>("dquat")),
        -1 if object.field("drotAxis").is_some() && object.field("drotAngle").is_some() => {
            axis_angle_to_mat3(object.floats::<3>("drotAxis"), object.float("drotAngle"))
        }
        _ if object.field("drot").is_some() => {
            euler_to_mat3_mode(object.floats::<3>("drot"), mode)
        }
        _ => Mat3::IDENTITY,
    };
    let rot_mat = drot.transpose() * Mat3::from_quat(quat);
    let mut out_quat = Quat::from_mat3(&rot_mat);
    if !out_quat.is_finite() {
        out_quat = Quat::IDENTITY;
    } else if out_quat.length_squared() > 0.0 {
        out_quat = out_quat.normalize();
    }
    let euler = matrix_euler(&rot_mat, mode);
    let (axis, angle) = out_quat.to_axis_angle();
    let (axis, angle) = if axis.is_finite() && angle.is_finite() {
        let axis = if axis.length_squared() > 1e-20 {
            axis.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
        (axis, angle)
    } else {
        ([0.0, 1.0, 0.0], 0.0)
    };
    Ok((loc, scale, euler, out_quat, (axis, angle)))
}

fn decompose_matrix(matrix: &Mat4, mode: i32) -> Result<DecomposedTransform> {
    let translation = [matrix.w_axis.x, matrix.w_axis.y, matrix.w_axis.z];
    let mut columns = [
        matrix.x_axis.truncate(),
        matrix.y_axis.truncate(),
        matrix.z_axis.truncate(),
    ];
    let mut scale = [0.0f32; 3];
    for (column, size) in columns.iter_mut().zip(scale.iter_mut()) {
        let length = column.length();
        *size = length;
        *column = if length > 1e-20 && length.is_finite() {
            *column / length
        } else {
            Vec3::ZERO
        };
    }
    let determinant = columns[0].dot(columns[1].cross(columns[2]));
    if determinant < 0.0 {
        for column in &mut columns {
            *column = -*column;
        }
        for size in &mut scale {
            *size = -*size;
        }
    }
    let rotation = Mat3::from_cols(columns[0], columns[1], columns[2]);
    let mut quat = Quat::from_mat3(&rotation);
    if !quat.is_finite() {
        quat = Quat::IDENTITY;
    }
    if quat.length_squared() > 0.0 {
        quat = quat.normalize();
    }
    let euler = matrix_euler(&rotation, mode);
    let (axis, angle) = quat.to_axis_angle();
    let (axis, angle) = if axis.is_finite() && angle.is_finite() {
        let axis = if axis.length_squared() > 1e-20 {
            axis.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
        (axis, angle)
    } else {
        ([0.0, 1.0, 0.0], 0.0)
    };
    if !translation.iter().all(|value| value.is_finite())
        || !scale.iter().all(|value| value.is_finite())
        || !euler.iter().all(|value| value.is_finite())
    {
        return Err(ShimError::value("non-finite transform value"));
    }
    Ok((translation, scale, euler, quat, (axis, angle)))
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
fn node_location(v: Record<'_>) -> Result<Vec<f32>> {
    if v.field("location").is_some() {
        return Ok(v.floats::<2>("location").to_vec());
    }
    if v.field("locx").is_some() && v.field("locy").is_some() {
        return Ok(vec![v.float("locx"), v.float("locy")]);
    }
    Err(ShimError::missing("bNode.location"))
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
const CYCLES_BOOLS: &[(&str, bool)] = &[
    ("shading_system", false),
    ("preview_pause", false),
    ("use_denoising", true),
    ("denoising_use_gpu", false),
    ("use_preview_denoising", false),
    ("preview_denoising_use_gpu", true),
    ("use_sample_subset", false),
    ("preview_scrambling_distance", false),
    ("auto_scrambling_distance", false),
    ("use_adaptive_sampling", true),
    ("use_preview_adaptive_sampling", true),
    ("use_light_tree", true),
    ("caustics_reflective", true),
    ("caustics_refractive", true),
    ("use_guiding", false),
    ("use_deterministic_guiding", true),
    ("use_surface_guiding", true),
    ("use_volume_guiding", true),
    ("use_guiding_direct_light", true),
    ("use_guiding_mis_weights", true),
    ("volume_biased", false),
    ("film_transparent_glass", false),
    ("use_pixel_jitter", false),
    ("use_animated_seed", false),
    ("debug_use_spatial_splits", false),
    ("debug_use_hair_bvh", true),
    ("debug_use_compact_bvh", false),
    ("use_camera_cull", false),
    ("use_distance_cull", false),
    ("use_fast_gi", false),
    ("use_auto_tile", true),
    ("debug_use_cpu_avx2", true),
    ("debug_use_cpu_sse42", true),
    ("debug_use_cuda_adaptive_compile", false),
    ("debug_use_optix_debug", false),
    ("debug_use_hip_adaptive_compile", false),
    ("debug_use_metal_adaptive_compile", false),
    ("debug_use_texture_cache_eviction", true),
];

const CYCLES_INTS: &[(&str, i64)] = &[
    ("preview_denoising_start_sample", 1),
    ("preview_samples", 1024),
    ("sample_offset", 0),
    ("sample_subset_length", 2048),
    ("adaptive_min_samples", 0),
    ("preview_adaptive_min_samples", 0),
    ("min_light_bounces", 0),
    ("min_transparent_bounces", 0),
    ("guiding_training_samples", 128),
    ("max_bounces", 12),
    ("diffuse_bounces", 4),
    ("glossy_bounces", 4),
    ("transmission_bounces", 12),
    ("volume_bounces", 0),
    ("transparent_max_bounces", 8),
    ("volume_max_steps", 1024),
    ("max_subdivisions", 12),
    ("seed", 0),
    ("debug_bvh_time_steps", 0),
    ("ao_bounces", 1),
    ("ao_bounces_render", 1),
    ("tile_size", 2048),
    ("debug_texture_cache_preserve_unused", 0),
];

const CYCLES_FLOATS: &[(&str, f64)] = &[
    ("time_limit", 0.0),
    ("scrambling_distance", 1.0),
    ("light_sampling_threshold", 0.01),
    ("adaptive_threshold", 0.01),
    ("preview_adaptive_threshold", 0.1),
    ("blur_glossy", 1.0),
    ("surface_guiding_probability", 0.5),
    ("volume_guiding_probability", 0.5),
    ("guiding_roughness_threshold", 0.05),
    ("volume_step_rate", 1.0),
    ("volume_preview_step_rate", 1.0),
    ("dicing_rate", 1.0),
    ("preview_dicing_rate", 8.0),
    ("offscreen_dicing_scale", 4.0),
    ("film_exposure", 1.0),
    ("film_transparent_roughness", 0.1),
    ("filter_width", 1.5),
    ("sample_clamp_direct", 0.0),
    ("sample_clamp_indirect", 10.0),
    ("camera_cull_margin", 0.1),
    ("distance_cull_margin", 50.0),
    ("rolling_shutter_duration", 0.1),
    ("texture_resolution", 1.0),
    ("texture_resolution_render", 1.0),
];

const CYCLES_DEVICE: &[(&str, i64)] = &[("CPU", 0), ("GPU", 1)];

const CYCLES_DENOISER: &[(&str, i64)] = &[
    ("NONE", 0),
    ("OPTIX", 2),
    ("OPENIMAGEDENOISE", 4),
    ("DLSS", 8),
];

const CYCLES_PREVIEW_DENOISER: &[(&str, i64)] = &[
    ("AUTO", 0),
    ("NONE", 0),
    ("OPTIX", 2),
    ("OPENIMAGEDENOISE", 4),
    ("DLSS", 8),
];

const CYCLES_DENOISING_PREFILTER: &[(&str, i64)] =
    &[("NONE", 1), ("FAST", 2), ("ACCURATE", 3)];

const CYCLES_DENOISING_QUALITY: &[(&str, i64)] =
    &[("HIGH", 1), ("BALANCED", 2), ("FAST", 3)];

const CYCLES_DENOISING_INPUT_PASSES: &[(&str, i64)] = &[
    ("RGB", 1),
    ("RGB_ALBEDO", 2),
    ("RGB_ALBEDO_NORMAL", 3),
];

const CYCLES_UPSCALE_QUALITY: &[(&str, i64)] = &[
    ("NONE", 0),
    ("QUALITY", 1),
    ("BALANCED", 2),
    ("PERFORMANCE", 3),
    ("ULTRA_PERFORMANCE", 4),
];

const CYCLES_SAMPLING_PATTERN: &[(&str, i64)] = &[
    ("SOBOL_BURLEY", 0),
    ("TABULATED_SOBOL", 1),
    ("BLUE_NOISE", 2),
    ("BLUE_NOISE_FIRST", 3),
    ("BLUE_NOISE_ROUND", 4),
    ("AUTOMATIC", 5),
];

const CYCLES_LAYER_SAMPLES: &[(&str, i64)] =
    &[("USE", 0), ("BOUNDED", 1), ("IGNORE", 2)];

const CYCLES_DIRECT_LIGHT_SAMPLING: &[(&str, i64)] = &[
    ("MULTIPLE_IMPORTANCE_SAMPLING", 0),
    ("FORWARD_PATH_TRACING", 1),
    ("NEXT_EVENT_ESTIMATION", 2),
];

const CYCLES_PIXEL_FILTER: &[(&str, i64)] = &[
    ("BOX", 0),
    ("GAUSSIAN", 1),
    ("BLACKMAN_HARRIS", 2),
];

const CYCLES_GUIDING_DISTRIBUTION: &[(&str, i64)] = &[
    ("PARALLAX_AWARE_VMM", 0),
    ("DIRECTIONAL_QUAD_TREE", 1),
    ("VMM", 2),
];

const CYCLES_GUIDING_DIRECTIONAL_SAMPLING: &[(&str, i64)] =
    &[("MIS", 0), ("RIS", 1), ("ROUGHNESS", 2)];

const CYCLES_DEBUG_BVH_TYPE: &[(&str, i64)] = &[("DYNAMIC_BVH", 0), ("STATIC_BVH", 1)];

const CYCLES_DEBUG_BVH_LAYOUT: &[(&str, i64)] = &[("BVH2", 1), ("EMBREE", 4)];

const CYCLES_BAKE_TYPE: &[(&str, i64)] = &[
    ("COMBINED", 0),
    ("AO", 1),
    ("SHADOW", 2),
    ("POSITION", 11),
    ("NORMAL", 3),
    ("UV", 4),
    ("ROUGHNESS", 5),
    ("EMIT", 6),
    ("ENVIRONMENT", 7),
    ("DIFFUSE", 8),
    ("GLOSSY", 9),
    ("TRANSMISSION", 10),
];

const CYCLES_ROLLING_SHUTTER_TYPE: &[(&str, i64)] = &[("NONE", 0), ("TOP", 1)];

const CYCLES_TEXTURE_LIMIT: &[(&str, i64)] = &[
    ("OFF", 0),
    ("128", 1),
    ("256", 2),
    ("512", 3),
    ("1024", 4),
    ("2048", 5),
    ("4096", 6),
    ("8192", 7),
];

const CYCLES_FAST_GI_METHOD: &[(&str, i64)] = &[("REPLACE", 0), ("ADD", 1)];

const CYCLES_CURVE_SHAPE: &[(&str, i64)] =
    &[("RIBBONS", 0), ("THICK", 1), ("THICK_LINEAR", 2)];

const MATERIAL_CYCLES_EMISSION_SAMPLING: &[(&str, i64)] = &[
    ("NONE", 0),
    ("AUTO", 1),
    ("FRONT", 2),
    ("BACK", 3),
    ("FRONT_BACK", 4),
];

const MATERIAL_CYCLES_DISPLACEMENT: &[(&str, i64)] =
    &[("BUMP", 0), ("DISPLACEMENT", 1), ("BOTH", 2)];

const MATERIAL_CYCLES_VOLUME_SAMPLING: &[(&str, i64)] = &[
    ("DISTANCE", 0),
    ("EQUIANGULAR", 1),
    ("MULTIPLE_IMPORTANCE", 2),
];

const MATERIAL_CYCLES_VOLUME_INTERPOLATION: &[(&str, i64)] =
    &[("LINEAR", 0), ("CUBIC", 1)];

fn cycles_enum_spec(key: &str) -> Option<(&'static [(&'static str, i64)], &'static str)> {
    Some(match key {
        "device" => (CYCLES_DEVICE, "CPU"),
        "denoiser" => (CYCLES_DENOISER, "OPENIMAGEDENOISE"),
        "preview_denoiser" => (CYCLES_PREVIEW_DENOISER, "AUTO"),
        "denoising_prefilter" => (CYCLES_DENOISING_PREFILTER, "ACCURATE"),
        "preview_denoising_prefilter" => (CYCLES_DENOISING_PREFILTER, "FAST"),
        "denoising_quality" => (CYCLES_DENOISING_QUALITY, "HIGH"),
        "preview_denoising_quality" => (CYCLES_DENOISING_QUALITY, "BALANCED"),
        "denoising_input_passes" => (CYCLES_DENOISING_INPUT_PASSES, "RGB_ALBEDO_NORMAL"),
        "preview_denoising_input_passes" => (CYCLES_DENOISING_INPUT_PASSES, "RGB_ALBEDO"),
        "preview_denoising_upscale_quality" => (CYCLES_UPSCALE_QUALITY, "BALANCED"),
        "sampling_pattern" => (CYCLES_SAMPLING_PATTERN, "AUTOMATIC"),
        "use_layer_samples" => (CYCLES_LAYER_SAMPLES, "USE"),
        "direct_light_sampling_type" => {
            (CYCLES_DIRECT_LIGHT_SAMPLING, "MULTIPLE_IMPORTANCE_SAMPLING")
        }
        "guiding_distribution_type" => (CYCLES_GUIDING_DISTRIBUTION, "PARALLAX_AWARE_VMM"),
        "guiding_directional_sampling_type" => {
            (CYCLES_GUIDING_DIRECTIONAL_SAMPLING, "RIS")
        }
        "pixel_filter_type" => (CYCLES_PIXEL_FILTER, "BLACKMAN_HARRIS"),
        "debug_bvh_type" => (CYCLES_DEBUG_BVH_TYPE, "DYNAMIC_BVH"),
        "bake_type" => (CYCLES_BAKE_TYPE, "COMBINED"),
        "rolling_shutter_type" => (CYCLES_ROLLING_SHUTTER_TYPE, "NONE"),
        "texture_limit" | "texture_limit_render" => (CYCLES_TEXTURE_LIMIT, "OFF"),
        "debug_bvh_layout" => (CYCLES_DEBUG_BVH_LAYOUT, "EMBREE"),
        "fast_gi_method" => (CYCLES_FAST_GI_METHOD, "REPLACE"),
        _ => return None,
    })
}

fn cycles_bool(raw: Option<&Value>, default: bool) -> bool {
    match raw {
        Some(Value::Bool(value)) => *value,
        Some(value) => value
            .as_i64()
            .map(|n| n != 0)
            .or_else(|| {
                value
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .map(|n| n != 0.0)
            })
            .unwrap_or(default),
        None => default,
    }
}

fn cycles_int(raw: Option<&Value>) -> Option<i64> {
    raw.and_then(|v| {
        v.as_i64()
            .or_else(|| v.as_f64().filter(|n| n.is_finite()).map(|n| n as i64))
    })
}

fn cycles_float(raw: Option<&Value>) -> Option<f64> {
    raw.and_then(|v| v.as_f64().filter(|n| n.is_finite()))
}

fn cycles_enum_get(
    raw: Option<&Value>,
    items: &[(&'static str, i64)],
    default: &'static str,
) -> &'static str {
    let id = match raw {
        Some(Value::String(s)) => {
            return items
                .iter()
                .find(|(label, _)| label.eq_ignore_ascii_case(s))
                .map_or(default, |(label, _)| *label);
        }
        Some(value) => value
            .as_i64()
            .or_else(|| value.as_f64().filter(|n| n.is_finite()).map(|n| n as i64)),
        None => None,
    };
    id.and_then(|id| items.iter().find(|(_, item)| *item == id).map(|(label, _)| *label))
        .unwrap_or(default)
}

fn cycles_enum_store(key: &str, value: &Value, items: &[(&str, i64)]) -> Result<Value> {
    match value {
        Value::String(s) => items
            .iter()
            .find(|(label, _)| *label == s)
            .map(|(_, id)| json!(id))
            .ok_or_else(|| ShimError::value(format!("invalid cycles.{key} '{s}'"))),
        Value::Number(n) => n
            .as_i64()
            .filter(|id| items.iter().any(|(_, item)| item == id))
            .map(|id| json!(id))
            .ok_or_else(|| ShimError::range(format!("cycles.{key}"))),
        _ => Err(ShimError::value(format!(
            "cycles.{key} expects string or int"
        ))),
    }
}

const SHADER_MIX_BLEND_TYPES: &[(&str, i64)] = &[
    ("MIX", 0),
    ("ADD", 1),
    ("MULTIPLY", 2),
    ("SUBTRACT", 3),
    ("SCREEN", 4),
    ("DIVIDE", 5),
    ("DIFFERENCE", 6),
    ("DARKEN", 7),
    ("LIGHTEN", 8),
    ("OVERLAY", 9),
    ("DODGE", 10),
    ("BURN", 11),
    ("HUE", 12),
    ("SATURATION", 13),
    ("VALUE", 14),
    ("COLOR", 15),
    ("SOFT_LIGHT", 16),
    ("LINEAR_LIGHT", 17),
    ("EXCLUSION", 18),
];

const SHADER_MATH_OPS: &[(&str, i64)] = &[
    ("ADD", 0),
    ("SUBTRACT", 1),
    ("MULTIPLY", 2),
    ("DIVIDE", 3),
    ("SINE", 4),
    ("COSINE", 5),
    ("TANGENT", 6),
    ("ARCSINE", 7),
    ("ARCCOSINE", 8),
    ("ARCTANGENT", 9),
    ("POWER", 10),
    ("LOGARITHM", 11),
    ("MINIMUM", 12),
    ("MAXIMUM", 13),
    ("ROUND", 14),
    ("LESS_THAN", 15),
    ("GREATER_THAN", 16),
    ("MODULO", 17),
    ("ABSOLUTE", 18),
    ("ARCTAN2", 19),
    ("FLOOR", 20),
    ("CEIL", 21),
    ("FRACTION", 22),
    ("SQRT", 23),
    ("INVERSESQRT", 24),
    ("SIGN", 25),
    ("EXPONENT", 26),
    ("RADIANS", 27),
    ("DEGREES", 28),
    ("SINH", 29),
    ("COSH", 30),
    ("TANH", 31),
    ("TRUNC", 32),
    ("SNAP", 33),
    ("WRAP", 34),
    ("COMPARE", 35),
    ("MULTIPLY_ADD", 36),
    ("PINGPONG", 37),
    ("SMOOTH_MIN", 38),
    ("SMOOTH_MAX", 39),
    ("FLOORED_MODULO", 40),
];

const SHADER_VECTOR_MATH_OPS: &[(&str, i64)] = &[
    ("ADD", 0),
    ("SUBTRACT", 1),
    ("MULTIPLY", 2),
    ("DIVIDE", 3),
    ("CROSS_PRODUCT", 4),
    ("PROJECT", 5),
    ("REFLECT", 6),
    ("DOT_PRODUCT", 7),
    ("DISTANCE", 8),
    ("LENGTH", 9),
    ("SCALE", 10),
    ("NORMALIZE", 11),
    ("SNAP", 12),
    ("FLOOR", 13),
    ("CEIL", 14),
    ("MODULO", 15),
    ("FRACTION", 16),
    ("ABSOLUTE", 17),
    ("MINIMUM", 18),
    ("MAXIMUM", 19),
    ("WRAP", 20),
    ("SINE", 21),
    ("COSINE", 22),
    ("TANGENT", 23),
    ("REFRACT", 24),
    ("FACEFORWARD", 25),
    ("MULTIPLY_ADD", 26),
    ("POWER", 27),
    ("SIGN", 28),
    ("ROUND", 29),
];

impl NativeEngine {
    fn driven_adt_and_path(&self, h: Handle, path: &str) -> Result<Option<(Record<'_>, String)>> {
        let h = self.driver_base(h, path);
        let value = self.value(h)?;
        let ty = value.ty();
        if matches!(ty, "bNode" | "bNodeSocket") {
            let Some(owner) = self.document().get(h.key.owner) else {
                return Ok(None);
            };
            let tree = if owner.ty() == "bNodeTree" {
                Some(owner)
            } else {
                owner
                    .follow("nodetree")
                    .filter(|tree| tree.ty() == "bNodeTree")
            };
            let Some(tree) = tree else {
                return Ok(None);
            };
            let Some(adt) = tree.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
                return Ok(None);
            };
            if adt.ptr("drivers.first") == 0 {
                return Ok(None);
            }
            let prefix = if ty == "bNode" {
                tree.list("nodes")
                    .find(|node| node.old() == h.old())
                    .map(|node| {
                        let name = if node.string("name").is_empty() {
                            node.string("label")
                        } else {
                            node.string("name")
                        };
                        format!("nodes[\"{}\"]", escape_rna_name(name))
                    })
            } else {
                let mut found = None;
                for node in tree.list("nodes") {
                    for list in ["inputs", "outputs"] {
                        if let Some(socket) = node.list(list).find(|socket| socket.old() == h.old())
                        {
                            let node_name = if node.string("name").is_empty() {
                                node.string("label")
                            } else {
                                node.string("name")
                            };
                            let identifier = socket.string("identifier");
                            let socket_name = if identifier.is_empty() {
                                socket.string("name")
                            } else {
                                identifier
                            };
                            found = Some(format!(
                                "nodes[\"{}\"].{list}[\"{}\"]",
                                escape_rna_name(node_name),
                                escape_rna_name(socket_name)
                            ));
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                found
            };
            let Some(prefix) = prefix else {
                return Ok(None);
            };
            return Ok(Some((adt, join_rna_path(&prefix, path))));
        }
        if ty == "bNodeTree" {
            let Some(adt) = value.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
                return Ok(None);
            };
            return Ok(Some((adt, path.to_owned())));
        }
        if ty == "bPoseChannel" {
            let owner_old = if self
                .document()
                .get(h.key.owner)
                .is_some_and(|owner| owner.ty() == "Object")
            {
                h.key.owner
            } else {
                self.document()
                    .ids("OB")
                    .find(|object| {
                        object
                            .follow("pose")
                            .is_some_and(|pose| pose.list("chanbase").any(|p| p.old() == h.old()))
                    })
                    .ok_or_else(|| ShimError::removed("missing owning ID"))?
                    .old()
            };
            let owner = self
                .document()
                .get(owner_old)
                .ok_or_else(|| ShimError::removed("missing owning ID"))?;
            let Some(adt) = owner.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
                return Ok(None);
            };
            let prefix = format!("pose.bones[\"{}\"]", escape_rna_name(value.string("name")));
            return Ok(Some((adt, join_rna_path(&prefix, path))));
        }
        let owner_handle = self.handle(Key::id(h.key.owner))?;
        let owner = self.value(owner_handle)?;
        let prefix = if h.key.old == h.key.owner {
            String::new()
        } else if ty.ends_with("ModifierData") {
            let Some(item) = owner.list("modifiers").find(|item| item.old() == h.old()) else {
                return Ok(None);
            };
            format!(
                "modifiers[\"{}\"]",
                escape_rna_name(item.string("modifier.name"))
            )
        } else if ty == "bConstraint" {
            let mut found = None;
            if let Some(item) = owner.list("constraints").find(|item| item.old() == h.old()) {
                found = Some(format!(
                    "constraints[\"{}\"]",
                    escape_rna_name(item.string("name"))
                ));
            } else if owner.ty() == "Object"
                && let Some(pose) = owner.follow("pose").filter(|pose| pose.ty() == "bPose")
            {
                for channel in pose.list("chanbase") {
                    if let Some(item) = channel
                        .list("constraints")
                        .find(|item| item.old() == h.old())
                    {
                        found = Some(format!(
                            "pose.bones[\"{}\"].constraints[\"{}\"]",
                            escape_rna_name(channel.string("name")),
                            escape_rna_name(item.string("name"))
                        ));
                        break;
                    }
                }
            }
            let Some(prefix) = found else {
                return Ok(None);
            };
            prefix
        } else {
            String::new()
        };
        let Some(adt) = owner.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
            return Ok(None);
        };
        let full = if prefix.is_empty() {
            path.to_owned()
        } else {
            join_rna_path(&prefix, path)
        };
        Ok(Some((adt, full)))
    }

    fn child_sibling_names(&self, h: Handle, v: Record<'_>) -> Result<Option<Vec<String>>> {
        let ty = v.ty();
        let owner_handle = self.handle(Key::id(h.key.owner))?;
        match ty {
            "bNode" | "bNodeSocket" => {
                let owner = self.value(owner_handle)?;
                let tree = if owner.ty() == "bNodeTree" {
                    Some(owner)
                } else {
                    owner
                        .follow("nodetree")
                        .filter(|tree| tree.ty() == "bNodeTree")
                };
                let Some(tree) = tree else {
                    return Ok(None);
                };
                if ty == "bNode" {
                    let names = tree
                        .list("nodes")
                        .filter(|node| node.old() != h.old())
                        .map(|node| node.string("name").to_owned())
                        .collect();
                    return Ok(Some(names));
                }
                for node in tree.list("nodes") {
                    if !node
                        .list("inputs")
                        .chain(node.list("outputs"))
                        .any(|socket| socket.old() == h.old())
                    {
                        continue;
                    }
                    let names = node
                        .list("inputs")
                        .chain(node.list("outputs"))
                        .filter(|socket| socket.old() != h.old())
                        .map(|socket| socket.string("name").to_owned())
                        .collect();
                    return Ok(Some(names));
                }
                Ok(None)
            }
            "Bone" => {
                let mut names = Vec::new();
                for bone in self.collection_items(owner_handle, "bones")? {
                    if bone.key != h.key {
                        names.push(self.value(bone)?.string("name").to_owned());
                    }
                }
                Ok(Some(names))
            }
            _ if ty.ends_with("ModifierData") => {
                let owner = self.value(owner_handle)?;
                let names = owner
                    .list("modifiers")
                    .filter(|item| item.old() != h.old())
                    .map(|item| item.string("modifier.name").to_owned())
                    .collect();
                Ok(Some(names))
            }
            "bConstraint" => {
                let owner = self.value(owner_handle)?;
                let constraints: Vec<_> = owner.list("constraints").collect();
                if constraints.iter().any(|item| item.old() == h.old()) {
                    return Ok(Some(
                        constraints
                            .iter()
                            .filter(|item| item.old() != h.old())
                            .map(|item| item.string("name").to_owned())
                            .collect(),
                    ));
                }
                if owner.ty() == "Object"
                    && let Some(pose) = owner.follow("pose").filter(|pose| pose.ty() == "bPose")
                {
                    for channel in pose.list("chanbase") {
                        let constraints: Vec<_> = channel.list("constraints").collect();
                        if constraints.iter().any(|item| item.old() == h.old()) {
                            return Ok(Some(
                                constraints
                                    .iter()
                                    .filter(|item| item.old() != h.old())
                                    .map(|item| item.string("name").to_owned())
                                    .collect(),
                            ));
                        }
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    pub fn check_driven(&self, h: Handle, path: &str) -> Result<()> {
        self.check_driven_indexed(h, path, None)
    }

    pub(super) fn check_driven_indexed(
        &self,
        h: Handle,
        path: &str,
        index: Option<i32>,
    ) -> Result<()> {
        self.value(h)?;
        let Some((adt, full_path)) = self.driven_adt_and_path(h, path)? else {
            return Ok(());
        };
        for curve in adt.list("drivers") {
            if curve.int("flag") & ((1 << 4) | (1 << 10)) != 0 {
                continue;
            }
            let stored = curve_rna_path(curve);
            if stored != full_path && !self.driver_names(h, path, &stored) {
                continue;
            }
            if let Some(index) = index
                && curve.int("array_index") as i32 != index
            {
                continue;
            }
            return Err(ShimError::driven(format!(
                "{path} is controlled by a driver"
            )));
        }
        Ok(())
    }
    pub fn get_json(&self, h: Handle, path: &str) -> Result<Value> {
        use Field::*;
        let v = self.value(h)?;
        let kind = Kind::from_type(v.ty());
        match (kind, path) {
            (Kind::Socket, "default_value") => return socket_default(v),
            (Kind::Socket, "min_value" | "max_value") => {
                let field = if path == "min_value" { "min" } else { "max" };
                let data = v
                    .follow("default_value")
                    .ok_or_else(|| ShimError::missing("socket default value"))?;
                let bound = data
                    .field(field)
                    .ok_or_else(|| ShimError::missing(path))?;
                return Ok(match data.ty() {
                    "bNodeSocketValueFloat" => json!(bound.float("")),
                    "bNodeSocketValueInt" => json!(bound.int("")),
                    "bNodeSocketValueVector" => json!(bound.floats::<3>("")),
                    _ => return Err(ShimError::unsupported("unsupported socket bound")),
                });
            }
            (Kind::Socket, "is_linked") => return Ok(json!(v.int("flag") & 4 != 0)),
            (_, "name") if v.ty() == "LayerCollection" => {
                let name = v
                    .follow("collection")
                    .map(|c| c.id_name())
                    .unwrap_or("");
                return Ok(json!(name));
            }
            (_, "name") if v.field("id.name").is_some() => return Ok(json!(v.id_name())),
            (_, "name") => return Ok(json!(v.string(name_path(v)))),
            (_, "users") => return Ok(json!(self.doc.id_users(h.old()))),
            (_, "use_fake_user") => return Ok(json!(v.int("id.flag") & 512 != 0)),
            (Kind::Object, "type") => {
                return Ok(json!(
                    ba_data_abi::blend::scene::ObjectType::from_raw(v.int("type") as i16).as_str()
                ));
            }
            (Kind::Object, "instance_type") => {
                let tf = v.int("transflag");
                let mode = if tf & (1 << 8) != 0 {
                    "COLLECTION"
                } else if tf & (1 << 4) != 0 {
                    "VERTS"
                } else if tf & (1 << 9) != 0 {
                    "FACES"
                } else {
                    "NONE"
                };
                return Ok(json!(mode));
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
                if let Some(m) = self.document().object_world(h.old()) {
                    return Ok(json!(m.as_flattened()));
                }
                let frame = self.frame() as f32 + self.subframe();
                if let Ok(mut sampled) = self.sample_world_matrices(&[h], &[frame])
                    && let Some(Some(frames)) = sampled.pop()
                    && let Some(m) = frames.into_iter().next()
                    && m.is_finite()
                {
                    return Ok(json!(m.to_cols_array()));
                }
                return Ok(json!(
                    object_parent_world(v)
                        .ok_or_else(|| ShimError::missing("object world"))?
                        .to_cols_array()
                ));
            }
            (Kind::Object, "matrix_basis") => {
                let m = object_basis_matrix(v, false);
                return Ok(json!(m.to_cols_array()));
            }
            (Kind::Object, "matrix_local") => {
                let local = object_basis_matrix(v, true);
                let m = if v.ptr("parent") != 0 && v.field("parentinv").is_some() {
                    let values = v.floats::<16>("parentinv");
                    let pinv = if values == [0.0; 16] {
                        Mat4::IDENTITY
                    } else {
                        Mat4::from_cols_array(&values)
                    };
                    pinv * local
                } else {
                    local
                };
                return Ok(json!(m.to_cols_array()));
            }
            (Kind::Object, "rotation_axis_angle") => {
                let axis = if v.field("rotAxis").is_some() {
                    v.floats::<3>("rotAxis")
                } else {
                    [0.0, 1.0, 0.0]
                };
                let angle = if v.field("rotAngle").is_some() {
                    v.float("rotAngle")
                } else {
                    0.0
                };
                return Ok(json!([angle, axis[0], axis[1], axis[2]]));
            }
            (Kind::Image, "filepath") => return Ok(json!(self.image_filepath(h)?)),
            (Kind::Text, "filepath") => return Ok(json!(self.text_filepath(h)?)),
            (Kind::Font, "filepath") => return Ok(json!(self.font_filepath(h)?)),
            (Kind::Volume, "filepath") => return Ok(json!(self.volume_filepath(h)?)),
            (
                Kind::Constraint,
                "subtarget" | "chain_count" | "iterations" | "pole_subtarget" | "pole_angle"
                | "use_tail",
            ) => {
                let Some(data) = v.follow("data") else {
                    return Err(ShimError::missing(format!("{}.{path}", v.ty())));
                };
                return match (data.ty(), path) {
                    (_, "subtarget") if data.field("subtarget").is_some() => {
                        Ok(json!(data.string("subtarget")))
                    }
                    ("bKinematicConstraint", "chain_count") => Ok(json!(data.int("rootbone"))),
                    ("bKinematicConstraint", "iterations") => Ok(json!(data.int("iterations"))),
                    ("bKinematicConstraint", "pole_subtarget") => {
                        Ok(json!(data.string("polesubtarget")))
                    }
                    ("bKinematicConstraint", "pole_angle") => Ok(json!(data.float("poleangle"))),
                    ("bKinematicConstraint", "use_tail") => Ok(json!(data.int("flag") & 1 != 0)),
                    _ => Err(ShimError::missing(format!("{}.{path}", v.ty()))),
                };
            }
            (Kind::Material | Kind::World | Kind::Scene, "use_nodes") => {
                let use_nodes = v.field("use_nodes").is_none() || v.int("use_nodes") != 0;
                return Ok(json!(use_nodes && v.ptr("nodetree") != 0));
            }
            (Kind::ShapeKey, "use_relative") => {
                return Ok(json!(v.int("type") != 0));
            }
            (Kind::Object, "active_shape_key_index") => {
                return Ok(json!((v.int("shapenr") - 1).max(0)));
            }
            (Kind::Image, "is_dirty") => {
                return Ok(json!(self.image_is_dirty(h)));
            }
            (Kind::Image, "is_float") => {
                return Ok(json!(self.image_is_float(h)));
            }
            (Kind::Scene, "render.bake.normal_r" | "render.bake.normal_g" | "render.bake.normal_b") => {
                let idx = match path {
                    "render.bake.normal_r" => 0,
                    "render.bake.normal_g" => 1,
                    _ => 2,
                };
                let raw = v
                    .field("r.bake.normal_swizzle")
                    .and_then(|f| f.bytes().get(idx).copied())
                    .unwrap_or(idx as u8);
                let name = match raw {
                    0 => "POS_X",
                    1 => "POS_Y",
                    2 => "POS_Z",
                    3 => "NEG_X",
                    4 => "NEG_Y",
                    5 => "NEG_Z",
                    _ => match idx {
                        0 => "POS_X",
                        1 => "POS_Y",
                        _ => "POS_Z",
                    },
                };
                return Ok(json!(name));
            }
            (Kind::Scene, "render.bake.uv_layer") => {
                let name = system_group(v, "bake")
                    .and_then(|group| group_member(group, "uv_layer"))
                    .and_then(member_json)
                    .or_else(|| {
                        self.idprop_get(h, "bake")
                            .ok()
                            .and_then(|group| group.get("uv_layer").cloned())
                    })
                    .and_then(|val| val.as_str().map(str::to_owned))
                    .unwrap_or_default();
                return Ok(json!(name));
            }
            (
                Kind::Mesh,
                "active_uv_map_attribute"
                | "default_uv_map_attribute"
                | "active_color_attribute"
                | "default_color_attribute",
            ) => {
                let stored = if v.field(path).is_some() {
                    let p = v.ptr(path);
                    if p != 0 {
                        v.data(path)
                            .map(|b| {
                                let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                                String::from_utf8_lossy(&b[..end]).into_owned()
                            })
                            .unwrap_or_default()
                    } else {
                        v.string(path).to_owned()
                    }
                } else {
                    String::new()
                };
                return Ok(json!(stored));
            }
            (
                Kind::SoftBody,
                "use_goal" | "use_edges" | "use_stiff_quads" | "use_self_collision"
                | "use_face_collision" | "use_edge_collision" | "vertex_group_goal",
            ) => {
                let owner_v = self
                    .document()
                    .get(h.owner())
                    .ok_or_else(|| ShimError::removed("missing SoftBody owner"))?;
                let sf = owner_v.int("softflag");
                return Ok(match path {
                    "use_goal" => json!(sf & (1 << 1) != 0),
                    "use_edges" => json!(sf & (1 << 2) != 0),
                    "use_stiff_quads" => json!(sf & (1 << 3) != 0),
                    "use_self_collision" => json!(sf & (1 << 9) != 0),
                    "use_face_collision" => json!(sf & (1 << 10) != 0),
                    "use_edge_collision" => json!(sf & (1 << 11) != 0),
                    "vertex_group_goal" => {
                        let named = v.string("namedVG_Softgoal");
                        if !named.is_empty() {
                            json!(named)
                        } else {
                            let idx = v.int("vertgroup");
                            let owner_h = self.handle(Key::id(h.owner()))?;
                            let names = self.mesh_vertex_group_names(owner_h).unwrap_or_default();
                            json!(
                                (idx > 0)
                                    .then(|| names.get((idx - 1) as usize).cloned())
                                    .flatten()
                                    .unwrap_or_default()
                            )
                        }
                    }
                    _ => unreachable!(),
                });
            }
            (Kind::Node, _) if self.get_node_extra(h, path)?.is_some() => {
                return Ok(self.get_node_extra(h, path)?.unwrap());
            }
            (Kind::Constraint, _) if self.get_constraint_extra(v, path)?.is_some() => {
                return Ok(self.get_constraint_extra(v, path)?.unwrap());
            }
            (Kind::Modifier, _) if self.get_modifier_extra(h, v, path)?.is_some() => {
                return Ok(self.get_modifier_extra(h, v, path)?.unwrap());
            }
            _ => {}
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles.")
        {
            return self.get_scene_cycles(h, key);
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles_curves.")
        {
            return self.get_scene_cycles_curves(h, key);
        }
        if kind == Kind::Material
            && let Some(key) = path.strip_prefix("cycles.")
        {
            return self.get_material_cycles(h, key);
        }
        if path.starts_with("[\"") && path.ends_with("\"]") {
            return self.idprop_get(h, &serde_json::from_str::<[String; 1]>(path)?[0]);
        }
        let field =
            mapping(v, path).ok_or_else(|| ShimError::missing(format!("{}.{}", v.ty(), path)))?;
        Ok(match field {
            Number(k, ..) => json!(v.float(k)),
            Int(k, ..) => json!(v.int(k)),
            IntVector(keys) => json!(keys.iter().map(|k| v.int(k)).collect::<Vec<_>>()),
            Bit(k, mask) => json!(v.int(k) & mask != 0),
            InvBit(k, mask) => json!(v.int(k) & mask == 0),
            BoolBits(k, masks) => {
                let raw = v.int(k);
                json!(masks.iter().map(|&m| raw & m != 0).collect::<Vec<_>>())
            }
            FlagSet(k, items) => {
                let raw = v.int(k);
                json!(
                    items
                        .iter()
                        .filter(|(_, bit)| raw & *bit != 0)
                        .map(|(label, _)| *label)
                        .collect::<Vec<_>>()
                )
            }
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
            NodeLocation => json!(node_location(v)?),
            Color(keys) => json!(keys.iter().map(|k| v.float(k)).collect::<Vec<_>>()),
            Enum(k, items) => json!(
                items
                    .iter()
                    .find(|(_, id)| *id == v.int(k))
                    .ok_or_else(|| ShimError::value("invalid enum"))?
                    .0
            ),
            MaskedEnum(k, mask, items) => json!(
                items
                    .iter()
                    .find(|(_, id)| *id == (v.int(k) & mask))
                    .ok_or_else(|| ShimError::value("invalid enum"))?
                    .0
            ),
        })
    }
    pub fn set_json(&mut self, h: Handle, path: &str, value: Value) -> Result<()> {
        self.set_json_indexed(h, path, value, None)
    }

    pub(super) fn set_json_indexed(
        &mut self,
        h: Handle,
        path: &str,
        value: Value,
        index: Option<i32>,
    ) -> Result<()> {
        use Field::*;
        self.writable(h)?;
        self.check_driven_indexed(h, path, index)?;
        let kind = Kind::from_type(self.value(h)?.ty());
        if kind == Kind::Node && self.set_node_extra(h, path, &value)? {
            self.note_animated_write(h, path, -1);
            return Ok(());
        }
        if kind == Kind::Constraint && self.set_constraint_extra(h, path, &value)? {
            self.note_animated_write(h, path, -1);
            return Ok(());
        }
        if kind == Kind::Modifier && self.set_modifier_extra(h, path, &value)? {
            self.note_animated_write(h, path, -1);
            return Ok(());
        }
        let v = self.value(h)?;
        let has_use_nodes = v.field("use_nodes").is_some();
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
        if kind == Kind::Scene
            && matches!(
                path,
                "render.bake.normal_r" | "render.bake.normal_g" | "render.bake.normal_b"
            )
        {
            let text = string()?;
            let code: u8 = match text {
                "POS_X" => 0,
                "POS_Y" => 1,
                "POS_Z" => 2,
                "NEG_X" => 3,
                "NEG_Y" => 4,
                "NEG_Z" => 5,
                other => {
                    return Err(ShimError::value(format!(
                        "invalid normal swizzle '{other}' (expected POS_X, POS_Y, POS_Z, NEG_X, NEG_Y, or NEG_Z)"
                    )));
                }
            };
            let idx = match path {
                "render.bake.normal_r" => 0,
                "render.bake.normal_g" => 1,
                _ => 2,
            };
            self.writable(h)?;
            return self.edit(move |e| {
                let bytes = e.field(key, "r.bake.normal_swizzle")?;
                if bytes.len() <= idx {
                    return Err(ShimError::missing("r.bake.normal_swizzle"));
                }
                bytes[idx] = code;
                Ok(())
            });
        }
        if kind == Kind::Scene && path == "render.bake.uv_layer" {
            let text = string()?;
            return self.set_group_value(h, "bake", "uv_layer", json!(text));
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles.")
        {
            return self.set_scene_cycles(h, key, value);
        }
        if kind == Kind::Scene
            && let Some(key) = path.strip_prefix("cycles_curves.")
        {
            return self.set_scene_cycles_curves(h, key, value);
        }
        if kind == Kind::Material
            && let Some(key) = path.strip_prefix("cycles.")
        {
            return self.set_material_cycles(h, key, value);
        }
        if path.starts_with("[\"") && path.ends_with("\"]") {
            return self.idprop_set(h, &serde_json::from_str::<[String; 1]>(path)?[0], value);
        }
        match (kind, path) {
            (Kind::Bone, "head" | "tail" | "roll") => return Err(ShimError::read_only(path)),
            (Kind::Object, "matrix_world") => {
                let target = object_matrix(&value)?;
                let object = self.value(h)?;
                let parent_old = object.ptr("parent");
                let rotation_mode = if object.field("rotmode").is_some() {
                    object.int("rotmode") as i32
                } else {
                    1
                };
                let has_rot_axis = object.field("rotAxis").is_some()
                    && object.field("rotAngle").is_some();
                let scale_key = if object.field("scale").is_some() {
                    "scale"
                } else {
                    "size"
                };
                let parent_inverse = if parent_old != 0 && object.field("parentinv").is_some() {
                    let values = object.floats::<16>("parentinv");
                    if values == [0.0; 16] {
                        Mat4::IDENTITY
                    } else {
                        Mat4::from_cols_array(&values)
                    }
                } else {
                    Mat4::IDENTITY
                };
                let local = if parent_old != 0 {
                    let parent = self.handle(Key::id(parent_old))?;
                    let parent_world = self.get_json(parent, "matrix_world")?;
                    let parent_world = parse_flat_matrix(&parent_world)?;
                    let basis = parent_world * parent_inverse;
                    let determinant = basis.determinant();
                    if !determinant.is_finite() || determinant.abs() <= 1e-30 {
                        return Err(ShimError::value(
                            "matrix_world parent transform is not invertible",
                        ));
                    }
                    basis.inverse() * target
                } else {
                    target
                };
                if !local.is_finite() {
                    return Err(ShimError::value("non-finite transform value"));
                }
                let (location, scale, euler, quat, (axis, angle)) =
                    decompose_object_matrix(object, &local, rotation_mode, true)?;
                let key = h.key;
                return self.edit(move |e| {
                    e.floats(key, "loc", &location)?;
                    e.floats(key, scale_key, &scale)?;
                    match rotation_mode {
                        0 => e.floats(key, "quat", &[quat.w, quat.x, quat.y, quat.z])?,
                        -1 if has_rot_axis => {
                            e.floats(key, "rotAxis", &axis)?;
                            e.floats(key, "rotAngle", &[angle])?;
                        }
                        _ => e.floats(key, "rot", &euler)?,
                    }
                    Ok(())
                });
            }
            (Kind::Object, "matrix_local" | "matrix_basis") => {
                let target = object_matrix(&value)?;
                let object = self.value(h)?;
                let with_deltas = path == "matrix_local";
                let rotation_mode = if object.field("rotmode").is_some() {
                    object.int("rotmode") as i32
                } else {
                    1
                };
                let has_rot_axis =
                    object.field("rotAxis").is_some() && object.field("rotAngle").is_some();
                let scale_key = if object.field("scale").is_some() {
                    "scale"
                } else {
                    "size"
                };
                let local = if with_deltas
                    && object.ptr("parent") != 0
                    && object.field("parentinv").is_some()
                {
                    let values = object.floats::<16>("parentinv");
                    let pinv = if values == [0.0; 16] {
                        Mat4::IDENTITY
                    } else {
                        Mat4::from_cols_array(&values)
                    };
                    let det = pinv.determinant();
                    if !det.is_finite() || det.abs() <= 1e-30 {
                        return Err(ShimError::value(
                            "matrix_local parent inverse is not invertible",
                        ));
                    }
                    pinv.inverse() * target
                } else {
                    target
                };
                let (location, scale, euler, quat, (axis, angle)) =
                    decompose_object_matrix(object, &local, rotation_mode, with_deltas)?;
                let key = h.key;
                return self.edit(move |e| {
                    e.floats(key, "loc", &location)?;
                    e.floats(key, scale_key, &scale)?;
                    match rotation_mode {
                        0 => e.floats(key, "quat", &[quat.w, quat.x, quat.y, quat.z])?,
                        -1 if has_rot_axis => {
                            e.floats(key, "rotAxis", &axis)?;
                            e.floats(key, "rotAngle", &[angle])?;
                        }
                        _ => e.floats(key, "rot", &euler)?,
                    }
                    Ok(())
                });
            }
            (Kind::Object, "rotation_axis_angle") => {
                let values = vector(&value, 4)?;
                let key = h.key;
                return self.edit(move |e| {
                    e.floats(key, "rotAngle", &values[..1])?;
                    e.floats(key, "rotAxis", &values[1..])?;
                    Ok(())
                });
            }
            (Kind::Object, "instance_type") => {
                let bits = match string()? {
                    "NONE" => 0,
                    "VERTS" => 1 << 4,
                    "FACES" => 1 << 9,
                    "COLLECTION" => 1 << 8,
                    _ => return Err(ShimError::value("invalid enum")),
                };
                const MASK: i64 = (1 << 4) | (1 << 8) | (1 << 9) | (1 << 11);
                let next = (v.int("transflag") & !MASK) | bits;
                return self.edit(move |e| e.int(key, "transflag", next));
            }
            (Kind::Socket, "default_value") => {
                let data = v
                    .follow("default_value")
                    .ok_or_else(|| ShimError::missing("socket default value"))?;
                return match data.ty() {
                    "bNodeSocketValueFloat" => {
                        self.set_socket_float_indexed(h, number(&value)? as f32, index)
                    }
                    "bNodeSocketValueInt" => self.set_socket_int_indexed(
                        h,
                        value
                            .as_i64()
                            .and_then(|i| i32::try_from(i).ok())
                            .ok_or_else(|| ShimError::range("invalid integer"))?,
                        index,
                    ),
                    "bNodeSocketValueBoolean" => self.set_socket_bool_indexed(h, boolean()?, index),
                    "bNodeSocketValueVector" => self.set_socket_vector_indexed(
                        h,
                        vector(&value, 3)?.try_into().unwrap(),
                        index,
                    ),
                    "bNodeSocketValueRGBA" => self.set_socket_color_indexed(
                        h,
                        vector(&value, 4)?.try_into().unwrap(),
                        index,
                    ),
                    "bNodeSocketValueString" => self.set_socket_string_indexed(h, string()?, index),
                    _ => Err(ShimError::unsupported("unsupported socket value")),
                };
            }
            (_, "name") => {
                let name = string()?;
                let k = name_path(v);
                if name.is_empty() && k != "id.name" {
                    return Err(ShimError::value("empty name"));
                }
                let new = if k == "id.name" {
                    if !name.is_empty() && name == v.id_name() {
                        return Ok(());
                    }
                    let code = if kind.code().is_empty() {
                        v.string("id.name")
                            .get(..2)
                            .filter(|code| code.len() == 2)
                            .map(str::to_owned)
                            .ok_or_else(|| ShimError::value("expected a named ID"))?
                    } else {
                        kind.code().to_owned()
                    };
                    let lib_old = v.ptr("id.lib");
                    let unique =
                        unique_name_for_code(self.document(), &code, name, h.old(), lib_old)?;
                    if unique == v.id_name() {
                        return Ok(());
                    }
                    format!("{code}{unique}")
                } else if v.field(k).is_some()
                    && v.ptr(k) == 0
                    && matches!(
                        kind,
                        Kind::Node
                            | Kind::Bone
                            | Kind::Modifier
                            | Kind::Constraint
                            | Kind::Socket
                            | Kind::TimeMarker
                            | Kind::VertexGroup
                            | Kind::KeyBlock
                    )
                {
                    let mut unique = name.to_owned();
                    if let Some(existing) = self.child_sibling_names(h, v)? {
                        unique = unique_child_name(&unique, &existing);
                    }
                    unique
                } else {
                    return Err(ShimError::read_only(path));
                };
                return self.edit(|e| e.string(key, k, &new));
            }
            (Kind::Image, "filepath") => return self.set_image_filepath(h, string()?),
            (Kind::Text, "filepath") => return self.set_text_filepath(h, string()?),
            (Kind::Font, "filepath") => return self.set_font_filepath(h, string()?),
            (Kind::Volume, "filepath") => return self.set_volume_filepath(h, string()?),
            (
                Kind::Constraint,
                "subtarget" | "chain_count" | "iterations" | "pole_subtarget" | "pole_angle"
                | "use_tail",
            ) => {
                let data_old = v.ptr("data");
                let Some(data) = v.follow("data") else {
                    return Err(ShimError::read_only(path));
                };
                let data_ty = data.ty().to_owned();
                let has_sub = data.field("subtarget").is_some();
                let data_key = Key::data(h.owner(), data_old);
                match (data_ty.as_str(), path) {
                    (_, "subtarget") if has_sub => {
                        let s = string()?;
                        self.edit(move |e| e.string(data_key, "subtarget", s))?;
                    }
                    ("bKinematicConstraint", "chain_count") => {
                        let n = value
                            .as_i64()
                            .ok_or_else(|| ShimError::value("expected integer"))?;
                        if !(0..=255).contains(&n) {
                            return Err(ShimError::range(path));
                        }
                        self.edit(move |e| e.int(data_key, "rootbone", n))?;
                    }
                    ("bKinematicConstraint", "iterations") => {
                        let n = value
                            .as_i64()
                            .ok_or_else(|| ShimError::value("expected integer"))?;
                        if !(0..=10_000).contains(&n) {
                            return Err(ShimError::range(path));
                        }
                        self.edit(move |e| e.int(data_key, "iterations", n))?;
                    }
                    ("bKinematicConstraint", "pole_subtarget") => {
                        let s = string()?;
                        self.edit(move |e| e.string(data_key, "polesubtarget", s))?;
                    }
                    ("bKinematicConstraint", "pole_angle") => {
                        let n = number(&value)?;
                        self.edit(move |e| e.floats(data_key, "poleangle", &[n as f32]))?;
                    }
                    ("bKinematicConstraint", "use_tail") => {
                        let b = boolean()?;
                        self.edit(move |e| {
                            let old = e.value(data_key)?.int("flag");
                            e.int(data_key, "flag", if b { old | 1 } else { old & !1 })
                        })?;
                    }
                    _ => return Err(ShimError::read_only(path)),
                }
                self.note_animated_write(h, path, -1);
                return Ok(());
            }
            (Kind::Material | Kind::World | Kind::Scene, "use_nodes") => {
                let enabled = boolean()?;
                if enabled && kind == Kind::Material {
                    return self.enable_nodes(h);
                }
                if enabled && kind == Kind::World {
                    return self.enable_world_nodes(h);
                }
                if enabled && kind == Kind::Scene {
                    return self.enable_scene_compositor(h);
                }
                if has_use_nodes {
                    let flag = if enabled { 1 } else { 0 };
                    self.edit(move |e| e.int(key, "use_nodes", flag))?;
                }
                return Ok(());
            }
            (Kind::ShapeKey, "use_relative") => {
                let b = boolean()?;
                return self.edit(move |e| e.int(key, "type", i64::from(b)));
            }
            (Kind::Object, "active_shape_key_index") => {
                let n = value
                    .as_i64()
                    .ok_or_else(|| ShimError::value("expected integer"))?;
                if n < 0 {
                    return Err(ShimError::range(path));
                }
                return self.edit(move |e| e.int(key, "shapenr", n + 1));
            }
            (
                Kind::Mesh,
                "active_uv_map_attribute"
                | "default_uv_map_attribute"
                | "active_color_attribute"
                | "default_color_attribute",
            ) => {
                let text = string()?.to_owned();
                let owner = h.old();
                let field_name = path.to_owned();
                return self.edit(move |e| {
                    let dna = e.file.dna();
                    let sdna = dna.find("Mesh").ok_or_else(|| ShimError::missing("Mesh"))?;
                    let Some(f) = dna.field(sdna, &field_name) else {
                        return Ok(());
                    };
                    if f.pointer {
                        if text.is_empty() {
                            e.ptr(key, &field_name, 0)?;
                        } else {
                            let mut cstr = text.into_bytes();
                            cstr.push(0);
                            let raw = e.raw(owner, &cstr)?;
                            e.ptr(key, &field_name, raw.old)?;
                        }
                    } else {
                        e.string(key, &field_name, &text)?;
                    }
                    Ok(())
                });
            }
            (
                Kind::SoftBody,
                "use_goal" | "use_edges" | "use_stiff_quads" | "use_self_collision"
                | "use_face_collision" | "use_edge_collision" | "vertex_group_goal",
            ) => {
                let ob_key = Key::id(h.owner());
                if path == "vertex_group_goal" {
                    let name = string()?.to_owned();
                    let owner_h = self.handle(ob_key)?;
                    let names = self.mesh_vertex_group_names(owner_h).unwrap_or_default();
                    let idx = if name.is_empty() {
                        0
                    } else {
                        names
                            .iter()
                            .position(|g| g == &name)
                            .map_or(0, |i| (i + 1) as i64)
                    };
                    return self.edit(move |e| {
                        e.string(key, "namedVG_Softgoal", &name)?;
                        e.int(key, "vertgroup", idx)
                    });
                }
                let b = boolean()?;
                let bit = match path {
                    "use_goal" => 1 << 1,
                    "use_edges" => 1 << 2,
                    "use_stiff_quads" => 1 << 3,
                    "use_self_collision" => 1 << 9,
                    "use_face_collision" => 1 << 10,
                    "use_edge_collision" => 1 << 11,
                    _ => unreachable!(),
                };
                return self.edit(move |e| {
                    let old = e.value(ob_key)?.int("softflag");
                    e.int(ob_key, "softflag", if b { old | bit } else { old & !bit })
                });
            }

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
            NodeLocation => {
                let values = vector(&value, 2)?;
                let (has_location, has_locx, has_locy) = {
                    let record = e.value(key)?;
                    (
                        record.field("location").is_some(),
                        record.field("locx").is_some(),
                        record.field("locy").is_some(),
                    )
                };
                if !has_location && !(has_locx && has_locy) {
                    return Err(ShimError::missing("bNode.location"));
                }
                if has_location {
                    e.floats(key, "location", &values)?;
                }
                if has_locx && has_locy {
                    e.floats(key, "locx", &values[..1])?;
                    e.floats(key, "locy", &values[1..2])?;
                }
                Ok(())
            }
            Color(keys) => {
                for (&k, n) in keys.iter().zip(vector(&value, keys.len())?) {
                    if n < 0. || (k == "a" && n > 1.) {
                        return Err(ShimError::range(path));
                    }
                    e.floats(key, k, &[n])?;
                }
                Ok(())
            }
            IntVector(keys) => {
                let arr = value
                    .as_array()
                    .filter(|a| a.len() == keys.len())
                    .ok_or_else(|| ShimError::value(format!("expected {} integers", keys.len())))?;
                for (&k, item) in keys.iter().zip(arr) {
                    let n = item
                        .as_i64()
                        .ok_or_else(|| ShimError::value("expected integer"))?;
                    e.int(key, k, n)?;
                }
                Ok(())
            }
            Bit(k, mask) => {
                let old = e.value(key)?.int(k);
                e.int(key, k, if boolean()? { old | mask } else { old & !mask })
            }
            InvBit(k, mask) => {
                let old = e.value(key)?.int(k);
                e.int(key, k, if boolean()? { old & !mask } else { old | mask })
            }
            BoolBits(k, masks) => {
                let arr = value
                    .as_array()
                    .filter(|a| a.len() == masks.len())
                    .ok_or_else(|| {
                        ShimError::value(format!("expected {} booleans", masks.len()))
                    })?;
                let mut cur = e.value(key)?.int(k);
                for (&m, item) in masks.iter().zip(arr) {
                    let b = item
                        .as_bool()
                        .ok_or_else(|| ShimError::value("expected boolean"))?;
                    if b {
                        cur |= m;
                    } else {
                        cur &= !m;
                    }
                }
                e.int(key, k, cur)
            }
            FlagSet(k, items) => {
                let arr = value
                    .as_array()
                    .ok_or_else(|| ShimError::value("expected an array of enum flag strings"))?;
                let mut mask = 0i64;
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| ShimError::value("expected enum flag string"))?;
                    let bit = items
                        .iter()
                        .find(|(label, _)| *label == s)
                        .ok_or_else(|| ShimError::value(path))?
                        .1;
                    mask |= bit;
                }
                e.int(key, k, mask)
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
            MaskedEnum(k, mask, items) => {
                let s = string()?;
                let bits = items
                    .iter()
                    .find(|(label, _)| *label == s)
                    .ok_or_else(|| ShimError::value(path))?
                    .1;
                let old = e.value(key)?.int(k);
                e.int(key, k, (old & !mask) | (bits & mask))
            }
        })?;
        self.note_animated_write(h, path, -1);
        Ok(())
    }
    /// What Cycles setting `key` of a scene is stored as, where the renderer reads it: the
    /// scene's system properties when they hold the add-on's group, else its custom
    /// properties. `None` for a setting that was never stored.
    pub fn scene_cycles_setting(&self, scene: Handle, key: &str) -> Result<Option<Value>> {
        let id = self.value(scene)?;
        if let Some(group) = system_group(id, "cycles") {
            return Ok(group_member(group, key).and_then(member_json));
        }
        Ok(self
            .idprop_get(scene, "cycles")
            .ok()
            .and_then(|group| group.get(key).cloned()))
    }

    /// Whether `key` is a non-pointer scalar or enum property of Blender's
    /// `CyclesRenderSettings`.
    pub fn is_scene_cycles_property(key: &str) -> bool {
        key == "samples"
            || CYCLES_BOOLS.iter().any(|(name, _)| *name == key)
            || CYCLES_INTS.iter().any(|(name, _)| *name == key)
            || CYCLES_FLOATS.iter().any(|(name, _)| *name == key)
            || cycles_enum_spec(key).is_some()
    }

    fn get_scene_cycles(&self, scene: Handle, key: &str) -> Result<Value> {
        let raw = self.scene_cycles_setting(scene, key)?;
        let raw = raw.as_ref();
        if key == "samples" {
            return Ok(json!(cycles_int(raw).unwrap_or(4096)));
        }
        if key == "denoising_use_gpu"
            && let Some(ov) = self.doc.denoise_use_gpu_override
        {
            return Ok(json!(ov));
        }
        if let Some(&(_, default)) = CYCLES_BOOLS.iter().find(|(name, _)| *name == key) {
            return Ok(json!(cycles_bool(raw, default)));
        }
        if key == "use_osl" {
            return Ok(json!(cycles_bool(raw, false)));
        }
        if let Some(&(_, default)) = CYCLES_INTS.iter().find(|(name, _)| *name == key) {
            return Ok(json!(cycles_int(raw).unwrap_or(default)));
        }
        if let Some(&(_, default)) = CYCLES_FLOATS.iter().find(|(name, _)| *name == key) {
            return Ok(json!(cycles_float(raw).unwrap_or(default)));
        }
        if let Some((items, default)) = cycles_enum_spec(key) {
            return Ok(json!(cycles_enum_get(raw, items, default)));
        }
        raw.cloned()
            .ok_or_else(|| ShimError::missing(format!("Scene.cycles.{key}")))
    }

    fn set_scene_cycles(&mut self, scene: Handle, key: &str, value: Value) -> Result<()> {
        let stored = if key == "samples" {
            let n = value
                .as_i64()
                .ok_or_else(|| ShimError::value("cycles.samples expects integer"))?;
            if !(1..=16_777_216).contains(&n) {
                return Err(ShimError::range("cycles.samples"));
            }
            json!(n)
        } else if let Some((items, _)) = cycles_enum_spec(key) {
            cycles_enum_store(key, &value, items)?
        } else if CYCLES_BOOLS.iter().any(|(name, _)| *name == key) || key == "use_osl" {
            let b = value
                .as_bool()
                .ok_or_else(|| ShimError::value(format!("cycles.{key} expects boolean")))?;
            json!(i64::from(b))
        } else if key == "tile_size" {
            let n = value
                .as_i64()
                .ok_or_else(|| ShimError::value("cycles.tile_size expects integer"))?;
            if !(8..=8192).contains(&n) {
                return Err(ShimError::range("cycles.tile_size"));
            }
            json!(n)
        } else if key == "adaptive_threshold" {
            let n = value
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| ShimError::value("cycles.adaptive_threshold expects number"))?;
            if !(0.0..=1.0).contains(&n) {
                return Err(ShimError::range("cycles.adaptive_threshold"));
            }
            json!(n)
        } else if key == "adaptive_min_samples" {
            let n = value
                .as_i64()
                .ok_or_else(|| ShimError::value("cycles.adaptive_min_samples expects integer"))?;
            if !(0..=16_777_216).contains(&n) {
                return Err(ShimError::range("cycles.adaptive_min_samples"));
            }
            json!(n)
        } else {
            value
        };
        if key == "denoising_use_gpu" {
            self.with_preserved_plan_rev(|eng| eng.set_group_value(scene, "cycles", key, stored))
        } else {
            self.set_group_value(scene, "cycles", key, stored)
        }
    }

    /// What a Cycles material setting `key` is stored as, in the material's system
    /// properties when it has the add-on's group, else among its custom properties.
    pub fn material_cycles_setting(&self, material: Handle, key: &str) -> Result<Option<Value>> {
        let id = self.value(material)?;
        if let Some(group) = system_group(id, "cycles") {
            return Ok(group_member(group, key).and_then(member_json));
        }
        Ok(self
            .idprop_get(material, "cycles")
            .ok()
            .and_then(|group| group.get(key).cloned()))
    }

    /// Whether `key` is a non-pointer scalar or enum property of Cycles'
    /// `CyclesMaterialSettings`.
    pub fn is_material_cycles_property(key: &str) -> bool {
        matches!(
            key,
            "name"
                | "emission_sampling"
                | "use_bump_map_correction"
                | "displacement_method"
                | "volume_sampling"
                | "volume_interpolation"
                | "volume_step_rate"
        )
    }

    fn get_material_cycles(&self, material: Handle, key: &str) -> Result<Value> {
        let raw = self.material_cycles_setting(material, key)?;
        let raw = raw.as_ref();
        Ok(match key {
            "name" => json!(raw.and_then(Value::as_str).unwrap_or("")),
            "emission_sampling" => json!(cycles_enum_get(
                raw,
                MATERIAL_CYCLES_EMISSION_SAMPLING,
                "AUTO"
            )),
            "use_bump_map_correction" => json!(cycles_bool(raw, true)),
            "displacement_method" => {
                json!(cycles_enum_get(raw, MATERIAL_CYCLES_DISPLACEMENT, "BUMP"))
            }
            "volume_sampling" => json!(cycles_enum_get(
                raw,
                MATERIAL_CYCLES_VOLUME_SAMPLING,
                "MULTIPLE_IMPORTANCE"
            )),
            "volume_interpolation" => json!(cycles_enum_get(
                raw,
                MATERIAL_CYCLES_VOLUME_INTERPOLATION,
                "LINEAR"
            )),
            "volume_step_rate" => json!(cycles_float(raw).unwrap_or(1.0)),
            other => return Err(ShimError::missing(format!("Material.cycles.{other}"))),
        })
    }

    fn set_material_cycles(&mut self, material: Handle, key: &str, value: Value) -> Result<()> {
        let stored = match key {
            "name" => {
                let text = value
                    .as_str()
                    .filter(|text| !text.contains(' '))
                    .ok_or_else(|| ShimError::value("cycles.name expects string"))?;
                json!(text)
            }
            "emission_sampling" => cycles_enum_store(
                "emission_sampling",
                &value,
                MATERIAL_CYCLES_EMISSION_SAMPLING,
            )?,
            "use_bump_map_correction" => {
                let flag = value.as_bool().ok_or_else(|| {
                    ShimError::value("cycles.use_bump_map_correction expects boolean")
                })?;
                json!(i64::from(flag))
            }
            "displacement_method" => cycles_enum_store(
                "displacement_method",
                &value,
                MATERIAL_CYCLES_DISPLACEMENT,
            )?,
            "volume_sampling" => cycles_enum_store(
                "volume_sampling",
                &value,
                MATERIAL_CYCLES_VOLUME_SAMPLING,
            )?,
            "volume_interpolation" => cycles_enum_store(
                "volume_interpolation",
                &value,
                MATERIAL_CYCLES_VOLUME_INTERPOLATION,
            )?,
            "volume_step_rate" => {
                let rate = value
                    .as_f64()
                    .filter(|rate| rate.is_finite())
                    .ok_or_else(|| ShimError::value("cycles.volume_step_rate expects number"))?;
                if !(0.001..=1000.0).contains(&rate) {
                    return Err(ShimError::range("cycles.volume_step_rate"));
                }
                json!(rate)
            }
            other => return Err(ShimError::read_only(format!("Material.cycles.{other}"))),
        };
        self.set_group_value(material, "cycles", key, stored)
    }

    /// Writes one member of a settings property group that an ID holds in its system
    /// properties, or among its custom properties when it has no such system group.
    fn set_group_value(
        &mut self,
        id: Handle,
        group_name: &str,
        key: &str,
        stored: Value,
    ) -> Result<()> {
        if system_group(self.value(id)?, group_name).is_none() {
            let mut group = self
                .idprop_get(id, group_name)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            group.insert(key.to_owned(), stored);
            return self.idprop_set(id, group_name, Value::Object(group));
        }
        // A copy of the group among the custom properties, from before the settings moved,
        // is kept in step: nothing reads two answers for one setting.
        let copy = self
            .idprop_get(id, group_name)
            .ok()
            .and_then(|v| v.as_object().cloned());
        let Some(mut copy) = copy else {
            return self.set_system_property(id, group_name, key, &stored);
        };
        copy.insert(key.to_owned(), stored.clone());
        self.transaction(|staged| {
            staged.set_system_property(id, group_name, key, &stored)?;
            staged.idprop_set(id, group_name, Value::Object(copy))
        })
    }

    /// Sets member `key` of group `group_name` in a scene's system properties, in place when
    /// the member exists.
    fn set_system_property(
        &mut self,
        id: Handle,
        group_name: &str,
        key: &str,
        value: &Value,
    ) -> Result<()> {
        self.writable(id)?;
        let what = format!("{group_name}.{key}");
        if key.is_empty() || key.contains('\0') {
            return Err(ShimError::value(format!("invalid setting name '{key}'")));
        }
        let owner = id.owner();
        let (group, member, text) = {
            let group = system_group(self.value(id)?, group_name)
                .ok_or_else(|| ShimError::missing(format!("ID.{group_name}")))?;
            let member = group_member(group, key);
            if let Some(member) = member
                && !matches!(
                    member.int("type"),
                    IDP_STRING | IDP_INT | IDP_FLOAT | IDP_DOUBLE | IDP_BOOLEAN
                )
            {
                return Err(ShimError::value(format!(
                    "{what} holds a group or an array, which cannot be set to one value"
                )));
            }
            (
                Key::data(owner, group.old()),
                member.map(|member| (Key::data(owner, member.old()), member.int("type"))),
                member
                    .filter(|member| member.int("type") == IDP_STRING)
                    .map_or(0, |member| member.ptr("data.pointer")),
            )
        };
        let stored = stored(value, member.map(|(_, ty)| ty), &what)?;
        self.edit(|e| {
            let item = match member {
                Some((item, _)) => {
                    // The text of a string is a block of its own.
                    if text != 0 && e.bytes(Key::data(owner, text)).is_ok() {
                        e.delete(Key::data(owner, text))?;
                    }
                    item
                }
                None => {
                    let item = e.add(owner, "IDProperty", 1)?;
                    e.string(item, "name", key)?;
                    e.push(group, "data.group", item)?;
                    let members = e.value(group)?.int("len");
                    e.int(group, "len", members + 1)?;
                    item
                }
            };
            e.int(item, "type", stored.ty())?;
            for (field, cleared) in [("subtype", 0), ("len", 0), ("totallen", 0)] {
                e.int(item, field, cleared)?;
            }
            e.ptr(item, "data.pointer", 0)?;
            e.int(item, "data.val", 0)?;
            e.int(item, "data.val2", 0)?;
            match stored {
                Stored::Int(n) => e.int(item, "data.val", i64::from(n))?,
                Stored::Bool(flag) => e.int(item, "data.val", i64::from(flag))?,
                Stored::Float(f) => e.floats(item, "data.val", &[f])?,
                Stored::Double(f) => {
                    let endian = e.file.header().endian;
                    let bits = f.to_bits();
                    let (first, second) = match endian {
                        ba_data_abi::blend::Endian::Little => (bits as u32, (bits >> 32) as u32),
                        ba_data_abi::blend::Endian::Big => ((bits >> 32) as u32, bits as u32),
                    };
                    e.int(item, "data.val", i64::from(first))?;
                    e.int(item, "data.val2", i64::from(second))?;
                }
                Stored::Text(text) => {
                    let mut bytes = text.as_bytes().to_vec();
                    bytes.push(0);
                    let length = i64::try_from(bytes.len())
                        .map_err(|_| ShimError::range(format!("{what} is too long")))?;
                    let block = e.raw(owner, &bytes)?;
                    e.ptr(item, "data.pointer", block.old)?;
                    e.int(item, "len", length)?;
                    e.int(item, "totallen", length)?;
                    e.int(item, "subtype", IDP_STRING_UTF8)?;
                }
            }
            Ok(())
        })?;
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

    fn get_scene_cycles_curves(&self, scene: Handle, key: &str) -> Result<Value> {
        let id = self.value(scene)?;
        let raw = if let Some(group) = system_group(id, "cycles_curves") {
            group_member(group, key).and_then(member_json)
        } else {
            self.idprop_get(scene, "cycles_curves")
                .ok()
                .and_then(|g| g.get(key).cloned())
        };
        match key {
            "shape" => Ok(json!(cycles_enum_get(
                raw.as_ref(),
                CYCLES_CURVE_SHAPE,
                "RIBBONS"
            ))),
            "subdivisions" => Ok(json!(cycles_int(raw.as_ref()).unwrap_or(2))),
            other => Err(ShimError::missing(format!("Scene.cycles_curves.{other}"))),
        }
    }

    fn set_scene_cycles_curves(&mut self, scene: Handle, key: &str, value: Value) -> Result<()> {
        let stored = match key {
            "shape" => match &value {
                Value::String(s) => match s.as_str() {
                    "RIBBONS" => json!(0),
                    "THICK" => json!(1),
                    "THICK_LINEAR" => json!(2),
                    _ => {
                        return Err(ShimError::value(format!(
                            "invalid cycles_curves.shape '{s}'"
                        )));
                    }
                },
                Value::Number(_) => value,
                _ => {
                    return Err(ShimError::value(
                        "cycles_curves.shape expects RIBBONS, THICK or THICK_LINEAR",
                    ));
                }
            },
            "subdivisions" => {
                let n = value.as_i64().ok_or_else(|| {
                    ShimError::value("cycles_curves.subdivisions expects integer")
                })?;
                if !(0..=24).contains(&n) {
                    return Err(ShimError::range("cycles_curves.subdivisions"));
                }
                json!(n)
            }
            _ => return Err(ShimError::read_only(format!("cycles_curves.{key}"))),
        };
        self.set_group_value(scene, "cycles_curves", key, stored)
    }

    fn get_node_extra(&self, h: Handle, path: &str) -> Result<Option<Value>> {
        let v = self.value(h)?;
        let idname = v.string("idname");
        match (idname, path) {
            (_, "select") => Ok(Some(json!(v.int("flag") & 1 != 0))),
            (_, "hide") => Ok(Some(json!(v.int("flag") & (1 << 3) != 0))),
            ("ShaderNodeAttribute", "attribute_name") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("name"))
            ))),
            ("ShaderNodeAttribute", "attribute_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("type"));
                let name = match code {
                    1 => "OBJECT",
                    2 => "INSTANCER",
                    3 => "VIEW_LAYER",
                    4 => "LIGHT",
                    _ => "GEOMETRY",
                };
                Ok(Some(json!(name)))
            }
            ("ShaderNodeVertexColor", "layer_name" | "attribute_name") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("layer_name"))
            ))),
            ("ShaderNodeUVMap", "uv_map") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("uv_map"))
            ))),
            ("ShaderNodeUVMap", "from_instancer") => Ok(Some(json!(v.int("custom1") & 1 != 0))),
            (_, "texture_mapping.translation") => {
                let Some(st) = v.follow("storage") else {
                    return Ok(None);
                };
                if st.field("base.tex_mapping.loc").is_none() {
                    return Ok(None);
                }
                Ok(Some(json!(st.floats::<3>("base.tex_mapping.loc"))))
            }
            (_, "texture_mapping.rotation") => {
                let Some(st) = v.follow("storage") else {
                    return Ok(None);
                };
                if st.field("base.tex_mapping.rot").is_none() {
                    return Ok(None);
                }
                Ok(Some(json!(st.floats::<3>("base.tex_mapping.rot"))))
            }
            (_, "texture_mapping.scale") => {
                let Some(st) = v.follow("storage") else {
                    return Ok(None);
                };
                if st.field("base.tex_mapping.size").is_none() {
                    return Ok(None);
                }
                Ok(Some(json!(st.floats::<3>("base.tex_mapping.size"))))
            }
            ("ShaderNodeTexImage", "interpolation") => {
                let code = v.follow("storage").map_or(0, |s| s.int("interpolation"));
                Ok(Some(json!(match code {
                    1 => "Closest",
                    2 => "Cubic",
                    3 => "Smart",
                    _ => "Linear",
                })))
            }
            ("ShaderNodeTexImage", "extension") => {
                let code = v.follow("storage").map_or(0, |s| s.int("extension"));
                Ok(Some(json!(match code {
                    1 => "EXTEND",
                    2 => "CLIP",
                    3 => "MIRROR",
                    _ => "REPEAT",
                })))
            }
            ("ShaderNodeTexImage", "projection") => {
                let code = v.follow("storage").map_or(0, |s| s.int("projection"));
                Ok(Some(json!(match code {
                    1 => "BOX",
                    2 => "SPHERE",
                    3 => "TUBE",
                    _ => "FLAT",
                })))
            }
            ("CompositorNodeGlare", "glare_type") => {
                let code = v.follow("storage").map_or(2, |s| s.int("type"));
                Ok(Some(json!(match code {
                    0 => "GHOSTS",
                    1 => "STREAKS",
                    3 => "SIMPLE_STAR",
                    4 => "BLOOM",
                    _ => "FOG_GLOW",
                })))
            }
            ("CompositorNodeGlare", "quality") => {
                let code = v.follow("storage").map_or(1, |s| s.int("quality"));
                Ok(Some(json!(match code {
                    0 => "HIGH",
                    2 => "LOW",
                    _ => "MEDIUM",
                })))
            }
            ("CompositorNodeGlare", "threshold") => Ok(Some(json!(
                v.follow("storage").map_or(1.0, |s| s.float("threshold"))
            ))),
            ("CompositorNodeGlare", "size") => Ok(Some(json!(
                v.follow("storage").map_or(8, |s| s.int("size"))
            ))),
            ("CompositorNodeGlare", "mix") => Ok(Some(json!(
                v.follow("storage").map_or(0.0, |s| s.float("mix"))
            ))),
            ("ShaderNodeBsdfPrincipled", "distribution") => Ok(Some(json!(match v.int("custom1") {
                2 => "GGX",
                _ => "MULTI_GGX",
            }))),
            ("ShaderNodeBsdfPrincipled", "subsurface_method") => {
                Ok(Some(json!(match v.int("custom2") {
                    3 => "BURLEY",
                    4 => "RANDOM_WALK_LEGACY",
                    5 => "RANDOM_WALK_SKIN",
                    _ => "RANDOM_WALK",
                })))
            }
            ("ShaderNodeBsdfRefraction", "distribution") => {
                Ok(Some(json!(match v.int("custom1") {
                    2 => "GGX",
                    _ => "BECKMANN",
                })))
            }
            ("ShaderNodeBsdfAnisotropic" | "ShaderNodeBsdfGlossy", "distribution") => {
                Ok(Some(json!(match v.int("custom1") {
                    0 => "BECKMANN",
                    2 => "GGX",
                    3 => "ASHIKHMIN_SHIRLEY",
                    _ => "MULTI_GGX",
                })))
            }
            ("ShaderNodeBsdfGlass", "distribution") => {
                Ok(Some(json!(match v.int("custom1") {
                    0 => "BECKMANN",
                    2 => "GGX",
                    _ => "MULTI_GGX",
                })))
            }
            ("ShaderNodeMapRange", "clamp") => Ok(Some(json!(
                v.follow("storage").is_none_or(|s| s.int("clamp") != 0)
            ))),
            ("ShaderNodeMapRange", "interpolation_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("interpolation_type"));
                Ok(Some(json!(match code {
                    1 => "STEPPED",
                    2 => "SMOOTHSTEP",
                    3 => "SMOOTHERSTEP",
                    _ => "LINEAR",
                })))
            }
            ("ShaderNodeMapRange", "data_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("data_type"));
                Ok(Some(json!(if code == 48 {
                    "FLOAT_VECTOR"
                } else {
                    "FLOAT"
                })))
            }
            ("ShaderNodeMath", "operation") => Ok(Some(json!(
                SHADER_MATH_OPS
                    .iter()
                    .find(|&&(_, id)| id == v.int("custom1"))
                    .map_or("ADD", |&(label, _)| label)
            ))),
            ("ShaderNodeMath", "use_clamp") => Ok(Some(json!(v.int("custom2") != 0))),
            ("ShaderNodeVectorMath", "operation") => Ok(Some(json!(
                SHADER_VECTOR_MATH_OPS
                    .iter()
                    .find(|&&(_, id)| id == v.int("custom1"))
                    .map_or("ADD", |&(label, _)| label)
            ))),
            ("ShaderNodeMixRGB", "blend_type") => Ok(Some(json!(
                SHADER_MIX_BLEND_TYPES
                    .iter()
                    .find(|&&(_, id)| id == v.int("custom1"))
                    .map_or("MIX", |&(label, _)| label)
            ))),
            ("ShaderNodeMixRGB", "use_clamp") => Ok(Some(json!(v.int("custom2") & 2 != 0))),
            ("ShaderNodeBsdfHairPrincipled", "model") => {
                let code = v.follow("storage").map_or(0, |s| s.int("model"));
                Ok(Some(json!(if code == 1 { "HUANG" } else { "CHIANG" })))
            }
            ("ShaderNodeBsdfHairPrincipled", "parametrization") => {
                let code = v.follow("storage").map_or(0, |s| s.int("parametrization"));
                Ok(Some(json!(match code {
                    1 => "MELANIN",
                    2 => "ABSORPTION",
                    _ => "COLOR",
                })))
            }
            ("ShaderNodeTexNoise", "noise_dimensions") => {
                let code = v.follow("storage").map_or(3, |s| s.int("dimensions"));
                Ok(Some(json!(match code {
                    1 => "1D",
                    2 => "2D",
                    4 => "4D",
                    _ => "3D",
                })))
            }
            ("ShaderNodeTexNoise", "noise_type") => {
                let code = v.follow("storage").map_or(1, |s| s.int("type"));
                Ok(Some(json!(match code {
                    0 => "MULTIFRACTAL",
                    2 => "HYBRID_MULTIFRACTAL",
                    3 => "RIDGED_MULTIFRACTAL",
                    4 => "HETERO_TERRAIN",
                    _ => "FBM",
                })))
            }
            ("ShaderNodeTexNoise", "normalize") => Ok(Some(json!(
                v.follow("storage").is_none_or(|s| s.int("normalize") != 0)
            ))),
            ("ShaderNodeMix", "data_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("data_type"));
                Ok(Some(json!(match code {
                    1 => "VECTOR",
                    2 => "RGBA",
                    16 => "ROTATION",
                    _ => "FLOAT",
                })))
            }
            ("ShaderNodeMix", "blend_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("blend_type"));
                Ok(Some(json!(
                    SHADER_MIX_BLEND_TYPES
                        .iter()
                        .find(|&&(_, id)| id == code)
                        .map_or("MIX", |&(label, _)| label)
                )))
            }
            ("ShaderNodeMix", "factor_mode") => {
                let code = v.follow("storage").map_or(0, |s| s.int("factor_mode"));
                Ok(Some(json!(if code == 1 { "NON_UNIFORM" } else { "UNIFORM" })))
            }
            ("ShaderNodeMix", "clamp_factor") => Ok(Some(json!(
                v.follow("storage").is_none_or(|s| s.int("clamp_factor") != 0)
            ))),
            ("ShaderNodeMix", "clamp_result") => Ok(Some(json!(
                v.follow("storage").is_some_and(|s| s.int("clamp_result") != 0)
            ))),
            ("ShaderNodeNormalMap", "space") => {
                let code = v.follow("storage").map_or(0, |s| s.int("space"));
                Ok(Some(json!(match code {
                    1 => "OBJECT",
                    2 => "WORLD",
                    3 => "BLENDER_OBJECT",
                    4 => "BLENDER_WORLD",
                    _ => "TANGENT",
                })))
            }
            ("ShaderNodeNormalMap", "uv_map") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("uv_map"))
            ))),
            ("ShaderNodeNormalMap", "convention") => {
                let code = v.follow("storage").map_or(0, |s| s.int("convention"));
                Ok(Some(json!(if code == 1 { "DIRECTX" } else { "OPENGL" })))
            }
            ("ShaderNodeNormalMap", "base") => {
                let code = v.follow("storage").map_or(1, |s| s.int("base"));
                Ok(Some(json!(if code == 0 { "ORIGINAL" } else { "DISPLACED" })))
            }
            ("ShaderNodeBump", "invert") => Ok(Some(json!(v.int("custom1") != 0))),
            ("ShaderNodeMapping", "vector_type") => Ok(Some(json!(match v.int("custom1") {
                1 => "TEXTURE",
                2 => "VECTOR",
                3 => "NORMAL",
                _ => "POINT",
            }))),
            ("ShaderNodeDisplacement" | "ShaderNodeVectorDisplacement", "space") => {
                Ok(Some(json!(match v.int("custom1") {
                    1 => "WORLD",
                    2 => "TANGENT",
                    _ => "OBJECT",
                })))
            }
            ("ShaderNodeSeparateColor" | "ShaderNodeCombineColor", "mode") => {
                let code = v.follow("storage").map_or_else(|| v.int("custom1"), |s| s.int("mode"));
                Ok(Some(json!(match code {
                    1 => "HSV",
                    2 => "HSL",
                    _ => "RGB",
                })))
            }
            ("ShaderNodeClamp", "clamp_type") => Ok(Some(json!(if v.int("custom1") == 1 {
                "RANGE"
            } else {
                "MINMAX"
            }))),
            ("ShaderNodeVectorRotate", "rotation_type") => Ok(Some(json!(match v.int("custom1") {
                1 => "X_AXIS",
                2 => "Y_AXIS",
                3 => "Z_AXIS",
                4 => "EULER_XYZ",
                _ => "AXIS_ANGLE",
            }))),
            ("ShaderNodeVectorRotate", "invert") => Ok(Some(json!(v.int("custom2") != 0))),
            ("ShaderNodeVectorTransform", "vector_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("type"));
                Ok(Some(json!(match code {
                    1 => "POINT",
                    2 => "NORMAL",
                    _ => "VECTOR",
                })))
            }
            ("ShaderNodeVectorTransform", "convert_from") => {
                let code = v.follow("storage").map_or(0, |s| s.int("convert_from"));
                Ok(Some(json!(match code {
                    1 => "OBJECT",
                    2 => "CAMERA",
                    _ => "WORLD",
                })))
            }
            ("ShaderNodeVectorTransform", "convert_to") => {
                let code = v.follow("storage").map_or(1, |s| s.int("convert_to"));
                Ok(Some(json!(match code {
                    0 => "WORLD",
                    2 => "CAMERA",
                    _ => "OBJECT",
                })))
            }
            ("ShaderNodeTexVoronoi", "voronoi_dimensions") => {
                let code = v.follow("storage").map_or(3, |s| s.int("dimensions"));
                Ok(Some(json!(match code {
                    1 => "1D",
                    2 => "2D",
                    4 => "4D",
                    _ => "3D",
                })))
            }
            ("ShaderNodeTexVoronoi", "feature") => {
                let code = v.follow("storage").map_or(0, |s| s.int("feature"));
                Ok(Some(json!(match code {
                    1 => "F2",
                    2 => "SMOOTH_F1",
                    3 => "DISTANCE_TO_EDGE",
                    4 => "N_SPHERE_RADIUS",
                    _ => "F1",
                })))
            }
            ("ShaderNodeTexVoronoi", "distance") => {
                let code = v.follow("storage").map_or(0, |s| s.int("distance"));
                Ok(Some(json!(match code {
                    1 => "MANHATTAN",
                    2 => "CHEBYCHEV",
                    3 => "MINKOWSKI",
                    _ => "EUCLIDEAN",
                })))
            }
            ("ShaderNodeTexVoronoi", "normalize") => Ok(Some(json!(
                v.follow("storage").is_some_and(|s| s.int("normalize") != 0)
            ))),
            ("ShaderNodeTexWave", "wave_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("wave_type"));
                Ok(Some(json!(if code == 1 { "RINGS" } else { "BANDS" })))
            }
            ("ShaderNodeTexWave", "bands_direction") => {
                let code = v.follow("storage").map_or(0, |s| s.int("bands_direction"));
                Ok(Some(json!(match code {
                    1 => "Y",
                    2 => "Z",
                    3 => "DIAGONAL",
                    _ => "X",
                })))
            }
            ("ShaderNodeTexWave", "rings_direction") => {
                let code = v.follow("storage").map_or(0, |s| s.int("rings_direction"));
                Ok(Some(json!(match code {
                    1 => "Y",
                    2 => "Z",
                    3 => "SPHERICAL",
                    _ => "X",
                })))
            }
            ("ShaderNodeTexWave", "wave_profile") => {
                let code = v.follow("storage").map_or(0, |s| s.int("wave_profile"));
                Ok(Some(json!(match code {
                    1 => "SAW",
                    2 => "TRI",
                    _ => "SIN",
                })))
            }
            ("ShaderNodeTexGradient", "gradient_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("gradient_type"));
                Ok(Some(json!(match code {
                    1 => "QUADRATIC",
                    2 => "EASING",
                    3 => "DIAGONAL",
                    4 => "RADIAL",
                    5 => "QUADRATIC_SPHERE",
                    6 => "SPHERICAL",
                    _ => "LINEAR",
                })))
            }
            ("ShaderNodeTexSky", "sky_type") => {
                let code = v.follow("storage").map_or(2, |s| s.int("sky_model"));
                Ok(Some(json!(match code {
                    0 => "PREETHAM",
                    1 => "HOSEK_WILKIE",
                    3 => "MULTIPLE_SCATTERING",
                    _ => "NISHITA",
                })))
            }
            ("ShaderNodeTexSky", "sun_disc") => Ok(Some(json!(
                v.follow("storage").is_none_or(|s| s.int("sun_disc") != 0)
            ))),
            ("ShaderNodeTexSky", "sun_direction") => Ok(Some(json!(
                v.follow("storage").map_or([0.0, 0.0, 1.0], |s| s.floats::<3>("sun_direction"))
            ))),
            (
                "ShaderNodeTexSky",
                "sun_size"
                | "sun_intensity"
                | "sun_elevation"
                | "sun_rotation"
                | "altitude"
                | "air_density"
                | "dust_density"
                | "ozone_density"
                | "turbidity"
                | "ground_albedo",
            ) => Ok(Some(json!(
                v.follow("storage").map_or(0.0, |s| s.float(path))
            ))),
            ("ShaderNodeTexEnvironment", "projection") => {
                let code = v.follow("storage").map_or(0, |s| s.int("projection"));
                Ok(Some(json!(if code == 1 { "MIRROR_BALL" } else { "EQUIRECTANGULAR" })))
            }
            ("ShaderNodeTexEnvironment", "interpolation") => {
                let code = v.follow("storage").map_or(0, |s| s.int("interpolation"));
                Ok(Some(json!(match code {
                    1 => "Closest",
                    2 => "Cubic",
                    3 => "Smart",
                    _ => "Linear",
                })))
            }
            ("ShaderNodeTexBrick", "offset") => Ok(Some(json!(
                v.follow("storage").map_or(0.5, |s| s.float("offset"))
            ))),
            ("ShaderNodeTexBrick", "offset_frequency") => Ok(Some(json!(
                v.follow("storage").map_or(2, |s| s.int("offset_freq"))
            ))),
            ("ShaderNodeTexBrick", "squash") => Ok(Some(json!(
                v.follow("storage").map_or(1.0, |s| s.float("squash"))
            ))),
            ("ShaderNodeTexBrick", "squash_frequency") => Ok(Some(json!(
                v.follow("storage").map_or(2, |s| s.int("squash_freq"))
            ))),
            ("ShaderNodeTexMagic", "turbulence_depth") => Ok(Some(json!(
                v.follow("storage").map_or(2, |s| s.int("depth"))
            ))),
            ("ShaderNodeTexWhiteNoise", "noise_dimensions") => {
                Ok(Some(json!(match v.int("custom1") {
                    1 => "1D",
                    2 => "2D",
                    4 => "4D",
                    _ => "3D",
                })))
            }
            ("ShaderNodeTexGabor", "gabor_type") => {
                let code = v.follow("storage").map_or(0, |s| s.int("type"));
                Ok(Some(json!(if code == 1 { "3D" } else { "2D" })))
            }
            ("ShaderNodeTexIES", "mode") => {
                let code = v.follow("storage").map_or(0, |s| s.int("mode"));
                Ok(Some(json!(if code == 1 { "EXTERNAL" } else { "INTERNAL" })))
            }
            ("ShaderNodeTexIES", "filepath") => Ok(Some(json!(
                v.follow("storage").map_or("", |s| s.string("filepath"))
            ))),
            ("ShaderNodeAmbientOcclusion", "samples") => {
                let n = v.int("custom1");
                Ok(Some(json!(if n == 0 { 16 } else { n })))
            }
            ("ShaderNodeAmbientOcclusion", "inside") => Ok(Some(json!(v.int("custom2") & 1 != 0))),
            ("ShaderNodeAmbientOcclusion", "only_local") => {
                Ok(Some(json!(v.int("custom2") & 2 != 0)))
            }
            ("ShaderNodeBevel", "samples") => {
                let n = v.int("custom1");
                Ok(Some(json!(if n == 0 { 4 } else { n })))
            }
            ("ShaderNodeWireframe", "use_pixel_size") => Ok(Some(json!(v.int("custom1") != 0))),
            ("ShaderNodeSubsurfaceScattering", "falloff") => {
                Ok(Some(json!(match v.int("custom1") {
                    3 => "BURLEY",
                    5 => "RANDOM_WALK_SKIN",
                    _ => "RANDOM_WALK",
                })))
            }
            ("ShaderNodeBsdfMetallic", "fresnel_type") => Ok(Some(json!(if v.int("custom2") == 1 {
                "F82"
            } else {
                "PHYSICAL_CONDUCTOR"
            }))),
            ("ShaderNodeBsdfMetallic", "distribution") => Ok(Some(json!(match v.int("custom1") {
                0 => "BECKMANN",
                2 => "GGX",
                _ => "MULTI_GGX",
            }))),
            ("ShaderNodeBsdfSheen", "distribution") => Ok(Some(json!(if v.int("custom1") == 0 {
                "ASHIKHMIN"
            } else {
                "MICROFIBER"
            }))),
            ("ShaderNodeBsdfToon", "component") => Ok(Some(json!(if v.int("custom1") == 1 {
                "GLOSSY"
            } else {
                "DIFFUSE"
            }))),
            ("ShaderNodeBsdfHair", "component") => Ok(Some(json!(if v.int("custom1") == 1 {
                "Transmission"
            } else {
                "Reflection"
            }))),
            ("ShaderNodeOutputMaterial" | "ShaderNodeOutputWorld", "target") => {
                Ok(Some(json!(match v.int("custom1") {
                    1 => "EEVEE",
                    2 => "CYCLES",
                    _ => "ALL",
                })))
            }
            ("ShaderNodeOutputMaterial" | "ShaderNodeOutputWorld", "is_active_output") => {
                Ok(Some(json!(v.int("flag") & (1 << 6) != 0)))
            }
            _ => Ok(None),
        }
    }

    fn set_node_extra(&mut self, h: Handle, path: &str, value: &Value) -> Result<bool> {
        let v = self.value(h)?;
        let idname = v.string("idname").to_owned();
        let node_key = h.key;
        let owner = h.owner();
        let storage_old = v.ptr("storage");
        match (idname.as_str(), path) {
            (_, "select" | "hide") => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                let bit = if path == "select" { 1 } else { 1 << 3 };
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("flag");
                    e.int(node_key, "flag", if b { old | bit } else { old & !bit })
                })?;
                Ok(true)
            }
            ("ShaderNodeAttribute", "attribute_name") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?
                    .to_owned();
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderAttribute", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.string(sk, "name", &s))?;
                Ok(true)
            }
            ("ShaderNodeAttribute", "attribute_type") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?;
                let code = match s {
                    "GEOMETRY" => 0,
                    "OBJECT" => 1,
                    "INSTANCER" => 2,
                    "VIEW_LAYER" => 3,
                    "LIGHT" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderAttribute", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "type", code))?;
                Ok(true)
            }
            ("ShaderNodeVertexColor", "layer_name" | "attribute_name") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?
                    .to_owned();
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderVertexColor", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.string(sk, "layer_name", &s))?;
                Ok(true)
            }
            ("ShaderNodeUVMap", "uv_map") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?
                    .to_owned();
                if storage_old == 0 {
                    self.create_node_storage(h, "NodeShaderUVMap", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.string(sk, "uv_map", &s))?;
                Ok(true)
            }
            ("ShaderNodeUVMap", "from_instancer") => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("custom1");
                    e.int(node_key, "custom1", if b { old | 1 } else { old & !1 })
                })?;
                Ok(true)
            }
            (
                _,
                "texture_mapping.translation"
                | "texture_mapping.rotation"
                | "texture_mapping.scale",
            ) => {
                if storage_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, storage_old);
                let field = match path {
                    "texture_mapping.translation" => "base.tex_mapping.loc",
                    "texture_mapping.rotation" => "base.tex_mapping.rot",
                    _ => "base.tex_mapping.size",
                };
                if self
                    .value(h)?
                    .follow("storage")
                    .is_none_or(|s| s.field(field).is_none())
                {
                    return Ok(false);
                }
                let vec = vector(value, 3)?;
                self.edit(move |e| e.floats(sk, field, &vec))?;
                Ok(true)
            }
            ("ShaderNodeTexImage", "interpolation" | "extension" | "projection") => {
                let s = value
                    .as_str()
                    .ok_or_else(|| ShimError::value("expected string"))?;
                let (field, code) = match path {
                    "interpolation" => (
                        "interpolation",
                        match s {
                            "Linear" => 0,
                            "Closest" => 1,
                            "Cubic" => 2,
                            "Smart" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "extension" => (
                        "extension",
                        match s {
                            "REPEAT" => 0,
                            "EXTEND" => 1,
                            "CLIP" => 2,
                            "MIRROR" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    _ => (
                        "projection",
                        match s {
                            "FLAT" => 0,
                            "BOX" => 1,
                            "SPHERE" => 2,
                            "TUBE" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                };
                if storage_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, storage_old);
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            ("CompositorNodeGlare", "glare_type" | "quality" | "threshold" | "size" | "mix") => {
                if storage_old == 0 && self.document().dna().find("NodeGlare").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeGlare",
                        &[
                            super::StorageField::Int("type", 2),
                            super::StorageField::Int("quality", 1),
                            super::StorageField::Int("size", 8),
                            super::StorageField::Floats("threshold", &[1.0]),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                match path {
                    "glare_type" => {
                        let code = match value.as_str() {
                            Some("GHOSTS") => 0,
                            Some("STREAKS") => 1,
                            Some("FOG_GLOW") => 2,
                            Some("SIMPLE_STAR") => 3,
                            Some("BLOOM") => 4,
                            _ => return Err(ShimError::value(path)),
                        };
                        self.edit(move |e| e.int(sk, "type", code))?;
                    }
                    "quality" => {
                        let code = match value.as_str() {
                            Some("HIGH") => 0,
                            Some("MEDIUM") => 1,
                            Some("LOW") => 2,
                            _ => return Err(ShimError::value(path)),
                        };
                        self.edit(move |e| e.int(sk, "quality", code))?;
                    }
                    "size" => {
                        let n = value
                            .as_i64()
                            .ok_or_else(|| ShimError::value("expected integer"))?;
                        self.edit(move |e| e.int(sk, "size", n))?;
                    }
                    "threshold" => {
                        let n = number(value)? as f32;
                        self.edit(move |e| e.floats(sk, "threshold", &[n]))?;
                    }
                    "mix" => {
                        let n = number(value)? as f32;
                        self.edit(move |e| e.floats(sk, "mix", &[n]))?;
                    }
                    _ => {}
                }
                Ok(true)
            }
            ("ShaderNodeBsdfPrincipled", "distribution") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "GGX" => 2,
                    "MULTI_GGX" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfPrincipled", "subsurface_method") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "BURLEY" => 3,
                    "RANDOM_WALK" => 6,
                    "RANDOM_WALK_SKIN" => 5,
                    "RANDOM_WALK_LEGACY" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom2", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfRefraction", "distribution") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "BECKMANN" => 0,
                    "GGX" => 2,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfAnisotropic" | "ShaderNodeBsdfGlossy", "distribution") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "BECKMANN" => 0,
                    "GGX" => 2,
                    "ASHIKHMIN_SHIRLEY" => 3,
                    "MULTI_GGX" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfGlass", "distribution") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "BECKMANN" => 0,
                    "GGX" => 2,
                    "MULTI_GGX" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeMapRange", "clamp") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                if storage_old == 0 {
                    if self.document().dna().find("NodeMapRange").is_none() {
                        return Ok(false);
                    }
                    self.create_node_storage(
                        h,
                        "NodeMapRange",
                        &[
                            super::StorageField::Int("data_type", 10),
                            super::StorageField::Int("interpolation_type", 0),
                            super::StorageField::Int("clamp", 1),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "clamp", i64::from(flag)))?;
                Ok(true)
            }
            ("ShaderNodeMapRange", "interpolation_type") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "LINEAR" => 0,
                    "STEPPED" => 1,
                    "SMOOTHSTEP" => 2,
                    "SMOOTHERSTEP" => 3,
                    _ => return Err(ShimError::value(path)),
                };
                if storage_old == 0 {
                    if self.document().dna().find("NodeMapRange").is_none() {
                        return Ok(false);
                    }
                    self.create_node_storage(
                        h,
                        "NodeMapRange",
                        &[
                            super::StorageField::Int("data_type", 10),
                            super::StorageField::Int("interpolation_type", 0),
                            super::StorageField::Int("clamp", 1),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "interpolation_type", code))?;
                Ok(true)
            }
            ("ShaderNodeMapRange", "data_type") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match s {
                    "FLOAT" => 10,
                    "FLOAT_VECTOR" => 48,
                    _ => return Err(ShimError::value(path)),
                };
                if storage_old == 0 {
                    if self.document().dna().find("NodeMapRange").is_none() {
                        return Ok(false);
                    }
                    self.create_node_storage(
                        h,
                        "NodeMapRange",
                        &[
                            super::StorageField::Int("data_type", 10),
                            super::StorageField::Int("interpolation_type", 0),
                            super::StorageField::Int("clamp", 1),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "data_type", code))?;
                Ok(true)
            }
            ("ShaderNodeMath", "operation") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = SHADER_MATH_OPS
                    .iter()
                    .find(|&&(label, _)| label == s)
                    .map(|&(_, id)| id)
                    .or(match s {
                        "SMOOTHMIN" => Some(38),
                        "SMOOTHMAX" => Some(39),
                        _ => None,
                    })
                    .ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeMath", "use_clamp") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom2", i64::from(flag)))?;
                Ok(true)
            }
            ("ShaderNodeVectorMath", "operation") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = SHADER_VECTOR_MATH_OPS
                    .iter()
                    .find(|&&(label, _)| label == s)
                    .map(|&(_, id)| id)
                    .ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeMixRGB", "blend_type") => {
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = SHADER_MIX_BLEND_TYPES
                    .iter()
                    .find(|&&(label, _)| label == s)
                    .map(|&(_, id)| id)
                    .ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeMixRGB", "use_clamp") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("custom2");
                    e.int(node_key, "custom2", if flag { old | 2 } else { old & !2 })
                })?;
                Ok(true)
            }
            ("ShaderNodeBsdfHairPrincipled", "model" | "parametrization") => {
                let label = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match (path, label) {
                    ("model", "CHIANG") | ("parametrization", "COLOR") => 0,
                    ("model", "HUANG") | ("parametrization", "MELANIN") => 1,
                    ("parametrization", "ABSORPTION") => 2,
                    _ => return Err(ShimError::value(path)),
                };
                if storage_old == 0 {
                    if self.document().dna().find("NodeShaderHairPrincipled").is_none() {
                        return Ok(false);
                    }
                    self.create_node_storage(h, "NodeShaderHairPrincipled", &[])?;
                }
                let storage = Key::data(owner, self.value(h)?.ptr("storage"));
                let field = path.to_owned();
                self.edit(move |e| e.int(storage, &field, code))?;
                Ok(true)
            }
            ("ShaderNodeTexNoise", "noise_dimensions" | "noise_type" | "normalize") => {
                let (field, code) = match path {
                    "noise_dimensions" => (
                        "dimensions",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "1D" => 1,
                            "2D" => 2,
                            "3D" => 3,
                            "4D" => 4,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "noise_type" => (
                        "type",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "MULTIFRACTAL" => 0,
                            "FBM" => 1,
                            "HYBRID_MULTIFRACTAL" => 2,
                            "RIDGED_MULTIFRACTAL" => 3,
                            "HETERO_TERRAIN" => 4,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    _ => (
                        "normalize",
                        i64::from(value.as_bool().ok_or_else(|| ShimError::value(path))?),
                    ),
                };
                if storage_old == 0 {
                    if self.document().dna().find("NodeTexNoise").is_none() {
                        return Ok(false);
                    }
                    self.create_node_storage(
                        h,
                        "NodeTexNoise",
                        &[
                            super::StorageField::Int("dimensions", 3),
                            super::StorageField::Int("type", 1),
                            super::StorageField::Int("normalize", 1),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            (
                "ShaderNodeMix",
                "data_type" | "blend_type" | "factor_mode" | "clamp_factor" | "clamp_result",
            ) => {
                if storage_old == 0 && self.document().dna().find("NodeShaderMix").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeShaderMix",
                        &[
                            super::StorageField::Int("data_type", 0),
                            super::StorageField::Int("factor_mode", 0),
                            super::StorageField::Int("clamp_factor", 1),
                            super::StorageField::Int("clamp_result", 0),
                            super::StorageField::Int("blend_type", 0),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                let (field, code) = match path {
                    "data_type" => (
                        "data_type",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "FLOAT" => 0,
                            "VECTOR" => 1,
                            "RGBA" => 2,
                            "ROTATION" => 16,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "blend_type" => {
                        let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                        let code = SHADER_MIX_BLEND_TYPES
                            .iter()
                            .find(|&&(label, _)| label == s)
                            .map(|&(_, id)| id)
                            .ok_or_else(|| ShimError::value(path))?;
                        ("blend_type", code)
                    }
                    "factor_mode" => (
                        "factor_mode",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "UNIFORM" => 0,
                            "NON_UNIFORM" => 1,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "clamp_factor" => (
                        "clamp_factor",
                        i64::from(value.as_bool().ok_or_else(|| ShimError::value(path))?),
                    ),
                    _ => (
                        "clamp_result",
                        i64::from(value.as_bool().ok_or_else(|| ShimError::value(path))?),
                    ),
                };
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            ("ShaderNodeNormalMap", "space" | "uv_map" | "convention" | "base") => {
                if storage_old == 0 && self.document().dna().find("NodeShaderNormalMap").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeShaderNormalMap",
                        &[super::StorageField::Int("space", 0)],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                if path == "uv_map" {
                    let s = value
                        .as_str()
                        .ok_or_else(|| ShimError::value("expected string"))?
                        .to_owned();
                    self.edit(move |e| e.string(sk, "uv_map", &s))?;
                } else {
                    let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                    let (field, code) = match path {
                        "space" => (
                            "space",
                            match s {
                                "TANGENT" => 0,
                                "OBJECT" => 1,
                                "WORLD" => 2,
                                "BLENDER_OBJECT" => 3,
                                "BLENDER_WORLD" => 4,
                                _ => return Err(ShimError::value(path)),
                            },
                        ),
                        "convention" => (
                            "convention",
                            match s {
                                "OPENGL" => 0,
                                "DIRECTX" => 1,
                                _ => return Err(ShimError::value(path)),
                            },
                        ),
                        _ => (
                            "base",
                            match s {
                                "ORIGINAL" => 0,
                                "DISPLACED" => 1,
                                _ => return Err(ShimError::value(path)),
                            },
                        ),
                    };
                    self.edit(move |e| e.int(sk, field, code))?;
                }
                Ok(true)
            }
            ("ShaderNodeBump", "invert") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", i64::from(flag)))?;
                Ok(true)
            }
            ("ShaderNodeMapping", "vector_type") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "POINT" => 0,
                    "TEXTURE" => 1,
                    "VECTOR" => 2,
                    "NORMAL" => 3,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeDisplacement" | "ShaderNodeVectorDisplacement", "space") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "OBJECT" => 0,
                    "WORLD" => 1,
                    "TANGENT" => 2,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeSeparateColor" | "ShaderNodeCombineColor", "mode") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "RGB" => 0,
                    "HSV" => 1,
                    "HSL" => 2,
                    _ => return Err(ShimError::value(path)),
                };
                if storage_old == 0 && self.document().dna().find("NodeCombSepColor").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeCombSepColor",
                        &[super::StorageField::Int("mode", code)],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                self.edit(move |e| {
                    e.int(node_key, "custom1", code)?;
                    if st_old != 0 {
                        e.int(Key::data(owner, st_old), "mode", code)?;
                    }
                    Ok(())
                })?;
                Ok(true)
            }
            ("ShaderNodeClamp", "clamp_type") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "MINMAX" => 0,
                    "RANGE" => 1,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeVectorRotate", "rotation_type") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "AXIS_ANGLE" => 0,
                    "X_AXIS" => 1,
                    "Y_AXIS" => 2,
                    "Z_AXIS" => 3,
                    "EULER_XYZ" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeVectorRotate", "invert") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom2", i64::from(flag)))?;
                Ok(true)
            }
            ("ShaderNodeVectorTransform", "vector_type" | "convert_from" | "convert_to") => {
                if storage_old == 0
                    && self.document().dna().find("NodeShaderVectTransform").is_some()
                {
                    self.create_node_storage(
                        h,
                        "NodeShaderVectTransform",
                        &[
                            super::StorageField::Int("type", 0),
                            super::StorageField::Int("convert_from", 0),
                            super::StorageField::Int("convert_to", 1),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let (field, code) = match path {
                    "vector_type" => (
                        "type",
                        match s {
                            "VECTOR" => 0,
                            "POINT" => 1,
                            "NORMAL" => 2,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    _ => (
                        path,
                        match s {
                            "WORLD" => 0,
                            "OBJECT" => 1,
                            "CAMERA" => 2,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                };
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            ("ShaderNodeTexVoronoi", "voronoi_dimensions" | "feature" | "distance" | "normalize") => {
                if storage_old == 0 && self.document().dna().find("NodeTexVoronoi").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeTexVoronoi",
                        &[
                            super::StorageField::Int("dimensions", 3),
                            super::StorageField::Int("feature", 0),
                            super::StorageField::Int("distance", 0),
                            super::StorageField::Int("normalize", 0),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let (field, code) = match path {
                    "voronoi_dimensions" => (
                        "dimensions",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "1D" => 1,
                            "2D" => 2,
                            "3D" => 3,
                            "4D" => 4,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "feature" => (
                        "feature",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "F1" => 0,
                            "F2" => 1,
                            "SMOOTH_F1" => 2,
                            "DISTANCE_TO_EDGE" => 3,
                            "N_SPHERE_RADIUS" => 4,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    "distance" => (
                        "distance",
                        match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "EUCLIDEAN" => 0,
                            "MANHATTAN" => 1,
                            "CHEBYCHEV" => 2,
                            "MINKOWSKI" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    _ => (
                        "normalize",
                        i64::from(value.as_bool().ok_or_else(|| ShimError::value(path))?),
                    ),
                };
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            (
                "ShaderNodeTexWave",
                "wave_type" | "bands_direction" | "rings_direction" | "wave_profile",
            ) => {
                if storage_old == 0 && self.document().dna().find("NodeTexWave").is_some() {
                    self.create_node_storage(h, "NodeTexWave", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let code = match path {
                    "wave_type" => match s {
                        "BANDS" => 0,
                        "RINGS" => 1,
                        _ => return Err(ShimError::value(path)),
                    },
                    "bands_direction" => match s {
                        "X" => 0,
                        "Y" => 1,
                        "Z" => 2,
                        "DIAGONAL" => 3,
                        _ => return Err(ShimError::value(path)),
                    },
                    "rings_direction" => match s {
                        "X" => 0,
                        "Y" => 1,
                        "Z" => 2,
                        "SPHERICAL" => 3,
                        _ => return Err(ShimError::value(path)),
                    },
                    _ => match s {
                        "SIN" => 0,
                        "SAW" => 1,
                        "TRI" => 2,
                        _ => return Err(ShimError::value(path)),
                    },
                };
                let sk = Key::data(owner, st_old);
                let field = path.to_owned();
                self.edit(move |e| e.int(sk, &field, code))?;
                Ok(true)
            }
            ("ShaderNodeTexGradient", "gradient_type") => {
                if storage_old == 0 && self.document().dna().find("NodeTexGradient").is_some() {
                    self.create_node_storage(h, "NodeTexGradient", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "LINEAR" => 0,
                    "QUADRATIC" => 1,
                    "EASING" => 2,
                    "DIAGONAL" => 3,
                    "RADIAL" => 4,
                    "QUADRATIC_SPHERE" => 5,
                    "SPHERICAL" => 6,
                    _ => return Err(ShimError::value(path)),
                };
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "gradient_type", code))?;
                Ok(true)
            }
            (
                "ShaderNodeTexSky",
                "sky_type"
                | "sun_disc"
                | "sun_direction"
                | "sun_size"
                | "sun_intensity"
                | "sun_elevation"
                | "sun_rotation"
                | "altitude"
                | "air_density"
                | "dust_density"
                | "ozone_density"
                | "turbidity"
                | "ground_albedo",
            ) => {
                if storage_old == 0 && self.document().dna().find("NodeTexSky").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeTexSky",
                        &[
                            super::StorageField::Int("sky_model", 2),
                            super::StorageField::Int("sun_disc", 1),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                match path {
                    "sky_type" => {
                        let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                            "PREETHAM" => 0,
                            "HOSEK_WILKIE" => 1,
                            "NISHITA" | "SINGLE_SCATTERING" => 2,
                            "MULTIPLE_SCATTERING" => 3,
                            _ => return Err(ShimError::value(path)),
                        };
                        self.edit(move |e| e.int(sk, "sky_model", code))?;
                    }
                    "sun_disc" => {
                        let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                        self.edit(move |e| e.int(sk, "sun_disc", i64::from(flag)))?;
                    }
                    "sun_direction" => {
                        let vec = vector(value, 3)?;
                        self.edit(move |e| e.floats(sk, "sun_direction", &vec))?;
                    }
                    _ => {
                        let f = number(value)? as f32;
                        let field = path.to_owned();
                        self.edit(move |e| e.floats(sk, &field, &[f]))?;
                    }
                }
                Ok(true)
            }
            ("ShaderNodeTexEnvironment", "projection" | "interpolation") => {
                if storage_old == 0 && self.document().dna().find("NodeTexEnvironment").is_some() {
                    self.create_node_storage(h, "NodeTexEnvironment", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let s = value.as_str().ok_or_else(|| ShimError::value(path))?;
                let (field, code) = match path {
                    "projection" => (
                        "projection",
                        match s {
                            "EQUIRECTANGULAR" => 0,
                            "MIRROR_BALL" => 1,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                    _ => (
                        "interpolation",
                        match s {
                            "Linear" => 0,
                            "Closest" => 1,
                            "Cubic" => 2,
                            "Smart" => 3,
                            _ => return Err(ShimError::value(path)),
                        },
                    ),
                };
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, field, code))?;
                Ok(true)
            }
            ("ShaderNodeTexBrick", "offset" | "offset_frequency" | "squash" | "squash_frequency") => {
                if storage_old == 0 && self.document().dna().find("NodeTexBrick").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeTexBrick",
                        &[
                            super::StorageField::Floats("offset", &[0.5]),
                            super::StorageField::Int("offset_freq", 2),
                            super::StorageField::Floats("squash", &[1.0]),
                            super::StorageField::Int("squash_freq", 2),
                        ],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                match path {
                    "offset" | "squash" => {
                        let f = number(value)? as f32;
                        let field = path.to_owned();
                        self.edit(move |e| e.floats(sk, &field, &[f]))?;
                    }
                    "offset_frequency" => {
                        let n = value.as_i64().ok_or_else(|| ShimError::value(path))?;
                        self.edit(move |e| e.int(sk, "offset_freq", n))?;
                    }
                    _ => {
                        let n = value.as_i64().ok_or_else(|| ShimError::value(path))?;
                        self.edit(move |e| e.int(sk, "squash_freq", n))?;
                    }
                }
                Ok(true)
            }
            ("ShaderNodeTexMagic", "turbulence_depth") => {
                if storage_old == 0 && self.document().dna().find("NodeTexMagic").is_some() {
                    self.create_node_storage(
                        h,
                        "NodeTexMagic",
                        &[super::StorageField::Int("depth", 2)],
                    )?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let n = value.as_i64().ok_or_else(|| ShimError::value(path))?;
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "depth", n))?;
                Ok(true)
            }
            ("ShaderNodeTexWhiteNoise", "noise_dimensions") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "1D" => 1,
                    "2D" => 2,
                    "3D" => 3,
                    "4D" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeTexGabor", "gabor_type") => {
                if storage_old == 0 && self.document().dna().find("NodeTexGabor").is_some() {
                    self.create_node_storage(h, "NodeTexGabor", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "2D" => 0,
                    "3D" => 1,
                    _ => return Err(ShimError::value(path)),
                };
                let sk = Key::data(owner, st_old);
                self.edit(move |e| e.int(sk, "type", code))?;
                Ok(true)
            }
            ("ShaderNodeTexIES", "mode" | "filepath") => {
                if storage_old == 0 && self.document().dna().find("NodeShaderTexIES").is_some() {
                    self.create_node_storage(h, "NodeShaderTexIES", &[])?;
                }
                let st_old = self.value(h)?.ptr("storage");
                if st_old == 0 {
                    return Ok(false);
                }
                let sk = Key::data(owner, st_old);
                if path == "filepath" {
                    let s = value.as_str().ok_or_else(|| ShimError::value(path))?.to_owned();
                    self.edit(move |e| e.string(sk, "filepath", &s))?;
                } else {
                    let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                        "INTERNAL" => 0,
                        "EXTERNAL" => 1,
                        _ => return Err(ShimError::value(path)),
                    };
                    self.edit(move |e| e.int(sk, "mode", code))?;
                }
                Ok(true)
            }
            ("ShaderNodeAmbientOcclusion", "samples") => {
                let n = value.as_i64().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", n.clamp(1, 128)))?;
                Ok(true)
            }
            ("ShaderNodeAmbientOcclusion", "inside" | "only_local") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                let bit = if path == "inside" { 1 } else { 2 };
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("custom2");
                    e.int(node_key, "custom2", if flag { old | bit } else { old & !bit })
                })?;
                Ok(true)
            }
            ("ShaderNodeBevel", "samples") => {
                let n = value.as_i64().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", n.clamp(2, 16)))?;
                Ok(true)
            }
            ("ShaderNodeWireframe", "use_pixel_size") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| e.int(node_key, "custom1", i64::from(flag)))?;
                Ok(true)
            }
            ("ShaderNodeSubsurfaceScattering", "falloff") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "BURLEY" => 3,
                    "RANDOM_WALK" => 6,
                    "RANDOM_WALK_SKIN" => 5,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfMetallic", "distribution") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "BECKMANN" => 0,
                    "GGX" => 2,
                    "MULTI_GGX" => 4,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfMetallic", "fresnel_type") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "PHYSICAL_CONDUCTOR" => 0,
                    "F82" => 1,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom2", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfSheen", "distribution") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "ASHIKHMIN" => 0,
                    "MICROFIBER" => 1,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfToon", "component") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "DIFFUSE" => 0,
                    "GLOSSY" => 1,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeBsdfHair", "component") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "Reflection" => 0,
                    "Transmission" => 1,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeOutputMaterial" | "ShaderNodeOutputWorld", "target") => {
                let code = match value.as_str().ok_or_else(|| ShimError::value(path))? {
                    "ALL" => 0,
                    "EEVEE" => 1,
                    "CYCLES" => 2,
                    _ => return Err(ShimError::value(path)),
                };
                self.edit(move |e| e.int(node_key, "custom1", code))?;
                Ok(true)
            }
            ("ShaderNodeOutputMaterial" | "ShaderNodeOutputWorld", "is_active_output") => {
                let flag = value.as_bool().ok_or_else(|| ShimError::value(path))?;
                self.edit(move |e| {
                    let old = e.value(node_key)?.int("flag");
                    e.int(
                        node_key,
                        "flag",
                        if flag { old | (1 << 6) } else { old & !(1 << 6) },
                    )
                })?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_constraint_extra(&self, v: Record<'_>, path: &str) -> Result<Option<Value>> {
        let Some(data) = v.follow("data") else {
            return Ok(None);
        };
        if data.ty() != "bTransformConstraint" {
            return Ok(None);
        }
        let axis_name = |i: i64| match i {
            0 => "X",
            1 => "Y",
            _ => "Z",
        };
        let comp_name = |i: i64| match i {
            1 => "ROTATION",
            2 => "SCALE",
            _ => "LOCATION",
        };
        let out = match path {
            "map_from" => json!(comp_name(data.int("from"))),
            "map_to" => json!(comp_name(data.int("to"))),
            "use_motion_extrapolate" => json!(data.int("expo") != 0),
            "map_to_x_from" => json!(axis_name(
                data.field("map")
                    .and_then(|f| f.at(0))
                    .map_or(0, |e| e.int(""))
            )),
            "map_to_y_from" => json!(axis_name(
                data.field("map")
                    .and_then(|f| f.at(1))
                    .map_or(1, |e| e.int(""))
            )),
            "map_to_z_from" => json!(axis_name(
                data.field("map")
                    .and_then(|f| f.at(2))
                    .map_or(2, |e| e.int(""))
            )),
            "from_min_x" => json!(data.floats::<3>("from_min")[0]),
            "from_min_y" => json!(data.floats::<3>("from_min")[1]),
            "from_min_z" => json!(data.floats::<3>("from_min")[2]),
            "from_max_x" => json!(data.floats::<3>("from_max")[0]),
            "from_max_y" => json!(data.floats::<3>("from_max")[1]),
            "from_max_z" => json!(data.floats::<3>("from_max")[2]),
            "to_min_x" => json!(data.floats::<3>("to_min")[0]),
            "to_min_y" => json!(data.floats::<3>("to_min")[1]),
            "to_min_z" => json!(data.floats::<3>("to_min")[2]),
            "to_max_x" => json!(data.floats::<3>("to_max")[0]),
            "to_max_y" => json!(data.floats::<3>("to_max")[1]),
            "to_max_z" => json!(data.floats::<3>("to_max")[2]),
            "from_min_x_rot" => json!(data.floats::<3>("from_min_rot")[0]),
            "from_min_y_rot" => json!(data.floats::<3>("from_min_rot")[1]),
            "from_min_z_rot" => json!(data.floats::<3>("from_min_rot")[2]),
            "from_max_x_rot" => json!(data.floats::<3>("from_max_rot")[0]),
            "from_max_y_rot" => json!(data.floats::<3>("from_max_rot")[1]),
            "from_max_z_rot" => json!(data.floats::<3>("from_max_rot")[2]),
            "to_min_x_rot" => json!(data.floats::<3>("to_min_rot")[0]),
            "to_min_y_rot" => json!(data.floats::<3>("to_min_rot")[1]),
            "to_min_z_rot" => json!(data.floats::<3>("to_min_rot")[2]),
            "to_max_x_rot" => json!(data.floats::<3>("to_max_rot")[0]),
            "to_max_y_rot" => json!(data.floats::<3>("to_max_rot")[1]),
            "to_max_z_rot" => json!(data.floats::<3>("to_max_rot")[2]),
            "from_min_x_scale" => json!(data.floats::<3>("from_min_scale")[0]),
            "from_min_y_scale" => json!(data.floats::<3>("from_min_scale")[1]),
            "from_min_z_scale" => json!(data.floats::<3>("from_min_scale")[2]),
            "from_max_x_scale" => json!(data.floats::<3>("from_max_scale")[0]),
            "from_max_y_scale" => json!(data.floats::<3>("from_max_scale")[1]),
            "from_max_z_scale" => json!(data.floats::<3>("from_max_scale")[2]),
            "to_min_x_scale" => json!(data.floats::<3>("to_min_scale")[0]),
            "to_min_y_scale" => json!(data.floats::<3>("to_min_scale")[1]),
            "to_min_z_scale" => json!(data.floats::<3>("to_min_scale")[2]),
            "to_max_x_scale" => json!(data.floats::<3>("to_max_scale")[0]),
            "to_max_y_scale" => json!(data.floats::<3>("to_max_scale")[1]),
            "to_max_z_scale" => json!(data.floats::<3>("to_max_scale")[2]),
            _ => return Ok(None),
        };
        Ok(Some(out))
    }

    fn set_constraint_extra(&mut self, h: Handle, path: &str, value: &Value) -> Result<bool> {
        let v = self.value(h)?;
        let data_old = v.ptr("data");
        let Some(data) = v.follow("data") else {
            return Ok(false);
        };
        if data.ty() != "bTransformConstraint" {
            return Ok(false);
        }
        let dk = Key::data(h.owner(), data_old);
        let parse_comp = |val: &Value| -> Result<i64> {
            match val.as_str() {
                Some("LOCATION") => Ok(0),
                Some("ROTATION") => Ok(1),
                Some("SCALE") => Ok(2),
                _ => Err(ShimError::value(path)),
            }
        };
        let parse_axis = |val: &Value| -> Result<u8> {
            match val.as_str() {
                Some("X") => Ok(0),
                Some("Y") => Ok(1),
                Some("Z") => Ok(2),
                _ => Err(ShimError::value(path)),
            }
        };
        match path {
            "map_from" => {
                let c = parse_comp(value)?;
                self.edit(move |e| e.int(dk, "from", c))?;
            }
            "map_to" => {
                let c = parse_comp(value)?;
                self.edit(move |e| e.int(dk, "to", c))?;
            }
            "use_motion_extrapolate" => {
                let b = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                self.edit(move |e| e.int(dk, "expo", i64::from(b)))?;
            }
            "map_to_x_from" | "map_to_y_from" | "map_to_z_from" => {
                let idx = match path {
                    "map_to_x_from" => 0,
                    "map_to_y_from" => 1,
                    _ => 2,
                };
                let ax = parse_axis(value)?;
                self.edit(move |e| {
                    let dst = e.field(dk, "map")?;
                    if idx < dst.len() {
                        dst[idx] = ax;
                    }
                    Ok(())
                })?;
            }
            _ => {
                let slot = match path {
                    "from_min_x" => Some(("from_min", 0)),
                    "from_min_y" => Some(("from_min", 1)),
                    "from_min_z" => Some(("from_min", 2)),
                    "from_max_x" => Some(("from_max", 0)),
                    "from_max_y" => Some(("from_max", 1)),
                    "from_max_z" => Some(("from_max", 2)),
                    "to_min_x" => Some(("to_min", 0)),
                    "to_min_y" => Some(("to_min", 1)),
                    "to_min_z" => Some(("to_min", 2)),
                    "to_max_x" => Some(("to_max", 0)),
                    "to_max_y" => Some(("to_max", 1)),
                    "to_max_z" => Some(("to_max", 2)),
                    "from_min_x_rot" => Some(("from_min_rot", 0)),
                    "from_min_y_rot" => Some(("from_min_rot", 1)),
                    "from_min_z_rot" => Some(("from_min_rot", 2)),
                    "from_max_x_rot" => Some(("from_max_rot", 0)),
                    "from_max_y_rot" => Some(("from_max_rot", 1)),
                    "from_max_z_rot" => Some(("from_max_rot", 2)),
                    "to_min_x_rot" => Some(("to_min_rot", 0)),
                    "to_min_y_rot" => Some(("to_min_rot", 1)),
                    "to_min_z_rot" => Some(("to_min_rot", 2)),
                    "to_max_x_rot" => Some(("to_max_rot", 0)),
                    "to_max_y_rot" => Some(("to_max_rot", 1)),
                    "to_max_z_rot" => Some(("to_max_rot", 2)),
                    "from_min_x_scale" => Some(("from_min_scale", 0)),
                    "from_min_y_scale" => Some(("from_min_scale", 1)),
                    "from_min_z_scale" => Some(("from_min_scale", 2)),
                    "from_max_x_scale" => Some(("from_max_scale", 0)),
                    "from_max_y_scale" => Some(("from_max_scale", 1)),
                    "from_max_z_scale" => Some(("from_max_scale", 2)),
                    "to_min_x_scale" => Some(("to_min_scale", 0)),
                    "to_min_y_scale" => Some(("to_min_scale", 1)),
                    "to_min_z_scale" => Some(("to_min_scale", 2)),
                    "to_max_x_scale" => Some(("to_max_scale", 0)),
                    "to_max_y_scale" => Some(("to_max_scale", 1)),
                    "to_max_z_scale" => Some(("to_max_scale", 2)),
                    _ => None,
                };
                let Some((field, axis)) = slot else {
                    return Ok(false);
                };
                let f = number(value)? as f32;
                let mut cur = data.floats::<3>(field);
                cur[axis] = f;
                self.edit(move |e| e.floats(dk, field, &cur))?;
            }
        }
        Ok(true)
    }

    /// Assign or clear the source mesh object on a `DataTransferModifierData` record.
    pub fn set_data_transfer_object(
        &mut self,
        modifier: Handle,
        source: Option<Handle>,
    ) -> Result<()> {
        self.writable(modifier)?;
        self.check_driven(modifier, "object")?;
        if self.value(modifier)?.ty() != "DataTransferModifierData" {
            return Err(ShimError::invalid("expected DataTransferModifierData"));
        }
        let target_old = match source {
            None => 0,
            Some(target) => {
                let tv = self.value(target)?;
                if tv.ty() != "Object" || tv.int("type") != 1 {
                    return Err(ShimError::value(
                        "DataTransferModifier.object expects a mesh Object",
                    ));
                }
                if target.old() == modifier.owner() {
                    return Err(ShimError::value(
                        "DataTransferModifier.object cannot point at its own owner",
                    ));
                }
                target.old()
            }
        };
        let key = modifier.key;
        self.edit(move |e| e.ptr(key, "ob_source", target_old))
    }

    fn get_modifier_extra(
        &self,
        h: Handle,
        v: Record<'_>,
        path: &str,
    ) -> Result<Option<Value>> {
        if v.ty() != "DataTransferModifierData" {
            return Ok(None);
        }
        const USE_VERT: u32 = 1 << 28;
        const USE_EDGE: u32 = 1 << 29;
        const USE_LOOP: u32 = 1 << 30;
        const USE_POLY: u32 = 1 << 31;
        let flags = v.int("flags") as i32 as u32;
        let dt = v.int("data_types") as i32 as u32;
        let out = match path {
            "object" | "ob_source" => {
                let src_old = v.ptr("ob_source");
                if src_old == 0 {
                    Value::Null
                } else if let Some(src) = self.document().get(src_old) {
                    json!(src.id_name())
                } else {
                    Value::Null
                }
            }
            "use_vert_data" => json!(flags & USE_VERT != 0),
            "use_edge_data" => json!(flags & USE_EDGE != 0),
            "use_loop_data" => json!(flags & USE_LOOP != 0),
            "use_poly_data" => json!(flags & USE_POLY != 0),
            "data_types_verts" => {
                let mut items = Vec::new();
                if dt & (1 << 0) != 0 {
                    items.push("VGROUP_WEIGHTS");
                }
                if dt & (1 << 3) != 0 {
                    items.push("BEVEL_WEIGHT_VERT");
                }
                if dt & ((1 << 16) | (1 << 27)) != 0 {
                    items.push("COLOR_VERTEX");
                }
                json!(items)
            }
            "data_types_edges" => {
                let mut items = Vec::new();
                if dt & (1 << 8) != 0 {
                    items.push("SHARP_EDGE");
                }
                if dt & (1 << 9) != 0 {
                    items.push("SEAM");
                }
                if dt & (1 << 10) != 0 {
                    items.push("CREASE");
                }
                if dt & (1 << 11) != 0 {
                    items.push("BEVEL_WEIGHT_EDGE");
                }
                if dt & (1 << 12) != 0 {
                    items.push("FREESTYLE_EDGE");
                }
                json!(items)
            }
            "data_types_loops" => {
                let mut items = Vec::new();
                if dt & (1 << 17) != 0 {
                    items.push("CUSTOM_NORMAL");
                }
                if dt & ((1 << 28) | (1 << 29)) != 0 {
                    items.push("COLOR_CORNER");
                }
                if dt & (1 << 24) != 0 {
                    items.push("UV");
                }
                json!(items)
            }
            "data_types_polys" => {
                let mut items = Vec::new();
                if dt & (1 << 25) != 0 {
                    items.push("SMOOTH");
                }
                if dt & (1 << 26) != 0 {
                    items.push("FREESTYLE_FACE");
                }
                if dt & (1 << 30) != 0 {
                    items.push("MATERIAL");
                }
                json!(items)
            }
            "layers_vgroup_select_src"
            | "layers_vcol_loop_select_src"
            | "layers_uv_select_src"
            | "layers_vcol_vert_select_src" => {
                let slot = match path {
                    "layers_vgroup_select_src" => 0,
                    "layers_vcol_loop_select_src" => 2,
                    "layers_uv_select_src" => 3,
                    _ => 4,
                };
                let code = v
                    .field("layers_select_src")
                    .and_then(|f| f.at(slot))
                    .map_or(-2, |e| e.int("") as i32);
                match code {
                    -1 => json!("ACTIVE"),
                    -2 => json!("ALL"),
                    -257 => json!("BONE_SELECT"),
                    -258 => json!("BONE_DEFORM"),
                    idx if idx >= 0 => {
                        let resolved = self.dt_layer_name(v.ptr("ob_source"), slot, idx as usize);
                        resolved.map_or_else(|| json!(idx), |name| json!(name))
                    }
                    other => json!(other),
                }
            }
            "layers_vgroup_select_dst"
            | "layers_vcol_loop_select_dst"
            | "layers_uv_select_dst"
            | "layers_vcol_vert_select_dst" => {
                let slot = match path {
                    "layers_vgroup_select_dst" => 0,
                    "layers_vcol_loop_select_dst" => 2,
                    "layers_uv_select_dst" => 3,
                    _ => 4,
                };
                let code = v
                    .field("layers_select_dst")
                    .and_then(|f| f.at(slot))
                    .map_or(-2, |e| e.int("") as i32);
                match code {
                    -1 => json!("ACTIVE"),
                    -2 => json!("NAME"),
                    -3 => json!("INDEX"),
                    idx if idx >= 0 => {
                        let resolved = self.dt_layer_name(h.owner(), slot, idx as usize);
                        resolved.map_or_else(|| json!(idx), |name| json!(name))
                    }
                    other => json!(other),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(out))
    }

    fn dt_layer_names(&self, obj_old: u64, slot: usize) -> Vec<String> {
        if obj_old == 0 {
            return Vec::new();
        }
        let Some(obj) = self.document().get(obj_old) else {
            return Vec::new();
        };
        let mesh_old = obj.ptr("data");
        if mesh_old == 0 {
            return Vec::new();
        }
        let Ok(mesh) = self.document().mesh(mesh_old) else {
            return Vec::new();
        };
        match slot {
            0 => {
                if !mesh.vertex_groups.is_empty() {
                    mesh.vertex_groups
                } else {
                    obj.list("defbase")
                        .map(|g| g.string("name").to_owned())
                        .collect()
                }
            }
            3 => mesh.uv_maps.into_iter().map(|u| u.name).collect(),
            _ => Vec::new(),
        }
    }

    fn dt_layer_name(&self, obj_old: u64, slot: usize, idx: usize) -> Option<String> {
        self.dt_layer_names(obj_old, slot).into_iter().nth(idx)
    }

    fn set_modifier_extra(&mut self, h: Handle, path: &str, value: &Value) -> Result<bool> {
        let v = self.value(h)?;
        if v.ty() != "DataTransferModifierData" {
            return Ok(false);
        }
        const USE_VERT: u32 = 1 << 28;
        const USE_EDGE: u32 = 1 << 29;
        const USE_LOOP: u32 = 1 << 30;
        const USE_POLY: u32 = 1 << 31;
        const VERT_ALL: u32 = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 16) | (1 << 27);
        const EDGE_ALL: u32 = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12);
        const LOOP_ALL: u32 = (1 << 17) | (1 << 24) | (1 << 28) | (1 << 29);
        const POLY_ALL: u32 = (1 << 25) | (1 << 26) | (1 << 30);

        let key = h.key;
        match path {
            "object" | "ob_source" => {
                if value.is_null() {
                    self.set_data_transfer_object(h, None)?;
                } else if let Some(name) = value.as_str() {
                    if name.is_empty() {
                        self.set_data_transfer_object(h, None)?;
                    } else {
                        let target = self.find(Kind::Object, name)?;
                        self.set_data_transfer_object(h, Some(target))?;
                    }
                } else {
                    return Err(ShimError::value(
                        "DataTransferModifier.object expects an Object name or null",
                    ));
                }
            }
            "use_vert_data" | "use_edge_data" | "use_loop_data" | "use_poly_data" => {
                let enabled = value
                    .as_bool()
                    .ok_or_else(|| ShimError::value("expected boolean"))?;
                let (use_bit, clear_mask) = match path {
                    "use_vert_data" => (USE_VERT, VERT_ALL),
                    "use_edge_data" => (USE_EDGE, EDGE_ALL),
                    "use_loop_data" => (USE_LOOP, LOOP_ALL),
                    _ => (USE_POLY, POLY_ALL),
                };
                let mut flags = v.int("flags") as i32 as u32;
                let mut dt = v.int("data_types") as i32 as u32;
                if enabled {
                    flags |= use_bit;
                } else {
                    flags &= !use_bit;
                    dt &= !clear_mask;
                }
                let next_flags = i64::from(flags as i32);
                let next_dt = i64::from(dt as i32);
                self.edit(move |e| {
                    e.int(key, "flags", next_flags)?;
                    e.int(key, "data_types", next_dt)
                })?;
            }
            "data_types_verts"
            | "data_types_edges"
            | "data_types_loops"
            | "data_types_polys" => {
                let names: Vec<&str> = if let Some(s) = value.as_str() {
                    vec![s]
                } else if let Some(arr) = value.as_array() {
                    let mut list = Vec::with_capacity(arr.len());
                    for item in arr {
                        list.push(
                            item.as_str()
                                .ok_or_else(|| ShimError::value("expected enum flag string"))?,
                        );
                    }
                    list
                } else {
                    return Err(ShimError::value(
                        "expected an array of enum flag strings or a single flag string",
                    ));
                };
                let (domain_mask, use_bit, table): (u32, u32, &[(&str, u32)]) = match path {
                    "data_types_verts" => (
                        VERT_ALL,
                        USE_VERT,
                        &[
                            ("VGROUP_WEIGHTS", 1 << 0),
                            ("BEVEL_WEIGHT_VERT", 1 << 3),
                            ("COLOR_VERTEX", (1 << 16) | (1 << 27)),
                        ],
                    ),
                    "data_types_edges" => (
                        EDGE_ALL,
                        USE_EDGE,
                        &[
                            ("SHARP_EDGE", 1 << 8),
                            ("SEAM", 1 << 9),
                            ("CREASE", 1 << 10),
                            ("BEVEL_WEIGHT_EDGE", 1 << 11),
                            ("FREESTYLE_EDGE", 1 << 12),
                        ],
                    ),
                    "data_types_loops" => (
                        LOOP_ALL,
                        USE_LOOP,
                        &[
                            ("CUSTOM_NORMAL", 1 << 17),
                            ("COLOR_CORNER", (1 << 28) | (1 << 29)),
                            ("UV", 1 << 24),
                        ],
                    ),
                    _ => (
                        POLY_ALL,
                        USE_POLY,
                        &[
                            ("SMOOTH", 1 << 25),
                            ("POLY_SMOOTH", 1 << 25),
                            ("FREESTYLE_FACE", 1 << 26),
                            ("MATERIAL", 1 << 30),
                        ],
                    ),
                };
                let mut bits = 0u32;
                for label in names {
                    let found = table
                        .iter()
                        .find(|(item, _)| *item == label)
                        .ok_or_else(|| ShimError::value(path))?
                        .1;
                    bits |= found;
                }
                let mut dt = (v.int("data_types") as i32 as u32 & !domain_mask) | bits;
                let mut flags = v.int("flags") as i32 as u32;
                if bits != 0 {
                    flags |= use_bit;
                }
                // Keep UI flags consistent with remaining active bits.
                if dt & VERT_ALL != 0 {
                    flags |= USE_VERT;
                }
                if dt & EDGE_ALL != 0 {
                    flags |= USE_EDGE;
                }
                if dt & LOOP_ALL != 0 {
                    flags |= USE_LOOP;
                }
                if dt & POLY_ALL != 0 {
                    flags |= USE_POLY;
                }
                let _ = &mut dt;
                let next_dt = i64::from(dt as i32);
                let next_flags = i64::from(flags as i32);
                self.edit(move |e| {
                    e.int(key, "data_types", next_dt)?;
                    e.int(key, "flags", next_flags)
                })?;
            }
            "layers_vgroup_select_src"
            | "layers_vcol_loop_select_src"
            | "layers_uv_select_src"
            | "layers_vcol_vert_select_src" => {
                let slot = match path {
                    "layers_vgroup_select_src" => 0usize,
                    "layers_vcol_loop_select_src" => 2,
                    "layers_uv_select_src" => 3,
                    _ => 4,
                };
                let code: i32 = if let Some(n) = value.as_i64() {
                    let idx = i32::try_from(n).map_err(|_| ShimError::range(path))?;
                    if idx < 0 && !matches!(idx, -1 | -2 | -257 | -258) {
                        return Err(ShimError::range(path));
                    }
                    idx
                } else if let Some(s) = value.as_str() {
                    match s {
                        "ACTIVE" => -1,
                        "ALL" => -2,
                        "BONE_SELECT" => -257,
                        "BONE_DEFORM" => -258,
                        name => {
                            let names = self.dt_layer_names(v.ptr("ob_source"), slot);
                            let idx = names
                                .iter()
                                .position(|n| n == name)
                                .ok_or_else(|| ShimError::value(path))?;
                            i32::try_from(idx).map_err(|_| ShimError::range(path))?
                        }
                    }
                } else {
                    return Err(ShimError::value(path));
                };
                self.write_dt_layer_slot(key, "layers_select_src", slot, code)?;
            }
            "layers_vgroup_select_dst"
            | "layers_vcol_loop_select_dst"
            | "layers_uv_select_dst"
            | "layers_vcol_vert_select_dst" => {
                let slot = match path {
                    "layers_vgroup_select_dst" => 0usize,
                    "layers_vcol_loop_select_dst" => 2,
                    "layers_uv_select_dst" => 3,
                    _ => 4,
                };
                let code: i32 = if let Some(n) = value.as_i64() {
                    let idx = i32::try_from(n).map_err(|_| ShimError::range(path))?;
                    if idx < 0 && !(-3..=-1).contains(&idx) {
                        return Err(ShimError::range(path));
                    }
                    idx
                } else if let Some(s) = value.as_str() {
                    match s {
                        "ACTIVE" => -1,
                        "NAME" => -2,
                        "INDEX" => -3,
                        name => {
                            let names = self.dt_layer_names(h.owner(), slot);
                            let idx = names
                                .iter()
                                .position(|n| n == name)
                                .ok_or_else(|| ShimError::value(path))?;
                            i32::try_from(idx).map_err(|_| ShimError::range(path))?
                        }
                    }
                } else {
                    return Err(ShimError::value(path));
                };
                self.write_dt_layer_slot(key, "layers_select_dst", slot, code)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn write_dt_layer_slot(
        &mut self,
        key: Key,
        field: &'static str,
        slot: usize,
        code: i32,
    ) -> Result<()> {
        self.edit(move |e| {
            let endian = e.file.header().endian;
            let dst = e.field(key, field)?;
            let start = slot * 4;
            let slice = dst
                .get_mut(start..start + 4)
                .ok_or_else(|| ShimError::range(field))?;
            match endian {
                ba_data_abi::blend::Endian::Little => slice.copy_from_slice(&code.to_le_bytes()),
                ba_data_abi::blend::Endian::Big => slice.copy_from_slice(&code.to_be_bytes()),
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{RNA_DRIVEN, RNA_READ_ONLY, ResetSpec};

    fn factory() -> Result<NativeEngine> {
        NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )
    }

    /// A scene Blender 5.3 saved, with a material: the renderer's profile of the scene is
    /// recorded when a material is lowered.
    fn saved_by_blender() -> Result<NativeEngine> {
        let mut engine =
            NativeEngine::from_bytes(include_bytes!("../../../../blood/ba-blend/testdata/cloth.blend"))?;
        engine.create(Kind::Material, "Paint")?;
        Ok(engine)
    }

    /// The Cycles numbers the renderer takes from the evaluated scene: bounces first, the
    /// film exposure tenth.
    fn render_profile(engine: &NativeEngine) -> Vec<String> {
        let scene = crate::scene::rebuild(&engine.snapshot()).unwrap();
        let line = scene
            .provenance
            .lines()
            .find_map(|line| line.strip_prefix("cycles-v1 "))
            .unwrap_or_else(|| panic!("no profile in {:?}", scene.provenance));
        line.split(' ').map(str::to_owned).collect()
    }

    fn system_cycles(engine: &NativeEngine) -> Vec<(String, i64, u64)> {
        let scene = engine.active_scene().unwrap();
        system_group(engine.value(scene).unwrap(), "cycles")
            .map(|group| {
                assert_eq!(group.int("len") as usize, group.list("data.group").count());
                group
                    .list("data.group")
                    .map(|p| (p.string("name").to_owned(), p.int("type"), p.old()))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn cycles_settings_of_a_blender_5_file_reach_the_renderer() -> Result<()> {
        let mut engine = saved_by_blender()?;
        let scene = engine.active_scene()?;
        // Blender 5 keeps the add-on's settings in the scene's system properties.
        let before = system_cycles(&engine);
        assert_eq!(before.len(), 1);
        assert_eq!((before[0].0.as_str(), before[0].1), ("sampling_pattern", 1));
        let custom = engine.idprop_keys(scene)?;
        assert!(!custom.iter().any(|key| key == "cycles"));
        let profile = render_profile(&engine);
        assert_eq!((profile[0].as_str(), profile[9].as_str()), ("12", "1"));

        engine.set_json(scene, "cycles.max_bounces", json!(3))?;
        engine.set_json(scene, "cycles.film_exposure", json!(2.5))?;
        engine.set_json(scene, "cycles.samples", json!(64))?;
        engine.set_json(scene, "cycles.use_denoising", json!(false))?;
        engine.set_json(scene, "cycles.device", json!("GPU"))?;
        engine.set_json(scene, "cycles.sampling_pattern", json!(2))?;
        for engine in [&engine, &NativeEngine::from_bytes(engine.exact_save())?] {
            let scene = engine.active_scene()?;
            let profile = render_profile(engine);
            assert_eq!((profile[0].as_str(), profile[9].as_str()), ("3", "2.5"));
            assert_eq!(engine.get_json(scene, "cycles.max_bounces")?, json!(3));
            assert_eq!(engine.get_json(scene, "cycles.film_exposure")?, json!(2.5));
            assert_eq!(engine.get_json(scene, "cycles.samples")?, json!(64));
            assert_eq!(
                engine.get_json(scene, "cycles.use_denoising")?,
                json!(false)
            );
            assert_eq!(engine.get_json(scene, "cycles.device")?, json!("GPU"));
            assert_eq!(
                engine.get_json(scene, "cycles.sampling_pattern")?,
                json!("BLUE_NOISE")
            );
            assert_eq!(
                engine.scene_cycles_setting(scene, "seed")?,
                None,
                "a setting never stored"
            );
            // Nothing was written among the custom properties.
            assert_eq!(engine.idprop_keys(scene)?, custom);
        }
        // The member that was there is set in place; the new ones follow it, a number
        // with a fraction as a double.
        let after = system_cycles(&engine);
        assert_eq!(after[0], ("sampling_pattern".to_owned(), 1, before[0].2));
        let stored: Vec<_> = after.iter().map(|m| (m.0.as_str(), m.1)).collect();
        assert_eq!(
            stored[1..],
            [
                ("max_bounces", 1),
                ("film_exposure", 8),
                ("samples", 1),
                ("use_denoising", 1),
                ("device", 1)
            ]
        );
        // A member keeps its type where the new value fits it.
        engine.set_json(scene, "cycles.film_exposure", json!(4))?;
        assert_eq!(system_cycles(&engine)[2].1, 8);
        assert_eq!(engine.get_json(scene, "cycles.film_exposure")?, json!(4.0));
        assert_eq!(render_profile(&engine)[9], "4");
        Ok(())
    }

    #[test]
    fn a_cycles_setting_is_a_number_a_boolean_or_a_string_in_the_system_group() -> Result<()> {
        let mut engine = saved_by_blender()?;
        let scene = engine.active_scene()?;
        engine.set_json(scene, "cycles.note", json!("draft"))?;
        engine.set_json(scene, "cycles.flag", json!(true))?;
        assert_eq!(engine.get_json(scene, "cycles.note")?, json!("draft"));
        assert_eq!(engine.get_json(scene, "cycles.flag")?, json!(1));
        let members = system_cycles(&engine);
        assert_eq!((members[1].1, members[2].1), (0, 10));
        let text = engine
            .value(scene)
            .map(|id| group_member(system_group(id, "cycles").unwrap(), "note").unwrap())?
            .ptr("data.pointer");
        assert!(engine.value(scene)?.block(text).is_some());
        // Set to a number, the member is that number and its text is gone.
        engine.set_json(scene, "cycles.note", json!(7))?;
        assert_eq!(engine.get_json(scene, "cycles.note")?, json!(7));
        assert_eq!(system_cycles(&engine)[1].1, 1);
        assert!(engine.value(scene)?.block(text).is_none());
        // A boolean stays one.
        engine.set_json(scene, "cycles.flag", json!(0))?;
        assert_eq!(system_cycles(&engine)[2].1, 10);
        let before = engine.exact_save().to_vec();
        for refused in [json!([1, 2]), json!({"a": 1}), json!(null)] {
            assert!(engine.set_json(scene, "cycles.note", refused).is_err());
            assert_eq!(engine.exact_save(), before);
        }
        let long = format!("cycles.{}", "n".repeat(64));
        assert!(engine.set_json(scene, &long, json!(1)).is_err());
        assert_eq!(engine.exact_save(), before);
        Ok(())
    }

    #[test]
    fn a_copy_of_the_cycles_group_among_custom_properties_is_kept_in_step() -> Result<()> {
        let mut engine = saved_by_blender()?;
        let scene = engine.active_scene()?;
        // What a file from before the settings moved still carries.
        engine.idprop_set(scene, "cycles", json!({"max_bounces": 9, "samples": 7}))?;
        // The renderer and the getter read the system group, which holds neither.
        assert_eq!(render_profile(&engine)[0], "12");
        assert_eq!(engine.get_json(scene, "cycles.samples")?, json!(4096));
        engine.set_json(scene, "cycles.max_bounces", json!(3))?;
        assert_eq!(render_profile(&engine)[0], "3");
        assert_eq!(engine.get_json(scene, "cycles.max_bounces")?, json!(3));
        assert_eq!(
            engine.idprop_get(scene, "cycles")?,
            json!({"max_bounces": 3, "samples": 7})
        );
        // A value neither place can hold changes neither.
        let before = engine.exact_save().to_vec();
        assert!(
            engine
                .set_json(scene, "cycles.max_bounces", json!([1]))
                .is_err()
        );
        assert_eq!(engine.exact_save(), before);
        Ok(())
    }

    #[test]
    fn cycles_settings_without_a_system_group_are_custom_properties() -> Result<()> {
        let mut engine = factory()?;
        let scene = engine.active_scene()?;
        assert!(system_cycles(&engine).is_empty());
        assert_eq!(render_profile(&engine)[0], "12");
        engine.set_json(scene, "cycles.samples", json!(32))?;
        engine.set_json(scene, "cycles.max_bounces", json!(5))?;
        assert_eq!(
            engine.idprop_get(scene, "cycles")?,
            json!({"samples": 32, "max_bounces": 5})
        );
        assert!(system_cycles(&engine).is_empty());
        assert_eq!(engine.get_json(scene, "cycles.samples")?, json!(32));
        assert_eq!(
            engine.scene_cycles_setting(scene, "max_bounces")?,
            Some(json!(5))
        );
        assert_eq!(render_profile(&engine)[0], "5");
        Ok(())
    }

    fn set_curve_path(
        engine: &mut NativeEngine,
        owner: u64,
        curve: Handle,
        path: &str,
        array_index: i32,
    ) -> Result<()> {
        let mut raw = path.as_bytes().to_vec();
        raw.push(0);
        let curve_old = curve.old();
        engine.edit(move |e| {
            let curve_key = Key::data(owner, curve_old);
            let old_path = e.value(curve_key)?.ptr("rna_path");
            let key = e.raw(owner, &raw)?;
            e.ptr(curve_key, "rna_path", key.old)?;
            e.int(curve_key, "array_index", i64::from(array_index))?;
            if old_path != 0 && old_path != key.old {
                let _ = e.delete(Key::data(owner, old_path));
            }
            Ok(())
        })
    }

    fn attach_tree_driver(
        engine: &mut NativeEngine,
        material: Handle,
        tree: Handle,
        path: &str,
    ) -> Result<()> {
        let owner = material.old();
        let mut raw = path.as_bytes().to_vec();
        raw.push(0);
        let tree_old = tree.old();
        engine.edit(move |e| {
            let tree_key = Key::data(owner, tree_old);
            let adt = e.add(owner, "AnimData", 1)?;
            e.ptr(tree_key, "adt", adt.old)?;
            let curve = e.add(owner, "FCurve", 1)?;
            let path_key = e.raw(owner, &raw)?;
            e.ptr(curve, "rna_path", path_key.old)?;
            e.int(curve, "array_index", 0)?;
            e.int(curve, "flag", 0)?;
            e.push(adt, "drivers", curve)?;
            Ok(())
        })
    }

    #[test]
    fn bone_rest_fields_reject_writes_as_read_only() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let arm = engine.create(Kind::Armature, "Rig")?;
        let bone = engine.create_bone(arm, "Root", [0., 0., 0.], [0., 0., 1.], None)?;
        let head = engine.get_json(bone, "head")?;
        assert_eq!(
            engine
                .set_json(bone, "head", json!([1.0, 0.0, 0.0]))
                .unwrap_err()
                .kind,
            RNA_READ_ONLY
        );
        assert_eq!(
            engine
                .set_json(bone, "tail", json!([0.0, 0.0, 2.0]))
                .unwrap_err()
                .kind,
            RNA_READ_ONLY
        );
        assert_eq!(
            engine.set_json(bone, "roll", json!(0.5)).unwrap_err().kind,
            RNA_READ_ONLY
        );
        assert_eq!(
            engine
                .set_vec(bone, "head", &[1., 0., 0.])
                .unwrap_err()
                .kind,
            RNA_READ_ONLY
        );
        assert_eq!(engine.get_json(bone, "head")?, head);
        Ok(())
    }

    #[test]
    fn check_driven_honours_array_index_for_element_writes() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "location", 0)?[0];
        set_curve_path(&mut engine, cube.old(), curve, "location", 0)?;
        engine.rna_set_f64("D.objects[\"Cube\"].location[1]", 3.0)?;
        assert_eq!(engine.get_json(cube, "location")?, json!([0.0, 3.0, 0.0]));
        assert_eq!(
            engine
                .rna_set_f64("D.objects[\"Cube\"].location[0]", 4.0)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        assert_eq!(
            engine
                .set_vec(cube, "location", &[1., 2., 3.])
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let curve = engine.driver_add(cube, "location", 1)?[0];
        set_curve_path(&mut engine, cube.old(), curve, "location", 1)?;
        assert_eq!(
            engine
                .rna_set_f64("D.objects[\"Cube\"].location[1]", 5.0)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        engine.rna_set_f64("D.objects[\"Cube\"].location[0]", 2.0)?;
        Ok(())
    }

    #[test]
    fn check_driven_resolves_nested_records_and_pointer_paths() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let _modifier = engine.create_modifier(cube, "SUBSURF", "Sub")?;
        let cube_curve = engine.driver_add(cube, "location", 0)?[0];
        set_curve_path(
            &mut engine,
            cube.old(),
            cube_curve,
            "modifiers[\"Sub\"].levels",
            0,
        )?;
        assert_eq!(
            engine
                .rna_set_i32("D.objects[\"Cube\"].modifiers[\"Sub\"].levels", 3)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let a = engine.create(Kind::Object, "A")?;
        let _b = engine.create(Kind::Object, "B")?;
        let _constraint = engine.create_constraint(a, "COPY_LOCATION", "CL")?;
        let a_curve = engine.driver_add(a, "location", 0)?[0];
        set_curve_path(
            &mut engine,
            a.old(),
            a_curve,
            "constraints[\"CL\"].influence",
            0,
        )?;
        assert_eq!(
            engine
                .rna_set_f64("D.objects[\"A\"].constraints[\"CL\"].influence", 0.5)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let long = format!("[\"{}\"]", "q".repeat(1100));
        set_curve_path(&mut engine, cube.old(), cube_curve, &long, 0)?;
        assert_eq!(
            engine.check_driven(cube, &long).unwrap_err().kind,
            RNA_DRIVEN
        );
        let mat = engine.create(Kind::Material, "Mat")?;
        engine.enable_nodes(mat)?;
        let tree = engine.node_tree(mat)?.unwrap();
        let bsdf = engine.find_node(tree, "Principled BSDF")?;
        let rough = engine.find_socket(bsdf, "Roughness")?;
        attach_tree_driver(
            &mut engine,
            mat,
            tree,
            "nodes[\"Principled BSDF\"].inputs[\"Roughness\"].default_value",
        )?;
        assert_eq!(
            engine
                .set_f64(rough, "default_value", 0.25)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        let mat = engine.create(Kind::Material, "Mat2")?;
        engine.enable_nodes(mat)?;
        let tree = engine.node_tree(mat)?.unwrap();
        let node = engine.find_node(tree, "Principled BSDF")?;
        attach_tree_driver(&mut engine, mat, tree, "nodes[\"Principled BSDF\"].label")?;
        assert_eq!(
            engine.set_str(node, "label", "Renamed").unwrap_err().kind,
            RNA_DRIVEN
        );
        Ok(())
    }

    #[test]
    fn use_nodes_toggles_material_and_world() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let mat = engine.create(Kind::Material, "Mat")?;
        assert_eq!(engine.get_json(mat, "use_nodes")?, json!(true));
        assert_eq!(engine.value(mat)?.int("use_nodes"), 1);
        engine.set_bool(mat, "use_nodes", false)?;
        assert_eq!(engine.get_json(mat, "use_nodes")?, json!(false));
        assert_eq!(engine.value(mat)?.int("use_nodes"), 0);
        engine.set_bool(mat, "use_nodes", true)?;
        assert_eq!(engine.get_json(mat, "use_nodes")?, json!(true));
        let world = engine.create(Kind::World, "W")?;
        assert_eq!(engine.get_json(world, "use_nodes")?, json!(true));
        assert!(engine.node_tree(world)?.is_some());
        engine.set_bool(world, "use_nodes", false)?;
        assert_eq!(engine.get_json(world, "use_nodes")?, json!(false));
        engine.set_bool(world, "use_nodes", true)?;
        assert_eq!(engine.get_json(world, "use_nodes")?, json!(true));
        Ok(())
    }

    #[test]
    fn name_writes_deduplicate_siblings_and_rename_other_ids() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let first = engine.create_modifier(cube, "SUBSURF", "Sub")?;
        let second = engine.create_modifier(cube, "SUBSURF", "Sub")?;
        assert_eq!(engine.value(first)?.string("modifier.name"), "Sub");
        assert_eq!(engine.value(second)?.string("modifier.name"), "Sub.001");
        engine.set_str(second, "name", "Sub")?;
        assert_eq!(engine.value(second)?.string("modifier.name"), "Sub.001");

        let a = engine.create(Kind::Object, "A")?;
        let _c1 = engine.create_constraint(a, "COPY_LOCATION", "CL")?;
        let c2 = engine.create_constraint(a, "COPY_LOCATION", "CL")?;
        assert_eq!(engine.value(c2)?.string("name"), "CL.001");
        engine.set_str(c2, "name", "CL")?;
        assert_eq!(engine.value(c2)?.string("name"), "CL.001");

        let mat = engine.create(Kind::Material, "Mat")?;
        engine.remove_node_tree(mat)?;
        let tree = engine.create_node_tree(mat, "Tree")?;
        let _n1 = engine.create_node(tree, "ShaderNodeBump", "N")?;
        let n2 = engine.create_node(tree, "ShaderNodeBump", "N")?;
        assert_eq!(engine.value(n2)?.string("name"), "N.001");
        engine.set_str(n2, "name", "N")?;
        assert_eq!(engine.value(n2)?.string("name"), "N.001");

        let arm = engine.create(Kind::Armature, "Rig")?;
        let b1 = engine.create_bone(arm, "B", [0., 0., 0.], [0., 0., 1.], None)?;
        let b2 = engine.create_bone(arm, "B", [0., 0., 1.], [0., 0., 2.], Some(b1))?;
        assert_eq!(engine.value(b2)?.string("name"), "B.001");
        engine.set_str(b2, "name", "B")?;
        assert_eq!(engine.value(b2)?.string("name"), "B.001");

        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../blood/ba-blend/testdata/surfaces.blend"
        );
        let bytes = std::fs::read(path)?;
        let mut fixture = NativeEngine::from_bytes(&bytes)?;
        let curve = fixture.resolve("D.curves[0]")?;
        fixture.set_str(curve, "name", "RenamedCurve")?;
        assert_eq!(fixture.value(curve)?.id_name(), "RenamedCurve");
        assert!(fixture.value(curve)?.string("id.name").starts_with("CU"));
        Ok(())
    }

    #[test]
    fn socket_default_write_notes_animated_write() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let mat = engine.create(Kind::Material, "Mat")?;
        engine.remove_node_tree(mat)?;
        let tree = engine.create_node_tree(mat, "MatTree")?;
        let node = engine.create_node(tree, "ShaderNodeValue", "Value")?;
        let socket = engine.create_output_socket(node, "NodeSocketFloat", "Value", "Value")?;
        engine.set_socket_float(socket, 0.5)?;
        engine.keyframe_insert(socket, "default_value", 0, Some(1.0))?;
        assert!(engine.animated_writes().is_empty());
        engine.set_f64(socket, "default_value", 0.2)?;
        let report = engine.animated_writes();
        assert_eq!(report.len(), 1, "{report:?}");
        assert_eq!(
            report[0]["data_path"],
            json!("nodes[\"Value\"].outputs[\"Value\"].default_value")
        );
        Ok(())
    }

    #[test]
    fn check_driven_resolves_pose_channel_prefix() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let armature = engine.create(Kind::Armature, "Arm")?;
        let _bone = engine.create_bone(armature, "B", [0., 0., 0.], [0., 0., 1.], None)?;
        let rig = engine.create_object("Rig", Some(armature))?;
        let rig_old = rig.old();
        let channel_old = engine.edit(move |e| {
            let pose = e.add(rig_old, "bPose", 1)?;
            let channel = e.add(rig_old, "bPoseChannel", 1)?;
            e.string(channel, "name", "B")?;
            e.ptr(Key::id(rig_old), "pose", pose.old)?;
            e.push(Key::data(rig_old, pose.old), "chanbase", channel)?;
            Ok(channel.old)
        })?;
        let channel = engine.handle(Key::data(rig_old, channel_old))?;
        let curve = engine.driver_add(rig, "location", 0)?[0];
        set_curve_path(&mut engine, rig_old, curve, "pose.bones[\"B\"].location", 0)?;
        assert_eq!(
            engine.check_driven(channel, "location").unwrap_err().kind,
            RNA_DRIVEN
        );
        assert_eq!(
            engine
                .set_json(channel, "location", json!([1.0, 0.0, 0.0]))
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        Ok(())
    }

    #[test]
    fn socket_component_write_only_checks_target_component() -> Result<()> {
        let mut engine = factory()?;
        let mat = engine.create(Kind::Material, "Mat")?;
        engine.enable_nodes(mat)?;
        let tree = engine.node_tree(mat)?.unwrap();
        let bsdf = engine.find_node(tree, "Principled BSDF")?;
        let base = engine.find_socket(bsdf, "Base Color")?;
        let _curve = engine.driver_add(base, "default_value", 1)?;
        let path = "D.materials[\"Mat\"].node_tree.nodes[\"Principled BSDF\"].inputs[\"Base Color\"].default_value";
        engine.rna_set_f64(&format!("{path}[0]"), 0.25)?;
        assert_eq!(
            engine
                .rna_set_f64(&format!("{path}[1]"), 0.5)
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        assert_eq!(
            engine
                .set_vec(base, "default_value", &[0.1, 0.2, 0.3, 0.4])
                .unwrap_err()
                .kind,
            RNA_DRIVEN
        );
        Ok(())
    }

    #[test]
    fn node_location_uses_available_schema_fields() -> Result<()> {
        let mut engine = factory()?;
        let (has_location, has_locx, has_locy) = {
            let dna = engine.document().dna();
            let sdna = dna
                .find("bNode")
                .ok_or_else(|| ShimError::missing("bNode"))?;
            (
                dna.field(sdna, "location").is_some(),
                dna.field(sdna, "locx").is_some(),
                dna.field(sdna, "locy").is_some(),
            )
        };
        assert!(has_location || (has_locx && has_locy));
        let mat = engine.create(Kind::Material, "Mat")?;
        engine.remove_node_tree(mat)?;
        let tree = engine.create_node_tree(mat, "Tree")?;
        let node = engine.create_node_at(tree, "ShaderNodeMath", "Math", [1.0, 2.0])?;
        assert_eq!(engine.get_json(node, "location")?, json!([1.0, 2.0]));
        engine.set_json(node, "location", json!([5.0, 6.0]))?;
        assert_eq!(engine.get_json(node, "location")?, json!([5.0, 6.0]));
        if has_location {
            assert_eq!(engine.value(node)?.floats::<2>("location"), [5.0, 6.0]);
        }
        if has_locx {
            assert!((engine.value(node)?.float("locx") - 5.0).abs() < 1e-6);
        }
        if has_locy {
            assert!((engine.value(node)?.float("locy") - 6.0).abs() < 1e-6);
        }

        Ok(())
    }

    #[test]
    fn mask_modifier_maps_vertex_group_and_threshold() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let modifier = engine.create_modifier(cube, "MASK", "Mask")?;
        engine.set_json(modifier, "vertex_group", json!("Keep"))?;
        assert_eq!(engine.get_json(modifier, "vertex_group")?, json!("Keep"));
        assert_eq!(engine.value(modifier)?.string("vgroup"), "Keep");
        engine.set_json(modifier, "threshold", json!(0.25))?;
        assert_eq!(engine.get_json(modifier, "threshold")?, json!(0.25));
        engine.set_json(modifier, "invert_vertex_group", json!(true))?;
        assert_eq!(engine.get_json(modifier, "invert_vertex_group")?, json!(true));
        Ok(())
    }
}
