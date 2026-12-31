//! Full Cycles baking API for native-engine and standalone document scenes.
use super::*;
use ba_data_abi::blend::mesh::Mesh as BlendMesh;
use ba_core::dom::eval::EvaluatedMesh;
use ba_core::dom::{Kind, NativeEngine};
use ba_data_abi::scene_graph::shader::{Link as ShaderLink, Node as ShaderNode, Value as ShaderValue};
use ba_data_abi::scene_graph::{
    Affine, Camera as GraphCamera, Entity as GraphEntity, Id, Mesh as GraphMesh,
    Scene as GraphScene, Snapshot, wire,
};
use serde_json::{Map as JsonMap, Value as JsonValue, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::CStr;
use std::io::Cursor;
use std::path::Path;
use std::process::{Command, Stdio};

const PASSES: &[&str] = &[
    "COMBINED",
    "DIFFUSE",
    "GLOSSY",
    "TRANSMISSION",
    "EMIT",
    "NORMAL",
    "AO",
    "ROUGHNESS",
    "SHADOW",
    "UV",
    "ENVIRONMENT",
    "POSITION",
];
const PASS_FILTERS: &[&str] = &[
    "DIRECT",
    "INDIRECT",
    "COLOR",
    "DIFFUSE",
    "GLOSSY",
    "TRANSMISSION",
    "SUBSURFACE",
    "AO",
    "EMIT",
    "NONE",
];
const MARGIN_TYPES: &[&str] = &["EXTEND", "ADJACENT_FACES"];
const NORMAL_SPACES: &[&str] = &["TANGENT", "OBJECT", "WORLD"];
const NORMAL_SWIZZLES: &[&str] = &["POS_X", "POS_Y", "POS_Z", "NEG_X", "NEG_Y", "NEG_Z"];
const DEVICES: &[&str] = &[
    "AUTO", "GPU", "CPU", "METAL", "OPTIX", "CUDA", "HIP", "ONEAPI",
];
const OPTION_KEYS: &[&str] = &[
    "type",
    "pass_filter",
    "uv_layer",
    "uv_map",
    "width",
    "height",
    "samples",
    "margin",
    "margin_type",
    "normal_space",
    "normal_r",
    "normal_g",
    "normal_b",
    "normal_swizzle",
    "material_slots",
    "use_selected_to_active",
    "use_cage",
    "cage_object",
    "cage_extrusion",
    "max_ray_distance",
    "device",
    "format",
    "path",
    "image_name",
    "frame",
    "unwrap",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Auto,
    Exr32,
    Png16,
    Png8,
}

impl OutputFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Exr32 => "exr32",
            Self::Png16 => "png16",
            Self::Png8 => "png8",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedFormat {
    Exr32,
    Png16,
    Png8,
}

impl ResolvedFormat {
    fn is_exr(self) -> bool {
        matches!(self, Self::Exr32)
    }
}

#[derive(Clone, Debug)]
struct BakeOpts {
    pass: String,
    pass_filter: String,
    uv_layer: Option<String>,
    width: u32,
    height: u32,
    samples: u32,
    margin: u32,
    margin_type: String,
    normal_space: String,
    normal_r: String,
    normal_g: String,
    normal_b: String,
    material_slots: Vec<u32>,
    use_selected_to_active: bool,
    use_cage: bool,
    cage_object: Option<String>,
    cage_extrusion: f32,
    max_ray_distance: f32,
    device: String,
    format: OutputFormat,
    path: Option<String>,
    image_name: Option<String>,
    frame: Option<u32>,
    unwrap: bool,
}

struct EngineExport {
    snapshot: Snapshot,
    entity: Id,
    sources: Vec<Id>,
    cage: Option<Id>,
}

struct BakedImage {
    bytes: Vec<u8>,
    format: ResolvedFormat,
}

/// # Safety
/// `opts_json` is null or a readable NUL-terminated UTF-8 string.
unsafe fn options_json(opts_json: *const c_char) -> Result<JsonValue> {
    if opts_json.is_null() {
        return Ok(json!({}));
    }
    // SAFETY: the caller guarantees a readable NUL-terminated string.
    let text = unsafe { CStr::from_ptr(opts_json) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8 in bake options"))?;
    if text.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(text)
        .map_err(|error| invalid(&format!("invalid bake options JSON: {error}")))
}

fn opt_u32(map: &JsonMap<String, JsonValue>, key: &str, default: u32) -> Result<u32> {
    match map.get(key) {
        None => Ok(default),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| invalid(&format!("{key} must be a non-negative integer")))?;
            u32::try_from(number).map_err(|_| invalid(&format!("{key} is out of range")))
        }
    }
}

fn opt_positive_u32(map: &JsonMap<String, JsonValue>, key: &str, default: u32) -> Result<u32> {
    let value = opt_u32(map, key, default)?;
    if value == 0 {
        return Err(invalid(&format!("{key} must be positive")));
    }
    Ok(value)
}

fn opt_bool(map: &JsonMap<String, JsonValue>, key: &str, default: bool) -> Result<bool> {
    match map.get(key) {
        None => Ok(default),
        Some(JsonValue::Bool(value)) => Ok(*value),
        Some(_) => Err(invalid(&format!("{key} must be a boolean"))),
    }
}

fn opt_nonneg_f32(map: &JsonMap<String, JsonValue>, key: &str, default: f32) -> Result<f32> {
    match map.get(key) {
        None => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| invalid(&format!("{key} must be a number")))?;
            if !number.is_finite() || number < 0.0 {
                return Err(invalid(&format!("{key} must be finite and non-negative")));
            }
            let value = number as f32;
            if !value.is_finite() {
                return Err(invalid(&format!("{key} is out of range")));
            }
            Ok(value)
        }
    }
}

fn opt_text(map: &JsonMap<String, JsonValue>, key: &str) -> Result<Option<String>> {
    match map.get(key) {
        None => Ok(None),
        Some(JsonValue::String(value)) if !value.is_empty() => Ok(Some(value.clone())),
        Some(JsonValue::String(_)) => Err(invalid(&format!("{key} must not be empty"))),
        Some(_) => Err(invalid(&format!("{key} must be a string"))),
    }
}

fn opt_enum(
    map: &JsonMap<String, JsonValue>,
    key: &str,
    default: &str,
    allowed: &[&str],
    label: &str,
) -> Result<String> {
    match map.get(key) {
        None => Ok(default.to_owned()),
        Some(JsonValue::String(value)) if allowed.contains(&value.as_str()) => Ok(value.clone()),
        Some(JsonValue::String(_)) => Err(invalid(&format!("invalid {label}"))),
        Some(_) => Err(invalid(&format!("{key} must be a string"))),
    }
}

fn parse_pass_filter(map: &JsonMap<String, JsonValue>) -> Result<String> {
    let raw: Vec<String> = match map.get("pass_filter") {
        None => Vec::new(),
        Some(JsonValue::String(text)) => vec![text.clone()],
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(
                    item.as_str()
                        .ok_or_else(|| invalid("pass_filter entries must be strings"))?
                        .to_owned(),
                );
            }
            out
        }
        Some(_) => return Err(invalid("pass_filter must be a string or array of strings")),
    };
    let mut tokens = Vec::new();
    let mut seen = BTreeSet::new();
    for item in &raw {
        for token in item
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
        {
            if !PASS_FILTERS.contains(&token) {
                return Err(invalid(&format!(
                    "invalid pass_filter token '{token}'; expected one of {}",
                    PASS_FILTERS.join(", ")
                )));
            }
            if seen.insert(token.to_owned()) {
                tokens.push(token.to_owned());
            }
        }
    }
    Ok(tokens.join(","))
}

fn parse_swizzle_axis(raw: &str) -> Result<String> {
    let axis = raw.trim();
    if NORMAL_SWIZZLES.contains(&axis) {
        Ok(axis.to_owned())
    } else {
        Err(invalid(&format!(
            "invalid normal_swizzle axis '{axis}'; expected one of {}",
            NORMAL_SWIZZLES.join(", ")
        )))
    }
}

fn parse_normal_swizzle(map: &JsonMap<String, JsonValue>) -> Result<Option<[String; 3]>> {
    match map.get("normal_swizzle") {
        None => Ok(None),
        Some(JsonValue::String(value)) => {
            let parts: Vec<&str> = value.split(',').map(str::trim).collect();
            let [r, g, b] = parts.as_slice() else {
                return Err(invalid(
                    "invalid normal_swizzle: expected three comma-separated axes",
                ));
            };
            Ok(Some([
                parse_swizzle_axis(r)?,
                parse_swizzle_axis(g)?,
                parse_swizzle_axis(b)?,
            ]))
        }
        Some(JsonValue::Array(items)) => {
            if items.len() != 3 {
                return Err(invalid("invalid normal_swizzle: expected three axes"));
            }
            let mut axes = [String::new(), String::new(), String::new()];
            for (slot, item) in axes.iter_mut().zip(items) {
                let raw = item
                    .as_str()
                    .ok_or_else(|| invalid("normal_swizzle entries must be strings"))?;
                *slot = parse_swizzle_axis(raw)?;
            }
            Ok(Some(axes))
        }
        Some(_) => Err(invalid(
            "normal_swizzle must be a string or array of three strings",
        )),
    }
}

fn parse_material_slots(map: &JsonMap<String, JsonValue>) -> Result<Vec<u32>> {
    match map.get("material_slots") {
        None => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => {
            let mut slots = Vec::with_capacity(items.len());
            for item in items {
                let slot = item.as_u64().ok_or_else(|| {
                    invalid("material_slots entries must be non-negative integers")
                })?;
                slots.push(
                    u32::try_from(slot).map_err(|_| invalid("material slot index out of range"))?,
                );
            }
            Ok(slots)
        }
        Some(_) => Err(invalid("material_slots must be an array")),
    }
}

fn parse_frame(map: &JsonMap<String, JsonValue>) -> Result<Option<u32>> {
    match map.get("frame") {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| invalid("frame must be a non-negative integer"))?;
            let frame = u32::try_from(number).map_err(|_| invalid("frame outside scene range"))?;
            i32::try_from(frame).map_err(|_| invalid("frame outside scene range"))?;
            Ok(Some(frame))
        }
    }
}

fn resolve_format(opts: &BakeOpts) -> Result<ResolvedFormat> {
    let extension = |wanted: &str| {
        opts.path.as_ref().is_some_and(|path| {
            Path::new(path)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case(wanted))
        })
    };
    match opts.format {
        OutputFormat::Auto => {
            if opts.path.is_none() || extension("exr") {
                Ok(ResolvedFormat::Exr32)
            } else if extension("png") {
                Ok(ResolvedFormat::Png16)
            } else {
                Err(invalid("expected .png or .exr output"))
            }
        }
        OutputFormat::Exr32 => {
            if opts.path.is_some() && !extension("exr") {
                Err(invalid("expected .exr output for format exr32"))
            } else {
                Ok(ResolvedFormat::Exr32)
            }
        }
        OutputFormat::Png16 => {
            if opts.path.is_some() && !extension("png") {
                Err(invalid("expected .png output for format png16"))
            } else {
                Ok(ResolvedFormat::Png16)
            }
        }
        OutputFormat::Png8 => {
            if opts.path.is_some() && !extension("png") {
                Err(invalid("expected .png output for format png8"))
            } else {
                Ok(ResolvedFormat::Png8)
            }
        }
    }
}

/// # Safety
/// `opts_json` is null or a readable NUL-terminated UTF-8 string.
unsafe fn parse_opts(opts_json: *const c_char, source_count: usize) -> Result<BakeOpts> {
    // SAFETY: the caller guarantees the pointer contract.
    let value = unsafe { options_json(opts_json) }?;
    let map = value
        .as_object()
        .ok_or_else(|| invalid("bake options must be a JSON object"))?;
    for key in map.keys() {
        if !OPTION_KEYS.contains(&key.as_str()) {
            return Err(invalid(&format!("unknown bake option '{key}'")));
        }
    }
    let pass = opt_enum(map, "type", "COMBINED", PASSES, "bake type")?;
    let pass_filter = parse_pass_filter(map)?;
    let uv_layer = match (opt_text(map, "uv_layer")?, opt_text(map, "uv_map")?) {
        (Some(a), Some(b)) if a != b => {
            return Err(invalid("uv_layer and uv_map name different UV maps"));
        }
        (Some(name), _) | (_, Some(name)) => Some(name),
        (None, None) => None,
    };
    let width = opt_positive_u32(map, "width", 1024)?;
    let height = opt_positive_u32(map, "height", 1024)?;
    if u64::from(width)
        .checked_mul(u64::from(height))
        .is_none_or(|pixels| pixels > i32::MAX as u64)
    {
        return Err(invalid("render dimensions are too large"));
    }
    let samples = opt_positive_u32(map, "samples", 16)?;
    if samples > i32::MAX as u32 {
        return Err(invalid("sample count exceeds BSG1 limit"));
    }
    let margin = opt_u32(map, "margin", 16)?;
    let margin_type = opt_enum(
        map,
        "margin_type",
        "ADJACENT_FACES",
        MARGIN_TYPES,
        "margin_type",
    )?;
    let normal_space = opt_enum(
        map,
        "normal_space",
        "TANGENT",
        NORMAL_SPACES,
        "normal_space",
    )?;
    let mut normal_r = opt_text(map, "normal_r")?;
    let mut normal_g = opt_text(map, "normal_g")?;
    let mut normal_b = opt_text(map, "normal_b")?;
    for (key, value) in [
        ("normal_r", &normal_r),
        ("normal_g", &normal_g),
        ("normal_b", &normal_b),
    ] {
        if let Some(axis) = value
            && !NORMAL_SWIZZLES.contains(&axis.as_str())
        {
            return Err(invalid(&format!("invalid {key}")));
        }
    }
    if let Some(swizzle) = parse_normal_swizzle(map)? {
        for (key, supplied, axis) in [
            ("normal_r", normal_r.as_deref(), &swizzle[0]),
            ("normal_g", normal_g.as_deref(), &swizzle[1]),
            ("normal_b", normal_b.as_deref(), &swizzle[2]),
        ] {
            if let Some(supplied) = supplied
                && supplied != axis
            {
                return Err(invalid(&format!(
                    "normal_swizzle disagrees with {key} ('{supplied}' vs '{axis}')"
                )));
            }
        }
        normal_r = Some(swizzle[0].clone());
        normal_g = Some(swizzle[1].clone());
        normal_b = Some(swizzle[2].clone());
    }
    let normal_r = normal_r.unwrap_or_else(|| "POS_X".to_owned());
    let normal_g = normal_g.unwrap_or_else(|| "POS_Y".to_owned());
    let normal_b = normal_b.unwrap_or_else(|| "POS_Z".to_owned());
    let material_slots = parse_material_slots(map)?;
    let use_selected_to_active = opt_bool(map, "use_selected_to_active", source_count > 0)?;
    if use_selected_to_active && source_count == 0 {
        return Err(invalid(
            "use_selected_to_active requires at least one source_id",
        ));
    }
    let use_cage = opt_bool(map, "use_cage", false)?;
    let cage_object = opt_text(map, "cage_object")?;
    let cage_extrusion = opt_nonneg_f32(map, "cage_extrusion", 0.0)?;
    let max_ray_distance = opt_nonneg_f32(map, "max_ray_distance", 0.0)?;
    let device = opt_text(map, "device")?.unwrap_or_else(|| "AUTO".to_owned());
    let device = device.trim().to_ascii_uppercase();
    if !DEVICES.contains(&device.as_str()) {
        return Err(invalid("invalid device"));
    }
    let format = match map.get("format") {
        None => OutputFormat::Auto,
        Some(JsonValue::String(raw)) => match raw.as_str() {
            "auto" => OutputFormat::Auto,
            "exr32" => OutputFormat::Exr32,
            "png16" => OutputFormat::Png16,
            "png8" => OutputFormat::Png8,
            _ => return Err(invalid("invalid bake format")),
        },
        Some(_) => return Err(invalid("format must be a string")),
    };
    let path = opt_text(map, "path")?.map(resolve_host_path);
    let image_name = opt_text(map, "image_name")?;
    if path.is_none() && image_name.is_none() {
        return Err(invalid("missing bake path or image_name"));
    }
    let frame = parse_frame(map)?;
    let unwrap = opt_bool(map, "unwrap", false)?;
    if uv_layer.is_some() && unwrap {
        return Err(invalid("cannot combine uv_layer with unwrap"));
    }
    let opts = BakeOpts {
        pass,
        pass_filter,
        uv_layer,
        width,
        height,
        samples,
        margin,
        margin_type,
        normal_space,
        normal_r,
        normal_g,
        normal_b,
        material_slots,
        use_selected_to_active,
        use_cage,
        cage_object,
        cage_extrusion,
        max_ray_distance,
        device,
        format,
        path,
        image_name,
        frame,
        unwrap,
    };
    resolve_format(&opts)?;
    Ok(opts)
}

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(crate::engine::shim_err)
}

fn refresh_engine(ctx: &mut EngineCtx<'_>, frame: Option<u32>) -> Result {
    let render_frame = frame.unwrap_or_else(|| ctx.engine.frame().max(0) as u32);
    if ctx.overlay.has_liquids() || ctx.overlay.has_materialized_objects() {
        crate::engine::overlay::materialize_overlay_to_engine(
            ctx.engine,
            ctx.overlay,
            render_frame,
        )?;
    }
    ctx.engine
        .flush_deferred_eval()
        .map_err(crate::engine::shim_err)?;
    ctx.engine
        .flush_deferred()
        .map_err(crate::engine::shim_err)?;
    Ok(())
}

fn engine_mesh_name(ctx: &EngineCtx<'_>, id: u32) -> Result<String> {
    let (object, _) = ctx.resolve_mesh_object(id)?;
    let name = ctx.object_name_str(object);
    if name.is_empty() {
        return Err(invalid(&format!("mesh object {id} has no name")));
    }
    Ok(name)
}

fn host_bake_params(opts: &BakeOpts, target_name: &str, source_names: &[String]) -> JsonValue {
    let mut map = JsonMap::new();
    map.insert("object".into(), json!(target_name));
    if let Some(path) = &opts.path {
        map.insert("path".into(), json!(path));
    }
    if let Some(image_name) = &opts.image_name {
        map.insert("image_name".into(), json!(image_name));
    }
    map.insert("type".into(), json!(opts.pass.as_str()));
    map.insert("pass_filter".into(), json!(opts.pass_filter.as_str()));
    if let Some(uv_layer) = &opts.uv_layer {
        map.insert("uv_layer".into(), json!(uv_layer.as_str()));
    }
    map.insert("width".into(), json!(opts.width));
    map.insert("height".into(), json!(opts.height));
    map.insert("samples".into(), json!(opts.samples));
    map.insert("margin".into(), json!(opts.margin));
    map.insert("margin_type".into(), json!(opts.margin_type.as_str()));
    map.insert("normal_space".into(), json!(opts.normal_space.as_str()));
    map.insert("normal_r".into(), json!(opts.normal_r.as_str()));
    map.insert("normal_g".into(), json!(opts.normal_g.as_str()));
    map.insert("normal_b".into(), json!(opts.normal_b.as_str()));
    map.insert("material_slots".into(), json!(opts.material_slots));
    map.insert(
        "use_selected_to_active".into(),
        json!(opts.use_selected_to_active),
    );
    map.insert("source_objects".into(), json!(source_names));
    map.insert("use_cage".into(), json!(opts.use_cage));
    if let Some(cage_object) = &opts.cage_object {
        map.insert("cage_object".into(), json!(cage_object.as_str()));
    }
    map.insert("cage_extrusion".into(), json!(opts.cage_extrusion));
    map.insert("max_ray_distance".into(), json!(opts.max_ray_distance));
    map.insert("device".into(), json!(opts.device.as_str()));
    map.insert("format".into(), json!(opts.format.as_str()));
    if let Some(frame) = opts.frame {
        map.insert("frame".into(), json!(frame));
    }
    map.insert("unwrap".into(), json!(opts.unwrap));
    JsonValue::Object(map)
}

fn bake_engine(
    ctx: &mut EngineCtx<'_>,
    opts: &BakeOpts,
    target_id: u32,
    source_ids: &[u32],
) -> Result {
    refresh_engine(ctx, opts.frame)?;
    let target_name = engine_mesh_name(ctx, target_id)?;
    let mut source_names = Vec::with_capacity(source_ids.len());
    for &id in source_ids {
        source_names.push(engine_mesh_name(ctx, id)?);
    }
    let params = host_bake_params(opts, &target_name, &source_names);
    if let Some(result) = crate::host::try_host_bake(ctx.engine, &params) {
        result.map_err(engine)?;
        if opts.image_name.is_some() {
            ctx.mark_edited();
        }
        return Ok(());
    }
    let exported = export_engine_bake(ctx, opts, target_id, &target_name, &source_names)?;
    let (descriptor, arena) = crate::scene::encode_snapshot(&exported.snapshot).map_err(|e| (BaStatus::Engine, e.to_string()))?;
    let baked = run_worker_bake(
        opts,
        hex_id(exported.entity),
        exported.sources.iter().map(|&id| hex_id(id)).collect(),
        exported.cage.map(hex_id),
        descriptor,
        arena,
    )?;
    if let Some(path) = &opts.path {
        write_bake_file(path, &baked.bytes)?;
    }
    if let Some(name) = &opts.image_name {
        store_engine_image(ctx, name, opts.path.as_deref(), &baked)?;
    }
    Ok(())
}

fn export_engine_bake(
    ctx: &mut EngineCtx<'_>,
    opts: &BakeOpts,
    target_id: u32,
    target_name: &str,
    source_names: &[String],
) -> Result<EngineExport> {
    let (object, data) = ctx.resolve_mesh_object(target_id)?;
    let authored = dom(ctx.engine.mesh_read(object))?;
    let (active_name, default_name) = {
        let mesh_value = dom(ctx.engine.value(data))?;
        (
            mesh_value.string("active_uv_map_attribute").to_owned(),
            mesh_value.string("default_uv_map_attribute").to_owned(),
        )
    };
    let snapshot = ctx.snapshot_for_render(opts.frame)?;
    let evaluated = dom(ba_core::dom::eval::evaluated_mesh_named(
        snapshot.as_ref(),
        target_name,
    ))?;
    let mut scene = ba_core::scene::rebuild(snapshot.as_ref()).map_err(engine)?;
    {
        let mesh = scene
            .meshes
            .get(&evaluated.geometry)
            .ok_or_else(|| invalid("bake target is not a mesh"))?;
        if mesh.indices.is_empty() {
            return Err(invalid("bake target has no faces"));
        }
    }
    let has_uv_map = !authored.uv_maps.is_empty();
    let carried = carried_uv_name(&authored);
    let mut generated = false;
    let mut geometry = evaluated.geometry;
    if let Some(layer) = opts.uv_layer.as_deref() {
        let uvs = layer_triangle_uvs(
            target_name,
            &authored,
            &evaluated,
            layer,
            carried.as_deref(),
        )?;
        geometry = set_target_uv(&mut scene, evaluated.entity, geometry, uvs)?;
    } else if has_uv_map {
        let mesh = scene
            .meshes
            .get(&geometry)
            .ok_or_else(|| invalid("bake target is not a mesh"))?;
        if mesh.uv.len() != mesh.indices.len() * 3 {
            return Err(invalid(&format!(
                "the UV map of object '{target_name}' does not reach its evaluated mesh"
            )));
        }
    } else {
        if !opts.unwrap {
            return Err(invalid(&format!(
                "object '{target_name}' has no UV map; pass unwrap true to generate an atlas"
            )));
        }
        let triangles = scene
            .meshes
            .get(&geometry)
            .ok_or_else(|| invalid("bake target is not a mesh"))?
            .indices
            .len();
        let uvs = atlas_uvs(triangles);
        geometry = set_target_uv(&mut scene, evaluated.entity, geometry, uvs)?;
        generated = true;
    }
    let render_uv_candidate = |bake_name: &str| -> Option<String> {
        let render = if !default_name.is_empty() {
            default_name.as_str()
        } else if !active_name.is_empty() {
            active_name.as_str()
        } else {
            authored
                .uv_maps
                .first()
                .map(|layer| layer.name.as_str())
                .unwrap_or("")
        };
        if !render.is_empty() && render != bake_name && authored.uv_map(render).is_some() {
            Some(render.to_owned())
        } else {
            None
        }
    };
    let mut new_uv = None;
    let mut render_uv_name = None;
    if let Some(layer) = opts.uv_layer.as_deref() {
        render_uv_name = render_uv_candidate(layer);
    } else if !generated {
        let target_uv = if !active_name.is_empty() && authored.uv_map(&active_name).is_some() {
            Some(active_name.as_str())
        } else {
            carried.as_deref()
        };
        if let Some(bake_name) = target_uv {
            if carried.as_deref() != Some(bake_name) {
                let uvs = layer_triangle_uvs(
                    target_name,
                    &authored,
                    &evaluated,
                    bake_name,
                    carried.as_deref(),
                )?;
                new_uv = Some(uvs);
            }
            render_uv_name = render_uv_candidate(bake_name);
        }
    }
    if let Some(uvs) = new_uv {
        geometry = set_target_uv(&mut scene, evaluated.entity, geometry, uvs)?;
    }
    let mut render_attribute = None;
    if let Some(render_uv) = &render_uv_name {
        let uvs = layer_triangle_uvs(
            target_name,
            &authored,
            &evaluated,
            render_uv,
            carried.as_deref(),
        )?;
        geometry = ensure_private_geometry(&mut scene, evaluated.entity, geometry);
        if rewrite_materials(&mut scene, evaluated.entity, geometry, render_uv) {
            render_attribute = Some((render_uv.clone(), uvs));
        }
    }
    let mut sources = Vec::new();
    if opts.use_selected_to_active {
        for source_name in source_names {
            let source = dom(ba_core::dom::eval::evaluated_mesh_named(
                snapshot.as_ref(),
                source_name,
            ))?;
            if source.entity != evaluated.entity && scene.entities.contains_key(&source.entity) {
                sources.push(source.entity);
            }
        }
    }
    let cage = if opts.use_selected_to_active
        && let Some(cage_name) = &opts.cage_object
    {
        resolve_engine_cage(
            ctx.engine,
            &mut scene,
            snapshot.as_ref(),
            geometry,
            cage_name,
        )?
    } else {
        None
    };
    scene.render.width = opts.width;
    scene.render.height = opts.height;
    scene.render.samples = opts.samples;
    scene.render.shutter = [0.0; 2];
    project(&mut scene, geometry);
    if let Some((render_uv, uvs)) = &render_attribute {
        let label = format!(".cycles.uv.{render_uv}");
        emit_uv_attribute(&mut scene, geometry, target_name, &label, uvs)?;
    }
    let built = scene.build().map_err(engine)?;
    Ok(EngineExport {
        snapshot: built,
        entity: evaluated.entity,
        sources,
        cage,
    })
}

fn resolve_engine_cage(
    engine: &NativeEngine,
    scene: &mut GraphScene,
    snapshot: &Snapshot,
    geometry: Id,
    cage_name: &str,
) -> Result<Option<Id>> {
    let handle = engine
        .find(Kind::Object, cage_name)
        .map_err(|_| invalid(&format!("unknown bake cage object {cage_name:?}")))?;
    let data = dom(engine.ptr(handle, "data"))?;
    let is_mesh = match data {
        Some(data) => dom(engine.kind(data))? == Kind::Mesh,
        None => false,
    };
    if !is_mesh {
        return Err(invalid(&format!(
            "bake cage object '{cage_name}' is not a mesh"
        )));
    }
    if let Ok(cage_eval) = ba_core::dom::eval::evaluated_mesh_named(snapshot, cage_name)
        && scene.entities.contains_key(&cage_eval.entity)
    {
        return Ok(Some(cage_eval.entity));
    }
    let cage_mesh = dom(engine.mesh_read(handle))?;
    let mut indices = Vec::new();
    for face in 0..cage_mesh.face_count() {
        if let Some(verts) = cage_mesh.face_verts(face)
            && verts.len() >= 3
        {
            let v0 = verts[0] as u32;
            for tri in verts[1..].windows(2) {
                indices.push([v0, tri[0] as u32, tri[1] as u32]);
            }
        }
    }
    let mut transform: Affine = ba_data_abi::scene_graph::IDENTITY;
    let matrix = dom(engine.get_json(handle, "matrix_world"))?;
    if let Some(rows) = matrix.as_array()
        && rows.len() >= 3
    {
        let mut parsed = [0.0f32; 12];
        for r in 0..3 {
            let row = rows[r]
                .as_array()
                .ok_or_else(|| invalid("bake cage object has an invalid matrix_world"))?;
            if row.len() < 4 {
                return Err(invalid("bake cage object has an invalid matrix_world"));
            }
            for c in 0..4 {
                let value = row[c]
                    .as_f64()
                    .ok_or_else(|| invalid("bake cage object has an invalid matrix_world"))?;
                let value = value as f32;
                if !value.is_finite() {
                    return Err(invalid("bake cage object has a non-finite matrix_world"));
                }
                parsed[r * 4 + c] = value;
            }
        }
        transform = parsed;
    }
    let fallback_slot = scene
        .meshes
        .get(&geometry)
        .and_then(|mesh| mesh.slots.first().copied())
        .or_else(|| scene.materials.keys().next().copied())
        .unwrap_or([0; 16]);
    let cage_id_hash = blake3::hash(&[&b"bake cage entity"[..], cage_name.as_bytes()].concat());
    let mut cage_id: Id = [0; 16];
    cage_id.copy_from_slice(&cage_id_hash.as_bytes()[..16]);
    let cage_geo_hash = blake3::hash(&[&b"bake cage geom"[..], cage_name.as_bytes()].concat());
    let mut cage_geo: Id = [0; 16];
    cage_geo.copy_from_slice(&cage_geo_hash.as_bytes()[..16]);
    let mut sg_mesh = GraphMesh {
        positions: cage_mesh.positions,
        indices,
        ..Default::default()
    };
    sg_mesh.slots.push(fallback_slot);
    let mut sg_entity = GraphEntity::new(cage_id);
    sg_entity.geometry = cage_geo;
    sg_entity.visibility = 0;
    sg_entity.transform = transform;
    scene.meshes.insert(cage_geo, sg_mesh);
    scene.entities.insert(cage_id, sg_entity);
    Ok(Some(cage_id))
}

fn bake_document(d: &mut Document, opts: &BakeOpts, target_id: u32, source_ids: &[u32]) -> Result {
    let target = d
        .scene
        .meshes
        .get(target_id as usize)
        .ok_or_else(|| invalid(&format!("unknown bake target id {target_id}")))?;
    if d.film.hidden.contains(&target_id) {
        return Err(invalid(&format!("unknown bake target id {target_id}")));
    }
    let target_name = target.name.clone();
    if target.geometry.corner_verts.is_empty() || target.geometry.face_offsets.len() <= 1 {
        return Err(invalid("bake target has no faces"));
    }
    let has_uvs = !target.geometry.uvs.is_empty();
    if has_uvs && target.geometry.uvs.len() != target.geometry.corner_verts.len() {
        return Err(invalid(&format!(
            "the UV map of object '{target_name}' does not match its face corners"
        )));
    }
    if !has_uvs {
        if let Some(layer) = &opts.uv_layer {
            return Err(invalid(&format!(
                "UV map '{layer}' not found on object '{target_name}'"
            )));
        }
        if !opts.unwrap {
            return Err(invalid(&format!(
                "object '{target_name}' has no UV map; pass unwrap true to generate an atlas"
            )));
        }
    }
    let mut source_ids_valid = Vec::with_capacity(source_ids.len());
    for &id in source_ids {
        if d.film.hidden.contains(&id) || d.scene.meshes.get(id as usize).is_none() {
            return Err(invalid(&format!("unknown bake source id {id}")));
        }
        if id != target_id {
            source_ids_valid.push(id);
        }
    }
    if opts.use_selected_to_active && source_ids_valid.is_empty() {
        return Err(invalid(
            "selected-to-active bake requires at least one source object distinct from the target",
        ));
    }
    let mut cage_entity = None;
    if opts.use_selected_to_active
        && let Some(cage_name) = &opts.cage_object
    {
        let index = d
            .scene
            .meshes
            .iter()
            .enumerate()
            .find(|(index, mesh)| {
                !d.film.hidden.contains(&(*index as u32)) && mesh.name == *cage_name
            })
            .map(|(index, _)| index)
            .ok_or_else(|| invalid(&format!("unknown bake cage object {cage_name:?}")))?;
        cage_entity = Some(crate::scene::id(3, index));
    }
    let frame = opts.frame.unwrap_or(d.film.frame);
    let snapshot = d.export_snapshot_configured(
        frame,
        [opts.width, opts.height, opts.samples],
        Some([0.0, 0.0]),
        |graph| {
            let mesh_id = crate::scene::id(4, target_id as usize);
            let entity_id = crate::scene::id(3, target_id as usize);
            if !graph.entities.contains_key(&entity_id) {
                anyhow::bail!("bake target is missing from the exported scene");
            }
            let mesh = graph
                .meshes
                .get_mut(&mesh_id)
                .ok_or_else(|| anyhow::anyhow!("bake target is missing from the exported scene"))?;
            if mesh.indices.is_empty() {
                anyhow::bail!("bake target has no faces");
            }
            if !has_uvs && opts.unwrap {
                let uvs = atlas_uvs(mesh.indices.len());
                mesh.uv = uvs;
            }
            Ok(())
        },
    )?;
    let (descriptor, arena) = crate::scene::encode_snapshot(&snapshot).map_err(|e| (BaStatus::Engine, e.to_string()))?;
    let baked = run_worker_bake(
        opts,
        hex_id(crate::scene::id(3, target_id as usize)),
        source_ids_valid
            .iter()
            .map(|&id| hex_id(crate::scene::id(3, id as usize)))
            .collect(),
        cage_entity.map(hex_id),
        descriptor,
        arena,
    )?;
    if let Some(path) = &opts.path {
        write_bake_file(path, &baked.bytes)?;
    }
    if let Some(name) = &opts.image_name {
        store_document_image(d, name, &baked)?;
    }
    Ok(())
}

fn write_bake_file(path: &str, bytes: &[u8]) -> Result {
    std::fs::write(path, bytes).map_err(io)
}

fn run_worker_bake(
    opts: &BakeOpts,
    target_entity: String,
    source_entities: Vec<String>,
    cage_entity: Option<String>,
    descriptor: Vec<u8>,
    arena: Vec<u8>,
) -> Result<BakedImage> {
    if opts.use_selected_to_active && source_entities.is_empty() {
        return Err(invalid(
            "selected-to-active bake requires at least one source object",
        ));
    }
    let format = resolve_format(opts)?;
    let device = crate::worker::normalize_device(&opts.device)?;
    let binary = crate::worker::resolve(None)?;
    let lease = tempfile::Builder::new()
        .prefix("ba-cycles-bake-")
        .tempdir()
        .map_err(io)?;
    let bsg = lease.path().join("scene.bsg");
    let arena_path = lease.path().join("scene.bin");
    std::fs::write(&bsg, descriptor).map_err(io)?;
    std::fs::write(&arena_path, arena).map_err(io)?;
    let scratch = lease.path().join("tmp");
    std::fs::create_dir(&scratch).map_err(io)?;
    let output = lease.path().join(if format.is_exr() {
        "bake.exr"
    } else {
        "bake.png"
    });
    let mut command = Command::new(binary);
    command
        .arg("--scene")
        .arg(&bsg)
        .arg("--arena")
        .arg(&arena_path)
        .arg("--device")
        .arg(&device)
        .arg("--bake-object")
        .arg(&target_entity)
        .arg("--bake-type")
        .arg(&opts.pass)
        .arg("--bake-margin")
        .arg(opts.margin.to_string());
    if opts.margin_type != "EXTEND" {
        command.arg("--bake-margin-type").arg(&opts.margin_type);
    }
    if !opts.pass_filter.is_empty() {
        command.arg("--bake-pass-filter").arg(&opts.pass_filter);
    }
    if !opts.material_slots.is_empty() {
        let csv = opts
            .material_slots
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        command.arg("--bake-material-slots").arg(csv);
    }
    if opts.pass == "NORMAL" {
        command
            .arg("--bake-normal-space")
            .arg(&opts.normal_space)
            .arg("--bake-normal-swizzle")
            .arg(format!(
                "{},{},{}",
                opts.normal_r, opts.normal_g, opts.normal_b
            ));
    }
    if opts.use_selected_to_active {
        command.arg("--bake-sources").arg(source_entities.join(","));
        if opts.use_cage {
            command.arg("--bake-use-cage");
        }
        if let Some(cage) = &cage_entity {
            command.arg("--bake-cage-object").arg(cage);
        }
        if opts.cage_extrusion > 0.0 {
            command
                .arg("--bake-cage-extrusion")
                .arg(opts.cage_extrusion.to_string());
        }
        if opts.max_ray_distance > 0.0 {
            command
                .arg("--bake-max-ray-distance")
                .arg(opts.max_ray_distance.to_string());
        }
    }
    command
        .arg(if format.is_exr() {
            "--out-exr"
        } else {
            "--out-png"
        })
        .arg(&output);
    command
        .env("TMPDIR", &scratch)
        .env("TEMP", &scratch)
        .env("TMP", &scratch)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let program = command.get_program().to_string_lossy().into_owned();
    let result = command.output().map_err(|error| {
        (
            BaStatus::Io,
            format!("could not start ba-cycles-worker at '{program}': {error}"),
        )
    })?;
    if !result.status.success() {
        return Err(engine(format!(
            "ba-cycles-worker {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr).trim()
        )));
    }
    let stdout = String::from_utf8_lossy(&result.stdout);
    let texels = stdout
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<JsonValue>(line).ok())
        .find_map(|value| value.get("texels").and_then(JsonValue::as_u64));
    match texels {
        Some(0) => return Err(engine("bake wrote 0 texels")),
        Some(_) => {}
        None => return Err(engine("ba-cycles-worker: missing bake coverage")),
    }
    let decoded = image::open(&output).map_err(engine)?;
    if decoded.width() != opts.width || decoded.height() != opts.height {
        return Err(engine("wrong lightmap dimensions"));
    }
    if format.is_exr() {
        if !decoded
            .as_rgba32f()
            .is_some_and(|pixels| pixels.as_raw().iter().all(|value| value.is_finite()))
        {
            return Err(engine("invalid float lightmap"));
        }
    } else if decoded.as_rgba16().is_none() {
        return Err(engine("expected raw RGBA16 lightmap"));
    }
    let bytes = match format {
        ResolvedFormat::Exr32 | ResolvedFormat::Png16 => std::fs::read(&output).map_err(io)?,
        ResolvedFormat::Png8 => {
            let rgba16 = decoded
                .as_rgba16()
                .ok_or_else(|| engine("expected raw RGBA16 lightmap"))?;
            let (width, height) = rgba16.dimensions();
            let mut rgba8 = Vec::with_capacity(width as usize * height as usize * 4);
            for &value in rgba16.as_raw() {
                rgba8.push(((u32::from(value) * 255 + 32767) / 65535) as u8);
            }
            let converted = image::RgbaImage::from_raw(width, height, rgba8)
                .ok_or_else(|| engine("invalid RGBA8 lightmap buffer"))?;
            let mut cursor = Cursor::new(Vec::new());
            image::DynamicImage::ImageRgba8(converted)
                .write_to(&mut cursor, image::ImageFormat::Png)
                .map_err(engine)?;
            cursor.into_inner()
        }
    };
    Ok(BakedImage { bytes, format })
}

fn store_engine_image(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    path: Option<&str>,
    baked: &BakedImage,
) -> Result {
    let mut existing = None;
    for handle in ctx.engine.items(Kind::Image) {
        let value = dom(ctx.engine.value(handle))?;
        if value.id_name() == name {
            existing = Some(handle);
            break;
        }
    }
    let handle = match existing {
        Some(handle) => {
            if let Some(path) = path {
                dom(ctx.engine.set_image_filepath(handle, path))?;
            }
            dom(ctx.engine.set_image_packed_bytes(handle, &baked.bytes))?;
            ctx.engine.image_mark_painted(handle, false);
            handle
        }
        None => dom(ctx
            .engine
            .create_packed_image(name, path.unwrap_or(""), &baked.bytes))?,
    };
    ctx.intern_image(handle);
    ctx.mark_edited();
    Ok(())
}

fn store_document_image(d: &mut Document, name: &str, baked: &BakedImage) -> Result {
    let pixels = match baked.format {
        ResolvedFormat::Exr32 => {
            let image = image::load_from_memory(&baked.bytes).map_err(engine)?;
            let rgba = image.to_rgba32f();
            let (width, height) = rgba.dimensions();
            crate::texture::Pixels::Float(width, height, rgba.into_raw())
        }
        ResolvedFormat::Png16 => {
            let image = image::load_from_memory(&baked.bytes).map_err(engine)?;
            let rgba = image
                .as_rgba16()
                .ok_or_else(|| engine("expected raw RGBA16 lightmap"))?;
            let (width, height) = rgba.dimensions();
            let data = rgba
                .as_raw()
                .iter()
                .map(|&value| f32::from(value) / 65535.0)
                .collect();
            crate::texture::Pixels::Float(width, height, data)
        }
        ResolvedFormat::Png8 => {
            let image = image::load_from_memory(&baked.bytes)
                .map_err(engine)?
                .to_rgba8();
            crate::texture::Pixels::Byte(image)
        }
    };
    let space = if baked.format.is_exr() {
        "Linear Rec.709"
    } else {
        "sRGB"
    };
    if let Some(existing) = d
        .textures
        .images
        .iter_mut()
        .find(|image| image.name == name)
    {
        existing.space = space.to_owned();
        existing.alpha = "straight".to_owned();
        existing.pixels = pixels;
    } else {
        d.textures.images.push(crate::texture::Image {
            name: name.to_owned(),
            space: space.to_owned(),
            alpha: "straight".to_owned(),
            pixels,
        });
    }
    d.edited = true;
    Ok(())
}

fn set_target_uv(
    scene: &mut GraphScene,
    entity: Id,
    geometry: Id,
    uvs: Vec<[f32; 2]>,
) -> Result<Id> {
    let geometry = ensure_private_geometry(scene, entity, geometry);
    let mesh = scene
        .meshes
        .get_mut(&geometry)
        .ok_or_else(|| invalid("bake target is not a mesh"))?;
    mesh.uv = uvs;
    Ok(geometry)
}

fn hex_id(id: Id) -> String {
    id.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn atlas_uvs(count: usize) -> Vec<[f32; 2]> {
    let side = (count as f64).sqrt().ceil() as usize;
    let mut uv = Vec::with_capacity(3 * count);
    for i in 0..count {
        let x = (i % side) as f32;
        let y = (i / side) as f32;
        let n = side as f32;
        uv.extend([
            [x / n, y / n],
            [(x + 1.0) / n, y / n],
            [(x + 0.5) / n, (y + 1.0) / n],
        ]);
    }
    uv
}

fn color_bytes(value: f32) -> [u8; 4] {
    (if value == 0.0 { 0.0 } else { value }).to_le_bytes()
}

fn authored_corners(authored: &BlendMesh, evaluated: &EvaluatedMesh) -> Option<Vec<[usize; 3]>> {
    if authored.positions.len() != evaluated.positions.len() {
        return None;
    }
    let mut corners = Vec::with_capacity(evaluated.triangles.len());
    let mut triangles = evaluated.triangles.iter();
    for face in 0..authored.face_count() {
        let start = usize::try_from(*authored.face_offsets.get(face)?).ok()?;
        let verts = authored.face_verts(face)?;
        for _ in 0..verts.len().checked_sub(2)? {
            let triangle = triangles.next()?;
            let mut mapped = [0usize; 3];
            for (slot, &vertex) in mapped.iter_mut().zip(triangle) {
                let vertex = i32::try_from(vertex).ok()?;
                *slot = start + verts.iter().position(|&candidate| candidate == vertex)?;
            }
            corners.push(mapped);
        }
    }
    triangles.next().is_none().then_some(corners)
}

fn layer_triangle_uvs(
    object: &str,
    authored: &BlendMesh,
    evaluated: &EvaluatedMesh,
    layer_name: &str,
    carried_name: Option<&str>,
) -> Result<Vec<[f32; 2]>> {
    let map = authored.uv_map(layer_name).ok_or_else(|| {
        invalid(&format!(
            "UV map '{layer_name}' not found on object '{object}'"
        ))
    })?;
    if map.values.len() != authored.corner_verts.len() {
        return Err(invalid(&format!(
            "UV map '{layer_name}' on object '{object}' does not match its face corners"
        )));
    }
    if let Some(corners) = authored_corners(authored, evaluated) {
        let mut out = Vec::with_capacity(evaluated.triangles.len() * 3);
        for triangle in corners {
            for corner in triangle {
                out.push(map.values[corner]);
            }
        }
        return Ok(out);
    }
    if carried_name == Some(layer_name) && evaluated.uvs.len() == evaluated.triangles.len() * 3 {
        return Ok(evaluated.uvs.clone());
    }
    Err(invalid(&format!(
        "UV map '{layer_name}' does not reach the evaluated mesh of object '{object}'"
    )))
}

fn carried_uv_name(authored: &BlendMesh) -> Option<String> {
    authored
        .uv_maps
        .iter()
        .find(|layer| std::sync::Arc::ptr_eq(&layer.values, &authored.uvs))
        .map(|layer| layer.name.clone())
}

fn rewrite_graph(
    graph: &ba_data_abi::scene_graph::MaterialGraph,
    render_uv: &str,
) -> Option<ba_data_abi::scene_graph::MaterialGraph> {
    let mut out = graph.clone();
    let texcoord: BTreeSet<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "texture_coordinate")
        .map(|(&id, _)| id)
        .collect();
    let default_uvmap: BTreeSet<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| {
            node.ty == "uvmap"
                && match node.params.get("attribute") {
                    None => true,
                    Some(ShaderValue::Str(value)) => value.is_empty(),
                    _ => false,
                }
        })
        .map(|(&id, _)| id)
        .collect();
    let uv_links = out.links.iter().any(|link| {
        (link.out == "UV" && texcoord.contains(&link.src)) || default_uvmap.contains(&link.src)
    });
    let unlinked: Vec<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "image_texture")
        .filter_map(|(&id, _)| {
            (!out
                .links
                .iter()
                .any(|link| link.dst == id && link.inlet == "vector"))
            .then_some(id)
        })
        .collect();
    let default_normal_maps: Vec<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| {
            node.ty == "normal_map"
                && match node.params.get("attribute") {
                    None => true,
                    Some(ShaderValue::Str(value)) => value.is_empty(),
                    _ => false,
                }
        })
        .map(|(&id, _)| id)
        .collect();
    if !uv_links && unlinked.is_empty() && default_normal_maps.is_empty() {
        return None;
    }
    for nm_id in default_normal_maps {
        if let Some(node) = out.nodes.get_mut(&nm_id) {
            node.params.insert(
                "attribute",
                ShaderValue::Str(format!(".cycles.uv.{render_uv}")),
            );
        }
    }
    if uv_links || !unlinked.is_empty() {
        let attr_id = out.nodes.keys().next_back().copied().unwrap_or(0) + 1;
        let mut params = BTreeMap::new();
        params.insert(
            "attribute",
            ShaderValue::Str(format!(".cycles.uv.{render_uv}")),
        );
        out.nodes.insert(
            attr_id,
            ShaderNode {
                ty: "attribute",
                params,
            },
        );
        for link in &mut out.links {
            if (link.out == "UV" && texcoord.contains(&link.src))
                || default_uvmap.contains(&link.src)
            {
                link.src = attr_id;
                link.out = "vector";
            }
        }
        for target in unlinked {
            out.links.push(ShaderLink {
                src: attr_id,
                out: "vector",
                dst: target,
                inlet: "vector",
            });
        }
    }
    let mut keep = BTreeSet::new();
    keep.insert(0u32);
    loop {
        let mut changed = false;
        for link in &out.links {
            if keep.contains(&link.dst)
                && !keep.contains(&link.src)
                && out.nodes.contains_key(&link.src)
            {
                keep.insert(link.src);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out.nodes.retain(|id, _| keep.contains(id));
    out.links
        .retain(|link| keep.contains(&link.src) && keep.contains(&link.dst));
    Some(out)
}

fn rewrite_materials(scene: &mut GraphScene, entity: Id, geometry: Id, render_uv: &str) -> bool {
    let Some(mesh) = scene.meshes.get(&geometry) else {
        return false;
    };
    let slots = mesh.slots.clone();
    let mut mapping = HashMap::new();
    for old in slots {
        if mapping.contains_key(&old) {
            continue;
        }
        let Some(graph) = scene.materials.get(&old) else {
            continue;
        };
        let Some(rewritten) = rewrite_graph(graph, render_uv) else {
            continue;
        };
        let hash = blake3::hash(&[&b"bake target material"[..], &old, &entity, &geometry].concat());
        let mut private = [0u8; 16];
        private.copy_from_slice(&hash.as_bytes()[..16]);
        scene.materials.insert(private, rewritten);
        mapping.insert(old, private);
    }
    if mapping.is_empty() {
        return false;
    }
    if let Some(mesh) = scene.meshes.get_mut(&geometry) {
        for slot in &mut mesh.slots {
            if let Some(new) = mapping.get(slot) {
                *slot = *new;
            }
        }
    }
    true
}

fn emit_uv_attribute(
    scene: &mut GraphScene,
    geometry: Id,
    owner: &str,
    label: &str,
    uvs: &[[f32; 2]],
) -> Result {
    let mesh = scene
        .meshes
        .get(&geometry)
        .ok_or_else(|| invalid("missing bake mesh"))?;
    if uvs.len() != mesh.indices.len() * 3 {
        return Err(invalid("UV attribute does not match bake triangles"));
    }
    let positions: Vec<u8> = mesh
        .positions
        .iter()
        .flatten()
        .copied()
        .flat_map(color_bytes)
        .collect();
    let indices: Vec<u8> = mesh
        .indices
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut data = b"BAATTR01".to_vec();
    data.extend(wire::slab_hash(
        13,
        7,
        12,
        mesh.positions.len() as u64,
        &positions,
    ));
    data.extend(wire::slab_hash(
        13,
        9,
        12,
        mesh.indices.len() as u64,
        &indices,
    ));
    data.extend((owner.len() as u32).to_le_bytes());
    data.extend(owner.as_bytes());
    data.extend((label.len() as u32).to_le_bytes());
    data.extend(label.as_bytes());
    data.push(1);
    for uv in uvs {
        for value in [uv[0], uv[1], 0.0, 1.0] {
            data.extend(color_bytes(value));
        }
    }
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    let id: [u8; 16] = hash[..16].try_into().unwrap();
    scene.assets.0.entry(id).or_insert(data);
    Ok(())
}

fn ensure_private_geometry(scene: &mut GraphScene, entity: Id, geometry: Id) -> Id {
    let shared = scene
        .entities
        .values()
        .any(|other| other.id != entity && other.geometry == geometry);
    if !shared {
        return geometry;
    }
    let Some(copy) = scene.meshes.get(&geometry).cloned() else {
        return geometry;
    };
    let hash = blake3::hash(&[&b"bake target"[..], &geometry, &entity].concat());
    let mut private: Id = [0; 16];
    private.copy_from_slice(&hash.as_bytes()[..16]);
    scene.meshes.insert(private, copy);
    if let Some(target) = scene.entities.get_mut(&entity) {
        target.geometry = private;
    }
    private
}

fn unit_scale(m: &Affine) -> f32 {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    let mut d = det.abs();
    let mut scale = 1.0;
    while d > 0.0 && d <= 1e-12 {
        d *= 8.0;
        scale *= 2.0;
    }
    scale
}

fn project(scene: &mut GraphScene, target: Id) {
    if scene.cameras.is_empty() {
        let mut candidate = 1u128;
        while scene.entities.contains_key(&candidate.to_le_bytes()) {
            candidate += 1;
        }
        let id = candidate.to_le_bytes();
        let mut entity = GraphEntity::new(id);
        entity.transform[11] = 10.0;
        scene.entities.insert(id, entity);
        scene.cameras.insert(
            id,
            GraphCamera {
                entity: id,
                projection: 1,
                fit: 0,
                lens_mm: 50.0,
                sensor_x_mm: 36.0,
                sensor_y_mm: 24.0,
                shift_x: 0.0,
                shift_y: 0.0,
                ortho_scale: 1.0,
                near: 0.1,
                far: 1000.0,
                focus_m: 10.0,
                fstop: 0.0,
                aperture_ratio: 1.0,
                blade_rotation: 0.0,
                blades: 0,
                options: ba_data_abi::scene_graph::NULL,
            },
        );
    }
    let active = scene
        .cameras
        .contains_key(&scene.render.camera)
        .then_some(scene.render.camera)
        .or_else(|| scene.cameras.keys().next().copied());
    let mut actors: HashSet<Id> = scene.lights.values().map(|light| light.entity).collect();
    if let Some(camera) = active.and_then(|id| scene.cameras.get(&id)) {
        actors.insert(camera.entity);
    }
    let mut used: HashMap<Id, f32> = HashMap::new();
    for entity in scene.entities.values() {
        if scene
            .meshes
            .get(&entity.geometry)
            .is_some_and(|mesh| !mesh.indices.is_empty())
        {
            used.entry(entity.geometry)
                .and_modify(|scale| *scale = 1.0)
                .or_insert_with(|| unit_scale(&entity.transform));
        }
    }
    scene.cameras.retain(|id, _| Some(*id) == active);
    scene.render.camera = active.unwrap_or_default();
    scene.meshes.retain(|id, _| used.contains_key(id));
    let materials = &scene.materials;
    for (id, mesh) in &mut scene.meshes {
        let reads_uv = mesh.slots.iter().any(|slot| {
            materials.get(slot).is_some_and(|graph| {
                graph
                    .nodes
                    .values()
                    .any(|node| matches!(node.ty, "image_texture" | "normal_map"))
                    || graph.links.iter().any(|link| link.out == "UV")
            })
        });
        if *id != target && !reads_uv {
            mesh.uv = Vec::new();
        }
    }
    scene.entities.retain(|id, entity| {
        entity.parent = [0; 16];
        actors.contains(id) || used.contains_key(&entity.geometry)
    });
    let bound = scene.assets.0.values().any(|asset| {
        [b"BAATTR01", b"BAHAIR01", b"BALINK01"]
            .iter()
            .any(|magic| asset.starts_with(*magic))
    });
    for entity in scene.entities.values_mut() {
        let Some(&scale) = used.get(&entity.geometry) else {
            continue;
        };
        if scale == 1.0 || entity.motion != ba_data_abi::scene_graph::NULL {
            continue;
        }
        let Some(mesh) = scene.meshes.get_mut(&entity.geometry) else {
            continue;
        };
        let reads_position = mesh.slots.iter().any(|slot| {
            materials.get(slot).is_some_and(|graph| {
                graph.nodes.values().any(|node| {
                    node.ty.ends_with("_texture")
                        || matches!(node.ty, "texture_coordinate" | "attribute")
                })
            })
        });
        if mesh.deform != ba_data_abi::scene_graph::NULL || reads_position || bound {
            continue;
        }
        for value in mesh.positions.iter_mut().flatten() {
            *value /= scale;
        }
        for row in entity.transform.as_chunks_mut::<4>().0 {
            for value in &mut row[..3] {
                *value *= scale;
            }
        }
    }
}

/// # Safety
/// `source_ids` must be null when `source_count` is zero, and otherwise point to
/// `source_count` readable `u32` values. `opts_json` must be null or a readable
/// NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_bake_ex(
    scene: u64,
    target_id: u32,
    source_ids: *const u32,
    source_count: usize,
    opts_json: *const c_char,
) -> BaStatus {
    boundary(|| {
        // SAFETY: the caller guarantees the slice contract.
        let sources = unsafe { slice(source_ids, source_count)? };
        // SAFETY: the caller guarantees the options string contract.
        let opts = unsafe { parse_opts(opts_json, sources.len())? };
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| bake_engine(ctx, &opts, target_id, sources));
        }
        with(&SCENES, scene, |doc| {
            bake_document(doc, &opts, target_id, sources)
        })
    })
}
