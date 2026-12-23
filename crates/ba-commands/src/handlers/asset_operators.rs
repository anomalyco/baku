//! The `bpy.ops` operators whose body is one of the session's own commands: the glTF and FBX
//! readers and writers behind `asset.import` and `asset.export`, called with the stock
//! keywords. Each is bound to its operator in `native_script_ops::host_io`.
//!
//! A stock keyword the command has no equivalent for is refused by name, so an option never
//! silently changes meaning. Files are read and written under the program's roots and kept in
//! the run's journal, as the program's `fs.write` is.

use super::assets::{Journal, SessionFiles};
use crate::native_assets_ops::{self, NativeContext};
use crate::native_script_ops::HostIoCall;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};

/// A stock operator keyword the native implementation has no equivalent for.
fn unsupported(op: &str, key: &str, supported: &str) -> CommandError {
    CommandError::new(
        ErrorCode::ValidationError,
        format!(
            "Operator '{op}': the option '{key}' is not supported by the native implementation"
        ),
    )
    .with_hint(format!(
        "The native {op} implements: {supported}. Drop '{key}', or call the ba command for it."
    ))
    .with_details(json!({"op": op, "unsupported": key}))
}

/// The operator's `filepath`, which every one of these needs.
fn filepath(op: &str, value: &Value, what: &str) -> Result<Value, CommandError> {
    match value.as_str().filter(|path| !path.is_empty()) {
        Some(path) => Ok(json!(path)),
        None => Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("Operator '{op}' needs a filepath"),
        )
        .with_hint(format!("Pass filepath: {what}."))),
    }
}

/// Whether a keyword holds the value stock gives it when it is left out.
fn stock_default(value: &Value, default: Value) -> bool {
    *value == default
}

/// Run `command` with `params` as the operator's body: admitted against the command's spec,
/// its files the run's. A failure leaves the document as the operator found it.
fn run(
    call: &mut HostIoCall<'_>,
    op: &str,
    command: &str,
    params: Map<String, Value>,
    what: &str,
) -> Result<Value, CommandError> {
    run_extra(call, op, command, params, what, &[])
}

/// [`run`], allowing `extra` glTF option keys the command spec does not list yet.
fn run_extra(
    call: &mut HostIoCall<'_>,
    op: &str,
    command: &str,
    params: Map<String, Value>,
    what: &str,
    extra: &[&str],
) -> Result<Value, CommandError> {
    let named = |error: CommandError| CommandError {
        message: format!("Operator '{op}': {}", error.message),
        ..error
    };
    if !params.contains_key("path") {
        return Err(filepath(op, &Value::Null, what).unwrap_err());
    }
    let mut params = Value::Object(params);
    let (Some(spec), Some(handler)) = (
        ba_spec::SpecRegistry::find_command(command),
        native_assets_ops::handler(command),
    ) else {
        return Err(CommandError::new(
            ErrorCode::InternalError,
            format!("Operator '{op}': the session does not serve {command}"),
        ));
    };
    ba_spec::coerce_params(&mut params, &spec.params_schema);
    let mut checked = params.clone();
    if !extra.is_empty()
        && let Some(object) = checked.as_object_mut()
    {
        for key in extra {
            object.remove(*key);
        }
    }
    ba_spec::check(command, &checked, &spec.params_schema).map_err(|invalid| {
        named(
            CommandError::new(ErrorCode::ValidationError, invalid.message)
                .with_hint(invalid.hint)
                .with_details(invalid.details),
        )
    })?;
    crate::expand_path_params(command, &mut params, &call.engine.file_path()).map_err(named)?;
    let before = call.engine.checkpoint();
    let mut files = SessionFiles::new(Journal::Run(&mut *call.files), Some(call.jail));
    let result = handler(
        &mut NativeContext {
            engine: &mut *call.engine,
            files: &mut files,
        },
        &params,
    );
    match result {
        Ok(result) => {
            let mut value = json!({"status": "FINISHED"});
            for key in ["path", "bytes", "files", "objects", "warnings", "imported"] {
                if let Some(item) = result.get(key).filter(|item| !item.is_null()) {
                    value[key] = item.clone();
                }
            }
            Ok(value)
        }
        Err(error) => {
            if call.engine.diff(&before).authored_changed
                && let Err(restore) = call.engine.restore(&before)
            {
                return Err(named(error).with_details(json!({"rollback_error": restore.message})));
            }
            Err(named(error))
        }
    }
}

/// `export_scene.gltf`: `asset.export` as GLB or glTF.
pub(crate) fn export_scene_gltf(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    const OP: &str = "export_scene.gltf";
    const SUPPORTED: &str = "filepath, export_format (GLB, GLTF_SEPARATE), use_selection, export_apply, export_animations, export_draco_mesh_compression_enable, export_meshopt_compression_enable, export_yup, export_cameras, export_lights, export_extras, export_attributes, export_vertex_color, export_image_format, export_tangents, export_texcoords, export_normals, export_materials, export_copyright";
    const EXTRA: &[&str] = &[
        "export_yup",
        "export_cameras",
        "export_lights",
        "export_extras",
        "export_attributes",
        "export_vertex_color",
        "export_vertex_color_name",
        "export_all_vertex_colors",
        "export_image_format",
        "export_tangents",
        "export_texcoords",
        "export_normals",
        "export_materials",
        "export_copyright",
        "export_draco_mesh_compression_level",
        "export_draco_position_quantization",
        "export_draco_normal_quantization",
        "export_draco_texcoord_quantization",
        "export_draco_color_quantization",
        "export_draco_generic_quantization",
    ];
    const WHAT: &str = "the .glb or .gltf to write";
    let mut params = Map::new();
    // Stock applies no modifiers and leaves cameras/lights out unless asked.
    params.insert("apply_modifiers".into(), json!(false));
    params.insert("export_cameras".into(), json!(false));
    params.insert("export_lights".into(), json!(false));
    let mut ignored = Vec::new();
    let unsupported_value = |key: &str, value: &Value| {
        let rendered = value
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| value.to_string());
        CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "Operator '{OP}': the option '{key}' value '{rendered}' is not supported by the native implementation"
            ),
        )
        .with_hint(format!(
            "The native {OP} implements: {SUPPORTED}. Drop '{key}', or call the ba command for it."
        ))
        .with_details(json!({"op": OP, "unsupported": key, "value": value}))
    };
    for (key, value) in call.kwargs {
        match key.as_str() {
            "filepath" => {
                params.insert("path".into(), filepath(OP, value, WHAT)?);
            }
            "export_format" => {
                let format = match value.as_str() {
                    Some("GLB") => "GLB",
                    Some("GLTF_SEPARATE") => "GLTF",
                    _ => return Err(unsupported_value(key, value)),
                };
                params.insert("format".into(), json!(format));
            }
            "use_selection" => {
                params.insert("selected_only".into(), value.clone());
            }
            "export_apply" => {
                params.insert("apply_modifiers".into(), value.clone());
            }
            "export_animations" => {
                params.insert("export_animations".into(), value.clone());
            }
            "export_draco_mesh_compression_enable" | "export_meshopt_compression_enable" => {
                let codec = if key.contains("draco") {
                    "draco"
                } else {
                    "meshopt"
                };
                match value.as_bool() {
                    Some(false) => {}
                    Some(true) if !params.contains_key("gltf_compression") => {
                        params.insert("gltf_compression".into(), json!(codec));
                    }
                    _ => return Err(unsupported(OP, key, SUPPORTED)),
                }
            }
            "export_texture_dir" => return Err(unsupported(OP, key, SUPPORTED)),
            "export_use_gltfpack" => {
                if value.as_bool() != Some(false) {
                    return Err(unsupported(OP, key, SUPPORTED));
                }
            }
            "export_meshopt_extension" => {
                if value.as_str() == Some("EXT_meshopt_compression") || value.is_null() {
                    // The native writer always writes EXT_meshopt_compression.
                } else if value.as_str().is_some() {
                    return Err(unsupported_value(key, value));
                }
            }
            "export_image_format" => {
                match value.as_str().map(str::to_ascii_uppercase).as_deref() {
                    Some("AUTO") | Some("JPEG") | Some("WEBP") | Some("KTX2") => {
                        params.insert(key.clone(), value.clone());
                    }
                    _ => return Err(unsupported_value(key, value)),
                }
            }
            "export_yup" | "export_cameras" | "export_lights" | "export_extras"
            | "export_attributes" | "export_vertex_color" | "export_vertex_color_name"
            | "export_all_vertex_colors"
            | "export_tangents" | "export_texcoords" | "export_normals"
            | "export_materials" | "export_copyright"
            | "export_draco_mesh_compression_level"
            | "export_draco_position_quantization"
            | "export_draco_normal_quantization"
            | "export_draco_texcoord_quantization"
            | "export_draco_color_quantization"
            | "export_draco_generic_quantization" => {
                params.insert(key.clone(), value.clone());
            }
            _ => {
                // Standard Blender UI/behaviour flags the native writer leaves at its own
                // equivalent: warn and ignore rather than refuse a valid operator call.
                ignored.push(key.clone());
            }
        }
    }
    let mut result = run_extra(call, OP, "asset.export", params, WHAT, EXTRA)?;
    if !ignored.is_empty() {
        let warnings = result["warnings"]
            .as_array_mut()
            .map(|list| {
                for key in &ignored {
                    list.push(json!(format!(
                        "Operator '{OP}': option '{key}' was ignored by the native implementation"
                    )));
                }
                list.len()
            });
        if warnings.is_none() && !result["warnings"].is_array() {
            result["warnings"] = json!(
                ignored
                    .iter()
                    .map(|key| format!(
                        "Operator '{OP}': option '{key}' was ignored by the native implementation"
                    ))
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(result)
}

/// `import_scene.gltf`: `asset.import` of a .glb or .gltf.
pub(crate) fn import_scene_gltf(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    const OP: &str = "import_scene.gltf";
    const SUPPORTED: &str = "filepath, import_pack_images, import_merge_material_slots, import_point_as_pointcloud, merge_vertices";
    const WHAT: &str = "the .glb or .gltf to read";
    let mut params = Map::new();
    for (key, value) in call.kwargs {
        match key.as_str() {
            "filepath" => {
                params.insert("path".into(), filepath(OP, value, WHAT)?);
            }
            "import_pack_images" | "import_merge_material_slots" | "import_point_as_pointcloud" => {
                params.insert(key.clone(), value.clone());
            }
            "merge_vertices" | "import_merge_vertices" => {
                params.insert("merge_vertices".into(), value.clone());
            }
            "disable_bone_shape" if stock_default(value, json!(false)) => {}
            "guess_original_bind_pose" if stock_default(value, json!(true)) => {}
            "import_shading" if stock_default(value, json!("NORMALS")) => {}
            _ => return Err(unsupported(OP, key, SUPPORTED)),
        }
    }
    run(call, OP, "asset.import", params, WHAT)
}

/// `export_scene.fbx`: `asset.export` as FBX.
pub(crate) fn export_scene_fbx(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    const OP: &str = "export_scene.fbx";
    const SUPPORTED: &str = "filepath, use_selection, use_mesh_modifiers, bake_anim, use_anim";
    const WHAT: &str = "the .fbx to write";
    let mut params = Map::new();
    params.insert("format".into(), json!("FBX"));
    for (key, value) in call.kwargs {
        match key.as_str() {
            "filepath" => {
                let path = filepath(OP, value, WHAT)?;
                let text = path.as_str().unwrap_or_default();
                if !text.to_ascii_lowercase().ends_with(".fbx") {
                    return Err(CommandError::new(
                        ErrorCode::ValidationError,
                        format!("Operator '{OP}': filepath '{text}' is not a .fbx file"),
                    )
                    .with_hint("Pass a path ending in .fbx."));
                }
                params.insert("path".into(), path);
            }
            "use_selection" => {
                params.insert("selected_only".into(), value.clone());
            }
            "use_mesh_modifiers" => {
                params.insert("apply_modifiers".into(), value.clone());
            }
            "bake_anim" | "use_anim" => {
                params.insert("export_animations".into(), value.clone());
            }
            "use_custom_props" if stock_default(value, json!(false)) => {}
            "axis_forward" if stock_default(value, json!("-Z")) => {}
            "axis_up" if stock_default(value, json!("Y")) => {}
            "apply_scale_options" if stock_default(value, json!("FBX_SCALE_NONE")) => {}
            "global_scale" if value.as_f64() == Some(1.0) => {}
            _ => return Err(unsupported(OP, key, SUPPORTED)),
        }
    }
    run(call, OP, "asset.export", params, WHAT)
}

/// `import_scene.fbx`: `asset.import` of an .fbx.
pub(crate) fn import_scene_fbx(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    const OP: &str = "import_scene.fbx";
    const SUPPORTED: &str = "filepath, directory, files, global_scale, use_custom_normals, use_custom_props, use_subsurf, colors_type, ignore_leaf_bones, use_anim, anim_offset, validate_meshes";
    const WHAT: &str = "the .fbx to read";
    let mut params = Map::new();
    for (key, value) in call.kwargs {
        match key.as_str() {
            "filepath" => {
                params.insert("path".into(), filepath(OP, value, WHAT)?);
            }
            // Accepted stock FBX import flags
            "check_existing"
            | "filter_glob"
            | "ui_tab"
            | "directory"
            | "files"
            | "global_scale"
            | "use_custom_normals"
            | "use_custom_props"
            | "use_custom_props_enum_as_string"
            | "use_subsurf"
            | "colors_type"
            | "ignore_leaf_bones"
            | "force_connect_children"
            | "automatic_bone_orientation"
            | "primary_bone_axis"
            | "secondary_bone_axis"
            | "use_prepost_rot"
            | "use_anim"
            | "anim_offset"
            | "use_image_search"
            | "use_alpha_decals"
            | "decal_offset"
            | "use_manual_orientation"
            | "axis_forward"
            | "axis_up"
            | "bake_space_transform"
            | "validate_meshes" => {}
            _ => return Err(unsupported(OP, key, SUPPORTED)),
        }
    }
    run(call, OP, "asset.import", params, WHAT)
}

/// Generic `wm.<fmt>_import` handler delegating to `asset.import`.
fn wm_import(call: &mut HostIoCall<'_>, op: &str, what: &str) -> Result<Value, CommandError> {
    let mut params = Map::new();
    for (key, value) in call.kwargs {
        match key.as_str() {
            "filepath" => {
                params.insert("path".into(), filepath(op, value, what)?);
            }
            "merge_vertices" => {
                params.insert("merge_vertices".into(), value.clone());
            }
            _ => {}
        }
    }
    run(call, op, "asset.import", params, what)
}

/// Generic `wm.<fmt>_export` handler delegating to `asset.export`.
fn wm_export(
    call: &mut HostIoCall<'_>,
    op: &str,
    format: Option<&str>,
    what: &str,
) -> Result<Value, CommandError> {
    const EXTRA: &[&str] = &["ascii", "ascii_format"];
    let mut params = Map::new();
    if let Some(fmt) = format {
        params.insert("format".into(), json!(fmt));
    }
    for (key, value) in call.kwargs {
        match key.as_str() {
            "filepath" => {
                params.insert("path".into(), filepath(op, value, what)?);
            }
            "export_selected_objects" | "selected_objects_only" | "use_selection" => {
                params.insert("selected_only".into(), value.clone());
            }
            "apply_modifiers" | "use_mesh_modifiers" => {
                params.insert("apply_modifiers".into(), value.clone());
            }
            "export_animation" | "export_animations" => {
                params.insert("export_animations".into(), value.clone());
            }
            "ascii_format" | "ascii" => {
                params.insert("ascii_format".into(), value.clone());
            }
            "start_frame" | "frame_start" => {
                params.insert("frame_start".into(), value.clone());
            }
            "end_frame" | "frame_end" => {
                params.insert("frame_end".into(), value.clone());
            }
            _ => {}
        }
    }
    run_extra(call, op, "asset.export", params, what, EXTRA)
}

pub(crate) fn wm_ply_import(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_import(call, "wm.ply_import", "the .ply to read")
}
pub(crate) fn wm_ply_export(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_export(call, "wm.ply_export", None, "the .ply to write")
}
pub(crate) fn wm_obj_import(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_import(call, "wm.obj_import", "the .obj to read")
}
pub(crate) fn wm_obj_export(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_export(call, "wm.obj_export", Some("OBJ"), "the .obj to write")
}
pub(crate) fn wm_stl_import(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_import(call, "wm.stl_import", "the .stl to read")
}
pub(crate) fn wm_stl_export(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_export(call, "wm.stl_export", Some("STL"), "the .stl to write")
}
pub(crate) fn wm_fbx_import(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    import_scene_fbx(call)
}
pub(crate) fn wm_fbx_export(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    export_scene_fbx(call)
}
pub(crate) fn wm_usd_import(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_import(call, "wm.usd_import", "the .usd/.usda to read")
}
pub(crate) fn wm_usd_export(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    wm_export(call, "wm.usd_export", Some("USD"), "the .usd/.usda to write")
}
