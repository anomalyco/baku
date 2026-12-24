//! `bake.snow`: bake height, normal, delta, stain and soak maps from cached
//! .bsnow frames or from a live overlay snow source.
use super::{Host, NativeContext};
use ba_core::dom::NativeEngine;
use ba_protocol::{CommandError, ErrorCode};
use ba_snow_gpu::SnowError;
use ba_snow_gpu::cache;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

const ALL_MAPS: [&str; 5] = ["height", "normal", "delta", "stain", "soak"];
const BAKE_SNOW_KEYS: &[&str] = &[
    "output_dir",
    "cache_dir",
    "snow_index",
    "frame",
    "initial_frame",
    "maps",
    "format",
    "resolution",
    "width",
    "height",
    "normal_space",
    "region_min",
    "region_max",
    "target",
    "uv_map",
    "margin_px",
];

/// `bake.snow` without a live overlay: reads cached frames from `cache_dir`.
pub fn handle(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let empty = Map::new();
    let map = match params {
        Value::Null => &empty,
        Value::Object(map) => map,
        other => {
            return Err(validation(
                format!("'params' must be an object, got {other}"),
                "Pass named parameters such as {\"cache_dir\": \"snow\", \"output_dir\": \"maps\", \"frame\": 1}.",
            ));
        }
    };
    check_keys(map)?;
    let cache_raw = required_string(map, "cache_dir")?;
    let blend_file = ctx.engine.file_path();
    let cache_expanded = expand_path(&cache_raw, &blend_file)?;
    let cache_dir = ctx
        .host
        .resolve(Path::new(&cache_expanded), false)
        .map_err(|mut error| {
            error.message = format!("cache_dir '{cache_raw}': {}", error.message);
            error
        })?;
    let frame = required_u32(map, "frame")?;
    let initial_explicit = matches!(map.get("initial_frame"), Some(value) if !value.is_null());
    let initial_frame = optional_u32(map.get("initial_frame"), "initial_frame")?.unwrap_or(0);
    let current = read_cached_frame(&cache_dir, frame)?;
    let initial = if initial_frame == frame {
        Some(current.clone())
    } else {
        match cache::read_frame(&cache_dir, initial_frame) {
            Ok(initial) => {
                if initial.frame != initial_frame {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "Snow frame file for frame {initial_frame} holds frame {}",
                            initial.frame
                        ),
                    ));
                }
                Some(initial)
            }
            Err(SnowError::Io(error))
                if error.kind() == std::io::ErrorKind::NotFound && !initial_explicit =>
            {
                None
            }
            Err(error) => {
                return Err(frame_error(
                    &error,
                    initial_frame,
                    "initial frame",
                    initial_explicit,
                ));
            }
        }
    };
    let output_raw = required_string(map, "output_dir")?;
    let output_expanded = expand_path(&output_raw, &blend_file)?;
    let output_dir = ctx
        .host
        .resolve(Path::new(&output_expanded), true)
        .map_err(|mut error| {
            error.message = format!("output_dir '{output_raw}': {}", error.message);
            error
        })?;
    let opts = bake_opts(map, &output_dir);
    let destinations = map_destinations(&output_dir, map)?;
    let mut announced = 0usize;
    let mut before_error = None;
    for destination in &destinations {
        if let Err(error) = ctx.host.before_write(destination) {
            before_error = Some(error);
            break;
        }
        announced += 1;
    }
    if let Some(error) = before_error {
        for destination in &destinations[..announced] {
            ctx.host.after_write(destination);
        }
        return Err(error);
    }
    let result = ba_ffi::snow_export::bake_snow_maps_from_meshes(
        Some(&*ctx.engine),
        &current.mesh,
        initial.as_ref().map(|frame| &frame.mesh),
        None,
        &opts,
    );
    for destination in &destinations[..announced] {
        ctx.host.after_write(destination);
    }
    result.map_err(bake_error)
}

/// `bake.snow` with a live overlay: evaluates the overlay snow source at `frame`.
pub fn handle_with_overlay(
    engine: &mut NativeEngine,
    overlay: &mut ba_ffi::EngineOverlay,
    host: &mut dyn Host,
    params: &Value,
) -> Result<Value, CommandError> {
    let empty = Map::new();
    let map = match params {
        Value::Null => &empty,
        Value::Object(map) => map,
        other => {
            return Err(validation(
                format!("'params' must be an object, got {other}"),
                "Pass named parameters such as {\"output_dir\": \"maps\", \"frame\": 1}.",
            ));
        }
    };
    check_keys(map)?;
    let frame = required_u32(map, "frame")?;
    let snow_index = optional_u32(map.get("snow_index"), "snow_index")?.unwrap_or(0);
    let output_raw = required_string(map, "output_dir")?;
    let blend_file = engine.file_path();
    let output_expanded = expand_path(&output_raw, &blend_file)?;
    let output_dir = host
        .resolve(Path::new(&output_expanded), true)
        .map_err(|mut error| {
            error.message = format!("output_dir '{output_raw}': {}", error.message);
            error
        })?;
    let opts = bake_opts(map, &output_dir);
    let destinations = map_destinations(&output_dir, map)?;
    let mut announced = 0usize;
    let mut before_error = None;
    for destination in &destinations {
        if let Err(error) = host.before_write(destination) {
            before_error = Some(error);
            break;
        }
        announced += 1;
    }
    if let Some(error) = before_error {
        for destination in &destinations[..announced] {
            host.after_write(destination);
        }
        return Err(error);
    }
    let result =
        ba_ffi::snow_export::bake_overlay_snow_maps(engine, overlay, snow_index, frame, &opts);
    for destination in &destinations[..announced] {
        host.after_write(destination);
    }
    result.map_err(bake_error)
}

fn bake_opts(map: &Map<String, Value>, output_dir: &Path) -> Value {
    let mut opts = map.clone();
    for key in ["action", "cache_dir", "frame", "snow_index"] {
        opts.remove(key);
    }
    let resolved = output_dir.to_string_lossy().into_owned();
    opts.insert("output_dir".to_owned(), Value::String(resolved));
    Value::Object(opts)
}

fn read_cached_frame(cache_dir: &Path, frame: u32) -> Result<ba_snow_gpu::SnowFrame, CommandError> {
    let snow = cache::read_frame(cache_dir, frame)
        .map_err(|error| frame_error(&error, frame, "frame", true))?;
    if snow.frame != frame {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Snow frame file for frame {frame} holds frame {}",
                snow.frame
            ),
        ));
    }
    Ok(snow)
}

fn frame_error(error: &SnowError, frame: u32, label: &str, required: bool) -> CommandError {
    if let SnowError::Io(io) = error
        && io.kind() == std::io::ErrorKind::NotFound
    {
        let hint = if required {
            "Check cache_dir and the frame number."
        } else {
            "The default initial frame 0 is optional."
        };
        return CommandError::new(
            ErrorCode::NotFound,
            format!("The {label} {frame} is missing from the snow cache"),
        )
        .with_hint(hint);
    }
    CommandError::new(
        ErrorCode::InternalError,
        format!("Reading snow {label} {frame}: {error}"),
    )
}

fn bake_error(error: anyhow::Error) -> CommandError {
    CommandError::new(
        ErrorCode::InternalError,
        format!("Baking snow maps: {error:#}"),
    )
}

fn required_string(map: &Map<String, Value>, key: &str) -> Result<String, CommandError> {
    map.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            validation(
                format!("Missing {key}"),
                format!("Pass {key}: a directory path."),
            )
        })
}

fn check_keys(map: &Map<String, Value>) -> Result<(), CommandError> {
    if let Some(key) = map
        .keys()
        .find(|key| !BAKE_SNOW_KEYS.contains(&key.as_str()))
    {
        return Err(validation(
            format!("Unknown bake.snow parameter '{key}'"),
            "Pass output_dir, frame, maps, format, width, height, normal_space, region_min/region_max, target, uv_map or margin_px.",
        ));
    }
    Ok(())
}

fn required_u32(map: &Map<String, Value>, key: &str) -> Result<u32, CommandError> {
    match map.get(key) {
        None | Some(Value::Null) => Err(validation(
            format!("Missing {key}"),
            "Pass frame: the snow frame number.",
        )),
        Some(value) => optional_u32(Some(value), key)?.ok_or_else(|| {
            validation(
                format!("Missing {key}"),
                "Pass frame: the snow frame number.",
            )
        }),
    }
}

fn optional_u32(value: Option<&Value>, path: &str) -> Result<Option<u32>, CommandError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(number) = value.as_u64() else {
        return Err(validation(
            format!("'{path}' must be a non-negative integer, got {value}"),
            "Pass a frame number.",
        ));
    };
    u32::try_from(number)
        .map(Some)
        .map_err(|_| validation(format!("'{path}' is out of range"), "Pass a frame number."))
}

fn expand_path(raw: &str, blend_file: &str) -> Result<String, CommandError> {
    let mut path = raw.to_string();
    if (path == "~" || path.starts_with("~/") || (cfg!(windows) && path.starts_with("~\\")))
        && let Some(text) = ba_protocol::platform::expand_home(&path).to_str()
    {
        path = text.to_string();
    }
    if let Some(rest) = path.strip_prefix("//") {
        if blend_file.is_empty() {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot resolve Blender-relative path '{raw}': no .blend file is open or saved yet"
                ),
            ));
        }
        let parent = Path::new(blend_file)
            .parent()
            .unwrap_or_else(|| Path::new(""));
        path = parent.join(rest).to_string_lossy().into_owned();
    }
    Ok(path)
}

fn map_names(map: &Map<String, Value>) -> Result<Vec<String>, CommandError> {
    match map.get("maps") {
        None | Some(Value::Null) => Ok(ALL_MAPS.iter().map(|name| (*name).to_owned()).collect()),
        Some(value) => {
            let Some(items) = value.as_array() else {
                return Err(validation(
                    "snow bake 'maps' must be an array of map names",
                    "Use height, normal, delta, stain and soak.",
                ));
            };
            if items.is_empty() {
                return Err(validation(
                    "snow bake 'maps' must not be empty",
                    "Name at least one of height, normal, delta, stain or soak.",
                ));
            }
            let mut names: Vec<String> = Vec::with_capacity(items.len());
            for item in items {
                let Some(raw) = item.as_str() else {
                    return Err(validation(
                        "snow bake 'maps' entries must be strings",
                        "Use height, normal, delta, stain and soak.",
                    ));
                };
                let name = raw.trim().to_ascii_lowercase();
                if !ALL_MAPS.contains(&name.as_str()) {
                    return Err(validation(
                        format!("Unknown snow bake map '{raw}'"),
                        "Use height, normal, delta, stain and soak.",
                    ));
                }
                if names.iter().any(|existing| existing == &name) {
                    return Err(validation(
                        format!("Duplicate snow bake map '{name}'"),
                        "List each map once.",
                    ));
                }
                names.push(name);
            }
            Ok(names)
        }
    }
}

fn format_extension(map: &Map<String, Value>) -> Result<&'static str, CommandError> {
    match map.get("format") {
        None | Some(Value::Null) => Ok("exr"),
        Some(value) => {
            let Some(raw) = value.as_str() else {
                return Err(validation(
                    "snow bake 'format' must be a string",
                    "Use exr32, png16 or png8.",
                ));
            };
            match raw.trim().to_ascii_lowercase().as_str() {
                "exr32" => Ok("exr"),
                "png16" | "png8" => Ok("png"),
                _ => Err(validation(
                    format!("Unknown snow bake format '{raw}'"),
                    "Use exr32, png16 or png8.",
                )),
            }
        }
    }
}

fn map_destinations(
    output_dir: &Path,
    map: &Map<String, Value>,
) -> Result<Vec<PathBuf>, CommandError> {
    let names = map_names(map)?;
    let extension = format_extension(map)?;
    Ok(names
        .into_iter()
        .map(|name| output_dir.join(format!("{name}.{extension}")))
        .collect())
}

fn validation(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}
