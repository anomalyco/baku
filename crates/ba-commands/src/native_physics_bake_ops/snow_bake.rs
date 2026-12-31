//! `bake.snow`: bake height, normal, delta, stain and soak maps from cached
//! .bsnow frames or from a live overlay snow source.
use super::{Host, NativeContext};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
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

/// Validated `bake.snow` request values shared by the cached and overlay paths.
#[derive(Debug)]
struct ValidatedBake {
    output_dir: String,
    frame: u32,
    initial_frame: u32,
    snow_index: u32,
    maps: Vec<String>,
    format: &'static str,
}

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
    let validated = validate_common(map)?;
    let cache_raw = required_string(
        map,
        "cache_dir",
        "Pass cache_dir: a directory path to cached snow frames.",
    )?;
    let blend_file = ctx.engine.file_path();
    let cache_expanded = expand_path(&cache_raw, &blend_file)?;
    let cache_dir = ctx
        .host
        .resolve(Path::new(&cache_expanded), false)
        .map_err(|mut error| {
            error.message = format!("cache_dir '{cache_raw}': {}", error.message);
            error
        })?;
    let output_expanded = expand_path(&validated.output_dir, &blend_file)?;
    let output_dir = ctx
        .host
        .resolve(Path::new(&output_expanded), true)
        .map_err(|mut error| {
            error.message = format!("output_dir '{}': {}", validated.output_dir, error.message);
            error
        })?;
    let frame = validated.frame;
    let initial_frame = validated.initial_frame;
    let initial_explicit = matches!(map.get("initial_frame"), Some(value) if !value.is_null());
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
    let opts = bake_opts(map, &output_dir);
    let destinations = map_destinations(&output_dir, &validated.maps, validated.format);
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
    let validated = validate_common(map)?;
    let blend_file = engine.file_path();
    let output_expanded = expand_path(&validated.output_dir, &blend_file)?;
    let output_dir = host
        .resolve(Path::new(&output_expanded), true)
        .map_err(|mut error| {
            error.message = format!("output_dir '{}': {}", validated.output_dir, error.message);
            error
        })?;
    let opts = bake_opts(map, &output_dir);
    let destinations = map_destinations(&output_dir, &validated.maps, validated.format);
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
    let result = ba_ffi::snow_export::bake_overlay_snow_maps(
        engine,
        overlay,
        validated.snow_index,
        validated.frame,
        &opts,
    );
    for destination in &destinations[..announced] {
        host.after_write(destination);
    }
    result.map_err(bake_error)
}

fn validate_common(map: &Map<String, Value>) -> Result<ValidatedBake, CommandError> {
    let output_dir = required_string(
        map,
        "output_dir",
        "Pass output_dir: a directory path for the baked maps.",
    )?;
    let frame = required_u32(map, "frame", "Pass frame: the snow frame number.")?;
    let initial_frame = optional_u32(
        map.get("initial_frame"),
        "initial_frame",
        "Pass initial_frame: the reference snow frame number.",
    )?
    .unwrap_or(0);
    let snow_index = optional_u32(
        map.get("snow_index"),
        "snow_index",
        "Pass snow_index: the zero-based snow source index.",
    )?
    .unwrap_or(0);
    let maps = map_names(map)?;
    let format = format_extension(map)?;
    validate_dimensions(map)?;
    validate_normal_space(map)?;
    optional_u32(
        map.get("margin_px"),
        "margin_px",
        "Pass margin_px: a non-negative integer pixel margin.",
    )?;
    validate_region(map)?;
    validate_optional_name(
        map,
        "target",
        "Pass target: the name of a mesh object with a UV map.",
    )?;
    validate_optional_name(
        map,
        "uv_map",
        "Pass uv_map: the name of a UV layer on the target mesh.",
    )?;
    Ok(ValidatedBake {
        output_dir,
        frame,
        initial_frame,
        snow_index,
        maps,
        format,
    })
}

fn validate_dimensions(map: &Map<String, Value>) -> Result<(), CommandError> {
    let resolution = optional_u32(
        map.get("resolution"),
        "resolution",
        "Pass resolution: the square map size in pixels (default 512).",
    )?
    .unwrap_or(512);
    if resolution == 0 {
        return Err(validation(
            "'resolution' must be at least 1, got 0",
            "Pass resolution: a positive map size in pixels (default 512).",
        ));
    }
    let width = optional_u32(
        map.get("width"),
        "width",
        "Pass width: the map width in pixels.",
    )?
    .unwrap_or(resolution);
    if width == 0 {
        return Err(validation(
            "'width' must be at least 1, got 0",
            "Pass width: a positive map width in pixels.",
        ));
    }
    let height = optional_u32(
        map.get("height"),
        "height",
        "Pass height: the map height in pixels.",
    )?
    .unwrap_or(resolution);
    if height == 0 {
        return Err(validation(
            "'height' must be at least 1, got 0",
            "Pass height: a positive map height in pixels.",
        ));
    }
    if (width as usize).checked_mul(height as usize).is_none() {
        return Err(validation(
            format!("'width' {width} times 'height' {height} overflows the image size"),
            "Pass a smaller width or height.",
        ));
    }
    Ok(())
}

fn validate_normal_space(map: &Map<String, Value>) -> Result<(), CommandError> {
    match map.get("normal_space") {
        None | Some(Value::Null) => Ok(()),
        Some(value) => {
            let Some(raw) = value.as_str() else {
                return Err(validation(
                    format!("'normal_space' must be a string, got {value}"),
                    "Use tangent or world.",
                ));
            };
            match raw.trim().to_ascii_lowercase().as_str() {
                "tangent" | "world" => Ok(()),
                _ => Err(validation(
                    format!("Unknown 'normal_space' '{raw}'"),
                    "Use tangent or world.",
                )),
            }
        }
    }
}

fn validate_optional_name(
    map: &Map<String, Value>,
    key: &str,
    hint: &str,
) -> Result<(), CommandError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(raw)) if !raw.trim().is_empty() => Ok(()),
        Some(Value::String(_)) => Err(validation(format!("'{key}' must not be empty"), hint)),
        Some(other) => Err(validation(
            format!("'{key}' must be a string, got {other}"),
            hint,
        )),
    }
}

fn parse_vec3_option(
    map: &Map<String, Value>,
    key: &str,
) -> Result<Option<[f32; 3]>, CommandError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(items) = value.as_array() else {
        return Err(validation(
            format!("'{key}' must be an array of 3 numbers, got {value}"),
            "Pass region_min and region_max together as [x, y, z] world-space bounds.",
        ));
    };
    if items.len() != 3 {
        return Err(validation(
            format!("'{key}' must have exactly 3 numbers, got {}", items.len()),
            "Pass region_min and region_max as [x, y, z] arrays.",
        ));
    }
    let mut out = [0.0f32; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        let Some(number) = item.as_f64() else {
            return Err(validation(
                format!("'{key}' must contain only numbers, got {item}"),
                "Pass region_min and region_max as [x, y, z] arrays of finite numbers.",
            ));
        };
        let converted = number as f32;
        if !converted.is_finite() {
            return Err(validation(
                format!("'{key}' value {item} is not a finite 32-bit float"),
                "Pass finite region_min and region_max coordinates.",
            ));
        }
        *slot = converted;
    }
    Ok(Some(out))
}

fn validate_region(map: &Map<String, Value>) -> Result<(), CommandError> {
    match (
        parse_vec3_option(map, "region_min")?,
        parse_vec3_option(map, "region_max")?,
    ) {
        (None, None) => Ok(()),
        (Some(min), Some(max)) => {
            if !(max[0] > min[0] && max[1] > min[1]) {
                return Err(validation(
                    format!(
                        "'region_min' {min:?} and 'region_max' {max:?} need max.x > min.x and max.y > min.y"
                    ),
                    "Pass region_min and region_max with max.x > min.x and max.y > min.y.",
                ));
            }
            if max[2] < min[2] {
                return Err(validation(
                    format!("'region_min' {min:?} and 'region_max' {max:?} need max.z >= min.z"),
                    "Pass region_min and region_max with max.z >= min.z (equal Z is allowed for flat snow).",
                ));
            }
            Ok(())
        }
        _ => Err(validation(
            "'region_min' and 'region_max' must be provided together",
            "Pass both region_min and region_max as [x, y, z] arrays, or omit both.",
        )),
    }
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
    if let Some(SnowError::InvalidConfig(message)) = error.downcast_ref::<SnowError>() {
        return validation(
            format!("Invalid bake.snow params: {message}"),
            "Check width, height, region_min/region_max, target and uv_map.",
        );
    }
    CommandError::new(
        ErrorCode::InternalError,
        format!("Baking snow maps: {error:#}"),
    )
}

fn required_string(
    map: &Map<String, Value>,
    key: &str,
    hint: &str,
) -> Result<String, CommandError> {
    match map.get(key) {
        None | Some(Value::Null) => Err(validation(
            format!("Missing required '{key}' in bake.snow params"),
            hint,
        )),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Err(validation(format!("'{key}' must not be empty"), hint))
            } else {
                Ok(trimmed.to_owned())
            }
        }
        Some(other) => Err(validation(
            format!("'{key}' must be a string, got {other}"),
            hint,
        )),
    }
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

fn required_u32(
    map: &Map<String, Value>,
    key: &str,
    hint: &str,
) -> Result<u32, CommandError> {
    match map.get(key) {
        None | Some(Value::Null) => Err(validation(
            format!("Missing required '{key}' in bake.snow params"),
            hint,
        )),
        Some(value) => optional_u32(Some(value), key, hint)?.ok_or_else(|| {
            validation(
                format!("Missing required '{key}' in bake.snow params"),
                hint,
            )
        }),
    }
}

fn optional_u32(value: Option<&Value>, key: &str, hint: &str) -> Result<Option<u32>, CommandError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(number) = value.as_u64() else {
        return Err(validation(
            format!("'{key}' must be a non-negative integer, got {value}"),
            hint,
        ));
    };
    u32::try_from(number).map(Some).map_err(|_| {
        validation(
            format!("'{key}' {number} is out of range for a 32-bit unsigned integer"),
            hint,
        )
    })
}

fn expand_path(raw: &str, blend_file: &str) -> Result<String, CommandError> {
    let mut path = raw.to_string();
    if (path == "~" || path.starts_with("~/") || (cfg!(windows) && path.starts_with("~\\")))
        && let Some(text) = ba_core::engine_abi::platform::expand_home(&path).to_str()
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
                        format!("Unknown snow bake map '{raw}' in 'maps'"),
                        "Use height, normal, delta, stain and soak.",
                    ));
                }
                if names.iter().any(|existing| existing == &name) {
                    return Err(validation(
                        format!("Duplicate snow bake map '{name}' in 'maps'"),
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

fn map_destinations(output_dir: &Path, maps: &[String], extension: &str) -> Vec<PathBuf> {
    maps.iter()
        .map(|name| output_dir.join(format!("{name}.{extension}")))
        .collect()
}

fn validation(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn validate(params: Value) -> Result<ValidatedBake, CommandError> {
        let Value::Object(map) = params else {
            panic!("test params must be an object");
        };
        check_keys(&map)?;
        validate_common(&map)
    }

    fn err_for(params: Value, key: &str) -> CommandError {
        let error = validate(params).expect_err("expected a validation error");
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains(key),
            "{} should name {key}",
            error.message
        );
        assert!(
            error
                .fix_hint
                .as_deref()
                .is_some_and(|hint| !hint.trim().is_empty()),
            "validation error needs a fix_hint"
        );
        error
    }

    #[test]
    fn maps_must_be_non_empty_known_and_unique() {
        let error = err_for(
            json!({"output_dir": "maps", "frame": 1, "maps": []}),
            "maps",
        );
        assert!(error.message.contains("empty"));
        err_for(
            json!({"output_dir": "maps", "frame": 1, "maps": ["height", "height"]}),
            "maps",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "maps": ["gloss"]}),
            "maps",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "maps": ["height", 1]}),
            "maps",
        );
    }

    #[test]
    fn format_must_be_known() {
        err_for(
            json!({"output_dir": "maps", "frame": 1, "format": "jpg"}),
            "format",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "format": 7}),
            "format",
        );
    }

    #[test]
    fn region_bounds_require_both_keys_and_ordered_xy_and_z() {
        for (min, max) in [
            ([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]),
            ([0.0, 0.0, 0.0], [1.0, 0.0, 2.0]),
            ([1.0, 0.0, 0.0], [0.0, 1.0, 2.0]),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 2.0]),
            ([0.0, 0.0, 2.0], [1.0, 1.0, 1.0]),
        ] {
            let error = err_for(
                json!({
                    "output_dir": "maps",
                    "frame": 1,
                    "region_min": min,
                    "region_max": max,
                }),
                "region_min",
            );
            assert!(error.message.contains("region_max"));
        }
        assert!(
            validate(json!({
                "output_dir": "maps",
                "frame": 1,
                "region_min": [-1.0, -1.0, 0.5],
                "region_max": [1.0, 1.0, 0.5],
            }))
            .is_ok()
        );
    }

    #[test]
    fn region_min_and_max_must_be_paired() {
        let error = err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "region_min": [0.0, 0.0, 0.0],
            }),
            "region_min",
        );
        assert!(error.message.contains("region_max"));
        let error = err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "region_max": [1.0, 1.0, 1.0],
            }),
            "region_max",
        );
        assert!(error.message.contains("region_min"));
    }

    #[test]
    fn region_vectors_need_three_finite_f32_numbers() {
        let error = err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "region_min": [1e300, 0.0, 0.0],
                "region_max": [1.0, 1.0, 1.0],
            }),
            "region_min",
        );
        assert!(error.message.contains("finite"));
        err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "region_min": [0.0, 0.0],
                "region_max": [1.0, 1.0, 1.0],
            }),
            "region_min",
        );
        err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "region_min": [0.0, "north", 0.0],
                "region_max": [1.0, 1.0, 1.0],
            }),
            "region_min",
        );
        err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 1.0, 2.0],
            }),
            "region_max",
        );
    }

    #[test]
    fn dimensions_and_resolution_must_be_positive() {
        err_for(
            json!({"output_dir": "maps", "frame": 1, "resolution": 0}),
            "resolution",
        );
        err_for(
            json!({
                "output_dir": "maps",
                "frame": 1,
                "resolution": 0,
                "width": 4,
                "height": 4,
            }),
            "resolution",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "width": 0}),
            "width",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "height": 0}),
            "height",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "width": -4}),
            "width",
        );
    }

    #[test]
    fn normal_space_must_be_tangent_or_world() {
        err_for(
            json!({"output_dir": "maps", "frame": 1, "normal_space": "object"}),
            "normal_space",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "normal_space": 1}),
            "normal_space",
        );
        assert!(
            validate(json!({
                "output_dir": "maps",
                "frame": 1,
                "normal_space": " World ",
            }))
            .is_ok()
        );
    }

    #[test]
    fn target_and_uv_map_must_be_non_empty_strings_when_given() {
        err_for(
            json!({"output_dir": "maps", "frame": 1, "target": "  "}),
            "target",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "target": 7}),
            "target",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "uv_map": ""}),
            "uv_map",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "uv_map": 7}),
            "uv_map",
        );
        assert!(
            validate(json!({
                "output_dir": "maps",
                "frame": 1,
                "target": null,
                "uv_map": null,
            }))
            .is_ok()
        );
    }

    #[test]
    fn margin_px_must_be_a_non_negative_u32() {
        err_for(
            json!({"output_dir": "maps", "frame": 1, "margin_px": -1}),
            "margin_px",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "margin_px": 1.5}),
            "margin_px",
        );
        err_for(
            json!({"output_dir": "maps", "frame": 1, "margin_px": 4_294_967_296u64}),
            "margin_px",
        );
    }

    #[test]
    fn required_fields_name_their_key_and_params() {
        for (params, key) in [
            (json!({"frame": 1}), "output_dir"),
            (json!({"output_dir": "maps"}), "frame"),
        ] {
            let error = err_for(params, key);
            assert!(error.message.contains("params"));
        }
    }

    #[test]
    fn valid_full_options_parse() {
        let validated = validate(json!({
            "output_dir": "maps",
            "cache_dir": "cache",
            "frame": 3,
            "initial_frame": 1,
            "snow_index": 2,
            "maps": ["height", "normal"],
            "format": "png16",
            "resolution": 32,
            "width": 16,
            "height": 8,
            "normal_space": "World",
            "region_min": [-1.0, -2.0, 0.0],
            "region_max": [1.0, 2.0, 0.0],
            "target": null,
            "uv_map": null,
            "margin_px": 0,
        }))
        .expect("valid options");
        assert_eq!(validated.frame, 3);
        assert_eq!(validated.initial_frame, 1);
        assert_eq!(validated.snow_index, 2);
        assert_eq!(
            validated.maps,
            vec!["height".to_owned(), "normal".to_owned()]
        );
        assert_eq!(validated.format, "png");
        assert_eq!(validated.output_dir, "maps");
    }
}
