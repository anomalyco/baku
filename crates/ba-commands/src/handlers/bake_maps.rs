//! GPU UV-space map baking ("bake.maps").
//!
//! Geometry extraction lives in the sibling `bake_geometry` module; the bake itself and the
//! image encoders live in `ba_bake_gpu`. This module owns the command contract: parsing the
//! flattened settings, optional high/cage loading, root-confined output paths, and publishing
//! all map files as one rollback-safe pack.

use super::command_files::Files;
use crate::file_rollback::{self, CreatedDirs};
use crate::{CommandContext, HandlerRegistry};
use ba_bake_gpu::{Bake, Settings};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const COMMAND_KEYS: [&str; 5] = ["low", "high", "cage", "directory", "pack"];

fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

fn settings_hint() -> &'static str {
    "Check ba describe bake.maps --full for the settings and their ranges."
}

fn required_string(params: &Value, key: &str) -> Result<String, CommandError> {
    let value = params
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| invalid(format!("Missing required string '{key}'"), settings_hint()))?;
    Ok(value.to_string())
}

fn optional_string(params: &Value, key: &str) -> Result<Option<String>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value.clone())),
        Some(Value::String(_)) => Err(invalid(
            format!("'{key}' must not be empty"),
            format!("Omit '{key}' to leave it unset."),
        )),
        Some(_) => Err(invalid(
            format!("'{key}' must be a string"),
            format!("Pass a mesh name for '{key}', or omit it."),
        )),
    }
}

fn pack_flag(params: &Value) -> Result<bool, CommandError> {
    match params.get("pack") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(invalid("'pack' must be a boolean", settings_hint())),
    }
}

fn parse_settings(params: &Value) -> Result<Settings, CommandError> {
    let Some(object) = params.as_object() else {
        return Err(invalid("'bake.maps' expects an object", settings_hint()));
    };
    let mut settings_value = Value::Object(object.clone());
    if let Value::Object(map) = &mut settings_value {
        for key in COMMAND_KEYS {
            map.remove(key);
        }
    }
    let settings: Settings = serde_json::from_value(settings_value).map_err(|error| {
        invalid(
            format!("Invalid bake.maps settings: {error}"),
            settings_hint(),
        )
    })?;
    settings.validate().map_err(|error| {
        invalid(
            format!("Invalid bake.maps settings: {error:#}"),
            settings_hint(),
        )
    })?;
    Ok(settings)
}

fn output_paths(directory: &Path, settings: &Settings) -> Vec<PathBuf> {
    let extension = settings.format.extension();
    settings
        .maps
        .iter()
        .map(|map| directory.join(format!("{}.{extension}", map.name())))
        .collect()
}

fn validate_destinations(
    files: &Files,
    destinations: &[PathBuf],
) -> Result<Vec<PathBuf>, CommandError> {
    let mut seen = HashSet::new();
    let mut resolved = Vec::with_capacity(destinations.len());
    for destination in destinations {
        let destination = files.destination(destination)?;
        let key = file_rollback::file_key(&destination)
            .map_err(|error| invalid(error, "Use a writable destination path."))?;
        // Conservative case folding also catches absent aliases on case-insensitive filesystems.
        if !seen.insert(key.to_string_lossy().to_lowercase()) {
            return Err(invalid(
                "Two requested maps resolve to the same output file",
                "Choose distinct maps and formats.",
            ));
        }
        resolved.push(destination);
    }
    Ok(resolved)
}

/// Load distinct data-blocks even for paths previously used in this file.
/// A failed pack must not leave any of the newly added images in the scene.
fn pack_images(paths: &[PathBuf]) -> Result<(), String> {
    use super::asset::{
        Handles,
        rna::{Arg, R},
    };
    let _handles = Handles::acquire()?;
    let images = R::data()?.ptr("images")?;
    let mut created = Vec::new();
    let result = (|| {
        for path in paths {
            let path = std::fs::canonicalize(path).map_err(|e| e.to_string())?;
            let image = images.make(
                "load",
                &[
                    Arg::Str(path.to_str().ok_or("invalid image path")?),
                    Arg::Bool(false),
                ],
            )?;
            created.push(image);
            image
                .ptr("colorspace_settings")?
                .write("name", Arg::Str("Non-Color"))?;
            image.exec("pack", &[])?;
            if image.opt("packed_file")?.is_none() {
                return Err("image packing failed".into());
            }
        }
        Ok(())
    })();
    if result.is_err() {
        for image in created.into_iter().rev() {
            images.exec("remove", &[Arg::Ptr(image), Arg::Bool(true)])?;
        }
    }
    result
}

fn write_io_error(destination: &Path, error: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::BlenderError,
        format!("Could not write map '{}': {error}", destination.display()),
    )
    .with_hint("Check that the output directory is writable and has free space.")
}

/// Write every map to a sibling staging file first, then replace all destinations together.
/// The file journal keeps the previous contents for script.run rollback, and a failure before
/// publication leaves every destination untouched and removes the staging files.
fn publish_maps(
    ctx: &mut CommandContext<'_>,
    directory: &Path,
    destinations: &[PathBuf],
    bake: &Bake,
    pack: bool,
) -> Result<(), CommandError> {
    let mut dirs = CreatedDirs::default();
    dirs.create(directory)
        .map_err(|error| write_io_error(directory, error))?;

    let staging = tempfile::tempdir_in(directory).map_err(|e| write_io_error(directory, e))?;
    let temps: Vec<PathBuf> = destinations
        .iter()
        .map(|p| staging.path().join(p.file_name().unwrap()))
        .collect();
    if let Err(error) = bake.write(&temps) {
        return Err(CommandError::new(
            ErrorCode::BlenderError,
            format!("bake.maps failed while writing images: {error:#}"),
        )
        .with_hint("Check that the output directory is writable and has free space."));
    }

    let point = ctx.state.files.next_seq();
    let outer = ctx.state.file_run.replace(point);
    let mut keys = Vec::new();
    let mut result = (|| -> Result<(), CommandError> {
        for destination in destinations {
            if let Some(key) = ctx
                .state
                .before_file_write(destination, ctx.config.file_rollback_max_bytes)?
            {
                keys.push(key);
            }
        }

        for (temp, destination) in temps.iter().zip(destinations) {
            if let Err(error) = ba_protocol::platform::replace_file(temp, destination) {
                return Err(write_io_error(destination, error));
            }
        }
        if pack {
            pack_images(destinations).map_err(|e| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Could not pack images: {e}"),
                )
            })?;
        }
        Ok(())
    })();
    // Whatever happened, what is at each destination now is Baku's last state for the journal.
    for key in &keys {
        ctx.state.after_file_write(key);
    }

    if let Err(original) = result {
        let mut failure = original;
        match ctx
            .state
            .plan_files(point, ctx.config.file_rollback_max_bytes, true, false)
        {
            Ok(plan) => {
                let report = ctx.state.apply_files(plan);
                if !report.not_restored.is_empty() || !report.changed_outside.is_empty() {
                    failure = CommandError::new(
                        ErrorCode::InvalidState,
                        format!("{}; map rollback incomplete", failure.message),
                    )
                    .with_details(report.to_json());
                }
            }
            Err(error) => {
                failure = CommandError::new(
                    ErrorCode::InvalidState,
                    format!(
                        "{}; map rollback failed: {}",
                        failure.message, error.message
                    ),
                )
                .with_details(error.details.unwrap_or_default());
            }
        }
        result = Err(failure);
    }
    ctx.state.file_run = outer;
    ctx.state.forget_files();
    if result.is_ok() {
        dirs.commit();
    }
    result
}

/// bake.maps: bake UV-space maps of a low mesh (against an optional high mesh and cage).
pub fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let low = required_string(params, "low")?;
    let high = optional_string(params, "high")?;
    let cage = optional_string(params, "cage")?;
    let directory = required_string(params, "directory")?;
    let pack = pack_flag(params)?;
    let settings = parse_settings(params)?;

    let files = Files::current();
    let directory = files.path(Path::new(&directory), true)?;
    if directory.exists() && !directory.is_dir() {
        return Err(invalid(
            format!("'{}' is not a directory", directory.display()),
            "Pass an output directory path.",
        ));
    }
    let requested = output_paths(&directory, &settings);
    let destinations = validate_destinations(&files, &requested)?;

    let (low_mesh, high_mesh, cage_mesh) =
        super::bake_geometry::geometry(ctx.engine, &low, high.as_deref(), cage.as_deref())?;
    let bake = ba_bake_gpu::bake(
        &low_mesh,
        high_mesh.as_deref(),
        cage_mesh.as_deref(),
        &settings,
    )
    .map_err(|error| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("bake.maps failed: {error:#}"),
        )
        .with_hint("Check the requested settings and that a suitable GPU is available.")
    })?;

    publish_maps(ctx, &directory, &destinations, &bake, pack)?;
    let paths: Vec<String> = destinations
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    let metrics = serde_json::to_value(&bake.metrics).map_err(|error| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not serialize bake metrics: {error}"),
        )
    })?;
    Ok(json!({"paths": paths, "metrics": metrics}))
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("bake.maps", handle);
}
