//! GPU UV-space map baking: `bake.maps`.
//!
//! Geometry extraction lives in the sibling `bake_geometry` module; the bake itself and the
//! image encoders live behind `ba_core::engine_abi::gpu_hook::bake`. This module owns the
//! command contract: parsing the flattened settings, optional high/cage loading, host-confined
//! output paths, and publishing
//! all map files as one pack.

use super::{Host, NativeContext, bake_geometry, invalid, scene, state};
use crate::file_rollback;
use ba_core::engine_abi::gpu_hook::bake::{self, Bake, Settings};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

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
    // Everything but the command's own parameters is a setting; a name the settings do not
    // have is refused instead of ignored.
    let mut values = object.clone();
    for key in ["low", "high", "cage", "directory", "pack"] {
        values.remove(key);
    }
    for key in ["resolution", "aa", "ao_samples", "margin_px"] {
        if let Some(raw) = values.get_mut(key) {
            // The command validator admits integral JSON floats.
            let n = raw
                .as_f64()
                .filter(|n| (0.0..=u32::MAX as f64).contains(n) && n.fract() == 0.)
                .ok_or_else(|| {
                    invalid(format!("Expected an integer for {key}"), settings_hint())
                })?;
            *raw = json!(n as u32);
        }
    }
    let settings_value = Value::Object(values);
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

const DESTINATION_HINT: &str =
    "In a script, pass root and keep outputs inside it. Module paths are read-only.";

/// The file a command may create or replace at `path`: the file the path leads to through
/// any symbolic link, inside the host's write area, and either absent or a regular file
/// with a single name.
pub(super) fn destination(host: &dyn Host, path: &Path) -> Result<PathBuf, CommandError> {
    let refused = |message: String| invalid(message, DESTINATION_HINT);
    let dest = host.resolve(path, true)?;
    // A host may leave a link in the last place alone; a write goes to what it points at,
    // which the host has to allow as well.
    let target = file_rollback::resolve_link(&dest).map_err(refused)?;
    let dest = if target == dest {
        dest
    } else {
        host.resolve(&target, true)?
    };
    match std::fs::symlink_metadata(&dest) {
        Ok(meta) if !meta.is_file() => {
            return Err(refused(format!("{} is not a regular file", dest.display())));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(refused(format!("{}: {error}", dest.display()))),
    }
    // The folders on the way may be links too: the host decides on the file they lead to.
    host.resolve(&file_rollback::file_key(&dest).map_err(refused)?, true)?;
    if file_rollback::file_identity(&dest).is_some_and(|(_, _, names)| names > 1) {
        return Err(refused("destination has multiple hard links".into()));
    }
    Ok(dest)
}

/// Whether `resolved` is another file than the `requested` one: another name, or another
/// folder once the links on the way are followed.
fn redirected(requested: &Path, resolved: &Path) -> bool {
    let folder = |path: &Path| file_rollback::file_key(path.parent().unwrap_or(Path::new("")));
    requested.file_name() != resolved.file_name()
        || !matches!((folder(requested), folder(resolved)), (Ok(a), Ok(b)) if a == b)
}

fn validate_destinations(
    host: &dyn Host,
    destinations: &[PathBuf],
) -> Result<Vec<PathBuf>, CommandError> {
    let mut seen = HashSet::new();
    let mut resolved = Vec::with_capacity(destinations.len());
    for requested in destinations {
        let link =
            std::fs::symlink_metadata(requested).is_ok_and(|meta| meta.file_type().is_symlink());
        let resolved_path = destination(host, requested)?;
        if link || redirected(requested, &resolved_path) {
            return Err(invalid(
                "Map destinations must not redirect individual files",
                "Use a directory of regular files.",
            ));
        }
        let key = file_rollback::file_key(&resolved_path)
            .map_err(|error| invalid(error, "Use a writable destination path."))?;
        // Conservative case folding also catches absent aliases on case-insensitive filesystems.
        if !seen.insert(key.to_string_lossy().to_lowercase()) {
            return Err(invalid(
                "Two requested maps resolve to the same output file",
                "Choose distinct maps and formats.",
            ));
        }
        resolved.push(resolved_path);
    }
    Ok(resolved)
}

/// Refuse an output directory that cannot be one: its nearest existing ancestor, links
/// followed, has to be a directory.
fn check_directory(directory: &Path) -> Result<(), CommandError> {
    let existing = directory.ancestors().find(|ancestor| {
        !ancestor.as_os_str().is_empty()
            && !matches!(
                std::fs::symlink_metadata(ancestor),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound
            )
    });
    if existing.is_some_and(|ancestor| !ancestor.is_dir()) {
        return Err(invalid(
            format!("'{}' is not a directory", directory.display()),
            "Pass an output directory path.",
        ));
    }
    Ok(())
}
/// Whether `path` is a plain file (true) or absent (false); an error for anything else.
fn plain_or_absent(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Ok(_) => Err(format!(
            "'{}' is in the way (a directory or a link where the command writes a file)",
            path.display()
        )),
        Err(error) => Err(format!("'{}': {error}", path.display())),
    }
}

/// A directory inside the output directory that new files are written into before they
/// replace their destinations together. Dropping it removes what is still staged and the
/// directories it created, unless the files were published.
pub(super) struct Staging {
    dir: Option<tempfile::TempDir>,
    /// Directories created for the output directory, outermost first.
    created: Vec<PathBuf>,
}

impl Staging {
    /// Create `directory` when it is missing, and a staging directory inside it. The host
    /// is asked about the folder the path really leads to, before anything is created and
    /// again afterwards: a link put in its place meanwhile must not take the files elsewhere.
    pub(super) fn new(host: &dyn Host, directory: &Path) -> Result<Self, String> {
        let confined = |path: &Path| -> Result<PathBuf, String> {
            let real = file_rollback::file_key(path)?;
            host.resolve(&real, true).map_err(|error| error.message)?;
            Ok(real)
        };
        let expected = confined(directory)?;
        let mut staging = Self {
            dir: None,
            created: Vec::new(),
        };
        let missing: Vec<&Path> = directory
            .ancestors()
            .take_while(|dir| {
                !dir.as_os_str().is_empty() && std::fs::symlink_metadata(dir).is_err()
            })
            .collect();
        for dir in missing.into_iter().rev() {
            match std::fs::create_dir(dir) {
                Ok(()) => staging.created.push(dir.to_path_buf()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        if !directory.is_dir() {
            return Err(format!("{} is not a directory", directory.display()));
        }
        let moved = || format!("{} changed while the command ran", directory.display());
        if confined(directory)? != expected {
            return Err(moved());
        }
        let dir = tempfile::Builder::new()
            .prefix(".ba-staging-")
            .tempdir_in(directory)
            .map_err(|error| error.to_string())?;
        let inside = file_rollback::file_key(dir.path())?;
        staging.dir = Some(dir);
        if inside.parent() != Some(expected.as_path()) {
            return Err(moved());
        }
        Ok(staging)
    }
    /// Where the new contents of `destination` are staged: under its own file name.
    pub(super) fn file(&self, destination: &Path) -> PathBuf {
        let dir = self.dir.as_ref().map_or(Path::new(""), |dir| dir.path());
        dir.join(destination.file_name().unwrap_or_default())
    }

    /// Put every staged file in place of its destination as one change: either all of them
    /// are in place, or every destination is as it was. Existing destinations are moved aside
    /// into the staging directory first and moved back when a later step fails.
    pub(super) fn publish(mut self, destinations: &[PathBuf]) -> Result<(), String> {
        let staged: Vec<PathBuf> = destinations.iter().map(|dest| self.file(dest)).collect();
        for target in destinations {
            plain_or_absent(target).map_err(|error| format!("{error}; nothing was changed"))?;
        }
        let aside_dir = self.file(Path::new(".previous"));
        std::fs::create_dir(&aside_dir).map_err(|error| error.to_string())?;
        let mut set_aside: Vec<(&Path, PathBuf)> = Vec::new();
        let mut published: Vec<&Path> = Vec::new();
        let result = (|| -> Result<(), String> {
            for (index, target) in destinations.iter().enumerate() {
                if plain_or_absent(target)? {
                    let aside = aside_dir.join(index.to_string());
                    std::fs::rename(target, &aside).map_err(|error| {
                        format!("could not move '{}' aside: {error}", target.display())
                    })?;
                    set_aside.push((target, aside));
                }
            }
            for (staged, target) in staged.iter().zip(destinations) {
                std::fs::rename(staged, target).map_err(|error| {
                    format!(
                        "could not move a new file to '{}': {error}",
                        target.display()
                    )
                })?;
                published.push(target);
            }
            Ok(())
        })();
        let Err(error) = result else {
            self.created.clear();
            return Ok(());
        };
        let mut left = Vec::new();
        for file in published.iter().rev() {
            if let Err(error) = std::fs::remove_file(file) {
                left.push(format!("the new '{}' stays ({error})", file.display()));
            }
        }
        for (target, aside) in set_aside.iter().rev() {
            if let Err(error) = std::fs::rename(aside, target) {
                left.push(format!(
                    "the previous '{}' is at '{}' ({error})",
                    target.display(),
                    aside.display()
                ));
            }
        }
        if left.is_empty() {
            return Err(format!("{error}; the previous files are unchanged"));
        }
        // The staging directory still holds previous files: leave it for the user.
        if let Some(dir) = self.dir.take() {
            let _ = dir.keep();
        }
        self.created.clear();
        Err(format!(
            "{error}; restoring the previous files failed too: {}",
            left.join("; ")
        ))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        drop(self.dir.take());
        for dir in self.created.iter().rev() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// Add each staged map to the document as a packed Non-Color image that names its final
/// path. A failure leaves the document without any of them.
fn pack_images(
    engine: &mut NativeEngine,
    staged: &[PathBuf],
    final_paths: &[PathBuf],
) -> Result<(), String> {
    let checkpoint = engine.checkpoint();
    let result = (|| -> Result<(), String> {
        for (path, final_path) in staged.iter().zip(final_paths) {
            let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or("invalid image path")?;
            let final_path = final_path.to_str().ok_or("invalid output path")?;
            let image = engine
                .create_packed_image(name, final_path, &bytes)
                .map_err(|error| error.to_string())?;
            let name = scene::name(engine, image).map_err(|error| error.message)?;
            engine
                .set_str(image, "colorspace_settings.name", "Non-Color")
                .map_err(|error| error.to_string())?;
            let image = engine
                .find(ba_core::dom::Kind::Image, &name)
                .map_err(|error| error.to_string())?;
            let packed = engine
                .image_packed_bytes(image)
                .map_err(|error| error.to_string())?;
            if packed.is_none() {
                return Err("image packing failed".into());
            }
        }
        Ok(())
    })();
    if result.is_err() {
        engine
            .restore(&checkpoint)
            .map_err(|error| error.to_string())?;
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

/// Write every map to a staging file in the output directory first, then replace all
/// destinations together. A failure before publication leaves every destination untouched,
/// removes the staging files and the directories created for them, and takes packed images
/// out of the document again. The host hears the end of every write it was told about,
/// whether or not the write happened.
fn publish_maps(
    ctx: &mut NativeContext<'_>,
    directory: &Path,
    destinations: &[PathBuf],
    bake: &Bake,
    pack: bool,
) -> Result<(), CommandError> {
    let mut announced = 0;
    let result = write_maps(ctx, directory, destinations, bake, pack, &mut announced);
    for destination in &destinations[..announced] {
        ctx.host.after_write(destination);
    }
    result
}

/// The writes of [`publish_maps`]; `announced` counts the destinations the host was told
/// about.
fn write_maps(
    ctx: &mut NativeContext<'_>,
    directory: &Path,
    destinations: &[PathBuf],
    bake: &Bake,
    pack: bool,
    announced: &mut usize,
) -> Result<(), CommandError> {
    // The host sees each destination before any directory is created for it.
    for destination in destinations {
        ctx.host.before_write(destination)?;
        *announced += 1;
    }
    let staging =
        Staging::new(&*ctx.host, directory).map_err(|error| write_io_error(directory, error))?;
    let temps: Vec<PathBuf> = destinations
        .iter()
        .map(|destination| staging.file(destination))
        .collect();
    bake.write(&temps)
        .map_err(|error| write_io_error(directory, error))?;
    let checkpoint = ctx.engine.checkpoint();
    if pack {
        pack_images(ctx.engine, &temps, destinations)
            .map_err(|error| write_io_error(directory, error))?;
    }
    if let Err(error) = staging.publish(destinations) {
        if pack {
            ctx.engine
                .restore(&checkpoint)
                .map_err(|error| scene::shim("removing the packed maps", error))?;
        }
        return Err(write_io_error(directory, error));
    }
    Ok(())
}
/// bake.maps: bake UV-space maps of a low mesh (against an optional high mesh and cage).
pub fn handle(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let low = required_string(params, "low")?;
    let high = optional_string(params, "high")?;
    let cage = optional_string(params, "cage")?;
    let directory = required_string(params, "directory")?;
    let pack = pack_flag(params)?;
    let settings = parse_settings(params)?;

    let directory = ctx.host.resolve(Path::new(&directory), true)?;
    check_directory(&directory)?;
    let requested = output_paths(&directory, &settings);
    let destinations = validate_destinations(&*ctx.host, &requested)?;

    let (low_mesh, high_mesh, cage_mesh) =
        bake_geometry::geometry(ctx.engine, &low, high.as_deref(), cage.as_deref())?;
    if !ctx.host.gpu_enabled() {
        return Err(state(
            "bake.maps needs a GPU and this session runs without one",
            "Run the command in a session that has GPU access.",
        ));
    }
    let bake = {
        let _slot = ctx.host.gpu_slot()?;
        bake::bake(
            &low_mesh,
            high_mesh.as_deref(),
            cage_mesh.as_deref(),
            &settings,
        )
    }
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

#[cfg(test)]
mod tests {
    use super::super::bake_geometry::tests::{flat, quad, set};
    use super::super::{DirectHost, GpuHooks, dispatch, testing};
    use super::*;
    use ba_core::dom::Kind;

    const HINT: &str = "Check ba describe bake.maps --full for the settings and their ranges.";

    fn low_scene() -> NativeEngine {
        let mut engine = testing::factory();
        quad(&mut engine, "Low", flat(1., 0.), true);
        engine
    }

    fn rgb8(path: &str) -> image::RgbImage {
        image::open(path).unwrap().to_rgb8()
    }

    fn within(pixel: &image::Rgb<u8>, expected: [u8; 3], tolerance: u8) -> bool {
        pixel
            .0
            .iter()
            .zip(expected)
            .all(|(&a, b)| a.abs_diff(b) <= tolerance)
    }

    fn near(pixel: &image::Rgb<u8>, expected: [u8; 3]) -> bool {
        within(pixel, expected, 1)
    }

    /// Every file and directory under `root`, relative to it and sorted.
    fn listing(root: &Path) -> Vec<String> {
        fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                out.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
                if path.is_dir() {
                    walk(root, &path, out);
                }
            }
        }
        let mut out = Vec::new();
        walk(root, root, &mut out);
        out.sort();
        out
    }

    fn images(engine: &NativeEngine) -> usize {
        engine.document().ids("IM").count()
    }

    #[test]
    fn a_flat_plane_bakes_to_its_analytic_maps() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = testing::Session::rooted(low_scene(), root.path());
        let before = session.engine.exact_save().to_vec();
        let maps = [
            "normal",
            "object_normal",
            "ao",
            "bent_normal",
            "curvature",
            "material_id",
            "vertex_color",
        ];
        let params = json!({
            "low": "Low", "directory": "out/maps", "resolution": 32, "maps": maps,
            "margin_px": 2,
        });
        let result = session.run("bake.maps", params.clone()).unwrap();
        testing::assert_contract("bake.maps", &params, &result);
        let directory = std::fs::canonicalize(root.path().join("out/maps")).unwrap();
        let paths: Vec<&str> = result["paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|path| path.as_str().unwrap())
            .collect();
        assert_eq!(paths.len(), maps.len());
        for (path, map) in paths.iter().zip(maps) {
            assert_eq!(
                std::fs::canonicalize(path).unwrap(),
                directory.join(format!("{map}.png"))
            );
        }
        assert_eq!(result["metrics"]["covered"], 32 * 32);
        assert!(!result["metrics"]["adapter"].as_str().unwrap().is_empty());
        let expected = [
            [128, 128, 255],
            [128, 128, 255],
            [255, 255, 255],
            [128, 128, 255],
            [128, 128, 128],
            [0, 0, 0],
            [255, 255, 255],
        ];
        for ((path, map), expected) in paths.iter().zip(maps).zip(expected) {
            let image = rgb8(path);
            assert_eq!(image.dimensions(), (32, 32), "{map}");
            // The bent normal is an average over sampled rays.
            let tolerance = if map == "bent_normal" { 8 } else { 1 };
            for (x, y) in [(16, 16), (3, 4), (28, 9), (0, 31)] {
                assert!(
                    within(image.get_pixel(x, y), expected, tolerance),
                    "{map} at {x},{y}: {:?}",
                    image.get_pixel(x, y)
                );
            }
        }
        // Only the maps are left in the output directory, and the document is as it was.
        let mut names: Vec<String> = maps
            .iter()
            .map(|map| format!("out/maps/{map}.png"))
            .collect();
        names.extend(["out".to_string(), "out/maps".to_string()]);
        names.sort();
        assert_eq!(listing(root.path()), names);
        assert_eq!(session.engine.exact_save(), before);
    }

    #[test]
    fn a_high_mesh_bakes_height_and_tilted_normals() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut engine = low_scene();
        // In the world the low plane is 2 units up and twice as large, the high plane 0.1
        // above it: 0.05 in low object units.
        set(&mut engine, "Low", "location", [0., 0., 2.]);
        set(&mut engine, "Low", "scale", [2., 2., 2.]);
        quad(&mut engine, "High", flat(4., 0.), false);
        set(&mut engine, "High", "location", [0., 0., 2.1]);
        // z = 0.05 y in low object space.
        quad(
            &mut engine,
            "Tilted",
            [
                [-2., -2., -0.1],
                [2., -2., -0.1],
                [2., 2., 0.1],
                [-2., 2., 0.1],
            ],
            false,
        );
        set(&mut engine, "Tilted", "location", [0., 0., 2.]);
        set(&mut engine, "Tilted", "scale", [2., 2., 2.]);
        let mut session = testing::Session::rooted(engine, root.path());

        let params = json!({
            "low": "Low", "high": "High", "directory": "exr", "resolution": 16,
            "maps": ["height", "normal"], "format": "exr32",
        });
        let result = session.run("bake.maps", params.clone()).unwrap();
        testing::assert_contract("bake.maps", &params, &result);
        let height = image::open(result["paths"][0].as_str().unwrap())
            .unwrap()
            .to_rgb32f();
        assert_eq!(height.dimensions(), (16, 16));
        assert!(result["paths"][0].as_str().unwrap().ends_with("height.exr"));
        for (x, y) in [(8, 8), (2, 13)] {
            let value = height.get_pixel(x, y).0[0];
            assert!((value - 0.05).abs() < 1e-4, "height {value}");
        }
        let normal = image::open(result["paths"][1].as_str().unwrap())
            .unwrap()
            .to_rgb32f();
        let [r, g, b] = normal.get_pixel(8, 8).0;
        assert!(
            (r - 0.5).abs() < 1e-4 && (g - 0.5).abs() < 1e-4 && (b - 1.).abs() < 1e-4,
            "{r} {g} {b}"
        );

        let params = json!({
            "low": "Low", "high": "High", "directory": "png", "resolution": 16,
            "maps": ["height"],
        });
        let result = session.run("bake.maps", params).unwrap();
        // 0.5 + 0.5 * 0.05 / max(cage_extrusion, max_ray_distance) = 0.75.
        let height = rgb8(result["paths"][0].as_str().unwrap());
        assert!(near(height.get_pixel(8, 8), [191, 191, 191]));

        let tilt = glam::Vec3::new(0., -0.05, 1.).normalize();
        for (directx, green) in [(false, 0.5 + 0.5 * tilt.y), (true, 0.5 - 0.5 * tilt.y)] {
            let params = json!({
                "low": "Low", "high": "Tilted", "directory": "tilted", "resolution": 16,
                "maps": ["normal"], "format": "png16", "directx": directx,
            });
            let result = session.run("bake.maps", params.clone()).unwrap();
            testing::assert_contract("bake.maps", &params, &result);
            let image = image::open(result["paths"][0].as_str().unwrap())
                .unwrap()
                .to_rgb16();
            let [r, g, b] = image
                .get_pixel(8, 8)
                .0
                .map(|value| f32::from(value) / 65535.);
            assert!((r - 0.5).abs() < 1e-3, "red {r}");
            assert!((g - green).abs() < 1e-3, "green {g}, expected {green}");
            assert!((b - (0.5 + 0.5 * tilt.z)).abs() < 1e-3, "blue {b}");
        }
    }

    #[test]
    fn material_ids_are_written_top_row_first() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut engine = low_scene();
        for name in ["Lower", "Upper"] {
            let material = engine.create(Kind::Material, name).unwrap();
            let object = scene::object(&engine, "Low").unwrap();
            engine.append_material(object, material).unwrap();
        }
        // Two quads: v below 0.5 on slot 0, v above 0.5 on slot 1.
        let object = scene::object(&engine, "Low").unwrap();
        let mut geometry = engine.mesh_geometry(object).unwrap();
        geometry.positions = vec![
            [-1., -1., 0.],
            [1., -1., 0.],
            [1., 0., 0.],
            [-1., 0., 0.],
            [1., 1., 0.],
            [-1., 1., 0.],
        ];
        geometry.edges.clear();
        geometry.face_offsets = vec![0, 4, 8];
        geometry.corner_verts = vec![0, 1, 2, 3, 3, 2, 4, 5];
        geometry.uvs = vec![
            [0., 0.],
            [1., 0.],
            [1., 0.5],
            [0., 0.5],
            [0., 0.5],
            [1., 0.5],
            [1., 1.],
            [0., 1.],
        ];
        geometry.material_indices = vec![0, 1];
        geometry.sharp_face.clear();
        geometry.sharp_edge.clear();
        engine.mesh_replace(object, &geometry).unwrap();
        let mut session = testing::Session::rooted(engine, root.path());
        let params = json!({
            "low": "Low", "directory": ".", "resolution": 8, "maps": ["material_id"],
            "margin_px": 0,
        });
        let result = session.run("bake.maps", params.clone()).unwrap();
        testing::assert_contract("bake.maps", &params, &result);
        let image = rgb8(result["paths"][0].as_str().unwrap());
        for x in [0, 4, 7] {
            assert_eq!(image.get_pixel(x, 0).0, [1, 0, 0]);
            assert_eq!(image.get_pixel(x, 2).0, [1, 0, 0]);
            assert_eq!(image.get_pixel(x, 5).0, [0, 0, 0]);
            assert_eq!(image.get_pixel(x, 7).0, [0, 0, 0]);
        }
    }

    #[test]
    fn pack_adds_packed_non_color_images_that_survive_a_save() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = testing::Session::rooted(low_scene(), root.path());
        assert_eq!(images(&session.engine), 0);
        let params = json!({
            "low": "Low", "directory": "maps", "resolution": 16, "maps": ["normal", "ao"],
            "pack": true,
        });
        let result = session.run("bake.maps", params.clone()).unwrap();
        testing::assert_contract("bake.maps", &params, &result);
        let reopened = NativeEngine::from_bytes(session.engine.exact_save()).unwrap();
        for engine in [&session.engine, &reopened] {
            assert_eq!(images(engine), 2);
            for (index, name) in ["normal.png", "ao.png"].into_iter().enumerate() {
                let path = result["paths"][index].as_str().unwrap();
                let image = engine.find(Kind::Image, name).unwrap();
                assert_eq!(
                    engine.get_json(image, "colorspace_settings.name").unwrap(),
                    json!("Non-Color")
                );
                assert_eq!(engine.image_filepath(image).unwrap(), path);
                let packed = engine.image_packed_bytes(image).unwrap().unwrap();
                assert_eq!(packed, std::fs::read(path).unwrap());
                assert_eq!(
                    image::load_from_memory(&packed)
                        .unwrap()
                        .to_rgb8()
                        .dimensions(),
                    (16, 16)
                );
            }
        }
        // A second pack adds new images instead of touching the first ones.
        session.run("bake.maps", params).unwrap();
        assert_eq!(images(&session.engine), 4);
        assert!(session.engine.find(Kind::Image, "normal.png.001").is_ok());
    }

    #[test]
    fn a_second_run_writes_the_same_bytes_over_existing_files() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut engine = low_scene();
        quad(
            &mut engine,
            "High",
            [
                [-2., -2., -0.02],
                [2., -2., 0.06],
                [2., 2., 0.02],
                [-2., 2., -0.06],
            ],
            false,
        );
        std::fs::create_dir(root.path().join("first")).unwrap();
        std::fs::write(root.path().join("first/normal.png"), b"stale").unwrap();
        std::fs::write(root.path().join("first/keep.txt"), b"mine").unwrap();
        let mut session = testing::Session::rooted(engine, root.path());
        let mut run = |directory: &str| -> Vec<Vec<u8>> {
            let params = json!({
                "low": "Low", "high": "High", "directory": directory, "resolution": 64,
                "maps": ["normal", "ao", "height", "thickness", "curvature"], "aa": 4,
            });
            let result = session.run("bake.maps", params).unwrap();
            result["paths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|path| std::fs::read(path.as_str().unwrap()).unwrap())
                .collect()
        };
        let first = run("first");
        assert!(first[0].starts_with(b"\x89PNG"));
        assert_eq!(run("first"), first);
        assert_eq!(run("second"), first);
        assert_eq!(
            listing(&root.path().join("first")),
            [
                "ao.png",
                "curvature.png",
                "height.png",
                "keep.txt",
                "normal.png",
                "thickness.png"
            ]
        );
        assert_eq!(
            std::fs::read(root.path().join("first/keep.txt")).unwrap(),
            b"mine"
        );
    }

    #[test]
    fn requests_are_validated_before_anything_is_baked() {
        let root = tempfile::tempdir().unwrap();
        let mut session = testing::Session::rooted(low_scene(), root.path());
        let before = session.engine.exact_save().to_vec();
        let settings = "Invalid bake.maps settings: ";
        let cases = [
            (json!({}), "Missing required string 'low'".to_string(), HINT),
            (json!([1]), "Missing required string 'low'".into(), HINT),
            (
                json!({"low": " ", "directory": "d"}),
                "Missing required string 'low'".into(),
                HINT,
            ),
            (
                json!({"low": "Low"}),
                "Missing required string 'directory'".into(),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "high": ""}),
                "'high' must not be empty".into(),
                "Omit 'high' to leave it unset.",
            ),
            (
                json!({"low": "Low", "directory": "d", "cage": 5}),
                "'cage' must be a string".into(),
                "Pass a mesh name for 'cage', or omit it.",
            ),
            (
                json!({"low": "Low", "directory": "d", "pack": "yes"}),
                "'pack' must be a boolean".into(),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "resolution": 1.5}),
                "Expected an integer for resolution".into(),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "margin_px": -1}),
                "Expected an integer for margin_px".into(),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "aa": "4"}),
                "Expected an integer for aa".into(),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "resolution": 0}),
                format!("{settings}resolution must be 1..4096"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "resolution": 4097}),
                format!("{settings}resolution must be 1..4096"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "aa": 3}),
                format!("{settings}aa must be 1, 2 or 4"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "ao_samples": 65}),
                format!("{settings}ao_samples must be 1..64"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "margin_px": 65}),
                format!("{settings}margin_px must be 0..64"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "maps": []}),
                format!("{settings}choose one or more distinct maps"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "maps": ["ao", "ao"]}),
                format!("{settings}choose one or more distinct maps"),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "ao_distance": 0}),
                format!(
                    "{settings}expected finite positive distances and non-negative cage_extrusion"
                ),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "cage_extrusion": -0.5}),
                format!(
                    "{settings}expected finite positive distances and non-negative cage_extrusion"
                ),
                HINT,
            ),
            (
                json!({"low": "Low", "directory": "d", "max_ray_distance": 0}),
                format!(
                    "{settings}expected finite positive distances and non-negative cage_extrusion"
                ),
                HINT,
            ),
        ];
        for (params, message, hint) in cases {
            let error = session.run("bake.maps", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(error.message, message, "{params}");
            assert_eq!(error.fix_hint.as_deref(), Some(hint), "{params}");
        }
        for (params, start) in [
            (
                json!({"low": "Low", "directory": "d", "maps": ["albedo"]}),
                "Invalid bake.maps settings: unknown variant `albedo`",
            ),
            (
                json!({"low": "Low", "directory": "d", "format": "jpg"}),
                "Invalid bake.maps settings: unknown variant `jpg`",
            ),
            (
                json!({"low": "Low", "directory": "d", "directx": "no"}),
                "Invalid bake.maps settings: invalid type: string \"no\"",
            ),
            (
                json!({"low": "Low", "directory": "d", "margin": 8}),
                "Invalid bake.maps settings: unknown field `margin`",
            ),
            (
                json!({"low": "Low", "directory": "d", "samples": 32, "ao_samples": 8}),
                "Invalid bake.maps settings: unknown field `samples`",
            ),
        ] {
            let error = session.run("bake.maps", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert!(error.message.starts_with(start), "{}", error.message);
            assert_eq!(error.fix_hint.as_deref(), Some(HINT));
        }
        assert!(listing(root.path()).is_empty());
        assert_eq!(session.engine.exact_save(), before);
    }

    #[test]
    fn scene_errors_leave_no_files_and_an_unchanged_document() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = low_scene();
        quad(&mut engine, "Bare", flat(1., 0.), false);
        quad(&mut engine, "High", flat(2., 0.05), false);
        quad(&mut engine, "Flat", flat(2., 0.05), false);
        set(&mut engine, "Flat", "scale", [1., 1., 0.]);
        // Every UV outside the unit square: the baker has nothing to rasterise.
        quad(&mut engine, "Outside", flat(1., 0.), true);
        let object = scene::object(&engine, "Outside").unwrap();
        let mut geometry = engine.mesh_geometry(object).unwrap();
        for uv in &mut geometry.uvs {
            uv[0] += 2.;
        }
        engine.mesh_replace(object, &geometry).unwrap();
        let mut session = testing::Session::rooted(engine, root.path());
        let before = session.engine.exact_save().to_vec();
        let cases = [
            (
                json!({"low": "Nope", "directory": "new/maps"}),
                ErrorCode::NotFound,
                "Low object 'Nope' not found",
            ),
            (
                json!({"low": "Camera", "directory": "new/maps"}),
                ErrorCode::InvalidState,
                "Low object 'Camera' is a CAMERA object, not a mesh",
            ),
            (
                json!({"low": "Bare", "directory": "new/maps"}),
                ErrorCode::BlenderError,
                "Reading low mesh 'Bare': the mesh has no UV map",
            ),
            (
                json!({"low": "Low", "high": "Nope", "directory": "new/maps"}),
                ErrorCode::NotFound,
                "High object 'Nope' not found",
            ),
            (
                json!({"low": "Low", "high": "High", "cage": "Cube", "directory": "new/maps"}),
                ErrorCode::ValidationError,
                "Cage object 'Cube' does not match low object 'Low': it has 12 triangles but the low mesh has 2",
            ),
            (
                json!({"low": "Low", "high": "Flat", "directory": "new/maps"}),
                ErrorCode::ValidationError,
                "high object 'Flat' has a singular transform relative to the low object; cannot transform its normals",
            ),
            (
                json!({"low": "Low", "cage": "High", "directory": "new/maps", "pack": true}),
                ErrorCode::BlenderError,
                "bake.maps failed: cage requires high and matching low topology",
            ),
            (
                json!({"low": "Outside", "directory": "new/maps", "pack": true}),
                ErrorCode::BlenderError,
                "bake.maps failed: no nondegenerate UV triangles in [0,1]",
            ),
        ];
        for (params, code, message) in cases {
            let error = session.run("bake.maps", params.clone()).unwrap_err();
            assert_eq!(error.code, code, "{params}");
            assert_eq!(error.message, message, "{params}");
            assert!(listing(root.path()).is_empty(), "{params}");
            assert_eq!(session.engine.exact_save(), before, "{params}");
        }
        let error = session
            .run("bake.maps", json!({"low": "Outside", "directory": "d"}))
            .unwrap_err();
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Check the requested settings and that a suitable GPU is available.")
        );
    }

    #[test]
    fn output_paths_are_confined_and_must_be_plain_files() {
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        std::fs::write(base.join("file"), b"x").unwrap();
        std::fs::create_dir_all(base.join("blocked/normal.png")).unwrap();
        let mut session = testing::Session::rooted(low_scene(), &base);
        let before = listing(&base);

        let error = session
            .run("bake.maps", json!({"low": "Low", "directory": "file"}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            format!("'{}' is not a directory", base.join("file").display())
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Pass an output directory path.")
        );

        let error = session
            .run("bake.maps", json!({"low": "Low", "directory": "blocked"}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            format!(
                "{} is not a regular file",
                base.join("blocked/normal.png").display()
            )
        );

        let error = session
            .run(
                "bake.maps",
                json!({"low": "Low", "directory": "../elsewhere"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("is outside the root"),
            "{}",
            error.message
        );

        #[cfg(unix)]
        {
            std::fs::create_dir(base.join("linked")).unwrap();
            std::fs::write(base.join("target.png"), b"x").unwrap();
            std::os::unix::fs::symlink(base.join("target.png"), base.join("linked/normal.png"))
                .unwrap();
            let error = session
                .run("bake.maps", json!({"low": "Low", "directory": "linked"}))
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError);
            assert_eq!(
                error.message,
                "Map destinations must not redirect individual files"
            );
            assert_eq!(
                error.fix_hint.as_deref(),
                Some("Use a directory of regular files.")
            );
            std::fs::remove_file(base.join("linked/normal.png")).unwrap();
            std::fs::hard_link(base.join("target.png"), base.join("linked/normal.png")).unwrap();
            let error = session
                .run("bake.maps", json!({"low": "Low", "directory": "linked"}))
                .unwrap_err();
            assert_eq!(error.message, "destination has multiple hard links");
            assert_eq!(std::fs::read(base.join("target.png")).unwrap(), b"x");
            // A link to nothing in a map's place would be written through.
            std::fs::remove_file(base.join("linked/normal.png")).unwrap();
            std::os::unix::fs::symlink(base.join("absent.png"), base.join("linked/normal.png"))
                .unwrap();
            let error = session
                .run("bake.maps", json!({"low": "Low", "directory": "linked"}))
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError);
            assert_eq!(
                error.message,
                "Map destinations must not redirect individual files"
            );
            assert!(!base.join("absent.png").exists());
            std::fs::remove_dir_all(base.join("linked")).unwrap();
            std::fs::remove_file(base.join("target.png")).unwrap();

            // An output directory that is a link out of the root is not followed.
            let elsewhere = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(elsewhere.path(), base.join("out")).unwrap();
            for directory in ["out", "out/maps"] {
                let error = session
                    .run("bake.maps", json!({"low": "Low", "directory": directory}))
                    .unwrap_err();
                assert_eq!(error.code, ErrorCode::ValidationError, "{directory}");
                assert!(
                    error.message.contains("is outside the root"),
                    "{}",
                    error.message
                );
            }
            assert!(listing(elsewhere.path()).is_empty());
            std::fs::remove_file(base.join("out")).unwrap();
        }
        // A file where a folder of the output directory would be.
        let error = session
            .run("bake.maps", json!({"low": "Low", "directory": "file/maps"}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            format!("'{}' is not a directory", base.join("file/maps").display())
        );
        assert_eq!(listing(&base), before);

        let host = DirectHost::rooted(&base);
        let twice = [base.join("maps/normal.png"), base.join("maps/NORMAL.PNG")];
        let error = validate_destinations(&host, &twice).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Two requested maps resolve to the same output file"
        );
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Choose distinct maps and formats.")
        );
        let settings =
            parse_settings(&json!({"maps": ["ao", "height"], "format": "exr32"})).unwrap();
        let paths = output_paths(&base.join("maps"), &settings);
        assert_eq!(
            paths,
            [base.join("maps/ao.exr"), base.join("maps/height.exr")]
        );
        assert_eq!(validate_destinations(&host, &paths).unwrap(), paths);
    }

    #[test]
    fn staged_files_replace_their_destinations_together_or_not_at_all() {
        let root = tempfile::tempdir().unwrap();
        let base = root.path();
        let host = DirectHost::rooted(base);
        let directory = base.join("a/b");
        let destinations = [directory.join("one.png"), directory.join("two.png")];

        // Dropped before publication: the files and the directories made for them go.
        let staging = Staging::new(&host, &directory).unwrap();
        std::fs::write(staging.file(&destinations[0]), b"1").unwrap();
        assert!(directory.is_dir());
        drop(staging);
        assert!(listing(base).is_empty());

        let staging = Staging::new(&host, &directory).unwrap();
        for (destination, bytes) in destinations.iter().zip([b"1", b"2"]) {
            std::fs::write(staging.file(destination), bytes).unwrap();
        }
        staging.publish(&destinations).unwrap();
        assert_eq!(listing(base), ["a", "a/b", "a/b/one.png", "a/b/two.png"]);

        // The second staged file is missing: the first destination gets its old bytes back.
        let staging = Staging::new(&host, &directory).unwrap();
        std::fs::write(staging.file(&destinations[0]), b"new").unwrap();
        let error = staging.publish(&destinations).unwrap_err();
        assert!(
            error.ends_with("the previous files are unchanged"),
            "{error}"
        );
        assert_eq!(std::fs::read(&destinations[0]).unwrap(), b"1");
        assert_eq!(std::fs::read(&destinations[1]).unwrap(), b"2");
        assert_eq!(listing(base), ["a", "a/b", "a/b/one.png", "a/b/two.png"]);

        // Something that is not a file sits where a map goes: nothing moves.
        let blocked = [directory.join("one.png"), directory.join("dir.png")];
        std::fs::create_dir(&blocked[1]).unwrap();
        let staging = Staging::new(&host, &directory).unwrap();
        for destination in &blocked {
            std::fs::write(staging.file(destination), b"new").unwrap();
        }
        let error = staging.publish(&blocked).unwrap_err();
        assert!(error.ends_with("nothing was changed"), "{error}");
        assert_eq!(std::fs::read(&destinations[0]).unwrap(), b"1");
        assert_eq!(
            listing(base),
            ["a", "a/b", "a/b/dir.png", "a/b/one.png", "a/b/two.png"]
        );

        std::fs::write(base.join("file"), b"x").unwrap();
        assert!(Staging::new(&host, &base.join("file/maps")).is_err());
        assert!(Staging::new(&host, &base.join("file")).is_err());
    }

    /// A host that lets a path through as it is spelled, as one without a root does, and
    /// runs `swap` after its first answer.
    #[cfg(unix)]
    struct Swapping<'a> {
        inner: DirectHost,
        asked: std::cell::Cell<usize>,
        swap: &'a dyn Fn(),
    }

    #[cfg(unix)]
    impl Host for Swapping<'_> {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            let answer = self.inner.resolve(path, write);
            if self.asked.replace(self.asked.get() + 1) == 0 {
                (self.swap)();
            }
            answer
        }
    }

    #[cfg(unix)]
    #[test]
    fn links_never_take_files_out_of_the_host_area() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let outside = std::fs::canonicalize(elsewhere.path()).unwrap();
        let host = DirectHost::rooted(&base);
        symlink(&outside, base.join("out")).unwrap();
        for directory in ["out", "out/sub/deeper"] {
            let error = Staging::new(&host, &base.join(directory)).err().unwrap();
            assert!(error.contains("is outside the root"), "{error}");
        }
        assert!(listing(&outside).is_empty());

        // A link that stays inside is followed.
        std::fs::create_dir(base.join("real")).unwrap();
        symlink(base.join("real"), base.join("alias")).unwrap();
        let staging = Staging::new(&host, &base.join("alias/maps")).unwrap();
        assert!(base.join("real/maps").is_dir());
        drop(staging);
        assert_eq!(listing(&base.join("real")), [] as [&str; 0]);

        // The directory is replaced by a link while the command runs.
        for (target, message) in [
            (outside.clone(), "is outside the root"),
            (base.join("real"), "changed while the command ran"),
        ] {
            let late = base.join("late");
            let swap = || symlink(&target, &late).unwrap();
            let swapping = Swapping {
                inner: DirectHost::rooted(&base),
                asked: std::cell::Cell::new(0),
                swap: &swap,
            };
            let error = Staging::new(&swapping, &late).err().unwrap();
            assert!(error.contains(message), "{error}");
            assert!(listing(&outside).is_empty());
            assert!(listing(&base.join("real")).is_empty());
            std::fs::remove_file(&late).unwrap();
        }

        // What a link in a file's place points at is the file that is written, and the
        // host has a say about it.
        std::fs::write(base.join("real/kept.png"), b"x").unwrap();
        symlink(base.join("real/kept.png"), base.join("link.png")).unwrap();
        symlink(base.join("real/new.png"), base.join("dangling.png")).unwrap();
        symlink(outside.join("stolen.png"), base.join("escape.png")).unwrap();
        symlink(base.join("real"), base.join("folder.png")).unwrap();
        let plain = DirectHost::default();
        assert_eq!(
            destination(&plain, &base.join("link.png")).unwrap(),
            base.join("real/kept.png")
        );
        assert_eq!(
            destination(&plain, &base.join("dangling.png")).unwrap(),
            base.join("real/new.png")
        );
        assert_eq!(
            destination(&host, &base.join("link.png")).unwrap(),
            base.join("real/kept.png")
        );
        let error = destination(&host, &base.join("escape.png")).unwrap_err();
        assert!(error.message.contains("is outside the root"), "{error:?}");
        for target in [&host, &plain] {
            let error = destination(target, &base.join("folder.png")).unwrap_err();
            assert_eq!(
                error.message,
                format!("{} is not a regular file", base.join("real").display())
            );
            for link in ["link.png", "dangling.png"] {
                let error = validate_destinations(target, &[base.join(link)]).unwrap_err();
                assert_eq!(
                    error.message,
                    "Map destinations must not redirect individual files"
                );
            }
        }
        // A file reached through a linked folder is the same file under either name.
        assert!(!redirected(
            &base.join("alias/kept.png"),
            &base.join("real/kept.png")
        ));
        assert!(redirected(
            &base.join("alias/kept.png"),
            &base.join("real/other.png")
        ));
        assert!(redirected(
            &base.join("alias/kept.png"),
            &base.join("kept.png")
        ));
    }

    #[test]
    fn a_failed_pack_leaves_no_image_behind() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = low_scene();
        let before = engine.exact_save().to_vec();
        let staged = [root.path().join("normal.png"), root.path().join("ao.png")];
        std::fs::write(&staged[0], b"not really a png").unwrap();
        let finals = [
            PathBuf::from("/maps/normal.png"),
            PathBuf::from("/maps/ao.png"),
        ];
        assert!(pack_images(&mut engine, &staged, &finals).is_err());
        assert_eq!(images(&engine), 0);
        assert_eq!(engine.exact_save(), before);

        std::fs::write(&staged[1], b"second").unwrap();
        pack_images(&mut engine, &staged, &finals).unwrap();
        assert_eq!(images(&engine), 2);
        let image = engine.find(Kind::Image, "ao.png").unwrap();
        assert_eq!(engine.image_filepath(image).unwrap(), "/maps/ao.png");
        assert_eq!(
            engine.image_packed_bytes(image).unwrap().unwrap(),
            b"second"
        );
    }

    /// A host that records the write notifications it gets and whether the file existed.
    struct Recording {
        inner: DirectHost,
        gpu: bool,
        slots: usize,
        events: Vec<(&'static str, PathBuf, bool)>,
        /// The file name whose announcement is refused.
        refuse: Option<&'static str>,
        /// The file name in whose place a directory appears once it was announced.
        obstruct: Option<&'static str>,
    }

    impl Host for Recording {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            self.inner.resolve(path, write)
        }
        fn before_write(&mut self, path: &Path) -> Result<(), CommandError> {
            let name = path.file_name().and_then(|name| name.to_str());
            if name.is_some() && name == self.refuse {
                return Err(state("the journal is full", "Free some space."));
            }
            self.events
                .push(("before", path.to_path_buf(), path.exists()));
            if name.is_some() && name == self.obstruct {
                std::fs::create_dir_all(path).unwrap();
            }
            Ok(())
        }
        fn after_write(&mut self, path: &Path) {
            self.events
                .push(("after", path.to_path_buf(), path.exists()));
        }
        fn gpu_enabled(&self) -> bool {
            self.gpu
        }
        fn gpu_slot(&mut self) -> Result<Box<dyn std::any::Any>, CommandError> {
            self.slots += 1;
            Ok(Box::new(()))
        }
    }

    #[test]
    fn the_host_gates_the_gpu_and_sees_every_destination() {
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        let mut engine = low_scene();
        let mut hooks = GpuHooks::default();
        let mut host = Recording {
            inner: DirectHost::rooted(&base),
            gpu: false,
            slots: 0,
            events: Vec::new(),
            refuse: None,
            obstruct: None,
        };
        let params = json!({
            "low": "Low", "directory": "maps", "resolution": 8, "maps": ["normal", "ao"],
        });
        let mut ctx = NativeContext {
            engine: &mut engine,
            host: &mut host,
            hooks: &mut hooks,
        };
        let error = dispatch(&mut ctx, "bake.maps", &params).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "bake.maps needs a GPU and this session runs without one"
        );
        assert!(host.events.is_empty() && host.slots == 0);
        assert!(listing(&base).is_empty());
        if !testing::gpu() {
            return;
        }
        host.gpu = true;
        let mut ctx = NativeContext {
            engine: &mut engine,
            host: &mut host,
            hooks: &mut hooks,
        };
        dispatch(&mut ctx, "bake.maps", &params).unwrap();
        assert_eq!(host.slots, 1);
        let normal = base.join("maps/normal.png");
        let ao = base.join("maps/ao.png");
        assert_eq!(
            host.events,
            [
                ("before", normal.clone(), false),
                ("before", ao.clone(), false),
                ("after", normal, true),
                ("after", ao, true),
            ]
        );
    }

    #[test]
    fn the_host_hears_the_end_of_every_write_it_was_told_about() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        let mut engine = low_scene();
        let before = engine.exact_save().to_vec();
        let mut hooks = GpuHooks::default();
        let params = json!({
            "low": "Low", "directory": "maps", "resolution": 8, "maps": ["normal", "ao"],
            "pack": true,
        });
        let normal = base.join("maps/normal.png");
        let ao = base.join("maps/ao.png");

        // The second announcement is refused: the first one still ends.
        let mut host = Recording {
            inner: DirectHost::rooted(&base),
            gpu: true,
            slots: 0,
            events: Vec::new(),
            refuse: Some("ao.png"),
            obstruct: None,
        };
        let mut ctx = NativeContext {
            engine: &mut engine,
            host: &mut host,
            hooks: &mut hooks,
        };
        let error = dispatch(&mut ctx, "bake.maps", &params).unwrap_err();
        assert_eq!(error.message, "the journal is full");
        assert_eq!(
            host.events,
            [
                ("before", normal.clone(), false),
                ("after", normal.clone(), false)
            ]
        );
        assert!(listing(&base).is_empty());

        // Publishing fails after both were announced: both end, nothing was written.
        let mut host = Recording {
            inner: DirectHost::rooted(&base),
            gpu: true,
            slots: 0,
            events: Vec::new(),
            refuse: None,
            obstruct: Some("ao.png"),
        };
        let mut ctx = NativeContext {
            engine: &mut engine,
            host: &mut host,
            hooks: &mut hooks,
        };
        let error = dispatch(&mut ctx, "bake.maps", &params).unwrap_err();
        assert_eq!(error.code, ErrorCode::BlenderError);
        assert!(
            error.message.ends_with("nothing was changed"),
            "{}",
            error.message
        );
        assert_eq!(
            host.events,
            [
                ("before", normal.clone(), false),
                ("before", ao.clone(), false),
                ("after", normal, false),
                ("after", ao, true),
            ]
        );
        assert_eq!(listing(&base), ["maps", "maps/ao.png"]);
        assert_eq!(images(&engine), 0);
        assert_eq!(engine.exact_save(), before);
    }
}
