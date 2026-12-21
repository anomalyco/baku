//! GPU UV-space map baking: `bake.maps`.
//!
//! Geometry extraction lives in the sibling `bake_geometry` module; the bake itself and the
//! image encoders live in `ba_bake_gpu`. This module owns the command contract: parsing the
//! flattened settings, optional high/cage loading, host-confined output paths, and publishing
//! all map files as one pack.

use super::{Host, NativeContext, bake_geometry, invalid, scene, state};
use ba_bake_gpu::{Bake, Settings};
use ba_core::dom::NativeEngine;
use ba_protocol::{CommandError, ErrorCode};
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
    let mut values = serde_json::Map::new();
    for key in ["resolution", "aa", "ao_samples", "margin_px"] {
        if let Some(raw) = object.get(key) {
            // The command validator admits integral JSON floats.
            let n = raw
                .as_f64()
                .filter(|n| (0.0..=u32::MAX as f64).contains(n) && n.fract() == 0.)
                .ok_or_else(|| {
                    invalid(format!("Expected an integer for {key}"), settings_hint())
                })?;
            values.insert(key.into(), json!(n as u32));
        }
    }
    for key in [
        "maps",
        "format",
        "directx",
        "ao_distance",
        "cage_extrusion",
        "max_ray_distance",
    ] {
        if let Some(v) = object.get(key) {
            values.insert(key.into(), v.clone());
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

/// `path` with its existing part spelled as the filesystem stores it, so two spellings of one
/// file compare equal.
fn file_key(path: &Path) -> PathBuf {
    let mut missing = Vec::new();
    let mut at = path;
    loop {
        if let Ok(canonical) = std::fs::canonicalize(at) {
            return missing
                .iter()
                .rev()
                .fold(canonical, |key, part| key.join(part));
        }
        match (at.parent(), at.file_name()) {
            (Some(parent), Some(name)) => {
                missing.push(name.to_owned());
                at = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

#[cfg(unix)]
fn hard_links(path: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::symlink_metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map_or(0, |meta| meta.nlink())
}

#[cfg(not(unix))]
fn hard_links(_path: &Path) -> u64 {
    0
}

/// The file a command may create or replace at `path`: inside the host's write area, and
/// either absent or a regular file with a single name.
pub(super) fn destination(host: &dyn Host, path: &Path) -> Result<PathBuf, CommandError> {
    let hint = "In a script, pass root and keep outputs inside it. Module paths are read-only.";
    let dest = host.resolve(path, true)?;
    if dest.exists() && !dest.is_file() {
        return Err(invalid(
            format!("{} is not a regular file", dest.display()),
            hint,
        ));
    }
    if hard_links(&dest) > 1 {
        return Err(invalid("destination has multiple hard links", hint));
    }
    Ok(dest)
}

fn validate_destinations(
    host: &dyn Host,
    destinations: &[PathBuf],
) -> Result<Vec<PathBuf>, CommandError> {
    let mut seen = HashSet::new();
    let mut resolved = Vec::with_capacity(destinations.len());
    for requested in destinations {
        let resolved_path = destination(host, requested)?;
        let link = std::fs::symlink_metadata(&resolved_path)
            .is_ok_and(|meta| meta.file_type().is_symlink());
        if link || resolved_path != *requested {
            return Err(invalid(
                "Map destinations must not redirect individual files",
                "Use a directory of regular files.",
            ));
        }
        // Conservative case folding also catches absent aliases on case-insensitive filesystems.
        if !seen.insert(file_key(&resolved_path).to_string_lossy().to_lowercase()) {
            return Err(invalid(
                "Two requested maps resolve to the same output file",
                "Choose distinct maps and formats.",
            ));
        }
        resolved.push(resolved_path);
    }
    Ok(resolved)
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
    /// Create `directory` when it is missing, and a staging directory inside it.
    pub(super) fn new(directory: &Path) -> std::io::Result<Self> {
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
                Err(error) => return Err(error),
            }
        }
        if !directory.is_dir() {
            return Err(std::io::Error::other(format!(
                "{} is not a directory",
                directory.display()
            )));
        }
        staging.dir = Some(
            tempfile::Builder::new()
                .prefix(".ba-staging-")
                .tempdir_in(directory)?,
        );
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
/// out of the document again.
fn publish_maps(
    ctx: &mut NativeContext<'_>,
    directory: &Path,
    destinations: &[PathBuf],
    bake: &Bake,
    pack: bool,
) -> Result<(), CommandError> {
    // The host sees each destination before any directory is created for it.
    for destination in destinations {
        ctx.host.before_write(destination)?;
    }
    let staging = Staging::new(directory).map_err(|error| write_io_error(directory, error))?;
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
    for destination in destinations {
        ctx.host.after_write(destination);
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
    if directory.exists() && !directory.is_dir() {
        return Err(invalid(
            format!("'{}' is not a directory", directory.display()),
            "Pass an output directory path.",
        ));
    }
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
        ba_bake_gpu::bake(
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
            std::fs::remove_dir_all(base.join("linked")).unwrap();
            std::fs::remove_file(base.join("target.png")).unwrap();
        }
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
        let directory = base.join("a/b");
        let destinations = [directory.join("one.png"), directory.join("two.png")];

        // Dropped before publication: the files and the directories made for them go.
        let staging = Staging::new(&directory).unwrap();
        std::fs::write(staging.file(&destinations[0]), b"1").unwrap();
        assert!(directory.is_dir());
        drop(staging);
        assert!(listing(base).is_empty());

        let staging = Staging::new(&directory).unwrap();
        for (destination, bytes) in destinations.iter().zip([b"1", b"2"]) {
            std::fs::write(staging.file(destination), bytes).unwrap();
        }
        staging.publish(&destinations).unwrap();
        assert_eq!(listing(base), ["a", "a/b", "a/b/one.png", "a/b/two.png"]);

        // The second staged file is missing: the first destination gets its old bytes back.
        let staging = Staging::new(&directory).unwrap();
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
        let staging = Staging::new(&directory).unwrap();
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
        assert!(Staging::new(&base.join("file/maps")).is_err());
        assert!(Staging::new(&base.join("file")).is_err());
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
    }

    impl Host for Recording {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            self.inner.resolve(path, write)
        }
        fn before_write(&mut self, path: &Path) -> Result<(), CommandError> {
            self.events
                .push(("before", path.to_path_buf(), path.exists()));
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
}
