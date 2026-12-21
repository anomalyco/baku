//! "asset.import": a glTF, OBJ, STL or FBX file as new editable objects.
use super::{
    NativeContext, elapsed_ms, failed, fbx, flag, gltf, invalid, library, obj, required_text,
    scene::{self, BuildOptions},
    stl,
};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

const EXTENSIONS: &str = ".glb, .gltf, .obj, .stl or .fbx";

/// Bytes one import may read: the asset and every resource it names.
const MAX_BYTES: u64 = 1 << 30;

/// A resource a file names beside itself: a file in the asset's directory or
/// below it, also after every link on the way is followed.
fn beside(dir: &Path, relative: &str) -> Result<PathBuf, String> {
    let outside = || format!("'{relative}' is outside the asset's directory");
    let parts = Path::new(relative).components();
    let named = parts
        .clone()
        .any(|part| matches!(part, Component::Normal(_)));
    let inside = parts
        .clone()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if !named || !inside {
        return Err(outside());
    }
    let root = std::fs::canonicalize(dir).map_err(|e| format!("'{}': {e}", dir.display()))?;
    let file =
        std::fs::canonicalize(root.join(relative)).map_err(|e| format!("'{relative}': {e}"))?;
    if !file.starts_with(&root) {
        return Err(outside());
    }
    Ok(file)
}

pub fn asset_import(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let started = Instant::now();
    let raw = required_text(
        params,
        "path",
        "Pass the asset's path, e.g. {\"path\": \"/assets/hero.glb\"}.",
    )?;
    let path = ctx.files.source(Path::new(raw))?;
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "glb" | "gltf" | "obj" | "stl" | "fbx" => {}
        "usd" | "usda" | "usdc" | "usdz" | "abc" => {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "{} import is not available: this build has no native reader for .{extension}",
                    if extension == "abc" { "Alembic" } else { "USD" }
                ),
            )
            .with_hint(format!("Convert the file to {EXTENSIONS} first.")));
        }
        _ => {
            return Err(invalid(
                format!(
                    "Cannot import '{}': the path must end in {EXTENSIONS}",
                    path.display()
                ),
                "For a .blend library use asset.load with datablocks.",
            ));
        }
    }
    let options = BuildOptions {
        merge_vertices: flag(params, "merge_vertices", false)?,
        merge_material_slots: flag(params, "import_merge_material_slots", true)?,
    };
    let pointcloud = flag(params, "import_point_as_pointcloud", false)?;
    let pack = flag(params, "import_pack_images", true)?;
    let bytes = ctx.files.read(&path)?;
    // Resources are found beside the file itself, not beside a link to it.
    let dir = std::fs::canonicalize(&path)
        .ok()
        .and_then(|file| file.parent().map(Path::to_owned))
        .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")).to_owned());
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Mesh".into());
    let files = &*ctx.files;
    // Every byte handed out is charged, so a resource named a thousand times
    // costs a thousand reads' worth.
    if bytes.len() as u64 > MAX_BYTES {
        return Err(invalid(
            format!(
                "'{}' is larger than {} MiB",
                path.display(),
                MAX_BYTES >> 20
            ),
            "Split the asset into smaller files.",
        ));
    }
    let spent = std::cell::Cell::new(bytes.len() as u64);
    let load = |relative: &str| -> Result<Vec<u8>, String> {
        let file = beside(&dir, relative)?;
        let file = files.source(&file).map_err(|e| e.message)?;
        let size = std::fs::metadata(&file).map_or(0, |m| m.len());
        if spent.get().saturating_add(size) > MAX_BYTES {
            return Err(format!(
                "'{relative}' takes the import past {} MiB of resources",
                MAX_BYTES >> 20
            ));
        }
        let data = files.read(&file).map_err(|e| e.message)?;
        spent.set(spent.get().saturating_add(data.len() as u64));
        if spent.get() > MAX_BYTES {
            return Err(format!(
                "'{relative}' takes the import past {} MiB of resources",
                MAX_BYTES >> 20
            ));
        }
        Ok(data)
    };
    let mut model = match extension.as_str() {
        "glb" | "gltf" => gltf::read(&bytes, &load),
        "obj" => obj::read(&bytes, &stem, &|relative| load(relative).ok()),
        "stl" => stl::read(&bytes, &stem),
        _ => fbx::read(&bytes),
    }
    .map_err(|e| {
        failed(format!("Cannot import '{}': {e}", path.display()))
            .with_hint("Nothing was added to the scene.")
    })?;
    if pointcloud {
        model
            .warnings
            .push("point clouds are imported as mesh vertices".into());
    }
    if !pack && !model.textures.is_empty() {
        model.warnings.push(
            "images were packed: the native importer keeps no external image references".into(),
        );
    }
    let built = scene::build(ctx.engine, &model, &options)?;
    let loaded: usize = built.datablocks.values().map(Vec::len).sum();
    let mut warnings = model.warnings;
    warnings.extend(built.warnings);
    let mut result = json!({
        "path": path.to_string_lossy(),
        "link": false,
        "override": false,
        "datablocks": built.datablocks,
        "loaded_count": loaded,
        "shadowed": [],
        "libraries": library::linked_libraries(ctx.engine),
        "elapsed_ms": elapsed_ms(started),
    });
    if !warnings.is_empty() {
        result["warnings"] = json!(warnings);
    }
    Ok(result)
}
