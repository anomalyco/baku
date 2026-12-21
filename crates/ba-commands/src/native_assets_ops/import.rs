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

/// A resource a file names beside itself: relative, and not above its directory.
fn beside(dir: &Path, relative: &str) -> Result<PathBuf, String> {
    let relative = Path::new(relative);
    let inside = relative
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if !inside {
        return Err(format!(
            "'{}' is outside the asset's directory",
            relative.display()
        ));
    }
    Ok(dir.join(relative))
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
    let dir = path.parent().unwrap_or(Path::new(".")).to_owned();
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Mesh".into());
    let files = &*ctx.files;
    let load = |relative: &str| -> Result<Vec<u8>, String> {
        let file = beside(&dir, relative)?;
        let file = files.source(&file).map_err(|e| e.message)?;
        files.read(&file).map_err(|e| e.message)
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
