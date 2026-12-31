//! "asset.import": a glTF, OBJ, STL or FBX file as new editable objects.
use super::{
    NativeContext, elapsed_ms, failed, fbx, files::DirectFiles, flag, gltf, invalid, library,
    model::Model,
    obj, ply, required_text,
    scene::{self, BuildOptions},
    stl, usd,
};
use ba_core::dom::{Kind, NativeEngine};
use ba_core::engine_abi::{CommandError, ErrorCode};
use glam::{Mat4, Quat};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

const EXTENSIONS: &str = ".glb, .gltf, .obj, .stl, .ply, .fbx, .usd or .usda";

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

/// Reads a file whose extension is one of [`EXTENSIONS`].
fn read(ctx: &mut NativeContext<'_>, path: &Path, extension: &str) -> Result<Model, CommandError> {
    let bytes = ctx.files.read(path)?;
    // Resources are found beside the file itself, not beside a link to it.
    let dir = std::fs::canonicalize(path)
        .ok()
        .and_then(|file| file.parent().map(Path::to_owned))
        .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")).to_owned());
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Mesh".into());
    let fps = {
        let scene = ctx.engine.active_scene()?;
        let number = |key: &str, fallback: f64| {
            let stored = ctx.engine.get_json(scene, key).ok();
            stored.and_then(|v| v.as_f64()).unwrap_or(fallback)
        };
        (number("render.fps", 24.) / number("render.fps_base", 1.)) as f32
    };
    let files = &*ctx.files;
    let load = |relative: &str| -> Result<Vec<u8>, String> {
        let file = beside(&dir, relative)?;
        let file = files.source(&file).map_err(|e| e.message)?;
        files.read(&file).map_err(|e| e.message)
    };
    match extension {
        "glb" | "gltf" => gltf::read_at(&bytes, &load, fps),
        "obj" => obj::read(&bytes, &stem, &|relative| load(relative).ok()),
        "stl" => stl::read(&bytes, &stem),
        "ply" => ply::read(&bytes, &stem),
        "usd" | "usda" => usd::read(&bytes),
        _ => fbx::read_at_with(&bytes, f64::from(fps), &|relative| load(relative).ok()),
    }
    .map_err(|e| {
        failed(format!("Cannot import '{}': {e}", path.display()))
            .with_hint("Nothing was added to the scene.")
    })
}

/// Adds the meshes of a file to the document for a script, with their rigs, materials and
/// animations. A script lights and films its scene itself, so lights and cameras stay out.
/// Nothing for a kind of file that this importer does not read.
pub fn objects(
    engine: &mut NativeEngine,
    path: &Path,
) -> Result<Option<ba_ffi::HostImport>, CommandError> {
    let extension = path.extension().and_then(|ext| ext.to_str());
    let extension = extension.unwrap_or_default().to_ascii_lowercase();
    if !matches!(
        extension.as_str(),
        "glb" | "gltf" | "obj" | "stl" | "ply" | "fbx" | "usd" | "usda"
    ) {
        return Ok(None);
    }
    let mut files = DirectFiles;
    let mut ctx = NativeContext {
        engine,
        files: &mut files,
    };
    let mut model = read(&mut ctx, path, &extension)?;
    model.cameras.clear();
    model.lights.clear();
    let options = BuildOptions {
        merge_vertices: false,
        merge_material_slots: true,
    };
    let built = scene::build(ctx.engine, &model, &options)?;
    let mut handles = Vec::with_capacity(built.objects.len());
    for name in &built.objects {
        handles.push(ctx.engine.find(Kind::Object, name)?);
    }
    let others = handles.split_off(model.meshes.len());
    let mut joints = Vec::new();
    for ((skin, names), &rig) in model.skins.iter().zip(&built.bones).zip(&others) {
        let armature = ctx.engine.ptr(rig, "data")?;
        let mut rest = HashMap::new();
        for bone in ctx.engine.bones(armature.ok_or_else(|| failed("an armature has no data"))?)? {
            let value = ctx.engine.value(bone)?;
            let matrix = Mat4::from_cols_array(&value.floats::<16>("arm_mat"));
            rest.insert(value.string("name").to_owned(), Quat::from_mat4(&matrix).normalize());
        }
        let own = (skin.joints.iter().zip(names)).filter_map(|(joint, bone)| {
            let to_bone = rest.get(bone)?.inverse() * Quat::from_array(joint.axes?);
            Some((joint.name.clone(), bone.clone(), to_bone.normalize().to_array()))
        });
        joints.push((rig, own.collect()));
    }
    joints.retain(|(_, joints): &(_, Vec<_>)| !joints.is_empty());
    let names = model.meshes.into_iter().map(|mesh| mesh.name);
    Ok(Some(ba_ffi::HostImport {
        parts: names.zip(handles).collect(),
        others,
        joints,
    }))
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
        "glb" | "gltf" | "obj" | "stl" | "ply" | "fbx" | "usd" | "usda" => {}
        "usdc" | "usdz" | "abc" => {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "{} import is not available: this build has no native reader for .{extension}",
                    if extension == "abc" { "Alembic" } else { "Binary USD" }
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
    let mut model = read(ctx, &path, &extension)?;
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
