//! Native port of Blender 5.3's io_mesh_uv_layout add-on: uv.export_layout.
//!
//! The add-on (scripts/addons_core/io_mesh_uv_layout, 565 lines of Python) exports the active
//! UV layout as PNG, SVG or EPS. This module reproduces it exactly: the same object, polygon and
//! colour selection over RNA, the same tile grouping and file naming, and byte-identical SVG and
//! EPS output. PNG is rasterised in Rust with the same coverage, blending and alpha semantics as
//! the add-on's GPU offscreen pass (see png.rs).
//!
//! Everything runs on the engine thread and holds no RNA handle after the export returns.

mod eps;
mod fmt;
mod png;
mod svg;

use super::scene::rna::R;
use super::scene::{Handles, Result};
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// Which UV tiles to write: only [0, 1], or the UDIM/UVTILE groups UVs fall in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tiles {
    None,
    Udim,
    Uv,
}

/// The output format, the operator's mode property.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Svg,
    Eps,
    Png,
}

impl Mode {
    fn extension(self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Eps => "eps",
            Self::Png => "png",
        }
    }
}

/// One polygon of the export: its UVs in loop order and the fill colour of its material.
pub struct Face {
    pub uvs: Vec<[f64; 2]>,
    pub color: [f64; 3],
}

/// The operator's keyword arguments, defaulted as its RNA declares them.
pub struct Params {
    pub filepath: String,
    pub export_all: bool,
    pub export_tiles: Tiles,
    pub modified: bool,
    pub mode: Mode,
    pub width: i32,
    pub height: i32,
    pub opacity: f64,
}

impl Params {
    /// The operator's arguments, as bpy.ops would apply them: defaults from the RNA, enums by
    /// identifier, ranges clamped.
    pub fn parse(args: &Value) -> Result<Self> {
        let unknown = args.as_object().map(|object| {
            object
                .keys()
                .filter(|key| {
                    !matches!(
                        key.as_str(),
                        "filepath"
                            | "export_all"
                            | "export_tiles"
                            | "modified"
                            | "mode"
                            | "size"
                            | "opacity"
                            | "check_existing"
                    )
                })
                .cloned()
                .collect::<Vec<_>>()
        });
        if let Some(unknown) = unknown.filter(|keys| !keys.is_empty()) {
            return Err(format!(
                "uv.export_layout() got an unexpected keyword argument '{}'",
                unknown[0]
            ));
        }
        let filepath = match args.get("filepath") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(_) => return Err("filepath: expected a string".into()),
        };
        let boolean = |key: &str, default: bool| -> Result<bool> {
            match args.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| format!("{key}: expected a boolean")),
            }
        };
        let export_all = boolean("export_all", false)?;
        let modified = boolean("modified", false)?;
        let _ = boolean("check_existing", true)?;
        let export_tiles = match args.get("export_tiles") {
            None | Some(Value::Null) => Tiles::None,
            Some(Value::String(text)) => match text.as_str() {
                "NONE" => Tiles::None,
                "UDIM" => Tiles::Udim,
                "UV" => Tiles::Uv,
                other => {
                    return Err(format!(
                        "export_tiles: '{}' is not one of NONE, UDIM, UV",
                        other
                    ));
                }
            },
            Some(_) => return Err("export_tiles: expected an enum identifier".into()),
        };
        let mode = match args.get("mode") {
            None | Some(Value::Null) => Mode::Png,
            Some(Value::String(text)) => Mode::parse(text)?,
            Some(_) => return Err("mode: expected an enum identifier".into()),
        };
        let (mut width, mut height) = (1024, 1024);
        if let Some(value) = args.get("size").filter(|value| !value.is_null()) {
            let list = value
                .as_array()
                .filter(|list| list.len() == 2)
                .ok_or("size: expected two integers")?;
            let mut numbers = [0i32; 2];
            for (slot, item) in numbers.iter_mut().zip(list) {
                let number = item
                    .as_i64()
                    .or_else(|| item.as_f64().map(|number| number as i64))
                    .ok_or("size: expected two integers")?;
                *slot = number.clamp(8, 32768) as i32;
            }
            width = numbers[0];
            height = numbers[1];
        }
        let opacity = match args.get("opacity") {
            None | Some(Value::Null) => 0.25,
            Some(value) => value
                .as_f64()
                .ok_or("opacity: expected a number")?
                .clamp(0.0, 1.0),
        };
        Ok(Self {
            filepath,
            export_all,
            export_tiles,
            modified,
            mode,
            width,
            height,
            opacity,
        })
    }
}

impl Mode {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "SVG" => Ok(Self::Svg),
            "EPS" => Ok(Self::Eps),
            "PNG" => Ok(Self::Png),
            other => Err(format!("mode: '{}' is not one of SVG, EPS, PNG", other)),
        }
    }
}

/// The names context_override pins, as the add-on's context sees them.
#[derive(Default)]
struct Overrides {
    active: Option<String>,
    selected: Option<Vec<String>>,
}

fn context_of(override_value: &Value) -> Result<Overrides> {
    let mut context = Overrides::default();
    let Some(fields) = override_value.as_object() else {
        return Ok(context);
    };
    let name_of = |key: &str, value: &Value| -> Result<String> {
        match value {
            Value::String(text) => Ok(text.clone()),
            Value::Object(object) => object
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("context_override.{key}: expected an object with a name")),
            Value::Null => Ok(String::new()),
            _ => Err(format!(
                "context_override.{key}: expected an object or name"
            )),
        }
    };
    if let Some(value) = fields.get("active_object").or_else(|| fields.get("object")) {
        let name = name_of("active_object", value)?;
        if !name.is_empty() {
            context.active = Some(name);
        }
    }
    if let Some(value) = fields.get("selected_objects") {
        let list = value
            .as_array()
            .ok_or("context_override.selected_objects: expected a list")?;
        let mut names = Vec::with_capacity(list.len());
        for item in list {
            names.push(name_of("selected_objects", item)?);
        }
        context.selected = Some(names);
    }
    Ok(context)
}

/// The objects the add-on exports: the selected meshes with a UV layer, plus the active one.
fn objects_to_export(scene: R, context: &Overrides) -> Result<Vec<(R, String)>> {
    let mut out: Vec<(R, String)> = Vec::new();
    let consider = |ob: R, out: &mut Vec<(R, String)>| -> Result<()> {
        if ob.string("type")? != "MESH" {
            return Ok(());
        }
        let mesh = ob.ptr("data")?;
        if mesh.ptr("uv_layers")?.len()? == 0 {
            return Ok(());
        }
        let name = ob.string("name")?;
        if !out.iter().any(|(_, seen)| *seen == name) {
            out.push((ob, name));
        }
        Ok(())
    };
    let objects = scene.ptr("objects")?;
    match &context.selected {
        Some(names) => {
            for name in names {
                if let Some(ob) = objects.named(name)? {
                    consider(ob, &mut out)?;
                }
            }
            if let Some(active) = &context.active
                && let Some(ob) = objects.named(active)?
            {
                consider(ob, &mut out)?;
            }
        }
        None => {
            // bpy's context.selected_objects and context.active_object read the view layer's
            // selection and active object (bpy synthesises both from ViewLayer.objects).
            let view_layer = R::context()?.ptr("view_layer")?;
            let objects = view_layer.ptr("objects")?;
            for ob in objects.items()? {
                if ob.call_bool("select_get")? {
                    consider(ob, &mut out)?;
                }
            }
            if let Ok(Some(active)) = objects.opt("active") {
                consider(active, &mut out)?;
            }
        }
    }
    Ok(out)
}

/// The active object of the context, context.active_object.
fn active_object(context: &Overrides) -> Result<Option<R>> {
    if let Some(name) = &context.active {
        let scene = R::context()?.ptr("scene")?;
        return scene.ptr("objects")?.named(name);
    }
    let view_layer = R::context()?.ptr("view_layer")?;
    view_layer.ptr("objects")?.opt("active")
}

/// uv.export_layout.poll(): the active object is a mesh that has a UV layer.
pub fn poll(override_value: &Value) -> Result<bool> {
    let context = context_of(override_value)?;
    let _handles = Handles::acquire()?;
    let Some(ob) = active_object(&context)? else {
        return Ok(false);
    };
    if ob.string("type")? != "MESH" {
        return Ok(false);
    }
    Ok(ob.ptr("data")?.ptr("uv_layers")?.len()? != 0)
}

/// Run the operator: read the context's meshes over RNA, group the UVs into tiles, and write one
/// file per tile in the requested format.
pub fn export(engine: &BlenderEngine, args: &Value, override_value: &Value) -> Result<Value> {
    let params = Params::parse(args)?;
    if params.filepath.is_empty() {
        return Err("uv.export_layout needs a filepath".into());
    }
    let context = context_of(override_value)?;
    let _handles = Handles::acquire()?;

    let edit_restore = match active_object(&context)? {
        Some(ob) if ob.string("mode")? == "EDIT" => {
            set_object_mode(engine, &ob, "OBJECT")?;
            Some(ob)
        }
        _ => None,
    };

    let exported = (|| -> Result<Vec<PathBuf>> {
        let faces = collect_faces(&context, params.export_all, params.modified)?;
        let different_colors = fmt::distinct_colors(&faces);
        let tiles = tiles_to_export(&faces, params.export_tiles);
        let path = Path::new(&params.filepath);
        let dirname = path.parent().unwrap_or_else(|| Path::new(""));
        let filename = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let stem = strip_tile_suffix(&filename, params.export_tiles, params.mode);
        let mut files = Vec::new();
        for tile in &tiles {
            let mut filepath = dirname.join(&stem).to_string_lossy().into_owned();
            match params.export_tiles {
                Tiles::Udim => filepath.push_str(&format!(".{:04}", 1001 + tile[0] + tile[1] * 10)),
                Tiles::Uv => filepath.push_str(&format!(".u{}_v{}", tile[0] + 1, tile[1] + 1)),
                Tiles::None => {}
            }
            let filepath = ensure_ext(&filepath, &format!(".{}", params.mode.extension()));
            let target = Path::new(&filepath);
            match params.mode {
                Mode::Svg => svg::write(
                    target,
                    *tile,
                    &faces,
                    params.width,
                    params.height,
                    params.opacity,
                )?,
                Mode::Eps => eps::write(
                    target,
                    *tile,
                    &faces,
                    &different_colors,
                    params.width,
                    params.height,
                    params.opacity,
                )?,
                Mode::Png => png::write(
                    target,
                    *tile,
                    &faces,
                    params.width,
                    params.height,
                    params.opacity,
                )?,
            }
            files.push(PathBuf::from(filepath));
        }
        Ok(files)
    })();

    let restore = match &edit_restore {
        Some(ob) => set_object_mode(engine, ob, "EDIT"),
        None => Ok(()),
    };
    let files = exported?;
    restore?;

    Ok(json!({
        "files": files
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect::<Vec<_>>(),
        "mode": match params.mode {
            Mode::Svg => "SVG",
            Mode::Eps => "EPS",
            Mode::Png => "PNG",
        },
    }))
}

/// bpy.ops.object.mode_set(mode=mode) on the active object.
fn set_object_mode(engine: &BlenderEngine, ob: &R, mode: &str) -> Result<()> {
    let _ = ob;
    let args = json!({ "mode": mode }).to_string();
    engine
        .op_call_json("OBJECT_OT_mode_set", &args, None)
        .map_err(|e| e.message)?;
    Ok(())
}

/// The add-on's mesh iteration: every exported object's mesh, evaluated when modified.
fn collect_faces(context: &Overrides, export_all: bool, modified: bool) -> Result<Vec<Face>> {
    let scene = R::context()?.ptr("scene")?;
    let objects = objects_to_export(scene, context)?;
    let mut faces = Vec::new();
    for (ob, _name) in objects {
        if modified {
            let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
            let evaluated = ob.call("evaluated_get", &[graph])?;
            let mesh = evaluated.call("to_mesh", &[])?;
            let result = faces_of_mesh(mesh, export_all, &mut faces);
            evaluated.invoke("to_mesh_clear")?;
            result?;
        } else {
            faces_of_mesh(ob.ptr("data")?, export_all, &mut faces)?;
        }
    }
    Ok(faces)
}

/// iter_polygon_data_to_draw: each selected (or every) polygon with its material's fill colour.
fn faces_of_mesh(mesh: R, export_all: bool, faces: &mut Vec<Face>) -> Result<()> {
    let uv_layers = mesh.ptr("uv_layers")?;
    let uv_layer = match uv_layers.opt("active")? {
        Some(layer) => layer,
        None => uv_layers.at(0)?,
    };
    let uvs = uv_layer.ptr("uv")?.floats("vector", 2)?;
    let materials = mesh.ptr("materials")?.items()?;
    let polygons = mesh.ptr("polygons")?.items()?;
    for polygon in polygons {
        if !export_all && !polygon.boolean("select")? {
            continue;
        }
        let start = polygon.int("loop_start")? as usize;
        let total = polygon.int("loop_total")? as usize;
        let mut corners = Vec::with_capacity(total);
        for loop_index in start..start + total {
            let offset = loop_index * 2;
            if offset + 1 >= uvs.len() {
                return Err("uv layer has fewer loops than the mesh polygons".into());
            }
            corners.push([f64::from(uvs[offset]), f64::from(uvs[offset + 1])]);
        }
        let index = polygon.int("material_index")?;
        let color = match usize::try_from(index).ok().and_then(|i| materials.get(i)) {
            Some(material) => match material.array("diffuse_color") {
                Ok(values) if values.len() >= 3 => [
                    f64::from(values[0]),
                    f64::from(values[1]),
                    f64::from(values[2]),
                ],
                _ => [0.8, 0.8, 0.8],
            },
            None => [0.8, 0.8, 0.8],
        };
        faces.push(Face {
            uvs: corners,
            color,
        });
    }
    Ok(())
}

/// tiles_to_export: the (u, v) tiles the UVs fall in, ignoring UVs exactly on a tile's upper or
/// right edge.
pub fn tiles_to_export(faces: &[Face], tiles: Tiles) -> Vec<[i32; 2]> {
    if tiles == Tiles::None {
        return vec![[0, 0]];
    }
    let mut found: Vec<[i32; 2]> = Vec::new();
    for face in faces {
        for uv in &face.uvs {
            let (u, v) = (uv[0], uv[1]);
            let mut x = u.floor();
            let mut y = v.floor();
            if x > 0.0 && u < x + 1e-6 {
                x -= 1.0;
            }
            if y > 0.0 && v < y + 1e-6 {
                y -= 1.0;
            }
            if x >= 0.0 && y >= 0.0 {
                let tile = [x as i32, y as i32];
                if !found.contains(&tile) {
                    found.push(tile);
                }
            }
        }
    }
    found.sort_by(|a, b| (a[0], a[1]).cmp(&(b[0], b[1])));
    found
}

/// The file name with the tile numbering and the format extension stripped, as the add-on's
/// regular expressions do.
fn strip_tile_suffix(filename: &str, tiles: Tiles, mode: Mode) -> String {
    let mut stem = filename;
    let extension = format!(".{}", mode.extension());
    if stem.len() >= extension.len()
        && stem[stem.len() - extension.len()..].eq_ignore_ascii_case(&extension)
    {
        stem = &stem[..stem.len() - extension.len()];
    }
    match tiles {
        Tiles::None => {}
        Tiles::Udim => {
            if stem.len() >= 5 {
                let (head, tail) = stem.split_at(stem.len() - 5);
                let digits = tail.as_bytes();
                if digits[0] == b'.' && digits[1..].iter().all(u8::is_ascii_digit) {
                    stem = head;
                }
            }
        }
        Tiles::Uv => {
            if let Some(index) = stem.rfind(".u") {
                let tail = &stem[index + 2..];
                let valid = match tail.split_once("_v") {
                    Some((u, v)) => {
                        !u.is_empty()
                            && !v.is_empty()
                            && u.bytes().all(|b| b.is_ascii_digit())
                            && v.bytes().all(|b| b.is_ascii_digit())
                    }
                    None => false,
                };
                if valid {
                    stem = &stem[..index];
                }
            }
        }
    }
    stem.to_string()
}

/// bpy.path.ensure_ext: append the extension unless the path already ends with it.
fn ensure_ext(path: &str, extension: &str) -> String {
    if path.to_lowercase().ends_with(&extension.to_lowercase()) {
        path.to_string()
    } else {
        format!("{path}{extension}")
    }
}
