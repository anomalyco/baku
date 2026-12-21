//! "asset.export" and "export.glb": the scene written for another tool.
//!
//! GLB and .gltf come from the evaluated frame through `ba_core::glb`; OBJ, STL
//! and FBX from the polygon model. USD and Alembic have no native writer and
//! are refused by name, as is anything else this writer would silently drop.
use super::{
    NativeContext, elapsed_ms, failed, fbx,
    files::{Output, Payload, stage_beside},
    flag, gltf, invalid, names, obj, required_text,
    scene::{self, Selection},
    stl, text,
};
use ba_core::dom::{Kind, NativeEngine};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

const EXTENSIONS: &str = ".glb, .gltf, .usd, .usda, .usdc, .usdz, .abc, .obj, .stl, .fbx";
const LIMITS: &[&str] = &[
    "triangles",
    "primitives",
    "materials",
    "textures",
    "max_texture_edge",
    "texture_bytes",
    "total_bytes",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Glb,
    Gltf,
    Usd,
    Abc,
    Obj,
    Stl,
    Fbx,
}

impl Format {
    /// The result's lower-case format name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Gltf => "gltf",
            Self::Usd => "usd",
            Self::Abc => "abc",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Fbx => "fbx",
        }
    }

    fn spec_name(self) -> &'static str {
        match self {
            Self::Glb => "GLB",
            Self::Gltf => "GLTF",
            Self::Usd => "USD",
            Self::Abc => "ALEMBIC",
            Self::Obj => "OBJ",
            Self::Stl => "STL",
            Self::Fbx => "FBX",
        }
    }

    fn what(self) -> &'static str {
        match self {
            Self::Glb => "binary glTF",
            Self::Gltf => "separate files (.gltf + .bin)",
            Self::Usd => "USD",
            Self::Abc => "Alembic",
            Self::Obj => "OBJ",
            Self::Stl => "STL",
            Self::Fbx => "FBX",
        }
    }

    fn extensions(self) -> &'static str {
        match self {
            Self::Glb => ".glb",
            Self::Gltf => ".gltf",
            Self::Usd => ".usd, .usda, .usdc or .usdz",
            Self::Abc => ".abc",
            Self::Obj => ".obj",
            Self::Stl => ".stl",
            Self::Fbx => ".fbx",
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "glb" => Some(Self::Glb),
            "gltf" => Some(Self::Gltf),
            "usd" | "usda" | "usdc" | "usdz" => Some(Self::Usd),
            "abc" => Some(Self::Abc),
            "obj" => Some(Self::Obj),
            "stl" => Some(Self::Stl),
            "fbx" => Some(Self::Fbx),
            _ => None,
        }
    }

    fn from_spec_name(name: &str) -> Option<Self> {
        [
            Self::Glb,
            Self::Gltf,
            Self::Usd,
            Self::Abc,
            Self::Obj,
            Self::Stl,
            Self::Fbx,
        ]
        .into_iter()
        .find(|format| format.spec_name().eq_ignore_ascii_case(name.trim()))
    }
}

/// The format the path's extension sets; an explicit format must be that one.
fn resolve_format(params: &Value, path: &Path) -> Result<Format, CommandError> {
    let from_path = Format::from_path(path);
    let Some(requested) = text(params, "format")? else {
        return from_path.ok_or_else(|| {
            invalid(
                format!(
                    "Cannot tell the export format from '{}': the path must end in one of {EXTENSIONS}",
                    path.display()
                ),
                "Use one of those extensions; the format follows from it.",
            )
        });
    };
    let requested = Format::from_spec_name(requested).ok_or_else(|| {
        invalid(
            format!("Unsupported asset format '{requested}'"),
            "Omit format: the path's extension sets it.",
        )
    })?;
    match from_path {
        Some(format) if format == requested => Ok(format),
        Some(format) => Err(invalid(
            format!(
                "path ends in .{}; use format: '{}' for {} or a {} path for {}",
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase(),
                format.spec_name(),
                format.what(),
                requested.extensions(),
                requested.what()
            ),
            "Omit format: the path's extension sets it.",
        )),
        None => Err(invalid(
            format!(
                "path '{}' does not end in {}, which format '{}' writes",
                path.display(),
                requested.extensions(),
                requested.spec_name()
            ),
            format!(
                "Use a {} path, or omit format and let the extension set it.",
                requested.extensions()
            ),
        )),
    }
}

/// A request the native writers cannot honour is refused, never approximated.
fn unsupported(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message).with_hint(hint)
}

struct Policy {
    max_texture_edge: Option<u64>,
    budget: Option<Map<String, Value>>,
}

fn policy(params: &Value, gltf: bool) -> Result<Policy, CommandError> {
    let max_texture_edge = match params.get("max_texture_edge") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .filter(|v| (1..=16384).contains(v))
                .ok_or_else(|| {
                    invalid(
                        "max_texture_edge must be an integer from 1 to 16384",
                        "Pass the longest texture side in pixels, e.g. 1024.",
                    )
                })?,
        ),
    };
    let budget = match params.get("budget") {
        None | Some(Value::Null) => None,
        Some(Value::Object(limits)) => {
            for (key, value) in limits {
                if !LIMITS.contains(&key.as_str()) {
                    return Err(invalid(
                        format!("Unknown budget limit '{key}'"),
                        format!("Limits: {}.", LIMITS.join(", ")),
                    ));
                }
                if value.as_u64().is_none_or(|v| v < 1) {
                    return Err(invalid(
                        format!("budget.{key} must be a positive integer"),
                        "Pass the most the export may have, e.g. {\"triangles\": 100000}.",
                    ));
                }
            }
            Some(limits.clone())
        }
        Some(_) => {
            return Err(invalid(
                "budget must be an object of limits",
                "e.g. {\"triangles\": 100000, \"texture_bytes\": 67108864}.",
            ));
        }
    };
    if !gltf && (max_texture_edge.is_some() || budget.is_some()) {
        return Err(invalid(
            "max_texture_edge and budget need a glTF export",
            "Export to a .glb or .gltf path, or omit them.",
        ));
    }
    Ok(Policy {
        max_texture_edge,
        budget,
    })
}

fn frame(params: &Value, key: &str) -> Result<Option<i64>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_i64().map(Some).ok_or_else(|| {
            invalid(
                format!("'{key}' must be an integer frame"),
                "Example: {\"frame_start\": 1, \"frame_end\": 48}.",
            )
        }),
    }
}

/// A BSG1 string resource: a count of one, a length, then UTF-8.
fn resource_name(bytes: Option<&[u8]>) -> Option<String> {
    let bytes = bytes?;
    let len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    String::from_utf8(bytes.get(8..8 + len)?.to_vec()).ok()
}

/// Write the evaluated frame as a GLB beside `destination`; returns the staged
/// file, `ba_core::glb`'s measurements and the names of the entities written.
fn stage_glb(
    engine: &NativeEngine,
    wanted: Option<&HashSet<String>>,
    destination: &Path,
) -> Result<(tempfile::TempPath, Value, Vec<String>), CommandError> {
    let error = |e: anyhow::Error| failed(format!("glTF export failed: {e:#}"));
    let snapshot = engine.snapshot();
    let mut written = Vec::new();
    let mut keep = HashSet::new();
    for entity in ba_core::scene::entities(&snapshot) {
        let name = (entity.name != ba_scene_graph::NULL)
            .then(|| resource_name(snapshot.bytes(entity.name)))
            .flatten()
            .unwrap_or_default();
        if wanted.is_some_and(|wanted| !wanted.contains(&name)) {
            continue;
        }
        keep.insert(entity.id);
        if !name.is_empty() && (entity.visibility != 0 || entity.flags & 1 != 0) {
            written.push(name);
        }
    }
    let mut scene = ba_core::scene::rebuild(&snapshot).map_err(error)?;
    if wanted.is_some() {
        scene.entities.retain(|id, _| keep.contains(id));
        scene
            .cameras
            .retain(|_, camera| keep.contains(&camera.entity));
        scene.lights.retain(|_, light| keep.contains(&light.entity));
    }
    let staged = stage_beside(destination)?;
    let report = ba_core::glb::export(&scene, &staged, true).map_err(error)?;
    Ok((staged, report, written))
}

fn violations(receipt: &Value, budget: &Map<String, Value>) -> Vec<Value> {
    budget
        .iter()
        .filter_map(|(limit, max)| {
            let (max, actual) = (max.as_u64()?, receipt[limit].as_u64()?);
            (actual > max).then(|| json!({"limit": limit, "max": max, "actual": actual}))
        })
        .collect()
}

pub fn asset_export(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    export(ctx, params, false)
}

pub fn export_glb(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    export(ctx, params, true)
}

fn export(ctx: &mut NativeContext<'_>, params: &Value, qa: bool) -> Result<Value, CommandError> {
    let started = Instant::now();
    let path_text = required_text(
        params,
        "path",
        "Pass the absolute file path, e.g. {\"path\": \"/tmp/hero.glb\"}.",
    )?;
    let given = ctx.files.source(Path::new(path_text))?;
    // Follow an existing chain of links, never create what a dangling one names.
    if !qa && given.is_symlink() && !given.exists() {
        return Err(failed(format!(
            "'{}' is a symbolic link to nothing; export to its target or remove it",
            given.display()
        )));
    }
    let path = ctx.files.destination(Path::new(path_text))?;
    if qa && Format::from_path(&path) != Some(Format::Glb) {
        return Err(invalid(
            "export.glb needs a .glb destination",
            "Pass path ending in .glb.",
        ));
    }
    let format = resolve_format(params, &path)?;
    let is_gltf = matches!(format, Format::Glb | Format::Gltf);
    let policy = policy(params, is_gltf)?;
    let selection = Selection {
        objects: names(params, "objects")?,
        selected_only: flag(params, "selected_only", false)?,
        apply_modifiers: flag(params, "apply_modifiers", true)?,
    };
    let animations = match params.get("export_animations") {
        None | Some(Value::Null) => None,
        Some(_) => Some(flag(params, "export_animations", true)?),
    };
    let range = (frame(params, "frame_start")?, frame(params, "frame_end")?);
    if let (Some(start), Some(end)) = range
        && start > end
    {
        return Err(invalid(
            format!("frame_start {start} is after frame_end {end}"),
            "Pass frame_start <= frame_end.",
        ));
    }
    let ranged = range.0.is_some() || range.1.is_some();
    if !selection.objects.is_empty() && selection.selected_only {
        return Err(invalid(
            "Pass either objects or selected_only, not both",
            "objects exports exactly the listed objects; selected_only exports the current selection.",
        ));
    }
    if ranged && animations == Some(false) {
        return Err(invalid(
            "frame_start/frame_end need export_animations",
            "Omit export_animations (a frame range turns it on) or drop the frame range for a static export.",
        ));
    }
    let animate = !qa && (animations == Some(true) || ranged);
    let compression = text(params, "gltf_compression")?.unwrap_or("none");
    if !matches!(compression, "none" | "meshopt" | "draco") {
        return Err(invalid(
            "Invalid gltf_compression",
            "Use none, meshopt or draco.",
        ));
    }
    if compression != "none" && !is_gltf {
        return Err(invalid(
            "gltf_compression needs a glTF file",
            "Export to .glb or .gltf, or omit gltf_compression.",
        ));
    }
    if animate && format == Format::Stl {
        return Err(invalid(
            "stl files hold no animation",
            "Omit export_animations and frame_start/frame_end, or export to glb/gltf, fbx, usd, abc or obj.",
        ));
    }
    let wanted = scene::wanted(ctx.engine, &selection)?;

    // Everything below this line is a limit of the native writers.
    if matches!(format, Format::Usd | Format::Abc) {
        return Err(unsupported(
            format!(
                "{} export is not available: this build has no native {} writer",
                format.what(),
                format.what()
            ),
            "Export to .glb, .gltf, .fbx, .obj or .stl instead.",
        ));
    }
    if animate {
        return Err(unsupported(
            format!(
                "The native {} writer exports the current frame only",
                format.name()
            ),
            "Omit export_animations and frame_start/frame_end to export the current frame.",
        ));
    }
    if compression != "none" {
        return Err(unsupported(
            format!("The native glTF writer has no {compression} encoder"),
            "Omit gltf_compression, or pass none.",
        ));
    }
    let mut warnings = Vec::new();
    if !qa && animations.is_none() && !ctx.engine.items(Kind::Action).is_empty() {
        warnings.push(
            "animation is not exported: the native writers write the current frame".to_owned(),
        );
    }

    let mut result = Map::new();
    let mut outputs = Vec::new();
    let bytes;
    let objects;
    if is_gltf {
        if !selection.apply_modifiers {
            let modified = ctx.engine.items(Kind::Object).into_iter().any(|object| {
                let named = ctx
                    .engine
                    .value(object)
                    .is_ok_and(|v| wanted.as_ref().is_none_or(|w| w.contains(v.id_name())));
                named && ctx.engine.modifiers(object).is_ok_and(|m| !m.is_empty())
            });
            if modified {
                return Err(unsupported(
                    "The native glTF writer exports evaluated geometry: it cannot leave modifiers unapplied",
                    "Omit apply_modifiers, or export to .fbx, .obj or .stl to keep the base meshes.",
                ));
            }
        }
        let (staged, report, written) = stage_glb(ctx.engine, wanted.as_ref(), &path)?;
        objects = written;
        if qa {
            if report["triangles"].as_u64() == Some(0) {
                return Err(failed("GLB export: no triangles in exported scene"));
            }
            let mut report = report;
            report["path"] = json!(path);
            if !warnings.is_empty() {
                report["warnings"] = json!(warnings);
            }
            ctx.files.publish(vec![Output {
                path,
                data: Payload::Staged(staged),
            }])?;
            return Ok(report);
        }
        let glb = std::fs::read(&staged)
            .map_err(|e| failed(format!("Could not read back the exported glTF: {e}")))?;
        let read_back = |e: String| failed(format!("Could not read back the exported glTF: {e}"));
        let container = gltf::container(&glb).map_err(read_back)?;
        let bin = container.bin.as_deref().unwrap_or_default();
        let (file_bytes, total) = if format == Format::Glb {
            outputs.push(Output {
                path: path.clone(),
                data: Payload::Staged(staged),
            });
            (glb.len() as u64, glb.len() as u64)
        } else {
            let bin_path = path.with_extension("bin");
            let bin_name = bin_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let bin_path = ctx.files.destination(&bin_path)?;
            let (gltf_text, bin) = gltf::split(&glb, &bin_name).map_err(read_back)?;
            let sizes = (gltf_text.len() as u64, bin.len() as u64);
            outputs.push(Output::bytes(path.clone(), gltf_text));
            if sizes.1 > 0 {
                outputs.push(Output::bytes(bin_path, bin));
            }
            (sizes.0, sizes.0 + sizes.1)
        };
        let receipt = gltf::measure(&container.json, bin, total).map_err(read_back)?;
        if let Some(edge) = policy.max_texture_edge
            && receipt["max_texture_edge"]
                .as_u64()
                .is_some_and(|actual| actual > edge)
        {
            return Err(unsupported(
                format!(
                    "max_texture_edge {edge}: the scene has a {} px texture and the native glTF writer does not resize textures",
                    receipt["max_texture_edge"]
                ),
                "Nothing was written. Resize the image, or omit max_texture_edge.",
            ));
        }
        if let Some(budget) = &policy.budget {
            let over = violations(&receipt, budget);
            if !over.is_empty() {
                let summary: Vec<String> = over
                    .iter()
                    .map(|v| {
                        format!(
                            "{} {} > {}",
                            v["limit"].as_str().unwrap_or(""),
                            v["actual"],
                            v["max"]
                        )
                    })
                    .collect();
                return Err(invalid(
                    format!("Export over budget: {}", summary.join("; ")),
                    "Nothing was written. Reduce what details.violations lists, or raise the limits.",
                )
                .with_details(json!({"violations": over, "gltf": receipt})));
            }
        }
        bytes = file_bytes;
        result.insert("gltf".into(), receipt);
    } else {
        let (model, written) = scene::collect(ctx.engine, &selection)?;
        if model.meshes.is_empty() {
            return Err(invalid(
                "Nothing to export: the selection has no mesh geometry",
                "Name mesh objects in 'objects', or omit it to export the whole scene.",
            ));
        }
        objects = written;
        match format {
            Format::Obj => {
                let mtl_path = path.with_extension("mtl");
                let mtl_name = mtl_path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let written = obj::write(&model, &mtl_name);
                bytes = written.obj.len() as u64;
                outputs.push(Output::bytes(path.clone(), written.obj));
                if let Some(mtl) = written.mtl {
                    outputs.push(Output::bytes(ctx.files.destination(&mtl_path)?, mtl));
                }
                if !model.textures.is_empty() {
                    warnings.push("textures are not written to OBJ material libraries".into());
                }
            }
            Format::Stl => {
                let data = stl::write(&model).map_err(failed)?;
                bytes = data.len() as u64;
                outputs.push(Output::bytes(path.clone(), data));
            }
            _ => {
                let staged = stage_beside(&path)?;
                bytes = fbx::write(&model, &staged)
                    .map_err(|e| failed(format!("FBX export failed: {e}")))?;
                outputs.push(Output {
                    path: path.clone(),
                    data: Payload::Staged(staged),
                });
                if !model.textures.is_empty() {
                    warnings.push("textures are not embedded in the FBX file".into());
                }
            }
        }
    }
    ctx.files.publish(outputs)?;
    result.insert("path".into(), json!(path_text));
    result.insert("format".into(), json!(format.name()));
    result.insert("bytes".into(), json!(bytes));
    result.insert("objects".into(), json!(objects));
    result.insert("apply_modifiers".into(), json!(selection.apply_modifiers));
    if !warnings.is_empty() {
        result.insert("warnings".into(), json!(warnings));
    }
    result.insert("elapsed_ms".into(), elapsed_ms(started));
    Ok(Value::Object(result))
}
