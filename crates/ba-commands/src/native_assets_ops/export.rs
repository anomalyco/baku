//! "asset.export" and "export.glb": the scene written for another tool.
//!
//! GLB and .gltf come from the evaluated frame through `ba_core::glb`, with
//! the document's material names and PBR images, then have their textures
//! resized and their geometry compressed as asked, and with the objects'
//! motion over a frame range as an animation; OBJ, STL and FBX come from the
//! polygon model, FBX with its images embedded. USD and Alembic have no native writer and are refused
//! by name, as is anything else this writer would silently drop.
use super::{
    NativeContext, animation, draco, elapsed_ms, failed, fbx,
    files::{Output, Payload, same_file, stage_beside},
    flag, gltf, invalid, meshopt,
    model::Model,
    names, obj, required_text,
    scene::{self, Selection},
    stl, text,
};
use ba_core::{
    dom::{Kind, NativeEngine, media::decode_image_pixels},
    glb::{MaterialNote, MaterialNotes},
};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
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

/// An image as a glTF file may embed it: PNG and JPEG as they are, anything
/// else decoded and written as PNG.
fn embeddable(bytes: &[u8]) -> Option<Arc<[u8]>> {
    match image::guess_format(bytes) {
        Ok(image::ImageFormat::Png | image::ImageFormat::Jpeg) => Some(bytes.into()),
        Ok(image::ImageFormat::Tiff) => super::image::tiff_to_png(bytes).ok().map(Into::into),
        _ => decode_image_pixels(bytes)
            .and_then(|pixels| pixels.encoded("PNG"))
            .ok()
            .map(Into::into),
    }
}

/// Each material's name and the images of its metallic-roughness, normal and
/// emission inputs, by its id in the evaluated frame.
fn material_notes(engine: &NativeEngine, warnings: &mut Vec<String>) -> MaterialNotes {
    let mut notes = MaterialNotes::new();
    for handle in engine.items(Kind::Material) {
        let Ok(Some(id)) = engine.material_frame_id(handle) else {
            continue;
        };
        let mut model = Model::default();
        let Ok(material) = scene::read_material(engine, handle, &mut model) else {
            continue;
        };
        let mut image = |index: Option<usize>, what: &str| {
            let texture = &model.textures[index?];
            let bytes = embeddable(&texture.bytes);
            if bytes.is_none() {
                warnings.push(format!(
                    "material '{}': the {what} image '{}' cannot be read and is not exported",
                    material.name, texture.name
                ));
            }
            bytes
        };
        notes.insert(
            id,
            MaterialNote {
                metallic_roughness: image(
                    material.metallic_roughness_texture,
                    "metallic-roughness",
                ),
                normal: image(material.normal_texture, "normal")
                    .map(|bytes| (bytes, material.normal_scale)),
                emissive: image(material.emissive_texture, "emission"),
                name: material.name.clone(),
            },
        );
    }
    notes
}

fn apply_linked_staging(scene: &mut ba_scene_graph::Scene) {
    use std::collections::HashMap;
    let mut link_bindings: HashMap<String, Vec<(usize, ba_scene_graph::Id)>> = HashMap::new();
    let mut uv_bindings: HashMap<String, ([u8; 32], Vec<[f32; 2]>)> = HashMap::new();
    let mut neutral_hash: Option<ba_scene_graph::H> = None;

    for blob in scene.assets.0.values() {
        if blob.starts_with(b"BALINK01") && blob.len() >= 40 {
            if let Ok(nh) = blob[8..40].try_into() {
                neutral_hash = Some(nh);
            }
            let mut pos = 40usize;
            while pos + 4 <= blob.len() {
                let nlen = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + nlen + 20 > blob.len() {
                    break;
                }
                if let Ok(nm) = std::str::from_utf8(&blob[pos..pos + nlen]) {
                    let sidx = u32::from_le_bytes(
                        blob[pos + nlen..pos + nlen + 4].try_into().unwrap(),
                    ) as usize;
                    let mid: ba_scene_graph::Id =
                        blob[pos + nlen + 4..pos + nlen + 20].try_into().unwrap();
                    link_bindings
                        .entry(nm.to_owned())
                        .or_default()
                        .push((sidx, mid));
                }
                pos += nlen + 20;
            }
        } else if blob.starts_with(b"BALUV001") && blob.len() >= 44 {
            let topo: [u8; 32] = blob[8..40].try_into().unwrap();
            let nlen = u32::from_le_bytes(blob[40..44].try_into().unwrap()) as usize;
            if 44 + nlen <= blob.len()
                && let Ok(nm) = std::str::from_utf8(&blob[44..44 + nlen])
            {
                let raw = &blob[44 + nlen..];
                if raw.len().is_multiple_of(8) {
                    let mut uvs = Vec::with_capacity(raw.len() / 8);
                    for chunk in raw.as_chunks::<8>().0 {
                        let u = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
                        let v = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
                        uvs.push([u, v]);
                    }
                    uv_bindings.insert(nm.to_owned(), (topo, uvs));
                }
            }
        }
    }

    if link_bindings.is_empty() && uv_bindings.is_empty() {
        return;
    }

    let entity_ids: Vec<ba_scene_graph::Id> = scene.entities.keys().copied().collect();
    for eid in entity_ids {
        let (ename, geom_id, cur_override) = {
            let ent = &scene.entities[&eid];
            if ent.geometry == [0; 16] || ent.name == ba_scene_graph::NULL {
                continue;
            }
            let Some(nb) = scene.resources.bytes(ent.name) else {
                continue;
            };
            let Some(nm) = scene::resource_name(Some(nb)) else {
                continue;
            };
            (nm, ent.geometry, ent.override_slots)
        };

        if let Some((topo, uvs)) = uv_bindings.get(&ename)
            && let Some(mesh) = scene.meshes.get(&geom_id)
            && mesh.uv.is_empty()
            && uvs.len() == mesh.indices.len() * 3
        {
            let idx_bytes: Vec<u8> = mesh
                .indices
                .iter()
                .flatten()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect();
            let actual = ba_scene_graph::wire::slab_hash(
                13,
                9,
                12,
                mesh.indices.len() as u64,
                &idx_bytes,
            );
            if &actual == topo {
                let mut cloned = mesh.clone();
                cloned.uv = uvs.clone();
                let mut new_gid = eid;
                new_gid[0] ^= 0xA5;
                new_gid[15] ^= 0x5A;
                scene.meshes.insert(new_gid, cloned);
                if let Some(ent) = scene.entities.get_mut(&eid) {
                    ent.geometry = new_gid;
                }
            }
        }

        let geom_id = scene.entities[&eid].geometry;
        if let Some(binds) = link_bindings.get(&ename)
            && let Some(mesh) = scene.meshes.get(&geom_id)
        {
            let max_slot = binds.iter().map(|(i, _)| *i).max().unwrap_or(0);
            let mut slots: Vec<ba_scene_graph::Id> = if cur_override != ba_scene_graph::NULL
                && let Some(bytes) = scene.resources.bytes(cur_override)
            {
                bytes.as_chunks::<16>().0.to_vec()
            } else {
                mesh.slots.clone()
            };
            if slots.len() <= max_slot {
                slots.resize(max_slot + 1, [0; 16]);
                let mut cloned = mesh.clone();
                cloned.slots.resize(max_slot + 1, [0; 16]);
                let mut new_gid = geom_id;
                new_gid[1] ^= 0x3C;
                scene.meshes.insert(new_gid, cloned);
                if let Some(ent) = scene.entities.get_mut(&eid) {
                    ent.geometry = new_gid;
                }
            }
            for &(sidx, mid) in binds {
                let cur = slots[sidx];
                let is_neutral = cur == [0; 16]
                    || scene.materials.get(&cur).is_some_and(|g| {
                        if let Some(nh) = neutral_hash
                            && let Ok(gh) = scene.resources.material(g)
                        {
                            gh == nh
                        } else {
                            g.links.is_empty() && g.nodes.len() <= 2
                        }
                    });
                if is_neutral {
                    slots[sidx] = mid;
                }
            }
            let flat: Vec<u8> = slots.into_iter().flatten().collect();
            if let Ok(ov_h) = scene.resources.raw(1, flat)
                && let Some(ent) = scene.entities.get_mut(&eid)
            {
                ent.override_slots = ov_h;
            }
        }
    }
}

/// Write the evaluated frame as a GLB beside `destination`; returns the staged
/// file, `ba_core::glb`'s measurements and the names of the entities written.
fn stage_glb(
    engine: &NativeEngine,
    wanted: Option<&HashSet<String>>,
    destination: &Path,
    warnings: &mut Vec<String>,
) -> Result<(tempfile::TempPath, Value, Vec<String>), CommandError> {
    let error = |e: anyhow::Error| failed(format!("glTF export failed: {e:#}"));
    let snapshot = engine.snapshot();
    let name_of = |name| {
        (name != ba_scene_graph::NULL)
            .then(|| scene::resource_name(snapshot.bytes(name)))
            .flatten()
            .unwrap_or_default()
    };
    let mut scene = ba_core::scene::rebuild(&snapshot).map_err(error)?;
    apply_linked_staging(&mut scene);
    if let Some(wanted) = wanted {
        scene
            .entities
            .retain(|_, entity| wanted.contains(&name_of(entity.name)));
        let kept = &scene.entities;
        scene
            .cameras
            .retain(|_, camera| kept.contains_key(&camera.entity));
        scene
            .lights
            .retain(|_, light| kept.contains_key(&light.entity));
    }
    // What the writer makes a node of: a triangle mesh, a camera or a light.
    let mut written = Vec::new();
    for entity in scene.entities.values() {
        let drawn = entity.geometry != [0; 16]
            && scene
                .meshes
                .get(&entity.geometry)
                .is_some_and(|mesh| !mesh.indices.is_empty());
        let optic = scene.cameras.values().any(|c| c.entity == entity.id)
            || scene.lights.values().any(|l| l.entity == entity.id);
        let name = name_of(entity.name);
        if (entity.visibility != 0 || entity.flags & 1 != 0) && (drawn || optic) && !name.is_empty()
        {
            written.push(name);
        }
    }
    for light in scene.lights.values() {
        if light.kind == 4
            && let Some(ent) = scene.entities.get(&light.entity)
            && (ent.visibility != 0 || ent.flags & 1 != 0)
        {
            let lname = name_of(ent.name);
            warnings.push(format!(
                "light '{lname}': AREA lights have no KHR_lights_punctual equivalent; exported transform node only"
            ));
        }
    }
    let staged = stage_beside(destination)?;
    let notes = material_notes(engine, warnings);
    let report = ba_core::glb::export_noted(&scene, &staged, true, notes).map_err(error)?;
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

/// Follow an existing chain of links, never create what a dangling one names.
fn dangling(ctx: &NativeContext<'_>, path: &Path) -> Result<(), CommandError> {
    let given = ctx.files.locate(path)?;
    if given.is_symlink() && !given.exists() {
        return Err(failed(format!(
            "'{}' is a symbolic link to nothing; export to its target or remove it",
            given.display()
        )));
    }
    Ok(())
}

/// Where a sidecar of `path` goes. It must be a file of its own.
fn sidecar(
    ctx: &NativeContext<'_>,
    path: &Path,
    extension: &str,
) -> Result<(std::path::PathBuf, String), CommandError> {
    let beside = path.with_extension(extension);
    let name = beside
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    dangling(ctx, &beside)?;
    let destination = ctx.files.destination(&beside)?;
    if same_file(&destination, path) {
        return Err(invalid(
            format!("'{}' is a link to the export's own file", beside.display()),
            "Remove the link, or export under another name.",
        ));
    }
    Ok((destination, name))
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
    if !qa {
        dangling(ctx, Path::new(path_text))?;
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
    let ranged = range.0.is_some() || range.1.is_some();
    // A bound left out is the scene's.
    let span = {
        let scene = ctx.engine.active_scene()?;
        let of = |key: &str, fallback: i64| {
            let stored = ctx.engine.get_json(scene, key).ok();
            stored.and_then(|v| v.as_i64()).unwrap_or(fallback)
        };
        let start = range.0.unwrap_or_else(|| of("frame_start", 1));
        let end = range.1.unwrap_or_else(|| of("frame_end", 250));
        (start, end)
    };
    if ranged && span.0 > span.1 {
        return Err(invalid(
            format!("frame_start {} is after frame_end {}", span.0, span.1),
            "Pass frame_start <= frame_end.",
        ));
    }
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
    if matches!(format, Format::Usd | Format::Abc) && !selection.apply_modifiers {
        return Err(invalid(
            format!(
                "The {} exporter always writes modifier results",
                format.name()
            ),
            "Omit apply_modifiers, or export to glb/gltf, fbx, obj or stl to keep modifiers unapplied.",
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
    if animate && !is_gltf && format != Format::Fbx {
        return Err(unsupported(
            format!(
                "The native {} writer exports the current frame only",
                format.name()
            ),
            "Omit export_animations and frame_start/frame_end to export the current frame, or export to .glb, .gltf or .fbx.",
        ));
    }
    if animate && span.0 > span.1 {
        return Err(invalid(
            format!("The scene's frame range {} to {} is empty", span.0, span.1),
            "Pass frame_start and frame_end.",
        ));
    }
    let mut warnings = Vec::new();
    // No native writer carries a skin: what an armature deforms is written as it stands.
    for name in scene::object_names(ctx.engine) {
        let chosen = wanted.as_ref().is_none_or(|wanted| wanted.contains(&name));
        let rigged = chosen
            && ctx.engine.find(Kind::Object, &name).is_ok_and(|object| {
                ctx.engine.modifiers(object).is_ok_and(|modifiers| {
                    modifiers.iter().any(|&modifier| {
                        ctx.engine
                            .modifier_kind(modifier)
                            .is_ok_and(|kind| kind == "ARMATURE")
                    })
                })
            });
        if rigged {
            warnings.push(format!(
                "'{name}': its skin is not exported; the mesh is written in its current pose"
            ));
        }
    }
    if !qa && animations.is_none() && !animate && !ctx.engine.items(Kind::Action).is_empty() {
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
            // The frame is evaluated: an object it changes cannot be left
            // unapplied, also when the change leaves nothing of it to write.
            let members = scene::object_names(ctx.engine);
            let evaluated = members.iter().find(|name| {
                let chosen = wanted.as_ref().is_none_or(|wanted| wanted.contains(*name));
                chosen
                    && ctx.engine.find(Kind::Object, name).is_ok_and(|object| {
                        let keyed = ctx.engine.value(object).is_ok_and(|v| {
                            v.follow("data")
                                .is_some_and(|data| data.ty() == "Mesh" && data.ptr("key") != 0)
                        });
                        keyed || ctx.engine.modifiers(object).is_ok_and(|m| !m.is_empty())
                    })
            });
            if let Some(name) = evaluated {
                return Err(unsupported(
                    format!(
                        "The native glTF writer exports evaluated geometry: it cannot leave the modifiers and shape keys of '{name}' unapplied"
                    ),
                    "Omit apply_modifiers, or export to .fbx, .obj or .stl to keep the base meshes.",
                ));
            }
        }
        // Confine external Image paths on exported materials through ctx.files, and materialize
        // EXR / external textures as temporary PNG bytes on a private checkpoint so ba_core::glb
        // embeds them and max_texture_edge resizes them without mutating the live document.
        let mut temp_tex_cp = None;
        let doc_path = ctx.engine.file_path();
        for mat_h in ctx.engine.items(Kind::Material) {
            let Some(tree_h) = ctx.engine.ptr(mat_h, "node_tree").ok().flatten() else {
                continue;
            };
            let Ok(nodes) = ctx.engine.nodes(tree_h) else {
                continue;
            };
            for node_h in nodes {
                let Some(img_h) = ctx.engine.ptr(node_h, "image").ok().flatten() else {
                    continue;
                };
                let packed = ctx.engine.image_packed_bytes(img_h).ok().flatten();
                let is_ephemeral = ctx.engine.image_is_ephemeral_packed(img_h);
                if let Some(bytes) = packed
                    && !is_ephemeral
                {
                    if bytes.starts_with(b"v/1\x01")
                        && let Ok(px) = ctx.engine.image_pixels(img_h)
                        && let Ok(png) = px.encoded("PNG")
                    {
                        if temp_tex_cp.is_none() {
                            temp_tex_cp = Some(ctx.engine.checkpoint());
                        }
                        let _ = ctx.engine.set_image_packed_bytes(img_h, &png);
                    }
                    continue;
                }
                if is_ephemeral
                    && let Ok(px) = ctx.engine.image_pixels(img_h)
                    && let Ok(png) = px.encoded("PNG")
                {
                    if temp_tex_cp.is_none() {
                        temp_tex_cp = Some(ctx.engine.checkpoint());
                    }
                    let _ = ctx.engine.set_image_packed_bytes(img_h, &png);
                    continue;
                }
                let raw_fp = ctx.engine.image_filepath(img_h).unwrap_or_default();
                if !raw_fp.is_empty() {
                    let lib_path = ctx
                        .engine
                        .value(img_h)
                        .ok()
                        .and_then(|v| v.follow("id.lib"))
                        .map(|lib| {
                            let fp = if lib.field("filepath").is_some()
                                && !lib.string("filepath").is_empty()
                            {
                                lib.string("filepath")
                            } else {
                                lib.string("name")
                            };
                            fp.to_owned()
                        });
                    let base_blend = if let Some(ref lfp) = lib_path {
                        let lexp = crate::expand_path(lfp, &doc_path).map_err(|e| {
                            failed(format!("glTF export library '{lfp}': {}", e.message))
                        })?;
                        let lres = ctx.files.source(Path::new(&lexp)).map_err(|e| {
                            failed(format!("glTF export library '{lfp}': {}", e.message))
                        })?;
                        lres.to_string_lossy().into_owned()
                    } else {
                        doc_path.clone()
                    };
                    let expanded = crate::expand_path(&raw_fp, &base_blend)
                        .map_err(|e| failed(format!("glTF export texture '{raw_fp}': {}", e.message)))?;
                    let resolved = ctx.files.source(Path::new(&expanded)).map_err(|e| {
                        failed(format!("glTF export texture '{raw_fp}': {}", e.message))
                    })?;
                    let bytes = ctx.files.read(&resolved).map_err(|e| {
                        failed(format!("glTF export texture '{raw_fp}': {}", e.message))
                    })?;
                    if let Some(embed) = embeddable(&bytes) {
                        if temp_tex_cp.is_none() {
                            temp_tex_cp = Some(ctx.engine.checkpoint());
                        }
                        let _ = ctx.engine.set_image_packed_bytes_for_export(img_h, &embed);
                    }
                }
            }
        }
        let stage_res = stage_glb(ctx.engine, wanted.as_ref(), &path, &mut warnings);
        if let Some(cp) = temp_tex_cp {
            let _ = ctx.engine.restore(&cp);
        }
        let (staged, report, written) = stage_res?;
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
        let mut glb = std::fs::read(&staged)
            .map_err(|e| failed(format!("Could not read back the exported glTF: {e}")))?;
        let read_back = |e: String| failed(format!("Could not read back the exported glTF: {e}"));
        let mut container = gltf::container(&glb).map_err(read_back)?;
        let mut bin = container.bin.take().unwrap_or_default();
        // Textures are resized before the geometry is compressed: a
        // compressed file's views cannot be moved.
        let mut rewritten = false;
        if animate {
            match animation::write(ctx.engine, &mut container.json, &mut bin, span)? {
                Some(notes) => {
                    warnings.extend(notes);
                    rewritten = true;
                }
                None => warnings.push(format!(
                    "no object moves between frames {} and {}: no animation was written",
                    span.0, span.1
                )),
            }
        }
        if let Some(edge) = policy.max_texture_edge {
            let resized =
                gltf::cap_textures(&mut container.json, &mut bin, edge as u32).map_err(|e| {
                    failed(format!("max_texture_edge: {e}"))
                        .with_hint("Nothing was written. Omit max_texture_edge for this file.")
                })?;
            rewritten |= resized > 0;
        }
        if compression != "none" && !bin.is_empty() {
            match compression {
                "draco" => draco::compress(&mut container.json, &mut bin, &json!({})),
                _ => meshopt::compress(&mut container.json, &mut bin),
            }
            .map_err(|e| failed(format!("glTF {compression} compression failed: {e}")))?;
            bin.resize(bin.len().next_multiple_of(4), 0);
            container.json["buffers"][0]["byteLength"] = json!(bin.len());
            rewritten = true;
        }
        if rewritten {
            glb = gltf::pack(&container.json, &bin).map_err(read_back)?;
        }
        let bin = bin.as_slice();
        let (file_bytes, total) = if format == Format::Glb {
            let len = glb.len() as u64;
            outputs.push(if rewritten {
                Output::bytes(path.clone(), glb)
            } else {
                Output {
                    path: path.clone(),
                    data: Payload::Staged(staged),
                }
            });
            (len, len)
        } else {
            let (bin_path, bin_name) = sidecar(ctx, &path, "bin")?;
            let (gltf_text, bin) = gltf::split(&glb, &bin_name).map_err(read_back)?;
            let sizes = (gltf_text.len() as u64, bin.len() as u64);
            outputs.push(Output::bytes(path.clone(), gltf_text));
            if sizes.1 > 0 {
                outputs.push(Output::bytes(bin_path, bin));
            }
            (sizes.0, sizes.0 + sizes.1)
        };
        let receipt = gltf::measure(&container.json, bin, total).map_err(read_back)?;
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
        let (mut model, mut written) = scene::collect(ctx.engine, &selection)?;
        let mesh_names = written.clone();
        if format == Format::Fbx {
            scene::collect_optics(ctx.engine, &selection, &mut model, &mut written)?;
        }
        if model.meshes.is_empty() && model.cameras.is_empty() && model.lights.is_empty() {
            return Err(invalid(
                "Nothing to export: the selection has no mesh geometry",
                "Name mesh objects in 'objects', or omit it to export the whole scene.",
            ));
        }
        objects = written;
        match format {
            Format::Obj => {
                let (mtl_path, mtl_name) = sidecar(ctx, &path, "mtl")?;
                let written = obj::write(&model, &mtl_name);
                if written.mtl.is_some() && !obj::representable(&mtl_name) {
                    warnings.push(format!(
                        "an OBJ line cannot name '{mtl_name}': readers will not find the material library"
                    ));
                }
                bytes = written.obj.len() as u64;
                outputs.push(Output::bytes(path.clone(), written.obj));
                if let Some(mtl) = written.mtl {
                    outputs.push(Output::bytes(mtl_path, mtl));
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
                if animate && !scene::collect_motions(ctx.engine, &mut model, &mesh_names, span)? {
                    warnings.push(format!(
                        "no object moves between frames {} and {}: no animation was written",
                        span.0, span.1
                    ));
                }
                let fps = {
                    let scene = ctx.engine.active_scene()?;
                    let number = |key: &str, fallback: f64| {
                        let stored = ctx.engine.get_json(scene, key).ok();
                        stored.and_then(|v| v.as_f64()).unwrap_or(fallback)
                    };
                    number("render.fps", 24.) / number("render.fps_base", 1.)
                };
                let staged = stage_beside(&path)?;
                bytes = fbx::write_at(&model, &staged, fps)
                    .map_err(|e| failed(format!("FBX export failed: {e}")))?;
                outputs.push(Output {
                    path: path.clone(),
                    data: Payload::Staged(staged),
                });
                if model
                    .materials
                    .iter()
                    .any(|material| material.metallic_roughness_texture.is_some())
                {
                    warnings.push(
                        "metallic-roughness textures are not written: an FBX Phong material has no slot for them"
                            .into(),
                    );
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
