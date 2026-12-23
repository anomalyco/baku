//! Image buffer transfer and isolated Cycles bake helpers for `NativeEngine`.
//!
//! `NativeEngine` stores packed image pixels directly inside its SDNA document
//! stream, so ordinary scene saves already carry every authored image without
//! separate unsaved in-memory pixel buffers. When an isolated worker executes a
//! bake, target image buffers can still be staged via `images.json` + raw
//! `ImagePixels` files and restored atomically into the owning engine.
use crate::native_physics_bake_ops::{self, Host, NativeContext};
use crate::native_script_ops::fs::{FileTracking, Jail};
#[cfg(feature = "script")]
use crate::native_script_ops::HostIoCall;
use ba_core::dom::eval::EvaluatedMesh;
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    media::ImagePixels,
};
use ba_blend::mesh::Mesh as BlendMesh;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) type Targets = BTreeMap<String, BTreeSet<String>>;

fn invalid(e: impl std::fmt::Display) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, format!("Render bake: {e}"))
}

fn write_index(dir: &Path, entries: &[(String, u32, u32, bool)]) -> Result<(), CommandError> {
    fs::create_dir_all(dir).map_err(invalid)?;
    let bytes = serde_json::to_vec(entries).map_err(invalid)?;
    fs::write(dir.join("images.json"), bytes).map_err(invalid)
}

fn capture_matching(
    engine: &NativeEngine,
    dir: &Path,
    mut keep: impl FnMut(&str) -> bool,
) -> Result<(), CommandError> {
    fs::create_dir_all(dir).map_err(invalid)?;
    let mut index = Vec::new();
    for handle in engine.items(Kind::Image) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        let name = value.id_name().to_owned();
        if !keep(&name) {
            continue;
        }
        let pixels = engine.image_pixels(handle).map_err(invalid)?;
        let slot = index.len();
        let raw: &[u8] = bytemuck::cast_slice(&pixels.rgba);
        fs::write(dir.join(format!("{slot}.bin")), raw).map_err(invalid)?;
        index.push((name, pixels.width, pixels.height, true));
    }
    write_index(dir, &index)
}

fn restore_buffers(
    engine: &mut NativeEngine,
    dir: &Path,
    expected: Option<&Targets>,
) -> Result<(), CommandError> {
    let index_path = dir.join("images.json");
    if !index_path.exists() {
        if let Some(expected) = expected
            && !expected.is_empty()
        {
            return Err(invalid(format!(
                "Incomplete bake transfer; expected image/object pairs {expected:?}"
            )));
        }
        return Ok(());
    }
    let index: Vec<(String, u32, u32, bool)> =
        serde_json::from_slice(&fs::read(&index_path).map_err(invalid)?).map_err(invalid)?;
    if let Some(expected) = expected
        && !expected.keys().eq(index.iter().map(|v| &v.0))
    {
        return Err(invalid(format!(
            "Incomplete bake transfer; expected image/object pairs {expected:?}"
        )));
    }
    if index.is_empty() {
        return Ok(());
    }
    let mut staged = Vec::with_capacity(index.len());
    for (slot, (name, w, h, _float)) in index.into_iter().enumerate() {
        let handle = engine
            .find(Kind::Image, &name)
            .map_err(|e| invalid(format!("missing target image '{name}': {e}")))?;
        let raw = fs::read(dir.join(format!("{slot}.bin"))).map_err(invalid)?;
        let expected_floats = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("bake image dimensions overflow"))?;
        let expected_bytes = expected_floats
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("bake image byte size overflow"))?;
        if raw.len() != expected_bytes {
            return Err(invalid(format!(
                "bake image '{name}' byte count {} does not match {expected_bytes}",
                raw.len()
            )));
        }
        let rgba: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let pixels = ImagePixels::new(w, h, rgba).map_err(invalid)?;
        staged.push((handle, pixels));
    }
    let checkpoint = engine.checkpoint();
    for (handle, pixels) in staged {
        if let Err(err) = engine.set_image_pixels(handle, &pixels) {
            let _ = engine.restore(&checkpoint);
            return Err(invalid(err));
        }
    }
    Ok(())
}

/// Restore staged image buffers into `engine`.
pub fn restore(engine: &mut NativeEngine, dir: &Path) -> Result<(), CommandError> {
    restore_buffers(engine, dir, None)
}

pub(crate) fn restore_baked(
    engine: &mut NativeEngine,
    dir: &Path,
    expected: &Targets,
) -> Result<(), CommandError> {
    restore_buffers(engine, dir, Some(expected))
}

/// `NativeEngine` persists packed image bytes directly inside `exact_save()`,
/// so no dirty out-of-band buffers need to be captured for ordinary renders.
pub fn capture_scoped(engine: &NativeEngine, dir: &Path) -> Result<(), CommandError> {
    check_dirty_images(engine)?;
    write_index(dir, &[])
}

pub fn capture_bake_inputs(
    engine: &NativeEngine,
    dir: &Path,
    targets: &Value,
) -> Result<(), CommandError> {
    check_dirty_images(engine)?;
    capture_matching(engine, dir, |name| targets.get(name).is_some())
}

pub fn restore_worker(engine: &mut NativeEngine, dir: &Path) -> Result<(), CommandError> {
    restore_buffers(engine, dir, None)
}

/// `NativeEngine` commits image edits straight into its document stream, so
/// there are never unsaved out-of-band pixel buffers.
pub(crate) fn dirty_pixels() -> Result<bool, CommandError> {
    Ok(false)
}

pub fn restore_scoped(engine: &mut NativeEngine, dir: &Path) -> Result<(), CommandError> {
    restore(engine, dir)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Bake,
    BakeImage,
}

impl Op {
    fn parse(op: &str) -> Result<Self, CommandError> {
        match op {
            "object.bake" => Ok(Self::Bake),
            "object.bake_image" => Ok(Self::BakeImage),
            _ => Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("Unknown bake operation '{op}'"),
            )),
        }
    }
}

fn scene_setting(engine: &NativeEngine, key: &str) -> Option<Value> {
    let raw = engine
        .rna_get_json(&format!("scene.render.bake.{key}"))
        .ok()?;
    serde_json::from_str(&raw).ok()
}

fn scene_bool(engine: &NativeEngine, key: &str, default: bool) -> bool {
    scene_setting(engine, key)
        .and_then(|value| value.as_bool())
        .unwrap_or(default)
}

/// Whether the bake writes to the active colour attribute of each object: the operator's
/// `target`, else the scene's.
fn bakes_attributes(engine: &NativeEngine, op: Op, args: &Value) -> bool {
    op == Op::Bake
        && args
            .get("target")
            .cloned()
            .or_else(|| scene_setting(engine, "target"))
            .is_some_and(|target| target == "VERTEX_COLORS")
}

fn check_settings(engine: &NativeEngine, op: Op, args: &Value) -> Result<bool, CommandError> {
    if op == Op::Bake {
        for (key, want) in [("target", "IMAGE_TEXTURES"), ("save_mode", "INTERNAL")] {
            let (got, source, explicit) = if let Some(value) = args.get(key) {
                (
                    value
                        .as_str()
                        .ok_or_else(|| invalid(format!("{key} must be a string")))?
                        .to_owned(),
                    key.to_owned(),
                    true,
                )
            } else {
                let value = scene_setting(engine, key)
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_else(|| want.to_owned());
                (value, format!("scene.render.bake.{key}"), false)
            };
            if got != want {
                // New external saves can be written when an explicit filepath is supplied.
                if key == "save_mode" && got == "EXTERNAL" && (explicit || args["filepath"].is_string()) {
                    continue;
                }
                return Err(
                    invalid(format!("{key} {got} cannot return an in-memory image")).with_hint(
                        format!(
                            "Set scene.render.bake.{key} to {want} or pass {key}: \"{want}\"."
                        ),
                    )
                    .with_details(json!({(key): got.clone(), "set_by": source})),
                );
            }
        }
    }
    let selected = match args.get("use_selected_to_active") {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| invalid("use_selected_to_active must be boolean"))?,
        None => scene_bool(engine, "use_selected_to_active", false),
    };
    Ok(selected)
}

fn check_dirty_images(engine: &NativeEngine) -> Result<(), CommandError> {
    for handle in engine.items(Kind::Image) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        if engine.image_is_dirty(handle) && value.int("source") == 6 {
            let name = value.id_name().to_owned();
            return Err(invalid(format!(
                "image '{name}' is dirty and tiled; a UDIM's tiles cannot cross an isolated bake"
            ))
            .with_hint(
                "Save or pack the UDIM first, or run the bake in the session that owns its pixels.",
            )
            .with_details(json!({"image": name})));
        }
    }
    Ok(())
}

fn object_name(engine: &NativeEngine, handle: Handle) -> Result<String, CommandError> {
    Ok(engine
        .value(handle)
        .map_err(|error| invalid(error.to_string()))?
        .id_name()
        .to_owned())
}

fn find_object(engine: &NativeEngine, name: &str) -> Result<Handle, CommandError> {
    engine
        .find(Kind::Object, name)
        .map_err(|_| invalid(format!("object not in view layer: {name}")))
}

fn baked_objects(
    engine: &NativeEngine,
    selected_to_active: bool,
    overrides: &Value,
) -> Result<Vec<(String, Handle)>, CommandError> {
    let named = |value: &Value| -> Result<Handle, CommandError> {
        let name = value
            .as_str()
            .ok_or_else(|| invalid("expected object name"))?;
        find_object(engine, name)
    };
    let forced = overrides
        .get("active_object")
        .or_else(|| overrides.get("object"))
        .map(named)
        .transpose()?;
    if selected_to_active {
        return Ok(forced
            .or_else(|| engine.active_object())
            .map(|handle| {
                object_name(engine, handle).map(|name| vec![(name, handle)])
            })
            .transpose()?
            .unwrap_or_default());
    }
    let mut handles: Vec<Handle> = if let Some(selected) = overrides.get("selected_objects") {
        selected
            .as_array()
            .ok_or_else(|| invalid("selected_objects must be an array"))?
            .iter()
            .map(named)
            .collect::<Result<_, _>>()?
    } else {
        engine
            .selected_objects()
            .map_err(|error| invalid(error.to_string()))?
    };
    if let Some(forced) = forced
        && !handles.contains(&forced)
    {
        handles.push(forced);
    }
    handles
        .into_iter()
        .map(|handle| Ok((object_name(engine, handle)?, handle)))
        .collect()
}

fn active_texture(
    engine: &NativeEngine,
    tree: Handle,
    depth: u32,
) -> Result<Option<Handle>, CommandError> {
    if depth > 64 {
        return Err(invalid("cyclic or excessively nested shader groups"));
    }
    let active = engine
        .node_tree_active_get(tree)
        .map_err(|error| invalid(error.to_string()))?;
    let nodes = engine
        .nodes(tree)
        .map_err(|error| invalid(error.to_string()))?;
    let mut first = None;
    let mut flagged = None;
    let mut active_group = None;
    let mut groups = Vec::new();
    for node in nodes {
        let value = engine.value(node).map_err(|error| invalid(error.to_string()))?;
        let kind = value.string("idname").to_owned();
        let flag = value.int("flag");
        let show_texture = flag & (1 << 5) != 0;
        if show_texture {
            if Some(node) == active {
                return Ok(Some(node));
            }
            flagged = Some(node);
        } else if kind == "ShaderNodeGroup" {
            if let Some(group) = engine
                .ptr(node, "node_tree")
                .map_err(|error| invalid(error.to_string()))?
            {
                if Some(node) == active {
                    active_group = Some(group);
                } else {
                    groups.push(group);
                }
            }
        } else if kind.starts_with("ShaderNodeTex") && kind != "ShaderNodeTexCoord" {
            first.get_or_insert(node);
        }
    }
    if let Some(group) = active_group
        && let Some(node) = active_texture(engine, group, depth + 1)?
    {
        return Ok(Some(node));
    }
    if flagged.is_some() {
        return Ok(flagged);
    }
    for group in groups {
        if let Some(node) = active_texture(engine, group, depth + 1)? {
            let show = engine
                .value(node)
                .map_err(|error| invalid(error.to_string()))?
                .int("flag")
                & (1 << 5)
                != 0;
            if first.is_none() || show {
                return Ok(Some(node));
            }
        }
    }
    Ok(first)
}

fn authored_corners_plain(authored: &BlendMesh, evaluated: &EvaluatedMesh) -> Option<Vec<[usize; 3]>> {
    if authored.positions.len() != evaluated.positions.len() {
        return None;
    }
    let mut corners = Vec::with_capacity(evaluated.triangles.len());
    let mut triangles = evaluated.triangles.iter();
    for face in 0..authored.face_count() {
        let start = usize::try_from(*authored.face_offsets.get(face)?).ok()?;
        let verts = authored.face_verts(face)?;
        for _ in 0..verts.len().checked_sub(2)? {
            let triangle = triangles.next()?;
            let mut mapped = [0usize; 3];
            for (slot, &vertex) in mapped.iter_mut().zip(triangle) {
                let vertex = i32::try_from(vertex).ok()?;
                *slot = start + verts.iter().position(|&candidate| candidate == vertex)?;
            }
            corners.push(mapped);
        }
    }
    triangles.next().is_none().then_some(corners)
}

fn coverage_uvs(
    engine: &NativeEngine,
    object: &str,
    handle: Handle,
    evaluated: &EvaluatedMesh,
    layer: &str,
) -> Result<Vec<[f32; 2]>, CommandError> {
    let active_layer = if layer.is_empty() {
        engine
            .ptr(handle, "data")
            .ok()
            .flatten()
            .and_then(|data| engine.value(data).ok())
            .map(|v| v.string("active_uv_map_attribute").to_owned())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let effective = if !layer.is_empty() {
        Some(layer)
    } else {
        active_layer.as_deref()
    };
    let Some(target_layer) = effective else {
        if evaluated.uvs.len() == evaluated.triangles.len() * 3 {
            return Ok(evaluated.uvs.clone());
        }
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("the UV map of object {object:?} does not reach its evaluated mesh"),
        ));
    };
    let authored = engine
        .mesh_read(handle)
        .map_err(|error| invalid(error.to_string()))?;
    let Some(map) = authored.uv_map(target_layer) else {
        if layer.is_empty() && evaluated.uvs.len() == evaluated.triangles.len() * 3 {
            return Ok(evaluated.uvs.clone());
        }
        return Err(invalid(format!(
            "UV map '{target_layer}' not found on object '{object}'"
        )));
    };
    if let Some(corners) = authored_corners_plain(&authored, evaluated) {
        let mut out = Vec::with_capacity(evaluated.triangles.len() * 3);
        for triangle in corners {
            for corner in triangle {
                out.push(map.values[corner]);
            }
        }
        return Ok(out);
    }
    if evaluated.uvs.len() == evaluated.triangles.len() * 3 {
        return Ok(evaluated.uvs.clone());
    }
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!("UV map '{layer}' does not reach the evaluated mesh of object '{object}'"),
    ))
}

fn covers(uv: [[f32; 2]; 3], w: u32, h: u32) -> bool {
    let t = uv.map(|[x, y]| [x as f64 * w as f64 - 0.5, y as f64 * h as f64 - 0.5]);
    if !t.iter().flatten().all(|p| p.is_finite()) {
        return false;
    }
    let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    if cross(t[0], t[1], t[2]) == 0. {
        return false;
    }
    let min = |axis: usize| t.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
    let max = |axis: usize| t.iter().map(|p| p[axis]).fold(f64::NEG_INFINITY, f64::max);
    let lo_x = min(0).ceil().max(0.);
    let lo_y = min(1).ceil().max(0.);
    let hi_x = max(0).floor().min(w as f64 - 1.);
    let hi_y = max(1).floor().min(h as f64 - 1.);
    if lo_x > hi_x || lo_y > hi_y {
        return false;
    }
    for y in lo_y as u32..=hi_y as u32 {
        let y = y as f64;
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            if a[1] == b[1] || y < a[1].min(b[1]) || y > a[1].max(b[1]) {
                continue;
            }
            let x = a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            left = left.min(x);
            right = right.max(x);
        }
        if left.ceil().max(lo_x) <= right.min(hi_x) {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug)]
struct SlotTarget {
    object: String,
    material_index: usize,
    image: String,
    image_handle: Handle,
    width: u32,
    height: u32,
}

#[derive(Default)]
struct Plan {
    targets: Targets,
    unused: BTreeSet<String>,
    selected_to_active: bool,
    clear: bool,
    objects: Vec<(String, Handle)>,
    slots: Vec<SlotTarget>,
    render_only: BTreeMap<String, String>,
}

fn empty(image: &str, object: &str, reason: &str) -> CommandError {
    invalid(format!(
        "bake wrote 0 texels to image '{image}' on object '{object}' ({reason}). Check UV coverage in [0,1], the selected active Image Texture node and bake pass."
    ))
    .with_details(json!({"image": image, "object": object, "reason": reason}))
}

fn process_object(
    engine: &NativeEngine,
    op: Op,
    object: &str,
    handle: Handle,
    layer: &str,
    isolated: bool,
    plan: &mut Plan,
) -> Result<(), CommandError> {
    let kind = engine
        .get_json(handle, "type")
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default();
    if kind != "MESH" {
        return Ok(());
    }
    if op == Op::Bake {
        let modifiers = engine.modifiers(handle).unwrap_or_default();
        for modifier in modifiers {
            let show_render = engine
                .get_json(modifier, "show_render")
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let show_viewport = engine
                .get_json(modifier, "show_viewport")
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let ty = engine
                .get_json(modifier, "type")
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            if show_render != show_viewport || (show_render && ty == "NODES") {
                let name = engine
                    .value(modifier)
                    .map(|v| v.string("name").to_owned())
                    .unwrap_or_default();
                plan.render_only.insert(object.to_owned(), name);
                break;
            }
        }
    }
    let evaluated = engine
        .evaluated_mesh_named(object)
        .map_err(|error| invalid(format!("evaluating object '{object}': {error}")))?;
    let slots = engine
        .material_slots(handle)
        .map_err(|error| invalid(error.to_string()))?;
    if slots.is_empty() {
        return Ok(());
    }
    let mut used = vec![false; slots.len()];
    for &material in &evaluated.tri_material {
        used[(material as usize).min(slots.len().saturating_sub(1))] = true;
    }
    let mut slot_image: Vec<Option<(String, u32, u32)>> = vec![None; slots.len()];
    let mut pending: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for (index, slot) in slots.iter().enumerate() {
        let Some(material) = slot else {
            continue;
        };
        let tree = engine
            .node_tree(*material)
            .map_err(|error| invalid(error.to_string()))?;
        let Some(tree) = tree else {
            continue;
        };
        let Some(node) = active_texture(engine, tree, 0)? else {
            continue;
        };
        let node_value = engine.value(node).map_err(|error| invalid(error.to_string()))?;
        let node_kind = node_value.string("idname").to_owned();
        if !matches!(
            node_kind.as_str(),
            "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
        ) {
            continue;
        }
        if op == Op::Bake && node_value.int("flag") & 1 == 0 {
            continue;
        }
        let Some(image) = engine
            .ptr(node, "image")
            .map_err(|error| invalid(error.to_string()))?
        else {
            continue;
        };
        let image = engine
            .ptr(image, "original")
            .ok()
            .flatten()
            .unwrap_or(image);
        let value = engine.value(image).map_err(|error| invalid(error.to_string()))?;
        let image_name = value.id_name().to_owned();
        if value.int("source") == 6 {
            if isolated {
                let material_name = engine
                    .value(*material)
                    .map(|v| v.id_name().to_owned())
                    .unwrap_or_default();
                return Err(invalid(format!(
                    "bake would write the tiled image '{image_name}' of object '{object}' (UDIM)"
                ))
                .with_hint("UDIM tiles cannot cross an isolated bake.")
                .with_details(json!({
                    "image": image_name,
                    "object": object,
                    "material": material_name,
                })));
            }
            continue;
        }
        let pixels = engine
            .image_pixels(image)
            .map_err(|error| invalid(error.to_string()))?;
        let (width, height) = (pixels.width, pixels.height);
        if !used[index] && (isolated || !plan.clear) {
            continue;
        }
        if !used[index] {
            plan.unused.insert(image_name);
            continue;
        }
        plan.targets
            .entry(image_name.clone())
            .or_default()
            .insert(object.to_owned());
        pending.entry(image_name.clone()).or_insert((width, height));
        slot_image[index] = Some((image_name.clone(), width, height));
        plan.slots.push(SlotTarget {
            object: object.to_owned(),
            material_index: index,
            image: image_name,
            image_handle: image,
            width,
            height,
        });
    }
    if pending.is_empty() {
        return Ok(());
    }
    let uvs = match coverage_uvs(engine, object, handle, &evaluated, layer) {
        Ok(uvs) if uvs.len() == evaluated.triangles.len() * 3 => uvs,
        _ => {
            let (name, _) = pending.first_key_value().unwrap();
            let reason = if let Some(modifier) = plan.render_only.get(object) {
                format!(
                    "no render UV coverage; check modifier '{modifier}' and its render visibility"
                )
            } else {
                "no UV texel centres covered".to_owned()
            };
            return Err(empty(name, object, &reason));
        }
    };
    let mut covered = BTreeSet::new();
    for (tri_index, triangle) in evaluated.triangles.iter().enumerate() {
        let material_index = evaluated
            .tri_material
            .get(tri_index)
            .copied()
            .unwrap_or(0) as usize;
        let material_index = material_index.min(slots.len().saturating_sub(1));
        let Some((name, width, height)) = slot_image[material_index].clone() else {
            continue;
        };
        if covered.contains(&name) || !pending.contains_key(&name) {
            continue;
        }
        let Some(uv) = uvs.get(tri_index * 3..tri_index * 3 + 3) else {
            continue;
        };
        let corners = [uv[0], uv[1], uv[2]];
        let _ = *triangle;
        if covers(corners, width, height) {
            covered.insert(name);
        }
    }
    for name in pending.keys() {
        if !covered.contains(name) {
            let reason = if let Some(modifier) = plan.render_only.get(object) {
                format!(
                    "no render UV coverage; check modifier '{modifier}' and its render visibility"
                )
            } else {
                "no UV texel centres covered".to_owned()
            };
            return Err(empty(name, object, &reason));
        }
    }
    Ok(())
}

fn build_plan(
    engine: &NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
) -> Result<Plan, CommandError> {
    let op = Op::parse(op)?;
    let selected = if op == Op::Bake {
        check_settings(engine, op, args)?
    } else {
        false
    };
    if isolated {
        check_dirty_images(engine)?;
    }
    let objects = baked_objects(engine, selected, overrides)?;
    let mut out = Plan {
        selected_to_active: selected,
        clear: args
            .get("use_clear")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| scene_bool(engine, "use_clear", true)),
        objects: objects.clone(),
        ..Default::default()
    };
    let scene_layer = scene_setting(engine, "uv_layer")
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default();
    let layer = args["uv_layer"]
        .as_str()
        .or_else(|| args["uv_map"].as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(scene_layer.as_str());
    for (name, handle) in &objects {
        process_object(engine, op, name, *handle, layer, isolated, &mut out)?;
    }
    out.unused.retain(|name| !out.targets.contains_key(name));
    Ok(out)
}

pub(crate) fn plan(
    engine: &NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
) -> Result<Targets, CommandError> {
    Ok(build_plan(engine, op, args, overrides, isolated)?.targets)
}

pub fn validate(engine: &NativeEngine, args: &Value) -> Result<(), CommandError> {
    validate_op(engine, "object.bake", args, &Value::Null)
}

pub fn validate_op(
    engine: &NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<(), CommandError> {
    if bakes_attributes(engine, Op::parse(op)?, args) {
        return attribute_targets(engine, args, overrides).map(drop);
    }
    build_plan(engine, op, args, overrides, true).map(drop)
}

pub fn finished(raw: &Value) -> bool {
    raw["ok"] == true
        && raw["polled"] == true
        && raw["status"]
            .as_array()
            .is_some_and(|s| s.iter().any(|v| v == "FINISHED"))
}

/// The active colour attribute of an object a bake writes to.
struct AttributeTarget {
    object: String,
    handle: Handle,
    name: String,
    domain: MeshAttributeDomain,
    ty: MeshAttributeType,
}

fn attribute_target(
    engine: &NativeEngine,
    object: String,
    handle: Handle,
) -> Result<AttributeTarget, CommandError> {
    let shim = |error: ba_core::dom::ShimError| invalid(error.to_string());
    let kind = engine.get_json(handle, "type").ok();
    if kind.as_ref().and_then(Value::as_str) != Some("MESH") {
        return Err(invalid(format!(
            "colour attributes are only baked on mesh objects, and '{object}' is not one"
        ))
        .with_hint("Deselect it, or pass selected_objects."));
    }
    let active = engine
        .ptr(handle, "data")
        .map_err(shim)?
        .and_then(|data| engine.value(data).ok())
        .map(|mesh| mesh.string("active_color_attribute").to_owned())
        .unwrap_or_default();
    let found = engine
        .mesh_attributes(handle)
        .map_err(shim)?
        .into_iter()
        .find(|attribute| !active.is_empty() && attribute.name == active)
        .and_then(|attribute| {
            let domain = MeshAttributeDomain::from_name(attribute.domain)?;
            let ty = MeshAttributeType::from_name(attribute.data_type)?;
            (matches!(
                domain,
                MeshAttributeDomain::Point | MeshAttributeDomain::Corner
            ) && matches!(
                ty,
                MeshAttributeType::FloatColor | MeshAttributeType::ByteColor
            ))
            .then_some((domain, ty))
        });
    let Some((domain, ty)) = found else {
        return Err(invalid(format!(
            "object '{object}' has no active colour attribute to bake to"
        ))
        .with_hint("Add one with mesh.color_attributes.new, or set color_attributes.active_color.")
        .with_details(json!({"object": object})));
    };
    Ok(AttributeTarget {
        object,
        handle,
        name: active,
        domain,
        ty,
    })
}

/// The axis and sign each channel of a NORMAL bake holds, from the operator's arguments, else
/// the scene. Only object space is baked: tangent space, Blender's default, belongs to a UV
/// map rather than to the corners.
fn normal_channels(engine: &NativeEngine, args: &Value) -> Result<[(usize, f32); 3], CommandError> {
    let setting = |key: &str, default: &str| {
        args.get(key)
            .cloned()
            .or_else(|| scene_setting(engine, key))
            .and_then(|value| value.as_str().map(str::to_ascii_uppercase))
            .unwrap_or_else(|| default.into())
    };
    let space = setting("normal_space", "TANGENT");
    if space != "OBJECT" {
        return Err(invalid(format!(
            "normal_space {space} cannot be baked to a colour attribute"
        ))
        .with_hint("Pass normal_space: 'OBJECT'."));
    }
    let mut channels = [(0, 1.); 3];
    for (channel, (key, default)) in channels.iter_mut().zip([
        ("normal_r", "POS_X"),
        ("normal_g", "POS_Y"),
        ("normal_b", "POS_Z"),
    ]) {
        let axis = setting(key, default);
        *channel = match axis.as_str() {
            "POS_X" => (0, 1.),
            "POS_Y" => (1, 1.),
            "POS_Z" => (2, 1.),
            "NEG_X" => (0, -1.),
            "NEG_Y" => (1, -1.),
            "NEG_Z" => (2, -1.),
            _ => return Err(invalid(format!("{key} '{axis}' is not an axis"))),
        };
    }
    Ok(channels)
}

/// Turn world normals, stored as `n / 2 + 0.5`, into those of an object at `world`. Corners
/// that were not baked have no alpha and stay as they are.
fn object_normals(world: glam::Mat4, channels: [(usize, f32); 3], colors: &mut [[f32; 4]]) {
    let to_object = glam::Mat3::from_mat4(world).inverse();
    for color in colors.iter_mut().filter(|color| color[3] > 0.) {
        let normal = glam::Vec3::new(color[0], color[1], color[2]) * 2. - 1.;
        let normal = (to_object * normal).normalize_or_zero();
        for (value, (axis, sign)) in color.iter_mut().zip(channels) {
            *value = normal[axis] * sign * 0.5 + 0.5;
        }
    }
}

fn attribute_targets(
    engine: &NativeEngine,
    args: &Value,
    overrides: &Value,
) -> Result<Vec<AttributeTarget>, CommandError> {
    let selected_to_active = args
        .get("use_selected_to_active")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| scene_bool(engine, "use_selected_to_active", false));
    if selected_to_active {
        return Err(
            invalid("target VERTEX_COLORS does not support use_selected_to_active").with_hint(
                "Bake each object to its own attribute, or bake selected to active into an image.",
            ),
        );
    }
    if bake_pass(engine, args) == "NORMAL" {
        normal_channels(engine, args)?;
    }
    let objects = baked_objects(engine, false, overrides)?;
    if objects.is_empty() {
        return Err(invalid("no object is selected to bake").with_hint("Select a mesh object."));
    }
    objects
        .into_iter()
        .map(|(object, handle)| attribute_target(engine, object, handle))
        .collect()
}

/// The mean colour of the corners at each point, as Blender bakes to the point domain. A
/// point no face uses gets transparent black.
fn point_colors(corner_verts: &[i32], corners: &[[f32; 4]], points: usize) -> Vec<[f32; 4]> {
    let mut sums = vec![([0f32; 4], 0u32); points];
    for (&vertex, color) in corner_verts.iter().zip(corners) {
        if let Some((sum, count)) = usize::try_from(vertex).ok().and_then(|v| sums.get_mut(v)) {
            for (sum, value) in sum.iter_mut().zip(color) {
                *sum += value;
            }
            *count += 1;
        }
    }
    sums.into_iter()
        .map(|(sum, count)| sum.map(|value| value / count.max(1) as f32))
        .collect()
}

fn bake_attributes(
    engine: &mut NativeEngine,
    targets: &[AttributeTarget],
    args: &Value,
) -> Result<Value, CommandError> {
    let lease = tempfile::Builder::new()
        .prefix("ba-bake-script-")
        .tempdir()
        .map_err(invalid)?;
    let mut host = TempHost {
        root: lease.path().to_path_buf(),
    };
    let pass = bake_pass(engine, args);
    let normals = (pass == "NORMAL")
        .then(|| normal_channels(engine, args))
        .transpose()?;
    // Every object is baked before the first attribute changes: a bake that fails leaves
    // all of them, and none sees the result of another.
    let mut baked = Vec::with_capacity(targets.len());
    for target in targets {
        let params = bake_params(engine, args, &target.object, &lease.path().join("bake.exr"));
        let mut hooks = native_physics_bake_ops::GpuHooks::default();
        let mut ctx = NativeContext {
            engine: &mut *engine,
            host: &mut host,
            hooks: &mut hooks,
        };
        let mut corners =
            native_physics_bake_ops::cycles_bake::bake_corners(&mut ctx, &Value::Object(params))?;
        if let Some(channels) = normals {
            let world = native_physics_bake_ops::scene::world_matrix(engine, target.handle)?;
            // Rows to columns.
            let world = glam::DMat4::from_cols_array_2d(&world)
                .transpose()
                .as_mat4();
            object_normals(world, channels, &mut corners);
        }
        baked.push(match target.domain {
            MeshAttributeDomain::Point => {
                let mesh = engine
                    .mesh_read(target.handle)
                    .map_err(|error| invalid(error.to_string()))?;
                point_colors(&mesh.corner_verts, &corners, mesh.positions.len())
            }
            _ => corners,
        });
    }
    let checkpoint = engine.checkpoint();
    for (target, colors) in targets.iter().zip(&baked) {
        let floats: &[f32] = colors.as_flattened();
        // Byte colours are stored as sRGB, except for passes that are not colours.
        let bytes: Vec<u8>;
        let values = if target.ty == MeshAttributeType::ByteColor
            && matches!(pass.as_str(), "NORMAL" | "UV")
        {
            bytes = floats
                .iter()
                .map(|value| (value.clamp(0., 1.) * 255. + 0.5) as u8)
                .collect();
            MeshAttributeValues::Bytes(&bytes)
        } else {
            MeshAttributeValues::Floats(floats)
        };
        if let Err(error) = engine.mesh_attribute_set(
            target.handle,
            &target.name,
            target.domain,
            target.ty,
            values,
        ) {
            let _ = engine.restore(&checkpoint);
            return Err(invalid(error));
        }
    }
    Ok(json!({"status": "FINISHED"}))
}

fn bake_pass(engine: &NativeEngine, args: &Value) -> String {
    args["type"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| {
            engine
                .rna_get_json("scene.cycles.bake_type")
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_str().map(str::to_owned))
        })
        .unwrap_or_else(|| "COMBINED".into())
        .to_ascii_uppercase()
}

/// The parameters every bake of `object` through the worker takes from the scene and the
/// operator.
fn bake_params(
    engine: &NativeEngine,
    args: &Value,
    object: &str,
    output: &Path,
) -> Map<String, Value> {
    let pass_filter = match args.get("pass_filter") {
        Some(val) if !val.is_null() => Some(val.clone()),
        _ => {
            let direct = scene_bool(engine, "use_pass_direct", true);
            let indirect = scene_bool(engine, "use_pass_indirect", true);
            let color = scene_bool(engine, "use_pass_color", true);
            if !direct || !indirect || !color {
                let mut tokens = Vec::new();
                if direct {
                    tokens.push(json!("DIRECT"));
                }
                if indirect {
                    tokens.push(json!("INDIRECT"));
                }
                if color {
                    tokens.push(json!("COLOR"));
                }
                Some(Value::Array(tokens))
            } else {
                None
            }
        }
    };
    let samples = args["samples"]
        .as_u64()
        .or_else(|| {
            engine
                .rna_get_json("scene.cycles.samples")
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(16)
        .max(1);
    let device = args["device"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| {
            engine
                .rna_get_json("scene.cycles.device")
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_str().map(str::to_owned))
        })
        .map(|d| d.to_ascii_uppercase())
        .filter(|device| {
            matches!(
                device.as_str(),
                "AUTO" | "GPU" | "CPU" | "METAL" | "OPTIX" | "CUDA" | "HIP" | "ONEAPI"
            )
        })
        .unwrap_or_else(|| "CPU".into());
    let mut params = Map::new();
    params.insert("object".into(), json!(object));
    params.insert("path".into(), json!(output.to_string_lossy()));
    params.insert("type".into(), json!(bake_pass(engine, args)));
    params.insert("samples".into(), json!(samples));
    params.insert("device".into(), json!(device));
    if let Some(filter) = pass_filter {
        params.insert("pass_filter".into(), filter);
    }
    params
}

struct TempHost {
    root: PathBuf,
}

impl Host for TempHost {
    fn resolve(&self, path: &Path, _write: bool) -> Result<PathBuf, CommandError> {
        if path.starts_with(&self.root) {
            return Ok(path.to_path_buf());
        }
        std::path::absolute(path).map_err(invalid)
    }
}

fn scene_string(engine: &NativeEngine, key: &str) -> Option<String> {
    scene_setting(engine, key)
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty())
}

fn scene_f64(engine: &NativeEngine, key: &str, default: f64) -> f64 {
    scene_setting(engine, key)
        .and_then(|v| v.as_f64())
        .unwrap_or(default)
}

fn resolve_cage_object(
    engine: &NativeEngine,
    args: &Value,
) -> Result<Option<(String, Handle)>, CommandError> {
    if let Some(name) = args["cage_object"].as_str().filter(|s| !s.is_empty()) {
        let handle = find_object(engine, name)?;
        return Ok(Some((name.to_owned(), handle)));
    }
    if let Ok(scene) = engine.active_scene()
        && let Ok(Some(handle)) = engine.ptr(scene, "render.bake.cage_object")
    {
        return Ok(Some((object_name(engine, handle)?, handle)));
    }
    Ok(None)
}

fn selected_sources(
    engine: &NativeEngine,
    target: Handle,
    cage: Option<Handle>,
    overrides: &Value,
) -> Result<Vec<String>, CommandError> {
    let handles: Vec<Handle> = if let Some(selected) = overrides.get("selected_objects") {
        selected
            .as_array()
            .ok_or_else(|| invalid("selected_objects must be an array"))?
            .iter()
            .map(|value| {
                let name = value
                    .as_str()
                    .ok_or_else(|| invalid("expected object name"))?;
                find_object(engine, name)
            })
            .collect::<Result<_, _>>()?
    } else {
        engine
            .selected_objects()
            .map_err(|error| invalid(error.to_string()))?
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for handle in handles {
        if handle == target || Some(handle) == cage {
            continue;
        }
        let kind = engine
            .get_json(handle, "type")
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default();
        if kind != "MESH" {
            continue;
        }
        let name = object_name(engine, handle)?;
        if seen.insert(name.clone()) {
            out.push(name);
        }
    }
    Ok(out)
}

struct BakeJob {
    object: String,
    image_handle: Handle,
    image_name: String,
    material_slots: Vec<usize>,
    slot_dims: Option<(u32, u32)>,
}

fn build_jobs(
    engine: &NativeEngine,
    plan: &Plan,
    args: &Value,
) -> Result<Vec<BakeJob>, CommandError> {
    if let Some(name) = args["image"].as_str() {
        let image_handle = engine
            .find(Kind::Image, name)
            .map_err(|_| invalid(format!("image '{name}' not found")))?;
        let object = if let Some(slot) = plan.slots.first() {
            slot.object.clone()
        } else if let Some((obj, _)) = plan.objects.first() {
            obj.clone()
        } else if let Some(active) = engine.active_object() {
            object_name(engine, active)?
        } else {
            return Err(invalid(
                "bake wrote 0 texels: no active image target. Select the target Image Texture node on each baked material.",
            ));
        };
        let slot_dims = plan
            .slots
            .iter()
            .find(|slot| slot.image_handle == image_handle)
            .map(|slot| (slot.width, slot.height));
        return Ok(vec![BakeJob {
            object,
            image_handle,
            image_name: name.to_owned(),
            material_slots: Vec::new(),
            slot_dims,
        }]);
    }
    if plan.slots.is_empty() {
        return Err(invalid(
            "bake wrote 0 texels: no active image target. Select the target Image Texture node on each baked material.",
        ));
    }
    let mut jobs: Vec<BakeJob> = Vec::new();
    for slot in &plan.slots {
        if let Some(existing) = jobs
            .iter_mut()
            .find(|job| job.object == slot.object && job.image_handle == slot.image_handle)
        {
            if !existing.material_slots.contains(&slot.material_index) {
                existing.material_slots.push(slot.material_index);
            }
        } else {
            jobs.push(BakeJob {
                object: slot.object.clone(),
                image_handle: slot.image_handle,
                image_name: slot.image.clone(),
                material_slots: vec![slot.material_index],
                slot_dims: Some((slot.width, slot.height)),
            });
        }
    }
    Ok(jobs)
}

fn resolve_pass_filter(engine: &NativeEngine, args: &Value, pass: &str) -> Option<Value> {
    if let Some(val) = args.get("pass_filter")
        && !val.is_null()
    {
        return Some(val.clone());
    }
    let direct = scene_bool(engine, "use_pass_direct", true);
    let indirect = scene_bool(engine, "use_pass_indirect", true);
    let color = scene_bool(engine, "use_pass_color", true);
    if pass == "COMBINED" {
        let diffuse = scene_bool(engine, "use_pass_diffuse", true);
        let glossy = scene_bool(engine, "use_pass_glossy", true);
        let transmission = scene_bool(engine, "use_pass_transmission", true);
        let emit = scene_bool(engine, "use_pass_emit", true);
        if !direct || !indirect || !color || !diffuse || !glossy || !transmission || !emit {
            let mut tokens = Vec::new();
            if direct {
                tokens.push(json!("DIRECT"));
            }
            if indirect {
                tokens.push(json!("INDIRECT"));
            }
            if color {
                tokens.push(json!("COLOR"));
            }
            if diffuse {
                tokens.push(json!("DIFFUSE"));
            }
            if glossy {
                tokens.push(json!("GLOSSY"));
            }
            if transmission {
                tokens.push(json!("TRANSMISSION"));
            }
            if emit {
                tokens.push(json!("EMIT"));
            }
            if tokens.is_empty() {
                tokens.push(json!("NONE"));
            }
            return Some(Value::Array(tokens));
        }
        return None;
    }
    if matches!(pass, "DIFFUSE" | "GLOSSY" | "TRANSMISSION") && (!direct || !indirect || !color) {
        let mut tokens = Vec::new();
        if direct {
            tokens.push(json!("DIRECT"));
        }
        if indirect {
            tokens.push(json!("INDIRECT"));
        }
        if color {
            tokens.push(json!("COLOR"));
        }
        return Some(Value::Array(tokens));
    }
    None
}

fn perform_bake(
    engine: &mut NativeEngine,
    plan: &Plan,
    _op: Op,
    args: &Value,
    overrides: &Value,
    jail: Option<&Jail>,
    mut files: Option<&mut dyn FileTracking>,
) -> Result<Value, CommandError> {
    let jobs = build_jobs(engine, plan, args)?;
    let clear = args
        .get("use_clear")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| scene_bool(engine, "use_clear", true));
    let pass = args["type"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| {
            engine
                .rna_get_json("scene.cycles.bake_type")
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_str().map(str::to_owned))
        })
        .unwrap_or_else(|| "COMBINED".into())
        .to_ascii_uppercase();
    let pass_filter = resolve_pass_filter(engine, args, &pass);
    let margin = args["margin"].as_u64().unwrap_or_else(|| {
        scene_setting(engine, "margin")
            .and_then(|v| v.as_u64())
            .unwrap_or(16)
    });
    let margin_type = args["margin_type"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| scene_string(engine, "margin_type"))
        .unwrap_or_else(|| "ADJACENT_FACES".into())
        .to_ascii_uppercase();
    let normal_space = args["normal_space"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| scene_string(engine, "normal_space"))
        .unwrap_or_else(|| "TANGENT".into())
        .to_ascii_uppercase();
    let normal_r = args["normal_r"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| scene_string(engine, "normal_r"))
        .unwrap_or_else(|| "POS_X".into())
        .to_ascii_uppercase();
    let normal_g = args["normal_g"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| scene_string(engine, "normal_g"))
        .unwrap_or_else(|| "POS_Y".into())
        .to_ascii_uppercase();
    let normal_b = args["normal_b"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| scene_string(engine, "normal_b"))
        .unwrap_or_else(|| "POS_Z".into())
        .to_ascii_uppercase();
    let use_cage = args
        .get("use_cage")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| scene_bool(engine, "use_cage", false));
    let cage_resolved = if plan.selected_to_active && use_cage {
        resolve_cage_object(engine, args)?
    } else {
        None
    };
    let cage_extrusion = args["cage_extrusion"]
        .as_f64()
        .unwrap_or_else(|| scene_f64(engine, "cage_extrusion", 0.0))
        .max(0.0);
    let max_ray_distance = args["max_ray_distance"]
        .as_f64()
        .unwrap_or_else(|| scene_f64(engine, "max_ray_distance", 0.0))
        .max(0.0);
    let samples = args["samples"]
        .as_u64()
        .or_else(|| {
            engine
                .rna_get_json("scene.cycles.samples")
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(16)
        .max(1);
    let device = args["device"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| {
            engine
                .rna_get_json("scene.cycles.device")
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_str().map(str::to_owned))
        })
        .map(|d| d.to_ascii_uppercase())
        .filter(|device| {
            matches!(
                device.as_str(),
                "AUTO" | "GPU" | "CPU" | "METAL" | "OPTIX" | "CUDA" | "HIP" | "ONEAPI"
            )
        })
        .unwrap_or_else(|| "CPU".into());
    let scene_uv_layer = scene_string(engine, "uv_layer");
    let uv_layer = args["uv_layer"]
        .as_str()
        .or_else(|| args["uv_map"].as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(scene_uv_layer);

    let lease = tempfile::Builder::new()
        .prefix("ba-bake-script-")
        .tempdir()
        .map_err(invalid)?;

    let mut touched_images: BTreeSet<u64> = BTreeSet::new();
    let mut external_images: Vec<(Handle, bool)> = Vec::new();
    let mut external_seen: BTreeSet<u64> = BTreeSet::new();

    for (job_idx, job) in jobs.iter().enumerate() {
        let object_handle = find_object(engine, &job.object)?;
        let sources = if plan.selected_to_active {
            let sources = selected_sources(
                engine,
                object_handle,
                cage_resolved.as_ref().map(|(_, h)| *h),
                overrides,
            )?;
            if sources.is_empty() {
                return Err(empty(
                    &job.image_name,
                    &job.object,
                    "no selected source objects for selected-to-active bake",
                ));
            }
            sources
        } else {
            Vec::new()
        };

        let current = engine.image_pixels(job.image_handle).ok();
        let (current_width, current_height) = current
            .as_ref()
            .map(|pixels| (pixels.width, pixels.height))
            .or(job.slot_dims)
            .unwrap_or_else(|| {
                let value = engine.value(job.image_handle).ok();
                let w = value
                    .as_ref()
                    .map(|v| v.int("gen_x"))
                    .filter(|&v| v > 0)
                    .unwrap_or(1024) as u32;
                let h = value
                    .as_ref()
                    .map(|v| v.int("gen_y"))
                    .filter(|&v| v > 0)
                    .unwrap_or(1024) as u32;
                (w, h)
            });
        let width = args["width"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or(current_width);
        let height = args["height"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or(current_height);
        let float_image = engine.image_is_float(job.image_handle);
        let output = lease.path().join(if float_image {
            format!("bake_{job_idx}.exr")
        } else {
            format!("bake_{job_idx}.png")
        });

        let mut params = Map::new();
        params.insert("object".into(), json!(job.object));
        params.insert("path".into(), json!(output.to_string_lossy()));
        params.insert("type".into(), json!(pass));
        params.insert("resolution".into(), json!(width.max(height)));
        params.insert("width".into(), json!(width));
        params.insert("height".into(), json!(height));
        params.insert("samples".into(), json!(samples));
        params.insert("margin".into(), json!(margin));
        params.insert("margin_type".into(), json!(margin_type));
        params.insert("device".into(), json!(device));
        if let Some(filter) = &pass_filter {
            params.insert("pass_filter".into(), filter.clone());
        }
        if !job.material_slots.is_empty() {
            params.insert("material_slots".into(), json!(job.material_slots));
        }
        if pass == "NORMAL" {
            params.insert("normal_space".into(), json!(normal_space));
            params.insert("normal_r".into(), json!(normal_r));
            params.insert("normal_g".into(), json!(normal_g));
            params.insert("normal_b".into(), json!(normal_b));
        }
        if plan.selected_to_active {
            params.insert("use_selected_to_active".into(), json!(true));
            params.insert("source_objects".into(), json!(sources));
            params.insert("use_cage".into(), json!(use_cage));
            if let Some((cage_name, _)) = &cage_resolved {
                params.insert("cage_object".into(), json!(cage_name));
            }
            if cage_extrusion > 0.0 {
                params.insert("cage_extrusion".into(), json!(cage_extrusion));
            }
            if max_ray_distance > 0.0 {
                params.insert("max_ray_distance".into(), json!(max_ray_distance));
            }
        }
        if let Some(layer) = &uv_layer {
            params.insert("uv_map".into(), json!(layer));
        }

        let params = Value::Object(params);
        let mut host = TempHost {
            root: lease.path().to_path_buf(),
        };
        let mut hooks = native_physics_bake_ops::GpuHooks::default();
        let baked = {
            let mut ctx = NativeContext {
                engine,
                host: &mut host,
                hooks: &mut hooks,
            };
            native_physics_bake_ops::cycles_bake::handle(&mut ctx, &params)
        };
        let result = match baked {
            Ok(value) => value,
            Err(error) => {
                if error.message.contains("0 texels")
                    || error.message.contains("missing bake coverage")
                {
                    let reason = if error.message.contains("projection rays") {
                        "no projection rays hit; check selected sources, cage and ray distance"
                            .to_owned()
                    } else if let Some(modifier) = plan.render_only.get(&job.object) {
                        format!(
                            "no render UV coverage; check modifier '{modifier}' and its render visibility"
                        )
                    } else {
                        "no UV texel centres covered".to_owned()
                    };
                    let mut mapped = empty(&job.image_name, &job.object, &reason);
                    mapped.code = error.code;
                    return Err(mapped);
                }
                return Err(error);
            }
        };
        let baked_path = result["path"]
            .as_str()
            .map(PathBuf::from)
            .unwrap_or(output);
        let bytes = fs::read(&baked_path).map_err(invalid)?;
        let mut pixels = ImagePixels::from_encoded(&bytes).map_err(invalid)?;
        let first_write = touched_images.insert(job.image_handle.old());
        let merge_existing = !clear || !first_write;
        if merge_existing
            && let Some(old) = &current
            && old.width == pixels.width
            && old.height == pixels.height
        {
            for (new_pixel, old_pixel) in pixels
                .rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(old.rgba.as_chunks::<4>().0.iter())
            {
                if new_pixel[3] <= 0.0 {
                    new_pixel.copy_from_slice(old_pixel);
                }
            }
        }
        if float_image {
            engine
                .set_image_pixels_as(job.image_handle, &pixels, "OPEN_EXR")
                .map_err(|error| invalid(error.to_string()))?;
        } else {
            engine
                .set_image_pixels(job.image_handle, &pixels)
                .map_err(|error| invalid(error.to_string()))?;
        }
        engine.image_mark_painted(job.image_handle, false);
        if external_seen.insert(job.image_handle.old()) {
            external_images.push((job.image_handle, float_image));
        }
    }

    let save_mode = args["save_mode"]
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| {
            scene_setting(engine, "save_mode")
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_else(|| "INTERNAL".into())
        });
    if save_mode == "EXTERNAL" {
        for (image_handle, float_image) in external_images {
            let filepath = if let Some(path) = args["filepath"].as_str() {
                path.to_owned()
            } else {
                engine
                    .value(image_handle)
                    .ok()
                    .map(|v| v.string("filepath").to_owned())
                    .filter(|path| !path.is_empty())
                    .ok_or_else(|| invalid("save_mode EXTERNAL requires a filepath"))?
            };
            let resolved = if let Some(jail) = jail {
                jail.resolve("bake", &filepath, true).map_err(invalid)?
            } else {
                std::path::absolute(&filepath).map_err(invalid)?
            };
            let lower = resolved
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let format = if lower == "exr" {
                "OPEN_EXR"
            } else if lower == "png" {
                "PNG"
            } else if float_image {
                "OPEN_EXR"
            } else {
                "PNG"
            };
            let pixels = engine
                .image_pixels(image_handle)
                .map_err(|error| invalid(error.to_string()))?;
            let encoded = pixels.encoded(format).map_err(invalid)?;
            let key = match files.as_mut() {
                Some(tracker) => tracker.before_write(&resolved)?,
                None => None,
            };
            let written = fs::write(&resolved, &encoded);
            if let Some(tracker) = files.as_mut()
                && let Some(key) = &key
            {
                tracker.after_write(key);
            }
            written.map_err(|error| invalid(format!("writing '{}': {error}", resolved.display())))?;
        }
    }
    Ok(json!({"status": "FINISHED"}))
}

#[cfg(feature = "script")]
fn host_bake(call: &mut HostIoCall<'_>, op: &str) -> Result<Value, CommandError> {
    let args = Value::Object(call.kwargs.clone());
    if bakes_attributes(call.engine, Op::parse(op)?, &args) {
        let targets = attribute_targets(call.engine, &args, &call.overrides)?;
        return bake_attributes(call.engine, &targets, &args);
    }
    let plan = build_plan(call.engine, op, &args, &call.overrides, true)?;
    let op = Op::parse(op)?;
    perform_bake(
        call.engine,
        &plan,
        op,
        &args,
        &call.overrides,
        Some(call.jail),
        Some(&mut *call.files),
    )
}

#[cfg(feature = "script")]
pub(crate) fn bpy_bake(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    host_bake(call, "object.bake")
}

#[cfg(feature = "script")]
pub(crate) fn bpy_bake_image(call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
    host_bake(call, "object.bake_image")
}

pub fn execute(
    eng: &mut NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<Value, CommandError> {
    if bakes_attributes(eng, Op::parse(op)?, args) {
        let targets = attribute_targets(eng, args, overrides)?;
        let result = bake_attributes(eng, &targets, args)?;
        return Ok(succeeded(result));
    }
    run(eng, op, args, overrides, true, None)
}

pub fn execute_worker(
    eng: &mut NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    dir: &Path,
) -> Result<Value, CommandError> {
    run(eng, op, args, overrides, true, Some(dir))
}

pub(crate) fn run(
    eng: &mut NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
    output: Option<&Path>,
) -> Result<Value, CommandError> {
    let plan = build_plan(eng, op, args, overrides, isolated)?;
    let parsed = Op::parse(op)?;
    let result = perform_bake(eng, &plan, parsed, args, overrides, None, None)?;
    if let Some(dir) = output {
        capture_matching(eng, dir, |name| plan.targets.contains_key(name))?;
    }
    Ok(succeeded(result))
}

fn succeeded(result: Value) -> Value {
    json!({
        "ok": true,
        "polled": true,
        "status": ["FINISHED"],
        "result": result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normals_are_turned_to_the_object_and_the_axes_asked_for() {
        // The object's X axis points along the world's Y.
        let world = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::splat(3.),
            glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            glam::Vec3::splat(7.),
        );
        for (channels, expected) in [
            ([(0, 1.), (1, 1.), (2, 1.)], [1., 0.5, 0.5, 1.]),
            ([(2, 1.), (0, -1.), (0, 1.)], [0.5, 0., 1., 1.]),
        ] {
            let mut colors = [[0.5, 1., 0.5, 1.], [0.; 4]];
            object_normals(world, channels, &mut colors);
            for (value, expected) in colors[0].iter().zip(expected) {
                assert!((value - expected).abs() < 1e-6, "{colors:?}");
            }
            // A corner that was not baked.
            assert_eq!(colors[1], [0.; 4]);
        }
    }

    #[test]
    fn points_take_the_mean_of_their_corners() {
        let corners = [[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 4., 1.]];
        assert_eq!(
            point_colors(&[0, 2, 0], &corners, 4),
            [[0.5, 0., 2., 1.], [0.; 4], [0., 1., 0., 1.], [0.; 4]]
        );
    }

    #[test]
    fn restore_baked_allows_empty_expectation_with_empty_index() {
        let mut eng = NativeEngine::new().unwrap();
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("images.json"), "[]").unwrap();
        restore_baked(&mut eng, dir.path(), &Targets::new()).unwrap();

        fs::write(dir.path().join("images.json"), r#"[["Img",1,1,true]]"#).unwrap();
        assert!(restore_baked(&mut eng, dir.path(), &Targets::new()).is_err());
    }
}
