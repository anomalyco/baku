//! Exact .blend copies do not contain live pixel buffers. Transfer those
//! separately, by ID, using the same raw float representation as rollback.
//! Both ends run on their Blender main thread, never across an RNA scope.
//!
//! An isolated bake can only bring back pixels that live in an image buffer of
//! the author's file. A bake that writes colour attributes, files beside the
//! scene or a UDIM's tiles cannot be carried that way, so the effective bake
//! settings (including the ones inherited from the scene) and the images the
//! bake would write are checked before dispatch, and again at the worker.
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::{BlenderEngine, rna};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

const RAW_FLOAT: i32 = 5;
/// The only operators whose pixels may cross an isolated bake.
const OPS: [&str; 2] = ["object.bake", "object.bake_image"];
/// The bake target whose pixels are image buffers.
const IMAGE_TEXTURES: &str = "IMAGE_TEXTURES";
/// The save mode that keeps the result in those buffers.
const INTERNAL: &str = "INTERNAL";
/// Image.source of a UDIM: Image.pixels holds one tile, never the whole set.
const TILED: &str = "TILED";
/// Node types that hold the image a bake writes to.
const IMAGE_NODES: [&str; 2] = ["ShaderNodeTexImage", "ShaderNodeTexEnvironment"];

fn invalid(message: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("Render image transfer: {message}"),
    )
}

fn prop(handle: f64, name: &str) -> Result<u32, CommandError> {
    crate::mirror::prop(handle, name)
        .ok_or_else(|| invalid(format!("Blender's RNA type has no property '{name}'")))
}

fn value(handle: f64, prop: u32) -> Result<rna::Value, CommandError> {
    rna::get(handle, prop).map_err(invalid)
}

fn text(handle: f64, prop: u32) -> Result<String, CommandError> {
    Ok(value(handle, prop)?.text().into_owned())
}

fn flag(handle: f64, name: &str) -> Result<bool, CommandError> {
    Ok(value(handle, prop(handle, name)?)?.num != 0.0)
}

/// A pointer or collection property as its encoded handle; `None` for bpy's None.
fn pointer(handle: f64, name: &str) -> Result<Option<f64>, CommandError> {
    let value = value(handle, prop(handle, name)?)?;
    Ok((value.tag == rna::HANDLE).then_some(value.num))
}

/// The handles of collection property `name`.
fn items(handle: f64, name: &str) -> Result<Vec<f64>, CommandError> {
    let collection = value(handle, prop(handle, name)?)?;
    if collection.tag != rna::HANDLE {
        return Err(invalid(format!("{name} is not an RNA collection")));
    }
    rna::coll_items(collection.num, |items| items.to_vec()).map_err(invalid)
}

struct Image {
    handle: f64,
    pixels: u32,
    size: u32,
    dirty: bool,
    generated: bool,
    tiled: bool,
}

impl Image {
    fn shape(&self) -> Result<(u32, u32, u32), CommandError> {
        let size = value(self.handle, self.size)?;
        let [width, height] = size.numbers() else {
            return Err(invalid("missing dimensions"));
        };
        let (width, height) = (*width as u32, *height as u32);
        let len = rna::prop_len(self.handle, self.pixels).map_err(invalid)?;
        if len == 0 || width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(len) {
            return Err(invalid("expected an RGBA image"));
        }
        Ok((width, height, len))
    }
    fn transfer(&self, write: bool, bytes: &mut [u8], len: u32) -> Result<(), CommandError> {
        rna::prop_foreach(self.handle, self.pixels, write, bytes, RAW_FLOAT, len).map_err(invalid)
    }
}

fn images() -> Result<BTreeMap<String, Image>, CommandError> {
    let data = rna::root(0).map_err(invalid)?;
    let handles = items(data, "images")?;
    let Some(&first) = handles.first() else {
        return Ok(BTreeMap::new());
    };
    let pixels = prop(first, "pixels")?;
    let size = prop(first, "size")?;
    let name = prop(first, "name_full")?;
    let dirty = prop(first, "is_dirty")?;
    let source = prop(first, "source")?;
    let mut out = BTreeMap::new();
    for handle in handles {
        let key = text(handle, name)?;
        let source = text(handle, source)?;
        if out
            .insert(
                key,
                Image {
                    handle,
                    pixels,
                    size,
                    dirty: value(handle, dirty)?.num != 0.0,
                    tiled: source == TILED,
                    generated: source == "GENERATED",
                },
            )
            .is_some()
        {
            return Err(invalid("ambiguous image identity"));
        }
    }
    Ok(out)
}

/// Process one float buffer at a time. When publishing a capture, the
/// manifest is the commit point; verify exactly the bytes being sent.
fn visit_pixels(
    dir: Option<&Path>,
    include: impl Fn(&str, &Image) -> bool,
    mut visit: impl FnMut(&str, &[f32]) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    // Plan every buffer before writing anything, so a refused or unreadable
    // image leaves the previous capture (and the author's pixels) untouched.
    let mut planned = Vec::new();
    for (name, image) in images()?
        .into_iter()
        .filter(|(name, image)| include(name, image))
    {
        if image.tiled {
            return Err(invalid(format!(
                "image '{name}' is dirty and tiled; a UDIM's tiles cannot cross an isolated bake"
            ))
            .with_hint(
                "Save or pack the UDIM first, or run the bake in the session that owns its pixels.",
            )
            .with_details(json!({"image": name})));
        }
        let (width, height, len) = image.shape()?;
        planned.push((name, image, width, height, len));
    }
    if let Some(dir) = dir {
        fs::create_dir_all(dir).map_err(invalid)?;
        let manifest = dir.join("images.json");
        if manifest.exists() {
            fs::remove_file(manifest).map_err(invalid)?;
        }
    }
    let mut index = Vec::new();
    let mut pixels = Vec::<f32>::new();
    for (name, image, width, height, len) in planned {
        pixels.resize(len as usize, 0.);
        image.transfer(false, bytemuck::cast_slice_mut(&mut pixels), len)?;
        visit(&name, &pixels)?;
        if let Some(dir) = dir {
            fs::write(
                dir.join(index.len().to_string()),
                bytemuck::cast_slice(&pixels),
            )
            .map_err(invalid)?;
            index.push((name, width, height));
        }
    }
    if let Some(dir) = dir {
        fs::write(
            dir.join("images.json"),
            serde_json::to_vec(&index).map_err(invalid)?,
        )
        .map_err(invalid)?;
    }
    Ok(())
}

/// Check all destinations before changing any of the author's buffers.
pub fn restore(dir: &Path) -> Result<(), CommandError> {
    restore_buffers(dir, false, None)
}

pub(crate) fn restore_baked(dir: &Path, expected: &Targets) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| restore_buffers(dir, false, Some(expected)))
}

fn restore_buffers(
    dir: &Path,
    worker: bool,
    expected: Option<&Targets>,
) -> Result<(), CommandError> {
    let index: Vec<(String, u32, u32)> =
        serde_json::from_slice(&fs::read(dir.join("images.json")).map_err(invalid)?)
            .map_err(invalid)?;
    if let Some(expected) = expected
        && (expected.is_empty() || !expected.keys().eq(index.iter().map(|v| &v.0)))
    {
        return Err(invalid(format!(
            "Incomplete bake transfer; expected image/object pairs {expected:?}"
        )));
    }
    if index.is_empty() {
        return Ok(());
    }
    let mut targets = images()?;
    let mut transfers = Vec::new();
    for (i, (name, w, h)) in index.into_iter().enumerate() {
        let image = targets
            .remove(&name)
            .ok_or_else(|| invalid(format!("missing {name}")))?;
        if image.tiled {
            return Err(invalid(format!(
                "image '{name}' is tiled; captured pixels cannot be restored into a UDIM's tiles"
            ))
            .with_hint("Capture again from a scene whose recipe image is not tiled.")
            .with_details(json!({"image": name})));
        }
        let bytes = fs::read(dir.join(i.to_string())).map_err(invalid)?;
        if w == 0
            || h == 0
            || w.checked_mul(h)
                .and_then(|n| n.checked_mul(4))
                .map(|n| n as usize * 4)
                != Some(bytes.len())
        {
            return Err(invalid(format!("invalid pixel buffer: {name}")));
        }
        // Image.scale changes the live ImBuf, not the dimensions regenerated
        // on opening the .blend. Resize only the disposable worker's copy.
        if worker {
            let (old_w, old_h, _) = image.shape()?;
            if (w, h) != (old_w, old_h) {
                use crate::handlers::asset::rna::{Arg, R};
                R(image.handle)
                    .exec("scale", &[Arg::Num(w.into()), Arg::Num(h.into())])
                    .map_err(invalid)?;
            }
        }
        let (width, height, len) = image.shape()?;
        if (w, h) != (width, height) {
            return Err(invalid(format!("size changed: {name}")));
        }
        transfers.push((image, bytes, len));
    }
    for (image, mut bytes, len) in transfers {
        image.transfer(true, &mut bytes, len)?
    }
    rna::sync(true);
    Ok(())
}

pub fn capture_scoped(dir: &Path) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| visit_pixels(Some(dir), |_, im| im.dirty, |_, _| Ok(())))
}

pub fn capture_bake_inputs(dir: &Path) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| {
        visit_pixels(Some(dir), |_, im| im.dirty || im.generated, |_, _| Ok(()))
    })
}

pub fn restore_worker(dir: &Path) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| restore_buffers(dir, true, None))
}

/// A saved scene alone cannot attest to a live pixel buffer.
pub(crate) fn dirty_pixels() -> Result<bool, CommandError> {
    crate::mirror::with_scope(|| Ok(images()?.values().any(|image| image.dirty)))
}
pub fn restore_scoped(dir: &Path) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| restore(dir))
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
            _ => Err(invalid(format!("'{op}' is not an isolated bake operator"))
                .with_hint(
                    "Only object.bake and object.bake_image transfer pixels; other operators use the session's op_call.",
                )
                .with_details(json!({"op": op, "allowed": OPS}))),
        }
    }
}

/// An explicit keyword wins over the scene. Split-material and
/// automatic filenames apply only to EXTERNAL, which cannot be returned.
fn settings(eng: &BlenderEngine, args: &Value) -> Result<bool, CommandError> {
    let effective = |field: &str| -> Result<(Value, String), CommandError> {
        if let Some(value) = args.get(field) {
            return Ok((value.clone(), field.into()));
        }
        let path = format!("scene.render.bake.{field}");
        let value = crate::handlers::scene::rna_opt(eng, &path).ok_or_else(|| invalid(&path))?;
        Ok((value, path))
    };
    for (key, want) in [("target", IMAGE_TEXTURES), ("save_mode", INTERNAL)] {
        let (got, source) = effective(key)?;
        if got != want {
            return Err(
                invalid(format!("{key} {got} cannot return an in-memory image"))
                    .with_hint(format!(
                        "Set scene.render.bake.{key} to {want} or pass {key}: \"{want}\"."
                    ))
                    .with_details(json!({(key):got,"set_by":source})),
            );
        }
    }
    effective("use_selected_to_active")?
        .0
        .as_bool()
        .ok_or_else(|| invalid("use_selected_to_active must be boolean"))
}

fn check_dirty_images() -> Result<(), CommandError> {
    for (name, image) in images()? {
        if image.dirty && image.tiled {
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

fn baked_objects(selected_to_active: bool, overrides: &Value) -> Result<Vec<f64>, CommandError> {
    let layer = pointer(rna::root(1).map_err(invalid)?, "view_layer")?
        .ok_or_else(|| invalid("no active view layer"))?;
    let view = pointer(layer, "objects")?.ok_or_else(|| invalid("missing view layer objects"))?;
    let named = |v: &Value| -> Result<f64, CommandError> {
        let name = v.as_str().ok_or_else(|| invalid("expected object name"))?;
        rna::coll_get(view, 0, Some(name))
            .map_err(invalid)?
            .ok_or_else(|| invalid(format!("object not in view layer: {name}")))
    };
    let forced = overrides
        .get("active_object")
        .or_else(|| overrides.get("object"))
        .map(named)
        .transpose()?;
    if selected_to_active {
        return Ok(forced.or(pointer(view, "active")?).into_iter().collect());
    }
    let mut objects = if let Some(selected) = overrides.get("selected_objects") {
        selected
            .as_array()
            .ok_or_else(|| invalid("selected_objects must be an array"))?
            .iter()
            .map(named)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        items(view, "selected")?
    };
    // The shim selects an overridden active object for the operator.
    if let Some(id) = forced
        && !objects.contains(&id)
    {
        objects.push(id)
    }
    Ok(objects)
}

fn is_image_node(node: f64) -> Result<bool, CommandError> {
    let idname = text(node, prop(node, "bl_idname")?)?;
    Ok(IMAGE_NODES.contains(&idname.as_str()))
}

/// The node whose image Blender's ED_object_get_active_image would return: the
/// active texture node, else the tree's first image-bearing texture node.
/// object.bake ignores a node that is not selected, and then writes no image.
fn active_image_node(op: Op, tree: f64) -> Result<Option<f64>, CommandError> {
    let collection = value(tree, prop(tree, "nodes")?)?;
    if collection.tag != rna::HANDLE {
        return Err(invalid("a material's node tree has no node collection"));
    }
    let handles = rna::coll_items(collection.num, |items| items.to_vec()).map_err(invalid)?;
    let active = pointer(collection.num, "active")?;
    let first = || -> Result<Option<f64>, CommandError> {
        for &node in &handles {
            if is_image_node(node)? {
                return Ok(Some(node));
            }
        }
        Ok(None)
    };
    let mut candidate = match active {
        Some(node) => {
            if is_image_node(node)? {
                Some(node)
            } else {
                first()?
            }
        }
        None => first()?,
    };
    if let Some(node) = candidate
        && op == Op::Bake
        && !flag(node, "select")?
    {
        candidate = None;
    }
    Ok(candidate)
}

/// Image identity is name_full on both sides, never a handle from an earlier
/// scope. Several slots or objects can share a single bake destination.
pub(crate) type Targets = BTreeMap<String, String>;

fn targets(op: Op, objects: &[f64], isolated: bool) -> Result<Targets, CommandError> {
    let mut targets = Targets::new();
    for &object in objects {
        let object_name = text(object, prop(object, "name")?)?;
        for slot in items(object, "material_slots")? {
            let Some(material) = pointer(slot, "material")? else {
                continue;
            };
            if !flag(material, "use_nodes")? {
                continue;
            }
            let Some(tree) = pointer(material, "node_tree")? else {
                continue;
            };
            let Some(node) = active_image_node(op, tree)? else {
                continue;
            };
            let Some(image) = pointer(node, "image")? else {
                continue;
            };
            let name = text(image, prop(image, "name_full")?)?;
            if text(image, prop(image, "source")?)? == TILED {
                if !isolated {
                    continue;
                }
                return Err(invalid(format!(
                    "bake would write the tiled image '{name}' of object '{object_name}'"
                )).with_hint(
                    "A UDIM's tiles cannot cross an isolated bake; save the UDIM, or run the bake in the session that owns its pixels.",
                ).with_details(json!({
                    "image": name, "object": object_name, "material": text(material,prop(material,"name")?)?,
                })));
            }
            targets.entry(name).or_insert_with(|| object_name.clone());
        }
    }
    Ok(targets)
}

pub fn validate(engine: &BlenderEngine, args: &Value) -> Result<(), CommandError> {
    validate_op(engine, "object.bake", args, &Value::Null)
}

pub fn validate_op(
    engine: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<(), CommandError> {
    plan(engine, op, args, overrides, true).map(drop)
}

pub(crate) fn plan(
    engine: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
) -> Result<Targets, CommandError> {
    let op = Op::parse(op)?;
    crate::mirror::with_scope(|| {
        let selected = if op == Op::Bake {
            match settings(engine, args) {
                Ok(selected) => selected,
                // A local bake may legitimately write vertex colours or external files.
                Err(_) if !isolated => return Ok(Targets::new()),
                Err(e) => return Err(e),
            }
        } else {
            false
        };
        if isolated {
            check_dirty_images()?;
        }
        targets(op, &baked_objects(selected, overrides)?, isolated)
    })
}

pub fn finished(raw: &Value) -> bool {
    raw["ok"] == true
        && raw["polled"] == true
        && raw["status"]
            .as_array()
            .is_some_and(|s| s.iter().any(|v| v == "FINISHED"))
}

fn empty(image: &str, object: &str, reason: &str) -> CommandError {
    invalid(format!("bake wrote 0 texels to image '{image}' on object '{object}' ({reason}). Check UV coverage in [0,1], the selected active Image Texture node and bake pass."))
        .with_details(json!({"image":image,"object":object,"reason":reason}))
}

pub fn execute(
    eng: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<Value, CommandError> {
    run(eng, op, args, overrides, true, None)
}

pub fn execute_worker(
    eng: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    dir: &Path,
) -> Result<Value, CommandError> {
    run(eng, op, args, overrides, true, Some(dir))
}

pub(crate) fn run(
    eng: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
    output: Option<&Path>,
) -> Result<Value, CommandError> {
    if isolated {
        eng.depsgraph_update()
            .map_err(crate::handlers::session::map_shim_err)?;
    }
    let targets = plan(eng, op, args, overrides, isolated)?;
    let clear = args
        .get("use_clear")
        .cloned()
        .or_else(|| crate::handlers::scene::rna_opt(eng, "scene.render.bake.use_clear"))
        == Some(Value::Bool(true));
    // is_dirty is not a write receipt: a dirty input stays dirty on a no-op.
    let mut before = BTreeMap::new();
    let selected = |name: &str, _: &Image| targets.contains_key(name);
    crate::mirror::with_scope(|| {
        visit_pixels(None, selected, |name, pixels| {
            before.insert(name.to_owned(), blake3::hash(bytemuck::cast_slice(pixels)));
            Ok(())
        })
    })?;
    let raw = eng
        .op_call_json(op, &args.to_string(), Some(&overrides.to_string()))
        .map_err(crate::handlers::session::map_shim_err)?;
    let raw = serde_json::from_str(&raw).map_err(invalid)?;
    if finished(&raw) {
        if targets.is_empty() && isolated {
            return Err(invalid(
                "bake wrote 0 texels: no active image target. Select the target Image Texture node on each baked material.",
            ));
        }
        crate::mirror::with_scope(|| {
            visit_pixels(output, selected, |name, pixels| {
                let object = &targets[name];
                if before.remove(name) == Some(blake3::hash(bytemuck::cast_slice(pixels))) {
                    return Err(empty(name, object, "unchanged pixels"));
                }
                if clear && pixels.iter().all(|&v| v == 0.) {
                    return Err(empty(name, object, "only cleared pixels"));
                }
                Ok(())
            })
        })?;
        if let Some((name, _)) = before.first_key_value() {
            return Err(empty(name, &targets[name], "missing buffer"));
        }
    }
    Ok(raw)
}
