//! Exact .blend copies do not contain live pixel buffers. Transfer those
//! separately, by ID, using the same raw float representation as rollback.
//! Both ends run on their Blender main thread, never across an RNA scope.
//!
//! An isolated bake can only bring back pixels that live in an image buffer of
//! the author's file. A bake that writes colour attributes, files beside the
//! scene or a UDIM's tiles cannot be carried that way, so the effective bake
//! settings (including the ones inherited from the scene) and the images the
//! bake would write are checked before dispatch, and again at the worker.
use crate::handlers::asset::rna::{Arg, R};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::{BlenderEngine, rna};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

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
    fn apply(&self, size: (u32, u32), bytes: &mut [u8]) -> Result<(), CommandError> {
        let (w, h, _) = self.shape()?;
        if (w, h) != size {
            R(self.handle)
                .exec("scale", &[Arg::Num(size.0.into()), Arg::Num(size.1.into())])
                .map_err(invalid)?;
        }
        let (w, h, len) = self.shape()?;
        if size != (w, h) || bytes.len() != len as usize * 4 {
            return Err(invalid("image buffer could not be resized"));
        }
        self.transfer(true, bytes, len)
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
                },
            )
            .is_some()
        {
            return Err(invalid("ambiguous image identity"));
        }
    }
    Ok(out)
}

/// Process one float buffer at a time. The manifest is the commit point.
fn capture(dir: &Path, include: impl Fn(&str, &Image) -> bool) -> Result<(), CommandError> {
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
    fs::create_dir_all(dir).map_err(invalid)?;
    let manifest = dir.join("images.json");
    if manifest.exists() {
        fs::remove_file(manifest).map_err(invalid)?;
    }
    let mut index = Vec::new();
    let mut pixels = Vec::<f32>::new();
    for (name, image, width, height, len) in planned {
        pixels.resize(len as usize, 0.);
        image.transfer(false, bytemuck::cast_slice_mut(&mut pixels), len)?;
        fs::write(
            dir.join(index.len().to_string()),
            bytemuck::cast_slice(&pixels),
        )
        .map_err(invalid)?;
        index.push((
            name,
            width,
            height,
            R(image.handle).boolean("is_float").map_err(invalid)?,
        ));
    }
    fs::write(
        dir.join("images.json"),
        serde_json::to_vec(&index).map_err(invalid)?,
    )
    .map_err(invalid)?;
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
    let index: Vec<(String, u32, u32, bool)> =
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
    for (i, (name, w, h, float)) in index.into_iter().enumerate() {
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
        let (width, height, len) = image.shape()?;
        // filepath_raw can name a byte file while the resident ImBuf
        // is still float. Never convert that buffer through a byte worker.
        if R(image.handle).boolean("is_float").map_err(invalid)? != float {
            return Err(invalid(format!(
                "image '{name}' changed buffer precision (float vs byte); reload the image or use a matching file format before baking"
            )));
        }
        if !worker && (w, h) != (width, height) {
            return Err(invalid(format!("size changed: {name}")));
        }
        if bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| !f32::from_ne_bytes(*b).is_finite())
        {
            return Err(invalid(format!("non-finite pixels: {name}")));
        }
        let mut old = vec![0; len as usize * 4];
        image.transfer(false, &mut old, len)?;
        if worker && (width, height) == (w, h) && old == bytes {
            continue;
        }
        require_writable_pixels(R(image.handle), &name)?;
        transfers.push(Transfer {
            image,
            pixels: bytes,
            size: (w, h),
            old,
            old_size: (width, height),
        });
    }
    let result = transfer_all(&mut transfers, Image::apply);
    rna::sync(true);
    result
}

struct Transfer {
    image: Image,
    pixels: Vec<u8>,
    size: (u32, u32),
    old: Vec<u8>,
    old_size: (u32, u32),
}

fn transfer_all(
    transfers: &mut [Transfer],
    mut apply: impl FnMut(&Image, (u32, u32), &mut [u8]) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    // A failed scale or write may already have touched its destination.
    // Attempt *all* restorations, even when one destination is read-only.
    for i in 0..transfers.len() {
        let t = &mut transfers[i];
        if let Err(mut error) = apply(&t.image, t.size, &mut t.pixels) {
            for t in transfers[..=i].iter_mut().rev() {
                if let Err(rollback) = apply(&t.image, t.old_size, &mut t.old) {
                    error
                        .message
                        .push_str(&format!("; rollback failed: {}", rollback.message));
                }
            }
            return Err(error);
        }
    }
    Ok(())
}

pub fn capture_scoped(dir: &Path) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| capture(dir, |_, im| im.dirty))
}

pub fn capture_bake_inputs(dir: &Path, targets: &Value) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| capture(dir, |name, im| im.dirty || targets.get(name).is_some()))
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
fn settings(
    eng: &BlenderEngine,
    args: &Value,
    isolated: bool,
) -> Result<Option<bool>, CommandError> {
    let effective = |field: &str| -> Result<(Value, String), CommandError> {
        if let Some(value) = args.get(field) {
            return Ok((value.clone(), field.into()));
        }
        let path = format!("scene.render.bake.{field}");
        let value = crate::handlers::scene::rna_opt(eng, &path).ok_or_else(|| invalid(&path))?;
        Ok((value, path))
    };
    for (key, want) in [("target", IMAGE_TEXTURES), ("save_mode", INTERNAL)] {
        // Blender 5.3 forces local image bakes to INTERNAL.
        if !isolated && key == "save_mode" {
            continue;
        }
        let (got, source) = effective(key)?;
        if !isolated && got == "VERTEX_COLORS" {
            return Ok(None);
        }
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
        .map(Some)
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

/// Blender's node_get_active_texture: the active texture, the active
/// group, a flagged texture, other groups, then the first texture node.
fn active_texture(tree: R, depth: u32) -> Result<Option<R>, String> {
    if depth > 64 {
        return Err("cyclic or excessively nested shader groups".into());
    }
    let nodes = tree.ptr("nodes")?;
    let active = nodes.opt("active")?.map(|n| n.0);
    let mut first = None;
    let mut flagged = None;
    let mut active_group = None;
    let mut groups = Vec::new();
    for n in nodes.items()? {
        let kind = n.string("bl_idname")?;
        if n.boolean("show_texture")? {
            if Some(n.0) == active {
                return Ok(Some(n));
            }
            flagged = Some(n);
        } else if kind == "ShaderNodeGroup" {
            if let Some(group) = n.opt("node_tree")? {
                if Some(n.0) == active {
                    active_group = Some(group);
                } else {
                    groups.push(group);
                }
            }
        } else if kind.starts_with("ShaderNodeTex") && kind != "ShaderNodeTexCoord" {
            first.get_or_insert(n);
        }
    }
    if let Some(group) = active_group
        && let Some(node) = active_texture(group, depth + 1)?
    {
        return Ok(Some(node));
    }
    if flagged.is_some() {
        return Ok(flagged);
    }
    for group in groups {
        if let Some(n) = active_texture(group, depth + 1)?
            && (first.is_none() || n.boolean("show_texture")?)
        {
            return Ok(Some(n));
        }
    }
    Ok(first)
}

/// In pixel space, each integer scan line here passes through texel
/// centres. Intersect it with the three edges and test the first possible
/// centre, rather than walking every pixel in a large bounding box.
fn covers(uv: [[f32; 2]; 3], w: u32, h: u32) -> bool {
    use glam::DVec2;
    let t = uv.map(|[x, y]| DVec2::new(x as f64 * w as f64 - 0.5, y as f64 * h as f64 - 0.5));
    if !t.iter().all(|p| p.is_finite()) || (t[1] - t[0]).perp_dot(t[2] - t[0]) == 0. {
        return false;
    }
    let lo = t[0].min(t[1]).min(t[2]).ceil().max(DVec2::ZERO);
    let hi = t[0]
        .max(t[1])
        .max(t[2])
        .floor()
        .min(DVec2::new(w as f64 - 1., h as f64 - 1.));
    if !lo.cmple(hi).all() {
        return false;
    }
    for y in lo.y as u32..=hi.y as u32 {
        let y = y as f64;
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            if a.y == b.y || y < a.y.min(b.y) || y > a.y.max(b.y) {
                continue;
            }
            let x = a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x);
            left = left.min(x);
            right = right.max(x);
        }
        if left.ceil().max(lo.x) <= right.min(hi.x) {
            return true;
        }
    }
    false
}

pub(crate) type Targets = BTreeMap<String, BTreeSet<String>>;

#[derive(Default)]
struct Plan {
    targets: Targets,
    unused: BTreeSet<String>,
    selected_to_active: bool,
    clear: bool,
    // The viewport UVs cannot certify a render-only modifier stack.
    render_only: BTreeMap<String, String>,
}

fn slot_index(index: i32, count: usize) -> usize {
    (index.max(0) as usize).min(count.saturating_sub(1))
}

/// Union slots sharing a target on this object only. A covered atlas
/// island on a different object must not satisfy this object's check.
fn object_targets(
    ob: R,
    op: Op,
    layer: &str,
    isolated: bool,
    plan: &mut Plan,
) -> Result<(), CommandError> {
    if ob.string("type").map_err(invalid)? != "MESH" {
        return Ok(());
    }
    let object = ob.string("name").map_err(invalid)?;
    if op == Op::Bake {
        for m in ob.ptr("modifiers").and_then(R::items).map_err(invalid)? {
            let render = m.boolean("show_render").map_err(invalid)?;
            // Geometry Nodes can branch on Is Viewport even with identical flags.
            if render != m.boolean("show_viewport").map_err(invalid)?
                || (render && m.string("type").map_err(invalid)? == "NODES")
            {
                plan.render_only
                    .insert(object.clone(), m.string("name").map_err(invalid)?);
                break;
            }
        }
    }
    let mesh = ob.ptr("data").map_err(invalid)?;
    mesh.invoke("calc_loop_triangles").map_err(invalid)?;
    let triangles = mesh.ptr("loop_triangles").map_err(invalid)?;
    let slots = ob
        .ptr("material_slots")
        .and_then(R::items)
        .map_err(invalid)?;
    if slots.is_empty() {
        return Ok(());
    }
    let indices: Vec<_> = triangles
        .ints("material_index", 1)
        .map_err(invalid)?
        .into_iter()
        .map(|i| slot_index(i, slots.len()))
        .collect();
    // Render-only faces (e.g. Solidify's material offset) need not
    // reference the same slots as the viewport triangles.
    let mut used = vec![plan.render_only.contains_key(&object); slots.len()];
    for &i in &indices {
        used[i] = true;
    }
    let mut names = vec![None; slots.len()];
    let mut pending = BTreeMap::new();
    for (i, slot) in slots.into_iter().enumerate() {
        if !used[i] && (isolated || !plan.clear) {
            continue;
        }
        let Some(mat) = slot.opt("material").map_err(invalid)? else {
            continue;
        };
        let Some(tree) = mat.opt("node_tree").map_err(invalid)? else {
            continue;
        };
        let Some(node) = active_texture(tree, 0).map_err(invalid)? else {
            continue;
        };
        if !IMAGE_NODES.contains(&node.string("bl_idname").map_err(invalid)?.as_str())
            || (op == Op::Bake && !node.boolean("select").map_err(invalid)?)
        {
            continue;
        }
        let Some(image) = node.opt("image").map_err(invalid)? else {
            continue;
        };
        let image = image.opt("original").map_err(invalid)?.unwrap_or(image);
        let name = image.string("name_full").map_err(invalid)?;
        require_writable_pixels(image, &name)?;
        if !used[i] {
            plan.unused.insert(name);
            continue;
        }
        if image.string("source").map_err(invalid)? == TILED {
            if !isolated {
                continue;
            }
            return Err(invalid(format!("bake would write the tiled image '{name}' of object '{object}' (UDIM)"))
                .with_hint("UDIM tiles cannot cross an isolated bake.")
                .with_details(json!({"image":name,"object":object,"material":mat.string("name").map_err(invalid)?})));
        }
        let size = image.array("size").map_err(invalid)?;
        let [w, h] = size[..] else {
            return Err(invalid("missing image dimensions"));
        };
        plan.targets
            .entry(name.clone())
            .or_default()
            .insert(object.clone());
        pending.insert(name.clone(), (w as u32, h as u32));
        names[i] = Some(name);
    }
    if pending.is_empty() || plan.render_only.contains_key(&object) {
        return Ok(());
    }
    let layers = mesh.ptr("uv_layers").map_err(invalid)?;
    let layer = if layer.is_empty() {
        layers.opt("active")
    } else {
        layers.named(layer)
    }
    .map_err(invalid)?;
    if let Some(layer) = layer {
        let uv = layer
            .ptr("uv")
            .and_then(|v| v.floats("vector", 2))
            .map_err(invalid)?;
        let corners = triangles.ints("loops", 3).map_err(invalid)?;
        for (&i, tri) in indices.iter().zip(corners.as_chunks::<3>().0) {
            let Some(Some(name)) = names.get(i) else {
                continue;
            };
            if let Some(&(w, h)) = pending.get(name)
                && covers(tri.map(|j| uv.as_chunks::<2>().0[j as usize]), w, h)
            {
                pending.remove(name);
                if pending.is_empty() {
                    break;
                }
            }
        }
    }
    if let Some((name, _)) = pending.first_key_value() {
        return Err(empty(name, &object, "no UV texel centres covered"));
    }
    Ok(())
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
    Ok(build_plan(engine, op, args, overrides, isolated)?.targets)
}

fn build_plan(
    engine: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
) -> Result<Plan, CommandError> {
    let op = Op::parse(op)?;
    crate::mirror::with_scope(|| {
        let selected = if op == Op::Bake {
            let Some(selected) = settings(engine, args, isolated)? else {
                return Ok(Plan::default());
            };
            selected
        } else {
            false
        };
        if isolated {
            check_dirty_images()?;
        }
        let graph = R::context()
            .and_then(|c| c.call("evaluated_depsgraph_get", &[]))
            .map_err(invalid)?;
        let mut out = Plan {
            selected_to_active: selected,
            clear: args
                .get("use_clear")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    crate::handlers::scene::rna_opt(engine, "scene.render.bake.use_clear")
                        != Some(Value::Bool(false))
                }),
            ..Default::default()
        };
        let layer = args["uv_layer"].as_str().unwrap_or("");
        for ob in baked_objects(selected, overrides)? {
            let evaluated = R(ob).call("evaluated_get", &[graph]).map_err(invalid)?;
            object_targets(evaluated, op, layer, isolated, &mut out)?;
        }
        out.unused.retain(|name| !out.targets.contains_key(name));
        Ok(out)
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

/// The fourth field of the shim's property descriptor is the read-only
/// flag. It describes the RNA type, not per-ID restrictions: Image.pixels
/// isn't overridable even on an editable library override.
fn require_writable_pixels(image: R, name: &str) -> Result<(), CommandError> {
    let pixels = prop(image.0, "pixels")? as usize;
    let writable = crate::mirror::descriptor(image.0).is_some_and(|ty| ty["props"][pixels][3] == 0);
    if !writable
        || !image.boolean("is_editable").map_err(invalid)?
        || image.opt("override_library").map_err(invalid)?.is_some()
    {
        return Err(invalid(format!(
            "read-only pixels on image '{name}'; bake into a writable local image"
        )));
    }
    Ok(())
}

/// Only names and owned values cross the operator boundary. In particular
/// the evaluated mesh handles used for planning must not be reused here.
fn preserving<T>(
    names: impl Iterator<Item = String>,
    run: impl FnOnce() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let mut saved = crate::mirror::with_scope(|| {
        let all = images()?;
        let mut buffers = Vec::new();
        for name in names {
            let im = all
                .get(&name)
                .ok_or_else(|| invalid(format!("missing {name}")))?;
            if im.tiled {
                return Err(invalid(format!(
                    "cannot protect unused tiled image '{name}' during clear; disable use_clear"
                )));
            }
            let image = R(im.handle);
            require_writable_pixels(image, &name)?;
            let (_, _, len) = im.shape()?;
            let pixels = image.pixels().map_err(invalid)?;
            // RNA rejects wrong lengths and non-finite values on foreach_set.
            if pixels.len() != len as usize || !pixels.iter().all(|v| v.is_finite()) {
                return Err(invalid(format!(
                    "cannot restore pixel buffer of image '{name}'"
                )));
            }
            buffers.push((name, pixels));
        }
        Ok(buffers)
    })?;
    let result = run();
    crate::mirror::with_scope(|| {
        let all = images()?;
        let mut restored = Ok(());
        for (name, pixels) in &mut saved {
            let attempt = all
                .get(name)
                .ok_or_else(|| invalid(format!("missing {name}")))
                .and_then(|im| R(im.handle).set_pixels(pixels).map_err(invalid));
            // Preserve the first error, but never short-circuit subsequent writes.
            restored = restored.and(attempt);
        }
        restored
    })?;
    result
}

fn call(
    eng: &BlenderEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<Value, CommandError> {
    let raw = eng
        .op_call_json(op, &args.to_string(), Some(&overrides.to_string()))
        .map_err(crate::handlers::session::map_shim_err)?;
    serde_json::from_str(&raw).map_err(invalid)
}

/// Repeated axes can encode a valid normal as MARK. Pin both the
/// operator arguments and their scene defaults for the probe only.
fn normal_probe(
    eng: &BlenderEngine,
    probe: &mut Value,
    context: &Value,
) -> Result<Value, CommandError> {
    let mut saved = Vec::new();
    let result = (|| {
        for (key, axis) in [
            ("normal_r", "POS_X"),
            ("normal_g", "POS_Y"),
            ("normal_b", "POS_Z"),
        ] {
            probe[key] = json!(axis);
            let path = format!("scene.render.bake.{key}");
            let previous =
                crate::handlers::scene::rna_opt(eng, &path).ok_or_else(|| invalid(&path))?;
            let old = previous.as_str().ok_or_else(|| invalid(&path))?;
            if old != axis {
                eng.rna_set_str(&path, axis).map_err(invalid)?;
                saved.push((path, old.to_owned()));
            }
        }
        call(eng, "object.bake", probe, context)
    })();
    let mut restored = Ok(());
    for (path, old) in saved {
        restored = restored.and(eng.rna_set_str(&path, &old).map_err(invalid));
    }
    restored.and(result)
}

/// With clear and margin off, Blender writes only its actual bake mask:
/// a missed projection invalidates the low-poly pixel. Probe an object-space
/// normal (independent of the shader) against opaque magenta, which
/// cannot encode a unit normal. Restore the real input before the requested
/// bake. Ordinary bakes use the cheaper geometric test alone.
fn check_mask(
    eng: &BlenderEngine,
    args: &Value,
    overrides: &Value,
    plan: &Plan,
) -> Result<BTreeSet<String>, CommandError> {
    // Only an image used exclusively by render-dependent objects can
    // be optional. One hit on any of those objects keeps the image.
    let mut unhit: BTreeSet<_> = plan
        .targets
        .iter()
        .filter(|(_, objects)| objects.iter().all(|o| plan.render_only.contains_key(o)))
        .map(|(name, _)| name.clone())
        .collect();
    let mut probe = args.clone();
    probe["type"] = json!("NORMAL");
    probe["normal_space"] = json!("OBJECT");
    probe["use_clear"] = json!(false);
    probe["margin"] = json!(0);
    let mut by_object = BTreeMap::<&String, Vec<&String>>::new();
    for (name, objects) in &plan.targets {
        for object in objects {
            if plan.selected_to_active || plan.render_only.contains_key(object) {
                by_object.entry(object).or_default().push(name);
            }
        }
    }
    const MARK: [f32; 4] = [1., 0., 1., 1.];
    for (object, names) in by_object {
        let single = json!({"active_object":object,"selected_objects":[object]});
        let context = if plan.selected_to_active {
            overrides
        } else {
            &single
        };
        preserving(names.iter().copied().cloned(), || {
            crate::mirror::with_scope(|| {
                let all = images()?;
                for &name in &names {
                    let im = &all[name];
                    let (_, _, len) = im.shape()?;
                    R(im.handle)
                        .set_pixels(&mut MARK.repeat(len as usize / 4))
                        .map_err(invalid)?;
                }
                Ok(())
            })?;
            let status = normal_probe(eng, &mut probe, context)?;
            if !finished(&status) {
                return Err(invalid(format!(
                    "cannot verify bake coverage for '{object}': {status}"
                )));
            }
            crate::mirror::with_scope(|| {
                let all = images()?;
                let modifier = plan.render_only.get(object);
                let mut covered = false;
                for &name in &names {
                    let pixels = R(all[name].handle).pixels().map_err(invalid)?;
                    if pixels.as_chunks::<4>().0.iter().any(|p| *p != MARK) {
                        covered = true;
                        unhit.remove(name);
                    } else if modifier.is_none() {
                        return Err(empty(
                            name,
                            object,
                            "no projection rays hit; check selected sources, cage and ray distance",
                        ));
                    }
                }
                if !covered && let Some(modifier) = modifier {
                    return Err(empty(
                        names[0],
                        object,
                        &format!(
                            "no render UV coverage; check modifier '{modifier}' and its render visibility"
                        ),
                    ));
                }
                Ok(())
            })
        })?;
    }
    Ok(unhit)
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
    let mut plan = build_plan(eng, op, args, overrides, isolated)?;
    if plan.selected_to_active || !plan.render_only.is_empty() {
        let unhit = check_mask(eng, args, overrides, &plan)?;
        plan.unused.extend(unhit);
    }
    let targets = plan.targets;
    // Even a candidate with no render-time faces is cleared by Blender.
    // Preserve it on the worker too, since it belongs to the transfer set.
    let bake = || call(eng, op, args, overrides);
    let raw = if plan.clear && !plan.unused.is_empty() {
        preserving(plan.unused.into_iter(), bake)?
    } else {
        bake()?
    };
    if finished(&raw) {
        if targets.is_empty() && isolated {
            return Err(invalid(
                "bake wrote 0 texels: no active image target. Select the target Image Texture node on each baked material.",
            ));
        }
        if let Some(dir) = output {
            crate::mirror::with_scope(|| capture(dir, |name, _| targets.contains_key(name)))?;
        }
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_second_write_restores_both_images_and_dimensions() {
        let mut destinations = [((1, 2), 3), ((2, 1), 4)];
        let before = destinations;
        let mut transfers = before
            .iter()
            .enumerate()
            .map(|(i, &(old_size, byte))| Transfer {
                image: Image {
                    handle: i as f64,
                    pixels: 0,
                    size: 0,
                    dirty: true,
                    tiled: false,
                },
                pixels: vec![9],
                size: (3, 3),
                old: vec![byte],
                old_size,
            })
            .collect::<Vec<_>>();
        let result = transfer_all(&mut transfers, |im, size, bytes| {
            let i = im.handle as usize;
            destinations[i] = (size, bytes[0]);
            if i == 1 && bytes[0] == 9 {
                return Err(invalid("interrupted"));
            }
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(destinations, before);
    }

    #[cfg(feature = "script")]
    mod regressions {
        use super::*;
        use crate::{HandlerRegistry, SessionState};
        use ba_protocol::BaConfig;
        use ba_spec::SpecRegistry;
        use blender_sys::shared_engine;

        fn script(eng: &BlenderEngine, code: &str) -> Value {
            HandlerRegistry::new()
                .dispatch(
                    "script.run",
                    &json!({"code":code}),
                    eng,
                    &mut SessionState::new("bake-mask-regression"),
                    &mut BaConfig::default(),
                    &SpecRegistry::load_all(),
                )
                .unwrap_or_else(|e| panic!("{e:?}"))["result"]
                .take()
        }

        const PLANE: &str = r#"
            C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
            bpy.ops.mesh.primitive_plane_add();
            const ob=C.active_object;
            function material(name, color) {
                const m=D.materials.new(name); m.use_nodes=true; ob.data.materials.append(m);
                const nodes=m.node_tree.nodes, em=nodes.get("Principled BSDF");
                em.inputs["Emission Color"].default_value=color;
                em.inputs["Emission Strength"].default_value=1;
                const n=nodes.new("ShaderNodeTexImage");
                n.image=D.images.new(name,8,8,{alpha:true});
                nodes.active=n;
            }
            material("Front",[1,0,0,1]);
        "#;

        #[test]
        fn inherited_magenta_swizzle_is_only_used_by_the_requested_bake() {
            shared_engine(|eng| {
                eng.file_reset(64, 64, 1, 24).unwrap();
                let out=script(eng,&[PLANE,r#"
                    const settings=C.scene.render.bake;
                    settings.normal_r="POS_Z";settings.normal_g="NEG_Z";settings.normal_b="POS_Z";
                    bpy.ops.mesh.primitive_plane_add({location:[0,0,-.1]});
                    const high=C.active_object;
                    ob.select_set(true);C.view_layer.objects.active=ob;
                    const bake=()=>bpy.ops.object.bake({type:"NORMAL",normal_space:"OBJECT",use_selected_to_active:true,max_ray_distance:1,margin:0});
                    const status=bake();
                    const px=Array.from(D.images["Front"].pixels).slice(0,4);
                    high.location=[4,0,-.1];
                    try{bake();}catch(e){return [status,px,settings.normal_r,settings.normal_g,settings.normal_b,String(e).includes("0 texels")];}
                    return null;
                "#].concat());
                assert_eq!(
                    out,
                    json!([["FINISHED"], [1, 0, 1, 1], "POS_Z", "NEG_Z", "POS_Z", true])
                );
            });
        }

        #[test]
        fn missing_buffers_do_not_prevent_restoring_the_rest() {
            shared_engine(|eng| {
                eng.file_reset(64, 64, 1, 24).unwrap();
                script(
                    eng,
                    "for(const name of ['A','B','C'])D.images.new(name,1,1,{float_buffer:true}).pixels[0]=.25;",
                );
                let err=preserving(["A","B","C"].into_iter().map(String::from),||{
                    script(eng,"D.images.remove(D.images['A']);D.images.remove(D.images['B']);D.images['C'].pixels[0]=1;");
                    Ok(())
                }).unwrap_err();
                assert!(err.message.contains("missing A"), "{err:?}");
                assert_eq!(script(eng, "return D.images['C'].pixels[0];"), 0.25);
            });
        }

        #[test]
        fn geometry_nodes_can_change_uvs_only_in_render() {
            shared_engine(|eng| {
                eng.file_reset(64, 64, 1, 24).unwrap();
                let out=script(eng,&[PLANE,r#"
                    const tree=D.node_groups.new("UVs","GeometryNodeTree");
                    for(const side of ["INPUT","OUTPUT"])tree.interface.new_socket("Geometry",{in_out:side,socket_type:"NodeSocketGeometry"});
                    const nodes=tree.nodes,input=nodes.new("NodeGroupInput"),out=nodes.new("NodeGroupOutput");
                    const sw=nodes.new("GeometryNodeSwitch");sw.input_type="GEOMETRY";
                    const store=nodes.new("GeometryNodeStoreNamedAttribute");store.domain="CORNER";store.data_type="FLOAT2";
                    store.inputs["Name"].default_value=ob.data.uv_layers.active.name;
                    tree.links.new(input.outputs[0],store.inputs["Geometry"]);
                    tree.links.new(nodes.new("GeometryNodeIsViewport").outputs[0],sw.inputs["Switch"]);
                    tree.links.new(input.outputs[0],sw.inputs["True"]);
                    tree.links.new(store.outputs[0],sw.inputs["False"]);
                    tree.links.new(sw.outputs[0],out.inputs[0]);
                    ob.modifiers.new("ConditionalUV","NODES").node_group=tree;
                    try{bpy.ops.object.bake({type:"EMIT"});}catch(e){return String(e);}
                    return "unexpected success";
                "#].concat());
                assert!(
                    out.as_str()
                        .is_some_and(|s| s.contains("0 texels") && s.contains("ConditionalUV")),
                    "{out}"
                );
            });
        }

        #[test]
        fn render_only_solidify_stages_and_keeps_the_back_material() {
            shared_engine(|eng| {
                eng.file_reset(64, 64, 1, 24).unwrap();
                script(
                    eng,
                    &[
                        PLANE,
                        r#"
                    material("Back",[0,1,0,1]);
                    const mod=ob.modifiers.new("BackFace","SOLIDIFY");
                    mod.show_viewport=false;mod.show_render=true;mod.material_offset=1;
                "#,
                    ]
                    .concat(),
                );
                let targets = plan(
                    eng,
                    "object.bake",
                    &json!({"type":"EMIT"}),
                    &Value::Null,
                    true,
                )
                .unwrap();
                assert!(
                    targets.contains_key("Front") && targets.contains_key("Back"),
                    "{targets:?}"
                );
                let out = script(
                    eng,
                    r#"
                    bpy.ops.object.bake({type:"EMIT",use_clear:true,margin:0});
                    return [D.images["Front"].pixels[0],D.images["Back"].pixels[1]];
                "#,
                );
                assert_eq!(out, json!([1, 1]));
            });
        }

        #[test]
        fn solidify_keeps_unused_candidate_pixels() {
            shared_engine(|eng| {
                eng.file_reset(64, 64, 1, 24).unwrap();
                script(
                    eng,
                    &[
                        PLANE,
                        r#"
                    material("Back",[0,1,0,1]);
                    material("Spare",[0,0,1,1]);
                    D.images["Spare"].pixels[0]=1;
                    const mod=ob.modifiers.new("BackFace","SOLIDIFY");
                    mod.show_viewport=false;mod.material_offset=1;
                "#,
                    ]
                    .concat(),
                );
                let targets = plan(
                    eng,
                    "object.bake",
                    &json!({"type":"EMIT"}),
                    &Value::Null,
                    true,
                )
                .unwrap();
                assert_eq!(targets.len(), 3, "{targets:?}");
                let result = script(
                    eng,
                    r#"
                    const status=bpy.ops.object.bake({type:"EMIT",use_clear:true,margin:0});
                    return [status,D.images["Front"].pixels[0],D.images["Back"].pixels[1],D.images["Spare"].pixels[0]];
                "#,
                );
                assert_eq!(result, json!([["FINISHED"], 1, 1, 1]));
            });
        }

        #[test]
        fn editable_library_override_is_rejected_before_clearing_any_image() {
            shared_engine(|eng| {
                eng.file_reset(64, 64, 1, 24).unwrap();
                let dir = tempfile::tempdir().unwrap();
                let path = json!(dir.path().join("source.blend"));
                script(
                    eng,
                    &format!(
                        r#"
                    D.images.new("Linked",8,8).use_fake_user=true;
                    await ba.session.save({{path:{path}}});
                "#
                    ),
                );
                eng.file_reset(64, 64, 1, 24).unwrap();
                let out=script(eng,&[PLANE,&format!("const path={path};"),r#"
                    const ref=D.libraries.load(path,{images:["Linked"],link:true}).images[0];
                    bpy.ops.mesh.primitive_plane_add();
                    const m=D.materials.new("Second");m.use_nodes=true;C.active_object.data.materials.append(m);
                    const n=m.node_tree.nodes.new("ShaderNodeTexImage");n.image=ref;m.node_tree.nodes.active=n;
                    const override=ref.override_create({remap_local_usages:true});
                    n.image=override;
                    ob.select_set(true);
                    D.images["Front"].pixels[2]=1;
                    let error="";
                    try {bpy.ops.object.bake({type:"EMIT",use_clear:true});}catch(e){error=String(e);}
                    return [override.is_editable,!!override.override_library,D.images["Front"].pixels[2],error];
                "#].concat());
                assert_eq!(out[0], true, "{out}");
                assert_eq!(out[1], true, "{out}");
                assert_eq!(out[2], 1, "{out}");
                let err = out[3].as_str().unwrap();
                assert!(err.contains("read-only") && err.contains("Linked"), "{out}");
            });
        }
    }
}
