//! Only owned, evaluated data crosses the actor boundary. Never retain RNA
//! handles between requests or switch frames, visibility or modifier settings.
use super::asset::{Handles, MeshScope, rna::R};
use ba_protocol::watch::{CHUNK, SCHEMA, TOTAL};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// These transport-only reads are not registered commands. Only Never
/// operations can be routed to the observation mailbox.
pub fn scene_write(method: &str) -> Option<ba_spec::schema::SceneWrite> {
    use ba_spec::schema::SceneWrite;
    ba_protocol::watch::method(method).then_some(
        if matches!(method, "ext.invoke" | "scene.set_frame") {
            SceneWrite::Always
        } else {
            SceneWrite::Never
        },
    )
}

#[derive(Default)]
pub struct Snapshot {
    pub scene: Value,
    pub objects: BTreeMap<String, Value>,
    pub meshes: BTreeMap<String, Arc<Vec<u8>>>,
    pub outliner: Arc<Vec<Value>>,
    pub rigid: BTreeMap<String, RigidStamp>,
    pub local_animation: bool,
}

/// The last *published* snapshot is owned by the consumers. Keep a weak
/// reference so an idle actor never pins a scene's binary payloads.
#[derive(Default)]
pub struct Playback {
    previous: std::sync::Weak<Snapshot>,
    geometry_epoch: u64,
    frame_changed: bool,
}

impl Playback {
    /// Call before entering any other command, even if it fails or rolls
    /// back. Restoring a file can replace IDs without changing their names.
    pub fn invalidate(&mut self) {
        self.geometry_epoch = self.geometry_epoch.wrapping_add(1);
        self.previous = Default::default();
    }

    pub fn frame_changed(&mut self) {
        self.frame_changed = true;
    }

    pub fn sample(&mut self) -> Result<Arc<Snapshot>, String> {
        let previous = self.previous.upgrade();
        if !self.frame_changed
            && let Some(scene) = previous
        {
            return Ok(scene);
        }
        let scene = Arc::new(capture_after(previous.as_deref(), self.geometry_epoch)?);
        self.previous = Arc::downgrade(&scene);
        self.frame_changed = false;
        Ok(scene)
    }
}

/// Session UIDs identify original datablocks, unlike ephemeral RNA handles
/// or the evaluated copy's address. Only plain, owned values survive a tick.
#[derive(PartialEq)]
pub struct RigidStamp {
    epoch: u64,
    object: i32,
    data: i32,
    vertices: usize,
    loops: usize,
    polygons: usize,
}

// F-curves and drivers can be owned by a *different* ID than the value
// they write (e.g. parent.modifiers["Bevel"].width). Check the entire
// file, including unused action slots, NLA actions and embedded node
// trees, once per edit generation. Unknown nested paths disable reuse.
fn local_path(path: &str) -> bool {
    // Match complete shapes, not just the leaf: e.g. a bevel profile
    // point's "location" is not an object transform.
    fn indexed<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
        let (index, tail) = path
            .strip_prefix(prefix)?
            .strip_prefix('[')?
            .split_once(']')?;
        if !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            return Some(tail);
        }
        let name = index.strip_prefix('"')?.strip_suffix('"')?;
        (!name.contains(['"', '\\'])).then_some(tail)
    }
    // A single leaf on these local records can't traverse another ID.
    // The owning object (and its entire modifier stack) is still checked
    // separately by rigid_stamp, so animating one prop doesn't evict others.
    fn leaf(tail: &str) -> bool {
        tail.strip_prefix('.').is_some_and(|field| {
            !field.is_empty()
                && field
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_')
        }) || indexed(tail, "") == Some("")
    }
    if !path.contains(['.', '[']) || indexed(path, "") == Some("") {
        return true;
    }
    if let Some(tail) = indexed(path, "pose.bones") {
        return leaf(tail) || indexed(tail, ".constraints").is_some_and(leaf);
    }
    if let Some(tail) = indexed(path, "nodes") {
        return indexed(tail, ".inputs").or_else(|| indexed(tail, ".outputs"))
            == Some(".default_value");
    }
    matches!(
        path,
        "data.ortho_scale" | "data.dof.aperture_fstop" | "dof.focus_distance"
    ) || indexed(path, "key_blocks") == Some(".value")
        || indexed(path, "modifiers").is_some_and(leaf)
        || indexed(path, "constraints").is_some_and(leaf)
}

fn action_paths(action: R, allowed: fn(&str) -> bool) -> Result<bool, String> {
    for layer in action.ptr("layers")?.items()? {
        for strip in layer.ptr("strips")?.items()? {
            for bag in strip.ptr("channelbags")?.items()? {
                for curve in bag.ptr("fcurves")?.items()? {
                    if !allowed(&curve.string("data_path")?) {
                        return Ok(false);
                    }
                }
            }
        }
    }
    Ok(true)
}

fn local_animation() -> Result<bool, String> {
    let data = R::data()?;
    for action in data.ptr("actions")?.items()? {
        if !action_paths(action, local_path)? {
            return Ok(false);
        }
    }
    let mut rna = crate::eligibility::Rna::default();
    for collection in rna.collections(data.0)? {
        for id in rna.items(data.0, &collection)? {
            let tree = rna.optional_pointer(id, "node_tree")?;
            for owner in std::iter::once(id).chain(tree) {
                if let Some(anim) = rna.optional_pointer(owner, "animation_data")? {
                    for driver in rna.items(anim, "drivers")? {
                        if !local_path(&rna.text(driver, "data_path")?) {
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

fn transform_only(ob: R) -> Result<bool, String> {
    let Some(anim) = ob.opt("animation_data")? else {
        return Ok(true);
    };
    if anim.ptr("drivers")?.len()? != 0 || anim.ptr("nla_tracks")?.len()? != 0 {
        return Ok(false);
    }
    let Some(action) = anim.opt("action")? else {
        return Ok(true);
    };
    action_paths(action, |path| {
        matches!(
            path,
            "location"
                | "rotation_euler"
                | "rotation_axis_angle"
                | "rotation_quaternion"
                | "scale"
                | "delta_location"
                | "hide_render"
                | "hide_viewport"
                | "delta_rotation_euler"
                | "delta_rotation_quaternion"
                | "delta_scale"
        )
    })
}

fn rigid_stamp(ob: R, data: R, mesh: R, epoch: u64) -> Result<Option<RigidStamp>, String> {
    if ob.string("mode")? != "OBJECT"
        || data.opt("shape_keys")?.is_some()
        || data.opt("animation_data")?.is_some()
        || !matches!(ob.string("parent_type")?.as_str(), "OBJECT" | "BONE")
    {
        return Ok(None);
    }
    // Only local, time-independent operations. Even a disabled deformer
    // disqualifies the object; new modifier types are dynamic by default.
    for modifier in ob.ptr("modifiers")?.items()? {
        if !matches!(
            modifier.string("type")?.as_str(),
            "BEVEL" | "WEIGHTED_NORMAL"
        ) {
            return Ok(None);
        }
    }
    if !transform_only(ob)? {
        return Ok(None);
    }
    Ok(Some(RigidStamp {
        epoch,
        object: ob.int("session_uid")?,
        data: data.int("session_uid")?,
        vertices: mesh.ptr("vertices")?.len()?,
        loops: mesh.ptr("loops")?.len()?,
        polygons: mesh.ptr("polygons")?.len()?,
    }))
}

pub(super) fn geometry(mesh: R) -> Result<Vec<u8>, String> {
    let vertices = mesh.ptr("vertices")?;
    let v = vertices.len()?;
    let loops = mesh.ptr("loops")?;
    if v > CHUNK / 24 || loops.len()? > CHUNK / 4 {
        return Err("mesh too large".into());
    }
    mesh.invoke("calc_loop_triangles")?;
    let triangles = mesh.ptr("loop_triangles")?;
    let t = triangles.len()?;
    if t > CHUNK / 13 || 8 + 24 * v + 13 * t > CHUNK {
        return Err("mesh too large".into());
    }
    let mut bytes = Vec::with_capacity(8 + 24 * v + 13 * t);
    for n in [v, t] {
        bytes.extend((n as u32).to_le_bytes());
    }
    // Both collections use the shim's contiguous float3 read. Asking
    // MeshVertex.normal instead invokes an RNA getter per vertex.
    for values in [
        vertices.floats("co", 3)?,
        mesh.ptr("vertex_normals")?.floats("vector", 3)?,
    ] {
        if values.len() != v * 3 {
            return Err("invalid vertex data".into());
        }
        #[cfg(target_endian = "little")]
        bytes.extend_from_slice(bytemuck::cast_slice(&values));
        #[cfg(target_endian = "big")]
        for f in values {
            bytes.extend(f.to_le_bytes());
        }
    }
    // A side is real iff the two loop corners are consecutive within
    // their polygon (including the wrap). A separate face may share a
    // diagonal's vertex pair, so a global edge-set lookup is insufficient.
    let corners = triangles.ints("loops", 3)?;
    let indices = loops.ints("vertex_index", 1)?;
    let polygons = mesh.ptr("polygons")?;
    let starts = polygons.ints("loop_start", 1)?;
    let counts = polygons.ints("loop_total", 1)?;
    let faces = triangles.ints("polygon_index", 1)?;
    for &corner in &corners {
        let i = *indices.get(corner as usize).ok_or("invalid corner")? as u32;
        if i as usize >= v {
            return Err("invalid index".into());
        }
        bytes.extend(i.to_le_bytes());
    }
    for (tri, face) in corners.as_chunks::<3>().0.iter().zip(faces) {
        let start = *starts.get(face as usize).ok_or("invalid polygon")?;
        let count = counts[face as usize];
        let mut mask = 0u8;
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            if (a - b).abs() == 1 || (a.min(b) == start && a.max(b) == start + count - 1) {
                mask |= 1 << i;
            }
        }
        bytes.push(mask);
    }
    Ok(bytes)
}

/// Apply a transport frame edit on the same actor as scene commands.
pub fn set_frame(
    engine: &blender_sys::BlenderEngine,
    state: &mut crate::SessionState,
    frame: i32,
) -> Result<(), ba_protocol::CommandError> {
    crate::eval::flush(engine, state)?;
    engine.scene_set_frame(frame).map_err(|e| {
        ba_protocol::CommandError::new(ba_protocol::ErrorCode::BlenderError, e.message)
    })?;
    state.mirror.invalidate();
    state.producer_generation = state.producer_generation.wrapping_add(1);
    state.dirty = true;
    state.command_count += 1;
    Ok(())
}

/// Traverse scene collections once rather than scanning all collections per object.
fn memberships(root: R) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut stack = std::collections::VecDeque::from([root]);
    let mut seen = BTreeSet::new();
    let mut by_object = BTreeMap::<String, Vec<String>>::new();
    while let Some(c) = stack.pop_front() {
        let name = c.string("name_full")?;
        if !seen.insert(c.0.to_bits()) {
            continue;
        }
        for ob in c.ptr("objects")?.items()? {
            by_object
                .entry(ob.string("name_full")?)
                .or_default()
                .push(name.clone());
        }
        stack.extend(c.ptr("children")?.items()?);
    }
    Ok(by_object)
}

pub fn capture() -> Result<Snapshot, String> {
    capture_after(None, 0)
}

// A hidden object or a point cloud can feed a visible Boolean or node
// tree. Check sources before visibility filtering, including dependencies
// outside the scene collection. Neither binding render-only proxies nor
// flushing live sculpt sessions is a read-only operation.
pub(super) fn check_sources(graph: R, entries: &[(R, String, String)]) -> Result<(), String> {
    // Depsgraph.objects filters indirect dependencies (Boolean operands,
    // node inputs, etc.). Evaluated IDs can have zero UIDs, so always
    // deduplicate using the original object within this handle scope.
    let mut pending = Vec::new();
    let mut geometry = BTreeSet::new();
    for id in graph.ptr("ids")?.items()? {
        match id.string("id_type")?.as_str() {
            "OBJECT" => pending.push(id.opt("original")?.unwrap_or(id)),
            "MESH" | "POINTCLOUD" => {
                geometry.insert(id.opt("original")?.unwrap_or(id).int("session_uid")?);
            }
            _ => {}
        }
    }
    // Blender can include only the data ID of an unlinked operand (e.g.
    // Boolean), even in depsgraph.ids. Check its original owners as well.
    for ob in R::data()?.ptr("objects")?.items()? {
        if matches!(ob.string("type")?.as_str(), "MESH" | "POINTCLOUD")
            && geometry.contains(&ob.ptr("data")?.int("session_uid")?)
        {
            pending.push(ob);
        }
    }
    pending.extend(entries.iter().map(|e| e.0));
    let mut seen = BTreeSet::new();
    while let Some(ob) = pending.pop() {
        if !seen.insert(ob.0.to_bits()) {
            continue;
        }
        // Depsgraph.objects omits indirectly linked collection instances.
        if ob.string("instance_type")? == "COLLECTION"
            && let Some(collection) = ob.opt("instance_collection")?
        {
            pending.extend(collection.ptr("all_objects")?.items()?);
        }
        let kind = ob.string("type")?;
        if matches!(kind.as_str(), "MESH" | "POINTCLOUD")
            && super::fluid_gpu::playback::external_path(ob)?.is_some()
        {
            return Err(format!(
                "{}: import the sequence before watching an external fluid proxy",
                ob.string("name_full")?
            ));
        }
        if kind == "MESH" && ob.string("mode")? == "SCULPT" {
            if ob.boolean("use_dynamic_topology_sculpting")? {
                return Err("exit dynamic topology sculpting before watching".into());
            }
            for modifier in ob.ptr("modifiers")?.items()? {
                if modifier.string("type")? == "MULTIRES" {
                    return Err("exit multires sculpting before watching".into());
                }
            }
        }
    }
    Ok(())
}

fn capture_after(previous: Option<&Snapshot>, epoch: u64) -> Result<Snapshot, String> {
    let _handles = Handles::acquire()?;
    let context = R::context()?;
    let scene = context.ptr("scene")?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let mut out = Snapshot::default();
    let camera = if let Some(cam) = scene.opt("camera")?
        && cam.string("type").as_deref() == Ok("CAMERA")
    {
        let eval = cam.call("evaluated_get", &[graph])?;
        let world = eval.matrix("matrix_world")?;
        let r = scene.ptr("render")?;
        let aspect = r.num("resolution_x")? * r.num("pixel_aspect_x")?
            / (r.num("resolution_y")? * r.num("pixel_aspect_y")?);
        json!({"name":cam.string("name_full")?,"lens_mm":eval.ptr("data")?.num("lens")?,
            "aspect":aspect,"location":world.w_axis.truncate().to_array(),"matrix_world":world.to_cols_array()})
    } else {
        Value::Null
    };
    let render = scene.ptr("render")?;
    let fps = render.num("fps")? / render.num("fps_base")?;
    out.scene = json!({"camera":camera,"frame":scene.int("frame_current")?,"frame_start":scene.int("frame_start")?,"frame_end":scene.int("frame_end")?,"fps":fps,"blend_path":R::data()?.string("filepath")?});
    // A shared evaluated datablock needs just one extraction within this
    // handle scope. Never cache by original ID: modifiers can differ.
    let mut by_handle = BTreeMap::<u64, String>::new();
    let mut total = 0;
    let objects = scene.ptr("objects")?;
    if objects.len()? > 32768 {
        return Err("too many objects".into());
    }
    let mut cameras = Vec::new();
    let objects = objects.items()?;
    let mut entries = Vec::with_capacity(objects.len());
    for ob in objects {
        entries.push((ob, ob.string("type")?, ob.string("name_full")?));
    }
    // Frame evaluation cannot edit collection links or parenting. Verify
    // the ordered object list before reusing its immutable metadata.
    let previous = previous.filter(|old| {
        old.outliner.len() == entries.len()
            && old
                .outliner
                .iter()
                .zip(&entries)
                .all(|(row, (_, kind, name))| row["name"] == *name && row["object_type"] == *kind)
    });
    out.local_animation = previous.map_or_else(
        || local_animation().unwrap_or(false),
        |old| old.local_animation,
    );
    out.outliner = if let Some(old) = previous {
        old.outliner.clone()
    } else {
        check_sources(graph, &entries)?;
        let mut membership = memberships(scene.ptr("collection")?)?;
        let mut rows = Vec::with_capacity(entries.len());
        for (ob, kind, name) in &entries {
            let parent = ob
                .opt("parent")?
                .map(|p| p.string("name_full"))
                .transpose()?;
            let collections = membership.remove(name).unwrap_or_default();
            rows.push(
                json!({"name":name,"object_type":kind,"parent":parent,"collections":collections}),
            );
        }
        Arc::new(rows)
    };
    for ((ob, kind, name), row) in entries.into_iter().zip(out.outliner.iter()) {
        if kind == "CAMERA" {
            let eval = ob.call("evaluated_get", &[graph])?;
            let data = eval.ptr("data")?;
            cameras.push(json!({"name":name,"is_active":camera["name"]==name,
                "matrix_world":eval.matrix("matrix_world")?.to_cols_array(),
                "lens_mm":data.num("lens")?,"sensor_width_mm":data.num("sensor_width")?,
                "ortho_scale":data.num("ortho_scale")?,"is_ortho":data.string("type")?=="ORTHO",
                "clip_start":data.num("clip_start")?,"clip_end":data.num("clip_end")?}));
            continue;
        }
        if kind != "MESH"
            || ob.boolean("hide_viewport")?
            || ob.boolean("hide_render")?
            || matches!(ob.string("display_type")?.as_str(), "WIRE" | "BOUNDS")
            || !ob.call_bool("visible_get")?
        {
            continue;
        }
        let eval = ob.call("evaluated_get", &[graph])?;
        // Edit meshes keep live geometry in the BMesh. The evaluated
        // object's data can be empty, and a cleared temporary's handle
        // may be reused, so never cache temporary meshes by handle.
        let data = ob.ptr("data")?;
        let editing = data.boolean("is_editmode")?;
        let mut scope = MeshScope::new();
        let mesh = if editing {
            let mesh = eval.call("to_mesh", &[])?;
            scope.temporary_mesh(eval);
            mesh
        } else {
            eval.ptr("data")?
        };
        let stamp = if editing || !out.local_animation {
            None
        } else {
            // Failure to prove invariance is a cache miss, never a stale hit.
            rigid_stamp(ob, data, mesh, epoch).unwrap_or(None)
        };
        let hash = if !editing && let Some(hash) = by_handle.get(&mesh.0.to_bits()) {
            hash.clone()
        } else {
            let prior = previous.and_then(|old| {
                let hash = old.objects.get(&name)?["mesh_hash"].as_str()?;
                Some((hash, old.meshes.get(hash)?, old.rigid.get(&name)))
            });
            let (hash, bytes) = match prior {
                Some((hash, bytes, Some(old))) if stamp.as_ref() == Some(old) => {
                    (hash.to_owned(), bytes.clone())
                }
                _ => {
                    // A deformer can hold its pose. Still read every byte,
                    // but don't hash and retain another identical buffer.
                    let bytes = geometry(mesh)?;
                    if let Some((hash, old, _)) = prior
                        && **old == bytes
                    {
                        (hash.to_owned(), old.clone())
                    } else {
                        (blake3::hash(&bytes).to_hex().to_string(), Arc::new(bytes))
                    }
                }
            };
            if !out.meshes.contains_key(&hash) {
                total += bytes.len();
                if total > TOTAL {
                    return Err("scene too large".into());
                }
                out.meshes.insert(hash.clone(), bytes);
            }
            if !editing {
                by_handle.insert(mesh.0.to_bits(), hash.clone());
            }
            hash
        };
        let poly_count = if let Some(stamp) = stamp {
            let count = stamp.polygons;
            out.rigid.insert(name.clone(), stamp);
            count
        } else {
            mesh.ptr("polygons")?.len()?
        };
        scope.finish()?;
        let rgba = match eval.opt("active_material")? {
            Some(mat) => mat.array("diffuse_color")?,
            None => eval.array("color")?,
        };
        out.objects.insert(
            name.clone(),
            json!({"name":name,"visible":true,"object_type":kind,"parent":row["parent"],"collections":row["collections"],
            "matrix_world":eval.matrix("matrix_world")?.to_cols_array(),"mesh_hash":hash,
            "material_rgba":rgba,"poly_count":poly_count}),
        );
    }
    out.scene["cameras"] = Value::Array(cameras);
    Ok(out)
}

/// Per-subscription metadata, never shared between consumers. Stop at the
/// history budget rather than forgetting and resending previously sent hashes.
#[derive(Default)]
pub struct Cursor {
    revision: u64,
    previous: Option<Arc<Snapshot>>,
    seen: BTreeSet<String>,
}

impl Cursor {
    pub fn advance(&mut self, next: Arc<Snapshot>) -> Result<Option<Value>, String> {
        self.advance_after(next, false)
    }

    /// A successful operation is an observable commit even for non-mesh edits.
    pub fn advance_after(
        &mut self,
        next: Arc<Snapshot>,
        committed: bool,
    ) -> Result<Option<Value>, String> {
        let prev = self.previous.as_deref();
        if !committed && prev.is_some_and(|old| std::ptr::eq(old, next.as_ref())) {
            return Ok(None);
        }
        let mut changed = vec![];
        for (name, obj) in &next.objects {
            if let Some(old) = prev.and_then(|s| s.objects.get(name)) {
                if obj == old {
                    continue;
                }
                let mut patch = json!({"name":name});
                for (key, val) in obj.as_object().ok_or("invalid object")? {
                    if old[key] != *val {
                        patch[key] = val.clone();
                    }
                }
                changed.push(patch);
            } else {
                changed.push(obj.clone());
            }
        }
        let removed: Vec<_> = prev
            .into_iter()
            .flat_map(|s| s.objects.keys())
            .filter(|n| !next.objects.contains_key(*n))
            .collect();
        let layout_changed = prev.is_none_or(|p| {
            !Arc::ptr_eq(&p.outliner, &next.outliner) && p.outliner != next.outliner
        });
        if !committed
            && !layout_changed
            && changed.is_empty()
            && removed.is_empty()
            && prev.is_some_and(|p| p.scene == next.scene)
        {
            self.previous = Some(next);
            return Ok(None);
        }
        let mut meshes = vec![];
        for (hash, data) in &next.meshes {
            if !self.seen.contains(hash) {
                self.seen.insert(hash.clone());
                if self.seen.len() > 65536 {
                    return Err("subscription history full".into());
                }
                meshes.push(json!({"mesh_hash":hash,"bytes":data.len()}));
            }
        }
        self.revision += 1;
        let mut header = json!({"schema":SCHEMA,"revision":self.revision,"objects":changed,"removed":removed,"meshes":meshes});
        if layout_changed {
            header["outliner"] = Value::Array((*next.outliner).clone());
        }
        for (k, v) in next.scene.as_object().ok_or("invalid scene")? {
            if prev.is_none_or(|p| p.scene[k] != *v) {
                header[k] = v.clone();
            }
        }
        self.previous = Some(next);
        Ok(Some(header))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_animation_paths_are_not_rigid() {
        for path in [
            r#"modifiers["Bevel"].width"#,
            r#"modifiers["Nodes"]["Socket_2"]"#,
            r#"pose.bones["Ctrl"]["ik_fk"]"#,
            r#"constraints["Follow"].offset_factor"#,
            r#"nodes["Value"].outputs[0].default_value"#,
        ] {
            assert!(local_path(path), "{path}");
        }
        for path in [
            r#"parent.modifiers["Bevel"].width"#,
            "parent.data.vertices[0].co",
            "parent.modifiers.active.custom_profile.points[1].location",
            "data.attributes[0].data[2].vector",
        ] {
            assert!(!local_path(path));
        }
    }

    #[test]
    fn playback_drops_the_entire_generation_even_if_a_reader_still_holds_it() {
        let scene = Arc::new(Snapshot::default());
        let mut playback = Playback {
            previous: Arc::downgrade(&scene),
            ..Default::default()
        };
        assert!(Arc::ptr_eq(&playback.sample().unwrap(), &scene));
        playback.frame_changed();
        playback.frame_changed();
        assert!(playback.previous.upgrade().is_some());
        playback.invalidate();
        assert_eq!(playback.geometry_epoch, 1);
        assert!(playback.previous.upgrade().is_none());
    }
}
