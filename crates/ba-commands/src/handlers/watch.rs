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
    pub meshes: BTreeMap<String, Vec<u8>>,
}

fn geometry(mesh: R) -> Result<Vec<u8>, String> {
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
    for attr in ["co", "normal"] {
        for f in vertices.floats(attr, 3)? {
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
    let mut outliner = Vec::new();
    let mut membership = memberships(scene.ptr("collection")?)?;
    for ob in objects.items()? {
        let kind = ob.string("type")?;
        let name = ob.string("name_full")?;
        let parent = ob
            .opt("parent")?
            .map(|p| p.string("name_full"))
            .transpose()?;
        let collections = membership.remove(&name).unwrap_or_default();
        outliner.push(
            json!({"name":name,"object_type":kind,"parent":parent,"collections":collections}),
        );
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
        let editing = ob.ptr("data")?.boolean("is_editmode")?;
        let mut scope = MeshScope::new();
        let mesh = if editing {
            let mesh = eval.call("to_mesh", &[])?;
            scope.temporary_mesh(eval);
            mesh
        } else {
            eval.ptr("data")?
        };
        let hash = if !editing && let Some(hash) = by_handle.get(&mesh.0.to_bits()) {
            hash.clone()
        } else {
            let bytes = geometry(mesh)?;
            let hash = blake3::hash(&bytes).to_hex().to_string();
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
        let poly_count = mesh.ptr("polygons")?.len()?;
        scope.finish()?;
        let rgba = match eval.opt("active_material")? {
            Some(mat) => mat.array("diffuse_color")?,
            None => eval.array("color")?,
        };
        out.objects.insert(
            name.clone(),
            json!({"name":name,"visible":true,"object_type":kind,"parent":parent,"collections":collections,
            "matrix_world":eval.matrix("matrix_world")?.to_cols_array(),"mesh_hash":hash,
            "material_rgba":rgba,"poly_count":poly_count}),
        );
    }
    out.scene["outliner"] = Value::Array(outliner);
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
        if !committed
            && changed.is_empty()
            && removed.is_empty()
            && prev.is_some_and(|p| p.scene == next.scene)
        {
            self.previous = Some(next);
            return Ok(None);
        }
        let mut meshes = vec![];
        for (hash, data) in &next.meshes {
            if self.seen.insert(hash.clone()) {
                if self.seen.len() > 65536 {
                    return Err("subscription history full".into());
                }
                meshes.push(json!({"mesh_hash":hash,"bytes":data.len()}));
            }
        }
        self.revision += 1;
        let mut header = json!({"schema":SCHEMA,"revision":self.revision,"objects":changed,"removed":removed,"meshes":meshes});
        for (k, v) in next.scene.as_object().ok_or("invalid scene")? {
            if prev.is_none_or(|p| p.scene[k] != *v) {
                header[k] = v.clone();
            }
        }
        self.previous = Some(next);
        Ok(Some(header))
    }
}
