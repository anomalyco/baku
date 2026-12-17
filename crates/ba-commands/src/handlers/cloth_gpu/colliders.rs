//! Compile one producer per collider, before muting anything. Blender's
//! initial loop triangles index the *expanded* mesh, even after Subsurf.
use super::{Mesh, Point, R, Restore, Result};
use crate::handlers::spatial::evaluate::Collider as Capture;
use ba_cloth_gpu::{Collider, Face};
use ba_eval_gpu::Modifier;
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Default)]
pub(super) struct Dependencies {
    required: std::collections::HashSet<String>,
    geometry: std::collections::HashSet<String>,
    opaque: bool,
}
impl Dependencies {
    pub fn needs(&self, ob: R) -> Result<bool> {
        Ok(self.opaque || self.required.contains(&ob.string("name_full")?))
    }
}

struct Track {
    object: R,
    capture: Option<Capture>,
    muted: Vec<R>,
}

#[derive(Default)]
pub(super) struct Colliders {
    tracks: Vec<Track>,
    pub sources: Vec<Collider>,
    pub receipt: Vec<Value>,
    pub bytes: u64,
    pub margin: f32,
    setup_ms: f64,
    pose_ms: f64,
    submit_ms: f64,
    fallback_ms: f64,
    reads: usize,
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

fn active(object: R, graph: R) -> Result<bool> {
    let eval = object.call("evaluated_get", &[graph])?;
    if eval.boolean("hide_viewport")? || !object.call_bool("visible_get")? {
        return Ok(false);
    }
    for modifier in eval.ptr("modifiers")?.items()? {
        if modifier.string("type")? == "COLLISION" && modifier.boolean("show_viewport")? {
            return Ok(true);
        }
    }
    Ok(false)
}

impl Colliders {
    pub fn read(
        objects: Vec<R>,
        mut graph: R,
        end: i32,
        positions: &mut Vec<Point>,
        faces: &mut Vec<Face>,
        budget_mb: Option<u32>,
        classify_shells: bool,
    ) -> Result<Self> {
        let begin = Instant::now();
        let budget = u64::from(budget_mb.unwrap_or(512).min(2048)) << 20;
        let mut result = Self::default();
        let context = R::context()?;
        let scene = context.ptr("scene")?;
        let start = scene.int("frame_current")?;
        for object in objects {
            // A hidden mesh can expose only its base cage. Capture the first
            // enabled topology instead, restoring the bake start before stepping.
            if scene.int("frame_current")? != start {
                scene.frame_set(start, 0.)?;
                graph = context.call("evaluated_depsgraph_get", &[])?;
            }
            if !active(object, graph)? {
                if object.opt("animation_data")?.is_none()
                    && !R::data()?
                        .ptr("collections")?
                        .items()?
                        .iter()
                        .any(|collection| {
                            collection.opt("animation_data").is_ok_and(|a| a.is_some())
                        })
                {
                    continue;
                }
                for frame in start + 1..=end {
                    if super::jobs::is_cancelled() {
                        return Err("Collider sampling cancelled".into());
                    }
                    scene.frame_set(frame, 0.)?;
                    graph = context.call("evaluated_depsgraph_get", &[])?;
                    if active(object, graph)? {
                        break;
                    }
                }
                if !active(object, graph)? {
                    continue;
                }
            }
            let name = object.string("name")?;
            let mesh = Mesh::read(object, graph)?;
            if mesh.n == 0 || mesh.triangles.is_empty() {
                continue;
            }
            result.margin = result
                .margin
                .max(object.ptr("collision")?.num("thickness_outer")?);
            let first = positions.len();
            mesh.append(faces, first, false);
            // Cloth classifies closed components by signed volume before
            // binding the motion buffers. Use the first visible evaluated pose.
            let mirrored = classify_shells && mesh.sample(graph, positions)?.determinant() < 0.;
            let remaining = budget - result.bytes;
            let compiled = Capture::read(object, graph).and_then(|(capture, base, stack)| {
                let mut source = Collider::new(mesh.n, Some((&base, &stack)), remaining)?;
                if stack
                    .iter()
                    .any(|m| matches!(m, Modifier::Shrinkwrap { .. }))
                {
                    // At a medial axis, sub-micron rounding can select a
                    // different triangle millimetres away. Test the initial
                    // projection on-device; never download its vertex array.
                    if !classify_shells {
                        mesh.sample(graph, positions)?;
                    }
                    let world = object
                        .call("evaluated_get", &[graph])?
                        .matrix("matrix_world")?;
                    source.evaluate(capture.pose(graph)?, world, true)?;
                    source.check_bind_pose(&positions[first..], remaining)?;
                }
                let sampling = match stack.as_slice() {
                    [] => "GPU_RIGID",
                    [
                        Modifier::Armature {
                            preserve_volume: false,
                            ..
                        },
                    ] => "GPU_SKIN",
                    _ => "GPU_EVAL",
                };
                Ok((
                    Some(capture),
                    source,
                    json!({"object":name,"sampling":sampling,"vertices":mesh.n}),
                ))
            });
            let (capture, source, row) = match compiled {
                Ok(track) => track,
                Err(reason) => (
                    None,
                    Collider::new(mesh.n, None, remaining)?,
                    json!({"object":name,"sampling":"EVALUATED","reason":reason,"vertices":mesh.n}),
                ),
            };
            // The shader corrects reflected winding dynamically. Remove the
            // reflection only for classification, after the world-space check.
            // Both actual sweep endpoints come from the device, not this array.
            if mirrored {
                for p in &mut positions[first..] {
                    p[0] = -p[0];
                }
            }
            positions.resize(first + mesh.n, [0.; 3]);
            result.bytes += source.bytes();
            result.receipt.push(row);
            result.sources.push(source);
            result.tracks.push(Track {
                object,
                capture,
                muted: vec![],
            });
        }
        if scene.int("frame_current")? != start {
            scene.frame_set(start, 0.)?;
            graph = context.call("evaluated_depsgraph_get", &[])?;
        }
        result.setup_ms = ms(begin);
        result.sample(graph)?;
        Ok(result)
    }

    // Only dependencies reachable from simulation inputs must survive
    // presentation hiding. A finishing Surface Deform or a hair node tree
    // elsewhere in the scene must not force all collider stacks to run.
    pub(super) fn live_targets(&self, roots: impl IntoIterator<Item = R>) -> Result<Dependencies> {
        let mut live = Dependencies::default();
        // Only tracks with a visible frame were admitted by read().
        let mut queue: Vec<_> = roots
            .into_iter()
            .chain(self.tracks.iter().map(|t| t.object))
            .collect();
        let mut visited = std::collections::HashSet::new();
        let mut animated = std::collections::HashSet::new();
        for collection in R::data()?.ptr("collections")?.items()? {
            if collection.opt("animation_data")?.is_some() {
                for ob in collection.ptr("all_objects")?.items()? {
                    animated.insert(ob.string("name_full")?);
                }
            }
        }
        while let Some(ob) = queue.pop() {
            let name = ob.string("name_full")?;
            if !visited.insert(name.clone()) {
                continue;
            }
            let mut follow = |target: R, geometry: bool| -> Result<()> {
                let key = target.string("name_full")?;
                if animated.contains(&key) {
                    live.geometry.insert(name.clone());
                }
                if geometry {
                    live.geometry.insert(key.clone());
                }
                live.required.insert(key);
                queue.push(target);
                Ok(())
            };
            if let Some(parent) = ob.opt("parent")? {
                follow(
                    parent,
                    matches!(ob.string("parent_type")?.as_str(), "VERTEX" | "VERTEX_3"),
                )?;
            }
            let mut owners = vec![ob];
            if ob.string("type")? == "ARMATURE"
                && let Some(pose) = ob.opt("pose")?
            {
                owners.extend(pose.ptr("bones")?.items()?);
            }
            for owner in owners {
                for con in owner.ptr("constraints")?.items()? {
                    for key in ["target", "pole_target", "space_object"] {
                        if let Ok(Some(target)) = con.opt(key) {
                            follow(target, true)?;
                        }
                    }
                    if con.string("type")? == "ARMATURE" {
                        for arm in con.ptr("targets")?.items()? {
                            if let Some(target) = arm.opt("target")? {
                                follow(target, true)?;
                            }
                        }
                    }
                }
            }
            // Driver paths can read evaluated geometry even when there is
            // no explicit modifier reference to the object.
            for id in [Some(ob), ob.opt("data")?].into_iter().flatten() {
                if let Some(anim) = id.opt("animation_data")? {
                    for curve in anim.ptr("drivers")?.items()? {
                        for var in curve.ptr("driver")?.ptr("variables")?.items()? {
                            for target in var.ptr("targets")?.items()? {
                                if target.string("id_type")? == "OBJECT"
                                    && let Some(id) = target.opt("id")?
                                {
                                    follow(id, true)?;
                                }
                            }
                        }
                    }
                }
            }
            for m in ob.ptr("modifiers")?.items()? {
                if !m.boolean("show_viewport")? {
                    continue;
                }
                let kind = m.string("type")?;
                match kind.as_str() {
                    // A reachable node tree can query arbitrary geometry.
                    "NODES" => {
                        live.opaque = true;
                        return Ok(live);
                    }
                    "BOOLEAN" if m.string("operand_type")? == "COLLECTION" => {
                        if let Some(collection) = m.opt("collection")? {
                            for target in collection.ptr("all_objects")?.items()? {
                                follow(target, true)?;
                            }
                        }
                    }
                    _ => {
                        let keys: &[&str] = match kind.as_str() {
                            "ARRAY" => &["curve", "offset_object", "start_cap", "end_cap"],
                            "MIRROR" => &["mirror_object"],
                            "SIMPLE_DEFORM" => &["origin"],
                            "CURVE" | "CAST" => &["object"],
                            "NORMAL_EDIT" => &["target"],
                            "WARP" => &["object_from", "object_to"],
                            "SHRINKWRAP" => &["target", "auxiliary_target"],
                            "SURFACE_DEFORM" | "VERTEX_WEIGHT_PROXIMITY" => &["target"],
                            "MESH_DEFORM" | "DATA_TRANSFER" | "BOOLEAN" | "HOOK" | "ARMATURE"
                            | "LATTICE" => &["object"],
                            _ => continue,
                        };
                        for key in keys {
                            if let Some(target) = m.opt(key)? {
                                follow(target, true)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(live)
    }
    pub fn mute(&mut self, guard: &mut Restore, live: &Dependencies) -> Result<()> {
        if self.tracks.is_empty() {
            return Ok(());
        }
        for track in &mut self.tracks {
            let Some(capture) = &track.capture else {
                continue;
            };
            if live.opaque || live.geometry.contains(&track.object.string("name_full")?) {
                continue;
            }
            for &m in &capture.mute {
                guard
                    .flags
                    .push((m, true, m.boolean("show_render")?, false));
                m.set_bool("show_viewport", false)?;
                track.muted.push(m);
            }
        }
        Ok(())
    }

    pub fn sample(&mut self, mut graph: R) -> Result<R> {
        for ((track, source), row) in self
            .tracks
            .iter_mut()
            .zip(&mut self.sources)
            .zip(&mut self.receipt)
        {
            let begin = Instant::now();
            let object = track.object;
            if !active(object, graph)? {
                source.hide()?;
                self.submit_ms += ms(begin);
                continue;
            }
            if let Some(capture) = &track.capture {
                let world = object
                    .call("evaluated_get", &[graph])?
                    .matrix("matrix_world")?;
                let pose = capture.pose(graph);
                self.pose_ms += ms(begin);
                let submit = Instant::now();
                let result = pose.and_then(|p| source.evaluate(p, world, true));
                self.submit_ms += ms(submit);
                match result {
                    Ok(()) => continue,
                    Err(reason) => {
                        // A DQ bone can acquire scale mid-take. Restore the
                        // complete stack before reading this very same frame.
                        track.capture = None;
                        row["sampling"] = json!("EVALUATED");
                        row["reason"] = json!(reason);
                        for m in track.muted.drain(..) {
                            m.set_bool("show_viewport", true)?;
                        }
                        graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
                        if !active(object, graph)? {
                            source.hide()?;
                            continue;
                        }
                    }
                }
            }
            let before = Instant::now();
            let eval = object.call("evaluated_get", &[graph])?;
            let coords = eval.ptr("data")?.ptr("vertices")?.floats("co", 3)?;
            source.upload(
                coords.as_chunks::<3>().0,
                eval.matrix("matrix_world")?,
                true,
            )?;
            self.reads += 1;
            self.fallback_ms += ms(before);
        }
        Ok(graph)
    }
    pub fn statistics(&self) -> Value {
        let gpu = self.tracks.iter().filter(|t| t.capture.is_some()).count();
        let muted = self.tracks.iter().filter(|t| !t.muted.is_empty()).count();
        json!({"gpu":gpu,"muted_stacks":muted,"cpu_fallback":self.tracks.len()-gpu,"cpu_mesh_reads":self.reads,
            "setup_ms":self.setup_ms,"pose_capture_ms":self.pose_ms,"gpu_submit_ms":self.submit_ms,
            "fallback_ms":self.fallback_ms,"allocated_bytes":self.bytes,
            "total_ms":self.setup_ms+self.pose_ms+self.submit_ms+self.fallback_ms})
    }
}

/// Diagnostic only. Leave Blender's stack live and compare the exact
/// world-space buffer consumed by XPBD against a temporary evaluated mesh.
#[test]
#[ignore = "requires BA_COLLIDER_SCENE, Blender and a compute adapter"]
fn scene_parity() -> Result<()> {
    use crate::handlers::asset::Handles;
    use glam::Vec3;
    let engine = blender_sys::BlenderEngine::init_default(false).map_err(|e| e.message)?;
    engine
        .file_open_copy(std::env::var("BA_COLLIDER_SCENE").unwrap())
        .map_err(|e| e.message)?;
    let _handles = Handles::acquire()?;
    let context = R::context()?;
    let scene = context.ptr("scene")?;
    // Native simulation is disabled during the real sampling sweep.
    for ob in scene.ptr("objects")?.items()? {
        for m in ob.ptr("modifiers")?.items()? {
            if matches!(m.string("type")?.as_str(), "CLOTH" | "SOFT_BODY") {
                m.set_bool("show_viewport", false)?;
            }
        }
    }
    let objects = scene
        .ptr("objects")?
        .items()?
        .into_iter()
        .filter(|ob| {
            ob.string("type").as_deref() == Ok("MESH")
                && ob
                    .ptr("modifiers")
                    .and_then(|m| m.items())
                    .is_ok_and(|mods| {
                        mods.iter().any(|m| {
                            m.string("type").as_deref() == Ok("COLLISION")
                                && m.boolean("show_viewport").unwrap_or(false)
                        })
                    })
        })
        .collect();
    let start = scene.int("frame_start")?;
    scene.frame_set(start, 0.)?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let mut bodies = Colliders::read(
        objects,
        graph,
        scene.int("frame_end")?,
        &mut vec![],
        &mut vec![],
        None,
        false,
    )?;
    let mut worst = 0f64;
    let mut sum = 0f64;
    let mut count = 0u64;
    let gpu = bodies.tracks.iter().filter(|t| t.capture.is_some()).count();
    println!("colliders: {:?}", bodies.receipt);
    let mut expected: Vec<String> = serde_json::from_str(
        &std::env::var("BA_COLLIDER_FALLBACKS").unwrap_or_else(|_| "[]".into()),
    )
    .map_err(|e| e.to_string())?;
    let mut actual = bodies
        .tracks
        .iter()
        .filter(|t| t.capture.is_none())
        .map(|t| t.object.string("name"))
        .collect::<Result<Vec<_>>>()?;
    expected.sort();
    actual.sort();
    assert_eq!(actual, expected, "unexpected setup fallback");
    assert!(gpu > 0, "no GPU colliders to compare");
    for f in start..=scene.int("frame_end")? {
        if f != start {
            scene.frame_set(f, 0.)?;
        }
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        let graph = if f != start {
            bodies.sample(graph)?
        } else {
            graph
        };
        assert_eq!(
            gpu,
            bodies.tracks.iter().filter(|t| t.capture.is_some()).count(),
            "unexpected fallback at {f}"
        );
        for (track, source) in bodies.tracks.iter().zip(&bodies.sources) {
            if track.capture.is_none() || !active(track.object, graph)? {
                continue;
            }
            let evaluated = track.object.call("evaluated_get", &[graph])?;
            let world = evaluated.matrix("matrix_world")?;
            let mesh = evaluated.evaluated_mesh(graph)?;
            let coords = mesh.ptr("vertices").and_then(|v| v.floats("co", 3));
            evaluated.invoke("to_mesh_clear")?;
            let coords = coords?;
            let points = source.read_positions()?;
            assert_eq!(points.len() * 3, coords.len());
            for (&p, &q) in points.iter().zip(coords.as_chunks::<3>().0) {
                let delta =
                    f64::from(Vec3::from(p).distance(world.transform_point3(q.into()))) * 1000.;
                assert!(delta.is_finite());
                worst = worst.max(delta);
                sum += delta * delta;
                count += 1;
            }
        }
    }
    assert!(count > 0);
    println!(
        "vertices={count} max_mm={worst} rms_mm={}",
        (sum / count as f64).sqrt()
    );
    assert!(worst <= 0.001, "collider parity failed: {worst} mm");
    Ok(())
}
