//! Sample an inclusive timeline range on the actor using `NativeEngine`.
//! Restores the exact pre-capture checkpoint before returning (including on
//! cancellation or error) so no frame seek ever leaks.
use super::{jobs, watch};
use ba_blend::scene::ObjectType;
use ba_core::dom::NativeEngine;
use ba_protocol::watch::playback::{Layout, Range, SCHEMA};
use glam::Mat4;
use serde_json::{Value, json};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, String>;
const TOO_LARGE: &str = "playback pack too large; request a shorter range";

#[derive(Clone, Copy, PartialEq)]
struct Pose {
    matrix: Mat4,
    visible: bool,
}

struct Track {
    name: String,
    camera: bool,
    initial: Pose,
    samples: Option<Vec<Pose>>,
    lenses: Vec<[f32; 2]>,
}

fn check_cancel() -> Result<()> {
    if jobs::is_cancelled() {
        Err("playback cancelled".into())
    } else {
        Ok(())
    }
}

fn sample_poses(
    engine: &NativeEngine,
    members: &std::collections::BTreeSet<String>,
) -> BTreeMap<String, (Pose, Option<[f32; 2]>)> {
    let graph = engine.snapshot();
    let file = engine.document();
    let eval_cameras = watch::evaluated_cameras(&graph);
    let mut transforms = BTreeMap::new();
    for entity in ba_core::scene::entities(&graph) {
        if let Some(raw) = graph.bytes(entity.name)
            && let Some(name) = watch::decode_entity_name(raw)
        {
            transforms.insert(name, (watch::affine_to_mat4(&entity.transform), entity.visibility));
        }
    }
    let mut out = BTreeMap::new();
    for ob in file.ids("OB") {
        let name = ob.id_name().to_owned();
        if !members.contains(&name) {
            continue;
        }
        let kind = ObjectType::from_raw(ob.int("type") as i16);
        let vis_flag = if ob.field("visibility_flag").is_some() {
            ob.int("visibility_flag")
        } else {
            ob.int("restrictflag")
        };
        let hidden = vis_flag & (1 | 4) != 0;
        let mesh = matches!(kind, ObjectType::Mesh);
        let (matrix, entity_vis) = match transforms.get(&name) {
            Some(&(m, v)) => (m, v != 0),
            None => (
                file.object_world(ob.old())
                    .map(|m| Mat4::from_cols_array_2d(&m))
                    .unwrap_or(Mat4::IDENTITY),
                true,
            ),
        };
        let visible = !hidden && (!mesh || !matches!(ob.int("dt"), 1 | 2)) && entity_vis;
        let optics = if matches!(kind, ObjectType::Camera) {
            if let Some(cam) = eval_cameras.get(&name) {
                Some([cam.lens_mm, cam.ortho_scale])
            } else {
                ob.follow("data").map(|d| [d.float("lens"), d.float("ortho_scale")])
            }
        } else {
            None
        };
        out.insert(name, (Pose { matrix, visible }, optics));
    }
    out
}

pub fn capture(engine: &mut NativeEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let checkpoint = engine.checkpoint();
    let result = capture_inner(engine, range, revision);
    let restored = engine.restore(&checkpoint).map_err(|e| e.to_string());
    match (result, restored) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(err), _) => Err(err),
        (Ok(_), Err(err)) => Err(format!("playback restore failed: {err}")),
    }
}

fn capture_inner(engine: &mut NativeEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let scene_handle = engine.active_scene().map_err(|e| e.to_string())?;
    let (start, end, include_skin, fps, members, initial_tracks, has_skinned) = {
        let scene = engine.value(scene_handle).map_err(|e| e.to_string())?;
        let (start, end, skin) = range
            .resolve(scene.int("r.sfra") as i32, scene.int("r.efra") as i32)
            .ok_or("invalid playback range")?;
        let fps_num = f64::from(scene.int("r.frs_sec").max(1) as i32);
        let fps_base = {
            let b = f64::from(scene.float("r.frs_sec_base"));
            if b.is_finite() && b > 0.0 { b } else { 1.0 }
        };
        let file = engine.document();
        let members: std::collections::BTreeSet<String> =
            watch::collection_memberships(file, scene.ptr("master_collection"))
                .into_keys()
                .collect();
        let initial = sample_poses(engine, &members);
        let mut tracks = Vec::new();
        let mut has_skinned = false;
        for ob in file.ids("OB") {
            let name = ob.id_name().to_owned();
            if !members.contains(&name) {
                continue;
            }
            let kind = ObjectType::from_raw(ob.int("type") as i16);
            let camera = matches!(kind, ObjectType::Camera);
            let rig = matches!(kind, ObjectType::Armature);
            if skin && matches!(kind, ObjectType::Mesh) {
                for md in ob.list("modifiers") {
                    // ModifierType::Armature = 8; eModifierMode_Realtime = 1.
                    if md.int("modifier.type") == 8 && md.int("modifier.mode") & 1 != 0 {
                        has_skinned = true;
                    }
                }
            }
            let pose = initial.get(&name).map(|(p, _)| *p).unwrap_or(Pose {
                matrix: Mat4::IDENTITY,
                visible: true,
            });
            let always = camera || rig || ob.int("partype") == 4; // PARBONE = 4
            tracks.push(Track {
                name,
                camera,
                initial: pose,
                samples: always.then(Vec::new),
                lenses: Vec::new(),
            });
        }
        (start, end, skin, fps_num / fps_base, members, tracks, has_skinned)
    };
    if include_skin && has_skinned {
        return Err(
            "skinned playback packs are not yet supported on the native engine; request \
             include_skin=false"
                .into(),
        );
    }
    let mut tracks = initial_tracks;
    if tracks.len() > 32_768 {
        return Err("too many objects".into());
    }
    let frames = (end - start + 1) as usize;
    let cameras = tracks.iter().filter(|t| t.camera).count();
    let mut active = tracks.iter().filter(|t| t.samples.is_some()).count();
    let layout = |n| Layout::new(frames, n, cameras, 0, 0).ok_or(TOO_LARGE);
    layout(active)?;

    for (f, frame) in (start..=end).enumerate() {
        check_cancel()?;
        engine.scene_set_frame(frame).map_err(|e| e.to_string())?;
        let sampled = sample_poses(engine, &members);
        for t in &mut tracks {
            let (sample, optics) = sampled.get(&t.name).copied().unwrap_or((t.initial, None));
            if t.samples.is_none() && sample != t.initial {
                active += 1;
                layout(active)?;
                t.samples = Some(vec![t.initial; f]);
            }
            if let Some(v) = &mut t.samples {
                v.push(sample);
            }
            if t.camera {
                t.lenses.push(optics.unwrap_or([50.0, 6.0]));
            }
        }
    }

    let offsets = layout(active)?;
    let mut bytes = vec![0u8; offsets.bytes];
    let mut animated_objects = Vec::new();
    let mut animated_cameras = Vec::new();
    for t in tracks {
        let Some(samples) = t.samples else { continue };
        let index = animated_objects.len();
        let row = json!({"name": t.name, "index": index});
        if t.camera {
            for (f, lens) in t.lenses.into_iter().enumerate() {
                floats(
                    &mut bytes,
                    offsets.camera_lenses + (f * cameras + animated_cameras.len()) * 8,
                    lens,
                );
            }
            animated_cameras.push(row.clone());
        }
        for (f, sample) in samples.into_iter().enumerate() {
            let i = f * active + index;
            floats(&mut bytes, i * 64, sample.matrix.to_cols_array());
            bytes[offsets.visibility + i] = u8::from(sample.visible);
        }
        animated_objects.push(row);
    }
    let header = json!({
        "schema": SCHEMA,
        "scene_revision": revision,
        "frame_start": start,
        "frame_end": end,
        "frame_count": frames,
        "fps": fps,
        "include_skin": include_skin,
        "animated_objects": animated_objects,
        "animated_cameras": animated_cameras,
        "armatures": [],
        "skinned_meshes": [],
        "binary_bytes": bytes.len(),
        "offsets": offsets,
    });
    Ok((header, bytes))
}

fn floats<const N: usize>(out: &mut [u8], at: usize, values: [f32; N]) {
    for (chunk, v) in out[at..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::ResetSpec;

    #[test]
    fn capture_restores_initial_frame() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        eng.scene_set_frame(7).unwrap();
        let range = Range {
            frame_start: Some(1),
            frame_end: Some(4),
            include_skin: Some(false),
        };
        let (header, bytes) = capture(&mut eng, range, 3).unwrap();
        assert_eq!(eng.frame(), 7);
        assert_eq!(header["frame_count"], 4);
        assert_eq!(header["binary_bytes"], bytes.len());
    }

    #[test]
    fn capture_ignores_orphan_objects_and_reads_evaluated_camera_optics() {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        // Add a second object with an active ARMATURE modifier and unlink it so it is an orphan.
        let orphan_mesh = eng
            .create(ba_core::dom::Kind::Mesh, "OrphanMesh")
            .unwrap();
        let orphan = eng
            .create_object("Orphan", Some(orphan_mesh))
            .unwrap();
        eng.create_modifier(orphan, "ARMATURE", "Arm").unwrap();
        let scene = eng.active_scene().unwrap();
        let master = eng.ptr(scene, "master_collection").unwrap().unwrap();
        eng.unlink_object(master, orphan).unwrap();

        // Keyframe the active camera lens from 24mm at frame 1 to 85mm at frame 3.
        let cam_obj = eng.find(ba_core::dom::Kind::Object, "Camera").unwrap();
        let cam_data = eng.ptr(cam_obj, "data").unwrap().unwrap();
        eng.set_f64(cam_data, "lens", 24.0).unwrap();
        eng.keyframe_insert(cam_data, "lens", -1, Some(1.0))
            .unwrap();
        eng.set_f64(cam_data, "lens", 85.0).unwrap();
        eng.keyframe_insert(cam_data, "lens", -1, Some(3.0))
            .unwrap();

        let range = Range {
            frame_start: Some(1),
            frame_end: Some(3),
            include_skin: Some(true),
        };
        let (header, bytes) = capture(&mut eng, range, 1).unwrap();
        // Orphan with ARMATURE did not trip include_skin or appear in animated_objects.
        let names: Vec<&str> = header["animated_objects"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect();
        assert!(!names.contains(&"Orphan"), "{names:?}");
        let off = header["offsets"]["camera_lenses"].as_u64().unwrap() as usize;
        let lens_at = |f: usize| f32::from_le_bytes(bytes[off + f * 8..off + f * 8 + 4].try_into().unwrap());
        assert!((lens_at(0) - 24.0).abs() < 1e-2, "f1 lens={}", lens_at(0));
        assert!((lens_at(2) - 85.0).abs() < 1e-2, "f3 lens={}", lens_at(2));

        // watch::capture and render::views::capture report the evaluated lens at frame 3.
        eng.scene_set_frame(3).unwrap();
        let snap = watch::capture(&eng).unwrap();
        let watch_lens = snap.scene["camera"]["lens_mm"].as_f64().unwrap();
        assert!((watch_lens - 85.0).abs() < 1e-2, "watch lens={watch_lens}");
        let meta = crate::handlers::render::views::capture_camera(&mut eng, 3, "Camera", [64, 48])
            .unwrap();
        let meta_lens = meta["lens_mm"].as_f64().unwrap();
        assert!((meta_lens - 85.0).abs() < 1e-2, "meta lens={meta_lens}");
    }
}