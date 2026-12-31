//! The edit project's source guard on session.open and session.save: a shot is opened under
//! its edit lease (or read-only without one), a read-only or superseded scene is never saved,
//! and a save of a shot records the libraries and caches it was written against.

use super::super::NativeCommandContext;
use super::super::support::{invalid_state, validation};
use crate::state::{LoadedSource, SceneAccess};
use ba_data_abi::blend::{Blend, Value as Record};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_edit::lineage::{CheckedOut, Fluid, Inputs, Save, Scene};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const OB_MESH: i64 = 1;
const OB_POINTCLOUD: i64 = 28;
const OB_DUPLICOLLECTION: i64 = 1 << 8;

/// The last frame of Blender's timeline; a scene's frame range lies in `0..=MAX_FRAME`.
const MAX_FRAME: i64 = 1_048_574;

/// The custom properties that name an object's external fluid cache, in the order they are
/// tried.
const CACHE_PATH_KEYS: [&str; 5] = [
    "baku_fluid_sequence_dir",
    "baku_fluid_path",
    "baku_fluid_bfluid_dir",
    "baku_fluid_dir",
    "baku_fluid_sequence_path",
];

fn error(err: impl std::fmt::Display) -> CommandError {
    invalid_state(format!("Edit source: {err}")).with_hint(
        "Use session.open --path SHOT_ID or ba edit verify to check the project's sources.",
    )
}

fn checkout_error(err: anyhow::Error) -> CommandError {
    match err.downcast_ref::<CheckedOut>() {
        Some(owner) => invalid_state(format!("SCENE_CHECKED_OUT: {owner}"))
            .with_hint(owner.to_string())
            .with_details(owner.0.clone()),
        None => error(err),
    }
}

/// The file `path` names, what the project reports about it and the access the session gets.
/// A path outside an edit project is opened as it is.
pub(super) fn open(
    ctx: &NativeCommandContext<'_>,
    path: &str,
    read_only: bool,
) -> Result<(String, Value, SceneAccess), CommandError> {
    let read_only = read_only || ctx.state.render_replica;
    let Some(scene) =
        Scene::open(Path::new(path), Path::new(&ctx.engine.file_path())).map_err(error)?
    else {
        let report = if read_only {
            json!({"read_only": true})
        } else {
            Value::Null
        };
        return Ok((
            path.into(),
            report,
            SceneAccess {
                read_only,
                ..Default::default()
            },
        ));
    };
    let (report, lease) = scene
        .checkout(
            &ctx.state.session_id,
            ctx.state.access.lease.as_ref(),
            read_only,
        )
        .map_err(checkout_error)?;
    if scene.strict
        && let Some(stale) = report.get("stale_scene")
    {
        return Err(error(format!(
            "stale scene {}. Reopen {} with session.open --path {}",
            scene.path().display(),
            stale["canonical"],
            scene.shot
        ))
        .with_details(report));
    }
    let access = SceneAccess {
        lease,
        read_only: report["read_only"] == true,
        stale: report["stale_scene"]["canonical"]
            .as_str()
            .map(PathBuf::from),
    };
    Ok((
        crate::engine_os::display_path(&scene.path()),
        report,
        access,
    ))
}

/// The project's report, beside the command's own result fields.
pub(super) fn attach(result: &mut Value, report: Value) {
    if let (Some(out), Value::Object(fields)) = (result.as_object_mut(), report) {
        out.extend(fields);
    }
}

/// Remember which source the open file was read from, when the project hashed it.
pub(super) fn loaded(ctx: &mut NativeCommandContext<'_>, report: &Value) {
    let file = PathBuf::from(ctx.engine.file_path());
    ctx.state.loaded_source = report["blake3"].as_str().map(|hash| LoadedSource {
        source: file.clone(),
        file,
        hash: hash.into(),
    });
}

/// `path` as the session keeps it and writes it: absolute, relative paths resolved against
/// the working directory, with its dots folded. Nothing is looked up on disk.
pub(super) fn absolute(path: &Path) -> Result<PathBuf, CommandError> {
    std::path::absolute(path)
        .map(|path| crate::normalize_path(&path))
        .map_err(|e| validation(format!("'{}' does not name a file: {e}", path.display())))
}

/// A path as the document names it: `//` is the folder of the file `base` is in.
fn resolve(raw: &str, base: &Path) -> Option<PathBuf> {
    if raw.is_empty() {
        return None;
    }
    Some(crate::normalize_path(&match raw.strip_prefix("//") {
        Some(rest) => base.parent().unwrap_or(Path::new("")).join(rest),
        None => PathBuf::from(raw),
    }))
}

/// Every object of `collection` and of the collections under it. The walk keeps its own
/// stack: how deep a file nests its collections is the file's to say.
fn collect_objects<'a>(collection: Record<'a>, seen: &mut HashSet<u64>, out: &mut Vec<Record<'a>>) {
    let mut pending = vec![collection];
    while let Some(collection) = pending.pop() {
        if !seen.insert(collection.old()) {
            continue;
        }
        out.extend(
            collection
                .list("gobject")
                .filter_map(|link| link.follow("ob")),
        );
        pending.extend(
            collection
                .list("children")
                .filter_map(|child| child.follow("collection")),
        );
    }
}

/// The scene's frames, first to last. The bounds are the file's: outside the timeline they
/// are refused before a frame is listed.
fn scene_frames(scene: Record<'_>) -> Result<Vec<i32>, String> {
    let (start, end) = (scene.int("r.sfra"), scene.int("r.efra"));
    if !(0..=MAX_FRAME).contains(&start) || !(0..=MAX_FRAME).contains(&end) {
        return Err(format!(
            "the scene's frame range {start}..={end} is outside the timeline (0..={MAX_FRAME})"
        ));
    }
    Ok((start as i32..=end as i32).collect())
}

/// The frames an object lists in its `baku_fluid_frames`, a JSON array of integers.
fn listed_frames(raw: &str) -> Result<Vec<i32>, String> {
    serde_json::from_str(raw).map_err(|e| format!("baku_fluid_frames: {e}"))
}

fn text_property(engine: &NativeEngine, object: Handle, key: &str) -> Option<String> {
    match engine.idprop_get(object, key).ok()? {
        Value::String(text) => Some(text),
        _ => None,
    }
}

/// The libraries the document links and the fluid caches its scene plays back, as a save
/// into `path` records them in the shot's lineage.
///
/// A library packed into the document is no input. A cache is named by the custom properties
/// of a mesh or point cloud object of the scene, instanced collections included; what a linked
/// object carries stays in its library and is not read here.
fn lineage_inputs(engine: &NativeEngine, path: &Path) -> Result<Inputs, String> {
    let file: &Blend<'_> = engine.document();
    let base = path.parent().ok_or("missing scene directory")?;
    // A copy remaps library paths only in the file it writes: the live paths stay relative to
    // the file the session has open.
    let live = engine.file_path();
    let owner = if live.is_empty() {
        path
    } else {
        Path::new(&live)
    };
    let mut inputs = Inputs::default();
    for library in file.libraries() {
        if library.packed.is_none() && library.archive_parent == 0 {
            inputs.libraries.push(
                resolve(&library.path, owner)
                    .ok_or_else(|| format!("unresolved input path in '{}'", owner.display()))?,
            );
        }
    }

    let scene = engine
        .active_scene()
        .and_then(|scene| engine.value(scene))
        .map_err(|e| e.message)?;
    let handles: HashMap<u64, Handle> = engine
        .items(Kind::Object)
        .into_iter()
        .map(|handle| (handle.old(), handle))
        .collect();
    let mut collections = HashSet::new();
    let mut objects = Vec::new();
    if let Some(master) = scene.follow("master_collection") {
        collect_objects(master, &mut collections, &mut objects);
    }
    let mut seen = HashSet::new();
    while let Some(object) = objects.pop() {
        if !seen.insert(object.old()) {
            continue;
        }
        if object.int("transflag") & OB_DUPLICOLLECTION != 0
            && let Some(group) = object.follow("instance_collection")
        {
            collect_objects(group, &mut collections, &mut objects);
        }
        let kind = object.int("type");
        if !matches!(kind, OB_MESH | OB_POINTCLOUD) {
            continue;
        }
        let Some(&handle) = handles.get(&object.old()) else {
            continue;
        };
        let Some(raw) = CACHE_PATH_KEYS
            .into_iter()
            .find_map(|key| text_property(engine, handle, key).filter(|path| !path.is_empty()))
        else {
            continue;
        };
        let spray = match text_property(engine, handle, "baku_fluid_layer").as_deref() {
            Some("foam" | "spray" | "pointcloud") => true,
            Some("liquid") => false,
            None => kind == OB_POINTCLOUD,
            Some(_) => continue,
        };
        let frames = match text_property(engine, handle, "baku_fluid_frames") {
            Some(raw) => listed_frames(&raw)?,
            None => scene_frames(scene)?,
        };
        inputs.caches.push(Fluid {
            path: match raw.strip_prefix("//") {
                Some(relative) => crate::normalize_path(&base.join(relative)),
                None => base.join(raw),
            },
            frames,
            spray,
        });
    }
    Ok(inputs)
}

/// The source the open file was read from and its hash, when the project recorded one.
fn active(ctx: &NativeCommandContext<'_>) -> (PathBuf, Option<String>) {
    let file = PathBuf::from(ctx.engine.file_path());
    match ctx.state.loaded_source.as_ref().filter(|s| s.file == file) {
        Some(source) => (source.source.clone(), Some(source.hash.clone())),
        None => (file, None),
    }
}

/// Whether the session may write `path`, and for a shot of an edit project the save it
/// reserved and the file it writes.
pub(super) fn before_save(
    ctx: &NativeCommandContext<'_>,
    path: &Path,
) -> Result<Option<(Save, PathBuf)>, CommandError> {
    if let Some(canonical) = &ctx.state.access.stale {
        return Err(error(format!(
            "stale scene: reopen {} before saving",
            canonical.display()
        )));
    }
    if ctx.state.access.read_only {
        return Err(error("read_only session: reopen for editing before saving"));
    }
    if ctx.state.staging_save {
        return Ok(None);
    }
    let Some(scene) = Scene::find(path).map_err(error)? else {
        return Ok(None);
    };
    let dest = scene.path();
    // What the scene depends on is read before the shot is reserved in its project.
    let inputs = lineage_inputs(ctx.engine, &dest).map_err(error)?;
    let (origin, hash) = active(ctx);
    let save = scene
        .begin_save_for(
            &origin,
            hash.as_deref(),
            &ctx.state.session_id,
            ctx.state.access.lease.as_ref(),
        )
        .map_err(checkout_error)?;
    save.validate(&inputs).map_err(error)?;
    Ok(Some((save, dest)))
}

/// The session's access after the file was written, and for a shot its lineage.
pub(super) fn saved(
    ctx: &mut NativeCommandContext<'_>,
    save: Option<(Save, PathBuf)>,
    copy: bool,
    result: &mut Value,
) {
    let Some((save, path)) = save else {
        if !copy && !ctx.state.staging_save {
            ctx.state.loaded_source = None;
            ctx.state.access = SceneAccess::default();
        }
        return;
    };
    // The .blend is already committed. The save itself is never reported as rolled back when
    // publishing the independent sidecar failed.
    if !copy {
        ctx.state.access.lease = Some(save.checkout.clone());
    }
    match lineage_inputs(ctx.engine, &path)
        .and_then(|refs| save.publish_as(&refs, copy).map_err(|e| format!("{e:#}")))
    {
        Ok(report) => {
            if !copy {
                loaded(ctx, &report);
                if let Some(source) = &mut ctx.state.loaded_source {
                    source.source = path;
                }
            }
            attach(result, report);
        }
        Err(e) => {
            result["source_warnings"] = json!([{"reason": "lineage_not_recorded", "detail": e}]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::testkit::Harness;
    use super::*;
    use ba_core::engine_abi::ErrorCode;

    /// Frame ranges no scene of Blender's holds.
    const CRAFTED_RANGES: [(i32, i32); 4] = [
        (-5, 10),
        (0, 2_000_000),
        (i32::MIN, i32::MAX),
        (i32::MAX, i32::MIN),
    ];

    /// An edit project in the harness's directory, and its root.
    fn project(h: &Harness) -> PathBuf {
        let root = h.dir.path().canonicalize().unwrap().join("film");
        std::fs::create_dir_all(&root).unwrap();
        let project = ba_edit::Project::open(&root).unwrap();
        project.init(ba_edit::Timeline::default()).unwrap();
        project.directory().to_path_buf()
    }

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn a_shot_is_saved_under_its_lease_and_recorded() {
        let mut h = Harness::factory();
        let root = project(&h);
        let shot = root.join("shots/s01/shot.blend");
        let saved = h.ok("session.save", json!({"path": text(&shot)}));
        assert_eq!(saved["path"], json!(text(&shot)));
        assert!(shot.is_file());
        assert!(saved.get("source_warnings").is_none(), "{saved}");
        let hash = saved["blake3"]
            .as_str()
            .expect("the lineage report")
            .to_string();
        assert_eq!(h.engine.file_path(), text(&shot));
        assert!(h.state.access.lease.is_some(), "the save holds the shot");
        let source = h.state.loaded_source.clone().expect("the recorded source");
        assert_eq!(source.hash, hash);
        assert_eq!(source.source, shot);
        assert!(!h.state.dirty);

        // An edit saves again over the recorded source, and the record follows.
        h.engine
            .rna_set_f32_array("D.objects[\"Cube\"].location", &[1.0, 0.0, 0.0])
            .unwrap();
        let again = h.ok("session.save", json!({"path": text(&shot)}));
        assert_ne!(again["blake3"], json!(hash));
        assert_eq!(
            h.state.loaded_source.as_ref().map(|s| s.hash.clone()),
            again["blake3"].as_str().map(str::to_string)
        );

        // A copy inside the shot is recorded too and leaves the session on its file.
        let take = root.join("shots/s01/versions/take.blend");
        let copy = h.ok("session.save", json!({"path": text(&take), "copy": true}));
        assert!(take.is_file());
        assert!(copy.get("source_warnings").is_none(), "{copy}");
        assert_eq!(h.engine.file_path(), text(&shot));
        assert_eq!(
            h.state.loaded_source.as_ref().map(|s| s.hash.clone()),
            again["blake3"].as_str().map(str::to_string)
        );

        // Another session reads the shot but cannot take or save it while this one holds it.
        let mut other = Harness::empty();
        let taken = other.err("session.open", json!({"path": text(&shot)}));
        assert_eq!(taken.code, ErrorCode::InvalidState);
        assert!(
            taken.message.starts_with("SCENE_CHECKED_OUT"),
            "{}",
            taken.message
        );
        let opened = other.ok(
            "session.open",
            json!({"path": text(&shot), "read_only": true}),
        );
        assert_eq!(opened["read_only"], true, "{opened}");
        let refused = other.err("session.save", json!({"path": text(&shot)}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        // Once this session lets go, the other one opens it for editing and saves.
        h.ok("session.shutdown", json!({}));
        let opened = other.ok("session.open", json!({"path": text(&shot)}));
        assert!(opened.get("read_only").is_none(), "{opened}");
        other.ok("session.save", json!({"path": text(&shot)}));
    }

    #[test]
    fn a_superseded_shot_is_not_saved_over() {
        let mut h = Harness::factory();
        let root = project(&h);
        let shot = root.join("shots/s01/shot.blend");
        h.ok("session.save", json!({"path": text(&shot)}));
        let before = std::fs::read(&shot).unwrap();
        // A scene that was never the shot's cannot replace it.
        let mut other = Harness::factory();
        let refused = other.err("session.save", json!({"path": text(&shot)}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        assert_eq!(std::fs::read(&shot).unwrap(), before);
        assert_eq!(other.engine.file_path(), "");
    }

    #[test]
    fn a_shots_libraries_must_be_the_projects() {
        let mut h = Harness::factory();
        let root = project(&h);
        // One master inside the project, one outside it.
        let inside = root.join("assets/hero.blend");
        let outside = h.dir.path().canonicalize().unwrap().join("elsewhere.blend");
        for master in [&inside, &outside] {
            h.ok("session.save", json!({"path": text(master), "copy": true}));
        }
        let shot = root.join("shots/s01/shot.blend");
        h.ok("session.reset", json!({}));
        h.ok("session.save", json!({"path": text(&shot)}));

        let link = |h: &mut Harness, master: &Path| {
            h.engine
                .library_json(
                    "load",
                    &json!({"path": text(master), "link": true, "datablocks": {"objects": ["Cube"]}})
                        .to_string(),
                )
                .expect("link the master")
        };
        link(&mut h, &inside);
        let inputs = lineage_inputs(&h.engine, &shot).unwrap();
        assert_eq!(inputs.libraries.as_slice(), std::slice::from_ref(&inside));
        let saved = h.ok("session.save", json!({"path": text(&shot)}));
        assert!(saved.get("source_warnings").is_none(), "{saved}");

        link(&mut h, &outside);
        let inputs = lineage_inputs(&h.engine, &shot).unwrap();
        assert!(
            inputs.libraries.contains(&outside),
            "{:?}",
            inputs.libraries
        );
        let before = std::fs::read(&shot).unwrap();
        let refused = h.err("session.save", json!({"path": text(&shot)}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        assert!(
            refused.message.starts_with("Edit source:"),
            "{}",
            refused.message
        );
        assert_eq!(
            std::fs::read(&shot).unwrap(),
            before,
            "a refused save writes nothing"
        );
    }

    /// The engine on a copy of its document with the scene's frame range overwritten, as a
    /// file from elsewhere may hold it.
    fn with_frame_range(engine: &NativeEngine, start: i32, end: i32) -> NativeEngine {
        let document = engine.document();
        let scene = engine.value(engine.active_scene().unwrap()).unwrap();
        let block = document.block(scene.old()).unwrap().start;
        let mut bytes = document.as_bytes().to_vec();
        for (field, frame) in [("r.sfra", start), ("r.efra", end)] {
            let at = block + scene.field(field).unwrap().offset();
            bytes[at..at + 4].copy_from_slice(&frame.to_le_bytes());
        }
        NativeEngine::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn listed_frames_are_read_whole() {
        let mut h = Harness::factory();
        let shot = Path::new("/film/shots/s01/shot.blend");
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        let mesh = h.engine.create(Kind::Mesh, "More").unwrap();
        let more = h.engine.create_object("More", Some(mesh)).unwrap();
        for object in [cube, more] {
            h.engine
                .idprop_set(object, "baku_fluid_dir", json!("//sim"))
                .unwrap();
        }
        // A long list, indented, and an empty one written with spaces.
        let frames: Vec<i32> = (0..200_000).collect();
        let indented = serde_json::to_string_pretty(&frames)
            .unwrap()
            .replace("\n  ", "\n        ");
        h.engine
            .idprop_set(cube, "baku_fluid_frames", json!(indented))
            .unwrap();
        h.engine
            .idprop_set(
                more,
                "baku_fluid_frames",
                json!(format!("[{}]", " ".repeat(200_000))),
            )
            .unwrap();
        let caches = lineage_inputs(&h.engine, shot).unwrap().caches;
        let mut counts: Vec<usize> = caches.iter().map(|cache| cache.frames.len()).collect();
        counts.sort();
        assert_eq!(counts, [0, 200_000]);

        // Every cache keeps its own list, however many the scene has in all.
        h.engine
            .idprop_set(
                more,
                "baku_fluid_frames",
                json!(serde_json::to_string(&frames).unwrap()),
            )
            .unwrap();
        let caches = lineage_inputs(&h.engine, shot).unwrap().caches;
        assert!(caches.iter().all(|cache| cache.frames == frames));
    }

    #[test]
    fn cache_frames_follow_the_timeline() {
        let mut h = Harness::factory();
        let shot = Path::new("/film/shots/s01/shot.blend");
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine
            .idprop_set(cube, "baku_fluid_dir", json!("//sim"))
            .unwrap();

        // A frame range outside the timeline is not listed.
        for (start, end) in CRAFTED_RANGES {
            let crafted = with_frame_range(&h.engine, start, end);
            let error = lineage_inputs(&crafted, shot).expect_err("off the timeline");
            assert!(error.contains("frame"), "{start}..={end}: {error}");
        }
        // A reversed range plays nothing back; the whole timeline is read as it is.
        let reversed = with_frame_range(&h.engine, 10, 2);
        assert!(
            lineage_inputs(&reversed, shot).unwrap().caches[0]
                .frames
                .is_empty()
        );
        let whole = with_frame_range(&h.engine, 0, MAX_FRAME as i32);
        let frames = &lineage_inputs(&whole, shot).unwrap().caches[0].frames;
        assert_eq!(
            (frames.len(), frames[0], frames[frames.len() - 1]),
            (MAX_FRAME as usize + 1, 0, MAX_FRAME as i32)
        );
    }

    #[test]
    fn a_shot_with_a_cache_range_off_the_timeline_is_not_saved() {
        let mut h = Harness::factory();
        let root = project(&h);
        let shot = root.join("shots/s01/shot.blend");
        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine
            .idprop_set(cube, "baku_fluid_dir", json!("//sim"))
            .unwrap();
        h.engine = with_frame_range(&h.engine, 0, 2_000_000);
        let refused = h.err("session.save", json!({"path": text(&shot)}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        assert!(
            refused.message.starts_with("Edit source:"),
            "{}",
            refused.message
        );
        assert!(!shot.exists(), "a refused save writes nothing");
    }
    #[test]
    fn fluid_caches_are_read_from_the_scenes_objects() {
        let mut h = Harness::factory();
        let shot = Path::new("/film/shots/s01/shot.blend");
        assert!(lineage_inputs(&h.engine, shot).unwrap().caches.is_empty());

        let cube = h.engine.find(Kind::Object, "Cube").unwrap();
        h.engine
            .idprop_set(cube, "baku_fluid_dir", json!("//caches/../sim"))
            .unwrap();
        let camera = h.engine.find(Kind::Object, "Camera").unwrap();
        h.engine
            .idprop_set(camera, "baku_fluid_dir", json!("//ignored"))
            .unwrap();
        let scene = h.engine.active_scene().unwrap();
        h.engine.set_json(scene, "frame_start", json!(3)).unwrap();
        h.engine.set_json(scene, "frame_end", json!(5)).unwrap();
        let caches = lineage_inputs(&h.engine, shot).unwrap().caches;
        assert_eq!(
            caches.len(),
            1,
            "only meshes and point clouds play a cache back"
        );
        assert_eq!(caches[0].path, Path::new("/film/shots/s01/sim"));
        assert_eq!(caches[0].frames, [3, 4, 5]);
        assert!(!caches[0].spray);

        h.engine
            .idprop_set(cube, "baku_fluid_layer", json!("foam"))
            .unwrap();
        h.engine
            .idprop_set(cube, "baku_fluid_frames", json!("[7, 9]"))
            .unwrap();
        h.engine
            .idprop_set(cube, "baku_fluid_path", json!("abs/foam"))
            .unwrap();
        let caches = lineage_inputs(&h.engine, shot).unwrap().caches;
        assert_eq!(caches[0].path, Path::new("/film/shots/s01/abs/foam"));
        assert_eq!(caches[0].frames, [7, 9]);
        assert!(caches[0].spray);

        h.engine
            .idprop_set(cube, "baku_fluid_frames", json!("seven"))
            .unwrap();
        let error = lineage_inputs(&h.engine, shot).unwrap_err();
        assert!(error.starts_with("baku_fluid_frames"), "{error}");
        // A layer this build does not know is not a cache of the scene.
        h.engine
            .idprop_set(cube, "baku_fluid_layer", json!("mist"))
            .unwrap();
        assert!(lineage_inputs(&h.engine, shot).unwrap().caches.is_empty());
    }

    #[test]
    fn paths_resolve_against_the_file_that_names_them() {
        let base = Path::new("/film/shots/s01/shot.blend");
        assert_eq!(
            resolve("//../../assets/hero.blend", base),
            Some("/film/assets/hero.blend".into())
        );
        assert_eq!(
            resolve("/abs/hero.blend", base),
            Some("/abs/hero.blend".into())
        );
        assert_eq!(resolve("", base), None);
    }
}
