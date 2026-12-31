//! Parking a session on disk and bringing it back: the scene, its identity and its snapshots.
//!
//! [`save`] writes the document's exact stream, never a `session.save`: it leaves the
//! session's filepath and dirty flag alone. [`restore`] reads that copy back as a recovery
//! read (nothing runs, the recorded filepath stays), then puts the session state back. Every
//! value is data from the file or the metadata.
//!
//! The document is its own stream, so every scene parks: there is nothing a reopen rebuilds
//! differently. Integrity is still layered. The supervisor hashes every file of a checkpoint
//! on wake, and [`restore`] verifies the content digest of the scene it *loaded* and the
//! identity the metadata records (filepath, scene, frame, view layer, object count); a part
//! that cannot be read fails the park or the restore instead of being recorded as absent.
//!
//! Storage is the caller's: `dir` is a new checkpoint epoch directory of the logical session.
//! The supervisor publishes the returned metadata as the manifest once the files are committed,
//! so a failed save leaves an unreferenced staging dir to discard.

use crate::SessionState;
use crate::state::{LoadedSource, SceneAccess};
use ba_core::dom::NativeEngine;
use crate::engine_os::durable::{now_secs, sync_dir};
use serde_json::{Map, Value, json};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The exact-scene copy inside the checkpoint dir. `meta["scene_file"]` may name another plain
/// file there, never a path.
const SCENE_FILE: &str = "scene.blend";

/// Which bytes of its linked libraries the session had read; absent when it links none.
const LIBRARIES_FILE: &str = "libraries.blrc";

/// Version of the metadata [`save`] returns and [`restore`] reads.
const FORMAT: u64 = 1;

/// What a scene reports about itself, read once before the save and once after the restore.
#[derive(Debug)]
struct Identity {
    scene: String,
    frame: i64,
    objects: i64,
    /// Empty for a scene that was never opened from or saved to a file.
    filepath: String,
    /// The active view layer of a headless session: the first of scene.view_layers. Always
    /// recorded, so a restore never loads another silently.
    view_layer: Option<String>,
    /// Camera object names, so the recorded digest is the one session.info reports.
    cameras: Vec<String>,
}

/// Write a checkpoint of the live scene into `dir` and return its metadata.
///
/// On success the directory holds scene.blend (owner-only, flushed, renamed into place) and the
/// session's snapshots, and the returned metadata records everything the fresh process must
/// verify. Everything that can refuse the park is checked before a file is written, and a park
/// that fails later takes back what it wrote: no manifest is returned and `dir` is left as it
/// was, for the caller to pin the session and report the reason.
pub fn save(
    dir: &Path,
    engine: &mut NativeEngine,
    state: &mut SessionState,
) -> Result<Value, String> {
    let mut staged = Staged {
        tmp: dir.join(format!(".{SCENE_FILE}.{}.tmp", std::process::id())),
        scene: None,
        snapshots: None,
        libraries: None,
        #[cfg(feature = "farm")]
        remote_pin: None,
    };
    let out = save_into(&mut staged, dir, engine, state);
    if out.is_err() {
        staged.discard(dir, state);
    }
    out
}

/// What a park has written into its directory so far.
struct Staged {
    tmp: PathBuf,
    /// scene.blend, once the staging file was renamed to it.
    scene: Option<PathBuf>,
    /// The manifest of the snapshot blobs copied beside it.
    snapshots: Option<Value>,
    /// The linked libraries' receipts, once started.
    libraries: Option<PathBuf>,
    /// Packed LE pinned remote scene sidecar, once committed.
    #[cfg(feature = "farm")]
    remote_pin: Option<PathBuf>,
}

impl Staged {
    /// A failed park commits nothing: every file it wrote is its own to remove.
    fn discard(&self, dir: &Path, state: &SessionState) {
        let _ = std::fs::remove_file(&self.tmp);
        if let Some(scene) = &self.scene {
            let _ = std::fs::remove_file(scene);
        }
        if let Some(libraries) = &self.libraries {
            let _ = std::fs::remove_file(libraries);
        }
        #[cfg(feature = "farm")]
        if let Some(pin) = &self.remote_pin {
            let _ = std::fs::remove_file(pin);
        }
        let blobs = dir.join(crate::state::SNAPSHOTS_DIR);
        let kept = dir.join(crate::file_rollback::STORE_DIR);
        if let Some(manifest) = &self.snapshots {
            let files = manifest["snapshots"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|row| row["file"].as_str())
                .filter(|file| crate::state::plain_file_name(file));
            for file in files {
                let blob = blobs.join(file);
                let _ = std::fs::remove_file(&blob);
                let _ = std::fs::remove_file(blob.with_extension("blrc"));
            }
            for hash in state.files.blobs() {
                let _ = std::fs::remove_file(kept.join(hash));
            }
        }
        // Only when nothing else is in them.
        let _ = std::fs::remove_dir(blobs);
        let _ = std::fs::remove_dir(kept);
    }
}

fn save_into(
    staged: &mut Staged,
    dir: &Path,
    engine: &mut NativeEngine,
    state: &mut SessionState,
) -> Result<Value, String> {
    if !dir.is_dir() {
        return Err(format!(
            "checkpoint: staging dir {} does not exist; parks write a new epoch dir",
            dir.display()
        ));
    }
    let scene_file = dir.join(SCENE_FILE);
    if scene_file.exists() {
        return Err(format!(
            "checkpoint: {} already exists; a park never overwrites a committed epoch",
            scene_file.display()
        ));
    }
    if engine.has_dirty_images() {
        return Err("checkpoint: unsaved painted image cannot be parked".to_string());
    }
    if let Some(why) = super::snapshot::undigestible(engine.document()) {
        return Err(format!("checkpoint: {why}"));
    }
    // The scratch dir this process owns dies at exit: a snapshot whose blob is not in the
    // checkpoint would be lost, so a park must not commit that checkpoint.
    let missing: Vec<&str> = state
        .snapshot_order
        .iter()
        .chain(state.snapshots.keys())
        .filter_map(|name| state.snapshots.get(name))
        .filter(|meta| !std::fs::symlink_metadata(&meta.path).is_ok_and(|file| file.is_file()))
        .map(|meta| meta.name.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if !missing.is_empty() {
        return Err(missing_blobs(&missing));
    }
    // Flush pending background .bsnow writers and embed disk-backed .bsnow and
    // BFLUID01 source metadata (BASIMSRC) plus fake-user materials before
    // reading identity, digesting, and writing scene.blend.
    crate::handlers::blood::persist_sim_sources(engine, state)
        .map_err(|e| format!("checkpoint: could not persist simulation sources: {e}"))?;
    if let Some(auto_dir) = state.auto_sim_cache_dir.as_deref()
        && let Ok(Some(persisted)) = ba_ffi::sim_persist::read_persisted_sim_sources(engine)
        && persisted
            .snow
            .iter()
            .map(|s| &s.cache_dir)
            .chain(persisted.liquids.iter().map(|l| &l.cache_dir))
            .any(|dir| Path::new(dir).starts_with(auto_dir))
    {
        state.keep_auto_sim_cache = true;
    }
    let identity = read_identity(engine)?;
    // The semantic digest complements the supervisor's file checksums. It is of the stream
    // the scene file is written from.
    let digest = digest_of(engine.document(), &identity.cameras)
        .map_err(|e| format!("checkpoint: could not digest the scene: {e}"))?;

    let started = Instant::now();
    let tmp = staged.tmp.as_path();
    let written = engine.file_save_exact(tmp).map_err(|e| {
        format!(
            "checkpoint: exact save of the scene to {} failed: {} (check free space and permissions; the session stays live)",
            tmp.display(),
            e.message
        )
    })?;
    private(tmp).map_err(|e| format!("checkpoint: could not restrict {}: {e}", tmp.display()))?;
    sync_file(tmp).map_err(|e| format!("checkpoint: could not flush {}: {e}", tmp.display()))?;
    let on_disk = std::fs::metadata(tmp)
        .map_err(|e| format!("checkpoint: could not read back {}: {e}", tmp.display()))?
        .len();
    if on_disk != written {
        return Err(format!(
            "checkpoint: {} holds {on_disk} bytes, the exact save reported {written}",
            tmp.display()
        ));
    }
    let snapshots = state.save_snapshots(dir).map_err(|e| {
        format!("checkpoint: could not move the session's snapshots into the checkpoint: {e}")
    })?;
    let snapshots = staged.snapshots.insert(snapshots).clone();
    // A blob that went missing since it was looked for.
    if let Some(pinned) = snapshots.get("pinned").and_then(Value::as_array)
        && !pinned.is_empty()
    {
        let names: Vec<&str> = pinned
            .iter()
            .filter_map(|row| row.get("name").and_then(Value::as_str))
            .collect();
        return Err(missing_blobs(&names));
    }

    ba_core::engine_abi::platform::replace_file(tmp, &scene_file)
        .map_err(|e| format!("checkpoint: could not commit {}: {e}", scene_file.display()))?;
    staged.scene = Some(scene_file);
    if let Some(bytes) = state
        .inputs
        .encode_libraries()
        .map_err(|e| format!("checkpoint: {e}"))?
    {
        let sidecar = staged.libraries.insert(dir.join(LIBRARIES_FILE));
        std::fs::write(&*sidecar, bytes)
            .and_then(|()| private(sidecar))
            .and_then(|()| sync_file(sidecar))
            .map_err(|e| format!("checkpoint: could not write {}: {e}", sidecar.display()))?;
    }
    #[cfg(feature = "farm")]
    {
        let sidecar = dir.join("remote_scene.brsp");
        if let Some(pin) = state.active_remote_scene(engine) {
            let encoded = pin
                .encode_le()
                .map_err(|e| format!("checkpoint: could not encode remote scene pin: {e}"))?;
            let tmp_pin = dir.join(format!(".remote_scene.brsp.{}.tmp", std::process::id()));
            let written = (|| -> Result<(), String> {
                std::fs::write(&tmp_pin, &encoded).map_err(|e| {
                    format!("checkpoint: could not write {}: {e}", tmp_pin.display())
                })?;
                private(&tmp_pin).map_err(|e| {
                    format!("checkpoint: could not restrict {}: {e}", tmp_pin.display())
                })?;
                sync_file(&tmp_pin).map_err(|e| {
                    format!("checkpoint: could not flush {}: {e}", tmp_pin.display())
                })?;
                ba_core::engine_abi::platform::replace_file(&tmp_pin, &sidecar).map_err(|e| {
                    format!("checkpoint: could not commit {}: {e}", sidecar.display())
                })?;
                Ok(())
            })();
            if let Err(error) = written {
                let _ = std::fs::remove_file(&tmp_pin);
                return Err(error);
            }
            staged.remote_pin = Some(sidecar);
        } else if sidecar.is_file() {
            std::fs::remove_file(&sidecar).map_err(|e| {
                format!("checkpoint: could not remove stale {}: {e}", sidecar.display())
            })?;
        }
    }
    // The rename is only durable once its directory is on disk; the caller publishes the
    // manifest after this returns.
    sync_dir(dir).map_err(|e| format!("checkpoint: could not flush {}: {e}", dir.display()))?;
    let (version, commit, date) = crate::BUILD
        .get()
        .copied()
        .unwrap_or(("unknown", "unknown", "unknown"));
    Ok(json!({
        "format": FORMAT,
        "scene_file": SCENE_FILE,
        "bytes": written,
        "digest": digest,
        "objects": identity.objects,
        // The supervisor's parking manifest reads 'file' to protect an unsaved scene from its
        // byte budget until its retention period expires.
        "file": identity.filepath,
        "dirty": state.dirty,
        "loaded_source": state.loaded_source,
        "scene_access": state.access,
        "frame": identity.frame,
        "scene": identity.scene,
        "view_layer": identity.view_layer,
        "command_count": state.command_count,
        "gpu_capable": engine.gpu_enabled(),
        "blender_version": engine.version(),
        // No library is loaded, so no patch names one.
        "lib_patch": Value::Null,
        "build": {
            "version": version,
            "commit": commit,
            "date": date,
            "lib": "",
            "lib_patch": Value::Null,
        },
        "snapshots": snapshots,
        "created_at": now_secs(),
        "elapsed_ms": (started.elapsed().as_secs_f64() * 100_000.0).round() / 100.0,
    }))
}

/// Restore a parked session from the checkpoint in `dir` into this (fresh) process.
///
/// The supervisor checks file hashes before calling this. Format, byte length, Blender version,
/// library patch and rendering capability are checked here; the copy is then opened as a
/// recovery read and the recorded state is restored and verified (filepath, scene, frame, view
/// layer, object count, and the content digest of the loaded scene), together with dirty, the
/// command count and the snapshot index. A mismatch fails the restore: the process must be shut
/// down and the checkpoint kept, never reported as the current scene.
pub fn restore(
    dir: &Path,
    meta: &Value,
    engine: &mut NativeEngine,
    state: &mut SessionState,
) -> Result<(), String> {
    let fields = fields(meta)?;
    if fields.get("format").and_then(Value::as_u64) != Some(FORMAT) {
        return Err(format!(
            "checkpoint: unsupported metadata format {:?}; this build writes {FORMAT}",
            fields.get("format")
        ));
    }
    let scene_file = checked_scene_file(fields)?;
    let path = dir.join(&scene_file);
    let expected_bytes = meta_u64(fields, "bytes")?;
    let expected = expected_identity(fields)?;
    // The whole metadata is read before anything is replaced: a record that does not parse
    // fails the restore with the engine and the scratch dir as they were.
    let dirty = meta_bool(fields, "dirty")?;
    let command_count = meta_u64(fields, "command_count")?;
    let loaded_source: Option<LoadedSource> = fields
        .get("loaded_source")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| format!("checkpoint: metadata 'loaded_source': {e}"))?
        .flatten();
    let access: SceneAccess = fields
        .get("scene_access")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| format!("checkpoint: metadata 'scene_access': {e}"))?
        .unwrap_or_default();
    check_build(fields, &engine.version())?;
    check_capability(fields, engine.gpu_enabled())?;
    let sidecar = dir.join(LIBRARIES_FILE);
    let inputs = match std::fs::read(&sidecar) {
        Ok(bytes) => crate::render_inputs::Inputs::from_libraries(&bytes)
            .map_err(|e| format!("checkpoint: {}: {e}", sidecar.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
        Err(e) => {
            return Err(format!(
                "checkpoint: could not read {}: {e}",
                sidecar.display()
            ));
        }
    };
    #[cfg(feature = "farm")]
    let remote_pin = {
        let sidecar = dir.join("remote_scene.brsp");
        if sidecar.is_file() {
            let bytes = std::fs::read(&sidecar).map_err(|e| {
                format!(
                    "checkpoint: could not read remote scene pin {}: {e}",
                    sidecar.display()
                )
            })?;
            let pin = crate::farm_abi::remote_run::RemoteScenePin::decode_le(&bytes)
                .map_err(|e| format!("checkpoint: invalid remote scene pin sidecar: {e}"))?;
            Some(pin)
        } else {
            None
        }
    };

    // The supervisor has verified the immutable file set and its checksums once under the life
    // lock. The file is not read again to verify those same bytes; the second digest measures
    // loaded state.
    let bytes = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
    if bytes != expected_bytes || bytes == 0 {
        return Err(format!(
            "checkpoint: {bytes} bytes, expected {expected_bytes}"
        ));
    }
    if !fields.get("digest").is_some_and(|d| {
        d["scene"]
            .as_str()
            .is_some_and(|v| v.len() == 16 && v.bytes().all(|b| b.is_ascii_hexdigit()))
    }) {
        return Err("checkpoint: missing or invalid content digest".into());
    }

    // The snapshot manifest must be here too; a checkpoint without it cannot restore the
    // history. It is the value save_snapshots returned, which load_snapshots takes as its meta.
    let snapshots = fields.get("snapshots").ok_or_else(|| {
        "checkpoint: metadata has no 'snapshots' manifest; the checkpoint cannot restore the session's snapshots"
            .to_string()
    })?;

    // The scene comes first and the session's state last: until the loaded scene is the one
    // the metadata records and the snapshots are in place, nothing of the session changes,
    // and a refused restore puts the engine's scene back.
    let before = engine.checkpoint();
    let loaded = load_scene(&path, fields, &expected, engine)
        // Snapshot blobs, parents, order, current, sequence and digests, back under the new
        // scratch dir: all of them, or none.
        .and_then(|()| state.load_snapshots(dir, snapshots));
    if let Err(error) = loaded {
        return Err(match engine.restore(&before) {
            Ok(()) => error,
            Err(failure) => format!(
                "{error}; the scene the process held could not be put back either: {}",
                failure.message
            ),
        });
    }

    // Everything the file cannot carry is the session's.
    state.oracle_cache = None;
    state.shot_tiles = Default::default();
    state.shutdown_requested = false;
    state.inputs = inputs;
    state.dirty = dirty;
    state.loaded_source = loaded_source;
    state.command_count = command_count;
    state.restore_access(access);
    #[cfg(feature = "farm")]
    match remote_pin {
        Some(pin) => state.set_remote_scene(engine, pin),
        None => state.clear_remote_scene(),
    }
    Ok(())
}

/// Open the checkpoint's scene in `engine` and verify it is the one the metadata records.
fn load_scene(
    path: &Path,
    fields: &Map<String, Value>,
    expected: &Identity,
    engine: &mut NativeEngine,
) -> Result<(), String> {
    // The parked bytes are the scene: a library read again from disk would renumber its
    // datablocks, or bring in edits made to it since the park.
    engine.file_open_exact(path).map_err(|e| {
        format!(
            "checkpoint: could not open {}: {}; the checkpoint stays, do not edit or discard it",
            path.display(),
            e.message
        )
    })?;
    // A copy reports the file it was taken in; enforce it, and the frame, when the recovery
    // read did not (it usually does: both are saved in the file).
    let got = read_identity(engine)?;
    if got.filepath != expected.filepath {
        restore_filepath(engine, &expected.filepath)?;
    }
    if got.frame != expected.frame {
        restore_frame(engine, expected.frame)?;
    }
    let restored = read_identity(engine)?;
    verify_identity(expected, &restored)?;
    // Hash what was actually loaded: hashing the input file here would accept a lossy read.
    verify_digest(fields, engine.document(), &restored)
}

/// Why a park that would lose snapshots is refused.
fn missing_blobs(names: &[&str]) -> String {
    format!(
        "checkpoint: {} snapshot blob(s) are missing ({}); the checkpoint would lose them, so the session stays live and must be pinned",
        names.len(),
        names.join(", ")
    )
}
fn restore_filepath(engine: &mut NativeEngine, expected: &str) -> Result<(), String> {
    engine
        .file_set_filepath((!expected.is_empty()).then_some(expected))
        .map_err(|e| {
            format!(
                "checkpoint: could not restore the .blend filepath '{expected}': {}",
                e.message
            )
        })?;
    let now = engine.file_path();
    if now != expected {
        return Err(format!(
            "checkpoint: filepath did not restore: the checkpoint records '{expected}', the worker reports '{now}'"
        ));
    }
    Ok(())
}

fn restore_frame(engine: &mut NativeEngine, expected: i64) -> Result<(), String> {
    let frame = i32::try_from(expected)
        .map_err(|_| format!("checkpoint: frame {expected} is outside Blender's frame range"))?;
    engine
        .scene_set_frame(frame)
        .map_err(|e| format!("checkpoint: could not restore frame {frame}: {}", e.message))
}

fn read_identity(engine: &NativeEngine) -> Result<Identity, String> {
    let raw = engine
        .scene_inspect_json()
        .map_err(|e| format!("checkpoint: could not inspect the scene: {}", e.message))?;
    let report: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("checkpoint: scene.inspect returned invalid JSON: {e}"))?;
    let mut identity = identity_from_inspect(&report)?;
    identity.filepath = engine.file_path();
    identity.view_layer = view_layers(engine)?.into_iter().next();
    Ok(identity)
}

/// The scene fields a checkpoint verifies, from the engine's scene.inspect report.
fn identity_from_inspect(report: &Value) -> Result<Identity, String> {
    let scene = report
        .get("scene_name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| "checkpoint: scene.inspect reported no 'scene_name'".to_string())?;
    let frame = report
        .get("frame_current")
        .and_then(Value::as_i64)
        .ok_or_else(|| "checkpoint: scene.inspect reported no 'frame_current'".to_string())?;
    let objects = report
        .get("objects_total")
        .and_then(Value::as_i64)
        .ok_or_else(|| "checkpoint: scene.inspect reported no 'objects_total'".to_string())?;
    // The report always carries the object list, empty for a scene with no objects. A missing or
    // unreadable list would drop every camera from the digest, so it fails closed.
    let rows = report
        .get("objects")
        .and_then(Value::as_array)
        .ok_or_else(|| "checkpoint: scene.inspect reported no 'objects' list".to_string())?;
    if rows.len() as i64 != objects {
        return Err("checkpoint: incomplete objects list".into());
    }
    let mut cameras = Vec::new();
    for row in rows {
        let name = row.get("name").and_then(Value::as_str).ok_or_else(|| {
            "checkpoint: scene.inspect reported an object without a name".to_string()
        })?;
        if row
            .get("type")
            .and_then(Value::as_str)
            .ok_or("checkpoint: missing object type")?
            == "CAMERA"
        {
            cameras.push(name.to_string());
        }
    }
    Ok(Identity {
        scene,
        frame,
        objects,
        filepath: String::new(),
        view_layer: None,
        cameras,
    })
}

/// `scene.view_layers` names, in order: the headless active view layer is the first. A scene
/// always has one, so an unreadable list is an error, never a checkpoint with no view layer.
fn view_layers(engine: &NativeEngine) -> Result<Vec<String>, String> {
    let raw = engine.rna_get_json("scene.view_layers").map_err(|e| {
        format!(
            "checkpoint: could not read the scene's view layers: {}",
            e.message
        )
    })?;
    let layers: Vec<String> = serde_json::from_str(&raw)
        .map_err(|e| format!("checkpoint: scene.view_layers is not a list of names: {e}"))?;
    if layers.is_empty() {
        return Err(
            "checkpoint: the scene reports no view layer; the active one cannot be recorded".into(),
        );
    }
    Ok(layers)
}

/// The manifest's recorded identity.
fn expected_identity(fields: &Map<String, Value>) -> Result<Identity, String> {
    Ok(Identity {
        scene: meta_str(fields, "scene")?.to_string(),
        frame: meta_i64(fields, "frame")?,
        objects: meta_i64(fields, "objects")?,
        filepath: meta_path(fields)?.to_string(),
        view_layer: Some(meta_str(fields, "view_layer")?.to_owned()),
        cameras: Vec::new(),
    })
}

fn verify_identity(expected: &Identity, got: &Identity) -> Result<(), String> {
    for (field, want, have) in [
        ("filepath", &expected.filepath, &got.filepath),
        ("scene", &expected.scene, &got.scene),
    ] {
        if want != have {
            return Err(format!(
                "checkpoint: restored {field} '{have}' does not match the checkpoint's '{want}'"
            ));
        }
    }
    if got.frame != expected.frame {
        return Err(format!(
            "checkpoint: restored frame {} does not match the checkpoint's {}",
            got.frame, expected.frame
        ));
    }
    if got.objects != expected.objects {
        return Err(format!(
            "checkpoint: restored scene has {} objects, the checkpoint recorded {}",
            got.objects, expected.objects
        ));
    }
    if let Some(view_layer) = &expected.view_layer
        && got.view_layer.as_deref() != Some(view_layer.as_str())
    {
        return Err(format!(
            "checkpoint: restored view layer {:?} does not match the checkpoint's '{view_layer}'",
            got.view_layer
        ));
    }
    Ok(())
}

/// The checkpoint's content digest: the scene hash `session.info digest=true` reports for the
/// same camera list, and the number of hashed datablocks.
fn digest_of(doc: &ba_data_abi::blend::Blend<'_>, cameras: &[String]) -> Result<Value, String> {
    let digest = crate::blend_digest::digest_blend_doc(doc, cameras)?;
    let cameras: Map<String, Value> = digest
        .cameras
        .iter()
        .filter(|(_, camera)| camera.isolated)
        .map(|(name, camera)| (name.clone(), json!(format!("{:016x}", camera.local))))
        .collect();
    Ok(json!({
        "scene": format!("{:016x}", digest.global),
        "cameras": cameras,
        "datablocks": digest.datablocks,
    }))
}

/// After the load, the recorded digest must describe this copy and the camera set that came
/// back with it: a mismatch means the metadata and the scene are not the same parked state.
fn verify_digest(
    fields: &Map<String, Value>,
    raw: &ba_data_abi::blend::Blend<'_>,
    got: &Identity,
) -> Result<(), String> {
    let recorded = fields.get("digest").ok_or_else(|| {
        "checkpoint: metadata has no 'digest'; the restored scene cannot be verified".to_string()
    })?;
    let computed = digest_of(raw, &got.cameras)
        .map_err(|e| format!("checkpoint: could not digest the restored scene: {e}"))?;
    if computed != *recorded {
        return Err(format!(
            "checkpoint: the restored scene's digest {computed} does not match the checkpoint's {recorded}; the copy and the metadata are not the same parked state"
        ));
    }
    Ok(())
}

/// The metadata object, either the value [`save`] returned or a manifest that stores it under
/// `"checkpoint"`.
fn fields(meta: &Value) -> Result<&Map<String, Value>, String> {
    let top = meta
        .as_object()
        .ok_or_else(|| "checkpoint: metadata is not a JSON object".to_string())?;
    if let Some(inner) = top.get("checkpoint").and_then(Value::as_object) {
        return Ok(inner);
    }
    Ok(top)
}

fn checked_scene_file(fields: &Map<String, Value>) -> Result<String, String> {
    let name = fields
        .get("scene_file")
        .and_then(Value::as_str)
        .unwrap_or(SCENE_FILE);
    if !crate::state::plain_file_name(name) {
        return Err(format!(
            "checkpoint: scene file '{name}' must be a plain file name inside the checkpoint dir"
        ));
    }
    Ok(name.to_string())
}

/// A parked session resumes only on the build it was parked with: the same Blender version, and
/// no library patch, since this process loads no library.
fn check_build(fields: &Map<String, Value>, blender: &str) -> Result<(), String> {
    let recorded = meta_str(fields, "blender_version")?;
    if recorded != blender {
        return Err(format!(
            "checkpoint: written by Blender {recorded}, this worker runs {blender}; a parked session resumes only on the build it was parked with"
        ));
    }
    if let Some(recorded_patch) = fields.get("lib_patch").and_then(Value::as_str)
        && !recorded_patch.is_empty()
    {
        return Err(format!(
            "checkpoint: written with ba lib patch {recorded_patch}, this worker has none; restore refuses a different shim"
        ));
    }
    Ok(())
}

fn check_capability(fields: &Map<String, Value>, gpu: bool) -> Result<(), String> {
    if !meta_bool(fields, "gpu_capable")? && gpu {
        return Err(
            "checkpoint: parked in a GPU-free session; this worker is GPU-capable, and automatic promotion is disabled"
                .to_string(),
        );
    }
    Ok(())
}

/// The .blend the session was parked in: `file` in the returned metadata (the supervisor's
/// parking manifest reads that key), `filepath` in an older one. Null means an unsaved scene.
fn meta_path(fields: &Map<String, Value>) -> Result<&str, String> {
    for key in ["file", "filepath"] {
        match fields.get(key) {
            Some(Value::String(path)) => return Ok(path),
            Some(Value::Null) => return Ok(""),
            Some(_) => return Err(format!("checkpoint: metadata '{key}' is not a string")),
            None => {}
        }
    }
    Err("checkpoint: metadata has no .blend file path ('file')".to_string())
}

fn meta_value<'a>(fields: &'a Map<String, Value>, key: &str) -> Result<&'a Value, String> {
    fields
        .get(key)
        .ok_or_else(|| format!("checkpoint: metadata has no '{key}'"))
}

fn meta_str<'a>(fields: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    meta_value(fields, key)?
        .as_str()
        .ok_or_else(|| format!("checkpoint: metadata '{key}' is not a string"))
}

fn meta_u64(fields: &Map<String, Value>, key: &str) -> Result<u64, String> {
    meta_value(fields, key)?
        .as_u64()
        .ok_or_else(|| format!("checkpoint: metadata '{key}' is not an unsigned integer"))
}

fn meta_i64(fields: &Map<String, Value>, key: &str) -> Result<i64, String> {
    meta_value(fields, key)?
        .as_i64()
        .ok_or_else(|| format!("checkpoint: metadata '{key}' is not an integer"))
}

fn meta_bool(fields: &Map<String, Value>, key: &str) -> Result<bool, String> {
    meta_value(fields, key)?
        .as_bool()
        .ok_or_else(|| format!("checkpoint: metadata '{key}' is not a boolean"))
}

/// Owner-only where the platform has modes; elsewhere the checkpoint dir's ACL is the guard.
#[cfg(unix)]
fn private(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
fn private(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

fn sync_file(path: &Path) -> std::io::Result<()> {
    // Windows FlushFileBuffers requires a handle opened for writing.
    File::options()
        .read(true)
        .write(cfg!(windows))
        .open(path)?
        .sync_all()
}

#[cfg(test)]
mod tests {
    use super::super::testkit::Harness;
    use super::*;
    use crate::engine_os::OwnedDir;

    /// A process that never held the parked session: a fresh engine and the session's state in a
    /// scratch dir of its own.
    fn fresh_process(root: &Path, session: &str) -> (NativeEngine, SessionState) {
        let scratch = root
            .join("scratch")
            .join(format!("{session}-{}", std::process::id()));
        let owner = OwnedDir::create(&scratch).expect("scratch dir");
        (
            NativeEngine::new().expect("engine"),
            SessionState::in_dir(session, owner),
        )
    }

    /// A session with a file, an edit past it, a frame and two snapshots, parked into `park`.
    fn parked(h: &mut Harness, park: &Path) -> Value {
        let file = h.path("scene.blend");
        h.ok("session.save", json!({"path": file}));
        h.ok("snapshot.save", json!({"name": "base", "note": "as saved"}));
        h.engine
            .rna_set_f32_array("D.objects[\"Cube\"].location", &[1.0, 2.0, 3.0])
            .unwrap();
        h.ok("snapshot.save", json!({}));
        h.engine.frame_set(7).unwrap();
        h.state.dirty = true;
        std::fs::create_dir_all(park).unwrap();
        save(park, &mut h.engine, &mut h.state).expect("park")
    }

    #[test]
    fn a_parked_session_comes_back_as_it_was() {
        let mut h = Harness::factory();
        let park = h.dir.path().join("epoch-1");
        let meta = parked(&mut h, &park);
        let bytes = h.engine.document().as_bytes().to_vec();
        let file = h.engine.file_path();

        // The on-disk layout and the metadata a supervisor publishes.
        assert_eq!(std::fs::read(park.join("scene.blend")).unwrap(), bytes);
        assert!(park.join("snapshots").join("base.blend").is_file());
        assert!(park.join("snapshots").join("snap-0001.blend").is_file());
        let leftovers: Vec<_> = std::fs::read_dir(&park)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        assert_eq!(meta["format"], 1);
        assert_eq!(meta["scene_file"], "scene.blend");
        assert_eq!(meta["bytes"], bytes.len());
        assert_eq!(meta["objects"], 3);
        assert_eq!(meta["file"], json!(file));
        assert_eq!(meta["dirty"], true);
        assert_eq!(meta["frame"], 7);
        assert_eq!(meta["scene"], "Scene");
        assert_eq!(meta["view_layer"], "ViewLayer");
        assert_eq!(meta["command_count"], 3);
        assert_eq!(meta["gpu_capable"], false);
        assert_eq!(meta["blender_version"], "5.3.0");
        assert_eq!(meta["lib_patch"], Value::Null);
        assert_eq!(meta["build"]["lib"], "");
        assert_eq!(meta["snapshots"]["order"], json!(["base", "snap-0001"]));
        assert_eq!(meta["snapshots"]["current"], "snap-0001");
        let digest = h.ok("session.info", json!({"digest": true}))["digest"].clone();
        assert_eq!(meta["digest"]["scene"], digest["scene"]);
        assert_eq!(meta["digest"]["cameras"], digest["cameras"]);
        // Parking is not a save: the session is as it was.
        assert_eq!(h.engine.file_path(), file);
        assert!(h.state.dirty);

        let session = h.state.session_id.clone();
        let snapshots = h.state.snapshots.clone();
        let (mut engine, mut state) = fresh_process(h.dir.path(), &session);
        state.shutdown_requested = true;
        state.oracle_cache = Some(json!({"built": true}));
        state.inputs.loaded(Path::new("/textures/wood.png"));
        restore(&park, &meta, &mut engine, &mut state).expect("wake");

        assert_eq!(engine.document().as_bytes(), bytes);
        assert_eq!(engine.file_path(), file);
        assert_eq!(engine.frame(), 7);
        assert!(state.dirty);
        assert_eq!(state.command_count, 3);
        assert!(!state.shutdown_requested);
        assert!(state.oracle_cache.is_none());
        assert!(state.inputs.is_empty());
        assert_eq!(state.snapshot_order, ["base", "snap-0001"]);
        assert_eq!(state.current_snapshot.as_deref(), Some("snap-0001"));
        assert_eq!(state.snapshot_seq, 1);
        for (name, parked) in &snapshots {
            let woken = &state.snapshots[name];
            assert_eq!(woken.parent, parked.parent, "{name}");
            assert_eq!(woken.note, parked.note, "{name}");
            assert_eq!(woken.bytes, parked.bytes, "{name}");
            assert_eq!(woken.objects, parked.objects, "{name}");
            assert_eq!(woken.id_digest, parked.id_digest, "{name}");
            assert!(woken.path.starts_with(&state.scratch_dir), "{name}");
            assert_eq!(
                std::fs::read(&woken.path).unwrap(),
                std::fs::read(&parked.path).unwrap(),
                "{name}"
            );
        }

        // The woken session's snapshots restore and diff as the parked one's did.
        h.engine = engine;
        h.state = state;
        let diff = h.ok("snapshot.diff", json!({"name": "base"}));
        assert_eq!(diff["objects"]["changed"], json!(["Cube"]));
        let back = h.ok("snapshot.restore", json!({"steps": -1}));
        assert_eq!(back["name"], "base");
        assert_eq!(h.engine.file_path(), file);
        assert_eq!(h.ok("snapshot.save", json!({}))["name"], "snap-0002");
    }

    #[test]
    fn an_unsaved_scene_parks_without_a_file() {
        let mut h = Harness::factory();
        h.engine.frame_set(3).unwrap();
        let park = h.dir.path().join("epoch");
        std::fs::create_dir_all(&park).unwrap();
        let meta = save(&park, &mut h.engine, &mut h.state).expect("park");
        assert_eq!(meta["file"], "");
        assert_eq!(meta["dirty"], false);
        assert_eq!(meta["snapshots"]["snapshots"], json!([]));

        // A manifest may carry the metadata under "checkpoint".
        let manifest = json!({"session": "x", "checkpoint": meta});
        let (mut engine, mut state) = fresh_process(h.dir.path(), &h.state.session_id);
        restore(&park, &manifest, &mut engine, &mut state).expect("wake");
        assert_eq!(engine.document().as_bytes(), h.engine.document().as_bytes());
        assert_eq!(engine.file_path(), "");
        assert_eq!(engine.frame(), 3);
        assert!(!state.dirty);
        assert!(state.snapshots.is_empty());
    }

    #[test]
    fn a_park_commits_nothing_it_cannot_keep() {
        let mut h = Harness::factory();
        let missing = h.dir.path().join("no-such-epoch");
        let error = save(&missing, &mut h.engine, &mut h.state).unwrap_err();
        assert!(error.contains("does not exist"), "{error}");

        let park = h.dir.path().join("epoch");
        std::fs::create_dir_all(&park).unwrap();
        h.ok("snapshot.save", json!({"name": "gone"}));
        std::fs::remove_file(&h.state.snapshots["gone"].path).unwrap();
        let error = save(&park, &mut h.engine, &mut h.state).unwrap_err();
        assert!(
            error.contains("snapshot blob(s) are missing (gone)"),
            "{error}"
        );
        let left: Vec<_> = std::fs::read_dir(&park)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_file())
            .collect();
        assert!(left.is_empty(), "no scene and no staging file: {left:?}");

        h.ok("snapshot.save", json!({"name": "gone"}));
        save(&park, &mut h.engine, &mut h.state).expect("park");
        let error = save(&park, &mut h.engine, &mut h.state).unwrap_err();
        assert!(error.contains("never overwrites"), "{error}");
    }

    #[test]
    fn a_park_that_fails_leaves_the_epoch_dir_empty() {
        let mut h = Harness::factory();
        let park = h.dir.path().join("epoch");
        std::fs::create_dir_all(&park).unwrap();
        let entries = |dir: &Path| -> Vec<std::path::PathBuf> {
            std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect()
        };
        // One snapshot whose blob is there and one whose blob is gone: neither is copied.
        h.ok("snapshot.save", json!({"name": "kept"}));
        h.ok("snapshot.save", json!({"name": "gone"}));
        std::fs::remove_file(&h.state.snapshots["gone"].path).unwrap();
        let error = save(&park, &mut h.engine, &mut h.state).unwrap_err();
        assert!(
            error.contains("snapshot blob(s) are missing (gone)"),
            "{error}"
        );
        assert!(entries(&park).is_empty(), "{:?}", entries(&park));

        // A document the digest cannot read is refused by its format, before anything is written.
        h.ok("snapshot.save", json!({"name": "gone"}));
        let scene = std::mem::replace(
            &mut h.engine,
            NativeEngine::from_bytes(&super::super::snapshot::old_format_blend(8, true)).unwrap(),
        );
        let error = save(&park, &mut h.engine, &mut h.state).unwrap_err();
        assert!(error.contains("64-bit big-endian"), "{error}");
        assert!(entries(&park).is_empty(), "{:?}", entries(&park));

        h.engine = scene;
        save(&park, &mut h.engine, &mut h.state).expect("park");
        assert!(park.join("scene.blend").is_file());
    }

    #[test]
    fn a_refused_wake_leaves_the_process_as_it_was() {
        let mut h = Harness::factory();
        let park = h.dir.path().join("epoch");
        let meta = parked(&mut h, &park);
        for (key, value, reason) in [
            (
                "digest",
                json!({"scene": "0123456789abcdef", "cameras": {}, "datablocks": 1}),
                "not the same parked state",
            ),
            ("objects", json!(9), "has 3 objects"),
            ("view_layer", json!("Other"), "view layer"),
        ] {
            let mut changed = meta.clone();
            changed[key] = value;
            let (mut engine, mut state) = fresh_process(h.dir.path(), &h.state.session_id);
            engine.frame_set(4).unwrap();
            state.dirty = true;
            state.command_count = 42;
            state.shutdown_requested = true;
            let before = engine.document().as_bytes().to_vec();
            let error = restore(&park, &changed, &mut engine, &mut state).unwrap_err();
            assert!(error.contains(reason), "{key}: {error}");
            assert_eq!(
                engine.document().as_bytes(),
                before,
                "{key}: the scene is untouched"
            );
            assert_eq!(engine.file_path(), "", "{key}");
            assert!(state.snapshots.is_empty(), "{key}");
            assert!(state.current_snapshot.is_none(), "{key}");
            assert_eq!((state.dirty, state.command_count), (true, 42), "{key}");
            assert!(state.shutdown_requested, "{key}");
            assert_eq!(
                std::fs::read_dir(&state.scratch_dir).unwrap().count(),
                0,
                "{key}: nothing was copied into the scratch dir"
            );
        }
    }
    #[test]
    fn a_wake_reads_the_whole_metadata_before_it_replaces_anything() {
        let mut h = Harness::factory();
        let park = h.dir.path().join("epoch");
        let meta = parked(&mut h, &park);
        for (key, value, reason) in [
            ("loaded_source", json!({"file": 5}), "'loaded_source'"),
            ("scene_access", json!("open"), "'scene_access'"),
            ("dirty", json!("yes"), "'dirty'"),
            ("command_count", json!(-1), "'command_count'"),
        ] {
            let mut changed = meta.clone();
            changed[key] = value;
            let (mut engine, mut state) = fresh_process(h.dir.path(), &h.state.session_id);
            let before = engine.document().as_bytes().to_vec();
            let error = restore(&park, &changed, &mut engine, &mut state).unwrap_err();
            assert!(error.contains(reason), "{key}: {error}");
            assert_eq!(
                engine.document().as_bytes(),
                before,
                "{key}: the scene is untouched"
            );
            assert_eq!(engine.file_path(), "", "{key}");
            assert!(state.snapshots.is_empty(), "{key}");
            assert_eq!(
                std::fs::read_dir(&state.scratch_dir).unwrap().count(),
                0,
                "{key}: nothing was copied into the scratch dir"
            );
        }
    }
    #[test]
    fn a_wake_refuses_a_checkpoint_that_is_not_this_sessions() {
        let mut h = Harness::factory();
        let park = h.dir.path().join("epoch");
        let meta = parked(&mut h, &park);
        let session = h.state.session_id.clone();
        let root = h.dir.path().to_path_buf();
        let wake = |meta: &Value, session: &str, gpu: bool| {
            let (mut engine, mut state) = fresh_process(&root, session);
            if gpu {
                engine = NativeEngine::init_default(true).unwrap();
            }
            restore(&park, meta, &mut engine, &mut state)
        };
        let with = |key: &str, value: Value| {
            let mut changed = meta.clone();
            changed[key] = value;
            changed
        };
        let without = |key: &str| {
            let mut changed = meta.clone();
            changed.as_object_mut().unwrap().remove(key);
            changed
        };

        assert!(wake(&meta, &session, false).is_ok());
        for (changed, reason) in [
            (with("format", json!(2)), "unsupported metadata format"),
            (with("bytes", json!(12)), "expected 12"),
            (
                with("blender_version", json!("4.5.0")),
                "written by Blender 4.5.0",
            ),
            (with("lib_patch", json!("abc123")), "ba lib patch abc123"),
            (
                with("scene_file", json!("../scene.blend")),
                "plain file name",
            ),
            (
                with("digest", json!({"scene": "nope"})),
                "invalid content digest",
            ),
            (
                with(
                    "digest",
                    json!({"scene": "0123456789abcdef", "cameras": {}, "datablocks": 1}),
                ),
                "not the same parked state",
            ),
            (with("objects", json!(9)), "has 3 objects"),
            (with("scene", json!("Other")), "restored scene 'Scene'"),
            (with("view_layer", json!("Other")), "view layer"),
            (with("dirty", json!("yes")), "'dirty' is not a boolean"),
            (without("snapshots"), "no 'snapshots' manifest"),
            (without("file"), "no .blend file path"),
            (without("gpu_capable"), "no 'gpu_capable'"),
            (json!([]), "not a JSON object"),
        ] {
            let error = wake(&changed, &session, false).unwrap_err();
            assert!(error.contains(reason), "{reason}: {error}");
        }
        let other = wake(&meta, "another-session", false).unwrap_err();
        assert!(other.contains("different session"), "{other}");
        let promoted = wake(&meta, &session, true).unwrap_err();
        assert!(promoted.contains("GPU-free session"), "{promoted}");
        // A checkpoint parked with the GPU wakes with or without one.
        let gpu_meta = with("gpu_capable", json!(true));
        assert!(wake(&gpu_meta, &session, true).is_ok());
        assert!(wake(&gpu_meta, &session, false).is_ok());

        // The frame and the file are the checkpoint's even when the copy says otherwise.
        {
            let (mut engine, mut state) = fresh_process(&root, &session);
            restore(&park, &with("frame", json!(21)), &mut engine, &mut state).expect("wake");
            assert_eq!(engine.frame(), 21);
        }
        let (mut engine, mut state) = fresh_process(&root, &session);
        let moved = h.path("moved.blend");
        restore(&park, &with("file", json!(moved)), &mut engine, &mut state).expect("wake");
        assert_eq!(engine.file_path(), moved);
    }

    /// Linked libraries come back as they were parked, not as their files are now: reading them
    /// again gives their datablocks new addresses, and edits made since the park.
    #[test]
    fn a_parked_scene_with_linked_libraries_wakes_as_it_was() {
        use ba_data_abi::blend::{Blend, Compression, linker::Mode, writer};
        let master = |width: f32| {
            let mut scene = writer::Scene::default();
            for i in 0..12 {
                let name = format!("Pine.{i:03}");
                scene.materials.push(writer::Shader {
                    name: name.clone(),
                    ..Default::default()
                });
                scene.meshes.push(writer::MeshObject {
                    name,
                    geometry: writer::Geometry {
                        positions: vec![[0., 0., 0.], [width, 0., 0.], [0., 1., 0.]],
                        edges: vec![[0, 1], [1, 2], [2, 0]],
                        face_offsets: vec![0, 3],
                        corner_verts: vec![0, 1, 2],
                        material_indices: vec![i],
                        ..Default::default()
                    },
                    ..Default::default()
                });
            }
            scene.encode(Compression::Raw).unwrap()
        };
        let mut h = Harness::factory();
        let library = h.path("pines.blend");
        let bytes = master(1.0);
        std::fs::write(&library, &bytes).unwrap();
        let source = Blend::parse(&bytes).unwrap();
        let roots: Vec<u64> = source
            .ids("OB")
            .filter(|object| object.id_name().starts_with("Pine."))
            .map(|object| object.old())
            .collect();
        assert_eq!(roots.len(), 12);
        h.engine
            .load_ids(&source, &library, &roots, Mode::Override)
            .expect("link");

        let park = h.dir.path().join("epoch");
        std::fs::create_dir_all(&park).unwrap();
        let meta = save(&park, &mut h.engine, &mut h.state).expect("park");
        let parked = h.engine.document().as_bytes().to_vec();
        let wake = |when: &str| {
            let (mut engine, mut state) = fresh_process(h.dir.path(), &h.state.session_id);
            restore(&park, &meta, &mut engine, &mut state)
                .unwrap_or_else(|error| panic!("{when}: {error}"));
            assert!(
                engine.document().as_bytes() == parked,
                "{when}: other bytes"
            );
            let cameras = read_identity(&engine).unwrap().cameras;
            assert_eq!(
                digest_of(engine.document(), &cameras).unwrap(),
                meta["digest"],
                "{when}"
            );
        };
        for _ in 0..4 {
            wake("library unchanged");
        }
        std::fs::write(&library, master(2.0)).unwrap();
        wake("library edited since the park");
        std::fs::remove_file(&library).unwrap();
        wake("library gone");
    }

    /// A library edited while its session is parked must not become the verified one.
    #[test]
    fn a_woken_session_refuses_a_library_edited_while_it_was_parked() {
        use ba_data_abi::blend::{Blend, Compression, linker::Mode, writer};
        let mut h = Harness::factory();
        let library = h.path("master.blend");
        let bytes = writer::Scene {
            meshes: vec![writer::MeshObject {
                name: "Hero".into(),
                geometry: writer::Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    edges: vec![[0, 1], [1, 2], [2, 0]],
                    face_offsets: vec![0, 3],
                    corner_verts: vec![0, 1, 2],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)
        .unwrap();
        std::fs::write(&library, &bytes).unwrap();
        let source = Blend::parse(&bytes).unwrap();
        let hero = source
            .ids("OB")
            .find(|object| object.id_name() == "Hero")
            .unwrap()
            .old();
        h.engine
            .load_ids(&source, &library, &[hero], Mode::Override)
            .expect("link");
        h.state.inputs.imported(&h.engine).unwrap();
        h.state.inputs.verify_libraries().expect("just linked");
        let receipts = h.state.inputs.library_receipts().clone();
        assert_eq!(receipts.len(), 1);

        let park = h.dir.path().join("epoch");
        std::fs::create_dir_all(&park).unwrap();
        let meta = save(&park, &mut h.engine, &mut h.state).expect("park");
        let wake = || {
            let (mut engine, mut state) = fresh_process(h.dir.path(), &h.state.session_id);
            restore(&park, &meta, &mut engine, &mut state).expect("wake");
            // What the daemon does next.
            state.inputs.imported(&engine).unwrap();
            state.inputs.refresh_libraries(&engine).unwrap();
            state.inputs.clone()
        };
        let inputs = wake();
        assert_eq!(*inputs.library_receipts(), receipts);
        inputs.verify_libraries().expect("library unchanged");

        let mut edited = bytes.clone();
        edited.push(0);
        std::fs::write(&library, edited).unwrap();
        let error = wake().verify_libraries().unwrap_err();
        assert!(error.message.contains("changed or missing"), "{error:?}");

        let sidecar = park.join(LIBRARIES_FILE);
        let whole = std::fs::read(&sidecar).unwrap();
        std::fs::write(&sidecar, &whole[..whole.len() - 1]).unwrap();
        let (mut engine, mut state) = fresh_process(h.dir.path(), &h.state.session_id);
        let error = restore(&park, &meta, &mut engine, &mut state).unwrap_err();
        assert!(error.contains("truncated library receipts"), "{error}");
    }
}
