//! snapshot.save, snapshot.restore and snapshot.diff: checkpoints in the session's scratch dir,
//! undo and scene diff.
//!
//! A snapshot is the document's exact stream, written beside the session's other scratch files,
//! so every snapshot is a complete scene. Each datablock in it is hashed once
//! (`crate::blend_digest`) and kept with the snapshot, so snapshot.diff only hashes the live
//! document.

use super::support::{elapsed_ms, i64_param, invalid_state, not_found, shim, validation};
use super::{NativeCommandContext, NativeRegistry};
use crate::SessionState;
use crate::blend_digest::{IdDigest, IdDigestCategory, diff_id_digests, digest_blend_ids_doc};
use crate::state::{SceneAccess, SnapshotMeta};
use ba_data_abi::blend::{Blend, Endian};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Datablock kinds other than objects and materials that snapshot.diff reports, in order.
const OTHER_KINDS: [&str; 10] = [
    "scenes",
    "lights",
    "cameras",
    "meshes",
    "actions",
    "worlds",
    "collections",
    "armatures",
    "node_trees",
    "other",
];

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// RFC 3339 UTC timestamp of seconds since the Unix epoch.
pub(crate) fn iso_utc(epoch: f64) -> String {
    let secs = epoch.floor() as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year,
        month,
        day,
        sod / 3_600,
        (sod % 3_600) / 60,
        sod % 60
    )
}

/// Howard Hinnant's civil_from_days (days since 1970-01-01 -> Y/M/D).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = year + i64::from(month <= 2);
    (year, month as u32, day as u32)
}

/// Filesystem-safe file stem: keeps ASCII alphanumerics, '.', '_', '-' and collapses everything
/// else into single underscores.
fn safe_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut last_was_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            out.push(ch);
            last_was_sep = false;
        } else if !last_was_sep {
            out.push('_');
            last_was_sep = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '_');
    if trimmed.is_empty() {
        "snap".to_string()
    } else {
        trimmed.to_string()
    }
}

/// The next free snap-NNNN and the counter it leaves, which the caller stores once the
/// snapshot exists. The counter may come from a restored session's manifest: at its end there
/// is no next name, rather than a wrapped one.
fn next_auto_name(state: &SessionState) -> Result<(u64, String), CommandError> {
    let mut seq = state.snapshot_seq;
    loop {
        seq = seq.checked_add(1).ok_or_else(|| {
            invalid_state("This session has no automatic snapshot name left")
                .with_hint("Pass name to snapshot.save.")
        })?;
        let candidate = format!("snap-{seq:04}");
        if !state.snapshots.contains_key(&candidate) {
            return Ok((seq, candidate));
        }
    }
}

/// Why the document cannot be digested, when it is in a format only older Blenders wrote:
/// the digest reads 64-bit little-endian files.
pub(crate) fn undigestible(file: &Blend<'_>) -> Option<String> {
    let header = file.header();
    if header.pointer_size == 8 && header.endian == Endian::Little {
        return None;
    }
    Some(format!(
        "The open scene is a {}-bit {}-endian .blend (Blender {}.{:02}); snapshots, digests and checkpoints read 64-bit little-endian files only",
        header.pointer_size * 8,
        if header.endian == Endian::Little {
            "little"
        } else {
            "big"
        },
        header.version / 100,
        header.version % 100
    ))
}

/// The scene can be digested, or the state error that names its format.
pub(crate) fn require_digestible(engine: &NativeEngine) -> Result<(), CommandError> {
    match undigestible(engine.document()) {
        None => Ok(()),
        Some(why) => Err(invalid_state(why).with_hint(
            "Open the file in a current Blender, save it there and open the file it wrote.",
        )),
    }
}

fn snapshot_not_found(state: &SessionState, name: &str) -> CommandError {
    let available: Vec<&String> = state
        .snapshot_order
        .iter()
        .rev()
        .take(50)
        .filter(|n| state.snapshots.contains_key(*n))
        .collect();
    not_found(format!("Snapshot '{name}' not found"))
        .with_hint("Run session.info to see available snapshots, or snapshot.save to create one; snapshot.restore steps=-1 steps back one snapshot.")
        .with_details(json!({"name": name, "available": available}))
}

/// The params are valid but the session has no current snapshot to default to: a state error,
/// not a params error.
fn no_current_snapshot(state: &SessionState, message: &str) -> CommandError {
    invalid_state(message)
        .with_hint("Save a snapshot first with snapshot.save, or pass name.")
        .with_details(json!({
            "current_snapshot": Value::Null,
            "snapshots": state.snapshot_order,
        }))
}

fn require_snapshot<'a>(
    state: &'a SessionState,
    name: &str,
) -> Result<&'a SnapshotMeta, CommandError> {
    state
        .snapshots
        .get(name)
        .ok_or_else(|| snapshot_not_found(state, name))
}

fn object_count(ids: &IdDigest) -> usize {
    ids.keys().filter(|(code, _, _)| code == "OB").count()
}

/// The snapshot one step back: the parent, else the one created before it.
fn find_previous(state: &SessionState, current: Option<&str>) -> Option<String> {
    if let Some(current) = current
        && let Some(meta) = state.snapshots.get(current)
        && let Some(parent) = meta.parent.as_deref()
        && state.snapshots.contains_key(parent)
    {
        return Some(parent.to_string());
    }
    let order = &state.snapshot_order;
    let before = match current.and_then(|c| order.iter().position(|n| n == c)) {
        Some(index) => &order[..index],
        None => &order[..],
    };
    before
        .iter()
        .rev()
        .find(|name| Some(name.as_str()) != current && state.snapshots.contains_key(*name))
        .cloned()
}

fn walk_back(state: &SessionState, steps: i64) -> Result<String, CommandError> {
    let steps = steps.max(1);
    let mut cursor = match state.current_snapshot.as_ref() {
        Some(current) => current.clone(),
        None => {
            let newest = state.snapshot_order.last().cloned().ok_or_else(|| {
                not_found("No previous snapshot to undo to")
                    .with_hint("Create a checkpoint with snapshot.save before making changes.")
            })?;
            if steps == 1 {
                return Ok(newest);
            }
            newest
        }
    };
    let remaining = if state.current_snapshot.is_some() {
        steps
    } else {
        steps - 1
    };
    for _ in 0..remaining {
        cursor = find_previous(state, Some(&cursor)).ok_or_else(|| {
            not_found("No previous snapshot to undo to")
                .with_hint("Create more checkpoints with snapshot.save.")
                .with_details(json!({"current_snapshot": state.current_snapshot, "steps": steps}))
        })?;
    }
    Ok(cursor)
}

/// The snapshot a request names, trimmed; None when it names none. A name that is not text
/// is refused rather than read as none.
fn trimmed_name(params: &Value) -> Result<Option<&str>, CommandError> {
    match params.get("name").filter(|name| !name.is_null()) {
        None => Ok(None),
        Some(name) => name
            .as_str()
            .map(|name| Some(name.trim()).filter(|name| !name.is_empty()))
            .ok_or_else(|| validation("'name' must be a string")),
    }
}

fn save(
    engine: &NativeEngine,
    state: &mut SessionState,
    params: &Value,
) -> Result<Value, CommandError> {
    let requested = trimmed_name(params)?;
    if params.get("name").and_then(Value::as_str).is_some() && requested.is_none() {
        return Err(validation("Snapshot name must not be empty")
            .with_hint("Omit 'name' for an auto-generated snap-NNNN, or pass a non-empty name."));
    }
    // Nothing on disk and nothing of the session changes until the snapshot is whole: the
    // name is only chosen here, and the scene is digested before its file is written.
    let (next_seq, name) = match requested {
        Some(name) => (None, name.to_string()),
        None => {
            let (seq, name) = next_auto_name(state)?;
            (Some(seq), name)
        }
    };
    let note = params
        .get("note")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let path = state
        .scratch_dir
        .join(format!("{}.blend", safe_filename(&name)));
    if let Some((other, _)) = state
        .snapshots
        .iter()
        .find(|(other_name, meta)| *other_name != &name && meta.path == path)
    {
        return Err(validation(format!(
            "Snapshot name '{name}' maps to the same file as existing snapshot '{other}'"
        ))
        .with_hint(
            "Choose a more distinct name (ASCII letters, digits, '.', '_' and '-' are kept).",
        )
        .with_details(json!({"name": name, "conflict": other, "path": path.to_string_lossy()})));
    }

    let (parent, existing_created_at) = match state.snapshots.get(&name) {
        Some(existing) => (existing.parent.clone(), Some(existing.created_at)),
        None => (state.current_snapshot.clone(), None),
    };

    let started = Instant::now();
    require_digestible(engine)?;
    let id_digest = digest_blend_ids_doc(engine.document()).map_err(|message| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not digest the scene for snapshot '{name}': {message}"),
        )
    })?;
    // The write replaces a snapshot of the same name in one step, or leaves it as it was.
    let bytes = engine.file_save_exact(&path).map_err(|e| {
        shim(e).with_hint(format!(
            "Snapshots are written to {}. Check free space and permissions there (the runtime folder's scratch dir; set BAKU_RUNTIME_DIR to move it).",
            state.scratch_dir.display()
        ))
    })?;
    let receipts_path = path.with_extension("blrc");
    match state.inputs.encode_libraries() {
        Ok(Some(receipts)) => {
            std::fs::write(&receipts_path, receipts).map_err(|e| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Could not write snapshot library receipts for '{name}': {e}"),
                )
            })?;
        }
        Ok(None) => {
            let _ = std::fs::remove_file(&receipts_path);
        }
        Err(message) => {
            return Err(CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not record snapshot library receipts for '{name}': {message}"),
            ));
        }
    }
    let save_ms = elapsed_ms(started);
    let objects = object_count(&id_digest);
    // Re-saving an existing name overwrites in place and keeps its slot in
    // snapshot_order, so keep its original creation timestamp as well.
    let created_at = existing_created_at.unwrap_or_else(now_epoch);

    state.snapshots.insert(
        name.clone(),
        SnapshotMeta {
            name: name.clone(),
            path: path.clone(),
            parent: parent.clone(),
            note: note.clone(),
            created_at,
            bytes,
            objects,
            loaded_source: state.loaded_source.clone(),
            // A snapshot retains policy, never ownership of an inactive shot.
            access: SceneAccess {
                read_only: state.access.read_only,
                stale: state.access.stale.clone(),
                lease: None,
            },
            id_digest,
            file_seq: state.files.next_seq(),
        },
    );
    // A snapshot replaced under its name may have been the oldest restore point for files.
    state.forget_files();
    if !state.snapshot_order.contains(&name) {
        state.snapshot_order.push(name.clone());
    }
    state.current_snapshot = Some(name.clone());

    if let Some(seq) = next_seq {
        state.snapshot_seq = seq;
    }

    Ok(json!({
        "name": name,
        "path": path.to_string_lossy(),
        "parent": parent,
        "note": if note.is_empty() { Value::Null } else { json!(note) },
        "created_at": iso_utc(created_at),
        "bytes": bytes,
        "object_count": objects,
        "elapsed_ms": save_ms,
    }))
}

fn restore_to(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    name: &str,
    file_cap: u64,
) -> Result<Value, CommandError> {
    let (path, exists, file_seq, access) = {
        let meta = require_snapshot(state, name)?;
        (
            meta.path.clone(),
            meta.path.is_file(),
            meta.file_seq,
            meta.access.clone(),
        )
    };
    if !exists {
        return Err(
            not_found(format!("Snapshot file for '{name}' is missing on disk"))
                .with_hint("Delete the stale entry and save a fresh snapshot.")
                .with_details(json!({"name": name, "path": path.to_string_lossy()})),
        );
    }

    // The .blend the session has open, not the snapshot copy it opens to restore the scene.
    let prev_fp = engine.file_path();
    // The files written since the snapshot: decided (and their current bytes kept, refusing
    // inside an atomic run when they cannot be) before anything changes; written back only once
    // the snapshot opened. New files stay: a restore is a scene undo, not a delete.
    let refuse = state.file_run.is_some();
    let plan = state.plan_files(file_seq, file_cap, false, refuse)?;

    let receipts_path = path.with_extension("blrc");
    let restored_inputs = match std::fs::read(&receipts_path) {
        Ok(bytes) => crate::render_inputs::Inputs::from_libraries(&bytes).map_err(|message| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not read snapshot library receipts for '{name}': {message}"),
            )
            .with_hint("The snapshot library receipts may be corrupt; save a fresh checkpoint.")
        })?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Default::default(),
        Err(err) => {
            return Err(CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not read snapshot library receipts for '{name}': {err}"),
            ));
        }
    };

    let started = Instant::now();
    // Restore the exact stream file_save_exact wrote instead of reloading linked libraries from
    // disk, so snapshot.diff against the restored snapshot stays empty and disk edits stay gated
    // by the saved library receipts.
    let objects = engine.file_open_exact(&path).map_err(|e| {
        shim(e).with_hint("The snapshot .blend may be corrupt; save a fresh checkpoint.")
    })?;
    engine.stop_renderer();
    crate::render_executor::reset();
    // A copy of a scene without a file reports the path it recorded; the session keeps its own
    // (empty when it has none).
    engine
        .file_set_filepath((!prev_fp.is_empty()).then_some(prev_fp.as_str()))
        .map_err(|e| {
            shim(e).with_hint(
                "The scene was restored from the snapshot, but the session's own .blend path could not be put back; save the session before rendering or opening another file.",
            )
        })?;
    state.loaded_source = state
        .snapshots
        .get(name)
        .and_then(|s| s.loaded_source.clone());
    if let Some(source) = &mut state.loaded_source {
        source.file = prev_fp.clone().into();
    }
    state.restore_access(access);

    state.metal_tile_cap = None;
    state.replica_sync = None;
    #[cfg(feature = "farm")]
    state.clear_remote_scene();
    // What the replaced scene read from disk is not what the snapshot's scene reads;
    // keep only the linked-library receipts stamped when this snapshot was saved.
    state.inputs = restored_inputs;
    state.current_snapshot = Some(name.to_string());
    state.dirty = false;
    // The snapshot was opened while the files written since were still on disk: once they
    // are put back, what the scene reads from them is read again.
    let files = state.apply_files(plan);
    let evaluated = if files.changed_paths().is_empty() {
        Ok(())
    } else {
        engine.depsgraph_update()
    };
    let restore_ms = elapsed_ms(started);
    if let Err(error) = evaluated {
        // The scene and the files are the snapshot's and stay: only what the scene shows of
        // the files is stale, so the restore is not rolled back.
        crate::set_dirty_override(Some(false));
        return Err(shim(error)
            .with_hint(
                "The snapshot and its files are restored, but the scene could not be evaluated against the restored files; restore the snapshot again.",
            )
            .with_details(json!({"committed": true, "name": name, "files": files.to_json()})));
    }

    let mut out = json!({
        "name": name,
        "object_count": objects,
        "elapsed_ms": restore_ms,
    });
    if state.access.read_only {
        out["read_only"] = json!(true);
    }
    if !files.is_empty() {
        out["files"] = files.to_json();
    }
    Ok(out)
}

fn restore(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    params: &Value,
    file_cap: u64,
) -> Result<Value, CommandError> {
    let name = trimmed_name(params)?;
    let steps = match params.get("steps").filter(|steps| !steps.is_null()) {
        None => None,
        Some(_) => Some(
            i64_param(params, "steps")
                .filter(|steps| (-100..=-1).contains(steps))
                .ok_or_else(|| {
                    validation("'steps' must be an integer between -100 and -1").with_hint(
                        "steps=-1 steps back one snapshot; name restores a snapshot by name.",
                    )
                })?,
        ),
    };
    if name.is_some() && steps.is_some() {
        return Err(validation("Pass either 'name' or 'steps', not both")
            .with_hint("name restores that snapshot; steps=-1 steps back one snapshot."));
    }
    let target = if let Some(name) = name {
        if !state.snapshots.contains_key(name) {
            return Err(snapshot_not_found(state, name));
        }
        name.to_string()
    } else if let Some(steps) = steps {
        walk_back(state, -steps)?
    } else {
        state.current_snapshot.clone().ok_or_else(|| {
            no_current_snapshot(
                state,
                "No 'name' or 'steps' given and there is no current snapshot to restore",
            )
        })?
    };
    restore_to(engine, state, &target, file_cap)
}

/// Rows session.info reports: every snapshot in creation order.
pub(crate) fn snapshot_rows(state: &SessionState) -> Vec<Value> {
    let mut seen = BTreeSet::new();
    state
        .snapshot_order
        .iter()
        .chain(state.snapshots.keys())
        .filter(|name| seen.insert(name.as_str()))
        .filter_map(|name| state.snapshots.get(name))
        .map(|meta| {
            json!({
                "name": meta.name,
                "note": if meta.note.is_empty() { Value::Null } else { json!(meta.note) },
                "created_at": iso_utc(meta.created_at),
                "bytes": meta.bytes,
                "object_count": meta.objects,
                "current": state.current_snapshot.as_deref() == Some(meta.name.as_str()),
            })
        })
        .collect()
}

fn sorted(names: &[String]) -> Vec<String> {
    let mut names = names.to_vec();
    names.sort();
    names
}

/// Added, removed and changed names of one datablock kind, in name order.
fn name_lists(category: Option<&IdDigestCategory>) -> [Vec<String>; 3] {
    category.map_or_else(Default::default, |c| {
        [sorted(&c.added), sorted(&c.removed), sorted(&c.changed)]
    })
}

fn diff(
    engine: &NativeEngine,
    state: &SessionState,
    params: &Value,
) -> Result<Value, CommandError> {
    let name = trimmed_name(params)?
        .map(str::to_string)
        .or_else(|| state.current_snapshot.clone())
        .ok_or_else(|| {
            no_current_snapshot(
                state,
                "No snapshot specified and there is no current snapshot to diff against",
            )
        })?;
    let meta = require_snapshot(state, &name)?;
    require_digestible(engine)?;
    // The stream a snapshot of the live scene would hold, hashed as snapshot.save hashed its own.
    let after = digest_blend_ids_doc(engine.document()).map_err(|message| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not digest the live scene: {message}"),
        )
    })?;
    let changes = diff_id_digests(&meta.id_digest, &after);
    let unchanged = meta
        .id_digest
        .iter()
        .filter(|(key, hash)| after.get(*key) == Some(*hash))
        .count();

    let mut totals = [0usize; 3];
    let mut named = |kind: &str| {
        let lists = name_lists(changes.category(kind));
        for (total, list) in totals.iter_mut().zip(&lists) {
            *total += list.len();
        }
        lists
    };
    let [added, removed, changed] = named("objects");
    let objects = json!({"added": added, "removed": removed, "changed": changed});
    let [added, removed, changed] = named("materials");
    let materials = json!({"added": added, "removed": removed, "changed": changed});
    let mut datablocks = Map::new();
    for kind in OTHER_KINDS {
        let block = if changes.category(kind).is_some() {
            let [added, removed, changed] = named(kind);
            json!({
                "added": added.len(),
                "removed": removed.len(),
                "changed": changed.len(),
                "added_names": added,
                "removed_names": removed,
                "changed_names": changed,
            })
        } else {
            json!({"added": 0, "removed": 0, "changed": 0})
        };
        datablocks.insert(kind.to_string(), block);
    }
    let [added, removed, changed] = totals;

    Ok(json!({
        "snapshot": name,
        "objects": objects,
        "materials": materials,
        "datablocks": Value::Object(datablocks),
        "unchanged": unchanged,
        "summary": {
            "added": added,
            "removed": removed,
            "changed": changed,
            "unchanged": unchanged,
        },
    }))
}

fn handle_save(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    save(ctx.engine, ctx.state, params)
}

fn handle_restore(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    restore(
        ctx.engine,
        ctx.state,
        params,
        ctx.config.file_rollback_max_bytes,
    )
}

fn handle_diff(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    diff(ctx.engine, ctx.state, params)
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("snapshot.save", handle_save);
    reg.register("snapshot.restore", handle_restore);
    reg.register("snapshot.diff", handle_diff);
}

/// A minimal .blend in a format older Blenders wrote: a schema of one struct and no
/// datablock, with 32-bit pointers or big-endian numbers.
#[cfg(test)]
pub(crate) fn old_format_blend(pointer_size: usize, big_endian: bool) -> Vec<u8> {
    let u16b = |v: u16| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let u32b = |v: u32| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let pad = |bytes: &mut Vec<u8>| bytes.resize(bytes.len().next_multiple_of(4), 0);
    let mut dna = b"SDNANAME".to_vec();
    dna.extend_from_slice(&u32b(1));
    dna.extend_from_slice(b"value\0");
    pad(&mut dna);
    dna.extend_from_slice(b"TYPE");
    dna.extend_from_slice(&u32b(2));
    dna.extend_from_slice(b"int\0Thing\0");
    pad(&mut dna);
    dna.extend_from_slice(b"TLEN");
    dna.extend_from_slice(&u16b(4));
    dna.extend_from_slice(&u16b(4));
    pad(&mut dna);
    dna.extend_from_slice(b"STRC");
    dna.extend_from_slice(&u32b(1));
    for value in [1u16, 1, 0, 0] {
        dna.extend_from_slice(&u16b(value));
    }
    let block = |code: &[u8; 4], payload: &[u8]| {
        let mut out = code.to_vec();
        out.extend_from_slice(&u32b(payload.len() as u32));
        out.resize(out.len() + pointer_size, 0);
        out.extend_from_slice(&u32b(0));
        out.extend_from_slice(&u32b(1));
        out.extend_from_slice(payload);
        out
    };
    let mut file = b"BLENDER".to_vec();
    file.push(if pointer_size == 4 { b'_' } else { b'-' });
    file.push(if big_endian { b'V' } else { b'v' });
    file.extend_from_slice(b"300");
    file.extend(block(b"DNA1", &dna));
    file.extend(block(b"ENDB", &[]));
    file
}
#[cfg(test)]
mod tests {
    use super::super::testkit::Harness;
    use super::*;
    use ba_core::dom::Kind;

    fn move_cube(h: &mut Harness, x: f32) {
        h.engine
            .rna_set_f32_array("D.objects[\"Cube\"].location", &[x, 0.0, 0.0])
            .expect("move the Cube");
    }

    #[test]
    fn save_reports_the_checkpoint_and_names_it() {
        let mut h = Harness::factory();
        let first = h.ok("snapshot.save", json!({}));
        assert_eq!(first["name"], "snap-0001");
        assert_eq!(first["parent"], Value::Null);
        assert_eq!(first["note"], Value::Null);
        assert_eq!(first["object_count"], 3);
        let path = std::path::PathBuf::from(first["path"].as_str().unwrap());
        assert_eq!(path, h.state.scratch_dir.join("snap-0001.blend"));
        assert_eq!(
            std::fs::read(&path).unwrap(),
            h.engine.document().as_bytes()
        );
        assert_eq!(first["bytes"], h.engine.document().as_bytes().len());
        assert!(!h.state.dirty, "a snapshot is not a scene edit");
        assert_eq!(h.engine.file_path(), "");

        let named = h.ok(
            "snapshot.save",
            json!({"name": "base pass/1", "note": "blockout"}),
        );
        assert_eq!(named["name"], "base pass/1");
        assert_eq!(named["parent"], "snap-0001");
        assert_eq!(named["note"], "blockout");
        assert!(
            named["path"]
                .as_str()
                .unwrap()
                .ends_with("base_pass_1.blend")
        );
        assert_eq!(h.state.current_snapshot.as_deref(), Some("base pass/1"));
        assert_eq!(h.ok("snapshot.save", json!({}))["name"], "snap-0002");

        // Another name that lands on the same file is refused, and a blank one too.
        let clash = h.err("snapshot.save", json!({"name": "base pass?1"}));
        assert_eq!(clash.code, ErrorCode::ValidationError);
        assert_eq!(clash.details.unwrap()["conflict"], "base pass/1");
        let blank = h.err("snapshot.save", json!({"name": "   "}));
        assert_eq!(blank.code, ErrorCode::ValidationError);
    }

    #[test]
    fn diff_names_the_change_and_restore_undoes_it() {
        let mut h = Harness::factory();
        h.ok("snapshot.save", json!({"name": "base"}));
        let saved = h.engine.document().as_bytes().to_vec();
        let clean = h.ok("snapshot.diff", json!({}));
        assert_eq!(clean["summary"]["changed"], 0);
        assert_eq!(clean["summary"]["added"], 0);
        assert_eq!(clean["summary"]["removed"], 0);
        assert!(clean["unchanged"].as_u64().unwrap() >= 3);

        move_cube(&mut h, 2.5);
        let mesh = h.engine.create(Kind::Mesh, "Extra").expect("mesh");
        h.engine.create_object("Extra", Some(mesh)).expect("object");
        h.state.dirty = true;
        assert_ne!(h.engine.document().as_bytes(), saved);

        let diff = h.ok("snapshot.diff", json!({"name": "base"}));
        assert_eq!(diff["snapshot"], "base");
        assert_eq!(diff["objects"]["changed"], json!(["Cube"]));
        assert_eq!(diff["objects"]["added"], json!(["Extra"]));
        assert_eq!(diff["objects"]["removed"], json!([]));
        assert_eq!(diff["datablocks"]["meshes"]["added"], 1);
        assert_eq!(
            diff["datablocks"]["meshes"]["added_names"],
            json!(["Extra"])
        );
        assert_eq!(diff["datablocks"]["lights"]["changed"], 0);
        assert_eq!(
            diff["datablocks"]["armatures"],
            json!({"added": 0, "removed": 0, "changed": 0})
        );
        let summary = &diff["summary"];
        assert!(summary["added"].as_u64().unwrap() >= 2);
        assert!(summary["changed"].as_u64().unwrap() >= 1);
        assert_eq!(summary["unchanged"], diff["unchanged"]);

        let restored = h.ok("snapshot.restore", json!({}));
        assert_eq!(restored["name"], "base");
        assert_eq!(restored["object_count"], 3);
        assert_eq!(h.engine.document().as_bytes(), saved);
        assert_eq!(h.engine.file_path(), "", "the session keeps having no file");
        assert!(!h.state.dirty);
        let after = h.ok("snapshot.diff", json!({}));
        for key in ["added", "removed", "changed"] {
            assert_eq!(after["summary"][key], 0, "{key}");
        }
    }

    #[test]
    fn restore_keeps_the_sessions_own_file() {
        let mut h = Harness::factory();
        let file = h.path("scene.blend");
        h.ok("session.save", json!({"path": file}));
        h.ok("snapshot.save", json!({"name": "saved"}));
        move_cube(&mut h, 4.0);
        h.ok("snapshot.restore", json!({"name": "saved"}));
        assert_eq!(h.engine.file_path(), file);
        // The snapshot was taken with the file; a session reset since has none to go back to.
        h.ok("session.reset", json!({}));
        let restored = h.ok("snapshot.restore", json!({"name": "saved"}));
        assert_eq!(restored["object_count"], 3);
        assert_eq!(h.engine.file_path(), "");
    }

    /// A 2x2 image of one colour at `path`.
    fn write_png(path: &std::path::Path, rgb: [u8; 3]) {
        let file = std::fs::File::create(path).unwrap();
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&rgb.repeat(4)).unwrap();
    }

    /// A saved scene whose Cube is shaded by the image file beside it, and that file.
    fn textured_scene(h: &mut Harness) -> std::path::PathBuf {
        let texture = h.dir.path().join("tex.png");
        write_png(&texture, [0, 0, 255]);
        h.ok("session.save", json!({"path": h.path("scene.blend")}));
        let engine = &mut h.engine;
        let image = engine.create(Kind::Image, "tex").unwrap();
        engine.set_image_filepath(image, "//tex.png").unwrap();
        let material = engine.create(Kind::Material, "Painted").unwrap();
        engine.enable_nodes(material).unwrap();
        let tree = engine.ptr(material, "nodetree").unwrap().unwrap();
        let shader = engine.find_node(tree, "Principled BSDF").unwrap();
        let node = engine
            .create_node(tree, "ShaderNodeTexImage", "Image Texture")
            .unwrap();
        engine.set_ptr(node, "id", Some(image)).unwrap();
        let color = engine
            .create_output_socket(node, "NodeSocketColor", "Color", "Color")
            .unwrap();
        let base = engine.find_socket(shader, "Base Color").unwrap();
        engine.create_link(tree, node, color, shader, base).unwrap();
        let mesh = engine.find(Kind::Mesh, "Cube").unwrap();
        engine.append_material(mesh, material).unwrap();
        texture
    }

    /// Overwrite `path` as a command that journals its writes does.
    fn journaled_write(h: &mut Harness, path: &std::path::Path, rgb: [u8; 3]) {
        let cap = h.config.file_rollback_max_bytes;
        let key = h
            .state
            .before_file_write(path, cap)
            .unwrap()
            .expect("a journaled write");
        write_png(path, rgb);
        h.state.after_file_write(&key);
    }

    #[test]
    fn a_restore_evaluates_the_scene_against_the_files_it_put_back() {
        let mut h = Harness::factory();
        let texture = textured_scene(&mut h);
        let blue = std::fs::read(&texture).unwrap();
        h.ok("snapshot.save", json!({"name": "base"}));
        let painted_blue = h.engine.snapshot().root();

        journaled_write(&mut h, &texture, [255, 0, 0]);
        h.engine.depsgraph_update().unwrap();
        assert_ne!(
            h.engine.snapshot().root(),
            painted_blue,
            "the scene shows the new file"
        );

        let restored = h.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(restored["files"]["restored"].as_array().unwrap().len(), 1);
        assert_eq!(std::fs::read(&texture).unwrap(), blue);
        assert_eq!(
            h.engine.snapshot().root(),
            painted_blue,
            "the scene is evaluated against the file as the restore left it"
        );
    }

    #[test]
    fn a_corrupt_snapshot_puts_no_file_back() {
        let mut h = Harness::factory();
        let texture = textured_scene(&mut h);
        let blue = std::fs::read(&texture).unwrap();
        h.ok("snapshot.save", json!({"name": "base"}));
        journaled_write(&mut h, &texture, [255, 0, 0]);
        h.engine.depsgraph_update().unwrap();
        h.state.dirty = true;
        let red = std::fs::read(&texture).unwrap();
        let (scene, graph) = (
            h.engine.document().as_bytes().to_vec(),
            h.engine.snapshot().root(),
        );

        let path = h.state.snapshots["base"].path.clone();
        let saved = std::fs::read(&path).unwrap();
        std::fs::write(&path, b"not a blend").unwrap();
        let failed = h.err("snapshot.restore", json!({"name": "base"}));
        assert!(failed.fix_hint.unwrap().contains("corrupt"));
        assert_eq!(
            std::fs::read(&texture).unwrap(),
            red,
            "the file stays as the session left it"
        );
        assert_eq!(h.engine.document().as_bytes(), scene);
        assert_eq!(h.engine.snapshot().root(), graph);
        assert!(h.state.dirty);
        assert_eq!(h.state.current_snapshot.as_deref(), Some("base"));

        // The journal is intact: once the snapshot is whole again, the restore is too.
        std::fs::write(&path, saved).unwrap();
        h.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(std::fs::read(&texture).unwrap(), blue);
    }
    #[test]
    fn restore_puts_back_the_files_written_since() {
        let mut h = Harness::factory();
        let kept = h.dir.path().join("notes.txt");
        let made = h.dir.path().join("made.txt");
        std::fs::write(&kept, "before").unwrap();
        h.ok("snapshot.save", json!({"name": "base"}));
        let cap = h.config.file_rollback_max_bytes;
        for (path, text) in [(&kept, "after"), (&made, "new")] {
            let key = h
                .state
                .before_file_write(path, cap)
                .unwrap()
                .expect("a journaled write");
            std::fs::write(path, text).unwrap();
            h.state.after_file_write(&key);
        }

        let restored = h.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "before");
        assert_eq!(
            std::fs::read_to_string(&made).unwrap(),
            "new",
            "a restore is a scene undo, not a delete"
        );
        let files = &restored["files"];
        assert_eq!(files["restored"].as_array().unwrap().len(), 1, "{files}");
        assert!(
            files["restored"][0]
                .as_str()
                .unwrap()
                .ends_with("notes.txt")
        );
        assert!(files["kept_new"][0].as_str().unwrap().ends_with("made.txt"));
        // Nothing was written since: the next restore puts no file back.
        let again = h.ok("snapshot.restore", json!({}));
        assert!(again["files"].get("restored").is_none(), "{again}");
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "before");
    }
    #[test]
    fn steps_walk_the_parent_chain() {
        let mut h = Harness::factory();
        let mut bytes = Vec::new();
        for (index, name) in ["a", "b", "c"].into_iter().enumerate() {
            move_cube(&mut h, index as f32 + 1.0);
            let saved = h.ok("snapshot.save", json!({"name": name}));
            let parent = index.checked_sub(1).map(|i| ["a", "b", "c"][i]);
            assert_eq!(saved["parent"], json!(parent));
            bytes.push(h.engine.document().as_bytes().to_vec());
        }
        // Saving over a name keeps its parent and its place.
        h.ok("snapshot.restore", json!({"name": "b"}));
        let again = h.ok("snapshot.save", json!({"name": "c", "note": "again"}));
        assert_eq!(again["parent"], "b");
        assert_eq!(h.state.snapshot_order, ["a", "b", "c"]);
        h.ok("snapshot.restore", json!({"name": "c"}));

        assert_eq!(h.ok("snapshot.restore", json!({"steps": -1}))["name"], "b");
        assert_eq!(h.engine.document().as_bytes(), bytes[1]);
        assert_eq!(h.ok("snapshot.restore", json!({"steps": -1}))["name"], "a");
        assert_eq!(h.engine.document().as_bytes(), bytes[0]);
        h.ok("snapshot.restore", json!({"name": "c"}));
        assert_eq!(h.ok("snapshot.restore", json!({"steps": -2}))["name"], "a");

        let past = h.err("snapshot.restore", json!({"steps": -1}));
        assert_eq!(past.code, ErrorCode::NotFound);
        assert_eq!(past.details.unwrap()["current_snapshot"], "a");
        assert_eq!(
            h.engine.document().as_bytes(),
            bytes[0],
            "a failed step leaves the scene"
        );
        assert_eq!(h.state.current_snapshot.as_deref(), Some("a"));
    }

    #[test]
    fn missing_snapshots_report_the_documented_codes() {
        let mut h = Harness::factory();
        let before = h.engine.document().as_bytes().to_vec();
        for cmd in ["snapshot.restore", "snapshot.diff"] {
            let none = h.err(cmd, json!({}));
            assert_eq!(none.code, ErrorCode::InvalidState, "{cmd}");
            assert_eq!(none.details.unwrap()["snapshots"], json!([]));
        }
        let no_step = h.err("snapshot.restore", json!({"steps": -1}));
        assert_eq!(no_step.code, ErrorCode::NotFound);

        h.ok("snapshot.save", json!({"name": "only"}));
        for cmd in ["snapshot.restore", "snapshot.diff"] {
            let unknown = h.err(cmd, json!({"name": "nope"}));
            assert_eq!(unknown.code, ErrorCode::NotFound, "{cmd}");
            assert_eq!(unknown.details.unwrap()["available"], json!(["only"]));
        }
        let both = h.err("snapshot.restore", json!({"name": "only", "steps": -1}));
        assert_eq!(both.code, ErrorCode::ValidationError);

        // A snapshot whose file is gone, or no longer a scene, fails and leaves the scene.
        move_cube(&mut h, 3.0);
        h.state.dirty = true;
        let edited = h.engine.document().as_bytes().to_vec();
        let path = h.state.snapshots["only"].path.clone();
        std::fs::write(&path, b"not a blend").unwrap();
        let corrupt = h.err("snapshot.restore", json!({"name": "only"}));
        assert!(corrupt.fix_hint.unwrap().contains("corrupt"));
        assert_eq!(h.engine.document().as_bytes(), edited);
        assert!(h.state.dirty);
        std::fs::remove_file(&path).unwrap();
        let gone = h.err("snapshot.restore", json!({"name": "only"}));
        assert_eq!(gone.code, ErrorCode::NotFound);
        assert_ne!(edited, before);
    }

    #[test]
    fn unadmitted_steps_and_names_are_refused() {
        let mut h = Harness::factory();
        for name in ["a", "b", "c"] {
            h.ok("snapshot.save", json!({"name": name}));
        }
        let bytes = h.engine.document().as_bytes().to_vec();
        let cap = h.config.file_rollback_max_bytes;
        for params in [
            json!({"steps": i64::MIN}),
            json!({"steps": 3}),
            json!({"steps": 0}),
            json!({"steps": -101}),
            json!({"steps": -1.5}),
            json!({"steps": "-1"}),
            json!({"name": 7}),
            json!({"name": ["a"]}),
        ] {
            let error = restore(&mut h.engine, &mut h.state, &params, cap).expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(h.state.current_snapshot.as_deref(), Some("c"), "{params}");
            assert_eq!(h.engine.document().as_bytes(), bytes, "{params}");
        }
        for params in [json!({"name": 7}), json!({"name": {}})] {
            let error = diff(&h.engine, &h.state, &params).expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            let error = save(&h.engine, &mut h.state, &params).expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
        }
        assert_eq!(h.state.snapshot_order, ["a", "b", "c"]);
        // The bounds themselves walk back.
        let back = restore(&mut h.engine, &mut h.state, &json!({"steps": -2}), cap).unwrap();
        assert_eq!(back["name"], "a");
        let past = restore(&mut h.engine, &mut h.state, &json!({"steps": -100}), cap).unwrap_err();
        assert_eq!(past.code, ErrorCode::NotFound);
    }

    #[test]
    fn a_restore_forgets_the_replaced_scenes_inputs() {
        let mut h = Harness::factory();
        h.ok("snapshot.save", json!({}));
        h.state
            .inputs
            .loaded(std::path::Path::new("/textures/wood.png"));
        assert!(!h.state.inputs.is_empty());
        h.ok("snapshot.restore", json!({}));
        assert!(h.state.inputs.is_empty());
    }
    #[test]
    fn the_automatic_name_counter_does_not_wrap() {
        let mut h = Harness::empty();
        // A counter as a restored session's manifest may carry it.
        h.state.snapshot_seq = u64::MAX - 1;
        assert_eq!(
            h.ok("snapshot.save", json!({}))["name"],
            format!("snap-{}", u64::MAX)
        );
        let spent = h.err("snapshot.save", json!({}));
        assert_eq!(spent.code, ErrorCode::InvalidState);
        assert_eq!(h.state.snapshots.len(), 1);
        assert_eq!(
            h.ok("snapshot.save", json!({"name": "named"}))["name"],
            "named"
        );
    }
    #[test]
    fn a_save_that_fails_keeps_the_snapshot_it_would_replace() {
        let mut h = Harness::factory();
        let base = h.ok(
            "snapshot.save",
            json!({"name": "base", "note": "the scene"}),
        );
        let path = std::path::PathBuf::from(base["path"].as_str().unwrap());
        let saved = std::fs::read(&path).unwrap();
        let scene = std::mem::replace(
            &mut h.engine,
            NativeEngine::from_bytes(&old_format_blend(4, false)).unwrap(),
        );

        // The open document cannot be digested: the checkpoint under that name stays whole.
        let refused = h.err("snapshot.save", json!({"name": "base"}));
        assert_eq!(
            std::fs::read(&path).unwrap(),
            saved,
            "the file on disk is the snapshot's"
        );
        assert_eq!(refused.code, ErrorCode::InvalidState);
        let meta = &h.state.snapshots["base"];
        assert_eq!((meta.objects, meta.bytes), (3, saved.len() as u64));
        assert_eq!(meta.note, "the scene");
        // An automatic name is not spent, and no file is left for it.
        let before = h.state.snapshot_seq;
        h.err("snapshot.save", json!({}));
        assert_eq!(h.state.snapshot_seq, before);
        assert_eq!(h.state.snapshot_order, ["base"]);
        assert!(!h.state.scratch_dir.join("snap-0001.blend").exists());

        // The snapshot restores the scene it was taken of.
        h.engine = scene;
        let restored = h.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(restored["object_count"], 3);
        assert_eq!(h.engine.document().as_bytes(), saved);
        assert_eq!(h.ok("snapshot.save", json!({}))["name"], "snap-0001");
    }

    #[test]
    fn a_save_that_cannot_be_written_records_nothing() {
        let mut h = Harness::factory();
        h.ok("snapshot.save", json!({"name": "base"}));
        let scratch = std::mem::replace(
            &mut h.state.scratch_dir,
            h.dir.path().join("no-such-folder"),
        );
        let (seq, current) = (h.state.snapshot_seq, h.state.current_snapshot.clone());
        for params in [json!({}), json!({"name": "second"})] {
            let failed = h.err("snapshot.save", params.clone());
            assert!(failed.fix_hint.unwrap().contains("free space"), "{params}");
            assert_eq!(h.state.snapshot_seq, seq, "{params}");
            assert_eq!(h.state.current_snapshot, current, "{params}");
            assert_eq!(h.state.snapshot_order, ["base"], "{params}");
            assert_eq!(h.state.snapshots.len(), 1, "{params}");
        }
        h.state.scratch_dir = scratch;
        assert_eq!(h.ok("snapshot.save", json!({}))["name"], "snap-0001");
    }

    #[test]
    fn a_document_the_digest_cannot_read_is_refused_by_its_format() {
        for (pointer_size, big_endian, format) in [
            (4, false, "32-bit little-endian"),
            (8, true, "64-bit big-endian"),
            (4, true, "32-bit big-endian"),
        ] {
            let mut h = Harness::factory();
            h.ok("snapshot.save", json!({"name": "base"}));
            h.engine =
                NativeEngine::from_bytes(&old_format_blend(pointer_size, big_endian)).unwrap();
            for (cmd, params) in [
                ("snapshot.save", json!({})),
                ("snapshot.save", json!({"name": "base"})),
                ("snapshot.diff", json!({})),
            ] {
                let refused = h.err(cmd, params);
                assert_eq!(refused.code, ErrorCode::InvalidState, "{cmd} {format}");
                assert!(
                    refused.message.contains(format),
                    "{cmd}: {}",
                    refused.message
                );
                assert!(refused.fix_hint.is_some(), "{cmd}");
            }
            assert_eq!(h.state.snapshot_order, ["base"]);
        }
    }
    #[test]
    fn rows_list_every_snapshot_in_creation_order() {
        let mut h = Harness::empty();
        h.ok("snapshot.save", json!({"name": "z", "note": "first"}));
        h.ok("snapshot.save", json!({"name": "a"}));
        let rows = snapshot_rows(&h.state);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["name"], "z");
        assert_eq!(rows[0]["note"], "first");
        assert_eq!(rows[0]["current"], false);
        assert_eq!(rows[1]["name"], "a");
        assert_eq!(rows[1]["note"], Value::Null);
        assert_eq!(rows[1]["current"], true);
        assert_eq!(rows[1]["object_count"], 0);
    }

    #[test]
    fn resaving_a_snapshot_keeps_its_creation_timestamp() {
        let mut h = Harness::empty();
        h.ok("snapshot.save", json!({"name": "first", "note": "v1"}));
        h.ok("snapshot.save", json!({"name": "second"}));
        h.state.snapshots.get_mut("first").unwrap().created_at = 1_000.0;
        h.state.snapshots.get_mut("second").unwrap().created_at = 2_000.0;
        let resaved = h.ok("snapshot.save", json!({"name": "first", "note": "v2"}));
        assert_eq!(resaved["created_at"], iso_utc(1_000.0));
        let rows = snapshot_rows(&h.state);
        assert_eq!(rows[0]["name"], "first");
        assert_eq!(rows[0]["note"], "v2");
        assert_eq!(rows[0]["created_at"], iso_utc(1_000.0));
        assert_eq!(rows[1]["name"], "second");
        assert_eq!(rows[1]["created_at"], iso_utc(2_000.0));
    }

    #[test]
    fn timestamps_are_rfc_3339_utc() {
        assert_eq!(iso_utc(0.0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_utc(951_782_400.9), "2000-02-29T00:00:00Z");
        assert_eq!(iso_utc(1_798_761_599.0), "2026-12-31T23:59:59Z");
    }

    #[test]
    fn file_names_keep_only_safe_characters() {
        assert_eq!(safe_filename("base"), "base");
        assert_eq!(safe_filename("a b//c"), "a_b_c");
        assert_eq!(safe_filename("../.."), "snap");
        assert_eq!(safe_filename("v1.2-final_"), "v1.2-final");
    }
}
