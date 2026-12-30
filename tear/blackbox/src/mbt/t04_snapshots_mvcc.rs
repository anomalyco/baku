//! T04 model-based tests: snapshot history / branching / diff / reset.
//!
//! `bb_t04_snapshots` models branching save -> edit -> restore (by name, steps, current) ->
//! diff -> reset; `bb_t04_snapshot_diff` drives edits (create/move/delete/material) against
//! saved snapshots and checks every diff against an independent scene model.
//!
//! Each trial starts a real `ba-daemon` in an isolated sandbox and talks only across the
//! external v6 socket (`snapshot.*`, `session.*`, `scene.inspect`, `program.run`).
//! Planted bugs skip forwarding a real mutation while updating the model so `check` catches
//! the divergence on the very next observation.

use ba_tear_bb::{
    AppTest, Choice, Ctx, Daemon, DaemonOpts, ErrorCode, Sandbox, gpu_enabled, test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const SESSION: &str = "mbt04";

const BLOOD_EDIT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "none")
    let name = baku.arg_str("name", "A")
    let x = baku.arg_f32("x", 0.0)
    let r = baku.arg_f32("r", 0.5)
    if op == "create" {
        let _ = s.box(name, 1.0, 1.0, 1.0)?.at(x, 0.0, 0.0)?
    } else if op == "move" {
        let o = s.object(name)?
        let _ = o.at(x, 0.0, 0.0)?
    } else if op == "delete" {
        let o = s.object(name)?
        o.delete()?
    } else if op == "mat" {
        let _ = s.material(name, baku.pbr(0.8, 0.1, 0.1, 0.0, r))?
    } else if op == "mat_update" {
        let m = s.find_material(name)?
        let _ = m.update(baku.pbr(0.8, 0.1, 0.1, 0.0, r))?
    }
}
"#;

const DATABLOCK_KINDS: [&str; 10] = [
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

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![
        test(SnapshotMachine::history()),
        test(SnapshotMachine::diff()),
    ]
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct SceneModel {
    objects: BTreeMap<String, i32>,
    materials: BTreeMap<String, i32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct SnapModel {
    scene: SceneModel,
    parent: Option<String>,
    note: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Model {
    scene: SceneModel,
    snapshots: BTreeMap<String, SnapModel>,
    order: Vec<String>,
    current: Option<String>,
    seq: u64,
    dirty: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    CreateBox { name: String, x: i32 },
    Move { name: String, x: i32 },
    Delete { name: String },
    MatCreate { name: String, r: i32 },
    MatUpdate { name: String, r: i32 },
    Save { name: String, note: String },
    RestoreName { name: String },
    RestoreSteps { steps: i64 },
    RestoreCurrent,
    DiffName { name: String },
    DiffCurrent,
    ResetKeep,
    ResetClear,
}

struct HarnessApp {
    daemon: Daemon,
    _sb: Sandbox,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    History,
    Diff,
}

struct SnapshotMachine {
    id: &'static str,
    prop: &'static str,
    description: &'static str,
    bug: &'static str,
    mode: Mode,
}

impl SnapshotMachine {
    fn history() -> Self {
        Self {
            id: "bb_t04_snapshots",
            prop: "M-BB-04-1",
            description: "Branching snapshot save/edit/restore/diff/reset against a scene model",
            bug: "restore-skipped",
            mode: Mode::History,
        }
    }

    fn diff() -> Self {
        Self {
            id: "bb_t04_snapshot_diff",
            prop: "M-BB-04-2",
            description: "Scene edits vs saved snapshots checked against a digest diff model",
            bug: "edit-skipped",
            mode: Mode::Diff,
        }
    }

    fn weights(&self) -> (u32, u32, u32, u32, u32) {
        match self.mode {
            Mode::History => (3, 6, 8, 3, 1),
            Mode::Diff => (8, 5, 4, 4, 1),
        }
    }
}

fn rfc3339_ok(text: &str) -> bool {
    let b = text.as_bytes();
    b.len() == 20
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[19] == b'Z'
        && b.iter().enumerate().all(|(i, &c)| {
            matches!(i, 4 | 7 | 10 | 13 | 16 | 19) || c.is_ascii_digit()
        })
}

fn failure(prop: &str, field: &str, message: impl Into<String>) -> Failure {
    Failure::assert(format!("{prop}@{field}"), message)
}

fn inspect_scene(c: &mut ba_tear_bb::Client, prop: &str) -> Result<SceneModel, Failure> {
    let overview = c
        .call("scene.inspect", json!({}))?
        .expect_ok(prop)?;
    let mut materials = BTreeMap::new();
    match overview.get("materials") {
        None => {}
        Some(Value::Array(material_rows)) => {
            for row in material_rows {
                let name = row["name"].as_str().ok_or_else(|| {
                    failure(prop, "materials", format!("material row without name: {row}"))
                })?;
                materials.insert(name.to_string(), 0);
            }
        }
        Some(other) => {
            return Err(failure(
                prop,
                "materials",
                format!("materials is not an array: {other}"),
            ));
        }
    }
    let rows_result = c
        .call(
            "scene.inspect",
            json!({"type_filter": ["MESH"], "limit": 100, "detail": true}),
        )?
        .expect_ok(prop)?;
    let rows = rows_result["objects"]
        .as_array()
        .ok_or_else(|| failure(prop, "objects", format!("objects rows missing: {rows_result}")))?;
    let mut objects = BTreeMap::new();
    for row in rows {
        let name = row["name"]
            .as_str()
            .ok_or_else(|| failure(prop, "objects", format!("object row without name: {row}")))?;
        let x = row
            .get("location")
            .and_then(|loc| loc.get(0))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        objects.insert(name.to_string(), x.round() as i32);
    }
    Ok(SceneModel { objects, materials })
}

fn diff_list(v: &Value, prop: &str, label: &str) -> Result<Vec<String>, Failure> {
    let arr = v
        .as_array()
        .ok_or_else(|| failure(prop, label, format!("expected array, got {v}")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(
            item.as_str()
                .ok_or_else(|| failure(prop, label, format!("expected string in {v}")))?
                .to_string(),
        );
    }
    if !out.windows(2).all(|w| w[0] < w[1]) {
        return Err(failure(
            prop,
            label,
            format!("{label} is not sorted and duplicate-free: {out:?}"),
        ));
    }
    Ok(out)
}

fn map_diff(
    before: &BTreeMap<String, i32>,
    after: &BTreeMap<String, i32>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let added = after
        .keys()
        .filter(|k| !before.contains_key(*k))
        .cloned()
        .collect();
    let removed = before
        .keys()
        .filter(|k| !after.contains_key(*k))
        .cloned()
        .collect();
    let changed = after
        .iter()
        .filter(|(k, v)| before.get(*k).is_some_and(|old| old != *v))
        .map(|(k, _)| k.clone())
        .collect();
    (added, removed, changed)
}

fn check_diff(
    prop: &str,
    diff: &Value,
    target: &str,
    before: &SceneModel,
    after: &SceneModel,
) -> Result<(), Failure> {
    if diff["snapshot"] != json!(target) {
        return Err(Failure::mismatch(
            format!("{prop}@diff_target"),
            target,
            &diff["snapshot"],
        ));
    }
    let (objects_added, objects_removed, objects_changed) =
        map_diff(&before.objects, &after.objects);
    let (materials_added, materials_removed, materials_changed) =
        map_diff(&before.materials, &after.materials);
    let checks = [
        ("objects", "added", objects_added),
        ("objects", "removed", objects_removed),
        ("objects", "changed", objects_changed),
        ("materials", "added", materials_added),
        ("materials", "removed", materials_removed),
        ("materials", "changed", materials_changed),
    ];
    let mut expected_total = [0usize; 3];
    for (kind, list_name, expected) in checks {
        let observed = diff_list(&diff[kind][list_name], prop, &format!("{kind}_{list_name}"))?;
        if observed != expected {
            return Err(Failure::mismatch(
                format!("{prop}@{kind}_{list_name}"),
                expected,
                observed,
            ));
        }
        let index = match list_name {
            "added" => 0,
            "removed" => 1,
            _ => 2,
        };
        expected_total[index] += expected.len();
    }
    let dbs = diff["datablocks"]
        .as_object()
        .ok_or_else(|| failure(prop, "datablocks", format!("datablocks not object: {diff}")))?;
    for kind in DATABLOCK_KINDS {
        let block = dbs
            .get(kind)
            .ok_or_else(|| failure(prop, "datablocks", format!("missing category {kind}")))?;
        for (index, list_name) in ["added", "removed", "changed"].iter().copied().enumerate() {
            let count = block[list_name]
                .as_u64()
                .ok_or_else(|| failure(prop, "datablocks", format!("{kind}.{list_name} count: {block}")))?
                as usize;
            let names_key = format!("{list_name}_names");
            match block.get(&names_key) {
                Some(names) => {
                    let list = diff_list(names, prop, &format!("{kind}_{names_key}"))?;
                    if list.len() != count {
                        return Err(Failure::mismatch(
                            format!("{prop}@{kind}_{names_key}_len"),
                            count,
                            list.len(),
                        ));
                    }
                }
                None if count != 0 => {
                    return Err(Failure::assert(
                        format!("{prop}@{kind}_{list_name}_count"),
                        format!("{kind}.{list_name} has count {count} without names"),
                    ));
                }
                None => {}
            }
            expected_total[index] += count;
        }
    }
    let summary = &diff["summary"];
    for (index, key) in ["added", "removed", "changed"].iter().copied().enumerate() {
        let observed = summary[key].as_u64().map(|v| v as usize);
        if observed != Some(expected_total[index]) {
            return Err(Failure::mismatch(
                format!("{prop}@summary_{key}"),
                expected_total[index],
                &summary[key],
            ));
        }
    }
    let unchanged = diff["unchanged"]
        .as_u64()
        .ok_or_else(|| failure(prop, "unchanged", format!("unchanged count: {diff}")))?;
    if summary["unchanged"].as_u64() != Some(unchanged) {
        return Err(Failure::mismatch(
            format!("{prop}@summary_unchanged"),
            unchanged,
            &summary["unchanged"],
        ));
    }
    let all_empty = expected_total == [0, 0, 0];
    if all_empty && unchanged == 0 {
        return Err(failure(
            prop,
            "unchanged",
            "an empty diff must keep at least one unchanged datablock",
        ));
    }
    Ok(())
}

fn check_model(app: &HarnessApp, state: &Model, prop: &str) -> Result<(), Failure> {
    let mut c = app.daemon.client()?;
    let actual = inspect_scene(&mut c, prop)?;
    if actual.objects != state.scene.objects {
        return Err(Failure::mismatch(
            format!("{prop}@scene_objects"),
            &state.scene.objects,
            &actual.objects,
        ));
    }
    let model_mats: Vec<&String> = state.scene.materials.keys().collect();
    let actual_mats: Vec<&String> = actual.materials.keys().collect();
    if model_mats != actual_mats {
        return Err(Failure::mismatch(
            format!("{prop}@scene_materials"),
            model_mats,
            actual_mats,
        ));
    }
    let info = c.call("session.info", json!({}))?.expect_ok(prop)?;
    if info["dirty"].as_bool() != Some(state.dirty) {
        return Err(Failure::mismatch(
            format!("{prop}@dirty"),
            state.dirty,
            &info["dirty"],
        ));
    }
    let model_current = state
        .current
        .as_ref()
        .map_or(Value::Null, |name| json!(name));
    if info["current_snapshot"] != model_current {
        return Err(Failure::mismatch(
            format!("{prop}@current_snapshot"),
            model_current,
            &info["current_snapshot"],
        ));
    }
    if info["snapshots_count"].as_u64() != Some(state.order.len() as u64) {
        return Err(Failure::mismatch(
            format!("{prop}@snapshots_count"),
            state.order.len(),
            &info["snapshots_count"],
        ));
    }
    let rows = info["snapshots"]
        .as_array()
        .ok_or_else(|| failure(prop, "snapshots", format!("snapshots not array: {info}")))?;
    if rows.len() != state.order.len() {
        return Err(Failure::mismatch(
            format!("{prop}@rows_len"),
            state.order.len(),
            rows.len(),
        ));
    }
    for (index, name) in state.order.iter().enumerate() {
        let row = &rows[index];
        if row["name"] != json!(name) {
            return Err(Failure::mismatch(
                format!("{prop}@row_name"),
                name,
                &row["name"],
            ));
        }
        let Some(snap) = state.snapshots.get(name) else {
            return Err(failure(
                prop,
                "row_model",
                format!("model has no snapshot {name}"),
            ));
        };
        let expected_note = snap.note.as_ref().map_or(Value::Null, |note| json!(note));
        if row["note"] != expected_note {
            return Err(Failure::mismatch(
                format!("{prop}@row_note"),
                expected_note,
                &row["note"],
            ));
        }
        let is_current = state.current.as_deref() == Some(name.as_str());
        if row["current"].as_bool() != Some(is_current) {
            return Err(Failure::mismatch(
                format!("{prop}@row_current"),
                is_current,
                &row["current"],
            ));
        }
        let created = row["created_at"]
            .as_str()
            .ok_or_else(|| failure(prop, "row_created", format!("created_at missing: {row}")))?;
        if !rfc3339_ok(created) {
            return Err(failure(
                prop,
                "row_created",
                format!("created_at is not RFC3339 UTC: {created}"),
            ));
        }
        if row["bytes"].as_u64().is_none_or(|bytes| bytes == 0) {
            return Err(failure(
                prop,
                "row_bytes",
                format!("snapshot bytes must be positive: {row}"),
            ));
        }
        if row["object_count"].as_u64() != Some(snap.scene.objects.len() as u64) {
            return Err(Failure::mismatch(
                format!("{prop}@row_object_count"),
                snap.scene.objects.len() as u64,
                &row["object_count"],
            ));
        }
    }
    if let Some(current) = &state.current
        && let Some(snap) = state.snapshots.get(current)
    {
        let diff = c.call("snapshot.diff", json!({}))?.expect_ok(prop)?;
        check_diff(prop, &diff, current, &snap.scene, &state.scene)?;
    }
    Ok(())
}

enum EditOutcome {
    Ok,
    ScriptError,
    Other(ErrorCode),
}

fn run_blood_op(
    app: &HarnessApp,
    _prop: &str,
    args: &[(&str, &str)],
) -> Result<EditOutcome, Failure> {
    let kv: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut c = app.daemon.client()?;
    let reply = c.call(
        "program.run",
        json!({"code": BLOOD_EDIT, "args": kv, "include_qa": false}),
    )?;
    match reply.error {
        None => Ok(EditOutcome::Ok),
        Some(error) if error.code == ErrorCode::ScriptError => Ok(EditOutcome::ScriptError),
        Some(error) => Ok(EditOutcome::Other(error.code)),
    }
}

fn expect_edit_ok(outcome: EditOutcome, prop: &str, label: &str) -> Result<(), Failure> {
    match outcome {
        EditOutcome::Ok => Ok(()),
        EditOutcome::ScriptError => Err(failure(
            prop,
            label,
            "a valid scene edit failed with SCRIPT_ERROR",
        )),
        EditOutcome::Other(code) => Err(failure(
            prop,
            label,
            format!("a valid scene edit failed with {code}"),
        )),
    }
}

fn expect_script_error(outcome: EditOutcome, prop: &str, label: &str) -> Result<(), Failure> {
    match outcome {
        EditOutcome::ScriptError => Ok(()),
        EditOutcome::Ok => Err(failure(
            prop,
            label,
            "an edit of a missing object/material unexpectedly succeeded",
        )),
        EditOutcome::Other(code) => Err(failure(
            prop,
            label,
            format!("an invalid edit failed with {code}, not SCRIPT_ERROR"),
        )),
    }
}

fn edit_create(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
    name: &str,
    x: i32,
) -> Result<Value, Failure> {
    if state.scene.objects.contains_key(name) {
        return Ok(json!({"skipped": "exists"}));
    }
    if planted {
        state.scene.objects.insert(name.to_string(), x);
        state.dirty = true;
        return Ok(json!({"planted_bug": "edit-skipped"}));
    }
    let xs = format!("{x}.0");
    let outcome = run_blood_op(
        app,
        prop,
        &[("op", "create"), ("name", name), ("x", xs.as_str())],
    )?;
    expect_edit_ok(outcome, prop, "edit_create")?;
    state.scene.objects.insert(name.to_string(), x);
    state.dirty = true;
    Ok(json!({"created": name}))
}

fn edit_move(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
    name: &str,
    x: i32,
) -> Result<Value, Failure> {
    let xs = format!("{x}.0");
    match state.scene.objects.get(name).copied() {
        None => {
            let outcome = run_blood_op(
                app,
                prop,
                &[("op", "move"), ("name", name), ("x", xs.as_str())],
            )?;
            expect_script_error(outcome, prop, "edit_move_missing")?;
            Ok(json!({"error": "missing"}))
        }
        Some(current) if current == x => Ok(json!({"skipped": "same"})),
        Some(_) => {
            if planted {
                state.scene.objects.insert(name.to_string(), x);
                state.dirty = true;
                return Ok(json!({"planted_bug": "edit-skipped"}));
            }
            let outcome = run_blood_op(
                app,
                prop,
                &[("op", "move"), ("name", name), ("x", xs.as_str())],
            )?;
            expect_edit_ok(outcome, prop, "edit_move")?;
            state.scene.objects.insert(name.to_string(), x);
            state.dirty = true;
            Ok(json!({"moved": name}))
        }
    }
}

fn edit_delete(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
    name: &str,
) -> Result<Value, Failure> {
    if !state.scene.objects.contains_key(name) {
        let outcome = run_blood_op(app, prop, &[("op", "delete"), ("name", name)])?;
        expect_script_error(outcome, prop, "edit_delete_missing")?;
        return Ok(json!({"error": "missing"}));
    }
    if planted {
        state.scene.objects.remove(name);
        state.dirty = true;
        return Ok(json!({"planted_bug": "edit-skipped"}));
    }
    let outcome = run_blood_op(app, prop, &[("op", "delete"), ("name", name)])?;
    expect_edit_ok(outcome, prop, "edit_delete")?;
    state.scene.objects.remove(name);
    state.dirty = true;
    Ok(json!({"deleted": name}))
}

fn edit_material(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
    name: &str,
    r: i32,
    update: bool,
) -> Result<Value, Failure> {
    let rs = format!("0.{r}");
    if update {
        match state.scene.materials.get(name).copied() {
            None => {
                let outcome = run_blood_op(
                    app,
                    prop,
                    &[("op", "mat_update"), ("name", name), ("r", rs.as_str())],
                )?;
                expect_script_error(outcome, prop, "edit_mat_update_missing")?;
                Ok(json!({"error": "missing"}))
            }
            Some(current) if current == r => Ok(json!({"skipped": "same"})),
            Some(_) => {
                if planted {
                    state.scene.materials.insert(name.to_string(), r);
                    state.dirty = true;
                    return Ok(json!({"planted_bug": "edit-skipped"}));
                }
                let outcome = run_blood_op(
                    app,
                    prop,
                    &[("op", "mat_update"), ("name", name), ("r", rs.as_str())],
                )?;
                expect_edit_ok(outcome, prop, "edit_mat_update")?;
                state.scene.materials.insert(name.to_string(), r);
                state.dirty = true;
                Ok(json!({"updated": name}))
            }
        }
    } else {
        if state.scene.materials.contains_key(name) {
            return Ok(json!({"skipped": "exists"}));
        }
        if planted {
            state.scene.materials.insert(name.to_string(), r);
            state.dirty = true;
            return Ok(json!({"planted_bug": "edit-skipped"}));
        }
        let outcome = run_blood_op(app, prop, &[("op", "mat"), ("name", name), ("r", rs.as_str())])?;
        expect_edit_ok(outcome, prop, "edit_mat_create")?;
        state.scene.materials.insert(name.to_string(), r);
        state.dirty = true;
        Ok(json!({"created": name}))
    }
}

fn do_save(
    app: &HarnessApp,
    state: &mut Model,
    prop: &str,
    raw_name: &str,
    note: &str,
) -> Result<Value, Failure> {
    let explicit = if raw_name.is_empty() {
        false
    } else {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            let mut c = app.daemon.client()?;
            let reply = c.call("snapshot.save", json!({"name": raw_name}))?;
            let error = reply.expect_err(prop, ErrorCode::ValidationError)?;
            return Ok(json!({"error": error.code.as_str()}));
        }
        true
    };
    let mut params = serde_json::Map::new();
    if explicit {
        params.insert("name".into(), json!(raw_name.trim()));
    }
    if !note.is_empty() {
        params.insert("note".into(), json!(note));
    }
    let mut c = app.daemon.client()?;
    let result = c
        .call("snapshot.save", Value::Object(params))?
        .expect_ok(prop)?;
    let (next_seq, target_name) = if explicit {
        (None, raw_name.trim().to_string())
    } else {
        let mut seq = state.seq;
        loop {
            seq = seq
                .checked_add(1)
                .ok_or_else(|| failure(prop, "auto_seq", "automatic snapshot counter overflow"))?;
            let candidate = format!("snap-{seq:04}");
            if !state.snapshots.contains_key(&candidate) {
                break (Some(seq), candidate);
            }
        }
    };
    let parent = match state.snapshots.get(&target_name) {
        Some(existing) => existing.parent.clone(),
        None => state.current.clone(),
    };
    if result["name"].as_str() != Some(target_name.as_str()) {
        return Err(Failure::mismatch(
            format!("{prop}@save_name"),
            &target_name,
            &result["name"],
        ));
    }
    let expected_parent = parent.as_ref().map_or(Value::Null, |p| json!(p));
    if result["parent"] != expected_parent {
        return Err(Failure::mismatch(
            format!("{prop}@save_parent"),
            expected_parent,
            &result["parent"],
        ));
    }
    let expected_note = if note.is_empty() {
        Value::Null
    } else {
        json!(note)
    };
    if result["note"] != expected_note {
        return Err(Failure::mismatch(
            format!("{prop}@save_note"),
            expected_note,
            &result["note"],
        ));
    }
    if result["object_count"].as_u64() != Some(state.scene.objects.len() as u64) {
        return Err(Failure::mismatch(
            format!("{prop}@save_object_count"),
            state.scene.objects.len() as u64,
            &result["object_count"],
        ));
    }
    if result["bytes"].as_u64().is_none_or(|bytes| bytes == 0) {
        return Err(failure(
            prop,
            "save_bytes",
            format!("snapshot bytes must be positive: {result}"),
        ));
    }
    let created = result["created_at"]
        .as_str()
        .ok_or_else(|| failure(prop, "save_created", format!("created_at missing: {result}")))?;
    if !rfc3339_ok(created) {
        return Err(failure(
            prop,
            "save_created",
            format!("created_at is not RFC3339 UTC: {created}"),
        ));
    }
    let path = result["path"]
        .as_str()
        .ok_or_else(|| failure(prop, "save_path", format!("path missing: {result}")))?;
    if !std::path::Path::new(path).is_file() {
        return Err(failure(
            prop,
            "save_path",
            format!("snapshot file was not written: {path}"),
        ));
    }
    let snap = SnapModel {
        scene: state.scene.clone(),
        parent,
        note: if note.is_empty() {
            None
        } else {
            Some(note.to_string())
        },
    };
    state.snapshots.insert(target_name.clone(), snap);
    if !state.order.contains(&target_name) {
        state.order.push(target_name.clone());
    }
    state.current = Some(target_name);
    if let Some(seq) = next_seq {
        state.seq = seq;
    }
    Ok(json!({"saved": true}))
}

fn do_restore_name(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
    target: &str,
) -> Result<Value, Failure> {
    let Some(snap) = state.snapshots.get(target).cloned() else {
        let mut c = app.daemon.client()?;
        let reply = c.call("snapshot.restore", json!({"name": target}))?;
        let error = reply.expect_err(prop, ErrorCode::NotFound)?;
        return Ok(json!({"error": error.code.as_str()}));
    };
    if planted {
        state.scene = snap.scene;
        state.current = Some(target.to_string());
        state.dirty = false;
        return Ok(json!({"planted_bug": "restore-skipped"}));
    }
    let mut c = app.daemon.client()?;
    let result = c
        .call("snapshot.restore", json!({"name": target}))?
        .expect_ok(prop)?;
    if result["name"] != json!(target) {
        return Err(Failure::mismatch(
            format!("{prop}@restore_name"),
            target,
            &result["name"],
        ));
    }
    if result["object_count"].as_u64() != Some(snap.scene.objects.len() as u64) {
        return Err(Failure::mismatch(
            format!("{prop}@restore_object_count"),
            snap.scene.objects.len() as u64,
            &result["object_count"],
        ));
    }
    state.scene = snap.scene;
    state.current = Some(target.to_string());
    state.dirty = false;
    Ok(json!({"restored": target}))
}

fn find_previous(state: &Model, current: Option<&str>) -> Option<String> {
    if let Some(current) = current
        && let Some(snap) = state.snapshots.get(current)
        && let Some(parent) = snap.parent.as_deref()
        && state.snapshots.contains_key(parent)
    {
        return Some(parent.to_string());
    }
    let before = match current.and_then(|name| state.order.iter().position(|n| n == name)) {
        Some(index) => &state.order[..index],
        None => &state.order[..],
    };
    before
        .iter()
        .rev()
        .find(|name| {
            Some(name.as_str()) != current && state.snapshots.contains_key(name.as_str())
        })
        .cloned()
}

fn walk_back_model(state: &Model, steps: i64) -> Option<String> {
    let steps = steps.max(1);
    let mut cursor = match state.current.as_ref() {
        Some(current) => current.clone(),
        None => {
            let newest = state.order.last().cloned()?;
            if steps == 1 {
                return Some(newest);
            }
            newest
        }
    };
    let remaining = if state.current.is_some() { steps } else { steps - 1 };
    for _ in 0..remaining {
        cursor = find_previous(state, Some(&cursor))?;
    }
    Some(cursor)
}

fn do_restore_steps(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
    steps: i64,
) -> Result<Value, Failure> {
    let Some(target) = walk_back_model(state, -steps) else {
        let mut c = app.daemon.client()?;
        let reply = c.call("snapshot.restore", json!({"steps": steps}))?;
        let error = reply.expect_err(prop, ErrorCode::NotFound)?;
        return Ok(json!({"error": error.code.as_str()}));
    };
    let snap = state
        .snapshots
        .get(&target)
        .cloned()
        .ok_or_else(|| failure(prop, "restore_steps", "target missing from model"))?;
    if planted {
        state.scene = snap.scene;
        state.current = Some(target);
        state.dirty = false;
        return Ok(json!({"planted_bug": "restore-skipped"}));
    }
    let mut c = app.daemon.client()?;
    let result = c
        .call("snapshot.restore", json!({"steps": steps}))?
        .expect_ok(prop)?;
    if result["name"] != json!(target) {
        return Err(Failure::mismatch(
            format!("{prop}@restore_steps_name"),
            &target,
            &result["name"],
        ));
    }
    if result["object_count"].as_u64() != Some(snap.scene.objects.len() as u64) {
        return Err(Failure::mismatch(
            format!("{prop}@restore_steps_objects"),
            snap.scene.objects.len() as u64,
            &result["object_count"],
        ));
    }
    state.scene = snap.scene;
    state.current = Some(target);
    state.dirty = false;
    Ok(json!({"restored_steps": steps}))
}

fn do_restore_current(
    app: &HarnessApp,
    state: &mut Model,
    planted: bool,
    prop: &str,
) -> Result<Value, Failure> {
    let Some(current) = state.current.clone() else {
        let mut c = app.daemon.client()?;
        let reply = c.call("snapshot.restore", json!({}))?;
        let error = reply.expect_err(prop, ErrorCode::InvalidState)?;
        return Ok(json!({"error": error.code.as_str()}));
    };
    let snap = state
        .snapshots
        .get(&current)
        .cloned()
        .ok_or_else(|| failure(prop, "restore_current", "current missing from model"))?;
    if planted {
        state.scene = snap.scene;
        state.dirty = false;
        return Ok(json!({"planted_bug": "restore-skipped"}));
    }
    let mut c = app.daemon.client()?;
    let result = c
        .call("snapshot.restore", json!({}))?
        .expect_ok(prop)?;
    if result["name"] != json!(current) {
        return Err(Failure::mismatch(
            format!("{prop}@restore_current_name"),
            &current,
            &result["name"],
        ));
    }
    if result["object_count"].as_u64() != Some(snap.scene.objects.len() as u64) {
        return Err(Failure::mismatch(
            format!("{prop}@restore_current_objects"),
            snap.scene.objects.len() as u64,
            &result["object_count"],
        ));
    }
    state.scene = snap.scene;
    state.dirty = false;
    Ok(json!({"restored_current": current}))
}

fn do_diff(
    app: &HarnessApp,
    state: &Model,
    prop: &str,
    raw_name: Option<&str>,
) -> Result<Value, Failure> {
    let mut c = app.daemon.client()?;
    let params = match raw_name {
        Some(name) => json!({"name": name}),
        None => json!({}),
    };
    let reply = c.call("snapshot.diff", params)?;
    let target = match raw_name {
        Some(name) if !name.trim().is_empty() => Some(name.trim().to_string()),
        _ => state.current.clone(),
    };
    let Some(target) = target else {
        let error = reply.expect_err(prop, ErrorCode::InvalidState)?;
        return Ok(json!({"error": error.code.as_str()}));
    };
    let Some(snap) = state.snapshots.get(&target) else {
        let error = reply.expect_err(prop, ErrorCode::NotFound)?;
        return Ok(json!({"error": error.code.as_str()}));
    };
    let diff = reply.expect_ok(prop)?;
    check_diff(prop, &diff, &target, &snap.scene, &state.scene)?;
    Ok(json!({"diff": target}))
}

fn do_reset(
    app: &HarnessApp,
    state: &mut Model,
    prop: &str,
    clear: bool,
) -> Result<Value, Failure> {
    let mut c = app.daemon.client()?;
    let result = c
        .call("session.reset", json!({"clear_snapshots": clear}))?
        .expect_ok(prop)?;
    if result["object_count"] != json!(0) {
        return Err(Failure::mismatch(
            format!("{prop}@reset_objects"),
            0,
            &result["object_count"],
        ));
    }
    state.scene = SceneModel::default();
    state.dirty = false;
    if clear {
        state.snapshots.clear();
        state.order.clear();
        state.current = None;
        state.seq = 0;
    }
    Ok(json!({"reset": clear}))
}

impl AppTest for SnapshotMachine {
    type App = HarnessApp;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: self.id.into(),
            description: Some(self.description.into()),
            max_steps: Some(12),
            bug: Some(self.bug.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("mbt-t04").map_err(|e| {
            failure(self.prop, "open", format!("sandbox creation failed: {e:#}"))
        })?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct(SESSION))?;
        let mut c = daemon.client()?;
        let result = c
            .call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok(self.prop)?;
        if result["object_count"] != json!(0) {
            return Err(Failure::mismatch(
                format!("{}@open_objects", self.prop),
                0,
                &result["object_count"],
            ));
        }
        ctx.state = Model::default();
        Ok(HarnessApp { daemon, _sb: sb })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let (edit, save, restore, diff, reset) = self.weights();
        let mut out: Vec<Choice<Self::Action>> = Vec::with_capacity(24);
        out.push(
            Choice::generated(
                "CreateBox",
                g::object([
                    ("op", g::constant("CreateBox")),
                    ("name", g::element(["A", "B", "C", "D"])),
                    ("x", g::int(-3, 3)),
                ]),
            )
            .weight(edit),
        );
        out.push(
            Choice::generated(
                "Move",
                g::object([
                    ("op", g::constant("Move")),
                    ("name", g::element(["A", "B", "C", "D"])),
                    ("x", g::int(-3, 3)),
                ]),
            )
            .weight(edit),
        );
        out.push(
            Choice::generated(
                "Delete",
                g::object([
                    ("op", g::constant("Delete")),
                    ("name", g::element(["A", "B", "C", "D"])),
                ]),
            )
            .weight(edit),
        );
        out.push(
            Choice::generated(
                "MatCreate",
                g::object([
                    ("op", g::constant("MatCreate")),
                    ("name", g::element(["Red", "Blue", "Clay"])),
                    ("r", g::int(1, 4)),
                ]),
            )
            .weight(edit),
        );
        out.push(
            Choice::generated(
                "MatUpdate",
                g::object([
                    ("op", g::constant("MatUpdate")),
                    ("name", g::element(["Red", "Blue", "Clay"])),
                    ("r", g::int(1, 4)),
                ]),
            )
            .weight(edit),
        );
        out.push(
            Choice::generated(
                "Save",
                g::object([
                    ("op", g::constant("Save")),
                    ("name", g::element(["", "base", "mid", "top", "a b"])),
                    ("note", g::element(["", "first note", "rev"])),
                ]),
            )
            .weight(save),
        );
        for name in &ctx.state.order {
            out.push(Choice::exact(Op::RestoreName { name: name.clone() }).weight(restore));
            out.push(Choice::exact(Op::DiffName { name: name.clone() }).weight(diff));
        }
        out.push(
            Choice::generated(
                "RestoreNameUnknown",
                g::object([
                    ("op", g::constant("RestoreName")),
                    ("name", g::constant("ghost")),
                ]),
            )
            .weight(1),
        );
        out.push(Choice::exact(Op::RestoreSteps { steps: -1 }).weight(restore));
        out.push(
            Choice::generated(
                "RestoreSteps",
                g::object([
                    ("op", g::constant("RestoreSteps")),
                    ("steps", g::int(-4, -1)),
                ]),
            )
            .weight(restore),
        );
        out.push(Choice::exact(Op::RestoreCurrent).weight(restore.clamp(1, 3)));
        out.push(Choice::exact(Op::DiffCurrent).weight(diff));
        out.push(
            Choice::generated(
                "DiffNameUnknown",
                g::object([
                    ("op", g::constant("DiffName")),
                    ("name", g::constant("ghost")),
                ]),
            )
            .weight(1),
        );
        out.push(Choice::exact(Op::ResetKeep).weight(reset));
        out.push(Choice::exact(Op::ResetClear).weight(reset));
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let planted = ctx.bug(self.bug);
        let prop = self.prop;
        match action {
            Op::CreateBox { name, x } => {
                edit_create(app, &mut ctx.state, planted, prop, &name, x)
            }
            Op::Move { name, x } => edit_move(app, &mut ctx.state, planted, prop, &name, x),
            Op::Delete { name } => edit_delete(app, &mut ctx.state, planted, prop, &name),
            Op::MatCreate { name, r } => {
                edit_material(app, &mut ctx.state, planted, prop, &name, r, false)
            }
            Op::MatUpdate { name, r } => {
                edit_material(app, &mut ctx.state, planted, prop, &name, r, true)
            }
            Op::Save { name, note } => do_save(app, &mut ctx.state, prop, &name, &note),
            Op::RestoreName { name } => {
                do_restore_name(app, &mut ctx.state, planted, prop, &name)
            }
            Op::RestoreSteps { steps } => {
                do_restore_steps(app, &mut ctx.state, planted, prop, steps)
            }
            Op::RestoreCurrent => do_restore_current(app, &mut ctx.state, planted, prop),
            Op::DiffName { name } => do_diff(app, &ctx.state, prop, Some(&name)),
            Op::DiffCurrent => do_diff(app, &ctx.state, prop, None),
            Op::ResetKeep => do_reset(app, &mut ctx.state, prop, false),
            Op::ResetClear => do_reset(app, &mut ctx.state, prop, true),
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        check_model(app, &ctx.state, self.prop)
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
