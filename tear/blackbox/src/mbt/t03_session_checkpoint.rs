//! M-BB-03-1: model-based session checkpoint / save / open / snapshot lifecycle
//! (`bb_t03_session_checkpoint`), with a real planted copy-save fault.

use ba_tear_bb::oracles::read_blend;
use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "save-copy-moves-active-file";
const SESSION: &str = "mbt";

const EDIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.5)
    let m = s.material(name, baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box(name, 1.0, 1.0, 1.0)?.at(x, y, z)?.mat(m)?
}
"#;

type R<T> = std::result::Result<T, Failure>;

fn at<T>(name: &str, result: R<T>) -> R<T> {
    result.map_err(|error| Failure::assert(name, error.to_string()))
}

fn query_digest(client: &mut ba_tear_bb::Client) -> R<String> {
    let info = at(
        "M-BB-03-1@digest-info",
        client.ok("session.info", json!({"digest": true})),
    )?;
    let digest = info["digest"]["scene"]
        .as_str()
        .ok_or_else(|| Failure::assert("M-BB-03-1@digest", format!("missing digest in {info}")))?;
    if digest.len() != 16 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Failure::assert(
            "M-BB-03-1@digest",
            format!("malformed digest {digest}"),
        ));
    }
    Ok(digest.to_owned())
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(SessionCheckpoint)]
}

struct SessionCheckpoint;

struct App {
    // Declared before the sandbox so the daemon drops first.
    daemon: Daemon,
    sb: Sandbox,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct FileModel {
    path: String,
    digest: String,
    objects: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SnapModel {
    name: String,
    note: String,
    digest: String,
    objects: Vec<String>,
    parent: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Model {
    digest: String,
    dirty: bool,
    filepath: String,
    objects: Vec<String>,
    next_edit: u32,
    save_seq: u32,
    files: BTreeMap<String, FileModel>,
    snapshots: Vec<SnapModel>,
    current_snapshot: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Reset {
        width: u32,
        height: u32,
        samples: u32,
        fps: u32,
    },
    Edit,
    Save {
        slot: u8,
        copy: bool,
        compress: bool,
    },
    Open {
        slot: u8,
    },
    SnapSave {
        name: String,
        note: String,
    },
    SnapRestore {
        name: String,
    },
}

impl AppTest for SessionCheckpoint {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t03_session_checkpoint".into(),
            description: Some(
                "Session reset/edit/save/open/snapshot lifecycle against an independent model; \
                 planted bug makes a copy save move the active filepath and clear dirty"
                    .into(),
            ),
            max_steps: Some(14),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Model>) -> R<App> {
        let sb = Sandbox::new("t03-mbt")
            .map_err(|error| Failure::assert("M-BB-03-1@open", format!("{error:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct(SESSION))
            .map_err(|error| Failure::assert("M-BB-03-1@open", error.to_string()))?;
        let app = App { daemon, sb };
        {
            let mut client = app.daemon.client()?;
            let _ = at(
                "M-BB-03-1@boot-reset",
                client.ok("session.reset", json!({})),
            )?;
            let digest = query_digest(&mut client)?;
            ctx.state = Model {
                digest,
                ..Model::default()
            };
        }
        Ok(app)
    }

    fn choices(&self, _app: &App, ctx: &Ctx<Model>) -> Vec<Choice<Op>> {
        let mut out = vec![
            Choice::generated(
                "Edit",
                g::object([("op", g::constant("Edit"))]),
            )
            .weight(6),
            Choice::generated(
                "SaveCopy",
                g::object([
                    ("op", g::constant("Save")),
                    ("slot", g::element(vec![0u8, 1u8])),
                    ("copy", g::constant(true)),
                    ("compress", g::boolean()),
                ]),
            )
            .weight(6),
            Choice::generated(
                "SaveActive",
                g::object([
                    ("op", g::constant("Save")),
                    ("slot", g::element(vec![0u8, 1u8])),
                    ("copy", g::constant(false)),
                    ("compress", g::boolean()),
                ]),
            )
            .weight(3),
            Choice::generated(
                "SnapSave",
                g::object([
                    ("op", g::constant("SnapSave")),
                    ("name", g::element(vec!["a", "b", "c"])),
                    ("note", g::alphanumeric().min_len(1).max_len(8)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "Reset",
                g::object([
                    ("op", g::constant("Reset")),
                    ("width", g::element(vec![64u32, 160, 320])),
                    ("height", g::element(vec![48u32, 90, 180])),
                    ("samples", g::element(vec![1u32, 4, 8])),
                    ("fps", g::element(vec![12u32, 24, 30])),
                ]),
            )
            .weight(2),
        ];
        if !ctx.state.files.is_empty() {
            let slots: Vec<u8> = ctx
                .state
                .files
                .keys()
                .filter_map(|key| key.parse::<u8>().ok())
                .collect();
            out.push(
                Choice::generated(
                    "Open",
                    g::object([
                        ("op", g::constant("Open")),
                        ("slot", g::element(slots)),
                    ]),
                )
                .weight(3),
            );
        }
        if !ctx.state.snapshots.is_empty() {
            let names: Vec<String> = ctx
                .state
                .snapshots
                .iter()
                .map(|snapshot| snapshot.name.clone())
                .collect();
            out.push(
                Choice::generated(
                    "SnapRestore",
                    g::object([
                        ("op", g::constant("SnapRestore")),
                        ("name", g::element(names)),
                    ]),
                )
                .weight(3),
            );
        }
        out
    }

    fn act(&self, app: &mut App, action: Op, ctx: &mut Ctx<Model>) -> R<Value> {
        let mut client = app.daemon.client()?;
        let reply = match action {
            Op::Reset {
                width,
                height,
                samples,
                fps,
            } => {
                let result = at(
                    "M-BB-03-1@reset",
                    client.ok(
                        "session.reset",
                        json!({"width": width, "height": height, "samples": samples, "fps": fps}),
                    ),
                )?;
                if result["resolution"] != json!([width, height, 100])
                    || result["fps"].as_u64() != Some(u64::from(fps))
                {
                    return Err(Failure::assert(
                        "M-BB-03-1@reset-result",
                        format!("unexpected reset result {result}"),
                    ));
                }
                let digest = query_digest(&mut client)?;
                ctx.state.objects.clear();
                ctx.state.dirty = false;
                ctx.state.filepath.clear();
                ctx.state.digest = digest;
                json!({"op": "Reset"})
            }
            Op::Edit => {
                ctx.state.next_edit += 1;
                let name = format!("Box{}", ctx.state.next_edit);
                let x = f64::from(ctx.state.next_edit) * 0.5 - 1.0;
                let result = at(
                    "M-BB-03-1@edit",
                    client.ok(
                        "program.run",
                        json!({
                            "code": EDIT_SCRIPT,
                            "args": [
                                format!("name={name}"),
                                format!("x={x:.4}"),
                                "y=0.0000",
                                "z=0.5000",
                            ],
                            "include_qa": false,
                        }),
                    ),
                )?;
                if result["ok"] != true {
                    return Err(Failure::assert(
                        "M-BB-03-1@edit-ok",
                        format!("program.run failed: {result}"),
                    ));
                }
                let before = ctx.state.digest.clone();
                let digest = query_digest(&mut client)?;
                if digest == before {
                    return Err(Failure::assert(
                        "M-BB-03-1@edit-digest",
                        "scene edit did not change digest",
                    ));
                }
                ctx.state.objects.push(name);
                ctx.state.dirty = true;
                ctx.state.digest = digest;
                json!({"op": "Edit"})
            }
            Op::Save {
                slot,
                copy,
                compress,
            } => {
                ctx.state.save_seq += 1;
                let path = app
                    .sb
                    .path(format!("mbt-{slot}-{}.blend", ctx.state.save_seq));
                let path_s = path.to_string_lossy().into_owned();
                let backend_copy = if ctx.bug(BUG) && copy { false } else { copy };
                let result = at(
                    "M-BB-03-1@save",
                    client.ok(
                        "session.save",
                        json!({"path": path_s, "copy": backend_copy, "compress": compress}),
                    ),
                )?;
                let meta = fs::metadata(&path).map_err(|error| {
                    Failure::assert("M-BB-03-1@save-stat", error.to_string())
                })?;
                if result["bytes"].as_u64() != Some(meta.len()) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@save-bytes",
                        meta.len(),
                        result["bytes"].clone(),
                    ));
                }
                let blend = read_blend(&path).map_err(|error| {
                    Failure::assert("M-BB-03-1@save-oracle", format!("{error:#}"))
                })?;
                let expected_compression = if compress { "zstd" } else { "none" };
                if blend.version != 503
                    || !blend.has_dna1
                    || !blend.has_endb
                    || blend.compressed != expected_compression
                {
                    return Err(Failure::assert(
                        "M-BB-03-1@save-oracle",
                        format!("blend oracle mismatch for {}", path.display()),
                    ));
                }
                ctx.state.files.insert(
                    slot.to_string(),
                    FileModel {
                        path: path_s.clone(),
                        digest: ctx.state.digest.clone(),
                        objects: ctx.state.objects.clone(),
                    },
                );
                if !copy {
                    ctx.state.dirty = false;
                    ctx.state.filepath = path_s;
                }
                json!({"op": "Save", "copy": copy, "compress": compress})
            }
            Op::Open { slot } => {
                let saved = ctx
                    .state
                    .files
                    .get(&slot.to_string())
                    .cloned()
                    .ok_or_else(|| {
                        Failure::assert(
                            "M-BB-03-1@open-state",
                            format!("no model file for slot {slot}"),
                        )
                    })?;
                let result = at(
                    "M-BB-03-1@open",
                    client.ok("session.open", json!({"path": saved.path.clone()})),
                )?;
                if result["object_count"].as_u64() != Some(saved.objects.len() as u64) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@open-count",
                        saved.objects.len() as u64,
                        result["object_count"].clone(),
                    ));
                }
                if result["dirty"].as_bool() != Some(false) {
                    return Err(Failure::assert(
                        "M-BB-03-1@open-dirty",
                        format!("open did not produce a clean scene: {result}"),
                    ));
                }
                ctx.state.objects = saved.objects;
                ctx.state.digest = saved.digest;
                ctx.state.dirty = false;
                ctx.state.filepath = saved.path;
                json!({"op": "Open"})
            }
            Op::SnapSave { name, note } => {
                let result = at(
                    "M-BB-03-1@snap-save",
                    client.ok("snapshot.save", json!({"name": name, "note": note})),
                )?;
                let expected_parent = ctx
                    .state
                    .snapshots
                    .iter()
                    .find(|snapshot| snapshot.name == name)
                    .map_or_else(
                        || ctx.state.current_snapshot.clone(),
                        |snapshot| snapshot.parent.clone(),
                    );
                if result["name"] != json!(name.clone()) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@snap-name",
                        name.clone(),
                        result["name"].clone(),
                    ));
                }
                if result["parent"] != json!(expected_parent.clone()) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@snap-parent",
                        expected_parent.clone(),
                        result["parent"].clone(),
                    ));
                }
                if result["object_count"].as_u64() != Some(ctx.state.objects.len() as u64) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@snap-count",
                        ctx.state.objects.len() as u64,
                        result["object_count"].clone(),
                    ));
                }
                if let Some(existing) = ctx
                    .state
                    .snapshots
                    .iter_mut()
                    .find(|snapshot| snapshot.name == name)
                {
                    existing.note = note.clone();
                    existing.digest = ctx.state.digest.clone();
                    existing.objects = ctx.state.objects.clone();
                } else {
                    ctx.state.snapshots.push(SnapModel {
                        name: name.clone(),
                        note: note.clone(),
                        digest: ctx.state.digest.clone(),
                        objects: ctx.state.objects.clone(),
                        parent: expected_parent,
                    });
                }
                ctx.state.current_snapshot = Some(name);
                json!({"op": "SnapSave"})
            }
            Op::SnapRestore { name } => {
                let snapshot = ctx
                    .state
                    .snapshots
                    .iter()
                    .find(|snapshot| snapshot.name == name)
                    .cloned()
                    .ok_or_else(|| {
                        Failure::assert(
                            "M-BB-03-1@snap-state",
                            format!("no model snapshot {name}"),
                        )
                    })?;
                let result = at(
                    "M-BB-03-1@snap-restore",
                    client.ok("snapshot.restore", json!({"name": name})),
                )?;
                if result["name"] != json!(name.clone()) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@restore-name",
                        name.clone(),
                        result["name"].clone(),
                    ));
                }
                if result["object_count"].as_u64() != Some(snapshot.objects.len() as u64) {
                    return Err(Failure::mismatch(
                        "M-BB-03-1@restore-count",
                        snapshot.objects.len() as u64,
                        result["object_count"].clone(),
                    ));
                }
                ctx.state.objects = snapshot.objects;
                ctx.state.digest = snapshot.digest;
                ctx.state.dirty = false;
                ctx.state.current_snapshot = Some(name);
                json!({"op": "SnapRestore"})
            }
        };
        Ok(reply)
    }

    fn check(&self, app: &App, ctx: &Ctx<Model>) -> R<()> {
        let mut client = app.daemon.client()?;
        let info = at(
            "M-BB-03-1@info",
            client.ok("session.info", json!({"digest": true})),
        )?;
        if info["dirty"].as_bool() != Some(ctx.state.dirty) {
            return Err(Failure::mismatch(
                "M-BB-03-1@dirty",
                ctx.state.dirty,
                info["dirty"].clone(),
            ));
        }
        let filepath = info["filepath"].as_str().unwrap_or("");
        if filepath != ctx.state.filepath {
            return Err(Failure::mismatch(
                "M-BB-03-1@filepath",
                ctx.state.filepath.clone(),
                filepath.to_owned(),
            ));
        }
        let digest = info["digest"]["scene"].as_str().unwrap_or("");
        if digest != ctx.state.digest {
            return Err(Failure::mismatch(
                "M-BB-03-1@digest",
                ctx.state.digest.clone(),
                digest.to_owned(),
            ));
        }
        let current = info["current_snapshot"].as_str().map(str::to_owned);
        if current != ctx.state.current_snapshot {
            return Err(Failure::mismatch(
                "M-BB-03-1@current-snapshot",
                ctx.state.current_snapshot.clone(),
                current,
            ));
        }
        let rows = info["snapshots"].as_array().cloned().unwrap_or_default();
        if rows.len() != ctx.state.snapshots.len() {
            return Err(Failure::mismatch(
                "M-BB-03-1@snapshot-count",
                ctx.state.snapshots.len(),
                rows.len(),
            ));
        }
        for (want, got) in ctx.state.snapshots.iter().zip(rows.iter()) {
            if got["name"].as_str() != Some(want.name.as_str()) {
                return Err(Failure::mismatch(
                    "M-BB-03-1@snapshot-order",
                    want.name.clone(),
                    got["name"].clone(),
                ));
            }
            if got["object_count"].as_u64() != Some(want.objects.len() as u64) {
                return Err(Failure::mismatch(
                    "M-BB-03-1@snapshot-objects",
                    want.objects.len() as u64,
                    got["object_count"].clone(),
                ));
            }
            if got["note"].as_str() != Some(want.note.as_str()) {
                return Err(Failure::mismatch(
                    "M-BB-03-1@snapshot-note",
                    want.note.clone(),
                    got["note"].clone(),
                ));
            }
            let is_current = ctx.state.current_snapshot.as_deref() == Some(want.name.as_str());
            if got["current"].as_bool() != Some(is_current) {
                return Err(Failure::mismatch(
                    "M-BB-03-1@snapshot-current",
                    is_current,
                    got["current"].clone(),
                ));
            }
        }
        let scene = at(
            "M-BB-03-1@scene",
            client.ok("scene.inspect", json!({"detail": true})),
        )?;
        if scene["objects_total"].as_u64() != Some(ctx.state.objects.len() as u64) {
            return Err(Failure::mismatch(
                "M-BB-03-1@objects-count",
                ctx.state.objects.len() as u64,
                scene["objects_total"].clone(),
            ));
        }
        let mut names: Vec<String> = scene["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|row| row["name"].as_str().map(str::to_owned))
            .collect();
        names.sort();
        let mut want = ctx.state.objects.clone();
        want.sort();
        if names != want {
            return Err(Failure::mismatch("M-BB-03-1@objects", want, names));
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
