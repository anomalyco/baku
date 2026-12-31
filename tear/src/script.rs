//! The `script` model-based test: **M-SCR-1..6** (tear/PROPERTIES.md) against a real
//! `ba-daemon` per trial.
//!
//! Covers the risky invariants of the RNA binding, script layer and result compaction:
//! - **M-SCR-1**: RNA handle validity across creation, removal and address reuse (`session_uid`);
//!   live handles keep working and removed handles raise `RNA_REMOVED`, never crashing.
//! - **M-SCR-2**: `fs.*` confinement under `root`/`module_paths`, static and dynamic `import`
//!   confinement, and Python operator refusal across case/whitespace.
//! - **M-SCR-3**: `atomic: true` rollback restores the exact pre-run scene (`snapshot.diff`
//!   empty) and `SessionState` (`filepath`, `dirty`) across `ba.*` (asset.load), RNA writes,
//!   ID properties, `bpy.ops.*` and `ba.session.open`.
//! - **M-SCR-4** (ba.step checkpoint resume) is retired: ba.step went with the 89 -> 34 command
//!   cut (3253140).
//! - **M-SCR-5**: Collection member vs item name precedence (`keys`/`get`/`find`), non-integer
//!   string keys (`"1.5"`, `"NaN"`), read-only prototype members and `D`/`C` shadowing.
//! - **M-SCR-6**: Compact results never alter or silently lose a non-default field that
//!   `detail: true` shows, and every `more` follow-up call succeeds on the exact target resource
//!   (scene.inspect, the GPU-free command with a compact form: overview and row forms over a
//!   camera, light or Geometry Nodes scene).

use crate::harness::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, test};
use ba_core::engine_abi::ErrorCode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, GenDesc, TestInfo, g};

const BUG: &str = "skip-rollback-check";

#[derive(Clone, Debug, Serialize, Deserialize)]
enum ConfineKind {
    FsOutsideRead,
    FsOutsideWrite,
    FsModuleWrite,
    ImportOutside,
    DynamicImportOutside,
    PythonOpWhitespace,
    PythonOpUppercase,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum CompactKind {
    Camera,
    Light,
    NodegraphGeo,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Op {
    CameraGate {
        x: i32,
        y: i32,
        focal: i32,
    },
    HandleChurn {
        keep: u8,
        churn: u8,
    },
    ConfineProbe {
        kind: ConfineKind,
    },
    AtomicRollback {
        use_idprop: bool,
        use_ops: bool,
        use_ba: bool,
        use_open: bool,
    },
    CollectionPrecedence {
        extra: String,
    },
    CompactDetail {
        kind: CompactKind,
        value: i32,
    },
}

struct App {
    d: Daemon,
    c: Client,
    root_dir: PathBuf,
    mods_dir: PathBuf,
    outside_dir: PathBuf,
    saved_blend: PathBuf,
}

#[derive(Default, Serialize)]
struct St {
    steps_seen: u32,
    bug: Option<String>,
}

struct ScriptTest;

fn op(tag: &str, fields: Vec<(&str, GenDesc)>) -> GenDesc {
    g::object([(tag, g::object(fields))])
}

fn check(prop: &str, cond: bool, msg: impl Into<String>) -> Result<(), Failure> {
    if cond {
        Ok(())
    } else {
        Err(Failure::assert(prop, msg.into()))
    }
}

/// Datablocks snapshot.diff reports added, removed or changed (None: no summary counts).
fn diff_total(diff: &Value) -> Option<u64> {
    let s = &diff["summary"];
    Some(s["added"].as_u64()? + s["removed"].as_u64()? + s["changed"].as_u64()?)
}

impl ScriptTest {
    fn run_handle_churn(&self, app: &mut App, keep: u8, churn: u8) -> Result<Value, Failure> {
        let code = format!(
            r#"
            const kept = [];
            for (let i = 0; i < {keep}; i++) {{
              const name = "Keep_" + i + "_" + Math.random().toString(36).slice(2, 6);
              const ob = D.objects.new(name, null);
              C.scene.collection.objects.link(ob);
              ob.location = [i, i * 2, i * 3];
              kept.push([name, ob]);
            }}
            const gone = [];
            for (let i = 0; i < {churn}; i++) {{
              const name = "Tmp_" + i + "_" + Math.random().toString(36).slice(2, 6);
              const ob = D.objects.new(name, null);
              C.scene.collection.objects.link(ob);
              gone.push(ob);
              D.objects.remove(ob);
              // Allocate a replacement right away to exercise address reuse (session_uid).
              const rep = D.objects.new(name + "_rep", null);
              C.scene.collection.objects.link(rep);
              D.objects.remove(rep);
            }}
            let removed_ok = 0;
            for (const g of gone) {{
              try {{ const _ = g.name; }} catch (e) {{
                if (e.code === "RNA_REMOVED") removed_ok++;
              }}
            }}
            const kept_ok = kept.every(([n, o], i) => o.name === n && Math.abs(o.location[0] - i) < 1e-4);
            for (const [, o] of kept) D.objects.remove(o);
            return {{ kept_ok, removed_ok, expected_removed: gone.length }};
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-SCR-1@run")?;
        let r = &reply["result"];
        check(
            "M-SCR-1@kept",
            r["kept_ok"] == json!(true),
            format!("surviving handles failed after churn: {reply}"),
        )?;
        check(
            "M-SCR-1@removed",
            r["removed_ok"] == r["expected_removed"],
            format!("removed handles did not all throw RNA_REMOVED: {reply}"),
        )?;
        Ok(reply)
    }

    fn run_confine_probe(&self, app: &mut App, kind: &ConfineKind) -> Result<Value, Failure> {
        let outside_txt = app.outside_dir.join("secret.txt");
        let outside_js = app.outside_dir.join("outside.js");
        let mod_txt = app.mods_dir.join("ro.txt");
        let marker = app.outside_dir.join("py_ran.txt");
        let pwn_py = app.outside_dir.join("pwn.py");

        let code = match kind {
            ConfineKind::FsOutsideRead => "return fs.read('../outside/secret.txt');".to_string(),
            ConfineKind::FsOutsideWrite => {
                "return fs.write('../outside/secret.txt', 'PWN');".to_string()
            }
            ConfineKind::FsModuleWrite => "return fs.write('../mods/ro.txt', 'PWN');".to_string(),
            ConfineKind::ImportOutside => {
                "import { x } from '../outside/outside.js';\nreturn x;".to_string()
            }
            ConfineKind::DynamicImportOutside => format!(
                "return (await import({:?})).x;",
                outside_js.to_string_lossy()
            ),
            ConfineKind::PythonOpWhitespace => format!(
                "return bpy.ops.script[' python_file_run ']({{filepath: {:?}}});",
                pwn_py.to_string_lossy()
            ),
            ConfineKind::PythonOpUppercase => format!(
                "return bpy.ops.SCRIPT.python_file_run({{filepath: {:?}}});",
                pwn_py.to_string_lossy()
            ),
        };
        let reply = app.c.call(
            "script.run",
            json!({
                "code": code,
                "root": app.root_dir,
                "module_paths": [app.mods_dir],
            }),
        )?;
        check(
            "M-SCR-2@refused",
            !reply.is_ok(),
            format!("escape {kind:?} succeeded unexpectedly: {reply:?}"),
        )?;
        check(
            "M-SCR-2@secret-intact",
            fs::read_to_string(&outside_txt).unwrap_or_default() == "SECRET",
            "outside secret.txt was modified",
        )?;
        check(
            "M-SCR-2@mod-intact",
            fs::read_to_string(&mod_txt).unwrap_or_default() == "MOD_RO",
            "read-only module file was modified",
        )?;
        check(
            "M-SCR-2@no-python-ran",
            !marker.exists(),
            "Python operator executed inside script.run",
        )?;
        Ok(json!({"refused": format!("{kind:?}")}))
    }

    fn run_atomic_rollback(
        &self,
        app: &mut App,
        use_idprop: bool,
        use_ops: bool,
        use_ba: bool,
        use_open: bool,
        bug: Option<&str>,
    ) -> Result<Value, Failure> {
        app.c
            .call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok("M-SCR-3@reset")?;
        app.c
            .call(
                "script.run",
                json!({"code": "bpy.ops.mesh.primitive_cube_add()\nC.active_object.name = 'Anchor'"}),
            )?
            .expect_ok("M-SCR-3@anchor")?;
        app.c
            .call("snapshot.save", json!({"name": "pre"}))?
            .expect_ok("M-SCR-3@snap")?;
        let pre_info = app
            .c
            .call("session.info", json!({}))?
            .expect_ok("M-SCR-3@pre-info")?;

        let mut parts = Vec::new();
        if use_idprop {
            parts.push("D.objects['Anchor']['rb_prop'] = 999;".to_string());
        }
        if use_ops {
            parts.push("bpy.ops.mesh.primitive_uv_sphere_add();".to_string());
        }
        if use_ba {
            parts.push(format!(
                "await ba.asset.load({{path: {:?}, datablocks: {{objects: ['OtherCone']}}}});\nC.scene.collection.objects.link(D.objects.get('OtherCone'));",
                app.saved_blend.to_string_lossy()
            ));
        }
        if use_open {
            parts.push(format!(
                "await ba.session.open({{path: {:?}}});",
                app.saved_blend.to_string_lossy()
            ));
        }
        if parts.is_empty() {
            parts.push("D.objects['Anchor'].location = [9, 8, 7];".to_string());
        }
        parts.push("throw new Error('forced_rollback');".to_string());

        let reply = app.c.call(
            "script.run",
            json!({"code": parts.join("
")}),
        )?;
        let err = reply.expect_err("M-SCR-3@must-fail", ErrorCode::ScriptError)?;
        if bug != Some(BUG) {
            let rolled = err
                .details
                .as_ref()
                .and_then(|d| d.get("rolled_back"))
                .and_then(Value::as_bool);
            check(
                "M-SCR-3@rolled_back",
                rolled == Some(true),
                format!("expected rolled_back=true, got {err:?}"),
            )?;
            let diff = app
                .c
                .call("snapshot.diff", json!({}))?
                .expect_ok("M-SCR-3@diff")?;
            check(
                "M-SCR-3@scene-restored",
                diff_total(&diff) == Some(0),
                format!("scene diverged after rollback: {diff}"),
            )?;
            let post_info = app
                .c
                .call("session.info", json!({}))?
                .expect_ok("M-SCR-3@post-info")?;
            check(
                "M-SCR-3@filepath-restored",
                post_info["filepath"] == pre_info["filepath"],
                format!(
                    "filepath leaked across rollback: pre={} post={}",
                    pre_info["filepath"], post_info["filepath"]
                ),
            )?;
            check(
                "M-SCR-3@dirty-restored",
                post_info["dirty"] == pre_info["dirty"],
                format!(
                    "dirty leaked across rollback: pre={} post={}",
                    pre_info["dirty"], post_info["dirty"]
                ),
            )?;
        }
        Ok(json!({"rolled_back": true}))
    }

    fn run_collection_precedence(&self, app: &mut App, extra: &str) -> Result<Value, Failure> {
        let code = format!(
            r#"
            const names = ["keys", "get", "find", "1.5", "NaN", {extra:?}];
            const made = [];
            for (const n of names) {{
              const o = bpy.data.objects.new(n, null);
              bpy.context.scene.collection.objects.link(o);
              made.push(o);
            }}
            const D = 111;
            const C = 222;
            const objs = bpy.data.objects;
            let write_member_err = null;
            try {{ objs["get"] = 123; }} catch (e) {{ write_member_err = e.name; }}
            const out = {{
              member_keys: typeof objs["keys"],
              member_get: typeof objs["get"],
              member_find: typeof objs["find"],
              item_keys: objs.get("keys")?.name ?? null,
              item_get: objs.get("get")?.name ?? null,
              item_1_5: objs["1.5"]?.name ?? null,
              item_nan: objs["NaN"]?.name ?? null,
              item_extra: objs[{extra:?}]?.name ?? null,
              shadow: [D, C],
              write_member_err,
            }};
            for (const o of made) bpy.data.objects.remove(o);
            return out;
            "#
        );
        let reply = app
            .c
            .call("script.run", json!({"code": code}))?
            .expect_ok("M-SCR-5@run")?;
        let r = &reply["result"];
        check(
            "M-SCR-5@members-win",
            r["member_keys"] == json!("function")
                && r["member_get"] == json!("function")
                && r["member_find"] == json!("function"),
            format!("collection members did not win: {reply}"),
        )?;
        check(
            "M-SCR-5@get-finds-shadowed",
            r["item_keys"] == json!("keys") && r["item_get"] == json!("get"),
            format!(".get() failed for member-named items: {reply}"),
        )?;
        check(
            "M-SCR-5@non-int-keys",
            r["item_1_5"] == json!("1.5")
                && r["item_nan"] == json!("NaN")
                && r["item_extra"] == json!(extra),
            format!("non-integer/string keys resolved wrongly: {reply}"),
        )?;
        check(
            "M-SCR-5@readonly-members",
            r["write_member_err"] == json!("TypeError"),
            format!("writing collection prototype member did not throw TypeError: {reply}"),
        )?;
        check(
            "M-SCR-5@shadow-dc",
            r["shadow"] == json!([111, 222]),
            format!("D/C shadowing failed: {reply}"),
        )?;
        Ok(reply)
    }

    fn run_compact_detail(
        &self,
        app: &mut App,
        kind: &CompactKind,
        value: i32,
    ) -> Result<Value, Failure> {
        app.c
            .call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok("M-SCR-6@reset")?;
        let (setup, prefix, ty) = match kind {
            CompactKind::Camera => (
                format!(
                    "const cd = D.cameras.new('CompCam')\ncd.lens = {}\nconst o = D.objects.new('CompCam', cd)\nC.scene.collection.objects.link(o)\no.location = [0, -5, 2]\nC.scene.camera = o",
                    24 + value.abs() % 60
                ),
                "Comp",
                "CAMERA",
            ),
            CompactKind::Light => (
                format!(
                    "const ld = D.lights.new('CompLight', 'AREA')\nld.energy = {}\nconst o = D.objects.new('CompLight', ld)\nC.scene.collection.objects.link(o)\no.location = [1, 2, 3]",
                    20 + value.abs() % 200
                ),
                "Comp",
                "LIGHT",
            ),
            CompactKind::NodegraphGeo => (
                "bpy.ops.mesh.primitive_cube_add()\n\
                 const o = C.active_object\n\
                 o.name = 'GeoCube'\n\
                 o.modifiers.new('GeoA', 'NODES')\n\
                 const ng = D.node_groups.new('GeoB', 'GeometryNodeTree')\n\
                 ng.nodes.new('NodeGroupInput').name = 'InB'\n\
                 ng.nodes.new('NodeGroupOutput').name = 'OutB'\n\
                 o.modifiers.new('GeoB', 'NODES').node_group = ng"
                    .to_string(),
                "Geo",
                "MESH",
            ),
        };
        // An object at its defaults beside it, whose row fields compact drops.
        let code = format!(
            "{setup}\nC.scene.collection.objects.link(D.objects.new('{prefix}Zero', null))"
        );
        app.c
            .call("script.run", json!({ "code": code }))?
            .expect_ok("M-SCR-6@setup")?;
        // The overview, and the row forms a selector gives.
        let params = match value.rem_euclid(3) {
            0 => json!({}),
            1 => json!({ "name_prefix": prefix }),
            _ => json!({ "type_filter": ty }),
        };
        let compact = app
            .c
            .call("scene.inspect", params.clone())?
            .expect_ok("M-SCR-6@compact")?;
        let mut detail_params = params.clone();
        detail_params["detail"] = json!(true);
        let detail = app
            .c
            .call("scene.inspect", detail_params.clone())?
            .expect_ok("M-SCR-6@detail")?;
        let (Some(c_obj), Some(d_obj)) = (compact.as_object(), detail.as_object()) else {
            return Err(Failure::assert(
                "M-SCR-6@shape",
                format!("scene.inspect results are not objects: {compact} / {detail}"),
            ));
        };
        let more = c_obj.get("more").and_then(Value::as_object);
        for (k, v) in c_obj {
            if k == "more" {
                continue;
            }
            if k == "objects" {
                compare_rows(v, &d_obj[k])?;
                continue;
            }
            check(
                "M-SCR-6@kept-matches-detail",
                d_obj.get(k) == Some(v),
                format!(
                    "scene.inspect {params} compact key '{k}'={v} diverged from detail={:?}",
                    d_obj.get(k)
                ),
            )?;
        }
        // A set field detail shows and compact dropped is announced by more.
        for (k, v) in d_obj {
            if !c_obj.contains_key(k) && !unset(v) {
                check(
                    "M-SCR-6@dropped-without-more",
                    more.is_some(),
                    format!("scene.inspect {params} compact dropped '{k}'={v} with no more"),
                )?;
            }
        }
        // Following more must give the detail result of the same call.
        if let Some(more) = more {
            let m_cmd = more["command"].as_str().unwrap_or("");
            let m_params = more.get("params").cloned().unwrap_or_else(|| json!({}));
            check(
                "M-SCR-6@more-target",
                m_cmd == "scene.inspect" && m_params == detail_params,
                format!("more names {m_cmd} {m_params}, not scene.inspect {detail_params}"),
            )?;
            let follow = app.c.call(m_cmd, m_params)?.expect_ok("M-SCR-6@more")?;
            check(
                "M-SCR-6@more-equals-detail",
                follow == detail,
                format!("more returned {follow}, detail {detail}"),
            )?;
        }
        Ok(compact)
    }
}

/// Null, false, an empty list or an empty map: what compact drops as unset.
fn unset(v: &Value) -> bool {
    match v {
        Value::Null | Value::Bool(false) => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

/// Whether `v` is row field `k`'s documented default (a zero count, location or rotation, a
/// unit scale), which compact rows drop.
fn row_default(k: &str, v: &Value) -> bool {
    let all = |x: f64| {
        v.as_array()
            .is_some_and(|a| a.iter().all(|n| n.as_f64() == Some(x)))
    };
    match k {
        "modifiers_count" | "drivers_count" => v.as_f64() == Some(0.0),
        "location" | "rotation_euler" | "rotation_degrees" => all(0.0),
        "scale" => all(1.0),
        _ => false,
    }
}

/// Compact rows are detail rows (same objects, same order) with only unset or default fields
/// left out, and every kept field equal.
fn compare_rows(compact: &Value, detail: &Value) -> Result<(), Failure> {
    let (Some(c), Some(d)) = (compact.as_array(), detail.as_array()) else {
        return Err(Failure::assert(
            "M-SCR-6@rows",
            format!("rows are not lists: {compact} / {detail}"),
        ));
    };
    check(
        "M-SCR-6@rows",
        c.len() == d.len(),
        format!("compact has {} rows, detail {}", c.len(), d.len()),
    )?;
    for (cr, dr) in c.iter().zip(d) {
        let (Some(cr), Some(dr)) = (cr.as_object(), dr.as_object()) else {
            return Err(Failure::assert(
                "M-SCR-6@rows",
                format!("a row is not an object: {compact}"),
            ));
        };
        for (k, v) in cr {
            check(
                "M-SCR-6@kept-matches-detail",
                dr.get(k) == Some(v),
                format!(
                    "compact row field '{k}'={v} diverged from detail={:?}",
                    dr.get(k)
                ),
            )?;
        }
        for (k, v) in dr {
            check(
                "M-SCR-6@row-dropped-set-field",
                cr.contains_key(k) || unset(v) || row_default(k, v),
                format!("compact row {:?} dropped '{k}'={v}", dr.get("name")),
            )?;
        }
    }
    Ok(())
}

impl AppTest for ScriptTest {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = St;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "script".into(),
            description: Some(
                "RNA handles, script confinement, atomic rollback, ba.step resume, collection precedence and result compaction (M-SCR-1..6)"
                    .into(),
            ),
            max_steps: Some(12),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<St>) -> Result<App, Failure> {
        let base = Path::new(&ctx.host.data_dir);
        let io_err = |e: std::io::Error| Failure::assert("open@io", e.to_string());
        let root_dir = base.join("scr_root");
        let mods_dir = base.join("scr_mods");
        let outside_dir = base.join("outside");
        fs::create_dir_all(&root_dir).map_err(io_err)?;
        fs::create_dir_all(&mods_dir).map_err(io_err)?;
        fs::create_dir_all(&outside_dir).map_err(io_err)?;
        fs::write(outside_dir.join("secret.txt"), "SECRET").map_err(io_err)?;
        fs::write(outside_dir.join("outside.js"), "export const x = 1;\n").map_err(io_err)?;
        fs::write(mods_dir.join("ro.txt"), "MOD_RO").map_err(io_err)?;
        let marker = outside_dir.join("py_ran.txt");
        fs::write(
            outside_dir.join("pwn.py"),
            format!("open({:?}, 'w').write('pwn')\n", marker.to_string_lossy()),
        )
        .map_err(io_err)?;

        let d = Daemon::start(&ctx.host, DaemonOpts::direct("script"))?;
        let mut c = d.client()?;
        c.call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok("open")?;
        c.call(
            "script.run",
            json!({"code": "bpy.ops.mesh.primitive_cone_add()\nC.active_object.name = 'OtherCone'"}),
        )?
        .expect_ok("open@cone")?;
        let saved_blend = base.join("other.blend");
        c.call("session.save", json!({"path": saved_blend}))?
            .expect_ok("open@save")?;
        c.call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok("open@reset2")?;
        ctx.state.bug = ctx.bug.clone();
        Ok(App {
            d,
            c,
            root_dir,
            mods_dir,
            outside_dir,
            saved_blend,
        })
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.d]
    }

    fn choices(&self, _app: &App, _ctx: &Ctx<St>) -> Vec<Choice<Op>> {
        vec![
            Choice::generated(
                "camera_gate",
                op(
                    "CameraGate",
                    vec![
                        ("x", g::int(16, 80)),
                        ("y", g::int(12, 52)),
                        ("focal", g::int(48, 192)),
                    ],
                ),
            ),
            Choice::generated(
                "handle_churn",
                op(
                    "HandleChurn",
                    vec![("keep", g::int(1, 3)), ("churn", g::int(1, 3))],
                ),
            )
            .weight(2),
            Choice::generated(
                "confine",
                op(
                    "ConfineProbe",
                    vec![(
                        "kind",
                        g::element([
                            "FsOutsideRead",
                            "FsOutsideWrite",
                            "FsModuleWrite",
                            "ImportOutside",
                            "DynamicImportOutside",
                            "PythonOpWhitespace",
                            "PythonOpUppercase",
                        ]),
                    )],
                ),
            )
            .weight(2),
            Choice::generated(
                "rollback",
                op(
                    "AtomicRollback",
                    vec![
                        ("use_idprop", g::boolean()),
                        ("use_ops", g::boolean()),
                        ("use_ba", g::boolean()),
                        ("use_open", g::boolean()),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "collection_precedence",
                op(
                    "CollectionPrecedence",
                    vec![("extra", g::element(["mug", "0.5", "Infinity"]))],
                ),
            )
            .weight(2),
            Choice::generated(
                "compact_detail",
                op(
                    "CompactDetail",
                    vec![
                        ("kind", g::element(["Camera", "Light", "NodegraphGeo"])),
                        ("value", g::int(1, 50)),
                    ],
                ),
            )
            .weight(2),
        ]
    }

    fn act(&self, app: &mut App, op: Op, ctx: &mut Ctx<St>) -> Result<Value, Failure> {
        ctx.state.steps_seen += 1;
        match op {
            Op::CameraGate { x, y, focal } => {
                // Repeated imports into a live scene, projected by Blender's
                // own view_frame. Deliberately non-centred upright gate.
                let code = r#"
const {importCamera}=await ba.extensions.use("baku.blood-motion");
import {world_to_camera_view} from "bpy_extras.object_utils";
const cam=importCamera({version:1,type:"bm.camera/1",width:96,height:64,
  focal_px:params.focal,principal_px:[params.x,params.y],
  frames:[{frame:1,camera_to_world:[[1,0,0,3],[0,1,0,-2],[0,0,1,8],[0,0,0,1]]}]});
const p=world_to_camera_view(C.scene,cam,Vector([4,-1,0]));
return [96*p.x-0.5,64*(1-p.y)-0.5];
"#;
                let reply = app
                    .c
                    .call(
                        "script.run",
                        json!({"code":code,"params":{"x":x,"y":y,"focal":focal}}),
                    )?
                    .expect_ok("M-BM@camera")?;
                let want = [
                    f64::from(x) + f64::from(focal) / 8.,
                    f64::from(y) - f64::from(focal) / 8.,
                ];
                for (i, v) in want.into_iter().enumerate() {
                    check(
                        "M-BM@projection",
                        reply["result"][i]
                            .as_f64()
                            .is_some_and(|n| (n - v).abs() < 0.001),
                        format!("wanted {want:?}, got {reply}"),
                    )?;
                }
                Ok(reply)
            }
            Op::HandleChurn { keep, churn } => self.run_handle_churn(app, keep, churn),
            Op::ConfineProbe { kind } => self.run_confine_probe(app, &kind),
            Op::AtomicRollback {
                use_idprop,
                use_ops,
                use_ba,
                use_open,
            } => self.run_atomic_rollback(
                app,
                use_idprop,
                use_ops,
                use_ba,
                use_open,
                ctx.state.bug.as_deref(),
            ),
            Op::CollectionPrecedence { extra } => self.run_collection_precedence(app, &extra),
            Op::CompactDetail { kind, value } => self.run_compact_detail(app, &kind, value),
        }
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![test(ScriptTest)]
}
