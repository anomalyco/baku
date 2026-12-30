//! T06 (scene_graph) model-based black-box test.
//!
//! Drives a real ba-daemon through raw v6 socket program.run Blood mutations
//! and checks scene.inspect / scene.object_inspect against an independent
//! scene-graph model and world-matrix oracle.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "mbb06-skip-parent";
const BUG_SKIP_HIDE: &str = "mbb06-skip-hide";
const BUG_LINKED_AS_DEEP: &str = "mbb06-linked-as-deep";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(SceneGraphModel)]
}

struct SceneGraphModel;

struct SceneApp {
    daemon: Daemon,
    _sb: Sandbox,
    cwd: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Create {
        kind: String,
        x: i64,
        y: i64,
        z: i64,
    },
    Transform {
        name: String,
        x: i64,
        y: i64,
        z: i64,
        rz: i64,
        s: i64,
    },
    Parent {
        child: String,
        parent: String,
    },
    Unparent {
        child: String,
    },
    Instance {
        source: String,
    },
    Duplicate {
        source: String,
    },
    Delete {
        name: String,
    },
    Hide {
        name: String,
    },
    Show {
        name: String,
    },
    UpdateMesh {
        name: String,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ObjModel {
    name: String,
    kind: String,
    loc: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    parent: Option<String>,
    hidden: bool,
    group: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SceneModel {
    objects: Vec<ObjModel>,
    meshes: Vec<String>,
}

fn coord(value: i64) -> f64 {
    value as f64 * 0.75
}

fn angle(value: i64) -> f64 {
    value as f64 * 0.4
}

fn scale_value(value: i64) -> f64 {
    0.5 + value.rem_euclid(3) as f64 * 0.5
}

fn local_matrix(loc: [f64; 3], rot: [f64; 3], scale: [f64; 3]) -> Mat4 {
    let l = Vec3::from_array(loc.map(|v| v as f32));
    let s = Vec3::from_array(scale.map(|v| v as f32));
    Mat4::from_translation(l)
        * Mat4::from_rotation_z(rot[2] as f32)
        * Mat4::from_rotation_y(rot[1] as f32)
        * Mat4::from_rotation_x(rot[0] as f32)
        * Mat4::from_scale(s)
}

impl SceneModel {
    fn find(&self, name: &str) -> Option<&ObjModel> {
        self.objects.iter().find(|obj| obj.name == name)
    }

    fn find_mut(&mut self, name: &str) -> Option<&mut ObjModel> {
        self.objects.iter_mut().find(|obj| obj.name == name)
    }

    fn free_name(&self) -> Option<String> {
        ('A'..='E').find_map(|letter| {
            let name = letter.to_string();
            if self.find(&name).is_none() {
                Some(name)
            } else {
                None
            }
        })
    }

    fn would_cycle(&self, child: &str, parent: &str) -> bool {
        if child == parent {
            return true;
        }
        let mut current = parent.to_owned();
        for _ in 0..16 {
            if current == child {
                return true;
            }
            let Some(obj) = self.find(&current) else {
                return false;
            };
            let Some(next) = &obj.parent else {
                return false;
            };
            current = next.clone();
        }
        true
    }

    fn world_of(&self, name: &str) -> Option<Mat4> {
        let mut chain = Vec::new();
        let mut current = name.to_owned();
        for _ in 0..16 {
            let obj = self.find(&current)?;
            chain.push(obj);
            match &obj.parent {
                Some(parent) => current = parent.clone(),
                None => break,
            }
        }
        let mut world = Mat4::IDENTITY;
        for obj in chain.into_iter().rev() {
            world *= local_matrix(obj.loc, obj.rot, obj.scale);
        }
        Some(world)
    }

    fn expected_mesh(&self, obj: &ObjModel) -> (u64, u64) {
        match self
            .meshes
            .get(obj.group)
            .map(String::as_str)
            .unwrap_or("box")
        {
            "plane" => (4, 1),
            "tetra" => (4, 4),
            _ => (8, 12),
        }
    }
}

const CREATE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "box")
    let name = baku.arg_str("name", "A")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    if kind == "plane" {
        let o = s.plane(name, 1.0, 1.0)?
        let _ = o.at(x, y, z)?
    } else {
        let o = s.box(name, 1.0, 1.0, 1.0)?
        let _ = o.at(x, y, z)?
    }
}
"#;

const TRANSFORM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sc = baku.arg_f32("sc", 1.0)
    let o = s.object(name)?
    let _ = o.at(x, y, z)?.rot(0.0, 0.0, rz)?.scale(sc, sc, sc)?
}
"#;

const PARENT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let child_name = baku.arg_str("child", "B")
    let parent_name = baku.arg_str("parent", "A")
    let child = s.object(child_name)?
    let parent = s.object(parent_name)?
    let _ = child.parent(parent)?
}
"#;

const UNPARENT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "B")
    let o = s.object(name)?
    let _ = o.unparent()?
}
"#;

const HIDE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    let _ = o.set_hidden(true)?
}
"#;

const SHOW_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    let _ = o.set_hidden(false)?
}
"#;

const CLONE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let source_name = baku.arg_str("source", "A")
    let target_name = baku.arg_str("target", "B")
    let mode = baku.arg_str("mode", "dup")
    let source = s.object(source_name)?
    if mode == "inst" {
        let _ = source.instance(target_name)?
    } else {
        let _ = source.duplicate(target_name)?
    }
}
"#;

const DELETE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    o.delete()?
}
"#;

const UPDATE_MESH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    let _ = o.update_mesh([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32])?
}
"#;

fn run_program(app: &SceneApp, code: &str, args: &[(&str, &str)]) -> Result<(), Failure> {
    let mut client = app.daemon.client()?;
    let encoded: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let reply = client.call(
        "program.run",
        json!({
            "code": code,
            "cwd": app.cwd,
            "args": encoded,
            "include_qa": false,
        }),
    )?;
    reply.expect_ok("M-BB-06-1@program.run")?;
    Ok(())
}

fn object_detail(app: &SceneApp, name: &str) -> Result<Value, Failure> {
    let mut client = app.daemon.client()?;
    client
        .call("scene.object_inspect", json!({"name": name}))?
        .expect_ok("M-BB-06-1@object_inspect")
}

fn matrix_rows(matrix: &Mat4) -> Vec<Vec<f64>> {
    let cols = matrix.to_cols_array_2d();
    (0..4)
        .map(|r| (0..4).map(|c| f64::from(cols[c][r])).collect())
        .collect()
}

impl AppTest for SceneGraphModel {
    type App = SceneApp;
    type Action = Op;
    type Reply = Value;
    type State = SceneModel;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t06_scene_graph".into(),
            description: Some(
                "Scene graph authoring state machine: Blood mutations checked against scene.inspect and scene.object_inspect with an independent transform and mesh-sharing model".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t06-mbt")
            .map_err(|error| Failure::assert("M-BB-06-1@open", error.to_string()))?;
        let cwd = sb.work_dir.to_string_lossy().into_owned();
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt"))?;
        let mut client = daemon.client()?;
        client
            .call("session.reset", json!({}))?
            .expect_ok("M-BB-06-1@reset")?;
        Ok(SceneApp {
            daemon,
            _sb: sb,
            cwd,
        })
    }

    fn choices(&self, _app: &SceneApp, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let mut out = Vec::new();
        if state.objects.len() < 5 {
            out.push(
                Choice::generated(
                    "create",
                    g::object([
                        ("op", g::constant("Create")),
                        ("kind", g::element(["box", "plane"])),
                        ("x", g::int(-3, 3)),
                        ("y", g::int(-3, 3)),
                        ("z", g::int(-3, 3)),
                    ]),
                )
                .weight(5),
            );
        }
        for obj in &state.objects {
            out.push(
                Choice::generated(
                    format!("transform_{}", obj.name),
                    g::object([
                        ("op", g::constant("Transform")),
                        ("name", g::constant(obj.name.clone())),
                        ("x", g::int(-3, 3)),
                        ("y", g::int(-3, 3)),
                        ("z", g::int(-3, 3)),
                        ("rz", g::int(-3, 3)),
                        ("s", g::int(-1, 2)),
                    ]),
                )
                .weight(2),
            );
            if obj.hidden {
                out.push(Choice::exact(Op::Show { name: obj.name.clone() }).weight(2));
            } else {
                out.push(Choice::exact(Op::Hide { name: obj.name.clone() }).weight(2));
            }
            if obj.parent.is_some() {
                out.push(
                    Choice::exact(Op::Unparent {
                        child: obj.name.clone(),
                    })
                    .weight(1),
                );
            }
            if state.objects.len() < 5 {
                out.push(
                    Choice::exact(Op::Duplicate {
                        source: obj.name.clone(),
                    })
                    .weight(1),
                );
                out.push(
                    Choice::exact(Op::Instance {
                        source: obj.name.clone(),
                    })
                    .weight(1),
                );
            }
            out.push(
                Choice::exact(Op::UpdateMesh {
                    name: obj.name.clone(),
                })
                .weight(1),
            );
            out.push(Choice::exact(Op::Delete { name: obj.name.clone() }).weight(1));
        }
        for child in &state.objects {
            for parent in &state.objects {
                if child.name == parent.name || state.would_cycle(&child.name, &parent.name) {
                    continue;
                }
                out.push(
                    Choice::exact(Op::Parent {
                        child: child.name.clone(),
                        parent: parent.name.clone(),
                    })
                    .weight(3),
                );
            }
        }
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let skip_parent = ctx.bug(BUG);
        let skip_hide = ctx.bug(BUG_SKIP_HIDE);
        let linked_as_deep = ctx.bug(BUG_LINKED_AS_DEEP);
        let action_is_instance = matches!(&action, Op::Instance { .. });
        match action {
            Op::Create { kind, x, y, z } => {
                let Some(name) = ctx.state.free_name() else {
                    return Ok(json!({"skipped": true}));
                };
                let loc = [coord(x), coord(y), coord(z)];
                let xs = format!("{:.4}", loc[0]);
                let ys = format!("{:.4}", loc[1]);
                let zs = format!("{:.4}", loc[2]);
                run_program(
                    app,
                    CREATE_SCRIPT,
                    &[("kind", &kind), ("name", &name), ("x", &xs), ("y", &ys), ("z", &zs)],
                )?;
                let group = ctx.state.meshes.len();
                ctx.state.meshes.push(kind.clone());
                ctx.state.objects.push(ObjModel {
                    name,
                    kind,
                    loc,
                    rot: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    parent: None,
                    hidden: false,
                    group,
                });
            }
            Op::Transform {
                name,
                x,
                y,
                z,
                rz,
                s,
            } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                let loc = [coord(x), coord(y), coord(z)];
                let rot = [0.0, 0.0, angle(rz)];
                let sc = scale_value(s);
                let xs = format!("{:.4}", loc[0]);
                let ys = format!("{:.4}", loc[1]);
                let zs = format!("{:.4}", loc[2]);
                let rzs = format!("{:.4}", rot[2]);
                let scs = format!("{:.4}", sc);
                run_program(
                    app,
                    TRANSFORM_SCRIPT,
                    &[("name", &name), ("x", &xs), ("y", &ys), ("z", &zs), ("rz", &rzs), ("sc", &scs)],
                )?;
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.loc = loc;
                    obj.rot = rot;
                    obj.scale = [sc, sc, sc];
                }
            }
            Op::Parent { child, parent } => {
                let valid = ctx.state.find(&child).is_some()
                    && ctx.state.find(&parent).is_some()
                    && !ctx.state.would_cycle(&child, &parent);
                if !valid {
                    return Ok(json!({"skipped": true}));
                }
                if !skip_parent {
                    run_program(app, PARENT_SCRIPT, &[("child", &child), ("parent", &parent)])?;
                }
                if let Some(obj) = ctx.state.find_mut(&child) {
                    obj.parent = Some(parent);
                }
            }
            Op::Unparent { child } => {
                if ctx.state.find(&child).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                run_program(app, UNPARENT_SCRIPT, &[("name", &child)])?;
                if let Some(obj) = ctx.state.find_mut(&child) {
                    obj.parent = None;
                }
            }
            Op::Instance { source } | Op::Duplicate { source } => {
                let is_instance = action_is_instance;
                if ctx.state.find(&source).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                let Some(target) = ctx.state.free_name() else {
                    return Ok(json!({"skipped": true}));
                };
                let mode = if is_instance && !linked_as_deep {
                    "inst"
                } else {
                    "dup"
                };
                run_program(
                    app,
                    CLONE_SCRIPT,
                    &[("source", &source), ("target", &target), ("mode", mode)],
                )?;
                let Some(src) = ctx.state.find(&source).cloned() else {
                    return Ok(json!({"skipped": true}));
                };
                let group = if is_instance {
                    src.group
                } else {
                    let index = ctx.state.meshes.len();
                    let shape = ctx
                        .state
                        .meshes
                        .get(src.group)
                        .cloned()
                        .unwrap_or_else(|| "box".to_owned());
                    ctx.state.meshes.push(shape);
                    index
                };
                ctx.state.objects.push(ObjModel {
                    name: target,
                    kind: src.kind,
                    loc: src.loc,
                    rot: src.rot,
                    scale: src.scale,
                    parent: src.parent,
                    hidden: src.hidden,
                    group,
                });
            }
            Op::Delete { name } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                run_program(app, DELETE_SCRIPT, &[("name", &name)])?;
                ctx.state.objects.retain(|obj| obj.name != name);
                for obj in &mut ctx.state.objects {
                    if obj.parent.as_deref() == Some(name.as_str()) {
                        obj.parent = None;
                    }
                }
            }
            Op::Hide { name } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                if !skip_hide {
                    run_program(app, HIDE_SCRIPT, &[("name", &name)])?;
                }
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.hidden = true;
                }
            }
            Op::Show { name } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                if !skip_hide {
                    run_program(app, SHOW_SCRIPT, &[("name", &name)])?;
                }
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.hidden = false;
                }
            }
            Op::UpdateMesh { name } => {
                let Some(group) = ctx.state.find(&name).map(|obj| obj.group) else {
                    return Ok(json!({"skipped": true}));
                };
                run_program(app, UPDATE_MESH_SCRIPT, &[("name", &name)])?;
                if let Some(shape) = ctx.state.meshes.get_mut(group) {
                    *shape = "tetra".to_owned();
                }
            }
        }
        Ok(json!({"ok": true}))
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let mut client = app.daemon.client()?;
        let overview = client
            .call("scene.inspect", json!({"detail": true}))?
            .expect_ok("M-BB-06-1@inspect")?;
        let rows = overview["objects"].as_array().cloned().unwrap_or_default();
        let actual_names: Vec<String> = rows
            .iter()
            .filter_map(|row| row["name"].as_str().map(str::to_owned))
            .collect();
        let expected_names: Vec<String> = state.objects.iter().map(|obj| obj.name.clone()).collect();
        if actual_names != expected_names {
            return Err(Failure::mismatch(
                "M-BB-06-1@names",
                &expected_names,
                &actual_names,
            ));
        }
        let total = overview["objects_total"].as_u64().unwrap_or(u64::MAX);
        if total != state.objects.len() as u64 {
            return Err(Failure::mismatch(
                "M-BB-06-1@object-count",
                state.objects.len() as u64,
                total,
            ));
        }
        let mesh_count = overview["counts"]["MESH"].as_u64().unwrap_or(0);
        if mesh_count != state.objects.len() as u64 {
            return Err(Failure::mismatch(
                "M-BB-06-1@mesh-count",
                state.objects.len() as u64,
                mesh_count,
            ));
        }
        let collections = overview["collections"].as_array();
        let root = collections.and_then(|items| items.first());
        match root {
            Some(root) => {
                let root_name = root["name"].as_str().unwrap_or_default();
                if root_name != "Scene Collection" {
                    return Err(Failure::mismatch(
                        "M-BB-06-1@collection",
                        "Scene Collection",
                        root_name,
                    ));
                }
                let root_objects = root["objects"].as_u64().unwrap_or(0);
                if root_objects != state.objects.len() as u64 {
                    return Err(Failure::mismatch(
                        "M-BB-06-1@collection-members",
                        state.objects.len() as u64,
                        root_objects,
                    ));
                }
                let root_names: Vec<String> = root["names"]["MESH"]
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                if root_names != expected_names {
                    return Err(Failure::mismatch(
                        "M-BB-06-1@collection-names",
                        &expected_names,
                        &root_names,
                    ));
                }
            }
            None if !state.objects.is_empty() => {
                return Err(Failure::assert(
                    "M-BB-06-1@collection",
                    "scene.inspect reported no collection tree",
                ));
            }
            None => {}
        }
        let mut expected_forest: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for obj in &state.objects {
            if let Some(parent) = &obj.parent {
                expected_forest
                    .entry(parent.clone())
                    .or_default()
                    .push(obj.name.clone());
            }
        }
        let mut actual_forest: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if let Some(entries) = overview["parents"].as_array() {
            for entry in entries {
                if let Some(name) = entry["name"].as_str() {
                    let children = entry["children"]
                        .as_array()
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect()
                        })
                        .unwrap_or_default();
                    actual_forest.insert(name.to_owned(), children);
                }
            }
        }
        if actual_forest != expected_forest {
            return Err(Failure::mismatch(
                "M-BB-06-1@parents-forest",
                &expected_forest,
                &actual_forest,
            ));
        }

        for obj in &state.objects {
            let Some(row) = rows
                .iter()
                .find(|row| row["name"].as_str() == Some(obj.name.as_str()))
            else {
                return Err(Failure::assert(
                    "M-BB-06-1@row",
                    format!("scene.inspect row missing for {}", obj.name),
                ));
            };
            let expected_parent = obj.parent.as_deref().map_or(Value::Null, |name| json!(name));
            if row["parent"] != expected_parent {
                return Err(Failure::mismatch(
                    "M-BB-06-1@parent",
                    &expected_parent,
                    &row["parent"],
                ));
            }
            if row["type"].as_str() != Some("MESH") {
                return Err(Failure::mismatch(
                    "M-BB-06-1@type",
                    "MESH",
                    row["type"].clone(),
                ));
            }
            if row["hide_render"].as_bool() != Some(obj.hidden) {
                return Err(Failure::mismatch(
                    "M-BB-06-1@hide-render",
                    obj.hidden,
                    row["hide_render"].clone(),
                ));
            }
            if row["hide_viewport"].as_bool() != Some(obj.hidden) {
                return Err(Failure::mismatch(
                    "M-BB-06-1@hide-viewport",
                    obj.hidden,
                    row["hide_viewport"].clone(),
                ));
            }
            for (key, expected) in [
                ("location", obj.loc),
                ("rotation_euler", obj.rot),
                ("scale", obj.scale),
            ] {
                for axis in 0..3 {
                    let got = row[key][axis].as_f64().unwrap_or(f64::NAN);
                    if (got - expected[axis]).abs() > 1e-3 {
                        return Err(Failure::mismatch(
                            "M-BB-06-1@local-transform",
                            json!({ "field": key, "axis": axis, "expected": expected[axis] }),
                            json!({ "field": key, "axis": axis, "observed": got }),
                        ));
                    }
                }
            }
            let detail = object_detail(app, &obj.name)?;
            let expected_world = state.world_of(&obj.name).unwrap_or(Mat4::IDENTITY);
            let expected_rows = matrix_rows(&expected_world);
            let actual_rows = detail["world_matrix"].as_array();
            let mut matches = actual_rows.is_some_and(|rows| rows.len() == 4);
            if matches
                && let Some(rows) = actual_rows
            {
                for (r, row_values) in rows.iter().enumerate() {
                    let Some(cells) = row_values.as_array() else {
                        matches = false;
                        break;
                    };
                    if cells.len() != 4 {
                        matches = false;
                        break;
                    }
                    for (c, cell) in cells.iter().enumerate() {
                        let got = cell.as_f64().unwrap_or(f64::NAN);
                        if (got - expected_rows[r][c]).abs() > 1e-3 {
                            matches = false;
                        }
                    }
                }
            }
            if !matches {
                return Err(Failure::mismatch(
                    "M-BB-06-1@world-matrix",
                    json!(expected_rows),
                    detail["world_matrix"].clone(),
                ));
            }
            if detail["parent"] != expected_parent {
                return Err(Failure::mismatch(
                    "M-BB-06-1@detail-parent",
                    &expected_parent,
                    &detail["parent"],
                ));
            }
            let (want_verts, want_polys) = state.expected_mesh(obj);
            let got_verts = detail["mesh"]["vertices"].as_u64().unwrap_or(u64::MAX);
            let got_polys = detail["mesh"]["polygons"].as_u64().unwrap_or(u64::MAX);
            if got_verts != want_verts || got_polys != want_polys {
                return Err(Failure::mismatch(
                    "M-BB-06-1@mesh-counts",
                    json!({ "vertices": want_verts, "polygons": want_polys }),
                    json!({ "vertices": got_verts, "polygons": got_polys }),
                ));
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
