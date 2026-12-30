//! T06 (transforms_deep) stateful MBT model.
//!
//! Drives a real ba-daemon through raw socket program.run Blood mutations:
//! non-uniform and negative scales, 3-axis Euler rotations, deep parent chains
//! with drop-world reparent/unparent, cycle rejection, mid-node deletion,
//! CopyTransforms on mesh objects, and .blend save/reopen, all checked against
//! an independent glam::DMat4 oracle plus mesh.inspect volume/AABB readback.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use glam::{DMat4, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "mbb06d-drop-neg-scale-or-reparent";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(TransformsDeepModel)]
}

struct TransformsDeepModel;

struct SceneApp {
    daemon: Daemon,
    _sb: Sandbox,
    cwd: String,
    blend_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Create {
        kind: String,
        name: String,
        sx: i64,
        sy: i64,
        sz: i64,
    },
    Move {
        name: String,
        x: i64,
        y: i64,
        z: i64,
    },
    Rotate {
        name: String,
        rx: i64,
        ry: i64,
        rz: i64,
    },
    Scale {
        name: String,
        sx: i64,
        sy: i64,
        sz: i64,
    },
    Parent {
        child: String,
        parent: String,
    },
    Unparent {
        child: String,
    },
    Delete {
        name: String,
    },
    CycleAttempt {
        child: String,
        parent: String,
    },
    Constrain {
        name: String,
        target: String,
    },
    ClearConstraint {
        name: String,
    },
    SaveReopen,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ObjModel {
    name: String,
    kind: String,
    loc: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    parent: Option<String>,
    constraint: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DeepModel {
    objects: Vec<ObjModel>,
}

fn coord(value: i64) -> f64 {
    value as f64 * 0.5
}

fn angle(value: i64) -> f64 {
    value as f64 * 0.35
}

fn scale_axis(value: i64) -> f64 {
    match value {
        -2 => -1.5,
        -1 => -0.75,
        0 => 0.75,
        1 => 0.5,
        _ => 1.25,
    }
}

fn fmt_f64(value: f64) -> String {
    let value = if value == 0.0 { 0.0 } else { value };
    format!("{value:.4}")
}

fn is_mesh(kind: &str) -> bool {
    kind == "box" || kind == "tetra"
}

fn local_vertices(kind: &str) -> Option<&'static [[f64; 3]]> {
    static BOX: [[f64; 3]; 8] = [
        [-0.75, -0.5, -0.625],
        [-0.75, -0.5, 0.625],
        [-0.75, 0.5, -0.625],
        [-0.75, 0.5, 0.625],
        [0.75, -0.5, -0.625],
        [0.75, -0.5, 0.625],
        [0.75, 0.5, -0.625],
        [0.75, 0.5, 0.625],
    ];
    static TETRA: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        [0.0, 0.0, 1.0],
    ];
    match kind {
        "box" => Some(BOX.as_slice()),
        "tetra" => Some(TETRA.as_slice()),
        _ => None,
    }
}

fn local_volume(kind: &str) -> f64 {
    match kind {
        "tetra" => 0.5,
        _ => 1.875,
    }
}

fn local_matrix(loc: [f64; 3], rot: [f64; 3], scale: [f64; 3]) -> DMat4 {
    DMat4::from_translation(DVec3::from_array(loc))
        * DMat4::from_rotation_z(rot[2])
        * DMat4::from_rotation_y(rot[1])
        * DMat4::from_rotation_x(rot[0])
        * DMat4::from_scale(DVec3::from_array(scale))
}

fn world_aabb(vertices: &[[f64; 3]], world: &DMat4) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for vertex in vertices {
        let point = world.transform_point3(DVec3::from_array(*vertex));
        for (axis, value) in point.to_array().into_iter().enumerate() {
            if value < min[axis] {
                min[axis] = value;
            }
            if value > max[axis] {
                max[axis] = value;
            }
        }
    }
    (min, max)
}

fn expected_rows(matrix: &DMat4) -> [[f64; 4]; 4] {
    let cols = matrix.to_cols_array_2d();
    let mut rows = [[0.0; 4]; 4];
    for (r, row) in rows.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = cols[c][r];
        }
    }
    rows
}

fn vec3_field(value: &Value, prop: &str) -> Result<[f64; 3], Failure> {
    let Some(items) = value.as_array() else {
        return Err(Failure::assert(prop, "expected a three-element array"));
    };
    if items.len() != 3 {
        return Err(Failure::assert(
            prop,
            format!("expected 3 elements, got {}", items.len()),
        ));
    }
    let mut out = [f64::NAN; 3];
    for (i, item) in items.iter().enumerate() {
        let Some(number) = item.as_f64() else {
            return Err(Failure::assert(
                prop,
                format!("element {i} is not a number"),
            ));
        };
        out[i] = number;
    }
    Ok(out)
}

const CREATE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "box")
    let name = baku.arg_str("name", "A")
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    if kind == "camera" {
        let cam = s.add_camera(name, baku.camera(50.0))?
        let o = cam.as_obj()?
        let _ = o.at(0.0, 0.0, 0.0)?
        let _ = o.rot(0.0, 0.0, 0.0)?
        let _ = o.scale(sx, sy, sz)?
    } else if kind == "light" {
        let _ = s.add_light(baku.point(100.0, 0.1))?
        let o = s.object(name)?
        let _ = o.at(0.0, 0.0, 0.0)?
        let _ = o.rot(0.0, 0.0, 0.0)?
        let _ = o.scale(sx, sy, sz)?
    } else if kind == "tetra" {
        let o = s.mesh(name, [0.0,0.0,0.0, 2.0,0.0,0.0, 0.0,1.5,0.0, 0.0,0.0,1.0], [0u32,2u32,1u32, 0u32,1u32,3u32, 1u32,2u32,3u32, 2u32,0u32,3u32])?
        let _ = o.scale(sx, sy, sz)?
    } else {
        let o = s.box(name, 1.5, 1.0, 1.25)?
        let _ = o.scale(sx, sy, sz)?
    }
}
"#;

const MOVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let o = s.object(name)?
    let _ = o.at(x, y, z)?
}
"#;

const ROTATE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let o = s.object(name)?
    let _ = o.rot(rx, ry, rz)?
}
"#;

const SCALE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let o = s.object(name)?
    let _ = o.scale(sx, sy, sz)?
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

const DELETE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    o.delete()?
}
"#;

const CYCLE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let child_name = baku.arg_str("child", "A")
    let parent_name = baku.arg_str("parent", "A")
    let child = s.object(child_name)?
    let parent = s.object(parent_name)?
    let st = try { let _ = child.parent(parent)?; baku.BA_OK } catch { baku.BaError { status } => status }
    if st != baku.BA_INVALID_ARGUMENT {
        let _ = s.object("__cycle_not_rejected__")?
    }
}
"#;

const SET_CONSTRAINT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let target_name = baku.arg_str("target", "B")
    let o = s.object(name)?
    let t = s.object(target_name)?
    let _ = o.clear_constraints()?.constraint(.CopyTransforms, t, 1.0)?
}
"#;

const CLEAR_CONSTRAINT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    let _ = o.clear_constraints()?
}
"#;

const SAVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "mbt_deep.blend")
    s.save_blend_current(path)?
}
"#;

fn run_program(app: &SceneApp, code: &str, args: &[(&str, String)]) -> Result<(), Failure> {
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
    reply.expect_ok("M-BB-06D-1@program.run")?;
    Ok(())
}

impl DeepModel {
    fn find(&self, name: &str) -> Option<&ObjModel> {
        self.objects.iter().find(|obj| obj.name == name)
    }

    fn find_mut(&mut self, name: &str) -> Option<&mut ObjModel> {
        self.objects.iter_mut().find(|obj| obj.name == name)
    }

    fn free_mesh_name(&self) -> Option<String> {
        ['A', 'B', 'C', 'D', 'E'].into_iter().find_map(|letter| {
            let name = letter.to_string();
            if self.find(&name).is_none() {
                Some(name)
            } else {
                None
            }
        })
    }

    fn has_children(&self, name: &str) -> bool {
        self.objects
            .iter()
            .any(|obj| obj.parent.as_deref() == Some(name))
    }

    fn is_constraint_target(&self, name: &str) -> bool {
        self.objects
            .iter()
            .any(|obj| obj.constraint.as_deref() == Some(name))
    }

    fn would_cycle(&self, child: &str, parent: &str) -> bool {
        if child == parent {
            return true;
        }
        let mut current = parent.to_owned();
        for _ in 0..32 {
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

    fn depth_of(&self, name: &str) -> usize {
        let mut depth = 0;
        let mut current = name;
        for _ in 0..32 {
            let Some(obj) = self.find(current) else {
                break;
            };
            let Some(parent) = &obj.parent else {
                break;
            };
            depth += 1;
            current = parent;
        }
        depth
    }

    fn subtree_height(&self, name: &str) -> usize {
        let mut height = 0;
        for obj in &self.objects {
            if obj.parent.as_deref() == Some(name) {
                height = height.max(1 + self.subtree_height(&obj.name));
            }
        }
        height
    }

    fn world_hier(&self, name: &str) -> Option<DMat4> {
        let mut chain = Vec::new();
        let mut current = self.find(name)?;
        for _ in 0..32 {
            chain.push(current);
            match &current.parent {
                Some(parent) => current = self.find(parent)?,
                None => break,
            }
        }
        let mut world = DMat4::IDENTITY;
        for obj in chain.into_iter().rev() {
            world *= local_matrix(obj.loc, obj.rot, obj.scale);
        }
        Some(world)
    }

    fn world_of(&self, name: &str) -> Option<DMat4> {
        let obj = self.find(name)?;
        if let Some(target) = &obj.constraint {
            return self.world_hier(target);
        }
        self.world_hier(name)
    }

    fn can_parent(&self, child: &str, parent: &str) -> bool {
        if child == parent {
            return false;
        }
        let Some(child_obj) = self.find(child) else {
            return false;
        };
        let Some(parent_obj) = self.find(parent) else {
            return false;
        };
        child_obj.constraint.is_none()
            && parent_obj.constraint.is_none()
            && !self.would_cycle(child, parent)
    }

    fn constrain_eligible(&self, obj: &ObjModel) -> bool {
        is_mesh(&obj.kind)
            && obj.constraint.is_none()
            && obj.parent.is_none()
            && !self.has_children(&obj.name)
            && !self.is_constraint_target(&obj.name)
    }

    fn can_constrain(&self, name: &str, target: &str) -> bool {
        if name == target {
            return false;
        }
        let Some(obj) = self.find(name) else {
            return false;
        };
        let Some(other) = self.find(target) else {
            return false;
        };
        self.constrain_eligible(obj) && self.constrain_eligible(other)
    }
}

impl AppTest for TransformsDeepModel {
    type App = SceneApp;
    type Action = Op;
    type Reply = Value;
    type State = DeepModel;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t06_transforms_deep".into(),
            description: Some(
                "Deep transform and scene-graph state machine: non-uniform/negative scales, 3-axis Euler rotations, depth-6 parent chains, drop-world reparent/unparent, cycle rejection, mid-node delete, CopyTransforms and .blend save/reopen checked against an independent DMat4 oracle".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t06d-mbt")
            .map_err(|error| Failure::assert("M-BB-06D-1@open", error.to_string()))?;
        let cwd = sb.work_dir.to_string_lossy().into_owned();
        let blend_path = sb.path("mbt_deep.blend").to_string_lossy().into_owned();
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt"))?;
        let mut client = daemon.client()?;
        client
            .call("session.reset", json!({}))?
            .expect_ok("M-BB-06D-1@reset")?;
        Ok(SceneApp {
            daemon,
            _sb: sb,
            cwd,
            blend_path,
        })
    }

    fn choices(&self, _app: &SceneApp, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let mut out = Vec::new();
        if state.objects.len() < 7 {
            if let Some(name) = state.free_mesh_name() {
                for kind in ["box", "tetra"] {
                    out.push(
                        Choice::generated(
                            format!("create_{kind}_{name}"),
                            g::object([
                                ("op", g::constant("Create")),
                                ("kind", g::constant(kind)),
                                ("name", g::constant(name.clone())),
                                ("sx", g::int(-2, 2)),
                                ("sy", g::int(-2, 2)),
                                ("sz", g::int(-2, 2)),
                            ]),
                        )
                        .weight(5),
                    );
                }
            }
            if state.find("Cam").is_none() {
                out.push(
                    Choice::generated(
                        "create_camera",
                        g::object([
                            ("op", g::constant("Create")),
                            ("kind", g::constant("camera")),
                            ("name", g::constant("Cam")),
                            ("sx", g::int(-2, 2)),
                            ("sy", g::int(-2, 2)),
                            ("sz", g::int(-2, 2)),
                        ]),
                    )
                    .weight(2),
                );
            }
            if state.find("Light").is_none() {
                out.push(
                    Choice::generated(
                        "create_light",
                        g::object([
                            ("op", g::constant("Create")),
                            ("kind", g::constant("light")),
                            ("name", g::constant("Light")),
                            ("sx", g::int(-2, 2)),
                            ("sy", g::int(-2, 2)),
                            ("sz", g::int(-2, 2)),
                        ]),
                    )
                    .weight(2),
                );
            }
        }
        for obj in &state.objects {
            out.push(
                Choice::generated(
                    format!("move_{}", obj.name),
                    g::object([
                        ("op", g::constant("Move")),
                        ("name", g::constant(obj.name.clone())),
                        ("x", g::int(-2, 2)),
                        ("y", g::int(-2, 2)),
                        ("z", g::int(-2, 2)),
                    ]),
                )
                .weight(2),
            );
            out.push(
                Choice::generated(
                    format!("rotate_{}", obj.name),
                    g::object([
                        ("op", g::constant("Rotate")),
                        ("name", g::constant(obj.name.clone())),
                        ("rx", g::int(-2, 2)),
                        ("ry", g::int(-2, 2)),
                        ("rz", g::int(-2, 2)),
                    ]),
                )
                .weight(2),
            );
            out.push(
                Choice::generated(
                    format!("scale_{}", obj.name),
                    g::object([
                        ("op", g::constant("Scale")),
                        ("name", g::constant(obj.name.clone())),
                        ("sx", g::int(-2, 2)),
                        ("sy", g::int(-2, 2)),
                        ("sz", g::int(-2, 2)),
                    ]),
                )
                .weight(2),
            );
            if obj.parent.is_some() {
                out.push(
                    Choice::exact(Op::Unparent {
                        child: obj.name.clone(),
                    })
                    .weight(2),
                );
            }
            if !state.is_constraint_target(&obj.name) {
                out.push(Choice::exact(Op::Delete { name: obj.name.clone() }).weight(1));
            }
            if obj.constraint.is_some() {
                out.push(
                    Choice::exact(Op::ClearConstraint {
                        name: obj.name.clone(),
                    })
                    .weight(2),
                );
            }
        }
        for child in &state.objects {
            if child.constraint.is_none() {
                for parent in &state.objects {
                    if !state.can_parent(&child.name, &parent.name) {
                        continue;
                    }
                    if child.parent.as_deref() == Some(parent.name.as_str()) {
                        continue;
                    }
                    if state.depth_of(&parent.name) + 1 + state.subtree_height(&child.name) > 6 {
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
            for parent in &state.objects {
                if state.would_cycle(&child.name, &parent.name) {
                    out.push(
                        Choice::exact(Op::CycleAttempt {
                            child: child.name.clone(),
                            parent: parent.name.clone(),
                        })
                        .weight(1),
                    );
                }
            }
        }
        for obj in &state.objects {
            if !state.constrain_eligible(obj) {
                continue;
            }
            for target in &state.objects {
                if !state.can_constrain(&obj.name, &target.name) {
                    continue;
                }
                out.push(
                    Choice::exact(Op::Constrain {
                        name: obj.name.clone(),
                        target: target.name.clone(),
                    })
                    .weight(2),
                );
            }
        }
        if !state.objects.is_empty() {
            out.push(Choice::exact(Op::SaveReopen).weight(1));
        }
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let bug = ctx.bug(BUG);
        match action {
            Op::Create {
                kind,
                name,
                sx,
                sy,
                sz,
            } => {
                if ctx.state.find(&name).is_some() || ctx.state.objects.len() >= 7 {
                    return Ok(json!({"skipped": true}));
                }
                let scale = [scale_axis(sx), scale_axis(sy), scale_axis(sz)];
                let (ax, ay, az) = if bug {
                    ("1.0".to_owned(), "1.0".to_owned(), "1.0".to_owned())
                } else {
                    (
                        fmt_f64(scale[0]),
                        fmt_f64(scale[1]),
                        fmt_f64(scale[2]),
                    )
                };
                run_program(
                    app,
                    CREATE_SCRIPT,
                    &[
                        ("kind", kind.clone()),
                        ("name", name.clone()),
                        ("sx", ax),
                        ("sy", ay),
                        ("sz", az),
                    ],
                )?;
                ctx.state.objects.push(ObjModel {
                    name,
                    kind,
                    loc: [0.0, 0.0, 0.0],
                    rot: [0.0, 0.0, 0.0],
                    scale,
                    parent: None,
                    constraint: None,
                });
            }
            Op::Move { name, x, y, z } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                let loc = [coord(x), coord(y), coord(z)];
                run_program(
                    app,
                    MOVE_SCRIPT,
                    &[
                        ("name", name.clone()),
                        ("x", fmt_f64(loc[0])),
                        ("y", fmt_f64(loc[1])),
                        ("z", fmt_f64(loc[2])),
                    ],
                )?;
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.loc = loc;
                }
            }
            Op::Rotate { name, rx, ry, rz } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                let rot = [angle(rx), angle(ry), angle(rz)];
                run_program(
                    app,
                    ROTATE_SCRIPT,
                    &[
                        ("name", name.clone()),
                        ("rx", fmt_f64(rot[0])),
                        ("ry", fmt_f64(rot[1])),
                        ("rz", fmt_f64(rot[2])),
                    ],
                )?;
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.rot = rot;
                }
            }
            Op::Scale { name, sx, sy, sz } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                let scale = [scale_axis(sx), scale_axis(sy), scale_axis(sz)];
                let (ax, ay, az) = if bug {
                    ("1.0".to_owned(), "1.0".to_owned(), "1.0".to_owned())
                } else {
                    (
                        fmt_f64(scale[0]),
                        fmt_f64(scale[1]),
                        fmt_f64(scale[2]),
                    )
                };
                run_program(
                    app,
                    SCALE_SCRIPT,
                    &[
                        ("name", name.clone()),
                        ("sx", ax),
                        ("sy", ay),
                        ("sz", az),
                    ],
                )?;
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.scale = scale;
                }
            }
            Op::Parent { child, parent } => {
                if !ctx.state.can_parent(&child, &parent) {
                    return Ok(json!({"skipped": true}));
                }
                if !bug {
                    run_program(
                        app,
                        PARENT_SCRIPT,
                        &[("child", child.clone()), ("parent", parent.clone())],
                    )?;
                }
                if let Some(obj) = ctx.state.find_mut(&child) {
                    obj.parent = Some(parent);
                }
            }
            Op::Unparent { child } => {
                if ctx.state.find(&child).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                if !bug {
                    run_program(app, UNPARENT_SCRIPT, &[("name", child.clone())])?;
                }
                if let Some(obj) = ctx.state.find_mut(&child) {
                    obj.parent = None;
                }
            }
            Op::Delete { name } => {
                if ctx.state.find(&name).is_none() || ctx.state.is_constraint_target(&name) {
                    return Ok(json!({"skipped": true}));
                }
                run_program(app, DELETE_SCRIPT, &[("name", name.clone())])?;
                ctx.state.objects.retain(|obj| obj.name != name);
                for obj in &mut ctx.state.objects {
                    if obj.parent.as_deref() == Some(name.as_str()) {
                        obj.parent = None;
                    }
                    if obj.constraint.as_deref() == Some(name.as_str()) {
                        obj.constraint = None;
                    }
                }
            }
            Op::CycleAttempt { child, parent } => {
                if ctx.state.find(&child).is_none() || ctx.state.find(&parent).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                run_program(
                    app,
                    CYCLE_SCRIPT,
                    &[("child", child.clone()), ("parent", parent.clone())],
                )?;
            }
            Op::Constrain { name, target } => {
                if !ctx.state.can_constrain(&name, &target) {
                    return Ok(json!({"skipped": true}));
                }
                run_program(
                    app,
                    SET_CONSTRAINT_SCRIPT,
                    &[("name", name.clone()), ("target", target.clone())],
                )?;
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.constraint = Some(target);
                }
            }
            Op::ClearConstraint { name } => {
                if ctx.state.find(&name).is_none() {
                    return Ok(json!({"skipped": true}));
                }
                run_program(
                    app,
                    CLEAR_CONSTRAINT_SCRIPT,
                    &[("name", name.clone())],
                )?;
                if let Some(obj) = ctx.state.find_mut(&name) {
                    obj.constraint = None;
                }
            }
            Op::SaveReopen => {
                run_program(app, SAVE_SCRIPT, &[("path", app.blend_path.clone())])?;
                let mut client = app.daemon.client()?;
                client
                    .call("session.open", json!({"path": app.blend_path}))?
                    .expect_ok("M-BB-06D-1@session.open")?;
            }
        }
        Ok(json!({"ok": true}))
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let mut client = app.daemon.client()?;
        let overview = client
            .call("scene.inspect", json!({"detail": true}))?
            .expect_ok("M-BB-06D-1@inspect")?;
        let overview_rows = overview["objects"].as_array().cloned().unwrap_or_default();
        let mut actual_names: Vec<String> = overview_rows
            .iter()
            .filter_map(|row| row["name"].as_str().map(str::to_owned))
            .collect();
        actual_names.sort();
        let mut expected_names: Vec<String> = state.objects.iter().map(|o| o.name.clone()).collect();
        expected_names.sort();
        if actual_names != expected_names {
            return Err(Failure::assert(
                "M-BB-06D-1@names",
                format!("expected objects {expected_names:?}, got {actual_names:?}"),
            ));
        }
        let total = overview["objects_total"].as_u64().unwrap_or(u64::MAX);
        if total != state.objects.len() as u64 {
            return Err(Failure::assert(
                "M-BB-06D-1@object-count",
                format!("expected {} objects, got {total}", state.objects.len()),
            ));
        }
        if state.objects.is_empty() {
            return Ok(());
        }
        let names_json: Vec<Value> = state.objects.iter().map(|o| json!(o.name)).collect();
        let rows_reply = client
            .call(
                "scene.object_inspect",
                json!({"objects": names_json, "frames": [1]}),
            )?
            .expect_ok("M-BB-06D-1@object-inspect")?;
        let Some(eval_rows) = rows_reply["frames"][0]["objects"].as_array() else {
            return Err(Failure::assert(
                "M-BB-06D-1@eval-frames",
                "scene.object_inspect returned no frame rows",
            ));
        };
        for obj in &state.objects {
            let Some(detail_row) = overview_rows
                .iter()
                .find(|row| row["name"].as_str() == Some(obj.name.as_str()))
            else {
                return Err(Failure::assert(
                    "M-BB-06D-1@row",
                    format!("scene.inspect detail missing {}", obj.name),
                ));
            };
            let expected_parent = match &obj.parent {
                Some(parent) => json!(parent),
                None => Value::Null,
            };
            if detail_row["parent"] != expected_parent {
                return Err(Failure::assert(
                    "M-BB-06D-1@parent",
                    format!(
                        "{}: expected parent {expected_parent}, got {}",
                        obj.name, detail_row["parent"]
                    ),
                ));
            }
            let expected_constraints = usize::from(obj.constraint.is_some());
            let got_constraints = detail_row["constraints"].as_array().map_or(0, Vec::len);
            if got_constraints != expected_constraints {
                return Err(Failure::assert(
                    "M-BB-06D-1@constraint-count",
                    format!(
                        "{}: expected {expected_constraints} constraints, got {got_constraints}",
                        obj.name
                    ),
                ));
            }
            let Some(eval_row) = eval_rows
                .iter()
                .find(|row| row["name"].as_str() == Some(obj.name.as_str()))
            else {
                return Err(Failure::assert(
                    "M-BB-06D-1@eval-row",
                    format!("scene.object_inspect row missing {}", obj.name),
                ));
            };
            for (key, expected_vec) in [
                ("local_location", obj.loc),
                ("local_rotation_euler", obj.rot),
                ("local_scale", obj.scale),
            ] {
                let got = vec3_field(&eval_row[key], "M-BB-06D-1@local-vector")?;
                for (axis, (g, e)) in got.iter().zip(expected_vec.iter()).enumerate() {
                    if (*g - *e).abs() > 3e-3 {
                        return Err(Failure::assert(
                            "M-BB-06D-1@local",
                            format!(
                                "{} {key}[{axis}]: expected {e}, got {g}",
                                obj.name
                            ),
                        ));
                    }
                }
            }
            let Some(expected_world) = state.world_of(&obj.name) else {
                return Err(Failure::assert(
                    "M-BB-06D-1@world",
                    format!("no model world for {}", obj.name),
                ));
            };
            let expected_mat = expected_rows(&expected_world);
            let Some(actual_rows_value) = eval_row["matrix_world"].as_array() else {
                return Err(Failure::assert(
                    "M-BB-06D-1@matrix",
                    format!("{}: matrix_world is not an array", obj.name),
                ));
            };
            if actual_rows_value.len() != 4 {
                return Err(Failure::assert(
                    "M-BB-06D-1@matrix",
                    format!("{}: matrix has {} rows", obj.name, actual_rows_value.len()),
                ));
            }
            let mut actual_mat = [[f64::NAN; 4]; 4];
            for (r, row_value) in actual_rows_value.iter().enumerate() {
                let Some(cells) = row_value.as_array() else {
                    return Err(Failure::assert(
                        "M-BB-06D-1@matrix",
                        format!("{}: matrix row {r} is not an array", obj.name),
                    ));
                };
                if cells.len() != 4 {
                    return Err(Failure::assert(
                        "M-BB-06D-1@matrix",
                        format!("{}: matrix row {r} has {} cells", obj.name, cells.len()),
                    ));
                }
                for (c, cell_value) in cells.iter().enumerate() {
                    let Some(got) = cell_value.as_f64() else {
                        return Err(Failure::assert(
                            "M-BB-06D-1@matrix",
                            format!("{}: matrix[{r}][{c}] is not a number", obj.name),
                        ));
                    };
                    let want = expected_mat[r][c];
                    if (got - want).abs() > 4e-3 {
                        return Err(Failure::assert(
                            "M-BB-06D-1@world-matrix",
                            format!(
                                "{}: matrix[{r}][{c}] expected {want}, got {got}",
                                obj.name
                            ),
                        ));
                    }
                    actual_mat[r][c] = got;
                }
            }
            let actual_cols = [
                [
                    actual_mat[0][0],
                    actual_mat[1][0],
                    actual_mat[2][0],
                    actual_mat[3][0],
                ],
                [
                    actual_mat[0][1],
                    actual_mat[1][1],
                    actual_mat[2][1],
                    actual_mat[3][1],
                ],
                [
                    actual_mat[0][2],
                    actual_mat[1][2],
                    actual_mat[2][2],
                    actual_mat[3][2],
                ],
                [
                    actual_mat[0][3],
                    actual_mat[1][3],
                    actual_mat[2][3],
                    actual_mat[3][3],
                ],
            ];
            let actual_world = DMat4::from_cols_array_2d(&actual_cols);
            let expected_det = expected_world.determinant();
            let actual_det = actual_world.determinant();
            if (expected_det > 0.0) != (actual_det > 0.0) {
                return Err(Failure::assert(
                    "M-BB-06D-1@determinant-sign",
                    format!(
                        "{}: expected determinant sign of {expected_det}, got {actual_det}",
                        obj.name
                    ),
                ));
            }
            if let Some(vertices) = local_vertices(&obj.kind) {
                let (want_min, want_max) = world_aabb(vertices, &expected_world);
                let insp = client
                    .call("mesh.inspect", json!({"object": obj.name}))?
                    .expect_ok("M-BB-06D-1@mesh-inspect")?;
                let volume = insp["signed_volume"].as_f64().unwrap_or(f64::NAN);
                let expected_volume =
                    local_volume(&obj.kind) * expected_world.determinant().abs();
                if !volume.is_finite() || volume <= 0.0 {
                    return Err(Failure::assert(
                        "M-BB-06D-1@signed-volume",
                        format!("{}: signed_volume {volume} is not positive", obj.name),
                    ));
                }
                if (volume - expected_volume).abs() > 2e-3 + 5e-3 * expected_volume.abs() {
                    return Err(Failure::assert(
                        "M-BB-06D-1@signed-volume",
                        format!(
                            "{}: expected signed_volume {expected_volume}, got {volume}",
                            obj.name
                        ),
                    ));
                }
                let got_min = vec3_field(&insp["bbox"]["min"], "M-BB-06D-1@mesh-bbox")?;
                let got_max = vec3_field(&insp["bbox"]["max"], "M-BB-06D-1@mesh-bbox")?;
                for (axis, (g, w)) in got_min.iter().zip(want_min.iter()).enumerate() {
                    if (*g - *w).abs() > 1e-2 {
                        return Err(Failure::assert(
                            "M-BB-06D-1@mesh-bbox",
                            format!(
                                "{}: bbox min[{axis}] expected {w}, got {g}",
                                obj.name
                            ),
                        ));
                    }
                }
                for (axis, (g, w)) in got_max.iter().zip(want_max.iter()).enumerate() {
                    if (*g - *w).abs() > 1e-2 {
                        return Err(Failure::assert(
                            "M-BB-06D-1@mesh-bbox",
                            format!(
                                "{}: bbox max[{axis}] expected {w}, got {g}",
                                obj.name
                            ),
                        ));
                    }
                }
                if insp["watertight"].as_bool() != Some(true) {
                    return Err(Failure::assert(
                        "M-BB-06D-1@watertight",
                        format!("{}: mesh is not watertight", obj.name),
                    ));
                }
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
