//! M-BB-08D-1: rig FK/IK + box key / scrub / reopen state machine (black-box, GPU-free).
//!
//! Drives a 3-bone FK armature (Root->Mid->Tip), a 3-bone pole-IK armature with
//! movable Target/Pole, and a keyed Box through a real daemon session using only
//! constant Blood programs with runtime args. Every step is checked against an
//! independent glam::DMat4 FK oracle, analytic IK length/reach/pole-side
//! invariants, a linear/step F-curve oracle and byte-identical scrub checks.
//!
//! Planted bug \`mbb08d-skip-pose-or-ik-move\`: FK keys, IK target/pole moves and
//! box keys are skipped on the SUT while the model state advances; check()
//! detects the mismatch on the very next step.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use glam::{DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const PROP: &str = "M-BB-08D-1";
const BUG: &str = "mbb08d-skip-pose-or-ik-move";
const SESSION: &str = "t08-mbt-rig";

const INIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let ik = rig.duplicate("RigIK")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    // Pre-bend the IK rest chain in the pole plane (all three bone lengths are
    // exactly 1.0: 0.28^2 + 0.96^2 = 1.0) so the solver starts with a real
    // non-collinear bend toward +X instead of a singular straight chain.
    s.armature_put(ik, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.28, 0.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.28, 0.96, 0.0], tail: [0.28, 1.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.28, 1.96, 0.0], tail: [0.0, 2.92, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?.at(0.6, 1.2, 0.0)?
    let pole = s.box("Pole", 0.1, 0.1, 0.1)?.at(2.0, 1.0, 0.0)?
    ik.add_ik_pole("Tip", target, pole, 0.0, 3u32, 200u32)?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], ["Root"], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [])?
    let b = s.box("Box", 0.2, 0.2, 0.2)?
    let _ = b.key_loc(1u32, 0.0, 0.0, 0.0)?.key_rot(1u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 0.0, 0.0, 0.0)?.key_rot(10u32, 0.0, 0.0, 0.0)?
    let _ = b.interp(0u32, baku.Interp.Linear)?
}
"#;

const FK_KEY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let f = baku.arg_f32("f", 1.0)
    let qz = baku.arg_f32("qz", 0.0)
    let qw = baku.arg_f32("qw", 1.0)
    let rig = s.object("Rig")?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [f], ["Root"], [0.0, 0.0, qz, qw], [])?
}
"#;

const IK_MOVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let tx = baku.arg_f32("tx", 0.6)
    let ty = baku.arg_f32("ty", 1.2)
    let tz = baku.arg_f32("tz", 0.0)
    let px = baku.arg_f32("px", 2.0)
    let t = s.object("Target")?
    let _ = t.at(tx, ty, tz)?
    let p = s.object("Pole")?
    let _ = p.at(px, 1.0, 0.0)?
}
"#;

const BOX_KEY_LINEAR: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.arg_u32("f", 1u32)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let b = s.object("Box")?
    let _ = b.key_loc(f, x, y, z)?.key_rot(f, rx, ry, rz)?
    let _ = b.interp(0u32, baku.Interp.Linear)?
}
"#;

const BOX_KEY_STEP: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.arg_u32("f", 1u32)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let b = s.object("Box")?
    let _ = b.key_loc(f, x, y, z)?.key_rot(f, rx, ry, rz)?
    let _ = b.interp(0u32, baku.Interp.Step)?
}
"#;

const BOX_INTERP_LINEAR: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let b = s.object("Box")?
    let _ = b.interp(0u32, baku.Interp.Linear)?
}
"#;

const BOX_INTERP_STEP: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let b = s.object("Box")?
    let _ = b.interp(0u32, baku.Interp.Step)?
}
"#;

const SCRUB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.arg_u32("frame", 1u32)
    s.frame(f)?
}
"#;

const SAVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = baku.arg_str("path", "mbt_rig.blend")
    s.save_blend_current(p)?
}
"#;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(RigIkModel)]
}

struct RigIkModel;

struct RigApp {
    // Declared before _sb so the daemon handle drops before its sandbox.
    daemon: Daemon,
    _sb: Sandbox,
    cwd: String,
    blend_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ScrubCheck {
    frame_a: i32,
    frame_b: i32,
    a_first: String,
    a_second: String,
    b_obs: String,
    frame_a_ok: bool,
    frame_b_ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Model {
    // FK Root pose turns per frame 1..=10 (angle = turn * 45 degrees about Z).
    fk_turns: BTreeMap<i32, i32>,
    // IK target in tenths of a scene unit; pole x sign (+1 or -1).
    ik_target: [i32; 3],
    ik_pole_sign: i32,
    // Box keys: frame -> [x, y, z, rx, ry, rz] in hundredths (units / radians).
    box_keys: BTreeMap<i32, [i32; 6]>,
    box_step: bool,
    frame: i32,
    scrub: Option<ScrubCheck>,
    reopened: bool,
}

impl Default for Model {
    fn default() -> Self {
        let mut fk_turns = BTreeMap::new();
        for f in 1..=10 {
            fk_turns.insert(f, 0);
        }
        let mut box_keys = BTreeMap::new();
        box_keys.insert(1, [0; 6]);
        box_keys.insert(10, [0; 6]);
        Self {
            fk_turns,
            ik_target: [6, 12, 0],
            ik_pole_sign: 1,
            box_keys,
            box_step: false,
            frame: 1,
            scrub: None,
            reopened: false,
        }
    }
}

impl Model {
    fn target_f64(&self) -> [f64; 3] {
        [
            f64::from(self.ik_target[0]) / 10.0,
            f64::from(self.ik_target[1]) / 10.0,
            f64::from(self.ik_target[2]) / 10.0,
        ]
    }

    fn pole_f64(&self) -> [f64; 3] {
        [f64::from(self.ik_pole_sign) * 2.0, 1.0, 0.0]
    }

    fn box_eval(&self, frame: i32) -> ([f64; 3], [f64; 3]) {
        if let Some(key) = self.box_keys.get(&frame) {
            return box_key_pose(key);
        }
        let prev = self.box_keys.range(..frame).next_back();
        let next = self.box_keys.range(frame + 1..).next();
        match (prev, next) {
            (Some((pf, pv)), Some((nf, nv))) => {
                if self.box_step {
                    box_key_pose(pv)
                } else {
                    let t = f64::from(frame - *pf) / f64::from(*nf - *pf);
                    let (pl, pr) = box_key_pose(pv);
                    let (nl, nr) = box_key_pose(nv);
                    (lerp3(pl, nl, t), lerp3(pr, nr, t))
                }
            }
            (Some((_, pv)), None) => box_key_pose(pv),
            (None, Some((_, nv))) => box_key_pose(nv),
            (None, None) => ([0.0; 3], [0.0; 3]),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    KeyFk {
        frame: i32,
        turn: i32,
    },
    MoveIk {
        tx: i32,
        ty: i32,
        tz: i32,
    },
    FarIk {
        tx: i32,
        ty: i32,
        tz: i32,
    },
    FlipPole,
    BoxKey {
        frame: i32,
        x: i32,
        y: i32,
        z: i32,
        rx: i32,
        ry: i32,
        rz: i32,
    },
    BoxInterp {
        step: bool,
    },
    Scrub {
        a: i32,
        b: i32,
    },
    SaveReopen,
}

fn box_key_pose(key: &[i32; 6]) -> ([f64; 3], [f64; 3]) {
    (
        [
            f64::from(key[0]) / 100.0,
            f64::from(key[1]) / 100.0,
            f64::from(key[2]) / 100.0,
        ],
        [
            f64::from(key[3]) / 100.0,
            f64::from(key[4]) / 100.0,
            f64::from(key[5]) / 100.0,
        ],
    )
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn fmt_f(v: f64) -> String {
    format!("{v:.4}")
}

fn fmt_q(v: f64) -> String {
    format!("{v:.6}")
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    len3(sub3(a, b))
}

fn close3(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
}

fn vec3_of(value: &Value) -> Option<[f64; 3]> {
    let arr = value.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        arr[0].as_f64()?,
        arr[1].as_f64()?,
        arr[2].as_f64()?,
    ])
}

fn obj_named<'a>(objects: &'a [Value], name: &str) -> Option<&'a Value> {
    objects
        .iter()
        .find(|o| o["name"].as_str() == Some(name))
}

fn find_bone<'a>(rig: &'a Value, name: &str) -> Option<&'a Value> {
    rig["bones"]
        .as_array()?
        .iter()
        .find(|b| b["name"].as_str() == Some(name))
}

fn fk_points(turn: i32) -> ([DVec3; 3], [DVec3; 3]) {
    let angle = f64::from(turn) * std::f64::consts::FRAC_PI_4;
    let q = DQuat::from_axis_angle(DVec3::new(0.0, 0.0, 1.0), angle);
    let p_root = DMat4::from_quat(q);
    let step = DMat4::from_translation(DVec3::new(0.0, 1.0, 0.0));
    let p_mid = p_root * step;
    let p_tip = p_mid * step;
    let tail_local = DVec3::new(0.0, 1.0, 0.0);
    let mats = [p_root, p_mid, p_tip];
    let mut heads = [DVec3::ZERO; 3];
    let mut tails = [DVec3::ZERO; 3];
    for (i, m) in mats.iter().enumerate() {
        heads[i] = m.w_axis.truncate();
        tails[i] = m.transform_point3(tail_local);
    }
    (heads, tails)
}

fn write_rig_seed_glb(sb: &Sandbox) {
    let mut bin: Vec<u8> = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    bin.extend([0u8; 12]);
    for _ in 0..3 {
        bin.extend([1f32, 0.0, 0.0, 0.0].into_iter().flat_map(|v| v.to_le_bytes()));
    }
    bin.extend([0f32, 0.0, 1.0, 0.0, 0.0, 1.0].into_iter().flat_map(|v| v.to_le_bytes()));
    let mut doc = serde_json::to_vec(&json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Joint"},
            {"name": "RigSeedMesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"name": "Rig", "joints": [0]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}
        ],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2, "TEXCOORD_0": 3}
            }]
        }]
    }))
    .expect("encode rig seed glb json");
    doc.resize(doc.len().next_multiple_of(4), b' ');
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(((28 + doc.len() + bin.len()) as u32).to_le_bytes());
    for (tag, chunk) in [(b"JSON", doc), (b"BIN\0", bin)] {
        bytes.extend((chunk.len() as u32).to_le_bytes());
        bytes.extend(tag);
        bytes.extend(chunk);
    }
    fs::write(sb.path("rig_seed.glb"), bytes).expect("write rig seed glb");
}

fn run_program(app: &RigApp, code: &str, args: &[(&str, &str)]) -> Result<Value, Failure> {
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
    reply.expect_ok(&format!("{PROP}@program.run"))
}

fn call_json(app: &RigApp, cmd: &str, params: Value) -> Result<Value, Failure> {
    let mut client = app.daemon.client()?;
    client.call(cmd, params)?.expect_ok(&format!("{PROP}@{cmd}"))
}

fn scene_frame_is(app: &RigApp, frame: i32) -> Result<bool, Failure> {
    let scene = call_json(app, "scene.inspect", json!({}))?;
    Ok(scene["frame_current"].as_i64() == Some(i64::from(frame)))
}

fn observe_frame(app: &RigApp, frame: i32) -> Result<String, Failure> {
    let rows = call_json(
        app,
        "scene.object_inspect",
        json!({"objects": ["Box", "Rig"], "frames": [frame], "bones": true}),
    )?;
    serde_json::to_string(&rows)
        .map_err(|e| Failure::assert(format!("{PROP}@scrub-encode"), format!("{e:#}")))
}

impl AppTest for RigIkModel {
    type App = RigApp;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t08_rig_ik_deep".into(),
            description: Some(
                "M-BB-08D-1: 3-bone FK keyed rig + pole-IK rig with movable target and pole, \
                 keyed box linear/step interpolation, frame scrub determinism and .blend reopen"
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t08-mbt-rig")
            .map_err(|e| Failure::assert(format!("{PROP}@open"), format!("{e:#}")))?;
        write_rig_seed_glb(&sb);
        let cwd = sb.work_dir.to_string_lossy().into_owned();
        let blend_path = sb.path("mbt_rig.blend").to_string_lossy().into_owned();
        let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct(SESSION))?;
        let app = RigApp {
            daemon,
            _sb: sb,
            cwd,
            blend_path,
        };
        {
            let mut client = app.daemon.client()?;
            client
                .call("session.reset", json!({}))?
                .expect_ok(&format!("{PROP}@reset"))?;
        }
        let _ = run_program(&app, INIT_SCRIPT, &[("seed", &seed)])?;
        ctx.state = Model::default();
        Ok(app)
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "KeyFk",
                g::object([
                    ("op", g::constant("KeyFk")),
                    ("frame", g::int(1, 10)),
                    ("turn", g::int(-2, 2)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "MoveIk",
                g::object([
                    ("op", g::constant("MoveIk")),
                    ("tx", g::int(-12, 12)),
                    ("ty", g::int(8, 16)),
                    ("tz", g::int(-8, 8)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "FarIk",
                g::object([
                    ("op", g::constant("FarIk")),
                    ("tx", g::int(35, 45)),
                    ("ty", g::int(0, 14)),
                    ("tz", g::int(-10, 10)),
                ]),
            )
            .weight(2),
            Choice::exact(Op::FlipPole).weight(2),
            Choice::generated(
                "BoxKey",
                g::object([
                    ("op", g::constant("BoxKey")),
                    ("frame", g::int(1, 10)),
                    ("x", g::int(-30, 30)),
                    ("y", g::int(-30, 30)),
                    ("z", g::int(-30, 30)),
                    ("rx", g::int(-60, 60)),
                    ("ry", g::int(-60, 60)),
                    ("rz", g::int(-60, 60)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "BoxInterp",
                g::object([
                    ("op", g::constant("BoxInterp")),
                    ("step", g::boolean()),
                ]),
            )
            .weight(2),
            Choice::generated(
                "Scrub",
                g::object([
                    ("op", g::constant("Scrub")),
                    ("a", g::int(1, 10)),
                    ("b", g::int(1, 10)),
                ]),
            )
            .weight(2),
            Choice::exact(Op::SaveReopen).weight(1),
        ]
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let skip = ctx.bug(BUG);
        match action {
            Op::KeyFk { frame, turn } => {
                let frame = frame.clamp(1, 10);
                let turn = turn.clamp(-2, 2);
                let angle = f64::from(turn) * std::f64::consts::FRAC_PI_4;
                let qz = (angle * 0.5).sin();
                let qw = (angle * 0.5).cos();
                if !skip {
                    let f_s = fmt_f(f64::from(frame));
                    let qz_s = fmt_q(qz);
                    let qw_s = fmt_q(qw);
                    let _ = run_program(
                        app,
                        FK_KEY_SCRIPT,
                        &[("f", &f_s), ("qz", &qz_s), ("qw", &qw_s)],
                    )?;
                }
                ctx.state.fk_turns.insert(frame, turn);
            }
            Op::MoveIk { tx, ty, tz } => {
                let target = [
                    tx.clamp(-15, 15),
                    ty.clamp(8, 16),
                    tz.clamp(-10, 10),
                ];
                if !skip {
                    let tx_s = fmt_f(f64::from(target[0]) / 10.0);
                    let ty_s = fmt_f(f64::from(target[1]) / 10.0);
                    let tz_s = fmt_f(f64::from(target[2]) / 10.0);
                    let px_s = fmt_f(f64::from(ctx.state.ik_pole_sign) * 2.0);
                    let _ = run_program(
                        app,
                        IK_MOVE_SCRIPT,
                        &[("tx", &tx_s), ("ty", &ty_s), ("tz", &tz_s), ("px", &px_s)],
                    )?;
                }
                ctx.state.ik_target = target;
            }
            Op::FarIk { tx, ty, tz } => {
                let target = [
                    tx.clamp(35, 45),
                    ty.clamp(0, 14),
                    tz.clamp(-10, 10),
                ];
                if !skip {
                    let tx_s = fmt_f(f64::from(target[0]) / 10.0);
                    let ty_s = fmt_f(f64::from(target[1]) / 10.0);
                    let tz_s = fmt_f(f64::from(target[2]) / 10.0);
                    let px_s = fmt_f(f64::from(ctx.state.ik_pole_sign) * 2.0);
                    let _ = run_program(
                        app,
                        IK_MOVE_SCRIPT,
                        &[("tx", &tx_s), ("ty", &ty_s), ("tz", &tz_s), ("px", &px_s)],
                    )?;
                }
                ctx.state.ik_target = target;
            }
            Op::FlipPole => {
                let next_sign = -ctx.state.ik_pole_sign;
                if !skip {
                    let target = ctx.state.ik_target;
                    let tx_s = fmt_f(f64::from(target[0]) / 10.0);
                    let ty_s = fmt_f(f64::from(target[1]) / 10.0);
                    let tz_s = fmt_f(f64::from(target[2]) / 10.0);
                    let px_s = fmt_f(f64::from(next_sign) * 2.0);
                    let _ = run_program(
                        app,
                        IK_MOVE_SCRIPT,
                        &[("tx", &tx_s), ("ty", &ty_s), ("tz", &tz_s), ("px", &px_s)],
                    )?;
                }
                ctx.state.ik_pole_sign = next_sign;
            }
            Op::BoxKey {
                frame,
                x,
                y,
                z,
                rx,
                ry,
                rz,
            } => {
                let frame = frame.clamp(1, 10);
                let key = [
                    x.clamp(-30, 30),
                    y.clamp(-30, 30),
                    z.clamp(-30, 30),
                    rx.clamp(-60, 60),
                    ry.clamp(-60, 60),
                    rz.clamp(-60, 60),
                ];
                if !skip {
                    let (loc, rot) = box_key_pose(&key);
                    let f_s = frame.to_string();
                    let x_s = fmt_f(loc[0]);
                    let y_s = fmt_f(loc[1]);
                    let z_s = fmt_f(loc[2]);
                    let rx_s = fmt_f(rot[0]);
                    let ry_s = fmt_f(rot[1]);
                    let rz_s = fmt_f(rot[2]);
                    let code = if ctx.state.box_step {
                        BOX_KEY_STEP
                    } else {
                        BOX_KEY_LINEAR
                    };
                    let _ = run_program(
                        app,
                        code,
                        &[
                            ("f", &f_s),
                            ("x", &x_s),
                            ("y", &y_s),
                            ("z", &z_s),
                            ("rx", &rx_s),
                            ("ry", &ry_s),
                            ("rz", &rz_s),
                        ],
                    )?;
                }
                ctx.state.box_keys.insert(frame, key);
            }
            Op::BoxInterp { step } => {
                let code = if step {
                    BOX_INTERP_STEP
                } else {
                    BOX_INTERP_LINEAR
                };
                let _ = run_program(app, code, &[])?;
                ctx.state.box_step = step;
            }
            Op::Scrub { a, b } => {
                let a = a.clamp(1, 10);
                let b = b.clamp(1, 10);
                let a_s = a.to_string();
                let b_s = b.to_string();
                let _ = run_program(app, SCRUB_SCRIPT, &[("frame", &a_s)])?;
                let fa_ok = scene_frame_is(app, a)?;
                let a_first = observe_frame(app, a)?;
                let _ = run_program(app, SCRUB_SCRIPT, &[("frame", &b_s)])?;
                let fb_ok = scene_frame_is(app, b)?;
                let b_obs = observe_frame(app, b)?;
                let _ = run_program(app, SCRUB_SCRIPT, &[("frame", &a_s)])?;
                let fa_ok2 = scene_frame_is(app, a)?;
                let a_second = observe_frame(app, a)?;
                ctx.state.frame = a;
                ctx.state.scrub = Some(ScrubCheck {
                    frame_a: a,
                    frame_b: b,
                    a_first,
                    a_second,
                    b_obs,
                    frame_a_ok: fa_ok && fa_ok2,
                    frame_b_ok: fb_ok,
                });
            }
            Op::SaveReopen => {
                let _ = run_program(app, SAVE_SCRIPT, &[("path", &app.blend_path)])?;
                let meta = fs::metadata(&app.blend_path).map_err(|e| {
                    Failure::assert(
                        format!("{PROP}@save"),
                        format!("saved blend missing: {e:#}"),
                    )
                })?;
                if meta.len() == 0 {
                    return Err(Failure::assert(
                        format!("{PROP}@save"),
                        "saved blend is empty".to_owned(),
                    ));
                }
                let opened = call_json(
                    app,
                    "session.open",
                    json!({"path": app.blend_path}),
                )?;
                if opened["object_count"].as_u64().is_none_or(|n| n < 5) {
                    return Err(Failure::assert(
                        format!("{PROP}@reopen"),
                        format!("reopen object_count unexpected: {opened}"),
                    ));
                }
                ctx.state.reopened = true;
            }
        }
        Ok(json!({"ok": true}))
    }

    fn check(&self, app: &RigApp, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let frames: Vec<i64> = (1..=10).collect();
        let rows = call_json(
            app,
            "scene.object_inspect",
            json!({"objects": ["Rig", "Box"], "frames": frames, "bones": true}),
        )?;
        let frame_rows = rows["frames"].as_array().ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@rows"),
                format!("object_inspect missing frames: {rows}"),
            )
        })?;
        for f in 1..=10i32 {
            let row = frame_rows
                .iter()
                .find(|r| r["frame"].as_i64() == Some(i64::from(f)))
                .ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@row"),
                        format!("object_inspect missing frame {f}"),
                    )
                })?;
            let objects = row["objects"].as_array().ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@row"),
                    format!("frame {f} missing objects: {row}"),
                )
            })?;
            let rig = obj_named(objects, "Rig").ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@row"),
                    format!("frame {f} missing Rig object"),
                )
            })?;
            let turn = state.fk_turns.get(&f).copied().unwrap_or(0);
            let (want_heads, want_tails) = fk_points(turn);
            for (idx, name) in ["Root", "Mid", "Tip"].iter().enumerate() {
                let bone = find_bone(rig, name).ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@fk"),
                        format!("frame {f} missing bone {name}"),
                    )
                })?;
                let head = vec3_of(&bone["head"]).ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@fk"),
                        format!("frame {f} bone {name} bad head: {bone}"),
                    )
                })?;
                let tail = vec3_of(&bone["tail"]).ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@fk"),
                        format!("frame {f} bone {name} bad tail: {bone}"),
                    )
                })?;
                let want_head = [want_heads[idx].x, want_heads[idx].y, want_heads[idx].z];
                let want_tail = [want_tails[idx].x, want_tails[idx].y, want_tails[idx].z];
                if !close3(head, want_head, 4e-3) || !close3(tail, want_tail, 4e-3) {
                    return Err(Failure::assert(
                        format!("{PROP}@fk"),
                        format!(
                            "frame {f} turn {turn} bone {name} head {head:?} tail {tail:?}, \
                             expected head {want_head:?} tail {want_tail:?}"
                        ),
                    ));
                }
            }
            let bx = obj_named(objects, "Box").ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@box"),
                    format!("frame {f} missing Box object"),
                )
            })?;
            let loc = vec3_of(&bx["location"]).ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@box"),
                    format!("frame {f} Box bad location: {bx}"),
                )
            })?;
            let rot = vec3_of(&bx["rotation_euler"]).ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@box"),
                    format!("frame {f} Box bad rotation_euler: {bx}"),
                )
            })?;
            let (want_loc, want_rot) = state.box_eval(f);
            if !close3(loc, want_loc, 1.5e-3) || !close3(rot, want_rot, 1.5e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@box"),
                    format!(
                        "frame {f} Box loc {loc:?} rot {rot:?}, expected loc {want_loc:?} \
                         rot {want_rot:?} (step={})",
                        state.box_step
                    ),
                ));
            }
        }

        let ik_rows = call_json(
            app,
            "scene.object_inspect",
            json!({"objects": ["RigIK", "Target", "Pole"], "frames": [1], "bones": true}),
        )?;
        let ik_row = ik_rows["frames"]
            .as_array()
            .and_then(|arr| arr.first())
            .ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@ik"),
                    format!("IK object_inspect missing frame: {ik_rows}"),
                )
            })?;
        let ik_objects = ik_row["objects"].as_array().ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@ik"),
                format!("IK row missing objects: {ik_row}"),
            )
        })?;
        let ik_rig = obj_named(ik_objects, "RigIK").ok_or_else(|| {
            Failure::assert(format!("{PROP}@ik"), "IK row missing RigIK object")
        })?;
        let target_row = obj_named(ik_objects, "Target").ok_or_else(|| {
            Failure::assert(format!("{PROP}@ik"), "IK row missing Target object")
        })?;
        let pole_row = obj_named(ik_objects, "Pole").ok_or_else(|| {
            Failure::assert(format!("{PROP}@ik"), "IK row missing Pole object")
        })?;
        let target_loc = vec3_of(&target_row["location"]).ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@ik-target"),
                format!("Target bad location: {target_row}"),
            )
        })?;
        let want_target = state.target_f64();
        if !close3(target_loc, want_target, 1.5e-3) {
            return Err(Failure::assert(
                format!("{PROP}@ik-target"),
                format!("Target location {target_loc:?} expected {want_target:?}"),
            ));
        }
        let pole_loc = vec3_of(&pole_row["location"]).ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@ik-pole"),
                format!("Pole bad location: {pole_row}"),
            )
        })?;
        let want_pole = state.pole_f64();
        if !close3(pole_loc, want_pole, 1.5e-3) {
            return Err(Failure::assert(
                format!("{PROP}@ik-pole"),
                format!("Pole location {pole_loc:?} expected {want_pole:?}"),
            ));
        }

        let mut bone_pts: Vec<(&str, [f64; 3], [f64; 3])> = Vec::new();
        for name in ["Root", "Mid", "Tip"] {
            let bone = find_bone(ik_rig, name).ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@ik-len"),
                    format!("RigIK missing bone {name}"),
                )
            })?;
            let head = vec3_of(&bone["head"]).ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@ik-len"),
                    format!("RigIK bone {name} bad head: {bone}"),
                )
            })?;
            let tail = vec3_of(&bone["tail"]).ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@ik-len"),
                    format!("RigIK bone {name} bad tail: {bone}"),
                )
            })?;
            let len = dist3(head, tail);
            if (len - 1.0).abs() > 5e-3 {
                return Err(Failure::assert(
                    format!("{PROP}@ik-len"),
                    format!("RigIK bone {name} length {len} != 1.0"),
                ));
            }
            bone_pts.push((name, head, tail));
        }
        let root_head = bone_pts[0].1;
        let mid_head = bone_pts[1].1;
        let tip_tail = bone_pts[2].2;
        if !close3(root_head, [0.0, 0.0, 0.0], 5e-3) {
            return Err(Failure::assert(
                format!("{PROP}@ik-root"),
                format!("RigIK Root head {root_head:?} != [0,0,0]"),
            ));
        }
        let d = dist3(root_head, want_target);
        if d <= 2.3 {
            let reach_err = dist3(tip_tail, want_target);
            if reach_err > 0.09 {
                return Err(Failure::assert(
                    format!("{PROP}@ik-reach"),
                    format!(
                        "reachable target {want_target:?} (d={d:.3}) Tip tail {tip_tail:?} \
                         miss {reach_err:.4}"
                    ),
                ));
            }
            let tdir = sub3(want_target, root_head);
            let pvec = sub3(want_pole, root_head);
            let cp = cross3(tdir, pvec);
            let mid_vec = sub3(mid_head, root_head);
            let cm = cross3(tdir, mid_vec);
            if len3(cp) > 0.1 && (len3(cm) < 0.02 || dot3(cp, cm) <= 0.005) {
                return Err(Failure::assert(
                    format!("{PROP}@ik-pole-side"),
                    format!(
                        "Mid head {mid_head:?} not on pole side (pole {want_pole:?}, \
                         target {want_target:?}, cross dot {})",
                        dot3(cp, cm)
                    ),
                ));
            }
        } else if d >= 3.4 {
            let reach = dist3(root_head, tip_tail);
            if !(2.75..=3.15).contains(&reach) {
                return Err(Failure::assert(
                    format!("{PROP}@ik-maxreach"),
                    format!(
                        "unreachable target {want_target:?} (d={d:.3}) reach {reach} not clamped \
                         near 3.0"
                    ),
                ));
            }
            let tdir = sub3(want_target, root_head);
            let tip_dir = sub3(tip_tail, root_head);
            let denom = len3(tdir) * len3(tip_dir);
            let dot = if denom > 0.0 {
                dot3(tdir, tip_dir) / denom
            } else {
                0.0
            };
            if dot < 0.9 {
                return Err(Failure::assert(
                    format!("{PROP}@ik-maxreach"),
                    format!(
                        "unreachable chain dir {tip_dir:?} not aligned with target {want_target:?} \
                         (dot {dot})"
                    ),
                ));
            }
        }

        if let Some(sc) = &state.scrub {
            if !sc.frame_a_ok || !sc.frame_b_ok {
                return Err(Failure::assert(
                    format!("{PROP}@scrub-frame"),
                    format!(
                        "scrub frames {}->{} did not set scene frame_current \
                         (a_ok={}, b_ok={})",
                        sc.frame_a, sc.frame_b, sc.frame_a_ok, sc.frame_b_ok
                    ),
                ));
            }
            if sc.a_first.is_empty()
                || sc.b_obs.is_empty()
                || sc.a_first != sc.a_second
            {
                return Err(Failure::assert(
                    format!("{PROP}@scrub-determinism"),
                    format!(
                        "scrub {}->{}->{} observations differ or empty ({} vs {} bytes)",
                        sc.frame_a,
                        sc.frame_b,
                        sc.frame_a,
                        sc.a_first.len(),
                        sc.a_second.len()
                    ),
                ));
            }
        }
        if state.reopened {
            let meta = fs::metadata(&app.blend_path).map_err(|e| {
                Failure::assert(
                    format!("{PROP}@blend"),
                    format!("saved blend missing: {e:#}"),
                )
            })?;
            if meta.len() == 0 {
                return Err(Failure::assert(
                    format!("{PROP}@blend"),
                    "saved blend is empty",
                ));
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
