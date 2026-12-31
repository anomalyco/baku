//! T07 (modifiers_deep) model-based black-box test.
//!
//! Drives a real ba-daemon through Blood modifier-stack, shape-key and
//! save/reopen steps, checking scene.object_inspect / mesh.inspect /
//! mesh.evaluate against an independent modifier-stack, translation-shift,
//! topology and shape-key superposition model.

use ba_tear_bb::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "mbb07d-skip-mod-param-or-order";
const PROP: &str = "M-BB-07D-1";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(ModifiersDeepModel)]
}

struct ModifiersDeepModel;

struct ModApp {
    daemon: Daemon,
    _sb: Sandbox,
    cwd: String,
    blend_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModEntry {
    name: String,
    kind: String,
    show_viewport: bool,
    show_render: bool,
    levels: u32,
    render_levels: u32,
    width: f64,
    strength: f64,
    mid_level: f64,
}

impl ModEntry {
    fn sub(level: u32) -> Self {
        Self {
            name: "Sub".into(),
            kind: "SUBSURF".into(),
            show_viewport: true,
            show_render: true,
            levels: level,
            render_levels: level,
            width: 0.0,
            strength: 0.0,
            mid_level: 0.5,
        }
    }

    fn bev(width: f64) -> Self {
        Self {
            name: "Bev".into(),
            kind: "BEVEL".into(),
            show_viewport: true,
            show_render: true,
            levels: 0,
            render_levels: 0,
            width,
            strength: 0.0,
            mid_level: 0.5,
        }
    }

    fn disp(strength: f64) -> Self {
        Self {
            name: "Disp".into(),
            kind: "DISPLACE".into(),
            show_viewport: true,
            show_render: true,
            levels: 0,
            render_levels: 0,
            width: 0.0,
            strength,
            mid_level: 0.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModifiersModel {
    stack: Vec<ModEntry>,
    baked_shift: f64,
    base_tris: Option<u64>,
    w1: i64,
    w2: i64,
}

impl Default for ModifiersModel {
    fn default() -> Self {
        Self {
            stack: vec![ModEntry::sub(1)],
            baked_shift: 0.0,
            base_tris: Some(12),
            w1: 0,
            w2: 0,
        }
    }
}

impl ModifiersModel {
    fn has(&self, name: &str) -> bool {
        self.stack.iter().any(|entry| entry.name == name)
    }

    fn active_disp_shift(&self, render: bool) -> f64 {
        self.stack
            .iter()
            .find(|entry| entry.kind == "DISPLACE")
            .map(|entry| {
                let active = if render { entry.show_render } else { entry.show_viewport };
                if active {
                    entry.strength * (1.0 - entry.mid_level)
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0)
    }

    fn render_disp_shift(&self) -> f64 {
        self.active_disp_shift(true)
    }

    fn viewport_disp_shift(&self) -> f64 {
        self.active_disp_shift(false)
    }

    fn expected_tris(&self, render: bool) -> Option<u64> {
        let active: Vec<&ModEntry> = self
            .stack
            .iter()
            .filter(|entry| if render { entry.show_render } else { entry.show_viewport })
            .collect();
        if active.iter().any(|entry| entry.kind == "BEVEL") {
            return None;
        }
        let mut tris = self.base_tris?;
        if let Some(sub) = active.iter().find(|entry| entry.kind == "SUBSURF") {
            let level = if render { sub.render_levels } else { sub.levels };
            if level > 0 {
                let mut mult = 6u64;
                for _ in 1..level {
                    mult = mult.saturating_mul(4);
                }
                tris = tris.saturating_mul(mult);
            }
        }
        Some(tris)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    AddSub { level: i64 },
    SetSub { levels: i64, render_levels: i64 },
    AddBev { width_pct: i64 },
    SetBev { width_pct: i64 },
    AddDisp { strength_pct: i64 },
    SetDisp { strength_pct: i64, mid_pct: i64 },
    ToggleFlag { target: String, which: String, on: bool },
    RemoveSub,
    RemoveBev,
    RemoveDisp,
    ClearModifiers,
    ApplyModifiers,
    SetShape { w1_pct: i64, w2_pct: i64 },
    SaveReopen,
}

const INIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.box("Mod", 1.0, 1.0, 1.0)?
    let r = s.box("Ref", 1.0, 1.0, 1.0)?
    let _ = m.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let _ = r.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let key = s.mesh("Key",
        [-0.5, -0.5, -0.5,  0.5, -0.5, -0.5,  0.5, 0.5, -0.5,  -0.5, 0.5, -0.5,
         -0.5, -0.5,  0.5,  0.5, -0.5,  0.5,  0.5, 0.5,  0.5,  -0.5, 0.5,  0.5],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
         4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
         3u32, 7u32, 6u32, 3u32, 6u32, 2u32,
         0u32, 4u32, 7u32, 0u32, 7u32, 3u32,
         1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
    let k1 = key.shape_key("S1", [
        -0.5, -0.5,  0.0,  0.5, -0.5,  0.0,  0.5, 0.5,  0.0,  -0.5, 0.5,  0.0,
        -0.5, -0.5,  1.0,  0.5, -0.5,  1.0,  0.5, 0.5,  1.0,  -0.5, 0.5,  1.0])?
    let _ = k1.set(0.0)?
    let k2 = key.shape_key("S2", [
        -0.1, -0.5, -0.5,  0.9, -0.5, -0.5,  0.9, 0.5, -0.5,  -0.1, 0.5, -0.5,
        -0.1, -0.5,  0.5,  0.9, -0.5,  0.5,  0.9, 0.5,  0.5,  -0.1, 0.5,  0.5])?
    let _ = k2.set(0.0)?
}
"#;

const ADD_SUB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let level = baku.arg_u32("level", 1u32)
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: level })?
    let _ = r.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: level })?
}
"#;

const SET_SUB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let levels = baku.arg_f32("levels", 1.0)
    let render_levels = baku.arg_f32("render_levels", 1.0)
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.set_modifier_param("Sub", "levels", levels)?
    let _ = m.set_modifier_param("Sub", "render_levels", render_levels)?
    let _ = r.set_modifier_param("Sub", "levels", levels)?
    let _ = r.set_modifier_param("Sub", "render_levels", render_levels)?
}
"#;

const ADD_BEV_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let width = baku.arg_f32("width", 0.02)
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: width, count: 1u32 })?
    let _ = r.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: width, count: 1u32 })?
    let _ = m.set_modifier_param("Bev", "angle_limit", 0.01)?
    let _ = r.set_modifier_param("Bev", "angle_limit", 0.01)?
}
"#;

const SET_BEV_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let width = baku.arg_f32("width", 0.02)
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.set_modifier_param("Bev", "width", width)?
    let _ = r.set_modifier_param("Bev", "width", width)?
}
"#;

const ADD_DISP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let strength = baku.arg_f32("strength", 0.4)
    let m = s.object("Mod")?
    let _ = m.add_modifier("Disp", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: strength })?
}
"#;

const SET_DISP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let strength = baku.arg_f32("strength", 0.4)
    let mid = baku.arg_f32("mid", 0.5)
    let m = s.object("Mod")?
    let _ = m.set_modifier_param("Disp", "strength", strength)?
    let _ = m.set_modifier_param("Disp", "mid_level", mid)?
}
"#;

const FLAG_BOTH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Sub")
    let param = baku.arg_str("param", "show_viewport")
    let value = baku.arg_f32("value", 1.0)
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.set_modifier_param(name, param, value)?
    let _ = r.set_modifier_param(name, param, value)?
}
"#;

const FLAG_MOD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Disp")
    let param = baku.arg_str("param", "show_viewport")
    let value = baku.arg_f32("value", 1.0)
    let m = s.object("Mod")?
    let _ = m.set_modifier_param(name, param, value)?
}
"#;

const REMOVE_BOTH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Sub")
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.remove_modifier(name)?
    let _ = r.remove_modifier(name)?
}
"#;

const REMOVE_MOD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Disp")
    let m = s.object("Mod")?
    let _ = m.remove_modifier(name)?
}
"#;

const CLEAR_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.clear_modifiers()?
    let _ = r.clear_modifiers()?
}
"#;

const APPLY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.object("Mod")?
    let r = s.object("Ref")?
    let _ = m.apply_modifiers()?
    let _ = r.apply_modifiers()?
}
"#;

const SHAPE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w1 = baku.arg_f32("w1", 0.0)
    let w2 = baku.arg_f32("w2", 0.0)
    let k = s.object("Key")?
    let _ = k.set_shape_key("S1", w1)?
    let _ = k.set_shape_key("S2", w2)?
}
"#;

const KEY_BASE: [[f64; 3]; 8] = [
    [-0.5, -0.5, -0.5],
    [0.5, -0.5, -0.5],
    [0.5, 0.5, -0.5],
    [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.5, 0.5, 0.5],
    [-0.5, 0.5, 0.5],
];

fn fail(tag: &str, msg: String) -> Failure {
    Failure::assert(format!("{PROP}@{tag}"), msg)
}

fn fmt_f(value: f64) -> String {
    format!("{value:.4}")
}

fn run_program(app: &ModApp, code: &str, args: &[(&str, &str)]) -> Result<Value, Failure> {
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

fn modifiers_of(detail: &Value) -> Vec<(String, String, bool, bool)> {
    detail["modifiers"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|m| {
                    (
                        m["name"].as_str().unwrap_or("").to_owned(),
                        m["type"].as_str().unwrap_or("").to_owned(),
                        m["show_viewport"].as_bool().unwrap_or(false),
                        m["show_render"].as_bool().unwrap_or(false),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn bbox_values(mesh: &Value) -> Result<([f64; 3], [f64; 3]), Failure> {
    let min = mesh["bbox"]["min"]
        .as_array()
        .ok_or_else(|| fail("bbox", format!("missing bbox.min: {mesh}")))?;
    let max = mesh["bbox"]["max"]
        .as_array()
        .ok_or_else(|| fail("bbox", format!("missing bbox.max: {mesh}")))?;
    if min.len() != 3 || max.len() != 3 {
        return Err(fail("bbox", format!("bbox length wrong: {mesh}")));
    }
    let mut lo = [0.0f64; 3];
    let mut hi = [0.0f64; 3];
    for (axis, (a, b)) in min.iter().zip(max.iter()).enumerate() {
        lo[axis] = a
            .as_f64()
            .ok_or_else(|| fail("bbox", format!("non-numeric bbox min: {mesh}")))?;
        hi[axis] = b
            .as_f64()
            .ok_or_else(|| fail("bbox", format!("non-numeric bbox max: {mesh}")))?;
    }
    Ok((lo, hi))
}

fn check_closed(mesh: &Value, label: &str) -> Result<(), Failure> {
    if mesh["watertight"].as_bool() != Some(true) {
        return Err(fail("watertight", format!("{label} not watertight: {mesh}")));
    }
    if mesh["boundary_edges"].as_u64() != Some(0) {
        return Err(fail(
            "boundary",
            format!("{label} has boundary edges: {mesh}"),
        ));
    }
    if mesh["non_manifold_edges"].as_u64() != Some(0) {
        return Err(fail(
            "non-manifold",
            format!("{label} has non-manifold edges: {mesh}"),
        ));
    }
    if mesh["connected_components"].as_u64() != Some(1) {
        return Err(fail(
            "components",
            format!("{label} components not 1: {mesh}"),
        ));
    }
    if mesh["genus"].as_u64() != Some(0) {
        return Err(fail("genus", format!("{label} genus not 0: {mesh}")));
    }
    if mesh["signed_volume"].as_f64().unwrap_or(0.0) <= 0.0 {
        return Err(fail(
            "volume",
            format!("{label} signed_volume not positive: {mesh}"),
        ));
    }
    Ok(())
}

fn eval_row<'a>(results: &'a Value, name: &str) -> Result<&'a Value, Failure> {
    results
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["object"].as_str() == Some(name)))
        .ok_or_else(|| {
            fail(
                "evaluate",
                format!("missing mesh.evaluate row for {name}: {results}"),
            )
        })
}

fn positions_bbox(row: &Value, label: &str) -> Result<([f64; 3], [f64; 3]), Failure> {
    let positions = row["positions"]
        .as_array()
        .ok_or_else(|| fail("positions", format!("{label}: missing positions")))?;
    if positions.is_empty() {
        return Err(fail("positions", format!("{label}: empty positions")));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in positions {
        let arr = p
            .as_array()
            .ok_or_else(|| fail("positions", format!("{label}: non-array position")))?;
        if arr.len() != 3 {
            return Err(fail(
                "positions",
                format!("{label}: position length wrong: {p}"),
            ));
        }
        for (axis, item) in arr.iter().enumerate() {
            let v = item
                .as_f64()
                .ok_or_else(|| fail("positions", format!("{label}: non-numeric position")))?;
            if !v.is_finite() {
                return Err(fail(
                    "positions",
                    format!("{label}: non-finite position: {p}"),
                ));
            }
            lo[axis] = lo[axis].min(v);
            hi[axis] = hi[axis].max(v);
        }
    }
    Ok((lo, hi))
}

fn row_tris(row: &Value, label: &str) -> Result<u64, Failure> {
    let faces = row["faces"]
        .as_array()
        .ok_or_else(|| fail("faces", format!("{label}: missing faces")))?;
    if faces.is_empty() {
        return Err(fail("faces", format!("{label}: empty faces")));
    }
    let mut tris = 0u64;
    for face in faces {
        let corners = face
            .as_array()
            .ok_or_else(|| fail("faces", format!("{label}: non-array face: {face}")))?;
        if corners.len() < 3 {
            return Err(fail(
                "faces",
                format!("{label}: face with fewer than 3 corners: {face}"),
            ));
        }
        tris += (corners.len() - 2) as u64;
    }
    Ok(tris)
}

fn expect_ok(client: &mut Client, cmd: &str, params: Value) -> Result<Value, Failure> {
    client
        .call(cmd, params)?
        .expect_ok(&format!("{PROP}@{cmd}"))
}

impl AppTest for ModifiersDeepModel {
    type App = ModApp;
    type Action = Op;
    type Reply = Value;
    type State = ModifiersModel;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t07_modifiers_deep".into(),
            description: Some(
                "Deep modifier state machine: stack add/set/flag/remove/clear/apply for Subsurf, Bevel and Displace plus shape-key superposition and .blend save/reopen checked against independent stack, translation-shift, topology and linear shape-key models".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t07-mod-deep")
            .map_err(|error| Failure::assert(format!("{PROP}@open"), error.to_string()))?;
        let cwd = sb.work_dir.to_string_lossy().into_owned();
        let blend_path = format!("{cwd}/mbt07d.blend");
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt"))?;
        let mut client = daemon.client()?;
        client
            .call("session.reset", json!({}))?
            .expect_ok(&format!("{PROP}@reset"))?;
        let app = ModApp {
            daemon,
            _sb: sb,
            cwd,
            blend_path,
        };
        let _ = run_program(&app, INIT_SCRIPT, &[])?;
        ctx.state = ModifiersModel::default();
        Ok(app)
    }

    fn choices(&self, _app: &ModApp, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let mut out = Vec::new();
        if state.has("Sub") {
            out.push(
                Choice::generated(
                    "set_sub",
                    g::object([
                        ("op", g::constant("SetSub")),
                        ("levels", g::int(1, 2)),
                        ("render_levels", g::int(1, 2)),
                    ]),
                )
                .weight(3),
            );
        } else {
            out.push(
                Choice::generated(
                    "add_sub",
                    g::object([
                        ("op", g::constant("AddSub")),
                        ("level", g::int(1, 2)),
                    ]),
                )
                .weight(2),
            );
        }
        if state.has("Bev") {
            out.push(
                Choice::generated(
                    "set_bev",
                    g::object([
                        ("op", g::constant("SetBev")),
                        ("width_pct", g::int(10, 50)),
                    ]),
                )
                .weight(2),
            );
        } else {
            out.push(
                Choice::generated(
                    "add_bev",
                    g::object([
                        ("op", g::constant("AddBev")),
                        ("width_pct", g::int(10, 50)),
                    ]),
                )
                .weight(2),
            );
        }
        if state.has("Disp") {
            out.push(
                Choice::generated(
                    "set_disp",
                    g::object([
                        ("op", g::constant("SetDisp")),
                        ("strength_pct", g::int(10, 100)),
                        ("mid_pct", g::int(0, 100)),
                    ]),
                )
                .weight(5),
            );
        } else {
            out.push(
                Choice::generated(
                    "add_disp",
                    g::object([
                        ("op", g::constant("AddDisp")),
                        ("strength_pct", g::int(10, 100)),
                    ]),
                )
                .weight(4),
            );
        }
        for target in ["Sub", "Bev", "Disp"] {
            if !state.has(target) {
                continue;
            }
            for which in ["viewport", "render"] {
                let weight = if target == "Disp" { 3 } else { 1 };
                out.push(
                    Choice::generated(
                        format!("toggle_{target}_{which}"),
                        g::object([
                            ("op", g::constant("ToggleFlag")),
                            ("target", g::constant(target)),
                            ("which", g::constant(which)),
                            ("on", g::boolean()),
                        ]),
                    )
                    .weight(weight),
                );
            }
        }
        if state.has("Sub") {
            out.push(Choice::exact(Op::RemoveSub).weight(1));
        }
        if state.has("Bev") {
            out.push(Choice::exact(Op::RemoveBev).weight(1));
        }
        if state.has("Disp") {
            out.push(Choice::exact(Op::RemoveDisp).weight(3));
        }
        if !state.stack.is_empty() {
            out.push(Choice::exact(Op::ClearModifiers).weight(2));
            out.push(Choice::exact(Op::ApplyModifiers).weight(3));
        }
        out.push(
            Choice::generated(
                "set_shape",
                g::object([
                    ("op", g::constant("SetShape")),
                    ("w1_pct", g::int(0, 100)),
                    ("w2_pct", g::int(0, 100)),
                ]),
            )
            .weight(4),
        );
        out.push(Choice::exact(Op::SaveReopen).weight(2));
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let skip = ctx.bug(BUG);
        match action {
            Op::AddSub { level } => {
                let level = level.clamp(1, 2) as u32;
                if !skip {
                    let text = level.to_string();
                    let _ = run_program(app, ADD_SUB_SCRIPT, &[("level", &text)])?;
                }
                ctx.state.stack.push(ModEntry::sub(level));
            }
            Op::SetSub {
                levels,
                render_levels,
            } => {
                let levels = levels.clamp(1, 2) as u32;
                let render_levels = render_levels.clamp(1, 2) as u32;
                if !skip {
                    let lv = fmt_f(f64::from(levels));
                    let rl = fmt_f(f64::from(render_levels));
                    let _ = run_program(
                        app,
                        SET_SUB_SCRIPT,
                        &[("levels", &lv), ("render_levels", &rl)],
                    )?;
                }
                if let Some(entry) = ctx.state.stack.iter_mut().find(|e| e.name == "Sub") {
                    entry.levels = levels;
                    entry.render_levels = render_levels;
                }
            }
            Op::AddBev { width_pct } => {
                let width = width_pct as f64 / 1000.0;
                if !skip {
                    let text = fmt_f(width);
                    let _ = run_program(app, ADD_BEV_SCRIPT, &[("width", &text)])?;
                }
                ctx.state.stack.push(ModEntry::bev(width));
            }
            Op::SetBev { width_pct } => {
                let width = width_pct as f64 / 1000.0;
                if !skip {
                    let text = fmt_f(width);
                    let _ = run_program(app, SET_BEV_SCRIPT, &[("width", &text)])?;
                }
                if let Some(entry) = ctx.state.stack.iter_mut().find(|e| e.name == "Bev") {
                    entry.width = width;
                }
            }
            Op::AddDisp { strength_pct } => {
                let strength = strength_pct as f64 / 100.0;
                if !skip {
                    let text = fmt_f(strength);
                    let _ = run_program(app, ADD_DISP_SCRIPT, &[("strength", &text)])?;
                }
                ctx.state.stack.push(ModEntry::disp(strength));
            }
            Op::SetDisp {
                strength_pct,
                mid_pct,
            } => {
                let strength = strength_pct as f64 / 100.0;
                let mid = mid_pct as f64 / 100.0;
                if !skip {
                    let st = fmt_f(strength);
                    let md = fmt_f(mid);
                    let _ = run_program(
                        app,
                        SET_DISP_SCRIPT,
                        &[("strength", &st), ("mid", &md)],
                    )?;
                }
                if let Some(entry) = ctx.state.stack.iter_mut().find(|e| e.name == "Disp") {
                    entry.strength = strength;
                    entry.mid_level = mid;
                }
            }
            Op::ToggleFlag {
                target,
                which,
                on,
            } => {
                if !matches!(target.as_str(), "Sub" | "Bev" | "Disp")
                    || !matches!(which.as_str(), "viewport" | "render")
                {
                    return Err(fail(
                        "bad-flag-action",
                        format!("unexpected toggle target={target} which={which}"),
                    ));
                }
                let value = if on { "1.0" } else { "0.0" };
                let param = if which == "viewport" {
                    "show_viewport"
                } else {
                    "show_render"
                };
                if !skip {
                    let script = if target == "Disp" {
                        FLAG_MOD_SCRIPT
                    } else {
                        FLAG_BOTH_SCRIPT
                    };
                    let _ = run_program(
                        app,
                        script,
                        &[
                            ("name", target.as_str()),
                            ("param", param),
                            ("value", value),
                        ],
                    )?;
                }
                if let Some(entry) = ctx.state.stack.iter_mut().find(|e| e.name == target) {
                    if which == "viewport" {
                        entry.show_viewport = on;
                    } else {
                        entry.show_render = on;
                    }
                }
            }
            Op::RemoveSub => {
                if !skip {
                    let _ = run_program(app, REMOVE_BOTH_SCRIPT, &[("name", "Sub")])?;
                }
                ctx.state.stack.retain(|e| e.name != "Sub");
            }
            Op::RemoveBev => {
                if !skip {
                    let _ = run_program(app, REMOVE_BOTH_SCRIPT, &[("name", "Bev")])?;
                }
                ctx.state.stack.retain(|e| e.name != "Bev");
            }
            Op::RemoveDisp => {
                if !skip {
                    let _ = run_program(app, REMOVE_MOD_SCRIPT, &[("name", "Disp")])?;
                }
                ctx.state.stack.retain(|e| e.name != "Disp");
            }
            Op::ClearModifiers => {
                if !skip {
                    let _ = run_program(app, CLEAR_SCRIPT, &[])?;
                }
                ctx.state.stack.clear();
            }
            Op::ApplyModifiers => {
                let shift = ctx.state.render_disp_shift();
                if !skip {
                    let _ = run_program(app, APPLY_SCRIPT, &[])?;
                }
                let structural = ctx
                    .state
                    .stack
                    .iter()
                    .any(|e| e.show_render && (e.kind == "SUBSURF" || e.kind == "BEVEL"));
                if structural {
                    ctx.state.base_tris = None;
                }
                ctx.state.baked_shift += shift;
                ctx.state.stack.clear();
            }
            Op::SetShape { w1_pct, w2_pct } => {
                let w1 = w1_pct.clamp(0, 100);
                let w2 = w2_pct.clamp(0, 100);
                if !skip {
                    let a = fmt_f(w1 as f64 / 100.0);
                    let b = fmt_f(w2 as f64 / 100.0);
                    let _ = run_program(app, SHAPE_SCRIPT, &[("w1", &a), ("w2", &b)])?;
                }
                ctx.state.w1 = w1;
                ctx.state.w2 = w2;
            }
            Op::SaveReopen => {
                let mut client = app.daemon.client()?;
                let _ = expect_ok(
                    &mut client,
                    "session.save",
                    json!({"path": app.blend_path.as_str()}),
                )?;
                let _ = expect_ok(
                    &mut client,
                    "session.open",
                    json!({"path": app.blend_path.as_str()}),
                )?;
            }
        }
        Ok(json!({"ok": true}))
    }

    fn check(&self, app: &ModApp, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let mut client = app.daemon.client()?;

        let mod_detail = expect_ok(
            &mut client,
            "scene.object_inspect",
            json!({"name": "Mod"}),
        )?;
        let ref_detail = expect_ok(
            &mut client,
            "scene.object_inspect",
            json!({"name": "Ref"}),
        )?;
        let key_detail = expect_ok(
            &mut client,
            "scene.object_inspect",
            json!({"name": "Key"}),
        )?;

        let want_mod: Vec<(String, String, bool, bool)> = state
            .stack
            .iter()
            .map(|e| {
                (
                    e.name.clone(),
                    e.kind.clone(),
                    e.show_viewport,
                    e.show_render,
                )
            })
            .collect();
        let want_ref: Vec<(String, String, bool, bool)> = want_mod
            .iter()
            .filter(|(_, kind, _, _)| kind != "DISPLACE")
            .cloned()
            .collect();
        let got_mod = modifiers_of(&mod_detail);
        if got_mod != want_mod {
            return Err(fail(
                "modifier-stack",
                format!("Mod stack mismatch: want {want_mod:?} got {got_mod:?}"),
            ));
        }
        let got_ref = modifiers_of(&ref_detail);
        if got_ref != want_ref {
            return Err(fail(
                "ref-modifier-stack",
                format!("Ref stack mismatch: want {want_ref:?} got {got_ref:?}"),
            ));
        }

        let blocks = key_detail["key_blocks"]
            .as_array()
            .ok_or_else(|| fail("key-blocks", format!("Key missing key_blocks: {key_detail}")))?;
        let names: Vec<&str> = blocks
            .iter()
            .filter_map(|b| b["name"].as_str())
            .collect();
        for required in ["Basis", "S1", "S2"] {
            if !names.contains(&required) {
                return Err(fail(
                    "key-blocks",
                    format!("Key missing block {required}: {key_detail}"),
                ));
            }
        }
        let mut s1_val = None;
        let mut s2_val = None;
        for block in blocks {
            match block["name"].as_str() {
                Some("S1") => s1_val = block["value"].as_f64(),
                Some("S2") => s2_val = block["value"].as_f64(),
                _ => {}
            }
        }
        let (Some(v1), Some(v2)) = (s1_val, s2_val) else {
            return Err(fail(
                "key-values",
                format!("Key missing S1/S2 values: {key_detail}"),
            ));
        };
        let want_w1 = state.w1 as f64 / 100.0;
        let want_w2 = state.w2 as f64 / 100.0;
        if (v1 - want_w1).abs() > 2e-3 || (v2 - want_w2).abs() > 2e-3 {
            return Err(fail(
                "key-values",
                format!("Key weights mismatch: want ({want_w1}, {want_w2}) got ({v1}, {v2})"),
            ));
        }

        let mod_mesh = expect_ok(&mut client, "mesh.inspect", json!({"object": "Mod"}))?;
        let ref_mesh = expect_ok(&mut client, "mesh.inspect", json!({"object": "Ref"}))?;
        let key_mesh = expect_ok(&mut client, "mesh.inspect", json!({"object": "Key"}))?;
        check_closed(&mod_mesh, "Mod")?;
        check_closed(&ref_mesh, "Ref")?;
        check_closed(&key_mesh, "Key")?;

        let mod_verts = mod_mesh["vertices"].as_u64().unwrap_or(u64::MAX);
        let ref_verts = ref_mesh["vertices"].as_u64().unwrap_or(u64::MAX);
        if mod_verts != ref_verts {
            return Err(fail(
                "vertices",
                format!("Mod/Ref vertex mismatch: {mod_verts} vs {ref_verts}"),
            ));
        }
        let mod_tris = mod_mesh["triangles"].as_u64().unwrap_or(u64::MAX);
        let ref_tris = ref_mesh["triangles"].as_u64().unwrap_or(u64::MAX);
        if mod_tris != ref_tris {
            return Err(fail(
                "triangles",
                format!("Mod/Ref triangle mismatch: {mod_tris} vs {ref_tris}"),
            ));
        }
        if let Some(want_tris) = state.expected_tris(true)
            && mod_tris != want_tris
        {
            return Err(fail(
                "render-triangles",
                format!("Mod render triangles mismatch: want {want_tris} got {mod_tris}"),
            ));
        }
        let mod_vol = mod_mesh["signed_volume"].as_f64().unwrap_or(f64::NAN);
        let ref_vol = ref_mesh["signed_volume"].as_f64().unwrap_or(f64::NAN);
        if !(mod_vol - ref_vol).abs().is_finite() || (mod_vol - ref_vol).abs() > 5e-3 {
            return Err(fail(
                "volume",
                format!("Mod/Ref volume mismatch: {mod_vol} vs {ref_vol}"),
            ));
        }

        let (mod_lo, mod_hi) = bbox_values(&mod_mesh)?;
        let (ref_lo, ref_hi) = bbox_values(&ref_mesh)?;
        let rshift = state.baked_shift + state.render_disp_shift();
        let expect_rlo = [ref_lo[0], ref_lo[1], ref_lo[2] + rshift];
        let expect_rhi = [ref_hi[0], ref_hi[1], ref_hi[2] + rshift];
        for ((glo, ghi), (elo, ehi)) in mod_lo
            .iter()
            .zip(mod_hi.iter())
            .zip(expect_rlo.iter().zip(expect_rhi.iter()))
        {
            if (*glo - *elo).abs() > 4e-3 || (*ghi - *ehi).abs() > 4e-3 {
                return Err(fail(
                    "render-bbox",
                    format!(
                        "Mod render bbox mismatch: got ({mod_lo:?}, {mod_hi:?}) want ({expect_rlo:?}, {expect_rhi:?}) shift={rshift}"
                    ),
                ));
            }
        }

        let key_tris = key_mesh["triangles"].as_u64().unwrap_or(u64::MAX);
        if key_tris != 12 {
            return Err(fail(
                "key-triangles",
                format!("Key triangles want 12 got {key_tris}"),
            ));
        }
        let key_vol = key_mesh["signed_volume"].as_f64().unwrap_or(f64::NAN);
        if (key_vol - 1.0).abs() > 5e-3 {
            return Err(fail(
                "key-volume",
                format!("Key volume want 1.0 got {key_vol}"),
            ));
        }
        let (key_lo, key_hi) = bbox_values(&key_mesh)?;
        let want_klo = [-0.5 + 0.4 * want_w2, -0.5, -0.5 + 0.5 * want_w1];
        let want_khi = [0.5 + 0.4 * want_w2, 0.5, 0.5 + 0.5 * want_w1];
        for ((glo, ghi), (wlo, whi)) in key_lo
            .iter()
            .zip(key_hi.iter())
            .zip(want_klo.iter().zip(want_khi.iter()))
        {
            if (*glo - *wlo).abs() > 3e-3 || (*ghi - *whi).abs() > 3e-3 {
                return Err(fail(
                    "key-bbox",
                    format!(
                        "Key bbox mismatch: got ({key_lo:?}, {key_hi:?}) want ({want_klo:?}, {want_khi:?})"
                    ),
                ));
            }
        }

        let eval = expect_ok(
            &mut client,
            "mesh.evaluate",
            json!({"objects": ["Mod", "Ref", "Key"], "solver": "BLENDER"}),
        )?;
        let results = &eval["results"];
        let mod_row = eval_row(results, "Mod")?;
        let ref_row = eval_row(results, "Ref")?;
        let key_row = eval_row(results, "Key")?;
        for (label, row) in [("Mod", mod_row), ("Ref", ref_row), ("Key", key_row)] {
            if row["solver"].as_str() != Some("BLENDER") {
                return Err(fail(
                    "solver",
                    format!("{label} evaluate solver not BLENDER: {row}"),
                ));
            }
        }

        let (mod_vlo, mod_vhi) = positions_bbox(mod_row, "Mod")?;
        let (ref_vlo, ref_vhi) = positions_bbox(ref_row, "Ref")?;
        let vshift = state.baked_shift + state.viewport_disp_shift();
        let expect_vlo = [ref_vlo[0], ref_vlo[1], ref_vlo[2] + vshift];
        let expect_vhi = [ref_vhi[0], ref_vhi[1], ref_vhi[2] + vshift];
        for ((glo, ghi), (elo, ehi)) in mod_vlo
            .iter()
            .zip(mod_vhi.iter())
            .zip(expect_vlo.iter().zip(expect_vhi.iter()))
        {
            if (*glo - *elo).abs() > 4e-3 || (*ghi - *ehi).abs() > 4e-3 {
                return Err(fail(
                    "viewport-bbox",
                    format!(
                        "Mod viewport bbox mismatch: got ({mod_vlo:?}, {mod_vhi:?}) want ({expect_vlo:?}, {expect_vhi:?}) shift={vshift}"
                    ),
                ));
            }
        }
        let mod_faces = row_tris(mod_row, "Mod")?;
        let ref_faces = row_tris(ref_row, "Ref")?;
        if mod_faces != ref_faces {
            return Err(fail(
                "viewport-triangles",
                format!("Mod/Ref viewport triangle mismatch: {mod_faces} vs {ref_faces}"),
            ));
        }
        if let Some(want_faces) = state.expected_tris(false)
            && mod_faces != want_faces
        {
            return Err(fail(
                "viewport-triangles",
                format!(
                    "Mod viewport triangles mismatch: want {want_faces} got {mod_faces}"
                ),
            ));
        }

        let key_pos = key_row["positions"]
            .as_array()
            .ok_or_else(|| fail("key-positions", "Key missing evaluate positions".into()))?;
        if key_pos.len() != KEY_BASE.len() {
            return Err(fail(
                "key-positions",
                format!(
                    "Key position count want {} got {}",
                    KEY_BASE.len(),
                    key_pos.len()
                ),
            ));
        }
        let shift = [0.4 * want_w2, 0.0, 0.5 * want_w1];
        for (idx, base) in KEY_BASE.iter().enumerate() {
            let got = key_pos[idx]
                .as_array()
                .ok_or_else(|| fail("key-positions", format!("Key vertex {idx} non-array")))?;
            if got.len() != 3 {
                return Err(fail(
                    "key-positions",
                    format!("Key vertex {idx} wrong length: {got:?}"),
                ));
            }
            for (axis, base_coord) in base.iter().enumerate() {
                let v = got[axis]
                    .as_f64()
                    .ok_or_else(|| fail("key-positions", format!("Key vertex {idx} non-numeric")))?;
                let want = base_coord + shift[axis];
                if (v - want).abs() > 2e-3 {
                    return Err(fail(
                        "key-positions",
                        format!(
                            "Key vertex {idx} axis {axis} mismatch: want {want} got {v} (w1={want_w1}, w2={want_w2})"
                        ),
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
