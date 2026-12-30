//! T07 (mesh_geometry) model-based black-box test.
//!
//! Drives a real ba-daemon through mesh.bmesh_ops edits and Blood modifier
//! steps, checking mesh.inspect / scene.object_inspect against an independent
//! topology, modifier-stack and bounds model.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "mbb07-skip-mesh-op";
const PROP: &str = "M-BB-07-1";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(MeshGeometryModel)]
}

struct MeshGeometryModel;

struct MeshApp {
    daemon: Daemon,
    _sb: Sandbox,
    cwd: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Translate { x: i64, y: i64, z: i64 },
    Scale { pct: i64 },
    Triangulate,
    AddSubsurf { level: i64 },
    SetLevel { level: i64 },
    RemoveSubsurf,
    ApplyModifiers,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MeshModel {
    loc: [f64; 3],
    dims: [f64; 3],
    triangulated: bool,
    baked_levels: u32,
    active_level: Option<u32>,
    bbox_dirty: bool,
}

impl Default for MeshModel {
    fn default() -> Self {
        Self {
            loc: [0.0; 3],
            dims: [1.0; 3],
            triangulated: false,
            baked_levels: 0,
            active_level: None,
            bbox_dirty: false,
        }
    }
}

impl MeshModel {
    fn total_levels(&self) -> u32 {
        self.baked_levels + self.active_level.unwrap_or(0)
    }

    fn expected_triangles(&self) -> u64 {
        if self.triangulated {
            return 12;
        }
        let levels = self.total_levels();
        if levels == 0 {
            12
        } else {
            72 * 4u64.pow(levels - 1)
        }
    }

    fn expected_raw_counts(&self) -> (u64, u64) {
        if self.triangulated {
            return (8, 12);
        }
        let mut verts = 8u64;
        let mut polys = 12u64;
        for level in 0..self.baked_levels {
            let edges = verts + polys - 2;
            verts += edges + polys;
            polys *= if level == 0 { 3 } else { 4 };
        }
        (verts, polys)
    }
}

const INIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Mesh", 1.0, 1.0, 1.0)?
}
"#;

const ADD_SUB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let level = baku.arg_u32("level", 1u32)
    let o = s.object("Mesh")?
    let _ = o.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: level })?
}
"#;

const SET_LEVEL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let level = baku.arg_f32("level", 1.0)
    let o = s.object("Mesh")?
    let _ = o.set_modifier_param("Sub", "levels", level)?
    let _ = o.set_modifier_param("Sub", "render_levels", level)?
}
"#;

const REMOVE_SUB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("Mesh")?
    let _ = o.remove_modifier("Sub")?
}
"#;

const APPLY_MOD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("Mesh")?
    let _ = o.apply_modifiers()?
}
"#;

fn run_program(app: &MeshApp, code: &str, args: &[(&str, &str)]) -> Result<Value, Failure> {
    let mut client = app.daemon.client()?;
    let encoded: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let reply = client.call("program.run", json!({
        "code": code,
        "cwd": app.cwd,
        "args": encoded,
        "include_qa": false,
    }))?;
    reply.expect_ok(&format!("{PROP}@program.run"))
}

fn bmesh_ops(app: &MeshApp, ops: Value) -> Result<Value, Failure> {
    let mut client = app.daemon.client()?;
    client
        .call("mesh.bmesh_ops", json!({"object": "Mesh", "ops": ops}))?
        .expect_ok(&format!("{PROP}@bmesh_ops"))
}

impl AppTest for MeshGeometryModel {
    type App = MeshApp;
    type Action = Op;
    type Reply = Value;
    type State = MeshModel;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t07_mesh_geometry".into(),
            description: Some(
                "Mesh geometry state machine: bmesh ops, Blood modifier stack lifecycle and bounds checked against mesh.inspect / scene.object_inspect with an independent topology model".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t07-mbt")
            .map_err(|error| Failure::assert(format!("{PROP}@open"), error.to_string()))?;
        let cwd = sb.work_dir.to_string_lossy().into_owned();
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt"))?;
        let mut client = daemon.client()?;
        client
            .call("session.reset", json!({}))?
            .expect_ok(&format!("{PROP}@reset"))?;
        let app = MeshApp { daemon, _sb: sb, cwd };
        let _ = run_program(&app, INIT_SCRIPT, &[])?;
        ctx.state = MeshModel::default();
        Ok(app)
    }

    fn choices(&self, _app: &MeshApp, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let mut out = Vec::new();
        out.push(
            Choice::generated(
                "translate",
                g::object([
                    ("op", g::constant("Translate")),
                    ("x", g::int(-4, 4)),
                    ("y", g::int(-4, 4)),
                    ("z", g::int(-4, 4)),
                ]),
            )
            .weight(2),
        );
        out.push(
            Choice::generated(
                "scale",
                g::object([
                    ("op", g::constant("Scale")),
                    ("pct", g::int(50, 150)),
                ]),
            )
            .weight(2),
        );
        if !state.triangulated && state.baked_levels == 0 && state.active_level.is_none() {
            out.push(Choice::exact(Op::Triangulate).weight(2));
        }
        if state.active_level.is_none() && !state.triangulated && state.baked_levels < 2 {
            let max_level = 2 - state.baked_levels;
            out.push(
                Choice::generated(
                    "add_subsurf",
                    g::object([
                        ("op", g::constant("AddSubsurf")),
                        ("level", g::int(1, max_level as i64)),
                    ]),
                )
                .weight(5),
            );
        }
        if let Some(level) = state.active_level {
            if state.baked_levels == 0 {
                let other: i64 = if level == 1 { 2 } else { 1 };
                out.push(Choice::exact(Op::SetLevel { level: other }).weight(3));
            }
            out.push(Choice::exact(Op::RemoveSubsurf).weight(2));
            out.push(Choice::exact(Op::ApplyModifiers).weight(3));
        }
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
            Op::Translate { x, y, z } => {
                let delta = [x as f64 * 0.25, y as f64 * 0.25, z as f64 * 0.25];
                if !skip {
                    let _ = bmesh_ops(app, json!([{"op": "transform", "translate": delta}]))?;
                }
                for axis in 0..3 {
                    ctx.state.loc[axis] += delta[axis];
                }
            }
            Op::Scale { pct } => {
                let factor = pct as f64 / 100.0;
                if !skip {
                    let _ = bmesh_ops(app, json!([{"op": "scale_verts", "scale": factor}]))?;
                }
                for axis in 0..3 {
                    ctx.state.loc[axis] *= factor;
                    ctx.state.dims[axis] *= factor;
                }
            }
            Op::Triangulate => {
                if !skip {
                    let _ = bmesh_ops(app, json!([{"op": "triangulate"}]))?;
                }
                ctx.state.triangulated = true;
            }
            Op::AddSubsurf { level } => {
                let level = level.clamp(1, 2) as u32;
                if !skip {
                    let text = level.to_string();
                    let _ = run_program(app, ADD_SUB_SCRIPT, &[("level", &text)])?;
                }
                ctx.state.active_level = Some(level);
                ctx.state.bbox_dirty = true;
            }
            Op::SetLevel { level } => {
                let level = level.clamp(1, 2) as u32;
                if !skip {
                    let text = format!("{:.1}", level as f32);
                    let _ = run_program(app, SET_LEVEL_SCRIPT, &[("level", &text)])?;
                }
                ctx.state.active_level = Some(level);
            }
            Op::RemoveSubsurf => {
                if !skip {
                    let _ = run_program(app, REMOVE_SUB_SCRIPT, &[])?;
                }
                ctx.state.active_level = None;
            }
            Op::ApplyModifiers => {
                if !skip {
                    let _ = run_program(app, APPLY_MOD_SCRIPT, &[])?;
                }
                let level = ctx.state.active_level.unwrap_or(0);
                ctx.state.baked_levels = (ctx.state.baked_levels + level).min(2);
                ctx.state.active_level = None;
                ctx.state.bbox_dirty = true;
            }
        }
        Ok(json!({"ok": true}))
    }

    fn check(&self, app: &MeshApp, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let mut client = app.daemon.client()?;
        let detail = client
            .call("scene.object_inspect", json!({"name": "Mesh"}))?
            .expect_ok(&format!("{PROP}@object_inspect"))?;
        let modifiers: Vec<String> = detail["modifiers"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|m| m["name"].as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let expected_mods: Vec<String> = if state.active_level.is_some() {
            vec!["Sub".to_owned()]
        } else {
            Vec::new()
        };
        if modifiers != expected_mods {
            return Err(Failure::mismatch(
                format!("{PROP}@modifiers"),
                &expected_mods,
                &modifiers,
            ));
        }

        let (want_verts, want_polys) = state.expected_raw_counts();
        let got_verts = detail["mesh"]["vertices"].as_u64().unwrap_or(u64::MAX);
        let got_polys = detail["mesh"]["polygons"].as_u64().unwrap_or(u64::MAX);
        if got_verts != want_verts || got_polys != want_polys {
            return Err(Failure::mismatch(
                format!("{PROP}@raw-mesh"),
                json!({"vertices": want_verts, "polygons": want_polys}),
                json!({"vertices": got_verts, "polygons": got_polys}),
            ));
        }

        let mesh = client
            .call("mesh.inspect", json!({"object": "Mesh"}))?
            .expect_ok(&format!("{PROP}@mesh_inspect"))?;
        let want_tris = state.expected_triangles();
        let got_tris = mesh["triangles"].as_u64().unwrap_or(u64::MAX);
        if got_tris != want_tris {
            return Err(Failure::mismatch(
                format!("{PROP}@triangles"),
                want_tris,
                got_tris,
            ));
        }
        if mesh["watertight"].as_bool() != Some(true) {
            return Err(Failure::assert(
                format!("{PROP}@watertight"),
                format!("mesh.inspect not watertight: {mesh}"),
            ));
        }
        if mesh["genus"].as_u64() != Some(0) {
            return Err(Failure::mismatch(
                format!("{PROP}@genus"),
                0,
                mesh["genus"].clone(),
            ));
        }
        if mesh["signed_volume"].as_f64().unwrap_or(0.0) <= 0.0 {
            return Err(Failure::assert(
                format!("{PROP}@volume"),
                format!("mesh.inspect signed_volume not positive: {mesh}"),
            ));
        }

        if !state.bbox_dirty {
            let mut want_min = [0.0f64; 3];
            let mut want_max = [0.0f64; 3];
            for axis in 0..3 {
                want_min[axis] = state.loc[axis] - state.dims[axis] * 0.5;
                want_max[axis] = state.loc[axis] + state.dims[axis] * 0.5;
            }
            let got_min = mesh["bbox"]["min"].as_array().cloned().unwrap_or_default();
            let got_max = mesh["bbox"]["max"].as_array().cloned().unwrap_or_default();
            for axis in 0..3 {
                let lo = got_min.get(axis).and_then(Value::as_f64).unwrap_or(f64::NAN);
                let hi = got_max.get(axis).and_then(Value::as_f64).unwrap_or(f64::NAN);
                if (lo - want_min[axis]).abs() > 2e-3 || (hi - want_max[axis]).abs() > 2e-3 {
                    return Err(Failure::mismatch(
                        format!("{PROP}@bbox"),
                        json!({"axis": axis, "min": want_min[axis], "max": want_max[axis]}),
                        json!({"axis": axis, "min": lo, "max": hi}),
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
