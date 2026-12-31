//! Black-box MBT: stateful shader-node graph editing, material slot swaps and
//! multi-material ROI rendering (M-BB-09D-1).

use ba_tear_bb::oracles::{ExrChannelStats, ExrInfo, read_exr};
use ba_tear_bb::{AppTest, Bins, Choice, Ctx, Daemon, DaemonOpts, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Mutex;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const PROP: &str = "M-BB-09D-1";
const BUG: &str = "mbb09d-skip-relink-or-swap";
const MATS: [&str; 3] = ["M0", "M1", "M2"];
const INITIAL_COLORS: [[f64; 3]; 3] = [
    [0.6, 0.2, 0.2],
    [0.2, 0.5, 0.8],
    [0.5, 0.5, 0.1],
];
const MAT_GB: [[f64; 2]; 3] = [[0.1, 0.2], [0.2, 0.1], [0.15, 0.25]];
const RAMP_C0: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
const RAMP_C1: [[f64; 3]; 3] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]];
const MATH_OPS: [&str; 4] = ["ADD", "MULTIPLY", "MINIMUM", "MAXIMUM"];
const BLENDS: [&str; 3] = ["MIX", "ADD", "MULTIPLY"];

/// Constant Blood program: one op per invocation selected by `op` arg.
const SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "setup")
    if op == "setup" {
        s.sky(0.0, 0.0, 0.0)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
        let m0 = s.material("M0", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
        let m1 = s.material("M1", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
        let m2 = s.material("M2", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
        let g0 = m0.graph()
        let e0 = g0.emission([0.6, 0.2, 0.2], 1.0)?
        let _ = g0.surface(e0, "emission")?
        let g1 = m1.graph()
        let e1 = g1.emission([0.2, 0.5, 0.8], 1.0)?
        let _ = g1.surface(e1, "emission")?
        let g2 = m2.graph()
        let e2 = g2.emission([0.5, 0.5, 0.1], 1.0)?
        let _ = g2.surface(e2, "emission")?
        let left = s.mesh("Left", [-50.0, -50.0, 0.0, 0.0, -50.0, 0.0, 0.0, 50.0, 0.0, -50.0, 50.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(m0)?
        let right = s.mesh("Right", [0.0, -50.0, 0.0, 50.0, -50.0, 0.0, 50.0, 50.0, 0.0, 0.0, 50.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(m1)?
        let _ = left.join([right])?
        let _ = s.mesh("Keep0", [0.0, 0.0, 100.0, 0.01, 0.0, 100.0, 0.0, 0.01, 100.0], [0u32, 1u32, 2u32])?.mat(m0)?
        let _ = s.mesh("Keep1", [0.0, 0.0, 100.0, 0.01, 0.0, 100.0, 0.0, 0.01, 100.0], [0u32, 1u32, 2u32])?.mat(m1)?
        let _ = s.mesh("Keep2", [0.0, 0.0, 100.0, 0.01, 0.0, 100.0, 0.0, 0.01, 100.0], [0u32, 1u32, 2u32])?.mat(m2)?
    } else if op == "set_const" {
        let name = baku.arg_str("mat", "M0")
        let r = baku.arg_f32("r", 0.0)
        let g = baku.arg_f32("g", 0.0)
        let b = baku.arg_f32("b", 0.0)
        let gr = s.find_material(name)?.graph()
        let e = gr.emission([r, g, b], 1.0)?
        let _ = gr.surface(e, "emission")?
    } else if op == "math" {
        let name = baku.arg_str("mat", "M0")
        let mathop = baku.arg_str("mathop", "ADD")
        let a = baku.arg_f32("a", 0.0)
        let b = baku.arg_f32("b", 0.0)
        let ga = baku.arg_f32("ga", 0.0)
        let gb = baku.arg_f32("gb", 0.0)
        let gr = s.find_material(name)?.graph()
        let n = gr.math(mathop)?.float("value1", a)?.float("value2", b)?.flag("use_clamp", false)?
        let cc = gr.node("combine_color")?.input("red", n, "value")?.float("green", ga)?.float("blue", gb)?
        let e = gr.emission([1.0, 1.0, 1.0], 1.0)?.input("color", cc, "color")?
        let _ = gr.surface(e, "emission")?
    } else if op == "mix_color" {
        let name = baku.arg_str("mat", "M0")
        let blend = baku.arg_str("blend", "MIX")
        let fac = baku.arg_f32("fac", 0.0)
        let ar = baku.arg_f32("ar", 0.0)
        let ag = baku.arg_f32("ag", 0.0)
        let br = baku.arg_f32("br", 0.0)
        let bg = baku.arg_f32("bg", 0.0)
        let gr = s.find_material(name)?.graph()
        let m = gr.mix_color(blend, fac)?.vec("a", [ar, ag, 0.2])?.vec("b", [br, bg, 0.4])?.flag("clamp_factor", true)?.flag("clamp_result", false)?
        let e = gr.emission([1.0, 1.0, 1.0], 1.0)?.input("color", m, "result")?
        let _ = gr.surface(e, "emission")?
    } else if op == "map_range" {
        let name = baku.arg_str("mat", "M0")
        let v = baku.arg_f32("v", 0.0)
        let to = baku.arg_f32("to", 1.0)
        let ga = baku.arg_f32("ga", 0.0)
        let gb = baku.arg_f32("gb", 0.0)
        let gr = s.find_material(name)?.graph()
        let mr = gr.map_range(0.0, 1.0, 0.0, to, true)?.float("value", v)?
        let cc = gr.node("combine_color")?.input("red", mr, "result")?.float("green", ga)?.float("blue", gb)?
        let e = gr.emission([1.0, 1.0, 1.0], 1.0)?.input("color", cc, "color")?
        let _ = gr.surface(e, "emission")?
    } else if op == "color_ramp" {
        let name = baku.arg_str("mat", "M0")
        let fac = baku.arg_f32("fac", 0.0)
        let r0 = baku.arg_f32("r0", 0.0)
        let g0 = baku.arg_f32("g0", 0.0)
        let b0 = baku.arg_f32("b0", 0.0)
        let r1 = baku.arg_f32("r1", 0.0)
        let g1 = baku.arg_f32("g1", 0.0)
        let b1 = baku.arg_f32("b1", 0.0)
        let gr = s.find_material(name)?.graph()
        let ramp = gr.color_ramp([baku.RampStop { pos: 0.0, color: [r0, g0, b0, 1.0] }, baku.RampStop { pos: 1.0, color: [r1, g1, b1, 1.0] }])?.text("interpolation", "LINEAR")?.float("fac", fac)?
        let e = gr.emission([1.0, 1.0, 1.0], 1.0)?.input("color", ramp, "color")?
        let _ = gr.surface(e, "emission")?
    } else if op == "swap_slots" {
        let a = baku.arg_str("a", "M0")
        let b = baku.arg_str("b", "M1")
        let o = s.object("Left")?
        let ma = s.find_material(a)?
        let mb = s.find_material(b)?
        let _ = o.set_material_slot(0u32, mb)?
        let _ = o.set_material_slot(1u32, ma)?
    } else if op == "set_slot" {
        let slot = baku.arg_u32("slot", 0u32)
        let name = baku.arg_str("mat", "M0")
        let o = s.object("Left")?
        let m = s.find_material(name)?
        let _ = o.set_material_slot(slot, m)?
    } else if op == "over64" {
        let name = baku.arg_str("mat", "M0")
        let live = baku.arg_bool("live", false)
        let gr = s.find_material(name)?.graph()
        let p0 = gr.principled()?
        let p1 = gr.principled()?
        let mix0 = gr.mix_shader(0.5)?.input("closure1", p0, "BSDF")?.input("closure2", p1, "BSDF")?
        let acc = mix0
        let i = 2u32
        while i < 8u32 {
            let layer = gr.principled()?
            let mix = gr.mix_shader(0.5)?.input("closure1", acc, "closure")?.input("closure2", layer, "BSDF")?
            acc = mix
            i = i + 1u32
        }
        if live {
            let _ = gr.surface(acc, "closure")?
        }
    }
}
"#;

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct GraphState {
    colors: [[f64; 3]; 3],
    over64: [bool; 3],
    slots: [usize; 2],
    version: u64,
    reload_epoch: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    SetConst {
        mat: i64,
        r: i64,
        g: i64,
        b: i64,
    },
    Math {
        mat: i64,
        mathop: i64,
        a: i64,
        b: i64,
    },
    MixColor {
        mat: i64,
        blend: i64,
        fac: i64,
        ar: i64,
        ag: i64,
        br: i64,
        bg: i64,
    },
    MapRange {
        mat: i64,
        v: i64,
        to: i64,
    },
    ColorRamp {
        mat: i64,
        fac: i64,
    },
    SwapSlots,
    ReassignSlot {
        slot: i64,
        mat: i64,
    },
    AttachDeadOver64 {
        slot: i64,
    },
    AttachLiveOver64 {
        slot: i64,
    },
    SaveReload,
}

struct App {
    daemon: Daemon,
    cwd: String,
    last_ok: Mutex<Option<String>>,
}

fn fmt(v: f64) -> String {
    format!("{:.3}", if v == 0.0 { 0.0 } else { v })
}

fn run_program(app: &App, args: &[(&str, &str)]) -> Result<Value, Failure> {
    let mut client = app.daemon.client()?;
    let encoded: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let reply = client.call(
        "program.run",
        json!({
            "code": SCRIPT,
            "cwd": app.cwd,
            "args": encoded,
            "include_qa": false,
        }),
    )?;
    reply.expect_ok(&format!("{PROP}@program.run"))
}

fn channel<'a>(info: &'a ExrInfo, leaf: &str) -> Result<&'a ExrChannelStats, Failure> {
    if let Some(c) = info.channels.get(leaf) {
        return Ok(c);
    }
    info.channels
        .iter()
        .find(|(k, _)| k.rsplit('.').next() == Some(leaf))
        .map(|(_, c)| c)
        .ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@exr"),
                format!("missing EXR channel {leaf}; have {:?}", info.channels.keys().collect::<Vec<_>>()),
            )
        })
}

fn roi_mean(info: &ExrInfo, ch: &ExrChannelStats, x0: usize, x1: usize) -> Result<f64, Failure> {
    let w = info.width;
    let h = info.height;
    if w == 0 || h == 0 || x1 > w || ch.samples.len() < w * h {
        return Err(Failure::assert(
            format!("{PROP}@exr"),
            format!("bad EXR shape {}x{} or samples {} for ROI {x0}..{x1}", w, h, ch.samples.len()),
        ));
    }
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for row in ch.samples.chunks_exact(w).take(h) {
        for &v in &row[x0..x1] {
            sum += f64::from(v);
            count += 1;
        }
    }
    if count == 0 {
        return Err(Failure::assert(format!("{PROP}@exr"), "empty ROI".to_owned()));
    }
    Ok(sum / count as f64)
}

struct ShaderGraphDeep;

impl AppTest for ShaderGraphDeep {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = GraphState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t09_shader_graph_deep".into(),
            description: Some(
                "Stateful shader-node graph editing and material slot swaps on a joined two-tile mesh with analytic linear-RGB EXR verification".into(),
            ),
            max_steps: Some(7),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let daemon = Daemon::start_isolated(DaemonOpts::supervised("bb_t09_shader_deep"))
            .map_err(|f| Failure::assert(format!("{PROP}@daemon"), f.to_string()))?;
        let cwd = {
            let sb = daemon
                .sandbox()
                .ok_or_else(|| Failure::assert(format!("{PROP}@sandbox"), "daemon has no sandbox"))?;
            sb.work_dir.to_string_lossy().into_owned()
        };
        let app = App {
            daemon,
            cwd,
            last_ok: Mutex::new(None),
        };
        {
            let mut client = app.daemon.client()?;
            client
                .call("session.reset", json!({}))?
                .expect_ok(&format!("{PROP}@reset"))?;
        }
        let _ = run_program(&app, &[("op", "setup")])?;
        ctx.state = GraphState {
            colors: INITIAL_COLORS,
            over64: [false; 3],
            slots: [0, 1],
            version: 0,
            reload_epoch: 0,
        };
        Ok(app)
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let live_over64 = ctx.state.over64.contains(&true);
        let mut out = vec![
            Choice::generated(
                "SetConst",
                g::object([
                    ("op", g::constant("SetConst")),
                    ("mat", g::int(0, 2)),
                    ("r", g::int(0, 10)),
                    ("g", g::int(0, 10)),
                    ("b", g::int(0, 10)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "Math",
                g::object([
                    ("op", g::constant("Math")),
                    ("mat", g::int(0, 2)),
                    ("mathop", g::int(0, 3)),
                    ("a", g::int(0, 10)),
                    ("b", g::int(0, 10)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "MixColor",
                g::object([
                    ("op", g::constant("MixColor")),
                    ("mat", g::int(0, 2)),
                    ("blend", g::int(0, 2)),
                    ("fac", g::int(0, 10)),
                    ("ar", g::int(0, 4)),
                    ("ag", g::int(0, 4)),
                    ("br", g::int(0, 4)),
                    ("bg", g::int(0, 4)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "MapRange",
                g::object([
                    ("op", g::constant("MapRange")),
                    ("mat", g::int(0, 2)),
                    ("v", g::int(0, 15)),
                    ("to", g::int(1, 20)),
                ]),
            )
            .weight(3),
            Choice::generated(
                "ColorRamp",
                g::object([
                    ("op", g::constant("ColorRamp")),
                    ("mat", g::int(0, 2)),
                    ("fac", g::int(0, 10)),
                ]),
            )
            .weight(3),
            Choice::exact(Op::SwapSlots).weight(4),
            Choice::generated(
                "AttachDeadOver64",
                g::object([
                    ("op", g::constant("AttachDeadOver64")),
                    ("slot", g::int(0, 1)),
                ]),
            )
            .weight(6),
            Choice::exact(Op::SaveReload).weight(6),
        ];
        if !live_over64 {
            out.push(
                Choice::generated(
                    "AttachLiveOver64",
                    g::object([
                        ("op", g::constant("AttachLiveOver64")),
                        ("slot", g::int(0, 1)),
                    ]),
                )
                .weight(6),
            );
            out.push(
                Choice::generated(
                    "ReassignSlot",
                    g::object([
                        ("op", g::constant("ReassignSlot")),
                        ("slot", g::int(0, 1)),
                        ("mat", g::int(0, 2)),
                    ]),
                )
                .weight(4),
            );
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
        let live_attach = matches!(&action, Op::AttachLiveOver64 { .. });
        match action {
            Op::SetConst { mat, r, g, b } => {
                let mi = mat.clamp(0, 2) as usize;
                let name = MATS[mi];
                let rv = r.clamp(0, 10) as f64 / 10.0;
                let gv = g.clamp(0, 10) as f64 / 10.0;
                let bv = b.clamp(0, 10) as f64 / 10.0;
                if !skip {
                    let rs = fmt(rv);
                    let gs = fmt(gv);
                    let bs = fmt(bv);
                    let _ = run_program(
                        app,
                        &[
                            ("op", "set_const"),
                            ("mat", name),
                            ("r", rs.as_str()),
                            ("g", gs.as_str()),
                            ("b", bs.as_str()),
                        ],
                    )?;
                }
                ctx.state.colors[mi] = [rv, gv, bv];
                ctx.state.over64[mi] = false;
                ctx.state.version += 1;
            }
            Op::Math {
                mat,
                mathop,
                a,
                b,
            } => {
                let mi = mat.clamp(0, 2) as usize;
                let name = MATS[mi];
                let op_idx = mathop.rem_euclid(4) as usize;
                let op_name = MATH_OPS[op_idx];
                let av = a.clamp(0, 10) as f64 / 10.0;
                let bv = b.clamp(0, 10) as f64 / 10.0;
                let red = match op_idx {
                    0 => av + bv,
                    1 => av * bv,
                    2 => av.min(bv),
                    _ => av.max(bv),
                };
                let [ga, gb] = MAT_GB[mi];
                if !skip {
                    let avs = fmt(av);
                    let bvs = fmt(bv);
                    let gas = fmt(ga);
                    let gbs = fmt(gb);
                    let _ = run_program(
                        app,
                        &[
                            ("op", "math"),
                            ("mat", name),
                            ("mathop", op_name),
                            ("a", avs.as_str()),
                            ("b", bvs.as_str()),
                            ("ga", gas.as_str()),
                            ("gb", gbs.as_str()),
                        ],
                    )?;
                }
                ctx.state.colors[mi] = [red, ga, gb];
                ctx.state.over64[mi] = false;
                ctx.state.version += 1;
            }
            Op::MixColor {
                mat,
                blend,
                fac,
                ar,
                ag,
                br,
                bg,
            } => {
                let mi = mat.clamp(0, 2) as usize;
                let name = MATS[mi];
                let blend_idx = blend.rem_euclid(3) as usize;
                let blend_name = BLENDS[blend_idx];
                let f = fac.clamp(0, 10) as f64 / 10.0;
                let arv = ar.clamp(0, 4) as f64 / 10.0;
                let agv = ag.clamp(0, 4) as f64 / 10.0;
                let brv = br.clamp(0, 4) as f64 / 10.0;
                let bgv = bg.clamp(0, 4) as f64 / 10.0;
                let ca = [arv, agv, 0.2];
                let cb = [brv, bgv, 0.4];
                let col = std::array::from_fn(|i| match blend_idx {
                    0 => ca[i] * (1.0 - f) + cb[i] * f,
                    1 => ca[i] * (1.0 - f) + (ca[i] + cb[i]) * f,
                    _ => ca[i] * (1.0 - f) + (ca[i] * cb[i]) * f,
                });
                if !skip {
                    let facs = fmt(f);
                    let ars = fmt(arv);
                    let ags = fmt(agv);
                    let brs = fmt(brv);
                    let bgs = fmt(bgv);
                    let _ = run_program(
                        app,
                        &[
                            ("op", "mix_color"),
                            ("mat", name),
                            ("blend", blend_name),
                            ("fac", facs.as_str()),
                            ("ar", ars.as_str()),
                            ("ag", ags.as_str()),
                            ("br", brs.as_str()),
                            ("bg", bgs.as_str()),
                        ],
                    )?;
                }
                ctx.state.colors[mi] = col;
                ctx.state.over64[mi] = false;
                ctx.state.version += 1;
            }
            Op::MapRange { mat, v, to } => {
                let mi = mat.clamp(0, 2) as usize;
                let name = MATS[mi];
                let vv = v.clamp(0, 15) as f64 / 10.0;
                let tov = to.clamp(1, 20) as f64 / 10.0;
                let red = vv.clamp(0.0, 1.0) * tov;
                let [ga, gb] = MAT_GB[mi];
                if !skip {
                    let vs = fmt(vv);
                    let tos = fmt(tov);
                    let gas = fmt(ga);
                    let gbs = fmt(gb);
                    let _ = run_program(
                        app,
                        &[
                            ("op", "map_range"),
                            ("mat", name),
                            ("v", vs.as_str()),
                            ("to", tos.as_str()),
                            ("ga", gas.as_str()),
                            ("gb", gbs.as_str()),
                        ],
                    )?;
                }
                ctx.state.colors[mi] = [red, ga, gb];
                ctx.state.over64[mi] = false;
                ctx.state.version += 1;
            }
            Op::ColorRamp { mat, fac } => {
                let mi = mat.clamp(0, 2) as usize;
                let name = MATS[mi];
                let f = fac.clamp(0, 10) as f64 / 10.0;
                let c0 = RAMP_C0[mi];
                let c1 = RAMP_C1[mi];
                let col = std::array::from_fn(|i| c0[i] * (1.0 - f) + c1[i] * f);
                if !skip {
                    let facs = fmt(f);
                    let r0 = fmt(c0[0]);
                    let g0 = fmt(c0[1]);
                    let b0 = fmt(c0[2]);
                    let r1 = fmt(c1[0]);
                    let g1 = fmt(c1[1]);
                    let b1 = fmt(c1[2]);
                    let _ = run_program(
                        app,
                        &[
                            ("op", "color_ramp"),
                            ("mat", name),
                            ("fac", facs.as_str()),
                            ("r0", r0.as_str()),
                            ("g0", g0.as_str()),
                            ("b0", b0.as_str()),
                            ("r1", r1.as_str()),
                            ("g1", g1.as_str()),
                            ("b1", b1.as_str()),
                        ],
                    )?;
                }
                ctx.state.colors[mi] = col;
                ctx.state.over64[mi] = false;
                ctx.state.version += 1;
            }
            Op::SwapSlots => {
                let old0 = ctx.state.slots[0].min(2);
                let old1 = ctx.state.slots[1].min(2);
                if !skip {
                    let _ = run_program(
                        app,
                        &[("op", "swap_slots"), ("a", MATS[old0]), ("b", MATS[old1])],
                    )?;
                }
                ctx.state.slots[0] = old1;
                ctx.state.slots[1] = old0;
                ctx.state.version += 1;
            }
            Op::ReassignSlot { slot, mat } => {
                let slot_idx = slot.clamp(0, 1) as usize;
                let mi = mat.clamp(0, 2) as usize;
                if !skip {
                    let slot_s = slot_idx.to_string();
                    let _ = run_program(
                        app,
                        &[
                            ("op", "set_slot"),
                            ("slot", slot_s.as_str()),
                            ("mat", MATS[mi]),
                        ],
                    )?;
                }
                ctx.state.slots[slot_idx] = mi;
                ctx.state.version += 1;
            }
            Op::AttachDeadOver64 { slot } | Op::AttachLiveOver64 { slot } => {
                let live = live_attach;
                let slot_idx = slot.clamp(0, 1) as usize;
                let mi = ctx.state.slots[slot_idx].min(2);
                if !skip {
                    let _ = run_program(
                        app,
                        &[
                            ("op", "over64"),
                            ("mat", MATS[mi]),
                            ("live", if live { "true" } else { "false" }),
                        ],
                    )?;
                }
                if live {
                    ctx.state.over64[mi] = true;
                }
                ctx.state.version += 1;
            }
            Op::SaveReload => {
                let path = {
                    let sb = app.daemon.sandbox().ok_or_else(|| {
                        Failure::assert(format!("{PROP}@sandbox"), "daemon has no sandbox")
                    })?;
                    sb.path(format!(
                        "mbt_state_{}_{}.blend",
                        ctx.state.reload_epoch, ctx.state.version
                    ))
                };
                let path_s = path.to_string_lossy().into_owned();
                let mut client = app.daemon.client()?;
                client
                    .call("session.save", json!({"path": path_s, "copy": true}))?
                    .expect_ok(&format!("{PROP}@save"))?;
                client
                    .call("session.reset", json!({}))?
                    .expect_ok(&format!("{PROP}@reset"))?;
                client
                    .call("session.open", json!({"path": path_s}))?
                    .expect_ok(&format!("{PROP}@open-blend"))?;
                ctx.state.reload_epoch += 1;
                ctx.state.version += 1;
            }
        }
        Ok(json!({"ok": true}))
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let key = format!("{state:?}");
        {
            let guard = app
                .last_ok
                .lock()
                .map_err(|_| Failure::assert(format!("{PROP}@cache"), "check cache poisoned"))?;
            if guard.as_deref() == Some(key.as_str()) {
                return Ok(());
            }
        }

        let mut client = app.daemon.client()?;
        let detail = client
            .call("scene.object_inspect", json!({"name": "Left"}))?
            .expect_ok(&format!("{PROP}@object_inspect"))?;
        let materials: Vec<Option<String>> = detail["materials"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let want_slots = vec![
            Some(MATS[state.slots[0]].to_owned()),
            Some(MATS[state.slots[1]].to_owned()),
        ];
        if materials != want_slots {
            return Err(Failure::assert(
                format!("{PROP}@slots"),
                format!("want material slots {want_slots:?}, got {materials:?}"),
            ));
        }

        let exr_path = {
            let sb = app.daemon.sandbox().ok_or_else(|| {
                Failure::assert(format!("{PROP}@sandbox"), "daemon has no sandbox")
            })?;
            sb.path(format!("mbt_check_{}.exr", state.version))
        };
        let exr_s = exr_path.to_string_lossy().into_owned();
        let render = client
            .call(
                "render.frame",
                json!({
                    "frame": 0,
                    "path": exr_s,
                    "width": 16,
                    "height": 8,
                    "samples": 1,
                    "denoise": false,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "file_format": "OPEN_EXR",
                    "strict_warnings": false,
                }),
            )?
            .expect_ok(&format!("{PROP}@render"))?;

        let shader_warnings: Vec<String> = render["warnings"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|w| w.contains("Cycles' shader"))
            .map(str::to_owned)
            .collect();
        let expected_live: Vec<usize> = (0..3).filter(|&i| state.over64[i]).collect();
        if expected_live.is_empty() {
            if !shader_warnings.is_empty() {
                return Err(Failure::assert(
                    format!("{PROP}@warnings"),
                    format!("unexpected shader warnings: {shader_warnings:?}"),
                ));
            }
        } else {
            if shader_warnings.len() != 1 {
                return Err(Failure::assert(
                    format!("{PROP}@warnings"),
                    format!("expected one closure warning, got {shader_warnings:?}"),
                ));
            }
            let w = &shader_warnings[0];
            if !w.contains("closure limit") {
                return Err(Failure::assert(
                    format!("{PROP}@warnings"),
                    format!("expected closure-limit warning, got {w:?}"),
                ));
            }
            for &i in &expected_live {
                let quoted = format!("'{}'", MATS[i]);
                if !w.contains(&quoted) {
                    return Err(Failure::assert(
                        format!("{PROP}@warnings"),
                        format!("warning missing over-limit material {quoted}: {w:?}"),
                    ));
                }
            }
            for (i, name) in MATS.iter().enumerate() {
                if !expected_live.contains(&i) {
                    let quoted = format!("'{name}'");
                    if w.contains(&quoted) {
                        return Err(Failure::assert(
                            format!("{PROP}@warnings"),
                            format!("warning wrongly names clean material {quoted}: {w:?}"),
                        ));
                    }
                }
            }
        }

        let info = read_exr(&exr_path)
            .map_err(|e| Failure::assert(format!("{PROP}@exr"), format!("{e:#}")))?;
        if info.width != 16 || info.height != 8 {
            return Err(Failure::assert(
                format!("{PROP}@exr"),
                format!("expected 16x8 EXR, got {}x{}", info.width, info.height),
            ));
        }
        let r_ch = channel(&info, "R")?;
        let g_ch = channel(&info, "G")?;
        let b_ch = channel(&info, "B")?;
        for slot_idx in 0..2 {
            let mi = state.slots[slot_idx];
            if state.over64[mi] {
                continue;
            }
            let (x0, x1) = if slot_idx == 0 { (0, 8) } else { (8, 16) };
            let got = [
                roi_mean(&info, r_ch, x0, x1)?,
                roi_mean(&info, g_ch, x0, x1)?,
                roi_mean(&info, b_ch, x0, x1)?,
            ];
            let want = state.colors[mi];
            for (c, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                if (*g - *w).abs() > 0.01 {
                    return Err(Failure::assert(
                        format!("{PROP}@roi"),
                        format!(
                            "slot {slot_idx} material {} channel {c}: want {w:.4}, got {g:.4} (got {got:?}, want {want:?}, warnings {shader_warnings:?})",
                            MATS[mi]
                        ),
                    ));
                }
            }
        }

        let mut guard = app
            .last_ok
            .lock()
            .map_err(|_| Failure::assert(format!("{PROP}@cache"), "check cache poisoned"))?;
        *guard = Some(key);
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }

    fn finish(
        &self,
        app: &mut Self::App,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<(), Failure> {
        self.check(app, ctx)
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    let cycles_missing = match Bins::locate() {
        Ok(bins) => bins.cycles_worker.is_none(),
        Err(_) => true,
    };
    if cycles_missing && std::env::var("BA_TEAR_ALLOW_MISSING_OPTIONAL").as_deref() == Ok("1") {
        return Vec::new();
    }
    vec![test(ShaderGraphDeep)]
}
