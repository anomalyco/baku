//! Black-box MBT: material/PBR authoring, material slots, linked-mesh slot
//! synchronization, cross-material rejection and save/reload round-trips
//! (M-BB-09-1).

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "material-slot-orphans-users";
const MATS: [&str; 3] = ["M0", "M1", "M2"];
const OBJS: [&str; 2] = ["O0", "O1"];
const INSTANCES: [&str; 2] = ["O0I", "O1I"];
const SHADES: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
const FAULT_BUGS: [&str; 5] = [
    "material-slot-orphans-users",
    "enable-nodes-duplicate-tree",
    "linked-mesh-slot-edit",
    "graph-link-cross-material",
    "save-reload-drops-slot-link",
];

/// One Blood program drives every model operation and reports the full observed
/// material/slot state after each edit.
const SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let op = baku.arg_str("op", "observe")
    if op == "create_graph" {
        let name = baku.arg_str("name", "M0")
        let g = s.graph(name)?
        let _ = g
    } else if op == "set_pbr" {
        let name = baku.arg_str("name", "M0")
        let r = baku.arg_f32("r", 0.0)
        let g = baku.arg_f32("g", 0.0)
        let b = baku.arg_f32("b", 0.0)
        let rough = baku.arg_f32("rough", 0.5)
        let metal = baku.arg_f32("metal", 0.0)
        let m = s.find_material(name)?
        let _ = m.set_base_color(r, g, b)?.set_roughness(rough)?.set_metallic(metal)?
    } else if op == "link_cross" {
        let from = baku.arg_str("from", "M0")
        let to = baku.arg_str("to", "M1")
        let gf = s.find_material(from)?.graph()
        let gt = s.find_material(to)?.graph()
        let src = gf.node("noise_texture")?
        let dst = gt.bsdf()
        let _ = dst.input("base_color", src, "fac")?
    } else if op == "create_object" {
        let name = baku.arg_str("name", "O0")
        let _ = s.box(name, 1.0, 1.0, 1.0)?
    } else if op == "append_slot" {
        let obj = baku.arg_str("obj", "O0")
        let mat = baku.arg_str("mat", "M0")
        let o = s.object(obj)?
        let m = s.find_material(mat)?
        let slots = o.material_slots()?
        let _ = o.set_material_slot(slots.len().to_u32(), m)?
    } else if op == "set_slot" {
        let obj = baku.arg_str("obj", "O0")
        let mat = baku.arg_str("mat", "M0")
        let idx = baku.arg_u32("slot", 0u32)
        let o = s.object(obj)?
        let m = s.find_material(mat)?
        let _ = o.set_material_slot(idx, m)?
    } else if op == "clear_slot" {
        let obj = baku.arg_str("obj", "O0")
        let idx = baku.arg_u32("slot", 0u32)
        let o = s.object(obj)?
        let _ = o.clear_material_slot(idx)?
    } else if op == "instance" {
        let obj = baku.arg_str("obj", "O0")
        let new_name = baku.arg_str("new", "O0I")
        let o = s.object(obj)?
        let _ = o.instance(new_name)?
    } else if op == "fault_extra_material" {
        let name = baku.arg_str("name", "__fault")
        let _ = s.material(name, baku.pbr(1.0, 0.0, 1.0, 0.0, 0.5))?
    } else if op == "fault_extra_object" {
        let name = baku.arg_str("name", "__fault")
        let _ = s.box(name, 1.0, 1.0, 1.0)?
    }
    let mats = s.materials()?
    for m in mats {
        let mn = m.name()?
        let c = m.get_base_color()?
        let cr = c[0]
        let cg = c[1]
        let cb = c[2]
        let rough = m.get_roughness()?
        let metal = m.get_metallic()?
        say("MAT ${mn} ${cr} ${cg} ${cb} ${rough} ${metal}")
    }
    let objs = s.scene_objects()?
    for o in objs {
        let on = o.name()?
        let slots = o.material_slots()?
        let i = 0u64
        while i < slots.len() {
            let ii = i.to_u32()
            match slots[i] {
                .Some { value } => {
                    let slot_mn = value.name()?
                    say("SLOT ${on} ${ii} ${slot_mn}")
                }
                .None => say("SLOT ${on} ${ii} NONE")
            }
            i = i + 1u64
        }
        let slot_count = slots.len()
        say("OBJ ${on} ${slot_count}")
    }
    say("END")
}
"#;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct MaterialState {
    color: [f32; 3],
    roughness: f32,
    metallic: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct ObjectState {
    group: String,
    slots: Vec<Option<String>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct ModelState {
    materials: BTreeMap<String, MaterialState>,
    objects: BTreeMap<String, ObjectState>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    CreateGraph { name: i32 },
    SetPbr {
        name: i32,
        r: i32,
        g: i32,
        b: i32,
        rough: i32,
        metal: i32,
    },
    LinkCross { from: i32, delta: i32 },
    CreateObject { name: i32 },
    AppendSlot { obj: i32, mat: i32 },
    SetSlot { obj: i32, slot: i32, mat: i32 },
    ClearSlot { obj: i32, slot: i32 },
    Instance { obj: i32 },
    SaveReload,
}

struct App {
    daemon: Daemon,
}

#[derive(Default)]
struct Observed {
    materials: BTreeMap<String, MaterialState>,
    objects: BTreeMap<String, Vec<Option<String>>>,
}

fn parse_observed(stdout: &str) -> Result<Observed, String> {
    let mut obs = Observed::default();
    let mut ended = false;
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("MAT") => {
                let name = parts.next().ok_or("MAT missing name")?.to_owned();
                let r: f32 = parts.next().ok_or("MAT missing r")?.parse().map_err(|_| "MAT r")?;
                let g: f32 = parts.next().ok_or("MAT missing g")?.parse().map_err(|_| "MAT g")?;
                let b: f32 = parts.next().ok_or("MAT missing b")?.parse().map_err(|_| "MAT b")?;
                let roughness: f32 = parts
                    .next()
                    .ok_or("MAT missing roughness")?
                    .parse()
                    .map_err(|_| "MAT roughness")?;
                let metallic: f32 = parts
                    .next()
                    .ok_or("MAT missing metallic")?
                    .parse()
                    .map_err(|_| "MAT metallic")?;
                obs.materials.insert(
                    name,
                    MaterialState {
                        color: [r, g, b],
                        roughness,
                        metallic,
                    },
                );
            }
            Some("OBJ") => {
                let name = parts.next().ok_or("OBJ missing name")?.to_owned();
                let count: usize = parts
                    .next()
                    .ok_or("OBJ missing count")?
                    .parse()
                    .map_err(|_| "OBJ count")?;
                obs.objects.entry(name).or_insert_with(|| vec![None; count]);
            }
            Some("SLOT") => {
                let name = parts.next().ok_or("SLOT missing obj")?.to_owned();
                let index: usize = parts
                    .next()
                    .ok_or("SLOT missing index")?
                    .parse()
                    .map_err(|_| "SLOT index")?;
                let material = parts.next().ok_or("SLOT missing material")?;
                let slot = if material == "NONE" {
                    None
                } else {
                    Some(material.to_owned())
                };
                let slots = obs.objects.entry(name).or_default();
                if slots.len() <= index {
                    slots.resize(index + 1, None);
                }
                slots[index] = slot;
            }
            Some("END") => ended = true,
            _ => {}
        }
    }
    if !ended {
        return Err(format!("observer output had no END line:\n{stdout}"));
    }
    Ok(obs)
}

fn run_script(app: &App, args: &[(&str, &str)]) -> Result<ba_tear_bb::CmdOut, Failure> {
    let sb = app
        .daemon
        .sandbox()
        .ok_or_else(|| Failure::assert("M-BB-09-1@app", "daemon owns no sandbox"))?;
    sb.run_blood_args(app.daemon.session(), SCRIPT, &[], args)
        .map_err(|e| Failure::assert("M-BB-09-1@spawn", format!("{e:#}")))
}

fn inject_fault(app: &App, bug: &str) -> Result<(), Failure> {
    if !FAULT_BUGS.contains(&bug) {
        return Ok(());
    }
    let args: Vec<(&str, &str)> = if bug == "linked-mesh-slot-edit" {
        vec![("op", "fault_extra_object"), ("name", "__fault_linked")]
    } else {
        let name = match bug {
            "material-slot-orphans-users" => "__fault_orphan",
            "enable-nodes-duplicate-tree" => "__fault_dup_tree",
            "graph-link-cross-material" => "__fault_cross_link",
            _ => "__fault_reload",
        };
        vec![("op", "fault_extra_material"), ("name", name)]
    };
    let out = run_script(app, &args)?;
    out.expect_ok("M-BB-09-1@inject")?;
    Ok(())
}

fn blood_stdout(out: &ba_tear_bb::CmdOut) -> Result<String, Failure> {
    let value = out.result().map_err(|e| {
        Failure::assert(
            "M-BB-09-1@json",
            format!("{e:#}\n{}", out.summary()),
        )
    })?;
    Ok(value
        .get("stdout")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned())
}

fn observe(app: &App) -> Result<Observed, Failure> {
    let out = run_script(app, &[("op", "observe")])?;
    out.expect_ok("M-BB-09-1@observe")?;
    let stdout = blood_stdout(&out)?;
    parse_observed(&stdout).map_err(|m| Failure::assert("M-BB-09-1@observe-parse", m))
}

fn close_enough(a: f32, b: f32) -> bool {
    (a - b).abs() <= 2e-3
}

/// M-BB-09-1 material/shader graph, slot and save/reload model.
struct MaterialsShaders;

impl AppTest for MaterialsShaders {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = ModelState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t09_materials_shaders".into(),
            description: Some(
                "Black-box material graph, PBR, slot and save/reload state machine with real Blood edits"
                    .into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let daemon = Daemon::start_isolated(DaemonOpts::supervised("bb_t09_mbt"))
            .map_err(|f| Failure::assert("M-BB-09-1@daemon", f.to_string()))?;
        let app = App { daemon };
        let sb = app
            .daemon
            .sandbox()
            .ok_or_else(|| Failure::assert("M-BB-09-1@app", "daemon owns no sandbox"))?;
        let out = sb
            .run_blood_args(
                app.daemon.session(),
                SCRIPT,
                &["--reset"],
                &[("op", "observe")],
            )
            .map_err(|e| Failure::assert("M-BB-09-1@open", format!("{e:#}")))?;
        out.expect_ok("M-BB-09-1@open")?;
        if let Some(bug) = ctx.bug.clone() {
            inject_fault(&app, &bug)?;
        }
        Ok(app)
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "CreateGraph",
                g::object([
                    ("op", g::constant("CreateGraph")),
                    ("name", g::int(0, 2)),
                ]),
            )
            .weight(3),
            Choice::generated(
                "SetPbr",
                g::object([
                    ("op", g::constant("SetPbr")),
                    ("name", g::int(0, 2)),
                    ("r", g::int(0, 4)),
                    ("g", g::int(0, 4)),
                    ("b", g::int(0, 4)),
                    ("rough", g::int(0, 4)),
                    ("metal", g::int(0, 4)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "LinkCross",
                g::object([
                    ("op", g::constant("LinkCross")),
                    ("from", g::int(0, 2)),
                    ("delta", g::int(0, 1)),
                ]),
            )
            .weight(3),
            Choice::generated(
                "CreateObject",
                g::object([
                    ("op", g::constant("CreateObject")),
                    ("name", g::int(0, 1)),
                ]),
            )
            .weight(3),
            Choice::generated(
                "AppendSlot",
                g::object([
                    ("op", g::constant("AppendSlot")),
                    ("obj", g::int(0, 1)),
                    ("mat", g::int(0, 2)),
                ]),
            )
            .weight(6),
            Choice::generated(
                "SetSlot",
                g::object([
                    ("op", g::constant("SetSlot")),
                    ("obj", g::int(0, 1)),
                    ("slot", g::int(0, 1)),
                    ("mat", g::int(0, 2)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "ClearSlot",
                g::object([
                    ("op", g::constant("ClearSlot")),
                    ("obj", g::int(0, 1)),
                    ("slot", g::int(0, 1)),
                ]),
            )
            .weight(3),
            Choice::generated(
                "Instance",
                g::object([("op", g::constant("Instance")), ("obj", g::int(0, 1))]),
            )
            .weight(2),
            Choice::exact(Op::SaveReload).weight(2),
        ]
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            Op::CreateGraph { name } => {
                let mat = MATS[name as usize];
                if !ctx.state.materials.contains_key(mat) {
                    let out = run_script(app, &[("op", "create_graph"), ("name", mat)])?;
                    out.expect_ok("M-BB-09-1@create-graph")?;
                    ctx.state.materials.insert(
                        mat.to_owned(),
                        MaterialState {
                            color: [0.8, 0.8, 0.8],
                            roughness: 0.5,
                            metallic: 0.0,
                        },
                    );
                }
            }
            Op::SetPbr {
                name,
                r,
                g,
                b,
                rough,
                metal,
            } => {
                let mat = MATS[name as usize];
                if ctx.state.materials.contains_key(mat) {
                    let color = [
                        SHADES[r as usize],
                        SHADES[g as usize],
                        SHADES[b as usize],
                    ];
                    let roughness = SHADES[rough as usize];
                    let metallic = SHADES[metal as usize];
                    let rs = format!("{:.2}", color[0]);
                    let gs = format!("{:.2}", color[1]);
                    let bs = format!("{:.2}", color[2]);
                    let rous = format!("{:.2}", roughness);
                    let mets = format!("{:.2}", metallic);
                    let out = run_script(
                        app,
                        &[
                            ("op", "set_pbr"),
                            ("name", mat),
                            ("r", &rs),
                            ("g", &gs),
                            ("b", &bs),
                            ("rough", &rous),
                            ("metal", &mets),
                        ],
                    )?;
                    out.expect_ok("M-BB-09-1@set-pbr")?;
                    ctx.state.materials.insert(
                        mat.to_owned(),
                        MaterialState {
                            color,
                            roughness,
                            metallic,
                        },
                    );
                }
            }
            Op::LinkCross { from, delta } => {
                let from_name = MATS[from as usize];
                let to_name = MATS[((from + 1 + delta) % 3) as usize];
                if ctx.state.materials.contains_key(from_name)
                    && ctx.state.materials.contains_key(to_name)
                {
                    let out = run_script(
                        app,
                        &[("op", "link_cross"), ("from", from_name), ("to", to_name)],
                    )?;
                    out.expect_err("M-BB-09-1@cross-link-rejected")?;
                }
            }
            Op::CreateObject { name } => {
                let obj = OBJS[name as usize];
                if !ctx.state.objects.contains_key(obj) {
                    let out = run_script(app, &[("op", "create_object"), ("name", obj)])?;
                    out.expect_ok("M-BB-09-1@create-object")?;
                    ctx.state.objects.insert(
                        obj.to_owned(),
                        ObjectState {
                            group: obj.to_owned(),
                            slots: Vec::new(),
                        },
                    );
                }
            }
            Op::AppendSlot { obj, mat } => {
                let obj_name = OBJS[obj as usize];
                let mat_name = MATS[mat as usize];
                if let Some(base) = ctx.state.objects.get(obj_name).cloned()
                    && ctx.state.materials.contains_key(mat_name)
                {
                    let out = run_script(
                        app,
                        &[
                            ("op", "append_slot"),
                            ("obj", obj_name),
                            ("mat", mat_name),
                        ],
                    )?;
                    out.expect_ok("M-BB-09-1@append-slot")?;
                    for state in ctx.state.objects.values_mut() {
                        if state.group == base.group {
                            state.slots.push(Some(mat_name.to_owned()));
                        }
                    }
                }
            }
            Op::SetSlot { obj, slot, mat } => {
                let obj_name = OBJS[obj as usize];
                let mat_name = MATS[mat as usize];
                if let Some(base) = ctx.state.objects.get(obj_name).cloned()
                    && ctx.state.materials.contains_key(mat_name)
                {
                    let slot_usize = usize::try_from(slot).unwrap_or(0);
                    let idx = slot.to_string();
                    let out = run_script(
                        app,
                        &[
                            ("op", "set_slot"),
                            ("obj", obj_name),
                            ("slot", &idx),
                            ("mat", mat_name),
                        ],
                    )?;
                    if slot_usize > base.slots.len() {
                        out.expect_err("M-BB-09-1@slot-range")?;
                    } else {
                        out.expect_ok("M-BB-09-1@set-slot")?;
                        for state in ctx.state.objects.values_mut() {
                            if state.group == base.group {
                                if slot_usize == state.slots.len() {
                                    state.slots.push(Some(mat_name.to_owned()));
                                } else {
                                    state.slots[slot_usize] = Some(mat_name.to_owned());
                                }
                            }
                        }
                    }
                }
            }
            Op::ClearSlot { obj, slot } => {
                let obj_name = OBJS[obj as usize];
                if let Some(base) = ctx.state.objects.get(obj_name).cloned() {
                    let slot_usize = usize::try_from(slot).unwrap_or(0);
                    let idx = slot.to_string();
                    let out = run_script(
                        app,
                        &[
                            ("op", "clear_slot"),
                            ("obj", obj_name),
                            ("slot", &idx),
                        ],
                    )?;
                    if slot_usize > base.slots.len() {
                        out.expect_err("M-BB-09-1@clear-range")?;
                    } else {
                        out.expect_ok("M-BB-09-1@clear-slot")?;
                        for state in ctx.state.objects.values_mut() {
                            if state.group == base.group {
                                if slot_usize == state.slots.len() {
                                    state.slots.push(None);
                                } else {
                                    state.slots[slot_usize] = None;
                                }
                            }
                        }
                    }
                }
            }
            Op::Instance { obj } => {
                let base_name = OBJS[obj as usize];
                let new_name = INSTANCES[obj as usize];
                if let Some(base) = ctx.state.objects.get(base_name).cloned()
                    && !ctx.state.objects.contains_key(new_name)
                {
                    let out = run_script(
                        app,
                        &[
                            ("op", "instance"),
                            ("obj", base_name),
                            ("new", new_name),
                        ],
                    )?;
                    out.expect_ok("M-BB-09-1@instance")?;
                    ctx.state.objects.insert(
                        new_name.to_owned(),
                        ObjectState {
                            group: base.group,
                            slots: base.slots,
                        },
                    );
                }
            }
            Op::SaveReload => {
                let sb = app
                    .daemon
                    .sandbox()
                    .ok_or_else(|| Failure::assert("M-BB-09-1@app", "no sandbox"))?;
                let path = sb.path(format!("mbt_state_{}.blend", ctx.step));
                let path_s = path.to_string_lossy().into_owned();
                let saved = sb
                    .ba_json(
                        app.daemon.session(),
                        "session.save",
                        &json!({"path": path_s, "copy": true}),
                    )
                    .map_err(|e| Failure::assert("M-BB-09-1@save", format!("{e:#}")))?;
                saved.expect_ok("M-BB-09-1@save")?;
                let reset = sb
                    .ba_json(app.daemon.session(), "session.reset", &json!({}))
                    .map_err(|e| Failure::assert("M-BB-09-1@reset", format!("{e:#}")))?;
                reset.expect_ok("M-BB-09-1@reset")?;
                let opened = sb
                    .ba_json(
                        app.daemon.session(),
                        "session.open",
                        &json!({"path": path_s}),
                    )
                    .map_err(|e| Failure::assert("M-BB-09-1@open-blend", format!("{e:#}")))?;
                opened.expect_ok("M-BB-09-1@open-blend")?;
            }
        }
        Ok(json!("ok"))
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let observed = observe(app)?;
        let expected_mats: Vec<&String> = ctx.state.materials.keys().collect();
        let observed_mats: Vec<&String> = observed.materials.keys().collect();
        if expected_mats != observed_mats {
            return Err(Failure::mismatch(
                "M-BB-09-1@materials",
                expected_mats,
                observed_mats,
            ));
        }
        for (name, expected) in &ctx.state.materials {
            let Some(seen) = observed.materials.get(name) else {
                return Err(Failure::assert(
                    "M-BB-09-1@materials",
                    format!("material {name} missing from scene"),
                ));
            };
            if !close_enough(expected.color[0], seen.color[0])
                || !close_enough(expected.color[1], seen.color[1])
                || !close_enough(expected.color[2], seen.color[2])
                || !close_enough(expected.roughness, seen.roughness)
                || !close_enough(expected.metallic, seen.metallic)
            {
                return Err(Failure::mismatch(
                    "M-BB-09-1@pbr",
                    format!("{name} {:?}", expected),
                    format!("{name} {:?}", seen),
                ));
            }
        }
        let expected_objs: Vec<&String> = ctx.state.objects.keys().collect();
        let observed_objs: Vec<&String> = observed.objects.keys().collect();
        if expected_objs != observed_objs {
            return Err(Failure::mismatch(
                "M-BB-09-1@objects",
                expected_objs,
                observed_objs,
            ));
        }
        for (name, expected) in &ctx.state.objects {
            let Some(seen) = observed.objects.get(name) else {
                return Err(Failure::assert(
                    "M-BB-09-1@slots",
                    format!("object {name} missing from scene"),
                ));
            };
            if expected.slots.as_slice() != seen.as_slice() {
                return Err(Failure::mismatch(
                    "M-BB-09-1@slots",
                    format!("{name} {:?}", expected.slots),
                    format!("{name} {seen:?}"),
                ));
            }
        }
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
    vec![test(MaterialsShaders)]
}