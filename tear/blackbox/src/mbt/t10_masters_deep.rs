//! M-BB-10D-1: Linked-master lifecycle model (master_a -> mid_b -> shot).
//!
//! Authors master_a.blend (a parameterized box) and mid_b.blend, which links an
//! override of master_a's Root and parents it under its local MidBox, then
//! drives a separate shot daemon that links mid_b's MidBox hierarchy as an
//! override so master_a arrives transitively (master_a -> mid_b -> shot) and
//! adds a local instance with its own override. Override move/rotate/scale/visibility, local instance
//! add/delete, master_a edits on disk, snapshot save/restore and shot
//! save/reopen are checked against independent world-matrix, evaluated mesh
//! bounds/volume and BLAKE3 oracles, while render must fail closed with
//! INVALID_STATE while master_a is missing or its receipt is stale and succeed
//! once fresh or restored.
//!
//! Planted bug: \`mbb10d-drop-override-or-stale\` skips applying a shot mutation
//! (override transform/visibility, instance edit) or skips copying the edited
//! master_a to disk while still advancing the model, so check() catches it.

use ba_tear_bb::{AppTest, Bins, Choice, Client, Ctx, Daemon, DaemonOpts, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const PROP: &str = "M-BB-10D-1";
const BUG: &str = "mbb10d-drop-override-or-stale";
const MIDBOX_WORLD_LOC: [f64; 3] = [0.0, -1.0, 0.4];

const MASTER_A_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let offx = baku.arg_f32("offx", 0.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.5))?
    let _ = s.box("Root", size, size, size)?.at(offx, 0.0, size * 0.5)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const MID_B_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 0.8)
    let master = baku.arg_str("master", "")
    let midbox = s.box("MidBox", size, size, size)?.at(0.0, -0.5, size * 0.5)?
    let parts = s.link_asset(master, "Root", true)?
    let _ = parts[0].parent(midbox)?
    s.sky(0.05, 0.05, 0.05)?
}
"#;

const SHOT_PREP_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let mid = baku.arg_str("mid", "")
    let root = baku.arg_str("root", "Root")
    let midbox = baku.arg_str("midbox", "MidBox")
    let _ = s.link_asset(mid, midbox, true)?
    let _ = s.object(midbox)?.at(0.0, -1.0, 0.4)?
    let _ = s.object(root)?.at(x, 0.0, 0.5)?
    s.sky(0.25, 0.25, 0.25)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const ROOT_TRANSFORM_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sc = baku.arg_f32("sc", 1.0)
    let hidden = baku.arg_bool("hidden", false)
    let root = baku.arg_str("root", "Root")
    let o = s.object(root)?.at(x, 0.0, 0.5)?.rot(0.0, 0.0, rz)?.scale(sc, sc, sc)?.set_hidden(hidden)?
}
"#;

const INSTANCE_ADD_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let midbox = baku.arg_str("midbox", "MidBox")
    let _ = s.object(midbox)?.instance("MidInst")?.at(x, -1.0, 0.4)?
}
"#;

const INSTANCE_DEL_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.object("MidInst")?.delete()?
}
"#;

fn hash_file(path: &Path) -> String {
    blake3::hash(&fs::read(path).unwrap_or_default())
        .to_hex()
        .to_string()
}

fn a_side(version: i32) -> f64 {
    if version == 0 { 1.0 } else { 1.6 }
}

fn json_vec3(value: &Value) -> [f64; 3] {
    let mut out = [f64::NAN; 3];
    if let Some(items) = value.as_array() {
        for (slot, item) in out.iter_mut().zip(items.iter()) {
            *slot = item.as_f64().unwrap_or(f64::NAN);
        }
    }
    out
}

fn vec3_near(got: [f64; 3], want: [f64; 3], tol: f64) -> bool {
    (0..3).all(|axis| (got[axis] - want[axis]).abs() <= tol)
}

fn master_base_loc(version: i32) -> [f64; 3] {
    if version == 0 {
        [0.0, 0.0, 0.5]
    } else {
        [0.25, 0.0, 0.8]
    }
}

fn loc_matches_master(loc_x: f64, loc_z: f64, version: i32) -> bool {
    let base = master_base_loc(version);
    (loc_x - base[0]).abs() <= 1e-9 && (loc_z - base[2]).abs() <= 1e-9
}

fn expected_world(loc: [f64; 3], rot_deg: i32, scale: i32) -> [[f64; 4]; 4] {
    let theta = f64::from(rot_deg).to_radians();
    let c = theta.cos();
    let s = theta.sin();
    let sc = f64::from(scale);
    [
        [c * sc, -s * sc, 0.0, loc[0]],
        [s * sc, c * sc, 0.0, loc[1]],
        [0.0, 0.0, sc, loc[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn root_args(name: &str, x: i32, rot_deg: i32, scale: i32, hidden: bool) -> Vec<String> {
    let rz = f64::from(rot_deg).to_radians();
    vec![
        format!("root={name}"),
        format!("x={x}"),
        format!("rz={rz:.9}"),
        format!("sc={scale}"),
        format!("hidden={hidden}"),
    ]
}

fn run_blood(
    client: &mut Client,
    cwd: &str,
    code: &str,
    args: &[String],
) -> Result<Value, Failure> {
    let result = client
        .call(
            "program.run",
            json!({
                "code": code,
                "cwd": cwd,
                "args": args,
                "include_qa": false,
            }),
        )?
        .expect_ok(&format!("{PROP}@program.run"))?;
    if result.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(Failure::assert(
            format!("{PROP}@program.run"),
            format!("program.run did not report ok: {result}"),
        ));
    }
    Ok(result)
}

fn check_mesh(
    client: &mut Client,
    name: &str,
    want_center: [f64; 3],
    want_half: [f64; 3],
    want_volume: f64,
    what: &str,
) -> Result<(), Failure> {
    let mesh = client
        .call("mesh.inspect", json!({"object": name}))?
        .expect_ok(&format!("{PROP}@{what}-mesh"))?;
    if mesh["watertight"].as_bool() != Some(true) {
        return Err(Failure::assert(
            format!("{PROP}@{what}-watertight"),
            format!("{name} mesh is not watertight: {mesh}"),
        ));
    }
    let volume = mesh["signed_volume"].as_f64().unwrap_or(f64::NAN);
    if !volume.is_finite()
        || (volume - want_volume).abs() > 0.01 * want_volume.abs().max(1.0)
    {
        return Err(Failure::assert(
            format!("{PROP}@{what}-volume"),
            format!("{name} signed_volume {volume} expected {want_volume}"),
        ));
    }
    let got_min = json_vec3(&mesh["bbox"]["min"]);
    let got_max = json_vec3(&mesh["bbox"]["max"]);
    let want_min = [
        want_center[0] - want_half[0],
        want_center[1] - want_half[1],
        want_center[2] - want_half[2],
    ];
    let want_max = [
        want_center[0] + want_half[0],
        want_center[1] + want_half[1],
        want_center[2] + want_half[2],
    ];
    if !vec3_near(got_min, want_min, 5e-3) || !vec3_near(got_max, want_max, 5e-3) {
        return Err(Failure::assert(
            format!("{PROP}@{what}-bounds"),
            format!(
                "{name} bbox min {got_min:?} max {got_max:?}, expected min {want_min:?} max {want_max:?}"
            ),
        ));
    }
    Ok(())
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
    vec![test(MastersDeepModel)]
}

struct MastersDeepModel;

struct App {
    // Daemon before the temp project so the daemon and its sandbox drop first.
    daemon: Daemon,
    project: tempfile::TempDir,
    master_a: PathBuf,
    mid_b: PathBuf,
    variant_a0: PathBuf,
    variant_a1: PathBuf,
    shot: PathBuf,
    aside_a: PathBuf,
    render_png: PathBuf,
    root_name: String,
    midbox_name: String,
}

#[derive(Clone, Debug, Serialize)]
struct SnapModel {
    x: i32,
    rot: i32,
    scale: i32,
    hidden: bool,
    has_instance: bool,
    inst_x: i32,
    loc_x: f64,
    loc_z: f64,
    loaded_version: i32,
    receipt_version: Option<i32>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct Model {
    master_version: i32,
    master_hash: String,
    mid_hash: String,
    master_present: bool,
    linked: bool,
    loaded_version: Option<i32>,
    receipt_version: Option<i32>,
    root_x: i32,
    root_loc_x: f64,
    root_loc_z: f64,
    root_rot: i32,
    root_scale: i32,
    root_hidden: bool,
    has_instance: bool,
    inst_x: i32,
    saved: bool,
    saved_x: i32,
    saved_loc_x: f64,
    saved_loc_z: f64,
    saved_loaded_version: i32,
    saved_rot: i32,
    saved_scale: i32,
    saved_hidden: bool,
    saved_has_instance: bool,
    saved_inst_x: i32,
    shot_hash: String,
    snapshot: Option<SnapModel>,
    last_render_ok: Option<bool>,
    last_render_code: Option<String>,
    last_render_stale: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    LinkShot,
    MoveOverride { x: i32 },
    RotateOverride { rot: i32 },
    ScaleOverride { scale: i32 },
    ToggleVisible,
    AddInstance { x: i32 },
    DeleteInstance,
    EditMaster { version: i32 },
    HideMaster,
    RestoreMaster,
    SaveShot,
    ReopenShot,
    SnapshotSave,
    SnapshotRestore,
    Render,
}

impl AppTest for MastersDeepModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t10_masters_deep".into(),
            description: Some(
                "Linked master lifecycle (master_a -> mid_b -> shot nested chain): override transforms/visibility, local instances, master edit staleness, save/reopen propagation, snapshot restore and fail-closed render (M-BB-10D-1)".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<App, Failure> {
        let project = tempfile::tempdir().map_err(|error| {
            Failure::assert(format!("{PROP}@open"), format!("create project tempdir: {error}"))
        })?;
        let base = project.path().to_path_buf();
        let master_a = base.join("master_a.blend");
        let mid_b = base.join("mid_b.blend");
        let variant_a0 = base.join("variant_a0.blend");
        let variant_a1 = base.join("variant_a1.blend");
        let shot = base.join("shot.blend");
        let aside_a = base.join("master_a.aside");
        let render_png = base.join("render.png");
        let cwd = base.to_string_lossy().into_owned();

        let mut author = Daemon::start_isolated(DaemonOpts::direct("bbt10d-auth"))?;
        {
            let mut client = author.client()?;
            let variants: [(&Path, [&str; 5]); 2] = [
                (
                    &variant_a0,
                    ["size=1.0", "offx=0.0", "r=0.8", "g=0.1", "b=0.1"],
                ),
                (
                    &variant_a1,
                    ["size=1.6", "offx=0.25", "r=0.1", "g=0.8", "b=0.1"],
                ),
            ];
            for (path, args) in variants {
                let _ = client.ok("session.reset", json!({}))?;
                let encoded: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
                let _ = run_blood(&mut client, &cwd, MASTER_A_BLOOD, &encoded)?;
                let _ = client.ok("session.save", json!({"path": path, "copy": false}))?;
            }
            fs::copy(&variant_a0, &master_a).map_err(|error| {
                Failure::assert(
                    format!("{PROP}@open"),
                    format!("copy initial master_a: {error}"),
                )
            })?;
            let _ = client.ok("session.reset", json!({}))?;
            let mid_args = vec![
                "size=0.8".to_owned(),
                format!("master={}", master_a.to_string_lossy()),
            ];
            let _ = run_blood(&mut client, &cwd, MID_B_BLOOD, &mid_args)?;
            let _ = client.ok("session.save", json!({"path": &mid_b, "copy": false}))?;
        }
        author.finish()?;

        let daemon = Daemon::start_isolated(DaemonOpts::direct("bbt10d-shot"))?;
        ctx.state.master_version = 0;
        ctx.state.master_hash = hash_file(&master_a);
        ctx.state.mid_hash = hash_file(&mid_b);
        ctx.state.master_present = true;
        Ok(App {
            daemon,
            project,
            master_a,
            mid_b,
            variant_a0,
            variant_a1,
            shot,
            aside_a,
            render_png,
            root_name: "Root".to_owned(),
            midbox_name: "MidBox".to_owned(),
        })
    }

    #[allow(clippy::vec_init_then_push)]
    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        if !state.linked {
            return vec![Choice::exact(Op::LinkShot).weight(1)];
        }
        let mut out = Vec::new();
        out.push(
            Choice::generated(
                "MoveOverride",
                g::object([
                    ("op", g::constant("MoveOverride")),
                    ("x", g::int(-2, 2)),
                ]),
            )
            .weight(12),
        );
        out.push(
            Choice::generated(
                "RotateOverride",
                g::object([
                    ("op", g::constant("RotateOverride")),
                    ("rot", g::int(-90, 90)),
                ]),
            )
            .weight(6),
        );
        out.push(
            Choice::generated(
                "ScaleOverride",
                g::object([
                    ("op", g::constant("ScaleOverride")),
                    ("scale", g::int(1, 2)),
                ]),
            )
            .weight(5),
        );
        out.push(Choice::exact(Op::ToggleVisible).weight(4));
        out.push(Choice::exact(Op::Render).weight(5));
        if state.master_present {
            out.push(
                Choice::generated(
                    "EditMaster",
                    g::object([
                        ("op", g::constant("EditMaster")),
                        ("version", g::int(0, 1)),
                    ]),
                )
                .weight(7),
            );
            out.push(Choice::exact(Op::HideMaster).weight(2));
            out.push(Choice::exact(Op::SaveShot).weight(4));
            if state.saved {
                // Keep save/reopen well represented in short runs so the
                // nested master_a -> mid_b -> shot link round-trip is exercised reliably.
                out.push(Choice::exact(Op::ReopenShot).weight(10));
            }
        } else {
            out.push(Choice::exact(Op::RestoreMaster).weight(4));
        }
        if !state.has_instance {
            out.push(
                Choice::generated(
                    "AddInstance",
                    g::object([
                        ("op", g::constant("AddInstance")),
                        ("x", g::int(-2, 2)),
                    ]),
                )
                .weight(3),
            );
        } else {
            out.push(Choice::exact(Op::DeleteInstance).weight(2));
        }
        if state.snapshot.is_none() {
            out.push(Choice::exact(Op::SnapshotSave).weight(4));
        } else {
            out.push(Choice::exact(Op::SnapshotRestore).weight(8));
        }
        out
    }

    fn act(
        &self,
        app: &mut App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        ctx.state.last_render_ok = None;
        ctx.state.last_render_code = None;
        ctx.state.last_render_stale = false;
        let cwd = app.project.path().to_string_lossy().into_owned();
        let mut client = app.daemon.client()?;
        let bug = ctx.bug(BUG);
        match action {
            Op::LinkShot => {
                let _ = client.ok("session.reset", json!({}))?;
                // Link mid_b's MidBox hierarchy as an override; master_a's Root arrives as a
                // nested transitive override (master_a -> mid_b -> shot).
                let root_name = "Root".to_owned();
                let midbox_name = "MidBox".to_owned();
                app.root_name = root_name.clone();
                app.midbox_name = midbox_name.clone();
                let args = vec![
                    format!("root={root_name}"),
                    format!("midbox={midbox_name}"),
                    format!("mid={}", app.mid_b.to_string_lossy()),
                    "x=0".to_owned(),
                ];
                let _ = run_blood(&mut client, &cwd, SHOT_PREP_BLOOD, &args)?;
                ctx.state.linked = true;
                ctx.state.loaded_version = Some(ctx.state.master_version);
                ctx.state.receipt_version = Some(ctx.state.master_version);
                ctx.state.root_x = 0;
                ctx.state.root_loc_x = 0.0;
                ctx.state.root_loc_z = 0.5;
                ctx.state.root_rot = 0;
                ctx.state.root_scale = 1;
                ctx.state.root_hidden = false;
                ctx.state.has_instance = false;
                ctx.state.inst_x = 0;
                ctx.state.snapshot = None;
                Ok(json!({"linked": true}))
            }
            Op::MoveOverride { x } => {
                let nx = if x == ctx.state.root_x {
                    ctx.state.root_x + 1
                } else {
                    x
                };
                let args = root_args(
                    &app.root_name,
                    nx,
                    ctx.state.root_rot,
                    ctx.state.root_scale,
                    ctx.state.root_hidden,
                );
                if !bug {
                    let _ = run_blood(&mut client, &cwd, ROOT_TRANSFORM_BLOOD, &args)?;
                }
                ctx.state.root_x = nx;
                ctx.state.root_loc_x = f64::from(nx);
                ctx.state.root_loc_z = 0.5;
                Ok(json!({"x": nx}))
            }
            Op::RotateOverride { rot } => {
                let nr = if rot == ctx.state.root_rot {
                    rot + 15
                } else {
                    rot
                };
                let args = root_args(
                    &app.root_name,
                    ctx.state.root_x,
                    nr,
                    ctx.state.root_scale,
                    ctx.state.root_hidden,
                );
                if !bug {
                    let _ = run_blood(&mut client, &cwd, ROOT_TRANSFORM_BLOOD, &args)?;
                }
                ctx.state.root_rot = nr;
                ctx.state.root_loc_x = f64::from(ctx.state.root_x);
                ctx.state.root_loc_z = 0.5;
                Ok(json!({"rot": nr}))
            }
            Op::ScaleOverride { scale } => {
                let ns = if scale == ctx.state.root_scale {
                    if scale == 1 { 2 } else { 1 }
                } else {
                    scale
                };
                let args = root_args(
                    &app.root_name,
                    ctx.state.root_x,
                    ctx.state.root_rot,
                    ns,
                    ctx.state.root_hidden,
                );
                if !bug {
                    let _ = run_blood(&mut client, &cwd, ROOT_TRANSFORM_BLOOD, &args)?;
                }
                ctx.state.root_scale = ns;
                ctx.state.root_loc_x = f64::from(ctx.state.root_x);
                ctx.state.root_loc_z = 0.5;
                Ok(json!({"scale": ns}))
            }
            Op::ToggleVisible => {
                let hidden = !ctx.state.root_hidden;
                let args = root_args(
                    &app.root_name,
                    ctx.state.root_x,
                    ctx.state.root_rot,
                    ctx.state.root_scale,
                    hidden,
                );
                if !bug {
                    let _ = run_blood(&mut client, &cwd, ROOT_TRANSFORM_BLOOD, &args)?;
                }
                ctx.state.root_hidden = hidden;
                ctx.state.root_loc_x = f64::from(ctx.state.root_x);
                ctx.state.root_loc_z = 0.5;
                Ok(json!({"hidden": hidden}))
            }
            Op::AddInstance { x } => {
                let args = vec![format!("x={x}"), format!("midbox={}", app.midbox_name)];
                if !bug {
                    let _ = run_blood(&mut client, &cwd, INSTANCE_ADD_BLOOD, &args)?;
                }
                ctx.state.has_instance = true;
                ctx.state.inst_x = x;
                Ok(json!({"instance": true}))
            }
            Op::DeleteInstance => {
                if !bug {
                    let _ = run_blood(&mut client, &cwd, INSTANCE_DEL_BLOOD, &[])?;
                }
                ctx.state.has_instance = false;
                Ok(json!({"instance": false}))
            }
            Op::EditMaster { version } => {
                let target = if version == ctx.state.master_version {
                    1 - ctx.state.master_version
                } else {
                    version
                };
                let target = if target == 0 { 0 } else { 1 };
                let source = if target == 0 {
                    &app.variant_a0
                } else {
                    &app.variant_a1
                };
                if !bug {
                    fs::copy(source, &app.master_a).map_err(|error| {
                        Failure::assert(
                            format!("{PROP}@edit-master"),
                            format!("copy master_a variant: {error}"),
                        )
                    })?;
                }
                ctx.state.master_version = target;
                ctx.state.master_hash = hash_file(source);
                Ok(json!({"master_version": target}))
            }
            Op::HideMaster => {
                fs::rename(&app.master_a, &app.aside_a).map_err(|error| {
                    Failure::assert(
                        format!("{PROP}@hide-master"),
                        format!("move master_a aside: {error}"),
                    )
                })?;
                ctx.state.master_present = false;
                Ok(json!({"present": false}))
            }
            Op::RestoreMaster => {
                fs::rename(&app.aside_a, &app.master_a).map_err(|error| {
                    Failure::assert(
                        format!("{PROP}@restore-master"),
                        format!("restore master_a: {error}"),
                    )
                })?;
                ctx.state.master_present = true;
                Ok(json!({"present": true}))
            }
            Op::SaveShot => {
                let _ = client.ok("session.save", json!({"path": app.shot, "copy": false}))?;
                ctx.state.saved = true;
                ctx.state.saved_x = ctx.state.root_x;
                ctx.state.saved_loc_x = ctx.state.root_loc_x;
                ctx.state.saved_loc_z = ctx.state.root_loc_z;
                ctx.state.saved_loaded_version = ctx.state.loaded_version.unwrap_or(0);
                ctx.state.saved_rot = ctx.state.root_rot;
                ctx.state.saved_scale = ctx.state.root_scale;
                ctx.state.saved_hidden = ctx.state.root_hidden;
                ctx.state.saved_has_instance = ctx.state.has_instance;
                ctx.state.saved_inst_x = ctx.state.inst_x;
                ctx.state.shot_hash = hash_file(&app.shot);
                Ok(json!({"saved": true}))
            }
            Op::ReopenShot => {
                let _ = client.ok("session.reset", json!({}))?;
                let _ = client.ok("session.open", json!({"path": app.shot}))?;
                let saved_version = ctx.state.saved_loaded_version;
                let mut loc_x = ctx.state.saved_loc_x;
                let mut loc_z = ctx.state.saved_loc_z;
                if loc_matches_master(loc_x, loc_z, saved_version) {
                    let base = master_base_loc(ctx.state.master_version);
                    loc_x = base[0];
                    loc_z = base[2];
                }
                ctx.state.root_x = ctx.state.saved_x;
                ctx.state.root_loc_x = loc_x;
                ctx.state.root_loc_z = loc_z;
                ctx.state.root_rot = ctx.state.saved_rot;
                ctx.state.root_scale = ctx.state.saved_scale;
                ctx.state.root_hidden = ctx.state.saved_hidden;
                ctx.state.has_instance = ctx.state.saved_has_instance;
                ctx.state.inst_x = ctx.state.saved_inst_x;
                ctx.state.loaded_version = Some(ctx.state.master_version);
                ctx.state.receipt_version = Some(ctx.state.master_version);
                ctx.state.snapshot = None;
                Ok(json!({"reopened": true}))
            }
            Op::SnapshotSave => {
                let snap = SnapModel {
                    x: ctx.state.root_x,
                    rot: ctx.state.root_rot,
                    scale: ctx.state.root_scale,
                    hidden: ctx.state.root_hidden,
                    has_instance: ctx.state.has_instance,
                    inst_x: ctx.state.inst_x,
                    loc_x: ctx.state.root_loc_x,
                    loc_z: ctx.state.root_loc_z,
                    loaded_version: ctx.state.loaded_version.unwrap_or(0),
                    receipt_version: ctx.state.receipt_version,
                };
                let _ = client.ok(
                    "snapshot.save",
                    json!({"name": "s1", "note": "mbb10d"}),
                )?;
                ctx.state.snapshot = Some(snap);
                Ok(json!({"snapshot": "s1"}))
            }
            Op::SnapshotRestore => {
                let snap = ctx.state.snapshot.clone().ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@snapshot"),
                        "snapshot restore without a saved snapshot",
                    )
                })?;
                let _ = client.ok("snapshot.restore", json!({"name": "s1"}))?;
                ctx.state.root_x = snap.x;
                ctx.state.root_loc_x = snap.loc_x;
                ctx.state.root_loc_z = snap.loc_z;
                ctx.state.root_rot = snap.rot;
                ctx.state.root_scale = snap.scale;
                ctx.state.root_hidden = snap.hidden;
                ctx.state.has_instance = snap.has_instance;
                ctx.state.inst_x = snap.inst_x;
                ctx.state.loaded_version = Some(snap.loaded_version);
                ctx.state.receipt_version = snap.receipt_version;
                Ok(json!({"restored": "s1"}))
            }
            Op::Render => {
                let stale = !ctx.state.master_present
                    || ctx.state.loaded_version != Some(ctx.state.master_version)
                    || ctx.state.receipt_version != Some(ctx.state.master_version);
                if stale && bug && ctx.state.master_present {
                    // Planted bug: re-bless a stale master by reopening before rendering.
                    let blessed = app.project.path().join("blessed.blend");
                    let _ = client.ok("session.save", json!({"path": &blessed, "copy": false}))?;
                    let _ = client.ok("session.reset", json!({}))?;
                    let _ = client.ok("session.open", json!({"path": &blessed}))?;
                }
                let _ = fs::remove_file(&app.render_png);
                let reply = client.call(
                    "render.frame",
                    json!({
                        "path": app.render_png,
                        "preset": "scene",
                        "engine": "CYCLES",
                        "device": "CPU",
                        "samples": 1,
                        "denoise": false,
                        "file_format": "PNG",
                        "width": 16,
                        "height": 16,
                        "frame": 0,
                        "film_transparent": true,
                        "attach": "none",
                    }),
                )?;
                ctx.state.last_render_stale = stale;
                if reply.is_ok() {
                    ctx.state.last_render_ok = Some(true);
                    ctx.state.last_render_code = Some("OK".into());
                    Ok(json!({"ok": true}))
                } else {
                    let code = reply
                        .code()
                        .map_or_else(|| "UNKNOWN".to_owned(), |code| code.as_str().to_owned());
                    ctx.state.last_render_ok = Some(false);
                    ctx.state.last_render_code = Some(code.clone());
                    Ok(json!({"ok": false, "code": code}))
                }
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let master_exists = app.master_a.exists();
        if master_exists != state.master_present {
            return Err(Failure::assert(
                format!("{PROP}@master-presence"),
                format!(
                    "master_a presence {master_exists} expected {}",
                    state.master_present
                ),
            ));
        }
        if state.master_present {
            let current = hash_file(&app.master_a);
            if current != state.master_hash {
                return Err(Failure::assert(
                    format!("{PROP}@master-hash"),
                    format!(
                        "master_a BLAKE3 {} expected {} (shot ops must never mutate the master)",
                        current, state.master_hash
                    ),
                ));
            }
        } else if !app.aside_a.exists() {
            return Err(Failure::assert(
                format!("{PROP}@master-aside"),
                "hidden master_a aside file is missing",
            ));
        }
        let mid_current = hash_file(&app.mid_b);
        if mid_current != state.mid_hash {
            return Err(Failure::assert(
                format!("{PROP}@mid-hash"),
                format!(
                    "mid_b BLAKE3 {mid_current} expected {} (shot ops must never mutate the intermediate master)",
                    state.mid_hash
                ),
            ));
        }
        if state.saved {
            let current = hash_file(&app.shot);
            if current != state.shot_hash {
                return Err(Failure::assert(
                    format!("{PROP}@shot-file"),
                    format!("shot file BLAKE3 {} expected {}", current, state.shot_hash),
                ));
            }
        }
        if let Some(observed_ok) = state.last_render_ok {
            let expected_ok = !state.last_render_stale;
            if observed_ok != expected_ok {
                return Err(Failure::assert(
                    format!("{PROP}@render-receipt"),
                    format!(
                        "render ok={observed_ok} code={:?} expected ok={expected_ok} (stale={})",
                        state.last_render_code, state.last_render_stale
                    ),
                ));
            }
            if !expected_ok && state.last_render_code.as_deref() != Some("INVALID_STATE") {
                return Err(Failure::assert(
                    format!("{PROP}@render-code"),
                    format!(
                        "stale/missing render code {:?} expected INVALID_STATE",
                        state.last_render_code
                    ),
                ));
            }
            if expected_ok {
                let written = app
                    .render_png
                    .metadata()
                    .map(|meta| meta.len() > 0)
                    .unwrap_or(false);
                if !written {
                    return Err(Failure::assert(
                        format!("{PROP}@render-output"),
                        "fresh render succeeded without writing a non-empty PNG",
                    ));
                }
            } else if app.render_png.exists() {
                return Err(Failure::assert(
                    format!("{PROP}@render-output"),
                    "failed closed render wrote an output PNG",
                ));
            }
        }
        if state.linked {
            let root_name = app.root_name.clone();
            let midbox_name = app.midbox_name.clone();
            let mut client = app.daemon.client()?;
            let loaded_version = state.loaded_version.unwrap_or(0);
            let root = client
                .call("scene.object_inspect", json!({"name": &root_name}))?
                .expect_ok(&format!("{PROP}@root-inspect"))?;
            let loc = json_vec3(&root["transform"]["location"]);
            let want_loc = [state.root_loc_x, 0.0, state.root_loc_z];
            if !vec3_near(loc, want_loc, 1e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@override-location"),
                    format!("Root location {loc:?} expected {want_loc:?}"),
                ));
            }
            let rot = json_vec3(&root["transform"]["rotation_euler"]);
            let want_rz = f64::from(state.root_rot).to_radians();
            if rot[0].abs() > 1e-3
                || rot[1].abs() > 1e-3
                || (rot[2] - want_rz).abs() > 1e-3
            {
                return Err(Failure::assert(
                    format!("{PROP}@override-rotation"),
                    format!("Root rotation {rot:?} expected z {want_rz}"),
                ));
            }
            let sc = json_vec3(&root["transform"]["scale"]);
            let want_sc = [
                f64::from(state.root_scale),
                f64::from(state.root_scale),
                f64::from(state.root_scale),
            ];
            if !vec3_near(sc, want_sc, 1e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@override-scale"),
                    format!("Root scale {sc:?} expected {want_sc:?}"),
                ));
            }
            let hide_render = root["hide_render"].as_bool().unwrap_or(false);
            let hide_viewport = root["hide_viewport"].as_bool().unwrap_or(false);
            if hide_render != state.root_hidden || hide_viewport != state.root_hidden {
                return Err(Failure::assert(
                    format!("{PROP}@override-visibility"),
                    format!(
                        "Root hide_render={hide_render} hide_viewport={hide_viewport} expected {}",
                        state.root_hidden
                    ),
                ));
            }
            if root["parent"].as_str() != Some(midbox_name.as_str()) {
                return Err(Failure::assert(
                    format!("{PROP}@root-parent"),
                    format!(
                        "Root parent {:?} expected {:?} (nested master_a -> mid_b -> shot)",
                        root["parent"], midbox_name
                    ),
                ));
            }
            let root_materials: Vec<&str> = root["materials"]
                .as_array()
                .map(|rows| rows.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if root_materials != ["MasterMat"] {
                return Err(Failure::assert(
                    format!("{PROP}@root-material"),
                    format!("Root materials {root_materials:?} expected [MasterMat]"),
                ));
            }
            let want_world_loc = [
                MIDBOX_WORLD_LOC[0] + want_loc[0],
                MIDBOX_WORLD_LOC[1] + want_loc[1],
                MIDBOX_WORLD_LOC[2] + want_loc[2],
            ];
            let want_world = expected_world(want_world_loc, state.root_rot, state.root_scale);
            let rows = root["world_matrix"].as_array().ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@override-matrix"),
                    "scene.object_inspect omitted world_matrix",
                )
            })?;
            if rows.len() != 4 {
                return Err(Failure::assert(
                    format!("{PROP}@override-matrix"),
                    format!("world_matrix has {} rows", rows.len()),
                ));
            }
            for (row_idx, row) in rows.iter().enumerate() {
                let cols = row.as_array().ok_or_else(|| {
                    Failure::assert(
                        format!("{PROP}@override-matrix"),
                        "world_matrix row is not an array",
                    )
                })?;
                if cols.len() != 4 {
                    return Err(Failure::assert(
                        format!("{PROP}@override-matrix"),
                        format!("world_matrix row {row_idx} has {} columns", cols.len()),
                    ));
                }
                for (col_idx, cell) in cols.iter().enumerate() {
                    let got = cell.as_f64().unwrap_or(f64::NAN);
                    let want = want_world[row_idx][col_idx];
                    if !got.is_finite() || (got - want).abs() > 2e-3 {
                        return Err(Failure::assert(
                            format!("{PROP}@override-matrix"),
                            format!(
                                "Root world_matrix[{row_idx}][{col_idx}] {got} expected {want}"
                            ),
                        ));
                    }
                }
            }
            let theta = f64::from(state.root_rot).to_radians();
            let side = a_side(loaded_version) * f64::from(state.root_scale);
            let hx = 0.5 * side * (theta.cos().abs() + theta.sin().abs());
            let half = [hx, hx, 0.5 * side];
            let center = want_world_loc;
            check_mesh(
                &mut client,
                &root_name,
                center,
                half,
                a_side(loaded_version).powi(3) * f64::from(state.root_scale).powi(3),
                "root",
            )?;

            let midbox = client
                .call("scene.object_inspect", json!({"name": &midbox_name}))?
                .expect_ok(&format!("{PROP}@midbox-inspect"))?;
            if midbox["parent"].as_str().is_some() {
                return Err(Failure::assert(
                    format!("{PROP}@midbox-parent"),
                    format!(
                        "MidBox must stay a root object, got parent {:?}",
                        midbox["parent"]
                    ),
                ));
            }
            let mid_loc = json_vec3(&midbox["transform"]["location"]);
            if !vec3_near(mid_loc, MIDBOX_WORLD_LOC, 1e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@midbox-transform"),
                    format!("MidBox location {mid_loc:?} expected {MIDBOX_WORLD_LOC:?}"),
                ));
            }
            let mid_rot = json_vec3(&midbox["transform"]["rotation_euler"]);
            if !vec3_near(mid_rot, [0.0, 0.0, 0.0], 1e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@midbox-transform"),
                    format!("MidBox rotation {mid_rot:?} expected [0,0,0]"),
                ));
            }
            let mid_scale = json_vec3(&midbox["transform"]["scale"]);
            if !vec3_near(mid_scale, [1.0, 1.0, 1.0], 1e-3) {
                return Err(Failure::assert(
                    format!("{PROP}@midbox-transform"),
                    format!("MidBox scale {mid_scale:?} expected [1,1,1]"),
                ));
            }
            check_mesh(
                &mut client,
                &midbox_name,
                MIDBOX_WORLD_LOC,
                [0.4, 0.4, 0.4],
                0.8_f64.powi(3),
                "midbox",
            )?;

            let inst_reply = client.call("scene.object_inspect", json!({"name": "MidInst"}))?;
            if state.has_instance {
                let inst = inst_reply.expect_ok(&format!("{PROP}@instance-inspect"))?;
                let inst_loc = json_vec3(&inst["transform"]["location"]);
                let want_inst = [f64::from(state.inst_x), -1.0, 0.4];
                if !vec3_near(inst_loc, want_inst, 1e-3) {
                    return Err(Failure::assert(
                        format!("{PROP}@instance-transform"),
                        format!("MidInst location {inst_loc:?} expected {want_inst:?}"),
                    ));
                }
                check_mesh(
                    &mut client,
                    "MidInst",
                    want_inst,
                    [0.4, 0.4, 0.4],
                    0.8_f64.powi(3),
                    "instance",
                )?;
            } else if inst_reply.is_ok() {
                return Err(Failure::assert(
                    format!("{PROP}@instance-deleted"),
                    "MidInst still exists after DeleteInstance",
                ));
            }

            let scene = client
                .call("scene.inspect", json!({}))?
                .expect_ok(&format!("{PROP}@scene-inspect"))?;
            let libraries: Vec<String> = scene["libraries"]
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let exact = libraries.len() == 2
                && libraries
                    .iter()
                    .any(|p| Path::new(p).ends_with("master_a.blend"))
                && libraries
                    .iter()
                    .any(|p| Path::new(p).ends_with("mid_b.blend"));
            if !exact {
                return Err(Failure::assert(
                    format!("{PROP}@libraries"),
                    format!(
                        "nested linked libraries must be exactly master_a.blend + mid_b.blend: {libraries:?}"
                    ),
                ));
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<Self::State>) -> Result<(), Failure> {
        self.check(app, ctx)
    }
}
