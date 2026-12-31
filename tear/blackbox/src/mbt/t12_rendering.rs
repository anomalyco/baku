//! T12 model-based test — M-BB-12-1 RenderPipelineModel.
//!
//! Drives a warm `ba-daemon` through worker-free Workbench preview renders (Blood
//! `s.render` with `Film.engine = "WORKBENCH"`), scene edits, invalid render
//! requests, override restoration and warm/cold parity against a saved .blend.
//! Planted bug `render-dims` mutates the width argument sent to the render
//! script; `check()` detects it by decoding the written PNG with the independent
//! image oracle instead of trusting a render result JSON.

use ba_tear_bb::oracles::{image_diff, read_image};
use ba_tear_bb::{
    AppTest, Choice, Ctx, Daemon, DaemonOpts, ErrorCode, Sandbox, gpu_enabled, test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "render-dims";

const INIT_SCENE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.frame_range(1, 4)?
    s.fps(24)?
    s.sky(0.15, 0.18, 0.22)?
    s.render_engine("CYCLES")?
    let m = s.material("Clay", baku.pbr(0.7, 0.65, 0.6, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    let _ = s.box("SideBox", 0.5, 0.5, 0.5)?.at(1.3, 0.3, 0.3)?.mat(m)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(35.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.5) })?
    s.frame(1u32)?
}
"#;

const MOVE_SCENE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let b = s.object("Box")?
    let _ = b.at(x, 0.0, 0.5)?
}
"#;

const RENDER_SCENE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w = baku.arg_u32("w", 64u32)
    let h = baku.arg_u32("h", 48u32)
    let out = baku.arg_str("out", "out.png")
    s.render(baku.Film { width: w, height: h, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, out, 1u32)?
}
"#;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(RenderPipelineModel)]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Move { x_tenths: i64 },
    Render { width: u32, height: u32 },
    Cold,
    Bad { kind: u32 },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct SceneExpect {
    scene_name: String,
    frame_current: i64,
    resolution: Vec<i64>,
    samples: i64,
    engine: String,
    camera: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ModelState {
    x_tenths: i64,
    version: u64,
    seq: u64,
    last_render_version: u64,
    last_path: String,
    last_req_w: u32,
    last_req_h: u32,
    last_w: u32,
    last_h: u32,
    cold_path: String,
    cold_ready: bool,
    bad_rejections: u64,
    inspect: SceneExpect,
}

struct MbtApp {
    // Daemons must drop before the sandbox that owns their runtime dir.
    cold: Daemon,
    warm: Daemon,
    sb: Sandbox,
}

struct RenderPipelineModel;

fn capture_expect(inspect: &Value) -> SceneExpect {
    SceneExpect {
        scene_name: inspect["scene_name"].as_str().unwrap_or_default().to_owned(),
        frame_current: inspect["frame_current"].as_i64().unwrap_or_default(),
        resolution: inspect["resolution"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_i64).collect())
            .unwrap_or_default(),
        samples: inspect["samples"].as_i64().unwrap_or_default(),
        engine: inspect["engine"].as_str().unwrap_or_default().to_owned(),
        camera: inspect["camera"].as_str().map(str::to_owned),
    }
}

fn check_scene(app: &MbtApp, want: &SceneExpect) -> Result<(), Failure> {
    let mut client = app.warm.client()?;
    let inspect = client.ok("scene.inspect", json!({}))?;
    let observed = capture_expect(&inspect);
    if observed.scene_name != want.scene_name {
        return Err(Failure::mismatch(
            "M-BB-12-1@scene-name",
            want.scene_name.clone(),
            observed.scene_name,
        ));
    }
    if observed.frame_current != want.frame_current {
        return Err(Failure::mismatch(
            "M-BB-12-1@frame",
            want.frame_current,
            observed.frame_current,
        ));
    }
    if observed.resolution != want.resolution {
        return Err(Failure::mismatch(
            "M-BB-12-1@resolution",
            want.resolution.clone(),
            observed.resolution,
        ));
    }
    if observed.samples != want.samples {
        return Err(Failure::mismatch(
            "M-BB-12-1@samples",
            want.samples,
            observed.samples,
        ));
    }
    if observed.engine != want.engine {
        return Err(Failure::mismatch(
            "M-BB-12-1@engine",
            want.engine.clone(),
            observed.engine,
        ));
    }
    if observed.camera != want.camera {
        return Err(Failure::mismatch(
            "M-BB-12-1@camera",
            want.camera.clone(),
            observed.camera,
        ));
    }
    Ok(())
}

fn render_preview(
    app: &MbtApp,
    session: &str,
    width: u32,
    height: u32,
    out: &str,
    prop: &str,
) -> Result<(), Failure> {
    let w = width.to_string();
    let h = height.to_string();
    let res = app
        .sb
        .run_blood_args(
            session,
            RENDER_SCENE,
            &["--no-qa"],
            &[("w", w.as_str()), ("h", h.as_str()), ("out", out)],
        )
        .map_err(|e| Failure::assert(prop.to_owned(), format!("run preview: {e:#}")))?;
    res.expect_ok(prop)?;
    Ok(())
}

impl AppTest for RenderPipelineModel {
    type App = MbtApp;
    type Action = Op;
    type Reply = Value;
    type State = ModelState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t12_rendering".into(),
            description: Some(
                "M-BB-12-1: workbench render pipeline state machine (moves, size overrides, invalid renders leave no trace, warm/cold saved-.blend parity)"
                    .into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("bb-t12-mbt")
            .map_err(|e| Failure::assert("M-BB-12-1@open", format!("sandbox: {e:#}")))?;
        let warm = Daemon::start_in(&sb, DaemonOpts::supervised("warm"))
            .map_err(|f| Failure::assert("M-BB-12-1@open", format!("warm daemon: {f:?}")))?;
        let cold = Daemon::start_in(&sb, DaemonOpts::supervised("cold"))
            .map_err(|f| Failure::assert("M-BB-12-1@open", format!("cold daemon: {f:?}")))?;
        let out = sb
            .run_blood("warm", INIT_SCENE, &["--reset", "--no-qa"])
            .map_err(|e| Failure::assert("M-BB-12-1@init", format!("run blood: {e:#}")))?;
        out.expect_ok("M-BB-12-1@init")?;
        let mut client = warm.client()?;
        let inspect = client.ok("scene.inspect", json!({}))?;
        let expected = capture_expect(&inspect);
        if expected.scene_name.is_empty() || expected.resolution.len() != 3 {
            return Err(Failure::assert(
                "M-BB-12-1@init",
                format!("scene.inspect incomplete: {inspect}"),
            ));
        }
        ctx.state = ModelState {
            inspect: expected,
            ..ModelState::default()
        };
        Ok(MbtApp { cold, warm, sb })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut out = vec![
            Choice::generated(
                "Move",
                g::object([
                    ("op", g::constant("Move")),
                    ("x_tenths", g::int(-6, 6)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "Render",
                g::object([
                    ("op", g::constant("Render")),
                    ("width", g::int(24, 64)),
                    ("height", g::int(24, 48)),
                ]),
            )
            .weight(8),
            Choice::generated(
                "Bad",
                g::object([("op", g::constant("Bad")), ("kind", g::int(0, 2))]),
            )
            .weight(2),
        ];
        if ctx.state.seq > 0 && ctx.state.last_render_version == ctx.state.version {
            out.push(Choice::exact(Op::Cold).weight(3));
        }
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            Op::Move { x_tenths } => {
                let arg = format!("{:.1}", x_tenths as f32 / 10.0);
                let out = app
                    .sb
                    .run_blood_args("warm", MOVE_SCENE, &["--no-qa"], &[("x", &arg)])
                    .map_err(|e| Failure::assert("M-BB-12-1@move", format!("run move: {e:#}")))?;
                out.expect_ok("M-BB-12-1@move")?;
                ctx.state.x_tenths = x_tenths;
                ctx.state.version += 1;
                ctx.state.cold_ready = false;
                Ok(json!({"op": "Move"}))
            }
            Op::Render { width, height } => {
                // Planted bug: send a different width to the render script while
                // the model keeps the requested width; check() decodes the PNG
                // and catches the mismatch with M-BB-12-1@render-dims.
                let send_w = if ctx.bug(BUG) {
                    width.saturating_sub(4).max(4)
                } else {
                    width
                };
                ctx.state.seq += 1;
                let path = app.sb.path(format!("mbt/render_{}.png", ctx.state.seq));
                let path_s = path.to_string_lossy().into_owned();
                render_preview(app, "warm", send_w, height, &path_s, "M-BB-12-1@render")?;
                ctx.state.last_path = path_s;
                ctx.state.last_req_w = width;
                ctx.state.last_req_h = height;
                ctx.state.last_w = width;
                ctx.state.last_h = height;
                ctx.state.last_render_version = ctx.state.version;
                ctx.state.cold_ready = false;
                Ok(json!({"op": "Render"}))
            }
            Op::Cold => {
                if ctx.state.seq == 0
                    || ctx.state.last_render_version != ctx.state.version
                    || ctx.state.last_path.is_empty()
                {
                    return Err(Failure::assert(
                        "M-BB-12-1@cold",
                        "Cold requires a render of the current scene version",
                    ));
                }
                let blend = app.sb.path("mbt/cold.blend");
                let blend_s = blend.to_string_lossy().into_owned();
                let cold_path = app.sb.path(format!("mbt/cold_{}.png", ctx.state.seq));
                let cold_s = cold_path.to_string_lossy().into_owned();
                let mut wc = app.warm.client()?;
                wc.ok("session.save", json!({"path": blend_s, "copy": true}))?;
                let mut cc = app.cold.client()?;
                cc.ok("session.open", json!({"path": blend_s}))?;
                render_preview(
                    app,
                    "cold",
                    ctx.state.last_req_w,
                    ctx.state.last_req_h,
                    &cold_s,
                    "M-BB-12-1@cold-render",
                )?;
                ctx.state.cold_path = cold_s;
                ctx.state.cold_ready = true;
                Ok(json!({"op": "Cold"}))
            }
            Op::Bad { kind } => {
                let bad_path = app.sb.path(format!("mbt/bad_{}_{}.png", ctx.state.seq, kind));
                let bad_s = bad_path.to_string_lossy().into_owned();
                let params = match kind {
                    0 => json!({"preset": "not-a-preset", "path": bad_s}),
                    1 => json!({"preset": "scene", "engine": "CYCLES", "device": "CPU", "width": 0, "height": 24, "path": bad_s}),
                    _ => json!({
                        "preset": "scene",
                        "engine": "CYCLES",
                        "device": "CPU",
                        "file_format": "PNG",
                        "passes": ["beauty"],
                        "width": 32,
                        "height": 24,
                        "samples": 1,
                        "path": bad_s,
                    }),
                };
                let mut client = app.warm.client()?;
                let reply = client.call("render.frame", params)?;
                reply.expect_err("M-BB-12-1@bad-rejected", ErrorCode::ValidationError)?;
                if bad_path.exists() {
                    return Err(Failure::assert(
                        "M-BB-12-1@bad-file",
                        "a rejected render left an output file behind",
                    ));
                }
                ctx.state.bad_rejections += 1;
                Ok(json!({"op": "Bad"}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        check_scene(app, &ctx.state.inspect)?;
        if ctx.state.seq == 0 || ctx.state.last_path.is_empty() {
            return Ok(());
        }
        let path = Path::new(&ctx.state.last_path);
        let img = read_image(path).map_err(|e| {
            Failure::assert(
                "M-BB-12-1@render-file",
                format!("decode {}: {e:#}", path.display()),
            )
        })?;
        if img.width != ctx.state.last_w || img.height != ctx.state.last_h {
            return Err(Failure::mismatch(
                "M-BB-12-1@render-dims",
                json!([ctx.state.last_w, ctx.state.last_h]),
                json!([img.width, img.height]),
            ));
        }
        if img.mean_luma <= 0.5 || img.luma_stddev <= 0.01 {
            return Err(Failure::assert(
                "M-BB-12-1@render-blank",
                format!(
                    "render {} is blank: mean_luma={} stddev={}",
                    path.display(),
                    img.mean_luma,
                    img.luma_stddev
                ),
            ));
        }
        if ctx.state.cold_ready && ctx.state.last_render_version == ctx.state.version {
            let cold_path = Path::new(&ctx.state.cold_path);
            let cold = read_image(cold_path).map_err(|e| {
                Failure::assert(
                    "M-BB-12-1@cold-file",
                    format!("decode {}: {e:#}", cold_path.display()),
                )
            })?;
            if cold.width != img.width || cold.height != img.height {
                return Err(Failure::mismatch(
                    "M-BB-12-1@cold-dims",
                    json!([img.width, img.height]),
                    json!([cold.width, cold.height]),
                ));
            }
            let diff = image_diff(&img, &cold)
                .map_err(|e| Failure::assert("M-BB-12-1@cold-diff", format!("{e:#}")))?;
            if diff.mae > 1.0 || diff.max_err > 4 {
                return Err(Failure::assert(
                    "M-BB-12-1@warm-cold-parity",
                    format!(
                        "warm and cold renders of the saved scene differ: mae={} max_err={} changed_frac={}",
                        diff.mae, diff.max_err, diff.changed_frac
                    ),
                ));
            }
        }
        Ok(())
    }

    fn observe(&self, app: &Self::App) -> Value {
        json!({"sandbox": app.sb.id})
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.warm, &mut app.cold]
    }
}
