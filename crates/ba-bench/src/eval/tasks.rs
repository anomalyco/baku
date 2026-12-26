//! The 6 on-demand, real-agent Baku end-to-end eval tasks.
//!
//! Each task defines:
//! - a clean blind-agent prompt referencing ONLY `ba guide`, `SKILL.md`, and the task goal,
//! - an optional deterministic fixture generator,
//! - a reference `oracle-smoke` solution executed against real `ba` / `ba-daemon`,
//! - strict native-Rust hard oracles,
//! - an explicit visual-rubric checklist for multimodal judge review.

use super::bku1;
use super::oracle;
use super::scorecard::{OracleCheck, VisualRubricItem};
use ba_ui_rpc::binary::Response;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub summary: &'static str,
}

pub const ALL_TASKS: &[TaskSpec] = &[
    TaskSpec {
        id: "lookdev-matgraph",
        title: "Procedural Blood Lookdev & MatGraph",
        summary: "MatGraph with ShaderNodeValue/ShaderNodeRGB, noise, bump, lighting, and AgX -> PNG",
    },
    TaskSpec {
        id: "asset-edit-roundtrip",
        title: "Asset .blend Open, Edit, Save & GLB Round-Trip",
        summary: "Open fixture .blend, inspect bounds, transform/relight, save .blend, export .glb, render PNG",
    },
    TaskSpec {
        id: "hdr-exr-animation",
        title: "Multi-Frame HDR EXR Animation & Native MP4",
        summary: "Warm-session s.render_exr (beauty, ZIP16, noisy+denoised) + ba edit conform MP4 + worker_pid reuse",
    },
    TaskSpec {
        id: "physics-sim-render",
        title: "Physics Simulation & Multi-Frame Render",
        summary: "Rigid-body (or fluid/snow) simulation rendered across 3 frames with verified motion",
    },
    TaskSpec {
        id: "warm-session-recovery",
        title: "Warm Session Persistence & Error Rollback",
        summary: "Multi-turn --session lookdev, deliberate failing turn rollback, recovery, clean shutdown",
    },
    TaskSpec {
        id: "bku1-program-run",
        title: "Pure-Binary BKU1 ProgramRun & SessionInfo RPC",
        summary: "Zero-JSON BKU1 0x0f/0x8f SessionInfo + 0x1b/0x9b ProgramRun over live ba-daemon socket",
    },
];

pub fn find_task(id: &str) -> Option<&'static TaskSpec> {
    ALL_TASKS.iter().find(|t| t.id == id)
}

pub struct TaskContext {
    pub task_dir: PathBuf,
    pub work_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub ba_bin: PathBuf,
    pub daemon_bin: PathBuf,
    pub device: String,
}

impl TaskContext {
    pub fn run_ba(&self, args: &[&str], log: &mut String) -> Result<(i32, String), String> {
        let _ = writeln!(log, "$ ba {}", args.join(" "));
        let out = Command::new(&self.ba_bin)
            .args(args)
            .current_dir(&self.work_dir)
            .env("BAKU_RUNTIME_DIR", &self.runtime_dir)
            .env("BAKU_DAEMON_BIN", &self.daemon_bin)
            .env("BA_OFFLINE", "1")
            .output()
            .map_err(|e| format!("spawn {} {:?}: {e}", self.ba_bin.display(), args))?;
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        if !stdout.is_empty() {
            log.push_str(&stdout);
            if !stdout.ends_with('\n') {
                log.push('\n');
            }
        }
        if !stderr.is_empty() {
            let _ = writeln!(log, "[stderr]\n{}", stderr.trim_end());
        }
        let _ = writeln!(log, "[exit_code={code}]");
        Ok((code, stdout))
    }

    pub fn run_ba_ok(&self, args: &[&str], log: &mut String) -> Result<String, String> {
        let (code, stdout) = self.run_ba(args, log)?;
        if code != 0 {
            return Err(format!("`ba {}` exited with code {code}", args.join(" ")));
        }
        Ok(stdout)
    }
}

pub const ASSET_FIXTURE_BLOOD: &str = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.05, 0.06)?
    let floor_mat = s.material("FloorMat", baku.pbr(0.18, 0.18, 0.19, 0.0, 0.8))?
    let prop_mat = s.material("PropMat", baku.pbr(0.32, 0.32, 0.34, 0.0, 0.65))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let _ = s.box("Prop", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(prop_mat)?
    let _ = s.light(baku.area(45.0, 1.2).at(2.0, -2.5, 2.5).look_at(0.0, 0.0, 0.5))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "FixtureCam",
        camera: baku.camera(42.0).at(0.0, -4.6, 1.8).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;

/// Deterministic, offline pure-Rust `.blend` fixture bytes (used by unit tests
/// without spawning `ba`).
#[cfg(test)]
pub fn deterministic_factory_blend() -> Result<Vec<u8>, String> {
    ba_core::dom::ResetSpec {
        width: 256,
        height: 192,
        samples: 8,
        fps: 24,
        factory: true,
    }
    .encode()
    .map_err(|e| format!("encode deterministic .blend: {e}"))
}

/// Build the clean blind-agent prompt for `task_id`.
/// References ONLY `ba guide`, `SKILL.md`, and the task goal/deliverables.
pub fn prompt(task_id: &str, device: &str) -> String {
    let preamble = format!(
        "You are working inside an isolated Baku workspace. Read `./SKILL.md` and run \
         `ba guide` (or `ba guide <section>`) to discover exact CLI flags and Blood SDK \
         APIs. Do not use Python, JavaScript, JSON outputs, or external media tools \
         (`ffmpeg`/`ffprobe`). Use Cycles device `{device}` when rendering, and shut down \
         any named `ba-daemon` sessions you start before finishing so zero daemons or \
         sockets remain in `$BAKU_RUNTIME_DIR`.\n\n"
    );
    let body = match task_id {
        "lookdev-matgraph" => "\
## Task: `lookdev-matgraph`
Author a procedural Blood scene in `scene.blood` and render it to `render.png` (at least 256x192).

Requirements:
1. Configure `AgX` color management (e.g. `s.color_config` with `view_transform: \"AgX\"`).
2. Build a `MatGraph` shader on a hero object that uses both a `ShaderNodeValue` (`\"value\"`) \
   node and a `ShaderNodeRGB` (`\"color\"`) node, plus procedural noise and bump feeding the \
   Principled BSDF.
3. Add a ground surface, at least two contrasting lights (hidden from camera if in frame), \
   and a framed camera shot so the render has rich luminance and color variation.
4. Run `scene.blood` with `ba run` to produce `render.png` in the current directory.
5. Leave no running `ba-daemon` sessions behind.

Deliverables: `scene.blood`, `render.png`.",

        "asset-edit-roundtrip" => "\
## Task: `asset-edit-roundtrip`
The workspace contains a generated `fixture.blend` (with objects `Floor` and `Prop`) and \
its reference render `baseline.png` (256x192).

Requirements:
1. Open/import `fixture.blend` in Baku and inspect `Prop`'s bounds inside `edit.blood` \
   (using the Blood `bounds` API).
2. Transform `Prop` (translate/rotate/scale noticeably) and relight/reshade the scene so \
   the new render clearly differs from `baseline.png`.
3. Save the modified scene to `edited.blend` (keeping `Prop` in the scene).
4. Export the modified scene to binary glTF 2.0 at `edited.glb`.
5. Render `edited.png` at `256x192` (matching `baseline.png` dimensions).
6. Shut down any named `ba-daemon` session you opened.

Deliverables: `edit.blood`, `edited.blend`, `edited.glb`, `edited.png`.",

        "hdr-exr-animation" => "\
## Task: `hdr-exr-animation`
Create a 3-frame animated HDR Blood shot rendered through a single warm `--session` and \
assembled into an MP4 with native `ba edit`.

Requirements:
1. Author `shot.blood` (plus optional helper `.blood` files) with a bright HDR emissive \
   subject (linear radiance > 1.0) that visibly moves across frames 0, 1, and 2.
2. Call `s.render_exr` with `passes: \"beauty\"` and `transparent_film: false` to write \
   both noisy (`denoise: false`) and denoised (`denoise: true`) ZIP16 scanline EXRs:
   - `exr/frame_0000_noisy.exr`, `exr/frame_0000_denoised.exr`
   - `exr/frame_0001_noisy.exr`, `exr/frame_0001_denoised.exr`
   - `exr/frame_0002_noisy.exr`, `exr/frame_0002_denoised.exr`
3. Execute at least two consecutive `ba run ... --session <name>` invocations so the \
   persistent warm Cycles worker is reused, and save their stdout to `run_0.log` and \
   `run_1.log` (and `run_2.log` if a third call is made) so `worker_pid` reuse is recorded.
4. Assemble the 3-frame animation into `shot.mp4` using native `ba edit conform` (you may \
   render companion `frames/frame_0000.png`..`frame_0002.png` for `ba edit conform`). \
   Never invoke `ffmpeg` or `ffprobe`.
5. Shut down the warm session cleanly when finished.

Deliverables: `shot.blood`, the 6 EXRs under `exr/`, `run_0.log`, `run_1.log`, `shot.mp4`.",

        "physics-sim-render" => "\
## Task: `physics-sim-render`
Build a physics simulation in `sim.blood` (rigid-body, fluid, or snow — see `ba guide scene`, \
`ba guide fluid`, `ba guide snow`) and render three frames showing clear physical motion.

Requirements:
1. Author `sim.blood` using Baku's native physics simulation (for example `s.rigid` with \
   dynamic falling bodies above a static floor, or `s.snow` / `s.liquid`).
2. Render three matching-resolution, well-lit, non-blank PNGs (at least 192x144):
   - `frame_00.png` (frame 0)
   - `frame_06.png` (frame 6)
   - `frame_12.png` (frame 12)
3. Ensure clear frame-to-frame physical motion between 0 -> 6 and 6 -> 12.
4. Leave no running `ba-daemon` sessions behind.

Deliverables: `sim.blood`, `frame_00.png`, `frame_06.png`, `frame_12.png`.",

        "warm-session-recovery" => "\
## Task: `warm-session-recovery`
Demonstrate multi-turn warm `--session` lookdev, atomic rollback on a deliberate error, \
recovery, and clean daemon shutdown.

Requirements:
1. `turn1_build.blood`: build a lit scene containing an object named `Anchor`, a floor, \
   and a camera. Run it on a named warm session (e.g. `--session warm`) and render \
   `turn1.png` (192x144 or larger).
2. `turn2_fail.blood`: add an object named `PoisonObj` to the scene, then deliberately \
   fail with a `baku.BaError` so Baku's atomic transaction rolls `PoisonObj` back. Run it \
   on the same warm session; record its non-zero exit code (integer only) in `turn2_exit.txt` \
   and its output in `turn2.log`.
3. `turn3_recover.blood`: on the same warm session, keep `Anchor`, add a visibly distinct \
   object named `Recovered`, refine lighting, render `turn3.png` (same dimensions as \
   `turn1.png`), and save the scene to `final.blend`.
4. Shut down the warm session cleanly (`ba --session <name> session.shutdown`) so zero \
   `ba-daemon` processes or sockets remain.

Deliverables: `turn1_build.blood`, `turn2_fail.blood`, `turn3_recover.blood`, \
`turn2_exit.txt`, `turn2.log`, `turn1.png`, `turn3.png`, `final.blend`.",

        "bku1-program-run" => "\
## Task: `bku1-program-run`
Author a Blood scene mutation in `mutate.blood` and execute it over a live `ba-daemon` \
Unix socket using the pure-binary `BKU1` (`baku.bin-rpc/1`) protocol (zero JSON on the wire).

Wire contract:
- Request: 4-byte ASCII `BKU1` preface + 12-byte little-endian envelope \
  `[op: u8, flags: u8, 0, 0, id: u32_le, body_len: u32_le]` + body. With `flags = 1`, \
  body begins with the session token (`len: u32_le` + UTF-8 bytes) from the session record \
  in `$BAKU_RUNTIME_DIR`.
- Response: 12-byte little-endian envelope `[op: u8, 0, 0, 0, id: u32_le, body_len: u32_le]` \
  + body (skip heartbeat `op = 0x81`).
- `0x0f` -> `0x8f` `SessionInfo`: `session: str`, `want_digest: bool`, `camera: Option<str>`.
- `0x1b` -> `0x9b` `ProgramRun`: `session: str`, `mode: u8` (`0` = path, `1` = inline code), \
  `program: str`, `cwd: str`, `inputs: Vec<str>`, `args: Vec<(str, str)>`, `denoise: bool`, \
  `include_qa: bool`.

Requirements:
1. Write `mutate.blood` that creates a visible object named `BkuHero`, a floor, lighting, \
   and a camera, and renders `bku1.png` (at least 160x120) inside the working directory.
2. Start a live `ba-daemon` session in `$BAKU_RUNTIME_DIR`.
3. Over its socket, send `0x0f` `SessionInfo` (before), `0x1b` `ProgramRun` (`mode = 0`, \
   running `mutate.blood`), and `0x0f` `SessionInfo` (after). Save the exact raw binary \
   frames to:
   - `bku1_info_before.bin` (raw `0x8f` response envelope + body)
   - `bku1_run_req.bin` (raw `BKU1` + `0x1b` request envelope + body)
   - `bku1_run_resp.bin` (raw `0x9b` response envelope + body)
   - `bku1_info_after.bin` (raw `0x8f` response envelope + body)
4. Shut down the `ba-daemon` session cleanly.

Deliverables: `mutate.blood`, `bku1.png`, `bku1_info_before.bin`, `bku1_run_req.bin`, \
`bku1_run_resp.bin`, `bku1_info_after.bin`.",

        _ => "Unknown task.",
    };
    format!("{preamble}{body}\n")
}

/// Generate deterministic task fixtures before running the agent or oracle-smoke.
pub fn setup_fixture(task_id: &str, ctx: &TaskContext) -> Result<(), String> {
    if task_id != "asset-edit-roundtrip" {
        return Ok(());
    }
    let gen_script = ctx.task_dir.join("make_fixture.blood");
    fs::write(&gen_script, ASSET_FIXTURE_BLOOD)
        .map_err(|e| format!("write {}: {e}", gen_script.display()))?;
    let fixture_blend = ctx.work_dir.join("fixture.blend");
    let baseline_png = ctx.task_dir.join("baseline.png");
    let mut log = String::new();
    let gen_s = gen_script.to_string_lossy().into_owned();
    let blend_s = fixture_blend.to_string_lossy().into_owned();
    let png_s = baseline_png.to_string_lossy().into_owned();
    ctx.run_ba_ok(
        &[
            "run",
            &gen_s,
            "--save",
            &blend_s,
            "--render",
            &png_s,
            "--size",
            "256x192",
            "--spp",
            "8",
            "--device",
            &ctx.device,
            "--no-qa",
        ],
        &mut log,
    )
    .map_err(|e| format!("generate asset-edit-roundtrip fixture: {e}\n{log}"))?;
    fs::copy(&baseline_png, ctx.work_dir.join("baseline.png"))
        .map_err(|e| format!("copy baseline.png: {e}"))?;
    Ok(())
}

/// Execute the reference Blood/BKU1 solution for `task_id` (`--mode oracle-smoke`).
pub fn run_oracle_smoke(task_id: &str, ctx: &TaskContext) -> (i32, String) {
    let mut log = String::new();
    let res = match task_id {
        "lookdev-matgraph" => smoke_lookdev_matgraph(ctx, &mut log),
        "asset-edit-roundtrip" => smoke_asset_edit_roundtrip(ctx, &mut log),
        "hdr-exr-animation" => smoke_hdr_exr_animation(ctx, &mut log),
        "physics-sim-render" => smoke_physics_sim_render(ctx, &mut log),
        "warm-session-recovery" => smoke_warm_session_recovery(ctx, &mut log),
        "bku1-program-run" => smoke_bku1_program_run(ctx, &mut log),
        other => Err(format!("unknown task {other:?}")),
    };
    match res {
        Ok(()) => (0, log),
        Err(e) => {
            let _ = writeln!(log, "[oracle-smoke error] {e}");
            (1, log)
        }
    }
}

fn write_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(path, content).map_err(|e| format!("write {}: {e}", path.display()))
}

fn smoke_lookdev_matgraph(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let script = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.color_config(baku.ColorConfig {
        view_transform: "AgX",
        look: "AgX - Punchy",
        exposure: 0.25,
        gamma: 1.0,
    })?
    s.sky(0.06, 0.09, 0.16)?

    let g = s.graph("HeroMat")?
    let rough_val = g.node("value")?.float("value", 0.26)?
    let base_rgb = g.node("color")?.vec("color", [0.85, 0.22, 0.10])?
    let noise = g.noise(5.5, 6.0, 0.65)?
    let mixed = g.mix_color("MIX", 0.5)?
        .input("color1", base_rgb, "color")?
        .vec("color2", [0.10, 0.48, 0.82])?
        .input("fac", noise, "fac")?
    let bump = g.bump(0.45, 0.03)?.input("height", noise, "fac")?
    let _ = g.bsdf()
        .float("metallic", 0.35)?
        .input("base_color", mixed, "result")?
        .input("roughness", rough_val, "value")?
        .input("normal", bump, "normal")?

    let floor_mat = s.material("Floor", baku.pbr(0.14, 0.16, 0.20, 0.05, 0.65))?
    let accent_mat = s.material("Accent", baku.pbr(0.82, 0.62, 0.20, 0.85, 0.22))?
    let _ = s.plane("Ground", 16.0, 16.0)?.mat(floor_mat)?
    let _ = s.sphere("Hero", 0.9, 32u32)?.at(-0.25, 0.0, 0.9)?.mat(g.mat)?
    let _ = s.cylinder("AccentCol", 0.32, 1.1, 24u32)?.at(1.15, 0.35, 0.55)?.mat(accent_mat)?

    let _ = s.light(baku.area(220.0, 1.6).at(-2.2, -2.4, 3.0).look_at(0.0, 0.0, 0.8).color(1.0, 0.92, 0.82))?.hide_from_camera()?
    let _ = s.light(baku.area(180.0, 1.4).at(2.4, 1.6, 2.6).look_at(0.0, 0.0, 0.8).color(0.55, 0.78, 1.0))?.hide_from_camera()?

    s.shot(baku.Shot {
        frame: 0u32,
        name: "HeroCam",
        camera: baku.camera(45.0).at(0.2, -4.2, 1.75).look_at(0.1, 0.0, 0.75),
    })?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("scene.blood"), script)?;
    ctx.run_ba_ok(
        &[
            "run",
            "scene.blood",
            "--render",
            "render.png",
            "--size",
            "256x192",
            "--spp",
            "12",
            "--device",
            &ctx.device,
            "--no-qa",
        ],
        log,
    )?;
    Ok(())
}

fn smoke_asset_edit_roundtrip(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let script = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let prop = s.object("Prop")?
    let b = prop.bounds()?
    let h = b.max[2] - b.min[2]
    if h <= 0.0 {
        fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
    }
    let copper = s.material("CopperHero", baku.pbr(0.88, 0.34, 0.14, 0.82, 0.24))?
    let _ = prop.at(0.65, -0.2, h * 0.75)?.rot(0.25, -0.35, 0.7)?.scale(1.35, 0.9, 1.45)?.mat(copper)?
    s.sky(0.12, 0.18, 0.30)?
    let _ = s.light(baku.area(260.0, 1.8).at(-2.2, -2.0, 3.0).look_at(0.5, 0.0, 0.8).color(1.0, 0.85, 0.65))?.hide_from_camera()?
    let _ = s.light(baku.area(190.0, 1.4).at(2.5, 1.8, 2.4).look_at(0.5, 0.0, 0.8).color(0.45, 0.75, 1.0))?.hide_from_camera()?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("edit.blood"), script)?;
    let fixture_abs = ctx.work_dir.join("fixture.blend");
    let fixture_s = fixture_abs.to_string_lossy().into_owned();
    let sess = "eval-rt";
    ctx.run_ba_ok(&["--session", sess, "session.open", "--path", &fixture_s], log)?;
    let run_res = ctx.run_ba_ok(
        &[
            "run",
            "edit.blood",
            "--session",
            sess,
            "--save",
            "edited.blend",
            "--out",
            "edited.glb",
            "--render",
            "edited.png",
            "--size",
            "256x192",
            "--spp",
            "8",
            "--device",
            &ctx.device,
            "--no-qa",
        ],
        log,
    );
    let stop_res = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    run_res?;
    stop_res?;
    Ok(())
}

fn smoke_hdr_exr_animation(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    fs::create_dir_all(ctx.work_dir.join("exr"))
        .and_then(|_| fs::create_dir_all(ctx.work_dir.join("frames")))
        .map_err(|e| format!("mkdir exr/frames: {e}"))?;

    let shot_blood = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let f = baku.Film {{ width: 160u32, height: 120u32, samples: 6u32, device: "{dev}" }}
    s.sky(0.03, 0.05, 0.09)?
    let floor_mat = s.material("Floor", baku.pbr(0.18, 0.20, 0.24, 0.1, 0.55))?
    let emit_mat = s.material("HdrBeacon", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.4).emit(1.0, 0.35, 0.08, 6.5))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let _ = s.box("Beacon", 0.9, 0.9, 0.9)?.at(-1.4, 0.0, 0.65)?.mat(emit_mat)?
    let _ = s.light(baku.area(120.0, 1.4).at(0.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(38.0).at(0.0, -5.2, 1.8).look_at(0.0, 0.0, 0.6),
    }})?
    s.render_exr(f, 0u32, baku.ExrOptions {{ passes: "beauty", denoise: false, transparent_film: false }}, "exr/frame_0000_noisy.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions {{ passes: "beauty", denoise: true, transparent_film: false }}, "exr/frame_0000_denoised.exr")?
    s.render(f, "frames/frame_0000.png", 0u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );

    let step_blood = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let frame = baku.arg_u32("frame", 1u32)
    let x = baku.arg_f32("x", 0.0)
    let noisy = baku.arg_str("noisy", "exr/frame_0001_noisy.exr")
    let denoised = baku.arg_str("denoised", "exr/frame_0001_denoised.exr")
    let png = baku.arg_str("png", "frames/frame_0001.png")
    let f = baku.Film {{ width: 160u32, height: 120u32, samples: 6u32, device: "{dev}" }}
    let beacon = s.object("Beacon")?
    let _ = beacon.at(x, 0.0, 0.65 + 0.25 * frame.to_f32())?.rot(0.0, 0.0, 0.5 * frame.to_f32())?
    s.render_exr(f, frame, baku.ExrOptions {{ passes: "beauty", denoise: false, transparent_film: false }}, noisy)?
    s.render_exr(f, frame, baku.ExrOptions {{ passes: "beauty", denoise: true, transparent_film: false }}, denoised)?
    s.render(f, png, frame)?
}}
"#,
        dev = ctx.device
    );

    write_file(&ctx.work_dir.join("shot.blood"), &shot_blood)?;
    write_file(&ctx.work_dir.join("shot_step.blood"), &step_blood)?;

    let sess = "eval-hdr";
    let r0 = ctx.run_ba_ok(&["run", "shot.blood", "--session", sess, "--no-qa"], log);
    let r1 = match &r0 {
        Ok(out0) => {
            write_file(&ctx.work_dir.join("run_0.log"), out0)?;
            ctx.run_ba_ok(
                &[
                    "run",
                    "shot_step.blood",
                    "--session",
                    sess,
                    "--no-qa",
                    "--",
                    "frame=1",
                    "x=0.0",
                    "noisy=exr/frame_0001_noisy.exr",
                    "denoised=exr/frame_0001_denoised.exr",
                    "png=frames/frame_0001.png",
                ],
                log,
            )
        }
        Err(e) => Err(e.clone()),
    };
    let r2 = match &r1 {
        Ok(out1) => {
            write_file(&ctx.work_dir.join("run_1.log"), out1)?;
            ctx.run_ba_ok(
                &[
                    "run",
                    "shot_step.blood",
                    "--session",
                    sess,
                    "--no-qa",
                    "--",
                    "frame=2",
                    "x=1.4",
                    "noisy=exr/frame_0002_noisy.exr",
                    "denoised=exr/frame_0002_denoised.exr",
                    "png=frames/frame_0002.png",
                ],
                log,
            )
        }
        Err(e) => Err(e.clone()),
    };
    if let Ok(out2) = &r2 {
        write_file(&ctx.work_dir.join("run_2.log"), out2)?;
    }
    let stop_res = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    r0?;
    r1?;
    r2?;
    stop_res?;

    ctx.run_ba_ok(
        &[
            "edit",
            "conform",
            "--project",
            ".",
            "--images",
            "frames/*.png",
            "--fps",
            "24",
            "--size",
            "160x120",
            "--out",
            "shot.mp4",
        ],
        log,
    )?;
    Ok(())
}

fn smoke_physics_sim_render(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let script = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.sky(0.08, 0.11, 0.17)?
    let floor_mat = s.material("Floor", baku.pbr(0.22, 0.24, 0.28, 0.0, 0.7))?
    let red_mat = s.material("CrateRed", baku.pbr(0.85, 0.18, 0.12, 0.1, 0.4))?
    let blue_mat = s.material("CrateBlue", baku.pbr(0.14, 0.48, 0.88, 0.1, 0.35))?

    let floor = s.box("Floor", 10.0, 10.0, 0.4)?.at(0.0, 0.0, -0.2)?.mat(floor_mat)?
    let crate_a = s.box("CrateA", 1.1, 1.1, 1.1)?.at(-0.65, 0.0, 3.0)?.rot(0.35, -0.25, 0.4)?.mat(red_mat)?
    let crate_b = s.box("CrateB", 1.0, 1.0, 1.0)?.at(0.75, 0.1, 3.6)?.rot(-0.3, 0.4, -0.2)?.mat(blue_mat)?

    let bodies: [baku.Body; 3] = [
        floor.body(0u32, [5.0, 5.0, 0.2], 0.0),
        crate_a.body(0u32, [0.55, 0.55, 0.55], 1.5),
        crate_b.body(0u32, [0.5, 0.5, 0.5], 1.2),
    ]
    s.rigid(baku.Rigid {{ frames: 16u32, fps: 24.0 }}, bodies)?

    let _ = s.light(baku.area(260.0, 2.0).at(-2.5, -3.5, 4.5).look_at(0.0, 0.0, 1.5))?.hide_from_camera()?
    let _ = s.light(baku.area(140.0, 1.6).at(3.0, -1.5, 3.5).look_at(0.0, 0.0, 1.5).color(0.7, 0.85, 1.0))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "SimCam",
        camera: baku.camera(36.0).at(0.0, -7.2, 2.4).look_at(0.0, 0.0, 1.6),
    }})?

    let f = baku.Film {{ width: 256u32, height: 192u32, samples: 8u32, device: "{dev}" }}
    s.render(f, "frame_00.png", 0u32)?
    s.render(f, "frame_06.png", 6u32)?
    s.render(f, "frame_12.png", 12u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("sim.blood"), &script)?;
    ctx.run_ba_ok(&["run", "sim.blood", "--no-qa"], log)?;
    Ok(())
}

fn smoke_warm_session_recovery(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let t1 = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.06, 0.08, 0.12)?
    let floor_mat = s.material("Floor", baku.pbr(0.20, 0.22, 0.25, 0.0, 0.7))?
    let anchor_mat = s.material("AnchorMat", baku.pbr(0.20, 0.55, 0.85, 0.2, 0.4))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let _ = s.box("Anchor", 1.1, 1.1, 1.1)?.at(-0.9, 0.0, 0.55)?.mat(anchor_mat)?
    let _ = s.light(baku.area(160.0, 1.5).at(-2.0, -2.8, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "WarmCam",
        camera: baku.camera(40.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;
    let t2 = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bad_mat = s.material("PoisonMat", baku.pbr(1.0, 0.0, 1.0, 0.0, 0.5))?
    let _ = s.box("PoisonObj", 2.0, 2.0, 2.0)?.at(0.0, 0.0, 1.0)?.mat(bad_mat)?
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
}
"#;
    let t3 = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("Anchor")?
    let rec_mat = s.material("RecoveredMat", baku.pbr(0.92, 0.42, 0.10, 0.3, 0.3))?
    let _ = s.sphere("Recovered", 0.72, 24u32)?.at(1.0, 0.0, 0.72)?.mat(rec_mat)?
    let _ = s.light(baku.area(240.0, 1.6).at(2.2, -2.0, 3.2).look_at(0.4, 0.0, 0.7).color(1.0, 0.88, 0.72))?.hide_from_camera()?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("turn1_build.blood"), t1)?;
    write_file(&ctx.work_dir.join("turn2_fail.blood"), t2)?;
    write_file(&ctx.work_dir.join("turn3_recover.blood"), t3)?;

    let sess = "eval-warm";
    let r1 = ctx.run_ba_ok(
        &[
            "run",
            "turn1_build.blood",
            "--session",
            sess,
            "--render",
            "turn1.png",
            "--size",
            "192x144",
            "--spp",
            "8",
            "--device",
            &ctx.device,
            "--no-qa",
        ],
        log,
    );
    let r2 = if r1.is_ok() {
        let (code, stdout) = ctx.run_ba(
            &["run", "turn2_fail.blood", "--session", sess, "--no-qa"],
            log,
        )?;
        write_file(&ctx.work_dir.join("turn2_exit.txt"), &format!("{code}\n"))?;
        write_file(&ctx.work_dir.join("turn2.log"), &stdout)?;
        if code == 0 {
            Err("turn2_fail.blood unexpectedly succeeded (exit 0)".to_string())
        } else {
            Ok(())
        }
    } else {
        Ok(())
    };
    let r3 = if r1.is_ok() && r2.is_ok() {
        ctx.run_ba_ok(
            &[
                "run",
                "turn3_recover.blood",
                "--session",
                sess,
                "--render",
                "turn3.png",
                "--save",
                "final.blend",
                "--size",
                "192x144",
                "--spp",
                "8",
                "--device",
                &ctx.device,
                "--no-qa",
            ],
            log,
        )
        .map(|_| ())
    } else {
        Ok(())
    };
    let stop_res = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    r1?;
    r2?;
    r3?;
    stop_res?;
    Ok(())
}

fn smoke_bku1_program_run(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let mutate = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let _tag = baku.arg_str("tag", "default")
    s.sky(0.05, 0.08, 0.14)?
    let floor_mat = s.material("BkuFloorMat", baku.pbr(0.18, 0.20, 0.24, 0.0, 0.7))?
    let hero_mat = s.material("BkuHeroMat", baku.pbr(0.15, 0.80, 0.45, 0.2, 0.3).emit(0.15, 0.85, 0.42, 2.5))?
    let _ = s.plane("BkuFloor", 10.0, 10.0)?.mat(floor_mat)?
    let _ = s.box("BkuHero", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.rot(0.0, 0.0, 0.5)?.mat(hero_mat)?
    let _ = s.light(baku.area(160.0, 1.4).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "BkuCam",
        camera: baku.camera(40.0).at(0.0, -4.6, 1.8).look_at(0.0, 0.0, 0.6),
    }})?
    let f = baku.Film {{ width: 160u32, height: 120u32, samples: 6u32, device: "{dev}" }}
    s.render(f, "bku1.png", 0u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    let script_path = ctx.work_dir.join("mutate.blood");
    write_file(&script_path, &mutate)?;

    let sess = "bku1-eval";
    let _ = writeln!(log, "[bku1] starting live ba-daemon session {sess}");
    let daemon = bku1::LiveDaemon::start(&ctx.runtime_dir, &ctx.daemon_bin, sess)?;

    let before = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        1,
        &bku1::session_info_call(sess, true),
    )?;
    let _ = writeln!(
        log,
        "[bku1] 0x0f -> 0x{:02x} ({} bytes)",
        before.resp_bytes[0],
        before.resp_bytes.len()
    );

    let run = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        2,
        &bku1::program_run_path_call(sess, &script_path, &ctx.work_dir, &[("tag", "bku1")]),
    )?;
    let _ = writeln!(
        log,
        "[bku1] 0x1b ({} bytes) -> 0x{:02x} ({} bytes): {:?}",
        run.req_bytes.len(),
        run.resp_bytes[0],
        run.resp_bytes.len(),
        run.response
    );

    let after = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        3,
        &bku1::session_info_call(sess, true),
    )?;
    let _ = writeln!(
        log,
        "[bku1] 0x0f -> 0x{:02x} ({} bytes)",
        after.resp_bytes[0],
        after.resp_bytes.len()
    );

    fs::write(ctx.work_dir.join("bku1_info_before.bin"), &before.resp_bytes)
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_run_req.bin"), &run.req_bytes))
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_run_resp.bin"), &run.resp_bytes))
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_info_after.bin"), &after.resp_bytes))
        .map_err(|e| format!("write captured BKU1 frames: {e}"))?;

    daemon.stop()?;
    let _ = writeln!(log, "[bku1] stopped {sess}");
    Ok(())
}

/// Run the strict native-Rust hard oracles for `task_id` (excluding the
/// workspace-wide daemon leak check, which the runner appends).
pub fn evaluate(task_id: &str, ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    match task_id {
        "lookdev-matgraph" => eval_lookdev_matgraph(ctx),
        "asset-edit-roundtrip" => eval_asset_edit_roundtrip(ctx),
        "hdr-exr-animation" => eval_hdr_exr_animation(ctx, transcript),
        "physics-sim-render" => eval_physics_sim_render(ctx),
        "warm-session-recovery" => eval_warm_session_recovery(ctx),
        "bku1-program-run" => eval_bku1_program_run(ctx),
        other => vec![OracleCheck::fail("known_task", format!("unknown task {other:?}"))],
    }
}

fn eval_lookdev_matgraph(ctx: &TaskContext) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("scene.blood");
    let png = ctx.work_dir.join("render.png");
    let mut checks = Vec::new();

    let mut blood_chk =
        oracle::check_blood_file("blood_file_valid", &blood, &["graph", "AgX", "noise", "bump"]);
    if blood_chk.passed
        && let Ok(text) = fs::read_to_string(&blood)
    {
        let has_val = text.contains("\"value\"") || text.contains("ShaderNodeValue");
        let has_rgb = text.contains("\"color\"") || text.contains("ShaderNodeRGB");
        if !has_val || !has_rgb {
            blood_chk = OracleCheck::fail(
                "blood_file_valid",
                format!("missing ShaderNodeValue ({has_val}) or ShaderNodeRGB ({has_rgb})"),
            );
        }
    }
    checks.push(blood_chk);
    checks.push(oracle::check_png_non_blank(
        "png_valid_non_blank",
        &png,
        128,
        0.03,
        0.05,
    ));
    match oracle::inspect_png(&png) {
        Ok(s) => {
            if s.color_stddev >= 0.02 {
                checks.push(OracleCheck::pass(
                    "png_color_variance",
                    format!("color_std={:.4} (>= 0.0200)", s.color_stddev),
                ));
            } else {
                checks.push(OracleCheck::fail(
                    "png_color_variance",
                    format!(
                        "color_std={:.4} (< 0.0200, image looks monochrome/flat)",
                        s.color_stddev
                    ),
                ));
            }
        }
        Err(e) => checks.push(OracleCheck::fail("png_color_variance", e)),
    }
    checks
}

fn eval_asset_edit_roundtrip(ctx: &TaskContext) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("edit.blood");
    let blend = ctx.work_dir.join("edited.blend");
    let glb = ctx.work_dir.join("edited.glb");
    let png = ctx.work_dir.join("edited.png");
    let baseline = ctx.task_dir.join("baseline.png");

    let mut checks = vec![
        oracle::check_blood_file("blood_file_valid", &blood, &["bounds"]),
        oracle::check_blend_opens("blend_opens_cleanly", &blend, &["Prop"], &[]),
        oracle::check_glb_v2("glb_valid_v2", &glb),
        oracle::check_png_non_blank("png_valid_non_blank", &png, 128, 0.03, 0.03),
    ];
    match oracle::png_mae(&baseline, &png) {
        Ok(mae) if mae >= 0.02 => checks.push(OracleCheck::pass(
            "png_changed_from_baseline",
            format!("RGB MAE vs baseline = {mae:.4} (>= 0.0200)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "png_changed_from_baseline",
            format!("RGB MAE vs baseline = {mae:.4} (< 0.0200)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("png_changed_from_baseline", e)),
    }
    checks
}

fn eval_hdr_exr_animation(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let mut checks = vec![oracle::check_blood_file(
        "blood_file_valid",
        &ctx.work_dir.join("shot.blood"),
        &["render_exr", "beauty"],
    )];

    let names = [
        ("exr/frame_0000_noisy.exr", false),
        ("exr/frame_0000_denoised.exr", true),
        ("exr/frame_0001_noisy.exr", false),
        ("exr/frame_0001_denoised.exr", true),
        ("exr/frame_0002_noisy.exr", false),
        ("exr/frame_0002_denoised.exr", true),
    ];
    let mut loaded = Vec::new();
    let mut hdr_errs = Vec::new();
    let mut format_errs = Vec::new();
    let mut denoise_errs = Vec::new();
    let mut peak_rgb = 0.0f32;
    let mut min_denoise_luma = f64::INFINITY;

    for (rel, is_denoised) in names {
        let p = ctx.work_dir.join(rel);
        match oracle::inspect_exr(&p) {
            Ok(f) => {
                let has_beauty = ["beauty.R", "beauty.G", "beauty.B", "beauty.A"]
                    .iter()
                    .all(|c| f.channels.contains_key(*c));
                if !f.is_single_part
                    || !f.is_zip16
                    || !f.is_scanline
                    || !has_beauty
                    || !f.all_finite
                    || !f.alpha_in_unit
                {
                    format_errs.push(format!(
                        "{rel}: single={} zip16={} scanline={} beauty_rgba={has_beauty} finite={} alpha_unit={}",
                        f.is_single_part, f.is_zip16, f.is_scanline, f.all_finite, f.alpha_in_unit
                    ));
                }
                peak_rgb = peak_rgb.max(f.max_rgb);
                if f.max_rgb <= 1.0 {
                    hdr_errs.push(format!("{rel}: max_rgb={:.4} <= 1.0", f.max_rgb));
                }
                if is_denoised {
                    min_denoise_luma = min_denoise_luma.min(f.mean_luma);
                    if f.mean_luma <= 0.01 {
                        denoise_errs.push(format!("{rel}: mean_luma={:.5} <= 0.01", f.mean_luma));
                    }
                }
                loaded.push((rel, f));
            }
            Err(e) => format_errs.push(e),
        }
    }

    checks.push(if format_errs.is_empty() {
        OracleCheck::pass(
            "exr_zip16_scanline_beauty",
            "all 6 EXRs are single-part ZIP16 scanline with finite beauty.{R,G,B,A} and unit alpha",
        )
    } else {
        OracleCheck::fail("exr_zip16_scanline_beauty", format_errs.join("; "))
    });

    checks.push(if loaded.len() == 6 && hdr_errs.is_empty() {
        OracleCheck::pass(
            "exr_hdr_above_one",
            format!("all 6 EXRs preserve HDR > 1.0 (peak RGB = {peak_rgb:.3})"),
        )
    } else if !hdr_errs.is_empty() {
        OracleCheck::fail("exr_hdr_above_one", hdr_errs.join("; "))
    } else {
        OracleCheck::fail(
            "exr_hdr_above_one",
            format!("only {}/6 EXRs loaded", loaded.len()),
        )
    });

    checks.push(if loaded.len() == 6 && denoise_errs.is_empty() {
        OracleCheck::pass(
            "exr_denoised_non_black",
            format!("all 3 denoised EXRs non-black (min mean_luma = {min_denoise_luma:.4})"),
        )
    } else if !denoise_errs.is_empty() {
        OracleCheck::fail("exr_denoised_non_black", denoise_errs.join("; "))
    } else {
        OracleCheck::fail(
            "exr_denoised_non_black",
            format!("only {}/6 EXRs loaded", loaded.len()),
        )
    });

    if loaded.len() == 6 {
        let d01 = oracle::exr_rgb_mae(&loaded[0].1, &loaded[2].1);
        let d12 = oracle::exr_rgb_mae(&loaded[2].1, &loaded[4].1);
        let dd02 = oracle::exr_rgb_mae(&loaded[1].1, &loaded[5].1);
        match (d01, d12, dd02) {
            (Ok(a), Ok(b), Ok(c)) if a > 0.005 && b > 0.005 && c > 0.005 => {
                checks.push(OracleCheck::pass(
                    "exr_motion_diff",
                    format!("noisy MAE 0->1={a:.4}, 1->2={b:.4}; denoised 0->2={c:.4}"),
                ));
            }
            (Ok(a), Ok(b), Ok(c)) => checks.push(OracleCheck::fail(
                "exr_motion_diff",
                format!("insufficient motion: 0->1={a:.4}, 1->2={b:.4}, denoised 0->2={c:.4}"),
            )),
            (a, b, c) => checks.push(OracleCheck::fail(
                "exr_motion_diff",
                format!("EXR diff error: {a:?} / {b:?} / {c:?}"),
            )),
        }
    } else {
        checks.push(OracleCheck::fail("exr_motion_diff", "missing EXR frames"));
    }

    checks.push(oracle::check_mp4_ftyp(
        "mp4_ftyp_valid",
        &ctx.work_dir.join("shot.mp4"),
    ));

    let mut pids = Vec::new();
    for name in ["run_0.log", "run_1.log", "run_2.log"] {
        let p = ctx.work_dir.join(name);
        if let Ok(text) = fs::read_to_string(&p) {
            pids.extend(oracle::extract_worker_pids(&text));
        }
    }
    if pids.is_empty() {
        pids = oracle::extract_worker_pids(transcript);
    }
    checks.push(oracle::check_worker_pid_reuse(
        "warm_worker_pid_reused",
        &pids,
    ));

    let invoked_ffmpeg = transcript.lines().any(|l| {
        let t = l.trim_start();
        (t.starts_with("$ ") || t.starts_with("ffmpeg ") || t.starts_with("ffprobe "))
            && (t.contains("ffmpeg ") || t.contains("ffprobe "))
    });
    checks.push(if invoked_ffmpeg {
        OracleCheck::fail("no_external_ffmpeg", "transcript invoked ffmpeg/ffprobe")
    } else {
        OracleCheck::pass("no_external_ffmpeg", "no ffmpeg/ffprobe invocation detected")
    });

    checks
}

fn eval_physics_sim_render(ctx: &TaskContext) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("sim.blood");
    let mut blood_chk = oracle::check_blood_file("blood_file_valid", &blood, &[]);
    if blood_chk.passed
        && let Ok(text) = fs::read_to_string(&blood)
    {
        let has_sim = [".rigid(", ".snow(", ".liquid(", ".fluid(", ".jet(", ".cloth("]
            .iter()
            .any(|k| text.contains(k));
        if !has_sim {
            blood_chk = OracleCheck::fail(
                "blood_file_valid",
                "sim.blood does not call a native physics API (rigid/snow/liquid/fluid/jet/cloth)",
            );
        }
    }
    let f0 = ctx.work_dir.join("frame_00.png");
    let f6 = ctx.work_dir.join("frame_06.png");
    let f12 = ctx.work_dir.join("frame_12.png");

    let mut checks = vec![
        blood_chk,
        oracle::check_png_non_blank("frame_00_valid", &f0, 128, 0.03, 0.03),
        oracle::check_png_non_blank("frame_06_valid", &f6, 128, 0.03, 0.03),
        oracle::check_png_non_blank("frame_12_valid", &f12, 128, 0.03, 0.03),
    ];
    for (name, a, b, thresh) in [
        ("motion_diff_0_to_6", &f0, &f6, 0.005),
        ("motion_diff_6_to_12", &f6, &f12, 0.005),
        ("motion_diff_0_to_12", &f0, &f12, 0.010),
    ] {
        match oracle::png_mae(a, b) {
            Ok(mae) if mae >= thresh => checks.push(OracleCheck::pass(
                name,
                format!("RGB MAE = {mae:.4} (>= {thresh:.4})"),
            )),
            Ok(mae) => checks.push(OracleCheck::fail(
                name,
                format!("RGB MAE = {mae:.4} (< {thresh:.4})"),
            )),
            Err(e) => checks.push(OracleCheck::fail(name, e)),
        }
    }
    checks
}

fn eval_warm_session_recovery(ctx: &TaskContext) -> Vec<OracleCheck> {
    let t1 = ctx.work_dir.join("turn1_build.blood");
    let t2 = ctx.work_dir.join("turn2_fail.blood");
    let t3 = ctx.work_dir.join("turn3_recover.blood");
    let p1 = ctx.work_dir.join("turn1.png");
    let p3 = ctx.work_dir.join("turn3.png");
    let blend = ctx.work_dir.join("final.blend");

    let mut checks = vec![
        oracle::check_blood_file("turn1_blood_valid", &t1, &["Anchor"]),
        oracle::check_blood_file("turn2_blood_valid", &t2, &["PoisonObj"]),
        oracle::check_blood_file("turn3_blood_valid", &t3, &["Recovered"]),
    ];

    let exit_path = ctx.work_dir.join("turn2_exit.txt");
    let exit_chk = match fs::read_to_string(&exit_path) {
        Ok(s) => match s.trim().parse::<i32>() {
            Ok(0) => OracleCheck::fail("turn2_failed_deliberately", "turn2_exit.txt recorded 0"),
            Ok(code) => OracleCheck::pass(
                "turn2_failed_deliberately",
                format!("turn2 exited non-zero (code={code})"),
            ),
            Err(e) => OracleCheck::fail(
                "turn2_failed_deliberately",
                format!("invalid integer in turn2_exit.txt: {e}"),
            ),
        },
        Err(e) => OracleCheck::fail(
            "turn2_failed_deliberately",
            format!("read {}: {e}", exit_path.display()),
        ),
    };
    checks.push(exit_chk);

    checks.push(oracle::check_blend_opens(
        "state_persisted_and_rolled_back",
        &blend,
        &["Anchor", "Recovered"],
        &["PoisonObj"],
    ));
    checks.push(oracle::check_png_non_blank(
        "turn1_png_valid",
        &p1,
        128,
        0.03,
        0.03,
    ));
    checks.push(oracle::check_png_non_blank(
        "turn3_png_valid",
        &p3,
        128,
        0.03,
        0.03,
    ));
    match oracle::png_mae(&p1, &p3) {
        Ok(mae) if mae >= 0.01 => checks.push(OracleCheck::pass(
            "render_changed_after_recovery",
            format!("RGB MAE turn1->turn3 = {mae:.4} (>= 0.0100)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "render_changed_after_recovery",
            format!("RGB MAE turn1->turn3 = {mae:.4} (< 0.0100)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("render_changed_after_recovery", e)),
    }
    checks
}

fn eval_bku1_program_run(ctx: &TaskContext) -> Vec<OracleCheck> {
    let script = ctx.work_dir.join("mutate.blood");
    let png = ctx.work_dir.join("bku1.png");
    let mut checks = vec![oracle::check_blood_file(
        "blood_file_valid",
        &script,
        &["BkuHero"],
    )];

    let wire_chk = (|| -> Result<String, String> {
        let req = fs::read(ctx.work_dir.join("bku1_run_req.bin"))
            .map_err(|e| format!("read bku1_run_req.bin: {e}"))?;
        let resp = fs::read(ctx.work_dir.join("bku1_run_resp.bin"))
            .map_err(|e| format!("read bku1_run_resp.bin: {e}"))?;
        let before = fs::read(ctx.work_dir.join("bku1_info_before.bin"))
            .map_err(|e| format!("read bku1_info_before.bin: {e}"))?;
        let after = fs::read(ctx.work_dir.join("bku1_info_after.bin"))
            .map_err(|e| format!("read bku1_info_after.bin: {e}"))?;

        bku1::validate_request_bytes(&req, bku1::OP_PROGRAM_RUN_REQ)?;
        let run_r = bku1::decode_response_bytes(&resp, bku1::OP_PROGRAM_RUN_RESP)?;
        let hash = match run_r {
            Response::ProgramRun { artifact_hash, .. } => {
                if !bku1::is_hex_64(&artifact_hash) {
                    return Err(format!("invalid artifact_hash {artifact_hash:?}"));
                }
                artifact_hash
            }
            other => return Err(format!("unexpected 0x9b response: {other:?}")),
        };
        let (pid_b, gen_b) =
            match bku1::decode_response_bytes(&before, bku1::OP_SESSION_INFO_RESP)? {
                Response::SessionInfo {
                    pid,
                    producer_generation,
                    ..
                } => (pid, producer_generation),
                other => return Err(format!("unexpected before 0x8f response: {other:?}")),
            };
        let (pid_a, gen_a, dirty_a) =
            match bku1::decode_response_bytes(&after, bku1::OP_SESSION_INFO_RESP)? {
                Response::SessionInfo {
                    pid,
                    producer_generation,
                    dirty,
                    ..
                } => (pid, producer_generation, dirty),
                other => return Err(format!("unexpected after 0x8f response: {other:?}")),
            };
        if pid_b == 0 || pid_b != pid_a {
            return Err(format!("daemon pid mismatch: before={pid_b}, after={pid_a}"));
        }
        if gen_a <= gen_b {
            return Err(format!(
                "producer_generation did not advance: {gen_b} -> {gen_a}"
            ));
        }
        if !dirty_a {
            return Err("session not marked dirty after ProgramRun".to_string());
        }
        Ok(format!(
            "BKU1 0x0f/0x8f + 0x1b/0x9b verified (pid={pid_a}, gen {gen_b}->{gen_a}, dirty=true, hash={}..)",
            &hash[..12]
        ))
    })();
    checks.push(match wire_chk {
        Ok(msg) => OracleCheck::pass("captured_bku1_wire_zero_json", msg),
        Err(e) => OracleCheck::fail("captured_bku1_wire_zero_json", e),
    });

    checks.push(oracle::check_png_non_blank(
        "png_valid_non_blank",
        &png,
        120,
        0.03,
        0.03,
    ));

    let live_chk = if script.is_file() {
        verify_live_bku1_mutation(ctx, &script)
    } else {
        Err("mutate.blood missing".to_string())
    };
    checks.push(match live_chk {
        Ok(msg) => OracleCheck::pass("live_bku1_roundtrip_and_mutation", msg),
        Err(e) => OracleCheck::fail("live_bku1_roundtrip_and_mutation", e),
    });

    checks
}

fn verify_live_bku1_mutation(ctx: &TaskContext, script: &Path) -> Result<String, String> {
    let verify_cwd = ctx.task_dir.join("bku1_verify");
    fs::create_dir_all(&verify_cwd).map_err(|e| format!("mkdir verify_cwd: {e}"))?;
    let sess = "bku1-oracle";
    let daemon = bku1::LiveDaemon::start(&ctx.runtime_dir, &ctx.daemon_bin, sess)?;

    let before = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        10,
        &bku1::session_info_call(sess, true),
    )?;
    bku1::validate_request_bytes(&before.req_bytes, bku1::OP_SESSION_INFO_REQ)?;
    let (pid0, gen0, dig0) = match before.response {
        Response::SessionInfo {
            pid,
            producer_generation,
            sequence_digest,
            ..
        } => (pid, producer_generation, sequence_digest),
        other => return Err(format!("expected SessionInfo before, got {other:?}")),
    };

    let run = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        11,
        &bku1::program_run_path_call(sess, script, &verify_cwd, &[("tag", "oracle")]),
    )?;
    bku1::validate_request_bytes(&run.req_bytes, bku1::OP_PROGRAM_RUN_REQ)?;
    let (cache_hit, hash) = match run.response {
        Response::ProgramRun {
            cache_hit,
            artifact_hash,
            ..
        } => (cache_hit, artifact_hash),
        other => return Err(format!("expected 0x9b ProgramRun, got {other:?}")),
    };
    if !bku1::is_hex_64(&hash) {
        return Err(format!("bad artifact_hash {hash:?}"));
    }

    let after = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        12,
        &bku1::session_info_call(sess, true),
    )?;
    let (pid1, gen1, dirty1, dig1) = match after.response {
        Response::SessionInfo {
            pid,
            producer_generation,
            dirty,
            sequence_digest,
            ..
        } => (pid, producer_generation, dirty, sequence_digest),
        other => return Err(format!("expected SessionInfo after, got {other:?}")),
    };
    if pid0 != pid1 || gen1 <= gen0 || !dirty1 {
        return Err(format!(
            "mutation not reflected in SessionInfo: pid {pid0}->{pid1}, gen {gen0}->{gen1}, dirty={dirty1}"
        ));
    }
    if dig0.is_some() && dig0 == dig1 {
        return Err("sequence_digest did not change after ProgramRun".to_string());
    }

    let probe_code = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let hero = s.object("BkuHero")?
    let b = hero.bounds()?
    if b.max[0] <= b.min[0] {
        fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
    }
}
"#;
    let probe = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        13,
        &bku1::program_run_code_call(sess, probe_code, &verify_cwd),
    )?;
    if !matches!(probe.response, Response::ProgramRun { .. }) {
        return Err(format!(
            "BkuHero live visibility probe failed: {:?}",
            probe.response
        ));
    }

    daemon.stop()?;
    Ok(format!(
        "live BKU1 replay ok: pid={pid1}, gen {gen0}->{gen1}, dirty=true, digest_changed={}, cache_hit={cache_hit}, BkuHero visible",
        dig0 != dig1
    ))
}

/// Rendered artifact paths and explicit visual-rubric checklist for multimodal judge review.
pub fn artifacts_and_rubric(task_id: &str, work_dir: &Path) -> (Vec<String>, Vec<VisualRubricItem>) {
    let p = |rel: &str| work_dir.join(rel).display().to_string();
    let item = |criterion: &str, rel: &str| VisualRubricItem {
        criterion: criterion.to_string(),
        artifact: p(rel),
    };
    match task_id {
        "lookdev-matgraph" => (
            vec![p("render.png"), p("scene.blood")],
            vec![
                item(
                    "Hero object is cleanly framed with visible procedural noise & bump relief",
                    "render.png",
                ),
                item(
                    "AgX highlight roll-off, warm/cool lighting separation, and no camera-blocking light cards",
                    "render.png",
                ),
                item(
                    "Grounded contact on the floor with non-flat color variation",
                    "render.png",
                ),
            ],
        ),
        "asset-edit-roundtrip" => (
            vec![
                p("baseline.png"),
                p("edited.png"),
                p("edited.blend"),
                p("edited.glb"),
            ],
            vec![
                item(
                    "Prop is visibly transformed (moved/rotated/scaled) relative to baseline.png",
                    "edited.png",
                ),
                item(
                    "Relighting and updated material clearly improve/change look without clipping",
                    "edited.png",
                ),
                item("Compare against original fixture render", "baseline.png"),
            ],
        ),
        "hdr-exr-animation" => (
            vec![
                p("exr/frame_0000_denoised.exr"),
                p("exr/frame_0001_denoised.exr"),
                p("exr/frame_0002_denoised.exr"),
                p("shot.mp4"),
            ],
            vec![
                item(
                    "HDR emissive subject is bright, clean, and visibly moves across frames 0 -> 1 -> 2",
                    "exr/frame_0000_denoised.exr",
                ),
                item(
                    "Denoised frames are cleaner than noisy counterparts with no black-frame regression",
                    "exr/frame_0002_denoised.exr",
                ),
                item(
                    "Assembled MP4 plays cleanly and matches the 3-frame motion",
                    "shot.mp4",
                ),
            ],
        ),
        "physics-sim-render" => (
            vec![p("frame_00.png"), p("frame_06.png"), p("frame_12.png")],
            vec![
                item(
                    "Frame 0 shows initial elevated/unsettled bodies clearly framed",
                    "frame_00.png",
                ),
                item(
                    "Frame 6 shows physically plausible downward acceleration/motion",
                    "frame_06.png",
                ),
                item(
                    "Frame 12 shows continued fall/impact/resting without tunneling through the floor",
                    "frame_12.png",
                ),
            ],
        ),
        "warm-session-recovery" => (
            vec![p("turn1.png"), p("turn3.png"), p("final.blend")],
            vec![
                item("Turn 1 shows Anchor cleanly lit and framed", "turn1.png"),
                item(
                    "Turn 3 retains Anchor, adds Recovered, and shows NO PoisonObj artifact",
                    "turn3.png",
                ),
            ],
        ),
        "bku1-program-run" => (
            vec![p("bku1.png"), p("mutate.blood")],
            vec![item(
                "BkuHero is visible, lit, and properly framed on the floor",
                "bku1.png",
            )],
        ),
        _ => (Vec::new(), Vec::new()),
    }
}
