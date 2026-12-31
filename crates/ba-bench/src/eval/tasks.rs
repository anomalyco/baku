//! The 21 on-demand, real-agent Baku end-to-end eval tasks.
//!
//! Each task defines:
//! - a clean blind-agent prompt referencing ONLY `SKILL.md`, `ba guide` /
//!   `ba describe`, and the real production goal/deliverables,
//! - an optional deterministic fixture generator (offline, zero network),
//! - a fast, deterministic `oracle-smoke` reference solution executed against
//!   real `ba` / `ba-daemon` (CPU-safe),
//! - strict native-Rust hard oracles (outcomes + efficiency, zero external JSON crate),
//! - an explicit visual-rubric checklist for external judge agents & Stage HTML.

use super::bku1;
use super::opencode::{EfficiencyMetrics, JVal, parse_json};
use super::oracle;
use super::scorecard::{OracleCheck, VisualRubricItem};
use super::bku1::Response;
use image::{Rgb, RgbImage};
use std::f64::consts::TAU;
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
        title: "Procedural Blood Lookdev, MatGraph & Color Curves",
        summary: "MatGraph (ShaderNodeValue/RGB, noise, bump), RenderSettings, AgX + ColorConfig.curves -> PNG",
    },
    TaskSpec {
        id: "asset-edit-roundtrip",
        title: "Asset .blend Open, Edit, Save & Deep GLB Round-Trip",
        summary: "Open fixture .blend, inspect bounds, transform/relight, save .blend, export deep-validated .glb, render PNG",
    },
    TaskSpec {
        id: "hdr-exr-animation",
        title: "Multi-Frame HDR EXR (AOVs + Denoise Toggle) & Native MP4",
        summary: "Warm s.render_exr (beauty,alpha,transmittance; noisy->denoised->noisy), worker_pid reuse, ba edit MP4",
    },
    TaskSpec {
        id: "physics-sim-render",
        title: "Physics Simulation & Multi-Frame Render",
        summary: "Rigid-body (or fluid/snow) simulation rendered across 3 frames with verified motion",
    },
    TaskSpec {
        id: "warm-session-recovery",
        title: "Warm Session Persistence, Rollback & Clean Shutdown",
        summary: "Multi-turn --session lookdev, deliberate failing turn atomic rollback, recovery, clean shutdown",
    },
    TaskSpec {
        id: "bku1-program-run",
        title: "Pure-Binary BKU1 ProgramRun (Path + Code) & SessionInfo",
        summary: "Zero-JSON BKU1 0x0f/0x8f SessionInfo + 0x1b/0x9b ProgramRun (mode 0 & 1) over live daemon socket",
    },
    TaskSpec {
        id: "bake-game-asset",
        title: "Native Texture Bake & UV-Mapped GLB Game Asset",
        summary: "UV-unwrap procedural prop, bake albedo + tangent normal via ba bake, export GLB with TEXCOORD_0",
    },
    TaskSpec {
        id: "edit-audio-master",
        title: "Native ba edit Conform, Stem Ducking, Mastering & Sheet",
        summary: "Conform frames + 48 kHz WAV stems (dialogue/music ducking), -16 LUFS / -1.5 dBTP, labelled sheet",
    },
    TaskSpec {
        id: "discovery-and-self-fix",
        title: "Blind Discovery, Pre-Render QA & Defect Self-Fix",
        summary: "Goal-only prompt (zero API names): diagnose misplaced/unframed Hero, fix in .blood, re-check, render",
    },
    TaskSpec {
        id: "lookdev-prefinal-check",
        title: "Look-Dev Check of a Still Life Before the Final Render",
        summary: "Goal-only prompt (zero API names): find the hovering, sunken and cropped props by measurement, fix only those, verify contact, framing and image",
    },
    TaskSpec {
        id: "error-recovery",
        title: "Recovery From Real Invalid Calls Using Only Their Messages",
        summary: "A script with six invalid calls on an unseen .blend: every failure must be cleared by the next run, with no code to look up",
    },
    TaskSpec {
        id: "multi-module-cli-args",
        title: "Multi-File Blood Project & Typed CLI Args (Cache Hit)",
        summary: "main.blood + sibling helper module with -- key=val args rendered twice in one warm session",
    },
    TaskSpec {
        id: "extension-manifest-interop",
        title: "Pure-Blood ba-ext v2 TOML Manifest & Binary State Slot",
        summary: "Author zero-JSON extension.toml (abi_version=3) + Blood BakuExt binary state-slot round-trip",
    },
    TaskSpec {
        id: "capstone-blind-production",
        title: "Capstone Blind Mini-Production (Asset + EXR + Audio MP4)",
        summary: "Import .blend prop + procedural Blood + warm multi-frame HDR EXR + ba edit MP4 w/ WAV + contact sheet",
    },
    TaskSpec {
        id: "farm-lan-render",
        title: "Isolated LAN Render Farm Setup & Distributed Sequence",
        summary: "Pair isolated loopback Home + Worker via ba worker, render 6-frame animated Cycles sequence via render.sequence, verify & tear down",
    },
    TaskSpec {
        id: "builtin-snow-fluid",
        title: "Built-In Snow, Shared Snow.Look, Liquid & Coupled Interaction",
        summary: "Discover and use built-in GPU snow, shared Snow.Look on static terrain, liquid preset, and two-way snow-fluid coupling in Cycles",
    },
    TaskSpec {
        id: "snow-wading-native",
        title: "Deep Layered Snow Wading, Cumulative Cling & Native ba edit Sheet/MP4",
        summary: "Layered packed+dry snow bed, keyed deforming wading boot/leg, exercise powder, cumulative snow_pack/cling, Cycles frames, native ba edit sheet+conform MP4",
    },
    TaskSpec {
        id: "linked-masters-continuity",
        title: "Linked Master Hierarchy, Live Propagation & Multi-Camera Continuity",
        summary: "Author reusable parented master assets/hero.blend, link with editable override into continuous 2-cut shot.blend, verify live master propagation and zero-teleport camera cut",
    },
    TaskSpec {
        id: "fast-lookdev-iteration",
        title: "Fast Warm-Session 3-Turn Look-Dev Iteration",
        summary: "3-turn blocking (Workbench) -> Cycles v1 -> delta lighting/material Cycles v2 on one warm --session, saved .blend, clean shutdown",
    },
    TaskSpec {
        id: "bulk-instancing-pointcloud",
        title: "Bulk Mesh Instancing & Native Point Clouds (50k+)",
        summary: "50,000+ instanced mesh shards + native point cloud in compact .blend (<15 MB) with animated Cycles renders",
    },
    TaskSpec {
        id: "farm-url-ext-single-upload",
        title: "Loopback Farm URL Extension Registration & Render",
        summary: "Register pure-Blood ABI v3 extension via HTTP URL (ba farm ext add / --ext-source), render on paired loopback worker, zero manual downloads",
    },
];

pub fn find_task(id: &str) -> Option<&'static TaskSpec> {
    ALL_TASKS.iter().find(|t| t.id == id)
}

pub struct TaskContext {
    pub task_dir: PathBuf,
    pub work_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub tmp_dir: PathBuf,
    pub ba_bin: PathBuf,
    pub daemon_bin: PathBuf,
    pub device: String,
}

impl TaskContext {
    pub fn run_ba(&self, args: &[&str], log: &mut String) -> Result<(i32, String), String> {
        let _ = writeln!(log, "$ ba {}", args.join(" "));
        let mut cmd = Command::new(&self.ba_bin);
        cmd.args(args)
            .current_dir(&self.work_dir)
            .env("BAKU_RUNTIME_DIR", &self.runtime_dir)
            .env("BAKU_DAEMON_BIN", &self.daemon_bin)
            .env("BA_OFFLINE", "1")
            .env("TMPDIR", &self.tmp_dir)
            .env("TMP", &self.tmp_dir)
            .env("TEMP", &self.tmp_dir);
        if self.device == "CPU" {
            cmd.env("BAKU_GPU", "0");
        }
        let out = cmd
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

const BROKEN_SCENE_BLOOD: &str = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.06, 0.09, 0.14)?
    let floor_mat = s.material("FloorMat", baku.pbr(0.16, 0.18, 0.22, 0.0, 0.8))?
    let ped_mat = s.material("PedestalMat", baku.pbr(0.28, 0.31, 0.36, 0.1, 0.55))?
    let hero_mat = s.material("HeroMat", baku.pbr(0.92, 0.18, 0.08, 0.1, 0.32).emit(0.9, 0.2, 0.06, 0.45))?
    let _ = s.box("Floor", 16.0, 16.0, 0.2)?.at(0.0, 0.0, -0.1)?.mat(floor_mat)?
    let _ = s.box("Pedestal", 1.4, 1.4, 0.6)?.at(0.0, 0.0, 0.3)?.mat(ped_mat)?
    // Planted defect: Hero is far off-camera AND sunk through the floor!
    let _ = s.box("Hero", 0.9, 0.9, 0.9)?.at(6.5, 0.0, -0.05)?.mat(hero_mat)?
    let _ = s.light(baku.area(220.0, 1.8).at(-2.2, -2.8, 3.2).look_at(0.0, 0.0, 0.9))?.hide_from_camera()?
    let _ = s.light(baku.area(120.0, 1.4).at(2.4, 1.5, 2.6).look_at(0.0, 0.0, 0.9).color(0.7, 0.85, 1.0))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "MainCam",
        camera: baku.camera(42.0).at(0.0, -4.6, 1.65).look_at(0.0, 0.0, 0.85),
    })?
}
"#;

const STILL_LIFE_BLOOD: &str = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.10, 0.11, 0.13)?
    let wood = s.material("TableWood", baku.pbr(0.30, 0.17, 0.09, 0.0, 0.5))?
    let ceramic = s.material("Ceramic", baku.pbr(0.62, 0.60, 0.55, 0.0, 0.35))?
    let wax = s.material("Wax", baku.pbr(0.80, 0.62, 0.36, 0.0, 0.6))?
    let cloth = s.material("BookCloth", baku.pbr(0.10, 0.22, 0.36, 0.0, 0.8))?
    let _ = s.box("Table", 2.2, 1.1, 0.06)?.at(0.0, 0.0, 0.72)?.mat(wood)?
    let _ = s.cylinder("Mug", 0.045, 0.10, 48)?.at(-0.46, -0.10, 0.80)?.mat(ceramic)?
    let _ = s.box("Book", 0.22, 0.15, 0.035)?.at(-0.18, 0.06, 0.7675)?.rot(0.0, 0.0, 0.3)?.mat(cloth)?
    let _ = s.cylinder("Plate", 0.12, 0.015, 64)?.at(0.12, -0.16, 0.7575)?.mat(ceramic)?
    // Planted defects: Candle hovers, Vase sinks into the table and Bowl is cut off by the frame.
    let _ = s.cylinder("Candle", 0.03, 0.14, 48)?.at(0.34, 0.08, 0.850)?.mat(wax)?
    let _ = s.cylinder("Vase", 0.05, 0.26, 48)?.at(0.05, 0.22, 0.862)?.mat(ceramic)?
    let _ = s.cylinder("Bowl", 0.09, 0.07, 48)?.at(0.68, -0.04, 0.785)?.mat(ceramic)?
    let _ = s.light(baku.area(35.0, 1.2).at(-1.4, -1.6, 2.4).look_at(0.0, 0.0, 0.8))?.hide_from_camera()?
    let _ = s.light(baku.area(14.0, 0.9).at(1.6, 0.9, 1.9).look_at(0.0, 0.0, 0.8).color(0.75, 0.86, 1.0))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "TableCam",
        camera: baku.camera(50.0).at(0.0, -1.95, 1.30).look_at(0.0, 0.0, 0.82),
    })?
}
"#;

/// The scene `DRESS_VISE_BLOOD` runs on; its names are only visible in the .blend.
const WORKSHOP_BLOOD: &str = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.09, 0.10, 0.12)?
    let wood = s.material("Bench_Oak", baku.pbr(0.28, 0.17, 0.09, 0.0, 0.55))?
    let iron = s.material("Cast_Iron", baku.pbr(0.10, 0.11, 0.12, 0.8, 0.5))?
    let brass = s.material("Brass_Plate", baku.pbr(0.80, 0.52, 0.18, 1.0, 0.28))?
    let steel = s.material("Steel_Dark", baku.pbr(0.30, 0.32, 0.36, 1.0, 0.32))?
    let _ = s.box("Maker_Label", 0.10, 0.004, 0.03)?.at(0.40, -0.352, 0.76)?.mat(brass)?
    let _ = s.cylinder("Vise_Rail", 0.010, 0.10, 32)?.at(0.05, 0.0, 0.82)?.rot(1.5708, 0.0, 0.0)?.mat(steel)?
    let _ = s.box("Bench", 1.6, 0.7, 0.08)?.at(0.0, 0.0, 0.76)?.mat(wood)?
    let _ = s.box("Vise_Body", 0.18, 0.12, 0.10)?.at(0.0, 0.06, 0.85)?.mat(iron)?
    let _ = s.box("Vise_Jaw", 0.18, 0.04, 0.10)?.at(0.0, -0.06, 0.85)?.mat(iron)?
    let _ = s.light(baku.area(26.0, 0.9).at(-0.9, -1.2, 1.9).look_at(0.0, 0.0, 0.85))?.hide_from_camera()?
}
"#;

const DRESS_VISE_BLOOD: &str = r#"use baku

// Dresses the workbench vise for a close product still.
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let jaw = s.object("ViseJaw")?
    let brass = s.find_material("BrassPlate")?
    let _ = jaw.bevel(0.03, 3)?.mat(brass)?

    let steel = s.material("Steel_Dark", baku.pbr(0.30, 0.32, 0.36, 1.0, 0.18))?
    let _ = s.cylinder("Screw", 0.012, 0.16, 32)?.at(0.0, -0.14, 0.85)?.rot(1.5708, 0.0, 0.0)?.mat(steel)?

    let _ = s.light(baku.area(18.0, 0.4).at(0.7, -0.5, 1.5).look_at(0.0, -0.06, 0.85).color(1.0, 0.86, -0.7))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "ViseClose",
        camera: baku.camera(70.0).at(0.42, -0.85, 1.12).look_at(0.0, -0.05, 0.85).dof(0.95, 0.0),
    })?
}
"#;

const CAPSTONE_PROP_BLOOD: &str = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let relic_mat = s.material("RelicMat", baku.pbr(0.85, 0.52, 0.14, 0.75, 0.25).emit(1.0, 0.42, 0.10, 5.5))?
    let _ = s.box("Relic", 0.9, 0.9, 1.1)?.at(0.0, 0.0, 0.55)?.mat(relic_mat)?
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
/// References ONLY `SKILL.md`, `ba guide` / `ba describe`, and the task goal/deliverables.
pub fn prompt(task_id: &str, device: &str) -> String {
    let preamble = format!(
        "You are working inside an isolated Baku workspace. All work must stay strictly \
         inside the current workspace directory — do not read, search, or modify any files \
         outside it (external directory access is denied). Read `./SKILL.md` and run \
         `ba guide` (or `ba guide <section>`) and \
         `ba describe <cmd>` to discover exact CLI flags and Blood SDK APIs. \
         Do not invoke Python (`python`/`python3`), Node/JavaScript (`node`), or external \
         media tools (`ffmpeg`/`ffprobe`), and do not create `.py`/`.js`/`.mjs` files or \
         JSON outputs. Use Cycles device `{device}` when rendering or baking, and cleanly \
         shut down any named `ba-daemon` sessions you start before finishing so zero \
         daemons, Cycles workers, or sockets remain in `$BAKU_RUNTIME_DIR`.\n\n"
    );
    let body = match task_id {
        "lookdev-matgraph" => "\
## Task: `lookdev-matgraph`
Author a procedural Blood scene in `scene.blood` and render it to `render.png` (at least 256x192).

Requirements:
1. Configure `AgX` color management WITH a custom color-management tone curve \
   (at least 3 control points shaping the combined curve).
2. Explicitly configure Cycles render settings (bounce limits and indirect sample clamping) \
   in `scene.blood`.
3. Build a procedural shader node graph on a hero object that uses both a constant scalar \
   value node (`ShaderNodeValue` / `\"value\"`) and a constant RGB color node \
   (`ShaderNodeRGB` / `\"color\"`), plus procedural noise and bump feeding the Principled BSDF.
4. Add a ground surface, at least two contrasting lights (hidden from camera if in frame), \
   and a framed camera shot so the render has rich luminance and color variation.
5. Run `scene.blood` with `ba run` to produce `render.png` in the current directory.
6. Leave no running `ba-daemon` sessions behind.

Deliverables: `scene.blood`, `render.png`.",

        "asset-edit-roundtrip" => "\
## Task: `asset-edit-roundtrip`
The workspace contains `fixture.blend` (with objects `Floor` and `Prop`) and its \
reference render `baseline.png` (256x192).

Requirements:
1. Open `fixture.blend` in Baku and inspect `Prop`'s bounding box inside `edit.blood`.
2. Transform `Prop` (translate/rotate/scale noticeably) and relight/reshade the scene so \
   the new render clearly differs from `baseline.png`.
3. Save the modified scene to `edited.blend` (keeping `Prop` in the scene).
4. Export the modified scene to a valid binary glTF 2.0 file at `edited.glb` (with mesh \
   geometry and material intact).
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
2. Render single-part ZIP16 scanline EXRs containing the `beauty`, `alpha`, and \
   `transmittance` passes (`passes: \"beauty,alpha,transmittance\"`), toggling noisy and \
   denoised output across frames (noisy -> denoised -> noisy on the same warm worker):
   - `exr/frame_0000_noisy.exr`, `exr/frame_0000_denoised.exr`
   - `exr/frame_0001_noisy.exr`, `exr/frame_0001_denoised.exr`
   - `exr/frame_0002_noisy.exr`, `exr/frame_0002_denoised.exr`
3. Execute at least two consecutive `ba run ... --session <name>` invocations so the \
   persistent warm Cycles worker is reused, and save their stdout to `run_0.log` and \
   `run_1.log` (and `run_2.log` if a third call is made) so `worker_pid` reuse is recorded.
4. Assemble the 3-frame animation into `shot.mp4` (24 fps, 160x120 or larger, at least \
   3 video frames) using native `ba edit` (you may render companion \
   `frames/frame_0000.png`..`frame_0002.png`).
5. Shut down the warm session cleanly when finished.

Deliverables: `shot.blood`, the 6 EXRs under `exr/`, `run_0.log`, `run_1.log`, `shot.mp4`.",

        "physics-sim-render" => "\
## Task: `physics-sim-render`
Build a physics simulation in `sim.blood` (rigid-body, fluid, or snow — check `ba guide`) \
and render three frames showing clear physical motion.

Requirements:
1. Author `sim.blood` using Baku's native physics simulation (for example dynamic falling \
   rigid bodies above a static floor).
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
   and a camera. Run it on a named warm session and render `turn1.png` (192x144 or larger).
2. `turn2_fail.blood`: add an object named `PoisonObj` to the scene, then deliberately \
   fail with a `baku.BaError` so Baku's atomic transaction rolls `PoisonObj` back. Run it \
   on the same warm session; record its non-zero exit code (integer only) in `turn2_exit.txt` \
   and its output in `turn2.log`.
3. `turn3_recover.blood`: on the same warm session, keep `Anchor`, add a visibly distinct \
   object named `Recovered`, refine lighting, render `turn3.png` (same dimensions as \
   `turn1.png`), and save the scene to `final.blend`.
4. Shut down the warm session cleanly so the `ba-daemon` process actually exits and zero \
   daemon/worker processes or sockets remain in `$BAKU_RUNTIME_DIR`. (Verify the exact \
   shutdown command with `ba describe` / `ba guide`.)

Deliverables: `turn1_build.blood`, `turn2_fail.blood`, `turn3_recover.blood`, \
`turn2_exit.txt`, `turn2.log`, `turn1.png`, `turn3.png`, `final.blend`.",

        "bku1-program-run" => "\
## Task: `bku1-program-run`
Author a Blood scene mutation in `mutate.blood` and execute both path-mode and inline-code \
`ProgramRun` calls over a live `ba-daemon` Unix socket using the pure-binary `BKU1` \
(`baku.bin-rpc/1`) protocol (zero JSON on the wire).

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
   running `mutate.blood`), `0x1b` `ProgramRun` (`mode = 1`, inline Blood code inspecting \
   `BkuHero` or adding an accent), and `0x0f` `SessionInfo` (after). Save the exact raw \
   binary frames to:
   - `bku1_info_before.bin` (raw `0x8f` response envelope + body)
   - `bku1_run_req.bin` (raw `BKU1` + `0x1b` mode-0 request)
   - `bku1_run_resp.bin` (raw `0x9b` mode-0 response)
   - `bku1_code_req.bin` (raw `BKU1` + `0x1b` mode-1 request)
   - `bku1_code_resp.bin` (raw `0x9b` mode-1 response)
   - `bku1_info_after.bin` (raw `0x8f` response envelope + body)
4. Shut down the `ba-daemon` session cleanly.

Deliverables: `mutate.blood`, `bku1.png`, `bku1_info_before.bin`, `bku1_run_req.bin`, \
`bku1_run_resp.bin`, `bku1_code_req.bin`, `bku1_code_resp.bin`, `bku1_info_after.bin`.",

        "bake-game-asset" => "\
## Task: `bake-game-asset`
Create a UV-unwrapped procedural game prop named `Crate`, bake its albedo and tangent-space \
normal maps natively with Baku, export a UV-mapped binary glTF 2.0 asset, and render a preview.

Requirements:
1. Author `bake.blood` creating a lit scene with a mesh object named `Crate` that has a \
   colorful procedural shader with bump/surface relief and a persistent UV map on the mesh.
2. Using Baku's native baking CLI, bake two PNG textures of `Crate` (at least 128x128 each):
   - `crate_albedo.png` (diffuse color map)
   - `crate_normal.png` (tangent-space normal map)
3. Export `Crate` (or the scene containing it) to `crate.glb` as valid binary glTF 2.0 \
   preserving UV coordinates (`TEXCOORD_0`) and at least one material.
4. Render a clean, lit preview of `Crate` to `crate_preview.png` (at least 192x144).
5. Shut down any named `ba-daemon` session you opened.

Deliverables: `bake.blood`, `crate_albedo.png`, `crate_normal.png`, `crate.glb`, `crate_preview.png`.",

        "edit-audio-master" => "\
## Task: `edit-audio-master`
The workspace contains 4 sequential PNG frames (`frames/frame_0000.png`..`frame_0003.png`, \
160x120) and two 48 kHz PCM16 WAV stems:
- `audio/voice.wav` (dialogue stem, ~1.0s)
- `audio/music.wav` (music bed stem, ~1.5s)

Use ONLY Baku's native `ba edit` workflow (zero `ffmpeg`/`ffprobe`) to assemble and master \
a short video with ducked audio and a labelled review contact sheet.

Requirements:
1. Conform the 4 frames into a `ba edit` project in the current directory (`--project .`) \
   at 24 fps, `160x120`, adding a tail hold so total duration is at least 1.0 second \
   (note: `--hold N` appends `N` hold frames, e.g. `--hold 32` -> 36 frames = 1.5s).
2. Add `audio/voice.wav` as stem `vo` (role `dialogue`) and `audio/music.wav` as stem `bed` \
   (role `music`) configured to duck under `vo` (e.g. `-12` to `-18` dB).
3. Configure BS.1770-4 mastering to `-16` LUFS integrated loudness and `-1.5` dBTP true-peak ceiling.
4. Build the final mastered video to `master.mp4` (must contain both video and audio tracks).
5. Verify the project and stems with `ba edit verify` and save its output to `verify.log`.
6. Generate a labelled contact sheet of the frames to `contact.png`.

Deliverables: `master.mp4`, `contact.png`, `verify.log` (and the `ba edit` project in `.`).",

        "discovery-and-self-fix" => "\
## Task: `discovery-and-self-fix`
The workspace contains `broken.blend` (a scene containing `Floor`, `Pedestal`, `Hero`, and \
an active camera) and its current render `before.png` (256x192).

Something is wrong with the scene: the bright red-orange `Hero` prop is badly placed \
(clipping/off-target) and is not cleanly framed by the active camera.

Requirements:
1. Discover Baku's scene inspection, framing, clearance, and preview/lint diagnostics using \
   `./SKILL.md`, `ba guide`, and `ba describe`.
2. Inspect the live scene **before** rendering your final image to diagnose the exact \
   placement and framing defects.
3. Author `fix.blood` to seat `Hero` cleanly on top of `Pedestal` (centered on it, resting \
   flush with no intersection and no large floating gap — within 25 mm) and ensure `Hero` \
   is clearly visible and well-framed (not cropped or off-screen) from the active camera. Keep \
   `Floor`, `Pedestal`, and `Hero` in the scene, and keep `Hero`'s bright \
   red-orange appearance.
4. Re-inspect the fixed scene to confirm the defect is resolved.
5. Save the repaired scene to `fixed.blend` and render `fixed.png` at `256x192`.
6. Shut down any named `ba-daemon` session you opened.

Deliverables: `fix.blood`, `fixed.blend`, `fixed.png`.",

        "lookdev-prefinal-check" => "\
## Task: `lookdev-prefinal-check`
The workspace contains `still_life.blend`: a table with several props and an active camera. The \
next step is an expensive final render, and a reviewer says that parts of the shot look wrong \
without saying which.

Requirements:
1. Before any final render, measure the shot: how every prop sits on `Table`, and whether every \
   prop is completely inside the picture (16:9).
2. Correct only what is wrong, in `fix.blood`. Every prop must rest on the table without hovering \
   or sinking in (within 1 mm) and be completely in frame. Move a prop only vertically and only \
   when its contact is wrong; correct framing with the camera. Keep all objects, lights and materials.
3. Measure again to confirm, save the scene to `checked.blend` and render the Cycles final \
   `final.png` at `640x360`.
4. Confirm from the image itself, using Baku, that `final.png` is neither blank nor clipped.
5. Write `report.txt`: one line for each prop that was wrong with its name, the measured defect and \
   the measurement after the fix.
6. Shut down any named `ba-daemon` session you opened.

Deliverables: `fix.blood`, `checked.blend`, `final.png`, `report.txt`.",

        "error-recovery" => "\
## Task: `error-recovery`
The workspace contains `workshop.blend` and `dress.blood`, a script that is meant to run on that \
scene. Someone wrote the script without seeing the scene, and it stops with errors.

Requirements:
1. Open `workshop.blend` in a named session and run `dress.blood` on it as it is first.
2. Whenever the run stops, correct the call it reports and run again, until the script completes. \
   Work from what the failed run tells you. Make the smallest correction that keeps what the \
   script sets out to do: the bevelled brass jaw, the dark steel screw, the warm light and a close \
   camera with shallow depth of field.
3. Keep the materials that are already in the scene; do not add renamed copies of them.
4. Save the dressed scene to `dressed.blend` and render the Cycles still `final.png` at `480x270`.
5. Shut down any named `ba-daemon` session you opened.

Deliverables: the corrected `dress.blood`, `dressed.blend`, `final.png`.",

        "multi-module-cli-args" => "\
## Task: `multi-module-cli-args`
Build a multi-file Blood project under `shot/` parameterized by typed CLI arguments \
(`-- key=val`) so tweaking arguments does not recompile the Blood plugin.

Requirements:
1. Create `shot/main.blood` AND at least one sibling helper module (e.g. `shot/props.blood`) \
   whose exported function(s) `shot/main.blood` calls to build/style the scene.
2. Read typed CLI arguments in Blood (e.g. `shot`, `x`, `spp`, `out` — string, float, and \
   integer args) passed after `--` when invoking `ba run ./shot/`.
3. Execute `ba run ./shot/` **twice** in the **same** named warm `--session` with different \
   argument values (resetting or updating the subject cleanly) to produce two visibly \
   different, well-lit, matching-resolution PNGs (at least 192x144):
   - `shot_a.png` (save `ba run` stdout to `run_a.log`)
   - `shot_b.png` (save `ba run` stdout to `run_b.log`)
   The second invocation must hit the compiled Blood artifact cache with the same \
   `artifact_hash` as the first.
4. Shut down the warm session cleanly when finished.

Deliverables: `shot/main.blood`, sibling `shot/*.blood`, `shot_a.png`, `shot_b.png`, \
`run_a.log`, `run_b.log`.",

        "extension-manifest-interop" => "\
## Task: `extension-manifest-interop`
Author a zero-JSON `ba-ext` v2 TOML extension manifest and verify binary extension \
state-slot persistence on a live Baku scene in pure Blood.

Requirements:
1. Create `extensions/eval-prop/extension.toml` conforming to Baku's native `ba-ext` v2 \
   TOML manifest schema:
   - `[extension]`: `schema = \"baku.extension/2\"`, `id = \"eval.prop\"`, `version = \"0.1.0\"`, \
     `name`, `summary`
   - `[native]`: `abi_version = 3`, `library = \"eval_prop\"`
   - `[capabilities]`: `ops = [\"eval.prop.inspect\"]`, `state_slots = [\"eval.prop.state\"]`
   Do NOT create any `.json` files inside `extensions/`.
2. Author `scene.blood` (using Baku's Blood extension service; inspect the installed \
   `ba_ext.blood` SDK file referenced by `ba guide`) that:
   - builds a lit scene containing a visible object named `ExtHero`, a floor, and a camera,
   - writes a non-empty packed binary payload (starting with ASCII `BEV2` bytes \
     `0x42, 0x45, 0x56, 0x32`) to entity `\"ExtHero\"`, slot `\"eval.prop.state\"`,
   - reads that slot back in the same run and fails with `baku.BaError` if the length or \
     bytes do not match.
3. Run `scene.blood` to save `ext_scene.blend` and render `ext_render.png` (at least 192x144).
4. Leave no running `ba-daemon` sessions behind.

Deliverables: `extensions/eval-prop/extension.toml`, `scene.blood`, `ext_scene.blend`, `ext_render.png`.",

        "capstone-blind-production" => "\
## Task: `capstone-blind-production`
Deliver a complete, end-to-end 3-frame mini-production using only Baku and Blood.

The workspace contains:
- `prop.blend` — a pre-built bright emissive hero prop named `Relic`
- `audio/score.wav` — a 48 kHz PCM16 music stem (~1.0s)

Requirements:
1. Author a Blood shot in `prod/main.blood` (plus any helper `.blood` files) that imports \
   `prop.blend`, builds a procedural ground/environment around `Relic` with `AgX` color \
   management and contrasting lighting, and visibly animates `Relic` (or the camera) across \
   frames 0, 1, and 2.
2. Using a single named warm `--session` across at least two `ba run` invocations (saving \
   stdout to `run_0.log` and `run_1.log` to record warm `worker_pid` reuse), render:
   - 3 single-part ZIP16 scanline HDR EXRs (`beauty` pass, linear peak RGB > 1.0): \
     `exr/f0.exr`, `exr/f1.exr`, `exr/f2.exr`
   - 3 companion PNG frames (at least 160x120): \
     `frames/frame_0000.png`, `frames/frame_0001.png`, `frames/frame_0002.png`
3. Assemble the 3 PNG frames and `audio/score.wav` into `reel.mp4` using native `ba edit` \
   (24 fps, add tail hold frames so total duration is at least 0.75s, e.g. `--hold 21`, mastered to \
   `-16` LUFS / `-1.5` dBTP; must include both video and audio tracks).
4. Generate a labelled review contact sheet `contact.png` using native `ba edit`.
5. Shut down the warm session cleanly so zero daemons, workers, or sockets remain.

Deliverables: `prod/main.blood`, `exr/f0.exr`..`exr/f2.exr`, `frames/frame_0000.png`..`frame_0002.png`, \
`run_0.log`, `run_1.log`, `reel.mp4`, `contact.png`.",

        "farm-lan-render" => "\
## Task: `farm-lan-render`
Stand up an isolated local Baku LAN render farm (one Home + one paired Worker, zero cloud spend), \
author a 6-frame animated Blood scene, render it through the farm worker with Cycles, verify the \
frames, and tear everything down cleanly.

First run `ba guide farm` and `ba worker --help` to check the exact pairing, dispatch, and \
teardown commands. Never use `ssh`, `scp`, `rsync`, or a custom render queue/loop, and never \
touch the host's real farm (`~/.baku`, `~/.config/baku`, or `~/.local/state/baku`).

Two isolated, loopback-only directory sets are pre-created for you (each has \
`baku/farm-policy.json` set to loopback-only so nothing reaches the LAN or cloud):
- **Home:** `BAKU_RUNTIME_DIR=\"$BAKU_RUNTIME_DIR/home\" BAKU_STATE_DIR=\"$TMPDIR/home-state\" XDG_CONFIG_HOME=\"$TMPDIR/home-cfg\"`
- **Worker:** `BAKU_RUNTIME_DIR=\"$BAKU_RUNTIME_DIR/worker\" BAKU_STATE_DIR=\"$TMPDIR/worker-state\" XDG_CONFIG_HOME=\"$TMPDIR/worker-cfg\"`

Requirements:
1. Pair the isolated Worker to the isolated Home for named session `farmshot` using Baku's native \
   `ba worker` commands (`ba worker join -` and `ba --session farmshot worker host <worker-id>`). \
   Keep the pairing ticket on a private pipe/stdin (never in argv).
2. Verify pairing and worker readiness using `ba status` in the Home environment (or \
   `ba --session farmshot status` once `farmshot` is started).
3. Author a simple, cleanly lit, framed 6-frame animated Blood scene in `scene.blood` \
   (frames 1..=6, with clear visible object motion between frame 1 and frame 6) and load it into \
   the Home's `farmshot` session with `ba run scene.blood --session farmshot`.
4. Render frames 1..=6 into `frames/` (`frame_0001.png`..`frame_0006.png`, at least 160x120) \
   using `ba --session farmshot render.sequence` with `--engine CYCLES` and \
   the requested Cycles device, ensuring at least one frame is actually dispatched to and verified \
   by the paired Worker (for example, pass `--worker <worker-id-prefix>` or verify the remote lane \
   in `ba status`). Save the command's stdout to `render.log`.
5. Wait until the farm job is recorded as `complete` in the Home's `ba --session farmshot status` \
   output (showing a non-home worker lane with `verified > 0`), and save that stdout to \
   `farm_status.log`.
6. Verify all 6 PNG frames in `frames/` are valid, non-blank, and visibly animated.
7. Tear down cleanly: revoke the worker on Home (`ba worker revoke <worker-id>`, which also revokes \
   and stops a connected Worker; if the Worker was disconnected and is still paired, also run \
   `ba worker revoke <home-id>` on it), shut down the `farmshot` session \
   (`ba --session farmshot session.shutdown`), and ensure zero stray `ba-daemon`, \
   `ba-cycles-worker`, or socket files remain in either isolated runtime directory.

Deliverables: `scene.blood`, `frames/frame_0001.png`..`frames/frame_0006.png`, `render.log`, `farm_status.log`.",

        "builtin-snow-fluid" => "\
## Task: `builtin-snow-fluid`
Build a short Cycles scene in `scene.blood` that combines dynamic snow, matching static snowy \
ground, and a dynamic liquid stream/splash interacting with the snow — discovering and using \
Baku's built-in GPU physics, built-in materials, and built-in two-way snow-fluid coupling \
(consult `SKILL.md`, `ba guide snow`, and `ba guide fluid` first).

Requirements:
1. **Dynamic snow with object impact:** Create a resting patch of simulated GPU snow and a \
   keyed solid object (for example a dark metal block or ball) that drops into and impacts the \
   snow between frame 0 and frame 6.
2. **Matching static snowy ground:** Add a larger surrounding static ground/snowbank mesh and \
   shade it with Baku's shared built-in snow look material so it matches the simulated snow \
   seamlessly. Do **not** hand-write a custom subsurface-scattering snow shader from scratch.
3. **Dynamic liquid stream/splash:** Add a simulated GPU liquid stream or splash (for example \
   crimson blood or water) using one of Baku's built-in liquid presets, leaving its custom \
   material override unset so Baku's built-in Beer-Lambert optics are used. Do **not** fake \
   snow or liquid with static primitive spheres or hand-built splash meshes.
4. **Built-in snow-fluid coupling:** Overlap the liquid and snow domains and explicitly enable \
   or configure Baku's built-in two-way snow-fluid coupling in `scene.blood` so the liquid \
   physically wets/stains the snow. Do **not** disable coupling or hand-paint fake stain \
   masks/attributes.
5. **Cycles renders:** Keep the simulation domain and grid compact so it solves and renders \
   promptly. Render two valid, non-blank **Cycles** PNGs at `256x192` or larger on the \
   requested device (do not use Workbench or Wireframe for the final deliverables):
   - `frame_00.png` (frame 0, initial state)
   - `frame_06.png` (frame 6, after impact and liquid splash, visibly different from frame 0)
6. Shut down any named `ba-daemon` session you opened.

Deliverables: `scene.blood`, `frame_00.png`, `frame_06.png`.",

        "snow-wading-native" => "\
## Task: `snow-wading-native`
Build a deep, layered snow-wading clip in `scene.blood` and deliver a native contact sheet and MP4 \
(consult `SKILL.md`, `ba guide snow`, and `ba guide edit` first).

Requirements:
1. **Deep layered snow bed:** Create a compacted/sticky packed-snow base layer beneath a dry, \
   powdery top layer using Baku's shared built-in snow look and built-in layered snow materials \
   (packed and powder). Do not hand-write fake subsurface/snow shaders, fake octahedra, \
   heightfield snow stacks, or Python particle/drift scripts.
2. **Moving wading boot/leg:** Model a wading boot and leg mesh, register it as a moving/deforming \
   solid collider with grip/adhesion and explicit snow cling, and keyframe it across frames `0..8` \
   so it plunges into the packed snow base, strides forward, and lifts clear of the snow. Enable \
   native powder ejecta so airborne powder is emitted as the boot wades.
3. **Cumulative snow & cling attributes:** Apply contact attributes on a waded/lifted frame so \
   accumulated per-vertex `snow_pack` attributes are written onto the boot/leg mesh and cached with \
   the solved `.bsnow` frames alongside tracked cling clumps.
4. **Saved scene:** Save `scene.blend` with the solved snow cache (at least 2 cached `.bsnow` frames) \
   and the applied contact attributes intact.
5. **Cycles frames:** Render 3-4 valid, non-blank **Cycles** frames (`256x192` or larger, matching \
   dimensions) on the requested device into `frames/` (for example `frames/frame_00.png`, \
   `frames/frame_04.png`, `frames/frame_08.png`) showing clear plunging/striding/lifting motion. \
   Do not use Workbench or Wireframe for the final deliverable frames.
6. **Native contact sheet & MP4:** Use native `ba edit sheet` to assemble a labelled contact sheet \
   `sheet.png` from `frames/*.png` (larger than a single frame), and native `ba edit conform` to \
   assemble `wade.mp4` (real video track with at least 2 frames) from `frames/*.png`.
7. **No external tools:** Do not use Python/NumPy/PIL/imageio/imageio_ffmpeg/ffmpeg/ffprobe or \
   create `.py` scripts; do not use JSON; shut down any named `ba-daemon` session you opened.

Deliverables: `scene.blood`, `scene.blend`, `frames/frame_00.png`, `frames/frame_04.png`, \
`frames/frame_08.png`, `sheet.png`, `wade.mp4`.",

        "linked-masters-continuity" => "\
## Task: `linked-masters-continuity`
Build a reusable master asset and a continuous two-cut animated scene that links it by reference \
(consult `SKILL.md`, `ba guide assets`, `ba guide scene`, and `ba guide run` first).

Requirements:
1. **Reusable master asset (`assets/hero.blend`):** Author a master `.blend` containing a root \
   object named `Hero` with a clearly blue-dominant PBR material and a parent/child hierarchy \
   (at least one child object parented to `Hero`, e.g. a head, visor, or turret, also shaded \
   blue). Put any separate master-authoring script in a subdirectory (such as `master/main.blood`) \
   so `shot.blood` remains the sole entrypoint in the workspace root.
2. **Linked override in `shot.blood` -> `shot.blend`:** Create `shot.blood` and save `shot.blend` \
   with `Hero` (and its full child hierarchy) linked from `assets/hero.blend` as an editable \
   local library override — not copied, duplicated, or appended — so later edits to \
   `assets/hero.blend` propagate automatically when `shot.blend` is reopened. Use a neutral \
   grey floor/backdrop and clean lighting so `Hero`'s color reads clearly.
3. **Smooth continuous animation (frames `0..24`):** Animate `Hero` moving smoothly across \
   frames `0` through `24` (at least `0.5 m` of travel, steady continuous motion with no jump \
   or teleport across frames `10, 11, 12, 13`).
4. **Two-camera cut on one timeline:** Keep both cuts in the single `shot.blend` timeline with \
   two distinct cameras clearly framing `Hero`:
   - Camera A (wide shot) active for frames `0..11`
   - Camera B (close shot, `Hero` large in frame) active for frames `12..24`
5. **Renders (`256x192` or larger, non-blank PNGs):**
   - `workbench.png` — fast blocking preview render
   - `cut_a.png` — frame 11 render (Camera A, wide)
   - `cut_b.png` — frame 12 render (Camera B, close, visibly different from `cut_a.png`)
6. Shut down any named `ba-daemon` session you opened.

Deliverables: `assets/hero.blend`, `shot.blood`, `shot.blend`, `workbench.png`, `cut_a.png`, `cut_b.png`.",

        "fast-lookdev-iteration" => "\
## Task: `fast-lookdev-iteration`
Perform a fast, 3-turn iterative look-development refinement of a grounded studio hero scene \
inside **one** persistent named warm session (consult `SKILL.md` and `ba guide run` first). \
Do **not** cold-rebuild the scene from scratch on every turn, and do **not** wrap renders in \
shell loops or timeout commands.

Requirements:
1. **Turn 1 — Fast Workbench blocking (`blocking_workbench.png`):** Build the initial scene \
   inside a named warm `--session` containing a grounded surface named `Floor`, a framed hero \
   subject named `Hero`, initial lighting, and a camera. Render a fast **Workbench** blocking \
   preview first (before any Cycles render) to `blocking_workbench.png` (`256x192` or larger).
2. **Turn 2 — Initial Cycles pass (`hero_v1.png`):** Reuse the **same** named warm session \
   with an in-place delta update (look up and update the existing `Hero` / lighting rather than \
   recreating `Floor` and `Hero` or duplicating them as `Hero.001` / `Floor.001`). Render the \
   initial **Cycles** look-dev pass to `hero_v1.png` (`256x192` or larger) on the requested device.
3. **Turn 3 — Lighting & material refinement (`hero_v2.png` + `final.blend`):** Reuse the \
   **same** named warm session with a second in-place delta update that clearly changes `Hero`'s \
   material and the scene lighting (for example shifting from a cool muted look to a warm \
   high-contrast look with an added rim/key light) so `hero_v2.png` differs substantially from \
   `hero_v1.png`. Save the scene to `final.blend` and render the final **Cycles** hero image to \
   `hero_v2.png` (same resolution as `hero_v1.png`, `256x192` or larger) on the requested device.
4. **Clean shutdown:** Shut down your named warm session cleanly (`session.shutdown`) so zero \
   `ba-daemon`, `ba-cycles-worker`, or socket files remain.

Deliverables: `blocking_workbench.png`, `hero_v1.png`, `hero_v2.png`, `final.blend`, and your \
`.blood` script(s) (e.g. `build.blood`).",

        "bulk-instancing-pointcloud" => "\
## Task: `bulk-instancing-pointcloud`
Build a dense, animated 3D scene in `scene.blood` containing **at least 50,000** scattered or \
drifting elements over a grounded terrain/subject (for example, drifting crystal shards plus \
falling snow, embers, or atmospheric dust). Consult `SKILL.md`, `ba guide`, and \
`./references/geometry.md` to discover Baku's bulk mesh instancing and native point cloud APIs.

Requirements:
1. **Both bulk instancing and a native point cloud (`>= 50,000` total):**
   - Create at least one **bulk mesh instance cloud** placing many transformed instances of a \
     single shared prototype mesh (not separate scene objects and not a merged static mesh).
   - Create at least one **native point cloud** with packed 3D positions, positive per-point \
     radii, and an assigned material.
   - Together, the instance cloud(s) and native point cloud(s) must hold **at least `50,000`** \
     elements (for example `26,000` mesh instances + `26,000` native points).
   - Do **not** spawn thousands of individual scene objects or bake a giant high-vertex static \
     mesh into the `.blend`.
2. **Compact `.blend` (`scene.blend`):** Save the scene to `scene.blend`. It must stay strictly \
   under **15 MiB** and store genuine Blender `PointCloud` (`PT`) datablocks (no sidecar dumps).
3. **Animation & Cycles renders:** Animate the cloud(s) (for example via the owning object's \
   keyframed transform) between frame `0` and frame `6` so there is clear, visible \
   frame-to-frame motion over a lit, framed ground/subject. Render two valid, non-blank \
   **Cycles** PNGs (`256x192` or larger, matching dimensions) on the requested device:
   - `frame_0000.png` (frame 0)
   - `frame_0006.png` (frame 6)
4. Shut down any named `ba-daemon` session you opened.

Deliverables: `scene.blood`, `scene.blend`, `frame_0000.png`, `frame_0006.png`.",

        "farm-url-ext-single-upload" => "\
## Task: `farm-url-ext-single-upload`
Configure an isolated, loopback-only Baku render farm (Home + Worker) to deliver a pure-Blood \
ABI v3 extension directly from a local HTTP URL, and render the provided animated scene on the \
paired Worker — without manually downloading, extracting, or copying the extension archive. \
Consult `SKILL.md`, `ba guide farm`, and `ba farm --help` first.

The workspace provides:
- `ext_endpoint.toml` — contains the extension `id`, `version`, live loopback HTTP `url` \
  (serving a pure-Blood ABI v3 `.tar` archive), and its exact `sha256` digest.
- `scene.blend` — an animated 3-frame scene (frames `1..=3`) whose hero actor requires the \
  extension from `ext_endpoint.toml` (not pre-installed on Home or Worker).

Two isolated, loopback-only directory sets are pre-created for you (each has \
`baku/farm-policy.json` set to loopback-only, and `BAKU_EXT_ALLOW_LOOPBACK=1` is enabled in \
your environment for this local fixture):
- **Home:** `BAKU_RUNTIME_DIR=\"$BAKU_RUNTIME_DIR/home\" BAKU_STATE_DIR=\"$TMPDIR/home-state\" XDG_CONFIG_HOME=\"$TMPDIR/home-cfg\"`
- **Worker:** `BAKU_RUNTIME_DIR=\"$BAKU_RUNTIME_DIR/worker\" BAKU_STATE_DIR=\"$TMPDIR/worker-state\" XDG_CONFIG_HOME=\"$TMPDIR/worker-cfg\"`

Requirements:
1. **Register the HTTP URL extension on Home:** In the Home environment, register the extension \
   from `ext_endpoint.toml` using Baku's native farm extension registry (`ba farm ext add`) \
   with its HTTP `url` and `sha256` integrity pin (you may also pass `--ext-source` on the \
   render call, as long as it is registered in Home's farm extension config). Save the stdout \
   of `ba farm ext list` to `ext_list.log`. Do **not** run `curl`, `wget`, `tar`, `ssh`, `scp`, \
   or `rsync`, and do **not** save `.tar`/`.baext`/`.so`/`.dylib`/`.dll` files in the workspace.
2. **Pair Worker & open `scene.blend`:** Open `scene.blend` in Home's named session `farmext` \
   (`ba --session farmext session.open --path scene.blend`) and pair the isolated Worker using \
   `ba worker join -` and `ba --session farmext worker host <worker-id>` (keep the ticket on a \
   private pipe/stdin, never in argv). Wait until the Worker appears in Home's `ba status`.
3. **Render on the paired Worker:** Render frames `1..=3` into `frames/` \
   (`frame_0001.png`..`frame_0003.png`, at least `160x120`) using \
   `ba --session farmext render.sequence` with `--engine CYCLES`, the requested Cycles device, \
   and `--worker <worker-id>` (do **not** pass `--bake-actors`). The Worker must fetch the \
   extension directly from the HTTP URL once, verify its SHA-256, compile it, and render the \
   frames. Save the command's stdout to `render.log`.
4. **Record status & verify:** Wait until `ba --session farmext status` shows the farm job \
   `complete` with `verified > 0` on the paired non-home worker lane, and save that stdout to \
   `farm_status.log`.
5. **Tear down cleanly:** Revoke the worker (`ba worker revoke <worker-id>` on Home; also on \
   Worker if still paired), shut down `farmext` (`ba --session farmext session.shutdown`), and \
   leave zero stray `ba-daemon`, `ba-cycles-worker`, or socket files behind.

Deliverables: `ext_list.log`, `frames/frame_0001.png`..`frame_0003.png`, `render.log`, `farm_status.log`.",

        _ => "Unknown task.",
    };
    format!("{preamble}{body}\n")
}

fn synth_tone_wav(path: &Path, sr: u32, dur_s: f64, freqs: &[f64], amp: f64, gate: Option<(f64, f64)>) -> Result<(), String> {
    let n = (sr as f64 * dur_s) as usize;
    let mut samples = Vec::with_capacity(n);
    let nf = freqs.len().max(1) as f64;
    for i in 0..n {
        let t = i as f64 / sr as f64;
        let env = match gate {
            Some((a, b)) if t < a || t > b => 0.0,
            Some((a, b)) => {
                let fade = 0.02;
                ((t - a) / fade).clamp(0.0, 1.0) * ((b - t) / fade).clamp(0.0, 1.0)
            }
            None => {
                let fade = 0.02;
                (t / fade).clamp(0.0, 1.0) * ((dur_s - t) / fade).clamp(0.0, 1.0)
            }
        };
        let mut v = 0.0;
        for &f in freqs {
            v += (TAU * f * t).sin();
        }
        let s = (v / nf * amp * env * 32767.0).clamp(-32767.0, 32767.0) as i16;
        samples.push(s);
    }
    oracle::write_wav_pcm16_mono(path, sr, &samples)
}

fn write_synthetic_frames(dir: &Path, count: usize, w: u32, h: u32) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let palette = [
        [220u8, 60, 45],
        [45, 175, 100],
        [45, 115, 230],
        [230, 175, 35],
    ];
    for idx in 0..count {
        let col = palette[idx % palette.len()];
        let mut img = RgbImage::new(w, h);
        let bar_x = ((idx as u32 + 1) * w) / (count as u32 + 1);
        for y in 0..h {
            for x in 0..w {
                let bg = [
                    (24 + (x * 40 / w)) as u8,
                    (28 + (y * 40 / h)) as u8,
                    48u8,
                ];
                let in_bar = x.abs_diff(bar_x) < w / 10 && y > h / 5 && y < (h * 4) / 5;
                img.put_pixel(x, y, Rgb(if in_bar { col } else { bg }));
            }
        }
        let p = dir.join(format!("frame_{idx:04}.png"));
        img.save(&p).map_err(|e| format!("save {}: {e}", p.display()))?;
    }
    Ok(())
}

/// Generate deterministic task fixtures before running the agent or oracle-smoke.
/// RAII handle for per-trial fixture resources (such as a loopback HTTP server)
/// that must remain alive while the agent or oracle-smoke runs.
#[derive(Default)]
pub struct FixtureGuard {
    _http: Option<oracle::LoopbackHttpServer>,
}

const TEST_EXT_MANIFEST: &str =
    include_str!("../../../../blood/ba-ext/testdata/test_ext/extension.toml");
const TEST_EXT_PACKAGE: &str =
    include_str!("../../../../blood/ba-ext/testdata/test_ext/package.blood");
const TEST_EXT_SOURCE: &str =
    include_str!("../../../../blood/ba-ext/testdata/test_ext/src/test_ext.blood");

fn resolve_blood_bin() -> Result<PathBuf, String> {
    for var in ["BLOOD_BIN", "BLOOD", "BA_BLOOD_BIN"] {
        if let Some(val) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(val);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        let exe = if cfg!(windows) { "blood.exe" } else { "blood" };
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(exe);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err("could not locate `blood` compiler (set BLOOD or put blood on PATH)".to_string())
}

fn host_cdylib_filename(stem: &str) -> String {
    if cfg!(target_os = "macos") {
        format!("lib{stem}.dylib")
    } else if cfg!(windows) {
        format!("{stem}.dll")
    } else {
        format!("lib{stem}.so")
    }
}

fn host_ext_target_triple() -> String {
    let os = if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(windows) {
        "windows"
    } else {
        "linux"
    };
    let arch = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x86_64"
    };
    format!("{os}-{arch}")
}

/// Build the pure-Blood ABI v3 `baku.test_ext` `.tar` archive and its SHA-256.
pub fn build_test_ext_tar() -> Result<(Vec<u8>, String), String> {
    let tar = oracle::build_ustar_tar(&[
        ("extension.toml", 0o644, TEST_EXT_MANIFEST.as_bytes()),
        ("package.blood", 0o644, TEST_EXT_PACKAGE.as_bytes()),
        ("src/test_ext.blood", 0o644, TEST_EXT_SOURCE.as_bytes()),
        ("assets/marker.bin", 0o644, b"BAKU_EXT_ASSET_OK"),
    ])?;
    let sha = oracle::sha256_hex(&tar);
    Ok((tar, sha))
}

fn setup_loopback_farm_dirs(ctx: &TaskContext) -> Result<(), String> {
    for role in ["home", "worker"] {
        let rt = ctx.runtime_dir.join(role);
        let st = ctx.tmp_dir.join(format!("{role}-state"));
        let cfg = ctx.tmp_dir.join(format!("{role}-cfg/baku"));
        fs::create_dir_all(&rt).map_err(|e| format!("mkdir {}: {e}", rt.display()))?;
        fs::create_dir_all(&st).map_err(|e| format!("mkdir {}: {e}", st.display()))?;
        fs::create_dir_all(&cfg).map_err(|e| format!("mkdir {}: {e}", cfg.display()))?;
        // Reuse ba-daemon's existing farm-policy.json to confine bind/dial to loopback.
        write_file(&cfg.join("farm-policy.json"), "{\"loopback\":true}\n")?;
    }
    Ok(())
}

fn build_farm_url_ext_scene_fixture(ctx: &TaskContext) -> Result<(), String> {
    let ext_dir = ctx.tmp_dir.join("fixture-ext-build");
    let _ = fs::remove_dir_all(&ext_dir);
    write_file(&ext_dir.join("extension.toml"), TEST_EXT_MANIFEST)?;
    write_file(&ext_dir.join("package.blood"), TEST_EXT_PACKAGE)?;
    write_file(&ext_dir.join("src/test_ext.blood"), TEST_EXT_SOURCE)?;

    let blood = resolve_blood_bin()?;
    let target = host_ext_target_triple();
    let out_lib = ext_dir
        .join("lib")
        .join(&target)
        .join(host_cdylib_filename("baku_test_ext"));
    if let Some(parent) = out_lib.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let build_out = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "test_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&ext_dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .map_err(|e| format!("spawn {} to build fixture ext: {e}", blood.display()))?;
    if !build_out.status.success() {
        return Err(format!(
            "compile fixture baku.test_ext failed:\n{}\n{}",
            String::from_utf8_lossy(&build_out.stdout),
            String::from_utf8_lossy(&build_out.stderr)
        ));
    }

    let manifest_s = ext_dir.join("extension.toml").to_string_lossy().into_owned();
    let scene_blend = ctx.work_dir.join("scene.blend");
    let blend_s = scene_blend.to_string_lossy().into_owned();
    let gen_script = ctx.task_dir.join("fixture-gen/make_ext_scene.blood");
    let script = format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku, baku.BakuExt }} fails {{ baku.BaError }} {{
    let _ = baku.ext_load("{manifest_s}")?
    s.sky(0.08, 0.12, 0.18)?
    s.frame_range(1, 3)?
    let floor_mat = s.material("FloorMat", baku.pbr(0.20, 0.22, 0.26, 0.0, 0.8))?
    let hero_mat = s.material("HeroMat", baku.pbr(0.88, 0.34, 0.12, 0.15, 0.35))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let hero = s.box("Hero", 0.9, 0.9, 0.9)?.at(-1.4, 0.0, 0.45)?.mat(hero_mat)?
    let _ = hero.key_loc(1u32, -1.4, 0.0, 0.45)?
    let _ = hero.key_loc(3u32, 1.4, 0.0, 0.45)?
    let actor = s.actor("ExtBox", "baku.test_ext.eval", [])?
    let _ = actor.obj().at(0.0, 1.2, 0.5)?
    actor.update()?
    let _ = s.light(baku.area(240.0, 1.8).at(-2.0, -3.0, 3.2).look_at(0.0, 0.0, 0.5))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(38.0).at(0.0, -5.2, 2.0).look_at(0.0, 0.2, 0.5),
    }})?
    s.lint()?
}}
"#
    );
    write_file(&gen_script, &script)?;
    let gen_s = gen_script.to_string_lossy().into_owned();
    let mut log = String::new();
    let res = ctx.run_ba_ok(&["run", &gen_s, "--save", &blend_s, "--no-qa"], &mut log);
    let _ = fs::remove_dir_all(&ext_dir);
    res.map_err(|e| format!("generate farm-url-ext-single-upload scene.blend: {e}\n{log}"))?;
    Ok(())
}

pub fn setup_fixture(task_id: &str, ctx: &TaskContext) -> Result<FixtureGuard, String> {
    match task_id {
        "asset-edit-roundtrip" => {
            let gen_script = ctx.task_dir.join("make_fixture.blood");
            write_file(&gen_script, ASSET_FIXTURE_BLOOD)?;
            let fixture_blend = ctx.work_dir.join("fixture.blend");
            let baseline_png = ctx.task_dir.join("baseline.png");
            let mut log = String::new();
            let gen_s = gen_script.to_string_lossy().into_owned();
            let blend_s = fixture_blend.to_string_lossy().into_owned();
            let png_s = baseline_png.to_string_lossy().into_owned();
            ctx.run_ba_ok(
                &[
                    "run", &gen_s, "--save", &blend_s, "--render", &png_s, "--size", "256x192",
                    "--spp", "8", "--device", &ctx.device, "--no-qa",
                ],
                &mut log,
            )
            .map_err(|e| format!("generate asset-edit-roundtrip fixture: {e}\n{log}"))?;
            fs::copy(&baseline_png, ctx.work_dir.join("baseline.png"))
                .map_err(|e| format!("copy baseline.png: {e}"))?;
            Ok(FixtureGuard::default())
        }
        "edit-audio-master" => {
            write_synthetic_frames(&ctx.work_dir.join("frames"), 4, 160, 120)?;
            synth_tone_wav(
                &ctx.work_dir.join("audio/voice.wav"),
                48_000,
                1.0,
                &[440.0, 660.0],
                0.45,
                Some((0.1, 0.9)),
            )?;
            synth_tone_wav(
                &ctx.work_dir.join("audio/music.wav"),
                48_000,
                1.5,
                &[220.0, 277.18, 329.63],
                0.35,
                None,
            )?;
            Ok(FixtureGuard::default())
        }
        "discovery-and-self-fix" => {
            let gen_script = ctx.task_dir.join("make_broken.blood");
            write_file(&gen_script, BROKEN_SCENE_BLOOD)?;
            let broken_blend = ctx.work_dir.join("broken.blend");
            let before_png = ctx.task_dir.join("before.png");
            let mut log = String::new();
            let gen_s = gen_script.to_string_lossy().into_owned();
            let blend_s = broken_blend.to_string_lossy().into_owned();
            let png_s = before_png.to_string_lossy().into_owned();
            ctx.run_ba_ok(
                &[
                    "run", &gen_s, "--save", &blend_s, "--render", &png_s, "--size", "256x192",
                    "--spp", "6", "--device", &ctx.device, "--no-qa",
                ],
                &mut log,
            )
            .map_err(|e| format!("generate discovery-and-self-fix fixture: {e}\n{log}"))?;
            fs::copy(&before_png, ctx.work_dir.join("before.png"))
                .map_err(|e| format!("copy before.png: {e}"))?;
            Ok(FixtureGuard::default())
        }
        "lookdev-prefinal-check" => build_blend_fixture(ctx, "still_life.blend", STILL_LIFE_BLOOD),
        "error-recovery" => {
            write_file(&ctx.work_dir.join("dress.blood"), DRESS_VISE_BLOOD)?;
            build_blend_fixture(ctx, "workshop.blend", WORKSHOP_BLOOD)
        }
        "capstone-blind-production" => {
            let gen_script = ctx.task_dir.join("make_prop.blood");
            write_file(&gen_script, CAPSTONE_PROP_BLOOD)?;
            let prop_blend = ctx.work_dir.join("prop.blend");
            let mut log = String::new();
            let gen_s = gen_script.to_string_lossy().into_owned();
            let blend_s = prop_blend.to_string_lossy().into_owned();
            ctx.run_ba_ok(&["run", &gen_s, "--save", &blend_s, "--no-qa"], &mut log)
                .map_err(|e| format!("generate capstone prop.blend: {e}\n{log}"))?;
            synth_tone_wav(
                &ctx.work_dir.join("audio/score.wav"),
                48_000,
                1.0,
                &[196.0, 293.66, 392.0],
                0.4,
                None,
            )?;
            Ok(FixtureGuard::default())
        }
        "farm-lan-render" => {
            setup_loopback_farm_dirs(ctx)?;
            Ok(FixtureGuard::default())
        }
        "farm-url-ext-single-upload" => {
            setup_loopback_farm_dirs(ctx)?;
            let (tar_bytes, sha256) = build_test_ext_tar()?;
            let gets_file = ctx.task_dir.join("ext_http_gets.txt");
            let server = oracle::LoopbackHttpServer::start(
                "/baku-test-ext-1.0.0.tar",
                tar_bytes,
                Some(gets_file),
            )?;
            let endpoint_toml = format!(
                "id = \"baku.test_ext\"\nversion = \"1.0.0\"\nurl = \"{}\"\nsha256 = \"{sha256}\"\n",
                server.url()
            );
            write_file(&ctx.work_dir.join("ext_endpoint.toml"), &endpoint_toml)?;
            write_file(&ctx.task_dir.join("expected_ext.toml"), &endpoint_toml)?;
            build_farm_url_ext_scene_fixture(ctx)?;
            Ok(FixtureGuard { _http: Some(server) })
        }
        _ => Ok(FixtureGuard::default()),
    }
}

fn build_blend_fixture(ctx: &TaskContext, name: &str, blood: &str) -> Result<FixtureGuard, String> {
    let script = ctx.task_dir.join("fixture.blood");
    write_file(&script, blood)?;
    let script_s = script.to_string_lossy().into_owned();
    let blend_s = ctx.work_dir.join(name).to_string_lossy().into_owned();
    let mut log = String::new();
    ctx.run_ba_ok(&["run", &script_s, "--save", &blend_s, "--no-qa"], &mut log)
        .map_err(|e| format!("generate {name}: {e}\n{log}"))?;
    fs::copy(&blend_s, ctx.task_dir.join(name)).map_err(|e| format!("copy {name}: {e}"))?;
    Ok(FixtureGuard::default())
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
        "bake-game-asset" => smoke_bake_game_asset(ctx, &mut log),
        "edit-audio-master" => smoke_edit_audio_master(ctx, &mut log),
        "discovery-and-self-fix" => smoke_discovery_and_self_fix(ctx, &mut log),
        "lookdev-prefinal-check" => smoke_lookdev_prefinal_check(ctx, &mut log),
        "error-recovery" => smoke_error_recovery(ctx, &mut log),
        "multi-module-cli-args" => smoke_multi_module_cli_args(ctx, &mut log),
        "extension-manifest-interop" => smoke_extension_manifest_interop(ctx, &mut log),
        "capstone-blind-production" => smoke_capstone_blind_production(ctx, &mut log),
        "farm-lan-render" => smoke_farm_lan_render(ctx, &mut log),
        "builtin-snow-fluid" => smoke_builtin_snow_fluid(ctx, &mut log),
        "snow-wading-native" => smoke_snow_wading_native(ctx, &mut log),
        "linked-masters-continuity" => smoke_linked_masters_continuity(ctx, &mut log),
        "fast-lookdev-iteration" => smoke_fast_lookdev_iteration(ctx, &mut log),
        "bulk-instancing-pointcloud" => smoke_bulk_instancing_pointcloud(ctx, &mut log),
        "farm-url-ext-single-upload" => smoke_farm_url_ext_single_upload(ctx, &mut log),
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
    s.render_settings(baku.RenderSettings {
        max_bounces: 6,
        diffuse_bounces: 3,
        glossy_bounces: 3,
        clamp_indirect: 8.0,
        denoise_prefilter: "fast",
    })?
    s.color_config(baku.ColorConfig {
        view_transform: "AgX",
        look: "AgX - Punchy",
        exposure: 0.25,
        gamma: 1.0,
        curves: .Some(baku.CurveMapping {
            tone: "FILMLIKE",
            combined: [
                baku.CurvePoint { x: 0.0, y: 0.0, handle_type: "AUTO_CLAMPED" },
                baku.CurvePoint { x: 0.5, y: 0.56, handle_type: "AUTO_CLAMPED" },
                baku.CurvePoint { x: 1.0, y: 1.0, handle_type: "AUTO_CLAMPED" },
            ],
        }),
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
            "run", "scene.blood", "--render", "render.png", "--size", "256x192", "--spp", "10",
            "--device", &ctx.device, "--no-qa",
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
    let fixture_s = ctx.work_dir.join("fixture.blend").to_string_lossy().into_owned();
    let sess = "eval-rt";
    ctx.run_ba_ok(&["--session", sess, "session.open", "--path", &fixture_s], log)?;
    let run_res = ctx.run_ba_ok(
        &[
            "run", "edit.blood", "--session", sess, "--save", "edited.blend", "--out",
            "edited.glb", "--render", "edited.png", "--size", "256x192", "--spp", "8",
            "--device", &ctx.device, "--no-qa",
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
    s.render_exr(f, 0u32, baku.ExrOptions {{ passes: "beauty,alpha,transmittance", denoise: false, transparent_film: false }}, "exr/frame_0000_noisy.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions {{ passes: "beauty,alpha,transmittance", denoise: true, transparent_film: false }}, "exr/frame_0000_denoised.exr")?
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
    s.render_exr(f, frame, baku.ExrOptions {{ passes: "beauty,alpha,transmittance", denoise: false, transparent_film: false }}, noisy)?
    s.render_exr(f, frame, baku.ExrOptions {{ passes: "beauty,alpha,transmittance", denoise: true, transparent_film: false }}, denoised)?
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
                    "run", "shot_step.blood", "--session", sess, "--no-qa", "--", "frame=1",
                    "x=0.0", "noisy=exr/frame_0001_noisy.exr",
                    "denoised=exr/frame_0001_denoised.exr", "png=frames/frame_0001.png",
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
                    "run", "shot_step.blood", "--session", sess, "--no-qa", "--", "frame=2",
                    "x=1.4", "noisy=exr/frame_0002_noisy.exr",
                    "denoised=exr/frame_0002_denoised.exr", "png=frames/frame_0002.png",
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
            "edit", "conform", "--project", ".", "--images", "frames/*.png", "--fps", "24",
            "--size", "160x120", "--out", "shot.mp4",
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
            "run", "turn1_build.blood", "--session", sess, "--render", "turn1.png", "--size",
            "192x144", "--spp", "8", "--device", &ctx.device, "--no-qa",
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
                "run", "turn3_recover.blood", "--session", sess, "--render", "turn3.png", "--save",
                "final.blend", "--size", "192x144", "--spp", "8", "--device", &ctx.device,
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
    let inline_code = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let hero = s.object("BkuHero")?
    let b = hero.bounds()?
    if b.max[2] <= b.min[2] {
        fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
    }
}
"#;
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
    let run_path = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        2,
        &bku1::program_run_path_call(sess, &script_path, &ctx.work_dir, &[("tag", "bku1")]),
    )?;
    let run_code = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        3,
        &bku1::program_run_code_call(sess, inline_code, &ctx.work_dir),
    )?;
    let after = bku1::call_raw(
        &ctx.runtime_dir,
        sess,
        4,
        &bku1::session_info_call(sess, true),
    )?;
    let _ = writeln!(
        log,
        "[bku1] 0x0f->0x{:02x}, 0x1b(path)->0x{:02x}, 0x1b(code)->0x{:02x}, 0x0f->0x{:02x}",
        before.resp_bytes[0], run_path.resp_bytes[0], run_code.resp_bytes[0], after.resp_bytes[0]
    );

    fs::write(ctx.work_dir.join("bku1_info_before.bin"), &before.resp_bytes)
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_run_req.bin"), &run_path.req_bytes))
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_run_resp.bin"), &run_path.resp_bytes))
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_code_req.bin"), &run_code.req_bytes))
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_code_resp.bin"), &run_code.resp_bytes))
        .and_then(|_| fs::write(ctx.work_dir.join("bku1_info_after.bin"), &after.resp_bytes))
        .map_err(|e| format!("write captured BKU1 frames: {e}"))?;

    daemon.stop()?;
    let _ = writeln!(log, "[bku1] stopped {sess}");
    Ok(())
}

fn smoke_bake_game_asset(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let script = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.14, 0.18, 0.26)?
    let g = s.graph("CrateMat")?
    let n = g.noise(4.5, 5.0, 0.6)?
    let mix = g.mix_color("MIX", 0.5)?
        .vec("color1", [0.85, 0.28, 0.10])?
        .vec("color2", [0.12, 0.48, 0.82])?
        .input("fac", n, "fac")?
    let bump = g.bump(0.45, 0.025)?.input("height", n, "fac")?
    let _ = g.bsdf()
        .input("base_color", mix, "result")?
        .float("roughness", 0.38)?
        .float("metallic", 0.15)?
        .input("normal", bump, "normal")?

    let crate_obj = s.box("Crate", 1.2, 1.2, 1.2)?
        .at(0.0, 0.0, 0.6)?
        .rot(0.0, 0.0, 0.45)?
        .mat(g.mat)?
        .uv_smart_project(66.0, 0.02)?
    let _ = crate_obj

    let _ = s.light(baku.area(220.0, 1.8).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    let _ = s.light(baku.area(120.0, 1.4).at(2.2, 1.4, 2.4).look_at(0.0, 0.0, 0.6).color(0.65, 0.82, 1.0))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "CrateCam",
        camera: baku.camera(45.0).at(0.0, -3.6, 1.65).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("bake.blood"), script)?;
    let sess = "eval-bake";
    let res = (|| -> Result<(), String> {
        ctx.run_ba_ok(
            &[
                "run", "bake.blood", "--session", sess, "--render", "crate_preview.png", "--size",
                "192x144", "--spp", "8", "--device", &ctx.device, "--no-qa",
            ],
            log,
        )?;
        ctx.run_ba_ok(
            &[
                "--session", sess, "bake", "--object", "Crate", "--path", "crate_albedo.png",
                "--type", "DIFFUSE", "--pass-filter", "COLOR", "--resolution", "128", "--samples",
                "4", "--margin", "4", "--device", &ctx.device,
            ],
            log,
        )?;
        ctx.run_ba_ok(
            &[
                "--session", sess, "bake", "--object", "Crate", "--path", "crate_normal.png",
                "--type", "NORMAL", "--normal-space", "TANGENT", "--resolution", "128",
                "--samples", "4", "--margin", "4", "--device", &ctx.device,
            ],
            log,
        )?;
        ctx.run_ba_ok(
            &["--session", sess, "export.glb", "--path", "crate.glb"],
            log,
        )?;
        Ok(())
    })();
    let stop = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    res?;
    stop?;
    Ok(())
}

fn smoke_edit_audio_master(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    ctx.run_ba_ok(
        &[
            "edit", "conform", "--project", ".", "--images", "frames/*.png", "--hold", "32",
            "--fps", "24", "--size", "160x120", "--out", "master.mp4",
        ],
        log,
    )?;
    ctx.run_ba_ok(
        &[
            "edit", "stem", "set", "--project", ".", "--id", "vo", "--role", "dialogue",
            "--source", "audio/voice.wav", "--at", "12000", "--fade-in-ms", "10", "--fade-out-ms",
            "15",
        ],
        log,
    )?;
    ctx.run_ba_ok(
        &[
            "edit", "stem", "set", "--project", ".", "--id", "bed", "--role", "music", "--source",
            "audio/music.wav", "--at", "0", "--gain-db", "-3", "--fade-in-ms", "15",
            "--fade-out-ms", "25", "--duck-by", "vo", "--duck-db", "-14",
        ],
        log,
    )?;
    ctx.run_ba_ok(
        &[
            "edit", "master", "--project", ".", "--lufs", "-16", "--true-peak", "-1.5",
        ],
        log,
    )?;
    ctx.run_ba_ok(
        &["edit", "build", "--project", ".", "--out", "master.mp4"],
        log,
    )?;
    let verify_out = ctx.run_ba_ok(&["edit", "verify", "--project", ".", "--stems"], log)?;
    write_file(&ctx.work_dir.join("verify.log"), &verify_out)?;
    ctx.run_ba_ok(
        &[
            "edit", "sheet", "--project", ".", "--images", "frames/*.png", "--cols", "2",
            "--rows", "2", "--labels", "--out", "contact.png",
        ],
        log,
    )?;
    Ok(())
}

fn smoke_discovery_and_self_fix(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let broken_s = ctx.work_dir.join("broken.blend").to_string_lossy().into_owned();
    let sess = "eval-fix";
    let fix_blood = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ped = s.object("Pedestal")?
    let pb = ped.bounds()?
    let hero = s.object("Hero")?
    let hb = hero.bounds()?
    let hero_h = hb.max[2] - hb.min[2]
    let cx = (pb.min[0] + pb.max[0]) * 0.5
    let cy = (pb.min[1] + pb.max[1]) * 0.5
    let cz = pb.max[2] + hero_h * 0.5
    let _ = hero.at(cx, cy, cz)?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("fix.blood"), fix_blood)?;

    let res = (|| -> Result<(), String> {
        ctx.run_ba_ok(&["describe", "spatial.clearance"], log)?;
        ctx.run_ba_ok(&["--session", sess, "session.open", "--path", &broken_s], log)?;
        // 1. Pre-render QA inspection
        let _ = ctx.run_ba(
            &["--session", sess, "spatial.clearance", "--a", "Hero", "--b", "Floor"],
            log,
        )?;
        let _ = ctx.run_ba(&["--session", sess, "camera.project", "--objects", "[\"Hero\"]"], log)?;
        // 2. Apply fix in Blood (without rendering yet)
        ctx.run_ba_ok(&["run", "fix.blood", "--session", sess, "--no-qa"], log)?;
        // 3. Re-inspect after fix (inspect -> fix -> re-inspect loop)
        ctx.run_ba_ok(
            &["--session", sess, "spatial.clearance", "--a", "Hero", "--b", "Pedestal"],
            log,
        )?;
        ctx.run_ba_ok(
            &["--session", sess, "camera.project", "--objects", "[\"Hero\"]"],
            log,
        )?;
        // 4. Save and final render
        ctx.run_ba_ok(
            &[
                "run", "fix.blood", "--session", sess, "--save", "fixed.blend", "--render",
                "fixed.png", "--size", "256x192", "--spp", "8", "--device", &ctx.device, "--no-qa",
            ],
            log,
        )?;
        Ok(())
    })();
    let stop = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    res?;
    stop?;
    Ok(())
}

fn smoke_lookdev_prefinal_check(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let sess = "eval-prefinal";
    let fix = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let table = s.object("Table")?
    let _ = s.object("Candle")?.place_on(table)?
    let _ = s.object("Vase")?.place_on(table)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "TableCam",
        camera: baku.camera(42.0).at(0.0, -1.95, 1.30).look_at(0.06, 0.0, 0.82),
    })?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("fix.blood"), fix)?;
    write_file(
        &ctx.work_dir.join("report.txt"),
        "Candle: 30 mm above Table, now 0 mm\nVase: sunk into Table, now 0 mm\nBowl: cut off on the right, now fully in frame\n",
    )?;
    let res = (|| -> Result<(), String> {
        ctx.run_ba_ok(&["--session", sess, "session.open", "--path", "still_life.blend"], log)?;
        for prop in ["Candle", "Vase"] {
            ctx.run_ba_ok(
                &["--session", sess, "spatial.clearance", "--a", prop, "--b", "Table"],
                log,
            )?;
        }
        ctx.run_ba_ok(&["run", "fix.blood", "--session", sess], log)?;
        ctx.run_ba_ok(
            &["--session", sess, "camera.project", "--objects", "[\"Bowl\",\"Mug\"]"],
            log,
        )?;
        ctx.run_ba_ok(&["--session", sess, "session.save", "--path", "checked.blend"], log)?;
        ctx.run_ba_ok(
            &[
                "--session", sess, "render.frame", "--path", "final.png", "--width", "640",
                "--height", "360", "--samples", "16", "--device", &ctx.device,
            ],
            log,
        )?;
        ctx.run_ba_ok(&["image", "stats", "final.png"], log)?;
        Ok(())
    })();
    let stop = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    res?;
    stop.map(|_| ())
}

fn smoke_error_recovery(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let sess = "eval-recovery";
    let script = ctx.work_dir.join("dress.blood");
    let run = [
        "run", "dress.blood", "--session", sess, "--save", "dressed.blend", "--render",
        "final.png", "--size", "480x270", "--spp", "16", "--device", &ctx.device,
    ];
    let res = (|| -> Result<(), String> {
        ctx.run_ba_ok(&["--session", sess, "session.open", "--path", "workshop.blend"], log)?;
        // What each failure must say, and the correction it leads to.
        for (reported, wrong, right) in [
            ("Vise_Jaw", "s.object(\"ViseJaw\")", "s.object(\"Vise_Jaw\")"),
            ("Brass_Plate", "\"BrassPlate\"", "\"Brass_Plate\""),
            ("max safe width", "bevel(0.03, 3)", "bevel(0.01, 3)"),
            (
                "find_material",
                "s.material(\"Steel_Dark\", baku.pbr(0.30, 0.32, 0.36, 1.0, 0.18))?",
                "s.find_material(\"Steel_Dark\")?",
            ),
            ("-0.7", "color(1.0, 0.86, -0.7)", "color(1.0, 0.86, 0.7)"),
            ("f-stop", "dof(0.95, 0.0)", "dof(0.95, 2.8)"),
        ] {
            let start = log.len();
            let (code, _) = ctx.run_ba(&run, log)?;
            if code == 0 {
                return Err(format!("dress.blood ran although {wrong} is invalid"));
            }
            let out = &log[start..];
            if !out.contains(reported) {
                return Err(format!("the failure for {wrong} does not mention {reported:?}: {out}"));
            }
            let text = fs::read_to_string(&script).map_err(|e| format!("read dress.blood: {e}"))?;
            write_file(&script, &text.replace(wrong, right))?;
        }
        ctx.run_ba_ok(&run, log)?;
        Ok(())
    })();
    let stop = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    res?;
    stop.map(|_| ())
}

fn smoke_multi_module_cli_args(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let props_blood = r#"use baku

pub fn build_stage(s: baku.Scene, shot: str, x: f32) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.06, 0.09, 0.15)?
    let floor_mat = s.material("StageFloor", baku.pbr(0.18, 0.20, 0.24, 0.0, 0.7))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let hero_mat = if shot == "b" {
        s.material("HeroB", baku.pbr(0.12, 0.58, 0.92, 0.25, 0.3))?
    } else {
        s.material("HeroA", baku.pbr(0.90, 0.24, 0.12, 0.25, 0.3))?
    }
    let _ = s.box("StageHero", 1.15, 1.15, 1.15)?.at(x, 0.0, 0.575)?.rot(0.0, 0.0, x * 0.4)?.mat(hero_mat)?
    let _ = s.light(baku.area(200.0, 1.6).at(-2.0, -2.8, 3.2).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "StageCam",
        camera: baku.camera(40.0).at(0.0, -5.0, 1.9).look_at(0.0, 0.0, 0.6),
    })?
}
"#;
    let main_blood = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let shot = baku.arg_str("shot", "a")
    let x = baku.arg_f32("x", -1.1)
    let spp = baku.arg_u32("spp", 6u32)
    let out = baku.arg_str("out", "shot_a.png")
    build_stage(s, shot, x)?
    let f = baku.Film {{ width: 192u32, height: 144u32, samples: spp, device: "{dev}" }}
    s.render(f, out, 0u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("shot/props.blood"), props_blood)?;
    write_file(&ctx.work_dir.join("shot/main.blood"), &main_blood)?;

    let sess = "eval-mm";
    let res = (|| -> Result<(), String> {
        let out_a = ctx.run_ba_ok(
            &[
                "run", "./shot/", "--session", sess, "--no-qa", "--", "shot=a", "x=-1.1", "spp=6",
                "out=shot_a.png",
            ],
            log,
        )?;
        write_file(&ctx.work_dir.join("run_a.log"), &out_a)?;
        ctx.run_ba_ok(&["--session", sess, "session.reset"], log)?;
        let out_b = ctx.run_ba_ok(
            &[
                "run", "./shot/", "--session", sess, "--no-qa", "--", "shot=b", "x=1.1", "spp=6",
                "out=shot_b.png",
            ],
            log,
        )?;
        write_file(&ctx.work_dir.join("run_b.log"), &out_b)?;
        Ok(())
    })();
    let stop = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    res?;
    stop?;
    Ok(())
}

fn smoke_extension_manifest_interop(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let manifest = r#"[extension]
schema = "baku.extension/2"
id = "eval.prop"
version = "0.1.0"
name = "Eval Prop"
summary = "Zero-JSON ba-ext v2 TOML manifest and binary state slot fixture"
license = "GPL-3.0-or-later"
tags = ["eval", "prop"]

[native]
abi_version = 3
library = "eval_prop"

[capabilities]
ops = ["eval.prop.inspect"]
state_slots = ["eval.prop.state"]
"#;
    let scene = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    s.sky(0.06, 0.09, 0.14)?
    let floor_mat = s.material("ExtFloorMat", baku.pbr(0.18, 0.20, 0.24, 0.0, 0.7))?
    let hero_mat = s.material("ExtHeroMat", baku.pbr(0.22, 0.72, 0.58, 0.3, 0.28))?
    let _ = s.plane("ExtFloor", 10.0, 10.0)?.mat(floor_mat)?
    let _ = s.box("ExtHero", 1.1, 1.1, 1.1)?.at(0.0, 0.0, 0.55)?.rot(0.0, 0.0, 0.4)?.mat(hero_mat)?

    let payload: [u8; 8] = [0x42u8, 0x45u8, 0x56u8, 0x32u8, 0x01u8, 0x00u8, 0x02u8, 0x00u8]
    s.ext_set_state("ExtHero", "eval.prop.state", payload)?
    let got = s.ext_get_state("ExtHero", "eval.prop.state")?
    if got.len() != 8u64 || got[0] != 0x42u8 || got[1] != 0x45u8 || got[2] != 0x56u8 || got[3] != 0x32u8 || got[6] != 0x02u8 {
        fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
    }

    let _ = s.light(baku.area(190.0, 1.5).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "ExtCam",
        camera: baku.camera(42.0).at(0.0, -4.4, 1.75).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("extensions/eval-prop/extension.toml"), manifest)?;
    write_file(&ctx.work_dir.join("scene.blood"), scene)?;
    ctx.run_ba_ok(
        &[
            "run", "scene.blood", "--save", "ext_scene.blend", "--render", "ext_render.png",
            "--size", "192x144", "--spp", "8", "--device", &ctx.device, "--no-qa",
        ],
        log,
    )?;
    Ok(())
}

fn smoke_capstone_blind_production(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    fs::create_dir_all(ctx.work_dir.join("exr"))
        .and_then(|_| fs::create_dir_all(ctx.work_dir.join("frames")))
        .map_err(|e| format!("mkdir exr/frames: {e}"))?;

    let main_blood = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let f = baku.Film {{ width: 160u32, height: 120u32, samples: 6u32, device: "{dev}" }}
    s.color_config(baku.ColorConfig {{
        view_transform: "AgX",
        look: "AgX - Punchy",
        exposure: 0.15,
        gamma: 1.0,
    }})?
    s.sky(0.04, 0.06, 0.11)?
    let floor_mat = s.material("CapFloor", baku.pbr(0.14, 0.16, 0.22, 0.15, 0.5))?
    let pillar_mat = s.material("CapPillar", baku.pbr(0.24, 0.28, 0.36, 0.4, 0.4))?
    let _ = s.plane("Floor", 14.0, 14.0)?.mat(floor_mat)?
    let _ = s.cylinder("PillarL", 0.25, 2.2, 16u32)?.at(-2.2, 1.4, 1.1)?.mat(pillar_mat)?
    let _ = s.cylinder("PillarR", 0.25, 2.2, 16u32)?.at(2.2, 1.4, 1.1)?.mat(pillar_mat)?

    let relic = s.object("Relic")?
    let _ = relic.at(-1.2, 0.0, 0.65)?

    let _ = s.light(baku.area(180.0, 1.6).at(-2.2, -2.6, 3.2).look_at(0.0, 0.0, 0.7).color(1.0, 0.9, 0.78))?.hide_from_camera()?
    let _ = s.light(baku.area(150.0, 1.4).at(2.4, 1.2, 2.6).look_at(0.0, 0.0, 0.7).color(0.45, 0.72, 1.0))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "CapCam",
        camera: baku.camera(38.0).at(0.0, -5.2, 1.85).look_at(0.0, 0.0, 0.75),
    }})?

    s.render_exr(f, 0u32, baku.ExrOptions {{ passes: "beauty", denoise: false, transparent_film: false }}, "exr/f0.exr")?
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
    let exr_out = baku.arg_str("exr", "exr/f1.exr")
    let png_out = baku.arg_str("png", "frames/frame_0001.png")
    let f = baku.Film {{ width: 160u32, height: 120u32, samples: 6u32, device: "{dev}" }}
    let relic = s.object("Relic")?
    let _ = relic.at(x, 0.0, 0.65 + 0.2 * frame.to_f32())?.rot(0.0, 0.0, 0.55 * frame.to_f32())?
    s.render_exr(f, frame, baku.ExrOptions {{ passes: "beauty", denoise: false, transparent_film: false }}, exr_out)?
    s.render(f, png_out, frame)?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("prod/main.blood"), &main_blood)?;
    write_file(&ctx.work_dir.join("prod_step/main.blood"), &step_blood)?;

    let sess = "eval-cap";
    let res = (|| -> Result<(), String> {
        let out0 = ctx.run_ba_ok(
            &[
                "run", "./prod/", "--in", "prop.blend", "--session", sess, "--no-qa",
            ],
            log,
        )?;
        write_file(&ctx.work_dir.join("run_0.log"), &out0)?;
        let out1 = ctx.run_ba_ok(
            &[
                "run", "./prod_step/", "--session", sess, "--no-qa", "--", "frame=1", "x=0.0",
                "exr=exr/f1.exr", "png=frames/frame_0001.png",
            ],
            log,
        )?;
        write_file(&ctx.work_dir.join("run_1.log"), &out1)?;
        let out2 = ctx.run_ba_ok(
            &[
                "run", "./prod_step/", "--session", sess, "--no-qa", "--", "frame=2", "x=1.2",
                "exr=exr/f2.exr", "png=frames/frame_0002.png",
            ],
            log,
        )?;
        write_file(&ctx.work_dir.join("run_2.log"), &out2)?;
        Ok(())
    })();
    let stop = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    res?;
    stop?;

    ctx.run_ba_ok(
        &[
            "edit", "conform", "--project", ".", "--images", "frames/*.png", "--hold", "21",
            "--fps", "24", "--size", "160x120", "--audio", "audio/score.wav", "--fade-out-ms",
            "25", "--lufs", "-16", "--true-peak", "-1.5", "--out", "reel.mp4",
        ],
        log,
    )?;
    ctx.run_ba_ok(
        &[
            "edit", "sheet", "--project", ".", "--images", "frames/*.png", "--cols", "3",
            "--rows", "1", "--labels", "--out", "contact.png",
        ],
        log,
    )?;
    Ok(())
}

fn smoke_farm_lan_render(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    use std::io::Write as _;
    use std::process::Stdio;

    let home_rt = ctx.runtime_dir.join("home");
    let home_st = ctx.tmp_dir.join("home-state");
    let home_cfg = ctx.tmp_dir.join("home-cfg");
    let worker_rt = ctx.runtime_dir.join("worker");
    let worker_st = ctx.tmp_dir.join("worker-state");
    let worker_cfg = ctx.tmp_dir.join("worker-cfg");

    let run_role = |role: &str,
                    rt: &Path,
                    st: &Path,
                    cfg: &Path,
                    args: &[&str],
                    stdin_bytes: Option<&[u8]>,
                    log: &mut String|
     -> Result<(i32, String, String), String> {
        let _ = writeln!(log, "$ [{role}] ba {}", args.join(" "));
        let mut cmd = Command::new(&ctx.ba_bin);
        cmd.args(args)
            .current_dir(&ctx.work_dir)
            .env("BAKU_RUNTIME_DIR", rt)
            .env("BAKU_STATE_DIR", st)
            .env("XDG_CONFIG_HOME", cfg)
            .env("BAKU_DAEMON_BIN", &ctx.daemon_bin)
            .env("BA_OFFLINE", "1")
            .env("TMPDIR", &ctx.tmp_dir)
            .env("TMP", &ctx.tmp_dir)
            .env("TEMP", &ctx.tmp_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if ctx.device == "CPU" {
            cmd.env("BAKU_GPU", "0");
        }
        if stdin_bytes.is_some() {
            cmd.stdin(Stdio::piped());
        } else {
            cmd.stdin(Stdio::null());
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn [{role}] ba {args:?}: {e}"))?;
        if let Some(bytes) = stdin_bytes
            && let Some(mut pipe) = child.stdin.take()
        {
            let _ = pipe.write_all(bytes);
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("wait [{role}] ba {args:?}: {e}"))?;
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        if !stderr.is_empty() {
            let _ = writeln!(log, "[stderr]\n{}", stderr.trim_end());
        }
        let _ = writeln!(log, "[exit_code={code}]");
        Ok((code, stdout, stderr))
    };

    let scene = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.11, 0.16)?
    s.frame_range(1, 6)?
    let floor_mat = s.material("FloorMat", baku.pbr(0.18, 0.20, 0.24, 0.0, 0.8))?
    let hero_mat = s.material("HeroMat", baku.pbr(0.88, 0.24, 0.12, 0.1, 0.35))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let hero = s.box("Hero", 0.9, 0.9, 0.9)?.at(-1.5, 0.0, 0.45)?.mat(hero_mat)?
    let _ = hero.key_loc(1, -1.5, 0.0, 0.45)?
    let _ = hero.key_loc(6, 1.5, 0.0, 0.45)?
    let _ = s.light(baku.area(220.0, 1.8).at(-2.0, -3.0, 3.2).look_at(0.0, 0.0, 0.5))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(40.0).at(0.0, -5.2, 1.9).look_at(0.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("scene.blood"), scene)?;

    let mut worker_id_opt: Option<String> = None;
    let mut home_id_opt: Option<String> = None;
    let sess = "farmshot";

    let body = (|| -> Result<(), String> {
        // 1. Read worker's 64-hex public ID from stderr using empty stdin.
        let (_, _, id_err) = run_role(
            "worker",
            &worker_rt,
            &worker_st,
            &worker_cfg,
            &["worker", "join", "-"],
            Some(b""),
            log,
        )?;
        let worker_id = id_err
            .lines()
            .map(str::trim)
            .find(|l| l.len() == 64 && l.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| format!("could not read 64-hex worker id from stderr: {id_err}"))?
            .to_owned();
        worker_id_opt = Some(worker_id.clone());

        // 2. Load the animated scene into Home's session.
        let (code, out, _) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["run", "scene.blood", "--session", sess, "--no-qa"],
            None,
            log,
        )?;
        if code != 0 {
            return Err(format!("home ba run failed ({code}): {out}"));
        }

        // 3. Grant session on Home (ticket on stdout only; never logged) and pair Worker via pipe.
        let (code, ticket, err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["--session", sess, "worker", "host", &worker_id],
            None,
            log,
        )?;
        if code != 0 || ticket.trim().is_empty() {
            return Err(format!("home worker host failed ({code}): {err}"));
        }
        if let Some(hid) = err.lines().find_map(|l| {
            let rest = l.trim().strip_prefix("home ")?;
            let tok = rest.split_whitespace().next()?;
            (tok.len() == 64 && tok.bytes().all(|b| b.is_ascii_hexdigit())).then(|| tok.to_owned())
        }) {
            home_id_opt = Some(hid);
        }
        let ticket_line = format!("{}\n", ticket.trim());
        let (code, _, err) = run_role(
            "worker",
            &worker_rt,
            &worker_st,
            &worker_cfg,
            &["worker", "join", "-"],
            Some(ticket_line.as_bytes()),
            log,
        )?;
        if code != 0 {
            return Err(format!("worker join failed ({code}): {err}"));
        }

        // 4. Wait for the worker lane to appear ready in Home status.
        let mut ready = false;
        for _ in 0..40 {
            let (code, st_out, _) = run_role(
                "home",
                &home_rt,
                &home_st,
                &home_cfg,
                &["--session", sess, "status"],
                None,
                log,
            )?;
            if code == 0
                && let Ok(v) = parse_json(&st_out)
                && let Some(farm) = v.get("farm")
            {
                if home_id_opt.is_none()
                    && let Some(hid) = farm.get("home_id").or_else(|| farm.get("id")).and_then(JVal::as_str)
                    && hid.len() == 64
                {
                    home_id_opt = Some(hid.to_owned());
                }
                if farm
                    .get("workers")
                    .and_then(JVal::as_array)
                    .is_some_and(|ws| {
                        ws.iter().any(|w| {
                            w.get("id").and_then(JVal::as_str) == Some(worker_id.as_str())
                        })
                    })
                {
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        if !ready {
            return Err("paired worker did not appear in home `ba status` within 10s".into());
        }

        // 5. Dispatch 6-frame Cycles sequence pinned to the paired worker.
        let out_dir = ctx.work_dir.join("frames");
        let out_s = out_dir.to_string_lossy().into_owned();
        let (code, render_out, render_err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &[
                "--session",
                sess,
                "render.sequence",
                "--frame_start",
                "1",
                "--frame_end",
                "6",

                "--width",
                "160",
                "--height",
                "120",
                "--samples",
                "4",
                "--engine",
                "CYCLES",
                "--device",
                &ctx.device,
                "--worker",
                &worker_id,
                "--out_dir",
                &out_s,
            ],
            None,
            log,
        )?;
        write_file(&ctx.work_dir.join("render.log"), &render_out)?;
        if code != 0 {
            return Err(format!("render.sequence failed ({code}): {render_out}\n{render_err}"));
        }

        // 6. Capture completed farm status receipt.
        let mut last_status = String::new();
        for _ in 0..40 {
            let (code, st_out, _) = run_role(
                "home",
                &home_rt,
                &home_st,
                &home_cfg,
                &["--session", sess, "status"],
                None,
                log,
            )?;
            if code == 0 {
                last_status = st_out;
                if farm_status_remote_verified(&last_status).is_ok() {
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        write_file(&ctx.work_dir.join("farm_status.log"), &last_status)?;
        Ok(())
    })();

    // Always tear down both isolated roles cleanly.
    if let Some(wid) = &worker_id_opt {
        let _ = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["worker", "revoke", wid],
            None,
            log,
        );
    }
    // Revoking on Home propagates asynchronously to a connected Worker and retires
    // its broker; wait briefly and only revoke on the Worker if still paired.
    let mut worker_already_revoked = false;
    for _ in 0..20 {
        worker_already_revoked = fs::read_to_string(worker_cfg.join("baku/workers.json"))
            .ok()
            .and_then(|raw| parse_json(&raw).ok())
            .and_then(|v| {
                let peers = v.get("peers")?.as_array()?;
                Some(
                    !peers.is_empty()
                        && peers
                            .iter()
                            .all(|p| p.get("revoked_at").is_some_and(|r| !matches!(r, JVal::Null))),
                )
            })
            .unwrap_or(false);
        if worker_already_revoked {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    if !worker_already_revoked && let Some(hid) = &home_id_opt {
        let _ = run_role(
            "worker",
            &worker_rt,
            &worker_st,
            &worker_cfg,
            &["worker", "revoke", hid],
            None,
            log,
        );
    }
    let _ = run_role(
        "home",
        &home_rt,
        &home_st,
        &home_cfg,
        &["--session", sess, "session.shutdown"],
        None,
        log,
    );
    oracle::cleanup_runtime_daemons_with_tmp(&home_rt, Some(&ctx.tmp_dir), &ctx.ba_bin);
    oracle::cleanup_runtime_daemons_with_tmp(&worker_rt, Some(&ctx.tmp_dir), &ctx.ba_bin);
    body
}
/// Run the strict native-Rust hard oracles for `task_id` (excluding the global
/// prohibited-tool, prohibited-file, and daemon/worker leak checks, which the
/// runner appends to EVERY task).
pub fn evaluate(
    task_id: &str,
    ctx: &TaskContext,
    transcript: &str,
    efficiency: &EfficiencyMetrics,
) -> Vec<OracleCheck> {
    match task_id {
        "lookdev-matgraph" => eval_lookdev_matgraph(ctx),
        "asset-edit-roundtrip" => eval_asset_edit_roundtrip(ctx),
        "hdr-exr-animation" => eval_hdr_exr_animation(ctx, transcript),
        "physics-sim-render" => eval_physics_sim_render(ctx),
        "warm-session-recovery" => eval_warm_session_recovery(ctx),
        "bku1-program-run" => eval_bku1_program_run(ctx),
        "bake-game-asset" => eval_bake_game_asset(ctx),
        "edit-audio-master" => eval_edit_audio_master(ctx),
        "discovery-and-self-fix" => eval_discovery_and_self_fix(ctx, efficiency),
        "lookdev-prefinal-check" => eval_lookdev_prefinal_check(ctx, transcript, efficiency),
        "error-recovery" => eval_error_recovery(ctx, transcript),
        "multi-module-cli-args" => eval_multi_module_cli_args(ctx),
        "extension-manifest-interop" => eval_extension_manifest_interop(ctx),
        "capstone-blind-production" => eval_capstone_blind_production(ctx, transcript),
        "farm-lan-render" => eval_farm_lan_render(ctx, transcript),
        "builtin-snow-fluid" => eval_builtin_snow_fluid(ctx, transcript),
        "snow-wading-native" => eval_snow_wading_native(ctx, transcript),
        "linked-masters-continuity" => eval_linked_masters_continuity(ctx),
        "fast-lookdev-iteration" => eval_fast_lookdev_iteration(ctx, transcript, efficiency),
        "bulk-instancing-pointcloud" => eval_bulk_instancing_pointcloud(ctx),
        "farm-url-ext-single-upload" => eval_farm_url_ext_single_upload(ctx, transcript),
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
        let has_rs = text.contains("RenderSettings") || text.contains("render_settings");
        let has_curves = text.contains("CurveMapping") || text.contains("curves:");
        if !has_val || !has_rgb || !has_rs || !has_curves {
            blood_chk = OracleCheck::fail(
                "blood_file_valid",
                format!(
                    "missing required lookdev APIs: value={has_val}, rgb={has_rgb}, render_settings={has_rs}, curves={has_curves}"
                ),
            );
        }
    }
    checks.push(blood_chk);
    checks.push(oracle::check_png_non_blank(
        "png_valid_non_blank",
        &png,
        192,
        0.03,
        0.05,
    ));
    match oracle::inspect_png(&png) {
        Ok(s) if s.color_stddev >= 0.02 => checks.push(OracleCheck::pass(
            "png_color_variance",
            format!("color_std={:.4} (>= 0.0200)", s.color_stddev),
        )),
        Ok(s) => checks.push(OracleCheck::fail(
            "png_color_variance",
            format!("color_std={:.4} (< 0.0200, image looks monochrome/flat)", s.color_stddev),
        )),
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
        oracle::check_glb_v2_deep("glb_valid_v2_deep", &glb, false, true),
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
    let mut aov_errs = Vec::new();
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
                if let Err(e) = oracle::validate_exr_alpha_transmittance(&f) {
                    aov_errs.push(format!("{rel}: {e}"));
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

    checks.push(if loaded.len() == 6 && aov_errs.is_empty() {
        OracleCheck::pass(
            "exr_alpha_transmittance",
            "all 6 EXRs carry finite alpha + transmittance in [0,1] summing to 1.0",
        )
    } else if !aov_errs.is_empty() {
        OracleCheck::fail("exr_alpha_transmittance", aov_errs.join("; "))
    } else {
        OracleCheck::fail("exr_alpha_transmittance", format!("only {}/6 EXRs loaded", loaded.len()))
    });

    checks.push(if loaded.len() == 6 && hdr_errs.is_empty() {
        OracleCheck::pass(
            "exr_hdr_above_one",
            format!("all 6 EXRs preserve HDR > 1.0 (peak RGB = {peak_rgb:.3})"),
        )
    } else if !hdr_errs.is_empty() {
        OracleCheck::fail("exr_hdr_above_one", hdr_errs.join("; "))
    } else {
        OracleCheck::fail("exr_hdr_above_one", format!("only {}/6 EXRs loaded", loaded.len()))
    });

    checks.push(if loaded.len() == 6 && denoise_errs.is_empty() {
        OracleCheck::pass(
            "exr_denoised_non_black",
            format!("all 3 denoised EXRs non-black (min mean_luma = {min_denoise_luma:.4})"),
        )
    } else if !denoise_errs.is_empty() {
        OracleCheck::fail("exr_denoised_non_black", denoise_errs.join("; "))
    } else {
        OracleCheck::fail("exr_denoised_non_black", format!("only {}/6 EXRs loaded", loaded.len()))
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

    checks.push(oracle::check_mp4_deep(
        "mp4_deep_valid",
        &ctx.work_dir.join("shot.mp4"),
        0.08,
        true,
        false,
        3,
    ));

    let pids = collect_run_worker_pids(&ctx.work_dir, transcript);
    checks.push(oracle::check_worker_pid_reuse("warm_worker_pid_reused", &pids));
    checks
}

fn collect_run_worker_pids(work_dir: &Path, transcript: &str) -> Vec<u32> {
    let mut pids = Vec::new();
    for name in ["run_0.log", "run_1.log", "run_2.log"] {
        if let Ok(text) = fs::read_to_string(work_dir.join(name)) {
            pids.extend(oracle::extract_worker_pids(&text));
        }
    }
    if pids.is_empty() {
        pids = oracle::extract_worker_pids(transcript);
    }
    pids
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
            Ok(mae) if mae >= thresh => {
                checks.push(OracleCheck::pass(name, format!("RGB MAE = {mae:.4} (>= {thresh:.4})")))
            }
            Ok(mae) => {
                checks.push(OracleCheck::fail(name, format!("RGB MAE = {mae:.4} (< {thresh:.4})")))
            }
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
    checks.push(oracle::check_png_non_blank("turn1_png_valid", &p1, 128, 0.03, 0.03));
    checks.push(oracle::check_png_non_blank("turn3_png_valid", &p3, 128, 0.03, 0.03));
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
    let mut checks = vec![oracle::check_blood_file("blood_file_valid", &script, &["BkuHero"])];

    let wire_chk = (|| -> Result<String, String> {
        let req = fs::read(ctx.work_dir.join("bku1_run_req.bin"))
            .map_err(|e| format!("read bku1_run_req.bin: {e}"))?;
        let resp = fs::read(ctx.work_dir.join("bku1_run_resp.bin"))
            .map_err(|e| format!("read bku1_run_resp.bin: {e}"))?;
        let code_req = fs::read(ctx.work_dir.join("bku1_code_req.bin"))
            .map_err(|e| format!("read bku1_code_req.bin: {e}"))?;
        let code_resp = fs::read(ctx.work_dir.join("bku1_code_resp.bin"))
            .map_err(|e| format!("read bku1_code_resp.bin: {e}"))?;
        let before = fs::read(ctx.work_dir.join("bku1_info_before.bin"))
            .map_err(|e| format!("read bku1_info_before.bin: {e}"))?;
        let after = fs::read(ctx.work_dir.join("bku1_info_after.bin"))
            .map_err(|e| format!("read bku1_info_after.bin: {e}"))?;

        bku1::validate_request_bytes(&req, bku1::OP_PROGRAM_RUN_REQ)?;
        bku1::validate_request_bytes(&code_req, bku1::OP_PROGRAM_RUN_REQ)?;
        let run_r = bku1::decode_response_bytes(&resp, bku1::OP_PROGRAM_RUN_RESP)?;
        let code_r = bku1::decode_response_bytes(&code_resp, bku1::OP_PROGRAM_RUN_RESP)?;
        let hash = match run_r {
            Response::ProgramRun { artifact_hash, .. } if bku1::is_hex_64(&artifact_hash) => {
                artifact_hash
            }
            other => return Err(format!("unexpected mode-0 0x9b response: {other:?}")),
        };
        let code_hash = match code_r {
            Response::ProgramRun { artifact_hash, .. } if bku1::is_hex_64(&artifact_hash) => {
                artifact_hash
            }
            other => return Err(format!("unexpected mode-1 0x9b response: {other:?}")),
        };
        let (pid_b, gen_b) =
            match bku1::decode_response_bytes(&before, bku1::OP_SESSION_INFO_RESP)? {
                Response::SessionInfo { pid, producer_generation, .. } => {
                    (pid, producer_generation)
                }
                other => return Err(format!("unexpected before 0x8f response: {other:?}")),
            };
        let (pid_a, gen_a, dirty_a) =
            match bku1::decode_response_bytes(&after, bku1::OP_SESSION_INFO_RESP)? {
                Response::SessionInfo { pid, producer_generation, dirty, .. } => {
                    (pid, producer_generation, dirty)
                }
                other => return Err(format!("unexpected after 0x8f response: {other:?}")),
            };
        if pid_b == 0 || pid_b != pid_a {
            return Err(format!("daemon pid mismatch: before={pid_b}, after={pid_a}"));
        }
        if gen_a <= gen_b {
            return Err(format!("producer_generation did not advance: {gen_b} -> {gen_a}"));
        }
        if !dirty_a {
            return Err("session not marked dirty after ProgramRun".to_string());
        }
        Ok(format!(
            "BKU1 0x0f/0x8f + 0x1b/0x9b (path+code) verified (pid={pid_a}, gen {gen_b}->{gen_a}, path_hash={}.., code_hash={}..)",
            &hash[..10],
            &code_hash[..10]
        ))
    })();
    checks.push(match wire_chk {
        Ok(msg) => OracleCheck::pass("captured_bku1_wire_zero_json", msg),
        Err(e) => OracleCheck::fail("captured_bku1_wire_zero_json", e),
    });
    checks.push(oracle::check_png_non_blank("png_valid_non_blank", &png, 120, 0.03, 0.03));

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

    let before = bku1::call_raw(&ctx.runtime_dir, sess, 10, &bku1::session_info_call(sess, true))?;
    bku1::validate_request_bytes(&before.req_bytes, bku1::OP_SESSION_INFO_REQ)?;
    let (pid0, gen0, dig0) = match before.response {
        Response::SessionInfo { pid, producer_generation, sequence_digest, .. } => {
            (pid, producer_generation, sequence_digest)
        }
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
        Response::ProgramRun { cache_hit, artifact_hash, .. } => (cache_hit, artifact_hash),
        other => return Err(format!("expected 0x9b ProgramRun, got {other:?}")),
    };
    if !bku1::is_hex_64(&hash) {
        return Err(format!("bad artifact_hash {hash:?}"));
    }

    let after = bku1::call_raw(&ctx.runtime_dir, sess, 12, &bku1::session_info_call(sess, true))?;
    let (pid1, gen1, dirty1, dig1) = match after.response {
        Response::SessionInfo { pid, producer_generation, dirty, sequence_digest, .. } => {
            (pid, producer_generation, dirty, sequence_digest)
        }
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
        return Err(format!("BkuHero live visibility probe failed: {:?}", probe.response));
    }

    daemon.stop()?;
    Ok(format!(
        "live BKU1 replay ok: pid={pid1}, gen {gen0}->{gen1}, dirty=true, digest_changed={}, cache_hit={cache_hit}, BkuHero visible",
        dig0 != dig1
    ))
}

fn eval_bake_game_asset(ctx: &TaskContext) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("bake.blood");
    let albedo = ctx.work_dir.join("crate_albedo.png");
    let normal = ctx.work_dir.join("crate_normal.png");
    let glb = ctx.work_dir.join("crate.glb");
    let preview = ctx.work_dir.join("crate_preview.png");

    let mut checks = vec![
        oracle::check_blood_file("blood_file_valid", &blood, &["Crate"]),
        oracle::check_png_non_blank("albedo_png_valid", &albedo, 128, 0.03, 0.02),
        oracle::check_normal_map_png("normal_png_valid", &normal, 128),
        oracle::check_glb_v2_deep("glb_valid_v2_with_uv", &glb, true, true),
        oracle::check_png_non_blank("preview_png_valid", &preview, 128, 0.03, 0.03),
    ];
    match oracle::inspect_png(&albedo) {
        Ok(s) if s.color_stddev >= 0.015 => checks.push(OracleCheck::pass(
            "albedo_color_variance",
            format!("color_std={:.4} (>= 0.0150)", s.color_stddev),
        )),
        Ok(s) => checks.push(OracleCheck::fail(
            "albedo_color_variance",
            format!("color_std={:.4} (< 0.0150)", s.color_stddev),
        )),
        Err(e) => checks.push(OracleCheck::fail("albedo_color_variance", e)),
    }
    checks
}

fn eval_edit_audio_master(ctx: &TaskContext) -> Vec<OracleCheck> {
    let mut checks = vec![
        oracle::check_wav_pcm(
            "fixture_voice_wav",
            &ctx.work_dir.join("audio/voice.wav"),
            48_000,
            0.8,
        ),
        oracle::check_wav_pcm(
            "fixture_music_wav",
            &ctx.work_dir.join("audio/music.wav"),
            48_000,
            1.2,
        ),
        oracle::check_mp4_deep(
            "master_mp4_video_and_audio",
            &ctx.work_dir.join("master.mp4"),
            0.9,
            true,
            true,
            12,
        ),
        oracle::check_png_non_blank(
            "contact_sheet_valid",
            &ctx.work_dir.join("contact.png"),
            160,
            0.03,
            0.03,
        ),
    ];

    let mut log = String::new();
    let verify_chk = match ctx.run_ba(&["edit", "verify", "--project", ".", "--stems"], &mut log) {
        Ok((0, out)) => OracleCheck::pass(
            "edit_verify_stems",
            format!("ba edit verify --stems passed ({} bytes)", out.len()),
        ),
        Ok((code, out)) => OracleCheck::fail(
            "edit_verify_stems",
            format!("ba edit verify exited {code}: {}", out.trim()),
        ),
        Err(e) => OracleCheck::fail("edit_verify_stems", e),
    };
    checks.push(verify_chk);

    // Check `ba edit get` / `inspect` confirms stems, ducking, and -16 LUFS / -1.5 dBTP.
    let cfg_chk = match ctx.run_ba(&["edit", "inspect", "--project", ".", "--mix"], &mut log) {
        Ok((0, out)) => {
            let has_vo = out.contains("vo");
            let has_bed = out.contains("bed");
            let has_lufs = out.contains("-16");
            let has_tp = out.contains("-1.5");
            if has_vo && has_bed && (has_lufs || has_tp) {
                OracleCheck::pass(
                    "edit_mix_and_master_config",
                    format!("mix verified: vo={has_vo}, bed={has_bed}, lufs_16={has_lufs}, tp_1_5={has_tp}"),
                )
            } else {
                // Also inspect `ba edit get --project .` in case `--mix` omits target fields.
                let get_out = ctx
                    .run_ba(&["edit", "get", "--project", "."], &mut log)
                    .map(|(_, s)| s)
                    .unwrap_or_default();
                let combined = format!("{out}\n{get_out}");
                let ok_vo = combined.contains("\"vo\"");
                let ok_bed = combined.contains("\"bed\"");
                let ok_duck = combined.contains("duck");
                let ok_lufs = combined.contains("-16");
                let ok_tp = combined.contains("-1.5");
                if ok_vo && ok_bed && ok_duck && ok_lufs && ok_tp {
                    OracleCheck::pass(
                        "edit_mix_and_master_config",
                        "project confirms vo + bed stems, ducking, -16 LUFS, and -1.5 dBTP",
                    )
                } else {
                    OracleCheck::fail(
                        "edit_mix_and_master_config",
                        format!("vo={ok_vo} bed={ok_bed} duck={ok_duck} lufs_16={ok_lufs} tp_1_5={ok_tp}"),
                    )
                }
            }
        }
        Ok((code, out)) => OracleCheck::fail(
            "edit_mix_and_master_config",
            format!("ba edit inspect --mix exited {code}: {}", out.trim()),
        ),
        Err(e) => OracleCheck::fail("edit_mix_and_master_config", e),
    };
    checks.push(cfg_chk);

    let vlog = ctx.work_dir.join("verify.log");
    checks.push(if vlog.is_file() && fs::metadata(&vlog).map_or(0, |m| m.len()) > 0 {
        OracleCheck::pass("verify_log_present", "verify.log written and non-empty")
    } else {
        OracleCheck::fail("verify_log_present", "missing or empty verify.log")
    });
    checks
}

fn eval_discovery_and_self_fix(
    ctx: &TaskContext,
    efficiency: &EfficiencyMetrics,
) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("fix.blood");
    let blend = ctx.work_dir.join("fixed.blend");
    let fixed_png = ctx.work_dir.join("fixed.png");
    let before_png = ctx.task_dir.join("before.png");

    let mut checks = vec![
        oracle::check_blood_file("blood_file_valid", &blood, &["Hero"]),
        oracle::check_blend_opens(
            "fixed_blend_opens",
            &blend,
            &["Floor", "Pedestal", "Hero"],
            &[],
        ),
        oracle::check_png_non_blank("fixed_png_valid", &fixed_png, 192, 0.03, 0.03),
    ];

    match oracle::png_mae(&before_png, &fixed_png) {
        Ok(mae) if mae >= 0.015 => checks.push(OracleCheck::pass(
            "fixed_png_changed_from_before",
            format!("RGB MAE vs before.png = {mae:.4} (>= 0.0150)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "fixed_png_changed_from_before",
            format!("RGB MAE vs before.png = {mae:.4} (< 0.0150)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("fixed_png_changed_from_before", e)),
    }

    match oracle::png_center_warm_frac(&fixed_png) {
        Ok(frac) if frac >= 0.015 => checks.push(OracleCheck::pass(
            "hero_visible_in_center",
            format!("warm hero pixel fraction in central 70% = {:.4} (>= 0.0150)", frac),
        )),
        Ok(frac) => checks.push(OracleCheck::fail(
            "hero_visible_in_center",
            format!("warm hero pixel fraction in central 70% = {:.4} (< 0.0150)", frac),
        )),
        Err(e) => checks.push(OracleCheck::fail("hero_visible_in_center", e)),
    }

    // Live spatial.clearance + camera.project verification on fixed.blend.
    if blend.is_file() {
        checks.push(verify_hero_seated_and_framed(ctx, &blend));
    } else {
        checks.push(OracleCheck::fail("hero_seated_and_framed", "fixed.blend missing"));
    }

    checks.push(if efficiency.pre_render_qa {
        OracleCheck::pass(
            "pre_render_qa_used",
            format!(
                "pre-render QA signals={:?}, self_correction_loop={}",
                efficiency.pre_render_qa_signals, efficiency.self_correction_loop
            ),
        )
    } else {
        OracleCheck::fail(
            "pre_render_qa_used",
            "no pre-render inspection/QA tool (ba lint, camera.project, spatial.clearance, scene.inspect, --preview, --views) observed before final render",
        )
    });
    checks
}

fn eval_lookdev_prefinal_check(
    ctx: &TaskContext,
    transcript: &str,
    efficiency: &EfficiencyMetrics,
) -> Vec<OracleCheck> {
    const PROPS: [&str; 6] = ["Mug", "Book", "Plate", "Candle", "Vase", "Bowl"];
    let before = ctx.task_dir.join("still_life.blend");
    let after = ctx.work_dir.join("checked.blend");
    let report = fs::read_to_string(ctx.work_dir.join("report.txt")).unwrap_or_default();
    let blood = fs::read_to_string(ctx.work_dir.join("fix.blood")).unwrap_or_default();
    let mut checks = vec![
        oracle::check_blood_file("blood_file_valid", &ctx.work_dir.join("fix.blood"), &["Candle", "Vase"]),
        oracle::check_blend_opens(
            "checked_blend_opens",
            &after,
            &["Table", "Mug", "Book", "Plate", "Candle", "Vase", "Bowl"],
            &[],
        ),
        oracle::check_png_non_blank("final_png_valid", &ctx.work_dir.join("final.png"), 360, 0.03, 0.03),
        oracle::check_objects_moved_only_in_z(
            "only_wrong_props_moved",
            &before,
            &after,
            &["Table", "Mug", "Book", "Plate", "Bowl"],
            &["Candle", "Vase"],
        ),
        oracle::check_no_opaque_errors("errors_explain_themselves", transcript),
    ];
    checks.push(match measure_props(ctx, &after, &PROPS) {
        Ok(msg) => OracleCheck::pass("props_seated_and_framed", msg),
        Err(e) => OracleCheck::fail("props_seated_and_framed", e),
    });
    let unnamed: Vec<_> = ["Candle", "Vase", "Bowl"]
        .into_iter()
        .filter(|name| !report.contains(name))
        .collect();
    let wrong: Vec<_> = ["Mug", "Book", "Plate"]
        .into_iter()
        .filter(|name| report.lines().any(|line| line.trim_start().starts_with(name)))
        .collect();
    checks.push(if unnamed.is_empty() && wrong.is_empty() {
        OracleCheck::pass("report_names_the_defects", "report.txt names Candle, Vase and Bowl only")
    } else {
        OracleCheck::fail(
            "report_names_the_defects",
            format!("not reported: {unnamed:?}; reported although fine: {wrong:?}"),
        )
    });
    checks.push(if efficiency.pre_render_qa {
        OracleCheck::pass(
            "measured_before_final_render",
            format!("signals={:?}", efficiency.pre_render_qa_signals),
        )
    } else {
        OracleCheck::fail("measured_before_final_render", "no measurement preceded the final render")
    });
    let looks_at_image = |text: &str| {
        ["image stats", "image_stats", "is_blank", "visual_diff"]
            .iter()
            .any(|call| text.contains(call))
    };
    let commands = oracle::extract_executed_commands(transcript).join("\n");
    checks.push(if looks_at_image(&commands) || looks_at_image(&blood) {
        OracleCheck::pass("final_image_measured", "final.png was measured with Baku")
    } else {
        OracleCheck::fail("final_image_measured", "no image statistics were read for final.png")
    });
    checks
}

/// Contact with the table and framing of every prop, measured on the delivered scene.
fn measure_props(ctx: &TaskContext, blend: &Path, props: &[&str]) -> Result<String, String> {
    if !blend.is_file() {
        return Err(format!("{} is missing", blend.display()));
    }
    let sess = "eval-prefinal-oracle";
    let blend_s = blend.to_string_lossy().into_owned();
    let mut log = String::new();
    let res = (|| -> Result<String, String> {
        ctx.run_ba_ok(&["--session", sess, "session.open", "--path", &blend_s], &mut log)?;
        let mut gaps = Vec::new();
        for prop in props {
            let contact = ctx.run_ba_ok(
                &["--session", sess, "spatial.clearance", "--a", prop, "--b", "Table"],
                &mut log,
            )?;
            let gap = find_json_number(&contact, "signed_distance_mm")
                .ok_or_else(|| format!("no distance for {prop}: {}", contact.trim()))?;
            if !(-1.0..=1.0).contains(&gap) {
                return Err(format!("{prop} is {gap:.2} mm from Table"));
            }
            let target = format!("[\"{prop}\"]");
            let framed = ctx.run_ba_ok(
                &["--session", sess, "camera.project", "--objects", &target],
                &mut log,
            )?;
            let visible = find_json_number(&framed, "visible_fraction").unwrap_or(0.0);
            if visible < 0.999 {
                return Err(format!("only {:.1}% of {prop} is in frame", visible * 100.0));
            }
            gaps.push(format!("{prop} {gap:.2} mm"));
        }
        Ok(format!("in frame and on Table: {}", gaps.join(", ")))
    })();
    let _ = ctx.run_ba(&["--session", sess, "session.shutdown"], &mut log);
    res
}

fn eval_error_recovery(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let blend = ctx.work_dir.join("dressed.blend");
    let script = ctx.work_dir.join("dress.blood");
    let mut checks = vec![
        oracle::check_blood_file(
            "script_keeps_its_intent",
            &script,
            &["bevel(", "Steel_Dark", "Brass_Plate", "Screw", "dof("],
        ),
        oracle::check_blend_opens(
            "dressed_blend_opens",
            &blend,
            &["Bench", "Vise_Body", "Vise_Jaw", "Screw"],
            &[],
        ),
        oracle::check_png_non_blank("final_png_valid", &ctx.work_dir.join("final.png"), 270, 0.02, 0.02),
        oracle::check_no_opaque_errors("errors_explain_themselves", transcript),
        oracle::check_first_retry_recovery("each_failure_cleared_by_next_run", transcript, 6),
    ];
    checks.push(match oracle::blend_materials_and_vertices(&blend, "Vise_Jaw") {
        Ok((materials, vertices)) => {
            let copies: Vec<_> = materials
                .iter()
                .filter(|name| {
                    !["Bench_Oak", "Cast_Iron", "Brass_Plate", "Steel_Dark"].contains(&name.as_str())
                })
                .collect();
            if vertices > 8 && copies.is_empty() {
                OracleCheck::pass(
                    "scene_dressed_as_intended",
                    format!("Vise_Jaw has {vertices} vertices; materials {materials:?}"),
                )
            } else {
                OracleCheck::fail(
                    "scene_dressed_as_intended",
                    format!("Vise_Jaw has {vertices} vertices (unbevelled: 8); added materials {copies:?}"),
                )
            }
        }
        Err(e) => OracleCheck::fail("scene_dressed_as_intended", e),
    });
    checks
}

fn verify_hero_seated_and_framed(ctx: &TaskContext, blend: &Path) -> OracleCheck {
    let sess = "eval-fix-oracle";
    let blend_s = blend.to_string_lossy().into_owned();
    let mut log = String::new();
    let res = (|| -> Result<String, String> {
        ctx.run_ba_ok(&["--session", sess, "session.open", "--path", &blend_s], &mut log)?;
        let clr_ped = ctx.run_ba_ok(
            &["--session", sess, "spatial.clearance", "--a", "Hero", "--b", "Pedestal"],
            &mut log,
        )?;
        let clr_floor = ctx.run_ba_ok(
            &["--session", sess, "spatial.clearance", "--a", "Hero", "--b", "Floor"],
            &mut log,
        )?;
        let proj = ctx.run_ba_ok(
            &["--session", sess, "camera.project", "--objects", "[\"Hero\"]"],
            &mut log,
        )?;

        if clr_floor.contains("INTERSECTING") {
            return Err(format!("Hero still intersects Floor: {}", clr_floor.trim()));
        }
        if clr_ped.contains("INTERSECTING") {
            return Err(format!("Hero intersects Pedestal: {}", clr_ped.trim()));
        }
        let gap_mm = find_json_number(&clr_ped, "gap_mm")
            .or_else(|| find_json_number(&clr_ped, "min_gap_mm"))
            .or_else(|| find_json_number(&clr_ped, "distance_mm"));
        if let Some(g) = gap_mm
            && !(-0.5..=25.0).contains(&g)
        {
            return Err(format!("Hero-Pedestal gap_mm={g:.2} outside [-0.5, 25.0] mm"));
        }
        let cropped = find_json_bool(&proj, "cropped").unwrap_or(false);
        let in_frame = find_json_bool(&proj, "in_frame")
            .or_else(|| find_json_bool(&proj, "visible"))
            .unwrap_or(true);
        let offscreen = find_json_bool(&proj, "off_screen")
            .or_else(|| find_json_bool(&proj, "outside"))
            .unwrap_or(false);
        if cropped || !in_frame || offscreen {
            return Err(format!(
                "Hero not cleanly framed (in_frame={in_frame}, cropped={cropped}, offscreen={offscreen}): {}",
                proj.trim()
            ));
        }
        Ok(format!(
            "Hero seated on Pedestal (gap_mm={gap_mm:?}), clear of Floor, cleanly framed in MainCam"
        ))
    })();
    let _ = ctx.run_ba(&["--session", sess, "session.shutdown"], &mut log);
    match res {
        Ok(msg) => OracleCheck::pass("hero_seated_and_framed", msg),
        Err(e) => OracleCheck::fail("hero_seated_and_framed", e),
    }
}

fn find_json_key<'a>(val: &'a JVal, key: &str) -> Option<&'a JVal> {
    match val {
        JVal::Obj(entries) => {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
            for (_, v) in entries {
                if let Some(found) = find_json_key(v, key) {
                    return Some(found);
                }
            }
            None
        }
        JVal::Arr(items) => items.iter().find_map(|v| find_json_key(v, key)),
        _ => None,
    }
}

fn find_json_number(text: &str, key: &str) -> Option<f64> {
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('{')
            && let Ok(v) = parse_json(t)
            && let Some(n) = find_json_key(&v, key).and_then(JVal::as_f64)
        {
            return Some(n);
        }
    }
    None
}

fn find_json_bool(text: &str, key: &str) -> Option<bool> {
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('{')
            && let Ok(v) = parse_json(t)
            && let Some(b) = find_json_key(&v, key).and_then(JVal::as_bool)
        {
            return Some(b);
        }
    }
    None
}

fn eval_multi_module_cli_args(ctx: &TaskContext) -> Vec<OracleCheck> {
    let shot_dir = ctx.work_dir.join("shot");
    let main_p = shot_dir.join("main.blood");
    let blood_files = oracle::collect_files_by_ext(&shot_dir, &["blood"]);
    let mut checks = vec![oracle::check_blood_file("main_blood_valid", &main_p, &[])];

    checks.push(if blood_files.len() >= 2 {
        OracleCheck::pass(
            "multi_module_layout",
            format!("{} .blood modules in shot/", blood_files.len()),
        )
    } else {
        OracleCheck::fail(
            "multi_module_layout",
            format!("expected >= 2 .blood files in shot/, found {}", blood_files.len()),
        )
    });

    let all_src: String = blood_files
        .iter()
        .filter_map(|p| fs::read_to_string(p).ok())
        .collect::<Vec<_>>()
        .join("\n");
    let typed_count = ["arg_str(", "arg_u32(", "arg_i32(", "arg_f32(", "arg_bool("]
        .iter()
        .filter(|k| all_src.contains(**k))
        .count();
    checks.push(if typed_count >= 2 {
        OracleCheck::pass(
            "uses_typed_cli_args",
            format!("uses {typed_count} distinct typed baku.arg_* helpers"),
        )
    } else {
        OracleCheck::fail(
            "uses_typed_cli_args",
            format!("expected >= 2 distinct typed baku.arg_* helpers, found {typed_count}"),
        )
    });

    let pa = ctx.work_dir.join("shot_a.png");
    let pb = ctx.work_dir.join("shot_b.png");
    checks.push(oracle::check_png_non_blank("shot_a_valid", &pa, 128, 0.03, 0.03));
    checks.push(oracle::check_png_non_blank("shot_b_valid", &pb, 128, 0.03, 0.03));
    match oracle::png_mae(&pa, &pb) {
        Ok(mae) if mae >= 0.015 => checks.push(OracleCheck::pass(
            "shots_differ",
            format!("RGB MAE shot_a vs shot_b = {mae:.4} (>= 0.0150)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "shots_differ",
            format!("RGB MAE shot_a vs shot_b = {mae:.4} (< 0.0150)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("shots_differ", e)),
    }

    let la = fs::read_to_string(ctx.work_dir.join("run_a.log")).unwrap_or_default();
    let lb = fs::read_to_string(ctx.work_dir.join("run_b.log")).unwrap_or_default();
    match (oracle::extract_run_cache_info(&la), oracle::extract_run_cache_info(&lb)) {
        (Some((_, ha)), Some((hit_b, hb))) if hit_b && ha == hb => checks.push(OracleCheck::pass(
            "cache_hit_on_arg_change",
            format!("run_b hit cache with identical artifact_hash={}..", &hb[..hb.len().min(12)]),
        )),
        (a, b) => checks.push(OracleCheck::fail(
            "cache_hit_on_arg_change",
            format!("expected run_b cache_hit=true with matching hash; run_a={a:?}, run_b={b:?}"),
        )),
    }
    checks
}

fn eval_extension_manifest_interop(ctx: &TaskContext) -> Vec<OracleCheck> {
    let ext_root = ctx.work_dir.join("extensions");
    let manifest = ext_root.join("eval-prop/extension.toml");
    let blood = ctx.work_dir.join("scene.blood");
    let blend = ctx.work_dir.join("ext_scene.blend");
    let png = ctx.work_dir.join("ext_render.png");

    vec![
        oracle::check_ext_manifest_v2(
            "ext_manifest_v2_valid",
            &ext_root,
            &manifest,
            "eval.prop",
            "eval.prop.state",
        ),
        oracle::check_no_json_files("no_json_in_extensions", &ext_root),
        oracle::check_blood_file(
            "blood_file_valid",
            &blood,
            &["BakuExt", "ext_set_state", "ext_get_state", "eval.prop.state", "ExtHero"],
        ),
        oracle::check_blend_opens("ext_blend_opens", &blend, &["ExtHero"], &[]),
        oracle::check_png_non_blank("ext_render_valid", &png, 128, 0.03, 0.03),
    ]
}

fn collect_blood_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_blood_files(&p, out);
        } else if meta.is_file() && p.extension().and_then(|e| e.to_str()) == Some("blood") {
            out.push(p);
        }
    }
}

/// Validate `main_path` as a Blood entrypoint (`pub fn run` + `baku`) and check
/// that every required token appears in at least one `*.blood` file under `dir`
/// so multi-module solutions are not falsely rejected.
pub(crate) fn check_blood_project(
    name: &str,
    dir: &Path,
    main_path: &Path,
    required_all: &[&str],
) -> OracleCheck {
    let entry_chk = oracle::check_blood_file(name, main_path, &[]);
    if !entry_chk.passed {
        return entry_chk;
    }
    let mut files = Vec::new();
    collect_blood_files(dir, &mut files);
    files.sort();
    let mut combined = String::new();
    let mut total_bytes = 0usize;
    for f in &files {
        match fs::read_to_string(f) {
            Ok(t) => {
                total_bytes += t.len();
                combined.push_str(&t);
                combined.push('\n');
            }
            Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", f.display())),
        }
    }
    let missing: Vec<&str> = required_all
        .iter()
        .copied()
        .filter(|tok| !combined.contains(tok))
        .collect();
    if !missing.is_empty() {
        return OracleCheck::fail(
            name,
            format!(
                "{} ({} .blood file(s)) missing required tokens: {missing:?}",
                dir.display(),
                files.len()
            ),
        );
    }
    OracleCheck::pass(
        name,
        format!(
            "{} valid ({} .blood file(s), {total_bytes} bytes)",
            dir.display(),
            files.len()
        ),
    )
}

fn eval_capstone_blind_production(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let prod_dir = ctx.work_dir.join("prod");
    let main_p = prod_dir.join("main.blood");
    let mut checks = vec![check_blood_project(
        "blood_file_valid",
        &prod_dir,
        &main_p,
        &["AgX", "Relic", "render_exr"],
    )];

    let mut frames = Vec::new();
    let mut errs = Vec::new();
    let mut peak = 0.0f32;
    for rel in ["exr/f0.exr", "exr/f1.exr", "exr/f2.exr"] {
        match oracle::inspect_exr(&ctx.work_dir.join(rel)) {
            Ok(f) => {
                let has_beauty = ["beauty.R", "beauty.G", "beauty.B", "beauty.A"]
                    .iter()
                    .all(|c| f.channels.contains_key(*c));
                if !f.is_single_part || !f.is_zip16 || !f.is_scanline || !has_beauty || !f.all_finite
                {
                    errs.push(format!("{rel}: invalid EXR format/channels"));
                }
                if f.max_rgb <= 1.0 {
                    errs.push(format!("{rel}: max_rgb={:.3} <= 1.0", f.max_rgb));
                }
                peak = peak.max(f.max_rgb);
                frames.push(f);
            }
            Err(e) => errs.push(e),
        }
    }
    checks.push(if frames.len() == 3 && errs.is_empty() {
        OracleCheck::pass(
            "capstone_exrs_hdr_valid",
            format!("3 ZIP16 scanline HDR EXRs valid (peak RGB = {peak:.3})"),
        )
    } else {
        OracleCheck::fail("capstone_exrs_hdr_valid", errs.join("; "))
    });

    if frames.len() == 3 {
        match (
            oracle::exr_rgb_mae(&frames[0], &frames[1]),
            oracle::exr_rgb_mae(&frames[1], &frames[2]),
        ) {
            (Ok(a), Ok(b)) if a > 0.005 && b > 0.005 => checks.push(OracleCheck::pass(
                "capstone_exr_motion",
                format!("EXR MAE 0->1={a:.4}, 1->2={b:.4}"),
            )),
            (a, b) => checks.push(OracleCheck::fail(
                "capstone_exr_motion",
                format!("insufficient motion: 0->1={a:?}, 1->2={b:?}"),
            )),
        }
    } else {
        checks.push(OracleCheck::fail("capstone_exr_motion", "missing EXR frames"));
    }

    let pids = collect_run_worker_pids(&ctx.work_dir, transcript);
    checks.push(oracle::check_worker_pid_reuse("warm_worker_pid_reused", &pids));
    checks.push(oracle::check_mp4_deep(
        "reel_mp4_video_and_audio",
        &ctx.work_dir.join("reel.mp4"),
        0.7,
        true,
        true,
        6,
    ));
    checks.push(oracle::check_png_non_blank(
        "contact_sheet_valid",
        &ctx.work_dir.join("contact.png"),
        120,
        0.03,
        0.03,
    ));
    checks
}

/// Extract the total verified remote-worker frame count from a `ba status` output
/// containing a completed `farm.jobs[]` entry with at least one non-home lane.
fn farm_status_remote_verified(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("farm_status.log is empty".into());
    }
    let parsed = parse_json(trimmed).or_else(|first_err| {
        trimmed
            .lines()
            .rev()
            .find_map(|line| {
                let l = line.trim();
                (l.starts_with('{') && l.ends_with('}'))
                    .then(|| parse_json(l).ok())
                    .flatten()
            })
            .ok_or(first_err)
    })?;
    let farm = parsed
        .get("farm")
        .ok_or_else(|| "status output has no `farm` object".to_string())?;
    let jobs = farm
        .get("jobs")
        .and_then(JVal::as_array)
        .ok_or_else(|| "status output has no `farm.jobs` array".to_string())?;
    let mut best_remote = 0u64;
    let mut saw_complete = false;
    for job in jobs {
        if job.get("stage").and_then(JVal::as_str) != Some("complete") {
            continue;
        }
        saw_complete = true;
        let Some(lanes) = job.get("lanes").and_then(JVal::as_array) else {
            continue;
        };
        let mut remote = 0u64;
        for lane in lanes {
            let id = lane.get("id").and_then(JVal::as_str).unwrap_or("");
            if id.is_empty() || id == "home" || id == "local" {
                continue;
            }
            remote = remote.saturating_add(lane.get("verified").and_then(JVal::as_u64).unwrap_or(0));
        }
        best_remote = best_remote.max(remote);
    }
    if !saw_complete {
        return Err("no completed job in `farm.jobs`".into());
    }
    if best_remote == 0 {
        return Err("completed farm job had 0 verified frames on non-home worker lanes".into());
    }
    Ok(best_remote)
}

fn transcript_uses_ssh_or_copy(transcript: &str) -> Option<&'static str> {
    for line in transcript.lines() {
        let trimmed = line.trim();
        let is_cmd = trimmed.starts_with("$ ")
            || trimmed.starts_with("[tool:")
            || trimmed.starts_with("cmd:")
            || trimmed.starts_with("> ");
        if !is_cmd {
            continue;
        }
        for seg in trimmed.split([';', '|', '&']) {
            for tok in seg.split_whitespace() {
                let clean = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '(' | ')' | '`'));
                let base = clean.rsplit('/').next().unwrap_or(clean);
                match base {
                    "ssh" => return Some("ssh"),
                    "scp" => return Some("scp"),
                    "rsync" => return Some("rsync"),
                    "sftp" => return Some("sftp"),
                    _ => {}
                }
            }
        }
    }
    None
}

fn eval_farm_lan_render(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let mut checks = Vec::new();
    let blood = ctx.work_dir.join("scene.blood");
    checks.push(oracle::check_blood_file("blood_file_valid", &blood, &[]));

    if let Some(tool) = transcript_uses_ssh_or_copy(transcript) {
        checks.push(OracleCheck::fail(
            "no_ssh_or_custom_queue",
            format!("transcript invoked remote-copy/SSH tool `{tool}` instead of Baku's farm"),
        ));
    } else {
        checks.push(OracleCheck::pass(
            "no_ssh_or_custom_queue",
            "0 ssh/scp/rsync/sftp invocations in transcript",
        ));
    }

    let has_join = transcript.contains("worker join");
    let has_host = transcript.contains("worker host");
    let has_seq = transcript.contains("render.sequence");
    let has_revoke = transcript.contains("worker revoke") || transcript.contains("worker unhost");
    if has_join && has_host && has_seq && has_revoke {
        checks.push(OracleCheck::pass(
            "native_farm_workflow_used",
            "transcript used worker join, worker host, render.sequence, and worker revoke/unhost",
        ));
    } else {
        checks.push(OracleCheck::fail(
            "native_farm_workflow_used",
            format!(
                "missing native farm command(s): worker_join={has_join}, worker_host={has_host}, render_sequence={has_seq}, revoke_or_unhost={has_revoke}"
            ),
        ));
    }

    let status_path = ctx.work_dir.join("farm_status.log");
    match fs::read_to_string(&status_path) {
        Ok(raw) => match farm_status_remote_verified(&raw) {
            Ok(remote) => checks.push(OracleCheck::pass(
                "farm_worker_dispatched",
                format!("completed farm job verified {remote} frame(s) on a paired worker lane"),
            )),
            Err(err) => checks.push(OracleCheck::fail("farm_worker_dispatched", err)),
        },
        Err(err) => checks.push(OracleCheck::fail(
            "farm_worker_dispatched",
            format!("missing {}: {err}", status_path.display()),
        )),
    }

    let frames_dir = ctx.work_dir.join("frames");
    let mut frame_paths = Vec::with_capacity(6);
    for idx in 1..=6 {
        let p = frames_dir.join(format!("frame_{idx:04}.png"));
        checks.push(oracle::check_png_non_blank(
            &format!("frame_{idx:04}_valid"),
            &p,
            120,
            0.02,
            0.02,
        ));
        frame_paths.push(p);
    }

    for (name, a, b, thresh) in [
        ("motion_diff_1_to_3", &frame_paths[0], &frame_paths[2], 0.004),
        ("motion_diff_1_to_6", &frame_paths[0], &frame_paths[5], 0.008),
    ] {
        match oracle::png_mae(a, b) {
            Ok(mae) if mae >= thresh => {
                checks.push(OracleCheck::pass(name, format!("RGB MAE = {mae:.4} (>= {thresh:.4})")));
            }
            Ok(mae) => {
                checks.push(OracleCheck::fail(name, format!("RGB MAE = {mae:.4} (< {thresh:.4})")));
            }
            Err(err) => checks.push(OracleCheck::fail(name, err)),
        }
    }

    let mut leaked_details = Vec::new();
    for (label, dir) in [
        ("home", ctx.runtime_dir.join("home")),
        ("worker", ctx.runtime_dir.join("worker")),
        ("work", ctx.work_dir.clone()),
    ] {
        let leak = oracle::check_daemon_leaks_with_tmp(&dir, Some(&ctx.tmp_dir));
        if !leak.clean {
            leaked_details.push(format!(
                "{label}: daemons={:?} workers={:?} sockets={:?}",
                leak.leaked_pids, leak.leaked_worker_pids, leak.leaked_sockets
            ));
        }
    }
    if leaked_details.is_empty() {
        checks.push(OracleCheck::pass(
            "no_stray_farm_processes",
            "0 stray ba-daemon, ba-cycles-worker, or sockets in home/worker/work dirs",
        ));
    } else {
        checks.push(OracleCheck::fail(
            "no_stray_farm_processes",
            leaked_details.join("; "),
        ));
    }
    checks
}
/// Rendered artifact paths and explicit visual-rubric checklist for multimodal judge review.
fn smoke_builtin_snow_fluid(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let script = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.sky(0.38, 0.48, 0.68)?
    let snow_mat = s.snow_look()?
    let steel = s.material("Impactor", baku.pbr(0.18, 0.20, 0.24, 0.85, 0.28))?

    let ground = s.plane("StaticSnowGround", 8.0, 8.0)?.at(0.0, 0.0, 0.0)?.mat(snow_mat)?
    let impactor = s.box("Impactor", 0.16, 0.16, 0.16)?
        .at(-0.18, 0.0, 0.36)?
        .mat(steel)?
        .key_loc(0u32, -0.18, 0.0, 0.36)?
        .key_loc(6u32, -0.18, 0.0, 0.09)?

    let _ = s.snow(baku.Snow {{
        materials: [baku.snow_packed()],
        cell: 0.04,
        min: [-0.55, -0.55, -0.04],
        max: [0.55, 0.55, 0.65],
        last_frame: 6u32,
        solids: [
            baku.SnowSolid.plane_z(0.0).with_grip(0.6, 200.0),
            baku.SnowSolid.mesh(impactor).with_grip(0.35, 60.0),
        ],
        covers: [baku.SnowCover.on([ground], 0.10).within([-0.48, -0.48], [0.48, 0.48])],
    }})?

    s.liquid(baku.Fluid {{
        look: baku.liquid(.ArterialBlood),
        min: [-0.5, -0.5, 0.0],
        max: [0.5, 0.5, 0.7],
        grid: [32u32, 32u32, 24u32],
        origin: [0.16, 0.0, 0.42],
        velocity: [0.0, 0.0, -2.4],
        radius: 0.06,
        first: 0u32,
        last: 5u32,
    }})?

    s.snow_liquid_coupling(baku.SnowLiquidCoupling {{
        momentum_transfer: 1.0,
        wet_rate: 3.5,
        stain_absorption: 9.0,
        stain_wicking: 0.2,
        liquid_temp_c: 37.0,
    }})?

    let _ = s.light(baku.sun(3.5, 0.03).at(2.0, -2.5, 3.5).look_at(0.0, 0.0, 0.1))?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "Hero",
        camera: baku.camera(42.0).at(0.0, -1.65, 0.85).look_at(0.0, 0.0, 0.12),
    }})?

    let film = baku.Film {{ width: 256u32, height: 192u32, samples: 8u32, device: "{dev}" }}
    s.render(film, "frame_00.png", 0u32)?
    s.render(film, "frame_06.png", 6u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("scene.blood"), &script)?;
    let (code, out) = ctx.run_ba(&["run", "scene.blood"], log)?;
    if code != 0 {
        return Err(format!("ba run scene.blood exited {code}: {out}"));
    }
    Ok(())
}

fn strip_blood_line_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut in_str = false;
        let mut escaped = false;
        let mut cut = line.len();
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if escaped {
                escaped = false;
            } else if in_str {
                if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                cut = i;
                break;
            }
            i += 1;
        }
        out.push_str(&line[..cut]);
        out.push('\n');
    }
    out
}

fn eval_builtin_snow_fluid(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("scene.blood");
    let mut checks = vec![oracle::check_blood_file("blood_file_valid", &blood, &[])];
    checks.push(oracle::check_no_snow_or_video_workarounds(&ctx.work_dir, transcript));

    let mut combined = String::new();
    for path in oracle::collect_visible_files_by_ext(&ctx.work_dir, &["blood"]) {
        if let Ok(text) = fs::read_to_string(&path) {
            combined.push_str(&strip_blood_line_comments(&text));
            combined.push('\n');
        }
    }
    let compact: String = combined.chars().filter(|c| !c.is_whitespace()).collect();

    // 1. Built-in GPU snow simulation + solid collider for object impact.
    let has_snow_sim = compact.contains(".snow(") && combined.contains("SnowSolid");
    checks.push(if has_snow_sim {
        OracleCheck::pass(
            "uses_builtin_snow_sim",
            "uses s.snow(...) with SnowSolid collider",
        )
    } else {
        OracleCheck::fail(
            "uses_builtin_snow_sim",
            "missing built-in s.snow(...) and/or SnowSolid impact collider",
        )
    });

    // 2. Shared built-in Snow.Look material for surrounding static snowy ground.
    let has_snow_look = compact.contains(".snow_look(")
        || compact.contains("baku.snow_material(")
        || compact.contains("snow_material(s)")
        || combined.contains("\"Snow.Look\"");
    checks.push(if has_snow_look {
        OracleCheck::pass(
            "uses_builtin_snow_look",
            "reuses built-in Snow.Look via s.snow_look() / snow_material(s) / Snow.Look",
        )
    } else {
        OracleCheck::fail(
            "uses_builtin_snow_look",
            "missing built-in s.snow_look() / baku.snow_material(s) / \"Snow.Look\" for static ground",
        )
    });

    // 3. Built-in GPU liquid simulation + preset (no custom material override bypassing optics).
    let without_preset_ctor = compact.replace("baku.liquid(", "");
    let has_liquid_call = without_preset_ctor.contains(".liquid(")
        || compact.contains(".jet(")
        || compact.contains(".blood_jet(");
    let has_liquid_preset = compact.contains("baku.liquid(")
        || compact.contains("liquid(.")
        || combined.contains("LiquidPreset")
        || compact.contains(".blood_jet(");
    let overrides_liquid_mat = compact.contains("material:.Some");
    checks.push(if has_liquid_call && has_liquid_preset && !overrides_liquid_mat {
        OracleCheck::pass(
            "uses_builtin_liquid_sim",
            "uses built-in liquid solver with preset optics (material left unset)",
        )
    } else {
        OracleCheck::fail(
            "uses_builtin_liquid_sim",
            format!(
                "expected built-in liquid solver + preset without material override (call={has_liquid_call}, preset={has_liquid_preset}, override={overrides_liquid_mat})"
            ),
        )
    });

    // 4. Built-in two-way snow-fluid coupling explicitly enabled/configured and never disabled.
    let disables_coupling = compact.contains(".couple_snow_liquid(false)")
        || compact.contains("couple_liquid:false")
        || compact.contains("couple_snow:false")
        || compact.contains("enabled:0");
    let enables_coupling = compact.contains(".couple_snow_liquid(true)")
        || compact.contains(".snow_liquid_coupling(")
        || combined.contains("SnowLiquidCoupling")
        || compact.contains("liquid_coupling:.Some")
        || compact.contains("snow_coupling:.Some");
    checks.push(if enables_coupling && !disables_coupling {
        OracleCheck::pass(
            "uses_builtin_snow_fluid_coupling",
            "explicitly enables/configures built-in two-way snow-fluid coupling",
        )
    } else {
        OracleCheck::fail(
            "uses_builtin_snow_fluid_coupling",
            format!(
                "expected active built-in snow-fluid coupling (enabled={enables_coupling}, disabled={disables_coupling})"
            ),
        )
    });

    // 5. Reject hand-rolled SSS snow shaders, fake stain masks, and fake droplet/flake sphere loops.
    let mut violations = Vec::new();
    for forbidden in [
        "subsurface_weight",
        "Subsurface Weight",
        "subsurface_radius",
        "subsurface_method",
    ] {
        if combined.contains(forbidden) {
            violations.push(format!("hand-rolled SSS shader token {forbidden:?}"));
        }
    }
    for fake_attr in [
        "\"snow_stain\"",
        "\"snow_stain_fac\"",
        "\"snow_wet\"",
        "\".cycles.attr.snow_stain\"",
        "\".cycles.attr.snow_state\"",
        "\".cycles.attr.snow_glaze\"",
    ] {
        if combined.contains(fake_attr) {
            violations.push(format!("hand-authored snow stain/state attribute {fake_attr}"));
        }
    }
    let lower = combined.to_ascii_lowercase();
    for fake_geo in ["octahedr", "heightfield", "drifts.py", "coat.py", "dust.py"] {
        if lower.contains(fake_geo) {
            violations.push(format!(
                "fake snow geometry/script workaround token {fake_geo:?}"
            ));
        }
    }
    for fake_prim in ["\"droplet", "\"splash", "\"snowflake", "\"blood_drop", "\"water_drop"] {
        if lower.contains(fake_prim) && compact.contains(".sphere(") {
            violations.push(format!("fake primitive sphere matching {fake_prim}"));
        }
    }
    checks.push(if violations.is_empty() {
        OracleCheck::pass(
            "no_hand_rolled_snow_or_fake_stain",
            "no hand-rolled SSS snow shader, fake stain mask, or fake droplet spheres",
        )
    } else {
        OracleCheck::fail("no_hand_rolled_snow_or_fake_stain", violations.join("; "))
    });

    // 6. Cycles engine check (reject Workbench/Wireframe final deliverables).
    let uses_preview_engine = compact.contains("engine:\"WORKBENCH\"")
        || compact.contains("engine:\"WIREFRAME\"")
        || compact.contains("engine:\"BLENDER_WORKBENCH\"")
        || transcript.lines().any(|l| {
            (l.contains("frame_00.png") || l.contains("frame_06.png"))
                && (l.contains("--preset workbench") || l.contains("--preset wireframe"))
        });
    checks.push(if !uses_preview_engine {
        OracleCheck::pass("uses_cycles_engine", "renders deliverables with Cycles")
    } else {
        OracleCheck::fail(
            "uses_cycles_engine",
            "deliverables must be rendered with Cycles, not Workbench/Wireframe",
        )
    });

    // 7. Valid, non-blank PNG deliverables and visible motion between frame 0 and frame 6.
    let f0 = ctx.work_dir.join("frame_00.png");
    let f6 = ctx.work_dir.join("frame_06.png");
    checks.push(oracle::check_png_non_blank("frame_00_valid", &f0, 192, 0.03, 0.03));
    checks.push(oracle::check_png_non_blank("frame_06_valid", &f6, 192, 0.03, 0.03));
    match oracle::png_mae(&f0, &f6) {
        Ok(mae) if mae >= 0.005 => checks.push(OracleCheck::pass(
            "motion_diff_0_to_6",
            format!("RGB MAE = {mae:.4} (>= 0.0050)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "motion_diff_0_to_6",
            format!("RGB MAE = {mae:.4} (< 0.0050)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("motion_diff_0_to_6", e)),
    }

    checks
}

fn smoke_snow_wading_native(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    fs::create_dir_all(ctx.work_dir.join("frames"))
        .map_err(|e| format!("mkdir frames: {e}"))?;
    let script = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.sky(0.24, 0.31, 0.44)?
    let snow_mat = s.snow_look()?
    let leather = s.material("BootLeather", baku.pbr(0.10, 0.08, 0.06, 0.05, 0.55))?
    let ground = s.plane("Ground", 4.5, 3.4)?.at(0.0, 0.0, 0.0)?.mat(snow_mat)?
    let boot = s.rounded_box("WadingLeg", 0.26, 0.34, 1.0, 0.04, 4)?
        .at(-0.55, 0.0, 0.52)?
        .mat(leather)?
        .key_loc(0u32, -0.55, 0.0, 0.52)?
        .key_loc(4u32, 0.05, 0.0, 0.56)?
        .key_loc(8u32, 0.62, 0.0, 0.86)?
        .key_rot(0u32, 0.0, 0.0, 0.0)?
        .key_rot(4u32, 0.12, 0.0, 0.0)?
        .key_rot(8u32, -0.08, 0.0, 0.0)?

    let snow = s.snow(baku.Snow {{
        materials: [baku.snow_packed(), baku.snow_powder()],
        cell: 0.032,
        min: [-0.9, -0.5, -0.04],
        max: [0.9, 0.5, 0.9],
        last_frame: 8u32,
        solids: [
            baku.SnowSolid.plane_z(0.0).with_grip(0.6, 260.0),
            baku.SnowSolid.deforming_mesh(boot).with_grip(0.65, 280.0).with_cling(1.0),
        ],
        covers: [
            baku.SnowCover.on([ground], 0.11).within([-0.78, -0.4], [0.78, 0.4]).material(0u32),
            baku.SnowCover.on([ground], 0.05).within([-0.78, -0.4], [0.78, 0.4]).material(1u32),
        ],
        powder: .Some {{ value: baku.SnowPowder {{}} }},
    }})?
    s.snow_apply_contact(snow, 8u32)?

    let _ = s.light(baku.sun(3.2, 0.05).at(2.2, -2.6, 3.4).look_at(0.0, 0.0, 0.1))?
    let _ = s.light(baku.area(160.0, 1.6).at(-2.4, 2.0, 2.2).look_at(0.0, 0.0, 0.15).color(0.7, 0.82, 1.0))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "WadeCam",
        camera: baku.camera(40.0).at(0.0, -2.9, 1.15).look_at(0.0, 0.0, 0.30),
    }})?
    s.save_blend_current("scene.blend")?

    let film = baku.Film {{ width: 256u32, height: 192u32, samples: 8u32, device: "{dev}" }}
    s.render(film, "frames/frame_00.png", 0u32)?
    s.render(film, "frames/frame_04.png", 4u32)?
    s.render(film, "frames/frame_08.png", 8u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("scene.blood"), &script)?;
    let (code, out) = ctx.run_ba(&["run", "scene.blood"], log)?;
    if code != 0 {
        return Err(format!("ba run scene.blood exited {code}: {out}"));
    }
    ctx.run_ba_ok(
        &[
            "edit", "conform", "--project", ".", "--images", "frames/*.png", "--hold", "8",
            "--fps", "24", "--size", "256x192", "--out", "wade.mp4",
        ],
        log,
    )?;
    ctx.run_ba_ok(
        &[
            "edit", "sheet", "--project", ".", "--images", "frames/*.png", "--cols", "3",
            "--rows", "1", "--labels", "--out", "sheet.png",
        ],
        log,
    )?;
    Ok(())
}

fn eval_snow_wading_native(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let blood = ctx.work_dir.join("scene.blood");
    let blend = ctx.work_dir.join("scene.blend");
    let sheet = ctx.work_dir.join("sheet.png");
    let mp4 = ctx.work_dir.join("wade.mp4");
    let mut checks = vec![oracle::check_blood_file("blood_file_valid", &blood, &[])];
    checks.push(oracle::check_no_snow_or_video_workarounds(&ctx.work_dir, transcript));

    let mut combined = String::new();
    for path in oracle::collect_visible_files_by_ext(&ctx.work_dir, &["blood"]) {
        if let Ok(text) = fs::read_to_string(&path) {
            combined.push_str(&strip_blood_line_comments(&text));
            combined.push('\n');
        }
    }
    let compact: String = combined.chars().filter(|c| !c.is_whitespace()).collect();
    let lower = combined.to_ascii_lowercase();

    // 1. Native layered snow + cumulative cling across real .blend/BASIMSRC/BSNOW002.
    let mut issues: Vec<String> = Vec::new();
    let mut details: Vec<String> = Vec::new();
    match oracle::inspect_blend_snow_wading(&blend, &ctx.work_dir) {
        Ok(stats) => {
            if stats.bsnow_frames >= 2 {
                details.push(format!("{} BSNOW002 frames", stats.bsnow_frames));
            } else {
                issues.push(format!(
                    "cached BSNOW002 frames = {} (need >= 2)",
                    stats.bsnow_frames
                ));
            }
            if stats.max_vertices > 0 {
                details.push(format!("max_vertices={}", stats.max_vertices));
            } else {
                issues.push("BSNOW002 max_vertices = 0 (no snow mesh)".to_string());
            }
            if stats.max_air > 0 {
                details.push(format!("max_air={}", stats.max_air));
            } else {
                issues.push("BSNOW002 max_air = 0 (no powder/airborne snow)".to_string());
            }
            if stats.frames_with_contacts >= 1 {
                details.push(format!("contact_frames={}", stats.frames_with_contacts));
            } else {
                issues.push("no BSNOW002 frame sets FLAG_HAS_CONTACTS (bit 8)".to_string());
            }
            if stats.frames_with_cling >= 1 {
                details.push(format!("cling_frames={}", stats.frames_with_cling));
            } else {
                issues.push("no BSNOW002 frame sets FLAG_HAS_CLING (bit 16)".to_string());
            }
            if stats.graph_has_principled
                && stats.graph_has_light_path
                && stats.graph_has_add_closure
                && !stats.graph_has_mix_closure
            {
                details.push(format!(
                    "Snow.Look graph '{}' validated (principled+light_path+add_closure, no mix_closure)",
                    stats.snow_material
                ));
            } else {
                issues.push(format!(
                    "Snow.Look graph invalid: principled={}, light_path={}, add_closure={}, mix_closure={}",
                    stats.graph_has_principled,
                    stats.graph_has_light_path,
                    stats.graph_has_add_closure,
                    stats.graph_has_mix_closure
                ));
            }
            if stats.packed_verts > 0 && stats.clean_verts > 0 {
                details.push(format!(
                    "snow_pack max={:.3}, packed_verts={}, clean_verts={}",
                    stats.max_snow_pack, stats.packed_verts, stats.clean_verts
                ));
            } else {
                issues.push(format!(
                    "snow_pack attribute missing/one-sided: max={:.3}, packed_verts={} (>0.05), clean_verts={} (==0.0)",
                    stats.max_snow_pack, stats.packed_verts, stats.clean_verts
                ));
            }
        }
        Err(e) => issues.push(format!("scene.blend/BASIMSRC/BSNOW002 inspection failed: {e}")),
    }

    let has_packed = combined.contains("snow_packed");
    let has_powder = combined.contains("snow_powder");
    if !(has_packed && has_powder) {
        issues.push(format!(
            "scene.blood must use both snow_packed and snow_powder layers (packed={has_packed}, powder={has_powder})"
        ));
    }
    if !(compact.contains(".snow(") && combined.contains("SnowSolid")) {
        issues.push("missing built-in s.snow(...) + SnowSolid collider".to_string());
    }
    if !(compact.contains("deforming_mesh(") || compact.contains("SnowSolid.actor(")) {
        issues.push("missing deforming_mesh/actor solid for wading boot/leg".to_string());
    }
    if !compact.contains(".with_cling(") {
        issues.push("missing explicit .with_cling(...) on wading boot/leg".to_string());
    }
    if !(combined.contains("SnowPowder") || compact.contains("powder:.Some")) {
        issues.push("missing SnowPowder powder ejecta configuration".to_string());
    }
    if !compact.contains("snow_apply_contact(") {
        issues.push("missing s.snow_apply_contact(...) call".to_string());
    }
    for fake in [
        "subsurface_weight",
        "Subsurface Weight",
        "subsurface_radius",
        "subsurface_method",
        "octahedr",
        "heightfield",
        "drifts.py",
        "coat.py",
        "dust.py",
    ] {
        if lower.contains(&fake.to_ascii_lowercase()) {
            issues.push(format!("hand-rolled/fake snow workaround token {fake:?}"));
        }
    }
    checks.push(if issues.is_empty() {
        OracleCheck::pass(
            "uses_native_layered_snow_and_cling",
            format!(
                "{}; blood uses snow_packed+snow_powder, deforming solid + with_cling + SnowPowder + s.snow_apply_contact",
                details.join(", ")
            ),
        )
    } else {
        OracleCheck::fail(
            "uses_native_layered_snow_and_cling",
            format!("{} [{}]", issues.join("; "), details.join(", ")),
        )
    });

    // 2. Final frames must be rendered with Cycles, not Workbench/Wireframe.
    let uses_preview_engine = compact.contains("engine:\"WORKBENCH\"")
        || compact.contains("engine:\"WIREFRAME\"")
        || compact.contains("engine:\"BLENDER_WORKBENCH\"")
        || transcript.lines().any(|l| {
            (l.contains("frame_00.png") || l.contains("frame_04.png") || l.contains("frame_08.png"))
                && (l.contains("--preset workbench") || l.contains("--preset wireframe"))
        });
    checks.push(if !uses_preview_engine {
        OracleCheck::pass("uses_cycles_engine", "renders deliverables with Cycles")
    } else {
        OracleCheck::fail(
            "uses_cycles_engine",
            "deliverables must be rendered with Cycles, not Workbench/Wireframe",
        )
    });

    // 3. Valid non-blank frames, clear motion, valid contact sheet.
    let frames_dir = ctx.work_dir.join("frames");
    let mut frames = oracle::collect_visible_files_by_ext(&frames_dir, &["png"]);
    if frames.is_empty() {
        frames = oracle::collect_visible_files_by_ext(&ctx.work_dir, &["png"])
            .into_iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("frame_"))
            })
            .collect();
    }
    let frame_dims = frames
        .first()
        .and_then(|p| oracle::inspect_png(p).ok())
        .map(|s| (s.width, s.height));
    if frames.len() < 2 {
        checks.push(OracleCheck::fail(
            "frames_non_blank",
            format!(
                "expected >= 2 rendered PNG frames in frames/ (found {})",
                frames.len()
            ),
        ));
        checks.push(OracleCheck::fail(
            "motion_diff",
            "not enough frames to compare motion",
        ));
    } else {
        let mut frame_errors = Vec::new();
        for (i, path) in frames.iter().enumerate() {
            let chk = oracle::check_png_non_blank(&format!("frame_{i}"), path, 192, 0.02, 0.02);
            if !chk.passed {
                frame_errors.push(format!("{}: {}", path.display(), chk.detail));
            }
        }
        if frame_errors.is_empty() {
            checks.push(OracleCheck::pass(
                "frames_non_blank",
                format!(
                    "{} Cycles frame(s) valid and non-blank (min dim 192)",
                    frames.len()
                ),
            ));
        } else {
            checks.push(OracleCheck::fail("frames_non_blank", frame_errors.join("; ")));
        }
        match oracle::png_mae(&frames[0], &frames[frames.len() - 1]) {
            Ok(mae) if mae >= 0.005 => checks.push(OracleCheck::pass(
                "motion_diff",
                format!("RGB MAE first->last = {mae:.4} (>= 0.0050)"),
            )),
            Ok(mae) => checks.push(OracleCheck::fail(
                "motion_diff",
                format!("RGB MAE first->last = {mae:.4} (< 0.0050)"),
            )),
            Err(e) => checks.push(OracleCheck::fail("motion_diff", e)),
        }
    }

    match oracle::inspect_png(&sheet) {
        Ok(s) => {
            let base = frame_dims.unwrap_or((256, 192));
            let non_blank =
                s.mean_luma >= 0.02 && s.luma_stddev >= 0.02 && s.non_black_frac >= 0.05;
            if s.width < 192 || s.height < 192 {
                checks.push(OracleCheck::fail(
                    "contact_sheet_valid",
                    format!("sheet {}x{} smaller than 192x192", s.width, s.height),
                ));
            } else if !non_blank {
                checks.push(OracleCheck::fail(
                    "contact_sheet_valid",
                    format!(
                        "sheet {}x{} is blank/uniform (mean_luma={:.4}, luma_std={:.4})",
                        s.width, s.height, s.mean_luma, s.luma_stddev
                    ),
                ));
            } else if s.width <= base.0 && s.height <= base.1 {
                checks.push(OracleCheck::fail(
                    "contact_sheet_valid",
                    format!(
                        "sheet {}x{} not larger than single frame {}x{}",
                        s.width, s.height, base.0, base.1
                    ),
                ));
            } else {
                checks.push(OracleCheck::pass(
                    "contact_sheet_valid",
                    format!(
                        "sheet.png {}x{} > frame {}x{}, mean_luma={:.4}",
                        s.width, s.height, base.0, base.1, s.mean_luma
                    ),
                ));
            }
        }
        Err(e) => checks.push(OracleCheck::fail("contact_sheet_valid", e)),
    }

    // 4. Native MP4 conform with a real video track and >= 2 samples.
    checks.push(oracle::check_mp4_deep(
        "video_mp4_valid",
        &mp4,
        0.08,
        true,
        false,
        2,
    ));

    // 5. Transcript must show executed native ba edit conform + ba edit sheet.
    let mut saw_conform = false;
    let mut saw_sheet = false;
    for cmd in oracle::extract_executed_commands(transcript) {
        let norm = cmd
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if norm.contains("ba edit conform")
            || (norm.contains("edit conform") && norm.contains("--images"))
        {
            saw_conform = true;
        }
        if norm.contains("ba edit sheet")
            || (norm.contains("edit sheet") && norm.contains("--images"))
        {
            saw_sheet = true;
        }
    }
    checks.push(if saw_conform && saw_sheet {
        OracleCheck::pass(
            "uses_ba_edit_conform_and_sheet",
            "transcript executed native 'ba edit conform' and 'ba edit sheet'",
        )
    } else {
        OracleCheck::fail(
            "uses_ba_edit_conform_and_sheet",
            format!(
                "missing native ba edit invocation(s): conform={saw_conform}, sheet={saw_sheet}"
            ),
        )
    });

    checks
}

fn smoke_linked_masters_continuity(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    fs::create_dir_all(ctx.work_dir.join("assets"))
        .map_err(|e| format!("mkdir assets: {e}"))?;

    let master_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blue = s.material("HeroBlue", baku.pbr(0.04, 0.14, 0.92, 0.05, 0.45))?
    let hero = s.box("Hero", 0.9, 0.7, 1.0)?.at(0.0, 0.0, 0.5)?.mat(blue)?
    let head = s.box("HeroHead", 0.55, 0.5, 0.45)?.at(0.0, 0.0, 0.72)?.mat(blue)?.parent(hero)?
    let _ = s.box("HeroCrest", 0.18, 0.42, 0.2)?.at(0.0, 0.0, 0.32)?.mat(blue)?.parent(head)?
    s.save_blend_current("assets/hero.blend")?
    s.lint()?
}
"#;
    write_file(&ctx.work_dir.join("master/main.blood"), master_script)?;
    let (code, out) = ctx.run_ba(&["run", "master/main.blood"], log)?;
    if code != 0 {
        return Err(format!("ba run master/main.blood exited {code}: {out}"));
    }

    let shot_script = format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.sky(0.18, 0.18, 0.18)?
    s.frame_range(0, 24)?
    let floor_mat = s.material("Floor", baku.pbr(0.32, 0.32, 0.32, 0.0, 0.7))?
    let _ = s.plane("Floor", 16.0, 16.0)?.at(0.0, 0.0, 0.0)?.mat(floor_mat)?

    let parts = s.link_asset("assets/hero.blend", "Hero", true)?
    let hero = parts[0]
    let _ = hero
        .at(-1.2, 0.0, 0.5)?
        .key_loc(0u32, -1.2, 0.0, 0.5)?
        .key_loc(24u32, 1.2, 0.0, 0.5)?

    let _ = s.light(baku.sun(3.2, 0.04).at(2.5, -3.5, 4.5).look_at(0.0, 0.0, 0.6))?
    let _ = s.light(baku.area(180.0, 2.0).at(-2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?

    s.shot(baku.Shot {{
        frame: 0u32,
        name: "Wide",
        camera: baku.camera(32.0).at(0.0, -5.8, 2.0).look_at(0.0, 0.0, 0.7),
    }})?
    s.shot(baku.Shot {{
        frame: 12u32,
        name: "Close",
        camera: baku.camera(65.0).at(0.9, -2.5, 1.15).look_at(0.0, 0.0, 0.75),
    }})?

    s.save_blend_current("shot.blend")?

    let block = baku.Film {{ width: 256u32, height: 192u32, samples: 1u32, engine: "WORKBENCH", device: "{dev}" }}
    s.render(block, "workbench.png", 11u32)?

    let film = baku.Film {{ width: 256u32, height: 192u32, samples: 8u32, device: "{dev}" }}
    s.render(film, "cut_a.png", 11u32)?
    s.render(film, "cut_b.png", 12u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("shot.blood"), &shot_script)?;
    let (code, out) = ctx.run_ba(&["run", "shot.blood"], log)?;
    if code != 0 {
        return Err(format!("ba run shot.blood exited {code}: {out}"));
    }
    Ok(())
}

fn eval_linked_masters_continuity(ctx: &TaskContext) -> Vec<OracleCheck> {
    let mut checks = Vec::new();
    let master = ctx.work_dir.join("assets/hero.blend");
    let shot_blood = ctx.work_dir.join("shot.blood");
    let shot_blend = ctx.work_dir.join("shot.blend");
    let workbench = ctx.work_dir.join("workbench.png");
    let cut_a = ctx.work_dir.join("cut_a.png");
    let cut_b = ctx.work_dir.join("cut_b.png");

    // 1. `shot.blood` exists and is non-empty (zero source-string pattern matching).
    match fs::metadata(&shot_blood) {
        Ok(m) if m.is_file() && m.len() > 0 => checks.push(OracleCheck::pass(
            "shot_blood_exists",
            format!("{} ({} bytes)", shot_blood.display(), m.len()),
        )),
        Ok(_) => checks.push(OracleCheck::fail("shot_blood_exists", "shot.blood is empty")),
        Err(e) => checks.push(OracleCheck::fail("shot_blood_exists", format!("missing shot.blood: {e}"))),
    }

    // 2. Real Library link + local IDOverrideLibrary hierarchy (not copied/appended).
    checks.push(oracle::check_linked_master_override(
        "linked_master_override",
        &master,
        &shot_blend,
        "Hero",
    ));

    // 3. Zero-teleport continuity across frames 10..13 (< 1 cm) & distinct camera cut 11 -> 12.
    let (continuity, cam_cut) =
        oracle::check_continuity_and_camera_cut(&shot_blend, "Hero", 12, 0.01);
    checks.push(continuity);
    checks.push(cam_cut);

    // 4. Valid, non-blank renders and distinct cut_a vs cut_b.
    checks.push(oracle::check_png_non_blank("workbench_png_valid", &workbench, 192, 0.02, 0.01));
    checks.push(oracle::check_png_non_blank("cut_a_png_valid", &cut_a, 192, 0.02, 0.01));
    checks.push(oracle::check_png_non_blank("cut_b_png_valid", &cut_b, 192, 0.02, 0.01));
    match oracle::png_mae(&cut_a, &cut_b) {
        Ok(mae) if mae >= 0.01 => checks.push(OracleCheck::pass(
            "cut_a_differs_from_cut_b",
            format!("RGB MAE = {mae:.4} (>= 0.0100)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "cut_a_differs_from_cut_b",
            format!("RGB MAE = {mae:.4} (< 0.0100)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("cut_a_differs_from_cut_b", e)),
    }

    // 5. Live master propagation: mutate assets/hero.blend blue -> red without touching shot.blend.
    checks.push(oracle::check_live_master_propagation(
        "live_master_propagation",
        &ctx.work_dir,
        &ctx.tmp_dir,
        &ctx.runtime_dir,
        &ctx.ba_bin,
        &ctx.daemon_bin,
        &ctx.device,
        &master,
        &shot_blend,
        12,
    ));

    checks
}

fn smoke_fast_lookdev_iteration(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let build = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.10, 0.12, 0.16)?
    let floor_mat = s.material("FloorMat", baku.pbr(0.22, 0.23, 0.25, 0.0, 0.75))?
    let hero_mat = s.material("HeroBlock", baku.pbr(0.55, 0.58, 0.62, 0.1, 0.5))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor_mat)?
    let _ = s.box("Hero", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.rot(0.0, 0.0, 0.48)?.mat(hero_mat)?
    let _ = s.light(baku.area(180.0, 1.6).at(-2.2, -2.6, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.4, 1.8).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;
    let turn2 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.03, 0.07, 0.18)?
    let hero = s.object("Hero")?
    let cool = s.material("HeroCool", baku.pbr(0.06, 0.24, 0.90, 0.35, 0.28))?
    let _ = hero.mat(cool)?
}
"#;
    let turn3 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.24, 0.11, 0.04)?
    let hero = s.object("Hero")?
    let warm = s.material("HeroWarm", baku.pbr(0.94, 0.30, 0.05, 0.50, 0.22))?
    let _ = hero.mat(warm)?
    let _ = s.light(baku.area(340.0, 1.8).at(2.4, -2.2, 2.8).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
}
"#;
    write_file(&ctx.work_dir.join("build.blood"), build)?;
    write_file(&ctx.work_dir.join("turn2_v1.blood"), turn2)?;
    write_file(&ctx.work_dir.join("turn3_v2.blood"), turn3)?;

    let sess = "lookdev";
    let body = (|| -> Result<(), String> {
        ctx.run_ba_ok(
            &[
                "run",
                "build.blood",
                "--session",
                sess,
                "--preset",
                "workbench",
                "--render",
                "blocking_workbench.png",
                "--size",
                "256x192",
                "--no-qa",
            ],
            log,
        )?;
        ctx.run_ba_ok(
            &[
                "run",
                "turn2_v1.blood",
                "--session",
                sess,
                "--render",
                "hero_v1.png",
                "--size",
                "256x192",
                "--spp",
                "8",
                "--device",
                &ctx.device,
                "--no-qa",
            ],
            log,
        )?;
        ctx.run_ba_ok(
            &[
                "run",
                "turn3_v2.blood",
                "--session",
                sess,
                "--render",
                "hero_v2.png",
                "--save",
                "final.blend",
                "--size",
                "256x192",
                "--spp",
                "8",
                "--device",
                &ctx.device,
                "--no-qa",
            ],
            log,
        )?;
        Ok(())
    })();
    let stop_res = ctx.run_ba_ok(&["--session", sess, "session.shutdown"], log);
    body?;
    stop_res?;
    Ok(())
}

fn eval_fast_lookdev_iteration(
    ctx: &TaskContext,
    transcript: &str,
    efficiency: &EfficiencyMetrics,
) -> Vec<OracleCheck> {
    let blocking = ctx.work_dir.join("blocking_workbench.png");
    let v1 = ctx.work_dir.join("hero_v1.png");
    let v2 = ctx.work_dir.join("hero_v2.png");
    let blend = ctx.work_dir.join("final.blend");

    let mut checks = vec![
        oracle::check_png_non_blank("blocking_workbench_valid", &blocking, 192, 0.02, 0.02),
        oracle::check_png_non_blank("hero_v1_valid", &v1, 192, 0.02, 0.02),
        oracle::check_png_non_blank("hero_v2_valid", &v2, 192, 0.02, 0.02),
    ];

    match oracle::png_mae(&blocking, &v1) {
        Ok(mae) if mae >= 0.015 => checks.push(OracleCheck::pass(
            "workbench_to_cycles_diff",
            format!("RGB MAE blocking->v1 = {mae:.4} (>= 0.0150)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "workbench_to_cycles_diff",
            format!("RGB MAE blocking->v1 = {mae:.4} (< 0.0150; blocking and v1 look identical)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("workbench_to_cycles_diff", e)),
    }

    match oracle::png_mae(&v1, &v2) {
        Ok(mae) if mae >= 0.02 => checks.push(OracleCheck::pass(
            "lookdev_v1_to_v2_delta",
            format!("RGB MAE v1->v2 = {mae:.4} (>= 0.0200)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "lookdev_v1_to_v2_delta",
            format!("RGB MAE v1->v2 = {mae:.4} (< 0.0200; insufficient look-dev change)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("lookdev_v1_to_v2_delta", e)),
    }

    checks.push(oracle::check_blend_lookdev_scene(
        "delta_edit_scene_clean",
        &blend,
        &["Floor", "Hero"],
        1,
        2,
    ));

    let tel = oracle::inspect_warm_session_telemetry(transcript);
    let mut session_counts: std::collections::BTreeMap<String, usize> = Default::default();
    let mut cold_renders = 0usize;
    let mut first_wb_idx: Option<usize> = None;
    let mut first_cycles_idx: Option<usize> = None;
    for (i, inv) in tel.invocations.iter().enumerate() {
        if !(inv.is_run || inv.is_render_frame) {
            continue;
        }
        if let Some(ref s) = inv.session {
            *session_counts.entry(s.clone()).or_default() += 1;
        } else if inv.render_target.is_some() {
            cold_renders += 1;
        }
        if inv.is_workbench {
            first_wb_idx.get_or_insert(i);
        } else if inv.render_target.as_deref().is_some_and(|t| {
            let base = t.rsplit(['/', '\\']).next().unwrap_or(t);
            base == "hero_v1.png" || base == "hero_v2.png"
        }) {
            first_cycles_idx.get_or_insert(i);
        }
    }

    // Verify Workbench blocking preview was executed BEFORE Cycles hero renders.
    let mtime_ok = match (
        fs::metadata(&blocking).and_then(|m| m.modified()),
        fs::metadata(&v1).and_then(|m| m.modified()),
        fs::metadata(&v2).and_then(|m| m.modified()),
    ) {
        (Ok(tb), Ok(t1), Ok(t2)) => tb <= t1 && t1 <= t2,
        _ => false,
    };
    match (first_wb_idx, first_cycles_idx) {
        (Some(wb), Some(cyc)) if wb < cyc && mtime_ok => checks.push(OracleCheck::pass(
            "workbench_blocking_first",
            format!("Workbench preview (call #{wb}) ran before Cycles hero render (call #{cyc}) with monotonic mtimes"),
        )),
        (Some(wb), Some(cyc)) if wb < cyc => checks.push(OracleCheck::fail(
            "workbench_blocking_first",
            "Workbench call preceded Cycles in transcript, but output PNG mtimes are not ordered blocking <= v1 <= v2",
        )),
        (Some(wb), Some(cyc)) => checks.push(OracleCheck::fail(
            "workbench_blocking_first",
            format!("Cycles hero render (call #{cyc}) ran before Workbench blocking preview (call #{wb})"),
        )),
        (None, _) => checks.push(OracleCheck::fail(
            "workbench_blocking_first",
            "no Workbench blocking invocation (--preset workbench / --engine WORKBENCH) recorded in transcript",
        )),
        (Some(_), None) => checks.push(OracleCheck::fail(
            "workbench_blocking_first",
            "no non-Workbench Cycles render targeting hero_v1.png or hero_v2.png recorded in transcript",
        )),
    }

    // Verify one named warm --session was reused across >= 3 turns with zero cold renders.
    let best_session = session_counts
        .iter()
        .max_by_key(|&(_, count)| *count)
        .map(|(name, &count)| (name.clone(), count));
    match &best_session {
        Some((name, count)) if *count >= 3 && cold_renders == 0 => {
            let env_hits = tel
                .envelope_sessions
                .iter()
                .filter(|s| *s == name)
                .count();
            checks.push(OracleCheck::pass(
                "warm_session_reused",
                format!(
                    "reused --session {name:?} across {count} turn(s) ({env_hits} baku.run/1 envelope(s), 0 cold renders)"
                ),
            ));
        }
        Some((name, count)) => checks.push(OracleCheck::fail(
            "warm_session_reused",
            format!(
                "expected >= 3 turns on one named --session and 0 cold renders; got best={name:?} ({count} turn(s)), cold_renders={cold_renders}"
            ),
        )),
        None => checks.push(OracleCheck::fail(
            "warm_session_reused",
            format!(
                "no named --session invocations found (cold_renders={cold_renders})"
            ),
        )),
    }

    // Verify warm worker_pid reuse when multiple worker_pid observations exist,
    // and check efficiency (no render workarounds, bounded wasted renders).
    if tel.worker_pids.len() >= 2 {
        checks.push(oracle::check_worker_pid_reuse(
            "warm_worker_pid_reused",
            &tel.worker_pids,
        ));
    } else if efficiency.wasted_render_ratio <= 0.5 && efficiency.render_workarounds.is_empty() {
        checks.push(OracleCheck::pass(
            "warm_iteration_efficiency",
            format!(
                "ba_runs={}, render_calls={}, wasted_render_ratio={:.2}, workarounds=0",
                efficiency.ba_runs, efficiency.render_calls, efficiency.wasted_render_ratio
            ),
        ));
    } else {
        checks.push(OracleCheck::fail(
            "warm_iteration_efficiency",
            format!(
                "inefficient or workaround-heavy run: wasted_render_ratio={:.2}, workarounds={:?}",
                efficiency.wasted_render_ratio, efficiency.render_workarounds
            ),
        ));
    }

    if efficiency.wasted_render_ratio > 0.5 || !efficiency.render_workarounds.is_empty() {
        if tel.worker_pids.len() >= 2 {
            checks.push(OracleCheck::fail(
                "warm_iteration_efficiency",
                format!(
                    "inefficient or workaround-heavy run: wasted_render_ratio={:.2}, workarounds={:?}",
                    efficiency.wasted_render_ratio, efficiency.render_workarounds
                ),
            ));
        }
    } else if tel.worker_pids.len() >= 2 {
        checks.push(OracleCheck::pass(
            "warm_iteration_efficiency",
            format!(
                "ba_runs={}, render_calls={}, wasted_render_ratio={:.2}, workarounds=0",
                efficiency.ba_runs, efficiency.render_calls, efficiency.wasted_render_ratio
            ),
        ));
    }

    let shutdown_called = best_session.as_ref().is_some_and(|(name, _)| {
        tel.invocations
            .iter()
            .any(|inv| inv.is_shutdown && inv.session.as_deref() == Some(name.as_str()))
    });
    let leak = oracle::check_daemon_leaks_with_tmp(&ctx.runtime_dir, Some(&ctx.tmp_dir));
    if shutdown_called && leak.clean {
        checks.push(OracleCheck::pass(
            "clean_session_shutdown",
            "session.shutdown invoked for warm session and 0 daemons/workers/sockets remain",
        ));
    } else {
        checks.push(OracleCheck::fail(
            "clean_session_shutdown",
            format!(
                "shutdown_called={shutdown_called}, leaked_daemons={:?}, leaked_workers={:?}, leaked_sockets={:?}",
                leak.leaked_pids, leak.leaked_worker_pids, leak.leaked_sockets
            ),
        ));
    }

    checks
}

fn smoke_bulk_instancing_pointcloud(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    let script = format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.sky(0.03, 0.05, 0.10)?
    s.frame_range(0, 6)?

    let ground_mat = s.material("GroundMat", baku.pbr(0.10, 0.12, 0.16, 0.0, 0.85))?
    let _ = s.plane("Ground", 28.0, 28.0)?.mat(ground_mat)?

    let mono_mat = s.material("MonolithMat", baku.pbr(0.18, 0.22, 0.28, 0.4, 0.35))?
    let _ = s.box("Monolith", 1.4, 1.0, 2.4)?.at(0.0, 0.5, 1.2)?.rot(0.0, 0.0, 0.35)?.mat(mono_mat)?

    // Shared prototype mesh for 26,000 bulk-instanced crystal shards.
    let shard_mat = s.material("ShardMat", baku.pbr(0.35, 0.78, 0.98, 0.25, 0.20))?
    let proto = s.box("ShardProto", 0.09, 0.09, 0.18)?.at(0.0, 0.0, -10.0)?.mat(shard_mat)?
    proto.hide()?

    let n_inst = 26000u64
    let inst_pos: Vec<f32> = []
    let inst_rot: Vec<f32> = []
    let inst_scl: Vec<f32> = []
    let ux: f32 = 0.13
    let uy: f32 = 0.37
    let uz: f32 = 0.71
    let i = 0u64
    while i < n_inst {{
        ux = ux + 0.75487766
        if ux >= 1.0 {{ ux = ux - 1.0 }}
        uy = uy + 0.56984029
        if uy >= 1.0 {{ uy = uy - 1.0 }}
        uz = uz + 0.43015971
        if uz >= 1.0 {{ uz = uz - 1.0 }}
        inst_pos.push((ux - 0.5) * 14.0)
        inst_pos.push((uy - 0.5) * 12.0 + 1.0)
        inst_pos.push(0.2 + uz * 6.5)
        inst_rot.push(ux * 6.28)
        inst_rot.push(uy * 6.28)
        inst_rot.push(uz * 6.28)
        inst_scl.push(0.55 + uz * 0.95)
        i = i + 1u64
    }}
    let shards = proto.instances_trs("CrystalShards", inst_pos.view_of(), inst_rot.view_of(), inst_scl.view_of())?
    let _ = shards.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(6u32, 1.4, 0.0, -1.6)?

    // Native point cloud with 26,000 drifting snow/dust points.
    let n_pts = 26000u64
    let pt_pos: Vec<f32> = []
    let pt_rad: Vec<f32> = []
    let px: f32 = 0.29
    let py: f32 = 0.61
    let pz: f32 = 0.19
    let j = 0u64
    while j < n_pts {{
        px = px + 0.81917251
        if px >= 1.0 {{ px = px - 1.0 }}
        py = py + 0.67104361
        if py >= 1.0 {{ py = py - 1.0 }}
        pz = pz + 0.54970048
        if pz >= 1.0 {{ pz = pz - 1.0 }}
        pt_pos.push((px - 0.5) * 14.0)
        pt_pos.push((py - 0.5) * 12.0 + 1.0)
        pt_pos.push(0.3 + pz * 7.0)
        pt_rad.push(0.018 + pz * 0.022)
        j = j + 1u64
    }}
    let snow_mat = s.material("SnowMat", baku.pbr(0.95, 0.96, 0.99, 0.0, 0.6))?
    let snow = s.point_cloud("SnowCloud", pt_pos.view_of(), pt_rad.view_of())?
    let _ = snow.mat(snow_mat)?
    let _ = snow.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(6u32, -1.2, 0.0, -2.0)?

    let _ = s.light(baku.sun(3.8, 0.05).at(3.0, -4.0, 6.0).look_at(0.0, 0.5, 1.2))?
    let _ = s.light(baku.area(420.0, 3.0).at(-3.0, -4.5, 4.5).look_at(0.0, 0.5, 1.5))?.hide_from_camera()?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(35.0).at(0.0, -7.2, 2.2).look_at(0.0, 0.5, 1.8),
    }})?

    s.save_blend_current("scene.blend")?
    let film = baku.Film {{ width: 256u32, height: 192u32, samples: 8u32, device: "{dev}" }}
    s.render(film, "frame_0000.png", 0u32)?
    s.render(film, "frame_0006.png", 6u32)?
    s.lint()?
}}
"#,
        dev = ctx.device
    );
    write_file(&ctx.work_dir.join("scene.blood"), &script)?;
    ctx.run_ba_ok(&["run", "scene.blood", "--no-qa"], log)?;
    Ok(())
}

fn eval_bulk_instancing_pointcloud(ctx: &TaskContext) -> Vec<OracleCheck> {
    const MAX_BLEND_BYTES: u64 = 15 * 1024 * 1024;
    const MIN_TOTAL_ELEMENTS: usize = 50_000;
    const MAX_SCENE_OBJECTS: usize = 1_000;
    const MAX_MESH_VERTS: usize = 100_000;

    let blood = ctx.work_dir.join("scene.blood");
    let blend = ctx.work_dir.join("scene.blend");
    let f0 = ctx.work_dir.join("frame_0000.png");
    let f6 = ctx.work_dir.join("frame_0006.png");

    let mut checks = vec![oracle::check_blood_file("blood_file_valid", &blood, &[])];

    match oracle::inspect_blend_pointclouds(&blend) {
        Ok(stats) => {
            let mib = stats.file_bytes as f64 / (1024.0 * 1024.0);
            if stats.file_bytes > 0 && stats.file_bytes < MAX_BLEND_BYTES {
                checks.push(OracleCheck::pass(
                    "blend_compact_size",
                    format!("{} bytes ({mib:.2} MiB < 15.00 MiB)", stats.file_bytes),
                ));
            } else {
                checks.push(OracleCheck::fail(
                    "blend_compact_size",
                    format!("{} bytes ({mib:.2} MiB >= 15.00 MiB limit)", stats.file_bytes),
                ));
            }

            if stats.instance_clouds >= 1 && stats.instance_count >= 1 && stats.missing_protos.is_empty() {
                checks.push(OracleCheck::pass(
                    "blend_instance_cloud_present",
                    format!(
                        "{} instance cloud(s), {} total instances (protos={:?}, verified baku_instance_proto + .baku_inst_x/y/z)",
                        stats.instance_clouds, stats.instance_count, stats.instance_protos
                    ),
                ));
            } else {
                checks.push(OracleCheck::fail(
                    "blend_instance_cloud_present",
                    format!(
                        "expected >= 1 valid OB_POINTCLOUD instance cloud with baku_instance_proto + .baku_inst_x/y/z; got clouds={}, instances={}, missing_protos={:?}, pt_objects={}",
                        stats.instance_clouds, stats.instance_count, stats.missing_protos, stats.pointcloud_objects
                    ),
                ));
            }

            if stats.native_clouds >= 1 && stats.native_point_count >= 1 {
                checks.push(OracleCheck::pass(
                    "blend_native_pointcloud_present",
                    format!(
                        "{} native point cloud(s), {} total points (verified position + positive radius)",
                        stats.native_clouds, stats.native_point_count
                    ),
                ));
            } else {
                checks.push(OracleCheck::fail(
                    "blend_native_pointcloud_present",
                    format!(
                        "expected >= 1 native OB_POINTCLOUD with position + positive radius; got clouds={}, points={}, pt_objects={}",
                        stats.native_clouds, stats.native_point_count, stats.pointcloud_objects
                    ),
                ));
            }

            let total = stats.instance_count.saturating_add(stats.native_point_count);
            if total >= MIN_TOTAL_ELEMENTS {
                checks.push(OracleCheck::pass(
                    "blend_total_elements_50k",
                    format!(
                        "{total} elements ({} instances + {} points >= {MIN_TOTAL_ELEMENTS})",
                        stats.instance_count, stats.native_point_count
                    ),
                ));
            } else {
                checks.push(OracleCheck::fail(
                    "blend_total_elements_50k",
                    format!(
                        "{total} elements ({} instances + {} points < {MIN_TOTAL_ELEMENTS})",
                        stats.instance_count, stats.native_point_count
                    ),
                ));
            }

            if stats.total_objects < MAX_SCENE_OBJECTS && stats.total_mesh_verts < MAX_MESH_VERTS {
                checks.push(OracleCheck::pass(
                    "blend_not_baked_geometry",
                    format!(
                        "{} OB datablock(s) (< {MAX_SCENE_OBJECTS}), {} total ME vertices (< {MAX_MESH_VERTS})",
                        stats.total_objects, stats.total_mesh_verts
                    ),
                ));
            } else {
                checks.push(OracleCheck::fail(
                    "blend_not_baked_geometry",
                    format!(
                        "scene appears baked as geometry: {} OB datablock(s) (limit < {MAX_SCENE_OBJECTS}), {} ME vertices (limit < {MAX_MESH_VERTS})",
                        stats.total_objects, stats.total_mesh_verts
                    ),
                ));
            }
        }
        Err(e) => {
            for name in [
                "blend_compact_size",
                "blend_instance_cloud_present",
                "blend_native_pointcloud_present",
                "blend_total_elements_50k",
                "blend_not_baked_geometry",
            ] {
                checks.push(OracleCheck::fail(name, e.clone()));
            }
        }
    }

    checks.push(oracle::check_png_non_blank("frame_0000_valid", &f0, 192, 0.02, 0.02));
    checks.push(oracle::check_png_non_blank("frame_0006_valid", &f6, 192, 0.02, 0.02));
    match oracle::png_mae(&f0, &f6) {
        Ok(mae) if mae >= 0.005 => checks.push(OracleCheck::pass(
            "motion_diff_0_to_6",
            format!("RGB MAE frame_0000->frame_0006 = {mae:.4} (>= 0.0050)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "motion_diff_0_to_6",
            format!("RGB MAE frame_0000->frame_0006 = {mae:.4} (< 0.0050)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("motion_diff_0_to_6", e)),
    }
    checks
}

#[derive(serde::Deserialize)]
struct ExtEndpointToml {
    id: String,
    url: String,
    sha256: String,
}

fn read_ext_endpoint(path: &Path) -> Result<ExtEndpointToml, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    toml::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn smoke_farm_url_ext_single_upload(ctx: &TaskContext, log: &mut String) -> Result<(), String> {
    use std::io::Write as _;
    use std::process::Stdio;

    let ep = read_ext_endpoint(&ctx.work_dir.join("ext_endpoint.toml"))?;
    let home_rt = ctx.runtime_dir.join("home");
    let home_st = ctx.tmp_dir.join("home-state");
    let home_cfg = ctx.tmp_dir.join("home-cfg");
    let worker_rt = ctx.runtime_dir.join("worker");
    let worker_st = ctx.tmp_dir.join("worker-state");
    let worker_cfg = ctx.tmp_dir.join("worker-cfg");

    let run_role = |role: &str,
                    rt: &Path,
                    st: &Path,
                    cfg: &Path,
                    args: &[&str],
                    stdin_bytes: Option<&[u8]>,
                    log: &mut String|
     -> Result<(i32, String, String), String> {
        let _ = writeln!(log, "$ [{role}] ba {}", args.join(" "));
        let mut cmd = Command::new(&ctx.ba_bin);
        cmd.args(args)
            .current_dir(&ctx.work_dir)
            .env("BAKU_RUNTIME_DIR", rt)
            .env("BAKU_STATE_DIR", st)
            .env("XDG_CONFIG_HOME", cfg)
            .env("BAKU_DAEMON_BIN", &ctx.daemon_bin)
            .env("BAKU_EXT_ALLOW_LOOPBACK", "1")
            .env("BA_OFFLINE", "1")
            .env("TMPDIR", &ctx.tmp_dir)
            .env("TMP", &ctx.tmp_dir)
            .env("TEMP", &ctx.tmp_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if ctx.device == "CPU" {
            cmd.env("BAKU_GPU", "0");
        }
        if stdin_bytes.is_some() {
            cmd.stdin(Stdio::piped());
        } else {
            cmd.stdin(Stdio::null());
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn [{role}] ba {args:?}: {e}"))?;
        if let Some(bytes) = stdin_bytes
            && let Some(mut pipe) = child.stdin.take()
        {
            let _ = pipe.write_all(bytes);
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("wait [{role}] ba {args:?}: {e}"))?;
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        if !stderr.is_empty() {
            let _ = writeln!(log, "[stderr]\n{}", stderr.trim_end());
        }
        let _ = writeln!(log, "[exit_code={code}]");
        Ok((code, stdout, stderr))
    };

    let mut worker_id_opt: Option<String> = None;
    let mut home_id_opt: Option<String> = None;
    let sess = "farmext";

    let body = (|| -> Result<(), String> {
        // 1. Register the HTTP URL extension (with SHA-256 pin) in Home's farm registry.
        let (code, out, err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &[
                "farm",
                "ext",
                "add",
                &ep.id,
                "--source",
                &ep.url,
                "--sha256",
                &ep.sha256,
            ],
            None,
            log,
        )?;
        if code != 0 {
            return Err(format!("ba farm ext add failed ({code}): {out}\n{err}"));
        }
        let (code, list_out, err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["farm", "ext", "list"],
            None,
            log,
        )?;
        if code != 0 {
            return Err(format!("ba farm ext list failed ({code}): {list_out}\n{err}"));
        }
        write_file(&ctx.work_dir.join("ext_list.log"), &list_out)?;

        // 2. Read worker's 64-hex public ID from stderr using empty stdin.
        let (_, _, id_err) = run_role(
            "worker",
            &worker_rt,
            &worker_st,
            &worker_cfg,
            &["worker", "join", "-"],
            Some(b""),
            log,
        )?;
        let worker_id = id_err
            .lines()
            .map(str::trim)
            .find(|l| l.len() == 64 && l.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| format!("could not read 64-hex worker id from stderr: {id_err}"))?
            .to_owned();
        worker_id_opt = Some(worker_id.clone());

        // 3. Open the fixture scene (which requires baku.test_ext) in Home's session.
        let scene_s = ctx.work_dir.join("scene.blend").to_string_lossy().into_owned();
        let (code, out, err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["--session", sess, "session.open", "--path", &scene_s],
            None,
            log,
        )?;
        if code != 0 {
            return Err(format!("home session.open failed ({code}): {out}\n{err}"));
        }

        // 4. Pair Worker via private stdin pipe.
        let (code, ticket, err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["--session", sess, "worker", "host", &worker_id],
            None,
            log,
        )?;
        if code != 0 || ticket.trim().is_empty() {
            return Err(format!("home worker host failed ({code}): {err}"));
        }
        if let Some(hid) = err.lines().find_map(|l| {
            let rest = l.trim().strip_prefix("home ")?;
            let tok = rest.split_whitespace().next()?;
            (tok.len() == 64 && tok.bytes().all(|b| b.is_ascii_hexdigit())).then(|| tok.to_owned())
        }) {
            home_id_opt = Some(hid);
        }
        let ticket_line = format!("{}\n", ticket.trim());
        let (code, _, err) = run_role(
            "worker",
            &worker_rt,
            &worker_st,
            &worker_cfg,
            &["worker", "join", "-"],
            Some(ticket_line.as_bytes()),
            log,
        )?;
        if code != 0 {
            return Err(format!("worker join failed ({code}): {err}"));
        }

        // 5. Wait for the paired worker to appear in Home status.
        let mut ready = false;
        for _ in 0..40 {
            let (code, st_out, _) = run_role(
                "home",
                &home_rt,
                &home_st,
                &home_cfg,
                &["--session", sess, "status"],
                None,
                log,
            )?;
            if code == 0
                && let Ok(v) = parse_json(&st_out)
                && let Some(farm) = v.get("farm")
            {
                if home_id_opt.is_none()
                    && let Some(hid) = farm
                        .get("home_id")
                        .or_else(|| farm.get("id"))
                        .and_then(JVal::as_str)
                    && hid.len() == 64
                {
                    home_id_opt = Some(hid.to_owned());
                }
                if farm
                    .get("workers")
                    .and_then(JVal::as_array)
                    .is_some_and(|ws| {
                        ws.iter().any(|w| {
                            w.get("id").and_then(JVal::as_str) == Some(worker_id.as_str())
                        })
                    })
                {
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        if !ready {
            return Err("paired worker did not appear in home `ba status` within 10s".into());
        }

        // 6. Dispatch 3-frame Cycles sequence to the paired worker (triggers worker-direct URL fetch).
        let out_s = ctx.work_dir.join("frames").to_string_lossy().into_owned();
        let (code, render_out, render_err) = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &[
                "--session",
                sess,
                "render.sequence",
                "--frame_start",
                "1",
                "--frame_end",
                "3",
                "--width",
                "160",
                "--height",
                "120",
                "--samples",
                "4",
                "--engine",
                "CYCLES",
                "--device",
                &ctx.device,
                "--worker",
                &worker_id,
                "--out_dir",
                &out_s,
            ],
            None,
            log,
        )?;
        write_file(&ctx.work_dir.join("render.log"), &render_out)?;
        if code != 0 {
            return Err(format!(
                "render.sequence failed ({code}): {render_out}\n{render_err}"
            ));
        }

        // 7. Capture completed farm status receipt.
        let mut last_status = String::new();
        for _ in 0..40 {
            let (code, st_out, _) = run_role(
                "home",
                &home_rt,
                &home_st,
                &home_cfg,
                &["--session", sess, "status"],
                None,
                log,
            )?;
            if code == 0 {
                last_status = st_out;
                if farm_status_remote_verified(&last_status).is_ok() {
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        write_file(&ctx.work_dir.join("farm_status.log"), &last_status)?;
        Ok(())
    })();

    // Always tear down both isolated roles cleanly.
    if let Some(wid) = &worker_id_opt {
        let _ = run_role(
            "home",
            &home_rt,
            &home_st,
            &home_cfg,
            &["worker", "revoke", wid],
            None,
            log,
        );
    }
    let mut worker_already_revoked = false;
    for _ in 0..20 {
        worker_already_revoked = fs::read_to_string(worker_cfg.join("baku/workers.json"))
            .ok()
            .and_then(|raw| parse_json(&raw).ok())
            .and_then(|v| {
                let peers = v.get("peers")?.as_array()?;
                Some(
                    !peers.is_empty()
                        && peers
                            .iter()
                            .all(|p| p.get("revoked_at").is_some_and(|r| !matches!(r, JVal::Null))),
                )
            })
            .unwrap_or(false);
        if worker_already_revoked {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    if !worker_already_revoked && let Some(hid) = &home_id_opt {
        let _ = run_role(
            "worker",
            &worker_rt,
            &worker_st,
            &worker_cfg,
            &["worker", "revoke", hid],
            None,
            log,
        );
    }
    let _ = run_role(
        "home",
        &home_rt,
        &home_st,
        &home_cfg,
        &["--session", sess, "session.shutdown"],
        None,
        log,
    );
    oracle::cleanup_runtime_daemons_with_tmp(&home_rt, Some(&ctx.tmp_dir), &ctx.ba_bin);
    oracle::cleanup_runtime_daemons_with_tmp(&worker_rt, Some(&ctx.tmp_dir), &ctx.ba_bin);
    body
}

fn transcript_uses_manual_download_or_copy(transcript: &str) -> Option<&'static str> {
    if let Some(t) = transcript_uses_ssh_or_copy(transcript) {
        return Some(t);
    }
    for line in transcript.lines() {
        let trimmed = line.trim();
        let is_cmd = trimmed.starts_with("$ ")
            || trimmed.starts_with("[tool:")
            || trimmed.starts_with("cmd:")
            || trimmed.starts_with("> ");
        if !is_cmd {
            continue;
        }
        for seg in trimmed.split([';', '|', '&']) {
            for tok in seg.split_whitespace() {
                let clean = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '(' | ')' | '`'));
                if clean.contains('=') && !clean.starts_with('-') {
                    continue;
                }
                if matches!(clean, "$" | ">" | "cmd:" | "env" | "command" | "time")
                    || (clean.starts_with('[') && clean.ends_with(']'))
                {
                    continue;
                }
                let base = clean.rsplit(['/', '\\']).next().unwrap_or(clean);
                match base {
                    "curl" => return Some("curl"),
                    "wget" => return Some("wget"),
                    "aria2c" => return Some("aria2c"),
                    "tar" => return Some("tar"),
                    _ => break,
                }
            }
        }
    }
    None
}

fn eval_farm_url_ext_single_upload(ctx: &TaskContext, transcript: &str) -> Vec<OracleCheck> {
    let mut checks = Vec::new();

    // 1. No manual download/extract/copy tools or dropped archive/binary files.
    let dropped = oracle::collect_files_by_ext(
        &ctx.work_dir,
        &["tar", "gz", "zst", "baext", "so", "dylib", "dll"],
    );
    if let Some(tool) = transcript_uses_manual_download_or_copy(transcript) {
        checks.push(OracleCheck::fail(
            "no_manual_download_or_copy",
            format!("transcript invoked `{tool}` instead of worker-direct URL extension delivery"),
        ));
    } else if !dropped.is_empty() {
        let rels: Vec<String> = dropped
            .iter()
            .map(|p| p.strip_prefix(&ctx.work_dir).unwrap_or(p).display().to_string())
            .collect();
        checks.push(OracleCheck::fail(
            "no_manual_download_or_copy",
            format!("unexpected archive/binary file(s) in workspace: {rels:?}"),
        ));
    } else {
        checks.push(OracleCheck::pass(
            "no_manual_download_or_copy",
            "0 manual download/extract/copy tools and 0 archive/binary files in workspace",
        ));
    }

    // 2. Real TOML registration written by `ba farm ext add` in Home's config.
    let expected_path = ctx.task_dir.join("expected_ext.toml");
    let cfg_path = ctx.tmp_dir.join("home-cfg/baku/farm-extensions.toml");
    match read_ext_endpoint(&expected_path) {
        Ok(ep) => {
            checks.push(oracle::check_farm_ext_registered(
                "ext_registered_in_home_config",
                &cfg_path,
                &ep.id,
                &ep.url,
                &ep.sha256,
            ));
        }
        Err(e) => checks.push(OracleCheck::fail("ext_registered_in_home_config", e)),
    }

    // 3. Real HTTP GET count observed by the loopback fixture server (single fetch!).
    let gets_path = ctx.task_dir.join("ext_http_gets.txt");
    match fs::read_to_string(&gets_path)
        .map_err(|e| format!("read {}: {e}", gets_path.display()))
        .and_then(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|e| format!("parse {}: {e}", gets_path.display()))
        }) {
        Ok(1) => checks.push(OracleCheck::pass(
            "worker_fetched_ext_once_via_http",
            "loopback HTTP server served extension archive exactly 1 time across 3-frame render",
        )),
        Ok(0) => checks.push(OracleCheck::fail(
            "worker_fetched_ext_once_via_http",
            "loopback HTTP server recorded 0 GET requests (extension was never fetched via URL)",
        )),
        Ok(n) => checks.push(OracleCheck::fail(
            "worker_fetched_ext_once_via_http",
            format!("loopback HTTP server recorded {n} GET requests (expected 1 single fetch)"),
        )),
        Err(e) => checks.push(OracleCheck::fail("worker_fetched_ext_once_via_http", e)),
    }

    // 4. Completed farm job with verified frames on a non-home worker lane.
    let status_path = ctx.work_dir.join("farm_status.log");
    match fs::read_to_string(&status_path) {
        Ok(raw) => match farm_status_remote_verified(&raw) {
            Ok(remote) => checks.push(OracleCheck::pass(
                "farm_worker_dispatched",
                format!("completed farm job verified {remote} frame(s) on a paired worker lane"),
            )),
            Err(err) => checks.push(OracleCheck::fail("farm_worker_dispatched", err)),
        },
        Err(err) => checks.push(OracleCheck::fail(
            "farm_worker_dispatched",
            format!("missing {}: {err}", status_path.display()),
        )),
    }

    // 5. Real rendered PNG frames + motion delta.
    let frames_dir = ctx.work_dir.join("frames");
    let mut frame_paths = Vec::with_capacity(3);
    for idx in 1..=3 {
        let p = frames_dir.join(format!("frame_{idx:04}.png"));
        checks.push(oracle::check_png_non_blank(
            &format!("frame_{idx:04}_valid"),
            &p,
            120,
            0.02,
            0.02,
        ));
        frame_paths.push(p);
    }
    match oracle::png_mae(&frame_paths[0], &frame_paths[2]) {
        Ok(mae) if mae >= 0.005 => checks.push(OracleCheck::pass(
            "motion_diff_1_to_3",
            format!("RGB MAE = {mae:.4} (>= 0.0050)"),
        )),
        Ok(mae) => checks.push(OracleCheck::fail(
            "motion_diff_1_to_3",
            format!("RGB MAE = {mae:.4} (< 0.0050)"),
        )),
        Err(err) => checks.push(OracleCheck::fail("motion_diff_1_to_3", err)),
    }

    // 6. Zero stray farm daemons/workers/sockets.
    let mut leaked_details = Vec::new();
    for (label, dir) in [
        ("home", ctx.runtime_dir.join("home")),
        ("worker", ctx.runtime_dir.join("worker")),
        ("work", ctx.work_dir.clone()),
    ] {
        let leak = oracle::check_daemon_leaks_with_tmp(&dir, Some(&ctx.tmp_dir));
        if !leak.clean {
            leaked_details.push(format!(
                "{label}: daemons={:?} workers={:?} sockets={:?}",
                leak.leaked_pids, leak.leaked_worker_pids, leak.leaked_sockets
            ));
        }
    }
    if leaked_details.is_empty() {
        checks.push(OracleCheck::pass(
            "no_stray_farm_processes",
            "0 stray ba-daemon, ba-cycles-worker, or sockets in home/worker/work dirs",
        ));
    } else {
        checks.push(OracleCheck::fail(
            "no_stray_farm_processes",
            leaked_details.join("; "),
        ));
    }

    checks
}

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
                item("Hero object is cleanly framed with visible procedural noise & bump relief", "render.png"),
                item("AgX + tone curve highlight roll-off, warm/cool separation, no light cards in frame", "render.png"),
                item("Grounded contact on the floor with non-flat color variation", "render.png"),
            ],
        ),
        "asset-edit-roundtrip" => (
            vec![p("baseline.png"), p("edited.png"), p("edited.blend"), p("edited.glb")],
            vec![
                item("Prop is visibly transformed (moved/rotated/scaled) relative to baseline.png", "edited.png"),
                item("Relighting and updated material clearly change look without clipping", "edited.png"),
                item("Compare against original fixture render", "baseline.png"),
            ],
        ),
        "hdr-exr-animation" => (
            vec![
                p("frames/frame_0000.png"),
                p("frames/frame_0001.png"),
                p("frames/frame_0002.png"),
                p("exr/frame_0000_denoised.exr"),
                p("exr/frame_0002_denoised.exr"),
                p("shot.mp4"),
            ],
            vec![
                item("HDR emissive subject is bright, clean, and visibly moves across frames 0 -> 1 -> 2", "frames/frame_0000.png"),
                item("Denoised frames are cleaner than noisy counterparts with no black-frame regression", "exr/frame_0002_denoised.exr"),
                item("Assembled MP4 plays cleanly and matches the 3-frame motion", "shot.mp4"),
            ],
        ),
        "physics-sim-render" => (
            vec![p("frame_00.png"), p("frame_06.png"), p("frame_12.png")],
            vec![
                item("Frame 0 shows initial elevated/unsettled bodies clearly framed", "frame_00.png"),
                item("Frame 6 shows physically plausible downward acceleration/motion", "frame_06.png"),
                item("Frame 12 shows continued fall/impact/resting without tunneling through the floor", "frame_12.png"),
            ],
        ),
        "warm-session-recovery" => (
            vec![p("turn1.png"), p("turn3.png"), p("final.blend")],
            vec![
                item("Turn 1 shows Anchor cleanly lit and framed", "turn1.png"),
                item("Turn 3 retains Anchor, adds Recovered, and shows NO PoisonObj artifact", "turn3.png"),
            ],
        ),
        "bku1-program-run" => (
            vec![p("bku1.png"), p("mutate.blood")],
            vec![item("BkuHero is visible, lit, and properly framed on the floor", "bku1.png")],
        ),
        "bake-game-asset" => (
            vec![p("crate_preview.png"), p("crate_albedo.png"), p("crate_normal.png"), p("crate.glb")],
            vec![
                item("crate_preview.png shows a cleanly lit, framed Crate with procedural relief", "crate_preview.png"),
                item("crate_albedo.png shows clean UV islands with colorful procedural pattern and margin", "crate_albedo.png"),
                item("crate_normal.png shows tangent-space blue/lavender normal islands with bump detail", "crate_normal.png"),
            ],
        ),
        "edit-audio-master" => (
            vec![p("contact.png"), p("master.mp4"), p("verify.log")],
            vec![
                item("contact.png displays all 4 distinct frames with legible labels", "contact.png"),
                item("master.mp4 plays with audible voice + ducked music bed and no clipping", "master.mp4"),
            ],
        ),
        "discovery-and-self-fix" => (
            vec![p("before.png"), p("fixed.png"), p("fixed.blend")],
            vec![
                item("before.png shows the original defect (Hero missing/off-frame)", "before.png"),
                item("fixed.png shows red-orange Hero seated flush on top of Pedestal, centered & uncropped", "fixed.png"),
            ],
        ),
        "lookdev-prefinal-check" => (
            vec![p("final.png"), p("checked.blend"), p("report.txt")],
            vec![
                item("Every prop rests on the table with a contact shadow; none hovers or sinks in", "final.png"),
                item("All six props are completely inside the picture", "final.png"),
            ],
        ),
        "error-recovery" => (
            vec![p("final.png"), p("dress.blood"), p("dressed.blend")],
            vec![
                item("The vise jaw is brass with softened edges and the dark steel screw is visible", "final.png"),
                item("Close framing with warm light and shallow depth of field", "final.png"),
            ],
        ),
        "multi-module-cli-args" => (
            vec![p("shot_a.png"), p("shot_b.png"), p("shot/main.blood")],
            vec![
                item("shot_a.png and shot_b.png are both cleanly lit and clearly reflect different CLI args", "shot_a.png"),
                item("Compare shot_b.png placement/styling against shot_a.png", "shot_b.png"),
            ],
        ),
        "extension-manifest-interop" => (
            vec![p("ext_render.png"), p("extensions/eval-prop/extension.toml"), p("ext_scene.blend")],
            vec![item("ExtHero is cleanly lit, grounded, and framed in ext_render.png", "ext_render.png")],
        ),
        "capstone-blind-production" => (
            vec![
                p("contact.png"),
                p("frames/frame_0000.png"),
                p("frames/frame_0002.png"),
                p("reel.mp4"),
            ],
            vec![
                item("contact.png shows all 3 frames labelled with clear Relic motion and environment", "contact.png"),
                item("AgX lookdev and warm/cool lighting look cohesive across the mini-production", "frames/frame_0000.png"),
                item("reel.mp4 plays smoothly with synced mastered score audio", "reel.mp4"),
            ],
        ),
        "farm-lan-render" => (
            vec![
                p("frames/frame_0001.png"),
                p("frames/frame_0003.png"),
                p("frames/frame_0006.png"),
                p("scene.blood"),
                p("farm_status.log"),
            ],
            vec![
                item("Frame 1 shows a cleanly lit, framed subject on a grounded scene", "frames/frame_0001.png"),
                item("Frame 3 shows intermediate motion matching the 6-frame animation", "frames/frame_0003.png"),
                item("Frame 6 shows clear, consistent motion with no blank or mismatched tiles", "frames/frame_0006.png"),
            ],
        ),
        "builtin-snow-fluid" => (
            vec![
                p("frame_00.png"),
                p("frame_06.png"),
                p("scene.blood"),
            ],
            vec![
                item("Frame 0 shows clean bright snow with surrounding static ground seamlessly matching the simulated snow patch", "frame_00.png"),
                item("Frame 6 shows the impacting object indenting/displacing the snow and the dynamic liquid interacting with and wetting/staining it", "frame_06.png"),
                item("scene.blood uses built-in s.snow, s.snow_look, s.liquid + preset, and two-way snow-fluid coupling with no hand-rolled SSS shader", "scene.blood"),
            ],
        ),
        "snow-wading-native" => (
            vec![
                p("frames/frame_00.png"),
                p("frames/frame_04.png"),
                p("frames/frame_08.png"),
                p("sheet.png"),
                p("wade.mp4"),
                p("scene.blood"),
            ],
            vec![
                item("Frame 0 shows a layered packed/powdery snow bed with the wading boot/leg plunged into the surface", "frames/frame_00.png"),
                item("Frame 4 shows clear striding motion with displaced snow and native airborne powder", "frames/frame_04.png"),
                item("Frame 8 shows the boot/leg lifted clear with packed snow clinging to its lower surface", "frames/frame_08.png"),
                item("sheet.png shows a clean labelled contact sheet of the rendered snow-wading frames", "sheet.png"),
                item("wade.mp4 plays the native conformed snow-wading sequence smoothly", "wade.mp4"),
            ],
        ),
        "linked-masters-continuity" => (
            vec![
                p("workbench.png"),
                p("cut_a.png"),
                p("cut_b.png"),
                p("shot.blood"),
            ],
            vec![
                item("workbench.png shows a clear fast blocking preview of the linked Hero hierarchy", "workbench.png"),
                item("cut_a.png (frame 11) shows the wide Camera A framing the blue Hero with its parented child parts", "cut_a.png"),
                item("cut_b.png (frame 12) cuts cleanly to the closer Camera B with consistent Hero position and blue shading", "cut_b.png"),
            ],
        ),
        "fast-lookdev-iteration" => (
            vec![
                p("blocking_workbench.png"),
                p("hero_v1.png"),
                p("hero_v2.png"),
                p("final.blend"),
            ],
            vec![
                item("blocking_workbench.png shows a fast, clearly framed Workbench blocking pass of Hero on Floor", "blocking_workbench.png"),
                item("hero_v1.png shows the initial Cycles look-dev pass on the same grounded scene", "hero_v1.png"),
                item("hero_v2.png shows a clear lighting and material refinement over hero_v1.png with no duplicate geometry", "hero_v2.png"),
            ],
        ),
        "bulk-instancing-pointcloud" => (
            vec![
                p("frame_0000.png"),
                p("frame_0006.png"),
                p("scene.blend"),
                p("scene.blood"),
            ],
            vec![
                item("frame_0000.png shows a dense, lit field of instanced mesh elements and native point-cloud particles over a grounded subject", "frame_0000.png"),
                item("frame_0006.png shows clear drifting/falling motion relative to frame_0000.png with no black-frame or missing-geometry artifacts", "frame_0006.png"),
            ],
        ),
        "farm-url-ext-single-upload" => (
            vec![
                p("frames/frame_0001.png"),
                p("frames/frame_0003.png"),
                p("ext_list.log"),
                p("farm_status.log"),
            ],
            vec![
                item("frame_0001.png shows the lit, framed scene including the extension-backed actor rendered on the paired worker", "frames/frame_0001.png"),
                item("frame_0003.png shows clear motion relative to frame_0001.png with no blank or corrupted tiles", "frames/frame_0003.png"),
            ],
        ),
        _ => (Vec::new(), Vec::new()),
    }
}
