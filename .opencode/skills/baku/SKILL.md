---
name: baku
description: Native agent-first 3D engine. Use `ba run` (Blood 0.0.23) for linked masters, multi-camera continuity, workbench blocking, PBR/MatGraph, animation, GPU physics, Cycles rendering, baking, and `ba edit` for video, sheets, and audio.
---

# Baku

Author 3D scenes in Blood 0.0.23 with `use baku;` (Z-up, meters, XYZ Euler radians, scene-linear RGB via `baku.srgb`). `ba run` caches compiles, rolls back atomically on error, runs inline QA, and enables OIDN. For Blood syntax, run `blood guide` or load the `blood` skill.

## Core Workflows

1. **Reusable Linked Masters (`s.link_asset`):** Author shared characters, vehicles, props, and sets once in `assets/<name>.blend`; link with `s.link_asset("assets/hero.blend", "Hero", true)?`. Override mode links the full parent/child hierarchy or collection as editable local overrides (`.at()`, `.rot()`, `.scale()`, `.key_loc()`, posing); master mesh and material edits propagate automatically on reopen.
2. **One Continuous Scene per Beat (`s.shot`):** Keep connected cuts on one timeline and switch angles with `s.shot(baku.Shot { frame, name, camera })?` (dedicated camera per cut; `.glide()` for smooth motion).
3. **Fast Blocking First (`--preset workbench`):** Check framing, posture, clearances, and cuts with `--preset workbench` (or `--preview --views four_angles --rulers`, or `baku.Film { engine: "WORKBENCH", device: "AUTO", ... }`), then switch to `"CYCLES"` for finals.
4. **Built-in GPU Physics, `ba edit` & Farm:**
   - **Physics:** `s.snow()` + `s.snow_look()`, `s.liquid(baku.Fluid { look: baku.liquid(.Water|.ArterialBlood|...), ... })` (`material: .None` for Beer-Lambert optics), `s.couple_snow_liquid(true)` / `s.snow_liquid_coupling(...)`, `o.hair`/`o.hair_groom`/`o.fur_children`, `o.cloth`/`o.garment`/`s.wardrobe`, `o.soft_body`. Set `cache: "path"` on `baku.Snow` for streaming `BSNOW002` caches (`BAKU_SIM_RAM_BUDGET_MB`, default 512 MiB).
   - **Video & Audio:** `ba edit` (`conform`, `build`, `sheet`, `stem set`, `master`, `inspect`, `verify`) with `--project .` for cwd-relative paths.
   - **Farm:** `ba status`, `ba worker join`/`host`, `ba farm`, `ba render.sequence`, `ba render.frame --worker <NAME|ID>` (`ba guide farm`).

## Discovery

```sh
ba guide                      # Quickstart & index
ba guide --list               # Sections & installed extensions
ba guide run | edit | assets | scene | shape | materials | shaders | bake | snow | fluid | rig | qa | farm
ba guide <extension-id>       # Extension guide
ba commands | ba search <q> | ba describe <cmd> [--full]
```

## Quick Start

```blood
// shot/main.blood (sibling .blood files share one module scope)
use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let end_x = baku.arg_f32("end_x", 1.4)
    s.sky(0.08, 0.11, 0.16)?
    let hero = s.link_asset("assets/hero.blend", "Hero", true)?
    let _ = hero[0].key_loc(0u32, -1.0, 0.0, 0.5)?.key_loc(24u32, end_x, 0.0, 0.5)?
    let _ = s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.5))?.hide_from_camera()?
    s.shot(baku.Shot { frame: 0u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5) })?
    s.shot(baku.Shot { frame: 12u32, name: "Close", camera: baku.camera(75.0).at(1.2, -2.6, 1.0).look_at(0.2, 0.0, 0.5) })?
    s.save_blend_current("shot.blend")?
    s.lint()?
}
```

```sh
ba run ./shot/ --preset workbench --render block.png -- end_x=1.4
ba run ./shot/ --session s01 --views four_angles --rulers --render sheet.png --spp 16 --device GPU
ba run ./shot/ --render final.png --spp 32 --size 960x960 --device GPU
ba --session s01 session.shutdown
ba edit conform --project . --images "frames/*.png" --fps 24 --audio mix.wav --lufs -16 --out shot.mp4
```

## Conventions & Signatures

- **Modules, args & sessions:** `ba run ./shot/` compiles sibling `.blood` files together; `-- k=v` passes zero-recompile args (`baku.arg_*`). Reuse `--session NAME` for warm edits; stop with `ba --session NAME session.shutdown`.
- **Render & color:** Bind unused handles with `let _ = ...`; end `run` with `s.lint()?`. Set bounces via `s.render_settings(baku.RenderSettings { max_bounces: 64, glossy_bounces: 48 })?` (or `Film.settings`), curves via `s.color_config(baku.ColorConfig { view_transform: "Standard", curves: .Some(baku.CurveMapping { tone: "FILMLIKE", combined: [...] }) })?`, and `.hide_from_camera()` on frame-crossing lights.
- **SDK:** `s.sphere(name, r, n)`; `s.render_exr(film, frame, baku.ExrOptions { denoise: true }, "out.exr")?`; `m.graph()` and `g.bsdf()` are infallible; `g.node`, `g.noise`, `.float`, `.vec`, `.input` fail with `BaError` (`?`). Full signatures: `references/*.md`, `bindings/blood/*.blood`.

## Capabilities

| Area | Entry points (`ba guide <section>`) |
| --- | --- |
| Masters & Assets | `s.link_asset`, `--in file.{blend,glb}`, `ba asset.import\|export` (`assets`) |
| Shots & Preview | `s.shot`, `--preset workbench\|wireframe`, `--views four_angles --rulers` (`scene`, `run`) |
| Physics (GPU) | `s.snow`, `s.snow_look`, `s.liquid`, `s.couple_snow_liquid`, `o.hair`, `o.cloth`, `o.soft_body` (`snow`, `fluid`) |
| Video, Bake & Rig | `ba edit`, `s.graph`, `ba bake\|bake.maps\|bake.snow`, `s.humanoid` / IK (`edit`, `shaders`, `bake`, `rig`) |
| Farm, QA & MCP | `ba farm\|worker\|status`, `ba lint`, `ba image stats\|diff`, `ba spatial.clearance`, `ba mcp` (`farm`, `qa`) |
