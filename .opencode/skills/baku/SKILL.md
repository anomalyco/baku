---
name: baku
description: Native agent-first 3D engine. Use `ba run` (Blood 0.0.23) for modeling, PBR, shaders, animation, GPU snow/fluid/cloth/rigid physics, Cycles rendering, baking, and `ba edit` for video, contact sheets, and audio mastering.
---

# Baku

Author 3D scenes in Blood 0.0.23 with `use baku;` — Z-up, meters, XYZ Euler radians, scene-linear RGB (`baku.srgb` for swatches). Run with `ba run`: cached compile, atomic rollback on error, inline QA, OIDN on, zero env vars required. For Blood language and stdlib syntax, load the `blood` skill (or run `blood guide`).

## Discovery (tiered)

```sh
ba guide                      # Single Baku guide (quickstart + capability index)
ba guide --list               # List focused sections
ba guide run                  # `ba run` flags, multi-file modules & `-- key=val` args
ba guide edit                 # Video/MP4, contact sheets, multi-stem audio, mastering & inspect
ba guide shape                # Modeling, LODs, UVs, vertex colors & attributes
ba guide materials            # PBR materials, slots, images, UDIMs & packed saves
ba guide shaders              # MatGraph Cycles shader nodes & wiring
ba guide bake                 # `ba bake`, `ba bake.maps`, `ba bake.snow` & lightmaps
ba guide snow                 # GPU MPM snow, snow-liquid coupling & cache
ba guide fluid                # GPU APIC/FLIP fluids, smoke, rain & optics
ba guide scene                # Cameras, lights, animation, cloth/rigid & rendering
ba guide qa                   # Spatial QA, clearances, contact sheets & BA1xx-BA5xx errors
ba guide farm                 # LAN & Cloud render farm, pairing, dispatch & P2P extensions
ba commands | ba search <q>   # Full CLI/MCP command index
ba describe <cmd> [--full]    # Command signature, schema & examples
```

Installed extensions: run `ba guide --list` and `ba guide <extension-id>` to read any installed extension's own guide.

## Quick start (single-command loop)

```blood
// shot/main.blood (sibling .blood files like robot.blood / lib.blood compile together)
use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let beat = baku.arg_u32("beat", 1u32)
    s.sky(0.08, 0.11, 0.16)?
    let steel = s.material("Steel", baku.pbr(0.76, 0.79, 0.84, 0.94, 0.22))?
    let _ = s.rounded_box("Pedestal", 0.7, 0.7, 0.55, 0.04, 4)?.at(0.0, 0.0, 0.275 * beat.to_f32())?.mat(steel)?
    let _ = s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.45))?.hide_from_camera()?
    s.shot(baku.Shot { frame: 0, name: "Hero", camera: baku.camera(45.0).at(1.35, -2.65, 1.35).look_at(0.0, 0.0, 0.42) })?
    s.lint()?
}
```

```sh
ba run ./shot/ --preset workbench --render out.png -- beat=1
ba run ./shot/ --preview --render check.png --device GPU -- beat=1
ba run ./shot/ --session s01 --views four_angles --rulers --render sheet.png --spp 16 --device GPU -- beat=2
ba run ./shot/ --render final.png --spp 32 --size 960x960 --out model.glb --device GPU
ba edit conform --project reel --images "frames/*.png" --fps 24 --audio mix.wav --lufs -16 --out shot.mp4
ba edit sheet --project reel --images "frames/*.png" --cols 3 --rows 3 --labels --out contact.png
```

## Key conventions

- **4-step loop:** Build/edit in Blood -> render fast preview or `--views` contact sheet -> inspect image + `qa` -> refine in-place on `--session NAME`.
- **Fast preview (`workbench` / `wireframe`):** Run `ba run scene.blood --preset workbench --render out.png` (or `--preset wireframe`, composable with `--preview` and `--frames N --out-dir DIR`); uses GPU `wgpu` automatically with parallel CPU fallback (`--device CPU` forces CPU). In Blood, set `baku.Film { engine: "WORKBENCH", device: "AUTO", ... }` or `"WIREFRAME"` (default `"CYCLES"`; or `device: "GPU"`) on `s.render`, `s.render_exr` (scene-linear `beauty.{R,G,B,A}`), `s.contact_sheet`, `s.render_sequence`, and `s.views` — flip one word to `"CYCLES"` for final production. `BKU1` `0x10 RenderFrame` / `0x1a RenderSequence` accept engine tags `2 = BLENDER_WORKBENCH`, `3 = WIREFRAME` (PNG & scene-linear `OPEN_EXR` `beauty.{R,G,B,A}`, isolated `ba-frames` cache keys).
- **Multi-file modules:** Pass `ba run shot/main.blood` or `ba run ./shot/`; sibling `.blood` files in the folder compile into one shared module scope and are cache-hashed automatically (call sibling functions directly; do not write `use sibling;`).
- **Typed CLI args (zero recompile):** Pass `-- beat=2 spp=96 out=b2`, `-- --beat 2`, or `--arg k=v`. Read with `baku.arg`, `arg_str`, `arg_u32`, `arg_i32`, `arg_f32`, `arg_bool`.
- **Chaining & return type:** Builders return handles; bind unused results with `let _ = ...` and end `run` with `s.lint()?`.
- **Warm live edits:** Pass `--session NAME` to keep the scene and Cycles worker warm; update objects/materials/lights/cameras in place without rebuilding unrelated parts. Stop named sessions with `ba --session NAME session.shutdown` (not `session.close`).
- **Always use built-in GPU physics, coupling & lookdev:** Never reimplement slow un-gated SSS snow shaders, fake fluid meshes, or hand-rolled snow–fluid stain masks/interaction from scratch when Baku ships them built in:
  - **Snow (`ba-snow-gpu`):** `s.snow(baku.Snow { ... })` + `s.snow_look()` (alias `baku.snow_material(s)`) to reuse the shared, camera-ray-SSS-gated `Snow.Look` material on static terrain, snowbanks, and boughs so they match simulated snow seamlessly (optional zero-default point attributes: `snow_stain` RGBA + `snow_stain_fac`, `snow_wet`, `snow_grit`).
  - **Fluids (`ba-fluid-gpu`):** `s.liquid(baku.Fluid { look: baku.liquid(.Water|.ArterialBlood|.ThickBlood|.Honey|.Oil|.Milk|.Slime|.Ooze|.Mercury), ... })` — leave `material: .None` for built-in Beer-Lambert optics with camera-ray-gated SSS.
  - **Coupled snow–fluid interaction:** Two-way GPU coupling (momentum, Darcy-Richards wetting, Stefan melting/refreezing into `snow_glaze`, and capillary `snow_stain` wicking rendered directly by `Snow.Look`) is **auto-enabled** whenever overlapping `s.snow()` and `s.liquid()` coexist; configure with `s.couple_snow_liquid(true)` / `s.snow_liquid_coupling(baku.SnowLiquidCoupling { ... })` (`ba guide snow`).
  - **Hair, cloth & soft-tissue (`ba-hair-gpu`, `ba-cloth-gpu`):** `o.hair`/`o.hair_groom`/`o.fur_children`, `o.cloth`/`o.garment`/`s.wardrobe`, and `o.soft_body`.
- **Sim memory & caching:** Pass `cache: "path"` on `baku.Snow` (or `cache_dir` at the C ABI) on multi-frame snow/coupled shots to stream compact `BSNOW002` (deduped + zstd) and `BFLUID01` frames to disk with flat RAM (`BAKU_SIM_RAM_BUDGET_MB`, default 512 MiB). Without it, zero bytes are written to disk and RAM stays bounded.
- **Video, sheets & audio — use `ba edit` only:** Assemble PNG/EXR sequences to MP4 (`conform`/`build`), compose labeled contact sheets (`sheet`), mix stems with ducking (`stem set`/`remove`), master loudness (`master --lufs -16 --true-peak -1.5`), and inspect/verify (`inspect --audio/--mix/--meter`, `verify --stems`). Paths are relative to `--project` (pass `--project .` for cwd-relative paths). Never call external video/audio CLI tools.
- **Real 3D contact sheets:** Render asset/shot sheets directly in Baku (`--views`, `render.contact_sheet`, `s.beats`, `ba edit sheet`); use `--rulers` for orthographic meter scales.
- **Bounces, clamps & noise:** `s.render_settings(baku.RenderSettings { max_bounces: 64, glossy_bounces: 48 })?` changes the scene, so `ba run --render`, `render.frame`, `render.sequence`, and exports use it and Baku saves it. `Film.settings` takes the same struct for one render. What you leave out stays as it is. Light, dense hair needs many `glossy_bounces`.
- **Colour curves:** `s.color_config(baku.ColorConfig { view_transform: "Standard", curves: .Some(baku.CurveMapping { tone: "FILMLIKE", combined: [...] }) })?` sets Blender's "Use Curves", with its names. The curves act on scene-linear colour before exposure and view, e.g. to roll off highlights above 1; `"FILMLIKE"` keeps the hue. They are part of the scene and saved with it.
- **Clean camera lights:** Call `.hide_from_camera()` on area/rim lights that cross the frame; check `s.lint()` and `qa` after edits.
- **Key SDK signatures:** `s.sphere(name, r, n)` (3 args); `s.render_exr(film, frame, baku.ExrOptions { denoise: true }, "out.exr")?`; on `MatGraph`, `m.graph()` and `g.bsdf()` are infallible while `g.node`, `g.noise(scale, detail, roughness)`, `.float`, `.vec`, and `.input` fail with `BaError` (use `?`).
- **Exact SDK signatures:** Read `references/*.md` (geometry, materials, shader, lighting, fluid, dynamics, characters, diagnosis) or `bindings/blood/*.blood`.

## LAN & Cloud render farm

Rendering on another machine: always use Baku's LAN/Cloud farm (`ba guide farm`). Never copy scenes over SSH or build custom render queues.
- Baku ships a built-in LAN, Cloud, and Mixed render farm with single-upload P2P scene, cache, and native v2 extension distribution (plus self-describing `.blend` provenance).
- Check paired peers and jobs with `ba status` (or `ba --session NAME status`), and run `ba guide farm` for exact 2-machine LAN pairing (`ba worker join` / `host`), cloud providers (`ba farm`), and extension sources (`ba farm ext`).
- `render.sequence` and `render.contact_sheet` dispatch across the farm; `render.frame` renders locally by default and dispatches remotely with `--worker <NAME|ID>` or `--farm` (one installation can also run as both home and worker simultaneously).

## Capabilities

| Area | Commands / Guide |
| --- | --- |
| Scripting | `ba run <file.blood\|dir/> [-- k=v]`, `ba program.run` (`ba guide run`) |
| Video & audio | `ba edit conform \| build \| sheet \| stem set \| master \| overlay set \| take pick \| inspect \| verify \| export` (`ba guide edit`) |
| Textures & bake | `ba texture`, `ba bake`, `ba bake.maps`, `ba bake.snow`, `ba bake.physics` (`ba guide bake`) |
| Physics (GPU) | `s.snow` + `s.snow_look()`, `s.liquid` + `baku.liquid(...)`/`s.blood_jet`/`s.vdb_smoke`, `s.couple_snow_liquid`/`s.snow_liquid_coupling`, `o.hair`, `o.cloth`/`s.wardrobe`, `o.soft_body`, `ba fluid`, `ba cloth`, `ba rigid`, `ba softbody` (`ba guide snow`, `fluid`) |
| Shaders & rig | `s.graph(...)` (`ba guide shaders`), armature/pose/IK (`ba guide rig`) |
| Assets | `--in file.{blend,glb,gltf}`, `ba asset.import`, `ba asset.export`, `ba export.glb` (`ba guide assets`) |
| Farm & jobs | `ba farm`, `ba worker`, `ba status`, `ba job.wait` (`ba guide farm`) |
| QA & diff | `ba lint`, `ba image stats\|diff`, `ba spatial.clearance\|section`, `ba camera.fit`, `ba snapshot.save\|restore` (`ba guide qa`) |
| MCP | `ba mcp [--session NAME] [--edit DIR]` |
