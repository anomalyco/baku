---
name: baku-blood-hotload
description: Warm-session iterative 3D authoring, GPU fluid/cloth/hair dynamics, Cycles lighting and visual QA via hot-loaded Blood 0.0.19 (`ba run *.blood` + `dlopen` + `BaHostApi`).
---

# Warm-Session Hot-Loaded Blood Scripting (`ba run *.blood`)

Compile `.blood` scripts with `blood 0.0.19` into BLAKE3-cached shared libraries (`<runtime>/blood-cache/<blake3>.so` / `.dylib`) and `dlopen` them directly inside a warm `ba-daemon` session against the live in-memory `NativeEngine` + `BaHostApi` vtable — **zero scene rebuild, zero fluid re-solve, persistent warm `ba-cycles-worker --serve`, full static type-checking before mutating anything, and atomic `checkpoint()` rollback on any error**.

## Ergonomic Script Entrypoint

Every hot-loaded script is zero-boilerplate — no `main`, no CLI flag parsing, no `Scene.new()` / `close()`:

```blood
use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.11, 0.16)?
    let steel = s.material("Steel", baku.pbr(0.76, 0.79, 0.84, 0.94, 0.22).noise(160.0, 0.04))?
    let floor = s.material("Slate", baku.pbr(0.03, 0.035, 0.045, 0.15, 0.42))?
    let _ = s.plane("Floor", 12.0, 12.0)?.mat(floor)?
    let _ = s.rounded_box("Pedestal", 0.7, 0.7, 0.55, 0.04, 4)?.at(0.0, 0.0, 0.275)?.mat(steel)?

    s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.45))?
    s.light(baku.area(80.0, 1.0).at(1.7, 1.2, 1.9).color(0.62, 0.78, 1.0))?
    s.shot(baku.Shot {
        frame: 0,
        name: "Hero",
        camera: baku.camera(45.0).at(1.35, -2.65, 1.35).look_at(0.0, 0.0, 0.42),
    })?

    let burst = baku.Fluid {
        min: [-1.0, -1.0, 0.0], max: [1.5, 1.0, 1.8], grid: [160, 144, 128],
        velocity: [0.85, 0.0, 4.2], radius: 0.055, first: 0, last: 6,
        spread: 0.05, turbulence: 0.12,
    }
    s.blood_jet(burst.at(0.0, 0.0, 0.62).air_shear(140.0, 1.5, 0.30))?
    s.frame(6)?
    s.lint()?
}
```

> **Blood return-type rule:** `pub fn run(s: baku.Scene)` returns `()`. Fluent builder methods (`s.box(...)`, `o.at(...)`, `o.mat(...)`, `mat.update(...)`, `node.float(...)`) return their handle (`Obj`, `Mat`, `ShaderNode`) for chaining — bind `let _ = ...` or end `run` with `s.lint()?` (which returns `()`).

## Warm-Session Iterative Agent Loop

### 1. Build & Measure Blockout / Shot (`--views four_angles --rulers`)
```sh
ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --device GPU
ba run noop.blood  --session s01 --render before.png --spp 64 --size 960x540 --device GPU
```
- `ba` compiles `scene.blood` once into `<runtime>/blood-cache/<blake3>.so`, boots (or attaches to) warm `ba-daemon` session `s01`, executes `ba_blood_entry` via `dlopen`, and renders all 4 ortho-ruler + 3/4 views on the persistent `ba-cycles-worker --serve` GPU worker.
- Re-running an unchanged `.blood` file hits the BLAKE3 artifact cache in `< 0.2 ms` (`cache_hit: true`, `0 ms` compile).

### 2. Surgical Delta Edit on the SAME Warm Session (`0` Scene Rebuild, `0` Fluid Re-Solve!)
Write a small delta script (`relight.blood`) that mutates only what changed:
```blood
use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    // Tweak an existing material or its 134-node Cycles MatGraph in place:
    let steel = s.find_material("Steel")?
    let _ = steel.update(baku.pbr(0.88, 0.72, 0.42, 0.96, 0.14).noise(160.0, 0.03))?

    // Replace or adjust lights without touching meshes or re-solving GPU fluid:
    s.set_light(0, baku.area(260.0, 1.3).at(1.8, -1.4, 2.5).look_at(0.0, 0.0, 0.45).temperature(3400.0))?

    // Reposition or hide an existing mesh if needed:
    let ped = s.find_mesh("Pedestal")?
    let _ = ped.rot(0.0, 0.0, 0.35)?
}
```
Run it against `--session s01`:
```sh
ba run relight.blood --session s01 --render after.png --spp 64 --size 960x540 --device GPU
```
- Every mesh, zero-disk `BARGBA01` texture, rigged asset, and stepped GPU `FluidSession` from `scene.blood` stays resident in RAM/VRAM.
- The warm `ba-cycles-worker --serve` (`blood.worker_pid`) stays hot across calls.

### 3. Visual Diff & Spatial QA on the Exact Same Warm Session
Because `script.run_blood` synchronizes directly with `ba-daemon`'s live in-memory `NativeEngine`, all built-in `ba` inspection, diff, snapshot, render, and export commands work seamlessly on `--session s01`:
```sh
# 2D perceptual diff + heatmap sheet (from inside a .blood script or CLI):
ba image diff before.png after.png

# Pure-Rust 3D BVH geometry diff against a session snapshot:
ba --session s01 snapshot.save --name v1
ba run move_prop.blood --session s01
ba --session s01 spatial.visual_diff --before v1 --out diff3d.png --device GPU

# Exact welded-BVH surface clearance, scene inspection, contact sheets & GLB/Blend export:
ba --session s01 spatial.clearance --a Floor --b Pedestal
ba --session s01 scene.inspect
ba --session s01 render.contact_sheet --path angles.png --device GPU
ba --session s01 export.glb --path model.glb
```
Inside `.blood` scripts you also have direct zero-JSON FFI calls to `baku.visual_diff("before.png", "after.png", "diff.png")?`, `baku.image_stats("after.png")?`, `baku.clearance_exact(a, b)?`, `s.overlaps([a, b])?`, `obj.section(origin, normal)?`, `s.camera_fit(...)?`, and `cam.project(film, xyz)?`.

### 4. Atomic Rollback Guarantee
- **Compile errors** (`blood 0.0.19` type/effect/syntax checks) fail fast with `BLOOD_COMPILE_ERROR` and exact `<file>.blood:LINE:COL` diagnostics before connecting to the session.
- **Runtime errors** (`BaError` `?` propagation, Blood runtime traps like bounds/overflow/assert, or FFI panics) automatically restore `ctx.engine.checkpoint()` and `LiveScene::checkpoint()`, leaving the warm session 100% bit-for-bit unchanged (`details.rolled_back == true`).

## Characters, Rigged Assets & `baku.humanoid` Interop

Two clean character paths are available in `ba run *.blood`:

1. **Direct Blood SDK rigged asset & `.bmot` import inside `scene.blood` (built-in, always available):**
   - `let prop = s.import_blend("prop.blend")?` or `let prop = s.import_glb("prop.glb")?`
   - `let body_mesh = prop.part("Body")?` (returns an `Obj` usable with `FluidCollider.mesh(body_mesh, true)` for sticky wet blood collisions, `baku.clearance_exact`, decals, materials, etc.!)
   - `let actor = s.humanoid("rigged_character.blend")?` (or `.glb`)
   - `let _ = actor.at(0.0, 0.2, 0.0)?.rot(0.0, 0.0, 3.14159)?.pose("clavicle_l", 0.1, 0.0, -0.2)?.motion("walk.bmot", 0)?`
2. **Pre-authoring Meta MHR 127 / GNM v3.0 characters with `baku.humanoid` v2 (`extensions/baku-humanoid`):**
   - `baku.humanoid` v2 (`linux:~/work/creator-humanoid/extensions/baku-humanoid`) is a verified JS Baku extension (no standalone Blood package port yet).
   - You can either export the posed/animated character `.blend`/`.glb` and load it with `s.humanoid(...)` / `s.import_blend(...)`, **OR** invoke `baku.humanoid` directly in `--session s01` first (`ba --session s01 ...`) and then run `ba run light_and_blood.blood --session s01` — `LiveScene` automatically imports all visible meshes, UVs, materials, lights, and cameras from the warm session's in-memory `NativeEngine` so `s.find_mesh(...)` and `FluidCollider.mesh(...)` see them immediately!

## Warm-Delta API Quick Card (`baku.*`)

| Operation | Signature | Purpose |
|---|---|---|
| Find mesh | `s.find_mesh(name: str) -> Obj` | Look up existing mesh in warm session by name |
| Hide / remove mesh | `obj.hide()` / `s.remove_mesh(obj)` | Hide/remove an existing mesh from renders & exports |
| Find material | `s.find_material(name: str) -> Mat` | Look up existing material by name |
| Update PBR in place | `mat.update(spec: baku.Pbr) -> Mat` | Reconfigure Principled PBR on all assigned meshes |
| Edit Cycles node graph | `mat.graph()` → `.node(kind)` / `.bsdf()` | Edit 134 Cycles shader nodes live on existing `Mat` |
| Zero-disk raw textures | `s.image_from_rgba8(...)` / `s.image_from_rgba32f(...)` | Upload raw pixels directly to Cycles (`BARGBA01`) |
| Count / set / clear lights | `s.light_count()`, `s.set_light(i, light)`, `s.clear_lights()` | Surgical relighting without touching geometry or fluids |
| Frame seek | `s.frame(f: u32)` | Set active frame for `--render`, `--save`, and spatial QA |
| Warm sequence | `s.render_sequence(film, dir, opts)` | Render frame range or sparse list (PNG/EXR, resume) on warm worker |
| Native video encode | `baku.encode_sequence(...)` / `s.render_video(...)` | Assemble PNG/EXR + WAV tracks into MP4 (`preview`/`master`/`social`) or ProRes MOV via `ba-edit` |
| Beat stills + sheet | `s.beats(film, dir, marks, opts)` | Render beat stills + labeled `contact_sheet.png` (`grid`/`hero_top`) in one call |
| In-place mesh update | `obj.update_mesh(xyz, normals, indices)` | Deform/rebuild mesh in-place keeping id, material, parent & keys |
| BMesh & modifier stack | `obj.bevel_ex/subdivide/extrude/solidify/remesh/decimate/shrinkwrap/array/mirror_axes`, `obj.add_modifier(...)` | Native BMesh ops, vertex groups, creases, sharp edges & modifier stacks |
| Keyframed lights & world | `s.light(...).key_energy/key_color/key_temperature/spread/ray_visibility`, `s.world_fog/world_sky/world_hdri` | Animate flickering lights, volumetric world haze & Nishita sky in 2 lines |
| Camera, F-curves & constraints | `s.camera_ex/camera_key_*`, `obj.interp(.Bezier)`, `obj.key_scale`, `obj.constraint(.TrackTo, ...)` | Full optical camera, Bezier/Step curves & TrackTo/CopyTransforms/ChildOf |
| Dynamics & fire VDB | `s.force_field(...)`, `obj.cloth_vgroup/cloth_ex/hair_ex`, `s.smoke_ex(SmokeEx { preset: BA_GAS_FIRE, ... })` | Pin vertex groups, wind/turbulence/vortex fields & blackbody fire VDB |
| OCIO, glare, bake & I/O | `s.color_config(...)`, `s.glare(...)`, `s.render_exr(...)`, `obj.bake_selected(...)`, `s.import_asset/export_asset` | AgX/Filmic/ACES, bloom, GPU selected-to-active bake & GLB/FBX/OBJ/STL/PLY/USD/BVH |