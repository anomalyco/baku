---
name: baku-blood-hotload
description: Warm-session iterative 3D authoring, GPU fluid/cloth/hair dynamics, Cycles lighting and visual QA via direct in-place Blood 0.0.20 execution (`ba run *.blood` + `dlopen` + `BaHostApi` ABI v3).
---

# Warm-Session Hot-Loaded Blood Scripting (`ba run *.blood`)

Compile `.blood` scripts with `blood 0.0.20` into BLAKE3-cached shared libraries (`<runtime>/blood-cache/<blake3>.so` / `.dylib`) and `dlopen` them directly inside a warm `ba-daemon` session against the live in-memory `NativeEngine` — **direct in-place execution with zero scene conversion, zero full-scene reload, zero fluid re-solve, persistent warm `ba-cycles-worker --serve`, full static type-checking before mutating anything, and atomic rollback on any error**.

Every run is transactional and in-place:
- `checkpoint()` captures engine state atomically before the script mutates anything.
- Edits are staged with `defer_edit_no_flush` and committed by a single incremental `flush_deferred()`, preserving the `EvalCache` + `delta_arena` fast path.
- `BaHostApi` ABI v3 exposes 266 slots, including the 75 new scene/object/material/light/camera C ABI functions.
- A compile error or runtime trap restores the checkpoint and leaves the session bit-for-bit unchanged.

## One Blood API, two runtimes

The same `use baku` source works in both runtimes:

- **Warm `ba run *.blood`** executes directly against the session's live `NativeEngine`.
- **Standalone compiled `baku-lib` binaries** use the same API: `Scene.new()` for an empty scene, `Scene.open_blend(path)` for a stock Blender 5.3 `.blend`, and `Scene.open_native(path)` to open huge production `.blend` files directly in the native engine without import or reconstruction.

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

## Direct scene, object, material, light & camera API (zero `bpy`)

- **Scene queries:** `s.scene_info()`, `s.object(name)`, `s.find_object(name)`, `s.objects(pattern)`, `s.selected()`, `s.select(...)`, `s.collection(name)`, `s.collections()`, `s.materials()`, `s.lights()`, `s.cameras()`, `s.current_frame()`, `s.frame_range(start, end)`, `s.fps(n)`, `s.save_blend_current(path)`, `s.clearance(a, b)`.
- **Object inspection & transforms:** `o.name()`, `o.kind()`, `o.bounds()`, `o.pos()`, `o.rotation()`, `o.scale_vec()`, `o.move_by(...)`, `o.rotate_by(...)`, `o.scale_uniform(...)`, `o.place_on(target)`, `o.align_to(...)`, `o.parent_obj()`, `o.unparent()`, `o.children()`, `o.duplicate(name)`, `o.instance(name)`, `o.delete()`, `o.hide()`, `o.show()`, `o.is_hidden()`, `o.material_slots()`, `o.modifiers()`, `o.shape_keys()`, `o.attributes()`.
- **Modeling & shape keys:** `o.join([others])`, `o.set_modifier_param(mod, param, val)`, `o.remove_modifier(mod)`, `o.apply_modifiers()`, `o.set_shape_key(name, val)`, `o.key_shape_key_named(name, frame, val)`.
- **In-place material tweaks (no node-graph rebuild):** `m.name()`, `m.set_base_color(...)`, `m.set_roughness(...)`, `m.set_metallic(...)`, `m.set_emission(...)`, `m.set_ior(...)`, `m.set_subsurface(...)`, and the other Principled parameter setters/getters. `MatGraph` look helpers: `g.make_grime(...)`, `g.make_worn_metal(...)`, `g.make_glass(...)`, `g.make_emissive(...)`, `g.make_weathering(...)`, `g.make_parallax_window(...)`.
- **Direct light handles:** `s.find_light(name)` / `s.add_light(...)` with `at`, `look_at`, `energy`, `color`, `temperature`, `spread`, `shadow`, `key_energy`, `as_obj`.
- **Direct camera handles:** `s.camera(name)` / `s.active_camera()` / `s.add_camera(name, cfg)` with `at`, `look_at`, `lens`, `dof`, `shift`, `activate`, `frame_object`, `as_obj`.
- **Master asset linking & overrides:** `s.link_asset(blend_path, name, make_override)`.

## Warm-Session Iterative Agent Loop

### 1. Build & Measure Blockout / Shot (`--views four_angles --rulers`)
```sh
ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --device GPU
ba run noop.blood  --session s01 --render before.png --spp 64 --size 960x540 --device GPU
```
- `ba` compiles `scene.blood` once into `<runtime>/blood-cache/<blake3>.so`, boots (or attaches to) warm `ba-daemon` session `s01`, executes `ba_blood_entry` via `dlopen` directly against the live `NativeEngine`, and renders all 4 ortho-ruler + 3/4 views on the persistent `ba-cycles-worker --serve` GPU worker.
- Re-running an unchanged `.blood` file hits the BLAKE3 artifact cache in `< 0.2 ms` (`cache_hit: true`, `0 ms` compile).

### 2. Surgical Delta Edit on the SAME Warm Session (zero conversion, zero reload, zero fluid re-solve)
Write a small delta script (`relight.blood`) that mutates only what changed, directly in-place:
```blood
use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    // Tweak an existing material in place without rebuilding its Cycles node graph:
    let steel = s.find_material("Steel")?
    let _ = steel.set_metallic(0.96)?.set_roughness(0.14)?

    // Move and aim an existing light directly, without touching meshes or re-solving GPU fluid:
    let key = s.find_light("Key")?
    let _ = key.set_energy(260.0)?.look_at(0.0, 0.0, 0.45)?.set_temperature(3400.0)?

    // Reposition or hide an existing object:
    let ped = s.object("Pedestal")?
    let _ = ped.rotate_by(0.0, 0.0, 0.35)?
}
```
Run it against `--session s01`:
```sh
ba run relight.blood --session s01 --render after.png --spp 64 --size 960x540 --device GPU
```
- Every mesh, zero-disk `BARGBA01` texture, rigged asset, and stepped GPU `FluidSession` from `scene.blood` stays resident in RAM/VRAM.
- The warm `ba-cycles-worker --serve` (`blood.worker_pid`) stays hot across calls.

### 3. Visual Diff & Spatial QA on the Exact Same Warm Session
Because `ba run *.blood` edits the live in-memory `NativeEngine` directly in place, all built-in `ba` inspection, diff, snapshot, render, and export commands work seamlessly on `--session s01`:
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
- **Compile errors** (`blood 0.0.20` type/effect/syntax checks) fail fast with `BLOOD_COMPILE_ERROR` and exact `<file>.blood:LINE:COL` diagnostics before connecting to the session.
- **Runtime errors** (`BaError` `?` propagation, Blood runtime traps like bounds/overflow/assert, or FFI panics) restore the run's atomic `checkpoint()`: deferred edits are discarded without flushing, and the warm session stays 100% bit-for-bit unchanged (`details.rolled_back == true`).

## Characters, Rigged Assets & `baku.humanoid` Interop

Two clean character paths are available in `ba run *.blood`:

1. **Direct Blood SDK rigged asset & `.bmot` import inside `scene.blood` (built-in, always available):**
   - `let prop = s.import_blend("prop.blend")?` or `let prop = s.import_glb("prop.glb")?`
   - `let body_mesh = prop.part("Body")?` (returns an `Obj` usable with `FluidCollider.mesh(body_mesh, true)` for sticky wet blood collisions, `baku.clearance_exact`, decals, materials, etc.!)
   - `let actor = s.humanoid("rigged_character.blend")?` (or `.glb`)
   - `let _ = actor.at(0.0, 0.2, 0.0)?.rot(0.0, 0.0, 3.14159)?.pose("clavicle_l", 0.1, 0.0, -0.2)?.motion("walk.bmot", 0)?`
2. **Pre-authoring Meta MHR 127 / GNM v3.0 characters with `baku.humanoid` v2 (`extensions/baku-humanoid`):**
   - `baku.humanoid` v2 (`linux:~/work/creator-humanoid/extensions/baku-humanoid`) is a verified JS Baku extension (no standalone Blood package port yet).
   - You can either export the posed/animated character `.blend`/`.glb` and load it with `s.humanoid(...)` / `s.import_blend(...)`, **OR** invoke `baku.humanoid` directly in `--session s01` first (`ba --session s01 ...`) and then run `ba run light_and_blood.blood --session s01` — the warm session's `NativeEngine` already holds those meshes, UVs, materials, lights, and cameras, so `s.object(name)`, `s.find_object(name)`, `s.find_light(name)`, `s.camera(name)`, and `FluidCollider.mesh(...)` see them immediately. Standalone binaries open huge production `.blend` files through `Scene.open_native(path)`.

## Psychoscript retirement (`ba script` deprecated)

`ba script` is deprecated. Use `ba run *.blood` as the scripting and modeling interface for both scratch scenes and multi-GB live `.blend` sessions.

- Before: `ba script edit.psy` with `bpy`/Psychoscript helpers → After: `pub fn run(s: baku.Scene)` in `edit.blood`, run with `ba run edit.blood --session s01`.
- Before: `bpy`/Psychoscript scene mutation → After: typed `use baku` calls (`o.move_by(...)`, `m.set_roughness(...)`, `s.select(...)`, `s.add_camera(...)`, `s.link_asset(...)`).

## Warm-Delta API Quick Card (`baku.*`)

| Operation | Signature | Purpose |
|---|---|---|
| Scene query | `s.scene_info()`, `s.object(name)`, `s.find_object(name)`, `s.objects(pattern)` | Inspect live scene and look up objects by name/pattern |
| Selection & collections | `s.selected()`, `s.select(...)`, `s.collection(name)`, `s.collections()` | Read/set selection and traverse collections |
| Scene inventory | `s.materials()`, `s.lights()`, `s.cameras()` | Enumerate materials, lights and cameras |
| Frame & timing | `s.current_frame()`, `s.frame_range(start, end)`, `s.fps(n)`, `s.frame(f)` | Read/set frame range, fps and active frame |
| Save live scene | `s.save_blend_current(path)` | Save current live scene state without flattening |
| Clearance | `s.clearance(a, b)` / `baku.clearance_exact(a, b)` | Signed welded-BVH surface distance |
| Object inspect & transform | `o.name()`, `o.kind()`, `o.bounds()`, `o.pos()`, `o.rotation()`, `o.scale_vec()`, `o.move_by(...)`, `o.rotate_by(...)`, `o.scale_uniform(...)`, `o.place_on(target)`, `o.align_to(...)` | Query and edit objects in place |
| Object hierarchy & lifecycle | `o.parent_obj()`, `o.unparent()`, `o.children()`, `o.duplicate(name)`, `o.instance(name)`, `o.delete()`, `o.hide()`, `o.show()`, `o.is_hidden()` | Parent/child edits, duplication, instancing, visibility and deletion |
| Object data | `o.material_slots()`, `o.modifiers()`, `o.shape_keys()`, `o.attributes()` | Inspect material slots, modifiers, shape keys and attributes |
| Modeling & shape keys | `o.join([others])`, `o.set_modifier_param(mod, param, val)`, `o.remove_modifier(mod)`, `o.apply_modifiers()`, `o.set_shape_key(name, val)`, `o.key_shape_key_named(name, frame, val)` | Join meshes, tune modifiers, apply stack and key shape keys |
| In-place material tweaks | `m.name()`, `m.set_base_color(...)`, `m.set_roughness(...)`, `m.set_metallic(...)`, `m.set_emission(...)`, `m.set_ior(...)`, `m.set_subsurface(...)`, `mat.update(spec)` | Change Principled parameters without rebuilding the node graph |
| MatGraph look helpers | `g.make_grime`, `g.make_worn_metal`, `g.make_glass`, `g.make_emissive`, `g.make_weathering`, `g.make_parallax_window` | Reusable procedural look construction |
| Edit Cycles node graph | `mat.graph()` → `.node(kind)` / `.bsdf()` | Edit 134 Cycles shader nodes live on existing `Mat` |
| Zero-disk raw textures | `s.image_from_rgba8(...)` / `s.image_from_rgba32f(...)` | Upload raw pixels directly to Cycles (`BARGBA01`) |
| Direct lights | `s.find_light(name)`, `s.add_light(...)` (`at`, `look_at`, `energy`, `color`, `temperature`, `spread`, `shadow`, `key_energy`, `as_obj`) | Address, add, animate and convert lights without touching geometry or fluids |
| Count / set / clear lights | `s.light_count()`, `s.set_light(i, light)`, `s.clear_lights()` | Surgical relighting without touching geometry or fluids |
| Direct cameras | `s.camera(name)`, `s.active_camera()`, `s.add_camera(name, cfg)` (`at`, `look_at`, `lens`, `dof`, `shift`, `activate`, `frame_object`, `as_obj`) | Find, add, aim and frame cameras |
| Asset linking | `s.link_asset(blend_path, name, make_override)` | Link a master `.blend` asset and optionally create overrides |
| Warm sequence | `s.render_sequence(film, dir, opts)` | Render frame range or sparse list (PNG/EXR, resume) on warm worker |
| Native video encode | `baku.encode_sequence(...)` / `s.render_video(...)` | Assemble PNG/EXR + WAV tracks into MP4 (`preview`/`master`/`social`) or ProRes MOV via `ba-edit` |
| Beat stills + sheet | `s.beats(film, dir, marks, opts)` | Render beat stills + labeled `contact_sheet.png` (`grid`/`hero_top`) in one call |
| In-place mesh update | `obj.update_mesh(xyz, normals, indices)` | Deform/rebuild mesh in-place keeping id, material, parent & keys |
| BMesh & modifier stack | `obj.bevel_ex/subdivide/extrude/solidify/remesh/decimate/shrinkwrap/array/mirror_axes`, `obj.add_modifier(...)` | Native BMesh ops, vertex groups, creases, sharp edges & modifier stacks |
| Keyframed lights & world | `s.light(...).key_energy/key_color/key_temperature/spread/ray_visibility`, `s.world_fog/world_sky/world_hdri` | Animate flickering lights, volumetric world haze & Nishita sky in 2 lines |
| Camera, F-curves & constraints | `s.camera_ex/camera_key_*`, `obj.interp(.Bezier)`, `obj.key_scale`, `obj.constraint(.TrackTo, ...)` | Full optical camera, Bezier/Step curves & TrackTo/CopyTransforms/ChildOf |
| Dynamics & fire VDB | `s.force_field(...)`, `obj.cloth_vgroup/cloth_ex/hair_ex`, `s.smoke_ex(SmokeEx { preset: BA_GAS_FIRE, ... })` | Pin vertex groups, wind/turbulence/vortex fields & blackbody fire VDB |
| OCIO, glare, bake & I/O | `s.color_config(...)`, `s.glare(...)`, `s.render_exr(...)`, `obj.bake_selected(...)`, `s.import_asset/export_asset` | AgX/Filmic/ACES, bloom, GPU selected-to-active bake & GLB/FBX/OBJ/STL/PLY/USD/BVH |
