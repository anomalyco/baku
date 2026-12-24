---
name: baku-blood
description: Author, light, simulate and visually verify 3D scenes in Blood 0.0.20 with Baku (`ba run *.blood` warm direct-engine scripting and the `bindings/blood` `baku` library).
---

# Direct a shot in Blood

**Lock the reference -> block the action -> add one cause at a time -> prove visually.**

1. Pick one reference frame and one measurable event. Mark horizon, subject height, silhouette, light direction and contact point. Decide which frame must sell the event.
2. Lock a camera. Block at real scale. Check feet, sockets and clearances before adding surface detail. Use real assets for people.
3. Add one cause per pass: bevels, material response, key reflection, motion, collision, spray, weather. Keep camera, frame and seed fixed for comparisons.
4. Call `s.lint()?`, render the critical frame, check `baku.is_blank(path)?` and **open the PNG**. Then inspect a labeled sheet before, during and after the event. Only real 3D Cycles frames from the Blood scene count. **NEVER use `generate_image` for a proof or contact sheet.**

## One Blood API, two workflows

Write `use baku` once; the same `bindings/blood` API powers both workflows:

1. **Agents (`ba run *.blood`)** — compile `.blood` scripts with `blood 0.0.20` into BLAKE3-cached shared libraries (`<runtime>/blood-cache/<blake3>.so` / `.dylib`) and `dlopen` them directly inside a warm `ba-daemon` session against the live in-memory `NativeEngine`:
   - Zero boilerplate — no `main`, no CLI flag parsing, no `Scene.new()` / `close()`.
   - Direct in-place `.blend` editing — zero scene conversion, zero full-scene reload, resident GPU fluids/cloth/hair stay solved, and persistent warm `ba-cycles-worker --serve` stays hot across calls.
   - Transactional and atomic — `checkpoint()` captures engine state before mutating anything, edits stage via `defer_edit_no_flush` and commit via one incremental `flush_deferred()` (preserving `EvalCache` + `delta_arena`), and `BaHostApi` ABI v3 exposes 295 slots. Any compile or runtime error restores the checkpoint bit-for-bit (`details.rolled_back == true`).
2. **External Blood programs & Blood Motion (`bindings/blood` `baku` library)** — link the `baku` package (`bindings/blood/package.blood` + `libba_ffi`) directly from your own Blood application using `Scene.new()`, `Scene.open_blend(path)`, or `Scene.open_native(path)` to open huge production `.blend` files directly in the native engine without import or reconstruction.

## Ergonomic Script Entrypoint (`ba run *.blood`)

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

### 1. Build & Measure Blockout (`--views four_angles --rulers`)

```sh
ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --device GPU
ba run scene.blood --session s01 --still before.png --at f6 --spp 64 --size 960x540 --device GPU
```

- `ba` compiles `scene.blood` once into `<runtime>/blood-cache/<blake3>.so`, boots (or attaches to) warm `ba-daemon` session `s01`, executes `ba_blood_entry` via `dlopen` directly against the live `NativeEngine`, and renders all 4 ortho-ruler + 3/4 views on the persistent `ba-cycles-worker --serve` GPU worker.
- Re-running an unchanged `.blood` file hits the BLAKE3 artifact cache in `< 0.2 ms` (`cache_hit: true`, `0 ms` compile).
- Inside scripts, `s.views("four_angles", film, "scale.png", baku.Views { rulers: true, targets: [prop] })?` gives front (X,Z), right (Y,Z), top (X,Y) in metres and a clean three-quarter view. Omit targets for the whole scene. The overlay never enters geometry, shadows or QA.

### 2. Surgical Delta Edit on the SAME Warm Session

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

### 3. Visual Diff, Spatial QA & Texture Iteration

Because `ba run *.blood` edits the live in-memory `NativeEngine` directly in place, all built-in `ba` inspection, diff, snapshot, render, and export commands work seamlessly on `--session s01`:

```sh
# 2D perceptual diff + heatmap sheet:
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

Inside `.blood` scripts you also have direct zero-JSON FFI calls:
- **Framing & contact:** `s.frame(8)?`, `s.camera_fit`, `cam.project`, `baku.clearance_exact(a, b)?`, `s.overlaps([a, b])?`, `a.section(origin, normal)?`.
- **Visual diff & stats:** `baku.visual_diff("before.png", "after.png", "diff.png")?`, `baku.image_stats("after.png")?`, `baku.visual_diff_scenes(...)` ([Read the metrics](references/diagnosis.md)).
- **Zero-disk textures:** `s.image_from_rgba8` / `s.image_from_rgba32f`, `mat.map_image`, `texture_extract`, `texture_delight`, `texture_project` ([Texture recipes](references/materials.md)).

### 4. Atomic Rollback Guarantee

- **Compile errors** (`blood 0.0.20` type/effect/syntax checks) fail fast with `BLOOD_COMPILE_ERROR` and exact `<file>.blood:LINE:COL` diagnostics before connecting to the session.
- **Runtime errors** (`BaError` `?` propagation, Blood runtime traps like bounds/overflow/assert, or FFI panics) restore the run's atomic `checkpoint()`: deferred edits are discarded without flushing, and the warm session stays 100% bit-for-bit unchanged (`details.rolled_back == true`).

## Examples & First Run

From a source checkout on Linux, use Blood **0.0.20** and the bundled Cycles worker. Live solvers need a compute GPU even for CPU rendering. Use `--device OPTIX` for NVIDIA, `METAL` on supported Macs, `GPU`, or `CPU`. Override worker discovery with `BA_CYCLES_WORKER`.

```sh
blood --version
ba run bindings/blood/examples/demo_blood_rig.blood --session demo --still rise.png --at f6 --samples 64 --save rise.blend --device OPTIX
ba run bindings/blood/examples/demo_blood_rig.blood --session demo --views four_angles --rulers --target Mount --target Seal --target Sleeve --at f6 --sheet scale.png --size 512x512 --device OPTIX
```

Reproduce the complete [pocket camera inspection](examples/inspection.blood) (RTX/OptiX). It writes the two shots, a projected swatch, a heatmap and two diff sheets in the working directory:

```sh
mkdir -p target/proof
(cd target/proof && ba run ../../bindings/blood/examples/inspection.blood --session inspect --views four_angles --rulers --at f8 --sheet ortho-rulers.png --device OPTIX)
```

Try `ba run bindings/blood/examples/shader_decal.blood --session decal --at f11 --still wet.png --samples 192 --device OPTIX` from the checkout root for the procedural gauge and jet. `ba run bindings/blood/examples/diagnostics.blood --session diag --at f7 --still flag-shot.png --device OPTIX` also writes a UV bake, a multilayer EXR and AO/clay frames.

In `bindings/blood`, `blood check && blood test` validates the full `baku` library, and `blood map --sig 'baku.*'` lists the exact API. See `film.blood`, `model.blood`, `assets.blood`, `fluid.blood`, `shader.blood`, `texture.blood`, `vision.blood`, and `objects.blood` for defaults.

## Programmatic Sequence, Video & Beat APIs

Available both in `ba run *.blood` (via `BaHostApi` ABI v3) and in external Blood binaries linking `bindings/blood`:

- `s.render_sequence(film, "frames/", baku.SequenceOptions { start_frame: 1, end_frame: 48, format: baku.BA_SEQ_PNG, overwrite: false })?` — warm persistent Cycles worker across every frame (supports PNG/EXR, sparse frames, resume).
- `baku.encode_sequence("frames/", "frame_%04d.png", 1, 48, 1, baku.VideoOptions { fps_num: 24, preset: baku.BA_VIDEO_MASTER, audio: [baku.AudioTrack { path: "mix.wav" }] }, "out.mp4")?` — native `ba-edit` H.264 (`preview`/`master`/`social`) or ProRes 422 HQ (`prores`).
- `s.render_video(film, "out.mp4", baku.RenderVideoOptions { start_frame: 1, end_frame: 48, preset: baku.BA_VIDEO_PREVIEW })?` — warm sequence render + native encode in one call.
- `s.beats(film, "out_beats/", marks, baku.BeatsOptions { layout: baku.BA_SHEET_HERO_TOP, title: "Pass 1" })?` (or `s.beats_auto(...)`) — beat stills + labeled contact sheet in one call.

## Characters, Rigged Assets & `baku.humanoid` Interop

1. **Direct Blood SDK rigged asset & `.bmot` import (built-in, always available):**
   - `let prop = s.import_blend("prop.blend")?` or `let prop = s.import_glb("prop.glb")?`
   - `let body_mesh = prop.part("Body")?` (returns an `Obj` usable with `FluidCollider.mesh(body_mesh, true)` for sticky wet blood collisions, `baku.clearance_exact`, decals, materials, etc.)
   - `let actor = s.humanoid("rigged_character.blend")?` (or `.glb`)
   - `let _ = actor.at(0.0, 0.2, 0.0)?.rot(0.0, 0.0, 3.14159)?.pose("clavicle_l", 0.1, 0.0, -0.2)?.motion("walk.bmot", 0)?`
2. **Pre-authoring Meta MHR 127 / GNM v3.0 characters with `baku.humanoid`:**
   - Export the posed/animated character `.blend`/`.glb` and load it with `s.humanoid(...)` / `s.import_blend(...)`, **OR** invoke `baku.humanoid` in `--session s01` first and then run `ba run light_and_blood.blood --session s01` — the warm session's `NativeEngine` already holds those meshes, UVs, materials, lights, and cameras, so `s.object(name)`, `s.find_light(name)`, `s.camera(name)`, and `FluidCollider.mesh(...)` see them immediately.

## Game assets, UVs, attributes & baking

Use typed `use baku` calls for asset housekeeping and baking in the same warm session:

- **Baking:** `o.bake(baku.BakeOptions { ... })?` or `s.bake_object(target, baku.BakeOptions { ... })?` bakes one object; `s.bake_selected_to_active(target, sources, baku.BakeOptions { ... })?` bakes high-poly `sources` onto `target`. `BakeOptions` carries `kind: BakeType`, `pass_filter: Vec<BakePassFilter>`, `uv_layer`, `width`, `height`, `samples`, `margin`, `margin_type: BakeMarginType`, `normal_space: BakeNormalSpace`, `normal_swizzle`, `material_slots`, `device`, `format: BakeFormat`, `path`, `image_name`, `frame: Option<u32>`, `unwrap` and selected-to-active cage settings (`use_cage`, `cage_object`, `cage_extrusion`, `max_ray_distance`). `BakeType` has all 12 passes: `.Combined`, `.Diffuse`, `.Glossy`, `.Transmission`, `.Ao`, `.Shadow`, `.Emit`, `.Environment`, `.Normal`, `.Roughness`, `.Uv`, `.Position`; `BakePassFilter` picks `.Direct`, `.Indirect`, `.Color`, `.Diffuse`, `.Glossy`, `.Transmission`, `.Emit`; `BakeNormalSpace` `.Tangent`/`.Object`/`.World`; `BakeMarginType` `.Extend`/`.AdjacentFaces`; `BakeFormat` `.Auto`/`.Exr32`/`.Png16`/`.Png8`. On the CLI use `ba bake` (`ba bake --help` / `ba describe bake.cycles`).
- **UVs:** `o.uv_layers()`, `o.uv_add(name)`, `o.uv_remove(name)`, `o.uv_set_active(name)`, `o.uv_set_active_render(name)`, `o.uv_smart_project(...)`, `o.uv_lightmap_pack(...)`; `o.uv_named(...)` and `o.uv_unwrap(name, method, margin)` remain available for explicit data and named unwraps.
- **Attributes & vertex colours:** `o.attr_names()`, `o.attr_add(name, domain, kind)`, `o.attr_remove(name)`, `o.attr_set_colors(name, rgba)`, `o.attr_read_colors(name)`; `AttrKind` selects the attribute element type. Read attributes in shaders through an `attribute` node.
- **Material slots & images:** `o.material_slots()`, `o.set_material_slot(index, mat)`, `o.clear_material_slot(index)`, `o.clear_materials()`, `s.find_image(name)`, `s.image_save(image, path)`, `s.image_pack(image)`, and `s.save_blend_ex(path, baku.SaveBlendOptions { ... })?` for save options beyond `s.save_blend_current(path)?`.
- **Asset I/O:** `s.import_asset(path)?` and `s.export_asset_ex(path, baku.ExportOptions { ... })?`; `ExportOptions` carries `selected_only`, `draco`, `VertexColorMode` and `AnimationMode` (`.Actions`, `.NlaTracks`, `.ActiveActions`, `.Scene`).
- **Cleanup & counts:** `s.object_remove(o)`, `s.purge_orphans()`, `s.scene_objects()`, `o.poly_count()`, `o.mesh_counts()`, `s.object_bounds(o)` / `o.bounds()`, `s.object_poly_count(name)`.
- **Snow export:** `let snow = s.snow(baku.Snow { ... })?` then `s.snow_materialize(snow, frame, "Snow")?` materializes the solved cover at that frame and `s.snow_bake_maps(snow, frame, baku.SnowBakeOptions { ... })?` writes its maps; on the CLI use `ba bake.snow`.

## Native GPU liquids & blood optics

- **ALWAYS leave `material: .None` on `baku.Fluid` for blood/liquids** — NEVER hand-code flat opaque `Pbr` materials for blood! With `material: .None`, `ArterialBlood` / `ThickBlood` automatically build the full multi-node Cycles blood shader graph: dual-BSDF `RANDOM_WALK` hemoglobin subsurface + mirror-wet clear film, 2-octave micro-ripple normal bump, dark oxblood heterogeneity swirl (`rgb_ramp`), true Beer–Lambert volume absorption (deep claret-black pools with vivid crimson thin rims), and translucent ruby splash droplets.
- Use `s.liquid(baku.Fluid { emitters: [...], colliders: [...], ... })` (or `s.blood_jet(...)` with `.prefill_box(min, max)` / `.prefill_mesh(obj)`) to combine arbitrary conserved APIC/FLIP emitters (`FluidEmitter.box`, `.mesh`, `.sphere`, `.cylinder`, `.jet`, `.mesh_surface`, `.crown_ring`, `.wall_splat`) and sticky colliders (`FluidCollider.mesh(obj, true).with_adhesion(24.0)`) in a single simulation with real impact/crest whitewater splash + `AirShear` 80-tri smooth ellipsoidal droplets.

## Native GPU snow

- Build and key every solid first, then call `s.snow(baku.Snow { ... })` last. Start from [`examples/first_snow.blood`](examples/first_snow.blood), a `pub fn run(s: baku.Scene)` script for `ba run`.
- **Cover** any mesh at any depth with `SnowCoverSpec` (`depth_m` from a millimetre to metres). `cell` is the grid size; keep it under a third of the depth or of the smallest print you want to read, e.g. 8 mm for tread.
- Keyed mesh solids (location/rotation, no scale change) are sampled per frame; re-running a script on a warm session reuses the matching snow source, and frame seeking re-solves or hits its frame cache. `s.snow_stats(index)` reports solver stats; `measure_contact: true` enables `s.snow_contact(index, solid)`.
- **Solids** are meshes, planes, boxes, spheres, capsules or cylinders. `with_grip(friction, adhesion_pa)` sets the bond: a layer of depth `h` lets go once it is pulled harder than `adhesion / (density * h)`. Use about 0 for tools and tyres, 40-200 for branches and roofs.
- **Materials:** `snow_powder()`, `snow_packed()`, `snow_slush()`, `snow_crust()`. Raise `displacement` for higher rims, `cohesion` and `tensile` for blocks that hold together.
- `fall` adds flakes and, with `accumulation` (mm/s), grows the cover. `powder` sheds grains from fast, broken snow. `wind` flows around the solids.
- Set `cache` to a folder to solve once and render many times. Leave `look` alone for the built-in snow shader, or edit `s.snow_material("Snow", 1.0, 0.03)`.
- **Two-way GPU snow-liquid coupling:** When a scene has both `s.snow(...)` and `s.liquid(...)` (or `s.blood_jet(...)`) with overlapping world bounds, two-way GPU coupling is enabled automatically with zero CPU round-trips: unsaturated snow is permeable and absorbs free-surface liquid into its pores via Darcy-Richards infiltration (Calonne 2012 permeability, temperature-dependent viscosity, capillary collapse), with Stefan enthalpy phase change (334 kJ/kg) melting warm/hot liquid into 0 C meltwater cavities, refreezing sub-zero liquid into a sealing ice glaze (`snow_glaze`), ponding/exfiltrating only at saturation or impermeable ground, darkening clear-water wet snow via `snow_state.b`, and staining pigmented liquids via `snow_stain`. Liquid VRAM budgets auto-size from the GPU adapter (no hardcoded 4 GiB cap). Disable with `s.couple_snow_liquid(false)?` (or `couple_liquid: false` / `couple_snow: false`) for zero overhead, or fine-tune with `s.snow_liquid_coupling(baku.SnowLiquidCoupling { ... })?`.
- Imported GLB parts keep their Y-up mesh: when you key their rotation, turn them upright in the same pose.
## Full Baku Subsystem APIs (Zero Workarounds)
## Direct Scene, Object, Material, Light, Camera & Subsystem Quick Card (`baku.*`)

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
| In-place mesh update | `obj.update_mesh(xyz, normals, indices)` | Deform/rebuild mesh in-place keeping id, material, parent & keys |
| BMesh & modifier stack | `obj.bevel_ex/subdivide/extrude/solidify/boolean_op/smooth_verts/recalc_normals/merge_by_distance/remesh/decimate/shrinkwrap/array/mirror_axes`, `obj.add_modifier(...)`, `obj.vertex_group(...)`, `obj.creases(...)`, `obj.sharp_edges(...)` | Native BMesh ops, vertex groups, creases, sharp edges & modifier stacks |
| In-place material tweaks | `m.name()`, `m.set_base_color(...)`, `m.set_roughness(...)`, `m.set_metallic(...)`, `m.set_emission(...)`, `m.set_ior(...)`, `m.set_subsurface(...)`, `mat.update(spec)` | Change Principled parameters without rebuilding the node graph |
| MatGraph builders & look helpers | `s.graph("Mat")` / `mat.graph()` -> `principled`, `principled_volume`, `principled_hair`, `glass`, `emission`, `noise`, `voronoi`, `color_ramp`, `bump`, `ao`, `bevel_node`, `make_grime`, `make_worn_metal`, `make_glass`, `make_emissive`, `make_weathering`, `make_parallax_window` | Edit 134 Cycles shader nodes and procedural looks live |
| Zero-disk raw textures | `s.image_from_rgba8(...)` / `s.image_from_rgba32f(...)` | Upload raw pixels directly to Cycles (`BARGBA01`) |
| Direct lights & keyframing | `s.find_light(name)`, `s.add_light(...)`, `s.light(...)` (`at`, `look_at`, `energy`, `color`, `temperature`, `spread`, `shadow`, `ray_visibility`, `hide_from_camera`, `show_in_camera`, `key_energy`, `key_color`, `key_temperature`, `interp`, `as_obj`) | Address, add, animate, hide from camera (`RAY_CAMERA..RAY_ALL`), and relight without touching geometry or fluids |
| World lighting & sky | `s.world_fog(...)`, `s.world_sky(...)`, `s.world_hdri(...)` | Volumetric world haze, Nishita sky and HDRI environments |
| Direct cameras & F-curves | `s.camera(name)`, `s.active_camera()`, `s.add_camera(name, cfg)`, `s.camera_ex(...)`, `s.camera_key_loc/target/lens/dof(...)`, `s.camera_shutter(...)`, `s.camera_interp(...)`, `obj.key_scale(...)`, `obj.interp(...)`, `obj.constraint(.TrackTo, ...)` | Full optical camera, Bezier/Step/Linear curves & constraints |
| Dynamics & fire VDB | `s.force_field(...)`, `obj.cloth_vgroup/cloth_ex/soft_body_vgroup/hair_ex`, `s.smoke_ex(SmokeEx { preset: BA_GAS_FIRE, ... })` | Pin vertex groups, wind/turbulence/vortex fields & blackbody fire VDB |
| OCIO, glare, EXR & I/O | `s.color_config(...)`, `s.glare(...)`, `s.render_exr(...)`, `s.import_asset/export_asset`, `s.link_asset(blend_path, name, make_override)` | AgX/Filmic/ACES, bloom, asset linking & GLB/FBX/OBJ/STL/PLY/USD/BVH/BLEND |
| Bake, UVs, attributes & cleanup | `o.bake(BakeOptions)`, `s.bake_object`, `s.bake_selected_to_active`, `o.uv_layers/uv_add/uv_remove/uv_set_active/uv_set_active_render/uv_smart_project/uv_lightmap_pack`, `o.attr_names/attr_add/attr_remove/attr_set_colors/attr_read_colors`, `o.set_material_slot/clear_material_slot/clear_materials`, `s.find_image/image_save/image_pack`, `s.save_blend_ex`, `s.export_asset_ex`, `s.object_remove/purge_orphans/scene_objects`, `o.poly_count/mesh_counts`, `s.object_bounds/object_poly_count`, `s.snow_materialize/snow_bake_maps` | Full game-asset, UV, colour, bake and cleanup pipeline in one warm session |

## Physical contracts

- Metres, Z up, XYZ Euler radians. Exceptions: `smooth` and shutter angle in degrees, lens in mm, temperature in K. Curved primitives start smooth with 60° creases.
- Light and material values are scene-linear. Use `srgb` once for display swatches. Local lamp energy is radiant power; sun energy is irradiance. Background RGB is radiance.
- Handles belong to one scene. Apply `?` to checked edits. Frames are absolute integers from zero; keys interpolate and hold endpoints. A shot cuts on its frame, a beat labels one frame.
- `Film` defaults to 960×540, 32 samples, CPU, `denoise: false`. Pass `baku.Film { width: 960, height: 540, samples: 32, device: "GPU", denoise: true }` to enable OpenImageDenoise on `s.render(film, path, frame)?` and `s.contact_sheet(film, path, sheet)?`. Use `s.save_blend_current(path)?` (live engine) or `s.save_blend(path, frame)?` (snapshot).
- Ray-visibility constants: `RAY_CAMERA` (1), `RAY_DIFFUSE` (2), `RAY_GLOSSY` (4), `RAY_TRANSMISSION` (8), `RAY_VOLUME` (16), `RAY_SHADOW` (32), `RAY_ALL` (63). For lights, use `light.hide_from_camera()?` / `light.show_in_camera()?` (or `light.ray_visibility(mask)?`) so area softboxes illuminate without showing up as white cards in camera.

| Symptom or decision | Guide |
|---|---|
| Facets, toy blocks, floating contact | [Geometry](references/geometry.md) |
| Procedural rust, AO, splatter, gauge or stencil | [MatGraph and decals](references/shader.md) |
| Shutter, attributes, morphs, ray visibility, cloth, rigid bodies, hair, baking or AOVs | [Dynamics and diagnostics](references/dynamics.md) |
| Plastic metal, wrong color, missing relief | [Materials](references/materials.md) |
| Flat ambient wash, no rim, clipped highlights | [Lighting](references/lighting.md) |
| Jet, collision, streaks, pools, beads or smoke | [Fluid](references/fluid.md) |
| Staged actors, wardrobe, grip or motion | [Characters](references/characters.md) |
| Empty frame, inexplicable cut, cheap-looking shot | [Diagnosis](references/diagnosis.md) |