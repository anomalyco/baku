---
name: baku-blood
description: Author, light, simulate and visually verify 3D films in Blood 0.0.20 with Baku, native GPU fluids, rigged actors and Cycles.
---

# Direct a shot in Blood

**Lock the reference → block the action → add one cause at a time → prove visually.**

1. Pick one reference frame and one measurable event. Mark horizon, subject height, silhouette, light direction and contact point. Decide which frame must sell the event.
2. Lock a camera. Block at real scale. Check feet, sockets and clearances before adding surface detail. Use real assets for people.
3. Add one cause per pass: bevels, material response, key reflection, motion, collision, spray, weather. Keep camera, frame and seed fixed for comparisons.
4. Call `s.lint()?`, render the critical frame, check `baku.is_blank(path)?` and **open the PNG**. Then inspect a labeled sheet before, during and after the event. Only real 3D Cycles frames from the Blood program count. **NEVER use `generate_image` for a proof or contact sheet.**

## Agent iteration loop

1. **Measure the blockout.** `s.views("four_angles",film,"scale.png",baku.Views { rulers: true, targets: [prop] })?` gives front (X,Z), right (Y,Z), top (X,Y) in metres and a clean three-quarter view. Omit targets for the whole scene. The overlay never enters geometry, shadows or QA.
2. **Lock framing and check contact.** Seek with `s.frame(8)?`. Use `s.camera_fit` and `cam.project` to check pixel margins, `baku.clearance_exact(a,b)?` for signed surface distance and closest points, `s.overlaps([a,b])?` for intersections, and `a.section` to see a cut.
3. **Edit one thing, then diff.** Render before and after with the same camera and settings. Open `baku.visual_diff("before.png","after.png","diff.png")?`'s sheet and check the heatmap against the intended edit. Check `baku.image_stats("after.png")?` for blank or clipped frames. Use `visual_diff_scenes` for a 3D change box. [Read the metrics](references/diagnosis.md).
4. **Iterate on texture without temporary image files.** Upload `s.image_from_rgba8` or `s.image_from_rgba32f`, then `mat.map_image`. For photos, rectify with `texture_extract`, remove uneven light with `texture_delight`, then `texture_project` onto a named UV layer. [Texture recipes](references/materials.md).

## One Blood API, two runtimes

Write `use baku` once; the same source runs in both runtimes:

- **Warm `ba run *.blood`** executes in-place against the live `NativeEngine` — zero scene conversion, zero full-scene reload, and resident GPU fluids/cloth/hair stay solved. Each run is transactional: atomic `checkpoint()`, edits staged via `defer_edit_no_flush`, then one incremental `flush_deferred()`; the `EvalCache` + `delta_arena` fast path is preserved and `BaHostApi` ABI v3 exposes 246 slots. Any compile or runtime error restores the checkpoint.
- **Standalone compiled `baku-lib` binaries** use the exact same `use baku` API: `Scene.new()` for an empty scene, `Scene.open_blend(path)` for a stock Blender 5.3 `.blend`, and `Scene.open_native(path)` to open huge production `.blend` files directly in the native engine without import or reconstruction.

```blood
use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let steel = s.object("Steel")?
    let _ = steel.move_by(0.0, 0.0, 0.1)?
    let lamp = s.find_light("Key")?
    let _ = lamp.set_energy(260.0)?.look_at(0.0, 0.0, 0.45)?
    s.save_blend_current("shot.blend")?
}
```

## Direct scene, object, material, light & camera API (zero `bpy`)

- **Scene queries:** `s.scene_info()`, `s.object(name)`, `s.find_object(name)`, `s.objects(pattern)`, `s.selected()`, `s.select(...)`, `s.collection(name)`, `s.collections()`, `s.materials()`, `s.lights()`, `s.cameras()`, `s.current_frame()`, `s.frame_range(start, end)`, `s.fps(n)`, `s.save_blend_current(path)`, `s.clearance(a, b)`.
- **Object inspection & transforms:** `o.name()`, `o.kind()`, `o.bounds()`, `o.pos()`, `o.rotation()`, `o.scale_vec()`, `o.move_by(...)`, `o.rotate_by(...)`, `o.scale_uniform(...)`, `o.place_on(target)`, `o.align_to(...)`, `o.parent_obj()`, `o.unparent()`, `o.children()`, `o.duplicate(name)`, `o.instance(name)`, `o.delete()`, `o.hide()`, `o.show()`, `o.is_hidden()`, `o.material_slots()`, `o.modifiers()`, `o.shape_keys()`, `o.attributes()`.
- **Modeling & shape keys:** `o.join([others])`, `o.set_modifier_param(mod, param, val)`, `o.remove_modifier(mod)`, `o.apply_modifiers()`, `o.set_shape_key(name, val)`, `o.key_shape_key_named(name, frame, val)`.
- **In-place material tweaks (no node-graph rebuild):** `m.name()`, `m.set_base_color(...)`, `m.set_roughness(...)`, `m.set_metallic(...)`, `m.set_emission(...)`, `m.set_ior(...)`, `m.set_subsurface(...)`, and the other Principled parameter setters/getters. `MatGraph` look helpers: `g.make_grime(...)`, `g.make_worn_metal(...)`, `g.make_glass(...)`, `g.make_emissive(...)`, `g.make_weathering(...)`, `g.make_parallax_window(...)`.
- **Direct light handles:** `s.find_light(name)` / `s.add_light(...)` with `at`, `look_at`, `energy`, `color`, `temperature`, `spread`, `shadow`, `key_energy`, `as_obj`.
- **Direct camera handles:** `s.camera(name)` / `s.active_camera()` / `s.add_camera(name, cfg)` with `at`, `look_at`, `lens`, `dof`, `shift`, `activate`, `frame_object`, `as_obj`.
- **Master asset linking & overrides:** `s.link_asset(blend_path, name, make_override)`.

## Film Workbench (Zero Bash Loops, Zero External ffmpeg)

Wire any standalone Blood film program to `baku.workbench(cfg) { s => try build(s) }` (see [`examples/workbench_demo.blood`](examples/workbench_demo.blood)) to get the full Blood-Motion-style CLI out of the box:

```sh
./workbench_demo --verify                                              # Fast CPU lint, camera & overlap QA (0 renders)
./workbench_demo --still hero.png --at 0.5s                            # Single still (--at 48 | f48 | 2.5s | 500ms)
./workbench_demo --beats out_beats/ --layout hero_top                  # Warm-worker beat stills + labeled contact_sheet.png
./workbench_demo --render out.mp4 --preset preview --frames 1..24      # Warm sequence + native ba-edit H.264/ProRes encode
./workbench_demo --render master.mov --preset prores --audio mix.wav   # ProRes 422 HQ MOV + multi-track WAV mix
./workbench_demo --blend scene.blend --at 1.0s                         # Stock Blender 5.3 .blend snapshot
```

Programmatic APIs (also available in `ba run *.blood` via `BaHostApi` ABI v3):
- `s.render_sequence(film, "frames/", baku.SequenceOptions { start_frame: 1, end_frame: 48, format: baku.BA_SEQ_PNG, overwrite: false })?` — warm persistent Cycles worker across every frame (supports PNG/EXR, sparse frames, resume).
- `baku.encode_sequence("frames/", "frame_%04d.png", 1, 48, 1, baku.VideoOptions { fps_num: 24, preset: baku.BA_VIDEO_MASTER, audio: [baku.AudioTrack { path: "mix.wav" }] }, "out.mp4")?` — native `ba-edit` H.264 (`preview`/`master`/`social`) or ProRes 422 HQ (`prores`).
- `s.render_video(film, "out.mp4", baku.RenderVideoOptions { start_frame: 1, end_frame: 48, preset: baku.BA_VIDEO_PREVIEW })?` — warm sequence render + native encode in one call.
- `s.beats(film, "out_beats/", marks, baku.BeatsOptions { layout: baku.BA_SHEET_HERO_TOP, title: "Pass 1" })?` (or `s.beats_auto(...)`) — beat stills + labeled contact sheet in one call.

## First run

From a source checkout or extracted SDK on Linux, use Blood **0.0.20** and the bundled Cycles worker. A source build also needs Rust and Clang. Live solvers need a compute GPU even for CPU rendering.

```sh
blood --version
bb=bindings/blood/scripts/baku-blood
"$bb" verify demo_blood_rig
"$bb" run demo_blood_rig --still rise.png --at f6 --samples 64 --save rise.blend
"$bb" run demo_blood_rig --views four_angles --rulers --target Mount --target Seal --target Sleeve --at f6 --sheet scale.png --size 512x512
"$bb" run demo_blood_rig --sheet timing.png --frames 2,6,8,10 --columns 2 --size 640x360 --samples 32
```

`verify` checks, lints, tests and builds. `proof` also renders into `target/proof/`. Use `--device OPTIX` for NVIDIA, `METAL` on supported Macs, or `CPU`. Override worker discovery with `BA_CYCLES_WORKER`. Use a worker from this revision for raw images. In a checkout, `tools/build-cycles-worker.sh` stages it under `build/ba-cycles-worker/package/`, which the helper discovers. Linux uses `/dev/shm` for render transport when available; other systems use the temporary directory.

Reproduce the complete [pocket camera inspection](examples/inspection.blood) from the checkout (RTX/OptiX). It writes the two shots, a projected swatch, a heatmap and two diff sheets alongside the requested output:

```sh
mkdir -p target/proof
(cd target/proof && ../../bindings/blood/scripts/baku-blood run inspection --views four_angles --rulers --at f8 --sheet ortho-rulers.png)
```

Copy [the small demo](examples/demo_blood_rig.blood) to `examples/my_film.blood` in the package, rename the namespace to `baku.my_film`, then use `"$bb" run my_film …`. Edit the scene inside `run_cli`; it owns the scene. Builds run in the package, films run in the caller's directory. In the package, `blood map --sig 'baku.*'` lists the exact API. See `film.blood`, `model.blood`, `assets.blood`, `fluid.blood`, `shader.blood`, `texture.blood`, `vision.blood`, `objects.blood` and `cli.blood` for defaults.

Try `"$bb" run shader_decal --at f11 --still wet.png --samples 192` from the checkout root for the procedural gauge and jet. `"$bb" run diagnostics --at f7 --still flag-shot.png` also writes a UV bake, a multilayer EXR and AO/clay frames. Both examples default to OptiX.

## Psychoscript retirement (`ba script` deprecated)

`ba script` is deprecated. Use `ba run *.blood` as the scripting and modeling interface for both scratch scenes and multi-GB live `.blend` sessions.

- Before: `ba script edit.psy` with `bpy`/Psychoscript helpers → After: `pub fn run(s: baku.Scene)` in `edit.blood`, run with `ba run edit.blood --session s01`.
- Before: `bpy`/Psychoscript scene mutation → After: typed `use baku` calls (`o.move_by(...)`, `m.set_roughness(...)`, `s.select(...)`, `s.add_camera(...)`, `s.link_asset(...)`).

## Native GPU liquids & blood optics

- **ALWAYS leave `material: .None` on `baku.Fluid` for blood/liquids** — NEVER hand-code flat opaque `Pbr` materials for blood! With `material: .None`, `ArterialBlood` / `ThickBlood` automatically build the full multi-node Cycles blood shader graph: dual-BSDF `RANDOM_WALK` hemoglobin subsurface + mirror-wet clear film, 2-octave micro-ripple normal bump, dark oxblood heterogeneity swirl (`rgb_ramp`), true Beer–Lambert volume absorption (deep claret-black pools with vivid crimson thin rims), and translucent ruby splash droplets.
- Use `s.liquid(baku.Fluid { emitters: [...], colliders: [...], ... })` (or `s.blood_jet(...)` with `.prefill_box(min, max)` / `.prefill_mesh(obj)`) to combine arbitrary conserved APIC/FLIP emitters (`FluidEmitter.box`, `.mesh`, `.sphere`, `.cylinder`, `.jet`, `.mesh_surface`, `.crown_ring`, `.wall_splat`) and sticky colliders (`FluidCollider.mesh(obj, true).with_adhesion(24.0)`) in a single simulation with real impact/crest whitewater splash + `AirShear` 80-tri smooth ellipsoidal droplets.

## Full Baku Subsystem APIs (Zero Workarounds)

- **In-Place Mesh Update (`Obj.update_mesh`):** `obj.update_mesh(xyz, normals, indices)?` updates vertex positions, optional normals (empty = recompute), and optional triangle indices (empty = keep topology/UVs) in-place while preserving `id`, material, parent, transforms, and keyframes. Removing a mesh frees its name for immediate reuse via `s.mesh(...)`.
- **Full BMesh Modeling & Non-Destructive Modifier Stack:**
  `obj.bevel_ex(width, segs, profile, affect_verts)?`, `.subdivide(cuts, smoothness)?`, `.extrude(offset, scale)?`, `.solidify(thickness, offset)?`, `.boolean_op(.Diff, cutter)?`, `.smooth_verts(factor, iters)?`, `.recalc_normals(inside)?`, `.merge_by_distance(dist)?`, `.remesh(voxel_size)?`, `.decimate(ratio)?`, `.shrinkwrap(target, offset)?`, `.array(count, offset)?`, `.mirror_axes(BA_AXIS_X | BA_AXIS_Y)?`.
  Stack modifiers with `obj.add_modifier("Sub", ModifierSpec { kind: .Subsurf, count: 2 })?` (`Subsurf`, `Bevel`, `Solidify`, `Displace`, `Shrinkwrap`, `DataTransfer`, `Armature`, `Mask`, `MeshSequenceCache`), plus `obj.attribute(name, .Edge, ...)`, `obj.vertex_group(name, weights)?`, `obj.creases(vals)?`, `obj.sharp_edges(pairs)?`.
- **Typed Cycles 5.3 `MatGraph` Builders:**
  `let g = s.graph("Mat")?` → `g.principled()`, `g.principled_volume(density, aniso, rgb)`, `g.principled_hair(melanin, rough)`, `g.glass(ior, rough)`, `g.emission(rgb, strength)`, `g.transparent(rgb)`, `g.mix_shader(fac)`, `g.add_shader()`, `g.noise(scale, detail, rough)`, `g.voronoi(scale, "f1")`, `g.wave(...)`, `g.brick(...)`, `g.checker(...)`, `g.white_noise()`, `g.gabor(...)`, `g.color_ramp([RampStop { ... }])`, `g.curve_rgb()`, `g.bump(str, dist)`, `g.displacement(...)`, `g.normal_map(...)`, `g.ao(dist, samples)`, `g.bevel_node(r, samples)`, `g.light_path()`, `g.geometry()`, `g.tex_coord()`, `g.mapping(...)`, `g.attribute(name)`, `g.math(op)`, `g.vector_math(op)`, `g.mix_color(blend, fac)`, `g.map_range(...)`, `g.clamp(...)`, `g.fresnel(ior)`, `g.layer_weight(blend)`, `g.blackbody(k)`, `g.image_tex(path, space)` / `g.image_tex_id(img, space)`.
- **Keyframed Lights, World Fog/Sky, Cameras, Constraints & F-Curves:**
  `let l = s.light(area(200.0, 1.4).at(0.0, 0.0, 3.0))?.key_energy(0, 200.0)?.key_energy(1, 5.0)?.key_color(1, 0.7, 0.9, 1.0)?.key_temperature(1, 5600.0)?.spread(0.8)?.ray_visibility(31)?.interp(.Step)?`
  `s.world_fog(WorldFog { density: 0.02, anisotropy: 0.5, start_m: 1.0, falloff_m: 20.0 })?`, `s.world_sky(WorldSky { ... })?`, `s.world_hdri(path, strength, rot, tint)?`.
  `s.camera_ex(CameraEx { shift_x: 0.05, blades: 7 })?`, `s.camera_key_loc/target/lens/dof(...)`, `s.camera_shutter(0.5)?`, `obj.key_scale(f, sx, sy, sz)?`, `obj.interp(channel, .Bezier)?`, `obj.constraint(.TrackTo, target, 1.0)?` (`TrackTo`, `CopyTransforms`, `ChildOf`).
- **Dynamics, Force Fields & Fire/Smoke VDB:**
  `s.force_field(ForceField { kind: BA_FORCE_WIND, strength: 3.0, direction: [1.0, 0.0, 0.0] })?`, `obj.cloth_vgroup(cfg, "Pin", cols)?`, `obj.cloth_ex(cfg, pins, [ColliderConfig { ... }])?`, `obj.soft_body_vgroup(...)`, `obj.hair_ex(cfg, spheres, col_meshes)?`, `s.smoke_ex(SmokeEx { preset: BA_GAS_FIRE, blackbody_intensity: 2.0, ... }, [GasEmitter { fuel: 1.5, ... }], cols)?`.
- **OCIO Views, Glare/Bloom, EXR/AOVs, GPU Bake & Universal Asset I/O:**
  `s.color_config(ColorConfig { view_transform: "AgX", look: "AgX - Punchy", exposure: 0.25, gamma: 1.0 })?`, `s.glare(GlareConfig { threshold: 0.8, intensity: 0.35 })?`, `s.render_exr(film, frame, ExrOptions { passes: "beauty,normal,depth,albedo", denoise: true }, "out.exr")?`, `low.bake_selected(frame, BakeConfig { high_id: high.id, map_kind: BA_BAKE_NORMAL }, "norm.png")?`, `s.import_asset(path)?` / `s.export_asset(frame, path)?` (`GLB`, `FBX`, `OBJ`, `STL`, `PLY`, `USD`/`USDA`, `BVH`, `BLEND`).

## Physical contracts

- Metres, Z up, XYZ Euler radians. Exceptions: `smooth` and shutter angle in degrees, lens in mm, temperature in K. Curved primitives start smooth with 60° creases.
- Light and material values are scene-linear. Use `srgb` once for display swatches. Local lamp energy is radiant power; sun energy is irradiance. Background RGB is radiance.
- Handles belong to one scene. Apply `?` to checked edits. Frames are absolute integers from zero; keys interpolate and hold endpoints. A shot cuts on its frame, a beat labels one frame.
- `Film` defaults to 960×540, 32 samples, CPU. `s.render(film,path,frame)?`, `s.contact_sheet(film,path,baku.ContactSheet { frames: [2,6,10] })?`, `s.save_blend(path,frame)?`. The blend is a flattened mesh snapshot with basic materials, one camera and first lamp as a point. Keep the program and inputs for rigs, maps, optics and simulation.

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
