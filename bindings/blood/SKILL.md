---
name: baku-blood
description: Author, light, simulate and visually verify 3D films in Blood 0.0.19 with Baku, native GPU fluids, rigged actors and Cycles.
---

# Direct a shot in Blood

**Lock the reference → block the action → add one cause at a time → prove visually.**

1. Pick one reference frame and one measurable event. Mark horizon, subject height, silhouette, light direction and contact point. Decide which frame must sell the event.
2. Lock a camera. Block at real scale. Check feet, sockets and clearances before adding surface detail. Use real assets for people.
3. Add one cause per pass: bevels, material response, key reflection, motion, collision, spray, weather. Keep camera, frame and seed fixed for comparisons.
4. Call `s.lint()?`, render the critical frame, check `baku.is_blank(path)?` and **open the PNG**. Then inspect a labeled sheet before, during and after the event. Only real 3D Cycles frames from the Blood program count. **NEVER use `generate_image` for a proof or contact sheet.**

## First run

From a source checkout or extracted SDK on Linux, use Blood **0.0.19** and the bundled Cycles worker. A source build also needs Rust and Clang. Live solvers need a compute GPU even for CPU rendering.

```sh
blood --version
bb=bindings/blood/scripts/baku-blood
"$bb" verify demo_blood_rig
"$bb" run demo_blood_rig --still rise.png --at f6 --samples 64 --save rise.blend
"$bb" run demo_blood_rig --sheet timing.png --frames 2,6,8,10 --columns 2 --size 640x360 --samples 32
```

`verify` checks, lints, tests and builds. `proof` also renders into `target/proof/`. Use `--device OPTIX` for NVIDIA, `METAL` on supported Macs, or `CPU`. Override worker discovery with `BA_CYCLES_WORKER`. For large frames set `TMPDIR` to a writable directory with space for the scene arena and tiles.

Copy [the small demo](examples/demo_blood_rig.blood) to `examples/my_film.blood` in the package, rename the namespace to `baku.my_film`, then use `"$bb" run my_film …`. Edit the scene inside `run_cli`; it owns the scene. Builds run in the package, films run in the caller's directory. In the package, `blood map --sig 'baku.*'` lists the exact API. See `film.blood`, `model.blood`, `assets.blood`, `fluid.blood`, `shader.blood`, `objects.blood` and `cli.blood` for defaults.

Try `"$bb" run shader_decal --at f11 --still wet.png --samples 192` from the checkout root for the procedural gauge and jet. `"$bb" run diagnostics --at f7 --still flag-shot.png` also writes a UV bake, a multilayer EXR and AO/clay frames. Both examples default to OptiX.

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
