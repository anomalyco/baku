---
name: baku
description: Baku is a native, agent-first 3D, texture, simulation, rendering and media engine. Use ba for .blend scenes, animation, mesh sculpting and booleans, PBR textures, baking, physics and fluids, video/audio editing and render farms.
---

# Baku

Baku pairs native CLI and GPU tools with a Blender-like JavaScript API.
Use the `ba` CLI or MCP (`ba_describe`, `ba_exec` and dedicated tools).
Baku works with `.blend` files. Run JavaScript with `ba script`; operations
outside native studio can move the session to `ba-daemon`.

## Discovery

```sh
ba --help                            # Overview and global flags
ba guide [topic]                     # Full reference or one section
ba help [topic|cmd]                  # Same as guide; both accept commands
ba commands                          # Command index
ba search <words>                    # Find commands
ba describe <cmd> [--full]           # Signature, examples and schemas
ba --session NAME schema.describe <RNA>  # Live properties and sockets
```

Topics include `Model`, `"The loop"`, `"bpy to JS"`, `edit`, `physics`,
`farm`, `extensions` and `CLI`. Use `ba <command> --help` for CLI flags.
Model solids with `ba.shape`: `ba guide shape`.

## Capabilities

| Area | Commands after `ba` |
| --- | --- |
| Scenes and animation | `script`, `session.open`, `scene.inspect`, `session.save` |
| Assets | `asset.import`, `asset.export`, `export.glb` |
| Mesh | `mesh.boolean`, `mesh.remesh`, `mesh.decimate`, `mesh.sculpt_strokes` |
| PBR textures | `texture extract`, `texture delight`, `texture project` |
| Baking | `bake`, `bake.maps`, `bake.physics` |
| Rendering | `camera.fit`, `render.frame`, `render.contact_sheet`, `render.sequence` |
| Spatial checks | `spatial.clearance`, `spatial.section` |
| Diagnostics | `lint`, `image stats`, `image diff` |
| Video and audio | `edit` |
| Physics | `fluid`, `rigid`, `cloth`, `softbody` |
| Render farm | `farm`, `worker` |
| Extensions | `ext` |
| Coordination | `tasks`, `job.wait`, `status` |
| Installation | `update`, `changelog` |

## Execution

- Reuse `--session NAME`. Save before shutdown. `ba daemon list` shows daemon processes.
- Set `--root DIR` for script filesystem access. Stop on errors. By default
  a throw rolls back scene edits and tracked writes. Check `post.error`
  separately: committed edits and completed outputs persist.

Code Mode, in an open session:

```js
// @input: js <<'END'
return await ba.scene.inspect({});
END
const run = await tools.shell({
  command: "ba --session NAME script - --root . <<'JS'\n" + inputs.js + "\nJS",
});
if (run.exitCode !== 0) throw new Error(run.output);
return JSON.parse(run.output);
```

## Fast round loop

1. Check existing tools first: `ba ext list --query "<task>"`, `ba fluid presets`,
   `ba rigid presets`, `ba bake.physics --kind CLOTH` or `--kind SOFT_BODY`.
2. Open once and edit live in one script per round. Don't rebuild. Use
   `snapshot.save` / `snapshot.restore` for experiments. Save last, or use
   `post:{save:"//take.blend",preview:{}}` for a new copy and sibling PNG.
3. For dense meshes, use `await bulk.mesh_upload({object, positions, face_vertices, face_sizes, uvs, material_indices})`.
   Use `Float32Array` for XYZ and per-corner UVs, `Uint32Array` for indices and sizes.
4. Before Cycles, aim for <1 s checks: `camera.project`, `ba lint`, and
   one `spatial.clearance` with `pairs`, `frame_start` and `frame_end`.
   Preview with `render.contact_sheet` and `preset:"workbench"` first.
   Pass `views:[{location,target}]` for grids instead of PIL or shell scripts.
5. For long Cycles runs with a GPU, pass `device:'GPU'` or set
   `C.scene.cycles.device='GPU'`. Submit `ba render.sequence --background --device GPU --out_dir frames`
   and use `ba job.wait --job_id ID` in the same session. Never poll files or
   processes. After success, use `ba edit conform` for PNGs and audio to MP4, not ffmpeg.
6. Check `warnings` and `problems`. On failure, read `error.details.fix` and
   `fix_hint`. Retry only if `retryable:true`.

## Psychoscript and Blender 5.3 traps

| Case | Rule |
| --- | --- |
| Language | JavaScript only, no Python. `D = bpy.data`, `C = bpy.context`. |
| Operators | Pass one options object, e.g. `bpy.ops.mesh.primitive_uv_sphere_add({radius:1})`, not `k=v`. |
| mathutils | No operator overloading. Use `.add()`, `.sub()`, `.mul()`, `.matmul()`. |
| Collection names | Use `coll.get(name)` for names that clash with JS methods. |
| `ShaderNodeMix` | Set `data_type='RGBA'` before `inputs.get('A')`, `inputs.get('B')`, `outputs.get('Result')`. |
| `ShaderNodeMath` / `ShaderNodeVectorMath` | Use `inputs[0]` and `inputs[1]` for repeated names. |
| Principled BSDF | `Subsurface Weight`, `Specular IOR Level`, `Emission Color`, `Emission Strength`. |
| Actions | No `act.fcurves`. `act.fcurve_ensure_for_datablock(ob,'location',{index:2})` auto-binds a new slot. For existing slots, set `ob.animation_data.action_slot`. |
| Transforms | After writes, call `C.view_layer.update()` before reading `matrix_world`. |
| Keyed scene, render or shutter settings | Call `C.scene.frame_set(N)` before `render.frame`. |
| ID properties | Initial `0` creates an INT. Start floats with a non-integer such as `0.5`. |
| EEVEE refraction | Enable both `material.use_raytrace_refraction` and `C.scene.eevee.use_raytracing`. |

See [JavaScript](references/js.md), [animation](references/animation.md)
and [scenes](references/scene.md).
