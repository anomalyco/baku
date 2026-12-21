---
name: baku
description: Use ba for 3D scenes, .blend files, animation, mesh sculpting and booleans, PBR textures, baking, rendering, physics and fluids, video/audio editing, and render farms.
---

# Baku

Use the `ba` CLI or MCP (`ba_describe`, `ba_exec` and dedicated tools).
Run JavaScript with `ba script`. Native studio runs locally; Blender APIs
can move the session to `ba-daemon`.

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

- Reuse `--session NAME`. Open a `.blend` once, edit the live scene and
  save before shutdown. `ba daemon list` shows daemon processes.
- Set `--root DIR` for script filesystem access. Stop on errors. By default
  a throw rolls back scene edits and tracked writes. Check `post.error`
  separately: committed edits and completed outputs persist.

Code Mode, in an open session:

```js
// @input: js <<'END'
return await ba.scene.inspect({});
// END
const run = await tools.shell({
  command: "ba --session NAME script - --root . <<'JS'\n" + inputs.js + "\nJS",
});
if (run.exitCode !== 0) throw new Error(run.output);
return JSON.parse(run.output);
```

See [JavaScript](references/js.md), [animation](references/animation.md)
and [scenes](references/scene.md).
