---
name: blender-agent
description: Drive Blender 5.3 through blender-agent (ba) — open a .blend once, edit the live session with bpy-identical JavaScript, save, render, inspect the images. Use for any still, product shot, turntable, animation, asset append or library work that goes through ba.
---

# blender-agent

No builder scripts that build or replay a scene from scratch; put reusable helper functions in an ESM `.js` module loaded through `module_paths` (`--module_paths DIR`) and apply them to the open saved scene.

```
helpers/spin.js: import bpy from 'bpy'; export function spin(name, deg) { bpy.data.objects.get(name).rotation_euler.z = deg * Math.PI / 180; }
ba --session s1 script - --module_paths ./helpers <<'EOF'
import { spin } from './spin.js'; spin('Hero', 90);
EOF
```

A module imports what it uses, as in Blender's Python: `import bpy from 'bpy'`, `import { Vector } from 'mathutils'`. The program has `D`, `C`, `bpy` and the mathutils names as globals too.

The heredoc's `EOF` must be alone on its own line, with no `; cmd` or `&& cmd` after it.

Both `import { spin } from './spin.js'` and `const { spin } = await import('./spin.js')` resolve through `module_paths`.

Never reopen a source `.blend` twice: pipe inline via `ba --session <name> script - <<'EOF'` and edit the live session or saved `.blend`.

`ba guide` is the reference; `ba describe <command>` and `ba search <words>` look commands up.
The saved .blend is the source of truth: open a look once, append and pose, `session.save`,
render, inspect the images; every later turn edits the live session (or reopens the saved
.blend), saves, renders again.

After a `ba` update: `session.save`, then `ba daemon restart --session <name>` (or
`session.shutdown`); a stale daemon reports `daemon_stale` in every result.

## Every turn: Code Mode, CLI route

```js
// @input: js <<'END'
await ba.session.open({path: '/path/to/shot.blend'});
const ob = D.objects.get('Hero');
ob.location = [1, 0, 0];
await ba.session.save({path: '/path/to/shot.blend'});
return await ba.render.contact_sheet({path: '/path/to/sheet.png', frames: [1, 24, 48]});
END
const run = await tools.shell({
  workdir: "linux:/path/to",
  command: "ba --session s1 script - <<'EOF'\n" + inputs.js + "\nEOF",
});
if (run.exitCode !== 0) throw new Error(run.output);
const out = JSON.parse(run.output);
for (const p of out.previews ?? []) {
  await tools.read({path: "linux:" + p});
}
return out;
```

`script -` reads the run from stdin; `out.previews` holds the renders, model-sized — read them
and judge the picture, never to confirm an edit landed. Trim a result to `{result, problems}`, never
`result` alone: `problems` carries what the run or save put at risk.
MCP: `tools.ba.script_run({code: inputs.js})` — inline code is the one taught way; `path` only
for an existing file or ESM module.

## Order of work

  1 open    session.open {path}; session.reset {width, height, fps} for an empty scene —
            read C.scene and D.* after session.open: references from before it are stale
            (RNA_REMOVED)
  2 read    scene.inspect (counts, collections, cameras with optics and matrix_world when
            parented, lights, world, view_settings, markers/shots, actions and ranges, armatures
            and controls, anchors, libraries; type_filter, name_prefix, limit or include_bounds:
            true narrow to rows without detail: true);
            scene.object_inspect for one object (matrix, bounds, shape keys, properties, drivers,
            F-curves; no detail param);
            camera.project {objects, occlusion: true}: CPU depth buffer — frame/pixel bounds,
            coverage, behind-camera and what occludes, the camera's optics, no render
  3 append  D.libraries.load (below) — never bpy.ops.wm.append
  4 edit    one script.run per turn, D and C for bpy.data and bpy.context
  5 save    session.save {path}
  6 look    render.contact_sheet {path}: labelled grid (without frames/count/shots, the scene's
            shots, cameras or sampled frames; cells.json says which; tile_width/tile_height,
            not width/height; gutter = gap px)
  7 still   render.frame {path, preset: scene}, never downscaled
    clip    render.sequence {out_dir, frame_start, frame_end, encode_mp4: "clip.mp4"} —
            encode_mp4 is a string path, not a bool

Read on open, or when session.info's file: {size, mtime} changed. After a successful edit do
not re-read. A read-only run leaves the scene and the saved .blend untouched: return the data
directly, never throw to probe (`snapshot.save`/`snapshot.restore` when a probe makes
temporary objects). Every command but job.* takes background: true at the top level (CLI/MCP) and
returns a job_id; inside script.run it is refused (VALIDATION_ERROR). job.wait blocks — never
sleep or poll. Stop what you started: session.shutdown {} (no name param).

An error carries {code, message, fix_hint, retryable, details?}; details.fix is the corrected
call {cmd, params} or the accepted values {param, accepted}: apply it. A silent no-op fails at
write time: RNA_LINKED, RNA_DRIVEN, RNA_RANGE, RNA_VALUE, RNA_READ_ONLY, VALIDATION_ERROR. An
unkeyed write to an animated property holds until the next frame change, as in bpy; the result's
warnings name it.

## Append or link from a library .blend

```js
const got = D.libraries.load(LIB, {collections: ['Hero']});   // editable copies
C.scene.collection.children.link(got.collections[0]);          // nothing is instantiated
const over = D.libraries.load(LIB, {collections: ['Hero'], link: true, override: true});
// linked plus an editable override already in the scene: the rig poses, the library stays
// the reference; not_in_scene names what stayed in the file only
```

Edits to override data that Blender keeps no override for are dropped on reopen (a `copy()` of
it, a custom property not marked `property_overridable_library_set('["k"]', true)`): make such
data local, or mark the property overridable; `session.save` warns.

Always name what to load (`collections`, `objects`, `materials`, ...). To list, lead with
`D.libraries.load(LIB, {assets_only: true})` (assets, .catalogs); with NO second arg it dumps
every data-block, never `{}`. Options alone list the file and load nothing, and an empty or
flag-only selector throws. `D.libraries.catalog(asset, 'cast/ada')` sets a catalog and returns
`{id, path, simple_name, created}`; `D.libraries.catalog(asset)` reads it back, null when
unmarked. Catalogs live in a file beside the .blend: save first, mark, save again.

## Edit: actions, slots, keys

```js
ob.animation_data_create();
ob.animation_data.action = D.actions.new('a');
const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'location', {index: 2});
fc.keyframe_points.add(n);
fc.keyframe_points.foreach_set('co', co);   // 2n floats: frame, value per key
fc.update();                                // handles recalculated once, at the end
```

`fcurve_ensure_for_datablock` makes the action's slot and binds it (animation_data.action_slot).
An action that already has slots binds none: set animation_data.action_slot = act.slots[0];
action_suitable_slots lists candidates. A slot's name is the object it was made on — history,
not a binding. Blender 5.x layered actions removed act.fcurves: read curves at
act.layers.get(0).strips.get(0).channelbag(act.slots.get(0)).fcurves. New keys are BEZIER,
CONSTANT on booleans; set keyframe_points[i].interpolation for anything else. Written
handle_left/handle_right survive update only as FREE handles.
Hide over time with hide_render (what renders obey) or hide_viewport, never scale.

## Blender 5.3

  sockets by name, never by index. 5.x renamed: Subsurface Weight, Specular IOR Level, Emission
  Color, Emission Strength (default 0). A polymorphic node repeats a name: set
  mix.data_type = 'RGBA', then mix.inputs.get('A') / .get('B') / outputs.get('Result') give the
  enabled socket (A_Color, B_Color, Result_Color); .get('A_Color') is null.
  matrix_world: stale after location, rotation or scale writes until C.view_layer.update().
  EEVEE refraction (glass, water): material.use_raytrace_refraction and
  C.scene.eevee.use_raytracing both on; either off renders the surface black.
  drivers: expression ≤ 255 bytes, simple only (Python auto-exec off); drivers.new makes an
  AVERAGE driver that ignores it until driver.type = 'SCRIPTED'.
  whole-number ID props: JS 0.0 === 0 creates an IDP_INT; initialize a float rig control
  non-integer, or check id_properties_ui.
  Geometry Nodes modifier inputs: mod.properties.inputs[sock.identifier].value (and .type /
  .attribute_name); the 4.x alias mod['Socket_2'] is gone in 5.3.
  compositor Image Coordinates and Image Info return constant defaults unless linked into their
  Image input (also flagged in `problems`).

## bpy to JS essentials

  bpy.data / bpy.context   D / C; bpy.ops in scope
  mathutils                Vector([1,2,3]), Matrix(ob.matrix_world), Euler([0,0,1]),
                           Quaternion([1,0,0,0]), Color([1,0,0]), mathutils.Vector:
                           call them without new (a wrapper is a plain function, and the VM
                           rejects new on those)
  bpy.path                 abspath("//tex.png") (the open file's directory), relpath(p),
                           basename, ensure_ext, clean_name, display_name, is_subdir
  bpy.app                  version_string, ffmpeg, build_options, tempdir, debug_value, ... as
                           bpy (tuples are arrays); handlers, timers, translations, icons,
                           driver_namespace hold Python objects: absent
  coll.get(name)           collection methods win (keys, get, find, new, length)
  identity                 same handle, same JS object (ob === C.active_object); compare
                           .name across reloads
  temp_override(...)       2nd arg {active_object | object, selected_objects}; mode rejected
  ob.matrix_world          Matrix, as pbone.matrix and bone.matrix_local: m[r][c],
                           .translation, .to_euler(), .decompose(), .inverted(); m[r][c] = x
                           and .translation = v write through to ob, as bpy
  f(k=v)                   f({k: v}): {index: 0, frame: 10}
  no overloading           @ is matmul: m.matmul(n | v), q.matmul(r | v); * is mul, per component
                           or by a number: v.mul(u | s), q.mul(r | s); v.add(u), v.sub(u) take
                           Vectors; v * 2 throws; v.length is the magnitude
  foreach_get/_set         typed arrays (fast path) or plain JS arrays, on vertices, UVs, shape
                           keys, Image.pixels, fcurve.keyframe_points
  bulk.*                   mesh_upload, vertex_groups, vertex_group_weights;
                           ba describe bulk.<name>
  ob.keys()                custom-property names (`Object.keys(ob)` is empty)
  ob['k'] = 2.0            new property INT; an existing FLOAT stays FLOAT
  ctrl['k'] = v            auto-tags the owner for drivers
  CLI flags                snake_case as in the schema (--module_paths, --tile_width)

A run is atomic: a failure rolls the scene back. Return counts, names and paths, not whole
results. One session holds one warm Blender: name it (`ba --session s1`), and a job holds its
session, so use another named one meanwhile.
