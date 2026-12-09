blender-agent (ba): reference

No builder scripts that build or replay a scene from scratch; put reusable helper functions in an ESM .js module loaded through module_paths (--module_paths DIR; import { spin } from './spin.js' and const { spin } = await import('./spin.js') both resolve through it) and apply them to the open saved scene. A module imports what it uses, as in Blender's Python: import bpy from 'bpy', import { Vector } from 'mathutils'; the program has D, C, bpy and the mathutils names as globals too. JSON files load the same way: import data from './look.json' with { type: 'json' }.
  helpers/spin.js: import bpy from 'bpy'; export function spin(name, deg) { bpy.data.objects.get(name).rotation_euler.z = deg * Math.PI / 180; }
  ba --session s1 script - --module_paths ./helpers <<'EOF'
  import { spin } from './spin.js'; spin('Hero', 90);
Never reopen a source .blend twice: pipe inline and edit the live session or saved .blend.

Model
  One warm Blender 5.3 per named session, started by the first call. Same names, params,
  results and errors on CLI (ba render.frame --frame 12), MCP (render_frame, dots become _)
  and script (await ba.render.frame({frame: 12})).
  The saved .blend is the source of truth: open a look once, append and pose, save, render,
  inspect the images; every later turn edits the live session (or opens the saved .blend),
  saves, renders. Build and edit with bpy-identical JavaScript in script.run; no Python.
  After a ba update: session.save, then ba daemon restart --session <name> (or session.shutdown);
  a stale daemon reports daemon_stale in every result.

Code Mode route (CLI, first-class)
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
if (!out.files?.length) return out;
for (const p of out.files.filter(f => /\.(png|jpe?g)$/i.test(f))) {
  await tools.read({path: "linux:" + p});
}
return out;
```
  `script -` reads the run from stdin; out.files holds the images. The heredoc's EOF must be
  alone on its own line, with no `; cmd` or `&& cmd` after it.
  MCP: `tools.ba.script_run({code: inputs.js})` — inline code is the one taught way; `path`
  only for an existing file or ESM module.

The loop
  open   session.open {path} | session.reset {width, height, fps}
         read C.scene and D.* after session.open: references from before it are stale (RNA_REMOVED)
  read   scene.inspect (counts, collections, cameras with optics and matrix_world when parented,
         lights, world, view_settings, markers/shots, actions and ranges, armatures and
         controls, anchors, libraries; type_filter, name_prefix, limit or include_bounds: true
         narrow to rows without detail: true);
         scene.object_inspect for one object (matrix, bounds, shape keys, properties, drivers,
         F-curves; no detail param);
         camera.project {objects, occlusion: true}: CPU depth buffer — frame/pixel bounds,
         coverage, behind-camera and what occludes, the camera's optics, no render
  append D.libraries.load | edit script.run (one per turn) | save session.save {path}
  look   render.contact_sheet {path}: labelled grid (default: the scene's shots, cameras or
         sampled frames; cells.json says which; tile_width / tile_height, not width / height;
         gutter = gap px)
  still  render.frame {path, preset: scene}, never downscaled
  clip   render.sequence {out_dir, frame_start, frame_end, encode_mp4: "clip.mp4"} — encode_mp4
         is a string path, not a bool
  undo   snapshot.save before a risky edit | snapshot.diff | snapshot.restore

Key signatures
{signatures}

Trusting edits
  A silent no-op fails at write time: RNA_LINKED (linked socket or data), RNA_DRIVEN (driven
  property), RNA_ANIMATED (unkeyed write to an animated property), RNA_RANGE (out-of-range
  clamp), RNA_VALUE (NaN or ±Inf), RNA_READ_ONLY (preferences, readonly), VALIDATION_ERROR (unknown
  override or param key).
  Read on open, or when session.info's file: {size, mtime} changed. After a successful edit do
  not re-read: inspect images.
  A read-only run leaves the scene and the saved .blend untouched: return the data directly,
  never throw to probe (snapshot.save/snapshot.restore when a probe makes temporary objects).

Actions, slots, keys
  ob.animation_data_create();
  ob.animation_data.action = D.actions.new('a');
  const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'location', {index: 2});
  fc.keyframe_points.add(n);
  fc.keyframe_points.foreach_set('co', co);   // 2n floats: frame, value per key
  fc.update();                                // handles recalculated once, at the end
  fcurve_ensure_for_datablock makes the action's slot and binds it (animation_data.action_slot).
  An action that already has slots binds none: set animation_data.action_slot = act.slots[0];
  action_suitable_slots lists candidates. A slot's name is the object it was made on — history,
  not a binding. Blender 5.x layered actions removed act.fcurves: read curves at
  act.layers.get(0).strips.get(0).channelbag(act.slots.get(0)).fcurves.
  New keys are BEZIER, CONSTANT on booleans; set keyframe_points[i].interpolation for anything
  else. Written handle_left/handle_right survive update only as FREE handles.
  Hiding over time: key hide_render (what renders obey) or hide_viewport, not scale.

Append from a library .blend
  D.libraries.load(LIB, {assets_only: true}) // lists assets, .catalogs; no 2nd arg dumps every
                                             // data-block; never {} (nothing to load)
  const got = D.libraries.load(LIB, {collections: ['Hero']});
  C.scene.collection.children.link(got.collections[0]);   // nothing is instantiated for you
  {link: true, override: true} links and returns an editable override already in the scene: the
  rig poses, the library stays the reference; not_in_scene names what stayed in the file only.
  Empty or flag-only selectors throw; {assets_only: true} lists filtered assets.
  D.libraries.catalog(asset, 'cast/ada') sets one ({id, path, simple_name, created});
  D.libraries.catalog(asset) reads it back, null when unmarked.
  Not bpy.ops.wm.append: FINISHED for a missing name, appends nothing, no final names.

Blender 5.3 itself
  sockets: by name, never index. 5.x renamed: Subsurface Weight, Specular IOR Level, Emission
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
  Image input (also flagged in problems).

bpy to JS (same spelling otherwise: coll['name'], coll[0], ob['prop'], bpy.ops.x.y(...))
  bpy.data / bpy.context   D / C
  coll.get(name)           for keys that may clash with collection methods (keys, get, find,
                           new, length), which win; a missing key is null
  identity                 same handle, same JS object: ob === D.objects.get(ob.name);
                           compare .name across reloads
  temp_override(...)       2nd arg {active_object | object, selected_objects}; mode rejected,
                           use bpy.ops.object.mode_set
  no overloading           @ is matmul: m.matmul(n | v), q.matmul(r | v); * is mul, per component
                           or by a number: v.mul(u | s), q.mul(r | s); v.add(u), v.sub(u) take
                           Vectors; v.div(s), v.dot(u), v.cross(u); v * 2 throws, 'at ' + v is
                           the repr
  len(v)                   v.toArray().length (v.length is the magnitude, as bpy)
  mathutils                Vector([1,2,3]), Matrix(ob.matrix_world), Euler([0,0,1]),
                           Quaternion([1,0,0,0]), Color([1,0,0]), and mathutils.Vector:
                           call them without new (a wrapper is a plain function, and the VM
                           rejects new on those)
  ob.matrix_world          Matrix, as pbone.matrix and bone.matrix_local: m[r][c],
                           .translation, .to_euler(), .decompose(), .inverted(); m[r][c] = x
                           and .translation = v write through to ob, as bpy; assign a Matrix
                           or flat 16, no Matrix(...) needed
  f(k=v)                   f({k: v}): {index: 0, frame: 10}
  multiple outputs         JS array: const [hit, loc, norm, idx, ob, mat] = C.scene.ray_cast()
  ob.typo = v              an ID property, refused near a property name for dot access only
                           (ob['typo'] = v sets it, as bpy)
  ob.keys()                custom-property names (Object.keys(ob) is empty)
  del ob['k']              delete ob['k'] or ob.pop('k'), both as in bpy; ob['k'] = null stores
                           None (an empty ID pointer), as bpy
  ob['k'] = 2.0            new property INT; an existing FLOAT stays FLOAT
  ctrl['k'] = v            auto-tags the owner for drivers
  foreach_get/_set         typed arrays (fast path) or plain JS arrays, on vertices, UVs, shape
                           keys, Image.pixels, fcurve.keyframe_points (co = [f0, v0, ...])
  bulk.*                   bulk.mesh_upload, bulk.vertex_groups, bulk.vertex_group_weights
  CLI flags                snake_case as in the schema (--module_paths, --tile_width)

Commands (34)
{commands}

Config
  config.get | config.set {key, value} (or {values: {...}}); persist: true writes the file.
  The keys: {config_keys}

Errors and jobs
  shape {code, message, fix_hint, retryable, params?, details?}; details.fix is the corrected
  call {cmd, params} or the accepted values {param, accepted}: apply it. Retry only if
  retryable. Scripts: three lines max — file:line:col, message, hint.
  exit statuses: {exit_codes}
  Every command but job.* takes background: true at the top level (CLI/MCP) and returns a
  job_id; inside script.run it is refused (VALIDATION_ERROR). job.wait blocks — never sleep or
  poll. A job holds its session; use another named one. A session uses the GPU when
  there is one; without it Cycles runs on the CPU and EEVEE/Workbench are refused (session.info
  says why). Renders wait for a slot. Stop what you started: session.shutdown {} (no name
  param).
