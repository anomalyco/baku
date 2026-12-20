Baku (ba): reference

Model
  Two or more independent shots/fixes: seed once and dispatch ready work concurrently.
  CLI: printf '%s' '[{"title":"Pose","to":"rig"},{"title":"Floor","to":"look"}]' | ba tasks add-batch --as lead
  Run ba tasks ready. Launch workers explicitly or issue concurrent calls yourself. Share
  BAKU_RUNTIME_DIR; isolate each --session NAME, scratch and output. Serialize shared writes.
  Before Cycles, check motion in one spatial.clearance {pairs:[{a:"Hand",b:"Coat"}],
  frame_start:1,frame_end:36}. Check worst_frame and failing_frames (intersections).
  Preview render.contact_sheet {path:"check.png",frames:[1,18,36],preset:"workbench"}.
  One warm Blender 5.3 per session. Every command has the
  same params, results and errors as CLI `ba render.frame --frame 12`, MCP tool render_frame
  (dots become _).
  Open a .blend once. Edit the live scene with
  Blood 0.0.20 programs via `ba run scene.blood` or `program.run`, save,
  render, look at the images. Never reopen a source .blend twice.
  A round is one program.run (or `ba run scene.blood`) against the warm session's NativeEngine.
  Pass code or path (a .blood file defining `pub fn run(s: baku.Scene)`) with optional render/views.
  Edits execute atomically in place with rollback on failure; rendered previews attach automatically.
  Read ba describe program.run --full for all options.
  session.open preserves embedded .blend Text datablocks losslessly without executing them.
  After an update: save, shut down, then open the saved file with the new build.

Sessions
  Names are shared within a runtime root. Use a unique name like film7-shot04.
  Editing needs no GPU slot. Idle scenes park or exit (default 10 minutes).
  Save first: temporary checkpoints expire. Close only your own sessions.

The loop
  1. Reuse first: ba extension list --query "<task>", asset libraries, Blender Cloth
     (bake.physics {kind:"CLOTH"}) and ba fluid presets. Never hand-build complex anatomy,
     footwear, tailored garments or fluids with hand-written vertex math.
  2. Open once: session.open {path} or session.reset {width,height,fps}. Old references go stale.
     Run ba edit init at the project root (project.json), with shots/<id>/ and assets/ below it. Open by ID (ba session.open --path s09b); use read_only: true for parallel inspection or old-take A/B renders.
     ba edit verify checks scenes, rigs and .bfluid frames. For fluid shots just render (scene/Cycles or EEVEE): missing frames rebuild from the pinned recipe.
     Wireframe/workbench are blocking checks only: no auto-bake unless auto_bake:true. BAKU_NO_AUTO_BAKE=1 pauses solves.
     If stale_scene appears, reopen by ID; never guess from filenames or dates. canonical_lock:true in project.json rejects stale opens and renders.
     Read once: scene.inspect (type_filter, name_prefix, limit, include_bounds) or
     scene.object_inspect {name}. Before Cycles, aim for a <1 s check on key objects:
     camera.project {objects,exact:true,occlusion:true} for coverage, cropping and occluders;
     spatial.clearance {a:"Foot",b:"Floor"} for exact world-space closest points and gap_mm
     (INTERSECTING, CONTACT through 0.5 mm, NEAR_GAP through 5 mm, DISJOINT beyond);
     spatial.section {object:"Pipe",axis:"z",value:1} for loops, holes, area and perimeter.
     Use plane:{origin:[0,0,0],normal:[1,0,1]} instead of axis/value for a tilted cut.
     For these and scene.lint, use ba_describe and ba_exec {command,params} in MCP.
     scene.overlaps {objects,exact:true} for intersections; render.frame with preset:"wireframe"
     or "workbench". Fix defects first. camera.fit computes framing. For a reference, use
     camera.fit {points} then camera.fit {reference:target,render}; check the image, not just rms_px.
     Aim: cam.rotation_euler = Vector(point).sub(cam.location).to_track_quat('-Z', 'Y').to_euler()
     Optional: ba lint --frames 1:48 --step 2.
     Add --near-gap-mm 5 (near_gap_mm:5) to warn on floating props, including stationary pairs.
     Advisory JSON only; no render depends on it. Verify artistic contacts and mirrored islands.
     Before editing, add --save-baseline before.json; afterwards use --baseline before.json with
     the same frames to isolate new/deeper contacts and new/worse UV findings. --include-static
     includes kitbashing and parent attachments. --crops DIR highlights visible ambiguous cases.
     --allowlist pairs accept * and ? in either order (give a reason). Measured clipping up to
     0.5 mm warns as seam; flush faces appear in seams (info). Collapse/stretch skip solid materials and uniform direct-UV swatches.
     See ba lint --help. Only explicit --fail-on error|warning makes findings exit 6.
  3. Keep Blood programs as source. Use snapshot.save before risky edits, snapshot.diff
     and snapshot.restore {name} or {steps:-1}. Keep hero assets separate from per-shot .blends
     (session.save {path}) so retakes only need changed shots or frame ranges.
  4. Inspect multiple custom 3D viewpoints without creating cameras or modifying the scene:
     Run ba render.contact_sheet {path,cols:2,preset:"workbench",views:[{label:"Hero",location,target,lens:50},{label:"Top",location:[0,0,6],target}]} (or Blood s.views).
     Each view can set frame (default current); label_position:"above". Omit views to tile existing shots or cameras.
     One angle: render.frame {path,view:{location:[0,-5,2],target:[0,0,0]}} (Blood: s.render).
     World XYZ, 50 mm lens, up:[0,0,1] (+Y at the poles), clip_start:0.1, clip_end:1000 by default.
     For disk grids use {path,images:["target.png","round3.png"]} instead of PIL; inspect cells.json.
  5. Submit render.sequence {out_dir,frame_start,frame_end,background:true}, then job.wait {job_id}.
     After success use ba edit conform for PNG shots, holds and WAV trim/fade/pad. Save changes,
     then session.shutdown to free GPU memory.

Trusting edits
  A silent no-op fails at write time: RNA_LINKED (linked socket or data), RNA_DRIVEN, RNA_RANGE
  (clamped), RNA_VALUE (NaN, ±Inf), RNA_READ_ONLY, VALIDATION_ERROR (unknown param or override
  key). An unkeyed write to an animated property holds until the next frame change, as in bpy;
  the result's warnings name each one (keyframe_insert() keeps the value).
  Read on open, or when session.info's file {size, mtime} changed; after a successful edit look
  at images, don't re-read. A read-only run leaves the scene and the .blend untouched: return
  the data, never throw to probe.

Actions, slots, keys
  Blood keys channels directly: o.key_loc(frame,x,y,z)?, o.key_rot(frame,rx,ry,rz)?,
  o.key_scale(frame,sx,sy,sz)?, o.key_shape_key_named(name,frame,value)?, o.interp(channel,mode)?
  with .Linear, .Bezier (default) or .Step; lights use key_energy/key_color/key_temperature/interp
  and cameras use s.camera_key_loc/target/lens/dof, s.camera_shutter and s.camera_interp.
  Frames are absolute integers from zero; keys interpolate and hold at both ends.
  At the raw blend layer, fcurve_ensure_for_datablock makes the action's slot and binds it.
  An action that already has slots binds none: set animation_data.action_slot or choose from
  action_suitable_slots; a slot's name is history, not a binding. 5.x actions store F-curves in
  act.layers, strips and channelbags rather than act.fcurves.
  New keys are BEZIER (CONSTANT on booleans); written handles survive update only as FREE.
  Hide over time with hide_render or hide_viewport keys, not scale.
  Keys on render settings reach a render only after s.frame(N) (or frame_set): render.frame
  alone and render.sequence use the value of the last evaluation.

Append from a library .blend
  Across shots, save each shot then link a master object or collection:
  let linked = s.link_asset("//../../assets/hero.blend", "Hero", true)?
  make_override:true creates editable overrides immediately; loading the open .blend into itself
  is refused. Animate the rig and its shape-key controls per shot. Edit the master once; reopen
  shots to pick up changes.
  Use s.import_blend(path)? for an independent appended copy. Library loading lists assets and
  .catalogs; an empty or flag-only selector is refused, and not_in_scene names what stayed in the
  file only. Catalog assets in the master (cast/ada) and reopen shots to pick up the change.

Blender 5.3 itself
  prefer named sockets; 5.x names: Subsurface Weight, Specular IOR Level, Emission
  Color, Emission Strength (default 0). A polymorphic node repeats names: set
  mix.data_type = 'RGBA', then mix.inputs.get('A') / .get('B') / outputs.get('Result').
  ShaderNodeMix: use A/B/Result by name; ShaderNodeMath and ShaderNodeVectorMath repeat Value/Vector, so use inputs[0] / inputs[1].
  matrix_world is stale after location, rotation or scale writes until C.view_layer.update().
  EEVEE glass and water render black unless material.use_raytrace_refraction and
  C.scene.eevee.use_raytracing are both on.
  EEVEE bakes a keyed Value node or keyed unlinked input into the shader: a value that removes a
  node (Math Multiply/Divide by 0, Mix Shader factor 0 or 1, Switch) recompiles the shader.
  Drive per-frame values through an Attribute node (attribute_type 'VIEW_LAYER') reading a
  keyed FLOAT scene custom property (an INT one rounds the curve): create it non-integer, then
  key it: C.scene['pulse'] = 0.5; C.scene['pulse'] = 1; C.scene.keyframe_insert('["pulse"]').
  Compositor (5.3): render.frame / render.sequence {bloom:true} for one call. For a persistent graph:
    create a CompositorNodeTree node group, assign it as the scene's compositing_node_group and
    enable use_compositing; add an Image output socket (NodeSocketColor), then a Glare node with
    Type Bloom, Render Layers output to Glare and Glare to Group Output.
    Link Image Coordinates / Image Info's Image input or it returns constants. Check with scene.validate.
  drivers: expression <= 255 bytes, simple only; drivers.new is AVERAGE until
  driver.type = 'SCRIPTED'.
  ID props: a 0.0 equal to 0 makes an IDP_INT; start a float control non-integer.
  Geometry Nodes inputs: mod.properties.inputs[sock.identifier].value; mod['Socket_2'] is gone.

Blood API
  Entry: use baku; pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } { ... }
  let is mutable, dot paths address handles, ? propagates baku.BaError and edits are atomic with rollback.
  Units are metres, Z up, XYZ Euler radians, scene-linear RGB (baku.srgb converts swatches).
  Scene: s.scene_info(), s.object(name), s.find_object(name), s.objects(pattern), s.scene_objects(),
    s.materials(), s.find_material(name), s.find_image(name), s.lights(), s.cameras(), s.camera(name),
    s.collections(), s.collection(name); s.object_remove(o), s.purge_orphans(), s.lint().
  Objects & meshes: s.box(name,x,y,z), s.plane(name,x,y), s.sphere(name,r,u,v),
    s.cylinder(name,r,h,segs), s.cone(name,r,h,segs), s.tube(name,outer,inner,h,segs),
    s.rounded_box(name,x,y,z,radius,segs), s.mesh(name,xyz,indices), s.lathe(name,rz,segs,closed),
    s.sweep(name,xy,xyz). Transforms: o.at(x,y,z), o.rot(rx,ry,rz), o.scale(sx,sy,sz),
    o.move_by(dx,dy,dz), o.rotate_by(rx,ry,rz), o.on(target), o.place_on(target), o.align_to(...).
    Modeling/LOD: o.bevel(width,segs), o.subdivide(cuts,smoothness), o.solidify(thickness,offset),
    o.subsurf(levels), o.mirror(axis,about), o.array(count,offset), o.boolean("difference"|"union"|"intersect",other),
    o.boolean_op(op,other), o.join([other]), o.apply_modifiers(), o.merge_by_distance(d),
    o.recalc_normals(false), o.smooth(35.0), o.flat(), o.smooth_verts(factor,iters),
    o.remesh(voxel_size), o.decimate(ratio), o.poly_count(), o.mesh_counts(), o.bounds().
  UVs & attributes: o.uv_layers(), o.uv_add("UVMap"), o.uv_remove(name), o.uv_set_active(name),
    o.uv_set_active_render(name), o.uv_named(name,uv_per_corner), o.uv_unwrap(name,"box"|"smart"|"angle",margin),
    o.uv_smart_project(66.0, 0.02), o.uv_lightmap_pack(0.02); o.attr_names(),
    o.attr_add("COLOR_1", .Corner, .FloatColor), o.attr_remove(name),
    o.attr_set_colors("COLOR_1", .Corner, rgba), o.attr_read_colors("COLOR_1"),
    o.attribute(name, domain, width, values).
  Materials & images: let m = s.material("Steel", baku.pbr(r,g,b,metallic,roughness))?;
    m.set_base_color(r,g,b), m.set_metallic(v), m.set_roughness(v), m.set_emission(r,g,b,strength),
    m.set_ior(v), m.set_subsurface(v), m.albedo_map(path), m.normal_map(path,strength),
    m.roughness_map(path), m.metallic_map(path), m.emission_map(path), m.uv_scale(u,v), m.update(spec).
    o.material_slots(), o.set_material_slot(idx, mat), o.clear_material_slot(idx), o.clear_materials().
    Images: s.image_load(path, colorspace), s.image_from_rgba8(...), s.image_from_rgba32f(...),
    s.image_udim("Tiles",[baku.Tile { number: 1001, image: a }], baku.ColorSpace {})?,
    s.find_image(name), s.image_save(img, path), s.image_pack(img), img.save_png(path).
    Graph: let g = s.graph("Mat")?; g.bsdf().vec("base_color", rgb)?.float("roughness", 0.4)?;
    g.output("surface", node, "BSDF")?; g.make_grime(...)?; g.make_worn_metal(...)?.
  Baking: baku.BakeOptions with baku.BakeType (.Combined, .Diffuse, .Glossy, .Transmission, .Ao, .Shadow, .Emit, .Environment, .Normal, .Roughness, .Uv, .Position),
    baku.BakePassFilter (.Direct, .Indirect, .Color, .Diffuse, .Glossy, .Transmission, .Emit),
    baku.BakeNormalSpace (.Tangent, .Object, .World), baku.BakeMarginType (.Extend, .AdjacentFaces),
    baku.BakeFormat (.Auto, .Exr32, .Png16, .Png8). o.bake(opts), s.bake_object(target, opts),
    s.bake_selected_to_active(target, [high], opts); options carry kind, pass_filter, uv_layer, width,
    height, samples, device, margin, margin_type, normal_space, format, path, frame, image_name,
    material_slots and selected-to-active cage settings.
  Assets: let prop = s.import_asset(path)?; prop.part("Body")?; prop.at/rot/scale;
    s.import_blend(path)?, s.import_glb(path)?, s.humanoid(path)?, s.link_asset(path,name,override)?;
    s.export_asset(frame, path)? and s.export_asset_ex(path, baku.ExportOptions { animations: true,
    animation_mode: .Actions, vertex_colors: .Material, all_vertex_colors: true, draco: false,
    selected_only: false })?; AnimationMode: .Actions, .NlaTracks, .ActiveActions, .Scene;
    vertex color layers COLOR_0, COLOR_1, COLOR_2.
  Snow & fluid: s.snow(baku.Snow { materials: [baku.snow_powder()], solids: [...], last_frame: 48 })?,
    s.couple_snow_liquid(true)?, s.snow_liquid_coupling(baku.SnowLiquidCoupling { ... })?,
    s.snow_materialize(idx, frame, "SnowMesh")?,
    s.snow_bake_maps(idx, frame, baku.SnowBakeOptions { output_dir: "maps", format: .Exr32,
      width: 1024, height: 1024, normal_space: .Tangent, target: "", margin_px: 4 })? (height, normal,
      delta, stain, soak); s.jet(fluid)?, s.blood_jet(fluid)?, s.liquid(fluid)?, s.blood_rain(rain)?,
    s.rain(rain)?, s.vdb_smoke(baku.VdbSmoke {})?, s.smoke_ex(...)?.
  Animation: o.key_loc(frame,x,y,z)?, o.key_rot(...)?, o.key_scale(...)?, o.interp(channel, .Bezier|.Linear|.Step)?,
    o.key_shape_key_named(name, frame, value)?, light.key_energy/key_color/key_temperature/interp,
    s.camera_key_loc/target/lens/dof/interp, s.shot(baku.Shot { frame, name, camera })?,
    s.beat(baku.Beat { frame, name })?; save with s.save_blend_current(path)?,
    s.save_blend(path, frame)?, s.save_blend_ex(path, baku.SaveBlendOptions { relative_remap: true, autopack: true })?.
  Errors: a script error is three lines: file:line:col, message, hint. Prefer ba describe <command> --full.

Errors, jobs, config
  An error is {code, message, fix_hint, retryable, params?, details?}; details.fix is the
  corrected call or the accepted values: apply it. Retry only if retryable. A script error is
  three lines: file:line:col, message, hint.
  render base differs after load: the GPU worker reloaded a different scene. No pixels were accepted.
    Inspect error.details.first_difference (kind, name, section, block) and run scene.validate.
    Compare the named datablock before/after reopening a copy in a fresh session. Keep the original
    open; if unexpected, report the .blend, build and differing field. Retrying unchanged is not a fix.
  background: true on any command but job.* returns a job_id;
  job.wait {job_id} blocks until done. Check success before assembly; never poll files/processes.
  A job holds its session: work in another named one.
  High queue_wait_ms: a busy session or GPU, not a slow scene. Switch --session; don't overlap GPU jobs.
  Check degraded_warnings for the affected frame or stepped chunk and fix_hint. For EEVEE
  "Shadow buffer full", raise C.scene.eevee.shadow_pool_size (e.g. '1024') if VRAM permits or reduce shadow casters.
  render.frame and render.sequence accept strict_warnings:true: fail on degradation and keep written files.
  Unix socket bind denied? Use BAKU_RUNTIME_DIR=/tmp/baku in a writable sandbox that permits sockets.
  No GPU/Metal device? BAKU_GPU=0 allows CPU Cycles, not EEVEE or Workbench.
  Without a GPU Cycles runs on the CPU and EEVEE/Workbench are refused (session.info says why);
  renders queue for a GPU slot, first come first served, with no deadline (session.ping and
  job.status show gpu_queue). Only cancelling ends a wait or a command: job.cancel, the client
  disconnecting, or session.shutdown; a program.run cancelled that way is rolled back, and
  details.saved lists the files it saved, which keep its edits. ba and MCP wait as long as
  the daemon works on a command (
  after the command), default config default_timeout_ms (config.set it for the session); time
  rendering frames, sheets and sequences or waiting for a GPU is not counted.
  config.set takes each key as a param ({log_level: 'debug'}): this session only; persist: true
  writes the config file, which every running daemon reads.
  ba gpu status shows shared render and fluid admission. Use ba gpu run -- PROGRAM ARGS...
  for external GPU work only; never wrap a Baku render or solve. Use session.shutdown when done.

extensions
  Default extensions ship in the binary. ba ext list and ba.extensions.list().items report
  origin, enabled and shadows_default. Use ba.extensions.use("baku.blood-motion") for
  its API. An explicitly bound project (BAKU_EXTENSIONS=DIR or ba mcp --extensions DIR)
  wins by ID with its own grants. Never bind from script root.
  ba ext disable ID or ba ext disable --all-defaults; reverse with enable. Add --project DIR
  for project scope. Settings: extensions.disabled and extensions.defaults_enabled in
  the user baku/extensions.json or project .baku/extensions/policy.json.
  For one invocation: --no-default-extensions or --disable-extension ID (repeatable);
  BAKU_NO_DEFAULT_EXTENSIONS=1 or BAKU_DISABLE_EXTENSIONS=id1,id2. Native v2 Blood extensions run via `ba ext native-list` and `ba ext call`.
  no_default_extensions:true and disable_extension:["id"]. Any exclusion wins (EXT_DISABLED).
  Search installed extensions first; use matching operations instead of loose scripts.
  Query: ba_describe {topic:"extensions", query:"<terms> [tag:x] [cap:x] [id:x]"}.
  Returns top 3 ready-to-use cards (<=512B/card, <=2 KiB reply) with inline usage,
  ext:<32hex> selector, import, entrypoint, minimal example and effects.
  Invoke native v2 extensions via `ba ext call` or `ext.v2.call`.
    The v2 bridge receives params with module and input and returns the extension result;
    the Code Mode entry is ba.extensions.use(params).
  Optional deep help (selected hit only): ba_describe {command: hit.module, full: true}.
  CLI: ba extension install <dir|archive>, list --query <q> --limit 3, verify, remove <id>.

edit
  Use ba edit instead of ffmpeg for PNG cuts, holds and WAV trim/fade/mux. In a new project:
  ba edit conform --project reel --args '{"clips":[{"images":"frames/*.png","hold_frames":12},{"still":"card.png","duration":24}],"audio":{"path":"track.wav","trim_start":0,"trim_end":18.12,"fade_out_ms":25,"pad_to_video":true}}'
  Project-relative paths, matching raster (default 1920x1080, 24/1), mono or stereo audio, trims in seconds.
  images: directory/glob sorted by last number then name, or ordered paths (repeats OK).
  range:[1,121] requires 1..120 once each; frames_per_image:2 plays twos; hold_frames adds
  repeats of the last image. Top-level hold_until_audio_end extends picture to cover the WAV.
  conform builds and verifies; repeat with --rev N for changed inputs. See ba edit help conform.
  ba edit build --project reel reuses pinned inputs and unchanged GOPs; then verify and sheet.
  For PNG, EXR, WebP or JPEG, take.add source {"kind":"raster","path":"card.jpg"} holds
  one pinned image; use "shot_####.exr","first":1 for numbered frames. For a live layer apply
  {"op":"overlay.set","id":"url","at":[1410,1560],"path":"cards/url.png","fade_in":6,"z":10}
  or {"op":"overlay.remove","id":"url"}. Same formats and numbering. Swap the file and build
  again. x,y are top-left canvas pixels; scale and opacity default to 1. See ba edit help mix.
  Movies need Linux x64 or a matching BAKU_EDIT_LIB_DIR. For verified render reuse, set the same
  absolute BAKU_FRAME_STORE before daemon and editor start. Keep frames.json for kind:"sequence".
  For a project cut, use take.add with source {kind:"png",images:["a.png","b.png"]} and
  available:[0,2] (one slot per image). Other takes are rendered
  sequences, .blend scenes or title/end cards (source kind "card"); clips cut, slip, roll and
  beat-cut; 48 kHz stereo stems mix with gain, fades and ducking; grade and mastering.
  build publishes verified masters (faststart MP4, H.264 or HEVC with 48 kHz AAC); verify
  rechecks the movie, audio and beats; sheet makes a 16-frame review sheet.
  ba edit init --project reel --rate 24/1 --size 1920x1080, then ba edit apply --project reel
  --rev N --id KEY --ops '[...]' (atomic, replayed by id), then ba edit build --project reel.
  ba edit help <op> prints one operation's example. MCP: ba mcp --edit DIR adds the edit tool.
  Its build action accepts args.conform with the same cut object.
  Open take: ba edit export --project reel --out out [--format take] [--rev N]
  A new directory with take.json (baku.take/1), exact [num,den], sampled joins/retimes,
  resolved events, associated linear RGBA HALF EXRs and stereo 48 kHz PCM24 WAVs starting at
  sample zero (fades, automation, pan, ducking; before mastering). sources.json maps clips to
  selected shot takes with handles. Render scene handles to the shared store first.
  Blood Motion default extension: use the exported directory as root and call
    ba.extensions.use("baku.blood-motion").toBloodMotionEdit(".", {out:"edit.json"})
  For 3D passes use a fresh root, set Cycles and call the extension API:
    let bm = ba.extensions.use("baku.blood-motion")
    bm.importCamera(JSON.parse(fs.read("solve.json"))); // solved bm.camera/1, key each absolute frame
    bm.renderTake({range:[1,3],rate:[30000,1001],passes:["beauty","shadow_mult","indirect_add"]});
  For radial camera-move supply {map:cameraMapReceipt} as importCamera's second argument, then
  warp the padded pinhole EXRs with that camera-map. renderPass("normal",{frame:1,path}) encodes
  linear XY about 0.5; "stmap" exports UV+coverage in FLOAT32; "aov.Name" uses an existing AOV.
  Metal refract: renderNormalLayer({frame:1,path:"n.png"}) for the normal painter layer.
  Use the FLOAT EXR as refract mode "stmap" src. EXR picture layers need --engine linear.
  OPEN_EXR receipts: inclusive file dataWindow/displayWindow, Blender border [xmin,ymin,xmax,ymax]
  from bottom left and gate render_window [x,y,w,h] from top left. For crops feed ROLE.windows.json
  to motion project warp-exr. Live: prepareLive(["beauty","shadow_mult"]) before session.save
  configures full-gate HALF and named compositor groups. Linear import-take needs plate or --plate.
  Native film mix (ba edit help mix). Use ba edit alone, including inspection. No Python, ffprobe, external mixer or manual project-file edits.
  NEVER rm -rf an existing ba edit project between retakes. Keep project.json, history and caches.
  render.sequence or render.frame into shots/SHOT/frames/TAKE/ seals a take (changes become TAKE~2). ba edit get lists picks and disk takes; ba edit sync imports complete ones (--pick-latest to switch).
  Apply {"op":"take.pick","shot":"s","take":"alt"} even before sync. Use path instead of take to probe media; {"op":"media.set","shot":"s","path":"cuts/new"} keeps v1, v2, … and picks the new version.
  Check cleaned stems without pictures: ba edit export --project reel --out check --audio-only [--stem ID | --stems ID,ID]
  Only audio.json and aligned stereo 48 kHz PCM24 WAVs are written (post-FX and ducking, pre-master). Unselected keys still drive ducking.
  Use audio[].path from the receipt: ba edit get --project check --args '{"wav":"stem-0.wav"}'
  For source format and 48 kHz levels: ba edit get --project reel --args '{"audio":"voice.mp3"}' (alias: wav)
  Meter post-FX pre-master stems: ba edit verify --project reel --stems or get --args '{"mix":true,"meter":true}' (optional "stem_ids":["bed"]); peak_sample & rms_dbfs match aligned PCM24, active_rms_dbfs spans the cue.
  get --args '{"audio":"film.mp4","step_ms":250}' (also wav or "mix":true pre-AAC master); or "windows":[[0,48000]] half-open, unit samples (48 kHz), seconds or frames (file needs "rate":[30,1]); ≤4096 slices, peak_sample local, timeline_peak_sample absolute.
  Audio inspection also reports clipped_samples (|x| ≥ .999), clipped_runs per channel, dc_offset (largest absolute channel mean, signed), noise_floor_p10_dbfs and estimated_snr_db (P90−P10 of 50 ms RMS, ignore a tail under 25 ms after a full frame; silence/undefined = null). Use "analyze":false for levels only.
  bands_dbfs edges: 40/160/300/3000/8000 Hz. hum_peaks: strongest 30–1000 Hz DC-removed Blackman-Harris Welch peaks (Hz, main-lobe RMS dBFS, prominence ≥8 dB over local median). warnings are advisory: speech and music can also produce peaks; compare before cutting.
  Optional ordered fx on stem.set (after source mapping, before trim/duck/pan; duck keys stay dry) or mastering.set (after sum, before mastering). ba edit export --out prints stem fx only. Max 16 inserts per chain, one denoise.
  Example stem field: "fx":[{"kind":"highpass","hz":80,"order":4},{"kind":"notch","hz":60,"q":24,"harmonics":3},{"kind":"denoise","strength":0.6}]
  kind highpass/lowpass: hz 1..23999, order 2 (default) or 4 Butterworth; optional q for order 2 only. bandpass/notch: hz, q 0.1..100; notch harmonics 1..6 including fundamental, all below 24 kHz. peaking/low_shelf/high_shelf: hz, q, gain_db ±24.
  gate/compressor/deesser: threshold_db -120..0, ratio 1..100, attack_ms and release_ms 0.01..10000. Linked stereo. Gate also needs floor_db -120..0, hold_ms 0..10000, hysteresis_db 0..36. Compressor options: detector rms (default) or peak, knee_db 0..48 and makeup_db ±24 (both default 0). Deesser needs max_reduction_db 0..60, defaults hz 6500, q 2.
  soft_clip: drive_db ±24 and ceiling_db -60..0 (both default 0). denoise: mode spectral, strength 0..1 (0.8), floor_db -80..0 (-24). Adaptive noise tracking waits for diffuse audio before learning a noise floor; use a notch for steady hum.
  For all pinned cues and mastering settings: ba edit get --project reel --args '{"mix":true}'
  Read ba edit get --project reel (current revision, shots, source handles); apply only changes at that revision with a fresh --id, then build and verify. Don't reconform a multistem timeline.
  Example: existing 2-second picture at revision 1; put mono/stereo WAVs in reel/ (music ≥2 s).
  ba edit apply --project reel --rev 1 --id mix1 --ops '[
    {"op":"stem.set","stem":{"id":"vo","role":"dialogue","source":"voice.wav","at":24000}},
    {"op":"stem.set","stem":{"id":"bed","role":"music","source":"music.wav","at":0,"source_in":0,"samples":96000,"gain_db":-3,"fade_in_ms":10,"fade_out_ms":12,"fade_curve":"linear","duck":{"key":"vo","duck_db":-18,"attack_ms":10,"hold_ms":80,"release_ms":250,"headroom_db":12},"silence":[[48000,54000]],"duck_ranges":[{"at":[72000,84000],"duck_db":-9}]}},
    {"op":"stem.set","stem":{"id":"hit","role":"sfx","source":"hit.wav","at":60000,"gain_db":-6}},
    {"op":"mastering.set","mastering":{"loudness_lufs":-16,"true_peak_dbtp":-1.5}}
  ]'
  ba edit build --project reel --rev 2
  ba edit verify --project reel --rev 2
  stem.set replaces one whole cue by id. Use distinct ids to cut the same source repeatedly.
  source = project-relative WAV (PCM16/24/32 or float32), MP3, M4A/AAC, FLAC or Ogg Vorbis; or media = registered audio id. Mono/stereo 8–192 kHz auto-converts to 48 kHz stereo, cached by source SHA-256.
  role: dialogue (default), music, sfx, ambience. All audio positions are integer 48 kHz sample frames (48/ms).
  at = signed timeline start (0); source_in = source start (0); samples = length (0/omitted: rest of source). Picture fixes end.
  gain_db = trim (-120..36, default 0) times gain_ratio [1,1] (linear 0..64); pan -1 left to 1 right (0).
  fade_in_ms/fade_out_ms: whole ms (0), or fade_in/fade_out in samples (0); sum ≤ samples. fade_curve: linear (default) or exponential.
  Optional automation.gain / automation.pan: sorted [{ "at":0,"value":1 }] in cue-local samples, linear interpolation; gain multiplies (0..64), pan overrides (-1..1).
  Optional doppler: apex (local sample 0), speed (0 m/s), closest (1 m), sound_speed (343 m/s); absolute speed below sound_speed.
  duck (off unless object on bed): key = dialogue stem id (omit for all unducked dialogue); pre-gain peak above threshold_db (-30 dBFS, -120..0).
  duck_db: negative trim [-60,0), default -6. attack_ms 20 / release_ms 500 exponential time constants, hold_ms 80 after trigger (0 for legacy key without duck_db); whole ms 0..10000.
  headroom_db (off; 0..60) deepens attenuation for that key-over-bed peak margin (100 ms decay, key after static trim).
  Legacy positive depth_db 6 and attack/release 960/24000 samples: use one spelling per control.
  silence and duck_ranges default []; sorted disjoint absolute timeline [start,end) pairs per list. Hard mute wins, else deepest duck_db (-120 to <0) wins. For total silence mute every stem.
  mastering.set replaces settings. loudness_lufs (off, -60..0) targets BS.1770-4 / EBU R128 integrated loudness (needs ≥400 ms measurable audio).
  true_peak_dbtp (-60..0, default -1) is a ceiling, not a target. Either field enables stereo 4× look-ahead limiting. Legacy: gain_ratio [1,1], ceiling_mdbtp -1000 (milli-dBTP), static attenuation.
  build and verify: movies[] reports decoded integrated_lufs (±0.2 LU when targeted), true_peak_dbtp, lag_samples (null if ambiguous), master_gain_db (static gain, before dynamic limiting), duck_events (trigger runs + explicit dips). Unattainable targets fail publication.
  Picture-only retake example at revision 2 (existing shot end uses source frames [0,24)):
  ba edit apply --project reel --rev 2 --id end2 --ops '[{"op":"take.add","shot":"end","take":"v2","media":{"available":[0,24],"source":{"kind":"solid","rgb":[70,100,130]}}},{"op":"take.pick","shot":"end","take":"v2"}]'
  ba edit build --project reel --rev 3
  ba edit verify --project reel --rev 3
  Use clip.set for a replacement placement, stem.set for a cue. Unchanged GOPs and audio are reused byte-for-byte (copied_gops, aac_encoded:false, remixed_blocks:0).

farm
  ba worker pools other machines for render.sequence frames and missing contact-sheet tiles.
  On the render machine: ba worker join (prints its public id, then a hidden ticket prompt).
  At home: ba --session NAME worker host <worker-id>; paste the printed ticket into that
  prompt. The grant shares the session's whole scene. ba status shows the lanes (idle: ready);
  renders then use them with no extra parameters. ba worker revoke <id> removes access.
  render.sequence --worker linux pins all frames to one hostname, label or unique ID prefix (8+ hex); home/local pins here. No fallback.
  Workers prefer GPU. A CPU pin in farm-policy.json overrides AUTO; yielded means local work has priority.
  ba update restarts idle brokers; active workers finish their lease first.
  render.sequence --farm-calibration default compares mixed profiles on the first frame:
  mean channel difference <= 2 and p99.99 <= 32 (8-bit). strict uses max <= 32 instead;
  off skips comparison for trusted fleets. See ba status → farm.jobs[].calibration.
  External Baku Fluid and OpenVDB sequences travel with the scene (see physics).
  Set BAKU_FARM_ASSET_ROOT to the project directory before starting ba to share // libraries and their assets.
  Rent workers (local CLI only): read docs/cloud-farm.md. Choose a dedicated capped account
  with auto-recharge off, a tested sandbox host and the same signed Baku release. Enable
  {"relay":true} in the home's farm-policy.json before broker startup (isolated tests: loopback).
  ba farm provider list
  ba farm provider add studio --builtin runpod --api-key-env BAKU_STUDIO_API_KEY --image REGISTRY/IMAGE@sha256:DIGEST --funding-project studio --funding-cap-usd 20 --sandbox-ready
  Other builtins: shadeform (l40s), huggingface (l40s; add --namespace OWNER).
  Custom: replace --builtin runpod with --file PROVIDER.json --origin https://gateway.example.com
  Use a fresh BAKU_*_API_KEY env var; never pass its value. ba farm provider show studio
  ba farm up --provider studio --preset rtx5090 --count 2 --keep-warm 30s --dry-run
  ba render.sequence --provider studio --preset rtx5090 --count 2 --keep-warm 30s --max-usd 6 --out_dir frames --frame_end 24 --chunk_size 2
  Keep-warm reuses machines and cache. Each render needs the flags again; no background or --worker.
  ba farm status --provider studio; ba farm reconcile --provider studio; ba farm down --provider studio
  Check instances is empty. ba farm --help lists limits and preset installation. Costs are reservations,
  not vendor invoices. Provider operators can read the assigned scene. Use dedicated sessions.

physics
  Garments, capes, mesh necklaces and curtains: ba bake.physics --kind CLOTH automatically uses GPU keys when supported; ba.cloth.solve({objects,frames,preset}) forces GPU.
  Soft bodies: ba bake.physics --kind SOFT_BODY uses AUTO (GPU when supported, otherwise BLENDER), GPU or BLENDER; ba.softbody.solve({objects,frames,preset}) or ba softbody presets lists flesh|muscle|cushion_foam|silicone_rubber|jelly|firm_rubber.
  Start with ba fluid presets instead of a custom harness.
  Fluid: bake.physics {kind:"FLUID", solver:"GPU", gpu_fluid:{...}} runs Baku's pure-Rust +
  standalone WGSL 3D MAC liquid + 2D thin-film/shallow-water + sparse gas/fire solver; omit solver for Mantaflow.
  CLI, no Blender: ba fluid solve|bench|presets. Blood programs use `bindings/blood/fluid.blood`.
  CLI: pass just the inner rain object to --rain. Choose a new or empty directory:
    ba fluid solve --scene rain --frames 8 --rain '{"show_streaks":false,"puddle":{"preset":"asphalt_puddle","radius":[1.5,1]},"surface_drops":{"preset":"glass_rain"}}' --out-dir /tmp/rain-cache
  Use `bindings/blood/fluid.blood` or `bake.physics` for scene fluid caches.
  ba fluid presets lists rain_presets, receiver_presets.puddles and receiver_presets.surface_drops.
  Use either or both receivers. show_streaks:false hides airborne streaks but keeps impacts and beads.
  Puddle: center:[x,y], radius:[rx,ry], road_z at the road surface. loop_frames:24 repeats only
  the puddle waves. Use puddle instead of shallow_water; seek the layer as "shallow_water".
  Glass: use surface_drops instead of thin_film; seek "surface_drops". From the bottom-left origin,
  the pane spans +X and +Z by default; wind:[0,3] blows into the front (-Y). count includes sliding.
  For a 10 cm close-up, place a small patch over the shot and set subdivisions:48. Use glass_contact:true
  only for solid refractive glass. Name caustic_light and caustic_receiver to focus light on a backing.
  Opt in with surface_drops.weather:{surface_velocity:[0,12,0],wind_z:0,condensation:1500,
    humidity:0.85,glass_c:14,refog_time_s:2,dry_time_s:5,substrate:"glass"}. Set mist:0.4 on
  surface_drops for visible haze. For a +Y car use tangent_u:[-1,0,0], tangent_v:[0,-0.6,0.8].
  Paint, metal or porous substrates shade wet paths directly. See the rain_weather example in ba-fluid-gpu.
  See ba describe fluid.solve for curved panes.
  Rain frames are absolute from 1. drops (--particles) sets the airborne budget; rate_mm_hr sets
  intensity. Use camera for clipping and canopies for shelter (XY bounds, Z height in metres).
  Streaks span the shutter exposure; avoid a second motion blur pass.
  Rigid: ba rigid solve / rigid.solve bakes RIGIDBODY (or RIGID_BODY) with to_keyframes true and solver AUTO|BULLET|GPU; ba rigid presets / rigid.presets lists rigid_preset preview|balanced|quality.
  V5 preset = editable raw physics + meshing + Cycles optics. Choose water, blood (alias
  arterial_blood), thick_blood, slime, goo (alias ooze), honey, oil, milk, mercury or custom.
  Blood: s.blood_jet(baku.Fluid { look: baku.liquid(.ArterialBlood), min: [-1.0,-1.0,0.0],
    max: [2.0,1.0,1.8], grid: [192,128,128], velocity: [2.7,0.0,3.0], radius: 0.073, last: 13 })?
  CLI: ba fluid solve --scene blood_spray --preset blood --frames 48 --out-dir take \
    --recipe '{"viscosity":0.012,"surface_tension":0.045,"optics":{"roughness":0.031,"micro_ripple_scale":0.0065}}'
  Only specified fields change. Raw: omit scenario and preset or use preset:"custom".
  Physics: rest_density, viscosity, shear_thinning_index, yield_stress, surface_tension,
  flip_ratio, adhesion and whitewater. optics: absorption:[r,g,b] (m⁻¹), ior, roughness,
  specular, subsurface, micro_ripple_scale (m), micro_ripple_strength, foam_strength.
  Bounded shear thinning: set viscosity_zero > viscosity_inf > 0 (Pa·s), relaxation_s > 0
  and shear_thinning_index n. μ=μ∞+(μ₀−μ∞)(1+(λγ̇)²)^((n−1)/2); yield_stress is separate.
  Set relaxation_s:0 for the original viscosity power law (n:1 for constant viscosity).
  clear_fraction:1 keeps a single surface. Below 1, mix random-walk pigment with clear_tint
  and optional clear_ior. Set subsurface_radius:[r,g,b], subsurface_scale_m, subsurface_anisotropy,
  coat_ior, coat_tint, coat_ripple_scale (m), coat_ripple_strength. For flow-following colour
  use heterogeneity_strength, heterogeneity_scale_m, color_deep and color_thin (linear RGB).
  CLI: --preset blood --recipe '{"viscosity":0.012,"optics":{"ior":1.38}}'.
  V5: each liquid emitter may bind phase:"milk" or phase:{preset:"blood",viscosity:0.04,
    color:[0.65,0.01,0.015],absorption:[1,62,48],roughness:0.08,mixing_rate:0.6}.
  Up to three additional recipes plus the carrier. Without a phase preset inherit the carrier.
  mixing_rate in s⁻¹ (0 keeps sharp ribbons). Mixing uses one shared velocity field.
  Either foam:false or whitewater:false disables all secondary particles. Use foam:{edge_affinity:2,edge_shear_threshold:0.4,
    trapped_air_rate:18,crest_threshold:0.3,vorticity_threshold:30,dissolve_rate_s:0.8,
    clumping:0.55,bubble_radius_mm:0.6,tint:[1,0.94,0.88]} tunes cellular froth.
  Keep .scalars files with the liquid cache; auto materials read mix_color and foam_density.
  A hose: one continuous Jet with lip_inlet:true and keyframes:[{frame:1,origin,direction,radius,
    speed,spread:0.01,turbulence:0.06,turbulence_scale:0.1}]. Channels interpolate key to key and
    the plug of each frame is sheared along them, so a nozzle that sweeps draws a curve. turbulence
    (rms lateral share of the speed, 0.04-0.08) is frozen into the column and works lumps and
    ligaments out of it downstream; spread is the half-angle of its cone (rad). A straight jet has no
    crest, so add whitewater:{air_shear:{rate:120,weber:40,eject:0.12}}: the air strips drops off any
    free surface that moves fast through it, and air_drag sorts them by radius. Up to 256 emitters.
  Narrow-Band FLIP keeps a 3–4-cell collar at ≥1M slots (default 4M, up to 10M for
  large shots); set narrow_band:true|false or surface_particles_per_cell:12. Check
  liquid.narrow_band, liquid.reserved_bytes and surface_scale (2 by default; 1 on tight budgets).
  2D pool: layers:["shallow_water"], shallow_water:{resolution:[512,512],origin_xy:[-.256,-.256],
    size_xy:[.512,.512],surface_z:.003,base_depth_m:.003,capillary:{yield_pa:3,
    pool:{center:[0,0],radii:[.12,.09]},grout:{spacing:[.12,.09],width_m:.007,depth_m:.002},
    drops:[{frame:6,center:[0,0],radius_m:.004,impulse_m_s:-.06,volume_ml:.05}]}}.
  Use capillary.driver for a keyed upright Box blade, or bed for signed row-major heights (m).
  Waves on thin_film (local UV metres) or shallow_water (XY metres) support grids up to 1024².
  Start with a high-level scenario (scenario: "wall_splat_rivulets" | "lake_splash" |
  "swamp_plunge" | "blood_spray" | "fireball" | "smoke_plume" | "rain") or 1 clean connected emitter strictly OUTSIDE
  all solid colliders — NEVER stack overlapping spheres or spawn inside a wall (fails closed with fix_hint).
  Blood: s.jet(baku.Fluid { look: baku.liquid(.Water), origin: [0.0,0.0,1.0], velocity: [2.0,0.0,0.0], radius: 0.06, last: 23, min: [-1.0,-1.0,0.0], max: [2.0,1.0,2.0], grid: [160,144,128] })?; CLI: ba fluid solve --scene wall_splat_rivulets --frames 24 --out-dir splat.
  For a flood, author the set BEFORE solving: a visible object is not a collider. Include the
  floor, side returns, lintel, both leaves and a moving cart. Use metres and voxel_mm <= 25:
  tighten domain bounds or increase resolution. meshing:{surface_scale:2} refines the surface.
  Example collider (use the same keys on the visible leaf, matching world-space dimensions):
    {id:"L",sticky:true,shape:{Box:{center:[-.5,0,1],half_extents:[.5,.08,1]}},
     keyframes:[{frame:12,translation:[0,0,0]},{frame:35,translation:[-1.1,0,0]}]}
  Set sticky:true on each surface that should catch wet blood or water trails, including
  the inner shaft walls and the back wall. receivers:"auto" is the liquid default: all six
  box faces, domain planes, outward mesh triangles and analytic curved surfaces. The
  wetting layer follows the solid's motion. It needs no thin_film solver. A sticky mesh is
  static and carries one film on its own welded surface: pass the evaluated render mesh,
  and key people that move as analytic compounds (up to 256 colliders). Use receivers:[]
  to disable it, or an explicit list like [{collider:"L",face:"+y",resolution:[80,160]}]
  to replace auto selection. Pose keys use source frames, metres from rest and
  optional unit rotation:[x,y,z,w] about pivot; preroll and stride preserve the source clock.
  Set dry_witness:{min:[-2,-3,0],max:[2,0,3],through:12} for a downstream -Y box:
  any primary or droplet substep hit or sampled bulk vertex there fails the bake.
  Coarse grids require explicit allow_coarse:true (--allow-coarse) for a diagnostic preview.
  Inspect every opening frame (include the closed hold), impact and recession. Use
  scene.overlaps {objects:[...],against:[...],frame:12,exact:true} vs the visible solids;
  check a downstream dry witness too. Then render the range with render.sequence.
  Multi-frame layered or sequence_dir solves create a
  keyed collection (output_object, default FluidGPU); save the .blend for self-contained playback.
  .bfluid = Baku Fluid, a generic binary fluid cache for water, beer, espresso, honey, blood, etc.
  For lightweight render.sequence playback, save the scene and set a proxy mesh object's
  baku_fluid_sequence_dir to "//take" and baku_fluid_layer to liquid, spray, wetting, thin_film or shallow_water.
  Optional on each proxy: baku_fluid_frames = JSON.stringify([1,4,7,8,9]) maps scene frames 1..5 to
  positive solver frames before stride. Set it on all layers and cover the rendered range, even while hidden.
  Keep sequence.json and .scalars companions. Use Blender Volume sequences for smoke/fire (.vdb).
  Farm workers receive only referenced samples under the saved scene's folder.
  take.gpu_fluid.layers lists the sampled tracks. liquid: .bfluid mesh + velocity;
  spray: .bfluid live droplets instanced by Geometry Nodes. Cycles Beer–Lambert transmission
  and volume absorption bind by default; override materials:{liquid:"Glass",spray:"Drops"}
  or auto_material:false. wetting: receiver-local runoff;
  thin_film: closed rivulets with thickness (m) and wet_mask; shallow_water: waves with height (m)
  and foam crest mask. Both .ba_mseq grids rebuild smooth meshes. Gas: vdb_dir for .vdb volumes.
  CLI: ba fluid solve --scene lake_splash --out-dir /abs/lake. In Blood replay the cache with s.sequence("/abs/lake", .None)?;
  import or seek cached frames with the fluid bake CLI (ba describe fluid.solve --full).
  See bake.physics (full) for layers, preroll, stride, materials and playback. No hand-written mesh arrays needed.
  Baking and game-asset export: ba bake --object Hero --path lm.exr --type DIFFUSE --uv-map Lightmap;
  snow maps via ba bake.snow; asset.export --export_animation_mode ACTIONS (ba asset.export --path model.glb --export_animations true --export_animation_mode ACTIONS).

CLI
  Mesh: ba mesh.remesh --object Hero --voxel_size_mm 1; ba mesh.boolean --a A --b B --op difference; ba mesh.decimate --object Hero --ratio 0.5 (ba mesh <verb> ... routes too); ba describe mesh.remesh|mesh.boolean|mesh.decimate.
  Texture: ba texture extract photo.png --box 20,30,400,410 --tileable --delight --pbr-out mat (or ba texture delight photo.png --pbr-out mat).
  Texture projection: ba texture project model.glb --material Skin --views cameras.json --delight --pbr-out face. In Blood use prop.texture_project("Lightmap", [...], 1024, 12)?; MCP: ba_describe {command:"texture.project"}.
  Bake: ba bake --object Hero --path lm.exr --type DIFFUSE --pass-filter DIRECT,INDIRECT --uv-map Lightmap --resolution 2048 --samples 192 --margin 6 --device GPU; ba describe bake.cycles --full lists BakeOptions and all 12 types.
  Map bake: ba bake.maps --low HeroLow --high HeroHigh --directory maps --maps '["normal","ao"]' bakes scene mesh objects on the GPU to directory/{map}.{ext} and returns paths plus metrics; ba describe bake.maps lists maps and settings.
  Snow maps: ba bake.snow bakes porous-snow maps for a snow index and frame; ba describe bake.snow --full lists fields.
  Assets: ba asset.import --path model.glb; ba asset.export --path model.glb --export_animations true --export_animation_mode ACTIONS.
  Local QA: ba image stats frame.png --box 0,0,399,299 --luma-above 200 --mask 'r>80,g<25,b<40' (inclusive pixels).
  Compare two files with ba image diff A B or find freezes with ba image diff --sequence 'frame_*.exr' (clipped sRGB8).
  ba update --check verifies signed checksums and compares versions without installing.
  ba update installs the latest on BAKU_CHANNEL or the installed channel (otherwise stable).
  After updating, run ba changelog --since <prev> for release notes, or use ba update --notes.
  Use --channel stable|dev to switch, --force to reinstall. --prefix DIR and --install-dir DIR
  override BAKU_PREFIX (version tree) and BAKU_INSTALL (command links). See ba update --help.

```bash
ba --session s1 run scene.blood --render /path/to/r1.png
ba --session s1 program.run --path scene.blood --render /path/to/r1.png
```
  `ba run <file.blood>` (or `ba program.run`) compiles and executes Blood 0.0.20 in-place on the warm session; out.previews holds rendered previews.
  Run `ba guide blood` for the Blood SDK reference (`use baku;`, `Scene`, `Obj`, `MatGraph`, `Fluid`, `Snow`, `Film`, `beats`, `render_video`, and bundled `~/.local/share/baku/current/bindings/blood/*.blood` files).
  Flags are snake_case as in the schema (--module_paths, --tile_width). After a ba update:
  session.save, then ba daemon restart --session <name>, and session.open the file again.
  Task coordination (config tasks, on by default); every
  write says --as ROLE. ba task add "<title>" --as ROLE --origin-file FILE [--to ROLE] [--needs
  tN...] files the user's words verbatim, never changed; ba task set tN, ba task note tN "<text>"
  (wakes only the assignee); ba put NAME PATH --as ROLE [--from NAME...] versions an output,
  STALE once an input has a newer version; ba wait --as ROLE [--job SESSION:JOB_ID] is the only
  way to wait for another agent, never poll or sleep; ba status: open tasks, artifacts, jobs, GPU
  queue. ba task --help prints every flag.
  Scoped CLI workflow: give each worker one session and a named collection (--deliver Hero.blend)
  or model (--deliver Hero.glb). Share BAKU_RUNTIME_DIR. Dispatch workers explicitly. task claim
  returns handoff.lease for heartbeat and submit. Creator inspects the submitted snapshot and
  uses task review or reopen with its receipt. ba --session shot task assemble t1 t2 appends
  accepted assets; --link keeps blend libraries linked. Check framing and contacts after assembly.
  For reproducible files use ba --session NAME put with --from and --recipe SPEC to restore
  to a new path. Include engine, device and options in SPEC and every input file in --from.
  On hit:false build the file in that session, then repeat with --record KEY from that reply.
  Keep its scene and inputs fixed during production. The named session must already be running.
  Exit statuses: {exit_codes}
  ba mcp --no-output-schema drops result schemas from tools/list; keep them for
  code mode. Key signatures:
{signatures}
  Commands (34):
{commands}
  Config keys: {config_keys}

shape
  Blood modeling, LODs, UVs, vertex colors & attributes (Z up, metres, XYZ Euler radians).
  Entry: use baku; pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } { ... }
  ba --session demo run model.blood --render still.png --size 960x960 --spp 32 --device GPU
  ba --session demo run model.blood --save scene.blend --out model.glb
  let body = s.box("Body", 0.8, 0.5, 0.4)?.at(0.0, 0.0, 0.2)?.bevel(0.02, 3)?.smooth(35.0)?
  let low = body.decimate(0.35)?.remesh(0.01)?.merge_by_distance(0.0002)?.recalc_normals(false)?
  body.join([low])?.apply_modifiers()?; body.poly_count()?; body.mesh_counts()?; body.bounds()?
  Primitives: s.box, s.plane, s.sphere, s.cylinder, s.cone, s.tube, s.rounded_box, s.mesh,
  s.lathe, s.sweep; transforms o.at, o.rot, o.scale, o.move_by, o.rotate_by, o.on, o.place_on,
  o.align_to. CSG o.boolean("difference"|"union"|"intersect", cutter), o.boolean_op, o.bevel,
  o.subdivide, o.solidify, o.subsurf, o.mirror, o.array, o.smooth, o.flat, o.remesh, o.decimate.
  UVs: o.uv_layers(), o.uv_add("Lightmap"), o.uv_remove(name), o.uv_set_active("Lightmap"),
  o.uv_set_active_render("Lightmap"), o.uv_named(name, uv), o.uv_unwrap(name, "box"|"smart"|"angle", margin),
  o.uv_smart_project(66.0, 0.02), o.uv_lightmap_pack(0.02).
  Colors & attributes: o.attr_names(), o.attr_add("COLOR_1", .Corner, .FloatColor), o.attr_remove(name),
  o.attr_set_colors("COLOR_1", .Corner, rgba), o.attr_read_colors("COLOR_1"), o.attribute(name, domain, width, values).
  Inventory: s.scene_objects(), s.object_remove(obj), s.purge_orphans(), s.object(name), s.objects(pattern).
  Bake quick reference: o.uv_unwrap("Lightmap", "angle", 0.02)?.uv_lightmap_pack(0.02)? then o.bake(baku.BakeOptions { kind: .Diffuse, uv_layer: "Lightmap", width: 2048, height: 2048, samples: 192, device: "GPU", image_name: "HeroDiffuse", margin: 6, format: .Auto })?; s.bake_selected_to_active(low, [high], opts)?.
  Materials, baking, assets & snow: ba guide materials | shaders | bake | assets | snow | fluid | rig | scene | qa.

MCP primer
  Baku: one live scene/session. Run independent shots concurrently in separate pooled sessions. Open once; never reset or reopen to inspect.
  Start: scene_inspect {} (type_filter, name_prefix, limit); scene_object_inspect for one.
  MCP: typed JSON, underscored names. Code Mode: await tools.baku.<tool>(args).
  Results: structuredContent, text, images. isError: code then JSON; Code Mode throws the text.
  ba_describe {"command":"render.frame","full":true} for schemas/examples, {"errors":true} for codes.
  RNA: schema_search, schema_describe.
  program_run: Blood 0.0.20 (`pub fn run(s: baku.Scene)`), pass code or path with optional render/views/size/spp/device.
  One round = one program_run against the warm session's NativeEngine, with atomic rollback on failure and automatic preview attachment.
  Before Cycles, check geometry/motion with preset:"workbench" or render_contact_sheet; render_sequence for animation.
  Cuts/audio/MP4: ba edit; GPU pool: ba worker (topics edit, farm).
  Pose: camera_fit points. Refine a close view before edits: camera_fit {reference:target, render:lastPng, apply:true}; verify the render, not just rms_px.
  Errors: {code,fix_hint,retryable,details}. Check details.rolled_back; apply details.fix. Retry only if retryable.
  A job holds its session; work in another. No GPU? Cycles CPU. Save before session_shutdown. Close only yours.
  Data maps: add raw:true to bypass the view transform. PNG bit_depth:8 (default) or 16; EXR 16 (half) or 32 (default).
  Native v2 extensions: ba ext native-list / ext.v2.call.
