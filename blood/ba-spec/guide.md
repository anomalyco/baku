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
  Blood 0.0.30 programs via `ba run scene.blood` or `program.run`, save,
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
  Save first: temporary checkpoints expire. Close only your own sessions with session.shutdown (there is no close subcommand).

The loop
  1. Reuse first: ba guide --list and ba ext native-list, asset libraries, Blender Cloth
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
     See ba lint --help. Only explicit --fail-on error|warning fails the command on findings.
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
  For Blood language and stdlib syntax, load the blood skill or run blood guide.
  Syntax: std.f32.sin/cos/tan/sqrt/abs/atan2/clamp/min/max/pow/floor/ceil/round, std.f32.PI/HALF_PI/TAU (not std.math);
  convert with .to_f32()/.to_i32()/.to_u32()/.to_u64() (no as); dbg(x) prints stderr and returns x;
  let is mutable (no let mut), no trailing ;.
  ba run <dir> compiles sibling .blood files into one shared module scope (call sibling functions directly, no use sibling;).
  ? propagates baku.BaError and edits are atomic with rollback.
  Units are metres, Z up, XYZ Euler radians, scene-linear RGB (baku.srgb converts swatches).
  Scene: s.scene_info(), s.object(name), s.find_object(name), s.objects(pattern), s.scene_objects(),
    s.materials(), s.find_material(name), s.find_image(name), s.lights(), s.cameras(), s.camera(name),
    s.collections(), s.collection(name); s.object_remove(o), s.purge_orphans(), s.lint().
  Objects & meshes: s.box(name,x,y,z), s.plane(name,x,y), s.sphere(name,r,n),
    s.cylinder(name,r,h,segs), s.cone(name,r,h,segs), s.tube(name,outer,inner,h,segs),
    s.rounded_box(name,x,y,z,radius,segs), s.mesh(name,xyz,indices), s.lathe(name,rz,segs,closed),
    s.sweep(name,xy,xyz), s.loft(name,rings: [Vec<f32>],opts: baku.LoftOptions),
    s.tube_path(name,path: [f32],opts: baku.TubeOptions),
    s.sweep_with(name,profile: [f32],path: [f32],opts: baku.SweepOptions),
    s.extrude_2d(name,outline: [f32],holes: [Vec<f32>],depth: f32,opts: baku.ExtrudeOptions);
    baku.spline(pts: [f32],segments: u32,closed: bool)?, baku.spline_2d(pts: [f32],segments: u32,closed: bool)?, baku.ellipse_ring(z: f32,rx: f32,ry: f32,segments: u32)?
    (packed floats; 0 radius/scale or a 1-point end ring makes a shared pointed apex; s.tube stays the hollow cylinder).
    Option fields: baku.LoftOptions{caps: bool=true,cap_start: Option<bool>=.None,cap_end: Option<bool>=.None,closed: bool=false};
    baku.TubeOptions{radius: f32=0.08,radii: Vec<f32>=[],radii_xy: Vec<f32>=[],segments: u32=24u32,caps: bool=true,closed: bool=false,up: Option<[f32; 3]>=.None};
    baku.SweepOptions{scales: Vec<f32>=[],scales_xy: Vec<f32>=[],twist_deg: f32=0.0,twists_deg: Vec<f32>=[],caps: bool=true,closed: bool=false,up: Option<[f32; 3]>=.None};
    baku.ExtrudeOptions{z0: f32=0.0,caps: bool=true,bevel: f32=0.0,bevel_segments: u32=1u32}.
    Transforms: o.at(x,y,z), o.rot(rx,ry,rz), o.scale(sx,sy,sz),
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
    m.roughness_map(path), m.metallic_map(path), m.emission_map(path), m.uv_scale(u,v), m.update(spec),
    m.set_extra_json(json)? (merges top-level keys), m.replace_extras_json(json)?, m.clear_extras()?, m.remove_extra(key)?,
    m.extras_json()?, m.set_extra_f32(key,f32)?, set_extra_i64(key,i64)?, set_extra_bool(key,bool)?, set_extra_str(key,str)?,
    set_extra_vec3(key,[f32; 3])?, set_extra_vec4(key,[f32; 4])? persist in .blend/.glb/.gltf (non-empty keys, finite floats, JSON object only).
    o.material_slots(), o.set_material_slot(idx, mat), o.clear_material_slot(idx), o.clear_materials().
    Images: s.image_load(path, colorspace), s.image_from_rgba8(...), s.image_from_rgba32f(...),
    s.image_udim("Tiles",[baku.Tile { number: 1001, image: a }], baku.ColorSpace {})?,
    s.find_image(name), s.image_save(img, path), s.image_pack(img), img.save_png(path).
    Graph: let g = s.graph("Mat")?; g.bsdf().vec("base_color", rgb)?.float("roughness", 0.4)?;
    m.graph() and g.bsdf() are infallible; g.node, g.noise(scale,detail,roughness), .float, .vec, .input need ?.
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
    s.save_blend(path, frame)?, s.save_blend_ex(path, baku.SaveBlendOptions { relative_remap: true, autopack: true })?;
    HDR EXR: s.render_exr(film, frame, baku.ExrOptions { denoise: true }, "out.exr")?.
    ExrOptions fields: passes: str = "beauty", denoise: bool = false, transparent_film: bool = false.
    RenderSettings fields: baku.RenderSettings { max_bounces: i32 = -1, diffuse_bounces: i32 = -1, glossy_bounces: i32 = -1,
      transmission_bounces: i32 = -1, transparent_max_bounces: i32 = -1, clamp_direct: f32 = -1.0, clamp_indirect: f32 = -1.0,
      adaptive_threshold: f32 = -1.0, denoise_prefilter: str = "" } (negative/empty keep current; denoise_prefilter
      "none"|"fast"|"accurate"; s.render_settings(...) scene-wide, Film.settings one render).
    ColorConfig fields: baku.ColorConfig { view_transform: str = "AgX", look: str = "", exposure: f32 = 0.0, gamma: f32 = 1.0,
      curves: Option<CurveMapping> = .None }; CurveMapping { tone: str = "STANDARD", extend: str = "EXTRAPOLATED",
      combined/red/green/blue: Vec<CurvePoint> = [], black_level: [f32; 3] = [0.0,0.0,0.0], white_level: [f32; 3] = [1.0,1.0,1.0] };
      CurvePoint { x: f32, y: f32, handle_type: str = "AUTO" }.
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
  No GPU/Metal device? BAKU_GPU=0 allows CPU Cycles and fast CPU raster previews.
  Without a GPU, Cycles runs on CPU; legacy JSON render.frame refuses EEVEE and BLENDER_WORKBENCH
  unless BAKU_GPU=1 (session.info says why), while `ba run --preset workbench|wireframe`, Blood
  Film.engine ("WORKBENCH"|"WIREFRAME"), and BKU1 engine=2|3 automatically use GPU wgpu or fall
  back to the fast parallel CPU rasterizer (pass --device CPU to force CPU);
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
  CLI: ba ext <native-list|call|state-get|state-set>. Place extensions in ~/.local/share/baku/extensions/ (or <project>/.baku/extensions/), or set BA_EXTENSIONS_DIR; register farm sources with ba farm ext add <id> --source <path|url>; read guides with ba guide --list.

edit
  Use ba edit for all PNG/EXR cuts, holds, contact sheets, multi-stem audio mixing, BS.1770-4 mastering, MP4 output and media inspection with typed flags:
  Native MP4 assembly: ba edit conform --project . --images "frames/*.png" --fps 24 --size 1280x720 --audio mix.wav --fade-out-ms 25 --lufs -16 --out cut.mp4
  ba edit conform --project . --images "frames/*.png" --hold 12 --fps 24 --out cut.mp4
  ba edit build --project . --out cut.mp4
  Native labeled contact sheet: ba edit sheet --project . --images "frames/*.png" --cols 3 --rows 3 --labels --out sheet.png
  ba edit sheet --project . --out sheet.png
  ba edit stem set --project reel --id vo --role dialogue --source voice.wav --at 24000
  ba edit stem set --project reel --id bed --role music --source music.wav --at 0 --gain-db -3 --fade-in-ms 10 --fade-out-ms 12 --duck-by vo --duck-db -18
  ba edit stem remove --project reel --id bed
  ba edit master --project reel --lufs -16 --true-peak -1.5
  ba edit overlay set --project reel --id card --path card.png --start 240 --end 312 --fade-in 6 --fade-out 6 --z 10
  ba edit overlay remove --project reel --id card
  ba edit sync --project reel --pick-latest
  ba edit take pick --project reel --shot impact --take hot
  ba edit verify --project reel --stems
  ba edit inspect --project reel --audio shot.mp4
  ba edit inspect --project reel --mix --meter
  ba edit export --project reel --out check --audio-only --stems vo,bed
  ba edit export --project reel --out take_pkg --format take
  Paths are project-relative (use --project . for cwd-relative paths; defaults 1920x1080, 24 fps); audio positions are 48 kHz sample frames (48/ms); roles: dialogue, music, sfx, ambience.
  build publishes verified faststart MP4 (H.264/HEVC + 48 kHz AAC) and reuses unchanged GOPs and audio.
  Never delete an existing ba edit project between retakes; keep history and caches. Pass --rev N to replace a conform or pin a revision.
  render.sequence or render.frame into shots/SHOT/frames/TAKE/ seals a take; ba edit sync imports complete takes.
  For verified render reuse set the same absolute BAKU_FRAME_STORE before daemon and editor start. MCP: ba mcp --edit DIR. See ba edit --help and ba edit help mix for FX/automation details.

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
  ba farm up --provider studio --preset rtx5090,rtx4090,l40s --count 2 --keep-warm 30s --dry-run
  ba render.sequence --provider studio --preset rtx5090,rtx4090,l40s --count 2 --keep-warm 30s --max-usd 6 --out_dir frames --frame_end 24
  Keep-warm reuses machines and cache. Each render needs the flags again; no background or --worker.
  ba farm status --provider studio; ba farm reconcile --provider studio; ba farm down --provider studio
  Check instances is empty. ba farm --help lists limits and preset installation. Costs are reservations,
  not vendor invoices. Provider operators can read the assigned scene. Use dedicated sessions.

physics
  Garments, capes, mesh necklaces and curtains: ba bake.physics --kind CLOTH automatically uses GPU keys when supported; ba.cloth.solve({objects,frames,preset}) forces GPU.
  Layered woven garments: ba.cloth.solve({objects:['Shirt','Coat'],method:'GARMENT',preset:'wool_suiting'}), inner first, bakes a point cache; Blood scripts use s.wardrobe(...) (`bindings/blood/cloth.blood`).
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
    free surface that moves fast through it, and air_drag sorts them by radius. No fixed emitter count cap.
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
ba --session s1 run scene.blood --preset workbench --render /path/to/out.png
ba --session s1 run scene.blood --render /path/to/r1.png
ba --session s1 program.run --path scene.blood --render /path/to/r1.png
```
  `ba run <file.blood>` (or `ba program.run`) compiles and executes Blood 0.0.30 in-place on the warm session; out.previews holds rendered previews.
  Fast preview: `ba run scene.blood --preset workbench --render out.png` (or `--preset wireframe`, `--preview`, `--frames N --out-dir DIR`, `--device CPU` to force CPU; auto GPU wgpu with parallel CPU fallback). In Blood, set `baku.Film { engine: "WORKBENCH", device: "AUTO", ... }` or `"WIREFRAME"` (default `"CYCLES"`; or `device: "GPU"`) on s.render, s.render_exr (scene-linear beauty.{R,G,B,A}), s.contact_sheet, s.render_sequence and s.views; flip one word to `"CYCLES"` for final production. BKU1 0x10 RenderFrame / 0x1a RenderSequence accept engine tags 2 = BLENDER_WORKBENCH, 3 = WIREFRAME (PNG and scene-linear OPEN_EXR beauty.{R,G,B,A}, isolated ba-frames cache keys).
  Run `ba guide` (or `ba guide --list`) for the unified reference and sections (`run`, `edit`, `shape`, `materials`, `shaders`, `bake`, `assets`, `snow`, `fluid`, `rig`, `scene`, `qa`).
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
  s.lathe, s.sweep; s.loft(name,rings: [Vec<f32>],opts: baku.LoftOptions),
  s.tube_path(name,path: [f32],opts: baku.TubeOptions),
  s.sweep_with(name,profile: [f32],path: [f32],opts: baku.SweepOptions),
  s.extrude_2d(name,outline: [f32],holes: [Vec<f32>],depth: f32,opts: baku.ExtrudeOptions);
  baku.spline(pts: [f32],segments: u32,closed: bool)?, baku.spline_2d(pts: [f32],segments: u32,closed: bool)?, baku.ellipse_ring(z: f32,rx: f32,ry: f32,segments: u32)?.
  Option fields: baku.LoftOptions{caps: bool=true,cap_start: Option<bool>=.None,cap_end: Option<bool>=.None,closed: bool=false};
  baku.TubeOptions{radius: f32=0.08,radii: Vec<f32>=[],radii_xy: Vec<f32>=[],segments: u32=24u32,caps: bool=true,closed: bool=false,up: Option<[f32; 3]>=.None};
  baku.SweepOptions{scales: Vec<f32>=[],scales_xy: Vec<f32>=[],twist_deg: f32=0.0,twists_deg: Vec<f32>=[],caps: bool=true,closed: bool=false,up: Option<[f32; 3]>=.None};
  baku.ExtrudeOptions{z0: f32=0.0,caps: bool=true,bevel: f32=0.0,bevel_segments: u32=1u32}.
  transforms o.at, o.rot, o.scale, o.move_by, o.rotate_by, o.on, o.place_on,
  o.align_to. CSG o.boolean("difference"|"union"|"intersect", cutter), o.boolean_op, o.bevel,
  o.subdivide, o.solidify, o.subsurf, o.mirror, o.array, o.smooth, o.flat, o.remesh, o.decimate.
  UVs: o.uv_layers(), o.uv_add("Lightmap"), o.uv_remove(name), o.uv_set_active("Lightmap"),
  o.uv_set_active_render("Lightmap"), o.uv_named(name, uv), o.uv_unwrap(name, "box"|"smart"|"angle", margin),
  o.uv_smart_project(66.0, 0.02), o.uv_lightmap_pack(0.02).
  Colors & attributes: o.attr_names(), o.attr_add("COLOR_1", .Corner, .FloatColor), o.attr_remove(name),
  o.attr_set_colors("COLOR_1", .Corner, rgba), o.attr_read_colors("COLOR_1"), o.attribute(name, domain, width, values).
  Inventory: s.scene_objects(), s.object_remove(obj), s.purge_orphans(), s.object(name), s.objects(pattern).
  Bake quick reference: o.uv_unwrap("Lightmap", "angle", 0.02)?.uv_lightmap_pack(0.02)? then o.bake(baku.BakeOptions { kind: .Diffuse, uv_layer: "Lightmap", width: 2048, height: 2048, samples: 192, device: "GPU", image_name: "HeroDiffuse", margin: 6, format: .Auto })?; s.bake_selected_to_active(low, [high], opts)?.
  Materials, baking, assets & snow: ba guide materials | shaders | bake | assets | snow | fluid | rig | scene | lookdev.

MCP primer
  Baku: one live scene/session. Run independent shots concurrently in separate pooled sessions. Open once; never reset or reopen to inspect.
  Start: scene_inspect {} (type_filter, name_prefix, limit); scene_object_inspect for one.
  MCP: typed JSON, underscored names. Code Mode: await tools.baku.<tool>(args).
  Results: structuredContent, text, images. isError: code then JSON; Code Mode throws the text.
  ba_describe {"command":"render.frame","full":true} for schemas/examples.
  RNA: schema_search, schema_describe.
  program_run: Blood 0.0.30 (`pub fn run(s: baku.Scene)`), pass code or path with optional render/views/size/spp/device.
  One round = one program_run against the warm session's NativeEngine, with atomic rollback on failure and automatic preview attachment.
  Before Cycles, check geometry/motion with preset:"workbench" or render_contact_sheet; render_sequence for animation.
  Cuts/audio/MP4: ba edit; GPU pool: ba worker (topics edit, farm).
  Pose: camera_fit points. Refine a close view before edits: camera_fit {reference:target, render:lastPng, apply:true}; verify the render, not just rms_px.
  Errors: {code,fix_hint,retryable,details}. Check details.rolled_back; apply details.fix. Retry only if retryable.
  A job holds its session; work in another. No GPU? Cycles CPU. Save before session_shutdown. Close only yours.
  Data maps: add raw:true to bypass the view transform. PNG bit_depth:8 (default) or 16; EXR 16 (half) or 32 (default).
  Native v2 extensions: ba ext native-list / ext.v2.call.
