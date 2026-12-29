//! Tiered, self-contained CLI documentation for Blood 0.0.26 direct-engine workflows.
//! Kept out of the MCP tool catalog so tools/list pays zero extra bytes.

const MANIFEST: &str = r##"Baku guide sections (run: ba guide <section>)
  run        `ba run` workflow, `--preset workbench`, multi-file modules, `-- key=val` CLI args & flags
  edit       Native video assembly, contact sheets, multi-stem audio, BS.1770 mastering & inspect
  shape      Modeling, LODs, UVs, vertex colors & attributes (aliases: model, modeling, lod, uv)
  materials  PBR materials, slots, images, UDIMs & packed saves (aliases: mat, lookdev, studio)
  shaders    MatGraph Cycles shader node graphs & wiring (aliases: shader, graph, nodes)
  bake       Cycles bakes, lightmaps & ba bake / ba bake.maps / ba bake.snow (aliases: baking, lightmap, lightmaps)
  assets     `s.link_asset` (linked masters, overrides, live reload), .blend/.glb/.fbx import/export (aliases: asset, export, import, gltf, pipeline)
  snow       GPU MPM snow (`s.snow`), `s.snow_look()`, `SnowSolid.actor`, `SnowCoverSpec.feather()`, two-way snow-liquid coupling & BSNOW002 cache
  fluid      GPU APIC/FLIP liquids (`s.liquid` presets), smoke, rain, Beer-Lambert optics & `FluidCollider.actor` (aliases: liquid, smoke, rain)
  rig        Skeletal rigging, humanoid staging, armature pose & IK
  scene      Continuous multi-camera `s.shot`, lights, animation, cloth/rigid/hair/soft-body physics & rendering
  qa         Inline spatial QA, clearance, contact sheets & BA1xx-BA5xx error codes
  farm       LAN & Cloud render farm, pairing, dispatch & P2P extensions (aliases: worker, cloud, lan)
  all        Concatenation of all sections
"##;

const BLOOD: &str = r##"blood — Baku Blood 0.0.26 direct-engine SDK (`ba run *.blood` & `ba program.run`)
Everything is authored in Blood 0.0.26 (ba run) and assembled with ba edit — scenes, geometry, instancing, point clouds, motion, GPU physics, shaders, QA, sheets, audio, and MP4s.

CORE PRODUCTION WORKFLOWS:
  1. Reusable Masters: author shared characters/props/sets once in `assets/<name>.blend`, link
     them with `s.link_asset("assets/hero.blend", "Hero", true)?` (full parent/child hierarchy or
     collection as editable overrides; master mesh/material edits propagate automatically on reopen).
  2. Continuous Multi-Camera Shots: keep connected cuts on one timeline and switch angles with
     `s.shot(baku.Shot { frame, name, camera })?` (dedicated camera per cut; `.glide()` for smooth moves).
  3. Fast Blocking First: check framing, clearances, and cuts in seconds with `--preset workbench`
     (or `--preview --views four_angles --rulers`, or `baku.Film { engine: "WORKBENCH", device: "AUTO", ... }`),
     then switch to `"CYCLES"` for final renders.
  4. Built-in GPU Physics, `ba edit` & Farm: use native `s.snow()` + `s.snow_look()`, `s.liquid(...)`,
     `s.couple_snow_liquid(true)`, `o.hair`/`o.cloth`/`o.soft_body`, `ba edit` (`--project .`), and `ba guide farm`.

WORKFLOW (cached compile, atomic rollback on error, multi-file modules & zero-recompile CLI args):
  ba run scene.blood --preset workbench --render out.png   # or --preset wireframe (auto wgpu, CPU fallback)
  ba run scene.blood --render hero.png --spp 32 --device GPU
  ba run ./shot_dir/ -- beat=2 spp=96 out=b2   # sibling .blood modules + typed CLI args
  ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --device GPU
  ba run relight.blood --session s01 --render after.png --spp 64 --device GPU
  ba program.run --path scene.blood --render hero.png --device GPU
  CLI args in Blood: baku.arg(k), arg_str(k,d), arg_u32(k,d), arg_i32(k,d), arg_f32(k,d), arg_bool(k,d).
  For Blood language and stdlib syntax, load the `blood` skill (or run `blood guide`).
  Sibling `.blood` files in a folder share one module scope — call sibling functions directly.
  Stop named sessions with `ba --session NAME session.shutdown`.
  For `ba edit conform`, paths are relative to `--project` (pass `--project .` for cwd-relative paths).
  (Override compiler path via BLOOD=... or BA_BLOOD_BIN=...; expects blood 0.0.26.)

ENTRYPOINT & RETURN-TYPE RULE:
  use baku;

  pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
      // Builders (s.box, o.at, m.set_roughness, l.energy) return their handle for chaining.
      // Bind unused handles with `let _ = ...` and end `run` with `s.lint()?` (returns ()).
      s.sky(0.08, 0.11, 0.16)?
      let steel = s.material("Steel", baku.pbr(0.76, 0.79, 0.84, 0.94, 0.22))?
      let _ = s.rounded_box("Pedestal", 0.7, 0.7, 0.55, 0.04, 4)?.at(0.0, 0.0, 0.275)?.mat(steel)?
      let _ = s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.45))?.hide_from_camera()?
      s.shot(baku.Shot { frame: 0, name: "Hero", camera: baku.camera(45.0).at(1.35, -2.65, 1.35).look_at(0.0, 0.0, 0.42) })?
      s.lint()?
  }
  Units are metres, Z up, XYZ Euler radians, scene-linear RGB (baku.srgb converts swatches).
  `let` is mutable; dot paths address handles; `?` propagates baku.BaError.

SCENE (baku.Scene):
  World/Color: s.sky(r,g,b), s.atmosphere(elev,rot,aerosol,strength), s.hdri(path,strength,rot),
               s.world_fog(baku.WorldFog { ... }), s.world_sky(baku.WorldSky { ... }),
               s.color_config(baku.ColorConfig { view_transform: "AgX", ... })
  Inventory:   s.scene_info(), s.scene_objects(), s.object(name), s.find_object(name), s.objects(pattern),
               s.find_material(name), s.find_light(name), s.camera(name), s.active_camera(),
               s.materials(), s.lights(), s.cameras(), s.collections(), s.collection(name)
  Masters:     s.link_asset("assets/hero.blend", "Hero", true)  // editable library override + hierarchy
  Cleanup:     s.object_remove(obj), s.purge_orphans()
  Timeline:    s.frame(f), s.current_frame(), s.frame_range(start, end), s.fps(24)
  Cameras:     s.shot(baku.Shot { frame, name, camera }), s.add_camera(name, cam), s.camera_ex(...),
               camera(lens_mm).at(x,y,z).look_at(tx,ty,tz).dof(focus_m,fstop).exposure(dur).glide()
  Lights:      s.light(baku.area(watts, size).at(x,y,z).look_at(tx,ty,tz).color(r,g,b).temperature(k))
               s.light(baku.point(w, r)) | baku.sun(irrad, angle) | baku.spot(w, angle, blend)
               LightHandle: .at/.look_at/.energy/.color/.temperature/.spread/.shadow/.key_energy/.key_color
               Ray visibility: RAY_CAMERA(1), RAY_DIFFUSE(2), RAY_GLOSSY(4), RAY_TRANSMISSION(8),
               RAY_VOLUME(16), RAY_SHADOW(32), RAY_ALL(63); .hide_from_camera() / .show_in_camera() / .ray_visibility(mask)
  Persistence: s.save_blend_current("shot.blend"), s.save_blend("frame.blend", frame),
               s.save_blend_ex(path, baku.SaveBlendOptions { relative_remap: true, autopack: true }),
               s.open_native("scene.blend")
  QA:          s.lint(), s.clearance(a, b), baku.clearance_exact(a, b), s.overlaps([a, b])

OBJ (baku.Obj):
  Primitives:  s.box(name,x,y,z), s.rounded_box(name,x,y,z,r,segs), s.plane(name,x,y), s.sphere(name,r,n),
               s.cylinder(name,r,h,segs), s.cone(name,r,h,segs), s.tube(name,outer,inner,h,segs),
               s.mesh(name,xyz,indices), s.lathe(name,rz,segs,closed), s.sweep(name,xy,xyz)
  Transform:   o.at(x,y,z), o.rot(rx,ry,rz), o.scale(sx,sy,sz), o.move_by(dx,dy,dz), o.rotate_by(rx,ry,rz),
               o.scale_uniform(f), o.on(target), o.place_on(target), o.place_on_gap(target,gap),
               o.align_to(target, axis_mask, .Center|.Min|.Max|.MinToMax|.MaxToMin)
  Look & ops:  o.mat(m), o.visibility(baku.Visibility { rays: RAY_ALL, holdout: false, shadow_catcher: false }),
               o.hide(), o.show(), o.parent(p), o.unparent(), o.duplicate(name), o.instance(name), o.delete(),
               o.bevel(width,segs), o.bevel_ex(...), o.subdivide(...), o.solidify(...), o.boolean_op(...),
               o.remesh(voxel_size), o.decimate(ratio), o.join([other]), o.apply_modifiers(),
               o.merge_by_distance(d), o.recalc_normals(false), o.smooth(35.0), o.flat()
  Modeling, UVs, attributes & baking: `ba guide shape | materials | bake | assets`

SHADER GRAPH (baku.MatGraph & baku.ShaderNode — 134 Cycles nodes):
  let g = s.graph("WornMetal")?          // or existing_mat.graph()
  let noise = g.node("noise_texture")?.float("scale", 12.0)?.float("detail", 6.0)?
  let ramp = g.node("color_ramp")?.ramp([0.0, 1.0], [0.1,0.1,0.1,1.0, 0.8,0.8,0.8,1.0])?.input("fac", noise, "fac")?
  let _ = g.bsdf().input("roughness", ramp, "color")?
  // m.graph() and g.bsdf() are infallible; g.node, g.noise(scale, detail, roughness), .float, .vec, .input need ?.
  // Outputs: g.output("surface", node, "BSDF") / "volume" / "displacement"
  // In-place Principled tweaks: m.set_base_color(r,g,b), m.set_metallic(v), m.set_roughness(v), m.set_emission(...)

BUILT-IN GPU PHYSICS & LOOKDEV:
  Use Baku's built-in GPU solvers and camera-ray-SSS-gated materials directly:
  s.snow() + s.snow_look(), s.liquid() + baku.liquid(...), s.couple_snow_liquid() / s.snow_liquid_coupling(),
  o.hair() / o.hair_groom() / o.fur_children(), o.cloth() / o.garment() / s.wardrobe(), o.soft_body().

FLUID (baku.Fluid — native GPU APIC/FLIP + Beer-Lambert optics):
  Leave `material: .None` for automatic multi-node Beer-Lambert shading (camera-ray-gated SSS on turbid presets).
  Presets: baku.liquid(.Water|.ArterialBlood|.ThickBlood|.Honey|.Oil|.Milk|.Slime|.Ooze|.Mercury).
  let burst = baku.Fluid {
      look: baku.liquid(.ArterialBlood),
      min: [-1.0, -1.0, 0.0], max: [1.5, 1.0, 1.8], grid: [160, 144, 128],
      velocity: [0.85, 0.0, 4.2], radius: 0.055, first: 0, last: 6,
  }
  s.liquid(burst.at(0.0, 0.0, 0.62).air_shear(140.0, 1.5, 0.30))?
  // Also: s.jet(fluid), s.blood_jet(fluid), s.rain(rain), s.blood_rain(rain), s.vdb_smoke(smoke), s.smoke_ex(smoke_ex)

SNOW (baku.Snow — native GPU MPM snow):
  Build and key all solid meshes first, then call `s.snow(baku.Snow { ... })?` last.
  Presets: baku.snow_powder(), baku.snow_packed(), baku.snow_slush(), baku.snow_crust().
  Solids:  baku.SnowSolid.mesh(obj).with_grip(0.35, 60.0) | .deforming_mesh(obj) | .actor(actor) | .plane_z(0.0) | .box(...) | .sphere(...) | .capsule(...)
  Look:    let snow_mat = s.snow_look()?  // shared Snow.Look for static terrain/banks/boughs
           // alias: baku.snow_material(s); custom copy: s.snow_material("Snow", 1.0, 0.03)
           // optional zero-default point attrs: snow_stain (RGBA), snow_stain_fac, snow_wet, snow_grit
  Stats:   s.snow_stats(idx), s.snow_contact(idx, solid_idx), s.snow_vertex_contact(idx, solid_idx), s.snow_apply_contact(idx, frame)
  Coupling: auto-enabled on overlapping s.snow + s.liquid; s.couple_snow_liquid(true), s.snow_liquid_coupling(baku.SnowLiquidCoupling { ... })
  Export:  s.snow_materialize(idx, frame, "SnowMesh"), s.snow_bake_maps(idx, frame, baku.SnowBakeOptions { ... })
  See `ba guide snow`.

FILM, BEATS, SEQUENCE & RENDER_VIDEO (baku.Film):
  let film = baku.Film { width: 960, height: 540, samples: 32, device: "GPU", shutter: 0.0, denoise: true }
  s.render(film, "hero.png", 0)?
  s.render_exr(film, 0, baku.ExrOptions { denoise: true }, "out.exr")?
  // Fast blocking: engine: "WORKBENCH" | "WIREFRAME" (default "CYCLES") on s.render, s.render_exr
  // (scene-linear beauty.{R,G,B,A}), s.contact_sheet, s.render_sequence, s.views; pass device: "AUTO"
  // (or "GPU") for auto GPU wgpu with parallel CPU fallback, switch to "CYCLES" for final production.
  // BKU1 0x10 RenderFrame / 0x1a RenderSequence: engine 2 = BLENDER_WORKBENCH, 3 = WIREFRAME.
  Film.settings: baku.RenderSettings { glossy_bounces: 48, max_bounces: 64, ... } // this render only
  s.render_settings(baku.RenderSettings { ... })?   // part of the scene: --render and exports too
  s.contact_sheet(film, "sheet.png", baku.ContactSheet { frames: [0, 6, 12], columns: 3 })?
  s.views("four_angles", film, "scale.png", baku.Views { rulers: true, targets: [pedestal] })?
  s.beats(film, "out_beats/", [baku.BeatMark { label: "impact", frame: 6 }], baku.BeatsOptions { layout: baku.BA_SHEET_HERO_TOP, denoise: true })?
  s.render_sequence(film, "frames/", baku.SequenceOptions { start_frame: 1, end_frame: 48, denoise: true })?
  s.render_video(film, "out.mp4", baku.RenderVideoOptions { start_frame: 1, end_frame: 48, preset: baku.BA_VIDEO_PREVIEW, denoise: true })?

BUNDLED BLOOD SDK FILES (inspect exact signatures, structs and defaults):
  Installed release: ~/.local/share/baku/current/skills/baku/SKILL.md
                     ~/.local/share/baku/current/bindings/blood/{film,objects,shader,fluid,snow,model,assets,texture,vision,baku}.blood
  Source checkout:   bindings/blood/SKILL.md and bindings/blood/*.blood
  CLI help:          ba guide shape | materials | shaders | bake | assets | snow | fluid | rig | scene | qa | farm
                     ba describe program.run --full
"##;

const CORE: &str = r##"shape — Blood modeling, LODs, UVs, vertex colors & attributes (Z up, metres, XYZ Euler radians)

ENTRY:
  use baku;

  pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
      let clay = s.material("Clay", baku.pbr(0.6, 0.25, 0.1, 0.0, 0.5))?
      let body = s.box("Body", 0.8, 0.5, 0.4)?.at(0.0, 0.0, 0.2)?.mat(clay)?
      let _ = body.bevel(0.02, 3)?.smooth(35.0)?
      s.lint()?
  }
  Edits mutate the live object and return its handle for chaining; `?` propagates baku.BaError.

SOLIDS & TRANSFORMS
  s.box(name,x,y,z), s.plane(name,x,y), s.sphere(name,r,segments), s.cylinder(name,r,h,segments),
  s.cone(name,r,h,segments), s.tube(name,outer,inner,h,segments), s.rounded_box(name,x,y,z,r,segments),
  s.mesh(name,xyz,indices), s.lathe(name,rz,segments,closed), s.sweep(name,xy,xyz)
  o.at(x,y,z), o.rot(rx,ry,rz), o.scale(sx,sy,sz), o.move_by(dx,dy,dz), o.rotate_by(rx,ry,rz),
  o.scale_uniform(factor), o.on(target), o.place_on(target), o.place_on_gap(target,gap),
  o.align_to(target, axis_mask, .Center|.Min|.Max|.MinToMax|.MaxToMin), o.parent(p), o.unparent()

MODELING, LODS & CLEANUP
  o.bevel(width, segments), o.bevel_ex(width, segments, profile, affect_verts),
  o.subdivide(cuts, smoothness), o.extrude(offset, scale), o.solidify(thickness, offset),
  o.subsurf(levels), o.mirror(axis, about), o.array(count, offset), o.displace(height, scale, depth),
  o.shrinkwrap(target, offset), o.boolean("difference"|"union"|"intersect", cutter),
  o.boolean_op(op, cutter), o.join([other]), o.apply_modifiers(), o.clear_modifiers(),
  o.add_modifier(name, baku.ModifierSpec { ... }), o.remove_modifier(name),
  o.set_modifier_param(mod, param, value), o.merge_by_distance(distance), o.recalc_normals(false),
  o.smooth(35.0), o.flat(), o.smooth_verts(factor, iterations), o.remesh(voxel_size),
  obj.decimate(ratio), obj.update_mesh(xyz, normals, indices)
  Canonical obj forms: obj.remesh(voxel_size), obj.join([other]), obj.apply_modifiers(),
  obj.merge_by_distance(d), obj.recalc_normals(false), obj.smooth(35.0), obj.flat(),
  obj.bevel(width, segments), obj.poly_count(), obj.mesh_counts(), obj.bounds()
  Queries: o.poly_count(), o.mesh_counts(), o.bounds() -> baku.Bounds { min, max } with .size()/.center(),
           o.pos(), o.rotation(), o.scale_vec(), o.name(), o.kind(), o.attributes(), o.modifiers(),
           o.shape_keys(), o.material_slots()
  Scene inventory: s.scene_objects(), s.object(name), s.find_object(name), s.objects(pattern),
           s.object_remove(obj), s.purge_orphans(), s.scene_info()

UV LAYERS
  obj.uv_layers(), obj.uv_add("Lightmap"), obj.uv_remove(name), obj.uv_set_active("Lightmap"),
  obj.uv_set_active_render("Lightmap"), obj.uv_named("DetailUV", uv_per_corner),
  obj.uv_unwrap("Lightmap", "angle", 0.02), obj.uv_smart_project(66.0, 0.02),
  obj.uv_lightmap_pack(0.02)
  uv_named takes two floats per face corner, including seams. Unwrap methods: "box" (repeating
  axis projections), "smart" (signed projections; concave parts can overlap) and "angle"
  (separate face-local charts for baking). Margin is a fraction of each chart cell, 0..<0.5.
  Finish topology before UVs and keep the bake layer active for render.

VERTEX COLORS & ATTRIBUTES
  obj.attr_names(), obj.attr_add("COLOR_1", .Corner, .FloatColor), obj.attr_remove(name),
  obj.attr_set_colors("COLOR_1", .Corner, rgba), obj.attr_read_colors("COLOR_1")
  Domains: .Point, .Corner, .Face. Element types: .Float, .FloatVector, .FloatColor.
  Raw uploads: o.attribute(name, domain, width, [values]); read names with o.attributes().
  Shape keys: let lift = o.shape_key("Lift", xyz)?; lift.set(0.5)?; lift.key(12, 1.0)?
  Vertex color layers COLOR_0, COLOR_1 and COLOR_2 export through glTF ExportOptions.vertex_colors.

BULK INSTANCING & NATIVE POINT CLOUDS (BAINST01 / BAPCLD02)
  // Obj: o.instances_trs, o.instances, o.instances_at, o.instances_quat, o.instance_velocities;
  // Scene: s.point_cloud; Obj: o.point_velocities, o.point_colors, o.point_random.
  let rock = s.sphere("Rock", 0.18, 16)?
  let rocks = rock.instances_trs("Rocks", positions, rotations, scales)?
      // positions [x,y,z,...]; rotations [] or XYZ Euler radians [rx,ry,rz,...];
      // scales [] (unit), [s,...] uniform, or [sx,sy,sz,...] per axis
  let _ = rock.instances("RocksMat", transforms_3x4)?   // packed row-major 3x4 affine, 12 floats each
  let _ = rock.instances_at("RocksAt", positions)?      // identity rotation, unit scale
  let _ = rock.instances_quat("RocksQuat", positions, quats_xyzw, scales)?
  let _ = rocks.instance_velocities(vels)?.instance_colors(rgba)?.instance_ids(ids)?
  let _ = s.point_cloud("Dust", positions, radii)?
      .point_velocities(vels)?.point_colors(rgba)?.point_random(values)?
  // Native BAINST01 GPU-instanced culling and BAPCLD02 GPU point clouds; per-instance and
  // per-point velocity attributes drive Cycles motion blur.

BAKE & EXPORT QUICK REFERENCE
  let low = obj.uv_unwrap("Lightmap", "angle", 0.02)?.uv_lightmap_pack(0.02)?
  low.bake(baku.BakeOptions { kind: .Diffuse, pass_filter: [.Direct, .Indirect], uv_layer: "Lightmap",
      width: 2048, height: 2048, samples: 192, device: "GPU", margin: 6,
      format: .Auto, image_name: "HeroDiffuse", material_slots: [0] })?
  See `ba guide bake` for all BakeType passes, lightmaps and selected-to-active; see `ba guide assets`
  for s.import_asset, s.export_asset_ex and animation/vertex-color modes.

More: ba guide materials | shaders | bake | assets | snow | fluid | rig | scene | qa | run | all
"##;

const MATERIALS: &str = r##"materials — Blood PBR materials, slots, images, UDIMs & packed saves

PBR MATERIALS (scene-linear values; baku.srgb decodes display swatches once):
  let finish = baku.Pbr { base_color: baku.srgb(0.42, 0.49, 0.54), metallic: 0.9, roughness: 0.32,
      coat: 0.6, coat_roughness: 0.09, ior: 1.5, specular: 0.5 }
  let steel = s.material("Scuffed steel", finish)?
      .albedo_map("steel.png")?.normal_map("n.png", 0.45)?
      .roughness_map("r.png")?.metallic_map("m.png")?.uv_scale(5.0, 3.0)?
  let box = s.box("Housing", 1.0, 0.5, 0.8)?.mat(steel)?
  baku.pbr(r,g,b,metallic,roughness) is the shorthand; .emit(r,g,b,strength) and .noise(scale,bump)
  extend it. Pbr fields: base_color, metallic, roughness, ior, specular, coat, coat_roughness,
  transmission, sss, aniso, emission, emission_strength, volume_absorption_color/density,
  volume_scatter_color/density, volume_anisotropy, thin_wall, bump, noise_scale.
  Map channels for mat.map_image(channel, image, strength): 0 base color, 1 normal, 2 roughness,
  3 metallic, 4 emission. Graph materials: `ba guide shaders`.

IN-PLACE TWEAKS (no node rebuild):
  m.set_base_color(r,g,b), m.set_metallic(v), m.set_roughness(v), m.set_emission(r,g,b,strength),
  m.set_ior(v), m.set_subsurface(v), m.set_alpha(v), m.set_coat(v), m.set_transmission(v),
  m.set_sheen(v), m.set_anisotropic(v), m.update(spec), m.name()

MATERIAL SLOTS
  obj.material_slots() -> [Option<Mat>]
  obj.set_material_slot(idx, mat)
  obj.clear_material_slot(idx)
  obj.clear_materials()
  Slot order maps to mesh material indices; finish topology and UVs before assigning slots.

IMAGES, UDIMS & PACKING
  let img = s.image_load("albedo.png", baku.ColorSpace {})?
  let raw = s.image_from_rgba8("Bands", 2, 1, [255,85,12,255, 0,110,120,255], baku.ColorSpace {})?
  let hdr = s.image_from_rgba32f("Lamp", 1, 1, [4.0,0.7,0.2,1.0],
      baku.ColorSpace { space: "Linear Rec.709", alpha: "premul" })?
  let found = s.find_image(name)?
  s.image_save(img, path)?
  s.image_pack(img)?
  img.save_png(path)?
  UDIMs: let tiles = s.image_udim("Tiles", [baku.Tile { number: 1001, image: img },
      baku.Tile { number: 1012, image: raw }], baku.ColorSpace {})?
  UV (0,0) starts tile 1001; +1 U advances one tile and +1 V advances ten tiles. Use distinct
  tile numbers and single-image sources; the set shares color/alpha interpretation.

SAVE & PACK
  s.save_blend_current("shot.blend")?
  s.save_blend("frame.blend", 12)?
  s.save_blend_ex("shot.blend", baku.SaveBlendOptions { relative_remap: true, autopack: true })?

More: ba guide shaders | bake | assets | shape | scene | all
"##;

const SHADERS: &str = r##"shaders — Blood MatGraph Cycles shader node graphs & wiring

EXAMPLE:
  let g = s.graph("PatinatedBronze")?
  let noise = g.noise(18.0, 6.0, 0.55)?
  let ramp = g.color_ramp([baku.RampStop { pos: 0.0, color: [0.10,0.10,0.10,1.0] },
      baku.RampStop { pos: 1.0, color: [0.80,0.80,0.80,1.0] }])?.input("fac", noise, "fac")?
  let ao = g.node("ambient_occlusion")?.int("samples", 8)?.float("distance", 0.15)?.input("color", ramp, "color")?
  let rough = g.map_range(0.3, 0.7, 0.22, 0.58, true)?.input("value", noise, "fac")?
  let bump = g.bump(0.12, 0.003)?.input("height", noise, "fac")?
  let bsdf = g.bsdf().vec("base_color", [0.42,0.49,0.54])?.float("metallic", 0.88)?
      .input("base_color", ao, "color")?.input("roughness", rough, "result")?.input("normal", bump, "normal")?
  let _ = g.output("surface", bsdf, "BSDF")?
  // Existing material: let g = existing.graph() then edit g.bsdf(); g.mat is the material.
  // Volume: g.volume(g.node("volume_absorption")?.vec("color", [0.94,0.1,0.1])?.float("density", 12.0)?, "volume")?
  // Displacement: g.displacement_out(g.node("displacement")?.float("scale", 0.002)?, "displacement")?

NODE ACCESS & SOCKET EDITING
  s.graph("Mat") creates a material graph; existing.graph() edits a PBR material.
  g.bsdf() addresses the original Principled node; g.node("kind") creates/adds a Cycles node.
  Every setter returns its node: .float(key,v), .int(key,v), .flag(key,v), .vec(key,v), .text(key,v),
  .image(path), .ramp(pos, rgba), .input(inlet, source, outlet), .uv_map(name), .image_id(img).
  Closures wire with .input("closure1"|"closure2", node, "BSDF") and outputs with
  g.output("surface"|"volume"|"displacement", node, outlet); g.surface/g.volume/g.displacement_out
  are the named shorthands. g.mat assigns the material to objects with o.mat(g.mat).

BUILDERS & TEXTURES
  Closures: g.principled(), g.principled_volume(density,anisotropy,color),
    g.principled_hair(melanin,roughness), g.glass(ior,roughness), g.emission(color,strength),
    g.transparent(color), g.mix_shader(fac), g.add_shader()
  Inputs: g.tex_coord(), g.mapping(loc,rot,scale), g.geometry(), g.light_path(), g.attribute(name),
    g.fresnel(ior), g.layer_weight(blend), g.ao(distance,samples), g.bevel_node(radius,samples)
  Textures: g.noise(scale,detail,roughness), g.voronoi(scale,feature), g.wave(scale,wave_type),
    g.brick(scale), g.checker(scale), g.white_noise(), g.gabor(scale,frequency),
    g.image_tex(path,colorspace), g.image_tex_id(img,colorspace)
  Math/Color: g.color_ramp(stops), g.bump(strength,distance), g.displacement(scale,midlevel),
    g.normal_map(strength,space), g.math(op), g.vector_math(op), g.mix_color(blend_type,fac),
    g.map_range(from_min,from_max,to_min,to_max,clamp), g.clamp(min,max), g.blackbody(K)
  Look helpers: g.make_grime(base_rgb,grime_rgb,amount,scale),
    g.make_worn_metal(base_rgb,edge_rgb,roughness,wear,scale), g.make_glass(tint,ior,roughness),
    g.make_emissive(rgb,strength), g.make_weathering(base,dust,dirt,amount,scale),
    g.make_parallax_window(interior_path,depth,tint,emission_strength)
  Socket names are case-sensitive; use .text for strings/enums and .input for links.
  Check graphs with s.lint()? before rendering.

More: ba guide materials | bake | shape | scene | all
"##;

const BAKE: &str = r##"bake — Blood Cycles bakes, lightmaps & selected-to-active

BAKE OPTIONS EXAMPLE:
  let target = s.object("Hero")?
  let high = s.object("HeroHigh")?
  let opts = baku.BakeOptions {
      kind: .Diffuse,
      pass_filter: [.Direct, .Indirect],
      uv_layer: "Lightmap",
      width: 2048,
      height: 2048,
      samples: 192,
      device: "GPU",
      margin: 6,
      margin_type: .AdjacentFaces,
      normal_space: .Tangent,
      format: .Auto,
      image_name: "HeroDiffuse",
      material_slots: [0],
  }
  obj.bake(opts)?
  s.bake_object(target, opts)?
  s.bake_selected_to_active(target, [high], opts)?

BAKE ENUMS
  baku.BakeType:       .Combined, .Diffuse, .Glossy, .Transmission, .Ao, .Shadow, .Emit,
                       .Environment, .Normal, .Roughness, .Uv, .Position
  baku.BakePassFilter: .Direct, .Indirect, .Color, .Diffuse, .Glossy, .Transmission, .Emit
  baku.BakeNormalSpace: .Tangent, .Object, .World
  baku.BakeMarginType: .Extend, .AdjacentFaces
  baku.BakeFormat:     .Auto, .Exr32, .Png16, .Png8
  BakeOptions fields: kind (BakeType), pass_filter, uv_layer, width, height, samples, device,
  margin, margin_type, normal_space, format, path, image_name, material_slots, frame, unwrap, and
  selected-to-active cage settings (use_cage, cage_object, cage_extrusion, max_ray_distance).
  image_name names the baked image; material_slots limits slots; path writes a file.
  obj.bake(opts) and s.bake_object(target, opts) bake one object; s.bake_selected_to_active
  projects high-poly [high] sources onto the low target. All require a UV mesh and freeze shutter
  motion; use a lit scene for Combined/Diffuse/Glossy.

LIGHTMAP WORKFLOW:
  let low = s.object("HeroLow")?
  low.uv_unwrap("Lightmap", "angle", 0.02)?.uv_lightmap_pack(0.02)?
  low.uv_set_active_render("Lightmap")?
  low.bake(baku.BakeOptions { kind: .Combined, pass_filter: [.Direct, .Indirect], uv_layer: "Lightmap",
      width: 2048, height: 2048, samples: 192, device: "GPU", margin: 6, format: .Auto,
      image_name: "HeroLightmap", material_slots: [0] })?
  Color textures use image_name/material_slots or path; save the material or .blend after baking
  to keep packed images, and verify the pass against a lit render.

CLI:
  ba bake --object Hero --path lm.exr --type DIFFUSE --pass-filter DIRECT,INDIRECT \
    --uv-map Lightmap --resolution 2048 --samples 192 --margin 6 --device GPU
  ba bake.maps --low HeroLow --high HeroHigh --directory maps --maps '["normal","ao"]'
  ba bake.snow bakes porous-snow maps for a snow index and frame; run ba describe bake.snow --full.
  ba describe bake.cycles --full lists every BakeOptions field.

More: ba guide materials | snow | assets | shape | all
"##;

const ASSETS: &str = r##"assets — Linked master assets, game-asset import/export, animation & vertex-color modes

REUSABLE LINKED MASTERS (single source of truth across shots):
  // Author shared characters, vehicles, props, or sets once in assets/<name>.blend, then link:
  let parts = s.link_asset("assets/hero.blend", "Hero", true)?
  let root = parts[0]
  let _ = root.at(0.0, 0.0, 0.5)?.key_loc(0u32, -1.0, 0.0, 0.5)?.key_loc(24u32, 1.4, 0.0, 0.5)?
  // `make_override: true` links the full parent/child object hierarchy or collection as editable
  // local overrides (ready for `.at()`, `.rot()`, `.scale()`, `.key_loc()`, posing) while master
  // mesh and material edits in `assets/hero.blend` propagate automatically when `shot.blend` reopens.
  // Pass `make_override: false` for read-only linked set dressing.

IMPORT:
  let prop = s.import_asset("props/crate.glb")?
  let body = prop.part("Body")?
  let _ = prop.at(0.0, 0.2, 0.0)?.rot(0.0, 0.0, 0.0)?.scale(1.0, 1.0, 1.0)?
  s.import_asset auto-detects .blend, .glb/.gltf, .fbx, .obj, .stl, .ply, .usd/.usda and .bvh.
  Also: s.import_blend(path), s.import_glb(path), s.humanoid(path), s.link_asset(blend_path, name, make_override).
  Asset parts return ordinary Obj handles usable with materials, clearance, decals and colliders.

EXPORT:
  let _ = s.export_asset_ex("model.glb", baku.ExportOptions {
      animations: true,
      animation_mode: .Actions,
      vertex_colors: .Material,
      all_vertex_colors: true,
      draco: false,
      selected_only: false,
  })?
  s.export_asset(frame, path) writes by extension using defaults.
  ExportOptions carries selected_only, draco, animations, animation_mode, vertex_colors and
  all_vertex_colors. AnimationMode values: .Actions, .NlaTracks, .ActiveActions, .Scene.
  Vertex color layers COLOR_0, COLOR_1 and COLOR_2 export through vertex_colors; .Material
  writes the material-visible color, all_vertex_colors exports every stored layer.

CLI:
  ba asset.import --path hero.glb
  ba asset.export --path hero.glb --export_animations true --export_animation_mode ACTIONS

More: ba guide shape | materials | bake | snow | scene | all
"##;

const SNOW: &str = r##"snow — Blood native GPU MPM snow, porous snow-liquid coupling & snow maps

BUILD (declare after all solids are keyed; frame n matches film frame n):
  let idx = s.snow(baku.Snow {
      materials: [baku.snow_powder()],
      cell: 0.014,
      min: [-0.9, -0.6, -0.05], max: [0.9, 0.7, 1.1],
      last_frame: 48u32,
      solids: [
          baku.SnowSolid.plane_z(0.0).with_grip(0.6, 300.0),
          baku.SnowSolid.mesh(body).with_grip(0.35, 60.0),
      ],
      covers: [baku.SnowCover.on([ground, body], 0.09).within([-0.85, -0.55], [0.85, 0.65])],
      wind: .Some { value: baku.SnowWind { velocity: [0.8, 0.2, 0.0] } },
      fall: .Some { value: baku.SnowFall { flakes: 6000u32, accumulation: 1.0 } },
  })?
  Presets: baku.snow_powder(), baku.snow_packed(), baku.snow_slush(), baku.snow_crust().
  Solids: baku.SnowSolid.mesh(o).with_grip(friction,adhesion) | .deforming_mesh(o) | .actor(actor) | .plane_z(z) | .plane(point,normal) |
          .box(center,half_extents) | .sphere(center,r) | .capsule(a,b,r) |
          .cylinder(center,r,half_height); .with_shell(shell) adds a bonded crust.
  Stats: s.snow_stats(idx), s.snow_contact(idx, solid_idx), s.snow_vertex_contact(idx, solid_idx), s.snow_apply_contact(idx, frame) (writes snow_pack, snow_wet, snow_stain point attrs onto deforming/actor solids).
  Shared look (static terrain, banks & boughs):
    let snow_mat = s.snow_look()?   // or baku.snow_material(s); creates/reuses built-in "Snow.Look"
    let _ = ground.mat(snow_mat)?   // matches ba-snow-gpu seamlessly in one call
    Snow.Look glows with Random-Walk SSS down to the smallest crumb, breaks into coarser grain
    where it cracked, and glints from single ice facets that widen with view distance.
    Optional zero-default point attributes on static meshes: snow_stain (RGBA, or RGB w/ alpha 0
    + snow_stain_fac 0..1), snow_wet (0..1 darkening/roughness/coat), snow_grit (0..1 dirt + bump).
    For a separate editable copy with custom grain/sparkle: s.snow_material("Snow", 1.0, 0.03).
  Rendering & resolution (prevent muddy gray snow):
    Multi-bounce light: set s.render_settings(baku.RenderSettings { diffuse_bounces: 8, max_bounces: 12 })?
    (keep diffuse_bounces >= 8, max_bounces >= 10); low counts like 2 starve ~0.95-albedo snow crevices into dark gray mud.
    Cell resolution: use cell: 0.008..0.014 for close-up wading and footprints (0.006..0.008 for hero macro tracks/treads);
    coarse cell >= 0.020 produces chunky blobs in close-ups.
  Solved snow renders directly in s.render, render.frame, render.contact_sheet, render.sequence, farm renders, and reopened .blend saves (no per-frame snow_materialize needed). Omit cache for an automatic session .bsnow cache (saved to blendcache_<name>/snow on session.save), or set cache: "path" for an explicit shared folder; leave look alone for the built-in snow shader.

LAYERED DEEP SNOW, POWDER EJECTA & CLOTH/BOOT CLINGING:
  // Compacted sticky base (material 0) + dry powdery top (material 1); covers auto-stack
  // without double mass. Live boot/cloth/actor solids keep snow_pack/snow_wet/snow_stain
  // after lift (shedding only under vigorous shake); with_cling adds barycentric-bound
  // Snow.<idx>.Cling micro-clumps (1-6 mm, embedded) emitted as native BAPCLD02 points.
  let idx = s.snow(baku.Snow {
      materials: [baku.snow_packed(), baku.snow_powder()],
      cell: 0.014, min: [-0.9, -0.6, -0.05], max: [0.9, 0.7, 1.1], last_frame: 48u32,
      solids: [
          baku.SnowSolid.plane_z(0.0).with_grip(0.6, 300.0),
          baku.SnowSolid.deforming_mesh(boot).with_grip(0.65, 260.0).with_cling(1.0),
          baku.SnowSolid.actor(a).with_cling(1.0),
      ],
      covers: [
          baku.SnowCover.on([ground], 0.20).material(0u32).feather(0.15),
          baku.SnowCover.on([ground], 0.14).material(1u32).feather(0.15),
      ],
      powder: .Some { value: baku.SnowPowder {} },
  })?
  let snow_mat = s.snow_look()?
  s.snow_apply_contact(idx, frame)?  // per-frame feedback; saved .bsnow replays automatically on .blend reopen
  // Contact targets and s.snow_apply_contact automatically frost, dampen, and stain any object's material via Baku's universal contact shader (no custom shader hook required in extensions or scripts).
  // The snow holds to the cloth through the snow_rest attribute (rest position + crease depth), so it gathers in folds and never swims.

SNOW-LIQUID COUPLING (two-way GPU, auto-enabled when snow and liquid overlap):
  s.couple_snow_liquid(true)?
  s.snow_liquid_coupling(baku.SnowLiquidCoupling { momentum_transfer: 1.2, wet_rate: 3.5,
      melt_rate: 1.0, porosity_drag: 12.0, stain_absorption: 9.0, stain_wicking: 0.2,
      liquid_temp_c: 37.0 })?
  Infiltration uses Darcy-Richards permeability; Stefan enthalpy melts warm liquid into 0 C
  meltwater, refreezes sub-zero liquid into snow_glaze, darkens wet snow (snow_state.b) and
  stains pigmented liquid (snow_stain) — all rendered automatically by Snow.Look with zero
  custom shader hacks or fake stain masks. Disable with s.couple_snow_liquid(false)?.

MATERIALIZE & BAKE MAPS:
  let mesh = s.snow_materialize(idx, frame, "SnowMesh")?
  let maps = s.snow_bake_maps(idx, frame, baku.SnowBakeOptions {
      output_dir: "maps", maps: ["height", "normal", "delta", "stain", "soak"],
      format: .Exr32, width: 1024, height: 1024,
      normal_space: .Tangent, target: "", margin_px: 4,
  })?
  Maps: height, normal, delta, stain, soak. target selects an object or "" for the snow surface.
  CLI: ba bake.snow bakes porous-snow maps (formats and fields: ba describe bake.snow --full).

More: ba guide bake | fluid | assets | scene | all
"##;

const FLUID: &str = r##"fluid — Blood native GPU APIC/FLIP liquids, smoke, rain & Beer-Lambert optics

LIQUID JET / BLOOD JET (leave material: .None for automatic multi-node Beer-Lambert optics):
  let jet = baku.Fluid {
      look: baku.liquid(.ArterialBlood),
      origin: [0.0, 0.0, 0.26], velocity: [2.7, 0.0, 3.0], radius: 0.073, last: 13,
      min: [-1.0, -1.0, -0.25], max: [2.0, 1.0, 1.75], grid: [192, 128, 128],
      colliders: [baku.FluidCollider.mesh(plate, true),
                  baku.FluidCollider.box([0.0, 0.0, -0.08], [1.9, 1.1, 0.08], true)],
      shear: baku.AirShear { rate: 170.0, weber: 1.5, eject: 0.32 },
  }
  s.jet(jet)?
  s.blood_jet(jet)?
  Presets: baku.liquid(.Water|.ArterialBlood|.ThickBlood|.Honey|.Oil|.Milk|.Slime|.Ooze|.Mercury);
  a custom look is baku.BeerLambert { ... } in look.optics. Fluid preset names also accept
  "water", "blood", "thick_blood", "slime", "goo", "honey", "oil", "milk", "mercury".
  Multi-emitter: s.liquid(baku.Fluid { emitters: [baku.FluidEmitter.jet(origin, velocity, radius, first, last)],
      colliders: [baku.FluidCollider.mesh(obj, true).with_adhesion(24.0)] })?; emitters also offer
      .box, .sphere, .cylinder, .mesh, .mesh_surface, .crown_ring and .wall_splat.
  Leave material: .None; presets build the complete Beer-Lambert shader graph (with camera-ray-gated
  Random-Walk SSS on turbid presets). Never fake fluids with static primitive spheres/meshes.
  Snow interaction: overlapping s.liquid() and s.snow() auto-couple two-way on GPU (wetting, melting,
  refreezing, and snow_stain wicking rendered directly by Snow.Look); tune via
  s.couple_snow_liquid(true) / s.snow_liquid_coupling(baku.SnowLiquidCoupling { ... }) (ba guide snow).
  Register colliders explicitly; .mesh(obj, sticky) freezes its world pose, while .deforming_mesh(obj) and .actor(actor) (with .with_sticky/.with_adhesion/.with_last_frame) follow per-frame deformation with exact substep surface velocity. Frame 0 is initial state.

RAIN, RECEIVERS & GLASS (leave material: .None; receivers are native layers):
  s.blood_rain(baku.Rain {
      drops: 12000, wind: [-0.9, 0.15], shutter_angle: 145.0,
      optics: .Some { value: baku.RainOptics { width: 2.65, opacity: 0.9, glint: 21.0 } },
      pool: .Some { value: baku.Puddle { center: [0.2, -0.4], radius: [0.84, 0.45], z: 0.001 } },
  })?
  s.rain(baku.Rain { ... })?
  Receivers: pool/puddle (road_z, depth_mm, wet rim, preroll; also "blood_pool", "asphalt_puddle"),
  shallow_water (grid, origin_xy, size_xy, depth, surface_z), thin_film (wall runoff) and
  surface_drops (glass_rain, blood_on_glass, oil_beads; pane origin/tangents/count/sliding).
  Use puddle instead of shallow_water and surface_drops instead of thin_film per field.

SMOKE, FIRE & REPLAY:
  s.vdb_smoke(baku.VdbSmoke { ... })?            // smoke.save_vdb(path, frame)?
  s.smoke_ex(baku.SmokeEx { ... }, [emitters], [collider_ids])?
  s.sequence("take", .None)?                      // replay recorded liquid/spray frames
  CLI: ba fluid solve --scene rain --frames 8 --out-dir /tmp/rain-cache; ba fluid presets.
  See ba describe fluid.solve --full for raw physics/optics fields and receiver recipes.

More: ba guide snow | scene | bake | qa | all
"##;

const RIG: &str = r##"rig — Blood skeletal rigging, humanoid staging, armature pose & IK

STAGE REAL CHARACTERS (never build humans or tailored garments from primitives):
  Check installed extensions first: run `ba guide --list` and `ba guide <extension-id>` for any
  installed character or actor extension's own live workflow.
  For a pre-authored rigged .blend or .glb asset:
  1. Ensure visible meshes, active UVs, materials, skin weights and the bound armature; keep props
     separate.
  2. Load it:
     let actor = s.humanoid("rigged/hero.glb")?.at(0.0, 0.2, 0.0)?.rot(0.0, 0.0, 0.0)?
     let boot = actor.asset.part("Boot.L")?
  3. Pose and animate:
     actor.motion("walk.bmot", 0)?
     actor.pose("clavicle_l", 0.1, 0.0, -0.2)?
  Humanoid.pose takes local bone angles in radians; a static pose overrides that joint's motion.
  .motion(path, start) reads matching-name BMOT rotations and root displacement relative to the
  first sample. Match clip and film fps (one clip sample advances per frame). Retarget other
  skeletons before import. Local blend actions sample at the film frame.

DIRECT ARMATURE POSE & IK (needs Baku, BakuExt):
  let rig = s.object("HeroRig")?
  s.armature_set_bone_pose(rig, "upper_arm_l", 12, [0.0, 0.0, 0.3826834, 0.9238795])?
  s.armature_set_bone_pose_loc(rig, "root", 12, [0.0, 0.0, 0.0, 1.0], [0.0, 0.4, 0.0])?
  s.solve_fullbody_ik(rig, 12, "hand_r", 3, [0.65, -0.25, 0.95], 24)?
  Bone poses are quaternion xyzw per frame; IK solves the chain ending at end_bone (chain_len
  bones, max iterations) to target_xyz.

ASSET INTEROP:
  let prop = s.import_asset("rigged/prop.fbx")?
  let grip = prop.part("Handle")?
  See ba guide assets for s.import_blend, s.import_glb, s.link_asset and s.export_asset_ex.
  Keep the prop separate from the character mesh; check hand, foot and garment contact with
  s.clearance(hand, prop) and s.overlaps([...]) from two views before rendering.

More: ba guide assets | scene | qa | all
"##;

const SCENE: &str = r##"scene — Blood scene hierarchy, continuous multi-camera shots, animation, physics, lighting & rendering

ONE CONTINUOUS SCENE PER BEAT (multi-camera cuts & spatial continuity):
  // Keep connected cuts on one shared scene & timeline; switch angles cleanly with `s.shot`:
  s.shot(baku.Shot { frame: 0u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5) })?
  s.shot(baku.Shot { frame: 12u32, name: "Close", camera: baku.camera(75.0).at(1.2, -2.6, 1.0).look_at(0.2, 0.0, 0.5) })?
  // Each cut gets its own dedicated camera bound to its timeline marker (frames 0..11 render Wide,
  // frames 12+ render Close); chain `.glide()` on the next shot for smooth camera movement.
  // Link shared heroes/sets via `s.link_asset("assets/hero.blend", "Hero", true)?` (`ba guide assets`).

HIERARCHY & COLLECTIONS
  s.collection(name), s.collections(), s.find_collection(name), c.objects(), c.all_objects()
  o.parent(p), o.unparent(), o.parent_obj(), o.children(), o.duplicate(name), o.instance(name),
  o.delete(), o.hide(), o.show(), o.is_hidden()

ANIMATION (frames are absolute integers from zero; keys interpolate and hold endpoints):
  s.frame(f), s.current_frame(), s.frame_range(start, end), s.fps(24)
  o.key_loc(frame,x,y,z), o.key_rot(frame,rx,ry,rz), o.key_scale(frame,sx,sy,sz),
  o.key_shape_key_named(name, frame, value), o.interp(channel, .Linear|.Bezier|.Step)
    (channel 0 all, 1 location, 2 rotation, 3 scale, 4 shape keys)
  Light keys: light.key_energy/key_color/key_temperature/key_spread/interp
  Camera keys: s.camera_key_loc/target/lens/dof, s.camera_shutter, s.camera_interp
  Shape keys: let lift = o.shape_key("Lift", xyz)?; lift.set(0.5)?; lift.key(12, 1.0)?
  Shots & beats: s.shot(baku.Shot { frame, name, camera })?, s.beat(baku.Beat { frame, name })?
  Camera: camera(lens_mm).at(eye).look_at(target).dof(focus_m, fstop).exposure(dur).interval(a,b).glide()
  A static transform write sets the pose and is overridden on frames carrying keys; call s.frame(f)?
  before measuring animated geometry.

CAMERAS, LIGHTING & WORLD
  s.add_camera(name, cam), s.camera(name), s.active_camera(), s.cameras(), s.camera_ex(baku.CameraEx { ... })
  s.sky(r,g,b), s.atmosphere(elev,rot,aerosol,strength), s.hdri(path,strength,rot)
  s.world_fog(baku.WorldFog { ... }), s.world_sky(baku.WorldSky { ... }), s.world_hdri(path,strength,rot,tint)
  s.light(baku.area(watts, side).at(x,y,z).look_at(tx,ty,tz).temperature(k))?
  s.light(baku.point(watts, radius)) | baku.sun(irradiance, angle) | baku.spot(watts, angle, blend)
  LightHandle: .at, .look_at, .energy, .color, .temperature, .spread, .shadow,
    .ray_visibility(mask), .hide_from_camera(), .show_in_camera(), .key_energy, .key_color
  Ray bits: RAY_CAMERA 1, RAY_DIFFUSE 2, RAY_GLOSSY 4, RAY_TRANSMISSION 8, RAY_VOLUME 16,
    RAY_SHADOW 32, RAY_ALL 63.
  s.color_config(baku.ColorConfig { view_transform: "AgX", look: "", exposure: 0.0, gamma: 1.0 })
      // curves: .Some(baku.CurveMapping { tone: "FILMLIKE", combined: [baku.CurvePoint { x: 0.0, y: 0.0 }, ...] })
      // Blender's "Use Curves": on scene-linear colour, before exposure and view

GPU PHYSICS (native in ba run / program.run):
  rigid:  let bodies: [baku.Body; 2] = [floor.body(0,[2.0,2.0,0.05],0.0), ball.body(1,[0.2,0.0,0.0],0.5)]
          s.rigid(baku.Rigid { frames: 48 }, bodies)?
  cloth:  flag.cloth(baku.Cloth { frames: 48, wind: [0.0,-3.0,0.0] }, pins, [floor.id, ball.id])?
          pin weight per point; presets 0-6 cotton twill, denim, wool coat, silk, leather, jersey, linen.
  soft:   o.soft_body(baku.Cloth { frames: 48 }, baku.SoftBody { resolution: 8, material: 4 }, pins, ids)?
          presets 0-5 flesh, muscle, foam, silicone, jelly, firm rubber.
  hair:   s.curves("Line", material, xyz, radii, offsets)?; strands.hair(baku.Hair { ... }, spheres)?
          strands.hair_groom(baku.HairGroom { frames: 48, ... }, skin_id_or_NO_SKIN_MESH, spheres, capsules, col_ids)?
          let st = strands.hair_settle(baku.HairGroom { settle_steps: 120, ... }, skin_id, spheres, capsules, col_ids)?
          let fur = strands.fur_children(skin.id, mat, "Fur", [baku.FurLayer { kind: baku.FUR_UNDERCOAT, count: 50000 }], [], [])?
  fields: s.force_field(baku.ForceField { ... })?; s.clear_force_fields()?
  Fluid, rain, smoke and snow: ba guide fluid | snow.

BULK INSTANCING & POINT CLOUDS
  // Obj: o.instances_trs, o.instances, o.instances_at, o.instances_quat, o.instance_velocities;
  // Scene: s.point_cloud; Obj: o.point_velocities, o.point_colors, o.point_random.
  let rocks = rock.instances_trs("Rocks", positions, rotations, scales)?  // [] means identity/unit
  let _ = rock.instances("RocksMat", transforms_3x4)?  // packed row-major 3x4 affine transforms
  let _ = rock.instances_at("RocksAt", positions)?
  let _ = rock.instances_quat("RocksQuat", positions, quats_xyzw, scales)?
  let _ = rocks.instance_velocities(vels)?.instance_colors(rgba)?.instance_ids(ids)?
  let _ = s.point_cloud("Dust", positions, radii)?
      .point_velocities(vels)?.point_colors(rgba)?.point_random(values)?
  // Native BAINST01 instancing and BAPCLD02 point clouds: GPU culling + per-point velocity
  // motion blur in Cycles.

RENDERING & FAST BLOCKING
  // Block framing & cuts in seconds with WORKBENCH, then switch engine to "CYCLES" for final:
  let block = baku.Film { width: 640, height: 360, samples: 1, engine: "WORKBENCH", device: "AUTO" }
  s.render(block, "workbench.png", 11)?
  let film = baku.Film { width: 960, height: 540, samples: 32, device: "GPU", shutter: 0.0, denoise: true }
  s.render(film, "hero.png", frame)?
  s.render_exr(film, frame, baku.ExrOptions { denoise: true }, "out.exr")?
  // BKU1 0x10 RenderFrame / 0x1a RenderSequence: engine 2 = BLENDER_WORKBENCH, 3 = WIREFRAME.
  s.render_settings(baku.RenderSettings { glossy_bounces: 48, max_bounces: 64 })?  // bounces, clamps,
      // adaptive threshold, denoise prefilter; part of the scene. Film.settings: one render only
  s.contact_sheet(film, "sheet.png", baku.ContactSheet { frames: [0, 6, 12], columns: 3 })?
  s.views("four_angles", film, "scale.png", baku.Views { rulers: true, targets: [pedestal] })?
  s.render_sequence(film, "frames/", baku.SequenceOptions { start_frame: 1, end_frame: 48 })?
  s.render_video(film, "out.mp4", baku.RenderVideoOptions { start_frame: 1, end_frame: 48,
      preset: baku.BA_VIDEO_PREVIEW, denoise: true })?
  s.beats(film, "out_beats/", [baku.BeatMark { label: "impact", frame: 6 }], baku.BeatsOptions { ... })?
  s.render_aovs(film, frame, "beauty,normal,depth,albedo", "check.exr")?  // AO/clay overrides too
  // Render receipts already include a model-sized preview.path (<= 1568 px); resize any file with:
  //   ba image resize in.png out.jpg --model   # or --max-edge N | --width W --height H
  s.save_blend_current("shot.blend")?, s.save_blend("frame.blend", frame)?, s.open_native("scene.blend")

More: ba guide shape | materials | shaders | bake | assets | snow | fluid | rig | qa | all
"##;

const QA: &str = r##"qa — Blood inline QA, clearance, contact sheets & error codes

INLINE QA INSIDE BLOOD PROGRAMS:
  s.lint()?                               // validates scene export before save/render
  s.clearance(a, b)                       // signed clearance report (metres)
  baku.clearance(a, b)                    // fast AABB signed distance in metres
  baku.clearance_exact(a, b)?             // welded-BVH surface distance and witnesses
  s.overlaps([a, b])?                     // mesh intersections, excluding mere touch
  let segs = o.section(origin, normal)?   // world-space slice segments
  baku.image_stats("after.png")?          // mean/min/max/std luma, clipped_pct, is_blank
  baku.visual_diff("before.png", "after.png", "diff.png")?
  baku.is_blank("frame.png")?
  Framing: s.camera_fit(targets, film, azimuth, elevation, fill, lens)?, cam.project(film, xyz)?,
  cam.unproject(film, xyd)?; s.frame(f)? selects the sample frame before measuring.

CLI & MCP CHECKS (same params/results as commands):
  ba lint --frames 1:48 --step 2 --near-gap-mm 5 --save-baseline before.json
  ba spatial.clearance --a Foot --b Floor --frame 12
  ba spatial.section --object Pipe --axis z --value 1
  ba scene.inspect --type_filter MESH --name_prefix Hero
  ba scene.validate ; ba scene.overlaps --objects A,B --exact true
  ba camera.fit --points '[...]' --reference target.png --render last.png
  ba render.contact_sheet --path check.png --cols 2 --preset workbench --views '[...]'
  ba image stats frame.png --box 0,0,399,299 --luma-above 200
  ba image diff A.png B.png ; ba image diff --sequence 'frame_*.exr'
  ba image resize in.png out.jpg --model   # or --max-edge 640 | --width W --height H (PNG/JPEG/EXR)
  Note: render receipts already include a model-sized preview.path (<= 1568 px long edge).
  MCP: ba_describe {command:"spatial.clearance", full:true}; ba_exec {command, params}.
  Advisory JSON only: no render depends on lint; --fail-on error|warning makes findings exit 6.
  Contact thresholds: < -0.0005 intersecting | <= 0.0005 contact | <= 0.005 near | else clear.
  Thresholds use metres; clearance measures surfaces, not whole-body bounding boxes.

ERROR CODES (single-line diagnostics with got, help and copy-pasteable fix):
  BA1xx  Lookdev/Material (BA101 color, BA102 preset, BA103 material key, BA104 range, BA105 image path)
  BA2xx  Scene/Identity/Camera (BA201 duplicate name, BA202 missing part, BA203 anchor, BA204 empty scene,
         BA205 frame/camera)
  BA3xx  Geometry/Ops (BA301 op/key, BA302 dim/count/axis, BA303 empty boolean, BA304 bevel radius,
         BA305 degenerate/solid, BA306 edge mask, BA307 face selector, BA308 disjoint cut)
  BA4xx  CLI/Discovery/Worker (BA401 guide topic, BA402 native strict violation, BA403 missing worker,
         BA404 view preset)
  BA5xx  QA warnings (BA501 floating, BA502 intersecting, BA504 open/non-watertight mesh, BA505 scale,
         BA506 zero lights)
  First difference: inspect error.details.first_difference (kind, name, section, block) and run scene.validate.
  Compositor search cue: compositing_node_group; see ba search compositor.

More: ba guide scene | bake | assets | snow | fluid | all
"##;

const EDIT: &str = r##"edit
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
"##;

const RUN: &str = r##"run — single-command Blood 0.0.26 workflow
Usage: ba run <program.blood | dir/ | -> [options] [-- key=val ...]
  Compiles Blood 0.0.26 source into a cached plugin, executes `pub fn run(s: baku.Scene)`
  atomically (with rollback on error), appends inline QA, and optionally renders/exports.
  Pass `--session NAME` to keep the scene and Cycles worker warm; save with
  `ba --session NAME session.save --path shot.blend` and stop with `ba --session NAME session.shutdown`.
  For Blood language and stdlib syntax, load the `blood` skill (or run `blood guide`).

  Stdin (`-`) & warm in-place edits:
    Pass `-` to read a Blood snippet from stdin and mutate the open `--session NAME` scene
    in place (e.g. `ba run - --session s01 --preset workbench --render check.png <<'EOF' ... EOF`).
    Existing objects, materials, lights, cameras, and live sims stay intact unless `--reset` is passed.

  Multi-file local modules:
    Pass `ba run shot/main.blood` or `ba run ./shot/` to compile sibling `.blood` files
    (e.g. `lib.blood`, `robot.blood`, `scene.blood`) together automatically into one
    shared module scope — call sibling functions directly.
    All local `.blood` files are hashed so editing any module recompiles cleanly.

  Typed CLI arguments (zero recompile on parameter tweaks):
    Pass `-- beat=2 spp=96 out=b2`, `-- --beat 2`, or repeatable `--arg key=val`.
    Args are excluded from the compiled artifact hash (instant cache hit).
    Read in Blood: `baku.arg("k")`, `baku.arg_str("k", "d")`, `baku.arg_u32("k", 1u32)`,
    `baku.arg_i32("k", 0)`, `baku.arg_f32("k", 1.0)`, `baku.arg_bool("k", false)`.

  Flags:
    --session NAME           Use a persistent warm session (default: ephemeral in-process run)
    --reset                  Reset the warm session's scene before running (one session, many scenes)
    --arg KEY=VAL            Pass a runtime argument to the script (repeatable; or after `--`)
    --in FILE                Import .blend/.glb/.gltf asset inside the transaction (repeatable)
    --root DIR               Working directory for relative asset/output paths (default: .)
    --preview                Fast 400x400 @ 8 spp render (requires --render; composes with --preset)
    --preset NAME            Fast preview: workbench | wireframe (with --provider: cloud GPU preset name)
    --render FILE.png        Render still (or contact sheet when combined with --views)
    --views PRESET           four_angles | six_angles | orbit | ortho3 | turntable
    --rulers                 Overlay orthographic meter rulers on --views contact sheets
    --at / --frame N         Target frame integer (e.g. 6 or f6) for --render / --views
    --target NAME            Restrict --views framing to named object (repeatable)
    --size WxH               Render resolution (default 960x960)
    --spp N                  Samples per pixel (default 32)
    --device GPU|CPU         Render device (AUTO, CPU, GPU, OPTIX, METAL; default CPU, or AUTO with --preset)
    --denoise / --no-denoise Enable/disable OpenImageDenoise (default: ON for post-render)
    --out FILE.glb           Export binary glTF
    --save FILE.blend        Save .blend snapshot
    --frames N --out-dir DIR Render frames 1..N sequence into DIR (--frame-size WxH --frame-spp N)
    --frame_start A --frame_end B  Explicit frame range (also --out_dir, --width, --height, --samples, --file_format, --film_transparent)
    --provider NAME --preset P --count N --cloud-only
                             Compile & solve on a cloud pod, seed bakes pod-to-pod in the DC, return frames + CAS hashes
    --worker W | --remote-run  Compile & solve on a targeted or idle paired worker
    --pull-scene FILE.blend  Explicitly download the baked remote .blend (+ BASIM001) to Home
    --ext-source ID=URL|PATH Share an extension source with the run (repeatable; or --bake-actors).
                             Supports ID@TARGET=..., #sha256=64hex, #blake3=64hex, .baext, .tar.zst,
                             .tar.gz, .tar, .git, and $BAKU_EXT_REGISTRY_URL. URL sources are fetched
                             directly by one worker pod per target triple (0 bytes through Home), compiled
                             natively on-pod via Blood when source-only, and fanned out P2P to sibling pods.
                             Local extension dirs/assets upload once from Home and share via BLAKE3 P2P.
    --no-qa                  Omit inline QA from output

  Cloud-only in-DC build, bake & render (see `ba guide farm` for provider setup & options):
    ba run scene.blood --provider studio --preset rtx5090,rtx4090,l40s --count 4 --cloud-only --frame_start 1 --frame_end 48 --out_dir frames
    ba run scene.blood --session s01 --provider studio --preset rtx5090,rtx4090,l40s --cloud-only --keep-warm 10m
    ba run - --session s01 --provider studio --cloud-only <<'EOF' ... EOF
    ba --session s01 render.sequence --provider studio --count 4 --cloud-only --out_dir frames

  Native video & contact sheets (ba edit):
    ba edit conform --project . --images "frames/*.png" --fps 24 --size 1280x720 --audio mix.wav --fade-out-ms 25 --lufs -16 --out cut.mp4
    ba edit sheet --project . --images "frames/*.png" --cols 3 --labels --out sheet.png
    ba edit build --project . --out cut.mp4
    --images accepts a glob or directory; on sheet, omit --images to tile project frames.

Examples:
  ba run scene.blood --preset workbench --render out.png
  ba run scene.blood --preset wireframe --preview --render wire.png
  ba run scene.blood --preset workbench --frames 12 --out-dir frames --device CPU
  ba run scene.blood --preview --render check.png --device GPU
  ba run ./shot/ -- beat=2 spp=96 frames=32,33 out=b2
  ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --spp 16 --device GPU
  ba run scene.blood --render final.png --spp 32 --size 960x960 --out model.glb --device GPU
  ba run --session desk relight.blood --render edited.png --frames 4 --out-dir frames --device GPU
  ba bake --object Hero --path lm.exr --type DIFFUSE --pass-filter DIRECT,INDIRECT --uv-map Lightmap --resolution 2048 --samples 192 --margin 6 --device GPU
  ba bake.snow --snow-index 0 --frame 12 --output-dir maps --format exr32 --width 1024 --height 1024
  ba asset.import --path hero.glb
  ba asset.export --path hero.glb --export_animations true --export_animation_mode ACTIONS
"##;

const FARM: &str = r##"farm — built-in LAN & Cloud render farm (single-upload P2P scenes & extensions)

Always use Baku's farm to render on another machine. Never copy scenes over SSH or build custom render queues.

2-MACHINE LAN SETUP (pair & verify)
  1. On the worker machine, print its 64-hex public ID (stderr) and wait for a ticket:
       ba worker join              # hidden TTY prompt; re-running when paired resumes the pinned home
       ba worker join -            # non-interactive: reads one ticket line from a private stdin pipe
     Never put a ticket in argv or logs. (To read only the ID non-interactively, pipe empty stdin and read stderr.)
  2. On the home machine, authorize a session (starts the home broker if needed; prints one ticket line to stdout):
       ba --session NAME worker host <worker-id>
     Paste or pipe that ticket into the worker's `ba worker join` / `ba worker join -`.
     If the worker is already trusted, stdout is empty (no new ticket needed).
  3. Verify pairing and lanes (idle = ready) on home:
       ba status                   # works without a running session; or: ba --session NAME status (once NAME is started)
  Roles & grants:
  - One installation can be BOTH home AND worker simultaneously (the second role lives in
    <config>/<role> with its own identity, lock, and admin socket, sharing GPU-slot admission).
    To isolate separate test installs on one host, set BAKU_RUNTIME_DIR, BAKU_STATE_DIR, and
    XDG_CONFIG_HOME (share BAKU_GPU_SLOT_PREFIX if both use the same GPU).
  - Grants are per session and survive session shutdown: run `ba --session NAME worker host <worker-id>`
    for each session name.
  - Remove access (revoking the last grant stops the broker and automatically revokes/stops a connected
    worker; run revoke on the worker with the 64-hex `home <id>` from pairing stderr only if disconnected):
       ba --session NAME worker unhost <worker-id>
       ba worker revoke <id>       # 64-hex worker/home ID or 32-hex invite ID

WHICH RENDER COMMANDS USE THE FARM
  - `ba render.sequence`      Dispatches Cycles frames across LAN, Cloud, or Mixed automatically
                              (paired LAN workers need no extra flags).
  - `ba render.contact_sheet` Dispatches missing tiles across paired LAN workers.
  - `ba render.frame`         Local by default; pass --worker <NAME|ID> or --farm for a remote Cycles PNG/OPEN_EXR still.
  Single frame on a remote LAN worker:
    ba --session NAME render.frame --frame N --worker <NAME|ID> --path out.png --engine CYCLES --device GPU
    ba --session NAME render.sequence --frames N --worker <NAME|ID> --out_dir DIR --engine CYCLES --device GPU
  Distributed LAN sequence (pass --device GPU; scenes default to CPU when scene.cycles.device is CPU; chunks auto-size adaptively):
    ba --session NAME render.sequence --frame_start 1 --frame_end 48 --out_dir frames --engine CYCLES --device GPU
  Pinning & calibration:
    --worker <hostname|label|8+hex-id|home|local>   pin every frame to one worker (no fallback; waits if busy and retries on local_priority)
    --no-wait                                       fail immediately with worker_busy / local_priority instead of waiting in line
    --farm-calibration default|strict|off           mixed-profile check on first frame (default: mean<=2, p99.99<=32; strict: max<=32; off: skip)
  Linked assets: set BAKU_FARM_ASSET_ROOT to the project directory before starting ba to share // libraries.

CLOUD & MIXED RENDERS (local CLI only)
  Enable {"relay":true} in XDG_CONFIG_HOME/baku/farm-policy.json (default ~/.config/baku/farm-policy.json)
  before starting the home broker (isolated single-host tests: {"loopback":true}).
  Providers:
    ba farm provider list | show NAME | set-image NAME IMAGE | rm NAME
    ba farm provider preset NAME PRESET [FILE] [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--volume-id ID --volume-mount PATH]
    ba farm provider add NAME (--builtin runpod|shadeform|huggingface | --file FILE --origin HTTPS_ORIGIN) \
      --api-key-env BAKU_NAME_API_KEY --image REPO/IMAGE(:TAG|@sha256:DIGEST) \
      [--funding-project PROJECT] [--funding-cap-usd USD] [--namespace NAME] \
      [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--volume-id ID --volume-mount PATH] \
      [--max-instances N --max-usd-per-hour USD --max-total-usd USD --idle-shutdown-s S --max-lifetime-s S]
  Pool lifecycle & status (ordered GPU preset fallback: `--preset rtx5090,rtx4090,l40s`, or omit for provider default):
    ba farm up --provider NAME [--preset rtx5090,rtx4090,l40s] --count N [--image IMAGE] [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--ext-source ID=PATH|URL] [--require-extensions] [--keep-warm 10m] [--max-usd USD] [--dry-run]
    ba farm status --provider NAME
    ba farm reconcile --provider NAME
    ba farm down --provider NAME
  In-DC cloud-only build, bake & render (default whenever --cloud-only is set):
    Uploads only the Blood script/dir, referenced inputs, and extensions once to Pod 0.
    Pod 0 compiles and solves GPU physics inside the datacenter, shares the sealed .blend +
    BASIM001 bake directly to Pods 1..N-1 over DC P2P (or --cloud-volume shared CAS), and
    returns only rendered frames, stdout, and CAS hashes to Home. Pass --pull-scene FILE.blend
    to download the baked scene to Home.
    One-shot (build + bake + parallel render):
      ba run scene.blood --provider studio --preset rtx5090,rtx4090,l40s --count 4 --cloud-only \
        --frame_start 1 --frame_end 48 --samples 64 --out_dir frames [--pull-scene baked.blend]
    Two-step warm session (pin in-DC CAS manifest, edit in place, render across N pods):
      ba run scene.blood --session s01 --provider studio --preset rtx5090,rtx4090,l40s --cloud-only --keep-warm 10m
      ba run - --session s01 --provider studio --cloud-only <<'EOF' ... EOF
      ba --session s01 render.sequence --provider studio --count 4 --cloud-only --out_dir frames
      ba --session s01 render.frame --provider studio --cloud-only --frame 12 --path f12.png
    Mixed/LAN runs build on Home by default; pass --worker <NAME|ID> or --remote-run to build on a worker.
  Render an existing session (mixed LAN + cloud by default; --cloud-only skips home/LAN; foreground only, no --worker):
    ba render.sequence --provider NAME [--preset rtx5090,rtx4090,l40s] --count N [--cloud-image IMAGE] [--cloud-only] [--force-cloud] \
      [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--ext-source ID=PATH|URL] \
      [--require-extensions | --bake-actors] [--keep-warm 10m] [--max-usd USD] [--dry-run] --out_dir DIR
  Paired LAN peers (zero secret copying):
    Configure providers and BAKU_*_API_KEY once on Home (before starting the Home broker).
    Paired LAN peers hold no API keys or provider configs: `ba farm provider list [--remote]` discovers
    Home's non-secret catalog, and `ba render.sequence --provider NAME ...` forwards through Home's
    single unified ledger (so `ba farm provider set-image` on Home applies to every peer at once).
  Manual disposable worker:
    ba [--session NAME] worker invite [--lifetime SECONDS]   # ticket on private stdout pipe; 32-hex ID on stderr for --invite
    ba worker join --token --ephemeral                       # reads BAKU_JOIN_TOKEN or private stdin pipe

AUTOMATIC SINGLE-UPLOAD + P2P EXTENSION SHARING
  Scenes, caches, local extensions, and required native v2 extensions upload at most once from Home
  and distribute P2P across workers. Saved .blend files carry self-describing extension provenance
  verified at farm preflight.
    ba farm ext add ID --source PATH|URL [--target TRIPLE|source] [--sha256 HEX] [--blake3 HEX]
    ba farm ext list
    ba farm ext rm ID [--target TRIPLE|source]
  URL extension sources (.baext, .tar, .tar.gz, .tar.zst, .git) are fetched directly by ONE worker
  pod per target triple (0 bytes through Home), verified against optional #sha256=/--sha256 or
  #blake3=/--blake3 (64 ASCII hex chars; --sha256/--blake3 require an http:// or https:// --source),
  compiled natively with Blood on the pod when source-only, and fanned out pod-to-pod via P2P to all
  sibling pods. $BAKU_EXT_REGISTRY_URL is also consulted for automatic resolution.
  Per-run override: repeatable `--ext-source <id>=https://.../ext.tar.zst#sha256=<64hex>` (or local
  PATH) on `ba run --cloud-only`, `ba farm up`, and `ba render.sequence`; also `<id>@<target>=...`
  and `#blake3=<64hex>`.
  Local --ext-source directories and shared project assets in `ba run --cloud-only` are chunked on
  file boundaries and uploaded at most once from Home; subsequent or parallel shots on other pods
  (including separate `--session s1` / `--session s2` sharing the default BAKU_RUNTIME_DIR Home
  broker) pull cached BLAKE3 chunks pod-to-pod via P2P. Keep BAKU_RUNTIME_DIR shared (the default)
  across `--session s1` and `--session s2` so they share the singleton Home broker, remote extension
  cache, and pod-to-pod CAS pool.
  Multi-cluster locality: set BAKU_CLUSTER_ID (e.g. lan, cloud:runpod:us-east, cloud:voyager:eu-west,
  or BAKU_CLOUD_PROVIDER + BAKU_CLOUD_REGION) or "cluster_id" in farm-policy.json for hierarchical
  fan-out (intra-cluster first, DC-to-DC via one gateway per cluster second, at most 1x upload from
  Home's WAN). Dynamic CAS budget: workers size their chunk cache to min(70% of available disk,
  disk - 4 GiB headroom) with no fixed 32 GiB cap; override with cache_budget_gb in farm-policy.json
  or BAKU_FARM_CACHE_GB.
  --require-extensions (default) requires live native v2 extensions on workers; --bake-actors opts into baking evaluated actor geometry instead.
  BA_EXTENSIONS_DIR is read only when a session starts; start or restart a named session to load a different extension build.

More: ba farm --help | ba worker --help | ba describe render.sequence --full | ba guide scene | all
"##;

fn edit_section() -> String {
    ba_spec::guide::core()
        .trim()
        .split("\n\n")
        .find(|block| block.starts_with("edit\n"))
        .map(|block| format!("{block}\n"))
        .unwrap_or_else(|| EDIT.to_owned())
}

pub const SECTION_NAMES: &[&str] = &[
    "run",
    "edit",
    "shape",
    "materials",
    "shaders",
    "bake",
    "assets",
    "snow",
    "fluid",
    "rig",
    "scene",
    "qa",
    "farm",
    "all",
];

pub fn manifest() -> &'static str {
    MANIFEST
}

pub fn discover_extension_guides() -> Vec<ba_ext::native_v2::ExtensionGuide> {
    let cwd = std::env::current_dir().ok();
    ba_ext::native_v2::discover_guides(&[], cwd.as_deref())
}

pub fn format_extension_guides(guides: &[ba_ext::native_v2::ExtensionGuide]) -> String {
    if guides.is_empty() {
        return String::new();
    }
    let width = guides.iter().map(|g| g.id.len()).max().unwrap_or(0);
    let mut out = String::from("Installed extension guides:\n");
    for g in guides {
        if g.summary.is_empty() {
            out.push_str(&format!("  {:<width$}  (ba guide {})\n", g.id, g.id));
        } else {
            out.push_str(&format!(
                "  {:<width$}  {} (ba guide {})\n",
                g.id, g.summary, g.id
            ));
        }
    }
    out
}

pub fn extension_guides_section() -> String {
    format_extension_guides(&discover_extension_guides())
}

/// Render an installed extension's root `GUIDE.md`, appending a 1-line footer
/// listing available sub-topics when `guides/*.md` (or `##` sections) exist.
pub fn render_extension_guide(
    guide: &ba_ext::native_v2::ExtensionGuide,
) -> Result<String, std::io::Error> {
    let body = std::fs::read_to_string(&guide.path)?;
    let mut out = format!("Extension directory: {}\n\n{body}", guide.root_dir.display());
    let topics = ba_ext::native_v2::guide_topic_names(guide, &body);
    if !topics.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "\nTopics (run: ba guide {} <topic>): {}\n",
            guide.id,
            topics.join(", ")
        ));
    }
    Ok(out)
}

/// Outcome of resolving `ba guide <ext-id> <topic>`.
pub enum ExtensionTopicError {
    /// I/O error reading the guide or sub-guide file.
    Io(std::path::PathBuf, std::io::Error),
    /// Unknown or unsafe topic; carries the sorted list of valid topic names.
    Unknown { valid: Vec<String> },
}

/// Resolve and render `ba guide <ext-id> <topic>`:
/// - `all` prints `GUIDE.md` plus every sorted `guides/*.md` file.
/// - Otherwise checks confined `guides/<topic>.md` (case-insensitive safe slug).
/// - Falls back to extracting a matching `## <Heading>` section from `GUIDE.md`.
pub fn render_extension_guide_topic(
    guide: &ba_ext::native_v2::ExtensionGuide,
    topic: &str,
) -> Result<String, ExtensionTopicError> {
    let trimmed = topic.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        let body = std::fs::read_to_string(&guide.path)
            .map_err(|e| ExtensionTopicError::Io(guide.path.clone(), e))?;
        let mut out = format!("Extension directory: {}\n\n{body}", guide.root_dir.display());
        for sub in &guide.subguides {
            let sub_body = std::fs::read_to_string(&sub.path)
                .map_err(|e| ExtensionTopicError::Io(sub.path.clone(), e))?;
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push('\n');
            out.push_str(&sub_body);
        }
        return Ok(out);
    }
    if let Some(sub) = ba_ext::native_v2::find_subguide(guide, trimmed) {
        return std::fs::read_to_string(&sub.path)
            .map_err(|e| ExtensionTopicError::Io(sub.path.clone(), e));
    }
    let body = std::fs::read_to_string(&guide.path)
        .map_err(|e| ExtensionTopicError::Io(guide.path.clone(), e))?;
    if let Some(section) = ba_ext::native_v2::find_guide_section(&body, trimmed) {
        return Ok(section);
    }
    Err(ExtensionTopicError::Unknown {
        valid: ba_ext::native_v2::guide_topic_names(guide, &body),
    })
}

fn search_guide_text(
    label: &str,
    id_lower: &str,
    topic_lower: Option<&str>,
    text: &str,
    words: &[String],
    hits: &mut Vec<String>,
) -> bool {
    let mut section = String::new();
    let mut section_lower = String::new();
    let mut matched_line = false;
    for (idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_heading = trimmed.starts_with('#');
        if is_heading {
            let heading = trimmed.trim_start_matches('#').trim();
            if !heading.is_empty() {
                section = heading.to_owned();
                section_lower = section.to_ascii_lowercase();
            }
        }
        let line_lower = trimmed.to_ascii_lowercase();
        let line_has_any = words.iter().any(|w| line_lower.contains(w.as_str()));
        let all_match = words.iter().all(|w| {
            line_lower.contains(w.as_str())
                || section_lower.contains(w.as_str())
                || id_lower.contains(w.as_str())
                || topic_lower.is_some_and(|t| t.contains(w.as_str()))
        });
        if line_has_any && all_match {
            matched_line = true;
            let line_no = idx + 1;
            if !is_heading && !section.is_empty() {
                hits.push(format!(
                    "ba guide {label}\textension-guide\t{label}:{line_no} [{section}] {trimmed}"
                ));
            } else {
                hits.push(format!(
                    "ba guide {label}\textension-guide\t{label}:{line_no} {trimmed}"
                ));
            }
        }
    }
    matched_line
}

/// Search installed extension guides (`GUIDE.md` and `guides/*.md`) for `query`
/// (ASCII case-insensitive). Returns tab-separated match lines matching
/// `ba search`'s text layout, or `None` when no installed extension guide matches.
pub fn search_extension_guides(query: &str) -> Option<String> {
    let words: Vec<String> = query
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect();
    if words.is_empty() {
        return None;
    }
    let guides = discover_extension_guides();
    let mut hits: Vec<String> = Vec::new();
    for guide in &guides {
        let Ok(text) = std::fs::read_to_string(&guide.path) else {
            continue;
        };
        let id_lower = guide.id.to_ascii_lowercase();
        let mut matched_any =
            search_guide_text(&guide.id, &id_lower, None, &text, &words, &mut hits);
        for sub in &guide.subguides {
            let Ok(sub_text) = std::fs::read_to_string(&sub.path) else {
                continue;
            };
            let label = format!("{} {}", guide.id, sub.topic);
            let sub_matched = search_guide_text(
                &label,
                &id_lower,
                Some(sub.topic.as_str()),
                &sub_text,
                &words,
                &mut hits,
            );
            if sub_matched {
                matched_any = true;
            } else if words.iter().any(|w| sub.topic.contains(w.as_str()))
                && words
                    .iter()
                    .all(|w| sub.topic.contains(w.as_str()) || id_lower.contains(w.as_str()))
            {
                matched_any = true;
                hits.push(format!("ba guide {label}\textension-guide\t{label}"));
            }
        }
        if !matched_any && words.iter().all(|w| id_lower.contains(w.as_str())) {
            let desc = if guide.summary.is_empty() {
                guide.id.as_str()
            } else {
                guide.summary.as_str()
            };
            hits.push(format!("ba guide {}\textension-guide\t{desc}", guide.id));
        }
    }
    (!hits.is_empty()).then(|| hits.join("\n"))
}

pub fn manifest_with_extensions() -> String {
    let base = manifest();
    let ext_section = extension_guides_section();
    if ext_section.is_empty() {
        base.to_owned()
    } else {
        format!("{base}\n{ext_section}")
    }
}

pub fn lookup(name: &str) -> Option<String> {
    match name.to_ascii_lowercase().as_str() {
        // Silent alias: Baku has one unified Blood-native guide.
        "overview" | "blood" | "baku" | "sdk" | "program" => Some(BLOOD.to_owned()),
        "run" | "cli" => Some(RUN.to_owned()),
        "edit" | "video" | "audio" | "mix" | "conform" => Some(edit_section()),
        "shape" | "model" | "modeling" | "lod" | "uv" => Some(CORE.to_owned()),
        "materials" | "mat" | "lookdev" | "studio" => Some(MATERIALS.to_owned()),
        "shaders" | "shader" | "graph" | "nodes" => Some(SHADERS.to_owned()),
        "bake" | "baking" | "lightmap" | "lightmaps" => Some(BAKE.to_owned()),
        "assets" | "asset" | "export" | "import" | "gltf" | "pipeline" => Some(ASSETS.to_owned()),
        "snow" => Some(SNOW.to_owned()),
        "fluid" | "liquid" | "smoke" | "rain" => Some(FLUID.to_owned()),
        "rig" | "rigging" | "armature" | "skin" | "ik" | "pose" => Some(RIG.to_owned()),
        "scene" | "anim" | "doc" | "groups" | "render" => Some(SCENE.to_owned()),
        "qa" | "errors" | "diagnostics" | "image" => Some(QA.to_owned()),
        "farm" | "worker" | "cloud" | "lan" => Some(FARM.to_owned()),
        "all" => Some(format!(
            "{BLOOD}\n{RUN}\n{}\n{CORE}\n{MATERIALS}\n{SHADERS}\n{BAKE}\n{ASSETS}\n{SNOW}\n{FLUID}\n{RIG}\n{SCENE}\n{QA}\n{FARM}",
            edit_section()
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOPICS: &[&str] = SECTION_NAMES;

    #[test]
    fn manifest_leads_with_blood_and_blood_guide_covers_sdk() {
        let list = manifest();
        let first_topic = list
            .lines()
            .skip(1)
            .find(|l| !l.trim().is_empty())
            .expect("manifest must have topics");
        assert!(
            first_topic.trim_start().starts_with("run "),
            "run must be listed first in ba guide --list: {list}"
        );
        assert!(
            !list.lines().any(|l| l.trim_start().starts_with("blood ")),
            "blood must not be listed as a separate topic in ba guide --list: {list}"
        );
        let edit_doc = lookup("edit").expect("ba guide edit must exist");
        assert!(edit_doc.contains("ba edit conform"));
        assert!(edit_doc.contains("ba edit sheet"));
        assert!(edit_doc.contains("ba edit stem set"));
        assert!(edit_doc.contains("ba edit master"));
        assert!(edit_doc.contains("ba edit inspect"));
        assert!(!edit_doc.contains("--args"));
        assert!(!edit_doc.contains("--ops"));
        assert!(!edit_doc.to_ascii_lowercase().contains("ffmpeg"));
        assert!(!edit_doc.to_ascii_lowercase().contains("ffprobe"));

        let blood = lookup("blood").expect("ba guide blood must exist");
        for needle in [
            "ba run",
            "program.run",
            "use baku;",
            "baku.Scene",
            "baku.Obj",
            "baku.MatGraph",
            "baku.Fluid",
            "baku.Snow",
            "baku.Film",
            "denoise",
            "beats",
            "render_video",
            "hide_from_camera",
            "bindings/blood",
            "SKILL.md",
        ] {
            assert!(blood.contains(needle), "ba guide blood missing {needle:?}");
        }

        let run_doc = lookup("run").expect("ba guide run must exist");
        assert!(run_doc.contains("scene.blood"));
        assert!(!run_doc.contains("scene.js"));
        for alias in ["model", "modeling", "lod", "uv"] {
            assert!(lookup(alias).is_some(), "shape alias {alias} missing");
        }
        for alias in ["baking", "lightmap", "lightmaps"] {
            assert!(lookup(alias).is_some(), "bake alias {alias} missing");
        }
        for alias in ["asset", "export", "import", "gltf", "pipeline"] {
            assert!(lookup(alias).is_some(), "asset alias {alias} missing");
        }
        for alias in ["liquid", "smoke", "rain"] {
            assert!(lookup(alias).is_some(), "fluid alias {alias} missing");
        }
        let snow_doc = lookup("snow").expect("ba guide snow must exist");
        for needle in [
            "s.snow_look()",
            "baku.snow_material(s)",
            "Snow.Look",
            "snow_stain_fac",
            "snow_wet",
            "snow_grit",
            "s.couple_snow_liquid(true)",
            "s.snow_liquid_coupling(",
        ] {
            assert!(snow_doc.contains(needle), "ba guide snow missing {needle:?}");
        }
        let fluid_doc = lookup("fluid").expect("ba guide fluid must exist");
        for needle in ["baku.liquid(", "s.couple_snow_liquid(true)", "s.snow_liquid_coupling("] {
            assert!(fluid_doc.contains(needle), "ba guide fluid missing {needle:?}");
        }
        assert!(blood.contains("s.snow_look()"), "ba guide blood missing s.snow_look()");
        assert!(blood.contains("baku.liquid("), "ba guide blood missing baku.liquid(");
        assert!(
            list.lines().any(|l| l.trim_start().starts_with("farm ")),
            "farm must be listed in ba guide --list: {list}"
        );
        let farm_doc = lookup("farm").expect("ba guide farm must exist");
        let lan_pos = farm_doc.find("2-MACHINE LAN SETUP").expect("LAN setup heading");
        let cloud_pos = farm_doc.find("CLOUD & MIXED RENDERS").expect("cloud heading");
        assert!(lan_pos < cloud_pos, "ba guide farm must lead with 2-machine LAN setup");
        for needle in [
            "ba worker join",
            "ba worker join -",
            "worker host <worker-id>",
            "worker unhost <worker-id>",
            "ba worker revoke <id>",
            "ba status",
            "ba farm status --provider NAME",
            "ba farm provider list",
            "ba farm up --provider NAME",
            "ba farm down --provider NAME",
            "ba farm reconcile --provider NAME",
            "ba farm ext add",
            "ba farm ext list",
            "ba farm ext rm",
            "--ext-source",
            "--cloud-only",
            "--keep-warm",
            "render.frame",
            "render.frame --frame N --worker",
            "--frames N --worker",
            "BA_EXTENSIONS_DIR",
            "BAKU_STATE_DIR",
            "XDG_CONFIG_HOME",
        ] {
            assert!(farm_doc.contains(needle), "ba guide farm missing {needle:?}");
        }
        for alias in ["worker", "cloud", "lan"] {
            assert_eq!(lookup(alias).as_deref(), Some(farm_doc.as_str()), "farm alias {alias} mismatch");
        }
        let all_doc = lookup("all").expect("ba guide all must exist");
        assert!(all_doc.contains(&farm_doc), "ba guide all must include farm");
        let all = lookup("all").expect("ba guide all must exist");
        for topic in TOPICS {
            if *topic != "all" {
                assert!(
                    all.contains(lookup(topic).unwrap().as_str()),
                    "all missing {topic}"
                );
            }
        }
    }

    #[test]
    fn no_guide_topic_contains_dead_js() {
        let forbidden = [
            "ba.shape",
            "bpy.ops",
            "script.run",
            "ba script",
            "scene.js",
            "D.objects",
            "await ba.",
            "const ",
            "JavaScript",
            "javascript",
            "```js",
        ];
        let mut texts = vec![("manifest", manifest().to_owned())];
        for topic in TOPICS {
            texts.push((
                topic,
                lookup(topic).unwrap_or_else(|| panic!("missing {topic}")),
            ));
        }
        for (label, text) in texts {
            for needle in forbidden {
                assert!(
                    !text.contains(needle),
                    "guide {label} contains dead JS residue {needle:?}"
                );
            }
        }
    }
}
