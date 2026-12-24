//! Tiered, self-contained CLI documentation for the unified native `ba.shape` API.
//! Kept out of the MCP tool catalog so tools/list pays zero extra bytes.

const MANIFEST: &str = r##"Baku guide topics (run: ba guide <topic>)
  blood      Blood 0.0.20 SDK (ba run *.blood, program.run, Scene, Obj, ShaderGraph, Fluid, Snow, Film)
  run        Single-command `ba run` workflow flags & examples
  shaders    Cycles shader node graphs & wiring
  materials  PBR presets, decals, studio & framing
  rig        Skeletal rigging, skinning, IK & pose
  scene      Groups, pivots, instancing, keyframes, physics & doc edits
  qa         Inline spatial QA, clearance, contact sheets & BA1xx-BA5xx error codes
  shape      Legacy geometry & placement reference
  all        Concatenation of all topics
"##;

const BLOOD: &str = r##"blood — Baku Blood 0.0.20 direct-engine SDK (`ba run *.blood` & `ba program.run`)

WORKFLOW (BLAKE3-cached cdylib hot-load into NativeEngine; atomic rollback on error):
  ba run scene.blood --render hero.png --spp 32 --device GPU
  ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --device GPU
  ba run relight.blood --session s01 --render after.png --spp 64 --device GPU
  ba program.run --path scene.blood --render hero.png --device GPU
  (Override compiler path via BLOOD=... or BA_BLOOD_BIN=...; expects blood 0.0.20.)

ENTRYPOINT & RETURN-TYPE RULE:
  use baku;

  pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
      // Builders (s.box, o.at, m.set_roughness, l.energy) return their handle for chaining.
      // Bind unused handles with `let _ = ...` or end `run` with `s.lint()? ` (returns ()).
      s.sky(0.08, 0.11, 0.16)?
      let steel = s.material("Steel", baku.pbr(0.76, 0.79, 0.84, 0.94, 0.22))?
      let _ = s.rounded_box("Pedestal", 0.7, 0.7, 0.55, 0.04, 4)?.at(0.0, 0.0, 0.275)?.mat(steel)?
      let _ = s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.45))?.hide_from_camera()?
      s.shot(baku.Shot { frame: 0, name: "Hero", camera: baku.camera(45.0).at(1.35, -2.65, 1.35).look_at(0.0, 0.0, 0.42) })?
      s.lint()?
  }

SCENE (`baku.Scene` — Z-up, metres, XYZ Euler radians, scene-linear RGB; `baku.srgb(r,g,b)` converts swatches):
  World/Color: s.sky(r,g,b), s.atmosphere(elev,rot,aerosol,strength), s.hdri(path,strength,rot),
               s.world_fog(...), s.world_sky(...), s.color_config(baku.ColorConfig { view_transform: "AgX", ... })
  Inventory:   s.scene_info(), s.object(name), s.objects(pattern), s.find_material(name),
               s.find_light(name), s.camera(name), s.active_camera(), s.materials(), s.lights(), s.cameras()
  Timeline:    s.frame(f), s.current_frame(), s.frame_range(start, end), s.fps(24)
  Cameras:     s.shot(baku.Shot { frame, name, camera }), s.add_camera(name, cam), s.camera_ex(...)
  Lights:      s.light(baku.area(watts, size).at(x,y,z).look_at(tx,ty,tz).color(r,g,b).temperature(k))
               s.light(baku.point(w, r)) | baku.sun(irrad, angle) | baku.spot(w, angle, blend)
               LightHandle: .at/.look_at/.energy/.color/.temperature/.spread/.shadow/.key_energy/.key_color
               Ray visibility: RAY_CAMERA(1), RAY_DIFFUSE(2), RAY_GLOSSY(4), RAY_TRANSMISSION(8),
               RAY_VOLUME(16), RAY_SHADOW(32), RAY_ALL(63); .hide_from_camera() / .show_in_camera() / .ray_visibility(mask)
  Persistence: s.save_blend_current("shot.blend"), s.save_blend("frame.blend", frame), s.open_native("scene.blend")
  QA:          s.lint(), s.clearance(a, b), baku.clearance_exact(a, b), s.overlaps([a, b])

OBJ (`baku.Obj`):
  Primitives:  s.box(name,x,y,z), s.rounded_box(name,x,y,z,r,segs), s.plane(name,x,y), s.sphere(name,r,u,v),
               s.cylinder(name,r,h,segs), s.cone(name,r0,r1,h,segs), s.torus(name,R,r,u,v), s.capsule(name,r,h,segs)
  Transform:   o.at(x,y,z), o.rot(rx,ry,rz), o.scale(sx,sy,sz), o.move_by(dx,dy,dz), o.rotate_by(rx,ry,rz),
               o.on(target), o.place_on(target, gap), o.align_to(target, axis_mask, mode)
  Look & ops:  o.mat(m), o.visibility(baku.Visibility { rays: baku.RAY_ALL, holdout: false, shadow_catcher: false }),
               o.hide(), o.show(), o.parent(p), o.unparent(), o.duplicate(name), o.instance(name), o.delete(),
               o.bevel_ex(...), o.subdivide(...), o.solidify(...), o.boolean_op(...), o.remesh(...), o.decimate(...)

SHADER GRAPH (`baku.MatGraph` & `baku.ShaderNode` — 134 Cycles nodes):
  let g = s.graph("WornMetal")?          // or existing_mat.graph()
  let noise = g.node("noise_texture")?.float("scale", 12.0)?.float("detail", 6.0)?
  let ramp = g.node("color_ramp")?.ramp([0.0, 1.0], [0.1,0.1,0.1,1.0, 0.8,0.8,0.8,1.0])?.input("fac", noise, "fac")?
  let _ = g.bsdf().input("roughness", ramp, "color")?
  // Outputs: g.output("surface", node, "BSDF") / "volume" / "displacement"
  // In-place Principled tweaks: m.set_base_color(r,g,b,a), m.set_metallic(v), m.set_roughness(v), m.set_emission(...)

FLUID (`baku.Fluid` — native GPU APIC/FLIP + Beer-Lambert optics):
  Leave `material: .None` for automatic multi-node Beer-Lambert blood/water shading.
  let burst = baku.Fluid {
      min: [-1.0, -1.0, 0.0], max: [1.5, 1.0, 1.8], grid: [160, 144, 128],
      velocity: [0.85, 0.0, 4.2], radius: 0.055, first: 0, last: 6,
  }
  s.blood_jet(burst.at(0.0, 0.0, 0.62).air_shear(140.0, 1.5, 0.30))?
  // Also: s.liquid(fluid), s.jet(preset, fluid), s.blood_rain(rain), s.vdb_smoke(smoke), s.smoke_ex(smoke_ex)

SNOW (`baku.Snow` — native GPU MPM snow):
  Build and key all solid meshes first, then call `s.snow(baku.Snow { ... })?` last.
  Presets: baku.snow_powder(), baku.snow_packed(), baku.snow_slush(), baku.snow_crust().
  Solids:  baku.SnowSolid.mesh(obj).with_grip(0.35, 60.0) | .plane_z(0.0) | .box(...) | .sphere(...) | .capsule(...)
  Stats:   s.snow_stats(idx), s.snow_contact(idx, solid_idx), s.snow_material("Snow", 1.0, 0.03)

FILM, BEATS, SEQUENCE & RENDER_VIDEO (`baku.Film`):
  let film = baku.Film { width: 960, height: 540, samples: 32, device: "GPU", shutter: 0.0, denoise: true }
  s.render(film, "hero.png", 0)?
  s.contact_sheet(film, "sheet.png", baku.ContactSheet { frames: [0, 6, 12], columns: 3 })?
  s.views("four_angles", film, "scale.png", baku.Views { rulers: true, targets: [pedestal] })?
  s.beats(film, "out_beats/", [baku.BeatMark { label: "impact", frame: 6 }], baku.BeatsOptions { layout: baku.BA_SHEET_HERO_TOP, denoise: true })?
  s.render_sequence(film, "frames/", baku.SequenceOptions { start_frame: 1, end_frame: 48, denoise: true })?
  s.render_video(film, "out.mp4", baku.RenderVideoOptions { start_frame: 1, end_frame: 48, preset: baku.BA_VIDEO_PREVIEW, denoise: true })?

BUNDLED BLOOD SDK FILES (inspect exact signatures, structs and defaults):
  Installed release: ~/.local/share/baku/current/skills/baku/SKILL.md
                     ~/.local/share/baku/current/bindings/blood/{film,objects,shader,fluid,snow,model,assets,texture,vision,baku}.blood
  Source checkout:   bindings/blood/SKILL.md and bindings/blood/*.blood
  CLI help:          ba guide run | ba describe program.run --full
"##;

const CORE: &str = r##"shape — Baku unified native modeling & scene API (Z-up, meters, degrees, sRGB colors)
Pure immutable values: Shape, Mat, Anchor. Scene handle: Part (from .put()/.set()).
Thrown errors roll back the entire script atomically. Default `ba run` is strictly native.
Global: `ba.shape` (alias `shape`; also `ba.mat`, `ba.studio`, `ba.camera.frame`). Destructure:
  const { box, rbox, cyl, cone, sphere, capsule, dome, wedge, torus, pipe,
    cushion, gear, text3d, strut, revolve, extrude, loft, sweep, tube, arcTube,
    sheet, sdf, sketch, spline, bezier, path, stack, V, seq, lerp, clamp,
    cm, mm, mat, studio, frame, doc } = ba.shape;

QUICK START (run: ba run [--in file.blend|model.glb|part.obj|part.stl] scene.js --render hero.png --spp 32 --out model.glb)
  const { rbox, cyl, studio, frame, doc, cm, mm } = ba.shape;
  doc.clear();
  const base = rbox(cm(32), cm(24), cm(3), { xy: cm(2), top: mm(5) }).z0(0).mat("walnut").put("Base");
  cyl(cm(7), cm(14), { segs: 64 }).fillet("top_rim", mm(6), 6).on(base).mat("brushed_brass").put("Drum");
  studio("product");
  frame("all", { azimuth: 32, elevation: 20, fill: 0.82 });

SOLIDS (bbox-centered at origin; trailing opts: { at, rot, z0, mat, segs, rings })
  Option order: construct -> rot(XYZ deg) -> z0(world min Z) -> at([x,y,z] or [[...]]).
  box(w, d, h) | rbox(w, d, h, r | { xy, top, bottom } | { xz } | { yz }) [omitted top/bottom default 0; xz/yz for upright panels]
  cyl(r, h, { axis: "z" }) | cone(r0, r1, h, { axis: "z" }) [r0 at -h/2, r1 at +h/2]
  sphere(r) | icosphere(r, subdiv) | capsule(r, h, { axis: "z" }) | dome(r, h)
  torus(R, r, { axis: "z" }) | pipe(ro, ri, h, { axis: "z" })
  wedge(w, d, h) [low at front -Y, full height at back +Y] | polygon(n, r, h) | plane(w, d)
  cushion(w, d, h, { puff: 0.25, bottomFlat: true }) | gear(teeth, { module: 0.01, h: 0.02, bore: 0 })
  text3d(str, { size: 0.1, depth: 0.02, align: "center" }) | strut(pA, pB, r) [points or Anchors]

FREEFORM (verbatim local coordinates; call .z0(0) to ground)
  extrude(pts2d, h, { z0: 0, holes: [] }) | revolve(ptsRZ, { segs: 48, flutes: 0, fluteDepth /* meters, e.g. mm(3) */: 0 }) [auto-oriented CW/CCW]
  loft(rings, { loop: false, capStart: true, capEnd: true }) // [[x,y,z],...], { z, pts }, or { z, rx, ry, n }
  tube(ptsOrAnchors, r, { segs: 24, closed: false })         // r: number | number[] | (t) => number
  arcTube({ center, rx, rz, a0, a1, plane: "xz", ease: 0 }, r, { segs: 40, radial: 24 })
  sweep(pts2d, path3d, { scale: 1, twist: 0, closed: false }) | sheet(grid3d, { thickness: 0.01, wrapU: false })
  sdf(ops, { res: 56 }) // ops: { op: "union"|"sub"|"int", k: 0.01, type, at: [x,y,z] } +
                        //   sphere: { r } | ellipsoid: { r: [rx,ry,rz] } | capsule: { a, b, r } | box: { size: [w,d,h] } | torus: { R, r }
  2D: sketch.rect(w,h), sketch.rrect(w,h,r,segs), sketch.circle(r,segs), sketch.ellipse(rx,ry,segs),
      sketch.stadium(w,h), sketch.slot(len,w), sketch.poly(n,r), sketch.star(n,ro,ri), sketch.arc(cx,cy,r,a0,a1,segs)
  Curves: spline(pts, segs, { closed: false }) | bezier(pts, segs) | path(pts, { mode: "catmull", segs: 32 })

OPS (every op returns ONE new Shape; auto-smooth 35 deg preserved)
  .move(dx, dy, dz) [or [dx,dy,dz]] | .at([x,y,z]) [centers shape at p] | .rot(rx, ry, rz, origin) [pivots on [0,0,0]] | .scale(s) | .z0(z) | .smooth(deg) | .flat()
  .mirror(axis, { about: 0 }) [orig + copy] | .flip(axis, { about: 0 }) [copy only]
  .array(n, [dx, dy, dz]) | .radial(n, { r: 0, axis: "z" }) | .grid(nx, ny, dx, dy)
  .add(b, opts) [CSG union] | .cut(b, opts) [CSG sub] | .intersect(b, opts) | .join(b) [fast merge]
  .bevel(mask, w, segs) | .fillet(mask, r, segs) // all, vertical, horizontal, top_rim, bottom_rim, rim, outer_rim, convex (not on already-rounded rbox)
  .shell(t, { open: "top" }) | .solidify(t) | .subsurf(levels) | .cleave(axis, at, { keep: "+" })
  .deform("bend"|"twist"|"taper", { axis: "x", towards: "+z", angle: 0, factor: 1 })
  .recess(face, { shape: "rect"|"circle"|"slot", w, h, r, depth, offset: [0, 0], through: false })
  .hole(face, { r, depth: "through", offset: [0, 0] }) | .louver(face, { count, w, h, depth, gap, offset: [0, 0] })
  .mat(presetOrHexOrMat, opts) | .decal("img.png", { face: "front", at: [0.5, 0.5], size, rot: 0, alpha: 1 })

ANCHORS & ZERO-TRIG PLACEMENT (u = right, v = up when viewing a face)
  Built-in: top, bottom, front (-Y), back (+Y), left (-X), right (+X), center, +++..--- corners.
  .anchor(name) | .withAnchor(name, pos, { dir, up }) | .face(side, { u: 0.5, v: 0.5 })
  .on(target, { to: "top", from: "bottom", offset: [0, 0], gap: 0, embed: 0, spin: 0, orient: "keep" })
  .against(target, side, opts) [places opposite face against target's `side`]
  .attach(anchor, { from: "bottom", offset: [0, 0], gap: 0, embed: 0, spin: 0, orient: "oppose" })
  .align(axis, "min"|"center"|"max", ref) | .aim(target, { roll: 0 }) | stack(shapes, { axis: "z", gap: 0 })
  .put(name, { replace: false, unique: false, parent }) -> Part [use unique: true in loops] | .set(name) -> Part | .commit(name) -> Shape

More: ba guide materials | scene | qa | run | all  (or: ba guide --list)
"##;

const MATERIALS: &str = r##"(For custom Cycles node graphs run `ba guide shaders`; for skeletal rigging run `ba guide rig`.)
ba.shape materials, decals & studio (all colors sRGB by default; linear() escape hatch)
Colors: "#rrggbb", "#rgb", sRGB [r, g, b] in 0..1, rgb(r, g, b) in 0..255, or linear(r, g, b).
Shorthand: shape.mat("walnut") | shape.mat("#c81d25") | shape.mat("enamel", { color: "#14453d", coat: 0.85 })
Presetless mat({ ... }) and "#hex" default to matte_plastic (roughness 0.48, metallic 0).

36 PRESETS (mat.presets lists all 36):
  Metals (10):  steel, brushed_steel, chrome, aluminum, brushed_aluminum,
                gold, brass, brushed_brass, copper, cast_iron
  Glass (4):    glass, frosted_glass, tinted_glass, water
  Soft (7):     matte_plastic, gloss_plastic, rubber, leather, fabric, velvet, carbon
  Coatings (4): car_paint, enamel, ceramic, matte_ceramic
  Natural (9):  wood, walnut, oak, plywood, marble, concrete, terracotta, stone, wax
  Emissive (2): neon (strength 8), emissive (strength 4)

OPTIONS (all optional; angles in degrees, lengths in meters):
  color, color2          sRGB tint and secondary vein/grain/pattern color
  metallic, roughness    0..1
  roughVar               0..1 procedural roughness breakup
  coat, coatRough        0..1 clearcoat weight and roughness (default 0.03)
  coatTint               sRGB clearcoat tint
  transmission, ior      transmission 0..1, IOR 1..3
  alpha                  0..1 opacity
  sss, sssScale          subsurface weight 0..1, scale in meters (default 0.008)
  sheen, sheenTint       fabric/velvet grazing sheen 0..1 and tint
  aniso, anisoRot        anisotropy 0..1, rotation in degrees
  thinFilm, thinFilmIor  iridescence thickness in nm (0..2000), IOR 1..3
  emission               number (strength), "#hex", or { color, strength }
  bump, round            bump micro-relief 0..1 (distance 2 mm); round shader bevel radius (m)
  pattern                none, noise, wood, marble, brushed, pebble, stripes, wave, checker, voronoi, carbon
  scale                  features/repeats per meter (applies to pattern and map)
  dirt, dirtColor, dirtDist  local AO crevice darkening (0..1, color, ray distance in m)
  wear                   0..1 subtle roughness/edge breakup
  map                    PNG albedo path (sRGB, confined to --root)

DECALS (planar UV0 patch offset along face normal; path confined to --root):
  s.decal("logo.png", { face: "front", at: [0.5, 0.5], size: 0.05, rot: 0, alpha: 1, offset: 0.0005, roughness: 0.25, coat: 0.3 })
  Scalar `size` sets width in meters and auto-preserves the PNG aspect ratio. Pass [w, h] for explicit size.
  Decal meshes are tagged automatically so QA and framing skip them.

STUDIO, WORLD, LIGHTS & FRAMING (zero-trig; call after or before committing parts):
  studio(preset, opts)   presets: product, daylight, dramatic, warm, dark, clay
                         opts: { floor: true | false | "#hex" | Mat, world: true | false, exposure: 0, fillRatio: 0.42 }
                         Idempotent. Adds high-contrast camera-hidden 3-point softboxes, soft gradient world, floor, AgX.
  world(opts)            { color, strength } or { top, horizon, bottom, strength } (overrides studio world)
  light(kind, opts)      kind: "area" | "point" | "sun"
                         opts: { name, at, look: [x,y,z]|Anchor|Part|Shape, color, power, size, angle }
                         (sun `power` is irradiance e.g. 3; area/point `power` is watts)
  sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1, dust: 1.2, ozone: 1.2, strength: 0.35 })
  frame(target, opts)    target: "all" | Part | Shape | array; opts: azimuth, elevation, view, fov, fill, offset, dof: { focus: "auto"|"Part"|m, fstop }, exclude: [...]
                         opts: { view: "hero"|"front"|"back"|"left"|"right"|"top"|"iso", azimuth, elevation, fov, fill, offset: [dx,dy,dz] }
                         Explicit azimuth/elevation override the view preset.
  camera({ at, look, fov: 36, lens })
"##;

const SCENE: &str = r##"ba.shape scene hierarchy, animation, GPU physics, sky/DOF & native import
Destructure from `ba.shape`: group, inst, key, turntable, timeline, cloth, fluid, rigid, physics, sky, frame, camera, doc, compare.

GROUPS & INSTANCING:
  group(name, children, { pivot: "center" | "bottom" | [x,y,z] | Anchor, at: [0,0,0], rot: [0,0,0], replace: false })
    Captures children at their current world poses with group rest frame rot=[0,0,0].
    Any `rot`/`at` passed is an active delta from rest around `pivot` (no double rotation).
  inst(shapeOrName, transforms, { prefix: "Inst", mat }) -> Part[]
    transforms: [{ at, rot, scale, mat }, ...] or [[x,y,z], ...]. Writes prefix_0, prefix_1, ...

ANIMATION (Euler XYZ extrinsic in degrees; `ease` governs outgoing segment):
  timeline({ fps: 24, start: 1, end: 24, frame: 1 })
  key(target, frame, { at, rot, scale }, { ease: "inOut" | "linear" | "step" })
    Strictly absolute in target's rest/local space (use `doc.update` for relative deltas).
    target: Part | Group | "camera" | name.
  turntable(frames, { fps: 24, target: "all", azimuth: 32, elevation: 18, fov: 36, fill: 0.82, turns: 1, loop: true })
    Orbits the camera (never geometry). With loop: true, steps by 360*turns/frames (no duplicate seam frame).
    Also sets timeline start=1, end=frames, fps.

NATIVE GPU PHYSICS (runs directly inside `ba run` / `ba_run`, zero daemon fallback):
  plane(0.9, 0.9, { segs: 48 }).z0(0.85).put("Drape");
  cloth("Drape", { preset: "linen"|"silk"|"cotton_twill"|"wool_coat"|"denim"|"leather"|"jersey", frames: 60, colliders: ["Pedestal"], thickness: 0.008, substeps: 16, pin: "top"|"corners" })
  fluid({ preset: "water"|"honey"|"oil"|"milk", resolution: 48, frames: 24, center: [0,0,0.5], size: 0.6, colliders: ["Bowl"], mat: "water" })
  rigid([{ name: "Box", mass: 1.0 }, { name: "Table", static: true }], { frames: 60, floorZ: 0 })
  (Also works via `ba.cloth.solve`, `ba.fluid.solve`, `ba.rigid.solve`, or auto-solved `physics(target, { kind, frames })`.)

NATIVE IMPORT, SKY & DOF:
  doc.import("model.glb" | "scene.blend" | "part.obj" | "part.stl", { prefix, at, scale })  // or CLI: ba run --in a.blend --in b.glb edit.js
  sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1, dust: 1.2, ozone: 1.2, strength: 0.35 })
  frame("all", { azimuth: 32, elevation: 18, dof: { focus: "auto" | "Part" | 1.5, fstop: 2.0 }, exclude: ["Sea"] })

SURGICAL LIVE EDITS (on a persistent --session; never rebuilds unrelated parts!):
  doc.list(prefix)               -> [{ name, kind, mat, visible, bbox }]
  doc.has(name) | doc.get(name)  -> boolean | Part
  doc.update(name, { at, move, rot, rotBy, scale, pivot, mat, visible })
  doc.replace(name, newShape)    swaps geometry while preserving name and existing material (unless newShape sets .mat)
  doc.toShape(name)              reads a live part back into an immutable Shape for CSG
  doc.cut(name, cutterShape) | doc.add(name, addShape)   in-place boolean without rebuilding
  doc.remove(name) | doc.rename(oldName, newName) | doc.ungroup(name) | doc.clearKeys(target)
  doc.clear() | doc.bounds(nameOrNames) -> { min, max, size, center } | doc.info() | doc.import(path, opts)
"##;

const QA: &str = r##"ba.shape inline QA, contact sheets & self-teaching error codes
INLINE QA (auto-appended to `ba run` and `ba program.run` JSON):
  qa({ groundZ, allowFloating: [], pairs: [["A", "B"]] })
    Returns: { ok, geometryOk, parts, watertight, open: [{ name, boundaryEdges }],
      nonManifold, nonWatertight, triangles, defaultMat, lights, bbox, floating, clearances, warnings }
    - Studio floor, lights, cameras, and decal patches are excluded from counts and checks.
    - `floating` uses a 3D AABB contact-graph rooted at grounded parts (cantilevered/pinned parts pass).
    - `clearances` evaluates explicit `pairs`; negative `gap_m` = penetration depth.
      Thresholds: < -0.0005 intersecting | <= 0.0005 contact | <= 0.005 near | else clear.
  clearance(a, b) -> { a, b, gap_m, status }

NATIVE IMPORT, SKY, DOF & GPU PHYSICS (all pure-Rust inside ba run / ba_run, zero daemon fallback):
  doc.import("model.glb" | "scene.blend" | "part.obj" | "part.stl", { prefix, at, scale })  // or CLI: ba run --in a.blend --in b.glb edit.js
  sky("nishita", { sunElevation: 14, sunRotation: 35, air: 1, dust: 1.2, ozone: 1.2, strength: 0.35 })
  frame("all", { azimuth: 32, elevation: 18, dof: { focus: "auto" | "Part" | 1.5, fstop: 2.0 } })
  plane(0.9, 0.9, { segs: 48 }).z0(0.85).put("Cloth"); cloth("Cloth", { preset: "linen"|"silk"|"cotton_twill"|"wool_coat"|"denim"|"leather"|"jersey", frames: 60, colliders: [...] })
  fluid({ preset: "water"|"honey"|"oil"|"milk", resolution: 48, frames: 24, center: [0,0,0.5], size: 0.6, colliders: [...] })
  rigid([{ name: "Box", mass: 1.0 }, { name: "Table", static: true }], { frames: 60 })  // also ba.cloth.solve / ba.fluid.solve / ba.rigid.solve

MULTI-ANGLE CONTACT SHEETS, LINT, DIFF & SNAPSHOTS (CLI or MCP `ba_call`; native on ba-core, attaches PNGs):
  ba run scene.js --views four_angles|orbit|ortho3 --render sheet.png --spp 16
  Visual QA:  render.contact_sheet | image.diff (PSNR/SSIM + diff heatmap) | image.stats
  Audits:     scene.lint | scene.overlaps | scene.validate | scene.inspect | spatial.clearance | spatial.section | mesh.compare | mesh.inspect
  Versions:   snapshot.save | snapshot.diff | snapshot.restore | camera.fit | camera.project

ERROR CODES (single-line diagnostics with got, fuzzy-matched help, and copy-pasteable fix):
  BA1xx  Lookdev/Material/Decal (BA101 color, BA102 preset, BA103 mat key, BA104 range, BA105 image path)
  BA2xx  Scene/Identity/Camera  (BA201 duplicate name, BA202 missing part, BA203 anchor, BA204 empty scene, BA205 frame/camera)
  BA3xx  Geometry/Ops           (BA301 op/key, BA302 dim/count/axis, BA303 empty boolean, BA304 fillet radius,
                                 BA305 degenerate/solid, BA306 edge mask, BA307 face selector, BA308 disjoint cut warn)
  BA4xx  CLI/Discovery/Worker   (BA401 guide topic, BA402 strict native violation, BA403 missing worker, BA404 view preset)
  BA5xx  QA Warnings            (BA501 floating, BA502 intersecting, BA504 open/non-watertight mesh, BA505 scale, BA506 zero lights)
"##;

const CLI: &str = r##"ba run — single-command Blood 0.0.20 direct-engine workflow
Usage: ba run <program.blood | -> [options]
  Compiles Blood 0.0.20 source into a BLAKE3-cached cdylib, executes `pub fn run(s: baku.Scene)`
  atomically in-place on NativeEngine (with rollback on error), appends inline QA, and optionally
  renders/exports. Pass `--session NAME` to reuse a warm `ba-daemon` + warm Cycles worker.
  Flags:
    --session NAME           Use a persistent warm session (default: ephemeral in-process run)
    --in FILE                Import .blend/.glb/.gltf asset inside the transaction (repeatable)
    --root DIR               Working directory for relative asset/output paths (default: .)
    --preview                Fast 400x400 @ 8 spp render (requires --render)
    --render FILE.png        Render still (or contact sheet when combined with --views)
    --views PRESET           four_angles | six_angles | orbit | ortho3 | turntable
    --rulers                 Overlay orthographic meter rulers on --views contact sheets
    --at / --frame N         Target frame integer (e.g. 6 or f6) for --render / --views
    --target NAME            Restrict --views framing to named object (repeatable)
    --size WxH               Render resolution (default 960x960)
    --spp N                  Samples per pixel (default 32)
    --device GPU|CPU         Cycles device (default CPU; pass GPU for OptiX/Metal)
    --denoise / --no-denoise Enable/disable OpenImageDenoise (default: ON for post-render)
    --out FILE.glb           Export binary glTF
    --save FILE.blend        Save .blend snapshot
    --frames N --out-dir DIR Render frames 1..N sequence into DIR (--frame-size WxH --frame-spp N)
    --no-qa                  Omit inline QA from JSON output

Examples:
  ba run scene.blood --preview --render check.png --device GPU
  ba run scene.blood --session s01 --views four_angles --rulers --render sheet.png --spp 16 --device GPU
  ba run scene.blood --render final.png --spp 32 --size 960x960 --out model.glb --device GPU
  ba run --session desk relight.blood --render edited.png --frames 4 --out-dir frames --device GPU
"##;

pub fn manifest() -> &'static str {
    MANIFEST
}

pub fn lookup(name: &str) -> Option<String> {
    match name.to_ascii_lowercase().as_str() {
        "blood" | "baku" | "sdk" | "program" => Some(BLOOD.to_owned()),
        "shape" => Some(CORE.to_owned()),
        "materials" | "mat" | "lookdev" | "studio" => Some(MATERIALS.to_owned()),
        "shaders" | "shader" | "graph" | "nodes" => Some(SHADERS.to_owned()),
        "rig" | "rigging" | "armature" | "skin" | "ik" | "pose" => Some(RIG.to_owned()),
        "scene" | "anim" | "doc" | "groups" => Some(SCENE.to_owned()),
        "qa" | "errors" | "diagnostics" => Some(QA.to_owned()),
        "run" => Some(CLI.to_owned()),
        "all" => Some(format!(
            "{BLOOD}\n{CLI}\n{CORE}\n{MATERIALS}\n{SHADERS}\n{RIG}\n{SCENE}\n{QA}"
        )),
        _ => None,
    }
}
const SHADERS: &str = r##"shaders — declarative Cycles shader graph builder (`mat.graph` & `world.graph`)
Compiles straight to real Blender 5.3 `bNodeTree` SDNA (and BSG1 Cycles nodes).
Hex/sRGB strings (`"#rrggbb"`) are automatically converted to linear RGBA.

EXAMPLE:
  const bronze = mat.graph(n => {
    const ao = n.ambientOcclusion({ distance: 0.04, samples: 8 }).ao;
    const ns = n.noise({ scale: 18, detail: 6, vector: n.texCoord().object }).fac;
    const col = n.mix("#1f6e5c", "#8c6239", n.mapRange(ao, { fromMin: 0.2, fromMax: 0.85 }));
    const rough = n.mapRange(ns, { fromMin: 0.3, fromMax: 0.7, toMin: 0.22, toMax: 0.58 });
    const bump = n.bump(ns, { strength: 0.12, distance: 0.003, normal: n.bevel(0.004) });
    return { surface: n.principled({ color: col, metallic: 0.88, roughness: rough, normal: bump }), displacement: n.displacement(ns, { scale: 0.002 }) };
  }, { name: "PatinatedBronze", displacement: "both" }); // "bump" | "true" | "both"

  // Volume + LightPath + Blackbody:
  const glow = mat.graph(n => n.mixShader(n.glass({ color: "#80e0ff", ior: 1.5 }), n.transparent("#c0f4ff"), n.lightPath().isShadowRay));
  const filament = mat.graph(n => n.emission(n.blackbody(2400), 18));
  const haze = mat.graph(n => ({ volume: n.volumePrincipled({ color: "#d8c8b0", density: 0.08, anisotropy: 0.4 }) }));
  world.graph(n => n.background(n.sky({ sunElevation: 4, sunRotation: 30, dust: 1.8 }), 0.3));

NODES (`n.*` — unknown node/socket throws BA104/BA103 with fuzzy suggestions):
  BSDFs:   principled, mixShader(a,b,fac), addShader(a,b), diffuse, glossy, glass, refraction,
           transparent, translucent, emission(col,str), anisotropic, toon, hair, holdout, preset(name,overrides)
  Volume:  volumePrincipled, volumeAbsorption, volumeScatter
  Inputs:  texCoord, mapping, geometry, objectInfo, lightPath, layerWeight, fresnel,
           ambientOcclusion (alias ao), bevel, cameraData, attribute(name), uvMap(name), vertexColor(name)
  Texture: noise, voronoi, wave, brick, checker, gradient, image(path), sky(opts)
  Math/Col:colorRamp(fac, [[pos, col], ...]), mix(a,b,fac,{blend,clamp}), math(op,a,b),
           vectorMath(op,a,b,scale), mapRange(val,{fromMin,fromMax,toMin,toMax,clamp}), clamp(val,min,max),
           separateXYZ, combineXYZ, separateColor, combineColor, hueSat, brightContrast, gamma, invert,
           blackbody(K), bump(h,opts), normalMap(col,opts), displacement(h,opts), rgb(col), value(v), background
"##;

const RIG: &str = r##"rig — declarative skeletal rigging, skinning, IK & pose animation
Compiles straight to real Blender 5.3 SDNA: `bArmature`, `Bone`, `bPose`, `bPoseChannel`,
`bConstraint` (IK, TrackTo, DampedTrack, CopyRotation, LimitRotation), `ArmatureModifierData`,
`bDeformGroup` + `MDeformVert` weights, and `bAction`/`ActionSlot` pose F-curves. Zero EDIT/POSE switching!

EXAMPLE:
  const { rig, capsule, key, doc } = ba.shape;
  const r = rig("Hero", {
    root:    { head: [0, 0, 0], tail: [0, 0, 0.4] },
    spine:   { parent: "root", tail: [0, 0, 0.85] },       // omitted head -> parent.tail (connected!)
    arm_L:   { parent: "spine", head: [0.2, 0, 0.8], tail: [0.5, 0, 0.8], connect: false },
    fore_L:  { parent: "arm_L", tail: [0.8, 0, 0.8] },
  });
  bodyPart.skin(r, "auto");                                // smooth top-4 capsule weights
  // or rigid: armPart.skin(r, "arm_L"); or region: p.skin(r, { spine: { zMin: 0.4 }, root: { zMax: 0.45 } });
  r.ik("fore_L", { target: [0.65, -0.25, 0.95], chainLen: 2, pole: [0.4, 0.4, 0.8], poleAngle: 0 });
  r.constrain("spine", "limit_rotation", { x: [-30, 30], z: [-45, 45] });
  r.pose({ spine: { rot: [10, 0, 5] } });                  // Euler XYZ degrees
  key(r, 1, { arm_L: { rot: [0, 0, 0] } });
  key(r, 4, { arm_L: { rot: [35, 0, -25] }, fore_L: { rot: [45, 0, 0] } });
  // NOTE: A static IK target overrides FK key(r, f, ...) on that chain; animate the target EMPTY `key("Hero_IK_fore_L", f, { at })` or omit IK on FK-keyed bones.
  // Render with: ba run scene.blood --frames 4 --out-dir frames --render final.png --device GPU
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_leads_with_blood_and_blood_guide_covers_sdk() {
        let list = manifest();
        let first_topic = list
            .lines()
            .skip(1)
            .find(|l| !l.trim().is_empty())
            .expect("manifest must have topics");
        assert!(
            first_topic.trim_start().starts_with("blood "),
            "blood must be listed first in ba guide --list: {list}"
        );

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
    }
}