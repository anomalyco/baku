// ba script crates/ba-cloth-gpu/examples/soft_studio.js --atomic false
//
// Soft-body studio proof: 1920x1080, 96 frames at 24 fps.
//   Left  : amber jelly block drops onto a sloped obstacle and bounces down it.
//   Right : heavy metal indenter presses into a plush cushion, then rises out
//           while the anchor-bottomed cushion rebounds.
// All geometry is closed, outward-wound parametric rounded boxes.
const s = C.scene;
for (const o of Array.from(s.objects)) D.objects.remove(o, { do_unlink: true });

const FPS = 24;
const FRAMES = 96;
s.frame_start = 1;
s.frame_end = FRAMES;
s.frame_step = 1;
s.render.fps = FPS;
s.render.fps_base = 1.0;
s.frame_set(1);

s.render.engine = "CYCLES";
s.cycles.device = "GPU";
s.cycles.samples = 64;
s.cycles.use_adaptive_sampling = true;
s.cycles.adaptive_threshold = 0.02;
s.cycles.use_denoising = true;
s.cycles.max_bounces = 8;
s.cycles.transmission_bounces = 8;
s.cycles.volume_bounces = 2;
s.cycles.transparent_max_bounces = 8;
s.cycles.glossy_bounces = 4;
s.cycles.caustics_reflective = false;
s.cycles.caustics_refractive = false;
s.render.resolution_x = 1920;
s.render.resolution_y = 1080;
s.render.resolution_percentage = 100;
s.render.film_transparent = false;
s.render.image_settings.file_format = "PNG";
s.render.image_settings.color_mode = "RGB";
s.render.use_persistent_data = true;
s.view_settings.view_transform = "AgX";
try { s.view_settings.look = "AgX - Medium High Contrast"; } catch (e) {}
s.view_settings.exposure = 0.35;

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------
function material(name, build) {
  const mat = D.materials.new(name);
  mat.use_nodes = true;
  const nt = mat.node_tree;
  const bsdf = nt.nodes.get("Principled BSDF");
  build(mat, nt, bsdf);
  return mat;
}
function input(node, name, value) {
  const sock = node.inputs.get(name);
  if (sock) sock.default_value = value;
}
function noiseBump(nt, bsdf, scale, strength, distance) {
  const tex = nt.nodes.new("ShaderNodeTexNoise");
  input(tex, "Scale", scale);
  input(tex, "Detail", 3.0);
  input(tex, "Roughness", 0.6);
  const bump = nt.nodes.new("ShaderNodeBump");
  input(bump, "Strength", strength);
  input(bump, "Distance", distance);
  nt.links.new(tex.outputs.get("Fac"), bump.inputs.get("Height"));
  nt.links.new(bump.outputs.get("Normal"), bsdf.inputs.get("Normal"));
}

const matJelly = material("AmberJelly", (mat, nt, bsdf) => {
  input(bsdf, "Base Color", [0.92, 0.36, 0.035, 1.0]);
  input(bsdf, "Metallic", 0.0);
  input(bsdf, "Roughness", 0.055);
  input(bsdf, "IOR", 1.44);
  input(bsdf, "Transmission Weight", 0.78);
  input(bsdf, "Subsurface Weight", 0.08);
  input(bsdf, "Subsurface Radius", [0.45, 0.16, 0.04]);
  input(bsdf, "Subsurface Scale", 0.12);
  input(bsdf, "Coat Weight", 0.35);
  input(bsdf, "Coat Roughness", 0.035);
  input(bsdf, "Specular IOR Level", 0.5);
  const absorb = nt.nodes.new("ShaderNodeVolumeAbsorption");
  input(absorb, "Color", [1.0, 0.52, 0.10, 1.0]);
  input(absorb, "Density", 1.8);
  const out = nt.nodes.get("Material Output");
  if (out) nt.links.new(absorb.outputs.get("Volume"), out.inputs.get("Volume"));
});

const matPlush = material("PlushVelvet", (mat, nt, bsdf) => {
  input(bsdf, "Base Color", [0.34, 0.075, 0.20, 1.0]);
  input(bsdf, "Metallic", 0.0);
  input(bsdf, "Roughness", 0.80);
  input(bsdf, "Specular IOR Level", 0.32);
  input(bsdf, "Sheen Weight", 0.90);
  input(bsdf, "Sheen Roughness", 0.32);
  input(bsdf, "Sheen Tint", [1.0, 0.58, 0.72, 1.0]);
  noiseBump(nt, bsdf, 150.0, 0.22, 0.0025);
});

const matRamp = material("TealLacquer", (mat, nt, bsdf) => {
  input(bsdf, "Base Color", [0.018, 0.095, 0.155, 1.0]);
  input(bsdf, "Metallic", 0.28);
  input(bsdf, "Roughness", 0.22);
  input(bsdf, "Coat Weight", 0.62);
  input(bsdf, "Coat Roughness", 0.055);
});

const matSupport = material("DeepTeal", (mat, nt, bsdf) => {
  input(bsdf, "Base Color", [0.012, 0.062, 0.105, 1.0]);
  input(bsdf, "Metallic", 0.20);
  input(bsdf, "Roughness", 0.34);
});

const matIndenter = material("Gunmetal", (mat, nt, bsdf) => {
  input(bsdf, "Base Color", [0.24, 0.235, 0.25, 1.0]);
  input(bsdf, "Metallic", 0.95);
  input(bsdf, "Roughness", 0.24);
  input(bsdf, "Coat Weight", 0.15);
  input(bsdf, "Coat Roughness", 0.08);
  noiseBump(nt, bsdf, 90.0, 0.06, 0.0008);
});

const matFloor = material("SlateFloor", (mat, nt, bsdf) => {
  input(bsdf, "Base Color", [0.030, 0.042, 0.068, 1.0]);
  input(bsdf, "Metallic", 0.25);
  input(bsdf, "Roughness", 0.27);
  input(bsdf, "Coat Weight", 0.20);
  input(bsdf, "Coat Roughness", 0.12);
  noiseBump(nt, bsdf, 35.0, 0.07, 0.003);
});

// ---------------------------------------------------------------------------
// Closed parametric rounded box: cube-surface grid projected onto the
// Minkowski sum of an inner box and a sphere. Quads are outward wound.
// ---------------------------------------------------------------------------
function roundedBox(name, half, radius, seg) {
  const hx = half[0], hy = half[1], hz = half[2];
  const r = Math.min(radius, hx, hy, hz);
  const ax = hx - r, ay = hy - r, az = hz - r;
  const points = [];
  const lookup = new Map();
  const faces = [];

  function vert(i, j, k) {
    const key = i + "," + j + "," + k;
    const hit = lookup.get(key);
    if (hit !== undefined) return hit;
    const raw = [(2 * i / seg - 1) * hx, (2 * j / seg - 1) * hy, (2 * k / seg - 1) * hz];
    const core = [
      Math.max(-ax, Math.min(ax, raw[0])),
      Math.max(-ay, Math.min(ay, raw[1])),
      Math.max(-az, Math.min(az, raw[2]))
    ];
    const dx = raw[0] - core[0], dy = raw[1] - core[1], dz = raw[2] - core[2];
    const len = Math.hypot(dx, dy, dz);
    const scale = r / len;
    const idx = points.length;
    points.push([core[0] + dx * scale, core[1] + dy * scale, core[2] + dz * scale]);
    lookup.set(key, idx);
    return idx;
  }
  function quad(a, b, c, d) { faces.push([a, b, c, d]); }

  for (let a = 0; a < seg; a++) {
    for (let b = 0; b < seg; b++) {
      // +X / -X
      quad(vert(seg, a, b), vert(seg, a + 1, b), vert(seg, a + 1, b + 1), vert(seg, a, b + 1));
      quad(vert(0, a, b), vert(0, a, b + 1), vert(0, a + 1, b + 1), vert(0, a + 1, b));
      // +Y / -Y
      quad(vert(a, seg, b), vert(a, seg, b + 1), vert(a + 1, seg, b + 1), vert(a + 1, seg, b));
      quad(vert(a, 0, b), vert(a + 1, 0, b), vert(a + 1, 0, b + 1), vert(a, 0, b + 1));
      // +Z / -Z
      quad(vert(a, b, seg), vert(a + 1, b, seg), vert(a + 1, b + 1, seg), vert(a, b + 1, seg));
      quad(vert(a, b, 0), vert(a, b + 1, 0), vert(a + 1, b + 1, 0), vert(a + 1, b, 0));
    }
  }

  const me = D.meshes.new(name + "Mesh");
  me.from_pydata(points, [], faces);
  me.update();
  for (let i = 0; i < me.polygons.length; i++) me.polygons[i].use_smooth = true;
  me.update();
  return { mesh: me, points: points };
}

function roundedObject(name, half, radius, seg, material, location, rotation) {
  const built = roundedBox(name, half, radius, seg);
  const ob = D.objects.new(name, built.mesh);
  s.collection.objects.link(ob);
  ob.data.materials.append(material);
  ob.location = location;
  if (rotation) ob.rotation_euler = rotation;
  return { object: ob, points: built.points };
}

function addCollider(ob, thickness) {
  const mod = ob.modifiers.new("Collision", "COLLISION");
  C.view_layer.update();
  ob.collision.thickness_outer = thickness;
  return mod;
}

function addSoftBody(ob, goalGroup) {
  const mod = ob.modifiers.new("SoftBody", "SOFT_BODY");
  const sb = mod.settings;
  sb.use_goal = false;
  sb.use_edges = true;
  sb.use_face_collision = true;
  sb.use_self_collision = false;
  if (goalGroup) {
    sb.use_goal = true;
    sb.vertex_group_goal = goalGroup;
    sb.goal_min = 0.0;
    sb.goal_max = 1.0;
    sb.goal_default = 0.0;
    sb.goal_spring = 0.95;
    sb.goal_friction = 0.65;
  }
  return mod;
}

// ---------------------------------------------------------------------------
// Stage
// ---------------------------------------------------------------------------
const floor = roundedObject("StageFloor", [6.0, 5.0, 0.10], 0.03, 6, matFloor, [0.0, 1.0, -0.10], null);
floor.object.rotation_euler = [0, 0, 0];
addCollider(floor.object, 0.003);

// Left: sloped obstacle (a tilted rounded slab on a rounded pedestal).
const ramp = roundedObject("SlopedObstacle", [1.08, 0.46, 0.11], 0.055, 12, matRamp,
  [-1.12, 0.0, 0.44], [0.0, 0.44, 0.0]);
addCollider(ramp.object, 0.003);

const support = roundedObject("RampSupport", [0.16, 0.42, 0.33], 0.035, 8, matSupport,
  [-1.75, 0.0, 0.33], null);
support.object.rotation_euler = [0, 0, 0];
addCollider(support.object, 0.003);

// Amber jelly block: soft body, no goal, free to bounce down the ramp.
const jelly = roundedObject("JellyBlock", [0.28, 0.28, 0.24], 0.12, 16, matJelly,
  [-1.52, 0.0, 1.82], null);
jelly.object.rotation_euler = [0.10, -0.14, 0.06];
addSoftBody(jelly.object, "");

// Right: plush cushion, with its bottom layer anchored by the Goal group.
const cushion = roundedObject("PlushCushion", [0.52, 0.52, 0.17], 0.085, 20, matPlush,
  [1.26, 0.0, 0.185], null);
cushion.object.rotation_euler = [0, 0, 0];
const anchor = cushion.object.vertex_groups.new({ name: "Anchor" });
const anchorIndices = [];
for (let i = 0; i < cushion.points.length; i++) {
  if (cushion.points[i][2] <= -0.17 + 0.032) anchorIndices.push(i);
}
anchor.add(anchorIndices, 1.0, "REPLACE");
addSoftBody(cushion.object, "Anchor");

// Heavy metal indenter: animated collision body. Presses into the cushion by
// frame 32, holds, then rises clear so the cushion springs back.
const indenter = roundedObject("Indenter", [0.23, 0.23, 0.22], 0.065, 14, matIndenter,
  [1.26, 0.0, 0.86], null);
indenter.object.rotation_euler = [0, 0, 0];
addCollider(indenter.object, 0.003);
for (const key of [[1, 0.86], [10, 0.78], [32, 0.37], [42, 0.37], [78, 0.98], [96, 0.94]]) {
  indenter.object.location = [1.26, 0.0, key[1]];
  indenter.object.keyframe_insert("location", { frame: key[0] });
}

// ---------------------------------------------------------------------------
// World, lights and camera
// ---------------------------------------------------------------------------
if (!s.world) s.world = D.worlds.new("StudioWorld");
s.world.use_nodes = true;
s.world.color = [0.028, 0.050, 0.095];
const worldBg = s.world.node_tree.nodes.get("Background");
if (worldBg) {
  worldBg.inputs.get("Color").default_value = [0.028, 0.050, 0.095, 1.0];
  worldBg.inputs.get("Strength").default_value = 0.55;
}

function areaLight(name, location, target, size, sizeY, energy, color) {
  const ld = D.lights.new(name, "AREA");
  ld.shape = "RECTANGLE";
  ld.size = size;
  ld.size_y = sizeY;
  ld.energy = energy;
  ld.color = color;
  const ob = D.objects.new(name, ld);
  s.collection.objects.link(ob);
  ob.location = location;
  ob.rotation_euler = Vector(target).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
  return ob;
}

areaLight("KeySoftbox", [-3.8, -4.2, 5.6], [-0.35, 0.0, 0.90], 4.5, 3.2, 1050.0, [1.0, 0.84, 0.70]);
areaLight("FillSoftbox", [3.8, -3.6, 3.4], [0.35, 0.0, 0.90], 3.5, 2.6, 460.0, [0.58, 0.74, 1.0]);
areaLight("RimSoftbox", [0.4, 3.4, 4.6], [0.0, 0.0, 1.0], 3.2, 2.0, 980.0, [0.62, 0.82, 1.0]);

const camData = D.cameras.new("StudioCamera");
camData.lens = 50.0;
camData.sensor_width = 36.0;
camData.clip_start = 0.05;
camData.clip_end = 100.0;
const cam = D.objects.new("StudioCamera", camData);
s.collection.objects.link(cam);
s.camera = cam;
cam.location = [-0.30, -6.05, 3.34];
cam.rotation_euler = Vector([-0.30, 0.0, 0.98]).sub(cam.location).to_track_quat("-Z", "Y").to_euler();

// ---------------------------------------------------------------------------
// GPU soft-body solves (one per body so each gets its own preset/resolution)
// ---------------------------------------------------------------------------
C.view_layer.update();
s.frame_set(1);

const jellyReceipt = await ba.softbody.solve({
  objects: ["JellyBlock"], frames: FRAMES, preset: "jelly", friction: 0.53, damping: 2.8, resolution: 7, iterations: 2, solver: "GPU"
});
const cushionReceipt = await ba.softbody.solve({
  objects: ["PlushCushion"], frames: FRAMES, preset: "cushion_foam", resolution: 10, iterations: 2, solver: "GPU"
});

s.frame_set(1);
C.view_layer.update();

function summarize(receipt) {
  if (!receipt) return null;
  return {
    solver: receipt.solver,
    solver_used: receipt.solver_used,
    count: receipt.count,
    frame_start: receipt.frame_start,
    frame_end: receipt.frame_end,
    elapsed_ms: receipt.elapsed_ms,
    errors: receipt.errors
  };
}
return {
  frames: FRAMES,
  fps: FPS,
  resolution: [s.render.resolution_x, s.render.resolution_y],
  softbodies: { jelly: summarize(jellyReceipt), cushion: summarize(cushionReceipt) },
  scene: {
    objects: Array.from(s.objects).map((o) => o.name),
    anchor_vertices: anchorIndices.length,
    camera: cam.name,
    engine: s.render.engine
  }
};
