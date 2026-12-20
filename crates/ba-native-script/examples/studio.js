// Darkline commercial studio: a bevelled titanium smartphone with a glowing
// image-textured screen, floating 3D kinetic type, an orbiting hero camera and a
// three-point softbox rig over a Principled + procedural Noise + Bump floor.
// Pure bpy.js (no ba scene helpers); saves the .blend with ba.session.save.

if (!params || !params.image) throw new Error("studio.js requires params.image (real PNG path)");
if (!params.blend) throw new Error("studio.js requires params.blend (output .blend path)");

const M = mathutils;
const Vector = M.Vector;

const scene = C.scene;
for (const ob of Array.from(D.objects)) D.objects.remove(ob, { do_unlink: true });

scene.frame_start = 1;
scene.frame_end = 60;
scene.render.fps = 24;
scene.render.fps_base = 1.0;
scene.render.resolution_x = 1920;
scene.render.resolution_y = 1080;
scene.render.resolution_percentage = 100;
scene.render.engine = "CYCLES";
scene.cycles.samples = 64;
scene.cycles.use_denoising = true;

const round = (v) => Math.round(v * 1e6) / 1e6;

function input(node, name, value) {
  const sock = node.inputs.get(name);
  if (!sock) throw new Error("missing node input: " + name);
  sock.default_value = value;
  return sock;
}

function makeMaterial(name, baseColor, metallic, roughness, extra = {}) {
  const mat = D.materials.new(name);
  mat.use_nodes = true;
  mat.diffuse_color = baseColor;
  const nt = mat.node_tree;
  const bsdf = nt.nodes.get("Principled BSDF");
  input(bsdf, "Base Color", baseColor);
  input(bsdf, "Metallic", metallic);
  input(bsdf, "Roughness", roughness);
  for (const key of Object.keys(extra)) input(bsdf, key, extra[key]);
  return { mat, nt, bsdf };
}

// Materials -----------------------------------------------------------------
const titanium = makeMaterial(
  "Darkline Titanium",
  [0.045, 0.052, 0.068, 1.0],
  0.88,
  0.24,
  { "Coat Weight": 0.28 }
);

const glowBlue = makeMaterial(
  "Darkline Title Glow",
  [0.015, 0.11, 0.22, 1.0],
  0.15,
  0.2,
  {
    "Emission Color": [0.18, 0.62, 1.0, 1.0],
    "Emission Strength": 5.5,
    "Coat Weight": 0.35
  }
);

const glowAmber = makeMaterial(
  "Darkline Tagline Glow",
  [0.22, 0.09, 0.015, 1.0],
  0.1,
  0.24,
  {
    "Emission Color": [1.0, 0.42, 0.12, 1.0],
    "Emission Strength": 4.0
  }
);

// Principled + Noise Texture + Bump studio floor.
const floorBuild = makeMaterial(
  "Darkline Studio Floor",
  [0.022, 0.027, 0.038, 1.0],
  0.18,
  0.32
);
{
  const fnt = floorBuild.nt;
  const fbsdf = floorBuild.bsdf;
  const noise = fnt.nodes.new("ShaderNodeTexNoise");
  input(noise, "Scale", 34.0);
  input(noise, "Detail", 6.0);
  input(noise, "Roughness", 0.58);

  const bump = fnt.nodes.new("ShaderNodeBump");
  input(bump, "Strength", 0.22);

  fnt.links.new(noise.outputs.get("Fac"), bump.inputs.get("Height"));
  fnt.links.new(bump.outputs.get("Normal"), fbsdf.inputs.get("Normal"));
}

// Glowing image-textured smartphone screen.
const screenImage = D.images.load(params.image);
screenImage.name = "DarklineScreenArt";
const screenBuild = makeMaterial(
  "Darkline Screen",
  [0.006, 0.008, 0.012, 1.0],
  0.0,
  0.085,
  { "Emission Strength": 4.2, "Coat Weight": 0.45 }
);
{
  const snt = screenBuild.nt;
  const sbsdf = screenBuild.bsdf;
  const tex = snt.nodes.new("ShaderNodeTexImage");
  tex.image = screenImage;
  snt.links.new(tex.outputs.get("Color"), sbsdf.inputs.get("Base Color"));
  snt.links.new(tex.outputs.get("Color"), sbsdf.inputs.get("Emission Color"));
}

// Geometry ------------------------------------------------------------------
const PHONE_X = 0.55;
const PHONE_Z = 1.85;

await bpy.ops.mesh.primitive_cube_add({ size: 1, location: [PHONE_X, 0, PHONE_Z] });
const phone = C.active_object;
phone.name = "Phone";
phone.data.name = "PhoneBody";
phone.scale = [1.42, 0.16, 3.0];
await bpy.ops.object.transform_apply({ location: false, rotation: false, scale: true }, { object: phone });

const bevel = phone.modifiers.new("Bevel", "BEVEL");
bevel.width = 0.065;
bevel.segments = 1;
bevel.limit_method = "ANGLE";
bevel.angle_limit = Math.PI / 6;
const bevelApply = await bpy.ops.object.modifier_apply({ modifier: "Bevel" }, { object: phone });
phone.data.materials.append(titanium.mat);

await bpy.ops.mesh.primitive_plane_add({
  size: 1,
  location: [PHONE_X, -0.0825, PHONE_Z],
  rotation: [Math.PI / 2, 0, 0]
});
const screen = C.active_object;
screen.name = "Screen";
screen.data.name = "ScreenGlass";
screen.scale = [1.3, 2.86, 1.0];
await bpy.ops.object.transform_apply({ location: false, rotation: false, scale: true }, { object: screen });
screen.data.materials.append(screenBuild.mat);

await bpy.ops.mesh.primitive_plane_add({ size: 24, location: [0, 0, 0] });
const floor = C.active_object;
floor.name = "StudioFloor";
floor.data.name = "StudioFloorMesh";
floor.data.materials.append(floorBuild.mat);

function addTitle(name, body, size, extrude, location, material) {
  const curve = D.curves.new(name + "Curve", "FONT");
  curve.body = body;
  curve.align_x = "CENTER";
  curve.align_y = "CENTER";
  curve.size = size;
  curve.extrude = extrude;
  const ob = D.objects.new(name, curve);
  scene.collection.objects.link(ob);
  ob.location = location;
  ob.rotation_euler = [Math.PI / 2, 0, 0];
  ob.data.materials.append(material);
  return ob;
}

const title = addTitle(
  "Title",
  "DARKLINE",
  0.34,
  0.075,
  [-1.55, -0.12, 2.26],
  glowBlue.mat
);
const tagline = addTitle(
  "Tagline",
  "OWN THE NIGHT",
  0.145,
  0.03,
  [-1.55, -0.16, 1.72],
  glowAmber.mat
);

// Floating kinetic typography, keyed on each frame across 1..60.
for (let frame = 1; frame <= 60; frame++) {
  const t = (frame - 1) / 59;
  const w = 2 * Math.PI * t;

  title.location = [
    -1.55 + 0.055 * Math.sin(w),
    -0.12 + 0.03 * Math.cos(w),
    2.26 + 0.15 * Math.sin(w + 0.45)
  ];
  title.rotation_euler = [
    Math.PI / 2 + 0.055 * Math.sin(w + 0.8),
    0.09 * Math.sin(w),
    -0.12 + 0.075 * Math.sin(w + 0.25)
  ];
  const sTitle = 1.0 + 0.035 * Math.sin(w + 1.1);
  title.scale = [sTitle, sTitle, sTitle];
  title.keyframe_insert("location", { frame });
  title.keyframe_insert("rotation_euler", { frame });
  title.keyframe_insert("scale", { frame });

  tagline.location = [
    -1.55 - 0.04 * Math.sin(w + 0.3),
    -0.16 + 0.025 * Math.sin(w + 1.2),
    1.72 + 0.11 * Math.sin(w + 2.0)
  ];
  tagline.rotation_euler = [
    Math.PI / 2 + 0.04 * Math.sin(w + 2.1),
    0.06 * Math.sin(w + 1.0),
    -0.12 - 0.06 * Math.sin(w + 1.5)
  ];
  const sTag = 1.0 + 0.025 * Math.sin(w + 2.5);
  tagline.scale = [sTag, sTag, sTag];
  tagline.keyframe_insert("location", { frame });
  tagline.keyframe_insert("rotation_euler", { frame });
  tagline.keyframe_insert("scale", { frame });
}

// Three-point studio softbox rig, aimed with to_track_quat.
function addAreaLight(name, location, target, energy, color, size, sizeY) {
  const data = D.lights.new(name, "AREA");
  data.shape = "RECTANGLE";
  data.size = size;
  data.size_y = sizeY;
  data.energy = energy;
  data.color = color;
  const ob = D.objects.new(name, data);
  scene.collection.objects.link(ob);
  ob.location = location;
  const pos = Vector(location);
  const aim = Vector(target).sub(pos);
  ob.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler();
  return ob;
}

const keyLight = addAreaLight(
  "Key Softbox",
  [-4.2, -4.7, 5.5],
  [0.1, 0.0, 1.8],
  980.0,
  [1.0, 0.84, 0.70],
  4.2,
  3.0
);
const fillLight = addAreaLight(
  "Fill Softbox",
  [4.4, -4.1, 3.5],
  [0.2, 0.0, 1.7],
  460.0,
  [0.52, 0.70, 1.0],
  3.8,
  2.6
);
const rimLight = addAreaLight(
  "Rim Softbox",
  [0.3, 4.3, 5.0],
  [0.2, 0.1, 2.0],
  1250.0,
  [0.48, 0.78, 1.0],
  3.0,
  1.8
);

// Orbiting hero camera, keyed on every frame 1..60.
const camData = D.cameras.new("StudioCamera");
camData.lens = 50.0;
camData.sensor_width = 36.0;
camData.clip_start = 0.1;
camData.clip_end = 100.0;
const camera = D.objects.new("StudioCamera", camData);
scene.collection.objects.link(camera);
scene.camera = camera;

const CAM_TARGET = [-0.45, 0.0, 1.73];
const targetVec = Vector(CAM_TARGET);
for (let frame = 1; frame <= 60; frame++) {
  const t = (frame - 1) / 59;
  const phi = (t - 0.5) * 0.80;
  const radius = 8.8 - 0.35 * Math.sin(Math.PI * t);
  const pos = Vector([
    CAM_TARGET[0] + radius * Math.sin(phi),
    -radius * Math.cos(phi),
    3.10 + 0.62 * Math.sin(Math.PI * t)
  ]);
  camera.location = pos;
  camera.rotation_euler = targetVec.sub(pos).to_track_quat("-Z", "Y").to_euler();
  camera.keyframe_insert("location", { frame });
  camera.keyframe_insert("rotation_euler", { frame });
}

// Sampling ------------------------------------------------------------------
function xyz(v) {
  return [round(v[0]), round(v[1]), round(v[2])];
}
function transformOf(ob) {
  return {
    location: xyz(ob.location),
    rotation_euler: xyz(ob.rotation_euler),
    scale: xyz(ob.scale)
  };
}
function meshCounts() {
  let objects = 0;
  let vertices = 0;
  let edges = 0;
  let polygons = 0;
  for (const ob of Array.from(scene.objects)) {
    if (ob.type !== "MESH") continue;
    objects += 1;
    vertices += ob.data.vertices.length;
    edges += ob.data.edges.length;
    polygons += ob.data.polygons.length;
  }
  return { mesh_objects: objects, vertices, edges, polygons };
}
function perMesh(ob) {
  return {
    vertices: ob.data.vertices.length,
    edges: ob.data.edges.length,
    polygons: ob.data.polygons.length,
    modifiers: ob.modifiers.length
  };
}

const samples = [];
for (const frame of [1, 30, 60]) {
  scene.frame_set(frame);
  C.view_layer.update();
  samples.push({
    frame,
    camera: transformOf(camera),
    phone: transformOf(phone),
    screen: transformOf(screen),
    title: transformOf(title),
    tagline: transformOf(tagline),
    key_light: transformOf(keyLight),
    mesh_counts: {
      total: meshCounts(),
      Phone: perMesh(phone),
      Screen: perMesh(screen),
      StudioFloor: perMesh(floor)
    }
  });
}

scene.frame_set(1);
C.view_layer.update();
await ba.session.save({ path: params.blend });

return {
  scene: {
    frames: [scene.frame_start, scene.frame_end],
    fps: scene.render.fps,
    resolution: [scene.render.resolution_x, scene.render.resolution_y],
    engine: scene.render.engine,
    camera: scene.camera.name
  },
  screen: {
    image: screenImage.name,
    filepath: screenImage.filepath,
    size: [screenImage.size[0], screenImage.size[1]]
  },
  phone: {
    bevel_apply_result: bevelApply,
    modifiers_after_apply: phone.modifiers.length,
    vertices: phone.data.vertices.length,
    polygons: phone.data.polygons.length
  },
  lights: [keyLight.name, fillLight.name, rimLight.name],
  text_objects: [title.name, tagline.name],
  samples
};
