// glTF morph fixture: a cube with two relative shape keys and keyed object TRS.
// Shape key weights and location/rotation_euler/scale are keyed together on one
// action, three keys each across frames 1-10, at the fresh scene's 24 fps.
// The integration test runs this through script.run and exports it with the stock
// glTF operator (export_apply false, export_cameras, export_lights and
// export_tangents on) to compare with baku's export. No export happens here.

const scene = C.scene;
scene.frame_start = 1;
scene.frame_end = 10;

// A unit cube: shape keys deform the same eight vertices.
const h = 0.5;
const me = D.meshes.new("MorphCubeMesh");
me.from_pydata(
  [
    [-h, -h, -h],
    [h, -h, -h],
    [h, h, -h],
    [-h, h, -h],
    [-h, -h, h],
    [h, -h, h],
    [h, h, h],
    [-h, h, h],
  ],
  [],
  [
    [0, 1, 2, 3],
    [4, 7, 6, 5],
    [0, 4, 5, 1],
    [1, 5, 6, 2],
    [2, 6, 7, 3],
    [3, 7, 4, 0],
  ],
);

// UVs so export_tangents has TEXCOORD_0 to work from.
const uv = me.uv_layers.new({ name: "UVMap" });
const loops = me.loops.length;
const uvs = new Float32Array(loops * 2);
const corners = [0, 0, 1, 0, 1, 1, 0, 1];
for (let i = 0; i < loops; i++) {
  const c = (i % 4) * 2;
  uvs[i * 2] = corners[c];
  uvs[i * 2 + 1] = corners[c + 1];
}
uv.data.foreach_set("uv", uvs);

const ob = D.objects.new("MorphCube", me);
scene.collection.objects.link(ob);

// Two relative shape keys, both measured from Basis.
const basis = ob.shape_key_add({ name: "Basis", from_mix: false });
const wide = ob.shape_key_add({ name: "Wide", from_mix: false });
wide.relative_key = basis;
const tall = ob.shape_key_add({ name: "Tall", from_mix: false });
tall.relative_key = basis;

const n = me.vertices.length;
const baseCo = new Float32Array(n * 3);
me.vertices.foreach_get("co", baseCo);
const wideCo = new Float32Array(n * 3);
const tallCo = new Float32Array(n * 3);
for (let i = 0; i < n; i++) {
  const x = baseCo[i * 3],
    y = baseCo[i * 3 + 1],
    z = baseCo[i * 3 + 2];
  wideCo[i * 3] = x * 1.75;
  wideCo[i * 3 + 1] = y;
  wideCo[i * 3 + 2] = z;
  tallCo[i * 3] = x;
  tallCo[i * 3 + 1] = y;
  tallCo[i * 3 + 2] = z + (z > 0 ? 0.75 : 0);
}
wide.data.foreach_set("co", wideCo);
tall.data.foreach_set("co", tallCo);

const sk = me.shape_keys;
sk.use_relative = true;

// One action holds both the object transform slot and the shape key slot, so the
// exporter writes a single glTF animation with TRS and morph weight channels.
ob.animation_data_create();
const act = D.actions.new("Morph");
ob.animation_data.action = act;

const poses = [
  { frame: 1, location: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
  { frame: 5, location: [1.5, 0.5, 0.75], rotation: [0, 0, Math.PI / 4], scale: [1.5, 1, 0.75] },
  { frame: 10, location: [3, 0, 0], rotation: [Math.PI / 6, Math.PI / 9, 0], scale: [0.5, 2, 1] },
];
for (const p of poses) {
  ob.location = p.location;
  ob.rotation_euler = p.rotation;
  ob.scale = p.scale;
  ob.keyframe_insert("location", { frame: p.frame });
  ob.keyframe_insert("rotation_euler", { frame: p.frame });
  ob.keyframe_insert("scale", { frame: p.frame });
}

sk.animation_data_create();
sk.animation_data.action = act;

const weights = [
  { frame: 1, wide: 0, tall: 0 },
  { frame: 5, wide: 1, tall: 0.5 },
  { frame: 10, wide: 0.25, tall: 1 },
];
for (const w of weights) {
  wide.value = w.wide;
  wide.keyframe_insert("value", { frame: w.frame });
  tall.value = w.tall;
  tall.keyframe_insert("value", { frame: w.frame });
}

// Leave the scene at frame 1 so the exported node rest transform is the identity.
scene.frame_set(1);

return {
  object: ob.name,
  mesh: me.name,
  shape_keys: sk.key_blocks.keys(),
  action: act.name,
  frames: [1, 5, 10],
  frame_range: [scene.frame_start, scene.frame_end],
};
