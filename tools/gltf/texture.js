// glTF texture fixture.
//
// One UV-mapped cube with a Principled BSDF whose Base Color, Metallic and
// Roughness come from generated (embedded) images; Emission Color is linked too
// while EMISSION is true. The material is double-sided (use_backface_culling is
// false), so glTF gets "doubleSided": true.
//
// Run it through script.run on a fresh, empty scene (file_reset, 24 fps). It
// builds scene data only and never exports. The caller exports it and compares
// the stock glTF operator (with export_apply, export_cameras, export_lights and
// export_tangents enabled) against the native exporter.
//
// Both images are 4x4 and deliberately nonuniform: every texel differs, so a
// channel mix-up or a wrong image shows up in the exported PNG bytes. The
// metallic/roughness image follows glTF packing: G = roughness, B = metallic.
// Set EMISSION to false to drop the emissive texture/link.
const EMISSION = true;

const W = 4;
const H = 4;

const makeImage = (name, colorspace, shade) => {
  const img = D.images.new(name, W, H);
  img.colorspace_settings.name = colorspace;
  img.alpha_mode = "STRAIGHT";
  const px = new Array(W * H * 4).fill(1);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const c = shade(x, y);
      const i = (y * W + x) * 4;
      px[i] = c[0];
      px[i + 1] = c[1];
      px[i + 2] = c[2];
      px[i + 3] = c[3];
    }
  }
  img.pixels.foreach_set(px);
  return img;
};

// Base color: a different hue at every texel, alpha 1 (the material is opaque).
const baseImg = makeImage("TexBaseColor", "sRGB", (x, y) => [
  (x + 1) / (W + 2),
  (y + 1) / (H + 2),
  ((x + 2 * y) % W) / W,
  1.0,
]);

// Metallic/roughness data: R = occlusion (unused), G = roughness, B = metallic.
const mrImg = makeImage("TexMetalRough", "Non-Color", (x, y) => [
  (x + 1) / (W + 1),
  (y + 1) / (H + 1),
  ((x * 2 + y + 1) % (W + 1)) / (W + 1),
  1.0,
]);

const emitImg = EMISSION
  ? makeImage("TexEmission", "sRGB", (x, y) => [
      0.05 + (0.2 * x) / W,
      0.05 + (0.2 * y) / H,
      0.1 + (0.15 * ((x + y) % W)) / W,
      1.0,
    ])
  : null;

const mat = D.materials.new("PBRTextured");
mat.use_nodes = true;
mat.use_backface_culling = false;

const nt = mat.node_tree;
const all = [...nt.nodes];
let bsdf = null;
let out = null;
for (const n of all) {
  if (n.type === "BSDF_PRINCIPLED") bsdf = n;
  if (n.type === "OUTPUT_MATERIAL") out = n;
}

const texture = (name, image) => {
  const node = nt.nodes.new("ShaderNodeTexImage");
  node.name = name;
  node.label = name;
  node.image = image;
  return node;
};

const baseTex = texture("BaseColorTex", baseImg);
const normalTex = texture(
  "Normal",
  makeImage("Normal", "Non-Color", () => [0.5, 0.5, 1, 1]),
);
const normal = nt.nodes.new("ShaderNodeNormalMap");
normal.inputs.get("Strength").default_value = 0.7;
nt.links.new(normalTex.outputs.get("Color"), normal.inputs.get("Color"));
nt.links.new(normal.outputs.get("Normal"), bsdf.inputs.get("Normal"));
const mrTex = texture("MetalRoughTex", mrImg);
nt.links.new(baseTex.outputs.get("Color"), bsdf.inputs.get("Base Color"));
nt.links.new(mrTex.outputs.get("Color"), bsdf.inputs.get("Metallic"));
nt.links.new(mrTex.outputs.get("Color"), bsdf.inputs.get("Roughness"));

let emitTex = null;
if (EMISSION) {
  emitTex = texture("EmissionTex", emitImg);
  nt.links.new(emitTex.outputs.get("Color"), bsdf.inputs.get("Emission Color"));
  bsdf.inputs.get("Emission Strength").default_value = 1.0;
} else {
  bsdf.inputs.get("Emission Strength").default_value = 0.0;
}

// A cube; faces are ordered -Z, +Z, -Y, +X, +Y, -X.
const half = 0.5;
const verts = [
  [-half, -half, -half],
  [half, -half, -half],
  [half, half, -half],
  [-half, half, -half],
  [-half, -half, half],
  [half, -half, half],
  [half, half, half],
  [-half, half, half],
];
const faces = [
  [0, 3, 2, 1],
  [4, 5, 6, 7],
  [0, 1, 5, 4],
  [1, 2, 6, 5],
  [2, 3, 7, 6],
  [3, 0, 4, 7],
];
const me = D.meshes.new("TexturedCubeMesh");
me.from_pydata(verts, [], faces);

// A 3x2 atlas with padding: each face occupies its own cell and the cells are
// not uniformly sized, so the UVs are nonuniform as well.
const uv = me.uv_layers.new({ name: "UVMap" });
const uvs = new Array(me.loops.length * 2).fill(0);
let loop = 0;
for (let f = 0; f < faces.length; f++) {
  const col = f % 3;
  const row = Math.floor(f / 3);
  const u0 = 0.02 + col / 3;
  const v0 = 0.02 + row / 2;
  const du = 1 / 3 - 0.04 - 0.01 * col;
  const dv = 1 / 2 - 0.04 - 0.01 * row;
  for (let k = 0; k < faces[f].length; k++) {
    const cu = k === 1 || k === 2 ? 1 : 0;
    const cv = k >= 2 ? 1 : 0;
    uvs[loop * 2] = u0 + cu * du;
    uvs[loop * 2 + 1] = v0 + cv * dv;
    loop++;
  }
}
uv.data.foreach_set("uv", uvs);
uv.active_render = true;

me.materials.append(mat);
const ob = D.objects.new("TexturedCube", me);
C.scene.collection.objects.link(ob);

return {
  object: ob.name,
  mesh: me.name,
  uv: [uv.name, me.loops.length, uv.active_render],
  material: mat.name,
  double_sided: !mat.use_backface_culling,
  emission: EMISSION,
  images: [
    [baseImg.name, baseImg.colorspace_settings.name],
    [mrImg.name, mrImg.colorspace_settings.name],
    [emitImg ? emitImg.name : null, emitImg ? emitImg.colorspace_settings.name : null],
  ],
};
