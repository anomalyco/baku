// Dense real-Blender 5.3 oracle fixture: 100k triangles, UVs, corner colors,
// sharp faces, 3 material slots, Array modifier, Principled+Noise+Bump graph,
// second mesh object, camera, two lights and a node world.
const NX = 250, NY = 200;               // 250*200*2 = 100000 triangles
const NV = (NX + 1) * (NY + 1), NT = NX * NY * 2;
const positions = new Float32Array(NV * 3);
const faceSizes = new Int32Array(NT).fill(3);
const faceVerts = new Int32Array(NT * 3);
const uvs = new Float32Array(NT * 3 * 2);
const colors = new Float32Array(NT * 3 * 4);
const matIdx = new Int32Array(NT);

for (let y = 0; y <= NY; y++) {
  for (let x = 0; x <= NX; x++) {
    const i = (y * (NX + 1) + x) * 3;
    const px = (x / NX - 0.5) * 10, py = (y / NY - 0.5) * 8;
    const pz = 0.35 * Math.sin(px * 1.1) * Math.cos(py * 0.9) + 0.08 * Math.sin(px * 4.7 + py * 2.3);
    positions[i] = px; positions[i + 1] = py; positions[i + 2] = pz;
  }
}
let t = 0;
const putCorner = (vi, u, v, c) => {
  const ci = t * 3 + c;
  faceVerts[ci] = vi;
  uvs[ci * 2] = u; uvs[ci * 2 + 1] = v;
  const o = ci * 4;
  colors[o] = 0.5 + 0.5 * u;
  colors[o + 1] = 0.5 + 0.5 * v;
  colors[o + 2] = (t % 17) / 16;
  colors[o + 3] = 1.0;
};
for (let y = 0; y < NY; y++) {
  for (let x = 0; x < NX; x++) {
    const v00 = y * (NX + 1) + x, v10 = v00 + 1, v01 = v00 + NX + 1, v11 = v01 + 1;
    const u0 = x / NX, u1 = (x + 1) / NX, v0 = y / NY, v1 = (y + 1) / NY;
    matIdx[t] = (x + y) % 3;
    putCorner(v00, u0, v0, 0); putCorner(v10, u1, v0, 1); putCorner(v11, u1, v1, 2); t++;
    matIdx[t] = (x + y + 1) % 3;
    putCorner(v00, u0, v0, 0); putCorner(v11, u1, v1, 1); putCorner(v01, u0, v1, 2); t++;
  }
}

function nodeMaterial(name, base, rough, metal) {
  const mat = D.materials.new(name);
  mat.use_nodes = true;
  const nt = mat.node_tree;
  const bsdf = nt.nodes.get('Principled BSDF');
  bsdf.inputs['Base Color'].default_value = base;
  bsdf.inputs['Roughness'].default_value = rough;
  bsdf.inputs['Metallic'].default_value = metal;
  return {mat, nt, bsdf};
}
const a = nodeMaterial('DenseMat', [0.12, 0.34, 0.78, 1.0], 0.38, 0.15);
const noise = a.nt.nodes.new('ShaderNodeTexNoise'); noise.name = 'Noise Texture'; noise.location = [-520, 80];
const bump = a.nt.nodes.new('ShaderNodeBump'); bump.name = 'Bump'; bump.location = [-220, -40];
noise.inputs['Scale'].default_value = 7.5;
noise.inputs['Detail'].default_value = 3.0;
noise.inputs['Roughness'].default_value = 0.55;
bump.inputs['Strength'].default_value = 0.45;
bump.inputs['Distance'].default_value = 0.08;
a.nt.links.new(noise.outputs['Factor'], bump.inputs['Height']);
a.nt.links.new(bump.outputs['Normal'], a.bsdf.inputs['Normal']);
const b = nodeMaterial('AltMat', [0.75, 0.22, 0.12, 1.0], 0.6, 0.0);
const c = nodeMaterial('AccentMat', [0.18, 0.72, 0.35, 1.0], 0.25, 0.4);

const denseMesh = D.meshes.new('DenseMesh');
const dense = D.objects.new('Dense', denseMesh);
C.scene.collection.objects.link(dense);
denseMesh.materials.append(a.mat);
denseMesh.materials.append(b.mat);
denseMesh.materials.append(c.mat);
await bulk.mesh_upload({
  object: 'Dense', positions, face_sizes: faceSizes, face_vertices: faceVerts,
  uvs, uv_name: 'UVMap', colors, color_name: 'Color', color_domain: 'CORNER',
  material_indices: matIdx, smooth: false,
});
// Mix of flat (sharp_face true) and smooth faces; RNA stores the sharp_face layer.
for (let i = 0; i < NT; i += 7) denseMesh.polygons[i].use_smooth = true;
const mod = dense.modifiers.new('DenseArray', 'ARRAY');
mod.count = 2;
mod.use_relative_offset = false;
mod.use_constant_offset = true;
mod.constant_offset_displace = [0.0, 0.0, 0.05];

// Second mesh object: a small triangulated box.
const boxPos = new Float32Array([
  -1,-1,-1, 1,-1,-1, 1,1,-1, -1,1,-1,
  -1,-1, 1, 1,-1, 1, 1,1, 1, -1,1, 1,
]);
const boxTris = new Int32Array([
  0,2,1, 0,3,2, 4,5,6, 4,6,7,
  0,1,5, 0,5,4, 1,2,6, 1,6,5,
  2,3,7, 2,7,6, 3,0,4, 3,4,7,
]);
const boxUV = new Float32Array(72);
for (let i = 0; i < 12; i++) {
  boxUV[i * 6 + 0] = 0; boxUV[i * 6 + 1] = 0;
  boxUV[i * 6 + 2] = 1; boxUV[i * 6 + 3] = 0;
  boxUV[i * 6 + 4] = 0.5; boxUV[i * 6 + 5] = 1;
}
const boxCol = new Float32Array(144);
for (let i = 0; i < 12; i++) {
  boxCol[i * 12 + 0] = (i % 3) / 2; boxCol[i * 12 + 1] = 0.25; boxCol[i * 12 + 2] = 0.75; boxCol[i * 12 + 3] = 1;
  boxCol[i * 12 + 4] = (i % 3) / 2; boxCol[i * 12 + 5] = 0.25; boxCol[i * 12 + 6] = 0.75; boxCol[i * 12 + 7] = 1;
  boxCol[i * 12 + 8] = (i % 3) / 2; boxCol[i * 12 + 9] = 0.25; boxCol[i * 12 + 10] = 0.75; boxCol[i * 12 + 11] = 1;
}
const boxMesh = D.meshes.new('AccentMesh');
const box = D.objects.new('Accent', boxMesh);
C.scene.collection.objects.link(box);
boxMesh.materials.append(c.mat);
await bulk.mesh_upload({
  object: 'Accent', positions: boxPos, face_sizes: new Int32Array(12).fill(3),
  face_vertices: boxTris, uvs: boxUV, uv_name: 'UVMap', colors: boxCol,
  color_name: 'Color', color_domain: 'CORNER', material_indices: new Int32Array(12), smooth: false,
});
box.location = [0.0, 0.0, 1.15];
box.rotation_euler = [0.25, 0.15, 0.5];
box.scale = [0.55, 0.45, 0.35];
const bevel = box.modifiers.new('AccentBevel', 'BEVEL');
bevel.width = 0.08;
bevel.segments = 2;

const camData = D.cameras.new('Camera');
const cam = D.objects.new('Camera', camData);
C.scene.collection.objects.link(cam);
cam.location = [8.5, -9.5, 6.25];
cam.rotation_euler = [1.08, 0.0, 0.73];
camData.lens = 50.0;
camData.sensor_width = 36.0;
camData.clip_start = 0.1;
camData.clip_end = 250.0;
C.scene.camera = cam;

const keyData = D.lights.new('KeyLight', 'AREA');
const key = D.objects.new('KeyLight', keyData);
C.scene.collection.objects.link(key);
key.location = [4.0, -4.5, 7.0];
key.rotation_euler = [0.55, 0.0, 0.72];
keyData.energy = 850.0;
keyData.color = [1.0, 0.84, 0.68];
keyData.shape = 'DISK';
keyData.size = 4.5;
const sunData = D.lights.new('SunLight', 'SUN');
const sun = D.objects.new('SunLight', sunData);
C.scene.collection.objects.link(sun);
sun.location = [-3.0, 2.0, 9.0];
sun.rotation_euler = [0.35, 0.15, -0.4];
sunData.energy = 2.25;
sunData.color = [0.78, 0.88, 1.0];
sunData.angle = 0.09;

const world = D.worlds.new('DenseWorld');
world.use_nodes = true;
C.scene.world = world;
const wnt = world.node_tree;
const bg = wnt.nodes.get('Background');
bg.inputs['Color'].default_value = [0.045, 0.075, 0.12, 1.0];
bg.inputs['Strength'].default_value = 0.42;

// Hash the actual RNA buffers returned by Blender, independent of the codec.
function hash(a) {
  let h = 0x811c9dc5;
  for (const byte of new Uint8Array(a.buffer, a.byteOffset, a.byteLength)) {
    h = Math.imul(h ^ byte, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}
const result = {};
for (const object of ["Accent", "Dense"]) {
  const mesh = await bulk.mesh_read({object, evaluated: false});
  result[object + "Mesh"] = [
    mesh.positions, mesh.face_vertices, mesh.face_sizes, mesh.uvs, mesh.material_indices, mesh.colors, mesh.normals,
  ].map(hash);
}
return result;
