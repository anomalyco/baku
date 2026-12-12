// glTF modifier fixture: a smooth-shaded, UV-mapped cube carrying a level-4
// Catmull-Clark Subdivision Surface modifier. The caller exports it with
// export_apply / apply_modifiers on, so the glTF mesh must be the evaluated
// (subdivided) mesh, not the 8-vertex base cage, and must carry smooth normals,
// TEXCOORD_0 and (with export_tangents) TANGENT.
//
// Run it through script.run on a fresh, empty scene (file_reset, 24 fps). It
// builds scene data only and never exports. The integration test exports this
// scene with the stock glTF operator (export_apply, export_cameras,
// export_lights and export_tangents enabled) and with baku's exporter, then
// compares the two.

const h = 0.5;
const verts = [
  [-h, -h, -h],
  [h, -h, -h],
  [h, h, -h],
  [-h, h, -h],
  [-h, -h, h],
  [h, -h, h],
  [h, h, h],
  [-h, h, h],
];
// Winding matches the other fixtures: -Z, +Z, -Y, +X, +Y, -X.
const faces = [
  [0, 3, 2, 1],
  [4, 5, 6, 7],
  [0, 1, 5, 4],
  [1, 2, 6, 5],
  [2, 3, 7, 6],
  [3, 0, 4, 7],
];

const me = D.meshes.new("ModifierCubeMesh");
me.from_pydata(verts, [], faces);

// Smooth shading: the cage's faces are smooth, and Subdivision Surface keeps
// the flag on every generated face, so the evaluated normals are smooth too.
for (const poly of me.polygons) poly.use_smooth = true;

// One UV island per face, laid out in a padded 3x2 atlas. Distinct islands make
// the seams explicit and keep the UVs unambiguous for tangent generation.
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

const ob = D.objects.new("ModifierCube", me);
C.scene.collection.objects.link(ob);

// Level 4 Catmull-Clark: the evaluated mesh has 1538 vertices and 1536 quads
// (3072 exported triangles) where the cage has 8 vertices and 6 quads. Viewport
// levels are what the exporter applies, so both levels and render levels are 4.
const mod = ob.modifiers.new("Subdivision", "SUBSURF");
mod.subdivision_type = "CATMULL_CLARK";
mod.levels = 4;
mod.render_levels = 4;

return {
  object: ob.name,
  mesh: me.name,
  modifier: [mod.name, mod.type],
  levels: [mod.levels, mod.render_levels],
  smooth: [...me.polygons].every((poly) => poly.use_smooth),
  uv: [uv.name, me.loops.length],
  base: [me.vertices.length, me.polygons.length],
};
