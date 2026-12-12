// Two material slots, flat faces, hard UV seams and a perspective camera.
await bpy.ops.mesh.primitive_cube_add();
const cube = C.active_object;
for (const name of ["Gold", "Glass"]) {
  const mat = D.materials.new(name);
  const inputs = mat.node_tree.nodes.get("Principled BSDF").inputs;
  if (name === "Gold") {
    inputs.get("Base Color").default_value = [1, 0.3, 0.05, 1];
    inputs.get("Metallic").default_value = 0.9;
    inputs.get("Roughness").default_value = 0.2;
  } else {
    inputs.get("Alpha").default_value = 0.4;
    mat.use_backface_culling = true;
  }
  cube.data.materials.append(mat);
}
for (const p of cube.data.polygons) p.material_index = p.index % 2;
const camera = D.objects.new("Camera", D.cameras.new("Camera"));
C.scene.collection.objects.link(camera);
camera.location = [0, 0, 5];
