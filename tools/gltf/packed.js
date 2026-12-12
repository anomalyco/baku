// Two independent data maps must be packed into G (roughness) and B (metallic).
await bpy.ops.mesh.primitive_cube_add();
const ob = C.active_object;
const mat = D.materials.new("PBR");
ob.data.materials.append(mat);
const { nodes, links } = mat.node_tree;
const bsdf = nodes.get("Principled BSDF");
for (const [name, gray] of [
  ["Roughness", 0.4],
  ["Metallic", 0.8],
]) {
  const tex = nodes.new("ShaderNodeTexImage");
  const image = D.images.new(name, 2, 2);
  image.colorspace_settings.name = "Non-Color";
  image.pixels.foreach_set(Array.from({ length: 16 }, (_, i) => (i % 4 === 3 ? 1 : gray)));
  tex.image = image;
  links.new(tex.outputs.get("Color"), bsdf.inputs.get(name));
}
