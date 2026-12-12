// Parent-relative transforms, camera sensor fit, punctual lighting and colour.
const parent = D.objects.new("Pivot", null);
C.scene.collection.objects.link(parent);
parent.location = [-2, 3, 1];
parent.rotation_euler = [0.1, 0.2, 0.3];
const cam = D.cameras.new("Portrait");
cam.type = "ORTHO";
cam.ortho_scale = 4;
for (const data of [cam, D.lights.new("Sun", "SUN"), D.lights.new("Spot", "SPOT")]) {
  const ob = D.objects.new(data.name, data);
  C.scene.collection.objects.link(ob);
  ob.parent = parent;
  ob.location = [1, 2, 3];
}
await bpy.ops.mesh.primitive_cube_add();
const ob = C.active_object;
ob.parent = parent;
ob.location = [1, 2, 3];
const me = ob.data;
const colors = me.color_attributes.new("Tint", "FLOAT_COLOR", "CORNER");
for (const c of colors.data) c.color = [0.25, 0.75, 1, 1];
const mat = D.materials.new("Tinted");
me.materials.append(mat);
const nt = mat.node_tree;
const tint = nt.nodes.new("ShaderNodeVertexColor");
tint.layer_name = "Tint";
nt.links.new(tint.outputs.get("Color"), nt.nodes.get("Principled BSDF").inputs.get("Base Color"));
