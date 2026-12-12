// A translated, two-joint rig with different object and mesh origins.
const arm = D.armatures.new("Bind");
const rig = D.objects.new("Bind", arm);
C.scene.collection.objects.link(rig);
C.view_layer.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({ mode: "EDIT" }, { object: rig });
const a = arm.edit_bones.new("Lower");
a.head = [0, 0, 0];
a.tail = [0, 0, 1];
const b = arm.edit_bones.new("Upper");
b.head = [0, 0, 1];
b.tail = [0, 0, 2];
b.parent = a;
await bpy.ops.object.mode_set({ mode: "OBJECT" }, { object: rig });
rig.location = [1, -2, 0];
const me = D.meshes.new("Sheet");
me.from_pydata(
  [
    [-1, 0, 0],
    [1, 0, 0],
    [1, 0, 1],
    [-1, 0, 1],
    [1, 0, 2],
    [-1, 0, 2],
  ],
  [],
  [
    [0, 1, 2, 3],
    [3, 2, 4, 5],
  ],
);
const ob = D.objects.new("Sheet", me);
C.scene.collection.objects.link(ob);
ob.parent = rig;
ob.location = [0, 0.5, 0];
ob.vertex_groups.new({ name: "Lower" });
ob.vertex_groups.new({ name: "Upper" });
bulk.vertex_groups({
  object: "Sheet",
  groups: [
    { name: "Lower", weights: new Float32Array([1, 1, 0.4, 0.4, 0, 0]) },
    { name: "Upper", weights: new Float32Array([0, 0, 0.6, 0.6, 1, 1]) },
  ],
});
ob.modifiers.new("Armature", "ARMATURE").object = rig;
const tip = rig.pose.bones.get("Upper");
tip.rotation_mode = "XYZ";
for (const [frame, value] of [
  [1, 0],
  [4, 0.7],
  [9, -0.2],
]) {
  tip.rotation_euler = [value, 0, 0];
  tip.keyframe_insert("rotation_euler", { frame });
}
C.scene.frame_set(1);
