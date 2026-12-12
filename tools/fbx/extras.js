// FBX-specific parity fixture: 5-gon prism, Area light, bone-parented object,
// camera focal-length animation, and ShaderNodeMapping UV transform.
const scene = C.scene;
scene.frame_start = 1;
scene.frame_end = 8;

// 1. 5-gon prism (n-gons preserved in FBX without forced triangulation)
const verts = [];
for (let k = 0; k < 5; k++) {
  const a = (k * 2 * Math.PI) / 5;
  verts.push([Math.cos(a), Math.sin(a), 0]);
}
for (let k = 0; k < 5; k++) {
  const a = (k * 2 * Math.PI) / 5;
  verts.push([Math.cos(a), Math.sin(a), 1.5]);
}
const faces = [
  [4, 3, 2, 1, 0],
  [5, 6, 7, 8, 9],
];
for (let k = 0; k < 5; k++) {
  const n = (k + 1) % 5;
  faces.push([k, n, n + 5, k + 5]);
}
const prismMesh = D.meshes.new("PrismMesh");
prismMesh.from_pydata(verts, [], faces);
const prism = D.objects.new("Prism", prismMesh);
scene.collection.objects.link(prism);
prism.location = [-2, 0, 0];

// 2. Area light with non-white color
const areaData = D.lights.new("StudioArea", "AREA");
areaData.energy = 150;
areaData.color = [0.9, 0.75, 0.5];
const area = D.objects.new("StudioArea", areaData);
scene.collection.objects.link(area);
area.location = [0, -3, 4];

// 3. Armature with a bone-parented prop
const arm = D.armatures.new("PropRig");
const rig = D.objects.new("PropRig", arm);
scene.collection.objects.link(rig);
C.view_layer.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({ mode: "EDIT" }, { object: rig });
const b0 = arm.edit_bones.new("Base");
b0.head = [0, 0, 0];
b0.tail = [0, 0, 1.2];
await bpy.ops.object.mode_set({ mode: "OBJECT" }, { object: rig });
rig.location = [2, 1, 0];

const propMesh = D.meshes.new("PropMesh");
propMesh.from_pydata(
  [
    [-0.2, -0.2, 0],
    [0.2, -0.2, 0],
    [0.2, 0.2, 0],
    [-0.2, 0.2, 0],
  ],
  [],
  [[0, 1, 2, 3]],
);
const prop = D.objects.new("HatProp", propMesh);
scene.collection.objects.link(prop);
prop.parent = rig;
prop.parent_type = "BONE";
prop.parent_bone = "Base";
prop.location = [0, 0.3, 0];

// 4. Camera with animated focal length
const camData = D.cameras.new("ZoomCam");
camData.lens = 35;
const cam = D.objects.new("ZoomCam", camData);
scene.collection.objects.link(cam);
cam.location = [0, -6, 2];
cam.keyframe_insert("location", { frame: 1 });
cam.location = [0, -5, 2.5];
cam.keyframe_insert("location", { frame: 8 });
camData.lens = 35;
camData.keyframe_insert("lens", { frame: 1 });
camData.lens = 85;
camData.keyframe_insert("lens", { frame: 8 });
scene.frame_set(1);
