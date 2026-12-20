// Run with ba script.run on a disposable read-only session. The reference
// contains every pose bone and every vertex of every bound mesh, by name.
const rig = D.objects.get(params.rig);
if (!rig || rig.type !== "ARMATURE") throw Error("Missing armature: " + params.rig);
const objects = Array.from(D.objects).filter(o => o.type === "MESH" &&
  Array.from(o.modifiers).some(m => m.type === "ARMATURE" && m.object?.name === rig.name));
if (!objects.length) throw Error("No bound meshes");
const reference = {armature: rig.name, meshes: objects.map(o => o.name), frames: []};
const saved = [];
const start = C.scene.frame_current;
try {
  // Isolate the stack under test. Geometry nodes on the production wardrobe
  // change connectivity; the Rust benchmark consumes the original topology.
  if (params.armature_only) {
    for (const o of objects) {
      for (const m of o.modifiers) {
        if (m.type !== "ARMATURE" && m.show_viewport) {
          saved.push(m);
          m.show_viewport = false;
        }
      }
    }
  }
  for (const frame of [1, 30, 60, 90, 120]) {
    C.scene.frame_set(frame);
    const dg = C.evaluated_depsgraph_get();
    const bones = {}, vertices = {};
    for (const bone of rig.evaluated_get(dg).pose.bones) {
      const m = bone.matrix;
      const flat = [];
      for (let col = 0; col < 4; ++col)
        for (let row = 0; row < 4; ++row) flat.push(m[row][col]);
      bones[bone.name] = flat;
    }
    for (const o of objects) {
      const mesh = o.evaluated_get(dg).data;
      const xyz = new Float32Array(mesh.vertices.length * 3);
      mesh.vertices.foreach_get("co", xyz);
      vertices[o.name] = Array.from(xyz);
    }
    reference.frames.push({frame, bones, vertices});
  }
} finally {
  for (const m of saved) m.show_viewport = true;
  C.scene.frame_set(start);
}
fs.write(params.out, JSON.stringify(reference));
return {armature: rig.name, meshes: reference.meshes, samples: reference.frames.length};
