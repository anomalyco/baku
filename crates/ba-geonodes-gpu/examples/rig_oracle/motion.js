// Apply only to a disposable copy of a production rig. The neck keys exercise
// the automatic end handle of the six-segment chest B-Bone.
const actor = D.objects.get(params.rig);
const root = actor.pose.bones.get("root");
const neck = actor.pose.bones.get("neck");
for (const [frame, v] of [[1, 0], [23, 0.85], [47, 0.4], [83, -0.95], [120, 0.5]]) {
  const a = params.sign * v;
  root.rotation_euler = [0.07 * a, -0.11 * a, 0.33 * a];
  root.location = [0.12 * a, 0.03 * v, -0.07 * v];
  neck.rotation_euler = [-0.2 * v, 0.13 * a, 0.04 * v];
  root.keyframe_insert("rotation_euler", -1, frame);
  root.keyframe_insert("location", -1, frame);
  neck.keyframe_insert("rotation_euler", -1, frame);
}
C.scene.frame_set(1);
return await ba.session.save({path: params.out});
