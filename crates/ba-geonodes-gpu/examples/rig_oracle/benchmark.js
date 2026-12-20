// Benchmark only warm, evaluated playback. Forcing an evaluated vertex each
// frame guards against timing a write to the timeline without mesh evaluation.
const object = D.objects.get(params.mesh);
if (!object || object.type !== "MESH") throw Error("Specify a mesh");
const scene = C.scene;
const saved = scene.frame_current;
function sample(frame) {
  scene.frame_set(frame);
  const mesh = object.evaluated_get(C.evaluated_depsgraph_get()).data;
  return mesh.vertices[0].co.x;
}
let checksum = 0;
try {
  sample(0);
  const start = Date.now();
  for (let i = 1; i <= 120; ++i) checksum += sample(i);
  const elapsed_ms = Date.now() - start;
  return {frames: 120, elapsed_ms, checksum};
} finally {
  scene.frame_set(saved);
}
