// Catmull-Clark Subdivision Surface positions, combined sparse table.
// Packed layout (all words raw u32; floats read via f()):
//   data[0] = offsets_base (per-output-vertex term offsets, count + 1 u32)
//   data[1] = entries_base (term entries, 2 u32 each: vertex index, weight bits)
//   data[2] = output vertex count
//   data[3] = total term count
// Entry k holds a source vertex index and an f32 weight. evaluate() returns
// sum_j point(base, v_j) * w_j, which is the Blender subdivision surface
// position at output vertex i.

fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
  let offsets = data[0u];
  let entries = data[1u];
  let start = data[offsets + i];
  let end = data[offsets + i + 1u];
  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var k: u32 = start; k < end; k = k + 1u) {
    let e = entries + 2u * k;
    let vi = data[e];
    let w = f(e + 1u);
    acc = acc + point(base, vi) * w;
  }
  return acc;
}
