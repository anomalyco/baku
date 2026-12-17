fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
  let offsets_base = data[0u];
  let counts_base = data[1u];
  let neighbors_base = data[2u];
  let roles_base = data[3u];
  let divs_base = data[4u];

  let off = data[offsets_base + i];
  let cnt = data[counts_base + i];
  let p = point(base, i);
  var delta = vec3<f32>(0.0, 0.0, 0.0);

  for (var k: u32 = 0u; k < cnt; k = k + 1u) {
    let idx = off + k;
    let j = data[neighbors_base + idx];
    let role = data[roles_base + idx];
    let q = point(base, j);
    if (role == 0u) {
      let edge_dir = q - p;
      delta = delta + edge_dir;
    } else {
      let edge_dir = p - q;
      delta = delta - edge_dir;
    }
  }

  let div = f(divs_base + i);
  return p + delta * div;
}
