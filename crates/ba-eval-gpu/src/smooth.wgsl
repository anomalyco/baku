fn smooth_mid(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    0.5 * (a.x + b.x),
    0.5 * (a.y + b.y),
    0.5 * (a.z + b.z)
  );
}

fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
  let offsets_base = data[3u];
  let counts_base = data[4u];
  let inv_counts_base = data[5u];
  let neighbors_base = data[6u];

  let off = data[offsets_base + i];
  let cnt = data[counts_base + i];
  let p = point(base, i);
  var accum = vec3<f32>(0.0, 0.0, 0.0);

  for (var k: u32 = 0u; k < cnt; k = k + 1u) {
    let j = data[neighbors_base + off + k];
    let q = point(base, j);
    accum = accum + smooth_mid(p, q);
  }

  if (cnt > 0u) {
    let inv = f(inv_counts_base + i);
    accum = accum * inv;
  }

  let fac_new = f(0u);
  let fac_orig = f(1u);
  let mask = data[2u];
  var r = p;
  if ((mask & 1u) != 0u) {
    r.x = fac_orig * p.x + fac_new * accum.x;
  }
  if ((mask & 2u) != 0u) {
    r.y = fac_orig * p.y + fac_new * accum.y;
  }
  if ((mask & 4u) != 0u) {
    r.z = fac_orig * p.z + fac_new * accum.z;
  }
  return r;
}
