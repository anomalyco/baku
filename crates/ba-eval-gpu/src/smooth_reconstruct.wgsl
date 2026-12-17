struct SmoothTangent {
  r0: vec3<f32>,
  r1: vec3<f32>,
  r2: vec3<f32>,
  weight: f32,
};

fn smooth_norm(v: vec3<f32>) -> vec3<f32> {
  let d = ((v.x * v.x + v.y * v.y) + v.z * v.z);
  if (d > 1.0e-35) {
    let inv = 1.0 / sqrt(d);
    return vec3<f32>(v.x * inv, v.y * inv, v.z * inv);
  }
  return vec3<f32>(0.0, 0.0, 0.0);
}

fn smooth_cross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    a.y * b.z - a.z * b.y,
    a.z * b.x - a.x * b.z,
    a.x * b.y - a.y * b.x
  );
}

fn smooth_close(a: vec3<f32>, b: vec3<f32>) -> bool {
  let limit: f32 = 1.1920928955078125e-6;
  return abs(a.x - b.x) <= limit &&
         abs(a.y - b.y) <= limit &&
         abs(a.z - b.z) <= limit;
}

fn smooth_acos_approx(x: f32) -> f32 {
  let f = abs(x);
  var m: f32 = 1.0;
  if (f < 1.0) {
    m = 1.0 - (1.0 - f);
  }
  let a = sqrt(1.0 - m) *
      (1.5707963267 + m * (-0.213300989 + m * (0.077980478 + m * (-0.02164095))));
  if (x < 0.0) {
    return 3.141592653589793 - a;
  }
  return a;
}

fn smooth_tangent(prev_dir: vec3<f32>, next_dir: vec3<f32>) -> SmoothTangent {
  var ts: SmoothTangent = SmoothTangent(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    0.0
  );
  if (smooth_close(prev_dir, next_dir)) {
    return ts;
  }
  let r2 = smooth_norm(smooth_cross(prev_dir, next_dir));
  let r0 = smooth_norm(prev_dir + next_dir);
  let r1 = smooth_cross(r2, r0);
  ts.r0 = r0;
  ts.r1 = r1;
  ts.r2 = r2;
  let d = ((next_dir.x * prev_dir.x + next_dir.y * prev_dir.y) +
           next_dir.z * prev_dir.z);
  ts.weight = abs(smooth_acos_approx(d));
  return ts;
}

fn smooth_corner_tangent(
  curr: vec3<f32>,
  prev_pos: vec3<f32>,
  next_pos: vec3<f32>
) -> SmoothTangent {
  let prev_dir = smooth_norm(prev_pos - curr);
  let next_dir = smooth_norm(curr - next_pos);
  return smooth_tangent(prev_dir, next_dir);
}

fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
  let offsets_base = data[0u];
  let counts_base = data[1u];
  let prev_base = data[2u];
  let next_base = data[3u];
  let delta_base = data[4u];
  let scale = f(5u);

  let off = data[offsets_base + i];
  let cnt = data[counts_base + i];
  let p = point(base, i);

  var total_weight: f32 = 0.0;
  for (var k: u32 = 0u; k < cnt; k = k + 1u) {
    let idx = off + k;
    let pv = data[prev_base + idx];
    let nv = data[next_base + idx];
    let ts = smooth_corner_tangent(p, point(base, pv), point(base, nv));
    total_weight = total_weight + ts.weight;
  }

  var result = p;
  if (total_weight > 0.0) {
    for (var k: u32 = 0u; k < cnt; k = k + 1u) {
      let idx = off + k;
      let pv = data[prev_base + idx];
      let nv = data[next_base + idx];
      let ts = smooth_corner_tangent(p, point(base, pv), point(base, nv));
      let weight = ts.weight / total_weight;
      if (weight > 0.0) {
        let db = delta_base + idx * 3u;
        let dl = vec3<f32>(f(db), f(db + 1u), f(db + 2u));
        let delta = vec3<f32>(
          (ts.r0.x * dl.x + ts.r1.x * dl.y) + ts.r2.x * dl.z,
          (ts.r0.y * dl.x + ts.r1.y * dl.y) + ts.r2.y * dl.z,
          (ts.r0.z * dl.x + ts.r1.z * dl.y) + ts.r2.z * dl.z
        );
        let scaled = delta * weight;
        result = result + scaled * scale;
      }
    }
  }
  return result;
}
