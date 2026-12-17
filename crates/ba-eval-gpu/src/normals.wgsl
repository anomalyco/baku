// Blender mesh normal evaluation: standard angle-weighted vertex normals,
// Weighted Normal modifier modes (all smooth, no sharp), and normal displace.
// Packed layout (raw u32 words, floats read through common f() helper):
//   data[0] = kind: 0 standard normals, 1 weighted normals, 2 displace
//   data[1] = weighted mode: 0 FACE_AREA, 1 CORNER_ANGLE, 2 FACE_AREA_WITH_ANGLE
//   data[2] = converted Weighted Normal modifier weight (f32 bits)
//   data[3] = Weighted Normal modifier threshold (f32 bits)
//   data[4] = displacement distance (f32 bits)
//   data[5] = word offset of per-vertex incidence offsets (nverts + 1 u32)
//   data[6] = word offset of incidence entries (3 u32 each)
// Incidence entry: face_start, face_len, corner_index. face_start indexes the
// face's vertex list in data; corners are stored in mesh face order.

const BN_PI: f32 = 3.141592653589793;

fn bn_normalize_math(v: vec3<f32>) -> vec3<f32> {
  let d = dot(v, v);
  if (d > 1.0e-35) {
    return v / sqrt(d);
  }
  return vec3<f32>(0.0);
}

fn bn_normalize_v3(v: vec3<f32>) -> vec3<f32> {
  let d = dot(v, v);
  if (d > 1.0e-35) {
    return v * (1.0 / sqrt(d));
  }
  return vec3<f32>(0.0);
}

fn bn_safe_acos_approx(x: f32) -> f32 {
  let fx = abs(x);
  var m = 1.0;
  if (fx < 1.0) {
    m = 1.0 - (1.0 - fx);
  }
  let a = sqrt(1.0 - m) *
    (1.5707963267 + m * (-0.213300989 + m * (0.077980478 + m * (-0.02164095))));
  if (x < 0.0) {
    return BN_PI - a;
  }
  return a;
}

fn bn_safe_asin(x: f32) -> f32 {
  return asin(min(max(x, -1.0), 1.0));
}

fn bn_angle_normalized(a: vec3<f32>, b: vec3<f32>) -> f32 {
  if (dot(a, b) >= 0.0) {
    return 2.0 * bn_safe_asin(length(a - b) / 2.0);
  }
  return BN_PI - 2.0 * bn_safe_asin(length(a + b) / 2.0);
}

fn bn_face_newell(base: u32, fstart: u32, flen: u32) -> vec3<f32> {
  var n = vec3<f32>(0.0);
  var prev = point(base, data[fstart + flen - 1u]);
  for (var k = 0u; k < flen; k = k + 1u) {
    let curr = point(base, data[fstart + k]);
    n.x = n.x + (prev.y - curr.y) * (prev.z + curr.z);
    n.y = n.y + (prev.z - curr.z) * (prev.x + curr.x);
    n.z = n.z + (prev.x - curr.x) * (prev.y + curr.y);
    prev = curr;
  }
  return n;
}

fn bn_face_normal(base: u32, fstart: u32, flen: u32) -> vec3<f32> {
  let n = bn_face_newell(base, fstart, flen);
  let d = dot(n, n);
  if (d > 1.0e-35) {
    return n * (1.0 / sqrt(d));
  }
  return vec3<f32>(0.0, 0.0, 1.0);
}

fn bn_face_area(base: u32, fstart: u32, flen: u32) -> f32 {
  if (flen == 3u) {
    let v1 = point(base, data[fstart]);
    let v2 = point(base, data[fstart + 1u]);
    let v3 = point(base, data[fstart + 2u]);
    let n1 = v1 - v2;
    let n2 = v2 - v3;
    let n = vec3<f32>(
      n1.y * n2.z - n1.z * n2.y,
      n1.z * n2.x - n1.x * n2.z,
      n1.x * n2.y - n1.y * n2.x
    );
    return length(n) * 0.5;
  }
  let n = bn_face_newell(base, fstart, flen);
  return length(n) * 0.5;
}

fn bn_std_normal(base: u32, vert: u32) -> vec3<f32> {
  let p = point(base, vert);
  let oi = data[5u] + vert;
  let start = data[oi];
  let end = data[oi + 1u];
  if (start == end) {
    return bn_normalize_math(p);
  }
  let entries_off = data[6u];
  var acc = vec3<f32>(0.0);
  for (var k = start; k < end; k = k + 1u) {
    let e = entries_off + 3u * k;
    let fstart = data[e];
    let flen = data[e + 1u];
    let cidx = data[e + 2u];
    let face_normal = bn_face_normal(base, fstart, flen);
    let pidx = (cidx + flen - 1u) % flen;
    let nidx = (cidx + 1u) % flen;
    let pvert = data[fstart + pidx];
    let nvert = data[fstart + nidx];
    let dp = bn_normalize_math(point(base, pvert) - p);
    let dn = bn_normalize_math(point(base, nvert) - p);
    let factor = bn_safe_acos_approx(dot(dp, dn));
    acc = acc + face_normal * factor;
  }
  return bn_normalize_math(acc);
}

fn bn_corner_value(base: u32, fstart: u32, flen: u32, cidx: u32, mode: u32) -> f32 {
  if (mode == 0u) {
    return bn_face_area(base, fstart, flen);
  }
  let pidx = (cidx + flen - 1u) % flen;
  let nidx = (cidx + 1u) % flen;
  let pv = point(base, data[fstart + pidx]);
  let cv = point(base, data[fstart + cidx]);
  let nv = point(base, data[fstart + nidx]);
  let dir_prev = bn_normalize_v3(pv - cv);
  let dir_next = bn_normalize_v3(cv - nv);
  let val = BN_PI - bn_angle_normalized(dir_prev, dir_next);
  if (mode == 1u) {
    return val;
  }
  if (mode == 2u) {
    return val * bn_face_area(base, fstart, flen);
  }
  return 0.0;
}

// Blender stores a zero custom normal for a cancelled or unusable fan.
// When read, that sentinel selects the ordinary angle-weighted normal.
fn bn_finish_weighted(base:u32,vert:u32,acc:vec3<f32>)->vec3<f32> {
  let d=dot(acc,acc);
  if (d >= 1.0e-12 && d <= 3.4028234e38) {
    return acc / sqrt(d);
  }
  return bn_std_normal(base,vert);
}

fn bn_weighted_normal(base: u32, vert: u32) -> vec3<f32> {
  let oi = data[5u] + vert;
  let start = data[oi];
  let end = data[oi + 1u];
  if (start == end) {
    return bn_normalize_math(point(base, vert));
  }
  let entries_off = data[6u];
  let mode = data[1u];
  let weight = f(2u);
  let thresh = f(3u);

  var acc = vec3<f32>(0.0);
  // With the default weight, every rank has multiplier one. Accumulate
  // incident corners directly instead of repeatedly scanning for the next.
  if (weight == 1.0) {
    for (var k = start; k < end; k++) {
      let e = entries_off + 3u * k;
      let first = data[e];
      let size = data[e+1u];
      let value = bn_corner_value(base, first, size, data[e+2u], mode);
      acc += bn_face_normal(base, first, size) * value;
    }
    return bn_finish_weighted(base,vert,acc);
  }
  var item_curr_val = 0.0;
  var loops_num = 0u;
  var have_last = false;
  var last_val = 0.0;
  var last_idx = 0u;

  let count = end - start;
  for (var rank = 0u; rank < count; rank = rank + 1u) {
    var have_best = false;
    var best_val = 0.0;
    var best_idx = 0u;
    for (var k = start; k < end; k = k + 1u) {
      let e = entries_off + 3u * k;
      let fstart = data[e];
      let flen = data[e + 1u];
      let cidx = data[e + 2u];
      let val = bn_corner_value(base, fstart, flen, cidx, mode);
      if (have_last) {
        if (!(val < last_val || (val == last_val && k > last_idx))) {
          continue;
        }
      }
      if (!have_best || val > best_val || (val == best_val && k < best_idx)) {
        have_best = true;
        best_val = val;
        best_idx = k;
      }
    }
    if (!have_best) {
      break;
    }

    let be = entries_off + 3u * best_idx;
    let b_fstart = data[be];
    let b_flen = data[be + 1u];
    let face_normal = bn_face_normal(base, b_fstart, b_flen);

    if (item_curr_val == 0.0) {
      item_curr_val = best_val;
    }
    if (!(abs(item_curr_val - best_val) <= thresh)) {
      loops_num = loops_num + 1u;
      item_curr_val = best_val;
    }
    let divisor = pow(weight, f32(loops_num));
    if (divisor < 1.1754944e-38) { return bn_std_normal(base,vert); }
    let inv_weight = 1.0 / divisor;
    acc = acc + face_normal * (best_val * inv_weight);

    have_last = true;
    last_val = best_val;
    last_idx = best_idx;
  }

  return bn_finish_weighted(base,vert,acc);
}

fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
  let kind = data[0u];
  if (kind == 0u) {
    return bn_std_normal(base, i);
  }
  if (kind == 1u) {
    return bn_weighted_normal(base, i);
  }
  if (kind == 2u) {
    let n = bn_std_normal(base, i);
    return point(base, i) + n * f(4u);
  }
  return vec3<f32>(0.0);
}
