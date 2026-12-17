// Blender Shrinkwrap / Nearest Surface Point / On Surface, with offset.
// Packed layout (all values are raw u32 words read through common helpers):
//   data[0] = triangle count (u32)
//   data[1] = BVH node count (u32)
//   data[2] = offset (f32 bits)
//   data[3] = target matrix word offset (0 for static geometry)
//   data[4 .. 4 + 9*T] = triangles, 9 f32 bits per triangle (a.xyz, b.xyz, c.xyz)
//   data[4 + 9*T ..] = BVH nodes, 8 words each:
//       bbox min.xyz, bbox max.xyz (f32 bits), a (u32), b (u32)
//       leaf:     a = first triangle in ordered list, b = count (high bit clear)
//       internal: a = left node, b = right node | 0x80000000

struct ShrinkTri {
  a: vec3<f32>,
  b: vec3<f32>,
  c: vec3<f32>,
};

fn shrink_u(k: u32) -> u32 {
  return bitcast<u32>(f(k));
}

fn shrink_tri(t: u32) -> ShrinkTri {
  let b = 4u + 9u * t;
  return ShrinkTri(
    vec3<f32>(f(b), f(b + 1u), f(b + 2u)),
    vec3<f32>(f(b + 3u), f(b + 4u), f(b + 5u)),
    vec3<f32>(f(b + 6u), f(b + 7u), f(b + 8u))
  );
}

fn shrink_node_base(n: u32) -> u32 {
  return 4u + 9u * shrink_u(0u) + 8u * n;
}

fn shrink_box_d2(p: vec3<f32>, mn: vec3<f32>, mx: vec3<f32>) -> f32 {
  let q = max(max(mn - p, p - mx), vec3<f32>(0.0));
  return dot(q, q);
}

fn shrink_signf(v: f32) -> f32 {
  if (v < 0.0) {
    return -1.0;
  }
  return 1.0;
}

// Same branch sequence as Blender closest_on_tri_to_point_v3 (Ericson).
fn shrink_closest_on_tri(p: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, v3: vec3<f32>) -> vec3<f32> {
  let ab = v2 - v1;
  let ac = v3 - v1;
  let ap = p - v1;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) {
    return v1;
  }

  let bp = p - v2;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) {
    return v2;
  }

  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let ab_sq = d1 - d3;
    if (ab_sq == 0.0) {
      return v1;
    }
    let v = d1 / ab_sq;
    return v1 + ab * v;
  }

  let cp = p - v3;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) {
    return v3;
  }

  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let ac_sq = d2 - d6;
    if (ac_sq == 0.0) {
      return v1;
    }
    let w = d2 / ac_sq;
    return v1 + ac * w;
  }

  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let bc_sq = (d4 - d3) + (d5 - d6);
    if (bc_sq == 0.0) {
      return v2;
    }
    let w = (d4 - d3) / bc_sq;
    return v2 + (v3 - v2) * w;
  }

  let denom = 1.0 / (va + vb + vc);
  let v = vb * denom;
  let w = vc * denom;
  return v1 + ab * v + ac * w;
}

// Same cross order and normalization as Blender normal_tri_v3.
fn shrink_tri_normal(v1: vec3<f32>, v2: vec3<f32>, v3: vec3<f32>) -> vec3<f32> {
  let n1 = v1 - v2;
  let n2 = v2 - v3;
  let n = cross(n1, n2);
  let l = length(n);
  if (l > 0.0) {
    return n / l;
  }
  return vec3<f32>(0.0);
}

fn shrink_epsilon(goal: f32, hit: vec3<f32>) -> f32 {
  return (abs(goal) + abs(hit.x) + abs(hit.y) + abs(hit.z)) * 1.0e-4;
}

fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
  let query = point(base, i);
  var p = query;
  let transform = data[3u];
  var rotation: mat3x3<f32>;
  var translation: vec3<f32>;
  if (transform != 0u) {
    let k = transform;
    rotation = mat3x3<f32>(
      vec3<f32>(f(k), f(k+1u), f(k+2u)),
      vec3<f32>(f(k+4u), f(k+5u), f(k+6u)),
      vec3<f32>(f(k+8u), f(k+9u), f(k+10u))
    );
    translation = vec3<f32>(f(k+12u), f(k+13u), f(k+14u));
    // Rigid motion preserves distances and leaves the initial BVH valid.
    p = transpose(rotation) * (query - translation);
  }

  let goal = f(2u);
  let first_node_base = 4u + 9u * shrink_u(0u);

  var best_d2 = 3.4028234e38;
  var best_idx = 0xffffffffu;
  var best_hit = vec3<f32>(0.0);
  var best_no = vec3<f32>(0.0);
  // Competing projections onto separated sheets can trade places with
  // sub-micron input noise. Keep the closest distinct alternative.
  var other_d2 = 3.4028234e38;
  // Subtracting a large translation can erase the query displacement.
  // Bound the distance uncertainty using both sides of that subtraction.
  let magnitude = max(abs(p),max(abs(query),abs(translation)));
  let tolerance = 2.0e-6 * max(1.0,max(magnitude.x,max(magnitude.y,magnitude.z)));

  var stack: array<u32, 64>;
  var sp = 1u;
  stack[0u] = 0u;

  loop {
    if (sp == 0u) {
      break;
    }
    sp = sp - 1u;
    let ni = stack[sp];
    let nb = first_node_base + 8u * ni;
    let mn = vec3<f32>(f(nb), f(nb + 1u), f(nb + 2u));
    let mx = vec3<f32>(f(nb + 3u), f(nb + 4u), f(nb + 5u));
    let a = shrink_u(nb + 6u);
    let b = shrink_u(nb + 7u);

    // Conservative tolerance keeps pruning exact under f32 rounding.
    let reach = sqrt(best_d2) + tolerance;
    if (shrink_box_d2(p, mn, mx) > reach * reach * 1.00001 + 1.0e-12) {
      continue;
    }

    if ((b & 0x80000000u) != 0u) {
      let left = a;
      let right = b & 0x7fffffffu;
      let lb = first_node_base + 8u * left;
      let rb = first_node_base + 8u * right;
      let lmn = vec3<f32>(f(lb), f(lb + 1u), f(lb + 2u));
      let lmx = vec3<f32>(f(lb + 3u), f(lb + 4u), f(lb + 5u));
      let rmn = vec3<f32>(f(rb), f(rb + 1u), f(rb + 2u));
      let rmx = vec3<f32>(f(rb + 3u), f(rb + 4u), f(rb + 5u));
      let dl = shrink_box_d2(p, lmn, lmx);
      let dr = shrink_box_d2(p, rmn, rmx);
      if (dl <= dr) {
        stack[sp] = right;
        sp = sp + 1u;
        stack[sp] = left;
        sp = sp + 1u;
      } else {
        stack[sp] = left;
        sp = sp + 1u;
        stack[sp] = right;
        sp = sp + 1u;
      }
    } else {
      let first = a;
      let count = b;
      for (var t = first; t < first + count; t = t + 1u) {
        let tri = shrink_tri(t);
        let q = shrink_closest_on_tri(p, tri.a, tri.b, tri.c);
        let d = p - q;
        let d2 = dot(d, d);
        if (transform != 0u && best_idx != 0xffffffffu && distance(q,best_hit) > 1.0e-6) {
          other_d2 = min(other_d2, max(d2,best_d2));
        }
        if (d2 < best_d2 || (d2 == best_d2 && t < best_idx)) {
          best_d2 = d2;
          best_idx = t;
          best_hit = q;
          best_no = shrink_tri_normal(tri.a, tri.b, tri.c);
        }
      }
    }
  }

  if (transform != 0u) {
    if (sqrt(other_d2) <= sqrt(best_d2) + tolerance) {ambiguous_hit();}
    // Blender near-contact blend depends on the absolute coordinates of
    // the hit. Apply it in current mesh space, including the rotated normal.
    best_hit = rotation * best_hit + translation;
    best_no = rotation * best_no;
  }
  // Near contact, a few ulps of round-trip error can flip the offset side
  // or turn a zero-distance hit into a full offset. Refine just the winning
  // triangle in the same coordinates as a freshly transformed target.
  if (goal != 0.0 && best_idx != 0xffffffffu &&
        distance(query, best_hit) <= max(1.0e-6, shrink_epsilon(goal, best_hit))) {
    var tri = shrink_tri(best_idx);
    if (transform != 0u) {
      tri.a = rotation * tri.a + translation;
      tri.b = rotation * tri.b + translation;
      tri.c = rotation * tri.c + translation;
    }
    best_hit = shrink_closest_on_tri(query, tri.a, tri.b, tri.c);
    best_no = shrink_tri_normal(tri.a, tri.b, tri.c);
  }

  if (goal == 0.0) {
    return best_hit;
  }

  // Blender shrinkwrap_snap_with_side(goal, forcesign=0, forcesnap=true):
  // On Surface leaves the vertex goal distance from the hit toward its original point.
  let delta0 = query - best_hit;
  let dist = length(delta0);
  if (dist < 1.192092896e-7) {
    return best_hit;
  }
  var forcesign = shrink_signf(dot(delta0, best_no));
  var delta = delta0 * (forcesign / dist);
  let dist_eps = shrink_epsilon(goal, best_hit);
  if (dist < dist_eps) {
    delta = mix(best_no, delta, dist / dist_eps);
  }
  return best_hit + delta * (goal * forcesign);
}
