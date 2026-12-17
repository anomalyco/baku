// Blender Shrinkwrap / Nearest Surface Point / On Surface, with offset.
// Packed layout (all values are raw u32 words read through common helpers):
//   data[0] = triangle count (u32)
//   data[1] = BVH node count (u32)
//   data[2] = offset (f32 bits)
//   data[3] = target matrix word offset (0 for static geometry)
//   data[4 .. 4 + 9*T] = triangles, 9 f32 bits per triangle (a.xyz, b.xyz, c.xyz)
//   data[4 + 9*T ..] = BVH nodes, 8 words each:
//       bbox min.xyz, bbox max.xyz (f32 bits), a (u32), b (u32)
//       leaf:     a = original looptri, b = 1
//       internal: a = left node | (axis << 28), b = right node | 0x80000000

struct ShrinkTri {
  a: vec3<f32>,
  b: vec3<f32>,
  c: vec3<f32>,
};

fn shrink_u(k: u32) -> u32 {
  return data[k];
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
  return (abs(goal) + (abs(hit.x) + abs(hit.y) + abs(hit.z))) * 1.0e-4;
}

fn shrink_transform(k: u32, p: vec3f) -> vec3f {
  return vec3f(f(k), f(k+1u), f(k+2u)) * p.x
       + vec3f(f(k+4u), f(k+5u), f(k+6u)) * p.y
       + vec3f(f(k+8u), f(k+9u), f(k+10u)) * p.z
       + vec3f(f(k+12u), f(k+13u), f(k+14u));
}

fn shrink_snap(p: vec3f, hit: vec3f, normal: vec3f, goal: f32) -> vec3f {
  let d = p - hit;
  let dist = length(d);
  if (goal == 0.0 || dist < 1.192092896e-7) { return hit; }
  let side = shrink_signf(dot(d, normal));
  var delta = d * (side / dist);
  let eps = shrink_epsilon(goal, hit);
  if (dist < eps) { delta = mix(normal, delta, dist / eps); }
  return hit + delta * (goal * side);
}

fn evaluate(i: u32, frame: u32, base: u32) -> vec3f {
  let query = point(base, i);
  let transform = data[3u];
  var p = query;
  var magnitude = abs(query);
  if (transform != 0u) {
    p = shrink_transform(transform, query);
    // Account for cancellation in either direction of the space transform.
    for (var j = transform+12u; j <= transform+28u; j += 16u) {
      magnitude = max(magnitude, abs(vec3f(f(j), f(j+1u), f(j+2u))));
    }
    magnitude = max(max(magnitude, abs(p)), vec3f(f(transform+15u)));
  }
  let tolerance = 2.0e-6 * max(1.0,max(magnitude.x,max(magnitude.y,magnitude.z)));
  let goal = f(2u);
  var best_d2 = 3.4028234e38;
  var best_idx = 0xffffffffu;
  var best_hit = vec3f(0.0);
  var other_d2 = 3.4028234e38;

  // BLI skips boxes at >= best_d2. For streamed poses only, visit
  // nearby pruned branches for ambiguity detection. Mark the entire
  // subtree so it cannot change the strict nearest result.
  let guard = 0x80000000u;
  var stack: array<u32, 32>;
  var sp = 1u;
  stack[0] = 0u;
  loop {
    if (sp == 0u) { break; }
    sp -= 1u;
    let entry = stack[sp];
    let nb = shrink_node_base(entry & ~guard);
    let mn = vec3f(f(nb), f(nb+1u), f(nb+2u));
    let mx = vec3f(f(nb+3u), f(nb+4u), f(nb+5u));
    let bound = shrink_box_d2(p, mn, mx);
    var mark = entry & guard;
    if (bound >= best_d2) {
      let reach = sqrt(best_d2) + tolerance;
      if (transform == 0u || bound > reach * reach * 1.00001 + 1.0e-12) { continue; }
      mark = guard;
    }
    let a = data[nb+6u];
    let b = data[nb+7u];
    if ((b & guard) != 0u) {
      let axis = a >> 28u;
      let left = a & 0x0fffffffu;
      let right = b & ~guard;
      let forward = p[axis] <= f(shrink_node_base(left) + 3u + axis);
      stack[sp] = select(left, right, forward) | mark;
      stack[sp+1u] = select(right, left, forward) | mark;
      sp += 2u;
    } else {
      let tri = shrink_tri(a);
      let q = shrink_closest_on_tri(p, tri.a, tri.b, tri.c);
      let d = p - q;
      let d2 = dot(d, d);
      if (transform != 0u && best_idx != 0xffffffffu) {
        var distinct = distance(q,best_hit) > 1.0e-6;
        // A nonzero offset can amplify a sub-micron change in direction.
        if (!distinct && goal != 0.0) {
          let winner = shrink_tri(best_idx);
          let n = shrink_tri_normal(tri.a, tri.b, tri.c);
          let m = shrink_tri_normal(winner.a, winner.b, winner.c);
          distinct = distance(shrink_snap(p,q,n,goal), shrink_snap(p,best_hit,m,goal)) > 1.0e-6;
        }
        if (distinct) { other_d2 = min(other_d2, max(d2,best_d2)); }
      }
      if (mark == 0u && d2 < best_d2) {
        best_d2 = d2;
        best_idx = a;
        best_hit = q;
      }
    }
  }

  if (best_idx == 0xffffffffu) { ambiguous_hit(); return query; }
  var result = best_hit;
  if (goal != 0.0) {
    let tri = shrink_tri(best_idx);
    let normal = shrink_tri_normal(tri.a, tri.b, tri.c);
    // Even coincident hits can snap in opposite directions at a crease.
    // Reject the normal-blending region and the discontinuous zero-distance
    // branch, including single-face contacts within query uncertainty.
    if (transform != 0u && sqrt(best_d2) <= max(1.192092896e-7, shrink_epsilon(goal,best_hit)) + tolerance) {
      ambiguous_hit();
    }
    result = shrink_snap(p, best_hit, normal, goal);
  }
  if (transform != 0u) {
    if (sqrt(other_d2) <= sqrt(best_d2) + tolerance) { ambiguous_hit(); }
    result = shrink_transform(transform+16u, result);
  }
  return result;
}
