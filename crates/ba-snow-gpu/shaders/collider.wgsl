struct Shape {
  kind: vec4<u32>,   // shape, distance offset, velocity offset or NONE, flags
  dims: vec4<u32>,
  origin: vec4<f32>, // lattice origin, voxel
  p0: vec4<f32>,
  p1: vec4<f32>,
};
struct Pose {
  rotation: vec4<f32>,
  origin: vec4<f32>,  // world = rotate(q, local) + origin
  linear: vec4<f32>,  // m/s at the world origin, friction
  angular: vec4<f32>, // rad/s, adhesion pascal
};
struct Hit {
  normal: vec3<f32>,
  phi: f32, // metres
  velocity: vec3<f32>, // m/s
};

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

fn box_phi(p: vec3<f32>, h: vec3<f32>) -> vec4<f32> {
  let q = abs(p) - h;
  let s = select(vec3(-1.0), vec3(1.0), p >= vec3(0.0));
  let o = max(q, vec3(0.0));
  let l = length(o);
  if (l > 1e-9) { return vec4(o * s / l, l); }
  if (q.x >= q.y && q.x >= q.z) { return vec4(s.x, 0.0, 0.0, q.x); }
  if (q.y >= q.z) { return vec4(0.0, s.y, 0.0, q.y); }
  return vec4(0.0, 0.0, s.z, q.z);
}

fn lattice_phi(s: Shape, p: vec3<f32>) -> vec4<f32> {
  let top = vec3<f32>(s.dims.xyz) - 1.0;
  let g = (p - s.origin.xyz) / s.origin.w;
  let c = clamp(g, vec3(0.0), top - 1e-3);
  let i = vec3<u32>(c);
  let f = c - vec3<f32>(i);
  let sx = 1u;
  let sy = s.dims.x;
  let sz = s.dims.x * s.dims.y;
  let k = s.kind.y + i.x + i.y * sy + i.z * sz;
  let a = vec4(lattice[k], lattice[k + sx], lattice[k + sy], lattice[k + sx + sy]);
  let b = vec4(lattice[k + sz], lattice[k + sx + sz], lattice[k + sy + sz], lattice[k + sx + sy + sz]);
  let z = mix(a, b, f.z);
  let y = mix(z.xy, z.zw, f.y);
  let phi = mix(y.x, y.y, f.x);
  let dz = b - a;
  let dzy = mix(dz.xy, dz.zw, f.y);
  let dy = z.zw - z.xy;
  let grad = vec3(y.y - y.x, mix(dy.x, dy.y, f.x), mix(dzy.x, dzy.y, f.x));
  let outside = (g - c) * s.origin.w;
  let gap = length(outside);
  if (gap > 0.5 * s.origin.w) { return vec4(outside / gap, phi + gap); }
  let l = length(grad);
  return vec4(select(vec3(0.0, 0.0, 1.0), grad / max(l, 1e-12), l > 1e-9), phi + gap);
}

fn lattice_velocity(s: Shape, p: vec3<f32>) -> vec3<f32> {
  let c = clamp((p - s.origin.xyz) / s.origin.w + 0.5, vec3(0.0), vec3<f32>(s.dims.xyz) - 1.0);
  let i = vec3<u32>(c);
  let k = s.kind.z + 3u * (i.x + s.dims.x * (i.y + s.dims.y * i.z));
  return vec3(lattice[k], lattice[k + 1u], lattice[k + 2u]);
}

const DEFORM_HDR: u32 = 16u;
const DEFORM_NODE_STRIDE: u32 = 16u;
const DEFORM_TRI_STRIDE: u32 = 32u;

fn deform_vec3(at: u32) -> vec3<f32> {
  return vec3(lattice[at], lattice[at + 1u], lattice[at + 2u]);
}

// Exact interpolated subtree AABB squared distance at alpha in [0, 1].
// Because every vertex moves linearly between x0 and x1, mix(lo0, lo1, alpha)
// and mix(hi0, hi1, alpha) tightly bound the entire subtree at alpha.
fn deform_box_d2(x: vec3<f32>, nat: u32, alpha: f32) -> f32 {
  let lo = mix(deform_vec3(nat), deform_vec3(nat + 8u), alpha);
  let hi = mix(deform_vec3(nat + 4u), deform_vec3(nat + 12u), alpha);
  let eps = 1e-6 * (vec3(1.0) + max(abs(lo), abs(hi)));
  let d = x - clamp(x, lo - eps, hi + eps);
  return dot(d, d);
}

fn deform_n10(bits: u32) -> vec3<f32> {
  let v = vec3<u32>(bits, bits >> 10u, bits >> 20u);
  return vec3<f32>(bitcast<vec3<i32>>(v << vec3<u32>(22u)) >> vec3<u32>(22u));
}

fn deform_norm_or(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
  let l2 = dot(v, v);
  if (l2 > 1e-20) { return v * inverseSqrt(l2); }
  return fb;
}

struct DeformTriHit {
  delta: vec3<f32>,
  bary: vec3<f32>,
  feature: u32, // 0=face, 1..3=vertex 0..2, 4..6=edge ab,bc,ca
};

fn deform_tri_closest(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> DeformTriHit {
  let ab = b - a;
  let ac = c - a;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return DeformTriHit(ap, vec3(1.0, 0.0, 0.0), 1u); }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return DeformTriHit(bp, vec3(0.0, 1.0, 0.0), 2u); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let denom = d1 - d3;
    let v = select(0.0, d1 / denom, denom > 0.0);
    return DeformTriHit(p - (a + v * ab), vec3(1.0 - v, v, 0.0), 4u);
  }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return DeformTriHit(cp, vec3(0.0, 0.0, 1.0), 3u); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let denom = d2 - d6;
    let w = select(0.0, d2 / denom, denom > 0.0);
    return DeformTriHit(p - (a + w * ac), vec3(1.0 - w, 0.0, w), 6u);
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let denom = (d4 - d3) + (d5 - d6);
    let w = select(0.0, (d4 - d3) / denom, denom > 0.0);
    return DeformTriHit(p - (b + w * (c - b)), vec3(0.0, 1.0 - w, w), 5u);
  }
  let sum = va + vb + vc;
  let inv = select(0.0, 1.0 / sum, sum > 0.0);
  let v = vb * inv;
  let w = vc * inv;
  let n = cross(ab, ac);
  let nl2 = dot(n, n);
  var delta = p - (a + ab * v + ac * w);
  if (nl2 > 1e-24) {
    let unit = n * inverseSqrt(nl2);
    delta = unit * dot(unit, ap);
  }
  return DeformTriHit(delta, vec3(1.0 - v - w, v, w), 0u);
}

fn deform_collide(s: Shape, pose: Pose, x: vec3<f32>) -> Hit {
  if (pose.origin.w < -0.5) {
    return Hit(vec3(0.0, 0.0, 1.0), 1.0e9, vec3(0.0));
  }
  let use_next = pose.origin.w >= 1.5;
  let alpha = clamp(select(pose.origin.w, pose.origin.w - 2.0, use_next), 0.0, 1.0);
  let base = select(s.kind.y, s.kind.z, use_next);
  let inv_dt = lattice[base + 3u];
  let max_speed = lattice[base + 7u];
  let count = bitcast<u32>(lattice[base + 8u]);
  if (count == 0u) {
    return Hit(vec3(0.0, 0.0, 1.0), 1.0e9, vec3(0.0));
  }
  let is_open = (bitcast<u32>(lattice[base + 9u]) & 1u) != 0u;
  let shell = select(0.0, lattice[base + 10u], is_open);
  let dx = frame.origin_dx.w;
  let band = 2.0 * dx;

  let nodes = base + DEFORM_HDR;
  let rlo = mix(deform_vec3(nodes), deform_vec3(nodes + 8u), alpha);
  let rhi = mix(deform_vec3(nodes + 4u), deform_vec3(nodes + 12u), alpha);
  let reps = 1e-6 * (vec3(1.0) + max(abs(rlo), abs(rhi)));
  let outside = x - clamp(x, rlo - reps, rhi + reps);
  let gap = length(outside);
  if (gap - shell > band) {
    return Hit(outside / max(gap, 1e-12), gap - shell, vec3(max_speed, 0.0, 0.0));
  }

  // O(1) GPU narrow-band midpoint SDF fast reject for empty space inside the
  // root AABB (e.g. between walking legs), scaled by exact |alpha - 0.5| travel.
  let sdf_off = bitcast<u32>(lattice[base + 11u]);
  if (sdf_off != NONE) {
    let dims = vec3<u32>(
      bitcast<u32>(lattice[base + 12u]),
      bitcast<u32>(lattice[base + 13u]),
      bitcast<u32>(lattice[base + 14u]),
    );
    let vox = lattice[base + 15u];
    let s_orig = deform_vec3(sdf_off);
    let half_disp = lattice[sdf_off + 3u];
    let g = (x - s_orig) / vox;
    if (all(g >= vec3(0.0)) && all(g < vec3<f32>(dims))) {
      let gi = vec3<u32>(g);
      let d_mid = lattice[sdf_off + 4u + gi.x + dims.x * (gi.y + dims.y * gi.z)];
      let disp = abs(alpha - 0.5) * (2.0 * half_disp);
      let lower = d_mid - disp - 0.9 * vox;
      if (lower > band) {
        return Hit(vec3(0.0, 0.0, 1.0), lower, vec3(max_speed, 0.0, 0.0));
      }
    }
  }

  // Near-child-first traversal over compact 64-byte interpolated endpoint AABBs.
  // `mesh_bvh` is an exact median-split tree, so stack depth is <= log2(count) < 32.
  let tris = nodes + count * DEFORM_NODE_STRIDE;
  // Seed a tight upper bound by descending straight to the nearest leaf using
  // only the compact 64-byte AABB array, keeping the best ancestor/leaf vertex
  // (using the exact triangle closest point at the leaf and checking one
  // alternate sibling to avoid wrong-turn traps on curved shells).
  var uk = 0u;
  var alt = NONE;
  var alt_d2 = 1.0e30;
  loop {
    let uat = nodes + uk * DEFORM_NODE_STRIDE;
    let uend = bitcast<u32>(lattice[uat + 3u]);
    let left = uk + 1u;
    if (left >= uend) { break; }
    let lat = nodes + left * DEFORM_NODE_STRIDE;
    let right = bitcast<u32>(lattice[lat + 3u]);
    if (right < uend) {
      let dl2 = deform_box_d2(x, lat, alpha);
      let dr2 = deform_box_d2(x, nodes + right * DEFORM_NODE_STRIDE, alpha);
      if (dr2 < dl2) {
        if (dl2 <= alt_d2) { alt = left; alt_d2 = dl2; }
        uk = right;
      } else {
        if (dr2 <= alt_d2) { alt = right; alt_d2 = dr2; }
        uk = left;
      }
    } else {
      uk = left;
    }
  }
  var best2 = 1.0e30;
  if ((bitcast<u32>(lattice[nodes + uk * DEFORM_NODE_STRIDE + 7u]) & 1u) == 0u) {
    let utat = tris + uk * DEFORM_TRI_STRIDE;
    let ua = mix(deform_vec3(utat), deform_vec3(utat + 12u), alpha);
    let ub = mix(deform_vec3(utat + 4u), deform_vec3(utat + 16u), alpha);
    let uc = mix(deform_vec3(utat + 8u), deform_vec3(utat + 20u), alpha);
    let sc = deform_tri_closest(x, ua, ub, uc);
    best2 = dot(sc.delta, sc.delta) * 1.0001 + 1e-12;
  }
  if (alt != NONE && alt_d2 < best2) {
    var ak = alt;
    loop {
      let aat = nodes + ak * DEFORM_NODE_STRIDE;
      let aend = bitcast<u32>(lattice[aat + 3u]);
      let left = ak + 1u;
      if (left >= aend) { break; }
      ak = left;
      let lat = nodes + left * DEFORM_NODE_STRIDE;
      let right = bitcast<u32>(lattice[lat + 3u]);
      if (right < aend) {
        let dl2 = deform_box_d2(x, lat, alpha);
        let dr2 = deform_box_d2(x, nodes + right * DEFORM_NODE_STRIDE, alpha);
        if (dr2 < dl2) { ak = right; }
      }
    }
    if ((bitcast<u32>(lattice[nodes + ak * DEFORM_NODE_STRIDE + 7u]) & 1u) == 0u) {
      let atat = tris + ak * DEFORM_TRI_STRIDE;
      let ua = mix(deform_vec3(atat), deform_vec3(atat + 12u), alpha);
      let ub = mix(deform_vec3(atat + 4u), deform_vec3(atat + 16u), alpha);
      let uc = mix(deform_vec3(atat + 8u), deform_vec3(atat + 20u), alpha);
      let sc = deform_tri_closest(x, ua, ub, uc);
      best2 = min(best2, dot(sc.delta, sc.delta) * 1.0001 + 1e-12);
    }
  }
  // If we're only interested in open shells, cap search radius at band + shell.
  if (is_open) {
    let lim = band + shell;
    best2 = min(best2, lim * lim * 1.0001 + 1e-12);
  }
  var best_i = NONE;
  var closest = DeformTriHit(vec3(0.0), vec3(1.0, 0.0, 0.0), 0u);
  var k = 0u;
  while (k < count) {
    let nat = nodes + k * DEFORM_NODE_STRIDE;
    if (deform_box_d2(x, nat, alpha) >= best2) {
      k = bitcast<u32>(lattice[nat + 3u]);
      continue;
    }
    let cur = k;
    k += 1u;
    if ((bitcast<u32>(lattice[nat + 7u]) & 1u) != 0u) { continue; }
    let tat = tris + cur * DEFORM_TRI_STRIDE;
    let a = mix(deform_vec3(tat), deform_vec3(tat + 12u), alpha);
    let b = mix(deform_vec3(tat + 4u), deform_vec3(tat + 16u), alpha);
    let c = mix(deform_vec3(tat + 8u), deform_vec3(tat + 20u), alpha);
    let tlo = min(a, min(b, c));
    let thi = max(a, max(b, c));
    let td = x - clamp(x, tlo, thi);
    if (dot(td, td) >= best2) { continue; }
    let cand = deform_tri_closest(x, a, b, c);
    let d2 = dot(cand.delta, cand.delta);
    if (d2 < best2) {
      best2 = d2;
      best_i = cur;
      closest = cand;
    }
  }
  if (best_i == NONE && is_open) {
    return Hit(vec3(0.0, 0.0, 1.0), band + 1e-4, vec3(max_speed, 0.0, 0.0));
  }
  if (best_i == NONE) {
    return Hit(vec3(0.0, 0.0, 1.0), 1.0e9, vec3(0.0));
  }

  let at = tris + best_i * DEFORM_TRI_STRIDE;
  let a0 = deform_vec3(at);
  let b0 = deform_vec3(at + 4u);
  let c0 = deform_vec3(at + 8u);
  let a1 = deform_vec3(at + 12u);
  let b1 = deform_vec3(at + 16u);
  let c1 = deform_vec3(at + 20u);
  let a = mix(a0, a1, alpha);
  let b = mix(b0, b1, alpha);
  let c = mix(c0, c1, alpha);
  let face_n = deform_norm_or(cross(b - a, c - a), vec3(0.0, 0.0, 1.0));
  let dist = sqrt(best2);

  var phi: f32;
  var normal: vec3<f32>;
  if (is_open) {
    phi = dist - shell;
    normal = deform_norm_or(closest.delta, face_n);
  } else {
    var pseudo = face_n;
    switch (closest.feature) {
      case 1u: {
        let p0 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 3u])), face_n);
        let p1 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 15u])), face_n);
        pseudo = deform_norm_or(mix(p0, p1, alpha), face_n);
      }
      case 2u: {
        let p0 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 7u])), face_n);
        let p1 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 19u])), face_n);
        pseudo = deform_norm_or(mix(p0, p1, alpha), face_n);
      }
      case 3u: {
        let p0 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 11u])), face_n);
        let p1 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 23u])), face_n);
        pseudo = deform_norm_or(mix(p0, p1, alpha), face_n);
      }
      case 4u: {
        let e0 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 24u])), face_n);
        let e1 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 27u])), face_n);
        pseudo = deform_norm_or(mix(e0, e1, alpha), face_n);
      }
      case 5u: {
        let e0 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 25u])), face_n);
        let e1 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 28u])), face_n);
        pseudo = deform_norm_or(mix(e0, e1, alpha), face_n);
      }
      case 6u: {
        let e0 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 26u])), face_n);
        let e1 = deform_norm_or(deform_n10(bitcast<u32>(lattice[at + 29u])), face_n);
        pseudo = deform_norm_or(mix(e0, e1, alpha), face_n);
      }
      default: {}
    }
    let side = select(1.0, -1.0, dot(closest.delta, pseudo) < 0.0);
    phi = side * dist;
    normal = deform_norm_or(side * closest.delta, pseudo);
  }

  if (phi > band) {
    return Hit(normal, phi, vec3(max_speed, 0.0, 0.0));
  }
  let va = (a1 - a0) * inv_dt;
  let vb = (b1 - b0) * inv_dt;
  let vc = (c1 - c0) * inv_dt;
  let vel = closest.bary.x * va + closest.bary.y * vb + closest.bary.z * vc;
  return Hit(normal, phi, vel);
}

fn collide(index: u32, substep: u32, x: vec3<f32>) -> Hit {
  let s = shapes[index];
  let pose = poses[substep * frame.pages.w + index];
  if (s.kind.x == 6u) { return deform_collide(s, pose, x); }
  let p = turn(vec4(-pose.rotation.xyz, pose.rotation.w), x - pose.origin.xyz);
  var r: vec4<f32>;
  switch (s.kind.x) {
    case 0u: { r = vec4(s.p0.xyz, dot(p, s.p0.xyz) - s.p1.w); }
    case 1u: { r = box_phi(p - s.p0.xyz, s.p1.xyz); }
    case 2u: {
      let d = p - s.p0.xyz;
      let l = length(d);
      r = vec4(select(vec3(0.0, 0.0, 1.0), d / max(l, 1e-9), l > 1e-9), l - s.p0.w);
    }
    case 3u: {
      let ab = s.p1.xyz - s.p0.xyz;
      let d = p - s.p0.xyz - ab * clamp(dot(p - s.p0.xyz, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
      let l = length(d);
      r = vec4(select(vec3(0.0, 0.0, 1.0), d / max(l, 1e-9), l > 1e-9), l - s.p0.w);
    }
    case 4u: {
      let d = p - s.p0.xyz;
      let l = length(d.xy);
      let radial = select(vec2(1.0, 0.0), d.xy / max(l, 1e-9), l > 1e-9);
      let side = select(-1.0, 1.0, d.z >= 0.0);
      let q = vec2(l - s.p0.w, abs(d.z) - s.p1.w);
      if (q.x > 0.0 && q.y > 0.0) {
        let e = length(q);
        r = vec4(radial * q.x / e, side * q.y / e, e);
      } else if (q.x > q.y) {
        r = vec4(radial, 0.0, q.x);
      } else {
        r = vec4(0.0, 0.0, side, q.y);
      }
    }
    default: { r = lattice_phi(s, p); }
  }
  var h: Hit;
  h.phi = r.w;
  h.normal = turn(pose.rotation, r.xyz);
  h.velocity = pose.linear.xyz + cross(pose.angular.xyz, x);
  if (s.kind.z != NONE) { h.velocity += turn(pose.rotation, lattice_velocity(s, p)); }
  return h;
}
