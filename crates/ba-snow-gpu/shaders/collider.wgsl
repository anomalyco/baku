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

fn collide(index: u32, substep: u32, x: vec3<f32>) -> Hit {
  let s = shapes[index];
  let pose = poses[substep * frame.pages.w + index];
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
