override PHASES: bool = true;
override AERATION: bool = true;
// collider_sdf.wgsl
// GPU narrow-band obstacle SDF + moving-collider velocity & wall-material ABI voxelization.
//
// Standalone WGSL 1.0 (portable across Vulkan / Metal / DX12).
// No vendor extensions, no #include, no 64-bit integers, no float atomics.
//
// For every voxel center p = origin + (i + 0.5) * dx in the fluid domain:
//   * exact signed distance (negative inside) to the UNION of analytic collider primitives
//   * outward unit normal n at the closest surface point
//   * rigid-body surface velocity v = v_lin + omega x (p - center)
//   * packed wall-material flags & overrides in obs_vel.w (bitcast<f32>(u32)):
//       bit 0      : has_wall (1 = collider wrote this cell)
//       bit 1      : sticky (1 = sticky wall, 0 = non-sticky)
//       bit 2      : has_adhesion_override (vel_lin.w >= 0)
//       bit 3      : has_friction_override (vel_ang_adh.w >= 0)
//       bits 4..16 : 13-bit adhesion override * 20.0  (0..409.55)
//       bits 17..29: 13-bit friction override * 100.0 (0..81.91)
//       bits 30..31: 0 (exponent <= 0x7F -> never NaN/Inf)
//
// Bindings:
//   0: ColliderParams (uniform)
//   1: GpuColliderPrim[] (read)
//   2: grid_obs_sdf vec4<f32>[] (normal.xyz, signed distance .w)
//   3: grid_obs_vel vec4<f32>[] (surface velocity.xyz, packed wall material .w)

struct GpuColliderPrim {
  kind_flags: vec4<u32>,   // kind, flags, keyed, wet chart range
  p0: vec4<f32>,           // center / plane normal / capsule A ; .w = radius
  p1: vec4<f32>,           // box half-extents / capsule B ; .w = plane offset or cylinder half-height
  vel_lin: vec4<f32>,      // vx, vy, vz ; .w = adhesion override (< 0 = domain default)
  vel_ang_adh: vec4<f32>,  // wx, wy, wz ; .w = friction override (< 0 = domain default)
  rotation: vec4<f32>,
  pivot: vec4<f32>,
  translation: vec4<f32>,
};

struct ColliderParams {
  grid_dims: vec4<u32>,     // nx, ny, nz, prim_count
  domain_min_dx: vec4<f32>, // min_x, min_y, min_z, dx
  flags: vec4<u32>,         // band bits (frozen=1, keyed=2), primitive offset, sweep distance bits, wet charts
};

@group(0) @binding(0) var<uniform> params: ColliderParams;
@group(0) @binding(1) var<storage, read> prims: array<GpuColliderPrim>;
@group(0) @binding(2) var<storage, read_write> grid_obs_sdf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> grid_obs_vel: array<vec4<f32>>;

const SDF_FAR: f32 = 1e6;
const LEN_EPS: f32 = 1e-20;
const RADIUS_EPS: f32 = 1e-6;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let len2 = dot(v, v);
  if (len2 < 1e-20) {
    return fallback;
  }
  return v * inverseSqrt(len2);
}

fn pack_wall_material(prim: GpuColliderPrim) -> f32 {
  var bits: u32 = 1u; // bit 0: valid collider
  if ((prim.kind_flags.y & 1u) != 0u) {
    bits = bits | 2u; // bit 1: sticky
  }
  let adh = prim.vel_lin.w;
  if (adh >= 0.0 && adh <= 1e6) {
    bits = bits | 4u;
    let q = u32(clamp(round(adh * 20.0), 0.0, 8191.0));
    bits = bits | ((q & 8191u) << 4u);
  }
  let fric = prim.vel_ang_adh.w;
  if (fric >= 0.0 && fric <= 1e6) {
    bits = bits | 8u;
    let q = u32(clamp(round(fric * 100.0), 0.0, 8191.0));
    bits = bits | ((q & 8191u) << 17u);
  }
  return bitcast<f32>(bits);
}

fn sdf_plane(p: vec3<f32>, prim: GpuColliderPrim) -> vec4<f32> {
  let n = safe_normalize(prim.p0.xyz, vec3<f32>(0.0, 1.0, 0.0));
  let d = dot(p, n) - prim.p1.w;
  return vec4<f32>(n, d);
}

fn sdf_box(p: vec3<f32>, prim: GpuColliderPrim) -> vec4<f32> {
  let c = prim.p0.xyz;
  let h = max(prim.p1.xyz, vec3<f32>(RADIUS_EPS));
  let rel = p - c;
  let q = abs(rel) - h;

  let outside = max(q, vec3<f32>(0.0));
  let d_out = length(outside);
  let d_in = min(max(q.x, max(q.y, q.z)), 0.0);
  let d = d_out + d_in;

  var n: vec3<f32>;
  if (d_out > 1e-7) {
    let sg = vec3<f32>(
      select(-1.0, 1.0, rel.x >= 0.0),
      select(-1.0, 1.0, rel.y >= 0.0),
      select(-1.0, 1.0, rel.z >= 0.0),
    );
    n = safe_normalize(outside * sg, vec3<f32>(0.0, 1.0, 0.0));
  } else {
    if (q.x >= q.y && q.x >= q.z) {
      n = vec3<f32>(select(-1.0, 1.0, rel.x >= 0.0), 0.0, 0.0);
    } else if (q.y >= q.z) {
      n = vec3<f32>(0.0, select(-1.0, 1.0, rel.y >= 0.0), 0.0);
    } else {
      n = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0));
    }
  }
  return vec4<f32>(n, d);
}

fn sdf_sphere(p: vec3<f32>, prim: GpuColliderPrim) -> vec4<f32> {
  let c = prim.p0.xyz;
  let r = max(prim.p0.w, RADIUS_EPS);
  let rel = p - c;
  let dist = length(rel);
  let n = safe_normalize(rel, vec3<f32>(0.0, 1.0, 0.0));
  return vec4<f32>(n, dist - r);
}

fn sdf_capsule(p: vec3<f32>, prim: GpuColliderPrim) -> vec4<f32> {
  let a = prim.p0.xyz;
  let b = prim.p1.xyz;
  let r = max(prim.p0.w, RADIUS_EPS);

  let ba = b - a;
  let pa = p - a;
  let ba_len2 = max(dot(ba, ba), LEN_EPS);
  let h = clamp(dot(pa, ba) / ba_len2, 0.0, 1.0);
  let closest = a + ba * h;
  let rel = p - closest;
  let dist = length(rel);
  let n = safe_normalize(rel, vec3<f32>(0.0, 1.0, 0.0));
  return vec4<f32>(n, dist - r);
}

fn sdf_cylinder(p: vec3<f32>, prim: GpuColliderPrim) -> vec4<f32> {
  let c = prim.p0.xyz;
  let r = max(prim.p0.w, RADIUS_EPS);
  let hh = max(prim.p1.w, RADIUS_EPS);
  let rel = p - c;

  let radial_len = length(rel.xy);
  let qx = radial_len - r;
  let qy = abs(rel.z) - hh;
  let q = vec2<f32>(qx, qy);
  let outside = max(q, vec2<f32>(0.0));
  let d = length(outside) + min(max(q.x, q.y), 0.0);

  let radial_dir2 = select(
    vec2<f32>(1.0, 0.0),
    rel.xy / max(radial_len, RADIUS_EPS),
    radial_len > RADIUS_EPS,
  );
  let axial_sign = select(-1.0, 1.0, rel.z >= 0.0);

  var n: vec3<f32>;
  if (q.x > 0.0 && q.y > 0.0) {
    let comb = vec3<f32>(radial_dir2.x * q.x, radial_dir2.y * q.x, axial_sign * q.y);
    n = safe_normalize(comb, vec3<f32>(0.0, 0.0, 1.0));
  } else if (q.x > q.y) {
    n = vec3<f32>(radial_dir2.x, radial_dir2.y, 0.0);
  } else {
    n = vec3<f32>(0.0, 0.0, axial_sign);
  }
  return vec4<f32>(n, d);
}

fn evaluate_prim(kind: u32, prim: GpuColliderPrim, p: vec3<f32>) -> vec4<f32> {
  switch (kind) {
    case 0u: {
      return sdf_plane(p, prim);
    }
    case 1u: {
      return sdf_box(p, prim);
    }
    case 2u: {
      return sdf_sphere(p, prim);
    }
    case 3u: {
      return sdf_capsule(p, prim);
    }
    case 4u: {
      return sdf_cylinder(p, prim);
    }
    default: {
      return vec4<f32>(0.0, 1.0, 0.0, SDF_FAR);
    }
  }
}

// All primitive data stays in bind space. The translation and quaternion
// are sampled at the end of this substep. Rewind by t seconds for continuous
// collision queries, using the *same* twist as the pressure boundary.
fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

fn rigid_sdf(prim: GpuColliderPrim, p: vec3<f32>, t: f32) -> vec4<f32> {
  if (prim.kind_flags.z == 0u) { return evaluate_prim(prim.kind_flags.x, prim, p); }
  var q = prim.rotation;
  let omega = prim.vel_ang_adh.xyz;
  let spin = length(omega);
  if (t > 0.0 && spin > 1e-7) {
    let angle = -0.5 * spin * t;
    let a = omega * (sin(angle) / spin);
    let w = cos(angle);
    q = vec4<f32>(w * q.xyz + q.w * a + cross(a, q.xyz), w * q.w - dot(a, q.xyz));
  }
  let origin = prim.pivot.xyz + prim.translation.xyz - t * prim.vel_lin.xyz;
  let local = prim.pivot.xyz + rotate(vec4<f32>(-q.xyz, q.w), p - origin);
  let sd = evaluate_prim(prim.kind_flags.x, prim, local);
  return vec4<f32>(rotate(q, sd.xyz), sd.w);
}

fn surface_velocity(prim: GpuColliderPrim, p: vec3<f32>, t: f32) -> vec3<f32> {
  let rewind = select(0.0, t, prim.kind_flags.z != 0u);
  let origin = prim.pivot.xyz + prim.translation.xyz - rewind * prim.vel_lin.xyz;
  return prim.vel_lin.xyz + cross(prim.vel_ang_adh.xyz, p - origin);
}

@compute @workgroup_size(64)
fn voxelize_colliders(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = params.grid_dims.x;
  let ny = params.grid_dims.y;
  let nz = params.grid_dims.z;
  let prim_count = params.grid_dims.w;

  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
    return;
  }
  let cell_idx = gid.x + gid.y * nx + gid.z * nx * ny;
  let cell_count = nx * ny * nz;
  if (cell_idx >= cell_count) {
    return;
  }

  let dx = params.domain_min_dx.w;
  let origin = params.domain_min_dx.xyz;
  let p = origin + (vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) + vec3<f32>(0.5)) * dx;

  let preserve = (params.flags.x & 1u) != 0u;

  var best_sdf: vec4<f32>;
  var best_vel: vec4<f32>;
  if (preserve) {
    best_sdf = grid_obs_sdf[cell_idx];
    best_vel = grid_obs_vel[cell_idx];
    if (!(best_sdf.w < SDF_FAR)) {
      best_sdf = vec4<f32>(0.0, 0.0, 1.0, SDF_FAR);
      best_vel = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
  } else {
    best_sdf = vec4<f32>(0.0, 0.0, 1.0, SDF_FAR);
    best_vel = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }

  let available = arrayLength(&prims) - params.flags.y;
  var count = prim_count;
  if (count > available) {
    count = available;
  }

  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let prim = prims[params.flags.y + i];
    let kind = prim.kind_flags.x;

    var sd: vec4<f32>;
    var deform_vel = vec3<f32>(0.0);
    if (kind == 5u) {
      sd = mesh_sdf(prim, p);
    } else if (kind == 6u) {
      let dh = deform_mesh_query(prim, p);
      sd = dh.sdf;
      deform_vel = dh.vel;
    } else {
      sd = rigid_sdf(prim, p, 0.0);
    }
    let d = sd.w;
    var n = sd.xyz;

    if (!(abs(d) <= 1e30)) {
      continue;
    }

    let n_len2 = dot(n, n);
    if (n_len2 < 0.5) {
      if (kind == 1u) {
        n = vec3<f32>(0.0, 1.0, 0.0);
      } else if (kind == 4u) {
        n = vec3<f32>(0.0, 0.0, 1.0);
      } else {
        n = safe_normalize(p - prim.p0.xyz, vec3<f32>(0.0, 1.0, 0.0));
      }
    } else {
      n = n * inverseSqrt(n_len2);
    }

    if (d < best_sdf.w) {
      var v: vec3<f32>;
      if (kind == 6u) {
        v = deform_vel;
      } else {
        v = surface_velocity(prim, p - n * d, 0.0);
      }
      let mat_packed = pack_wall_material(prim);
      best_sdf = vec4<f32>(n, d);
      best_vel = vec4<f32>(v, mat_packed);
    }
  }

  grid_obs_sdf[cell_idx] = best_sdf;
  grid_obs_vel[cell_idx] = best_vel;
}

// Unified drift for primary liquid and secondary droplets. One dispatch
// after both velocity kicks: even a new spray record advances only once.
struct Sim {
  grid_dims: vec4<u32>,
  domain_min_dx: vec4<f32>,
  domain_max_inv_dx: vec4<f32>,
  gravity_dt: vec4<f32>,
  fluid_phys: vec4<f32>,
  rheology: vec4<f32>,
  adhesion_a: vec4<f32>,
  adhesion_b: vec4<f32>,
  whitewater_cfg: vec4<f32>,
  force_field: vec4<f32>,
  bounds_flags: vec4<u32>,
  extra: vec4<f32>,
  witness_min: vec4<f32>,
  witness_max: vec4<f32>,
  foam_a: vec4<f32>, foam_b: vec4<f32>, densities: vec4<f32>,
};
struct Primary {
  pos_mass: vec4<f32>, vel_vol: vec4<f32>, c0_wet: vec4<f32>, c1_age: vec4<f32>, c2_flags: vec4<f32>,
};
@group(0) @binding(4) var<uniform> sim: Sim;
@group(0) @binding(5) var<storage, read_write> particles: array<Primary>;
@group(0) @binding(6) var<storage, read_write> spray: array<PackedDrop>;
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;

fn cell_of(x: vec3<f32>) -> u32 {
  let g = (x - params.domain_min_dx.xyz) / params.domain_min_dx.w;
  let n = params.grid_dims.xyz;
  let c = vec3<u32>(clamp(floor(g), vec3<f32>(0.0), vec3<f32>(n) - vec3<f32>(1.0)));
  return c.x + n.x * (c.y + n.y * c.z);
}

struct Contact {
  time: f32, normal: vec3<f32>, wall: vec3<f32>, gap: f32, friction: f32,
};

// Conservative advancement. The closest tangent plane is a supporting
// plane of each convex primitive, so distance/closing_speed cannot skip a
// thin translating plate. For rotation bound additional approach by |w|r.
// Return the earliest hit in [0,remaining], not a frozen swept union.
fn first_hit(p: vec3<f32>, v: vec3<f32>, remaining: f32, skin: f32) -> Contact {
  var hit: Contact;
  hit.time = remaining + 1.0;
  // A door resting on a domain face has no path underneath it. Include
  // that face in the same earliest-hit query: waiting for the end clamp
  // can put the centre on the *underside* of the door's rounded corner.
  for (var a = 0u; a < 3u; a++) {
    let upper = v[a] > 0.0;
    let bit = select(1u, 2u, upper) << (2u * a);
    if ((sim.bounds_flags.x & bit) == 0u || abs(v[a]) < 1e-8) { continue; }
    let gap = select(p[a] - sim.domain_min_dx[a], sim.domain_max_inv_dx[a] - p[a], upper) - skin;
    let t = max(gap, 0.0) / abs(v[a]);
    if (t <= remaining && t < hit.time) {
      hit.time = t;
      hit.gap = min(gap, 0.0);
      hit.normal = vec3<f32>(0.0);
      hit.normal[a] = select(1.0, -1.0, upper);
    }
  }
  let tol = 1e-4 * params.domain_min_dx.w;
  for (var i = 0u; i < params.grid_dims.w; i++) {
    let prim = prims[params.flags.y + i];
    let keyed = prim.kind_flags.z != 0u;
    let rel = select(v, v - prim.vel_lin.xyz, keyed);
    let spin = select(0.0, length(prim.vel_ang_adh.xyz), keyed);
    let r = length(p - prim.pivot.xyz - prim.translation.xyz) + remaining * (length(v) + length(prim.vel_lin.xyz));
    var time = 0.0;
    for (var it = 0; it < 24; it++) {
      let x = p + time * v;
      let sd = rigid_sdf(prim, x, remaining - time);
      let gap = sd.w - skin;
      let approach = -dot(rel, sd.xyz);
      if (gap <= tol) {
        let wall = surface_velocity(prim, x - sd.xyz * sd.w, remaining - time);
        if (time < hit.time && (gap < -tol || dot(v - wall, sd.xyz) < -1e-5 || approach > 1e-5)) {
          hit.time = time;
          hit.normal = sd.xyz;
          hit.wall = wall;
          hit.gap = gap;
          hit.friction = select(0.0, sim.adhesion_a.z, (prim.kind_flags.y & 1u) != 0u);
          if (prim.vel_ang_adh.w >= 0.0) { hit.friction = prim.vel_ang_adh.w; }
        }
        break;
      }
      let closing = approach + spin * r;
      if (closing <= 0.0) { break; }
      time += gap / closing;
      if (time > remaining || time >= hit.time) { break; }
    }
  }
  return hit;
}

// A caster/floor or jamb/door pinch can make alternating normals cancel.
// First retain the known side of contact if still feasible. Only in a
// genuinely closing gap search locally for a centre clearing the whole
// rigid union. This does not delete drops or change their age.
fn inside_domain(p: vec3<f32>, radius: f32) -> bool {
  let mask = sim.bounds_flags.x;
  for (var a = 0u; a < 3u; a++) {
    if ((mask & (1u << (2u * a))) != 0u && p[a] < sim.domain_min_dx[a] + radius) { return false; }
    if ((mask & (2u << (2u * a))) != 0u && p[a] > sim.domain_max_inv_dx[a] - radius) { return false; }
  }
  return true;
}

fn clear_centre(p: vec3<f32>, radius: f32) -> bool {
  if (!inside_domain(p, radius)) { return false; }
  for (var i = 0u; i < params.grid_dims.w; i++) {
    if (rigid_sdf(prims[params.flags.y + i], p, 0.0).w < radius) { return false; }
  }
  return true;
}

fn resolve_pinch(p: vec3<f32>, start: vec3<f32>, radius: f32) -> vec3<f32> {
  if (clear_centre(p, radius)) { return p; }
  if (clear_centre(start, radius)) { return start; }
  let dx = params.domain_min_dx.w;
  var r = 0.0625 * dx;
  for (var ring = 0; ring < 6; ring++) {
    for (var k = 0u; k < 27u; k++) {
      if (k == 13u) { continue; }
      let d = vec3<f32>(f32(k % 3u), f32((k / 3u) % 3u), f32(k / 9u)) - vec3<f32>(1.0);
      let q = p + r * d;
      if (clear_centre(q, radius)) { return q; }
    }
    r *= 2.0;
  }
  return p;
}

fn ballistic_primary(flags: u32) -> bool {
  return (sim.bounds_flags.x & (1u << 10u)) != 0u && (flags & (1u << 22u)) != 0u;
}

fn primary_radius(volume: f32, ballistic: bool) -> f32 {
  if (!ballistic) { return 0.15 * params.domain_min_dx.w; }
  // Volume of the unit-circumradius 80-face shell in mesher/droplets.rs.
  // Sweep its vertices' radius, not the smaller equal-volume smooth sphere.
  return pow(max(volume, 0.0) / 3.65871221, 1.0/3.0);
}

fn drift(start: vec3<f32>, velocity: vec3<f32>, momentum: vec3<f32>, radius: f32,
         secondary: bool, ballistic: bool, dt: f32) -> Drift {
  let dx = params.domain_min_dx.w;
  let restitution = select(0.0, 0.28, secondary);
  var left = dt;
  var p = start;
  var v = velocity;
  // Sweep the RK3 chord, applying actual contact constraints independently
  // to the carried FLIP momentum. A free flight returns momentum unchanged.
  let separate = !secondary && (sim.bounds_flags.x & (1u << 10u)) != 0u;
  var carried = momentum;
  // A centre sample differs by <= sqrt(3)/2 dx from the analytic
  // distance. Add both displacements to reject only unreachable solids.
  let reach = length(v) * dt + bitcast<f32>(params.flags.z) + radius + dx;
  if (params.grid_dims.w > 0u && grid_obs_sdf[cell_of(p)].w <= reach) {
    for (var bounce = 0; bounce < 4; bounce++) {
      let hit = first_hit(p, v, left, radius);
      if (hit.time > left) { break; }
      p += hit.time * v + hit.normal * (0.0002 * dx - hit.gap);
      left -= hit.time;
      let rel = v - hit.wall;
      let vn = dot(rel, hit.normal);
      let vt = rel - hit.normal * vn;
      let slide = exp(-8.0 * hit.friction * dt);
      v -= hit.normal * ((1.0 + restitution) * min(vn, 0.0)) + vt * (1.0 - slide);
      if (separate) {
        let u = carried - hit.wall;
        let un = dot(u, hit.normal);
        carried -= hit.normal * min(un, 0.0) + (u - un * hit.normal) * (1.0 - slide);
      }
      if (bounce == 3) { left = 0.0; }
    }
  }

  // Triangle bands may share the domain with moving analytic primitives.
  // Reconstruct local distance from pseudonormals in half-voxel segments.
  // Keyed bands move at most a quarter voxel per substep (wall CFL).
  if (params.flags.x != 0u) {
    let stride = select(0.5*dx, clamp(radius, 0.125*dx, 0.5*dx), ballistic);
    let steps = clamp(u32(ceil(length(v) * left / stride)), 1u, select(64u, 4096u, ballistic));
    for (var j = 0u; j < steps; j++) {
      p += v * (left / f32(steps));
      let index = cell_of(p);
      let a = grid_obs_sdf[index];
      if (a.w > dx + radius) { continue; }
      let n = safe_normalize(a.xyz, vec3<f32>(0.0, 0.0, 1.0));
      let pc = params.domain_min_dx.xyz + (floor((p - params.domain_min_dx.xyz) / dx) + vec3<f32>(0.5)) * dx;
      let gap = a.w + dot(p - pc, n) - radius;
      if (gap < 0.0) {
        p -= n * gap;
        v -= n * ((1.0 + restitution) * min(dot(v - grid_obs_vel[index].xyz, n), 0.0));
        if (separate) { carried -= n * min(dot(carried - grid_obs_vel[index].xyz, n), 0.0); }
      }
    }
  } else {
    p += v * left;
  }

  // MAC cell centres are half a pitch from closed walls. A full-cell
  // guard compressed resting phase layers on the first drift.
  let margin = select(select(dx,0.5*dx,PHASES && sim.densities.x>0.0), radius, secondary || ballistic);
  let bounded=domain_boundary(p,select(v,carried,separate),margin,restitution,sim.domain_min_dx.xyz,sim.domain_max_inv_dx.xyz,sim.bounds_flags.x);
  p=bounded.pos;
  v=bounded.vel;
  let live=bounded.live;

  // Recheck seams at the actual end pose. A projection from one wall can
  // put a point inside its neighbour (jamb/leaf or leaf/lintel).
  if (params.grid_dims.w > 0u && grid_obs_sdf[cell_of(p)].w <= radius + 1.5 * dx) {
    for (var iter = 0u; iter < 4u; iter++) {
      var corrected = false;
      for (var i = 0u; i < params.grid_dims.w; i++) {
        let prim = prims[params.flags.y + i];
        let sd = rigid_sdf(prim, p, 0.0);
        if (prim.kind_flags.w != 0u && iter == 0u && sd.w < radius + select(0.42 * dx, 0.04 * dx, secondary)) {
          deposit(i, prim, p - sd.w * sd.xyz, sd.xyz, start, secondary);
        }
        if (sd.w < radius) {
          let wall = surface_velocity(prim, p - sd.xyz * sd.w, 0.0);
          p += sd.xyz * (radius - sd.w + 0.0001 * dx);
          v -= sd.xyz * ((1.0 + restitution) * min(dot(v - wall, sd.xyz), 0.0));
          corrected = true;
        }
      }
      if (!corrected) { break; }
      if (iter == 3u || !inside_domain(p, radius)) {
        p = resolve_pinch(p, start, radius);
        break;
      }
    }
  }
  if ((params.flags.x & 1u) != 0u && (params.flags.w & 65535u) != 0u) {
    let band = radius + select(0.42 * dx, 0.04 * dx, secondary);
    if (grid_obs_sdf[cell_of(p)].w <= band + dx) { deposit_mesh(p, band, secondary, params.flags.w >> 16u, arrayLength(&charts)); }
  }
  let speed = length(v);
  if (speed > sim.rheology.w) {
    if (!secondary) { atomicAdd(&counts[4], 1u); }
    v *= sim.rheology.w / speed;
  }
  return Drift(p, v, live);
}

// Count violations in the existing summary readback, including
// between output samples. No host readback of primary particle arrays.
fn witness(p: vec3<f32>, lane: u32) {
  if (sim.witness_min.w > 0.0 && all(p >= sim.witness_min.xyz) && all(p <= sim.witness_max.xyz)) {
    atomicAdd(&counts[lane], 1u);
  }
}

@compute @workgroup_size(128)
fn advect_particles(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  let last = (sim.bounds_flags.y & 65536u) != 0u;
  // Process the sparse spray lanes first: FXC on Intel UHD can lose the device
  // when divergent droplet drift follows the primary speed reduction. The two
  // pools are disjoint and share only order-independent atomic reductions.
  if (AERATION && i < u32(sim.whitewater_cfg.w)) {
    let w = spray[i];
    if (drop_live(w)) {
      let dx = params.domain_min_dx.w;
      let pos=params.domain_min_dx.xyz+dx*drop_cell(w,params.grid_dims.xyz);
      let radius=drop_radius(w,max(1e-5,min(0.36*dx,sim.witness_max.w)));
      // A V6 spray record can be born part-way through this step.
      // Shorten the entire swept interval (including moving-wall hits),
      // not just the final displacement. Survivors get the full step.
      let dt = sim.gravity_dt.w;
      let travel = dt - clamp(w.birth - sim.extra.x, 0.0, dt);
      let state=drift(pos,drop_velocity(w),drop_velocity(w),radius+0.002*dx,true,false,
                      select(dt,travel,(sim.bounds_flags.x & 1024u) != 0u));
      var out=set_position(w,(state.pos-params.domain_min_dx.xyz)/dx,params.grid_dims.xyz);
      out.vxy=pack2x16float(state.vel.xy);
      out.vz_time=select(0u,(w.vz_time&0xffff0000u)|(pack2x16float(vec2<f32>(state.vel.z,0.0))&65535u),state.live);
      if (last && sim.foam_b.w>0.0) {
        // The grid is only a broad phase for analytic walls. The 1-Lipschitz
        // centre bound is conservative for static triangle bands too.
        var gap = grid_obs_sdf[cell_of(state.pos)].w - 0.867*dx;
        if (params.flags.x==0u && gap<5.0*dx) {
          gap=SDF_FAR;
          for(var j=0u;j<params.grid_dims.w;j++){
            gap=min(gap,rigid_sdf(prims[params.flags.y+j],state.pos,0.0).w);
          }
        }
        for(var a=0u;a<3u;a++){
          if ((sim.bounds_flags.x&(1u<<(2u*a)))!=0u){gap=min(gap,state.pos[a]-sim.domain_min_dx[a]);}
          if ((sim.bounds_flags.x&(2u<<(2u*a)))!=0u){gap=min(gap,sim.domain_max_inv_dx[a]-state.pos[a]);}
        }
        // Round clearance down; reserve position quantization in the skin.
        out.y=(out.y&~(511u<<20u))|(u32(clamp(gap*128.0/dx,0.0,511.0))<<20u);
      }
      spray[i]=out;
      witness(state.pos, 2u);
      if (last && state.live) { atomicAdd(&counts[3], 1u); }
    }
  }
  if (i < sim.grid_dims.w) {
    let p = particles[i];
    let flags = bitcast<u32>(p.c2_flags.w);
    if ((flags & 1u) != 0u) {
      var transport = p.vel_vol.xyz;
      if ((sim.bounds_flags.x & (1u << 10u)) != 0u) {
        let j = 24u + 3u*i;
        transport = bitcast<vec3<f32>>(vec3<u32>(atomicLoad(&counts[j]), atomicLoad(&counts[j+1u]),
                                                atomicLoad(&counts[j+2u])));
      }
      let ballistic = ballistic_primary(flags);
      let radius = primary_radius(p.vel_vol.w, ballistic);
      let state = drift(p.pos_mass.xyz, transport, p.vel_vol.xyz, radius, false, ballistic, sim.gravity_dt.w);
      particles[i].pos_mass = vec4<f32>(state.pos, p.pos_mass.w);
      particles[i].vel_vol = vec4<f32>(state.vel, p.vel_vol.w);
      particles[i].c2_flags.w = bitcast<f32>(select(0u, flags & ~4u, state.live));
      witness(state.pos, 1u);
      atomicMax(&counts[6], u32(length(state.vel) * 4096.0));
    }
  }
}

// Optional bind-space receivers. Each primitive directly addresses its
// own chart range. A sticky mesh owns one sample per vertex (a skin); its
// triangles follow every sample-owning chart as a preorder BVH and reuse
// this layout: span.zw and flow.x hold the three vertex samples, origin,
// u and v the first vertex and the two edges leaving it.
struct WetChart {
  span: vec4<u32>, // primitive, first texel, width, height
  origin: vec4<f32>, // .w triangle apex as fraction of the base
  u: vec4<f32>,      // local U and reciprocal pitch
  v: vec4<f32>,      // local V and reciprocal pitch
  flow: vec4<f32>,   // projected gravity, frame dt, pressure dx
  lo: vec4<f32>,     // mesh subtree bounds and skip link
  hi: vec4<f32>,     // .w 0 flat, 1 cylindrical, 2 disk, 3 skin
}
@group(0) @binding(8) var<storage, read> charts: array<WetChart>;
@group(0) @binding(9) var<storage, read_write> hits: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read> previous_film: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> next_film: array<vec4<f32>>;

// Evaluate a smooth, swept footprint in texel space. Sampling a moving
// contact only at substep endpoints left a dashed line on fine receivers.
// Secondary drops have a smaller, lighter footprint than primary parcels.
fn splat(c: WetChart, uv: vec2<f32>, travel: vec2<f32>, secondary: bool) {
  let size = vec2<i32>(c.span.zw);
  let wrap = c.hi.w == 1.0;
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(size))) { return; }
  let r = clamp(c.flow.w * select(0.52, 0.20, secondary) * vec2<f32>(c.u.w, c.v.w),
                vec2<f32>(1.32), vec2<f32>(3.5));
  let end = uv - vec2<f32>(0.5);
  let delta = travel * min(1.0, 6.0 / max(length(travel), 1e-5));
  let line = delta / r;
  let inv = 1.0 / max(dot(line, line), 1e-6);
  let lo = vec2<i32>(ceil(min(end, end - delta) - r));
  let hi = vec2<i32>(floor(max(end, end - delta) + r));
  for (var y = max(0,lo.y); y <= min(hi.y, size.y-1); y++) {
    for (var x = lo.x; x <= hi.x; x++) {
      if (!wrap && (x < 0 || x >= size.x)) { continue; }
      let q = (end - vec2<f32>(f32(x), f32(y))) / r;
      let t = q - line * clamp(dot(q,line) * inv, 0.0, 1.0);
      let falloff = 1.0 - smoothstep(0.035, 1.0, dot(t,t));
      let weight = u32(round(falloff * select(255.0, 88.0, secondary)));
      if (weight == 0u) { continue; }
      let col = u32((x + 2 * size.x) % size.x);
      atomicMax(&hits[c.span.y + col + u32(y) * c.span.z], weight);
    }
  }
}

fn deposit(i: u32, prim: GpuColliderPrim, point: vec3<f32>, normal: vec3<f32>,
           start: vec3<f32>, secondary: bool) {
  let inv = vec4<f32>(-prim.rotation.xyz, prim.rotation.w);
  let p = prim.pivot.xyz + rotate(inv, point - prim.pivot.xyz - prim.translation.xyz);
  let n = rotate(inv, normal);
  let wall = select(vec3<f32>(0.0), surface_velocity(prim, point, 0.0), prim.kind_flags.z != 0u);
  let sweep = rotate(inv, point - start - wall * sim.gravity_dt.w);
  for (var k = prim.kind_flags.w >> 16u; k < (prim.kind_flags.w & 65535u); k++) {
    let c = charts[k];
    if (c.span.x != i) { continue; }
    let d = p - c.origin.xyz;
    let u = c.u.xyz;
    let v = c.v.xyz;
    let pitch = vec2<f32>(c.u.w, c.v.w);
    if (c.hi.w == 1.0) {
      // Longitude around a sphere, capsule or cylinder. The rounded
      // portions use arc length for V so poles don't steal side density.
      let axial = clamp(dot(n, v), -1.0, 1.0);
      let cylinder = prim.kind_flags.x == 4u;
      if (cylinder && abs(axial) > 0.7) { continue; }
      let angle = atan2(dot(n, cross(v, u)), dot(n, u));
      let radius = prim.p0.w;
      let arc = select((1.570796327 + asin(axial) - axial) * radius, 0.0, cylinder);
      let uv = vec2<f32>(fract(angle / 6.283185307) * f32(c.span.z), (dot(d,v) + arc) * pitch.y);
      splat(c, uv, vec2<f32>(0.0), secondary);
    } else {
      let facing = cross(u, v);
      if (dot(facing, n) < 0.5) { continue; }
      var uv = vec2<f32>(dot(d, u), dot(d, v)) * pitch;
      var travel = vec2<f32>(dot(sweep, u), dot(sweep, v)) * pitch;
      // Don't paint the airborne part of an impact.
      if (abs(dot(sweep, facing)) > 0.65 * c.flow.w) { travel = vec2<f32>(0.0); }
      if (c.hi.w == 2.0) {
        let half = vec2<f32>(c.span.zw) * 0.5;
        let a = uv / half - vec2<f32>(1.0);
        uv = half * (vec2<f32>(1.0) + a * length(a) / max(max(abs(a.x),abs(a.y)), 1e-6));
        travel = vec2<f32>(0.0);
      }
      splat(c, uv, travel, secondary);
    }
  }
}

// A contact marks the three vertices of the skin triangle under it. The
// film lives on the welded mesh, so nothing stops at a triangle edge.
fn deposit_mesh(p: vec3<f32>, reach: f32, secondary: bool, first: u32, end: u32) {
  var k = first;
  while (k < end) {
    let c = charts[k];
    if (any(p < c.lo.xyz - vec3<f32>(reach)) || any(p > c.hi.xyz + vec3<f32>(reach))) {
      k = u32(c.lo.w);
      continue;
    }
    k++;
    let e1 = c.u.xyz;
    let e2 = c.v.xyz;
    let normal = cross(e1, e2);
    let area = length(normal);
    if (area < 1e-12) { continue; }
    let d = p - c.origin.xyz;
    let gap = dot(d, normal) / area;
    if (gap < -0.002 * c.flow.w || gap > reach) { continue; }
    let d00 = dot(e1, e1);
    let d01 = dot(e1, e2);
    let d11 = dot(e2, e2);
    let d20 = dot(d, e1);
    let d21 = dot(d, e2);
    let inv = 1.0 / max(d00 * d11 - d01 * d01, 1e-24);
    let b = (d11 * d20 - d01 * d21) * inv;
    let g = (d00 * d21 - d01 * d20) * inv;
    // The neighbour across an edge takes a contact just outside this one.
    if (min(1.0 - b - g, min(b, g)) < -0.08) { continue; }
    let q = d - normal * (gap / area);
    // Never smaller than the triangle: a drop always finds a vertex.
    let r = max(c.flow.w * select(0.36, 0.20, secondary), sqrt(max(d00, d11)));
    let far = vec3<f32>(dot(q, q), dot(q - e1, q - e1), dot(q - e2, q - e2)) / (r * r);
    let ids = vec3<u32>(c.span.z, c.span.w, bitcast<u32>(c.flow.x));
    for (var j = 0u; j < 3u; j++) {
      let falloff = 1.0 - smoothstep(0.035, 1.0, far[j]);
      let weight = u32(round(falloff * select(255.0, 88.0, secondary)));
      if (weight > 0u) { atomicMax(&hits[ids[j]], weight); }
    }
  }
}
// For viscous runoff v = rho h² g_t/(3 mu), the characteristic
// speed of the flux h*v is 3*v. Limit the Courant sum to 0.9 at
// that speed, otherwise the finer grids develop a checkerboard.
fn runoff(c: WetChart, h: f32) -> vec2<f32> {
  let v = c.flow.xy * (1060.0 / (3.0 * 0.045)) * h * h;
  let courant = abs(v) * c.flow.z * vec2<f32>(c.u.w, c.v.w);
  return v * min(1.0, 0.30 / max(courant.x + courant.y, 1e-6));
}

// Variation in retained film belongs to the wall, not the texel index.
// A physical correlation length makes a wetting lane persist across
// neighbouring rows. Only a contact can deposit film; gravity advances it.
fn retention(p: vec2<f32>, seed: u32) -> f32 {
  let q = vec2<u32>(floor(p));
  let base = seed + q.x * 747796405u + q.y * 2891336453u;
  var key = base + vec4<u32>(0u, 747796405u, 2891336453u, 3639132858u);
  key = ((key >> ((key >> vec4<u32>(28u)) + vec4<u32>(4u))) ^ key) * 277803737u;
  let values = vec4<f32>((key ^ (key >> vec4<u32>(22u))) >> vec4<u32>(24u)) / 255.0;
  let f = fract(p);
  let t = f * f * (vec2<f32>(3.0) - 2.0 * f);
  let row = mix(values.xz, values.yw, t.x);
  return mix(row.x, row.y, t.y);
}

// Flat atlas launch. A max-width × max-height dispatch per chart can
// spend most of a frame visiting the empty space around thin door edges.
@compute @workgroup_size(128)
fn advance_wetting(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&previous_film)) { return; }
  var lo = 0u;
  var hi = arrayLength(&charts);
  while (lo + 1u < hi) {
    let mid = (lo + hi) / 2u;
    if (charts[mid].span.y <= i) { lo = mid; } else { hi = mid; }
  }
  let c = charts[lo];
  if (c.hi.w == 3.0) {
    // A skin has no neighbours here. Keep the recent contact for the
    // host, which advances the film along the mesh edges.
    let touch = f32(atomicExchange(&hits[i], 0u)) / 255.0;
    let before = previous_film[i];
    next_film[i] = vec4<f32>(max(before.x * exp(-30.0 * c.flow.z), touch), 0.0, 0.0,
                             max(before.w * exp(-0.08 * c.flow.z), touch));
    return;
  }
  let index = i - c.span.y;
  let xy = vec2<u32>(index % c.span.z, index / c.span.z);
  let dt = c.flow.z;
  let old = previous_film[i];
  let speed = runoff(c, old.x);
  let dx = vec2<f32>(c.u.w, c.v.w);
  var h = old.x * (1.0 - dot(abs(speed) * dt, dx));
  for (var axis = 0u; axis < 2u; axis++) {
    let diff = select(-1, 1, c.flow[axis] < 0.0);
    let q = i32(xy[axis]) + diff;
    if (q < 0 || q >= i32(c.span[axis + 2u])) { continue; }
    let j = u32(i32(i) + diff * select(1, i32(c.span.z), axis == 1u));
    let src = previous_film[j].x;
    h += src * abs(runoff(c, src)[axis]) * dt * dx[axis];
  }
  let contact = f32(atomicExchange(&hits[i], 0u)) / 255.0;
  h *= exp(-dt * 0.35);
  if (contact > 0.0) {
    let metres = (vec2<f32>(xy) + vec2<f32>(0.5)) / dx;
    let scale = vec2<f32>(0.026, mix(0.026, 0.21, abs(c.v.z)));
    let seed = c.span.x * 1597334677u;
    let pin = mix(retention(metres / scale, seed),
                  retention(metres / scale * 2.7, seed + 3049u), 0.32);
    let depth = mix(0.00016, 0.0018, smoothstep(0.22, 0.80, pin));
    h = max(h, contact * depth);
  }
  h = min(h, 0.0025);
  let wet = max(old.w * exp(-0.08 * dt), max(contact, smoothstep(0.00005, 0.0008, h)));
  next_film[i] = vec4<f32>(h, h * runoff(c, h), wet);
}

// A keyed descriptor's nonzero .z doubles as the root of a stackless
// bind-space BVH in the immutable tail of prims (see collision_nodes).
// Each node owns a triangle and a skip link to the end of its subtree.
fn vertex_pseudo(bits: u32) -> vec3<f32> {
  let v = vec3<u32>(bits, bits >> 10u, bits >> 20u);
  return vec3<f32>(bitcast<vec3<i32>>(v << vec3<u32>(22u)) >> vec3<u32>(22u));
}

struct MeshClosest {
  delta: vec3<f32>,
  pseudo: vec3<f32>,
}

fn edge_point(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, edge: vec3<f32>,
              va: u32, vb: u32) -> MeshClosest {
  let e = b - a;
  let t = clamp(dot(p - a, e) / max(dot(e, e), 1e-30), 0.0, 1.0);
  var n = edge;
  if (t <= 0.0) { n = vertex_pseudo(va); }
  if (t >= 1.0) { n = vertex_pseudo(vb); }
  return MeshClosest(p - a - t * e, n);
}

fn triangle_point(p: vec3<f32>, node: GpuColliderPrim) -> MeshClosest {
  let a = node.vel_lin.xyz;
  let b = node.vel_ang_adh.xyz;
  let c = node.rotation.xyz;
  let n = cross(b - a, c - a);
  if (dot(n, cross(b - a, p - a)) >= 0.0 &&
      dot(n, cross(c - b, p - b)) >= 0.0 &&
      dot(n, cross(a - c, p - c)) >= 0.0) {
    let unit = normalize(n);
    return MeshClosest(unit * dot(unit, p - a), unit);
  }
  let ids = node.kind_flags.yzw;
  var best = edge_point(p, a, b, node.pivot.xyz, ids.x, ids.y);
  let bc = edge_point(p, b, c, node.translation.xyz, ids.y, ids.z);
  if (dot(bc.delta, bc.delta) < dot(best.delta, best.delta)) { best = bc; }
  let ca = edge_point(p, c, a, vec3<f32>(node.p0.w, node.p1.w, node.rotation.w), ids.z, ids.x);
  if (dot(ca.delta, ca.delta) < dot(best.delta, best.delta)) { best = ca; }
  return best;
}

fn box_delta(p: vec3<f32>, node: GpuColliderPrim) -> vec3<f32> {
  return p - clamp(p, node.p0.xyz, node.p1.xyz);
}

// Descend toward the nearer child to seed an upper bound. Any vertex
// of the selected leaf lies on the surface. The exact traversal below
// still checks every subtree that might improve that distance.
fn mesh_upper_bound(p: vec3<f32>, root: u32) -> f32 {
  var k = root;
  loop {
    let end = prims[k].kind_flags.x;
    if (k + 1u >= end) { break; }
    k++;
    let right = prims[k].kind_flags.x;
    if (right < end) {
      let a = box_delta(p, prims[k]);
      let b = box_delta(p, prims[right]);
      if (dot(b,b) < dot(a,a)) { k = right; }
    }
  }
  let v = p - prims[k].vel_lin.xyz;
  return dot(v,v) * 1.0001 + 1e-12;
}

fn mesh_distance(p: vec3<f32>, root: u32) -> vec4<f32> {
  let first = prims[root];
  let outside = box_delta(p, first);
  let band = 4.0 * params.domain_min_dx.w;
  // Outside the support band the box is a conservative lower bound for
  // swept advancement. Never truncate the interior of a closed solid.
  if (dot(outside, outside) > band * band) {
    return vec4<f32>(normalize(outside), length(outside));
  }
  var best2 = mesh_upper_bound(p, root);
  var closest: MeshClosest;
  var k = root;
  while (k < first.kind_flags.x) {
    let node = prims[k];
    let lower = box_delta(p, node);
    if (dot(lower, lower) >= best2) {
      k = node.kind_flags.x;
      continue;
    }
    k++;
    let point = triangle_point(p, node);
    let d2 = dot(point.delta, point.delta);
    if (d2 < best2) {
      best2 = d2;
      closest = point;
    }
  }
  let dist = sqrt(best2);
  let side = select(1.0, -1.0, dot(closest.delta, closest.pseudo) < 0.0);
  let normal = safe_normalize(side * closest.delta, safe_normalize(closest.pseudo, vec3<f32>(0.,0.,1.)));
  return vec4<f32>(normal, side * dist);
}


fn mesh_sdf(prim: GpuColliderPrim, p: vec3<f32>) -> vec4<f32> {
  let q = prim.rotation;
  let local = prim.pivot.xyz + rotate(vec4<f32>(-q.xyz, q.w), p - prim.pivot.xyz - prim.translation.xyz);
  let sd = mesh_distance(local, prim.kind_flags.z);
  return vec4<f32>(rotate(q, sd.xyz), sd.w);
}

struct DeformClosest {
  delta: vec3<f32>,
  bary: vec3<f32>,
  feature: u32, // 0=face, 1..3=vertex 0..2, 4..6=edge ab,bc,ca
}

struct DeformHit {
  sdf: vec4<f32>,
  vel: vec3<f32>,
}

fn deform_triangle_point(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> DeformClosest {
  let ab = b - a;
  let ac = c - a;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) {
    return DeformClosest(ap, vec3<f32>(1.0, 0.0, 0.0), 1u);
  }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) {
    return DeformClosest(bp, vec3<f32>(0.0, 1.0, 0.0), 2u);
  }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let denom = d1 - d3;
    let v = select(0.0, d1 / denom, denom > 0.0);
    return DeformClosest(p - (a + v * ab), vec3<f32>(1.0 - v, v, 0.0), 4u);
  }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) {
    return DeformClosest(cp, vec3<f32>(0.0, 0.0, 1.0), 3u);
  }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let denom = d2 - d6;
    let w = select(0.0, d2 / denom, denom > 0.0);
    return DeformClosest(p - (a + w * ac), vec3<f32>(1.0 - w, 0.0, w), 6u);
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let denom = (d4 - d3) + (d5 - d6);
    let w = select(0.0, (d4 - d3) / denom, denom > 0.0);
    return DeformClosest(p - (b + w * (c - b)), vec3<f32>(0.0, 1.0 - w, w), 5u);
  }
  let sum = va + vb + vc;
  let inv = select(0.0, 1.0 / sum, sum > 0.0);
  let v = vb * inv;
  let w = vc * inv;
  let u = 1.0 - v - w;
  let n = cross(ab, ac);
  let nl2 = dot(n, n);
  var delta = p - (a + ab * v + ac * w);
  if (nl2 > 1e-24) {
    let unit = n * inverseSqrt(nl2);
    delta = unit * dot(unit, ap);
  }
  return DeformClosest(delta, vec3<f32>(u, v, w), 0u);
}

fn deform_box_delta(p: vec3<f32>, k: u32, alpha: f32) -> vec3<f32> {
  let lo = mix(prims[k].p0.xyz, prims[k + 1u].pivot.xyz, alpha);
  let hi = mix(prims[k].p1.xyz, prims[k + 1u].translation.xyz, alpha);
  let eps = 1e-6 * (vec3<f32>(1.0) + max(abs(lo), abs(hi)));
  return p - clamp(p, lo - eps, hi + eps);
}

// Deforming mesh (kind == 6u): 2 GpuColliderPrim records per preorder BVH node,
// endpoint AABBs at alpha=0 (n0.p0/p1) and alpha=1 (n1.pivot/translation)
// interpolated tightly at alpha = prim.p0.x, exact linear vertex interpolation,
// angle-weighted pseudonormals, and barycentric surface velocity using inv_dt = prim.p0.y.
fn deform_mesh_query(prim: GpuColliderPrim, p: vec3<f32>) -> DeformHit {
  let root = prim.kind_flags.z;
  if (root == 0xffffffffu) {
    return DeformHit(vec4<f32>(0.0, 0.0, 1.0, SDF_FAR), vec3<f32>(0.0));
  }
  let alpha = clamp(prim.p0.x, 0.0, 1.0);
  let inv_dt = prim.p0.y;
  let outside = deform_box_delta(p, root, alpha);
  let band = 4.0 * params.domain_min_dx.w;
  if (dot(outside, outside) > band * band) {
    return DeformHit(vec4<f32>(normalize(outside), length(outside)), vec3<f32>(0.0));
  }
  var uk = root;
  loop {
    let uend = prims[uk].kind_flags.x;
    if (uk + 2u >= uend) { break; }
    uk += 2u;
    let right = prims[uk].kind_flags.x;
    if (right < uend) {
      let da = deform_box_delta(p, uk, alpha);
      let db = deform_box_delta(p, right, alpha);
      if (dot(db, db) < dot(da, da)) { uk = right; }
    }
  }
  var best2 = 1e30;
  if ((prims[uk + 1u].kind_flags.x & 1u) == 0u) {
    let ua = mix(prims[uk].vel_lin.xyz, prims[uk + 1u].vel_lin.xyz, alpha);
    let ub = mix(prims[uk].vel_ang_adh.xyz, prims[uk + 1u].vel_ang_adh.xyz, alpha);
    let uc = mix(prims[uk].rotation.xyz, prims[uk + 1u].rotation.xyz, alpha);
    let sc = deform_triangle_point(p, ua, ub, uc);
    best2 = dot(sc.delta, sc.delta) * 1.0001 + 1e-12;
  }
  var best_k = 0xffffffffu;
  var closest = DeformClosest(vec3<f32>(0.0), vec3<f32>(1.0, 0.0, 0.0), 0u);
  var k = root;
  let root_end = prims[root].kind_flags.x;
  while (k < root_end) {
    let lower = deform_box_delta(p, k, alpha);
    if (dot(lower, lower) >= best2) {
      k = prims[k].kind_flags.x;
      continue;
    }
    let n0 = prims[k];
    let n1 = prims[k + 1u];
    let cur = k;
    k += 2u;
    if ((n1.kind_flags.x & 1u) != 0u) { continue; }
    let a = mix(n0.vel_lin.xyz, n1.vel_lin.xyz, alpha);
    let b = mix(n0.vel_ang_adh.xyz, n1.vel_ang_adh.xyz, alpha);
    let c = mix(n0.rotation.xyz, n1.rotation.xyz, alpha);
    let td = p - clamp(p, min(a, min(b, c)), max(a, max(b, c)));
    if (dot(td, td) >= best2) { continue; }
    let cand = deform_triangle_point(p, a, b, c);
    let d2 = dot(cand.delta, cand.delta);
    if (d2 < best2) {
      best2 = d2;
      best_k = cur;
      closest = cand;
    }
  }
  if (best_k == 0xffffffffu) {
    return DeformHit(vec4<f32>(0.0, 0.0, 1.0, SDF_FAR), vec3<f32>(0.0));
  }
  let n0 = prims[best_k];
  let n1 = prims[best_k + 1u];
  let a0 = n0.vel_lin.xyz;
  let b0 = n0.vel_ang_adh.xyz;
  let c0 = n0.rotation.xyz;
  let a1 = n1.vel_lin.xyz;
  let b1 = n1.vel_ang_adh.xyz;
  let c1 = n1.rotation.xyz;
  let a = mix(a0, a1, alpha);
  let b = mix(b0, b1, alpha);
  let c = mix(c0, c1, alpha);
  let face_n = safe_normalize(cross(b - a, c - a), vec3<f32>(0.0, 0.0, 1.0));
  var pseudo = face_n;
  switch (closest.feature) {
    case 1u: {
      let p0 = safe_normalize(vertex_pseudo(n0.kind_flags.y), face_n);
      let p1 = safe_normalize(vertex_pseudo(n1.kind_flags.y), face_n);
      pseudo = safe_normalize(mix(p0, p1, alpha), face_n);
    }
    case 2u: {
      let p0 = safe_normalize(vertex_pseudo(n0.kind_flags.z), face_n);
      let p1 = safe_normalize(vertex_pseudo(n1.kind_flags.z), face_n);
      pseudo = safe_normalize(mix(p0, p1, alpha), face_n);
    }
    case 3u: {
      let p0 = safe_normalize(vertex_pseudo(n0.kind_flags.w), face_n);
      let p1 = safe_normalize(vertex_pseudo(n1.kind_flags.w), face_n);
      pseudo = safe_normalize(mix(p0, p1, alpha), face_n);
    }
    case 4u: {
      pseudo = safe_normalize(mix(n0.pivot.xyz, n1.p0.xyz, alpha), face_n);
    }
    case 5u: {
      pseudo = safe_normalize(mix(n0.translation.xyz, n1.p1.xyz, alpha), face_n);
    }
    case 6u: {
      let e0 = vec3<f32>(n0.p0.w, n0.p1.w, n0.rotation.w);
      let e1 = vec3<f32>(n1.p0.w, n1.p1.w, n1.rotation.w);
      pseudo = safe_normalize(mix(e0, e1, alpha), face_n);
    }
    default: {}
  }
  let dist = sqrt(best2);
  let side = select(1.0, -1.0, dot(closest.delta, pseudo) < 0.0);
  let normal = safe_normalize(side * closest.delta, pseudo);
  let va = (a1 - a0) * inv_dt;
  let vb = (b1 - b0) * inv_dt;
  let vc = (c1 - c0) * inv_dt;
  let vel = closest.bary.x * va + closest.bary.y * vb + closest.bary.z * vc;
  return DeformHit(vec4<f32>(normal, side * dist), vel);
}

// The existing half-cell grid march handles travel through the moving
// band. Correct contacts against the actual substep geometry before the
// next transfer. Keep this traversal out of the analytic bounce loops:
// FXC inlines each call and the Intel DX12 driver can drop the dispatch.
@compute @workgroup_size(128)
fn mesh_contacts(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  let secondary = gid.z != 0u;
  let dx = params.domain_min_dx.w;
  var p: vec3<f32>;
  var v: vec3<f32>;
  var radius: f32;
  if (secondary) {
    if (i >= u32(sim.whitewater_cfg.w)) { return; }
    let w = spray[i];
    if (!drop_live(w)) { return; }
    p = params.domain_min_dx.xyz + dx * drop_cell(w, params.grid_dims.xyz);
    v = drop_velocity(w);
    radius = drop_radius(w,max(1e-5,min(0.36*dx,sim.witness_max.w))) + 0.002*dx;
  } else {
    if (i >= sim.grid_dims.w || (bitcast<u32>(particles[i].c2_flags.w) & 1u) == 0u) { return; }
    p = particles[i].pos_mass.xyz;
    v = particles[i].vel_vol.xyz;
    radius = primary_radius(particles[i].vel_vol.w, ballistic_primary(bitcast<u32>(particles[i].c2_flags.w)));
  }
  let band = radius + select(0.24*dx,0.04*dx,secondary);
  if (grid_obs_sdf[cell_of(p)].w > band + dx) { return; }
  var changed = false;
  for (var j = 0u; j < params.grid_dims.w; j++) {
    let prim = prims[params.flags.y + j];
    let kind = prim.kind_flags.x;
    if (kind != 5u && kind != 6u) { continue; }
    var sd: vec4<f32>;
    var wall: vec3<f32>;
    if (kind == 6u) {
      let dh = deform_mesh_query(prim, p);
      sd = dh.sdf;
      if (sd.w > radius + 0.001*dx) { continue; }
      wall = dh.vel;
    } else {
      sd = mesh_sdf(prim, p);
      if (sd.w > radius + 0.001*dx) { continue; }
      wall = surface_velocity(prim, p - sd.w * sd.xyz, 0.0);
    }
    p += sd.xyz * max(0.0, radius - sd.w);
    let rel = v - wall;
    let vn = dot(rel, sd.xyz);
    var friction = select(0.0,sim.adhesion_a.z,(prim.kind_flags.y & 1u) != 0u);
    if (prim.vel_ang_adh.w >= 0.0) { friction = prim.vel_ang_adh.w; }
    v -= sd.xyz * (select(1.0,1.28,secondary) * min(vn,0.0))
       + (rel - vn * sd.xyz) * (1.0 - exp(-8.0 * friction * sim.gravity_dt.w));
    changed = true;
  }
  if ((params.flags.w & 65535u) != 0u) {
    // One inverse transform per skin. The root skip points at the next
    // owner, including frozen skins when both share the domain.
    var k = params.flags.w >> 16u;
    while (k < arrayLength(&charts)) {
      let root = charts[k];
      var local = p;
      if (root.span.x != 0xffffffffu) {
        let prim = prims[params.flags.y + root.span.x];
        let inv = vec4<f32>(-prim.rotation.xyz, prim.rotation.w);
        local = prim.pivot.xyz + rotate(inv, p - prim.pivot.xyz - prim.translation.xyz);
      }
      let end = u32(root.lo.w);
      deposit_mesh(local, band, secondary, k, end);
      k = end;
    }
  }
  if (!changed) { return; }
  let bounded = domain_boundary(p, v, radius, select(0.0, 0.28, secondary),
      sim.domain_min_dx.xyz, sim.domain_max_inv_dx.xyz, sim.bounds_flags.x);
  p = bounded.pos;
  v = bounded.vel;
  witness(p,select(1u,2u,secondary));
  let speed = length(v);
  if (speed > sim.rheology.w) {
    if (!secondary) { atomicAdd(&counts[4], 1u); }
    v *= sim.rheology.w / speed;
  }
  if (secondary) {
    let w = spray[i];
    var out = set_position(w,(p-params.domain_min_dx.xyz)/dx,params.grid_dims.xyz);
    out.vxy = pack2x16float(v.xy);
    out.vz_time = select(0u,(w.vz_time&0xffff0000u)|(pack2x16float(vec2<f32>(v.z,0.0))&65535u),bounded.live);
    spray[i] = out;
  } else {
    particles[i].pos_mass = vec4<f32>(p,particles[i].pos_mass.w);
    particles[i].vel_vol = vec4<f32>(v,particles[i].vel_vol.w);
    if (!bounded.live) { particles[i].c2_flags.w = 0.0; }
    atomicMax(&counts[6],u32(length(v)*4096.0));
  }
}
