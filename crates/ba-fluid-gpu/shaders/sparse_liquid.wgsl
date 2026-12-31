// sparse_liquid.wgsl
// GPU-resident sparse 8^3 active-brick FLIP/APIC liquid solver.
//
// Every buffer is indexed only through the active brick pool. Brick metadata is
// an open-addressing hash page table and a cached 6-neighbour slot table, so no
// dense nx*ny*nz allocation and no packed coordinate bit cap exists.
//
// Standalone WGSL 1.0 (Vulkan / Metal / DX12): no extensions, no 64-bit
// integers, no float atomics.

struct SparseParams {
  grid_dims: vec4<u32>,         // nx, ny, nz, active_bricks
  brick_dims: vec4<u32>,        // nbx, nby, nbz, hash_capacity
  counts: vec4<u32>,            // particle_count, prim_count, parity, boundary_mask
  domain_min_dx: vec4<f32>,     // min_x, min_y, min_z, dx
  domain_max_inv_dx: vec4<f32>, // max_x, max_y, max_z, inv_dx
  gravity_dt: vec4<f32>,        // gx, gy, gz, dt
  liquid: vec4<f32>,            // rest_density, flip_ratio, max_speed, sor_omega
  solver: vec4<f32>,            // wall_friction, pad, pad, pad
};

struct GpuParticle {
  pos_mass: vec4<f32>,
  vel_vol: vec4<f32>,
  c0_wet: vec4<f32>,
  c1_age: vec4<f32>,
  c2_flags: vec4<f32>,
};

struct GpuColliderPrim {
  kind_flags: vec4<u32>,
  p0: vec4<f32>,
  p1: vec4<f32>,
  vel_lin: vec4<f32>,
  vel_ang_adh: vec4<f32>,
  rotation: vec4<f32>,
  pivot: vec4<f32>,
  translation: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SparseParams;
@group(0) @binding(1) var<storage, read> hash_table: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> brick_origins: array<vec4<i32>>;
@group(0) @binding(3) var<storage, read> brick_nbr: array<vec4<u32>>;

@group(1) @binding(0) var<storage, read_write> vel: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> vel_prev: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> vel_tmp: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> accum: array<atomic<i32>>;

@group(2) @binding(0) var<storage, read_write> pressure: array<vec4<f32>>;
@group(2) @binding(1) var<storage, read_write> solid: array<vec4<f32>>;
@group(2) @binding(2) var<storage, read_write> particles: array<GpuParticle>;
@group(2) @binding(3) var<storage, read> prims: array<GpuColliderPrim>;

@group(3) @binding(0) var<storage, read_write> residual_buf: array<atomic<u32>>;

const WORKGROUP_SIZE: u32 = 64u;
const CELLS_PER_BRICK: u32 = 512u;
const SDF_FAR: f32 = 1e6;
const FIXED_SCALE: f32 = 4096.0;
const FIXED_LIMIT: i32 = 1000000000;
const RADIUS_EPS: f32 = 1e-6;
const LEN_EPS: f32 = 1e-20;

fn linear_id(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
  return gid.x + gid.y * (nwg.x * WORKGROUP_SIZE);
}

fn closed_face(mask: u32, face: u32) -> bool {
  return ((mask >> face) & 1u) != 0u;
}

fn vec3_comp(v: vec3<f32>, c: u32) -> f32 {
  if (c == 0u) { return v.x; }
  if (c == 1u) { return v.y; }
  return v.z;
}

fn vec3_coord(g: vec3<i32>, c: u32) -> i32 {
  if (c == 0u) { return g.x; }
  if (c == 1u) { return g.y; }
  return g.z;
}

fn hash_brick(bx: i32, by: i32, bz: i32) -> u32 {
  return (bitcast<u32>(bx) * 73856093u) ^ (bitcast<u32>(by) * 19349663u) ^ (bitcast<u32>(bz) * 83492791u);
}

fn lookup_brick(bx: i32, by: i32, bz: i32) -> i32 {
  let cap = params.brick_dims.w;
  if (cap == 0u) { return -1; }
  let mask = cap - 1u;
  var idx = hash_brick(bx, by, bz) & mask;
  for (var probe = 0u; probe < cap; probe = probe + 1u) {
    let e = hash_table[idx];
    if (e.w < 0) { return -1; }
    if (e.x == bx && e.y == by && e.z == bz) { return e.w; }
    idx = (idx + 1u) & mask;
  }
  return -1;
}

// Returns (slot, local_index) or slot < 0 when the cell is outside the domain or absent.
fn lookup_cell(ix: i32, iy: i32, iz: i32) -> vec2<i32> {
  if (ix < 0 || iy < 0 || iz < 0) { return vec2<i32>(-1, 0); }
  if (ix >= i32(params.grid_dims.x) || iy >= i32(params.grid_dims.y) || iz >= i32(params.grid_dims.z)) {
    return vec2<i32>(-1, 0);
  }
  let bx = ix / 8;
  let by = iy / 8;
  let bz = iz / 8;
  let slot = lookup_brick(bx, by, bz);
  if (slot < 0) { return vec2<i32>(-1, 0); }
  let lx = ix - bx * 8;
  let ly = iy - by * 8;
  let lz = iz - bz * 8;
  return vec2<i32>(slot, lx + 8 * ly + 64 * lz);
}

fn cell_global_index(r: vec2<i32>) -> u32 {
  return u32(r.x) * CELLS_PER_BRICK + u32(r.y);
}

fn neighbor_ref(slot: i32, lx: i32, ly: i32, lz: i32, dir: u32) -> vec2<i32> {
  var s = slot;
  var x = lx;
  var y = ly;
  var z = lz;
  let base = u32(slot) * 2u;
  if (dir == 0u) {
    if (x > 0) { x = x - 1; } else { s = bitcast<i32>(brick_nbr[base].x); x = 7; }
  } else if (dir == 1u) {
    if (x < 7) { x = x + 1; } else { s = bitcast<i32>(brick_nbr[base].y); x = 0; }
  } else if (dir == 2u) {
    if (y > 0) { y = y - 1; } else { s = bitcast<i32>(brick_nbr[base].z); y = 7; }
  } else if (dir == 3u) {
    if (y < 7) { y = y + 1; } else { s = bitcast<i32>(brick_nbr[base].w); y = 0; }
  } else if (dir == 4u) {
    if (z > 0) { z = z - 1; } else { s = bitcast<i32>(brick_nbr[base + 1u].x); z = 7; }
  } else {
    if (z < 7) { z = z + 1; } else { s = bitcast<i32>(brick_nbr[base + 1u].y); z = 0; }
  }
  if (s < 0) { return vec2<i32>(-1, 0); }
  return vec2<i32>(s, x + 8 * y + 64 * z);
}

fn inside_domain_g(g: vec3<i32>) -> bool {
  return g.x >= 0 && g.y >= 0 && g.z >= 0 &&
         g.x < i32(params.grid_dims.x) && g.y < i32(params.grid_dims.y) && g.z < i32(params.grid_dims.z);
}

fn fixed_i32(v: f32) -> i32 {
  if (!(v == v)) { return 0; }
  let s = round(v * FIXED_SCALE);
  if (s > 1000000000.0) { return FIXED_LIMIT; }
  if (s < -1000000000.0) { return -FIXED_LIMIT; }
  return i32(s);
}

fn atomic_add_clamped(idx: u32, val: i32) {
  var v = val;
  if (v > FIXED_LIMIT) { v = FIXED_LIMIT; }
  if (v < -FIXED_LIMIT) { v = -FIXED_LIMIT; }
  var cur = atomicLoad(&accum[idx]);
  loop {
    var next = cur;
    if (v > 0) {
      if (cur > FIXED_LIMIT - v) { next = FIXED_LIMIT; } else { next = cur + v; }
    } else if (v < 0) {
      if (cur < -FIXED_LIMIT - v) { next = -FIXED_LIMIT; } else { next = cur + v; }
    }
    if (next == cur) { return; }
    let old = atomicCompareExchangeWeak(&accum[idx], cur, next);
    if (old.exchanged) { return; }
    cur = old.old_value;
  }
}

fn solid_comp(idx: u32, comp: u32) -> f32 {
  let s = solid[idx];
  if (comp == 0u) { return s.y; }
  if (comp == 1u) { return s.z; }
  return s.w;
}

// ---------------------------------------------------------------------------
// 1. Clear
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn sparse_clear(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let base = idx * 8u;
  for (var k = 0u; k < 8u; k = k + 1u) {
    atomicStore(&accum[base + k], 0);
  }
  vel[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  vel_prev[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  pressure[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn sparse_reset_solid(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  solid[idx] = vec4<f32>(SDF_FAR, 0.0, 0.0, 0.0);
}

// ---------------------------------------------------------------------------
// 2. Analytic collider SDF evaluation
// ---------------------------------------------------------------------------

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let len2 = dot(v, v);
  if (len2 < LEN_EPS) { return fallback; }
  return v * inverseSqrt(len2);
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
  } else if (q.x >= q.y && q.x >= q.z) {
    n = vec3<f32>(select(-1.0, 1.0, rel.x >= 0.0), 0.0, 0.0);
  } else if (q.y >= q.z) {
    n = vec3<f32>(0.0, select(-1.0, 1.0, rel.y >= 0.0), 0.0);
  } else {
    n = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0));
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
  if (kind == 0u) { return sdf_plane(p, prim); }
  if (kind == 1u) { return sdf_box(p, prim); }
  if (kind == 2u) { return sdf_sphere(p, prim); }
  if (kind == 3u) { return sdf_capsule(p, prim); }
  if (kind == 4u) { return sdf_cylinder(p, prim); }
  return vec4<f32>(0.0, 1.0, 0.0, SDF_FAR);
}

fn rotate_q(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

fn rigid_eval(prim: GpuColliderPrim, p: vec3<f32>) -> vec4<f32> {
  if (prim.kind_flags.z == 0u) {
    return evaluate_prim(prim.kind_flags.x, prim, p);
  }
  let q = prim.rotation;
  let origin = prim.pivot.xyz + prim.translation.xyz;
  let local = prim.pivot.xyz + rotate_q(vec4<f32>(-q.xyz, q.w), p - origin);
  let sd = evaluate_prim(prim.kind_flags.x, prim, local);
  return vec4<f32>(rotate_q(q, sd.xyz), sd.w);
}

fn primitive_surface_velocity(prim: GpuColliderPrim, p: vec3<f32>) -> vec3<f32> {
  let origin = prim.pivot.xyz + prim.translation.xyz;
  return prim.vel_lin.xyz + cross(prim.vel_ang_adh.xyz, p - origin);
}

@compute @workgroup_size(64)
fn sparse_eval_solids(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  let origin = brick_origins[slot_u].xyz;
  let g = origin * 8 + vec3<i32>(lx, ly, lz);
  let p = params.domain_min_dx.xyz + (vec3<f32>(f32(g.x), f32(g.y), f32(g.z)) + vec3<f32>(0.5)) * params.domain_min_dx.w;
  var best = solid[idx];
  let count = min(params.counts.y, arrayLength(&prims));
  for (var k = 0u; k < count; k = k + 1u) {
    let sd = rigid_eval(prims[k], p);
    if (sd.w < best.x) {
      best = vec4<f32>(sd.w, primitive_surface_velocity(prims[k], p));
    }
  }
  solid[idx] = best;
}

// ---------------------------------------------------------------------------
// 3. P2G
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn sparse_p2g(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  if (idx >= params.counts.x) { return; }
  let p = particles[idx];
  let flags = bitcast<u32>(p.c2_flags.w);
  if ((flags & 1u) == 0u) { return; }
  let pos = p.pos_mass.xyz;
  if (!(pos.x == pos.x) || !(pos.y == pos.y) || !(pos.z == pos.z)) { return; }
  var raw_mass = p.pos_mass.w;
  let dx_m = params.domain_min_dx.w;
  let ref_mass = max(params.liquid.x * dx_m * dx_m * dx_m, 1e-20);
  var mass = 1.0;
  if (raw_mass > 0.0 && raw_mass == raw_mass && raw_mass <= 1e12) {
    mass = clamp(raw_mass / ref_mass, 0.002, 64.0);
  }
  let pvel = p.vel_vol.xyz;
  let c0 = p.c0_wet.xyz;
  let c1 = p.c1_age.xyz;
  let c2 = p.c2_flags.xyz;
  let min = params.domain_min_dx.xyz;
  let dx = params.domain_min_dx.w;
  let inv_dx = params.domain_max_inv_dx.w;
  let q = (pos - min) * inv_dx;

  let gcx = q.x - 0.5;
  let cx0 = i32(floor(gcx));
  let fx = gcx - f32(cx0);
  let gcy = q.y - 0.5;
  let cy0 = i32(floor(gcy));
  let fy = gcy - f32(cy0);
  let gcz = q.z - 0.5;
  let cz0 = i32(floor(gcz));
  let fz = gcz - f32(cz0);

  let nx0 = i32(floor(q.x));
  let nxf = q.x - f32(nx0);
  let ny0 = i32(floor(q.y));
  let nyf = q.y - f32(ny0);
  let nz0 = i32(floor(q.z));
  let nzf = q.z - f32(nz0);

  for (var oi = 0u; oi < 2u; oi = oi + 1u) {
    let wcx = select(1.0 - fx, fx, oi == 1u);
    let wnx = select(1.0 - nxf, nxf, oi == 1u);
    let ic = cx0 + i32(oi);
    let inode = nx0 + i32(oi);
    for (var oj = 0u; oj < 2u; oj = oj + 1u) {
      let wcy = select(1.0 - fy, fy, oj == 1u);
      let wny = select(1.0 - nyf, nyf, oj == 1u);
      let jc = cy0 + i32(oj);
      let jnode = ny0 + i32(oj);
      for (var ok = 0u; ok < 2u; ok = ok + 1u) {
        let wcz = select(1.0 - fz, fz, ok == 1u);
        let wnz = select(1.0 - nzf, nzf, ok == 1u);
        let kc = cz0 + i32(ok);
        let knode = nz0 + i32(ok);

        let wc = wcx * wcy * wcz;
        if (wc > 1e-5) {
          let rc = lookup_cell(ic, jc, kc);
          if (rc.x >= 0) {
            let bi = cell_global_index(rc) * 8u;
            atomic_add_clamped(bi + 6u, fixed_i32(mass * wc));
            atomic_add_clamped(bi + 7u, 1);
          }
        }

        let wu = wnx * wcy * wcz;
        if (wu > 1e-6) {
          let ru = lookup_cell(inode, jc, kc);
          if (ru.x >= 0) {
            let fpos = min + vec3<f32>(f32(inode), f32(jc) + 0.5, f32(kc) + 0.5) * dx;
            let vu = pvel.x + dot(c0, fpos - pos);
            let bi = cell_global_index(ru) * 8u;
            atomic_add_clamped(bi, fixed_i32(mass * wu));
            atomic_add_clamped(bi + 1u, fixed_i32(mass * wu * vu));
          }
        }

        let wv = wcx * wny * wcz;
        if (wv > 1e-6) {
          let rv = lookup_cell(ic, jnode, kc);
          if (rv.x >= 0) {
            let fpos = min + vec3<f32>(f32(ic) + 0.5, f32(jnode), f32(kc) + 0.5) * dx;
            let vv = pvel.y + dot(c1, fpos - pos);
            let bi = cell_global_index(rv) * 8u;
            atomic_add_clamped(bi + 2u, fixed_i32(mass * wv));
            atomic_add_clamped(bi + 3u, fixed_i32(mass * wv * vv));
          }
        }

        let ww = wcx * wcy * wnz;
        if (ww > 1e-6) {
          let rw = lookup_cell(ic, jc, knode);
          if (rw.x >= 0) {
            let fpos = min + vec3<f32>(f32(ic) + 0.5, f32(jc) + 0.5, f32(knode)) * dx;
            let vw = pvel.z + dot(c2, fpos - pos);
            let bi = cell_global_index(rw) * 8u;
            atomic_add_clamped(bi + 4u, fixed_i32(mass * ww));
            atomic_add_clamped(bi + 5u, fixed_i32(mass * ww * vw));
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Normalize accumulators, forces, walls and solids
// ---------------------------------------------------------------------------

fn enforce_low_face(slot: i32, lx: i32, ly: i32, lz: i32, g: vec3<i32>, axis: u32, val: f32) -> vec2<f32> {
  let idx = u32(slot) * CELLS_PER_BRICK + u32(lx + 8 * ly + 64 * lz);
  if (vec3_coord(g, axis) == 0 && closed_face(params.counts.w, axis * 2u)) {
    return vec2<f32>(0.0, 1.0);
  }
  let cur_solid = solid[idx].x <= 0.0;
  let dir = axis * 2u;
  let nb = neighbor_ref(slot, lx, ly, lz, dir);
  var nb_solid = false;
  var nb_vel = 0.0;
  if (nb.x >= 0) {
    let nidx = cell_global_index(nb);
    nb_solid = solid[nidx].x <= 0.0;
    nb_vel = solid_comp(nidx, axis);
  }
  // Free-slip: only lock faces that actually straddle a solid/non-solid interface.
  // Faces strictly between two solid cells stay invalid (0.0) so extrapolation
  // copies tangential fluid velocity into the solid ghost layer instead of gluing it.
  if (cur_solid && nb_solid) {
    return vec2<f32>(0.0, -1.0);
  }
  if (cur_solid) {
    return vec2<f32>(solid_comp(idx, axis), 1.0);
  }
  if (nb_solid) {
    return vec2<f32>(nb_vel, 1.0);
  }
  return vec2<f32>(val, 0.0);
}

@compute @workgroup_size(64)
fn sparse_normalize_forces(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  let origin = brick_origins[slot_u].xyz;
  let g = origin * 8 + vec3<i32>(lx, ly, lz);
  if (!inside_domain_g(g)) {
    vel[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    vel_prev[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    pressure[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  let base = idx * 8u;
  let u_w = atomicLoad(&accum[base]);
  let wu = atomicLoad(&accum[base + 1u]);
  let v_w = atomicLoad(&accum[base + 2u]);
  let wv = atomicLoad(&accum[base + 3u]);
  let w_w = atomicLoad(&accum[base + 4u]);
  let ww = atomicLoad(&accum[base + 5u]);
  let count = atomicLoad(&accum[base + 7u]);

  var u = 0.0;
  var v = 0.0;
  var w = 0.0;
  var bits = 0u;
  if (u_w > 0) { u = f32(wu) / f32(u_w); bits = bits | 1u; }
  if (v_w > 0) { v = f32(wv) / f32(v_w); bits = bits | 2u; }
  if (w_w > 0) { w = f32(ww) / f32(w_w); bits = bits | 4u; }

  vel_prev[idx] = vec4<f32>(u, v, w, bitcast<f32>(bits));

  let gdt = params.gravity_dt.xyz * params.gravity_dt.w;
  if ((bits & 1u) != 0u) { u = u + gdt.x; }
  if ((bits & 2u) != 0u) { v = v + gdt.y; }
  if ((bits & 4u) != 0u) { w = w + gdt.z; }

  let sdf = solid[idx].x;
  var cell_type = 0.0;
  if (sdf <= 0.0) { cell_type = 2.0; }
  else if (count > 0) { cell_type = 1.0; }

  let slot = i32(slot_u);
  let ru = enforce_low_face(slot, lx, ly, lz, g, 0u, u);
  if (ru.y > 0.5) { u = ru.x; bits = bits | 1u; }
  else if (ru.y < -0.5) { u = 0.0; bits = bits & ~1u; }
  let rv = enforce_low_face(slot, lx, ly, lz, g, 1u, v);
  if (rv.y > 0.5) { v = rv.x; bits = bits | 2u; }
  else if (rv.y < -0.5) { v = 0.0; bits = bits & ~2u; }
  let rw = enforce_low_face(slot, lx, ly, lz, g, 2u, w);
  if (rw.y > 0.5) { w = rw.x; bits = bits | 4u; }
  else if (rw.y < -0.5) { w = 0.0; bits = bits & ~4u; }

  vel[idx] = vec4<f32>(u, v, w, bitcast<f32>(bits));
  pressure[idx] = vec4<f32>(0.0, 0.0, 0.0, cell_type);
}

// ---------------------------------------------------------------------------
// 5. Pressure RHS and diagonal
// ---------------------------------------------------------------------------

fn dir_offset(d: u32) -> vec3<i32> {
  if (d == 0u) { return vec3<i32>(-1, 0, 0); }
  if (d == 1u) { return vec3<i32>(1, 0, 0); }
  if (d == 2u) { return vec3<i32>(0, -1, 0); }
  if (d == 3u) { return vec3<i32>(0, 1, 0); }
  if (d == 4u) { return vec3<i32>(0, 0, -1); }
  return vec3<i32>(0, 0, 1); 
}

@compute @workgroup_size(64)
fn sparse_build_rhs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  let origin = brick_origins[slot_u].xyz;
  let g = origin * 8 + vec3<i32>(lx, ly, lz);
  if (!inside_domain_g(g)) {
    pressure[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }
  let cell_kind = pressure[idx].w;
  if (cell_kind != 1.0) {
    pressure[idx] = vec4<f32>(0.0, 0.0, 0.0, cell_kind);
    return;
  }
  let slot = i32(slot_u);
  let mask = params.counts.w;
  var diag = 0.0;
  for (var d = 0u; d < 6u; d = d + 1u) {
    let nc = g + dir_offset(d);
    if (!inside_domain_g(nc)) {
      if (!closed_face(mask, d)) { diag = diag + 1.0; }
    } else {
      let nb = neighbor_ref(slot, lx, ly, lz, d);
      if (nb.x < 0) {
        diag = diag + 1.0;
      } else {
        let t = pressure[cell_global_index(nb)].w;
        if (t == 1.0 || t == 0.0) { diag = diag + 1.0; }
      }
    }
  }

  let vcell = vel[idx];
  var div = 0.0;
  let hi_x = g.x + 1;
  var u_hi = 0.0;
  if (hi_x < i32(params.grid_dims.x)) {
    let nb = neighbor_ref(slot, lx, ly, lz, 1u);
    if (nb.x >= 0) { u_hi = vel[cell_global_index(nb)].x; }
  } else if (!closed_face(mask, 1u)) {
    u_hi = vcell.x;
  }
  div = div + (u_hi - vcell.x);

  var v_hi = 0.0;
  if (g.y + 1 < i32(params.grid_dims.y)) {
    let nb = neighbor_ref(slot, lx, ly, lz, 3u);
    if (nb.x >= 0) { v_hi = vel[cell_global_index(nb)].y; }
  } else if (!closed_face(mask, 3u)) {
    v_hi = vcell.y;
  }
  div = div + (v_hi - vcell.y);

  var w_hi = 0.0;
  if (g.z + 1 < i32(params.grid_dims.z)) {
    let nb = neighbor_ref(slot, lx, ly, lz, 5u);
    if (nb.x >= 0) { w_hi = vel[cell_global_index(nb)].z; }
  } else if (!closed_face(mask, 5u)) {
    w_hi = vcell.z;
  }
  div = div + (w_hi - vcell.z);

  pressure[idx] = vec4<f32>(0.0, -div, diag, 1.0);
}

// ---------------------------------------------------------------------------
// 6. Red-Black SOR pressure relaxation
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn sparse_rbgs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  let origin = brick_origins[slot_u].xyz;
  let g = origin * 8 + vec3<i32>(lx, ly, lz);
  if (!inside_domain_g(g)) { return; }
  let cell = pressure[idx];
  if (cell.w != 1.0) { return; }
  let parity = params.counts.z & 1u;
  let sum_coord = g.x + g.y + g.z;
  if ((u32(sum_coord) & 1u) != parity) { return; }
  let diag = cell.z;
  if (diag <= 0.0) {
    pressure[idx] = vec4<f32>(0.0, cell.y, cell.z, cell.w);
    return;
  }
  let slot = i32(slot_u);
  var sum = 0.0;
  for (var d = 0u; d < 6u; d = d + 1u) {
    let nc = g + dir_offset(d);
    if (!inside_domain_g(nc)) { continue; }
    let nb = neighbor_ref(slot, lx, ly, lz, d);
    if (nb.x < 0) { continue; }
    let nidx = cell_global_index(nb);
    if (pressure[nidx].w == 1.0) {
      sum = sum + pressure[nidx].x;
    }
  }
  let omega = clamp(params.liquid.w, 1.0, 1.95);
  let newp = (1.0 - omega) * cell.x + omega * (cell.y + sum) / diag;
  pressure[idx] = vec4<f32>(newp, cell.y, cell.z, cell.w);
}

@compute @workgroup_size(64)
fn sparse_residual(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  let origin = brick_origins[slot_u].xyz;
  let g = origin * 8 + vec3<i32>(lx, ly, lz);
  if (!inside_domain_g(g)) { return; }
  let cell = pressure[idx];
  if (cell.w != 1.0) { return; }
  let slot = i32(slot_u);
  var sum = 0.0;
  for (var d = 0u; d < 6u; d = d + 1u) {
    let nc = g + dir_offset(d);
    if (!inside_domain_g(nc)) { continue; }
    let nb = neighbor_ref(slot, lx, ly, lz, d);
    if (nb.x < 0) { continue; }
    let nidx = cell_global_index(nb);
    if (pressure[nidx].w == 1.0) {
      sum = sum + pressure[nidx].x;
    }
  }
  var r = abs(cell.z * cell.x - sum - cell.y);
  if (!(r >= 0.0)) { r = 1e30; }
  atomicMax(&residual_buf[0], bitcast<u32>(r));
}

// ---------------------------------------------------------------------------
// 7. Projection
// ---------------------------------------------------------------------------

fn project_component(slot: i32, lx: i32, ly: i32, lz: i32, g: vec3<i32>, axis: u32, val: f32) -> vec2<f32> {
  let idx = u32(slot) * CELLS_PER_BRICK + u32(lx + 8 * ly + 64 * lz);
  let type_r = pressure[idx].w;
  if (vec3_coord(g, axis) == 0) {
    if (closed_face(params.counts.w, axis * 2u)) {
      if (type_r == 2.0) { return vec2<f32>(solid_comp(idx, axis), 1.0); }
      return vec2<f32>(0.0, 1.0);
    }
    if (type_r == 1.0) { return vec2<f32>(val - pressure[idx].x, 1.0); }
    if (type_r == 2.0) { return vec2<f32>(solid_comp(idx, axis), 1.0); }
    return vec2<f32>(val, 0.0);
  }
  let dir = axis * 2u;
  let nb = neighbor_ref(slot, lx, ly, lz, dir);
  var type_l = 0.0;
  var p_l = 0.0;
  var solid_l = vec3<f32>(0.0, 0.0, 0.0);
  if (nb.x >= 0) {
    let nidx = cell_global_index(nb);
    type_l = pressure[nidx].w;
    p_l = pressure[nidx].x;
    solid_l = solid[nidx].yzw;
  }
  let p_r = pressure[idx].x;
  let solid_r = solid[idx].yzw;
  if (type_l == 1.0 && type_r == 1.0) {
    return vec2<f32>(val - (p_r - p_l), 1.0);
  }
  if (type_r == 1.0) {
    if (type_l == 0.0) { return vec2<f32>(val - p_r, 1.0); }
    return vec2<f32>(vec3_comp(solid_l, axis), 1.0);
  }
  if (type_l == 1.0) {
    if (type_r == 0.0) { return vec2<f32>(val + p_l, 1.0); }
    return vec2<f32>(vec3_comp(solid_r, axis), 1.0);
  }
  if (type_r == 2.0) { return vec2<f32>(vec3_comp(solid_r, axis), 1.0); }
  if (type_l == 2.0) { return vec2<f32>(vec3_comp(solid_l, axis), 1.0); }
  return vec2<f32>(val, 0.0);
}

@compute @workgroup_size(64)
fn sparse_project(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  let origin = brick_origins[slot_u].xyz;
  let g = origin * 8 + vec3<i32>(lx, ly, lz);
  if (!inside_domain_g(g)) { return; }
  let slot = i32(slot_u);
  var v = vel[idx];
  var bits = bitcast<u32>(v.w);
  let rx = project_component(slot, lx, ly, lz, g, 0u, v.x);
  if (rx.y > 0.5) { v.x = rx.x; bits = bits | 1u; }
  let ry = project_component(slot, lx, ly, lz, g, 1u, v.y);
  if (ry.y > 0.5) { v.y = ry.x; bits = bits | 2u; }
  let rz = project_component(slot, lx, ly, lz, g, 2u, v.z);
  if (rz.y > 0.5) { v.z = rz.x; bits = bits | 4u; }
  v.w = bitcast<f32>(bits);
  vel[idx] = v;
}

// ---------------------------------------------------------------------------
// 8. Extrapolation
// ---------------------------------------------------------------------------

fn extrapolate_cell(idx: u32, slot: i32, lx: i32, ly: i32, lz: i32, from_tmp: bool) -> vec4<f32> {
  var src = vel[idx];
  if (from_tmp) { src = vel_tmp[idx]; }
  var bits = bitcast<u32>(src.w);
  var out = src;
  if ((bits & 7u) != 7u) {
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var cnt = vec3<f32>(0.0, 0.0, 0.0);
    for (var d = 0u; d < 6u; d = d + 1u) {
      let nb = neighbor_ref(slot, lx, ly, lz, d);
      if (nb.x < 0) { continue; }
      let nidx = cell_global_index(nb);
      var nv = vel[nidx];
      if (from_tmp) { nv = vel_tmp[nidx]; }
      let nbits = bitcast<u32>(nv.w);
      if ((bits & 1u) == 0u && (nbits & 1u) != 0u) { sum.x = sum.x + nv.x; cnt.x = cnt.x + 1.0; }
      if ((bits & 2u) == 0u && (nbits & 2u) != 0u) { sum.y = sum.y + nv.y; cnt.y = cnt.y + 1.0; }
      if ((bits & 4u) == 0u && (nbits & 4u) != 0u) { sum.z = sum.z + nv.z; cnt.z = cnt.z + 1.0; }
    }
    if ((bits & 1u) == 0u && cnt.x > 0.0) { out.x = sum.x / cnt.x; bits = bits | 1u; }
    if ((bits & 2u) == 0u && cnt.y > 0.0) { out.y = sum.y / cnt.y; bits = bits | 2u; }
    if ((bits & 4u) == 0u && cnt.z > 0.0) { out.z = sum.z / cnt.z; bits = bits | 4u; }
  }
  out.w = bitcast<f32>(bits);
  return out;
}

@compute @workgroup_size(64)
fn sparse_extrapolate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  vel_tmp[idx] = extrapolate_cell(idx, i32(slot_u), lx, ly, lz, false);
}

@compute @workgroup_size(64)
fn sparse_extrapolate_back(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  let total = params.grid_dims.w * CELLS_PER_BRICK;
  if (idx >= total) { return; }
  let slot_u = idx / CELLS_PER_BRICK;
  let local_u = idx % CELLS_PER_BRICK;
  let lx = i32(local_u % 8u);
  let ly = i32((local_u / 8u) % 8u);
  let lz = i32(local_u / 64u);
  vel[idx] = extrapolate_cell(idx, i32(slot_u), lx, ly, lz, true);
}

// ---------------------------------------------------------------------------
// 9. G2P
// ---------------------------------------------------------------------------

fn face_offset(comp: u32) -> vec3<f32> {
  if (comp == 0u) { return vec3<f32>(0.0, 0.5, 0.5); }
  if (comp == 1u) { return vec3<f32>(0.5, 0.0, 0.5); }
  return vec3<f32>(0.5, 0.5, 0.0);
}

struct ComponentSample {
  value: f32,
  weight: f32,
  prev: f32,
  prev_weight: f32,
  affine: vec3<f32>,
};

fn sample_component(p: vec3<f32>, pvel_comp: f32, comp: u32, want_affine: bool) -> ComponentSample {
  var out: ComponentSample;
  out.value = 0.0;
  out.weight = 0.0;
  out.prev = 0.0;
  out.prev_weight = 0.0;
  out.affine = vec3<f32>(0.0, 0.0, 0.0);

  let min = params.domain_min_dx.xyz;
  let dx = params.domain_min_dx.w;
  let inv_dx = params.domain_max_inv_dx.w;
  let q = (p - min) * inv_dx;

  let gx = q.x - 0.5;
  let cx0 = i32(floor(gx));
  let fx = gx - f32(cx0);
  let gy = q.y - 0.5;
  let cy0 = i32(floor(gy));
  let fy = gy - f32(cy0);
  let gz = q.z - 0.5;
  let cz0 = i32(floor(gz));
  let fz = gz - f32(cz0);

  let nx0 = i32(floor(q.x));
  let nxf = q.x - f32(nx0);
  let ny0 = i32(floor(q.y));
  let nyf = q.y - f32(ny0);
  let nz0 = i32(floor(q.z));
  let nzf = q.z - f32(nz0);

  for (var oi = 0u; oi < 2u; oi = oi + 1u) {
    let wcx = select(1.0 - fx, fx, oi == 1u);
    let wnx = select(1.0 - nxf, nxf, oi == 1u);
    for (var oj = 0u; oj < 2u; oj = oj + 1u) {
      let wcy = select(1.0 - fy, fy, oj == 1u);
      let wny = select(1.0 - nyf, nyf, oj == 1u);
      for (var ok = 0u; ok < 2u; ok = ok + 1u) {
        let wcz = select(1.0 - fz, fz, ok == 1u);
        let wnz = select(1.0 - nzf, nzf, ok == 1u);
        var ix: i32 = 0;
        var iy: i32 = 0;
        var iz: i32 = 0;
        var w: f32 = 0.0;
        if (comp == 0u) {
          ix = nx0 + i32(oi);
          iy = cy0 + i32(oj);
          iz = cz0 + i32(ok);
          w = wnx * wcy * wcz;
        } else if (comp == 1u) {
          ix = cx0 + i32(oi);
          iy = ny0 + i32(oj);
          iz = cz0 + i32(ok);
          w = wcx * wny * wcz;
        } else {
          ix = cx0 + i32(oi);
          iy = cy0 + i32(oj);
          iz = nz0 + i32(ok);
          w = wcx * wcy * wnz;
        }
        if (w <= 1e-7) { continue; }
        let r = lookup_cell(ix, iy, iz);
        if (r.x < 0) { continue; }
        let gidx = cell_global_index(r);
        let vn = vel[gidx];
        let bnew = (bitcast<u32>(vn.w) >> comp) & 1u;
        if (bnew != 0u) {
          let val = vec3_comp(vn.xyz, comp);
          out.value = out.value + w * val;
          out.weight = out.weight + w;
          if (want_affine) {
            let fpos = min + (vec3<f32>(f32(ix), f32(iy), f32(iz)) + face_offset(comp)) * dx;
            out.affine = out.affine + (w * val) * (fpos - p);
          }
        }
        let vp = vel_prev[gidx];
        let bprev = (bitcast<u32>(vp.w) >> comp) & 1u;
        if (bprev != 0u) {
          out.prev = out.prev + w * vec3_comp(vp.xyz, comp);
          out.prev_weight = out.prev_weight + w;
        }
      }
    }
  }

  var new_v = pvel_comp;
  if (out.weight > 1e-8) {
    new_v = out.value / out.weight;
    if (out.prev_weight > 1e-8) {
      let prev_v = out.prev / out.prev_weight;
      new_v = new_v + params.liquid.y * (pvel_comp - prev_v);
    }
  }
  out.value = new_v;
  return out;
}

struct VelocityField {
  v: vec3<f32>,
  row0: vec3<f32>,
  row1: vec3<f32>,
  row2: vec3<f32>,
};

fn sample_velocity_at(p: vec3<f32>, pvel: vec3<f32>, want_affine: bool) -> VelocityField {
  let s0 = sample_component(p, pvel.x, 0u, want_affine);
  let s1 = sample_component(p, pvel.y, 1u, want_affine);
  let s2 = sample_component(p, pvel.z, 2u, want_affine);
  let inv_dx = params.domain_max_inv_dx.w;
  let scale = inv_dx * inv_dx;
  var out: VelocityField;
  out.v = vec3<f32>(s0.value, s1.value, s2.value);
  out.row0 = s0.affine * scale;
  out.row1 = s1.affine * scale;
  out.row2 = s2.affine * scale;
  return out;
}

fn sample_solid_internal(p: vec3<f32>) -> vec4<f32> {
  let q = (p - params.domain_min_dx.xyz) * params.domain_max_inv_dx.w - vec3<f32>(0.5, 0.5, 0.5);
  let i0 = i32(floor(q.x));
  let j0 = i32(floor(q.y));
  let k0 = i32(floor(q.z));
  let fx = q.x - f32(i0);
  let fy = q.y - f32(j0);
  let fz = q.z - f32(k0);
  var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  for (var oi = 0u; oi < 2u; oi = oi + 1u) {
    let wx = select(1.0 - fx, fx, oi == 1u);
    for (var oj = 0u; oj < 2u; oj = oj + 1u) {
      let wy = select(1.0 - fy, fy, oj == 1u);
      for (var ok = 0u; ok < 2u; ok = ok + 1u) {
        let wz = select(1.0 - fz, fz, ok == 1u);
        let w = wx * wy * wz;
        if (w <= 1e-7) { continue; }
        let r = lookup_cell(i0 + i32(oi), j0 + i32(oj), k0 + i32(ok));
        if (r.x >= 0) {
          acc = acc + w * solid[cell_global_index(r)];
        } else {
          acc = acc + w * vec4<f32>(SDF_FAR, 0.0, 0.0, 0.0);
        }
      }
    }
  }
  return acc;
}

fn sanitize_affine(v: f32) -> f32 {
  if (!(v == v)) { return 0.0; }
  return clamp(v, -1e6, 1e6);
}

@compute @workgroup_size(64)
fn sparse_g2p(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = linear_id(gid, nwg);
  if (idx >= params.counts.x) { return; }
  var p = particles[idx];
  let flags0 = bitcast<u32>(p.c2_flags.w);
  if ((flags0 & 1u) == 0u) { return; }
  let pos0 = p.pos_mass.xyz;
  let pvel = p.vel_vol.xyz;
  let dt = params.gravity_dt.w;
  let dx = params.domain_min_dx.w;

  let vf = sample_velocity_at(pos0, pvel, true);
  var v = vf.v;
  let mid = pos0 + 0.5 * dt * v;
  let vf2 = sample_velocity_at(mid, v, false);
  var pos = pos0 + dt * vf2.v;

  let eps = max(0.25 * dx, 1e-6);
  let s0 = sample_solid_internal(pos);
  if (s0.x < 0.0) {
    let sx = sample_solid_internal(pos + vec3<f32>(eps, 0.0, 0.0)).x
           - sample_solid_internal(pos - vec3<f32>(eps, 0.0, 0.0)).x;
    let sy = sample_solid_internal(pos + vec3<f32>(0.0, eps, 0.0)).x
           - sample_solid_internal(pos - vec3<f32>(0.0, eps, 0.0)).x;
    let sz = sample_solid_internal(pos + vec3<f32>(0.0, 0.0, eps)).x
           - sample_solid_internal(pos - vec3<f32>(0.0, 0.0, eps)).x;
    var n = vec3<f32>(sx, sy, sz);
    let nlen2 = dot(n, n);
    if (nlen2 > 1e-12) { n = n * inverseSqrt(nlen2); } else { n = vec3<f32>(0.0, 0.0, 1.0); }
    pos = pos + n * (-s0.x + 0.02 * dx);
    let vs = sample_solid_internal(pos).yzw;
    var rel = v - vs;
    let vn = dot(rel, n);
    if (vn < 0.0) { rel = rel - n * vn; }
    let vn2 = dot(rel, n);
    let tang = rel - n * vn2;
    let fric = clamp(params.solver.x, 0.0, 1.0);
    rel = rel - tang * clamp(fric * dt * 1.5, 0.0, 0.35);
    v = vs + rel;
  }

  let lo = params.domain_min_dx.xyz;
  let hi = params.domain_max_inv_dx.xyz;
  let mask = params.counts.w;
  var alive = true;

  if (closed_face(mask, 0u)) {
    let lim = lo.x + 0.5 * dx;
    if (pos.x < lim) { pos.x = lim; if (v.x < 0.0) { v.x = 0.0; } }
  } else if (pos.x < lo.x) {
    alive = false;
  }
  if (closed_face(mask, 1u)) {
    let lim = hi.x - 0.5 * dx;
    if (pos.x > lim) { pos.x = lim; if (v.x > 0.0) { v.x = 0.0; } }
  } else if (pos.x > hi.x) {
    alive = false;
  }
  if (closed_face(mask, 2u)) {
    let lim = lo.y + 0.5 * dx;
    if (pos.y < lim) { pos.y = lim; if (v.y < 0.0) { v.y = 0.0; } }
  } else if (pos.y < lo.y) {
    alive = false;
  }
  if (closed_face(mask, 3u)) {
    let lim = hi.y - 0.5 * dx;
    if (pos.y > lim) { pos.y = lim; if (v.y > 0.0) { v.y = 0.0; } }
  } else if (pos.y > hi.y) {
    alive = false;
  }
  if (closed_face(mask, 4u)) {
    let lim = lo.z + 0.5 * dx;
    if (pos.z < lim) { pos.z = lim; if (v.z < 0.0) { v.z = 0.0; } }
  } else if (pos.z < lo.z) {
    alive = false;
  }
  if (closed_face(mask, 5u)) {
    let lim = hi.z - 0.5 * dx;
    if (pos.z > lim) { pos.z = lim; if (v.z > 0.0) { v.z = 0.0; } }
  } else if (pos.z > hi.z) {
    alive = false;
  }

  let max_speed = params.liquid.z;
  if (max_speed > 0.0) {
    let sp = length(v);
    if (sp > max_speed) { v = v * (max_speed / sp); }
  }
  if (!(v.x == v.x) || !(v.y == v.y) || !(v.z == v.z)) { v = vec3<f32>(0.0, 0.0, 0.0); }
  if (!(pos.x == pos.x) || !(pos.y == pos.y) || !(pos.z == pos.z)) { pos = pos0; }

  var flags = flags0;
  if (!alive) { flags = flags & 0xFFFFFFFEu; }
  p.pos_mass = vec4<f32>(pos.x, pos.y, pos.z, p.pos_mass.w);
  p.vel_vol = vec4<f32>(v.x, v.y, v.z, p.vel_vol.w);
  p.c0_wet = vec4<f32>(sanitize_affine(vf.row0.x), sanitize_affine(vf.row0.y), sanitize_affine(vf.row0.z), p.c0_wet.w);
  p.c1_age = vec4<f32>(sanitize_affine(vf.row1.x), sanitize_affine(vf.row1.y), sanitize_affine(vf.row1.z), p.c1_age.w);
  p.c2_flags = vec4<f32>(sanitize_affine(vf.row2.x), sanitize_affine(vf.row2.y), sanitize_affine(vf.row2.z), bitcast<f32>(flags));
  particles[idx] = p;
}
