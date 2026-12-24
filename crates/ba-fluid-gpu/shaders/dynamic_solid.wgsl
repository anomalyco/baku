// dynamic_solid.wgsl
// GPU-to-GPU coupling bridge for an external porous/deforming medium (e.g. live
// snowpack from ba-snow-gpu) interacting with GpuLiquidSolver:
//   1. init_dynamic_solid: GPU-side clear (no large host staging allocation).
//   2. merge_dynamic_solid: merges ONLY impermeable (saturated / glazed) SDF
//      into the liquid solver's obstacle grid. Unsaturated snow stays open.
//   3. apply_porous_drag: Darcy + quadratic Forchheimer drag in porous snow
//      plus substep-integrated pre-pressure impact momentum accumulation.
//   4. absorb_liquid_particles: mass- and enthalpy-conserving per-substep
//      atomic-CAS porous infiltration of free-surface FLIP particles into
//      unsaturated snow pores (zero CPU round-trips per substep).
//
// All dynamic-solid buffers are indexed on the tight overlap box [0..ox*oy*oz).
// Only compiled and dispatched when dynamic solid coupling is active.

struct DynamicSolidParams {
  dims: vec4<u32>,          // nx, ny, nz, has_static
  overlap_min: vec4<u32>,   // lo_x, lo_y, lo_z, substeps
  overlap_size: vec4<u32>,  // ox, oy, oz, particle_count
  drag_dt: vec4<f32>,       // porosity_drag, dt, max_speed, src_temp_c
  domain_min_dx: vec4<f32>, // min_x, min_y, min_z, dx
  infil_cfg: vec4<f32>,     // mass_unit_kg, inv_mass_unit, rest_particle_mass_kg, sdf_far
};

struct GpuParticle {
  pos_mass: vec4<f32>,
  vel_vol: vec4<f32>,
  c0_wet: vec4<f32>,
  c1_age: vec4<f32>,
  c2_flags: vec4<f32>,
};

const TEMP_SHIFT: u32 = 23u;
const TEMP_MASK: u32 = 0x1ffu;

fn decode_particle_temp(flags: u32, src_temp_c: f32) -> f32 {
  let q = (flags >> TEMP_SHIFT) & TEMP_MASK;
  if (q == 0u) {
    return src_temp_c;
  }
  return -60.0 + (f32(q - 1u) / 510.0) * 180.0;
}

@group(0) @binding(0) var<uniform> params: DynamicSolidParams;
@group(0) @binding(1) var<storage, read> dyn_sdf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dyn_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> grid_obs_sdf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> grid_obs_vel: array<vec4<f32>>;

// Reuses binding 3 as the writable dyn_sdf target during GPU-only init/reset.
@compute @workgroup_size(64)
fn init_dynamic_solid(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let total = arrayLength(&grid_obs_sdf);
  if (flat >= total) {
    return;
  }
  grid_obs_sdf[flat] = vec4<f32>(0.0, 0.0, 1.0, params.infil_cfg.w);
}

@compute @workgroup_size(64)
fn merge_dynamic_solid(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let ox = params.overlap_size.x;
  let oy = params.overlap_size.y;
  let oz = params.overlap_size.z;
  let total = ox * oy * oz;
  if (flat >= total) {
    return;
  }
  let lx = flat % ox;
  let ly = (flat / ox) % oy;
  let lz = flat / (ox * oy);

  let x = params.overlap_min.x + lx;
  let y = params.overlap_min.y + ly;
  let z = params.overlap_min.z + lz;
  let nx = params.dims.x;
  let ny = params.dims.y;
  let nz = params.dims.z;
  if (x >= nx || y >= ny || z >= nz) {
    return;
  }
  let idx = x + y * nx + z * nx * ny;
  let d_sdf = dyn_sdf[flat];
  let d_vel = dyn_vel[flat];

  if (params.dims.w == 0u) {
    grid_obs_sdf[idx] = d_sdf;
    grid_obs_vel[idx] = d_vel;
  } else {
    let cur = grid_obs_sdf[idx];
    if (d_sdf.w < cur.w) {
      grid_obs_sdf[idx] = d_sdf;
      grid_obs_vel[idx] = d_vel;
    }
  }
}

@group(0) @binding(5) var<storage, read> dyn_porosity: array<f32>;
@group(0) @binding(6) var<storage, read_write> grid_vel: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> grid_vel_rhs: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> grid_vel_prev: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> impact_accum: array<vec4<f32>>;

fn ov_porosity(lx: i32, ly: i32, lz: i32, ox: u32, oy: u32, oz: u32) -> f32 {
  if (lx < 0 || ly < 0 || lz < 0 || lx >= i32(ox) || ly >= i32(oy) || lz >= i32(oz)) {
    return 0.0;
  }
  return dyn_porosity[u32(lx) + u32(ly) * ox + u32(lz) * ox * oy];
}

fn ov_vel(lx: i32, ly: i32, lz: i32, ox: u32, oy: u32, oz: u32) -> vec3<f32> {
  if (lx < 0 || ly < 0 || lz < 0 || lx >= i32(ox) || ly >= i32(oy) || lz >= i32(oz)) {
    return vec3<f32>(0.0);
  }
  return dyn_vel[u32(lx) + u32(ly) * ox + u32(lz) * ox * oy].xyz;
}

@compute @workgroup_size(64)
fn apply_porous_drag(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let ox = params.overlap_size.x;
  let oy = params.overlap_size.y;
  let oz = params.overlap_size.z;
  let total = ox * oy * oz;
  if (flat >= total) {
    return;
  }

  let lx = flat % ox;
  let ly = (flat / ox) % oy;
  let lz = flat / (ox * oy);
  let x = params.overlap_min.x + lx;
  let y = params.overlap_min.y + ly;
  let z = params.overlap_min.z + lz;
  let nx = params.dims.x;
  let ny = params.dims.y;
  let nz = params.dims.z;
  if (x >= nx || y >= ny || z >= nz) {
    return;
  }

  let fx = nx + 1u;
  let fy = ny + 1u;
  let fidx = x + y * fx + z * fx * fy;
  let vbits = bitcast<u32>(grid_vel_prev[fidx].w);
  let m_cell = grid_vel[fidx].w;

  // Accumulate substep-integrated pre-pressure liquid momentum & occupancy
  // into impact_accum[flat] so snow receives the full frame impulse even when
  // a fast jet decelerates or is absorbed into pores mid-frame.
  if (m_cell > 0.004) {
    let i100 = (x + 1u) + y * fx + z * fx * fy;
    let i010 = x + (y + 1u) * fx + z * fx * fy;
    let i001 = x + y * fx + (z + 1u) * fx * fy;
    let v_pre = vec3<f32>(
      0.5 * (grid_vel_prev[fidx].x + grid_vel_prev[i100].x),
      0.5 * (grid_vel_prev[fidx].y + grid_vel_prev[i010].y),
      0.5 * (grid_vel_prev[fidx].z + grid_vel_prev[i001].z),
    );
    let inv_steps = 1.0 / f32(max(params.overlap_min.w, 1u));
    let w = clamp(m_cell, 0.0, 1.5) * inv_steps;
    impact_accum[flat] = impact_accum[flat] + vec4<f32>(v_pre * w, w);
  }

  let drag = params.drag_dt.x;
  let dt = params.drag_dt.y;
  if (drag <= 0.0 || dt <= 0.0 || (vbits & 7u) == 0u) {
    return;
  }

  let ilx = i32(lx);
  let ily = i32(ly);
  let ilz = i32(lz);
  let p_self = dyn_porosity[flat];
  let v_self = dyn_vel[flat].xyz;

  var vel = grid_vel[fidx];
  var changed = false;

  // Darcy (linear) + Forchheimer (quadratic inertial) drag inside porous snow.
  if ((vbits & 1u) != 0u) {
    let p_face = 0.5 * (ov_porosity(ilx - 1, ily, ilz, ox, oy, oz) + p_self);
    if (p_face > 1e-4) {
      let sv = 0.5 * (ov_vel(ilx - 1, ily, ilz, ox, oy, oz).x + v_self.x);
      let rel = abs(vel.x - sv);
      let rate = drag * p_face * (1.0 + 1.35 * rel);
      vel.x = mix(vel.x, sv, 1.0 - exp(-rate * dt));
      changed = true;
    }
  }
  if ((vbits & 2u) != 0u) {
    let p_face = 0.5 * (ov_porosity(ilx, ily - 1, ilz, ox, oy, oz) + p_self);
    if (p_face > 1e-4) {
      let sv = 0.5 * (ov_vel(ilx, ily - 1, ilz, ox, oy, oz).y + v_self.y);
      let rel = abs(vel.y - sv);
      let rate = drag * p_face * (1.0 + 1.35 * rel);
      vel.y = mix(vel.y, sv, 1.0 - exp(-rate * dt));
      changed = true;
    }
  }
  if ((vbits & 4u) != 0u) {
    let p_face = 0.5 * (ov_porosity(ilx, ily, ilz - 1, ox, oy, oz) + p_self);
    if (p_face > 1e-4) {
      let sv = 0.5 * (ov_vel(ilx, ily, ilz - 1, ox, oy, oz).z + v_self.z);
      let rel = abs(vel.z - sv);
      let rate = drag * p_face * (1.0 + 1.35 * rel);
      vel.z = mix(vel.z, sv, 1.0 - exp(-rate * dt));
      changed = true;
    }
  }

  if (changed) {
    let max_speed = params.drag_dt.z;
    if (max_speed > 0.0) {
      vel.x = clamp(vel.x, -max_speed, max_speed);
      vel.y = clamp(vel.y, -max_speed, max_speed);
      vel.z = clamp(vel.z, -max_speed, max_speed);
    }
    grid_vel[fidx] = vel;
    var rhs = grid_vel_rhs[fidx];
    rhs.x = vel.x;
    rhs.y = vel.y;
    rhs.z = vel.z;
    grid_vel_rhs[fidx] = rhs;
  }
}

@group(0) @binding(10) var<storage, read_write> particles: array<GpuParticle>;
@group(0) @binding(11) var<storage, read_write> infil_cap: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> infil_mass: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> infil_heat: array<atomic<i32>>;

fn try_claim_cap(idx: u32, req_q: u32) -> u32 {
  var cur = atomicLoad(&infil_cap[idx]);
  for (var attempt = 0u; attempt < 12u; attempt++) {
    if (cur == 0u) {
      return 0u;
    }
    let take = min(cur, req_q);
    let res = atomicCompareExchangeWeak(&infil_cap[idx], cur, cur - take);
    if (res.exchanged) {
      return take;
    }
    cur = res.old_value;
  }
  return 0u;
}

@compute @workgroup_size(128)
fn absorb_liquid_particles(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let pid = gid.x + gid.y * (nwg.x * 128u);
  let count = min(params.overlap_size.w, arrayLength(&particles));
  if (pid >= count) {
    return;
  }
  let p = particles[pid];
  let flags = bitcast<u32>(p.c2_flags.w);
  if ((flags & 1u) == 0u) {
    return;
  }
  // Skip not-yet-stepped V6 lip-inlet births pre-uploaded for later substeps.
  if (p.c1_age.w == 0.0) {
    return;
  }
  let pmass = p.pos_mass.w;
  if (!(pmass > 0.0)) {
    return;
  }
  let dx = params.domain_min_dx.w;
  if (dx <= 0.0) {
    return;
  }
  let inv_dx = 1.0 / dx;
  let g = (p.pos_mass.xyz - params.domain_min_dx.xyz) * inv_dx;
  if (any(g != g)) {
    return;
  }
  let cell = vec3<i32>(floor(g));
  let lo = vec3<i32>(params.overlap_min.xyz);
  let sz = vec3<i32>(params.overlap_size.xyz);
  let lc = cell - lo;
  if (any(lc < vec3<i32>(0)) || any(lc >= sz)) {
    return;
  }

  let ox = params.overlap_size.x;
  let oy = params.overlap_size.y;
  let slice = ox * oy;
  var dst_idx = u32(lc.x) + u32(lc.y) * ox + u32(lc.z) * slice;
  var avail = atomicLoad(&infil_cap[dst_idx]);

  // Also absorb droplets/films grazing the top surface of an unsaturated snow
  // cell directly below (within 0.45 * dx) so isolated drops don't bead on top.
  let frac_z = g.z - floor(g.z);
  if (avail == 0u && lc.z > 0 && frac_z < 0.45) {
    let below = dst_idx - slice;
    let ab = atomicLoad(&infil_cap[below]);
    if (ab > 0u) {
      dst_idx = below;
      avail = ab;
    }
  }
  // If the current cell just saturated inside the snowpack, check one cell
  // deeper when the particle is moving downward into unsaturated snow.
  if (avail == 0u && lc.z > 0 && p.vel_vol.z < -0.05 && dyn_porosity[dst_idx] > 0.05) {
    let below = dst_idx - slice;
    let ab = atomicLoad(&infil_cap[below]);
    if (ab > 0u) {
      dst_idx = below;
      avail = ab;
    }
  }
  if (avail == 0u) {
    return;
  }

  let mass_unit = params.infil_cfg.x;
  let inv_mass_unit = params.infil_cfg.y;
  let rest_pmass = params.infil_cfg.z;
  let req_q = max(1u, u32(clamp(round(pmass * inv_mass_unit), 1.0, 2.0e9)));
  let granted_q = try_claim_cap(dst_idx, req_q);
  if (granted_q == 0u) {
    return;
  }

  let t_p = clamp(decode_particle_temp(flags, params.drag_dt.w), -100.0, 150.0);
  let dm_granted = f32(granted_q) * mass_unit;
  let rem_mass = pmass - dm_granted;

  // Absorb the entire particle if fully covered or if only a negligible <5%
  // sliver remains (crediting the sliver into infil_mass for exact conservation).
  if (granted_q >= req_q || rem_mass <= 0.05 * rest_pmass) {
    let total_q = req_q;
    atomicAdd(&infil_mass[dst_idx], total_q);
    let heat_q = i32(round(f32(total_q) * 0.01 * t_p));
    atomicAdd(&infil_heat[dst_idx], heat_q);
    particles[pid].pos_mass.w = 0.0;
    particles[pid].vel_vol = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    particles[pid].c2_flags.w = 0.0;
  } else {
    atomicAdd(&infil_mass[dst_idx], granted_q);
    let heat_q = i32(round(f32(granted_q) * 0.01 * t_p));
    atomicAdd(&infil_heat[dst_idx], heat_q);
    let keep = clamp(rem_mass / pmass, 0.0, 1.0);
    particles[pid].pos_mass.w = rem_mass;
    particles[pid].vel_vol.w = p.vel_vol.w * keep;
  }
}