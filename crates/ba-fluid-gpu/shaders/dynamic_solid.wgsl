// dynamic_solid.wgsl
// GPU-to-GPU merge of an external dynamic solid SDF/velocity field (e.g. live
// deforming snowpack from ba-snow-gpu) into the liquid solver's obstacle grid,
// porous Darcy/Forchheimer drag in loose snow fringe cells, and substep-integrated
// liquid impact momentum accumulation for true two-way coupling.
//
// Standalone WGSL 1.0 compute shader. Only compiled and dispatched when
// dynamic solid coupling is active (zero overhead when unused).

struct DynamicSolidParams {
  dims: vec4<u32>,         // nx, ny, nz, has_static
  overlap_min: vec4<u32>,  // lo_x, lo_y, lo_z, substeps
  overlap_size: vec4<u32>, // ox, oy, oz, 0
  drag_dt: vec4<f32>,      // porosity_drag, dt, max_speed, 0
};

@group(0) @binding(0) var<uniform> params: DynamicSolidParams;
@group(0) @binding(1) var<storage, read> dyn_sdf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dyn_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> grid_obs_sdf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> grid_obs_vel: array<vec4<f32>>;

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
  let d_sdf = dyn_sdf[idx];
  let d_vel = dyn_vel[idx];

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

fn cell_idx_clamped(x: i32, y: i32, z: i32, nx: u32, ny: u32, nz: u32) -> u32 {
  let cx = u32(clamp(x, 0, i32(nx) - 1));
  let cy = u32(clamp(y, 0, i32(ny) - 1));
  let cz = u32(clamp(z, 0, i32(nz) - 1));
  return cx + cy * nx + cz * nx * ny;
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
  // into impact_accum[cell_idx] so snow receives the full frame impulse even
  // when a fast jet decelerates against the snow barrier mid-frame.
  let cidx = x + y * nx + z * nx * ny;
  if (m_cell > 0.005) {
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
    let prev_acc = impact_accum[cidx];
    impact_accum[cidx] = prev_acc + vec4<f32>(v_pre * w, w);
  }

  let drag = params.drag_dt.x;
  let dt = params.drag_dt.y;
  if (drag <= 0.0 || dt <= 0.0 || (vbits & 7u) == 0u) {
    return;
  }

  let ix = i32(x);
  let iy = i32(y);
  let iz = i32(z);
  let c_self = cell_idx_clamped(ix, iy, iz, nx, ny, nz);
  let p_self = dyn_porosity[c_self];
  let v_self = dyn_vel[c_self].xyz;

  var vel = grid_vel[fidx];
  var changed = false;

  if ((vbits & 1u) != 0u) {
    let c_lo = cell_idx_clamped(ix - 1, iy, iz, nx, ny, nz);
    let p_face = 0.5 * (dyn_porosity[c_lo] + p_self);
    if (p_face > 1e-4) {
      let sv = 0.5 * (dyn_vel[c_lo].x + v_self.x);
      let alpha = 1.0 - exp(-drag * p_face * dt);
      vel.x = mix(vel.x, sv, alpha);
      changed = true;
    }
  }
  if ((vbits & 2u) != 0u) {
    let c_lo = cell_idx_clamped(ix, iy - 1, iz, nx, ny, nz);
    let p_face = 0.5 * (dyn_porosity[c_lo] + p_self);
    if (p_face > 1e-4) {
      let sv = 0.5 * (dyn_vel[c_lo].y + v_self.y);
      let alpha = 1.0 - exp(-drag * p_face * dt);
      vel.y = mix(vel.y, sv, alpha);
      changed = true;
    }
  }
  if ((vbits & 4u) != 0u) {
    let c_lo = cell_idx_clamped(ix, iy, iz - 1, nx, ny, nz);
    let p_face = 0.5 * (dyn_porosity[c_lo] + p_self);
    if (p_face > 1e-4) {
      let sv = 0.5 * (dyn_vel[c_lo].z + v_self.z);
      let alpha = 1.0 - exp(-drag * p_face * dt);
      vel.z = mix(vel.z, sv, alpha);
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