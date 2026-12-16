override PHASES: bool = true;
// =============================================================================
// liquid_p2g.wgsl (V3 — Centred Staggered MAC APIC P2G, Half-Voxel Wall Aligned)
//
// Standalone WGSL 1.0 compute shader (Vulkan / Metal / DX12 portable).
// No vendor extensions, no 64-bit integers, no float atomics, no includes.
//
// Entry points:
//   clear_grid   @workgroup_size(128) - zeroes the MAC fixed-point grid (8 lanes/face-cell).
//   p2g_scatter  @workgroup_size(128) - scatters active particles onto:
//     * cell-centered mass at (i+0.5, j+0.5, k+0.5), EXCLUDING solid cells (0% wall dump!)
//     * MAC U-faces at (i, j+0.5, k+0.5)
//     * MAC V-faces at (i+0.5, j, k+0.5)
//     * MAC W-faces at (i+0.5, j+0.5, k)
//
// Face grid dimensions: fx = nx + 1, fy = ny + 1, fz = nz + 1
// Face index: fidx(x, y, z) = x + y * fx + z * fx * fy
// Fixed-point layout (8 atomic<i32> lanes per face-cell):
//   [fidx*8 + 0] U-face momentum * P2G_MASS_SCALE
//   [fidx*8 + 1] U-face mass     * P2G_MASS_SCALE
//   [fidx*8 + 2] V-face momentum * P2G_MASS_SCALE
//   [fidx*8 + 3] V-face mass     * P2G_MASS_SCALE
//   [fidx*8 + 4] W-face momentum * P2G_MASS_SCALE
//   [fidx*8 + 5] W-face mass     * P2G_MASS_SCALE
//   [fidx*8 + 6] cell mass       * P2G_MASS_SCALE
//   [fidx*8 + 7] cell volume     * P2G_MASS_SCALE
// =============================================================================

const P2G_MASS_SCALE: f32 = 262144.0;

const MOMENTUM_FIXED_LIMIT: f32 = 40000000.0;
const MASS_FIXED_LIMIT: f32     = 40000000.0;

struct GpuParticle {
  pos_mass: vec4<f32>,   // xyz = world position, w = mass
  vel_vol:  vec4<f32>,   // xyz = velocity,       w = rest volume
  c0_wet:   vec4<f32>,   // xyz = affine C row 0, w = wetness
  c1_age:   vec4<f32>,   // xyz = affine C row 1, w = age
  c2_flags: vec4<f32>,   // xyz = affine C row 2, w = bitcast<u32> flags (bit 0 = active)
};

struct GpuSimParams {
  grid_dims:          vec4<u32>,  // nx, ny, nz, particle_count
  domain_min_dx:      vec4<f32>,  // min_x, min_y, min_z, dx
  domain_max_inv_dx:  vec4<f32>,  // max_x, max_y, max_z, inv_dx
  gravity_dt:         vec4<f32>,  // gx, gy, gz, dt
  fluid_phys:         vec4<f32>,  // rest_density, bulk_modulus, viscosity, surface_tension
  rheology:           vec4<f32>,  // shear_thinning_n, yield_stress, flip_ratio, max_speed
  adhesion_a:         vec4<f32>,  // adhesion_strength, contact_angle_cos, wall_friction, detach_velocity
  adhesion_b:         vec4<f32>,  // rivulet_aniso, band_voxels, pin_noise, kinetic_friction_ratio
  whitewater_cfg:     vec4<f32>,  // emit_vel_thresh, emit_crest_thresh, air_drag, max_whitewater_f32
  force_field:        vec4<f32>,  // wind_x, wind_y, wind_z, vortex_strength
  bounds_flags:       vec4<u32>,  // boundary_mask, substep_index, frame_index, max_particles
  extra:              vec4<f32>,  // time_s, spray_radius_min_m, adhesion_yield_stress, secondary_lifetime_s
  witness_min: vec4<f32>,
  witness_max: vec4<f32>,
  foam_a: vec4<f32>,
  foam_b: vec4<f32>,
  densities: vec4<f32>,
  viscosities: vec4<f32>,
  exponents: vec4<f32>,
  yields: vec4<f32>,
  tensions: vec4<f32>,
  mixing: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: GpuSimParams;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle>;
@group(0) @binding(2) var<storage, read_write> grid_fixed: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read> grid_obs_sdf: array<vec4<f32>>;

fn finite_or(x: f32, fallback: f32) -> f32 {
  if (x > -3.0e38 && x < 3.0e38) {
    return x;
  }
  return fallback;
}

// Scale the entire matrix, including rank-deficient shear. Unlike clamping
// entries, a scalar preserves the rotation axis and commutes with a change
// of basis. Limit the norm first so the determinant cannot overflow.
fn bound_affine(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, dt: f32) -> mat3x3<f32> {
  let norm2 = dot(a,a) + dot(b,b) + dot(c,c);
  if (!(norm2 < 3e38)) { return mat3x3<f32>(); }
  // Bound the dimensionless increment C dt, calibrated at 100 Hz.
  let rate = 1.0 / max(dt, 1e-9);
  let limit = 6.0 * rate;
  let s = min(1.0, limit / sqrt(max(norm2,1e-20)));
  let m = mat3x3<f32>(a*s,b*s,c*s);
  let det = abs(dot(m[0],cross(m[1],m[2])));
  let det_limit = rate * rate * rate;
  if (det > det_limit) { return m * pow(0.9999 * det_limit / det, 1.0/3.0); }
  return m;
}

fn wq(o: i32, f: f32) -> f32 {
  let d = f - f32(o);
  let a = abs(d);
  if (a >= 1.5) {
    return 0.0;
  }
  if (a < 0.5) {
    return 0.75 - d * d;
  }
  let t = 1.5 - a;
  return 0.5 * t * t;
}

fn cell_is_solid(xc: i32, yc: i32, zc: i32, nx: i32, ny: i32, nz: i32) -> bool {
  if (xc < 0 || yc < 0 || zc < 0 || xc >= nx || yc >= ny || zc >= nz) {
    return true;
  }
  if ((params.bounds_flags.x&256u)!=0u) {return false;}
  let ci = u32(xc) + u32(yc) * u32(nx) + u32(zc) * u32(nx) * u32(ny);
  if (ci >= arrayLength(&grid_obs_sdf)) {
    return true;
  }
  return grid_obs_sdf[ci].w <= 0.0;
}

fn face_idx(x: u32, y: u32, z: u32, fx: u32, fy: u32) -> u32 {
  return x + y * fx + z * fx * fy;
}

// The affine origin is the barycentre of the *surviving* faces. In particular
// sum w C (r - rbar) = 0 even on a cropped stencil. Use the same MAC offsets
// and component masks as gather_face, not cell-centred weights for all axes.
fn scatter_face(axis: u32, base: vec3<i32>, frac: vec3<f32>, velocity: f32,
                row: vec3<f32>, mass: f32, dx: f32, limit: f32, clear:bool) {
  let n = vec3<i32>(params.grid_dims.xyz);
  let delta = vec3<i32>(vec3<u32>(0u, 1u, 2u) == vec3<u32>(axis));
  let wx = vec3<f32>(wq(0, frac.x), wq(1, frac.x), wq(2, frac.x));
  let wy = vec3<f32>(wq(0, frac.y), wq(1, frac.y), wq(2, frac.y));
  let wz = vec3<f32>(wq(0, frac.z), wq(1, frac.z), wq(2, frac.z));
  var sum = 0.0;
  var first = vec3<f32>(0.0);
  var mask = 0u;
  // Tensor product moments exactly reproduce the 27-tap affine origin
  // when no obstacle cuts the support. This also handles clipped domains.
  if(clear){
    let totals=vec3<f32>(wx.x+wx.y+wx.z,wy.x+wy.y+wy.z,wz.x+wz.y+wz.z);
    sum=totals.x*totals.y*totals.z;
    let moment=vec3<f32>(wx.y+2.*wx.z,wy.y+2.*wy.z,wz.y+2.*wz.z);
    first=(moment/max(totals,vec3<f32>(1e-6))-frac)*sum;
    mask=0x7ffffffu;
  } else {
  for (var k = 0u; k < 27u; k++) {
    let o = vec3<u32>(k % 3u, (k / 3u) % 3u, k / 9u);
    let hi = base + vec3<i32>(o);
    let lo = hi - delta;
    if ((params.bounds_flags.x&256u)==0u && cell_is_solid(lo.x, lo.y, lo.z, n.x, n.y, n.z) &&
        cell_is_solid(hi.x, hi.y, hi.z, n.x, n.y, n.z)) { continue; }
    let w = wx[o.x] * wy[o.y] * wz[o.z];
    sum += w;
    first += w * (vec3<f32>(o) - frac);
    mask |= 1u << k;
  }
  }
  if (sum < 1e-6) { return; }
  let origin = frac + first / sum;
  for (var k = 0u; k < 27u; k++) {
    if ((mask & (1u << k)) == 0u) { continue; }
    let o = vec3<u32>(k % 3u, (k / 3u) % 3u, k / 9u);
    let w = wx[o.x] * wy[o.y] * wz[o.z];
    let mw = clamp(round(w * mass * P2G_MASS_SCALE / sum), 0.0, MASS_FIXED_LIMIT);
    if (mw == 0.0) { continue; }
    let r = (vec3<f32>(o) - origin) * dx;
    let u = clamp(velocity + dot(row, r), -limit, limit);
    let f = vec3<u32>(base) + o;
    let b = 8u * face_idx(f.x, f.y, f.z, params.grid_dims.x + 1u, params.grid_dims.y + 1u) + axis * 2u;
    // Quantize mass *once*. Independently rounding w*u and w amplified
    // velocities on fringe faces with only one or two mass quanta.
    atomicAdd(&grid_fixed[b], i32(clamp(round(mw * u), -MOMENTUM_FIXED_LIMIT, MOMENTUM_FIXED_LIMIT)));
    atomicAdd(&grid_fixed[b + 1u], i32(mw));
  }
}

// -----------------------------------------------------------------------------
// clear_grid: zero every fixed-point lane of every MAC face-cell.
// -----------------------------------------------------------------------------
@compute @workgroup_size(128)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let nx = params.grid_dims.x;
  let ny = params.grid_dims.y;
  let nz = params.grid_dims.z;
  if (nx == 0u || ny == 0u || nz == 0u) {
    return;
  }
  let fx = nx + 1u;
  let fy = ny + 1u;
  let fz = nz + 1u;
  let face_cells = fx * fy * fz;
  let max_cells = arrayLength(&grid_fixed) / 8u;
  let count = min(face_cells, max_cells);

  let idx = gid.x + gid.y * (nwg.x * 128u);
  if (idx >= count) {
    return;
  }

  if ((PHASES && params.densities.x > 0.0)) {
    let j = material_offset(idx);
    for (var k = 0u; k < 4u; k++) { atomicStore(&grid_fixed[j+k], 0); }
  }
  // Consecutive lanes clear adjacent words. Separation reuses even
  // the unused eighth slot, so clear the whole fixed-grid allocation.
  if ((params.bounds_flags.x & (1u<<10u)) != 0u) {
    for(var k=0u;k<8u;k++){atomicStore(&grid_fixed[idx+k*count],0);}
    return;
  }
  let b = idx * 8u;
  atomicStore(&grid_fixed[b + 0u], 0);
  atomicStore(&grid_fixed[b + 1u], 0);
  atomicStore(&grid_fixed[b + 2u], 0);
  atomicStore(&grid_fixed[b + 3u], 0);
  atomicStore(&grid_fixed[b + 4u], 0);
  atomicStore(&grid_fixed[b + 5u], 0);
  atomicStore(&grid_fixed[b + 6u], 0);
  if (PHASES) { atomicStore(&grid_fixed[b + 7u], 0); }
}

// -----------------------------------------------------------------------------
// p2g_scatter: Half-voxel aligned, solid-excluding staggered MAC APIC scatter.
// No broken Tait EOS stress: incompressibility is enforced by compatible MAC
// pressure projection.
// -----------------------------------------------------------------------------
@compute @workgroup_size(128)
fn p2g_scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let pid = gid.x + gid.y * ng.x * 128u;
  let count = min(params.grid_dims.w, arrayLength(&particles));
  if (pid >= count) {
    return;
  }

  let p = particles[pid];
  let flags = bitcast<u32>(p.c2_flags.w);
  let v6 = (params.bounds_flags.x & (1u << 10u)) != 0u;
  if ((flags & 1u) == 0u || (v6 && (flags & (1u << 22u)) != 0u)) {
    return;
  }

  let nx = i32(params.grid_dims.x);
  let ny = i32(params.grid_dims.y);
  let nz = i32(params.grid_dims.z);
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    return;
  }
  let fx_dim = u32(nx + 1);
  let fy_dim = u32(ny + 1);

  let inv_dx = clamp(finite_or(params.domain_max_inv_dx.w, 0.0), 0.0, 1.0e6);
  if (!(inv_dx > 1.0e-12)) {
    return;
  }
  let dx = 1.0 / inv_dx;

  let pmass = max(abs(finite_or(p.pos_mass.w, 0.0)), 0.0);
  let pvol = clamp(abs(finite_or(p.vel_vol.w, 0.0)), 1.0e-12, 1.0e9);
  if (!(pmass > 0.0)) {
    return;
  }

  let ms = max(finite_or(params.rheology.w, 0.0), 0.0);
  var vel = vec3<f32>(
    finite_or(p.vel_vol.x, 0.0),
    finite_or(p.vel_vol.y, 0.0),
    finite_or(p.vel_vol.z, 0.0),
  );
  if (ms > 0.0) {
    vel = clamp(vel, vec3<f32>(-ms), vec3<f32>(ms));
  }

  let c0 = vec3<f32>(finite_or(p.c0_wet.x, 0.0), finite_or(p.c0_wet.y, 0.0), finite_or(p.c0_wet.z, 0.0));
  let c1 = vec3<f32>(finite_or(p.c1_age.x, 0.0), finite_or(p.c1_age.y, 0.0), finite_or(p.c1_age.z, 0.0));
  let c2 = vec3<f32>(finite_or(p.c2_flags.x, 0.0), finite_or(p.c2_flags.y, 0.0), finite_or(p.c2_flags.z, 0.0));

  var affine = mat3x3<f32>(c0,c1,c2);
  if (v6) { affine = bound_affine(c0,c1,c2,params.gravity_dt.w); }

  let rest_rho = max(finite_or(params.fluid_phys.x, 1.0), 1.0e-6);
  let cell_vol = max(dx * dx * dx, 1.0e-15);
  let cell_rest_mass = max(rest_rho * cell_vol, 1.0e-12);
  let fractions = composition(p.c1_age.w);
  let m_norm = pmass / cell_rest_mass;
  let v_norm = clamp(pvol / cell_vol, 0.0, 8.0);

  // Continuous grid coordinate relative to domain_min (cell 0 spans [0, 1]).
  let rel = (p.pos_mass.xyz - params.domain_min_dx.xyz) * inv_dx;

  // Reserve exactly one marker per home cell. An invertible, changing
  // integer permutation makes the winner independent of atomic arrival.
  if ((PHASES && params.densities.x > 0.0) && any(params.mixing > vec4<f32>(0.0))) {
    let q = min(vec3<u32>(rel),params.grid_dims.xyz-vec3<u32>(1u));
    let tick = 31u*params.bounds_flags.z+(params.bounds_flags.y&65535u);
    let key = ((pid ^ (tick*2654435769u)) & 0x3fffffffu)+1u;
    atomicMax(&grid_fixed[material_offset(face_idx(q.x,q.y,q.z,fx_dim,fy_dim))],i32(key));
  }

  // --- Cell-centered B-spline coordinates: cell (i) center is at i + 0.5 ---
  let dims_c = vec3<f32>(f32(nx), f32(ny), f32(nz));
  let gp_c = rel - vec3<f32>(0.5);
  let max_base_c = max(dims_c - vec3<f32>(3.0), vec3<f32>(0.0));
  let base_cf = clamp(floor(gp_c - vec3<f32>(0.5)), vec3<f32>(0.0), max_base_c);
  let base_c = vec3<i32>(base_cf);
  let frac_c = gp_c - base_cf;

  let wxc = vec3<f32>(wq(0, frac_c.x), wq(1, frac_c.x), wq(2, frac_c.x));
  let wyc = vec3<f32>(wq(0, frac_c.y), wq(1, frac_c.y), wq(2, frac_c.y));
  let wzc = vec3<f32>(wq(0, frac_c.z), wq(1, frac_c.z), wq(2, frac_c.z));

  // --- Face-centered B-spline coordinates: face (i) is at i ---
  let dims_f = vec3<f32>(f32(nx + 1), f32(ny + 1), f32(nz + 1));
  let gp_f = clamp(rel, vec3<f32>(0.0), dims_f - vec3<f32>(1.0));
  let max_base_f = max(dims_f - vec3<f32>(3.0), vec3<f32>(0.0));
  let base_ff = clamp(floor(gp_f - vec3<f32>(0.5)), vec3<f32>(0.0), max_base_f);
  let base_f = vec3<i32>(base_ff);
  let frac_f = gp_f - base_ff;

  // -------------------------------------------------------------------------
  // 1) Cell-centered mass & volume scatter (solid-excluding + renormalized!)
  //    Guarantees resting wall particles dump 0.0% weight onto solid cells.
  // -------------------------------------------------------------------------
  var clear = v6 && (params.bounds_flags.x&256u)!=0u;
  if(v6 && !clear){
    let q=clamp(vec3<i32>(floor(rel)),vec3<i32>(0),vec3<i32>(params.grid_dims.xyz)-1);
    let i=u32(q.x)+params.grid_dims.x*(u32(q.y)+params.grid_dims.y*u32(q.z));
    // SDF is 1-Lipschitz. Include the shifted MAC endpoint.
    clear=grid_obs_sdf[i].w>4.0*dx;
  }
  var w_cell_sum: f32 = 0.0;
  if(clear){
    w_cell_sum=(wxc.x+wxc.y+wxc.z)*(wyc.x+wyc.y+wyc.z)*(wzc.x+wzc.y+wzc.z);
  }else{
  for (var oz: i32 = 0; oz < 3; oz = oz + 1) {
    let zc = base_c.z + oz;
    if (zc < 0 || zc >= nz) { continue; }
    for (var oy: i32 = 0; oy < 3; oy = oy + 1) {
      let yc = base_c.y + oy;
      if (yc < 0 || yc >= ny) { continue; }
      for (var ox: i32 = 0; ox < 3; ox = ox + 1) {
        let xc = base_c.x + ox;
        if (xc < 0 || xc >= nx) { continue; }
        if (cell_is_solid(xc, yc, zc, nx, ny, nz)) { continue; }
        w_cell_sum = w_cell_sum + wxc[ox] * wyc[oy] * wzc[oz];
      }
    }
  }
  }
  if (w_cell_sum > 1e-6) {
    let inv_ws = 1.0 / w_cell_sum;
    for (var oz: i32 = 0; oz < 3; oz = oz + 1) {
      let zc = base_c.z + oz;
      if (zc < 0 || zc >= nz) { continue; }
      for (var oy: i32 = 0; oy < 3; oy = oy + 1) {
        let yc = base_c.y + oy;
        if (yc < 0 || yc >= ny) { continue; }
        for (var ox: i32 = 0; ox < 3; ox = ox + 1) {
          let xc = base_c.x + ox;
          if (xc < 0 || xc >= nx) { continue; }
          if (!clear && cell_is_solid(xc, yc, zc, nx, ny, nz)) { continue; }
          let w3 = wxc[ox] * wyc[oy] * wzc[oz] * inv_ws;
          if (!(w3 > 0.0)) { continue; }
          let fi = face_idx(u32(xc), u32(yc), u32(zc), fx_dim, fy_dim);
          let b = fi * 8u;
          atomicAdd(&grid_fixed[b + 6u], i32(clamp(round(m_norm * w3 * P2G_MASS_SCALE), 0.0, MASS_FIXED_LIMIT)));
          let vol = i32(clamp(round(v_norm * w3 * P2G_MASS_SCALE), 0.0, MASS_FIXED_LIMIT));
          if (PHASES) { atomicAdd(&grid_fixed[b + 7u], vol); }
          if ((PHASES && params.densities.x > 0.0) && vol > 0) {
            let j = material_offset(fi);
            let partial = vec3<i32>(round(fractions * f32(vol)));
            if (partial.x > 0) { atomicAdd(&grid_fixed[j+1u], partial.x); }
            if (partial.y > 0) { atomicAdd(&grid_fixed[j+2u], partial.y); }
            if (partial.z > 0) { atomicAdd(&grid_fixed[j+3u], partial.z); }
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2) Staggered faces. Subtracting the weighted offset is also
  // necessary in P2G; centring only the gather still adds linear momentum.
  scatter_face(0u, vec3<i32>(base_f.x, base_c.y, base_c.z), vec3<f32>(frac_f.x, frac_c.y, frac_c.z), vel.x, affine[0], m_norm, dx, ms,clear);
  scatter_face(1u, vec3<i32>(base_c.x, base_f.y, base_c.z), vec3<f32>(frac_c.x, frac_f.y, frac_c.z), vel.y, affine[1], m_norm, dx, ms,clear);
  scatter_face(2u, vec3<i32>(base_c.x, base_c.y, base_f.z), vec3<f32>(frac_c.x, frac_c.y, frac_f.z), vel.z, affine[2], m_norm, dx, ms,clear);
}

// Optional tail of the fixed-point MAC buffer: pair election
// and the three non-carrier partial volumes (carrier is the remainder).
fn material_offset(fi: u32) -> u32 {
  let d = params.grid_dims.xyz + vec3<u32>(1u);
  return 8u * d.x * d.y * d.z + 4u * fi;
}

fn composition(age: f32) -> vec3<f32> {
  if (age >= 0.0) { return vec3<f32>(0.0); }
  let bits = bitcast<u32>(age) - 0x80800000u;
  return vec3<f32>(vec3<u32>(bits, bits >> 10u, bits >> 20u) & vec3<u32>(1023u)) / 1023.0;
}
