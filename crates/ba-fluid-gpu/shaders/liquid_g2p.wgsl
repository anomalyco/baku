override PHASES: bool = true;
override AERATION: bool = true;
override NUCLEATION: f32 = 0.0;
// Drops stripped from a fast free surface by the air it moves through:
// events per surface cell per second, and the gas Weber number where it starts.
override AIR_SHEAR_RATE: f32 = 0.0;
override AIR_SHEAR_WEBER: f32 = 40.0;
// =============================================================================
// liquid_g2p.wgsl (V3 — Centred Staggered MAC APIC/FLIP Gather, Substep-Invariant
// Time-Rate Wall Adhesion, Per-Collider Sticky ABI, Distinct Stuck Count,
// Per-Second Hazard Foam/Spray/Bubble Spawn Metadata)
//
// Standalone portable WGSL 1.0 compute shader (Vulkan / Metal / DX12).
// =============================================================================

struct GpuParticle {
  pos_mass: vec4<f32>,
  vel_vol:  vec4<f32>,
  c0_wet:   vec4<f32>,
  c1_age:   vec4<f32>,
  c2_flags: vec4<f32>,
};

struct GpuSimParams {
  grid_dims:         vec4<u32>,   // nx, ny, nz, particle_count
  domain_min_dx:     vec4<f32>,   // min_x, min_y, min_z, dx
  domain_max_inv_dx: vec4<f32>,   // max_x, max_y, max_z, inv_dx
  gravity_dt:        vec4<f32>,   // gx, gy, gz, dt
  fluid_phys:        vec4<f32>,   // rest_density, bulk_modulus, viscosity, surface_tension
  rheology:          vec4<f32>,   // shear_thinning_n, yield_stress, flip_ratio, max_speed
  adhesion_a:        vec4<f32>,   // adhesion_strength, contact_angle_cos, wall_friction, detach_velocity
  adhesion_b:        vec4<f32>,   // rivulet_aniso, band_voxels, pin_noise, kinetic_friction_ratio
  whitewater_cfg:    vec4<f32>,   // emit_vel_thresh, emit_crest_thresh, air_drag, max_whitewater_f32
  force_field:       vec4<f32>,   // wind_x, wind_y, wind_z, vortex_strength
  bounds_flags:      vec4<u32>,   // boundary_mask, substep_index | (is_last<<16), frame_index, max_particles
  extra:             vec4<f32>,   // time_s, spray_radius_min_m, adhesion_yield_stress, secondary_lifetime_s
  witness_min: vec4<f32>,
  witness_max: vec4<f32>,
  // Foam birth parameters. Whitewater is the master switch; foam_b.w <= 0
  // disables foam births too.
  foam_a: vec4<f32>, // trapped_air_rate (s^-1), crest_threshold (dimensionless kappa*dx), edge_affinity (dimensionless), edge_shear_threshold (m/s)
  foam_b: vec4<f32>, // vorticity_threshold (s^-1), clumping (0..1), dissolve_rate_s (s^-1, phase changes), bubble_radius_mm (mm; w<=0 disables foam)
  densities: vec4<f32>,
  viscosities: vec4<f32>,
  exponents: vec4<f32>,
  yields: vec4<f32>,
  tensions: vec4<f32>,
  mixing: vec4<f32>,
};

// c2_flags bit layout (u32 bitcast):
//   bit 0      alive
//   bit 1      stuck
//   bit 2      spawn request ("wants" in whitewater spawn)
//   bits 3..18 legacy 16-bit per-second hazard phase accumulator
//   bits 19..20 spawn kind: 0 spray, 1 foam, 2 bubble, 3 spray stripped by the air
//   bit 21     spawn edge flag (obstacle/closed-domain-wall edge birth)
//   bit 22     live but isolated primary (V6)
//   bits 23..31 quantized 9-bit particle temperature for snow-liquid thermal coupling
//              (0 = uninitialized/source temp; 1..=511 = -60..+120 C; MUST be preserved!)
const FLAG_ISOLATED: u32 = 1u << 22u;
const FLAG_TEMP_BITS: u32 = 0x1ffu << 23u;
const FLAG_ALIVE: u32 = 1u;
const FLAG_STUCK: u32 = 2u;
const FLAG_SPAWN: u32 = 4u;
const FLAG_PHASE_SHIFT: u32 = 3u;
const FLAG_PHASE_MASK: u32 = 65535u;
const FLAG_KIND_SHIFT: u32 = 19u;
const FLAG_KIND_MASK: u32 = 3u;
const FLAG_EDGE_BIT: u32 = 1u << 21u;
const KIND_SPRAY: u32 = 0u;
const KIND_FOAM: u32 = 1u;
const KIND_BUBBLE: u32 = 2u;
const KIND_STRIPPED: u32 = 3u;

@group(0) @binding(0) var<uniform> params: GpuSimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<GpuParticle>;
@group(0) @binding(2) var<storage, read> grid_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> grid_vel_prev: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> grid_obs_sdf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> grid_obs_vel: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> grid_fixed: array<i32>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

fn finite_f32(x: f32) -> bool {
  return (x == x) && (abs(x) < 3.0e38);
}

fn finite_v3(v: vec3<f32>) -> bool {
  return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z);
}

fn finite_v4(v: vec4<f32>) -> bool {
  return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z) && finite_f32(v.w);
}

fn grid_inv_dx() -> f32 {
  let dx = max(params.domain_min_dx.w, 1.0e-9);
  let stored = params.domain_max_inv_dx.w;
  return select(1.0 / dx, stored, stored > 0.0);
}

fn world_to_grid(pos: vec3<f32>) -> vec3<f32> {
  return (pos - params.domain_min_dx.xyz) * grid_inv_dx();
}

fn cell_index_clamped(x: i32, y: i32, z: i32) -> u32 {
  let nx = max(i32(params.grid_dims.x), 1);
  let ny = max(i32(params.grid_dims.y), 1);
  let nz = max(i32(params.grid_dims.z), 1);
  let cx = u32(clamp(x, 0, nx - 1));
  let cy = u32(clamp(y, 0, ny - 1));
  let cz = u32(clamp(z, 0, nz - 1));
  return cx + cy * u32(nx) + cz * u32(nx) * u32(ny);
}

fn face_index_clamped(x: i32, y: i32, z: i32) -> u32 {
  let fx = max(i32(params.grid_dims.x) + 1, 2);
  let fy = max(i32(params.grid_dims.y) + 1, 2);
  let fz = max(i32(params.grid_dims.z) + 1, 2);
  let cx = u32(clamp(x, 0, fx - 1));
  let cy = u32(clamp(y, 0, fy - 1));
  let cz = u32(clamp(z, 0, fz - 1));
  return cx + cy * u32(fx) + cz * u32(fx) * u32(fy);
}

fn bspline_weights(t: f32) -> vec3<f32> {
  // Do not move particles half a voxel inward when a domain clips
  // support. Both transfers renormalize the surviving face weights.
  let d = abs(vec3<f32>(0.0, 1.0, 2.0) - vec3<f32>(t));
  let tail = max(vec3<f32>(1.5) - d, vec3<f32>(0.0));
  return select(0.5 * tail * tail, vec3<f32>(0.75) - d * d, d < vec3<f32>(0.5));
}

fn hash_u32(v: u32) -> u32 {
  var x = v;
  x = x ^ (x >> 16u);
  x = x * 2146121005u;
  x = x ^ (x >> 15u);
  x = x * 2221713035u;
  x = x ^ (x >> 16u);
  return x;
}

struct WallMat {
  sticky: bool,
  adhesion: f32,
  friction: f32,
};

fn decode_wall_mat(packed_f: f32, dom_adh: f32, dom_fric: f32) -> WallMat {
  let bits = bitcast<u32>(packed_f);
  let has_wall = (bits & 1u) != 0u;
  var wm: WallMat;
  if (!has_wall) {
    wm.sticky = dom_adh > 0.0;
    wm.adhesion = dom_adh;
    wm.friction = dom_fric;
    return wm;
  }
  let sticky = (bits & 2u) != 0u;
  let has_adh = (bits & 4u) != 0u;
  let has_fric = (bits & 8u) != 0u;
  let adh_q = f32((bits >> 4u) & 8191u) * 0.05;
  let fric_q = f32((bits >> 17u) & 8191u) * 0.01;

  wm.sticky = sticky || (has_adh && adh_q > 0.0);
  if (has_adh) {
    wm.adhesion = adh_q;
  } else if (sticky) {
    wm.adhesion = dom_adh;
  } else {
    wm.adhesion = 0.0;
  }
  wm.friction = select(dom_fric, fric_q, has_fric);
  return wm;
}

fn sample_sdf_gp(gp_in: vec3<f32>) -> f32 {
  var gp = select(vec3<f32>(0.0), gp_in, finite_v3(gp_in));
  gp = clamp(gp, vec3<f32>(-1.0e6), vec3<f32>(1.0e6));
  let f = floor(gp);
  let t = clamp(gp - f, vec3<f32>(0.0), vec3<f32>(1.0));
  let b = vec3<i32>(f);

  let c000 = grid_obs_sdf[cell_index_clamped(b.x,     b.y,     b.z)].w;
  let c100 = grid_obs_sdf[cell_index_clamped(b.x + 1, b.y,     b.z)].w;
  let c010 = grid_obs_sdf[cell_index_clamped(b.x,     b.y + 1, b.z)].w;
  let c110 = grid_obs_sdf[cell_index_clamped(b.x + 1, b.y + 1, b.z)].w;
  let c001 = grid_obs_sdf[cell_index_clamped(b.x,     b.y,     b.z + 1)].w;
  let c101 = grid_obs_sdf[cell_index_clamped(b.x + 1, b.y,     b.z + 1)].w;
  let c011 = grid_obs_sdf[cell_index_clamped(b.x,     b.y + 1, b.z + 1)].w;
  let c111 = grid_obs_sdf[cell_index_clamped(b.x + 1, b.y + 1, b.z + 1)].w;

  let c00 = mix(c000, c100, t.x);
  let c10 = mix(c010, c110, t.x);
  let c01 = mix(c001, c101, t.x);
  let c11 = mix(c011, c111, t.x);
  return mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
}

fn sample_sdf_world(pos: vec3<f32>) -> f32 {
  if ((params.bounds_flags.x&256u)!=0u) {return 1e10;}
  return sample_sdf_gp(world_to_grid(pos) - vec3<f32>(0.5));
}

fn sample_obsvel_world(pos: vec3<f32>) -> vec3<f32> {
  if ((params.bounds_flags.x&256u)!=0u) {return vec3<f32>(0.0);}
  var gp = world_to_grid(pos) - vec3<f32>(0.5);
  gp = select(vec3<f32>(0.0), gp, finite_v3(gp));
  gp = clamp(gp, vec3<f32>(-1.0e6), vec3<f32>(1.0e6));
  let f = floor(gp);
  let t = clamp(gp - f, vec3<f32>(0.0), vec3<f32>(1.0));
  let b = vec3<i32>(f);

  let c000 = grid_obs_vel[cell_index_clamped(b.x,     b.y,     b.z)].xyz;
  let c100 = grid_obs_vel[cell_index_clamped(b.x + 1, b.y,     b.z)].xyz;
  let c010 = grid_obs_vel[cell_index_clamped(b.x,     b.y + 1, b.z)].xyz;
  let c110 = grid_obs_vel[cell_index_clamped(b.x + 1, b.y + 1, b.z)].xyz;
  let c001 = grid_obs_vel[cell_index_clamped(b.x,     b.y,     b.z + 1)].xyz;
  let c101 = grid_obs_vel[cell_index_clamped(b.x + 1, b.y,     b.z + 1)].xyz;
  let c011 = grid_obs_vel[cell_index_clamped(b.x,     b.y + 1, b.z + 1)].xyz;
  let c111 = grid_obs_vel[cell_index_clamped(b.x + 1, b.y + 1, b.z + 1)].xyz;

  let c00 = mix(c000, c100, t.x);
  let c10 = mix(c010, c110, t.x);
  let c01 = mix(c001, c101, t.x);
  let c11 = mix(c011, c111, t.x);
  return mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
}

// Nearest-cell fetch for packed wall-material bits (never interpolated!).
fn sample_wall_mat_world(pos: vec3<f32>, dom_adh: f32, dom_fric: f32) -> WallMat {
  let gp = world_to_grid(pos);
  let ci = cell_index_clamped(i32(floor(gp.x)), i32(floor(gp.y)), i32(floor(gp.z)));
  return decode_wall_mat(grid_obs_vel[ci].w, dom_adh, dom_fric);
}

fn sdf_normal_world(pos: vec3<f32>) -> vec3<f32> {
  let e = max(params.domain_min_dx.w, 1.0e-6);
  let gx = sample_sdf_world(pos + vec3<f32>(e, 0.0, 0.0)) - sample_sdf_world(pos - vec3<f32>(e, 0.0, 0.0));
  let gy = sample_sdf_world(pos + vec3<f32>(0.0, e, 0.0)) - sample_sdf_world(pos - vec3<f32>(0.0, e, 0.0));
  let gz = sample_sdf_world(pos + vec3<f32>(0.0, 0.0, e)) - sample_sdf_world(pos - vec3<f32>(0.0, 0.0, e));
  let g = vec3<f32>(gx, gy, gz);
  let gl = length(g);
  return select(vec3<f32>(0.0, 1.0, 0.0), g / max(gl, 1.0e-9), gl > 1.0e-9);
}

fn liquid_mass(c: vec3<i32>) -> f32 {
  if (any(c < vec3<i32>(0)) || any(c >= vec3<i32>(params.grid_dims.xyz))) { return 1.0; }
  if ((params.bounds_flags.x&256u)==0u && grid_obs_sdf[cell_index_clamped(c.x, c.y, c.z)].w <= 0.0) { return 1.0; }
  return grid_vel[face_index_clamped(c.x, c.y, c.z)].w;
}

// Extend the interface normal across saturated/empty plateaus. Changes in
// the steepness of a planar occupancy ramp are not curvature.
fn surface_normal(c: vec3<i32>, fallback: vec3<f32>) -> vec3<f32> {
  let x = vec3<i32>(1,0,0);
  let y = vec3<i32>(0,1,0);
  let z = vec3<i32>(0,0,1);
  let lo = vec3<f32>(liquid_mass(c-x), liquid_mass(c-y), liquid_mass(c-z));
  let hi = vec3<f32>(liquid_mass(c+x), liquid_mass(c+y), liquid_mass(c+z));
  let g = clamp(lo, vec3<f32>(0.0), vec3<f32>(1.0)) - clamp(hi, vec3<f32>(0.0), vec3<f32>(1.0));
  let g2 = dot(g,g);
  if (g2 < 1e-8) { return fallback; }
  return g * inverseSqrt(g2);
}

// Positive part of div(-grad(C)/|grad(C)|) in grid units (kappa * dx).
fn free_surface_curvature_dx(c: vec3<i32>, normal: vec3<f32>) -> f32 {
  if (dot(normal, normal) < 0.5) { return 0.0; }
  var div = 0.0;
  for (var axis = 0u; axis < 3u; axis++) {
    let e = vec3<i32>(vec3<u32>(0u,1u,2u) == vec3<u32>(axis));
    div += surface_normal(c+e, normal)[axis] - surface_normal(c-e, normal)[axis];
  }
  return max(0.0, 0.5 * div);
}

// Contact-edge impingement shear stress [Pa]. The viscous estimate uses the
// half-voxel gradient next to the wall; dx screens the turning-line
// singularity. A baseline turbulent skin-friction term covers inertial
// impingement at high tangential speed (Cheng, Sun & Gordillo 2022).
fn wall_shear_tau_pa(u_t: f32, rho: f32, mu_eff: f32, dx: f32) -> f32 {
  let d = max(dx, 1.0e-6);
  let visc = mu_eff * u_t / max(0.5 * d, 1.0e-6);
  let inertial = rho * 0.005 * u_t * u_t;
  return max(visc, inertial);
}

// Edge foam birth hazard [s^-1] from relative tangential shear and normal
// impact at an obstacle or closed domain wall. edge_shear_threshold and the
// velocities are m/s; edge_affinity and proximity are dimensionless.
fn edge_foam_rate_s(
  trapped_air_rate: f32,
  edge_affinity: f32,
  edge_shear_threshold: f32,
  u_t: f32,
  u_n: f32,
  proximity: f32,
  rho: f32,
  mu_eff: f32,
  dx: f32
) -> f32 {
  let thr = max(edge_shear_threshold, 0.05);
  let shear_excess = clamp((u_t - edge_shear_threshold) / thr, 0.0, 2.0);
  let impact_excess = clamp((u_n - edge_shear_threshold) / thr, 0.0, 2.0);
  let tau = max(wall_shear_tau_pa(u_t, rho, mu_eff, dx), 0.0);
  let tau_ref = max(rho * 0.005 * thr * thr, 1.0e-9);
  let stress_gain = 1.0 + min(tau / tau_ref, 1.0);
  let term = clamp(shear_excess * stress_gain + impact_excess, 0.0, 3.0);
  return max(trapped_air_rate, 0.0) * max(edge_affinity, 0.0) * term * clamp(proximity, 0.0, 1.0);
}

struct Fit {
  pic: f32,
  prev: f32,
  row: vec3<f32>,
};

// Weighted affine least squares in voxel units. At a slip wall E[r] is
// nonzero: the raw moment E[ur] would turn constant tangential motion into
// shear. Fit the slope to Cov(u,r), retaining E[u] as the intercept at E[r].
fn gather_face(axis: u32, base: vec3<i32>, frac: vec3<f32>, old: f32, inv_dx: f32) -> Fit {
  let wx = bspline_weights(frac.x);
  let wy = bspline_weights(frac.y);
  let wz = bspline_weights(frac.z);
  var weight = 0.0;
  var first = vec3<f32>(0.0);
  var diag = vec3<f32>(0.0);
  var off = vec3<f32>(0.0);
  var ur = vec3<f32>(0.0);
  var u = 0.0;
  var prev = 0.0;
  for (var k = 0u; k < 27u; k++) {
    let o = vec3<u32>(k % 3u, (k / 3u) % 3u, k / 9u);
    let w = wx[o.x] * wy[o.y] * wz[o.z];
    if (w < 1e-9) { continue; }
    let f = base + vec3<i32>(o);
    let fi = face_index_clamped(f.x, f.y, f.z);
    let snap = grid_vel_prev[fi];
    if ((bitcast<u32>(snap.w) & (1u << axis)) == 0u) { continue; }
    let v = grid_vel[fi][axis];
    if (!finite_f32(v) || !finite_f32(snap[axis])) { continue; }
    let r = vec3<f32>(o) - frac;
    weight += w;
    first += w * r;
    diag += w * r * r;
    off += w * r.yzx * r.zxy;
    u += w * v;
    prev += w * snap[axis];
    ur += (w * v) * r;
  }
  if (weight < 1e-5) { return Fit(old, old, vec3<f32>(0.0)); }
  let mean = first / weight;
  let cov = (ur - u * mean) / weight;
  var row = cov * 4.0;
  if (weight < 0.99999) {
    // Symmetric covariance, off = (yz,zx,xy). Tikhonov floor for
    // corners with a missing dimension; never invert a tiny determinant.
    let a = max(diag / weight - mean * mean, vec3<f32>(0.0)) + vec3<f32>(0.001);
    let b = off / weight - mean.yzx * mean.zxy;
    let x = vec3<f32>(a.x, b.z, b.y);
    let y = vec3<f32>(b.z, a.y, b.x);
    let z = vec3<f32>(b.y, b.x, a.z);
    let adj = mat3x3<f32>(cross(y, z), cross(z, x), cross(x, y));
    let det = dot(x, adj[0]);
    if (det > 1e-6 && weight > 0.05) {
      row = (adj * cov) / det;
    } else {
      row = vec3<f32>(0.0);
    }
  }
  return Fit(u / weight, prev / weight, row * inv_dx);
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

// Sample the same projected MAC B-spline field used for the PIC intercept,
// without refitting affine moments at the two intermediate RK stages.
// All three staggered quadratic supports fit in one 4³ box. The
// trilinear storage is vec4, so fetch each snapshot once for all axes.
fn trace_velocity(x:vec3<f32>,fallback:vec3<f32>)->vec3<f32>{
  let n=params.grid_dims.xyz;
  let d=vec3<f32>(n);
  let center=x-0.5;
  let face=clamp(x,vec3<f32>(0.0),d);
  let bc=clamp(floor(center-0.5),vec3<f32>(0.0),d-3.0);
  let bf=clamp(floor(face-0.5),vec3<f32>(0.0),d-2.0);
  let wx=bspline_weights(center.x-bc.x);
  let wy=bspline_weights(center.y-bc.y);
  let wz=bspline_weights(center.z-bc.z);
  let fx=bspline_weights(face.x-bf.x);
  let fy=bspline_weights(face.y-bf.y);
  let fz=bspline_weights(face.z-bf.z);
  let shift=bf-bc;
  let ax=select(vec4<f32>(fx,0.),vec4<f32>(0.,fx),shift.x>0.);
  let ay=select(vec4<f32>(fy,0.),vec4<f32>(0.,fy),shift.y>0.);
  let az=select(vec4<f32>(fz,0.),vec4<f32>(0.,fz),shift.z>0.);
  let cx=vec4<f32>(wx,0.);
  let cy=vec4<f32>(wy,0.);
  let cz=vec4<f32>(wz,0.);
  var wsum=vec3<f32>();
  var sum=vec3<f32>();
  let base=vec3<u32>(bc);
  for(var k=0u;k<64u;k++){
    let o=vec3<u32>(k&3u,(k>>2u)&3u,k>>4u);
    let w=vec3<f32>(ax[o.x]*cy[o.y]*cz[o.z],cx[o.x]*ay[o.y]*cz[o.z],cx[o.x]*cy[o.y]*az[o.z]);
    if(all(w<vec3<f32>(1e-9))){continue;}
    let q=base+o;
    let i=q.x+(n.x+1u)*(q.y+(n.y+1u)*q.z);
    let valid=vec3<u32>(bitcast<u32>(grid_vel_prev[i].w))&vec3<u32>(1u,2u,4u);
    let weight=select(vec3<f32>(0.),w,(valid!=vec3<u32>(0u))&(w>=vec3<f32>(1e-9)));
    sum+=weight*grid_vel[i].xyz;
    wsum+=weight;
  }
  return select(fallback,sum/max(wsum,vec3<f32>(1e-5)),wsum>=vec3<f32>(1e-5));
}

fn rk3_chord(x: vec3<f32>, k1: vec3<f32>, h: f32) -> vec3<f32> {
  let k2 = trace_velocity(x + (0.5*h)*k1, k1);
  let k3 = trace_velocity(x + h*(2.0*k2 - k1), k2);
  return (k1 + 4.0*k2 + k3) / 6.0;
}

@compute @workgroup_size(128)
fn g2p_advect(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let pid = gid.x + gid.y * ng.x * 128u;
  let nx = i32(params.grid_dims.x);
  let ny = i32(params.grid_dims.y);
  let nz = i32(params.grid_dims.z);
  if (nx < 2 || ny < 2 || nz < 2) {
    return;
  }

  let particle_count = min(params.grid_dims.w, u32(arrayLength(&particles)));
  if (pid >= particle_count) {
    return;
  }

  var p = particles[pid];
  let flags_in = bitcast<u32>(p.c2_flags.w);
  if ((flags_in & 1u) == 0u) {
    return;
  }
  var flags = flags_in;
  let v6 = (params.bounds_flags.x & (1u << 10u)) != 0u;
  let isolated = v6 && (flags_in & FLAG_ISOLATED) != 0u;

  let dx = max(params.domain_min_dx.w, 1.0e-9);
  let inv_dx = grid_inv_dx();
  let dt = max(params.gravity_dt.w, 0.0);
  let domain_min = params.domain_min_dx.xyz;
  let domain_max = params.domain_max_inv_dx.xyz;

  var pos = select(0.5 * (domain_min + domain_max), p.pos_mass.xyz, finite_v3(p.pos_mass.xyz));
  var vel = select(vec3<f32>(0.0), p.vel_vol.xyz, finite_v3(p.vel_vol.xyz));

  // ---- Adjoint Staggered MAC 3x3x3 B-spline Gather ----
  let rel = world_to_grid(pos);

  let dims_c = vec3<f32>(f32(nx), f32(ny), f32(nz));
  let gp_c = rel - vec3<f32>(0.5);
  let max_base_c = max(dims_c - vec3<f32>(3.0), vec3<f32>(0.0));
  let base_cf = clamp(floor(gp_c - vec3<f32>(0.5)), vec3<f32>(0.0), max_base_c);
  let base_c = vec3<i32>(base_cf);
  let frac_c = gp_c - base_cf;
  let dims_f = vec3<f32>(f32(nx + 1), f32(ny + 1), f32(nz + 1));
  let gp_f = clamp(rel, vec3<f32>(0.0), dims_f - vec3<f32>(1.0));
  let max_base_f = max(dims_f - vec3<f32>(3.0), vec3<f32>(0.0));
  let base_ff = clamp(floor(gp_f - vec3<f32>(0.5)), vec3<f32>(0.0), max_base_f);
  let base_f = vec3<i32>(base_ff);
  let frac_f = gp_f - base_ff;
  let u = gather_face(0u, vec3<i32>(base_f.x, base_c.y, base_c.z), vec3<f32>(frac_f.x, frac_c.y, frac_c.z), vel.x, inv_dx);
  let v = gather_face(1u, vec3<i32>(base_c.x, base_f.y, base_c.z), vec3<f32>(frac_c.x, frac_f.y, frac_c.z), vel.y, inv_dx);
  let w = gather_face(2u, vec3<i32>(base_c.x, base_c.y, base_f.z), vec3<f32>(frac_c.x, frac_c.y, frac_f.z), vel.z, inv_dx);
  let v_pic = vec3<f32>(u.pic, v.pic, w.pic);
  let v_prev = vec3<f32>(u.prev, v.prev, w.prev);
  var affine = mat3x3<f32>(u.row,v.row,w.row);
  if (v6) {
    affine = bound_affine(u.row,v.row,w.row,dt);
    if (isolated) { affine = mat3x3<f32>(); }
  }
  let c_row0 = affine[0];
  let c_row1 = affine[1];
  let c_row2 = affine[2];

  // ---- APIC / FLIP Blend ----
  let flip = clamp(params.rheology.z, 0.0, 1.0);
  let v_flip = vel + (v_pic - v_prev);
  var v_new = mix(v_pic, v_flip, flip);
  if (isolated) {
    v_new = vel + params.gravity_dt.xyz * dt;
    // With air coupling enabled a detached parcel sees the same quadratic
    // drag as spray. Use its own volume and mass, not the carrier density.
    if (((AERATION && params.whitewater_cfg.w > 0.0) || dot(params.force_field.xyz,params.force_field.xyz)>0.0) && params.whitewater_cfg.z > 0.0 && p.vel_vol.w > 0.0) {
      let radius = max(pow(p.vel_vol.w * (3.0 / (4.0 * 3.14159265)), 1.0/3.0), 1e-5);
      let rho = max(p.pos_mass.w / p.vel_vol.w, 1.0);
      let slip = v_new - params.force_field.xyz;
      let k = 1.2 * params.whitewater_cfg.z / (rho * radius);
      v_new = params.force_field.xyz + slip / (1.0 + k * dt * length(slip));
    }
  }
  if (!finite_v3(v_new)) {
    v_new = vec3<f32>(0.0);
  }

  let max_speed = max(params.rheology.w, 0.0);
  if (max_speed > 1.0e-6) {
    let spd = length(v_new);
    if (spd > max_speed) {
      atomicAdd(&counters[4], 1u);
      v_new *= max_speed / spd;
    }
  }

  let pre_contact = v_new;

  // Surface/interface fields are shared by the legacy spray test and the foam
  // births below. Cell mass is 1 in liquid and near 0 in air.
  let c = vec3<i32>(floor(rel));
  var mass = 1.0;
  var air = 1.0;
  if (AERATION && params.whitewater_cfg.w > 0.0) {
    mass = liquid_mass(c);
    air = min(min(liquid_mass(c + vec3<i32>(1, 0, 0)), liquid_mass(c - vec3<i32>(1, 0, 0))),
                min(min(liquid_mass(c + vec3<i32>(0, 1, 0)), liquid_mass(c - vec3<i32>(0, 1, 0))),
                    min(liquid_mass(c + vec3<i32>(0, 0, 1)), liquid_mass(c - vec3<i32>(0, 0, 1)))));
  }
  let legacy_surface = air < 0.24 && mass < 0.98;
  let near_air_gate = clamp((0.24 - air) / 0.24, 0.0, 1.0);

  // Foam parameter unpacking. Units match foam_a/foam_b comments above.
  let foam_enabled = AERATION && params.whitewater_cfg.w > 0.0 && params.foam_b.w > 0.0 && near_air_gate > 0.0;
  let trapped_air_rate = max(params.foam_a.x, 0.0);
  let crest_threshold = max(params.foam_a.y, 0.0);
  let edge_affinity = max(params.foam_a.z, 0.0);
  let edge_shear_threshold = max(params.foam_a.w, 0.0);
  let vorticity_threshold = max(params.foam_b.x, 0.0);
  let rho_phys = max(params.fluid_phys.x, 1.0e-6);
  let mu_eff = max(params.fluid_phys.z, 0.0);
  let sigma = max(params.fluid_phys.w, 1.0e-6);

  // At a closed domain face the pressure kick has already removed part of
  // the incoming normal momentum. Account for that impulse (not the speed
  // along a slip wall) in the Coulomb friction budget at impact.
  let end_mask = params.bounds_flags.x;
  let contact_band = 1.75 * dx;
  let mu = params.adhesion_a.z * params.adhesion_b.w;
  var edge_wall_rate_raw_s = 0.0;
  for (var a = 0u; a < 3u; a++) {
    let upper = domain_max[a] - pos[a] < pos[a] - domain_min[a];
    let bit = select(1u, 2u, upper) << (2u * a);
    let d = select(pos[a] - domain_min[a], domain_max[a] - pos[a], upper);
    if (d < contact_band && (end_mask & bit) != 0u) {
      let n = vec3<f32>(vec3<u32>(0u, 1u, 2u) == vec3<u32>(a)) * select(1.0, -1.0, upper);
      let vn = dot(v_new, n);
      let impulse = max(min(vn, 0.0) - dot(vel, n), 0.0);
      let rel_t = v_new - vn * n;
      let coverage = clamp((contact_band - d) / (0.75 * dx), 0.0, 1.0);
      let wall_u_t = length(rel_t);
      if (foam_enabled) {
        let rate_here = edge_foam_rate_s(
          trapped_air_rate, edge_affinity, edge_shear_threshold,
          wall_u_t, max(-dot(vel,n), 0.0), coverage, rho_phys, mu_eff, dx
        );
        edge_wall_rate_raw_s = max(edge_wall_rate_raw_s, rate_here);
      }
      // Unresolved rough-wall shear stress scales as rho C_f |u|u.
      // Integrate the quadratic term implicitly across the contact band;
      // no wall work in the bulk or when friction is zero.
      let sliding = max(0.0, 1.0 - coverage * mu * impulse / max(wall_u_t, 1e-6));
      let drag = coverage * 0.20 * mu * wall_u_t * dt * inv_dx;
      v_new -= rel_t * (1.0 - sliding / (1.0 + drag));
    }
  }

  // Obstacle contact-edge relative shear/impact hazard and tangential slip.
  let sdf_now = sample_sdf_world(pos);
  let obs_vel_now = sample_obsvel_world(pos);
  var edge_obs_rate_raw_s = 0.0;
  // Do not nucleate wall foam on the opposite side of an unresolved
  // plate. The shared analytic sweep below the velocity kick owns motion.
  if (foam_enabled && sdf_now < contact_band && sdf_now >= 0.0) {
    let n_obs = sdf_normal_world(pos);
    let rel_obs = v_new - obs_vel_now;
    let vn_obs = dot(rel_obs, n_obs);
    let vt_obs = rel_obs - n_obs * vn_obs;
    let obs_u_t = length(vt_obs);
    let obs_u_n = max(-dot(vel-obs_vel_now,n_obs), 0.0);
    let coverage_obs = clamp((contact_band - max(sdf_now, 0.0)) / (0.75 * dx), 0.0, 1.0);
    edge_obs_rate_raw_s = edge_foam_rate_s(
        trapped_air_rate, edge_affinity, edge_shear_threshold,
        obs_u_t, obs_u_n, coverage_obs, rho_phys, mu_eff, dx
      );
  }

  // ---- Substep-Invariant Time-Rate Wall Adhesion & Per-Collider Sticky ABI ----
  let dom_adh = max(params.adhesion_a.x, 0.0);
  let dom_fric = clamp(params.adhesion_a.z, 0.0, 100.0);
  let wm = sample_wall_mat_world(pos, dom_adh, dom_fric);

  var wetness = clamp(p.c0_wet.w, 0.0, 1.0);
  let detach_vel = max(params.adhesion_a.w, 0.0);
  let adhesion_band = max(params.adhesion_b.y, 0.0) * dx;
  var stuck = false;

  if (wm.sticky && wm.adhesion > 1.0e-6 && adhesion_band > 1.0e-9 && sdf_now < adhesion_band) {
    let band_t = clamp(1.0 - max(sdf_now, 0.0) / adhesion_band, 0.0, 1.0);
    let n_wall = sdf_normal_world(pos);
    let v_rel = v_new - obs_vel_now;
    let vn = dot(v_rel, n_wall);
    let vt = v_rel - n_wall * vn;

    // Continuous time-rate viscous wall drag: exp(-k * dt) -> invariant to substep count!
    let k_drag = (1.5 + 4.0 * wm.friction) * min(wm.adhesion * 0.12, 6.0) * band_t;
    let drag_factor = exp(-k_drag * dt);
    v_new = v_new - vt * (1.0 - drag_factor);

    // Normal grip below detach_vel (time-rate exponential)
    let k_norm = min(wm.adhesion * 0.5, 25.0) * band_t;
    let norm_hold = 1.0 - exp(-k_norm * dt);
    if (vn < 0.0) {
      v_new = v_new - n_wall * vn * norm_hold;
    } else if (detach_vel > 1.0e-5 && vn < detach_vel) {
      let hold = norm_hold * exp(-vn / detach_vel);
      v_new = v_new - n_wall * vn * hold;
    }

    // Time-rate wetting accumulation
    wetness = clamp(wetness + (4.0 * band_t) * dt, 0.0, 1.0);

    if (length(v_new - obs_vel_now) < detach_vel) {
      let stick_hold = 1.0 - exp(-min(wm.adhesion * 0.6, 30.0) * band_t * dt);
      v_new = mix(v_new, obs_vel_now, stick_hold);
      stuck = true;
    }
  } else {
    wetness = clamp(wetness * exp(-0.8 * dt), 0.0, 1.0);
  }

  // Count distinct stuck particles on the final substep of the frame (bit 16 of bounds_flags.y)
  let is_last_substep = (params.bounds_flags.y & 65536u) != 0u;
  if (stuck && is_last_substep) {
    atomicAdd(&counters[7], 1u);
  }

  // Mark birth candidates on actual liquid/air support. A moving solid
  // nearby is neither necessary nor sufficient, nor is a uniform boost.
  // Every channel is a hazard rate in s^-1 integrated with *dt into the
  // particle-local 16-bit phase, so the rate is independent of CFL substeps
  // and follows Morton reordering.
  let phase_prev = (flags >> FLAG_PHASE_SHIFT) & FLAG_PHASE_MASK;
  var phase = select(phase_prev, hash_u32(pid + params.bounds_flags.z * 2891336453u) & 65535u, p.c1_age.w == 0.0);
  // Mask the legacy accumulator explicitly along with spawn/metadata bits.
  flags &= FLAG_ALIVE | FLAG_STUCK | FLAG_TEMP_BITS;
  if (isolated) { flags |= FLAG_ISOLATED; }

  let speed = length(v_new);

  // ---- Legacy spray hazard ----
  var spray_rate_s = 0.0;
  if (AERATION && params.whitewater_cfg.w > 0.0 && speed > params.whitewater_cfg.x) {
    let strain = 0.25 * dx * sqrt(dot(c_row0, c_row0) + dot(c_row1, c_row1) + dot(c_row2, c_row2));
    let kick = length(v_pic - v_prev - params.gravity_dt.xyz * dt);
    let crest = max(strain, kick);
    let threshold = max(params.whitewater_cfg.y, 0.001);
    let weber = params.fluid_phys.x * crest * crest * dx / max(1e-6, params.fluid_phys.w);
    if (legacy_surface && crest > threshold && weber > 12.0) {
      spray_rate_s = min(12.0, 3.0 * (crest / threshold - 1.0));
    }
  }

  // ---- Aerodynamic stripping [s^-1] ----
  // A free jet has no crest and feels no impact, yet above a gas Weber
  // number of a few tens the air tears drops off its surface. The slip is
  // measured against the wind, on the scale of a cell.
  var shear_rate_s = 0.0;
  if (AERATION && AIR_SHEAR_RATE > 0.0 && params.whitewater_cfg.w > 0.0 && legacy_surface) {
    let slip = v_new - params.force_field.xyz;
    let weber_air = 1.2 * dot(slip, slip) * dx / max(1e-6, params.fluid_phys.w);
    shear_rate_s = AIR_SHEAR_RATE * smoothstep(AIR_SHEAR_WEBER, 4.0 * AIR_SHEAR_WEBER, weber_air);
  }

  // ---- Foam hazards [s^-1], gated by whitewater and bubble_radius_mm (foam_b.w). ----
  var trapped_rate_s = 0.0;
  var crest_rate_s = 0.0;
  var vort_rate_s = 0.0;
  var edge_rate_s = 0.0;
  if (foam_enabled) {
    // MAC approximation of Ihmsen et al. (CGI 2012): relative motion
    // and kinetic gate, not speed in the world frame. A uniform falling
    // sheet must not entrain air until it impacts or folds.
    let grad_norm = sqrt(dot(c_row0,c_row0)+dot(c_row1,c_row1)+dot(c_row2,c_row2));
    let impact = length(v_pic-v_prev-params.gravity_dt.xyz*dt);
    let disturbance = max(0.35*dx*grad_norm, impact);
    let energy = smoothstep(0.12,0.65,disturbance);
    let convergence = clamp(-(c_row0.x+c_row1.y+c_row2.z)/max(grad_norm,1.0),0.0,1.0);
    trapped_rate_s = trapped_air_rate * energy * max(convergence,smoothstep(0.2,1.0,impact)) * near_air_gate;

    // 2) Weber curvature crest: convex interface curvature (kappa*dx) plus
    // capillary Weber number based on the local radius of curvature.
    let normal = surface_normal(c, vec3<f32>(0.0));
    let curvature_dx = free_surface_curvature_dx(c, normal);
    let curvature_radius_m = min(dx / max(curvature_dx, 1.0e-3), 2.0 * dx);
    let crest_weber = rho_phys * disturbance * disturbance * curvature_radius_m / sigma;
    let crest_excess = clamp((curvature_dx - crest_threshold) / max(crest_threshold, 1.0e-3), 0.0, 1.0);
    let weber_gate = smoothstep(12.0, 48.0, crest_weber);
    crest_rate_s = trapped_air_rate * crest_excess * weber_gate * near_air_gate;

    // 3) Vorticity magnitude from the APIC velocity-gradient rows (s^-1).
    let omega = vec3<f32>(c_row2.y - c_row1.z, c_row0.z - c_row2.x, c_row1.x - c_row0.y);
    let vorticity = length(omega);
    let vort_scale = max(vorticity_threshold, 1.0);
    let vort_excess = clamp((vorticity - vorticity_threshold) / vort_scale, 0.0, 1.0);
    vort_rate_s = trapped_air_rate * energy * vort_excess * near_air_gate;

    // 4) Obstacle + closed-domain-wall relative shear/impact edge births.
    edge_rate_s = max(edge_wall_rate_raw_s, edge_obs_rate_raw_s) * near_air_gate;
    if (v6) {
      // Combine the three Whitewater Source channels by maximum: a
      // rotating impact crest must not count three times. Rates in SI.
      let facing = dot(normal,v_new) >= 0.70710678*max(1e-6,speed);
      let bend = select(0.0,clamp((curvature_dx*inv_dx-8.0)/2.0,0.0,1.0),facing);
      let accel = select(0.0,clamp((impact/max(dt,1e-6)-30.0)/30.0,0.0,1.0),params.bounds_flags.z>0u);
      let curl = clamp((vorticity-20.0)/20.0,0.0,1.0);
      let mechanical = max(bend,max(accel,curl))*clamp((speed-2.0)/2.0,0.0,1.0);
      let production = trapped_air_rate*mechanical*near_air_gate;
      // Keep the relative-energy channel for plunging entrainment below
      // the speed gate (standing hydraulic jumps and opposing currents).
      let impact_rate = max(trapped_rate_s, production);
      let dominant = max(impact_rate, max(crest_rate_s, vort_rate_s));
      // Split a single hazard between mechanisms, retaining the wet
      // impact / exposed crest classification without summing peaks.
      let scale = dominant / max(impact_rate + crest_rate_s + vort_rate_s, 1e-6);
      trapped_rate_s = impact_rate * scale;
      crest_rate_s *= scale;
      vort_rate_s *= scale;
    }
  }

  // Rates are per occupied cell; splitting its particles must not
  // multiply the number of bubbles or saturate the secondary pool.
  let share = min(1.0,p.vel_vol.w*inv_dx*inv_dx*inv_dx);
  trapped_rate_s *= share;
  crest_rate_s *= share;
  vort_rate_s *= share;
  edge_rate_s *= share;
  shear_rate_s *= share;
  // Exsolution, independent of mechanical air entrainment. Use the
  // gas-facing fraction in the direction of buoyancy; a side wall or
  // bottom with a sparse particle stencil is not a free surface.
  var gas_rate_s = 0.0;
  if (AERATION && NUCLEATION>0.0 && params.foam_b.w>0.0) {
    let up = -params.gravity_dt.xyz/max(1e-6,length(params.gravity_dt.xyz));
    let above = liquid_mass(c+vec3<i32>(round(up*1.5)));
    let below = liquid_mass(c-vec3<i32>(round(up*1.5)));
    let exposed = smoothstep(0.28,0.82,below-above);
    // Interior nuclei are much rarer than outgassing at low pressure.
    let dissolved = 0.008*smoothstep(0.72,0.95,mass);
    gas_rate_s = share*NUCLEATION*(exposed+dissolved);
  }
  let ballistic_rate_s = spray_rate_s + shear_rate_s;
  let sum_rate_s = ballistic_rate_s + trapped_rate_s + crest_rate_s + vort_rate_s + edge_rate_s + gas_rate_s;
  let total_rate_s = min(sum_rate_s, select(64.0,1.0/max(dt,1e-6),v6 && foam_enabled));
  var wants_spawn = false;
  var spawn_kind = KIND_SPRAY;
  var spawn_edge = false;
  if (AERATION && !isolated && total_rate_s > 0.0) {
    phase += u32(clamp(round(total_rate_s * dt * 65536.0), 0.0, 4.0e9));
    if (phase >= 65536u && sum_rate_s > 0.0) {
      wants_spawn = true;
      // Mark the event proportionally to the competing per-second hazards.
      let mark_seed = hash_u32(pid ^ (params.bounds_flags.z * 2891336453u) ^ (phase * 747796405u));
      let mark = f32(mark_seed & 65535u) * (1.0 / 65536.0);
      let pick = mark * sum_rate_s;
      if (pick >= sum_rate_s-gas_rate_s && gas_rate_s>0.0) {
        spawn_kind=select(KIND_FOAM,KIND_BUBBLE,mass>0.72);
      } else if (pick >= ballistic_rate_s) {
        spawn_edge = pick >= sum_rate_s - gas_rate_s - edge_rate_s;
        let entrained = !spawn_edge && pick >= ballistic_rate_s + crest_rate_s && mass > 0.52;
        spawn_kind = select(KIND_FOAM, KIND_BUBBLE, entrained);
      } else if (pick >= spray_rate_s) {
        spawn_kind = KIND_STRIPPED;
      }
    }
  }
  flags |= (phase & FLAG_PHASE_MASK) << FLAG_PHASE_SHIFT;
  flags &= ~((FLAG_KIND_MASK << FLAG_KIND_SHIFT) | FLAG_EDGE_BIT);
  if (wants_spawn) {
    flags |= FLAG_SPAWN | ((spawn_kind & FLAG_KIND_MASK) << FLAG_KIND_SHIFT);
    if (spawn_edge) {
      flags |= FLAG_EDGE_BIT;
    }
  }
  flags = select(flags & ~FLAG_STUCK, flags | FLAG_STUCK, stuck);

  // Keep the V5 per-component bound only on the legacy path.
  let c_lim = vec3<f32>(select(200.0, 6.0 / max(dt, 1e-9), v6));
  p.pos_mass = vec4<f32>(pos, p.pos_mass.w);
  p.vel_vol = vec4<f32>(v_new, p.vel_vol.w);
  p.c0_wet = vec4<f32>(clamp(c_row0, -c_lim, c_lim), clamp(wetness, 0.0, 1.0));
  p.c1_age = vec4<f32>(clamp(c_row1, -c_lim, c_lim), max(p.c1_age.w, 0.0) + dt);
  p.c2_flags = vec4<f32>(clamp(c_row2, -c_lim, c_lim), bitcast<f32>(flags));
  if ((PHASES && params.densities.x > 0.0) && particles[pid].c1_age.w < 0.0) {
    p.c1_age.w = particles[pid].c1_age.w;
  }
  // G2P determines momentum. Only the position follows the RK3 chord,
  // with the particle-local wall slip/adhesion correction applied once.
  var transport = v_new;
  if (v6 && !isolated) {
    let chord = rk3_chord(rel, v_pic, dt*inv_dx) + (v_new - pre_contact);
    if (finite_v3(chord)) {
      transport = chord * min(1.0, max_speed / max(length(chord),1e-9));
    }
  }

  // No rigid sweep, birth records or exchange pairs need the old
  // position in a bare single-phase domain. Avoid a second 80-byte pass.
  if (!AERATION && !PHASES && (params.bounds_flags.x&256u)!=0u) {
    let margin=select(dx,0.648969*pow(max(0.0,p.vel_vol.w),1.0/3.0),isolated);
    let b=domain_boundary(pos+transport*dt,v_new,margin,0.0,params.domain_min_dx.xyz,
                          params.domain_max_inv_dx.xyz,params.bounds_flags.x);
    p.pos_mass=vec4<f32>(b.pos,p.pos_mass.w);
    var velocity=b.vel;
    let magnitude=length(velocity);
    if(magnitude>max_speed){
      atomicAdd(&counters[4],1u);
      velocity*=max_speed/magnitude;
    }
    p.vel_vol=vec4<f32>(velocity,p.vel_vol.w);
    if (!b.live){p.c2_flags.w=0.0;}
    if(params.witness_min.w>0.0 && all(b.pos>=params.witness_min.xyz) && all(b.pos<=params.witness_max.xyz)){
      atomicAdd(&counters[1],1u);
    }
    atomicMax(&counters[6],u32(length(velocity)*4096.0));
  } else if (v6) {
    // 8 summary + 16 band words precede the shared-drift scratch.
    let j = 24u + 3u*pid;
    atomicStore(&counters[j], bitcast<u32>(transport.x));
    atomicStore(&counters[j+1u], bitcast<u32>(transport.y));
    atomicStore(&counters[j+2u], bitcast<u32>(transport.z));
  }
  particles[pid] = p;
}

// Optional tail of the fixed-point MAC buffer: pair election
// and the three non-carrier partial volumes (carrier is the remainder).
fn material_offset(fi: u32) -> u32 {
  let d = params.grid_dims.xyz + vec3<u32>(1u);
  return 8u * d.x * d.y * d.z + 4u * fi;
}


// Material is represented by four integer populations summing to 1023.
// Exchange a single pair of species per encounter. The same integer flux
// debits one record and credits its partner: no independent dye rounding.
fn populations(age: f32) -> vec4<u32> {
  let bits = select(0u,bitcast<u32>(age)-0x80800000u,age<0.0);
  let n = vec3<u32>(bits,bits>>10u,bits>>20u)&vec3<u32>(1023u);
  return vec4<u32>(1023u-n.x-n.y-n.z,n);
}
fn set_composition(p: GpuParticle, n: vec4<u32>, momentum: vec3<f32>) -> GpuParticle {
  var out = p;
  let bits = n.y | (n.z<<10u) | (n.w<<20u);
  out.c1_age.w = select(params.gravity_dt.w, bitcast<f32>(0x80800000u+bits), bits!=0u);
  out.pos_mass.w = p.vel_vol.w * (dot(vec4<f32>(n),params.densities)/1023.0);
  out.vel_vol = vec4<f32>(momentum/max(out.pos_mass.w,1e-30),p.vel_vol.w);
  return out;
}

// Rotate the perfect matching over the six signed axes. Each invocation
// owns both records exclusively; no locks, atomics or particle scratch.
@compute @workgroup_size(128)
fn exchange_pairs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x+gid.y*ng.x*128u;
  let d = params.grid_dims.xyz;
  if (i>=d.x*d.y*d.z) {return;}
  let q = vec3<u32>(i%d.x,(i/d.x)%d.y,i/(d.x*d.y));
  let tick = 31u*params.bounds_flags.z+(params.bounds_flags.y&65535u);
  let axis = tick%3u;
  if ((q[axis]&1u)!=((tick/3u)&1u) || q[axis]+1u>=d[axis]) { return; }
  let f = d+vec3<u32>(1u);
  let a = q.x+f.x*(q.y+f.y*q.z);
  let b = a+vec3<u32>(1u,f.x,f.x*f.y)[axis];
  let key_a = u32(grid_fixed[material_offset(a)]);
  let key_b = u32(grid_fixed[material_offset(b)]);
  if (key_a==0u || key_b==0u) {return;}
  let mask = (tick*2654435769u)&0x3fffffffu;
  let ia = (key_a-1u)^mask;
  let ib = (key_b-1u)^mask;
  let pa = particles[ia];
  let pb = particles[ib];
  if (pa.c1_age.w>=0.0 && pb.c1_age.w>=0.0) {return;}
  let na = populations(pa.c1_age.w);
  let nb = populations(pb.c1_age.w);
  if (all(na==nb)) {return;}
  if ((params.bounds_flags.x&256u)==0u) {
    let left=grid_obs_sdf[i];
    let right=grid_obs_sdf[i+select(select(d.x,d.x*d.y,axis==2u),1u,axis==0u)];
    if (min(left.w,right.w)<=1.25*params.domain_min_dx.w &&
        aperture(left,right,axis,params.domain_max_inv_dx.w)==0.0){return;}
  }
  let va = pa.vel_vol.w;
  let vb = pb.vel_vol.w;
  // Reduce the volume ratio to integer lots (common PPC and split ratios).
  // An incommensurate pair waits rather than creating a partial quantum.
  var sa = 1u;
  var sb = 1u;
  if (va!=vb) {
    for (;sa<=32u;sa++) {
      sb = u32(round(f32(sa)*va/vb));
      if (sb>0u && f32(sa)*va==f32(sb)*vb) {break;}
    }
    if (sa>32u || sb>1023u) {return;}
  }
  let delta = vec4<i32>(na)-vec4<i32>(nb);
  var src=0u;
  var dst=0u;
  for (var j=1u;j<4u;j++) {
    if (delta[j]>delta[src]) {src=j;}
    if (delta[j]<delta[dst]) {dst=j;}
  }
  let rate = 0.5*(params.mixing[src]+params.mixing[dst]);
  let n = f32(min(delta[src],-delta[dst]))/f32(sa+sb);
  let random = f32(hash_u32(ia ^ ib*7919u ^ tick*81371u)&65535u)/65536.0;
  let units = min(min(na[src]/sa,nb[dst]/sb),u32(n*(1.0-exp(-rate*params.gravity_dt.w*4.0))+random));
  if (units==0u) {return;}
  // FXC cannot write dynamically indexed vector lanes. Debit and credit
  // the same integer lots with one-hot masks instead.
  let lanes = vec4<u32>(0u,1u,2u,3u);
  let source = vec4<u32>(lanes==vec4<u32>(src));
  let dest = vec4<u32>(lanes==vec4<u32>(dst));
  let ca = na-source*(units*sa)+dest*(units*sa);
  let cb = nb-dest*(units*sb)+source*(units*sb);
  // Each transferred species carries its donor velocity.
  let impulse = (pa.vel_vol.xyz*params.densities[src]-pb.vel_vol.xyz*params.densities[dst])
                *(va*f32(units*sa)/1023.0);
  particles[ia]=set_composition(pa,ca,pa.vel_vol.xyz*pa.pos_mass.w-impulse);
  particles[ib]=set_composition(pb,cb,pb.vel_vol.xyz*pb.pos_mass.w+impulse);
}
