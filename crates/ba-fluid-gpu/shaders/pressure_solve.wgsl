// =============================================================================
// pressure_solve.wgsl (V3 — Algebraically Compatible Staggered MAC Projection)
//
// Standalone WGSL 1.0 compute shader shared by Liquids (MAC staggered) and
// Gas/Smoke/Fire (collocated).
//
// Modes (params.grid_dims.w):
//   0 = Liquid free-surface MAC staggered grid:
//         grid_vel has face dimensions (nx+1, ny+1, nz+1).
//         D_mac(u) = ((u[i+1]-u[i]) + (v[j+1]-v[j]) + (w[k+1]-w[k])) / dx
//         G_mac(p) on face i between (i-1) and (i) = (p[i] - p[i-1]) / dx
//         => D_mac * G_mac === L_7pt IDENTICALLY!
//         4-cell longitudinal wave converges to < 1e-5 residual divergence!
//   1 = Gas all-fluid collocated grid (grid_vel has dimensions nx*ny*nz).
//   2 = All-fluid MAC staggered grid (same exact D_mac * G_mac === L_7pt
//       operator as mode 0 without free-surface air classification; used for
//       closed/periodic interior wave verification and all-fluid solves).
//
// Reference MAC and gas passes, all @workgroup_size(128):
//   1) compute_divergence
//   2) pressure_sor_red
//   3) pressure_sor_black
//   4) subtract_pressure_gradient (gas) or subtract_liquid_pressure_gradient (MAC)
// Liquid: assemble_tiles, size_tiles, solve_tiles, subtract_liquid_pressure_gradient.
// =============================================================================

struct PressureParams {
  grid_dims: vec4<u32>,   // nx, ny, nz, mode (0=liquid MAC, 1=gas collocated, 2=all-fluid MAC)
  domain_dx: vec4<f32>,   // dx, inv_dx, dt, rest_density
  solver: vec4<f32>,      // sor_omega, max_speed, expansion_scale, min_phase_rest_density (0 = single phase)
  flags: vec4<u32>,       // open mask, parity (0/1) or V6 pass (2/3), warm start, tile iterations or V6 sigma bits
};

@group(0) @binding(0) var<uniform> params: PressureParams;
@group(0) @binding(1) var<storage, read_write> grid_vel: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> grid_pressure: array<f32>;
@group(0) @binding(3) var<storage, read_write> grid_div: array<f32>;
@group(0) @binding(4) var<storage, read> grid_obs_sdf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> grid_obs_vel: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> frozen_source: array<f32>;
// Cell-centered, frozen at normalization. Only V6 mixtures read this buffer.
@group(0) @binding(10) var<storage, read> cell_sigma: array<f32>;

// Below 1/8 of a rest cell the B-spline halo is not a pressure cell.
// Leave the velocity valid for APIC; pressure is atmospheric on these faces.
const AIR_EPS: f32 = 0.125;
const P_CLAMP_LO: f32 = -1.0e7;
const P_CLAMP_HI: f32 = 1.0e7;
const WARM_DAMP: f32 = 0.85;
const MIN_DENSITY: f32 = 1e-6;

const BMASK_OPEN_X: u32 = 1u;
const BMASK_OPEN_Y: u32 = 2u;
const BMASK_OPEN_Z: u32 = 4u;
const BMASK_OPEN_XH: u32 = 8u;
const BMASK_OPEN_YH: u32 = 16u;
const BMASK_OPEN_ZH: u32 = 32u;

struct Dims {
  nx: u32,
  ny: u32,
  nz: u32,
  nxy: u32,
  count: u32,
  fx: u32,
  fy: u32,
  fz: u32,
  fxy: u32,
  fcount: u32,
  mode: u32,
};

fn get_dims() -> Dims {
  var d: Dims;
  d.nx = max(params.grid_dims.x, 1u);
  d.ny = max(params.grid_dims.y, 1u);
  d.nz = max(params.grid_dims.z, 1u);
  d.nxy = d.nx * d.ny;
  d.count = d.nxy * d.nz;
  d.fx = d.nx + 1u;
  d.fy = d.ny + 1u;
  d.fz = d.nz + 1u;
  d.fxy = d.fx * d.fy;
  d.fcount = d.fxy * d.fz;
  d.mode = params.grid_dims.w;
  return d;
}

fn is_mac(d: Dims) -> bool {
  return d.mode == 0u || d.mode == 2u;
}

fn cell_idx(x: u32, y: u32, z: u32, d: Dims) -> u32 {
  return x + y * d.nx + z * d.nxy;
}

fn face_idx(x: u32, y: u32, z: u32, d: Dims) -> u32 {
  return x + y * d.fx + z * d.fxy;
}

fn in_bounds(x: i32, y: i32, z: i32, d: Dims) -> bool {
  return x >= 0 && y >= 0 && z >= 0 &&
         x < i32(d.nx) && y < i32(d.ny) && z < i32(d.nz);
}

fn is_solid(cidx: u32) -> bool {
  return grid_obs_sdf[cidx].w <= 0.0;
}

fn pressure_scale_density() -> f32 {
  if (params.solver.w > 0.0) {
    return max(params.solver.w, MIN_DENSITY);
  }
  return params.domain_dx.w;
}

fn cell_source_mac(x: u32, y: u32, z: u32, d: Dims) -> vec2<f32> {
  // Binding 6: liquid uses the immutable viscosity RHS (w = occupancy),
  // gas uses scalar expansion. The gradient pass writes grid_vel in place!
  // When mixing, w is bitcast<f32>(pack2x16float(vec2(occupancy, density))).
  let raw = frozen_source[4u * face_idx(x, y, z, d) + 3u];
  if (params.solver.w > 0.0) {
    let unpacked = unpack2x16float(bitcast<u32>(raw));
    return vec2<f32>(unpacked.x, max(unpacked.y, MIN_DENSITY));
  }
  return vec2<f32>(raw, max(params.domain_dx.w, MIN_DENSITY));
}

// Keep the original mixed/single-phase classification, but retain the
// sub-threshold B-spline occupancy when locating the interface.
fn air_iso() -> f32 {
  return select(AIR_EPS, 0.15, params.solver.w > 0.0);
}

fn cell_mass_mac(x: u32, y: u32, z: u32, d: Dims) -> f32 {
  return cell_source_mac(x, y, z, d).x;
}

fn cell_density_mac(x: u32, y: u32, z: u32, d: Dims) -> f32 {
  return cell_source_mac(x, y, z, d).y;
}

// Harmonic inverse face density scaled by the minimum phase rest density.
// The scale keeps weights <= 1 and matches the stencil, RHS and gradient.
fn pressure_weight_air(rho_self: f32) -> f32 {
  if (params.solver.w <= 0.0) { return 1.0; }
  let rho_min = max(params.solver.w, MIN_DENSITY);
  return round(1023.0*min(rho_min / max(rho_self, MIN_DENSITY), 1.0))/1023.0;
}

fn pressure_weight_pair(rho_self: f32, rho_nb: f32) -> f32 {
  if (params.solver.w <= 0.0) { return 1.0; }
  let rho_min = max(params.solver.w, MIN_DENSITY);
  let a = max(rho_self, MIN_DENSITY);
  let b = max(rho_nb, MIN_DENSITY);
  return round(1023.0*min(0.5 * rho_min * (1.0 / a + 1.0 / b), 1.0))/1023.0;
}

// Linear zero crossing of phi = iso - occupancy, measured from liquid.
// Only the divergence multiplies this by beta; no UNORM packing of 1/theta.
fn gfm_mobility(liquid: vec2<f32>, air_mass: f32) -> f32 {
  let theta = clamp((liquid.x - air_iso()) / (liquid.x - air_mass), 0.1, 1.0);
  return pressure_weight_air(liquid.y) / theta;
}

fn surface_color(c: vec3<i32>, d: Dims, center: f32) -> f32 {
  let q = vec3<u32>(clamp(c, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(1)));
  if (is_solid(cell_idx(q.x, q.y, q.z, d))) { return center; }
  return clamp(cell_mass_mac(q.x, q.y, q.z, d), 0.0, 1.0);
}

fn mixed_derivative(c: vec3<i32>, a: vec3<i32>, b: vec3<i32>, d: Dims, center: f32) -> f32 {
  return 0.25 * ((surface_color(c + a + b, d, center) - surface_color(c + a - b, d, center))
               - (surface_color(c - a + b, d, center) - surface_color(c - a - b, d, center)));
}

// Integrate each column of a 3x3 tangent stencil along the dominant
// normal. A height function recovers both the azimuthal and axial terms
// of a corrugated cylinder: the two oppose each other for kR < 1.
// A thin sheet, a corner or a second interface can invalidate the column;
// keep the local level-set curvature when the axial samples don't bracket
// one consistently oriented transition. All lengths here are in cells.
fn height_curvature(c: vec3<i32>, d: Dims, center: f32, grad: vec3<f32>, fallback: f32) -> f32 {
  let a = abs(grad);
  var w = vec3<i32>(0,0,1);
  if (a.x > max(a.y,a.z)) { w = vec3<i32>(1,0,0); }
  else if (a.y > a.z) { w = vec3<i32>(0,1,0); }
  var u = w.zxy;
  var v = w.yzx;
  // Walk from liquid to air, with the same orientation for all nine sites.
  if (dot(grad, vec3<f32>(w)) > 0.0) { w = -w; }
  // At steep cuts an axis-aligned column one voxel off center can miss
  // the liquid core entirely. Rotate the normal and one tangent by 45
  // degrees using the nearest orthogonal lattice directions.
  let gw = abs(dot(grad, vec3<f32>(w)));
  let gu = dot(grad, vec3<f32>(u));
  let gv = dot(grad, vec3<f32>(v));
  var extent = 3;
  if (max(abs(gu), abs(gv)) > 0.41421356*gw) {
    if (abs(gu) > abs(gv)) {
      let side = i32(sign(gu))*u;
      u = w+side;
      w -= side;
    } else {
      let side = i32(sign(gv))*v;
      v = w+side;
      w -= side;
    }
    extent = 2;
  }
  var h = 0.0;
  var left = 0.0;
  var right = 0.0;
  var back = 0.0;
  var front = 0.0;
  var mixed = 0.0;
  // Centre first, then four axial and four diagonal tangent sites.
  // Keep scalar accumulators: no indexed private arrays on FXC.
  for (var j = 0; j < 9; j++) {
    var q = c;
    if (j == 1) { q += u; }
    if (j == 2) { q -= u; }
    if (j == 3) { q += v; }
    if (j == 4) { q -= v; }
    if (j == 5) { q += u+v; }
    if (j == 6) { q -= u+v; }
    if (j == 7) { q += u-v; }
    if (j == 8) { q += v-u; }
    let bottom = surface_color(q-extent*w,d,center);
    // A full column starts in saturated liquid. Reject re-entry at both
    // half fill and the pressure halo, including on the four diagonals.
    if (bottom < 0.95) { return fallback; }
    var column = bottom;
    var last = bottom;
    for (var t = 1-extent; t <= extent; t++) {
      let color = surface_color(q+t*w,d,center);
      if ((last <= 0.5 && color > 0.5) || (last <= air_iso() && color > air_iso())) { return fallback; }
      last = color;
      column += color;
    }
    if (last > air_iso()) { return fallback; }
    if (j == 0) { h = column; }
    else if (j == 1) { right = column; }
    else if (j == 2) { left = column; }
    else if (j == 3) { front = column; }
    else if (j == 4) { back = column; }
    else { mixed += select(-column,column,j<7); }
  }
  let dw = length(vec3<f32>(w));
  let du = length(vec3<f32>(u));
  let dv = length(vec3<f32>(v));
  let hu = 0.5*(right-left)*dw/du;
  let hv = 0.5*(front-back)*dw/dv;
  let huu = (right+left-2.0*h)*dw/(du*du);
  let hvv = (front+back-2.0*h)*dw/(dv*dv);
  mixed *= dw/(du*dv);
  let metric = 1.0+hu*hu+hv*hv;
  return -(huu*(1.0+hv*hv)+hvv*(1.0+hu*hu)-0.5*hu*hv*mixed)/(metric*sqrt(metric));
}

// Liquid-side curvature of the frozen color field C. For outward n=-grad C/|grad C|,
// div(n) = (n^T H(C) n - trace H(C)) / |grad C|. Use grid units until
// the final clamp; a convex drop has positive pressure. The identical sample
// is used in the RHS and in every gradient crossing this cell's interface.
fn surface_pressure(c: vec3<i32>, mass: f32, d: Dims) -> f32 {
  if (params.flags.y != 2u) { return 0.0; }
  var sigma = bitcast<f32>(params.flags.w);
  if (params.solver.w > 0.0) {
    sigma = cell_sigma[cell_idx(u32(c.x), u32(c.y), u32(c.z), d)];
  }
  if (sigma <= 0.0) { return 0.0; }
  let x = vec3<i32>(1, 0, 0);
  let y = vec3<i32>(0, 1, 0);
  let z = vec3<i32>(0, 0, 1);
  let center = clamp(mass, 0.0, 1.0);
  let hi = vec3<f32>(surface_color(c + x, d, center),
                     surface_color(c + y, d, center),
                     surface_color(c + z, d, center));
  let lo = vec3<f32>(surface_color(c - x, d, center),
                     surface_color(c - y, d, center),
                     surface_color(c - z, d, center));
  let g = 0.5 * (hi - lo);
  let h = (hi - vec3<f32>(center)) + (lo - vec3<f32>(center));
  let trace = h.x + h.y + h.z;
  // At an unresolved extremum the normal is undefined; use the sign of
  // the Laplacian with the same one-voxel curvature bound.
  var k = -sign(trace);
  let g2 = dot(g, g);
  if (g2 > 1e-10) {
    let cross_terms = vec3<f32>(mixed_derivative(c, x, y, d, center),
                                mixed_derivative(c, y, z, d, center),
                                mixed_derivative(c, z, x, d, center));
    let normal_second = (dot(g * g, h) + 2.0 * dot(g * g.yzx, cross_terms)) / g2;
    k = (normal_second - trace) * inverseSqrt(g2);
  }
  k = height_curvature(c,d,center,g,k);
  return sigma * params.domain_dx.y * clamp(k, -1.0, 1.0);
}

fn is_air_coord(x: u32, y: u32, z: u32, d: Dims) -> bool {
  if (d.mode == 0u) {
    return cell_mass_mac(x, y, z, d) <= air_iso();
  }
  return false;
}

fn face_open_low(axis: u32) -> bool {
  let mask = params.flags.x;
  if (axis == 0u) { return (mask & BMASK_OPEN_X) != 0u; }
  if (axis == 1u) { return (mask & BMASK_OPEN_Y) != 0u; }
  return (mask & BMASK_OPEN_Z) != 0u;
}

fn face_open_high(axis: u32) -> bool {
  let mask = params.flags.x;
  if (axis == 0u) { return (mask & BMASK_OPEN_XH) != 0u; }
  if (axis == 1u) { return (mask & BMASK_OPEN_YH) != 0u; }
  return (mask & BMASK_OPEN_ZH) != 0u;
}

fn obs_face_vel(cidx: u32, axis: u32) -> f32 {
  let ov = grid_obs_vel[cidx];
  if (axis == 0u) { return ov.x; }
  if (axis == 1u) { return ov.y; }
  return ov.z;
}

fn vel_comp(v: vec4<f32>, axis: u32) -> f32 {
  if (axis == 0u) { return v.x; }
  if (axis == 1u) { return v.y; }
  return v.z;
}

// ---------------------------------------------------------------------------
// Pressure neighbour sampling (EXACT match across divergence, SOR, gradient)
// ---------------------------------------------------------------------------
struct Pnb {
  value: f32,
  weight: f32,
  contributes: bool,
};

fn sample_p_nb(
  x: i32, y: i32, z: i32,
  d: Dims,
  axis: u32,
  high_side: bool,
  self_density: f32,
) -> Pnb {
  var s: Pnb;
  if (!in_bounds(x, y, z, d)) {
    let open = select(face_open_low(axis), face_open_high(axis), high_side);
    s.value = 0.0;
    s.weight = select(0.0, pressure_weight_air(self_density), open);
    s.contributes = open;
    return s;
  }
  let ux = u32(x);
  let uy = u32(y);
  let uz = u32(z);
  let nidx = cell_idx(ux, uy, uz, d);
  if (is_solid(nidx)) {
    s.value = 0.0;
    s.weight = 0.0;
    s.contributes = false;
    return s;
  }
  if (is_air_coord(ux, uy, uz, d)) {
    s.value = 0.0;
    s.weight = pressure_weight_air(self_density);
    s.contributes = true;
    return s;
  }
  s.value = grid_pressure[nidx];
  s.weight = 1.0;
  if (params.solver.w > 0.0) { s.weight = pressure_weight_pair(self_density, cell_density_mac(ux, uy, uz, d)); }
  s.contributes = true;
  return s;
}

// Read-only variant for gas collocated gradient pass.
fn sample_p_nb_ro(
  x: i32, y: i32, z: i32,
  d: Dims,
  axis: u32,
  high_side: bool,
) -> Pnb {
  var s: Pnb;
  if (!in_bounds(x, y, z, d)) {
    let open = select(face_open_low(axis), face_open_high(axis), high_side);
    s.value = 0.0;
    s.contributes = open;
    return s;
  }
  let nidx = cell_idx(u32(x), u32(y), u32(z), d);
  if (is_solid(nidx)) {
    s.value = 0.0;
    s.contributes = false;
    return s;
  }
  s.value = grid_pressure[nidx];
  s.contributes = true;
  return s;
}

// MAC face velocity for cell (ix, iy, iz) on the side toward (nx_i, ny_i, nz_i).
// Face index is (fx_i, fy_i, fz_i). If the neighbour is a solid cell or closed
// domain boundary, returns the exact prescribed wall normal velocity so
// compute_divergence and subtract_pressure_gradient agree identically.
fn sample_mac_face_vel(
  fx_i: u32, fy_i: u32, fz_i: u32,
  nb_x: i32, nb_y: i32, nb_z: i32,
  d: Dims,
  axis: u32,
  high_side: bool,
) -> f32 {
  if (!in_bounds(nb_x, nb_y, nb_z, d)) {
    let open = select(face_open_low(axis), face_open_high(axis), high_side);
    if (!open) {
      return 0.0;
    }
    return vel_comp(grid_vel[face_idx(fx_i, fy_i, fz_i, d)], axis);
  }
  let nidx = cell_idx(u32(nb_x), u32(nb_y), u32(nb_z), d);
  if (is_solid(nidx)) {
    return obs_face_vel(nidx, axis);
  }
  return vel_comp(grid_vel[face_idx(fx_i, fy_i, fz_i, d)], axis);
}

// Gas collocated face velocity helper (mode == 1u).
fn sample_collocated_vel(
  cidx: u32,
  x: i32, y: i32, z: i32,
  d: Dims,
  axis: u32,
  high_side: bool,
) -> f32 {
  if (!in_bounds(x, y, z, d)) {
    let open = select(face_open_low(axis), face_open_high(axis), high_side);
    return select(0.0, vel_comp(grid_vel[cidx], axis), open);
  }
  let nidx = cell_idx(u32(x), u32(y), u32(z), d);
  if (is_solid(nidx)) {
    return obs_face_vel(nidx, axis);
  }
  return vel_comp(grid_vel[nidx], axis);
}

// ---------------------------------------------------------------------------
// 1) compute_divergence
// ---------------------------------------------------------------------------
@compute @workgroup_size(128)
fn compute_divergence(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let d = get_dims();
  let cidx = gid.x + gid.y * (nwg.x * 128u);
  if (cidx >= d.count) {
    return;
  }

  let ux = cidx % d.nx;
  let uy = (cidx / d.nx) % d.ny;
  let uz = cidx / d.nxy;

  if (d.mode == 0u && cell_mass_mac(ux, uy, uz, d) <= air_iso()) {
    grid_div[cidx] = 0.0;
    grid_pressure[cidx] = 0.0;
    return;
  }

  if (is_solid(cidx)) {
    grid_div[cidx] = 0.0;
    grid_pressure[cidx] = 0.0;
    return;
  }

  if (params.flags.z == 0u) {
    grid_pressure[cidx] = 0.0;
  } else {
    grid_pressure[cidx] = clamp(grid_pressure[cidx] * WARM_DAMP, P_CLAMP_LO, P_CLAMP_HI);
  }

  let ix = i32(ux);
  let iy = i32(uy);
  let iz = i32(uz);
  let inv_dx = params.domain_dx.y;
  let expansion_scale = params.solver.z;

  var div: f32 = 0.0;

  if (is_mac(d)) {
    // Exact staggered MAC divergence: (u[i+1]-u[i] + v[j+1]-v[j] + w[k+1]-w[k]) / dx
    let u_m = sample_mac_face_vel(ux,      uy,      uz,      ix - 1, iy,     iz,     d, 0u, false);
    let u_p = sample_mac_face_vel(ux + 1u, uy,      uz,      ix + 1, iy,     iz,     d, 0u, true);
    let v_m = sample_mac_face_vel(ux,      uy,      uz,      ix,     iy - 1, iz,     d, 1u, false);
    let v_p = sample_mac_face_vel(ux,      uy + 1u, uz,      ix,     iy + 1, iz,     d, 1u, true);
    let w_m = sample_mac_face_vel(ux,      uy,      uz,      ix,     iy,     iz - 1, d, 2u, false);
    let w_p = sample_mac_face_vel(ux,      uy,      uz + 1u, ix,     iy,     iz + 1, d, 2u, true);

    div = ((u_p - u_m) + (v_p - v_m) + (w_p - w_m)) * inv_dx;

    // Relax compression over a physical time, not a fraction *per substep*.
    // Apply only in the supported interior; an air-facing parcel has no
    // information about what fraction of the voxel is liquid.
    if (d.mode == 0u && expansion_scale > 0.0) {
      let m = cell_mass_mac(ux, uy, uz, d);
      if (m > 1.08) {
        var interior = true;
        for (var axis = 0u; axis < 3u; axis++) {
          let e = vec3<i32>(vec3<u32>(0u, 1u, 2u) == vec3<u32>(axis));
          for (var sign = -1; sign <= 1; sign += 2) {
            let c = vec3<i32>(ix, iy, iz) + sign * e;
            if (in_bounds(c.x, c.y, c.z, d)) {
              let q = vec3<u32>(c);
              if (!is_solid(cell_idx(q.x, q.y, q.z, d)) && is_air_coord(q.x, q.y, q.z, d)) {
                interior = false;
              }
            }
          }
        }
        if (interior) { div -= min((m - 1.08) * expansion_scale, 8.0); }
      }
    }
  } else {
    // Gas collocated mode (mode == 1u)
    let vx_p = sample_collocated_vel(cidx, ix + 1, iy, iz, d, 0u, true);
    let vx_m = sample_collocated_vel(cidx, ix - 1, iy, iz, d, 0u, false);
    let vy_p = sample_collocated_vel(cidx, ix, iy + 1, iz, d, 1u, true);
    let vy_m = sample_collocated_vel(cidx, ix, iy - 1, iz, d, 1u, false);
    let vz_p = sample_collocated_vel(cidx, ix, iy, iz + 1, d, 2u, true);
    let vz_m = sample_collocated_vel(cidx, ix, iy, iz - 1, d, 2u, false);
    div = (vx_p - vx_m + vy_p - vy_m + vz_p - vz_m) * (0.5 * inv_dx);
    div = div - frozen_source[cidx] * expansion_scale;
  }

  grid_div[cidx] = div;
}

// ---------------------------------------------------------------------------
// 2 & 3) Red-Black SOR Poisson solve: (sum_nb p_nb - diag * p_self)/dx^2 = rhs
// ---------------------------------------------------------------------------
fn sor_update(cidx: u32, ux: u32, uy: u32, uz: u32, d: Dims) {
  if (is_solid(cidx)) {
    grid_pressure[cidx] = 0.0;
    return;
  }
  if (is_air_coord(ux, uy, uz, d)) {
    grid_pressure[cidx] = 0.0;
    return;
  }

  let ix = i32(ux);
  let iy = i32(uy);
  let iz = i32(uz);

  let p_self = grid_pressure[cidx];
  let dx = params.domain_dx.x;
  let omega = params.solver.x;
  let dt = params.domain_dx.z;
  let scale_density = pressure_scale_density();
  var self_density = 0.0;
  if (params.solver.w > 0.0) { self_density = cell_density_mac(ux, uy, uz, d); }

  var rhs = 0.0;
  if (dt > 0.0) {
    rhs = grid_div[cidx] * scale_density / dt;
  }

  var sum_p = 0.0;
  var diag = 0.0;

  var s = sample_p_nb(ix - 1, iy, iz, d, 0u, false, self_density);
  sum_p = sum_p + s.weight * s.value;
  diag = diag + select(0.0, s.weight, s.contributes);

  s = sample_p_nb(ix + 1, iy, iz, d, 0u, true, self_density);
  sum_p = sum_p + s.weight * s.value;
  diag = diag + select(0.0, s.weight, s.contributes);

  s = sample_p_nb(ix, iy - 1, iz, d, 1u, false, self_density);
  sum_p = sum_p + s.weight * s.value;
  diag = diag + select(0.0, s.weight, s.contributes);

  s = sample_p_nb(ix, iy + 1, iz, d, 1u, true, self_density);
  sum_p = sum_p + s.weight * s.value;
  diag = diag + select(0.0, s.weight, s.contributes);

  s = sample_p_nb(ix, iy, iz - 1, d, 2u, false, self_density);
  sum_p = sum_p + s.weight * s.value;
  diag = diag + select(0.0, s.weight, s.contributes);

  s = sample_p_nb(ix, iy, iz + 1, d, 2u, true, self_density);
  sum_p = sum_p + s.weight * s.value;
  diag = diag + select(0.0, s.weight, s.contributes);

  let diagonal_invalid = select((diag < 0.5), (diag <= 0.0), params.solver.w > 0.0);
  if (diagonal_invalid) {
    grid_pressure[cidx] = 0.0;
    return;
  }

  let p_new = clamp((sum_p - rhs * dx * dx) / diag, P_CLAMP_LO, P_CLAMP_HI);
  let p_mixed = clamp(mix(p_self, p_new, omega), P_CLAMP_LO, P_CLAMP_HI);
  grid_pressure[cidx] = p_mixed;
}

@compute @workgroup_size(128)
fn pressure_sor_red(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let d = get_dims();
  let cidx = gid.x + gid.y * (nwg.x * 128u);
  if (cidx >= d.count) {
    return;
  }
  let ux = cidx % d.nx;
  let uy = (cidx / d.nx) % d.ny;
  let uz = cidx / d.nxy;
  if (d.mode == 0u && cell_mass_mac(ux, uy, uz, d) <= air_iso()) {
    return;
  }
  if (((ux + uy + uz) & 1u) != 0u) {
    return;
  }
  sor_update(cidx, ux, uy, uz, d);
}

@compute @workgroup_size(128)
fn pressure_sor_black(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let d = get_dims();
  let cidx = gid.x + gid.y * (nwg.x * 128u);
  if (cidx >= d.count) {
    return;
  }
  let ux = cidx % d.nx;
  let uy = (cidx / d.nx) % d.ny;
  let uz = cidx / d.nxy;
  if (d.mode == 0u && cell_mass_mac(ux, uy, uz, d) <= air_iso()) {
    return;
  }
  if (((ux + uy + uz) & 1u) != 1u) {
    return;
  }
  sor_update(cidx, ux, uy, uz, d);
}

// ---------------------------------------------------------------------------
// 4) Pressure gradient
//    * MAC mode (0 or 2): dispatched over face-cells (nx+1)*(ny+1)*(nz+1).
//      Updates u, v, w face velocities with exact (p_hi - p_lo) / dx,
//      achieving D_mac * G_mac === L_7pt identically!
//    * Gas mode (1): collocated central difference over nx*ny*nz cells.
// ---------------------------------------------------------------------------
fn mac_face_update(
  lo_x: i32, lo_y: i32, lo_z: i32,
  hi_x: i32, hi_y: i32, hi_z: i32,
  u_old: f32,
  d: Dims,
  axis: u32,
  scale_inv_dx: f32,
) -> f32 {
  let lo_in = in_bounds(lo_x, lo_y, lo_z, d);
  let hi_in = in_bounds(hi_x, hi_y, hi_z, d);

  if (!lo_in && !hi_in) {
    return 0.0;
  }

  // Domain boundary faces
  if (!lo_in) {
    if (!face_open_low(axis)) {
      return 0.0; // closed low wall: exact Neumann 0 flux
    }
    let hi_ci = cell_idx(u32(hi_x), u32(hi_y), u32(hi_z), d);
    if (is_solid(hi_ci)) {
      return obs_face_vel(hi_ci, axis);
    }
    if (d.mode == 0u && cell_mass_mac(u32(hi_x), u32(hi_y), u32(hi_z), d) <= air_iso()) {
      return u_old;
    }
    if (params.solver.w > 0.0) {
      let w = pressure_weight_air(cell_density_mac(u32(hi_x), u32(hi_y), u32(hi_z), d));
      return u_old - (grid_pressure[hi_ci] - 0.0) * scale_inv_dx * w;
    }
    return u_old - (grid_pressure[hi_ci] - 0.0) * scale_inv_dx;
  }

  if (!hi_in) {
    if (!face_open_high(axis)) {
      return 0.0; // closed high wall: exact Neumann 0 flux
    }
    let lo_ci = cell_idx(u32(lo_x), u32(lo_y), u32(lo_z), d);
    if (is_solid(lo_ci)) {
      return obs_face_vel(lo_ci, axis);
    }
    if (d.mode == 0u && cell_mass_mac(u32(lo_x), u32(lo_y), u32(lo_z), d) <= air_iso()) {
      return u_old;
    }
    if (params.solver.w > 0.0) {
      let w = pressure_weight_air(cell_density_mac(u32(lo_x), u32(lo_y), u32(lo_z), d));
      return u_old - (0.0 - grid_pressure[lo_ci]) * scale_inv_dx * w;
    }
    return u_old - (0.0 - grid_pressure[lo_ci]) * scale_inv_dx;
  }

  // Interior face between two in-bounds cells
  let lo_ci = cell_idx(u32(lo_x), u32(lo_y), u32(lo_z), d);
  let hi_ci = cell_idx(u32(hi_x), u32(hi_y), u32(hi_z), d);

  let lo_solid = is_solid(lo_ci);
  let hi_solid = is_solid(hi_ci);
  if (lo_solid && hi_solid) {
    return 0.5 * (obs_face_vel(lo_ci, axis) + obs_face_vel(hi_ci, axis));
  }
  if (lo_solid) {
    return obs_face_vel(lo_ci, axis);
  }
  if (hi_solid) {
    return obs_face_vel(hi_ci, axis);
  }

  let lo = vec3<i32>(lo_x, lo_y, lo_z);
  let hi = vec3<i32>(hi_x, hi_y, hi_z);
  let cut = cut_face(lo, hi, axis, d);
  if (cut.area == 0.0) { return cut.wall; }
  var left = vec2<f32>();
  var right = vec2<f32>();
  if (d.mode == 0u || params.solver.w > 0.0) {
    left = cell_source_mac(u32(lo_x), u32(lo_y), u32(lo_z), d);
    right = cell_source_mac(u32(hi_x), u32(hi_y), u32(hi_z), d);
  }
  let lo_air = d.mode == 0u && left.x <= air_iso();
  let hi_air = d.mode == 0u && right.x <= air_iso();
  if (lo_air && hi_air) { return u_old; }

  if (params.flags.y >= 2u && (lo_air || hi_air)) {
    let c = select(lo, hi, lo_air);
    let liquid = select(left, right, lo_air);
    let w = gfm_mobility(liquid, select(right.x, left.x, lo_air));
    let dp = grid_pressure[select(lo_ci, hi_ci, lo_air)] - surface_pressure(c, liquid.x, d);
    return u_old - select(-dp, dp, lo_air) * scale_inv_dx * w;
  }

  let p_lo = select(grid_pressure[lo_ci], 0.0, lo_air);
  let p_hi = select(grid_pressure[hi_ci], 0.0, hi_air);
  if (params.solver.w > 0.0) {
    var w = 1.0;
    if (lo_air) {
      w = pressure_weight_air(right.y);
    } else if (hi_air) {
      w = pressure_weight_air(left.y);
    } else {
      w = pressure_weight_pair(left.y, right.y);
    }
    // Cut areas have already been rounded to 8 bits. Apply exactly
    // the assembled conductance divided by the geometric flux area.
    if (min(grid_obs_sdf[lo_ci].w,grid_obs_sdf[hi_ci].w) <= 1.25*params.domain_dx.x) {
      let area = cut.area;
      if (area>0.0) { w=round(1023.0*area*w)/(1023.0*area); }
    }
    return u_old - (p_hi - p_lo) * scale_inv_dx * w;
  }
  return u_old - (p_hi - p_lo) * scale_inv_dx;
}

fn gas_grad_component(
  ix: i32, iy: i32, iz: i32,
  d: Dims,
  p_self: f32,
  axis: u32,
) -> f32 {
  let inv_dx = params.domain_dx.y;
  var px = ix; var py = iy; var pz = iz;
  var mx = ix; var my = iy; var mz = iz;
  if (axis == 0u) { px = ix + 1; mx = ix - 1; }
  else if (axis == 1u) { py = iy + 1; my = iy - 1; }
  else { pz = iz + 1; mz = iz - 1; }

  let sp = sample_p_nb_ro(px, py, pz, d, axis, true);
  let sm = sample_p_nb_ro(mx, my, mz, d, axis, false);
  if (sp.contributes && sm.contributes) {
    return (sp.value - sm.value) * (0.5 * inv_dx);
  }
  if (sp.contributes) { return (sp.value - p_self) * inv_dx; }
  if (sm.contributes) { return (p_self - sm.value) * inv_dx; }
  return 0.0;
}

fn gas_enforce_face_bc(
  ix: i32, iy: i32, iz: i32,
  d: Dims,
  axis: u32,
  vel: f32,
) -> f32 {
  var v = vel;
  var px = ix; var py = iy; var pz = iz;
  var mx = ix; var my = iy; var mz = iz;
  if (axis == 0u) { px = ix + 1; mx = ix - 1; }
  else if (axis == 1u) { py = iy + 1; my = iy - 1; }
  else { pz = iz + 1; mz = iz - 1; }

  if (!in_bounds(mx, my, mz, d)) {
    if (!face_open_low(axis)) { v = max(v, 0.0); }
  } else {
    let nidx = cell_idx(u32(mx), u32(my), u32(mz), d);
    if (is_solid(nidx)) {
      let ov = obs_face_vel(nidx, axis);
      if (v < ov) { v = ov; }
    }
  }
  if (!in_bounds(px, py, pz, d)) {
    if (!face_open_high(axis)) { v = min(v, 0.0); }
  } else {
    let nidx = cell_idx(u32(px), u32(py), u32(pz), d);
    if (is_solid(nidx)) {
      let ov = obs_face_vel(nidx, axis);
      if (v > ov) { v = ov; }
    }
  }
  return v;
}

// Separate entry points keep the liquid-only sigma buffer out of the gas layout.
@compute @workgroup_size(128)
fn subtract_liquid_pressure_gradient(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let d = get_dims();
  let idx = gid.x + gid.y * (nwg.x * 128u);

  let dt = params.domain_dx.z;
  let inv_dx = params.domain_dx.y;
  let max_speed = params.solver.y;

  if (is_mac(d)) {
    if (idx >= d.fcount) {
      return;
    }
    let ux = idx % d.fx;
    let uy = (idx / d.fx) % d.fy;
    let uz = idx / d.fxy;

    let ix = i32(ux);
    let iy = i32(uy);
    let iz = i32(uz);
    let mac_rest_density = max(pressure_scale_density(), MIN_DENSITY);
    let mac_scale = dt / mac_rest_density;
    let scale_inv_dx = mac_scale * inv_dx;

    var v = grid_vel[idx];

    if (uy < d.ny && uz < d.nz) {
      var u_new = mac_face_update(ix - 1, iy, iz, ix, iy, iz, v.x, d, 0u, scale_inv_dx);
      if (max_speed > 0.0) { u_new = clamp(u_new, -max_speed, max_speed); }
      v.x = u_new;
    }
    if (ux < d.nx && uz < d.nz) {
      var v_new = mac_face_update(ix, iy - 1, iz, ix, iy, iz, v.y, d, 1u, scale_inv_dx);
      if (max_speed > 0.0) { v_new = clamp(v_new, -max_speed, max_speed); }
      v.y = v_new;
    }
    if (ux < d.nx && uy < d.ny) {
      var w_new = mac_face_update(ix, iy, iz - 1, ix, iy, iz, v.z, d, 2u, scale_inv_dx);
      if (max_speed > 0.0) { w_new = clamp(w_new, -max_speed, max_speed); }
      v.z = w_new;
    }

    grid_vel[idx] = v;
  }
}

@compute @workgroup_size(128)
fn subtract_pressure_gradient(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  // Gas collocated mode (mode == 1u)
  let d = get_dims();
  let idx = gid.x + gid.y * (nwg.x * 128u);
  let gas_scale = params.domain_dx.z / max(params.domain_dx.w, MIN_DENSITY);
  let max_speed = params.solver.y;
  if (idx >= d.count) {
    return;
  }
  if (is_solid(idx)) {
    return;
  }
  let ix = i32(idx % d.nx);
  let iy = i32((idx / d.nx) % d.ny);
  let iz = i32(idx / d.nxy);

  let p_self = grid_pressure[idx];
  let gpx = gas_grad_component(ix, iy, iz, d, p_self, 0u);
  let gpy = gas_grad_component(ix, iy, iz, d, p_self, 1u);
  let gpz = gas_grad_component(ix, iy, iz, d, p_self, 2u);

  var v = grid_vel[idx];
  var vx = gas_enforce_face_bc(ix, iy, iz, d, 0u, v.x - gpx * gas_scale);
  var vy = gas_enforce_face_bc(ix, iy, iz, d, 1u, v.y - gpy * gas_scale);
  var vz = gas_enforce_face_bc(ix, iy, iz, d, 2u, v.z - gpz * gas_scale);

  let spd2 = vx * vx + vy * vy + vz * vz;
  if (max_speed > 0.0 && spd2 > max_speed * max_speed) {
    let inv = max_speed / sqrt(max(spd2, 1e-20));
    vx = vx * inv;
    vy = vy * inv;
    vz = vz * inv;
  }

  v.x = vx;
  v.y = vy;
  v.z = vz;
  grid_vel[idx] = v;
}

// ---------------------------------------------------------------------------
// Liquid cut-cell operator. A lane owns one even/odd pair of an 8³ tile.
// Coefficients are assembled once per substep, not once per SOR iteration.
// Each tile colour is a separate dispatch. Only face-neighbour halos (the
// OTHER colour) may be read; edge/corner tiles can be writing concurrently.
// ---------------------------------------------------------------------------
@group(0) @binding(7) var<storage, read_write> stencil: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> tiles: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> tile_args: array<u32>;

var<workgroup> any_liquid: atomic<u32>;
var<workgroup> tile_pressure: array<f32, 1000>; // 8^3 interior + one-cell apron

struct Face {
  area: f32,
  wall: f32,
};

fn cut_face(lo: vec3<i32>, hi: vec3<i32>, axis: u32, d: Dims) -> Face {
  if (lo[axis] < 0) { return Face(select(0.0, 1.0, face_open_low(axis)), 0.0); }
  if (hi[axis] >= i32(params.grid_dims[axis])) { return Face(select(0.0, 1.0, face_open_high(axis)), 0.0); }
  let l = cell_idx(u32(lo.x), u32(lo.y), u32(lo.z), d);
  let h = cell_idx(u32(hi.x), u32(hi.y), u32(hi.z), d);
  let a = grid_obs_sdf[l];
  let b = grid_obs_sdf[h];
  if (min(a.w, b.w) > 1.25 * params.domain_dx.x) { return Face(1.0, 0.0); }
  let lower = a.w <= b.w;
  let wall = grid_obs_vel[select(h, l, lower)][axis];
  let area = aperture(a, b, axis, params.domain_dx.y);
  return Face(projection_aperture(area, params.flags.y >= 2u), wall);
}

fn pack_weights(w: vec3<f32>) -> u32 {
  if (params.solver.w==0.0) {return pack4x8unorm(vec4<f32>(w,0.0));}
  let n=vec3<u32>(round(w*1023.0));
  return n.x|(n.y<<10u)|(n.z<<20u);
}
fn unpack_weights(bits:u32) -> vec3<f32> {
  if (params.solver.w==0.0) {return unpack4x8unorm(bits).xyz;}
  return vec3<f32>(vec3<u32>(bits,bits>>10u,bits>>20u)&vec3<u32>(1023u))/1023.0;
}

// Only liquid-liquid links belong in the V6 off-diagonal. Open-domain
// faces remain at ambient pressure one dx away, without a Laplace jump.
struct PressureLink {
  packed_weight: f32,
  outlet: f32,
  surface: f32,
};

fn pressure_link(nb: vec3<i32>, area: f32, liquid: vec2<f32>, d: Dims) -> PressureLink {
  if (area == 0.0) { return PressureLink(0.0, 0.0, 0.0); }
  let v6 = params.flags.y >= 2u;
  if (!in_bounds(nb.x, nb.y, nb.z, d)) {
    let w = area * pressure_weight_air(liquid.y);
    return PressureLink(select(w, 0.0, v6), w, 0.0);
  }
  let q = vec3<u32>(nb);
  let other = cell_source_mac(q.x, q.y, q.z, d);
  if (other.x <= air_iso()) {
    if (v6) { return PressureLink(0.0, 0.0, area * gfm_mobility(liquid, other.x)); }
    let w = area * pressure_weight_air(liquid.y);
    return PressureLink(w, 0.0, w);
  }
  return PressureLink(area * pressure_weight_pair(liquid.y, other.y), 0.0, 0.0);
}

fn assemble_cell(q: vec3<u32>, d: Dims) {
  if (any(q >= params.grid_dims.xyz)) { return; }
  let i = cell_idx(q.x, q.y, q.z, d);
  let liquid = cell_source_mac(q.x, q.y, q.z, d);
  let mass = liquid.x;
  if (mass <= air_iso() || is_solid(i)) {
    grid_pressure[i] = 0.0;
    stencil[i] = vec4<u32>(0u);
    return;
  }
  atomicStore(&any_liquid, 1u);
  let c = vec3<i32>(q);
  let fi = face_idx(q.x, q.y, q.z, d);
  let mixing = params.solver.w > 0.0;
  let v6 = params.flags.y >= 2u;
  let scale_density = pressure_scale_density();
  var minus = vec3<f32>();
  var plus = vec3<f32>();
  var div = 0.0;
  var surface = 0.0;
  var outlet = 0.0;
  var area_diagonal = 0.0;
  for (var axis = 0u; axis < 3u; axis++) {
    let e = vec3<i32>(vec3<u32>(0u, 1u, 2u) == vec3<u32>(axis));
    let eu = vec3<u32>(e);
    let low = cut_face(c - e, c, axis, d);
    let high = cut_face(c, c + e, axis, d);
    let upper = q + eu;
    let left = pressure_link(c - e, low.area, liquid, d);
    let right = pressure_link(c + e, high.area, liquid, d);
    minus[axis] = left.packed_weight;
    plus[axis] = right.packed_weight;
    surface += left.surface + right.surface;
    outlet += left.outlet + right.outlet;
    let fp = face_idx(upper.x, upper.y, upper.z, d);
    // Variational flux through open area plus the swept wall flux on the
    // complement. The pressure gradient acts on fluid velocity, NOT on
    // wall velocity (applying this weight twice would break D*G).
    div += mix(high.wall, grid_vel[fp][axis], high.area) - mix(low.wall, grid_vel[fi][axis], low.area);
    area_diagonal += low.area + high.area;
  }
  // Implicit density projection: drive the supported interior back toward
  // rest over a physical time scale. A dead band ignores sampling noise.
  let interior = surface + outlet == 0.0;
  // Reproject onto the same target after viscosity: the second solve
  // corrects the residual, it must not undo the first solve's expansion.
  if (interior) {
    let error = mass - clamp(mass, 0.92, 1.08);
    div -= params.domain_dx.x * clamp(error * params.solver.z, -3.0, 8.0);
  }
  // Use the stored coefficients for the diagonal as well, so the
  // quantized operator preserves the constant-pressure null space.
  if (mixing) {
    minus = round(minus*1023.0)/1023.0;
    plus = round(plus*1023.0)/1023.0;
  }
  var diagonal = dot(minus + plus, vec3<f32>(1.0));
  var inv = 0.0;
  var rhs = div * scale_density * params.domain_dx.x / params.domain_dx.z;
  var packed_minus = pack_weights(minus);
  if (v6) {
    // Keep every nonzero row, even a single tiny aperture: dropping just
    // one endpoint would turn a Neumann link into an artificial anchor.
    diagonal += surface + outlet;
    if (diagonal > 0.0) { inv = 1.0 / diagonal; }
    if (!interior) { packed_minus |= 0x80000000u; }
    // Our solver uses A p = -rhs, so a positive jump reduces stored rhs.
    if (surface > 0.0) { rhs -= surface * surface_pressure(c, mass, d); }
  } else {
    let diagonal_ok = select(diagonal >= 0.1, area_diagonal >= 0.1 && diagonal > 0.0, mixing);
    let diagonal_denom = select(max(diagonal, 0.1), max(diagonal, MIN_DENSITY), mixing);
    inv = select(0.0, 1.0 / diagonal_denom, diagonal_ok);
  }
  stencil[i] = vec4<u32>(packed_minus, pack_weights(plus), bitcast<u32>(inv), bitcast<u32>(rhs));
  let warm = (params.flags.z != 0u || mixing) && params.flags.y != 3u && inv > 0.0;
  grid_pressure[i] = select(0.0, grid_pressure[i] * select(WARM_DAMP, 1.0, mixing), warm);
}

@compute @workgroup_size(4, 8, 8)
fn assemble_tiles(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>) {
  let q = group * 8u + vec3<u32>(lane.x * 2u, lane.yz);
  let d = get_dims();
  assemble_cell(q, d);
  assemble_cell(q + vec3<u32>(1u, 0u, 0u), d);
  workgroupBarrier();
  if (params.flags.y>=2u) {
    if(all(lane==vec3<u32>(0u))){
      let dims=(params.grid_dims.xyz+7u)/8u;
      let id=group.x+dims.x*(group.y+dims.y*group.z);
      atomicStore(&tiles[4u+id],atomicLoad(&any_liquid));
    }
    return;
  }
  if (all(lane == vec3<u32>(0u)) && atomicLoad(&any_liquid) != 0u) {
    let colour = (group.x + group.y + group.z) & 1u;
    let slot = atomicAdd(&tiles[colour], 1u);
    atomicStore(&tiles[4u + 2u * slot + colour], group.x | (group.y << 8u) | (group.z << 16u));
  }
}

// Kept in a distinct bind group: the indirect argument buffer is never
// bound as storage during dispatch_workgroups_indirect.
@compute @workgroup_size(1)
fn size_tiles() {
  for (var colour = 0u; colour < 2u; colour++) {
    let count = atomicExchange(&tiles[colour], 0u);
    atomicStore(&tiles[2u + colour], count);
    let offset = colour * 4u;
    tile_args[offset] = clamp(count, 1u, 65535u);
    tile_args[offset + 1u] = max((count + 65534u) / 65535u, 1u);
    tile_args[offset + 2u] = 1u;
  }
}

fn load_stencil(p: vec3<u32>, d: Dims) -> vec4<u32> {
  if (any(p >= params.grid_dims.xyz)) { return vec4<u32>(0u); }
  return stencil[cell_idx(p.x, p.y, p.z, d)];
}

fn update_local(i: u32, st: vec4<u32>) {
  if (st.z == 0u) { return; }
  let lo = vec3<f32>(tile_pressure[i - 1u], tile_pressure[i - 10u], tile_pressure[i - 100u]);
  let hi = vec3<f32>(tile_pressure[i + 1u], tile_pressure[i + 10u], tile_pressure[i + 100u]);
  let sum = dot(lo, unpack_weights(st.x)) + dot(hi, unpack_weights(st.y));
  let value = (sum - bitcast<f32>(st.w)) * bitcast<f32>(st.z);
  tile_pressure[i] = clamp(mix(tile_pressure[i], value, params.solver.x), P_CLAMP_LO, P_CLAMP_HI);
}

@compute @workgroup_size(4, 8, 8)
fn solve_tiles(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>,
               @builtin(local_invocation_index) lid: u32) {
  let d = get_dims();
  let colour = params.flags.y;
  let slot = group.x + 65535u * group.y;
  let id = atomicLoad(&tiles[min(4u + 2u * slot + colour, arrayLength(&tiles) - 1u)]);
  let valid = slot < atomicLoad(&tiles[2u + colour]);
  let base = select(vec3<u32>(1024u), 8u * (vec3<u32>(id, id >> 8u, id >> 16u) & vec3<u32>(255u)), valid);
  for (var j = lid; j < 1000u; j += 256u) {
    let local = vec3<u32>(j % 10u, (j / 10u) % 10u, j / 100u);
    let e = vec3<u32>(local == vec3<u32>(0u)) + vec3<u32>(local == vec3<u32>(9u));
    let p = base + local - vec3<u32>(1u);
    if (e.x + e.y + e.z <= 1u && all(p < params.grid_dims.xyz)) {
      tile_pressure[j] = grid_pressure[cell_idx(p.x, p.y, p.z, d)];
    }
  }
  let parity = (lane.y + lane.z) & 1u;
  let q = vec3<u32>(lane.x * 2u, lane.yz);
  let a = base + q + vec3<u32>(parity, 0u, 0u);
  let b = base + q + vec3<u32>(1u - parity, 0u, 0u);
  let sa = load_stencil(a, d);
  let sb = load_stencil(b, d);
  let i = 111u + q.x + 10u * q.y + 100u * q.z;
  for (var it = 0u; it < params.flags.w; it++) {
    workgroupBarrier();
    update_local(i + parity, sa);
    workgroupBarrier();
    update_local(i + 1u - parity, sb);
  }
  if (sa.z != 0u) { grid_pressure[cell_idx(a.x, a.y, a.z, d)] = tile_pressure[i + parity]; }
  if (sb.z != 0u) { grid_pressure[cell_idx(b.x, b.y, b.z, d)] = tile_pressure[i + 1u - parity]; }
}
