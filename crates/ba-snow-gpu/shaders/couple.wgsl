// Physically based two-way GPU coupling between ba-fluid-gpu (FLIP/APIC liquid)
// and ba-snow-gpu (Hencky-strain MPM porous snow) at ANY temperature:
//   - Porous infiltration via Calonne et al. (2012) permeability + Vogel/Arrhenius
//     temperature-dependent viscosity + van Genuchten-Mualem (Yamaguchi 2012)
//     capillary suction (unsaturated snow is PERMEABLE, never a solid wall!).
//   - Conservative, zero-atomic, flux-limited 3D finite-volume Darcy-Richards
//     percolation and capillary wicking of pore-liquid mass, enthalpy, and dye.
//   - Unconditionally stable Stefan enthalpy phase change (L_f = 334 kJ/kg):
//     melting (ice -> 0 C meltwater, diluting dye) and refreezing (pore liquid
//     -> refrozen ice glaze crust, closing porosity & sealing infiltration).
//   - Saturation- and cavity-driven exfiltration into inactive FLIP particle
//     slots at the exact pore-liquid temperature (0 CPU round-trips/substep).
//   - Only compiled and dispatched when coupling is enabled (0% overhead off).

struct CoupleParams {
  liq_dims: vec4<u32>,     // lnx, lny, lnz, flags: 1=has_liq, 2=has_impact, 4=has_pore, 8=has_infil
  liq_min_dx: vec4<f32>,   // lmin_x, lmin_y, lmin_z, ldx
  liq_max_rho: vec4<f32>,  // lmax_x, lmax_y, lmax_z, liq_rest_density
  overlap_min: vec4<u32>,  // lo_x, lo_y, lo_z, snow_particle_count
  overlap_size: vec4<u32>, // ox, oy, oz, liq_particle_count
  rates: vec4<f32>,        // momentum_transfer, wet_rate, melt_rate, porosity_drag
  stain_cfg: vec4<f32>,    // stain_r, stain_g, stain_b, stain_absorption
  extra: vec4<f32>,        // stain_wicking, solid_threshold, step_dt, frame_dt
  thermal: vec4<f32>,      // liquid_temp_c, snow_temp_c, thermal_conductance, c_liq_j_per_kg_k
  phys: vec4<f32>,         // mass_unit_kg, inv_mass_unit, mu_ratio_vs_water, dye_strength
  sub: vec4<f32>,          // darcy_dt, stefan_dt, snow_ref_density, rest_pmass_kg
};

struct LiqParticle {
  pos_mass: vec4<f32>,
  vel_vol: vec4<f32>,
  c0_wet: vec4<f32>,
  c1_age: vec4<f32>,
  c2_flags: vec4<f32>,
};

const COUPLE_SDF_FAR: f32 = 1e6;
const RHO_ICE: f32 = 917.0;
const GRAV: f32 = 9.80665;
const L_FUSION: f32 = 334000.0; // J/kg
const C_ICE: f32 = 2100.0;      // J/(kg*K)
const S_SAT: f32 = 0.92;        // Yamaguchi (2012) max saturation (~8% trapped air)
const S_RES: f32 = 0.09;        // Irreducible pendular residual saturation
const PHI_CRIT: f32 = 0.03;     // 3D void percolation threshold
const VG_M: f32 = 0.82;         // van Genuchten m for snow (n ~ 5.5)
const TEMP_SHIFT: u32 = 23u;
const TEMP_MASK: u32 = 0x1ffu;

// Per-snow-particle WetStain (16 bytes, packed 8 x unorm16):
//   .x = (S_w, glaze_norm)
//   .y = (stain_amt, reserved)
//   .z = (stain_r, stain_g)
//   .w = (stain_b, melt_progress)
fn pack_ws(s_w: f32, glaze: f32, stain_amt: f32, rgb: vec3<f32>, melt: f32) -> vec4<f32> {
  let c = clamp(rgb, vec3(0.0), vec3(1.0));
  return vec4<f32>(
    bitcast<f32>(pack2x16unorm(vec2(clamp(s_w, 0.0, 1.0), clamp(glaze, 0.0, 1.0)))),
    bitcast<f32>(pack2x16unorm(vec2(clamp(stain_amt, 0.0, 1.0), 0.0))),
    bitcast<f32>(pack2x16unorm(vec2(c.x, c.y))),
    bitcast<f32>(pack2x16unorm(vec2(c.z, clamp(melt, 0.0, 1.0)))),
  );
}

fn unpack_ws_wg(ws: vec4<f32>) -> vec2<f32> {
  return unpack2x16unorm(bitcast<u32>(ws.x));
}
fn unpack_ws_stain_amt(ws: vec4<f32>) -> f32 {
  return unpack2x16unorm(bitcast<u32>(ws.y)).x;
}
fn unpack_ws_rgb(ws: vec4<f32>) -> vec3<f32> {
  let rg = unpack2x16unorm(bitcast<u32>(ws.z));
  let bm = unpack2x16unorm(bitcast<u32>(ws.w));
  return vec3(rg.x, rg.y, bm.x);
}
fn unpack_ws_melt(ws: vec4<f32>) -> f32 {
  return unpack2x16unorm(bitcast<u32>(ws.w)).y;
}

// Per-overlap-cell dye (8 bytes): .x = f32 m_dye_kg, .y = pack4x8unorm(sqrt(rgb), 0)
// sqrt encoding preserves high precision for dark linear pigments like blood G/B ~ 0.01.
fn pack_dye(m_dye: f32, rgb: vec3<f32>) -> vec2<u32> {
  let c = sqrt(clamp(rgb, vec3(0.0), vec3(1.0)));
  return vec2<u32>(bitcast<u32>(max(m_dye, 0.0)), pack4x8unorm(vec4(c, 0.0)));
}
fn unpack_dye_mass(d: vec2<u32>) -> f32 {
  return max(bitcast<f32>(d.x), 0.0);
}
fn unpack_dye_rgb(d: vec2<u32>) -> vec3<f32> {
  let c = unpack4x8unorm(d.y).xyz;
  return c * c;
}

fn decode_liq_temp(flags: u32, src_temp_c: f32) -> f32 {
  let q = (flags >> TEMP_SHIFT) & TEMP_MASK;
  if (q == 0u) { return src_temp_c; }
  return -60.0 + (f32(q - 1u) / 510.0) * 180.0;
}
fn encode_liq_temp(flags: u32, t_c: f32) -> u32 {
  let q = 1u + u32(clamp(round((t_c + 60.0) * (510.0 / 180.0)), 0.0, 510.0));
  return (flags & ~(TEMP_MASK << TEMP_SHIFT)) | ((q & TEMP_MASK) << TEMP_SHIFT);
}

// Vogel dynamic viscosity for water (Pa*s), scaled by preset viscosity ratio.
fn liquid_viscosity(t_c: f32, mu_ratio: f32) -> f32 {
  let tc = clamp(t_c, -20.0, 100.0);
  let mu_w = 2.414e-5 * pow(10.0, 247.8 / (tc + 133.15));
  return clamp(mu_w * max(mu_ratio, 0.25), 1.5e-4, 5.0);
}

// Calonne et al. (2012) intrinsic permeability with glaze percolation cutoff.
fn snow_ksat(rho_s: f32, phi_ice: f32, phi_glaze: f32, s_w: f32, t_c: f32, rho_l: f32, mu_ratio: f32) -> f32 {
  let phi_dry = max(0.0, 1.0 - phi_ice);
  let phi_eff = max(0.0, phi_dry - phi_glaze);
  if (phi_eff <= PHI_CRIT || phi_dry <= PHI_CRIT + 1e-4) {
    return 0.0;
  }
  // Wet-snow metamorphism coarsens optical grain diameter from ~0.48 mm to ~1.15 mm.
  let d_g = mix(0.00048, 0.00115, clamp(s_w, 0.0, 1.0));
  let k_dry = 0.75 * d_g * d_g * exp(-0.013 * clamp(rho_s, 50.0, 900.0));
  let perc = pow(clamp((phi_eff - PHI_CRIT) / (phi_dry - PHI_CRIT), 0.0, 1.0), 4.2);
  // Thin refrozen glaze seals pore throats rapidly in cold snow.
  let throat_open = 1.0 - smoothstep(0.035, 0.16, phi_glaze);
  let k_eff = k_dry * perc * throat_open;
  let mu = liquid_viscosity(t_c, mu_ratio);
  return k_eff * rho_l * GRAV / mu;
}

fn cell_pore_capacity(m_ice: f32, snow_occ: f32, m_glaze: f32, v_c: f32, rho_l: f32) -> f32 {
  if (snow_occ < 0.05) {
    return rho_l * v_c;
  }
  let phi_ice = clamp(m_ice / (RHO_ICE * v_c), 0.0, 0.99);
  let phi_glaze = clamp(m_glaze / (RHO_ICE * v_c), 0.0, 1.0 - phi_ice);
  let phi_eff = max(0.0, 1.0 - phi_ice - phi_glaze);
  return rho_l * v_c * phi_eff * S_SAT;
}

fn pack_snow_wall_material(porosity_drag: f32, glaze_block: f32) -> f32 {
  // Matches ba-fluid-gpu collider_sdf.wgsl wall material ABI.
  // Refrozen ice glaze is slick (low friction/adhesion) so liquid skates over it;
  // saturated slush has moderate wet friction.
  let adh = mix(clamp(2.5 + 0.12 * porosity_drag, 0.0, 18.0), 0.4, glaze_block);
  let fric = mix(clamp(0.45 + 0.025 * porosity_drag, 0.15, 1.4), 0.06, glaze_block);
  var bits: u32 = 1u | 2u | 4u | 8u;
  let qa = u32(clamp(round(adh * 20.0), 0.0, 8191.0));
  let qf = u32(clamp(round(fric * 100.0), 0.0, 8191.0));
  bits = bits | ((qa & 8191u) << 4u) | ((qf & 8191u) << 17u);
  return bitcast<f32>(bits);
}

fn hash_u32(x_in: u32) -> u32 {
  var x = x_in;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// ============================================================================
// Bindings (each entry point binds only the subset it statically references)
// ============================================================================
@group(0) @binding(0) var<storage, read> wet_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> wet_out: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> spot_buf: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> counters_buf: array<u32>;
@group(0) @binding(4) var<storage, read> blocks_buf: array<Block>;
@group(0) @binding(5) var<storage, read> bins_or_cells: array<u32>;
@group(0) @binding(6) var<uniform> frame: Frame;
@group(0) @binding(7) var<uniform> cparams: CoupleParams;
@group(0) @binding(8) var<storage, read> s_place: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read> s_strain_b: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> s_motion: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> s_full_pages: array<u32>;
@group(0) @binding(12) var<storage, read> s_cells: array<u32>;
@group(0) @binding(13) var<storage, read_write> snow_cell: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> dyn_sdf: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> dyn_vel: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> dyn_porosity: array<f32>;
@group(0) @binding(17) var<storage, read> liq_vel: array<vec4<f32>>;
@group(0) @binding(18) var<storage, read> liq_vel_prev: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read> full_keys_buf: array<u32>;
@group(0) @binding(20) var<storage, read_write> stir_buf: array<atomic<u32>>;
@group(0) @binding(21) var<storage, read_write> p_strain_a: array<vec4<f32>>;
@group(0) @binding(22) var<storage, read_write> p_strain_b: array<vec4<f32>>;
@group(0) @binding(23) var<storage, read> p_materials: array<Material>;
@group(0) @binding(24) var<storage, read> g_keys: array<u32>;
@group(0) @binding(25) var<storage, read_write> g_grid: array<vec4<f32>>;
@group(0) @binding(26) var<storage, read> pore_in: array<vec4<f32>>;
@group(0) @binding(27) var<storage, read_write> pore_out: array<vec4<f32>>;
@group(0) @binding(28) var<storage, read> dye_in: array<vec2<u32>>;
@group(0) @binding(29) var<storage, read_write> dye_out: array<vec2<u32>>;
@group(0) @binding(30) var<storage, read_write> infil_cap: array<atomic<u32>>;
@group(0) @binding(31) var<storage, read_write> infil_mass: array<atomic<u32>>;
@group(0) @binding(32) var<storage, read_write> infil_heat: array<atomic<i32>>;
@group(0) @binding(33) var<storage, read_write> melt_budget: array<atomic<u32>>;
@group(0) @binding(34) var<storage, read_write> melt_actual: array<atomic<u32>>;
@group(0) @binding(35) var<storage, read_write> liq_particles: array<LiqParticle>;
@group(0) @binding(36) var<storage, read> liq_obs_sdf: array<vec4<f32>>;
@group(0) @binding(37) var<storage, read_write> dead_slots: array<u32>;
@group(0) @binding(38) var<storage, read_write> dead_meta: array<atomic<u32>>;

// ============================================================================
// 0. GPU-only initialization of persistent pore-space grid
// ============================================================================
@compute @workgroup_size(64)
fn init_pore_grid(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  if (flat >= arrayLength(&pore_out)) { return; }
  let ts = cparams.thermal.y;
  pore_out[flat] = vec4<f32>(0.0, ts, 0.0, ts);
  dye_out[flat] = vec2<u32>(0u, 0u);
  snow_cell[flat] = vec4<f32>(0.0);
}

// ============================================================================
// 1. Reorder WetStain alongside layout.move_particles & full.move_particles
// ============================================================================
@compute @workgroup_size(256)
fn move_wet_layout(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= counters_buf[1]) { return; }
  let s = spot_buf[i];
  if (s.x == NONE) { return; }
  let to = blocks_buf[s.x / 64u].start + bins_or_cells[s.x] + s.y;
  wet_out[to] = wet_in[i];
}

@compute @workgroup_size(256)
fn move_wet_full(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= counters_buf[0] || spot_buf[i].x == NONE) { return; }
  let s = spot_buf[i];
  let to = bins_or_cells[s.x] + s.y;
  wet_out[to] = wet_in[i];
}

// ============================================================================
// 2. Snow -> Liquid: rasterize exact cell ice mass, smooth occupancy,
//    Calonne (2012) K_sat, atomic infiltration capacity, Darcy drag, and
//    IMPERMEABLE-ONLY barrier fraction (saturated or glazed snow ONLY!).
// ============================================================================
@compute @workgroup_size(64)
fn snow_to_liquid_splat(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let ox = cparams.overlap_size.x;
  let oy = cparams.overlap_size.y;
  let oz = cparams.overlap_size.z;
  let total = ox * oy * oz;
  if (flat >= total) { return; }

  let lx = flat % ox;
  let ly = (flat / ox) % oy;
  let lz = flat / (ox * oy);
  let gx = cparams.overlap_min.x + lx;
  let gy = cparams.overlap_min.y + ly;
  let gz = cparams.overlap_min.z + lz;
  if (gx >= cparams.liq_dims.x || gy >= cparams.liq_dims.y || gz >= cparams.liq_dims.z) {
    snow_cell[flat] = vec4<f32>(0.0);
    dyn_vel[flat] = vec4<f32>(0.0);
    dyn_porosity[flat] = 0.0;
    atomicStore(&infil_cap[flat], 0u);
    return;
  }

  let ldx = cparams.liq_min_dx.w;
  let lmin = cparams.liq_min_dx.xyz;
  let v_c = ldx * ldx * ldx;
  let rho_l = cparams.liq_max_rho.w;
  let p = lmin + (vec3<f32>(f32(gx), f32(gy), f32(gz)) + 0.5) * ldx;
  let g_cell = vec3<i32>(i32(gx), i32(gy), i32(gz));

  let s_dx = frame.origin_dx.w;
  let sc = (p - frame.origin_dx.xyz) / s_dx;
  let max_sc = vec3<f32>(frame.pages.xyz * 4u) - 1.0;

  var m_ice = 0.0;
  var occ_w = 0.0;
  var vel_sum = vec3<f32>(0.0);
  var full_w = 1.0;

  if (all(sc >= vec3(1.0)) && all(sc <= max_sc - 1.0)) {
    let h = max(1.15 * ldx, 1.15 * s_dx);
    let inv_h2 = 1.0 / (h * h);
    let rad = clamp(i32(ceil(h / s_dx)), 1, 4);
    let base = vec3<i32>(floor(sc));
    let pages = frame.pages.xyz;
    let max_cell = vec3<i32>(pages * 4u) - 1;
    let lo = max(base - rad, vec3(0));
    let hi = min(base + rad, max_cell);
    let ref_mass = frame.unit.w;

    for (var cz = lo.z; cz <= hi.z; cz++) {
      let bz = u32(cz) >> 2u;
      let lz_c = u32(cz) & 3u;
      for (var cy = lo.y; cy <= hi.y; cy++) {
        let by = u32(cy) >> 2u;
        let ly_c = u32(cy) & 3u;
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let bx = u32(cx) >> 2u;
          let slot = s_full_pages[page_of(vec3(bx, by, bz), pages)];
          if (slot == 0u) { continue; }
          let lx_c = u32(cx) & 3u;
          let bin = (slot - 1u) * 64u + lx_c + 4u * ly_c + 16u * lz_c;
          let start = s_cells[bin];
          let end = s_cells[bin + 1u];
          for (var n = start; n < end; n++) {
            let attr = bitcast<u32>(s_strain_b[n].w);
            if (attr == DEAD) { continue; }
            let xp = frame.origin_dx.xyz + (vec3<f32>(s_place[n].xyz) / FX) * s_dx;
            let fill = fill_of(attr);
            let pc = vec3<i32>(floor((xp - lmin) / ldx));
            if (all(pc == g_cell)) {
              let mat = p_materials[attr & 255u];
              m_ice += mat.bond.z * ref_mass * fill;
            }
            let d = p - xp;
            let r2 = dot(d, d);
            if (r2 >= h * h) { continue; }
            let s = 1.0 - r2 * inv_h2;
            let w = s * s * s * max(fill, 0.02);
            occ_w += w;
            vel_sum += w * s_motion[n].xyz;
          }
        }
      }
    }
    let ratio = h / s_dx;
    full_w = max(5.106 * ratio * ratio * ratio, 1e-4);
  }

  let snow_occ = clamp(occ_w / full_w, 0.0, 1.5);
  let ps = pore_in[flat];
  let m_pore = max(ps.x, 0.0);
  let m_glaze = max(ps.z, 0.0);

  if (snow_occ < 0.04 && m_ice <= 0.0) {
    snow_cell[flat] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    dyn_vel[flat] = vec4<f32>(0.0);
    dyn_porosity[flat] = 0.0;
    atomicStore(&infil_cap[flat], 0u);
    return;
  }

  let rho_s = max(m_ice / v_c, min(snow_occ, 1.0) * cparams.sub.z);
  let phi_ice = clamp(rho_s / RHO_ICE, 0.0, 0.99);
  let phi_glaze = clamp(m_glaze / (RHO_ICE * v_c), 0.0, 1.0 - phi_ice);
  let phi_eff = max(0.0, 1.0 - phi_ice - phi_glaze);
  let m_cap = cell_pore_capacity(m_ice, snow_occ, m_glaze, v_c, rho_l);
  let s_w = select(0.0, clamp(m_pore / max(m_cap, 1e-12), 0.0, 1.0), m_cap > 1e-12);

  let t_eval = select(cparams.thermal.x, 0.5 * (ps.y + cparams.thermal.x), m_pore > 1e-9);
  let k_sat = snow_ksat(rho_s, phi_ice, phi_glaze, s_w, t_eval, rho_l, cparams.phys.z);

  // Impermeable barrier ONLY when pores are saturated, sealed by refrozen ice
  // glaze, compacted to near-solid ice, or infiltration is explicitly disabled
  // (wet_rate == 0). Unsaturated porous snow stays completely open!
  let sat_block = smoothstep(0.82, 0.96, s_w);
  let glaze_block = smoothstep(0.035, 0.14, phi_glaze);
  let ice_block = smoothstep(0.76, 0.92, phi_ice);
  let block = select(max(max(sat_block, glaze_block), ice_block), 1.0, cparams.rates.y <= 0.0);
  let barrier_frac = snow_occ * block;

  snow_cell[flat] = vec4<f32>(m_ice, snow_occ, barrier_frac, k_sat);

  let avg_v = select(vec3<f32>(0.0), vel_sum / max(occ_w, 1e-6), occ_w > 1e-6);
  // Only emit sticky wall material on actual impermeable barrier cells so
  // unsaturated snow never glues droplets to the surface.
  let mat_packed = select(0.0, pack_snow_wall_material(cparams.rates.w, glaze_block), barrier_frac > 0.12);
  dyn_vel[flat] = vec4<f32>(avg_v, mat_packed);

  // Darcy-Forchheimer porous drag multiplier inside snowpack (stronger as
  // saturation rises or porosity drops).
  let occ_clamped = clamp(snow_occ, 0.0, 1.0);
  let drag_mult = occ_clamped * (0.95 + 2.6 * s_w + 1.6 * (1.0 - phi_eff));
  dyn_porosity[flat] = clamp(drag_mult, 0.0, 6.0);

  // Per-frame infiltration mass capacity (kg -> fixed-point quanta).
  // Driven by gravity + Yamaguchi (2012) capillary suction head into dry pores.
  var cap_q = 0u;
  if (cparams.rates.y > 0.0 && snow_occ >= 0.08 && phi_eff > PHI_CRIT && m_pore < m_cap && k_sat > 0.0) {
    let m_avail = max(0.0, m_cap - m_pore);
    let infil_scale = cparams.rates.y / 3.5;
    let d_g = mix(0.00048, 0.00115, s_w);
    let alpha_vg = clamp(4.4e6 * pow(max(rho_s / d_g, 1e4), -0.98), 8.0, 80.0);
    let i_cap = clamp(1.0 / (alpha_vg * ldx), 0.5, 6.0) * (1.0 - s_w);
    let q_in = k_sat * (1.0 + i_cap) * infil_scale;
    let m_flux = rho_l * q_in * (ldx * ldx) * cparams.extra.w;
    let m_grant = min(m_avail, m_flux);
    cap_q = u32(clamp(round(m_grant * cparams.phys.y), 0.0, 2.0e9));
  }
  atomicStore(&infil_cap[flat], cap_q);
}

fn fetch_barrier(lx: i32, ly: i32, lz: i32, ox: u32, oy: u32, oz: u32) -> f32 {
  if (lx < 0 || ly < 0 || lz < 0 || lx >= i32(ox) || ly >= i32(oy) || lz >= i32(oz)) {
    return 0.0;
  }
  return snow_cell[u32(lx) + u32(ly) * ox + u32(lz) * ox * oy].z;
}

@compute @workgroup_size(64)
fn snow_to_liquid_sdf(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let ox = cparams.overlap_size.x;
  let oy = cparams.overlap_size.y;
  let oz = cparams.overlap_size.z;
  let total = ox * oy * oz;
  if (flat >= total) { return; }

  let lx = i32(flat % ox);
  let ly = i32((flat / ox) % oy);
  let lz = i32(flat / (ox * oy));

  let f_raw = snow_cell[flat].z;
  let max_nb = max(
    max(fetch_barrier(lx + 1, ly, lz, ox, oy, oz), fetch_barrier(lx - 1, ly, lz, ox, oy, oz)),
    max(
      max(fetch_barrier(lx, ly + 1, lz, ox, oy, oz), fetch_barrier(lx, ly - 1, lz, ox, oy, oz)),
      max(fetch_barrier(lx, ly, lz + 1, ox, oy, oz), fetch_barrier(lx, ly, lz - 1, ox, oy, oz)),
    ),
  );
  if (f_raw < 0.01 && max_nb < 0.06) {
    dyn_sdf[flat] = vec4<f32>(0.0, 0.0, 1.0, COUPLE_SDF_FAR);
    return;
  }

  var f_smooth = 0.0;
  var g_acc = vec3<f32>(0.0);
  for (var dz = -1; dz <= 1; dz++) {
    let wz = select(1.0, 2.0, dz == 0);
    for (var dy = -1; dy <= 1; dy++) {
      let wy = select(1.0, 2.0, dy == 0);
      for (var dx_i = -1; dx_i <= 1; dx_i++) {
        let wx = select(1.0, 2.0, dx_i == 0);
        let fv = fetch_barrier(lx + dx_i, ly + dy, lz + dz, ox, oy, oz);
        f_smooth += wx * wy * wz * fv;
        g_acc += vec3<f32>(f32(dx_i) * wy * wz, f32(dy) * wx * wz, f32(dz) * wx * wy) * fv;
      }
    }
  }
  let f0 = f_smooth / 64.0;
  let grad = g_acc / 32.0;
  let glen = length(grad);
  let normal = select(vec3<f32>(0.0, 0.0, 1.0), -grad / max(glen, 1e-6), glen > 1e-4);
  let thresh = clamp(cparams.extra.y, 0.08, 0.75);
  let slope = max(glen, 0.28);
  // Inward seating bias (+0.28*ldx) seats pooled liquid cleanly inside saturated
  // cavities with zero floating air gap above the snow mesh.
  let d_cells = clamp((thresh - f0) / slope + 0.28, -2.5, 2.5);
  dyn_sdf[flat] = vec4<f32>(normal, d_cells * cparams.liq_min_dx.w);
}

// ============================================================================
// 3. Free-surface liquid convective heat exchange (for ponded / flowing liquid
//    still alive on top of saturated or glazed snow). Updates per-particle
//    9-bit temperature in c2_flags.w and deposits exact heat into infil_heat.
// ============================================================================
@compute @workgroup_size(128)
fn cool_free_liquid_particles(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let pid = gid.x + gid.y * (nwg.x * 128u);
  let count = min(cparams.overlap_size.w, arrayLength(&liq_particles));
  if (pid >= count) { return; }
  let cond = cparams.thermal.z;
  if (cond <= 0.0) { return; }

  let p = liq_particles[pid];
  let flags = bitcast<u32>(p.c2_flags.w);
  if ((flags & 1u) == 0u || !(p.pos_mass.w > 0.0)) { return; }

  let ldx = cparams.liq_min_dx.w;
  let g = (p.pos_mass.xyz - cparams.liq_min_dx.xyz) / ldx;
  if (any(g != g)) { return; }
  let lc = vec3<i32>(floor(g)) - vec3<i32>(cparams.overlap_min.xyz);
  let sz = vec3<i32>(cparams.overlap_size.xyz);
  if (any(lc < vec3<i32>(0)) || any(lc >= sz)) { return; }

  let ox = cparams.overlap_size.x;
  let slice = ox * cparams.overlap_size.y;
  var dst_idx = u32(lc.x) + u32(lc.y) * ox + u32(lc.z) * slice;
  var occ = snow_cell[dst_idx].y;
  if (occ < 0.08 && lc.z > 0) {
    let below = dst_idx - slice;
    let ob = snow_cell[below].y;
    if (ob >= 0.08) {
      dst_idx = below;
      occ = ob;
    }
  }
  if (occ < 0.08) { return; }

  let t_p = decode_liq_temp(flags, cparams.thermal.x);
  let t_s = pore_in[dst_idx].w;
  // Target 0 C when warm liquid melts ice, or t_s when sub-freezing.
  let t_eq = select(0.0, min(t_s, 0.0), t_p <= 0.0);
  let spd = length(p.vel_vol.xyz);
  // Convective Nusselt enhancement for flowing streams; faster inside snow.
  let k_conv = cond * clamp(occ, 0.2, 1.0) * (3.5 + 2.5 * min(spd, 5.0));
  let alpha = 1.0 - exp(-k_conv * cparams.extra.w);
  let dt_p = (t_p - t_eq) * alpha;
  if (abs(dt_p) < 0.05) { return; }

  let t_new = clamp(t_p - dt_p, -60.0, 120.0);
  // Deposit only the exact temperature delta preserved by the 9-bit encoding so
  // sub-LSB rounding can never inject phantom heat on repeated frames.
  let encoded = encode_liq_temp(flags, t_new);
  let t_quant = decode_liq_temp(encoded, cparams.thermal.x);
  let actual_dt = t_p - t_quant;
  if (encoded == flags || abs(actual_dt) <= 0.0) { return; }
  let m_q = p.pos_mass.w * cparams.phys.y;
  let heat_q = i32(round(m_q * 0.01 * actual_dt));
  if (heat_q != 0) {
    atomicAdd(&infil_heat[dst_idx], heat_q);
    liq_particles[pid].c2_flags.w = bitcast<f32>(encoded);
  }
}

// ============================================================================
// 4. Shared Stefan enthalpy projection helper (melting & refreezing)
// ============================================================================
struct PhaseResult {
  m_pore: f32,
  t_pore: f32,
  m_glaze: f32,
  t_snow: f32,
  m_ice_rem: f32,
  dm_ice_melt: f32,
};

fn solve_stefan(
  m_l_in: f32,
  q_liq_j_in: f32, // sensible energy of liquid relative to 0 C (J), may be < 0
  m_ice_in: f32,
  m_glaze_in: f32,
  t_snow_in: f32,
  snow_occ: f32,
  dt_th: f32,
  force_full_if_dry: bool,
) -> PhaseResult {
  var r: PhaseResult;
  r.m_pore = m_l_in;
  r.m_glaze = m_glaze_in;
  r.t_snow = min(t_snow_in, 0.0);
  r.m_ice_rem = m_ice_in;
  r.dm_ice_melt = 0.0;

  let c_liq = max(cparams.thermal.w, 1000.0);
  let cond = cparams.thermal.z;
  let melt_rate = cparams.rates.z;
  let m_s = m_ice_in + m_glaze_in;
  var q_liq = q_liq_j_in;

  if (m_s <= 1e-12 || cond <= 0.0) {
    r.t_pore = select(r.t_snow, clamp(q_liq / max(m_l_in * c_liq, 1e-12), -60.0, 120.0), m_l_in > 1e-12);
    return r;
  }

  let q_cold = m_s * C_ICE * max(-r.t_snow, 0.0);
  // In porous snow (SSA ~ 10-40 m^2/kg, Wakao-Kaguei), thermal equilibration
  // timescale is ~20-80 ms -> rate ~ 24 s^-1.
  let eq_base = 1.0 - exp(-24.0 * cond * dt_th);
  let eq = select(eq_base, 1.0, force_full_if_dry && m_l_in <= 1e-10);

  if (q_liq > 0.0 && q_liq >= q_cold) {
    let q_xfer = q_liq * eq;
    let q_warm = min(q_xfer, q_cold);
    r.t_snow = min(0.0, r.t_snow + q_warm / max(m_s * C_ICE, 1e-12));
    var q_used = q_warm;
    let q_avail_melt = max(0.0, q_xfer - q_warm);
    if (melt_rate > 0.0 && q_avail_melt > 0.0) {
      // At melt_rate == 1.0, exact SI Stefan melting: dm = Q / L_f.
      let dm_want = (q_avail_melt * melt_rate) / L_FUSION;
      let dm_glaze = min(r.m_glaze, dm_want);
      let dm_ice = min(r.m_ice_rem, dm_want - dm_glaze);
      let dm_tot = dm_glaze + dm_ice;
      q_used += (dm_tot * L_FUSION) / max(melt_rate, 1e-4);
      r.m_glaze -= dm_glaze;
      r.m_pore += dm_glaze; // glaze melts immediately into 0 C pore liquid
      r.m_ice_rem -= dm_ice;
      r.dm_ice_melt = dm_ice; // credited to m_pore in commit_meltwater after exact particle removal
    }
    q_liq = max(0.0, q_liq - q_used);
    r.t_pore = select(0.0, clamp(q_liq / max(r.m_pore * c_liq, 1e-12), 0.0, 120.0), r.m_pore > 1e-12);
    return r;
  }

  // Freezing / cold-content branch: either sub-freezing liquid (q_liq <= 0) or
  // cold snow whose cold content exceeds the liquid's sensible heat (q_cold > q_liq).
  let ldx = cparams.liq_min_dx.w;
  var q_amb = 0.0;
  // Sub-freezing liquid / exposed freezing surface also sheds latent heat to
  // cold ambient air & deeper snowpack, forming a thin crisp ice glaze crust.
  if (q_liq <= 0.0 && cparams.thermal.y < -0.05 && snow_occ > 0.05) {
    let exposed = clamp(1.2 - snow_occ, 0.25, 1.0);
    q_amb = 2200.0 * cond * exposed * (ldx * ldx) * max(-cparams.thermal.y, 0.0) * dt_th;
  }
  let q_net_def = max(0.0, q_cold - q_liq) * eq + q_amb;
  if (r.m_pore > 1e-12 && q_net_def > 0.0) {
    let dm_freeze = min(r.m_pore, q_net_def / L_FUSION);
    r.m_pore -= dm_freeze;
    r.m_glaze += dm_freeze;
    let q_rel = dm_freeze * L_FUSION;
    // First bring supercooled liquid (if any) up to 0 C, then warm snow skeleton.
    let q_for_liq = select(0.0, min(-q_liq, q_rel), q_liq < 0.0);
    let q_for_snow = max(0.0, q_rel - q_for_liq - q_amb) + max(q_liq, 0.0) * eq;
    let m_s_new = max(r.m_ice_rem + r.m_glaze, 1e-12);
    if (r.m_pore <= 1e-12) {
      let rem_cold = max(0.0, q_cold + max(-q_liq, 0.0) - q_rel);
      r.t_snow = clamp(-rem_cold / (m_s_new * C_ICE), -100.0, 0.0);
      r.t_pore = r.t_snow;
    } else {
      r.t_snow = clamp(r.t_snow + q_for_snow / max(m_s * C_ICE, 1e-12), -100.0, 0.0);
      let q_liq_after = select(q_liq * (1.0 - eq), min(0.0, q_liq + q_for_liq), q_liq < 0.0);
      r.t_pore = clamp(q_liq_after / max(r.m_pore * c_liq, 1e-12), -60.0, 120.0);
    }
  } else {
    // No pore liquid to freeze: direct sensible cooling/warming of snow skeleton.
    let q_xfer = q_liq * eq;
    r.t_snow = clamp(r.t_snow + q_xfer / max(m_s * C_ICE, 1e-12), -100.0, 0.0);
    r.t_pore = r.t_snow;
  }
  return r;
}

// ============================================================================
// 5. Ingest newly absorbed liquid & free-surface contact heat into pore grid
// ============================================================================
@compute @workgroup_size(64)
fn ingest_infiltration(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let total = cparams.overlap_size.x * cparams.overlap_size.y * cparams.overlap_size.z;
  if (flat >= total) { return; }

  let mass_q = atomicLoad(&infil_mass[flat]);
  let heat_q = atomicLoad(&infil_heat[flat]);
  if (mass_q == 0u && heat_q == 0) { return; }

  let mass_unit = cparams.phys.x;
  let dm_in = f32(mass_q) * mass_unit;
  let h_in_deg_kg = f32(heat_q) * (mass_unit * 100.0);
  let c_liq = max(cparams.thermal.w, 1000.0);

  let ps = pore_out[flat];
  let m_old = max(ps.x, 0.0);
  let t_old = ps.y;
  let m_glaze = max(ps.z, 0.0);
  let t_snow = ps.w;

  let m_l0 = m_old + dm_in;
  let q_liq_j = (m_old * t_old + h_in_deg_kg) * c_liq;

  // Mix incoming pigment dye conservatively (0 for clear water!).
  let pd = dye_out[flat];
  var m_dye = unpack_dye_mass(pd);
  var rgb = unpack_dye_rgb(pd);
  let dm_dye = dm_in * cparams.phys.w;
  if (dm_dye > 0.0) {
    let in_rgb = clamp(cparams.stain_cfg.xyz, vec3(0.0), vec3(1.0));
    let tot_d = m_dye + dm_dye;
    rgb = (rgb * m_dye + in_rgb * dm_dye) / max(tot_d, 1e-12);
    m_dye = tot_d;
  }

  var sc = snow_cell[flat];
  // Run immediate interfacial exchange when free-surface heat arrives on a
  // dry/nearly-dry cell (prevents t_pore spike when m_l0 ~ 0) or for initial
  // contact of freshly absorbed liquid.
  let dt_init = cparams.extra.w * 0.35;
  let res = solve_stefan(m_l0, q_liq_j, sc.x, m_glaze, t_snow, sc.y, dt_init, true);
  if (res.dm_ice_melt > 0.0) {
    let mq = u32(clamp(round(res.dm_ice_melt * cparams.phys.y), 0.0, 2.0e9));
    if (mq > 0u) {
      atomicAdd(&melt_budget[flat], mq);
    }
    sc.x = res.m_ice_rem;
    snow_cell[flat] = sc;
  }
  pore_out[flat] = vec4<f32>(res.m_pore, res.t_pore, res.m_glaze, res.t_snow);
  // Keep dye mass bounded by remaining liquid + frozen glaze residue.
  dye_out[flat] = pack_dye(min(m_dye, res.m_pore + res.m_glaze), rgb);
}

// ============================================================================
// 6. Conservative, zero-atomic, flux-limited 3D FV Darcy-Richards step
//    (gravity percolation + Yamaguchi 2012 capillary suction + upwind T & dye)
// ============================================================================
fn is_static_ground(lx: i32, ly: i32, lz: i32, sc_j: vec4<f32>) -> bool {
  let gx = cparams.overlap_min.x + u32(lx);
  let gy = cparams.overlap_min.y + u32(ly);
  let gz = cparams.overlap_min.z + u32(lz);
  let lnx = cparams.liq_dims.x;
  let lny = cparams.liq_dims.y;
  if (gx >= lnx || gy >= lny || gz >= cparams.liq_dims.z) { return true; }
  let phi = liq_obs_sdf[gx + gy * lnx + gz * lnx * lny].w;
  let ldx = cparams.liq_min_dx.w;
  // Open (non-snow) cell with negative SDF is solid ground/rock.
  if (sc_j.y < 0.05 && phi <= 0.0) { return true; }
  // Snow cell that is NOT itself a saturated/glazed barrier, yet deeply inside
  // a negative SDF, is buried inside a static collider.
  if (sc_j.z < 0.15 && phi <= -0.35 * ldx) { return true; }
  return false;
}

// Pure deterministic mass flux (kg) from donor cell `a` to receiver cell `b`.
// Both `a` and `b` call this exact function with the same arguments, so
// outflows and inflows telescope to ZERO net mass error without atomics!
fn directed_flux(
  idx_a: u32,
  idx_b: u32,
  b_coord: vec3<i32>,
  is_down: bool,
  v_c: f32,
  ldx: f32,
  rho_l: f32,
  dt_sub: f32,
) -> f32 {
  let pa = pore_in[idx_a];
  let m_a = max(pa.x, 0.0);
  if (m_a <= 1e-12) { return 0.0; }

  let sc_a = snow_cell[idx_a];
  let sc_b = snow_cell[idx_b];
  let pb = pore_in[idx_b];

  // Never flow laterally/upward into empty air (only into snow pores, or
  // straight downward through an open melted cavity toward snow/ground below).
  let b_is_snow = sc_b.y >= 0.05;
  if (!b_is_snow && !is_down) { return 0.0; }
  if (is_static_ground(b_coord.x, b_coord.y, b_coord.z, sc_b)) { return 0.0; }

  let cap_a = cell_pore_capacity(sc_a.x, sc_a.y, max(pa.z, 0.0), v_c, rho_l);
  let cap_b = cell_pore_capacity(sc_b.x, sc_b.y, max(pb.z, 0.0), v_c, rho_l);
  let m_free_b = max(0.0, cap_b - max(pb.x, 0.0));
  if (m_free_b <= 1e-12) { return 0.0; }

  let a_is_snow = sc_a.y >= 0.05;
  let m_res_a = select(0.0, S_RES * cap_a, a_is_snow);
  let m_mob_a = max(0.0, m_a - m_res_a);
  if (m_mob_a <= 1e-12) { return 0.0; }

  let s_a = select(1.0, clamp(m_a / max(cap_a, 1e-12), 0.0, 1.0), a_is_snow);
  let s_b = select(0.0, clamp(max(pb.x, 0.0) / max(cap_b, 1e-12), 0.0, 1.0), b_is_snow);

  // Blocked if receiver snow is sealed by refrozen glaze.
  let k_a = select(1.4, sc_a.w, a_is_snow);
  let k_b = select(1.4, sc_b.w, b_is_snow);
  if (b_is_snow && k_b <= 1e-7) { return 0.0; }

  var f_grav = 0.0;
  if (is_down) {
    let k_face = select(0.0, 2.0 * k_a * k_b / (k_a + k_b), k_a + k_b > 1e-9);
    var k_r = 1.0;
    if (a_is_snow) {
      let s_e = clamp((s_a - S_RES) / (1.0 - S_RES), 0.0, 0.999);
      let t1 = 1.0 - pow(max(1.0 - pow(s_e, 1.0 / VG_M), 0.0), VG_M);
      k_r = sqrt(s_e) * t1 * t1;
    }
    let q_g = k_face * k_r;
    // Also allow over-saturated excess (m_a > cap_a) to drain briskly.
    let raw_g = rho_l * q_g * (ldx * ldx) * dt_sub;
    f_grav = min(raw_g, min(0.46 * m_mob_a, 0.48 * m_free_b));
  }

  var f_cap = 0.0;
  if (b_is_snow && s_a > s_b + 0.005) {
    let k_face = select(0.0, 2.0 * k_a * k_b / (k_a + k_b), k_a + k_b > 1e-9);
    let wick_scale = clamp(cparams.extra.x / 0.18, 0.0, 4.0);
    // Tight physical capillary diffusivity (~1e-4 .. 1.5e-3 m^2/s), capped for
    // crisp localized wicking (1-3 cells) and unconditional stability.
    let s_e = clamp((s_a - S_RES) / (1.0 - S_RES), 0.0, 0.98);
    // Open melted cavities & near-saturated cells drive stronger lateral seepage
    // (carving natural undercut melt-pit walls and realistic wet-snow spreading).
    let head_boost = select(1.0 + 3.5 * smoothstep(0.55, 0.95, s_a), 4.5, !a_is_snow);
    let d_cap = min(k_face * 0.0065 * (0.18 + s_e) * head_boost * wick_scale, 0.12 * ldx * ldx / max(dt_sub, 1e-6));
    let phi_face = 0.5 * (cap_a + cap_b) / max(rho_l * v_c, 1e-12);
    let raw_c = rho_l * phi_face * d_cap * (s_a - s_b) * ldx * dt_sub;
    // Lateral/upward limit: 6 * 0.085 = 0.51; + 0.46 grav = 0.97 < 1.0 (strict positivity!).
    f_cap = min(raw_c, min(0.085 * m_mob_a, 0.085 * m_free_b));
  }

  return f_grav + f_cap;
}

@compute @workgroup_size(64)
fn darcy_richards_step(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let ox = cparams.overlap_size.x;
  let oy = cparams.overlap_size.y;
  let oz = cparams.overlap_size.z;
  let total = ox * oy * oz;
  if (flat >= total) { return; }

  let lx = i32(flat % ox);
  let ly = i32((flat / ox) % oy);
  let lz = i32(flat / (ox * oy));
  let me = vec3<i32>(lx, ly, lz);
  let sz = vec3<i32>(i32(ox), i32(oy), i32(oz));

  let p0 = pore_in[flat];
  let d0 = dye_in[flat];
  let m0 = max(p0.x, 0.0);
  let t0 = p0.y;
  let md0 = unpack_dye_mass(d0);
  let rgb0 = unpack_dye_rgb(d0);
  let c0 = select(0.0, min(md0 / max(m0, 1e-12), 1.0), m0 > 1e-12);

  let ldx = cparams.liq_min_dx.w;
  let v_c = ldx * ldx * ldx;
  let rho_l = cparams.liq_max_rho.w;
  let dt_sub = cparams.sub.x;

  var m_new = m0;
  var e_new = m0 * t0; // kg * C (proportional to sensible enthalpy)
  var md_new = md0;
  var md_rgb = md0 * rgb0;

  let dirs = array<vec3<i32>, 6>(
    vec3<i32>(1, 0, 0),
    vec3<i32>(-1, 0, 0),
    vec3<i32>(0, 1, 0),
    vec3<i32>(0, -1, 0),
    vec3<i32>(0, 0, 1),
    vec3<i32>(0, 0, -1),
  );

  for (var k = 0u; k < 6u; k++) {
    let dir = dirs[k];
    let nb = me + dir;
    if (any(nb < vec3<i32>(0)) || any(nb >= sz)) { continue; }
    let nidx = u32(nb.x) + u32(nb.y) * ox + u32(nb.z) * ox * oy;

    let f_out = directed_flux(flat, nidx, nb, dir.z == -1, v_c, ldx, rho_l, dt_sub);
    if (f_out > 0.0) {
      m_new -= f_out;
      e_new -= f_out * t0;
      let d_out = f_out * c0;
      md_new -= d_out;
      md_rgb -= d_out * rgb0;
    }

    let f_in = directed_flux(nidx, flat, me, dir.z == 1, v_c, ldx, rho_l, dt_sub);
    if (f_in > 0.0) {
      let pn = pore_in[nidx];
      let dn = dye_in[nidx];
      let mn = max(pn.x, 0.0);
      let mdn = unpack_dye_mass(dn);
      let rgbn = unpack_dye_rgb(dn);
      let cn = select(0.0, min(mdn / max(mn, 1e-12), 1.0), mn > 1e-12);
      m_new += f_in;
      e_new += f_in * pn.y;
      let d_in = f_in * cn;
      md_new += d_in;
      md_rgb += d_in * rgbn;
    }
  }

  m_new = max(m_new, 0.0);
  md_new = max(md_new, 0.0);
  let t_new = select(p0.w, clamp(e_new / max(m_new, 1e-12), -60.0, 120.0), m_new > 1e-12);
  let rgb_new = select(rgb0, clamp(md_rgb / max(md_new, 1e-12), vec3(0.0), vec3(1.0)), md_new > 1e-12);

  pore_out[flat] = vec4<f32>(m_new, t_new, p0.z, p0.w);
  dye_out[flat] = pack_dye(md_new, rgb_new);
}

// ============================================================================
// 7. Stefan enthalpy phase-change step (runs after Darcy percolation rounds so
//    hot percolating water melts deeper snow layers vertically!)
// ============================================================================
@compute @workgroup_size(64)
fn stefan_enthalpy_step(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let total = cparams.overlap_size.x * cparams.overlap_size.y * cparams.overlap_size.z;
  if (flat >= total) { return; }

  let ps = pore_out[flat];
  let m_l = max(ps.x, 0.0);
  if (m_l <= 1e-12) { return; }
  var sc = snow_cell[flat];
  if (sc.x + max(ps.z, 0.0) <= 1e-12) { return; }

  let c_liq = max(cparams.thermal.w, 1000.0);
  let q_liq_j = m_l * ps.y * c_liq;
  let res = solve_stefan(m_l, q_liq_j, sc.x, max(ps.z, 0.0), ps.w, sc.y, cparams.sub.y, false);
  if (res.dm_ice_melt > 0.0) {
    let mq = u32(clamp(round(res.dm_ice_melt * cparams.phys.y), 0.0, 2.0e9));
    if (mq > 0u) {
      atomicAdd(&melt_budget[flat], mq);
    }
    sc.x = res.m_ice_rem;
    snow_cell[flat] = sc;
  }
  pore_out[flat] = vec4<f32>(res.m_pore, res.t_pore, res.m_glaze, res.t_snow);
}

// ============================================================================
// Liquid sampling helpers (for momentum impulse & dynamic-pressure fracture)
// ============================================================================
struct LiqSample {
  vel: vec3<f32>,
  vel_post: vec3<f32>,
  occ: f32,
  outward_dir: vec3<f32>,
};

fn liq_face_idx(x: u32, y: u32, z: u32) -> u32 {
  let fx = cparams.liq_dims.x + 1u;
  let fy = cparams.liq_dims.y + 1u;
  return x + y * fx + z * fx * fy;
}

fn liq_cell_velocity(cx: u32, cy: u32, cz: u32) -> vec4<f32> {
  // Returns (vel.xyz, occ)
  let i000 = liq_face_idx(cx, cy, cz);
  let i100 = liq_face_idx(cx + 1u, cy, cz);
  let i010 = liq_face_idx(cx, cy + 1u, cz);
  let i001 = liq_face_idx(cx, cy, cz + 1u);
  let v000 = liq_vel[i000];
  let occ_end = clamp(v000.w, 0.0, 1.5);
  let v_post = vec3<f32>(
    0.5 * (v000.x + liq_vel[i100].x),
    0.5 * (v000.y + liq_vel[i010].y),
    0.5 * (v000.z + liq_vel[i001].z),
  );
  if ((cparams.liq_dims.w & 2u) != 0u) {
    let lo = cparams.overlap_min.xyz;
    let sz = cparams.overlap_size.xyz;
    if (cx >= lo.x && cy >= lo.y && cz >= lo.z && cx < lo.x + sz.x && cy < lo.y + sz.y && cz < lo.z + sz.z) {
      let oidx = (cx - lo.x) + (cy - lo.y) * sz.x + (cz - lo.z) * sz.x * sz.y;
      let acc = liq_vel_prev[oidx];
      let occ = max(occ_end, clamp(acc.w, 0.0, 1.5));
      if (occ <= 0.003) { return vec4<f32>(0.0); }
      let v_acc = select(v_post, acc.xyz / max(acc.w, 1e-5), acc.w > 0.003);
      return vec4<f32>(select(v_post, 0.75 * v_acc + 0.25 * v_post, acc.w > 0.003), occ);
    }
  }
  if (occ_end <= 0.003) { return vec4<f32>(0.0); }
  return vec4<f32>(v_post, occ_end);
}

fn sample_liquid_contact(world_p: vec3<f32>) -> LiqSample {
  var out: LiqSample;
  let ldx = cparams.liq_min_dx.w;
  let lmin = cparams.liq_min_dx.xyz;
  let lmax = cparams.liq_max_rho.xyz;
  if (any(world_p < lmin - 1.5 * ldx) || any(world_p > lmax + 1.5 * ldx)) {
    return out;
  }
  let g = (world_p - lmin) / ldx;
  let lnx = i32(cparams.liq_dims.x);
  let lny = i32(cparams.liq_dims.y);
  let lnz = i32(cparams.liq_dims.z);
  let base = vec3<i32>(floor(g));

  var best_occ = 0.0;
  var vel_sum = vec3<f32>(0.0);
  var w_sum = 0.0;
  var core_offset = vec3<f32>(0.0);

  for (var dz = -1; dz <= 1; dz++) {
    let cz = base.z + dz;
    if (cz < 0 || cz >= lnz) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let cy = base.y + dy;
      if (cy < 0 || cy >= lny) { continue; }
      for (var dx_i = -1; dx_i <= 1; dx_i++) {
        let cx = base.x + dx_i;
        if (cx < 0 || cx >= lnx) { continue; }
        let s = liq_cell_velocity(u32(cx), u32(cy), u32(cz));
        if (s.w <= 0.003) { continue; }
        let cell_p = lmin + (vec3<f32>(f32(cx), f32(cy), f32(cz)) + 0.5) * ldx;
        let diff = world_p - cell_p;
        let dist2 = dot(diff, diff) / (ldx * ldx);
        let kernel = 1.0 / (1.0 + 0.85 * dist2);
        let w = kernel * s.w;
        vel_sum += w * s.xyz;
        w_sum += w;
        best_occ = max(best_occ, s.w * kernel);
        core_offset += w * diff;
      }
    }
  }
  if (w_sum > 1e-5) {
    out.vel = vel_sum / w_sum;
    out.vel_post = out.vel;
    out.occ = clamp(best_occ, 0.0, 1.0);
    let dl = length(core_offset);
    out.outward_dir = select(vec3<f32>(0.0), core_offset / max(dl, 1e-6), dl > 1e-5);
  }
  return out;
}

// ============================================================================
// 8. Wake sleeping snow blocks touched by free liquid, pore liquid, or melt!
// ============================================================================
@compute @workgroup_size(64)
fn wake_from_liquid(@builtin(global_invocation_id) id: vec3<u32>) {
  let has_liq = (cparams.liq_dims.w & 1u) != 0u;
  let has_pore = (cparams.liq_dims.w & 4u) != 0u;
  if (!has_liq && !has_pore) { return; }
  let n = min(counters_buf[4], arrayLength(&full_keys_buf) - 1u);
  if (id.x >= n) { return; }
  let key = full_keys_buf[id.x];
  let b = unpage(key, frame.pages.xyz);
  let s_dx = frame.origin_dx.w;
  let ldx = cparams.liq_min_dx.w;
  let lmin = cparams.liq_min_dx.xyz;
  let lmax = cparams.liq_max_rho.xyz;

  let bmin = frame.origin_dx.xyz + vec3<f32>(b * 4u) * s_dx - vec3(1.5 * ldx);
  let bmax = frame.origin_dx.xyz + vec3<f32>((b + 1u) * 4u) * s_dx + vec3(1.5 * ldx);
  if (any(bmax < lmin) || any(bmin > lmax)) { return; }

  let lo = clamp(vec3<i32>(floor((bmin - lmin) / ldx)), vec3(0), vec3<i32>(cparams.liq_dims.xyz) - 1);
  let hi = clamp(vec3<i32>(floor((bmax - lmin) / ldx)), vec3(0), vec3<i32>(cparams.liq_dims.xyz) - 1);
  let ov_lo = vec3<i32>(cparams.overlap_min.xyz);
  let ov_sz = vec3<i32>(cparams.overlap_size.xyz);
  let ox = cparams.overlap_size.x;
  let oy = cparams.overlap_size.y;
  let min_pore = cparams.phys.x * 50.0;

  let step = max((hi - lo) / 4, vec3(1));
  var found = false;
  for (var z = lo.z; z <= hi.z && !found; z += step.z) {
    for (var y = lo.y; y <= hi.y && !found; y += step.y) {
      for (var x = lo.x; x <= hi.x; x += step.x) {
        if (has_liq && liq_vel[liq_face_idx(u32(x), u32(y), u32(z))].w > 0.004) {
          found = true;
          break;
        }
        if (has_pore) {
          let lc = vec3<i32>(x, y, z) - ov_lo;
          if (all(lc >= vec3<i32>(0)) && all(lc < ov_sz)) {
            let oidx = u32(lc.x) + u32(lc.y) * ox + u32(lc.z) * ox * oy;
            let ps = pore_in[oidx];
            if (ps.x > min_pore || ps.z > min_pore || atomicLoad(&melt_budget[oidx]) > 0u) {
              found = true;
              break;
            }
          }
        }
      }
    }
  }
  if (found) {
    let stamp = frame.control.x * 4u + 3u;
    if (atomicLoad(&stir_buf[key]) < stamp) {
      atomicMax(&stir_buf[key], stamp);
    }
  }
}

// ============================================================================
// 9. Pore/Liquid -> Snow Particles: sample S_w, glaze, adsorbed dye stain,
//    and atomically claim exact Stefan melt_budget to dissolve ice particles!
// ============================================================================
fn try_claim_melt(idx: u32, req_q: u32) -> u32 {
  var cur = atomicLoad(&melt_budget[idx]);
  for (var attempt = 0u; attempt < 16u; attempt++) {
    if (cur == 0u) { return 0u; }
    let take = min(cur, req_q);
    let res = atomicCompareExchangeWeak(&melt_budget[idx], cur, cur - take);
    if (res.exchanged) { return take; }
    cur = res.old_value;
  }
  return 0u;
}

@compute @workgroup_size(256)
fn liquid_to_snow_particles(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= counters_buf[1]) { return; }

  let sb = p_strain_b[i];
  let attr = bitcast<u32>(sb.w);
  if (attr == DEAD) { return; }

  let s_dx = frame.origin_dx.w;
  let world_p = frame.origin_dx.xyz + (vec3<f32>(s_place[i].xyz) / FX) * s_dx;
  let ldx = cparams.liq_min_dx.w;
  let lmin = cparams.liq_min_dx.xyz;
  let g = (world_p - lmin) / ldx;
  let ov_lo = vec3<i32>(cparams.overlap_min.xyz);
  let ov_sz = vec3<i32>(cparams.overlap_size.xyz);
  let lc = vec3<i32>(floor(g)) - ov_lo;
  if (any(lc < vec3<i32>(0)) || any(lc >= ov_sz)) { return; }

  let ox = cparams.overlap_size.x;
  let oy = cparams.overlap_size.y;
  let slice = ox * oy;
  let flat = u32(lc.x) + u32(lc.y) * ox + u32(lc.z) * slice;
  let v_c = ldx * ldx * ldx;
  let rho_l = cparams.liq_max_rho.w;
  let mat = p_materials[attr & 255u];

  let ws = wet_out[i];
  let wg_old = unpack_ws_wg(ws);
  var s_w = wg_old.x;
  var glaze = wg_old.y;
  var stain_amt = unpack_ws_stain_amt(ws);
  var stain_rgb = unpack_ws_rgb(ws);
  var melt = unpack_ws_melt(ws);

  // Smooth 8-tap trilinear sample of pore saturation, glaze, and dye so
  // staining and wet-darkening have crisp organic edges (no voxel blocks).
  let gf = g - vec3<f32>(0.5) - vec3<f32>(ov_lo);
  let b0 = vec3<i32>(floor(gf));
  let fr = gf - vec3<f32>(b0);
  var sw_sum = 0.0;
  var gl_sum = 0.0;
  var dye_sum = 0.0;
  var rgb_sum = vec3<f32>(0.0);
  var wt_sum = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
    let c = b0 + o;
    if (any(c < vec3<i32>(0)) || any(c >= ov_sz)) { continue; }
    let wx = select(1.0 - fr.x, fr.x, o.x == 1);
    let wy = select(1.0 - fr.y, fr.y, o.y == 1);
    let wz = select(1.0 - fr.z, fr.z, o.z == 1);
    let w = wx * wy * wz;
    if (w <= 1e-4) { continue; }
    let ci = u32(c.x) + u32(c.y) * ox + u32(c.z) * slice;
    let sc_c = snow_cell[ci];
    let ps_c = pore_in[ci];
    let m_p = max(ps_c.x, 0.0);
    let m_g = max(ps_c.z, 0.0);
    let cap_c = cell_pore_capacity(sc_c.x, max(sc_c.y, 0.1), m_g, v_c, rho_l);
    let melted_c = atomicLoad(&melt_budget[ci]) > 0u || atomicLoad(&melt_actual[ci]) > 0u;
    let sw_c = max(clamp(m_p / max(cap_c, 1e-12), 0.0, 1.0), select(0.0, 0.72, melted_c));
    let phi_g = clamp(m_g / (RHO_ICE * v_c), 0.0, 1.0);
    let pd_c = dye_in[ci];
    let md_c = unpack_dye_mass(pd_c);
    let dye_c = clamp(md_c / max(cap_c, 1e-12), 0.0, 1.0);
    sw_sum += w * sw_c;
    gl_sum += w * phi_g;
    dye_sum += w * dye_c;
    if (dye_c > 1e-5) {
      rgb_sum += (w * dye_c) * unpack_dye_rgb(pd_c);
    }
    wt_sum += w;
  }

  // Also include the particle's own cell peak so freshly wetted single-cell
  // droplet dimples register immediately without being smoothed away.
  let ps_self = pore_in[flat];
  let sc_self = snow_cell[flat];
  let cap_self = cell_pore_capacity(sc_self.x, max(sc_self.y, 0.1), max(ps_self.z, 0.0), v_c, rho_l);
  let sw_self = clamp(max(ps_self.x, 0.0) / max(cap_self, 1e-12), 0.0, 1.0);
  let phi_g_self = clamp(max(ps_self.z, 0.0) / (RHO_ICE * v_c), 0.0, 1.0);

  if (wt_sum > 1e-4) {
    // Smoothly taper the own-cell peak boost to zero at the cell faces so
    // single-cell droplet dimples still register without stamping voxel boxes.
    let d_self = (g - vec3<f32>(ov_lo)) - (vec3<f32>(lc) + vec3<f32>(0.5));
    let peak_t = clamp(1.0 - 2.0 * length(d_self), 0.0, 1.0);
    let peak_w = peak_t * peak_t * (3.0 - 2.0 * peak_t);
    let sw_tri = sw_sum / wt_sum;
    let sw_pore = max(sw_tri, 0.75 * peak_w * sw_self);
    // Wet-snow metamorphism: as bulk pore water drains, saturated slush
    // (S_w > 0.48) drains down to damp coarsened wet snow (~0.42-0.48) and
    // stays visibly damp rather than snapping back to dry white powder in 1 s.
    let damp_decay = select(s_w * 0.996, max(0.46, s_w * 0.96), s_w > 0.46);
    let drained = max(mat.limits.y, damp_decay);
    s_w = clamp(max(sw_pore, drained), 0.0, 1.0);

    let phi_g = max(gl_sum / wt_sum, 0.85 * peak_w * phi_g_self);
    // Normalize phi_glaze above microscopic ~1.5% cold-fringe refreezing so
    // warm/cold pours don't get a glossy rim while true freezing builds 1.0 crust.
    let g_new = smoothstep(0.015, 0.12, phi_g);
    glaze = select(g_new, max(glaze * 0.98, g_new), g_new > 0.0);

    let dye_tri = dye_sum / wt_sum;
    let pd_self = dye_in[flat];
    let dye_self = clamp(unpack_dye_mass(pd_self) / max(cap_self, 1e-12), 0.0, 1.0);
    let dye_eff = max(dye_tri, 0.70 * peak_w * dye_self);
    if (dye_eff > 1e-4 && cparams.stain_cfg.w > 0.0) {
      let gain = 1.0 + 0.45 * cparams.stain_cfg.w;
      let target_amt = clamp(1.0 - exp(-dye_eff * gain), 0.0, 1.0);
      let in_rgb = select(
        unpack_dye_rgb(pd_self),
        rgb_sum / max(dye_sum, 1e-8),
        dye_sum > 1e-6,
      );
      if (target_amt > stain_amt) {
        let add = target_amt - stain_amt;
        stain_rgb = (stain_rgb * stain_amt + in_rgb * add) / max(target_amt, 1e-6);
        stain_amt = target_amt;
      }
    }
  }

  // Exact mass-conserving Stefan ice melting from melt_budget[flat].
  var new_attr = attr;
  var sa = p_strain_a[i];
  let old_fill = fill_of(attr);
  let m_full = mat.bond.z * frame.unit.w;
  let m_p = m_full * old_fill;
  if (m_p > 0.0 && atomicLoad(&melt_budget[flat]) > 0u) {
    let inv_mu = cparams.phys.y;
    let req_q = max(1u, u32(clamp(round(m_p * inv_mu), 1.0, 2.0e9)));
    let granted_q = try_claim_melt(flat, req_q);
    if (granted_q > 0u) {
      let frac_lost = f32(granted_q) / f32(req_q);
      let new_fill = old_fill * (1.0 - frac_lost);
      if (granted_q >= req_q || new_fill < 0.06) {
        // Entire ice grain melted -> remove solid particle, credit exact mass!
        new_attr = DEAD;
        atomicAdd(&melt_actual[flat], req_q);
        melt = 1.0;
      } else {
        let fill_q = clamp(u32(round(new_fill * 1023.0)), 1u, 1023u);
        let quant_fill = f32(fill_q) / 1023.0;
        let lost_fill = max(old_fill - quant_fill, 0.0);
        let lost_q = u32(clamp(round(m_full * lost_fill * inv_mu), 0.0, 2.0e9));
        if (lost_q > 0u) {
          atomicAdd(&melt_actual[flat], lost_q);
        }
        new_attr = (attr & ~(1023u << 8u)) | (fill_q << 8u);
        melt = clamp(melt + frac_lost * (1.0 - melt), 0.0, 0.99);
        sa.w = min(1.0, sa.w + frac_lost * 1.2);
      }
    }
  }

  // Free-surface contact staining (e.g. ponded blood on saturated/glazed snow)
  // and jet dynamic-pressure bond fracture.
  if (new_attr != DEAD && (cparams.liq_dims.w & 1u) != 0u) {
    let liq = sample_liquid_contact(world_p);
    if (liq.occ > 0.01) {
      let dt = cparams.extra.w;
      // Sample free-surface liquid bilinearly in XY at this particle's own Z
      // slice: avoids blocky horizontal cell edges while still preventing
      // pre-staining of snow beneath a still-airborne droplet above it.
      let lz_u = cparams.overlap_min.z + u32(lc.z);
      var own_occ = 0.0;
      var own_wt = 0.0;
      for (var k = 0u; k < 4u; k++) {
        let ox_i = i32(k & 1u);
        let oy_i = i32((k >> 1u) & 1u);
        let cx_i = b0.x + ox_i;
        let cy_i = b0.y + oy_i;
        if (cx_i < 0 || cy_i < 0 || cx_i >= ov_sz.x || cy_i >= ov_sz.y) { continue; }
        let wx = select(1.0 - fr.x, fr.x, ox_i == 1);
        let wy = select(1.0 - fr.y, fr.y, oy_i == 1);
        let w = wx * wy;
        if (w <= 1e-4) { continue; }
        let lv = liq_cell_velocity(cparams.overlap_min.x + u32(cx_i), cparams.overlap_min.y + u32(cy_i), lz_u);
        own_occ += w * lv.w;
        own_wt += w;
      }
      let own_liq_w = select(0.0, own_occ / own_wt, own_wt > 1e-4);
      if (own_liq_w > 0.06 && cparams.phys.w > 0.0 && cparams.stain_cfg.w > 0.0 && glaze < 0.7) {
        let add = cparams.stain_cfg.w * 0.45 * cparams.phys.w * own_liq_w * dt * (1.0 - glaze);
        let in_rgb = clamp(cparams.stain_cfg.xyz, vec3(0.0), vec3(1.0));
        let tot = stain_amt + add;
        if (tot > 1e-6) {
          stain_rgb = (stain_rgb * stain_amt + in_rgb * add) / tot;
          stain_amt = min(1.0, stain_amt + add * (1.0 - 0.5 * stain_amt));
        }
      }
      let v_rel = liq.vel - s_motion[i].xyz;
      let q_dyn = 0.5 * rho_l * dot(v_rel, v_rel) * liq.occ * max(cparams.rates.x, 0.0);
      let strength = max(mat.strength.w * 0.5 * (1.0 + 2.0 * glaze), 120.0);
      if (q_dyn > strength * 0.25) {
        sa.w = min(1.0, sa.w + clamp((q_dyn / strength) * dt * 2.2, 0.0, 0.85));
      }
    }
  }

  p_strain_a[i] = sa;
  wet_out[i] = pack_ws(s_w, glaze, stain_amt, stain_rgb, melt);
  if (new_attr != attr) {
    p_strain_b[i] = vec4<f32>(sb.xyz, bitcast<f32>(new_attr));
  }
}

// ============================================================================
// 10. Commit exact melted ice mass into 0 C pore meltwater (diluting T & dye)
//     and refund any unspent melt_budget back to pore sensible heat.
// ============================================================================
@compute @workgroup_size(64)
fn commit_meltwater(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let total = cparams.overlap_size.x * cparams.overlap_size.y * cparams.overlap_size.z;
  if (flat >= total) { return; }

  let act_q = atomicLoad(&melt_actual[flat]);
  let rem_q = atomicLoad(&melt_budget[flat]);
  if (act_q == 0u && rem_q == 0u) { return; }

  let mu = cparams.phys.x;
  let dm_melt = f32(act_q) * mu;
  let dm_unspent = f32(rem_q) * mu;
  let c_liq = max(cparams.thermal.w, 1000.0);
  let melt_rate = max(cparams.rates.z, 1e-4);

  let ps = pore_out[flat];
  let m_old = max(ps.x, 0.0);
  let m_new = m_old + dm_melt;
  // Melted ice enters at 0 C; any unspent budget returns its latent heat.
  let q_refund = select(0.0, (dm_unspent * L_FUSION) / melt_rate, cparams.rates.z > 0.0);
  let q_new = m_old * ps.y * c_liq + q_refund;
  let t_new = select(0.0, clamp(q_new / max(m_new * c_liq, 1e-12), -60.0, 120.0), m_new > 1e-12);
  pore_out[flat] = vec4<f32>(m_new, t_new, ps.z, ps.w);
}

// ============================================================================
// 11. Saturation- & cavity-driven exfiltration into inactive FLIP particle
//     slots (zero CPU round-trips; exact mass conservation; born at t_pore!).
// ============================================================================
@compute @workgroup_size(128)
fn collect_dead_slots(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let pid = gid.x + gid.y * (nwg.x * 128u);
  let count = min(cparams.overlap_size.w, arrayLength(&liq_particles));
  if (pid >= count) { return; }
  let flags = bitcast<u32>(liq_particles[pid].c2_flags.w);
  if ((flags & 1u) != 0u) { return; }
  let slot = atomicAdd(&dead_meta[0], 1u);
  if (slot < arrayLength(&dead_slots)) {
    dead_slots[slot] = pid;
  }
}

@compute @workgroup_size(64)
fn exfiltrate_pore_liquid(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let flat = gid.x + gid.y * (nwg.x * 64u);
  let ox = cparams.overlap_size.x;
  let oy = cparams.overlap_size.y;
  let oz = cparams.overlap_size.z;
  let total = ox * oy * oz;
  if (flat >= total) { return; }

  let dead_total = min(atomicLoad(&dead_meta[0]), arrayLength(&dead_slots));
  if (dead_total == 0u) { return; }

  let ps = pore_out[flat];
  let m_pore = max(ps.x, 0.0);
  let rest_pmass = cparams.sub.w;
  if (m_pore < rest_pmass || rest_pmass <= 0.0) { return; }

  let lx = i32(flat % ox);
  let ly = i32((flat / ox) % oy);
  let lz = i32(flat / (ox * oy));
  let slice = ox * oy;
  let ldx = cparams.liq_min_dx.w;
  let v_c = ldx * ldx * ldx;
  let rho_l = cparams.liq_max_rho.w;
  let sc = snow_cell[flat];

  var m_ex = 0.0;
  var spawn_z = lz;

  if (sc.y < 0.06 && sc.x <= 1e-9) {
    // Open melted-out cavity: exfiltrate once water reaches impermeable ground
    // or a saturated/glazed snow floor below (otherwise Darcy drains it down).
    var supported = lz == 0;
    if (!supported) {
      let bidx = flat - slice;
      let sc_b = snow_cell[bidx];
      if (is_static_ground(lx, ly, lz - 1, sc_b)) {
        supported = true;
      } else if (sc_b.y >= 0.06 && (sc_b.z >= 0.45 * sc_b.y || sc_b.w <= 1e-6)) {
        supported = true;
      }
    }
    if (supported && !is_static_ground(lx, ly, lz, sc)) {
      m_ex = m_pore;
      spawn_z = lz;
    }
  } else {
    // Over-saturated snow cell (e.g. meltwater/compaction exceeded pore space)
    // with open air directly above -> seep excess out onto the cavity floor.
    let cap = cell_pore_capacity(sc.x, sc.y, max(ps.z, 0.0), v_c, rho_l);
    if (m_pore > cap * 1.03 && lz + 1 < i32(oz)) {
      let aidx = flat + slice;
      let sc_a = snow_cell[aidx];
      if (sc_a.y < 0.12 && !is_static_ground(lx, ly, lz + 1, sc_a)) {
        m_ex = m_pore - cap;
        spawn_z = lz + 1;
      }
    }
  }

  if (m_ex < rest_pmass) { return; }
  let want = min(u32(floor(m_ex / rest_pmass)), 8u);
  let base = atomicAdd(&dead_meta[1], want);
  if (base >= dead_total) { return; }
  let got = min(want, dead_total - base);

  let gx = cparams.overlap_min.x + u32(lx);
  let gy = cparams.overlap_min.y + u32(ly);
  let gz = cparams.overlap_min.z + u32(spawn_z);
  let cell_min = cparams.liq_min_dx.xyz + vec3<f32>(f32(gx), f32(gy), f32(gz)) * ldx;
  let vol = rest_pmass / max(rho_l, 1.0);
  let flags = encode_liq_temp(1u, ps.y);

  for (var k = 0u; k < got; k++) {
    let pid = dead_slots[base + k];
    let h0 = hash_u32(flat * 747796405u ^ (k + 1u) * 2891336453u ^ frame.control.x * 1664525u);
    let h1 = hash_u32(h0 ^ 0x9e3779b9u);
    let h2 = hash_u32(h1 ^ 0x85ebca6bu);
    let j = vec3<f32>(
      0.18 + 0.64 * (f32(h0 & 1023u) / 1023.0),
      0.18 + 0.64 * (f32(h1 & 1023u) / 1023.0),
      0.15 + 0.55 * (f32(h2 & 1023u) / 1023.0),
    );
    var np: LiqParticle;
    np.pos_mass = vec4<f32>(cell_min + j * ldx, rest_pmass);
    np.vel_vol = vec4<f32>(0.0, 0.0, -0.02, vol);
    np.c0_wet = vec4<f32>(0.0);
    np.c1_age = vec4<f32>(0.0, 0.0, 0.0, 1e-4);
    np.c2_flags = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(flags));
    liq_particles[pid] = np;
  }

  let spawned_mass = f32(got) * rest_pmass;
  let m_rem = max(0.0, m_pore - spawned_mass);
  let keep = m_rem / max(m_pore, 1e-12);
  pore_out[flat] = vec4<f32>(m_rem, ps.y, ps.z, ps.w);
  let pd = dye_out[flat];
  dye_out[flat] = pack_dye(unpack_dye_mass(pd) * keep, unpack_dye_rgb(pd));
}

// ============================================================================
// 12. Liquid -> Snow Grid Momentum Impulse (runs after grid.settle per substep)
// ============================================================================
@compute @workgroup_size(64)
fn liquid_to_snow_grid(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  if ((cparams.liq_dims.w & 1u) == 0u || cparams.rates.x <= 0.0) { return; }
  let slot = wg.x + wg.y * ROW;
  let at = slot * 64u + li;
  let g = g_grid[at];
  if (g.w <= 0.0) { return; }

  let node = vec3<f32>(unpage(g_keys[slot], frame.pages.xyz) * 4u + vec3(li & 3u, (li >> 2u) & 3u, li >> 4u));
  let x = frame.origin_dx.xyz + node * frame.origin_dx.w;
  let liq = sample_liquid_contact(x);
  if (liq.occ <= 0.005) { return; }

  let step_dt = cparams.extra.z;
  let v_snow = g.xyz * frame.unit.y;
  let v_rel = liq.vel - v_snow;
  let rel_spd = length(v_rel);

  let sp = 0.5 * frame.origin_dx.w;
  let snow_rho = max(frame.unit.w / max(sp * sp * sp, 1e-9), 80.0);
  let rho_ratio = clamp(cparams.liq_max_rho.w / snow_rho, 0.5, 8.0);

  let k_drag = cparams.rates.x * liq.occ * (4.0 + 5.0 * rel_spd) * rho_ratio;
  let alpha = 1.0 - exp(-k_drag * step_dt);
  var v_new = v_snow + alpha * v_rel;

  let spd_pre = length(liq.vel);
  if (spd_pre > 1.2) {
    let jet_dir = liq.vel / max(spd_pre, 1e-5);
    let lateral = liq.outward_dir - jet_dir * dot(liq.outward_dir, jet_dir);
    let lat_len = length(lateral);
    if (lat_len > 0.05) {
      let rim_dir = normalize(lateral / lat_len - 0.22 * jet_dir);
      let eject_target = rim_dir * (spd_pre * 0.72);
      let eject_alpha = 1.0 - exp(-cparams.rates.x * liq.occ * 6.0 * rho_ratio * step_dt);
      v_new = mix(v_new, eject_target, eject_alpha * 0.55);
    }
  }

  var v_cell = v_new / frame.unit.y;
  let fastest = max(abs(v_cell.x), max(abs(v_cell.y), abs(v_cell.z)));
  if (fastest > 0.5) {
    v_cell *= 0.5 / fastest;
  }
  g_grid[at] = vec4<f32>(v_cell, g.w);
}

// ============================================================================
// 13. Tight 1-cell grain-level capillary rim feathering (keeps untouched snow
//     strictly 0.0 white even over long multi-second runs).
// ============================================================================
@compute @workgroup_size(256)
fn wick_stain(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  let wick = cparams.extra.x;
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= counters_buf[0]) { return; }

  let own = wet_in[i];
  if (wick <= 0.0) {
    wet_out[i] = own;
    return;
  }

  let s_dx = frame.origin_dx.w;
  let world_p = frame.origin_dx.xyz + (vec3<f32>(s_place[i].xyz) / FX) * s_dx;
  let pad = 3.0 * s_dx;
  if (any(world_p < cparams.liq_min_dx.xyz - pad) || any(world_p > cparams.liq_max_rho.xyz + pad)) {
    wet_out[i] = own;
    return;
  }

  let own_wg = unpack_ws_wg(own);
  let own_stain = unpack_ws_stain_amt(own);
  let own_rgb = unpack_ws_rgb(own);
  let own_melt = unpack_ws_melt(own);
  // Frozen glaze stops capillary wicking.
  if (own_wg.y > 0.5) {
    wet_out[i] = own;
    return;
  }

  let sc = vec3<f32>(s_place[i].xyz) / FX;
  // s_cells bins are offset by HALF_CELL (0.5 cell) via block_of().
  let base = vec3<i32>(floor(sc - 0.5));
  let pages = frame.pages.xyz;
  let max_cell = vec3<i32>(pages * 4u) - 1;
  let r_wick_sq = 1.35 * 1.35;

  var max_wet = own_wg.x;
  var max_stain = own_stain;
  var rgb_sum = vec3<f32>(0.0);
  var rgb_w = 0.0;

  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx_i = -1; dx_i <= 1; dx_i++) {
        let c = base + vec3<i32>(dx_i, dy, dz);
        if (any(c < vec3<i32>(0)) || any(c > max_cell)) { continue; }
        let b = vec3<u32>(c) >> vec3(2u);
        let slot = s_full_pages[page_of(b, pages)];
        if (slot == 0u) { continue; }
        let l = vec3<u32>(c) & vec3(3u);
        let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
        let start = s_cells[bin];
        let end = s_cells[bin + 1u];
        for (var n = start; n < end; n++) {
          let dp = vec3<f32>(s_place[n].xyz) / FX - sc;
          let d2 = dot(dp, dp);
          if (d2 >= r_wick_sq) { continue; }
          let s = 1.0 - d2 / r_wick_sq;
          let fall = s * s;
          let nb = wet_in[n];
          let nb_w = unpack_ws_wg(nb).x * fall;
          let nb_s = unpack_ws_stain_amt(nb) * fall;
          if (nb_w > max_wet) { max_wet = nb_w; }
          if (nb_s > max_stain) { max_stain = nb_s; }
          if (nb_s > 0.05) {
            rgb_sum += nb_s * unpack_ws_rgb(nb);
            rgb_w += nb_s;
          }
        }
      }
    }
  }

  let rate = clamp(wick * cparams.extra.w * 4.0, 0.0, 0.30);
  let target_wet = max(max_wet - 0.28, 0.0) * 0.58;
  let target_stain = max(max_stain - 0.24, 0.0) * 0.62;
  let new_wet = select(own_wg.x, mix(own_wg.x, target_wet, rate), target_wet > own_wg.x);
  var new_stain = own_stain;
  var new_rgb = own_rgb;
  if (target_stain > own_stain && rgb_w > 1e-6) {
    let nb_rgb = rgb_sum / rgb_w;
    let added = (target_stain - own_stain) * rate;
    new_rgb = (new_rgb * own_stain + nb_rgb * added) / max(own_stain + added, 1e-6);
    new_stain = own_stain + added;
  }
  wet_out[i] = pack_ws(new_wet, own_wg.y, new_stain, new_rgb, own_melt);
}