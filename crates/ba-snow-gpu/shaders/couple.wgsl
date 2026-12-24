// Two-way GPU coupling kernels between ba-fluid-gpu (liquid) and ba-snow-gpu (snow),
// including physical thermal phase-change melting (latent heat of fusion 334 kJ/kg),
// liquid cooling downslope, porous slush sinking, and localized capillary staining.
// Zero CPU round-trips; only compiled and dispatched when coupling is enabled.

struct CoupleParams {
  liq_dims: vec4<u32>,     // lnx, lny, lnz, has_liquid | (has_impact<<1) | (has_temp<<2)
  liq_min_dx: vec4<f32>,   // lmin_x, lmin_y, lmin_z, ldx
  liq_max_rho: vec4<f32>,  // lmax_x, lmax_y, lmax_z, liq_rest_density
  overlap_min: vec4<u32>,  // lo_x, lo_y, lo_z, snow_particle_count
  overlap_size: vec4<u32>, // ox, oy, oz, snow_full_blocks
  rates: vec4<f32>,        // momentum_transfer, wet_rate, melt_rate, porosity_drag
  stain_cfg: vec4<f32>,    // stain_r, stain_g, stain_b, stain_absorption
  extra: vec4<f32>,        // stain_wicking, solid_threshold, step_dt, frame_dt
  thermal: vec4<f32>,      // liquid_temp_c, snow_temp_c, thermal_conductance, energy_ratio
};

const COUPLE_SDF_FAR: f32 = 1e6;

fn pack_stain_zw(rgb: vec3<f32>, melt: f32) -> vec2<f32> {
  let c = clamp(rgb, vec3(0.0), vec3(1.0));
  let m = clamp(melt, 0.0, 1.0);
  return vec2(
    bitcast<f32>(pack2x16unorm(vec2(c.x, c.y))),
    bitcast<f32>(pack2x16unorm(vec2(c.z, m))),
  );
}

fn unpack_stain_rgb(ws: vec4<f32>) -> vec3<f32> {
  let rg = unpack2x16unorm(bitcast<u32>(ws.z));
  let bm = unpack2x16unorm(bitcast<u32>(ws.w));
  return vec3(rg.x, rg.y, bm.x);
}

fn unpack_melt(ws: vec4<f32>) -> f32 {
  return unpack2x16unorm(bitcast<u32>(ws.w)).y;
}

fn pack_snow_wall_material(porosity_drag: f32, slush_frac: f32) -> f32 {
  // Matches ba-fluid-gpu collider_sdf.wgsl wall material ABI:
  // bit 0: has_wall, bit 1: sticky, bit 2: adh override, bit 3: fric override
  // bits 4..16: adh * 20, bits 17..29: fric * 100
  let adh = clamp(4.0 + 0.20 * porosity_drag + 6.0 * slush_frac, 0.0, 45.0);
  let fric = clamp(0.50 + 0.04 * porosity_drag + 0.65 * slush_frac, 0.2, 2.5);
  var bits: u32 = 1u | 2u | 4u | 8u;
  let qa = u32(clamp(round(adh * 20.0), 0.0, 8191.0));
  let qf = u32(clamp(round(fric * 100.0), 0.0, 8191.0));
  bits = bits | ((qa & 8191u) << 4u) | ((qf & 8191u) << 17u);
  return bitcast<f32>(bits);
}

// ============================================================================
// 1. Reorder WetStain alongside layout.move_particles & full.move_particles
// ============================================================================
@group(0) @binding(0) var<storage, read> wet_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> wet_out: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> spot_buf: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> counters_buf: array<u32>;
@group(0) @binding(4) var<storage, read> blocks_buf: array<Block>;
@group(0) @binding(5) var<storage, read> bins_or_cells: array<u32>;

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
// 2. Snow -> Liquid: rasterize snow solid fraction (accounting for melted ice
//    voids & wet porous slush!), velocity & porosity into liquid overlap grid,
//    then derive smooth outward normal & signed distance so blood sinks INTO
//    melted cavities instead of floating over a flat slab!
// ============================================================================
@group(0) @binding(6) var<uniform> frame: Frame;
@group(0) @binding(7) var<uniform> cparams: CoupleParams;
@group(0) @binding(8) var<storage, read> s_place: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read> s_strain_b: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> s_motion: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> s_full_pages: array<u32>;
@group(0) @binding(12) var<storage, read> s_cells: array<u32>;
@group(0) @binding(13) var<storage, read_write> snow_frac: array<f32>;
@group(0) @binding(14) var<storage, read_write> dyn_sdf: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> dyn_vel: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> dyn_porosity: array<f32>;
@group(0) @binding(26) var<storage, read_write> liq_temp: array<f32>;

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
  let lnx = cparams.liq_dims.x;
  let lny = cparams.liq_dims.y;
  let lnz = cparams.liq_dims.z;
  if (gx >= lnx || gy >= lny || gz >= lnz) { return; }

  let liq_idx = gx + gy * lnx + gz * lnx * lny;
  let ldx = cparams.liq_min_dx.w;
  let p = cparams.liq_min_dx.xyz + (vec3<f32>(f32(gx), f32(gy), f32(gz)) + 0.5) * ldx;

  let s_dx = frame.origin_dx.w;
  let sc = (p - frame.origin_dx.xyz) / s_dx;
  let max_sc = vec3<f32>(frame.pages.xyz * 4u) - 1.0;

  var solid_w = 0.0;
  var slush_w = 0.0;
  var vel_sum = vec3(0.0);
  var total_w = 0.0;
  if (all(sc >= vec3(1.0)) && all(sc <= max_sc - 1.0)) {
    // Tighter kernel (1.15x) so the liquid barrier sits right at the physical
    // snow surface rather than hovering on an air cushion above it.
    let h = max(1.15 * ldx, 1.15 * s_dx);
    let inv_h2 = 1.0 / (h * h);
    let rad = clamp(i32(ceil(h / s_dx)), 1, 4);
    let base = vec3<i32>(floor(sc));
    let pages = frame.pages.xyz;
    let max_cell = vec3<i32>(pages * 4u) - 1;
    let lo = max(base - rad, vec3(0));
    let hi = min(base + rad, max_cell);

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
            let d = p - xp;
            let r2 = dot(d, d);
            if (r2 >= h * h) { continue; }
            let s = 1.0 - r2 * inv_h2;
            let k = s * s * s;
            let fill = max(fill_of(attr), 0.05);
            let ws = wet_in[n];
            let melt_v = unpack_melt(ws);
            let wet_v = ws.x;
            // Melted / soaked slush loses rigid solid support so warm blood
            // sinks INTO the melting pit and porous cavities!
            let eff_solid = fill * (1.0 - 0.82 * melt_v) * (1.0 - 0.22 * wet_v);
            let w_raw = k * fill;
            solid_w += k * eff_solid;
            slush_w += k * fill * max(wet_v, melt_v);
            vel_sum += w_raw * s_motion[n].xyz;
            total_w += w_raw;
          }
        }
      }
    }
    let ratio = h / s_dx;
    let full_w = 5.106 * ratio * ratio * ratio;
    let frac = clamp(solid_w / max(full_w, 1e-4), 0.0, 1.5);
    let slush_frac = select(0.0, clamp(slush_w / max(total_w, 1e-5), 0.0, 1.0), total_w > 1e-5);
    snow_frac[flat] = frac;
    let avg_v = select(vec3(0.0), vel_sum / max(total_w, 1e-6), total_w > 1e-6);
    let mat_packed = select(0.0, pack_snow_wall_material(cparams.rates.w, slush_frac), total_w > 0.01 * full_w);
    dyn_vel[liq_idx] = vec4(avg_v, mat_packed);

    // Porous drag peaks in loose snow fringes AND inside soaked/melting slush
    // (where cooled liquid seeps slowly through porous ice grains!).
    let thresh = clamp(cparams.extra.y, 0.08, 0.75);
    let fringe = smoothstep(0.015, thresh, frac) * (1.0 - smoothstep(thresh, thresh * 1.6, frac));
    let cooled = 1.0 - clamp(liq_temp[flat] / max(cparams.thermal.x, 1.0), 0.0, 1.0);
    let slush_drag = slush_frac * (0.65 + 0.85 * cooled) * smoothstep(0.02, 0.25, total_w / max(full_w, 1e-4));
    dyn_porosity[liq_idx] = clamp(max(fringe, slush_drag), 0.0, 1.5);
  } else {
    snow_frac[flat] = 0.0;
    dyn_vel[liq_idx] = vec4(0.0);
    dyn_porosity[liq_idx] = 0.0;
  }
}

fn fetch_snow_frac(lx: i32, ly: i32, lz: i32, ox: u32, oy: u32, oz: u32) -> f32 {
  if (lx < 0 || ly < 0 || lz < 0 || lx >= i32(ox) || ly >= i32(oy) || lz >= i32(oz)) {
    return 0.0;
  }
  return snow_frac[u32(lx) + u32(ly) * ox + u32(lz) * ox * oy];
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
  let gx = cparams.overlap_min.x + u32(lx);
  let gy = cparams.overlap_min.y + u32(ly);
  let gz = cparams.overlap_min.z + u32(lz);
  let lnx = cparams.liq_dims.x;
  let lny = cparams.liq_dims.y;
  let lnz = cparams.liq_dims.z;
  if (gx >= lnx || gy >= lny || gz >= lnz) { return; }

  let liq_idx = gx + gy * lnx + gz * lnx * lny;
  let thresh = clamp(cparams.extra.y, 0.08, 0.75);
  let f_raw = snow_frac[flat];
  let fx_p = fetch_snow_frac(lx + 1, ly, lz, ox, oy, oz);
  let fx_m = fetch_snow_frac(lx - 1, ly, lz, ox, oy, oz);
  let fy_p = fetch_snow_frac(lx, ly + 1, lz, ox, oy, oz);
  let fy_m = fetch_snow_frac(lx, ly - 1, lz, ox, oy, oz);
  let fz_p = fetch_snow_frac(lx, ly, lz + 1, ox, oy, oz);
  let fz_m = fetch_snow_frac(lx, ly, lz - 1, ox, oy, oz);
  let max_nb = max(max(max(fx_p, fx_m), max(fy_p, fy_m)), max(fz_p, fz_m));

  if (f_raw < 0.005 && max_nb < 0.05) {
    dyn_sdf[liq_idx] = vec4(0.0, 0.0, 1.0, COUPLE_SDF_FAR);
    return;
  }

  // Smooth 3x3x3 Gaussian filter eliminates voxel stair-stepping on sloped snowpacks
  // while preserving crisp melted cavities and steep pit walls.
  var f_smooth = 0.0;
  var g_acc = vec3(0.0);
  for (var dz = -1; dz <= 1; dz++) {
    let wz = select(1.0, 2.0, dz == 0);
    for (var dy = -1; dy <= 1; dy++) {
      let wy = select(1.0, 2.0, dy == 0);
      for (var dx_i = -1; dx_i <= 1; dx_i++) {
        let wx = select(1.0, 2.0, dx_i == 0);
        let fv = fetch_snow_frac(lx + dx_i, ly + dy, lz + dz, ox, oy, oz);
        let w = wx * wy * wz;
        f_smooth += w * fv;
        g_acc += vec3(f32(dx_i) * wy * wz, f32(dy) * wx * wz, f32(dz) * wx * wy) * fv;
      }
    }
  }
  let f0 = f_smooth / 64.0;
  let grad = g_acc / 32.0;
  let glen = length(grad);
  let normal = select(vec3(0.0, 0.0, 1.0), -grad / max(glen, 1e-6), glen > 1e-4);
  let slope = max(glen, 0.28);
  // Slight inward seating bias (0.20*ldx) in porous snow so blood meshes nest
  // cleanly inside the granular snow/slush pits instead of hovering above!
  let d_cells = clamp((thresh - f0) / slope + 0.20, -2.5, 2.5);
  let phi = d_cells * cparams.liq_min_dx.w;
  dyn_sdf[liq_idx] = vec4(normal, phi);
}

// ============================================================================
// Liquid sampling helpers (zero-copy direct read of ba-fluid-gpu MAC grid)
// ============================================================================
@group(0) @binding(17) var<storage, read> liq_vel: array<vec4<f32>>;
@group(0) @binding(18) var<storage, read> liq_vel_prev: array<vec4<f32>>;

struct LiqSample {
  vel: vec3<f32>,
  vel_post: vec3<f32>,
  occ: f32,
  outward_dir: vec3<f32>,
  temp_c: f32,
};

fn liq_face_idx(x: u32, y: u32, z: u32) -> u32 {
  let fx = cparams.liq_dims.x + 1u;
  let fy = cparams.liq_dims.y + 1u;
  return x + y * fx + z * fx * fy;
}

struct LiqCell {
  vel: vec3<f32>,
  vel_post: vec3<f32>,
  occ: f32,
};

fn liq_cell_velocity(cx: u32, cy: u32, cz: u32) -> LiqCell {
  var r: LiqCell;
  let i000 = liq_face_idx(cx, cy, cz);
  let i100 = liq_face_idx(cx + 1u, cy, cz);
  let i010 = liq_face_idx(cx, cy + 1u, cz);
  let i001 = liq_face_idx(cx, cy, cz + 1u);

  let v000 = liq_vel[i000];
  let occ_end = clamp(v000.w, 0.0, 1.5);
  let v_post = vec3(
    0.5 * (v000.x + liq_vel[i100].x),
    0.5 * (v000.y + liq_vel[i010].y),
    0.5 * (v000.z + liq_vel[i001].z),
  );

  if ((cparams.liq_dims.w & 2u) != 0u) {
    let cidx = cx + cy * cparams.liq_dims.x + cz * cparams.liq_dims.x * cparams.liq_dims.y;
    let acc = liq_vel_prev[cidx];
    let occ_acc = clamp(acc.w, 0.0, 1.5);
    let occ = max(occ_end, occ_acc);
    if (occ <= 0.003) {
      return r;
    }
    let v_acc = select(v_post, acc.xyz / max(acc.w, 1e-5), acc.w > 0.003);
    r.vel = select(v_post, 0.75 * v_acc + 0.25 * v_post, acc.w > 0.003);
    r.vel_post = v_post;
    r.occ = occ;
    return r;
  }

  if (occ_end <= 0.003) {
    return r;
  }
  let p000 = liq_vel_prev[i000];
  let pbits = bitcast<u32>(p000.w);
  let v_pre = vec3(
    0.5 * (p000.x + liq_vel_prev[i100].x),
    0.5 * (p000.y + liq_vel_prev[i010].y),
    0.5 * (p000.z + liq_vel_prev[i001].z),
  );
  r.vel = select(v_post, 0.70 * v_pre + 0.30 * v_post, (pbits & 7u) != 0u);
  r.vel_post = v_post;
  r.occ = occ_end;
  return r;
}

fn read_cell_temp(cx: u32, cy: u32, cz: u32) -> f32 {
  let src_t = cparams.thermal.x;
  if ((cparams.liq_dims.w & 4u) == 0u) {
    return src_t;
  }
  let lo = cparams.overlap_min.xyz;
  let sz = cparams.overlap_size.xyz;
  if (cx < lo.x || cy < lo.y || cz < lo.z || cx >= lo.x + sz.x || cy >= lo.y + sz.y || cz >= lo.z + sz.z) {
    return src_t;
  }
  let flat = (cx - lo.x) + (cy - lo.y) * sz.x + (cz - lo.z) * sz.x * sz.y;
  let t = liq_temp[flat];
  return select(t, src_t, t <= -99.0);
}

fn sample_liquid_contact(world_p: vec3<f32>) -> LiqSample {
  var out: LiqSample;
  let ldx = cparams.liq_min_dx.w;
  let lmin = cparams.liq_min_dx.xyz;
  let lmax = cparams.liq_max_rho.xyz;
  if (any(world_p < lmin - 2.0 * ldx) || any(world_p > lmax + 2.0 * ldx)) {
    return out;
  }
  let g = (world_p - lmin) / ldx;
  let lnx = i32(cparams.liq_dims.x);
  let lny = i32(cparams.liq_dims.y);
  let lnz = i32(cparams.liq_dims.z);
  let base = vec3<i32>(floor(g));

  var best_occ = 0.0;
  var vel_sum = vec3(0.0);
  var post_sum = vec3(0.0);
  var temp_sum = 0.0;
  var w_sum = 0.0;
  var core_offset = vec3(0.0);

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
        if (s.occ <= 0.003) { continue; }
        let cell_p = lmin + (vec3<f32>(f32(cx), f32(cy), f32(cz)) + 0.5) * ldx;
        let diff = world_p - cell_p;
        let dist2 = dot(diff, diff) / (ldx * ldx);
        let kernel = 1.0 / (1.0 + 0.65 * dist2);
        let w = kernel * s.occ;
        vel_sum += w * s.vel;
        post_sum += w * s.vel_post;
        temp_sum += w * read_cell_temp(u32(cx), u32(cy), u32(cz));
        w_sum += w;
        best_occ = max(best_occ, s.occ * kernel);
        core_offset += w * diff;
      }
    }
  }
  if (w_sum > 1e-5) {
    out.vel = vel_sum / w_sum;
    out.vel_post = post_sum / w_sum;
    out.temp_c = temp_sum / w_sum;
    out.occ = clamp(best_occ, 0.0, 1.0);
    let dl = length(core_offset);
    out.outward_dir = select(vec3(0.0), core_offset / max(dl, 1e-6), dl > 1e-5);
  }
  return out;
}

// ============================================================================
// 2b. Liquid thermal field update: fresh fast jet replenishes liquid_temp_c;
//     stagnant or thin runoff in contact with cold/melting snow cools toward 0 C
// ============================================================================
@compute @workgroup_size(64)
fn update_liquid_temp(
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
  if (gx >= cparams.liq_dims.x || gy >= cparams.liq_dims.y || gz >= cparams.liq_dims.z) { return; }

  let src_t = cparams.thermal.x;
  let s = liq_cell_velocity(gx, gy, gz);
  if (s.occ <= 0.003) {
    // Empty air resets to sentinel (-100) so newly arriving warm blood enters hot!
    liq_temp[flat] = -100.0;
    return;
  }

  var cur_t = liq_temp[flat];
  if (cur_t <= -99.0) {
    cur_t = src_t;
  }

  // Check if snow is immediately adjacent (within 1 cell) to extract heat.
  let f0 = snow_frac[flat];
  let f_nb = max(
    max(fetch_snow_frac(i32(lx) + 1, i32(ly), i32(lz), ox, oy, oz),
        fetch_snow_frac(i32(lx) - 1, i32(ly), i32(lz), ox, oy, oz)),
    max(max(fetch_snow_frac(i32(lx), i32(ly) + 1, i32(lz), ox, oy, oz),
            fetch_snow_frac(i32(lx), i32(ly) - 1, i32(lz), ox, oy, oz)),
        max(fetch_snow_frac(i32(lx), i32(ly), i32(lz) + 1, ox, oy, oz),
            fetch_snow_frac(i32(lx), i32(ly), i32(lz) - 1, ox, oy, oz)))
  );
  let snow_contact = clamp(max(f0, f_nb), 0.0, 1.0);
  let dt = cparams.extra.w;
  let spd = length(s.vel);

  // Fast jet advection replenishes hot blood; thin slow pools against cold snow cool down!
  let replenish = clamp(spd * 0.45 * dt * 4.0, 0.0, 0.75);
  cur_t = mix(cur_t, src_t, replenish);

  // Cooling rate is inversely proportional to liquid thickness (thin films cool
  // rapidly; thick hot streams stay warm longer!).
  let thin_factor = 1.0 / max(s.occ, 0.12);
  let cool_rate = 0.22 * cparams.thermal.z * snow_contact * min(thin_factor, 4.5);
  cur_t = cur_t * exp(-cool_rate * dt);
  liq_temp[flat] = clamp(cur_t, 0.0, max(src_t, 0.0));
}

// ============================================================================
// 3. Liquid -> Snow Wake: wake sleeping snow blocks contacted by liquid
// ============================================================================
@group(0) @binding(19) var<storage, read> full_keys_buf: array<u32>;
@group(0) @binding(20) var<storage, read_write> stir_buf: array<atomic<u32>>;

@compute @workgroup_size(64)
fn wake_from_liquid(@builtin(global_invocation_id) id: vec3<u32>) {
  if ((cparams.liq_dims.w & 1u) == 0u) { return; }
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

  let step = max((hi - lo) / 3, vec3(1));
  var found_liquid = false;
  for (var z = lo.z; z <= hi.z && !found_liquid; z += step.z) {
    for (var y = lo.y; y <= hi.y && !found_liquid; y += step.y) {
      for (var x = lo.x; x <= hi.x; x += step.x) {
        let m = liq_vel[liq_face_idx(u32(x), u32(y), u32(z))].w;
        if (m > 0.004) {
          found_liquid = true;
          break;
        }
      }
    }
  }
  if (found_liquid) {
    let stamp = frame.control.x * 4u + 3u;
    if (atomicLoad(&stir_buf[key]) < stamp) {
      atomicMax(&stir_buf[key], stamp);
    }
  }
}

// ============================================================================
// 4. Liquid -> Snow Particles: thermal phase-change melting (334 kJ/kg latent
//    heat -> shrinks fill & removes fully melted ice as DEAD!), wetness,
//    localized stain absorption & jet dynamic-pressure bond fracture.
// ============================================================================
@group(0) @binding(21) var<storage, read_write> p_strain_a: array<vec4<f32>>;
@group(0) @binding(22) var<storage, read_write> p_strain_b: array<vec4<f32>>;
@group(0) @binding(23) var<storage, read> p_materials: array<Material>;

@compute @workgroup_size(256)
fn liquid_to_snow_particles(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  if ((cparams.liq_dims.w & 1u) == 0u) { return; }
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= counters_buf[1]) { return; }

  let sb = p_strain_b[i];
  let attr = bitcast<u32>(sb.w);
  if (attr == DEAD) { return; }

  let s_dx = frame.origin_dx.w;
  let world_p = frame.origin_dx.xyz + (vec3<f32>(s_place[i].xyz) / FX) * s_dx;
  let liq = sample_liquid_contact(world_p);
  if (liq.occ <= 0.004) { return; }

  let dt = cparams.extra.w; // frame_dt
  var ws = wet_out[i];
  var wetness = ws.x;
  var stain_amt = ws.y;
  var stain_rgb = unpack_stain_rgb(ws);
  var melt = unpack_melt(ws);

  // Boost sensitivity for isolated warm droplets/blobs so stray drops still
  // melt crisp recessed crimson pits instead of sitting on top!
  let contact = clamp(sqrt(liq.occ), 0.0, 1.0);

  // 1. Wetness & slush soaking
  let wet_rate = cparams.rates.y;
  if (wet_rate > 0.0) {
    wetness = min(1.0, wetness + wet_rate * contact * dt * (1.0 - 0.30 * wetness));
  }

  // 2. Dye / blood stain absorption
  let stain_rate = cparams.stain_cfg.w;
  if (stain_rate > 0.0) {
    let add = stain_rate * contact * dt;
    let target_rgb = clamp(cparams.stain_cfg.xyz, vec3(0.0), vec3(1.0));
    let total_w = stain_amt + add;
    if (total_w > 1e-6) {
      stain_rgb = (stain_rgb * stain_amt + target_rgb * add) / total_w;
    }
    stain_amt = min(1.0, stain_amt + add * (1.0 - 0.40 * stain_amt));
  }

  // 3. Physical Thermal Phase-Change Melting (latent heat L_f = 334 kJ/kg):
  //    Warm liquid (e.g. 37 C arterial blood) transfers heat into -4 C snow,
  //    dissolving solid ice mass (shrinking fill and removing melted grains as
  //    DEAD so deep ragged pits, channels, and droplet dimples melt into snow!).
  //    Cold liquid (~0.5 C) has near-zero delta_t -> melts virtually no snow!
  let melt_rate = cparams.rates.z;
  let cond = cparams.thermal.z;
  let delta_t = max(liq.temp_c, 0.0);
  var new_attr = attr;
  var sa = p_strain_a[i];
  let v_snow = s_motion[i].xyz;
  let v_rel = liq.vel - v_snow;
  let rel_spd = length(v_rel);

  if (melt_rate > 0.0 && cond > 0.0 && delta_t > 0.0) {
    // energy_ratio = 334 / (334 + 2.1 * max(-snow_temp_c, 0))
    let energy_ratio = cparams.thermal.w;
    // Granular spatial variation creates jagged, pitted, organic melt walls!
    let grain_var = 0.72 + 0.60 * noise_of(attr);
    // Convective Nusselt enhancement under moving streams + steady conduction under pools/droplets.
    let conv = 0.90 + 0.55 * min(rel_spd, 6.0);
    let dm = (delta_t / 37.0) * melt_rate * cond * energy_ratio * contact * conv * grain_var * dt * 1.65;
    melt = min(1.0, melt + dm);

    // Soften/break ice bonds as crystal bridges melt.
    sa.w = min(1.0, sa.w + dm * 1.4);

    if (melt >= 0.96) {
      // Solid ice grain has completely melted into meltwater/slush -> remove solid particle!
      new_attr = DEAD;
    } else {
      let rem_fill = clamp(1.0 - 0.82 * melt, 0.14, 1.0);
      let old_fill = fill_of(attr);
      let new_fill = min(old_fill, rem_fill);
      let fill_q = clamp(u32(round(new_fill * 1023.0)), 1u, 1023u);
      new_attr = (attr & ~(1023u << 8u)) | (fill_q << 8u);
    }
  }

  // 4. Jet dynamic pressure bond fracture (crater carving)
  let v2 = dot(v_rel, v_rel);
  let rho_liq = cparams.liq_max_rho.w;
  let q_dyn = 0.5 * rho_liq * v2 * liq.occ * max(cparams.rates.x, 0.0);
  let mat = p_materials[attr & 255u];
  let strength = max(mat.strength.w * 0.5, 120.0);
  if (q_dyn > strength * 0.25) {
    let dmg_add = clamp((q_dyn / strength) * dt * 2.5, 0.0, 0.85);
    sa.w = min(1.0, sa.w + dmg_add);
  }
  p_strain_a[i] = sa;

  let zw = pack_stain_zw(stain_rgb, melt);
  wet_out[i] = vec4(wetness, stain_amt, zw.x, zw.y);
  if (new_attr != attr) {
    p_strain_b[i] = vec4(sb.xyz, bitcast<f32>(new_attr));
  }
}

// ============================================================================
// 5. Liquid -> Snow Grid Momentum Impulse (runs after grid.settle per substep)
// ============================================================================
@group(0) @binding(24) var<storage, read> g_keys: array<u32>;
@group(0) @binding(25) var<storage, read_write> g_grid: array<vec4<f32>>;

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

  let k_drag = cparams.rates.x * liq.occ * (5.0 + 6.5 * rel_spd) * rho_ratio;
  let alpha = 1.0 - exp(-k_drag * step_dt);
  var v_new = v_snow + alpha * v_rel;

  let spd_pre = length(liq.vel);
  if (spd_pre > 0.6) {
    let jet_dir = liq.vel / max(spd_pre, 1e-5);
    var lateral = liq.outward_dir - jet_dir * dot(liq.outward_dir, jet_dir);
    let splash_lat = liq.vel_post - jet_dir * dot(liq.vel_post, jet_dir);
    if (length(splash_lat) > 0.1) {
      lateral = lateral + normalize(splash_lat) * 0.8;
    }
    let lat_len = length(lateral);
    if (lat_len > 0.05) {
      let rim_dir = normalize(lateral / lat_len - 0.25 * jet_dir);
      let eject_target = rim_dir * (spd_pre * 0.85);
      let eject_alpha = 1.0 - exp(-cparams.rates.x * liq.occ * 8.0 * rho_ratio * step_dt);
      v_new = mix(v_new, eject_target, eject_alpha * 0.65);
    }
  }

  var v_cell = v_new / frame.unit.y;
  let fastest = max(abs(v_cell.x), max(abs(v_cell.y), abs(v_cell.z)));
  if (fastest > 0.5) {
    v_cell *= 0.5 / fastest;
  }
  g_grid[at] = vec4(v_cell, g.w);
}

// ============================================================================
// 6. Tight Localized Capillary Wicking: feathers wetness & stain 1-2 cells
//    around soaked melt rims while strictly clamping untouched snow to 0.0!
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
  if (wick <= 0.0 || (cparams.liq_dims.w & 1u) == 0u) {
    wet_out[i] = own;
    return;
  }

  let s_dx = frame.origin_dx.w;
  let world_p = frame.origin_dx.xyz + (vec3<f32>(s_place[i].xyz) / FX) * s_dx;
  let pad = 4.0 * s_dx;
  if (any(world_p < cparams.liq_min_dx.xyz - pad) || any(world_p > cparams.liq_max_rho.xyz + pad)) {
    wet_out[i] = own;
    return;
  }

  let sc = (world_p - frame.origin_dx.xyz) / s_dx;
  let base = vec3<i32>(floor(sc));
  let pages = frame.pages.xyz;
  let max_cell = vec3<i32>(pages * 4u) - 1;

  var max_wet = own.x;
  var max_stain = own.y;
  var rgb_sum = vec3(0.0);
  var rgb_w = 0.0;
  var samples = 0u;

  for (var dz = -1; dz <= 1 && samples < 24u; dz++) {
    for (var dy = -1; dy <= 1 && samples < 24u; dy++) {
      for (var dx_i = -1; dx_i <= 1 && samples < 24u; dx_i++) {
        let c = base + vec3(dx_i, dy, dz);
        if (any(c < vec3(0)) || any(c > max_cell)) { continue; }
        let b = vec3<u32>(c) >> vec3(2u);
        let slot = s_full_pages[page_of(b, pages)];
        if (slot == 0u) { continue; }
        let l = vec3<u32>(c) & vec3(3u);
        let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
        let start = s_cells[bin];
        let end = min(s_cells[bin + 1u], start + 2u);
        for (var n = start; n < end && samples < 24u; n++) {
          let nb = wet_in[n];
          if (nb.x > max_wet) { max_wet = nb.x; }
          if (nb.y > max_stain) { max_stain = nb.y; }
          if (nb.y > 0.20) {
            rgb_sum += nb.y * unpack_stain_rgb(nb);
            rgb_w += nb.y;
          }
          samples += 1u;
        }
      }
    }
  }

  // Strict capillary threshold: only wicks 1-2 cells (~2-4 cm) from saturated
  // slush (max_stain > 0.25), decaying to exact 0.0 beyond ~3 cm so untouched
  // snow stays 100% crisp cold white even over long multi-second simulations!
  let rate = clamp(wick * cparams.extra.w * 5.0, 0.0, 0.35);
  let target_wet = max(max_wet - 0.20, 0.0) * 0.70;
  let target_stain = max(max_stain - 0.24, 0.0) * 0.65;
  let new_wet = select(own.x, mix(own.x, target_wet, rate), target_wet > own.x);
  var new_stain = own.y;
  var new_rgb = unpack_stain_rgb(own);
  if (target_stain > own.y && rgb_w > 1e-6) {
    let nb_rgb = rgb_sum / rgb_w;
    let added = (target_stain - own.y) * rate;
    new_rgb = (new_rgb * own.y + nb_rgb * added) / max(own.y + added, 1e-6);
    new_stain = own.y + added;
  }
  let zw = pack_stain_zw(new_rgb, unpack_melt(own));
  wet_out[i] = vec4(clamp(new_wet, 0.0, 1.0), clamp(new_stain, 0.0, 1.0), zw.x, zw.y);
}