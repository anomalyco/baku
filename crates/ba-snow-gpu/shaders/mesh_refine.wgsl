// Deterministic GPU-resident snow mesh refinement and per-block dirty hashing.
//
// Runs immediately after Surface Nets extraction (emit_vertices / emit_triangles)
// with zero CPU adjacency graph build and zero float atomicAdd races:
//   1. flip_quads (pre-refinement degenerate diagonal flip)
//   2. count_v2t + 3-level exclusive scan + fill_v2t
//   3. build_adj_and_normals (per-vertex sorted v2t, deterministic area-weighted
//      normals, sorted & deduplicated 1-ring CSR)
//   4. filter_normals x 10 (Jacobi ping-pong, area-weighted bilateral)
//   5. project_verts x 6 (Jacobi ping-pong, normal-guided bilateral)
//   6. finalize_normals (intact-gated blend with raw field-gradient normal)
//   7. compute_cot_weights (deterministic per-vertex clamped cotangent * nd^2)
//   8. diffuse_state x 1 (compaction, damage, and uncoupled wetness)
//   9. Coupled only (indirect-skipped when strictly zero):
//        diffuse_stain_wet x 6, diffuse_stain_only x 4,
//        unpremultiply_stain, dilate_stain_rgb x 2
//  10. flip_quads (post-refinement degenerate diagonal flip)
//  11. pack_refined (exact f32 pos/normal, unorm16 surface/stain/glaze, f16 vel)

const REFINE_ROW: u32 = 65535u;
const REFINE_WG: u32 = 256u;
const INV_SIGMA_N_SQ: f32 = 1600.0; // 1.0 / (0.025 * 0.025)
const LAMBDA_STATE: f32 = 0.22;
const LAMBDA_STAIN: f32 = 0.6;
const AMT_EPS: f32 = 1e-3;
const HASH_DEAD: u32 = 0xffffffffu;
const HASH_FROZEN: u32 = 1u << 27u;

struct RefineParams {
  verts: u32,
  quads: u32,
  tris: u32,
  with_stain: u32,
  cell: f32,
  inv_2s2: f32,
  inv_sh2: f32,
  max_step: f32,
  max_total: f32,
  scan_chunks: u32,
  scan_tops: u32,
  blocks: u32,
};

struct RawVertex {
  position: array<f32, 3>,
  normal: u32,
  surface: u32,
  velocity: array<u32, 2>,
  spare: u32,
};

struct RefinedVertex {
  pos: array<f32, 3>,
  vel_xy: u32,
  nrm: array<f32, 3>,
  vel_z_glaze: u32,
  surf: array<u32, 2>,
  stain: array<u32, 2>,
};

struct BlockHash {
  key: u32,
  flags: u32, // bit 0: all 64 cells have >= 8 particles
  h0: u32,
  h1: u32,
  h2: u32,
  h3: u32,
};

@group(0) @binding(0) var<uniform> params: RefineParams;
@group(0) @binding(1) var<storage, read> raw_verts: array<RawVertex>;
@group(0) @binding(2) var<storage, read_write> tris_rw: array<u32>;
@group(0) @binding(3) var<storage, read> tris_r: array<u32>;
@group(0) @binding(4) var<storage, read_write> v_off: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> v_off_r: array<u32>;
@group(0) @binding(6) var<storage, read_write> v_cur: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> adj_cnt_r: array<u32>;
@group(0) @binding(8) var<storage, read_write> scan_mid: array<u32>;
@group(0) @binding(9) var<storage, read_write> scan_top_buf: array<u32>;
@group(0) @binding(10) var<storage, read_write> v2t: array<u32>;
@group(0) @binding(11) var<storage, read> v2t_r: array<u32>;
@group(0) @binding(12) var<storage, read_write> adj_nb: array<u32>;
@group(0) @binding(13) var<storage, read> adj_nb_r: array<u32>;
@group(0) @binding(14) var<storage, read_write> adj_w: array<f32>;
@group(0) @binding(15) var<storage, read> adj_w_r: array<f32>;
@group(0) @binding(16) var<storage, read_write> w_total: array<f32>;
@group(0) @binding(17) var<storage, read> w_total_r: array<f32>;
@group(0) @binding(18) var<storage, read> pos_in: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read> nrm_in: array<vec4<f32>>;
@group(0) @binding(21) var<storage, read_write> nrm_out: array<vec4<f32>>;
@group(0) @binding(22) var<storage, read_write> surf_out: array<vec4<f32>>;
@group(0) @binding(23) var<storage, read> surf_r: array<vec4<f32>>;
@group(0) @binding(24) var<storage, read> stain_in: array<vec4<f32>>;
@group(0) @binding(25) var<storage, read_write> stain_out: array<vec4<f32>>;
@group(0) @binding(26) var<storage, read> wg_in: array<vec2<f32>>;
@group(0) @binding(27) var<storage, read_write> wg_out: array<vec2<f32>>;
@group(0) @binding(28) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(29) var<storage, read_write> ind_args: array<vec4<u32>>;
@group(0) @binding(30) var<storage, read_write> refined_out: array<RefinedVertex>;

// Block-hash bindings (separate entry points; never combined with refine bindings).
@group(0) @binding(31) var<storage, read> h_full_keys: array<u32>;
@group(0) @binding(32) var<storage, read> h_full_pages: array<u32>;
@group(0) @binding(33) var<storage, read> h_cells: array<u32>;
@group(0) @binding(34) var<storage, read> h_place: array<vec4<u32>>;
@group(0) @binding(35) var<storage, read> h_strain_a: array<vec4<f32>>;
@group(0) @binding(36) var<storage, read> h_strain_b: array<vec4<f32>>;
@group(0) @binding(37) var<storage, read> h_motion: array<vec4<f32>>;
@group(0) @binding(38) var<storage, read> h_wet_stain: array<vec4<f32>>;
@group(0) @binding(39) var<storage, read_write> h_out: array<BlockHash>;

fn flat_id(wg: vec3<u32>, li: u32) -> u32 {
  return (wg.x + wg.y * REFINE_ROW) * REFINE_WG + li;
}

fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn norm3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let l2 = dot(v, v);
  if (is_finite_f32(l2) && l2 > 1e-18) {
    return v * (1.0 / sqrt(l2));
  }
  return fallback;
}

fn smoothstep_f(edge0: f32, edge1: f32, x: f32) -> f32 {
  let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn decode_oct(bits: u32) -> vec3<f32> {
  let p = unpack2x16snorm(bits);
  var x = p.x;
  var y = p.y;
  let z = 1.0 - abs(x) - abs(y);
  if (z < 0.0) {
    let sx = select(-1.0, 1.0, x >= 0.0);
    let sy = select(-1.0, 1.0, y >= 0.0);
    let nx = (1.0 - abs(y)) * sx;
    let ny = (1.0 - abs(x)) * sy;
    x = nx;
    y = ny;
  }
  let l = sqrt(x * x + y * y + z * z);
  return vec3<f32>(x / l, y / l, z / l);
}

fn decode_u8x4(bits: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(bits & 255u) / 255.0,
    f32((bits >> 8u) & 255u) / 255.0,
    f32((bits >> 16u) & 255u) / 255.0,
    f32((bits >> 24u) & 255u) / 255.0,
  );
}

// Only untouched snow is smoothed; anything a body has broken or pressed
// keeps its crumbs, pits and fracture edges.
fn intact_of(surface_bits: u32) -> f32 {
  let comp = f32(surface_bits & 255u) / 255.0;
  let dmg = f32((surface_bits >> 8u) & 255u) / 255.0;
  return (1.0 - smoothstep_f(0.02, 0.10, dmg)) * (1.0 - smoothstep_f(0.06, 0.25, comp));
}

fn pack_u16(x: f32) -> u32 {
  return u32(round(clamp(x, 0.0, 1.0) * 65535.0));
}

fn pack_u16x2(a: f32, b: f32) -> u32 {
  return pack_u16(a) | (pack_u16(b) << 16u);
}

// Kahan's FMA difference of products: a*b - c*d without catastrophic cancellation.
fn diff_of_products(a: f32, b: f32, c: f32, d: f32) -> f32 {
  let cd = c * d;
  let err = fma(-c, d, cd);
  let dop = fma(a, b, -cd);
  return dop + err;
}

fn tri_has_area(i0: u32, i1: u32, i2: u32) -> bool {
  if (i0 == i1 || i1 == i2 || i2 == i0) { return false; }
  if (i0 >= params.verts || i1 >= params.verts || i2 >= params.verts) { return false; }
  let a = pos_in[i0].xyz;
  let b = pos_in[i1].xyz;
  let c = pos_in[i2].xyz;
  var ab = b - a;
  var ac = c - a;
  let m = max(max(abs(ab.x), max(abs(ab.y), abs(ab.z))), max(abs(ac.x), max(abs(ac.y), abs(ac.z))));
  if (!is_finite_f32(m) || m == 0.0) { return false; }
  // Exact power-of-two rescaling to prevent underflow/overflow without rounding.
  if (m < 1e-15) {
    let s = ldexp(1.0, 64);
    ab *= s;
    ac *= s;
  } else if (m > 1e15) {
    let s = ldexp(1.0, -64);
    ab *= s;
    ac *= s;
  }
  let cx = diff_of_products(ab.y, ac.z, ab.z, ac.y);
  let cy = diff_of_products(ab.z, ac.x, ab.x, ac.z);
  let cz = diff_of_products(ab.x, ac.y, ab.y, ac.x);
  if (!is_finite_f32(cx) || !is_finite_f32(cy) || !is_finite_f32(cz)) { return false; }
  return cx != 0.0 || cy != 0.0 || cz != 0.0;
}

// ---------------------------------------------------------------------------
// 0. Unpack initial positions (and coupled stain/wet/glaze + non-zero flags)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn init_verts(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let v = raw_verts[i];
  pos_out[i] = vec4<f32>(v.position[0], v.position[1], v.position[2], 0.0);
}

@compute @workgroup_size(256)
fn init_verts_stain(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let v = raw_verts[i];
  pos_out[i] = vec4<f32>(v.position[0], v.position[1], v.position[2], 0.0);
  let st = decode_u8x4(v.spare);
  let a = clamp(st.w, 0.0, 1.0);
  let wet = f32((v.surface >> 16u) & 255u) / 255.0;
  let g_raw = unpack2x16float(v.velocity[1]).y;
  let glaze = select(0.0, clamp(g_raw, 0.0, 1.0), is_finite_f32(g_raw));
  stain_out[i] = vec4<f32>(st.x * a, st.y * a, st.z * a, a);
  wg_out[i] = vec2<f32>(wet, glaze);
  if (a > 0.0 || wet > 0.0 || glaze > 0.0) {
    if (atomicLoad(&flags[0]) == 0u) { atomicStore(&flags[0], 1u); }
  }
  if (a > 0.0) {
    if (atomicLoad(&flags[1]) == 0u) { atomicStore(&flags[1], 1u); }
  }
}

@compute @workgroup_size(1)
fn plan_stain() {
  let g = (params.verts + REFINE_WG - 1u) / REFINE_WG;
  let run = vec4<u32>(min(g, REFINE_ROW), (g + REFINE_ROW - 1u) / REFINE_ROW, 1u, 0u);
  let skip = vec4<u32>(0u, 0u, 0u, 0u);
  let any_sw = atomicLoad(&flags[0]) != 0u && params.verts > 0u;
  let any_s = atomicLoad(&flags[1]) != 0u && params.verts > 0u;
  ind_args[0] = select(skip, run, any_sw);
  ind_args[1] = select(skip, run, any_s);
}

// ---------------------------------------------------------------------------
// 1. Degenerate Surface Nets quad diagonal flip
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn flip_quads(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let q = flat_id(wg, li);
  if (q >= params.quads) { return; }
  let base = q * 6u;
  let q0 = tris_rw[base];
  let q1 = tris_rw[base + 1u];
  let q2 = tris_rw[base + 2u];
  let r0 = tris_rw[base + 3u];
  let r2 = tris_rw[base + 4u];
  let q3 = tris_rw[base + 5u];
  if (r0 != q0 || r2 != q2) { return; }
  if (tri_has_area(q0, q1, q2) && tri_has_area(q0, q2, q3)) { return; }
  if (tri_has_area(q1, q2, q3) && tri_has_area(q1, q3, q0)) {
    tris_rw[base] = q1;
    tris_rw[base + 1u] = q2;
    tris_rw[base + 2u] = q3;
    tris_rw[base + 3u] = q1;
    tris_rw[base + 4u] = q3;
    tris_rw[base + 5u] = q0;
  }
}

// ---------------------------------------------------------------------------
// 2. Deterministic vertex-to-triangle CSR (count + 3-level scan + fill)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn count_v2t(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let t = flat_id(wg, li);
  if (t >= params.tris) { return; }
  let base = t * 3u;
  let a = tris_r[base];
  let b = tris_r[base + 1u];
  let c = tris_r[base + 2u];
  if (a < params.verts && b < params.verts && c < params.verts) {
    atomicAdd(&v_off[a], 1u);
    atomicAdd(&v_off[b], 1u);
    atomicAdd(&v_off[c], 1u);
  }
}

var<workgroup> scan_lane: array<u32, 256>;
fn wg_inclusive_scan(li: u32) {
  workgroupBarrier();
  for (var s = 1u; s < 256u; s = s << 1u) {
    if ((li & s) != 0u) {
      scan_lane[li] += scan_lane[(li & ~(2u * s - 1u)) + s - 1u];
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn scan_v2t_chunk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let g = wg.x + wg.y * REFINE_ROW;
  if (g >= params.scan_chunks) { return; }
  let i = g * 256u + li;
  let live = i < params.verts;
  var own = 0u;
  if (live) { own = atomicLoad(&v_off[i]); }
  scan_lane[li] = own;
  wg_inclusive_scan(li);
  if (live) { atomicStore(&v_off[i], scan_lane[li] - own); }
  if (li == 255u) { scan_mid[g] = scan_lane[255]; }
}

@compute @workgroup_size(256)
fn scan_v2t_mid(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let g = wg.x + wg.y * REFINE_ROW;
  if (g >= params.scan_tops) { return; }
  let i = g * 256u + li;
  let live = i < params.scan_chunks;
  var own = 0u;
  if (live) { own = scan_mid[i]; }
  scan_lane[li] = own;
  wg_inclusive_scan(li);
  if (live) { scan_mid[i] = scan_lane[li] - own; }
  if (li == 255u) { scan_top_buf[g] = scan_lane[255]; }
}

@compute @workgroup_size(1)
fn scan_v2t_top() {
  var sum = 0u;
  for (var c = 0u; c < params.scan_tops; c++) {
    let own = scan_top_buf[c];
    scan_top_buf[c] = sum;
    sum += own;
  }
  atomicStore(&v_off[params.verts], sum);
}

@compute @workgroup_size(256)
fn scan_v2t_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let g = wg.x + wg.y * REFINE_ROW;
  if (g >= params.scan_chunks) { return; }
  let i = g * 256u + li;
  if (i >= params.verts) { return; }
  let off = atomicLoad(&v_off[i]) + scan_mid[g] + scan_top_buf[g / 256u];
  atomicStore(&v_off[i], off);
  atomicStore(&v_cur[i], off);
}

@compute @workgroup_size(256)
fn fill_v2t(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let t = flat_id(wg, li);
  if (t >= params.tris) { return; }
  let base = t * 3u;
  let a = tris_r[base];
  let b = tris_r[base + 1u];
  let c = tris_r[base + 2u];
  if (a < params.verts && b < params.verts && c < params.verts) {
    v2t[atomicAdd(&v_cur[a], 1u)] = t;
    v2t[atomicAdd(&v_cur[b], 1u)] = t;
    v2t[atomicAdd(&v_cur[c], 1u)] = t;
  }
}

// ---------------------------------------------------------------------------
// 3. Sort v2t, compute deterministic area-weighted normals, build sorted 1-ring
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn build_adj_and_normals(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let start = v_off_r[i];
  let end = v_off_r[i + 1u];

  // Insertion-sort incident triangles in ascending index order (degree ~4..8,
  // unbounded in general) so all subsequent float sums are 100% deterministic.
  for (var k = start + 1u; k < end; k++) {
    let key = v2t[k];
    var j = k;
    while (j > start && v2t[j - 1u] > key) {
      v2t[j] = v2t[j - 1u];
      j -= 1u;
    }
    v2t[j] = key;
  }

  var acc = vec3<f32>(0.0);
  var area = 0.0;
  let nb_base = start * 2u;
  var nb_end = nb_base;
  for (var k = start; k < end; k++) {
    let t = v2t[k] * 3u;
    let i0 = tris_r[t];
    let i1 = tris_r[t + 1u];
    let i2 = tris_r[t + 2u];
    let pa = pos_in[i0].xyz;
    let pb = pos_in[i1].xyz;
    let pc = pos_in[i2].xyz;
    let cr = cross(pb - pa, pc - pa);
    let l = sqrt(dot(cr, cr));
    if (is_finite_f32(l) && l > 0.0) {
      acc += cr;
      area += l;
    }
    if (i == i0) {
      adj_nb[nb_end] = i1;
      adj_nb[nb_end + 1u] = i2;
      nb_end += 2u;
    } else if (i == i1) {
      adj_nb[nb_end] = i0;
      adj_nb[nb_end + 1u] = i2;
      nb_end += 2u;
    } else {
      adj_nb[nb_end] = i0;
      adj_nb[nb_end + 1u] = i1;
      nb_end += 2u;
    }
  }

  // Sort and deduplicate 1-ring neighbors in ascending vertex-index order.
  for (var k = nb_base + 1u; k < nb_end; k++) {
    let key = adj_nb[k];
    var j = k;
    while (j > nb_base && adj_nb[j - 1u] > key) {
      adj_nb[j] = adj_nb[j - 1u];
      j -= 1u;
    }
    adj_nb[j] = key;
  }
  var write = nb_base;
  var prev = 0xffffffffu;
  for (var k = nb_base; k < nb_end; k++) {
    let nb = adj_nb[k];
    if (nb != prev && nb != i) {
      adj_nb[write] = nb;
      write += 1u;
      prev = nb;
    }
  }
  atomicStore(&v_cur[i], write - nb_base);

  let fb = decode_oct(raw_verts[i].normal);
  let g = norm3(acc, fb);
  let chosen = select(g, fb, dot(g, fb) < 0.0);
  nrm_out[i] = vec4<f32>(chosen, area);
}

// ---------------------------------------------------------------------------
// 4. Bilateral normal filtering (10 Jacobi passes)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn filter_normals(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let ni_a = nrm_in[i];
  let ni = ni_a.xyz;
  let area_i = ni_a.w;
  let g = intact_of(raw_verts[i].surface);
  if (g <= 0.01) {
    nrm_out[i] = ni_a;
    return;
  }
  let pi = pos_in[i].xyz;
  let w_self = max(0.25 * area_i, 1e-12);
  var s = w_self * ni;
  let nb_base = v_off_r[i] * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  for (var k = nb_base; k < nb_end; k++) {
    let j = adj_nb_r[k];
    let nj_a = nrm_in[j];
    let nj = nj_a.xyz;
    let dn = max(1.0 - dot(ni, nj), 0.0);
    if (dn > 0.08) { continue; }
    let dp = pos_in[j].xyz - pi;
    let d2 = dot(dp, dp);
    let w = nj_a.w * exp(-(dn * dn) * INV_SIGMA_N_SQ - d2 * params.inv_2s2);
    s += w * nj;
  }
  let avg = norm3(s, ni);
  if (g >= 0.999) {
    nrm_out[i] = vec4<f32>(avg, area_i);
  } else {
    nrm_out[i] = vec4<f32>(norm3(ni + g * (avg - ni), ni), area_i);
  }
}

// ---------------------------------------------------------------------------
// 5. Bilateral normal-guided vertex projection (6 Jacobi passes)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn project_verts(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let pi_d = pos_in[i];
  let pi = pi_d.xyz;
  let d_cur = pi_d.w;
  let g = intact_of(raw_verts[i].surface);
  if (g <= 0.01) {
    pos_out[i] = pi_d;
    return;
  }
  let ni = nrm_in[i].xyz;
  var h_sum = 0.0;
  var w_sum = 0.0;
  let nb_base = v_off_r[i] * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  for (var k = nb_base; k < nb_end; k++) {
    let j = adj_nb_r[k];
    let nj = nrm_in[j].xyz;
    let dn = max(1.0 - dot(ni, nj), 0.0);
    if (dn > 0.08) { continue; }
    let dp = pos_in[j].xyz - pi;
    let h = dot(dp, ni);
    let d2 = dot(dp, dp);
    let w = exp(-(dn * dn) * INV_SIGMA_N_SQ - h * h * params.inv_sh2 - d2 * params.inv_2s2);
    h_sum += w * h;
    w_sum += w;
  }
  if (w_sum <= 1e-8) {
    pos_out[i] = pi_d;
    return;
  }
  let raw_step = clamp(0.6 * g * (h_sum / w_sum), -params.max_step, params.max_step);
  let new_disp = clamp(d_cur + raw_step, -params.max_total, params.max_total);
  let step = new_disp - d_cur;
  pos_out[i] = vec4<f32>(pi + ni * step, new_disp);
}

// ---------------------------------------------------------------------------
// 6. Finalize shading normals (keep raw normals on damaged snow)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn finalize_normals(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let rv = raw_verts[i];
  let g = intact_of(rv.surface);
  let f = nrm_in[i].xyz;
  if (g >= 0.999) {
    nrm_out[i] = vec4<f32>(f, 0.0);
  } else {
    let r = decode_oct(rv.normal);
    if (g > 0.01) {
      nrm_out[i] = vec4<f32>(norm3(r + g * (f - r), r), 0.0);
    } else {
      nrm_out[i] = vec4<f32>(r, 0.0);
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Deterministic clamped cotangent edge weights (scaled by max(dot(ni,nj),0)^2)
// ---------------------------------------------------------------------------

fn cot_at(p: vec3<f32>, q: vec3<f32>, r: vec3<f32>) -> f32 {
  let u = q - p;
  let v = r - p;
  let cr = cross(u, v);
  let sin_l = sqrt(dot(cr, cr));
  if (!is_finite_f32(sin_l) || sin_l <= 1e-12) { return 0.0; }
  return clamp(dot(u, v) / sin_l, 0.0, 4.0);
}

fn add_edge_w(nb_base: u32, nb_end: u32, dst_v: u32, w: f32) {
  if (w <= 0.0) { return; }
  for (var k = nb_base; k < nb_end; k++) {
    if (adj_nb_r[k] == dst_v) {
      adj_w[k] += w;
      return;
    }
  }
}

@compute @workgroup_size(256)
fn compute_cot_weights(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let start = v_off_r[i];
  let end = v_off_r[i + 1u];
  let nb_base = start * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  for (var k = nb_base; k < nb_end; k++) {
    adj_w[k] = 0.0;
  }
  for (var k = start; k < end; k++) {
    let t = v2t_r[k] * 3u;
    let i0 = tris_r[t];
    let i1 = tris_r[t + 1u];
    let i2 = tris_r[t + 2u];
    if (i0 == i1 || i1 == i2 || i2 == i0) { continue; }
    let pa = pos_in[i0].xyz;
    let pb = pos_in[i1].xyz;
    let pc = pos_in[i2].xyz;
    if (i == i0) {
      add_edge_w(nb_base, nb_end, i2, 0.5 * cot_at(pb, pc, pa));
      add_edge_w(nb_base, nb_end, i1, 0.5 * cot_at(pc, pa, pb));
    } else if (i == i1) {
      add_edge_w(nb_base, nb_end, i2, 0.5 * cot_at(pa, pb, pc));
      add_edge_w(nb_base, nb_end, i0, 0.5 * cot_at(pc, pa, pb));
    } else {
      add_edge_w(nb_base, nb_end, i1, 0.5 * cot_at(pa, pb, pc));
      add_edge_w(nb_base, nb_end, i0, 0.5 * cot_at(pb, pc, pa));
    }
  }
  let ni = nrm_in[i].xyz;
  var sum = 0.0;
  for (var k = nb_base; k < nb_end; k++) {
    let j = adj_nb_r[k];
    let nd = max(dot(ni, nrm_in[j].xyz), 0.0);
    let w = adj_w[k] * nd * nd;
    adj_w[k] = w;
    sum += w;
  }
  w_total[i] = sum;
}

// ---------------------------------------------------------------------------
// 8. 1-pass tangential smoothing of surface state (compaction, damage, [wet])
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn diffuse_state(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let si = decode_u8x4(raw_verts[i].surface);
  let wt = w_total_r[i];
  if (wt <= 1e-8) {
    surf_out[i] = si;
    return;
  }
  let nb_base = v_off_r[i] * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  var acc = vec3<f32>(0.0);
  for (var k = nb_base; k < nb_end; k++) {
    let w = adj_w_r[k];
    if (w <= 0.0) { continue; }
    let sj = decode_u8x4(raw_verts[adj_nb_r[k]].surface);
    acc += w * sj.xyz;
  }
  let inv = 1.0 / wt;
  var out = si;
  out.x = si.x + LAMBDA_STATE * (acc.x * inv - si.x);
  out.y = si.y + LAMBDA_STATE * (acc.y * inv - si.y);
  if (params.with_stain == 0u) {
    out.z = si.z + LAMBDA_STATE * (acc.z * inv - si.z);
  }
  surf_out[i] = out;
}

// ---------------------------------------------------------------------------
// 9. Coupled stain/wet/glaze diffusion (6 wet+stain + 4 stain) + 2-ring dilate
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn diffuse_stain_wet(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let ci = stain_in[i];
  let wi = wg_in[i];
  let wt = w_total_r[i];
  if (wt <= 1e-8) {
    stain_out[i] = ci;
    wg_out[i] = wi;
    return;
  }
  let nb_base = v_off_r[i] * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  var acc_s = vec4<f32>(0.0);
  var acc_w = vec2<f32>(0.0);
  for (var k = nb_base; k < nb_end; k++) {
    let w = adj_w_r[k];
    if (w <= 0.0) { continue; }
    let j = adj_nb_r[k];
    acc_s += w * stain_in[j];
    acc_w += w * wg_in[j];
  }
  let inv = 1.0 / wt;
  stain_out[i] = ci + LAMBDA_STAIN * (acc_s * inv - ci);
  wg_out[i] = wi + LAMBDA_STAIN * (acc_w * inv - wi);
}

@compute @workgroup_size(256)
fn diffuse_stain_only(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let ci = stain_in[i];
  let wt = w_total_r[i];
  if (wt <= 1e-8) {
    stain_out[i] = ci;
    return;
  }
  let nb_base = v_off_r[i] * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  var acc_s = vec4<f32>(0.0);
  for (var k = nb_base; k < nb_end; k++) {
    let w = adj_w_r[k];
    if (w <= 0.0) { continue; }
    acc_s += w * stain_in[adj_nb_r[k]];
  }
  let inv = 1.0 / wt;
  stain_out[i] = ci + LAMBDA_STAIN * (acc_s * inv - ci);
}

@compute @workgroup_size(256)
fn unpremultiply_stain(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let c = stain_out[i];
  let a = clamp(c.w, 0.0, 1.0);
  if (a >= AMT_EPS) {
    let inv_a = 1.0 / a;
    stain_out[i] = vec4<f32>(clamp(c.xyz * inv_a, vec3<f32>(0.0), vec3<f32>(1.0)), a);
  } else {
    stain_out[i] = vec4<f32>(0.0);
  }
  let w = wg_out[i];
  let wet = clamp(w.x, 0.0, 1.0);
  let glaze = select(0.0, clamp(w.y, 0.0, 1.0), w.y >= AMT_EPS);
  wg_out[i] = vec2<f32>(wet, glaze);
}

@compute @workgroup_size(256)
fn dilate_stain_rgb(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let si = stain_in[i];
  if (si.w > 0.0 || si.x + si.y + si.z > 1e-4) {
    stain_out[i] = si;
    return;
  }
  let nb_base = v_off_r[i] * 2u;
  let nb_end = nb_base + adj_cnt_r[i];
  var rgb = vec3<f32>(0.0);
  var ws = 0.0;
  for (var k = nb_base; k < nb_end; k++) {
    let sj = stain_in[adj_nb_r[k]];
    if (sj.x + sj.y + sj.z > 1e-4) {
      let w = max(sj.w, 1e-3);
      rgb += w * sj.xyz;
      ws += w;
    }
  }
  if (ws > 0.0) {
    stain_out[i] = vec4<f32>(rgb / ws, 0.0);
  } else {
    stain_out[i] = si;
  }
}

// ---------------------------------------------------------------------------
// 11. Pack refined vertices for compact high-precision readback (48 B/vert)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn pack_refined(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let rv = raw_verts[i];
  let p = pos_in[i].xyz;
  let n = nrm_in[i].xyz;
  let s = surf_r[i];
  var out: RefinedVertex;
  out.pos = array<f32, 3>(p.x, p.y, p.z);
  out.vel_xy = rv.velocity[0];
  out.nrm = array<f32, 3>(n.x, n.y, n.z);
  out.vel_z_glaze = rv.velocity[1] & 0xffffu;
  out.surf = array<u32, 2>(pack_u16x2(s.x, s.y), pack_u16x2(s.z, s.w));
  out.stain = array<u32, 2>(0u, 0u);
  refined_out[i] = out;
}

@compute @workgroup_size(256)
fn pack_refined_stain(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = flat_id(wg, li);
  if (i >= params.verts) { return; }
  let rv = raw_verts[i];
  let p = pos_in[i].xyz;
  let n = nrm_in[i].xyz;
  let s = surf_r[i];
  let st = stain_in[i];
  let w = wg_in[i];
  var out: RefinedVertex;
  out.pos = array<f32, 3>(p.x, p.y, p.z);
  out.vel_xy = rv.velocity[0];
  out.nrm = array<f32, 3>(n.x, n.y, n.z);
  out.vel_z_glaze = (rv.velocity[1] & 0xffffu) | (pack_u16(w.y) << 16u);
  out.surf = array<u32, 2>(pack_u16x2(s.x, s.y), pack_u16x2(w.x, s.w));
  out.stain = array<u32, 2>(pack_u16x2(st.x, st.y), pack_u16x2(st.z, st.w));
  refined_out[i] = out;
}

// ---------------------------------------------------------------------------
// 12. Order-independent 128-bit per-block particle-state hash (dirty detection)
// ---------------------------------------------------------------------------

fn pcg4d(v_in: vec4<u32>) -> vec4<u32> {
  var v = v_in * 1664525u + 1013904223u;
  v.x += v.y * v.w;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v.w += v.y * v.z;
  v = v ^ (v >> vec4<u32>(16u));
  v.x += v.y * v.w;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v.w += v.y * v.z;
  return v;
}

fn canon_f32(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b, 0u, b == 0x80000000u);
}

var<workgroup> sh_hash: array<vec4<u32>, 64>;
var<workgroup> sh_full: array<u32, 64>;

fn reduce_and_store_hash(bi: u32, key: u32, total_cnt: u32, li: u32, acc: vec4<u32>, full_cell: u32) {
  sh_hash[li] = acc;
  sh_full[li] = full_cell;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sh_hash[li] += sh_hash[li + s];
      sh_full[li] = sh_full[li] & sh_full[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let h = sh_hash[0] ^ pcg4d(vec4<u32>(total_cnt, key, 0x9e3779b9u, 0x85ebca6bu));
    var out: BlockHash;
    out.key = key;
    out.flags = select(0u, 1u, total_cnt >= 512u && sh_full[0] != 0u);
    out.h0 = h.x;
    out.h1 = h.y;
    out.h2 = h.z;
    out.h3 = h.w;
    h_out[bi] = out;
  }
}

@compute @workgroup_size(64)
fn block_hash(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let bi = wg.x + wg.y * REFINE_ROW;
  if (bi >= params.blocks) { return; }
  let key = h_full_keys[bi];
  let slot = h_full_pages[key];
  var acc = vec4<u32>(0u);
  var full_cell = 0u;
  var total_cnt = 0u;
  if (slot != 0u) {
    let base = (slot - 1u) * 64u;
    total_cnt = h_cells[base + 64u] - h_cells[base];
    let r0 = h_cells[base + li];
    let r1 = h_cells[base + li + 1u];
    full_cell = select(0u, 1u, r1 - r0 >= 8u);
    for (var n = r0; n < r1; n++) {
      let pl = h_place[n];
      let dmg = canon_f32(h_strain_a[n].w);
      let raw_attr = bitcast<u32>(h_strain_b[n].w);
      let attr = select(raw_attr & ~HASH_FROZEN, HASH_DEAD, raw_attr == HASH_DEAD);
      let mo = h_motion[n];
      let p0 = pcg4d(vec4<u32>(pl.x, pl.y, pl.z, select(pl.w, 0u, pl.w == 0x80000000u)));
      let p1 = pcg4d(vec4<u32>(dmg, attr, canon_f32(mo.x), canon_f32(mo.y))
        + vec4<u32>(0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu));
      let p2 = pcg4d(vec4<u32>(canon_f32(mo.z), 0x165667b1u, 0xd3a2646cu, 0xfd7046c5u));
      acc += pcg4d(p0 ^ p1 ^ p2);
    }
  }
  reduce_and_store_hash(bi, key, total_cnt, li, acc, full_cell);
}

@compute @workgroup_size(64)
fn block_hash_coupled(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let bi = wg.x + wg.y * REFINE_ROW;
  if (bi >= params.blocks) { return; }
  let key = h_full_keys[bi];
  let slot = h_full_pages[key];
  var acc = vec4<u32>(0u);
  var full_cell = 0u;
  var total_cnt = 0u;
  if (slot != 0u) {
    let base = (slot - 1u) * 64u;
    total_cnt = h_cells[base + 64u] - h_cells[base];
    let r0 = h_cells[base + li];
    let r1 = h_cells[base + li + 1u];
    full_cell = select(0u, 1u, r1 - r0 >= 8u);
    for (var n = r0; n < r1; n++) {
      let pl = h_place[n];
      let dmg = canon_f32(h_strain_a[n].w);
      let raw_attr = bitcast<u32>(h_strain_b[n].w);
      let attr = select(raw_attr & ~HASH_FROZEN, HASH_DEAD, raw_attr == HASH_DEAD);
      let mo = h_motion[n];
      let ws = bitcast<vec4<u32>>(h_wet_stain[n]);
      let p0 = pcg4d(vec4<u32>(pl.x, pl.y, pl.z, select(pl.w, 0u, pl.w == 0x80000000u)));
      let p1 = pcg4d(vec4<u32>(dmg, attr, canon_f32(mo.x), canon_f32(mo.y))
        + vec4<u32>(0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu));
      let p2 = pcg4d(vec4<u32>(canon_f32(mo.z), 0x165667b1u, 0xd3a2646cu, 0xfd7046c5u));
      let p3 = pcg4d(ws + vec4<u32>(0x7feb352du, 0x846ca68bu, 0xa511e9b3u, 0x63d83595u));
      acc += pcg4d(p0 ^ p1 ^ p2 ^ p3);
    }
  }
  reduce_and_store_hash(bi, key, total_cnt, li, acc, full_cell);
}