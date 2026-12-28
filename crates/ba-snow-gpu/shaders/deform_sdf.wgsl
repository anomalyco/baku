// Parallel GPU narrow-band midpoint SDF builder for deforming mesh colliders,
// plus per-vertex snow/wetness/stain contact accumulation onto solid meshes.

struct SdfParams {
  dims: vec4<u32>,       // nx, ny, nz, bvh_base (float offset in lattice)
  origin_vox: vec4<f32>, // sdf_origin.xyz, sdf_voxel
  info: vec4<u32>,       // sdf_offset (float offset in lattice), total_voxels, 0, 0
  extra: vec4<f32>,      // half_max_disp, 0, 0, 0
};

@group(0) @binding(0) var<uniform> sdf_params: SdfParams;
@group(0) @binding(1) var<storage, read_write> sdf_lattice: array<f32>;

const DEFORM_HDR: u32 = 16u;
const DEFORM_NODE_STRIDE: u32 = 16u;
const DEFORM_TRI_STRIDE: u32 = 32u;

fn unpack_n10(bits: u32) -> vec3<f32> {
  let v = vec3<u32>(bits, bits >> 10u, bits >> 20u);
  return vec3<f32>(bitcast<vec3<i32>>(v << vec3<u32>(22u)) >> vec3<u32>(22u));
}

fn norm_or(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
  let l2 = dot(v, v);
  if (l2 > 1e-20) { return v * inverseSqrt(l2); }
  return fb;
}

fn tri_closest_d2(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec4<f32> {
  // Returns vec4(delta.xyz, bitcast<f32>(feature))
  let ab = b - a;
  let ac = c - a;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return vec4(ap, bitcast<f32>(1u)); }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return vec4(bp, bitcast<f32>(2u)); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let denom = d1 - d3;
    let v = select(0.0, d1 / denom, denom > 0.0);
    return vec4(p - (a + v * ab), bitcast<f32>(4u));
  }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return vec4(cp, bitcast<f32>(3u)); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let denom = d2 - d6;
    let w = select(0.0, d2 / denom, denom > 0.0);
    return vec4(p - (a + w * ac), bitcast<f32>(6u));
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let denom = (d4 - d3) + (d5 - d6);
    let w = select(0.0, (d4 - d3) / denom, denom > 0.0);
    return vec4(p - (b + w * (c - b)), bitcast<f32>(5u));
  }
  let sum = va + vb + vc;
  let inv = select(0.0, 1.0 / sum, sum > 0.0);
  let v = vb * inv;
  let w = vc * inv;
  let n = cross(ab, ac);
  let nl2 = dot(n, n);
  var delta = p - (a + ab * v + ac * w);
  if (nl2 > 1e-24) {
    let unit = n * inverseSqrt(nl2);
    delta = unit * dot(unit, ap);
  }
  return vec4(delta, bitcast<f32>(0u));
}

fn lvec3(at: u32) -> vec3<f32> {
  return vec3(sdf_lattice[at], sdf_lattice[at + 1u], sdf_lattice[at + 2u]);
}

fn mid_box_d2(p: vec3<f32>, nat: u32) -> f32 {
  let lo = 0.5 * (lvec3(nat) + lvec3(nat + 8u));
  let hi = 0.5 * (lvec3(nat + 4u) + lvec3(nat + 12u));
  let eps = 1e-6 * (vec3(1.0) + max(abs(lo), abs(hi)));
  let d = p - clamp(p, lo - eps, hi + eps);
  return dot(d, d);
}

@compute @workgroup_size(64)
fn build_narrow_band(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let idx = gid.x + gid.y * (nwg.x * 64u);
  let total = sdf_params.info.y;
  if (idx >= total) { return; }
  let sdf_off = sdf_params.info.x;
  if (idx == 0u) {
    sdf_lattice[sdf_off] = sdf_params.origin_vox.x;
    sdf_lattice[sdf_off + 1u] = sdf_params.origin_vox.y;
    sdf_lattice[sdf_off + 2u] = sdf_params.origin_vox.z;
    sdf_lattice[sdf_off + 3u] = sdf_params.extra.x;
  }
  let nx = sdf_params.dims.x;
  let ny = sdf_params.dims.y;
  let ix = idx % nx;
  let iy = (idx / nx) % ny;
  let iz = idx / (nx * ny);
  let vox = sdf_params.origin_vox.w;
  let p = sdf_params.origin_vox.xyz + (vec3<f32>(f32(ix), f32(iy), f32(iz)) + 0.5) * vox;

  let base = sdf_params.dims.w;
  let count = bitcast<u32>(sdf_lattice[base + 8u]);
  let is_open = (bitcast<u32>(sdf_lattice[base + 9u]) & 1u) != 0u;
  let shell = sdf_lattice[base + 10u];
  let nodes = base + DEFORM_HDR;
  let tris = nodes + count * DEFORM_NODE_STRIDE;

  var best2 = 1e30;
  var best_i = NONE;
  var best_delta = vec3(0.0);
  var best_feat = 0u;
  if (count > 0u) {
    var uk = 0u;
    loop {
      let uat = nodes + uk * DEFORM_NODE_STRIDE;
      let uend = bitcast<u32>(sdf_lattice[uat + 3u]);
      let left = uk + 1u;
      if (left >= uend) { break; }
      uk = left;
      let lat = nodes + left * DEFORM_NODE_STRIDE;
      let right = bitcast<u32>(sdf_lattice[lat + 3u]);
      if (right < uend) {
        if (mid_box_d2(p, nodes + right * DEFORM_NODE_STRIDE) < mid_box_d2(p, lat)) { uk = right; }
      }
    }
    if ((bitcast<u32>(sdf_lattice[nodes + uk * DEFORM_NODE_STRIDE + 7u]) & 1u) == 0u) {
      let utat = tris + uk * DEFORM_TRI_STRIDE;
      let ua = 0.5 * (lvec3(utat) + lvec3(utat + 12u));
      let ub = 0.5 * (lvec3(utat + 4u) + lvec3(utat + 16u));
      let uc = 0.5 * (lvec3(utat + 8u) + lvec3(utat + 20u));
      let sr = tri_closest_d2(p, ua, ub, uc);
      best2 = dot(sr.xyz, sr.xyz) * 1.0001 + 1e-12;
    }
    var k = 0u;
    while (k < count) {
      let nat = nodes + k * DEFORM_NODE_STRIDE;
      if (mid_box_d2(p, nat) >= best2) {
        k = bitcast<u32>(sdf_lattice[nat + 3u]);
        continue;
      }
      let cur = k;
      k += 1u;
      if ((bitcast<u32>(sdf_lattice[nat + 7u]) & 1u) != 0u) { continue; }
      let tat = tris + cur * DEFORM_TRI_STRIDE;
      let a = 0.5 * (lvec3(tat) + lvec3(tat + 12u));
      let b = 0.5 * (lvec3(tat + 4u) + lvec3(tat + 16u));
      let c = 0.5 * (lvec3(tat + 8u) + lvec3(tat + 20u));
      let td = p - clamp(p, min(a, min(b, c)), max(a, max(b, c)));
      if (dot(td, td) >= best2) { continue; }
      let res = tri_closest_d2(p, a, b, c);
      let d2 = dot(res.xyz, res.xyz);
      if (d2 < best2) {
        best2 = d2;
        best_i = cur;
        best_delta = res.xyz;
        best_feat = bitcast<u32>(res.w);
      }
    }
  }

  var phi = 1e6;
  if (best_i != NONE) {
    let dist = sqrt(best2);
    if (is_open) {
      phi = dist - shell;
    } else {
      let at = tris + best_i * DEFORM_TRI_STRIDE;
      let a = 0.5 * (lvec3(at) + lvec3(at + 12u));
      let b = 0.5 * (lvec3(at + 4u) + lvec3(at + 16u));
      let c = 0.5 * (lvec3(at + 8u) + lvec3(at + 20u));
      let fn_mid = norm_or(cross(b - a, c - a), vec3(0.0, 0.0, 1.0));
      var pseudo = fn_mid;
      switch (best_feat) {
        case 1u: {
          pseudo = norm_or(norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 3u])), fn_mid)
                         + norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 15u])), fn_mid), fn_mid);
        }
        case 2u: {
          pseudo = norm_or(norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 7u])), fn_mid)
                         + norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 19u])), fn_mid), fn_mid);
        }
        case 3u: {
          pseudo = norm_or(norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 11u])), fn_mid)
                         + norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 23u])), fn_mid), fn_mid);
        }
        case 4u: {
          pseudo = norm_or(norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 24u])), fn_mid)
                         + norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 27u])), fn_mid), fn_mid);
        }
        case 5u: {
          pseudo = norm_or(norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 25u])), fn_mid)
                         + norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 28u])), fn_mid), fn_mid);
        }
        case 6u: {
          pseudo = norm_or(norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 26u])), fn_mid)
                         + norm_or(unpack_n10(bitcast<u32>(sdf_lattice[at + 29u])), fn_mid), fn_mid);
        }
        default: {}
      }
      phi = select(dist, -dist, dot(best_delta, pseudo) < 0.0);
    }
  }
  sdf_lattice[sdf_off + 4u + idx] = phi;
}
