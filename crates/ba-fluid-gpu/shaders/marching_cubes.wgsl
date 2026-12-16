// V3 indexed Marching Cubes. Standalone WGSL (Vulkan, Metal, DX12).
// Classify + generate each crossing edge once; emit only indices in
// the indirect pass over the compact active-cell list.

struct GpuSurfaceParams {
  grid_dims: vec4<u32>,      // nx, ny, nz, active_cell_capacity
  domain_min_dx: vec4<f32>,  // min_x, min_y, min_z, dx
  kernel: vec4<f32>,        // iso_level, normal_eps_scale, vel_scale, reserved
  caps: vec4<u32>,          // max_vertices, max_triangles, max_cells, flags
  band: vec4<u32>,
};

struct GpuMeshVertex {
  pos: vec4<f32>,       // xyz world, w = near obstacle
  velocity: vec4<f32>,  // xyz world velocity (motion blur), w = 0.0
};

@group(0) @binding(0) var<uniform> params: GpuSurfaceParams;
@group(0) @binding(1) var<storage, read> sdf_field: array<f32>;
@group(0) @binding(2) var<storage, read> surf_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tri_table: array<i32>;
@group(0) @binding(4) var<storage, read_write> active_cells: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_vertices: array<GpuMeshVertex>;
@group(0) @binding(6) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

@group(0) @binding(8) var<storage, read_write> edge_slots: array<u32>;

fn header() -> u32 {
  return select(0u, 1u + params.band.z + params.band.w, params.band.z != 0u);
}

// V6 keeps a full virtual address in the spare scalar field and the
// corresponding case in lane 3 of the dead splat. No 24-bit grid limit.
fn edge_base(i: u32) -> u32 {
  return header() + i * select(3u, 4u, params.caps.w == 2u);
}

fn cell_index(x: u32, y: u32, z: u32) -> u32 {
  if (params.band.z == 0u) { return x + params.grid_dims.x * (y + params.grid_dims.y * z); }
  let page = edge_slots[1u + x / 8u + params.band.x * (y / 8u + params.band.y * (z / 8u))];
  return 512u * page + (x & 7u) + 8u * (y & 7u) + 64u * (z & 7u);
}

fn node_world(x: u32, y: u32, z: u32) -> vec3<f32> {
  let d = params.domain_min_dx;
  return d.xyz + (vec3<f32>(f32(x), f32(y), f32(z)) + vec3<f32>(0.5)) * d.w;
}

fn corner_offset(c: u32) -> vec3<u32> {
  var o = vec3<u32>(0u, 0u, 0u);
  if (c == 1u || c == 2u || c == 5u || c == 6u) { o.x = 1u; }
  if (c == 2u || c == 3u || c == 6u || c == 7u) { o.y = 1u; }
  if (c >= 4u) { o.z = 1u; }
  return o;
}

// Canonicalized 12 cube edges: ALWAYS ordered (lo -> hi) along +X (axis 0),
// +Y (axis 1), or +Z (axis 2), so adjacent cubes evaluate BIT-IDENTICAL
// endpoints, interpolation factor t, position, normal, velocity, and edge_id!
// Returns vec3<u32>(lo_corner, hi_corner, axis).
fn edge_canonical(e: u32) -> vec3<u32> {
  // X-edges (axis 0): 0:(0->1), 2:(3->2), 4:(4->5), 6:(7->6)
  if (e == 0u)  { return vec3<u32>(0u, 1u, 0u); }
  if (e == 2u)  { return vec3<u32>(3u, 2u, 0u); }
  if (e == 4u)  { return vec3<u32>(4u, 5u, 0u); }
  if (e == 6u)  { return vec3<u32>(7u, 6u, 0u); }
  // Y-edges (axis 1): 1:(1->2), 3:(0->3), 5:(5->6), 7:(4->7)
  if (e == 1u)  { return vec3<u32>(1u, 2u, 1u); }
  if (e == 3u)  { return vec3<u32>(0u, 3u, 1u); }
  if (e == 5u)  { return vec3<u32>(5u, 6u, 1u); }
  if (e == 7u)  { return vec3<u32>(4u, 7u, 1u); }
  // Z-edges (axis 2): 8:(0->4), 9:(1->5), 10:(2->6), 11:(3->7)
  if (e == 8u)  { return vec3<u32>(0u, 4u, 2u); }
  if (e == 9u)  { return vec3<u32>(1u, 5u, 2u); }
  if (e == 10u) { return vec3<u32>(2u, 6u, 2u); }
  if (e == 11u) { return vec3<u32>(3u, 7u, 2u); }
  return vec3<u32>(0u, 1u, 0u);
}

fn field_at(ix: u32, iy: u32, iz: u32) -> f32 {
  let n = arrayLength(&sdf_field);
  if (n == 0u) { return 1.0; }
  return sdf_field[min(cell_index(ix, iy, iz), n - 1u)];
}

// Unique owner is the cube at the lower lattice endpoint. Every crossing
// edge has such a cube: the outermost ring is strictly positive. The splat
// scratch becomes a dense 3-index edge table after filtering, with no
// hash, compare-exchange loop, CPU welding, or extra allocation.
fn emit_vertex(a: vec3<u32>, axis: u32) {
  let b = a + vec3<u32>(vec3<u32>(0u, 1u, 2u) == vec3<u32>(axis));
  let lo = cell_index(a.x, a.y, a.z);
  let hi = cell_index(b.x, b.y, b.z);
  let fa = sdf_field[lo];
  let fb = sdf_field[hi];
  let t = clamp(fa / (fa - fb), 1e-4, 0.9999);
  let pos = mix(node_world(a.x, a.y, a.z), node_world(b.x, b.y, b.z), t);
  let va = surf_vel[lo];
  let vb = surf_vel[hi];
  let blend = select(select(t, 0.0, abs(vb.w) < 1e-4), 1.0, abs(va.w) < 1e-4);
  let near = select(0.0, 1.0, min(va.w, vb.w) < 0.0);
  let vi = atomicAdd(&counters[0], 1u);
  edge_slots[edge_base(lo) + axis] = vi;
  if (vi >= params.caps.x) { atomicOr(&counters[5], 2u); return; }
  // Normals are rebuilt once after constrained filtering, never six
  // trilinear gradient probes per duplicate triangle corner.
  out_vertices[vi] = GpuMeshVertex(vec4<f32>(pos, near), vec4<f32>(mix(va.xyz, vb.xyz, blend), 0.0));
}

@compute @workgroup_size(128)
fn classify_active_cells(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let nx = params.grid_dims.x;
  let ny = params.grid_dims.y;
  let nz = params.grid_dims.z;
  if (nx < 2u || ny < 2u || nz < 2u) { return; }

  let linear = gid.x + gid.y * nwg.x * 128u;
  var p: vec3<u32>;
  if (params.band.z == 0u) {
    let mx = nx - 1u;
    let my = ny - 1u;
    if (linear >= mx * my * (nz - 1u)) { return; }
    p = vec3<u32>(linear % mx, (linear / mx) % my, linear / (mx * my));
  } else {
    let live = edge_slots[0];
    if (live > params.band.w) {
      if (linear == 0u) {
        atomicStore(&counters[4], live);
        atomicOr(&counters[5], 8u);
      }
      return;
    }
    let slot = linear / 512u;
    if (slot == 0u || slot > live) { return; }
    let id = edge_slots[params.band.z + slot];
    let q = vec3<u32>(id % params.band.x, (id / params.band.x) % params.band.y, id / (params.band.x * params.band.y));
    p = q * 8u + vec3<u32>(linear & 7u, (linear >> 3u) & 7u, (linear >> 6u) & 7u);
    if (any(p + vec3<u32>(1u) >= params.grid_dims.xyz)) { return; }
  }
  let x = p.x;
  let y = p.y;
  let z = p.z;

  var mask = 0u;
  for (var i = 0u; i < 8u; i = i + 1u) {
    let o = corner_offset(i);
    if (field_at(x + o.x, y + o.y, z + o.z) < 0.0) {
      mask = mask | (1u << i);
    }
  }
  if (mask == 0u || mask == 255u) { return; }

  // Reserve the cell before divergent edge emissions. With FXC on Intel UHD,
  // issuing this atomic after the per-edge atomics can reset the DX12 device.
  // Both lists are consumed only after the classification dispatch completes.
  let s = atomicAdd(&counters[2], 1u);
  if (s < params.grid_dims.w) {
    let ci = x + nx * (y + ny * z);
    if (params.caps.w == 2u) {
      active_cells[s] = ci;
      edge_slots[edge_base(linear) + 3u] = mask;
    } else if (params.caps.w == 1u) {
      active_cells[s] = ci | (mask<<24u);
    } else {
      active_cells[2u*s] = ci;
      active_cells[2u*s+1u] = mask;
    }
  } else {
    atomicOr(&counters[5], 1u);
  }

  let delta = select(mask, ~mask, (mask & 1u) != 0u);
  if ((delta & 2u) != 0u) { emit_vertex(p, 0u); }
  if ((delta & 8u) != 0u) { emit_vertex(p, 1u); }
  if ((delta & 16u) != 0u) { emit_vertex(p, 2u); }
}

@compute @workgroup_size(128)
fn extract_triangles(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Use the indirect builder's row pitch; DX12 can report zero workgroups.
  let idx = gid.x + gid.y * (65535u * 128u);
  let active_n = min(atomicLoad(&counters[2]), params.grid_dims.w);
  if (idx >= active_n) { return; }

  var ci: u32;
  var mask: u32;
  if (params.caps.w == 2u) {
    ci = active_cells[idx];
    let dims = params.grid_dims.xyz;
    let slot = cell_index(ci % dims.x, (ci / dims.x) % dims.y, ci / (dims.x * dims.y));
    mask = edge_slots[edge_base(slot) + 3u];
  } else if (params.caps.w == 1u) {
    let packed=active_cells[idx];
    ci=packed&0xffffffu;
    mask=packed>>24u;
  } else {
    ci=active_cells[2u*idx];
    mask=active_cells[2u*idx+1u];
  }
  if (mask == 0u || mask == 255u) { return; }

  let nx = params.grid_dims.x;
  let ny = params.grid_dims.y;
  let nz = params.grid_dims.z;
  if (nx < 2u || ny < 2u || nz < 2u) { return; }

  let x = ci % nx;
  let y = (ci / nx) % ny;
  let z = ci / (nx * ny);
  if (x >= nx - 1u || y >= ny - 1u || z >= nz - 1u) { return; }

  let row = mask * 16u;
  let table_len = arrayLength(&tri_table);
  var entries = 0u;
  for (var k = 0u; k < 16u; k = k + 1u) {
    let ti = row + k;
    if (ti >= table_len) { break; }
    if (tri_table[ti] < 0) { break; }
    entries = entries + 1u;
  }
  let tri_count = entries / 3u;
  if (tri_count == 0u) { return; }

  let base = atomicAdd(&counters[1], tri_count);
  if (base + tri_count > params.caps.y) { atomicOr(&counters[5], 4u); }
  for (var t = 0u; t < tri_count && base + t < params.caps.y; t++) {
    for (var j = 0u; j < 3u; j++) {
      let e = edge_canonical(u32(tri_table[row + 3u * t + j]));
      let p = vec3<u32>(x, y, z) + corner_offset(e.x);
      // The classic table points into the negative field. Reverse once.
      out_indices[3u * (base + t) + 2u - j] = edge_slots[edge_base(cell_index(p.x, p.y, p.z)) + e.z];
    }
  }
}
