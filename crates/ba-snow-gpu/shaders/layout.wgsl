// Re-sorts the moving particles into blocks and rebuilds the sparse grid
// around them. The grid of the previous layout stays readable through
// `near_in`, so no velocity ever has to be stored on a particle.
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> place_in: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> strain_a_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> strain_b_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> place_out: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> strain_a_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> strain_b_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> pages: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> keys: array<u32>; // last entry: live count
@group(0) @binding(9) var<storage, read_write> tally: array<atomic<u32>>; // count, reach mask, awake
@group(0) @binding(10) var<storage, read_write> spot: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> blocks: array<Block>;
@group(0) @binding(13) var<storage, read_write> near_in: array<u32>;
@group(0) @binding(14) var<storage, read_write> near_out: array<u32>;
@group(0) @binding(15) var<storage, read> pages_old: array<u32>;
@group(0) @binding(16) var<storage, read_write> touch: array<u32>;
@group(0) @binding(17) var<storage, read> shapes: array<Shape>;
@group(0) @binding(18) var<storage, read> poses: array<Pose>;
@group(0) @binding(19) var<storage, read> lattice: array<f32>;
@group(0) @binding(20) var<storage, read_write> chunks: array<u32>;
@group(0) @binding(21) var<storage, read_write> args: array<vec4<u32>>;
@group(0) @binding(22) var<storage, read_write> bins: array<atomic<u32>>; // per block and cell
@group(1) @binding(0) var<uniform> now: vec4<u32>;

const CLAIM: u32 = 0x80000000u;

fn grid_capacity() -> u32 { return frame.control.w; }

@compute @workgroup_size(64)
fn forget(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < keys[grid_capacity()]) { atomicStore(&pages[keys[id.x]], 0u); }
}

@compute @workgroup_size(256)
fn claim(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[1])) { return; }
  let key = page_of(block_of(place_in[i].xyz), frame.pages.xyz);
  spot[i].x = key;
  if (atomicLoad(&pages[key]) != 0u) { return; }
  if (atomicOr(&pages[key], CLAIM) == 0u) {
    let n = atomicAdd(&counters[2], 1u);
    if (n < grid_capacity()) { keys[n] = key; } else { atomicOr(&counters[7], 1u); }
  }
}

@compute @workgroup_size(64)
fn number(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= min(atomicLoad(&counters[2]), grid_capacity())) { return; }
  atomicStore(&pages[keys[i]], i + 1u);
  atomicStore(&tally[i * 3u], 0u);
  atomicStore(&tally[i * 3u + 1u], 0u);
  atomicStore(&tally[i * 3u + 2u], 0u);
  for (var c = 0u; c < 64u; c++) { atomicStore(&bins[i * 64u + c], 0u); }
}

@compute @workgroup_size(256)
fn count(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[1])) { return; }
  let key = spot[i].x;
  let slot = atomicLoad(&pages[key]) - 1u;
  if (slot >= grid_capacity()) { spot[i].x = NONE; return; }
  let c = ((place_in[i].xyz - vec3(HALF_CELL)) >> vec3(18u)) & vec3(3u);
  let bin = slot * 64u + c.x + 4u * c.y + 16u * c.z;
  spot[i] = vec2(bin, atomicAdd(&bins[bin], 1u));
  let p = local_of(place_in[i].xyz, unpage(key, frame.pages.xyz));
  // Which neighbour blocks the stencil can reach before the next sort.
  let drift = frame.gravity.w;
  let low = select(vec3(0u), vec3(1u), p - drift < vec3(0.5));
  let high = select(vec3(0u), vec3(4u), p + drift >= vec3(2.5));
  let r = low | vec3(2u) | high;
  let row = select(0u, r.x, (r.y & 1u) != 0u) | select(0u, r.x << 3u, (r.y & 2u) != 0u) | select(0u, r.x << 6u, (r.y & 4u) != 0u);
  let mask = select(0u, row, (r.z & 1u) != 0u) | select(0u, row << 9u, (r.z & 2u) != 0u) | select(0u, row << 18u, (r.z & 4u) != 0u);
  if ((atomicLoad(&tally[slot * 3u + 1u]) & mask) != mask) { atomicOr(&tally[slot * 3u + 1u], mask); }
  if ((bitcast<u32>(strain_b_in[i].w) & FROZEN) == 0u && atomicLoad(&tally[slot * 3u + 2u]) == 0u) {
    atomicStore(&tally[slot * 3u + 2u], 1u);
  }
}

var<workgroup> lane: array<u32, 256>;
@compute @workgroup_size(64)
fn scan_bins(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= grid_capacity()) { return; }
  let live = slot < min(atomicLoad(&counters[2]), grid_capacity());
  let own = select(0u, atomicLoad(&bins[slot * 64u + li]), live);
  lane[li] = own;
  workgroupBarrier();
  for (var s = 1u; s < 64u; s = s << 1u) {
    if ((li & s) != 0u) { lane[li] += lane[(li & ~(2u * s - 1u)) + s - 1u]; }
    workgroupBarrier();
  }
  if (!live) { return; }
  atomicStore(&bins[slot * 64u + li], lane[li] - own);
  if (li == 63u) { atomicStore(&tally[slot * 3u], lane[63]); }
}
@compute @workgroup_size(256)
fn scan_chunk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wg.x + wg.y * ROW;
  let i = row * 256u + li;
  let n = min(atomicLoad(&counters[2]), grid_capacity());
  let live = i < n;
  var own = 0u;
  if (live) { own = atomicLoad(&tally[i * 3u]); }
  lane[li] = own;
  workgroupBarrier();
  for (var s = 1u; s < 256u; s = s << 1u) {
    if ((li & s) != 0u) { lane[li] += lane[(li & ~(2u * s - 1u)) + s - 1u]; }
    workgroupBarrier();
  }
  if (live) { blocks[i].start = lane[li] - own; }
  if (li == 255u && row < ceil_div(n, 256u)) { chunks[row] = lane[255]; }
}
@compute @workgroup_size(1)
fn scan_top() {
  let n = min(atomicLoad(&counters[2]), grid_capacity());
  var sum = 0u;
  for (var c = 0u; c * 256u < n; c++) {
    let own = chunks[c];
    chunks[c] = sum;
    sum += own;
  }
  atomicStore(&counters[3], n);
}
@compute @workgroup_size(64)
fn scan_block(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= min(atomicLoad(&counters[2]), grid_capacity())) { return; }
  blocks[i] = Block(blocks[i].start + chunks[i / 256u], atomicLoad(&tally[i * 3u]), keys[i], atomicLoad(&tally[i * 3u + 2u]));
}

@compute @workgroup_size(256)
fn move_particles(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[1])) { return; }
  let s = spot[i];
  if (s.x == NONE) { return; }
  let to = blocks[s.x / 64u].start + atomicLoad(&bins[s.x]) + s.y;
  place_out[to] = place_in[i];
  strain_a_out[to] = strain_a_in[i];
  strain_b_out[to] = strain_b_in[i];
}

fn neighbour(key: u32, k: u32) -> u32 {
  let b = unpage(key, frame.pages.xyz) + vec3(k % 3u, (k / 3u) % 3u, k / 9u) - 1u;
  return page_of(b, frame.pages.xyz);
}

@compute @workgroup_size(64)
fn halo(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= min(atomicLoad(&counters[2]), grid_capacity())) { return; }
  var mask = atomicLoad(&tally[i * 3u + 1u]);
  while (mask != 0u) {
    let key = neighbour(keys[i], firstTrailingBit(mask));
    mask &= mask - 1u;
    if (atomicLoad(&pages[key]) == 0u && atomicOr(&pages[key], CLAIM) == 0u) {
      let n = atomicAdd(&counters[3], 1u);
      if (n < grid_capacity()) { keys[n] = key; } else { atomicOr(&counters[7], 1u); }
    }
  }
}

@compute @workgroup_size(64)
fn number_halo(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i == 0u) { keys[grid_capacity()] = min(atomicLoad(&counters[3]), grid_capacity()); }
  if (i < atomicLoad(&counters[2]) || i >= min(atomicLoad(&counters[3]), grid_capacity())) { return; }
  atomicStore(&pages[keys[i]], i + 1u);
}

@compute @workgroup_size(64)
fn link(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= min(atomicLoad(&counters[2]), grid_capacity())) { return; }
  for (var k = 0u; k < 27u; k++) {
    let key = neighbour(keys[i], k);
    near_in[i * 27u + k] = pages_old[key] - 1u;
    let slot = atomicLoad(&pages[key]) - 1u;
    near_out[i * 27u + k] = select(NONE, slot, slot < grid_capacity());
  }
}

// Which solids can touch a block before the next sort.
@compute @workgroup_size(64)
fn reach(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= min(atomicLoad(&counters[3]), grid_capacity())) { return; }
  let dx = frame.origin_dx.w;
  let x = frame.origin_dx.xyz + (vec3<f32>(unpage(keys[i], frame.pages.xyz)) * 4.0 + 2.0) * dx;
  let words = frame.control.z;
  for (var word = 0u; word < words; word++) {
    var bits = 0u;
    for (var b = 0u; b < 32u && word * 32u + b < frame.pages.w; b++) {
      let h = collide(word * 32u + b, now.x, x);
      let travel = length(h.velocity) * frame.unit.x * f32(now.w);
      if (h.phi < 6.2 * dx + travel) { bits |= 1u << b; }
    }
    touch[i * words + word] = bits;
  }
}

fn ceil_div(n: u32, size: u32) -> u32 { return n / size + select(0u, 1u, n % size != 0u); }
fn rows(n: u32) -> vec4<u32> { return vec4(min(n, ROW), ceil_div(n, ROW), 1u, 0u); }
fn groups(n: u32, size: u32) -> vec4<u32> { return rows(ceil_div(n, size)); }
@compute @workgroup_size(1)
fn plan() {
  let n = min(atomicLoad(&counters[2]), grid_capacity());
  let g = min(atomicLoad(&counters[3]), grid_capacity());
  args[0] = rows((atomicLoad(&counters[0]) + 255u) / 256u);
  args[1] = rows((atomicLoad(&counters[1]) + 255u) / 256u);
  args[2] = rows(n);
  args[3] = rows(g);
  args[4] = groups(n, 64u);
  args[5] = groups(max(g, 1u), 64u);
  args[6] = groups(n, 256u);
  atomicMax(&counters[11], g);
}
// Starts a sort: the moving range is known, the block lists are not.
@compute @workgroup_size(1)
fn begin() {
  atomicStore(&counters[2], 0u);
  atomicStore(&counters[3], 0u);
}
