// Once per frame every particle is binned by cell. Blocks that stopped moving
// and that nothing will touch next frame go to the back and are not stepped.
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read_write> place_in: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> strain_a_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> strain_b_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> place_out: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> strain_a_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> strain_b_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> pages: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> keys: array<u32>; // last entry: live count
@group(0) @binding(9) var<storage, read_write> found: array<u32>;
@group(0) @binding(10) var<storage, read_write> spot: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> cells: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read> motion_in: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> motion_out: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> stir: array<atomic<u32>>; // per page: frame * 4 + level
@group(0) @binding(16) var<storage, read_write> busy: array<atomic<u32>>; // per page: last moving frame
@group(0) @binding(17) var<storage, read> shapes: array<Shape>;
@group(0) @binding(18) var<storage, read> poses: array<Pose>;
@group(0) @binding(19) var<storage, read> lattice: array<f32>;
@group(0) @binding(20) var<storage, read_write> chunks: array<u32>;
@group(0) @binding(21) var<storage, read_write> args: array<vec4<u32>>;
@group(0) @binding(22) var<storage, read_write> tile_wake: array<atomic<u32>>; // per 8^3-block macro-tile

const CLAIM: u32 = 0x80000000u;

// Marks every 4^3-block (16^3-cell) macro-tile within an `r`-block halo of `b`.
// Used with `r = 2` for level-3 (wake_near + hold_ring) and `r = 1` for level-2
// (hold_ring only), so level-1 frozen ghost blocks never pull in an extra ring.
fn mark_tile_wake(b: vec3<u32>, r: u32) {
  let td = (frame.pages.xyz + vec3(3u)) >> vec3(2u);
  let lo = (b - min(b, vec3(r))) >> vec3(2u);
  let hi = min((b + vec3(r)) >> vec3(2u), td - vec3(1u));
  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      for (var x = lo.x; x <= hi.x; x++) {
        let ti = x + td.x * (y + td.y * z);
        if (atomicLoad(&tile_wake[ti]) == 0u) { atomicStore(&tile_wake[ti], 1u); }
      }
    }
  }
}
fn capacity() -> u32 { return arrayLength(&keys) - 1u; }
fn stamp(level: u32) -> u32 { return frame.control.x * 4u + level; }
fn level_of(key: u32) -> u32 {
  let s = atomicLoad(&stir[key]);
  return select(0u, s & 3u, s >= stamp(0u));
}

@compute @workgroup_size(64)
fn forget(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < keys[capacity()]) { atomicStore(&pages[keys[id.x]], 0u); }
}

@compute @workgroup_size(256)
fn claim(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[0])) { return; }
  let attr = bitcast<u32>(strain_b_in[i].w);
  let b = block_of(place_in[i].xyz);
  if (attr == DEAD || any(b < vec3(2u)) || any(b >= frame.pages.xyz - 2u)) {
    if (attr != DEAD) { atomicAdd(&counters[8], 1u); }
    spot[i].x = NONE;
    return;
  }
  let key = page_of(b, frame.pages.xyz);
  spot[i].x = key;
  if (atomicLoad(&pages[key]) != 0u) { return; }
  if (atomicOr(&pages[key], CLAIM) == 0u) {
    let n = atomicAdd(&counters[4], 1u);
    if (n < capacity()) { found[n] = key; } else { atomicOr(&counters[7], 2u); }
  }
}

// Moving snow wakes what lies in its path, so a thrown clump never flies
// through a resting drift.
@compute @workgroup_size(256)
fn measure(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[0]) || spot[i].x == NONE) { return; }
  let attr = bitcast<u32>(strain_b_in[i].w);
  let fresh = (attr & FRESH) != 0u;
  let v = select(motion_in[i].xyz, strain_a_in[i].xyz, fresh);
  let speed = length(v);
  let dense = max(bitcast<f32>(place_in[i].w), 0.0);
  if (bitcast<f32>(atomicLoad(&counters[15])) < dense) { atomicMax(&counters[15], bitcast<u32>(dense)); }
  if (!fresh && speed <= frame.wake.x) { return; }
  let key = spot[i].x;
  if (bitcast<f32>(atomicLoad(&counters[10])) < speed) { atomicMax(&counters[10], bitcast<u32>(speed)); }
  // Slow motion keeps a block going but only brisk motion wakes its
  // neighbours, or one tremor would keep a whole field awake.
  if (!fresh && speed <= frame.carry.y) {
    if (atomicLoad(&stir[key]) < stamp(2u)) { atomicMax(&stir[key], stamp(2u)); }
    return;
  }
  if (atomicLoad(&stir[key]) < stamp(3u) && atomicMax(&stir[key], stamp(3u)) < stamp(3u)) {
    mark_tile_wake(unpage(key, frame.pages.xyz), 2u);
  }
  let path = v * frame.wake.y / frame.origin_dx.w + 0.5 * frame.gravity.xyz * frame.wake.w * frame.wake.w;
  let steps = u32(ceil(length(path) / 3.0));
  let at = vec3<f32>(place_in[i].xyz) / FX;
  for (var s = 1u; s <= steps; s++) {
    let q = at + path * (f32(s) / f32(steps)) - 0.5;
    if (any(q < vec3(8.0)) || any(q >= vec3<f32>(frame.pages.xyz * 4u) - 8.0)) { break; }
    let kb = vec3<u32>(q) >> vec3(2u);
    let k = page_of(kb, frame.pages.xyz);
    if (atomicLoad(&stir[k]) < stamp(3u) && atomicMax(&stir[k], stamp(3u)) < stamp(3u)) {
      mark_tile_wake(kb, 2u);
    }
  }
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= min(atomicLoad(&counters[4]), capacity())) { return; }
  let key = found[i];
  let dx = frame.origin_dx.w;
  let flags = bitcast<u32>(frame.carry.w);
  var moving = level_of(key) == 3u || (flags & 1u) != 0u;
  if (!moving) {
    let x = frame.origin_dx.xyz + (vec3<f32>(unpage(key, frame.pages.xyz)) * 4.0 + 2.5) * dx;
    let last = u32(frame.wake.w) - 1u;
    // Sampled densely enough that no fast blade can slip past a block.
    let samples = clamp(u32(ceil(frame.carry.z * 0.25)), 4u, last + 4u);
    for (var c = 0u; c < frame.pages.w && !moving; c++) {
      for (var s = 0u; s <= samples; s++) {
        let h = collide(c, last * s / samples, x);
        let speed = length(h.velocity);
        if (speed > 1e-6 && h.phi < (frame.wake.z + 4.4) * dx + speed * frame.wake.y * 0.52 / f32(samples)) { moving = true; break; }
      }
    }
  }
  if (moving) {
    atomicStore(&busy[key], frame.control.x);
    atomicMax(&stir[key], stamp(3u));
    mark_tile_wake(unpage(key, frame.pages.xyz), 2u);
  } else if (level_of(key) == 2u) {
    atomicStore(&busy[key], frame.control.x);
    mark_tile_wake(unpage(key, frame.pages.xyz), 1u);
  } else {
    let seen = atomicLoad(&busy[key]);
    if (seen != 0u && frame.control.x - seen < frame.control.y) {
      atomicMax(&stir[key], stamp(2u));
      mark_tile_wake(unpage(key, frame.pages.xyz), 1u);
    }
  }
}

fn spread(key: u32, level: u32) {
  let b = unpage(key, frame.pages.xyz);
  for (var k = 0u; k < 27u; k++) {
    let n = page_of(b + vec3(k % 3u, (k / 3u) % 3u, k / 9u) - 1u, frame.pages.xyz);
    if (atomicLoad(&stir[n]) < stamp(level)) { atomicMax(&stir[n], stamp(level)); }
  }
}
@compute @workgroup_size(64)
fn wake_near(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= min(atomicLoad(&counters[4]), capacity())) { return; }
  if (level_of(found[id.x]) == 3u) { spread(found[id.x], 2u); }
}
// The outermost ring only holds its load: it presses back but does not move.
@compute @workgroup_size(64)
fn hold_ring(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= min(atomicLoad(&counters[4]), capacity())) { return; }
  if (level_of(found[id.x]) >= 2u) { spread(found[id.x], 1u); }
}

@compute @workgroup_size(64)
fn order(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = min(atomicLoad(&counters[4]), capacity());
  if (id.x == 0u) { keys[capacity()] = n; }
  if (id.x >= n) { return; }
  let key = found[id.x];
  var slot: u32;
  if (level_of(key) >= 1u) { slot = atomicAdd(&counters[5], 1u); } else { slot = n - 1u - atomicAdd(&counters[6], 1u); }
  keys[slot] = key;
  atomicStore(&pages[key], slot + 1u);
}

@compute @workgroup_size(256)
fn zero_cells(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let g = wg.x + wg.y * ROW;
  if (g >= arrayLength(&cells) / 256u) { return; }
  atomicStore(&cells[g * 256u + li], 0u);
}

@compute @workgroup_size(256)
fn count(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[0]) || spot[i].x == NONE) { return; }
  let slot = atomicLoad(&pages[spot[i].x]) - 1u;
  if (slot >= capacity()) { spot[i].x = NONE; return; }
  let c = ((place_in[i].xyz - vec3(HALF_CELL)) >> vec3(18u)) & vec3(3u);
  let bin = slot * 64u + c.x + 4u * c.y + 16u * c.z;
  spot[i] = vec2(bin, atomicAdd(&cells[bin], 1u));
}

// Three-level exclusive scan over the cell counts.
var<workgroup> lane: array<u32, 256>;
fn lane_scan(li: u32) {
  workgroupBarrier();
  for (var s = 1u; s < 256u; s = s << 1u) {
    if ((li & s) != 0u) { lane[li] += lane[(li & ~(2u * s - 1u)) + s - 1u]; }
    workgroupBarrier();
  }
}
fn top_base() -> u32 { return arrayLength(&chunks) - 65536u; }
@compute @workgroup_size(256)
fn scan_cells(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let g = wg.x + wg.y * ROW;
  if (g >= arrayLength(&cells) / 256u) { return; }
  let i = g * 256u + li;
  let own = atomicLoad(&cells[i]);
  lane[li] = own;
  lane_scan(li);
  atomicStore(&cells[i], lane[li] - own);
  if (li == 255u) { chunks[g] = lane[255]; }
}
@compute @workgroup_size(256)
fn scan_chunks(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = wg.x * 256u + li;
  let n = (min(atomicLoad(&counters[4]), capacity()) + 4u) / 4u;
  let own = select(0u, chunks[i], i < n);
  lane[li] = own;
  lane_scan(li);
  if (i < n) { chunks[i] = lane[li] - own; }
  if (li == 255u) { chunks[top_base() + wg.x] = lane[255]; }
}
@compute @workgroup_size(1)
fn scan_top() {
  let n = (min(atomicLoad(&counters[4]), capacity()) + 4u) / 4u;
  let base = top_base();
  var sum = 0u;
  for (var c = 0u; c * 256u < n; c++) {
    let own = chunks[base + c];
    chunks[base + c] = sum;
    sum += own;
  }
  atomicStore(&counters[14], sum);
}
@compute @workgroup_size(256)
fn scan_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let g = wg.x + wg.y * ROW;
  if (g >= arrayLength(&cells) / 256u) { return; }
  atomicAdd(&cells[g * 256u + li], chunks[g] + chunks[top_base() + g / 256u]);
}

@compute @workgroup_size(256)
fn move_particles(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[0]) || spot[i].x == NONE) { return; }
  let s = spot[i];
  let to = atomicLoad(&cells[s.x]) + s.y;
  let level = level_of(keys[s.x / 64u]);
  let sb = strain_b_in[i];
  let attr = (bitcast<u32>(sb.w) & ~FROZEN) | select(0u, FROZEN, level == 1u);
  place_out[to] = place_in[i];
  strain_a_out[to] = strain_a_in[i];
  strain_b_out[to] = vec4(sb.xyz, bitcast<f32>(attr));
  let keep_motion = (bitcast<u32>(frame.carry.w) & 2u) != 0u;
  motion_out[to] = select(vec4(0.0, 0.0, 0.0, motion_in[i].w), motion_in[i], level >= 2u || keep_motion);
}

// Counts exact 1-ring halo blocks around all active + ghost (level >= 1) blocks
// after move_particles finishes reading `stir`, so the active grid is sized
// tightly without over-allocating dense slabs or under-allocating sparse spray.
const HALO_BIT: u32 = 0x80000000u;
@compute @workgroup_size(64)
fn count_halo(@builtin(global_invocation_id) id: vec3<u32>) {
  let live_count = min(atomicLoad(&counters[5]), capacity());
  if (id.x >= live_count) { return; }
  let b = unpage(keys[id.x], frame.pages.xyz);
  for (var k = 0u; k < 27u; k++) {
    let n = page_of(b + vec3(k % 3u, (k / 3u) % 3u, k / 9u) - 1u, frame.pages.xyz);
    if ((atomicLoad(&stir[n]) & HALO_BIT) == 0u && (atomicOr(&stir[n], HALO_BIT) & HALO_BIT) == 0u) {
      atomicAdd(&counters[11], 1u);
    }
  }
}

@compute @workgroup_size(1)
fn begin() {
  atomicStore(&counters[4], 0u);
  atomicStore(&counters[5], 0u);
  atomicStore(&counters[6], 0u);
  atomicStore(&counters[10], 0u);
  atomicStore(&counters[11], 0u);
  atomicStore(&counters[15], 0u);
  args[0] = rows((atomicLoad(&counters[0]) + 255u) / 256u);
}
fn groups(n: u32, size: u32) -> vec4<u32> { return vec4((n + size - 1u) / size, 1u, 1u, 0u); }
fn rows(n: u32) -> vec4<u32> { return vec4(min(n, ROW), (n + ROW - 1u) / ROW, 1u, 0u); }
@compute @workgroup_size(1)
fn plan() {
  let n = min(atomicLoad(&counters[4]), capacity());
  args[7] = groups(max(n, 1u), 64u);
  args[8] = rows((n + 4u) / 4u); // one spare cell chunk holds the end of the last bin
  args[9] = groups((n + 4u) / 4u, 256u);
}
@compute @workgroup_size(1)
fn finish() {
  let n = min(atomicLoad(&counters[4]), capacity());
  if ((atomicLoad(&counters[7]) & 2u) != 0u) { return; }
  atomicStore(&counters[0], atomicLoad(&counters[14]));
  atomicStore(&counters[1], atomicLoad(&cells[min(atomicLoad(&counters[5]), n) * 64u]));
  args[0] = rows((atomicLoad(&counters[0]) + 255u) / 256u);
  args[1] = rows((atomicLoad(&counters[1]) + 255u) / 256u);
}
