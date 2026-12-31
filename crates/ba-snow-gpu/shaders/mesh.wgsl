// Snow surface straight from the binned particles: a distance-like field on
// sparse 8^3 bricks at half the cell size, then one vertex per crossed cube.
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> place: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> strain_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> strain_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> motion: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> pages: array<u32>;
@group(0) @binding(6) var<storage, read> cells: array<u32>;
@group(0) @binding(7) var<storage, read_write> bricks: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> keys: array<u32>; // last entry: live count
@group(0) @binding(9) var<storage, read> full_keys: array<u32>;
@group(0) @binding(10) var<storage, read_write> field: array<f32>;
@group(0) @binding(11) var<storage, read_write> info: array<Brick>;
@group(0) @binding(12) var<storage, read_write> totals: array<atomic<u32>>; // bricks, vertices, quads, overflow, refine_bricks, commit_bricks, commit_verts, commit_quads
@group(0) @binding(13) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(14) var<storage, read_write> triangles: array<u32>;
@group(0) @binding(15) var<storage, read_write> chunks: array<vec2<u32>>;
@group(0) @binding(16) var<storage, read_write> args: array<vec4<u32>>;
@group(0) @binding(17) var<storage, read> materials: array<Material>;
@group(0) @binding(18) var<storage, read_write> rough: array<vec2<f32>>; // distance, coverage

struct Brick {
  mask: array<u32, 16>, // cubes that own a vertex
  vertex: u32,
  quad: u32,
};
struct Vertex {
  position: array<f32, 3>,
  normal: u32,
  surface: u32,
  velocity: array<u32, 2>,
  spare: u32,
};

const CLAIM: u32 = 0x80000000u;
const FULL_BIT: u32 = 0x40000000u;
const INSIDE_BIT: u32 = 0x20000000u;
const RADIUS: f32 = 0.3;   // cells: snow reaches this far beyond a point
const SUPPORT: f32 = 1.05; // cells
const STATE_REACH: f32 = 1.2; // cells
const AIR: f32 = 1.0;
const WG: u32 = 128u;

fn brick_capacity() -> u32 { return arrayLength(&keys) - 1u; }
fn brick_count() -> u32 { return min(atomicLoad(&totals[0]), brick_capacity()); }
fn refine_count() -> u32 { return min(atomicLoad(&totals[4]), brick_count()); }
fn commit_count() -> u32 { return min(atomicLoad(&totals[5]), brick_count()); }

@compute @workgroup_size(64)
fn forget(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < keys[brick_capacity()]) { atomicStore(&bricks[keys[id.x]], 0u); }
}
@compute @workgroup_size(1)
fn begin() {
  for (var i = 0u; i < 4u; i++) { atomicStore(&totals[i], 0u); }
  atomicStore(&totals[4], 0xffffffffu);
  atomicStore(&totals[5], 0xffffffffu);
  atomicStore(&totals[6], 0u);
  atomicStore(&totals[7], 0u);
}

// Marks 4^3 blocks whose every cell holds a full 8+ particle pack.
@compute @workgroup_size(64)
fn mark_full(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= full_keys[arrayLength(&full_keys) - 1u]) { return; }
  let key = full_keys[id.x];
  let slot = pages[key];
  if (slot == 0u) { return; }
  let base = (slot - 1u) * 64u;
  if (cells[base + 64u] - cells[base] < 512u) { return; }
  for (var c = 0u; c < 64u; c++) {
    if (cells[base + c + 1u] - cells[base + c] < 8u) { return; }
  }
  atomicStore(&bricks[key], FULL_BIT);
}

// A full block surrounded by 26 full neighbours is strictly buried (> 4 cells
// from any surface crossing), so it needs no 8^3 field/rough brick allocation.
@compute @workgroup_size(64)
fn mark_interior(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= full_keys[arrayLength(&full_keys) - 1u]) { return; }
  let key = full_keys[id.x];
  if ((atomicLoad(&bricks[key]) & FULL_BIT) == 0u) { return; }
  let b = unpage(key, frame.pages.xyz);
  for (var k = 0u; k < 27u; k++) {
    if (k == 13u) { continue; }
    let n = page_of(b + vec3(k % 3u, (k / 3u) % 3u, k / 9u) - 1u, frame.pages.xyz);
    if ((atomicLoad(&bricks[n]) & FULL_BIT) == 0u) { return; }
  }
  atomicOr(&bricks[key], INSIDE_BIT);
}

@compute @workgroup_size(64)
fn claim(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= full_keys[arrayLength(&full_keys) - 1u]) { return; }
  let b = unpage(full_keys[id.x], frame.pages.xyz);
  for (var k = 0u; k < 27u; k++) {
    let key = page_of(b + vec3(k % 3u, (k / 3u) % 3u, k / 9u) - 1u, frame.pages.xyz);
    let cur = atomicLoad(&bricks[key]);
    if ((cur & (CLAIM | INSIDE_BIT)) == 0u && (atomicOr(&bricks[key], CLAIM) & (CLAIM | INSIDE_BIT)) == 0u) {
      let n = atomicAdd(&totals[0], 1u);
      if (n < brick_capacity()) { keys[n] = key; }
    }
  }
}
@compute @workgroup_size(64)
fn number(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i == 0u) { keys[brick_capacity()] = brick_count(); }
  if (i < brick_count()) { atomicStore(&bricks[keys[i]], i + 1u); }
}
fn ceil_div(n: u32, size: u32) -> u32 { return n / size + select(0u, 1u, n % size != 0u); }
fn rows(n: u32) -> vec4<u32> { return vec4(min(n, ROW), ceil_div(n, ROW), 1u, 0u); }
@compute @workgroup_size(1)
fn plan() {
  let n = max(brick_count(), 1u);
  let nr = max(refine_count(), 1u);
  args[0] = rows(n);
  args[1] = rows(ceil_div(n, 64u));
  args[2] = rows(ceil_div(n, 256u));
  args[3] = rows(nr);
}

// Cell (relative to the brick's block, -1..4 each way) to its particle range.
fn cell_range(b: vec3<u32>, c: vec3<i32>) -> vec2<u32> {
  let n = vec3<u32>(c + 4);
  let slot = pages[page_of(b + (n >> vec3(2u)) - 1u, frame.pages.xyz)];
  if (slot == 0u) { return vec2(0u); }
  let l = n & vec3(3u);
  let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
  return vec2(cells[bin], cells[bin + 1u]);
}

const SPLAT: f32 = 65536.0;
var<workgroup> blend: array<array<atomic<i32>, 6>, 512>; // offset * mass, mass, coverage, support

@compute @workgroup_size(128)
fn splat(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= brick_count()) { return; }
  let b = unpage(keys[slot], frame.pages.xyz);
  for (var i = li; i < 216u; i += WG) {
    let c = vec3<i32>(vec3(i % 6u, (i / 6u) % 6u, i / 36u)) - 1;
    let range = cell_range(b, c);
    for (var n = range.x; n < range.y; n++) {
      let attr = bitcast<u32>(strain_b[n].w);
      if (attr == DEAD) { continue; }
      // Samples sit at half-cell steps from (0.5, 0.5, 0.5) in the block.
      let p = (local_of(place[n].xyz, b) - 0.5) * 2.0;
      let size = mix(1.0, crumb_of(attr), smoothstep(0.3, 0.9, strain_a[n].w));
      // The smallest old landing represented a fifth of a point. Smaller
      // returns must contribute in proportion or a few specks bury pore
      // detail and wash out the moisture and exposure of the cut face.
      let fraction = fill_of(attr);
      let weight = select(min(5.0 * fraction, 1.0), 1.0, coupled(frame));
      let fill = select(fraction, max(fraction, 0.05), coupled(frame)) * size * size * size;
      // Union of local supports. Intact points reach the full kernel;
      // a failed point occupies only its own grain and sampling footprint.
      let fracture = smoothstep(0.65, 0.98, strain_a[n].w);
      let reach = mix(SUPPORT, (0.125 + (RADIUS + 0.125) * pow(fraction, 0.333333)), fracture);
      let lo = max(vec3<i32>(ceil(p - 2.0 * SUPPORT)), vec3(0));
      let hi = min(vec3<i32>(floor(p + 2.0 * SUPPORT)), vec3(7));
      for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
          for (var x = lo.x; x <= hi.x; x++) {
            let d = (p - vec3<f32>(vec3(x, y, z))) * 0.5;
            let d2 = dot(d, d);
            let s = 1.0 - d2 / (SUPPORT * SUPPORT);
            if (s <= 0.0) { continue; }
            let w = s * s * s;
            let wm = w * fill;
            let q = vec4<i32>(round(vec4(d, 1.0) * wm * SPLAT));
            let at = u32(x + 8 * (y + 8 * z));
            atomicAdd(&blend[at][0], q.x);
            atomicAdd(&blend[at][1], q.y);
            atomicAdd(&blend[at][2], q.z);
            atomicAdd(&blend[at][3], q.w);
            atomicAdd(&blend[at][4], i32(round(w * weight * SPLAT)));
            atomicMax(&blend[at][5], i32(round((SUPPORT + reach - sqrt(d2)) * SPLAT)));
          }
        }
      }
    }
  }
  workgroupBarrier();
  for (var i = li; i < 512u; i += WG) {
    let w_raw = f32(atomicLoad(&blend[i][3]));
    let w_mass = w_raw / SPLAT;
    let cover = f32(atomicLoad(&blend[i][4])) / SPLAT;
    var phi = AIR;
    if (w_mass > 1e-3 && cover > 1e-3) {
      let c = vec3(f32(atomicLoad(&blend[i][0])), f32(atomicLoad(&blend[i][1])), f32(atomicLoad(&blend[i][2]))) / w_raw;
      // A lone light point is a small crumb; the same point inside a sheet
      // still has to close the sheet.
      let crumb = pow(clamp(w_mass / cover, 0.02, 1.7), 0.3333);
      let r = RADIUS * mix(crumb, 1.0, smoothstep(1.0, 2.6, cover));
      phi = length(c) - r;
    }
    let idx = slot * 512u + i;
    // A pair of opposing faces can have a centroid in empty space.
    // Keep such samples outside through the relaxation pass as well.
    let gap = SUPPORT - f32(atomicLoad(&blend[i][5])) / SPLAT;
    let separated = !coupled(frame) && gap > 0.0 && phi < SETTLE;
    rough[idx] = select(vec2(phi, cover), vec2(max(phi, gap), 0.0), separated);
  }
}

// Evens out the bumps of single points where snow is supported by its
// neighbours. Lone crumbs keep their shape and a flat surface stays flat.
const BAND: f32 = 0.5;
// Averaging pulls a flat surface in by this much, cells.
const SETTLE: f32 = 0.065;
var<workgroup> padded: array<vec2<f32>, 1000>;
@compute @workgroup_size(128)
fn relax(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= brick_count()) { return; }
  let b = unpage(keys[slot], frame.pages.xyz);
  for (var i = li; i < 1000u; i += WG) {
    let n = vec3(i % 10u, (i / 10u) % 10u, i / 100u) + 7u;
    let near = atomicLoad(&bricks[page_of(b + (n >> vec3(3u)) - 1u, frame.pages.xyz)]);
    var v = vec2(AIR, 0.0);
    if ((near & INSIDE_BIT) != 0u) {
      v = vec2(-RADIUS, 8.0);
    } else if (near != 0u && near <= brick_capacity()) {
      let l = n & vec3(7u);
      v = rough[(near - 1u) * 512u + l.x + 8u * (l.y + 8u * l.z)];
    }
    padded[i] = v;
  }
  workgroupBarrier();
  for (var i = li; i < 512u; i += WG) {
    let at = (i & 7u) + 1u + 10u * (((i >> 3u) & 7u) + 1u) + 100u * ((i >> 6u) + 1u);
    let own = padded[at];
    var phi = own.x;
    if (abs(phi) < BAND) {
      var sum = 0.0;
      for (var k = 0u; k < 27u; k++) {
        let o = vec3(k % 3u, (k / 3u) % 3u, k / 9u);
        let w = f32((2u - u32(o.x != 1u)) * (2u - u32(o.y != 1u)) * (2u - u32(o.z != 1u))) / 64.0;
        sum += w * clamp(padded[at + o.x + 10u * o.y + 100u * o.z - 111u].x, -BAND, BAND);
      }
      let band_w = 1.0 - smoothstep(0.38, BAND, abs(phi));
      phi = mix(phi, sum - SETTLE, 0.9 * band_w * smoothstep(0.7, 2.2, own.y));
    }
    field[slot * 512u + i] = phi;
  }
}

fn sample_at(b: vec3<u32>, s: vec3<i32>) -> f32 {
  let n = vec3<u32>(s + 8);
  let slot = atomicLoad(&bricks[page_of(b + (n >> vec3(3u)) - 1u, frame.pages.xyz)]);
  if ((slot & INSIDE_BIT) != 0u) { return -RADIUS; }
  if (slot == 0u || slot > brick_capacity()) { return AIR; }
  let l = n & vec3(7u);
  return field[(slot - 1u) * 512u + l.x + 8u * (l.y + 8u * l.z)];
}

var<workgroup> corner: array<f32, 729>;
var<workgroup> bits: array<atomic<u32>, 16>;
var<workgroup> sums: array<atomic<u32>, 2>;
fn load_corners(b: vec3<u32>, li: u32) {
  for (var i = li; i < 729u; i += WG) {
    corner[i] = sample_at(b, vec3<i32>(vec3(i % 9u, (i / 9u) % 9u, i / 81u)));
  }
}
fn crossings(i: vec3<u32>) -> vec3<bool> {
  let at = i.x + 9u * (i.y + 9u * i.z);
  let own = corner[at] < 0.0;
  return vec3(own != (corner[at + 1u] < 0.0), own != (corner[at + 9u] < 0.0), own != (corner[at + 81u] < 0.0));
}

@compute @workgroup_size(128)
fn classify(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= brick_count()) { return; }
  load_corners(unpage(keys[slot], frame.pages.xyz), li);
  workgroupBarrier();
  for (var i = li; i < 512u; i += WG) {
    let c = vec3(i & 7u, (i >> 3u) & 7u, i >> 6u);
    let at = c.x + 9u * (c.y + 9u * c.z);
    var inside = 0u;
    for (var k = 0u; k < 8u; k++) {
      inside += select(0u, 1u, corner[at + (k & 1u) + 9u * ((k >> 1u) & 1u) + 81u * (k >> 2u)] < 0.0);
    }
    if (inside != 0u && inside != 8u) {
      atomicOr(&bits[i >> 5u], 1u << (i & 31u));
      atomicAdd(&sums[0], 1u);
    }
    if (slot < refine_count()) {
      atomicAdd(&sums[1], dot(vec3<u32>(crossings(c)), vec3(1u)));
    }
  }
  workgroupBarrier();
  if (li < 16u) { info[slot].mask[li] = atomicLoad(&bits[li]); }
  if (li == 0u) {
    info[slot].vertex = atomicLoad(&sums[0]);
    info[slot].quad = atomicLoad(&sums[1]);
  }
}

var<workgroup> lane: array<vec2<u32>, 256>;
@compute @workgroup_size(256)
fn scan_chunk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wg.x + wg.y * ROW;
  let i = row * 256u + li;
  let live = i < brick_count();
  var own = vec2(0u);
  if (live) { own = vec2(info[i].vertex, info[i].quad); }
  lane[li] = own;
  workgroupBarrier();
  for (var s = 1u; s < 256u; s = s << 1u) {
    if ((li & s) != 0u) { lane[li] += lane[(li & ~(2u * s - 1u)) + s - 1u]; }
    workgroupBarrier();
  }
  if (live) {
    info[i].vertex = lane[li].x - own.x;
    info[i].quad = lane[li].y - own.y;
  }
  if (li == 255u && row < ceil_div(brick_count(), 256u)) { chunks[row] = lane[255]; }
}
@compute @workgroup_size(1)
fn scan_top() {
  let n = brick_count();
  var sum = vec2(0u);
  for (var c = 0u; c * 256u < n; c++) {
    let own = chunks[c];
    chunks[c] = sum;
    sum += own;
  }
  atomicStore(&totals[1], sum.x);
  atomicStore(&totals[2], sum.y);
  if (commit_count() >= n) {
    atomicStore(&totals[6], sum.x);
    atomicStore(&totals[7], sum.y);
  }
}
@compute @workgroup_size(64)
fn scan_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= brick_count()) { return; }
  let base = chunks[i / 256u];
  let v = info[i].vertex + base.x;
  let q = info[i].quad + base.y;
  info[i].vertex = v;
  info[i].quad = q;
  if (i == commit_count()) {
    atomicStore(&totals[6], v);
    atomicStore(&totals[7], q);
  }
}

fn vertex_of(b: vec3<u32>, c: vec3<i32>) -> u32 {
  let n = vec3<u32>(c + 8);
  let slot = atomicLoad(&bricks[page_of(b + (n >> vec3(3u)) - 1u, frame.pages.xyz)]) - 1u;
  let l = n & vec3(7u);
  let i = l.x + 8u * (l.y + 8u * l.z);
  var v = info[slot].vertex;
  for (var w = 0u; w < (i >> 5u); w++) { v += countOneBits(info[slot].mask[w]); }
  return v + countOneBits(info[slot].mask[i >> 5u] & ((1u << (i & 31u)) - 1u));
}

fn octahedral(n: vec3<f32>) -> u32 {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) { p = (1.0 - abs(p.yx)) * select(vec2(-1.0), vec2(1.0), p >= vec2(0.0)); }
  return pack2x16snorm(p);
}

@compute @workgroup_size(128)
fn emit_vertices(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= brick_count()) { return; }
  let b = unpage(keys[slot], frame.pages.xyz);
  load_corners(b, li);
  workgroupBarrier();
  for (var i = li; i < 512u; i += WG) {
    if ((info[slot].mask[i >> 5u] & (1u << (i & 31u))) == 0u) { continue; }
    let c = vec3(i & 7u, (i >> 3u) & 7u, i >> 6u);
    let at = c.x + 9u * (c.y + 9u * c.z);
    var v: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) { v[k] = corner[at + (k & 1u) + 9u * ((k >> 1u) & 1u) + 81u * (k >> 2u)]; }
    var sum = vec3(0.0);
    var count = 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
      let step = 1u << axis;
      for (var k = 0u; k < 8u; k++) {
        if ((k & step) != 0u) { continue; }
        let p = v[k];
        let q = v[k + step];
        if ((p < 0.0) == (q < 0.0)) { continue; }
        var x = vec3<f32>(vec3(k & 1u, (k >> 1u) & 1u, k >> 2u));
        // Keep crossings strictly inside each cube edge so exact zero-crossings
        // never collapse adjacent Surface Nets vertices onto a shared corner.
        x[axis] = clamp(p / (p - q), 0.002, 0.998);
        sum += x;
        count += 1.0;
      }
    }
    let f = clamp(sum / max(count, 1.0), vec3(0.002), vec3(0.998));
    let gx = mix(mix(v[1] - v[0], v[3] - v[2], f.y), mix(v[5] - v[4], v[7] - v[6], f.y), f.z);
    let gy = mix(mix(v[2] - v[0], v[3] - v[1], f.x), mix(v[6] - v[4], v[7] - v[5], f.x), f.z);
    let gz = mix(mix(v[4] - v[0], v[5] - v[1], f.x), mix(v[6] - v[2], v[7] - v[3], f.x), f.y);
    let g = vec3(gx, gy, gz);
    let l = length(g);
    let normal = select(vec3(0.0, 0.0, 1.0), g / max(l, 1e-12), l > 1e-9);
    let local = (vec3<f32>(c) + f) * 0.5 + 0.5;

    // Shading state and motion of the snow right below the surface.
    let lo = max(vec3<i32>(floor(local - 0.5 - STATE_REACH)), vec3(-4));
    let hi = min(vec3<i32>(floor(local + 0.5 + STATE_REACH)), vec3(7));
    var state = vec3(0.0); // compaction, damage, wetness
    var speed = vec3(0.0);
    var weight = 0.0;
    var near = 0.0;
    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let range = cell_range(b, vec3<i32>(cx, cy, cz));
          for (var n = range.x; n < range.y; n++) {
            let attr = bitcast<u32>(strain_b[n].w);
            if (attr == DEAD) { continue; }
            let d = local_of(place[n].xyz, b) - local;
            let s = 1.0 - dot(d, d) / (STATE_REACH * STATE_REACH);
            if (s <= 0.0) { continue; }
            let fraction = select(min(5.0 * fill_of(attr), 1.0), 1.0, coupled(frame));
            let w = s * s * fraction;
            state += w * vec3(bitcast<f32>(place[n].w), strain_a[n].w, materials[attr & 255u].limits.y);
            speed += w * motion[n].xyz;
            weight += w;
            near += fraction;
          }
        }
      }
    }
    let inv = 1.0 / max(weight, 1e-6);
    let at_v = vertex_of(b, vec3<i32>(c));
    if (at_v >= arrayLength(&vertices)) { atomicOr(&totals[3], 1u); continue; }
    let world = frame.origin_dx.xyz + (vec3<f32>(b) * 4.0 + local) * frame.origin_dx.w;
    var out: Vertex;
    out.position = array<f32, 3>(world.x, world.y, world.z);
    out.normal = octahedral(normal);
    out.surface = pack4x8unorm(vec4(clamp(state.x * inv, 0.0, 1.0), clamp(state.yz * inv, vec2(0.0), vec2(1.0)), clamp(1.0 - near / 24.0, 0.0, 1.0)));
    let vel = speed * inv;
    out.velocity = array<u32, 2>(pack2x16float(vel.xy), pack2x16float(vec2(vel.z, 0.0)));
    // Exact cube offset and low 7 bits of the owning block coordinate for
    // rounding-free stitching across paged mesh slabs (unused when unpaged).
    out.spare = c.x | (c.y << 3u) | (c.z << 6u)
      | ((b.x & 127u) << 9u) | ((b.y & 127u) << 16u) | ((b.z & 127u) << 23u);
    vertices[at_v] = out;
  }
}

var<workgroup> qscan: array<u32, 128>;
@compute @workgroup_size(128)
fn emit_triangles(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= refine_count()) { return; }
  let b = unpage(keys[slot], frame.pages.xyz);
  load_corners(b, li);
  workgroupBarrier();
  // Deterministic ascending (cube, axis) quad ordering via 128-lane scan.
  let base_c = li * 4u;
  var own_q = 0u;
  for (var i = base_c; i < base_c + 4u; i++) {
    let c = vec3(i & 7u, (i >> 3u) & 7u, i >> 6u);
    own_q += dot(vec3<u32>(crossings(c)), vec3(1u));
  }
  qscan[li] = own_q;
  workgroupBarrier();
  for (var s = 1u; s < 128u; s = s << 1u) {
    if ((li & s) != 0u) { qscan[li] += qscan[(li & ~(2u * s - 1u)) + s - 1u]; }
    workgroupBarrier();
  }
  var out_q = info[slot].quad + qscan[li] - own_q;
  for (var i = base_c; i < base_c + 4u; i++) {
    let c = vec3(i & 7u, (i >> 3u) & 7u, i >> 6u);
    let crossed = crossings(c);
    if (!any(crossed)) { continue; }
    let own = corner[c.x + 9u * (c.y + 9u * c.z)] < 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
      if (!crossed[axis]) { continue; }
      var u = vec3(0);
      var w = vec3(0);
      u[(axis + 1u) % 3u] = 1;
      w[(axis + 2u) % 3u] = 1;
      let p = vec3<i32>(c);
      let q0 = vertex_of(b, p);
      var q1 = vertex_of(b, p - u);
      let q2 = vertex_of(b, p - u - w);
      var q3 = vertex_of(b, p - w);
      if (!own) { let t = q1; q1 = q3; q3 = t; }
      let at = out_q * 6u;
      out_q += 1u;
      if (at + 6u > arrayLength(&triangles)) { atomicOr(&totals[3], 1u); continue; }
      triangles[at] = q0;
      triangles[at + 1u] = q1;
      triangles[at + 2u] = q2;
      triangles[at + 3u] = q0;
      triangles[at + 4u] = q2;
      triangles[at + 5u] = q3;
    }
  }
}
