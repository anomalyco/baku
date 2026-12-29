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
fn number(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x == 0u) { keys[brick_capacity()] = brick_count(); }
  if (id.x < brick_count()) { atomicStore(&bricks[keys[id.x]], id.x + 1u); }
}
@compute @workgroup_size(1)
fn plan() {
  let n = max(brick_count(), 1u);
  let nr = max(refine_count(), 1u);
  args[0] = vec4(min(n, ROW), (n + ROW - 1u) / ROW, 1u, 0u);
  args[1] = vec4((n + 63u) / 64u, 1u, 1u, 0u);
  args[2] = vec4((n + 255u) / 256u, 1u, 1u, 0u);
  args[3] = vec4(min(nr, ROW), (nr + ROW - 1u) / ROW, 1u, 0u);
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
// 512 * 7 * 4 = 14,336 B (within the 16 KiB default WebGPU workgroup limit):
// offset * mass (3), mass, coverage, damage * mass, |offset|^2 * mass.
var<workgroup> blend: array<array<atomic<i32>, 7>, 512>;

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
      let size = mix(1.0, crumb_of(attr), smoothstep(0.08, 0.55, strain_a[n].w));
      let fill = max(fill_of(attr), 0.05) * size * size * size;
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
            atomicAdd(&blend[at][4], i32(round(w * SPLAT)));
            atomicAdd(&blend[at][5], i32(round(clamp(strain_a[n].w, 0.0, 1.0) * wm * SPLAT)));
            atomicAdd(&blend[at][6], i32(round(d2 * wm * SPLAT)));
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
    var dmg = 0.0;
    if (w_mass > 1e-3 && cover > 1e-3) {
      let c = vec3(f32(atomicLoad(&blend[i][0])), f32(atomicLoad(&blend[i][1])), f32(atomicLoad(&blend[i][2]))) / w_raw;
      dmg = clamp(f32(atomicLoad(&blend[i][5])) / w_raw, 0.0, 1.0);
      // A lone light point is a small crumb; the same point inside a sheet
      // still has to close the sheet.
      let crumb = pow(clamp(w_mass / cover, 0.02, 1.7), 0.3333);
      // Suppress Zhu-Bridson (2005) concave centroid-bridging: sparse points on
      // opposite sides of an empty sample yield |c| -> 0 with high weighted
      // variance E[|d|^2] - |c|^2. Intact 8-ppc surfaces (cover >= 1.35 at
      // z = +0.25, 2.96 at z = 0) keep bridge = 1.0.
      let var_d = max(f32(atomicLoad(&blend[i][6])) / w_raw - dot(c, c), 0.0);
      let sparse = 1.0 - smoothstep(0.5, 1.25, cover);
      let bridge = 1.0 - smoothstep(0.10, 0.30, var_d) * sparse;
      // Taper isolated, heavily damaged low-coverage wisps so lone sheared
      // grains do not inflate into 1-voxel mesh crumbs (handled by powder/cling).
      let wisp = mix(1.0, smoothstep(0.35, 1.15, cover), smoothstep(0.10, 0.35, dmg));
      let r = RADIUS * mix(crumb, 1.0, smoothstep(1.0, 2.6, cover)) * bridge * wisp;
      phi = length(c) - r;
    }
    let idx = slot * 512u + i;
    rough[idx] = vec2(phi, bitcast<f32>(pack2x16float(vec2(min(cover, 64.0), dmg))));
    field[idx] = phi;
  }
}

// Seam-free B18 (19-point, |d|_1 <= 2) alternating morphological filter
// (close_field then open_field) on damaged bricks, running BEFORE `relax` so
// freshly opened clod edges are smoothly rounded instead of voxel-staircased.
// Intact bricks exit immediately with zero halo loads and zero writes.
//   1. `close_field` (dilate then erode, rough.x -> field): heals <= 1.0-cell
//      (1-2 sample) pinholes, slots, and internal voids inside damaged mounds
//      with exact 0.000-cell bias on flat planes and zero thickening of thin
//      flaps, so the subsequent opening never enlarges pinholes into holes.
//   2. `open_field` (erode then dilate, field -> rough.x): exact 0.000-cell
//      bias on flat planes of any orientation; removes <= 1.0-cell (1-2 sample)
//      sheared flaps, webs, and islands while keeping >= 1.5-cell slabs/clods.
// Shared memory per pass: 1728*4 + 1000*4 + 4 = 10,916 B (<= 16 KiB).
// Zero extra VRAM (ping-pongs existing `rough.x` and `field`).
var<workgroup> phi12: array<f32, 1728>;
var<workgroup> e10: array<f32, 1000>;
var<workgroup> any_dmg: atomic<u32>;
const BAND: f32 = 0.5;
// Averaging pulls a flat surface in by this much, cells.
const SETTLE: f32 = 0.065;

fn b18_min12(at: u32) -> f32 {
  var m = phi12[at];
  m = min(m, min(phi12[at - 1u], phi12[at + 1u]));
  m = min(m, min(phi12[at - 12u], phi12[at + 12u]));
  m = min(m, min(phi12[at - 144u], phi12[at + 144u]));
  m = min(m, min(phi12[at - 13u], phi12[at + 13u]));
  m = min(m, min(phi12[at - 11u], phi12[at + 11u]));
  m = min(m, min(phi12[at - 145u], phi12[at + 145u]));
  m = min(m, min(phi12[at - 143u], phi12[at + 143u]));
  m = min(m, min(phi12[at - 156u], phi12[at + 156u]));
  m = min(m, min(phi12[at - 132u], phi12[at + 132u]));
  return clamp(m, -BAND, BAND);
}

fn b18_max12(at: u32) -> f32 {
  var m = phi12[at];
  m = max(m, max(phi12[at - 1u], phi12[at + 1u]));
  m = max(m, max(phi12[at - 12u], phi12[at + 12u]));
  m = max(m, max(phi12[at - 144u], phi12[at + 144u]));
  m = max(m, max(phi12[at - 13u], phi12[at + 13u]));
  m = max(m, max(phi12[at - 11u], phi12[at + 11u]));
  m = max(m, max(phi12[at - 145u], phi12[at + 145u]));
  m = max(m, max(phi12[at - 143u], phi12[at + 143u]));
  m = max(m, max(phi12[at - 156u], phi12[at + 156u]));
  m = max(m, max(phi12[at - 132u], phi12[at + 132u]));
  return clamp(m, -BAND, BAND);
}

fn b18_min10(at: u32) -> f32 {
  var m = e10[at];
  m = min(m, min(e10[at - 1u], e10[at + 1u]));
  m = min(m, min(e10[at - 10u], e10[at + 10u]));
  m = min(m, min(e10[at - 100u], e10[at + 100u]));
  m = min(m, min(e10[at - 11u], e10[at + 11u]));
  m = min(m, min(e10[at - 9u], e10[at + 9u]));
  m = min(m, min(e10[at - 101u], e10[at + 101u]));
  m = min(m, min(e10[at - 99u], e10[at + 99u]));
  m = min(m, min(e10[at - 110u], e10[at + 110u]));
  m = min(m, min(e10[at - 90u], e10[at + 90u]));
  return m;
}

fn b18_max10(at: u32) -> f32 {
  var m = e10[at];
  m = max(m, max(e10[at - 1u], e10[at + 1u]));
  m = max(m, max(e10[at - 10u], e10[at + 10u]));
  m = max(m, max(e10[at - 100u], e10[at + 100u]));
  m = max(m, max(e10[at - 11u], e10[at + 11u]));
  m = max(m, max(e10[at - 9u], e10[at + 9u]));
  m = max(m, max(e10[at - 101u], e10[at + 101u]));
  m = max(m, max(e10[at - 99u], e10[at + 99u]));
  m = max(m, max(e10[at - 110u], e10[at + 110u]));
  m = max(m, max(e10[at - 90u], e10[at + 90u]));
  return m;
}

@compute @workgroup_size(128)
fn close_field(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= brick_count()) { return; }
  for (var i = li; i < 512u; i += WG) {
    let cd = unpack2x16float(bitcast<u32>(rough[slot * 512u + i].y));
    if (cd.y > 0.05) { atomicStore(&any_dmg, 1u); }
  }
  workgroupBarrier();
  if (atomicLoad(&any_dmg) == 0u) { return; }

  let b = unpage(keys[slot], frame.pages.xyz);
  for (var i = li; i < 1728u; i += WG) {
    let n = vec3(i % 12u, (i / 12u) % 12u, i / 144u) + 6u;
    let near = atomicLoad(&bricks[page_of(b + (n >> vec3(3u)) - 1u, frame.pages.xyz)]);
    var v = AIR;
    if ((near & INSIDE_BIT) != 0u) {
      v = -RADIUS;
    } else if (near != 0u && near <= brick_capacity()) {
      let l = n & vec3(7u);
      v = rough[(near - 1u) * 512u + l.x + 8u * (l.y + 8u * l.z)].x;
    }
    phi12[i] = v;
  }
  workgroupBarrier();
  for (var j = li; j < 1000u; j += WG) {
    let ex = j % 10u;
    let ey = (j / 10u) % 10u;
    let ez = j / 100u;
    let at12 = (ex + 1u) + 12u * (ey + 1u) + 144u * (ez + 1u);
    e10[j] = select(b18_min12(at12), -BAND, phi12[at12] <= -BAND);
  }
  workgroupBarrier();
  for (var i = li; i < 512u; i += WG) {
    let ix = i & 7u;
    let iy = (i >> 3u) & 7u;
    let iz = i >> 6u;
    let idx = slot * 512u + i;
    let raw = rough[idx];
    let dmg = unpack2x16float(bitcast<u32>(raw.y)).y;
    let closed = b18_max10((ix + 1u) + 10u * (iy + 1u) + 100u * (iz + 1u));
    if (closed < raw.x && (dmg > 0.05 || (raw.x >= 0.0 && closed < 0.0))) {
      // Gate closing to dense bulk snow (5x5x5 = 125 half-cell neighbourhood,
      // already in phi12): a >= 1.5-cell mound wall with a 2x2 hole holds
      // >= 63 negative samples, whereas sparse falling crumb trails/columns
      // hold <= 36 and must not be bridged into a solid tube.
      let base12 = ix + 12u * iy + 144u * iz;
      var neg125 = 0u;
      for (var dz = 0u; dz < 5u; dz++) {
        for (var dy = 0u; dy < 5u; dy++) {
          let row = base12 + 12u * dy + 144u * dz;
          neg125 += u32(phi12[row] < 0.0) + u32(phi12[row + 1u] < 0.0)
                  + u32(phi12[row + 2u] < 0.0) + u32(phi12[row + 3u] < 0.0)
                  + u32(phi12[row + 4u] < 0.0);
        }
      }
      let bulk = smoothstep(42.0, 58.0, f32(neg125));
      if (bulk > 0.0) {
        let w = select(1.0, smoothstep(0.05, 0.25, dmg), dmg > 0.05) * bulk;
        field[idx] = mix(raw.x, closed, w);
      }
    }
  }
}

@compute @workgroup_size(128)
fn open_field(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= brick_count()) { return; }
  for (var i = li; i < 512u; i += WG) {
    let cd = unpack2x16float(bitcast<u32>(rough[slot * 512u + i].y));
    if (cd.y > 0.05) { atomicStore(&any_dmg, 1u); }
  }
  workgroupBarrier();
  if (atomicLoad(&any_dmg) == 0u) { return; }

  let b = unpage(keys[slot], frame.pages.xyz);
  for (var i = li; i < 1728u; i += WG) {
    let n = vec3(i % 12u, (i / 12u) % 12u, i / 144u) + 6u;
    let near = atomicLoad(&bricks[page_of(b + (n >> vec3(3u)) - 1u, frame.pages.xyz)]);
    var v = AIR;
    if ((near & INSIDE_BIT) != 0u) {
      v = -RADIUS;
    } else if (near != 0u && near <= brick_capacity()) {
      let l = n & vec3(7u);
      v = field[(near - 1u) * 512u + l.x + 8u * (l.y + 8u * l.z)];
    }
    phi12[i] = v;
  }
  workgroupBarrier();
  for (var j = li; j < 1000u; j += WG) {
    let ex = j % 10u;
    let ey = (j / 10u) % 10u;
    let ez = j / 100u;
    let at12 = (ex + 1u) + 12u * (ey + 1u) + 144u * (ez + 1u);
    e10[j] = select(b18_max12(at12), BAND, phi12[at12] >= BAND);
  }
  workgroupBarrier();
  for (var i = li; i < 512u; i += WG) {
    let ix = i & 7u;
    let iy = (i >> 3u) & 7u;
    let iz = i >> 6u;
    let idx = slot * 512u + i;
    let raw = rough[idx];
    let cd = unpack2x16float(bitcast<u32>(raw.y));
    let dmg = cd.y;
    let closed_own = phi12[(ix + 2u) + 12u * (iy + 2u) + 144u * (iz + 2u)];
    let was_closed = raw.x >= 0.0 && closed_own < 0.0;
    if (dmg > 0.05 || was_closed) {
      let opened = b18_min10((ix + 1u) + 10u * (iy + 1u) + 100u * (iz + 1u));
      let open_w = select(smoothstep(0.05, 0.25, dmg), 1.0, was_closed);
      let out_phi = mix(closed_own, max(closed_own, opened), open_w);
      var out_y = raw.y;
      if (was_closed && out_phi < 0.0) {
        out_y = bitcast<f32>(pack2x16float(vec2(max(cd.x, 2.2), max(dmg, 0.5))));
      }
      rough[idx] = vec2(out_phi, out_y);
    }
  }
}

// Evens out the bumps of single points and rounds freshly opened clod edges
// where snow is supported by its neighbours; a flat surface stays flat.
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
      v = vec2(-RADIUS, bitcast<f32>(pack2x16float(vec2(8.0, 0.0))));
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
    let cd = unpack2x16float(bitcast<u32>(own.y));
    let cover = cd.x;
    let dmg = cd.y;
    var phi = own.x;
    if (abs(phi) < BAND) {
      var sum = 0.0;
      for (var k = 0u; k < 27u; k++) {
        let o = vec3(k % 3u, (k / 3u) % 3u, k / 9u);
        let w = f32((2u - u32(o.x != 1u)) * (2u - u32(o.y != 1u)) * (2u - u32(o.z != 1u))) / 64.0;
        sum += w * clamp(padded[at + o.x + 10u * o.y + 100u * o.z - 111u].x, -BAND, BAND);
      }
      let band_w = 1.0 - smoothstep(0.38, BAND, abs(phi));
      let intact = 1.0 - smoothstep(0.06, 0.35, dmg);
      let relax_w = mix(0.85, 0.9, intact);
      phi = mix(phi, sum - SETTLE, relax_w * band_w * smoothstep(0.7, 2.2, cover));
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
  let i = wg.x * 256u + li;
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
  if (li == 255u) { chunks[wg.x] = lane[255]; }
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
fn scan_finish(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= brick_count()) { return; }
  let base = chunks[id.x / 256u];
  let v = info[id.x].vertex + base.x;
  let q = info[id.x].quad + base.y;
  info[id.x].vertex = v;
  info[id.x].quad = q;
  if (id.x == commit_count()) {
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

// Isotropic C2 cubic B-spline kernel with compact support q = r * inv_h in [0, 2).
fn cubic_bspline(r: f32, inv_h: f32) -> f32 {
  let q = r * inv_h;
  if (q >= 2.0) { return 0.0; }
  if (q < 1.0) {
    return (2.0 / 3.0) - q * q + 0.5 * q * q * q;
  }
  let t = 2.0 - q;
  return (t * t * t) / 6.0;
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

    // Shading state and motion of the snow right below the surface using an
    // unclipped C2 cubic B-spline kernel weighted by particle fill.
    let r_state = 1.5;
    let inv_h_state = 2.0 / r_state;
    let lo = max(vec3<i32>(floor(local - 0.5 - r_state)), vec3(-4));
    let hi = min(vec3<i32>(floor(local - 0.5 + r_state)), vec3(7));
    var state = vec3(0.0); // compaction, damage, wetness
    var state_weight = 0.0;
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
            let d2 = dot(d, d);
            if (d2 >= r_state * r_state) { continue; }
            if (d2 < 1.44) { near += 1.0; }
            let fill = max(fill_of(attr), 0.05);
            let w = cubic_bspline(sqrt(d2), inv_h_state) * fill;
            if (w <= 0.0) { continue; }
            let ws = w * w;
            state += ws * vec3(bitcast<f32>(place[n].w), strain_a[n].w, materials[attr & 255u].limits.y);
            state_weight += ws;
            speed += w * motion[n].xyz;
            weight += w;
          }
        }
      }
    }
    let inv = 1.0 / max(weight, 1e-6);
    let state_inv = 1.0 / max(state_weight, 1e-6);
    let at_v = vertex_of(b, vec3<i32>(c));
    if (at_v >= arrayLength(&vertices)) { atomicOr(&totals[3], 1u); continue; }
    let world = frame.origin_dx.xyz + (vec3<f32>(b) * 4.0 + local) * frame.origin_dx.w;
    var out: Vertex;
    out.position = array<f32, 3>(world.x, world.y, world.z);
    out.normal = octahedral(normal);
    out.surface = pack4x8unorm(vec4(clamp(state.x * state_inv, 0.0, 1.0), clamp(state.yz * state_inv, vec2(0.0), vec2(1.0)), clamp(1.0 - near / 24.0, 0.0, 1.0)));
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
