@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> materials: array<Material>;
@group(0) @binding(2) var<storage, read_write> place: array<vec4<u32>>; // xyz fixed point, compaction
@group(0) @binding(3) var<storage, read_write> strain_a: array<vec4<f32>>; // xx yy zz, damage
@group(0) @binding(4) var<storage, read_write> strain_b: array<vec4<f32>>; // xy xz yz, attributes
@group(0) @binding(5) var<storage, read> blocks: array<Block>;
@group(0) @binding(6) var<storage, read> near_in: array<u32>;
@group(0) @binding(7) var<storage, read> near_out: array<u32>;
@group(0) @binding(8) var<storage, read> grid: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(10) var<storage, read> touch: array<u32>;
@group(0) @binding(11) var<storage, read> shapes: array<Shape>;
@group(0) @binding(12) var<storage, read> poses: array<Pose>;
@group(0) @binding(13) var<storage, read> lattice: array<f32>;
@group(0) @binding(14) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> motion: array<vec4<f32>>;
@group(1) @binding(0) var<uniform> now: vec4<u32>;

const WIDTH: u32 = 64u;
const TILE: u32 = 512u;
var<workgroup> tile: array<vec4<f32>, TILE>;
var<workgroup> pour: array<array<atomic<i32>, 4>, TILE>;

// Tile nodes run from -1 to 6 around a 4^3 block: one cell of drift each way.
fn tile_slot(i: u32) -> vec2<u32> {
  let n = vec3(i & 7u, (i >> 3u) & 7u, i >> 6u) + 3u; // node + 4
  let b = n >> vec3(2u);
  let c = n & vec3(3u);
  return vec2(b.x + 3u * (b.y + 3u * b.z), c.x + 4u * (c.y + 4u * c.z));
}
fn load_tile(slot: u32, li: u32) {
  for (var i = li; i < TILE; i += WIDTH) {
    let t = tile_slot(i);
    let g = near_in[slot * 27u + t.x];
    tile[i] = select(vec4(0.0), grid[min(g, frame.control.w - 1u) * 64u + t.y], g != NONE);
  }
}

fn pour_node(t: u32, q: vec4<i32>) {
  atomicAdd(&pour[t][0], q.x);
  atomicAdd(&pour[t][1], q.y);
  atomicAdd(&pour[t][2], q.z);
  atomicAdd(&pour[t][3], q.w);
}

struct Gather {
  v: vec3<f32>,
  mass: f32,
  c: mat3x3<f32>,
};
fn weights(f: vec3<f32>) -> array<vec3<f32>, 3> {
  let a = 1.5 - f;
  let b = f - 1.0;
  let c = f - 0.5;
  return array<vec3<f32>, 3>(0.5 * a * a, 0.75 - b * b, 0.5 * c * c);
}
fn gather(p: vec3<f32>) -> Gather {
  let base = floor(p - 0.5);
  let f = p - base;
  let w = weights(f);
  let origin = u32(dot(vec3<i32>(base) + 1, vec3(1, 8, 64)));
  var r: Gather;
  for (var k = 0u; k < 3u; k++) {
    for (var j = 0u; j < 3u; j++) {
      let row = origin + 8u * j + 64u * k;
      let wjk = w[j].y * w[k].z;
      let g0 = tile[row] * (w[0].x * wjk);
      let g1 = tile[row + 1u] * (w[1].x * wjk);
      let g2 = tile[row + 2u] * (w[2].x * wjk);
      let g = g0 + g1 + g2;
      r.v += g.xyz;
      r.mass += g.w;
      r.c[0] += g1.xyz + 2.0 * g2.xyz - f.x * g.xyz;
      r.c[1] += (f32(j) - f.y) * g.xyz;
      r.c[2] += (f32(k) - f.z) * g.xyz;
    }
  }
  r.c = r.c * 4.0;
  return r;
}

@compute @workgroup_size(64)
fn advance(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= frame.control.w) { return; }
  let block = blocks[slot];
  load_tile(slot, li);
  workgroupBarrier();
  let origin = unpage(block.key, frame.pages.xyz);
  let corner = origin << vec3(BLOCK_SHIFT);
  let awake = block.awake != 0u;
  let words = frame.control.z;
  var touching = 0u;
  for (var i = 0u; i < words; i++) { touching |= touch[slot * words + i]; }
  // Points are ordered by cell. A lane walks a run of them, sums what falls on
  // the same 27 nodes in registers and pours it into the tile once.
  var held: array<vec4<i32>, 27>;
  var held_at = NONE;
  // Fast per-lane Lipschitz skip for the first deforming collider on this block:
  // particles in a lane are sorted by cell (adjacent in space), so if the last
  // exact query at `last_x` returned `phi > 0`, any particle within `phi` of
  // `last_x` is mathematically guaranteed to have `phi > 0` (no projection).
  var last_col = NONE;
  var last_x = vec3(0.0);
  var last_phi = -1.0;
  for (var n = li * block.count / WIDTH; n < (li + 1u) * block.count / WIDTH; n++) {
    let id = block.start + n;
    let raw = place[id];
    let sa = strain_a[id];
    let sb = strain_b[id];
    let attr = bitcast<u32>(sb.w);
    var p = local_of(raw.xyz, origin);
    let before = p;
    var v = vec3(0.0);
    var c = mat3x3<f32>();
    var e = Sym(sa.xyz, sb.xyz);
    var compaction = bitcast<f32>(raw.w);
    var damage = sa.w;
    var support = 1.0;
    let m = materials[attr & 255u];
    let p_awake = awake && (attr & FROZEN) == 0u;
    if (p_awake) {
      if ((attr & FRESH) != 0u) {
        v = sa.xyz / frame.unit.y;
        e = Sym(vec3(0.0), vec3(0.0));
      } else {
        let g = gather(p);
        support = g.mass / (8.0 * m.bond.z);
        let scale = select(1.0, frame.carry.x, now.x == 0u);
        v = g.v * scale;
        c = g.c * scale;
      }
      e = strain_step(e, c);
      p += v;
      if (touching != 0u) {
        let to_world = frame.origin_dx.w;
        for (var word = 0u; word < words; word++) {
          var bits = touch[slot * words + word];
          while (bits != 0u) {
            let index = word * 32u + firstTrailingBit(bits);
            bits &= bits - 1u;
            let wx = frame.origin_dx.xyz + (vec3<f32>(origin) * 4.0 + p) * to_world;
            if (index == last_col && last_phi > 0.0) {
              let dd = wx - last_x;
              if (dot(dd, dd) < last_phi * last_phi) { continue; }
            }
            let h = collide(index, now.x, wx);
            if (shapes[index].kind.x == 6u) {
              last_col = index;
              last_x = wx;
              last_phi = h.phi - 1e-5 * to_world;
            }
            // Never kick a point out faster than the solid itself can move.
            if (h.phi < 0.0) { p += h.normal * min(-h.phi / to_world, 0.25); }
          }
        }
      }
      // Never leave the blocks the layout reserved for this drift.
      let budget = vec3(frame.gravity.w / f32(now.w));
      let kept = clamp(clamp(p, before - budget, before + budget), vec3(-0.499), vec3(5.499));
      if (any(kept != p)) { atomicAdd(&counters[9], 1u); p = kept; }
      // Leaving snow waits in the margin until the end of the frame removes it.
      let first = vec3<f32>(origin * 4u);
      p = clamp(p, vec3(7.0) - first, vec3<f32>(frame.pages.xyz * 4u) - 7.0 - first);
    }
    let flow = snow_flow(m, noise_of(attr), e, compaction, damage, support);
    if (p_awake) {
      place[id] = vec4(corner + bitcast<vec3<u32>>(vec3<i32>(round(p * FX))), bitcast<u32>(flow.compaction));
      strain_a[id] = vec4(flow.strain.d, flow.damage);
      strain_b[id] = vec4(flow.strain.o, bitcast<f32>(attr & ~FRESH));
      // Damps deformation only; rigid spin is not friction.
      c = c - (0.5 * m.extra.y) * (c + transpose(c));
    }
    let fill = fill_of(attr);
    let mass = m.bond.z * fill;
    let push = m.bond.w * fill;
    let lost = mass * flow.damage * (1.0 - smoothstep(0.0, 0.25, m.limits.y));
    let base = floor(p - 0.5);
    let f = p - base;
    let w = weights(f);
    let at = u32(dot(vec3<i32>(base) + 1, vec3(1, 8, 64)));
    // Momentum per unit weight is affine in the node offset.
    let affine = mat3x3<f32>(
      mass * c[0] - push * vec3(flow.stress.d.x, flow.stress.o.x, flow.stress.o.y),
      mass * c[1] - push * vec3(flow.stress.o.x, flow.stress.d.y, flow.stress.o.z),
      mass * c[2] - push * vec3(flow.stress.o.y, flow.stress.o.z, flow.stress.d.z),
    );
    let start = mass * v - affine * f;
    if (held_at != at) {
      if (held_at != NONE) {
        for (var t = 0u; t < 27u; t++) { pour_node(held_at + t % 3u + 8u * ((t / 3u) % 3u) + 64u * (t / 9u), held[t]); }
      }
      for (var t = 0u; t < 27u; t++) { held[t] = vec4(0); }
      held_at = at;
    }
    for (var k = 0u; k < 3u; k++) {
      let vz = start + affine[2] * f32(k);
      for (var j = 0u; j < 3u; j++) {
        let vy = vz + affine[1] * f32(j);
        let wjk = w[j].y * w[k].z;
        for (var i = 0u; i < 3u; i++) {
          let weight = w[i].x * wjk;
          // Scatter failed dry contact area with the same kernel as mass.
          // Only touched tiles need the extra sum. Its tail is disjoint from
          // the four interleaved momentum/mass words per node.
          if (touching != 0u && lost > 0.0) {
            let node = tile_slot(at + i + 8u * j + 64u * k);
            let page = near_out[slot * 27u + node.x];
            if (page != NONE) {
              let ix = frame.control.w * 256u + page * 64u + node.y;
              atomicAdd(&sums[ix], i32(round(lost * weight * MASS_FX)));
            }
          }
          held[i + 3u * j + 9u * k] += vec4<i32>(round(vec4((vy + affine[0] * f32(i)) * MOMENTUM_FX, mass * MASS_FX) * weight));
        }
      }
    }
  }
  if (held_at != NONE) {
    for (var t = 0u; t < 27u; t++) { pour_node(held_at + t % 3u + 8u * ((t / 3u) % 3u) + 64u * (t / 9u), held[t]); }
  }
  workgroupBarrier();
  for (var i = li; i < TILE; i += WIDTH) {
    let mass = atomicLoad(&pour[i][3]);
    if (mass == 0) { continue; }
    let t = tile_slot(i);
    let g = near_out[slot * 27u + t.x];
    if (g == NONE) { atomicAdd(&counters[12], 1u); continue; }
    let at = (g * 64u + t.y) * 4u;
    atomicAdd(&sums[at], atomicLoad(&pour[i][0]));
    atomicAdd(&sums[at + 1u], atomicLoad(&pour[i][1]));
    atomicAdd(&sums[at + 2u], atomicLoad(&pour[i][2]));
    atomicAdd(&sums[at + 3u], mass);
  }
}

// Particle velocities exist only for output and for deciding what may rest.
@compute @workgroup_size(64)
fn observe(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= frame.control.w) { return; }
  let block = blocks[slot];
  load_tile(slot, li);
  workgroupBarrier();
  let origin = unpage(block.key, frame.pages.xyz);
  for (var n = li; n < block.count; n += WIDTH) {
    let id = block.start + n;
    let g = gather(local_of(place[id].xyz, origin));
    motion[id] = vec4(select(vec3(0.0), g.v * frame.unit.y, block.awake != 0u), g.mass);
  }
}
