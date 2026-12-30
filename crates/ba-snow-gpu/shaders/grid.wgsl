@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(5) var<storage, read> keys: array<u32>;
@group(0) @binding(8) var<storage, read_write> grid: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> sums: array<i32>;
@group(0) @binding(10) var<storage, read> touch: array<u32>;
@group(0) @binding(11) var<storage, read> shapes: array<Shape>;
@group(0) @binding(12) var<storage, read> poses: array<Pose>;
@group(0) @binding(13) var<storage, read> lattice: array<f32>;
@group(0) @binding(14) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> load: array<atomic<u32>>;
@group(1) @binding(0) var<uniform> now: vec4<u32>;

// 64-bit fixed point: a frame of contact impulses spans too many magnitudes for 32.
fn add_wide(at: u32, value: f32) {
  let q = i32(round(value));
  let low = bitcast<u32>(q);
  let old = atomicAdd(&load[at], low);
  let carry = select(0u, 1u, old + low < old);
  let high = select(0u, 0xffffffffu, q < 0) + carry;
  if (high != 0u) { atomicAdd(&load[at + 1u], high); }
}

@compute @workgroup_size(64)
fn settle(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let slot = wg.x + wg.y * ROW;
  if (slot >= min(atomicLoad(&counters[3]), frame.control.w)) { return; }
  let at = slot * 64u + li;
  let base = at * 4u;
  let s = vec4(sums[base], sums[base+1u], sums[base+2u], sums[base+3u]);
  let area = frame.control.w * 256u + at;
  let failed = sums[area];
  sums[area] = 0;
  if (s.w <= 0) {
    if (any(s != vec4(0))) {
      for (var i = 0u; i < 4u; i++) { sums[base+i] = 0; }
    }
    grid[at] = vec4(0.0);
    return;
  }
  for (var i = 0u; i < 4u; i++) { sums[base+i] = 0; }
  let mass = f32(s.w) / MASS_FX;
  var v = vec3<f32>(s.xyz) / (MOMENTUM_FX * mass) + frame.gravity.xyz;
  let words = frame.control.z;
  let node = vec3<f32>(unpage(keys[slot], frame.pages.xyz) * 4u + vec3(li & 3u, (li >> 2u) & 3u, li >> 4u));
  let x = frame.origin_dx.xyz + node * frame.origin_dx.w;
  var solids = 0u;
  for (var word = 0u; word < words; word++) { solids += countOneBits(touch[slot * words + word]); }
  // A second sweep settles nodes wedged between two solids.
  let sweeps = select(1u, 2u, solids > 1u);
  var cache_idx0 = NONE;
  var cache_h0 = Hit(vec3(0.0, 0.0, 1.0), 1.0e9, vec3(0.0));
  var cache_h1 = Hit(vec3(0.0, 0.0, 1.0), 1.0e9, vec3(0.0));
  for (var visit = 0u; visit < sweeps * words; visit++) {
    let word = visit % words;
    var bits = touch[slot * words + word];
    while (bits != 0u) {
      let index = word * 32u + firstTrailingBit(bits);
      bits &= bits - 1u;
      var h: Hit;
      if (solids == 2u && visit >= words) {
        if (index == cache_idx0) { h = cache_h0; } else { h = cache_h1; }
      } else {
        h = collide(index, now.x, x);
        if (solids == 2u) {
          if (cache_idx0 == NONE) { cache_idx0 = index; cache_h0 = h; } else { cache_h1 = h; }
        }
      }
      // Half a cell early, so contact strains the snow instead of projecting it.
      if (h.phi >= 0.5 * frame.origin_dx.w) { continue; }
      let pose = poses[now.x * frame.pages.w + index];
      let wall = h.velocity / frame.unit.y;
      let rel = v - wall;
      let away = dot(rel, h.normal);
      var slip = rel - away * h.normal;
      let speed = length(slip);
      // The bond is a traction limit. Only shear beyond Coulomb friction loads
      // it; what exceeds the bond is real sliding and weakens it, so a slab
      // that lets go keeps going.
      // Adhesion needs surviving bonds and contact area. A receding
      // wall cannot tow a whole face by one unsupported fragment.
      let intact = clamp(1.0 - f32(failed) / f32(s.w), 0.0, 1.0);
      let contact = select(intact * min(1.0, mass), 1.0, coupled(frame) || (away <= 0.0 && dot(wall, wall) == 0.0));
      let bond = pose.angular.w * frame.unit.z * contact / mass;
      let coulomb = pose.linear.w * max(-away, 0.0);
      let shear = max(speed - coulomb, 0.0);
      let loose = max(length(vec2(shear, max(away, 0.0))) - bond, 0.0);
      let hold = bond * exp(-loose * frame.unit.y * 4.0);
      // Pull and shear share one bond.
      let pull = clamp(away, 0.0, hold);
      let grip = coulomb + sqrt(max(hold * hold - pull * pull, 0.0));
      slip *= max(1.0 - grip / max(speed, 1e-12), 0.0);
      let next = wall + slip + h.normal * max(away - hold, 0.0);
      if (now.y != 0u) {
        let impulse = (v - next) * mass * frame.unit.w * frame.unit.y * 67108864.0;
        let twist = cross(x, impulse);
        for (var k = 0u; k < 3u; k++) {
          add_wide(index * 12u + 2u * k, impulse[k]);
          add_wide(index * 12u + 6u + 2u * k, twist[k]);
        }
      }
      v = next;
    }
  }
  let fastest = max(abs(v.x), max(abs(v.y), abs(v.z)));
  if (fastest > 0.5) { atomicAdd(&counters[13], 1u); v *= 0.5 / fastest; }
  grid[at] = vec4(v, mass);
}
