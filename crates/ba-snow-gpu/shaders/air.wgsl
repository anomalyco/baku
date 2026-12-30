// Airborne snow. Flakes occupy the first slots for ever and re-enter where
// the flow brings new air in; powder grains are appended, fly, and settle
// back into the material points they came from.
struct Air {
  position: vec3<f32>,
  radius: f32,
  velocity: vec3<f32>,
  kind: u32,
  rotation: vec4<f32>,
  mass: f32,
  age: f32,
  id: u32,
  seed: u32,
};
struct Sky {
  count: vec4<u32>,   // flakes, capacity, frame, seed
  time: vec4<f32>,    // frame seconds, steps, mass one landing flake adds, gravity
  size: vec4<f32>,    // flake diameter range, grain radius range
  mix_to: vec4<f32>,  // cumulative kind shares
  shed: vec4<f32>,    // speed threshold, rate, material, preroll
  lo: vec4<f32>,   // xyz bounds, w coupled
  hi: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> sky: Sky;
@group(0) @binding(2) var<storage, read_write> pool: array<Air>;
@group(0) @binding(3) var<storage, read_write> pool_next: array<Air>;
@group(0) @binding(4) var<storage, read_write> tally: array<atomic<u32>>; // grains, survivors, dropped
@group(0) @binding(5) var<storage, read_write> place: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> strain_a: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> strain_b: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> motion: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read> pages: array<u32>;
@group(0) @binding(11) var<storage, read> cells: array<u32>;
@group(0) @binding(12) var<storage, read> materials: array<Material>;
@group(0) @binding(13) var<storage, read> shapes: array<Shape>;
@group(0) @binding(14) var<storage, read> poses: array<Pose>;
@group(0) @binding(15) var<storage, read> lattice: array<f32>;
@group(0) @binding(16) var<uniform> wind_grid: WindGrid;
@group(0) @binding(17) var<storage, read> wind_field: array<vec4<f32>>;

// Same packed layout as the coupled step: saturation/glaze, pigment,
// color, blue/melt. An appended point must never inherit stale water.
@group(0) @binding(18) var<storage, read_write> wet_stain: array<vec4<u32>>;

// Combine sub-particle returns in a half-cell, per material and frame.
// The hash only chooses a candidate: both halves of the key must match.
// A collision simply falls back to an individual point.
struct Deposit {
  xy: atomic<u32>,
  zm: atomic<u32>,
  units: atomic<u32>,
  sample: atomic<u32>,
};
@group(0) @binding(19) var<storage, read_write> deposits: array<Deposit>;

const POWDER: u32 = 4u;
const FRAGMENT: u32 = 5u;

fn mix_bits(v: u32) -> u32 {
  var x = v;
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
  return x;
}
var<private> stream: u32;
fn dice() -> f32 {
  stream = mix_bits(stream + 0x9e3779b9u);
  return f32(stream >> 8u) / 16777216.0;
}
fn dice3() -> vec3<f32> { let a = dice(); let b = dice(); return vec3(a, b, dice()); }
fn ball() -> vec3<f32> {
  let z = 2.0 * dice() - 1.0;
  let a = 6.2831853 * dice();
  let r = sqrt(max(1.0 - z * z, 0.0));
  return vec3(r * cos(a), r * sin(a), z) * pow(dice(), 0.33333);
}
fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// Measured fall speeds: flat crystals level off near 0.7 m/s, clumps near
// 1.2, graupel keeps gaining with size (Locatelli & Hobbs).
fn fall_speed(kind: u32, radius: f32) -> f32 {
  let mm = max(radius * 2000.0, 0.2);
  switch (kind) {
    case 0u: { return 0.55 * pow(mm, 0.16); }
    case 1u: { return 0.6 * pow(mm, 0.3); }
    case 2u: { return 1.25 * pow(mm, 0.45); }
    case 3u: { return 0.85 * pow(mm, 0.17); }
    default: { return clamp(1.78 * sqrt(mm) * mm / (mm + 0.25), 0.1, 3.0); }
  }
}

var<private> wall: vec3<f32>;
var<private> penetration: f32;
// Snow or solid at a world point: x = 1 solid, 2 snow; yzw = normal.
fn contact(x: vec3<f32>, r: f32) -> vec4<f32> {
  let g = (x - frame.origin_dx.xyz) / frame.origin_dx.w - 0.5;
  if (all(g >= vec3(8.0)) && all(g < vec3<f32>(frame.pages.xyz * 4u) - 8.0)) {
    let c = vec3<u32>(g);
    let slot = pages[page_of(c >> vec3(2u), frame.pages.xyz)];
    if (slot != 0u) {
      let l = c & vec3(3u);
      let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
      // A few fine deposits do not make a load-bearing bed. Use the
      // same three-point threshold in full particle equivalents.
      let end = cells[bin + 1u];
      if (end - cells[bin] >= 3u) {
        var fill = 0.0;
        for (var j = cells[bin]; j < end; j++) {
          let attr = bitcast<u32>(strain_b[j].w);
          // A translating slab cannot arrest its own spray. Count
          // only points travelling less than a cell per frame.
          if (attr != DEAD && length(motion[j].xyz) * sky.time.x < frame.origin_dx.w) {
            fill += fill_of(attr);
          }
          if (fill >= 3.0) { return vec4(2.0, 0.0, 0.0, 1.0); }
        }
      }
    }
  }
  for (var c = 0u; c < frame.pages.w; c++) {
    let h = collide(c, u32(frame.wake.w) - 1u, x);
    if (h.phi < r) {
      wall = h.velocity;
      penetration = r - h.phi;
      return vec4(1.0, h.normal);
    }
  }
  return vec4(0.0);
}

fn enter(anywhere: bool) -> Air {
  var a: Air;
  let span = sky.hi.xyz - sky.lo.xyz;
  let u = dice();
  var kind = 0u;
  while (kind < 3u && u > sky.mix_to[kind]) { kind++; }
  // Exponential size spectrum, clipped to the requested range.
  let size = min(sky.size.x - log(max(1.0 - dice(), 1e-6)) * (sky.size.y - sky.size.x) * 0.3, sky.size.y);
  a.kind = kind;
  a.radius = 0.5 * size * select(1.0, 0.45, kind == 2u);
  let vt = fall_speed(kind, a.radius);
  var p = sky.lo.xyz + dice3() * span;
  if (!anywhere) {
    let flow = vec3(abs(wind_grid.mean.xy) * span.yx * span.z, max(vt - wind_grid.mean.z, 0.05) * span.x * span.y);
    let pick = dice() * (flow.x + flow.y + flow.z);
    if (pick < flow.x) {
      p.x = select(sky.hi.x, sky.lo.x, wind_grid.mean.x > 0.0);
    } else if (pick < flow.x + flow.y) {
      p.y = select(sky.hi.y, sky.lo.y, wind_grid.mean.y > 0.0);
    } else {
      p.z = sky.hi.z;
    }
  }
  a.position = p;
  a.velocity = wind_grid.mean.xyz - vec3(0.0, 0.0, vt);
  let q = vec4(ball(), dice() * 2.0 - 1.0);
  a.rotation = q / max(length(q), 1e-6);
  a.seed = stream;
  return a;
}

@compute @workgroup_size(64)
fn seed_flakes(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= sky.count.x) { return; }
  stream = mix_bits(i ^ mix_bits(sky.count.w));
  var a = enter(true);
  a.id = i;
  pool[i] = a;
}

// Only snowfall has a statistical flux. Powder was debited from a
// specific material in integral 10-bit fill units, so return it exactly.
fn settle(x: vec3<f32>, mass: f32, source: u32, precipitation: bool) {
  let m = materials[source];
  let full = m.bond.z * frame.unit.w;
  let least = 0.2;
  var fill = mass / full;
  if (precipitation && fill < least) {
    if (dice() * least > fill) { return; }
    fill = least;
  }
  let g = (x - frame.origin_dx.xyz) / frame.origin_dx.w;
  if (any(g < vec3(9.0)) || any(g > vec3<f32>(frame.pages.xyz * 4u) - 9.0)) { return; }
  let n = atomicAdd(&counters[0], 1u);
  if (n >= arrayLength(&place)) {
    atomicSub(&counters[0], 1u);
    atomicAdd(&tally[2], 1u);
    return;
  }
  place[n] = vec4(vec3<u32>(g * FX), 0u);
  strain_a[n] = vec4(0.0, 0.0, 0.0, 1.0);
  strain_b[n] = vec4(0.0, 0.0, 0.0, bitcast<f32>(source | select(FRESH, 0u, precipitation) | (u32(round(min(fill, 1.0) * 1023.0)) << 8u) | (u32(dice() * 255.0) << 18u) | (u32(dice() * 15.99) << 28u)));
  motion[n] = vec4(0.0);
  if (sky.lo.w != 0.0) {
    wet_stain[n] = vec4(pack2x16unorm(vec2(m.limits.y, 0.0)), 0u, 0u, 0u);
  }
}

var<private> body: Air;
fn fly() -> bool {
  let steps = u32(sky.time.y);
  let dt = sky.time.x / sky.time.y;
  let pellet = body.kind == FRAGMENT;
  // Larger fragments keep their ballistic inertia. Fine powder follows
  // the local, moving-solid wind field on a shorter relaxation time.
  let vt = select(fall_speed(body.kind, body.radius), sqrt(9.81 * body.radius * 750.0), pellet);
  let h1 = f32(body.seed & 1023u) / 1023.0;
  let h2 = f32((body.seed >> 10u) & 1023u) / 1023.0;
  let flat_kind = body.kind < 2u || body.kind == 3u;
  for (var s = 0u; s < steps; s++) {
    let t = body.age;
    var air = wind_at(body.position);
    if (body.kind == POWDER) {
      for (var j = 0u; j < frame.pages.w; j++) {
        let h = collide(j, u32(frame.wake.w) - 1u, body.position);
        let d = h.phi / frame.origin_dx.w;
        // Beyond two cells a deforming SDF reports a speed bound only.
        if (d > 0.0 && d < 2.0) {
          let wake = 1.0 - smoothstep(0.0, 2.0, d);
          air += (h.velocity - air) * wake;
        }
      }
    }
    if (flat_kind) {
      // Flat crystals sideslip as they rock.
      let w = 4.0 + 7.0 * h1;
      air += 0.3 * vt * vec3(cos(w * t + 6.28 * h2), sin(w * t * 0.83 + 6.28 * h1), 0.35 * sin(2.0 * w * t));
    }
    let k = sky.time.w * max(length(air - body.velocity), 0.35 * vt) / (vt * vt) * dt;
    body.velocity = (body.velocity - vec3(0.0, 0.0, sky.time.w * dt) + k * air) / (1.0 + k);
    let to = body.position + body.velocity * dt;
    body.age += dt;
    let hit = contact(to, body.radius);
    if (hit.x > 0.0) {
      if (body.kind != POWDER && !pellet) {
        body.rotation = hit;
        return true;
      }
      let n = hit.yzw;
      let surface = select(vec3(0.0), wall, hit.x == 1.0);
      let rel = body.velocity - surface;
      let vn = dot(rel, n);
      let slip = rel - vn * n;
      // Deposit only onto a supporting surface. A receding boot or a
      // steep wall deflects loose snow instead of seeding a new sheet.
      let resting = dot(surface, surface) < 0.01 && n.z > 0.75;
      // Rebound only if the outgoing apex clears the fragment radius.
      let rebound = pellet && -0.24 * vn > sqrt(2.0 * sky.time.w * body.radius);
      if (resting && !rebound) { return true; }
      let restitution = select(0.0, 0.24, pellet);
      let slide = max(0.0, 1.0 + 0.38 * min(vn, 0.0) / max(length(slip), 1e-6));
      body.velocity = surface + slide * slip + n * max(vn, -restitution * vn);
      if (hit.x == 1.0) {
        body.position = to + n * penetration;
      } else {
        body.position += n * body.radius;
      }
      continue;
    }
    body.position = to;
    let spin = (vec3(h1, h2, fract(h1 * 7.3 + h2)) - 0.5) * (4.0 + 10.0 * h2) * dt;
    let q = quat_mul(vec4(0.5 * spin, 1.0), body.rotation);
    body.rotation = q / length(q);
  }
  return false;
}

@compute @workgroup_size(64)
fn flakes(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= sky.count.x) { return; }
  body = pool[i];
  stream = mix_bits(i ^ mix_bits(sky.count.z ^ mix_bits(sky.count.w + 7u)));
  let landed = fly();
  let out = any(body.position < sky.lo.xyz) || any(body.position > sky.hi.xyz);
  if (landed || out) {
    if (landed && sky.shed.w == 0.0 && sky.time.z > 0.0 && body.rotation.w > 0.25) {
      settle(body.position, sky.time.z, u32(sky.shed.z), true);
    }
    body = enter(false);
    // Spread the re-entry over the frame so arrivals do not form sheets.
    body.position += body.velocity * sky.time.x * dice();
    body.id = i;
  }
  pool[i] = body;
}

// Loose, fast snow at the surface sheds grains. Retain liquid-bearing
// donors until the airborne representation can carry water and pigment.
@compute @workgroup_size(256)
fn shed(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= atomicLoad(&counters[1])) { return; }
  let attr = bitcast<u32>(strain_b[i].w);
  if (attr == DEAD) { return; }
  let v = motion[i].xyz;
  let speed = length(v);
  if (speed < sky.shed.x * 0.5) { return; }
  let m = materials[attr & 255u];
  if (m.limits.y > 0.06) { return; }
  if (sky.lo.w != 0.0) {
    let ws = wet_stain[i];
    if ((ws.x | ws.y | (ws.w >> 16u)) != 0u) { return; }
  }
  let share = motion[i].w / (8.0 * m.bond.z);
  let fill = fill_of(attr);
  let damage = strain_a[i].w;
  stream = mix_bits(i ^ mix_bits(sky.count.z ^ mix_bits(sky.count.w + 13u)));
  let alone = share < 0.2 && damage > 0.3;
  // Release exposed, broken clusters as tumbling aggregates. Dense
  // supports stay on the grid; the probability is a per-second hazard.
  // The supporting surface matters even in a dense patch. A rapidly
  // moving face can lift fractured snow on its upper side. On a steep
  // face the grains slide under gravity instead of moving as one sheet.
  let x = frame.origin_dx.xyz + vec3<f32>(place[i].xyz) / FX * frame.origin_dx.w;
  var exposed = 1.0 - smoothstep(0.20, 0.38, share);
  if (damage > 0.7 && speed > sky.shed.x) {
    for (var c = 0u; c < frame.pages.w; c++) {
      let h = collide(c, u32(frame.wake.w) - 1u, x);
      let d = h.phi / frame.origin_dx.w;
      if (d >= 2.0 || dot(h.velocity, h.velocity) == 0.0) { continue; }
      let slope = 1.0 - smoothstep(0.0, 0.85, h.normal.z);
      let slip = length(h.velocity - v) * sky.time.x / frame.origin_dx.w;
      exposed = max(exposed, slope * smoothstep(0.0, 1.0, slip) * (1.0 - smoothstep(0.5, 2.0, d)));
    }
  }
  let release = smoothstep(0.7, 1.0, damage) * exposed * (1.0 - m.extra.w);
  let pellet = (alone || dice() < 1.0 - exp(-release * speed * sky.time.x / frame.origin_dx.w)) && fill > 0.25;
  // A cohesive aggregate can tumble whole without atomising into
  // fresh powder. Scale the fine fraction by the remaining grain bonds.
  let friable = 1.0 - smoothstep(0.0, 0.06, m.limits.y);
  var want = friable * sky.shed.y * sky.time.x * max(speed / sky.shed.x - 1.0, 0.0) * clamp(1.6 - 2.0 * share, 0.0, 1.0) * (0.15 + 0.85 * damage);
  // Do not split fine returns into ever smaller donors on each bounce.
  if (fill < 0.2 && !alone) { return; }
  if (alone || pellet) { want = 1.0; }
  let available = (attr >> 8u) & 1023u;
  let n = min(min(u32(want + dice()), 24u), available);
  if (n == 0u) { return; }

  var grain = array<f32, 24>();
  var total = 0.0;
  for (var k = 0u; k < n; k++) {
    let r = sky.size.z * pow(sky.size.w / sky.size.z, pow(dice(), 1.3));
    grain[k] = r;
    total += 4.18879 * r * r * r * 350.0;
  }
  let unit = m.bond.z * frame.unit.w / 1023.0;
  let debit = select(min(available, u32(round(total / unit))), available, alone || pellet);
  if (debit < n) { return; }
  let whole = debit == available;
  let at = atomicAdd(&tally[0], n);
  if (at + n > sky.count.y) { atomicSub(&tally[0], n); return; }
  var remaining = debit;
  if (whole) {
    strain_b[i].w = bitcast<f32>(DEAD);
  } else {
    let left = available - debit;
    strain_b[i].w = bitcast<f32>((attr & ~(1023u << 8u)) | (left << 8u));
  }
  for (var k = 0u; k < n; k++) {
    var a: Air;
    let trial = grain[k];
    let mass = 4.18879 * trial * trial * trial * 350.0;
    let share_units = u32(round(mass / max(total, 1e-20) * f32(remaining)));
    let tail = n - k - 1u;
    let units = select(clamp(share_units, 1u, remaining - tail), remaining, tail == 0u);
    a.mass = f32(units) * unit;
    total -= mass;
    remaining -= units;
    // Volume-equivalent radius, including the lower packing density of
    // a fragment that still has internal pores.
    let rho = select(350.0, m.bond.z * frame.unit.w * 8.0 / pow(frame.origin_dx.w, 3.0), pellet);
    let r = pow(a.mass / (4.18879 * rho), 1.0 / 3.0);
    var p = x + ball() * frame.origin_dx.w * 0.6;
    if (all(sky.hi.xyz > sky.lo.xyz)) {
      p = clamp(p, sky.lo.xyz + vec3(r), sky.hi.xyz - vec3(r));
    }
    a.position = p;
    a.radius = r;
    a.velocity = v * (0.75 + 0.45 * dice()) + ball() * speed * 0.28;
    a.kind = select(POWDER, FRAGMENT, pellet);
    let q = vec4(ball(), dice() * 2.0 - 1.0);
    a.rotation = q / max(length(q), 1e-6);
    if (pellet) { a.velocity = v; }
    a.age = 0.0;
    a.id = mix_bits(i ^ (sky.count.z << 12u)) + k;
    a.seed = (mix_bits(stream + k) & 0xffffffu) | ((attr & 255u) << 24u);
    pool[sky.count.x + at + k] = a;
  }
}

@compute @workgroup_size(64)
fn grains(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= atomicLoad(&tally[0])) { return; }
  body = pool[sky.count.x + i];
  stream = mix_bits(body.id ^ mix_bits(sky.count.z + 29u));
  if (fly()) {
    let source = body.seed >> 24u;
    let full = materials[source].bond.z * frame.unit.w;
    if (body.mass < 0.2 * full) {
      let key = vec3<u32>((body.position - frame.origin_dx.xyz) * (2.0 / frame.origin_dx.w));
      let xy = 1u + key.x + (key.y << 16u);
      let zm = 1u + key.z + (source << 16u);
      let b = mix_bits(xy ^ mix_bits(zm)) % sky.count.y;
      let col = atomicCompareExchangeWeak(&deposits[b].xy, 0u, xy);
      if (col.exchanged || col.old_value == xy) {
        let row = atomicCompareExchangeWeak(&deposits[b].zm, 0u, zm);
        if (row.exchanged || row.old_value == zm) {
          let units = u32(round(body.mass / full * 1023.0));
          let prior = atomicAdd(&deposits[b].units, units);
          if (prior == 0u) {
            pool[sky.count.x + i] = body;
            atomicStore(&deposits[b].sample, i);
          }
          // A full point is emitted where the quantum boundary was crossed.
          if (prior % 1023u + units >= 1023u) { settle(body.position, full, source, false); }
          return;
        }
      }
    }
    settle(body.position, body.mass, source, false);
    return;
  }
  if (any(body.position < sky.lo.xyz) || any(body.position > sky.hi.xyz)) { return; }
  pool_next[sky.count.x + atomicAdd(&tally[1], 1u)] = body;
}

@compute @workgroup_size(64)
fn deposit(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= sky.count.y) { return; }
  let units = atomicLoad(&deposits[i].units) % 1023u;
  if (units == 0u) { return; }
  let a = pool[sky.count.x + atomicLoad(&deposits[i].sample)];
  let source = a.seed >> 24u;
  stream = mix_bits(a.id ^ sky.count.z);
  settle(a.position, f32(units) * materials[source].bond.z * frame.unit.w / 1023.0, source, false);
}

@compute @workgroup_size(64)
fn keep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= atomicLoad(&tally[1])) { return; }
  pool[sky.count.x + i] = pool_next[sky.count.x + i];
}
@compute @workgroup_size(1)
fn finish() {
  atomicStore(&tally[0], atomicLoad(&tally[1]));
  atomicStore(&tally[1], 0u);
}
