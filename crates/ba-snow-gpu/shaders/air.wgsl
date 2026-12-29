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
  lo: vec4<f32>,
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

const POWDER: u32 = 4u;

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

// Snow or solid at a world point: x = 1 solid, 2 snow; yzw = normal.
fn contact(x: vec3<f32>, r: f32) -> vec4<f32> {
  let g = (x - frame.origin_dx.xyz) / frame.origin_dx.w - 0.5;
  if (all(g >= vec3(8.0)) && all(g < vec3<f32>(frame.pages.xyz * 4u) - 8.0)) {
    let c = vec3<u32>(g);
    let slot = pages[page_of(c >> vec3(2u), frame.pages.xyz)];
    if (slot != 0u) {
      let l = c & vec3(3u);
      let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
      if (cells[bin + 1u] - cells[bin] >= 3u) { return vec4(2.0, 0.0, 0.0, 1.0); }
    }
  }
  for (var c = 0u; c < frame.pages.w; c++) {
    let h = collide(c, u32(frame.wake.w) - 1u, x);
    if (h.phi < r) { return vec4(1.0, h.normal); }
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

// Puts landed mass back into the snow as whole points, unbiased on average.
fn settle(x: vec3<f32>, mass: f32) {
  let m = materials[u32(sky.shed.z)];
  let full = m.bond.z * frame.unit.w;
  let least = 0.2;
  var fill = mass / full;
  if (fill < least) {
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
  strain_b[n] = vec4(0.0, 0.0, 0.0, bitcast<f32>(u32(sky.shed.z) | (u32(round(min(fill, 1.0) * 1023.0)) << 8u) | (u32(dice() * 255.0) << 18u) | (u32(dice() * 15.99) << 28u)));
  motion[n] = vec4(0.0);
}

var<private> body: Air;
fn fly() -> bool {
  let steps = u32(sky.time.y);
  let dt = sky.time.x / sky.time.y;
  let vt = fall_speed(body.kind, body.radius);
  let h1 = f32(body.seed & 1023u) / 1023.0;
  let h2 = f32((body.seed >> 10u) & 1023u) / 1023.0;
  let flat_kind = body.kind < 2u || body.kind == 3u;
  for (var s = 0u; s < steps; s++) {
    let t = body.age;
    var air = wind_at(body.position);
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
      body.rotation = hit;
      return true;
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
      settle(body.position, sky.time.z);
    }
    body = enter(false);
    // Spread the re-entry over the frame so arrivals do not form sheets.
    body.position += body.velocity * sky.time.x * dice();
    body.id = i;
  }
  pool[i] = body;
}

// Loose, fast snow at the surface sheds grains; points left alone in the air
// turn into grains entirely.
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
  let dryness = clamp(1.0 - m.limits.y * 0.85, 0.15, 1.0);
  let share = motion[i].w / (8.0 * m.bond.z);
  let fill = fill_of(attr);
  let damage = strain_a[i].w;
  stream = mix_bits(i ^ mix_bits(sky.count.z ^ mix_bits(sky.count.w + 13u)));
  let alone = share < 0.28 && damage > 0.25;
  var want = sky.shed.y * sky.time.x * max(speed / sky.shed.x - 1.0, 0.0) * clamp(1.6 - 2.0 * share, 0.0, 1.0) * (0.15 + 0.85 * damage) * (0.65 + 0.85 * dryness);
  if (alone) { want = 8.0; }
  let n = min(u32(want + dice()), 24u);
  if (n == 0u) { return; }
  let point_mass = m.bond.z * frame.unit.w * fill;
  var grain = array<f32, 24>();
  var total = 0.0;
  for (var k = 0u; k < n; k++) {
    let r = sky.size.z * pow(sky.size.w / sky.size.z, pow(dice(), 1.9));
    grain[k] = r;
    total += 4.18879 * r * r * r * 350.0;
  }
  let whole = alone || total > 0.7 * point_mass;
  let at = atomicAdd(&tally[0], n);
  if (at + n > sky.count.y) { atomicSub(&tally[0], n); return; }
  let scale = select(1.0, point_mass / total, whole);
  if (whole) {
    strain_b[i].w = bitcast<f32>(DEAD);
  } else {
    let left = u32(max(round((1.0 - total / point_mass) * fill * 1023.0), 1.0));
    strain_b[i].w = bitcast<f32>((attr & ~(1023u << 8u)) | (left << 8u));
  }
  let x = frame.origin_dx.xyz + vec3<f32>(place[i].xyz) / FX * frame.origin_dx.w;
  let horiz = length(v.xy);
  for (var k = 0u; k < n; k++) {
    var a: Air;
    let r = grain[k];
    var p = x + ball() * frame.origin_dx.w * 0.6 + vec3(0.0, 0.0, frame.origin_dx.w * 0.35 * dryness);
    if (all(sky.hi.xyz > sky.lo.xyz)) {
      p = clamp(p, sky.lo.xyz + vec3(r), sky.hi.xyz - vec3(r));
    }
    a.position = p;
    a.radius = r;
    let up_kick = vec3(0.0, 0.0, horiz * (0.18 + 0.30 * dice()) * dryness);
    a.velocity = v * (0.75 + 0.45 * dice()) + ball() * speed * 0.28 + up_kick;
    a.kind = POWDER;
    let q = vec4(ball(), dice() * 2.0 - 1.0);
    a.rotation = q / max(length(q), 1e-6);
    a.mass = 4.18879 * r * r * r * 350.0 * scale;
    a.age = 0.0;
    a.id = mix_bits(i ^ (sky.count.z << 12u)) + k;
    a.seed = mix_bits(stream + k);
    pool[sky.count.x + at + k] = a;
  }
}

@compute @workgroup_size(64)
fn grains(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 64u + li;
  if (i >= atomicLoad(&tally[0])) { return; }
  body = pool[sky.count.x + i];
  stream = mix_bits(body.id ^ mix_bits(sky.count.z + 29u));
  if (fly()) { settle(body.position, body.mass); return; }
  if (any(body.position < sky.lo.xyz) || any(body.position > sky.hi.xyz)) { return; }
  pool_next[sky.count.x + atomicAdd(&tally[1], 1u)] = body;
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
