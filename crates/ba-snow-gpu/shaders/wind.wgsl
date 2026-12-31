struct WindGrid {
  dims: vec4<u32>,
  origin_cell: vec4<f32>,
  mean: vec4<f32>,
  eddy: vec4<f32>,
};

@group(0) @binding(0) var<uniform> wind_grid: WindGrid;
@group(0) @binding(1) var<storage, read> wind_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> wind_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> wind_solid: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> wind_scratch: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> wind_pressure: array<f32>;
@group(0) @binding(6) var<storage, read_write> wind_div: array<f32>;
@group(0) @binding(7) var<storage, read_write> wind_mask: array<u32>;

@group(0) @binding(8) var<uniform> frame: Frame;
@group(0) @binding(9) var<storage, read> shapes: array<Shape>;
@group(0) @binding(10) var<storage, read> poses: array<Pose>;
@group(0) @binding(11) var<storage, read> lattice: array<f32>;

@group(1) @binding(0) var<uniform> step: vec4<f32>;

fn cell_count() -> u32 {
  return wind_grid.dims.x * wind_grid.dims.y * wind_grid.dims.z;
}

fn cell_of(i: u32) -> vec3<u32> {
  let d = wind_grid.dims.xyz;
  return vec3<u32>(i % d.x, (i / d.x) % d.y, i / (d.x * d.y));
}

fn index_of(c: vec3<u32>) -> u32 {
  let d = wind_grid.dims.xyz;
  return c.x + d.x * (c.y + d.y * c.z);
}

fn cell_center(c: vec3<u32>) -> vec3<f32> {
  return wind_grid.origin_cell.xyz + (vec3<f32>(c) + 0.5) * wind_grid.origin_cell.w;
}

fn is_inflow(c: vec3<u32>) -> bool {
  let d = wind_grid.dims.xyz;
  let m = wind_grid.mean.xyz;
  if (c.x == 0u && m.x > 1e-6) { return true; }
  if (c.x + 1u == d.x && m.x < -1e-6) { return true; }
  if (c.y == 0u && m.y > 1e-6) { return true; }
  if (c.y + 1u == d.y && m.y < -1e-6) { return true; }
  if (c.z == 0u && m.z > 1e-6) { return true; }
  if (c.z + 1u == d.z && m.z < -1e-6) { return true; }
  return false;
}

// Inflow keeps its speed like a solid does; the pressure works around it.
fn is_fixed(n: vec3<i32>, w: f32) -> bool { return w > 0.5 || is_inflow(vec3<u32>(n)); }

// Every other side of the box is open. Air drawn in there is fresh wind, so an
// eddy that crosses the edge can never turn the whole field around.
fn draws_in(c: vec3<u32>, v: vec3<f32>) -> bool {
  let last = wind_grid.dims.xyz - 1u;
  let low = (c == vec3(0u)) & (v > vec3(0.0));
  let high = (c == last) & (v < vec3(0.0));
  return any(low | high);
}

fn gust_wind(p: vec3<f32>, time: f32, gust: f32) -> vec3<f32> {
  let m = wind_grid.mean.xyz;
  let speed = length(m);
  if (speed < 1e-6) { return vec3(0.0); }
  let dir = m / speed;
  let up = select(vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0), abs(dir.z) > 0.9);
  let side = normalize(cross(dir, up));
  let bin = cross(dir, side);
  let seed = wind_grid.eddy.z;
  let phase = dot(p, dir) * 0.75 - time * 0.8 + seed * 0.37;
  let strength = 1.0 + gust * (0.65 * sin(phase) + 0.35 * sin(phase * 0.47 + 1.3 + time * 0.13));
  let turn = gust * 0.16;
  let d = normalize(dir + turn * (sin(phase * 0.61 + 0.4) * side + 0.7 * cos(phase * 0.39 + time * 0.09) * bin));
  return d * speed * max(strength, 0.0);
}

fn trilinear(pos: vec3<f32>, src: u32) -> vec4<f32> {
  let dims = vec3<f32>(wind_grid.dims.xyz);
  let f = clamp((pos - wind_grid.origin_cell.xyz) / wind_grid.origin_cell.w - 0.5, vec3(0.0), dims - 1.0);
  let ii = vec3<i32>(floor(f));
  let t = f - vec3<f32>(ii);
  let hi = vec3<i32>(dims) - 1;
  let i0 = clamp(ii, vec3<i32>(0), hi);
  let i1 = min(i0 + vec3(1), hi);
  let d = wind_grid.dims.xyz;
  let x0 = u32(i0.x); let y0 = u32(i0.y); let z0 = u32(i0.z);
  let x1 = u32(i1.x); let y1 = u32(i1.y); let z1 = u32(i1.z);
  let row = d.x;
  let sheet = d.x * d.y;
  var v000: vec4<f32>;
  var v100: vec4<f32>;
  var v010: vec4<f32>;
  var v110: vec4<f32>;
  var v001: vec4<f32>;
  var v101: vec4<f32>;
  var v011: vec4<f32>;
  var v111: vec4<f32>;
  if (src == 0u) {
    v000 = wind_field[x0 + row * y0 + sheet * z0];
    v100 = wind_field[x1 + row * y0 + sheet * z0];
    v010 = wind_field[x0 + row * y1 + sheet * z0];
    v110 = wind_field[x1 + row * y1 + sheet * z0];
    v001 = wind_field[x0 + row * y0 + sheet * z1];
    v101 = wind_field[x1 + row * y0 + sheet * z1];
    v011 = wind_field[x0 + row * y1 + sheet * z1];
    v111 = wind_field[x1 + row * y1 + sheet * z1];
  } else {
    v000 = wind_scratch[x0 + row * y0 + sheet * z0];
    v100 = wind_scratch[x1 + row * y0 + sheet * z0];
    v010 = wind_scratch[x0 + row * y1 + sheet * z0];
    v110 = wind_scratch[x1 + row * y1 + sheet * z0];
    v001 = wind_scratch[x0 + row * y0 + sheet * z1];
    v101 = wind_scratch[x1 + row * y0 + sheet * z1];
    v011 = wind_scratch[x0 + row * y1 + sheet * z1];
    v111 = wind_scratch[x1 + row * y1 + sheet * z1];
  }
  let a = mix(v000, v100, t.x);
  let b = mix(v010, v110, t.x);
  let c = mix(v001, v101, t.x);
  let e = mix(v011, v111, t.x);
  return mix(mix(a, b, t.y), mix(c, e, t.y), t.z);
}

fn neighbor_index(c: vec3<i32>) -> u32 {
  let d = vec3<i32>(wind_grid.dims.xyz) - 1;
  let k = clamp(c, vec3<i32>(0), d);
  return index_of(vec3<u32>(k));
}

fn curl_at(c: vec3<u32>) -> vec3<f32> {
  let ci = vec3<i32>(c);
  let px = neighbor_index(ci + vec3<i32>(1, 0, 0));
  let mx = neighbor_index(ci - vec3<i32>(1, 0, 0));
  let py = neighbor_index(ci + vec3<i32>(0, 1, 0));
  let my = neighbor_index(ci - vec3<i32>(0, 1, 0));
  let pz = neighbor_index(ci + vec3<i32>(0, 0, 1));
  let mz = neighbor_index(ci - vec3<i32>(0, 0, 1));
  let ux1 = wind_scratch[px].xyz;
  let ux0 = wind_scratch[mx].xyz;
  let uy1 = wind_scratch[py].xyz;
  let uy0 = wind_scratch[my].xyz;
  let uz1 = wind_scratch[pz].xyz;
  let uz0 = wind_scratch[mz].xyz;
  let s = 0.5 / wind_grid.origin_cell.w;
  return vec3((uz1.y - uz0.y) - (uy1.z - uy0.z),
              (ux1.z - ux0.z) - (uz1.x - uz0.x),
              (uy1.x - uy0.x) - (ux1.y - ux0.y)) * s;
}

@compute @workgroup_size(256)
fn init(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  let n = cell_count();
  if (i >= n) { return; }
  wind_out[i] = vec4(wind_grid.mean.xyz, 0.0);
}

@compute @workgroup_size(256)
fn voxelise(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let cell = (wg.x + wg.y * ROW) * 256u + li;
  let n = cell_count();
  if (cell >= n) { return; }
  let c = cell_of(cell);
  let x = cell_center(c);
  let sub = u32(max(step.z, 0.0));
  let count = frame.pages.w;
  var best = 1e30;
  var v = vec3(0.0);
  var hit = false;
  for (var i = 0u; i < count; i++) {
    let h = collide(i, sub, x);
    if (h.phi <= 0.0 && h.phi < best) {
      best = h.phi;
      v = h.velocity;
      hit = true;
    }
  }
  wind_solid[cell] = select(vec4<f32>(0.0), vec4<f32>(v, 1.0), hit);
}

@compute @workgroup_size(256)
fn advect_forward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  let n = cell_count();
  if (i >= n) { return; }
  let c = cell_of(i);
  let s = wind_solid[i];
  if (s.w > 0.5) {
    wind_out[i] = s;
    return;
  }
  let x = cell_center(c);
  if (is_inflow(c)) {
    wind_out[i] = vec4(gust_wind(x, step.x, step.w), 0.0);
    return;
  }
  let u = wind_field[i].xyz;
  let src = x - step.y * u;
  wind_out[i] = vec4(trilinear(src, 0u).xyz, 0.0);
}

fn stencil_bound(pos: vec3<f32>, high: bool) -> vec3<f32> {
  let dims = vec3<f32>(wind_grid.dims.xyz);
  let f = clamp((pos - wind_grid.origin_cell.xyz) / wind_grid.origin_cell.w - 0.5, vec3(0.0), dims - 1.0);
  let ii = vec3<i32>(floor(f));
  let hi = vec3<i32>(dims) - 1;
  let i0 = clamp(ii, vec3<i32>(0), hi);
  let i1 = min(i0 + vec3(1), hi);
  let d = wind_grid.dims.xyz;
  let row = d.x;
  let sheet = d.x * d.y;
  var b = select(vec3<f32>(1e30), vec3<f32>(-1e30), high);
  for (var k = 0; k < 8; k++) {
    let cx = select(i0.x, i1.x, (k & 1) != 0);
    let cy = select(i0.y, i1.y, (k & 2) != 0);
    let cz = select(i0.z, i1.z, (k & 4) != 0);
    let v = wind_field[u32(cx) + row * u32(cy) + sheet * u32(cz)].xyz;
    b = select(min(b, v), max(b, v), high);
  }
  return b;
}

@compute @workgroup_size(256)
fn advect_correct(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  let n = cell_count();
  if (i >= n) { return; }
  let c = cell_of(i);
  let s = wind_solid[i];
  if (s.w > 0.5) {
    wind_out[i] = s;
    return;
  }
  let x = cell_center(c);
  if (is_inflow(c)) {
    wind_out[i] = vec4(gust_wind(x, step.x, step.w), 0.0);
    return;
  }
  let u0 = wind_field[i].xyz;
  let xt = wind_scratch[i].xyz;
  let back = trilinear(x + step.y * xt, 1u).xyz;
  var v = xt + 0.5 * (u0 - back);
  let src = x - step.y * u0;
  v = clamp(v, stencil_bound(src, false), stencil_bound(src, true));

  let ci = vec3<i32>(c);
  let hi = vec3<i32>(wind_grid.dims.xyz) - 1;
  let omega = curl_at(c);
  let mx = length(curl_at(vec3<u32>(clamp(ci + vec3<i32>(-1, 0, 0), vec3<i32>(0), hi))));
  let px = length(curl_at(vec3<u32>(clamp(ci + vec3<i32>(1, 0, 0), vec3<i32>(0), hi))));
  let my = length(curl_at(vec3<u32>(clamp(ci + vec3<i32>(0, -1, 0), vec3<i32>(0), hi))));
  let py = length(curl_at(vec3<u32>(clamp(ci + vec3<i32>(0, 1, 0), vec3<i32>(0), hi))));
  let mz = length(curl_at(vec3<u32>(clamp(ci + vec3<i32>(0, 0, -1), vec3<i32>(0), hi))));
  let pz = length(curl_at(vec3<u32>(clamp(ci + vec3<i32>(0, 0, 1), vec3<i32>(0), hi))));
  let h = wind_grid.origin_cell.w;
  let grad = vec3(px - mx, py - my, pz - mz) / (2.0 * h);
  let nrm = grad / max(length(grad), 1e-12);
  // Keeps shed eddies alive at the coarse grid resolution.
  v += step.y * 0.5 * h * cross(nrm, omega);
  wind_out[i] = vec4(v, 0.0);
}

fn base_x(n: vec3<i32>, self_x: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(n < vec3<i32>(0)) || any(n >= d)) {
    return self_x;
  }
  let i = index_of(vec3<u32>(n));
  let other = wind_field[i];
  return select(0.5 * (self_x + other.x), other.x, is_fixed(n, other.w));
}

fn base_y(n: vec3<i32>, self_y: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(n < vec3<i32>(0)) || any(n >= d)) {
    return self_y;
  }
  let i = index_of(vec3<u32>(n));
  let other = wind_field[i];
  return select(0.5 * (self_y + other.y), other.y, is_fixed(n, other.w));
}

fn base_z(n: vec3<i32>, self_z: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(n < vec3<i32>(0)) || any(n >= d)) {
    return self_z;
  }
  let i = index_of(vec3<u32>(n));
  let other = wind_field[i];
  return select(0.5 * (self_z + other.z), other.z, is_fixed(n, other.w));
}

fn divergence_at(c: vec3<u32>) -> f32 {
  let ci = vec3<i32>(c);
  let v = wind_field[index_of(c)].xyz;
  let xp = base_x(ci + vec3<i32>(1, 0, 0), v.x);
  let xm = base_x(ci - vec3<i32>(1, 0, 0), v.x);
  let yp = base_y(ci + vec3<i32>(0, 1, 0), v.y);
  let ym = base_y(ci - vec3<i32>(0, 1, 0), v.y);
  let zp = base_z(ci + vec3<i32>(0, 0, 1), v.z);
  let zm = base_z(ci - vec3<i32>(0, 0, 1), v.z);
  return (xp - xm + yp - ym + zp - zm) / wind_grid.origin_cell.w;
}

@compute @workgroup_size(256)
fn diverge(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  let n = cell_count();
  if (i >= n) { return; }
  let solid = is_fixed(vec3<i32>(cell_of(i)), wind_field[i].w);
  wind_mask[i] = select(0u, 1u, solid);
  wind_div[i] = select(divergence_at(cell_of(i)), 0.0, solid);
}

fn pressure_neighbor(c: vec3<i32>, self_p: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(c < vec3<i32>(0)) || any(c >= d)) {
    return 0.0;
  }
  let i = index_of(vec3<u32>(c));
  if (wind_mask[i] != 0u) { return self_p; }
  return wind_pressure[i];
}

fn relax(id: u32, color: u32) {
  let c = cell_of(id);
  if (((c.x + c.y + c.z) & 1u) != color) { return; }
  if (wind_mask[id] != 0u) {
    wind_pressure[id] = 0.0;
    return;
  }
  let ci = vec3<i32>(c);
  let p_self = wind_pressure[id];
  let sum = pressure_neighbor(ci + vec3<i32>(1, 0, 0), p_self)
    + pressure_neighbor(ci - vec3<i32>(1, 0, 0), p_self)
    + pressure_neighbor(ci + vec3<i32>(0, 1, 0), p_self)
    + pressure_neighbor(ci - vec3<i32>(0, 1, 0), p_self)
    + pressure_neighbor(ci + vec3<i32>(0, 0, 1), p_self)
    + pressure_neighbor(ci - vec3<i32>(0, 0, 1), p_self);
  let h = wind_grid.origin_cell.w;
  let gs = (sum - h * h * wind_div[id]) / 6.0;
  wind_pressure[id] = mix(p_self, gs, 1.85);
}

@compute @workgroup_size(256)
fn pressure_red(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= cell_count()) { return; }
  relax(i, 0u);
}

@compute @workgroup_size(256)
fn pressure_black(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  if (i >= cell_count()) { return; }
  relax(i, 1u);
}

fn face_x(n: vec3<i32>, sign: f32, self_x: f32, p_self: f32, h: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(n < vec3<i32>(0)) || any(n >= d)) {
    return self_x + sign * p_self / h;
  }
  let i = index_of(vec3<u32>(n));
  let other = wind_field[i];
  let fixed = is_fixed(n, other.w);
  let base = select(0.5 * (self_x + other.x), other.x, fixed);
  let po = select(wind_pressure[i], p_self, fixed);
  return base - sign * (po - p_self) / h;
}

fn face_y(n: vec3<i32>, sign: f32, self_y: f32, p_self: f32, h: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(n < vec3<i32>(0)) || any(n >= d)) {
    return self_y + sign * p_self / h;
  }
  let i = index_of(vec3<u32>(n));
  let other = wind_field[i];
  let fixed = is_fixed(n, other.w);
  let base = select(0.5 * (self_y + other.y), other.y, fixed);
  let po = select(wind_pressure[i], p_self, fixed);
  return base - sign * (po - p_self) / h;
}

fn face_z(n: vec3<i32>, sign: f32, self_z: f32, p_self: f32, h: f32) -> f32 {
  let d = vec3<i32>(wind_grid.dims.xyz);
  if (any(n < vec3<i32>(0)) || any(n >= d)) {
    return self_z + sign * p_self / h;
  }
  let i = index_of(vec3<u32>(n));
  let other = wind_field[i];
  let fixed = is_fixed(n, other.w);
  let base = select(0.5 * (self_z + other.z), other.z, fixed);
  let po = select(wind_pressure[i], p_self, fixed);
  return base - sign * (po - p_self) / h;
}

@compute @workgroup_size(256)
fn project(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wg.x + wg.y * ROW) * 256u + li;
  let n = cell_count();
  if (i >= n) { return; }
  let s = wind_solid[i];
  if (s.w > 0.5) {
    wind_out[i] = s;
    return;
  }
  let c = cell_of(i);
  let x = cell_center(c);
  if (is_inflow(c)) {
    wind_out[i] = vec4(gust_wind(x, step.x, step.w), 0.0);
    return;
  }
  let ci = vec3<i32>(c);
  let p_self = wind_pressure[i];
  let v = wind_field[i].xyz;
  let h = wind_grid.origin_cell.w;
  let xm = face_x(ci - vec3<i32>(1, 0, 0), -1.0, v.x, p_self, h);
  let xp = face_x(ci + vec3<i32>(1, 0, 0), 1.0, v.x, p_self, h);
  let ym = face_y(ci - vec3<i32>(0, 1, 0), -1.0, v.y, p_self, h);
  let yp = face_y(ci + vec3<i32>(0, 1, 0), 1.0, v.y, p_self, h);
  let zm = face_z(ci - vec3<i32>(0, 0, 1), -1.0, v.z, p_self, h);
  let zp = face_z(ci + vec3<i32>(0, 0, 1), 1.0, v.z, p_self, h);
  var u = 0.5 * vec3(xm + xp, ym + yp, zm + zp);
  if (draws_in(c, u)) { u = gust_wind(x, step.x, step.w); }
  wind_out[i] = vec4(u, 0.0);
}
