// Coupled variant of mesh.wgsl::emit_vertices that also blends per-particle
// dynamic wetness into `snow_state.b` and per-particle pigment stain
// `(stain_r, stain_g, stain_b, stain_amount)` into `Vertex.spare`.
// Only compiled and dispatched when snow-liquid coupling is active.
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> place: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> strain_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> strain_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> motion: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> pages: array<u32>;
@group(0) @binding(6) var<storage, read> cells: array<u32>;
@group(0) @binding(7) var<storage, read_write> bricks: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> keys: array<u32>;
@group(0) @binding(10) var<storage, read_write> field: array<f32>;
@group(0) @binding(11) var<storage, read_write> info: array<Brick>;
@group(0) @binding(12) var<storage, read_write> totals: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(17) var<storage, read> materials: array<Material>;
@group(0) @binding(19) var<storage, read> wet_stain: array<vec4<f32>>;

struct Brick {
  mask: array<u32, 16>,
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

const INSIDE_BIT: u32 = 0x20000000u;
const RADIUS: f32 = 0.3;
const AIR: f32 = 1.0;
const WG: u32 = 128u;

fn brick_capacity() -> u32 { return arrayLength(&keys) - 1u; }
fn brick_count() -> u32 { return min(atomicLoad(&totals[0]), brick_capacity()); }

fn cell_range(b: vec3<u32>, c: vec3<i32>) -> vec2<u32> {
  let n = vec3<u32>(c + 4);
  let slot = pages[page_of(b + (n >> vec3(2u)) - 1u, frame.pages.xyz)];
  if (slot == 0u) { return vec2(0u); }
  let l = n & vec3(3u);
  let bin = (slot - 1u) * 64u + l.x + 4u * l.y + 16u * l.z;
  return vec2(cells[bin], cells[bin + 1u]);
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
fn load_corners(b: vec3<u32>, li: u32) {
  for (var i = li; i < 729u; i += WG) {
    corner[i] = sample_at(b, vec3<i32>(vec3(i % 9u, (i / 9u) % 9u, i / 81u)));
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

fn unpack_rgb(ws: vec4<f32>) -> vec3<f32> {
  let rg = unpack2x16unorm(bitcast<u32>(ws.z));
  let bm = unpack2x16unorm(bitcast<u32>(ws.w));
  return vec3(rg.x, rg.y, bm.x);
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
fn emit_vertices_coupled(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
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

    // Unclipped C2 cubic B-spline particle-to-vertex transfer weighted by fill.
    // Stain, wetness, and glaze use a wider tangent-aligned kernel (1.9 cells
    // tangentially, compressed along the surface normal) so thin surface pools
    // reconstruct smooth sub-cell perimeters without being diluted by dry snow
    // deep underneath or clipped at cell boundaries.
    let r_state = 1.5;
    let inv_h_state = 2.0 / r_state;
    let r_stain = 1.9;
    let inv_h_stain = 2.0 / r_stain;
    let lo = max(vec3<i32>(floor(local - 0.5 - r_stain)), vec3(-4));
    let hi = min(vec3<i32>(floor(local - 0.5 + r_stain)), vec3(7));
    var state_cd = vec2(0.0);
    var state_weight = 0.0;
    var speed = vec3(0.0);
    var weight = 0.0;
    var wet_sum = 0.0;
    var stain_amt_sum = 0.0;
    var stain_rgb_sum = vec3(0.0);
    var glaze_sum = 0.0;
    var stain_w_sum = 0.0;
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
            if (d2 >= r_stain * r_stain) { continue; }
            if (d2 < 1.44) { near += 1.0; }
            let fill = max(fill_of(attr), 0.05);
            let ws = wet_stain[n];
            let wg_u = unpack2x16unorm(bitcast<u32>(ws.x));
            let sc_u = unpack2x16unorm(bitcast<u32>(ws.y));
            let melt_v = unpack2x16unorm(bitcast<u32>(ws.w)).y;
            if (d2 < r_state * r_state) {
              let w = cubic_bspline(sqrt(d2), inv_h_state) * fill;
              if (w > 0.0) {
                let ws = w * w;
                state_cd += ws * vec2(bitcast<f32>(place[n].w), max(strain_a[n].w, melt_v));
                state_weight += ws;
                speed += w * motion[n].xyz;
                weight += w;
              }
            }
            let dn = dot(d, normal);
            let dt2 = max(d2 - dn * dn, 0.0);
            let rs2 = dt2 + (dn * 1.45) * (dn * 1.45);
            if (rs2 < r_stain * r_stain) {
              let w_s = cubic_bspline(sqrt(rs2), inv_h_stain) * fill;
              if (w_s > 0.0) {
                let wet = max(materials[attr & 255u].limits.y, wg_u.x);
                wet_sum += w_s * wet;
                stain_amt_sum += w_s * sc_u.x;
                stain_rgb_sum += (w_s * sc_u.x) * unpack_rgb(ws);
                glaze_sum += w_s * wg_u.y;
                stain_w_sum += w_s;
              }
            }
          }
        }
      }
    }
    let inv = 1.0 / max(weight, 1e-6);
    let inv_state = 1.0 / max(state_weight, 1e-6);
    let inv_s = 1.0 / max(stain_w_sum, 1e-6);
    let at_v = vertex_of(b, vec3<i32>(c));
    if (at_v >= arrayLength(&vertices)) { atomicOr(&totals[3], 1u); continue; }
    let world = frame.origin_dx.xyz + (vec3<f32>(b) * 4.0 + local) * frame.origin_dx.w;
    var out: Vertex;
    out.position = array<f32, 3>(world.x, world.y, world.z);
    out.normal = octahedral(normal);
    out.surface = pack4x8unorm(vec4(
      clamp(state_cd.x * inv_state, 0.0, 1.0),
      clamp(state_cd.y * inv_state, 0.0, 1.0),
      clamp(wet_sum * inv_s, 0.0, 1.0),
      clamp(1.0 - near / 24.0, 0.0, 1.0),
    ));
    let vel = speed * inv;
    let glaze_v = clamp(glaze_sum * inv_s, 0.0, 1.0);
    // Pack refrozen ice glaze in the unused high f16 of velocity[1] (0 extra bytes).
    out.velocity = array<u32, 2>(pack2x16float(vel.xy), pack2x16float(vec2(vel.z, glaze_v)));
    let amt = clamp(stain_amt_sum * inv_s, 0.0, 1.0);
    let rgb = select(vec3(0.0), clamp(stain_rgb_sum / max(stain_amt_sum, 1e-8), vec3(0.0), vec3(1.0)), stain_amt_sum > 1e-8);
    out.spare = pack4x8unorm(vec4(rgb, amt));
    vertices[at_v] = out;
  }
}