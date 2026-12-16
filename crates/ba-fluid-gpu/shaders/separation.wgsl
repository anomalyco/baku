// V6: one Jacobi position pass. Snapshot all live primaries, including
// isolated ones: crossing back into a sheet restores coupling before P2G.
struct Params {
  grid_dims: vec4<u32>,
  domain_min_dx: vec4<f32>,
  domain_max_inv_dx: vec4<f32>,
  gravity_dt: vec4<f32>,
  fluid_phys: vec4<f32>,
  rheology: vec4<f32>,
  adhesion_a: vec4<f32>,
  adhesion_b: vec4<f32>,
  whitewater_cfg: vec4<f32>,
  force_field: vec4<f32>,
  bounds_flags: vec4<u32>,
};
struct Particle {
  pos_mass: vec4<f32>, vel_vol: vec4<f32>, c0_wet: vec4<f32>,
  c1_age: vec4<f32>, c2_flags: vec4<f32>,
};
struct Marker {
  pos: vec3<f32>,
  next: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> markers: array<Marker>;
@group(0) @binding(4) var<storage, read> obstacle: array<vec4<f32>>;

const V6 = 1u << 10u;
const ISOLATED = 1u << 22u;
const END = 0xffffffffu;
// Two markers per axis at rest. Express all distances in grid units.
const SPACING = 1.0985 * 0.5;

fn cell(x: vec3<f32>) -> vec3<i32> {
  return vec3<i32>(clamp(floor(x),vec3<f32>(0.0),vec3<f32>(params.grid_dims.xyz)-vec3<f32>(1.0)));
}

fn index(c: vec3<i32>) -> u32 {
  let d = params.grid_dims.xyz;
  return u32(c.x) + d.x * (u32(c.y) + d.y * u32(c.z));
}

fn first(home: vec3<i32>, k: u32) -> u32 {
  let c = home + vec3<i32>(i32(k%3u),i32((k/3u)%3u),i32(k/9u)) - vec3<i32>(1);
  if (any(c < vec3<i32>(0)) || any(c >= vec3<i32>(params.grid_dims.xyz))) { return END; }
  return atomicLoad(&heads[index(c)]);
}

@compute @workgroup_size(128)
fn clear_bins(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  let d = params.grid_dims.xyz;
  if ((params.bounds_flags.x & V6) != 0u && i < d.x*d.y*d.z) {
    atomicStore(&heads[i], END);
  }
}

@compute @workgroup_size(128)
fn bin_markers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  if ((params.bounds_flags.x & V6) == 0u || i >= params.grid_dims.w) { return; }
  if ((bitcast<u32>(particles[i].c2_flags.w) & 1u) == 0u) { return; }
  let x = (particles[i].pos_mass.xyz - params.domain_min_dx.xyz) * params.domain_max_inv_dx.w;
  let next = atomicExchange(&heads[index(cell(x))], i);
  markers[i] = Marker(x, next);
}

// No particle other than the owner reads flags until the next dispatch.
// Neighbour count saturates at three; no fixed particle cap per bin.
@compute @workgroup_size(128)
fn classify_markers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  if ((params.bounds_flags.x & V6) == 0u || i >= params.grid_dims.w) { return; }
  let flags = bitcast<u32>(particles[i].c2_flags.w);
  if ((flags & 1u) == 0u) { return; }
  let x = markers[i].pos;
  let home = cell(x);
  var n = 0u;
  for (var k = 0u; k < 27u && n < 3u; k++) {
    var j = first(home, k);
    while (j != END && n < 3u) {
      let other = markers[j];
      let r = x - other.pos;
      if (i != j && dot(r,r) <= 1.0) { n++; }
      j = other.next;
    }
  }
  particles[i].c2_flags.w = bitcast<f32>(select(flags | ISOLATED, flags & ~ISOLATED, n >= 3u));
}

// Antisymmetric unit vector even for an exactly coincident pair.
fn tie_direction(i: u32, j: u32) -> vec3<f32> {
  var h = min(i,j)*747796405u + max(i,j)*2891336453u;
  h = (h ^ (h >> 16u))*2246822519u;
  let v = vec3<f32>(vec3<u32>(h,h>>8u,h>>16u) & vec3<u32>(255u)) - vec3<f32>(127.5);
  return normalize(v) * select(-1.0,1.0,i<j);
}

@compute @workgroup_size(128)
fn relax_markers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  if ((params.bounds_flags.x & V6) == 0u || i >= params.grid_dims.w) { return; }
  if ((bitcast<u32>(particles[i].c2_flags.w) & (1u | ISOLATED)) != 1u) { return; }
  let x = markers[i].pos;
  let home = cell(x);
  // Conservative centre-distance bound: the Jacobi shift cannot cross
  // even an unresolved wall. Leave the contact band to swept drift.
  let dx = params.domain_min_dx.w;
  if ((params.bounds_flags.x & 256u) == 0u && obstacle[index(home)].w < 1.3*dx) { return; }

  // Quantize each pair before summing. The linked-list insertion order
  // is unspecified, but neither reduction depends on that order.
  var sum = vec3<i32>(0);
  var overlaps = 0u;
  for (var k = 0u; k < 27u; k++) {
    var j = first(home, k);
    while (j != END) {
      let other = markers[j];
      let r = x - other.pos;
      let r2 = dot(r,r);
      if (j != i && r2 < SPACING*SPACING && (bitcast<u32>(particles[j].c2_flags.w) & ISOLATED) == 0u) {
        let d = sqrt(r2);
        var dir = r / max(d, 1e-6);
        if (d < 1e-6) { dir = tie_direction(i,j); }
        sum += vec3<i32>(round(dir * ((SPACING - d) * 32768.0)));
        overlaps++;
      }
      j = other.next;
    }
  }
  if (overlaps == 0u) { return; }
  let shift = vec3<f32>(sum) * (dx / (65536.0 * f32(overlaps)));
  let p = particles[i].pos_mass;
  let q = clamp(p.xyz + shift, params.domain_min_dx.xyz, params.domain_max_inv_dx.xyz);
  particles[i].pos_mass = vec4<f32>(q,p.w);
}
