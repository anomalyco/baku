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
  x: f32, y: f32, z: f32, next: u32,
  vol: f32, coverage: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> markers: array<Marker>;
@group(0) @binding(4) var<storage, read> obstacle: array<vec4<f32>>;

const V6 = 1u << 10u;
const ISOLATED = 1u << 22u;
const END = 0xffffffffu;
// For normalized Poly6, integral_{z>0} z W(r,h) dV = 315 h / 2560.
// Differentiating the missing-neighbour surface energy with both
// endpoints contributing yields a central force coefficient 480/pi.
// Distances and volumes below are normalized by h=dx and h^3.
const PAIR_COEFF = 152.788745;
const FORCE_SCALE = 16777216.0;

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
  let inv = params.domain_max_inv_dx.w;
  let vol = clamp(particles[i].vel_vol.w*inv*inv*inv, 1e-6, 1.0);
  markers[i] = Marker(x.x, x.y, x.z, next, vol, 0.0);
}

// No particle other than the owner reads flags until the next dispatch.
// Self contributes to the Poly6 density, but not the neighbour count.
@compute @workgroup_size(128)
fn classify_markers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  if ((params.bounds_flags.x & V6) == 0u || i >= params.grid_dims.w) { return; }
  let flags = bitcast<u32>(particles[i].c2_flags.w);
  if ((flags & 1u) == 0u) { return; }
  let x = vec3<f32>(markers[i].x,markers[i].y,markers[i].z);
  let home = cell(x);
  var n = 0u;
  var covered = 0u;
  for (var k = 0u; k < 27u; k++) {
    var j = first(home, k);
    while (j != END) {
      let r = x - vec3<f32>(markers[j].x,markers[j].y,markers[j].z);
      let r2 = dot(r,r);
      if (i != j && r2 <= 1.0) { n++; }
      let t = max(1.0-r2,0.0);
      covered = min(65536u, covered + u32(round(t*t*t*markers[j].vol*65536.0)));
      j = markers[j].next;
    }
  }
  var coverage = 1.56668147 * f32(covered) / 65536.0;
  // Shut the pair link at BOTH ends if either is in the wall band.
  if ((params.bounds_flags.x & 256u) == 0u && obstacle[index(home)].w < 1.3*params.domain_min_dx.w) {
    coverage = 1.0;
  }
  markers[i].coverage = coverage;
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
  let flags = bitcast<u32>(particles[i].c2_flags.w);
  if ((flags & 1u) == 0u) { return; }
  let x = vec3<f32>(markers[i].x,markers[i].y,markers[i].z);
  let home = cell(x);
  // Conservative centre-distance bound: the Jacobi shift cannot cross
  // even an unresolved wall. Leave the contact band to swept drift.
  let dx = params.domain_min_dx.w;
  if ((params.bounds_flags.x & 256u) == 0u && obstacle[index(home)].w < 1.3*dx) { return; }

  // Quantize each pair before summing. The linked-list insertion order
  // is unspecified, but neither reduction depends on that order.
  var sum = vec3<i32>(0);
  var overlaps = 0u;
  var impulse = vec3<i32>();
  let vi = markers[i].vol;
  let qi = markers[i].coverage;
  for (var k = 0u; k < 27u; k++) {
    var j = first(home, k);
    while (j != END) {
      let r = x - vec3<f32>(markers[j].x,markers[j].y,markers[j].z);
      let r2 = dot(r,r);
      if (j != i && r2 < 1.0) {
        let vj = markers[j].vol;
        // GFM supplies the resolved Laplace pressure. Where the support
        // thins below a half-space the grid loses the two opposing sides
        // of the sheet. Supply missing cohesion in particle space. Weight
        // symmetrically before dividing by mass, even for unequal parcels.
        let unresolved = 1.0 - smoothstep(0.25, 0.65, max(qi, markers[j].coverage));
        let t = 1.0 - r2;
        let force = -vi * vj * unresolved * t*t * r;
        impulse += vec3<i32>(round(force * FORCE_SCALE));

        // 1.0985 times the particle radius, not half a pressure cell.
        // The equivalent sample spacing of a parcel is cbrt(V).
        let spacing = 0.54925 * pow(0.5 * (vi + vj), 1.0 / 3.0);
        if (r2 < spacing*spacing && ((bitcast<u32>(particles[j].c2_flags.w) | flags) & ISOLATED) == 0u) {
          let d = sqrt(r2);
          var dir = r / max(d, 1e-6);
          if (d < 1e-6) { dir = tie_direction(i,j); }
          sum += vec3<i32>(round(dir * ((spacing - d) * 32768.0)));
          overlaps++;
        }
      }
      j = markers[j].next;
    }
  }
  let sigma = params.fluid_phys.w;
  let dv = vec3<f32>(impulse) * (PAIR_COEFF*sigma*params.gravity_dt.w*dx /
           (max(1e-18,particles[i].pos_mass.w)*FORCE_SCALE));
  let v = particles[i].vel_vol;
  particles[i].vel_vol = vec4<f32>(v.xyz + dv, v.w);
  if (overlaps == 0u) { return; }
  let shift = vec3<f32>(sum) * (dx / (65536.0 * f32(overlaps)));
  let p = particles[i].pos_mass;
  let q = clamp(p.xyz + shift, params.domain_min_dx.xyz, params.domain_max_inv_dx.xyz);
  particles[i].pos_mass = vec4<f32>(q,p.w);
}
