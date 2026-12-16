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
  vol: f32, mass: f32,
  vx: f32, vy: f32, vz: f32,
  support: atomic<u32>,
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

fn first(c:vec3<i32>) -> u32 {
  let d=params.grid_dims.xyz*2u;
  return atomicLoad(&heads[u32(c.x)+d.x*(u32(c.y)+d.y*u32(c.z))]);
}
@compute @workgroup_size(128)
fn clear_bins(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  let d = params.grid_dims.xyz;
  if ((params.bounds_flags.x & V6) != 0u && i < 8u*d.x*d.y*d.z) {
    atomicStore(&heads[i], END);
  }
}

@compute @workgroup_size(128)
fn bin_markers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  if ((params.bounds_flags.x & V6) == 0u || i >= params.grid_dims.w) { return; }
  if ((bitcast<u32>(particles[i].c2_flags.w) & 1u) == 0u) { return; }
  let x = (particles[i].pos_mass.xyz - params.domain_min_dx.xyz) * params.domain_max_inv_dx.w;
  let home = index(cell(x));
  let sub = vec3<u32>(clamp(floor(2.0*x),vec3<f32>(0.0),vec3<f32>(2u*params.grid_dims.xyz)-1.0));
  let key=sub.x+2u*params.grid_dims.x*(sub.y+2u*params.grid_dims.y*sub.z);
  let next=atomicExchange(&heads[key],i);
  let inv = params.domain_max_inv_dx.w;
  let vol = clamp(particles[i].vel_vol.w*inv*inv*inv, 1e-6, 1.0);
  // A negative mass denotes a wall-band marker. Count it for support
  // but suppress the link at BOTH ends, including the position solve.
  let mass = max(particles[i].pos_mass.w, 1e-18);
  let wall = (params.bounds_flags.x & 256u) == 0u &&
             obstacle[home].w < 1.45*params.domain_min_dx.w;
  markers[i].x = x.x;
  markers[i].y = x.y;
  markers[i].z = x.z;
  markers[i].next = next;
  markers[i].vol = vol;
  markers[i].mass = select(mass, -mass, wall);
  markers[i].vx = particles[i].vel_vol.x;
  markers[i].vy = particles[i].vel_vol.y;
  markers[i].vz = particles[i].vel_vol.z;
  atomicStore(&markers[i].support, END);
}

fn position(i: u32) -> vec3<f32> {
  return vec3<f32>(markers[i].x, markers[i].y, markers[i].z);
}

fn velocity(i: u32) -> vec3<f32> {
  return vec3<f32>(markers[i].vx, markers[i].vy, markers[i].vz);
}

// Antisymmetric unit vector even for an exactly coincident pair.
fn tie_direction(i: u32, j: u32) -> vec3<f32> {
  var h = min(i,j)*747796405u + max(i,j)*2891336453u;
  h = (h ^ (h >> 16u))*2246822519u;
  let v = vec3<f32>(vec3<u32>(h,h>>8u,h>>16u) & vec3<u32>(255u)) - vec3<f32>(127.5);
  return normalize(v) * select(-1.0,1.0,i<j);
}

// 1.0985 times the particle radius. Compare cubed distances in the
// hot loop; only actual overlaps need a cube root.
fn spacing3(vi: f32, vj: f32) -> f32 {
  return (0.54925 * 0.54925 * 0.54925 * 0.5) * (vi + vj);
}

// Pack degree, overlap degree and Poly6 support into one atomic word.
// Any invocation can fill a missing entry from the immutable snapshot;
// redundant fills are bit-identical. No spinning or cross-group barrier.
// Dense resolved particles without overlaps need just this one walk.
fn support(i: u32) -> u32 {
  let cached = atomicLoad(&markers[i].support);
  if (cached != END) { return cached; }
  let x = position(i);
  let vi = markers[i].vol;
  var n = 0u;
  var overlaps = 0u;
  var covered = u32(round(vi * 65536.0));
  // A half-cell hash bounds the number of links even for overfilled cells.
  let scaled=2.0*x;
  let hi=vec3<i32>(params.grid_dims.xyz*2u)-1;
  let max_d=2.00001*pow(spacing3(vi,1.0),1.0/3.0);
  let resolved=covered>=15900u || params.fluid_phys.w<=0.0;
  let radius=select(2.00001,max_d,resolved);
  let lo=max(vec3<i32>(floor(scaled-radius)),vec3<i32>(0));
  let end=min(vec3<i32>(floor(scaled+radius)),hi);
  for(var z=lo.z;z<=end.z;z++){
    for(var y=lo.y;y<=end.y;y++){
      for(var b=lo.x;b<=end.x;b++){
        let c=vec3<i32>(b,y,z);
        let dist=max(abs(vec3<f32>(c)+0.5-scaled)-0.5,vec3<f32>(0));
        let reach=select(2.0,max_d,(covered>=15900u || params.fluid_phys.w<=0.0)&&n>0u);
        if(dot(dist,dist)>reach*reach){continue;}
        var j=first(c);
        while (j != END) {
          let r = x - position(j);
          let r2 = dot(r,r);
          if (i != j && r2 <= 1.0) {
            n++;
            let vj = markers[j].vol;
            let s3 = spacing3(vi, vj);
            if (r2*r2*r2 < s3*s3) { overlaps++; }
            let t = 1.0 - r2;
            covered = min(65536u, covered + u32(round(t*t*t*vj*65536.0)));
          }
          j = markers[j].next;
        }
      }
    }
  }
  // If saturated by self mass, the only reason to search the outer
  // shell is isolation. Stop at the first neighbour inside one cell.
  if(resolved && n==0u){
    let a=max(vec3<i32>(floor(scaled-2.00001)),vec3<i32>(0));
    let b=min(vec3<i32>(floor(scaled+2.00001)),hi);
    // An appended marker can lie wholly outside the grid until drift.
    if (all(a <= b)) {
      let span=vec3<u32>(b-a+1);
      for(var k=0u;k<span.x*span.y*span.z && n==0u;k++){
        let c=a+vec3<i32>(vec3<u32>(k%span.x,(k/span.x)%span.y,k/(span.x*span.y)));
        var j=first(c);
        while(j!=END){
          let r=x-position(j);
          if(j!=i && dot(r,r)<=1.0){n=1u;break;}
          j=markers[j].next;
        }
      }
    }
  }
  let q = min(4094u, u32(round(1.56668147 * f32(covered) / 8.0)));
  let packed = min(n,1023u) | (min(overlaps,1023u) << 10u) | (q << 20u);
  atomicStore(&markers[i].support, packed);
  return packed;
}

fn degree(bits: u32) -> f32 {
  // Even an overfull bin must not amplify its Jacobi step.
  let n = bits & 1023u;
  return f32(select(n, params.grid_dims.w, n == 1023u));
}

fn coverage(bits: u32) -> f32 {
  return f32(bits >> 20u) / 8192.0;
}

@compute @workgroup_size(128)
fn relax_markers(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * ng.x * 128u;
  if ((params.bounds_flags.x & V6) == 0u || i >= params.grid_dims.w) { return; }
  let flags = bitcast<u32>(particles[i].c2_flags.w);
  if ((flags & 1u) == 0u) { return; }
  let si = support(i);
  let ni = degree(si);
  particles[i].c2_flags.w = bitcast<f32>(select(flags & ~ISOLATED, flags | ISOLATED, ni == 0.0));
  let mi = markers[i].mass;
  let oi = degree(si >> 10u);
  let qi = coverage(si);
  let sigma = params.fluid_phys.w;
  let cohesive = sigma > 0.0 && qi < 0.38;
  if (ni == 0.0 || mi < 0.0 || (!cohesive && oi == 0.0)) { return; }

  let x = position(i);
  let vi = markers[i].vol;
  let dx = params.domain_min_dx.w;
  let dt = params.gravity_dt.w;
  let cell_mass = params.fluid_phys.x * dx*dx*dx;
  let stiffness = PAIR_COEFF * sigma;
  var shift = vec3<i32>();
  var impulse = vec3<i32>();
  let scaled=2.0*x;
  let hi=vec3<i32>(params.grid_dims.xyz*2u)-1;
  let reach=select(2.00001*pow(spacing3(vi,1.0),1.0/3.0),2.00001,cohesive);
  let lo=max(vec3<i32>(floor(scaled-reach)),vec3<i32>(0));
  let end=min(vec3<i32>(floor(scaled+reach)),hi);
  for(var z=lo.z;z<=end.z;z++){
    for(var y=lo.y;y<=end.y;y++){
      for(var b=lo.x;b<=end.x;b++){
        let c=vec3<i32>(b,y,z);
        let dist=max(abs(vec3<f32>(c)+0.5-scaled)-0.5,vec3<f32>(0));
        if(dot(dist,dist)>reach*reach){continue;}
        var j=first(c);
        while (j != END) {
          let r = x - position(j);
          let r2 = dot(r,r);
          let mj = markers[j].mass;
          if (i != j && r2 < 1.0 && mj > 0.0) {
            let vj = markers[j].vol;
            let s3 = spacing3(vi, vj);
            let overlap = r2*r2*r2 < s3*s3;
            if (overlap || cohesive) {
              let sj = support(j);
              let reduced_mass = mi * mj / (mi + mj);
              if (overlap) {
                let d = sqrt(r2);
                var dir = r / max(d, 1e-6);
                if (d < 1e-6) { dir = tie_direction(i,j); }
                // One common edge weight, never a per-owner average. Quantize
                // the mass-weighted shift before dividing by the owner's mass.
                let count = max(oi, degree(sj >> 10u));
                let gap = pow(s3, 1.0/3.0) - d;
                let amount = (reduced_mass / cell_mass) * gap / count;
                shift += vec3<i32>(round(dir * (amount * FORCE_SCALE)));
              }
              if (cohesive && coverage(sj) < 0.38) {
                let unresolved = 1.0 - smoothstep(0.15, 0.38, max(qi, coverage(sj)));
                let t = 1.0 - r2;
                let weight = (vi * vj) * unresolved * t*t;
                // Backward Euler for the frozen central spring. Average D
                // independent solves of stiffness D*k, D=max(deg_i,deg_j).
                // Thus dt²*k_eff/mu <= 1/D and the sum at either end <= 1.
                // Only radial relative velocity enters the implicit stretch.
                let degree_max = max(ni, degree(sj));
                let omega_dt2 = stiffness * weight * dt*dt / reduced_mass;
                let radial = dot(velocity(i) - velocity(j), r) / max(r2,1e-12);
                let stretch = 1.0 + radial * dt / dx;
                let force = -weight * stretch / (1.0 + degree_max * omega_dt2);
                impulse += vec3<i32>(round(r * (force * FORCE_SCALE)));
              }
            }
          }
          j = markers[j].next;
        }
      }
    }
  }
  let dv = vec3<f32>(impulse) * (stiffness * dt * dx / (mi * FORCE_SCALE));
  particles[i].vel_vol = vec4<f32>(velocity(i) + dv, particles[i].vel_vol.w);
  let delta = vec3<f32>(shift) * (cell_mass * dx / (mi * FORCE_SCALE));
  let p = particles[i].pos_mass;
  particles[i].pos_mass = vec4<f32>(p.xyz + delta,p.w);
}
