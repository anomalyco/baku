// Backward Euler on the staggered grid: A = M + D^T K D. One cell
// supplies three normal strains, one edge a shared symmetric shear.
// Initial x is the velocity after forces (optionally projected). Keep
// z=M^-1 r in rhs.xyz: r0 is just minus the stress gradient at x0.
// This preconditioner preserves every free rigid mode at *each* step:
// q^T M z = q^T r = 0 for translations and rotations in ker(D).

struct Sim {
  dims: vec4<u32>,
  origin: vec4<f32>,
  extent: vec4<f32>,
  gravity_dt: vec4<f32>,
  fluid: vec4<f32>,
  rheology: vec4<f32>,
  adhesion_a: vec4<f32>,
  adhesion_b: vec4<f32>,
  whitewater: vec4<f32>,
  force: vec4<f32>,
  flags: vec4<u32>,
  extra: vec4<f32>,
  witness_min: vec4<f32>,
  witness_max: vec4<f32>,
  foam_a: vec4<f32>,
  foam_b: vec4<f32>,
  densities: vec4<f32>,
  viscosities: vec4<f32>,
  exponents: vec4<f32>,
  yields: vec4<f32>,
  tensions: vec4<f32>,
  mixing: vec4<f32>,
  zero_mu: vec4<f32>,
  inf_mu: vec4<f32>,
  seconds: vec4<f32>,
}

// Separate memory locations: updating xyz must never race an adjacent
// lane reading frozen tag (including the half-packed mixed density).
struct Slot { v: vec3<f32>, tag: u32 }
struct Brick { origin: u32, low: f32, high: f32 }
struct Schedule {
  cursor: atomic<u32>,
  count: u32,
  initial: f32,
  rho: f32,
  step: f32,
  conjugacy: f32,
  tolerance2: f32,
  bricks: array<Brick>,
}
@group(0) @binding(0) var<uniform> sim: Sim;
@group(0) @binding(1) var<storage, read_write> velocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> rhs: array<Slot>;
// [0,F): p, cell stiffness. [F,2F): Ap, three UNORM8 face openings.
// [2F,3F): optional read-only phase tail, including the live election key.
@group(0) @binding(3) var<storage, read_write> work: array<Slot>;
@group(0) @binding(4) var<storage, read> sdf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> wall: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> cg: Schedule;
@group(0) @binding(7) var<storage, read_write> args: array<u32>;

fn strides(d: vec3<u32>) -> vec3<u32> {
  return vec3<u32>(1u, d.x, d.x*d.y);
}
fn index(p: vec3<u32>, d: vec3<u32>) -> u32 {
  return p.x + d.x*(p.y + d.y*p.z);
}
fn faces() -> u32 {
  let d = sim.dims.xyz + vec3<u32>(1u);
  return d.x*d.y*d.z;
}
fn opening(p: vec3<u32>, a: u32) -> f32 {
  let n = sim.dims.xyz;
  if (p[a] == 0u || p[a] == n[a]) {
    let bit = 2u*a + u32(p[a] != 0u);
    return select(1.0,0.0,(sim.flags.x & (1u << bit)) != 0u);
  }
  if ((sim.flags.x & 256u) != 0u || any(p >= n)) { return 1.0; }
  let i = index(p,n);
  let l = sdf[i-strides(n)[a]];
  let h = sdf[i];
  if (min(l.w,h.w) > 1.25*sim.origin.w) { return 1.0; }
  return projection_aperture(aperture(l,h,a,sim.extent.w),true);
}

// Cell-centered velocity for the lagged nonlinear coefficient only.
// Extend missing samples by the center velocity, never by stagnant air.
fn centered(i: u32, s: vec3<u32>) -> vec3<f32> {
  let hi = vec3<f32>(velocity[i+s.x].x, velocity[i+s.y].y, velocity[i+s.z].z);
  return 0.5*(velocity[i].xyz + hi);
}
fn derivative(i: u32, s: vec3<u32>, a: u32, lo: bool, hi: bool) -> vec3<f32> {
  var l = i;
  var h = i;
  if (lo && velocity[i-s[a]].w > 1e-5) { l -= s[a]; }
  if (hi && velocity[i+s[a]].w > 1e-5) { h += s[a]; }
  let scale = select(1.0,0.5,l != i && h != i);
  return (centered(h,s)-centered(l,s))*scale;
}
fn viscosity(p: vec3<u32>, i: u32, volume: f32) -> f32 {
  var weights = vec4<f32>(1.,0.,0.,0.);
  var mu = sim.fluid.z;
  var exponent = sim.rheology.x;
  var yield_pa = sim.rheology.y;
  if (sim.densities.x > 0.0) {
    // Only lanes yzw are partial volumes. x is a live election key!
    let tail = work[2u*faces()+i];
    let v = vec3<f32>(vec3<u32>(bitcast<vec2<u32>>(tail.v.yz),tail.tag)) / 262144.0;
    let base = max(0.0,volume-dot(v,vec3<f32>(1.0)));
    let mass = vec4<f32>(base,v)*sim.densities;
    let frac = mass / max(dot(mass,vec4<f32>(1.0)),1e-12);
    weights = frac;
    mu = dot(frac,sim.viscosities);
    exponent = dot(frac,sim.exponents);
    yield_pa = dot(frac,sim.yields);
  }
  if (exponent == 1.0 && yield_pa == 0.0 && all(sim.seconds == vec4<f32>(0.0))) { return mu; }

  let n = sim.dims.xyz;
  let s = strides(n+vec3<u32>(1u));
  let normal = vec3<f32>(velocity[i+s.x].x,velocity[i+s.y].y,velocity[i+s.z].z)-velocity[i].xyz;
  let dx = derivative(i,s,0u,p.x>0u,p.x+1u<n.x);
  let dy = derivative(i,s,1u,p.y>0u,p.y+1u<n.y);
  let dz = derivative(i,s,2u,p.z>0u,p.z+1u<n.z);
  let shear = vec3<f32>(dx.y+dy.x,dx.z+dz.x,dy.z+dz.y);
  let rate2 = (2.0*dot(normal,normal)+dot(shear,shear))*sim.extent.w*sim.extent.w;
  let rate = sqrt(rate2+0.04);
  if (any(sim.seconds > vec4<f32>(0.0))) {
    return phase_stress(sqrt(rate2), rate, weights, sim.viscosities,
                        sim.exponents, sim.yields, sim.zero_mu, sim.inf_mu, sim.seconds);
  }
  return clamp(mu*pow(rate,exponent-1.0)+yield_pa/rate,
               0.1*mu,min(64.0*mu+10.0*yield_pa,1e5));
}


// The only dense pass. Include the three low halo planes so the brick
// owning a wet cell's high face is live even across an 8-cell seam.
// No clears needed outside the list: read occupancy before any tag.
var<workgroup> wet: atomic<u32>;
fn occupied(q: vec3<u32>) -> bool {
  let n = sim.dims.xyz;
  return all(q<n) && velocity[index(q,n+vec3<u32>(1u))].w > 1e-5;
}
fn material(q: vec3<u32>) {
  let n = sim.dims.xyz;
  if (any(q>n)) { return; }
  let i = index(q,n+vec3<u32>(1u));
  var k = -1.0;
  let volume = velocity[i].w;
  if (all(q<n) && volume>1e-5) {
    if ((sim.flags.x & 256u)!=0u || sdf[index(q,n)].w>0.0) {
      k = viscosity(q,i,volume)*min(1.0,volume)*sim.gravity_dt.w*sim.extent.w*sim.extent.w;
    }
  }
  work[i].tag = bitcast<u32>(k);
  work[faces()+i].tag = pack4x8unorm(vec4<f32>(opening(q,0u),opening(q,1u),opening(q,2u),0.0));
}
@compute @workgroup_size(8,8,4)
fn freeze(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>,
          @builtin(local_invocation_index) lane: u32) {
  if (lane==0u && all(g==vec3<u32>(0u))) {
    // In the weak, single-phase regime the correction itself is tiny.
    // Stop when its weighted residual is down by 1e3, usually after
    // one PCG step. A stiff cut or nonlinear outlier can still iterate.
    let diffusion = sim.fluid.z*sim.gravity_dt.w*sim.extent.w*sim.extent.w/sim.fluid.x;
    let weak = sim.densities.x==0.0 && sim.rheology.y==0.0 && diffusion<0.0005;
    cg.tolerance2 = select(1e-12,1e-6,weak);
  }
  let base = 8u*g;
  let p = base+l;
  let q = p+vec3<u32>(0u,0u,4u);
  var live = occupied(p) || occupied(q);
  if (l.z==0u) { live = live || occupied(base + vec3<u32>(0xffffffffu,l.xy)); }
  if (l.z==1u) { live = live || occupied(base + vec3<u32>(l.x,0xffffffffu,l.y)); }
  if (l.z==2u) { live = live || occupied(base + vec3<u32>(l.xy,0xffffffffu)); }
  if (live) { atomicStore(&wet,1u); }
  workgroupBarrier();
  let present = atomicLoad(&wet)!=0u;
  if (lane==0u) {
    let shape=(sim.dims.xyz+8u)/8u;
    let slot=index(g,shape);
    cg.bricks[slot].low=select(0.0,1.0,present);
    cg.bricks[slot].high=f32(g.x | (g.y<<8u) | (g.z<<16u));
  }
  if(!present){return;}
  material(p);
  material(q);
}

// Use a stable scan rather than an atomic append: changing the order
// of the FP32 dot products changes the replay trajectory after a reset.
var<workgroup> scan: array<u32,128>;
@compute @workgroup_size(128)
fn size_bricks(@builtin(local_invocation_index) lane:u32) {
  let n=arrayLength(&cg.bricks);
  let run=(n+127u)/128u;
  let start_at=lane*run;
  let end=min(start_at+run,n);
  var live=0u;
  for(var i=start_at;i<end;i++){live+=u32(cg.bricks[i].low);}
  scan[lane]=live;
  for(var delta=1u;delta<128u;delta*=2u) {
    workgroupBarrier();
    var add=0u;
    if(lane>=delta){add=scan[lane-delta];}
    workgroupBarrier();
    scan[lane]+=add;
  }
  workgroupBarrier();
  var slot=scan[lane]-live;
  for(var i=start_at;i<end;i++){
    if(cg.bricks[i].low!=0.0){
      cg.bricks[slot].origin=u32(cg.bricks[i].high);
      slot++;
    }
  }
  if(lane!=0u){return;}
  let count=scan[127];
  cg.count = count;
  cg.rho = 0.0;
  cg.initial = 0.0;
  let rows = max(1u,(count+65534u)/65535u);
  args[0] = (count+rows-1u)/rows;
  args[1] = rows;
  args[2] = 2u;
}

fn position(slot: u32, half_id: u32, lane: vec3<u32>) -> vec3<u32> {
  if (slot>=cg.count) { return vec3<u32>(0xffffffffu); }
  let id = cg.bricks[slot].origin;
  let base = 8u*(vec3<u32>(id,id>>8u,id>>16u)&vec3<u32>(255u));
  return base+lane+vec3<u32>(0u,0u,half_id*4u);
}

// Quadratic P2G occupancy, not the pressure isosurface, defines the
// amount of material. Each incident dual half-cell brings rho V / 2.
// Cell = (mu V dt / h^2, rho V). Zero viscosity still has inertia.
fn cell(i: u32) -> vec2<f32> {
  let raw = rhs[i].tag;
  var fluid = vec2<f32>(bitcast<f32>(raw),sim.fluid.x);
  if (sim.densities.x>0.0) { fluid = unpack2x16float(raw); }
  if (fluid.x<=1e-5) { return vec2<f32>(0.0); }
  let k = bitcast<f32>(work[i].tag);
  if (k<0.0) { return vec2<f32>(0.0); }
  return vec2<f32>(k,min(1.0,fluid.x)*fluid.y);
}
fn area(i: u32) -> vec3<f32> {
  return unpack4x8unorm(work[faces()+i].tag).xyz;
}
fn masses(q: vec3<u32>, i: u32) -> vec3<f32> {
  let s = strides(sim.dims.xyz+vec3<u32>(1u));
  let h = cell(i).y;
  var l = vec3<f32>(0.0);
  if (q.x>0u) { l.x = cell(i-s.x).y; }
  if (q.y>0u) { l.y = cell(i-s.y).y; }
  if (q.z>0u) { l.z = cell(i-s.z).y; }
  return 0.5*(l+h)*area(i);
}

fn sample_face(i: u32, a: u32, initial: bool) -> f32 {
  if (initial) { return velocity[i][a]; }
  return work[i].v[a];
}
fn wall_speed(r: u32, b: u32, a: u32) -> f32 {
  let n = sim.dims.xyz;
  let d = n+vec3<u32>(1u);
  let p = vec3<u32>(r%d.x,(r/d.x)%d.y,r/(d.x*d.y));
  if (p[b]==0u || p[b]==n[b]) { return 0.0; }
  let h = index(p,n);
  let l = h-strides(n)[b];
  return wall[select(h,l,sdf[l].w<=sdf[h].w)][a];
}

// Grid normalization sets solid-center faces, but only projection
// clamps subcell seals. Evaluate the prescribed value even when the
// low-viscosity path skipped that first projection. Search directions
// on the constrained faces are zero by construction.
fn normal_sample(i: u32, a: u32, initial: bool) -> f32 {
  if (initial && area(i)[a]==0.0) { return wall_speed(i,a,a); }
  return sample_face(i,a,initial);
}

// Tangential no-slip on the covered fraction of a transverse face,
// half a cell away. Wall velocities enter r0 only, never the matvec.
fn drag(i: u32, b: u32, a: u32, k: f32, open: f32, u: f32, initial: bool) -> f32 {
  if (open==1.0 || k==0.0) { return 0.0; }
  var target_u = 0.0;
  if (initial) { target_u = wall_speed(i,b,a); }
  return k*(1.0-open)*(u-target_u);
}

fn reciprocal(c: vec2<f32>) -> f32 {
  return select(0.0,1.0/max(c.x,1e-30),c.y>0.0);
}

// Each ab edge contributes k (du_a/db + du_b/da)^2 / 2. All four
// gathers use the same pairings for the harmonic sum (opposite corners),
// the same aperture and the same strain, up to the row sign. In
// particular two diagonal slivers do support all four MAC faces.
fn shear(q: vec3<u32>, i: u32, a: u32, b: u32, plus: bool, u: f32,
         l: vec2<f32>, h: vec2<f32>, initial: bool) -> f32 {
  let n = sim.dims.xyz;
  let s = strides(n+vec3<u32>(1u));
  let r = i+select(0u,s[b],plus);
  let rl = r-select(0u,s[a],q[a]>0u);
  var left = 1.0;
  var right = 1.0;
  if (l.y>0.0) { left = area(rl)[b]; }
  if (h.y>0.0) { right = area(r)[b]; }
  let wall_term = drag(rl,b,a,l.x,left,u,initial)+drag(r,b,a,h.x,right,u,initial);
  if (q[a]==0u || q[a]==n[a] || select(q[b]==0u,q[b]+1u==n[b],plus)) {
    return wall_term;
  }
  let j = select(i-s[b],i+s[b],plus);
  let c = cell(j-s[a]);
  let d = cell(j);
  // A missing opposing face is a traction-free surface. Never sample
  // its stagnant air velocity, or stale scratch in an inactive brick.
  if (c.y+d.y==0.0 || l.y+c.y==0.0 || h.y+d.y==0.0) { return wall_term; }
  let open = min(min(area(i)[a],area(j)[a]),min(area(rl)[b],area(r)[b]));
  if (open==0.0) { return wall_term; }
  let count = f32(u32(l.y>0.0)+u32(h.y>0.0)+u32(c.y>0.0)+u32(d.y>0.0));
  let inv = (reciprocal(l)+reciprocal(d))+(reciprocal(h)+reciprocal(c));
  if (inv>=1e30) { return wall_term; }
  let k = 0.25*count*count*open/inv;
  let cross_term = sample_face(r,b,initial)-sample_face(rl,b,initial);
  let strain = (u-sample_face(j,a,initial))+select(cross_term,-cross_term,plus);
  return wall_term+k*strain;
}

fn stress(q: vec3<u32>, i: u32, a: u32, mass: f32, initial: bool) -> f32 {
  if (mass==0.0) { return 0.0; }
  let s = strides(sim.dims.xyz+vec3<u32>(1u))[a];
  let h = cell(i);
  var l = vec2<f32>(0.0);
  if (q[a]>0u) { l = cell(i-s); }
  let u = sample_face(i,a,initial);
  var sum = 0.0;
  if (h.x>0.0) { sum += 2.0*h.x*(u-normal_sample(i+s,a,initial)); }
  if (l.x>0.0) { sum += 2.0*l.x*(u-normal_sample(i-s,a,initial)); }
  for (var k=0u; k<4u; k++) {
    let b = (a+1u+(k>>1u))%3u;
    sum += shear(q,i,a,b,(k&1u)!=0u,u,l,h,initial);
  }
  return sum;
}
fn gradient(q: vec3<u32>, i: u32, m: vec3<f32>, initial: bool) -> vec3<f32> {
  return vec3<f32>(stress(q,i,0u,m.x,initial),stress(q,i,1u,m.y,initial),stress(q,i,2u,m.z,initial));
}

// One partial per half-brick; a second strided tree finishes the dot
// product entirely on the GPU. Barriers include padded lanes.
var<workgroup> scratch: array<f32,256>;
fn reduce(value: f32, lane: u32) -> f32 {
  scratch[lane] = value;
  for (var s=128u; s>0u; s>>=1u) {
    workgroupBarrier();
    if (lane<s) { scratch[lane] += scratch[lane+s]; }
  }
  workgroupBarrier();
  return scratch[0];
}
fn partial(value: f32, slot: u32, half_id: u32, lane: u32) {
  let sum = reduce(value,lane);
  if (lane==0u && slot<cg.count) {
    if (half_id==0u) { cg.bricks[slot].low = sum; }
    else { cg.bricks[slot].high = sum; }
  }
}
fn total(lane: u32) -> f32 {
  var value = 0.0;
  for (var i=lane; i<cg.count; i+=256u) {
    value += cg.bricks[i].low+cg.bricks[i].high;
  }
  return reduce(value,lane);
}

@compute @workgroup_size(8,8,4)
fn start(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>,
         @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let slot = g.x+ng.x*g.y;
  let q = position(slot,g.z,l);
  var rz = 0.0;
  if (all(q<=sim.dims.xyz)) {
    let i = index(q,sim.dims.xyz+vec3<u32>(1u));
    let m = masses(q,i);
    let r = -gradient(q,i,m,true);
    let z = r/max(m,vec3<f32>(1e-30));
    rhs[i].v = z;
    work[i].v = z;
    rz = dot(r,z);
  }
  partial(rz,slot,g.z,lane);
}

@compute @workgroup_size(256)
fn beta(@builtin(local_invocation_index) lane: u32) {
  let rz = total(lane);
  if (lane==0u) {
    if (cg.rho==0.0) { cg.initial = rz; }
    // Zero remaining indirect dispatches on convergence/breakdown.
    if (!(rz>max(1e-30,cg.initial*cg.tolerance2) && rz<1e35)) {
      args[0] = 0u;
      cg.count = 0u;
    } else {
      if (cg.rho>0.0) { cg.conjugacy = rz/cg.rho; }
      cg.rho = rz;
    }
  }
}

@compute @workgroup_size(8,8,4)
fn direction(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>,
             @builtin(local_invocation_id) l: vec3<u32>) {
  let q = position(g.x+ng.x*g.y,g.z,l);
  if (any(q>sim.dims.xyz)) { return; }
  let i = index(q,sim.dims.xyz+vec3<u32>(1u));
  work[i].v = rhs[i].v+cg.conjugacy*work[i].v;
}

@compute @workgroup_size(8,8,4)
fn apply_matrix(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>,
                @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let slot = g.x+ng.x*g.y;
  let q = position(slot,g.z,l);
  var pap = 0.0;
  if (all(q<=sim.dims.xyz)) {
    let i = index(q,sim.dims.xyz+vec3<u32>(1u));
    let m = masses(q,i);
    let p = work[i].v;
    let ap = m*p+gradient(q,i,m,false);
    work[faces()+i].v = ap;
    pap = dot(p,ap);
  }
  partial(pap,slot,g.z,lane);
}

@compute @workgroup_size(256)
fn alpha(@builtin(local_invocation_index) lane: u32) {
  let pap = total(lane);
  if (lane==0u) {
    if (!(pap>0.0 && pap<1e38)) {
      args[0] = 0u;
      cg.count = 0u;
    } else {
      cg.step = cg.rho/pap;
    }
  }
}

@compute @workgroup_size(8,8,4)
fn update(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>,
          @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let slot = g.x+ng.x*g.y;
  let q = position(slot,g.z,l);
  var rz = 0.0;
  if (all(q<=sim.dims.xyz)) {
    let i = index(q,sim.dims.xyz+vec3<u32>(1u));
    let m = masses(q,i);
    let x = velocity[i];
    velocity[i] = vec4<f32>(x.xyz+cg.step*work[i].v,x.w);
    let r = m*rhs[i].v-cg.step*work[faces()+i].v;
    let z = r/max(m,vec3<f32>(1e-30));
    rhs[i].v = z;
    rz = dot(r,z);
  }
  partial(rz,slot,g.z,lane);
}
