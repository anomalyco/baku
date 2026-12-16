// V6 staggered stress. Minimize the mass-weighted change from the
// projected velocity plus dt times the symmetric strain energy. Each
// center or edge contributes one shared, positive rank-one stencil.
// aperture.wgsl supplies the same sealed-link test as pressure.
override READ_SCRATCH: bool = false;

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
}
@group(0) @binding(0) var<uniform> sim: Sim;
@group(0) @binding(1) var<storage, read_write> velocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> rhs: array<vec4<f32>>;
// [0,F): k=mu*V*dt/h^2, rho*V, reciprocal k, sealed face bits.
// [F,2F): alternate velocity; [2F,3F) optional read-only phase tail.
@group(0) @binding(3) var<storage, read_write> work: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sdf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> wall: array<vec4<f32>>;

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
fn sealed(p: vec3<u32>, a: u32) -> bool {
  let n = sim.dims.xyz;
  if (p[a] == 0u || p[a] == n[a]) {
    let bit = 2u*a + u32(p[a] != 0u);
    return (sim.flags.x & (1u << bit)) != 0u;
  }
  if ((sim.flags.x & 256u) != 0u || any(p >= n)) { return false; }
  let i = index(p,n);
  let l = sdf[i-strides(n)[a]];
  let h = sdf[i];
  if (min(l.w,h.w) > 1.25*sim.origin.w) { return false; }
  return aperture(l,h,a,sim.extent.w) == 0.0;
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
  if (lo && velocity[i-s[a]].w > 0.125) { l -= s[a]; }
  if (hi && velocity[i+s[a]].w > 0.125) { h += s[a]; }
  let scale = select(1.0,0.5,l != i && h != i);
  return (centered(h,s)-centered(l,s))*scale;
}
fn viscosity(p: vec3<u32>, i: u32, volume: f32) -> f32 {
  var mu = sim.fluid.z;
  var exponent = sim.rheology.x;
  var yield_pa = sim.rheology.y;
  if (sim.densities.x > 0.0) {
    // Only lanes yzw are partial volumes. x is a live election key!
    let v = vec3<f32>(work[2u*faces()+i].yzw) / 262144.0;
    let base = max(0.0,volume-dot(v,vec3<f32>(1.0)));
    let mass = vec4<f32>(base,v)*sim.densities;
    let frac = mass / max(dot(mass,vec4<f32>(1.0)),1e-12);
    mu = dot(frac,sim.viscosities);
    exponent = dot(frac,sim.exponents);
    yield_pa = dot(frac,sim.yields);
  }
  if (exponent == 1.0 && yield_pa == 0.0) { return mu; }

  let n = sim.dims.xyz;
  let s = strides(n+vec3<u32>(1u));
  let normal = vec3<f32>(velocity[i+s.x].x,velocity[i+s.y].y,velocity[i+s.z].z)-velocity[i].xyz;
  let dx = derivative(i,s,0u,p.x>0u,p.x+1u<n.x);
  let dy = derivative(i,s,1u,p.y>0u,p.y+1u<n.y);
  let dz = derivative(i,s,2u,p.z>0u,p.z+1u<n.z);
  let shear = vec3<f32>(dx.y+dy.x,dx.z+dz.x,dy.z+dz.y);
  let rate2 = (2.0*dot(normal,normal)+dot(shear,shear))*sim.extent.w*sim.extent.w;
  let rate = sqrt(rate2+0.04);
  return clamp(mu*pow(rate,exponent-1.0)+yield_pa/rate,
               0.1*mu,min(64.0*mu+10.0*yield_pa,1e5));
}

@compute @workgroup_size(64)
fn freeze(@builtin(global_invocation_id) p: vec3<u32>) {
  let n = sim.dims.xyz;
  if (any(p > n)) { return; }
  let i = index(p,n+vec3<u32>(1u));
  let v = velocity[i];
  // Read only this invocation's RHS lane. Neighboring nonlinear samples
  // use velocity (read-only throughout this dispatch).
  let raw = rhs[i].w;
  rhs[i] = vec4<f32>(v.xyz,raw);
  work[faces()+i] = bitcast<vec4<u32>>(v);
  let mask = u32(sealed(p,0u)) | (u32(sealed(p,1u))<<1u) | (u32(sealed(p,2u))<<2u);
  var material = vec3<f32>(0.0);
  let mixed = sim.densities.x > 0.0;
  var cell = vec2<f32>(raw,sim.fluid.x);
  if (mixed) { cell = unpack2x16float(bitcast<u32>(raw)); }
  if (all(p < n) && cell.x > select(0.125,0.15,mixed)) {
    if ((sim.flags.x & 256u) != 0u || sdf[index(p,n)].w > 0.0) {
      let vol = min(1.0,cell.x);
      let k = viscosity(p,i,cell.x)*vol*sim.gravity_dt.w*sim.extent.w*sim.extent.w;
      material = vec3<f32>(k,vol*cell.y,1.0/max(k,1e-30));
    }
  }
  work[i] = vec4<u32>(bitcast<vec3<u32>>(material),mask);
}

fn iterate(i: u32) -> vec4<f32> {
  if (READ_SCRATCH) { return bitcast<vec4<f32>>(work[faces()+i]); }
  return velocity[i];
}
fn coeff(i: u32) -> vec3<f32> {
  return bitcast<vec3<f32>>(work[i].xyz);
}
fn locked(i: u32, a: u32) -> bool {
  return (work[i].w & (1u<<a)) != 0u;
}

// Tangential no-slip on the half-cell from the fluid sample to a
// sealed b-link. Prescribed normal velocities come from projection.
fn wall_speed(r: u32, b: u32, a: u32) -> f32 {
  let n = sim.dims.xyz;
  let d = n+vec3<u32>(1u);
  let p = vec3<u32>(r%d.x,(r/d.x)%d.y,r/(d.x*d.y));
  if (p[b] == 0u || p[b] == n[b]) { return 0.0; }
  let h = index(p,n);
  let l = h-strides(n)[b];
  return wall[select(h,l,sdf[l].w <= sdf[h].w)][a];
}

// At an ab edge the shear row is (u_hi - u_lo) + (v_hi - v_lo).
// Each of the four faces gathers this same row with its own sign.
// Return (negative gradient, shear diagonal, wall diagonal).
fn edge(p: vec3<u32>, i: u32, a: u32, b: u32, plus: bool, u: f32,
        l: vec3<f32>, h: vec3<f32>) -> vec3<f32> {
  let n = sim.dims.xyz;
  let s = strides(n+vec3<u32>(1u));
  let r = i + select(0u,s[b],plus);
  let rl = r-select(0u,s[a],p[a]>0u);
  let left = p[a]>0u && locked(rl,b);
  let right = p[a]<n[a] && locked(r,b);
  if (left || right) {
    var pull = 0.0;
    var diag = 0.0;
    if (left && l.x>0.0) {
      pull += l.x*(wall_speed(rl,b,a)-u);
      diag += l.x;
    }
    if (right && h.x>0.0) {
      pull += h.x*(wall_speed(r,b,a)-u);
      diag += h.x;
    }
    return vec3<f32>(pull,0.0,diag);
  }
  // No traction across an open boundary or an unsupported air edge.
  if (p[a]==0u || p[a]==n[a] || select(p[b]==0u,p[b]+1u==n[b],plus)) {
    return vec3<f32>(0.0);
  }
  let j = select(i-s[b],i+s[b],plus);
  if (locked(j,a)) { return vec3<f32>(0.0); }
  let c = coeff(j-s[a]);
  let d = coeff(j);
  // At least three wet quadrants ensure all four faces have fluid
  // mass. Harmonic conductance times the occupied edge fraction.
  // Count quadrants as integers. SDK DXC can promote dot(select(...),1)
  // to an invalid double-precision DXIL dot4 even for an f32 result.
  let wet = f32(u32(l.y>0.0) + u32(h.y>0.0) + u32(c.y>0.0) + u32(d.y>0.0));
  if (wet < 3.0 || max(max(l.z,h.z),max(c.z,d.z)) >= 1e30) { return vec3<f32>(0.0); }
  let k = 0.25*wet*wet / ((l.z+d.z)+(h.z+c.z));
  let cross_term = iterate(r)[b]-iterate(rl)[b];
  let strain = (iterate(j)[a]-u)+select(-cross_term,cross_term,plus);
  return vec3<f32>(k*strain,k,0.0);
}

fn solve(p: vec3<u32>, i: u32, a: u32, u: f32) -> f32 {
  let n = sim.dims.xyz;
  let s = strides(n+vec3<u32>(1u))[a];
  let h = coeff(i);
  var l = vec3<f32>(0.0);
  if (p[a]>0u) { l = coeff(i-s); }
  let mass = 0.5*(l.y+h.y);
  if (mass == 0.0 || locked(i,a)) { return u; }

  var residual = mass*(rhs[i][a]-u);
  if (h.x>0.0) { residual += 2.0*h.x*(iterate(i+s)[a]-u); }
  if (l.x>0.0) { residual += 2.0*l.x*(iterate(i-s)[a]-u); }
  let normal = 2.0*(l.x+h.x);
  var shear = vec3<f32>(0.0);
  for (var k=0u; k<4u; k++) {
    let b = (a+1u+(k>>1u))%3u;
    shear += edge(p,i,a,b,(k&1u)!=0u,u,l,h);
  }

  // Relaxed Jacobi. A two-entry normal row is bounded by twice its
  // diagonal, a four-entry shear row by four times (Cauchy-Schwarz).
  // This scaled diagonal therefore bounds the spectral radius below
  // two even for stiff, discontinuous mu. Weak diffusion gets nearly
  // the full backward-Euler correction on the first iteration.
  let denom = mass + 1.125*normal + 2.25*shear.y + shear.z;
  return u + (residual+shear.x)/denom;
}

@compute @workgroup_size(64)
fn jacobi(@builtin(global_invocation_id) p: vec3<u32>) {
  let n = sim.dims.xyz;
  if (any(p > n)) { return; }
  let i = index(p,n+vec3<u32>(1u));
  let v = iterate(i);
  let next = vec4<f32>(solve(p,i,0u,v.x),solve(p,i,1u,v.y),solve(p,i,2u,v.z),v.w);
  if (READ_SCRATCH) { velocity[i] = next; }
  else { work[faces()+i] = bitcast<vec4<u32>>(next); }
}
