// V3: persistent ballistic secondary particles. The velocity kick is
// followed by the shared swept drift in collider_sdf.wgsl.

override CARBONATED: bool = false;
// Share of its slip against the air that a stripped drop gets along the
// outward normal of the surface it leaves.
override AIR_SHEAR_EJECT: f32 = 0.12;
struct GpuSimParams {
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
  extra: vec4<f32>,
  witness_min: vec4<f32>,
  witness_max: vec4<f32>,
  // Foam tuning: trapped_air_rate, crest_threshold, edge_affinity,
  // edge_shear_threshold.
  foam_a: vec4<f32>,
  // vorticity_threshold, clumping (0..1), dissolve_rate_s, bubble_radius_mm
  // (w == 0 disables the foam model and preserves legacy spray).
  foam_b: vec4<f32>,
};

fn radius_limit()->f32{
  return max(1e-5,min(0.36*params.domain_min_dx.w,params.witness_max.w));
}

@group(0) @binding(0) var<uniform> params: GpuSimParams;
@group(0) @binding(1) var<storage, read_write> whitewater: array<PackedDrop>;
@group(0) @binding(2) var<storage, read> grid_vel: array<vec4<f32>>;
struct Primary {
  pos_mass: vec4<f32>, vel_vol: vec4<f32>, c0_wet: vec4<f32>, c1_age: vec4<f32>, c2_flags: vec4<f32>,
};
@group(0) @binding(3) var<storage, read> particles: array<Primary>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

// The spent P2G buffer has at least eight words per pressure cell. Keep
// seven independently elected samples plus one travelling void seed.
// Pack positions rather than indices: step updates the particle pool in
// place, so dereferencing neighbours there would race the other lanes.
@group(0) @binding(5) var<storage, read_write> population: array<atomic<u32>>;

@compute @workgroup_size(128)
fn clear_clusters(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y*128u*ng.x;
  if (i < arrayLength(&population)/8u) {
    for (var j=0u; j<8u; j++) { atomicStore(&population[i*8u+j],0u); }
  }
}
fn cluster_index(c: vec3<u32>) -> u32 {
  // Direct Morton buckets inside each 2³ brick. The MAC scratch has
  // (n+1) sites per dimension, including padding for odd resolutions.
  let b = c>>vec3<u32>(1u);
  let d = (params.grid_dims.xyz+1u)>>vec3<u32>(1u);
  let morton=(c.x&1u)|((c.y&1u)<<1u)|((c.z&1u)<<2u);
  return 8u*(morton+8u*(b.x+d.x*(b.y+d.y*b.z)));
}
fn unpack_site(bits: u32) -> vec3<f32> {
  let p = vec3<u32>(bits,bits>>7u,bits>>14u) & vec3<u32>(127u);
  return (vec3<f32>(p)+0.5)/128.0;
}

@compute @workgroup_size(64)
fn deposit_clusters(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>){
  let index=gid.x+gid.y*64u*nwg.x;
  if (index >= u32(params.whitewater_cfg.w)) { return; }
  let w = whitewater[index];
  if (!drop_live(w) || drop_kind(w)!=1.0) { return; }
  let inv = params.domain_max_inv_dx.w;
  let g = drop_cell(w,params.grid_dims.xyz);
  let c = min(vec3<u32>(g),params.grid_dims.xyz-vec3<u32>(1u));
  let p = vec3<u32>(clamp((g-vec3<f32>(c))*128.0,vec3<f32>(0.0),vec3<f32>(127.0)));
  let h = hash32(index);
  let r = u32(clamp(round(drop_radius(w,radius_limit())*inv*160.0),1.0,63.0));
  let packed = p.x | (p.y<<7u) | (p.z<<14u) | (r<<21u) | (h & 0xf8000000u);
  let base = cluster_index(c);
  // Stable winners independent of wavefront order, even at saturation.
  atomicMax(&population[base + h%7u], packed);
  // Elected samples and their occupancy are consumed after this dispatch.
  atomicOr(&population[base+7u],1u<<(h%7u));
}

// Local pressure and longer-range capillarity. The sparse, advected
// repellants clear holes in the film; shear elongates the intervening rims.
// All lengths here are in cells, including the radii in the contact law.
fn raft(c: vec3<u32>, g: vec3<f32>, radius: f32, normal: vec3<f32>) -> vec3<f32> {
  var force = vec3<f32>(0.0);
  var weight = 0.0;
  for (var i=0u; i<27u; i++) {
    let q = c + vec3<u32>(i%3u,(i/3u)%3u,i/9u) - vec3<u32>(1u);
    if (any(q>=params.grid_dims.xyz)) { continue; }
    let base = cluster_index(q);
    let delta = vec3<f32>(q)-g;
    let gap = max(abs(delta+0.5)-0.5,vec3<f32>(0.0));
    if (dot(gap,gap)>1.0) { continue; }
    var occupied = atomicLoad(&population[base+7u]);
    while(occupied!=0u){
      let j=firstTrailingBit(occupied);
      occupied &= occupied-1u;
      let site = atomicLoad(&population[base+j]);
      let v = delta + unpack_site(site);
      let d = length(v);
      // One hash class supplies the travelling void seeds.
      if ((site>>27u)==0u && d>0.008) { force-=1.8*(1.0-smoothstep(0.0,1.0,d))*v/d; }
      // Reject self (max quantisation error sqrt(3)/256) and opposite sheets.
      if (d<=0.008 || d>=0.70 || abs(dot(v,normal))>0.32) { continue; }
      let contact = min(0.54,radius+f32((site>>21u)&63u)/160.0);
      let reach = 1.0-smoothstep(contact,0.70,d);
      let pressure = clamp((d-contact)/max(contact,0.06),-1.0,0.32);
      force += reach*pressure*v/d;
      weight += reach;
    }
  }
  let tangent = force-normal*dot(force,normal);
  return tangent/max(1.0,max(length(tangent),0.27*weight));
}

// Trilinear volume fraction and its analytic outward gradient. This tracks
// an overturning sheet rather than projecting onto the gravity plane.
fn interface_sample(g: vec3<f32>) -> vec4<f32> {
  let origin = vec3<i32>(floor(g-0.5));
  let t = fract(g-0.5);
  let n = params.grid_dims.xyz;
  var result = vec4<f32>(0.0);
  for(var i=0u;i<8u;i++) {
    let o = vec3<u32>(i&1u,(i>>1u)&1u,i>>2u);
    let q = vec3<u32>(clamp(origin+vec3<i32>(o),vec3<i32>(0),vec3<i32>(n)-1));
    let index = q.x+(n.x+1u)*(q.y+(n.y+1u)*q.z);
    let m = clamp(grid_vel[index].w,0.0,1.0);
    let w = select(1.0-t,t,o!=vec3<u32>(0u));
    let grad = (1.0-2.0*vec3<f32>(o))*w.yzx*w.zxy;
    result += m*vec4<f32>(grad,w.x*w.y*w.z);
  }
  return result;
}

// Inverse CDF of a continuous broken power law about a 1 mm crossover.
// The exponents describe entrained air, not ballistic spray.
fn bubble_spectrum(u: f32, high: f32) -> f32 {
  let lo = select(min(0.00015,0.22*high),min(0.00008,high),high<=0.000451);
  let knee = min(0.001,high);
  let fine = 2.0*(sqrt(knee/lo)-1.0);
  let coarse = (3.0/7.0)*(1.0-pow(knee/high,7.0/3.0));
  let x = u*(fine+coarse);
  if (x<=fine) {
    let t = 1.0+0.5*(fine-x);
    return knee/(t*t);
  }
  return knee*pow(max(1e-6,1.0-(x-fine)*(7.0/3.0)),-3.0/7.0);
}
// Truncated n(r) proportional to r^-2. Drawing in inverse radius
// avoids piling an entire interval of the distribution at a clamp.
fn spectrum(u:f32,lo:f32,hi:f32)->f32 {
  return 1.0/mix(1.0/min(lo,hi),1.0/hi,u);
}

fn hash32(n: u32) -> u32 {
  var h = n;
  h = (h ^ (h >> 16u)) * 2146121005u;
  h = (h ^ (h >> 15u)) * 2221713035u;
  return h ^ (h >> 16u);
}

// Whitewater depth in MAC cells. Bracket the actual occupancy crossing
// along the outward normal, then invert its secant. Near the crest the
// local derivative alone can vanish even though the interface is close.
const FOAM_ISO: f32 = 0.42;
const SHEET_ISO: f32 = 0.20;
const FOAM_BAND: f32 = 0.8;
const MIST_RADIUS: f32 = 0.00007;
const MIST_LIFETIME: f32 = 0.065;
// Dry-side hysteresis only. A broken gradient on the air side of a
// moving sheet isn't proof of detachment. Find an actual MAC sample,
// never a clamped wall ghost, within 1.5 cells in *Euclidean* distance.
// Return its outward direction so the lock can recover even in a flat
// empty stencil. A failed search is unambiguously ballistic.
fn sheet_support(g: vec3<f32>) -> vec4<f32> {
  let n = params.grid_dims.xyz;
  let lo = vec3<u32>(max(ceil(g-2.0),vec3<f32>(0.0)));
  let hi = min(vec3<u32>(floor(g+1.0)),n-1u);
  let span = hi-lo+1u;
  var supported = false;
  var away = vec3<f32>(0.0);
  for (var i=0u; i<span.x*span.y*span.z; i++) {
    let q = lo + vec3<u32>(i%span.x,(i/span.x)%span.y,i/(span.x*span.y));
    let d = g-(vec3<f32>(q)+0.5);
    let r2 = dot(d,d);
    if (r2 > 2.25) { continue; }
    let idx = q.x+(n.x+1u)*(q.y+(n.y+1u)*q.z);
    let occupancy = grid_vel[idx].w;
    if (occupancy > 0.125) {
      supported = true;
      // Filter directions across ties to avoid funnelling an entire
      // patch of returning film into a line of nearest cell centres.
      away += d * (occupancy / max(r2,0.01));
    }
  }
  if (!supported) { return vec4<f32>(0.0,0.0,0.0,1.0); }
  return vec4<f32>(away/max(length(away),1e-6), FOAM_BAND);
}

// xyz = outward gradient (or recovery direction), w = signed cell depth.
fn surface_depth(g: vec3<f32>, s: vec4<f32>, attached: bool) -> vec4<f32> {
  let slope = length(s.xyz);
  let normal = s.xyz / max(slope, 1e-6);
  let delta = FOAM_ISO - s.w;
  if (abs(delta)<1e-5) { return vec4<f32>(s.xyz,0.0); }
  if (slope > 1e-5) {
    // Clamping the stencil in a wall-tangent direction is harmless:
    // its derivative in that direction is zero. Require a real crossing.
    let other = interface_sample(g-sign(delta)*FOAM_BAND*normal).w;
    if (delta*(FOAM_ISO-other)<=0.0) {
      return vec4<f32>(s.xyz, FOAM_BAND*delta/max(abs(other-s.w),1e-6));
    }
  }
  if (s.w > FOAM_ISO) { return vec4<f32>(s.xyz,-1.0); }
  // A subcell sheet may never reach bulk occupancy. Use the lower
  // contour only where the bulk crossing was absent, not on every wave.
  if (s.w > 0.125) {
    let depth = clamp((SHEET_ISO-s.w)/max(slope,0.30),-FOAM_BAND,FOAM_BAND);
    return vec4<f32>(s.xyz,depth);
  }
  // Already-ballistic spray needs a crossing to re-enter, not hysteresis.
  if (attached) { return sheet_support(g); }
  return vec4<f32>(s.xyz,1.0);
}
fn phase_at(depth: f32) -> f32 {
  return select(select(0.0,2.0,depth<0.0),1.0,abs(depth)<=FOAM_BAND);
}
fn film_weight(depth:f32) -> f32 {
  let f=clamp(1.0-abs(depth)/FOAM_BAND,0.0,1.0);
  return f*f*f;
}

// A detached parcel carries its water, age and velocity into the spray
// phase. Only a bubble burst generates fine, rapidly evaporating mist.
fn release_film(w: PackedDrop) -> PackedDrop {
  var out=w;
  out.x &= POS_MASK;
  out.y &= 0x1fffffffu;
  return out;
}

// Kick and retire before allocating any births. A tracked record remains in
// the same slot through spray -> entrained bubble -> surface foam transitions.
@compute @workgroup_size(64)
fn step_whitewater(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>){
  let index=gid.x+gid.y*64u*nwg.x;
  let slot = index;
  if (slot >= u32(params.whitewater_cfg.w)) { return; }
  let dt = params.gravity_dt.w;
  let w = whitewater[slot];
  if (!drop_live(w)) { return; }
  let foam_enabled = params.foam_b.w > 0.0;
  let cellular = foam_enabled && (params.bounds_flags.x & 1024u) != 0u;
  let clump = clamp(params.foam_b.y, 0.0, 1.0);
  let old_kind = drop_kind(w);
  var lifetime = drop_lifetime(w,params.extra.w);
  var life = lifetime - (params.extra.x-w.birth+dt);
  var v = drop_velocity(w);
  var kind = old_kind;
  var radius = drop_radius(w,radius_limit());
  let n = params.grid_dims.xyz;
  let g = drop_cell(w,n);
  let c = vec3<u32>(clamp(floor(g), vec3<f32>(0.0), vec3<f32>(n) - vec3<f32>(1.0)));
  let fx = n.x + 1u;
  let fxy = fx * (n.y + 1u);
  let f = c.x + c.y * fx + c.z * fxy;
  var flow = vec3<f32>(0.0);
  if (foam_enabled || kind != 0.0) {
    flow = 0.5 * (grid_vel[f].xyz + vec3<f32>(grid_vel[f + 1u].x, grid_vel[f + fx].y, grid_vel[f + fxy].z));
  }
  var surface = interface_sample(g);
  var mass = surface.w;
  let vertical = -params.gravity_dt.xyz/max(length(params.gravity_dt.xyz),1e-6);
  // A poorly occupied wall cell below the waterline is still submerged.
  // Count liquid on the buoyant side, so gas rises instead of sticking
  // to an apparent interface at the bottom or sides of a glass.
  if (CARBONATED && kind!=0.0) {
    let overburden=interface_sample(g+vertical*1.6).w;
    mass=max(mass,smoothstep(0.4,0.8,overburden));
  }
  let age = lifetime - life;
  let dx = params.domain_min_dx.w;
  let bubble_max = clamp(params.foam_b.w*0.001,1e-5,max(1e-5,min(0.36*dx,params.witness_max.w)));
  let foam_life = clamp(1.0 / max(params.foam_b.z, 1e-5), 0.05, 30.0);
  var record = w;
  var phase = kind;
  var depth = 0.0;
  if (cellular) {
    let level = surface_depth(g, surface, kind != 0.0);
    depth = level.w;
    surface = vec4<f32>(level.xyz,surface.w);
    phase = phase_at(depth);
    if (phase == 0.0) {
      // Release before the velocity kick and before binning for PBF.
      record = release_film(w);
      kind = 0.0;
      mass = 0.0;
    } else if (phase == 2.0) {
      kind = 2.0;
    } else if (kind == 0.0 && depth < FOAM_BAND && (depth < 0.0 || dot(v-flow,surface.xyz)<0.0)) {
      // Impinging spray entrains a new film. Outgoing spray can escape.
      kind = 1.0;
      radius = min(radius,bubble_max);
    }
  }
  if (foam_enabled) {
    if (!cellular && kind == 0.0 && mass > 0.68 && age > 0.04) {
      // Re-entry after a short separation interval. Dissolve most impacts;
      // turbulent entrainment leaves a short-lived buoyant population.
      if (hash32(slot) % 5u == 0u) {
        kind = 2.0;
        radius = bubble_spectrum(f32(hash32(slot+11u)&65535u)/65536.0,bubble_max);
      } else {
        life = 0.0;
      }
    } else if (kind == 2.0 && select(mass < 0.53, phase == 1.0, cellular)) {
      // Bubble reaches the free surface and becomes surface foam.
      kind = 1.0;
      // Whitewater lifetime is a hard upper bound for every kind.
      if (foam_life < life) {
        life = foam_life;
        lifetime = age + life;
      }
      if (cellular && depth >= 0.0 && depth < FOAM_BAND && dot(surface.xyz,surface.xyz) > 0.0025) {
        // Re-emit a bursting bubble as fine mist. Keep its slot, birth and
        // lifetime cap: a splash cannot replenish the pool indefinitely.
        let outward = normalize(surface.xyz);
        let capillary = sqrt(max(0.0,params.fluid_phys.w) /
                             max(1e-6,params.fluid_phys.x*radius));
        let slip = dot(v-flow,outward);
        let burst = (hash32(slot ^ bitcast<u32>(w.birth)) & 15u) == 0u;
        if (slip > max(0.35,capillary) || (burst && capillary > 0.2)) {
          kind = 0.0;
          record = release_film(w);
          radius = min(MIST_RADIUS, max(params.extra.y,0.18*radius));
          lifetime = min(lifetime, age + MIST_LIFETIME);
          v += outward*min(1.5,capillary);
        }
      }
      if (kind == 1.0) { radius = min(bubble_max, radius * (1.0 + 0.12 * clump)); }
    } else if (!cellular && kind == 1.0 && mass < 0.025) {
      // A detached film has no raft to support it. Check below the
      // interface before releasing it as a ballistic droplet, including
      // slow parcels that would otherwise hang in air and scatter light.
      if (interface_sample(g-1.3*vertical).w<0.08 || dot(v,v)>0.25) {
        kind = 0.0;
        radius *= 0.68;
      }
    }
    if (!cellular && kind == 1.0 && mass > 0.99) { kind = 2.0; }
  } else if (mass > 0.68 && age > 0.04) {
    life = 0.0;
  }
  if (life <= 0.0) {
    whitewater[slot].vz_time=0u;
    return;
  }
  if (kind == 0.0) {
    // Quadratic sphere drag in the wind frame. The implicit denominator
    // prevents reversal at high speed or very small radii.
    let wind = params.force_field.xyz;
    if (cellular) {
      let wet = clamp(-depth/FOAM_BAND,0.0,1.0);
      let carrier = mix(wind,flow,wet);
      let slip = v - carrier + (1.0-wet)*dt*params.gravity_dt.xyz;
      // Above a gas Weber number of 12, track a representative stable
      // fragment in the same slot instead of allocating daughter drops.
      let load = 1.2 * (1.0-wet) * dot(slip,slip);
      if (load > 0.0 && params.fluid_phys.w > 0.0) {
        radius = min(radius,max(params.extra.y,6.0*params.fluid_phys.w/load));
      }
      // Inertial + low-Re mist drag (air viscosity in Pa s). Blend into
      // liquid resistance on re-entry without applying gravity twice.
      let r = max(radius,1e-5);
      let air = params.whitewater_cfg.z * (1.2*length(slip) + 4.5*1.81e-5/r)
              / (params.fluid_phys.x*r);
      let resistance = mix(air,32.0+5.0*length(slip),wet);
      v = carrier + slip/(1.0+dt*resistance);
    } else {
      let relative = v + dt * params.gravity_dt.xyz - wind;
      let k = 1.2 * params.whitewater_cfg.z / (params.fluid_phys.x * max(radius, 1e-5));
      v = wind + relative / (1.0 + k * dt * length(relative));
    }
  } else {
    let gravity = params.gravity_dt.xyz;
    var rise = 0.0;
    if (foam_enabled && kind == 2.0) {
      // Physical rise speed from Stokes drag at low radius and inertial
      // drag at larger radius, bounded for numerical stability.
      let gmag = max(length(gravity), 1e-6);
      let rho = max(params.fluid_phys.x, 1e-3);
      let mu = max(params.fluid_phys.z, 1e-6);
      let r = max(radius, 1e-5);
      let stokes = (2.0 / 9.0) * rho * gmag * r * r / mu;
      let buoyancy = max(0.0, 1.0 - 1.2 / rho);
      let inertial = sqrt((16.0 / 3.0) * buoyancy * gmag * r);
      let terminal = 1.0 / (1.0 / max(stokes, 1e-4) + 1.0 / max(inertial, 1e-4));
      rise = clamp(terminal, 0.005, 0.5);
      if (cellular) {
        rise = min(0.5, (stokes*inertial)/max(stokes+inertial,1e-12));
      }
    }
    let up = -gravity/max(length(gravity),1e-6);
    var drift = rise*up;
    if (kind == 1.0) {
      let slope = length(surface.xyz);
      let fallback = select(up,vec3<f32>(0.0),cellular);
      let normal = select(fallback,surface.xyz/max(slope,1e-5),slope>0.05);
      let lock = select(clamp((mass-FOAM_ISO)/max(slope,0.25),-0.5,0.5),-depth,cellular);
      drift = 95.0*dx*lock*normal;
      if (CARBONATED && dot(normal,up)>0.0) {
        // Repulsive pressure in packed rafts balances the interface
        // spring. Vary support with local carried area, not world height.
        let packed=drop_density(w);
        let support=interface_sample(g-up*(1.0+packed)).w;
        let lift=packed*smoothstep(0.12,0.8,support);
        drift+=up*dx*(62.0*lift);
      }
      if (cellular) {
        let slip = v - flow - drift;
        v = flow + drift + slip/(1.0 + dt*(105.0 + 5.0*length(slip)));
      } else {
        v = mix(v, flow + drift, 1.0 - exp(-105.0 * dt));
      }
      // Integrate the slower tangent relaxation on its own clock. Both
      // the surface constraint and the swept drift still run every CFL step.
      let interval=params.bounds_flags.y>>17u;
      if (cellular && slope > 0.05) {
        // One damped Newton projection towards the local isosurface.
        // Correct only normal slip; preserve flow, tangential motion
        // and the additional lift of a deep carbonated head. The sweep
        // integrates this velocity, never teleporting across a collider.
        let project = 0.5 * dx * lock / max(dt,1e-6);
        let lift = dot(drift,normal)-95.0*dx*lock;
        v += normal*(project + lift - dot(v-flow,normal));
      }
      if (!cellular && interval!=0u) {
        v += (1.0-exp(-105.0*dt*f32(interval)))*30.0*dx*clump*raft(c,g,radius/dx,normal);
      }
    } else {
      if (cellular) {
        // g + (4/3)(-g) is upward at g/3. Calibrate the quadratic
        // resistance against the radius-dependent terminal slip.
        let buoyancy = -gravity / 3.0;
        // Backward Euler: solve (1+k dt |u|)u = u_old + dt b.
        // The positive quadratic root in cancellation-free form leaves
        // terminal rise invariant, even when dt*b exceeds that speed.
        let impulse = v - flow + dt*buoyancy;
        let drag = max(5.0, length(buoyancy) / max(rise*rise, 1e-16));
        v = flow + impulse * (2.0 / (1.0 + sqrt(1.0 + 4.0*dt*drag*length(impulse))));
      } else {
        v = mix(v, flow + drift, 1.0 - exp(-32.0 * dt));
      }
    }
  }
  whitewater[slot]=set_motion(record,v,kind,radius,radius_limit(),lifetime,params.extra.w);
}

// Deterministic 64-slot free lists. A ballot using portable shared words
// (no subgroup-size assumptions) matches each request rank to a dead slot.
// A full block never overwrites survivors or contends on a global allocator.
var<workgroup> vacancies: array<atomic<u32>, 2>;
var<workgroup> requests: array<atomic<u32>, 2>;
fn nth_set(bits: u32, n: u32) -> u32 {
  var mask = bits;
  for (var i = 0u; i < n; i++) { mask &= mask - 1u; }
  return firstTrailingBit(mask);
}

@compute @workgroup_size(64)
fn spawn_whitewater(
                    @builtin(local_invocation_index) lane: u32,
                    @builtin(workgroup_id) group:vec3<u32>,
                    @builtin(num_workgroups) groups: vec3<u32>) {
  let cap = u32(params.whitewater_cfg.w);
  let count = params.grid_dims.w;
  let block=group.x+group.y*groups.x;
  let blocks=(cap+63u)/64u;
  if (block>=blocks || block*64u>=count){return;}
  let tick = hash32(params.bounds_flags.z * 2891336453u + (params.bounds_flags.y & 65535u) * 277803737u);
  // When fewer primaries than slots submit births, the same blocks
  // can saturate while other blocks never see a request. Rotate the
  // vacancy ballot after a rejection. Never move a live record.
  var base=block*64u;
  if((params.bounds_flags.x&512u)!=0u && count<cap){
    base=64u*((block+tick%blocks)%blocks);
  }
  let word = lane / 32u;
  let bit = 1u << (lane & 31u);
  if (base+lane < cap && !drop_live(whitewater[base+lane])) { atomicOr(&vacancies[word], bit); }
  workgroupBarrier();
  let free0 = atomicLoad(&vacancies[0]);
  let free1 = atomicLoad(&vacancies[1]);
  let available = countOneBits(free0) + countOneBits(free1);
  var used = 0u;
  for (var start = 0u; start < count; start += blocks * 64u) {
    if (lane < 2u) { atomicStore(&requests[lane], 0u); }
    workgroupBarrier();
    let i = start + block*64u+lane;
    let pid = (i + tick % count) % count;
    let wants = i < count && (bitcast<u32>(particles[pid].c2_flags.w) & 5u) == 5u;
    if (wants) { atomicOr(&requests[word], bit); }
    workgroupBarrier();
    let lo = atomicLoad(&requests[0]);
    let hi = atomicLoad(&requests[1]);
    let rank = used + select(countOneBits(lo & (bit - 1u)), countOneBits(lo) + countOneBits(hi & (bit - 1u)), word == 1u);
    if (wants && rank < available) {
      var slot = base;
      if (rank < countOneBits(free0)) { slot += nth_set(free0, rank); }
      else { slot += 32u + nth_set(free1, rank - countOneBits(free0)); }
      let p = particles[pid];
      let seed = hash32(pid ^ tick ^ 426917u);
      let rand = vec3<f32>(f32(seed & 255u), f32((seed >> 8u) & 255u), f32((seed >> 16u) & 255u)) / 255.0;
      let size = f32(hash32(seed+789u)&65535u)/65536.0;
      // At high strain bias the spectrum towards finer beads. Use the
      // same local strain Weber number as G2P, not absolute jet speed.
      let dx = params.domain_min_dx.w;
      let strain2 = dot(p.c0_wet.xyz, p.c0_wet.xyz) + dot(p.c1_age.xyz, p.c1_age.xyz)
                  + dot(p.c2_flags.xyz, p.c2_flags.xyz);
      let we = params.fluid_phys.x * dx * dx * dx * strain2 / (16.0 * max(1e-6, params.fluid_phys.w));
      // Bit pattern 3 marks a drop torn off by the air. That is primary
      // atomisation: the whole spectrum up to the largest drop a cell holds.
      let stripped = ((bitcast<u32>(p.c2_flags.w) >> 19u) & 3u) == 3u;
      let fine = mix(size,sqrt(size)*size,select(smoothstep(12.0,80.0,we),0.0,stripped));
      let speed = length(p.vel_vol.xyz);
      let max_r = select(max(1e-5,min(0.14*dx,params.witness_max.w)),radius_limit(),stripped);
      var radius = spectrum(fine, params.extra.y,max_r);
      var lifetime = params.extra.w;
      var kind = 0.0;
      if (params.foam_b.w > 0.0) {
        let flags = bitcast<u32>(p.c2_flags.w);
        let kind_bits = (flags >> 19u) & 3u;
        let edge_spawn = (flags & (1u << 21u)) != 0u;
        let bubble_r = clamp(params.foam_b.w*0.001,1e-5,max(1e-5,min(0.36*dx,params.witness_max.w)));
        kind = 0.0;
        if (kind_bits == 1u) { kind = 1.0; } else if (kind_bits == 2u) { kind = 2.0; }
        if (kind == 2.0) {
          radius = bubble_spectrum(size,bubble_r);
          lifetime = max(params.extra.w, params.gravity_dt.w);
        } else if (kind == 1.0) {
          let foam_life = clamp(1.0 / max(params.foam_b.z, 1e-5), 0.05, 30.0);
          let edge_gain = select(1.0, 1.0 + 0.25 * params.foam_b.y, edge_spawn);
          let calm_gain = select(1.0, 1.25, edge_spawn && speed < max(params.foam_a.w, 0.0));
          lifetime = min(params.extra.w, foam_life * edge_gain * calm_gain);
          radius = bubble_spectrum(size,bubble_r);
        }
      }
      var vel = p.vel_vol.xyz + (rand - vec3<f32>(0.5)) * (select(0.08,0.35,kind==0.0) * speed);
      let g=(p.pos_mass.xyz-params.domain_min_dx.xyz)*params.domain_max_inv_dx.w;
      if (stripped) {
        // It keeps the speed of the surface and leaves along the outward
        // normal; from there the drag sorts the drops by size.
        let slip = length(p.vel_vol.xyz - params.force_field.xyz);
        let grad = interface_sample(g).xyz;
        let side = rand - vec3<f32>(0.5);
        let out = normalize(select(side, grad, dot(grad, grad) > 1e-6) + 0.35 * side);
        vel = p.vel_vol.xyz + out * (AIR_SHEAR_EJECT * slip * (0.4 + 1.2 * size)) + side * (0.06 * speed);
      }
      var record:PackedDrop;
      record.birth=params.extra.x;
      var birth_cell = g;
      if ((params.bounds_flags.x & 1024u) != 0u) {
        // The MAC field is at the start of this substep. Classify the
        // source there, then follow the same RK3 chord as the parent to
        // birth. Shared drift sweeps only the remaining time. G2P already
        // kicked the inherited momentum (including gravity) for this dt.
        if (kind != 0.0) {
          kind = phase_at(surface_depth(g,interface_sample(g),true).w);
        }
        let key = hash32(seed ^ hash32(slot + 731u));
        let u = (f32(key & 65535u) + 0.5) / 65536.0;
        let dt = params.gravity_dt.w;
        record.birth += (1.0 - u) * dt;
        let elapsed = clamp(record.birth - params.extra.x,0.0,dt);
        let j = 24u + 3u*pid;
        let chord = bitcast<vec3<f32>>(vec3<u32>(atomicLoad(&counters[j]),atomicLoad(&counters[j+1u]),
                                                atomicLoad(&counters[j+2u])));
        birth_cell += chord * (elapsed * params.domain_max_inv_dx.w);
        if (kind == 0.0) {
          let jitter = vec3<f32>(vec3<u32>(key>>16u,key>>24u,hash32(key)) & vec3<u32>(255u))/127.5 - 1.0;
          let axis = vel / max(length(vel),1e-6);
          vel += (jitter - dot(jitter,axis)*axis) * (0.06 * speed);
        }
      }
      if(kind==1.0){record.x=7u<<29u; record.y=7u<<29u;}
      record=set_position(record,birth_cell,params.grid_dims.xyz);
      if(lifetime>params.gravity_dt.w){
        whitewater[slot]=set_motion(record,vel,kind,radius,radius_limit(),lifetime,params.extra.w);
      }
    }
    used += countOneBits(lo) + countOneBits(hi);
    workgroupBarrier();
  }
  if (lane == 0u && used > available) {
    atomicAdd(&counters[0], used - available);
    atomicOr(&counters[5], 2u);
  }
}

// Particle-in-cell temporal filter. Carry the previous lattice density
// along each swept trajectory, then reconstruct on the *new* lattice.
// The three accumulators hold projected area, history and carrier weight.
// No Eulerian trails remain when a sheet moves or a wall closes.
@compute @workgroup_size(128)
fn clear_history(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) ng:vec3<u32>){
  let i=gid.x+gid.y*128u*ng.x;
  let n=(params.grid_dims.xyz+1u)&vec3<u32>(0xfffffffeu);
  if(i>=n.x*n.y*n.z){return;}
  for(var j=0u;j<3u;j++){atomicStore(&population[3u*i+j],0u);}
}

fn stencil(g:vec3<f32>, k:u32)->vec2<u32>{
  let o = vec3<u32>(k&1u,(k>>1u)&1u,k>>2u);
  let c = vec3<u32>(clamp(floor(g)+vec3<f32>(o),vec3<f32>(0.0),vec3<f32>(params.grid_dims.xyz)-1.0));
  let w = select(1.0-fract(g),fract(g),o!=vec3<u32>(0u));
  return vec2<u32>(3u*(cluster_index(c)/8u),u32(round(w.x*w.y*w.z*4096.0)));
}

@compute @workgroup_size(64)
fn splat_history(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>){
  let index=gid.x+gid.y*64u*nwg.x;
  let i=index;
  if (i>=u32(params.whitewater_cfg.w)){return;}
  let w=whitewater[i];
  if (!drop_live(w)){return;}
  let frame_dt=params.gravity_dt.w*f32(1u+(params.bounds_flags.y&65535u));
  let age=params.extra.x-w.birth+params.gravity_dt.w;
  var optical = select(0.0,1.0,drop_kind(w)==1.0);
  if ((params.bounds_flags.x & 1024u) != 0u && drop_kind(w) != 0.0) {
    // The final sweep may leave the band. Never publish a frame of
    // detached foam while waiting for the next substep to classify it.
    let pos = drop_cell(w,params.grid_dims.xyz);
    let depth = surface_depth(pos,interface_sample(pos),true).w;
    let phase = phase_at(depth);
    optical = film_weight(depth);
    if (phase == 0.0) {
      whitewater[i] = release_film(w);
      return;
    }
    if (phase == 2.0) {
      whitewater[i].x = (w.x & POS_MASK) | (2u << 27u);
      whitewater[i].y = w.y & 0x1fffffffu;
      return;
    }
  }
  let fade=drop_fade(age,drop_lifetime(w,params.extra.w),frame_dt);
  var bits=u32(round(63.0*mix(drop_fraction(w),optical,0.35)));
  if (drop_kind(w)!=1.0 && bits<=1u) {bits=0u;}
  whitewater[i].x=(w.x&0x1fffffffu)|(bits<<29u);
  whitewater[i].y=(w.y&0x1fffffffu)|((bits>>3u)<<29u);
  if (bits==0u){return;}
  let film=f32(bits)/63.0;
  let g=drop_cell(w,params.grid_dims.xyz)-0.5;
  let r=drop_radius(w,radius_limit())*params.domain_max_inv_dx.w;
  for(var k=0u;k<8u;k++){
    let a=stencil(g,k);
    let weight=f32(a.y)*film*fade;
    atomicAdd(&population[a.x],u32(round(weight*min(1.0,20.0*r*r))));
    atomicAdd(&population[a.x+1u],u32(round(weight*drop_density(w))));
    atomicAdd(&population[a.x+2u],u32(round(weight)));
  }
}

@compute @workgroup_size(64)
fn gather_history(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>){
  let index=gid.x+gid.y*64u*nwg.x;
  let i=index;
  if (i>=u32(params.whitewater_cfg.w)){return;}
  let w=whitewater[i];
  if (!drop_live(w) || drop_fraction(w)==0.0){return;}
  let g=drop_cell(w,params.grid_dims.xyz)-0.5;
  var density=0.0;
  for(var k=0u;k<8u;k++){
    let a=stencil(g,k);
    let now=1.0-exp(-f32(atomicLoad(&population[a.x]))/4096.0);
    let history=f32(atomicLoad(&population[a.x+1u]))/max(1.0,f32(atomicLoad(&population[a.x+2u])));
    density+=f32(a.y)*mix(history,now,0.32)/4096.0;
  }
  whitewater[i].x=(w.x&~(127u<<20u))|(u32(round(127.0*clamp(density,0.0,1.0)))<<20u);
}
