override PHASES: bool = true;
// Narrow-band APIC/FLIP: shared pressure grid, disjoint volume ownership.
// One liquid cell = 196608 quanta (exact for 1/2/3/4/6/8/12/16 PPC).
// No float atomics, subgroup assumptions or 64-bit arithmetic.
struct Params {
  dims: vec4<u32>,    // MAC dimensions, current marker count
  origin: vec4<f32>,  // metres, dx
  step: vec4<f32>,    // dt/dx, kg/cell, surface PPC, maximum speed
};
struct Particle {
  pos_mass: vec4<f32>, vel_vol: vec4<f32>, c0_wet: vec4<f32>,
  c1_age: vec4<f32>, c2_flags: vec4<f32>,
};
struct Cell {
  volume: atomic<u32>, incoming: atomic<u32>,
  depth_a: u32, depth_b: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> mac: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> fixed_grid: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read> solids: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(6) var<storage, read_write> prefix: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> slots: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> stats: array<atomic<u32>>;
const UNIT = 196608.0;
const P2G = 262144.0;

fn at(g: vec3<u32>, groups: vec3<u32>) -> u32 {
  return g.x + g.y * groups.x * 128u;
}
fn coords(i: u32) -> vec3<u32> {
  let d = params.dims.xyz;
  return vec3<u32>(i % d.x, (i / d.x) % d.y, i / (d.x*d.y));
}
fn cell(p: vec3<u32>) -> u32 {
  return p.x + params.dims.x * (p.y + params.dims.y * p.z);
}
fn home(p: vec3<f32>) -> u32 {
  return cell(min(vec3<u32>((p-params.origin.xyz)/params.origin.w), params.dims.xyz-vec3<u32>(1u)));
}
fn outside_domain(p: vec3<f32>) -> bool {
  let lo = params.origin.xyz;
  let hi = lo + vec3<f32>(params.dims.xyz) * params.origin.w;
  return any(p < lo) || any(p > hi);
}
fn face(p: vec3<u32>) -> u32 {
  return p.x + (params.dims.x+1u) * (p.y + (params.dims.y+1u)*p.z);
}
fn axis(a: u32) -> vec3<u32> {
  return vec3<u32>(vec3<u32>(0u,1u,2u)==vec3<u32>(a));
}
fn centred(p: vec3<u32>) -> vec3<f32> {
  let i=face(p);
  let nx=params.dims.x+1u;
  return 0.5*(mac[i].xyz+vec3<f32>(mac[i+1u].x,mac[i+nx].y,mac[i+nx*(params.dims.y+1u)].z));
}

// Trilinear backtrace on one staggered component. The old *projected*
// field is still intact until the normalization dispatch.
fn sample_face(p: vec3<f32>, a: u32) -> f32 {
  let q = clamp(p,vec3<f32>(0.0),vec3<f32>(params.dims.xyz+axis(a)-vec3<u32>(1u)));
  let base = min(vec3<u32>(q),params.dims.xyz-vec3<u32>(1u));
  let t = q-vec3<f32>(base);
  let i=face(base);
  let sy=params.dims.x+1u;
  let sz=sy*(params.dims.y+1u);
  let l=mix(vec2<f32>(mac[i][a],mac[i+sy][a]),vec2<f32>(mac[i+1u][a],mac[i+sy+1u][a]),t.x);
  let r=mix(vec2<f32>(mac[i+sz][a],mac[i+sz+sy][a]),vec2<f32>(mac[i+sz+1u][a],mac[i+sz+sy+1u][a]),t.x);
  return mix(mix(l.x,l.y,t.y),mix(r.x,r.y,t.y),t.z);
}

// A grid-owned cell contributes its volume to the pressure RHS and half
// its weight to each adjacent face. At a handoff, both sources enter the
// same mass-weighted sum before the usual forces and pressure projection.
@compute @workgroup_size(128)
fn couple_grid(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i=at(gid,ng);
  if (i>=arrayLength(&cells)) { return; }
  let units=atomicLoad(&cells[i].volume);
  if (units==0u) { return; }
  let c=coords(i);
  let v=centred(c);
  let q=i32(round(f32(units)*P2G/UNIT));
  let k=8u*face(c);
  atomicAdd(&fixed_grid[k+6u],q);
  if (PHASES) { atomicAdd(&fixed_grid[k+7u],q); }
  for (var a=0u;a<3u;a++) {
    for (var side=0u;side<2u;side++) {
      let f=c+side*axis(a);
      var adv=v;
      adv[a]=mac[face(f)][a];
      let vel=sample_face(vec3<f32>(f)-adv*params.step.x,a);
      let weight=(q+i32(side))/2;
      let b=8u*face(f)+2u*a;
      atomicAdd(&fixed_grid[b],i32(round(f32(weight)*vel)));
      atomicAdd(&fixed_grid[b+1u],weight);
    }
  }
}

// Conservative donor fluxes, one scatter per cell. The limiter prevents
// simultaneous outflow through several faces overdrawing the donor.
// Rounding remainders stay with the donor, including at the FLIP interface.
@compute @workgroup_size(128)
fn transport_grid(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i=at(gid,ng);
  if (i>=arrayLength(&cells)) { return; }
  let units=atomicLoad(&cells[i].volume);
  if (units==0u) { return; }
  let c=coords(i);
  // Retreat ahead of a moving rigid face even when capacity pressure
  // delayed reseeding. Each wall CFL step is <= 0.25 cell. Transfer to
  // the most open adjacent cell on the *same* side, in integer units.
  if(solids[i].w<1.25*params.origin.w) {
    var escape=i;
    for(var a=0u;a<3u;a++) {
      let dir=axis(a);
      let b=select(c-dir,c+dir,solids[i][a]>=0.);
      if(all(b<params.dims.xyz) && solids[cell(b)].w>solids[escape].w){escape=cell(b);}
    }
    if(escape!=i){atomicAdd(&cells[escape].incoming,units);return;}
  }
  var flux:array<f32,6>;
  var sum=0.0;
  for (var j=0u;j<6u;j++) {
    let a=j/2u;
    let pos=(j&1u)!=0u;
    let b=select(c-axis(a),c+axis(a),pos);
    if (any(b>=params.dims.xyz)) { continue; }
    if (solids[cell(b)].w<1.6*params.origin.w) {continue;}
    let u=mac[face(select(c,b,pos))][a]*select(-1.0,1.0,pos);
    flux[j]=max(u,0.0)*params.step.x;
    sum+=flux[j];
  }
  let weight=f32(units)/max(sum,1.0);
  var rest=units;
  for (var j=0u;j<6u;j++) {
    let q=min(rest,u32(round(weight*flux[j])));
    if (q>0u) {
      let a=axis(j/2u);
      atomicAdd(&cells[cell(select(c-a,c+a,(j&1u)!=0u))].incoming,q);
      rest-=q;
    }
  }
  atomicAdd(&cells[i].incoming,rest);
}

// Only the last substep seeds the erosion stencil.
@compute @workgroup_size(128)
fn commit_transport(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i=at(gid,ng);
  if (i>=arrayLength(&cells)) {return;}
  atomicStore(&cells[i].volume,atomicExchange(&cells[i].incoming,0u));
}
@compute @workgroup_size(128)
fn finish_transport(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i=at(gid,ng);
  if (i>=arrayLength(&cells)) {return;}
  let q=atomicExchange(&cells[i].incoming,0u);
  atomicStore(&cells[i].volume,q);
  let w=mac[face(coords(i))].w;
  cells[i].depth_a=select(0u,5u,w>0.18 && solids[i].w>0.0);
}

// Truncated Manhattan distance to air. The domain and the continuous
// obstacle SDF also bound the collar. Four sweeps leave a one-cell
// hysteresis between relinquishing a particle and recreating it.
fn depth(i:u32,even:bool)->u32 {
  if (even) {return cells[i].depth_a;}
  return cells[i].depth_b;
}
fn erode(i:u32,even:bool){
  if (i>=arrayLength(&cells)) {return;}
  let p=coords(i);
  var d=min(depth(i,even),u32(max(0.,solids[i].w/params.origin.w+0.5)));
  if (d!=0u) {
    for (var a=0u;a<3u;a++) {
      if (p[a]==0u || p[a]+1u==params.dims[a]) {d=1u;break;}
      d=min(d,1u+min(depth(cell(p-axis(a)),even),depth(cell(p+axis(a)),even)));
    }
  }
  if (even) {cells[i].depth_b=d;} else {cells[i].depth_a=d;}
}
@compute @workgroup_size(128)
fn depth_even(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {erode(at(gid,ng),true);}
@compute @workgroup_size(128)
fn depth_odd(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {erode(at(gid,ng),false);}

fn quanta(p: Particle)->u32 {
  if (p.c1_age.w < 0.0) { return u32(round(p.vel_vol.w * UNIT / pow(params.origin.w, 3.0))); }
  return u32(round(p.pos_mass.w*(UNIT/params.step.y)));
}
fn add_volume(slot:u32,value:u32) {
  let before=atomicAdd(&stats[slot],value);
  if (before+value<before){atomicAdd(&stats[slot+1u],1u);}
}

fn marker_request(p: Particle, j:u32) -> u32 {
  // Never jitter across a solid. A cell centre is at most sqrt(3)/2
  // voxels from its corners. Near contacts retain the exact swept sample.
  if (solids[j].w<2.1*params.origin.w) {return 0u;}
  return u32(clamp(round(f32(quanta(p))*params.step.z/UNIT),1.0,8.0))-1u;
}
fn seed_request(i:u32)->u32{
  if (i>=arrayLength(&cells) || cells[i].depth_a>3u || solids[i].w<1.1*params.origin.w) {return 0u;}
  let v=atomicLoad(&cells[i].volume);
  // Accumulate sub-marker fluxes instead of creating thousands of
  // almost massless samples along a quiescent handoff surface.
  if (f32(v)*params.step.z<0.62*UNIT) {return 0u;}
  return u32(clamp(round(f32(v)*params.step.z/UNIT),1.,32.));
}

// Fractional upwind fluxes would otherwise continually seed nearly
// massless particles. Choose one deterministic local owner, if present,
// before retiring/splitting. No particle order depends on atomic arrival.
@compute @workgroup_size(128)
fn merge_candidates(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) ng:vec3<u32>){
  let i=at(gid,ng);
  if(i>=params.dims.w){return;}
  let p=particles[i];
  if((bitcast<u32>(p.c2_flags.w)&1u)==0u){return;}
  if(outside_domain(p.pos_mass.xyz)){return;}
  let j=home(p.pos_mass.xyz);
  let v=atomicLoad(&cells[j].volume);
  if(p.c1_age.w>=0.0 && cells[j].depth_a<=3u && v>0u && f32(v)*params.step.z<0.62*UNIT){
    atomicMax(&cells[j].incoming,i+1u);
  }
}

var<workgroup> sums:array<atomic<u32>,4>;
@compute @workgroup_size(128)
fn classify_markers(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) ng:vec3<u32>,
                    @builtin(local_invocation_index) lane:u32) {
  let i=at(gid,ng);
  var live=0u;
  var extra=0u;
  var retired=0u;
  if (i<params.dims.w) {
    var p=particles[i];
    if ((bitcast<u32>(p.c2_flags.w)&1u)!=0u) {
      if (outside_domain(p.pos_mass.xyz)) {
        // An open-face escapee leaves the Lagrangian pool instead of being
        // clamped to a boundary cell by home(). Closed faces clamp inside.
        particles[i].c2_flags.w=0.;
        retired=1u;
      } else {
        let j=home(p.pos_mass.xyz);
        var units=quanta(p);
        if (atomicLoad(&cells[j].incoming)==i+1u) {
          units+=atomicExchange(&cells[j].volume,0u);
          p=parcel(p,units,1u,0u);
          particles[i]=p;
        }
        // Only pure carrier may retire: a material front is an internal
        // free surface and retains its own Lagrangian markers.
        if (cells[j].depth_a>4u && p.c1_age.w>=0.0) {
          atomicAdd(&cells[j].volume,units);
          particles[i].c2_flags.w=0.;
          retired=1u;
        } else {
          live=1u;
          extra=marker_request(p,j);
          add_volume(8u,units);
        }
      }
    }
  }
  atomicAdd(&sums[0],live);
  atomicAdd(&sums[1],extra);
  atomicAdd(&sums[2],seed_request(i));
  atomicAdd(&sums[3],retired);
  workgroupBarrier();
  if (lane==0u && i<max(params.dims.w,arrayLength(&cells))) {
    prefix[i/128u]=vec4<u32>(atomicLoad(&sums[0]),atomicLoad(&sums[1]),atomicLoad(&sums[2]),atomicLoad(&sums[3]));
  }
}

var<workgroup> scan:array<vec4<u32>,128>;
fn inclusive(lane:u32,value:vec4<u32>)->vec4<u32>{
  scan[lane]=value;
  workgroupBarrier();
  for(var step=1u;step<128u;step*=2u){
    var a=vec4<u32>(0u);
    if (lane>=step) {a=scan[lane-step];}
    workgroupBarrier();
    scan[lane]+=a;
    workgroupBarrier();
  }
  return scan[lane];
}

@compute @workgroup_size(128)
fn scan_counts(@builtin(local_invocation_index) lane:u32){
  let blocks=(max(params.dims.w,arrayLength(&cells))+127u)/128u;
  var offset=vec4<u32>(0u);
  for(var base=0u;base<blocks;base+=128u){
    let i=base+lane;
    var v=vec4<u32>(0u);
    if (i<blocks) {v=prefix[i];}
    let x=inclusive(lane,v);
    if (i<blocks) {prefix[i]=offset+x-v;}
    offset+=scan[127];
    workgroupBarrier();
  }
  if (lane==0u) {
    let headroom=arrayLength(&particles)-offset.x;
    let seeds=min(headroom,offset.z);
    let splits=min(headroom-seeds,offset.y);
    atomicStore(&stats[0],offset.x);
    atomicStore(&stats[1],seeds);
    atomicStore(&stats[2],splits);
    atomicStore(&stats[3],offset.w);
    atomicStore(&stats[4],offset.z);
    atomicStore(&stats[5],offset.y);
  }
}

// Stable ranks keep same-device playback reproducible. Store holes
// first, followed by live source indices and their refinement offsets.
@compute @workgroup_size(128)
fn rank_markers(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) ng:vec3<u32>,
                @builtin(local_invocation_index) lane:u32){
  let i=at(gid,ng);
  var request=vec4<u32>(0u,0u,seed_request(i),0u);
  if(i<params.dims.w){
    let p=particles[i];
    if ((bitcast<u32>(p.c2_flags.w)&1u)!=0u) {
      request.x=1u;
      request.y=marker_request(p,home(p.pos_mass.xyz));
    }
  }
  let local=inclusive(lane,request)-request;
  if(i>=max(params.dims.w,arrayLength(&cells))){return;}
  let rank=prefix[i/128u]+local;
  if (i<arrayLength(&cells)){atomicStore(&cells[i].incoming,rank.z);}
  if(i<params.dims.w) {
    let holes=params.dims.w-atomicLoad(&stats[0]);
    let k=select(i-rank.x,holes+rank.x,request.x>0u);
    slots[k]=vec2<u32>(i,rank.y);
  }
}

// The number of live markers in the discarded tail is exactly the
// number of holes in the retained prefix. Sources and destinations are
// disjoint; we never allocate a second 80-byte-per-particle pool.
fn destination(i:u32,src:u32,live:u32)->u32 {
  if(src<live){return src;}
  return slots[live-1u-i].x;
}
@compute @workgroup_size(128)
fn pack_markers(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) ng:vec3<u32>){
  let i=at(gid,ng);
  let live=atomicLoad(&stats[0]);
  if(i>=live){return;}
  let src=slots[params.dims.w-live+i].x;
  if(src>=live){particles[destination(i,src,live)]=particles[src];}
}

// Distribute a finite budget across the whole band, not just one end
// of the emitter. An unserved grid parcel remains owned by the grid.
fn portion(index:u32,assigned:u32,wanted:u32)->u32 {
  if(wanted==assigned){return index;}
  if(index>=wanted){return assigned;}
  return min(assigned,u32(f32(index)*(f32(assigned)/f32(wanted))));
}
fn pattern(k:u32)->vec3<f32> {
  return fract((f32(k)+0.5)*vec3<f32>(0.75487767,0.5698403,0.438579))*2.-vec3<f32>(1.);
}
fn parcel(p:Particle,units:u32,n:u32,k:u32)->Particle{
  var a=p;
  let v=f32(units/n+select(0u,1u,k<units%n))/UNIT;
  a.pos_mass.w=v*params.step.y;
  a.vel_vol.w=v*params.origin.w*params.origin.w*params.origin.w;
  if (p.c1_age.w<0.0) { a.pos_mass.w=a.vel_vol.w*(p.pos_mass.w/p.vel_vol.w); }
  return a;
}

@compute @workgroup_size(128)
fn seed_band(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) ng:vec3<u32>){
  let i=at(gid,ng);
  let live=atomicLoad(&stats[0]);
  let seeds=atomicLoad(&stats[1]);
  if(i<arrayLength(&cells)){
    let units=atomicLoad(&cells[i].volume);
    let first=atomicExchange(&cells[i].incoming,0u);
    if(units>0u) {
      let wanted=atomicLoad(&stats[4]);
      let base=portion(first,seeds,wanted);
      let n=portion(first+seed_request(i),seeds,wanted)-base;
      if(n>0u) {
        let c=coords(i);
        let centre=vec3<f32>(c)+vec3<f32>(0.5);
        for(var k=0u;k<n;k++){
          var child:Particle;
          let r=0.41*pattern(k+(i%61u)*17u);
          let g=centre+r;
          let p=params.origin.xyz+g*params.origin.w;
          child.pos_mass=vec4<f32>(p,0.);
          for(var a=0u;a<3u;a++){
            // FXC cannot address a dynamic vector lane here. Keep the same
            // sample expression on every axis to preserve Metal rounding.
            let v=sample_face(g-vec3<f32>(0.5)+0.5*vec3<f32>(axis(a)),a);
            switch a {
              case 0u: { child.vel_vol.x=v; }
              case 1u: { child.vel_vol.y=v; }
              default: { child.vel_vol.z=v; }
            }
          }
          child.c2_flags.w=bitcast<f32>(1u);
          particles[live+base+k]=parcel(child,units,n,k);
        }
        atomicStore(&cells[i].volume,0u);
        add_volume(8u,units);
      } else {
        add_volume(6u,units);
        atomicAdd(&stats[10],1u);
      }
    }
  }
  if(i>=live){return;}
  let slot=slots[params.dims.w-live+i];
  let id=destination(i,slot.x,live);
  let parent=particles[id];
  let extras=atomicLoad(&stats[2]);
  let wanted=atomicLoad(&stats[5]);
  let first=portion(slot.y,extras,wanted);
  let n=1u+portion(slot.y+marker_request(parent,home(parent.pos_mass.xyz)),extras,wanted)-first;
  if(n<=1u){return;}
  // Zero-mean stratified offsets; transfer the APIC velocity gradient,
  // not identical velocities or extra mass, to the new surface markers.
  let q=quanta(parent);
  var mean=vec3<f32>(0.);
  let cycle=(slot.x%127u)*11u;
  for(var k=0u;k<n;k++){mean+=pattern(cycle+k);}
  mean/=f32(n);
  for(var k=0u;k<n;k++){
    var child=parcel(parent,q,n,k);
    let delta=0.31*params.origin.w*(pattern(cycle+k)-mean);
    child.pos_mass=vec4<f32>(clamp(parent.pos_mass.xyz+delta,params.origin.xyz+vec3<f32>(0.15*params.origin.w),
      params.origin.xyz+(vec3<f32>(params.dims.xyz)-vec3<f32>(0.15))*params.origin.w),child.pos_mass.w);
    let affine=vec3<f32>(dot(parent.c0_wet.xyz,delta),dot(parent.c1_age.xyz,delta),dot(parent.c2_flags.xyz,delta));
    child.vel_vol=vec4<f32>(parent.vel_vol.xyz+affine,child.vel_vol.w);
    particles[select(live+seeds+first+k-1u,id,k==0u)]=child;
  }
}
