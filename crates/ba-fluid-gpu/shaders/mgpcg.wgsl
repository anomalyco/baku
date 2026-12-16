// Symmetric V-cycles. The economical cycle uses constant prolongation,
// sum restriction and Galerkin coarsening. Higher pressure budgets use
// cell-centred linear interpolation and its transpose, two RB pairs,
// and rediscretized conductances. Both solve the same fine-grid system.
override LINEAR_TRANSFER: bool = false;
struct Level {
  fine: vec4<u32>,   // dimensions and scalar offset into the hierarchy
  next: vec4<u32>,
  cfg: vec4<u32>,    // fine count, hierarchy count, mixture, level number
}
@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var<storage, read> stencil: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(3) var<storage, read_write> work: array<f32>; // r | z | d | Ad
@group(0) @binding(4) var<storage, read_write> graph: array<vec4<f32>>; // +x,+y,+z,diag
@group(0) @binding(5) var<storage, read_write> sums: array<vec4<f32>>;
// [0] = mean residual, pin index bits, reference rho, old rho
// [1] = beta, alpha, gauge pressure, inverse Neumann row count
// [2] = means of residual and preconditioned residual, unused, unused
@group(0) @binding(6) var<storage, read_write> state: array<vec4<f32>>;

// Compaction is in virtual tile order, independent of atomic scheduling.
// On the first four levels a fine tile maps to 8³,4³,2³,1 aggregate(s).
@group(0) @binding(7) var<storage, read_write> tiles: array<u32>;
@group(0) @binding(8) var<storage, read_write> components: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> args: array<u32>;

fn count(d:vec3<u32>)->u32 { return d.x*d.y*d.z; }
fn point(i:u32,d:vec3<u32>)->vec3<u32> { return vec3<u32>(i%d.x,(i/d.x)%d.y,i/(d.x*d.y)); }
fn index(q:vec3<u32>,d:vec3<u32>)->u32 { return q.x+d.x*(q.y+d.y*q.z); }
fn strides(d:vec3<u32>)->vec3<u32> { return vec3<u32>(1u,d.x,d.x*d.y); }
fn flat(g:vec3<u32>,ng:vec3<u32>)->u32 { return g.x+128u*ng.x*g.y; }
fn active_index(thread:u32,l:u32,d:vec3<u32>)->u32 {
  if (l>=4u) {return thread;}
  let shift=3u-l;
  let edge=1u<<shift;
  let tile=thread>>(3u*shift);
  if(tile>=tiles[0]) {return 0xffffffffu;}
  let id=tiles[4u+tiles[1]+tile];
  let origin=vec3<u32>(id,id>>8u,id>>16u)&vec3<u32>(255u);
  let local=vec3<u32>(thread,thread>>shift,thread>>(2u*shift))&vec3<u32>(edge-1u);
  let q=origin*edge+local;
  if(any(q>=d)){return 0xffffffffu;}
  return index(q,d);
}
fn current(thread:u32)->u32 { if(state[3].x!=0.0){return 0xffffffffu;} return active_index(thread,level.cfg.w,level.fine.xyz); }
fn next_cell(thread:u32)->u32 { if(state[3].x!=0.0){return 0xffffffffu;} return active_index(thread,level.cfg.w+1u,level.next.xyz); }
var<workgroup> prefix:array<u32,128>;
@compute @workgroup_size(128)
fn schedule(@builtin(local_invocation_index) lane:u32) {
  let dims=(level.fine.xyz+7u)/8u;
  let n=count(dims);
  let chunk=(n+127u)/128u;
  let first=lane*chunk;
  let end=min(first+chunk,n);
  var local=0u;
  for(var i=first;i<end;i++){ local+=tiles[4u+i]; }
  prefix[lane]=local;
  for(var delta=1u;delta<128u;delta*=2u){
    workgroupBarrier();
    var add=0u;
    if(lane>=delta){ add=prefix[lane-delta]; }
    workgroupBarrier();
    prefix[lane]+=add;
  }
  workgroupBarrier();
  var slot=prefix[lane]-local;
  for(var i=first;i<end;i++){
    if(tiles[4u+i]!=0u){
      let q=point(i,dims);
      tiles[4u+n+slot]=q.x|(q.y<<8u)|(q.z<<16u);
      slot++;
    }
  }
  if(lane==0u){
    let size=prefix[127];
    tiles[0]=size;
    tiles[1]=n;
    for(var k=0u;k<4u;k++){
      let groups=(size*(512u>>(3u*k))+127u)/128u;
      args[k*4u]=min(groups,65535u);
      args[k*4u+1u]=max(1u,(groups+65534u)/65535u);
      args[k*4u+2u]=1u;
    }
    // This copy remains live for final gauge handling even on early exit.
    args[20]=1u;args[21]=1u;args[22]=1u;args[16]=args[0];args[17]=args[1];args[18]=1u;
    state[3]=vec4<f32>(0.0);
  }
}
fn weights(bits:u32)->vec3<f32> {
  if (level.cfg.z==0u) {return unpack4x8unorm(bits).xyz;}
  return vec3<f32>(vec3<u32>(bits,bits>>10u,bits>>20u)&vec3<u32>(1023u))/1023.0;
}
struct Row { lo:vec3<f32>, hi:vec3<f32>, diag:f32 }
fn row(i:u32,q:vec3<u32>)->Row {
  let d=level.fine.xyz;
  let step=strides(d);
  var a:Row;
  if (level.fine.w==0u) {
    let s=stencil[i];
    if (s.z==0u) { return a; }
    a.diag=1.0/bitcast<f32>(s.z);
    a.lo=weights(s.x);
    a.hi=weights(s.y);
  } else {
    let k=level.fine.w-level.cfg.x+i;
    let v=graph[k];
    a.hi=v.xyz;
    a.diag=v.w;
    if (q.x>0u) { a.lo.x=graph[k-1u].x; }
    if (q.y>0u) { a.lo.y=graph[k-step.y].y; }
    if (q.z>0u) { a.lo.z=graph[k-step.z].z; }
  }
  return a;
}
fn value(i:u32,offset:u32)->f32 {
  if (offset==0xffffffffu) { return pressure[i]; }
  return work[offset+i];
}
fn neighbors(a:Row,q:vec3<u32>,i:u32,offset:u32)->f32 {
  let d=level.fine.xyz;
  let t=strides(d);
  var v=0.0;
  if (q.x>0u) { v+=a.lo.x*value(i-1u,offset); }
  if (q.y>0u) { v+=a.lo.y*value(i-t.y,offset); }
  if (q.z>0u) { v+=a.lo.z*value(i-t.z,offset); }
  if (q.x+1u<d.x) { v+=a.hi.x*value(i+1u,offset); }
  if (q.y+1u<d.y) { v+=a.hi.y*value(i+t.y,offset); }
  if (q.z+1u<d.z) { v+=a.hi.z*value(i+t.z,offset); }
  return v;
}
// Tensor linear interpolation at a cell centre. Extend outermost
// coarse values constantly; use the exact transpose on restriction.
fn interp(q:vec3<u32>,d:vec3<u32>,off:u32)->f32 {
  let lo=q/2u;
  let hi=clamp(vec3<i32>(lo)+vec3<i32>(q&vec3<u32>(1u))*2-1,vec3<i32>(0),vec3<i32>(d)-1);
  let a=lo*strides(d);
  let b=vec3<u32>(hi)*strides(d);
  let k=off+a.x;
  let j=off+b.x;
  let x0=3.0*work[k+a.y+a.z]+work[j+a.y+a.z];
  let x1=3.0*work[k+b.y+a.z]+work[j+b.y+a.z];
  let x2=3.0*work[k+a.y+b.z]+work[j+a.y+b.z];
  let x3=3.0*work[k+b.y+b.z]+work[j+b.y+b.z];
  return (3.0*(3.0*x0+x1)+3.0*x2+x3)/64.0;
}
fn weight(q:vec3<u32>,parent:vec3<u32>,d:vec3<u32>)->f32 {
  let h=vec3<i32>(q/2u);
  let other=clamp(h+vec3<i32>(q&vec3<u32>(1u))*2-1,vec3<i32>(0),vec3<i32>(d)-1);
  let w=select(vec3<f32>(0.),vec3<f32>(.75),vec3<u32>(h)==parent)
      +select(vec3<f32>(0.),vec3<f32>(.25),vec3<u32>(other)==parent);
  return w.x*w.y*w.z;
}
fn tap(parent:vec3<u32>,j:u32)->vec3<u32>{
  let yz=vec2<u32>(j>>1u,j>>3u)&vec2<u32>(3u);
  let x=2u*(j&1u)+((yz.x+yz.y+1u)&1u);
  return parent*2u+vec3<u32>(x,yz)-1u;
}
fn child(q:vec3<u32>,j:u32)->vec3<u32> {
  return 2u*q+(vec3<u32>(j,j>>1u,j>>2u)&vec3<u32>(1u));
}
@compute @workgroup_size(128)
fn coarsen(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let k=flat(g,ng);
  if (k>=count(level.next.xyz)) {return;}
  let parent=point(k,level.next.xyz);
  let d=level.fine.xyz;
  let t=strides(d);
  // The graph is rebuilt once per substep and shared by both projections.
  // Clear inactive aggregates here; subsequent V-cycles dispatch only wet tiles.
  work[level.next.w+k]=0.0;
  work[level.cfg.y+level.next.w+k]=0.0;
  if(level.cfg.w<3u){
    let tile=parent>>vec3<u32>(2u-level.cfg.w);
    let dims=(level.fine.xyz+vec3<u32>((8u>>level.cfg.w)-1u))/(8u>>level.cfg.w);
    if(tiles[4u+index(tile,dims)]==0u){
      graph[level.next.w-level.cfg.x+k]=vec4<f32>(0.0);
      return;
    }
  }
  var boundary=0.0;
  var diag=0.0;
  var edges=vec3<f32>(0.0);
  for (var j=0u;j<8u;j++) {
    let q=child(parent,j);
    if (any(q>=d)) {continue;}
    let i=index(q,d);
    let a=row(i,q);
    if(LINEAR_TRANSFER){
      boundary+=max(0.0,a.diag-dot(a.lo+a.hi,vec3<f32>(1.0)));
    }
    diag+=a.diag;
    // Each internal edge occurs in two rows. Air has a zero row and
    // therefore contributes to the diagonal only, even inside a parent.
    for (var axis=0u;axis<3u;axis++) {
      if (q[axis]+1u>=d[axis]) {continue;}
      if (level.fine.w==0u && stencil[i+t[axis]].z==0u) {continue;}
      if ((q[axis]&1u)==0u) {diag-=2.0*a.hi[axis];}
      else { edges[axis]+=a.hi[axis]; }
    }
  }
  // Summed face conductance scales inversely with centre distance.
  // An atmospheric face one fine dx out is only 1.5 dx from the
  // aggregate centre, so scale its diagonal by 2/3 rather than 1/2.
  if(LINEAR_TRANSFER) {
    edges*=0.5;
    diag=0.5*diag+boundary/6.0;
  }
  graph[level.next.w-level.cfg.x+k]=vec4<f32>(edges,max(0.0,diag));
}

// A fixed binary tree within a group, then one strided workgroup over the
// partial sums. No float atomics, host round trips or divergent barriers.
var<workgroup> scratch:array<vec4<f32>,128>;
fn combine(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {
  return vec4<f32>(a.xyz+b.xyz,min(a.w,b.w));
}
fn reduce(v:vec4<f32>,lane:u32)->vec4<f32> {
  scratch[lane]=v;
  for (var s=64u;s>0u;s>>=1u) {
    workgroupBarrier();
    if (lane<s) {scratch[lane]=combine(scratch[lane],scratch[lane+s]);}
  }
  workgroupBarrier();
  return scratch[0];
}
fn partial(v:vec4<f32>,i:u32,lane:u32) {
  let r=reduce(v,lane);
  if (lane==0u && i<tiles[0]*512u) { sums[i/128u]=r; }
}
fn total(lane:u32)->vec4<f32> {
  var v=vec4<f32>(0.0,0.0,0.0,1e30);
  for (var i=lane;i<tiles[0]*4u;i+=128u) { v=combine(v,sums[i]); }
  return reduce(v,lane);
}
@compute @workgroup_size(128)
fn residual(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let thread=flat(g,ng);
  let i=current(thread);
  var v=vec4<f32>(0.0,0.0,0.0,1e30);
  if (i<level.cfg.x) {
    let s=stencil[i];
    let q=point(i,level.fine.xyz);
    let a=row(i,q);
    if (s.z!=0u) {
      let r=neighbors(a,q,i,0xffffffffu)-a.diag*pressure[i]-bitcast<f32>(s.w);
      // Bias index bits into normalized floats to retain all 27 bits.
      v=vec4<f32>(r,1.0,f32(s.x>>31u),bitcast<f32>(0x40000000u|i));
    }
    // All Dirichlet rows share a sentinel. Components reaching any
    // such row are anchored and need no compatibility correction.
    atomicStore(&components[3u*i],select(i+1u,0u,s.x>>31u!=0u));
    atomicStore(&components[3u*i+1u],0u);
    atomicStore(&components[3u*i+2u],0u);
    work[i]=v.x;
    work[level.cfg.y+i]=0.0;
    work[2u*level.cfg.y+i]=v.x;
  }
  partial(v,thread,lane);
}
fn root(label:u32)->u32 {
  var p=label;
  while(p!=0u){
    let up=atomicLoad(&components[3u*(p-1u)]);
    if(up==p){break;}
    p=up;
  }
  return p;
}
// Hook only a current root, always towards a smaller index. No fixed
// number of propagation passes, even for a long winding closed channel.
fn connect(a:u32,b:u32){
  var x=root(a);
  var y=root(b);
  while(x!=y){
    let hi=max(x,y);
    let lo=min(x,y);
    let prev=atomicMin(&components[3u*(hi-1u)],lo);
    if(prev==hi){break;}
    x=root(prev);
    y=root(lo);
  }
}
@compute @workgroup_size(128)
fn link_components(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>){
  let i=current(flat(g,ng));
  if(i>=level.cfg.x || stencil[i].z==0u){return;}
  let t=strides(level.fine.xyz);
  let plus=weights(stencil[i].y);
  for(var k=0u;k<3u;k++){
    if(plus[k]>0.0){connect(i+1u,i+1u+t[k]);}
  }
}
@compute @workgroup_size(128)
fn component_source(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>){
  let i=current(flat(g,ng));
  if(i>=level.cfg.x || stencil[i].z==0u){return;}
  let label=root(i+1u);
  atomicStore(&components[3u*i],label);
  if(label==0u){return;}
  let slot=3u*(label-1u);
  // Centre the reduction on the root to preserve an exactly uniform
  // (incompatible) source, even in a large tank. The count's high bit
  // records whether this component needs a correction at all.
  let delta=work[i]-work[label-1u];
  atomicAdd(&components[slot+1u],1u);
  if(delta==0.0){return;}
  atomicOr(&components[slot+1u],0x80000000u);
  var bits=atomicLoad(&components[slot+2u]);
  loop {
    let next=bitcast<u32>(bitcast<f32>(bits)+delta);
    let r=atomicCompareExchangeWeak(&components[slot+2u],bits,next);
    if(r.exchanged){break;}
    bits=r.old_value;
  }
}
@compute @workgroup_size(128)
fn compatibility(@builtin(local_invocation_index) lane:u32) {
  let v=total(lane);
  if (lane==0u) {
    let sealed=v.y>0.0 && v.z==0.0;
    state[0]=vec4<f32>(select(0.0,v.x/max(1.0,v.y),sealed),select(0.0,v.w,sealed),0.0,0.0);
    state[1]=vec4<f32>(0.0,0.0,0.0,select(0.0,1.0/max(1.0,v.y),sealed));
  }
}
@compute @workgroup_size(1)
fn component_mode(){
  state[0]=vec4<f32>(0.0);
  state[1]=vec4<f32>(0.0);
  state[3].y=1.0;
}
@compute @workgroup_size(128)
fn balance(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=current(flat(g,ng));
  if (i>=level.cfg.x || stencil[i].z==0u){return;}
  if(state[3].y==0.0){work[i]-=state[0].x;return;}
  let label=atomicLoad(&components[3u*i]);
  if(label==0u){return;}
  let slot=3u*(label-1u);
  let n=atomicLoad(&components[slot+1u])&0x7fffffffu;
  let mean=bitcast<f32>(atomicLoad(&components[slot+2u]))/f32(n);
  // Read the frozen residual, including at the root. Writing a separate
  // vector here would require a ninth binding; d is dead until direction.
  let r=work[i]-work[2u*level.cfg.y+label-1u];
  // Solve the compatible correction on the subspace orthogonal to the
  // pinned DOF. Both the RHS and the search direction are zero there.
  work[i]=select(r-mean,0.0,label==i+1u);
}
fn pinned(i:u32)->bool {
  return state[3].y!=0.0 && atomicLoad(&components[3u*i])==i+1u;
}
fn constrained(i:u32)->bool {
  if(state[3].y==0.0){return false;}
  let label=atomicLoad(&components[3u*i]);
  if(label==0u){return false;}
  // A coarse aggregate can straddle two sealed chambers. Do not
  // transfer a pressure correction into an already balanced chamber.
  return label==i+1u || (atomicLoad(&components[3u*(label-1u)+1u])&0x80000000u)==0u;
}
fn relax(i:u32,colour:u32) {
  let d=level.fine.xyz;
  if (i>=count(d)) {return;}
  let q=point(i,d);
  if (((q.x+q.y+q.z)&1u)!=colour) {return;}
  let a=row(i,q);
  if (a.diag<=0.0) {return;}
  let off=level.cfg.y+level.fine.w;
  work[off+i]=(work[level.fine.w+i]+neighbors(a,q,i,off))/a.diag;
}
@compute @workgroup_size(128)
fn red(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) { relax(current(flat(g,ng)),0u); }

// At the start of a V-cycle z is zero. Only red RHS/diag is needed.
// Recompute the neighbouring red values in black lanes: this merges
// both pre-smoothing colours without same-dispatch RAW dependencies.
fn red_rhs(i:u32) -> f32 {
  if(level.fine.w==0u){return work[i]*bitcast<f32>(stencil[i].z);}
  let d=graph[level.fine.w-level.cfg.x+i].w;
  return select(0.0,work[level.fine.w+i]/max(d,1e-30),d>0.0);
}
@compute @workgroup_size(128)
fn presmooth(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=current(flat(g,ng));
  let d=level.fine.xyz;
  if(i>=count(d)){return;}
  let q=point(i,d);
  let off=level.cfg.y+level.fine.w;
  if(((q.x+q.y+q.z)&1u)==0u){
    work[off+i]=red_rhs(i);
    return;
  }
  let a=row(i,q);
  if(a.diag<=0.0){return;}
  let t=strides(d);
  var v=0.0;
  if(q.x>0u){v+=a.lo.x*red_rhs(i-1u);}
  if(q.y>0u){v+=a.lo.y*red_rhs(i-t.y);}
  if(q.z>0u){v+=a.lo.z*red_rhs(i-t.z);}
  if(q.x+1u<d.x){v+=a.hi.x*red_rhs(i+1u);}
  if(q.y+1u<d.y){v+=a.hi.y*red_rhs(i+t.y);}
  if(q.z+1u<d.z){v+=a.hi.z*red_rhs(i+t.z);}
  work[off+i]=(work[level.fine.w+i]+v)/a.diag;
}
@compute @workgroup_size(128)
fn black(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) { relax(current(flat(g,ng)),1u); }
@compute @workgroup_size(128)
fn restrict_residual(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let k=next_cell(flat(g,ng));
  if (k>=count(level.next.xyz)) {return;}
  // Empty aggregates retain zero coarse values and need no eight-row gather.
  if (graph[level.next.w-level.cfg.x+k].w<=0.0) {
    work[level.next.w+k]=0.0;
    work[level.cfg.y+level.next.w+k]=0.0;
    return;
  }
  let parent=point(k,level.next.xyz);
  let d=level.fine.xyz;
  let off=level.cfg.y+level.fine.w;
  // Black equations are satisfied after RB. Restrict the red sites
  // in either the 2³ aggregate or the 4³ linear interpolation support.
  var r=0.0;
  for (var j=0u;j<select(4u,32u,LINEAR_TRANSFER);j++) {
    let q=select(child(parent,(j<<1u)|((j^(j>>1u))&1u)),tap(parent,j),LINEAR_TRANSFER);
    if (any(q>=d)) {continue;}
    let i=index(q,d);
    let a=row(i,q);
    if(a.diag<=0.0){continue;}
    let ax=neighbors(a,q,i,off);
    if(LINEAR_TRANSFER){
      r+=weight(q,parent,level.next.xyz)*(work[level.fine.w+i]+ax-a.diag*work[off+i]);
    }else{r+=ax;}
  }
  work[level.next.w+k]=r;
  work[level.cfg.y+level.next.w+k]=0.0;
}
@compute @workgroup_size(128)
fn prolong(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=current(flat(g,ng));
  if (i>=count(level.fine.xyz)) {return;}
  let q=point(i,level.fine.xyz);
  if (((q.x+q.y+q.z)&1u)==0u && row(i,q).diag>0.0) {
    let j=index(q/2u,level.next.xyz);
    let off=level.cfg.y+level.next.w;
    if(LINEAR_TRANSFER){work[level.cfg.y+level.fine.w+i]+=interp(q,level.next.xyz,off);}
    else{work[level.cfg.y+level.fine.w+i]+=work[off+j];}
  }
}
@compute @workgroup_size(128)
fn dot_rz(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let thread=flat(g,ng);
  let i=current(thread);
  var v=vec4<f32>(0.0);
  if (i<level.cfg.x) {
    // Last red sweep reads only black rows. Its own result can feed
    // this lane's dot product directly, without an intervening dispatch.
    relax(i,0u);
    let r=work[i];
    let z=work[level.cfg.y+i];
    v=vec4<f32>(r*z,r,z,0.0);
  }
  partial(v,thread,lane);
}
override RELATIVE_RHO:f32 = 1e-12;
@compute @workgroup_size(128)
fn beta(@builtin(local_invocation_index) lane:u32) {
  let v=total(lane);
  if (lane==0u && state[3].x==0.0) {
    // A finite V-cycle is not mean preserving. Project both operands
    // onto the compatible subspace, including at late iterations where
    // f32 drift can otherwise become the dominant search direction.
    let means=v.yz*state[1].w;
    state[2]=vec4<f32>(means,0.0,0.0);
    let rho=v.x-means.x*v.z;
    let old=state[0].w;
    let initial=max(state[0].z,rho);
    let active_rho=select(0.0,rho,rho>initial*RELATIVE_RHO);
    if(active_rho==0.0){
      state[3].x=1.0;
      args[20]=0u;args[0]=0u;args[4]=0u;args[8]=0u;args[12]=0u;
    }
    state[0].z=initial;
    state[0].w=active_rho;
    state[1].x=select(0.0,active_rho/max(old,1e-30),old>0.0);
  }
}
@compute @workgroup_size(128)
fn direction(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=current(flat(g,ng));
  if (i<level.cfg.x && stencil[i].z!=0u) {
    let p=2u*level.cfg.y+i;
    work[p]=select((work[level.cfg.y+i]-state[2].y)+state[1].x*work[p],0.0,constrained(i));
  }
}
@compute @workgroup_size(128)
fn apply_matrix(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let thread=flat(g,ng);
  let i=current(thread);
  var v=0.0;
  if (i<level.cfg.x && stencil[i].z!=0u) {
    let q=point(i,level.fine.xyz);
    let a=row(i,q);
    let off=2u*level.cfg.y;
    let p=work[off+i];
    let ap=a.diag*p-neighbors(a,q,i,off);
    work[off+level.cfg.x+i]=ap;
    v=p*ap;
  }
  partial(vec4<f32>(v),thread,lane);
}
@compute @workgroup_size(128)
fn alpha(@builtin(local_invocation_index) lane:u32) {
  let pap=total(lane).x;
  if (lane==0u && state[3].x==0.0) {state[1].y=select(0.0,state[0].w/max(pap,1e-30),pap>0.0);}
}
@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=current(flat(g,ng));
  if (i>=level.cfg.x || stencil[i].z==0u) {return;}
  let p=2u*level.cfg.y+i;
  pressure[i]+=state[1].y*work[p];
  work[i]=select((work[i]-state[2].x)-state[1].y*work[p+level.cfg.x],0.0,pinned(i));
  work[level.cfg.y+i]=0.0;
}
// Fix the additive constant after the solve, rather than introducing a
// point sink into the stencil or spoiling symmetry by replacing one row.
@compute @workgroup_size(128)
fn component_gauge(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>){
  let i=active_index(flat(g,ng),0u,level.fine.xyz);
  if(i<level.cfg.x && stencil[i].z!=0u && pinned(i)) {
    atomicStore(&components[3u*i+2u],bitcast<u32>(pressure[i]));
  }
}
@compute @workgroup_size(1)
fn read_gauge() {
  if (state[0].y!=0.0) {state[1].z=pressure[bitcast<u32>(state[0].y)&0x3fffffffu];}
}
@compute @workgroup_size(128)
fn pin_gauge(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=active_index(flat(g,ng),0u,level.fine.xyz);
  if(i<level.cfg.x && stencil[i].z!=0u){
    var gauge=state[1].z;
    if(state[3].y!=0.0){
      let label=atomicLoad(&components[3u*i]);
      if(label!=0u){gauge=bitcast<f32>(atomicLoad(&components[3u*(label-1u)+2u]));}
    }
    pressure[i]=clamp(pressure[i]-gauge,-1e7,1e7);
  }
}

// The entire 16³ -> 8³ -> 4³ tail fits in one workgroup's address
// space. The current correction is shared, while r and inter-level
// checkpoints stay in the hierarchy. No global dispatch per colour.
var<workgroup> correction: array<f32,4096>;

fn coarse_row(i:u32,d:vec3<u32>,off:u32)->Row {
  let k=off-level.cfg.x+i;
  let v=graph[k];
  let q=point(i,d);
  let t=strides(d);
  var a:Row;
  a.diag=v.w;
  a.hi=v.xyz;
  if(q.x>0u){a.lo.x=graph[k-1u].x;}
  if(q.y>0u){a.lo.y=graph[k-t.y].y;}
  if(q.z>0u){a.lo.z=graph[k-t.z].z;}
  return a;
}
fn shared_neighbors(i:u32,d:vec3<u32>,a:Row)->f32 {
  let q=point(i,d);
  let t=strides(d);
  var v=0.0;
  if(q.x>0u){v+=a.lo.x*correction[i-1u];}
  if(q.y>0u){v+=a.lo.y*correction[i-t.y];}
  if(q.z>0u){v+=a.lo.z*correction[i-t.z];}
  if(q.x+1u<d.x){v+=a.hi.x*correction[i+1u];}
  if(q.y+1u<d.y){v+=a.hi.y*correction[i+t.y];}
  if(q.z+1u<d.z){v+=a.hi.z*correction[i+t.z];}
  return v;
}
fn smooth_shared(d:vec3<u32>,off:u32,lane:u32,parity:u32) {
  for(var i=lane;i<count(d);i+=256u){
    if(graph[off-level.cfg.x+i].w<=0.0){continue;}
    let q=point(i,d);
    if(((q.x+q.y+q.z)&1u)!=parity){continue;}
    let a=coarse_row(i,d,off);
    if(a.diag>0.0){correction[i]=(work[off+i]+shared_neighbors(i,d,a))/a.diag;}
  }
  workgroupBarrier();
}

fn initialize_shared(d:vec3<u32>,off:u32,lane:u32) {
  // z starts at zero, so the first red sweep is just D^-1 r.
  // Save red sites only: the first black sweep on ascent overwrites
  // every black value without reading it.
  for(var i=lane;i<count(d);i+=256u){
    let diag=graph[off-level.cfg.x+i].w;
    let q=point(i,d);
    let red_site=((q.x+q.y+q.z)&1u)==0u;
    let z=select(0.0,work[off+i]/max(diag,1e-30),diag>0.0 && red_site);
    correction[i]=z;
    if(red_site && diag>0.0){work[level.cfg.y+off+i]=z;}
  }
  workgroupBarrier();
  smooth_shared(d,off,lane,1u);
}

fn descend_shared(d:vec3<u32>,off:u32,lane:u32) {
  if(LINEAR_TRANSFER){
    smooth_shared(d,off,lane,0u);
    smooth_shared(d,off,lane,1u);
    for(var i=lane;i<count(d);i+=256u){work[level.cfg.y+off+i]=correction[i];}
  }
  let next=(d+1u)/2u;
  let end=off+count(d);
  for(var k=lane;k<count(next);k+=256u){
    var r=0.0;
    let parent=point(k,next);
    if(graph[end-level.cfg.x+k].w<=0.0){work[end+k]=0.0;continue;}
    for(var j=0u;j<select(4u,32u,LINEAR_TRANSFER);j++){
      let q=select(child(parent,(j<<1u)|((j^(j>>1u))&1u)),tap(parent,j),LINEAR_TRANSFER);
      if(any(q>=d)){continue;}
      let i=index(q,d);
      let a=coarse_row(i,d,off);
      if(a.diag<=0.0){continue;}
      let ax=shared_neighbors(i,d,a);
      if(LINEAR_TRANSFER){
        r+=weight(q,parent,next)*(work[off+i]+ax-a.diag*correction[i]);
      }else{r+=ax;}
    }
    work[end+k]=r;
  }
  workgroupBarrier();
  storageBarrier();
}

fn ascend_shared(d:vec3<u32>,off:u32,parent:vec3<u32>,poff:u32,lane:u32) {
  for(var i=lane;i<count(parent);i+=256u){work[level.cfg.y+poff+i]=correction[i];}
  storageBarrier();
  workgroupBarrier();
  for(var i=lane;i<count(d);i+=256u){
    correction[i]=0.0;
    if(graph[off-level.cfg.x+i].w<=0.0){continue;}
    let q=point(i,d);
    if(((q.x+q.y+q.z)&1u)!=0u){continue;}
    let p=index(q/2u,parent);
    let base=level.cfg.y+poff;
    var coarse=work[base+p];
    if(LINEAR_TRANSFER){coarse=interp(q,parent,base);}
    correction[i]=work[level.cfg.y+off+i]+coarse;
  }
  workgroupBarrier();
  smooth_shared(d,off,lane,1u);
  smooth_shared(d,off,lane,0u);
  if(LINEAR_TRANSFER){
    smooth_shared(d,off,lane,1u);
    smooth_shared(d,off,lane,0u);
  }
}

// Express the maximum two transfers explicitly. FXC cannot prove that
// the loop counter controlling group barriers remains uniform after a
// lane-dependent inner loop stores its red checkpoint.
@compute @workgroup_size(256)
fn coarse_cycle(@builtin(local_invocation_index) lane:u32) {
  let d0=level.fine.xyz;
  let d1=(d0+1u)/2u;
  let d2=(d1+1u)/2u;
  let o0=level.fine.w;
  let o1=o0+count(d0);
  let o2=o1+count(d1);
  let first=any(d0>vec3<u32>(4u));
  let second=any(d1>vec3<u32>(4u));
  initialize_shared(d0,o0,lane);
  if(first) {
    descend_shared(d0,o0,lane);
    initialize_shared(d1,o1,lane);
  }
  if(second) {
    descend_shared(d1,o1,lane);
    initialize_shared(d2,o2,lane);
  }
  let d=select(select(d0,d1,first),d2,second);
  let off=select(select(o0,o1,first),o2,second);
  for(var it=0u;it<2u;it++){
    smooth_shared(d,off,lane,0u);
    smooth_shared(d,off,lane,1u);
  }
  smooth_shared(d,off,lane,0u);
  if(second){ascend_shared(d1,o1,d2,o2,lane);}
  if(first){ascend_shared(d0,o0,d1,o1,lane);}
  for(var i=lane;i<count(d0);i+=256u){work[level.cfg.y+o0+i]=correction[i];}
}
