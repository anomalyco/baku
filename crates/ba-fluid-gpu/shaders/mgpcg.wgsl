// Cell-centred geometric V-cycle PCG. P is constant on each clipped 2^3
// aggregate, R=P^T (sum, not average). Each coarse row is P^T A P; do
// not average away a free-surface diagonal or invent a link across a wall.
struct Level {
  fine: vec4<u32>,   // dimensions and scalar offset into the hierarchy
  next: vec4<u32>,
  cfg: vec4<u32>,    // fine count, hierarchy count, mixture, reduction groups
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

fn count(d:vec3<u32>)->u32 { return d.x*d.y*d.z; }
fn point(i:u32,d:vec3<u32>)->vec3<u32> { return vec3<u32>(i%d.x,(i/d.x)%d.y,i/(d.x*d.y)); }
fn index(q:vec3<u32>,d:vec3<u32>)->u32 { return q.x+d.x*(q.y+d.y*q.z); }
fn strides(d:vec3<u32>)->vec3<u32> { return vec3<u32>(1u,d.x,d.x*d.y); }
fn flat(g:vec3<u32>,ng:vec3<u32>)->u32 { return g.x+128u*ng.x*g.y; }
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
  var diag=0.0;
  var edges=vec3<f32>(0.0);
  for (var j=0u;j<8u;j++) {
    let q=child(parent,j);
    if (any(q>=d)) {continue;}
    let i=index(q,d);
    let a=row(i,q);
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
  if (lane==0u && i<level.cfg.x) { sums[i/128u]=r; }
}
fn total(lane:u32)->vec4<f32> {
  var v=vec4<f32>(0.0,0.0,0.0,1e30);
  for (var i=lane;i<level.cfg.w;i+=128u) { v=combine(v,sums[i]); }
  return reduce(v,lane);
}
@compute @workgroup_size(128)
fn residual(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let i=flat(g,ng);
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
    work[i]=v.x;
    work[level.cfg.y+i]=0.0;
    work[2u*level.cfg.y+i]=0.0;
  }
  partial(v,i,lane);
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
@compute @workgroup_size(128)
fn balance(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=flat(g,ng);
  if (i<level.cfg.x && stencil[i].z!=0u) {work[i]-=state[0].x;}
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
fn red(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) { relax(flat(g,ng),0u); }
@compute @workgroup_size(128)
fn black(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) { relax(flat(g,ng),1u); }
@compute @workgroup_size(128)
fn restrict_residual(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let k=flat(g,ng);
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
  var r=0.0;
  for (var j=0u;j<8u;j++) {
    let q=child(parent,j);
    if (any(q>=d)) {continue;}
    let i=index(q,d);
    let a=row(i,q);
    if (a.diag>0.0) { r+=work[level.fine.w+i]+neighbors(a,q,i,off)-a.diag*work[off+i]; }
  }
  work[level.next.w+k]=r;
  work[level.cfg.y+level.next.w+k]=0.0;
}
@compute @workgroup_size(128)
fn prolong(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=flat(g,ng);
  if (i>=count(level.fine.xyz)) {return;}
  let q=point(i,level.fine.xyz);
  if (row(i,q).diag>0.0) {
    let j=index(q/2u,level.next.xyz);
    work[level.cfg.y+level.fine.w+i]+=work[level.cfg.y+level.next.w+j];
  }
}
@compute @workgroup_size(128)
fn dot_rz(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let i=flat(g,ng);
  var v=vec4<f32>(0.0);
  if (i<level.cfg.x) {
    let r=work[i];
    let z=work[level.cfg.y+i];
    v=vec4<f32>(r*z,r,z,0.0);
  }
  partial(v,i,lane);
}
@compute @workgroup_size(128)
fn beta(@builtin(local_invocation_index) lane:u32) {
  let v=total(lane);
  if (lane==0u) {
    // A finite V-cycle is not mean preserving. Project both operands
    // onto the compatible subspace, including at late iterations where
    // f32 drift can otherwise become the dominant search direction.
    let means=v.yz*state[1].w;
    state[2]=vec4<f32>(means,0.0,0.0);
    let rho=v.x-means.x*v.z;
    let old=state[0].w;
    let initial=max(state[0].z,rho);
    let active_rho=select(0.0,rho,rho>initial*1e-12);
    state[0].z=initial;
    state[0].w=active_rho;
    state[1].x=select(0.0,active_rho/max(old,1e-30),old>0.0);
  }
}
@compute @workgroup_size(128)
fn direction(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=flat(g,ng);
  if (i<level.cfg.x && stencil[i].z!=0u) {
    let p=2u*level.cfg.y+i;
    work[p]=(work[level.cfg.y+i]-state[2].y)+state[1].x*work[p];
  }
}
@compute @workgroup_size(128)
fn apply_matrix(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let i=flat(g,ng);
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
  partial(vec4<f32>(v),i,lane);
}
@compute @workgroup_size(128)
fn alpha(@builtin(local_invocation_index) lane:u32) {
  let pap=total(lane).x;
  if (lane==0u) {state[1].y=select(0.0,state[0].w/max(pap,1e-30),pap>0.0);}
}
@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=flat(g,ng);
  if (i>=level.cfg.x || stencil[i].z==0u) {return;}
  let p=2u*level.cfg.y+i;
  pressure[i]+=state[1].y*work[p];
  work[i]=(work[i]-state[2].x)-state[1].y*work[p+level.cfg.x];
  work[level.cfg.y+i]=0.0;
}
// Fix the additive constant after the solve, rather than introducing a
// point sink into the stencil or spoiling symmetry by replacing one row.
@compute @workgroup_size(1)
fn read_gauge() {
  if (state[0].y!=0.0) {state[1].z=pressure[bitcast<u32>(state[0].y)&0x3fffffffu];}
}
@compute @workgroup_size(128)
fn pin_gauge(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>) {
  let i=flat(g,ng);
  if (i<level.cfg.x && stencil[i].z!=0u) {pressure[i]=clamp(pressure[i]-state[1].z,-1e7,1e7);}
}
