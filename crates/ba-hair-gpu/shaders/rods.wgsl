// One lane per material interval. Coordinates are relative to the preceding
// displayed origin. The root is the only prescribed centreline position.
const N=32u;
struct Step {
 old_q:vec4f, new_q:vec4f, anchor:vec4f, delta:vec4f,
 air:vec4f, gravity:vec4f, load:vec4f, drag:vec4f,
 surface:vec4f, slip:vec4f, grid:vec4f,
 ramp:vec4f, wall:vec4f, wall_v:vec4f, load_axis:vec4f,
 info:vec4u, flags:vec4u, dispatch:vec4u,
}
struct Element {
 root_l:vec4f, hinge:vec4f, kappa:vec4f, physical:vec4f,
}
struct Particle { p:vec4f, velocity:vec4f, director:vec4f }
struct Cell { mass:atomic<i32>,x:atomic<i32>,y:atomic<i32>,z:atomic<i32>,
 area:atomic<i32>,first:atomic<u32>,last:atomic<u32>,bad:atomic<u32> }
// Group-major record: root XYZ and contact count, N free points,
// worst constraint residuals, and the final boundary force.
@group(0) @binding(0) var<uniform> s:Step;
@group(0) @binding(1) var<storage,read> element:array<Element>;
@group(0) @binding(2) var<storage,read_write> state:array<Particle>;
@group(0) @binding(3) var<storage,read> response:array<vec2f>;
@group(0) @binding(4) var<storage,read_write> grid:array<Cell>;
@group(0) @binding(5) var<storage,read> field:array<vec4f>;
@group(0) @binding(6) var<storage,read_write> result:array<vec4f>;
@group(0) @binding(7) var<storage,read> spheres:array<vec4f>;

fn unit(x:vec3f,alt:vec3f)->vec3f{
 let d=dot(x,x); return select(alt,x*inverseSqrt(max(1e-30,d)),d>1e-19);
}
fn mul(a:vec4f,b:vec4f)->vec4f{return vec4f(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));}
fn rotate(q:vec4f,x:vec3f)->vec3f{return x+2.*cross(q.xyz,cross(q.xyz,x)+q.w*x);}
fn swing(q:vec4f,d:vec3f)->vec4f{
 let v=rotate(q,vec3f(0,0,1));let c=cross(v,d);let sn=length(c);
 if sn<1e-7{
   if dot(v,d)>=0.{return q;}
   return mul(q,vec4f(1,0,0,0));
 }
 let a=0.5*atan2(sn,dot(v,d));return normalize(mul(vec4f(c*(sin(a)/sn),cos(a)),q));
}

// Barycentric transfer on the six tetrahedra in a grid cell. Four weights
// sum to one. No wrapped or clamped neighbours at an overflow boundary.
struct Stencil { key:vec4u,w:vec4f }
fn stencil(mid:vec3f)->Stencil{
 let p=(mid-s.delta.xyz*s.ramp.x)/s.grid.x+vec3f(15.5);
 let d=vec3i(floor(p));let f=fract(p);
 if any(d<vec3i(0)) || any(d>vec3i(30)){return Stencil(vec4u(32768),vec4f(0.));}
 let i=u32(d.x+32*d.y+1024*d.z);
 let hi=max(f.x,max(f.y,f.z));let lo=min(f.x,min(f.y,f.z));let m=f.x+f.y+f.z-hi-lo;
 let a=select(select(1024u,32u,hi==f.y),1u,hi==f.x);
 let b=select(select(1u,32u,lo==f.y),1024u,lo==f.z);
 return Stencil(vec4u(i,i+a,i+1057u-b,i+1057u),vec4f(1.-hi,hi-m,m-lo,lo));
}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) id:vec3u){
 let idx=id.y*(s.dispatch.y*128u)+id.x;
 if idx>=N*s.info.x{return;}
 let g=idx/N;
 let e=element[idx];let j=idx+g;
 let a=state[j];let b=state[j+1u];let mid=(a.p.xyz+b.p.xyz)*0.5;
 let st=stencil(mid);
 if st.key.x>=32768u{atomicStore(&grid[0].bad,1u);return;}
 let v=(a.velocity.xyz+b.velocity.xyz)*0.5;
 if any(abs(v)>vec3f(48.)){atomicStore(&grid[0].bad,1u);return;}
 let mass=e.physical.z*e.root_l.w*s.grid.y;
 let flow=unit(s.air.xyz-v,vec3f(1,0,0));
 let t=unit(b.p.xyz-a.p.xyz,vec3f(0,0,-1));
 let area=mass*length(cross(t,flow));
 for(var k=0u;k<4u;k++){
  let l=st.key[k];let w=st.w[k];
  let m=i32(round(w*mass));
  if m>0{
   let impulse=vec3i(round(v*f32(m)));
   atomicAdd(&grid[l].mass,m);atomicAdd(&grid[l].x,impulse.x);
   atomicAdd(&grid[l].y,impulse.y);atomicAdd(&grid[l].z,impulse.z);
   atomicAdd(&grid[l].area,i32(round(w*area)));
   atomicMax(&grid[l].first,s.info.x-g);atomicMax(&grid[l].last,g+1u);
  }
 }
}
fn slip_delta(u:vec3f,beta:f32)->vec3f{
 // Implicit, sign-preserving solve of du/dt=-beta |u| u.
 return u*(1.-2./(1.+sqrt(1.+4.*s.air.w*beta*length(u))));
}
fn resistance(t:vec3f,u:vec3f,chi:f32)->vec3f{
 let parallel=dot(u,t)*t;
 return slip_delta(parallel,s.drag.y*chi)+slip_delta(u-parallel,s.drag.x*chi);
}
fn field_sample(p:vec3f,offset:u32)->vec4f{
 let uv=(p.xz-s.surface.xy)*s.surface.z;
 let i=vec2i(floor(uv));
 if any(i<vec2i(0))||i.x+1>=i32(s.flags.x)||i.y+1>=i32(s.flags.y){return vec4f(-1000.,0.,0.,0.);}
 let j=offset+u32(i.y)*s.flags.x+u32(i.x);
 let a=field[j].x;let b=field[j+1u].x;let c=field[j+s.flags.x].x;let d=field[j+s.flags.x+1u].x;
 let w=fract(uv);
 if min(min(a,b),min(c,d))< -500.{return vec4f(-1000.,0.,0.,0.);}
 let y=mix(mix(a,b,w.x),mix(c,d,w.x),w.y);
 return vec4f(y,mix(b-a,d-c,w.y)*s.surface.z,mix(c-a,d-b,w.x)*s.surface.z,f32(j-offset));
}
struct Touch{ gap:f32,n:vec3f,v:vec3f }
fn closest(p:vec3f)->Touch{
 var c=Touch(1e4,vec3f(0.),vec3f(0.));
 if s.flags.z!=0u{
  c=Touch(dot(p,s.wall.xyz)-s.wall.w-s.slip.x,s.wall.xyz,s.wall_v.xyz);
 }
 if s.flags.x>0u{
  let world=p+s.anchor.xyz;
  let a=field_sample(world,0u);let b=field_sample(world,s.flags.x*s.flags.y);
  var h=mix(a,b,s.ramp.y);
  if a.x< -500.{h=b;} if b.x< -500.{h=a;}
  if h.x> -500.{
    let normal=normalize(vec3f(-h.y,1.,-h.z));
    let gap=(world.y-h.x)*normal.y-s.slip.x;
    if gap<c.gap{c=Touch(gap,normal,field[u32(b.w)+s.flags.x*s.flags.y].yzw);}
  }
 }
 for(var i=0u;i<s.info.z;i++){
  let a=spheres[2u*i];let b=spheres[2u*i+1u];let w=mix(a,b,s.ramp.y);
  let d=p-w.xyz;let gap=length(d)-w.w-s.slip.x;
  if gap<c.gap{c=Touch(gap,unit(d,vec3f(0,1,0)),(b.xyz-a.xyz)*s.ramp.z);}
 }
 return c;
}
fn tangent(a:vec3f,n:vec3f)->vec3f{return a-n*dot(n,a);}

// Exact tridiagonal Schur solve for the linearization of ALL stretch
// constraints. Adjacent constraints share a finite mass. Cyclic reduction
// couples both ends, including a tip force, without a lane-zero walk.
var<workgroup> position:array<vec4f,N>;
var<workgroup> velocity:array<vec4f,N>;
var<workgroup> curvature:array<vec4f,N>;
var<workgroup> diagonal:array<vec4f,N>;
var<workgroup> tangent_w:array<vec4f,N>;
var<workgroup> normal:array<vec4f,N>;
fn solve(i:u32,coeff:vec4f)->f32{
 var row=coeff;
 for(var h=1u;h<N;h*=2u){
  diagonal[i]=row;
  workgroupBarrier();
  let a=diagonal[max(h,i)-h];
  let b=diagonal[min(N-1u,i+h)];
  let x=select(0.,row.x/a.y,i>=h);
  let z=select(0.,row.z/b.y,i+h<N);
  row=vec4f(-x*a.x,max(1e-9,row.y-x*a.z-z*b.x),-z*b.z,row.w-x*a.w-z*b.w);
  workgroupBarrier();
 }
 return row.w/row.y;
}
fn edge_dist(a:vec3f,b:vec3f)->f32{
 let d=b-a;return length(a+d*clamp(-dot(a,d)/max(1e-20,dot(d,d)),0.,1.));
}
@compute @workgroup_size(N)
fn rods(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32){
 let gid=group.y*s.dispatch.x+group.x;
 if gid>=s.info.x{return;}
 let index=gid*N+i;let j=index+gid+1u;
 let e=element[index];let l=e.root_l.w;let h=s.air.w;
 let pin=rotate(normalize(mix(s.old_q,s.new_q,s.ramp.y)),e.root_l.xyz)+s.ramp.y*s.delta.xyz;
 let initial=state[j];let left=state[j-1u];
 let x=initial.p.xyz;let v=initial.velocity.xyz;
 let t=unit(x-left.p.xyz,vec3f(0,0,-1));
 let vel=(v+left.velocity.xyz)*0.5;
 var tau=0.;var exchange=vec3f(0.);
 if s.flags.w!=0u{
  let point=(x+left.p.xyz)*0.5;let st=stencil(point);
  if st.key.x<32768u{
   for(var k=0u;k<4u;k++){
    let key=st.key[k];let weight=st.w[k];
    let count=atomicLoad(&grid[key].mass);
    if count>0 && (atomicLoad(&grid[key].first)!=s.info.x-gid||atomicLoad(&grid[key].last)!=gid+1u){
     let mean=vec3f(f32(atomicLoad(&grid[key].x)),f32(atomicLoad(&grid[key].y)),f32(atomicLoad(&grid[key].z)))/f32(count);
     exchange+=weight*s.grid.z*(mean-vel);
     let depth=f32(atomicLoad(&grid[key].area))*s.grid.w;
     tau+=weight*depth;
     let cell=vec3f(f32(key%32u),f32((key/32u)%32u),f32(key/1024u))-vec3f(15.5);
     let radial=point-s.delta.xyz*s.ramp.x-cell*s.grid.x;
     exchange+=h*weight*s.load.w*max(0.,depth-s.surface.w)*radial;
    }
   }
  }
 }
 let chi=s.drag.z*select(1.,(1.-exp(-tau))/max(1e-6,tau),tau>0.0001);
 let air=exchange+resistance(t,s.air.xyz-vel,chi);
 velocity[i]=vec4f(air,l);
 let spin=normalize(mix(s.old_q,s.new_q,s.ramp.y));
 curvature[i]=vec4f(select(rotate(left.director,e.kappa.xyz),rotate(spin,e.hinge.xyz),i==0u),0.);
 workgroupBarrier();
 let next=select(vec4f(0.),velocity[min(i+1u,N-1u)],i+1u<N);
 let dv=(l*air+next.w*next.xyz)/(l+next.w);
 let force=select(vec3f(0.),s.load.xyz*e.physical.y,i+1u==N);
 let free=x+h*((v+dv)*s.drag.w+h*(s.gravity.xyz+force));
 position[i]=vec4f(free-pin,0.);
 workgroupBarrier();
 // All nodes, including the moving last one, participate in the implicit
 // curvature block. Rows are stored transposed for coalesced lane reads.
 var q=vec3f(0.);
 for(var k=0u;k<N;k++){
   let ab=response[gid*N*N+k*N+i];
   q+=ab.x*position[k].xyz+ab.y*curvature[k].xyz;
 }
 q+=pin;
 let w=e.physical.x;let alpha=e.physical.w;
 var lambda=0.;var touch=Touch(1e4,vec3f(0.),vec3f(0.));var normal_step=0.;
 let a=max(1u,i)-1u;let b=min(N-1u,i+1u);

 var traction=vec3f(0.);
 workgroupBarrier();
 for(var iteration=0u;iteration<s.info.y;iteration++){
   let test=closest(q);
   if test.gap<0.{
    // Coulomb projection in the local frame of the moving surface.
    // The position correction enforces sticking without accumulating creep.
    let relative=tangent(q-x-h*test.v,test.n);
    let magnitude=length(relative);
    let slide=select(min(1.,-test.gap*s.slip.z/max(magnitude,1e-15)),1.,magnitude<=-test.gap*s.slip.y);
    let correction=-test.gap*test.n-slide*relative;
    q+=correction;traction+=correction;normal_step-=test.gap;touch=test;
   }
   let n=select(vec3f(0.),test.n,test.gap<=1e-7);
   normal[i]=vec4f(n,0.);
   position[i]=vec4f(q,w);
   workgroupBarrier();
   let prev=select(position[a],vec4f(pin,0.),i==0u);
   let edge=q-prev.xyz;
   let axis=unit(edge,t);
   tangent_w[i]=vec4f(axis,0.);
   workgroupBarrier();
   let local=tangent(axis,n)*w;
   let lower=tangent(axis,normal[a].xyz)*prev.w;
   let center=dot(axis,local+lower)+alpha;
   let coeff=vec4f(-dot(lower,tangent_w[a].xyz),max(1e-6,center),select(0.,-dot(local,tangent_w[b].xyz),i+1u<N),l-length(edge)-alpha*lambda);
   let dl=solve(i,coeff);
   lambda+=dl;
   tangent_w[i]=vec4f(axis*dl,0.);
   workgroupBarrier();
   let difference=axis*dl-select(vec3f(0.),tangent_w[b].xyz,i+1u<N);
   q+=w*tangent(difference,n);
   normal_step+=max(0.,-dot(w*difference,n));

   traction-=n*dot(w*difference,n);
   workgroupBarrier();
 }
 position[i]=vec4f(q,w);
 workgroupBarrier();
 let lead=select(position[a].xyz,pin,i==0u);
 let gap=closest(q).gap;
 let final_direction=unit(q-lead,t);
 let residual=abs(length(q-lead)-l+alpha*lambda)/l;
 let error=abs(length(q-lead)/l-1.);
 var new_v=(q-x)/h;
 if normal_step>0.{
   let u=new_v-touch.v;let un=dot(u,touch.n);
   new_v-=min(0.,un)*touch.n;
 }
 var breach=max(0.,-gap);
 // Conservative swept edge/sphere bound: use the actual previous SUBSTEP.
 // If the middle of a moving edge cannot be certified, fail the step.
 for(var k=0u;k<s.info.z;k++){
  let c0=mix(spheres[2u*k],spheres[2u*k+1u],s.ramp.x);
  let c1=mix(spheres[2u*k],spheres[2u*k+1u],s.ramp.y);
  let r=c1.w+s.slip.w;
  let u=left.p.xyz-c0.xyz;let z=x-c0.xyz;
  let m=lead-c1.xyz;let y=q-c1.xyz;
  let move2=max(dot(m-u,m-u),dot(y-z,y-z));
  var prev_d=edge_dist(u,z);let final_d=edge_dist(m,y);
  if min(prev_d,final_d)*min(prev_d,final_d)<r*r+0.25*move2{
    for(var h0=1u;h0<=16u;h0++){
     let f=f32(h0)/16.;
     let next_d=edge_dist(mix(u,m,f),mix(z,y,f));
     let low=min(prev_d,next_d);
     if low*low<r*r+move2/1024.{breach=max(breach,0.001);}
     prev_d=next_d;
    }
  }
 }
 if s.flags.w!=0u && atomicLoad(&grid[0].bad)!=0u{breach=1.;}
 let base=gid*(N+3u);
 normal[i]=vec4f(error,residual,breach,length(new_v));
 let shift=select(vec3f(0.),s.delta.xyz,s.ramp.y>=1.);
 // Boundary balance: subtract applied loads, moving-surface impulses,
 // and air exchange from the change of linear momentum. The root carries
 // its half-element of prescribed mass. The reduction also includes the
 // reaction transmitted through the coupled bending block.
 var balance=(q-free-traction)*(s.gravity.w/(w*h*h));
 if i==0u{
  let u0=(pin-left.p.xyz)/h;
  balance+=s.load_axis.x*l*((u0-left.velocity.xyz)/h-s.gravity.xyz);
 }
 velocity[i]=vec4f(balance,select(0.,1.,normal_step>0.));
 workgroupBarrier();
 for(var jump=N/2u;jump>0u;jump/=2u){
  if i<jump{velocity[i]+=velocity[i+jump];normal[i]=max(normal[i],normal[i+jump]);}
  workgroupBarrier();
 }
 storageBarrier();
 state[j]=Particle(vec4f(q-shift,lambda),vec4f(new_v,normal_step),swing(initial.director,final_direction));
 result[base+i+1u]=vec4f(q-shift,0.);
 if i==0u{
  let rv=(pin-left.p.xyz)/h;
  state[j-1u]=Particle(vec4f(pin-shift,0.),vec4f(rv,0.),spin);
  let accumulated=select(result[base].w,0.,s.info.w==0u);
  result[base]=vec4f(pin-shift,accumulated+velocity[0].w);
  result[base+N+1u]=max(normal[0],select(result[base+N+1u],vec4f(0.),s.info.w==0u));
  result[base+N+2u]=vec4f(velocity[0].xyz,0.);
 }
}
