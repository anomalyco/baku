// Finite-volume Saint-Venant solver. Columns are (h, qx, qy, b) with
// the elevation datum removed. One writer per oriented face and per cell.
struct ShallowWaterParams {
  dims: vec4<u32>,          // nx, ny, sponge, transport (0 LLF, 1 contact, 2 head pool)
  origin_dx_dy: vec4<f32>,
  phys: vec4<f32>,          // gravity, maximum dt, linear drag, sponge
  film: vec4<f32>,          // yield/rho, datum, viscosity/rho, Manning g*n²
};
struct Clock {
  fastest: atomic<u32>,
  remaining: f32,
  dt: f32,
  peak_cfl: f32,
  steps: u32,
};
struct Faces { x: vec4<f32>, y: vec4<f32> };
@group(0) @binding(0) var<uniform> params: ShallowWaterParams;
@group(0) @binding(1) var<storage,read_write> state_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> state_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> forcing: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> faces: array<Faces>;
@group(0) @binding(5) var<storage,read_write> drain: array<f32>;
@group(0) @binding(6) var<storage,read_write> clock: Clock;
// Per-cell auxiliary fields: x = sink rate (<0 instant, 0 none, >0 m/s),
// y = cumulative discharge magnitude sum(h * |u| * dt) [m^2],
// z = cumulative drained depth [m], w = reserved.
@group(0) @binding(7) var<storage,read_write> accum_sink: array<vec4<f32>>;
const H_DRY: f32 = 1e-7;

fn velocity(s:vec4<f32>)->vec2<f32>{
  return select(vec2<f32>(0.),s.yz/max(s.x,H_DRY),s.x>H_DRY);
}

// Reduce after deposition and before EVERY step. Positive float bits sort
// as unsigned integers. Only one global atomic per workgroup.
var<workgroup> local_max: atomic<u32>;
@compute @workgroup_size(128)
fn sw_measure(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(local_invocation_index) lane:u32){
  let i=gid.x;
  if(i<arrayLength(&state_a)){
    let s=state_a[i];
    var v=velocity(s);
    // Local inertia has no advective characteristic.
    if(params.dims.w!=0u){v=vec2<f32>(0.);}
    let speed=length(v)+sqrt(params.phys.x*s.x);
    atomicMax(&local_max,bitcast<u32>(speed));
  }
  workgroupBarrier();
  if(lane==0u){atomicMax(&clock.fastest,atomicLoad(&local_max));}
}

@compute @workgroup_size(1)
fn sw_tick(){
  let speed=bitcast<f32>(atomicExchange(&clock.fastest,0u));
  let pitch=min(params.origin_dx_dy.z,params.origin_dx_dy.w);
  let dt=min(clock.remaining,min(params.phys.y,0.34*pitch/max(speed,1e-12)));
  clock.dt=dt;
  clock.remaining=max(0.,clock.remaining-dt);
  if(dt>0.){
    clock.peak_cfl=max(clock.peak_cfl,speed*dt/pitch);
    clock.steps+=1u;
  }
}

// Scalar minmod: a continuous incline exists only where bed differences
// agree. A curb discontinuity remains a hydrostatic sill.
fn minmod(a:f32,b:f32)->f32{
  return select(0.,sign(a)*min(abs(a),abs(b)),a*b>0.);
}

// LLF flux at the shared face. xyz = mass and advective momenta, w =
// side-dependent pressure residual. On a smooth wetted grade, reconstruct
// the common part of bed and eta continuously through the face. Integrate
// its tangential gravity source on the two half-cells. At rest this part
// vanishes, including across a dry bank. Apply Audusse reconstruction to
// the remaining step, with g/2 h_cell² cancelled between opposite faces.
fn face(i:u32, axis:u32, k:u32, x:u32, n:u32, d:f32)->vec4<f32>{
  let l=state_a[i];
  if(x+1u==n){
    let v=velocity(l)[axis];
    return vec4<f32>(0.,0.,0.,l.x*v*(v+abs(v)+sqrt(params.phys.x*l.x)));
  }
  let r=state_a[i+k];
  let dz=r.w-l.w;
  var incline=0.;
  if(min(l.x,r.x)>H_DRY){
    incline=minmod(dz,(r.x-l.x)+dz);
    if(x>0u){incline=minmod(incline,l.w-state_a[i-k].w);}
    if(x+2u<n){incline=minmod(incline,state_a[i+2u*k].w-r.w);}
  }
  let step_z=dz-incline;
  let hl=max(l.x-max(0.,step_z),0.);
  let hr=max(r.x+min(0.,step_z),0.);
  let vl=velocity(l);
  let vr=velocity(r);
  let g=params.phys.x;
  let speed=max(abs(vl[axis])+sqrt(g*hl),abs(vr[axis])+sqrt(g*hr));
  let a=0.5*hl*(vl[axis]+speed);
  let b=0.5*hr*(vr[axis]-speed);
  // Project gravity onto the full bed tangent plane. Transverse
  // differences are centred on the face, one-sided at grid boundaries.
  var projected=incline;
  if(incline!=0.){
    let nx=params.dims.x;
    let stride=select(nx,1u,axis==1u);
    let coord=select(i/nx,i%nx,axis==1u);
    let width=select(params.dims.y,nx,axis==1u);
    let lo=select(i,i-stride,coord>0u);
    let hi=select(i,i+stride,coord+1u<width);
    let span=select(1.,2.,coord>0u && coord+1u<width);
    let across=0.5*((state_a[hi].w-state_a[lo].w)+(state_a[hi+k].w-state_a[lo+k].w));
    let gradient=vec2<f32>(dz/d,across/(span*params.origin_dx_dy[3u-axis]));
    projected=incline/(1.+dot(gradient,gradient));
  }
  let pressure=0.25*g*(hl+hr)*((hr-hl)+projected);

  return vec4<f32>(a+b,a*vl+b*vr,pressure);
}

@compute @workgroup_size(128)
fn sw_faces(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  if(i>=arrayLength(&state_a)){return;}
  let nx=params.dims.x;
  faces[i].x=face(i,0u,1u,i%nx,nx,params.origin_dx_dy.z);
  faces[i].y=face(i,1u,nx,i/nx,params.dims.y,params.origin_dx_dy.w);
}

// Compute the donor draining time from ALL outgoing faces. A cell
// may spend its entire budget on one face. Both neighbours use the same
// factor, so even an under-resolved front cannot create or lose mass.
@compute @workgroup_size(128)
fn sw_drain(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  if(i>=arrayLength(&state_a)){return;}
  let n=params.dims.x;
  var outward=max(vec2<f32>(faces[i].x.x,faces[i].y.x),vec2<f32>(0.));
  if(i%n>0u){outward.x+=max(-faces[i-1u].x.x,0.);}
  if(i>=n){outward.y+=max(-faces[i-n].y.x,0.);}
  let loss=clock.dt*dot(outward,1./params.origin_dx_dy.zw);
  drain[i]=select(1.,state_a[i].x/max(loss,1e-30),loss>state_a[i].x);
}

fn limited(f:vec4<f32>,i:u32,k:u32)->vec4<f32>{
  var donor=i;
  if(f.x<0.){donor=i+k;}
  return vec4<f32>(f.xyz*drain[donor],f.w);
}
fn wall(h:f32,v:f32)->vec4<f32>{
  return vec4<f32>(0.,0.,0.,h*v*(abs(v)+sqrt(params.phys.x*h)-v));
}

@compute @workgroup_size(128)
fn sw_step_flux(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  if(i>=arrayLength(&state_a)){return;}
  let nx=params.dims.x;
  let ny=params.dims.y;
  let x=i%nx;
  let y=i/nx;
  let c=state_a[i];
  let dt=clock.dt;
  if(dt==0.){state_b[i]=c;return;}
  let pitch=params.origin_dx_dy.zw;
  let r=limited(faces[i].x,i,1u);
  let u=limited(faces[i].y,i,nx);
  let v=velocity(c);
  var l=wall(c.x,v.x);
  var b=wall(c.x,v.y);
  if(x>0u){l=limited(faces[i-1u].x,i-1u,1u);}
  if(y>0u){b=limited(faces[i-nx].y,i-nx,nx);}
  let delta=dt*((r.xyz-l.xyz)/pitch.x+(u.xyz-b.xyz)/pitch.y);
  var h=max(c.x-delta.x,0.);
  var q=c.yz-delta.yz-dt*vec2<f32>(l.w+r.w,b.w+u.w)/pitch;
  var damp=params.phys.z;
  if(params.dims.z!=0u){
    let edge=min(min(x,nx-1u-x),min(y,ny-1u-y));
    let t=max(0.,1.-f32(edge)/6.);
    damp+=params.phys.w*t*t;
  }
  q*=exp(-damp*dt);
  if(h<=H_DRY){q=vec2<f32>(0.);}
  else if(params.film.w>0.){
    q/=1.+dt*params.film.w*length(q/h)/pow(h,4./3.);
  }
  var acc=accum_sink[i];
  if(h>H_DRY){
    acc.y+=length(q)*dt;
  }
  if(acc.x<0.){
    acc.z+=h;
    h=0.;
    q=vec2<f32>(0.);
  } else if(acc.x>0. && h>0.){
    let drained=min(h,acc.x*dt);
    let h_next=max(h-drained,0.);
    acc.z+=h-h_next;
    let keep=select(0.,h_next/max(h,H_DRY),h>H_DRY);
    h=h_next;
    q=select(vec2<f32>(0.),q*keep,h>H_DRY);
  }
  accum_sink[i]=acc;
  state_b[i]=vec4<f32>(h,q,c.w);
}

fn discharge(i:u32,j:u32,a:u32,d:f32)->vec2<f32>{
  let p=state_a[i];
  let q=state_a[j];
  if(max(p.x,q.x)<1e-9){return vec2<f32>(0.);}
  let dt=clock.dt;
  let g=params.phys.x;
  let left=p.w+p.x;
  let right=q.w+q.x;
  let sill=max(p.w,q.w);
  // Keep one face depth for inertia and acceleration. Repeatedly
  // converting flux through a cell average and back through the deeper
  // donor amplifies steep slopes and excites a grid-scale checkerboard.
  let h=0.5*(max(left-sill,0.)+max(right-sill,0.));
  if(h<1e-8){return vec2<f32>(0.);}
  let f=forcing[i];
  let b=forcing[j];
  // Dissipate the two-cell momentum mode without diffusing depth
  // (which would creep across stationary, pinned contact lines).
  let k=select(1u,params.dims.x,a==1u);
  let u0=p[a+1u]/max(h,1e-6);
  let courant=(abs(u0)+sqrt(g*h))*dt/d;
  let shear=0.06*d*(f.w*length(f.xy)+b.w*length(b.xy));
  let visc=min(0.22,(params.film.z+shear)*dt/(d*d)+0.17*courant);
  var curvature=0.;
  if(select(i%params.dims.x>0u,i>=k,a==1u)){curvature+=state_a[i-k][a+1u]-p[a+1u];}
  if(select(j%params.dims.x+1u<params.dims.x,j+k<arrayLength(&state_a),a==1u)){
    curvature+=q[a+1u]-p[a+1u];
  }
  let velocity=(p[a+1u]+visc*curvature)/max(h,1e-6);
  let slope=select(max(right-sill,0.)-max(left-sill,0.),right-left,params.dims.w==2u);
  let grad=(slope+0.58*(b.z-f.z))/d;
  let grip=clamp(0.5*(b.w+f.w)*52.*dt,0.,1.);
  let u=mix(velocity*exp(-params.phys.z*dt)-dt*g*grad,0.5*(f[a]+b[a]),grip);
  let donor=select(q.x,p.x,u>=0.);
  let receiver=select(p.x,q.x,u>=0.);
  if(donor<=0.){return vec2<f32>(0.);}
  let channel=smoothstep(0.0001,0.0015,params.film.y-max(p.w,q.w));
  // Bingham contact yield: rough dry plateaus pin first. Recessed,
  // pre-wet channels have lower advancing resistance and greater depth.
  let threshold=params.film.x*mix(1.,0.065,channel)*
                (1.-smoothstep(0.0001,0.002,receiver));
  let mobile=max(0.,abs(u)-dt*threshold/max(donor,1e-6));
  if(params.dims.w==2u){
    return vec2<f32>(sign(u)*min(mobile*h,0.24*d*donor/dt),1.);
  }
  return vec2<f32>(sign(u)*mobile,h);
}

// A prediction stores normal velocities and hydrostatically reconstructed
// depths for the east and north faces. For friction we also need the four
// transverse predictions around each face, so finish in a separate pass.
@compute @workgroup_size(128)
fn sw_predict_film(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  let nx=params.dims.x;
  if(i>=arrayLength(&state_a)){return;}
  var x=vec2<f32>(0.);
  var y=vec2<f32>(0.);
  if(clock.dt>0.){
    if(i%nx+1u<nx){x=discharge(i,i+1u,0u,params.origin_dx_dy.z);}
    if(i/nx+1u<params.dims.y){y=discharge(i,i+nx,1u,params.origin_dx_dy.w);}
  }
  state_b[i]=vec4<f32>(x.x,y.x,x.y,y.y);
}

fn contact_flux(i:u32,j:u32,axis:u32)->f32{
  let h=state_b[i][axis+2u];
  let normal=state_b[i][axis];
  if(h<=0. || normal==0.){return 0.;}
  var q=h*normal;
  if(params.film.w>0.){
    let n=params.dims.x;
    let k=select(n,1u,axis==1u);
    let cross_axis=1u-axis;
    let upper=state_b[i][cross_axis]+state_b[j][cross_axis];
    var lower=0.;
    if(select(i>=n,i%n>0u,axis==1u)){
      lower=state_b[i-k][cross_axis]+state_b[j-k][cross_axis];
    }
    let speed=length(vec2<f32>(normal,0.25*(upper+lower)));
    q/=1.+clock.dt*params.film.w*speed/pow(h,4./3.);
  }
  return q;
}

@compute @workgroup_size(128)
fn sw_contact_flux(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  if(i>=arrayLength(&state_a)){return;}
  let nx=params.dims.x;
  var f=vec2<f32>(0.);
  if(i%nx+1u<nx){f.x=contact_flux(i,i+1u,0u);}
  if(i/nx+1u<params.dims.y){f.y=contact_flux(i,i+nx,1u);}
  faces[i].x=vec4<f32>(f.x,0.,0.,0.);
  faces[i].y=vec4<f32>(f.y,0.,0.,0.);
}

@compute @workgroup_size(128)
fn sw_integrate_film(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  let nx=params.dims.x;
  if(i>=arrayLength(&state_a)){return;}
  let old=state_a[i];
  if(clock.dt==0.){state_b[i]=old;return;}
  var inward=vec2<f32>(0.);
  if(i%nx>0u){inward.x=limited(faces[i-1u].x,i-1u,1u).x;}
  if(i>=nx){inward.y=limited(faces[i-nx].y,i-nx,nx).x;}
  let f=vec2<f32>(limited(faces[i].x,i,1u).x,limited(faces[i].y,i,nx).x);
  let dh=dot(inward-f,vec2<f32>(clock.dt)/params.origin_dx_dy.zw);
  var h=max(old.x+dh,0.);
  var out_f=f;
  var acc=accum_sink[i];
  if(h>H_DRY){
    acc.y+=length(0.5*(inward+f))*clock.dt;
  }
  if(acc.x<0.){
    acc.z+=h;
    h=0.;
    out_f=vec2<f32>(0.);
  } else if(acc.x>0. && h>0.){
    let drained=min(h,acc.x*clock.dt);
    let h_next=max(h-drained,0.);
    acc.z+=h-h_next;
    let keep=select(0.,h_next/max(h,H_DRY),h>H_DRY);
    h=h_next;
    out_f=select(vec2<f32>(0.),out_f*keep,h>H_DRY);
  }
  accum_sink[i]=acc;
  state_b[i]=vec4<f32>(h,out_f,old.w);
}

// Host normalization uses the actual clipped cavity volume in f64. The
// donor scratch temporarily carries the exact post-impact thicknesses.
// For this dispatch only, film = centre.xy, radius, radial speed and
// phys.xy is the wake velocity.
@compute @workgroup_size(128)
fn sw_apply_impact(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  if(i>=arrayLength(&state_a)){return;}
  let nx=params.dims.x;
  let xy=vec2<f32>(f32(i%nx),f32(i/nx))+vec2<f32>(0.5);
  let d=params.origin_dx_dy.xy+xy*params.origin_dx_dy.zw-params.film.xy;
  let r2=dot(d,d)/(params.film.z*params.film.z);
  let impulse=select(0.,exp(-r2),r2<=9.);
  let v=params.phys.xy+params.film.w*d/max(length(d),1e-5);
  let old=state_a[i];
  let h=drain[i];
  let retained=min(1.,h/max(old.x,1e-30));
  state_a[i]=vec4<f32>(h,old.yz*retained+h*impulse*v,old.w);
}
