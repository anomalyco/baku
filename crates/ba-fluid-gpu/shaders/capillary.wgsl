// An independent damped gravity-capillary sheet. The wave is never fed
// into the finite-volume bulk height or momentum. All lengths are metres.
struct Sheet {
  dims: vec4<u32>,             // nx, ny, film mode, number of wave substeps
  grid: vec4<f32>,             // origin xy, pitch xy
  physics: vec4<f32>,          // gravity, sigma/rho, effective depth, damping
  time: vec4<f32>,             // wave dt, bulk dt, time back from pose, wake coupling
  body: vec4<f32>,             // centre in chart coordinates, cos and sin
  tool: vec4<f32>,             // half extents, bottom relative to bed, omega
  motion: vec4<f32>,           // linear velocity.xy, enabled, vertical velocity
  kick: vec4<f32>,             // deposits pending, twice kinematic viscosity
};
@group(0) @binding(0) var<uniform> params: Sheet;
@group(0) @binding(1) var<storage,read_write> bulk: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> wave_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> wave_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> lap: array<f32>;
@group(0) @binding(5) var<storage,read> bed: array<f32>;
@group(0) @binding(6) var<storage,read_write> forcing: array<vec4<f32>>;

@group(0) @binding(7) var<storage,read_write> residual: array<f32>;

// Read-only view of the SWE StepClock after sw_tick. The frame's end
// pose is fixed; remaining is precisely the time back from that pose.
struct BulkClock { fastest:u32, remaining:f32, dt:f32, peak_cfl:f32, steps:u32 };
@group(0) @binding(8) var<storage,read> bulk_clock: BulkClock;

fn adaptive_driver()->bool{
  return params.dims.z==0u && params.motion.z>0.;
}

fn neighbours(i:u32) -> vec4<u32> {
  let n=params.dims.x;
  let x=i%n;
  return vec4<u32>(select(i-1u,i,x==0u),select(i+1u,i,x+1u==n),
                   select(i-n,i,i<n),select(i+n,i,i+n>=params.dims.y*n));
}
fn laplacian(f:f32, adjacent:vec4<f32>) -> f32 {
  let h=params.grid.zw;
  return (adjacent.x-2.0*f+adjacent.y)/(h.x*h.x)
       + (adjacent.z-2.0*f+adjacent.w)/(h.y*h.y);
}

// Inverse rigid motion at t seconds before the keyed end pose.
fn contact(p:vec2<f32>, t:f32, pitch:f32) -> f32 {
  let q=p-params.body.xy+t*params.motion.xy;
  let a=t*params.tool.w;
  let u=cos(a)*params.body.zw+sin(a)*vec2<f32>(params.body.w,-params.body.z);
  let local=vec2<f32>(dot(q,u),dot(q,vec2<f32>(-u.y,u.x)));
  // Small continuous edge variation in blade space, fixed across frames.
  let along=select(local.x,local.y,params.tool.y>params.tool.x)/(9.*pitch);
  let k=floor(along)+vec2<f32>(0.,1.);
  let noise=fract(sin(k*12.9898)*43758.5453);
  let jitter=(mix(noise.x,noise.y,smoothstep(0.,1.,fract(along)))-0.5)*0.32*pitch;
  let r=vec2<f32>(3.6*pitch);
  let cover=smoothstep(-r,r,params.tool.xy+vec2<f32>(jitter)-abs(local));
  return cover.x*cover.y;
}

@compute @workgroup_size(128)
fn drive_sheet(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) groups:vec3<u32>) {
  let i=gid.x+gid.y*128u*groups.x;
  if(i>=arrayLength(&bulk)){return;}
  let loc=vec2<u32>(i%params.dims.x,i/params.dims.x);
  let p=params.grid.xy+(vec2<f32>(loc)+vec2<f32>(0.5))*params.grid.zw;
  var impulse=0.0;
  // The pre-clock pass deposits once, before measuring the CFL. Each
  // subsequent sweep sees the actual interval selected by the solver.
  if(params.kick.x>0.0 && (!adaptive_driver() || bulk_clock.steps==0u)) {
    let deposit=forcing[i].xy;
    // Retain additions below the local ULP; transfer only representable
    // thickness. A pending negative correction never drains a dry column.
    let old_depth=bulk[i].x;
    let incoming=deposit.x+residual[i];
    let next_depth=max(old_depth+incoming,0.);
    let added=next_depth-old_depth;
    residual[i]=select(incoming-added,incoming,next_depth==old_depth);
    bulk[i].x=next_depth;
    if(deposit.x>0.0 && params.dims.z!=0u){bulk[i].w=1.0;}
    impulse=deposit.y;
  }
  // A keyed box sweeps a finite footprint, not an infinite line. Force
  // is nonzero only where the lower face intersects this column of fluid.
  var drive=vec4<f32>(0.);
  if(params.motion.z>0.0 && bulk[i].x>0. && (!adaptive_driver() || bulk_clock.dt>0.)) {
    let pitch=max(params.grid.z,params.grid.w);
    let dt=select(params.time.y,bulk_clock.dt,adaptive_driver());
    let t=select(params.time.z,bulk_clock.remaining,adaptive_driver());
    let mid=t+0.5*dt;
    let q=p-params.body.xy+mid*params.motion.xy;
    let velocity=params.motion.xy+params.tool.w*vec2<f32>(-q.y,q.x);
    let depth=max(bulk[i].x-max(0.,params.tool.z-mid*params.motion.w-bed[i]),0.);
    let immersed=smoothstep(0.,max(0.001,bulk[i].x),depth);
    // Integral of the moving profile's normal flux is exactly the
    // difference in coverage. Opposing edges cancel without a sign
    // discontinuity at the centre. Average pressure over the same sweep.
    let start=contact(p,t+dt,pitch);
    let end=contact(p,t,pitch);
    let cover=(start+4.*contact(p,mid,pitch)+end)/6.;
    impulse+=params.time.w*immersed*(end-start)*(4.8*pitch);
    drive=vec4<f32>(velocity*immersed,depth*cover,cover*immersed);
  }
  forcing[i]=drive;
  wave_in[i].y+=impulse;
}

@compute @workgroup_size(128)
fn sheet_laplacian(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) groups:vec3<u32>){
  let i=gid.x+gid.y*128u*groups.x;
  if(i>=arrayLength(&bulk)){return;}
  let j=neighbours(i);
  let f=wave_in[i].x;
  lap[i]=laplacian(f,vec4<f32>(wave_in[j.x].x,wave_in[j.y].x,wave_in[j.z].x,wave_in[j.w].x));
}

// Symplectic Euler for eta'' = gH Lap(eta) - (sigma/rho)H Lap²(eta).
// Two passes make both derivatives read one immutable time level.
@compute @workgroup_size(128)
fn step_sheet(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) groups:vec3<u32>){
  let i=gid.x+gid.y*128u*groups.x;
  if(i>=arrayLength(&bulk)){return;}
  let depth=max(bulk[i].x,0.);
  let old=wave_in[i];
  let j=neighbours(i);
  let bend=laplacian(lap[i],vec4<f32>(lap[j.x],lap[j.y],lap[j.z],lap[j.w]));
  let h=min(depth,params.physics.z);
  let dt=select(params.time.x,bulk_clock.dt/f32(params.dims.w),adaptive_driver());
  // Batched dispatches beyond the end of the frame still ping-pong.
  if(dt==0.){wave_out[i]=old;return;}
  // The short-wave viscous term damps sub-texel chatter preferentially.
  // Bound its contribution by the explicit diffusion stability interval.
  let v_lap=laplacian(old.y,vec4<f32>(wave_in[j.x].y,wave_in[j.y].y,wave_in[j.z].y,wave_in[j.w].y));
  let k=4.*dot(1./params.grid.zw,1./params.grid.zw);
  // Mixing-length diffusivity only in the moving contact layer.
  let f=forcing[i];
  let shear=0.12*min(params.grid.z,params.grid.w)*length(f.xy)*f.w;
  let accel=h*(params.physics.x*lap[i]-params.physics.y*bend)+min(params.kick.y+shear,0.3/(dt*k))*v_lap;
  let edge=smoothstep(0.00001,0.0004,depth);
  let rate=(old.y+dt*accel)*exp(-dt*(params.physics.w+40.*(1.-edge)))*edge;
  let limit=0.45*h;
  // Relax the zero-frequency mode left by asymmetric wake forcing.
  let eta=clamp(old.x*exp(-dt*params.physics.w*0.38)+dt*rate,-limit,limit)*edge;
  let crest=smoothstep(0.03,0.19,abs(rate))*smoothstep(0.,0.0005,eta);
  wave_out[i]=vec4<f32>(eta,rate,max(crest,old.z*exp(-dt*4.)),bed[i]);
}
