// =============================================================================
// shallow_water.wgsl (V2 — 2D GPU Conservative Shallow-Water Wave & Wake Solver)
//
// Standalone WGSL 1.0 compute shader (Vulkan / Metal / DX12 portable).
// Solves conservative 2D Saint-Venant equations with well-balanced Local
// Lax-Friedrichs (Rusanov) finite-volume flux for lakes, swamps, and pools:
//   dH/dt + div(q) = S_H
//   dq/dt + div(q (x) q / H + 0.5 * g * H^2 * I) = -g * H * grad(b) - drag * q + I_hit
//
// State vec4<f32>: (H = water depth >= 0, qx = H*ux, qy = H*uy, bathy_b)
// Free-surface height: eta = H + bathy_b
//
// Entry points (@workgroup_size(128)):
//   1) sw_step_flux    - conservative Rusanov finite-volume update state_a -> state_b
//   2) sw_apply_impact - adds localized splash/wake cavity + rim + radial momentum
// =============================================================================

struct ShallowWaterParams {
  dims: vec4<u32>,          // nx, ny, flags (bit0=sponge_border), pad
  origin_dx_dy: vec4<f32>,  // origin_x, origin_y, dx, dy
  phys: vec4<f32>,          // gravity, dt, drag_rate, sponge_strength
  impact_pos: vec4<f32>,    // impact_x, impact_y, radius, depth_delta
  impact_mom: vec4<f32>,    // mom_x, mom_y, radial_speed, active_flag
};

@group(0) @binding(0) var<uniform> params: ShallowWaterParams;
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;

const H_DRY: f32 = 1e-7;
const MAX_VEL: f32 = 25.0;

fn idx2(x: u32, y: u32, nx: u32) -> u32 {
  return x + y * nx;
}

struct SwFlux {
  fh: f32,
  fqx: f32,
  fqy: f32,
};

// Audusse hydrostatic reconstruction at the higher bed. Retain the
// original velocities, not the original momenta, in the cut columns.
// The side pressure correction is g/2*(h_cell²-h_side²); the h_cell²
// terms cancel between opposite faces. Factor the remaining difference
// of squares so resting water has exactly zero pressure residual.
fn rusanov_flux(l:vec4<f32>, r:vec4<f32>, g:f32, axis:u32, side:f32) -> SwFlux {
  let sill=max(l.w,r.w);
  let hl=max(l.x+(l.w-sill),0.);
  let hr=max(r.x+(r.w-sill),0.);
  let vl=clamp(l.yz/max(l.x,H_DRY),vec2<f32>(-MAX_VEL),vec2<f32>(MAX_VEL));
  let vr=clamp(r.yz/max(r.x,H_DRY),vec2<f32>(-MAX_VEL),vec2<f32>(MAX_VEL));
  let ul=vl[axis];
  let ur=vr[axis];
  let speed=max(abs(ul)+sqrt(g*hl),abs(ur)+sqrt(g*hr));
  let a=0.5*hl*(ul+speed);
  let b=0.5*hr*(ur-speed);
  let pressure=side*0.25*g*(hr-hl)*(hr+hl);
  let normal=select(vec2<f32>(1.,0.),vec2<f32>(0.,1.),axis==1u);
  // The frame CFL estimate predates rain/impact injection. Limit the
  // shared flux to <1/4 of the donor column per face even on that step.
  let mass=a+b;
  let budget=0.249*params.origin_dx_dy[axis+2u]/params.phys.y;
  let limited=clamp(mass,-budget*r.x,budget*l.x);
  let scale=select(1.,abs(limited)/max(abs(mass),1e-30),limited!=mass);
  let q=(a*vl+b*vr)*scale+normal*pressure;
  return SwFlux(limited,q.x,q.y);
}
@compute @workgroup_size(128)
fn sw_step_flux(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let nx = params.dims.x;
  let ny = params.dims.y;
  let total = nx * ny;
  let id = gid.x + gid.y * (nwg.x * 128u);
  if (id >= total) { return; }

  let x = id % nx;
  let y = id / nx;
  let dx = max(params.origin_dx_dy.z, 1e-6);
  let dy = max(params.origin_dx_dy.w, 1e-6);
  let g = params.phys.x;
  let dt = max(params.phys.y, 0.0);
  let drag = max(params.phys.z, 0.0);

  let sC = state_a[id];
  // Reflective ghost states at outer boundary (conserves total lake volume)
  let sL = select(vec4<f32>(sC.x, -sC.y, sC.z, sC.w), state_a[idx2(x - 1u, y, nx)], x > 0u);
  let sR = select(vec4<f32>(sC.x, -sC.y, sC.z, sC.w), state_a[idx2(x + 1u, y, nx)], x + 1u < nx);
  let sD = select(vec4<f32>(sC.x, sC.y, -sC.z, sC.w), state_a[idx2(x, y - 1u, nx)], y > 0u);
  let sU = select(vec4<f32>(sC.x, sC.y, -sC.z, sC.w), state_a[idx2(x, y + 1u, nx)], y + 1u < ny);

  let fxL = rusanov_flux(sL, sC, g, 0u, -1.);
  let fxR = rusanov_flux(sC, sR, g, 0u, 1.);
  let fyD = rusanov_flux(sD, sC, g, 1u, -1.);
  let fyU = rusanov_flux(sC, sU, g, 1u, 1.);

  let h_new = max(sC.x - dt * ((fxR.fh - fxL.fh) / dx + (fyU.fh - fyD.fh) / dy), 0.0);

  var qx_new = sC.y - dt * ((fxR.fqx - fxL.fqx) / dx + (fyU.fqx - fyD.fqx) / dy);
  var qy_new = sC.z - dt * ((fxR.fqy - fxL.fqy) / dx + (fyU.fqy - fyD.fqy) / dy);

  // Viscous / bottom friction + optional absorbing sponge border
  var damp = drag;
  if ((params.dims.z & 1u) != 0u) {
    let margin = 6u;
    let d_edge = min(min(x, nx - 1u - x), min(y, ny - 1u - y));
    if (d_edge < margin) {
      let t = f32(margin - d_edge) / f32(margin);
      damp = damp + params.phys.w * t * t;
    }
  }
  let decay = exp(-damp * dt);
  qx_new = qx_new * decay;
  qy_new = qy_new * decay;

  // Semi-implicit Manning drag: freeze |u*| and solve for q^(n+1).
  let cf=params.impact_mom.x;
  if (cf>0. && h_new>H_DRY) {
    let speed=length(vec2<f32>(qx_new,qy_new))/h_new;
    let resistance=1.+dt*cf*speed/pow(h_new,4./3.);
    qx_new/=resistance;
    qy_new/=resistance;
  }
  if (h_new <= H_DRY) {
    qx_new = 0.0;
    qy_new = 0.0;
  }

  state_b[id] = vec4<f32>(h_new, qx_new, qy_new, sC.w);
}

// -----------------------------------------------------------------------------
// 2) sw_apply_impact: Zero-net-volume cavity+rim wave impulse + wake momentum
// -----------------------------------------------------------------------------
@compute @workgroup_size(128)
fn sw_apply_impact(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  if (params.impact_mom.w < 0.5) { return; }

  let nx = params.dims.x;
  let ny = params.dims.y;
  let total = nx * ny;
  let id = gid.x + gid.y * (nwg.x * 128u);
  if (id >= total) { return; }

  let x = id % nx;
  let y = id / nx;
  let dx = max(params.origin_dx_dy.z, 1e-6);
  let dy = max(params.origin_dx_dy.w, 1e-6);
  let wx = params.origin_dx_dy.x + (f32(x) + 0.5) * dx;
  let wy = params.origin_dx_dy.y + (f32(y) + 0.5) * dy;

  let r = max(params.impact_pos.z, dx);
  let rx = wx - params.impact_pos.x;
  let ry = wy - params.impact_pos.y;
  let d2 = (rx * rx + ry * ry) / (r * r);
  if (d2 > 9.0) { return; }

  // Mexican-hat profile (integral over R^2 == 0 -> exact zero-net-volume cavity + raised rim!)
  let e = exp(-d2);
  let hat = (1.0 - d2) * e;
  var st = state_a[id];
  st.x = max(st.x - params.impact_pos.w * hat, 0.0);

  let dist = max(sqrt(rx * rx + ry * ry), 1e-5);
  let rad_u = (rx / dist) * params.impact_mom.z * e;
  let rad_v = (ry / dist) * params.impact_mom.z * e;
  st.y = st.y + st.x * (params.impact_mom.x * e + rad_u);
  st.z = st.z + st.x * (params.impact_mom.y * e + rad_v);
  state_a[id] = st;
}
// Optional resolved film mode. s.yz are shared +x/+y face discharges.
// The pressure head h+b is well balanced over a non-flat floor; there is
// no Rusanov diffusion of h across a pinned contact line or a dry sill.
@group(0) @binding(3) var<storage,read> forcing:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> predicted:array<vec2<f32>>;

fn discharge(i:u32,j:u32,a:u32,d:f32)->f32{
  let p=state_a[i];
  let q=state_a[j];
  if(max(p.x,q.x)<1e-9){return 0.;}
  let dt=params.phys.y;
  let g=params.phys.x;
  let left=p.w+p.x;
  let right=q.w+q.x;
  let sill=max(p.w,q.w);
  // Keep one face depth for inertia and acceleration. Repeatedly
  // converting flux through a cell average and back through the deeper
  // donor amplifies steep slopes and excites a grid-scale checkerboard.
  let h=0.5*(max(left-sill,0.)+max(right-sill,0.));
  if(h<1e-8){return 0.;}
  let f=forcing[i];
  let b=forcing[j];
  // Dissipate the two-cell momentum mode without diffusing depth
  // (which would creep across stationary, pinned contact lines).
  let k=select(1u,params.dims.x,a==1u);
  let u0=p[a+1u]/max(h,1e-6);
  let courant=(abs(u0)+sqrt(g*h))*dt/d;
  let shear=0.06*d*(f.w*length(f.xy)+b.w*length(b.xy));
  let visc=min(0.22,(params.impact_pos.z+shear)*dt/(d*d)+0.17*courant);
  var curvature=0.;
  if(select(i%params.dims.x>0u,i>=k,a==1u)){curvature+=state_a[i-k][a+1u]-p[a+1u];}
  if(select(j%params.dims.x+1u<params.dims.x,j+k<arrayLength(&state_a),a==1u)){
    curvature+=q[a+1u]-p[a+1u];
  }
  let velocity=(p[a+1u]+visc*curvature)/max(h,1e-6);
  let grad=(max(right-sill,0.)-max(left-sill,0.)+0.58*(b.z-f.z))/d;
  let grip=clamp(0.5*(b.w+f.w)*52.*dt,0.,1.);
  let u=mix(velocity*exp(-params.phys.z*dt)-dt*g*grad,0.5*(f[a]+b[a]),grip);
  let donor=select(q.x,p.x,u>=0.);
  let receiver=select(p.x,q.x,u>=0.);
  if(donor<=0.){return 0.;}
  let channel=smoothstep(0.0001,0.0015,params.impact_pos.y-max(p.w,q.w));
  // Bingham contact yield: rough dry plateaus pin first. Recessed,
  // pre-wet channels have lower advancing resistance and greater depth.
  let threshold=params.impact_pos.x*mix(1.,0.065,channel)*
                (1.-smoothstep(0.0001,0.002,receiver));
  let mobile=max(0.,abs(u)-dt*threshold/max(donor,1e-6));
  let drag=1.+dt*params.impact_mom.x*mobile/pow(h,4./3.);
  let flux=mobile*h/drag;
  return sign(u)*min(flux,0.24*d*donor/dt);
}
@compute @workgroup_size(128)
fn sw_predict_film(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  let nx=params.dims.x;
  if(i>=nx*params.dims.y){return;}
  var f=vec2<f32>(0.);
  if(i%nx+1u<nx){f.x=discharge(i,i+1u,0u,params.origin_dx_dy.z);}
  if(i/nx+1u<params.dims.y){f.y=discharge(i,i+nx,1u,params.origin_dx_dy.w);}
  predicted[i]=f;
}
@compute @workgroup_size(128)
fn sw_integrate_film(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  let nx=params.dims.x;
  if(i>=nx*params.dims.y){return;}
  var inward=vec2<f32>(0.);
  if(i%nx>0u){inward.x=predicted[i-1u].x;}
  if(i>=nx){inward.y=predicted[i-nx].y;}
  let old=state_a[i];
  let f=predicted[i];
  let dh=dot(inward-f,vec2<f32>(params.phys.y)/params.origin_dx_dy.zw);
  state_b[i]=vec4<f32>(max(old.x+dh,0.),f,old.w);
}
