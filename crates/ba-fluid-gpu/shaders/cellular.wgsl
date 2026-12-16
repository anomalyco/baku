// Appended to whitewater.wgsl only for V6 foam. Positions and kernel
// lengths are in cells. The two snapshots never alias, even for a full
// bin. The pool itself stays fixed through all five Jacobi iterations.
@group(0) @binding(6) var<storage, read> frozen: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> solved: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> delta_lambda: array<f32>;

fn foam_slot(i: u32) -> bool {
  if (i >= u32(params.whitewater_cfg.w)) { return false; }
  let w = whitewater[i];
  return drop_live(w) && drop_kind(w) == 1.0;
}

fn foam_bin(c: vec3<u32>) -> u32 {
  let n = params.grid_dims.xyz;
  return 8u * (c.x + n.x * (c.y + n.y * c.z));
}

@compute @workgroup_size(128)
fn clear_foam_bins(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * 128u * ng.x;
  let n = params.grid_dims.xyz;
  if (i >= n.x * n.y * n.z) { return; }
  for (var j = 0u; j < 8u; j++) { atomicStore(&population[8u*i+j], 0u); }
}

@compute @workgroup_size(64)
fn bin_foam(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * 64u * ng.x;
  if (!foam_slot(i)) { return; }
  let n = params.grid_dims.xyz;
  let g = drop_cell(whitewater[i], n);
  solved[i] = vec4<f32>(g, 0.0);
  // Atomic insertion sort retains the seven highest distinct keys in
  // each cell independent of scheduling. Reversing the bits stratifies
  // the sample across slots. Carry the exact occupancy for dense rafts.
  let base = foam_bin(min(vec3<u32>(g), n-1u));
  atomicAdd(&population[base+7u], 1u);
  var key = reverseBits(i + 1u);
  for (var j = 0u; j < 7u; j++) {
    let prev = atomicMax(&population[base+j], key);
    if (prev == 0u) { break; }
    key = min(key, prev);
  }
}

fn foam_dt() -> f32 {
  return max(1e-6, params.gravity_dt.w * f32(params.bounds_flags.y >> 17u));
}

// One stable subset of the advected film carries virtual void centres.
// Angular noise: three octaves, roughness .3, frequency doubled each time.
fn void_pressure(j: u32, dir: vec3<f32>, normal: vec3<f32>, r: f32) -> f32 {
  let seed = hash32(j + 7919u);
  if ((seed & 31u) != 0u) { return 0.0; }
  let axis = select(vec3<f32>(1,0,0), vec3<f32>(0,1,0), abs(normal.x) > 0.8);
  let t = normalize(cross(normal, axis));
  let angle = 2.0 * atan2(dot(dir, t), dot(dir, cross(normal,t)))
            + 6.2831853 * f32(seed >> 16u) / 65536.0;
  let noise = sin(angle) + 0.3*sin(2.0*angle) + 0.09*sin(4.0*angle);
  let radius = 0.72 + 0.10 * noise;
  let u = max(0.0, 1.0 - r*r/(radius*radius));
  return 0.045 * u*u*u;
}

// In a resolved surface band, integrate on the local tangent disc. In
// thick froth where a sheet normal is ill-conditioned, use a 3D ball.
// The bound .02 per iteration keeps the original bins valid: h=.88
// plus five moves still fits one cell around the current query point.
fn foam_gather(i: u32, correcting: bool) -> vec4<f32> {
  let p = frozen[i];
  let s = interface_sample(p.xyz);
  let slope = length(s.xyz);
  let sheet = slope > 0.05 && s.w > 0.025 && s.w < 0.9;
  let normal = select(vec3<f32>(0.0), s.xyz / max(1e-6, slope), sheet);
  let h = 0.88;
  // Include self once. 3D Poly6 W(0)=315/(64*pi*h^3); dividing
  // by rho0 = N/(4*pi*h^3/3) gives 105/(16*N), not 105/(32*N).
  // In 2D W(0)=4/(pi*h^2). Both kernels integrate to one.
  let w0 = select(105.0/16.0, 4.0, sheet) / 20.0;
  let grad0 = select(60.0, 30.0, sheet) / (20.0*h);
  let radius_scale = radius_limit() * params.domain_max_inv_dx.w / 4095.0;
  let radius = f32(whitewater[i].z >> 20u) * radius_scale;
  var density = w0;
  var gradient = vec3<f32>(0.0);
  var grad_sq = 0.0;
  var correction = vec3<f32>(0.0);
  let n = params.grid_dims.xyz;
  let own = min(vec3<u32>(drop_cell(whitewater[i], n)), n-1u);
  let lo = vec3<u32>(max(floor(p.xyz)-1.0, vec3<f32>(0.0)));
  let hi = min(vec3<u32>(max(floor(p.xyz)+1.0, vec3<f32>(0.0))), n-1u);
  let span = hi - lo + 1u;
  for (var k = 0u; k < span.x*span.y*span.z; k++) {
    let c = lo + vec3<u32>(k%span.x, (k/span.x)%span.y, k/(span.x*span.y));
    let base = foam_bin(c);
    let count = atomicLoad(&population[base+7u]);
    if (count == 0u) { continue; }
    let samples = min(count, 7u);
    var weight = 1.0;
    if (count > samples) {
      let here = all(c == own);
      let elected = here && reverseBits(i+1u) >= atomicLoad(&population[base+6u]);
      weight = f32(count-u32(here)) / f32(samples-u32(elected));
    }
    for (var b = 0u; b < samples; b++) {
      let j = reverseBits(atomicLoad(&population[base+b])) - 1u;
      if (j == i) { continue; }
      let diff = frozen[j].xyz - p.xyz;
      let depth = dot(diff, normal);
      if (abs(depth) > 0.32 || dot(diff,diff) >= h*h) { continue; }
      let tangent = diff - normal*depth;
      let r = length(tangent);
      let u = max(0.0, 1.0 - r*r/(h*h));
      let poly6 = u*u*u;
      if (!correcting) { density += weight*w0*poly6; }
      if (r < 1e-6) { continue; }
      let dir = tangent/r;
      let falloff = 1.0 - r/h;
      let grad = grad0*falloff*falloff;
      if (correcting) {
        // Quartic artificial pressure s_corr, reference q=.1 h.
        let ratio = poly6 / (0.99*0.99*0.99);
        let sq = ratio*ratio;
        let s_corr = 0.001 * sq*sq;
        var shift = grad*(delta_lambda[i] + delta_lambda[j] - s_corr);
        // Sparse rims are below rest density even at contact. Bound
        // tensile attraction at the two actual menisci instead of pulling
        // a pair through one another until more neighbours arrive.
        let contact = radius + f32(whitewater[j].z >> 20u) * radius_scale;
        shift = min(shift, 0.25 * (length(diff)-contact));
        if (sheet) { shift -= void_pressure(j, dir, normal, r); }
        correction += weight*shift*dir;
      } else {
        gradient += weight*grad*dir;
        grad_sq += weight*grad*grad;
      }
    }
  }
  if (correcting) {
    return vec4<f32>(correction * min(1.0, 0.02/max(length(correction), 1e-6)), 0.0);
  }
  let dt = foam_dt();
  let compliance = 1.0 / (24000.0 * max(params.foam_b.y, 1e-5) * dt*dt);
  let dl = (1.0-density-compliance*p.w) / (grad_sq + dot(gradient,gradient) + compliance);
  return vec4<f32>(0.0, 0.0, 0.0, dl);
}

@compute @workgroup_size(64)
fn foam_lambda(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * 64u * ng.x;
  if (foam_slot(i)) { delta_lambda[i] = foam_gather(i, false).w; }
}

@compute @workgroup_size(64)
fn foam_correct(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * 64u * ng.x;
  if (!foam_slot(i)) { return; }
  let correction = foam_gather(i, true).xyz;
  solved[i] = frozen[i] + vec4<f32>(correction, delta_lambda[i]);
}

@compute @workgroup_size(64)
fn foam_finish(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.x + gid.y * 64u * ng.x;
  if (!foam_slot(i)) { return; }
  let w = whitewater[i];
  let g = drop_cell(w, params.grid_dims.xyz);
  // Velocity projection (mix=.5): preserve the normal surface lock and
  // let collider_sdf sweep the displacement once, including moving walls.
  let correction = frozen[i].xyz - g;
  let dv = (0.5 * params.foam_b.y * params.domain_min_dx.w / foam_dt()) * correction;
  let v = drop_velocity(w) + dv;
  let bounded = v * min(1.0, params.rheology.w/max(1e-6,length(v)));
  whitewater[i].vxy = pack2x16float(bounded.xy);
  whitewater[i].vz_time = (w.vz_time & 0xffff0000u) | (pack2x16float(vec2<f32>(bounded.z,0.0)) & 65535u);
}
