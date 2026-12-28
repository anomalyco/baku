// Same isochoric constitutive solve and Newmark history as layer.rs.
struct Layer { material: vec4f, envelope: vec4f, reference: vec4f, support: vec4f }
struct Response { motion: vec4f, unload: vec4f, velocity: vec4f }
struct Dims { count: u32, stride: u32, width: u32, pad: u32 }

@group(0) @binding(0) var<storage, read> params: array<Layer>;
@group(0) @binding(1) var<storage, read> loads: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<Response>;
@group(0) @binding(3) var<uniform> dims: Dims;

const F32_MAX: f32 = 3.402823466e38;
const TWO_EPS: f32 = 2.38418579e-7;
// Guarded Newton/bisection is strictly bounded so a shader can never spin on
// degenerate coefficients or an extreme impulse.
const MAX_ROOT_ITERS: u32 = 64u;
// Smallest binary32 normal stretch strictly above the compression pole at -1.
const MIN_STRAIN: f32 = -0.99999994;

// Separate tangential and normal solvers so tangential strain x == -1 never
// evaluates shear / (1 + x)^2, and shear axes avoid two divisions per step.
fn root_shear(rhs: f32, linear: f32, cubic: f32) -> f32 {
    if rhs == 0. { return 0.; }
    let bound = rhs / linear;
    if !(abs(bound) <= F32_MAX) || cubic == 0. { return bound; }
    var lo = min(bound, 0.);
    var hi = max(bound, 0.);
    var x = lo + (hi - lo) * 0.5;
    if !(x > lo && x < hi) { return x; }
    for (var iter = 0u; iter < MAX_ROOT_ITERS; iter = iter + 1u) {
        let k = cubic * x * x;
        let error = (linear + k) * x - rhs;
        if !(abs(error) <= F32_MAX) {
            let mid = lo + (hi - lo) * 0.5;
            if !(mid > lo && mid < hi) { return x; }
            x = mid;
        } else {
            if abs(error) <= TWO_EPS * abs(rhs) { return x; }
            if error < 0. { lo = x; } else { hi = x; }
            let candidate = x - error / (linear + 3. * k);
            let mid = lo + (hi - lo) * 0.5;
            x = select(mid, candidate, candidate > lo && candidate < hi);
            if !(x > lo && x < hi) { return x; }
        }
    }
    let mid = lo + (hi - lo) * 0.5;
    return select(mid, x, x > lo && x < hi);
}

fn normal_done(x: f32) -> f32 {
    if x <= -1. { return MIN_STRAIN; }
    return x;
}

fn root_normal(rhs: f32, linear: f32, shear: f32, cubic: f32) -> f32 {
    if rhs == 0. { return 0.; }
    let bound = rhs / linear;
    if !(abs(bound) <= F32_MAX) {
        if bound < -F32_MAX { return MIN_STRAIN; }
        return normal_done(bound);
    }
    var lo = max(min(bound, 0.), -1.);
    var hi = max(bound, 0.);
    var x = rhs / (linear + 2. * shear);
    if !(x > lo && x < hi) {
        x = lo + (hi - lo) * 0.5;
        if !(x > lo && x < hi) { return normal_done(x); }
    }
    for (var iter = 0u; iter < MAX_ROOT_ITERS; iter = iter + 1u) {
        let l = 1. + x;
        let n = shear / (l * l);
        let k = cubic * x * x;
        let error = (linear + k + n * (l + 1.)) * x - rhs;
        if !(abs(error) <= F32_MAX) {
            let mid = lo + (hi - lo) * 0.5;
            if !(mid > lo && mid < hi) { return normal_done(x); }
            x = mid;
        } else {
            if abs(error) <= TWO_EPS * abs(rhs) { return normal_done(x); }
            if error < 0. { lo = x; } else { hi = x; }
            let candidate = x - error / (linear + 3. * k + 2. * n / l);
            let mid = lo + (hi - lo) * 0.5;
            x = select(mid, candidate, candidate > lo && candidate < hi);
            if !(x > lo && x < hi) { return normal_done(x); }
        }
    }
    let mid = lo + (hi - lo) * 0.5;
    return normal_done(select(mid, x, x > lo && x < hi));
}

// Far outside the physical operating regime the nonlinear stiffness can make
// average acceleration unstable at a coarse dt. Switch that step to L-stable
// backward Euler; normal/published loads keep the exact average-acceleration path.
fn stiffness_shear(x: f32, eff: f32, cubic: f32) -> f32 {
    if !(abs(x) <= F32_MAX) || abs(x) > 8. { return F32_MAX; }
    let k = 3. * cubic * x * x;
    return (eff + k) / eff;
}

fn stiffness_normal(x: f32, eff: f32, shear: f32, cubic: f32) -> f32 {
    if !(abs(x) <= F32_MAX) || abs(x) > 8. || !(1. + x > 0.05) { return F32_MAX; }
    let l = 1. + x;
    let k = 3. * cubic * x * x;
    let n = 2. * shear / (l * l * l);
    let small = eff + 2. * shear;
    return (eff + k + n) / small;
}

@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.y * dims.width + id.x;
    if idx >= dims.count { return; }
    let p = params[idx];
    let stride = dims.stride;
    let h = p.material.x;
    let g = p.material.y / (p.material.z * h * h);

    let lin_x = g * (1. + p.envelope.x);
    let lin_y = g * (1. + p.envelope.y);
    let lin_z = g;
    let tan_z = 3. * g;
    let cub_sym = g * p.envelope.z;
    let cub_neg_y = g * (p.envelope.z + p.envelope.w);

    let ref_x = p.reference.x / h;
    let ref_y = p.reference.y / h;
    let ref_z = p.reference.z / h;
    let meas_x = root_shear(ref_x, lin_x, cub_sym);
    let meas_y = root_shear(ref_y, lin_y, select(cub_sym, cub_neg_y, ref_y < 0.));
    let meas_z = root_normal(ref_z, lin_z, g, cub_sym);

    let sup_x = lin_x * p.reference.w;
    let sup_y = lin_y * p.reference.w;
    let sup_z = tan_z * p.reference.w;
    let bias_x = sup_x * (meas_x + p.support.x / h);
    let bias_y = sup_y * (meas_y + p.support.y / h);
    let bias_z = sup_z * (meas_z + p.support.z / h);
    let damp_x = 2. * p.material.w * sqrt(lin_x + sup_x);
    let damp_y = 2. * p.material.w * sqrt(lin_y + sup_y);
    let damp_z = 2. * p.material.w * sqrt(tan_z + sup_z);
    let eff_x = lin_x + sup_x;
    let eff_y = lin_y + sup_y;
    let eff_z = lin_z + sup_z;
    let limit_m = p.support.w;
    // A contact limit may only stop outward motion; never let it push the
    // normal strain through the incompressibility pole at -1.
    let limit = max(meas_z + limit_m / h, MIN_STRAIN);

    // First sample has dt == 0 (settled equilibrium); handle outside the loop
    // so 2 / dt is never evaluated at zero.
    let base = idx * stride;
    let first = loads[base];
    var sx = root_shear(first.x / h + bias_x, eff_x, cub_sym);
    let rhs0_y = first.y / h + bias_y;
    var sy = root_shear(rhs0_y, eff_y, select(cub_sym, cub_neg_y, rhs0_y < 0.));
    var sz = root_normal(first.z / h + bias_z, eff_z, g, cub_sym);
    // Compare in displacement units before dividing so FLT_MAX never overflows.
    if (sz - meas_z) * h > limit_m || sz > limit {
        sz = min(sz, limit);
    }
    var vx = 0.; var vy = 0.; var vz = 0.;
    var ax = 0.; var ay = 0.; var az = 0.;
    var settled_x = true;
    var settled_y = true;
    var settled_z = true;

    // Stream each load sample once for all three axes.
    for (var i = 1u; i < stride; i++) {
        let load = loads[base + i];
        settled_x = settled_x && load.x == first.x;
        settled_y = settled_y && load.y == first.y;
        settled_z = settled_z && load.z == first.z;
        if settled_x && settled_y && settled_z { continue; }
        let dt = load.w;
        if !settled_x {
            let pred_normal = sx + dt * (vx + 0.25 * dt * ax);
            let v_normal = vx + 0.5 * dt * ax;
            let stiff_strain = stiffness_shear(sx, eff_x, cub_sym);
            let stiff_pred = stiffness_shear(pred_normal, eff_x, cub_sym);
            let use_be = stiff_strain > 4096. || stiff_pred > 4096.
                || (abs(pred_normal - sx) > 1. && (stiff_strain > 16. || stiff_pred > 16.));
            let rate = select(2. / dt, 1. / dt, use_be);
            let rate2 = rate * rate;
            let pred = select(pred_normal, sx + dt * vx, use_be);
            let v = select(v_normal, vx, use_be);
            let k = rate * (rate + damp_x);
            let rhs = load.x / h + bias_x + k * pred - damp_x * v;
            let next = root_shear(rhs, eff_x + k, cub_sym);
            let d = next - pred;
            ax = rate2 * d;
            vx = v + rate * d;
            sx = next;
        }
        if !settled_y {
            let pred_normal = sy + dt * (vy + 0.25 * dt * ay);
            let v_normal = vy + 0.5 * dt * ay;
            let stiff_strain = stiffness_shear(sy, eff_y, select(cub_sym, cub_neg_y, sy < 0.));
            let stiff_pred = stiffness_shear(pred_normal, eff_y, select(cub_sym, cub_neg_y, pred_normal < 0.));
            let use_be = stiff_strain > 4096. || stiff_pred > 4096.
                || (abs(pred_normal - sy) > 1. && (stiff_strain > 16. || stiff_pred > 16.));
            let rate = select(2. / dt, 1. / dt, use_be);
            let rate2 = rate * rate;
            let pred = select(pred_normal, sy + dt * vy, use_be);
            let v = select(v_normal, vy, use_be);
            let k = rate * (rate + damp_y);
            let rhs = load.y / h + bias_y + k * pred - damp_y * v;
            let next = root_shear(rhs, eff_y + k, select(cub_sym, cub_neg_y, rhs < 0.));
            let d = next - pred;
            ay = rate2 * d;
            vy = v + rate * d;
            sy = next;
        }
        if !settled_z {
            let pred_normal = sz + dt * (vz + 0.25 * dt * az);
            let v_normal = vz + 0.5 * dt * az;
            let stiff_strain = stiffness_normal(sz, eff_z, g, cub_sym);
            let stiff_pred = stiffness_normal(pred_normal, eff_z, g, cub_sym);
            let use_be = stiff_strain > 4096. || stiff_pred > 4096.
                || (abs(pred_normal - sz) > 1. && (stiff_strain > 16. || stiff_pred > 16.));
            let rate = select(2. / dt, 1. / dt, use_be);
            let rate2 = rate * rate;
            let pred = select(pred_normal, sz + dt * vz, use_be);
            let v = select(v_normal, vz, use_be);
            let k = rate * (rate + damp_z);
            let rhs = load.z / h + bias_z + k * pred - damp_z * v;
            var next = root_normal(rhs, eff_z + k, g, cub_sym);
            let hit = (next - meas_z) * h >= limit_m || next >= limit;
            if hit {
                next = min(next, limit);
            }
            let d = next - pred;
            az = rate2 * d;
            vz = v + rate * d;
            if hit && vz > 0. {
                vz = 0.;
                az = 0.;
            }
            sz = next;
        }
    }

    var out: Response;
    out.motion = vec4f(h * (sx - meas_x), h * (sy - meas_y), h * (sz - meas_z), sqrt((1. + meas_z) / (1. + sz)));
    out.unload = vec4f(-h * meas_x, -h * meas_y, -h * meas_z, sqrt(1. + meas_z));
    out.velocity = vec4f(h * vx, h * vy, h * vz, 1. + sz);
    output[idx] = out;
}
