// Free flight at the start of a substep, velocity at its end.
struct Goal { start: vec4f, end: vec4f } // start.w = hold weight
@group(1) @binding(0) var<storage, read> goal: array<Goal>;

// Movement by contacts between cloth in the last substep. They push from the
// start, so that the threads around share the load.
@group(1) @binding(1) var<storage, read> pushed: array<vec4f>;

@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let p = x[i];
    origin[i] = p;
    let g = goal[i];
    let hold = g.start.w;
    var target_point = g.end.xyz;
    if u.time.y < 1. { target_point = mix(g.start.xyz, g.end.xyz, u.time.y); }
    if hold == 1. {
        x[i] = vec4f(target_point, 0.);
        repair[i] = vec4f(0.);
        return;
    }
    let dt = u.gravity.w;
    let vel = v[i].xyz + dt * u.gravity.xyz;
    var way = dt * vel;
    if hold > 0. {
        // Implicit spring; it gets stiffer without bound as the weight nears 1.
        let k = 400. * dt * dt * hold / (1. - hold);
        way = mix(way, target_point - p.xyz, k / (1. + k));
    }
    repair[i] = vec4f(0.);
    shift(i, p, way + u.keep.y * pushed[i].xyz);
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let p = x[i].xyz;
    let r = repair[i].xyz;
    let vel = (p - origin[i].xyz - r) * u.time.z;
    let exp_mask = vec3u(0x7f800000u);
    let finite = all((bitcast<vec3u>(p) & exp_mask) != exp_mask)
        && all((bitcast<vec3u>(r) & exp_mask) != exp_mask)
        && all((bitcast<vec3u>(vel) & exp_mask) != exp_mask);
    if !finite || !all(abs(p) < vec3f(1e6)) {
        fail(FAIL_STATE);
        x[i] = origin[i];
        v[i] = vec4f(0.);
        repair[i] = vec4f(0.);
        return;
    }
    v[i] = vec4f(vel, 0.);
}

// Does nothing, but shares its buffers with every stage, so that it only starts
// once they are done.
@compute @workgroup_size(1)
fn fence() { fail(0u); }
