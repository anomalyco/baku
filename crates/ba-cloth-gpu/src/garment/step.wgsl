// Free flight at the start of a substep, velocity at its end.
struct Goal { start: vec4f, end: vec4f } // start.w = hold weight
@group(1) @binding(0) var<storage, read> goal: array<Goal>;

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
    let q = p.xyz + way;
    x[i] = vec4f(q, p.w);
    // What rounding adds to the position is no speed.
    repair[i] = vec4f((q - p.xyz) - way, 0.);
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let p = x[i].xyz;
    if !all(abs(p) < vec3f(1e6)) {
        fail(FAIL_STATE);
        x[i] = origin[i];
        v[i] = vec4f(0.);
        return;
    }
    v[i] = vec4f((p - origin[i].xyz - repair[i].xyz) * u.time.z, 0.);
}
