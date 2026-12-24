// Contacts between cloth may not push it into a body.
@group(1) @binding(0) var<storage, read> watch: array<Watch>;
@group(1) @binding(1) var<storage, read> links: array<Link>;
@group(1) @binding(2) var<storage, read_write> heads: array<u32>;
@group(1) @binding(3) var<storage, read> planes: array<vec4f>;
@group(1) @binding(4) var<storage, read> nexts: array<u32>;
@group(1) @binding(5) var<storage, read_write> moved: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> lifted: array<vec4f>;
@group(1) @binding(7) var<storage, read> cover: array<vec4f>; // these two as in body.wgsl
@group(1) @binding(8) var<storage, read> carry: array<vec4f>;

// Brings `p` in front of all planes that it has passed by more than `slack`.
fn clear_of(i: u32, p: vec3f, slack: f32) -> vec3f {
    var by = vec3f(0.);
    for (var n = 0u; n < 8u; n++) {
        let c = worst_plane(p + by, heads[i], watch[i].head);
        let d = dot(p + by, c.xyz) - c.w;
        if d >= -slack { break; }
        by -= c.xyz * d;
    }
    let still = origin[i].xyz + carry[i].xyz;
    let share = within_reach(i, still, p + by);
    if share < 1. { by = mix(still, p + by, share) - p; }
    return by;
}

// Between the rounds of the guard, so that it can part the cloth again.
@compute @workgroup_size(64)
fn fence(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = (group.y * groups.x + group.x) * 64u + local;
    if i >= u.counts.x || moved[i].w == 0. { return; }
    let from_ = origin[i].xyz + moved[i].xyz + lifted[i].xyz;
    let by = clear_of(i, from_, 2e-7 * max(1., length(from_)));
    if all(by == vec3f(0.)) { return; }
    moved[i] += vec4f(by, 0.);
    lifted[i].w = max(lifted[i].w, 1.52587890625e-05); // marks it as moved
}

// After the guard. Where the two still disagree the body wins: cloth that touches
// itself comes apart again, cloth that a limb went through does not.
@compute @workgroup_size(64)
fn release(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    if x[i].w > 0. {
        let p = x[i].xyz;
        x[i] = vec4f(p + clear_of(i, p, 0.1 * cover[i].x), cover[i].w);
    }
    heads[i] = NONE;
}
