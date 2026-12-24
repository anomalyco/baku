// Cloth against cloth: search for near pairs, contacts, and their solution.

// Search ---------------------------------------------------------------------

/// Before the solve: how the cloth moved so far and whether the last search still
/// covers it.
@compute @workgroup_size(256)
fn begin(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    if u.counts.z == 0u {
        // A run that was given up may have left some.
        for (var k = 0u; k < 8u; k++) { atomicStore(&sums[8u * i + k], 0); }
        if tune.first == 1u { slack[i] *= 0.5; }
    }
    let p = x[i];
    let lift = repair[i].xyz;
    moved[i] = vec4f(p.xyz - origin[i].xyz - lift, p.w);
    lifted[i] = vec4f(lift, 0.);
    // The other half is left for the contacts to use.
    if u.counts.z > 0u && !(distance(p.xyz, expected(i, 2u)) <= 0.5 * searched[i][0].w) {
        atomicAdd(&counts[SEARCH], 1u);
        slack[i] = -slack[i] - tune.slack;
    }
}

/// Straight path that the search covers. Cloth that flies together needs no
/// search; the speed against the mean decides how long the next one lasts.
@compute @workgroup_size(64)
fn aim(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    if slack[i] < 0. {
        // Where only a few left their path, more room for them saves the others
        // the next search.
        slack[i] = -slack[i];
        if atomicLoad(&counts[STRAYED]) * 64u >= u.counts.x { slack[i] -= tune.slack; }
    }
    let from_ = abs(x[i].xyz);
    atomicMax(&counts[WIDEST], u32(clamp(max(from_.x, max(from_.y, from_.z)), 0., 1e6)) + 1u);
    let way = moved[i].xyz + lifted[i].xyz;
    let mean = vec3f(vec3i(
        bitcast<i32>(atomicLoad(&counts[MEAN + 3u])),
        bitcast<i32>(atomicLoad(&counts[MEAN + 4u])),
        bitcast<i32>(atomicLoad(&counts[MEAN + 5u])),
    )) * COARSE;
    // An impact can take away all speed against the rest at once.
    let room = tune.slack + slack[i] + 0.5 * distance(way, mean);
    searched[i] = array(vec4f(origin[i].xyz, room), vec4f(way, f32(atomicLoad(&counts[HORIZON]))));
    let q = vec3i(round(clamp(way / f32(u.counts.x), vec3f(-1.), vec3f(1.)) / COARSE));
    for (var k = 0u; k < 3u; k++) { atomicAdd(&counts[MEAN + k], bitcast<u32>(q[k])); }
    atomicAdd(&counts[SPREAD], u32(round(min(distance(way, mean) / f32(u.counts.x), 1.) / COARSE)));
}

@compute @workgroup_size(64)
fn forget(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i < arrayLength(&places) { atomicStore(&places[i], 0u); }
}

fn place(ids: vec4u) -> u32 {
    var h = 2166136261u;
    for (var k = 0u; k < 4u; k++) {
        h = (h ^ ids[k]) * 16777619u;
        h ^= h >> 15u;
    }
    return h;
}

/// Contacts keep their push across a search: friction holds without a restart.
@compute @workgroup_size(64)
fn keep(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[CONTACTS]) { return; }
    let c = contacts[i].pair;
    let push = pushes[c];
    if all(push.xyz == vec3f(0.)) { return; }
    let k = atomicAdd(&counts[KEPT], 1u);
    let ids = pairs[c].ids;
    kept[k] = array(ids, bitcast<vec4u>(push));
    let mask = arrayLength(&places) - 1u;
    var at = place(ids) & mask;
    loop {
        let seen = atomicCompareExchangeWeak(&places[at], 0u, k + 1u);
        if seen.exchanged { break; }
        if seen.old_value != 0u { at = (at + 1u) & mask; }
    }
}

fn kept_push(ids: vec4u) -> vec4f {
    let mask = arrayLength(&places) - 1u;
    var at = place(ids) & mask;
    loop {
        let k = atomicLoad(&places[at]);
        if k == 0u { break; }
        let found = kept[k - 1u];
        if all(found[0] == ids) { return bitcast<vec4f>(found[1]); }
        at = (at + 1u) & mask;
    }
    return vec4f(0.);
}

/// Distance at which these two touch, where they are neighbours at rest.
fn limit(query: u32, other: u32) -> f32 {
    for (var k = close[query]; k < close[query + 1u]; k += 2u) {
        if close[k] == other { return bitcast<f32>(close[k + 1u]); }
    }
    return 1e30;
}

fn note(ids: vec4u, edge: bool, query: u32, other: u32) {
    let a = searched[ids.x];
    let b = searched[ids.y];
    let c = searched[ids.z];
    let d = searched[ids.w];
    let p = mat4x3f(vec3f(0.), b[0].xyz - a[0].xyz, c[0].xyz - a[0].xyz, d[0].xyz - a[0].xyz);
    let e = p * closest(p, edge);
    let far = length(e);
    // Nearest they can come: closest points move with weighted means of the corners.
    let v = mat4x3f(vec3f(0.), b[1].xyz - a[1].xyz, c[1].xyz - a[1].xyz, d[1].xyz - a[1].xyz);
    var speed = max(length(v[2]), length(v[3]));
    if edge {
        speed = max(speed, max(length(v[2] - v[1]), length(v[3] - v[1])));
    } else {
        speed = max(speed, length(v[1]));
    }
    let half = vec4f(traits[ids.x].x, traits[ids.y].x, traits[ids.z].x, traits[ids.w].x);
    let astray = vec4f(a[0].w, b[0].w, c[0].w, d[0].w);
    let nearest = limit(query, other);
    if far - speed * a[1].w > notice(largest(half, edge), nearest) + largest(astray, edge) { return; }
    let k = atomicAdd(&counts[PAIRS], 1u);
    if k >= arrayLength(&pairs) { return; }
    var pair = Pair(ids, e / max(far, 1e-30), nearest);
    if edge { pair.ids.x |= EDGES; }
    pushes[k] = kept_push(pair.ids);
    pairs[k] = pair;
}

fn kin(i: u32) -> u32 { return bitcast<u32>(traits[i].w); }

/// Room around a feature with this half thickness that others may enter, beside
/// the slack of both.
fn margin(half: f32) -> f32 { return (1. + AHEAD) * (half + tune.reach); }

@compute @workgroup_size(64)
fn find_faces(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    let a = searched[i];
    let from_ = a[0].xyz;
    let to_ = from_ + a[1].w * a[1].xyz;
    let room = margin(traits[i].x) + a[0].w;
    let lo = min(from_, to_) - room;
    let hi = max(from_, to_) + room;
    let own = kin(i);
    var n = 0u;
    loop {
        let node = nodes[n];
        let hit = bvh_overlaps(node, lo, hi);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let f = faces[node.primitive].ids;
            if kin(f.x) != own && kin(f.y) != own && kin(f.z) != own {
                note(vec4u(i, f), false, i, node.primitive);
            }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
}

@compute @workgroup_size(64)
fn find_edges(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= tune.edges { return; }
    let e = features[u.counts.x + i].xy;
    let a = searched[e.x];
    let b = searched[e.y];
    let far = a[1].w;
    let room = margin(max(traits[e.x].x, traits[e.y].x)) + max(a[0].w, b[0].w);
    let lo = min(min(a[0].xyz, a[0].xyz + far * a[1].xyz), min(b[0].xyz, b[0].xyz + far * b[1].xyz)) - room;
    let hi = max(max(a[0].xyz, a[0].xyz + far * a[1].xyz), max(b[0].xyz, b[0].xyz + far * b[1].xyz)) + room;
    let own = vec2u(kin(e.x), kin(e.y));
    var n = 0u;
    loop {
        let node = nodes[n];
        let hit = bvh_overlaps(node, lo, hi);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let sides = faces[node.primitive].sides;
            for (var k = 0u; k < 3u; k++) {
                // Every edge is listed by one face, and each pair by its lower edge.
                let j = sides[k];
                if (j & EDGES) != 0u || j <= i { continue; }
                let f = features[u.counts.x + j].xy;
                if any(own == vec2u(kin(f.x))) || any(own == vec2u(kin(f.y))) { continue; }
                note(vec4u(e, f), true, u.counts.x + i, j);
            }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
}

// Contacts -------------------------------------------------------------------

/// Push within the friction cone around `n`.
fn in_cone(push: vec3f, n: vec3f, grip: f32, slide: f32) -> vec3f {
    let along = max(dot(push, n), 0.);
    let across = push - dot(push, n) * n;
    let l = length(across);
    if l <= grip * along { return along * n + across; }
    return along * n + across * (slide * along / l);
}

@compute @workgroup_size(64)
fn touch(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[PAIRS]) { return; }
    let pair = pairs[i];
    let edge = (pair.ids.x & EDGES) != 0u;
    let ids = vec4u(pair.ids.x & ~EDGES, pair.ids.yzw);
    let o = origin[ids.x].xyz;
    let p = mat4x3f(vec3f(0.), origin[ids.y].xyz - o, origin[ids.z].xyz - o, origin[ids.w].xyz - o);
    let m0 = moved[ids.x];
    let m1 = moved[ids.y];
    let m2 = moved[ids.z];
    let m3 = moved[ids.w];
    let q = p + mat4x3f(vec3f(0.), m1.xyz - m0.xyz, m2.xyz - m0.xyz, m3.xyz - m0.xyz);
    let t0 = traits[ids.x];
    let t1 = traits[ids.y];
    let t2 = traits[ids.z];
    let t3 = traits[ids.w];
    let half = vec4f(t0.x, t1.x, t2.x, t3.x);
    let most = notice(largest(half, edge), pair.limit);
    // Most pairs are still apart in the direction in which they last were.
    if slab(pair.axis, p, edge) >= most && slab(pair.axis, q, edge) >= most {
        pushes[i] = vec4f(0.);
        return;
    }
    let least = 4. * grid();
    let first = p * closest(p, edge);
    var w = closest(q, edge);
    let last = q * w;
    let far = length(last);
    let plane = part(p, q, edge, first, last, LITTLE * least);
    var n = last / max(far, 1e-30);
    let clear = far > 0. && (plane.after > least || turns(p, q, edge, unit(first), n, least));
    var distance = min(pair.limit, dot(abs(w), half));
    if clear {
        // Keep the direction with the most room at both ends.
        let ahead = min(slab(n, p, edge), slab(n, q, edge));
        pairs[i].axis = select(plane.n, n, ahead > min(plane.before, plane.after));
        if far >= notice(dot(abs(w), half), pair.limit) {
            pushes[i] = vec4f(0.);
            return;
        }
    } else if plane.after < -1e29 {
        // They touch, as cloth laid flat on cloth may at the start.
        let across = select(cross(p[2] - p[1], p[3] - p[1]), cross(p[1], p[3] - p[2]), edge);
        n = belongs(ids, edge, across);
        pairs[i].axis = n;
    } else {
        // They pass through each other: hold them where they first meet.
        n = plane.n;
        let when = clamp(plane.before / max(plane.before - plane.after, 1e-30), 0., 1.);
        w = closest(p + (q - p) * when, edge);
        distance = min(pair.limit, dot(abs(w), half));
        pairs[i].axis = n;
    }
    let k = atomicAdd(&counts[CONTACTS], 1u);
    if k >= arrayLength(&contacts) { return; }
    let friction = 0.5 * (abs(w.x) * t0.yz + abs(w.y) * t1.yz + abs(w.z) * t2.yz + abs(w.w) * t3.yz);
    contacts[k] = Contact(ids, w, n, dot(n, p * w), distance, friction.x, friction.y, i);
    // Start from the push of the last substep, so that cloth at rest needs no
    // time to find it again.
    let push = in_cone(pushes[i].xyz, n, friction.x, friction.y);
    pushes[i] = vec4f(push, 0.);
    let mass = vec4f(m0.w, m1.w, m2.w, m3.w);
    for (var c = 0u; c < 4u; c++) {
        atomicAdd(&sums[8u * ids[c] + 3u], i32(ceil(abs(w[c]) / SHARE)));
        add_motion(ids[c], mass[c] * w[c] * push);
    }
}

/// One step towards the pushes that keep every contact at its distance and
/// within its friction. All contacts step at once: each takes the share of a
/// vertex that its weight has among all contacts there, which cannot overshoot.
///
/// Features that start too close may not come closer. Moving them apart is a
/// second push beside the first, which moves the cloth without giving it speed.
fn relax(i: u32) {
    let c = contacts[i];
    let m0 = moved[c.ids.x];
    let m1 = moved[c.ids.y];
    let m2 = moved[c.ids.z];
    let m3 = moved[c.ids.w];
    let l0 = lifted[c.ids.x];
    let l1 = lifted[c.ids.y];
    let l2 = lifted[c.ids.z];
    let l3 = lifted[c.ids.w];
    let mass = vec4f(m0.w, m1.w, m2.w, m3.w);
    let give = dot(abs(c.w) * mass, vec4f(l0.w, l1.w, l2.w, l3.w));
    if give == 0. { return; }
    let way = mat4x3f(m0.xyz, m1.xyz, m2.xyz, m3.xyz) * c.w;
    let raised = dot(c.n, mat4x3f(l0.xyz, l1.xyz, l2.xyz, l3.xyz) * c.w);
    let along = dot(c.n, way);
    let miss = along + max(c.gap - c.distance, 0.);
    let push = pushes[c.pair];
    let wanted = push.xyz - (miss * c.n + (way - along * c.n)) / give;
    let next = in_cone(wanted, c.n, c.grip, c.slide);
    let climb = min(max(c.distance - c.gap, 0.), tune.recovery * u.gravity.w);
    let lift = max(push.w - (raised - climb) / give, 0.);
    pushes[c.pair] = vec4f(next, lift);
    let change = next - push.xyz;
    let rise = (lift - push.w) * c.n;
    for (var k = 0u; k < 4u; k++) {
        let own = mass[k] * c.w[k];
        if own == 0. { continue; }
        add_motion(c.ids[k], own * change);
        if lift != push.w {
            let q = vec3i(round(own * rise / UNIT));
            atomicAdd(&sums[8u * c.ids[k] + 4u], q.x);
            atomicAdd(&sums[8u * c.ids[k] + 5u], q.y);
            atomicAdd(&sums[8u * c.ids[k] + 6u], q.z);
        }
    }
}

@compute @workgroup_size(64)
fn solve(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i < atomicLoad(&counts[CONTACTS]) { relax(i); }
}

/// Vertices take the pushes kept from the last substep and their contact weights.
@compute @workgroup_size(256)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let load = atomicExchange(&sums[8u * i + 3u], 0);
    if load == 0 { return; }
    lifted[i].w = SHARE * f32(load);
    moved[i] += vec4f(take(i), 0.);
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x || lifted[i].w == 0. { return; }
    moved[i] += vec4f(take(i), 0.);
    let at = 8u * i + 4u;
    lifted[i] += vec4f(UNIT * vec3f(vec3i(
        atomicExchange(&sums[at], 0),
        atomicExchange(&sums[at + 1u], 0),
        atomicExchange(&sums[at + 2u], 0),
    )), 0.);
}