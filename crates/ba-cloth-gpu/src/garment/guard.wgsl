// The last word of a substep: no vertex passes through a triangle and no edge
// through an edge on the straight way from `start` to the end of the substep.

@compute @workgroup_size(64)
fn check(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[PAIRS]) { return; }
    let pair = pairs[i];
    let edge = (pair.ids.x & EDGES) != 0u;
    let ids = vec4u(pair.ids.x & ~EDGES, pair.ids.yzw);
    let o = origin[ids.x].xyz;
    let p = mat4x3f(vec3f(0.), origin[ids.y].xyz - o, origin[ids.z].xyz - o, origin[ids.w].xyz - o);
    let step = grid();
    let d = way_of(ids.x, step);
    let ways = mat4x3f(vec3f(0.), way_of(ids.y, step) - d, way_of(ids.z, step) - d, way_of(ids.w, step) - d);
    if all(ways[1] == vec3f(0.)) && all(ways[2] == vec3f(0.)) && all(ways[3] == vec3f(0.)) { return; }
    let q = p + ways;
    let least = 4. * step;
    if slab(pair.axis, p, edge) > LITTLE * least && slab(pair.axis, q, edge) > least { return; }
    let first = p * closest(p, edge);
    let last = q * closest(q, edge);
    let plane = part(p, q, edge, first, last, LITTLE * least);
    if plane.after > least {
        pairs[i].axis = plane.n;
        return;
    }
    if turns(p, q, edge, unit(first), unit(last), least) { return; }
    // Cloth that starts in one place has no side yet; its contacts part it.
    if plane.after < -1e29 {
        atomicAdd(&status[TOUCHING], 1u);
        return;
    }
    let k = atomicAdd(&counts[CUTS], 1u);
    if k >= arrayLength(&cuts) { return; }
    if atomicLoad(&counts[TIED]) > 0u {
        // Vertices take the straight way where a turn would take the arc. Too much
        // for a gap that is this small, so the zone stops turning.
        let own = vec4i(zone_of(ids.x), zone_of(ids.y), zone_of(ids.z), zone_of(ids.w));
        if all(own == own.xxxx) { atomicStore(&zones[OF_ZONE * u32(own.x) + STIFF], 1); }
    }
    // Leave some room, or the next substep starts from features that touch.
    let room = max(0.5 * min(plane.before, 2. * traits[ids.x].x), 1.5 * least);
    cuts[k] = Cut(pair.ids, plane.n, room);
    for (var c = 0u; c < 4u; c++) { atomicAdd(&sums[8u * ids[c] + 7u], 1); }
}

/// Both sides give way across the plane, with the same momentum.
@compute @workgroup_size(64)
fn cut(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[CUTS]) { return; }
    let c = cuts[i];
    let edge = (c.ids.x & EDGES) != 0u;
    let ids = vec4u(c.ids.x & ~EDGES, c.ids.yzw);
    let w = vec4f(moved[ids.x].w, moved[ids.y].w, moved[ids.z].w, moved[ids.w].w);
    if all(w == vec4f(0.)) { return; }
    // Held vertices count as very heavy; they do not take their share.
    let free = max(w.x, max(w.y, max(w.z, w.w)));
    let mass = 1. / max(w, vec4f(1e-5 * free));
    var most = 1;
    var h: vec4f;
    let o = origin[ids.x].xyz;
    let d = moved[ids.x].xyz + lifted[ids.x].xyz;
    for (var k = 0u; k < 4u; k++) {
        let way = moved[ids[k]].xyz + lifted[ids[k]].xyz - d;
        h[k] = dot(c.n, origin[ids[k]].xyz - o + way);
        if w[k] > 0. { most = max(most, atomicLoad(&sums[8u * ids[k] + 7u])); }
    }
    let side = select(vec4f(1., -1., -1., -1.), vec4f(1., 1., -1., -1.), edge);
    var lo = 1e30;
    var hi = -1e30;
    for (var k = 0u; k < 4u; k++) {
        if side[k] > 0. { lo = min(lo, h[k]); } else { hi = max(hi, h[k]); }
    }
    // The height of the plane that balances the momentum, by Newton's method on
    // a sum of four ramps.
    var level = 0.5 * (lo + hi);
    var short = max(side * (level - h) + 0.5 * c.gap, vec4f(0.));
    for (var step = 0u; step < 6u; step++) {
        let stiff = dot(mass, select(vec4f(0.), vec4f(1.), short > vec4f(0.)));
        if stiff == 0. { break; }
        level -= dot(mass * side, short) / stiff;
        short = max(side * (level - h) + 0.5 * c.gap, vec4f(0.));
    }
    for (var k = 0u; k < 4u; k++) {
        if w[k] > 0. { add_motion(ids[k], side[k] * short[k] / f32(most) * c.n); }
    }
}

@compute @workgroup_size(64)
fn yield_way(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i == 0u { atomicStore(&counts[CUTS], 0u); }
    if i >= u.counts.x { return; }
    if atomicExchange(&sums[8u * i + 7u], 0) == 0 { return; }
    moved[i] += vec4f(take(i), 0.);
    lifted[i].w = max(lifted[i].w, SHARE);
}

// Zones: features that cuts could not part, and all that is tied to them, move
// as one for this substep. Nothing in a zone can meet anything else in it.

fn zone_of(i: u32) -> i32 { return atomicLoad(&zones[OF_ZONE * i + ZONE]); }

@compute @workgroup_size(64)
fn untie(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    atomicStore(&zones[OF_ZONE * i + ZONE], i32(i));
    atomicStore(&zones[OF_ZONE * i + TIE], i32(i));
    atomicStore(&zones[OF_ZONE * i + STIFF], 0);
}

@compute @workgroup_size(64)
fn tie(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[CUTS]) { return; }
    let c = cuts[i].ids;
    let ids = vec4u(c.x & ~EDGES, c.yzw);
    let own = vec4i(zone_of(ids.x), zone_of(ids.y), zone_of(ids.z), zone_of(ids.w));
    let least = min(min(own.x, own.y), min(own.z, own.w));
    for (var k = 0u; k < 4u; k++) {
        atomicMin(&zones[OF_ZONE * ids[k] + TIE], least);
        atomicMin(&zones[OF_ZONE * u32(own[k]) + TIE], least);
    }
}

@compute @workgroup_size(64)
fn shorten(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    let next = u32(atomicLoad(&zones[OF_ZONE * i + TIE]));
    atomicStore(&zones[OF_ZONE * i + ZONE], atomicLoad(&zones[OF_ZONE * next + TIE]));
}

/// Sums are kept in three digits of 14 bits and more, so that a zone may be as
/// large as the cloth.
fn add_total(at: u32, value: f32) {
    let top = floor(value * 4.);
    let left = (value * 4. - top) * 16384.;
    let middle = floor(left);
    atomicAdd(&zones[at], i32(top));
    atomicAdd(&zones[at + 1u], i32(middle));
    atomicAdd(&zones[at + 2u], i32(round((left - middle) * 16384.)));
}

fn total(at: u32) -> f32 {
    let low = f32(atomicLoad(&zones[at + 2u])) / 16384.;
    return 0.25 * (f32(atomicLoad(&zones[at])) + (f32(atomicLoad(&zones[at + 1u])) + low) / 16384.);
}

fn add_total3(at: u32, value: vec3f) {
    add_total(at, value.x);
    add_total(at + 3u, value.y);
    add_total(at + 6u, value.z);
}

fn total3(at: u32) -> vec3f { return vec3f(total(at), total(at + 3u), total(at + 6u)); }

/// Lengths are summed in millimetres.
const FINE: f32 = 1000.;

@compute @workgroup_size(64)
fn gather(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    atomicStore(&sums[8u * i + 7u], 0);
    let zone = u32(zone_of(i));
    let m = moved[i];
    let way = FINE * (m.xyz + lifted[i].xyz);
    let r = FINE * (origin[i].xyz - origin[zone].xyz);
    // Held vertices lead their zone.
    var mass = 1000.;
    if m.w > 0. { mass = tune.heaviest / m.w; }
    let at = OF_ZONE * zone;
    add_total(at, mass);
    add_total3(at + 3u, mass * way);
    add_total3(at + 12u, mass * r);
    add_total3(at + 21u, mass * cross(r, way));
    add_total3(at + 30u, mass * r * r);
    add_total3(at + 39u, mass * r * r.yzx);
}

/// The rigid motion with the momentum and the spin of the zone.
@compute @workgroup_size(64)
fn carry(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x || moved[i].w == 0. { return; }
    let zone = u32(zone_of(i));
    let at = OF_ZONE * zone;
    let mass = total(at);
    // Alone in its zone.
    if zone == i && abs(mass - tune.heaviest / moved[i].w) < 1e-6 { return; }
    let way = total3(at + 3u) / mass;
    let center = total3(at + 12u) / mass;
    let spin = total3(at + 21u) - mass * cross(center, way);
    let square = total3(at + 30u) - mass * center * center;
    let mixed = total3(at + 39u) - mass * center * center.yzx; // xy, yz, zx
    let whole = square.x + square.y + square.z;
    // A little more inertia than it has, so that a zone in one line has some.
    let lean = 1e-4 * whole + 1e-9;
    let a = vec3f(whole - square.x + lean, -mixed.x, -mixed.z);
    let b = vec3f(-mixed.x, whole - square.y + lean, -mixed.y);
    let c = vec3f(-mixed.z, -mixed.y, whole - square.z + lean);
    let bc = cross(b, c);
    var turn = vec3f(dot(spin, bc), dot(a, cross(spin, c)), dot(a, cross(b, spin))) / dot(a, bc);
    if atomicLoad(&zones[at + STIFF]) != 0 { turn = vec3f(0.); }
    let r = FINE * (origin[i].xyz - origin[zone].xyz) - center;
    let step = grid();
    let whole_way = round((way + cross(turn, r)) / FINE / step) * step;
    moved[i] = vec4f(whole_way - lifted[i].xyz, moved[i].w);
    lifted[i].w = max(lifted[i].w, SHARE);
}

@compute @workgroup_size(64)
fn clear_totals(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    for (var k = 0u; k < 48u; k++) { atomicStore(&zones[OF_ZONE * i + k], 0); }
}

/// Ends the substep. The lift moves the cloth but not its speed.
@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i == 0u && atomicLoad(&counts[CUTS]) > atomicLoad(&counts[TIED]) {
        atomicMax(&status[CROSSING], atomicLoad(&counts[CUTS]) - atomicLoad(&counts[TIED]));
        fail(FAIL_CAPACITY);
    }
    if i >= u.counts.x { return; }
    var p = x[i].xyz;
    if lifted[i].w > 0. {
        let way = way_of(i, grid());
        p = origin[i].xyz + way;
        x[i] = vec4f(p, moved[i].w);
        repair[i] = vec4f(way - moved[i].xyz, 0.);
    }
    let astray = distance(p, expected(i, 1u));
    // Lists that were too short lost some contacts at random. Such a run must leave
    // nothing behind, or the next one would not repeat.
    let whole = atomicLoad(&status[4]) == 0u && atomicLoad(&status[5]) == 0u
        && atomicLoad(&status[NEED_PAIRS]) <= arrayLength(&pairs)
        && atomicLoad(&status[NEED_CONTACTS]) <= arrayLength(&contacts)
        && atomicLoad(&status[NEED_CUTS]) <= arrayLength(&cuts);
    if whole && astray > searched[i][0].w && atomicLoad(&status[CROSSING]) == 0u {
        // Pairs may have been missed. The next run looks further from here.
        slack[i] = 1.5 * astray;
        atomicStore(&status[STRAY], 1u);
        fail(FAIL_CAPACITY);
    }
}
