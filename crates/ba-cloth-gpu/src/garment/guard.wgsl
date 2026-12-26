// The last word of a substep: no vertex passes through a triangle and no edge
// through an edge on the straight way from `origin` to the end of the substep.

/// Clamps late contact/fence/guard movement to the searched path and flags
/// `OVER_PUSHED` if any vertex moved further than `NEAR` foresaw, so `check`
/// widens to all `PAIRS` in-substep without re-running the frame.
@compute @workgroup_size(64)
fn keep_in_path(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    atomicStore(&sums[8u * i + 7u], 0);
    if moved[i].w == 0. || lifted[i].w == 0. { return; }
    let o = origin[i].xyz;
    let anchor = x[i].xyz;
    let shove = distance(o + way_of(i), anchor);
    if shove > tune.reach + slack[i].y {
        atomicStore(&counts[OVER_PUSHED], 1u);
    }
}

@compute @workgroup_size(64)
fn check(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let place = item(group, groups, local);
    let all_pairs = atomicLoad(&counts[OVER_PUSHED]) > 0u;
    let limit_n = select(atomicLoad(&counts[NEAR]), atomicLoad(&counts[PAIRS]), all_pairs);
    if place >= limit_n { return; }
    var i = place;
    if !all_pairs { i = near[place]; }
    let pair = pairs[i];
    let edge = (pair.ids.x & EDGES) != 0u;
    let ids = vec4u(pair.ids.x & ~EDGES, pair.ids.yzw);
    // Where no contact changed the way, it was found clear before.
    if lifted[ids.x].w + lifted[ids.y].w + lifted[ids.z].w + lifted[ids.w].w == 0. { return; }
    if caught(ids, edge) { return; }
    // Nothing can part what is held on both sides.
    if moved[ids.x].w + moved[ids.y].w + moved[ids.z].w + moved[ids.w].w == 0. { return; }
    let o = origin[ids.x].xyz;
    let p = mat4x3f(vec3f(0.), origin[ids.y].xyz - o, origin[ids.z].xyz - o, origin[ids.w].xyz - o);
    let d = way_of(ids.x);
    let ways = mat4x3f(vec3f(0.), way_of(ids.y) - d, way_of(ids.z) - d, way_of(ids.w) - d);
    if all(ways[1] == vec3f(0.)) && all(ways[2] == vec3f(0.)) && all(ways[3] == vec3f(0.)) { return; }
    let q = p + ways;
    let least = 4. * tune.grid;
    if slab(pair.axis, p, edge) > LITTLE * least && slab(pair.axis, q, edge) > least { return; }
    let first = p * closest(p, edge);
    let last = q * closest(q, edge);
    let plane = part(p, q, edge, first, last, LITTLE * least);
    if plane.after > least {
        pairs[i].axis = plane.n;
        return;
    }
    let last_n = unit(last);
    if turns(p, q, edge, unit(first), last_n, least) { return; }
    if plane.after > -1e29 && turns(p, q, edge, plane.n, last_n, least) { return; }
    // Cloth that starts in one place has no side yet; its contacts part it.
    if plane.after < -1e29 {
        atomicAdd(&status[STATUS_TOUCHING], 1u);
        return;
    }
    let k = atomicAdd(&counts[CUTS], 1u);
    if k >= tune.room.z { return; }
    if atomicLoad(&counts[TIED]) > 0u {
        // Vertices take the straight way where a turn would take the arc. Too much
        // for a gap that is this small, so the zone stops turning.
        let own = vec4u(zone_of(ids.x), zone_of(ids.y), zone_of(ids.z), zone_of(ids.w));
        if all(own == own.xxxx) { atomicStore(&zones[OF_ZONE * own.x + STIFF], 1u); }
    }
    // Leave some room, or the next substep starts from features that touch.
    let has_held = moved[ids.x].w == 0. || moved[ids.y].w == 0. || moved[ids.z].w == 0. || moved[ids.w].w == 0.;
    let room = max(0.5 * min(plane.before, 2. * traits[ids.x].x), select(1.5, 2.0, has_held) * least);
    cuts[k] = Cut(pair.ids, plane.n, room);
    for (var c = 0u; c < 4u; c++) { atomicAdd(&sums[8u * ids[c] + 7u], 1); }
}

struct CutStep { n: vec3f, short: vec4f }

fn solve_cut(c: Cut, ids: vec4u, edge: bool, w: vec4f) -> CutStep {
    // Held vertices count as very heavy; they do not take their share.
    let free = max(w.x, max(w.y, max(w.z, w.w)));
    let mass = 1. / max(w, vec4f(1e-5 * free));
    let side = select(vec4f(1., -1., -1., -1.), vec4f(1., 1., -1., -1.), edge);
    let o = origin[ids.x].xyz;
    let d = moved[ids.x].xyz + lifted[ids.x].xyz;
    var q: array<vec3f, 4>;
    for (var k = 0u; k < 4u; k++) {
        q[k] = origin[ids[k]].xyz - o + (moved[ids[k]].xyz + lifted[ids[k]].xyz - d);
    }
    var n = c.n;
    if any(w == vec4f(0.)) {
        // When both sides contain a held vertex that rotated past the fixed
        // plane (e.g. a rotating pinned bar), tilt the plane minimally so the
        // held vertices remain parted by `c.gap` at the end of the substep.
        var pos_pin = 4u;
        var neg_pin = 4u;
        var pos_h = 1e30;
        var neg_h = -1e30;
        for (var k = 0u; k < 4u; k++) {
            if w[k] == 0. {
                let hk = dot(n, q[k]);
                if side[k] > 0. && hk < pos_h { pos_h = hk; pos_pin = k; }
                if side[k] < 0. && hk > neg_h { neg_h = hk; neg_pin = k; }
            }
        }
        if pos_pin < 4u && neg_pin < 4u && pos_h - neg_h < c.gap {
            let dp = q[pos_pin] - q[neg_pin];
            let len2 = dot(dp, dp);
            if len2 > c.gap * c.gap {
                let len = sqrt(len2);
                let u_dp = dp / len;
                let perp = n - dot(n, u_dp) * u_dp;
                let pl = length(perp);
                let s = c.gap / len;
                let co = sqrt(max(1. - s * s, 0.));
                if pl > 1e-12 { n = co * (perp / pl) + s * u_dp; } else { n = u_dp; }
            }
        }
    }
    var h: vec4f;
    var lo = 1e30;
    var hi = -1e30;
    var min_level = -1e30;
    var max_level = 1e30;
    for (var k = 0u; k < 4u; k++) {
        h[k] = dot(n, q[k]);
        if side[k] > 0. { lo = min(lo, h[k]); } else { hi = max(hi, h[k]); }
        if w[k] == 0. {
            if side[k] > 0. { max_level = min(max_level, h[k] - 0.5 * c.gap); }
            else { min_level = max(min_level, h[k] + 0.5 * c.gap); }
        }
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
    if min_level <= max_level {
        level = clamp(level, min_level, max_level);
        short = max(side * (level - h) + 0.5 * c.gap, vec4f(0.));
    }
    return CutStep(n, short);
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
    var most = 1;
    for (var k = 0u; k < 4u; k++) {
        if w[k] > 0. { most = max(most, atomicLoad(&sums[8u * ids[k] + 7u])); }
    }
    let side = select(vec4f(1., -1., -1., -1.), vec4f(1., 1., -1., -1.), edge);
    let s = solve_cut(c, ids, edge, w);
    for (var k = 0u; k < 4u; k++) {
        if w[k] > 0. { add_motion(ids[k], side[k] * s.short[k] / f32(most) * s.n); }
    }
}

/// A stiff zone cannot rotate to match held vertices that move differently (or
/// are not snapped to `tune.grid`), so shift its free vertices clear of them.
/// When only one side of the cut has free vertices to move, translate all free
/// vertices of the zone together so they stay mutually rigid.
@compute @workgroup_size(64)
fn cut_held(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[CUTS]) { return; }
    let c = cuts[i];
    let edge = (c.ids.x & EDGES) != 0u;
    let ids = vec4u(c.ids.x & ~EDGES, c.ids.yzw);
    let w = vec4f(moved[ids.x].w, moved[ids.y].w, moved[ids.z].w, moved[ids.w].w);
    if !any(w == vec4f(0.)) || all(w == vec4f(0.)) { return; }
    let own = vec4u(zone_of(ids.x), zone_of(ids.y), zone_of(ids.z), zone_of(ids.w));
    if !all(own == own.xxxx) || atomicLoad(&zones[OF_ZONE * own.x + STIFF]) == 0u { return; }
    let side = select(vec4f(1., -1., -1., -1.), vec4f(1., 1., -1., -1.), edge);
    let s = solve_cut(c, ids, edge, w);
    var pos = 0.;
    var neg = 0.;
    for (var k = 0u; k < 4u; k++) {
        if w[k] > 0. {
            if side[k] > 0. { pos = max(pos, s.short[k]); } else { neg = max(neg, s.short[k]); }
        }
    }
    if (pos > 0.) != (neg > 0.) {
        let shift = select(-neg, pos, pos > 0.) * s.n;
        let q = vec3i(round(shift / UNIT));
        let at = 8u * own.x;
        atomicAdd(&sums[at + 3u], 1);
        atomicAdd(&sums[at + 4u], q.x);
        atomicAdd(&sums[at + 5u], q.y);
        atomicAdd(&sums[at + 6u], q.z);
        return;
    }
    for (var k = 0u; k < 4u; k++) {
        if w[k] > 0. && s.short[k] > 0. {
            atomicAdd(&sums[8u * ids[k] + 7u], 1);
            add_motion(ids[k], side[k] * s.short[k] * s.n);
        }
    }
}

@compute @workgroup_size(64)
fn yield_held(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x || moved[i].w == 0. { return; }
    let zat = 8u * zone_of(i);
    let zn = atomicLoad(&sums[zat + 3u]);
    if zn > 0 {
        let zshift = UNIT * vec3f(vec3i(
            atomicLoad(&sums[zat + 4u]),
            atomicLoad(&sums[zat + 5u]),
            atomicLoad(&sums[zat + 6u]),
        )) / f32(zn);
        moved[i] += vec4f(round(zshift / tune.grid) * tune.grid, 0.);
        lifted[i].w = max(lifted[i].w, SHARE);
    }
    let n = atomicExchange(&sums[8u * i + 7u], 0);
    if n > 0 {
        moved[i] += vec4f(take(i) / f32(n), 0.);
        lifted[i].w = max(lifted[i].w, SHARE);
    }
}

fn clear_held_shift(i: u32) {
    let at = 8u * i;
    if atomicLoad(&sums[at + 3u]) != 0 {
        atomicStore(&sums[at + 3u], 0);
        atomicStore(&sums[at + 4u], 0);
        atomicStore(&sums[at + 5u], 0);
        atomicStore(&sums[at + 6u], 0);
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

fn zone_of(i: u32) -> u32 { return atomicLoad(&zones[OF_ZONE * i + ZONE]); }

@compute @workgroup_size(64)
fn untie(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    atomicStore(&zones[OF_ZONE * i + ZONE], i);
    atomicStore(&zones[OF_ZONE * i + TIE], i);
    atomicStore(&zones[OF_ZONE * i + STIFF], 0u);
}

@compute @workgroup_size(64)
fn tie(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[CUTS]) { return; }
    let c = cuts[i].ids;
    let ids = vec4u(c.x & ~EDGES, c.yzw);
    let own = vec4u(zone_of(ids.x), zone_of(ids.y), zone_of(ids.z), zone_of(ids.w));
    let least = min(min(own.x, own.y), min(own.z, own.w));
    for (var k = 0u; k < 4u; k++) {
        atomicMin(&zones[OF_ZONE * ids[k] + TIE], least);
        atomicMin(&zones[OF_ZONE * own[k] + TIE], least);
    }
}

@compute @workgroup_size(64)
fn shorten(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    let next = atomicLoad(&zones[OF_ZONE * i + TIE]);
    atomicStore(&zones[OF_ZONE * i + ZONE], atomicLoad(&zones[OF_ZONE * next + TIE]));
}

const ZONE_WORD: f32 = 4294967296.; // 2^32
const ZONE_FIXED: f32 = 17179869184.; // 2^34, in metres

/// Sums over a zone are whole numbers of 64 bits (two `u32` words, as in
/// `body.wgsl`), so neither the order nor the size of the zone changes them.
fn add_total(at: u32, value: f32) {
    // Split the magnitude before negating in two's complement: adding 2^32 to a
    // small negative f32 would drop its bottom 8 bits and round [-128, -1] to
    // 2^32 (out of range for u32).
    let mag = round(abs(value) * ZONE_FIXED);
    if mag == 0. { return; }
    let hi_f = floor(mag / ZONE_WORD);
    var lo = u32(mag - hi_f * ZONE_WORD);
    var hi = u32(hi_f);
    if value < 0. {
        lo = ~lo + 1u;
        hi = ~hi + u32(lo == 0u);
    }
    let before = atomicAdd(&zones[at], lo);
    let more = hi + u32(before + lo < before);
    if more != 0u { atomicAdd(&zones[at + 1u], more); }
}

fn total(at: u32) -> f32 {
    let lo = atomicLoad(&zones[at]);
    let hi = atomicLoad(&zones[at + 1u]);
    // Explicit fma avoids non-deterministic rounding of NoContraction-decorated
    // multiply-add sequences in carry on NVIDIA Blackwell Vulkan drivers.
    if (hi & 0x80000000u) != 0u {
        let nlo = ~lo + 1u;
        let nhi = ~hi + u32(nlo == 0u);
        return -fma(f32(nhi), ZONE_WORD, f32(nlo)) / ZONE_FIXED;
    }
    return fma(f32(hi), ZONE_WORD, f32(lo)) / ZONE_FIXED;
}

fn add_total3(at: u32, value: vec3f) {
    add_total(at, value.x);
    add_total(at + 2u, value.y);
    add_total(at + 4u, value.z);
}

fn total3(at: u32) -> vec3f { return vec3f(total(at), total(at + 2u), total(at + 4u)); }

@compute @workgroup_size(64)
fn gather(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    atomicStore(&sums[8u * i + 7u], 0);
    clear_held_shift(i);
    let zone = zone_of(i);
    let m = moved[i];
    let way = m.xyz + lifted[i].xyz;
    let r = origin[i].xyz - origin[zone].xyz;
    // Held vertices lead their zone.
    var mass = 1000.;
    if m.w > 0. { mass = tune.heaviest / m.w; }
    let at = OF_ZONE * zone;
    add_total(at, mass);
    add_total3(at + 2u, mass * way);
    add_total3(at + 8u, mass * r);
    add_total3(at + 14u, mass * cross(r, way));
    add_total3(at + 20u, mass * r * r);
    add_total3(at + 26u, mass * r * r.yzx);
}

/// The rigid motion with the momentum and the spin of the zone.
@compute @workgroup_size(64)
fn carry(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x || moved[i].w == 0. { return; }
    let zone = zone_of(i);
    let at = OF_ZONE * zone;
    let mass = total(at);
    if !(mass > 0.) { return; }
    // Alone in its zone.
    if zone == i && abs(mass - tune.heaviest / moved[i].w) < 1e-6 { return; }
    let way = total3(at + 2u) / mass;
    let center = total3(at + 8u) / mass;
    let spin = fma(vec3f(-mass), cross(center, way), total3(at + 14u));
    let square = max(fma(vec3f(-mass) * center, center, total3(at + 20u)), vec3f(0.));
    let mixed = fma(vec3f(-mass) * center, center.yzx, total3(at + 26u)); // xy, yz, zx
    let whole = square.x + square.y + square.z;
    var turn = vec3f(0.);
    if atomicLoad(&zones[at + STIFF]) == 0u && whole > 1e-15 {
        // Normalize by `whole` so `dot(a, bc)` neither underflows nor overflows f32.
        let sq = square / whole;
        let mx = mixed / whole;
        let sp = spin / whole;
        // A little more inertia than it has, so that a zone in one line has some.
        let lean = 1e-4;
        let a = vec3f((1. + lean) - sq.x, -mx.x, -mx.z);
        let b = vec3f(-mx.x, (1. + lean) - sq.y, -mx.y);
        let c = vec3f(-mx.z, -mx.y, (1. + lean) - sq.z);
        let bc = cross(b, c);
        let det = dot(a, bc);
        if det > 1e-8 {
            turn = vec3f(dot(sp, bc), dot(a, cross(sp, c)), dot(a, cross(b, sp))) / det;
        }
    }
    let r = origin[i].xyz - origin[zone].xyz - center;
    let step = tune.grid;
    // Exact Rodrigues rotation keeps large zone spins from stretching edges by
    // sqrt(1 + |turn|^2) or gaining kinetic energy; linear momentum is still
    // preserved because r is relative to the zone centre of mass.
    let angle = length(turn);
    var rot = cross(turn, r);
    if angle > 1e-3 {
        let axis = turn / angle;
        let kxr = cross(axis, r);
        let half_s = sin(0.5 * angle);
        rot = fma(vec3f(sin(angle)), kxr, (2. * half_s * half_s) * cross(axis, kxr));
    }
    let whole_way = round((way + rot) / step) * step;
    moved[i] = vec4f(whole_way - lifted[i].xyz, moved[i].w);
    lifted[i].w = max(lifted[i].w, SHARE);
}

@compute @workgroup_size(64)
fn clear_totals(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    for (var k = 0u; k < ZONE; k++) { atomicStore(&zones[OF_ZONE * i + k], 0u); }
}

/// Nothing may be learned from a run that has gone wrong already.
/// `plan_watch` and `plan_finish` fold `FAIL_CAPACITY` and `STATUS_CROSSING`
/// into `counts[GIVEN_UP]` in a prior dispatch, so vertices in `watch` and
/// `finish` never race with each other's `fail(FAIL_CAPACITY)` writes.
fn given_up() -> bool {
    return atomicLoad(&counts[GIVEN_UP]) > 0u
        || atomicLoad(&status[STATUS_CROSSING]) > 0u
        // Lists of contacts with bodies that were too short lost some at random.
        || atomicLoad(&status[STATUS_BODY_LINKS]) > 0u
        || atomicLoad(&status[STATUS_BODY_TOUCHES]) > 0u
        || atomicLoad(&status[STATUS_NEED_PAIRS]) > tune.room.x
        || atomicLoad(&status[STATUS_NEED_CONTACTS]) > tune.room.y
        || atomicLoad(&status[STATUS_NEED_CUTS]) > tune.room.z
        || atomicLoad(&status[STATUS_NEED_MEETS]) > tune.room.w;
}

/// Whether the search still covered this vertex.
fn watch_path(i: u32, p: vec3f) {
    if given_up() { return; }
    let away = astray(i, p);
    let room = searched[i][0].w;
    // More room before it is needed, so that few frames have to run again.
    if away > 0.7 * room {
        atomicAdd(&status[STATUS_CLOSE], 1u);
        let was_wild = slack[i].x < 0.;
        let known = abs(slack[i].x);
        let want = max(known + 0.5 * tune.slack, 2. * away - tune.slack);
        let wild = want > tune.most && tune.every > 1u && (was_wild || away > room);
        if wild && !was_wild {
            atomicAdd(&status[STATUS_WILD], 1u);
        }
        slack[i].x = select(want, -want, wild);
    }
    if away > room {
        atomicAdd(&status[STATUS_STRAY], 1u);
        // Force a clean re-search on the next substep.
        searched[i][1].w = 0.;
    }
}

/// Ends a substep in which nothing was near. `plan_watch` ran strictly before.
@compute @workgroup_size(256)
fn watch(@builtin(global_invocation_id) id: vec3u) {
    if id.x < u.counts.x { watch_path(id.x, x[id.x].xyz); }
}

/// Ends the substep. The lift moves the cloth but not its speed. `plan_finish`
/// ran strictly before to record crossings and reset per-substep counters.
@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    var p = x[i].xyz;
    if atomicLoad(&counts[SETTLED]) != 0u && lifted[i].w > 0. && moved[i].w > 0. {
        let way = way_of(i);
        // What a body or the guard took back must not add up from substep to
        // substep: there is no way for it to go.
        if abs(dot(moved[i].xyz, SKEW) - pushed[i].w) > 0.1 * length(pushed[i].xyz) { pushed[i] *= 0.7; }
        let shove = distance(origin[i].xyz + way, p);
        // Pairs further apart than this were not looked at.
        let foreseen = tune.reach + slack[i].y;
        let bad = given_up();
        if shove > 0.7 * foreseen && !bad { slack[i].y = 2. * shove; }
        if shove > foreseen && !bad {
            atomicAdd(&status[STATUS_PUSHED], 1u);
        }
        p = origin[i].xyz + way;
        x[i] = vec4f(p, moved[i].w);
        repair[i] = vec4f(way - moved[i].xyz, 0.);
    }
    atomicStore(&sums[8u * i + 7u], 0);
    clear_held_shift(i);
    watch_path(i, p);
}
