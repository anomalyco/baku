// Cloth against cloth: search for near pairs, contacts, and their solution.

// Search ---------------------------------------------------------------------

var<workgroup> group_mean: array<atomic<i32>, 4>;
var<workgroup> group_widest: atomic<u32>;

fn in_mean(x: f32) -> i32 {
    return i32(round(clamp(x / f32(u.counts.x), -1., 1.) / COARSE));
}

/// Straight path that the search covers, one per vertex, seen from the usual
/// motion of all cloth. Also empties the hash table for the contacts to keep.
@compute @workgroup_size(64)
fn aim(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    for (var k = 0u; k < 4u; k++) { if local == k { atomicStore(&group_mean[k], 0); } }
    if local == 0u { atomicStore(&group_widest, 0u); }
    workgroupBarrier();
    let i = item(group, groups, local);
    let start = u.counts.z == 0u;
    // A frame that runs again starts from the contacts its first run has kept.
    if i < places_len() && !(start && tune.first == 0u) { atomicStore(&places[i], 0u); }
    if i == 0u {
        atomicStore(&counts[PAIRS], 0u);
        atomicStore(&counts[KEPT], 0u);
        atomicStore(&counts[MEETS], 0u);
        atomicStore(&counts[SINCE], u.counts.z);
        atomicStore(&counts[OVER_PUSHED], 0u);
        if start {
            atomicStore(&counts[CONTACTS], 0u);
            atomicStore(&counts[CUTS], 0u);
            atomicStore(&counts[TIED], 0u);
            atomicStore(&counts[ROUND], 0u);
            atomicStore(&counts[GIVEN_UP], 0u);
            atomicStore(&counts[NEAR], 0u);
            atomicStore(&counts[SETTLED], 0u);
            atomicStore(&counts[STRAYED], 0u);
        }
        atomicAdd(&status[STATUS_SEARCHES], 1u);
    }
    if i < u.counts.x {
        if start {
            // A run that was given up may have left some.
            for (var k = 0u; k < 8u; k++) { atomicStore(&sums[8u * i + k], 0); }
            // Never within a frame, unless `slack` was restored from the frame checkpoint.
            if tune.decay == 1u { slack[i] *= 0.8; }
            if slack[i].x < 0. {
                // It strayed far. Few such vertices look far around, many search more often.
                slack[i].x = select(-slack[i].x, tune.most, tune.shorter == 1u);
            }
        }
        // Use this substep's actual post-physics, post-body displacement so the
        // search covers `x[i]` immediately instead of guessing from `v[i]`.
        let way = x[i].xyz - origin[i].xyz;
        var against = way - tune.mean;
        let speed_against = length(against) * u.time.z;
        let next_turn = tune.every - (u.counts.z % tune.every);
        var steps = min(next_turn, u.counts.w - u.counts.z);
        // Do not extrapolate a single huge jump across many substeps; `check_stray`
        // will re-search on the next substep once `elapsed > steps`.
        if steps > 1u && length(against) * f32(steps) > 4. * tune.most {
            steps = 1u;
        }
        if steps > 1u {
            // A vertex that shook on the spot since the last search will go on so.
            let old = searched[i];
            let gone = origin[i].xyz - old[0].xyz - old[1].w * tune.mean;
            if length(gone) < length(gone - old[1].w * old[1].xyz) { against = vec3f(0.); }
        }
        let tangle_pad = select(0., tune.recovery * u.gravity.w, tune.tangled != 0u);
        // An impact can stop a vertex completely (up to `length(against)`).
        let impact_pad = min(length(against), tune.most);
        let base_room = tune.slack + abs(slack[i].x) + impact_pad + tangle_pad;
        let cur_away = distance(x[i].xyz, origin[i].xyz + against + tune.mean);
        let room = max(base_room, cur_away + tune.slack + tangle_pad);
        searched[i] = array(vec4f(origin[i].xyz, room), vec4f(against, f32(steps)));
        if start {
            let speed = way * u.time.z;
            for (var k = 0u; k < 3u; k++) { atomicAdd(&group_mean[k], in_mean(speed[k])); }
            atomicAdd(&group_mean[3], in_mean(speed_against));
            let p = abs(x[i].xyz);
            atomicMax(&group_widest, u32(min(max(p.x, max(p.y, p.z)), 1e6)) + 1u);
        }
    }
    workgroupBarrier();
    if local == 0u && start {
        for (var k = 0u; k < 4u; k++) {
            atomicAdd(&status[STATUS_MEAN + k], bitcast<u32>(atomicLoad(&group_mean[k])));
        }
        atomicMax(&status[STATUS_WIDEST], atomicLoad(&group_widest));
    }
}

/// Checks on non-scheduled substeps whether any vertex's pre-contact position
/// left its searched path, recording strayed vertices for in-substep recovery.
@compute @workgroup_size(256)
fn check_stray(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let from_ = searched[i];
    let elapsed = f32(u.counts.z - atomicLoad(&counts[SINCE]) + 1u);
    let away = distance(x[i].xyz, from_[0].xyz + elapsed * (from_[1].xyz + tune.mean));
    if elapsed <= from_[1].w && away <= from_[0].w { return; }
    let slot = atomicAdd(&counts[STRAYED], 1u);
    // Record in the unused zone-sum slot (cleared by `clear_totals` before zones).
    atomicStore(&zones[OF_ZONE * slot], i);
    if atomicLoad(&counts[GIVEN_UP]) == 0u
        && (atomicLoad(&status[STATUS_FLAGS]) & FAIL_CAPACITY) == 0u {
        atomicAdd(&status[STATUS_STRAY], 1u);
        if elapsed <= from_[1].w {
            let known = abs(slack[i].x);
            let want = max(known + 0.5 * tune.slack, 1.5 * away - tune.slack);
            if want > tune.most && tune.every > 1u {
                atomicAdd(&status[STATUS_WILD], 1u);
                slack[i].x = tune.most;
            } else {
                slack[i].x = want;
            }
        }
    }
}

fn places_len() -> u32 {
    return select(tune.places.y, tune.places.x, u.counts.z == 0u);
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
    if i >= atomicLoad(&counts[LAST]) { return; }
    let c = contacts[i].pair;
    let push = pushes[c];
    if all(push.xyz == vec3f(0.)) { return; }
    let k = atomicAdd(&counts[KEPT], 1u);
    let ids = pairs[c].ids;
    kept[k] = array(ids, bitcast<vec4u>(push));
    let mask = places_len() - 1u;
    var at = place(ids) & mask;
    loop {
        let seen = atomicCompareExchangeWeak(&places[at], 0u, k + 1u);
        if seen.exchanged { break; }
        if seen.old_value != 0u { at = (at + 1u) & mask; }
    }
}

fn kept_push(ids: vec4u) -> vec4f {
    let mask = places_len() - 1u;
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

fn pair_in_band(edge: bool, p: mat4x3f, q: mat4x3f, band: f32, thick: f32, nearest: f32) -> bool {
    var lo = min(p[0], q[0]);
    var hi = max(p[0], q[0]);
    var from_ = min(min(p[2], q[2]), min(p[3], q[3]));
    var to_ = max(max(p[2], q[2]), max(p[3], q[3]));
    let lo1 = min(p[1], q[1]);
    let hi1 = max(p[1], q[1]);
    if edge {
        lo = min(lo, lo1);
        hi = max(hi, hi1);
    } else {
        from_ = min(from_, lo1);
        to_ = max(to_, hi1);
    }
    if any(lo - to_ > vec3f(band)) || any(from_ - hi > vec3f(band)) { return false; }
    let least = band - (1. + AHEAD) * thick + notice(thick, nearest);
    return all(parted(p, q, edge, least) == vec3f(0.));
}

fn note_late(ids: vec4u, edge: bool, query: u32, other: u32, p: mat4x3f, way: mat4x3f, band: f32, old_band: f32, old_face_apart: bool, thick: f32) {
    let q = p + way;
    let nearest = limit(query, other);
    if !pair_in_band(edge, p, q, band, thick, nearest) { return; }
    if !old_face_apart && pair_in_band(edge, p, q, old_band, thick, nearest) { return; }
    let k = atomicAdd(&counts[PAIRS], 1u);
    if k >= tune.room.x { return; }
    var pair = Pair(ids, unit(p * closest(p, edge)), pack2x16float(1e3 * vec2f(min(nearest, 60.), notice(thick, nearest))));
    if edge { pair.ids.x |= EDGES; }
    pushes[k] = vec4f(0.);
    pairs[k] = pair;
}

fn note(ids: vec4u, edge: bool, query: u32, other: u32, p: mat4x3f, way: mat4x3f, band: f32, thick: f32) {
    // Most are apart along an axis of the world.
    let q = p + way;
    var lo = min(p[0], q[0]);
    var hi = max(p[0], q[0]);
    var from_ = min(min(p[2], q[2]), min(p[3], q[3]));
    var to_ = max(max(p[2], q[2]), max(p[3], q[3]));
    let lo1 = min(p[1], q[1]);
    let hi1 = max(p[1], q[1]);
    if edge {
        lo = min(lo, lo1);
        hi = max(hi, hi1);
    } else {
        from_ = min(from_, lo1);
        to_ = max(to_, hi1);
    }
    if any(lo - to_ > vec3f(band)) || any(from_ - hi > vec3f(band)) { return; }
    let nearest = limit(query, other);
    let least = band - (1. + AHEAD) * thick + notice(thick, nearest);
    if any(parted(p, q, edge, least) != vec3f(0.)) { return; }
    let k = atomicAdd(&counts[PAIRS], 1u);
    if k >= tune.room.x { return; }
    var pair = Pair(ids, unit(p * closest(p, edge)), pack2x16float(1e3 * vec2f(min(nearest, 60.), notice(thick, nearest))));
    if edge { pair.ids.x |= EDGES; }
    pushes[k] = kept_push(pair.ids);
    pairs[k] = pair;
}

fn lowest(v: vec3f) -> f32 { return min(v.x, min(v.y, v.z)); }
fn highest(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }

/// All pairs between two faces. Every vertex and every edge is listed by one
/// face, so each pair comes up once.
fn meet(f: u32, g: u32) {
    let one = faces[f];
    let two = faces[g];
    if parts_ignored(one.part, two.part) { return; }
    let ids = array(one.ids.x, one.ids.y, one.ids.z, two.ids.x, two.ids.y, two.ids.z);
    var at: array<vec3f, 6>;
    var way: array<vec3f, 6>;
    var room: array<f32, 6>;
    var half: array<f32, 6>;
    var own: array<u32, 6>;
    let o = searched[ids[0]][0].xyz;
    for (var k = 0u; k < 6u; k++) {
        let path = searched[ids[k]];
        let trait_ = traits[ids[k]];
        at[k] = path[0].xyz - o;
        way[k] = path[1].xyz * path[1].w;
        room[k] = path[0].w;
        half[k] = trait_.x;
        own[k] = bitcast<u32>(trait_.w);
    }
    // Layers that lie on each other are apart across one of the two faces.
    let widest = max(half[0], max(half[1], half[2])) + max(half[3], max(half[4], half[5]));
    let band = (1. + AHEAD) * widest + max(room[0], max(room[1], room[2])) + max(room[3], max(room[4], room[5]));
    let one_p = mat3x3f(at[0], at[1], at[2]);
    let two_p = mat3x3f(at[3], at[4], at[5]);
    let one_way = mat3x3f(way[0], way[1], way[2]);
    let two_way = mat3x3f(way[3], way[4], way[5]);
    for (var side = 0u; side < 2u; side++) {
        let k = 3u * side;
        let n = unit(cross(at[k + 1u] - at[k], at[k + 2u] - at[k]));
        let a = n * one_p;
        let b = n * two_p;
        let a_end = a + n * one_way;
        let b_end = b + n * two_way;
        let up = min(lowest(a) - highest(b), lowest(a_end) - highest(b_end));
        let down = min(lowest(b) - highest(a), lowest(b_end) - highest(a_end));
        if max(up, down) > band { return; }
    }
    for (var side = 0u; side < 2u; side++) {
        let a = 3u * side;
        let b = 3u - a;
        let corners = select(two.corners, one.corners, side == 0u);
        let thin = max(half[b], max(half[b + 1u], half[b + 2u]));
        let slack_b = max(room[b], max(room[b + 1u], room[b + 2u]));
        for (var k = 0u; k < 3u; k++) {
            let i = a + k;
            if (corners >> k & 1u) == 0u || own[i] == own[b] || own[i] == own[b + 1u] || own[i] == own[b + 2u] { continue; }
            let thick = half[i] + thin;
            note(vec4u(ids[i], ids[b], ids[b + 1u], ids[b + 2u]), false, ids[i], select(f, g, side == 0u),
                mat4x3f(at[i], at[b], at[b + 1u], at[b + 2u]), mat4x3f(way[i], way[b], way[b + 1u], way[b + 2u]),
                (1. + AHEAD) * thick + room[i] + slack_b, thick);
        }
    }
    for (var k = 0u; k < 3u; k++) {
        if (one.sides[k] & EDGES) != 0u { continue; }
        let a = k;
        let b = (k + 1u) % 3u;
        for (var l = 0u; l < 3u; l++) {
            if (two.sides[l] & EDGES) != 0u { continue; }
            let c = 3u + l;
            let d = 3u + (l + 1u) % 3u;
            if own[a] == own[c] || own[a] == own[d] || own[b] == own[c] || own[b] == own[d] { continue; }
            let thick = max(half[a], half[b]) + max(half[c], half[d]);
            note(vec4u(ids[a], ids[b], ids[c], ids[d]), true, u.counts.x + one.sides[k], two.sides[l],
                mat4x3f(at[a], at[b], at[c], at[d]), mat4x3f(way[a], way[b], way[c], way[d]),
                (1. + AHEAD) * thick + max(room[a], room[b]) + max(room[c], room[d]), thick);
        }
    }
}

/// One walk through the boxes for four faces that lie together. What it finds is
/// looked at in a second pass, or the longest walk would hold up all others.
@compute @workgroup_size(64)
fn find(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let first = tune.leaves + 4u * item(group, groups, local);
    let end = tune.leaves + u.counts.y;
    if first >= end { return; }
    // The boxes hold the paths and the slack of their faces.
    let reach = 2. * (1. + AHEAD) * tune.reach;
    var lo = vec3f(3e38);
    var hi = vec3f(-3e38);
    for (var m = first; m < min(first + 4u, end); m++) {
        lo = min(lo, nodes[m].lo - reach);
        hi = max(hi, nodes[m].hi + reach);
    }
    var n = 0u;
    loop {
        let node = nodes[n];
        let hit = bvh_overlaps(node, lo, hi);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            for (var m = first; m < min(first + 4u, n); m++) {
                let own = nodes[m];
                if bvh_overlaps(node, own.lo - reach, own.hi + reach) {
                    let slot = atomicAdd(&counts[MEETS], 1u);
                    if slot < tune.room.w {
                        near[2u * slot] = own.primitive;
                        near[2u * slot + 1u] = node.primitive;
                    }
                }
            }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
}

@compute @workgroup_size(64)
fn compare(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i < atomicLoad(&counts[MEETS]) { meet(near[2u * i], near[2u * i + 1u]); }
}

/// Appends only pairs newly brought within reach after `check_late_stray`
/// expanded `searched[v][0].w` (old radius saved in `zones[OF_ZONE * v + 1]`).
@compute @workgroup_size(64)
fn compare_late(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let idx = item(group, groups, local);
    if idx >= atomicLoad(&counts[MEETS]) { return; }
    let f = near[2u * idx];
    let g = near[2u * idx + 1u];
    let one = faces[f];
    let two = faces[g];
    if parts_ignored(one.part, two.part) { return; }
    let ids = array(one.ids.x, one.ids.y, one.ids.z, two.ids.x, two.ids.y, two.ids.z);
    var grew = false;
    var old_room: array<f32, 6>;
    var room: array<f32, 6>;
    for (var k = 0u; k < 6u; k++) {
        let r = searched[ids[k]][0].w;
        room[k] = r;
        let saved = atomicLoad(&zones[OF_ZONE * ids[k] + 1u]);
        if saved != 0u {
            old_room[k] = bitcast<f32>(saved);
            grew = true;
        } else {
            old_room[k] = r;
        }
    }
    if !grew { return; }
    var at: array<vec3f, 6>;
    var way: array<vec3f, 6>;
    var half: array<f32, 6>;
    var own: array<u32, 6>;
    let o = searched[ids[0]][0].xyz;
    for (var k = 0u; k < 6u; k++) {
        let path = searched[ids[k]];
        let trait_ = traits[ids[k]];
        at[k] = path[0].xyz - o;
        way[k] = path[1].xyz * path[1].w;
        half[k] = trait_.x;
        own[k] = bitcast<u32>(trait_.w);
    }
    let widest = max(half[0], max(half[1], half[2])) + max(half[3], max(half[4], half[5]));
    let band = (1. + AHEAD) * widest + max(room[0], max(room[1], room[2])) + max(room[3], max(room[4], room[5]));
    let old_band = (1. + AHEAD) * widest + max(old_room[0], max(old_room[1], old_room[2])) + max(old_room[3], max(old_room[4], old_room[5]));
    let one_p = mat3x3f(at[0], at[1], at[2]);
    let two_p = mat3x3f(at[3], at[4], at[5]);
    let one_way = mat3x3f(way[0], way[1], way[2]);
    let two_way = mat3x3f(way[3], way[4], way[5]);
    var old_face_apart = false;
    for (var side = 0u; side < 2u; side++) {
        let k = 3u * side;
        let n = unit(cross(at[k + 1u] - at[k], at[k + 2u] - at[k]));
        let a = n * one_p;
        let b = n * two_p;
        let a_end = a + n * one_way;
        let b_end = b + n * two_way;
        let up = min(lowest(a) - highest(b), lowest(a_end) - highest(b_end));
        let down = min(lowest(b) - highest(a), lowest(b_end) - highest(a_end));
        let sep = max(up, down);
        if sep > band { return; }
        if sep > old_band { old_face_apart = true; }
    }
    for (var side = 0u; side < 2u; side++) {
        let a = 3u * side;
        let b = 3u - a;
        let corners = select(two.corners, one.corners, side == 0u);
        let thin = max(half[b], max(half[b + 1u], half[b + 2u]));
        let slack_b = max(room[b], max(room[b + 1u], room[b + 2u]));
        let old_b = max(old_room[b], max(old_room[b + 1u], old_room[b + 2u]));
        for (var k = 0u; k < 3u; k++) {
            let i = a + k;
            if (corners >> k & 1u) == 0u || own[i] == own[b] || own[i] == own[b + 1u] || own[i] == own[b + 2u] { continue; }
            if !old_face_apart && room[i] == old_room[i] && slack_b == old_b { continue; }
            let thick = half[i] + thin;
            note_late(vec4u(ids[i], ids[b], ids[b + 1u], ids[b + 2u]), false, ids[i], select(f, g, side == 0u),
                mat4x3f(at[i], at[b], at[b + 1u], at[b + 2u]), mat4x3f(way[i], way[b], way[b + 1u], way[b + 2u]),
                (1. + AHEAD) * thick + room[i] + slack_b,
                (1. + AHEAD) * thick + old_room[i] + old_b,
                old_face_apart, thick);
        }
    }
    for (var k = 0u; k < 3u; k++) {
        if (one.sides[k] & EDGES) != 0u { continue; }
        let a = k;
        let b = (k + 1u) % 3u;
        for (var l = 0u; l < 3u; l++) {
            if (two.sides[l] & EDGES) != 0u { continue; }
            let c = 3u + l;
            let d = 3u + (l + 1u) % 3u;
            if own[a] == own[c] || own[a] == own[d] || own[b] == own[c] || own[b] == own[d] { continue; }
            let ra = max(room[a], room[b]);
            let rc = max(room[c], room[d]);
            let oa = max(old_room[a], old_room[b]);
            let oc = max(old_room[c], old_room[d]);
            if !old_face_apart && ra == oa && rc == oc { continue; }
            let thick = max(half[a], half[b]) + max(half[c], half[d]);
            note_late(vec4u(ids[a], ids[b], ids[c], ids[d]), true, u.counts.x + one.sides[k], two.sides[l],
                mat4x3f(at[a], at[b], at[c], at[d]), mat4x3f(way[a], way[b], way[c], way[d]),
                (1. + AHEAD) * thick + ra + rc,
                (1. + AHEAD) * thick + oa + oc,
                old_face_apart, thick);
        }
    }
}

/// After `solve` and `fence`, checks whether any vertex was pushed outside its
/// searched ball; expands `searched[i][0].w` in place (without clamping or
/// losing momentum) so `compare_late` appends any newly-reachable pairs.
@compute @workgroup_size(64)
fn check_late_stray(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= u.counts.x { return; }
    atomicStore(&zones[OF_ZONE * i + 1u], 0u);
    if moved[i].w == 0. || lifted[i].w == 0. { return; }
    let p = origin[i].xyz + way_of(i);
    let away = astray(i, p);
    let room = searched[i][0].w;
    if away > room {
        // Store positive old room bits (always >= 1 so 0 means unchanged).
        atomicStore(&zones[OF_ZONE * i + 1u], max(bitcast<u32>(room), 1u));
        searched[i][0].w = away + 2. * tune.slack;
        atomicAdd(&counts[STRAYED], 1u);
        atomicStore(&counts[OVER_PUSHED], 1u);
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
    if caught(ids, edge) {
        pushes[i] = vec4f(0.);
        return;
    }
    let o = origin[ids.x].xyz;
    let p = mat4x3f(vec3f(0.), origin[ids.y].xyz - o, origin[ids.z].xyz - o, origin[ids.w].xyz - o);
    let x0 = x[ids.x];
    let x1 = x[ids.y];
    let x2 = x[ids.z];
    let x3 = x[ids.w];
    let q = mat4x3f(vec3f(0.), x1.xyz - x0.xyz, x2.xyz - x0.xyz, x3.xyz - x0.xyz);
    let reach = 1e-3 * unpack2x16float(pair.reach);
    // Most pairs are still apart in the direction in which they last were.
    let apart = min(slab(pair.axis, p, edge), slab(pair.axis, q, edge));
    let shift = largest(vec4f(slack[ids.x].y, slack[ids.y].y, slack[ids.z].y, slack[ids.w].y), edge);
    if apart < reach.y + 2. * tune.reach + shift && tune.mode == 2u {
        let slot = atomicAdd(&counts[NEAR], 1u);
        if slot < tune.room.x { near[slot] = i; }
    }
    if apart >= reach.y {
        pushes[i] = vec4f(0.);
        return;
    }
    let t0 = traits[ids.x];
    let t1 = traits[ids.y];
    let t2 = traits[ids.z];
    let t3 = traits[ids.w];
    let half = vec4f(t0.x, t1.x, t2.x, t3.x);
    let least = 4. * tune.grid;
    let start = closest(p, edge);
    let first = p * start;
    var w = closest(q, edge);
    let last = q * w;
    let far = length(last);
    let plane = part(p, q, edge, first, last, LITTLE * least);
    var n = last / max(far, 1e-30);
    let clear = far > 0. && (plane.after > least || turns(p, q, edge, unit(first), n, least));
    var distance = min(reach.x, dot(abs(w), half));
    if clear {
        // Keep the direction with the most room at both ends.
        let ahead = min(slab(n, p, edge), slab(n, q, edge));
        pairs[i].axis = select(plane.n, n, ahead > min(plane.before, plane.after));
        if far >= notice(dot(abs(w), half), reach.x) {
            if length(first) >= notice(dot(abs(start), half), reach.x) {
                pushes[i] = vec4f(0.);
                return;
            }
            // On their way apart, but others may push them back together.
            w = start;
            n = unit(first);
            distance = min(reach.x, dot(abs(w), half));
            // Unless they slide past each other: then this direction is no longer the
            // one that keeps them apart.
            if dot(n, q * w) < distance {
                pushes[i] = vec4f(0.);
                return;
            }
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
        distance = min(reach.x, dot(abs(w), half));
        pairs[i].axis = n;
    }
    if tune.mode < 2u {
        atomicStore(&status[STATUS_MORE], 1u);
        fail(FAIL_CAPACITY);
        return;
    }
    let k = atomicAdd(&counts[CONTACTS], 1u);
    if k >= tune.room.y { return; }
    let friction = 0.5 * (abs(w.x) * t0.yz + abs(w.y) * t1.yz + abs(w.z) * t2.yz + abs(w.w) * t3.yz);
    contacts[k] = Contact(ids, w, n, dot(n, p * w), distance, friction.x, friction.y, i);
    // Start from the push of the last substep, so that cloth at rest needs no
    // time to find it again. Stored scaled by `dot(abs(w), mass)` (in metres) so
    // a vertex whose effective inverse mass jumps (e.g. lifting off a body,
    // where `body.wgsl` scales `x.w` by 1e-3) never receives a 1000x impulse.
    let mass = vec4f(x0.w, x1.w, x2.w, x3.w);
    let scale = dot(abs(w), mass);
    var stored = vec3f(0.);
    var push = vec3f(0.);
    if scale > 0. {
        stored = in_cone(u.keep.y * pushes[i].xyz, n, friction.x, friction.y);
        push = stored / scale;
    }
    pushes[i] = vec4f(stored, 0.);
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
    let scale = dot(abs(c.w), mass);
    let give = dot(abs(c.w) * mass, vec4f(l0.w, l1.w, l2.w, l3.w));
    if give == 0. || scale == 0. { return; }
    let way = mat4x3f(m0.xyz, m1.xyz, m2.xyz, m3.xyz) * c.w;
    let raised = dot(c.n, mat4x3f(l0.xyz, l1.xyz, l2.xyz, l3.xyz) * c.w);
    let along = dot(c.n, way);
    let miss = along + max(c.gap - c.distance, 0.);
    let raw = pushes[c.pair];
    let push = raw.xyz / scale;
    let wanted = push - (miss * c.n + (way - along * c.n)) / give;
    let next = in_cone(wanted, c.n, c.grip, c.slide);
    let climb = min(max(c.distance - c.gap, 0.), tune.recovery * u.gravity.w);
    let lift = max(raw.w - (raised - climb) / give, 0.);
    pushes[c.pair] = vec4f(next * scale, lift);
    let change = next - push;
    let rise = (lift - raw.w) * c.n;
    for (var k = 0u; k < 4u; k++) {
        let own = mass[k] * c.w[k];
        if own == 0. { continue; }
        add_motion(c.ids[k], own * change);
        if lift != raw.w {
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

/// How each vertex moved so far, and its contact weights. The free flight began
/// with the pushes of the last substep; what is left of them takes their place.
@compute @workgroup_size(256)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let p = x[i];
    let lift = repair[i].xyz;
    var load = atomicExchange(&sums[8u * i + 3u], 0);
    var way = p.xyz - origin[i].xyz - lift;
    if any(pushed[i].xyz != vec3f(0.)) && p.w > 0. {
        way -= u.keep.y * pushed[i].xyz;
        load = max(load, 1);
    }
    if load != 0 { way += take(i); }
    moved[i] = vec4f(way, p.w);
    lifted[i] = vec4f(lift, SHARE * f32(load));
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) id: vec3u) {
    if id.x < u.counts.x && lifted[id.x].w > 0. { take_all(id.x); }
}

fn take_all(i: u32) {
    moved[i] += vec4f(take(i), 0.);
    let at = 8u * i + 4u;
    lifted[i] += vec4f(UNIT * vec3f(vec3i(
        atomicExchange(&sums[at], 0),
        atomicExchange(&sums[at + 1u], 0),
        atomicExchange(&sums[at + 2u], 0),
    )), 0.);
}

/// The last of the steps leaves the pushes for the next substep.
@compute @workgroup_size(256)
fn apply_last(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    if lifted[i].w == 0. {
        pushed[i] = vec4f(0.);
        return;
    }
    if atomicLoad(&counts[CONTACTS]) == 0u {
        pushed[i] = vec4f(0.);
        return;
    }
    take_all(i);
    let free = x[i].xyz - origin[i].xyz - repair[i].xyz - u.keep.y * pushed[i].xyz;
    if moved[i].w > 0. { pushed[i] = vec4f(moved[i].xyz - free, dot(moved[i].xyz, SKEW)); }
}
