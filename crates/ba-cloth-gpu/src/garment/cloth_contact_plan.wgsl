// Sizes of the next dispatches, from what the last ones counted.
struct Tune {
    slack: f32, // m that a calm vertex may stray from the straight path of the search
    every: u32, // substeps from one search to the next
    recovery: f32, // m/s at which cloth that starts too close moves apart
    first: u32, // 1 on the first run of a frame, 0 when it runs again
    tangled: u32, // 1 while cloth starts inside cloth, 2 when it may also get there
    edges: u32,
    reach: f32, // m, half the thickness of the thickest cloth
    heaviest: f32, // inverse mass of the heaviest vertex
    mean: vec3f, // m per substep, usual way of all cloth
    // World positions that contacts change lie on one grid, as fine as the largest
    // coordinate allows. So features that move as one keep their gap to the bit.
    grid: f32,
    mode: u32, // what is recorded: 0 searches, 1 also the test for contacts, 2 all
    leaves: u32, // first leaf of the box hierarchy
    most: f32, // m, slack that takes a shorter time between searches instead
    shorter: u32, // 1 when a run has that shorter time
    room: vec4u, // capacities: pairs, contacts, cuts, meets
    places: vec2u, // hash table slots of kept[0] and kept[1]
    decay: u32, // 1 when `aim` decays `slack` at the start of the frame
    pad: u32,
}

@group(1) @binding(0) var<uniform> tune: Tune;
@group(1) @binding(1) var<storage, read_write> counts: array<u32>;
@group(1) @binding(2) var<storage, read_write> sizes: array<vec4u>;
@group(1) @binding(3) var<uniform> room: vec4u; // pairs, contacts, cuts, meets

const PAIRS: u32 = 0u;
const CONTACTS: u32 = 1u;
const CUTS: u32 = 2u;
const LAST: u32 = 3u; // contacts of the substep before
const KEPT: u32 = 4u;
const TIED: u32 = 5u; // cuts that have become ties
const ROUND: u32 = 6u; // of zones
const GIVEN_UP: u32 = 7u; // 1 in a run that lost pairs or ended a substep with a crossing
const NEAR: u32 = 8u;
const MEETS: u32 = 9u; // pairs of faces whose boxes meet
const SETTLED: u32 = 10u; // 1 when `settle` ran in this substep
const SINCE: u32 = 11u;
const STRAYED: u32 = 12u;
const OVER_PUSHED: u32 = 13u;
const REBUILD: u32 = 14u;

fn aborted() -> bool {
    return (atomicLoad(&status[STATUS_FLAGS]) & FAIL_CAPACITY) != 0u
        || atomicLoad(&status[STATUS_CROSSING]) > 0u;
}

fn lost_anything() -> bool {
    return counts[GIVEN_UP] > 0u
        || aborted()
        || atomicLoad(&status[STATUS_BODY_LINKS]) > 0u
        || atomicLoad(&status[STATUS_BODY_TOUCHES]) > 0u
        || atomicLoad(&status[STATUS_NEED_PAIRS]) > room.x
        || atomicLoad(&status[STATUS_NEED_CONTACTS]) > room.y
        || atomicLoad(&status[STATUS_NEED_CUTS]) > room.z
        || atomicLoad(&status[STATUS_NEED_MEETS]) > room.w;
}

fn groups(items: u32) -> vec4u {
    // Nothing that follows a capacity failure or crossing matters: the frame will run again.
    if aborted() { return vec4u(0u, 1u, 1u, 0u); }
    let n = (items + 63u) / 64u;
    if n <= 65535u { return vec4u(n, 1u, 1u, 0u); }
    return vec4u(65535u, (n + 65534u) / 65535u, 1u, 0u);
}

fn groups256(items: u32) -> vec4u {
    if aborted() { return vec4u(0u, 1u, 1u, 0u); }
    return vec4u((items + 255u) / 256u, 1u, 1u, 0u);
}

fn limit(count: u32, need: u32, most: u32) {
    atomicMax(&status[need], counts[count]);
    if counts[count] > most {
        fail(FAIL_CAPACITY);
        counts[count] = most;
        // What was left out depends on the order. Nothing may be learned from that.
        counts[GIVEN_UP] = 1u;
    }
}

fn set_tree_sizes(run: bool) {
    var n = u.counts.y;
    for (var k = 0u; k < 4u; k++) {
        let g = select(0u, (n + 1023u) / 1024u, run && n > 0u);
        sizes[12u + k] = vec4u(g, 1u, 1u, 0u);
        n = (n + 1023u) / 1024u;
    }
}

/// 11 face-quad search, 12..16 BVH refit levels, 17 keep.
@compute @workgroup_size(1)
fn plan_search() {
    let run = !aborted();
    counts[REBUILD] = u32(run);
    counts[STRAYED] = 0u;
    sizes[11] = select(vec4u(0u, 1u, 1u, 0u), groups((u.counts.y + 3u) / 4u), run);
    sizes[17] = select(vec4u(0u, 1u, 1u, 0u), groups(counts[LAST]), run);
    set_tree_sizes(run);
}

/// In-substep recovery when `check_stray` found vertices outside their searched
/// path on a non-scheduled substep. Launches 0 workgroups when none strayed.
@compute @workgroup_size(1)
fn plan_stray() {
    let strayed = counts[STRAYED];
    counts[STRAYED] = 0u;
    let run = strayed > 0u && !aborted();
    counts[REBUILD] = u32(run);
    if !run {
        let zero = vec4u(0u, 1u, 1u, 0u);
        sizes[16] = zero;
        sizes[17] = zero;
        sizes[18] = zero;
        sizes[11] = zero;
        sizes[7] = zero;
        set_tree_sizes(false);
        return;
    }
    let places = select(tune.places.y, tune.places.x, u.counts.z == 0u);
    sizes[18] = groups(strayed);
    sizes[16] = groups(max(u.counts.x, places));
    sizes[17] = groups(counts[LAST]);
    sizes[11] = groups((u.counts.y + 3u) / 4u);
    set_tree_sizes(true);
}

/// In-substep recovery after `solve` + `fence` when `check_late_stray` expanded
/// any vertex's searched ball. Launches 0 workgroups when none strayed.
@compute @workgroup_size(1)
fn plan_late() {
    let strayed = counts[STRAYED];
    counts[STRAYED] = 0u;
    let run = strayed > 0u && !aborted();
    counts[REBUILD] = u32(run);
    if !run {
        let zero = vec4u(0u, 1u, 1u, 0u);
        sizes[11] = zero;
        sizes[7] = zero;
        set_tree_sizes(false);
        return;
    }
    counts[MEETS] = 0u;
    counts[OVER_PUSHED] = 1u;
    sizes[11] = groups((u.counts.y + 3u) / 4u);
    set_tree_sizes(true);
}

/// Sizes `compare` only when this substep actually ran `find`.
@compute @workgroup_size(1)
fn plan_compare() {
    if counts[REBUILD] == 0u {
        sizes[7] = vec4u(0u, 1u, 1u, 0u);
        return;
    }
    limit(MEETS, STATUS_NEED_MEETS, room.w);
    if lost_anything() { counts[GIVEN_UP] = 1u; }
    sizes[7] = groups(counts[MEETS]);
}

/// 0 pairs, 1 contacts, 2 cuts, 3 vertices and 4 near/all pairs when there are cuts,
/// 6 near/all pairs, 7 pairs of faces, 8 apply, 9 settle/apply_last, 10 fence.
@compute @workgroup_size(1)
fn plan() {
    limit(PAIRS, STATUS_NEED_PAIRS, room.x);
    limit(CONTACTS, STATUS_NEED_CONTACTS, room.y);
    limit(CUTS, STATUS_NEED_CUTS, room.z);
    limit(MEETS, STATUS_NEED_MEETS, room.w);
    atomicAdd(&status[STATUS_ALL_CUTS], counts[CUTS]);
    if lost_anything() { counts[GIVEN_UP] = 1u; }
    let any_cut = u32(counts[CUTS] > 0u);
    let any_contact = u32(counts[CONTACTS] > 0u);
    let need_settle = u32(counts[CONTACTS] > 0u || counts[LAST] > 0u || u.counts.z == 0u || tune.tangled != 0u);
    let check_n = select(counts[NEAR], counts[PAIRS], counts[OVER_PUSHED] > 0u);
    sizes[0] = groups(counts[PAIRS]);
    sizes[1] = groups(counts[CONTACTS]);
    sizes[2] = groups(counts[CUTS]);
    sizes[3] = groups(any_cut * u.counts.x);
    sizes[4] = groups(any_cut * check_n);
    sizes[6] = groups(need_settle * check_n);
    sizes[7] = groups(counts[MEETS]);
    sizes[8] = groups256(any_contact * u.counts.x);
    sizes[9] = groups256(need_settle * u.counts.x);
    sizes[10] = groups(need_settle * u.counts.x);
    counts[SETTLED] = select(0u, need_settle, !aborted());
    atomicMax(&status[STATUS_MOST_NEAR], counts[NEAR]);
}

/// Refreshes `sizes[6]` (NEAR) and `sizes[4]` (AGAIN) after `keep_in_path` may
/// have set `OVER_PUSHED`, so `guard::check` widens to all `PAIRS` in-substep
/// instead of re-running the whole frame.
@compute @workgroup_size(1)
fn plan_check() {
    limit(PAIRS, STATUS_NEED_PAIRS, room.x);
    if lost_anything() { counts[GIVEN_UP] = 1u; }
    sizes[0] = groups(counts[PAIRS]);
    let check_n = select(counts[NEAR], counts[PAIRS], counts[OVER_PUSHED] > 0u);
    sizes[6] = groups(counts[SETTLED] * check_n);
    let live = u32(sizes[3].x > 0u);
    sizes[4] = groups(live * check_n);
}


/// 2 ties, 3 vertices, 4 pairs to check again, 5 vertices of the first round.
/// Ties add up over the rounds: a zone only ever grows.
@compute @workgroup_size(1)
fn plan_zones() {
    limit(CUTS, STATUS_NEED_CUTS, room.z);
    if lost_anything() { counts[GIVEN_UP] = 1u; }
    let added = select(0u, counts[CUTS] - counts[TIED], counts[CUTS] > counts[TIED]);
    let fresh = u32(added > 0u);
    atomicAdd(&status[STATUS_ALL_TIES], added);
    let check_n = select(counts[NEAR], counts[PAIRS], counts[OVER_PUSHED] > 0u);
    sizes[2] = groups(fresh * counts[CUTS]);
    sizes[3] = groups(fresh * u.counts.x);
    sizes[4] = groups(fresh * check_n);
    sizes[5] = groups(select(0u, fresh * u.counts.x, counts[TIED] == 0u));
    counts[TIED] = counts[CUTS];
    counts[ROUND] += 1u;
    if fresh == 1u { atomicMax(&status[STATUS_ROUNDS], counts[ROUND]); }
}

/// 2 edges through faces.
@compute @workgroup_size(1)
fn plan_pull() {
    if aborted() {
        sizes[2] = vec4u(0u, 1u, 1u, 0u);
        counts[CUTS] = 0u;
        return;
    }
    atomicStore(&status[STATUS_TANGLES], counts[CUTS]);
    limit(CUTS, STATUS_NEED_CUTS, room.z);
    sizes[2] = groups(counts[CUTS]);
    // This run only looked whether there are any.
    if tune.tangled == 0u {
        if counts[CUTS] > 0u { fail(FAIL_CAPACITY); }
        counts[CUTS] = 0u;
    }
}

/// Updates `STATUS_MORE` and `counts[GIVEN_UP]` before `watch` reads them.
/// Stray vertices are recovered in-substep and never trigger a whole-frame retry.
@compute @workgroup_size(1)
fn plan_watch() {
    limit(PAIRS, STATUS_NEED_PAIRS, room.x);
    if counts[PAIRS] > 0u && tune.mode == 0u {
        atomicStore(&status[STATUS_MORE], 1u);
        fail(FAIL_CAPACITY);
    }
    if lost_anything() { counts[GIVEN_UP] = 1u; }
    counts[LAST] = 0u;
    counts[CONTACTS] = 0u;
    counts[NEAR] = 0u;
    counts[CUTS] = 0u;
    counts[TIED] = 0u;
    counts[ROUND] = 0u;
    counts[SETTLED] = 0u;
    counts[OVER_PUSHED] = 0u;
    counts[REBUILD] = 0u;
}

/// Updates `STATUS_CROSSING`/`STATUS_LET_THROUGH` and `counts[GIVEN_UP]` and
/// resets per-substep counters before `finish` reads them.
@compute @workgroup_size(1)
fn plan_finish() {
    let raw_cuts = counts[CUTS];
    limit(CUTS, STATUS_NEED_CUTS, room.z);
    let left = select(0u, raw_cuts - counts[TIED], raw_cuts > counts[TIED]);
    // While there are crossings, one more is found and undone like the others.
    if left > 0u && atomicLoad(&status[STATUS_TANGLES]) == 0u {
        if tune.tangled == 2u {
            atomicAdd(&status[STATUS_LET_THROUGH], left);
        } else {
            atomicMax(&status[STATUS_CROSSING], left);
            fail(FAIL_CAPACITY);
        }
    }
    if lost_anything() { counts[GIVEN_UP] = 1u; }
    counts[LAST] = counts[CONTACTS];
    counts[CONTACTS] = 0u;
    counts[NEAR] = 0u;
    counts[CUTS] = 0u;
    counts[TIED] = 0u;
    counts[ROUND] = 0u;
    counts[OVER_PUSHED] = 0u;
    counts[REBUILD] = 0u;
}