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
const NEAR: u32 = 8u;
const MEETS: u32 = 9u; // pairs of faces whose boxes meet
const GIVEN_UP: u32 = 7u; // 1 in a run that lost pairs or ended a substep with a crossing
// Status words. Those that end a run come first.
const NEED_PAIRS: u32 = 40u;
const NEED_CONTACTS: u32 = 41u;
const NEED_CUTS: u32 = 42u;
const STRAY: u32 = 43u; // vertices that left the space that was searched
const CROSSING: u32 = 44u; // pairs that the guard could not part
const MORE: u32 = 45u; // 1 when something came near that this run does not solve
const ALL_CUTS: u32 = 46u;
const ALL_TIES: u32 = 47u;
const ROUNDS: u32 = 48u; // most rounds of zones that were needed
const TOUCHING: u32 = 49u; // pairs without a side
const LET_THROUGH: u32 = 50u; // pairs that had to pass because nothing else was possible
const TANGLES: u32 = 51u; // edges through faces at the start of the last substep
const SEARCHES: u32 = 52u;
const MEAN: u32 = 53u; // velocity at the start of the frame, and speed against the mean
const WIDEST: u32 = 57u; // m, largest coordinate
const PUSHED: u32 = 58u; // vertices pushed further than was foreseen
const MOST_NEAR: u32 = 59u;
const NEED_MEETS: u32 = 61u;
const WILD: u32 = 62u; // vertices that strayed further than `most`
const CLOSE: u32 = 60u; // vertices that almost left the space that was searched

fn groups(items: u32) -> vec4u {
    // Nothing that follows a crossing matters: the frame will run again.
    if atomicLoad(&status[CROSSING]) > 0u { return vec4u(0u, 1u, 1u, 0u); }
    let n = (items + 63u) / 64u;
    if n <= 65535u { return vec4u(n, 1u, 1u, 0u); }
    return vec4u(65535u, (n + 65534u) / 65535u, 1u, 0u);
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

/// 0 pairs, 1 contacts, 2 cuts, 3 vertices and 4 near pairs when there are cuts,
/// 6 near pairs, 7 pairs of faces.
@compute @workgroup_size(1)
fn plan() {
    limit(PAIRS, NEED_PAIRS, room.x);
    limit(CONTACTS, NEED_CONTACTS, room.y);
    limit(CUTS, NEED_CUTS, room.z);
    limit(MEETS, NEED_MEETS, room.w);
    sizes[7] = groups(counts[MEETS]);
    atomicAdd(&status[ALL_CUTS], counts[CUTS]);
    if atomicLoad(&status[CROSSING]) > 0u { counts[GIVEN_UP] = 1u; }
    let any_cut = u32(counts[CUTS] > 0u);
    sizes[0] = groups(counts[PAIRS]);
    sizes[1] = groups(counts[CONTACTS]);
    sizes[2] = groups(counts[CUTS]);
    sizes[3] = groups(any_cut * u.counts.x);
    sizes[4] = groups(any_cut * counts[NEAR]);
    sizes[6] = groups(counts[NEAR]);
    atomicMax(&status[MOST_NEAR], counts[NEAR]);
}

/// 2 ties, 3 vertices, 4 pairs to check again, 5 vertices of the first round.
/// Ties add up over the rounds: a zone only ever grows.
@compute @workgroup_size(1)
fn plan_zones() {
    limit(CUTS, NEED_CUTS, room.z);
    let fresh = u32(counts[CUTS] > counts[TIED]);
    atomicAdd(&status[ALL_TIES], counts[CUTS] - counts[TIED]);
    sizes[2] = groups(fresh * counts[CUTS]);
    sizes[3] = groups(fresh * u.counts.x);
    sizes[4] = groups(fresh * counts[NEAR]);
    sizes[5] = groups(select(0u, fresh * u.counts.x, counts[TIED] == 0u));
    counts[TIED] = counts[CUTS];
    counts[ROUND] += 1u;
    if fresh == 1u { atomicMax(&status[ROUNDS], counts[ROUND]); }
}

/// 2 edges through faces.
@compute @workgroup_size(1)
fn plan_pull() {
    atomicStore(&status[TANGLES], counts[CUTS]);
    limit(CUTS, NEED_CUTS, room.z);
    sizes[2] = groups(counts[CUTS]);
    // This run only looked whether there are any.
    if tune.tangled == 0u {
        if counts[CUTS] > 0u { fail(FAIL_CAPACITY); }
        counts[CUTS] = 0u;
    }
}
