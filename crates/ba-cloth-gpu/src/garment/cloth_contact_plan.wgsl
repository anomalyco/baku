// Sizes of the next dispatches, from what the last ones counted.
@group(1) @binding(0) var<uniform> tune: Tune;
@group(1) @binding(1) var<storage, read_write> counts: array<u32>;
@group(1) @binding(2) var<storage, read_write> sizes: array<vec4u>;
@group(1) @binding(3) var<uniform> room: vec4u; // pairs, contacts, cuts, slots of the hash table

const PAIRS: u32 = 0u;
const CONTACTS: u32 = 1u;
const CUTS: u32 = 2u;
const SEARCH: u32 = 3u;
const AGE: u32 = 4u;
const KEPT: u32 = 5u;
const HORIZON: u32 = 6u;
const SPREAD: u32 = 7u;
const TIED: u32 = 14u;
const ROUND: u32 = 15u;
const GRID: u32 = 17u;
const WIDEST: u32 = 18u;
const STRAYED: u32 = 16u;
const MEAN: u32 = 8u; // being summed, and as of the search before
struct Tune {
    slack: f32, // m that a calm vertex may stray from the straight path of the search
    path: f32, // m that cloth may move against itself until the next search
    recovery: f32, // m/s at which cloth that starts too close moves apart
    first: u32, // 1 on the first run of a frame, 0 when it runs again
    triangles: u32,
    edges: u32,
    reach: f32, // m, half the thickness of the thickest cloth
    heaviest: f32,
}

fn groups(items: u32) -> vec4u {
    // Nothing that follows a crossing matters: the frame will run again.
    if (atomicLoad(&status[44]) > 0u) { return vec4u(0u, 1u, 1u, 0u); }
    let n = (items + 63u) / 64u;
    if n <= 65535u { return vec4u(n, 1u, 1u, 0u); }
    return vec4u(65535u, (n + 65534u) / 65535u, 1u, 0u);
}

/// 0 vertices, 1 edges, 2 slots of the hash table, 3 contacts, when searching.
@compute @workgroup_size(1)
fn plan_search() {
    counts[AGE] += 1u;
    if u.counts.z == 0u || counts[AGE] >= counts[HORIZON] { counts[SEARCH] += 1u; }
    let search = min(counts[SEARCH], 1u);
    counts[STRAYED] = counts[SEARCH];
    counts[SEARCH] = 0u;
    var last = min(counts[CONTACTS], room.y);
    // A frame that runs again starts from the pushes its first run has kept.
    let again = u.counts.z == 0u && tune.first == 0u;
    if again { last = 0u; }
    sizes[0] = groups(search * u.counts.x);
    sizes[1] = groups(search * tune.edges);
    sizes[2] = groups(select(search * room.w, 0u, again));
    sizes[3] = groups(search * last);
    counts[CONTACTS] = search * last;
    if search == 1u {
        // Long enough to pay off, short enough that paths stay near the cloth.
        let spread = f32(counts[SPREAD]) * 9.5367431640625e-07;
        var horizon = 1u;
        if u.counts.z > 0u { horizon = u32(clamp(tune.path / max(spread, 1e-9), 1., 16.)); }
        counts[HORIZON] = horizon;
        counts[SPREAD] = 0u;
        for (var k = 0u; k < 3u; k++) {
            counts[MEAN + 3u + k] = counts[MEAN + k];
            counts[MEAN + k] = 0u;
        }
        counts[AGE] = 0u;
        counts[PAIRS] = 0u;
        counts[KEPT] = 0u;
        atomicAdd(&status[45], 1u);
    }
}

/// Spacing of the numbers just below the next power of two.
fn spacing(widest: u32) -> f32 { return exp2(f32(32u - countLeadingZeros(widest)) - 24.); }

/// 4 pairs.
@compute @workgroup_size(1)
fn plan_touch() {
    atomicMax(&status[40], counts[PAIRS]);
    if counts[PAIRS] > room.x {
        fail(FAIL_CAPACITY);
        counts[PAIRS] = room.x;
    }
    sizes[4] = groups(counts[PAIRS]);
    if counts[WIDEST] > 0u { counts[GRID] = bitcast<u32>(spacing(counts[WIDEST])); }
    counts[WIDEST] = 0u;
    counts[CONTACTS] = 0u;
    counts[CUTS] = 0u;
    counts[TIED] = 0u;
    counts[ROUND] = 0u;
}

/// 5 contacts.
@compute @workgroup_size(1)
fn plan_solve() {
    atomicMax(&status[41], counts[CONTACTS]);
    if counts[CONTACTS] > room.y {
        fail(FAIL_CAPACITY);
        counts[CONTACTS] = room.y;
    }
    sizes[5] = groups(counts[CONTACTS]);
}

/// 6 cuts, 7 vertices to move, 8 pairs to check again.
@compute @workgroup_size(1)
fn plan_cut() {
    atomicMax(&status[42], counts[CUTS]);
    atomicAdd(&status[46], counts[CUTS]);
    if counts[CUTS] > room.z {
        fail(FAIL_CAPACITY);
        counts[CUTS] = room.z;
    }
    let any_cut = u32(counts[CUTS] > 0u);
    sizes[6] = groups(counts[CUTS]);
    sizes[7] = groups(any_cut * u.counts.x);
    sizes[8] = groups(any_cut * counts[PAIRS]);
}
/// 6 ties, 7 vertices, 8 pairs to check again, 9 vertices of the first round.
/// Ties add up over the rounds: a zone only ever grows.
@compute @workgroup_size(1)
fn plan_zones() {
    atomicMax(&status[42], counts[CUTS]);
    if counts[CUTS] > room.z {
        fail(FAIL_CAPACITY);
        counts[CUTS] = room.z;
    }
    let fresh = u32(counts[CUTS] > counts[TIED]);
    atomicAdd(&status[47], counts[CUTS] - counts[TIED]);
    sizes[6] = groups(fresh * counts[CUTS]);
    sizes[7] = groups(fresh * u.counts.x);
    sizes[8] = groups(fresh * counts[PAIRS]);
    sizes[9] = groups(select(0u, fresh * u.counts.x, counts[TIED] == 0u));
    counts[TIED] = counts[CUTS];
    counts[ROUND] += 1u;
    if fresh == 1u { atomicMax(&status[48], counts[ROUND]); }
}
