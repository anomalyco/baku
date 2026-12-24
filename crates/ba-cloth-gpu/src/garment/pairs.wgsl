// What cloth contact and the guard share: pairs of features that may meet, and
// tests of whether two features passed through each other. A pair is a vertex
// and a triangle (ids 0 | 1 2 3) or two edges (ids 0 1 | 2 3).
const EDGES: u32 = 0x80000000u; // set in `ids.x` of a pair of edges
const UNIT: f32 = 9.313225746154785e-10; // m, of fixed-point sums: 2^-30
const SHARE: f32 = 1.52587890625e-05; // of summed weights: 2^-16

const COARSE: f32 = 9.5367431640625e-07; // m, of sums over all vertices: 2^-20
/// Pairs this much further apart than they may be are contacts too: what others
/// push can bring them together.
const AHEAD: f32 = 0.5;

struct Tune {
    slack: f32, // m that a calm vertex may stray from the straight path of the search
    path: f32, // m that cloth may move against itself until the next search
    recovery: f32, // m/s at which cloth that starts too close moves apart
    first: u32, // 1 on the first run of a frame, 0 when it runs again
    triangles: u32,
    edges: u32,
    reach: f32, // m, half the thickness of the thickest cloth
    heaviest: f32, // inverse mass of the heaviest vertex
}
struct Pair {
    ids: vec4u,
    axis: vec3f, // direction in which the features were last apart
    limit: f32, // m, contact distance where the cloth at rest is closer than its thickness
}
struct Contact {
    ids: vec4u,
    w: vec4f, // signed weights, the two sides sum to 1 and -1
    n: vec3f, // from the second side to the first
    gap: f32, // along n at the start of the substep
    distance: f32,
    grip: f32, // static and kinetic friction
    slide: f32,
    pair: u32,
}
struct Cut { ids: vec4u, n: vec3f, gap: f32 }
struct Face { ids: vec3u, sides: vec3u } // sides: edge ids, top bit where another face lists it

@group(1) @binding(0) var<uniform> tune: Tune;
@group(1) @binding(1) var<storage, read> faces: array<Face>;
@group(1) @binding(2) var<storage, read> features: array<vec4u>; // vertices, then edges: ends, a face at it, order in which the garment is worn
@group(1) @binding(3) var<storage, read> traits: array<vec4f>; // half thickness, static and kinetic friction, id shared by vertices about to be sewn
@group(1) @binding(4) var<storage, read> close: array<u32>; // by feature: start of its list of faces or edges that are near at rest, with distance
@group(1) @binding(5) var<storage, read_write> slack: array<f32>; // m that this vertex may stray from its path, beyond what is usual
@group(1) @binding(6) var<storage, read_write> moved: array<vec4f>; // way since `origin` that counts as speed, inverse mass
@group(1) @binding(7) var<storage, read_write> lifted: array<vec4f>; // way since `origin` that does not, summed weights of contacts
@group(1) @binding(8) var<storage, read_write> searched: array<array<vec4f, 2>>; // path of the last search: start, slack | way per substep, substeps
@group(1) @binding(9) var<storage, read_write> sums: array<atomic<i32>>; // 8 per vertex: motion, weights, lift, cuts
@group(1) @binding(10) var<storage, read_write> counts: array<atomic<u32>>;
@group(1) @binding(11) var<storage, read_write> pairs: array<Pair>;
@group(1) @binding(12) var<storage, read_write> pushes: array<vec4f>; // by pair: total push of the last solve, kg m
@group(1) @binding(13) var<storage, read_write> contacts: array<Contact>;
@group(1) @binding(14) var<storage, read_write> cuts: array<Cut>;
@group(1) @binding(15) var<storage, read> nodes: array<BvhNode>;
@group(1) @binding(16) var<storage, read_write> kept: array<array<vec4u, 2>>; // ids and push of contacts during a search
@group(1) @binding(17) var<storage, read_write> places: array<atomic<u32>>; // hash table into `kept`
@group(1) @binding(18) var<storage, read_write> zones: array<atomic<i32>>; // `OF_ZONE` per vertex: three for each sum over its zone, then as below

const ZONE: u32 = 48u; // lowest vertex that this one is tied to
const TIE: u32 = 49u; // the same while it is being lowered
const STIFF: u32 = 50u; // 1 when this zone may not turn
const OF_ZONE: u32 = 51u;

const PAIRS: u32 = 0u;
const CONTACTS: u32 = 1u;
const CUTS: u32 = 2u;
const SEARCH: u32 = 3u; // vertices that left the path of the last search
const AGE: u32 = 4u; // substeps since the last search
const KEPT: u32 = 5u;
const HORIZON: u32 = 6u; // substeps that a search covers
const SPREAD: u32 = 7u; // summed speed of the cloth against its mean, and the mean
const MEAN: u32 = 8u;
const TIED: u32 = 14u; // cuts that have become ties
const GRID: u32 = 17u;
const WIDEST: u32 = 18u; // m, largest coordinate at the last search
const STRAYED: u32 = 16u; // vertices that called for this search
// Status words, largest over the frame.
const NEED_PAIRS: u32 = 40u;
const NEED_CONTACTS: u32 = 41u;
const NEED_CUTS: u32 = 42u;
const STRAY: u32 = 43u; // 1 when a vertex left the space that was searched
const CROSSING: u32 = 44u; // pairs that the guard could not part
const SEARCHES: u32 = 45u;
const ALL_CUTS: u32 = 46u;
const TOUCHING: u32 = 49u; // pairs without a side

fn item(group: vec3u, groups: vec3u, local: u32) -> u32 {
    return (group.y * groups.x + group.x) * 64u + local;
}

/// Largest sum of a value of each side.
fn largest(v: vec4f, edge: bool) -> f32 {
    if edge { return max(v.x, v.y) + max(v.z, v.w); }
    return v.x + max(v.y, max(v.z, v.w));
}

/// Distance up to which a pair counts as a contact, for a thickness and the
/// limit of neighbours, which leaves less to spare.
fn notice(thick: f32, limit: f32) -> f32 { return min((1. + AHEAD) * thick, 1.2 * limit); }

/// Where the last search expects a vertex, this many substeps after its start.
fn expected(i: u32, later: u32) -> vec3f {
    return searched[i][0].xyz + searched[i][1].xyz * f32(atomicLoad(&counts[AGE]) + later);
}

/// Room between the two sides along `n`; `p` holds the vertices as columns.
fn slab(n: vec3f, p: mat4x3f, edge: bool) -> f32 {
    let h = n * p;
    if edge { return min(h.x, h.y) - max(h.z, h.w); }
    return h.x - max(h.y, max(h.z, h.w));
}

/// Signed weights of the closest points: `p * w` leads from the second to the first.
fn closest(p: mat4x3f, edge: bool) -> vec4f {
    if edge {
        let s = closest_on_segments(p[0], p[1], p[2], p[3]);
        return vec4f(1. - s.x, s.x, s.y - 1., -s.y);
    }
    return vec4f(1., -closest_on_triangle(p[0], p[1], p[2], p[3]));
}

fn unit(d: vec3f) -> vec3f { return d / max(length(d), 1e-30); }

/// Share of the room at the end that must be there at the start.
const LITTLE: f32 = 0.0625;

struct Plane { n: vec3f, before: f32, after: f32 } // n is 0 when nothing parts them

fn consider(best: ptr<function, Plane>, n: vec3f, p: mat4x3f, q: mat4x3f, edge: bool, least: f32) {
    let l = length(n);
    if l == 0. { return; }
    var k = n / l;
    var before = slab(k, p, edge);
    let other = slab(-k, p, edge);
    if other > before {
        k = -k;
        before = other;
    }
    if before <= least { return; }
    let after = slab(k, q, edge);
    if after > (*best).after { *best = Plane(k, before, after); }
}

/// The plane that parts the features at the start, from `p`, and parts them
/// best at the end, in `q`. Vertices move on straight lines, and so does a plane
/// that keeps its direction: apart at both ends means apart all the way.
fn part(p: mat4x3f, q: mat4x3f, edge: bool, first: vec3f, last: vec3f, least: f32) -> Plane {
    var best = Plane(vec3f(0.), 0., -1e30);
    consider(&best, first, p, q, edge, least);
    consider(&best, last, p, q, edge, least);
    if edge {
        consider(&best, cross(p[1] - p[0], p[3] - p[2]), p, q, edge, least);
        consider(&best, cross(q[1] - q[0], q[3] - q[2]), p, q, edge, least);
    } else {
        consider(&best, cross(p[2] - p[1], p[3] - p[1]), p, q, edge, least);
        consider(&best, cross(q[2] - q[1], q[3] - q[1]), p, q, edge, least);
    }
    return best;
}

/// Whether a plane that turns from `n` to `m` keeps the features apart. Height
/// above it is a quadratic over the substep, positive when its three Bezier
/// coefficients are.
fn turns(p: mat4x3f, q: mat4x3f, edge: bool, n: vec3f, m: vec3f, least: f32) -> bool {
    let some = LITTLE * least;
    let a = n * p;
    let b = 0.5 * (n * q + m * p);
    let c = m * q;
    var lo: vec3f;
    var hi: vec3f;
    if edge {
        lo = vec3f(max(a.z, a.w), max(b.z, b.w), max(c.z, c.w));
        hi = vec3f(min(a.x, a.y), min(b.x, b.y), min(c.x, c.y));
    } else {
        lo = vec3f(max(a.y, max(a.z, a.w)), max(b.y, max(b.z, b.w)), max(c.y, max(c.z, c.w)));
        hi = vec3f(a.x, b.x, c.x);
    }
    // The offset moves evenly from the middle of the first gap to that of the last.
    let level = 0.25 * (lo.x + hi.x + lo.z + hi.z);
    return hi.x - lo.x > some && hi.z - lo.z > least && hi.y - level > some && level - lo.y > some;
}

/// World positions that contacts change lie on one grid, as fine as the largest
/// coordinate allows. So features that move as one keep their gap to the bit.
fn grid() -> f32 { return bitcast<f32>(atomicLoad(&counts[GRID])); }

/// Way of a vertex over the substep, as it will be carried out.
fn way_of(i: u32, grid: f32) -> vec3f {
    let lift = lifted[i];
    let way = moved[i].xyz + lift.xyz;
    if lift.w > 0. { return round(way / grid) * grid; }
    return way;
}

fn face_normal(f: u32) -> vec3f {
    let ids = faces[f].ids;
    let a = origin[ids.x].xyz;
    return unit(cross(origin[ids.y].xyz - a, origin[ids.z].xyz - a));
}

/// Side on which the first feature belongs when both are at the same place:
/// outside what is worn below it, inside what is worn above it. The two layers
/// of one garment lie with their insides together, or the first one outside,
/// which is also where `chamber.rs` lets an empty pocket open.
fn belongs(ids: vec4u, edge: bool, across: vec3f) -> vec3f {
    // The face of the second side; one of a pair of edges stands for its corner.
    let second = select(ids.y, ids.z, edge);
    var n = across;
    let below = face_normal(features[second].z);
    if dot(n, n) == 0. { n = below; }
    let order = vec2u(features[ids.x].w, features[second].w);
    var outside = order.x > order.y;
    if order.x == order.y { outside = dot(face_normal(features[ids.x].z), below) > 0. && ids.x < second; }
    return unit(select(-n, n, (dot(n, below) > 0.) == outside));
}

fn add_motion(i: u32, d: vec3f) {
    let q = vec3i(round(d / UNIT));
    atomicAdd(&sums[8u * i], q.x);
    atomicAdd(&sums[8u * i + 1u], q.y);
    atomicAdd(&sums[8u * i + 2u], q.z);
}

fn take(i: u32) -> vec3f {
    let at = 8u * i;
    return UNIT * vec3f(vec3i(
        atomicExchange(&sums[at], 0),
        atomicExchange(&sums[at + 1u], 0),
        atomicExchange(&sums[at + 2u], 0),
    ));
}
