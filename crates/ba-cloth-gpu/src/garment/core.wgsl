// Shared cloth state, prepended to the shader of every stage.
struct Substep {
    gravity: vec4f, // w = dt
    time: vec4f, // frame fraction at the start and end of the substep, 1/dt, seconds at its end
    counts: vec4u, // vertices, triangles, index of the substep, substeps in this frame
    keep: vec4f, // shares of the last substep's pull (x) and of its contacts' push (y) that this one starts with
}
@group(0) @binding(0) var<uniform> u: Substep;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>; // position, inverse mass (0 = held)
@group(0) @binding(2) var<storage, read_write> origin: array<vec4f>; // position at the start of the substep
@group(0) @binding(3) var<storage, read_write> v: array<vec4f>; // velocity
@group(0) @binding(4) var<storage, read_write> status: array<atomic<u32>>;
// Part of the way from `origin` to `x` that mends a position and is no speed.
@group(0) @binding(5) var<storage, read_write> repair: array<vec4f>;

const FAIL_STATE: u32 = 1u;
const FAIL_CAPACITY: u32 = 2u;

// Centralized status buffer word indices (mirrors `sim.rs`).
const STATUS_FLAGS: u32 = 0u;
const STATUS_BODY_LINKS: u32 = 4u;
const STATUS_BODY_TOUCHES: u32 = 5u;
const STATUS_BODY_TOUCH_COUNT: u32 = 6u;
const STATUS_BEND_URGE: u32 = 8u;
const STATUS_BEND_URGE_FRAC: u32 = 9u;
const STATUS_NEED_PAIRS: u32 = 40u;
const STATUS_NEED_CONTACTS: u32 = 41u;
const STATUS_NEED_CUTS: u32 = 42u;
const STATUS_STRAY: u32 = 43u;
const STATUS_CROSSING: u32 = 44u;
const STATUS_MORE: u32 = 45u;
const STATUS_ALL_CUTS: u32 = 46u;
const STATUS_ALL_TIES: u32 = 47u;
const STATUS_ROUNDS: u32 = 48u;
const STATUS_TOUCHING: u32 = 49u;
const STATUS_LET_THROUGH: u32 = 50u;
const STATUS_TANGLES: u32 = 51u;
const STATUS_SEARCHES: u32 = 52u;
const STATUS_MEAN: u32 = 53u; // 4 words: 53..57
const STATUS_WIDEST: u32 = 57u;
const STATUS_PUSHED: u32 = 58u;
const STATUS_MOST_NEAR: u32 = 59u;
const STATUS_CLOSE: u32 = 60u;
const STATUS_NEED_MEETS: u32 = 61u;
const STATUS_WILD: u32 = 62u;

fn fail(flag: u32) { atomicOr(&status[STATUS_FLAGS], flag); }

// Moves a vertex from `p`. Positions are coarse next to the way of a substep.
// What rounding adds to it is no speed: it would shake light cloth and leak
// momentum. The step is rounded by hand to the grid of the position, because
// compilers take p + by - p for by.
fn shift(i: u32, p: vec4f, by: vec3f) {
    let far = max(abs(p.xyz), abs(p.xyz + by));
    let grid = bitcast<vec3f>(bitcast<vec3u>(far) & vec3u(0x7f800000u)) * exp2(-23.);
    let step = round(by / max(grid, vec3f(1e-30))) * grid;
    x[i] = vec4f(p.xyz + step, p.w);
    repair[i] += vec4f(step - by, 0.);
}
