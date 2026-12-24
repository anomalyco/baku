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

fn fail(flag: u32) { atomicOr(&status[0], flag); }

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
