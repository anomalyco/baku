// Shared cloth state, prepended to the shader of every stage.
struct Substep {
    gravity: vec4f, // w = dt
    time: vec4f, // frame fraction at the start and end of the substep, 1/dt, seconds at its end
    counts: vec4u, // vertices, triangles, index of the substep, substeps in this frame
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

