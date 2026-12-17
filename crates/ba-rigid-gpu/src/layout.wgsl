// Body state, all velocities in world space. Quaternions xyzw.
struct State {
    p: vec4f, // xyz center of mass, w inverse mass
    q: vec4f,
    v: vec4f, // w indicates an anchored vertical contact
    w: vec4f, // w is quiet time in seconds
}
struct Info {
    dim: vec4f, // xyz box half size OR x radius, z capsule half_segment; w bounding radius
    mat: vec4f, // friction, restitution, linear & angular damping
    inertia0: vec4f, // columns of local inverse inertia; w components store COM offset
    inertia1: vec4f,
    inertia2: vec4f,
    geo: vec4u, // shape 0 sphere / 1 box / 2 capsule / 3 hull / 4 mesh, first triangle, count, keyframes offset+1 (0 if none)
}
struct Triangle { a: vec4f, b: vec4f, c: vec4f }
struct Params {
    gravity: vec4f, // w substep dt
    counts: vec4u, // body count, grid size, substeps, static/oversized count
    tuning: vec4f, // cell size, inverse cell size, ...
}
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read> src: array<State>;
@group(0) @binding(2) var<storage, read_write> dst: array<State>;
@group(0) @binding(3) var<storage, read> info: array<Info>;
@group(0) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(5) var<storage, read_write> grid: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> contacts: array<Constraint>;
@group(0) @binding(7) var<storage, read> keys: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> history: array<vec4f>;

fn rotate(q: vec4f, v: vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn inverseRotate(q: vec4f, v: vec3f) -> vec3f {
    return rotate(vec4f(-q.xyz, q.w), v);
}
struct Contact {
    normal: vec3f, // unit, points from B to A
    depth: f32, // positive for overlap, negative for no contact
    point: vec3f, // world space
}
fn miss() -> Contact { return Contact(vec3f(0), -1.0, vec3f(0)); }

struct Constraint {
    normal: vec3f, other: u32,
    armA: vec3f, depth: f32,
    armB: vec3f, bounce: f32,
    impulse: vec3f, lambda: f32,
}
