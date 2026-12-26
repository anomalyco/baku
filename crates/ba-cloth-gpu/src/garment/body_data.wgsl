// Data that the shaders of the body stage share.
const NONE: u32 = 0xffffffffu;
// Vertices with more reachable planes than this are reduced in parallel by a
// full 256-thread workgroup instead of one thread. Every plane is kept (no cap).
const HEAVY_THRESHOLD: u32 = 64u;
struct Setup {
    shells: u32,
    links: u32, // room for links and touches
    touches: u32,
    gap: f32, // largest of all bodies
    travel: f32, // most that any body vertex moves in a substep of this frame
    recovery: f32, // share of a deep penetration that is mended in a substep
    layers: u32, // 1 when contacts between cloth follow
    longest: f32, // longest rest cloth edge (used only for BVH-level ridge keep)
    reach: f32, // largest half thickness of the cloth
    leaves: u32, // first leaf of the tree of triangles
    grain: f32, // typical body edge
    turn: u32, // substeps between two searches for all touches
}
struct ClothTri {
    ids: vec4u, // x, y, z = corners; w = bitmask of edges this triangle owns
    rest: vec4f, // x, y, z = rest edge lengths; w = max(x, y, z)
}
// What the last search promises about a vertex: as long as it stays within
// `reach` of `at` moving on by `drift` per substep, its links are complete.
struct Watch {
    at: vec3f,
    reach: f32, // negative once it has left it
    drift: vec3f,
    since: u32, // substep of the search
    head: u32, // first link
    clear: f32, // no body was closer than this
    far: u32, // 1 when nothing can come near a triangle at this vertex
    near: u32, // closest body triangle
}
struct Ridge {
    a: u32,
    b: u32, // NONE for a corner
    left: u32, // opposite vertices, for a corner the range of its edges
    right: u32, // NONE on a border
    shell: u32,
    // Minimum adjacent triangle height (m). Negative on an open sheet, where
    // cloth may lie on the hollow side.
    blunt: f32,
    // Per-frame sharpness (theta, theta / width); (1e30, 1e30) on borders, (0, 0) when blunt.
    sharp_x: f32,
    sharp_y: f32,
}
struct Link {
    w: vec3f, // weights of the closest point, exactly 0 where it is on an edge
    tri: u32,
    moved: vec3f, // way of that point in this substep
    entry: u32, // triangle through which the vertex last was outside
    depth: f32, // signed distance at the start of the substep
    side: f32, // of a sheet: 1 along its normals, -1 behind, 0 around its border
    next: u32,
    plane: vec4f, // what the vertex may not pass in this substep: normal, offset
}
struct Touch {
    plane: vec4f, // parts the two features in this substep
    next: vec3u, // by corner of the cloth: target vertex id when reachable, else NONE
    side: u32, // 4 cloth triangle + edge, 3 for the triangle itself
    ridge: u32,
    since: u32, // substep of the search
}