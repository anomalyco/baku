// Walk over a tree of `bvh.rs`. Holds no bindings, so any shader can include it.
const BVH_INNER: u32 = 0xffffffffu;
struct BvhNode {
    lo: vec3f,
    primitive: u32, // index in the list the tree was built from, BVH_INNER above the leaves
    hi: vec3f,
    unused: u32,
}

fn bvh_overlaps(node: BvhNode, lo: vec3f, hi: vec3f) -> bool {
    return all(node.lo <= hi) && all(node.hi >= lo);
}

// How close `p` can be to anything in the box.
fn bvh_distance(node: BvhNode, p: vec3f) -> f32 {
    return length(max(max(node.lo - p, p - node.hi), vec3f(0.)));
}

// The node to visit after `n`, 0 when the walk is over. Children of n are
// 4n+1 to 4n+4, so the way back up follows from the index and needs no stack.
fn bvh_next(n: u32, enter: bool) -> u32 {
    if enter { return 4u * n + 1u; }
    var m = n;
    while m != 0u && (m & 3u) == 0u { m = (m >> 2u) - 1u; }
    return select(m + 1u, 0u, m == 0u);
}
