// Fits the boxes of a tree. One workgroup covers 1024 nodes of a level and
// writes the five levels above them.
struct Level {
    first: u32, // node index of the first box of the level below
    count: u32, // boxes in use on that level
    leaves: u32, // 1 when they are fitted here from the vertices
    substeps: f32, // how far ahead the boxes reach
    margin: f32,
}
struct Extent { lo: vec3f, hi: vec3f }
@group(1) @binding(0) var<uniform> level: Level;
@group(1) @binding(1) var<storage, read> primitives: array<vec4u>; // vertices, index in the caller's list
@group(1) @binding(2) var<storage, read_write> nodes: array<BvhNode>;
var<workgroup> shared_box: array<Extent, 256>;

fn nothing() -> Extent { return Extent(vec3f(3e38), vec3f(-3e38)); }
fn join(a: Extent, b: Extent) -> Extent { return Extent(min(a.lo, b.lo), max(a.hi, b.hi)); }

fn leaf(p: vec4u) -> Extent {
    if !kept(p.w) { return nothing(); }
    var b = nothing();
    for (var k = 0u; k < 3u; k++) {
        let from_ = at(p[k], 0.);
        let to_ = at(p[k], level.substeps);
        b = join(b, Extent(min(from_, to_) - room(p[k]), max(from_, to_) + room(p[k])));
    }
    return Extent(b.lo - level.margin, b.hi + level.margin);
}

@compute @workgroup_size(256)
fn refit(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
    let used = 4u * id.x < level.count;
    var b = nothing();
    for (var child = 4u * id.x; child < min(4u * id.x + 4u, level.count); child++) {
        if level.leaves == 1u {
            let p = primitives[child];
            let fit = leaf(p);
            nodes[level.first + child] = BvhNode(fit.lo, p.w, fit.hi, 0u);
            b = join(b, fit);
        } else {
            let node = nodes[level.first + child];
            b = join(b, Extent(node.lo, node.hi));
        }
    }
    shared_box[local] = b;
    var first = level.first;
    if first > 0u {
        first = (first - 1u) / 4u;
        if used { nodes[first + id.x] = BvhNode(b.lo, BVH_INNER, b.hi, 0u); }
    }
    for (var stride = 4u; stride <= 256u; stride *= 4u) {
        workgroupBarrier();
        if first == 0u { continue; }
        first = (first - 1u) / 4u;
        if local % stride == 0u && used {
            for (var k = 1u; k < 4u; k++) { b = join(b, shared_box[local + k * (stride / 4u)]); }
            shared_box[local] = b;
            nodes[first + id.x / stride] = BvhNode(b.lo, BVH_INNER, b.hi, 0u);
        }
    }
}
