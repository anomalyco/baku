// Cloth against moving bodies.
//
// A link ties a cloth vertex to one side of a body: it names the closest point
// of the surface near it and follows that point over the triangles. All links of
// a vertex are solved together, so a vertex between two surfaces has one answer.
// A touch is a cloth edge near a sharp body edge, or a cloth triangle near a
// sharp corner, which the vertices alone would let through.
struct Shell {
    lo: vec3f, // box at the start of the frame
    gap: f32,
    hi: vec3f,
    friction: f32,
    solid: u32, // 0: two-sided, 1: closed volume, 2: oriented open surface
    first: u32, // one of its triangles
}
@group(1) @binding(0) var<uniform> setup: Setup;
@group(1) @binding(1) var<storage, read> start: array<vec4f>; // body vertices, w = 1 on a border
@group(1) @binding(2) var<storage, read> end: array<vec4f>;
@group(1) @binding(3) var<storage, read> tris: array<Triangle>;
@group(1) @binding(4) var<storage, read> fans: array<u32>; // ranges by vertex, then the triangles
@group(1) @binding(5) var<storage, read> shells: array<Shell>;
@group(1) @binding(6) var<storage, read> ridges: array<Ridge>;
// Boxes of the triangles at the start of the frame and of what they move in it,
// then the same for sharp edges and corners.
@group(1) @binding(7) var<storage, read> boxes: array<BvhNode>;
@group(1) @binding(8) var<storage, read> ways: array<BvhNode>;
@group(1) @binding(9) var<storage, read> ridge_boxes: array<BvhNode>;
@group(1) @binding(10) var<storage, read> ridge_ways: array<BvhNode>;
@group(1) @binding(11) var<storage, read> cover: array<vec4f>; // half thickness, static and kinetic friction, inverse mass
@group(1) @binding(12) var<storage, read> cloth: array<ClothTri>; // corners + owned-edge mask, and rest edge lengths
@group(1) @binding(13) var<storage, read_write> watch: array<Watch>;
@group(1) @binding(14) var<storage, read_write> used: array<atomic<u32>, 8>; // links, touches, wanted, plane_cursor, heavy_count
@group(1) @binding(15) var<storage, read_write> sums: array<array<atomic<u32>, 24>>;
@group(1) @binding(16) var<storage, read_write> carry: array<vec4f>; // way of the body next to a vertex, w = 1 where it is pressed, 2 from both sides, 3 where it is held between them
// Layout (7n + T): [0..n) deg/write_at, [n..n+T) tri last_search, [n+T..2n+T) wanted,
// [2n+T..3n+T) longest_edge, [3n+T..4n+T) heavy_list, [4n+T..6n+T) plane_range (base,count),
// [6n+T..7n+T) rest_edge.
@group(1) @binding(17) var<storage, read_write> heads: array<atomic<u32>>;
@group(1) @binding(18) var<storage, read_write> links: array<Link>;
@group(1) @binding(19) var<storage, read_write> fresh: array<Link>;
@group(1) @binding(20) var<storage, read_write> touches: array<Touch>;
@group(1) @binding(21) var<storage, read_write> planes: array<vec4f>;

fn touch_index(group: vec3u, groups: vec3u, local: u32) -> u32 {
    return (group.y * groups.x + group.x) * 64u + local;
}

fn sharp_for(s: vec2f, g: f32, l: f32) -> bool {
    return s.x >= 1e30 || s.x * l > 2. * g || s.y * l * l > 4. * g;
}

const WORD: f32 = 4294967296.;
const FIXED: f32 = 1099511627776.; // 1e-12

// Sums over touches are whole numbers of 64 bits, so neither the order nor the
// number of the touches changes them.
fn gather(i: u32, k: u32, value: f32) {
    // Split the magnitude before negating in two's complement: adding 2^32 to a
    // small negative f32 would drop its bottom 8 bits and round [-128, -1] to
    // 2^32 (out of range for u32).
    let mag = round(abs(value) * FIXED);
    if !(mag > 0.) { return; }
    let hi_f = floor(mag / WORD);
    var lo = u32(mag - hi_f * WORD);
    var hi = u32(hi_f);
    if value < 0. {
        lo = ~lo + 1u;
        hi = ~hi + u32(lo == 0u);
    }
    let before = atomicAdd(&sums[i][k], lo);
    let more = hi + u32(before + lo < before);
    if more != 0u { atomicAdd(&sums[i][k + 12u], more); }
}
fn touched(i: u32, k: u32) -> bool {
    return (atomicLoad(&sums[i][k]) | atomicLoad(&sums[i][k + 12u])) != 0u;
}
fn gathered(i: u32, k: u32) -> f32 {
    let lo = atomicLoad(&sums[i][k]);
    let hi = atomicLoad(&sums[i][k + 12u]);
    atomicStore(&sums[i][k], 0u);
    atomicStore(&sums[i][k + 12u], 0u);
    if (hi & 0x80000000u) != 0u {
        let nlo = ~lo + 1u;
        let nhi = ~hi + u32(nlo == 0u);
        return -(f32(nhi) * WORD + f32(nlo)) / FIXED;
    }
    return (f32(hi) * WORD + f32(lo)) / FIXED;
}

struct Triangle { ids: vec4u, across: vec4u } // w = shell; triangle beyond each edge
struct Face { a: vec3f, b: vec3f, c: vec3f }
struct Hit { w: vec3f, tri: u32, d: f32, tiny: f32 }
struct Contact { n: vec3f, d: f32, q: vec3f }

// Exact where the body stands still, which `mix` is not.
fn flesh(i: u32, t: f32) -> vec3f { return start[i].xyz + (end[i].xyz - start[i].xyz) * t; }
fn face(t: u32, time: f32) -> Face {
    let f = tris[t].ids;
    return Face(flesh(f.x, time), flesh(f.y, time), flesh(f.z, time));
}
fn weigh(f: Face, w: vec3f) -> vec3f { return f.a + w.y * (f.b - f.a) + w.z * (f.c - f.a); }
fn unit(a: vec3f) -> vec3f {
    let l = length(a);
    return select(vec3f(0.), a / l, l > 0.);
}
fn normal(f: Face) -> vec3f { return unit(cross(f.b - f.a, f.c - f.a)); }

// Axes that move along with a triangle, to turn directions the way it turns.
fn axes(f: Face) -> mat3x3f {
    let e = unit(f.b - f.a);
    let n = normal(f);
    return mat3x3f(e, cross(n, e), n);
}
fn turned(v: vec3f, before: Face, after: Face) -> vec3f { return axes(after) * (v * axes(before)); }

// Rounding in a point of a triangle, which grows with the triangle.
fn blur(f: Face) -> f32 { return 1e-6 * (distance(f.a, f.b) + distance(f.a, f.c)); }

fn near(p: vec3f, time: f32, t: u32) -> Hit {
    let f = face(t, time);
    let w = closest_on_triangle(p, f.a, f.b, f.c);
    return Hit(w, t, distance(p, weigh(f, w)), blur(f));
}

// Edge that a point without weight on one corner lies on.
fn edge_of(w: vec3f) -> u32 { return select(select(2u, 1u, w.x == 0.), 0u, w.z == 0.); }
fn corner_of(w: vec3f) -> u32 { return select(select(2u, 1u, w.y > 0.), 0u, w.x > 0.); }
fn zeros(w: vec3f) -> u32 { return u32(w.x == 0.) + u32(w.y == 0.) + u32(w.z == 0.); }

// The closest point on the triangles that share the edge or corner of `h`,
// `h` itself where none is closer.
fn around(h: Hit, p: vec3f, time: f32) -> Hit {
    let n = zeros(h.w);
    var best = h;
    if n == 1u {
        let t = tris[h.tri].across[edge_of(h.w)];
        if t != NONE {
            let other = near(p, time, t);
            if other.d < h.d - h.tiny { best = other; }
        }
    } else if n == 2u {
        let v = tris[h.tri].ids[corner_of(h.w)];
        for (var k = fans[v]; k < fans[v + 1u]; k++) {
            let other = near(p, time, fans[k]);
            if other.d < best.d - h.tiny { best = other; }
        }
    }
    return best;
}

// Walks downhill from triangle `t`. Every step is closer by more than rounding,
// so the walk ends.
fn slide(p: vec3f, time: f32, t: u32) -> Hit {
    var h = near(p, time, t);
    loop {
        let next = around(h, p, time);
        if next.tri == h.tri { break; }
        h = next;
    }
    return h;
}

// Normal of the closest feature. Weighted by angle at a corner, so its sign tells
// inside from outside wherever the closest point lies.
fn outward(tri: u32, w: vec3f, time: f32) -> vec3f {
    let n = normal(face(tri, time));
    let z = zeros(w);
    if z == 1u {
        let t = tris[tri].across[edge_of(w)];
        if t != NONE { return unit(n + normal(face(t, time))); }
    } else if z == 2u {
        let v = tris[tri].ids[corner_of(w)];
        var sum = vec3f(0.);
        for (var k = fans[v]; k < fans[v + 1u]; k++) {
            let ids = tris[fans[k]].ids;
            let f = face(fans[k], time);
            let p = flesh(v, time);
            var arms = array<vec3f, 2>(f.b - p, f.c - p);
            if ids.y == v { arms = array<vec3f, 2>(f.c - p, f.a - p); }
            if ids.z == v { arms = array<vec3f, 2>(f.a - p, f.b - p); }
            let c = cross(arms[0], arms[1]);
            sum += unit(c) * atan2(length(c), dot(arms[0], arms[1]));
        }
        return unit(sum);
    }
    return n;
}

fn on_border(tri: u32, w: vec3f) -> bool {
    let z = zeros(w);
    if z == 1u { return tris[tri].across[edge_of(w)] == NONE; }
    return z == 2u && start[tris[tri].ids[corner_of(w)]].w == 1.;
}

fn contact(p: vec3f, time: f32, tri: u32, w: vec3f, side: f32) -> Contact {
    let f = face(tri, time);
    let q = weigh(f, w);
    let away = p - q;
    let l = length(away);
    if on_border(tri, w) && l > 0. { return Contact(away / l, l, q); }
    let n = outward(tri, w, time) * side;
    let along = dot(away, n);
    // Also where an edge is so flat that its own direction is lost in rounding.
    if zeros(w) == 0u || distance(away, n * along) < 4. * blur(f) { return Contact(n, along, q); }
    let s = select(-1., 1., along >= 0.);
    return Contact(away * s / l, l * s, q);
}

struct Followed { link: Link, contact: Contact }
fn follow(link: Link, p: vec3f, time: f32) -> Followed {
    var next = link;
    let h = slide(p, time, link.tri);
    next.tri = h.tri;
    next.w = h.w;
    let kind = shells[tris[h.tri].ids.w].solid;
    if kind != 1u {
        if on_border(h.tri, h.w) {
            next.side = 0.;
        } else if kind == 2u {
            next.side = 1.;
        } else if link.side == 0. {
            let q = weigh(face(h.tri, time), h.w);
            next.side = select(-1., 1., dot(p - q, outward(h.tri, h.w, time)) >= 0.);
        }
    }
    var c = contact(p, time, h.tri, h.w, next.side);
    if c.d >= 0. {
        next.entry = h.tri;
    } else if dot(outward(h.tri, h.w, time), normal(face(link.entry, time))) <= 0. {
        // Past the middle of a limb the closest point is on the far side. The way
        // out is where the cloth came in.
        next.tri = link.tri;
        next.w = link.w;
        let n = outward(link.tri, link.w, time) * next.side;
        let q = weigh(face(link.tri, time), link.w);
        c = Contact(n, dot(p - q, n), q);
    }
    return Followed(next, c);
}

// Whether a link to the same place is in the list already.
fn known(head: u32, q: vec3f, time: f32) -> bool {
    for (var l = head; l != NONE; l = fresh[l].next) {
        let f = face(fresh[l].tri, time);
        if distance(q, weigh(f, fresh[l].w)) < 4. * blur(f) { return true; }
    }
    return false;
}

fn add(link: Link, head: u32) -> u32 {
    let slot = atomicAdd(&used[0], 1u);
    if slot >= setup.links {
        atomicMax(&status[STATUS_BODY_LINKS], slot + 1u);
        fail(FAIL_CAPACITY);
        return head;
    }
    fresh[slot] = link;
    fresh[slot].next = head;
    return slot;
}

// A tree over positions and one over the ways of the same primitives give boxes
// that travel with a limb instead of sweeping over all that it passes.
fn moved_box(node: BvhNode, way: BvhNode, time: f32) -> BvhNode {
    return BvhNode(node.lo + way.lo * time, node.primitive, node.hi + way.hi * time, 0u);
}
// Whether the box could come within `room` of `lo`–`hi`, which moves by `drift`
// per substep, until the end of the frame.
fn comes_near(node: BvhNode, way: BvhNode, lo: vec3f, hi: vec3f, drift: vec3f, left: f32) -> bool {
    let a = moved_box(node, way, u.time.x);
    let b = moved_box(node, way, u.time.x + (u.time.y - u.time.x) * left);
    let by = drift * left;
    return all(min(a.lo, b.lo - by) <= hi) && all(max(a.hi, b.hi - by) >= lo);
}

fn closest_in(shell: u32, p: vec3f, time: f32, guess: u32, band: f32) -> Hit {
    var best = near(p, time, select(shells[shell].first, guess, tris[guess].ids.w == shell));
    var n = 0u;
    loop {
        let node = moved_box(boxes[n], ways[n], time);
        let hit = bvh_distance(node, p) < min(best.d, band);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner && tris[node.primitive].ids.w == shell {
            let h = near(p, time, node.primitive);
            if h.d < best.d { best = h; }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
    return best;
}

fn substeps_left() -> f32 { return f32(u.counts.w - u.counts.z); }

@compute @workgroup_size(1)
fn renew() {
    if u.counts.z == 0u {
        atomicStore(&used[0], 0u);
        atomicStore(&used[5], 0u);
    }
    atomicStore(&used[1], 0u);
}

@compute @workgroup_size(256)
fn reset_edges(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let n = u.counts.x;
    if i >= n { return; }
    let t = u.counts.y;
    atomicStore(&heads[i], 0u);
    atomicStore(&heads[2u * n + t + i], atomicLoad(&heads[6u * n + t + i]));
}

@compute @workgroup_size(256)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.y { return; }
    let ids = cloth[id.x].ids;
    let a = origin[ids.x].xyz;
    let b = origin[ids.y].xyz;
    let c = origin[ids.z].xyz;
    let most = max(distance(a, b), max(distance(b, c), distance(c, a)));
    let base = 2u * u.counts.x + u.counts.y;
    let bits = bitcast<u32>(most);
    // Positive numbers are in the order of their bits.
    for (var k = 0u; k < 3u; k++) { atomicMax(&heads[base + ids[k]], bits); }
}
fn rest_edge(i: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&heads[6u * u.counts.x + u.counts.y + i]));
}
// With some room to stretch before the next frame, local to vertex `i`.
fn longest_edge(i: u32) -> f32 {
    return 1.25 * bitcast<f32>(atomicLoad(&heads[2u * u.counts.x + u.counts.y + i]));
}

fn near_children(n: u32, p: vec3f, room: f32, drift: vec3f, left: f32, clear: f32) -> u32 {
    var open = 0u;
    for (var k = 0u; k < 4u; k++) {
        let node = boxes[4u * n + 1u + k];
        let way = ways[4u * n + 1u + k];
        let hit = comes_near(node, way, p - room, p + room, drift, left)
            || bvh_distance(moved_box(node, way, u.time.x), p) < clear;
        open |= u32(hit) << k;
    }
    return open;
}

// The first search of a frame takes every vertex, later ones those on the list.
fn wanted_vertex(slot: u32) -> u32 {
    if u.counts.z == 0u { return min(slot, u.counts.x); }
    if slot >= atomicLoad(&used[2]) { return u.counts.x; }
    return atomicLoad(&heads[u.counts.x + u.counts.y + slot]);
}

// Finds the links of a vertex from the start of this substep to the end of the
// frame, or until it strays.
@compute @workgroup_size(64)
fn seek(@builtin(global_invocation_id) id: vec3u) {
    if atomicLoad(&used[5]) != 0u { return; }
    let i = wanted_vertex(id.x);
    if i >= u.counts.x { return; }
    let k = u.counts.z;
    let now = u.time.x;
    let old = watch[i];
    var left = substeps_left();
    let p = origin[i].xyz;
    let half_cloth = cover[i].x;
    let widest = setup.gap + half_cloth;
    var drift = vec3f(0.);
    if old.head != NONE {
        let l = links[old.head];
        drift = weigh(face(l.tri, u.time.y), l.w) - weigh(face(l.tri, now), l.w);
    } else {
        // Where a body may come by, its own frame of reference leaves the fewest
        // triangles that could.
        let h = near(p, now, old.near);
        if h.d < widest + setup.travel * left { drift = weigh(face(h.tri, u.time.y), h.w) - weigh(face(h.tri, now), h.w); }
    }
    let dt = u.gravity.w;
    let step = x[i].xyz - p;
    let exp_mask = vec3u(0x7f800000u);
    if any((bitcast<vec3u>(step) & exp_mask) == exp_mask) || !all(abs(x[i].xyz) < vec3f(1e6)) {
        fail(FAIL_STATE);
        return;
    }
    // Contacts between cloth move it further, by about their thickness.
    let spare = half_cloth * select(0.25, 2., setup.layers == 1u);
    // Fast cloth is searched for again before the frame ends, or its reach would
    // take in the whole body.
    let base_span = 2. * min(rest_edge(i), setup.grain);
    let rel_step = length(step - drift);
    let fall = length(u.gravity.xyz) * dt * dt;
    // For an extreme single-substep jump (e.g. a poked or snapped-back vertex),
    // search a tight 1-substep swept tube along `step` instead of a giant sphere
    // covering the whole body; `body_plan::check` re-searches it next substep.
    let fast_tube = rel_step > 4. * max(rest_edge(i), setup.grain);
    var reach = 0.;
    if fast_tube {
        drift = step;
        left = 1.;
        reach = base_span + fall + spare;
    } else {
        let speed = 1.25 * rel_step;
        reach = min((speed + fall * left) * left, max(speed + fall, base_span)) + spare;
    }
    var head = NONE;
    var clear = 0.;
    if k > 0u { clear = old.clear - distance(p, old.at) - setup.travel * f32(k - old.since); }
    let lost = k == 0u || distance(p, old.at + old.drift * f32(k - old.since)) > -old.reach;
    if !fast_tube && old.head == NONE && !lost && clear > widest + reach + setup.travel * left {
        watch[i] = watch_free(i, p, reach, drift, clear, left, old.near);
        return;
    }
    let held = x[i].w == 0.;
    if !held {
        for (var l = old.head; l != NONE; l = links[l].next) {
            let f = follow(links[l], p, now);
            let far = widest + reach + (setup.travel + length(drift)) * left;
            if f.contact.d < far && !known(head, f.contact.q, now) { head = add(f.link, head); }
        }
    }
    clear = widest + reach;
    if k == 0u && !fast_tube { clear += longest_edge(i) + 1.5 * (length(step) + setup.travel) * f32(u.counts.w); }
    // The triangle that was closest before is a good first guess.
    var closest = old.near;
    clear = min(clear, near(p, now, closest).d);
    let room = widest + reach;
    // Takes four brothers at a time. Those still to visit are kept as four bits for
    // each level above; node numbers have 32 bits, so there are 16 levels at most.
    var above = vec2u(0u);
    var parent = 0u;
    var open = near_children(0u, p, room, drift, left, clear);
    loop {
        if open == 0u {
            if parent == 0u { break; }
            parent = (parent - 1u) / 4u;
            open = above.x & 15u;
            above = vec2u(above.x >> 4u | above.y << 28u, above.y >> 4u);
            continue;
        }
        let child = 4u * parent + 1u + countTrailingZeros(open);
        open &= open - 1u;
        if child < setup.leaves {
            above = vec2u(above.x << 4u | open, above.y << 4u | above.x >> 28u);
            parent = child;
            open = near_children(child, p, room, drift, left, clear);
        } else {
            let t = boxes[child].primitive;
            let h = near(p, now, t);
            if h.d < clear {
                clear = h.d;
                closest = t;
            }
            let ids = tris[t].ids;
            let share = u.time.y - u.time.x;
            var faster = 0.;
            for (var c = 0u; c < 3u; c++) {
                let way = (end[ids[c]].xyz - start[ids[c]].xyz) * share;
                faster = max(faster, distance(way, drift));
            }
            let shell = shells[ids.w];
            if !held && h.d <= shell.gap + half_cloth + reach + faster * left && around(h, p, now).tri == t {
                let c = contact(p, now, t, h.w, 1.);
                var side = select(-1., 1., c.d >= 0.);
                if on_border(t, h.w) { side = 0.; }
                // From inside a body only the way the cloth came counts.
                if (shell.solid == 0u || side == 1. || (shell.solid == 2u && side == 0.)) && !known(head, c.q, now) {
                    head = add(Link(h.w, t, vec3f(0.), t, 0., side, NONE, vec4f(0.)), head);
                }
            }
        }
    }
    if lost && !held {
        // Cloth that no link followed in may be inside.
        for (var s = 0u; s < setup.shells; s++) {
            let shell = shells[s];
            // An open layer has no inside test. Recover a local overlap from
            // the nearest feature only, never from the far side of a fold.
            let band = select(0., rest_edge(i) + half_cloth + shell.gap, shell.solid == 2u);
            if shell.solid == 0u || any(p < shell.lo - band) || any(p > shell.hi + band) { continue; }
            var tied = false;
            for (var l = head; l != NONE; l = fresh[l].next) {
                let other = fresh[l];
                if tris[other.tri].ids.w == s { tied |= contact(p, now, other.tri, other.w, 1.).d < 0.; }
            }
            if tied { continue; }
            let h = closest_in(s, p, now, closest, select(3.402823e38, band, shell.solid == 2u));
            if shell.solid == 2u && (h.d > band || on_border(h.tri, h.w)) { continue; }
            if contact(p, now, h.tri, h.w, 1.).d < 0. {
                head = add(Link(h.w, h.tri, vec3f(0.), h.tri, 0., 1., NONE, vec4f(0.)), head);
            }
        }
    }
    if fast_tube {
        watch[i] = Watch(p, reach, drift, k, head, clear, 2u, closest);
    } else if head == NONE {
        watch[i] = watch_free(i, p, reach, drift, clear, left, closest);
    } else {
        watch[i] = Watch(p, reach, drift, k, head, clear, 0u, closest);
    }
}

fn watch_free(i: u32, p: vec3f, reach: f32, drift: vec3f, clear: f32, left: f32, closest: u32) -> Watch {
    let room = clear - setup.gap - setup.reach - longest_edge(i) - setup.travel * left;
    // Far away it is known for as long as it stays there, whichever way it moves.
    if room >= reach { return Watch(p, room, vec3f(0.), u.counts.z, NONE, clear, 1u, closest); }
    return Watch(p, reach, drift, u.counts.z, NONE, clear, 0u, closest);
}

@compute @workgroup_size(64)
fn adopt(@builtin(global_invocation_id) id: vec3u) {
    if atomicLoad(&used[5]) != 0u { return; }
    let i = wanted_vertex(id.x);
    if i >= u.counts.x { return; }
    for (var l = watch[i].head; l != NONE; l = fresh[l].next) { links[l] = fresh[l]; }
}

// Finds the sharp body edges and corners near a cloth triangle.
@compute @workgroup_size(64)
fn brink(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.y || atomicLoad(&used[5]) != 0u { return; }
    let tri = cloth[id.x];
    let ids = tri.ids;
    let rest = tri.rest;
    let now = u.time.x;
    let w = array<Watch, 3>(watch[ids.x], watch[ids.y], watch[ids.z]);
    let all_again = u.counts.z % setup.turn == 0u;
    if !all_again && all(vec3u(w[0].since, w[1].since, w[2].since) != vec3u(u.counts.z)) { return; }
    let any_fast = w[0].far == 2u || w[1].far == 2u || w[2].far == 2u;
    // Until all of them are searched for again (or 1 substep for a fast-tube corner).
    let left = select(min(substeps_left(), f32(setup.turn - u.counts.z % setup.turn)), 1., any_fast);
    // Whatever it touched before is found again.
    atomicStore(&heads[u.counts.x + id.x], u.counts.z);
    let p = array<vec3f, 3>(origin[ids.x].xyz, origin[ids.y].xyz, origin[ids.z].xyz);
    let drift = select((w[0].drift + w[1].drift + w[2].drift) / 3., vec3f(0.), any_fast);
    let halves = vec3f(cover[ids.x].x, cover[ids.y].x, cover[ids.z].x);
    let half_cloth = max(halves.x, max(halves.y, halves.z));
    let min_half = min(halves.x, min(halves.y, halves.z));
    var reach_k = vec3f(0.);
    var reach = 0.;
    var lo = vec3f(3e38);
    var hi = vec3f(-3e38);
    let pad = setup.gap + half_cloth;
    for (var k = 0u; k < 3u; k++) {
        let c0 = w[k].at + w[k].drift * f32(u.counts.z - w[k].since);
        let c1 = c0 + (w[k].drift - drift) * left;
        let rk_box = w[k].reach + pad;
        lo = min(lo, min(p[k], min(c0, c1)) - rk_box);
        hi = max(hi, max(p[k], max(c0, c1)) + rk_box);
        let strayed = distance(p[k], c0);
        let rk = w[k].reach + strayed + distance(w[k].drift, drift) * left;
        reach_k[k] = rk;
        reach = max(reach, rk);
    }
    let near_by = pad + reach;
    let size = max(distance(p[0], p[1]), max(distance(p[1], p[2]), distance(p[2], p[0])));
    var clear = 1e30;
    var most = 0.;
    for (var k = 0u; k < 3u; k++) {
        let since = f32(u.counts.z - w[k].since);
        let own = w[k].clear - distance(p[k], w[k].at) - setup.travel * since;
        clear = min(clear, own);
        most = max(most, own);
    }
    // Every point is that close to its nearest corner, and to any of them.
    if max(clear - 0.58 * size, most - size) > near_by + (setup.travel + length(drift)) * left { return; }
    if !any_fast {
        lo = min(p[0], min(p[1], p[2])) - near_by;
        hi = max(p[0], max(p[1], p[2])) + near_by;
    }
    let share = u.time.y - u.time.x;
    var n = 0u;
    loop {
        let node = ridge_boxes[n];
        let hit = comes_near(node, ridge_ways[n], lo, hi, drift, left);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let r = ridges[node.primitive];
            let sh = vec2f(r.sharp_x, r.sharp_y);
            let sgap = shells[r.shell].gap;
            if r.b == NONE {
                if sharp_for(sh, sgap + min_half, rest.w) {
                    let a = flesh(r.a, now);
                    let faster = distance((end[r.a].xyz - start[r.a].xyz) * share, drift);
                    let c = closest_on_triangle(a, p[0], p[1], p[2]);
                    let q = weigh(Face(p[0], p[1], p[2]), c);
                    if distance(a, q) <= sgap + half_cloth + reach + faster * left {
                        note(4u * id.x + 3u, node.primitive);
                    }
                }
            } else if ids.w != 0u && sharp_for(sh, sgap + min_half, rest.w) {
                let a = flesh(r.a, now);
                let b = flesh(r.b, now);
                let faster = max(
                    distance((end[r.a].xyz - start[r.a].xyz) * share, drift),
                    distance((end[r.b].xyz - start[r.b].xyz) * share, drift),
                );
                for (var k = 0u; k < 3u; k++) {
                    if (ids.w >> k & 1u) == 0u { continue; }
                    let k1 = (k + 1u) % 3u;
                    if !sharp_for(sh, sgap + min(halves[k], halves[k1]), rest[k]) { continue; }
                    let c = p[k];
                    let e = p[k1];
                    let edge_near = sgap + max(halves[k], halves[k1]) + max(reach_k[k], reach_k[k1]);
                    let s = closest_on_segments(c, e, a, b);
                    let gap = distance(c + s.x * (e - c), a + s.y * (b - a));
                    if gap <= edge_near + faster * left { note(4u * id.x + k, node.primitive); }
                }
            }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
}

fn note(side: u32, ridge: u32) {
    let slot = atomicAdd(&used[1], 1u);
    if slot >= setup.touches {
        atomicMax(&status[STATUS_BODY_TOUCHES], slot + 1u);
        fail(FAIL_CAPACITY);
        return;
    }
    touches[slot] = Touch(vec4f(0.), vec3u(NONE), side, ridge, u.counts.z);
}

// Distance to restore from `depth`. A shallow gap closes at once, a deep one over
// a few substeps, so that cloth put on inside a body does not jump.
fn wanted(depth: f32, full: f32) -> f32 {
    let missing = full - depth;
    if missing <= full { return full; }
    return depth + missing * setup.recovery;
}

// Coulomb: `slip` is the way over the surface, `press` the way the surface pushed.
fn stick(slip: vec3f, press: f32, still: f32, sliding: f32) -> vec3f {
    let l = length(slip);
    if l <= still * press { return slip; }
    return slip * (min(l, sliding * press) / l);
}

fn pierces(p: vec3f, q: vec3f, a: vec3f, b: vec3f, c: vec3f) -> bool {
    let n = cross(b - a, c - a);
    if (dot(p - a, n) > 0.) == (dot(q - a, n) > 0.) { return false; }
    let e = q - p;
    let s = vec3f(
        dot(e, cross(a - p, b - p)),
        dot(e, cross(b - p, c - p)),
        dot(e, cross(c - p, a - p)),
    );
    return all(s >= vec3f(0.)) || all(s <= vec3f(0.));
}

// Whether `v` points away from both faces of a body edge.
fn over_edge(v: vec3f, r: Ridge, time: f32) -> bool {
    let a = flesh(r.a, time);
    let e = unit(flesh(r.b, time) - a);
    let slack = 0.05 * length(v);
    let l = flesh(r.left, time) - a;
    if dot(v, unit(l - e * dot(l, e))) > slack { return false; }
    if r.right == NONE { return true; }
    let o = flesh(r.right, time) - a;
    return dot(v, unit(o - e * dot(o, e))) <= slack;
}
fn over_corner(v: vec3f, corner: u32, time: f32) -> bool {
    let p = flesh(corner, time);
    let slack = 0.05 * length(v);
    for (var k = fans[corner]; k < fans[corner + 1u]; k++) {
        let f = face(fans[k], time);
        let d = vec3f(dot(v, unit(f.a - p)), dot(v, unit(f.b - p)), dot(v, unit(f.c - p)));
        if any(d > vec3f(slack)) { return false; }
    }
    return true;
}

fn take_along(ids: vec3u, count: u32, q0: vec3f, q1: vec3f, before: Face, after: Face) {
    for (var k = 0u; k < count; k++) {
        // `settle` always overwrites `carry` from the nearest link when `head != NONE`.
        if x[ids[k]].w == 0. || watch[ids[k]].head != NONE { continue; }
        let p = origin[ids[k]].xyz;
        let way = q1 + turned(p - q0, before, after) - p;
        for (var a = 0u; a < 3u; a++) { gather(ids[k], 7u + a, way[a]); }
        gather(ids[k], 10u, 1.);
    }
}

fn share_out(i: u32, way: vec3f, mended: vec3f, weight: f32) {
    for (var a = 0u; a < 3u; a++) {
        gather(i, a, way[a] * weight);
        gather(i, a + 3u, mended[a] * weight);
    }
    gather(i, 6u, weight);
    gather(i, 11u, length(way) * weight);
}

// Pushes a point of the cloth, `w` of its three corners, off a point of a body.
fn push(ids: vec3u, w: vec3f, n: vec3f, depth: f32, now: f32, slip: vec3f, shell: Shell) {
    let look = cover[ids.x] * w.x + cover[ids.y] * w.y + cover[ids.z] * w.z;
    let full = shell.gap + look.x;
    let missing = wanted(depth, full) - now;
    if missing <= 0. { return; }
    let mended = clamp(wanted(depth, full) - depth, 0., missing);
    let pressed = missing - mended;
    let drag = stick(slip - n * dot(slip, n), pressed, look.y * shell.friction, look.z * shell.friction);
    let way = n * missing - drag;
    let m = vec3f(x[ids.x].w, x[ids.y].w, x[ids.z].w);
    let share = dot(m, w * w);
    if share == 0. { return; }
    for (var k = 0u; k < 3u; k++) {
        if w[k] == 0. || m[k] == 0. { continue; }
        // Averaged over the pushes on a vertex. The deepest counts most, or many
        // light ones would let it through.
        let weight = w[k] * clamp(missing / full, 0.02, 4.);
        let part = m[k] * w[k] / share;
        share_out(ids[k], way * part, n * (mended * part), weight);
    }
}

@compute @workgroup_size(64)
fn press(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    meet(touch_index(group, groups, local), false);
}

// After the last push: records each touch's separating plane and counts only
// corners whose `within_reach` ball can actually cross it.
@compute @workgroup_size(64)
fn brace(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = touch_index(group, groups, local);
    if i >= min(atomicLoad(&used[1]), setup.touches) { return; }
    touches[i].next = vec3u(NONE);
    meet(i, true);
}

// Allocates a contiguous slice of `planes` per vertex (order-independent bump
// allocation; `worst_plane` uses a strict total order on raw bits), copies
// reachable link planes directly, and lists heavy vertices for 256-thread reduction.
@compute @workgroup_size(256)
fn alloc_planes(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let n = u.counts.x;
    if i >= n { return; }
    let t = u.counts.y;
    let touch_deg = atomicExchange(&heads[i], 0u);
    let live = x[i].w > 0. && carry[i].w != 3.;
    var link_deg = 0u;
    if live {
        for (var l = watch[i].head; l != NONE; l = links[l].next) {
            let c = links[l].plane;
            if any(c.xyz != vec3f(0.)) && plane_reachable(i, c.xyz, c.w) {
                link_deg += 1u;
            }
        }
    }
    let total = select(0u, touch_deg + link_deg, live);
    let r_at = 4u * n + t + 2u * i;
    if total == 0u {
        atomicStore(&heads[r_at], 0u);
        atomicStore(&heads[r_at + 1u], 0u);
        return;
    }
    let base = atomicAdd(&used[3], total);
    atomicStore(&heads[r_at], base);
    atomicStore(&heads[r_at + 1u], total);
    var cursor = base;
    if link_deg > 0u {
        for (var l = watch[i].head; l != NONE; l = links[l].next) {
            let c = links[l].plane;
            if any(c.xyz != vec3f(0.)) && plane_reachable(i, c.xyz, c.w) {
                planes[cursor] = c;
                cursor += 1u;
            }
        }
    }
    atomicStore(&heads[i], cursor);
    if total > HEAVY_THRESHOLD {
        let slot = atomicAdd(&used[4], 1u);
        atomicStore(&heads[3u * n + t + slot], i);
    }
}

@compute @workgroup_size(64)
fn scatter_planes(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = touch_index(group, groups, local);
    if i >= min(atomicLoad(&used[1]), setup.touches) { return; }
    let vs = touches[i].next;
    if all(vs == vec3u(NONE)) { return; }
    let c = touches[i].plane;
    for (var k = 0u; k < 3u; k++) {
        let v = vs[k];
        if v != NONE {
            let at = atomicAdd(&heads[v], 1u);
            planes[at] = c;
        }
    }
}

fn finish_stop(i: u32, p: vec3f, still: vec3f, clamped: bool) {
    // Stopped for good, or held between two surfaces: it has the speed of the body
    // and none of its own, or it would never come to rest.
    if clamped || carry[i].w == 2. {
        repair[i] = vec4f(p - still, 0.);
    } else if carry[i].w > 0. {
        // No more was mended than the vertex moved, or it would be left with a
        // speed into the body.
        let r = repair[i].xyz;
        let rr = dot(r, r);
        if rr > 0. { repair[i] = vec4f(r * clamp(dot(p - still, r) / rr, 0., 1.), 0.); }
    }
    // Other cloth cannot push it into the body, as if it were held.
    let pressed = setup.layers == 1u && (carry[i].w > 0. || clamped);
    x[i] = vec4f(p, cover[i].w * select(1., 1e-3, pressed));
}

// Last word on every vertex with <= HEAVY_THRESHOLD reachable planes.
@compute @workgroup_size(64)
fn stop(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    // Reset degree counter for the next substep's `brace`.
    atomicStore(&heads[i], 0u);
    let r_at = 4u * u.counts.x + u.counts.y + 2u * i;
    let base = atomicLoad(&heads[r_at]);
    let count = atomicLoad(&heads[r_at + 1u]);
    if count > HEAVY_THRESHOLD { return; }
    if setup.layers == 0u {
        atomicStore(&heads[r_at], 0u);
        atomicStore(&heads[r_at + 1u], 0u);
    }
    if x[i].w == 0. { return; }
    let still = origin[i].xyz + carry[i].xyz;
    if carry[i].w == 3. {
        atomicStore(&heads[r_at], 0u);
        atomicStore(&heads[r_at + 1u], 0u);
        repair[i] = vec4f(x[i].xyz - still, 0.);
        x[i].w = cover[i].w * select(1., 1e-3, setup.layers == 1u);
        return;
    }
    let tiny = 2e-7 * max(1., length(still));
    var p = x[i].xyz;
    var clamped = false;
    let init_s = within_reach(i, still, p);
    if init_s < 1. {
        p = mix(still, p, init_s);
        clamped = true;
    }
    var share = 1.;
    if count > 0u {
        for (var n = 0u; n < 8u; n++) {
            let c = worst_plane_slice(p, base, count);
            let d = dot(p, c.xyz) - c.w;
            if d >= -tiny { break; }
            p -= c.xyz * d;
            let s = within_reach(i, still, p);
            if s < 1. {
                p = mix(still, p, s);
                clamped = true;
            }
            carry[i].w = max(carry[i].w, 1.);
        }
        // Moving along with the body passes none of them.
        for (var n = 0u; n < 8u; n++) {
            let c = worst_plane_slice(mix(still, p, share), base, count);
            let to_ = dot(p, c.xyz) - c.w;
            let at = dot(still, c.xyz) - c.w;
            if mix(at, to_, share) >= -tiny { break; }
            share = min(share, clamp(at / (at - to_), 0., 1.));
        }
    }
    if share < 1. {
        p = mix(still, p, share);
        clamped = true;
    }
    finish_stop(i, p, still, clamped);
}

var<workgroup> wg_stop_meta: vec4u; // i, base, count, active
var<workgroup> wg_stop_still: vec4f; // xyz = still, w = tiny
var<workgroup> wg_stop_share: f32;
var<workgroup> wg_stop_clamped: u32;

// Parallel 256-thread counterpart of `stop` for vertices with > HEAVY_THRESHOLD planes.
@compute @workgroup_size(256)
fn stop_heavy(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) lid: u32) {
    let slot = group.y * groups.x + group.x;
    if lid == 0u {
        var info = vec4u(0u);
        if slot < atomicLoad(&used[4]) {
            let i = atomicLoad(&heads[3u * u.counts.x + u.counts.y + slot]);
            let r_at = 4u * u.counts.x + u.counts.y + 2u * i;
            let base = atomicLoad(&heads[r_at]);
            let count = atomicLoad(&heads[r_at + 1u]);
            if setup.layers == 0u {
                atomicStore(&heads[r_at], 0u);
                atomicStore(&heads[r_at + 1u], 0u);
            }
            if x[i].w > 0. && carry[i].w != 3. {
                let still = origin[i].xyz + carry[i].xyz;
                var p = x[i].xyz;
                var clamped = 0u;
                let init_s = within_reach(i, still, p);
                if init_s < 1. {
                    p = mix(still, p, init_s);
                    clamped = 1u;
                }
                wg_stop_still = vec4f(still, 2e-7 * max(1., length(still)));
                wg_pos = vec4f(p, 0.);
                wg_stop_share = 1.;
                wg_stop_clamped = clamped;
                info = vec4u(i, base, count, 1u);
            }
        }
        wg_stop_meta = info;
        wg_done = 0u;
    }
    let info = workgroupUniformLoad(&wg_stop_meta);
    if info.w == 0u { return; }
    let i = info.x;
    let base = info.y;
    let count = info.z;
    let st = workgroupUniformLoad(&wg_stop_still);
    for (var n = 0u; n < 8u; n++) {
        let cur = workgroupUniformLoad(&wg_pos).xyz;
        let c = worst_plane_wg(cur, base, count, lid);
        if lid == 0u {
            let d = dot(cur, c.xyz) - c.w;
            if d >= -st.w {
                wg_done = 1u;
            } else {
                var p = cur - c.xyz * d;
                let s = within_reach(i, st.xyz, p);
                if s < 1. {
                    p = mix(st.xyz, p, s);
                    wg_stop_clamped = 1u;
                }
                wg_pos = vec4f(p, 0.);
                carry[i].w = max(carry[i].w, 1.);
            }
        }
        if workgroupUniformLoad(&wg_done) != 0u { break; }
    }
    if lid == 0u { wg_done = 0u; }
    let p_end = workgroupUniformLoad(&wg_pos).xyz;
    for (var n = 0u; n < 8u; n++) {
        let share = workgroupUniformLoad(&wg_stop_share);
        let c = worst_plane_wg(mix(st.xyz, p_end, share), base, count, lid);
        if lid == 0u {
            let to_ = dot(p_end, c.xyz) - c.w;
            let at = dot(st.xyz, c.xyz) - c.w;
            if mix(at, to_, share) >= -st.w {
                wg_done = 1u;
            } else {
                wg_stop_share = min(share, clamp(at / (at - to_), 0., 1.));
            }
        }
        if workgroupUniformLoad(&wg_done) != 0u { break; }
    }
    if lid == 0u {
        var p = p_end;
        var clamped = wg_stop_clamped != 0u;
        if wg_stop_share < 1. {
            p = mix(st.xyz, p, wg_stop_share);
            clamped = true;
        }
        finish_stop(i, p, st.xyz, clamped);
    }
}

fn meet(i: u32, last: bool) {
    if i >= min(atomicLoad(&used[1]), setup.touches) { return; }
    let touch = touches[i];
    if atomicLoad(&heads[u.counts.x + touch.side / 4u]) != touch.since { return; }
    let r = ridges[touch.ridge];
    let ids = cloth[touch.side / 4u].ids.xyz;
    let k = touch.side % 4u;
    let shell = shells[r.shell];
    if k == 3u { corner(ids, r, shell, i, last); } else { edge(vec3u(ids[k], ids[(k + 1u) % 3u], ids[(k + 2u) % 3u]), r, shell, i, last); }
}

// The plane across the gap between two features at the start parts them, and
// parts them at the end as well if no corner of the cloth has passed it. It moves
// along with `q` of the body. Only corners whose `within_reach` ball can reach
// the plane are recorded (exact, cap-free culling).
fn part(touch: u32, ids: vec3u, count: u32, gap: vec3f, q: vec3f, before: Face, after: Face, full: f32) {
    let l = length(gap);
    if l == 0. { return; }
    let n = unit(turned(gap / l, before, after));
    if all(n == vec3f(0.)) { return; }
    let off = dot(q, n) + min(l, 0.25 * full);
    touches[touch].plane = vec4f(n, off);
    for (var k = 0u; k < count; k++) {
        let v = ids[k];
        if x[v].w == 0. || carry[v].w == 3. { continue; }
        if !plane_reachable(v, n, off) { continue; }
        touches[touch].next[k] = v;
        atomicAdd(&heads[v], 1u);
    }
}

// Corners outside but not the part of the cloth between them: that part, from
// `p` at the start to `p1`, is brought out like a vertex. It lies no deeper than
// its distance to a corner. False where it is outside.
fn raised(ids: vec3u, w: vec3f, p: vec3f, p1: vec3f, r: Ridge, shell: Shell, last: bool) -> bool {
    let h = slide(p, u.time.x, fans[fans[r.a]]);
    let c = contact(p, u.time.x, h.tri, h.w, 1.);
    if c.d >= 0. { return false; }
    for (var k = 0u; k < 3u; k++) {
        if w[k] > 0. && distance(p, origin[ids[k]].xyz) < -c.d { return false; }
    }
    if !last {
        let q = weigh(face(h.tri, u.time.y), h.w);
        push(ids, w, c.n, c.d, dot(p1 - q, c.n), p1 - p - (q - c.q), shell);
    }
    return true;
}

fn edge(ids: vec3u, r: Ridge, shell: Shell, touch: u32, last: bool) {
    let t0 = u.time.x;
    let t1 = u.time.y;
    let a0 = origin[ids.x].xyz;
    let b0 = origin[ids.y].xyz;
    let a1 = x[ids.x].xyz;
    let b1 = x[ids.y].xyz;
    let c0 = flesh(r.a, t0);
    let d0 = flesh(r.b, t0);
    let c1 = flesh(r.a, t1);
    let d1 = flesh(r.b, t1);
    let s0 = closest_on_segments(a0, b0, c0, d0);
    var s = closest_on_segments(a1, b1, c1, d1);
    let inside0 = all(s0 > vec2f(0.)) && all(s0 < vec2f(1.));
    let v0 = mix(a0, b0, s0.x) - mix(c0, d0, s0.y);
    let clean = inside0 && over_edge(v0, r, t0);
    if !clean && shell.solid == 1u && s0.x > 0. && s0.x < 1. {
        let p = mix(a0, b0, s0.x);
        if raised(ids, vec3f(1. - s0.x, s0.x, 0.), p, mix(a1, b1, s0.x), r, shell, last) { return; }
    }
    let before = Face(c0, d0, flesh(r.left, t0));
    let after = Face(c1, d1, flesh(r.left, t1));
    let q0 = mix(c0, d0, s0.y);
    let q1 = mix(c1, d1, s0.y);
    if last {
        part(touch, ids, 2u, v0, q1, before, after, shell.gap + max(cover[ids.x].x, cover[ids.y].x));
        return;
    }
    take_along(ids, 2u, q0, q1, before, after);
    // Where the ends are closest, links and corners do the work.
    if !(all(s > vec2f(0.)) && all(s < vec2f(1.))) {
        if !inside0 { return; }
        s = s0;
    }
    let v1 = mix(a1, b1, s.x) - mix(c1, d1, s.y);
    var up = v0;
    if !clean {
        if !over_edge(v1, r, t1) { return; }
        up = v1;
    }
    var n = cross(b1 - a1, d1 - c1);
    let l = length(n);
    if l > 1e-3 * length(b1 - a1) * length(d1 - c1) { n /= l; } else { n = unit(up); }
    if dot(n, up) < 0. { n = -n; }
    let slip = mix(a1, b1, s.x) - mix(a0, b0, s.x) - (mix(c1, d1, s.y) - mix(c0, d0, s.y));
    push(ids, vec3f(1. - s.x, s.x, 0.), n, length(v0), dot(v1, n), slip, shell);
}

fn corner(ids: vec3u, r: Ridge, shell: Shell, touch: u32, last: bool) {
    let t0 = u.time.x;
    let t1 = u.time.y;
    let p0 = flesh(r.a, t0);
    let p1 = flesh(r.a, t1);
    let f0 = Face(origin[ids.x].xyz, origin[ids.y].xyz, origin[ids.z].xyz);
    let f1 = Face(x[ids.x].xyz, x[ids.y].xyz, x[ids.z].xyz);
    let through = shell.solid == 1u && spiked(r.a, p0, f0, t0);
    let before = face(fans[fans[r.a]], t0);
    let after = face(fans[fans[r.a]], t1);
    let w0 = closest_on_triangle(p0, f0.a, f0.b, f0.c);
    let w = closest_on_triangle(p1, f1.a, f1.b, f1.c);
    let v0 = weigh(f0, w0) - p0;
    let v1 = weigh(f1, w) - p1;
    let clean = zeros(w0) < 2u && over_corner(v0, r.a, t0);
    if !clean && !through && shell.solid == 1u && zeros(w0) < 2u {
        if raised(ids, w0, p0 + v0, weigh(f1, w0), r, shell, last) { return; }
    }
    if last {
        let full = shell.gap + max(cover[ids.x].x, max(cover[ids.y].x, cover[ids.z].x));
        if !through { part(touch, ids, 3u, v0, p1, before, after, full); }
        return;
    }
    take_along(ids, 3u, p0, p1, before, after);
    if zeros(w) == 2u { return; }
    var n = normal(f1);
    var depth = length(v0);
    if through {
        depth = dot(v0, normal(f0));
        if depth > 0. { n = -n; } else { depth = -depth; }
        depth = -depth;
    } else {
        var up = v0;
        if !clean {
            if !over_corner(v1, r.a, t1) { return; }
            up = v1;
        }
        if dot(n, up) < 0. { n = -n; }
        if zeros(w) == 1u && dot(v1, up) > 0. && length(v1) > 1e-7 { n = unit(v1); }
    }
    push(ids, w, n, depth, dot(v1, n), weigh(f1, w) - weigh(f0, w) - (p1 - p0), shell);
}

// Whether the corner has come through the cloth: one of its edges goes through
// the triangle, and the corner is the end that is closer to it.
fn spiked(corner: u32, p: vec3f, f: Face, time: f32) -> bool {
    let n = normal(f);
    for (var k = fans[corner]; k < fans[corner + 1u]; k++) {
        let ids = tris[fans[k]].ids;
        for (var c = 0u; c < 3u; c++) {
            if ids[c] == corner { continue; }
            let q = flesh(ids[c], time);
            if pierces(p, q, f.a, f.b, f.c) && abs(dot(p - f.a, n)) < abs(dot(q - f.a, n)) { return true; }
        }
    }
    return false;
}

fn full_gap(link: Link, half_cloth: f32) -> f32 { return shells[tris[link.tri].ids.w].gap + half_cloth; }

struct Relieved { p: vec3f, missing: f32 }
// Moves `p` the least way that restores the distance to every linked surface,
// or to the middle where they leave no room.
fn relieve(from_: vec3f, head: u32, half_cloth: f32, mend: bool) -> Relieved {
    var p = from_;
    // What single precision can tell apart here.
    let exact = 2e-7 * max(1., length(from_));
    var worst = 0.;
    for (var round_ = 0u; round_ < 4u; round_++) {
        var m = mat3x3f(1e-4, 0., 0., 0., 1e-4, 0., 0., 0., 1e-4);
        var b = vec3f(0.);
        worst = 0.;
        for (var l = head; l != NONE; l = links[l].next) {
            let f = follow(links[l], p, u.time.y);
            links[l] = f.link;
            let full = full_gap(f.link, half_cloth);
            let goal = select(min(f.link.depth, full), wanted(f.link.depth, full), mend);
            let missing = goal - f.contact.d;
            if missing > 0. {
                let n = f.contact.n;
                m += mat3x3f(n * n.x, n * n.y, n * n.z);
                b += n * missing;
                worst = max(worst, missing);
            }
        }
        if worst < exact { break; }
        let r = mat3x3f(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
        let det = dot(m[0], r[0]);
        if !(det > 1e-30) { break; }
        var dp = r * b / det;
        // Three orthogonal planes need at most sqrt(3) * worst; prevent a nearly
        // opposite wedge from ejecting a vertex sideways by 1/sqrt(1e-4) = 100x.
        let dpl = length(dp);
        if dpl > 2. * worst { dp *= (2. * worst) / dpl; }
        p += dp;
    }
    return Relieved(p, worst);
}

struct Held { way: vec3f, p: vec3f, yes: bool }
// Two surfaces that leave less room than the cloth needs hold it as long as
// friction keeps it from squirting out of the wedge between them. It goes where
// they go on average and lies in the middle.
fn squeezed(p: vec3f, free: vec3f, head: u32, half_cloth: f32, still: f32, again: bool) -> Held {
    var out = Held(vec3f(0.), p, false);
    var least = 0.;
    for (var a = head; a != NONE; a = links[a].next) {
        let one = links[a];
        let s1 = tris[one.tri].ids.w;
        let full1 = shells[s1].gap + half_cloth;
        if one.depth > full1 + 2. * setup.travel + 1e-4 { continue; }
        for (var b = one.next; b != NONE; b = links[b].next) {
            let two = links[b];
            let s2 = tris[two.tri].ids.w;
            if two.depth > shells[s2].gap + half_cloth + 2. * setup.travel + 1e-4 { continue; }
            let both_solid = shells[s1].solid == 1u && shells[s2].solid == 1u;
            // On open sheets, require entry from outside both; on closed solids,
            // `seek` only creates two opposing links from outside both surfaces
            // (or from two distinct overlapping shells).
            if !again && !both_solid && min(one.depth, two.depth) < 0. { continue; }
            let way = 0.5 * (one.moved + two.moved);
            let c = contact(p + way, u.time.y, one.tri, one.w, one.side);
            let e = contact(p + way, u.time.y, two.tri, two.w, two.side);
            let short_c = full_gap(one, half_cloth) - c.d;
            let short_e = full_gap(two, half_cloth) - e.d;
            let facing = -dot(c.n, e.n);
            let grip = still * 0.5 * (shells[s1].friction + shells[s2].friction);
            let gripped = 1. - facing <= grip * grip * (1. + facing);
            // Where two closed colliders genuinely overlap, hold cloth on the
            // middle surface even outside the friction-wedge cone so opposing
            // half-spaces cannot ping-pong or eject it; let it slide tangentially.
            // `short_c + short_e > 0` (checked below via `-short_c - short_e < least`)
            // means the two closed surfaces leave less room than the cloth needs.
            let overlapping = both_solid && facing > 0.1;
            if -short_c - short_e >= least || facing <= 0. || (!gripped && !overlapping) { continue; }
            least = -short_c - short_e;
            let axis = unit(c.n - e.n);
            var mid = p + way + axis * ((short_c - short_e) / dot(c.n - e.n, axis));
            if !gripped {
                let rel = free - (p + way);
                mid += rel - axis * dot(rel, axis);
            }
            out = Held(way, mid, true);
        }
    }
    return out;
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x || x[i].w == 0. { return; }
    var p = x[i].xyz;
    var s: array<f32, 12>;
    if touched(i, 6u) || touched(i, 10u) {
        for (var k = 0u; k < 12u; k++) { s[k] = gathered(i, k); }
    }
    let again = carry[i].w == 3.;
    carry[i] = vec4f(watch[i].drift, 0.);
    if s[10] > 0. { carry[i] = vec4f(vec3f(s[7], s[8], s[9]) / s[10], 0.); }
    let pushed = s[6] > 0.;
    // 2 where bodies push it opposite ways.
    if pushed { carry[i].w = select(1., 2., length(vec3f(s[0], s[1], s[2])) < 0.5 * s[11]); }
    if pushed {
        p += vec3f(s[0], s[1], s[2]) / s[6];
        repair[i] += vec4f(vec3f(s[3], s[4], s[5]) / s[6], 0.);
    }
    let head = watch[i].head;
    if head == NONE {
        if pushed { x[i] = vec4f(p, x[i].w); }
        return;
    }
    let from_ = origin[i].xyz;
    let half_cloth = cover[i].x;
    let free = p;
    var shallow = false;
    var nearest = 1e9;
    for (var l = head; l != NONE; l = links[l].next) {
        var link = links[l];
        var c = contact(from_, u.time.x, link.tri, link.w, link.side);
        if c.d < 0. {
            // Other cloth may have moved it since, away from this point.
            let f = follow(link, from_, u.time.x);
            link = f.link;
            links[l] = link;
            c = f.contact;
        }
        if c.d < 0. && shells[tris[link.tri].ids.w].solid == 0u && any(link.plane != vec4f(0.)) {
            // Nothing passed the sheet, so the closest point went around an edge.
            link.side = -link.side;
            links[l].side = link.side;
            c = Contact(-c.n, -c.d, c.q);
        }
        let before = face(link.tri, u.time.x);
        let after = face(link.tri, u.time.y);
        let q = weigh(after, link.w);
        links[l].moved = q - c.q;
        links[l].depth = c.d;
        if c.d < nearest {
            nearest = c.d;
            carry[i] = vec4f(q + turned(from_ - c.q, before, after) - from_, carry[i].w);
        }
        let full = full_gap(link, half_cloth);
        shallow |= c.d < 0.999 * full;
        // The plane between cloth and surface at the start moves along with the
        // surface. Nothing may pass it, however thin the body or fast the limb.
        let n = turned(c.n, before, after);
        links[l].plane = vec4f(n, dot(q, n) + min(c.d, 0.25 * full));
        let beyond = dot(p - q, n);
        if c.d >= 0. && beyond < 0. { p += n * (min(c.d, full) - beyond); }
    }
    let held = squeezed(from_, free, head, half_cloth, cover[i].y, again);
    if held.yes {
        for (var l = head; l != NONE; l = links[l].next) {
            links[l] = follow(links[l], held.p, u.time.y).link;
            links[l].plane = vec4f(0.);
        }
        carry[i] = vec4f(held.way, 3.);
        x[i] = vec4f(held.p, x[i].w);
        return;
    }
    p = relieve(p, head, half_cloth, false).p;
    let way = p - free;
    if any(way != vec3f(0.)) {
        carry[i].w = max(carry[i].w, 1.);
        for (var l = head; l != NONE; l = links[l].next) {
            let link = links[l];
            let cl = contact(p, u.time.y, link.tri, link.w, link.side);
            if cl.d > full_gap(link, half_cloth) + 1e-4 { continue; }
            let n = cl.n;
            let along = dot(way, n);
            if along <= 0. { continue; }
            var share = 0.;
            for (var o = head; o != NONE; o = links[o].next) {
                let other = links[o];
                let co = contact(p, u.time.y, other.tri, other.w, other.side);
                if co.d <= full_gap(other, half_cloth) + 1e-4 && dot(way, co.n) > 0. {
                    share += max(dot(n, co.n), 0.);
                }
            }
            if !(share > 0.) { continue; }
            let slip = p - from_ - link.moved;
            let grip = cover[i].yz * shells[tris[link.tri].ids.w].friction;
            // Include the exact tensile equilibrium normal load (computed from
            // `origin` in `coarse.wgsl::pull`) so Coulomb friction does not lose
            // hoop/capstan normal force to `1 / (1 + K dt^2 / m)` operator
            // splitting or finite smoother passes at coarser substep counts.
            let dt = u.gravity.w;
            let free_n = dot(link.moved - (v[i].xyz + u.gravity.xyz * dt) * dt, n);
            let elastic_press = max(dot(-carry[u.counts.x + i].xyz, n) * dt * dt + free_n, 0.);
            let press = max(along, elastic_press) / share;
            p -= stick(slip - n * dot(slip, n), press, grip.x, grip.y);
        }
    } else if !shallow {
        if pushed { x[i] = vec4f(p, x[i].w); }
        return;
    }
    let mended = relieve(p, head, half_cloth, true);
    repair[i] += vec4f(mended.p - p, 0.);
    p = mended.p;
    if mended.missing > 1e-2 * half_cloth {
        // Held between two surfaces: goes where they go.
        var moved = vec3f(0.);
        var n = vec3f(0.);
        var count = 0.;
        for (var l = head; l != NONE; l = links[l].next) {
            let c = contact(p, u.time.y, links[l].tri, links[l].w, links[l].side);
            if c.d < full_gap(links[l], half_cloth) {
                moved += links[l].moved;
                n = c.n;
                count += 1.;
            }
        }
        if count > 0. {
            let slip = p - from_ - moved / count;
            p -= slip - n * dot(slip, n);
            carry[i].w = 2.;
        }
    }
    x[i] = vec4f(p, x[i].w);
}
