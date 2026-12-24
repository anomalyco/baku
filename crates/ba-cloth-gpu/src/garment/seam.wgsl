// Edges of open seams on their way to each other. `close` finds how far each
// vertex of an edge has to go, `carry` takes the cloth behind it along.
struct Pair {
    ids: array<u32, 2>,
    ease: array<f32, 2>, // 1 / mass that moves with each
    start: f32,
    frames: f32,
    force: f32,
}
struct Row { start: u32, count: u32 }
struct Follower { id: u32, edge: u32, share: f32 }
struct SeamParams { frame: f32, rows: u32, followers: u32, pad: u32 }
@group(1) @binding(0) var<uniform> now: SeamParams; // frame at the start of this frame and element counts
@group(1) @binding(1) var<storage, read> rows: array<Row>;
@group(1) @binding(2) var<storage, read> pairs: array<Pair>;
@group(1) @binding(3) var<storage, read> followers: array<Follower>;
@group(1) @binding(4) var<storage, read_write> moves: array<array<vec4f, 2>>; // with the cloth behind, and alone

// Share of the gap that is left, without a jolt at either end.
fn open(s: f32) -> f32 {
    let t = 1. - clamp(s, 0., 1.);
    return t * t * t * (t * (t * 6. - 15.) + 10.);
}

fn at(i: u32) -> vec3f { return x[i].xyz + moves[i][0].xyz + moves[i][1].xyz; }

fn limited(pull: vec3f, most: f32) -> vec3f { return pull * min(1., most / max(length(pull), 1e-30)); }

fn draw(p: Pair) {
    let s = (now.frame + u.time.xy - p.start) / p.frames;
    if s.y <= 0. { return; }
    let a = p.ids[0];
    let b = p.ids[1];
    let w = p.ease[0] + p.ease[1];
    let alone = x[a].w + x[b].w;
    if w == 0. { return; }
    var pull = at(b) - at(a);
    let left = open(s.y);
    let dt = u.gravity.w;
    // The most that the thread moves the vertices themselves. It stretches the
    // cloth beyond its usual pull only as the time runs out.
    var most = 1e30;
    if left > 0. {
        // Each substep closes its share of the gap as it is, so an edge that was
        // held up catches up gently.
        let keep = left / open(s.x);
        let gap = origin[b].xyz - origin[a].xyz;
        let far = length(gap);
        if far == 0. { return; }
        let line = gap / far;
        let along = dot(pull, line);
        // Edges circling each other would speed up as they close in.
        let across = (pull - along * line) * (1. - keep * keep);
        pull = across + max(along - keep * far, 0.) * line;
        let rest = 1. - s.y;
        most = dt * dt * alone * p.force / (rest * rest);
    }
    let together = limited(pull, dt * dt * w * p.force);
    moves[a][0] += vec4f((p.ease[0] / w) * together, 0.);
    moves[b][0] -= vec4f((p.ease[1] / w) * together, 0.);
    let last = limited(pull - together, most);
    moves[a][1] += vec4f((x[a].w / alone) * last, 0.);
    moves[b][1] -= vec4f((x[b].w / alone) * last, 0.);
}

@compute @workgroup_size(64)
fn close(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= now.rows { return; }
    let row = rows[id.x];
    for (var k = row.start; k < row.start + row.count; k++) {
        moves[pairs[k].ids[0]] = array<vec4f, 2>();
        moves[pairs[k].ids[1]] = array<vec4f, 2>();
    }
    // Where several seams meet, each round spreads the pull one pair further.
    for (var round = 0u; round < row.count; round++) {
        for (var k = row.start; k < row.start + row.count; k++) { draw(pairs[k]); }
    }
}

@compute @workgroup_size(64)
fn carry(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= now.followers { return; }
    let f = followers[id.x];
    var step = f.share * moves[f.edge][0].xyz;
    if f.id == f.edge { step += moves[f.edge][1].xyz; }
    shift(f.id, x[f.id], step);
}
