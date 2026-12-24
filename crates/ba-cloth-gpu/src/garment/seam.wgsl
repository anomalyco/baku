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
@group(1) @binding(0) var<uniform> now: vec4f; // frame at the start of this frame
@group(1) @binding(1) var<storage, read> rows: array<Row>;
@group(1) @binding(2) var<storage, read> pairs: array<Pair>;
@group(1) @binding(3) var<storage, read> followers: array<Follower>;
@group(1) @binding(4) var<storage, read_write> moves: array<vec4f>;

// Share of the gap that is left, without a jolt at either end.
fn open(s: f32) -> f32 {
    let t = 1. - clamp(s, 0., 1.);
    return t * t * t * (t * (t * 6. - 15.) + 10.);
}

fn draw(p: Pair) {
    let s = (now.x + u.time.xy - p.start) / p.frames;
    if s.y <= 0. { return; }
    let w = p.ease[0] + p.ease[1];
    if w == 0. { return; }
    let a = p.ids[0];
    let b = p.ids[1];
    var pull = (x[b].xyz + moves[b].xyz) - (x[a].xyz + moves[a].xyz);
    let left = open(s.y);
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
        // The thread stretches the cloth only as the time runs out.
        let dt = u.gravity.w;
        let rest = 1. - s.y;
        let most = dt * dt * w * p.force / (rest * rest);
        pull *= min(1., most / max(length(pull), 1e-30));
    }
    moves[a] += vec4f((p.ease[0] / w) * pull, 0.);
    moves[b] -= vec4f((p.ease[1] / w) * pull, 0.);
}

@compute @workgroup_size(64)
fn close(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&rows) { return; }
    let row = rows[id.x];
    for (var k = row.start; k < row.start + row.count; k++) {
        moves[pairs[k].ids[0]] = vec4f(0.);
        moves[pairs[k].ids[1]] = vec4f(0.);
    }
    // Where several seams meet, each round spreads the pull one pair further.
    for (var round = 0u; round < row.count; round++) {
        for (var k = row.start; k < row.start + row.count; k++) { draw(pairs[k]); }
    }
}

@compute @workgroup_size(64)
fn carry(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&followers) { return; }
    let f = followers[id.x];
    x[f.id] = vec4f(x[f.id].xyz + f.share * moves[f.edge].xyz, x[f.id].w);
}
