// Edges of open seams on their way to each other.
struct Pair { ids: array<u32, 2>, start: f32, frames: f32, force: f32 }
struct Row { start: u32, count: u32 }
@group(1) @binding(0) var<uniform> now: vec4f; // frame at the start of this frame
@group(1) @binding(1) var<storage, read> rows: array<Row>;
@group(1) @binding(2) var<storage, read> pairs: array<Pair>;

// Share of the gap that is left, without a jolt at either end.
fn open(s: f32) -> f32 {
    let t = 1. - clamp(s, 0., 1.);
    return t * t * t * (t * (t * 6. - 15.) + 10.);
}

fn draw(p: Pair) {
    let s = (now.x + u.time.xy - p.start) / p.frames;
    if s.y <= 0. { return; }
    let a = x[p.ids[0]];
    let b = x[p.ids[1]];
    let w = a.w + b.w;
    if w == 0. { return; }
    var pull = b.xyz - a.xyz;
    let left = open(s.y);
    if left > 0. {
        // Each substep closes its share of the gap as it is, so an edge that was
        // held up catches up gently.
        let keep = left / open(s.x);
        let gap = origin[p.ids[1]].xyz - origin[p.ids[0]].xyz;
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
    x[p.ids[0]] = vec4f(a.xyz + (a.w / w) * pull, a.w);
    x[p.ids[1]] = vec4f(b.xyz - (b.w / w) * pull, b.w);
}

@compute @workgroup_size(64)
fn close(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&rows) { return; }
    let row = rows[id.x];
    // Where several seams meet, each round spreads the pull one pair further.
    for (var round = 0u; round < row.count; round++) {
        for (var k = row.start; k < row.start + row.count; k++) { draw(pairs[k]); }
    }
}
