// Decides when to search again and how much there is to press.
@group(1) @binding(0) var<uniform> setup: Setup;
@group(1) @binding(1) var<storage, read_write> watch: array<Watch>;
@group(1) @binding(2) var<storage, read_write> used: array<atomic<u32>, 4>; // links, touches, vertices to search for
@group(1) @binding(3) var<storage, read_write> groups: array<atomic<u32>, 12>; // unused, vertices, triangles, touches
@group(1) @binding(4) var<storage, read_write> heads: array<u32>; // as in body.wgsl

@compute @workgroup_size(256)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let w = watch[i];
    let expected = w.at + w.drift * f32(u.counts.z + 1u - w.since);
    // Whoever has used up half of it comes along when it is the turn of all, or the
    // few that leave it one by one would cost a search in every substep.
    let limit = select(1., 0.5, u.counts.z % setup.turn == 0u);
    if distance(x[i].xyz, expected) <= limit * w.reach { return; }
    watch[i].reach = -w.reach;
    // They are few and far between, so they are put on a list.
    let slot = atomicAdd(&used[2], 1u);
    heads[u.counts.x + u.counts.y + slot] = i;
    atomicMax(&groups[3], slot / 64u + 1u);
    atomicStore(&groups[6], (u.counts.y + 63u) / 64u);
}

@compute @workgroup_size(1)
fn plan() {
    atomicStore(&used[2], 0u);
    for (var k = 0u; k < 12u; k++) { atomicStore(&groups[k], select(1u, 0u, k % 3u == 0u)); }
    atomicStore(&groups[9], (min(atomicLoad(&used[1]), setup.touches) + 63u) / 64u);
}
