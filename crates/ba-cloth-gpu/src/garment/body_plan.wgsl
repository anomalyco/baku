// Decides when to search again and how much there is to press.
@group(1) @binding(0) var<uniform> setup: Setup;
@group(1) @binding(1) var<storage, read> watch: array<Watch>;
@group(1) @binding(2) var<storage, read_write> used: array<atomic<u32>, 2>; // links, touches
@group(1) @binding(3) var<storage, read_write> groups: array<atomic<u32>, 12>; // renew, vertices, triangles, touches

@compute @workgroup_size(256)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let w = watch[i];
    let expected = w.at + w.drift * f32(u.counts.z + 1u - w.since);
    if distance(x[i].xyz, expected) <= w.reach { return; }
    atomicStore(&groups[0], 1u);
    atomicStore(&groups[3], (u.counts.x + 63u) / 64u);
    atomicStore(&groups[6], (u.counts.y + 63u) / 64u);
}

@compute @workgroup_size(1)
fn plan() {
    for (var k = 0u; k < 12u; k++) { atomicStore(&groups[k], select(1u, 0u, k % 3u == 0u)); }
    atomicStore(&groups[9], (min(atomicLoad(&used[1]), setup.touches) + 63u) / 64u);
}
