// Contacts between cloth may not push it into a body.
@group(1) @binding(0) var<storage, read> watch: array<Watch>;
@group(1) @binding(1) var<storage, read_write> heads: array<u32>;
@group(1) @binding(2) var<storage, read> planes: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> moved: array<vec4f>;
@group(1) @binding(4) var<storage, read_write> lifted: array<vec4f>;
@group(1) @binding(5) var<storage, read> cover: array<vec4f>;
@group(1) @binding(6) var<storage, read> carry: array<vec4f>;
@group(1) @binding(7) var<storage, read> cc_counts: array<u32>; // cloth contact counts; [10] = SETTLED
@group(1) @binding(8) var<storage, read> used: array<u32, 8>; // [4] = heavy_count

const CC_SETTLED: u32 = 10u;

fn clamp_reach(i: u32, still: vec3f, p: vec3f) -> vec3f {
    let share = within_reach(i, still, p);
    if share < 1. { return mix(still, p, share); }
    return p;
}

// Brings `p` in front of all reachable planes that it has passed, staying inside
// vertex `i`'s `within_reach` ball so exact reach-culled planes stay unreachable.
fn clear_of(i: u32, p: vec3f, base: u32, count: u32) -> vec3f {
    // Squeezed vertices (carry.w == 3) sit on the middle surface between
    // overlapping colliders; let cloth-cloth contact keep their layers parted.
    if carry[i].w == 3. { return vec3f(0.); }
    let still = origin[i].xyz + carry[i].xyz;
    if count == 0u {
        // No body plane can be reached inside `within_reach`; if the vertex is
        // also far from every body, do not break rigid impact zones in mid-air.
        if watch[i].head == NONE { return vec3f(0.); }
        return clamp_reach(i, still, p) - p;
    }
    var q = clamp_reach(i, still, p);
    let tiny = 2e-7 * max(1., length(p));
    for (var n = 0u; n < 8u; n++) {
        let c = worst_plane_slice(q, base, count);
        let d = dot(q, c.xyz) - c.w;
        if d >= -tiny { break; }
        q = clamp_reach(i, still, q - c.xyz * d);
    }
    return q - p;
}

fn apply_fence(i: u32, by: vec3f) {
    if all(by == vec3f(0.)) { return; }
    // Treat body-backed vertices as heavy so subsequent guard cuts move the
    // opposing free cloth layer instead of pushing this vertex back into the body.
    moved[i] = vec4f(moved[i].xyz + by, min(moved[i].w, cover[i].w * 1e-3));
    lifted[i].w = max(lifted[i].w, 1.52587890625e-05);
}

// Between the rounds of the guard, so that it can part the cloth again.
@compute @workgroup_size(64)
fn fence(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = (group.y * groups.x + group.x) * 64u + local;
    if i >= u.counts.x || moved[i].w == 0. { return; }
    let r_at = 4u * u.counts.x + u.counts.y + 2u * i;
    let base = heads[r_at];
    let count = heads[r_at + 1u];
    if count > HEAVY_THRESHOLD { return; }
    let from_ = origin[i].xyz + moved[i].xyz + lifted[i].xyz;
    apply_fence(i, clear_of(i, from_, base, count));
}

var<workgroup> wg_meta: vec4u; // i, base, count, active

// Parallel 256-thread counterpart of `fence` for vertices with > HEAVY_THRESHOLD planes.
@compute @workgroup_size(256)
fn fence_heavy(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) lid: u32) {
    let slot = group.y * groups.x + group.x;
    if lid == 0u {
        var info = vec4u(0u);
        if cc_counts[CC_SETTLED] != 0u && slot < used[4] {
            let i = heads[3u * u.counts.x + u.counts.y + slot];
            if i < u.counts.x && moved[i].w != 0. {
                let r_at = 4u * u.counts.x + u.counts.y + 2u * i;
                let base = heads[r_at];
                let count = heads[r_at + 1u];
                let from_ = origin[i].xyz + moved[i].xyz + lifted[i].xyz;
                let still = origin[i].xyz + carry[i].xyz;
                let q = clamp_reach(i, still, from_);
                wg_pos = vec4f(q, 2e-7 * max(1., length(from_)));
                info = vec4u(i, base, count, 1u);
            }
        }
        wg_meta = info;
        wg_done = 0u;
    }
    let info = workgroupUniformLoad(&wg_meta);
    if info.w == 0u { return; }
    let i = info.x;
    let base = info.y;
    let count = info.z;
    for (var n = 0u; n < 8u; n++) {
        let cur = workgroupUniformLoad(&wg_pos);
        let c = worst_plane_wg(cur.xyz, base, count, lid);
        if lid == 0u {
            let d = dot(cur.xyz, c.xyz) - c.w;
            if d >= -cur.w {
                wg_done = 1u;
            } else {
                let still = origin[i].xyz + carry[i].xyz;
                wg_pos = vec4f(clamp_reach(i, still, cur.xyz - c.xyz * d), cur.w);
            }
        }
        if workgroupUniformLoad(&wg_done) != 0u { break; }
    }
    if lid == 0u {
        let from_ = origin[i].xyz + moved[i].xyz + lifted[i].xyz;
        apply_fence(i, wg_pos.xyz - from_);
    }
}

// After the guard: restores true inverse mass and clears per-substep plane
// ranges. Body-plane projection already ran inside the guard and was jointly
// re-checked against cloth-cloth pairs, so `release` never pushes cloth
// through cloth unchecked.
@compute @workgroup_size(256)
fn release(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    if x[i].w > 0. {
        x[i].w = cover[i].w;
    }
    let r_at = 4u * u.counts.x + u.counts.y + 2u * i;
    heads[r_at] = 0u;
    heads[r_at + 1u] = 0u;
}