// Threads of the cloth: warp and weft hardly stretch, never squash, and shear
// until they jam. All three strains of a triangle are solved together. A
// workgroup loads one patch and sweeps over it several times before it stores it.
//
// All patches run at once. A vertex at their borders has a copy in each, with
// an equal share of the mass, and goes where the copies go on average. That keeps
// the momentum and lets no patch have the last word. The next layout of patches has
// its borders elsewhere. A final colored pass relaxes the triangles touching the
// last layout's shared vertices with their full mass and no averaging.
struct Patch { vertices: u32, vertex_count: u32, rounds: u32, round_count: u32, triangles: u32 }
struct Triangle { corners: u32, material: u32, id: u32, pad: u32, gradients: vec4f, turns: vec3f }
struct Fabric { compliance: vec4f, limits: vec4f }
// prev_a/prev_b shortcut the 1- and 2-copy cases in the previous layout so
// passes 1..N-1 skip the copy_starts -> copies indirection.
struct Copy { id: u32, share: f32, prev_a: u32, prev_b: u32 }
const NO_COPY: u32 = 0xffffffffu;

@group(1) @binding(0) var<uniform> stage: vec4u; // x: 1 after pass 0, y: 1 to emit settle sums
@group(1) @binding(1) var<storage, read> patches: array<Patch>;
@group(1) @binding(2) var<storage, read> ids: array<Copy>;
@group(1) @binding(3) var<storage, read> rounds: array<u32>;
@group(1) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(1) @binding(5) var<storage, read> fabrics: array<Fabric>;
@group(1) @binding(6) var<storage, read> loads: array<vec4f>;
// Copies of every vertex in the layout that ran before, and their ways times share.
@group(1) @binding(7) var<storage, read> copy_starts: array<u32>;
@group(1) @binding(8) var<storage, read> copies: array<u32>;
@group(1) @binding(9) var<storage, read> ways_before: array<vec4f>;
@group(1) @binding(10) var<storage, read_write> ways_out: array<vec4f>;
@group(1) @binding(11) var<storage, read_write> totals: array<Pull>;
// Start-of-substep strain (xyz = value, w = shear slope), kept in its own 16 B
// stream so passes 1..N-1 do not pull the 32 B frame into cache.
@group(1) @binding(12) var<storage, read_write> cached_val: array<vec4f>;
// Two vec4f per triangle: (warp, yy) and (weft, xx), written in pass 0 for settle.
@group(1) @binding(13) var<storage, read_write> cached_frame: array<vec4f>;
// Two vec4f per patch-vertex copy: (all, 0) and (sum, 0), written when stage.y == 1.
@group(1) @binding(14) var<storage, read_write> settle_out: array<vec4f>;

struct Vertex { start: vec4f, way: vec3f } // w: inverse mass of the copy
// corners packs 3x 8-bit local vertex indices and min(material, 255) in bits 24..32.
struct Local { gradients: vec4f, before: vec3f, corners: u32, pad: u32 }
var<workgroup> vertices: array<Vertex, ROOM_VERTICES>;
var<workgroup> local: array<Local, ROOM>;
var<workgroup> pulls: array<array<f32, 6>, ROOM>;
var<workgroup> tri_id: array<u32, ROOM>;
var<workgroup> hot: atomic<u32>;

fn corners(packed: u32) -> vec3u {
    return (vec3u(packed) >> vec3u(0u, 8u, 16u)) & vec3u(255u);
}

fn merged(i: u32) -> vec3f {
    var sum = vec3f(0.);
    let end = copy_starts[i + 1u];
    for (var k = copy_starts[i]; k < end; k++) { sum += ways_before[copies[k]].xyz; }
    return sum;
}

// Coupled two-sided active-set correction for warp and weft strain in [-lim, lim],
// keeping the shear row satisfied via its Schur complement (k_shear = rate / s_zz).
// Directions whose effective inverse mass is negligible are treated as immovable
// rather than divided by a tiny floor.
fn clamp_coupled(
    after: vec2f,
    lim: vec2f,
    yy: f32,
    xx: f32,
    wf: f32,
    ws: f32,
    fs: f32,
    k_shear: f32,
) -> vec3f {
    var goal = clamp(after, -lim, lim);
    let over = after - goal;
    if over.x == 0. && over.y == 0. { return vec3f(0.); }
    let hyy = yy - (k_shear * ws) * ws;
    let hxx = xx - (k_shear * fs) * fs;
    let hwf = wf - (k_shear * ws) * fs;
    let top = max(hyy, hxx);
    if !(top > 1e-30) { return vec3f(0.); }
    let lo = max(1e-4 * top, 1e-30);
    let can_y = hyy > lo;
    let can_x = hxx > lo;
    if !can_y && !can_x { return vec3f(0.); }
    if !can_y {
        let dy = select(0., -over.y / hxx, over.y != 0.);
        return vec3f(0., dy, -k_shear * fs * dy);
    }
    if !can_x {
        let dx = select(0., -over.x / hyy, over.x != 0.);
        return vec3f(dx, 0., -k_shear * ws * dx);
    }
    let sy = hyy;
    let sx = hxx;
    var side = select(vec2f(-1.), vec2f(1.), over > vec2f(0.));
    var dp = vec2f(0.);
    if over.y == 0. {
        let dx = -over.x / sy;
        let ny = after.y + hwf * dx;
        if abs(ny) <= lim.y {
            dp = vec2f(dx, 0.);
            return vec3f(dp, -k_shear * (ws * dp.x + fs * dp.y));
        }
        goal.y = clamp(ny, -lim.y, lim.y);
        side.y = select(-1., 1., ny > 0.);
    } else if over.x == 0. {
        let dy = -over.y / sx;
        let nx = after.x + hwf * dy;
        if abs(nx) <= lim.x {
            dp = vec2f(0., dy);
            return vec3f(dp, -k_shear * (ws * dp.x + fs * dp.y));
        }
        goal.x = clamp(nx, -lim.x, lim.x);
        side.x = select(-1., 1., nx > 0.);
    }
    let iy = inverseSqrt(sy);
    let ix = inverseSqrt(sx);
    let c = (hwf * iy) * ix;
    let det = 1. - c * c;
    let rhs = goal - after;
    if det > 1e-2 {
        let inv_det = 1. / det;
        let ry = rhs.x * iy;
        let rx = rhs.y * ix;
        dp = vec2f((ry - c * rx) * iy, (rx - c * ry) * ix) * inv_det;
        // Drop a constraint if fixing the other already pulled it inside; if it
        // crossed to the opposite bound, re-solve against that bound.
        if dp.x * side.x > 0. {
            let dy = rhs.y / sx;
            let nx = after.x + hwf * dy;
            if abs(nx) <= lim.x {
                dp = vec2f(0., dy);
            } else {
                let ry2 = (clamp(nx, -lim.x, lim.x) - after.x) * iy;
                dp = vec2f((ry2 - c * rx) * iy, (rx - c * ry2) * ix) * inv_det;
            }
        } else if dp.y * side.y > 0. {
            let dx = rhs.x / sy;
            let ny = after.y + hwf * dx;
            if abs(ny) <= lim.y {
                dp = vec2f(dx, 0.);
            } else {
                let rx2 = (clamp(ny, -lim.y, lim.y) - after.y) * ix;
                dp = vec2f((ry - c * rx2) * iy, (rx2 - c * ry) * ix) * inv_det;
            }
        }
    } else {
        dp = 0.5 * vec2f(rhs.x / sy, rhs.y / sx);
    }
    return vec3f(dp, -k_shear * (ws * dp.x + fs * dp.y));
}

struct Relaxed { more_weft: vec3f, more_warp: vec3f, over: bool }

fn relax_tri(
    a: Vertex,
    b: Vertex,
    c: Vertex,
    g: vec4f,
    before: vec3f,
    fabric: Fabric,
    held: Pull,
) -> Relaxed {
    let mass = vec3f(a.start.w, b.start.w, c.start.w);
    // Ways are added up on their own, as positions are too coarse for them.
    let s = strain(vec3f(0.), b.start.xyz - a.start.xyz + (b.way - a.way), c.start.xyz - a.start.xyz + (c.way - a.way), g);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    let xx = dot(mass, gx * gx);
    let yy = dot(mass, gy * gy);
    let xy = dot(mass, gx * gy);
    // Response of the three strains to pushes along them.
    let bent = vec2f(dot(s.by_warp, s.by_warp), dot(s.by_weft, s.by_weft));
    let ss = xx * bent.y + yy * bent.x + 2. * xy * dot(s.by_weft, s.by_warp);
    let wf = xy * dot(s.warp, s.weft);
    let ws = xy * dot(s.warp, s.by_weft);
    let fs = xy * dot(s.weft, s.by_warp);
    let inv_dt = u.time.z;
    let give = fabric.compliance * (2. * abs(g.x * g.w - g.y * g.z) * inv_dt * inv_dt);
    let lag = fabric.limits.z * inv_dt;
    let rate = 1. + lag;
    let lim = fabric.limits.xy;

    let bent_sum = bent.x + bent.y;
    let total = vec3f(
        dot(held.warp, s.warp),
        dot(held.weft, s.weft),
        select(0., (dot(held.warp, s.by_warp) + dot(held.weft, s.by_weft)) / max(bent_sum, 1e-20), bent_sum > 1e-20),
    );
    // Only the elastic part of the accumulated pull has compliance; force past
    // the hard stretch limit carries zero compliance.
    let elastic_xy = clamp(
        vec2f(give.x * total.x + give.z * total.y, give.z * total.x + give.y * total.y),
        -lim,
        lim,
    );
    let left = lag * before - rate * s.value - vec3f(elastic_xy, give.w * total.z);
    let s_zz = rate * ss + give.w;
    let system = mat3x3f(
        rate * yy + give.x, rate * wf + give.z, rate * ws,
        rate * wf + give.z, rate * xx + give.y, rate * fs,
        rate * ws, rate * fs, s_zz,
    );
    let was_over = any(abs(s.value.xy) > lim * HOT_FACTOR);
    // Compliance scales with 1/dt^2; normalize the symmetric 3x3 system so its
    // determinant stays in range when substeps are short.
    let scale = max(system[0].x, max(system[1].y, system[2].z));
    let inv_scale = 1. / max(scale, 1e-30);
    var push = solve3(system * inv_scale, left * inv_scale);
    // Threads that would pass their limit stop there, coupled with shear.
    let after = s.value.xy + vec2f(yy * push.x + wf * push.y + ws * push.z, wf * push.x + xx * push.y + fs * push.z);
    if any(abs(after) > lim) {
        let k_shear = select(0., rate / max(s_zz, 1e-30), s_zz > 1e-30);
        push += clamp_coupled(after, lim, yy, xx, wf, ws, fs, k_shear);
    }
    // The pull turns with the threads. Under tension (next <= 0) that acts as a
    // restoring transverse spring of stiffness (|next| + |shear|*slope) / l,
    // solved implicitly so taut cloth stays calm. Under compression (next > 0)
    // the transverse term is anti-restoring (buckling) and would amplify tilt
    // exponentially across sweeps, so it is omitted (SPD geometric stiffness).
    let next = total + push;
    let along = pull_of(push, s);
    let aim = pull_of(next, s);
    let shear_k = abs(next.z) * s.slope;
    let lw = max(s.value.x + 1., 1e-3);
    let lu = max(s.value.y + 1., 1e-3);
    let inv_rw = select(0., 1. / (1. + (-next.x + shear_k) * yy / lw), next.x <= 0.);
    let inv_rf = select(0., 1. / (1. + (-next.y + shear_k) * xx / lu), next.y <= 0.);
    var more_warp = along.warp + (aim.warp - held.warp - along.warp) * inv_rw;
    var more_weft = along.weft + (aim.weft - held.weft - along.weft) * inv_rf;
    // Re-check limits after the rotation term, which can couple back into warp/weft.
    let du = xx * more_weft + xy * more_warp;
    let dw = xy * more_weft + yy * more_warp;
    let post = s.value.xy + vec2f(dot(s.warp, dw), dot(s.weft, du));
    if any(abs(post) > lim) {
        let k_shear = select(0., rate / max(s_zz, 1e-30), s_zz > 1e-30);
        let fix = pull_of(clamp_coupled(post, lim, yy, xx, wf, ws, fs, k_shear), s);
        more_weft += fix.weft;
        more_warp += fix.warp;
    }
    return Relaxed(more_weft, more_warp, was_over);
}

fn relax(index: u32, slot: u32, check_hot: bool) {
    let t = local[slot];
    if t.pad != 0u { return; }
    let g = t.gradients;
    let at = corners(t.corners);
    let a = vertices[at.x];
    let b = vertices[at.y];
    let c = vertices[at.z];
    let mass = vec3f(a.start.w, b.start.w, c.start.w);
    if all(mass == vec3f(0.)) { return; }
    var mat = t.corners >> 24u;
    if mat == 255u { mat = triangles[index].material; }
    let p = pulls[slot];
    let held = Pull(vec3f(p[0], p[1], p[2]), vec3f(p[3], p[4], p[5]));
    let r = relax_tri(a, b, c, g, t.before, fabrics[mat], held);
    if check_hot && r.over { atomicStore(&hot, 1u); }
    let f = held.weft + r.more_weft;
    let w = held.warp + r.more_warp;
    pulls[slot] = array<f32, 6>(f.x, f.y, f.z, w.x, w.y, w.z);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    vertices[at.x].way = a.way + mass.x * (gx.x * r.more_weft + gy.x * r.more_warp);
    vertices[at.y].way = b.way + mass.y * (gx.y * r.more_weft + gy.y * r.more_warp);
    vertices[at.z].way = c.way + mass.z * (gx.z * r.more_weft + gy.z * r.more_warp);
}

@compute @workgroup_size(WIDTH)
fn solve(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = patches[group.x];
    for (var k = lane; k < p.vertex_count; k += WIDTH) {
        let i = ids[p.vertices + k];
        let at = x[i.id];
        var way = vec3f(0.);
        if stage.x != 0u {
            if i.prev_a != NO_COPY {
                way = ways_before[i.prev_a].xyz;
                if i.prev_b != NO_COPY {
                    way += ways_before[i.prev_b].xyz;
                }
            } else {
                way = merged(i.id);
            }
        }
        vertices[k] = Vertex(vec4f(at.xyz, at.w / i.share), way);
    }
    let count = rounds[p.rounds + p.round_count - 1u] - p.triangles;
    for (var k = lane; k < count; k += WIDTH) {
        let t = triangles[p.triangles + k];
        var pull = totals[t.id];
        var before: vec3f;
        if t.pad != 0u {
            cached_val[t.id] = vec4f(0.);
            let fi = t.id * 2u;
            cached_frame[fi] = vec4f(0.);
            cached_frame[fi + 1u] = vec4f(0.);
            before = vec3f(0.);
            pull = Pull(vec3f(0.), vec3f(0.));
        } else if stage.x == 0u {
            let at = corners(t.corners);
            let i = vec3u(ids[p.vertices + at.x].id, ids[p.vertices + at.y].id, ids[p.vertices + at.z].id);
            let a = origin[i.x];
            let b = origin[i.y];
            let c = origin[i.z];
            let g = t.gradients;
            let s = strain(a.xyz, b.xyz, c.xyz, g);
            let gx = vec3f(-g.x - g.z, g.x, g.z);
            let gy = vec3f(-g.y - g.w, g.y, g.w);
            let mass = vec3f(a.w, b.w, c.w);
            cached_val[t.id] = vec4f(s.value, s.slope);
            let fi = t.id * 2u;
            cached_frame[fi] = vec4f(s.warp, dot(mass, gy * gy));
            cached_frame[fi + 1u] = vec4f(s.weft, dot(mass, gx * gx));
            before = s.value;
            pull = Pull(u.keep.x * pull.weft, u.keep.x * pull.warp);
            // The coarse levels already pull this much; the triangles add the rest.
            let load = (turned(loads[i.x].xyz, -t.turns.x, 1.)
                + turned(loads[i.y].xyz, -t.turns.y, 1.)
                + turned(loads[i.z].xyz, -t.turns.z, 1.)) * (1. / 3.);
            let det_g = abs(g.x * g.w - g.y * g.z);
            let area = select(0., 0.5 / max(det_g, 1e-30), det_g > 1e-30);
            let more = pull_of(area * load, s);
            pull = Pull(pull.weft + more.weft, pull.warp + more.warp);
        } else {
            before = cached_val[t.id].xyz;
        }
        local[k] = Local(t.gradients, before, t.corners, t.pad);
        pulls[k] = array<f32, 6>(pull.weft.x, pull.weft.y, pull.weft.z, pull.warp.x, pull.warp.y, pull.warp.z);
        tri_id[k] = t.id;
    }
    for (var sweep = 0u; sweep < MAX_SWEEPS; sweep++) {
        let check_hot = (sweep + 1u >= SWEEPS) && (sweep + 1u < MAX_SWEEPS);
        if check_hot && lane == 0u { atomicStore(&hot, 0u); }
        var start = p.triangles;
        for (var round = 0u; round < p.round_count; round++) {
            let end = rounds[p.rounds + round];
            workgroupBarrier();
            for (var t = start + lane; t < end; t += WIDTH) { relax(t, t - p.triangles, check_hot); }
            start = end;
        }
        if check_hot {
            workgroupBarrier();
            if atomicLoad(&hot) == 0u { break; }
        }
    }
    workgroupBarrier();
    for (var k = lane; k < p.vertex_count; k += WIDTH) {
        ways_out[p.vertices + k] = vec4f(ids[p.vertices + k].share * vertices[k].way, 0.);
        if stage.y != 0u {
            vertices[k] = Vertex(vec4f(0.), vec3f(0.));
        }
    }
    if stage.y == 0u {
        for (var k = lane; k < count; k += WIDTH) {
            let f = pulls[k];
            totals[tri_id[k]] = Pull(vec3f(f[0], f[1], f[2]), vec3f(f[3], f[4], f[5]));
        }
    } else {
        // Accumulate each triangle's settle contribution once per triangle in
        // shared memory (reusing vertices: start.xyz = all, way = sum) using
        // the patch's vertex-disjoint rounds, so settle_direct only sums copies.
        var start = p.triangles;
        for (var round = 0u; round < p.round_count; round++) {
            let end = rounds[p.rounds + round];
            workgroupBarrier();
            for (var ti = start + lane; ti < end; ti += WIDTH) {
                let slot = ti - p.triangles;
                let tid = tri_id[slot];
                let f = pulls[slot];
                let pl = Pull(vec3f(f[0], f[1], f[2]), vec3f(f[3], f[4], f[5]));
                totals[tid] = pl;
                let lt = local[slot];
                let g = lt.gradients;
                let slope = cached_val[tid].w;
                let fi = tid * 2u;
                let ow = cached_frame[fi];
                let o_weft = cached_frame[fi + 1u];
                var s: Strain;
                s.value = lt.before;
                s.warp = ow.xyz;
                s.weft = o_weft.xyz;
                s.slope = slope;
                let sine = clamp(dot(s.weft, s.warp), -0.9999, 0.9999);
                s.by_weft = (slope / max(s.value.y + 1., 1e-6)) * (s.warp - sine * s.weft);
                s.by_warp = (slope / max(s.value.x + 1., 1e-6)) * (s.weft - sine * s.warp);
                let push = push_of(pl, s);
                let st = pull_of(push, s);
                let fast = abs(push.x) * ow.w + abs(push.y) * o_weft.w;
                let weft = st.weft - pl.weft;
                let warp = st.warp - pl.warp;
                let turn = 100. * (dot(weft, weft) + dot(warp, warp)) / max(dot(pl.weft, pl.weft) + dot(pl.warp, pl.warp), 1e-30);
                let scale = 1. / ((1. + fast * fast) * (1. + turn * turn));
                let sw = weft * scale;
                let sr = warp * scale;
                let gx = vec3f(-g.x - g.z, g.x, g.z);
                let gy = vec3f(-g.y - g.w, g.y, g.w);
                let at = corners(lt.corners);
                vertices[at.x].start += vec4f(gx.x * pl.weft + gy.x * pl.warp, 0.);
                vertices[at.y].start += vec4f(gx.y * pl.weft + gy.y * pl.warp, 0.);
                vertices[at.z].start += vec4f(gx.z * pl.weft + gy.z * pl.warp, 0.);
                vertices[at.x].way += gx.x * sw + gy.x * sr;
                vertices[at.y].way += gx.y * sw + gy.y * sr;
                vertices[at.z].way += gx.z * sw + gy.z * sr;
            }
            start = end;
        }
        workgroupBarrier();
        for (var k = lane; k < p.vertex_count; k += WIDTH) {
            let oi = (p.vertices + k) * 2u;
            settle_out[oi] = vec4f(vertices[k].start.xyz, 0.);
            settle_out[oi + 1u] = vec4f(vertices[k].way, 0.);
        }
    }
}

@group(1) @binding(0) var<storage, read> merge_starts: array<u32>;
@group(1) @binding(1) var<storage, read> merge_copies: array<u32>;
@group(1) @binding(2) var<storage, read> merge_before: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> merge_out: array<vec4f>;

// Averages the vertex copies of the last patch layout into one displacement per
// vertex, keeping displacements separate from coarse world positions.
@compute @workgroup_size(64)
fn merge(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    var sum = vec3f(0.);
    let end = merge_starts[id.x + 1u];
    for (var k = merge_starts[id.x]; k < end; k++) {
        sum += merge_before[merge_copies[k]].xyz;
    }
    merge_out[id.x] = vec4f(sum, 0.);
}

@group(1) @binding(0) var<uniform> border_range: vec4u; // start, count
@group(1) @binding(1) var<storage, read> border_items: array<vec2u>; // triangle id, material
@group(1) @binding(2) var<storage, read> flats: array<Flat>;
@group(1) @binding(3) var<storage, read> border_fabrics: array<Fabric>;
@group(1) @binding(4) var<storage, read> cached_val_in: array<vec4f>;
@group(1) @binding(5) var<storage, read_write> merged_ways: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> border_totals: array<Pull>;

// One non-overlapping color of triangles touching a shared vertex of the last
// patch layout. Same-color triangles share no vertex, so writes never race.
@compute @workgroup_size(64)
fn border(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= border_range.y { return; }
    let item = border_items[border_range.x + id.x];
    let t = item.x;
    let flat = flats[t];
    let i0 = flat.ids[0];
    let i1 = flat.ids[1];
    let i2 = flat.ids[2];
    let a = Vertex(x[i0], merged_ways[i0].xyz);
    let b = Vertex(x[i1], merged_ways[i1].xyz);
    let c = Vertex(x[i2], merged_ways[i2].xyz);
    let mass = vec3f(a.start.w, b.start.w, c.start.w);
    if all(mass == vec3f(0.)) { return; }
    let g = flat.gradients;
    let held = border_totals[t];
    let r = relax_tri(a, b, c, g, cached_val_in[t].xyz, border_fabrics[item.y], held);
    border_totals[t] = Pull(held.weft + r.more_weft, held.warp + r.more_warp);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    merged_ways[i0] = vec4f(a.way + mass.x * (gx.x * r.more_weft + gy.x * r.more_warp), 0.);
    merged_ways[i1] = vec4f(b.way + mass.y * (gx.y * r.more_weft + gy.y * r.more_warp), 0.);
    merged_ways[i2] = vec4f(c.way + mass.z * (gx.z * r.more_weft + gy.z * r.more_warp), 0.);
}

@group(1) @binding(0) var<storage, read> fan_starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(3) var<storage, read> pulled: array<Pull>;
@group(1) @binding(5) var<storage, read> cached_frame_in: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> moved_by_pull: array<vec4f>;
@group(1) @binding(7) var<storage, read> ways_in: array<vec4f>;

fn settle_vertex(vi: u32, at: vec4f, way: vec3f) {
    let w = at.w;
    shift(vi, at, way);
    var sum = vec3f(0.);
    var all = vec3f(0.);
    let end = fan_starts[vi + 1u];
    for (var k = fan_starts[vi]; k < end; k++) {
        let fan = fans[k];
        let corner = fan & 3u;
        let t = fan >> 2u;
        let g = flats[t].gradients;
        let ov = cached_val_in[t];
        let fi = t * 2u;
        let ow = cached_frame_in[fi];
        let o_weft = cached_frame_in[fi + 1u];
        var s: Strain;
        s.value = ov.xyz;
        s.warp = ow.xyz;
        s.weft = o_weft.xyz;
        s.slope = ov.w;
        let sine = clamp(dot(s.weft, s.warp), -0.9999, 0.9999);
        s.by_weft = (s.slope / max(s.value.y + 1., 1e-6)) * (s.warp - sine * s.weft);
        s.by_warp = (s.slope / max(s.value.x + 1., 1e-6)) * (s.weft - sine * s.warp);
        let p = pulled[t];
        let push = push_of(p, s);
        let gx = vec3f(-g.x - g.z, g.x, g.z);
        let gy = vec3f(-g.y - g.w, g.y, g.w);
        let gxc = gx[corner];
        let gyc = gy[corner];
        all += gxc * p.weft + gyc * p.warp;
        let start = pull_of(push, s);
        let fast = abs(push.x) * ow.w + abs(push.y) * o_weft.w;
        let weft = start.weft - p.weft;
        let warp = start.warp - p.warp;
        // A triangle that whirls around within the substep keeps it too.
        let turn = 100. * (dot(weft, weft) + dot(warp, warp)) / max(dot(p.weft, p.weft) + dot(p.warp, p.warp), 1e-30);
        let scale = 1. / ((1. + fast * fast) * (1. + turn * turn));
        sum += (gxc * weft + gyc * warp) * scale;
    }
    repair[vi] -= vec4f(w * sum, 0.);
    moved_by_pull[vi] = vec4f(w * all, 0.);
}

// Moves the vertices to where their copies went after merge + border.
@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let at = x[id.x];
    if at.w == 0. { return; }
    settle_vertex(id.x, at, ways_in[id.x].xyz);
}

@group(1) @binding(3) var<storage, read> sd_settle: array<vec4f>;
@group(1) @binding(4) var<storage, read_write> sd_moved: array<vec4f>;

// Fused merge + settle for substeps that skip the final border pass: sums only
// the per-patch vertex copies emitted by the last solve pass (stage.y == 1).
@compute @workgroup_size(64)
fn settle_direct(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let at = x[id.x];
    let w = at.w;
    if w == 0. { return; }
    var way = vec3f(0.);
    var all = vec3f(0.);
    var sum = vec3f(0.);
    let end = merge_starts[id.x + 1u];
    for (var k = merge_starts[id.x]; k < end; k++) {
        let c = merge_copies[k];
        way += merge_before[c].xyz;
        let oi = c * 2u;
        all += sd_settle[oi].xyz;
        sum += sd_settle[oi + 1u].xyz;
    }
    shift(id.x, at, way);
    repair[id.x] -= vec4f(w * sum, 0.);
    sd_moved[id.x] = vec4f(w * all, 0.);
}
