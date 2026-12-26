// Cloth that already passes through cloth: every edge that goes through a face
// is moved back out, until there is none.

@compute @workgroup_size(64)
fn release(@builtin(global_invocation_id) id: vec3u) {
    if id.x < u.counts.x { atomicStore(&zones[OF_ZONE * id.x + CAUGHT], 0u); }
}

/// Way in which the line that face `f` shares with the plane `n` runs on into it
/// from its edge `a`-`b`. Moving the edge that way makes the line shorter.
fn line_into(f: u32, a: vec3f, b: vec3f, n: vec3f) -> vec3f {
    let ids = faces[f].ids;
    let middle = (origin[ids.x].xyz - a) + (origin[ids.y].xyz - a) + (origin[ids.z].xyz - a);
    let e = unit(b - a);
    let line = unit(cross(face_normal(f), n));
    return select(-line, line, dot(line, middle - dot(middle, e) * e) > 0.);
}

/// Direction in which the edge has to move against the face.
fn way_out(edge: vec4u, face: u32) -> vec3f {
    let ids = faces[face].ids;
    let a = origin[edge.x].xyz;
    let b = origin[edge.y].xyz;
    let n = face_normal(face);
    var own = face_layer(edge.z);
    if edge.w != NO_FACE { own = max(own, face_layer(edge.w)); }
    let other = face_layer(face);
    // The higher layer belongs outside.
    if own > other { return n; }
    if own < other { return -n; }
    // Nobody knows the right side within a layer: shorten the line along which
    // the two surfaces meet (Volino and Magnenat-Thalmann 2006).
    var line = line_into(edge.z, a, b, n);
    if edge.w != NO_FACE { line += line_into(edge.w, a, b, n); }
    let e = unit(b - a);
    let slope = dot(e, n);
    let way = (line * slope - dot(e, line) * n) * sign(slope) / max(abs(slope), 0.1);
    // In the middle of a smooth sheet the line has no ends to draw in, and what is
    // left there is only noise.
    return way / sqrt(dot(way, way) + 0.04);
}

@compute @workgroup_size(64)
fn cross_faces(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= tune.edges || (atomicLoad(&status[STATUS_FLAGS]) & FAIL_CAPACITY) != 0u { return; }
    let edge = features[u.counts.x + i];
    let a = origin[edge.x].xyz;
    let b = origin[edge.y].xyz;
    let lo = min(a, b);
    let hi = max(a, b);
    let own = vec2u(kin(edge.x), kin(edge.y));
    var n = 0u;
    loop {
        let node = nodes[n];
        let hit = bvh_overlaps(node, lo, hi);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let fp = faces[node.primitive].part;
            let ignored = parts_ignored(faces[edge.z].part, fp)
                && (edge.w == NO_FACE || parts_ignored(faces[edge.w].part, fp));
            let f = faces[node.primitive].ids;
            if !ignored
                && !any(own == vec2u(kin(f.x))) && !any(own == vec2u(kin(f.y))) && !any(own == vec2u(kin(f.z)))
                && pierces(b - a, origin[f.x].xyz - a, origin[f.y].xyz - a, origin[f.z].xyz - a) {
                let k = atomicAdd(&counts[CUTS], 1u);
                if k < tune.room.z {
                    cuts[k] = Cut(vec4u(edge.xy, node.primitive, 0u), way_out(edge, node.primitive), 0.);
                }
            }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
}

/// Whether the segment from 0 to `e` meets the triangle.
fn pierces(e: vec3f, a: vec3f, b: vec3f, c: vec3f) -> bool {
    let n = cross(b - a, c - a);
    let height = dot(n, a);
    let climb = dot(n, e);
    if climb == 0. || height * sign(climb) < 0. || height * sign(climb) > abs(climb) { return false; }
    let v = vec3f(dot(e, cross(b, c)), dot(e, cross(c, a)), dot(e, cross(a, b)));
    // In flat cloth all three are nothing but rounding.
    let size = max(dot(a, a), max(dot(b, b), dot(c, c)));
    let noise = vec3f(4e-7 * length(e) * size);
    return all(v > noise) || all(v < -noise);
}

fn way_so_far(i: u32) -> vec3f { return x[i].xyz - origin[i].xyz - repair[i].xyz; }

@compute @workgroup_size(64)
fn pull(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) local: u32) {
    let i = item(group, groups, local);
    if i >= atomicLoad(&counts[CUTS]) { return; }
    let c = cuts[i];
    let f = faces[c.ids.z].ids;
    let ids = array(c.ids.x, c.ids.y, f.x, f.y, f.z);
    var free = array(0., 0.);
    for (var k = 0u; k < 5u; k++) { free[u32(k > 1u)] = max(free[u32(k > 1u)], x[ids[k]].w); }
    let all_free = free[0] + free[1];
    if all_free == 0. { return; }
    // Both sides part at a steady speed. It counts as speed, or the cloth around
    // would pull them back in.
    var way = -0.5 * (way_so_far(c.ids.x) + way_so_far(c.ids.y));
    way += (way_so_far(f.x) + way_so_far(f.y) + way_so_far(f.z)) / 3.;
    let miss = tune.recovery * u.gravity.w + dot(c.n, way);
    var prev: array<u32, 5>;
    for (var k = 0u; k < 5u; k++) {
        let at = 8u * ids[k];
        if i < tune.room.z {
            prev[k] = atomicExchange(&zones[OF_ZONE * ids[k] + CAUGHT], 5u * i + k + 1u);
        }
        if x[ids[k]].w == 0. || miss <= 0. { continue; }
        let side = u32(k > 1u);
        atomicAdd(&sums[at + 7u], 1);
        add_motion(ids[k], select(1., -1., side == 1u) * miss * free[side] / all_free * c.n);
    }
    if i < tune.room.z {
        cuts[tune.room.z + i] = Cut(
            vec4u(c.ids.x, c.ids.y, c.ids.z, prev[0]),
            bitcast<vec3f>(vec3u(prev[1], prev[2], prev[3])),
            bitcast<f32>(prev[4]),
        );
    }
}

@compute @workgroup_size(64)
fn come_out(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i == 0u { atomicStore(&counts[CUTS], 0u); }
    if i >= u.counts.x { return; }
    let n = atomicExchange(&sums[8u * i + 7u], 0);
    if n > 0 {
        let p = x[i];
        let next = clamp_to_searched(i, p.xyz, p.xyz + take(i) / f32(n));
        x[i] = vec4f(next, p.w);
    }
}
