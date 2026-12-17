// Grid: heads, next[N], large-object ids, neighbour counts[N], sticky error.
// Only integer scatter is unordered. Each gather sorts contacts by body id
// before solving; all floating-point reductions consequently have fixed order.
fn degree(i: u32) -> u32 { return cfg.counts.y + cfg.counts.x + cfg.counts.w + i; }
fn flag(bit: u32) { atomicOr(&grid[degree(cfg.counts.x)], bit); }
fn hashCell(c: vec3i) -> u32 {
    let k = bitcast<vec3u>(c) * vec3u(73856093u, 19349663u, 83492791u);
    return (k.x ^ k.y ^ k.z) & (cfg.counts.y-1u);
}
fn advance(q: vec4f, angle: vec3f) -> vec4f {
    return normalize(q + 0.5*vec4f(angle*q.w + cross(angle,q.xyz), -dot(angle,q.xyz)));
}
fn com(i: u32) -> vec3f {
    return vec3f(info[i].inertia0.w,info[i].inertia1.w,info[i].inertia2.w);
}
fn inverseI(i: u32, q: vec4f, t: vec3f) -> vec3f {
    let ii = mat3x3f(info[i].inertia0.xyz,info[i].inertia1.xyz,info[i].inertia2.xyz);
    return rotate(q,ii * inverseRotate(q,t));
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    if id.x < cfg.counts.y { atomicStore(&grid[id.x],0u); }
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= cfg.counts.x { return; }
    var a = src[i];
    let h = cfg.gravity.w;
    let data = info[i];
    if a.p.w > 0.0 {
        // Sleep only on a confirmed support chain. Sleeping bodies still
        // scatter and solve, so an impact or lost support wakes them.
        let quiet = a.v.w>0.0 && dot(a.v.xyz,a.v.xyz)<1e-6 &&
            dot(a.w.xyz,a.w.xyz)*data.dim.w*data.dim.w<1e-6;
        let age = select(0.0,min(0.5,a.w.w+h),quiet);
        if age>=0.5 {
            a.v = vec4f(0,0,0,a.v.w);
            a.w = vec4f(0,0,0,age);
        } else {
            let accel = cfg.gravity.xyz*h;
            a.p = vec4f(a.p.xyz + h*(a.v.xyz+0.5*accel), a.p.w);
            a.v = vec4f((a.v.xyz+accel)*exp(-data.mat.z*h),a.v.w);
            a.q = advance(a.q,h*a.w.xyz);
            a.w = vec4f(a.w.xyz*exp(-data.mat.w*h),age);
        }
    } else if data.geo.w > 0u {
        let step = u32(cfg.tuning.z);
        let k = data.geo.w-1u+2u*(step/cfg.counts.z);
        let t = f32(step%cfg.counts.z+1u)/f32(cfg.counts.z);
        let p = mix(keys[k].xyz,keys[k+2u].xyz,t);
        let start = keys[k+1u];
        let end = keys[k+3u];
        let q = normalize(mix(start,select(end,-end,dot(start,end)<0.0),t));
        let dq = q.xyz*a.q.w - a.q.xyz*q.w + cross(a.q.xyz,q.xyz);
        a.v = vec4f((p-a.p.xyz)/h,0);
        a.w = vec4f(select(2.0,-2.0,dot(a.q,q)<0.0)*dq/h,0);
        a.p = vec4f(p,0);
        a.q = q;
    }
    dst[i] = a;
    if data.dim.w*2.0 <= cfg.tuning.x && !(a.p.w==0.0 && (data.geo.x==1u || data.geo.x==4u)) {
        let cell = vec3i(floor(a.p.xyz*cfg.tuning.y));
        let old = atomicExchange(&grid[hashCell(cell)],i+1u);
        atomicStore(&grid[cfg.counts.y+i],old);
    }
}

fn extent(a: State, data: Info, axis: vec3f) -> f32 {
    let d = abs(inverseRotate(a.q,axis));
    if data.geo.x == 0u { return data.dim.x; }
    if data.geo.x == 1u { return dot(d,data.dim.xyz); }
    if data.geo.x == 2u { return data.dim.x+data.dim.z*d.z; }
    return data.dim.w;
}

// Swept crossing of a stationary box face, including thin ground slabs.
// Resolve on the approach side even if discrete SAT chose the far face.
fn sweep(a: State,b: State,ia: Info,ib: Info,travel:vec3f) -> Contact {
    let r = inverseRotate(b.q,a.p.xyz-b.p.xyz);
    let delta = inverseRotate(b.q,travel);
    if dot(delta,delta) < 1e-12 { return miss(); }
    var best = miss();
    var entry = -1.0;
    for(var k=0u;k<3u;k++) {
        if abs(delta[k]) < 1e-7 { continue; }
        // A dynamic vector-lane assignment forces FXC to unroll gather.
        let n = select(vec3f(0),vec3f(-sign(delta[k])),vec3u(0,1,2)==vec3u(k));
        let axis = rotate(b.q,n);
        let radius = extent(a,ia,axis);
        let depth = ib.dim[k]+radius-r[k]*n[k];
        let t = 1.0-depth/abs(delta[k]);
        if t < 0.0 || t > 1.0 || t <= entry { continue; }
        let at = abs(r-(1.0-t)*delta);
        let j = (k+1u)%3u;
        let l = (k+2u)%3u;
        let x = rotate(b.q,select(vec3f(0),vec3f(1),vec3u(0,1,2)==vec3u(j)));
        let y = rotate(b.q,select(vec3f(0),vec3f(1),vec3u(0,1,2)==vec3u(l)));
        if at[j] <= ib.dim[j]+extent(a,ia,x) && at[l] <= ib.dim[l]+extent(a,ia,y) {
            entry = t;
            best = Contact(axis,depth,a.p.xyz-axis*radius);
        }
    }
    return best;
}

fn candidate(i: u32,j: u32,count: u32) -> u32 {
    if i == j { return count; }
    let a = src[i];
    let b = src[j];
    let ia = info[i];
    let ib = info[j];
    let d = a.p.xyz-b.p.xyz;
    // Debris piles are dominated by non-overlapping neighbours. Exact
    // unrotated AABB culling avoids the 15-axis test on those pairs.
    if ia.geo.x==1u && ib.geo.x==1u && b.p.w>0.0 &&
       all(a.q.xyz==vec3f(0)) && all(b.q.xyz==vec3f(0)) &&
       any(abs(d)>ia.dim.xyz+ib.dim.xyz+vec3f(1e-6)) { return count; }
    let rad = ia.dim.w+ib.dim.w;
    let swept = b.p.w==0.0 && ib.geo.x==1u && ia.geo.x<=2u;
    if dot(d,d) > rad*rad && !swept { return count; }

    // Canonicalize orientation for equal-and-opposite dynamic impulses.
    let flip = ia.geo.x>ib.geo.x || (ia.geo.x==ib.geo.x && i>j && b.p.w>0.0);
    let u = select(i,j,flip);
    let v = select(j,i,flip);
    var c = collide(src[u],src[v],info[u],info[v]);
    if flip { c.normal = -c.normal; }
    if swept && (c.depth<0.0 || dot(a.v.xyz-b.v.xyz,c.normal)>0.0) {
        // dst still holds both poses from before prediction (including damping).
        let hit = sweep(a,b,ia,ib,d-(dst[i].p.xyz-dst[j].p.xyz));
        if hit.depth >= 0.0 { c = hit; }
    }
    if c.depth<0.0 { return count; }
    if count>=arrayLength(&contacts)/cfg.counts.x { flag(1u); return count; }
    let n = c.normal;
    let ra = c.point-a.p.xyz;
    let rb = c.point-b.p.xyz;
    let impact = dot(n,a.v.xyz+cross(a.w.xyz,ra)-b.v.xyz-cross(b.w.xyz,rb));
    let bounce = select(0.0,-min(ia.mat.y,ib.mat.y)*impact,impact < -2.0*length(cfg.gravity.xyz)*cfg.gravity.w);
    // Transpose contact rows so adjacent threads read consecutive entries.
    var slot = count*cfg.counts.x+i;
    while slot > i {
        let prev = contacts[slot-cfg.counts.x];
        if prev.other < j { break; }
        contacts[slot] = prev;
        slot -= cfg.counts.x;
    }
    contacts[slot] = Constraint(n,j,inverseRotate(a.q,ra),c.depth,inverseRotate(b.q,rb),bounce,vec3f(0),0.0);
    return count+1u;
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i>=cfg.counts.x { return; }
    let a = src[i];
    var count = 0u;
    if a.p.w>0.0 {
        let large = info[i].dim.w*2.0 > cfg.tuning.x;
        let cell = vec3i(floor(a.p.xyz*cfg.tuning.y));
        var cursor = 0u;
        var head = 0u;
        var test = cell;
        // One narrowphase call site: avoid duplicating/inlining SAT for
        // each source of pairs on FXC, Metal and SPIR-V compilers.
        loop {
            var j = 0u;
            if large {
                if cursor>=cfg.counts.x { break; }
                j = cursor;
                cursor++;
            } else if head!=0u {
                j = head-1u;
                head = atomicLoad(&grid[cfg.counts.y+j]);
                if any(vec3i(floor(src[j].p.xyz*cfg.tuning.y))!=test) { continue; }
            } else if cursor<27u {
                let k = cursor;
                cursor++;
                test = cell+vec3i(vec3u(k%3u,(k/3u)%3u,k/9u))-vec3i(1);
                head = atomicLoad(&grid[hashCell(test)]);
                continue;
            } else {
                if cursor-27u>=cfg.counts.w { break; }
                j = atomicLoad(&grid[cfg.counts.y+cfg.counts.x+cursor-27u]);
                cursor++;
            }
            count = candidate(i,j,count);
        }
    }
    atomicStore(&grid[degree(i)],count);
}

fn effective(i:u32,j:u32,a:State,b:State,ra:vec3f,rb:vec3f,n:vec3f) -> f32 {
    let ta = cross(ra,n);
    let tb = cross(rb,n);
    return a.p.w+b.p.w+dot(ta,inverseI(i,a.q,ta))+dot(tb,inverseI(j,b.q,tb));
}

// A contact relaxation step can move a rotated shard farther into a slab
// when many neighbours press on it. Reproject its new support onto the
// actual hit face after the Jacobi reduction, including angular motion.
// Limit to interior hits: near an edge the SAT normal need not be a face.
fn barrier(a: State, ia: Info, b: State, ib: Info, n: vec3f) -> State {
    let axis = inverseRotate(b.q,n);
    let an = abs(axis);
    if max(an.x,max(an.y,an.z))<0.99999 { return a; }
    let rel = inverseRotate(b.q,a.p.xyz-b.p.xyz);
    let side = vec3f(1)-step(vec3f(0.99999),an);
    if any(abs(rel)*side > ib.dim.xyz) { return a; }
    let radius = extent(a,ia,n);
    let gap = dot(rel,axis)-dot(ib.dim.xyz,an)-radius;
    if gap >= 0.0 { return a; }
    var out = a;
    out.p = vec4f(a.p.xyz-gap*n,a.p.w);
    let boundary = b.v.xyz+cross(b.w.xyz,out.p.xyz-b.p.xyz-radius*n);
    let closing = min(dot(a.v.xyz-boundary,n),0.0);
    out.v = vec4f(a.v.xyz-closing*n,a.v.w);
    return out;
}
// Zero-compliance XPBD with a split velocity solve. Each invocation writes
// only its own body and contact row. Relaxation is symmetric across a pair.
@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if i>=cfg.counts.x { return; }
    let a = src[i];
    let count = atomicLoad(&grid[degree(i)]);
    var dp = vec3f(0);
    var dq = vec3f(0);
    var dv = vec3f(0);
    var dw = vec3f(0);
    var supported = 0.0;
    var hasBoundary = false;
    for(var k=0u;k<count;k++) {
        let slot = k*cfg.counts.x+i;
        let c = contacts[slot];
        let j = c.other;
        var b = src[j];
        if b.p.w==0.0 && info[j].geo.x==1u { hasBoundary = true; }
        let ra = rotate(a.q,c.armA);
        let rb = rotate(b.q,c.armB);
        let n = c.normal;
        var scale = 1.0/f32(max(count,atomicLoad(&grid[degree(j)])));
        // Shock propagation along a gravity-aligned, centred support chain.
        // Only compressive contacts may borrow the anchored lower body's mass.
        let g = cfg.gravity.xyz;
        let direction = dot(n,g);
        let centered = length(cross(ra,n))<1e-4 && (b.p.w==0.0 || length(cross(rb,n))<1e-4);
        let axial = centered && abs(direction)>0.9999*length(g);
        let anchored = axial && direction<0.0 && (b.p.w==0.0 || b.v.w>0.0);
        if axial && direction>0.0 && a.v.w>0.0 && b.p.w>0.0 { continue; }
        if anchored {
            supported = 1.0;
            b.p.w = 0.0;
            scale = 1.0;
        }
        let w = effective(i,j,a,b,ra,rb,n);
        let gap = dot(a.p.xyz-b.p.xyz+ra-rb,n)-c.depth;
        let dl = max(-c.lambda,-gap*scale/w);
        contacts[slot].lambda = c.lambda+dl;
        dp += a.p.w*dl*n;
        dq += inverseI(i,a.q,cross(ra,dl*n));
        let rel = a.v.xyz+cross(a.w.xyz,ra)-b.v.xyz-cross(b.w.xyz,rb);
        let vn = dot(rel,n);
        let normal = max(0.0,dot(c.impulse,n)+(c.bounce-vn)*scale/w);
        // A flat face supports a compensating normal-pressure couple while
        // the centre of pressure stays inside the footprint. In that case
        // friction acts through the COM; a point torque would roll the box.
        let mu = sqrt(info[i].mat.x*info[j].mat.x);
        let localN = abs(inverseRotate(a.q,n));
        let halfSize = info[i].dim.xyz;
        let flatSupport = b.p.w==0.0 && info[i].geo.x==1u && centered &&
            localN.z>0.999999 && mu*halfSize.z<=min(halfSize.x,halfSize.y) &&
            dot(a.w.xyz,a.w.xyz)<1e-8;
        let slip = rel-vn*n;
        let speed = length(slip);
        var friction = c.impulse-n*dot(c.impulse,n);
        if speed>1e-7 {
            let wt = select(effective(i,j,a,b,ra,rb,slip/speed),a.p.w,flatSupport);
            friction -= slip*scale/wt;
        }
        let limit = mu*normal;
        friction *= min(1.0,limit/max(length(friction),1e-12));
        let impulse = n*normal+friction;
        let change = impulse-c.impulse;
        contacts[slot].impulse = impulse;
        dv += a.p.w*change;
        if flatSupport {
            dp += 0.5*cfg.gravity.w*a.p.w*(change-dot(change,n)*n);
        } else {
            dw += inverseI(i,a.q,cross(ra,change));
        }
    }
    var out = a;
    out.v.w = supported;
    if count>0u {
        out.p = vec4f(a.p.xyz+dp,a.p.w);
        out.q = advance(a.q,dq);
        out.v = vec4f(a.v.xyz+dv,supported);
        out.w = vec4f(a.w.xyz+dw,a.w.w);
    }
    if hasBoundary && info[i].geo.x<=2u {
        for(var k=0u;k<count;k++) {
            let c = contacts[k*cfg.counts.x+i];
            let j = c.other;
            if src[j].p.w==0.0 && info[j].geo.x==1u {
                out = barrier(out,info[i],src[j],info[j],c.normal);
            }
        }
    }
    // A neighbour correction can also create a new floor hit after
    // broadphase. Check the near faces of outsize slab colliders again
    // before publishing the state, rather than waiting for another step.
    if count>0u && info[i].geo.x<=2u {
        for(var k=0u;k<cfg.counts.w;k++) {
            let j = atomicLoad(&grid[cfg.counts.y+cfg.counts.x+k]);
            if src[j].p.w!=0.0 || info[j].geo.x!=1u { continue; }
            let slab = src[j];
            let rel = inverseRotate(slab.q,out.p.xyz-slab.p.xyz);
            let gaps = abs(rel)-info[j].dim.xyz;
            let largest = max(gaps.x,max(gaps.y,gaps.z));
            if largest >= info[i].dim.w { continue; }
            let l = select(select(2u,1u,gaps.y>=gaps.z),0u,gaps.x>=largest);
            let axis = select(vec3f(0),vec3f(sign(rel[l])),vec3u(0,1,2)==vec3u(l));
            if axis[l]!=0.0 {
                out = barrier(out,info[i],slab,info[j],rotate(slab.q,axis));
            }
        }
    }
    if !(all(abs(out.p.xyz)<vec3f(1e12)) && all(abs(out.v.xyz)<vec3f(1e12)) && all(abs(out.w.xyz)<vec3f(1e12)) && all(abs(out.q)<vec4f(2))) { flag(2u); }
    dst[i] = out;
}
@compute @workgroup_size(64)
fn record(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    if i>=cfg.counts.x { return; }
    let a = src[i];
    let offset = 2u*(u32(cfg.tuning.w)*cfg.counts.x+i);
    history[offset] = vec4f(a.p.xyz-rotate(a.q,com(i)),0);
    history[offset+1u] = a.q;
}
