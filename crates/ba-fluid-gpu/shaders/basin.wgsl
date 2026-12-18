// Pinned precipitation basin. The first two uniform rows also match
// ShallowWaterParams during the impact pass.
struct BasinParams {
    dims: vec4<u32>,       // nx, ny, reduction blocks, unused
    grid: vec4<f32>,       // XY origin, cell pitch
    shore: vec4<f32>,      // depth, bank width, collar world Z, head above collar
    phase: vec4<f32>,      // cos(alpha*pi/2), sin(alpha*pi/2), alpha, unused
}
@group(0) @binding(0) var<uniform> p: BasinParams;
// Excitation: forces, hydrostatic columns, live waves.
// Projection: first and second live waves, two planes of render fields.
@group(0) @binding(1) var<storage,read> first: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> second: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> fields: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> bed: array<f32>;
@group(0) @binding(5) var<storage,read_write> partials: array<vec4<f32>>;

fn binomial(d: i32) -> f32 {
    return select(select(1., 4., abs(d) == 1), 6., d == 0);
}

// Signed cavity plus a surrounding displaced ring. Every wet pair contributes
// equal and opposite impulses, even for a strike clipped by a dry bank.
// Do not scatter, read a neighbour's live wave, or deposit bulk mass.
@compute @workgroup_size(128)
fn basin_excite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = p.dims.x;
    if (i >= n*p.dims.y || second[i].x <= 0.) { return; }
    let xy = vec2<i32>(i32(i%n), i32(i/n));
    let kick = first[i].y;
    var delta = 0.;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let q = xy + vec2<i32>(x,y);
            if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(p.dims.xy))) { continue; }
            let j = u32(q.x) + n*u32(q.y);
            if (second[j].x > 0.) {
                delta += binomial(x)*binomial(y)*(kick - first[j].y);
            }
        }
    }
    fields[i].y += delta*(1./256.);
}

// A fixed tree, including zero-padded last blocks, gives replayable sums
// without atomics or assumptions about the adapter's subgroup width.
var<workgroup> sums: array<vec4<f32>,128>;
fn reduce_block(lane: u32, value: vec4<f32>) -> vec4<f32> {
    sums[lane] = value;
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if (lane < stride) { sums[lane] += sums[lane+stride]; }
    }
    workgroupBarrier();
    return sums[0];
}

fn adjacent(i: u32) -> vec4<u32> {
    let n = p.dims.x;
    return vec4<u32>(select(i-1u,i,i%n == 0u), select(i+1u,i,i%n == n-1u),
                     select(i-n,i,i < n), select(i+n,i,i+n >= n*p.dims.y));
}

fn waves(i: u32) -> vec2<f32> {
    return p.phase.x*first[i].xy + p.phase.y*second[i].xy;
}

fn taper(d: f32) -> f32 {
    return smoothstep(0., p.shore.y, d);
}

@compute @workgroup_size(128)
fn basin_reduce(@builtin(global_invocation_id) gid: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let i = gid.x;
    let n = p.dims.x*p.dims.y;
    var term = vec4<f32>(0.);
    if (i < n) {
        // Distance is encoded by the authored bank slope, never inferred
        // from displaced heights. The underwater plateau saturates at +bank.
        let d = (p.shore.x-bed[i])*(p.shore.y/p.shore.x);
        let weight = taper(d);
        var bounded = vec2<f32>(0.);
        var foam = 0.;
        if (weight > 0.) {
            let j = adjacent(i);
            // Reject the unresolved 2-cell checkerboard while retaining
            // travelling rings. Mix the live states BEFORE any nonlinear map.
            let q = 0.5*waves(i) + 0.125*(waves(j.x)+waves(j.y)+waves(j.z)+waves(j.w));
            let a = q.x/p.shore.w;
            let s = inverseSqrt(1. + a*a);
            // Soft bound and its derivative; no flat-bottomed clipped troughs.
            bounded = q*vec2<f32>(s,s*s*s);
            foam = weight*mix(first[i].z, second[i].z, p.phase.z);
            term = vec4<f32>(weight*bounded, weight, 0.);
        }
        fields[n+i] = vec4<f32>(bounded, foam, d);
    }
    let total = reduce_block(lane, term);
    if (lane == 0u) { partials[i/128u] = total; }
}

@compute @workgroup_size(128)
fn basin_mean(@builtin(local_invocation_index) lane: u32) {
    var term = vec4<f32>(0.);
    for (var i = lane; i < p.dims.z; i += 128u) { term += partials[i]; }
    let total = reduce_block(lane, term);
    if (lane == 0u) {
        let mean = total.xy/max(total.z,1e-12);
        // Removing the mean can shift either extreme by |mean|. One common
        // scale restores the bound without reintroducing a DC component.
        let denom = p.shore.w + abs(mean.x);
        let scale = p.shore.w/denom;
        let rate = -scale*sign(mean.x)*mean.y/denom;
        partials[0] = vec4<f32>(mean, scale, rate);
    }
}

@compute @workgroup_size(128)
fn basin_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = p.dims.x*p.dims.y;
    if (i >= n) { return; }
    let q = fields[n+i];
    let weight = taper(q.w);
    let stats = partials[0];
    let centered = q.xy-stats.xy;
    let eta = weight*stats.z*centered.x;
    let rate = weight*(stats.z*centered.y + stats.w*centered.x);
    let depth = max(0.,p.shore.x-bed[i]);
    let head = p.shore.z + weight*p.shore.w;
    fields[i] = vec4<f32>(depth, 0., 0., head-depth);
    fields[n+i] = vec4<f32>(eta, rate, q.zw);
}

// Keep the datum out of the difference, even on a road high above world zero.
fn elevation(i: u32) -> f32 {
    let q = fields[p.dims.x*p.dims.y+i];
    // The clearance ramp is a visibility guard, not a curved meniscus.
    // Only the live, tapered elevation displaces the optical normal.
    return q.x;
}

@compute @workgroup_size(128)
fn basin_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.dims.x*p.dims.y) { return; }
    let j = adjacent(i);
    let grad = vec2<f32>(elevation(j.y)-elevation(j.x),elevation(j.w)-elevation(j.z))/(2.*p.grid.zw);
    let normal = normalize(vec3<f32>(-grad,1.));
    // Reuse the stationary bulk's horizontal discharge lanes for N.xy.
    fields[i].y = normal.x;
    fields[i].z = normal.y;
}
