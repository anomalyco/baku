// Baku precipitation, SI world Z up. No frame history or float atomics.
// The two receiver buffers are the existing capillary Sheet.force arrays.
struct Params {
    counts: vec4<u32>, // streams, seed, frame, roofs
    dims: vec4<u32>, // water XY, film UV
    low: vec4<f32>, // domain low, frame dt
    span: vec4<f32>, // domain extent, shutter duration
    spectrum: vec4<f32>, // min mm, exponential tail, inverse slope, speed scale
    wind: vec4<f32>, // base xy, curl strength, vertical shear
    look: vec4<f32>, // diameter scale, sleet fraction, splash fraction, volume per quantized unit
    eye: vec4<f32>, // location, near
    front: vec4<f32>, // normalized, far (zero disables camera)
    right: vec4<f32>, // normalized, tan half FOV x
    up: vec4<f32>, // normalized, tan half FOV y
    water: vec4<f32>, // XY origin, extent
    plane: vec4<f32>, // origin, z of shallow surface
    u: vec4<f32>, // unit tangent + film width
    v: vec4<f32>, // unit tangent + film height
    normal: vec4<f32>, // film normal, near fade
}
struct Roof { rect: vec4<f32>, z: vec4<f32> }
struct Streak { head: vec4<f32>, tail: vec4<f32>, motion: vec4<f32> }
struct Cell { volume: atomic<u32>, kick: atomic<u32> }
struct Flight {
    origin: vec4<f32>, // launch, age
    velocity: vec4<f32>, // speed, lifetime
    params: vec4<f32>, // diameter mm, phase, ice, glint
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> roofs: array<Roof>;
@group(0) @binding(2) var<storage,read_write> scratch: array<Streak>;
@group(0) @binding(3) var<storage,read_write> output_rows: array<Streak>;
@group(0) @binding(4) var<storage,read_write> deposits: array<Cell>;
@group(0) @binding(5) var<storage,read_write> puddle: array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> wall: array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> totals: array<atomic<u32>>;

fn mix_bits(x: u32) -> u32 {
    var h = (x ^ (x >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}
fn unit(x: u32) -> f32 { return f32(mix_bits(x) >> 8u) * (1.0 / 16777216.0); }
fn launch(id: u32) -> Flight {
    let seed = mix_bits(id ^ p.counts.y);
    let d = p.spectrum.x - log(max(1e-6, 1.0 - p.spectrum.y * unit(seed))) * p.spectrum.z;
    let ice = unit(seed + 1u) < p.look.y;
    let speed = (9.65 - 10.3 * exp(-0.6 * d)) * p.spectrum.w * select(1.0,0.83,ice);
    let lifetime = p.span.z / speed;
    // Stratified launch phase. Re-evaluate the flight alive at the start
    // of this frame; the crossing interval is (open, close].
    let phase = (f32(id) + unit(seed + 2u)) / f32(p.counts.x);
    let t = f32(p.counts.z - 1u) * p.low.w;
    let cycles = phase + t / lifetime;
    let age = fract(cycles) * lifetime;
    let key = mix_bits(seed + 19u * u32(floor(cycles)));
    let uv = vec2<f32>(unit(key), unit(key+1u));
    let birth = (floor(cycles)-phase)*lifetime;
    // Horizontal curl of a z-directed potential. Sample a frozen gust
    // at birth, so adjacent frames trace exactly the same straight flight.
    let a = uv * p.span.xy * 0.58 + vec2<f32>(1.73,-1.1) * birth;
    let curl = vec2<f32>(sin(a.x)*cos(a.y),-cos(a.x)*sin(a.y));
    let velocity = p.wind.xy * (1.0 + p.wind.w*(uv.y-0.5)) + curl * p.wind.z;
    let glint = 0.18 + 1.32 * pow(unit(key+2u), 3.0);
    // Repeat only the horizontal tile. Translate both shutter endpoints
    // together so a wrap never draws a streak across the entire shot.
    let wrapped = fract(uv + velocity * age / p.span.xy) * p.span.xy;
    let origin = p.low.xyz + vec3<f32>(wrapped - velocity*age, p.span.z);
    return Flight(vec4<f32>(origin,age), vec4<f32>(velocity,-speed,lifetime),
        vec4<f32>(d,unit(key+3u),select(0.0,1.0,ice),glint));
}

fn inside(x: vec2<f32>, bounds: vec4<f32>) -> bool {
    return all(x>=bounds.xy) && all(x<=bounds.zw);
}
fn film_uv(position: vec3<f32>) -> vec2<f32> {
    let r = position - p.plane.xyz;
    return vec2<f32>(dot(r,p.u.xyz)/p.u.w,dot(r,p.v.xyz)/p.v.w);
}
struct Contact { time: f32, layer: u32, height: f32 }
fn contact(origin: vec3<f32>, velocity: vec3<f32>, life:f32) -> Contact {
    var hit = Contact(life,0u,p.low.z);
    if (p.dims.x > 0u) {
        let t = (p.plane.w-origin.z)/velocity.z;
        let uv = (origin.xy + t * velocity.xy - p.water.xy) / p.water.zw;
        if (t >= 0.0 && t <= hit.time && all(uv>=vec2<f32>(0.0)) && all(uv<vec2<f32>(1.0))) {
            hit = Contact(t,1u,p.plane.w);
        }
    }
    let vn = dot(velocity,p.normal.xyz);
    if (p.dims.z>0u && vn < -0.00001) {
        let t = dot(p.plane.xyz-origin,p.normal.xyz)/vn;
        let uv = film_uv(origin+t*velocity);
        if (t>=0.0 && t<hit.time && all(uv>=vec2<f32>(0.0)) && all(uv<vec2<f32>(1.0))) {
            hit = Contact(t,2u,origin.z+t*velocity.z);
        }
    }
    for(var i=0u;i<p.counts.w;i++) {
        let roof = roofs[i];
        let t = (roof.z.x-origin.z)/velocity.z;
        if (t>=0.0 && t<=hit.time && inside(origin.xy+t*velocity.xy,roof.rect)) {
            hit = Contact(t,3u,roof.z.x);
        }
    }
    return hit;
}

// Clip the exposure interval against world-space planes, before projection.
fn clip(interval:vec2<f32>, a:f32, b:f32) -> vec2<f32> {
    if(a < 0.0 && b < 0.0){return vec2<f32>(1.0,0.0);}
    if(a < 0.0){return vec2<f32>(max(interval.x, a/(a-b)),interval.y);}
    if(b < 0.0){return vec2<f32>(interval.x,min(interval.y, a/(a-b)));}
    return interval;
}
fn project(start:vec3<f32>, end:vec3<f32>, vel:vec3<f32>, width:f32, glint:f32, kind:f32) -> Streak {
    var a = start;
    var b = end;
    var fade = 1.0;
    if (p.front.w>0.0) {
        let x = a-p.eye.xyz;
        let y = b-p.eye.xyz;
        let depth = vec2<f32>(dot(x,p.front.xyz),dot(y,p.front.xyz));
        var seg = clip(vec2<f32>(0.0,1.0),depth.x-p.eye.w,depth.y-p.eye.w);
        seg = clip(seg,p.front.w-depth.x,p.front.w-depth.y);
        let side = vec2<f32>(dot(x,p.right.xyz),dot(y,p.right.xyz));
        let vertical = vec2<f32>(dot(x,p.up.xyz),dot(y,p.up.xyz));
        let h = depth*p.right.w+width;
        let v = depth*p.up.w+width;
        seg = clip(seg,h.x+side.x,h.y+side.y);
        seg = clip(seg,h.x-side.x,h.y-side.y);
        seg = clip(seg,v.x+vertical.x,v.y+vertical.y);
        seg = clip(seg,v.x-vertical.x,v.y-vertical.y);
        if(seg.x>=seg.y){return Streak();}
        a = mix(start,end,seg.x);
        b = mix(start,end,seg.y);
        fade = smoothstep(p.eye.w,p.eye.w+max(p.normal.w,0.001),max(depth.x,depth.y));
    }
    if(fade<=0.0){return Streak();}
    return Streak(vec4<f32>(b,width*fade),vec4<f32>(a,glint),vec4<f32>(vel,kind));
}
fn deposit(uv:vec2<f32>, dims:vec2<u32>, offset:u32, d:f32, speed:f32) {
    let xy = min(vec2<u32>(max(uv,vec2<f32>(0.0))*vec2<f32>(dims)), dims-1u);
    let cell = offset + xy.y*dims.x + xy.x;
    // 250k streams, 5^3 * 100 units per drop: even a single-cell
    // worst case stays below u32::MAX. Integer sums are order independent.
    atomicAdd(&deposits[cell].volume, u32(round(d*d*d*100.0)));
    atomicAdd(&deposits[cell].kick, u32(min(16000.0,round(d*d*speed*40.0))));
}
fn shaded(pos:vec3<f32>) -> bool {
    for(var i=0u;i<p.counts.w;i++){
        let r = roofs[i];
        if(pos.z<r.z.x && inside(pos.xy,r.rect)){return true;}
    }
    return false;
}

// Exclude the whole swept segment from the dry column, including rays
// entering a narrow roof's side and leaving it again within the shutter.
fn sheltered(a:vec3<f32>, b:vec3<f32>) -> bool {
    for(var i=0u;i<p.counts.w;i++){
        let r = roofs[i];
        if(min(a.z,b.z)>=r.z.x){continue;}
        var s = clip(vec2<f32>(0.0,1.0),r.z.x-a.z,r.z.x-b.z);
        s = clip(s,a.x-r.rect.x,b.x-r.rect.x);
        s = clip(s,a.y-r.rect.y,b.y-r.rect.y);
        s = clip(s,r.rect.z-a.x,r.rect.z-b.x);
        s = clip(s,r.rect.w-a.y,r.rect.w-b.y);
        if(s.x<=s.y){return true;}
    }
    return false;
}

fn generate(id:u32) -> u32 {
    let f = launch(id);
    let origin = f.origin.xyz;
    let vel = f.velocity.xyz;
    let age = f.origin.w;
    let close = age+p.low.w;
    let hit = contact(origin,vel,f.velocity.w);
    let d = f.params.x;
    let w = d*0.001*p.look.x;
    let ice = f.params.z;
    let duration = max(p.span.w*mix(1.0,0.12,ice),w / -vel.z);
    let begin = max(age,close-duration);
    let finish = min(close,hit.time);
    var head = origin+vel*finish;
    if(finish==hit.time){head.z=hit.height;}
    let base = 5u*id;
    var streak = Streak();
    if(finish>begin && !sheltered(head,origin+vel*begin)){
        streak = project(origin+vel*begin,head,vel,w*(1.0+ice),f.params.w,ice);
    }
    var mask=0u;
    if(streak.head.w>0.0){scratch[base]=streak;mask=1u;}
    if (hit.time<=age || hit.time>close) {return mask;}
    var pos = origin+vel*hit.time;
    pos.z=hit.height;
    if (hit.layer!=3u && shaded(pos)) {return mask;}
    atomicAdd(&totals[0],1u);
    var n = vec3<f32>(0.0,0.0,1.0);
    if(hit.layer==1u) {
        deposit((pos.xy-p.water.xy)/p.water.zw,p.dims.xy,0u,d,-vel.z);
    } else if(hit.layer==2u) {
        n = p.normal.xyz;
        deposit(film_uv(pos),p.dims.zw,p.dims.x*p.dims.y,d,-dot(vel,n));
    }
    let speed = max(-dot(n,vel),0.0);
    let weber = d*speed*speed/0.072;
    if (weber<=40.0 || f.params.y>=p.look.z){return mask;}
    let u = select(vec3<f32>(1.0,0.0,0.0),p.u.xyz,hit.layer==2u);
    let v = cross(n,u);
    let age_s = close-hit.time;
    // Three crown tips plus a faster satellite, integrated over the
    // portion of the shutter for which the secondary exists.
    for(var j=0u;j<4u;j++){
        let angle = 6.2831853*(f.params.y+f32(j)/3.0);
        let dir = u*cos(angle)+v*sin(angle);
        let mist = j==3u;
        let launch_v = (dir*0.18+n*select(0.19,0.35,mist))*speed;
        let t = max(age_s-p.span.w*0.35,0.0);
        let start = pos+launch_v*t-n*(4.905*t*t);
        let end = pos+launch_v*age_s-n*(4.905*age_s*age_s);
        if (!sheltered(start,end)) {
            let tip=project(start,end,launch_v,w*select(0.68,0.4,mist),
                f.params.w*0.72,select(2.0,3.0,mist));
            if(tip.head.w>0.0){scratch[base+1u+j]=tip;mask|=2u<<j;}
        }
    }
    return mask;
}

// Stable compaction. The mask records populated lanes; the upper bits
// are a local exclusive offset. No global atomic append or CPU sort.
var<workgroup> scan: array<u32,128>;
fn inclusive(lane:u32,count:u32) -> u32 {
    scan[lane]=count;
    for(var stride=1u;stride<128u;stride*=2u){
        workgroupBarrier();
        let sum = scan[lane]+select(0u,scan[lane-min(lane,stride)],lane>=stride);
        workgroupBarrier();
        scan[lane]=sum;
    }
    return scan[lane];
}

@compute @workgroup_size(128)
fn emit(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let id = gid.x;
    var mask = 0u;
    if(id < p.counts.x){mask = generate(id);}
    let count = countOneBits(mask);
    let rank = inclusive(lane,count);
    if(id < p.counts.x){atomicStore(&totals[2u+id],mask|((rank-count)<<5u));}
    if(lane==127u){atomicStore(&totals[2u+p.counts.x+id/128u],rank);}
}

// Scan at most 1954 block totals in one group; each lane owns <=16.
@compute @workgroup_size(128)
fn prefix(@builtin(local_invocation_index) lane:u32){
    let groups = (p.counts.x+127u)/128u;
    let run = (groups+127u)/128u;
    let base = 2u+p.counts.x;
    let begin = base+lane*run;
    let end = min(base+groups,begin+run);
    var count=0u;
    for(var i=begin;i<end;i++){
        count+=atomicLoad(&totals[i]);
    }
    let rank = inclusive(lane,count);
    var offset=rank-count;
    for(var i=begin;i<end;i++){
        let n=atomicLoad(&totals[i]);
        atomicStore(&totals[i],offset);
        offset+=n;
    }
    if(lane==127u){atomicStore(&totals[1],rank);}
}

fn scatter(id:u32){
    let item = atomicLoad(&totals[2u+id]);
    var mask = item&31u;
    var dst = atomicLoad(&totals[2u+p.counts.x+id/128u])+(item>>5u);
    while(mask!=0u){
        let bit = firstTrailingBit(mask);
        output_rows[dst]=scratch[id*5u+bit];
        mask &= mask-1u;
        dst++;
    }
}
@compute @workgroup_size(128)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if(i<p.counts.x){scatter(i);}
    let water_count = p.dims.x*p.dims.y;
    let film = i>=water_count;
    let dims = select(p.dims.xy,p.dims.zw,film);
    let offset = select(0u,water_count,film);
    if(i-offset>=dims.x*dims.y){return;}
    let extent = select(p.water.zw,vec2<f32>(p.u.w,p.v.w),film);
    let cell_area = (extent.x*extent.y)/f32(dims.x*dims.y);
    let depth = f32(atomicLoad(&deposits[i].volume))*p.look.w/cell_area;
    let kick = min(0.24,f32(atomicLoad(&deposits[i].kick))*0.00012);
    let force = vec4<f32>(min(depth,0.002),-kick,0.0,0.0);
    if(film){wall[i-offset]=force;}else{puddle[i]=force;}
}


