// Separate pipeline: the solver consumes Motion as a read-only array.
// Vertex rest coordinates are local; joints transform directly to world.
struct Vertex { rest:vec4f, joints:vec4u, weights:vec4f }
struct Motion { a:vec4f, b:vec4f }
struct Config {
    // first transformed vertex in motion, cloth vertices, faces, substeps
    counts:vec4u,
    // dynamic uniform stride (words), number of uniform records
    records:vec4u,
}
@group(0) @binding(0) var<storage,read> binds:array<Vertex>;
@group(0) @binding(1) var<storage,read> palette:array<mat4x4f>;
@group(0) @binding(2) var<storage,read_write> motion:array<Motion>;
@group(0) @binding(3) var<storage,read> triangles:array<vec4u>;
@group(0) @binding(4) var<storage,read_write> bounds:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> steps:array<u32>;
@group(0) @binding(6) var<uniform> config:Config;

@compute @workgroup_size(128)
fn deform(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=arrayLength(&binds){return;}
    let at=config.counts.x+i;
    let v=binds[i];
    let a=palette[v.joints.x]*v.rest;
    let b=palette[v.joints.y]*v.rest;
    let c=palette[v.joints.z]*v.rest;
    let d=palette[v.joints.w]*v.rest;
    let p=(v.weights.x*a+v.weights.y*b)+(v.weights.z*c+v.weights.w*d);
    motion[at].a=motion[at].b;
    motion[at].b=vec4f(p.xyz,0.);
}

fn span(a:vec3f,b:vec3f,c:vec3f)->f32{
    let d=max(a,max(b,c))-min(a,min(b,c));
    return max(d.x,max(d.y,d.z));
}

@compute @workgroup_size(128)
fn measure(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=config.counts.z{return;}
    let f=triangles[gid.x].xyz+vec3u(config.counts.y);
    let a=motion[f.x];let b=motion[f.y];let c=motion[f.z];
    if max(max(a.a.w,a.b.w),max(max(b.a.w,b.b.w),max(c.a.w,c.b.w)))==3. {
        atomicMax(&bounds[0],0xffffffffu); return;
    }
    if a.b.w==2. {return;}
    let size=max(span(a.a.xyz,b.a.xyz,c.a.xyz),span(a.b.xyz,b.b.xyz,c.b.xyz));
    let delta=max(distance(a.a.xyz,a.b.xyz),max(distance(b.a.xyz,b.b.xyz),distance(c.a.xyz,c.b.xyz)));
    // IEEE bits are ordered as unsigned integers for nonnegative distances.
    atomicMax(&bounds[0],bitcast<u32>(size));
    atomicMax(&bounds[1],bitcast<u32>(delta));
}

@compute @workgroup_size(128)
fn update_steps(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=config.records.y{return;}
    let base=gid.x*config.records.x;
    let bits=atomicLoad(&bounds[0]);
    if bits==0xffffffffu {steps[base+15u]=bitcast<u32>(-1.);return;}
    let width=bitcast<f32>(bits);
    let travel=bitcast<f32>(atomicLoad(&bounds[1]));
    // Step.distances.x = contact thickness, distances.w = pitch, time.z = band.
    let band=bitcast<f32>(steps[base+18u])+travel/f32(config.counts.w);
    steps[base+15u]=bitcast<u32>(1.001*(width+2.*band));
    steps[base+18u]=bitcast<u32>(band);
}
