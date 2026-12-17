// One-time admission check. Only a scalar reduction crosses to the host.
struct Motion { a:vec4f, b:vec4f }
@group(0) @binding(0) var<storage,read> motion:array<Motion>;
@group(0) @binding(1) var<storage,read> expected:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> worst:atomic<u32>;
@compute @workgroup_size(128)
fn verify(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=arrayLength(&motion) {return;}
    let p=motion[id.x].b;
    let delta=distance(p.xyz,expected[id.x].xyz);
    atomicMax(&worst,select(bitcast<u32>(delta),0xffffffffu,p.w>1.));
}
