// Geometry stays local through the last modifier. Reset both endpoints on
// activation so an invisible interval never produces a spurious sweep.
struct Motion { a:vec4f, b:vec4f }
struct Transform { world:mat4x4f, flags:vec4f }
@group(0) @binding(0) var<storage,read> positions:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> motion:array<Motion>;
@group(0) @binding(2) var<uniform> transform:Transform;
@compute @workgroup_size(128)
fn world_motion(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    if i>=arrayLength(&motion) {return;}
    if transform.flags.x==2. {
        let inactive=vec4f(0.,0.,0.,2.);
        motion[i]=Motion(inactive,inactive);
        return;
    }
    let p=transform.world*vec4f(positions[i].xyz,1.);
    let valid=all(abs(p.xyz)<=vec3f(1e6));
    // w: -1 mirrored, 1 normal, 2 disabled, 3 invalid. Legacy motion uses 0.
    let next=vec4f(select(vec3f(0.),p.xyz,valid),select(3.,transform.flags.x,valid));
    let last=motion[i].b;
    motion[i].a=select(last,next,last.w==0. || last.w==2. || last.w*next.w<0.);
    motion[i].b=next;
}
