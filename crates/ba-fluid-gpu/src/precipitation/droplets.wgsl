// Sphere BLAS input: packed min/max coordinates followed by the xyzw table
// consumed by Cycles, where w is radius (Streak.head.w stores a diameter).
struct Streak { head:vec4f, tail:vec4f, motion:vec4f }
@group(0) @binding(0) var<storage,read> source:array<Streak>;
@group(0) @binding(1) var<storage,read_write> target_data:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    let count=arrayLength(&target_data)/10u;
    if i>=count {return;}
    let p=source[i].head;
    let r=p.w*0.5;
    let offset=6u*count+4u*i;
    for(var j=0u;j<3u;j++) {
        target_data[6u*i+j]=p[j]-r;
        target_data[6u*i+3u+j]=p[j]+r;
        target_data[offset+j]=p[j];
    }
    target_data[offset+3u]=r;
}
