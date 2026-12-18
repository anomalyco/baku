// V1 external mesh: packed float3, local uint3, octahedral packed_normal.
@group(0) @binding(0) var<storage,read> snapshot:array<vec4f>;
@group(0) @binding(1) var<storage,read> incident:array<u32>;
@group(0) @binding(2) var<storage,read> indices:array<u32>;
@group(0) @binding(3) var<storage,read_write> words:array<u32>;
@group(0) @binding(4) var<storage,read_write> invalid:atomic<u32>;

fn oct(v:vec3f)->u32 {
    var p=v.xy/(abs(v.x)+abs(v.y)+abs(v.z)+1e-6);
    if v.z<0. {p=(vec2f(1.)-abs(p.yx))*select(vec2f(1.),vec2f(-1.),p<vec2f(0.));}
    let q=vec2u(clamp(p*32767.5+32768.,vec2f(0.),vec2f(65535.)));
    return q.x | (q.y<<16u);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    let n=arrayLength(&snapshot);
    let size=arrayLength(&indices);
    if 3u*i<size {
        let k=3u*(n+i);
        words[k]=indices[3u*i];
        words[k+1u]=indices[3u*i+1u];
        words[k+2u]=indices[3u*i+2u];
    }
    if i>=n {return;}
    let p=snapshot[i];
    if p.w!=0. || !all(abs(p.xyz)<vec3f(1e7)) {atomicOr(&invalid,1u);}
    for(var k=0u;k<3u;k++) {words[3u*i+k]=bitcast<u32>(p[k]);}
    var sum=vec3f(0.);
    for(var t=incident[i];t<incident[i+1u];t+=2u) {
        let a=snapshot[incident[t]].xyz-p.xyz;
        let b=snapshot[incident[t+1u]].xyz-p.xyz;
        let c=cross(a,b);
        if length(c)>1e-20 {sum+=normalize(c)*atan2(length(c),dot(a,b));}
    }
    if length(sum)<1e-20 {sum=vec3f(0.,0.,1.);}
    words[3u*n+size+i]=oct(normalize(sum));
}
