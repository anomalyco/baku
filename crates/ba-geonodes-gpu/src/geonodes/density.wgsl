@group(0) @binding(0) var<storage,read> p:array<vec4f>;
@group(0) @binding(1) var<storage,read> tris:array<vec4u>;
@group(0) @binding(2) var<storage,read_write> offsets:array<u32>;

// 48-bit LCG, split into 16-bit limbs for portable WGSL without shaderInt64.
fn initial(h:u32)->vec3u{return vec3u(0x330eu,h&65535u,h>>16u);}
fn draw(state:ptr<function,vec3u>)->f32{
    let r=*state;
    let x=r.x*0xe66du+11u;
    let y=r.y*0xe66du+(x>>16u);
    let carry=r.x*0xdeecu+(y&65535u);
    let z=r.z*0xe66du+r.y*0xdeecu+r.x*5u+(carry>>16u)+(y>>16u);
    *state=vec3u(x,carry,z)&vec3u(65535u);
    return f32(((z&65535u)<<15u)|((carry&65535u)>>1u))/2147483648.;
}
