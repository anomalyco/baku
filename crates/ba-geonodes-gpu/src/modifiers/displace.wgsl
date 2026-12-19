@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read> normals: array<vec4f>;
@group(0) @binding(2) var<storage, read> uvs: array<vec2f>;
@group(0) @binding(3) var<storage, read> params: array<vec4f>;
@group(0) @binding(4) var<storage, read> pixels: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<vec4f>;

fn height(p:vec3f, uv:vec2f)->f32{
    let q=params[0];
    switch u32(q.x) {
        case 0u: {return noise3d(p*q.y,u32(q.z),q.w);}
        case 1u: {return voronoi3d(p*q.y);}
        case 2u: {return 0.5 + 0.5*sin(p.x*q.y+q.z*sin(p.y*q.y)+q.w);}
        default: {
            let size=vec2u(q.yz);
            let xy=saturate(uv)*vec2f(size-vec2u(1));
            let a=vec2u(xy);
            let b=min(a+vec2u(1),size-vec2u(1));
            let t=fract(xy);
            let i=a.y*size.x;
            let j=b.y*size.x;
            return mix(mix(pixels[i+a.x],pixels[i+b.x],t.x),mix(pixels[j+a.x],pixels[j+b.x],t.x),t.y);
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=arrayLength(&positions){return;}
    let p=positions[i].xyz;
    let q=params[1];
    let dir=array<vec3f,4>(normals[i].xyz,vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
    output[i]=vec4f(p+dir[u32(q.z)]*(q.x*(height(p,uvs[i])-q.y)),1);
}
