// 501 x 501 vertices, two consistently wound triangles per square.
// V1 export: packed xyz, local uint3 indices, octahedral +Z normals.
@group(0) @binding(0) var<storage,read_write> words:array<u32>;
const n=501u*501u;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    if (i>=n) {return;}
    let x=i%501u;
    let y=i/501u;
    words[3u*i]=bitcast<u32>((f32(x)-250.)/128.);
    words[3u*i+1u]=bitcast<u32>((f32(y)-250.)/128.);
    words[3u*i+2u]=0u;
    words[3u*n+1500000u+i]=0x80008000u;
    if (x<500u && y<500u) {
        let k=3u*n+6u*(y*500u+x);
        words[k]=i;
        words[k+1u]=i+1u;
        words[k+2u]=i+502u;
        words[k+3u]=i+502u;
        words[k+4u]=i+501u;
        words[k+5u]=i;
    }
}
