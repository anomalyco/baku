@group(0) @binding(0) var<storage,read_write> words:array<u32>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3u) {
    // 500 * rows vertices and 998 * (rows-1) triangles.
    let rows=(arrayLength(&words)+2994u)/4994u;
    let n=500u*rows;
    let i=id.x;
    if (i>=n) {return;}
    let x=i%500u;
    let y=i/500u;
    words[3u*i]=bitcast<u32>(f32(x)/128.-2.);
    words[3u*i+1u]=bitcast<u32>(f32(y)/32.-1.);
    words[3u*i+2u]=0u;
    words[3u*n+2994u*(rows-1u)+i]=0x80008000u;
    if (x<499u && y+1u<rows) {
        let k=3u*n+6u*(y*499u+x);
        words[k]=i;
        words[k+1u]=i+1u;
        words[k+2u]=i+501u;
        words[k+3u]=i+501u;
        words[k+4u]=i+500u;
        words[k+5u]=i;
    }
}
