// Exact bounded distance transform. A horizontal jump doubles the interval
// of known nearest seeds. Minimize across those rows for the final Euclidean
// answer; plain two-dimensional jump flooding can lose Voronoi sites.
struct Step { size:u32, radius:u32, jump:u32, unused:u32 }
@group(0) @binding(0) var<uniform> cfg:Step;
@group(0) @binding(1) var<storage,read> src:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
fn distance2(p:vec2i,seed:u32)->u32 {
    if seed==0u {return 0xffffffffu;}
    let i=seed-1u;
    let d=p-vec2i(vec2u(i%cfg.size,i/cfg.size));
    return u32(dot(d,d));
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=vec2u(cfg.size)) {return;}
    let at=id.x+id.y*cfg.size;
    let p=vec2i(id.xy);
    var best=src[at];
    var dist=distance2(p,best);
    if dist==0u {dst[at]=best;return;}
    let vertical=cfg.jump==0u;
    let axis=select(vec2i(i32(cfg.jump),0),vec2i(0,1),vertical);
    let r=select(1,i32(cfg.radius),vertical);
    for(var k= -r;k<=r;k++){
        let q=p+axis*k;
        if k==0 || any(q<vec2i(0)) || any(q>=vec2i(i32(cfg.size))) {continue;}
        let s=src[u32(q.x)+u32(q.y)*cfg.size];
        let d=distance2(p,s);
        if d<dist || (d==dist && s<best) {best=s;dist=d;}
    }
    dst[at]=select(0u,best,dist<=cfg.radius*cfg.radius);
}
