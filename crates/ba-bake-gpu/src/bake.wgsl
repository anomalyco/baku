// Structure layout mirrors geometry.rs. One workgroup per nonempty UV bin.
struct Low { p:vec4f, n:vec4f, t:vec4f, cage:vec4f }
struct High { p:vec4f, n:vec4f, color:vec4f }
struct Node { lo:vec3f, index:u32, hi:vec3f, count:u32 }
struct Params {
    size:u32, aa:u32, rays:u32, flags:u32,
    limit:f32, back:f32, bias:f32, scale:f32,
    start:u32, end:u32, stride:u32, format:u32,
    maps:array<vec4u,3>,
}
@group(0) @binding(0) var<uniform> cfg:Params;
@group(0) @binding(1) var<storage,read> low:array<Low>;
@group(0) @binding(2) var<storage,read> high:array<High>;
@group(0) @binding(3) var<storage,read> nodes:array<Node>;
@group(0) @binding(4) var<storage,read> bins:array<u32>;
@group(0) @binding(5) var<storage,read> tiles:array<u32>;
@group(0) @binding(6) var<storage,read_write> pixels:array<u32>;
@group(0) @binding(7) var<storage,read_write> seeds:array<u32>;

const NONE = 0xffffffffu;
fn unit(v:vec3f, fallback:vec3f)->vec3f {
    return select(fallback,normalize(v),dot(v,v)>1e-20);
}
struct Hit { face:u32, dist:f32, bary:vec3f }
fn trace(o:vec3f, d:vec3f, limit:f32, skip:u32, any_hit:bool)->Hit {
    let inv=1.0/select(d,vec3f(1e-30),abs(d)<vec3f(1e-30));
    var hit=Hit(NONE,limit,vec3f(0));
    var j=0u;
    while j<arrayLength(&nodes) {
        let node=nodes[j];
        let x=(node.lo-o-cfg.bias)*inv;
        let y=(node.hi-o+cfg.bias)*inv;
        let lo=min(x,y);
        let hi=max(x,y);
        let intersects=max(max(lo.x,lo.y),max(lo.z,0.))<=min(min(hi.x,hi.y),min(hi.z,hit.dist));
        j++;
        if !intersects {
            if node.count==0u {j=node.index;}
            continue;
        }
        for(var i=node.index;i<node.index+node.count;i++) {
            if i==skip {continue;}
            let a=high[i*3u].p.xyz;
            let e=high[i*3u+1u].p.xyz-a;
            let f=high[i*3u+2u].p.xyz-a;
            let p=cross(d,f);
            let det=dot(e,p);
            if abs(det)<1e-30 {continue;}
            let r=o-a;
            let u=dot(r,p)/det;
            let q=cross(r,e);
            let v=dot(d,q)/det;
            if min(min(u,v),1.-u-v)< -0.000002 {continue;}
            let t=dot(f,q)/det;
            if t>=0. && t<=hit.dist {
                // A conservative sample on a silhouette can also lie on
                // the back wall. Prefer the front face for coincident hits.
                if hit.face!=NONE && hit.dist-t<=cfg.bias && dot(d,high[i*3u].n.xyz)>0. {continue;}
                hit=Hit(i,t,vec3f(1.-u-v,u,v));
                if any_hit {return hit;}
            }
        }
    }
    return hit;
}

fn edge(a:vec2f,b:vec2f)->f32 {return a.x*b.y-a.y*b.x;}
fn uv(i:u32)->vec2f {return vec2f(low[i].p.w,low[i].n.w);}
fn locate(tile:u32,p:vec2f,conservative:bool)->Hit {
    for(var k=bins[tile];k<bins[tile+1u];k++) {
        let i=bins[k]*3u;
        let a=uv(i)-p;
        let b=uv(i+1u)-p;
        let c=uv(i+2u)-p;
        let area=edge(b-a,c-a);
        if area==0. {continue;}
        let w=vec3f(edge(b,c),edge(c,a),edge(a,b))*sign(area);
        if all(w>=vec3f(0)) {return Hit(i,0.,w/abs(area));}
        if conservative {
            // Triangle-box separating axes: x, y and the three edge normals.
            if any(min(a,min(b,c))>=vec2f(.5)) || any(max(a,max(b,c))<=vec2f(-.5)) {continue;}
            let r=.5*vec3f(dot(abs(b-c),vec2f(1)),dot(abs(c-a),vec2f(1)),dot(abs(a-b),vec2f(1)));
            if all(w>=-r) {
                let inside=max(w,vec3f(0));
                return Hit(i,0.,inside/dot(inside,vec3f(1)));
            }
        }
    }
    return Hit(NONE,0.,vec3f(0));
}
fn offset(i:u32)->vec2f {
    if cfg.aa==1u {return vec2f(.5);}
    if cfg.aa==2u {return select(vec2f(.25,.75),vec2f(.75,.25),i==1u);}
    return array<vec2f,4>(vec2f(.375,.125),vec2f(.875,.375),vec2f(.125,.625),vec2f(.625,.875))[i];
}
fn tangent(v:vec3f,t:vec3f,b:vec3f,n:vec3f)->vec3f {
    return vec3f(dot(v,t),dot(v,b),dot(v,n));
}
fn random(id:u32)->f32 {
    var x=id*747796405u+2891336453u;
    x=((x>>((x>>28u)+4u))^x)*277803737u;
    return f32((x>>22u)^x)*2.3283064365386963e-10;
}
struct Values {
    normal:vec3f, obj:vec3f, ao:f32, bent:vec3f, curve:f32, thick:f32, height:f32, id:u32, color:vec3f,
}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) lane:vec3u){
    let work=cfg.start+group.x+group.y*1024u;
    if work>=cfg.end {return;}
    let tile=tiles[work];
    let cols=(cfg.size+7u)/8u;
    let coord=vec2u(tile%cols,tile/cols)*8u+lane.xy;
    if any(coord>=vec2u(cfg.size)) {return;}
    let id=coord.y*cfg.size+coord.x;
    var sum:Values;
    var count=0.;
    var covered=false;
    for(var sample=0u;sample<=cfg.aa;sample++) {
        let fallback=sample==cfg.aa;
        if fallback && covered {break;}
        let pos=vec2f(coord)+select(offset(min(sample,3u)),vec2f(.5),fallback);
        let loc=locate(tile,pos,fallback);
        if loc.face==NONE {continue;}
        covered=true;
        let a=low[loc.face];
        let b=low[loc.face+1u];
        let c=low[loc.face+2u];
        let w=loc.bary;
        let p=a.p.xyz*w.x+b.p.xyz*w.y+c.p.xyz*w.z;
        let n=unit(a.n.xyz*w.x+b.n.xyz*w.y+c.n.xyz*w.z,a.n.xyz);
        let t0=a.t.xyz*w.x+b.t.xyz*w.y+c.t.xyz*w.z;
        let fallback_axis=select(vec3f(1,0,0),vec3f(0,1,0),abs(n.x)>.9);
        let t=unit(t0-n*dot(t0,n),normalize(cross(fallback_axis,n)));
        let bitan=cross(n,t)*select(1.,-1.,a.t.w<0.)*select(1.,-1.,(cfg.flags&2u)!=0u);
        var h=Hit(u32(a.cage.w),0.,w);
        var height=0.;
        if (cfg.flags&1u)==0u {
            let delta=a.cage.xyz*w.x+b.cage.xyz*w.y+c.cage.xyz*w.z;
            let forward=length(delta);
            let axis=unit(delta,n);
            h=trace(p+delta+axis*cfg.bias,-axis,forward+cfg.back+cfg.bias,NONE,false);
            if h.face==NONE {continue;}
            height=forward+cfg.bias-h.dist;
        }
        let x=high[h.face*3u];
        let y=high[h.face*3u+1u];
        let z=high[h.face*3u+2u];
        let q=x.p.xyz*h.bary.x+y.p.xyz*h.bary.y+z.p.xyz*h.bary.z;
        let ns=x.n*h.bary.x+y.n*h.bary.y+z.n*h.bary.z;
        let hn=unit(ns.xyz,n);
        sum.normal+=tangent(hn,t,bitan,n);
        sum.obj+=hn;
        sum.curve+=ns.w;
        sum.height+=height;
        sum.color+=x.color.xyz*h.bary.x+y.color.xyz*h.bary.y+z.color.xyz*h.bary.z;
        if count==0. {sum.id=u32(x.p.w);}
        if (cfg.flags&4u)!=0u {
            let helper=select(vec3f(0,0,1),vec3f(0,1,0),abs(hn.z)>.99);
            let u=normalize(cross(helper,hn));
            let v=cross(hn,u);
            let rotation=random(id+sample*13579u);
            var open=0.;
            var bent=vec3f(0);
            for(var ray=0u;ray<cfg.rays;ray++) {
                let r=(f32(ray)+.5)/f32(cfg.rays);
                let phi=6.28318530718*fract(rotation+f32(ray)*.61803398875);
                let d=hn*sqrt(1.-r)+(u*cos(phi)+v*sin(phi))*sqrt(r);
                if trace(q+hn*cfg.bias,d,cfg.limit,h.face,true).face==NONE {
                    open+=1.;
                    bent+=d;
                }
            }
            // Fast reciprocal division can round 47 / 47 below one on Metal.
            sum.ao+=select(open/f32(cfg.rays),1.,open==f32(cfg.rays));
            sum.bent+=tangent(unit(bent,hn),t,bitan,n);
        }
        if (cfg.flags&8u)!=0u {
            let back=trace(q-hn*cfg.bias,-hn,cfg.limit,h.face,false);
            if back.face!=NONE {sum.thick+=min(1.,(back.dist+cfg.bias)/cfg.limit);}
        }
        count+=1.;
    }
    if count==0. {return;}
    seeds[id]=id+1u;
    var dst=((work-cfg.start)*64u+lane.y*8u+lane.x)*cfg.stride;
    for(var i=0u;i<9u;i++) {
        let channel=cfg.maps[i/4u][i%4u];
        if channel==NONE {break;}
        var value=vec3f(0);
        switch channel {
            case 0u: {value=unit(sum.normal,vec3f(0,0,1))*.5+.5;}
            case 1u: {value=unit(sum.obj,vec3f(0,0,1))*.5+.5;}
            case 2u: {value=vec3f(sum.ao/count);}
            case 3u: {value=unit(sum.bent,vec3f(0,0,1))*.5+.5;}
            case 4u: {value=vec3f(sum.curve/count);}
            case 5u: {value=vec3f(sum.thick/count);}
            case 6u: {let height=sum.height/count;value=vec3f(select(.5+.5*height/cfg.scale,height,cfg.format==2u));}
            case 7u: {value=vec3f(vec3u(sum.id,sum.id>>8u,sum.id>>16u)&vec3u(255u))/255.;}
            default: {value=sum.color/count;}
        }
        if cfg.format==0u {
            let rgb=vec3u(clamp(value,vec3f(0),vec3f(1))*255.+.5);
            pixels[dst]=rgb.x|(rgb.y<<8u)|(rgb.z<<16u);
            dst++;
            continue;
        }
        pixels[dst]=bitcast<u32>(value.x);
        pixels[dst+1u]=bitcast<u32>(value.y);
        pixels[dst+2u]=bitcast<u32>(value.z);
        dst+=3u;
    }
}
