// One workgroup owns 8³ cells. Re-evaluating the 9³ halo with identical integer
// coordinates avoids cross-page synchronization and missing neighbor reads.
struct Params {
    split:u32, end:u32, op:u32, cap_start:u32,
    radius:f32, dual:u32, count:u32, width:u32,
    cap_split:u32, cap_end:u32, pad:vec2u,
}
struct Node { lo:vec3f, index:u32, hi:vec3f, count:u32 }
struct Tri { a:vec3f, face:u32, b:vec3f, source:u32, c:vec3f, pad:u32 }
struct Cell { p:vec3f, flags:u32 }
@group(0) @binding(0) var<uniform> cfg:Params;
@group(0) @binding(1) var<storage,read> nodes:array<Node>;
@group(0) @binding(2) var<storage,read> faces:array<Tri>;
@group(0) @binding(3) var<storage,read> bricks:array<vec4i>;
struct Output { count:atomic<u32>, cells:array<Cell> }
@group(0) @binding(4) var<storage,read_write> output:Output;
var<workgroup> prefix:array<u32,64>;
var<workgroup> allocation:u32;
var<workgroup> dominance:array<f32,729>;
var<workgroup> field:array<vec4f,729>;

fn segment(p:vec3f,a:vec3f,b:vec3f)->vec3f{
    let ab=b-a;
    return p-a-ab*clamp(dot(p-a,ab)/dot(ab,ab),0.,1.);
}
fn closest(p:vec3f,t:Tri,n:vec3f)->vec3f{
    let ab=t.b-t.a;
    let ac=t.c-t.a;
    let v=dot(cross(p-t.a,ac),n);
    let w=dot(cross(ab,p-t.a),n);
    if v>=0. && w>=0. && v+w<=dot(n,n) {return n*(dot(p-t.a,n)/dot(n,n));}
    let a=segment(p,t.a,t.b);
    let b=segment(p,t.b,t.c);
    let c=segment(p,t.c,t.a);
    let d=select(b,a,dot(a,a)<dot(b,b));
    return select(c,d,dot(d,d)<dot(c,c));
}
fn angle(a:vec3f,b:vec3f,c:vec3f)->f32{
    let x=length(a);
    let y=length(b);
    let z=length(c);
    return atan2(dot(a,cross(b,c)),x*y*z+dot(a,b)*z+dot(b,c)*x+dot(c,a)*y);
}
// +X ray, half-open edge ownership in the YZ projection. Use signed counts,
// not parity, so overlapping shells with the same orientation stay solid.
fn owns(a:vec2f,b:vec2f,s:f32)->bool{
    let area=(a.x*b.y-a.y*b.x)*s;
    let d=(b-a)*s;
    return area>0. || (area==0. && (d.y>0. || (d.y==0. && d.x<0.)));
}
fn ray_count(a:vec3f,b:vec3f,c:vec3f,n:vec3f)->f32{
    let s=sign(n.x);
    if n.x!=0. && dot(n,a)*s>0. && owns(a.yz,b.yz,s) && owns(b.yz,c.yz,s) && owns(c.yz,a.yz,s) {return s;}
    return 0.;
}
fn sdf(p:vec3f,start:u32,end:u32,first:u32,last:u32)->vec4f{
    var i=start;
    var winding=0.;
    let band=1.01+cfg.radius;
    var best=band*band;
    var normal=vec3f(0.,0.,1.);
    while i<end {
        let node=nodes[i];
        i++;
        let d=p-clamp(p,node.lo,node.hi);
        let near=dot(d,d)<=best;
        let ray=node.hi.x>=p.x && all(p.yz>=node.lo.yz) && all(p.yz<=node.hi.yz);
        if !near && !ray {
            if node.count==0u {i=node.index;}
            continue;
        }
        for(var j=node.index;j<node.index+node.count;j++){
            let t=faces[j];
            let n=cross(t.b-t.a,t.c-t.a);
            if near {
                let r=closest(p,t,n);
                let ds=dot(r,r);
                if ds<best {best=ds;normal=normalize(n);}
            }
            let a=t.a-p;
            let b=t.b-p;
            let c=t.c-p;
            if ray {winding+=ray_count(a,b,c,n);}
        }
    }
    for(var k=first;k<last;k++){
        let cap=faces[k];
        let n=cross(cap.b-cap.a,cap.c-cap.a);
        if dot(n,n)>0. {
            let a=cap.a-p;
            let b=cap.b-p;
            let c=cap.c-p;
            winding+=ray_count(a,b,c,n)-angle(a,b,c)/6.283185307;
        }
    }
    let inside=abs(winding)>0.5;
    return vec4f(normal,select(1.,-1.,inside)*sqrt(best));
}
fn sample_at(p:vec3f,id:u32)->vec4f{
    let a=sdf(p,0u,cfg.split,cfg.cap_start,cfg.cap_split);
    if cfg.op==0u{return a;}
    var b=sdf(p,cfg.split,cfg.end,cfg.cap_split,cfg.cap_end);
    let lower=cfg.op==1u || cfg.op==4u;
    if cfg.op==2u || cfg.op==5u {b=-b;}
    dominance[id]=select(b.w-a.w,a.w-b.w,lower);
    var r=select(b,a,select(a.w>=b.w,a.w<=b.w,lower));
    if cfg.op>=4u && cfg.radius>0. {
        let h=max(0.,1.-abs(a.w-b.w)/cfg.radius);
        r.w+=select(1.,-1.,lower)*h*h*cfg.radius*0.25;
        let blend=mix(r.xyz,select(a.xyz,b.xyz,all(r.xyz==a.xyz)),0.5*h);
        if dot(blend,blend)>1e-10 {r=vec4f(normalize(blend),r.w);}
    }
    return r;
}

fn lattice(c:vec3u)->u32 {return c.x+c.y*9u+c.z*81u;}
fn cell_pos(c:vec3u)->Cell{
    let start=lattice(c);
    let inside=field[start].w<0.;
    var flags=select(0u,8u,inside);
    var mass=vec3f(0.);
    var count=0.;
    var m=mat3x3f();
    var rhs=vec3f(0.);
    for(var k=0u;k<3u;k++){
        let axis=vec3u(1u<<k & 1u,(1u<<k)>>1u & 1u,(1u<<k)>>2u);
        for(var q=0u;q<4u;q++){
            let delta=axis.yzx*(q&1u)+axis.zxy*(q>>1u);
            let a=field[start+lattice(delta)];
            let b=field[start+lattice(delta+axis)];
            if (a.w<0.)==(b.w<0.) {continue;}
            let t=a.w/(a.w-b.w);
            if q==0u {
                flags|=1u<<k;
                if cfg.op!=0u && mix(dominance[start],dominance[start+lattice(axis)],t)>0. {flags|=16u<<k;}
            }
            let p=vec3f(delta)+t*vec3f(axis);
            let n=select(b.xyz,a.xyz,t<=0.5);
            m+=mat3x3f(n*n.x,n*n.y,n*n.z);
            rhs+=n*dot(n,p);
            mass+=p;
            count+=1.;
        }
    }
    if count==0. {return Cell(vec3f(0.),0u);}
    mass/=count;
    var x=mass;
    if cfg.dual!=0u {
        // Tikhonov regularization towards the local mass point keeps planar
        // cells well-conditioned without introducing a global-origin bias.
        let lambda=count*0.001;
        m[0].x+=lambda;
        m[1].y+=lambda;
        m[2].z+=lambda;
        rhs+=lambda*mass;
        let a=cross(m[1],m[2]);
        let b=cross(m[2],m[0]);
        let d=cross(m[0],m[1]);
        x=vec3f(dot(a,rhs),dot(b,rhs),dot(d,rhs))/dot(m[0],a);
    }
    return Cell(clamp(x,vec3f(0.002),vec3f(0.998)),flags|128u);
}
@compute @workgroup_size(64)
fn extract(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let page=group.y*cfg.width+group.x;
    if page>=cfg.count {return;}
    let base=bricks[page].xyz;
    for(var i=lane;i<729u;i+=64u){
        let xyz=vec3i(i32(i%9u),i32(i/9u%9u),i32(i/81u));
        field[i]=sample_at(vec3f(base+xyz),i);
    }
    workgroupBarrier();
    // Compact active cells with a 64-lane inclusive scan, one global
    // allocation per brick. No subgroups, spin waits or grid barriers.
    var local:array<Cell,8>;
    var n=0u;
    for(var i=lane;i<512u;i+=64u){
        let xyz=vec3u(i%8u,i/8u%8u,i/64u);
        let cell=cell_pos(xyz);
        if cell.flags!=0u {
            let id=page*512u+i;
            local[n]=Cell(cell.p,(id<<7u)|(cell.flags&127u));
            n++;
        }
    }
    prefix[lane]=n;
    workgroupBarrier();
    for(var stride=1u;stride<64u;stride*=2u){
        var prev=0u;
        if lane>=stride {prev=prefix[lane-stride];}
        workgroupBarrier();
        prefix[lane]+=prev;
        workgroupBarrier();
    }
    if lane==63u {allocation=atomicAdd(&output.count,prefix[lane]);}
    workgroupBarrier();
    let first=allocation+prefix[lane]-n;
    for(var j=0u;j<n;j++){
        if first+j<arrayLength(&output.cells){output.cells[first+j]=local[j];}
    }
}
