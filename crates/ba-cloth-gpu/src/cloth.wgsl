// State uses vec4 strides on all backends. Each colored projection has
// exclusive ownership of its vertices. Contacts read a frozen snapshot.
struct Step {
    gravity: vec4f, // .w = dt
    wind: vec4f, // .w = velocity decay
    air: vec4f, // drag, lift, friction, speed cap
    distances: vec4f, // outer, self, pin compliance, collider cell
    time: vec4f, // current and previous fraction, collider band, unused
    counts: vec4u, // cloth count, collider face count, hash mask, sweep
    batch: vec4u, // offset, length
}
struct Particle { p: vec4f, prev: vec4f, vel: vec4f }
struct Motion { a: vec4f, b: vec4f }
struct Constraint { ids: vec4u, data: vec4f }
@group(0) @binding(0) var<uniform> u: Step;
@group(0) @binding(1) var<storage,read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage,read_write> rules: array<Constraint>;
@group(0) @binding(3) var<storage,read> motion: array<Motion>;
@group(0) @binding(4) var<storage,read> incident: array<u32>;
@group(0) @binding(5) var<storage,read> faces: array<vec4u>;
@group(0) @binding(6) var<storage,read_write> grid: array<atomic<u32>>;
@group(0) @binding(7) var<storage,read_write> snap: array<vec4f>;

fn cap(v:vec3f, limit:f32)->vec3f {
    return v * min(1.,limit*inverseSqrt(max(dot(v,v),1e-24)));
}
fn unit(v:vec3f)->vec3f {return v*inverseSqrt(max(dot(v,v),1e-24));}
fn anchor(i:u32,t:f32)->vec3f {return select(mix(motion[i].a.xyz,motion[i].b.xyz,t),motion[i].b.xyz,t==1.);}
fn body(i:u32,t:f32)->vec3f {return anchor(u.counts.x+i,t);}
fn put(i:u32,v:vec3f){particles[i].p=vec4f(v,particles[i].p.w);}
@compute @workgroup_size(128)
fn predict(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let p=particles[i].p;
    particles[i].prev=p;
    let goal=anchor(i,u.time.x);
    if p.w==0. {put(i,goal);return;}
    let dt=u.gravity.w;
    let vel=particles[i].vel.xyz;
    let rel=u.wind.xyz-vel;
    var force=vec3f(0.);
    for(var k=incident[i];k<incident[i+1u];k+=2u){
        let area=cross(snap[incident[k]].xyz-p.xyz,snap[incident[k+1u]].xyz-p.xyz);
        let normal=unit(area);
        let vn=dot(rel,normal);
        // Half air density * one third of the triangle's area.
        force+=0.102*length(area)*abs(vn)*(u.air.x*rel+u.air.y*(vn*normal-rel));
    }
    let v=vel*u.wind.w+dt*u.gravity.xyz+cap(dt*p.w*force,length(rel));
    let pin=motion[i].a.w;
    let weight=p.w*dt*dt*pin;
    let blend=weight/max(weight+u.distances.z*(1.-pin),1e-20);
    var predicted=mix(p.xyz+dt*cap(v,u.air.w),goal,blend);
    let tether=incident[u.counts.x]+2u*i;
    let fixed=incident[tether];
    if fixed!=0xffffffffu {
        let origin=anchor(fixed,u.time.x);
        predicted=origin+cap(predicted-origin,bitcast<f32>(incident[tether+1u]));
    }
    put(i,predicted);
}
fn multiplier(i:u32,c:f32,w:f32)->f32 {
    let alpha=rules[i].data.y/(u.gravity.w*u.gravity.w);
    let prior=select(rules[i].data.z,0.,u.counts.w==0u);
    let dl=(-c-alpha*prior)/max(w+alpha,1e-20);
    rules[i].data.z=prior+dl;
    return dl;
}
@compute @workgroup_size(128)
fn distance_rule(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.batch.y {return;}
    let i=gid.x+u.batch.x;
    let ids=rules[i].ids;
    let a=particles[ids.x].p;
    let b=particles[ids.y].p;
    let d=a.xyz-b.xyz;
    let len=length(d);
    if len<1e-9 || a.w+b.w==0. {rules[i].data.z=0.;return;}
    let delta=d*(multiplier(i,len-rules[i].data.x,a.w+b.w)/len);
    put(ids.x,a.xyz+a.w*delta);
    put(ids.y,b.xyz-b.w*delta);
}
@compute @workgroup_size(128)
fn hinge(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.batch.y {return;}
    let i=gid.x+u.batch.x;
    let ids=rules[i].ids;
    let a=particles[ids.x].p;
    let b=particles[ids.y].p;
    let c=particles[ids.z].p;
    let d=particles[ids.w].p;
    let edge=b.xyz-a.xyz;
    let l=cross(edge,c.xyz-a.xyz);
    let r=cross(d.xyz-a.xyz,edge);
    let e2=dot(edge,edge);
    if min(dot(l,l),dot(r,r))<1e-22 || e2<1e-16 {rules[i].data.z=0.;return;}
    let len=sqrt(e2);
    let angle=atan2(dot(edge/len,cross(l,r)),dot(l,r));
    var err=angle-rules[i].data.x;
    err-=6.283185307*round(err*0.159154943);
    let gc=-len*l/dot(l,l);
    let gd=-len*r/dot(r,r);
    let gb=-(dot(c.xyz-a.xyz,edge)*gc+dot(d.xyz-a.xyz,edge)*gd)/e2;
    let ga=-gb-gc-gd;
    let w=a.w*dot(ga,ga)+b.w*dot(gb,gb)+c.w*dot(gc,gc)+d.w*dot(gd,gd);
    if w==0. {return;}
    let dl=multiplier(i,err,w);
    put(ids.x,a.xyz+a.w*dl*ga);
    put(ids.y,b.xyz+b.w*dl*gb);
    put(ids.z,c.xyz+c.w*dl*gc);
    put(ids.w,d.xyz+d.w*dl*gd);
}

// Zero terminates a chain. Scatter order is arbitrary; reductions below
// choose one closest feature with a stable integer tie-break, never a sum.
fn hash(cell:vec3i)->u32 {
    let v=vec3u(cell)*vec3u(73856093u,19349663u,83492791u);
    return (v.x^v.y^v.z)&u.counts.z;
}
fn self_cell(p:vec3f)->vec3i {return vec3i(floor(p/(2.*u.distances.y)));}
fn body_cell(p:vec3f)->vec3i {return vec3i(floor(p/u.distances.w));}
fn link(idx:u32)->u32 {return 2u*(u.counts.z+1u)+idx;}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i<u.counts.x {
        let p=particles[i].p;
        snap[i]=p;
        if u.distances.y>0. {
            let head=atomicExchange(&grid[hash(self_cell(p.xyz))],i+1u);
            atomicStore(&grid[link(i)],head);
        }
    }
    if i>=u.counts.y {return;}
    let f=faces[i];
    let a=body(f.x,u.time.x);
    let b=body(f.y,u.time.x);
    let c=body(f.z,u.time.x);
    let lo=body_cell(min(a,min(b,c))-vec3f(u.time.z));
    let hi=body_cell(max(a,max(b,c))+vec3f(u.time.z));
    // CPU bounds max component span + twice the contact band by one cell.
    for(var k=0u;k<8u;k++){
        let cell=lo+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
        if any(cell>hi){continue;}
        let slot=i*8u+k;
        let head=atomicExchange(&grid[1u+u.counts.z+hash(cell)],slot+1u);
        atomicStore(&grid[link(u.counts.x+slot)],head);
    }
}
fn adjacent(i:u32,j:u32)->bool {
    for(var k=incident[i];k<incident[i+1u];k++){
        if incident[k]==j {return true;}
    }
    return false;
}
fn slip(rel:vec3f,normal:vec3f,depth:f32)->vec3f{
    let tangent=rel-normal*dot(rel,normal);
    let limit=u.air.z*depth;
    return select(cap(tangent,0.8*limit),tangent,length(tangent)<=limit);
}
// Closest point in barycentric coordinates, including edges and corners.
fn closest(p:vec3f,a:vec3f,b:vec3f,c:vec3f)->vec3f{
    let ab=b-a;let ac=c-a;
    let s=dot(ab,p-a);let t=dot(ac,p-a);
    if s<=0. && t<=0. {return vec3f(1.,0.,0.);}
    let h=dot(ab,p-b);let j=dot(ac,p-b);
    if h>=0. && j<=h {return vec3f(0.,1.,0.);}
    let z=s*j-h*t;
    if z<=0. && s>=0. && h<=0. {let v=s/max(s-h,1e-24);return vec3f(1.-v,v,0.);}
    let m=dot(ab,p-c);let n=dot(ac,p-c);
    if n>=0. && m<=n {return vec3f(0.,0.,1.);}
    let y=m*t-s*n;
    if y<=0. && t>=0. && n<=0. {let v=t/max(t-n,1e-24);return vec3f(1.-v,0.,v);}
    let x=h*n-m*j;
    if x<=0. && j>=h && m>=n {
        let v=(j-h)/max(j-h+m-n,1e-24);
        return vec3f(0.,1.-v,v);
    }
    return vec3f(x,y,z)/max(x+y+z,1e-30);
}
// Examine each candidate vertex and its incident triangles. A face reached
// through multiple corners has a fixed CSR tie-break; no atomics on positions.
// This is a discrete local search, not edge-edge CCD.
fn repel(i:u32,p:vec3f,prev:vec3f)->vec3f{
    let cell=self_cell(p);
    let radius=u.distances.y;
    var best=radius*radius;
    var hit=0xffffffffu;
    var normal=vec3f(0.);
    var surface=vec3f(0.);
    var share=0.;
    for(var k=0;k<27;k++){
        let search=cell+vec3i(k%3,(k/3)%3,k/9)-vec3i(1);
        var next=atomicLoad(&grid[hash(search)]);
        while next!=0u {
            let j=next-1u;
            next=atomicLoad(&grid[link(j)]);
            if j==i {continue;}
            let a=snap[j];
            if any(self_cell(a.xyz)!=search) || adjacent(i,j) {continue;}
            let diff=p-a.xyz;
            let d2=dot(diff,diff);
            if d2<best || (d2==best && j<hit){
                best=d2;hit=j;
                normal=select(unit(diff),vec3f(0.,0.,select(-1.,1.,i<j)),best<1e-20);
                surface=a.xyz-particles[j].prev.xyz;
                share=snap[i].w/(snap[i].w+a.w);
            }
            for(var t=incident[j];t<incident[j+1u];t+=2u){
                let b=incident[t];
                let c=incident[t+1u];
                let y=snap[b];
                let z=snap[c];
                if any(p<min(a.xyz,min(y.xyz,z.xyz))-vec3f(radius)) ||
                   any(p>max(a.xyz,max(y.xyz,z.xyz))+vec3f(radius)) {continue;}
                let w=closest(p,a.xyz,y.xyz,z.xyz);
                let delta=p-(w.x*a.xyz+w.y*y.xyz+w.z*z.xyz);
                let dist=dot(delta,delta);
                let id=t+u.counts.x;
                if dist>best || (dist==best && id>=hit) || adjacent(i,b) || adjacent(i,c) {continue;}
                let n=cross(y.xyz-a.xyz,z.xyz-a.xyz);
                if dot(n,n)<1e-22 {continue;}
                let prior=w.x*particles[j].prev.xyz+w.y*particles[b].prev.xyz+w.z*particles[c].prev.xyz;
                best=dist;hit=id;
                normal=select(unit(delta),unit(n)*select(-1.,1.,dot(prev-prior,n)>=0.),dist<1e-18);
                surface=(p-delta)-prior;
                let inv=dot(w*w,vec3f(a.w,y.w,z.w));
                share=snap[i].w/(snap[i].w+inv);
            }
        }
    }
    let depth=radius-sqrt(best);
    return p+share*(normal*depth-slip((p-prev)-surface,normal,depth));
}
fn contact(p:vec3f,prev:vec3f)->vec3f{
    var best=u.time.z*u.time.z;
    var hit=0xffffffffu;
    var bary=vec3f(0.);
    var diff=vec3f(0.);
    var normal=vec3f(0.);
    var next=atomicLoad(&grid[1u+u.counts.z+hash(body_cell(p))]);
    while next!=0u {
        let slot=next-1u;
        next=atomicLoad(&grid[link(u.counts.x+slot)]);
        let j=slot/8u;
        let f=faces[j];
        let a=body(f.x,u.time.x);let b=body(f.y,u.time.x);let c=body(f.z,u.time.x);
        let n=cross(b-a,c-a);
        if dot(n,n)<1e-22 {continue;}
        let w=closest(p,a,b,c);
        let d=p-(a*w.x+b*w.y+c*w.z);
        let d2=dot(d,d);
        if d2<best || (d2==best && j<hit) {
            best=d2;hit=j;bary=w;diff=d;normal=unit(n);
        }
    }
    if hit==0xffffffffu {return p;}
    let f=faces[hit];
    let old=bary.x*body(f.x,u.time.y)+bary.y*body(f.y,u.time.y)+bary.z*body(f.z,u.time.y);
    let sign_d=select(-1.,1.,dot(diff,normal)>=0.);
    let depth=u.distances.x-sign_d*sqrt(best);
    if depth<=0. {return p;}
    let dir=select(sign_d*unit(diff),normal,best<1e-16);
    return p+dir*depth-slip(diff-(prev-old),dir,depth);
}
@compute @workgroup_size(128)
fn resolve(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let prev=particles[i].prev.xyz;
    var p=snap[i].xyz;
    if snap[i].w>0. {
        if u.distances.y>0. {p=repel(i,p,prev);}
        if u.counts.y>0u {p=contact(p,prev);}
    }
    let valid=all(abs(p)<vec3f(1e7));
    p=select(prev,p,valid);
    let v=cap((p-prev)/u.gravity.w,u.air.w);
    particles[i].vel=vec4f(v,select(1.,particles[i].vel.w,valid));
    put(i,p);
}
@compute @workgroup_size(128)
fn freeze(@builtin(global_invocation_id) gid:vec3u){
    if gid.x<u.counts.x {snap[gid.x]=particles[gid.x].p;}
}
