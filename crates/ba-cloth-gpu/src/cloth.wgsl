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
struct Constraint { ids: vec4u, fit:vec4f, data: vec4f }
@group(0) @binding(0) var<uniform> u: Step;
@group(0) @binding(1) var<storage,read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage,read_write> rules: array<Constraint>;
@group(0) @binding(3) var<storage,read> motion: array<Motion>;
@group(0) @binding(4) var<storage,read> incident: array<u32>;
@group(0) @binding(5) var<storage,read> faces: array<vec4u>;
@group(0) @binding(6) var<storage,read_write> grid: array<atomic<u32>>;
@group(0) @binding(8) var<storage,read_write> planes: array<vec4f>;
@group(0) @binding(7) var<storage,read_write> snap: array<vec4f>;

fn cap(v:vec3f, limit:f32)->vec3f {
    return v * min(1.,limit*inverseSqrt(max(dot(v,v),1e-24)));
}
fn unit(v:vec3f)->vec3f {return v*inverseSqrt(max(dot(v,v),1e-24));}
fn anchor(i:u32,t:f32)->vec3f {return select(mix(motion[i].a.xyz,motion[i].b.xyz,t),motion[i].b.xyz,t==1.);}
fn body(i:u32,t:f32)->vec3f {return anchor(u.counts.x+i,t);}
fn put(i:u32,v:vec3f){
    // Keep sub-micron rounding noise from feeding back through the long
    // projection loop. Do not quantize prescribed hard pins.
    let stable=round(v*1048576.)*(1./1048576.);
    particles[i].p=vec4f(select(v,stable,u.time.w>0.),particles[i].p.w);
}
@compute @workgroup_size(128)
fn predict(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let p=particles[i].p;
    particles[i].prev=p;
    let goal=anchor(i,u.time.x);
    if p.w==0. {
        if u.time.w==0. {put(i,goal);return;}
        let advected=p.xyz+(goal-anchor(i,u.time.y));
        let lag=goal-advected;
        let limit=0.00005+0.0012*smoothstep(0.047,0.097,length(lag));
        put(i,advected+cap(lag,limit));
        return;
    }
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
    let inertial=p.xyz+dt*cap(v,u.air.w);
    var predicted=inertial+cap(blend*(goal-inertial),select(1e6,0.000125,u.time.w>0.));
    let tether=incident[u.counts.x]+2u*i;
    let fixed=incident[tether];
    if fixed!=0xffffffffu && u.time.w==0. {
        let origin=anchor(fixed,u.time.x);
        predicted=origin+cap(predicted-origin,bitcast<f32>(incident[tether+1u]));
    }
    put(i,predicted);
}
fn multiplier(i:u32,c:f32,w:f32,compliance:f32)->f32 {
    let alpha=compliance/(u.gravity.w*u.gravity.w);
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
    let delta=d*(multiplier(i,len-rules[i].data.x,a.w+b.w,rules[i].data.y)/len);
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
    let dl=multiplier(i,err,w,rules[i].data.y);
    put(ids.x,a.xyz+a.w*dl*ga);
    put(ids.y,b.xyz+b.w*dl*gb);
    put(ids.z,c.xyz+c.w*dl*gc);
    put(ids.w,d.xyz+d.w*dl*gd);
}

// The angular gradient is ill-conditioned at folded, nearly flat
// triangles. On a yielding fit use the norm of the rest stencil instead.
@compute @workgroup_size(128)
fn curvature(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.batch.y {return;}
    let i=gid.x+u.batch.x;
    let ids=rules[i].ids;
    let a=particles[ids.x].p;
    let b=particles[ids.y].p;
    let c=particles[ids.z].p;
    let d=particles[ids.w].p;
    let fit=rules[i].fit;
    let w=vec4f(-1.-fit.x,fit.x,fit.y,1.-fit.y);
    let delta=w.y*(b.xyz-a.xyz)+w.z*(c.xyz-a.xyz)+w.w*(d.xyz-a.xyz);
    let len=length(delta);
    let denom=dot(vec4f(a.w,b.w,c.w,d.w),w*w);
    if len<1e-9 || denom==0. {rules[i].data.z=0.;return;}
    let change=(multiplier(i,len-fit.w,denom,fit.z)/len)*delta;
    put(ids.x,a.xyz+(a.w*w.x)*change);
    put(ids.y,b.xyz+(b.w*w.y)*change);
    put(ids.z,c.xyz+(c.w*w.z)*change);
    put(ids.w,d.xyz+(d.w*w.w)*change);
}

// Zero terminates a chain. Scatter order is arbitrary; reductions below
// choose one closest feature with a stable integer tie-break, never a sum.
fn hash(cell:vec3i)->u32 {
    let v=vec3u(cell)*vec3u(73856093u,19349663u,83492791u);
    return (v.x^v.y^v.z)&u.counts.z;
}
fn self_cell(p:vec3f)->vec3i {return vec3i(floor(p/(2.*u.distances.y)));}
fn body_cell(p:vec3f,tier:u32)->vec3i {
    let fine=min(u.distances.w,0.016+2.*u.time.z);
    return vec3i(floor(p/select(fine,u.distances.w,tier==2u)));
}
fn link(idx:u32)->u32 {return 3u*(u.counts.z+1u)+idx;}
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
    let first=min(a,min(b,c))-vec3f(u.time.z);
    let last=max(a,max(b,c))+vec3f(u.time.z);
    // Large outliers must not set the pitch for every face in the scene.
    var tier=1u;
    var lo=body_cell(first,tier);
    var hi=body_cell(last,tier);
    if any(hi-lo>vec3i(1)) {
        tier=2u;
        lo=body_cell(first,tier);
        hi=body_cell(last,tier);
    }
    // CPU bounds max component span + twice the contact band by one cell.
    for(var k=0u;k<8u;k++){
        let cell=lo+vec3i(i32(k&1u),i32((k>>1u)&1u),i32(k>>2u));
        if any(cell>hi){continue;}
        let slot=i*8u+k;
        let head=atomicExchange(&grid[tier*(1u+u.counts.z)+hash(cell)],slot+1u);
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
        var probes=0u;
        while next!=0u {
            probes++;
            if probes>2048u {particles[i].vel.w=2.;return p;}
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
fn contact(i:u32,p:vec3f,prev:vec3f)->vec3f{
    let history=planes[i];
    planes[i]=vec4f(0.);
    var best=u.time.z*u.time.z;
    var hit=0xffffffffu;
    var bary=vec3f(0.);
    var diff=vec3f(0.);
    var normal=vec3f(0.);
    for(var tier=1u;tier<=2u;tier++) {
        var next=atomicLoad(&grid[tier*(1u+u.counts.z)+hash(body_cell(p,tier))]);
        // Refuse overfull buckets instead of silently ignoring triangles.
        var probes=0u;
        while next!=0u {
            probes++;
            if probes>8192u {particles[i].vel.w=2.;return p;}
            let slot=next-1u;
            next=atomicLoad(&grid[link(u.counts.x+slot)]);
            let j=slot/8u;
            let f=faces[j];
            let a=body(f.x,u.time.x);let b=body(f.y,u.time.x);let c=body(f.z,u.time.x);
            let n=cross(b-a,c-a);
            if dot(n,n)<1e-22 {continue;}
            // Hash alias and far-corner rejection before the triangle feature test.
            let delta=max(min(a,min(b,c))-p,p-max(a,max(b,c)));
            if any(delta>vec3f(u.time.z)){continue;}
            let w=closest(p,a,b,c);
            let d=p-(a*w.x+b*w.y+c*w.z);
            let d2=dot(d,d);
            if d2<best || (d2==best && j<hit) {
                // Compare both endpoints in the moving triangle's frame.
                if dot(d,n)<0. {
                    let oa=body(f.x,u.time.y);let ob=body(f.y,u.time.y);let oc=body(f.z,u.time.y);
                    let old_normal=unit(cross(ob-oa,oc-oa));
                    let old_height=dot(prev-oa,old_normal);
                    if old_height< -0.0001 && dot(history.xyz,old_normal)<0.7 {continue;}
                    let t=clamp(old_height/max(old_height-dot(d,unit(n)),1e-9),0.,1.);
                    let crossing=mix(prev,p,t);
                    let x=mix(oa,a,t);let y=mix(ob,b,t);let z=mix(oc,c,t);
                    let coord=closest(crossing,x,y,z);
                    if length(crossing-(x*coord.x+y*coord.y+z*coord.z))>u.distances.x{continue;}
                }
                best=d2;hit=j;bary=w;diff=d;normal=unit(n);
            }
        }
    }
    if hit==0xffffffffu {return p;}
    let f=faces[hit];
    let old=bary.x*body(f.x,u.time.y)+bary.y*body(f.y,u.time.y)+bary.z*body(f.z,u.time.y);
    let sign_d=select(-1.,1.,dot(diff,normal)>=0.);
    let depth=u.distances.x-sign_d*sqrt(best);
    let axis=select(sign_d*unit(diff),normal,best<1e-14);
    planes[i]=vec4f(axis,dot(axis,p-diff)+u.distances.x*0.80);
    if depth<=0. {return p;}
    let dir=axis;
    let correction=dir*depth-slip(diff-(prev-old),dir,depth);
    return p+cap(correction,0.8*u.distances.x);
}
@compute @workgroup_size(128)
fn resolve(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let prev=particles[i].prev.xyz;
    var p=snap[i].xyz;
    if snap[i].w>0. && u.distances.y>0. {p=repel(i,p,prev);}
    if snap[i].w>0. || u.time.w>0. {
        if u.counts.y>0u {p=contact(i,p,prev);}
    }
    put(i,p);
}

fn project(i:u32,p:vec3f)->vec3f{
    let plane=planes[i];
    return p+plane.xyz*max(0.,plane.w-dot(plane.xyz,p));
}
// Unilateral envelope. The endpoints have equal mobility even across a
// kinematic seam; otherwise two prescribed targets can make it infeasible.
@compute @workgroup_size(128)
fn strain(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.batch.y {return;}
    let rule=rules[gid.x+u.batch.x];
    let a=particles[rule.ids.x].p.xyz;
    let b=particles[rule.ids.y].p.xyz;
    let d=b-a;
    let limit=rule.data.x*1.037;
    if dot(d,d)>limit*limit {
        let offset=d*(0.5*(1.-limit*inverseSqrt(dot(d,d))));
        put(rule.ids.x,project(rule.ids.x,a+offset));
        put(rule.ids.y,project(rule.ids.y,b-offset));
    }
}

@compute @workgroup_size(128)
fn finish(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let prev=particles[i].prev.xyz;
    var p=particles[i].p.xyz;
    let valid=all(abs(p)<vec3f(1e7));
    p=select(prev,p,valid);
    var v=cap((p-prev)/u.gravity.w,u.air.w);
    // Do not turn the frame-end fit residual into a one-substep impulse.
    if u.time.w>0. {
        let support=(anchor(i,u.time.x)-anchor(i,u.time.y))/u.gravity.w;
        v=cap(support+cap(v-support,0.60),u.air.w);
    }
    particles[i].vel=vec4f(v,select(1.,particles[i].vel.w,valid));
    snap[i]=vec4f(p,particles[i].vel.w);
    put(i,p);
}
@compute @workgroup_size(128)
fn freeze(@builtin(global_invocation_id) gid:vec3u){
    if gid.x<u.counts.x {snap[gid.x]=particles[gid.x].p;}
}

@compute @workgroup_size(128)
fn accelerate(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x{return;}
    let p=particles[i].p;
    var candidate=p.xyz+cap(0.975*(p.xyz-snap[i].xyz),0.002);
    if p.w==0. {
        // A weak proximal term shares the residual over neighboring pins.
        let delta=anchor(i,u.time.x)-candidate;
        candidate+=0.00055*(delta-cap(delta,0.078));
    }
    put(i,project(i,candidate));
    snap[i]=p;
}

@compute @workgroup_size(128)
fn refresh(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x{return;}
    let p=particles[i].p.xyz;
    _=contact(i,p,particles[i].prev.xyz);
    let v=project(i,p);
    put(i,v);
    snap[i]=vec4f(v,particles[i].p.w);
}
@compute @workgroup_size(128)
fn polish(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.batch.y {return;}
    let rule=rules[gid.x+u.batch.x];
    let a=particles[rule.ids.x].p.xyz;
    let b=particles[rule.ids.y].p.xyz;
    let d=b-a;
    let limit=rule.data.x*1.042;
    if dot(d,d)>limit*limit {
        let offset=d*(0.75*(1.-limit*inverseSqrt(dot(d,d))));
        put(rule.ids.x,a+offset);
        put(rule.ids.y,b-offset);
    }
}
