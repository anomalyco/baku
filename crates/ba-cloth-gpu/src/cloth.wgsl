// State uses vec4 strides on all backends. Each colored projection has
// exclusive ownership of its vertices. Contacts read a frozen snapshot.
struct Step {
    gravity: vec4f, // .w = dt
    wind: vec4f, // .w = velocity decay
    air: vec4f, // drag, lift, friction, speed cap
    distances: vec4f, // outer, self, pin compliance, collider cell
    time: vec4f, // current and previous fraction, collider band, yielding fit
    follow: vec4f, // share of the decay relative to the moving targets, 1 = add their speed
    counts: vec4u, // cloth count, collider face count, hash mask, sweep
    batch: vec4u, // offset, length, embedded vertex count (zero for cloth)
}
struct Particle { p: vec4f, prev: vec4f, vel: vec4f }
struct Motion { a: vec4f, b: vec4f }
@group(0) @binding(0) var<uniform> u: Step;
@group(0) @binding(1) var<storage,read_write> particles: array<Particle>;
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
    // From the ends of the frame, so that a target at rest has no speed at all.
    let carried=(motion[i].b.xyz-motion[i].a.xyz)*((u.time.x-u.time.y)/dt);
    var vel=particles[i].vel.xyz;
    if u.follow.y>0. {vel+=carried;}
    if u.time.w>0. {
        // Symmetric one-ring dashpots damp relative motion, leaving
        // translation unchanged. Frozen inverse masses, common pair
        // degree and opposite impulses conserve free-pair momentum.
        var viscous=vec3f(0.);
        for(var t=incident[i];t<incident[i+1u];t++){
            let j=incident[t];
            let degree=max(incident[i+1u]-incident[i],incident[j+1u]-incident[j]);
            let share=select(p.w/(p.w+snap[j].w),0.5,snap[j].w==0.);
            viscous+=share*(particles[j].vel.xyz-vel)/f32(degree);
        }
        vel+=(1.-exp(-630.*dt))*viscous;
    }
    let rel=u.wind.xyz-vel;
    var force=vec3f(0.);
    if u.batch.z==0u {
        for(var k=incident[i];k<incident[i+1u];k+=2u){
            let area=cross(snap[incident[k]].xyz-p.xyz,snap[incident[k+1u]].xyz-p.xyz);
            let normal=unit(area);
            let vn=dot(rel,normal);
            // Half air density * one third of the triangle's area.
            force+=0.102*length(area)*abs(vn)*(u.air.x*rel+u.air.y*(vn*normal-rel));
        }
    }
    var v=vel*u.wind.w+dt*u.gravity.xyz+cap(dt*p.w*force,length(rel));
    // Kept out of the sum above: it would round differently even at zero.
    if u.follow.x>0. {v+=u.follow.x*(1.-u.wind.w)*carried;}
    let pin=motion[i].a.w;
    let weight=p.w*dt*dt*pin;
    let blend=weight/max(weight+u.distances.z*(1.-pin),1e-20);
    let inertial=p.xyz+dt*cap(v,u.air.w);
    var predicted=inertial+cap(blend*(goal-inertial),select(1e6,0.000125,u.time.w>0.));
    if u.batch.z!=0u {put(i,predicted);return;}
    let tether=incident[u.counts.x]+2u*i;
    let fixed=incident[tether];
    if fixed!=0xffffffffu && u.time.w==0. {
        let origin=anchor(fixed,u.time.x);
        predicted=origin+cap(predicted-origin,bitcast<f32>(incident[tether+1u]));
    }
    put(i,predicted);
}
// Zero terminates a chain. Scatter order is arbitrary; reductions below
// choose one closest feature with a stable integer tie-break, never a sum.
fn hash(cell:vec3i)->u32 {
    let v=vec3u(cell)*vec3u(73856093u,19349663u,83492791u);
    return (v.x^v.y^v.z)&u.counts.z;
}
fn self_cell(p:vec3f)->vec3i {return vec3i(floor(p/(2.*u.distances.y)));}
// Keep dense triangles in tight cells and expand
// the query instead. A full recovery band on every small triangle makes
// bucket occupancy depend on the single fastest collider in the scene.
fn body_cell(p:vec3f,tier:u32)->vec3i {
    let fine=max(0.016,1.001*u.time.z);
    return vec3i(floor(p/select(min(fine,u.distances.w),u.distances.w,tier==2u)));
}
fn link(idx:u32)->u32 {return 3u*(u.counts.z+1u)+idx;}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i<u.counts.x && u.batch.z==0u {
        let p=particles[i].p;
        snap[i]=p;
        if u.distances.y>0. {
            let head=atomicExchange(&grid[hash(self_cell(p.xyz))],i+1u);
            atomicStore(&grid[link(i)],head);
        }
    }
    if i>=u.counts.y {return;}
    let f=faces[i];
    if motion[u.counts.x+f.x].b.w==2. || u.distances.w<0. {return;}
    let a=body(f.x,u.time.x);
    let b=body(f.y,u.time.x);
    let c=body(f.z,u.time.x);
    let first=min(a,min(b,c));
    let last=max(a,max(b,c));
    // Large outliers must not set the pitch for every face in the scene.
    var tier=1u;
    var lo=body_cell(first,tier);
    var hi=body_cell(last,tier);
    if any(hi-lo>vec3i(1)) {
        tier=2u;
        lo=body_cell(first-vec3f(u.time.z),tier);
        hi=body_cell(last+vec3f(u.time.z),tier);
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
fn material(i:u32)->u32 {return incident[u.counts.x]+2u*u.counts.x+4u*i;}
fn rest(i:u32)->vec3f{
    let k=material(i);
    return bitcast<vec3f>(vec3u(incident[k],incident[k+1u],incident[k+2u]));
}
fn clearance(i:u32,j:u32,q:vec3f)->f32{
    let radius=u.distances.y;
    if incident[material(i)+3u]!=incident[material(j)+3u] {return radius;}
    return min(radius,0.9*distance(rest(i),q));
}
// Work in displacements over dt. The normal impulse cancels only
// approach speed in the moving surface frame. Positional repair isn't
// momentum and cannot increase the Coulomb impulse.
fn impact(i:u32,surface:vec3f,normal:vec3f,share:f32){
    let d=particles[i].vel;
    let rel=d.xyz-surface;
    let approach=max(0.,-dot(rel,normal));
    let impulse=normal*approach-slip(rel,normal,approach);
    particles[i].vel=vec4f(d.xyz+share*impulse,d.w);
}
// Examine each candidate vertex and its incident triangles. A face reached
// through multiple corners has a fixed CSR tie-break; no atomics on positions.
// This is a discrete local search, not edge-edge CCD.
fn repel(i:u32,p:vec3f,prev:vec3f)->vec3f{
    let cell=self_cell(p);
    let radius=u.distances.y;
    let limit=arrayLength(&particles);
    var depth=0.;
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
            if probes>limit {particles[i].vel.w=2.;return p;}
            let j=next-1u;
            next=atomicLoad(&grid[link(j)]);
            if j==i {continue;}
            let a=snap[j];
            if any(self_cell(a.xyz)!=search) || adjacent(i,j) {continue;}
            let diff=p-a.xyz;
            let d2=dot(diff,diff);
            if d2<radius*radius {
                let overlap=clearance(i,j,rest(j))-sqrt(d2);
                if overlap>depth || (overlap==depth && j<hit){
                    depth=overlap;hit=j;
                    normal=select(unit(diff),vec3f(0.,0.,select(-1.,1.,i<j)),d2<1e-20);
                    surface=a.xyz-particles[j].prev.xyz;
                    share=snap[i].w/(snap[i].w+a.w);
                }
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
                if dist>=radius*radius || adjacent(i,b) || adjacent(i,c) {continue;}
                let q=w.x*rest(j)+w.y*rest(b)+w.z*rest(c);
                let overlap=clearance(i,j,q)-sqrt(dist);
                if overlap<depth || (overlap==depth && id>=hit) {continue;}
                let n=cross(y.xyz-a.xyz,z.xyz-a.xyz);
                if dot(n,n)<1e-22 {continue;}
                let prior=w.x*particles[j].prev.xyz+w.y*particles[b].prev.xyz+w.z*particles[c].prev.xyz;
                depth=overlap;hit=id;
                normal=select(unit(delta),unit(n)*select(-1.,1.,dot(prev-prior,n)>=0.),dist<1e-18);
                surface=(p-delta)-prior;
                let inv=dot(w*w,vec3f(a.w,y.w,z.w));
                share=snap[i].w/(snap[i].w+inv);
            }
        }
    }
    if depth<=0. {return p;}
    impact(i,surface,normal,share);
    return p+share*(normal*depth-slip((p-prev)-surface,normal,depth));
}
fn contact(i:u32,p:vec3f,prev:vec3f)->vec3f{
    let limit=8u*arrayLength(&faces);
    let history=planes[i];
    planes[i]=vec4f(0.);
    var best=u.time.z*u.time.z;
    var hit=0xffffffffu;
    var bary=vec3f(0.);
    var diff=vec3f(0.);
    var normal=vec3f(0.);
    // Reduce each class separately: deciding whether to recover an
    // overlap before finding the nearest face misclassifies silhouettes.
    var closedBest=best;
    var closedHit=hit;
    var closedBary=bary;
    var closedDiff=diff;
    var closedNormal=normal;
    var bestBin=0xffffffffu;
    var alignment=0.;
    for(var tier=1u;tier<=2u;tier++) {
        // At most three cells per axis: fine pitch >= query radius.
        // Coarse faces already carry the full band.
        let radius=vec3f(select(0.,u.time.z,tier==1u));
        let lo=body_cell(p-radius,tier);
        let size=body_cell(p+radius,tier)-lo+vec3i(1);
        for(var k=0;k<size.x*size.y*size.z;k++){
            let cell=lo+vec3i(k%size.x,(k/size.x)%size.y,k/(size.x*size.y));
            var next=atomicLoad(&grid[tier*(1u+u.counts.z)+hash(cell)]);
            // Refuse overfull buckets instead of silently ignoring triangles.
            var probes=0u;
            while next!=0u {
                probes++;
                if probes>limit {particles[i].vel.w=2.;return p;}
                let slot=next-1u;
                next=atomicLoad(&grid[link(u.counts.x+slot)]);
                let j=slot/8u;
                let f=faces[j];
                let a=body(f.x,u.time.x);let b=body(f.y,u.time.x);let c=body(f.z,u.time.x);
                let winding=select(1.,-1.,motion[u.counts.x+f.x].b.w<0.);
                let n=winding*cross(b-a,c-a);
                if dot(n,n)<1e-22 {continue;}
                // Hash alias and far-corner rejection before the triangle feature test.
                let delta=max(min(a,min(b,c))-p,p-max(a,max(b,c)));
                if any(delta>vec3f(u.time.z)){continue;}
                let w=closest(p,a,b,c);
                let d=p-(a*w.x+b*w.y+c*w.z);
                let d2=dot(d,d);
                if d2>=u.time.z*u.time.z {continue;}
                if f.w!=0u && u.time.w>0. {
                    // Bucket sub-micron ties before choosing the best aligned
                    // face of a ridge. A pairwise epsilon is order dependent.
                    let bin=bitcast<u32>(d2)>>4u;
                    let facing=dot(d,unit(n));
                    let score=abs(facing);
                    if bin<bestBin || (bin==bestBin && (score>alignment || (score==alignment && j<closedHit))) {
                        bestBin=bin;alignment=score;
                        closedBest=d2;closedHit=j;closedBary=w;closedDiff=d;closedNormal=unit(n);
                    }
                    continue;
                }
                if d2<best || (d2==best && j<hit) {
                    // Compare both endpoints in the moving triangle's frame.
                    if dot(d,n)<0. {
                        let oa=body(f.x,u.time.y);let ob=body(f.y,u.time.y);let oc=body(f.z,u.time.y);
                        let old_normal=winding*unit(cross(ob-oa,oc-oa));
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
    }
    // In a gap too narrow for two margins the body takes priority.
    let twoMargins=2.*u.distances.x;
    if closedHit!=0xffffffffu && (closedBest<best || dot(closedDiff,closedNormal)<0. ||
        closedBest<twoMargins*twoMargins) {
        best=closedBest;hit=closedHit;bary=closedBary;diff=closedDiff;normal=closedNormal;
    }
    if hit==0xffffffffu {return p;}
    let f=faces[hit];
    let old=bary.x*body(f.x,u.time.y)+bary.y*body(f.y,u.time.y)+bary.z*body(f.z,u.time.y);
    let sign_d=select(-1.,1.,dot(diff,normal)>=0.);
    let depth=u.distances.x-sign_d*sqrt(best);
    let axis=select(sign_d*unit(diff),normal,best<1e-14);
    planes[i]=vec4f(axis,dot(axis,p-diff)+u.distances.x);
    if depth<=0. {return p;}
    let load=select(depth,min(depth,u.distances.x),u.time.w>0.);
    let correction=axis*depth-slip(diff-(prev-old),axis,load);
    if u.batch.z!=0u {return p+correction;}
    let surface=(p-diff)-old;
    if u.time.w==0. || planes[u.counts.x+i].w==0. {
        impact(i,surface,axis,1.);
    }
    if u.time.w>0. {
        planes[u.counts.x+i]=vec4f(surface,1.);
        planes[2u*u.counts.x+i]=vec4f(axis,0.);
    }
    return p+correction;
}
@compute @workgroup_size(128)
fn resolve(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let prev=particles[i].prev.xyz;
    var p=snap[i].xyz;
    // Clear the impact once per substep. Plane refreshes can return a
    // positive gap after rounding and must not erase an earlier hit.
    if u.time.w>0. {planes[u.counts.x+i]=vec4f(0.);}
    // Capture the physical XPBD displacement before geometric repairs.
    particles[i].vel=vec4f(p-prev,particles[i].vel.w);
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
@compute @workgroup_size(128)
fn finish(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x {return;}
    let prev=particles[i].prev.xyz;
    var p=particles[i].p.xyz;
    if u.batch.z!=0u && u.counts.y>0u && particles[i].p.w>0. {
        p=contact(i,p,prev);
    }
    let valid=all(abs(p)<vec3f(1e7)) && u.distances.w>=0.;
    p=select(prev,p,valid);
    var delta=select(particles[i].vel.xyz,p-prev,u.batch.z!=0u);
    if u.time.w>0. {
        // Strain can turn or arrest motion, but cannot create kinetic
        // energy in the frame of the surface (or prescribed support).
        let wall=planes[u.counts.x+i];
        let support=select(vec3f(0.),anchor(i,u.time.x)-anchor(i,u.time.y),motion[i].a.w>0.);
        let frame=select(support,wall.xyz,wall.w>0.);
        var rel=cap((p-prev)-frame,length(delta-frame));
        if wall.w>0. {
            let axis=planes[2u*u.counts.x+i].xyz;
            let vn=dot(axis,rel);
            rel+=axis*(clamp(vn,0.,max(0.,dot(axis,delta-frame)))-vn);
        }
        delta=frame+rel;
    }
    let v=cap(delta/u.gravity.w,u.air.w);
    particles[i].vel=vec4f(v,select(1.,particles[i].vel.w,valid));
    if u.batch.z!=0u && particles[i].vel.w!=0. {
        atomicMax(&grid[0],u32(particles[i].vel.w));
    }
    if u.batch.z==0u {snap[i]=vec4f(p,particles[i].vel.w);}
    put(i,p);
}
@compute @workgroup_size(128)
fn freeze(@builtin(global_invocation_id) gid:vec3u){
    if gid.x<u.counts.x {snap[gid.x]=particles[gid.x].p;}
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

// Restart at every contact refresh. Never extrapolate across the
// supporting plane or by more than a fraction of the contact margin.
@compute @workgroup_size(128)
fn accelerate(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.counts.x{return;}
    let p=particles[i].p;
    let tangent=p.xyz-snap[i].xyz;
    put(i,project(i,p.xyz+cap(0.72*tangent,0.25*u.distances.x)));
    snap[i]=p;
}
