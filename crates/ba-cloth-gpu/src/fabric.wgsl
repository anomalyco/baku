struct Constraint { ids: vec4u, fit:vec4f, data: vec4f }
@group(0) @binding(2) var<storage,read_write> rules: array<Constraint>;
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
