// Macklin & Müller (2021). Fourth lanes hold XPBD compliances
// divided by dt² and the hydrostatic offset.
struct Tet {
    ids: vec4u,
    b0: vec4f, b1: vec4f, b2: vec4f,
    lambda: vec4f,
    fibres: array<vec4f,2>,
}
@group(0) @binding(2) var<storage,read_write> tets: array<Tet>;

fn cofactor(f:mat3x3f)->mat3x3f {
    return mat3x3f(cross(f[1],f[2]),cross(f[2],f[0]),cross(f[0],f[1]));
}
fn inner(a:mat3x3f,b:mat3x3f)->f32 {
    return dot(a[0],b[0])+dot(a[1],b[1])+dot(a[2],b[2]);
}
fn gradients(g:mat3x3f)->mat4x3f {
    return mat4x3f(-g[0]-g[1]-g[2],g[0],g[1],g[2]);
}
fn weighted(a:mat4x3f,b:mat4x3f,w:vec4f)->f32 {
    return dot(w,vec4f(dot(a[0],b[0]),dot(a[1],b[1]),dot(a[2],b[2]),dot(a[3],b[3])));
}
fn maybe_project(i:u32,p:vec3f,has_colliders:bool)->vec3f {
    if has_colliders { return project(i,p); }
    return p;
}
// Repair is geometric, not a physical impulse. Moving both endpoints
// keeps the speed cap from launching a fully crushed free body.
fn recover(i:u32,x:vec3f){
    if particles[i].p.w==0. {return;}
    let p=project(i,x);
    particles[i].prev+=vec4f(p-particles[i].p.xyz,0.);
    put(i,p);
}
@compute @workgroup_size(128)
fn tetra(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.batch.y {return;}
    let i=u.batch.x+gid.x;
    let ids=tets[i].ids;
    let a=particles[ids.x].p;
    let b=particles[ids.y].p;
    let c=particles[ids.z].p;
    let d=particles[ids.w].p;
    let w=vec4f(a.w,b.w,c.w,d.w);
    if all(w==vec4f(0.)){return;}
    let b0=tets[i].b0;
    let b1=tets[i].b1;
    let b2=tets[i].b2;
    let inv=mat3x3f(b0.xyz,b1.xyz,b2.xyz);
    let inv_t=transpose(inv);
    let f=mat3x3f(b.xyz-a.xyz,c.xyz-a.xyz,d.xyz-a.xyz)*inv;
    let cof=cofactor(f);
    let j=dot(f[0],cof[0]);
    let h=gradients(cof*inv_t);
    // At rank one or zero no determinant gradient exists. Choose the
    // original orientation about the current centroid to break symmetry.
    if inner(cof,cof)<1e-10 {
        let rest=transpose(cofactor(inv))*(1./determinant(inv));
        let origin=(a.xyz+b.xyz+c.xyz+d.xyz-rest[0]-rest[1]-rest[2])*0.25;
        if a.w>0. {recover(ids.x,origin);}
        if b.w>0. {recover(ids.y,origin+rest[0]);}
        if c.w>0. {recover(ids.z,origin+rest[1]);}
        if d.w>0. {recover(ids.w,origin+rest[2]);}
        tets[i].lambda=vec4f(0.);
        return;
    }
    // A mirrored element can be stationary for isotropic descent.
    // Reflect its most mobile altitude through the opposite face. J is
    // affine along that displacement. Preserve the free center of mass.
    if j<0. {
        let scores=w*vec4f(dot(h[0],h[0]),dot(h[1],h[1]),dot(h[2],h[2]),dot(h[3],h[3]));
        let best=max(max(scores.x,scores.y),max(scores.z,scores.w));
        if best>0. {
            let k=select(select(select(3u,2u,scores.z==best),1u,scores.y==best),0u,scores.x==best);
            let delta=h[k]*(-2.*j*w[k]/best);
            var shift=vec3f(0.);
            if all(w>vec4f(0.)) {
                shift=delta*((1./w[k])/dot(vec4f(1.)/w,vec4f(1.)));
            }
            recover(ids.x,a.xyz+select(vec3f(0.),delta,k==0u)-shift);
            recover(ids.y,b.xyz+select(vec3f(0.),delta,k==1u)-shift);
            recover(ids.z,c.xyz+select(vec3f(0.),delta,k==2u)-shift);
            recover(ids.w,d.xyz+select(vec3f(0.),delta,k==3u)-shift);
            tets[i].lambda=vec4f(0.);
            return;
        }
    }
    let norm=sqrt(inner(f,f));
    let g=gradients((f*inv_t)*(1./norm));
    let alpha=vec2f(b0.w,b1.w);
    let first_sweep=u.counts.w==0u;
    var old_lambda=vec4f(0.);
    if !first_sweep { old_lambda=tets[i].lambda; }
    let prior=old_lambda.xy;
    let rhs=-vec2f(j-1.-b2.w,norm)-alpha*prior;
    // Solve both constraints together: at a rotation their gradients
    // are parallel and the forces cancel. Form the Schur complement as
    // a sum of squares to avoid cancellation for stiff materials.
    let hh_raw=weighted(h,h,w);
    let gh=weighted(g,h,w);
    let hh=hh_raw+alpha.x;
    let ratio=gh/hh;
    let r=g-h*ratio;
    let dl=rhs.x/hh;
    let dd=(rhs.y-ratio*rhs.x)/(weighted(r,r,w)+alpha.y+ratio*ratio*alpha.x);
    // The nonzero rest norm gives the shear force geometric stiffness
    // even where its linearized constraint is parallel to the volume
    // gradient. Dampen only its volume-orthogonal increment with the
    // mean diagonal of the rest shear Hessian. This prevents a stiff
    // fine cage amplifying round-off into collapse during free fall.
    let tangent=g-h*(gh/max(hh_raw,1e-16));
    let grad=gradients(inv_t);
    let beta=alpha.y/(alpha.y+0.25*weighted(grad,grad,w));
    let dx=h*dl+(r-tangent*(1.-beta))*dd;
    var new_lambda=vec4f(prior+vec2f(dl-ratio*dd,dd),0.,0.);
    let has_colliders=u.counts.y>0u;
    // Keep all four corners in registers across the isotropic and fibre
    // projections; graph coloring guarantees exclusive ownership.
    var p0=a.xyz;
    var p1=b.xyz;
    var p2=c.xyz;
    var p3=d.xyz;
    if w.x>0. { p0=maybe_project(ids.x,p0+w.x*dx[0],has_colliders); }
    if w.y>0. { p1=maybe_project(ids.y,p1+w.y*dx[1],has_colliders); }
    if w.z>0. { p2=maybe_project(ids.z,p2+w.z*dx[2],has_colliders); }
    if w.w>0. { p3=maybe_project(ids.w,p3+w.w*dx[3],has_colliders); }
    // Tension-only Green strain. Project in the same order as CpuSoft.
    // u.batch.w is nonzero only when the mesh carries at least one fibre.
    if u.batch.w!=0u {
        for (var k=0u;k<2u;k++) {
            let q=tets[i].fibres[k];
            if q.w==0. {continue;}
            let v=(p1-p0)*q.x+(p2-p0)*q.y+(p3-p0)*q.z;
            let v2=dot(v,v);
            let strain=0.5*(v2-1.);
            let last=old_lambda[k+2u];
            if strain<=0. && last==0. {continue;}
            let coeff=vec4f(-(q.x+q.y+q.z),q.x,q.y,q.z);
            let denom=v2*dot(w,coeff*coeff)+q.w;
            let delta=min((-strain-q.w*last)/denom,-last);
            new_lambda[k+2u]=last+delta;
            if delta!=0. {
                let step=v*delta;
                if w.x>0. { p0=maybe_project(ids.x,p0+step*(w.x*coeff.x),has_colliders); }
                if w.y>0. { p1=maybe_project(ids.y,p1+step*(w.y*coeff.y),has_colliders); }
                if w.z>0. { p2=maybe_project(ids.z,p2+step*(w.z*coeff.z),has_colliders); }
                if w.w>0. { p3=maybe_project(ids.w,p3+step*(w.w*coeff.w),has_colliders); }
            }
        }
    }
    tets[i].lambda=new_lambda;
    if w.x>0. { put(ids.x,p0); }
    if w.y>0. { put(ids.y,p1); }
    if w.z>0. { put(ids.z,p2); }
    if w.w>0. { put(ids.w,p3); }
}

// The cloth one-ring binding holds pairs of vec4 (ids, weights) instead.
// Read particles, not snap, since output and cage can overlap.
@compute @workgroup_size(128)
fn embed(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if i>=u.batch.z {return;}
    let base=i*8u;
    var p=vec3f(0.);
    for(var k=0u;k<4u;k++){
        p+=particles[incident[base+k]].p.xyz*bitcast<f32>(incident[base+4u+k]);
    }
    snap[i]=vec4f(p,f32(atomicLoad(&grid[0])));
}