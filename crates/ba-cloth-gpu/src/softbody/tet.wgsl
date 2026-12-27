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
    let t=tets[i];
    let a=particles[t.ids.x].p;
    let b=particles[t.ids.y].p;
    let c=particles[t.ids.z].p;
    let d=particles[t.ids.w].p;
    let w=vec4f(a.w,b.w,c.w,d.w);
    if all(w==vec4f(0.)){return;}
    let inv=mat3x3f(t.b0.xyz,t.b1.xyz,t.b2.xyz);
    let f=mat3x3f(b.xyz-a.xyz,c.xyz-a.xyz,d.xyz-a.xyz)*inv;
    let cof=cofactor(f);
    let j=dot(f[0],cof[0]);
    let h=gradients(cof*transpose(inv));
    // At rank one or zero no determinant gradient exists. Choose the
    // original orientation about the current centroid to break symmetry.
    if inner(cof,cof)<1e-10 {
        let rest=transpose(cofactor(inv))*(1./determinant(inv));
        let origin=(a.xyz+b.xyz+c.xyz+d.xyz-rest[0]-rest[1]-rest[2])*0.25;
        if a.w>0. {recover(t.ids.x,origin);}
        if b.w>0. {recover(t.ids.y,origin+rest[0]);}
        if c.w>0. {recover(t.ids.z,origin+rest[1]);}
        if d.w>0. {recover(t.ids.w,origin+rest[2]);}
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
            recover(t.ids.x,a.xyz+select(vec3f(0.),delta,k==0u)-shift);
            recover(t.ids.y,b.xyz+select(vec3f(0.),delta,k==1u)-shift);
            recover(t.ids.z,c.xyz+select(vec3f(0.),delta,k==2u)-shift);
            recover(t.ids.w,d.xyz+select(vec3f(0.),delta,k==3u)-shift);
            tets[i].lambda=vec4f(0.);
            return;
        }
    }
    let norm=sqrt(inner(f,f));
    let g=gradients((f*transpose(inv))*(1./norm));
    let alpha=vec2f(t.b0.w,t.b1.w);
    let prior=select(t.lambda.xy,vec2f(0.),u.counts.w==0u);
    let rhs=-vec2f(j-1.-t.b2.w,norm)-alpha*prior;
    // Solve both constraints together: at a rotation their gradients
    // are parallel and the forces cancel. Form the Schur complement as
    // a sum of squares to avoid cancellation for stiff materials.
    let hh=weighted(h,h,w)+alpha.x;
    let ratio=weighted(g,h,w)/hh;
    let r=g-h*ratio;
    let dl=rhs.x/hh;
    let dd=(rhs.y-ratio*rhs.x)/(weighted(r,r,w)+alpha.y+ratio*ratio*alpha.x);
    // The nonzero rest norm gives the shear force geometric stiffness
    // even where its linearized constraint is parallel to the volume
    // gradient. Dampen only its volume-orthogonal increment with the
    // mean diagonal of the rest shear Hessian. This prevents a stiff
    // fine cage amplifying round-off into collapse during free fall.
    let tangent=g-h*(weighted(g,h,w)/max(weighted(h,h,w),1e-16));
    let grad=gradients(transpose(inv));
    let beta=alpha.y/(alpha.y+0.25*weighted(grad,grad,w));
    let dx=h*dl+(r-tangent*(1.-beta))*dd;
    tets[i].lambda=vec4f(prior+vec2f(dl-ratio*dd,dd),0.,0.);
    put(t.ids.x,project(t.ids.x,a.xyz+w.x*dx[0]));
    put(t.ids.y,project(t.ids.y,b.xyz+w.y*dx[1]));
    put(t.ids.z,project(t.ids.z,c.xyz+w.z*dx[2]));
    put(t.ids.w,project(t.ids.w,d.xyz+w.w*dx[3]));
    // Tension-only Green strain. Project in the same order as CpuSoft.
    for (var k=0u;k<2u;k++) {
        let q=t.fibres[k];
        if q.w==0. {continue;}
        let origin=particles[t.ids.x].p.xyz;
        let v=(particles[t.ids.y].p.xyz-origin)*q.x+
              (particles[t.ids.z].p.xyz-origin)*q.y+
              (particles[t.ids.w].p.xyz-origin)*q.z;
        let strain=0.5*(dot(v,v)-1.);
        let dg=gradients(mat3x3f(v*q.x,v*q.y,v*q.z));
        let last=select(t.lambda[k+2u],0.,u.counts.w==0u);
        let delta=min((-strain-q.w*last)/(weighted(dg,dg,w)+q.w),-last);
        tets[i].lambda[k+2u]=last+delta;
        for(var m=0u;m<4u;m++) {
            if w[m]>0. {
                let id=t.ids[m];
                put(id,project(id,particles[id].p.xyz+dg[m]*(w[m]*delta)));
            }
        }
    }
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
