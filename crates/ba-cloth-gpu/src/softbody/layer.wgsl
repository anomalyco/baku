// Same isochoric constitutive solve and Newmark history as layer.rs.
struct Layer { material:vec4f, envelope:vec4f, reference:vec4f, support:vec4f }
struct Response { motion:vec4f, unload:vec4f, velocity:vec4f }
@group(0) @binding(0) var<storage,read> params:array<Layer>;
@group(0) @binding(1) var<storage,read> loads:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> output:array<Response>;

fn root(rhs:f32,linear:f32,shear:f32,cubic:f32,normal:bool)->f32 {
    if rhs==0. {return 0.;}
    let bound=rhs/linear;
    if !(abs(bound)<=3.402823466e38) {return bound;}
    var lo=min(bound,0.);
    if normal {lo=max(lo,-1.);}
    var hi=max(bound,0.);
    var x=rhs/(linear+select(0.,2.*shear,normal));
    if x<=lo || x>=hi {x=lo+(hi-lo)*0.5;}
    loop {
        let l=1.+x;
        let n=select(0.,shear/(l*l),normal);
        let k=cubic*x*x;
        let error=(linear+k+n*(l+1.))*x-rhs;
        if abs(error)<=2.38418579e-7*abs(rhs) {break;}
        if error<0. {lo=x;} else {hi=x;}
        let candidate=x-error/(linear+3.*k+select(0.,2.*n/l,normal));
        x=select(lo+(hi-lo)*0.5,candidate,candidate>lo && candidate<hi);
        if x==lo || x==hi {break;}
    }
    return x;
}

@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id:vec3u) {
    let count=arrayLength(&params);
    if id.x>=count {return;}
    let p=params[id.x];
    let stride=arrayLength(&loads)/count;
    let h=p.material.x;
    let g=p.material.y/(p.material.z*h*h);
    var out:Response;
    for(var axis=0u;axis<3u;axis++) {
        let normal=axis==2u;
        let linear=select(g*(1.+p.envelope[axis]),g,normal);
        let tangent=select(linear,3.*g,normal);
        let ref_load=p.reference[axis]/h;
        let cubic=g*(p.envelope.z+select(0.,p.envelope.w,axis==1u && ref_load<0.));
        let measured=root(ref_load,linear,g,cubic,normal);
        let support=tangent*p.reference.w;
        let bias=support*(measured+p.support[axis]/h);
        let damping=2.*p.material.w*sqrt(tangent+support);
        var strain=0.;
        var speed=0.;
        var acceleration=0.;
        var settled=true;
        let first=loads[id.x*stride][axis];
        for(var i=0u;i<stride;i++) {
            let load=loads[id.x*stride+i];
            settled=settled && load[axis]==first;
            if i!=0u && settled {continue;}
            let dt=load.w;
            let rate=select(0.,2./dt,dt>0.);
            let predicted=strain+dt*(speed+0.25*dt*acceleration);
            let v=speed+0.5*dt*acceleration;
            let k=rate*(rate+damping);
            let rhs=load[axis]/h+bias+k*predicted-damping*v;
            let stiff=g*(p.envelope.z+select(0.,p.envelope.w,axis==1u && rhs<0.));
            var next=root(rhs,linear+support+k,g,stiff,normal);
            if normal {next=min(next,measured+p.support.w/h);}
            acceleration=rate*rate*(next-predicted);
            speed=v+rate*(next-predicted);
            if normal && next>=measured+p.support.w/h && speed>0. {
                speed=0.; acceleration=0.;
            }
            strain=next;
        }
        out.motion[axis]=h*(strain-measured);
        out.unload[axis]=-h*measured;
        out.velocity[axis]=h*speed;
        if normal {
            out.motion.w=sqrt((1.+measured)/(1.+strain));
            out.unload.w=sqrt(1.+measured);
            out.velocity.w=1.+strain;
        }
    }
    output[id.x]=out;
}
