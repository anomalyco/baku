// All intermediate buffers are premultiplied scene-linear Rec.709.
struct Params {
    size: vec4u, blend: vec4f, balance: vec4f,
    slope: vec4f, offset: vec4f, power: vec4f,
    lift: vec4f, gain: vec4f, gamma: vec4f, glow: vec4f,
    canvas: vec4u,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> src: array<vec4f>;
@group(0) @binding(2) var<storage,read> aux: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> dst: array<vec4f>;
@group(0) @binding(4) var<storage,read> taps: array<vec2u>;
@group(0) @binding(5) var<storage,read_write> packed: array<u32>;
@group(0) @binding(6) var<storage,read> lut: array<vec4f>;
@group(0) @binding(7) var<storage,read> layers: array<vec4u>;

fn join(i:u32, x:u32) -> vec3f {
    let a=src[i].rgb;
    if p.blend.y==0. && p.blend.w==0. && f32(x)>=p.blend.z { return a*p.blend.x; }
    let b=aux[i];
    if p.blend.w>0. { return a*(1.-b.w)+b.rgb; }
    if f32(x)<p.blend.z { return b.rgb; }
    return a*p.blend.x+b.rgb*p.blend.y;
}

@compute @workgroup_size(16,8)
fn horizontal(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=p.size.z || id.y>=p.size.y {return;}
    let span=taps[id.x];
    var v=vec3f(0.);
    for(var j=span.x;j<span.y;j++){
        let tap=taps[j];
        v+=join(id.y*p.size.x+tap.x,tap.x)*bitcast<f32>(tap.y);
    }
    dst[id.y*p.size.z+id.x]=vec4f(v,1.);
}

fn positive_pow(v:vec3f,e:vec3f)->vec3f {
    if all(e==vec3f(1.)) {return v;}
    return pow(v,e);
}
fn grade(color:vec3f,xy:vec2u)->vec3f {
    var v=max(color*p.balance.rgb,vec3f(0.));
    if p.power.w!=0. {
        v=positive_pow(clamp(v*p.slope.rgb+p.offset.rgb,vec3f(0.),vec3f(65504.)),p.power.rgb);
        v=positive_pow(clamp(v*(p.gain.rgb-p.lift.rgb)+p.lift.rgb,vec3f(0.),vec3f(65504.)),1./p.gamma.rgb);
        v=clamp(v,vec3f(0.),vec3f(65504.));
        let l=dot(v,vec3f(0.2126,0.7152,0.0722));
        v=vec3f(l)*(1.-p.balance.w)+v*p.balance.w;
        let uv=(vec2f(xy)+0.5)/vec2f(p.size.zw)-0.5;
        v*=1.-2.*dot(uv,uv)*p.slope.w;
    }
    return clamp(v,vec3f(0.),vec3f(65504.));
}

@compute @workgroup_size(16,8)
fn vertical(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.zw) {return;}
    let span=taps[id.y];
    var v=vec3f(0.);
    for(var j=span.x;j<span.y;j++){
        let tap=taps[j];
        v+=src[tap.x*p.size.z+id.x].rgb*bitcast<f32>(tap.y);
    }
    dst[id.y*p.size.z+id.x]=vec4f(grade(v,id.xy),1.);
}

fn bright(xy:vec2u)->vec3f {
    let q=min(xy,p.size.xy-1u);
    let v=src[q.y*p.size.x+q.x].rgb;
    if p.lift.w==0. { return v; }
    let m=max(max(v.x,v.y),max(v.z,1e-8));
    return v*(max(m-p.lift.w,0.)/m);
}

@compute @workgroup_size(16,8)
fn down(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.zw) {return;}
    let q=id.xy*2u;
    let v=bright(q)+bright(q+vec2u(1,0))+bright(q+vec2u(0,1))+bright(q+1u);
    dst[id.y*p.size.z+id.x]=vec4f(v*0.25,1.);
}

// Eight bilinear taps folded at the two quarter-texel phases (see cpu::up).
fn footprint(i:u32,n:u32)->vec4u {
    let step=select(-1,1,i%2u==1u);
    return vec4u(clamp(vec4i(i32(i/2u))+vec4i(-1,0,1,2)*step,vec4i(0),vec4i(i32(n)-1)));
}
fn upsample(xy:vec2u)->vec3f {
    let x=footprint(xy.x,p.size.x);
    let y=footprint(xy.y,p.size.y)*p.size.x;
    let r0=aux[y.x+x.x].rgb*2.+aux[y.x+x.y].rgb*17.+aux[y.x+x.z].rgb*9.;
    let r1=aux[y.y+x.x].rgb*17.+aux[y.y+x.y].rgb*38.+aux[y.y+x.z].rgb*34.+aux[y.y+x.w].rgb*3.;
    let r2=aux[y.z+x.x].rgb*9.+aux[y.z+x.y].rgb*34.+aux[y.z+x.z].rgb*24.+aux[y.z+x.w].rgb;
    let r3=aux[y.w+x.y].rgb*3.+aux[y.w+x.z].rgb;
    return (r0+r1+r2+r3)*(1./192.);
}

@compute @workgroup_size(16,8)
fn up(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.zw) {return;}
    let i=id.y*p.size.z+id.x;
    dst[i]=vec4f((src[i].rgb+upsample(id.xy))*0.5,1.);
}

fn display(v:vec3f)->vec3f {
    if p.gain.w==0. {
        let x=saturate(v);
        return select(1.055*pow(x,vec3f(1./2.4))-0.055,x*12.92,x<=vec3f(0.0031308));
    }
    let pos=clamp((log2(max(v,vec3f(0.))+1./4096.)+12.)*(64./24.),vec3f(0.),vec3f(64.));
    let base=min(floor(pos),vec3f(63.));
    let f=pos-base;
    let i=u32(dot(base,vec3f(1.,65.,4225.)));
    var a=vec2f(f.x,1.);
    var b=vec2f(f.y,65.);
    var c=vec2f(f.z,4225.);
    if b.x>a.x {let t=a; a=b; b=t;}
    if c.x>b.x {let t=b; b=c; c=t;}
    if b.x>a.x {let t=a; a=b; b=t;}
    return lut[i].rgb*(1.-a.x)+lut[i+u32(a.y)].rgb*(a.x-b.x)
         +lut[i+u32(a.y+b.y)].rgb*(b.x-c.x)+lut[i+4291u].rgb*c.x;
}

fn noise(seed:u32)->f32 {
    var x=(seed^(seed>>16u))*0x7feb352du;
    x=(x^(x>>15u))*0x846ca68bu;
    return f32((x^(x>>16u))&65535u)/65536.;
}

fn guard(x:f32)->f32 {
    if x>=0. && x<=65504. {return x;}
    if x>65504. {return 65504.;}
    return 0.;
}
fn guard_alpha(x:f32)->f32 {
    if x>=0. && x<=1. {return x;}
    if x>1. {return 1.;}
    return 0.;
}
fn sample_layer(which:u32,cx:f32,cy:f32)->vec4f {
    let b=1u+which*2u;
    let d0=layers[b];
    let d1=layers[b+1u];
    let lx=(cx-f32(bitcast<i32>(d0.x)))/bitcast<f32>(d0.z)-0.5;
    let ly=(cy-f32(bitcast<i32>(d0.y)))/bitcast<f32>(d0.z)-0.5;
    let lw=i32(d1.x);
    let lh=i32(d1.y);
    if !(lx>-1. && lx<f32(lw) && ly>-1. && ly<f32(lh)) {return vec4f(0.);}
    let ix=i32(floor(lx));
    let iy=i32(floor(ly));
    let fx=lx-f32(ix);
    let fy=ly-f32(iy);
    let off=d1.z;
    var acc=vec4f(0.);
    for (var dy:i32=0; dy<2; dy++) {
        let y=iy+dy;
        if y<0 || y>=lh {continue;}
        let wy=select(fy,1.-fy,dy==0);
        for (var dx:i32=0; dx<2; dx++) {
            let x=ix+dx;
            if x<0 || x>=lw {continue;}
            let wx=select(fx,1.-fx,dx==0);
            let idx=off+u32(y)*u32(lw)+u32(x);
            let raw=layers[idx];
            if bitcast<f32>(raw.w)<=0. {continue;}
            let px=vec4f(
                guard(bitcast<f32>(raw.x)),
                guard(bitcast<f32>(raw.y)),
                guard(bitcast<f32>(raw.z)),
                guard_alpha(bitcast<f32>(raw.w)),
            );
            acc+=px*(wx*wy);
        }
    }
    return vec4f(guard(acc.x),guard(acc.y),guard(acc.z),guard_alpha(acc.w));
}

@compute @workgroup_size(16,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.zw) {return;}
    let i=id.y*p.size.z+id.x;
    var v=src[i].rgb;
    if p.glow.w>0. {v+=upsample(id.xy)*(p.glow.rgb*p.glow.w);}
    let count=layers[0].x;
    if count>0u {
        let cx=(f32(id.x)+0.5)*f32(p.canvas.x)/f32(p.size.z);
        let cy=(f32(id.y)+0.5)*f32(p.canvas.y)/f32(p.size.w);
        for (var which:u32=0u; which<count; which++) {
            let op=bitcast<f32>(layers[1u+which*2u].w);
            let s=sample_layer(which,cx,cy);
            let a=s.a*op;
            v=s.rgb*op+v*(1.-a);
        }
    }
    let n=(noise(i)-noise(i^0xa511e9b3u))*p.offset.w;
    let rgb=vec3u(clamp(display(v)*255.+(0.5+n),vec3f(0.),vec3f(255.)));
    packed[i]=rgb.x|(rgb.y<<8u)|(rgb.z<<16u)|0xff000000u;
}
