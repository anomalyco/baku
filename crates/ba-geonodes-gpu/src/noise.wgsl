fn bn_rol(x:u32,k:u32)->u32{return (x<<k)|(x>>(32u-k));}
fn bn_final(keys:vec3u)->u32{
    var a=keys.x;var b=keys.y;var c=keys.z;
    c=(c^b)-bn_rol(b,14u);
    a=(a^c)-bn_rol(c,11u);
    b=(b^a)-bn_rol(a,25u);
    c=(c^b)-bn_rol(b,16u);
    a=(a^c)-bn_rol(c,4u);
    b=(b^a)-bn_rol(a,14u);
    return (c^b)-bn_rol(b,24u);
}
fn bn_hash(k:vec3u)->u32{return bn_final(k+vec3u(0xdeadbf08u));}
fn bn_mix(k:vec3u,r:vec3u)->vec3u{
    var a=k.x;var b=k.y;var c=k.z;
    a=(a-c)^bn_rol(c,r.x);c+=b;
    b=(b-a)^bn_rol(a,r.y);a+=c;
    c=(c-b)^bn_rol(b,r.z);b+=a;
    return vec3u(a,b,c);
}
fn bn_grad(base:vec3i,f:vec3f,off:vec3i)->f32{
    let d=f-vec3f(off);
    let h=bn_hash(bitcast<vec3u>(base+off))&15u;
    let u=select(d.y,d.x,h<8u);
    let v=select(select(d.z,d.x,h==12u||h==14u),d.y,h<4u);
    return select(u,-u,(h&1u)!=0u)+select(v,-v,(h&2u)!=0u);
}
fn bn_perlin(coord:vec3f)->f32{
    let p=coord%vec3f(100000.)+select(vec3f(0),vec3f(0.5),abs(coord)>=vec3f(1e6));
    let b=vec3i(floor(p));
    let f=fract(p);
    let t=f*f*f*(f*(f*6.-15.)+10.);
    let a=mix(bn_grad(b,f,vec3i(0,0,0)),bn_grad(b,f,vec3i(1,0,0)),t.x);
    let c=mix(bn_grad(b,f,vec3i(0,1,0)),bn_grad(b,f,vec3i(1,1,0)),t.x);
    let d=mix(bn_grad(b,f,vec3i(0,0,1)),bn_grad(b,f,vec3i(1,0,1)),t.x);
    let e=mix(bn_grad(b,f,vec3i(0,1,1)),bn_grad(b,f,vec3i(1,1,1)),t.x);
    return 0.982*mix(mix(a,c,t.y),mix(d,e,t.y),t.z);
}
fn noise3d(p:vec3f,detail:u32,roughness:f32)->f32{
    var sum=0.;var norm=0.;var amp=1.;var freq=1.;
    for(var i=0u;i<=min(detail,15u);i++){
        sum+=bn_perlin(p*freq)*amp;
        norm+=amp;
        amp*=roughness;
        freq*=2.;
    }
    return 0.5*sum/norm+0.5;
}
fn voronoi3d(p:vec3f)->f32{
    var best=1e20;
    for(var z=-1;z<=1;z++){for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
        let off=vec3f(f32(x),f32(y),f32(z));
        let k=bitcast<vec3u>(floor(p)+off);
        let m=bn_mix(bn_mix(k+vec3u(0xdeadbf0cu),vec3u(4,6,8)),vec3u(16,19,4));
        let jitter=vec3f(vec3u(bn_hash(k),bn_final(m+vec3u(0x3f800000u,0,0)),bn_final(m+vec3u(0x40000000u,0,0))))/4294967296.;
        let d=fract(p)-(off+jitter);
        best=min(best,dot(d,d));
    }}}
    return sqrt(best);
}
