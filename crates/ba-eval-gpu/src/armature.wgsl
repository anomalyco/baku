fn deform(i:u32,frame:u32,p:vec3<f32>)->vec3<f32> {
    if (frame >= data[1]) {
        return p;
    }
    let num_bones = data[0];
    let vert_off = data[2];
    let bones_off = data[3];
    let mode = data[4];
    let rec = data[vert_off + i];
    let n = data[rec];

    if (mode == 1u) {
        var qsum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var tsum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var total = 0.0;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            let e = rec + 1u + j * 2u;
            let bone = data[e];
            let w = f(e + 1u);
            if (w != 0.0) {
                let o = bones_off + (frame * num_bones + bone) * 8u;
                let qb = vec4<f32>(f(o), f(o + 1u), f(o + 2u), f(o + 3u));
                let tb = vec4<f32>(f(o + 4u), f(o + 5u), f(o + 6u), f(o + 7u));
                var ww = w;
                if (dot(qb, qsum) < 0.0) {
                    ww = -w;
                }
                qsum = qsum + ww * qb;
                tsum = tsum + ww * tb;
                total = total + w;
            }
        }
        if (total > 0.0001) {
            let s = 1.0 / total;
            let q = qsum * s;
            let t = tsum * s;
            let w = q.x;
            let x = q.y;
            let y = q.z;
            let z = q.w;
            let t0 = t.x;
            let t1 = t.y;
            let t2 = t.z;
            let t3 = t.w;
            let m00 = w * w + x * x - y * y - z * z;
            let m10 = 2.0 * (x * y - w * z);
            let m20 = 2.0 * (x * z + w * y);
            let m01 = 2.0 * (x * y + w * z);
            let m11 = w * w + y * y - x * x - z * z;
            let m21 = 2.0 * (y * z - w * x);
            let m02 = 2.0 * (x * z - w * y);
            let m12 = 2.0 * (y * z + w * x);
            let m22 = w * w + z * z - x * x - y * y;
            let tr = vec3<f32>(
                2.0 * (-t0 * x + w * t1 - t2 * z + y * t3),
                2.0 * (-t0 * y + t1 * z - x * t3 + w * t2),
                2.0 * (-t0 * z + x * t2 + w * t3 - t1 * y),
            );
            let qlen2 = dot(q, q);
            var len2 = 0.0;
            if (qlen2 > 0.0) {
                len2 = 1.0 / qlen2;
            }
            let r = vec3<f32>(
                m00 * p.x + m10 * p.y + m20 * p.z,
                m01 * p.x + m11 * p.y + m21 * p.z,
                m02 * p.x + m12 * p.y + m22 * p.z,
            );
            return (r + tr) * len2;
        }
        return p;
    }

    var delta = vec3<f32>(0.0, 0.0, 0.0);
    var total = 0.0;
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        let e = rec + 1u + j * 2u;
        let bone = data[e];
        let w = f(e + 1u);
        if (w != 0.0) {
            let o = bones_off + (frame * num_bones + bone) * 12u;
            let q = vec3<f32>(
                f(o) * p.x + f(o + 1u) * p.y + f(o + 2u) * p.z + f(o + 3u),
                f(o + 4u) * p.x + f(o + 5u) * p.y + f(o + 6u) * p.z + f(o + 7u),
                f(o + 8u) * p.x + f(o + 9u) * p.y + f(o + 10u) * p.z + f(o + 11u),
            );
            delta = delta + w * (q - p);
            total = total + w;
        }
    }
    if (total > 0.0001) {
        return p + delta * (1.0 / total);
    }
    return p;
}

fn arm_transform(offset:u32,p:vec3<f32>) -> vec3<f32> {
    return vec3<f32>(f(offset),f(offset+1u),f(offset+2u))*p.x
        + vec3<f32>(f(offset+4u),f(offset+5u),f(offset+6u))*p.y
        + vec3<f32>(f(offset+8u),f(offset+9u),f(offset+10u))*p.z
        + vec3<f32>(f(offset+12u),f(offset+13u),f(offset+14u));
}

fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32> {
    let p = point(base, i);
    if (data[5u] == 0u) { return deform(i,frame,p); }
    if (data[data[data[2u]+i]] == 0u) { return p; }
    let offset=data[5u]+frame*32u;
    let rig_position=arm_transform(offset,p);
    return arm_transform(offset+16u,deform(i,frame,rig_position));
}
