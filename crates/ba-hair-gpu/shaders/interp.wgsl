// GPU multi-layer fur & hair child strand evaluator.
// One thread per child strand (2D dispatch, zero strand-count cap).
// Mirrors `ChildBinding::eval_cpu` in `src/interp.rs`.

const TAU: f32 = 6.283185307179586;

struct InterpParams {
    child_count: u32,
    dispatch_x: u32,
    pad0: u32,
    pad1: u32,
}

struct GpuLayer {
    // x = root_radius, y = tip_radius, z = taper_power, w = clump
    rad_clump: vec4f,
    // x = clump_power, y = curl_amp, z = curl_freq, w = kink_amp
    curl_kink: vec4f,
    // x = kink_freq, y = frizz, z = exact_whisker (0/1), w = pad
    extra: vec4f,
}

struct GpuChild {
    // xyz = world root pos, w = length_mult
    root_len: vec4f,
    // 4 guide indices (0xffffffff = unused)
    guides: vec4u,
    // 4 normalized interpolation weights
    weights: vec4f,
    // x = out_offset, y = out_len (points), z = layer_idx, w = seed_u32
    info: vec4u,
    // x = clump_mult, y = rand0, z = rand1, w = pad
    attr: vec4f,
}

@group(0) @binding(0) var<uniform> params: InterpParams;
@group(0) @binding(1) var<storage, read> guide_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> guide_points: array<vec4f>;
@group(0) @binding(3) var<storage, read> layers: array<GpuLayer>;
@group(0) @binding(4) var<storage, read> children: array<GpuChild>;
@group(0) @binding(5) var<storage, read_write> out_points: array<vec4f>; // xyz = pos, w = radius

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn rand_signed(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00ffffffu) / 8388608.0 - 1.0;
}

fn sample_guide(gid: u32, u: f32) -> vec3f {
    let start = guide_offsets[gid];
    let end = guide_offsets[gid + 1u];
    let segs = end - start - 1u;
    let f = clamp(u, 0.0, 1.0) * f32(segs);
    let i = min(u32(floor(f)), segs - 1u);
    let t = f - f32(i);
    let a = guide_points[start + i].xyz;
    let b = guide_points[start + i + 1u].xyz;
    return mix(a, b, t);
}

fn safe_unit(v: vec3f, alt: vec3f) -> vec3f {
    let d2 = dot(v, v);
    if d2 > 1e-18 {
        return v * inverseSqrt(d2);
    }
    return alt;
}

@compute @workgroup_size(64)
fn eval_children(@builtin(global_invocation_id) id: vec3u) {
    let cid = id.y * (params.dispatch_x * 64u) + id.x;
    if cid >= params.child_count {
        return;
    }
    let ch = children[cid];
    let ly = layers[ch.info.z];
    let out_off = ch.info.x;
    let out_len = ch.info.y;
    let seed = ch.info.w;
    let root = ch.root_len.xyz;
    let len_mult = ch.root_len.w;
    let clump = clamp(ly.rad_clump.w * ch.attr.x, 0.0, 1.0);
    let clump_pow = max(ly.curl_kink.x, 0.05);
    let curl_amp = ly.curl_kink.y;
    let curl_freq = ly.curl_kink.z;
    let kink_amp = ly.curl_kink.w;
    let kink_freq = ly.extra.x;
    let frizz = ly.extra.y;
    let exact = ly.extra.z > 0.5;
    let phase = ch.attr.y * TAU;
    let kink_phase = ch.attr.z * TAU;

    let g0 = ch.guides.x;
    let g0_root = guide_points[guide_offsets[g0]].xyz;
    var prev_base = root;
    var prev_n = vec3f(1.0, 0.0, 0.0);

    for (var i = 0u; i < out_len; i++) {
        let u = f32(i) / f32(out_len - 1u);
        let gu = clamp(u * len_mult, 0.0, 1.0);
        let disp_scale = select(1.0, len_mult, len_mult > 1.0);

        var disp = vec3f(0.0);
        for (var k = 0u; k < 4u; k++) {
            let w = ch.weights[k];
            let gid = ch.guides[k];
            if w > 0.0 && gid != 0xffffffffu {
                let gr = guide_points[guide_offsets[gid]].xyz;
                let gp = sample_guide(gid, gu);
                disp += (gp - gr) * (w * disp_scale);
            }
        }
        var p = root + disp;

        if !exact && i > 0u {
            if clump > 0.0 {
                let clump_pos = g0_root + (sample_guide(g0, gu) - g0_root) * disp_scale;
                let cf = clump * pow(u, clump_pow);
                p = mix(p, clump_pos, cf);
            }
            let base_p = p;
            let tang = safe_unit(base_p - prev_base, vec3f(0.0, 0.0, 1.0));
            var n = prev_n - tang * dot(prev_n, tang);
            if dot(n, n) < 1e-10 {
                let alt = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(tang.x) < 0.9);
                n = cross(tang, alt);
            }
            n = safe_unit(n, vec3f(1.0, 0.0, 0.0));
            let b = safe_unit(cross(tang, n), vec3f(0.0, 1.0, 0.0));
            prev_n = n;
            prev_base = base_p;

            let env = smoothstep(0.0, 0.15, u);
            if curl_amp > 0.0 {
                let a = u * curl_freq * TAU + phase;
                p += (n * cos(a) + b * sin(a)) * (curl_amp * env);
            }
            if kink_amp > 0.0 {
                let ka = u * kink_freq * TAU + kink_phase;
                p += (n * sin(ka) + b * sin(ka * 1.7 + 1.1) * 0.5) * (kink_amp * env);
            }
            if frizz > 0.0 {
                let fx = rand_signed(seed ^ (i * 0x9e3779b1u) ^ 1u);
                let fy = rand_signed(seed ^ (i * 0x9e3779b1u) ^ 2u);
                let fz = rand_signed(seed ^ (i * 0x9e3779b1u) ^ 3u);
                p += vec3f(fx, fy, fz) * (frizz * u);
            }
        } else {
            prev_base = p;
        }

        let t_rad = pow(u, max(ly.rad_clump.z, 0.05));
        let radius = max(mix(ly.rad_clump.x, ly.rad_clump.y, t_rad), 1e-7);
        out_points[out_off + i] = vec4f(p, radius);
    }
}