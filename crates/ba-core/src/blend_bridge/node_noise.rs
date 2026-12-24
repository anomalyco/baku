//! Blender's `BLI_noise` hash and Perlin noise functions, following the
//! operation order of `blenlib/intern/noise.cc`.

#[inline]
fn mix_parts(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= (*c).rotate_left(4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= (*a).rotate_left(6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= (*b).rotate_left(8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= (*c).rotate_left(16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= (*a).rotate_left(19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= (*b).rotate_left(4);
    *b = b.wrapping_add(*a);
}

fn final_parts(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub((*b).rotate_left(14));
    *a ^= *c;
    *a = a.wrapping_sub((*c).rotate_left(11));
    *b ^= *a;
    *b = b.wrapping_sub((*a).rotate_left(25));
    *c ^= *b;
    *c = c.wrapping_sub((*b).rotate_left(16));
    *a ^= *c;
    *a = a.wrapping_sub((*c).rotate_left(4));
    *b ^= *a;
    *b = b.wrapping_sub((*a).rotate_left(14));
    *c ^= *b;
    *c = c.wrapping_sub((*b).rotate_left(24));
}

pub(super) fn hash1(kx: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add((1 << 2) + 13);
    let mut b = a;
    let mut c = a;
    a = a.wrapping_add(kx);
    final_parts(&mut a, &mut b, &mut c);
    c
}

pub(super) fn hash2(kx: u32, ky: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add((2 << 2) + 13);
    let mut b = a;
    let mut c = a;
    b = b.wrapping_add(ky);
    a = a.wrapping_add(kx);
    final_parts(&mut a, &mut b, &mut c);
    c
}

pub(super) fn hash3(kx: u32, ky: u32, kz: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add((3 << 2) + 13);
    let mut b = a;
    let mut c = a;
    c = c.wrapping_add(kz);
    b = b.wrapping_add(ky);
    a = a.wrapping_add(kx);
    final_parts(&mut a, &mut b, &mut c);
    c
}

pub(super) fn hash4(kx: u32, ky: u32, kz: u32, kw: u32) -> u32 {
    let mut a = 0xdeadbeefu32.wrapping_add((4 << 2) + 13);
    let mut b = a;
    let mut c = a;
    a = a.wrapping_add(kx);
    b = b.wrapping_add(ky);
    c = c.wrapping_add(kz);
    mix_parts(&mut a, &mut b, &mut c);
    a = a.wrapping_add(kw);
    final_parts(&mut a, &mut b, &mut c);
    c
}

pub(super) fn uint_to_float_01(k: u32) -> f32 {
    k as f32 / 0xFFFF_FFFFu32 as f32
}

pub(super) fn hash_to_float2(kx: u32, ky: u32) -> f32 {
    uint_to_float_01(hash2(kx, ky))
}

pub(super) fn hash_to_float3(kx: u32, ky: u32, kz: u32) -> f32 {
    uint_to_float_01(hash3(kx, ky, kz))
}

pub(super) fn hash_float(k: f32) -> u32 {
    hash1(k.to_bits())
}

pub(super) fn hash_float_to_float(k: f32) -> f32 {
    uint_to_float_01(hash_float(k))
}

pub(super) fn hash_float2_to_float(k: [f32; 2]) -> f32 {
    uint_to_float_01(hash2(k[0].to_bits(), k[1].to_bits()))
}

pub(super) fn hash_float3(k: [f32; 3]) -> u32 {
    hash3(k[0].to_bits(), k[1].to_bits(), k[2].to_bits())
}

pub(super) fn hash_float_to_float3(k: [f32; 3]) -> f32 {
    uint_to_float_01(hash_float3(k))
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn negate_if(value: f32, condition: u32) -> f32 {
    if condition != 0 { -value } else { value }
}

fn grad1(hash: u32, x: f32) -> f32 {
    let h = hash & 15;
    let g = 1.0 + (h & 7) as f32;
    negate_if(g, h & 8) * x
}

fn grad2(hash: u32, x: f32, y: f32) -> f32 {
    let h = hash & 7;
    let u = if h < 4 { x } else { y };
    let v = 2.0 * if h < 4 { y } else { x };
    negate_if(u, h & 1) + negate_if(v, h & 2)
}

fn grad3(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let vt = if h == 12 || h == 14 { x } else { z };
    let v = if h < 4 { y } else { vt };
    negate_if(u, h & 1) + negate_if(v, h & 2)
}

fn grad4(hash: u32, x: f32, y: f32, z: f32, w: f32) -> f32 {
    let h = hash & 31;
    let u = if h < 24 { x } else { y };
    let v = if h < 16 { y } else { z };
    let s = if h < 8 { z } else { w };
    negate_if(u, h & 1) + negate_if(v, h & 2) + negate_if(s, h & 4)
}

#[inline]
fn floor_fraction(x: f32) -> (f32, i32) {
    let floor = x.floor();
    (x - floor, floor as i32)
}

fn perlin_noise1(position: f32) -> f32 {
    let (fx, x) = floor_fraction(position);
    let u = fade(fx);
    (1.0 - u) * grad1(hash1(x as u32), fx) + u * grad1(hash1(x.wrapping_add(1) as u32), fx - 1.0)
}

fn perlin_noise2(position: [f32; 2]) -> f32 {
    let (fx, x) = floor_fraction(position[0]);
    let (fy, y) = floor_fraction(position[1]);
    let (u, v) = (fade(fx), fade(fy));
    let x = x as u32;
    let y = y as u32;
    let v0 = grad2(hash2(x, y), fx, fy);
    let v1 = grad2(hash2(x.wrapping_add(1), y), fx - 1.0, fy);
    let v2 = grad2(hash2(x, y.wrapping_add(1)), fx, fy - 1.0);
    let v3 = grad2(
        hash2(x.wrapping_add(1), y.wrapping_add(1)),
        fx - 1.0,
        fy - 1.0,
    );
    let x1 = 1.0 - u;
    (1.0 - v) * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u)
}

fn perlin_noise3(position: [f32; 3]) -> f32 {
    let (fx, x) = floor_fraction(position[0]);
    let (fy, y) = floor_fraction(position[1]);
    let (fz, z) = floor_fraction(position[2]);
    let (u, v, w) = (fade(fx), fade(fy), fade(fz));
    let (x, y, z) = (x as u32, y as u32, z as u32);
    let v0 = grad3(hash3(x, y, z), fx, fy, fz);
    let v1 = grad3(hash3(x.wrapping_add(1), y, z), fx - 1.0, fy, fz);
    let v2 = grad3(hash3(x, y.wrapping_add(1), z), fx, fy - 1.0, fz);
    let v3 = grad3(
        hash3(x.wrapping_add(1), y.wrapping_add(1), z),
        fx - 1.0,
        fy - 1.0,
        fz,
    );
    let v4 = grad3(hash3(x, y, z.wrapping_add(1)), fx, fy, fz - 1.0);
    let v5 = grad3(
        hash3(x.wrapping_add(1), y, z.wrapping_add(1)),
        fx - 1.0,
        fy,
        fz - 1.0,
    );
    let v6 = grad3(
        hash3(x, y.wrapping_add(1), z.wrapping_add(1)),
        fx,
        fy - 1.0,
        fz - 1.0,
    );
    let v7 = grad3(
        hash3(x.wrapping_add(1), y.wrapping_add(1), z.wrapping_add(1)),
        fx - 1.0,
        fy - 1.0,
        fz - 1.0,
    );
    let x1 = 1.0 - u;
    let y1 = 1.0 - v;
    let z1 = 1.0 - w;
    z1 * (y1 * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u))
        + w * (y1 * (v4 * x1 + v5 * u) + v * (v6 * x1 + v7 * u))
}

fn perlin_noise4(position: [f32; 4]) -> f32 {
    let (fx, x) = floor_fraction(position[0]);
    let (fy, y) = floor_fraction(position[1]);
    let (fz, z) = floor_fraction(position[2]);
    let (fw, w) = floor_fraction(position[3]);
    let (u, v, t, s) = (fade(fx), fade(fy), fade(fz), fade(fw));
    let (x, y, z, w) = (x as u32, y as u32, z as u32, w as u32);
    let mut vals = [0.0f32; 16];
    for wi in 0..2u32 {
        for zi in 0..2u32 {
            for yi in 0..2u32 {
                for xi in 0..2u32 {
                    let idx = ((wi as usize * 2 + zi as usize) * 2 + yi as usize) * 2 + xi as usize;
                    let h = hash4(
                        x.wrapping_add(xi),
                        y.wrapping_add(yi),
                        z.wrapping_add(zi),
                        w.wrapping_add(wi),
                    );
                    vals[idx] = grad4(
                        h,
                        fx - xi as f32,
                        fy - yi as f32,
                        fz - zi as f32,
                        fw - wi as f32,
                    );
                }
            }
        }
    }
    let x1 = 1.0 - u;
    let y1 = 1.0 - v;
    let z1 = 1.0 - t;
    let m = |vals: &[f32], a: usize| {
        z1 * (y1 * (vals[a] * x1 + vals[a + 1] * u) + v * (vals[a + 2] * x1 + vals[a + 3] * u))
            + t * (y1 * (vals[a + 4] * x1 + vals[a + 5] * u)
                + v * (vals[a + 6] * x1 + vals[a + 7] * u))
    };
    (1.0 - s) * m(&vals, 0) + s * m(&vals, 8)
}

fn perlin_signed(dim: usize, p: [f32; 4]) -> f32 {
    let mut pos = p;
    for value in pos.iter_mut().take(dim) {
        let correction = if value.abs() >= 1_000_000.0 { 0.5 } else { 0.0 };
        *value = *value % 100_000.0 + correction;
    }
    match dim {
        1 => perlin_noise1(pos[0]) * 0.25,
        2 => perlin_noise2([pos[0], pos[1]]) * 0.6616,
        3 => perlin_noise3([pos[0], pos[1], pos[2]]) * 0.982,
        _ => perlin_noise4(pos) * 0.8344,
    }
}

fn random_offset(seed: f32, axis: usize, dim: usize) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    if dim == 1 {
        out[0] = 100.0 + hash_float_to_float(seed) * 100.0;
        return out;
    }
    for (i, value) in out.iter_mut().enumerate().take(dim) {
        *value = 100.0 + hash_float2_to_float([seed, i as f32]) * 100.0;
    }
    let _ = axis;
    out
}

fn perlin_distortion(dim: usize, position: [f32; 4], strength: f32) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (axis, slot) in out.iter_mut().take(dim).enumerate() {
        let offset = random_offset(axis as f32, axis, dim);
        let mut q = [0.0f32; 4];
        for d in 0..dim {
            q[d] = position[d] + offset[d];
        }
        *slot = perlin_signed(dim, q) * strength;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn perlin_select(
    dim: usize,
    p: [f32; 4],
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    offset: f32,
    gain: f32,
    ty: i32,
    normalize: bool,
) -> f32 {
    match ty {
        0 => {
            let mut value = 1.0f32;
            let mut pwr = 1.0f32;
            let mut q = p;
            for _ in 0..=(detail as i32) {
                value *= pwr * perlin_signed(dim, q) + 1.0;
                pwr *= roughness;
                for value in q.iter_mut().take(dim) {
                    *value *= lacunarity;
                }
            }
            let rmd = detail - detail.floor();
            if rmd != 0.0 {
                value *= rmd * pwr * perlin_signed(dim, q) + 1.0;
            }
            value
        }
        1 => {
            let mut fscale = 1.0f32;
            let mut amp = 1.0f32;
            let mut maxamp = 0.0f32;
            let mut sum = 0.0f32;
            for _ in 0..=(detail as i32) {
                let mut q = [0.0f32; 4];
                for d in 0..dim {
                    q[d] = fscale * p[d];
                }
                let t = perlin_signed(dim, q);
                sum += t * amp;
                maxamp += amp;
                amp *= roughness;
                fscale *= lacunarity;
            }
            let rmd = detail - detail.floor();
            if rmd != 0.0 {
                let mut q = [0.0f32; 4];
                for d in 0..dim {
                    q[d] = fscale * p[d];
                }
                let t = perlin_signed(dim, q);
                let sum2 = sum + t * amp;
                if normalize {
                    let a = 0.5 * sum / maxamp + 0.5;
                    let b = 0.5 * sum2 / (maxamp + amp) + 0.5;
                    (1.0 - rmd) * a + rmd * b
                } else {
                    (1.0 - rmd) * sum + rmd * sum2
                }
            } else if normalize {
                0.5 * sum / maxamp + 0.5
            } else {
                sum
            }
        }
        2 => {
            let mut pwr = 1.0f32;
            let mut value = 0.0f32;
            let mut weight = 1.0f32;
            let mut q = p;
            let mut i = 0i32;
            while weight > 0.001 && i <= detail as i32 {
                weight = weight.min(1.0);
                let signal = (perlin_signed(dim, q) + offset) * pwr;
                pwr *= roughness;
                value += weight * signal;
                weight *= gain * signal;
                for value in q.iter_mut().take(dim) {
                    *value *= lacunarity;
                }
                i += 1;
            }
            let rmd = detail - detail.floor();
            if rmd != 0.0 && weight > 0.001 {
                weight = weight.min(1.0);
                let signal = (perlin_signed(dim, q) + offset) * pwr;
                value += rmd * weight * signal;
            }
            value
        }
        3 => {
            let mut pwr = roughness;
            let mut signal = offset - perlin_signed(dim, p).abs();
            signal *= signal;
            let mut value = signal;
            let mut q = p;
            let mut weight;
            for _ in 1..=(detail as i32) {
                for value in q.iter_mut().take(dim) {
                    *value *= lacunarity;
                }
                weight = (signal * gain).clamp(0.0, 1.0);
                signal = offset - perlin_signed(dim, q).abs();
                signal *= signal;
                signal *= weight;
                value += signal * pwr;
                pwr *= roughness;
            }
            value
        }
        4 => {
            let mut pwr = roughness;
            let mut q = p;
            let mut value = offset + perlin_signed(dim, q);
            for value in q.iter_mut().take(dim) {
                *value *= lacunarity;
            }
            for _ in 1..=(detail as i32) {
                let increment = (perlin_signed(dim, q) + offset) * pwr * value;
                value += increment;
                pwr *= roughness;
                for value in q.iter_mut().take(dim) {
                    *value *= lacunarity;
                }
            }
            let rmd = detail - detail.floor();
            if rmd != 0.0 {
                let increment = (perlin_signed(dim, q) + offset) * pwr * value;
                value += rmd * increment;
            }
            value
        }
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fractal_distorted(
    dim: usize,
    position: [f32; 4],
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    offset: f32,
    gain: f32,
    distortion: f32,
    ty: i32,
    normalize: bool,
) -> f32 {
    let d = perlin_distortion(dim, position, distortion);
    let mut p = position;
    for i in 0..dim {
        p[i] = position[i] + d[i];
    }
    perlin_select(
        dim, p, detail, roughness, lacunarity, offset, gain, ty, normalize,
    )
}

/// Evaluate Blender's 3-channel fractal noise (for `ShaderNodeTexNoise` Color output).
#[allow(clippy::too_many_arguments)]
pub(super) fn fractal_distorted_color(
    dim: usize,
    position: [f32; 4],
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    offset: f32,
    gain: f32,
    distortion: f32,
    ty: i32,
    normalize: bool,
) -> [f32; 4] {
    let d = perlin_distortion(dim, position, distortion);
    let mut p = position;
    for i in 0..dim {
        p[i] = position[i] + d[i];
    }
    let r = perlin_select(dim, p, detail, roughness, lacunarity, offset, gain, ty, normalize);
    let off_g = random_offset(1.0, 0, dim);
    let off_b = random_offset(2.0, 0, dim);
    let mut pg = p;
    let mut pb = p;
    for i in 0..dim {
        pg[i] += off_g[i];
        pb[i] += off_b[i];
    }
    let g = perlin_select(dim, pg, detail, roughness, lacunarity, offset, gain, ty, normalize);
    let b = perlin_select(dim, pb, detail, roughness, lacunarity, offset, gain, ty, normalize);
    [r, g, b, 1.0]
}
