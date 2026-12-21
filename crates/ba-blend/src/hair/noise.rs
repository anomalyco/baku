//! Blender noise primitives used by child roughness and clump noise.
use super::noise_tables::{HASH, HASHPNTF};

fn lerp(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
}
fn npfade(t: f32) -> f32 {
    t * t * t * (t * (t * 6. - 15.) + 10.)
}
fn grad(hash_val: i32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash_val & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}
fn new_perlin(x: f32, y: f32, z: f32) -> f32 {
    let (u, v, w) = (x.floor(), y.floor(), z.floor());
    let xi = u as i32;
    let yi = v as i32;
    let zi = w as i32;
    let x = x - u;
    let y = y - v;
    let z = z - w;
    let (u, v, w) = (npfade(x), npfade(y), npfade(z));
    let h = |i: i32| i32::from(HASH[(i & 255) as usize]);
    let a = h(xi & 255) + (yi & 255);
    let aa = h(a) + (zi & 255);
    let ab = h(a + 1) + (zi & 255);
    let b = h((xi & 255) + 1) + (yi & 255);
    let ba = h(b) + (zi & 255);
    let bb = h(b + 1) + (zi & 255);
    lerp(
        w,
        lerp(
            v,
            lerp(u, grad(h(aa), x, y, z), grad(h(ba), x - 1., y, z)),
            lerp(u, grad(h(ab), x, y - 1., z), grad(h(bb), x - 1., y - 1., z)),
        ),
        lerp(
            v,
            lerp(
                u,
                grad(h(aa + 1), x, y, z - 1.),
                grad(h(ba + 1), x - 1., y, z - 1.),
            ),
            lerp(
                u,
                grad(h(ab + 1), x, y - 1., z - 1.),
                grad(h(bb + 1), x - 1., y - 1., z - 1.),
            ),
        ),
    )
}
fn new_perlin_u(x: f32, y: f32, z: f32) -> f32 {
    0.5 + 0.5 * new_perlin(x, y, z)
}

/// BLI_noise_generic_turbulence(noisebasis = 2, oct, hard = false).
pub fn turbulence(size: f32, mut x: f32, mut y: f32, mut z: f32, oct: i32) -> f32 {
    if size != 0. {
        let inv = 1. / size;
        x *= inv;
        y *= inv;
        z *= inv;
    }
    let mut sum = 0f32;
    let mut amp = 1f32;
    let mut fscale = 1f32;
    for _ in 0..=oct {
        let t = new_perlin_u(fscale * x, fscale * y, fscale * z);
        sum += t * amp;
        amp *= 0.5;
        fscale *= 2.;
    }
    sum *= (1 << oct) as f32 / (((1 << (oct + 1)) - 1) as f32);
    sum
}

fn hash_pnt(x: i32, y: i32, z: i32) -> [f32; 3] {
    let h = |i: i32| i32::from(HASH[(i & 255) as usize]);
    let idx = h(h(h(z) + y) + x) as usize;
    [
        HASHPNTF[idx * 3],
        HASHPNTF[idx * 3 + 1],
        HASHPNTF[idx * 3 + 2],
    ]
}

/// BLI_noise_voronoi with distance metric 0 (real distance).
pub fn voronoi(x: f32, y: f32, z: f32) -> ([f32; 4], [f32; 12]) {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let mut da = [1e10f32; 4];
    let mut pa = [0f32; 12];
    for xx in xi - 1..=xi + 1 {
        for yy in yi - 1..=yi + 1 {
            for zz in zi - 1..=zi + 1 {
                let p = hash_pnt(xx, yy, zz);
                let xd = x - (p[0] + xx as f32);
                let yd = y - (p[1] + yy as f32);
                let zd = z - (p[2] + zz as f32);
                let d = (xd * xd + yd * yd + zd * zd).sqrt();
                let mut slot = None;
                if d < da[0] {
                    slot = Some(0);
                } else if d < da[1] {
                    slot = Some(1);
                } else if d < da[2] {
                    slot = Some(2);
                } else if d < da[3] {
                    slot = Some(3);
                }
                if let Some(s) = slot {
                    for k in (s + 1..4).rev() {
                        da[k] = da[k - 1];
                        pa[k * 3] = pa[(k - 1) * 3];
                        pa[k * 3 + 1] = pa[(k - 1) * 3 + 1];
                        pa[k * 3 + 2] = pa[(k - 1) * 3 + 2];
                    }
                    da[s] = d;
                    pa[s * 3] = p[0] + xx as f32;
                    pa[s * 3 + 1] = p[1] + yy as f32;
                    pa[s * 3 + 2] = p[2] + zz as f32;
                }
            }
        }
    }
    (da, pa)
}
