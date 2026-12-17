use super::*;
use rayon::prelude::*;

fn image(s: Size, f: impl Fn(usize, usize) -> Vec3 + Sync) -> Vec<Vec3> {
    let w = s[0] as usize;
    (0..area(s))
        .into_par_iter()
        .map(|i| f(i % w, i / w))
        .collect()
}

fn grade(v: Vec3, p: &Params, x: usize, y: usize) -> Vec3 {
    let rgb = |v| Vec4::from_array(v).truncate();
    let mut v = (v * rgb(p.balance)).max(Vec3::ZERO);
    if p.power[3] != 0. {
        let pow = |v: Vec3, e: Vec3| {
            if e == Vec3::ONE {
                v
            } else {
                Vec3::new(v.x.powf(e.x), v.y.powf(e.y), v.z.powf(e.z))
            }
        };
        v = pow(
            (v * rgb(p.slope) + rgb(p.offset)).clamp(Vec3::ZERO, Vec3::splat(65504.)),
            rgb(p.power),
        );
        v = pow(
            (v * (rgb(p.gain) - rgb(p.lift)) + rgb(p.lift)).clamp(Vec3::ZERO, Vec3::splat(65504.)),
            rgb(p.gamma).recip(),
        );
        v = v.clamp(Vec3::ZERO, Vec3::splat(65504.));
        let l = v.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        v = Vec3::splat(l) * (1. - p.balance[3]) + v * p.balance[3];
        let u = (x as f32 + 0.5) / p.size[2] as f32 - 0.5;
        let w = (y as f32 + 0.5) / p.size[3] as f32 - 0.5;
        v *= 1. - 2. * (u * u + w * w) * p.slope[3];
    }
    v.clamp(Vec3::ZERO, Vec3::splat(65504.))
}

fn bright(v: Vec3, t: f32) -> Vec3 {
    let m = v.max_element().max(1e-8);
    v * ((m - t).max(0.) / m)
}

// Fold the eight bilinear Dual Kawase samples (unit axial offsets, half
// diagonal offsets with weight two) into 13 fetches. At a 2x pixel centre
// the fractions are quarters; mirror the footprint for the opposite phase.
fn up(src: &[Vec3], s: Size, x: usize, y: usize) -> Vec3 {
    let taps = |i: usize, n: u32| {
        let j = (i / 2) as i32;
        let step = if i % 2 == 1 { 1 } else { -1 };
        [-1, 0, 1, 2].map(|k| (j + k * step).clamp(0, n as i32 - 1) as usize)
    };
    let [a, b, c, d] = taps(x, s[0]);
    let [i, j, k, l] = taps(y, s[1]).map(|n| n * s[0] as usize);
    let r0 = src[i + a] * 2. + src[i + b] * 17. + src[i + c] * 9.;
    let r1 = src[j + a] * 17. + src[j + b] * 38. + src[j + c] * 34. + src[j + d] * 3.;
    let r2 = src[k + a] * 9. + src[k + b] * 34. + src[k + c] * 24. + src[k + d];
    let r3 = src[l + b] * 3. + src[l + c];
    (r0 + r1 + r2 + r3) * (1. / 192.)
}
fn noise(mut x: u32) -> f32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    ((x ^ (x >> 16)) & 65535) as f32 / 65536.
}

pub(super) fn render(plan: &Plan, f: &Frame<'_>) -> RgbImage {
    let p = plan.params(f.blend);
    let [sw, sh, w, h] = p.size;
    let mid = image([w, sh], |x, y| {
        let mut v = Vec3::ZERO;
        for (j, tap) in plan.x.taps(x) {
            let i = y * sw as usize + j;
            let a = Vec4::from(f.a[i]).truncate();
            let b = if matches!(f.blend, Blend::Single) {
                Vec4::ZERO
            } else {
                Vec4::from(f.b[i])
            };
            let pixel = match f.blend {
                Blend::Over => a * (1. - b.w) + b.truncate(),
                Blend::Wipe(cut) if j < cut as usize => b.truncate(),
                _ => a * p.blend[0] + b.truncate() * p.blend[1],
            };
            v += pixel * tap;
        }
        v
    });
    let base = image([w, h], |x, y| {
        let mut v = Vec3::ZERO;
        for (j, tap) in plan.y.taps(y) {
            v += mid[j * w as usize + x] * tap;
        }
        grade(v, &p, x, y)
    });
    drop(mid);
    let mut pyramid: Vec<Vec<Vec3>> = Vec::new();
    let mut size = [w, h];
    for &s in &plan.levels {
        let src = pyramid.last().unwrap_or(&base);
        let next = image(s, |x, y| {
            let get = |dx: usize, dy: usize| {
                let px = (x * 2 + dx).min(size[0] as usize - 1);
                let py = (y * 2 + dy).min(size[1] as usize - 1);
                let v = src[py * size[0] as usize + px];
                if pyramid.is_empty() {
                    bright(v, p.lift[3])
                } else {
                    v
                }
            };
            (get(0, 0) + get(1, 0) + get(0, 1) + get(1, 1)) * 0.25
        });
        pyramid.push(next);
        size = s;
    }
    let mut glow = pyramid.pop().unwrap_or_default();
    while let Some(fine) = pyramid.pop() {
        let s = plan.levels[pyramid.len()];
        glow = image(s, |x, y| {
            (fine[y * s[0] as usize + x] + up(&glow, size, x, y)) * 0.5
        });
        size = s;
    }
    let table = view::lut(plan.grade.look);
    let tint = Vec4::from(p.glow).truncate() * p.glow[3];
    let mut out = RgbImage::new(w, h);
    out.as_mut()
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, pixel)| {
            let mut v = base[i];
            if !glow.is_empty() {
                v += up(&glow, size, i % w as usize, i / w as usize) * tint;
            }
            let n = (noise(i as u32) - noise(i as u32 ^ 0xa511e9b3)) * p.offset[3];
            let code = view::display(v, table) * 255. + Vec3::splat(0.5 + n);
            pixel.copy_from_slice(&code.to_array().map(|s| s as u8));
        });
    out
}
