use crate::Vec3;

pub const WGSL: &str = include_str!("noise.wgsl");

// Jenkins lookup3 finalization. Blender's vector hashes incorporate the
// component count into the initial value before consuming the keys.
pub(crate) fn finalize(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}

fn hash(keys: [u32; 3], extra: Option<u32>) -> u32 {
    let base: u32 = if extra.is_some() {
        0xdeadbf0c
    } else {
        0xdeadbf08
    };
    let [mut a, mut b, mut c] = keys.map(|v| base.wrapping_add(v));
    if let Some(k) = extra {
        for [i, j, l] in [[4, 6, 8], [16, 19, 4]] {
            a = a.wrapping_sub(c) ^ c.rotate_left(i);
            c = c.wrapping_add(b);
            b = b.wrapping_sub(a) ^ a.rotate_left(j);
            a = a.wrapping_add(c);
            c = c.wrapping_sub(b) ^ b.rotate_left(l);
            b = b.wrapping_add(a);
        }
        a = a.wrapping_add(k);
    }
    finalize(a, b, c)
}

fn perlin(p: Vec3) -> f32 {
    let p = p.map(|v| v % 100000. + if v.abs() >= 1e6 { 0.5 } else { 0. });
    let base = p.floor();
    let f = p - base;
    let fade = f * f * f * (f * (f * 6. - 15.) + 10.);
    let corner = |x: f32, y: f32, z: f32| {
        let off = Vec3::new(x, y, z);
        let h = hash((base + off).as_ivec3().to_array().map(|v| v as u32), None) & 15;
        let d = f - off;
        let u = if h < 8 { d.x } else { d.y };
        let v = match h {
            0..=3 => d.y,
            12 | 14 => d.x,
            _ => d.z,
        };
        (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y, z| mix(corner(0., y, z), corner(1., y, z), fade.x);
    let plane = |z| mix(row(0., z), row(1., z), fade.y);
    mix(plane(0.), plane(1.), fade.z) * 0.982
}

pub fn noise3d(p: Vec3, detail: u32, roughness: f32) -> f32 {
    let (mut sum, mut norm, mut amp, mut freq) = (0., 0., 1., 1.);
    for _ in 0..=detail.min(15) {
        sum += perlin(p * freq) * amp;
        norm += amp;
        amp *= roughness;
        freq *= 2.;
    }
    0.5 * sum / norm + 0.5
}

pub fn voronoi3d(p: Vec3) -> f32 {
    let cell = p.floor();
    let local = p - cell;
    let mut best = f32::MAX;
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let off = Vec3::new(x as f32, y as f32, z as f32);
                let k = (cell + off).to_array().map(f32::to_bits);
                let jitter = Vec3::from_array(
                    [None, Some(1f32.to_bits()), Some(2f32.to_bits())]
                        .map(|extra| hash(k, extra) as f32 / u32::MAX as f32),
                );
                best = best.min(local.distance_squared(off + jitter));
            }
        }
    }
    best.sqrt()
}

#[test]
fn blender_noise_grid() {
    // Normalized Noise Texture at vertex 1 of a 32x32 Blender 5.3 grid.
    let value = noise3d(Vec3::new(-1., -0.9354838, 0.) * 2., 2, 0.5);
    assert!((value - 0.486474).abs() < 1e-6, "{value}");
    assert_eq!(noise3d(Vec3::ZERO, 0, 0.5), 0.5);
}
