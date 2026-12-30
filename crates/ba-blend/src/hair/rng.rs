//! The drand48 generator of particle systems and the per-particle random
//! tables drawn from it. Random seeds are scattered through the noise hash.

use crate::noise::HASH;
use std::sync::OnceLock;

#[derive(Clone)]
pub struct Rng {
    x: u64,
}
impl Rng {
    pub fn new(seed: u32) -> Self {
        let mut r = Self { x: 0 };
        r.seed(seed);
        r
    }
    pub fn seed(&mut self, seed: u32) {
        self.x = (u64::from(seed) << 16) | 0x330E;
    }
    pub fn seed_random(&mut self, mut seed: u32) {
        self.seed(seed.wrapping_add(u32::from(HASH[(seed & 255) as usize])));
        seed = self.get_uint32();
        self.seed(seed.wrapping_add(u32::from(HASH[(seed & 255) as usize])));
        seed = self.get_uint32();
        self.seed(seed.wrapping_add(u32::from(HASH[(seed & 255) as usize])));
    }
    pub fn from_random(seed: u32) -> Self {
        let mut r = Self { x: 0 };
        r.seed_random(seed);
        r
    }
    pub fn step(&mut self) {
        self.x = self.x.wrapping_mul(0x5DEECE66D).wrapping_add(11) & 0xFFFF_FFFF_FFFF;
    }
    pub fn get_uint32(&mut self) -> u32 {
        self.step();
        (self.x >> 17) as u32
    }
    pub fn get_int32(&mut self) -> i32 {
        self.get_uint32() as i32
    }
    pub fn get_float(&mut self) -> f32 {
        self.get_int32() as f32 / 0x8000_0000u32 as f32
    }
}

struct Tables {
    base: [f32; 1024],
    offset: [u32; 1024],
    multiplier: [u32; 1024],
}
fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut rng = Rng::from_random(5831);
        let mut base = [0.; 1024];
        let mut offset = [0; 1024];
        let mut multiplier = [0; 1024];
        for i in 0..1024 {
            base[i] = rng.get_float();
            offset[i] = rng.get_int32() as u32;
            multiplier[i] = rng.get_int32() as u32;
        }
        Tables {
            base,
            offset,
            multiplier,
        }
    })
}

pub fn psys_frand(psys_seed: i64, seed: u32) -> f32 {
    let t = tables();
    let i = (psys_seed.rem_euclid(1024)) as usize;
    let idx = t.offset[i].wrapping_add(seed.wrapping_mul(t.multiplier[i])) % 1024;
    t.base[idx as usize]
}

pub fn psys_frand_vec(psys_seed: i64, seed: u32) -> [f32; 3] {
    let t = tables();
    let i = (psys_seed.rem_euclid(1024)) as usize;
    std::array::from_fn(|k| {
        let idx = t.offset[i]
            .wrapping_add(seed.wrapping_add(k as u32).wrapping_mul(t.multiplier[i]))
            % 1024;
        t.base[idx as usize]
    })
}
