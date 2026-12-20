//! Deterministic fast hashing for host-side topology plans. Plan maps are
//! lookup tables only; their iteration order never decides output order.
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

const SEED: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Clone)]
pub(crate) struct DetHasher {
    state: u64,
}

impl Default for DetHasher {
    fn default() -> Self {
        Self { state: SEED }
    }
}

impl DetHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for DetHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // Coordinate keys often vary only in the upper word (Y) or
        // exponent. Fold high bits into the table's low bucket bits.
        let mut x = self.state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            self.mix(word);
        }

        if !rest.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rest.len()].copy_from_slice(rest);
            self.mix(u64::from_le_bytes(buf));
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_i8(&mut self, value: i8) {
        self.mix(value as i64 as u64);
    }

    #[inline]
    fn write_i16(&mut self, value: i16) {
        self.mix(value as i64 as u64);
    }

    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.mix(value as i64 as u64);
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_isize(&mut self, value: isize) {
        self.mix(value as i64 as u64);
    }
}

#[derive(Clone, Default)]
pub(crate) struct DetBuildHasher;

impl BuildHasher for DetBuildHasher {
    type Hasher = DetHasher;

    fn build_hasher(&self) -> DetHasher {
        DetHasher::default()
    }
}

pub(crate) type DetHashMap<K, V> = HashMap<K, V, DetBuildHasher>;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn axis_aligned_seams_spread_over_table() {
        for axis in 0..3 {
            let mut used = [false; 8192];
            for i in 0..4096 {
                let mut key = [0u32; 3];
                key[axis] = (i as f32).to_bits();
                used[(DetBuildHasher.hash_one(key) as usize) & 8191] = true;
            }
            assert!(used.into_iter().filter(|&v| v).count() > 2500);
        }
    }
}
