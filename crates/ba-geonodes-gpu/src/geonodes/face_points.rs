//! Random-mode distribution over an evaluated triangle. Blender rounds
//! density per triangle, then consumes that same stream in barycentric
//! pairs. The exact float bits of each pair are part of the point ID.
use crate::{Vec3, noise};

fn pair(x: u32, y: u32) -> u32 {
    let init = 0xdeadbf04u32;
    noise::finalize(init.wrapping_add(x), init.wrapping_add(y), init)
}
fn triple(keys: [u32; 3]) -> u32 {
    let [a, b, c] = keys.map(|k| 0xdeadbf08u32.wrapping_add(k));
    noise::finalize(a, b, c)
}

pub struct FacePoint {
    pub weights: Vec3,
    pub id: u32,
}

impl FacePoint {
    /// Vector-valued Random Value field, with the implicit ID input.
    pub fn random_vector(&self, seed: u32) -> Vec3 {
        Vec3::from_array([0, 1, 2].map(|i| triple([seed, self.id, i]) as f32 / u32::MAX as f32))
    }
}

pub fn face_points(
    index: u32,
    seed: u32,
    expected: f32,
) -> Option<impl ExactSizeIterator<Item = FacePoint>> {
    if !(0.0..u32::MAX as f32).contains(&expected) {
        return None;
    }
    let hash = pair(index, seed.wrapping_mul(5383843));
    let mut state = (u64::from(hash) << 16) | 0x330e;
    let mut draw = move || {
        state = state.wrapping_mul(0x5deece66d).wrapping_add(11) & 0xffff_ffff_ffff;
        (state >> 17) as f32 / 2147483648.
    };
    let count = expected as usize + usize::from(expected.fract() > draw());
    Some((0..count).map(move |_| {
        let (mut x, mut y) = (draw(), draw());
        if x + y > 1. {
            x = 1. - x;
            y = 1. - y;
        }
        let weights = Vec3::new(x, y, 1. - x - y);
        let id = pair(triple(weights.to_array().map(f32::to_bits)), index);
        FacePoint { weights, id }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blender_random_stream_and_ids_are_bit_exact() {
        let mut points = face_points(0, 9, 9.257145).unwrap();
        let first = points.next().unwrap();
        assert_eq!(
            first.weights.to_array(),
            [0.452_387_75, 0.454_553_37, 0.093_058_884]
        );
        assert_eq!(first.id, 2643519669);
        assert_eq!(
            first.random_vector(3).to_array(),
            [0.443_321_56, 0.911_683_56, 0.939_036_3]
        );
        assert_eq!(points.len(), 8);
    }

    #[test]
    fn probabilistic_rounding_consumes_one_draw_before_pairs() {
        // Same first triangle, but the fractional part decides the count first.
        assert_eq!(face_points(0, 9, 9.257145).unwrap().len(), 9);
        assert_eq!(face_points(0, 9, 9.0).unwrap().len(), 9);
        assert_eq!(face_points(0, 9, 0.0).unwrap().len(), 0);
        assert!(face_points(0, 9, f32::NAN).is_none());
    }
}
