use anyhow::{Result, bail};

/// Above this many bounds (but within the GPU limit) the overlap test runs on
/// the shared compute device; smaller sets are faster to check on the CPU.
pub const GPU_MIN_BOUNDS: usize = 64;
/// Largest bound set supported by the fixed monolithic bitset path.
const MAX_BOUNDS: usize = 4096;

/// Returns all overlapping AABB pairs `(i, j)` with `i < j`.
///
/// Bounds are `[min, max]` per axis; touching faces, edges and vertices count
/// as overlap. Pairs are unique and sorted lexicographically. Inputs up to
/// 4096 bounds use the shared GPU context when available, with a deterministic
/// CPU fallback for small inputs, unsupported adapters, validation errors or
/// non-finite coordinates. Larger inputs also use the CPU fallback.
pub fn overlap_pairs(bounds: &[[[f32; 3]; 2]]) -> Vec<(usize, usize)> {
    let n = bounds.len();
    if n < 2 {
        return Vec::new();
    }
    let finite = bounds
        .iter()
        .all(|b| b.iter().flatten().all(|x| x.is_finite()));
    if !(GPU_MIN_BOUNDS..=MAX_BOUNDS).contains(&n) || !finite {
        return cpu_pairs(bounds);
    }
    gpu_pairs(bounds).unwrap_or_else(|_| cpu_pairs(bounds))
}

fn overlaps(a: &[[f32; 3]; 2], b: &[[f32; 3]; 2]) -> bool {
    let (a_min, a_max) = (a[0], a[1]);
    let (b_min, b_max) = (b[0], b[1]);
    (0..3).all(|k| !(a_max[k] < b_min[k] || b_max[k] < a_min[k]))
}

/// CPU broad phase for commands without a GPU slot.
pub fn cpu_pairs(bounds: &[[[f32; 3]; 2]]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for i in 0..bounds.len() {
        for j in (i + 1)..bounds.len() {
            if overlaps(&bounds[i], &bounds[j]) {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

fn widen(bounds: &[[[f32; 3]; 2]]) -> Vec<[[f32; 3]; 2]> {
    bounds
        .iter()
        .map(|&[min, max]| [min.map(f32::next_down), max.map(f32::next_up)])
        .collect()
}

fn gpu_pairs(bounds: &[[[f32; 3]; 2]]) -> Result<Vec<(usize, usize)>> {
    let n = bounds.len();
    let words = n.div_ceil(32);
    let widened = widen(bounds);
    let bits = crate::gpu::overlap_bitset(&widened)?;
    if bits.len() != n * words {
        bail!("unexpected overlap bitset length");
    }
    let mut pairs = Vec::new();
    for i in 0..n {
        for w in 0..words {
            let mut word = bits[i * words + w];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let j = w * 32 + bit;
                if j > i && j < n && overlaps(&bounds[i], &bounds[j]) {
                    pairs.push((i, j));
                }
            }
        }
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(count: usize, seed: u64) -> Vec<[[f32; 3]; 2]> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as f32 / u32::MAX as f32
        };
        let mut bounds = Vec::with_capacity(count);
        for k in 0..count {
            if k % 7 == 0 {
                let x = (k % 19) as f32 * 0.5 - 4.0;
                bounds.push([[x, -1.0, 0.0], [x + 1.0, 0.0, 1.0]]);
            } else {
                let center = [next() * 8.0 - 4.0, next() * 8.0 - 4.0, next() * 8.0 - 4.0];
                let half = [next() * 0.8, next() * 0.8, next() * 0.8];
                bounds.push([
                    [
                        center[0] - half[0],
                        center[1] - half[1],
                        center[2] - half[2],
                    ],
                    [
                        center[0] + half[0],
                        center[1] + half[1],
                        center[2] + half[2],
                    ],
                ]);
            }
        }
        bounds
    }

    fn brute(bounds: &[[[f32; 3]; 2]]) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for i in 0..bounds.len() {
            for j in (i + 1)..bounds.len() {
                let a = bounds[i];
                let b = bounds[j];
                let hit = (0..3).all(|k| a[0][k] <= b[1][k] && b[0][k] <= a[1][k]);
                if hit {
                    pairs.push((i, j));
                }
            }
        }
        pairs
    }

    #[test]
    fn small_touching_and_sorted() {
        let bounds = [
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            [[1.0, 0.0, 0.0], [2.0, 1.0, 1.0]],
            [[2.0, 0.0, 0.0], [3.0, 1.0, 1.0]],
            [[0.5, 0.5, 0.5], [0.75, 0.75, 0.75]],
        ];
        let got = overlap_pairs(&bounds);
        assert_eq!(got, brute(&bounds));
        assert_eq!(got, vec![(0, 1), (0, 3), (1, 2)]);
        assert!(overlap_pairs(&[]).is_empty());
        assert!(overlap_pairs(&bounds[..1]).is_empty());
    }

    #[test]
    fn public_matches_brute_force() {
        for (count, seed) in [(70, 7), (256, 11)] {
            let bounds = sample(count, seed);
            let got = overlap_pairs(&bounds);
            assert_eq!(got, brute(&bounds));
            assert!(got.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    #[ignore = "requires a hardware compute adapter"]
    fn gpu_matches_cpu() {
        for (count, seed) in [(128, 3), (512, 9), (4096, 17)] {
            let bounds = sample(count, seed);
            let gpu = gpu_pairs(&bounds).unwrap();
            let cpu = cpu_pairs(&bounds);
            assert_eq!(gpu, cpu, "mismatch for {count} bounds");
        }
    }
}
