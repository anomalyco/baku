//! Lattice noise: gradient noise, cell noise and Worley feature points over
//! hash tables generated here.
//!
//! The tables are built at compile time from one SplitMix64 stream seeded with
//! `SEED`: a shuffle of `0..=255`, 128 unit vectors with their opposites, and
//! 256 evenly spread points in the unit cube. Only IEEE additions,
//! multiplications and divisions are used, so every platform gets the same
//! bits. Octaves double in frequency and halve in amplitude.

const SEED: u64 = u64::from_le_bytes(*b"bakunois");

const fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const fn unit(state: &mut u64) -> f64 {
    (split_mix(state) >> 11) as f64 / (1u64 << 53) as f64
}

struct Tables {
    hash: [u8; 512],
    gradients: [[f32; 3]; 256],
    points: [[f32; 3]; 256],
}

/// A Fisher-Yates shuffle of `0..=255`.
const fn shuffled(state: &mut u64) -> [u8; 256] {
    let mut order = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        order[i] = i as u8;
        i += 1;
    }
    let mut i = 255;
    while i > 0 {
        let j = (split_mix(state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
        i -= 1;
    }
    order
}

const fn generate() -> Tables {
    let mut state = SEED;

    let order = shuffled(&mut state);
    let mut hash = [0u8; 512];
    let mut i = 0;
    while i < 512 {
        hash[i] = order[i % 256];
        i += 1;
    }

    // Uniform on the sphere: points of the cube inside the unit ball, scaled
    // to length one. Opposite pairs make the mean gradient exactly zero.
    let mut gradients = [[0.0f32; 3]; 256];
    let mut i = 0;
    while i < 256 {
        let x = 2.0 * unit(&mut state) - 1.0;
        let y = 2.0 * unit(&mut state) - 1.0;
        let z = 2.0 * unit(&mut state) - 1.0;
        let square = x * x + y * y + z * z;
        if square > 1.0 || square < 0.01 {
            continue;
        }
        let mut length = 1.0;
        let mut step = 0;
        while step < 16 {
            length = 0.5 * (length + square / length);
            step += 1;
        }
        let g = [
            (x / length) as f32,
            (y / length) as f32,
            (z / length) as f32,
        ];
        gradients[i] = g;
        gradients[i + 1] = [-g[0], -g[1], -g[2]];
        i += 2;
    }

    // Every axis takes one value from each of 256 equal slices of `[0, 1)`.
    let mut points = [[0.0f32; 3]; 256];
    let mut k = 0;
    while k < 3 {
        let slices = shuffled(&mut state);
        let mut i = 0;
        while i < 256 {
            let within = (split_mix(&mut state) >> 48) as f32 / 65536.0;
            points[i][k] = (slices[i] as f32 + within) / 256.0;
            i += 1;
        }
        k += 1;
    }

    Tables {
        hash,
        gradients,
        points,
    }
}

static TABLES: Tables = generate();

/// The permutation of `0..=255`, twice over so sums of two bytes index it.
pub static HASH: &[u8; 512] = &TABLES.hash;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// Gradient noise with a cubic fade and strong contrast.
    Bold,
    /// Gradient noise with a cubic fade.
    Classic,
    /// Gradient noise with a quintic fade and gradients along cube edges.
    Improved,
    /// One uniform value per unit cell.
    Cell,
}

fn cell_hash(cell: [i32; 3]) -> usize {
    let [x, y, z] = cell.map(|v| (v & 255) as usize);
    usize::from(HASH[usize::from(HASH[usize::from(HASH[x]) + y]) + z])
}

fn edge_gradient(hash: usize) -> [f32; 3] {
    let mut g = [
        if hash & 1 == 0 { 1.0 } else { -1.0 },
        if hash & 2 == 0 { 1.0 } else { -1.0 },
        if hash & 4 == 0 { 1.0 } else { -1.0 },
    ];
    g[(hash >> 3) % 3] = 0.0;
    g
}

/// Each corner of the unit cell around `p` adds the ramp of its gradient,
/// weighted by the fade of its distance along every axis.
fn gradient_noise(
    p: [f32; 3],
    fade: impl Fn(f32) -> f32,
    gradient: impl Fn(usize) -> [f32; 3],
) -> f32 {
    let floor = p.map(f32::floor);
    let cell = floor.map(|v| v as i32);
    let near: [f32; 3] = std::array::from_fn(|k| p[k] - floor[k]);
    let rise = near.map(fade);
    let mut sum = 0.0;
    for corner in 0..8usize {
        let bit = |k: usize| (corner >> k) & 1;
        let g = gradient(cell_hash(std::array::from_fn(|k| {
            cell[k].wrapping_add(bit(k) as i32)
        })));
        let mut weight = 1.0;
        let mut ramp = 0.0;
        for k in 0..3 {
            weight *= if bit(k) == 1 { rise[k] } else { 1.0 - rise[k] };
            ramp += g[k] * (near[k] - bit(k) as f32);
        }
        sum += weight * ramp;
    }
    sum
}

/// Noise in `[-1, 1]` with zero mean.
pub fn signed(p: [f32; 3], basis: Basis) -> f32 {
    let cubic = |t: f32| t * t * (3.0 - 2.0 * t);
    let quintic = |t: f32| t * t * t * (10.0 + t * (6.0 * t - 15.0));
    let value = match basis {
        // Other gradients on the same lattice, so the cubic bases differ.
        Basis::Bold => 2.0 * gradient_noise(p, cubic, |h| TABLES.gradients[h ^ 0x55]),
        Basis::Classic => 1.5 * gradient_noise(p, cubic, |h| TABLES.gradients[h]),
        Basis::Improved => gradient_noise(p, quintic, edge_gradient),
        Basis::Cell => 2.0 * TABLES.points[cell_hash(p.map(|v| v.floor() as i32))][0] - 1.0,
    };
    value.clamp(-1.0, 1.0)
}

/// Noise in `[0, 1]` with mean one half.
pub fn unsigned(p: [f32; 3], basis: Basis) -> f32 {
    0.5 + 0.5 * signed(p, basis)
}

/// `octaves + 1` layers of noise, normalized to `[0, 1]`. `hard` folds every
/// layer at its middle, which leaves creases where the soft noise crosses it.
pub fn turbulence(p: [f32; 3], octaves: u32, hard: bool, basis: Basis) -> f32 {
    let (mut p, mut amplitude, mut sum, mut total) = (p, 1.0f32, 0.0, 0.0);
    for _ in 0..=octaves {
        let layer = if hard {
            signed(p, basis).abs()
        } else {
            unsigned(p, basis)
        };
        sum += amplitude * layer;
        total += amplitude;
        amplitude *= 0.5;
        p = p.map(|v| 2.0 * v);
    }
    sum / total
}

/// The feature point nearest to `p`. Every unit cell holds one.
pub fn nearest_point(p: [f32; 3]) -> [f32; 3] {
    let cell = p.map(|v| v.floor() as i32);
    let mut best = (f32::INFINITY, p);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let c = [
                    cell[0].wrapping_add(x),
                    cell[1].wrapping_add(y),
                    cell[2].wrapping_add(z),
                ];
                let jitter = TABLES.points[cell_hash(c)];
                let q: [f32; 3] = std::array::from_fn(|k| c[k] as f32 + jitter[k]);
                let square = (0..3).map(|k| (q[k] - p[k]).powi(2)).sum();
                if square < best.0 {
                    best = (square, q);
                }
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASES: [Basis; 4] = [Basis::Bold, Basis::Classic, Basis::Improved, Basis::Cell];

    fn samples(count: usize) -> impl Iterator<Item = [f32; 3]> {
        let mut state = 7;
        (0..count).map(move |_| std::array::from_fn(|_| (unit(&mut state) * 400.0 - 200.0) as f32))
    }

    #[test]
    fn tables_are_a_permutation_balanced_unit_gradients_and_uniform_points() {
        let mut seen = [0; 256];
        for i in 0..256 {
            seen[usize::from(HASH[i])] += 1;
            assert_eq!(HASH[i], HASH[i + 256]);
        }
        assert_eq!(seen, [1; 256]);

        let mut sum = [0.0f64; 3];
        let mut moment = [[0.0f64; 3]; 3];
        for g in TABLES.gradients {
            let g = g.map(f64::from);
            assert!((g.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-6);
            for i in 0..3 {
                sum[i] += g[i];
                for j in 0..3 {
                    moment[i][j] += g[i] * g[j] / 256.0;
                }
            }
        }
        assert_eq!(sum, [0.0; 3]);
        for (i, row) in moment.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let isotropic = if i == j { 1.0 / 3.0 } else { 0.0 };
                assert!((v - isotropic).abs() < 0.08, "second moment {i}{j}: {v}");
            }
        }

        for k in 0..3 {
            let axis = TABLES.points.map(|p| p[k]);
            assert!(axis.iter().all(|v| (0.0..1.0).contains(v)));
            let mean = axis.iter().sum::<f32>() / 256.0;
            assert!((mean - 0.5).abs() < 0.002, "points axis {k}: mean {mean}");
        }
    }

    #[test]
    fn every_basis_is_bounded_centred_and_varied() {
        for basis in BASES {
            let (mut sum, mut squares) = (0.0, 0.0);
            for p in samples(40_000) {
                let v = signed(p, basis);
                assert!((-1.0..=1.0).contains(&v), "{basis:?} at {p:?}: {v}");
                assert_eq!(v.to_bits(), signed(p, basis).to_bits());
                assert_eq!(unsigned(p, basis), 0.5 + 0.5 * v);
                sum += f64::from(v);
                squares += f64::from(v * v);
            }
            let mean = sum / 40_000.0;
            let deviation = (squares / 40_000.0 - mean * mean).sqrt();
            assert!(mean.abs() < 0.03, "{basis:?} mean {mean}");
            let spread = match basis {
                Basis::Bold => 0.30..0.42,
                Basis::Classic => 0.23..0.32,
                Basis::Improved => 0.22..0.31,
                Basis::Cell => 0.53..0.62,
            };
            assert!(spread.contains(&deviation), "{basis:?} spread {deviation}");
        }
    }

    #[test]
    fn gradient_noise_is_smooth_across_cells_and_zero_on_the_lattice() {
        for basis in [Basis::Bold, Basis::Classic, Basis::Improved] {
            for p in samples(4_000) {
                assert_eq!(signed(p.map(f32::round), basis), 0.0);
                for k in 0..3 {
                    // Straddle a cell wall, where the eight corners change.
                    let mut a = p;
                    a[k] = p[k].round() - 1.0 / 1024.0;
                    let mut b = a;
                    b[k] = p[k].round() + 1.0 / 1024.0;
                    let jump = (signed(a, basis) - signed(b, basis)).abs();
                    assert!(jump < 0.01, "{basis:?} jumps {jump} at {a:?}");
                }
            }
        }
    }

    #[test]
    fn cells_are_constant_inside_and_differ_from_their_neighbours() {
        let mut changes = 0;
        for p in samples(2_000) {
            let floor = p.map(f32::floor);
            let v = signed(floor.map(|v| v + 0.25), Basis::Cell);
            assert_eq!(v, signed(floor.map(|v| v + 0.75), Basis::Cell));
            let next = [floor[0] + 1.25, floor[1] + 0.25, floor[2] + 0.25];
            changes += usize::from(v != signed(next, Basis::Cell));
        }
        assert!(changes > 1_900, "{changes} of 2000 neighbours differ");
    }

    #[test]
    fn turbulence_is_the_normalized_octave_sum() {
        for basis in BASES {
            for p in samples(500) {
                assert_eq!(turbulence(p, 0, false, basis), unsigned(p, basis));
                assert_eq!(turbulence(p, 0, true, basis), signed(p, basis).abs());
                let doubled = p.map(|v| 2.0 * v);
                let two = (2.0 * unsigned(p, basis) + unsigned(doubled, basis)) / 3.0;
                assert!((turbulence(p, 1, false, basis) - two).abs() < 1e-6);
                for hard in [false, true] {
                    let v = turbulence(p, 6, hard, basis);
                    assert!((0.0..=1.0).contains(&v));
                }
            }
        }
    }

    #[test]
    fn nearest_point_beats_every_other_neighbouring_point() {
        for p in samples(2_000) {
            let best = nearest_point(p);
            let distance = |q: [f32; 3]| (0..3).map(|k| (q[k] - p[k]).powi(2)).sum::<f32>().sqrt();
            assert!(distance(best) <= 3f32.sqrt() + 1e-4);
            for offset in 0..27 {
                let probe = [
                    p[0] + (offset % 3) as f32 - 1.0,
                    p[1] + (offset / 3 % 3) as f32 - 1.0,
                    p[2] + (offset / 9) as f32 - 1.0,
                ];
                let cell = probe.map(|v| v.floor() as i32);
                let jitter = TABLES.points[cell_hash(cell)];
                let q = std::array::from_fn(|k| cell[k] as f32 + jitter[k]);
                assert!(distance(best) <= distance(q) + 1e-4, "{p:?}");
            }
        }
    }
}
