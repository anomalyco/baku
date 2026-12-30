//! `noise.*` functions of driver expressions: single noise values, turbulence
//! and fractal sums over the bases of [`ba_blend::noise`].

use ba_blend::noise::{self as lattice, Basis};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NoiseBasis {
    Blender,
    #[default]
    PerlinOriginal,
    PerlinNew,
    CellNoise,
}

impl NoiseBasis {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "BLENDER" => Self::Blender,
            "PERLIN_ORIGINAL" => Self::PerlinOriginal,
            "PERLIN_NEW" => Self::PerlinNew,
            "CELLNOISE" => Self::CellNoise,
            _ => return None,
        })
    }

    fn lattice(self) -> Basis {
        match self {
            Self::Blender => Basis::Bold,
            Self::PerlinOriginal => Basis::Classic,
            Self::PerlinNew => Basis::Improved,
            Self::CellNoise => Basis::Cell,
        }
    }
}

/// Noise in `[-1, 1]`.
pub fn noise(v: [f32; 3], basis: NoiseBasis) -> f64 {
    f64::from(lattice::signed(v, basis.lattice()))
}

/// The sum of `octaves` layers of noise (at least one), each `freq_scale`
/// times finer and `amp_scale` times as strong as the one before. `hard`
/// takes the magnitude of every layer.
pub fn turbulence(
    v: [f32; 3],
    octaves: i32,
    hard: bool,
    basis: NoiseBasis,
    amp_scale: f32,
    freq_scale: f32,
) -> f64 {
    let (mut v, mut amplitude, mut sum) = (v, 1.0f32, 0.0f32);
    for _ in 0..octaves.max(1) {
        let layer = lattice::signed(v, basis.lattice());
        sum += amplitude * if hard { layer.abs() } else { layer };
        amplitude *= amp_scale;
        v = v.map(|c| c * freq_scale);
    }
    f64::from(sum)
}

/// Fractional Brownian motion: layer `k` has frequency `lacunarity^k` and
/// amplitude `lacunarity^(-h k)`. The fraction of `octaves` weights one more.
pub fn fractal(v: [f32; 3], h: f32, lacunarity: f32, octaves: f32, basis: NoiseBasis) -> f64 {
    let gain = lacunarity.powf(-h);
    let (mut v, mut amplitude, mut sum) = (v, 1.0f32, 0.0f32);
    let mut left = octaves;
    while left > 0.0 {
        sum += left.min(1.0) * amplitude * lattice::signed(v, basis.lattice());
        amplitude *= gain;
        v = v.map(|c| c * lacunarity);
        left -= 1.0;
    }
    f64::from(sum)
}

/// Turbulence in `[0, 1]` for legacy Noise F-Curve modifiers: `oct + 1` layers
/// with features `size` units apart.
pub fn legacy_fmod_turbulence(size: f32, x: f32, y: f32, z: f32, oct: i32) -> f32 {
    let scale = if size == 0.0 { 1.0 } else { size.recip() };
    lattice::turbulence(
        [x, y, z].map(|c| c * scale),
        oct.max(0) as u32,
        false,
        Basis::Bold,
    )
}

thread_local! {
    static RANDOM: Cell<u64> = const { Cell::new(0) };
}

/// The next value in `[0, 1)` of this thread's SplitMix64 stream.
pub fn random() -> f64 {
    RANDOM.with(|cell| {
        let state = cell.get().wrapping_add(0x9e37_79b9_7f4a_7c15);
        cell.set(state);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASES: [NoiseBasis; 4] = [
        NoiseBasis::Blender,
        NoiseBasis::PerlinOriginal,
        NoiseBasis::PerlinNew,
        NoiseBasis::CellNoise,
    ];

    fn points() -> impl Iterator<Item = [f32; 3]> {
        (0..500).map(|i| {
            let t = i as f32;
            [t * 0.37 - 90.0, 11.0 - t * 0.173, t * 0.071 + 0.4]
        })
    }

    #[test]
    fn turbulence_sums_scaled_layers_and_hard_never_cancels() {
        for basis in BASES {
            for p in points() {
                let one = noise(p, basis);
                for octaves in [-1, 0, 1] {
                    assert_eq!(turbulence(p, octaves, false, basis, 0.5, 2.0), one);
                }
                let fine = noise(p.map(|c| c * 3.0), basis);
                let soft = turbulence(p, 2, false, basis, 0.25, 3.0);
                let hard = turbulence(p, 2, true, basis, 0.25, 3.0);
                assert!((soft - (one + 0.25 * fine)).abs() < 1e-6);
                assert!((hard - (one.abs() + 0.25 * fine.abs())).abs() < 1e-6);
                assert!(hard >= soft.abs() - 1e-6);
            }
        }
    }

    #[test]
    fn fractal_grows_continuously_with_octaves() {
        for basis in BASES {
            for p in points() {
                let at = |octaves| fractal(p, 0.75, 2.0, octaves, basis);
                assert_eq!(at(1.0), noise(p, basis));
                assert!((at(2.5) - 0.5 * (at(2.0) + at(3.0))).abs() < 1e-6);
                let second = 2f64.powf(-0.75) * noise(p.map(|c| c * 2.0), basis);
                assert!((at(2.0) - at(1.0) - second).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn modifier_turbulence_scales_with_size_and_stays_in_range() {
        for p in points() {
            let [x, y, z] = p;
            for oct in [0, 2, 5] {
                let v = legacy_fmod_turbulence(4.0, x, y, z, oct);
                assert!((0.0..=1.0).contains(&v));
                let near = legacy_fmod_turbulence(1.0, x / 4.0, y / 4.0, z / 4.0, oct);
                assert_eq!(v, near);
            }
            assert_eq!(
                legacy_fmod_turbulence(0.0, x, y, z, 1),
                legacy_fmod_turbulence(1.0, x, y, z, 1)
            );
        }
    }

    #[test]
    fn random_is_uniform_on_the_half_open_unit_interval() {
        let draws: Vec<f64> = (0..20_000).map(|_| random()).collect();
        assert!(draws.iter().all(|v| (0.0..1.0).contains(v)));
        let mean = draws.iter().sum::<f64>() / 20_000.0;
        assert!((mean - 0.5).abs() < 0.01, "mean {mean}");
        assert!(draws.windows(2).all(|w| w[0] != w[1]));
    }
}
