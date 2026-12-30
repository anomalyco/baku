//! Displace modifiers driven by a Clouds texture with the Original Perlin
//! basis: normalized turbulence over local-space coordinates, then contrast
//! and brightness, moving each vertex along one axis or its normal.

use anyhow::ensure;
use ba_blend::{
    Blend,
    noise::{Basis, turbulence},
    scene::ModifierSummary,
};
use ba_geonodes_gpu::{Engine, Mesh, Vec4};

const TEX_CLOUDS: i64 = 1;
const TEX_STDPERLIN: i64 = 1;
const TEX_DEFAULT: i64 = 0;
const TEX_COLORBAND: i64 = 1;
const TEX_NO_CLAMP: i64 = 1 << 10;

#[derive(Clone, Copy, Debug)]
pub(super) enum Direction {
    X,
    Y,
    Z,
    Normal,
}

#[derive(Clone, Debug)]
pub(super) struct Clouds {
    pub(super) direction: Direction,
    pub(super) strength: f32,
    pub(super) midlevel: f32,
    scale: f32,
    pub(super) detail: u32,
    hard: bool,
    contrast: f32,
    bright: f32,
    clamp: bool,
}

pub(super) fn decode(file: &Blend<'_>, m: &ModifierSummary) -> Option<Clouds> {
    let v = file.get(m.old)?;
    if v.ty() != "DisplaceModifierData"
        || v.int("texmapping") != 0
        || v.int("space") != 0
        || !v.string("defgrp_name").is_empty()
    {
        return None;
    }
    let direction = match v.int("direction") {
        0 => Direction::X,
        1 => Direction::Y,
        2 => Direction::Z,
        3 => Direction::Normal,
        _ => return None,
    };
    let strength = v.float("strength");
    let midlevel = v.float("midlevel");
    if !strength.is_finite() || !midlevel.is_finite() || v.ptr("texture") == 0 {
        return None;
    }
    let tex = v.follow("texture")?;
    let flag = tex.int("flag");
    if tex.ty() != "Tex"
        || tex.int("use_nodes") != 0
        || tex.int("type") != TEX_CLOUDS
        || tex.int("stype") != TEX_DEFAULT
        || tex.int("noisebasis") != TEX_STDPERLIN
        || flag & TEX_COLORBAND != 0
    {
        return None;
    }
    let hard = match tex.int("noisetype") {
        0 => false,
        1 => true,
        _ => return None,
    };
    let depth = tex.int("noisedepth");
    if !(0..=30).contains(&depth) {
        return None;
    }
    let noise_size = tex.float("noisesize");
    let contrast = tex.float("contrast");
    let bright = tex.float("bright");
    if !noise_size.is_finite() || noise_size <= 0.0 || !contrast.is_finite() || !bright.is_finite()
    {
        return None;
    }
    let scale = 1.0 / noise_size;
    if !scale.is_finite() {
        return None;
    }
    Some(Clouds {
        direction,
        strength,
        midlevel,
        scale,
        detail: depth as u32,
        hard,
        contrast,
        bright,
        clamp: flag & TEX_NO_CLAMP == 0,
    })
}

impl Clouds {
    fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.strength.is_finite()
                && self.midlevel.is_finite()
                && self.scale.is_finite()
                && self.scale > 0.0
                && self.detail <= 30
                && self.contrast.is_finite()
                && self.bright.is_finite(),
            "invalid clouds displacement settings"
        );
        Ok(())
    }

    fn value(&self, p: [f32; 3]) -> f32 {
        let mut tin = turbulence(
            p.map(|v| v * self.scale),
            self.detail,
            self.hard,
            Basis::Classic,
        );
        tin = (tin - 0.5) * self.contrast + self.bright - 0.5;
        if self.clamp {
            tin = tin.clamp(0., 1.);
        }
        tin
    }
}

pub(super) fn apply(engine: &Engine, cage: &Mesh, settings: &Clouds) -> anyhow::Result<Mesh> {
    settings.validate()?;
    cage.validate()?;
    if cage.vertex_count() == 0 || settings.strength == 0.0 {
        return Ok(cage.clone());
    }
    let positions = cage.positions.cpu()?;
    let normals = cage.normals.cpu()?;
    let mut displaced = Vec::with_capacity(positions.len());
    for (position, normal) in positions.iter().zip(normals) {
        let p = position.truncate();
        let value = settings.value(p.to_array());
        let delta = ((value - settings.midlevel) * settings.strength).clamp(-10_000., 10_000.);
        let mut moved = p.to_array();
        match settings.direction {
            Direction::X => moved[0] += delta,
            Direction::Y => moved[1] += delta,
            Direction::Z => moved[2] += delta,
            Direction::Normal => {
                let direction = normal.truncate().to_array();
                moved[0] += direction[0] * delta;
                moved[1] += direction[1] * delta;
                moved[2] += direction[2] * delta;
            }
        }
        displaced.push(Vec4::new(moved[0], moved[1], moved[2], 1.0));
    }
    let positions = engine.upload(&displaced)?;
    cage.with_positions(engine, positions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_geonodes_gpu::{Topology, Vec2, Vec3};

    fn stock_clouds(noise_size: f32, depth: u32, hard: bool) -> Clouds {
        Clouds {
            direction: Direction::Normal,
            strength: 1.0,
            midlevel: 0.0,
            scale: 1.0 / noise_size,
            detail: depth,
            hard,
            contrast: 1.0,
            bright: 1.0,
            clamp: false,
        }
    }

    fn sample_points() -> impl Iterator<Item = [f32; 3]> {
        (0..4_000).map(|i| {
            let t = i as f32;
            [t * 0.0731 - 146.0, 61.0 - t * 0.0417, t * 0.0293 - 40.0]
        })
    }

    #[test]
    fn clouds_are_repeatable_bounded_and_continuous() {
        for (depth, hard) in [(0, false), (2, false), (2, true), (30, false)] {
            let settings = stock_clouds(0.7, depth, hard);
            let (mut sum, mut low, mut high) = (0.0, f32::INFINITY, f32::NEG_INFINITY);
            for p in sample_points() {
                let v = settings.value(p);
                assert_eq!(v.to_bits(), settings.value(p).to_bits());
                assert!((0.0..=1.0).contains(&v), "{v} at {p:?}");
                (sum, low, high) = (sum + v, low.min(v), high.max(v));
            }
            let mean = sum / 4_000.0;
            let middle = if hard { 0.1..0.4 } else { 0.45..0.55 };
            assert!(middle.contains(&mean), "depth {depth} hard {hard}: {mean}");
            assert!(high - low > 0.4, "depth {depth} hard {hard}: {low}..{high}");
        }
        let settings = stock_clouds(0.7, 2, false);
        for p in sample_points() {
            let near = settings.value([p[0] + 1.0 / 4096.0, p[1], p[2]]);
            assert!((settings.value(p) - near).abs() < 0.01);
        }
    }

    #[test]
    fn size_stretches_the_pattern_and_contrast_and_brightness_grade_it() {
        for p in sample_points() {
            let base = stock_clouds(1.0, 3, false).value(p);
            let wide = stock_clouds(4.0, 3, false).value(p.map(|v| 4.0 * v));
            assert_eq!(base, wide);
            let mut graded = stock_clouds(1.0, 3, false);
            graded.contrast = 3.0;
            graded.bright = 1.2;
            let open = graded.value(p);
            assert!((open - (3.0 * (base - 0.5) + 0.7)).abs() < 1e-5);
            graded.clamp = true;
            assert_eq!(graded.value(p), open.clamp(0.0, 1.0));
        }
    }

    fn angle_weighted_normals(positions: &[Vec4], topology: &Topology) -> Vec<[f32; 3]> {
        fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        }
        fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }
        fn normalize(v: [f64; 3]) -> [f64; 3] {
            let length = dot(v, v).sqrt();
            [v[0] / length, v[1] / length, v[2] / length]
        }
        let point = |index: u32| {
            let p = positions[index as usize].truncate();
            [p.x as f64, p.y as f64, p.z as f64]
        };
        let mut sums = vec![[0.0; 3]; positions.len()];
        for face in topology.faces() {
            let origin = point(face[0]);
            let mut normal = [0.0; 3];
            for pair in face[1..].windows(2) {
                let a = sub(point(pair[0]), origin);
                let b = sub(point(pair[1]), origin);
                let n = cross(a, b);
                for k in 0..3 {
                    normal[k] += n[k];
                }
            }
            let normal = normalize(normal);
            for (corner, &vertex) in face.iter().enumerate() {
                let previous = face[(corner + face.len() - 1) % face.len()];
                let next = face[(corner + 1) % face.len()];
                let center = point(vertex);
                let u = normalize(sub(point(previous), center));
                let v = normalize(sub(point(next), center));
                let angle = dot(u, v).clamp(-1.0, 1.0).acos();
                for k in 0..3 {
                    sums[vertex as usize][k] += normal[k] * angle;
                }
            }
        }
        sums.into_iter()
            .map(|sum| {
                let n = normalize(sum);
                [n[0] as f32, n[1] as f32, n[2] as f32]
            })
            .collect()
    }

    #[test]
    fn apply_preserves_uvs_and_recomputes_angle_weighted_normals() -> anyhow::Result<()> {
        let engine = Engine::cpu();
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.2, 0.0, 0.0),
            Vec3::new(0.15, 0.8, 0.05),
            Vec3::new(0.2, 0.1, 0.9),
        ];
        let mut topology = Topology::default();
        for face in [&[0u32, 2, 1][..], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]] {
            topology.push(face);
        }
        let uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.25),
            Vec2::new(0.5, 1.0),
            Vec2::new(-0.25, 0.75),
        ];
        let before = Mesh::new(&engine, &positions, topology, &uvs)?;
        let settings = super::Clouds {
            direction: Direction::Normal,
            strength: 0.05,
            midlevel: 0.5,
            scale: 1.0 / 0.32,
            detail: 2,
            hard: false,
            contrast: 1.0,
            bright: 1.0,
            clamp: false,
        };
        let after = apply(&engine, &before, &settings)?;
        assert_eq!(engine.download(&before.uvs)?, engine.download(&after.uvs)?);
        assert_eq!(after.topology.indices, before.topology.indices);
        assert_eq!(after.topology.face_offsets, before.topology.face_offsets);

        let before_positions = engine.download(&before.positions)?;
        let before_normals = engine.download(&before.normals)?;
        let after_positions = engine.download(&after.positions)?;
        let after_normals = engine.download(&after.normals)?;
        let mut changed = false;
        for i in 0..before.vertex_count() {
            let p = before_positions[i].truncate();
            let n = before_normals[i].truncate();
            let delta = (settings.value(p.to_array()) - settings.midlevel) * settings.strength;
            let moved = p.to_array();
            let direction = n.to_array();
            let expected = [
                moved[0] + direction[0] * delta,
                moved[1] + direction[1] * delta,
                moved[2] + direction[2] * delta,
            ];
            let got = after_positions[i].truncate().to_array();
            for k in 0..3 {
                assert!((got[k] - expected[k]).abs() < 1e-6, "vertex {i}");
            }
            changed |= (after_normals[i].truncate() - n).length() > 1e-4;
        }
        assert!(changed, "displacement must update normals");

        let weighted = angle_weighted_normals(&after_positions, &after.topology);
        for i in 0..before.vertex_count() {
            let got = after_normals[i].truncate().to_array();
            let expected = weighted[i];
            let alignment = (0..3).map(|k| got[k] * expected[k]).sum::<f32>();
            assert!(alignment > 0.99999, "normal {i} is not angle weighted");
        }
        Ok(())
    }
}
