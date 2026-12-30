//! Displace modifiers with RGB-to-XYZ direction driven by a Clouds texture
//! with the Blender Original basis.
//! The texture uses global or local coordinates independently of the
//! displacement direction. Grayscale Tex values populate all RGB channels.

use super::{Blend, Cage, Engine, Object, Result, Vec3, ensure};
use ba_blend::noise::{Basis, turbulence};
use glam::Mat4;

pub(super) struct Displacement {
    coordinates: Mat4,
    scale: f32,
    strength: f32,
    midlevel: f32,
    contrast: f32,
    bright: f32,
    clamp: bool,
    hard: bool,
    pub(super) depth: u32,
}

pub(super) fn decode(file: &Blend<'_>, object: &Object, old: u64) -> Option<Displacement> {
    let m = file.get(old)?;
    let tex = m.follow("texture")?;
    if m.ty() != "DisplaceModifierData"
        || m.int("direction") != 4
        || m.int("space") != 0
        || !m.string("defgrp_name").is_empty()
        || tex.ty() != "Tex"
        || tex.int("use_nodes") != 0
        || tex.int("type") != 1
        || tex.int("noisebasis") != 0
        || tex.int("stype") != 0
        || tex.int("flag") & 1 != 0
        || !matches!(tex.int("noisetype"), 0 | 1)
        || !(0..=30).contains(&tex.int("noisedepth"))
    {
        return None;
    }
    let coordinates = match m.int("texmapping") {
        0 => Mat4::IDENTITY,
        1 => Mat4::from_cols_array_2d(&object.matrix_world),
        _ => return None,
    };
    let scale = tex.float("noisesize").recip();
    if !coordinates.is_finite() || !scale.is_finite() || scale <= 0. {
        return None;
    }
    Some(Displacement {
        coordinates,
        scale,
        strength: m.float("strength"),
        midlevel: m.float("midlevel"),
        contrast: tex.float("contrast"),
        bright: tex.float("bright"),
        clamp: tex.int("flag") & (1 << 10) == 0,
        hard: tex.int("noisetype") == 1,
        depth: tex.int("noisedepth") as u32,
    })
}

impl Displacement {
    fn value(&self, p: Vec3) -> Result<f32> {
        let p = p * self.scale;
        ensure!(
            (p * (1u32 << self.depth) as f32).is_finite(),
            "invalid texture coordinate"
        );
        let clouds = turbulence(p.to_array(), self.depth, self.hard, Basis::Bold);
        let value = (clouds - 0.5) * self.contrast + self.bright - 0.5;
        Ok(if self.clamp {
            value.clamp(0., 1.)
        } else {
            value
        })
    }

    pub(super) fn apply(&self, engine: &Engine, mesh: &Cage) -> Result<Cage> {
        let positions = mesh.positions.cpu()?;
        let mut output = Vec::with_capacity(positions.len());
        for &p in positions {
            let value = self.value((self.coordinates * p).truncate())?;
            let q = p.truncate() + Vec3::splat((value - self.midlevel) * self.strength);
            ensure!(q.is_finite(), "invalid displacement");
            output.push(q.extend(1.));
        }
        mesh.with_positions(engine, engine.upload_owned(output)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_geonodes_gpu::{Topology, Vec2};

    fn strip(engine: &Engine) -> Result<(Vec<Vec3>, Cage)> {
        let mut positions = Vec::new();
        let mut topology = Topology::default();
        for i in 0..200u32 {
            let x = i as f32 * 0.37 - 31.0;
            positions.extend([Vec3::new(x, 0.3, -1.7), Vec3::new(x, 1.1, -1.2)]);
            if i > 0 {
                topology.push(&[2 * i - 2, 2 * i, 2 * i + 1, 2 * i - 1]);
            }
        }
        let uvs = vec![Vec2::ZERO; positions.len()];
        let mesh = Cage::new(engine, &positions, topology, &uvs)?;
        Ok((positions, mesh))
    }

    fn offsets(d: &Displacement, positions: &[Vec3], mesh: &Cage) -> Result<Vec<f32>> {
        let engine = Engine::cpu();
        let moved = d.apply(&engine, mesh)?;
        let moved = moved.positions.cpu()?;
        positions
            .iter()
            .zip(moved)
            .map(|(p, q)| {
                let step = q.truncate() - *p;
                ensure!((step - Vec3::splat(step.x)).abs().max_element() < 1e-5);
                Ok(step.x)
            })
            .collect()
    }

    #[test]
    fn gray_clouds_move_every_axis_alike_within_the_strength() -> Result<()> {
        let engine = Engine::cpu();
        let (positions, mesh) = strip(&engine)?;
        for hard in [false, true] {
            let mut d = Displacement {
                coordinates: Mat4::IDENTITY,
                scale: 1.3,
                strength: 0.4,
                midlevel: 0.5,
                contrast: 1.,
                bright: 1.,
                clamp: false,
                hard,
                depth: 2,
            };
            let steps = offsets(&d, &positions, &mesh)?;
            assert!(steps.iter().all(|s| s.abs() <= 0.2 + 1e-5));
            let low = steps.iter().copied().fold(f32::INFINITY, f32::min);
            let high = steps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(high - low > 0.08, "hard {hard}: {low}..{high}");
            assert_eq!(steps, offsets(&d, &positions, &mesh)?);

            // Texture coordinates of another object move the pattern only.
            d.coordinates = Mat4::from_translation(Vec3::new(3.4, -1.6, 0.7));
            assert_ne!(steps, offsets(&d, &positions, &mesh)?);

            d.scale = f32::MAX;
            assert!(d.apply(&engine, &mesh).is_err());
        }
        Ok(())
    }
}
