use crate::{Engine, Mesh, Result, Vec2, Vec3, Vec4, ensure, noise};

#[derive(Clone, Debug)]
pub enum Texture {
    Noise {
        scale: f32,
        detail: u32,
        roughness: f32,
    },
    Voronoi {
        scale: f32,
    },
    Wave {
        scale: f32,
        distortion: f32,
        phase: f32,
    },
    /// Row-major grayscale samples, bilinear filtering with clamped UVs.
    Height {
        size: [u32; 2],
        pixels: Vec<f32>,
    },
}

#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum Direction {
    Normal,
    X,
    Y,
    Z,
}

#[derive(Clone, Debug)]
pub struct Displace {
    pub texture: Texture,
    pub direction: Direction,
    pub strength: f32,
    pub midlevel: f32,
}

impl Texture {
    fn sample(&self, p: Vec3, uv: Vec2) -> f32 {
        match *self {
            Self::Noise {
                scale,
                detail,
                roughness,
            } => noise::noise3d(p * scale, detail, roughness),
            Self::Voronoi { scale } => noise::voronoi3d(p * scale),
            Self::Wave {
                scale,
                distortion,
                phase,
            } => 0.5 + 0.5 * (p.x * scale + distortion * (p.y * scale).sin() + phase).sin(),
            Self::Height {
                size: [w, h],
                ref pixels,
            } => {
                let xy =
                    uv.clamp(Vec2::ZERO, Vec2::ONE) * Vec2::new((w - 1) as f32, (h - 1) as f32);
                let x = xy.x as u32;
                let y = xy.y as u32;
                let t = xy.fract();
                let row = |j: u32| {
                    let a = pixels[(j * w + x) as usize];
                    let b = pixels[(j * w + (x + 1).min(w - 1)) as usize];
                    a + (b - a) * t.x
                };
                let a = row(y);
                a + (row((y + 1).min(h - 1)) - a) * t.y
            }
        }
    }
}

impl Displace {
    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        self.validate()?;
        m.validate()?;
        if m.vertex_count() == 0 || self.strength == 0. {
            return Ok(m.clone());
        }
        let out = if e.is_gpu() {
            let (params, image): ([f32; 4], &[f32]) = match &self.texture {
                Texture::Noise {
                    scale,
                    detail,
                    roughness,
                } => ([0., *scale, *detail as f32, *roughness], &[0.]),
                Texture::Voronoi { scale } => ([1., *scale, 0., 0.], &[0.]),
                Texture::Wave {
                    scale,
                    distortion,
                    phase,
                } => ([2., *scale, *distortion, *phase], &[0.]),
                Texture::Height {
                    size: [w, h],
                    pixels,
                } => ([3., *w as f32, *h as f32, 0.], pixels),
            };
            let constants = e.upload(&[
                params,
                [
                    self.strength,
                    self.midlevel,
                    self.direction as u32 as f32,
                    0.,
                ],
            ])?;
            let image = e.upload(image)?;
            let dst = e.alloc(m.vertex_count())?;
            let source = [noise::WGSL, include_str!("displace.wgsl")].join("\n");
            e.dispatch(
                "displace",
                &source,
                m.vertex_count(),
                &[&m.positions, &m.normals, &m.uvs, &constants, &image, &dst],
            )?;
            dst
        } else {
            let normals = m.normals.cpu()?;
            let uvs = m.uvs.cpu()?;
            let mut positions = Vec::with_capacity(m.vertex_count());
            for (i, p) in m.positions.cpu()?.iter().enumerate() {
                let dir = match self.direction {
                    Direction::Normal => normals[i].truncate(),
                    Direction::X => Vec3::X,
                    Direction::Y => Vec3::Y,
                    Direction::Z => Vec3::Z,
                };
                let offset =
                    self.strength * (self.texture.sample(p.truncate(), uvs[i]) - self.midlevel);
                positions.push(Vec4::from((p.truncate() + dir * offset, 1.)));
            }
            e.upload(&positions)?
        };
        m.with_positions(e, out)
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.strength.is_finite() && self.midlevel.is_finite(),
            "invalid displacement"
        );
        let valid = match &self.texture {
            Texture::Noise {
                scale,
                detail,
                roughness,
            } => scale.is_finite() && *detail <= 15 && (0.0..=1.0).contains(roughness),
            Texture::Voronoi { scale } => scale.is_finite(),
            Texture::Wave {
                scale,
                distortion,
                phase,
            } => scale.is_finite() && distortion.is_finite() && phase.is_finite(),
            Texture::Height {
                size: [w, h],
                pixels,
            } => {
                *w > 0
                    && *h > 0
                    && w.checked_mul(*h)
                        .is_some_and(|n| n as usize == pixels.len() && n <= 16_777_216)
                    && pixels.iter().all(|v| v.is_finite())
            }
        };
        ensure!(valid, "invalid texture parameters");
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_noise_parameters() {
        let d = Displace {
            texture: Texture::Noise {
                scale: 1.0,
                detail: 64,
                roughness: 0.5,
            },
            direction: Direction::Normal,
            strength: 1.0,
            midlevel: 0.5,
        };
        assert!(d.validate().is_err());
    }

    #[test]
    fn rejects_non_finite_strength() {
        let d = Displace {
            texture: Texture::Voronoi { scale: 1.0 },
            direction: Direction::X,
            strength: f32::NAN,
            midlevel: 0.0,
        };
        assert!(d.validate().is_err());
    }
}
