use super::*;

pub(super) fn noise(p: Vec3, seed: u32) -> f32 {
    let cell = p.floor();
    let t = p - cell;
    let t = t * t * (Vec3::splat(3.) - 2. * t);
    let mut total = 0.;
    for i in 0..8 {
        let mut h = seed;
        let mut weight = 1.;
        for axis in 0..3 {
            let high = (i >> axis) & 1;
            weight *= if high == 1 { t[axis] } else { 1. - t[axis] };
            h = (h ^ (cell[axis] as i32 as u32).wrapping_add(high)).wrapping_mul(0x9e3779b1);
            h ^= h >> 16;
        }
        h = (h ^ 0x85ebca6b).wrapping_mul(0xc2b2ae35);
        total += weight * (h as i32 as f32 / 2147483648.);
    }
    total
}

impl Mesh {
    pub(super) fn relax(&mut self, ids: &BTreeSet<usize>, factor: f32, iterations: usize) {
        let mut neighbors = vec![vec![]; self.positions.len()];
        for &[a, b] in &self.edges {
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
        for _ in 0..iterations {
            let old = self.positions.clone();
            for &i in ids {
                let adj = &neighbors[i];
                if !adj.is_empty() {
                    let mean = adj.iter().map(|&j| old[j]).sum::<Vec3>() / adj.len() as f32;
                    self.positions[i] = old[i].lerp(mean, factor);
                }
            }
        }
    }

    pub(super) fn deform(&mut self, name: &str, op: &Value, ids: &BTreeSet<usize>) -> Result<()> {
        let center = vector(op, "center", Vec3::ZERO)?;
        match name {
            "smooth" => self.relax(
                ids,
                number(op, "factor", 0.5),
                positive_count(op, "iterations", 1)?,
            ),
            "transform" | "scale_verts" => {
                let mut scale = vector(op, "scale", Vec3::ONE)?;
                let mask = op["axis_mask"].as_str().unwrap_or("xyz");
                for (i, c) in "xyz".chars().enumerate() {
                    if !mask.contains(c) {
                        scale[i] = 1.;
                    }
                }
                let r = vector(op, "rotate_degrees", Vec3::ZERO)? * std::f32::consts::PI / 180.;
                let rotation = glam::Quat::from_euler(glam::EulerRot::ZYX, r.z, r.y, r.x);
                let translate = vector(op, "translate", Vec3::ZERO)?;
                for &i in ids {
                    self.positions[i] =
                        center + translate + rotation * ((self.positions[i] - center) * scale);
                }
                self.attrs.transform_linear(ids, rotation, scale);
            }
            "gaussian_deform" => {
                let radius = number(op, "radius", 0.5);
                ensure!(radius.is_finite() && radius > 0., "invalid radius");
                let normals = self.normals();
                let offset = vector(op, "offset", Vec3::ZERO)?;
                let along = flag(op, "along_normal", op.get("offset").is_none());
                for &i in ids {
                    let weight = (-((self.positions[i] - center) / radius).length_squared()).exp();
                    let delta = if along {
                        normals[i] * number(op, "delta", 0.)
                    } else {
                        offset
                    };
                    self.positions[i] += delta * weight;
                }
            }
            "noise_displace" => {
                let normals = self.normals();
                let seed = seed(op)?;
                let freq = number(op, "scale", 1.);
                let dir = vector(op, "direction", Vec3::Z)?.normalize_or_zero();
                let octaves = count(op, "octaves", 4, 12)?;
                for &i in ids {
                    let mut p = self.positions[i] * freq;
                    let mut amp = 1.;
                    let mut sum = 0.;
                    let mut norm = 0.;
                    for _ in 0..octaves {
                        norm += amp;
                        sum += noise(p, seed) * amp;
                        p *= 2.;
                        amp *= 0.5;
                    }
                    let axis = if flag(op, "along_normal", true) {
                        normals[i]
                    } else {
                        dir
                    };
                    self.positions[i] += axis * (sum / norm * number(op, "strength", 0.1));
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}
