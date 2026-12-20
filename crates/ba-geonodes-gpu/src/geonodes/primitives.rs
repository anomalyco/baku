use crate::det::DetHashMap;
use crate::{Engine, Mesh, Result, Topology, Vec2, Vec3, check_size, ensure};
use std::f32::consts::{PI, TAU};
type Profile = Box<dyn Fn(u32) -> (f32, f32)>;
#[derive(Clone, Debug)]
pub enum MeshPrimitive {
    Cube {
        size: Vec3,
    },
    Grid {
        vertices: [u32; 2],
        size: Vec2,
    },
    UVSphere {
        segments: u32,
        rings: u32,
        radius: f32,
    },
    IcoSphere {
        subdivisions: u32,
        radius: f32,
    },
    Cylinder {
        vertices: u32,
        radius: f32,
        depth: f32,
    },
    Cone {
        vertices: u32,
        radius_bottom: f32,
        radius_top: f32,
        depth: f32,
    },
    Torus {
        major_segments: u32,
        minor_segments: u32,
        major_radius: f32,
        minor_radius: f32,
    },
}
const PHI: f32 = f32::from_bits(0x3fcf_1bbd);
const ICO_V: [[f32; 3]; 12] = [
    [-1.0, PHI, 0.0],
    [1.0, PHI, 0.0],
    [-1.0, -PHI, 0.0],
    [1.0, -PHI, 0.0],
    [0.0, -1.0, PHI],
    [0.0, 1.0, PHI],
    [0.0, -1.0, -PHI],
    [0.0, 1.0, -PHI],
    [PHI, 0.0, -1.0],
    [PHI, 0.0, 1.0],
    [-PHI, 0.0, -1.0],
    [-PHI, 0.0, 1.0],
];
const ICO_F: [[u32; 3]; 20] = [
    [0, 11, 5],
    [0, 5, 1],
    [0, 1, 7],
    [0, 7, 10],
    [0, 10, 11],
    [1, 5, 9],
    [5, 11, 4],
    [11, 10, 2],
    [10, 7, 6],
    [7, 1, 8],
    [3, 9, 4],
    [3, 4, 2],
    [3, 2, 6],
    [3, 6, 8],
    [3, 8, 9],
    [4, 9, 5],
    [2, 4, 11],
    [6, 2, 10],
    [8, 6, 7],
    [9, 8, 1],
];

impl MeshPrimitive {
    pub fn build(&self, e: &Engine) -> Result<Mesh> {
        let mut p = Vec::new();
        let mut uv = Vec::new();
        let mut t = Topology::default();
        let positive = |x: f32| x.is_finite() && x > 0.;
        let circle = |i: u32, n: u32| Vec2::from_angle(TAU * (i as f32 / n as f32));
        match *self {
            Self::Cube { size } => {
                ensure!(
                    size.is_finite() && size.min_element() > 0.,
                    "invalid cube size"
                );
                for i in 0..8 {
                    let xyz = Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32);
                    p.push((xyz - Vec3::splat(0.5)) * size);
                    uv.push(xyz.truncate());
                }
                for f in [
                    [0, 2, 3, 1],
                    [0, 1, 5, 4],
                    [4, 5, 7, 6],
                    [2, 6, 7, 3],
                    [0, 4, 6, 2],
                    [1, 3, 7, 5],
                ] {
                    t.push(&f);
                }
            }
            Self::Grid {
                vertices: [nx, ny],
                size,
            } => {
                ensure!(
                    nx >= 2 && ny >= 2 && size.is_finite() && size.min_element() > 0.,
                    "invalid grid"
                );
                check_size(nx as usize * ny as usize)?;
                let steps = Vec2::new((nx - 1) as f32, (ny - 1) as f32);
                for x in 0..nx {
                    for y in 0..ny {
                        let ij = Vec2::new(x as f32, y as f32);
                        p.push(((ij - steps * 0.5) * (size / steps)).extend(0.));
                        uv.push(ij / steps);
                        if x + 1 < nx && y + 1 < ny {
                            let a = x * ny + y;
                            t.push(&[a, a + ny, a + ny + 1, a + 1]);
                        }
                    }
                }
            }
            Self::IcoSphere {
                subdivisions,
                radius,
            } => {
                ensure!(
                    (1..=9).contains(&subdivisions) && positive(radius),
                    "invalid icosphere"
                );
                p.extend(ICO_V.map(|v| Vec3::from_array(v).normalize()));
                let mut faces = ICO_F.to_vec();
                for _ in 1..subdivisions {
                    let mut cache: DetHashMap<(u32, u32), u32> = DetHashMap::default();
                    let mut midpoint = |a: u32, b: u32| {
                        *cache.entry((a.min(b), a.max(b))).or_insert_with(|| {
                            p.push((p[a as usize] + p[b as usize]).normalize());
                            p.len() as u32 - 1
                        })
                    };
                    let mut next = Vec::with_capacity(faces.len() * 4);
                    for [a, b, c] in faces {
                        let (x, y, z) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
                        next.extend([[a, x, z], [b, y, x], [c, z, y], [x, y, z]]);
                    }
                    faces = next;
                }
                for v in &mut p {
                    uv.push(Vec2::new(v.y.atan2(v.x) / TAU + 0.5, v.z.asin() / PI + 0.5));
                    *v *= radius;
                }
                for f in faces {
                    t.push(&f)
                }
            }
            Self::Torus {
                major_segments: n,
                minor_segments: m,
                major_radius: r,
                minor_radius: h,
            } => {
                ensure!(
                    n >= 3 && m >= 3 && positive(r) && positive(h) && h < r,
                    "invalid torus"
                );
                check_size(n as usize * m as usize)?;
                for i in 0..n {
                    for j in 0..m {
                        let q = circle(j, m) * h;
                        p.push((circle(i, n) * (r + q.x)).extend(q.y));
                        uv.push(Vec2::new(i as f32 / n as f32, j as f32 / m as f32));
                        let a = i * m;
                        let b = (i + 1) % n * m;
                        let k = (j + 1) % m;
                        t.push(&[a + j, b + j, b + k, a + k]);
                    }
                }
            }
            Self::Cylinder {
                vertices,
                radius,
                depth,
            } => {
                return Self::Cone {
                    vertices,
                    radius_bottom: radius,
                    radius_top: radius,
                    depth,
                }
                .build(e);
            }
            Self::Cone { .. } | Self::UVSphere { .. } => {
                // Revolve a bottom-to-top profile. A zero-radius end is one
                // shared pole, not a ring of coincident boundary vertices.
                let (n, rings, profile): (u32, u32, Profile) = match *self {
                    Self::Cone {
                        vertices,
                        radius_bottom: a,
                        radius_top: b,
                        depth,
                    } => {
                        ensure!(
                            a.is_finite()
                                && b.is_finite()
                                && a >= 0.
                                && b >= 0.
                                && a.max(b) > 0.
                                && positive(depth),
                            "invalid cone"
                        );
                        (
                            vertices,
                            1,
                            Box::new(move |i| {
                                if i == 0 {
                                    (a, -depth * 0.5)
                                } else {
                                    (b, depth * 0.5)
                                }
                            }),
                        )
                    }
                    Self::UVSphere {
                        segments,
                        rings,
                        radius,
                    } => {
                        ensure!(rings >= 2 && positive(radius), "invalid sphere");
                        (
                            segments,
                            rings,
                            Box::new(move |i| {
                                let (s, c) = (PI * i as f32 / rings as f32).sin_cos();
                                (
                                    if i == 0 || i == rings { 0. } else { s * radius },
                                    -c * radius,
                                )
                            }),
                        )
                    }
                    _ => unreachable!(),
                };
                ensure!(n >= 3, "need at least three segments");
                check_size(n as usize * (rings as usize + 1))?;
                let mut prev = None;
                for i in 0..=rings {
                    let (radius, z) = profile(i);
                    let start = p.len() as u32;
                    let pole = radius == 0.;
                    for j in 0..if pole { 1 } else { n } {
                        p.push((circle(j, n) * radius).extend(z));
                        uv.push(Vec2::new(j as f32 / n as f32, i as f32 / rings as f32));
                    }
                    if let Some((base, prev_pole)) = prev {
                        for j in 0..n {
                            let k = (j + 1) % n;
                            if prev_pole {
                                t.push(&[base, start + k, start + j]);
                            } else if pole {
                                t.push(&[base + j, base + k, start]);
                            } else {
                                t.push(&[base + j, base + k, start + k, start + j]);
                            }
                        }
                    }
                    if !pole && (i == 0 || i == rings) {
                        let mut cap: Vec<_> = (start..start + n).collect();
                        if i == 0 {
                            cap.reverse();
                        }
                        t.push(&cap);
                    }
                    prev = Some((start, pole));
                }
            }
        }
        Mesh::new(e, &p, t, &uv)
    }
}
