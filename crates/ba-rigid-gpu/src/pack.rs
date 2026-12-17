//! Host-side packing and validation for the rigid-body solver.
use crate::{Body, Settings, Shape};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use std::collections::HashMap;

/// Mirrors `Info` in layout.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Info {
    /// xyz box half size, or x radius and z capsule half_segment; w bounding radius.
    pub dim: [f32; 4],
    /// friction, restitution, linear damping, angular damping.
    pub mat: [f32; 4],
    /// Columns of local inverse inertia; w components hold COM offset xyz.
    pub inertia0: [f32; 4],
    pub inertia1: [f32; 4],
    pub inertia2: [f32; 4],
    /// shape, first triangle, triangle count, keyframes offset + 1.
    pub geo: [u32; 4],
}

pub(crate) struct Packed {
    pub states: Vec<[[f32; 4]; 4]>,
    pub info: Vec<Info>,
    pub triangles: Vec<[[f32; 4]; 3]>,
    pub keys: Vec<[f32; 4]>,
    pub radii: Vec<f32>,
}

fn check_vec3(v: Vec3, what: &str) -> Result<()> {
    if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
        bail!("{what} contains a non-finite component");
    }
    Ok(())
}

fn normalized_quat(q: Quat, what: &str) -> Result<Quat> {
    if !(q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()) {
        bail!("{what} contains a non-finite component");
    }
    let len = (q.x as f64 * q.x as f64
        + q.y as f64 * q.y as f64
        + q.z as f64 * q.z as f64
        + q.w as f64 * q.w as f64)
        .sqrt();
    if !len.is_finite() || len <= 1e-12 {
        bail!("{what} has zero or invalid length");
    }
    Ok(Quat::from_xyzw(
        (q.x as f64 / len) as f32,
        (q.y as f64 / len) as f32,
        (q.z as f64 / len) as f32,
        (q.w as f64 / len) as f32,
    ))
}

fn check_f32(v: f32, what: &str) -> Result<()> {
    if !v.is_finite() {
        bail!("{what} is not finite");
    }
    Ok(())
}

fn zero_inertia() -> [[f32; 3]; 3] {
    [[0.0; 3]; 3]
}

fn diagonal_inverse(ixx: f64, iyy: f64, izz: f64) -> Result<[[f32; 3]; 3]> {
    if !(ixx.is_finite() && iyy.is_finite() && izz.is_finite())
        || ixx <= 0.0
        || iyy <= 0.0
        || izz <= 0.0
    {
        bail!("degenerate inertia tensor");
    }
    let out = [
        [1.0 / ixx, 0.0, 0.0],
        [0.0, 1.0 / iyy, 0.0],
        [0.0, 0.0, 1.0 / izz],
    ];
    for row in out {
        for x in row {
            if !x.is_finite() {
                bail!("inertia tensor is not finite");
            }
        }
    }
    Ok([
        [out[0][0] as f32, out[0][1] as f32, out[0][2] as f32],
        [out[1][0] as f32, out[1][1] as f32, out[1][2] as f32],
        [out[2][0] as f32, out[2][1] as f32, out[2][2] as f32],
    ])
}

fn invert_symmetric(m: [[f64; 3]; 3]) -> Result<[[f32; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det <= 0.0 {
        bail!("inertia tensor is singular or not positive definite");
    }
    let inv_det = 1.0 / det;
    let inv = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ];
    for row in inv {
        for x in row {
            if !x.is_finite() {
                bail!("inverse inertia is not finite");
            }
        }
    }
    Ok([
        [inv[0][0] as f32, inv[0][1] as f32, inv[0][2] as f32],
        [inv[1][0] as f32, inv[1][1] as f32, inv[1][2] as f32],
        [inv[2][0] as f32, inv[2][1] as f32, inv[2][2] as f32],
    ])
}

struct SolidProps {
    com: Vec3,
    inv_inertia: [[f32; 3]; 3],
    bounding: f32,
}

fn validate_triangles(vertices: &[Vec3], faces: &[[u32; 3]], require_closed: bool) -> Result<bool> {
    if vertices.is_empty() {
        bail!("shape has no vertices");
    }
    for (i, v) in vertices.iter().enumerate() {
        check_vec3(*v, &format!("vertex {i}"))?;
    }
    if faces.is_empty() {
        bail!("shape has no faces");
    }
    let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        let n = vertices.len() as u32;
        if f[0] >= n || f[1] >= n || f[2] >= n {
            bail!("face {fi} has an out-of-range vertex index");
        }
        if f[0] == f[1] || f[1] == f[2] || f[0] == f[2] {
            bail!("face {fi} repeats a vertex index");
        }
        let a = vertices[f[0] as usize];
        let b = vertices[f[1] as usize];
        let c = vertices[f[2] as usize];
        let normal = (b - a).cross(c - a);
        let area2 = normal.length_squared();
        if !area2.is_finite() || area2 <= 0.0 {
            bail!("face {fi} is degenerate");
        }
        for (u, v) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            *directed.entry((u, v)).or_insert(0) += 1;
        }
    }
    let mut closed = true;
    for (&(u, v), &count) in &directed {
        if count != 1 {
            closed = false;
            break;
        }
        match directed.get(&(v, u)) {
            Some(&1) => {}
            _ => {
                closed = false;
                break;
            }
        }
    }
    if require_closed && !closed {
        bail!("shape must be a closed, consistently wound manifold");
    }
    Ok(closed)
}

fn signed_volume(vertices: &[Vec3], faces: &[[u32; 3]]) -> f64 {
    let mut vol = 0.0f64;
    for f in faces {
        let a = vertices[f[0] as usize].as_dvec3();
        let b = vertices[f[1] as usize].as_dvec3();
        let c = vertices[f[2] as usize].as_dvec3();
        vol += a.dot(b.cross(c)) / 6.0;
    }
    vol
}

fn solid_props(
    vertices: &[Vec3],
    faces: &[[u32; 3]],
    mass: f32,
    closed: bool,
) -> Result<SolidProps> {
    if !closed && mass > 0.0 {
        bail!("dynamic triangle mesh must be closed with consistent outward winding");
    }
    let vol = signed_volume(vertices, faces);
    if !vol.is_finite() {
        bail!("mesh volume is not finite");
    }
    if closed && vol <= 0.0 {
        bail!("shape winding is inward; faces must be counter-clockwise viewed from outside");
    }
    if mass <= 0.0 {
        // Static/kinematic bodies only need a valid bounding sphere and centroid.
        let mut com = Vec3::ZERO;
        if closed && vol > 0.0 {
            let mut csum = glam::DVec3::ZERO;
            for f in faces {
                let a = vertices[f[0] as usize].as_dvec3();
                let b = vertices[f[1] as usize].as_dvec3();
                let c = vertices[f[2] as usize].as_dvec3();
                let vt = a.dot(b.cross(c)) / 6.0;
                csum += vt * (a + b + c) / 4.0;
            }
            let c = csum / vol;
            com = Vec3::new(c.x as f32, c.y as f32, c.z as f32);
            check_vec3(com, "mesh centroid")?;
        }
        let mut bounding = 0.0f32;
        for v in vertices {
            let d = (*v - com).length();
            if d > bounding {
                bounding = d;
            }
        }
        if !bounding.is_finite() || bounding <= 0.0 {
            bail!("mesh has degenerate bounding radius");
        }
        return Ok(SolidProps {
            com,
            inv_inertia: zero_inertia(),
            bounding,
        });
    }

    if vol <= 0.0 {
        bail!("shape has non-positive volume");
    }
    let mut csum = glam::DVec3::ZERO;
    let mut second = [[0.0f64; 3]; 3];
    for f in faces {
        let a = vertices[f[0] as usize].as_dvec3();
        let b = vertices[f[1] as usize].as_dvec3();
        let c = vertices[f[2] as usize].as_dvec3();
        let vt = a.dot(b.cross(c)) / 6.0;
        csum += vt * (a + b + c) / 4.0;
        let s = a + b + c;
        let vs = [a, b, c, s];
        let scale = vt / 20.0;
        for i in 0..3 {
            for j in 0..3 {
                let mut prod = 0.0;
                for v in vs {
                    prod += v[i] * v[j];
                }
                second[i][j] += scale * prod;
            }
        }
    }
    let c = csum / vol;
    let com = Vec3::new(c.x as f32, c.y as f32, c.z as f32);
    check_vec3(com, "mesh centroid")?;
    // Mass density so that `second` becomes the mass-weighted second moment.
    let density = mass as f64 / vol;
    let m = mass as f64;
    let mut centered = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            centered[i][j] = second[i][j] * density - m * c[i] * c[j];
        }
    }
    let trace = centered[0][0] + centered[1][1] + centered[2][2];
    let inertia = [
        [trace - centered[0][0], -centered[0][1], -centered[0][2]],
        [-centered[1][0], trace - centered[1][1], -centered[1][2]],
        [-centered[2][0], -centered[2][1], trace - centered[2][2]],
    ];
    let inv_inertia = invert_symmetric(inertia)?;
    let mut bounding = 0.0f32;
    for v in vertices {
        let d = (*v - com).length();
        if d > bounding {
            bounding = d;
        }
    }
    if !bounding.is_finite() || bounding <= 0.0 {
        bail!("mesh has degenerate bounding radius");
    }
    Ok(SolidProps {
        com,
        inv_inertia,
        bounding,
    })
}

pub(crate) fn pack(bodies: &[Body], settings: Settings) -> Result<Packed> {
    let frames = settings.frames as usize;
    let mut packed = Packed {
        states: Vec::with_capacity(bodies.len()),
        info: Vec::with_capacity(bodies.len()),
        triangles: Vec::new(),
        keys: Vec::new(),
        radii: Vec::with_capacity(bodies.len()),
    };

    for (bi, body) in bodies.iter().enumerate() {
        let label = |s: &str| format!("body {bi} {s}");
        check_vec3(body.position, &label("position"))?;
        check_vec3(body.velocity, &label("velocity"))?;
        check_vec3(body.angular_velocity, &label("angular velocity"))?;
        let q = normalized_quat(body.rotation, &label("rotation"))?;

        if !body.mass.is_finite() || body.mass < 0.0 {
            bail!("body {bi} mass must be finite and non-negative");
        }
        check_f32(body.friction, &label("friction"))?;
        check_f32(body.restitution, &label("restitution"))?;
        check_f32(body.linear_damping, &label("linear damping"))?;
        check_f32(body.angular_damping, &label("angular damping"))?;
        if body.friction < 0.0 {
            bail!("body {bi} friction must be non-negative");
        }
        if body.restitution < 0.0 || body.restitution > 1.0 {
            bail!("body {bi} restitution must be in [0, 1]");
        }
        if body.linear_damping < 0.0 || body.angular_damping < 0.0 {
            bail!("body {bi} damping must be non-negative");
        }
        let has_keys = !body.keyframes.is_empty();
        if has_keys {
            if body.mass != 0.0 {
                bail!("body {bi} has keyframes but non-zero mass; kinematic bodies require mass=0");
            }
            if body.keyframes.len() != frames {
                bail!(
                    "body {bi} has {} keyframes, expected {} (settings.frames)",
                    body.keyframes.len(),
                    frames
                );
            }
        }
        let mass = body.mass as f64;

        let dim;
        let mut com = Vec3::ZERO;
        let mut inv_inertia = zero_inertia();
        let bounding;
        let shape_id: u32;
        let first_triangle = packed.triangles.len();

        match &body.shape {
            Shape::Sphere { radius } => {
                check_f32(*radius, &label("sphere radius"))?;
                if *radius <= 0.0 {
                    bail!("body {bi} sphere radius must be positive");
                }
                shape_id = 0;
                bounding = *radius;
                dim = [*radius, 0.0, 0.0, bounding];
                if mass > 0.0 {
                    let r = *radius as f64;
                    let i = 0.4 * mass * r * r;
                    inv_inertia = diagonal_inverse(i, i, i)?;
                }
            }
            Shape::Box { half } => {
                check_vec3(*half, &label("box half extents"))?;
                if half.x <= 0.0 || half.y <= 0.0 || half.z <= 0.0 {
                    bail!("body {bi} box half extents must be positive");
                }
                shape_id = 1;
                bounding = half.length();
                if !bounding.is_finite() || bounding <= 0.0 {
                    bail!("body {bi} box has invalid bounding radius");
                }
                dim = [half.x, half.y, half.z, bounding];
                if mass > 0.0 {
                    let hx = half.x as f64;
                    let hy = half.y as f64;
                    let hz = half.z as f64;
                    let ixx = mass / 3.0 * (hy * hy + hz * hz);
                    let iyy = mass / 3.0 * (hx * hx + hz * hz);
                    let izz = mass / 3.0 * (hx * hx + hy * hy);
                    inv_inertia = diagonal_inverse(ixx, iyy, izz)?;
                }
            }
            Shape::Capsule {
                radius,
                half_segment,
            } => {
                check_f32(*radius, &label("capsule radius"))?;
                check_f32(*half_segment, &label("capsule half segment"))?;
                if *radius <= 0.0 || *half_segment < 0.0 {
                    bail!(
                        "body {bi} capsule radius must be positive and half_segment non-negative"
                    );
                }
                shape_id = 2;
                bounding = *radius + *half_segment;
                if !bounding.is_finite() || bounding <= 0.0 {
                    bail!("body {bi} capsule has invalid bounding radius");
                }
                dim = [*radius, 0.0, *half_segment, bounding];
                if mass > 0.0 {
                    let r = *radius as f64;
                    let h = *half_segment as f64;
                    let pi = std::f64::consts::PI;
                    let r2 = r * r;
                    let r3 = r2 * r;
                    let r4 = r2 * r2;
                    let r5 = r4 * r;
                    let h2 = h * h;
                    let h3 = h2 * h;
                    let vol = pi * r2 * (2.0 * h + 4.0 * r / 3.0);
                    let izz_unit = pi * (h * r4 + 8.0 / 15.0 * r5);
                    let ixx_unit = pi
                        * (h * r4 / 2.0
                            + 2.0 / 3.0 * r2 * h3
                            + 8.0 / 15.0 * r5
                            + h * r4
                            + 4.0 / 3.0 * h2 * r3);
                    let ixx = mass * ixx_unit / vol;
                    let izz = mass * izz_unit / vol;
                    inv_inertia = diagonal_inverse(ixx, ixx, izz)?;
                }
            }
            Shape::Hull { vertices, faces } | Shape::Mesh { vertices, faces } => {
                let hull = matches!(body.shape, Shape::Hull { .. });
                if !hull && body.mass > 0.0 {
                    bail!("body {bi}: triangle mesh must be static or kinematic");
                }
                shape_id = if hull { 3 } else { 4 };
                let closed = validate_triangles(vertices, faces, hull)?;
                if hull {
                    crate::hull::validate(vertices, faces)?;
                }
                let props = solid_props(vertices, faces, body.mass, closed)?;
                com = props.com;
                inv_inertia = props.inv_inertia;
                bounding = props.bounding;
                dim = [bounding, 0.0, 0.0, bounding];
                for f in faces {
                    packed
                        .triangles
                        .push(f.map(|i| (vertices[i as usize] - com).extend(0.0).to_array()));
                }
            }
        }

        let tri_count = match &body.shape {
            Shape::Hull { faces, .. } | Shape::Mesh { faces, .. } => faces.len(),
            _ => 0,
        };
        if packed.triangles.len() > u32::MAX as usize {
            bail!("triangle buffer exceeds u32 indexing range");
        }
        let first_triangle_u32 = u32::try_from(first_triangle)
            .map_err(|_| anyhow::anyhow!("triangle offset exceeds u32 range"))?;
        let tri_count_u32 = u32::try_from(tri_count)
            .map_err(|_| anyhow::anyhow!("triangle count exceeds u32 range"))?;

        let key_offset_plus_one = if has_keys {
            if packed.keys.len() / 2 >= u32::MAX as usize {
                bail!("keyframe buffer exceeds u32 indexing range");
            }
            let start = packed.keys.len();
            let offset = u32::try_from(start + 1)
                .map_err(|_| anyhow::anyhow!("keyframe offset exceeds u32 range"))?;
            for (ki, pose) in body.keyframes.iter().enumerate() {
                check_vec3(pose.position, &label(&format!("keyframe {ki} position")))?;
                let kq =
                    normalized_quat(pose.rotation, &label(&format!("keyframe {ki} rotation")))?;
                let world_com = pose.position + kq * com;
                check_vec3(world_com, &label(&format!("keyframe {ki} COM")))?;
                packed
                    .keys
                    .push([world_com.x, world_com.y, world_com.z, 0.0]);
                packed.keys.push([kq.x, kq.y, kq.z, kq.w]);
            }
            offset
        } else {
            0
        };

        if !bounding.is_finite() || bounding <= 0.0 {
            bail!("body {bi} has invalid bounding radius");
        }
        if !dim.iter().all(|x| x.is_finite()) {
            bail!("body {bi} has non-finite shape dimensions");
        }

        // State: p is center of mass; q xyzw; v w sleep timer; w angular velocity.
        let com_world = body.position + q * com;
        check_vec3(com_world, &label("world COM"))?;
        let inv_mass = if body.mass > 0.0 {
            (1.0 / body.mass as f64) as f32
        } else {
            0.0
        };
        if !inv_mass.is_finite() {
            bail!("body {bi} inverse mass is not finite");
        }
        packed.states.push([
            [com_world.x, com_world.y, com_world.z, inv_mass],
            [q.x, q.y, q.z, q.w],
            [body.velocity.x, body.velocity.y, body.velocity.z, 0.0],
            [
                body.angular_velocity.x,
                body.angular_velocity.y,
                body.angular_velocity.z,
                0.0,
            ],
        ]);

        packed.info.push(Info {
            dim,
            mat: [
                body.friction,
                body.restitution,
                body.linear_damping,
                body.angular_damping,
            ],
            inertia0: [
                inv_inertia[0][0],
                inv_inertia[1][0],
                inv_inertia[2][0],
                com.x,
            ],
            inertia1: [
                inv_inertia[0][1],
                inv_inertia[1][1],
                inv_inertia[2][1],
                com.y,
            ],
            inertia2: [
                inv_inertia[0][2],
                inv_inertia[1][2],
                inv_inertia[2][2],
                com.z,
            ],
            geo: [
                shape_id,
                first_triangle_u32,
                tri_count_u32,
                key_offset_plus_one,
            ],
        });
        packed.radii.push(bounding);
    }

    // Final sanity sweep: no NaN/Inf may leave the packer.
    for (bi, info) in packed.info.iter().enumerate() {
        for arr in [
            info.dim,
            info.mat,
            info.inertia0,
            info.inertia1,
            info.inertia2,
        ] {
            if !arr.iter().all(|x| x.is_finite()) {
                bail!("body {bi} produced non-finite info");
            }
        }
    }
    for (ti, tri) in packed.triangles.iter().enumerate() {
        if !tri.iter().all(|v| v.iter().all(|x| x.is_finite())) {
            bail!("triangle {ti} contains a non-finite component");
        }
    }
    for (ki, key) in packed.keys.iter().enumerate() {
        if !key.iter().all(|x| x.is_finite()) {
            bail!("keyframe vec4 {ki} contains a non-finite component");
        }
    }
    for (bi, state) in packed.states.iter().enumerate() {
        if !state.iter().all(|v| v.iter().all(|x| x.is_finite())) {
            bail!("body {bi} state contains a non-finite component");
        }
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pose;

    fn approx(a: f32, b: f32, eps: f32) {
        assert!((a - b).abs() <= eps, "{a} != {b}");
    }

    #[test]
    fn sphere_and_box_mass_props() {
        let bodies = vec![
            Body::new(Shape::Sphere { radius: 2.0 }, Vec3::new(1.0, 2.0, 3.0), 5.0),
            Body::new(
                Shape::Box {
                    half: Vec3::new(1.0, 2.0, 3.0),
                },
                Vec3::ZERO,
                6.0,
            ),
        ];
        let p = pack(&bodies, Settings::default()).unwrap();
        assert_eq!(p.info[0].geo[0], 0);
        let inv_i = 1.0 / (0.4 * 5.0 * 4.0);
        approx(p.info[0].inertia0[0], inv_i, 1e-5);
        approx(p.info[0].inertia1[1], inv_i, 1e-5);
        approx(p.info[0].inertia2[2], inv_i, 1e-5);
        approx(p.radii[0], 2.0, 1e-6);
        approx(p.states[0][0][0], 1.0, 1e-6);
        approx(p.states[0][0][3], 0.2, 1e-6);
        let ixx = 6.0 / 3.0 * (4.0 + 9.0);
        approx(p.info[1].inertia0[0], 1.0 / ixx as f32, 1e-6);
        assert_eq!(p.info[1].geo[0], 1);
    }

    #[test]
    fn tetrahedron_centroid_and_inertia() {
        // Unit right tetrahedron: vertices at origin and the three unit axes.
        let vertices = vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let faces = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        let body = Body::new(
            Shape::Hull { vertices, faces },
            Vec3::new(10.0, 0.0, 0.0),
            1.0,
        );
        let p = pack(&[body], Settings::default()).unwrap();
        approx(p.info[0].inertia0[3], 0.25, 1e-6);
        approx(p.info[0].inertia1[3], 0.25, 1e-6);
        approx(p.info[0].inertia2[3], 0.25, 1e-6);
        approx(p.states[0][0][0], 10.25, 1e-6);
        // Centroidal inertia of this simplex is (1/80)*(6I + 11^T); its inverse has diag 14, offdiag -2.
        approx(p.info[0].inertia0[0], 14.0, 1e-4);
        approx(p.info[0].inertia0[1], -2.0, 1e-4);
        assert_eq!(p.triangles.len(), 4);
        assert_eq!(p.info[0].geo[1], 0);
        assert_eq!(p.info[0].geo[2], 4);
    }

    #[test]
    fn keyframes_are_packed() {
        let poses = vec![
            Pose {
                position: Vec3::new(1.0, 0.0, 0.0),
                rotation: Quat::IDENTITY,
            },
            Pose {
                position: Vec3::new(2.0, 0.0, 0.0),
                rotation: Quat::from_rotation_z(0.5),
            },
        ];
        let mut body = Body::new(Shape::Sphere { radius: 1.0 }, Vec3::ZERO, 0.0);
        body.keyframes = poses.clone();
        let settings = Settings {
            frames: 2,
            ..Settings::default()
        };
        let p = pack(&[body], settings).unwrap();
        assert_eq!(p.keys.len(), 4);
        assert_eq!(p.info[0].geo[3], 1);
        approx(p.keys[0][0], 1.0, 1e-6);
        approx(p.keys[2][0], 2.0, 1e-6);
        approx(p.keys[3][3], (0.25f32).cos(), 1e-5);
    }

    #[test]
    fn rejects_bad_input() {
        let bad = vec![
            Body::new(Shape::Sphere { radius: 0.0 }, Vec3::ZERO, 1.0),
            Body::new(
                Shape::Sphere { radius: 1.0 },
                Vec3::new(f32::NAN, 0.0, 0.0),
                1.0,
            ),
            Body::new(
                Shape::Box {
                    half: Vec3::new(1.0, -1.0, 1.0),
                },
                Vec3::ZERO,
                1.0,
            ),
        ];
        for b in bad {
            assert!(pack(&[b], Settings::default()).is_err());
        }
        let vertices = vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let inward = vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]];
        let hull = Body::new(
            Shape::Hull {
                vertices: vertices.clone(),
                faces: inward,
            },
            Vec3::ZERO,
            1.0,
        );
        assert!(pack(&[hull], Settings::default()).is_err());
        let oob = vec![[0, 1, 9]];
        let mesh = Body::new(
            Shape::Mesh {
                vertices,
                faces: oob,
            },
            Vec3::ZERO,
            0.0,
        );
        assert!(pack(&[mesh], Settings::default()).is_err());
    }
}
