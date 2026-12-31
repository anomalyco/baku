//! Pure-Blood GPU rigid-body solver façade over the engine GPU hook.

use anyhow::{Result, anyhow, ensure};
use glam::{Quat, Vec3};

use super::wire::{Reader, Writer};

#[derive(Clone, Debug)]
pub enum Shape {
    Sphere {
        radius: f32,
    },
    Box {
        half: Vec3,
    },
    Capsule {
        radius: f32,
        half_segment: f32,
    },
    Hull {
        vertices: Vec<Vec3>,
        faces: Vec<[u32; 3]>,
    },
    Mesh {
        vertices: Vec<Vec3>,
        faces: Vec<[u32; 3]>,
    },
}

impl Shape {
    /// Build a solid convex hull from points, independently of the source
    /// mesh topology.
    pub fn convex_hull(points: &[Vec3]) -> Result<Self> {
        let mut writer = Writer::new_with_header();
        writer.push_u64(u64::try_from(points.len()).expect("hull point count fits u64"));
        for point in points {
            writer.push_f32x3([point.x, point.y, point.z]);
        }
        let out = super::invoke(super::GPU_RIGID_CONVEX_HULL, &writer.into_vec())?;
        let mut reader = Reader::new_with_header(&out)?;
        let n_vertices = reader.read_count(12)?;
        let mut vertices = Vec::with_capacity(n_vertices);
        for _ in 0..n_vertices {
            vertices.push(Vec3::from_array(reader.read_f32x3()?));
        }
        let n_faces = reader.read_count(12)?;
        let mut faces = Vec::with_capacity(n_faces);
        for _ in 0..n_faces {
            faces.push(reader.read_u32x3()?);
        }
        reader.finish()?;
        Ok(Self::Hull { vertices, faces })
    }
}

#[derive(Clone, Debug)]
pub struct Body {
    pub shape: Shape,
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    /// Zero for static or kinematic bodies.
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    /// If nonempty, one world-space pose per output frame; requires mass=0.
    pub keyframes: Vec<Pose>,
}

impl Body {
    pub fn new(shape: Shape, position: Vec3, mass: f32) -> Self {
        Self {
            shape,
            position,
            mass,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            friction: 0.5,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            keyframes: vec![],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub frames: u32,
    pub fps: f32,
    pub gravity: Vec3,
    pub substeps: u32,
    pub iterations: u32,
    pub budget_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            frames: 120,
            fps: 24.,
            gravity: Vec3::new(0., 0., -9.81),
            substeps: 6,
            iterations: 4,
            budget_bytes: 1024 * 1024 * 1024,
        }
    }
}

fn quat_array(q: Quat) -> [f32; 4] {
    [q.x, q.y, q.z, q.w]
}

fn vec3_array(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn push_polyhedron(writer: &mut Writer, tag: u32, vertices: &[Vec3], faces: &[[u32; 3]]) {
    writer.push_u32(tag);
    writer.push_u64(u64::try_from(vertices.len()).expect("vertex count fits u64"));
    for vertex in vertices {
        writer.push_f32x3(vec3_array(*vertex));
    }
    writer.push_u64(u64::try_from(faces.len()).expect("face count fits u64"));
    for face in faces {
        writer.push_u32x3(*face);
    }
}

fn push_shape(writer: &mut Writer, shape: &Shape) {
    match shape {
        Shape::Sphere { radius } => {
            writer.push_u32(0);
            writer.push_f32(*radius);
        }
        Shape::Box { half } => {
            writer.push_u32(1);
            writer.push_f32x3(vec3_array(*half));
        }
        Shape::Capsule {
            radius,
            half_segment,
        } => {
            writer.push_u32(2);
            writer.push_f32(*radius);
            writer.push_f32(*half_segment);
        }
        Shape::Hull { vertices, faces } => push_polyhedron(writer, 3, vertices, faces),
        Shape::Mesh { vertices, faces } => push_polyhedron(writer, 4, vertices, faces),
    }
}

fn push_pose(writer: &mut Writer, pose: Pose) {
    writer.push_f32x3(vec3_array(pose.position));
    writer.push_f32x4(quat_array(pose.rotation));
}

fn push_body(writer: &mut Writer, body: &Body) {
    push_shape(writer, &body.shape);
    writer.push_f32x3(vec3_array(body.position));
    writer.push_f32x4(quat_array(body.rotation));
    writer.push_f32x3(vec3_array(body.velocity));
    writer.push_f32x3(vec3_array(body.angular_velocity));
    writer.push_f32(body.mass);
    writer.push_f32(body.friction);
    writer.push_f32(body.restitution);
    writer.push_f32(body.linear_damping);
    writer.push_f32(body.angular_damping);
    writer.push_u64(u64::try_from(body.keyframes.len()).expect("keyframe count fits u64"));
    for &keyframe in &body.keyframes {
        push_pose(writer, keyframe);
    }
}

fn push_settings(writer: &mut Writer, settings: &Settings) {
    writer.push_u32(settings.frames);
    writer.push_f32(settings.fps);
    writer.push_f32x3(vec3_array(settings.gravity));
    writer.push_u32(settings.substeps);
    writer.push_u32(settings.iterations);
    writer.push_u64(settings.budget_bytes);
}

fn push_solve_request(writer: &mut Writer, bodies: &[Body], settings: &Settings) {
    writer.push_u64(u64::try_from(bodies.len()).expect("body count fits u64"));
    for body in bodies {
        push_body(writer, body);
    }
    push_settings(writer, settings);
}

fn decode_poses(
    out: &[u8],
    expected_frames: usize,
    expected_bodies: usize,
) -> Result<Vec<Vec<Pose>>> {
    let mut reader = Reader::new_with_header(out)?;
    let frames = reader.read_u64()?;
    let bodies = reader.read_u64()?;
    let frames = usize::try_from(frames)
        .map_err(|_| anyhow!("rigid solve frame count exceeds usize"))?;
    let bodies = usize::try_from(bodies)
        .map_err(|_| anyhow!("rigid solve body count exceeds usize"))?;
    ensure!(
        frames == expected_frames,
        "rigid solve frame count mismatch: expected {expected_frames}, got {frames}"
    );
    ensure!(
        bodies == expected_bodies,
        "rigid solve body count mismatch: expected {expected_bodies}, got {bodies}"
    );
    ensure!(
        frames > 0 && bodies > 0,
        "rigid solve response must have non-zero frame and body counts (got {frames}x{bodies})"
    );
    let count = frames
        .checked_mul(bodies)
        .ok_or_else(|| anyhow!("rigid solve frame * body count overflow"))?;
    let pose_bytes = count
        .checked_mul(28)
        .ok_or_else(|| anyhow!("rigid solve pose payload length overflow"))?;
    ensure!(
        pose_bytes <= reader.remaining(),
        "truncated rigid solve poses: need {pose_bytes} bytes, {} remaining",
        reader.remaining()
    );
    let mut poses = Vec::with_capacity(count);
    for _ in 0..count {
        let position = Vec3::from_array(reader.read_f32x3()?);
        let rotation = Quat::from_array(reader.read_f32x4()?);
        poses.push(Pose { position, rotation });
    }
    reader.finish()?;
    let mut rows = Vec::with_capacity(frames);
    for frame in 0..frames {
        let start = frame
            .checked_mul(bodies)
            .ok_or_else(|| anyhow!("rigid solve row offset overflow"))?;
        let end = start
            .checked_add(bodies)
            .ok_or_else(|| anyhow!("rigid solve row end overflow"))?;
        let row = poses
            .get(start..end)
            .ok_or_else(|| anyhow!("rigid solve row out of range"))?;
        rows.push(row.to_vec());
    }
    Ok(rows)
}

/// Conservative working set, including staging and retained transforms.
pub fn estimate_bytes(bodies: &[Body], settings: Settings) -> Result<u64> {
    let mut writer = Writer::new_with_header();
    push_solve_request(&mut writer, bodies, &settings);
    let out = super::invoke(super::GPU_RIGID_ESTIMATE, &writer.into_vec())?;
    let mut reader = Reader::new_with_header(&out)?;
    let bytes = reader.read_u64()?;
    reader.finish()?;
    Ok(bytes)
}

pub fn solve(bodies: &[Body], settings: Settings) -> Result<Vec<Vec<Pose>>> {
    let mut writer = Writer::new_with_header();
    push_solve_request(&mut writer, bodies, &settings);
    let out = super::invoke(super::GPU_RIGID_SOLVE, &writer.into_vec())?;
    let expected_frames = usize::try_from(settings.frames)
        .map_err(|_| anyhow!("rigid solve frame count exceeds usize"))?;
    decode_poses(&out, expected_frames, bodies.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose_response(frames: u64, bodies: u64, poses: usize) -> Vec<u8> {
        let mut writer = Writer::new_with_header();
        writer.push_u64(frames);
        writer.push_u64(bodies);
        for _ in 0..poses {
            writer.push_f32x3([0.; 3]);
            writer.push_f32x4([0., 0., 0., 1.]);
        }
        writer.into_vec()
    }

    #[test]
    fn decode_poses_rejects_frame_and_body_mismatch() {
        let out = pose_response(1, 2, 2);
        assert!(decode_poses(&out, 1, 1).is_err());
        assert!(decode_poses(&out, 2, 2).is_err());
        assert!(decode_poses(&out, 1, 2).is_ok());
    }

    #[test]
    fn decode_poses_rejects_truncated_payload() {
        let out = pose_response(2, 2, 1);
        assert!(decode_poses(&out, 2, 2).is_err());
    }

    #[test]
    fn decode_poses_rejects_zero_frame_or_body_counts_without_allocating() {
        let huge_frames_zero_bodies = pose_response(u64::from(u32::MAX), 0, 0);
        assert_eq!(huge_frames_zero_bodies.len(), 24);
        assert!(
            decode_poses(&huge_frames_zero_bodies, u32::MAX as usize, 0).is_err()
        );
        let zero_frames_one_body = pose_response(0, 1, 0);
        assert_eq!(zero_frames_one_body.len(), 24);
        assert!(decode_poses(&zero_frames_one_body, 0, 1).is_err());
    }
}
