//! GPU rigid body baking. Positions in metres, quaternions in xyzw order.
use glam::{Quat, Vec3};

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
mod hull;
mod pack;
mod solver;
pub use solver::{estimate_bytes, solve};
