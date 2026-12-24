//! Pure-Rust geometry, solid modeling, CSG boolean, modifier, and topology helpers.
//!
//! Zero script VM dependency; consumed directly by `ba-ffi` (and Blood programs via
//! `bindings/blood/model.blood`).
#![forbid(unsafe_code)]

pub mod boolean;
pub mod modifiers;
pub mod primitives;
pub mod shape;
pub mod text;
pub mod topology;

pub use shape::model;

use anyhow::{Context, Result};
use glam::{EulerRot, Mat4, Quat};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, thiserror::Error)]
#[error("FallbackRequired: {reason}")]
pub struct FallbackRequired {
    pub reason: String,
}

pub(crate) fn fallback(reason: impl Into<String>) -> anyhow::Error {
    FallbackRequired {
        reason: reason.into(),
    }
    .into()
}

pub(crate) fn only(p: &Value, keys: &[&str]) -> Result<()> {
    for key in p.as_object().context("expected an options object")?.keys() {
        if !keys.contains(&key.as_str()) {
            return Err(fallback(format!("unsupported option: {key}")));
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Geometry {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Document {
    pub(crate) meshes: Vec<Object>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Object {
    pub(crate) name: String,
    pub(crate) transform: Transform,
    pub(crate) geometry: Geometry,
    pub(crate) material: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Transform {
    pub(crate) location: [f32; 3],
    #[serde(alias = "rotation_euler")]
    pub(crate) rotation: [f32; 3],
    pub(crate) scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            location: [0.; 3],
            rotation: [0.; 3],
            scale: [1.; 3],
        }
    }
}

impl Transform {
    pub(crate) fn matrix(&self) -> Mat4 {
        let [x, y, z] = self.rotation;
        Mat4::from_scale_rotation_translation(
            self.scale.into(),
            Quat::from_euler(EulerRot::ZYX, z, y, x),
            self.location.into(),
        )
    }
}

pub(crate) const CUBE_QUADS: [[u32; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
];

pub(crate) fn unit_cube() -> Geometry {
    let s = 0.5_f32;
    let positions = vec![
        [-s, -s, -s],
        [s, -s, -s],
        [s, s, -s],
        [-s, s, -s],
        [-s, -s, s],
        [s, -s, s],
        [s, s, s],
        [-s, s, s],
    ];
    let indices = CUBE_QUADS
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect();
    Geometry { positions, indices }
}

pub(crate) fn unit_plane() -> Geometry {
    let s = 0.5_f32;
    Geometry {
        positions: vec![[-s, -s, 0.], [s, -s, 0.], [s, s, 0.], [-s, s, 0.]],
        indices: vec![[0, 1, 2], [0, 2, 3]],
    }
}