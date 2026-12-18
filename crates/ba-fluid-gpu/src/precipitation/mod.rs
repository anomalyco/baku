//! Analytic precipitation with GPU impacts on optional capillary receivers.
//! The field has no FLIP session, voxel grid or particle history.
mod basin;
mod cache;
mod config;
mod gpu;
mod intersection;
mod mapping;
mod params;
mod receivers;
mod surface_mesh;
mod surface_sim;
mod weather;
pub use cache::{RAIN_MANIFEST, RainSequence};
pub use config::{Canopy, RainCamera, RainConfig, RainOptics, RainPreset, presets_json};
pub use gpu::{PrecipitationField, RainTiming};
pub use receivers::*;
pub use surface_mesh::{DropMesh, DropletMesher};
pub use surface_sim::SurfaceSolver;
pub use weather::{Substrate, SurfaceWeather, Wiper};

/// Stable, frame-local surface slot. Metric chart coordinates and velocities
/// are in SI; volumes are in mm³ so even a micro-bead is well conditioned.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bead {
    /// UV centre, volume and footprint radius.
    pub body: [f32; 4],
    /// UV velocity, sliding state and age.
    pub motion: [f32; 4],
    /// Origin of the wet track, its retained volume and width.
    pub trail: [f32; 4],
    /// Bend point, clearing width and coalescence count.
    pub history: [f32; 4],
}

/// A shutter interval in metres, directly shared with WGSL and the disk cache.
/// The fourth lanes are diameter, relative glint and kind (rain, ice, crown, mist).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Streak {
    pub head: [f32; 4],
    pub tail: [f32; 4],
    pub motion: [f32; 4],
}

/// Only the camera stream and the requested receiver snapshots leave the GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct RainFrame {
    pub frame: u32,
    pub streaks: Vec<Streak>,
    pub water: Vec<[f32; 4]>,
    pub film: Vec<[f32; 4]>,
    pub beads: Vec<Bead>,
    /// Interleaved cleared fraction and wet fraction, U fastest (RN03 only).
    pub traces: Vec<[f32; 2]>,
    /// Nucleation sites: chart UV, optical volume (mm³) and radius (m).
    pub condensation: Vec<[f32; 4]>,
}

/// Expand cached shutter intervals into tapered, camera-facing ribbons.
pub fn streak_surface(
    config: &RainConfig,
    streaks: &[Streak],
    eye: Option<[f32; 3]>,
) -> crate::FluidResult<crate::sequence::Surface> {
    use crate::{mesher::FluidMesh, sequence::Surface};
    use glam::{Vec3, Vec4};
    const FAN: [u32; 6] = [0, 1, 3, 1, 2, 3];
    let eye = eye.map(Vec3::from);
    let mut positions = Vec::with_capacity(streaks.len() * 4);
    let mut indices = Vec::with_capacity(streaks.len() * FAN.len());
    let mut weights = Vec::with_capacity(streaks.len() * 4);
    let mut kinds = Vec::with_capacity(streaks.len() * 4);
    for streak in streaks {
        let open = Vec4::from(streak.tail);
        let close = Vec4::from(streak.head);
        let radius = 0.5 * close.w;
        let glint = open.w;
        let mut tail = open.truncate();
        let mut head = close.truncate();
        let center = (tail + head) * 0.5;
        if radius <= f32::EPSILON * center.abs().max_element().max(1.0) {
            continue;
        }
        let facing = eye.map_or(-Vec3::Y, |p| (p - center).normalize_or(-Vec3::Y));
        let across = facing.cross(head - tail);
        let projected = across.length();
        let side = across
            .try_normalize()
            .unwrap_or_else(|| facing.any_orthonormal_vector());
        if projected < close.w {
            let half = side.cross(facing) * radius;
            tail = center - half;
            head = center + half;
        }
        let opacity = (config.optics.opacity * 0.55).clamp(0.05, 0.78);
        let peak = (glint * (close.w / projected.max(close.w)).sqrt()).clamp(0.0, 1.0) * opacity;
        let phase = (glint * 23.0).fract();
        let offset = side * radius;
        let ridge = tail.lerp(head, 0.38 + 0.26 * phase) + facing * (0.15 * radius);
        let vertices = [tail, ridge - offset, head, ridge + offset];
        let vertex_weights = [
            0.0,
            peak * (0.92 - 0.4 * phase),
            0.0,
            peak * (0.52 + 0.4 * phase),
        ];
        let kind = streak.motion[3];
        if !kind.is_finite()
            || !vertices.iter().all(|v| v.is_finite())
            || !vertex_weights.iter().all(|w| w.is_finite())
        {
            return Err(crate::FluidError::InvalidConfig(
                "non-finite rain mesh data".into(),
            ));
        }
        let base = positions.len() as u32;
        vertices.iter().for_each(|v| positions.push(v.to_array()));
        indices.extend(FAN.map(|i| base + i));
        weights.extend(vertex_weights);
        kinds.extend([kind; 4]);
    }
    Ok(Surface {
        mesh: FluidMesh {
            positions,
            indices,
            ..Default::default()
        },
        scalars: vec![("rain_weight", weights), ("rain_kind", kinds)],
    })
}
