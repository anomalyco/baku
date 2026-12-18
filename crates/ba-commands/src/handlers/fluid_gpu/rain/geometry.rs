//! Expand cached shutter intervals into tapered, camera-facing Blender ribbons.
//! The endpoints already include exposure, clipping and impacts.

use crate::handlers::asset::rna::{Arg, R};
use ba_fluid_gpu::precipitation::{RainConfig, Streak};
use blender_sys::BlenderEngine;
use glam::{Vec3, Vec4};

// Tail, two shoulders on one side, head, opposite shoulders and a raised glint.
const POINTS: usize = 7;
const FAN: [i32; 18] = [6, 0, 1, 6, 1, 2, 6, 2, 3, 6, 3, 4, 6, 4, 5, 6, 5, 0];

struct Blade {
    vertices: [Vec3; POINTS],
    weights: [f32; POINTS],
}

fn blade(streak: &Streak, eye: Option<Vec3>) -> Option<Blade> {
    let open = Vec4::from(streak.tail);
    let close = Vec4::from(streak.head);
    let radius = 0.5 * close.w;
    let glint = open.w;
    let mut tail = open.truncate();
    let mut head = close.truncate();
    let center = (tail + head) * 0.5;
    // Faded widths below world-coordinate precision would collapse the fan.
    if radius <= f32::EPSILON * center.abs().max_element().max(1.0) {
        return None;
    }
    let facing = eye.map_or(-Vec3::Y, |p| (p - center).normalize_or(-Vec3::Y));
    let across = facing.cross(head - tail);
    let projected = across.length();
    let side = across
        .try_normalize()
        .unwrap_or_else(|| facing.any_orthonormal_vector());

    // A stationary or end-on drop still covers its own diameter on screen.
    if projected < close.w {
        let half = side.cross(facing) * radius;
        tail = center - half;
        head = center + half;
    }

    // Compress the dwell fraction for subpixel glints. Keep the phase fixed
    // to the GPU's per-flight glint, even if clipping changes the stream order.
    let peak = glint * (close.w / projected.max(close.w)).sqrt();
    let phase = (glint * 23.0).fract();
    let early = peak * (0.5 - 0.25 * phase);
    let late = peak * (0.4 + 0.25 * phase);
    let a = tail.lerp(head, 0.22);
    let b = tail.lerp(head, 0.76);
    let offset = side * radius;
    let ridge = tail.lerp(head, 0.38 + 0.26 * phase) + facing * (0.2 * radius);
    Some(Blade {
        vertices: [
            tail,
            a - 0.76 * offset,
            b - offset,
            head,
            b + offset,
            a + 0.76 * offset,
            ridge,
        ],
        weights: [0.0, early, late, 0.0, late, early, peak],
    })
}

fn point_field(mesh: R, name: &str, values: &mut [f32]) -> Result<(), String> {
    mesh.ptr("attributes")?
        .make(
            "new",
            &[Arg::Str(name), Arg::Str("FLOAT"), Arg::Str("POINT")],
        )?
        .ptr("data")?
        .put("value", values)
}

/// The caller stages an empty local object and holds the RNA handle scope.
pub(crate) fn upload(
    engine: &BlenderEngine,
    name: &str,
    config: &RainConfig,
    streaks: &[Streak],
) -> Result<R, String> {
    if streaks.len() > i32::MAX as usize / FAN.len() {
        return Err("rain mesh exceeds Blender index limits".into());
    }
    let eye = config.camera.map(|camera| Vec3::from(camera.origin));
    let count = streaks.len() * POINTS;
    let mut vertices = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(streaks.len() * FAN.len());
    let mut weights = Vec::with_capacity(count);
    let mut kinds = Vec::with_capacity(count);
    for streak in streaks {
        let Some(blade) = blade(streak, eye) else {
            continue;
        };
        let kind = streak.motion[3];
        if !kind.is_finite()
            || !blade.vertices.iter().all(|v| v.is_finite())
            || !blade.weights.iter().all(|w| w.is_finite())
        {
            return Err("non-finite rain mesh data".into());
        }
        let base = vertices.len() as i32;
        vertices.extend(blade.vertices.map(|v| v.to_array()));
        indices.extend(FAN.map(|i| base + i));
        weights.extend(blade.weights);
        kinds.extend([kind; POINTS]);
    }

    engine
        .mesh_upload(
            name,
            vertices.as_flattened(),
            &indices,
            &vec![3; indices.len() / 3],
            true,
        )
        .map_err(|e| e.message)?;

    // Resolve both the object and its current Mesh ID after the bulk write.
    let object = R::data()?
        .ptr("objects")?
        .named(name)?
        .ok_or_else(|| format!("rain mesh '{name}' not found after upload"))?;
    let mesh = object.ptr("data")?;
    point_field(mesh, "rain_weight", &mut weights)?;
    point_field(mesh, "rain_kind", &mut kinds)?;
    Ok(object)
}
