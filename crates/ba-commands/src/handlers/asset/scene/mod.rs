//! Shared Blender RNA scene extraction reused by native exporters (glTF and FBX).
//!
//! All RNA access happens on the engine thread; callers copy owned Rust values
//! before temporary evaluated meshes are cleared or frames advance.

pub mod animation;
pub mod camera;
pub mod morph;
pub mod rna;
pub mod shader;
pub mod skeleton;

use super::ExportRequest;
use blender_sys::BlenderEngine;
use glam::{Mat4, Quat, Vec3};
use rna::R;
use std::cmp::Ordering;

pub type Result<T> = std::result::Result<T, String>;

/// RAII guard for the RNA handle table. A call from `script.run` shares the
/// running program's table so handles held by the caller stay valid.
pub struct Handles(bool);

impl Handles {
    pub fn acquire() -> Result<Self> {
        let own = !crate::handlers::script::rna_active();
        if own {
            blender_sys::rna::begin().map_err(|e| e.message)?;
        }
        Ok(Self(own))
    }
}

impl Drop for Handles {
    fn drop(&mut self) {
        if self.0 {
            blender_sys::rna::end();
        }
    }
}

/// Acquires RNA handles, saves `(frame_current, frame_subframe)`, moves to
/// `initial_frame` (when `Some`), runs `f`, and restores the exact frame and
/// subframe even on error.
pub fn with_scene_handles<T>(
    engine: &BlenderEngine,
    initial_frame: Option<i32>,
    f: impl FnOnce(R) -> Result<T>,
) -> Result<T> {
    let _handles = Handles::acquire()?;
    let scene = R::context()?.ptr("scene")?;
    let frame = scene.int("frame_current")?;
    let subframe = scene.num("frame_subframe")?;
    if let Some(target) = initial_frame {
        engine.scene_set_frame(target).map_err(|e| e.message)?;
    }
    let out = f(scene);
    let restore = scene.frame_set(frame, subframe);
    match (out, restore) {
        (Ok(val), Ok(())) => Ok(val),
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(e),
    }
}

/// Filters `scene.objects` by `request.objects` / `request.selected_only`.
pub fn collect_objects(scene: R, request: &ExportRequest) -> Result<Vec<(R, String)>> {
    let mut out = Vec::new();
    for ob in scene.ptr("objects")?.items()? {
        let name = ob.string("name")?;
        if (!request.objects.is_empty() && !request.objects.contains(&name))
            || (request.selected_only && !ob.call_bool("select_get")?)
        {
            continue;
        }
        out.push((ob, name));
    }
    Ok(out)
}

/// Evaluates an object's modifier stack without baking armature deformation
/// into the bind mesh, clears the temporary mesh, and restores modifiers.
pub fn with_mesh(
    ob: R,
    modifiers: &[R],
    apply: bool,
    write: impl FnOnce(R) -> Result<()>,
) -> Result<()> {
    let mut disabled = Vec::new();
    let result = (|| {
        let (owner, mesh) = if apply {
            for m in modifiers {
                if m.string("type")? == "ARMATURE" && m.boolean("show_viewport")? {
                    m.set_bool("show_viewport", false)?;
                    disabled.push(*m);
                }
            }
            let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
            let owner = ob.call("evaluated_get", &[graph])?;
            (owner, owner.evaluated_mesh(graph)?)
        } else {
            (ob, ob.call("to_mesh", &[])?)
        };
        let result = write(mesh);
        owner.invoke("to_mesh_clear")?;
        result
    })();
    let mut restore = Ok(());
    for m in disabled {
        restore = restore.and(m.set_bool("show_viewport", true));
    }
    restore.and(result)
}

/// Scene frames per second (`render.fps / render.fps_base`).
pub fn frames_per_second(scene: R) -> f32 {
    let (fps, base) = match scene.ptr("render") {
        Ok(render) => (
            render.int("fps").unwrap_or(24),
            render.num("fps_base").unwrap_or(1.0),
        ),
        Err(_) => (24, 1.0),
    };
    let base = if base.is_finite() && base > 0.0 {
        base
    } else {
        1.0
    };
    (fps.max(1) as f32) / base
}

/// Blender units to centimeters (`units_blender_to_fbx_factor`): 100.0 when
/// unit system is `NONE`, else `100.0 * scale_length`.
pub fn unit_scale_cm(scene: R) -> f64 {
    let Ok(units) = scene.ptr("unit_settings") else {
        return 100.0;
    };
    let system = units.string("system").unwrap_or_else(|_| "NONE".into());
    if system == "NONE" {
        100.0
    } else {
        let scale = units.num("scale_length").unwrap_or(1.0) as f64;
        if scale.is_finite() && scale > 0.0 {
            100.0 * scale
        } else {
            100.0
        }
    }
}

/// Resolves material slot `slot` on `ob` with `mesh.materials` fallback.
pub fn resolve_material_slot(ob: R, mesh: R, slot: usize) -> Result<Option<R>> {
    let slots = ob.ptr("material_slots")?;
    if slot < slots.len()? {
        slots.at(slot)?.opt("material")
    } else {
        let mats = mesh.ptr("materials")?;
        if slot < mats.len()? {
            Ok(Some(mats.at(slot)?))
        } else {
            Ok(None)
        }
    }
}

/// Decomposes a matrix with finite-rotation guard for zero-scale matrices.
pub fn decompose(m: Mat4) -> (Vec3, Quat, Vec3) {
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    let rotation = if rotation.is_finite() {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    };
    (translation, rotation, scale)
}

/// Blender's natural name order (`_natural_sort_key`): case-insensitive,
/// digit runs compared numerically so `Bone2` precedes `Bone10`.
pub fn natural(left: &str, right: &str) -> Ordering {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    let (mut a, mut b) = (0, 0);
    loop {
        match (a < left.len(), b < right.len()) {
            (true, true) => {}
            (false, false) => return Ordering::Equal,
            (false, true) => return Ordering::Less,
            (true, false) => return Ordering::Greater,
        }
        if left[a].is_ascii_digit() && right[b].is_ascii_digit() {
            let (a_end, b_end) = (digits(left, a), digits(right, b));
            let (left_number, right_number) = (
                without_zeros(&left[a..a_end]),
                without_zeros(&right[b..b_end]),
            );
            let order = left_number
                .len()
                .cmp(&right_number.len())
                .then_with(|| left_number.cmp(right_number));
            if order != Ordering::Equal {
                return order;
            }
            a = a_end;
            b = b_end;
        } else {
            let order = left[a]
                .to_ascii_lowercase()
                .cmp(&right[b].to_ascii_lowercase());
            if order != Ordering::Equal {
                return order;
            }
            a += 1;
            b += 1;
        }
    }
}

fn digits(bytes: &[u8], from: usize) -> usize {
    let mut end = from;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    end
}

fn without_zeros(mut number: &[u8]) -> &[u8] {
    while let [b'0', rest @ ..] = number {
        number = rest;
    }
    number
}
