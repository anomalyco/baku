//! Only original object and modifier handles survive a seek. A GPU sweep
//! may temporarily mute a skin only if every input has an independent,
//! fixed local stack. Otherwise read the exact Blender result once per pose.
use super::super::evaluate::{Collider, check_mesh};
use super::{Geometry, mesh::Sweep, validation};
use crate::{
    CommandContext,
    handlers::{asset::rna::R, gpu, jobs, playback::Restore},
};
use ba_eval_gpu::{Mesh, Modifier};
use ba_protocol::CommandError;
use glam::{DMat4, Mat4, Vec3};
use std::sync::Arc;

pub(super) enum Source {
    Blender,
    Fixed {
        world: DMat4,
        geometry: Arc<Geometry>,
    },
    Rig(Box<Rig>),
    Poses(Vec<Arc<Geometry>>),
}

pub(super) struct Rig {
    collider: Collider,
    base: Mesh,
    modifier: Modifier,
}

fn graph() -> Result<R, String> {
    R::context()?.call("evaluated_depsgraph_get", &[])
}

impl Source {
    pub(super) fn prepare(scene: R, name: &str, gpu: bool) -> Result<Self, String> {
        let obj = scene.ptr("objects")?.named(name)?.ok_or("missing object")?;
        check_mesh(obj)?;
        if obj.string("instance_type")? != "NONE" {
            return Ok(Self::Blender);
        }
        let mut skin = None;

        for m in obj.ptr("modifiers")?.items()? {
            let render = m.boolean("show_render")?;
            if render != m.boolean("show_viewport")? {
                return Ok(Self::Blender);
            }
            if !render {
                continue;
            }
            match m.string("type")?.as_str() {
                "SOLIDIFY" | "WEIGHTED_NORMAL" => (),
                "SUBSURF" => {
                    if m.int("levels")? != m.int("render_levels")?
                        || scene.ptr("render")?.boolean("use_simplify")?
                        || scene.opt("animation_data")?.is_some()
                    {
                        return Ok(Self::Blender);
                    }
                }
                "ARMATURE" if gpu && skin.is_none() => {
                    skin = Some(m);
                }
                _ => return Ok(Self::Blender),
            }
        }
        if skin.is_none() {
            // check_mesh excludes shape keys, modifier/data animation and
            // implicit deform parents. Compare world transforms at every seek.
            let world = obj
                .call("evaluated_get", &[graph()?])?
                .matrix("matrix_world")?
                .as_dmat4();
            let geometry = Geometry::object(obj, DMat4::IDENTITY, 0)?;
            if geometry.faces.is_empty() || geometry.points.iter().any(|p| !p.is_finite()) {
                return Ok(Self::Blender);
            }
            return Ok(Self::Fixed { world, geometry });
        }
        let arm = skin.ok_or("missing skin")?.ptr("object")?;
        if !independent(arm)?
            || arm
                .opt("animation_data")?
                .is_some_and(|a| a.ptr("drivers").and_then(|d| d.len()) != Ok(0))
            || arm
                .ptr("pose")?
                .ptr("bones")?
                .items()?
                .iter()
                .any(|b| b.ptr("constraints").and_then(|c| c.len()) != Ok(0))
        {
            return Ok(Self::Blender);
        }
        // A deformed quad or n-gon can change its loop-triangle split.
        if obj
            .ptr("data")?
            .ptr("polygons")?
            .ints("loop_total", 1)?
            .iter()
            .any(|&n| n != 3)
        {
            return Ok(Self::Blender);
        }
        let (collider, base, mut modifiers) = Collider::read(obj, graph()?)?;
        if modifiers.len() != 1 || collider.mute.len() != 1 || base.faces.is_empty() {
            return Ok(Self::Blender);
        }
        let mut modifier = modifiers.pop().ok_or("missing modifier")?;
        if !matches!(&modifier,Modifier::Armature{weights,preserve_volume:false,..} if weights.iter().all(|w|matches!(w.as_slice(),[]|[(_,1.)])))
        {
            return Ok(Self::Blender);
        }
        if let Modifier::Armature {
            poses, rig_to_mesh, ..
        } = &mut modifier
        {
            poses.clear();
            rig_to_mesh.clear();
        }
        Ok(Self::Rig(Box::new(Rig {
            collider,
            base,
            modifier,
        })))
    }

    pub(super) fn read(
        &self,
        scene: R,
        name: &str,
        i: usize,
    ) -> Result<Arc<Geometry>, CommandError> {
        match self {
            Self::Fixed { world, geometry } => {
                let current = (|| -> Result<Mat4, String> {
                    scene
                        .ptr("objects")?
                        .named(name)?
                        .ok_or("missing object")?
                        .call("evaluated_get", &[graph()?])?
                        .matrix("matrix_world")
                })()
                .map_err(validation)?;
                if current.as_dmat4() == *world {
                    return Ok(geometry.clone());
                }
            }
            Self::Poses(poses) => return Ok(poses[i].clone()),
            Self::Rig(_) | Self::Blender => (),
        }
        super::snapshot(scene, name)
    }
}

fn independent(obj: R) -> Result<bool, String> {
    Ok(obj.opt("parent")?.is_none()
        && obj.opt("rigid_body")?.is_none()
        && obj.ptr("constraints")?.len()? == 0)
}

impl Rig {
    fn pose(&mut self, graph: R) -> Result<(), String> {
        let (palette, space) = self
            .collider
            .pose(graph)?
            .armatures
            .pop()
            .ok_or("missing pose")?;
        // For unit weights in identity bind space, translation-only LBS
        // reduces to p + ((p + t) - p) on both Blender and WGSL. General
        // affine and dual-quaternion paths allow backend-dependent rounding
        // that can flip a contact or change the penetration witness.
        if space != Mat4::IDENTITY
            || palette
                .iter()
                .any(|m| *m != Mat4::from_translation(m.w_axis.truncate()))
        {
            return Err("pose needs Blender precision".into());
        }
        if let Modifier::Armature {
            poses, rig_to_mesh, ..
        } = &mut self.modifier
        {
            poses.push(palette);
            rig_to_mesh.push(space);
        }
        Ok(())
    }

    fn evaluate(&self, frames: usize) -> Result<Vec<Arc<Geometry>>, String> {
        let out = ba_eval_gpu::evaluate(
            &self.base,
            std::slice::from_ref(&self.modifier),
            frames,
            ba_eval_gpu::DEFAULT_BUDGET,
        )
        .map_err(|e| e.to_string())?;
        let faces = out
            .faces
            .iter()
            .map(|f| [f[0] as usize, f[1] as usize, f[2] as usize])
            .collect::<Vec<_>>();
        if out.positions.len() != frames * self.base.positions.len()
            || out.positions.as_flattened().iter().any(|p| !p.is_finite())
        {
            return Err("invalid pose buffer".into());
        }
        Ok(out
            .positions
            .chunks_exact(self.base.positions.len())
            .map(|positions| {
                let points = positions
                    .iter()
                    .map(|p| Vec3::from_array(*p).as_dvec3())
                    .collect();
                Arc::new(Geometry {
                    points,
                    faces: faces.clone(),
                    ..Default::default()
                })
            })
            .collect())
    }
}

/// A failed eligibility check or device submission falls back to the
/// normal unmuted sweep. A failed restore is never treated as fallback.
pub(super) fn try_poses(
    ctx: &CommandContext<'_>,
    scene: R,
    sweep: &mut Sweep,
    names: &[String],
    sources: &mut [Source],
    frames: &[i64],
) -> Result<bool, CommandError> {
    if !sources.iter().any(|s| matches!(s, Source::Rig(_)))
        || sources.iter().any(|s| matches!(s, Source::Blender))
    {
        return Ok(false);
    }
    if scene.opt("animation_data").map_err(validation)?.is_some() {
        return Ok(false);
    }
    let mut elements = 0;
    for (name, src) in names.iter().zip(sources.iter()) {
        let eligible = (|| -> Result<bool, String> {
            let obj = scene.ptr("objects")?.named(name)?.ok_or("missing object")?;
            Ok(independent(obj)?
                && obj.opt("animation_data")?.is_none()
                && (!matches!(src, Source::Rig(_))
                    || obj
                        .call("evaluated_get", &[graph()?])?
                        .matrix("matrix_world")?
                        == Mat4::IDENTITY))
        })();
        if eligible != Ok(true) {
            return Ok(false);
        }
        if let Source::Rig(rig) = src {
            elements += rig.base.positions.len() + rig.base.faces.len();
        }
    }
    if elements * frames.len() > 2_000_000 {
        return Ok(false);
    }
    let Ok(_slot) = gpu::opportunistic_slot(ctx.config) else {
        return Ok(false);
    };
    let mut restore = Restore::capture(ctx.engine, scene).map_err(validation)?;
    let sampled = (|| -> Result<(), String> {
        for src in sources.iter() {
            if let Source::Rig(r) = src {
                restore.mute(r.collider.mute[0])?;
            }
        }
        for (i, &frame) in frames.iter().enumerate() {
            if jobs::is_cancelled() {
                return Err("cancelled".into());
            }
            if i > 0 {
                sweep.seek(frame)?;
            }
            let graph = graph()?;
            for src in sources.iter_mut() {
                if let Source::Rig(r) = src {
                    r.pose(graph)?;
                }
            }
        }
        Ok(())
    })();
    restore.finish().map_err(validation)?;
    if sampled.is_err() {
        return Ok(false);
    }
    for src in sources.iter_mut() {
        if let Source::Rig(r) = src {
            let Ok(poses) = r.evaluate(frames.len()) else {
                return Ok(false);
            };
            *src = Source::Poses(poses);
        }
    }
    Ok(true)
}
